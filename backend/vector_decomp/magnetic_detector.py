"""
Stage 3 of the vector-first analog circuit decomposition engine:
Coils / Inductors, Multi-Coil Transformers, and Antennas.

Operates directly on VectorGraph primitives (arcs, polylines, segments, rects,
triangles, circles, junctions) to:
1. Detect individual coil windings (from collinear semicircular VecArc chains,
   scalloped VecPolyline humps, or stitched symbol_segments).
2. Group magnetically coupled multi-coil transformers (2, 3, 4+ windings +
   iron/ferrite/variable core bars + optional dashed RF shield box) into ONE
   SINGLE unified DetectedElement(comp_type="transformer"), consuming constituent
   coils so they are never double-emitted as separate inductors.
3. Detect vintage schematic antenna symbols (whip/Y-fork/trident/inverted-triangle,
   balanced/folded dipole, and ferrite-bar/loop AM antennas) while cleanly
   distinguishing inverted-triangle antennas from downward-triangle grounds.
4. Emit remaining ungrouped coils as single inductors/chokes (comp_type="ind")
   with core_type metadata and core-bar-inclusive bounding boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .schema import (
    DetectedElement,
    VecArc,
    VecCircle,
    VecJunction,
    VecPolyline,
    VecRect,
    VecSegment,
    VecTriangle,
    VectorGraph,
)


# ---------------------------------------------------------------------------
# Internal data models
# ---------------------------------------------------------------------------

@dataclass
class CoilChain:
    """Single recognized magnetic coil / winding primitive."""
    id: str
    axis: str                           # "H" (loops along X) | "V" (loops along Y)
    bulge_dir: str                      # "U" | "D" (for H) or "L" | "R" (for V)
    bbox: Tuple[int, int, int, int]     # (x, y, w, h)
    cx: float
    cy: float
    loop_count: int
    avg_radius: float
    arc_ids: List[int] = field(default_factory=list)
    polyline_ids: List[int] = field(default_factory=list)
    segment_ids: List[int] = field(default_factory=list)
    ports: List[Dict[str, Any]] = field(default_factory=list)
    has_center_tap: bool = False
    end_wire_count: int = 0             # How many of the 2 winding ends have an attached wire
    source: str = "arcs"                # "arcs" | "polyline" | "segments"
    confidence: float = 0.85

    @property
    def primary_span(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (float(x), float(x + w)) if self.axis == "H" else (float(y), float(y + h))

    @property
    def perp_span(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return (float(y), float(y + h)) if self.axis == "H" else (float(x), float(x + w))

    @property
    def primary_length(self) -> float:
        p0, p1 = self.primary_span
        return max(1.0, p1 - p0)

    @property
    def perp_width(self) -> float:
        t0, t1 = self.perp_span
        return max(1.0, t1 - t0)

    @property
    def baseline_coord(self) -> float:
        """Transverse coordinate of the flat cusp/wire baseline of the coil."""
        x, y, w, h = self.bbox
        if self.axis == "H":
            return float(y + h) if self.bulge_dir == "U" else float(y)
        return float(x + w) if self.bulge_dir == "L" else float(x)


@dataclass
class CoreAnalysis:
    """Magnetic core bars and tuning elements associated with a coil or transformer."""
    core_type: str = "air"              # "air" | "iron" | "ferrite" | "variable"
    base_core_type: str = "air"         # underlying core bar type if variable
    core_bar_count: int = 0
    solid_segments: List[VecSegment] = field(default_factory=list)
    dashed_runs: List[List[VecSegment]] = field(default_factory=list)
    rod_rects: List[VecRect] = field(default_factory=list)
    tuning_segments: List[VecSegment] = field(default_factory=list)

    @property
    def all_segment_ids(self) -> List[int]:
        ids: List[int] = [s.id for s in self.solid_segments]
        for run in self.dashed_runs:
            ids.extend(s.id for s in run)
        ids.extend(s.id for s in self.tuning_segments)
        return ids

    @property
    def all_bboxes(self) -> List[Tuple[float, float, float, float]]:
        boxes: List[Tuple[float, float, float, float]] = []
        for s in self.solid_segments:
            boxes.append((min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2)))
        for run in self.dashed_runs:
            for s in run:
                boxes.append((min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2)))
        for r in self.rod_rects:
            boxes.append((float(r.x), float(r.y), float(r.x + r.w), float(r.y + r.h)))
        for s in self.tuning_segments:
            boxes.append((min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2)))
        return boxes


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _seg_orient(s: VecSegment) -> str:
    if s.orient in ("H", "V", "D"):
        return s.orient
    dx = abs(s.x2 - s.x1)
    dy = abs(s.y2 - s.y1)
    if max(dx, dy) < 1e-6:
        return "H"
    ang = math.degrees(math.atan2(dy, dx))
    if ang <= 12.0:
        return "H"
    if ang >= 78.0:
        return "V"
    return "D"


def _seg_len(s: VecSegment) -> float:
    if s.length > 0:
        return float(s.length)
    return math.hypot(s.x2 - s.x1, s.y2 - s.y1)


def _point_to_seg_dist(
    px: float, py: float, x1: float, y1: float, x2: float, y2: float
) -> float:
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * vx + (py - y1) * vy) / l2))
    proj_x = x1 + t * vx
    proj_y = y1 + t * vy
    return math.hypot(px - proj_x, py - proj_y)


def _segments_intersect(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> bool:
    def _ccw(px: float, py: float, qx: float, qy: float, rx: float, ry: float) -> float:
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    d1 = _ccw(bx1, by1, bx2, by2, ax1, ay1)
    d2 = _ccw(bx1, by1, bx2, by2, ax2, ay2)
    d3 = _ccw(ax1, ay1, ax2, ay2, bx1, by1)
    d4 = _ccw(ax1, ay1, ax2, ay2, bx2, by2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    return False


def _seg_intersects_box(
    s: VecSegment, x0: float, y0: float, x1: float, y1: float
) -> bool:
    # Either endpoint inside box
    if (x0 <= s.x1 <= x1 and y0 <= s.y1 <= y1) or (x0 <= s.x2 <= x1 and y0 <= s.y2 <= y1):
        return True
    # Bounding box quick reject
    if max(s.x1, s.x2) < x0 or min(s.x1, s.x2) > x1 or max(s.y1, s.y2) < y0 or min(s.y1, s.y2) > y1:
        return False
    edges = [
        (x0, y0, x1, y0),
        (x1, y0, x1, y1),
        (x1, y1, x0, y1),
        (x0, y1, x0, y0),
    ]
    return any(_segments_intersect(s.x1, s.y1, s.x2, s.y2, ex1, ey1, ex2, ey2) for ex1, ey1, ex2, ey2 in edges)


def _seg_fraction_in_box(
    s: VecSegment, x0: float, y0: float, x1: float, y1: float, samples: int = 11
) -> float:
    inside = 0
    for k in range(samples):
        u = k / max(1, samples - 1)
        px = s.x1 + u * (s.x2 - s.x1)
        py = s.y1 + u * (s.y2 - s.y1)
        if x0 <= px <= x1 and y0 <= py <= y1:
            inside += 1
    return inside / float(samples)


def _bbox_overlap_min_ratio(
    b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]
) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    min_area = float(max(1, min(w1 * h1, w2 * h2)))
    return inter / min_area


def _clamp_bbox(
    x0: float, y0: float, x1: float, y1: float,
    img_w: int, img_h: int, pad: int = 0,
) -> Tuple[int, int, int, int]:
    ix0 = int(math.floor(x0)) - pad
    iy0 = int(math.floor(y0)) - pad
    ix1 = int(math.ceil(x1)) + pad
    iy1 = int(math.ceil(y1)) + pad
    if img_w > 0:
        ix0 = max(0, min(img_w - 1, ix0))
        ix1 = max(ix0 + 1, min(img_w, ix1))
    if img_h > 0:
        iy0 = max(0, min(img_h - 1, iy0))
        iy1 = max(iy0 + 1, min(img_h, iy1))
    return (ix0, iy0, max(1, ix1 - ix0), max(1, iy1 - iy0))


def _arc_bulge_dir(a: VecArc) -> str:
    if a.bulge_dir in ("U", "D", "L", "R"):
        return a.bulge_dir
    if a.points:
        mid_x = sum(p[0] for p in a.points) / len(a.points)
        mid_y = sum(p[1] for p in a.points) / len(a.points)
        dx = mid_x - a.cx
        dy = mid_y - a.cy
        if abs(dy) >= abs(dx):
            return "U" if dy < 0 else "D"
        return "L" if dx < 0 else "R"
    mid_ang = math.radians(0.5 * (a.start_deg + a.end_deg))
    dx = math.cos(mid_ang)
    dy = math.sin(mid_ang)
    if abs(dy) >= abs(dx):
        return "U" if dy < 0 else "D"
    return "L" if dx < 0 else "R"


def _arc_extents(a: VecArc) -> Tuple[float, float, float, float]:
    bx, by, bw, bh = a.bbox
    if bw > 0 and bh > 0:
        return (float(bx), float(by), float(bx + bw), float(by + bh))
    if a.points:
        xs = [p[0] for p in a.points]
        ys = [p[1] for p in a.points]
        return (min(xs), min(ys), max(xs), max(ys))
    r = max(1.0, float(a.radius))
    bdir = _arc_bulge_dir(a)
    if bdir == "U":
        return (a.cx - r, a.cy - r, a.cx + r, a.cy)
    if bdir == "D":
        return (a.cx - r, a.cy, a.cx + r, a.cy + r)
    if bdir == "L":
        return (a.cx - r, a.cy - r, a.cx, a.cy + r)
    return (a.cx, a.cy - r, a.cx + r, a.cy + r)


def _all_segments(vg: VectorGraph) -> List[VecSegment]:
    """Unified deduplicated view of all segments in vg."""
    if vg.segments:
        return vg.segments
    seen: Set[int] = set()
    out: List[VecSegment] = []
    for s in vg.wire_segments + vg.symbol_segments:
        if s.id not in seen:
            seen.add(s.id)
            out.append(s)
    return out


def _on_rect_border(s: VecSegment, rect: VecRect, tol: float = 4.5) -> bool:
    """True if segment lies along the perimeter of rect (e.g. a dash of a dashed shield box)."""
    x0, y0, x1, y1 = float(rect.x), float(rect.y), float(rect.x + rect.w), float(rect.y + rect.h)
    orient = _seg_orient(s)
    if orient == "H":
        if min(abs(s.my - y0), abs(s.my - y1)) <= tol:
            if min(s.x1, s.x2) >= x0 - tol and max(s.x1, s.x2) <= x1 + tol:
                return True
    elif orient == "V":
        if min(abs(s.mx - x0), abs(s.mx - x1)) <= tol:
            if min(s.y1, s.y2) >= y0 - tol and max(s.y1, s.y2) <= y1 + tol:
                return True
    return False


def _count_perp_wire_touches(
    s: VecSegment, wire_segments: Sequence[VecSegment], tol: float = 5.0
) -> int:
    """Count orthogonal wire segments touching/meeting segment s."""
    orient = _seg_orient(s)
    if orient not in ("H", "V"):
        return 0
    sx0, sx1 = min(s.x1, s.x2), max(s.x1, s.x2)
    sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
    touches = 0
    for w in wire_segments:
        if w.id == s.id:
            continue
        wo = _seg_orient(w)
        if wo == orient or wo == "D":
            continue
        wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
        wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
        if orient == "H":
            # w is V: touches s if wx is within [sx0-tol, sx1+tol] and wy spans or touches sy
            if sx0 - tol <= w.mx <= sx1 + tol and wy0 - tol <= s.my <= wy1 + tol:
                touches += 1
        else:
            # w is H: touches s if wy is within [sy0-tol, sy1+tol] and wx spans or touches sx
            if sy0 - tol <= w.my <= sy1 + tol and wx0 - tol <= s.mx <= wx1 + tol:
                touches += 1
    return touches


def _median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    if n % 2 == 1:
        return float(s[n // 2])
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


# ---------------------------------------------------------------------------
# 1. Coil / Winding Primitive Detector
# ---------------------------------------------------------------------------

def _dedup_arcs(arcs: Sequence[VecArc]) -> List[VecArc]:
    """Deduplicate near-overlapping arcs with the same bulge direction."""
    valid: List[VecArc] = []
    for a in arcs:
        if 2.5 <= a.radius <= 32.0 and 82.0 <= a.span_deg <= 285.0:
            valid.append(a)
    # Prefer arcs whose span is closest to a clean 180-deg semicircle
    valid.sort(key=lambda a: (abs(a.span_deg - 180.0), -len(a.points)))

    kept: List[VecArc] = []
    for a in valid:
        b_a = _arc_bulge_dir(a)
        dup = False
        for k in kept:
            if _arc_bulge_dir(k) != b_a:
                continue
            r_min = min(a.radius, k.radius)
            r_max = max(a.radius, k.radius)
            if r_min / max(r_max, 1e-6) >= 0.55 and math.hypot(a.cx - k.cx, a.cy - k.cy) < 0.65 * r_min:
                dup = True
                break
        if not dup:
            kept.append(a)
    return kept


def _is_wire_hop_pair(
    arc_pair: Sequence[VecArc], axis: str, wire_segments: Sequence[VecSegment]
) -> bool:
    """Reject a 2-arc chain if EVERY arc is a wire-crossing bridge over a perpendicular wire."""
    if len(arc_pair) != 2:
        return False
    perp_orient = "V" if axis == "H" else "H"
    crossed_count = 0
    for a in arc_pair:
        r = max(2.0, float(a.radius))
        for w in wire_segments:
            if _seg_orient(w) != perp_orient:
                continue
            if axis == "H":
                # Perpendicular vertical wire cuts straight through arc center from well above to well below
                if abs(w.mx - a.cx) <= max(3.5, 0.5 * r):
                    wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                    if wy0 <= a.cy - 1.4 * r and wy1 >= a.cy + 1.4 * r:
                        crossed_count += 1
                        break
            else:
                if abs(w.my - a.cy) <= max(3.5, 0.5 * r):
                    wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
                    if wx0 <= a.cx - 1.4 * r and wx1 >= a.cx + 1.4 * r:
                        crossed_count += 1
                        break
    return crossed_count == len(arc_pair)


def _detect_arc_coil_chains(vg: VectorGraph) -> List[CoilChain]:
    """Detect coil chains from collinear trains of >= 2 same-side semicircular VecArcs."""
    arcs = _dedup_arcs(vg.arcs)
    by_dir: Dict[str, List[VecArc]] = {"U": [], "D": [], "L": [], "R": []}
    for a in arcs:
        b = _arc_bulge_dir(a)
        if b in by_dir:
            by_dir[b].append(a)

    chains: List[CoilChain] = []
    chain_idx = 0

    for bdir, group in by_dir.items():
        if len(group) < 2:
            continue
        axis = "H" if bdir in ("U", "D") else "V"
        # Sort by primary coordinate
        if axis == "H":
            group.sort(key=lambda a: (a.cx, a.cy))
            coords = [(a.cx, a.cy) for a in group]
        else:
            group.sort(key=lambda a: (a.cy, a.cx))
            coords = [(a.cy, a.cx) for a in group]

        n = len(group)
        # Find best successor for each arc, resolving conflicts by lowest cost
        best_next: Dict[int, Tuple[int, float]] = {}
        for i in range(n):
            p_i, t_i = coords[i]
            r_i = group[i].radius
            best_j = -1
            best_cost = 1e9
            for j in range(i + 1, n):
                p_j, t_j = coords[j]
                dp = p_j - p_i
                r_j = group[j].radius
                r_min = min(r_i, r_j)
                r_max = max(r_i, r_j)
                r_avg = 0.5 * (r_i + r_j)
                if dp > 3.1 * max(r_i, 20.0):
                    # Because sorted by p, can't break strictly if r_j is bigger, but cap at 3.1*38
                    if dp > 120.0:
                        break
                if r_min / max(r_max, 1e-6) < 0.50:
                    continue
                if not (1.15 * r_avg <= dp <= 2.95 * r_avg):
                    continue
                dt = abs(t_j - t_i)
                if dt > max(3.5, 0.75 * r_avg):
                    continue
                cost = abs(dp - 2.0 * r_avg) / max(r_avg, 2.0) + 1.4 * (dt / max(r_avg, 2.0))
                if cost < best_cost:
                    best_cost = cost
                    best_j = j
            if best_j >= 0:
                best_next[i] = (best_j, best_cost)

        # Ensure 1-to-1 chaining (each node has at most one best predecessor)
        best_prev: Dict[int, Tuple[int, float]] = {}
        for i, (j, cost) in best_next.items():
            if j not in best_prev or cost < best_prev[j][1]:
                best_prev[j] = (i, cost)

        next_link: Dict[int, int] = {}
        has_pred: Set[int] = set()
        for j, (i, _) in best_prev.items():
            if best_next.get(i, (-1, 0.0))[0] == j:
                next_link[i] = j
                has_pred.add(j)

        visited: Set[int] = set()
        for i in range(n):
            if i in visited or i in has_pred:
                continue
            seq_idx = [i]
            cur = i
            while cur in next_link and next_link[cur] not in visited:
                cur = next_link[cur]
                seq_idx.append(cur)
            for k in seq_idx:
                visited.add(k)
            if len(seq_idx) < 2:
                continue

            chain_arcs = [group[k] for k in seq_idx]
            if _is_wire_hop_pair(chain_arcs, axis, vg.wire_segments):
                continue

            radii = [a.radius for a in chain_arcs]
            med_r = _median(radii)
            # Check transverse consistency over entire chain
            t_vals = [coords[k][1] for k in seq_idx]
            if (max(t_vals) - min(t_vals)) > max(6.0, 1.4 * med_r):
                continue

            exts = [_arc_extents(a) for a in chain_arcs]
            x0 = min(e[0] for e in exts)
            y0 = min(e[1] for e in exts)
            x1 = max(e[2] for e in exts)
            y1 = max(e[3] for e in exts)
            bbox = _clamp_bbox(x0, y0, x1, y1, vg.width, vg.height, pad=0)
            prim_len = float(bbox[2] if axis == "H" else bbox[3])
            perp_w = float(bbox[3] if axis == "H" else bbox[2])

            # Reject shallow/tiny 2-arc noise fragments (e.g. text glyphs, resistor tips, transistor circle arcs):
            # Genuine 2-loop semicircular coils must have deep spans (>=132°) and clean semicircular depth!
            if len(chain_arcs) == 2:
                if med_r < 4.5 or med_r > 18.0 or prim_len < 16.0 or perp_w < 0.50 * med_r:
                    continue
                if min(a.span_deg for a in chain_arcs) < 132.0:
                    continue
            else:
                if _median([a.span_deg for a in chain_arcs]) < 95.0 or med_r > 22.0:
                    continue

            chain_idx += 1
            conf = min(0.95, 0.78 + 0.04 * len(chain_arcs))
            chains.append(
                CoilChain(
                    id=f"coil_arc_{chain_idx}",
                    axis=axis,
                    bulge_dir=bdir,
                    bbox=bbox,
                    cx=bbox[0] + 0.5 * bbox[2],
                    cy=bbox[1] + 0.5 * bbox[3],
                    loop_count=len(chain_arcs),
                    avg_radius=med_r,
                    arc_ids=[a.id for a in chain_arcs],
                    source="arcs",
                    confidence=conf,
                )
            )

    return chains


def _resample_polyline(
    pts: Sequence[Tuple[float, float]], step: float = 1.0
) -> List[Tuple[float, float]]:
    """Resample polyline points at approximately uniform arc-length intervals."""
    if len(pts) < 2:
        return list(pts)
    out: List[Tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        d = math.hypot(x1 - x0, y1 - y0)
        if d < 1e-6:
            continue
        n_steps = max(1, int(math.ceil(d / step)))
        for k in range(1, n_steps + 1):
            u = k / float(n_steps)
            out.append((x0 + u * (x1 - x0), y0 + u * (y1 - y0)))
    return out


def _detect_scalloped_chain_from_points(
    raw_pts: Sequence[Tuple[float, float]],
    img_w: int,
    img_h: int,
    *,
    is_curved: bool = False,
    min_loops_non_curved: int = 3,
) -> Optional[Dict[str, Any]]:
    """
    Analyze an open polyline point sequence for one-sided repeating coil scallops
    along H or V with ZERO zig-zag centerline crossings.
    """
    if len(raw_pts) < 5:
        return None
    xs = [p[0] for p in raw_pts]
    ys = [p[1] for p in raw_pts]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    if max(span_x, span_y) < 12.0 or min(span_x, span_y) < 3.0:
        return None

    pts = _resample_polyline(raw_pts, step=1.0)
    if len(pts) < 10:
        return None

    # Candidate axes to test (prefer dominant span axis)
    axes_to_try: List[str] = []
    if span_x >= 0.75 * span_y:
        axes_to_try.append("H")
    if span_y >= 0.75 * span_x:
        axes_to_try.append("V")

    best: Optional[Dict[str, Any]] = None

    for axis in axes_to_try:
        if axis == "H":
            p_arr = [p[0] for p in pts]
            t_arr = [p[1] for p in pts]
        else:
            p_arr = [p[1] for p in pts]
            t_arr = [p[0] for p in pts]

        # Ensure polyline progresses in increasing primary coordinate
        if p_arr[-1] < p_arr[0]:
            p_arr = list(reversed(p_arr))
            t_arr = list(reversed(t_arr))

        net_p = p_arr[-1] - p_arr[0]
        if net_p < 12.0:
            continue

        t_min = min(t_arr)
        t_max = max(t_arr)
        amp_total = t_max - t_min
        if not (3.0 <= amp_total <= 42.0):
            continue

        # Endpoints normally lie near the same baseline (entry/exit wire axis);
        # if one end broke off at a hump apex on a curved coil polyline (e.g. skeleton branch cut),
        # fall back to testing the flat cusp baseline at the opposite extremum (requiring >=3 humps!).
        t_start, t_end = t_arr[0], t_arr[-1]
        broken_end_mode = False
        candidate_modes: List[Tuple[str, List[float], float, bool]] = []
        if abs(t_start - t_end) <= max(5.0, 0.35 * amp_total):
            t_ep = 0.5 * (t_start + t_end)
            neg_exc = t_ep - t_min  # upward ("U") or leftward ("L") bulge
            pos_exc = t_max - t_ep  # downward ("D") or rightward ("R") bulge
            if neg_exc >= 3.0 and pos_exc <= 0.28 * neg_exc:
                candidate_modes.append(("U" if axis == "H" else "L", [t_ep - t for t in t_arr], neg_exc, False))
            elif pos_exc >= 3.0 and neg_exc <= 0.28 * pos_exc:
                candidate_modes.append(("D" if axis == "H" else "R", [t - t_ep for t in t_arr], pos_exc, False))
        elif is_curved and amp_total >= 4.0:
            # One endpoint near t_min and the other near t_max: test whichever extremum has >=2 interior valleys
            if min(abs(t_start - t_max), abs(t_end - t_max)) <= 0.25 * amp_total:
                candidate_modes.append(("U" if axis == "H" else "L", [t_max - t for t in t_arr], amp_total, True))
            if min(abs(t_start - t_min), abs(t_end - t_min)) <= 0.25 * amp_total:
                candidate_modes.append(("D" if axis == "H" else "R", [t - t_min for t in t_arr], amp_total, True))

        if not candidate_modes:
            continue

        for bulge_dir, raw_sig, amp, broken_end_mode in candidate_modes:
            # Verify zero opposite-side zig-zag crossings across the baseline
            opp_thresh = -max(1.8, 0.28 * amp)
            if any(v < opp_thresh for v in raw_sig):
                continue

            # Light 3-point smoothing to suppress 1px raster jitter
            n_s = len(raw_sig)
            sig = [
                raw_sig[0]
            ] + [
                (raw_sig[k - 1] + raw_sig[k] + raw_sig[k + 1]) / 3.0
                for k in range(1, n_s - 1)
            ] + [raw_sig[-1]]

            # Find peaks separated by deep valleys returning near baseline
            peak_thresh = max(2.5, 0.52 * amp)
            valley_thresh = 0.44 * amp

            # Segment contiguous regions above valley_thresh; each region yields 1 peak
            peaks: List[int] = []
            hump_ranges: List[Tuple[int, int]] = []
            in_hump = False
            h_start = 0
            for k, val in enumerate(sig):
                if not in_hump and val >= valley_thresh:
                    in_hump = True
                    h_start = k
                elif in_hump and (val < valley_thresh or k == n_s - 1):
                    h_end = k
                    pk_k = max(range(h_start, h_end + 1), key=lambda idx: sig[idx])
                    if sig[pk_k] >= peak_thresh:
                        if not peaks or (p_arr[pk_k] - p_arr[peaks[-1]]) >= max(2.5, 0.65 * amp):
                            peaks.append(pk_k)
                            hump_ranges.append((h_start, h_end))
                    in_hump = False

            min_req = 3 if broken_end_mode else (2 if is_curved else min_loops_non_curved)
            if len(peaks) < min_req or len(peaks) > 16:
                continue

            # Check peak consistency (height & spacing) and reject flat square waves
            peak_heights = [sig[k] for k in peaks]
            if min(peak_heights) / max(max(peak_heights), 1e-6) < 0.50:
                continue
            avg_r = _median(peak_heights)

            # Peaks must advance monotonically along primary axis
            peak_ps = [p_arr[k] for k in peaks]
            spacings = [peak_ps[i + 1] - peak_ps[i] for i in range(len(peak_ps) - 1)]
            if any(dp <= 0 for dp in spacings):
                continue
            if any(not (0.75 * avg_r <= dp <= 3.4 * avg_r) for dp in spacings):
                continue
            if len(spacings) >= 2 and (max(spacings) / max(min(spacings), 1e-6)) > 2.3:
                continue

            # Reject square-wave / flat-top rectangular notches and sharp triangular zig-zags
            flat_ratios: List[float] = []
            round_ratios: List[float] = []
            for (hs, he), pk_k in zip(hump_ranges, peaks):
                h_len = max(1, he - hs + 1)
                pk_val = max(1e-6, sig[pk_k])
                top_cnt = sum(1 for idx in range(hs, he + 1) if sig[idx] >= 0.90 * pk_val)
                flat_ratios.append(top_cnt / float(h_len))
                h_mean = sum(max(0.0, raw_sig[idx]) for idx in range(hs, he + 1)) / float(h_len)
                round_ratios.append(h_mean / pk_val)
            if _median(flat_ratios) > 0.74:
                continue
            if len(peaks) <= 3 and _median(round_ratios) < 0.56 and _median(flat_ratios) < 0.16:
                continue

            # Compute tight bounding box strictly over the scalloped humps (trim straight lead tails)
            i_start = hump_ranges[0][0]
            while i_start > 0 and sig[i_start] > 0.15 * amp:
                i_start -= 1
            i_end = hump_ranges[-1][1]
            while i_end < n_s - 1 and sig[i_end] > 0.15 * amp:
                i_end += 1

            if axis == "H":
                bx0 = min(p_arr[i_start: i_end + 1])
                bx1 = max(p_arr[i_start: i_end + 1])
                by0 = min(t_arr[i_start: i_end + 1])
                by1 = max(t_arr[i_start: i_end + 1])
            else:
                bx0 = min(t_arr[i_start: i_end + 1])
                bx1 = max(t_arr[i_start: i_end + 1])
                by0 = min(p_arr[i_start: i_end + 1])
                by1 = max(p_arr[i_start: i_end + 1])

            bbox = _clamp_bbox(bx0, by0, bx1, by1, img_w, img_h, pad=0)
            cand = {
                "axis": axis,
                "bulge_dir": bulge_dir,
                "bbox": bbox,
                "loop_count": len(peaks),
                "avg_radius": avg_r,
                "confidence": min(0.92, (0.76 if is_curved else 0.72) + 0.03 * len(peaks)),
            }
            if best is None or cand["loop_count"] > best["loop_count"]:
                best = cand

    return best


def _detect_polyline_coil_chains(
    vg: VectorGraph, existing: Sequence[CoilChain]
) -> List[CoilChain]:
    """Detect scalloped coils from VecPolyline primitives not already covered by arc chains."""
    out: List[CoilChain] = []
    idx = 0
    for pl in vg.polylines:
        if pl.closed or len(pl.points) < 5 or pl.length < 14.0:
            continue
        res = _detect_scalloped_chain_from_points(
            pl.points, vg.width, vg.height, is_curved=pl.is_curved, min_loops_non_curved=3
        )
        if res is None:
            continue
        bbox = res["bbox"]
        # Skip if already represented by an arc-based coil chain
        if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in existing):
            continue
        if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in out):
            continue
        idx += 1
        out.append(
            CoilChain(
                id=f"coil_poly_{idx}",
                axis=res["axis"],
                bulge_dir=res["bulge_dir"],
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                loop_count=res["loop_count"],
                avg_radius=res["avg_radius"],
                polyline_ids=[pl.id],
                source="polyline",
                confidence=res["confidence"],
            )
        )
    return out


def _detect_segment_stitched_coil_chains(
    vg: VectorGraph, existing: Sequence[CoilChain]
) -> List[CoilChain]:
    """
    Fallback detector: stitch contiguous short symbol_segments into open paths
    and check for repeating one-sided scalloped humps (for low-DPI polygonal coils).
    """
    tol = max(3.5, vg.avg_stroke_width * 2.0)
    # Only consider short segments not already inside an existing coil chain
    cands: List[VecSegment] = []
    for s in vg.symbol_segments:
        if _seg_len(s) > 24.0:
            continue
        sb = s.bbox
        if any(_bbox_overlap_min_ratio(sb, ex.bbox) >= 0.50 for ex in existing):
            continue
        cands.append(s)

    if len(cands) < 6:
        return []

    # Build endpoint graph using 2D spatial hash grid for O(N) performance on dense sheets
    nodes: List[List[float]] = []  # [sum_x, sum_y, count]
    grid: Dict[Tuple[int, int], List[int]] = {}
    cell = max(4.0, tol)
    seg_nodes: List[Tuple[int, int]] = []

    def _get_node(x: float, y: float) -> int:
        gx = int(math.floor(x / cell))
        gy = int(math.floor(y / cell))
        best_ni = -1
        best_d = tol
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                bucket = grid.get((gx + dx, gy + dy))
                if not bucket:
                    continue
                for ni in bucket:
                    sx, sy, cnt = nodes[ni]
                    d = math.hypot(x - sx / cnt, y - sy / cnt)
                    if d <= best_d:
                        best_d = d
                        best_ni = ni
        if best_ni >= 0:
            nodes[best_ni][0] += x
            nodes[best_ni][1] += y
            nodes[best_ni][2] += 1.0
            return best_ni
        ni = len(nodes)
        nodes.append([x, y, 1.0])
        grid.setdefault((gx, gy), []).append(ni)
        return ni

    adj: Dict[int, List[Tuple[int, int]]] = {}  # node -> [(neighbor_node, cand_idx)]
    for ci, s in enumerate(cands):
        u = _get_node(s.x1, s.y1)
        v = _get_node(s.x2, s.y2)
        seg_nodes.append((u, v))
        if u == v:
            continue
        adj.setdefault(u, []).append((v, ci))
        adj.setdefault(v, []).append((u, ci))

    node_xy = [(sx / cnt, sy / cnt) for sx, sy, cnt in nodes]

    # Trace simple maximal paths starting at degree-1 (or degree >= 3) endpoints
    used_edges: Set[int] = set()
    traced_paths: List[Tuple[List[Tuple[float, float]], List[int]]] = []

    start_nodes = [ni for ni, nbrs in adj.items() if len(nbrs) != 2]
    for sn in start_nodes:
        for nb, ci in adj.get(sn, []):
            if ci in used_edges:
                continue
            path_pts = [node_xy[sn], node_xy[nb]]
            path_segs = [cands[ci].id]
            used_edges.add(ci)
            cur = nb
            while len(adj.get(cur, [])) == 2:
                advanced = False
                for nxt, nci in adj[cur]:
                    if nci not in used_edges:
                        used_edges.add(nci)
                        path_pts.append(node_xy[nxt])
                        path_segs.append(cands[nci].id)
                        cur = nxt
                        advanced = True
                        break
                if not advanced:
                    break
            if len(path_pts) >= 6:
                traced_paths.append((path_pts, path_segs))

    out: List[CoilChain] = []
    idx = 0
    for pts, seg_ids in traced_paths:
        res = _detect_scalloped_chain_from_points(
            pts, vg.width, vg.height, is_curved=False, min_loops_non_curved=3
        )
        if res is None:
            continue
        bbox = res["bbox"]
        if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in existing):
            continue
        if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in out):
            continue
        idx += 1
        out.append(
            CoilChain(
                id=f"coil_seg_{idx}",
                axis=res["axis"],
                bulge_dir=res["bulge_dir"],
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                loop_count=res["loop_count"],
                avg_radius=res["avg_radius"],
                segment_ids=seg_ids,
                source="segments",
                confidence=res["confidence"],
            )
        )
    return out


def _has_perp_wire_or_junction_at(
    px: float, py: float, coil_axis: str, vg: VectorGraph, tol: float
) -> bool:
    """True if a perpendicular wire segment ends near (px, py) or a VecJunction sits there."""
    for j in vg.junctions:
        if math.hypot(j.x - px, j.y - py) <= tol:
            return True
    perp = "V" if coil_axis == "H" else "H"
    for w in vg.wire_segments:
        if _seg_orient(w) != perp:
            continue
        if (
            math.hypot(w.x1 - px, w.y1 - py) <= tol
            or math.hypot(w.x2 - px, w.y2 - py) <= tol
        ):
            return True
    return False


def _merge_center_tapped_chains(
    chains: List[CoilChain], vg: VectorGraph
) -> List[CoilChain]:
    """
    Merge two collinear same-bulge chains that meet end-to-end right at a
    center-tap wire / junction (when skeletonization split a center-tapped winding).
    """
    if len(chains) < 2:
        return chains

    merged = list(chains)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            for j in range(i + 1, n):
                a, b = merged[i], merged[j]
                if a.axis != b.axis or a.bulge_dir != b.bulge_dir:
                    continue
                r_min = min(a.avg_radius, b.avg_radius)
                r_max = max(a.avg_radius, b.avg_radius)
                r_avg = 0.5 * (a.avg_radius + b.avg_radius)
                if r_min / max(r_max, 1e-6) < 0.55:
                    continue
                if abs(a.baseline_coord - b.baseline_coord) > max(4.5, 0.75 * r_avg):
                    continue
                pa0, pa1 = a.primary_span
                pb0, pb1 = b.primary_span
                if pa0 > pb0:
                    a, b = b, a
                    pa0, pa1, pb0, pb1 = pb0, pb1, pa0, pa1
                gap = pb0 - pa1
                if not (-3.0 <= gap <= max(8.0, 1.5 * r_avg)):
                    continue
                mid_p = 0.5 * (pa1 + pb0)
                mid_t = 0.5 * (a.baseline_coord + b.baseline_coord)
                mx, my = (mid_p, mid_t) if a.axis == "H" else (mid_t, mid_p)
                if not _has_perp_wire_or_junction_at(mx, my, a.axis, vg, max(7.0, 1.4 * r_avg)):
                    continue

                # Merge a and b into one center-tapped CoilChain
                x0 = min(a.bbox[0], b.bbox[0])
                y0 = min(a.bbox[1], b.bbox[1])
                x1 = max(a.bbox[0] + a.bbox[2], b.bbox[0] + b.bbox[2])
                y1 = max(a.bbox[1] + a.bbox[3], b.bbox[1] + b.bbox[3])
                bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
                combined = CoilChain(
                    id=a.id,
                    axis=a.axis,
                    bulge_dir=a.bulge_dir,
                    bbox=bbox,
                    cx=x0 + 0.5 * (x1 - x0),
                    cy=y0 + 0.5 * (y1 - y0),
                    loop_count=a.loop_count + b.loop_count,
                    avg_radius=r_avg,
                    arc_ids=a.arc_ids + b.arc_ids,
                    polyline_ids=a.polyline_ids + b.polyline_ids,
                    segment_ids=a.segment_ids + b.segment_ids,
                    has_center_tap=True,
                    source=a.source,
                    confidence=max(a.confidence, b.confidence),
                )
                merged[i] = combined
                merged.pop(j)
                changed = True
                break
            if changed:
                break
    return merged


def _populate_coil_ports(chain: CoilChain, vg: VectorGraph) -> None:
    """Attach terminal end ports and optional center-tap port(s) to a CoilChain."""
    x0, y0, w, h = chain.bbox
    x1, y1 = x0 + w, y0 + h
    tol = max(11.0, 1.8 * chain.avg_radius)
    t_base = chain.baseline_coord

    if chain.axis == "H":
        end_pts = [
            ("L", float(x0), t_base),
            ("R", float(x1), t_base),
        ]
    else:
        end_pts = [
            ("T", t_base, float(y0)),
            ("B", t_base, float(y1)),
        ]

    # Candidate lead segments: all wire_segments plus short symbol_segments not belonging to the coil itself
    coil_seg_ids = set(chain.segment_ids)
    lead_candidates: List[Tuple[VecSegment, bool]] = [(s, True) for s in vg.wire_segments]
    for s in vg.symbol_segments:
        if s.id in coil_seg_ids:
            continue
        if _seg_orient(s) in ("H", "V") and _seg_len(s) >= 4.0:
            lead_candidates.append((s, False))

    ports: List[Dict[str, Any]] = []
    wired_ends = 0

    for idx_e, (side, ex, ey) in enumerate(end_pts):
        best_seg: Optional[VecSegment] = None
        best_dist = tol
        best_is_wire = False
        is_helix = chain.source == "helix"
        for seg, is_wire in lead_candidates:
            # Must extend OUTWARD from the coil (not purely inside the coil bbox)
            sx0, sx1 = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
            sy0, sy1 = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
            if sx0 >= x0 - 2 and sx1 <= x1 + 2 and sy0 >= y0 - 2 and sy1 <= y1 + 2:
                continue
            # A parallel segment acting as an end lead MUST be collinear with the
            # baseline (or within the full end edge for looped-helix coils) and extend
            # OUTWARD past this end (never a parallel core bar running alongside the body!)
            if _seg_orient(seg) == chain.axis:
                if chain.axis == "H":
                    t_ok = (y0 - 4.0 <= seg.my <= y1 + 4.0) if is_helix else (abs(seg.my - t_base) <= max(4.5, 0.7 * chain.avg_radius))
                    if not t_ok:
                        continue
                    if side == "L" and not (sx0 < x0 - 3.0 and sx1 <= x0 + max(10.0, 0.45 * w)):
                        continue
                    if side == "R" and not (sx1 > x1 + 3.0 and sx0 >= x1 - max(10.0, 0.45 * w)):
                        continue
                else:
                    t_ok = (x0 - 4.0 <= seg.mx <= x1 + 4.0) if is_helix else (abs(seg.mx - t_base) <= max(4.5, 0.7 * chain.avg_radius))
                    if not t_ok:
                        continue
                    if side == "T" and not (sy0 < y0 - 3.0 and sy1 <= y0 + max(10.0, 0.45 * h)):
                        continue
                    if side == "B" and not (sy1 > y1 + 3.0 and sy0 >= y1 - max(10.0, 0.45 * h)):
                        continue
            if is_helix:
                # For looped-helix coils, the end terminal can attach anywhere along the end edge [x0..x1] or [y0..y1]
                if chain.axis == "H":
                    d_e1 = math.hypot(seg.x1 - ex, max(y0 - seg.y1, 0.0, seg.y1 - y1))
                    d_e2 = math.hypot(seg.x2 - ex, max(y0 - seg.y2, 0.0, seg.y2 - y1))
                    d_end = min(d_e1, d_e2)
                    d_line = min(
                        _point_to_seg_dist(ex, y0, seg.x1, seg.y1, seg.x2, seg.y2),
                        _point_to_seg_dist(ex, 0.5 * (y0 + y1), seg.x1, seg.y1, seg.x2, seg.y2),
                        _point_to_seg_dist(ex, y1, seg.x1, seg.y1, seg.x2, seg.y2),
                    )
                else:
                    d_e1 = math.hypot(max(x0 - seg.x1, 0.0, seg.x1 - x1), seg.y1 - ey)
                    d_e2 = math.hypot(max(x0 - seg.x2, 0.0, seg.x2 - x1), seg.y2 - ey)
                    d_end = min(d_e1, d_e2)
                    d_line = min(
                        _point_to_seg_dist(x0, ey, seg.x1, seg.y1, seg.x2, seg.y2),
                        _point_to_seg_dist(0.5 * (x0 + x1), ey, seg.x1, seg.y1, seg.x2, seg.y2),
                        _point_to_seg_dist(x1, ey, seg.x1, seg.y1, seg.x2, seg.y2),
                    )
            else:
                d_end = min(math.hypot(seg.x1 - ex, seg.y1 - ey), math.hypot(seg.x2 - ex, seg.y2 - ey))
                d_line = _point_to_seg_dist(ex, ey, seg.x1, seg.y1, seg.x2, seg.y2)
            # Accept endpoint close to coil end, or orthogonal wire passing right by coil end
            d = d_end if d_end <= tol else (d_line if is_wire and d_line <= tol * 0.85 else 1e9)
            if d > tol:
                continue
            # Short symbol stubs (e.g. short leads < min_wire_length) only count as
            # genuine circuit leads if their far end connects to a real wire_segment
            # (prevents nearby bitmap text strokes from faking coil leads!).
            if not is_wire:
                d1 = math.hypot(seg.x1 - ex, seg.y1 - ey)
                d2 = math.hypot(seg.x2 - ex, seg.y2 - ey)
                fx, fy = (seg.x2, seg.y2) if d1 <= d2 else (seg.x1, seg.y1)
                reaches_wire = any(
                    _point_to_seg_dist(fx, fy, w_seg.x1, w_seg.y1, w_seg.x2, w_seg.y2) <= 6.5
                    for w_seg in vg.wire_segments
                )
                if not reaches_wire:
                    continue
            # Prefer real wire_segments over short symbol stubs
            score = d - (2.0 if is_wire else 0.0)
            if best_seg is None or score < best_dist:
                best_seg = seg
                best_dist = score
                best_is_wire = is_wire

        connected = best_seg is not None
        px_out, py_out = ex, ey
        if is_helix and best_seg is not None:
            # Place helix port at the actual wire contact coordinate along the coil end edge
            if chain.axis == "H":
                py_out = max(float(y0), min(float(y1), best_seg.my if _seg_orient(best_seg) == "H" else py_out))
            else:
                px_out = max(float(x0), min(float(x1), best_seg.mx if _seg_orient(best_seg) == "V" else px_out))

        if connected:
            wired_ends += 1
        port: Dict[str, Any] = {
            "name": f"p{idx_e}",
            "side": side,
            "x": round(px_out, 1),
            "y": round(py_out, 1),
            "label": str(idx_e + 1),
            "connected": connected,
            "source": "magnetic_detector",
        }
        if best_seg is not None:
            port["wire_id"] = best_seg.id
        ports.append(port)

    # Detect center tap(s): perpendicular wire terminating on the interior of the coil
    perp_orient = "V" if chain.axis == "H" else "H"
    p0, p1 = chain.primary_span
    p_len = max(1.0, p1 - p0)
    tap_margin_p = 0.14 * p_len
    tap_tol_t = max(8.0, 1.3 * chain.avg_radius)

    ct_ports: List[Dict[str, Any]] = []
    for w in vg.wire_segments:
        if _seg_orient(w) != perp_orient:
            continue
        if chain.axis == "H":
            # Vertical wire meeting coil interior x in [p0 + margin, p1 - margin]
            if not (p0 + tap_margin_p <= w.mx <= p1 - tap_margin_p):
                continue
            wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
            # Wire must terminate near the coil (not pass completely far across both sides unless junction!)
            ends_near_top = abs(wy1 - y0) <= tap_tol_t and wy0 < y0 - 4.0
            ends_near_bot = abs(wy0 - y1) <= tap_tol_t and wy1 > y1 + 4.0
            ends_near_base = (
                (abs(wy1 - t_base) <= tap_tol_t and wy0 < t_base - 4.0)
                or (abs(wy0 - t_base) <= tap_tol_t and wy1 > t_base + 4.0)
            )
            if ends_near_base or ends_near_top or ends_near_bot:
                side = "T" if wy0 < chain.cy else "B"
                ct_ports.append({
                    "name": "tap",
                    "side": side,
                    "x": round(w.mx, 1),
                    "y": round(t_base, 1),
                    "label": "CT",
                    "connected": True,
                    "is_middle_tap": True,
                    "source": "magnetic_detector",
                    "wire_id": w.id,
                })
        else:
            # Horizontal wire meeting vertical coil interior y in [p0 + margin, p1 - margin]
            if not (p0 + tap_margin_p <= w.my <= p1 - tap_margin_p):
                continue
            wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
            ends_near_left = abs(wx1 - x0) <= tap_tol_t and wx0 < x0 - 4.0
            ends_near_right = abs(wx0 - x1) <= tap_tol_t and wx1 > x1 + 4.0
            ends_near_base = (
                (abs(wx1 - t_base) <= tap_tol_t and wx0 < t_base - 4.0)
                or (abs(wx0 - t_base) <= tap_tol_t and wx1 > t_base + 4.0)
            )
            if ends_near_base or ends_near_left or ends_near_right:
                side = "L" if wx0 < chain.cx else "R"
                ct_ports.append({
                    "name": "tap",
                    "side": side,
                    "x": round(t_base, 1),
                    "y": round(w.my, 1),
                    "label": "CT",
                    "connected": True,
                    "is_middle_tap": True,
                    "source": "magnetic_detector",
                    "wire_id": w.id,
                })

    # Deduplicate center taps within 8px
    uniq_ct: List[Dict[str, Any]] = []
    for p in ct_ports:
        if all(math.hypot(p["x"] - u["x"], p["y"] - u["y"]) >= 8.0 for u in uniq_ct):
            uniq_ct.append(p)

    if uniq_ct:
        chain.has_center_tap = True
        ports.extend(uniq_ct)

    chain.ports = ports
    chain.end_wire_count = wired_ends


def _detect_hump_polyline_chains(
    vg: VectorGraph, existing: Sequence[CoilChain]
) -> List[CoilChain]:
    """
    Detect low-DPI coils whose skeleton was split at every loop cusp into
    >= 3 repeating collinear single-hump VecPolylines (common in small GIFs like
    te_BlockingOscillator.gif where each shallow loop is an 8x3 px 4-point hump).
    """
    # Classify candidate single-hump polylines by (axis, bulge_dir)
    cands_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    for pl in vg.polylines:
        if pl.closed or len(pl.points) < 3 or len(pl.points) > 12:
            continue
        bx, by, bw, bh = pl.bbox
        if bw <= 0 or bh <= 0:
            continue
        if any(_bbox_overlap_min_ratio(pl.bbox, ex.bbox) >= 0.45 for ex in existing):
            continue

        pts = pl.points
        # Horizontal hump candidate: wider than tall (5..26 x 2..16)
        if 5 <= bw <= 26 and 2 <= bh <= 16 and bw >= bh:
            x_span_ep = abs(pts[-1][0] - pts[0][0])
            if x_span_ep >= 0.65 * bw and abs(pts[-1][1] - pts[0][1]) <= max(2.5, 0.60 * bh):
                # Pick interior point closest to horizontal center vs mean of remaining points
                x_mid = bx + 0.5 * bw
                center_idx = min(range(len(pts)), key=lambda k: abs(pts[k][0] - x_mid))
                if abs(pts[center_idx][0] - x_mid) <= 0.28 * bw and len(pts) >= 3:
                    y_center = pts[center_idx][1]
                    other_ys = [pts[k][1] for k in range(len(pts)) if k != center_idx]
                    mean_other = sum(other_ys) / len(other_ys)
                    delta = y_center - mean_other
                    if delta >= max(1.2, 0.45 * bh):
                        bdir = "D"
                    elif -delta >= max(1.2, 0.45 * bh):
                        bdir = "U"
                    else:
                        bdir = ""
                    if bdir:
                        cands_by_key.setdefault(("H", bdir), []).append({
                            "pl": pl,
                            "p": bx + 0.5 * bw,
                            "t": by + 0.5 * bh,
                            "w": float(bw),
                            "h": float(bh),
                            "p0": float(bx),
                            "p1": float(bx + bw),
                        })
                        continue

        # Vertical hump candidate: taller than wide (2..16 x 5..26)
        if 5 <= bh <= 26 and 2 <= bw <= 16 and bh >= bw:
            y_span_ep = abs(pts[-1][1] - pts[0][1])
            if y_span_ep >= 0.65 * bh and abs(pts[-1][0] - pts[0][0]) <= max(2.5, 0.60 * bw):
                y_mid = by + 0.5 * bh
                center_idx = min(range(len(pts)), key=lambda k: abs(pts[k][1] - y_mid))
                if abs(pts[center_idx][1] - y_mid) <= 0.28 * bh and len(pts) >= 3:
                    x_center = pts[center_idx][0]
                    other_xs = [pts[k][0] for k in range(len(pts)) if k != center_idx]
                    mean_other = sum(other_xs) / len(other_xs)
                    delta = x_center - mean_other
                    if delta >= max(1.2, 0.45 * bw):
                        bdir = "R"
                    elif -delta >= max(1.2, 0.45 * bw):
                        bdir = "L"
                    else:
                        bdir = ""
                    if bdir:
                        cands_by_key.setdefault(("V", bdir), []).append({
                            "pl": pl,
                            "p": by + 0.5 * bh,
                            "t": bx + 0.5 * bw,
                            "w": float(bh),
                            "h": float(bw),
                            "p0": float(by),
                            "p1": float(by + bh),
                        })

    out: List[CoilChain] = []
    idx = 0
    for (axis, bdir), group in cands_by_key.items():
        if len(group) < 3:
            continue
        group.sort(key=lambda item: (item["p"], item["t"]))
        n = len(group)
        best_next: Dict[int, Tuple[int, float]] = {}
        for i in range(n):
            gi = group[i]
            best_j = -1
            best_cost = 1e9
            for j in range(i + 1, n):
                gj = group[j]
                dp = gj["p"] - gi["p"]
                avg_w = 0.5 * (gi["w"] + gj["w"])
                avg_h = 0.5 * (gi["h"] + gj["h"])
                if dp > 2.2 * max(gi["w"], 18.0):
                    if dp > 50.0:
                        break
                if min(gi["w"], gj["w"]) / max(gi["w"], gj["w"]) < 0.60:
                    continue
                if min(gi["h"], gj["h"]) / max(gi["h"], gj["h"]) < 0.55:
                    continue
                dt = abs(gj["t"] - gi["t"])
                if dt > max(2.5, 0.60 * avg_h):
                    continue
                gap = gj["p0"] - gi["p1"]
                if not (-2.0 <= gap <= max(4.5, 0.55 * avg_w)):
                    continue
                if not (0.75 * avg_w <= dp <= 1.60 * avg_w):
                    continue
                cost = abs(dp - avg_w) / max(avg_w, 2.0) + 1.5 * dt
                if cost < best_cost:
                    best_cost = cost
                    best_j = j
            if best_j >= 0:
                best_next[i] = (best_j, best_cost)

        best_prev: Dict[int, Tuple[int, float]] = {}
        for i, (j, cost) in best_next.items():
            if j not in best_prev or cost < best_prev[j][1]:
                best_prev[j] = (i, cost)

        next_link: Dict[int, int] = {}
        has_pred: Set[int] = set()
        for j, (i, _) in best_prev.items():
            if best_next.get(i, (-1, 0.0))[0] == j:
                next_link[i] = j
                has_pred.add(j)

        visited: Set[int] = set()
        for i in range(n):
            if i in visited or i in has_pred:
                continue
            seq_idx = [i]
            cur = i
            while cur in next_link and next_link[cur] not in visited:
                cur = next_link[cur]
                seq_idx.append(cur)
            for k in seq_idx:
                visited.add(k)
            if len(seq_idx) < 3:
                continue

            items = [group[k] for k in seq_idx]
            x0 = min(it["pl"].bbox[0] for it in items)
            y0 = min(it["pl"].bbox[1] for it in items)
            x1 = max(it["pl"].bbox[0] + it["pl"].bbox[2] for it in items)
            y1 = max(it["pl"].bbox[1] + it["pl"].bbox[3] for it in items)
            bbox = _clamp_bbox(x0, y0, x1, y1, vg.width, vg.height, pad=0)
            if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in existing):
                continue
            if any(_bbox_overlap_min_ratio(bbox, ex.bbox) >= 0.35 for ex in out):
                continue

            avg_r = max(2.5, 0.5 * _median([it["w"] for it in items]))
            idx += 1
            out.append(
                CoilChain(
                    id=f"coil_hump_{idx}",
                    axis=axis,
                    bulge_dir=bdir,
                    bbox=bbox,
                    cx=bbox[0] + 0.5 * bbox[2],
                    cy=bbox[1] + 0.5 * bbox[3],
                    loop_count=len(items),
                    avg_radius=avg_r,
                    polyline_ids=[it["pl"].id for it in items],
                    source="polyline",
                    confidence=min(0.92, 0.76 + 0.03 * len(items)),
                )
            )
    return out


def _is_zigzag_resistor_chain(chain: CoilChain, vg: VectorGraph) -> bool:
    """
    Reject US zig-zag resistors masquerading as a coil chain!
    Two exact physical signatures distinguish a zig-zag resistor from a one-sided coil:
      1. Interleaved opposite-bulge VecArcs overlapping the SAME transverse footprint
         (e.g. L-R-L-R rounded zig-zag tips along the same centerline).
      2. >= 3 long alternating-slope diagonal symbol_segments spanning across the
         full transverse width of the candidate bbox.
    """
    opp_map = {"U": "D", "D": "U", "L": "R", "R": "L"}
    opp_dir = opp_map.get(chain.bulge_dir, "")
    bx, by, bw, bh = chain.bbox
    r = max(3.0, chain.avg_radius)

    # Check 1: Interleaved opposite-bulge arcs overlapping this chain's OWN transverse footprint
    # (Unlike a transformer's opposing second coil, which sits transversely separated, AND unlike
    # tiny cusp arcs nestled in the valleys between adjacent loops of a real coil!)
    opp_overlap_count = 0
    for a in vg.arcs:
        if a.id in chain.arc_ids:
            continue
        if _arc_bulge_dir(a) != opp_dir:
            continue
        # Tiny valley-cusp arcs (smaller radius or shallow span) inside a real coil are NOT zig-zag tips!
        if a.radius < 0.85 * r:
            continue
        ax0, ay0, ax1, ay1 = _arc_extents(a)
        if chain.axis == "V":
            # Must sit axially inside/adjacent to the chain AND extend onto the OPPOSITE side of baseline
            if not (by - r <= a.cy <= by + bh + r):
                continue
            ov_x = max(0.0, min(ax1, bx + bw) - max(ax0, bx))
            min_w = max(1.0, min(ax1 - ax0, float(bw)))
            extends_opp = (
                (ax0 < bx - 0.35 * r) if chain.bulge_dir == "R" else (ax1 > bx + bw + 0.35 * r)
            )
            if ov_x / min_w >= 0.40 and extends_opp:
                opp_overlap_count += 1
        else:
            if not (bx - r <= a.cx <= bx + bw + r):
                continue
            ov_y = max(0.0, min(ay1, by + bh) - max(ay0, by))
            min_h = max(1.0, min(ay1 - ay0, float(bh)))
            extends_opp = (
                (ay0 < by - 0.35 * r) if chain.bulge_dir == "D" else (ay1 > by + bh + 0.35 * r)
            )
            if ov_y / min_h >= 0.40 and extends_opp:
                opp_overlap_count += 1
    if opp_overlap_count >= 1 and (chain.loop_count <= 3 or opp_overlap_count >= 2):
        return True

    # Check 2: Alternating-slope long zig-zag diagonal symbol_segments inside padded bbox
    own_seg_ids = set(chain.segment_ids)
    pad = max(6.0, 1.2 * min(r, 16.0))
    px0, py0, px1, py1 = bx - pad, by - pad, bx + bw + pad, by + bh + pad
    if chain.source == "arcs" and chain.loop_count >= 3 and chain.perp_width <= 1.6 * r:
        # Real multi-arc coil: only reject if truly long full-width zig-zag diagonals span beyond the coil's shallow loops
        min_diag_len = max(14.0, 1.85 * r)
        min_perp_span = max(10.0, 1.25 * chain.perp_width)
    else:
        min_diag_len = max(10.0, 1.15 * min(r, 16.0))
        min_perp_span = 0.70 * chain.perp_width

    pos_slopes = 0
    neg_slopes = 0
    for s in vg.symbol_segments:
        if s.id in own_seg_ids or _seg_orient(s) != "D":
            continue
        slen = _seg_len(s)
        if slen < min_diag_len:
            continue
        if not (px0 <= s.mx <= px1 and py0 <= s.my <= py1):
            continue
        dx = s.x2 - s.x1
        dy = s.y2 - s.y1
        if abs(dx) < 2.0 or abs(dy) < 2.0:
            continue
        ang = math.degrees(math.atan2(abs(dy), abs(dx)))
        if not (15.0 <= ang <= 75.0):
            continue
        perp_span = abs(dx) if chain.axis == "V" else abs(dy)
        if perp_span < min_perp_span:
            continue
        if (dx * dy) > 0:
            pos_slopes += 1
        else:
            neg_slopes += 1

    if pos_slopes >= 1 and neg_slopes >= 1 and (pos_slopes + neg_slopes) >= 3:
        return True

    # Check 3: Reject spurious arcs/humps overlapping a large op-amp/diode VecTriangle
    for tri in vg.triangles:
        if tri.area < 150.0:
            continue
        tbx, tby, tbw, tbh = tri.bbox
        if tbw <= 0 or tbh <= 0 and tri.vertices:
            xs = [v[0] for v in tri.vertices]
            ys = [v[1] for v in tri.vertices]
            tbx, tby = int(min(xs)), int(min(ys))
            tbw, tbh = max(1, int(max(xs) - tbx)), max(1, int(max(ys) - tby))
        if _bbox_overlap_min_ratio(chain.bbox, (tbx, tby, tbw, tbh)) >= 0.35:
            return True

    # Check 4: Reject tiny micro-arcs sitting directly on a solid multi-pin DIP IC package border
    # (prevents dense service-manual IC pin-row text/notches from stealing DIP ICs as 2-loop inductors!)
    for r_box in vg.rects:
        if r_box.is_dashed or r_box.pin_count < 4:
            continue
        rb = (r_box.x - 3, r_box.y - 3, r_box.w + 6, r_box.h + 6)
        if _bbox_overlap_min_ratio(chain.bbox, rb) >= 0.45:
            return True

    return False


def detect_coil_chains(vg: VectorGraph) -> List[CoilChain]:
    """
    Detect individual coil windings from VectorGraph primitives:
    1. Collinear trains of >= 2 same-side semicircular VecArcs.
    2. Scalloped one-sided loop patterns in VecPolylines (0 zig-zag crossings).
    3. Repeating collinear single-hump VecPolylines (split at cusps on low-DPI scans).
    4. Scalloped loop patterns stitched from short symbol_segments.
    """
    chains = _detect_arc_coil_chains(vg)
    chains.extend(_detect_polyline_coil_chains(vg, chains))
    chains.extend(_detect_hump_polyline_chains(vg, chains))
    chains.extend(_detect_segment_stitched_coil_chains(vg, chains))
    chains = [ch for ch in chains if not _is_zigzag_resistor_chain(ch, vg)]
    chains = _merge_center_tapped_chains(chains, vg)

    for idx, ch in enumerate(chains, start=1):
        ch.id = f"coil_{idx}"
        _populate_coil_ports(ch, vg)

    return chains


# ---------------------------------------------------------------------------
# 2. Core Bars, Tuning Arrows, and Dashed RF Shield Cans
# ---------------------------------------------------------------------------

def _find_rf_shield_rects(
    vg: VectorGraph, chains: Sequence[CoilChain]
) -> List[VecRect]:
    """Find small/medium dashed shield cans that tightly enclose coils (excluding huge PCB borders)."""
    img_area = float(max(1, vg.width * vg.height))
    out: List[VecRect] = []
    for r in vg.rects:
        if not r.is_dashed:
            continue
        if r.w < 18 or r.h < 18:
            continue
        if (r.w * r.h) > 0.14 * img_area or max(r.w, r.h) > 280:
            continue
        # Must enclose at least 1 coil chain
        enclosed = [
            ch for ch in chains
            if (r.x - 4 <= ch.cx <= r.x + r.w + 4) and (r.y - 4 <= ch.cy <= r.y + r.h + 4)
        ]
        if not enclosed:
            continue
        # Reject module frames containing many transistors/sources or an IC
        hollow_circles = sum(
            1 for c in vg.circles
            if not c.is_filled_dot and c.radius >= 10.0
            and (r.x <= c.cx <= r.x + r.w) and (r.y <= c.cy <= r.y + r.h)
        )
        if hollow_circles >= 3:
            continue
        inner_ics = sum(
            1 for r2 in vg.rects
            if r2.id != r.id and not r2.is_dashed and r2.pin_count >= 4
            and r2.x >= r.x and r2.y >= r.y
            and r2.x + r2.w <= r.x + r.w and r2.y + r2.h <= r.y + r.h
        )
        if inner_ics >= 1:
            continue
        out.append(r)
    return out


def _analyze_core_in_region(
    vg: VectorGraph,
    axis: str,
    region_bbox: Tuple[float, float, float, float],
    coil_bboxes: Sequence[Tuple[int, int, int, int]],
    ref_length: float,
    exclude_seg_ids: Set[int],
    shield_rects: Sequence[VecRect],
    *,
    strict_between_strip: Optional[Tuple[float, float]] = None,
) -> CoreAnalysis:
    """
    Detect solid iron core bars, dashed ferrite core bars, ferrite rod rects,
    and diagonal variable-tuning arrows in `region_bbox`.
    """
    rx0, ry0, rx1, ry1 = region_bbox
    all_segs = _all_segments(vg)
    analysis = CoreAnalysis()

    # Helper to test if a segment lies inside any coil's own body (shouldn't treat coil scallops as core)
    def _inside_coil_body(s: VecSegment) -> bool:
        for bx, by, bw, bh in coil_bboxes:
            if (
                bx - 1.5 <= s.mx <= bx + bw + 1.5
                and by - 1.5 <= s.my <= by + bh + 1.5
                and _seg_fraction_in_box(s, bx - 1.5, by - 1.5, bx + bw + 1.5, by + bh + 1.5) >= 0.70
            ):
                return True
        return False

    solid_cands: List[VecSegment] = []
    dash_cands: List[VecSegment] = []

    for s in all_segs:
        if s.id in exclude_seg_ids:
            continue
        if _seg_orient(s) != axis:
            continue
        if any(_on_rect_border(s, sr, tol=4.5) for sr in shield_rects):
            continue
        if _inside_coil_body(s):
            continue

        # Transverse position must fall inside region (and optional between-coils strip)
        t_coord = s.my if axis == "H" else s.mx
        t_lo = ry0 if axis == "H" else rx0
        t_hi = ry1 if axis == "H" else rx1
        if not (t_lo <= t_coord <= t_hi):
            continue
        if strict_between_strip is not None:
            if not (strict_between_strip[0] <= t_coord <= strict_between_strip[1]):
                continue

        # Axial overlap with region
        p_lo = rx0 if axis == "H" else ry0
        p_hi = rx1 if axis == "H" else ry1
        sp0 = min(s.x1, s.x2) if axis == "H" else min(s.y1, s.y2)
        sp1 = max(s.x1, s.x2) if axis == "H" else max(s.y1, s.y2)
        slen = _seg_len(s)
        ov = max(0.0, min(sp1, p_hi) - max(sp0, p_lo))
        if ov <= 0.0:
            continue

        # Count perpendicular wire connections
        touches = _count_perp_wire_touches(s, vg.wire_segments, tol=4.5)

        # Short floating segments -> candidate ferrite dashes
        if slen >= 2.0 and slen <= max(24.0, 0.45 * ref_length) and touches == 0:
            if ov >= 0.65 * slen:
                dash_cands.append(s)

        # Longer parallel segments -> candidate solid iron core bars
        min_solid_len = max(12.0, 0.45 * ref_length)
        max_solid_len = max(2.8 * ref_length, ref_length + 90.0)
        if min_solid_len <= slen <= max_solid_len and ov >= 0.50 * min(slen, p_hi - p_lo):
            # Floating bar (0 touches) is strongest; allow 1 touch (grounded core) if length matches coil span
            is_within_axial = sp0 >= p_lo - 22.0 and sp1 <= p_hi + 22.0
            if touches == 0 or (touches == 1 and is_within_axial and slen <= 1.85 * ref_length):
                solid_cands.append(s)

    # Deduplicate near-identical solid core bars (e.g. double LSD edges on 2px stroke)
    dedup_t_tol = max(2.6, vg.avg_stroke_width * 1.8)
    solid_cands.sort(key=lambda s: -_seg_len(s))
    solid_kept: List[VecSegment] = []
    for s in solid_cands:
        t_s = s.my if axis == "H" else s.mx
        dup = False
        for k in solid_kept:
            t_k = k.my if axis == "H" else k.mx
            if abs(t_s - t_k) < dedup_t_tol:
                dup = True
                break
        if not dup:
            solid_kept.append(s)

    # Cluster dash candidates into collinear dashed runs
    used_dash_ids: Set[int] = set()
    # Don't reuse segments already accepted as solid core bars
    solid_ids = {s.id for s in solid_kept}
    dash_pool = [s for s in dash_cands if s.id not in solid_ids and _seg_len(s) >= 3.0]
    dash_pool.sort(key=lambda s: (s.my if axis == "H" else s.mx, min(s.x1, s.x2) if axis == "H" else min(s.y1, s.y2)))

    def _accept_dash_run(run: List[VecSegment]) -> bool:
        if len(run) < 2:
            return False
        lens = [_seg_len(d) for d in run]
        if min(lens) / max(max(lens), 1e-6) < 0.45:
            return False
        p_span = (
            (max(max(d.x1, d.x2) for d in run) - min(min(d.x1, d.x2) for d in run))
            if axis == "H"
            else (max(max(d.y1, d.y2) for d in run) - min(min(d.y1, d.y2) for d in run))
        )
        if p_span < max(12.0, 0.35 * ref_length):
            return False
        # A 2-dash run must have a tight, regular gap (rejects two random text fragments!)
        if len(run) == 2:
            prev, nxt = run[0], run[1]
            prev_end = max(prev.x1, prev.x2) if axis == "H" else max(prev.y1, prev.y2)
            nxt_start = min(nxt.x1, nxt.x2) if axis == "H" else min(nxt.y1, nxt.y2)
            gap = nxt_start - prev_end
            if gap > 1.35 * min(lens):
                return False
        return True

    dash_runs: List[List[VecSegment]] = []
    for s in dash_pool:
        if s.id in used_dash_ids:
            continue
        t_ref = s.my if axis == "H" else s.mx
        collinear = [
            d for d in dash_pool
            if d.id not in used_dash_ids and abs((d.my if axis == "H" else d.mx) - t_ref) <= 3.0
        ]
        collinear.sort(key=lambda d: min(d.x1, d.x2) if axis == "H" else min(d.y1, d.y2))

        # Split into contiguous dash trains with regular inter-dash gaps
        cur_run: List[VecSegment] = [collinear[0]]
        for nxt in collinear[1:]:
            prev = cur_run[-1]
            prev_end = max(prev.x1, prev.x2) if axis == "H" else max(prev.y1, prev.y2)
            nxt_start = min(nxt.x1, nxt.x2) if axis == "H" else min(nxt.y1, nxt.y2)
            gap = nxt_start - prev_end
            max_gap = min(max(12.0, 1.8 * max(_seg_len(prev), _seg_len(nxt))), max(18.0, 0.45 * ref_length))
            if 1.5 <= gap <= max_gap:
                cur_run.append(nxt)
            else:
                if _accept_dash_run(cur_run):
                    dash_runs.append(cur_run)
                    used_dash_ids.update(d.id for d in cur_run)
                cur_run = [nxt]
        if _accept_dash_run(cur_run):
            dash_runs.append(cur_run)
            used_dash_ids.update(d.id for d in cur_run)

    # Check for elongated floating ferrite-rod VecRects parallel to axis
    rod_rects: List[VecRect] = []
    for r in vg.rects:
        if r.is_dashed or r.pin_count > 0:
            continue
        r_is_h = r.w >= 2.8 * r.h and r.h <= 14
        r_is_v = r.h >= 2.8 * r.w and r.w <= 14
        if (axis == "H" and not r_is_h) or (axis == "V" and not r_is_v):
            continue
        rcx, rcy = r.x + 0.5 * r.w, r.y + 0.5 * r.h
        if rx0 <= rcx <= rx1 and ry0 <= rcy <= ry1:
            r_len = float(r.w if axis == "H" else r.h)
            if r_len >= max(14.0, 0.55 * ref_length):
                rod_rects.append(r)

    # Check for diagonal variable-tuning arrow crossing across the core/coil region
    # (Must cross through the core/coils, NOT an external callout pointer or a short coil-loop chord!)
    cx_reg = 0.5 * (rx0 + rx1)
    cy_reg = 0.5 * (ry0 + ry1)
    reg_w = max(1.0, rx1 - rx0)
    reg_h = max(1.0, ry1 - ry0)
    min_trans = min(reg_w, reg_h)
    min_tuning_len = max(16.0, 0.72 * min_trans) if (solid_kept or dash_runs) else max(14.0, 0.55 * min_trans)
    tuning_segs: List[VecSegment] = []
    for s in all_segs:
        if s.id in exclude_seg_ids:
            continue
        if _seg_orient(s) != "D":
            continue
        slen = _seg_len(s)
        if slen < min_tuning_len or slen > max(2.8 * max(reg_w, reg_h), 140.0):
            continue
        # Reject short diagonal chords lying strictly inside a single coil winding's bbox
        if any(
            (cb[0] - 4 <= min(s.x1, s.x2) and max(s.x1, s.x2) <= cb[0] + cb[2] + 4
             and cb[1] - 4 <= min(s.y1, s.y2) and max(s.y1, s.y2) <= cb[1] + cb[3] + 4)
            for cb in coil_bboxes
        ):
            continue
        ang = math.degrees(math.atan2(abs(s.y2 - s.y1), abs(s.x2 - s.x1)))
        if not (18.0 <= ang <= 72.0):
            continue
        if not _seg_intersects_box(s, rx0, ry0, rx1, ry1):
            continue
        # Must traverse a substantial portion inside the region (rejects external text pointer lines!)
        frac_in = _seg_fraction_in_box(s, rx0 - 6.0, ry0 - 6.0, rx1 + 6.0, ry1 + 6.0)
        dist_center = _point_to_seg_dist(cx_reg, cy_reg, s.x1, s.y1, s.x2, s.y2)
        if frac_in >= 0.45 and dist_center <= 0.40 * max(reg_w, reg_h):
            tuning_segs.append(s)

    analysis.solid_segments = solid_kept
    analysis.dashed_runs = dash_runs
    analysis.rod_rects = rod_rects
    analysis.tuning_segments = tuning_segs

    # Classify core type: solid iron bars beat stray 2-dash fragments; strong
    # multi-dash ferrite runs (>= 3 dashes) or pure dashed runs classify as ferrite.
    strong_dash_runs = [r for r in dash_runs if len(r) >= 3]
    if strong_dash_runs and not solid_kept:
        base_type = "ferrite"
        bar_cnt = len(dash_runs)
    elif solid_kept and not strong_dash_runs:
        base_type = "iron"
        bar_cnt = len(solid_kept)
    elif dash_runs:
        base_type = "ferrite"
        bar_cnt = len(dash_runs)
    elif solid_kept:
        base_type = "iron"
        bar_cnt = len(solid_kept)
    elif rod_rects:
        base_type = "ferrite"
        bar_cnt = len(rod_rects)
    else:
        base_type = "air"
        bar_cnt = 0

    analysis.base_core_type = base_type
    if tuning_segs:
        analysis.core_type = "variable"
        analysis.core_bar_count = bar_cnt
    else:
        analysis.core_type = base_type
        analysis.core_bar_count = bar_cnt

    return analysis


# ---------------------------------------------------------------------------
# 3. Multi-Coil Transformer Grouping
# ---------------------------------------------------------------------------

def _has_obstructing_symbol_between(
    vg: VectorGraph,
    a: CoilChain,
    b: CoilChain,
) -> bool:
    """True if a large unrelated circle or triangle sits directly between coils a and b."""
    ax0, ay0, aw, ah = a.bbox
    bx0, by0, bw, bh = b.bbox
    if a.axis == "V":
        # Strip horizontally between left coil and right coil
        x_lo = min(ax0 + aw, bx0 + bw)
        x_hi = max(ax0, bx0)
        y_lo = max(ay0, by0)
        y_hi = min(ay0 + ah, by0 + bh)
    else:
        x_lo = max(ax0, bx0)
        x_hi = min(ax0 + aw, bx0 + bw)
        y_lo = min(ay0 + ah, by0 + bh)
        y_hi = max(ay0, by0)
    if x_hi <= x_lo or y_hi <= y_lo:
        return False
    for c in vg.circles:
        if not c.is_filled_dot and c.radius >= 9.0:
            if x_lo <= c.cx <= x_hi and y_lo <= c.cy <= y_hi:
                return True
    for t in vg.triangles:
        if t.area >= 180.0 and x_lo <= t.cx <= x_hi and y_lo <= t.cy <= y_hi:
            return True
    return False


def _label_transformer_ports(
    group: List[CoilChain], axis: str
) -> List[Dict[str, Any]]:
    """
    Collect and label all winding ports across a grouped multi-coil transformer:
    Primary windings -> P1, P2 (, P3, P4 ...), Secondary windings -> S1, S2 (, S3, S4 ...),
    plus center taps P_CT / S_CT.
    """
    # Partition into side A (left for V-axis, top for H-axis) vs side B (right / bottom)
    trans_coords = [ch.cx if axis == "V" else ch.cy for ch in group]
    mid_t = 0.5 * (min(trans_coords) + max(trans_coords))

    primary_coils: List[CoilChain] = []
    secondary_coils: List[CoilChain] = []
    for ch, tc in zip(group, trans_coords):
        if tc <= mid_t + 1e-3:
            primary_coils.append(ch)
        else:
            secondary_coils.append(ch)

    # Edge case: all collinear on same side -> first is primary, rest are secondary
    if not secondary_coils:
        ordered = sorted(group, key=lambda c: c.cy if axis == "V" else c.cx)
        primary_coils = [ordered[0]]
        secondary_coils = ordered[1:]
    else:
        primary_coils.sort(key=lambda c: (c.cy, c.cx) if axis == "V" else (c.cx, c.cy))
        secondary_coils.sort(key=lambda c: (c.cy, c.cx) if axis == "V" else (c.cx, c.cy))

    all_ports: List[Dict[str, Any]] = []

    p_idx = 1
    for wi, ch in enumerate(primary_coils):
        for p in ch.ports:
            cp = dict(p)
            cp["coil_id"] = ch.id
            cp["winding_role"] = "primary"
            cp["winding_index"] = wi
            if cp.get("label") == "CT":
                cp["label"] = "P_CT" if len(primary_coils) == 1 else f"P{wi + 1}_CT"
            else:
                cp["label"] = f"P{p_idx}"
                p_idx += 1
            all_ports.append(cp)

    s_idx = 1
    for wi, ch in enumerate(secondary_coils):
        for p in ch.ports:
            cp = dict(p)
            cp["coil_id"] = ch.id
            cp["winding_role"] = "secondary"
            cp["winding_index"] = wi
            if cp.get("label") == "CT":
                cp["label"] = "S_CT" if len(secondary_coils) == 1 else f"S{wi + 1}_CT"
            else:
                cp["label"] = f"S{s_idx}"
                s_idx += 1
            all_ports.append(cp)

    return all_ports


def group_transformers(
    chains: List[CoilChain],
    vg: VectorGraph,
) -> Tuple[List[DetectedElement], Set[str]]:
    """
    Group magnetically coupled parallel/stacked CoilChains (2, 3, 4+ windings +
    core bars + optional dashed RF shield box) into unified transformer elements.

    Returns:
        (transformer_elements, consumed_coil_ids)
    """
    n = len(chains)
    if n < 2:
        return [], set()

    shield_rects = _find_rf_shield_rects(vg, chains)
    coil_seg_ids: Set[int] = set()
    for ch in chains:
        coil_seg_ids.update(ch.segment_ids)
        for p in ch.ports:
            if "wire_id" in p:
                coil_seg_ids.add(int(p["wire_id"]))

    adj: Dict[int, Set[int]] = {i: set() for i in range(n)}

    # --- Coupling Rule 1: Pairwise parallel proximity / core-bar bridge / shared shield ---
    for i in range(n):
        for j in range(i + 1, n):
            a, b = chains[i], chains[j]
            if a.axis != b.axis:
                continue
            axis = a.axis
            pa0, pa1 = a.primary_span
            pb0, pb1 = b.primary_span
            ta0, ta1 = a.perp_span
            tb0, tb1 = b.perp_span

            t_a = a.cy if axis == "H" else a.cx
            t_b = b.cy if axis == "H" else b.cx
            perp_sep = abs(t_a - t_b)
            perp_edge_gap = max(0.0, max(ta0, tb0) - min(ta1, tb1))

            # Effective coil thickness perpendicular to winding axis
            w_a = max(a.perp_width, a.avg_radius)
            w_b = max(b.perp_width, b.avg_radius)
            max_w = max(w_a, w_b, 4.0)

            axial_ov = max(0.0, min(pa1, pb1) - max(pa0, pb0))
            min_len = max(1.0, min(a.primary_length, b.primary_length))
            overlap_ratio = axial_ov / min_len

            if overlap_ratio < 0.35:
                continue
            # Must be separated perpendicularly (not collinear on the exact same line)
            if perp_sep < 0.9 * max_w:
                continue

            # Check shared dashed shield box
            shared_shield = any(
                (sr.x - 4 <= a.cx <= sr.x + sr.w + 4 and sr.y - 4 <= a.cy <= sr.y + sr.h + 4)
                and (sr.x - 4 <= b.cx <= sr.x + sr.w + 4 and sr.y - 4 <= b.cy <= sr.y + sr.h + 4)
                for sr in shield_rects
            )

            # Quick reject if way too far apart even with core/shield
            max_possible_sep = max(6.8 * max_w, 90.0) if shared_shield else max(6.0 * max_w, 80.0)
            if perp_sep > max_possible_sep:
                continue

            # Check whether parallel core bars lie in the strip between a and b
            t_lo = min(t_a, t_b)
            t_hi = max(t_a, t_b)
            p_lo = min(pa0, pb0) - 6.0
            p_hi = max(pa1, pb1) + 6.0
            between_box = (p_lo, t_lo, p_hi, t_hi) if axis == "H" else (t_lo, p_lo, t_hi, p_hi)
            strip_core = _analyze_core_in_region(
                vg,
                axis,
                between_box,
                [a.bbox, b.bbox],
                min_len,
                coil_seg_ids,
                shield_rects,
                strict_between_strip=(t_lo - 1.0, t_hi + 1.0),
            )
            has_core_between = strip_core.core_type != "air"

            if has_core_between or shared_shield:
                if perp_sep <= max(6.2 * max_w, 85.0):
                    adj[i].add(j)
                    adj[j].add(i)
            else:
                # Air-core coupling: strict 1.2..5.5 x max_coil_width and no obstructing symbol
                if 1.2 * max_w <= perp_sep <= 5.5 * max_w and perp_edge_gap <= 55.0:
                    if not _has_obstructing_symbol_between(vg, a, b):
                        adj[i].add(j)
                        adj[j].add(i)

    # --- Coupling Rule 2: Shared long continuous core bar bridging stacked/split windings ---
    all_segs = _all_segments(vg)
    for s in all_segs:
        if s.id in coil_seg_ids:
            continue
        orient = _seg_orient(s)
        if orient not in ("H", "V"):
            continue
        slen = _seg_len(s)
        if slen < 22.0:
            continue
        if any(_on_rect_border(s, sr, tol=4.5) for sr in shield_rects):
            continue
        if _count_perp_wire_touches(s, vg.wire_segments, tol=4.5) > 1:
            continue

        sp0 = min(s.x1, s.x2) if orient == "H" else min(s.y1, s.y2)
        sp1 = max(s.x1, s.x2) if orient == "H" else max(s.y1, s.y2)
        st = s.my if orient == "H" else s.mx

        attached: List[int] = []
        sides_present: Set[int] = set()
        for idx, ch in enumerate(chains):
            if ch.axis != orient:
                continue
            cp0, cp1 = ch.primary_span
            ov = max(0.0, min(sp1, cp1) - max(sp0, cp0))
            if ov < 0.35 * ch.primary_length:
                continue
            ct = ch.cy if orient == "H" else ch.cx
            w_ch = max(ch.perp_width, ch.avg_radius, 4.0)
            dist_t = abs(ct - st)
            if 0.4 * w_ch <= dist_t <= max(3.8 * w_ch, 38.0):
                attached.append(idx)
                sides_present.add(-1 if ct < st else 1)

        # Connect all windings attached to a shared core bar that bridges both sides
        if len(attached) >= 2 and len(sides_present) >= 2:
            for a_i in attached:
                for b_i in attached:
                    if a_i != b_i:
                        adj[a_i].add(b_i)

    # --- Coupling Rule 3: Shared small dashed RF shield box ---
    for sr in shield_rects:
        inside_by_axis: Dict[str, List[int]] = {"H": [], "V": []}
        for idx, ch in enumerate(chains):
            if (sr.x - 4 <= ch.cx <= sr.x + sr.w + 4) and (sr.y - 4 <= ch.cy <= sr.y + sr.h + 4):
                inside_by_axis[ch.axis].append(idx)
        for ax_list in inside_by_axis.values():
            if len(ax_list) >= 2:
                for a_i in ax_list:
                    for b_i in ax_list:
                        if a_i != b_i:
                            adj[a_i].add(b_i)

    # --- Extract connected components of size >= 2 ---
    visited: Set[int] = set()
    transformers: List[DetectedElement] = []
    consumed_ids: Set[str] = set()
    tx_idx = 0

    for i in range(n):
        if i in visited or not adj[i]:
            continue
        comp_indices: List[int] = []
        stack = [i]
        visited.add(i)
        while stack:
            u = stack.pop()
            comp_indices.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)

        if len(comp_indices) < 2:
            continue

        group = [chains[k] for k in sorted(comp_indices)]
        axis = group[0].axis
        coil_bboxes = [ch.bbox for ch in group]

        gx0 = float(min(b[0] for b in coil_bboxes))
        gy0 = float(min(b[1] for b in coil_bboxes))
        gx1 = float(max(b[0] + b[2] for b in coil_bboxes))
        gy1 = float(max(b[1] + b[3] for b in coil_bboxes))
        ref_len = max(ch.primary_length for ch in group)
        max_r = max(ch.avg_radius for ch in group)

        # Expand search region slightly along primary axis for protruding core bars
        if axis == "H":
            core_search = (gx0 - max(10.0, max_r), gy0 - 4.0, gx1 + max(10.0, max_r), gy1 + 4.0)
        else:
            core_search = (gx0 - 4.0, gy0 - max(10.0, max_r), gx1 + 4.0, gy1 + max(10.0, max_r))

        core = _analyze_core_in_region(
            vg,
            axis,
            core_search,
            coil_bboxes,
            ref_len,
            coil_seg_ids,
            shield_rects,
        )

        # Check enclosing dashed shield box
        enclosing_shield: Optional[VecRect] = None
        for sr in shield_rects:
            if all(
                sr.x - 4 <= ch.cx <= sr.x + sr.w + 4 and sr.y - 4 <= ch.cy <= sr.y + sr.h + 4
                for ch in group
            ):
                if enclosing_shield is None or (sr.w * sr.h) < (enclosing_shield.w * enclosing_shield.h):
                    enclosing_shield = sr

        # Unified bounding box encompassing all grouped coils + core bars
        ux0, uy0, ux1, uy1 = gx0, gy0, gx1, gy1
        for bx0, by0, bx1, by1 in core.all_bboxes:
            ux0 = min(ux0, bx0)
            uy0 = min(uy0, by0)
            ux1 = max(ux1, bx1)
            uy1 = max(uy1, by1)
        unified_bbox = _clamp_bbox(ux0, uy0, ux1, uy1, vg.width, vg.height, pad=2)

        ports = _label_transformer_ports(group, axis)
        has_ct = any(ch.has_center_tap for ch in group)
        bulge_dirs = {ch.bulge_dir for ch in group}
        opposing_bulges = ({"L", "R"} <= bulge_dirs) or ({"U", "D"} <= bulge_dirs)

        conf = 0.84
        if core.core_type != "air":
            conf += 0.06
        if opposing_bulges:
            conf += 0.03
        if enclosing_shield is not None:
            conf += 0.03
        if sum(1 for p in ports if p.get("connected")) >= 4:
            conf += 0.02
        conf = min(0.98, round(conf, 3))

        meta: Dict[str, Any] = {
            "winding_count": len(group),
            "coil_bboxes": coil_bboxes,
            "core_type": core.core_type,
            "core_bar_count": core.core_bar_count,
            "has_center_tap": has_ct,
            "has_shield_can": enclosing_shield is not None,
            "winding_axis": axis,
            "loop_counts": [ch.loop_count for ch in group],
        }
        if enclosing_shield is not None:
            meta["shield_bbox"] = (enclosing_shield.x, enclosing_shield.y, enclosing_shield.w, enclosing_shield.h)
        if core.core_type == "variable":
            meta["base_core_type"] = core.base_core_type

        evidence: Dict[str, Any] = dict(meta)
        evidence["coil_ids"] = [ch.id for ch in group]
        evidence["arc_ids"] = [aid for ch in group for aid in ch.arc_ids]
        evidence["core_segment_ids"] = core.all_segment_ids

        tx_idx += 1
        transformers.append(
            DetectedElement(
                id=f"mag_tx_{tx_idx}",
                comp_type="transformer",
                bbox=unified_bbox,
                cx=unified_bbox[0] + 0.5 * unified_bbox[2],
                cy=unified_bbox[1] + 0.5 * unified_bbox[3],
                rotation="R90" if axis == "H" else "R0",
                confidence=conf,
                ports=ports,
                vector_evidence=evidence,
                annotations=dict(meta),
            )
        )
        for ch in group:
            consumed_ids.add(ch.id)

    return transformers, consumed_ids


# ---------------------------------------------------------------------------
# 4. Antenna Detector (Whip/Y-Fork/Inverted-Triangle, Dipole, Ferrite-Bar/Loop)
# ---------------------------------------------------------------------------

def _detect_triangle_whip_antennas(
    vg: VectorGraph,
    claimed_bboxes: Sequence[Tuple[int, int, int, int]],
) -> List[DetectedElement]:
    """
    Detect inverted-triangle antennas (∇ on a tall vertical mast below the apex)
    while explicitly rejecting downward-triangle Grounds (which have a wire entering
    the flat top and NO mast below the bottom apex).
    """
    all_segs = _all_segments(vg)
    antennas: List[DetectedElement] = []

    for tri in vg.triangles:
        if tri.apex_dir != "D":
            continue
        if tri.area < 20.0 or len(tri.vertices) < 3:
            continue
        tbx, tby, tbw, tbh = tri.bbox
        if tbw <= 0 or tbh <= 0:
            xs = [v[0] for v in tri.vertices]
            ys = [v[1] for v in tri.vertices]
            tbx, tby = int(min(xs)), int(min(ys))
            tbw, tbh = max(1, int(max(xs) - tbx)), max(1, int(max(ys) - tby))
        tbbox = (tbx, tby, tbw, tbh)
        if any(_bbox_overlap_min_ratio(tbbox, cb) >= 0.35 for cb in claimed_bboxes):
            continue
        if max(tbw, tbh) < 8 or max(tbw, tbh) > 90:
            continue

        # Bottom apex vertex (largest Y) and top flat base (smallest Y)
        apex_x, apex_y = max(tri.vertices, key=lambda v: v[1])
        y_top = min(v[1] for v in tri.vertices)
        x_left = min(v[0] for v in tri.vertices)
        x_right = max(v[0] for v in tri.vertices)

        # Reject if inside a hollow transistor/source circle
        if any(
            not c.is_filled_dot and c.radius >= 8.0
            and math.hypot(tri.cx - c.cx, tri.cy - c.cy) <= c.radius + 3.0
            for c in vg.circles
        ):
            continue

        # CRITICAL Ground vs Antenna check #1:
        # Reject if a vertical wire arrives from ABOVE into the flat top edge!
        has_top_wire = False
        for w in vg.wire_segments:
            if _seg_orient(w) != "V":
                continue
            wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
            if x_left - 4.0 <= w.mx <= x_right + 4.0:
                if wy0 < y_top - 4.0 and abs(wy1 - y_top) <= max(8.0, 0.5 * tbh):
                    has_top_wire = True
                    break
        if has_top_wire:
            continue

        # CRITICAL Ground vs Antenna check #2:
        # Must have a vertical mast segment extending BELOW the bottom apex!
        mast_seg: Optional[VecSegment] = None
        best_mast_ext = 0.0
        for s in all_segs:
            if _seg_orient(s) != "V":
                continue
            if abs(s.mx - apex_x) > max(5.5, 0.35 * tbw):
                continue
            sy0, sy1 = min(s.y1, s.y2), max(s.y1, s.y2)
            # Mast starts at/above apex (may pass up through center of triangle as a trident!)
            # and extends meaningfully BELOW apex_y
            if sy0 <= apex_y + max(6.0, 0.35 * tbh) and sy1 >= apex_y + max(8.0, 0.55 * tbh):
                # Ensure it does NOT protrude far above the flat top as an incoming wire
                if sy0 < y_top - 5.0:
                    continue
                ext_below = sy1 - apex_y
                if ext_below > best_mast_ext:
                    best_mast_ext = ext_below
                    mast_seg = s

        if mast_seg is None:
            continue

        # Bound the antenna bbox so it includes the triangle + mast stub (capped at 2.5*tbh)
        mast_y_end = min(max(mast_seg.y1, mast_seg.y2), apex_y + max(24.0, 2.5 * tbh))
        bbox = _clamp_bbox(x_left, y_top, x_right, mast_y_end, vg.width, vg.height, pad=2)
        ports = [{
            "side": "B",
            "x": round(apex_x, 1),
            "y": round(mast_y_end, 1),
            "label": "ANT",
            "connected": True,
            "wire_id": mast_seg.id,
        }]
        meta = {
            "antenna_type": "whip_triangle",
            "triangle_id": tri.id,
            "mast_segment_id": mast_seg.id,
            "mast_length_below": round(best_mast_ext, 1),
        }
        antennas.append(
            DetectedElement(
                id="mag_ant_tmp",
                comp_type="antenna",
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation="R0",
                confidence=0.90,
                ports=ports,
                vector_evidence=dict(meta),
                annotations=dict(meta),
            )
        )

    return antennas


def _detect_fork_whip_antennas(
    vg: VectorGraph,
    claimed_bboxes: Sequence[Tuple[int, int, int, int]],
) -> List[DetectedElement]:
    """
    Detect classic V-fork / Y-fork / 3-prong trident / open-inverted-triangle whip antennas
    directly from diagonal + vertical VecSegments.
    """
    all_segs = _all_segments(vg)
    diag_segs: List[VecSegment] = []
    for s in vg.symbol_segments:
        if _seg_orient(s) != "D":
            continue
        slen = _seg_len(s)
        if not (7.0 <= slen <= 75.0):
            continue
        ang_v = math.degrees(math.atan2(abs(s.x2 - s.x1), abs(s.y2 - s.y1)))
        if 20.0 <= ang_v <= 65.0:
            diag_segs.append(s)

    antennas: List[DetectedElement] = []
    used_diag: Set[int] = set()

    for i in range(len(diag_segs)):
        s1 = diag_segs[i]
        if s1.id in used_diag:
            continue
        # Order endpoints: (lower_x, lower_y) has LARGER y, (upper_x, upper_y) has SMALLER y
        if s1.y1 >= s1.y2:
            lx1, ly1, ux1, uy1 = s1.x1, s1.y1, s1.x2, s1.y2
        else:
            lx1, ly1, ux1, uy1 = s1.x2, s1.y2, s1.x1, s1.y1
        len1 = _seg_len(s1)

        for j in range(i + 1, len(diag_segs)):
            s2 = diag_segs[j]
            if s2.id in used_diag:
                continue
            if s2.y1 >= s2.y2:
                lx2, ly2, ux2, uy2 = s2.x1, s2.y1, s2.x2, s2.y2
            else:
                lx2, ly2, ux2, uy2 = s2.x2, s2.y2, s2.x1, s2.y1
            len2 = _seg_len(s2)

            if min(len1, len2) / max(len1, len2) < 0.55:
                continue

            max_l = max(len1, len2)
            # Lower ends meet near the fork vertex (jx, jy)
            if math.hypot(lx1 - lx2, ly1 - ly2) > max(6.5, 0.38 * max_l):
                continue

            jx = 0.5 * (lx1 + lx2)
            jy = 0.5 * (ly1 + ly2)

            # One diagonal must go UP-LEFT and the other UP-RIGHT
            if not ((ux1 < jx - 3.0 and ux2 > jx + 3.0) or (ux2 < jx - 3.0 and ux1 > jx + 3.0)):
                continue
            if ux1 < ux2:
                ux_l, uy_l, ux_r, uy_r = ux1, uy1, ux2, uy2
            else:
                ux_l, uy_l, ux_r, uy_r = ux2, uy2, ux1, uy1

            # Symmetric tips
            if abs((jx - ux_l) - (ux_r - jx)) > max(6.0, 0.45 * max_l):
                continue
            if abs(uy_l - uy_r) > max(6.0, 0.40 * max_l):
                continue

            y_tips = min(uy_l, uy_r)
            fork_h = max(1.0, jy - y_tips)

            # Whip antennas are NEVER drawn inside a hollow transistor/source VecCircle,
            # nor wrapping a centered RCA-jack pin dot!
            if any(
                (
                    not c.is_filled_dot and c.radius >= 8.0
                    and (
                        math.hypot(jx - c.cx, jy - c.cy) <= c.radius + 4.0
                        or math.hypot(ux_l - c.cx, uy_l - c.cy) <= c.radius + 2.0
                        or math.hypot(ux_r - c.cx, uy_r - c.cy) <= c.radius + 2.0
                    )
                )
                or (
                    c.is_filled_dot
                    and ux_l - 2.0 <= c.cx <= ux_r + 2.0
                    and y_tips - 4.0 <= c.cy <= jy - 2.0
                )
                for c in vg.circles
            ):
                continue

            # Optional horizontal top bar closing the inverted triangle ∇
            top_bar: Optional[VecSegment] = None
            for hs in all_segs:
                if _seg_orient(hs) != "H":
                    continue
                hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
                if (
                    abs(hs.my - 0.5 * (uy_l + uy_r)) <= max(5.0, 0.30 * fork_h)
                    and abs(hx0 - ux_l) <= max(6.0, 0.35 * max_l)
                    and abs(hx1 - ux_r) <= max(6.0, 0.35 * max_l)
                ):
                    top_bar = hs
                    break

            # Upper tips MUST be free of external circuit wires AND stray symbol strokes
            # (eliminates rotated BJTs, circled transistor internals, and zig-zags!)
            ignore_tip_ids = {s1.id, s2.id}
            if top_bar is not None:
                ignore_tip_ids.add(top_bar.id)
            tip_occupied = False
            for seg in all_segs:
                if seg.id in ignore_tip_ids:
                    continue
                # Quick bbox pre-filter
                if (
                    max(seg.x1, seg.x2) < ux_l - 6.0
                    or min(seg.x1, seg.x2) > ux_r + 6.0
                    or max(seg.y1, seg.y2) < y_tips - 6.0
                    or min(seg.y1, seg.y2) > max(uy_l, uy_r) + 6.0
                ):
                    continue
                for tx, ty in ((ux_l, uy_l), (ux_r, uy_r)):
                    if _point_to_seg_dist(tx, ty, seg.x1, seg.y1, seg.x2, seg.y2) <= 5.0:
                        tip_occupied = True
                        break
                if tip_occupied:
                    break
            if tip_occupied:
                continue

            # Reject if a vertical circuit wire enters from ABOVE the top tips (would be a Ground!)
            has_top_wire = False
            for w in vg.wire_segments:
                if _seg_orient(w) != "V":
                    continue
                wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                if ux_l - 4.0 <= w.mx <= ux_r + 4.0:
                    if wy0 < y_tips - 4.0 and wy1 >= y_tips - 4.0 and wy1 <= jy + 4.0:
                        has_top_wire = True
                        break
            if has_top_wire:
                continue

            # Must have a vertical mast going DOWN below the join point (jy)
            mast_seg: Optional[VecSegment] = None
            best_ext = 0.0
            has_center_tine = False
            for vs in all_segs:
                if _seg_orient(vs) != "V":
                    continue
                if abs(vs.mx - jx) > max(5.5, 0.30 * (ux_r - ux_l)):
                    continue
                vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                if vy0 < y_tips - 5.0:
                    continue
                if vy0 <= jy + max(6.0, 0.35 * fork_h) and vy1 >= jy + max(8.0, 0.50 * fork_h):
                    ext = vy1 - jy
                    if ext > best_ext:
                        best_ext = ext
                        mast_seg = vs
                        has_center_tine = vy0 <= jy - 0.55 * fork_h

            # Also check for a separate center vertical prong extending up from (jx, jy)
            if mast_seg is not None and not has_center_tine:
                for vs in all_segs:
                    if vs.id == mast_seg.id or _seg_orient(vs) != "V":
                        continue
                    if abs(vs.mx - jx) <= max(5.0, 0.25 * (ux_r - ux_l)):
                        vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                        if vy0 >= y_tips - 4.0 and vy0 <= jy - 0.55 * fork_h and abs(vy1 - jy) <= 6.0:
                            has_center_tine = True
                            break

            if mast_seg is None:
                continue

            mast_y_end = min(max(mast_seg.y1, mast_seg.y2), jy + max(24.0, 2.5 * fork_h))
            bbox = _clamp_bbox(ux_l, y_tips, ux_r, mast_y_end, vg.width, vg.height, pad=2)
            if any(_bbox_overlap_min_ratio(bbox, cb) >= 0.35 for cb in claimed_bboxes):
                continue
            if any(_bbox_overlap_min_ratio(bbox, prev.bbox) >= 0.35 for prev in antennas):
                continue

            if top_bar is not None:
                atype = "whip_triangle"
            elif has_center_tine:
                atype = "whip_trident"
            else:
                atype = "whip_y_fork"

            ports = [{
                "side": "B",
                "x": round(jx, 1),
                "y": round(mast_y_end, 1),
                "label": "ANT",
                "connected": True,
                "wire_id": mast_seg.id,
            }]
            meta = {
                "antenna_type": atype,
                "fork_segment_ids": [s1.id, s2.id],
                "mast_segment_id": mast_seg.id,
                "has_top_bar": top_bar is not None,
                "has_center_tine": has_center_tine,
            }
            antennas.append(
                DetectedElement(
                    id="mag_ant_tmp",
                    comp_type="antenna",
                    bbox=bbox,
                    cx=bbox[0] + 0.5 * bbox[2],
                    cy=bbox[1] + 0.5 * bbox[3],
                    rotation="R0",
                    confidence=0.91 if (top_bar or has_center_tine) else 0.87,
                    ports=ports,
                    vector_evidence=dict(meta),
                    annotations=dict(meta),
                )
            )
            used_diag.add(s1.id)
            used_diag.add(s2.id)
            break

    return antennas


def _detect_dipole_antennas(
    vg: VectorGraph,
    claimed_bboxes: Sequence[Tuple[int, int, int, int]],
) -> List[DetectedElement]:
    """
    Detect balanced Dipole antennas:
    1. Collinear symmetric split arms (—  — or |  |) with free outer tips and
       two parallel perpendicular twin-lead feed wires exiting the SAME side
       from the two inner feed gap ends.
    2. Folded dipole narrow loop (elongated non-dashed VecRect with exactly 2
       closely-spaced feed leads on the SAME long side, 0 on other 3 sides).
    """
    all_segs = _all_segments(vg)
    antennas: List[DetectedElement] = []

    # --- Subcase 1: Collinear split-arm dipole (bucketed by orient & sorted for O(N) speed) ---
    used_arms: Set[int] = set()
    seg_bounds = [
        (s, min(s.x1, s.x2), min(s.y1, s.y2), max(s.x1, s.x2), max(s.y1, s.y2), _seg_orient(s), _seg_len(s))
        for s in all_segs
    ]

    def _tip_is_free(tx: float, ty: float, ignore_ids: Set[int], tol: float = 5.0) -> bool:
        # Outer dipole tips must not terminate on a switch contact/terminal circle!
        for c in vg.circles:
            if math.hypot(tx - c.cx, ty - c.cy) <= c.radius + 5.0:
                return False
        for seg, sx0, sy0, sx1, sy1, _, _ in seg_bounds:
            if seg.id in ignore_ids:
                continue
            if tx < sx0 - tol or tx > sx1 + tol or ty < sy0 - tol or ty > sy1 + tol:
                continue
            if _point_to_seg_dist(tx, ty, seg.x1, seg.y1, seg.x2, seg.y2) <= tol:
                return False
        return True

    def _find_feed_wire(
        ix: float, iy: float, arm_orient: str, ignore_ids: Set[int], tol: float = 6.0
    ) -> Optional[Tuple[VecSegment, int]]:
        """Return (wire_seg, direction_sign) for perpendicular feed wire leaving (ix, iy)."""
        perp = "V" if arm_orient == "H" else "H"
        for seg, sx0, sy0, sx1, sy1, so, slen in seg_bounds:
            if seg.id in ignore_ids or so != perp or slen < 10.0:
                continue
            if ix < sx0 - tol or ix > sx1 + tol or iy < sy0 - tol or iy > sy1 + tol:
                continue
            d1 = math.hypot(seg.x1 - ix, seg.y1 - iy)
            d2 = math.hypot(seg.x2 - ix, seg.y2 - iy)
            if min(d1, d2) > tol:
                continue
            # Farther endpoint determines side (-1 or +1)
            fx, fy = (seg.x2, seg.y2) if d1 <= d2 else (seg.x1, seg.y1)
            delta = (fy - iy) if arm_orient == "H" else (fx - ix)
            if abs(delta) >= 8.0:
                return (seg, 1 if delta > 0 else -1)
        return None

    for orient in ("H", "V"):
        arm_cands = [
            s for s, _, _, _, _, so, slen in seg_bounds
            if so == orient and 12.0 <= slen <= 95.0
        ]
        # Sort by transverse coordinate so collinear pairs are adjacent in the list
        arm_cands.sort(key=lambda s: s.my if orient == "H" else s.mx)

        for i in range(len(arm_cands)):
            a1 = arm_cands[i]
            if a1.id in used_arms:
                continue
            len1 = _seg_len(a1)
            t1 = a1.my if orient == "H" else a1.mx
            for j in range(i + 1, len(arm_cands)):
                a2 = arm_cands[j]
                t2 = a2.my if orient == "H" else a2.mx
                if t2 - t1 > 4.0:
                    break
                if a2.id in used_arms:
                    continue
                len2 = _seg_len(a2)
                if min(len1, len2) / max(len1, len2) < 0.65:
                    continue

                if orient == "H":
                    l_seg, r_seg = (a1, a2) if a1.mx < a2.mx else (a2, a1)
                    outer1 = (min(l_seg.x1, l_seg.x2), l_seg.my)
                    inner1 = (max(l_seg.x1, l_seg.x2), l_seg.my)
                    inner2 = (min(r_seg.x1, r_seg.x2), r_seg.my)
                    outer2 = (max(r_seg.x1, r_seg.x2), r_seg.my)
                    gap = inner2[0] - inner1[0]
                else:
                    t_seg, b_seg = (a1, a2) if a1.my < a2.my else (a2, a1)
                    outer1 = (t_seg.mx, min(t_seg.y1, t_seg.y2))
                    inner1 = (t_seg.mx, max(t_seg.y1, t_seg.y2))
                    inner2 = (b_seg.mx, min(b_seg.y1, b_seg.y2))
                    outer2 = (b_seg.mx, max(b_seg.y1, b_seg.y2))
                    gap = inner2[1] - inner1[1]

                max_arm = max(len1, len2)
                if not (3.0 <= gap <= max(28.0, 0.75 * max_arm)):
                    continue

                pair_ids = {a1.id, a2.id}
                # Outer dipole tips MUST be open/free
                if not (_tip_is_free(outer1[0], outer1[1], pair_ids) and _tip_is_free(outer2[0], outer2[1], pair_ids)):
                    continue

                # Inner feed ends MUST connect to twin parallel feed leads leaving on the SAME side
                f1 = _find_feed_wire(inner1[0], inner1[1], orient, pair_ids)
                f2 = _find_feed_wire(inner2[0], inner2[1], orient, pair_ids)
                if f1 is None or f2 is None:
                    continue
                fw1, dir1 = f1
                fw2, dir2 = f2
                if fw1.id == fw2.id or dir1 != dir2:
                    continue

                # Ensure no opposite-side wire crosses either inner end
                opp_orient = "V" if orient == "H" else "H"
                opp_ok = True
                for seg, sx0, sy0, sx1, sy1, so, _ in seg_bounds:
                    if seg.id in (a1.id, a2.id, fw1.id, fw2.id) or so != opp_orient:
                        continue
                    for ix, iy in (inner1, inner2):
                        if sx0 - 5.0 <= ix <= sx1 + 5.0 and sy0 - 5.0 <= iy <= sy1 + 5.0:
                            if _point_to_seg_dist(ix, iy, seg.x1, seg.y1, seg.x2, seg.y2) <= 5.0:
                                opp_ok = False
                                break
                    if not opp_ok:
                        break
                if not opp_ok:
                    continue

                # Compute dipole bbox (arms + short feed stub length <= 20px)
                stub = min(18.0, _seg_len(fw1), _seg_len(fw2))
                if orient == "H":
                    bx0 = outer1[0]
                    bx1 = outer2[0]
                    by0 = min(outer1[1], outer2[1]) + (0.0 if dir1 > 0 else -stub)
                    by1 = max(outer1[1], outer2[1]) + (stub if dir1 > 0 else 0.0)
                    side = "B" if dir1 > 0 else "T"
                    rot = "R0"
                    p1_xy = (inner1[0], by1 if dir1 > 0 else by0)
                    p2_xy = (inner2[0], by1 if dir1 > 0 else by0)
                else:
                    by0 = outer1[1]
                    by1 = outer2[1]
                    bx0 = min(outer1[0], outer2[0]) + (0.0 if dir1 > 0 else -stub)
                    bx1 = max(outer1[0], outer2[0]) + (stub if dir1 > 0 else 0.0)
                    side = "R" if dir1 > 0 else "L"
                    rot = "R90"
                    p1_xy = (bx1 if dir1 > 0 else bx0, inner1[1])
                    p2_xy = (bx1 if dir1 > 0 else bx0, inner2[1])

                bbox = _clamp_bbox(bx0, by0, bx1, by1, vg.width, vg.height, pad=2)
                if any(_bbox_overlap_min_ratio(bbox, cb) >= 0.35 for cb in claimed_bboxes):
                    continue

                ports = [
                    {"side": side, "x": round(p1_xy[0], 1), "y": round(p1_xy[1], 1), "label": "ANT1", "connected": True, "wire_id": fw1.id},
                    {"side": side, "x": round(p2_xy[0], 1), "y": round(p2_xy[1], 1), "label": "ANT2", "connected": True, "wire_id": fw2.id},
                ]
                meta = {
                    "antenna_type": "dipole",
                    "arm_segment_ids": [a1.id, a2.id],
                    "feed_wire_ids": [fw1.id, fw2.id],
                    "feed_gap": round(gap, 1),
                }
                antennas.append(
                    DetectedElement(
                        id="mag_ant_tmp",
                        comp_type="antenna",
                        bbox=bbox,
                        cx=bbox[0] + 0.5 * bbox[2],
                        cy=bbox[1] + 0.5 * bbox[3],
                        rotation=rot,
                        confidence=0.88,
                        ports=ports,
                        vector_evidence=dict(meta),
                        annotations=dict(meta),
                    )
                )
                used_arms.add(a1.id)
                used_arms.add(a2.id)
                break

    # --- Subcase 2: Folded dipole narrow loop (elongated VecRect with 2 feed leads on same long side) ---
    for r in vg.rects:
        if r.is_dashed:
            continue
        rbbox = (r.x, r.y, r.w, r.h)
        if any(_bbox_overlap_min_ratio(rbbox, cb) >= 0.35 for cb in claimed_bboxes):
            continue
        if any(_bbox_overlap_min_ratio(rbbox, prev.bbox) >= 0.35 for prev in antennas):
            continue
        long_dim = max(r.w, r.h)
        short_dim = max(1, min(r.w, r.h))
        aspect = long_dim / float(short_dim)
        if aspect < 2.8 or long_dim < 24 or short_dim > 30:
            continue

        # Find all wire segments terminating on the rect perimeter
        is_h = r.w >= r.h
        x0, y0, x1, y1 = float(r.x), float(r.y), float(r.x + r.w), float(r.y + r.h)
        side_ports: Dict[str, List[Dict[str, Any]]] = {"L": [], "R": [], "T": [], "B": []}
        tol = 8.0
        for w in vg.wire_segments:
            wo = _seg_orient(w)
            if wo == "H":
                if y0 - 4 <= w.my <= y1 + 4:
                    wx0, wx1 = min(w.x1, w.x2), max(w.x1, w.x2)
                    if wx0 < x0 - 4 and abs(wx1 - x0) <= tol:
                        side_ports["L"].append({"side": "L", "x": x0, "y": w.my, "wire_id": w.id, "connected": True})
                    if wx1 > x1 + 4 and abs(wx0 - x1) <= tol:
                        side_ports["R"].append({"side": "R", "x": x1, "y": w.my, "wire_id": w.id, "connected": True})
            elif wo == "V":
                if x0 - 4 <= w.mx <= x1 + 4:
                    wy0, wy1 = min(w.y1, w.y2), max(w.y1, w.y2)
                    if wy0 < y0 - 4 and abs(wy1 - y0) <= tol:
                        side_ports["T"].append({"side": "T", "x": w.mx, "y": y0, "wire_id": w.id, "connected": True})
                    if wy1 > y1 + 4 and abs(wy0 - y1) <= tol:
                        side_ports["B"].append({"side": "B", "x": w.mx, "y": y1, "wire_id": w.id, "connected": True})

        long_sides = ("T", "B") if is_h else ("L", "R")
        total_ports = sum(len(v) for v in side_ports.values())
        if total_ports != 2:
            continue
        matched_side = next((s for s in long_sides if len(side_ports[s]) == 2), None)
        if matched_side is None:
            continue

        # Verify both ports sit reasonably near the middle of the long side
        pts_s = side_ports[matched_side]
        if is_h:
            coords = [p["x"] for p in pts_s]
            in_mid = all(x0 + 0.15 * r.w <= c <= x1 - 0.15 * r.w for c in coords)
        else:
            coords = [p["y"] for p in pts_s]
            in_mid = all(y0 + 0.15 * r.h <= c <= y1 - 0.15 * r.h for c in coords)
        if not in_mid:
            continue

        pts_s.sort(key=lambda p: (p["x"], p["y"]))
        for k, p in enumerate(pts_s, start=1):
            p["label"] = f"ANT{k}"

        meta = {
            "antenna_type": "folded_dipole",
            "rect_id": r.id,
        }
        antennas.append(
            DetectedElement(
                id="mag_ant_tmp",
                comp_type="antenna",
                bbox=rbbox,
                cx=r.x + 0.5 * r.w,
                cy=r.y + 0.5 * r.h,
                rotation="R0" if is_h else "R90",
                confidence=0.86,
                ports=pts_s,
                vector_evidence=dict(meta),
                annotations=dict(meta),
            )
        )

    return antennas


def _detect_ferrite_or_loop_antennas(
    vg: VectorGraph,
    remaining_chains: Sequence[CoilChain],
    shield_rects: Sequence[VecRect],
    coil_seg_ids: Set[int],
) -> Tuple[List[DetectedElement], Set[str]]:
    """
    Detect Loop / Ferrite-Bar AM Antennas from ungrouped single coils:
    - Single coil with parallel ferrite rod core AND 1-port/single-ended tap
      (NEVER misclassifies a normal 2-port iron/ferrite choke inductor!).
    - Single coil enclosed inside a larger open/closed loop circle/polyline.
    """
    antennas: List[DetectedElement] = []
    consumed: Set[str] = set()

    for ch in remaining_chains:
        x0, y0, w, h = ch.bbox
        margin_t = max(18.0, 2.8 * ch.avg_radius)
        margin_p = max(14.0, 2.0 * ch.avg_radius)
        if ch.axis == "H":
            search_box = (x0 - margin_p, y0 - margin_t, x0 + w + margin_p, y0 + h + margin_t)
        else:
            search_box = (x0 - margin_t, y0 - margin_p, x0 + w + margin_t, y0 + h + margin_p)

        core = _analyze_core_in_region(
            vg,
            ch.axis,
            search_box,
            [ch.bbox],
            ch.primary_length,
            coil_seg_ids,
            shield_rects,
        )

        # Check enclosing loop circle around coil
        enclosing_loop: Optional[VecCircle] = None
        for c in vg.circles:
            if c.is_filled_dot:
                continue
            if c.radius >= 0.55 * ch.primary_length and math.hypot(c.cx - ch.cx, c.cy - ch.cy) <= 0.6 * c.radius:
                enclosing_loop = c
                break

        is_ferrite_bar_ant = (
            ch.end_wire_count == 1
            and (
                core.core_type in ("ferrite", "variable")
                or bool(core.rod_rects)
                or (
                    core.core_type == "iron"
                    and any(_seg_len(s) >= 1.35 * ch.primary_length for s in core.solid_segments)
                )
            )
        )
        is_loop_ant = enclosing_loop is not None and ch.end_wire_count >= 1

        if not (is_ferrite_bar_ant or is_loop_ant):
            continue

        ux0, uy0, ux1, uy1 = float(x0), float(y0), float(x0 + w), float(y0 + h)
        for bx0, by0, bx1, by1 in core.all_bboxes:
            ux0 = min(ux0, bx0)
            uy0 = min(uy0, by0)
            ux1 = max(ux1, bx1)
            uy1 = max(uy1, by1)
        if enclosing_loop is not None:
            ux0 = min(ux0, enclosing_loop.cx - enclosing_loop.radius)
            uy0 = min(uy0, enclosing_loop.cy - enclosing_loop.radius)
            ux1 = max(ux1, enclosing_loop.cx + enclosing_loop.radius)
            uy1 = max(uy1, enclosing_loop.cy + enclosing_loop.radius)
        bbox = _clamp_bbox(ux0, uy0, ux1, uy1, vg.width, vg.height, pad=2)

        ant_ports = [dict(p) for p in ch.ports if p.get("connected")]
        if not ant_ports and ch.ports:
            ant_ports = [dict(ch.ports[0])]
        for k, p in enumerate(ant_ports, start=1):
            p["label"] = "ANT" if len(ant_ports) == 1 else f"ANT{k}"

        atype = "loop" if is_loop_ant else "ferrite_bar"
        meta = {
            "antenna_type": atype,
            "core_type": core.core_type,
            "core_bar_count": core.core_bar_count,
            "loop_count": ch.loop_count,
            "coil_bboxes": [ch.bbox],
            "has_center_tap": ch.has_center_tap,
        }
        antennas.append(
            DetectedElement(
                id="mag_ant_tmp",
                comp_type="antenna",
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation="R90" if ch.axis == "H" else "R0",
                confidence=0.85,
                ports=ant_ports,
                vector_evidence=dict(meta),
                annotations=dict(meta),
            )
        )
        consumed.add(ch.id)

    return antennas, consumed


# ---------------------------------------------------------------------------
# 5. Single Inductor / Choke Builder
# ---------------------------------------------------------------------------

def _build_single_inductors(
    vg: VectorGraph,
    remaining_chains: Sequence[CoilChain],
    shield_rects: Sequence[VecRect],
    coil_seg_ids: Set[int],
) -> List[DetectedElement]:
    """Convert remaining ungrouped CoilChains into DetectedElement(comp_type='ind')."""
    inductors: List[DetectedElement] = []
    ind_idx = 0

    for ch in remaining_chains:
        if ch.loop_count < 2:
            continue
        # Reject isolated 2-loop noise with 0 attached wires unless it has strong arcs + core
        x0, y0, w, h = ch.bbox
        margin_t = max(16.0, 2.6 * ch.avg_radius)
        margin_p = max(10.0, 1.5 * ch.avg_radius)
        if ch.axis == "H":
            search_box = (x0 - margin_p, y0 - margin_t, x0 + w + margin_p, y0 + h + margin_t)
        else:
            search_box = (x0 - margin_t, y0 - margin_p, x0 + w + margin_t, y0 + h + margin_p)

        core = _analyze_core_in_region(
            vg,
            ch.axis,
            search_box,
            [ch.bbox],
            ch.primary_length,
            coil_seg_ids,
            shield_rects,
        )

        # Single 2-loop inductors require 2 real wire terminals; 3+ loop coils allow 1+ terminal
        if ch.loop_count == 2 and ch.end_wire_count < 2:
            continue
        if ch.end_wire_count == 0 and (ch.loop_count < 3 or core.core_type == "air"):
            continue

        ux0, uy0, ux1, uy1 = float(x0), float(y0), float(x0 + w), float(y0 + h)
        for bx0, by0, bx1, by1 in core.all_bboxes:
            ux0 = min(ux0, bx0)
            uy0 = min(uy0, by0)
            ux1 = max(ux1, bx1)
            uy1 = max(uy1, by1)
        bbox = _clamp_bbox(ux0, uy0, ux1, uy1, vg.width, vg.height, pad=2)

        conf = ch.confidence
        if ch.end_wire_count >= 2:
            conf += 0.05
        if core.core_type != "air":
            conf += 0.04
        conf = min(0.96, round(conf, 3))

        meta: Dict[str, Any] = {
            "core_type": core.core_type,
            "core_bar_count": core.core_bar_count,
            "loop_count": ch.loop_count,
            "has_center_tap": ch.has_center_tap,
            "winding_axis": ch.axis,
            "bulge_dir": ch.bulge_dir,
            "coil_bboxes": [ch.bbox],
        }
        evidence = dict(meta)
        evidence["coil_id"] = ch.id
        evidence["source"] = ch.source
        evidence["arc_ids"] = list(ch.arc_ids)
        evidence["core_segment_ids"] = core.all_segment_ids

        ind_idx += 1
        inductors.append(
            DetectedElement(
                id=f"mag_ind_{ind_idx}",
                comp_type="ind",
                bbox=bbox,
                cx=bbox[0] + 0.5 * bbox[2],
                cy=bbox[1] + 0.5 * bbox[3],
                rotation="R90" if ch.axis == "H" else "R0",
                confidence=conf,
                ports=[dict(p) for p in ch.ports],
                vector_evidence=evidence,
                annotations=dict(meta),
            )
        )

    return inductors


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def detect_magnetic_and_antenna_elements(
    vg: VectorGraph,
    *,
    binary: Optional[Any] = None,
    gray: Optional[Any] = None,
    bgr: Optional[Any] = None,
) -> List[DetectedElement]:
    """
    Detect all unified transformers, single inductors/chokes, and antennas
    from a VectorGraph.

    Multi-coil transformers (2, 3, 4+ windings + core bars + optional shield can)
    are grouped into ONE SINGLE DetectedElement(comp_type="transformer") and their
    individual windings are consumed (never emitted as separate `ind` elements).

    When `binary` is supplied, also runs pixel-verified outer-edge pin snapping
    and perpendicular middle-tap verification on emitted single `ind` elements.
    """
    chains = detect_coil_chains(vg)
    shield_rects = _find_rf_shield_rects(vg, chains)
    coil_seg_ids: Set[int] = set()
    for ch in chains:
        coil_seg_ids.update(ch.segment_ids)
        for p in ch.ports:
            if "wire_id" in p:
                coil_seg_ids.add(int(p["wire_id"]))

    # 1. Group multi-coil transformers FIRST so constituent windings are consumed
    transformers, consumed_by_tx = group_transformers(chains, vg)

    remaining_chains = [ch for ch in chains if ch.id not in consumed_by_tx]

    # 2. Detect ferrite-bar / loop AM antennas from remaining single coils
    coil_antennas, consumed_by_ant = _detect_ferrite_or_loop_antennas(
        vg, remaining_chains, shield_rects, coil_seg_ids
    )
    remaining_chains = [ch for ch in remaining_chains if ch.id not in consumed_by_ant]

    # 3. Remaining ungrouped coils -> single inductors / chokes (`ind`)
    inductors = _build_single_inductors(vg, remaining_chains, shield_rects, coil_seg_ids)
    if binary is not None and inductors:
        from .coil_pin_detector import refine_coil_ports_and_taps

        refine_coil_ports_and_taps(binary, inductors, vg=vg, gray=gray, bgr=bgr)

    # 4. Detect whip (inverted-triangle / Y-fork / trident) & dipole antennas
    claimed_bboxes = [el.bbox for el in transformers + inductors + coil_antennas]
    tri_antennas = _detect_triangle_whip_antennas(vg, claimed_bboxes)
    claimed_bboxes.extend(el.bbox for el in tri_antennas)
    fork_antennas = _detect_fork_whip_antennas(vg, claimed_bboxes)
    claimed_bboxes.extend(el.bbox for el in fork_antennas)
    dipole_antennas = _detect_dipole_antennas(vg, claimed_bboxes)

    all_antennas = coil_antennas + tri_antennas + fork_antennas + dipole_antennas
    for idx, ant in enumerate(all_antennas, start=1):
        ant.id = f"mag_ant_{idx}"

    return transformers + inductors + all_antennas
