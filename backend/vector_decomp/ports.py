"""
Wire port detection for component bounding boxes.

`find_ports_for_bbox` finds electrical wire leads entering or exiting a
component bounding box (moved verbatim from the former legacy
`element_classifier` module).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from .schema import VecSegment

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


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


def _point_in_bbox(px: float, py: float, bbox: BBox, pad: float = 0.0) -> bool:
    bx, by, bw, bh = bbox
    return (bx - pad) <= px <= (bx + bw + pad) and (by - pad) <= py <= (by + bh + pad)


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
