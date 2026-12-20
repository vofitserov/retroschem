"""Shared dataclasses and small geometry helpers for the large-sheet pipeline."""

from __future__ import annotations

import base64
import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..external_ports import ExternalPort
from ..graph_tracer import GraphTraceResult, is_global_rail_flag_name
from ..schema import AnnotatedTextToken, DetectedElement


@dataclass
class BoundaryPortal:
    """Wire crossing point sampled at a tile's outer edge or core seam (global coords)."""
    tile_id: str
    edge: str           # "L" | "R" | "T" | "B" | "CL" | "CR" | "CT" | "CB"
    x: float            # Global X coordinate in full native image
    y: float            # Global Y coordinate in full native image
    local_net: str      # Tile-local net name assigned by trace_pin_connectivity
    orient: str         # "H" | "V" (matching orientation prevents crossing shorts!)
    hw: float = 1.0


@dataclass
class TileTraceOutput:
    """Complete globalized wire/pin trace result for one tile window."""
    tile_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    trace: GraphTraceResult
    element_id_by_local_idx: List[str] = field(default_factory=list)
    portals: List[BoundaryPortal] = field(default_factory=list)
    corridor_only: bool = False
    external_ports: List[ExternalPort] = field(default_factory=list)
    bg_healed_intersections: int = 0
    text_healed_intersections: int = 0
    dotted_pixels_masked: int = 0
    text_pixels_masked: int = 0
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    plus_junctions_suppressed: int = 0


@dataclass
class StitchedGlobalTrace:
    """Unified full-sheet electrical connectivity result stitched from tile traces."""
    trace: GraphTraceResult
    stitched_net_count: int = 0
    portal_stitches: int = 0
    pin_overlap_stitches: int = 0
    corridor_segments: int = 0


# ---------------------------------------------------------------------------
# Internal Union-Find & Geometry Helpers
# ---------------------------------------------------------------------------

class _UnionFind:
    def __init__(self) -> None:
        self.parent: Dict[int, int] = {}

    def add(self, x: int) -> None:
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x: int) -> int:
        self.add(x)
        r = x
        while self.parent[r] != r:
            r = self.parent[r]
        c = x
        while c != r:
            nxt = self.parent[c]
            self.parent[c] = r
            c = nxt
        return r

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def _is_large_sheet_global_rail(name: str, is_ground: bool) -> bool:
    """Check whether a net flag is an unambiguous global power or ground rail."""
    if is_global_rail_flag_name(name, is_ground):
        return True
    s = name.strip().upper()
    if s in {"+B", "-B", "B+", "B-", "+VCC", "-VCC", "+VEE", "-VEE", "CHASSIS"}:
        return True
    return False


def _bbox_metrics(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    inter = float(max(0, ix1 - ix0) * max(0, iy1 - iy0))
    a1 = float(max(1, w1 * h1))
    a2 = float(max(1, w2 * h2))
    iou = inter / max(1.0, a1 + a2 - inter)
    contain = inter / max(1.0, min(a1, a2))
    cdist = math.hypot((x1 + 0.5 * w1) - (x2 + 0.5 * w2), (y1 + 0.5 * h1) - (y2 + 0.5 * h2))
    return iou, contain, cdist


def _encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _point_in_any_comp_body(
    x: float,
    y: float,
    comp_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]],
    cell: int = 128,
    shrink: int = 3,
) -> bool:
    """Return True if global point (x, y) lies strictly inside any non-ground component bbox."""
    gx, gy = int(x // cell), int(y // cell)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            for bx, by, bw, bh in comp_grid.get((gx + dx, gy + dy), ()):
                s = min(shrink, max(0, min(bw, bh) // 4))
                if (bx + s) <= x <= (bx + bw - s) and (by + s) <= y <= (by + bh - s):
                    return True
    return False


def _build_comp_body_grid(
    elements: Sequence[DetectedElement], cell: int = 128
) -> Dict[Tuple[int, int], List[Tuple[int, int, int, int]]]:
    grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = defaultdict(list)
    for el in elements:
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        gx0, gx1 = int(bx // cell), int((bx + bw) // cell)
        gy0, gy1 = int(by // cell), int((by + bh) // cell)
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                grid[(gx, gy)].append((bx, by, bw, bh))
    return grid


def _shift_element_local(el: DetectedElement, dx: int, dy: int, tile_w: int, tile_h: int) -> Optional[DetectedElement]:
    bx, by, bw, bh = el.bbox
    lx0 = max(0, min(tile_w - 1, bx - dx))
    ly0 = max(0, min(tile_h - 1, by - dy))
    lx1 = max(0, min(tile_w, bx + bw - dx))
    ly1 = max(0, min(tile_h, by + bh - dy))
    if lx1 - lx0 < 2 or ly1 - ly0 < 2:
        return None
    shifted_ports = []
    for p in el.ports:
        sp = dict(p)
        if "x" in sp and "y" in sp:
            px = float(sp["x"]) - dx
            py = float(sp["y"]) - dy
            if -6.0 <= px <= tile_w + 6.0 and -6.0 <= py <= tile_h + 6.0:
                sp["x"] = float(max(0.0, min(float(tile_w - 1), px)))
                sp["y"] = float(max(0.0, min(float(tile_h - 1), py)))
                shifted_ports.append(sp)
        else:
            shifted_ports.append(sp)
    return DetectedElement(
        id=el.id,
        comp_type=el.comp_type,
        bbox=(lx0, ly0, lx1 - lx0, ly1 - ly0),
        cx=float(max(0.0, min(float(tile_w - 1), el.cx - dx))),
        cy=float(max(0.0, min(float(tile_h - 1), el.cy - dy))),
        rotation=el.rotation,
        confidence=el.confidence,
        ports=shifted_ports,
        vector_evidence=dict(el.vector_evidence or {}),
        refdes=el.refdes,
        value=el.value,
        part_number=el.part_number,
        annotations=dict(el.annotations or {}),
    )


def _shift_token_local(tok: AnnotatedTextToken, dx: int, dy: int) -> AnnotatedTextToken:
    bx, by, bw, bh = tok.bbox
    return AnnotatedTextToken(
        text=tok.text,
        raw_text=tok.raw_text,
        cx=tok.cx - dx,
        cy=tok.cy - dy,
        bbox=(bx - dx, by - dy, bw, bh),
        score=tok.score,
        role=tok.role,
        comp_hint=tok.comp_hint,
        parsed_value=tok.parsed_value,
        refdes_list=list(tok.refdes_list),
        assigned_element_id=tok.assigned_element_id,
    )
