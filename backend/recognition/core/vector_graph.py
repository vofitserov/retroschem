"""Shared vector primitives and annotated OCR token data models.

Stage: Core Shared Types/Frames (Vector Graph & OCR Token Contracts).
Defines geometric primitives (`VecSegment`, `VecPolyline`, `VecArc`, `VecCircle`,
`VecRect`, `VecTriangle`, `VecJunction`), the aggregate `VectorGraph` container,
and semantic `AnnotatedTextToken` records shared across Stages 2, 3, 7, and 8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class VecSegment:
    """Straight vector line segment extracted via LSD / Hough / skeleton tracing."""
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    length: float
    angle_deg: float        # Normalized to [0, 180)
    width: float = 1.5      # Estimated ink stroke thickness in px
    orient: str = "D"       # "H" (horizontal), "V" (vertical), "D" (diagonal)
    role: str = "unknown"   # "wire" | "symbol" | "border" | "core" | "unknown"

    @property
    def mx(self) -> float:
        """Compute the midpoint x-coordinate of the segment.

        Stage: Core Shared Types/Frames (Vector Graph Primitives).
        Inputs: `self` `VecSegment` (`x1`, `x2`) in `work_px`.
        Outputs: Float horizontal midpoint `0.5 * (x1 + x2)`.
        """
        return 0.5 * (self.x1 + self.x2)

    @property
    def my(self) -> float:
        """Compute the midpoint y-coordinate of the segment.

        Stage: Core Shared Types/Frames (Vector Graph Primitives).
        Inputs: `self` `VecSegment` (`y1`, `y2`) in `work_px`.
        Outputs: Float vertical midpoint `0.5 * (y1 + y2)`.
        """
        return 0.5 * (self.y1 + self.y2)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Compute the integer axis-aligned bounding box of the segment.

        Stage: Core Shared Types/Frames (Vector Graph Primitives).
        Inputs: `self` `VecSegment` endpoints `(x1, y1, x2, y2)` in `work_px`.
        Outputs: `(x0, y0, w, h)` tuple with `w, h >= 1`.
        """
        x0 = int(min(self.x1, self.x2))
        y0 = int(min(self.y1, self.y2))
        x1 = int(max(self.x1, self.x2))
        y1 = int(max(self.y1, self.y2))
        return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


@dataclass
class VecPolyline:
    """Simplified multi-vertex vector polyline traced along centerline skeleton."""
    id: int
    points: List[Tuple[float, float]]
    closed: bool
    length: float
    bbox: Tuple[int, int, int, int]
    is_curved: bool = False


@dataclass
class VecArc:
    """Curved circular/elliptical arc primitive (inductor loops, transformer coils, wire hops)."""
    id: int
    cx: float
    cy: float
    radius: float
    start_deg: float
    end_deg: float
    span_deg: float         # Angular sweep in degrees (typically 90..260 for coil loops)
    bbox: Tuple[int, int, int, int]
    points: List[Tuple[float, float]] = field(default_factory=list)
    bulge_dir: str = "U"    # Direction apex bulges: "U", "D", "L", "R"


@dataclass
class VecCircle:
    """Circular vector primitive (BJT/JFET envelopes, sources, junction dots, terminal rings)."""
    id: int
    cx: float
    cy: float
    radius: float
    fill_ratio: float       # Interior ink density (high -> filled junction dot)
    is_filled_dot: bool = False


@dataclass
class VecRect:
    """Axis-aligned rectangular contour (DIP ICs, IEC resistors, dashed module frames)."""
    id: int
    x: int
    y: int
    w: int
    h: int
    aspect: float
    fill_ratio: float
    pin_count: int = 0
    is_dashed: bool = False


@dataclass
class VecTriangle:
    """Triangular vector contour (op-amps, diodes, Zeners, triangle grounds, antennas)."""
    id: int
    vertices: List[Tuple[float, float]]
    cx: float
    cy: float
    area: float
    apex_dir: str           # "L", "R", "U", "D"
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    is_filled: bool = False


@dataclass
class VecJunction:
    """Electrical intersection point between orthogonal wire vectors."""
    x: float
    y: float
    degree: int             # 3 = T-junction, 4 = 4-way crossing with dot
    has_dot: bool = True
    kind: str = "dot"       # "dot" (solid filled junction dot) | "tee" (dotless T-junction)


@dataclass
class VectorGraph:
    """Complete vector representation of a preprocessed schematic image."""
    width: int
    height: int
    segments: List[VecSegment] = field(default_factory=list)
    wire_segments: List[VecSegment] = field(default_factory=list)
    symbol_segments: List[VecSegment] = field(default_factory=list)
    polylines: List[VecPolyline] = field(default_factory=list)
    arcs: List[VecArc] = field(default_factory=list)
    circles: List[VecCircle] = field(default_factory=list)
    rects: List[VecRect] = field(default_factory=list)
    triangles: List[VecTriangle] = field(default_factory=list)
    junctions: List[VecJunction] = field(default_factory=list)
    border_segments: List[VecSegment] = field(default_factory=list)
    avg_stroke_width: float = 1.8
    is_dense_sheet: bool = False

    def to_summary_dict(self) -> Dict[str, Any]:
        """Summarize primitive counts and canvas metadata for diagnostics/reporting.

        Stage: Stage 8 (Reporting — Vector Summary).
        Inputs: `self` `VectorGraph`.
        Outputs: Dictionary of image dimensions, primitive counts, stroke width, and density flag.
        """
        return {
            "width": self.width,
            "height": self.height,
            "total_segments": len(self.segments),
            "wire_segments": len(self.wire_segments),
            "symbol_segments": len(self.symbol_segments),
            "polylines": len(self.polylines),
            "arcs": len(self.arcs),
            "circles": len(self.circles),
            "rects": len(self.rects),
            "triangles": len(self.triangles),
            "junctions": len(self.junctions),
            "avg_stroke_width": round(self.avg_stroke_width, 2),
            "is_dense_sheet": self.is_dense_sheet,
        }

    def to_svg(self) -> str:
        """Render all vector primitives in this graph as a standalone SVG string.

        Stage: Stage 8 (Reporting — Vector Preview).
        Inputs: `self` `VectorGraph` in `work_px` coordinates.
        Outputs: Complete `<svg>...</svg>` markup color-coded by primitive role.
        """
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}" style="background:#0d131a">'
        ]
        # Wires in cyan
        for s in self.wire_segments:
            parts.append(
                f'<line x1="{s.x1:.1f}" y1="{s.y1:.1f}" x2="{s.x2:.1f}" y2="{s.y2:.1f}" '
                f'stroke="#38bdf8" stroke-width="{max(1.2, s.width):.1f}" stroke-linecap="round"/>'
            )
        # Symbol strokes in warm amber
        for s in self.symbol_segments:
            parts.append(
                f'<line x1="{s.x1:.1f}" y1="{s.y1:.1f}" x2="{s.x2:.1f}" y2="{s.y2:.1f}" '
                f'stroke="#fbbf24" stroke-width="{max(1.2, s.width):.1f}" stroke-linecap="round"/>'
            )
        # Curved arcs (coils) in magenta
        for a in self.arcs:
            if len(a.points) >= 2:
                pts = " ".join(f"{px:.1f},{py:.1f}" for px, py in a.points)
                parts.append(f'<polyline points="{pts}" fill="none" stroke="#f472b6" stroke-width="1.8"/>')
        # Circles in emerald
        for c in self.circles:
            if c.is_filled_dot:
                parts.append(f'<circle cx="{c.cx:.1f}" cy="{c.cy:.1f}" r="{max(2.5, c.radius):.1f}" fill="#34d399"/>')
            else:
                parts.append(
                    f'<circle cx="{c.cx:.1f}" cy="{c.cy:.1f}" r="{c.radius:.1f}" '
                    f'fill="none" stroke="#34d399" stroke-width="1.4"/>'
                )
        # Triangles in lime
        for t in self.triangles:
            pts = " ".join(f"{vx:.1f},{vy:.1f}" for vx, vy in t.vertices)
            parts.append(f'<polygon points="{pts}" fill="none" stroke="#a3e635" stroke-width="1.5"/>')
        # Rects (ICs/IEC resistors) in violet
        for r in self.rects:
            dash = ' stroke-dasharray="4 3"' if r.is_dashed else ""
            parts.append(
                f'<rect x="{r.x}" y="{r.y}" width="{r.w}" height="{r.h}" '
                f'fill="none" stroke="#a78bfa" stroke-width="1.3"{dash}/>'
            )
        # Junctions
        for j in self.junctions:
            parts.append(f'<circle cx="{j.x:.1f}" cy="{j.y:.1f}" r="3.2" fill="#22c55e"/>')
        parts.append("</svg>")
        return "\n".join(parts)


@dataclass
class AnnotatedTextToken:
    """OCR text token extracted from the schematic with semantic electronics role & direction."""
    text: str
    raw_text: str
    cx: float
    cy: float
    bbox: Tuple[int, int, int, int]      # (x, y, w, h)
    score: float
    role: str                            # "refdes" | "value" | "part_number" | "net" | "multi_refdes" | "other"
    comp_hint: Optional[str] = None      # e.g. "res", "npn", "pnp", "opamp", "ic", "transformer", "antenna"
    parsed_value: Optional[float] = None
    refdes_list: List[str] = field(default_factory=list)  # For shared vintage legends like "Q1, Q2"
    assigned_element_id: Optional[str] = None
    direction: str = "H"                 # "H" (0° horizontal) | "V" (90° CCW bottom-to-top) | "V_DOWN" (top-to-bottom)
    angle_deg: float = 0.0               # Reading orientation angle in degrees (0.0, 90.0, 270.0)
    category: str = ""                   # "part_number" | "nominal_value" | "transistor_code" | "ic_code" |
                                         # "voltage_point" | "external_connection" | "refdes" | "net_label" | "label"
