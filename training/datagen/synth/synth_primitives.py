"""Core shared dataclasses, constants, coil orientation helpers, and `LocalDraw`
canvas for the synthetic vintage schematic generator (`training/datagen/synth/`).
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_KEYPOINTS,
)


def resolve_synth_hook(name: str, default_fn):
    """Respect monkeypatches applied to `synth_circuits.<name>` by tests/callers."""
    for mod_name in ("training.datagen.synth.synth_circuits", "synth_circuits"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, name):
            return getattr(mod, name)
    return default_fn



# Independent coil-winding contract (Phase 2): every standalone inductor or
# transformer/IF-can winding is emitted as class `ind` (ID 3) with 4 keypoints
# `(p0, p1, tap1, tap2)` obeying the screen-space right-hand rule `b = (d_y, -d_x)`.
IND_CLASS_ID: int = CLASS_TO_ID["ind"]
TRANSFORMER_CLASS_ID: int = CLASS_TO_ID["transformer"]
IND_PIN_NAMES: Tuple[str, ...] = ("p0", "p1", "tap1", "tap2")
COIL_ROT_TO_DEG: Dict[str, int] = {"R0": 0, "R90": 90, "R180": 180, "R270": 270}
COIL_DEG_TO_ROT: Dict[int, str] = {0: "R0", 90: "R90", 180: "R180", 270: "R270"}

# Stage 3 Wire-Field GT Mask contract: 6 binary uint8 {0, 255} channels plus `comp_body_mask`.
WIRE_MASK_CHANNELS: Tuple[str, ...] = (
    "wire_H",
    "wire_V",
    "wire_diag",
    "junction",
    "crossing",
    "non_wire_outline",
)
COMP_BODY_EXCLUDED_TYPES: frozenset = frozenset(
    {"junction", "crossing", "gnd", "cap_plus", "ic_pin", "ext_port"}
)
COMP_BODY_EXCLUDED_CLASS_IDS: frozenset = frozenset(
    {
        JUNCTION_CLASS_ID,
        CROSSING_CLASS_ID,
        CLASS_TO_ID["gnd"],
        CAP_PLUS_CLASS_ID,
        IC_PIN_CLASS_ID,
        EXT_PORT_CLASS_ID,
    }
)


def coil_orientation_from_pins(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> str:
    """Map directed winding chord `p0 -> p1` to canonical 4-way rotation (`R0/R90/R180/R270`).

    Screen-space `(x right, y down)` contract matching `frontend/js/symbols.js`:
      - `R0`:   p0 top -> p1 bottom,  d=(0, +1),  bulge RIGHT `b=(+1, 0)`
      - `R90`:  p0 right -> p1 left,  d=(-1, 0),  bulge DOWN  `b=(0, +1)`
      - `R180`: p0 bottom -> p1 top,  d=(0, -1),  bulge LEFT  `b=(-1, 0)`
      - `R270`: p0 left -> p1 right,  d=(+1, 0),  bulge UP    `b=(0, -1)`
    """
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    if abs(dx) >= abs(dy):
        return "R270" if dx >= 0.0 else "R90"
    return "R0" if dy >= 0.0 else "R180"


def coil_bulge_normal_from_pins(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> Tuple[float, float]:
    """Return unit loop-bulge normal `b = (d_y, -d_x)` from `p0 -> p1` in screen coords."""
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    return (uy, -ux)


# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Annotation:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    keypoints: List[Tuple[float, float, int]]  # length == NUM_KEYPOINTS


@dataclass
class WireSeg:
    x1: float
    y1: float
    x2: float
    y2: float
    thickness: int = 2
    color: Tuple[int, int, int] = (0, 0, 0)

    @property
    def is_h(self) -> bool:
        return abs(self.y1 - self.y2) < 1e-3

    @property
    def is_v(self) -> bool:
        return abs(self.x1 - self.x2) < 1e-3

    @property
    def is_diag(self) -> bool:
        return (not self.is_h) and (not self.is_v)

    @property
    def wire_channel(self) -> int:
        """Classify wire segment into channel 0 (`wire_H`), 1 (`wire_V`), or 2 (`wire_diag`)."""
        dx = abs(self.x2 - self.x1)
        dy = abs(self.y2 - self.y1)
        if dy < 1e-3 or (dx > 0.0 and dy / dx < 0.176327):
            return 0
        if dx < 1e-3 or (dy > 0.0 and dx / dy < 0.176327):
            return 1
        return 2

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class PlacedSymbol:
    comp_type: str
    x1: float
    y1: float
    x2: float
    y2: float
    pins: List[Tuple[float, float]]            # exact ordered pin coords
    pin_dirs: List[Tuple[float, float]]        # outward unit direction per pin
    extra_pins: List[Tuple[float, float, Tuple[float, float]]] = field(default_factory=list)
    ic_pin_anns: List[Annotation] = field(default_factory=list)
    label_hint: str = ""
    orient: str = "H"                          # "H" or "V"
    body_poly: Optional[List[Tuple[float, float]]] = None
    body_circle: Optional[Tuple[float, float, float]] = None


def _make_ic_pin_annotation(
    pin_pt: Tuple[float, float],
    exit_pt: Tuple[float, float],
    half_w: float,
    half_h: float,
) -> Annotation:
    """Build a class-24 `ic_pin` Annotation with exact `(pin, exit)` keypoints."""
    px, py = float(pin_pt[0]), float(pin_pt[1])
    ex, ey = float(exit_pt[0]), float(exit_pt[1])
    kps = [
        (px, py, KPT_VIS_VISIBLE),
        (ex, ey, KPT_VIS_VISIBLE),
        (0.0, 0.0, KPT_VIS_UNUSED),
        (0.0, 0.0, KPT_VIS_UNUSED),
    ]
    return Annotation(
        class_id=IC_PIN_CLASS_ID,
        x1=px - float(half_w),
        y1=py - float(half_h),
        x2=px + float(half_w),
        y2=py + float(half_h),
        keypoints=kps,
    )


# ---------------------------------------------------------------------------
# 2D Local Drawing Transform (guarantees exact rotation/mirror alignment)
# ---------------------------------------------------------------------------

class LocalDraw:
    """Draws geometry in local coordinates and maps cleanly to image pixels."""

    def __init__(
        self,
        img: np.ndarray,
        cx: float,
        cy: float,
        rot_deg: int = 0,
        flip_x: bool = False,
        flip_y: bool = False,
        scale: float = 1.0,
        ink: Tuple[int, int, int] = (0, 0, 0),
    ):
        self.img = img
        self.cx = float(cx)
        self.cy = float(cy)
        self.rot_deg = int(rot_deg) % 360
        self.flip_x = bool(flip_x)
        self.flip_y = bool(flip_y)
        self.scale = float(scale)
        self.ink = ink
        rad = math.radians(self.rot_deg)
        self._cos = math.cos(rad)
        self._sin = math.sin(rad)

    def pt(self, lx: float, ly: float) -> Tuple[float, float]:
        x = (-lx if self.flip_x else lx) * self.scale
        y = (-ly if self.flip_y else ly) * self.scale
        rx = x * self._cos - y * self._sin + self.cx
        ry = x * self._sin + y * self._cos + self.cy
        return (rx, ry)

    def ipt(self, lx: float, ly: float) -> Tuple[int, int]:
        rx, ry = self.pt(lx, ly)
        return (int(round(rx)), int(round(ry)))

    def vec(self, dx: float, dy: float) -> Tuple[float, float]:
        x = -dx if self.flip_x else dx
        y = -dy if self.flip_y else dy
        rx = x * self._cos - y * self._sin
        ry = x * self._sin + y * self._cos
        n = math.hypot(rx, ry) or 1.0
        return (rx / n, ry / n)

    def box_from_local(self, lx1: float, ly1: float, lx2: float, ly2: float) -> Tuple[float, float, float, float]:
        corners = [
            self.pt(lx1, ly1),
            self.pt(lx2, ly1),
            self.pt(lx2, ly2),
            self.pt(lx1, ly2),
        ]
        xs = [c[0] for c in corners]
        ys = [c[1] for c in corners]
        return (min(xs), min(ys), max(xs), max(ys))

    def line(self, x1: float, y1: float, x2: float, y2: float, thickness: int = 2, color=None):
        c = self.ink if color is None else color
        cv2.line(self.img, self.ipt(x1, y1), self.ipt(x2, y2), c, max(1, int(round(thickness))), cv2.LINE_AA)

    def polyline(self, pts: Sequence[Tuple[float, float]], thickness: int = 2, closed: bool = False, color=None):
        c = self.ink if color is None else color
        arr = np.array([self.ipt(x, y) for x, y in pts], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(self.img, [arr], closed, c, max(1, int(round(thickness))), cv2.LINE_AA)

    def fill_poly(self, pts: Sequence[Tuple[float, float]], color=None):
        c = self.ink if color is None else color
        arr = np.array([self.ipt(x, y) for x, y in pts], dtype=np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(self.img, [arr], c, cv2.LINE_AA)

    def rect(self, x1: float, y1: float, x2: float, y2: float, thickness: int = 2, fill=None, color=None):
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if fill is not None:
            self.fill_poly(pts, color=fill)
        if thickness > 0:
            self.polyline(pts, thickness=thickness, closed=True, color=color)

    def circle(self, lx: float, ly: float, r: float, thickness: int = 2, fill=None, color=None):
        c = self.ink if color is None else color
        center = self.ipt(lx, ly)
        rad = max(1, int(round(r * self.scale)))
        if fill is not None:
            cv2.circle(self.img, center, rad, fill, -1, cv2.LINE_AA)
        if thickness != 0:
            t = -1 if thickness < 0 else max(1, int(round(thickness)))
            cv2.circle(self.img, center, rad, c, t, cv2.LINE_AA)

    def arrow_head(self, tip_x: float, tip_y: float, from_x: float, from_y: float, length: float = 10.0, width: float = 7.0, color=None):
        dx = tip_x - from_x
        dy = tip_y - from_y
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        px, py = -uy, ux
        bx = tip_x - ux * length
        by = tip_y - uy * length
        hw = width * 0.5
        self.fill_poly(
            [(tip_x, tip_y), (bx + px * hw, by + py * hw), (bx - px * hw, by - py * hw)],
            color=color,
        )

    def plus_sign(self, lx: float, ly: float, arm: float = 4.5, thickness: int = 2):
        # Always draw '+' upright in image space near transformed center
        rx, ry = self.pt(lx, ly)
        a = max(3, int(round(arm * self.scale)))
        t = max(1, int(round(thickness)))
        ix, iy = int(round(rx)), int(round(ry))
        cv2.line(self.img, (ix - a, iy), (ix + a, iy), self.ink, t, cv2.LINE_AA)
        cv2.line(self.img, (ix, iy - a), (ix, iy + a), self.ink, t, cv2.LINE_AA)

    def minus_sign(self, lx: float, ly: float, arm: float = 4.5, thickness: int = 2):
        rx, ry = self.pt(lx, ly)
        a = max(3, int(round(arm * self.scale)))
        t = max(1, int(round(thickness)))
        ix, iy = int(round(rx)), int(round(ry))
        cv2.line(self.img, (ix - a, iy), (ix + a, iy), self.ink, t, cv2.LINE_AA)

