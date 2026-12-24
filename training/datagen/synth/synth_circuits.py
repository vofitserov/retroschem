#!/usr/bin/env python3
"""
Multi-style synthetic vintage schematic dataset generator for YOLOv11n-pose
(20 classes: 18 circuit symbols + junction + crossing, 4 pin keypoints per object).

Generates realistic connected Manhattan analog/RF/audio circuits matching:
  - 1970s Japanese service manuals (Pioneer SX-550 hi-res style: steep 6-peak zigzags,
    thick-bar caps, hatched-box '+' electrolytics, cursive-loop coils, arrow-shaft RF/IF
    transformers, circled BJTs/JFETs in all orientations, large TA7136P op-amps, bold
    HA1137 DIP ICs, chassis-rake grounds, halftone stipple bands, dash-dot PCB borders
    with empty terminal rings, coaxial jacks, '(A)/(B)' test points, vertical+horizontal text)
  - Classic US / European / ESP / TalkingElectronics schematics (IEC rectangular resistors,
    US zigzags, curved/hollow electrolytics, iron-core transformers, 3-bar/triangle grounds,
    NE5532 op-amps, batteries, pentagon net flags)

Outputs YOLO-pose dataset (`images/{train,val}`, `labels/{train,val}`, `data.yaml`)
plus a 2x2 annotated verification mosaic (`training/sample_mosaic.png`).
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Ensure repo root is importable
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


# ---------------------------------------------------------------------------
# Font discovery (cached per process)
# ---------------------------------------------------------------------------

_FONT_PATHS_REGULAR: List[str] = [
    "/Library/Fonts/RobotoCondensed-Regular-3.016.ttf",
    "/Library/Fonts/RobotoCondensed-Medium-3.016.ttf",
    "/Library/Fonts/Roboto-Regular-3.016.ttf",
    "/Library/Fonts/GoogleSans-Regular.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
]

_FONT_PATHS_BOLD: List[str] = [
    "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
    "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
    "/Library/Fonts/RobotoCondensed-Bold-3.016.ttf",
    "/Library/Fonts/Roboto-Bold-3.016.ttf",
    "/Library/Fonts/GoogleSans-Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
]

_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
_AVAILABLE_REGULAR: Optional[List[str]] = None
_AVAILABLE_BOLD: Optional[List[str]] = None


def _get_font(size: int, bold: bool, rng: random.Random) -> Optional[ImageFont.FreeTypeFont]:
    global _AVAILABLE_REGULAR, _AVAILABLE_BOLD
    if _AVAILABLE_REGULAR is None:
        _AVAILABLE_REGULAR = [p for p in _FONT_PATHS_REGULAR if os.path.exists(p)]
    if _AVAILABLE_BOLD is None:
        _AVAILABLE_BOLD = [p for p in _FONT_PATHS_BOLD if os.path.exists(p)]
    pool = _AVAILABLE_BOLD if (bold and _AVAILABLE_BOLD) else _AVAILABLE_REGULAR
    if not pool:
        return None
    path = rng.choice(pool)
    key = (path, size)
    if key not in _FONT_CACHE:
        try:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
        except Exception:
            return None
    return _FONT_CACHE[key]


# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Text rendering helper (supports PIL TTF + Hershey stencil + 90 deg rotation)
# ---------------------------------------------------------------------------

def draw_text_pil_or_cv(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    size: int = 16,
    bold: bool = False,
    vertical: bool = False,
    ink: Tuple[int, int, int] = (0, 0, 0),
    rng: Optional[random.Random] = None,
    center: bool = False,
) -> Tuple[int, int, int, int]:
    """Render crisp horizontal or 90°-CCW vertical schematic text onto BGR img.
    Returns drawn (x1, y1, x2, y2).
    """
    if rng is None:
        rng = random.Random(0)
    H, W = img.shape[:2]
    use_hershey = rng.random() < 0.22 and len(text) <= 10 and all(ord(c) < 128 for c in text)
    if use_hershey:
        font_face = cv2.FONT_HERSHEY_SIMPLEX if not bold else cv2.FONT_HERSHEY_DUPLEX
        fscale = max(0.38, size / 28.0)
        thick = 2 if (bold or size >= 18) else 1
        (tw, th), base = cv2.getTextSize(text, font_face, fscale, thick)
        pad = 4
        patch = np.full((th + base + 2 * pad, tw + 2 * pad), 255, dtype=np.uint8)
        cv2.putText(patch, text, (pad, pad + th), font_face, fscale, 0, thick, cv2.LINE_AA)
        mask = patch < 200
    else:
        font = _get_font(size, bold, rng)
        if font is None:
            font = ImageFont.load_default()
        dummy = Image.new("L", (4, 4), 255)
        dd = ImageDraw.Draw(dummy)
        bb = dd.textbbox((0, 0), text, font=font)
        tw = max(4, bb[2] - bb[0])
        th = max(4, bb[3] - bb[1])
        pad = 3
        pil_im = Image.new("L", (tw + 2 * pad, th + 2 * pad), 255)
        draw = ImageDraw.Draw(pil_im)
        draw.text((pad - bb[0], pad - bb[1]), text, fill=0, font=font)
        arr = np.array(pil_im)
        mask = arr < 190

    if vertical:
        # Rotate 90° CCW (reads bottom-to-top, standard Pioneer schematic convention!)
        mask = np.rot90(mask, k=1)

    mh, mw = mask.shape
    x0 = int(x - mw // 2) if center else int(x)
    y0 = int(y - mh // 2) if center else int(y)

    # Clip to canvas
    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(W, x0 + mw)
    dy1 = min(H, y0 + mh)
    if dx1 > dx0 and dy1 > dy0:
        sub_mask = mask[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
        roi = img[dy0:dy1, dx0:dx1]
        roi[sub_mask] = ink
    return (dx0, dy0, dx1, dy1)


# ---------------------------------------------------------------------------
# Realistic vintage text generators
# ---------------------------------------------------------------------------

def random_component_label(comp_type: str, idx: int, style: str, rng: random.Random) -> Tuple[str, str]:
    """Return (refdes, value_or_part) realistic for vintage schematics."""
    num = idx + rng.randint(1, 130)
    if comp_type == "res":
        if rng.random() < 0.12:
            ref = f"VR{rng.randint(1,6)}{rng.choice(['a','b',''])}"
            val = rng.choice(["10K", "50K", "100K", "100K A2", "250K", "5K"])
        else:
            ref = f"R{num}"
            val = rng.choice([
                "22", "47", "100", "220", "300", "470", "510", "1K", "1.2K", "1.6K", "2.2K",
                "2.4K", "2.7K", "3.3K", "3.6K", "3.9K", "4.3K", "4.7K", "6.8K", "10K", "12K",
                "15K", "16K", "18K", "22K", "33K", "47K", "51K", "56K", "62K", "75K", "100K",
                "110K", "120K", "180K", "220K", "240K", "330K", "430K", "470K", "560K", "910K",
                "1M", "2.2M", "4.7M", "2k2", "3k3", "4k7", "10k", "47k", "100k", "150(5W)",
            ])
        return ref, val
    if comp_type == "cap":
        if rng.random() < 0.15:
            ref = f"{rng.choice(['VC','TC'])}{rng.randint(1,6)}"
            val = rng.choice(["", "15P", "20P", "30P"])
        else:
            ref = f"C{num}"
            val = rng.choice([
                "5P", "10P", "15P", "18P", "22P", "39P", "47P", "56P", "100P", "220P",
                "470P", "1000P", "1200P", "0.001", "0.0022", "0.0035", "0.0047", "0.01",
                "0.018", "0.022", "0.047", "0.068", "0.1", "0.47", "10n", "22n", "100n", "1u",
            ])
        return ref, val
    if comp_type == "polcap":
        ref = f"C{num}"
        if style == "pioneer" or rng.random() < 0.65:
            val = rng.choice([
                "0.1/35", "0.47/50", "1/25", "1/50", "2.2/25", "4.7/25", "6.8/16",
                "10/16", "10/25", "10/35", "22/25", "47/6", "47/16", "47/25",
                "100/16", "100/25", "100/35", "220/50", "470/50",
            ])
        else:
            val = rng.choice(["4.7u", "10u", "22u", "47u", "100u", "220u", "470u"])
        return ref, val
    if comp_type == "ind":
        return f"L{rng.randint(1,18)}", rng.choice(["1.2uH", "2.2uH", "4.7uH", "10uH", "18uH", "47uH", "100uH", "10mH"])
    if comp_type == "transformer":
        return f"T{rng.randint(1,9)}", rng.choice(["", "10.7MHz", "455KHz", "IFT", "OSC"])
    if comp_type == "antenna":
        return rng.choice(["ANT", "ANT1", "FM ANT", "AM ANT"]), ""
    if comp_type == "diode":
        return f"D{rng.randint(1,25)}", rng.choice(["1S2473", "1S1555", "1N4148", "1N4004", "1S2076", "OA90"])
    if comp_type == "zener":
        return rng.choice([f"ZD{rng.randint(1,18)}", f"D{rng.randint(10,25)}"]), rng.choice(["WZ-140", "WZ-061", "WZ-130", "1N4742", "5.6V", "12V", "14V"])
    if comp_type == "npn":
        ref = f"{rng.choice(['Q','Q','TR'])}{rng.randint(1,25)}"
        part = rng.choice(["2SC1312", "2SC945A", "2SC1815", "2SD313", "2SC1345", "BC109", "BC338", "2N3904", "2SC828"])
        return ref, part
    if comp_type == "pnp":
        ref = f"{rng.choice(['Q','Q','TR'])}{rng.randint(1,25)}"
        part = rng.choice(["2SA733", "2SA726", "2SA816", "2SA1015", "2SB507", "BC557", "2N3906"])
        return ref, part
    if comp_type == "njf":
        return f"Q{rng.randint(1,12)}", rng.choice(["2SK55", "2SK30AW", "2SK30A", "2SK19", "2N5457", "J201", "BF245"])
    if comp_type == "pjf":
        return f"Q{rng.randint(1,12)}", rng.choice(["2SJ74", "2SJ44", "2N5460", "J175", "2SJ103"])
    if comp_type == "nmos":
        return f"Q{rng.randint(1,12)}", rng.choice(["2N7000", "BS170", "IRF540", "3SK45", "2SK134"])
    if comp_type == "pmos":
        return f"Q{rng.randint(1,12)}", rng.choice(["BS250", "IRF9540", "2SJ49", "VP2106"])
    if comp_type == "opamp":
        return rng.choice([f"Q{rng.randint(8,14)}", f"U{rng.randint(1,4)}A", f"IC{rng.randint(1,4)}"]), rng.choice(["TA7136P", "NE5532", "LM741", "TL072", "uPC4558"])
    if comp_type == "ic":
        return f"IC{rng.randint(1,6)}", rng.choice(["HA1137", "HA1156W-P", "PA3001", "TA7317P", "uPC577H", "LM386", "NE555", "CA3089"])
    if comp_type == "voltage":
        return rng.choice(["V1", "B1", "BT1", ""]), rng.choice(["12V", "15V", "9V", "1v5", "24V", "+B"])
    if comp_type == "crystal":
        ref = rng.choice([
            f"Z{rng.choice([101, 102, 103, 1, 2])}",
            f"CF{rng.randint(1, 4)}",
            f"X{rng.randint(1, 4)}",
            f"Y{rng.randint(1, 3)}",
            f"XTAL{rng.randint(1, 2)}",
            f"T{rng.choice([103, 104, 105])}",
        ])
        val = rng.choice([
            "10.7MM", "10.7MHz", "10.7M", "455K", "455kHz",
            "3.58MHz", "3.58M", "19K", "4.5M", "4.5MHz",
        ])
        return ref, val
    return "", ""


# ---------------------------------------------------------------------------
# 18 Multi-Style Symbol Renderers (all draw via LocalDraw, exact pins & bbox!)
# ---------------------------------------------------------------------------

def render_res(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    variant: Optional[str] = None,
) -> PlacedSymbol:
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    if variant is None:
        if style == "pioneer":
            variant = rng.choices(["pioneer_zig", "us_zig", "pot"], weights=[0.74, 0.12, 0.14])[0]
        elif style == "classic_gif":
            variant = rng.choices(["iec_rect", "us_zig", "pot"], weights=[0.52, 0.38, 0.10])[0]
        else:
            variant = rng.choices(["pioneer_zig", "us_zig", "iec_rect", "pot"], weights=[0.42, 0.22, 0.20, 0.16])[0]

    extra_pins = []
    if variant == "iec_rect":
        L = rng.uniform(36, 56)
        H = rng.uniform(13, 19)
        hl = L * 0.5
        hh = H * 0.5
        bg_fill = (255, 255, 255)
        ld.rect(-hl, -hh, hl, hh, thickness=stroke, fill=bg_fill)
        # Lead stubs inside bbox edge
        stub = 4.0
        ld.line(-hl - stub, 0, -hl, 0, thickness=stroke)
        ld.line(hl, 0, hl + stub, 0, thickness=stroke)
        # Optional internal value text like te_BlockingOscillator.gif
        if orient == "H" and L >= 42 and rng.random() < 0.25:
            val_txt = rng.choice(["2k7", "10k", "4k7", "1k", "47k", "100k"])
            draw_text_pil_or_cv(img, val_txt, int(cx), int(cy), size=max(10, int(H - 3)), bold=False, ink=ink, rng=rng, center=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - 3, hl + stub + 2, hh + 3)
        p0, p1 = ld.pt(-hl - stub, 0), ld.pt(hl + stub, 0)
        d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
        return PlacedSymbol("res", bx1, by1, bx2, by2, [p0, p1], [d0, d1], orient=orient)

    # Zigzag (Pioneer steep 6-peak, US zigzag, or Potentiometer)
    if variant == "pioneer_zig":
        n_peaks = rng.choice([5, 6, 6, 6, 7])
        L = rng.uniform(44, 66)
        amp = rng.uniform(8.0, 12.5)
        t = max(2, stroke + rng.choice([0, 1]))
    elif variant == "pot":
        n_peaks = rng.choice([6, 7])
        L = rng.uniform(54, 78)
        amp = rng.uniform(8.5, 13.0)
        t = max(2, stroke + rng.choice([0, 1]))
    else:
        n_peaks = rng.choice([4, 5, 6])
        L = rng.uniform(36, 56)
        amp = rng.uniform(7.5, 11.5)
        t = max(2, stroke)

    hl = L * 0.5
    stub = 4.0
    pts = [(-hl - stub, 0.0), (-hl, 0.0)]
    step = L / (n_peaks * 2.0)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    for i in range(n_peaks):
        px = -hl + step * (2 * i + 1)
        pts.append((px, sign * amp))
        sign = -sign
    pts.append((hl, 0.0))
    pts.append((hl + stub, 0.0))
    ld.polyline(pts, thickness=t)

    by_lo = -amp - 4
    by_hi = amp + 4
    if variant == "pot":
        # Wiper arrow from one side pointing to center of zigzag (like VR1a/VR2a in tile_10)
        side = rng.choice([-1.0, 1.0])
        wy_tip = side * (amp + 2.0)
        wy_out = side * (amp + rng.uniform(16.0, 24.0))
        ld.line(0.0, wy_out, 0.0, wy_tip, thickness=max(2, stroke))
        ld.arrow_head(0.0, wy_tip, 0.0, wy_out, length=9.0, width=7.0)
        if side < 0:
            by_lo = wy_out - 2
        else:
            by_hi = wy_out + 2
        extra_pins.append((*ld.pt(0.0, wy_out), ld.vec(0.0, side)))

    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, by_lo, hl + stub + 2, by_hi)
    p0, p1 = ld.pt(-hl - stub, 0.0), ld.pt(hl + stub, 0.0)
    d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
    lhint = "pot" if variant == "pot" else ""
    return PlacedSymbol("res", bx1, by1, bx2, by2, [p0, p1], [d0, d1], extra_pins=extra_pins, label_hint=lhint, orient=orient)


def render_cap(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    variant: Optional[str] = None,
) -> PlacedSymbol:
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    if variant is None:
        if style == "pioneer":
            variant = rng.choices(["thick", "thin", "var_arrow", "var_tbar"], weights=[0.66, 0.14, 0.10, 0.10])[0]
        elif style == "classic_gif":
            variant = rng.choices(["thick", "thin", "var_arrow"], weights=[0.42, 0.50, 0.08])[0]
        else:
            variant = rng.choices(["thick", "thin", "var_arrow", "var_tbar"], weights=[0.45, 0.25, 0.15, 0.15])[0]

    plate_h = rng.uniform(22, 36)
    hh = plate_h * 0.5
    gap = rng.uniform(7.5, 13.5)
    hg = gap * 0.5
    if variant in ("thick", "var_arrow", "var_tbar"):
        bar_w = rng.uniform(4.5, 8.5)
    else:
        bar_w = rng.uniform(2.0, 3.8)

    # Left & right plates
    ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
    ld.rect(hg, -hh, hg + bar_w, hh, thickness=0, fill=ink)
    stub = 4.5
    ld.line(-hg - bar_w - stub, 0, -hg - bar_w, 0, thickness=stroke)
    ld.line(hg + bar_w, 0, hg + bar_w + stub, 0, thickness=stroke)

    extra_x = 0.0
    extra_y = 0.0
    if variant in ("var_arrow", "var_tbar"):
        # Diagonal tuning shaft across capacitor plates (matches VC1 / TC1 in tile_02!)
        s = rng.choice([-1.0, 1.0])
        ax1, ay1 = -hg - bar_w - 8.0, s * (hh + 8.0)
        ax2, ay2 = hg + bar_w + 10.0, -s * (hh + 10.0)
        ld.line(ax1, ay1, ax2, ay2, thickness=max(2, stroke))
        if variant == "var_arrow":
            ld.arrow_head(ax2, ay2, ax1, ay1, length=10.0, width=7.5)
        else:
            # Flat perpendicular T-bar tip (TC1 trimmer cap style)
            dx, dy = ax2 - ax1, ay2 - ay1
            d = math.hypot(dx, dy) or 1.0
            px, py = -dy / d * 6.5, dx / d * 6.5
            ld.line(ax2 - px, ay2 - py, ax2 + px, ay2 + py, thickness=max(2, stroke))
        extra_x = 10.0
        extra_y = 10.0

    bx1, by1, bx2, by2 = ld.box_from_local(
        -hg - bar_w - stub - 2 - extra_x * 0.4,
        -hh - 4 - extra_y,
        hg + bar_w + stub + 2 + extra_x * 0.4,
        hh + 4 + extra_y,
    )
    p0, p1 = ld.pt(-hg - bar_w - stub, 0.0), ld.pt(hg + bar_w + stub, 0.0)
    d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
    lhint = "varcap" if variant in ("var_arrow", "var_tbar") else ""
    return PlacedSymbol("cap", bx1, by1, bx2, by2, [p0, p1], [d0, d1], label_hint=lhint, orient=orient)


def render_polcap(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    # Polarity can face either way along the axis! kp0 = pos, kp1 = neg.
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    if style == "pioneer":
        variant = rng.choices(
            ["pioneer_compact", "pioneer_hatch", "hollow_solid", "curved"],
            weights=[0.52, 0.30, 0.10, 0.08],
        )[0]
    elif style == "classic_gif":
        variant = rng.choices(
            ["curved", "hollow_solid", "pioneer_compact", "pioneer_hatch"],
            weights=[0.46, 0.32, 0.12, 0.10],
        )[0]
    else:
        variant = rng.choices(
            ["pioneer_compact", "pioneer_hatch", "hollow_solid", "curved"],
            weights=[0.44, 0.24, 0.16, 0.16],
        )[0]

    stub = 5.0

    # Positive plate on -x side, negative plate on +x side in local coords
    if variant == "pioneer_compact":
        # Authentic compact Pioneer electrolytic (C4, C11, C17, C19, C23, C48, C63!):
        # Tight 3-5.5px gap, bold 7-10px hatched box (+ side), thick 5-7px solid black bar (- side), tucked '+'
        plate_h = rng.uniform(22, 32)
        hh = plate_h * 0.5
        gap = rng.uniform(3.0, 5.5)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.8)
        neg_w = rng.uniform(4.8, 7.2)
        t_box = max(2, stroke)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=t_box, fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 3])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1.0, ty - 3.5, -hg - 1.0, ty + 3.5, thickness=max(2, stroke))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - pos_w - rng.uniform(5.0, 8.0), plus_side * (hh * rng.uniform(0.60, 0.85)), arm=rng.uniform(4.0, 5.5), thickness=max(2, stroke))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    elif variant == "pioneer_hatch":
        # Slightly wider Pioneer hatched electrolytic
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(6.0, 10.5)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.5)
        neg_w = rng.uniform(5.0, 7.5)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 4])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1, ty - 3.5, -hg - 1, ty + 3.5, thickness=max(2, stroke - 1))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - pos_w - 6.0, plus_side * (hh * 0.72), arm=4.5, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    elif variant == "hollow_solid":
        # TE PhaseShiftOsc style: hollow white rectangle (+ side) + solid black bar (- side)
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(6.5, 11.5)
        hg = gap * 0.5
        pos_w = rng.uniform(5.5, 8.5)
        neg_w = rng.uniform(5.0, 8.0)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        if rng.random() < 0.75:
            plus_side = rng.choice([-1.0, 1.0])
            ld.plus_sign(-hg - pos_w - 6.0, plus_side * (hh * 0.72), arm=4.0, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    else:
        # Classic curved-plate electrolytic
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(7.0, 11.5)
        hg = gap * 0.5
        bar_w = rng.uniform(2.5, 5.0)
        ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
        arc_pts = []
        for k in range(13):
            u = -1.0 + 2.0 * k / 12.0
            ay = u * hh
            ax = hg + 5.5 * (u * u)
            arc_pts.append((ax, ay))
        ld.polyline(arc_pts, thickness=max(2, stroke + 1))
        ld.line(-hg - bar_w - stub, 0, -hg - bar_w, 0, thickness=stroke)
        ld.line(hg, 0, hg + 5.5 + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - bar_w - 6.0, plus_side * (hh * 0.7), arm=4.5, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - bar_w - stub - 3, hg + 5.5 + stub + 3
        p_pos = ld.pt(-hg - bar_w - stub, 0.0)
        p_neg = ld.pt(hg + 5.5 + stub, 0.0)

    bx1, by1, bx2, by2 = ld.box_from_local(lx_min, -hh - 6, lx_max, hh + 6)
    d_pos, d_neg = ld.vec(-1, 0), ld.vec(1, 0)
    return PlacedSymbol("polcap", bx1, by1, bx2, by2, [p_pos, p_neg], [d_pos, d_neg], orient=orient)


def _draw_coil_winding_r0(
    ld: LocalDraw,
    x_spine: float,
    y0: float,
    y1: float,
    n_loops: int,
    amp: float,
    coil_style: str,
    stroke: int,
) -> None:
    """Draw a single coil winding in canonical `R0` local coordinates:
    spine at `lx = x_spine`, `ly` running from `y0` (top / p0 end) to `y1` (bottom / p1 end),
    and all loops bulging strictly RIGHT (`+lx` from `x_spine` to `x_spine + amp`).
    """
    span = y1 - y0
    n_loops = max(1, int(n_loops))
    step = span / float(n_loops)

    if coil_style == "cursive":
        # Authentic Pioneer prolate-cycloid open-loop coil (crossing eyelets at spine)
        pts: List[Tuple[float, float]] = [(x_spine, y0)]
        samples_per_loop = 28
        total = n_loops * samples_per_loop
        retro = step * 0.26
        for i in range(total + 1):
            t = i / float(samples_per_loop)
            theta = 2.0 * math.pi * t
            edge_taper = min(1.0, t / 0.18, (n_loops - t) / 0.18) if n_loops >= 2 else 1.0
            py = y0 + t * step - retro * edge_taper * math.sin(theta)
            px = x_spine + amp * 0.5 * (1.0 - math.cos(theta))
            pts.append((px, py))
        pts.append((x_spine, y1))
        ld.polyline(pts, thickness=stroke)
        return

    if coil_style == "tight_scalloped":
        # Full, tightly pinched scalloped loops (Japanese/European IF & audio chokes)
        pts = []
        samples = 16
        for k in range(n_loops):
            yc = y0 + (k + 0.5) * step
            for j in range(samples + 1):
                u = -1.0 + 2.0 * j / float(samples)  # -1 -> +1
                theta = 0.5 * math.pi * u
                c = max(0.0, math.cos(theta))
                px = x_spine + amp * (c ** 0.72)
                py = yc + (step * 0.5) * (u + 0.14 * math.sin(math.pi * u))
                pts.append((px, py))
        ld.polyline(pts, thickness=stroke)
        return

    if coil_style == "elongated_if":
        # Slender elongated IF/RF transformer loops (high amp/step ratio, crisp loops)
        pts = [(x_spine, y0)]
        samples = 22
        for k in range(n_loops):
            yc = y0 + (k + 0.5) * step
            for j in range(samples + 1):
                u = -1.0 + 2.0 * j / float(samples)
                theta = 0.5 * math.pi * u
                c = max(0.0, math.cos(theta))
                px = x_spine + amp * (c ** 0.85)
                py = yc + (step * 0.5) * (u + 0.08 * math.sin(math.pi * u))
                pts.append((px, py))
        pts.append((x_spine, y1))
        ld.polyline(pts, thickness=stroke)
        return

    # Default `"semicircular"`: classic semicircular / elliptical vintage humps
    pts = []
    samples = 14
    for k in range(n_loops):
        yc = y0 + (k + 0.5) * step
        ry = step * 0.5
        for j in range(samples + 1):
            ang = -0.5 * math.pi + math.pi * (j / float(samples))  # -pi/2 -> +pi/2
            px = x_spine + amp * math.cos(ang)
            py = yc + ry * math.sin(ang)
            pts.append((px, py))
    ld.polyline(pts, thickness=stroke)


def _draw_dashed_local_line(
    ld: LocalDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness: int,
    dash_len: float = 10.0,
    gap_len: float = 6.5,
    *,
    outline_mask: Optional[np.ndarray] = None,
) -> None:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 2.0:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    t_int = max(1, int(round(thickness)))
    pos = 0.0
    while pos < dist:
        e = min(dist, pos + dash_len)
        ld.line(x0 + ux * pos, y0 + uy * pos, x0 + ux * e, y0 + uy * e, thickness=t_int)
        if outline_mask is not None:
            cv2.line(
                outline_mask,
                ld.ipt(x0 + ux * pos, y0 + uy * pos),
                ld.ipt(x0 + ux * e, y0 + uy * e),
                255,
                t_int,
                cv2.LINE_8,
            )
        pos = e + gap_len


def _choose_tap_cusps(
    n_loops: int,
    n_taps: int,
    rng: random.Random,
    *,
    prefer_center: bool = True,
) -> List[int]:
    """Select sorted internal cusp indices `1 <= k <= n_loops - 1` for 1 or 2 taps."""
    if n_taps <= 0 or n_loops < 2:
        return []
    if n_taps == 1:
        if n_loops == 2:
            return [1]
        center_cands = [n_loops // 2] if (n_loops % 2 == 0) else [n_loops // 2, n_loops // 2 + 1]
        off_cands = [k for k in range(1, n_loops) if k not in center_cands]
        if prefer_center and rng.random() < 0.56:
            return [rng.choice(center_cands)]
        if off_cands:
            return [rng.choice(off_cands)]
        return [rng.choice(center_cands)]

    # 2 taps (4-pin winding): pick two well-separated cusps k1 < k2
    if n_loops == 3:
        return [1, 2]
    pairs: List[Tuple[int, int]] = []
    min_gap = 2 if n_loops >= 4 else 1
    for k1 in range(1, n_loops - 1):
        for k2 in range(k1 + min_gap, n_loops):
            pairs.append((k1, k2))
    if not pairs:
        pairs = [(1, max(2, n_loops - 1))]
    k1, k2 = rng.choice(pairs)
    return [k1, k2]


def _render_single_winding_on_ld(
    ld: LocalDraw,
    x_spine: float,
    y_center: float,
    L: float,
    n_loops: int,
    amp: float,
    coil_style: str,
    lead_style: str,
    n_taps: int,
    tap_sides: Sequence[float],
    stroke: int,
    rng: random.Random,
    *,
    stub: float = 5.0,
    side_stub: float = 8.0,
    core_kind: str = "none",
    label_hint: str = "",
) -> PlacedSymbol:
    """Render one canonical `R0` winding on an existing `LocalDraw` transform and return
    a `PlacedSymbol("ind", ...)` with exact ordered keypoints `(p0, p1[, tap1[, tap2]])`
    satisfying the screen-space right-hand rule `b = (d_y, -d_x)` for ALL 4 rotations.
    """
    hl = 0.5 * L
    y0 = y_center - hl
    y1 = y_center + hl
    coil_t = max(1, int(round(stroke)))

    # 1) Draw the coil loops bulging strictly in `+lx` (x_spine .. x_spine + amp)
    _draw_coil_winding_r0(ld, x_spine, y0, y1, n_loops, amp, coil_style, coil_t)

    # 2) Draw end leads (`p0` at y0 end, `p1` at y1 end)
    if lead_style == "side_exit":
        # Perpendicular leads exiting the spine/back side (`-lx`), matching real RF/IF/power transformers!
        p0_l = (x_spine - side_stub, y0)
        p1_l = (x_spine - side_stub, y1)
        ld.line(p0_l[0], p0_l[1], x_spine, y0, thickness=coil_t)
        ld.line(p1_l[0], p1_l[1], x_spine, y1, thickness=coil_t)
        d0_l = (-1.0, 0.0)
        d1_l = (-1.0, 0.0)
        lx_min = x_spine - side_stub - 2.0
        ly_min = y0 - 3.5
        ly_max = y1 + 3.5
    else:
        # Axial leads along `x = x_spine`
        p0_l = (x_spine, y0 - stub)
        p1_l = (x_spine, y1 + stub)
        ld.line(p0_l[0], p0_l[1], x_spine, y0, thickness=coil_t)
        ld.line(x_spine, y1, p1_l[0], p1_l[1], thickness=coil_t)
        d0_l = (0.0, -1.0)
        d1_l = (0.0, 1.0)
        lx_min = x_spine - 3.5
        ly_min = y0 - stub - 2.0
        ly_max = y1 + stub + 2.0

    lx_max = x_spine + amp + 3.5

    # 3) Draw 0, 1, or 2 middle taps (exiting EITHER spine side `-1` OR bulge side `+1`)
    pins_local: List[Tuple[float, float]] = [p0_l, p1_l]
    dirs_local: List[Tuple[float, float]] = [d0_l, d1_l]
    has_bulge_tap = False

    if n_taps > 0:
        cusps = _choose_tap_cusps(n_loops, n_taps, rng)
        # Ensure strict ordering: both axial projection AND Euclidean distance from p0 increase!
        step = L / float(n_loops)
        tap_records: List[Tuple[float, float, float, float]] = []  # (y_tap, t_side, tap_x, dx_out)
        for ti, k_cusp in enumerate(cusps):
            y_tap = y0 + k_cusp * step
            t_side = float(tap_sides[ti]) if ti < len(tap_sides) else -1.0
            if t_side >= 0.0:
                has_bulge_tap = True
                tap_ext = rng.uniform(7.0, 12.0)
                tap_x = x_spine + amp + tap_ext
                tap_records.append((y_tap, +1.0, tap_x, +1.0))
            else:
                tap_len = side_stub if lead_style == "side_exit" else rng.uniform(9.0, 14.5)
                tap_x = x_spine - tap_len
                tap_records.append((y_tap, -1.0, tap_x, -1.0))

        # Safety check for 4-pin mixed-side taps: ensure dist(tap1, p0) < dist(tap2, p0) strictly
        if len(tap_records) == 2:
            d1_sq = (tap_records[0][2] - p0_l[0]) ** 2 + (tap_records[0][0] - p0_l[1]) ** 2
            d2_sq = (tap_records[1][2] - p0_l[0]) ** 2 + (tap_records[1][0] - p0_l[1]) ** 2
            if d1_sq >= d2_sq - 9.0:
                # Match tap1 side to spine side so axial & Euclidean distances strictly agree
                tap_len = side_stub if lead_style == "side_exit" else rng.uniform(9.0, 14.0)
                tap_records[0] = (tap_records[0][0], -1.0, x_spine - tap_len, -1.0)
                has_bulge_tap = any(tr[1] > 0.0 for tr in tap_records)

        dot_r = max(2.0, min(3.4, coil_t * 1.05))
        for y_tap, t_side, tap_x, dx_out in tap_records:
            if t_side < 0.0:
                ld.line(tap_x, y_tap, x_spine, y_tap, thickness=coil_t)
                if rng.random() < 0.78:
                    ld.circle(x_spine, y_tap, dot_r, thickness=-1)
                lx_min = min(lx_min, tap_x - 2.0)
            else:
                # Bulge-side tap: crisp orthogonal wire from inter-loop cusp out past loop crests
                ld.line(x_spine, y_tap, tap_x, y_tap, thickness=coil_t)
                if rng.random() < 0.80:
                    attach_x = x_spine + (0.0 if coil_style != "cursive" else amp * 0.12)
                    ld.circle(attach_x, y_tap, dot_r, thickness=-1)
                lx_max = max(lx_max, tap_x + 2.0)
            pins_local.append((tap_x, y_tap))
            dirs_local.append((dx_out, 0.0))

    # 4) Optional standalone core line(s) on the bulge side (`+lx`, never crossing a bulge tap!)
    if core_kind != "none" and not has_bulge_tap:
        gap1 = rng.uniform(3.0, 5.5)
        gap2 = rng.uniform(3.0, 5.0)
        bar_t = max(2, coil_t)
        cx1 = x_spine + amp + gap1
        if core_kind == "double_bar":
            cx2 = cx1 + gap2
            ld.line(cx1, y0 + 1.0, cx1, y1 - 1.0, thickness=bar_t)
            ld.line(cx2, y0 + 1.0, cx2, y1 - 1.0, thickness=bar_t)
            lx_max = max(lx_max, cx2 + 3.0)
        elif core_kind == "single_bar":
            ld.line(cx1, y0 + 1.5, cx1, y1 - 1.5, thickness=bar_t)
            lx_max = max(lx_max, cx1 + 3.0)
        elif core_kind == "dashed":
            _draw_dashed_local_line(ld, cx1, y0, cx1, y1, bar_t, dash_len=max(6.0, L / 7.0), gap_len=max(4.0, L / 11.0))
            lx_max = max(lx_max, cx1 + 3.0)
        elif core_kind == "tuning_arrow":
            # Single Pioneer-style tuning arrow shaft along bulge side (like T3 in tile_04!)
            ext = rng.uniform(8.0, 14.0)
            if rng.random() < 0.5:
                ld.line(cx1, y1 + 2.0, cx1, y0 - ext, thickness=bar_t)
                ld.arrow_head(cx1, y0 - ext - 2.0, cx1, y1, length=9.5, width=6.5)
                ly_min = min(ly_min, y0 - ext - 3.0)
            else:
                ld.line(cx1, y0 - 2.0, cx1, y1 + ext, thickness=bar_t)
                ld.arrow_head(cx1, y1 + ext + 2.0, cx1, y0, length=9.5, width=6.5)
                ly_max = max(ly_max, y1 + ext + 3.0)
            lx_max = max(lx_max, cx1 + 4.0)

    bx1, by1, bx2, by2 = ld.box_from_local(lx_min, ly_min, lx_max, ly_max)
    pins_world = [ld.pt(px, py) for px, py in pins_local]
    dirs_world = [ld.vec(dx, dy) for dx, dy in dirs_local]
    # Ensure bbox encloses every visible keypoint with a small safety margin
    for px, py in pins_world:
        bx1 = min(bx1, px - 1.5)
        by1 = min(by1, py - 1.5)
        bx2 = max(bx2, px + 1.5)
        by2 = max(by2, py + 1.5)

    orient_axis = "V" if ld.rot_deg in (0, 180) else "H"
    return PlacedSymbol(
        "ind",
        bx1,
        by1,
        bx2,
        by2,
        pins_world,
        dirs_world,
        label_hint=label_hint,
        orient=orient_axis,
    )


def render_ind(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
    n_taps: Optional[int] = None,
    coil_style: Optional[str] = None,
    n_loops: Optional[int] = None,
    lead_style: Optional[str] = None,
    tap_sides: Optional[Sequence[float]] = None,
    allow_core: bool = True,
    core_kind: Optional[str] = None,
    max_span: Optional[float] = None,
    label_hint: str = "",
) -> PlacedSymbol:
    """Render an independent standalone 2-pin, 3-pin, or 4-pin coil in any of the 4
    canonical right-hand-rule rotations (`R0=0`, `R90=90`, `R180=180`, `R270=270`).

    - Preserves full backwards compatibility with positional `(img, cx, cy, orient, style, stroke, ink, rng)`.
    - Deliberately oversamples 3-pin (~27%) and 4-pin (~15%) tapped coils (~42% tapped total).
    - Emits `PlacedSymbol("ind", ...)` with `(p0, p1[, tap1[, tap2]])` keypoints.
    """
    if rot_deg is None:
        rot = rng.choice([0, 180]) if orient == "V" else rng.choice([90, 270])
    else:
        rot = int(rot_deg) % 360
        if rot not in (0, 90, 180, 270):
            rot = (round(rot / 90.0) * 90) % 360

    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    # Choose authentic coil visual style
    if coil_style is None:
        if style == "pioneer":
            coil_style = rng.choices(
                ["cursive", "semicircular", "tight_scalloped", "elongated_if"],
                weights=[0.46, 0.22, 0.16, 0.16],
            )[0]
        elif style == "classic_gif":
            coil_style = rng.choices(
                ["semicircular", "tight_scalloped", "cursive", "elongated_if"],
                weights=[0.50, 0.26, 0.14, 0.10],
            )[0]
        else:
            coil_style = rng.choices(
                ["semicircular", "tight_scalloped", "cursive", "elongated_if"],
                weights=[0.32, 0.24, 0.26, 0.18],
            )[0]

    # Deliberately oversample 3-pin & 4-pin tapped coils (~42% tapped!)
    if n_taps is None:
        n_taps = rng.choices([0, 1, 2], weights=[0.58, 0.27, 0.15])[0]
    n_taps = max(0, min(2, int(n_taps)))

    # Choose loop count in [3..7] (ensure enough cusps for dual-tapped 4-pin coils)
    if n_loops is None:
        if coil_style == "elongated_if":
            pool_loops = [5, 6, 7]
        elif n_taps == 2:
            pool_loops = [4, 5, 6, 7]
        elif n_taps == 1:
            pool_loops = [3, 4, 5, 6, 7]
        else:
            pool_loops = [3, 4, 5, 6, 7]
        n_loops = rng.choice(pool_loops)
    n_loops = max(3 if n_taps < 2 else 3, min(7, int(n_loops)))

    is_thin_gif_choke = (style == "classic_gif" and coil_style == "semicircular" and n_taps == 0 and rng.random() < 0.65)
    if is_thin_gif_choke:
        pitch = rng.uniform(9.5, 13.5)
        L = max(34.0, min(72.0, n_loops * pitch))
        amp = rng.uniform(7.5, 12.5)
        coil_t = rng.choice([1, 2, 2])
    elif coil_style == "elongated_if":
        pitch = rng.uniform(11.5, 15.0)
        L = max(56.0, min(104.0, n_loops * pitch))
        amp = rng.uniform(15.5, 22.0)
        coil_t = max(2, stroke)
    elif coil_style == "tight_scalloped":
        pitch = rng.uniform(11.5, 15.5)
        L = max(40.0, min(92.0, n_loops * pitch))
        amp = rng.uniform(12.0, 18.5)
        coil_t = max(2, stroke)
    elif coil_style == "cursive":
        pitch = rng.uniform(13.0, 17.5)
        L = max(44.0, min(106.0, n_loops * pitch))
        amp = rng.uniform(14.5, 22.0)
        coil_t = max(2, stroke)
    else:
        pitch = rng.uniform(12.0, 17.0)
        L = max(40.0, min(98.0, n_loops * pitch))
        amp = rng.uniform(11.5, 18.0)
        coil_t = max(2, stroke)

    if max_span is not None and L > max_span:
        scale_f = max(0.55, float(max_span) / max(1.0, L))
        L = max(34.0, float(max_span))
        amp = max(8.5, amp * min(1.0, scale_f + 0.18))

    if lead_style is None:
        lead_style = "axial"

    # Choose tap exit sides (both spine `-1.0` and bulge `+1.0` sides!)
    chosen_tap_sides: List[float] = []
    if n_taps > 0:
        if tap_sides is not None:
            chosen_tap_sides = [float(s) for s in tap_sides]
        elif n_taps == 1:
            chosen_tap_sides = [rng.choices([-1.0, +1.0], weights=[0.55, 0.45])[0]]
        else:
            mode = rng.choices(["both_spine", "both_bulge", "mixed"], weights=[0.46, 0.34, 0.20])[0]
            if mode == "both_spine":
                chosen_tap_sides = [-1.0, -1.0]
            elif mode == "both_bulge":
                chosen_tap_sides = [+1.0, +1.0]
            else:
                # Put spine first and bulge second so dist(tap1, p0) < dist(tap2, p0) holds comfortably
                chosen_tap_sides = [-1.0, +1.0] if rng.random() < 0.70 else [+1.0, -1.0]

    has_bulge_tap = any(s > 0.0 for s in chosen_tap_sides)
    resolved_core = "none"
    if core_kind is not None:
        resolved_core = "none" if has_bulge_tap else str(core_kind)
    elif allow_core and not has_bulge_tap:
        core_prob = 0.80 if is_thin_gif_choke else (0.45 if style in ("classic_gif", "yamaha") else 0.36)
        if rng.random() < core_prob:
            resolved_core = rng.choices(
                ["double_bar", "single_bar", "dashed", "tuning_arrow"],
                weights=[0.42, 0.16, 0.24, 0.18],
            )[0]

    return _render_single_winding_on_ld(
        ld,
        x_spine=0.0,
        y_center=0.0,
        L=L,
        n_loops=n_loops,
        amp=amp,
        coil_style=coil_style,
        lead_style=lead_style,
        n_taps=n_taps,
        tap_sides=chosen_tap_sides,
        stroke=coil_t,
        rng=rng,
        stub=4.5,
        side_stub=rng.uniform(7.0, 11.0),
        core_kind=resolved_core,
        label_hint=label_hint,
    )


def render_transformer_assembly(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    n_windings: Optional[int] = None,
    core_style: Optional[str] = None,
    shield_box: Optional[bool] = None,
    add_tuning_cap: Optional[bool] = None,
    base_rot_deg: Optional[int] = None,
    force_tap_counts: Optional[Sequence[int]] = None,
    triple_parallel_mode: Optional[bool] = None,
    outline_mask: Optional[np.ndarray] = None,
) -> Tuple[List[PlacedSymbol], List[WireSeg], Tuple[float, float, float, float]]:
    """Render a realistic 2-winding or 3-winding transformer / IF can emitting ONLY
    independent `ind` (`class 3`) winding symbols (ZERO class 4 `transformer` boxes!)
    plus an optional parallel tuning `cap` symbol and connecting wire segments.

    Canonical facing orientations:
      - Vertical (`base_rot_deg in {0, 180}`):   facing `R0 <-> R180` windings
      - Horizontal (`base_rot_deg in {90, 270}`): facing `R90 <-> R270` windings

    Returns `(symbols, extra_wires, assembly_bbox_xyxy)`.
    """
    if base_rot_deg is None:
        base_rot = rng.choice([0, 180]) if orient == "V" else rng.choice([90, 270])
    else:
        base_rot = int(base_rot_deg) % 360

    # Local frame of the transformer assembly:
    #   Left side (`lx < 0`) windings bulge RIGHT (`+lx`, rot = base_rot)
    #   Right side (`lx > 0`) windings bulge LEFT (`-lx`, rot = (base_rot + 180) % 360)
    # Rotating the whole assembly by `base_rot = 90` or `270` produces exact `R90 <-> R270` horizontal transformers!
    ld_asm = LocalDraw(img, cx, cy, rot_deg=base_rot, ink=ink)

    if n_windings is None:
        n_windings = rng.choices([2, 3], weights=[0.64, 0.36])[0]
    n_windings = 3 if n_windings >= 3 else 2

    if core_style is None:
        if style == "pioneer":
            core_style = rng.choices(
                ["tuning_slug", "ferrite_dashed", "iron_double", "air"],
                weights=[0.42, 0.24, 0.20, 0.14],
            )[0]
        elif style == "classic_gif":
            core_style = rng.choices(
                ["iron_double", "ferrite_dashed", "air", "tuning_slug"],
                weights=[0.48, 0.24, 0.16, 0.12],
            )[0]
        else:
            core_style = rng.choices(
                ["iron_double", "ferrite_dashed", "tuning_slug", "air"],
                weights=[0.30, 0.26, 0.28, 0.16],
            )[0]

    # Pick coil visual style shared by coupled windings
    if style == "pioneer":
        c_style = rng.choices(["cursive", "elongated_if", "semicircular", "tight_scalloped"], weights=[0.48, 0.24, 0.16, 0.12])[0]
    elif style == "classic_gif":
        c_style = rng.choices(["semicircular", "tight_scalloped", "cursive", "elongated_if"], weights=[0.48, 0.26, 0.16, 0.10])[0]
    else:
        c_style = rng.choices(["semicircular", "cursive", "elongated_if", "tight_scalloped"], weights=[0.30, 0.30, 0.22, 0.18])[0]

    coil_t = max(2, stroke)
    amp = rng.uniform(13.5, 19.5)
    core_gap = rng.uniform(18.0, 28.0) if core_style != "air" else rng.uniform(15.0, 22.0)
    half_gap = 0.5 * core_gap
    side_stub = rng.uniform(7.0, 10.5)

    # Plan winding specs: each tuple = (side_sign: -1 left/+1 right, x_spine_asm, y_center_asm, L, n_loops, amp_w, n_taps)
    # Note: for a winding at `side_sign == -1`, its spine is at `-(half_gap + amp_w)` and loops bulge `+lx` toward `-half_gap`.
    # For a winding at `side_sign == +1`, its spine is at `+(half_gap + amp_w)` and loops bulge `-lx` toward `+half_gap`.
    winding_specs: List[Tuple[int, float, float, float, int, float, int]] = []

    def _pick_winding_taps(max_taps: int = 2) -> int:
        if max_taps == 0:
            return 0
        if max_taps == 1:
            return rng.choices([0, 1], weights=[0.66, 0.34])[0]
        return rng.choices([0, 1, 2], weights=[0.60, 0.27, 0.13])[0]

    triple_parallel = False
    if n_windings == 2:
        n1 = rng.choice([4, 5, 6, 7])
        asym = rng.random() < 0.38
        n2 = rng.choice([3, 4]) if asym else rng.choice([4, 5, 6, 7])
        pitch = rng.uniform(12.5, 16.5) if c_style != "elongated_if" else rng.uniform(11.5, 14.5)
        L1 = max(52.0, min(116.0, n1 * pitch))
        L2 = max(38.0, min(L1, n2 * pitch)) if asym else max(48.0, min(116.0, n2 * pitch))
        y2_off = rng.uniform(-(L1 - L2) * 0.42, (L1 - L2) * 0.42) if L1 > L2 + 6.0 else 0.0
        t1 = _pick_winding_taps(2 if n1 >= 4 else 1)
        t2 = _pick_winding_taps(2 if n2 >= 4 else 1)
        # Ensure strong tap diversity (~38-42% tapped windings overall)
        winding_specs.append((-1, -(half_gap + amp), 0.0, L1, n1, amp, t1))
        winding_specs.append((+1, +(half_gap + amp), y2_off, L2, n2, amp, t2))
        core_y_lo = min(-0.5 * L1, y2_off - 0.5 * L2)
        core_y_hi = max(+0.5 * L1, y2_off + 0.5 * L2)
        x_core_centers = [0.0]
    else:
        # 3-winding transformer / IF can:
        #   68% split-secondary (1 tall primary on left + 2 stacked secondaries on right, e.g. Pioneer T2 / power xfmr)
        #   32% triple-parallel (3 parallel coupled windings across 2 core strips)
        triple_parallel = (rng.random() < 0.32) if triple_parallel_mode is None else bool(triple_parallel_mode)
        if not triple_parallel:
            n_pri = rng.choice([5, 6, 7])
            n_s1 = rng.choice([3, 4])
            n_s2 = rng.choice([3, 4])
            pitch = rng.uniform(12.0, 15.0)
            L_s1 = max(36.0, min(56.0, n_s1 * pitch))
            L_s2 = max(36.0, min(56.0, n_s2 * pitch))
            stack_gap = rng.uniform(20.0, 28.0)
            total_sec = L_s1 + L_s2 + stack_gap
            L_pri = max(total_sec * rng.uniform(0.84, 1.02), n_pri * pitch)
            L_pri = min(136.0, L_pri)
            y_s1 = -0.5 * (L_s2 + stack_gap)
            y_s2 = +0.5 * (L_s1 + stack_gap)
            t_pri = _pick_winding_taps(2 if n_pri >= 4 else 1)
            t_s1 = _pick_winding_taps(1)
            t_s2 = _pick_winding_taps(1)
            winding_specs.append((-1, -(half_gap + amp), 0.0, L_pri, n_pri, amp, t_pri))
            winding_specs.append((+1, +(half_gap + amp), y_s1, L_s1, n_s1, amp * 0.94, t_s1))
            winding_specs.append((+1, +(half_gap + amp), y_s2, L_s2, n_s2, amp * 0.94, t_s2))
            core_y_lo = min(-0.5 * L_pri, y_s1 - 0.5 * L_s1)
            core_y_hi = max(+0.5 * L_pri, y_s2 + 0.5 * L_s2)
            x_core_centers = [0.0]
        else:
            # Triple-parallel: left (R0), middle (R180), right (R180 or R0) with clear gaps
            amp_p = rng.uniform(12.0, 16.0)
            gap_p = rng.uniform(18.0, 24.0)
            n_a, n_b, n_c = rng.choice([4, 5, 6]), rng.choice([4, 5]), rng.choice([3, 4, 5])
            pitch = rng.uniform(12.0, 15.5)
            L_a = max(48.0, min(94.0, n_a * pitch))
            L_b = max(44.0, min(90.0, n_b * pitch))
            L_c = max(42.0, min(90.0, n_c * pitch))
            # Center winding spine at x = +0.5*amp_p, loops go to -0.5*amp_p (facing left core at -0.5*amp_p - 0.5*gap_p)
            x_core_l = -(0.5 * amp_p + 0.5 * gap_p)
            x_core_r = +(0.5 * amp_p + 0.5 * gap_p)
            x_spine_l = x_core_l - 0.5 * gap_p - amp_p
            x_spine_m = +0.5 * amp_p  # faces left (-lx)
            x_spine_r = x_core_r + 0.5 * gap_p + amp_p  # faces left (-lx) toward right core
            t_a = _pick_winding_taps(2 if n_a >= 4 else 1)
            t_b = 0  # Middle winding stays 2-pin axial so its leads never cross adjacent windings!
            t_c = _pick_winding_taps(2 if n_c >= 4 else 1)
            winding_specs.append((-1, x_spine_l, 0.0, L_a, n_a, amp_p, t_a))
            winding_specs.append((+1, x_spine_m, 0.0, L_b, n_b, amp_p, t_b))
            winding_specs.append((+1, x_spine_r, 0.0, L_c, n_c, amp_p, t_c))
            core_y_lo = -0.5 * max(L_a, L_b, L_c)
            core_y_hi = +0.5 * max(L_a, L_b, L_c)
            x_core_centers = [x_core_l, x_core_r]

    if force_tap_counts is not None:
        updated_specs = []
        for idx_w, sp in enumerate(winding_specs):
            ft = int(force_tap_counts[idx_w]) if idx_w < len(force_tap_counts) else sp[6]
            updated_specs.append((sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], max(0, min(2, ft))))
        winding_specs = updated_specs

    # Decide shield box & optional parallel tuning capacitor
    if shield_box is None:
        shield_box = rng.random() < (0.48 if core_style in ("tuning_slug", "ferrite_dashed") else 0.24)
    if add_tuning_cap is None:
        add_tuning_cap = (not triple_parallel) and (rng.random() < 0.34)
    if triple_parallel:
        add_tuning_cap = False

    # Pick which outer winding gets the tuning cap (prefer a 2-pin winding with L >= 50px so zero tap-cap overlap!)
    cap_target_idx = -1
    if add_tuning_cap:
        untapped_tall = [i for i, sp in enumerate(winding_specs) if sp[6] == 0 and sp[3] >= 50.0]
        if untapped_tall:
            cap_target_idx = untapped_tall[0]
        else:
            untapped_any = [i for i, sp in enumerate(winding_specs) if sp[6] == 0]
            if untapped_any:
                cap_target_idx = untapped_any[0]
                sp_c = winding_specs[cap_target_idx]
                if sp_c[3] < 52.0:
                    winding_specs[cap_target_idx] = (sp_c[0], sp_c[1], sp_c[2], 54.0, sp_c[4], sp_c[5], 0)
            else:
                sp0 = winding_specs[0]
                winding_specs[0] = (sp0[0], sp0[1], sp0[2], max(54.0, sp0[3]), sp0[4], sp0[5], 0)
                cap_target_idx = 0

    # Render each winding as an independent `ind` PlacedSymbol with exact right-hand-rule rotation!
    symbols: List[PlacedSymbol] = []
    extra_wires: List[WireSeg] = []
    asm_lx_min = 1e9
    asm_ly_min = core_y_lo - 10.0
    asm_lx_max = -1e9
    asm_ly_max = core_y_hi + 10.0

    for w_idx, (side_sign, x_sp_asm, y_c_asm, L_w, n_l, amp_w, n_t) in enumerate(winding_specs):
        # Middle winding of triple-parallel uses axial leads so leads never cut into neighboring coils
        is_mid_triple = triple_parallel and (w_idx == 1)
        w_lead_style = "axial" if is_mid_triple else rng.choices(["side_exit", "axial"], weights=[0.78, 0.22])[0]
        if w_idx == cap_target_idx:
            w_lead_style = "side_exit"

        # Compute winding's LocalDraw centered at its spine center `(x_sp_asm, y_c_asm)` in assembly coords!
        wx_world, wy_world = ld_asm.pt(x_sp_asm, y_c_asm)
        w_rot = base_rot if side_sign < 0 else (base_rot + 180) % 360
        ld_w = LocalDraw(img, wx_world, wy_world, rot_deg=w_rot, ink=ink)

        # Transformer taps exit the outer/spine side (`-1.0`) away from the core gap so wires never cross the core!
        tap_sides_w = [-1.0] * n_t
        lhint = "xfmr_primary" if w_idx == 0 else "xfmr_secondary"
        sym = _render_single_winding_on_ld(
            ld_w,
            x_spine=0.0,
            y_center=0.0,
            L=L_w,
            n_loops=n_l,
            amp=amp_w,
            coil_style=c_style,
            lead_style=w_lead_style,
            n_taps=n_t,
            tap_sides=tap_sides_w,
            stroke=coil_t,
            rng=rng,
            stub=5.0,
            side_stub=side_stub,
            core_kind="none",
            label_hint=lhint,
        )
        symbols.append(sym)

        # Track assembly local extents for core bars & optional dashed shield box
        if side_sign < 0:
            asm_lx_min = min(asm_lx_min, x_sp_asm - (side_stub + 4.0 if w_lead_style == "side_exit" else (14.0 if n_t > 0 else 4.0)))
            asm_lx_max = max(asm_lx_max, x_sp_asm + amp_w + 4.0)
        else:
            asm_lx_min = min(asm_lx_min, x_sp_asm - amp_w - 4.0)
            asm_lx_max = max(asm_lx_max, x_sp_asm + (side_stub + 4.0 if w_lead_style == "side_exit" else (14.0 if n_t > 0 else 4.0)))
        asm_ly_min = min(asm_ly_min, y_c_asm - 0.5 * L_w - 8.0)
        asm_ly_max = max(asm_ly_max, y_c_asm + 0.5 * L_w + 8.0)

    # Draw core geometry in each core gap (OUTSIDE every individual winding's `ind` bbox!)
    arrow_ext_top = 0.0
    arrow_ext_bot = 0.0
    bar_t = max(2, stroke)
    for x_core in x_core_centers:
        if core_style == "iron_double":
            sep = rng.uniform(2.8, 4.2)
            ld_asm.line(x_core - sep, core_y_lo + 1.0, x_core - sep, core_y_hi - 1.0, thickness=bar_t)
            ld_asm.line(x_core + sep, core_y_lo + 1.0, x_core + sep, core_y_hi - 1.0, thickness=bar_t)
            if rng.random() < 0.45 and len(x_core_centers) == 1:
                # Classic phase polarity dots outside top loops
                dot_y = core_y_lo + 5.0
                ld_asm.circle(x_core - half_gap - amp - 3.5, dot_y, 2.3, thickness=-1)
                ld_asm.circle(x_core + half_gap + amp + 3.5, dot_y, 2.3, thickness=-1)
        elif core_style == "ferrite_dashed":
            n_bars = rng.choice([1, 2])
            offsets = [0.0] if n_bars == 1 else [-3.2, +3.2]
            dash_l = max(7.0, (core_y_hi - core_y_lo) / 8.5)
            gap_l = max(4.5, dash_l * 0.65)
            for off in offsets:
                _draw_dashed_local_line(ld_asm, x_core + off, core_y_lo, x_core + off, core_y_hi, bar_t, dash_len=dash_l, gap_len=gap_l)
        elif core_style == "tuning_slug":
            slug_variant = rng.choices(["pioneer_arrow", "double_arrow", "diag_slug"], weights=[0.46, 0.22, 0.32])[0]
            if slug_variant == "pioneer_arrow":
                ext = rng.uniform(12.0, 22.0)
                if rng.random() < 0.5:
                    ld_asm.line(x_core, core_y_hi + 4.0, x_core, core_y_lo - ext, thickness=bar_t)
                    ld_asm.arrow_head(x_core, core_y_lo - ext - 2.0, x_core, core_y_hi, length=10.5, width=7.0)
                    arrow_ext_top = max(arrow_ext_top, ext + 4.0)
                else:
                    ld_asm.line(x_core, core_y_lo - 4.0, x_core, core_y_hi + ext, thickness=bar_t)
                    ld_asm.arrow_head(x_core, core_y_hi + ext + 2.0, x_core, core_y_lo, length=10.5, width=7.0)
                    arrow_ext_bot = max(arrow_ext_bot, ext + 4.0)
            elif slug_variant == "double_arrow":
                ld_asm.line(x_core - 3.0, core_y_hi + 3.0, x_core - 3.0, core_y_lo - 10.0, thickness=bar_t)
                ld_asm.arrow_head(x_core - 3.0, core_y_lo - 12.0, x_core - 3.0, core_y_hi, length=8.5, width=5.5)
                ld_asm.line(x_core + 3.0, core_y_lo - 3.0, x_core + 3.0, core_y_hi + 10.0, thickness=bar_t)
                ld_asm.arrow_head(x_core + 3.0, core_y_hi + 12.0, x_core + 3.0, core_y_lo, length=8.5, width=5.5)
                arrow_ext_top = max(arrow_ext_top, 14.0)
                arrow_ext_bot = max(arrow_ext_bot, 14.0)
            else:
                # Core bar(s) + diagonal variable tuning-slug arrow crossing across the core!
                _draw_dashed_local_line(ld_asm, x_core, core_y_lo, x_core, core_y_hi, bar_t, dash_len=9.0, gap_len=5.5)
                dx_a = rng.uniform(10.0, 14.0)
                dy_a = min(22.0, (core_y_hi - core_y_lo) * 0.34)
                ld_asm.line(x_core - dx_a, +dy_a, x_core + dx_a, -dy_a, thickness=bar_t)
                ld_asm.arrow_head(x_core + dx_a + 1.5, -dy_a - 1.5, x_core - dx_a, +dy_a, length=9.0, width=6.0)
        # `"air"` draws no core bars in the gap!

    asm_ly_min = min(asm_ly_min, core_y_lo - arrow_ext_top - 4.0)
    asm_ly_max = max(asm_ly_max, core_y_hi + arrow_ext_bot + 4.0)

    # Optional parallel tuning capacitor wired cleanly across `cap_target_idx` winding (labeled as real `cap`!)
    if cap_target_idx >= 0:
        side_s, x_sp_t, y_c_t, L_t, _, _, _ = winding_specs[cap_target_idx]
        cap_off = rng.uniform(38.0, 48.0)
        cap_x_asm = x_sp_t + side_s * cap_off
        cap_cx, cap_cy = ld_asm.pt(cap_x_asm, y_c_t)
        # Render a crisp fixed parallel tuning capacitor directly (never a varcap diagonal colliding with coil/shield!)
        cap_rot = (base_rot + 90) % 360  # plates perpendicular to winding axis!
        ld_c = LocalDraw(img, cap_cx, cap_cy, rot_deg=cap_rot, ink=ink)
        plate_h = rng.uniform(20.0, 28.0)
        hh_c = 0.5 * plate_h
        gap_c = rng.uniform(6.5, 10.5)
        hg_c = 0.5 * gap_c
        bar_w = rng.uniform(3.5, 6.0)
        stub_c = 4.5
        ld_c.rect(-hg_c - bar_w, -hh_c, -hg_c, hh_c, thickness=0, fill=ink)
        ld_c.rect(hg_c, -hh_c, hg_c + bar_w, hh_c, thickness=0, fill=ink)
        ld_c.line(-hg_c - bar_w - stub_c, 0.0, -hg_c - bar_w, 0.0, thickness=stroke)
        ld_c.line(hg_c + bar_w, 0.0, hg_c + bar_w + stub_c, 0.0, thickness=stroke)
        cbx1, cby1, cbx2, cby2 = ld_c.box_from_local(
            -hg_c - bar_w - stub_c - 2.0, -hh_c - 3.5, hg_c + bar_w + stub_c + 2.0, hh_c + 3.5
        )
        cap_orient = "V" if base_rot in (0, 180) else "H"
        cap_sym = PlacedSymbol(
            "cap",
            cbx1,
            cby1,
            cbx2,
            cby2,
            [ld_c.pt(-hg_c - bar_w - stub_c, 0.0), ld_c.pt(hg_c + bar_w + stub_c, 0.0)],
            [ld_c.vec(-1.0, 0.0), ld_c.vec(1.0, 0.0)],
            orient=cap_orient,
        )
        symbols.append(cap_sym)

        # Wire the top & bottom leads of the winding straight out to the parallel tuning capacitor!
        p_w0, p_w1 = symbols[cap_target_idx].pins[0], symbols[cap_target_idx].pins[1]
        c_p0, c_p1 = cap_sym.pins[0], cap_sym.pins[1]
        if math.hypot(p_w0[0] - c_p0[0], p_w0[1] - c_p0[1]) + math.hypot(p_w1[0] - c_p1[0], p_w1[1] - c_p1[1]) > (
            math.hypot(p_w0[0] - c_p1[0], p_w0[1] - c_p1[1]) + math.hypot(p_w1[0] - c_p0[0], p_w1[1] - c_p0[1])
        ):
            c_p0, c_p1 = c_p1, c_p0
        corner0 = ld_asm.pt(cap_x_asm, y_c_t - 0.5 * L_t if side_s < 0 else y_c_t + 0.5 * L_t)
        corner1 = ld_asm.pt(cap_x_asm, y_c_t + 0.5 * L_t if side_s < 0 else y_c_t - 0.5 * L_t)
        extra_wires.append(WireSeg(p_w0[0], p_w0[1], corner0[0], corner0[1], stroke, ink))
        extra_wires.append(WireSeg(corner0[0], corner0[1], c_p0[0], c_p0[1], stroke, ink))
        extra_wires.append(WireSeg(p_w1[0], p_w1[1], corner1[0], corner1[1], stroke, ink))
        extra_wires.append(WireSeg(corner1[0], corner1[1], c_p1[0], c_p1[1], stroke, ink))

        if side_s < 0:
            asm_lx_min = min(asm_lx_min, cap_x_asm - hh_c - 6.0)
        else:
            asm_lx_max = max(asm_lx_max, cap_x_asm + hh_c + 6.0)

    # Optional dashed IF-can shield box enclosing the assembly (kept strictly outside individual winding bboxes!)
    if shield_box:
        sx1 = asm_lx_min - 8.0
        sy1 = asm_ly_min - 8.0
        sx2 = asm_lx_max + 8.0
        sy2 = asm_ly_max + 8.0
        dash_l = rng.uniform(8.5, 22.0)
        gap_l = rng.uniform(4.5, 13.0)
        st = max(1, min(5, stroke + rng.choice([0, 0, 1])))
        _draw_dashed_local_line(ld_asm, sx1, sy1, sx2, sy1, st, dash_len=dash_l, gap_len=gap_l, outline_mask=outline_mask)
        _draw_dashed_local_line(ld_asm, sx2, sy1, sx2, sy2, st, dash_len=dash_l, gap_len=gap_l, outline_mask=outline_mask)
        _draw_dashed_local_line(ld_asm, sx2, sy2, sx1, sy2, st, dash_len=dash_l, gap_len=gap_l, outline_mask=outline_mask)
        _draw_dashed_local_line(ld_asm, sx1, sy2, sx1, sy1, st, dash_len=dash_l, gap_len=gap_l, outline_mask=outline_mask)
        asm_lx_min, asm_ly_min, asm_lx_max, asm_ly_max = sx1 - 3.0, sy1 - 3.0, sx2 + 3.0, sy2 + 3.0

    asm_box = ld_asm.box_from_local(asm_lx_min, asm_ly_min, asm_lx_max, asm_ly_max)
    return symbols, extra_wires, asm_box


def render_transformer(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> List[PlacedSymbol]:
    """Backwards-compatible entry point returning independent `ind` winding symbols
    (plus any internal tuning `cap`), emitting ZERO class 4 `transformer` boxes.
    """
    syms, extra_wires, _ = render_transformer_assembly(img, cx, cy, orient, style, stroke, ink, rng)
    for w in extra_wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)
    return syms


def render_antenna(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Strictly open-ended 1-pin antenna (kp0 = feed terminal at bottom)."""
    rot = rng.choices([0, 270, 90], weights=[0.78, 0.14, 0.08])[0]
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    variant = rng.choices(["whip_y", "inv_tri", "dipole_t", "ferrite_rod"], weights=[0.42, 0.25, 0.18, 0.15])[0]
    t = max(2, stroke)

    if variant == "whip_y":
        h = rng.uniform(30, 46)
        w = rng.uniform(22, 34)
        # Stem from bottom (+h/2) up to top (-h/2)
        ld.line(0, h * 0.5, 0, -h * 0.5, thickness=t)
        # Left & right angled prongs meeting middle of stem
        ld.line(0, h * 0.05, -w * 0.5, -h * 0.5, thickness=t)
        ld.line(0, h * 0.05, w * 0.5, -h * 0.5, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    elif variant == "inv_tri":
        h = rng.uniform(32, 46)
        w = rng.uniform(22, 34)
        ld.line(0, h * 0.5, 0, -h * 0.5, thickness=t)
        ld.polyline([(-w * 0.5, -h * 0.5), (w * 0.5, -h * 0.5), (0, h * 0.08)], thickness=t, closed=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    elif variant == "dipole_t":
        h = rng.uniform(28, 42)
        w = rng.uniform(32, 48)
        ld.line(0, h * 0.5, 0, -h * 0.35, thickness=t)
        ld.line(-w * 0.5, -h * 0.35, w * 0.5, -h * 0.35, thickness=t)
        # Small angled rabbit-ear tips
        ld.line(-w * 0.5, -h * 0.35, -w * 0.5, -h * 0.5, thickness=t)
        ld.line(w * 0.5, -h * 0.35, w * 0.5, -h * 0.5, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    else:
        # Ferrite bar loop antenna with single feed tap
        h = rng.uniform(36, 52)
        w = rng.uniform(22, 30)
        # Solid ferrite rod bar
        ld.rect(-w * 0.48, -h * 0.45, -w * 0.16, h * 0.25, thickness=t, fill=ink)
        # Vertical coil bumps alongside rod, top end open/floating, bottom end exits down
        pts = [(0.0, -h * 0.35)]
        for k in range(4):
            y0 = -h * 0.35 + k * (h * 0.55 / 4.0)
            y1 = -h * 0.35 + (k + 1) * (h * 0.55 / 4.0)
            ym = 0.5 * (y0 + y1)
            for j in range(9):
                ang = -math.pi * 0.5 + math.pi * j / 8.0
                pts.append((w * 0.05 + w * 0.38 * math.cos(ang), ym + (y1 - y0) * 0.5 * math.sin(ang)))
        pts.append((0.0, h * 0.5))
        ld.polyline(pts, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.52 - 3, -h * 0.48 - 3, w * 0.48 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)

    return PlacedSymbol("antenna", bx1, by1, bx2, by2, [p0], [ld.vec(0, 1)], orient="V")


def render_diode_or_zener(
    img,
    cx,
    cy,
    orient,
    is_zener: bool,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    if rot_deg is None:
        base_rot = 0 if orient == "H" else 90
        rot = (base_rot + rng.choice([0, 180])) % 360
    else:
        rot = int(rot_deg) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    solid = True if (style in ("pioneer", "yamaha") and rng.random() < 0.88) else (rng.random() < 0.60)
    tri_l = rng.uniform(18, 28)
    tri_h = rng.uniform(20, 30)
    hl = tri_l * 0.5
    hh = tri_h * 0.5
    bar_t = rng.uniform(4.0, 5.5) if (solid or style == "yamaha") else max(2.0, stroke + 0.5)
    stub = 5.0

    # Anode at -x, Cathode at +x
    tri_pts = [(-hl, -hh), (-hl, hh), (hl, 0.0)]
    if solid:
        ld.fill_poly(tri_pts)
    else:
        ld.fill_poly(tri_pts, color=(255, 255, 255))
        ld.polyline(tri_pts, thickness=max(2, stroke), closed=True)

    # Cathode bar (slightly wider on Yamaha zeners like D103/D807/D809)
    bar_hh = hh * (1.15 if (is_zener and style == "yamaha") else 1.0)
    ld.line(hl, -bar_hh, hl, bar_hh, thickness=int(round(bar_t)))

    extra_x = 0.0
    extra_y = 0.0
    if is_zener:
        # Bent angled Z-wings at ends of cathode bar (matches Pioneer ZD15 & bold 45° Yamaha HZ6B/HZ6C/HZ12C!)
        if style == "yamaha":
            wing_l = rng.uniform(10.0, 15.0)
            wing_a = rng.uniform(8.0, 13.0)
            s = rng.choice([-1.0, 1.0])
            wt = max(3, int(round(bar_t * 0.90)))
            ld.line(hl, -bar_hh, hl + s * wing_a, -bar_hh - wing_l * 0.65, thickness=wt)
            ld.line(hl, bar_hh, hl - s * wing_a, bar_hh + wing_l * 0.65, thickness=wt)
        else:
            wing_l = rng.uniform(6.0, 9.5)
            wing_a = rng.uniform(4.5, 7.5)
            if rng.random() < 0.78:
                # S-wing (standard Pioneer Zener style: one wing forward, one back)
                s = rng.choice([-1.0, 1.0])
                ld.line(hl, -bar_hh, hl + s * wing_a, -bar_hh - wing_l * 0.55, thickness=max(2, int(round(bar_t * 0.85))))
                ld.line(hl, bar_hh, hl - s * wing_a, bar_hh + wing_l * 0.55, thickness=max(2, int(round(bar_t * 0.85))))
            else:
                # Symmetric wings bent back toward anode
                ld.line(hl, -bar_hh, hl - wing_a, -bar_hh - wing_l * 0.45, thickness=max(2, int(round(bar_t * 0.85))))
                ld.line(hl, bar_hh, hl - wing_a, bar_hh + wing_l * 0.45, thickness=max(2, int(round(bar_t * 0.85))))
        extra_x = wing_a * 0.85
        extra_y = wing_l * 0.75 + (bar_hh - hh)
    elif rng.random() < 0.12:
        # Occasional LED emission arrows (like te_BlockingOscillator.gif)
        ld.line(2, -hh - 4, 10, -hh - 12, thickness=max(1, stroke - 1))
        ld.arrow_head(11, -hh - 13, 2, -hh - 4, length=6, width=4.5)
        ld.line(8, -hh + 1, 16, -hh - 7, thickness=max(1, stroke - 1))
        ld.arrow_head(17, -hh - 8, 8, -hh + 1, length=6, width=4.5)
        extra_y = 10.0

    # Lead stubs
    ld.line(-hl - stub, 0, -hl, 0, thickness=stroke)
    ld.line(hl, 0, hl + stub, 0, thickness=stroke)

    bx1, by1, bx2, by2 = ld.box_from_local(
        -hl - stub - 2,
        -hh - 4 - extra_y,
        hl + stub + 2 + extra_x,
        hh + 4 + extra_y,
    )
    p_anode = ld.pt(-hl - stub, 0.0)
    p_cathode = ld.pt(hl + stub, 0.0)
    d_a, d_c = ld.vec(-1, 0), ld.vec(1, 0)
    body_poly = [
        ld.pt(-hl - 1.0, -hh - 1.5),
        ld.pt(hl + 2.0, -hh - 1.5),
        ld.pt(hl + 2.0, hh + 1.5),
        ld.pt(-hl - 1.0, hh + 1.5),
    ]
    return PlacedSymbol(
        "zener" if is_zener else "diode",
        bx1,
        by1,
        bx2,
        by2,
        [p_anode, p_cathode],
        [d_a, d_c],
        orient=orient,
        body_poly=body_poly,
    )


def render_bjt(
    img,
    cx,
    cy,
    is_pnp: bool,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
    flip_y: Optional[bool] = None,
    circled: Optional[bool] = None,
) -> PlacedSymbol:
    """Render NPN or PNP BJT with exact B, C, E keypoints in all 4 rotations + mirrors!"""
    rot = rng.choice([0, 90, 180, 270]) if rot_deg is None else (int(rot_deg) % 360)
    flip_y_flag = (rng.random() < 0.5) if flip_y is None else bool(flip_y)
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y_flag, ink=ink)

    circled_flag = (
        (rng.random() < (0.96 if style == "yamaha" else (0.88 if style == "pioneer" else 0.72)))
        if circled is None
        else bool(circled)
    )
    r = rng.uniform(35.0, 46.0) if style == "yamaha" else (rng.uniform(28.0, 43.0) if style == "pioneer" else rng.uniform(22.0, 36.0))
    t_ring = rng.choice([4, 5, 6]) if style == "yamaha" else max(2, stroke + (1 if style == "pioneer" else 0))

    if circled_flag:
        ld.circle(0, 0, r, thickness=t_ring, fill=(255, 255, 255))

    # Local canonical orientation: B enters from left (-x), C exits top-right (+y=-r), E exits bottom-right (+y=+r)
    bar_x = -r * (0.34 if style == "yamaha" else 0.28)
    bar_h = r * (0.96 if style == "yamaha" else 0.92)
    bar_t = max(5, int(round(r * 0.14))) if style == "yamaha" else max(4, int(round(r * 0.17)))
    # Thick solid base bar
    ld.rect(bar_x - bar_t * 0.5, -bar_h * 0.5, bar_x + bar_t * 0.5, bar_h * 0.5, thickness=0, fill=ink)

    # Base stem from left rim to base bar
    bx_pin = -r - 3.0
    ld.line(bx_pin, 0.0, bar_x, 0.0, thickness=max(2, stroke))

    if style == "yamaha" and rng.random() < 0.88:
        # Authentic Yamaha JIS circled BJT: straight diagonal C/E legs all the way to the thick circle rim!
        leg_x = r * rng.uniform(0.54, 0.68)
        leg_y_exit = math.sqrt(max(16.0, r * r - leg_x * leg_x))
        c_start = (bar_x + bar_t * 0.3, -bar_h * 0.16)
        c_mid = (leg_x, -leg_y_exit)
        c_pin = (leg_x, -r - 3.0)
        ld.line(c_start[0], c_start[1], c_mid[0], c_mid[1], thickness=max(2, stroke))
        ld.line(c_mid[0], c_mid[1], c_pin[0], c_pin[1], thickness=max(2, stroke))

        e_start = (bar_x + bar_t * 0.3, bar_h * 0.16)
        e_mid = (leg_x, leg_y_exit)
        e_pin = (leg_x, r + 3.0)
        ld.line(e_start[0], e_start[1], e_mid[0], e_mid[1], thickness=max(2, stroke))
        ld.line(e_mid[0], e_mid[1], e_pin[0], e_pin[1], thickness=max(2, stroke))

        # Crisp filled Yamaha/JIS arrow sitting cleanly along the straight emitter leg
        arrow_len = max(7.5, r * rng.uniform(0.22, 0.34))
        arrow_w = max(6.5, r * rng.uniform(0.18, 0.27))
        if not is_pnp:
            t_pos = rng.uniform(0.62, 0.82)
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_start[0], e_start[1], length=arrow_len, width=arrow_w)
        else:
            t_pos = rng.uniform(0.14, 0.42)
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_mid[0], e_mid[1], length=arrow_len, width=arrow_w)
    else:
        # Collector leg (top, exits straight up at x = +r*0.38 or diagonally out rim then turns vertical)
        leg_x = r * 0.38
        leg_y_exit = math.sqrt(max(16.0, r * r - leg_x * leg_x))
        c_start = (bar_x + bar_t * 0.3, -bar_h * 0.22)
        c_mid = (leg_x, -leg_y_exit * 0.88)
        c_pin = (leg_x, -r - 3.0)
        ld.line(c_start[0], c_start[1], c_mid[0], c_mid[1], thickness=max(2, stroke))
        ld.line(c_mid[0], c_mid[1], c_pin[0], c_pin[1], thickness=max(2, stroke))

        # Emitter leg (bottom, with unmistakable filled arrow!)
        e_start = (bar_x + bar_t * 0.3, bar_h * 0.22)
        e_mid = (leg_x, leg_y_exit * 0.88)
        e_pin = (leg_x, r + 3.0)
        ld.line(e_start[0], e_start[1], e_mid[0], e_mid[1], thickness=max(2, stroke))
        ld.line(e_mid[0], e_mid[1], e_pin[0], e_pin[1], thickness=max(2, stroke))

        # Crisp arrow on Emitter leg
        arrow_len = max(9.5, r * 0.34)
        arrow_w = max(7.5, r * 0.26)
        if not is_pnp:
            # NPN: arrow points OUTWARD (from base bar toward e_mid)
            t_pos = 0.82
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_start[0], e_start[1], length=arrow_len, width=arrow_w)
        else:
            # PNP: arrow points INWARD (from e_mid toward base bar)
            t_pos = 0.26
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_mid[0], e_mid[1], length=arrow_len, width=arrow_w)

    pad = 4.0 if circled_flag else 5.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pB = ld.pt(bx_pin, 0.0)
    pC = ld.pt(c_pin[0], c_pin[1])
    pE = ld.pt(e_pin[0], e_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pnp" if is_pnp else "npn",
        bx1,
        by1,
        bx2,
        by2,
        [pB, pC, pE],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def render_jfet(img, cx, cy, is_pjf: bool, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render N-JFET or P-JFET matching Pioneer 2SK55 / 2SK30AW (tile_02, tile_08)!
    Keypoints: G, D, S.
    """
    rot = rng.choice([0, 90, 180, 270])
    flip_y = rng.random() < 0.5
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)

    circled = rng.random() < (0.88 if style == "pioneer" else 0.72)
    r = rng.uniform(28.0, 42.0) if style == "pioneer" else rng.uniform(22.0, 35.0)
    t_ring = max(2, stroke + (1 if style == "pioneer" else 0))

    if circled:
        ld.circle(0, 0, r, thickness=t_ring, fill=(255, 255, 255))

    # Channel bar vertical inside circle
    bar_x = -r * 0.12
    bar_h = r * 0.92
    bar_t = max(4, int(round(r * 0.16)))
    ld.rect(bar_x - bar_t * 0.5, -bar_h * 0.5, bar_x + bar_t * 0.5, bar_h * 0.5, thickness=0, fill=ink)

    # Right-angle Drain (top) and Source (bottom) legs (rectangular U-bracket!)
    leg_x = r * 0.42
    d_y = -bar_h * 0.38
    s_y = +bar_h * 0.38
    d_pin = (leg_x, -r - 3.0)
    s_pin = (leg_x, r + 3.0)
    ld.polyline([(bar_x, d_y), (leg_x, d_y), d_pin], thickness=max(2, stroke))
    ld.polyline([(bar_x, s_y), (leg_x, s_y), s_pin], thickness=max(2, stroke))

    # Gate stem perpendicular from left rim to channel bar (centered or slightly offset toward S)
    g_y = rng.choice([0.0, 0.0, s_y * 0.65])
    g_pin = (-r - 3.0, g_y)
    ld.line(g_pin[0], g_y, bar_x - bar_t * 0.4, g_y, thickness=max(2, stroke))

    arrow_len = max(9.5, r * 0.34)
    arrow_w = max(7.5, r * 0.26)
    if not is_pjf:
        # NJF: gate arrow points INWARD toward channel bar
        ld.arrow_head(bar_x - bar_t * 0.5, g_y, g_pin[0], g_y, length=arrow_len, width=arrow_w)
    else:
        # PJF: gate arrow points OUTWARD away from channel bar
        ld.arrow_head(g_pin[0] + r * 0.28, g_y, bar_x, g_y, length=arrow_len, width=arrow_w)

    # Pioneer often puts a tiny 'S' beside source outside circle
    if style == "pioneer" and rng.random() < 0.45:
        sx, sy = ld.pt(leg_x + 12, r * 0.72)
        draw_text_pil_or_cv(img, "S", int(sx), int(sy), size=14, bold=False, ink=ink, rng=rng, center=True)

    pad = 4.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pG = ld.pt(g_pin[0], g_pin[1])
    pD = ld.pt(d_pin[0], d_pin[1])
    pS = ld.pt(s_pin[0], s_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pjf" if is_pjf else "njf",
        bx1,
        by1,
        bx2,
        by2,
        [pG, pD, pS],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def render_mosfet(img, cx, cy, is_pmos: bool, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render N-MOSFET or P-MOSFET with insulated gate bar + 3-segment channel + body arrow.
    Keypoints: G, D, S.
    """
    rot = rng.choice([0, 90, 180, 270])
    flip_y = rng.random() < 0.5
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)

    circled = rng.random() < 0.70
    r = rng.uniform(26.0, 40.0)
    t = max(2, stroke)
    if circled:
        ld.circle(0, 0, r, thickness=t, fill=(255, 255, 255))

    gate_x = -r * 0.42
    chan_x = -r * 0.18
    bar_h = r * 0.92
    # Insulated gate plate + lead
    ld.line(gate_x, -bar_h * 0.46, gate_x, bar_h * 0.46, thickness=max(3, t + 1))
    g_y = bar_h * 0.36
    g_pin = (-r - 3.0, g_y)
    ld.line(g_pin[0], g_y, gate_x, g_y, thickness=t)

    # 3-segment broken channel bar (enhancement MOSFET)
    seg_h = bar_h * 0.24
    for cy_seg in (-bar_h * 0.36, 0.0, bar_h * 0.36):
        ld.line(chan_x, cy_seg - seg_h * 0.5, chan_x, cy_seg + seg_h * 0.5, thickness=max(3, t + 1))

    # Drain, Source, and wide unmistakable substrate arrow span
    leg_x = r * 0.48
    d_y = -bar_h * 0.36
    s_y = bar_h * 0.36
    d_pin = (leg_x, -r - 3.0)
    s_pin = (leg_x, r + 3.0)
    ld.polyline([(chan_x, d_y), (leg_x, d_y), d_pin], thickness=t)
    ld.polyline([(chan_x, s_y), (leg_x, s_y), s_pin], thickness=t)
    ld.polyline([(chan_x, 0.0), (leg_x, 0.0), (leg_x, s_y)], thickness=t)

    arrow_len = max(9.0, r * 0.31)
    arrow_w = max(7.0, r * 0.24)
    if not is_pmos:
        # NMOS: unmistakable arrow pointing INWARD toward channel bar
        ld.arrow_head(chan_x + 2.0, 0.0, leg_x, 0.0, length=arrow_len, width=arrow_w)
    else:
        # PMOS: unmistakable arrow pointing OUTWARD away from channel bar toward leg_x
        ld.arrow_head(leg_x - 1.5, 0.0, chan_x, 0.0, length=arrow_len, width=arrow_w)

    pad = 4.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pG = ld.pt(g_pin[0], g_pin[1])
    pD = ld.pt(d_pin[0], d_pin[1])
    pS = ld.pt(s_pin[0], s_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pmos" if is_pmos else "nmos",
        bx1,
        by1,
        bx2,
        by2,
        [pG, pD, pS],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def render_opamp(img, cx, cy, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render large Pioneer TA7136P-style, Yamaha driver, Toshiba circled-badge RC4558/STK,
    OR medium NE5532-style op-amp.
    Keypoints: in_pos, in_neg, out. Emits class-24 `ic_pin` annotations for every perimeter pin.
    """
    rot = rng.choices([0, 180, 90, 270], weights=[0.58, 0.32, 0.05, 0.05])[0]
    flip_y = rng.random() < 0.5  # swaps + on top vs - on top

    is_yamaha_driver = (style == "yamaha" and rng.random() < 0.58)
    is_circled_badge = (not is_yamaha_driver) and (rng.random() < 0.28)
    is_pioneer_large = (not is_yamaha_driver) and (not is_circled_badge) and (
        (style == "pioneer" and rng.random() < 0.65)
        or (style == "mixed_dense" and rng.random() < 0.45)
        or (style == "yamaha")
    )
    if is_yamaha_driver:
        L = rng.uniform(195, 275)
        H = rng.uniform(155, 215)
        t = max(3, stroke)
    elif is_circled_badge:
        L = rng.uniform(135, 195)
        H = rng.uniform(110, 155)
        t = max(3, stroke)
    elif is_pioneer_large:
        L = rng.uniform(125, 185)
        H = rng.uniform(100, 150)
        t = max(3, stroke + 1)
    else:
        L = rng.uniform(62, 112)
        H = rng.uniform(54, 98)
        t = max(2, stroke)

    hl = L * 0.5
    hh = H * 0.5
    # Never let a synthetic op-amp extend outside or clip the tile border!
    img_h, img_w = img.shape[:2]
    half_x = (hh if rot in (90, 270) else hl) + (24.0 if is_circled_badge else 8.0)
    half_y = (hl if rot in (90, 270) else hh) + (24.0 if is_circled_badge else 8.0)
    cx = max(half_x + 36.0, min(float(img_w) - half_x - 36.0, float(cx)))
    cy = max(half_y + 36.0, min(float(img_h) - half_y - 36.0, float(cy)))
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)
    tri_pts = [(-hl, -hh), (-hl, hh), (hl, 0.0)]
    tri_fill = (242, 232, 248) if (is_circled_badge and rng.random() < 0.65) else (255, 255, 255)
    ld.fill_poly(tri_pts, color=tri_fill)
    ld.polyline(tri_pts, thickness=t, closed=True)

    # Input pins at flat base (-hl), output pin at apex (+hl) — span both classic (0.48) & wide Pioneer TA7136P (0.68)!
    in_off = hh * rng.uniform(0.46, 0.68)
    ic_pin_anns: List[Annotation] = []
    extra_pins: List[Tuple[float, float, Tuple[float, float]]] = []

    if is_circled_badge:
        # Toshiba-style circled pin badges `①..⑧` sitting right along triangle walls & apex!
        badge_r = rng.uniform(11.0, 15.5)
        stub = badge_r + 6.0
        pin_font_sz = max(11, int(round(badge_r * 1.15)))

        def _draw_tri_badge(lx_b: float, ly_b: float, out_dx: float, out_dy: float, pnum_str: str) -> Tuple[float, float]:
            ex_l = lx_b + out_dx * (badge_r + 6.0)
            ey_l = ly_b + out_dy * (badge_r + 6.0)
            ld.line(lx_b + out_dx * badge_r, ly_b + out_dy * badge_r, ex_l, ey_l, thickness=stroke)
            ld.circle(lx_b, ly_b, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
            gx_b, gy_b = ld.pt(lx_b, ly_b)
            gx_e, gy_e = ld.pt(ex_l, ey_l)
            draw_text_pil_or_cv(img, pnum_str, int(round(gx_b)), int(round(gy_b)), size=pin_font_sz, bold=False, ink=ink, rng=rng, center=True)
            ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
            return (gx_e, gy_e)

        p_pos = _draw_tri_badge(-hl, -in_off, -1.0, 0.0, "3")
        p_neg = _draw_tri_badge(-hl, +in_off, -1.0, 0.0, "2")
        p_out = _draw_tri_badge(hl, 0.0, 1.0, 0.0, "1")

        # '+' and '-' inside base
        pm_arm = max(4.0, H * 0.055)
        ld.plus_sign(-hl + badge_r + L * 0.11, -in_off, arm=pm_arm, thickness=max(2, stroke - 1))
        ld.minus_sign(-hl + badge_r + L * 0.11, +in_off, arm=pm_arm, thickness=max(2, stroke - 1))

        tx, ty = ld.pt(-hl * 0.15, 0.0)
        draw_text_pil_or_cv(img, rng.choice(["Q401", "Q301", "IC401", "RC4558"]), int(tx), int(ty), size=max(14, int(H * 0.15)), bold=False, ink=ink, rng=rng, center=True)

        # Supply / bias circled badges on top & bottom sloped walls
        for sx_frac, top_sign, pnum in [(-0.14, -1.0, "8"), (-0.14, +1.0, "4")]:
            if rng.random() < 0.85:
                sx = sx_frac * L
                frac = (sx + hl) / L
                edge_y = top_sign * hh * (1.0 - frac)
                ep_pt = _draw_tri_badge(sx, edge_y, 0.0, top_sign, pnum)
                extra_pins.append((*ep_pt, ld.vec(0.0, top_sign)))

        bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - badge_r - 4, hl + stub + 2, hh + badge_r + 4)
        dirs = [ld.vec(-1, 0), ld.vec(-1, 0), ld.vec(1, 0)]
        body_poly = [ld.pt(x, y) for x, y in tri_pts]
        return PlacedSymbol(
            "opamp",
            bx1,
            by1,
            bx2,
            by2,
            [p_pos, p_neg, p_out],
            dirs,
            extra_pins=extra_pins,
            ic_pin_anns=ic_pin_anns,
            orient="H",
            body_poly=body_poly,
        )

    stub = 6.0
    ld.line(-hl - stub, -in_off, -hl, -in_off, thickness=stroke)
    ld.line(-hl - stub, +in_off, -hl, +in_off, thickness=stroke)
    ld.line(hl, 0.0, hl + stub, 0.0, thickness=stroke)

    # '+' and '-' symbols inside (Pioneer TA7136P sometimes omits +/- and uses pin numbers 1..7!)
    draw_plus_minus = (not is_pioneer_large) or (rng.random() < 0.55)
    if draw_plus_minus:
        pm_arm = max(4.0, H * 0.055)
        ld.plus_sign(-hl + L * 0.14, -in_off, arm=pm_arm, thickness=max(2, stroke - 1))
        ld.minus_sign(-hl + L * 0.14, +in_off, arm=pm_arm, thickness=max(2, stroke - 1))

    # Optional RefDes inside triangle (like 'Q10' in tile_09 or 'IC701 IG02950' in Yamaha!)
    if is_yamaha_driver:
        tx, ty = ld.pt(-hl * 0.25, -hh * 0.14)
        tx2, ty2 = ld.pt(-hl * 0.22, +hh * 0.16)
        draw_text_pil_or_cv(img, rng.choice(["IC701", "IC702", "IC703", "IC704"]), int(tx), int(ty), size=max(16, int(H * 0.14)), bold=False, ink=ink, rng=rng, center=True)
        draw_text_pil_or_cv(img, rng.choice(["IG02950", "IG02980"]), int(tx2), int(ty2), size=max(16, int(H * 0.13)), bold=False, ink=ink, rng=rng, center=True)
    elif is_pioneer_large and rng.random() < 0.78:
        tx, ty = ld.pt(-hl * 0.22, 0.0)
        draw_text_pil_or_cv(img, rng.choice(["Q10", "Q9", "IC1", "IC2", "U1"]), int(tx), int(ty), size=int(H * 0.22), bold=False, ink=ink, rng=rng, center=True)

    plain_pin_hw = max(10.0, min(16.0, H * 0.11))
    # Emit class-24 `ic_pin` annotations for primary base/apex pins
    ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(-hl, -in_off), ld.pt(-hl - stub, -in_off), plain_pin_hw, plain_pin_hw))
    ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(-hl, +in_off), ld.pt(-hl - stub, +in_off), plain_pin_hw, plain_pin_hw))
    ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(hl, 0.0), ld.pt(hl + stub, 0.0), plain_pin_hw, plain_pin_hw))

    # Optional pin numbers & power/comp pins along sloped edges (like tile_09, esp_p06-f1, & Yamaha IG02950/80)
    if is_yamaha_driver:
        for sx_frac, top_sign, pnum in [(-0.36, -1.0, "15"), (-0.12, -1.0, "7"), (0.14, -1.0, "8"),
                                        (-0.32, +1.0, "9"), (-0.06, +1.0, "12"), (0.18, +1.0, "11")]:
            if rng.random() < 0.78:
                sx = sx_frac * L
                frac = (sx + hl) / L
                edge_y = top_sign * hh * (1.0 - frac)
                out_y = top_sign * (hh + 5.0)
                ld.line(sx, edge_y, sx, out_y, thickness=stroke)
                extra_pins.append((*ld.pt(sx, out_y), ld.vec(0.0, top_sign)))
                ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(sx, edge_y), ld.pt(sx, edge_y + top_sign * (stub + 2.0)), plain_pin_hw, plain_pin_hw))
                nx, ny = ld.pt(sx + 10, edge_y + top_sign * 10)
                draw_text_pil_or_cv(img, pnum, int(nx), int(ny), size=14, bold=False, ink=ink, rng=rng, center=True)
    elif rng.random() < 0.72:
        # Pin numbers near base & apex
        for lx, ly, num in [(-hl - 10, -in_off - 10, "1" if is_pioneer_large else "3"),
                            (-hl - 10, +in_off + 10, "2"),
                            (hl + 8, -12, "6" if is_pioneer_large else "1")]:
            px, py = ld.pt(lx, ly)
            draw_text_pil_or_cv(img, num, int(px), int(py), size=max(11, int(H * 0.14)), bold=False, ink=ink, rng=rng, center=True)

        # Supply / compensation stubs exiting top & bottom sloped edges
        for sx_frac, top_sign, pnum in [(-0.18, -1.0, "7" if is_pioneer_large else "8"),
                                         (-0.18, +1.0, "4")]:
            if rng.random() < 0.75:
                sx = sx_frac * L
                # y on triangle sloped edge at x = sx:
                frac = (sx + hl) / L  # 0 at base, 1 at apex
                edge_y = top_sign * hh * (1.0 - frac)
                out_y = top_sign * (hh + 4.0)
                ld.line(sx, edge_y, sx, out_y, thickness=stroke)
                extra_pins.append((*ld.pt(sx, out_y), ld.vec(0.0, top_sign)))
                ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(sx, edge_y), ld.pt(sx, edge_y + top_sign * (stub + 2.0)), plain_pin_hw, plain_pin_hw))
                nx, ny = ld.pt(sx + 10, edge_y + top_sign * 10)
                draw_text_pil_or_cv(img, pnum, int(nx), int(ny), size=max(11, int(H * 0.13)), bold=False, ink=ink, rng=rng, center=True)

    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - 4, hl + stub + 2, hh + 4)
    p_pos = ld.pt(-hl - stub, -in_off)
    p_neg = ld.pt(-hl - stub, +in_off)
    p_out = ld.pt(hl + stub, 0.0)
    dirs = [ld.vec(-1, 0), ld.vec(-1, 0), ld.vec(1, 0)]
    body_poly = [ld.pt(x, y) for x, y in tri_pts]
    return PlacedSymbol(
        "opamp",
        bx1,
        by1,
        bx2,
        by2,
        [p_pos, p_neg, p_out],
        dirs,
        extra_pins=extra_pins,
        ic_pin_anns=ic_pin_anns,
        orient="H",
        body_poly=body_poly,
    )


def render_ic(img, cx, cy, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render multi-pin vintage DIP/SIP IC boxes across authentic aspect ratios:
    - Wide horizontal Pioneer/Japanese DIP-14/16/18/20 (aspect 3.0:1..5.2:1, interior
      ascending/descending pin numbers 1..16 / 16..1 + exterior DC bias voltages!)
    - Toshiba-style circled-badge shaded DIP ICs (`①..⑱` around walls, e.g. HA11211 / uPC1161)
    - Compact/medium horizontal DIP-8/14 (classic/ESP style)
    - Wide single-row SIP-8/10/12 audio power ICs (LA4440 / STK style)
    - Tall vertical DIP-8/14/16 ICs (LM324 / NE555 style)
    4 representative corner pin keypoints (p0, p1, p2, p3) + class-24 `ic_pin` annotations for ALL pins.
    """
    if style == "yamaha":
        variant = rng.choices(
            ["wide_dip_h", "med_dip_h", "sip_h", "vert_dip", "circled_dip_h"],
            weights=[0.36, 0.14, 0.28, 0.07, 0.15],
        )[0]
    else:
        variant = rng.choices(
            ["wide_dip_h", "med_dip_h", "sip_h", "vert_dip", "circled_dip_h"],
            weights=[0.38, 0.16, 0.10, 0.12, 0.24],
        )[0]
    horiz = variant != "vert_dip"
    is_circled_ic = variant == "circled_dip_h"

    if variant == "wide_dip_h":
        n_side = rng.choice([7, 8, 8, 9, 10])
        pitch = rng.uniform(44.0, 74.0)
        W = min(640.0, max(310.0, pitch * (n_side + 0.45)))
        H = rng.uniform(76.0, 148.0) if style == "yamaha" else rng.uniform(96.0, 152.0)
    elif variant == "circled_dip_h":
        n_side = rng.choice([6, 7, 8, 9])
        pitch = rng.uniform(46.0, 68.0)
        W = min(620.0, max(290.0, pitch * (n_side + 0.6)))
        H = rng.uniform(118.0, 170.0)
    elif variant == "med_dip_h":
        n_side = rng.randint(4, 7)
        W = rng.uniform(155.0, 290.0)
        H = rng.uniform(82.0, 134.0)
    elif variant == "sip_h":
        if style == "yamaha" and rng.random() < 0.78:
            # Flat thin Yamaha SIP-7 IC (exact match for IC101/IC102 uPC577H ~300x48 px!)
            n_side = rng.choice([6, 7, 7, 8])
            W = rng.uniform(240.0, 355.0)
            H = rng.uniform(42.0, 74.0)
        else:
            n_side = rng.choice([8, 9, 10, 12])
            W = rng.uniform(280.0, 520.0)
            H = rng.uniform(92.0, 142.0)
    else:
        n_side = rng.choice([4, 7, 8])
        W = rng.uniform(86.0, 148.0)
        H = rng.uniform(150.0, 320.0)

    # Never let a synthetic IC extend outside or clip the tile border!
    img_h, img_w = img.shape[:2]
    W = min(W, max(96.0, float(img_w) - 96.0))
    H = min(H, max(64.0, float(img_h) - 96.0))
    hw, hh = W * 0.5, H * 0.5
    cx = max(hw + 44.0, min(float(img_w) - hw - 44.0, float(cx)))
    cy = max(hh + 44.0, min(float(img_h) - hh - 44.0, float(cy)))
    t = max(3, stroke + (1 if style == "pioneer" else 0))
    if is_circled_ic:
        fill = (242, 232, 248) if rng.random() < 0.70 else (238, 238, 238)
    elif style == "classic_gif" and rng.random() < 0.30:
        fill = (224, 224, 210)
    else:
        fill = (255, 255, 255)
    ld = LocalDraw(img, cx, cy, rot_deg=0, ink=ink)
    ld.rect(-hw, -hh, hw, hh, thickness=t, fill=fill)

    # RefDes + Part number inside box (just like Q4 HA1137 / Q9 HA1138 / Q5 HA1156W-P / Q103 HA11211 / IC1 LA1235)
    part_choices = [
        "Q4 HA1137", "Q9 HA1138", "Q5 HA1156W-P", "Q103 HA11211", "Q201 uPC1161",
        "IC1 LA1235", "IC2 LA3350", "IC3 NE645B", "IC4 TC9122P", "IC2 LA4440",
        "PA3001", "TA7317P", "uPC577H", "MC1310P", "CA3089", "LM324", "NE555",
        "AN7112", "uPD1703C", "IC301 LA1240", "IC201 IG02920", "IC101 uPC577H",
    ]
    part = rng.choice(part_choices)
    font_sz = max(16, min(32, int(min(W * 0.14, H * 0.26))))
    draw_text_pil_or_cv(img, part, int(cx), int(cy), size=font_sz, bold=True, ink=ink, rng=rng, center=True)

    # Place pins along edges + interior/exterior/circled pin numbers + optional DC bias voltage callouts!
    stub = 6.0
    all_pins: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    ic_pin_anns: List[Annotation] = []
    pnum_size = max(12, min(22, int(min(W, H) * 0.18)))
    inverted_dip = rng.random() < 0.48  # e.g. HA1138 (16..9 top, 1..8 bottom) & HA1156W-P (14..8 top, 1..7 bottom)
    draw_voltages = (variant in ("wide_dip_h", "med_dip_h", "circled_dip_h")) and (rng.random() < 0.65)
    volt_pool = ["1.9V", "2.3V", "2.6V", "3.2V", "4.2V", "4.7V", "5.4V", "5.6V", "8.2V", "10.6V", "11.2V", "12.8V"]
    v_size = max(11, int(pnum_size * 0.92))
    plain_pin_hw = max(10.0, min(16.0, pnum_size * 0.80))

    if is_circled_ic:
        badge_r = max(10.0, min(16.0, (W / max(1, n_side + 1)) * 0.30))
        badge_font = max(10, int(round(badge_r * 1.15)))
        xs = np.linspace(-hw * 0.82, hw * 0.82, n_side)
        top_nums = list(range(2 * n_side, n_side, -1)) if inverted_dip else list(range(1, n_side + 1))
        bot_nums = list(range(1, n_side + 1)) if inverted_dip else list(range(2 * n_side, n_side, -1))
        for px, pnum in zip(xs, top_nums):
            ex_y = -hh - badge_r - stub
            ld.line(px, -hh - badge_r, px, ex_y, thickness=stroke)
            ld.circle(px, -hh, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
            gx_b, gy_b = ld.pt(px, -hh)
            gx_e, gy_e = ld.pt(px, ex_y)
            draw_text_pil_or_cv(img, str(pnum), int(round(gx_b)), int(round(gy_b)), size=badge_font, bold=False, ink=ink, rng=rng, center=True)
            all_pins.append(((gx_e, gy_e), (0.0, -1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
        for px, pnum in zip(xs, bot_nums):
            ex_y = hh + badge_r + stub
            if rng.random() > 0.06:
                ld.line(px, hh + badge_r, px, ex_y, thickness=stroke)
            ld.circle(px, hh, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
            gx_b, gy_b = ld.pt(px, hh)
            gx_e, gy_e = ld.pt(px, ex_y)
            draw_text_pil_or_cv(img, str(pnum), int(round(gx_b)), int(round(gy_b)), size=badge_font, bold=False, ink=ink, rng=rng, center=True)
            all_pins.append(((gx_e, gy_e), (0.0, 1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
        key_indices = [0, n_side - 1, 2 * n_side - 1, n_side]
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - 3, -hh - badge_r - stub - 2, hw + 3, hh + badge_r + stub + 2)
    elif variant == "sip_h":
        xs = np.linspace(-hw * 0.84, hw * 0.84, n_side)
        bottom_side = rng.random() < 0.78
        sy = hh if bottom_side else -hh
        dy_out = 1.0 if bottom_side else -1.0
        for i, px in enumerate(xs):
            ld.line(px, sy, px, sy + dy_out * stub, thickness=stroke)
            pin_pt = ld.pt(px, sy)
            exit_pt = ld.pt(px, sy + dy_out * stub)
            all_pins.append((exit_pt, (0.0, dy_out)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(
                img, str(i + 1), int(cx + px), int(cy + sy - dy_out * pnum_size * 0.85),
                size=pnum_size, bold=False, ink=ink, rng=rng, center=True,
            )
        # 4 spread anchor pins across the SIP width
        k0, k1, k2, k3 = 0, max(1, n_side // 3), max(2, (2 * n_side) // 3), n_side - 1
        key_indices = [k0, k1, k2, k3]
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - 3, -hh - stub - 2, hw + 3, hh + stub + 2)
    elif horiz:
        xs = np.linspace(-hw * 0.84, hw * 0.84, n_side)
        top_nums = list(range(2 * n_side, n_side, -1)) if inverted_dip else list(range(1, n_side + 1))
        bot_nums = list(range(1, n_side + 1)) if inverted_dip else list(range(2 * n_side, n_side, -1))
        for px, pnum in zip(xs, top_nums):
            ld.line(px, -hh, px, -hh - stub, thickness=stroke)
            pin_pt = ld.pt(px, -hh)
            exit_pt = ld.pt(px, -hh - stub)
            all_pins.append((exit_pt, (0.0, -1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(
                img, str(pnum), int(cx + px), int(cy - hh + pnum_size * 0.90),
                size=pnum_size, bold=False, ink=ink, rng=rng, center=True,
            )
            if draw_voltages and rng.random() < 0.72:
                draw_text_pil_or_cv(
                    img, rng.choice(volt_pool), int(cx + px + 18), int(cy - hh - v_size * 0.95),
                    size=v_size, bold=True, ink=ink, rng=rng, center=True,
                )
        for px, pnum in zip(xs, bot_nums):
            # Occasionally leave 1 NC pin unwired (like pin 15 on HA1137) while still printing its number
            if rng.random() > 0.06:
                ld.line(px, hh, px, hh + stub, thickness=stroke)
            pin_pt = ld.pt(px, hh)
            exit_pt = ld.pt(px, hh + stub)
            all_pins.append((exit_pt, (0.0, 1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(
                img, str(pnum), int(cx + px), int(cy + hh - pnum_size * 0.90),
                size=pnum_size, bold=False, ink=ink, rng=rng, center=True,
            )
            if draw_voltages and rng.random() < 0.65:
                draw_text_pil_or_cv(
                    img, rng.choice(volt_pool), int(cx + px + 18), int(cy + hh + v_size * 0.95),
                    size=v_size, bold=True, ink=ink, rng=rng, center=True,
                )
        # Canonical 4 corner pins: top-left, top-right, bottom-right, bottom-left
        key_indices = [0, n_side - 1, 2 * n_side - 1, n_side]
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - 3, -hh - stub - 2, hw + 3, hh + stub + 2)
    else:
        ys = np.linspace(-hh * 0.80, hh * 0.80, n_side)
        outside_nums = rng.random() < 0.45
        for i, py in enumerate(ys):
            ld.line(-hw, py, -hw - stub, py, thickness=stroke)
            pin_pt = ld.pt(-hw, py)
            exit_pt = ld.pt(-hw - stub, py)
            all_pins.append((exit_pt, (-1.0, 0.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            nx = int(cx - hw - pnum_size * 0.95) if outside_nums else int(cx - hw + pnum_size * 0.88)
            draw_text_pil_or_cv(img, str(i + 1), nx, int(cy + py), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
        for i, py in enumerate(reversed(ys)):
            ld.line(hw, py, hw + stub, py, thickness=stroke)
            pin_pt = ld.pt(hw, py)
            exit_pt = ld.pt(hw + stub, py)
            all_pins.append((exit_pt, (1.0, 0.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            nx = int(cx + hw + pnum_size * 0.95) if outside_nums else int(cx + hw - pnum_size * 0.88)
            draw_text_pil_or_cv(img, str(n_side + i + 1), nx, int(cy + py), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
        key_indices = [0, n_side - 1, n_side, 2 * n_side - 1]
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - stub - 2, -hh - 3, hw + stub + 2, hh + 3)

    k_pins = [all_pins[i][0] for i in key_indices]
    k_dirs = [all_pins[i][1] for i in key_indices]
    extra_pins = [(*all_pins[i][0], all_pins[i][1]) for i in range(len(all_pins)) if i not in key_indices]
    body_poly = [ld.pt(-hw, -hh), ld.pt(hw, -hh), ld.pt(hw, hh), ld.pt(-hw, hh)]

    return PlacedSymbol(
        "ic",
        bx1,
        by1,
        bx2,
        by2,
        k_pins,
        k_dirs,
        extra_pins=extra_pins,
        ic_pin_anns=ic_pin_anns,
        orient="H" if horiz else "V",
        body_poly=body_poly,
    )


def _draw_local_halftone_band(
    img: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    rng: random.Random,
    *,
    red_tint: bool = False,
) -> None:
    """Draw an authentic vintage halftone stipple dot band (like `T103` & `Z101 10.7MM`)."""
    ih, iw = img.shape[:2]
    rx0, ry0 = max(0, int(round(min(x1, x2)))), max(0, int(round(min(y1, y2))))
    rx1, ry1 = min(iw - 1, int(round(max(x1, x2)))), min(ih - 1, int(round(max(y1, y2))))
    if rx1 - rx0 < 8 or ry1 - ry0 < 6:
        return
    step = rng.randint(5, 8)
    dot_r = rng.choice([1, 1, 2])
    dot_col = (75, 55, 205) if red_tint else (45, 45, 45)
    row_i = 0
    for yy in range(ry0 + 2, ry1 - 1, step):
        x_off = (step // 2) if (row_i % 2 == 1) else 0
        for xx in range(rx0 + 2 + x_off, rx1 - 1, step):
            cv2.circle(img, (xx, yy), dot_r, dot_col, -1, cv2.LINE_AA)
        row_i += 1


def render_crystal(
    img: np.ndarray,
    cx: float,
    cy: float,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    terminals: Optional[int] = None,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    """
    Render authentic vintage schematic piezo crystal oscillators & ceramic filters
    across all 4 rotations (`R0/R90/R180/R270`):
      - 2-pin quartz crystal (`T103` style): 2 parallel electrode bars flanking a
        hollow piezo rectangle + 2 axial leads -> emits 2 visible keypoints `(p0, p1)`.
      - 3-pin ceramic crystal filter / resonator (`Z101 10.7MM` style): 2 split
        electrode bars on one side + wide hollow piezo rectangle + 1 center T electrode
        bar on the opposite side -> emits 3 visible keypoints `(p0, p1, gnd)`.
    """
    n_terms = terminals if terminals in (2, 3) else rng.choice([2, 3])
    rot = int(rot_deg) % 360 if rot_deg is not None else rng.choice([0, 90, 180, 270])
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    t_bar = max(2, stroke + (1 if rng.random() < 0.45 else 0))
    t_rect = max(2, stroke)

    if n_terms == 2:
        # Canonical R0 is vertical (p0 top, p1 bottom); R90/R270 is horizontal (`T103` style!)
        slab_w = rng.uniform(22.0, 34.0)
        slab_h = rng.uniform(12.0, 20.0)
        gap = rng.uniform(4.5, 7.5)
        bar_len = slab_w + rng.uniform(4.0, 10.0)
        stub = rng.uniform(6.0, 11.0)
        y_bar = slab_h * 0.5 + gap
        y_pin = y_bar + stub

        # Optional authentic vintage halftone stipple band passing across crystal body (like `T103`!)
        if rng.random() < 0.42:
            hb_x1, hb_y1, hb_x2, hb_y2 = ld.box_from_local(-bar_len * 0.45, -y_pin - 6, bar_len * 0.45, y_pin + 6)
            _draw_local_halftone_band(img, hb_x1, hb_y1, hb_x2, hb_y2, rng, red_tint=(rng.random() < 0.35))

        # Hollow piezo rectangle (filled white or showing halftone behind)
        if rng.random() < 0.55:
            ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=(255, 255, 255))
        else:
            ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=None)

        # Parallel electrode plates + axial lead stubs
        ld.line(-bar_len * 0.5, -y_bar, bar_len * 0.5, -y_bar, thickness=t_bar)
        ld.line(-bar_len * 0.5, +y_bar, bar_len * 0.5, +y_bar, thickness=t_bar)
        ld.line(0.0, -y_pin, 0.0, -y_bar, thickness=stroke)
        ld.line(0.0, +y_bar, 0.0, +y_pin, thickness=stroke)

        bx1, by1, bx2, by2 = ld.box_from_local(-bar_len * 0.5 - 3.0, -y_pin - 2.0, bar_len * 0.5 + 3.0, y_pin + 2.0)
        p0 = ld.pt(0.0, -y_pin)
        p1 = ld.pt(0.0, +y_pin)
        dirs = [ld.vec(0.0, -1.0), ld.vec(0.0, 1.0)]
        orient = "V" if rot in (0, 180) else "H"
        return PlacedSymbol("crystal", bx1, by1, bx2, by2, [p0, p1], dirs, label_hint="crystal_2pin", orient=orient)

    # 3-pin ceramic crystal filter / resonator (`Z101 10.7MM` style!)
    # Canonical R0: 2 split bars on TOP (p0 left, p1 right), wide hollow rect in middle, 1 center T bar on BOTTOM (gnd)
    slab_w = rng.uniform(44.0, 68.0)
    slab_h = rng.uniform(14.0, 22.0)
    gap = rng.uniform(4.5, 8.0)
    stub_top = rng.uniform(7.0, 13.0)
    stub_bot = rng.uniform(10.0, 16.0)
    y_bar_top = -(slab_h * 0.5 + gap)
    y_bar_bot = +(slab_h * 0.5 + gap)
    y_pin_top = y_bar_top - stub_top
    y_pin_bot = y_bar_bot + stub_bot
    x_p0 = -slab_w * 0.33
    x_p1 = +slab_w * 0.33

    # Optional red/black halftone signal-path stipple band along the split top leads (just like `Z101 10.7MM`!)
    if rng.random() < 0.48:
        hb1 = ld.box_from_local(-slab_w * 0.78, y_pin_top - 4.0, -slab_w * 0.24, y_bar_top - 1.0)
        hb2 = ld.box_from_local(+slab_w * 0.24, y_pin_top - 4.0, +slab_w * 0.78, y_bar_top - 1.0)
        is_red = rng.random() < 0.55
        _draw_local_halftone_band(img, *hb1, rng, red_tint=is_red)
        _draw_local_halftone_band(img, *hb2, rng, red_tint=is_red)

    # Hollow piezo slab
    ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=(255, 255, 255))

    # Split top electrode bars + top leads
    ld.line(-slab_w * 0.52, y_bar_top, -slab_w * 0.14, y_bar_top, thickness=t_bar)
    ld.line(+slab_w * 0.14, y_bar_top, +slab_w * 0.52, y_bar_top, thickness=t_bar)
    ld.line(x_p0, y_pin_top, x_p0, y_bar_top, thickness=stroke)
    ld.line(x_p1, y_pin_top, x_p1, y_bar_top, thickness=stroke)

    # Bottom center electrode bar + ground stem ('T')
    ld.line(-slab_w * 0.28, y_bar_bot, +slab_w * 0.28, y_bar_bot, thickness=t_bar)
    ld.line(0.0, y_bar_bot, 0.0, y_pin_bot, thickness=stroke)

    bx1, by1, bx2, by2 = ld.box_from_local(-slab_w * 0.55 - 3.0, y_pin_top - 2.0, slab_w * 0.55 + 3.0, y_pin_bot + 2.0)
    p0 = ld.pt(x_p0, y_pin_top)
    p1 = ld.pt(x_p1, y_pin_top)
    p_gnd = ld.pt(0.0, y_pin_bot)
    dirs = [ld.vec(0.0, -1.0), ld.vec(0.0, -1.0), ld.vec(0.0, 1.0)]
    orient = "H" if rot in (0, 180) else "V"
    return PlacedSymbol("crystal", bx1, by1, bx2, by2, [p0, p1, p_gnd], dirs, label_hint="crystal_3pin", orient=orient)


def render_voltage(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Voltage source: circle with +/- or AC '~', OR multi-plate DC battery (kp0=pos, kp1=neg)."""
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    variant = rng.choices(["circle_dc", "battery", "circle_ac"], weights=[0.42, 0.43, 0.15])[0]
    t = max(2, stroke)
    stub = 5.0

    body_poly = None
    body_circle = None
    if variant in ("circle_dc", "circle_ac"):
        r = rng.uniform(19.0, 29.0)
        ld.circle(0, 0, r, thickness=t, fill=(255, 255, 255))
        ld.line(-r - stub, 0, -r, 0, thickness=t)
        ld.line(r, 0, r + stub, 0, thickness=t)
        if variant == "circle_dc":
            ld.plus_sign(-r * 0.45, 0, arm=max(4.0, r * 0.22), thickness=max(2, t - 1))
            ld.minus_sign(+r * 0.45, 0, arm=max(4.0, r * 0.22), thickness=max(2, t - 1))
        else:
            # Crisp sine wave '~' inside circle
            spts = []
            for k in range(17):
                u = -1.0 + 2.0 * k / 16.0
                spts.append((u * r * 0.55, math.sin(u * math.pi) * r * 0.32))
            ld.polyline(spts, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-r - stub - 2, -r - 3, r + stub + 2, r + 3)
        p_pos = ld.pt(-r - stub, 0)
        p_neg = ld.pt(r + stub, 0)
        body_circle = (float(cx), float(cy), float(max(4.0, r - 1.0)))
    else:
        # Multi-plate DC battery (1 or 2 cell pairs: long thin '+' plate, short thick '-' plate)
        n_cells = rng.choice([1, 2])
        long_h = rng.uniform(28, 38)
        short_h = long_h * rng.uniform(0.45, 0.56)
        pitch = rng.uniform(7.5, 11.0)
        total_w = pitch * (2 * n_cells - 1)
        x_start = -total_w * 0.5
        for c_idx in range(n_cells):
            xp = x_start + c_idx * 2 * pitch
            xn = xp + pitch
            # Long thin positive plate
            ld.line(xp, -long_h * 0.5, xp, long_h * 0.5, thickness=max(2, t))
            # Short thick negative plate
            ld.line(xn, -short_h * 0.5, xn, short_h * 0.5, thickness=max(4, t + 2))
        ld.line(x_start - stub, 0, x_start, 0, thickness=t)
        ld.line(x_start + total_w, 0, x_start + total_w + stub, 0, thickness=t)
        ld.plus_sign(x_start - 7, -long_h * 0.36, arm=4.5, thickness=max(2, t - 1))
        bx1, by1, bx2, by2 = ld.box_from_local(x_start - stub - 5, -long_h * 0.5 - 4, x_start + total_w + stub + 3, long_h * 0.5 + 4)
        p_pos = ld.pt(x_start - stub, 0)
        p_neg = ld.pt(x_start + total_w + stub, 0)
        body_poly = [
            ld.pt(x_start - 1.5, -long_h * 0.5),
            ld.pt(x_start + total_w + 1.5, -long_h * 0.5),
            ld.pt(x_start + total_w + 1.5, long_h * 0.5),
            ld.pt(x_start - 1.5, long_h * 0.5),
        ]

    return PlacedSymbol(
        "voltage",
        bx1,
        by1,
        bx2,
        by2,
        [p_pos, p_neg],
        [ld.vec(-1, 0), ld.vec(1, 0)],
        orient=orient,
        body_poly=body_poly,
        body_circle=body_circle,
    )


def render_gnd(
    img,
    cx,
    cy,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    """Render ground symbol: Pioneer chassis-rake (////), classic 3-bar earth, or triangle ground.
    kp0 = gnd terminal at top of stem.
    """
    rot = rng.choices([0, 90, 270], weights=[0.90, 0.05, 0.05])[0] if rot_deg is None else (int(rot_deg) % 360)
    gnd_ink = (205, 85, 30) if (style == "yamaha" and rng.random() < 0.25) else ink
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=gnd_ink)

    if style == "yamaha":
        variant = rng.choices(["yamaha_comb", "pioneer_rake", "earth_3bar"], weights=[0.80, 0.14, 0.06])[0]
    elif style == "pioneer":
        variant = rng.choices(["pioneer_rake", "earth_3bar", "triangle"], weights=[0.78, 0.16, 0.06])[0]
    elif style == "classic_gif":
        variant = rng.choices(["earth_3bar", "triangle", "pioneer_rake"], weights=[0.62, 0.23, 0.15])[0]
    else:
        variant = rng.choices(["pioneer_rake", "earth_3bar", "triangle"], weights=[0.50, 0.35, 0.15])[0]

    t = max(2, stroke)
    stem_top = -rng.uniform(12.0, 20.0) if variant == "yamaha_comb" else -14.0
    bar_y = 0.0
    ld.line(0, stem_top, 0, bar_y, thickness=t)

    if variant == "yamaha_comb":
        # Compact Yamaha 4-5 tooth chassis ground comb (thick bar + tight short slanted //// teeth)
        w = rng.uniform(18, 28)
        hw = w * 0.5
        ld.line(-hw, bar_y, hw, bar_y, thickness=max(3, t + 1))
        n_teeth = rng.choice([4, 4, 5])
        tooth_h = rng.uniform(6.5, 10.5)
        slant = rng.uniform(3.5, 5.5)
        for tx in np.linspace(-hw + 1.0, hw - 1.0, n_teeth):
            ld.line(tx, bar_y, tx - slant, bar_y + tooth_h, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - slant - 2, stem_top - 2, hw + 3, bar_y + tooth_h + 3)
    elif variant == "pioneer_rake":
        # Authentic Pioneer chassis-rake: thick horizontal bar + 3-4 slanted /// teeth!
        w = rng.uniform(22, 34)
        hw = w * 0.5
        ld.line(-hw, bar_y, hw, bar_y, thickness=max(3, t + 1))
        n_teeth = rng.choice([3, 4])
        tooth_h = rng.uniform(8.5, 13.0)
        slant = rng.uniform(4.5, 7.5)
        for tx in np.linspace(-hw + 2.0, hw - 2.0, n_teeth):
            ld.line(tx, bar_y, tx - slant, bar_y + tooth_h, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - slant - 2, stem_top - 2, hw + 3, bar_y + tooth_h + 3)
    elif variant == "earth_3bar":
        w = rng.uniform(22, 34)
        sp = rng.uniform(4.5, 6.5)
        ld.line(-w * 0.5, bar_y, w * 0.5, bar_y, thickness=max(2, t))
        ld.line(-w * 0.32, bar_y + sp, w * 0.32, bar_y + sp, thickness=max(2, t))
        ld.line(-w * 0.14, bar_y + 2 * sp, w * 0.14, bar_y + 2 * sp, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 3, stem_top - 2, w * 0.5 + 3, bar_y + 2 * sp + 4)
    else:
        w = rng.uniform(18, 28)
        th = rng.uniform(13, 19)
        pts = [(-w * 0.5, bar_y), (w * 0.5, bar_y), (0, bar_y + th)]
        if rng.random() < 0.3:
            ld.fill_poly(pts)
        else:
            ld.polyline(pts, thickness=t, closed=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 3, stem_top - 2, w * 0.5 + 3, bar_y + th + 3)

    p0 = ld.pt(0.0, stem_top)
    return PlacedSymbol("gnd", bx1, by1, bx2, by2, [p0], [ld.vec(0, -1)], orient="V")


# ---------------------------------------------------------------------------
# Background & Hard-Negative Distractors
# ---------------------------------------------------------------------------

def draw_halftone_stipple_bands(
    img: np.ndarray,
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
    allow_border_lines: bool = False,
):
    """Draw authentic Pioneer-style regular 2x2 stipple dot shading bands behind circuit ink!"""
    H, W = img.shape[:2]
    n_bands = rng.choices([1, 2, 3], weights=[0.40, 0.45, 0.15])[0]
    dot_step = rng.choice([6, 7, 8])
    dot_val = rng.randint(10, 55)
    staggered = rng.random() < 0.78
    dot_2x2 = rng.random() < 0.75
    for _ in range(n_bands):
        vertical = rng.random() < 0.72
        band_w = rng.randint(52, 118)
        if vertical:
            x0 = rng.randint(12, max(13, W - band_w - 12))
            x1 = min(W, x0 + band_w)
            y0, y1 = 0, H
            if allow_border_lines and rng.random() < 0.25:
                cv2.line(img, (x0, 0), (x0, H), (25, 25, 25), 2)
                cv2.line(img, (x1 - 1, 0), (x1 - 1, H), (25, 25, 25), 2)
                if outline_mask is not None:
                    cv2.line(outline_mask, (x0, 0), (x0, H), 255, 2, cv2.LINE_8)
                    cv2.line(outline_mask, (x1 - 1, 0), (x1 - 1, H), 255, 2, cv2.LINE_8)
        else:
            y0 = rng.randint(12, max(13, H - band_w - 12))
            y1 = min(H, y0 + band_w)
            x0, x1 = 0, W

        yy = np.arange(y0 + 2, y1 - 3, dot_step)
        xx = np.arange(x0 + 2, x1 - 3, dot_step)
        if len(yy) == 0 or len(xx) == 0:
            continue

        def _stamp(ys_arr, xs_arr):
            if len(ys_arr) == 0 or len(xs_arr) == 0:
                return
            img[np.ix_(ys_arr, xs_arr)] = (dot_val, dot_val, dot_val)
            if dot_2x2:
                img[np.ix_(np.minimum(H - 1, ys_arr + 1), xs_arr)] = (dot_val, dot_val, dot_val)
                img[np.ix_(ys_arr, np.minimum(W - 1, xs_arr + 1))] = (dot_val + 20, dot_val + 20, dot_val + 20)

        if staggered:
            ys_even = yy[::2]
            ys_odd = yy[1::2]
            xs_odd = xx + dot_step // 2
            xs_odd = xs_odd[xs_odd < x1 - 2]
            _stamp(ys_even, xx)
            _stamp(ys_odd, xs_odd)
        else:
            _stamp(yy, xx)


_HYPHENATED_VINTAGE_LABELS: Tuple[str, ...] = (
    "CCT-IF-",
    "R43-A",
    "AF-AMP-1",
    "RF-MIX-",
    "IF-10.7M",
    "VR1-A",
    "VR2-B",
    "S2-B",
    "Q13-E",
    "L-CH-OUT",
    "R-CH-IN",
    "C104-B",
    "T103-1",
    "PWR-AMP-",
    "FM-DET-",
    "EQ-AMP-A",
)

_TERMINAL_POST_LABELS: Tuple[str, ...] = (
    "PIN_30", "PIN_1", "PIN_8", "E1", "IN1", "E2", "IN2", "OUT1",
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "14", "15", "16",
    "20", "22", "25", "28", "30", "31", "34", "36", "IN", "OUT", "+B", "GND",
)


def _line_collides_parallel_wires(
    coord: float,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    wires: Sequence[WireSeg],
    half_thick: float,
    margin: float = 10.0,
) -> bool:
    """Return True if a vertical (`is_vertical=True`) or horizontal line at `coord` spanning
    `[span_lo, span_hi]` overlaps any parallel electrical wire within `half_thick + w.t/2 + margin`.
    """
    target_ch = 1 if is_vertical else 0
    for w in wires:
        if w.wire_channel != target_ch:
            continue
        if is_vertical:
            w_coord = 0.5 * (w.x1 + w.x2)
            w_lo, w_hi = min(w.y1, w.y2), max(w.y1, w.y2)
        else:
            w_coord = 0.5 * (w.y1 + w.y2)
            w_lo, w_hi = min(w.x1, w.x2), max(w.x1, w.x2)
        if w_hi < span_lo - 6.0 or w_lo > span_hi + 6.0:
            continue
        if abs(w_coord - coord) <= (half_thick + 0.5 * float(w.thickness) + margin):
            return True
    return False


def _line_collides_boxes(
    coord: float,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    boxes: Sequence[Tuple[float, float, float, float]],
    half_thick: float,
    margin: float = 4.0,
) -> bool:
    pad = half_thick + margin
    for bx1, by1, bx2, by2 in boxes:
        if is_vertical:
            if (by2 >= span_lo and by1 <= span_hi) and (bx1 - pad <= coord <= bx2 + pad):
                return True
        else:
            if (bx2 >= span_lo and bx1 <= span_hi) and (by1 - pad <= coord <= by2 + pad):
                return True
    return False


def _find_clear_coord(
    preferred: int,
    lo: int,
    hi: int,
    is_vertical: bool,
    span_lo: float,
    span_hi: float,
    wires: Sequence[WireSeg],
    boxes: Sequence[Tuple[float, float, float, float]],
    thickness: float,
    *,
    margin: float = 10.0,
    check_boxes: bool = True,
) -> Optional[int]:
    """Find an integer coordinate in `[lo, hi]` closest to `preferred` that is strictly clear
    of parallel wires (and optionally `boxes`).
    """
    if lo > hi:
        return None
    half_t = 0.5 * float(max(1, int(round(thickness))))
    pref = max(lo, min(hi, int(preferred)))
    max_delta = max(pref - lo, hi - pref)
    for d in range(0, max_delta + 1, 2):
        cands = [pref] if d == 0 else [pref - d, pref + d]
        for c in cands:
            if c < lo or c > hi:
                continue
            if _line_collides_parallel_wires(float(c), is_vertical, span_lo, span_hi, wires, half_t, margin=margin):
                continue
            if check_boxes and _line_collides_boxes(float(c), is_vertical, span_lo, span_hi, boxes, half_t, margin=3.0):
                continue
            return int(c)
    return None


def draw_dashdot_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int,
    ink: Tuple[int, int, int],
    *,
    dash_len: float = 26.0,
    gap: float = 9.0,
    dot_len: float = 3.5,
    double_dot: bool = False,
    phase: float = 0.0,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw authentic Pioneer `- . - . -` or bold `━━ · ━━` PCB/board divider line onto `img`
    and pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    t_int = max(1, int(round(thickness)))
    dot_l = max(2.0, float(dot_len))
    period = dash_len + gap + (2.0 * (dot_l + gap) if double_dot else (dot_l + gap))
    ph = float(phase) % max(1e-3, period)
    pos = ph - period if ph > 0.0 else 0.0

    def _seg(a: float, b: float) -> None:
        sa = max(0.0, a)
        sb = min(dist, b)
        if sb <= sa:
            return
        p0 = (int(round(x1 + ux * sa)), int(round(y1 + uy * sa)))
        p1 = (int(round(x1 + ux * sb)), int(round(y1 + uy * sb)))
        cv2.line(img, p0, p1, ink, t_int, cv2.LINE_AA)
        if outline_mask is not None:
            cv2.line(outline_mask, p0, p1, 255, t_int, cv2.LINE_8)

    while pos < dist:
        e1 = pos + dash_len
        _seg(pos, e1)
        cur = e1 + gap
        if cur < dist:
            e2 = cur + dot_l
            _seg(cur, e2)
            cur = e2 + gap
        if double_dot and cur < dist:
            e3 = cur + dot_l
            _seg(cur, e3)
            cur = e3 + gap
        pos = cur


def draw_dashed_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: float,
    ink: Tuple[int, int, int],
    dash_len: float = 16.0,
    gap_len: float = 10.0,
    *,
    phase: float = 0.0,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw periodic `- - - - -` dashed subcircuit/shield/ganging line onto `img` and
    pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    t_int = max(1, int(round(thickness)))
    period = max(2.0, float(dash_len) + float(gap_len))
    ph = float(phase) % period
    pos = ph - period if ph > 0.0 else 0.0
    while pos < dist:
        sa = max(0.0, pos)
        sb = min(dist, pos + dash_len)
        if sb > sa:
            p0 = (int(round(x1 + ux * sa)), int(round(y1 + uy * sa)))
            p1 = (int(round(x1 + ux * sb)), int(round(y1 + uy * sb)))
            cv2.line(img, p0, p1, ink, t_int, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, p0, p1, 255, t_int, cv2.LINE_8)
        pos += period


def draw_dotted_line(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    ink: Tuple[int, int, int],
    step: float = 10.0,
    *,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw periodic `· · · · ·` dotted subcircuit/shield border line onto `img` and
    pixel-for-pixel onto `outline_mask` (when provided).
    """
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 2:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    pos = 0.0
    r = max(1, int(radius))
    while pos <= dist:
        px = int(round(x1 + ux * pos))
        py = int(round(y1 + uy * pos))
        cv2.circle(img, (px, py), r, ink, -1, cv2.LINE_AA)
        if outline_mask is not None:
            cv2.circle(outline_mask, (px, py), r, 255, -1, cv2.LINE_8)
        pos += step


def draw_enclosure_box(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    kind: str,
    thickness: float,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    sides: Optional[Sequence[str]] = None,
    dash_len: Optional[float] = None,
    gap_len: Optional[float] = None,
    step: Optional[float] = None,
    outline_mask: Optional[np.ndarray] = None,
):
    """Draw a closed or open dotted, dashed, or dash-dot module/shield enclosure rectangle
    onto `img` and pixel-for-pixel onto `outline_mask` (when provided).
    """
    active_sides = tuple(sides) if sides is not None else ("top", "bottom", "left", "right")
    segs = {
        "top": (x0, y0, x1, y0),
        "bottom": (x0, y1, x1, y1),
        "left": (x0, y0, x0, y1),
        "right": (x1, y0, x1, y1),
    }
    t_int = max(1, int(round(thickness)))
    if kind == "dotted":
        st = float(step) if step is not None else rng.uniform(7.5, 14.5)
        r = max(1, min(3, t_int // 2 + 1))
        for sname in active_sides:
            if sname in segs:
                draw_dotted_line(img, *segs[sname], r, ink, step=st, outline_mask=outline_mask)
    elif kind == "dashed":
        dl = float(dash_len) if dash_len is not None else rng.uniform(8.0, 45.0)
        gl = float(gap_len) if gap_len is not None else rng.uniform(4.0, 22.0)
        for sname in active_sides:
            if sname in segs:
                draw_dashed_line(img, *segs[sname], t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
    else:
        dl = float(dash_len) if dash_len is not None else rng.uniform(16.0, 38.0)
        gl = float(gap_len) if gap_len is not None else rng.uniform(6.0, 15.0)
        dot_l = max(2.5, t_int * rng.uniform(0.7, 1.1))
        dbl = rng.random() < 0.20
        for sname in active_sides:
            if sname in segs:
                draw_dashdot_line(
                    img, *segs[sname], t_int, ink,
                    dash_len=dl, gap=gl, dot_len=dot_l, double_dot=dbl, outline_mask=outline_mask,
                )


def draw_heavy_divider_bar(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    thickness: int,
    ink: Tuple[int, int, int],
    *,
    double_rule: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> None:
    """Draw a heavy `8..12 px` solid PCB/sheet divider bar (Yamaha CR-620 style), optionally
    paired with a thinner parallel double-rule accent, pixel-exact on `img` & `outline_mask`.
    """
    t = max(6, int(round(thickness)))
    cv2.line(img, (x1, y1), (x2, y2), ink, t, cv2.LINE_AA)
    if outline_mask is not None:
        cv2.line(outline_mask, (x1, y1), (x2, y2), 255, t, cv2.LINE_8)
    if double_rule:
        off = t // 2 + 5
        t2 = max(2, t // 4)
        if abs(y2 - y1) <= abs(x2 - x1):
            # Horizontal bar -> parallel thin rule offset vertically
            ry = y1 + off if y1 + off < img.shape[0] - 4 else y1 - off
            cv2.line(img, (x1, ry), (x2, ry), ink, t2, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, (x1, ry), (x2, ry), 255, t2, cv2.LINE_8)
        else:
            rx = x1 + off if x1 + off < img.shape[1] - 4 else x1 - off
            cv2.line(img, (rx, y1), (rx, y2), ink, t2, cv2.LINE_AA)
            if outline_mask is not None:
                cv2.line(outline_mask, (rx, y1), (rx, y2), 255, t2, cv2.LINE_8)


def draw_callout_box(
    img: np.ndarray,
    cx: int,
    cy: int,
    text: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    border_ink: Optional[Tuple[int, int, int]] = None,
    thickness: int = 2,
    font_size: int = 14,
    bold: bool = True,
    hollow: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """Draw a decorative title or DC voltage callout box (`[3V]`, `[0.7V]`, `[FM IF]`) whose
    solid rectangular border frame is rasterized onto `outline_mask`, while interior text glyphs
    stay `0` in `outline_mask`.
    """
    H, W = img.shape[:2]
    bcol = ink if border_ink is None else border_ink
    t_int = max(2, min(4, int(round(thickness))))
    bw = max(36, int(round(len(text) * (font_size * 0.68) + 14)))
    bh = max(20, int(round(font_size + 10)))
    x0 = max(4, min(W - bw - 4, int(cx - bw // 2)))
    y0 = max(4, min(H - bh - 4, int(cy - bh // 2)))
    x1 = x0 + bw
    y1 = y0 + bh
    if not hollow:
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), bcol, t_int, cv2.LINE_AA)
    if outline_mask is not None:
        cv2.rectangle(outline_mask, (x0, y0), (x1, y1), 255, t_int, cv2.LINE_8)
    draw_text_pil_or_cv(
        img, text, (x0 + x1) // 2, (y0 + y1) // 2,
        size=font_size, bold=bold, ink=bcol, rng=rng, center=True,
    )
    return (x0, y0, x1, y1)


def draw_mechanical_ganging_line(
    img: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    thickness: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    double: bool = False,
    jog: bool = False,
    outline_mask: Optional[np.ndarray] = None,
) -> List[Tuple[int, int, int, int]]:
    """Draw a dashed mechanical ganging link between two variable resistors/capacitors/switches
    onto `img` and pixel-for-pixel onto `outline_mask`. Returns drawn segment list `(x1,y1,x2,y2)`.
    """
    x1, y1 = int(round(p1[0])), int(round(p1[1]))
    x2, y2 = int(round(p2[0])), int(round(p2[1]))
    dl = rng.uniform(8.0, 18.0)
    gl = rng.uniform(5.0, 12.0)
    t_int = max(1, min(3, int(round(thickness))))
    segs: List[Tuple[int, int, int, int]] = []
    if jog and abs(x2 - x1) >= 16 and abs(y2 - y1) >= 16:
        if rng.random() < 0.5:
            segs.extend([(x1, y1, x2, y1), (x2, y1, x2, y2)])
        else:
            segs.extend([(x1, y1, x1, y2), (x1, y2, x2, y2)])
    else:
        segs.append((x1, y1, x2, y2))

    drawn: List[Tuple[int, int, int, int]] = []
    for sx1, sy1, sx2, sy2 in segs:
        draw_dashed_line(img, sx1, sy1, sx2, sy2, t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
        drawn.append((sx1, sy1, sx2, sy2))
        if double:
            dx, dy = sx2 - sx1, sy2 - sy1
            d = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / d * 4.0, dx / d * 4.0
            ox1, oy1 = int(round(sx1 + nx)), int(round(sy1 + ny))
            ox2, oy2 = int(round(sx2 + nx)), int(round(sy2 + ny))
            draw_dashed_line(img, ox1, oy1, ox2, oy2, t_int, ink, dash_len=dl, gap_len=gl, outline_mask=outline_mask)
            drawn.append((ox1, oy1, ox2, oy2))
    return drawn


def draw_dashdot_board_divider(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    orient: Optional[str] = None,
    preferred_coord: Optional[int] = None,
    coord_range: Optional[Tuple[int, int]] = None,
    thickness: Optional[int] = None,
    base_stroke: int = 2,
    with_terminal_posts: Optional[bool] = None,
    ensure_perp_crossings: int = 2,
    outline_mask: Optional[np.ndarray] = None,
    exclusion_discs: Optional[List[Tuple[float, float, float]]] = None,
    hollow_post_discs: Optional[List[Tuple[float, float, float]]] = None,
    strict_guard_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> Optional[Dict[str, object]]:
    """Draw a Pioneer/Yamaha-style H or V dash-dot board divider (`— · — · —` or bold `━━ · ━━`,
    stroke width 2–9 px), strictly clear of parallel electrical wires, with optional:
      - Perpendicular solid signal wires crossing directly over the divider (phase-aligned so
        at least one solid wire crosses a drawn dash: `wire_perp=255` & `non_wire_outline=255`,
        parallel wire channel = `0`!)
      - Collinear hollow `terminal_post` circles sitting directly on the dash-dot divider with
        solid perpendicular wires entering up to their rims!
    """
    H, W = img.shape[:2]
    ori = orient if orient in ("H", "V") else rng.choice(["V", "H"])
    is_vert = (ori == "V")
    t_div = int(thickness) if thickness is not None else rng.choices(
        [2, 3, 4, 5, 6, 7, 8, 9],
        weights=[0.18, 0.22, 0.18, 0.14, 0.10, 0.08, 0.06, 0.04],
    )[0]
    disc_r = max(4, int(round(2.5 * float(base_stroke))))
    min_wire_gap = max(10.0, float(disc_r) + 4.0)

    if is_vert:
        lo_c, hi_c = coord_range if coord_range is not None else (24, W - 24)
        pref = preferred_coord if preferred_coord is not None else rng.choice(
            [rng.randint(26, min(68, max(27, W // 6))), W - rng.randint(26, min(68, max(27, W // 6))), rng.randint(W // 4, 3 * W // 4)]
        )
        span_lo, span_hi = 0.0, float(H - 1)
    else:
        lo_c, hi_c = coord_range if coord_range is not None else (24, H - 24)
        pref = preferred_coord if preferred_coord is not None else rng.choice(
            [rng.randint(26, min(62, max(27, H // 6))), H - rng.randint(26, min(62, max(27, H // 6))), rng.randint(H // 4, 3 * H // 4)]
        )
        span_lo, span_hi = 0.0, float(W - 1)

    guard_list = list(strict_guard_boxes) if strict_guard_boxes else []
    full_block = list(occupied_boxes) + guard_list
    coord = _find_clear_coord(
        pref, lo_c, hi_c, is_vert, span_lo, span_hi, wires, full_block, float(t_div),
        margin=min_wire_gap, check_boxes=True,
    )
    if coord is None:
        # Fallback: relax general component box check if crowded, while STILL strictly avoiding
        # parallel wires AND `strict_guard_boxes` (GND rows & near-border BJT corridors)!
        coord = _find_clear_coord(
            pref, lo_c, hi_c, is_vert, span_lo, span_hi, wires, guard_list, float(t_div),
            margin=min_wire_gap, check_boxes=bool(guard_list),
        )
    if coord is None:
        return None

    # Find existing perpendicular wires crossing `coord`
    perp_ch = 0 if is_vert else 1
    crossing_coords: List[float] = []
    for w in wires:
        if w.wire_channel != perp_ch:
            continue
        if is_vert:
            if min(w.x1, w.x2) <= coord - 12.0 and max(w.x1, w.x2) >= coord + 12.0:
                cy_w = 0.5 * (w.y1 + w.y2)
                if 16.0 <= cy_w <= H - 16.0:
                    crossing_coords.append(cy_w)
        else:
            if min(w.y1, w.y2) <= coord - 12.0 and max(w.y1, w.y2) >= coord + 12.0:
                cx_w = 0.5 * (w.x1 + w.x2)
                if 16.0 <= cx_w <= W - 16.0:
                    crossing_coords.append(cx_w)

    # Optionally add explicit perpendicular solid signal wires crossing straight over the divider
    need_more = max(0, int(ensure_perp_crossings) - len(crossing_coords))
    if need_more > 0:
        span_max = H if is_vert else W
        cand_spots = list(range(36, max(40, span_max - 36), 24))
        rng.shuffle(cand_spots)
        added_cross = 0
        for cp in cand_spots:
            if added_cross >= need_more:
                break
            if any(abs(cp - c0) < 26.0 for c0 in crossing_coords):
                continue
            if _line_collides_parallel_wires(float(cp), not is_vert, max(0.0, coord - 85.0), min(float(W if is_vert else H), coord + 85.0), wires, 0.5 * base_stroke, margin=12.0):
                continue
            # Compute clear perpendicular segment spanning both sides of `coord`
            half_l = rng.uniform(46.0, 96.0)
            s_lo = max(4.0, float(coord) - half_l)
            s_hi = min(float((W if is_vert else H) - 4), float(coord) + half_l)
            # Clip against occupied_boxes so wire never slices a component interior
            for bx1, by1, bx2, by2 in occupied_boxes:
                if is_vert:
                    if by1 - 4.0 <= cp <= by2 + 4.0:
                        if bx2 < coord:
                            s_lo = max(s_lo, bx2 + 6.0)
                        elif bx1 > coord:
                            s_hi = min(s_hi, bx1 - 6.0)
                        else:
                            s_lo, s_hi = coord, coord
                else:
                    if bx1 - 4.0 <= cp <= bx2 + 4.0:
                        if by2 < coord:
                            s_lo = max(s_lo, by2 + 6.0)
                        elif by1 > coord:
                            s_hi = min(s_hi, by1 - 6.0)
                        else:
                            s_lo, s_hi = coord, coord
            if (coord - s_lo) >= 16.0 and (s_hi - coord) >= 16.0:
                wt = max(1, base_stroke)
                if is_vert:
                    seg = WireSeg(s_lo, float(cp), s_hi, float(cp), wt, ink)
                    cv2.line(img, (int(round(s_lo)), int(cp)), (int(round(s_hi)), int(cp)), ink, wt, cv2.LINE_AA)
                else:
                    seg = WireSeg(float(cp), s_lo, float(cp), s_hi, wt, ink)
                    cv2.line(img, (int(cp), int(round(s_lo))), (int(cp), int(round(s_hi))), ink, wt, cv2.LINE_AA)
                wires.append(seg)
                crossing_coords.append(float(cp))
                added_cross += 1

    # Dash-dot parameters + phase alignment so at least one crossing wire hits squarely on a dash!
    dash_len = rng.uniform(18.0, 44.0)
    gap = rng.uniform(6.0, 16.0)
    dot_len = max(3.0, float(t_div) * rng.uniform(0.65, 1.15))
    double_dot = rng.random() < 0.22
    period = dash_len + gap + (2.0 * (dot_len + gap) if double_dot else (dot_len + gap))
    if crossing_coords:
        phase = (crossing_coords[0] - 0.5 * dash_len) % period
    else:
        phase = rng.uniform(0.0, period)

    # Draw the dash-dot divider line onto `img` AND pixel-for-pixel onto `outline_mask`!
    if is_vert:
        draw_dashdot_line(
            img, coord, 0, coord, H - 1, t_div, ink,
            dash_len=dash_len, gap=gap, dot_len=dot_len, double_dot=double_dot,
            phase=phase, outline_mask=outline_mask,
        )
    else:
        draw_dashdot_line(
            img, 0, coord, W - 1, coord, t_div, ink,
            dash_len=dash_len, gap=gap, dot_len=dot_len, double_dot=double_dot,
            phase=phase, outline_mask=outline_mask,
        )

    # Optional collinear hollow `terminal_post` circles sitting directly on the dash-dot line!
    use_posts = (rng.random() < 0.68) if with_terminal_posts is None else bool(with_terminal_posts)
    posts_meta: List[Tuple[int, int, int]] = []
    if use_posts:
        span_max = H if is_vert else W
        n_posts = rng.randint(2, 5)
        cand_ps = list(range(44, max(48, span_max - 44), 32))
        rng.shuffle(cand_ps)
        chosen_ps: List[int] = []
        for cp in cand_ps:
            if len(chosen_ps) >= n_posts:
                break
            if any(abs(cp - p0) < 42 for p0 in chosen_ps):
                continue
            if any(abs(cp - cc) < 26.0 for cc in crossing_coords):
                continue
            # Keep clear of occupied component boxes & parallel wires on the entering axis
            r_try = 12.0
            if is_vert:
                box_p = (coord - r_try - 4, cp - r_try - 4, coord + r_try + 4, cp + r_try + 4)
            else:
                box_p = (cp - r_try - 4, coord - r_try - 4, cp + r_try + 4, coord + r_try + 4)
            if any(not (box_p[2] < b[0] or box_p[0] > b[2] or box_p[3] < b[1] or box_p[1] > b[3]) for b in occupied_boxes):
                continue
            if _line_collides_parallel_wires(float(cp), not is_vert, max(0.0, coord - 60.0), min(float(W if is_vert else H), coord + 60.0), wires, 0.5 * base_stroke, margin=10.0):
                continue
            chosen_ps.append(cp)

        for cp in sorted(chosen_ps):
            r = rng.randint(7, 11)
            t_ring = max(2, min(4, base_stroke))
            px, py = (coord, cp) if is_vert else (cp, coord)

            # Entering solid wire(s) stopping cleanly at the post rim (`px ± r` or `py ± r`)
            # Prefer entering from the deeper side of canvas, optionally also an edge stub from the outer side
            if is_vert:
                inward_sgn = 1 if coord < W // 2 else -1
                sides_enter = [inward_sgn] + ([-inward_sgn] if rng.random() < 0.50 else [])
                for sgn in sides_enter:
                    x_rim = float(px + sgn * r)
                    raw_end = float(max(0, min(W - 1, px + sgn * rng.randint(36, 92))))
                    if sgn < 0 and px <= 95:
                        raw_end = 0.0
                    elif sgn > 0 and (W - px) <= 95:
                        raw_end = float(W - 1)
                    # Clip cleanly against occupied_boxes
                    for bx1, by1, bx2, by2 in occupied_boxes:
                        if by1 - 4.0 <= py <= by2 + 4.0:
                            if sgn > 0 and bx1 > x_rim:
                                raw_end = min(raw_end, bx1 - 6.0)
                            elif sgn < 0 and bx2 < x_rim:
                                raw_end = max(raw_end, bx2 + 6.0)
                    if (raw_end - x_rim) * sgn >= 14.0:
                        wt = max(1, base_stroke)
                        wires.append(WireSeg(x_rim, float(py), raw_end, float(py), wt, ink))
                        cv2.line(img, (int(round(x_rim)), py), (int(round(raw_end)), py), ink, wt, cv2.LINE_AA)
            else:
                inward_sgn = 1 if coord < H // 2 else -1
                sides_enter = [inward_sgn] + ([-inward_sgn] if rng.random() < 0.50 else [])
                for sgn in sides_enter:
                    y_rim = float(py + sgn * r)
                    raw_end = float(max(0, min(H - 1, py + sgn * rng.randint(36, 92))))
                    if sgn < 0 and py <= 95:
                        raw_end = 0.0
                    elif sgn > 0 and (H - py) <= 95:
                        raw_end = float(H - 1)
                    for bx1, by1, bx2, by2 in occupied_boxes:
                        if bx1 - 4.0 <= px <= bx2 + 4.0:
                            if sgn > 0 and by1 > y_rim:
                                raw_end = min(raw_end, by1 - 6.0)
                            elif sgn < 0 and by2 < y_rim:
                                raw_end = max(raw_end, by2 + 6.0)
                    if (raw_end - y_rim) * sgn >= 14.0:
                        wt = max(1, base_stroke)
                        wires.append(WireSeg(float(px), y_rim, float(px), raw_end, wt, ink))
                        cv2.line(img, (px, int(round(y_rim))), (px, int(round(raw_end))), ink, wt, cv2.LINE_AA)

            # Clear hollow post interior + rim on `outline_mask` so white space & post rim don't leak outline!
            if outline_mask is not None:
                cv2.circle(outline_mask, (px, py), r + max(1, t_ring // 2), 0, -1, cv2.LINE_8)
            cv2.circle(img, (px, py), r, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), r, ink, t_ring, cv2.LINE_AA)
            posts_meta.append((px, py, r))
            occupied_boxes.append((float(px - r - 4), float(py - r - 4), float(px + r + 4), float(py + r + 4)))
            if exclusion_discs is not None:
                exclusion_discs.append((float(px), float(py), float(r + 6)))
            if hollow_post_discs is not None:
                hollow_post_discs.append((float(px), float(py), float(max(1, r - 1))))

            # Realistic terminal post label (`PIN_30`, `E1`, `IN1`, `8`, ...)
            plbl = rng.choice(_TERMINAL_POST_LABELS)
            if is_vert:
                lx = px - r - 20 if px > 48 else px + r + 20
                draw_text_pil_or_cv(img, plbl, lx, py - 12, size=14, bold=False, ink=ink, rng=rng, center=True)
            else:
                ly = py - r - 14 if py > 40 else py + r + 14
                draw_text_pil_or_cv(img, plbl, px + r + 14, ly, size=14, bold=False, ink=ink, rng=rng, center=True)

    return {
        "orient": ori,
        "coord": coord,
        "thickness": t_div,
        "crossing_coords": crossing_coords,
        "terminal_posts": posts_meta,
    }


def draw_rf_shield_box_around_box(
    img: np.ndarray,
    box_xyxy: Tuple[float, float, float, float],
    wires: Sequence[WireSeg],
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    pad: float = 12.0,
    kind: str = "dashed",
    thickness: Optional[float] = None,
    open_box: bool = False,
    outline_mask: Optional[np.ndarray] = None,
    strict_guard_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Draw a dashed/dotted RF/IF shield box tightly around a coil or crystal (`T103`-style),
    snapping walls clear of parallel wires while letting perpendicular component leads cross cleanly!
    """
    H, W = img.shape[:2]
    t = float(thickness) if thickness is not None else rng.uniform(1.5, 4.0)
    raw_x0 = max(6, int(round(box_xyxy[0] - pad)))
    raw_y0 = max(6, int(round(box_xyxy[1] - pad)))
    raw_x1 = min(W - 6, int(round(box_xyxy[2] + pad)))
    raw_y1 = min(H - 6, int(round(box_xyxy[3] + pad)))
    if raw_x1 - raw_x0 < 24 or raw_y1 - raw_y0 < 24:
        return None
    gboxes = list(strict_guard_boxes) if strict_guard_boxes else []
    use_gb = bool(gboxes)
    x0 = _find_clear_coord(raw_x0, max(4, raw_x0 - 12), min(raw_x0 + 6, raw_x1 - 20), True, float(raw_y0), float(raw_y1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    x1 = _find_clear_coord(raw_x1, max(raw_x1 - 6, (x0 or raw_x0) + 20), min(W - 4, raw_x1 + 12), True, float(raw_y0), float(raw_y1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    y0 = _find_clear_coord(raw_y0, max(4, raw_y0 - 12), min(raw_y0 + 6, raw_y1 - 20), False, float(raw_x0), float(raw_x1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    y1 = _find_clear_coord(raw_y1, max(raw_y1 - 6, (y0 or raw_y0) + 20), min(H - 4, raw_y1 + 12), False, float(raw_x0), float(raw_x1), wires, gboxes, t, margin=6.0, check_boxes=use_gb)
    if x0 is None or x1 is None or y0 is None or y1 is None:
        return None
    sides: Optional[Sequence[str]] = None
    if open_box:
        all_s = ["top", "bottom", "left", "right"]
        sides = tuple(rng.sample(all_s, k=rng.choice([2, 3])))
    draw_enclosure_box(
        img, x0, y0, x1, y1, kind, t, ink, rng,
        sides=sides, dash_len=rng.uniform(8.0, 26.0), gap_len=rng.uniform(4.0, 14.0),
        outline_mask=outline_mask,
    )
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Explicit Hard-Negative Circuit Motifs (`non_wire_outline == 0`, wires intact!)
# ---------------------------------------------------------------------------

def place_near_border_transistor(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    edge: Optional[str] = None,
    center_override: Optional[Tuple[float, float]] = None,
    draw_wires_immediately: bool = False,
) -> Optional[Dict[str, object]]:
    """Place a vertical or horizontal BJT near a tile border whose Collector and/or Emitter
    leads extend straight to the tile edge (`Q13` on `pioneer_sx626_tr_049` hard-negative pattern).
    Collector & Emitter leads MUST be `wire_V=255` (or `wire_H=255`) and `non_wire_outline=0`!
    """
    H, W = img.shape[:2]
    chosen_edge = edge if edge in ("left", "right", "top", "bottom") else rng.choice(["left", "right", "top", "bottom"])
    is_pnp = rng.random() < 0.45

    if chosen_edge == "left":
        rot_d = 180  # Base points RIGHT (+x) inward; C & E strictly vertical!
        orient_ce = "V"
    elif chosen_edge == "right":
        rot_d = 0    # Base points LEFT (-x) inward; C & E strictly vertical!
        orient_ce = "V"
    elif chosen_edge == "top":
        rot_d = 270  # Base points DOWN (+y) inward; C & E strictly horizontal!
        orient_ce = "H"
    else:
        rot_d = 90   # Base points UP (-y) inward; C & E strictly horizontal!
        orient_ce = "H"

    def _spot_free(cx_t: float, cy_t: float, half: float = 46.0) -> bool:
        if cx_t - half < 6 or cy_t - half < 6 or cx_t + half > W - 6 or cy_t + half > H - 6:
            return False
        for b in occupied_boxes:
            if not (cx_t + half + 8 < b[0] or cx_t - half - 8 > b[2] or cy_t + half + 8 < b[1] or cy_t - half - 8 > b[3]):
                return False
        return True

    cx_f, cy_f = -1.0, -1.0
    if center_override is not None:
        if _spot_free(center_override[0], center_override[1], half=38.0):
            cx_f, cy_f = float(center_override[0]), float(center_override[1])
    else:
        for _ in range(14):
            if chosen_edge == "left":
                tx = rng.uniform(48.0, min(86.0, W * 0.14))
                ty = rng.uniform(max(78.0, H * 0.22), min(H - 78.0, H * 0.78))
            elif chosen_edge == "right":
                tx = W - rng.uniform(48.0, min(86.0, W * 0.14))
                ty = rng.uniform(max(78.0, H * 0.22), min(H - 78.0, H * 0.78))
            elif chosen_edge == "top":
                tx = rng.uniform(max(86.0, W * 0.22), min(W - 86.0, W * 0.78))
                ty = rng.uniform(48.0, min(84.0, H * 0.14))
            else:
                tx = rng.uniform(max(86.0, W * 0.22), min(W - 86.0, W * 0.78))
                ty = H - rng.uniform(48.0, min(84.0, H * 0.14))
            if _spot_free(tx, ty, half=42.0):
                cx_f, cy_f = tx, ty
                break
    if cx_f < 0.0:
        return None

    bjt_style = "classic_gif" if style == "classic_gif" else style
    sym = render_bjt(img, cx_f, cy_f, is_pnp, bjt_style, base_stroke, ink, rng, rot_deg=rot_d, flip_y=(rng.random() < 0.5))
    symbols.append(sym)
    occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))

    # Extend Collector (pins[1]) and Emitter (pins[2]) straight to the tile border (stopping only at another box!)
    ce_wires: List[WireSeg] = []
    for pin_pt, pin_dir in ((sym.pins[1], sym.pin_dirs[1]), (sym.pins[2], sym.pin_dirs[2])):
        px, py = pin_pt
        dx, dy = pin_dir
        if orient_ce == "V":
            sgn = 1.0 if dy >= 0.0 else -1.0
            end_y = float(H - 1) if sgn > 0 else 0.0
            for b in occupied_boxes[:-1]:
                if b[0] - 4.0 <= px <= b[2] + 4.0:
                    if sgn > 0 and b[1] > py:
                        end_y = min(end_y, b[1] - 6.0)
                    elif sgn < 0 and b[3] < py:
                        end_y = max(end_y, b[3] + 6.0)
            if (end_y - py) * sgn >= 12.0:
                seg = WireSeg(px, py, px, end_y, base_stroke, ink)
                wires.append(seg)
                ce_wires.append(seg)
                if draw_wires_immediately:
                    cv2.line(img, (int(round(px)), int(round(py))), (int(round(px)), int(round(end_y))), ink, base_stroke, cv2.LINE_AA)
        else:
            sgn = 1.0 if dx >= 0.0 else -1.0
            end_x = float(W - 1) if sgn > 0 else 0.0
            for b in occupied_boxes[:-1]:
                if b[1] - 4.0 <= py <= b[3] + 4.0:
                    if sgn > 0 and b[0] > px:
                        end_x = min(end_x, b[0] - 6.0)
                    elif sgn < 0 and b[2] < px:
                        end_x = max(end_x, b[2] + 6.0)
            if (end_x - px) * sgn >= 12.0:
                seg = WireSeg(px, py, end_x, py, base_stroke, ink)
                wires.append(seg)
                ce_wires.append(seg)
                if draw_wires_immediately:
                    cv2.line(img, (int(round(px)), int(round(py))), (int(round(end_x)), int(round(py))), ink, base_stroke, cv2.LINE_AA)

    # Connect Base lead cleanly inward toward interior
    pB, dB = sym.pins[0], sym.pin_dirs[0]
    b_len = rng.uniform(32.0, 68.0)
    bx_e = max(6.0, min(float(W - 6), pB[0] + dB[0] * b_len))
    by_e = max(6.0, min(float(H - 6), pB[1] + dB[1] * b_len))
    for b in occupied_boxes[:-1]:
        if _segment_hits_box(pB[0], pB[1], bx_e, by_e, b, margin=2.0):
            if abs(dB[0]) >= abs(dB[1]):
                bx_e = (b[0] - 8.0) if dB[0] > 0 else (b[2] + 8.0)
            else:
                by_e = (b[1] - 8.0) if dB[1] > 0 else (b[3] + 8.0)
    if math.hypot(bx_e - pB[0], by_e - pB[1]) >= 10.0:
        bseg = WireSeg(pB[0], pB[1], bx_e, by_e, base_stroke, ink)
        wires.append(bseg)
        if draw_wires_immediately:
            cv2.line(img, (int(round(pB[0])), int(round(pB[1]))), (int(round(bx_e)), int(round(by_e))), ink, base_stroke, cv2.LINE_AA)

    # Realistic Q13-style refdes label
    q_lbl = rng.choice(["Q13", "Q14", "Q11", "TR13", "Q102"])
    lx = int(round(sym.x2 + 18)) if chosen_edge == "left" else (int(round(sym.x1 - 18)) if chosen_edge == "right" else int(round(cx_f)))
    ly = int(round(cy_f - 18)) if chosen_edge in ("left", "right") else (int(round(sym.y2 + 16)) if chosen_edge == "top" else int(round(sym.y1 - 16)))
    draw_text_pil_or_cv(img, q_lbl, max(18, min(W - 18, lx)), max(14, min(H - 14, ly)), size=15, bold=False, ink=ink, rng=rng, center=True)

    return {
        "edge": chosen_edge,
        "orient": orient_ce,
        "bbox": (sym.x1, sym.y1, sym.x2, sym.y2),
        "ce_wires": [(w.x1, w.y1, w.x2, w.y2) for w in ce_wires],
    }


def place_aligned_gnd_row(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    y_rail: float,
    x_lo: float,
    x_hi: float,
    count: Optional[int] = None,
    drop_len: Optional[float] = None,
    preset_junctions: Optional[List[Tuple[float, float, int, bool]]] = None,
    draw_wires_immediately: bool = False,
) -> List[PlacedSymbol]:
    """Place a horizontal row of 3–6 horizontally aligned `gnd` symbols (same bar `y`, reproducing
    `toshiba_sa500_val_001_opamp`!). Their bars MUST stay `non_wire_outline == 0` and `comp_body_mask == 0`.
    """
    H, W = img.shape[:2]
    n_want = int(count) if count is not None else rng.randint(3, 6)
    drop = float(drop_len) if drop_len is not None else rng.uniform(22.0, 30.0)
    gy = float(y_rail) + drop
    if gy + 20.0 >= H - 4.0 or x_hi - x_lo < 110.0:
        return []

    max_fit = max(3, min(n_want, int((x_hi - x_lo) // 46.0) + 1))
    xs_gnd = np.linspace(x_lo, x_hi, max_fit)
    placed: List[PlacedSymbol] = []
    for gx_f in xs_gnd:
        gx = float(gx_f)
        if gx < 28.0 or gx > W - 28.0:
            continue
        box_try = (gx - 22.0, gy - 16.0, gx + 22.0, gy + 20.0)
        if any(_boxes_overlap(box_try, b, pad=6.0) for b in occupied_boxes):
            continue
        gsym = render_gnd(img, gx, gy, style, base_stroke, ink, rng, rot_deg=0)
        symbols.append(gsym)
        occupied_boxes.append((gsym.x1, gsym.y1, gsym.x2, gsym.y2))
        px, py = gsym.pins[0]
        seg = WireSeg(px, float(y_rail), px, py, base_stroke, ink)
        wires.append(seg)
        if draw_wires_immediately:
            cv2.line(img, (int(round(px)), int(round(y_rail))), (int(round(px)), int(round(py))), ink, base_stroke, cv2.LINE_AA)
        if preset_junctions is not None:
            preset_junctions.append((px, float(y_rail), base_stroke, True))
        placed.append(gsym)
    return placed


def place_ganged_pair_and_link(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Find two nearby variable passives/switches (or link two nearby same-type components)
    with a crisp dashed mechanical ganging line (rasterized onto `outline_mask`).
    """
    # Prefer linking existing pots / varcaps / nearby resistors or caps if two sit cleanly aligned
    cands = [s for s in symbols if s.comp_type in ("res", "cap") and s.label_hint in ("pot", "varcap")]
    if len(cands) < 2:
        cands = [s for s in symbols if s.comp_type in ("res", "cap")]
    best_pair = None
    best_dist = 1e9
    for i, a in enumerate(cands):
        acx, acy = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
        for b in cands[i + 1 :]:
            if b.comp_type != a.comp_type or b.orient != a.orient:
                continue
            bcx, bcy = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
            d = math.hypot(bcx - acx, bcy - acy)
            if 55.0 <= d <= 260.0 and d < best_dist:
                best_dist = d
                best_pair = (a, b)
    if best_pair is None:
        return None

    a, b = best_pair
    acx, acy = 0.5 * (a.x1 + a.x2), 0.5 * (a.y1 + a.y2)
    bcx, bcy = 0.5 * (b.x1 + b.x2), 0.5 * (b.y1 + b.y2)
    # Start & end just outside the two component boxes along the connecting axis (never inside comp_body_mask!)
    if abs(bcx - acx) >= abs(bcy - acy):
        left_s, right_s = (a, b) if acx <= bcx else (b, a)
        p1 = (left_s.x2 + 4.0, 0.5 * (left_s.y1 + left_s.y2))
        p2 = (right_s.x1 - 4.0, 0.5 * (right_s.y1 + right_s.y2))
        is_vert_link = False
    else:
        top_s, bot_s = (a, b) if acy <= bcy else (b, a)
        p1 = (0.5 * (top_s.x1 + top_s.x2), top_s.y2 + 4.0)
        p2 = (0.5 * (bot_s.x1 + bot_s.x2), bot_s.y1 - 4.0)
        is_vert_link = True

    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 24.0:
        return None
    # Guard against colliding collinearly with parallel wires
    if not is_vert_link and abs(p2[1] - p1[1]) < 8.0:
        if _line_collides_parallel_wires(0.5 * (p1[1] + p2[1]), False, min(p1[0], p2[0]), max(p1[0], p2[0]), wires, 2.0, margin=8.0):
            return None
    if is_vert_link and abs(p2[0] - p1[0]) < 8.0:
        if _line_collides_parallel_wires(0.5 * (p1[0] + p2[0]), True, min(p1[1], p2[1]), max(p1[1], p2[1]), wires, 2.0, margin=8.0):
            return None

    return draw_mechanical_ganging_line(
        img, p1, p2, max(1, min(3, base_stroke)), ink, rng,
        double=(rng.random() < 0.25), jog=(rng.random() < 0.35), outline_mask=outline_mask,
    )


def draw_pcb_border_and_distractors(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    outline_mask: Optional[np.ndarray] = None,
    allow_outlines: bool = True,
    hollow_post_discs: Optional[List[Tuple[float, float, float]]] = None,
    base_stroke: int = 2,
    symbols: Optional[Sequence[PlacedSymbol]] = None,
    protected_boxes: Optional[Sequence[Tuple[float, float, float, float]]] = None,
) -> List[Tuple[float, float, float]]:
    """Draw realistic non-wire outlines (rasterized pixel-for-pixel onto `outline_mask` when
    `allow_outlines=True`) AND hard-negative non-component distractors (coaxial jacks, test points,
    pentagon net flags, SPST switches, ceramic filter blocks, voltage/tuning arrows).

    Returns list of `(x, y, radius)` exclusion discs where hollow terminal circles were drawn.
    """
    H, W = img.shape[:2]
    exclusion_discs: List[Tuple[float, float, float]] = []
    # Keep all non-wire outlines strictly off GND bars and near-border transistor C/E lead corridors!
    guard_boxes: List[Tuple[float, float, float, float]] = list(protected_boxes) if protected_boxes else []
    if symbols:
        for s in symbols:
            if s.comp_type == "gnd":
                guard_boxes.append((s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0))

    def _free(x1, y1, x2, y2, pad=4) -> bool:
        for bx1, by1, bx2, by2 in occupied_boxes:
            if not (x2 + pad < bx1 or x1 - pad > bx2 or y2 + pad < by1 or y1 - pad > by2):
                return False
        for bx1, by1, bx2, by2 in guard_boxes:
            if not (x2 + pad < bx1 or x1 - pad > bx2 or y2 + pad < by1 or y1 - pad > by2):
                return False
        return True

    drew_any_outline = False

    if allow_outlines:
        div_block_boxes = list(occupied_boxes) + guard_boxes
        # 1) Dash-dot / bold dash-dot PCB board divider (`2..9 px`, H & V) with collinear hollow
        #    terminal posts + entering wires AND perpendicular solid crossing wires!
        if rng.random() < 0.72:
            n_divs = 2 if (style == "partial_board" and rng.random() < 0.45) else 1
            for d_i in range(n_divs):
                ori = rng.choice(["V", "H"]) if d_i == 0 else ("H" if rng.random() < 0.65 else "V")
                div_res = draw_dashdot_board_divider(
                    img, wires, occupied_boxes, ink, rng,
                    orient=ori,
                    base_stroke=base_stroke,
                    with_terminal_posts=(rng.random() < 0.70),
                    ensure_perp_crossings=rng.randint(1, 3),
                    outline_mask=outline_mask,
                    exclusion_discs=exclusion_discs,
                    hollow_post_discs=hollow_post_discs,
                    strict_guard_boxes=guard_boxes,
                )
                if div_res is not None:
                    drew_any_outline = True

        # 1b) Closed OR open dashed / dotted / dash-dot module & shield enclosure frames
        #     (varied dash 8..45px, gap 4..22px, thickness 1.5..6px, edges strictly clear of parallel wires & GND/guard boxes!)
        encl_prob = 0.85 if (not drew_any_outline or style == "partial_board") else 0.58
        if rng.random() < encl_prob:
            n_boxes = rng.choices([1, 2], weights=[0.70, 0.30])[0]
            for _ in range(n_boxes):
                ew = rng.randint(140, min(360, max(160, W // 2)))
                eh = rng.randint(120, min(300, max(140, H // 2)))
                raw_x0 = rng.randint(30, max(31, W - ew - 30))
                raw_y0 = rng.randint(30, max(31, H - eh - 30))
                ekind = rng.choices(["dashed", "dotted", "dashdot"], weights=[0.50, 0.28, 0.22])[0]
                ethick = rng.uniform(1.5, 5.5) if ekind == "dashed" else float(rng.choice([2, 3, 4]))
                ex0 = _find_clear_coord(raw_x0, 14, max(15, W - 90), True, float(raw_y0), float(raw_y0 + eh), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
                ex1 = _find_clear_coord(raw_x0 + ew, (ex0 or raw_x0) + 60, W - 14, True, float(raw_y0), float(raw_y0 + eh), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
                ey0 = _find_clear_coord(raw_y0, 14, max(15, H - 90), False, float(ex0 or raw_x0), float(ex1 or (raw_x0 + ew)), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
                ey1 = _find_clear_coord(raw_y0 + eh, (ey0 or raw_y0) + 60, H - 14, False, float(ex0 or raw_x0), float(ex1 or (raw_x0 + ew)), wires, guard_boxes, ethick, margin=10.0, check_boxes=True)
                if ex0 is not None and ex1 is not None and ey0 is not None and ey1 is not None and (ex1 - ex0) >= 60 and (ey1 - ey0) >= 60:
                    sides = tuple(rng.sample(["top", "bottom", "left", "right"], k=rng.choice([2, 3]))) if rng.random() < 0.35 else None
                    draw_enclosure_box(
                        img, ex0, ey0, ex1, ey1, ekind, ethick, ink, rng,
                        sides=sides, outline_mask=outline_mask,
                    )
                    drew_any_outline = True
                    if rng.random() < 0.50:
                        elbl = rng.choice(["SHIELD", "RF BLOCK", "AF MUT", "IF CAN", "TUNER 1/6", "MAIN 1/4"])
                        draw_text_pil_or_cv(img, elbl, (ex0 + ex1) // 2, max(14, ey0 - 12), size=15, bold=True, ink=ink, rng=rng, center=True)

        # 1c) Heavy PCB / sheet divider bar (`8..12 px`, Yamaha CR-620 style!) (~22% of outline-positive scenes)
        if rng.random() < (0.38 if style == "yamaha" else 0.20):
            is_h_bar = rng.random() < 0.72
            hbar_t = rng.randint(8, 12)
            if is_h_bar:
                pref_y = rng.choice([rng.randint(16, 40), H - rng.randint(16, 40), rng.randint(H // 4, 3 * H // 4)])
                by = _find_clear_coord(pref_y, 12, H - 12, False, 0.0, float(W - 1), wires, div_block_boxes, float(hbar_t), margin=10.0, check_boxes=True)
                if by is not None:
                    draw_heavy_divider_bar(img, 0, by, W - 1, by, hbar_t, ink, double_rule=(rng.random() < 0.35), outline_mask=outline_mask)
                    drew_any_outline = True
                    if rng.random() < 0.65:
                        stxt = rng.choice(["MAIN AMP", "POWER SUPPLY", "TUNER SECTION", "CONTROL AMP", "PRE-AMP"])
                        ty = by - hbar_t - 10 if by > 36 else by + hbar_t + 12
                        draw_text_pil_or_cv(img, stxt, W // 2, max(12, min(H - 12, ty)), size=15, bold=True, ink=ink, rng=rng, center=True)
            else:
                pref_x = rng.choice([rng.randint(16, 40), W - rng.randint(16, 40)])
                bx = _find_clear_coord(pref_x, 12, W - 12, True, 0.0, float(H - 1), wires, div_block_boxes, float(hbar_t), margin=10.0, check_boxes=True)
                if bx is not None:
                    draw_heavy_divider_bar(img, bx, 0, bx, H - 1, hbar_t, ink, double_rule=(rng.random() < 0.35), outline_mask=outline_mask)
                    drew_any_outline = True

        # 1d) Decorative title & DC voltage callout boxes (`[3V]`, `[0.7V]`, `[30V]`, `[-1.25V]`, `[FM IF]`)
        callout_prob = 0.78 if style in ("partial_board", "yamaha") else 0.45
        if rng.random() < callout_prob:
            use_red = (style in ("partial_board", "yamaha")) or (rng.random() < 0.45)
            box_col = (45, 45, 220) if use_red else ink
            for _ in range(rng.randint(2, 4)):
                vx = rng.randint(60, max(61, W - 60))
                vy = rng.randint(45, max(46, H - 45))
                if _free(vx - 34, vy - 18, vx + 34, vy + 18, pad=3):
                    # Also ensure callout box edges don't overlap parallel wires!
                    if (
                        _line_collides_parallel_wires(float(vy - 12), False, float(vx - 30), float(vx + 30), wires, 2.0, margin=5.0)
                        or _line_collides_parallel_wires(float(vy + 12), False, float(vx - 30), float(vx + 30), wires, 2.0, margin=5.0)
                        or _line_collides_parallel_wires(float(vx - 26), True, float(vy - 14), float(vy + 14), wires, 2.0, margin=5.0)
                        or _line_collides_parallel_wires(float(vx + 26), True, float(vy - 14), float(vy + 14), wires, 2.0, margin=5.0)
                    ):
                        continue
                    vtxt = rng.choice(["3V", "0.7V", "30V", "29.5V", "0V", "-1.25V", "14.5V", "5.6V", "13V", "1.9V", "FM IF", "AUDIO"])
                    cbox = draw_callout_box(
                        img, vx, vy, vtxt, ink, rng,
                        border_ink=box_col, thickness=rng.choice([2, 2, 3]), font_size=14, bold=True,
                        outline_mask=outline_mask,
                    )
                    occupied_boxes.append((float(cbox[0]), float(cbox[1]), float(cbox[2]), float(cbox[3])))
                    drew_any_outline = True

        # 1e) Mechanical ganging line linking two nearby variable resistors / capacitors
        if symbols and rng.random() < 0.45:
            gang_segs = place_ganged_pair_and_link(
                img, wires, list(symbols), occupied_boxes, style, base_stroke, ink, rng, outline_mask=outline_mask,
            )
            if gang_segs:
                drew_any_outline = True

        # Guarantee at least one crisp outline when `allow_outlines=True`!
        if not drew_any_outline:
            cx_fb = _find_clear_coord(W // 2, 30, W - 30, True, 0.0, float(H - 1), wires, guard_boxes, 3.0, margin=8.0, check_boxes=bool(guard_boxes))
            if cx_fb is not None:
                draw_dashdot_line(img, cx_fb, 0, cx_fb, H - 1, 3, ink, outline_mask=outline_mask)
            else:
                draw_enclosure_box(img, 36, 36, min(W - 36, 220), min(H - 36, 180), "dashed", 2, ink, rng, outline_mask=outline_mask)

    # 2) Coaxial / RCA jack circles on left edge (like tile_02, tile_09, esp_p88!)
    if rng.random() < 0.35:
        n_jacks = rng.randint(1, 3)
        jx = rng.randint(18, 38)
        for _ in range(n_jacks):
            jy = rng.randint(60, max(65, H - 60))
            if not _free(jx - 20, jy - 20, jx + 20, jy + 20, pad=4):
                continue
            r_out = rng.randint(14, 20)
            r_in = rng.randint(6, 9)
            cv2.ellipse(img, (jx, jy), (r_out, r_out), 0, 35, 325, ink, 3, cv2.LINE_AA)
            cv2.circle(img, (jx, jy), r_in, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (jx, jy), r_in, ink, -1 if rng.random() < 0.5 else 2, cv2.LINE_AA)
            occupied_boxes.append((jx - r_out, jy - r_out, jx + r_out, jy + r_out))
            exclusion_discs.append((float(jx), float(jy), float(r_out + 4)))

    # 3) Test-point circles (A), (B), (C) — huge hard negative against voltage/npn circles!
    if rng.random() < 0.45:
        for tp_lbl in rng.sample(["A", "B", "C", "D", "TP1"], k=rng.randint(1, 2)):
            for _ in range(12):
                tx = rng.randint(45, W - 45)
                ty = rng.randint(45, H - 45)
                r = rng.randint(14, 21)
                if _free(tx - r - 4, ty - r - 4, tx + r + 4, ty + r + 4, pad=4):
                    cv2.circle(img, (tx, ty), r, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, (tx, ty), r, ink, 3, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, tp_lbl, tx, ty, size=int(r * 1.15), bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((tx - r, ty - r, tx + r, ty + r))
                    break

    # 4) ESP-style pentagon net flags (IN, OUT, +15V, -15V, GND)
    if style == "classic_gif" and rng.random() < 0.65:
        for flag_txt in rng.sample(["IN", "OUT", "+15V", "-15V", "+12V", "GND"], k=rng.randint(2, 4)):
            for _ in range(10):
                fx = rng.choice([rng.randint(24, 75), rng.randint(W - 85, W - 28)])
                fy = rng.randint(35, H - 35)
                fw, fh = 48, 20
                if _free(fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2, pad=4):
                    pts = np.array([
                        [fx - fw // 2, fy - fh // 2],
                        [fx + fw // 2 - 8, fy - fh // 2],
                        [fx + fw // 2, fy],
                        [fx + fw // 2 - 8, fy + fh // 2],
                        [fx - fw // 2, fy + fh // 2],
                    ], dtype=np.int32)
                    cv2.fillPoly(img, [pts], (220, 222, 208), cv2.LINE_AA)
                    cv2.polylines(img, [pts], True, ink, 2, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, flag_txt, fx - 2, fy, size=13, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2))
                    break

    # 4b) Hard-negative SPST / toggle / slide switches (vertical & horizontal -> NOT ind/res/diode!)
    #     When `allow_outlines=True` and 2 nearby switches are placed, optionally link with mechanical ganging line!
    placed_switches: List[Tuple[int, int, int, int, bool]] = []
    if style in ("classic_gif", "pioneer", "partial_board") and rng.random() < (0.80 if style == "classic_gif" else 0.30):
        for _ in range(rng.randint(1, 3)):
            for _try in range(10):
                vert = rng.random() < 0.62
                sw_len = rng.randint(22, 44)
                sx = rng.randint(55, max(56, W - 65))
                sy = rng.randint(55, max(56, H - 65))
                hw = 16 if vert else (sw_len // 2 + 12)
                hh = (sw_len // 2 + 12) if vert else 16
                if _free(sx - hw, sy - hh, sx + hw, sy + hh, pad=6):
                    t_sw = rng.choice([2, 3])
                    r_dot = rng.randint(2, 4)
                    bg_fill = (255, 255, 255)
                    if vert:
                        p1, p2 = (sx, sy - sw_len // 2), (sx, sy + sw_len // 2)
                        cv2.line(img, (sx, sy - sw_len // 2 - 10), p1, ink, t_sw, cv2.LINE_AA)
                        cv2.line(img, p2, (sx, sy + sw_len // 2 + 10), ink, t_sw, cv2.LINE_AA)
                        lever_dx = rng.choice([-1, 1]) * rng.randint(8, 15)
                        cv2.line(img, p2, (sx + lever_dx, sy - sw_len // 2 + 2), ink, t_sw, cv2.LINE_AA)
                        if rng.random() < 0.45:
                            cv2.line(img, (sx - 4, sy - sw_len // 2 + 3), (sx + 4, sy - sw_len // 2 + 3), ink, max(1, t_sw - 1), cv2.LINE_AA)
                        lbl_x, lbl_y = sx + (20 if lever_dx < 0 else -22), sy
                    else:
                        p1, p2 = (sx - sw_len // 2, sy), (sx + sw_len // 2, sy)
                        cv2.line(img, (sx - sw_len // 2 - 10, sy), p1, ink, t_sw, cv2.LINE_AA)
                        cv2.line(img, p2, (sx + sw_len // 2 + 10, sy), ink, t_sw, cv2.LINE_AA)
                        lever_dy = rng.choice([-1, 1]) * rng.randint(8, 15)
                        cv2.line(img, p1, (sx + sw_len // 2 - 2, sy + lever_dy), ink, t_sw, cv2.LINE_AA)
                        lbl_x, lbl_y = sx, sy + (18 if lever_dy < 0 else -18)
                    for px, py in (p1, p2):
                        cv2.circle(img, (px, py), r_dot, bg_fill, -1, cv2.LINE_AA)
                        cv2.circle(img, (px, py), r_dot, ink, max(1, t_sw - 1), cv2.LINE_AA)
                        exclusion_discs.append((float(px), float(py), float(r_dot + 5)))
                    sw_lbl = rng.choice(["on/off", "S1", "SW1", "POWER", "S2", "SW", "S1-A", "S1-B"])
                    draw_text_pil_or_cv(img, sw_lbl, lbl_x, lbl_y, size=13, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((sx - hw, sy - hh, sx + hw, sy + hh))
                    placed_switches.append((sx, sy, hw, hh, vert))
                    break
        if allow_outlines and len(placed_switches) >= 2 and rng.random() < 0.60:
            s0, s1 = placed_switches[0], placed_switches[1]
            if 40.0 <= math.hypot(s1[0] - s0[0], s1[1] - s0[1]) <= 260.0:
                if abs(s1[0] - s0[0]) >= abs(s1[1] - s0[1]):
                    la, rb = (s0, s1) if s0[0] <= s1[0] else (s1, s0)
                    gp1, gp2 = (la[0] + la[2] + 2, la[1]), (rb[0] - rb[2] - 2, rb[1])
                else:
                    ta, bb = (s0, s1) if s0[1] <= s1[1] else (s1, s0)
                    gp1, gp2 = (ta[0], ta[1] + ta[3] + 2), (bb[0], bb[1] - bb[3] - 2)
                if math.hypot(gp2[0] - gp1[0], gp2[1] - gp1[1]) >= 22.0:
                    draw_mechanical_ganging_line(img, gp1, gp2, max(1, min(3, base_stroke)), ink, rng, jog=True, outline_mask=outline_mask)

    # 5) Hard-negative block filter boxes (F1, F2 in tile_03: rect with internal V/slash -> NOT opamp!)
    if style in ("pioneer", "mixed_dense") and rng.random() < 0.32:
        for flbl in rng.sample(["F1", "F2", "FLT1"], k=rng.randint(1, 2)):
            for _ in range(10):
                fx = rng.randint(60, W - 60)
                fy = rng.randint(60, H - 60)
                fw, fh = rng.randint(26, 38), rng.randint(44, 66)
                if _free(fx - fw // 2 - 4, fy - fh // 2 - 4, fx + fw // 2 + 4, fy + fh // 2 + 4, pad=6):
                    cv2.rectangle(img, (fx - fw // 2, fy - fh // 2), (fx + fw // 2, fy + fh // 2), (255, 255, 255), -1)
                    cv2.rectangle(img, (fx - fw // 2, fy - fh // 2), (fx + fw // 2, fy + fh // 2), ink, 3, cv2.LINE_AA)
                    # Internal V / slash mark like Pioneer F1 ceramic filter!
                    cv2.line(img, (fx - fw // 2 + 2, fy - fh // 2 + 2), (fx - 2, fy + fh // 2 - 2), ink, 2, cv2.LINE_AA)
                    cv2.line(img, (fx + fw // 2 - 2, fy - fh // 2 + 2), (fx - 2, fy + fh // 2 - 2), ink, 2, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, flbl, fx, fy - fh // 2 - 12, size=16, bold=False, ink=ink, rng=rng, center=True)
                    occupied_boxes.append((fx - fw // 2, fy - fh // 2, fx + fw // 2, fy + fh // 2))
                    break

    # 6) Hard-negative standalone tuning/signal arrow tips & VC1/TC1/V labels above wire segments (NOT antenna!)
    if style in ("pioneer", "mixed_dense") and rng.random() < 0.55:
        for _ in range(rng.randint(1, 3)):
            ax = rng.randint(60, W - 60)
            ay = rng.randint(50, H - 60)
            if _free(ax - 18, ay - 22, ax + 18, ay + 22, pad=4):
                # Small upward tuning arrow shaft + RefDes ('T1', 'T2') OR 'VC1'/'TC1' right above a stub -> NOT antenna!
                if rng.random() < 0.50:
                    cv2.line(img, (ax, ay + 16), (ax, ay - 10), ink, 2, cv2.LINE_AA)
                    pts = np.array([[ax, ay - 14], [ax - 5, ay - 4], [ax + 5, ay - 4]], dtype=np.int32)
                    cv2.fillPoly(img, [pts], ink, cv2.LINE_AA)
                    draw_text_pil_or_cv(img, rng.choice(["T1", "T2", "L2", "VR1"]), ax, ay - 22, size=15, bold=False, ink=ink, rng=rng, center=True)
                else:
                    lbl = rng.choice(["VC1", "VC2", "TC1", "TC2", "VR1", "21V", "-32V", "2SC945A", "2SA733"])
                    draw_text_pil_or_cv(img, lbl, ax, ay, size=rng.randint(16, 21), bold=(len(lbl) >= 5), ink=ink, rng=rng, center=True)
                occupied_boxes.append((ax - 16, ay - 16, ax + 16, ay + 16))

    return exclusion_discs


# ---------------------------------------------------------------------------
# Exact Geometric Wire Intersection Sweep (100% Recall Junctions & Crossings!)
# ---------------------------------------------------------------------------

def _merge_collinear_wires(wires: List[WireSeg]) -> Tuple[List[WireSeg], List[WireSeg]]:
    """Separate orthogonal segments into merged horizontal and vertical lists."""
    h_groups: Dict[int, List[Tuple[float, float, int, Tuple[int, int, int]]]] = {}
    v_groups: Dict[int, List[Tuple[float, float, int, Tuple[int, int, int]]]] = {}

    for w in wires:
        if w.length < 2.0:
            continue
        if w.is_h:
            yk = int(round(w.y1))
            a, b = min(w.x1, w.x2), max(w.x1, w.x2)
            h_groups.setdefault(yk, []).append((a, b, w.thickness, w.color))
        elif w.is_v:
            xk = int(round(w.x1))
            a, b = min(w.y1, w.y2), max(w.y1, w.y2)
            v_groups.setdefault(xk, []).append((a, b, w.thickness, w.color))

    def _merge(groups, horiz: bool) -> List[WireSeg]:
        out: List[WireSeg] = []
        for coord, spans in groups.items():
            spans.sort(key=lambda s: s[0])
            ca, cb, ct, cc = spans[0]
            for a, b, t, c in spans[1:]:
                if a <= cb + 2.5:
                    cb = max(cb, b)
                    ct = max(ct, t)
                else:
                    if horiz:
                        out.append(WireSeg(ca, float(coord), cb, float(coord), ct, cc))
                    else:
                        out.append(WireSeg(float(coord), ca, float(coord), cb, ct, cc))
                    ca, cb, ct, cc = a, b, t, c
            if horiz:
                out.append(WireSeg(ca, float(coord), cb, float(coord), ct, cc))
            else:
                out.append(WireSeg(float(coord), ca, float(coord), cb, ct, cc))
        return out

    return _merge(h_groups, True), _merge(v_groups, False)


def _segment_intersection_2d(
    ax1: float,
    ay1: float,
    ax2: float,
    ay2: float,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
    tol: float = 2.5,
    min_arm: float = 7.0,
) -> Optional[Tuple[float, float, int]]:
    """Compute exact 2D intersection `(ix, iy, arms)` between two non-collinear segments."""
    dax, day = ax2 - ax1, ay2 - ay1
    dbx, dby = bx2 - bx1, by2 - by1
    len_a = math.hypot(dax, day)
    len_b = math.hypot(dbx, dby)
    if len_a < 2.0 or len_b < 2.0:
        return None
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-4 * len_a * len_b:
        return None
    rx, ry = bx1 - ax1, by1 - ay1
    ta = (rx * dby - ry * dbx) / denom
    tb = (rx * day - ry * dax) / denom
    ta_tol = tol / len_a
    tb_tol = tol / len_b
    if not (-ta_tol <= ta <= 1.0 + ta_tol and -tb_tol <= tb <= 1.0 + tb_tol):
        return None
    ix = ax1 + ta * dax
    iy = ay1 + ta * day
    a_lo = ta * len_a
    a_hi = (1.0 - ta) * len_a
    b_lo = tb * len_b
    b_hi = (1.0 - tb) * len_b
    arms = int(a_lo >= min_arm) + int(a_hi >= min_arm) + int(b_lo >= min_arm) + int(b_hi >= min_arm)
    if arms < 3:
        return None
    return (ix, iy, arms)


def resolve_intersections(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    exclusion_discs: List[Tuple[float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    forced_crossing_prob: float = 0.62,
    *,
    dedup_dist: float = 11.0,
    preset_junctions: Optional[Sequence[Tuple[float, float, int, bool]]] = None,
    preset_crossings: Optional[Sequence[Tuple[float, float, int]]] = None,
    include_diagonal: bool = False,
) -> List[Annotation]:
    """Analytically find EVERY wire T-junction & 4-way crossing outside component bodies,
    draw solid junction dots (or clean dotless crossings), and emit pixel-exact annotations!
    """
    h_segs, v_segs = _merge_collinear_wires(wires)
    H, W = img.shape[:2]

    def _inside_symbol(x: float, y: float) -> bool:
        for sym in symbols:
            # Exclude interiors of symbols (small margin so junctions right outside pins ARE kept!)
            if (sym.x1 - 2.0) <= x <= (sym.x2 + 2.0) and (sym.y1 - 2.0) <= y <= (sym.y2 + 2.0):
                return True
        return False

    def _inside_exclusion(x: float, y: float) -> bool:
        for ex, ey, er in exclusion_discs:
            if math.hypot(x - ex, y - ey) <= er:
                return True
        return False

    anns: List[Annotation] = []
    preset_pts: List[Tuple[float, float]] = []

    if preset_junctions:
        for jx, jy, mt, draw_dot in preset_junctions:
            if jx < 6 or jx > W - 6 or jy < 6 or jy > H - 6:
                continue
            if any(math.hypot(jx - px, jy - py) < 1.5 for px, py in preset_pts):
                continue
            preset_pts.append((float(jx), float(jy)))
            if draw_dot:
                dot_r = int(round(max(3.5, min(9.5, mt * 1.15 + 2.5))))
                cv2.circle(img, (int(round(jx)), int(round(jy))), dot_r, ink, -1, cv2.LINE_AA)
                box_s = max(22.0, dot_r * 3.4)
            else:
                box_s = max(22.0, 18.0 + mt * 1.4)
            hs = box_s * 0.5
            kps = [(float(jx), float(jy), KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(JUNCTION_CLASS_ID, jx - hs, jy - hs, jx + hs, jy + hs, kps))

    if preset_crossings:
        for cx_p, cy_p, mt in preset_crossings:
            if cx_p < 6 or cx_p > W - 6 or cy_p < 6 or cy_p > H - 6:
                continue
            if any(math.hypot(cx_p - px, cy_p - py) < 1.5 for px, py in preset_pts):
                continue
            preset_pts.append((float(cx_p), float(cy_p)))
            box_s = max(24.0, 20.0 + mt * 1.4)
            hs = box_s * 0.5
            kps = [(float(cx_p), float(cy_p), KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(CROSSING_CLASS_ID, cx_p - hs, cy_p - hs, cx_p + hs, cy_p + hs, kps))

    candidates: List[Tuple[float, float, int, int]] = []  # (ix, iy, deg, max_thick)
    tol = 2.5
    min_arm = 7.0

    for h in h_segs:
        hy = h.y1
        hx1, hx2 = min(h.x1, h.x2), max(h.x1, h.x2)
        for v in v_segs:
            vx = v.x1
            vy1, vy2 = min(v.y1, v.y2), max(v.y1, v.y2)
            if (hx1 - tol) <= vx <= (hx2 + tol) and (vy1 - tol) <= hy <= (vy2 + tol):
                if vx < 12 or vx > W - 12 or hy < 12 or hy > H - 12:
                    continue
                if _inside_symbol(vx, hy) or _inside_exclusion(vx, hy):
                    continue
                arm_l = vx - hx1
                arm_r = hx2 - vx
                arm_u = hy - vy1
                arm_d = vy2 - hy
                arms = int(arm_l >= min_arm) + int(arm_r >= min_arm) + int(arm_u >= min_arm) + int(arm_d >= min_arm)
                if arms >= 3:
                    candidates.append((vx, hy, arms, max(h.thickness, v.thickness)))

    if include_diagonal:
        diag_segs = [w for w in wires if w.wire_channel == 2 and w.length >= 2.0]
        ortho_segs = h_segs + v_segs
        for i_d, d1 in enumerate(diag_segs):
            for d2 in diag_segs[i_d + 1 :]:
                hit = _segment_intersection_2d(d1.x1, d1.y1, d1.x2, d1.y2, d2.x1, d2.y1, d2.x2, d2.y2, tol=tol, min_arm=min_arm)
                if hit is not None:
                    ix, iy, arms = hit
                    if 12 <= ix <= W - 12 and 12 <= iy <= H - 12 and not _inside_symbol(ix, iy) and not _inside_exclusion(ix, iy):
                        candidates.append((ix, iy, arms, max(d1.thickness, d2.thickness)))
            for o in ortho_segs:
                hit = _segment_intersection_2d(d1.x1, d1.y1, d1.x2, d1.y2, o.x1, o.y1, o.x2, o.y2, tol=tol, min_arm=min_arm)
                if hit is not None:
                    ix, iy, arms = hit
                    if 12 <= ix <= W - 12 and 12 <= iy <= H - 12 and not _inside_symbol(ix, iy) and not _inside_exclusion(ix, iy):
                        candidates.append((ix, iy, arms, max(d1.thickness, o.thickness)))

    # Deduplicate nearby intersections (keeping highest degree) and skip preset points
    preset_skip = max(3.5, min(8.0, float(dedup_dist)))
    candidates.sort(key=lambda c: -c[2])
    kept: List[Tuple[float, float, int, int]] = []
    for ix, iy, deg, mt in candidates:
        if any(math.hypot(ix - px, iy - py) < preset_skip for px, py in preset_pts):
            continue
        if any(math.hypot(ix - kx, iy - ky) < dedup_dist for kx, ky, _, _ in kept):
            continue
        kept.append((ix, iy, deg, mt))

    for ix, iy, deg, mt in kept:
        if deg == 4:
            is_crossing = rng.random() < forced_crossing_prob
            if is_crossing:
                # Optional rare semicircular wire-hop arc (~4%)
                if style == "classic_gif" and rng.random() < 0.05:
                    hr = 6
                    cv2.line(img, (int(round(ix - hr)), int(round(iy))), (int(round(ix + hr)), int(round(iy))), (255, 255, 255), mt + 2)
                    cv2.ellipse(img, (int(round(ix)), int(round(iy))), (hr, hr), 0, 180, 360, ink, max(2, mt), cv2.LINE_AA)
                box_s = max(26.0, 22.0 + mt * 1.4)
                hs = box_s * 0.5
                kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
                anns.append(Annotation(CROSSING_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))
            else:
                # Solid-dot 4-way junction!
                dot_r = int(round(max(4.5, min(8.5, mt * 1.15 + rng.uniform(2.5, 4.2)))))
                cv2.circle(img, (int(round(ix)), int(round(iy))), dot_r, ink, -1, cv2.LINE_AA)
                box_s = max(22.0, dot_r * 3.4)
                hs = box_s * 0.5
                kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
                anns.append(Annotation(JUNCTION_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))
        else:
            # 3-way T-junction: solid dot most of the time, occasionally clean dotless T!
            dot_prob = 0.86 if style == "pioneer" else 0.72
            if rng.random() < dot_prob:
                dot_r = int(round(max(4.0, min(8.0, mt * 1.10 + rng.uniform(2.2, 3.8)))))
                cv2.circle(img, (int(round(ix)), int(round(iy))), dot_r, ink, -1, cv2.LINE_AA)
                box_s = max(22.0, dot_r * 3.4)
            else:
                box_s = max(22.0, 18.0 + mt * 1.4)
            hs = box_s * 0.5
            kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(JUNCTION_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))

    return anns


# ---------------------------------------------------------------------------
# Stage 3 Exact 6-Channel Wire-Field Masks + `comp_body_mask` & Transforms
# ---------------------------------------------------------------------------

def pack_wire_masks(
    masks_6ch: np.ndarray,
    comp_body_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Package binary `{0, 255}` uint8 `(6, H, W)` wire-field masks
    (`wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline`) + `(H, W)`
    `comp_body_mask` into a unified dict with zero-copy named channel views and strict
    junction/crossing disjointness.
    """
    m6 = np.ascontiguousarray(np.where(masks_6ch > 127, 255, 0), dtype=np.uint8)
    if m6.ndim != 3 or m6.shape[0] != 6:
        raise ValueError(f"Expected masks_6ch shape (6, H, W), got {m6.shape}")
    cb = np.ascontiguousarray(np.where(comp_body_mask > 127, 255, 0), dtype=np.uint8)
    if cb.shape != m6.shape[1:]:
        raise ValueError(f"comp_body_mask shape {cb.shape} != masks shape {m6.shape[1:]}")
    # Guarantee strict disjointness between junction (ch 3) and crossing (ch 4)
    overlap = (m6[3] > 0) & (m6[4] > 0)
    if np.any(overlap):
        m6[3][overlap] = 0
        m6[4][overlap] = 0
    return {
        "masks": m6,
        "wire_H": m6[0],
        "wire_V": m6[1],
        "wire_diag": m6[2],
        "junction": m6[3],
        "crossing": m6[4],
        "non_wire_outline": m6[5],
        "comp_body_mask": cb,
    }


def build_comp_body_mask(
    H: int,
    W: int,
    symbols: Sequence[PlacedSymbol],
) -> np.ndarray:
    """Render `(H, W)` uint8 `{0, 255}` mask covering all placed component interiors
    (strictly excluding `junction`, `crossing`, `gnd`, `cap_plus`, `ic_pin`, `ext_port`).
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    for sym in symbols:
        if sym.comp_type in COMP_BODY_EXCLUDED_TYPES:
            continue
        if sym.body_poly is not None and len(sym.body_poly) >= 3:
            pts = np.round(np.array(sym.body_poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts], 255, cv2.LINE_8)
            continue
        if sym.body_circle is not None:
            cx_c, cy_c, rad_c = sym.body_circle
            cv2.circle(mask, (int(round(cx_c)), int(round(cy_c))), max(2, int(round(rad_c))), 255, -1, cv2.LINE_8)
            continue

        bw = max(1.0, float(sym.x2 - sym.x1))
        bh = max(1.0, float(sym.y2 - sym.y1))
        if sym.comp_type == "antenna":
            # Leave bottom feed pin tip clear while masking antenna prongs/rod
            px1, py1, px2, py2 = sym.x1 + 2.0, sym.y1 + 2.0, sym.x2 - 2.0, sym.y2 - 5.0
        elif sym.orient == "H":
            inset_x = min(5.0, max(2.0, bw * 0.12))
            inset_y = min(2.0, max(1.0, bh * 0.08))
            px1, py1, px2, py2 = sym.x1 + inset_x, sym.y1 + inset_y, sym.x2 - inset_x, sym.y2 - inset_y
        else:
            inset_x = min(2.0, max(1.0, bw * 0.08))
            inset_y = min(5.0, max(2.0, bh * 0.12))
            px1, py1, px2, py2 = sym.x1 + inset_x, sym.y1 + inset_y, sym.x2 - inset_x, sym.y2 - inset_y

        ix1 = max(0, min(W - 1, int(round(px1))))
        iy1 = max(0, min(H - 1, int(round(py1))))
        ix2 = max(0, min(W - 1, int(round(px2))))
        iy2 = max(0, min(H - 1, int(round(py2))))
        if ix2 <= ix1:
            cx_i = max(0, min(W - 1, int(round(0.5 * (sym.x1 + sym.x2)))))
            ix1, ix2 = max(0, cx_i - 1), min(W - 1, cx_i + 1)
        if iy2 <= iy1:
            cy_i = max(0, min(H - 1, int(round(0.5 * (sym.y1 + sym.y2)))))
            iy1, iy2 = max(0, cy_i - 1), min(H - 1, cy_i + 1)
        cv2.rectangle(mask, (ix1, iy1), (ix2, iy2), 255, -1)
    return mask


def build_wire_field_masks(
    H: int,
    W: int,
    wires: Sequence[WireSeg],
    symbols: Sequence[PlacedSymbol],
    jc_anns: Sequence[Annotation],
    base_stroke: int,
    *,
    non_wire_outline: Optional[np.ndarray] = None,
    hollow_post_discs: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> Dict[str, np.ndarray]:
    """Build exact 6-channel wire-field GT masks
    `(wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline)` plus `comp_body_mask`
    directly from clean vector electrical wires, topological intersections & non-wire outlines.
    """
    masks_6ch = np.zeros((6, H, W), dtype=np.uint8)

    # Channels 0, 1, 2: electrical wires only (never dotted boxes, borders, text, or distractors!)
    for w in wires:
        if w.length < 1.5:
            continue
        ch_idx = w.wire_channel
        p1 = (int(round(w.x1)), int(round(w.y1)))
        p2 = (int(round(w.x2)), int(round(w.y2)))
        cv2.line(masks_6ch[ch_idx], p1, p2, 255, max(1, int(round(w.thickness))), cv2.LINE_8)

    # Clear white hollow interiors of terminal posts so no wire mask floats inside blank white circles
    if hollow_post_discs:
        for hx, hy, hr in hollow_post_discs:
            ir = max(1, int(round(hr)))
            for ch_idx in range(3):
                cv2.circle(masks_6ch[ch_idx], (int(round(hx)), int(round(hy))), ir, 0, -1, cv2.LINE_8)

    # Channels 3 & 4: solid discs of radius `max(4, round(2.5 * base_stroke))`, strictly disjoint!
    disc_r = max(4, int(round(2.5 * float(base_stroke))))
    junc_pts: List[Tuple[float, float]] = []
    cross_pts: List[Tuple[float, float]] = []
    for a in jc_anns:
        if not a.keypoints or a.keypoints[0][2] != KPT_VIS_VISIBLE:
            continue
        kx, ky = float(a.keypoints[0][0]), float(a.keypoints[0][1])
        if a.class_id == JUNCTION_CLASS_ID:
            junc_pts.append((kx, ky))
        elif a.class_id == CROSSING_CLASS_ID:
            cross_pts.append((kx, ky))

    for jx, jy in junc_pts:
        d_opp = min((math.hypot(jx - cx, jy - cy) for cx, cy in cross_pts), default=1e9)
        r_eff = disc_r if d_opp > (2.0 * disc_r + 1.5) else max(2, min(disc_r, int(math.floor(0.5 * d_opp)) - 1))
        cv2.circle(masks_6ch[3], (int(round(jx)), int(round(jy))), r_eff, 255, -1, cv2.LINE_8)

    for cx, cy in cross_pts:
        d_opp = min((math.hypot(cx - jx, cy - jy) for jx, jy in junc_pts), default=1e9)
        r_eff = disc_r if d_opp > (2.0 * disc_r + 1.5) else max(2, min(disc_r, int(math.floor(0.5 * d_opp)) - 1))
        cv2.circle(masks_6ch[4], (int(round(cx)), int(round(cy))), r_eff, 255, -1, cv2.LINE_8)

    # Channel 5: pixel-exact non-wire outlines (dash-dot dividers, shield boxes, dotted outlines,
    # mechanical ganging lines, heavy PCB divider frames, decorative/voltage callout boxes)
    if non_wire_outline is not None:
        if non_wire_outline.shape != (H, W):
            raise ValueError(f"non_wire_outline shape {non_wire_outline.shape} != {(H, W)}")
        masks_6ch[5] = np.where(non_wire_outline > 127, 255, 0).astype(np.uint8)

    comp_body_mask = build_comp_body_mask(H, W, symbols)
    return pack_wire_masks(masks_6ch, comp_body_mask)


def warp_wire_masks_affine(
    wire_masks: Dict[str, np.ndarray],
    M: np.ndarray,
    dsize: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    """Apply an exact affine transform `M` to all 6 wire-field channels & `comp_body_mask` using
    nearest-neighbor sampling (automatically swapping `wire_H <-> wire_V` on 90°/270° rotations
    while preserving `wire_diag`, `junction`, `crossing`, and `non_wire_outline`).
    """
    src6 = wire_masks["masks"]
    out_w, out_h = int(dsize[0]), int(dsize[1])
    dst6 = np.zeros((6, out_h, out_w), dtype=np.uint8)
    for ch in range(6):
        dst6[ch] = cv2.warpAffine(
            src6[ch],
            M,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    # Swap wire_H <-> wire_V whenever the linear part is closer to ±90° than 0°/180°
    if abs(float(M[0, 1])) > abs(float(M[0, 0])):
        h_copy = dst6[0].copy()
        dst6[0] = dst6[1]
        dst6[1] = h_copy
    dst_cb = cv2.warpAffine(
        wire_masks["comp_body_mask"],
        M,
        (out_w, out_h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return pack_wire_masks(dst6, dst_cb)


def crop_wire_masks(
    wire_masks: Dict[str, np.ndarray],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> Dict[str, np.ndarray]:
    """Crop all 6 wire-field channels & `comp_body_mask` to `[y0:y1, x0:x1]`."""
    dst6 = wire_masks["masks"][:, y0:y1, x0:x1].copy()
    dst_cb = wire_masks["comp_body_mask"][y0:y1, x0:x1].copy()
    return pack_wire_masks(dst6, dst_cb)


def resize_wire_masks(
    wire_masks: Dict[str, np.ndarray],
    dsize: Tuple[int, int],
) -> Dict[str, np.ndarray]:
    """Resize all 6 wire-field channels & `comp_body_mask` to `(out_w, out_h)` via nearest-neighbor."""
    src6 = wire_masks["masks"]
    out_w, out_h = int(dsize[0]), int(dsize[1])
    dst6 = np.zeros((6, out_h, out_w), dtype=np.uint8)
    for ch in range(6):
        dst6[ch] = cv2.resize(src6[ch], (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    dst_cb = cv2.resize(wire_masks["comp_body_mask"], (out_w, out_h), interpolation=cv2.INTER_NEAREST)
    return pack_wire_masks(dst6, dst_cb)


def rotate_wire_masks_90(
    wire_masks: Dict[str, np.ndarray],
    k: int,
) -> Dict[str, np.ndarray]:
    """Rotate all 6 wire-field masks & `comp_body_mask` by `90 * k` degrees CCW (`np.rot90`),
    swapping `wire_H <-> wire_V` whenever `k % 2 == 1` (90° or 270°) while preserving
    `wire_diag`, `junction`, `crossing`, and `non_wire_outline`.
    """
    k_mod = int(k) % 4
    src6 = wire_masks["masks"]
    src_cb = wire_masks["comp_body_mask"]
    if k_mod == 0:
        return pack_wire_masks(src6.copy(), src_cb.copy())
    rot_planes = [np.ascontiguousarray(np.rot90(src6[c], k=k_mod)) for c in range(6)]
    if k_mod in (1, 3):
        rot_planes[0], rot_planes[1] = rot_planes[1], rot_planes[0]
    dst6 = np.stack(rot_planes, axis=0)
    dst_cb = np.ascontiguousarray(np.rot90(src_cb, k=k_mod))
    return pack_wire_masks(dst6, dst_cb)


def rotate_sample_90(
    img: np.ndarray,
    anns: List[Annotation],
    wire_masks: Optional[Dict[str, np.ndarray]],
    k: int,
) -> Tuple[np.ndarray, List[Annotation], Optional[Dict[str, np.ndarray]]]:
    """Exact 90° CCW (`k` times) rotation of `(img, anns, wire_masks)` keeping pixel alignment
    and swapping `wire_H <-> wire_V` on odd `k`."""
    k_mod = int(k) % 4
    if k_mod == 0:
        out_wm = rotate_wire_masks_90(wire_masks, 0) if wire_masks is not None else None
        return img.copy(), list(anns), out_wm
    H, W = img.shape[:2]
    out_img = np.ascontiguousarray(np.rot90(img, k=k_mod))

    def _rot_pt(x: float, y: float) -> Tuple[float, float]:
        if k_mod == 1:
            return (y, float(W - 1) - x)
        if k_mod == 2:
            return (float(W - 1) - x, float(H - 1) - y)
        return (float(H - 1) - y, x)

    out_anns: List[Annotation] = []
    for a in anns:
        c_pts = [_rot_pt(a.x1, a.y1), _rot_pt(a.x2, a.y1), _rot_pt(a.x2, a.y2), _rot_pt(a.x1, a.y2)]
        xs_c = [p[0] for p in c_pts]
        ys_c = [p[1] for p in c_pts]
        nkps: List[Tuple[float, float, int]] = []
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE:
                rx, ry = _rot_pt(kx, ky)
                nkps.append((rx, ry, kv))
            else:
                nkps.append((0.0, 0.0, KPT_VIS_UNUSED))
        out_anns.append(Annotation(a.class_id, min(xs_c), min(ys_c), max(xs_c), max(ys_c), nkps))
    out_wm = rotate_wire_masks_90(wire_masks, k_mod) if wire_masks is not None else None
    return out_img, out_anns, out_wm


# ---------------------------------------------------------------------------
# Realistic Connected Manhattan Circuit Scene Generator
# ---------------------------------------------------------------------------

def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 10.0) -> bool:
    return not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3])


def _segment_hits_box(x1: float, y1: float, x2: float, y2: float, box: Tuple[float, float, float, float], margin: float = -2.0) -> bool:
    bx1, by1, bx2, by2 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
    sx1, sx2 = min(x1, x2), max(x1, x2)
    sy1, sy2 = min(y1, y2), max(y1, y2)
    return not (sx2 < bx1 or sx1 > bx2 or sy2 < by1 or sy1 > by2)


def generate_scene(
    seed: int,
    archetype: Optional[str] = None,
    *,
    return_wire_masks: bool = False,
):
    """Generate one complete synthetic schematic tile + exact YOLO-pose annotations.

    When `return_wire_masks=True`, returns `(img, anns, wire_masks)` where `wire_masks`
    holds exact aligned uint8 `{0, 255}` masks: `masks` `(6, H, W)` plus named views
    `wire_H`, `wire_V`, `wire_diag`, `junction`, `crossing`, `non_wire_outline`,
    and `comp_body_mask` `(H, W)`.
    """
    rng = random.Random(seed)

    if archetype is None:
        archetype = rng.choices(["pioneer", "classic_gif", "mixed_dense"], weights=[0.55, 0.25, 0.20])[0]

    # Realistic canvas dimensions matching Pioneer hi-res tiles AND GIFs
    if archetype == "yamaha":
        W = rng.choice([896, 960, 1024, 1088])
        H = rng.choice([832, 896, 960, 1024])
        base_stroke = rng.choices([2, 3], weights=[0.65, 0.35])[0]
        bus_stroke = rng.choice([3, 4, 5])
        bg_val = rng.randint(248, 255)
        ink_val = rng.randint(0, 18)
    elif archetype == "partial_board":
        W = rng.choice([768, 832, 896, 960, 1024])
        H = rng.choice([640, 704, 768, 832, 896])
        base_stroke = rng.choices([2, 3], weights=[0.55, 0.45])[0]
        bus_stroke = rng.choice([4, 5, 6])
        bg_val = rng.randint(245, 255)
        ink_val = rng.randint(0, 18)
    elif archetype == "pioneer":
        W = rng.choice([704, 768, 832, 896, 960])
        H = rng.choice([576, 640, 704, 768, 832, 896])
        base_stroke = rng.choices([2, 3], weights=[0.55, 0.45])[0]
        bus_stroke = rng.choice([5, 6, 7, 8])
        bg_val = rng.randint(245, 255)
        ink_val = rng.randint(0, 18)
    elif archetype == "classic_gif":
        W = rng.choice([576, 640, 704, 768])
        H = rng.choice([416, 448, 512, 576])
        base_stroke = rng.choices([1, 2], weights=[0.45, 0.55])[0]
        bus_stroke = rng.choice([2, 3])
        bg_val = rng.randint(250, 255)
        ink_val = rng.randint(0, 14)
    else:
        W = rng.choice([640, 768, 832, 896, 960])
        H = rng.choice([640, 704, 768, 832, 928])
        base_stroke = rng.choices([2, 3], weights=[0.60, 0.40])[0]
        bus_stroke = rng.choice([4, 5, 6, 7])
        bg_val = rng.randint(244, 255)
        ink_val = rng.randint(0, 20)

    # Balanced ~56% outline-positive / ~44% pure hard-negative scenes (identical RNG regardless of `return_wire_masks`!)
    has_outlines = rng.random() < 0.56
    outline_mask: Optional[np.ndarray] = np.zeros((H, W), dtype=np.uint8) if return_wire_masks else None
    hollow_post_discs: List[Tuple[float, float, float]] = []

    # Slight warm cream paper tint (authentic on vintage Yamaha/Pioneer scans)
    if archetype == "yamaha" and rng.random() < 0.72:
        img = np.full((H, W, 3), (bg_val - rng.randint(6, 14), bg_val - rng.randint(1, 5), bg_val), dtype=np.uint8)
    elif rng.random() < 0.25:
        img = np.full((H, W, 3), (bg_val - 6, bg_val - 2, bg_val), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), bg_val, dtype=np.uint8)
    ink = (ink_val, ink_val, ink_val)

    # Layer 0: Pioneer halftone stipple dot bands (underneath everything — pure stipple dots only!)
    if (archetype == "pioneer" and rng.random() < 0.85) or (archetype == "mixed_dense" and rng.random() < 0.65):
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    # Build a randomized non-uniform Manhattan routing grid
    margin_l = rng.randint(62, 92)
    margin_r = rng.randint(58, 86)
    margin_t = rng.randint(54, 82)
    margin_b = rng.randint(76, 106)

    n_cols = rng.randint(6, 8 if W >= 832 else 7)
    n_rows = rng.randint(5, 7 if H >= 704 else 6)
    xs = [margin_l + (W - margin_l - margin_r) * i / (n_cols - 1) + rng.uniform(-10, 10) for i in range(n_cols)]
    ys = [margin_t + (H - margin_t - margin_b) * j / (n_rows - 1) + rng.uniform(-8, 8) for j in range(n_rows)]
    xs[0] = max(50.0, xs[0])
    xs[-1] = min(W - 50.0, xs[-1])
    ys[0] = max(48.0, ys[0])
    ys[-1] = min(H - 68.0, ys[-1])
    xs = sorted(xs)
    ys = sorted(ys)

    wires: List[WireSeg] = []
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []

    def _box_hits_any_wire(x1, y1, x2, y2, pad=2.0) -> bool:
        box = (x1, y1, x2, y2)
        for w in wires:
            if _segment_hits_box(w.x1, w.y1, w.x2, w.y2, box, margin=pad):
                return True
        return False

    def _can_place(x1, y1, x2, y2, pad=14.0, allow_edge_clip=False, check_wires=False) -> bool:
        if not allow_edge_clip:
            if x1 < 26 or y1 < 26 or x2 > W - 26 or y2 > H - 36:
                return False
        else:
            if y1 < 26 or y2 > H - 36:
                return False
        for b in occupied_boxes:
            if _boxes_overlap((x1, y1, x2, y2), b, pad=pad):
                return False
        if check_wires and _box_hits_any_wire(x1, y1, x2, y2, pad=2.0):
            return False
        return True

    def _add_wire(x1, y1, x2, y2, thickness=base_stroke, color=None):
        c = ink if color is None else color
        if math.hypot(x2 - x1, y2 - y1) < 1.5:
            return
        wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(thickness), c))

    # Draw power/ground bus rails first (cleanly terminated at corners OR continuing all the way to canvas edge!)
    has_top_bus = rng.random() < 0.78
    has_bot_bus = rng.random() < 0.88
    has_left_bus = (archetype != "classic_gif") and rng.random() < 0.45
    top_thick = bus_stroke if (has_top_bus and rng.random() < 0.48) else base_stroke
    bot_thick = bus_stroke if has_bot_bus else base_stroke

    if has_top_bus:
        tx0 = 0.0 if rng.random() < 0.35 else xs[0]
        tx1 = float(W) if rng.random() < 0.35 else xs[-1]
        _add_wire(tx0, ys[0], tx1, ys[0], thickness=top_thick)
    if has_bot_bus:
        bx0 = 0.0 if rng.random() < 0.40 else xs[0]
        bx1 = float(W) if rng.random() < 0.40 else xs[-1]
        _add_wire(bx0, ys[-1], bx1, ys[-1], thickness=bot_thick)
    if has_left_bus:
        ly0 = 0.0 if rng.random() < 0.35 else ys[0]
        ly1 = float(H) if rng.random() < 0.35 else ys[-1]
        _add_wire(xs[0], ly0, xs[0], ly1, thickness=bus_stroke)

    # Track which grid cells/edges are used
    used_h_edges = set()  # (col_i, row_j)
    used_v_edges = set()  # (col_i, row_j)
    if has_top_bus:
        for i in range(n_cols - 1):
            used_h_edges.add((i, 0))
    if has_bot_bus:
        for i in range(n_cols - 1):
            used_h_edges.add((i, n_rows - 1))
    if has_left_bus:
        for j in range(n_rows - 1):
            used_v_edges.add((0, j))

    # --- STEP A: Place 3..5 active/large multi-pin anchors (boosted wide DIP IC coverage!) ---
    if archetype == "yamaha":
        # Boost PNP, IC, OpAmp, Transformer & Crystal in Yamaha synthetic tiles to balance real-tile skew!
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights = [0.16, 0.25, 0.05, 0.03, 0.03, 0.03, 0.14, 0.16, 0.09, 0.06]
        n_anchors = rng.randint(4, 6)
    elif archetype == "mixed_dense":
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "voltage", "crystal"]
        anchor_weights = [0.08, 0.08, 0.09, 0.10, 0.10, 0.10, 0.11, 0.17, 0.07, 0.04, 0.06]
        n_anchors = rng.randint(4, 5)
    elif archetype == "partial_board":
        anchor_pool = ["npn", "pnp", "njf", "nmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights = [0.20, 0.18, 0.09, 0.08, 0.14, 0.14, 0.11, 0.06]
        n_anchors = rng.randint(2, 4)
    elif archetype == "pioneer":
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights = [0.15, 0.13, 0.09, 0.08, 0.07, 0.07, 0.10, 0.19, 0.06, 0.06]
        n_anchors = rng.randint(3, 5)
    else:
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "voltage", "crystal"]
        anchor_weights = [0.11, 0.09, 0.09, 0.08, 0.08, 0.08, 0.12, 0.17, 0.07, 0.05, 0.06]
        n_anchors = rng.randint(3, 4)

    chosen_anchors = rng.choices(anchor_pool, weights=anchor_weights, k=n_anchors)
    # Place `ic` first so wide 14/16/18/20-pin DIP ICs get prime centered room before smaller parts!
    chosen_anchors.sort(key=lambda a: 0 if a == "ic" else (1 if a == "opamp" else 2))
    # Limit to at most 1 giant IC/opamp per tile (except ~15% dual-opamp tiles like TA7136P x2!)
    seen_big = False
    filtered_anchors = []
    for a in chosen_anchors:
        if a in ("ic", "opamp"):
            if seen_big:
                if a == "opamp" and rng.random() < 0.25:
                    filtered_anchors.append(a)
                    continue
                a = rng.choice(["npn", "pnp", "njf", "nmos", "transformer"])
            else:
                seen_big = True
        filtered_anchors.append(a)

    # Try placing each anchor on interior grid coordinates (or edge-clipped for IC!)
    interior_spots = [(xs[i], ys[j]) for i in range(1, n_cols - 1) for j in range(1, n_rows - 1)]
    rng.shuffle(interior_spots)

    for anchor_type in filtered_anchors:
        placed = False
        # Center-first placement for wide DIP ICs so full 310..640px horizontal ICs fit cleanly with surrounding circuitry!
        if anchor_type == "ic":
            acx = W * rng.uniform(0.42, 0.58)
            acy = H * rng.uniform(0.36, 0.64)
            if _can_place(acx - 240, acy - 78, acx + 240, acy + 78, pad=12.0, allow_edge_clip=False):
                sym = render_ic(img, acx, acy, archetype, base_stroke, ink, rng)
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                placed = True

        if not placed:
            for (acx, acy) in interior_spots:
                # Estimate footprint before rendering
                if anchor_type == "ic":
                    fw, fh = 125, 76
                elif anchor_type == "opamp":
                    fw, fh = 100, 82
                elif anchor_type == "transformer":
                    fw, fh = 96, 92
                else:
                    fw, fh = 48, 48
                if not _can_place(acx - fw, acy - fh, acx + fw, acy + fh, pad=18.0):
                    continue
                if anchor_type == "transformer":
                    x_syms, x_wires, asm_box = render_transformer_assembly(
                        img, acx, acy, rng.choice(["V", "H"]), archetype, base_stroke, ink, rng,
                        shield_box=(None if has_outlines else False),
                        outline_mask=outline_mask,
                    )
                    symbols.extend(x_syms)
                    wires.extend(x_wires)
                    occupied_boxes.append(asm_box)
                    for xs_ in x_syms:
                        occupied_boxes.append((xs_.x1, xs_.y1, xs_.x2, xs_.y2))
                    placed = True
                    break
                if anchor_type == "npn":
                    sym = render_bjt(img, acx, acy, False, archetype, base_stroke, ink, rng)
                elif anchor_type == "pnp":
                    sym = render_bjt(img, acx, acy, True, archetype, base_stroke, ink, rng)
                elif anchor_type == "njf":
                    sym = render_jfet(img, acx, acy, False, archetype, base_stroke, ink, rng)
                elif anchor_type == "pjf":
                    sym = render_jfet(img, acx, acy, True, archetype, base_stroke, ink, rng)
                elif anchor_type == "nmos":
                    sym = render_mosfet(img, acx, acy, False, archetype, base_stroke, ink, rng)
                elif anchor_type == "pmos":
                    sym = render_mosfet(img, acx, acy, True, archetype, base_stroke, ink, rng)
                elif anchor_type == "opamp":
                    sym = render_opamp(img, acx, acy, archetype, base_stroke, ink, rng)
                elif anchor_type == "ic":
                    sym = render_ic(img, acx, acy, archetype, base_stroke, ink, rng)
                elif anchor_type == "voltage":
                    sym = render_voltage(img, acx, acy, rng.choice(["V", "H"]), archetype, base_stroke, ink, rng)
                elif anchor_type == "crystal":
                    sym = render_crystal(img, acx, acy, archetype, base_stroke, ink, rng, terminals=3 if rng.random() < 0.65 else 2)
                else:
                    continue
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                placed = True
                break

    # Connect EVERY anchor pin cleanly to nearest grid track in its outward direction!
    def _route_pin_to_track(px: float, py: float, dx: float, dy: float):
        if px < 4 or px > W - 4 or py < 4 or py > H - 4:
            return
        if abs(dx) >= abs(dy):
            # Horizontal exit -> find nearest vertical grid track in direction dx
            cands = [x for x in xs if (x - px) * dx >= 14.0]
            tx = min(cands, key=lambda x: abs(x - px)) if cands else max(20.0, min(W - 20.0, px + dx * rng.uniform(28, 65)))
            # Stop short if another symbol is in the way
            for b in occupied_boxes:
                if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4):
                    continue
                if _segment_hits_box(px, py, tx, py, b, margin=2.0):
                    tx = (b[0] - 12.0) if dx > 0 else (b[2] + 12.0)
            if (tx - px) * dx >= 6.0:
                _add_wire(px, py, tx, py, thickness=base_stroke)
                # Optionally turn vertically toward nearest row track
                if rng.random() < 0.72:
                    ty = min(ys, key=lambda y: abs(y - py))
                    if abs(ty - py) >= 12.0 and not any(_segment_hits_box(tx, py, tx, ty, b, margin=1.0) for b in occupied_boxes):
                        _add_wire(tx, py, tx, ty, thickness=base_stroke)
        else:
            # Vertical exit -> find nearest horizontal grid track in direction dy
            cands = [y for y in ys if (y - py) * dy >= 14.0]
            ty = min(cands, key=lambda y: abs(y - py)) if cands else max(20.0, min(H - 20.0, py + dy * rng.uniform(28, 65)))
            for b in occupied_boxes:
                if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4):
                    continue
                if _segment_hits_box(px, py, px, ty, b, margin=2.0):
                    ty = (b[1] - 12.0) if dy > 0 else (b[3] + 12.0)
            if (ty - py) * dy >= 6.0:
                _add_wire(px, py, px, ty, thickness=base_stroke)
                if rng.random() < 0.65:
                    tx = min(xs, key=lambda x: abs(x - px))
                    if abs(tx - px) >= 12.0 and not any(_segment_hits_box(px, ty, tx, ty, b, margin=1.0) for b in occupied_boxes):
                        _add_wire(px, ty, tx, ty, thickness=base_stroke)

    for sym in symbols:
        for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
            _route_pin_to_track(px, py, dx, dy)
        for (px, py, (dx, dy)) in sym.extra_pins:
            _route_pin_to_track(px, py, dx, dy)

    # --- STEP B: Populate horizontal & vertical grid edges with 2-pin components + wires! ---
    if archetype == "yamaha":
        twopin_pool = ["res", "cap", "polcap", "ind", "diode", "zener", "voltage", "crystal"]
        twopin_weights = [0.29, 0.20, 0.15, 0.08, 0.08, 0.15, 0.02, 0.03]
    elif archetype == "pioneer":
        twopin_pool = ["res", "cap", "polcap", "ind", "diode", "zener", "voltage", "crystal"]
        twopin_weights = [0.32, 0.23, 0.15, 0.09, 0.08, 0.07, 0.03, 0.03]
    elif archetype == "classic_gif":
        twopin_pool = ["res", "cap", "polcap", "ind", "diode", "zener", "voltage", "crystal"]
        twopin_weights = [0.23, 0.16, 0.10, 0.29, 0.08, 0.06, 0.05, 0.03]
    else:
        twopin_pool = ["res", "cap", "polcap", "ind", "diode", "zener", "voltage", "crystal"]
        twopin_weights = [0.20, 0.17, 0.14, 0.13, 0.12, 0.12, 0.08, 0.04]

    def _place_twopin_on_edge(x1, y1, x2, y2, orient: str):
        span = math.hypot(x2 - x1, y2 - y1)
        if span < 56.0:
            if not any(_segment_hits_box(x1, y1, x2, y2, b, margin=1.0) for b in occupied_boxes):
                _add_wire(x1, y1, x2, y2, thickness=base_stroke)
            return
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if any(_segment_hits_box(x1, y1, x2, y2, b, margin=3.0) for b in occupied_boxes):
            return

        # 68% place a 2-pin component inline (never overlapping existing wires!), 32% plain wire!
        if rng.random() < 0.68:
            ctype = rng.choices(twopin_pool, weights=twopin_weights)[0]
            min_ind_span = 52.0 if archetype == "classic_gif" else 74.0
            if ctype == "ind" and span < min_ind_span:
                ctype = rng.choice(["res", "cap", "polcap", "diode", "zener"])
            if ctype == "voltage" and span < 74.0:
                ctype = rng.choice(["res", "cap", "zener"])

            fw, fh = (36, 20) if orient == "H" else (20, 36)
            if ctype == "ind":
                if archetype == "classic_gif":
                    fw, fh = (32, 16) if orient == "H" else (16, 32)
                else:
                    fw, fh = (44, 24) if orient == "H" else (24, 44)
            elif ctype == "voltage":
                fw, fh = (34, 30) if orient == "H" else (30, 34)

            if _can_place(mx - fw, my - fh, mx + fw, my + fh, pad=8.0, check_wires=True):
                c_ink = (0, 0, 220) if (archetype == "classic_gif" and rng.random() < 0.06) else ink
                if ctype == "res":
                    sym = render_res(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
                elif ctype == "cap":
                    # ~28% chance on long spans: place 2 inline series capacitors (hard negative for dashed-line patterns!)
                    if span >= 104.0 and rng.random() < 0.28:
                        off = rng.uniform(22.0, 28.0)
                        c1 = (mx - off, my) if orient == "H" else (mx, my - off)
                        c2 = (mx + off, my) if orient == "H" else (mx, my + off)
                        if _can_place(min(c1[0], c2[0]) - 22, min(c1[1], c2[1]) - 22, max(c1[0], c2[0]) + 22, max(c1[1], c2[1]) + 22, pad=6.0, check_wires=True):
                            s1 = render_cap(img, c1[0], c1[1], orient, archetype, base_stroke, c_ink, rng, variant="thick")
                            s2 = render_cap(img, c2[0], c2[1], orient, archetype, base_stroke, c_ink, rng, variant="thick")
                            symbols.extend([s1, s2])
                            occupied_boxes.append((s1.x1, s1.y1, s1.x2, s1.y2))
                            occupied_boxes.append((s2.x1, s2.y1, s2.x2, s2.y2))
                            if orient == "H":
                                s1_lo, s1_hi = (s1.pins[0], s1.pins[1]) if s1.pins[0][0] <= s1.pins[1][0] else (s1.pins[1], s1.pins[0])
                                s2_lo, s2_hi = (s2.pins[0], s2.pins[1]) if s2.pins[0][0] <= s2.pins[1][0] else (s2.pins[1], s2.pins[0])
                                _add_wire(min(x1, x2), my, s1_lo[0], s1_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s2_hi[0], s2_hi[1], max(x1, x2), my, thickness=base_stroke, color=c_ink)
                            else:
                                s1_lo, s1_hi = (s1.pins[0], s1.pins[1]) if s1.pins[0][1] <= s1.pins[1][1] else (s1.pins[1], s1.pins[0])
                                s2_lo, s2_hi = (s2.pins[0], s2.pins[1]) if s2.pins[0][1] <= s2.pins[1][1] else (s2.pins[1], s2.pins[0])
                                _add_wire(mx, min(y1, y2), s1_lo[0], s1_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s2_hi[0], s2_hi[1], mx, max(y1, y2), thickness=base_stroke, color=c_ink)
                            return
                    sym = render_cap(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
                elif ctype == "polcap":
                    sym = render_polcap(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
                elif ctype == "ind":
                    sym = render_ind(
                        img,
                        mx,
                        my,
                        orient,
                        archetype,
                        base_stroke,
                        c_ink,
                        rng,
                        lead_style="axial",
                        max_span=max(40.0, span - 22.0),
                    )
                elif ctype == "diode":
                    # ~22% chance on long spans: place 2 stacked series bias diodes (like D3+D5 in tile_11!) so model never merges them into a resistor!
                    if span >= 108.0 and rng.random() < 0.22:
                        off = rng.uniform(21.0, 27.0)
                        c1 = (mx - off, my) if orient == "H" else (mx, my - off)
                        c2 = (mx + off, my) if orient == "H" else (mx, my + off)
                        if _can_place(min(c1[0], c2[0]) - 22, min(c1[1], c2[1]) - 22, max(c1[0], c2[0]) + 22, max(c1[1], c2[1]) + 22, pad=6.0, check_wires=True):
                            s1 = render_diode_or_zener(img, c1[0], c1[1], orient, False, archetype, base_stroke, c_ink, rng)
                            s2 = render_diode_or_zener(img, c2[0], c2[1], orient, False, archetype, base_stroke, c_ink, rng)
                            symbols.extend([s1, s2])
                            occupied_boxes.append((s1.x1, s1.y1, s1.x2, s1.y2))
                            occupied_boxes.append((s2.x1, s2.y1, s2.x2, s2.y2))
                            if orient == "H":
                                s1_lo, s1_hi = (s1.pins[0], s1.pins[1]) if s1.pins[0][0] <= s1.pins[1][0] else (s1.pins[1], s1.pins[0])
                                s2_lo, s2_hi = (s2.pins[0], s2.pins[1]) if s2.pins[0][0] <= s2.pins[1][0] else (s2.pins[1], s2.pins[0])
                                _add_wire(min(x1, x2), my, s1_lo[0], s1_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s2_hi[0], s2_hi[1], max(x1, x2), my, thickness=base_stroke, color=c_ink)
                            else:
                                s1_lo, s1_hi = (s1.pins[0], s1.pins[1]) if s1.pins[0][1] <= s1.pins[1][1] else (s1.pins[1], s1.pins[0])
                                s2_lo, s2_hi = (s2.pins[0], s2.pins[1]) if s2.pins[0][1] <= s2.pins[1][1] else (s2.pins[1], s2.pins[0])
                                _add_wire(mx, min(y1, y2), s1_lo[0], s1_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1], thickness=base_stroke, color=c_ink)
                                _add_wire(s2_hi[0], s2_hi[1], mx, max(y1, y2), thickness=base_stroke, color=c_ink)
                            return
                    sym = render_diode_or_zener(img, mx, my, orient, False, archetype, base_stroke, c_ink, rng)
                elif ctype == "zener":
                    sym = render_diode_or_zener(img, mx, my, orient, True, archetype, base_stroke, c_ink, rng)
                elif ctype == "crystal":
                    rot_c = rng.choice([90, 270]) if orient == "H" else rng.choice([0, 180])
                    sym = render_crystal(img, mx, my, archetype, base_stroke, c_ink, rng, terminals=2, rot_deg=rot_c)
                else:
                    sym = render_voltage(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))

                p0, p1 = sym.pins[0], sym.pins[1]
                if orient == "H":
                    p_lo, p_hi = (p0, p1) if p0[0] <= p1[0] else (p1, p0)
                    _add_wire(min(x1, x2), my, p_lo[0], p_lo[1], thickness=base_stroke, color=c_ink)
                    _add_wire(p_hi[0], p_hi[1], max(x1, x2), my, thickness=base_stroke, color=c_ink)
                else:
                    p_lo, p_hi = (p0, p1) if p0[1] <= p1[1] else (p1, p0)
                    _add_wire(mx, min(y1, y2), p_lo[0], p_lo[1], thickness=base_stroke, color=c_ink)
                    _add_wire(p_hi[0], p_hi[1], mx, max(y1, y2), thickness=base_stroke, color=c_ink)

                for (epx, epy, (edx, edy)) in sym.extra_pins:
                    _route_pin_to_track(epx, epy, edx, edy)
                # Route any middle taps (tap1, tap2) on 3-pin / 4-pin tapped inductors!
                if sym.comp_type == "ind" and len(sym.pins) > 2:
                    for (tpx, tpy), (tdx, tdy) in zip(sym.pins[2:], sym.pin_dirs[2:]):
                        _route_pin_to_track(tpx, tpy, tdx, tdy)
                return

        _add_wire(x1, y1, x2, y2, thickness=base_stroke)

    # Candidate grid edges shuffled for organic density
    h_edges = [(i, j) for i in range(n_cols - 1) for j in range(n_rows) if (i, j) not in used_h_edges]
    v_edges = [(i, j) for i in range(n_cols) for j in range(n_rows - 1) if (i, j) not in used_v_edges]
    rng.shuffle(h_edges)
    rng.shuffle(v_edges)

    for (i, j) in h_edges[: int(len(h_edges) * rng.uniform(0.58, 0.82))]:
        _place_twopin_on_edge(xs[i], ys[j], xs[i + 1], ys[j], "H")
    for (i, j) in v_edges[: int(len(v_edges) * rng.uniform(0.62, 0.86))]:
        _place_twopin_on_edge(xs[i], ys[j], xs[i], ys[j + 1], "V")

    # --- STEP C: Place Ground symbols (aligned 3-6 GND row hard negative!) + Near-border BJT + Antennas ---
    placed_gnd_row: List[PlacedSymbol] = []
    if rng.random() < 0.82:
        gnd_rail_y = ys[-1] if has_bot_bus else ys[-1]
        if not has_bot_bus:
            _add_wire(xs[0], gnd_rail_y, xs[-1], gnd_rail_y, thickness=base_stroke)
        placed_gnd_row = place_aligned_gnd_row(
            img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng,
            y_rail=gnd_rail_y, x_lo=xs[0] + 18.0, x_hi=xs[-1] - 18.0, count=rng.randint(3, 6),
        )
    if len(placed_gnd_row) < 3:
        n_gnds = rng.randint(3, 6) if archetype == "yamaha" else rng.randint(2, 4)
        gnd_cols = list(range(n_cols))
        rng.shuffle(gnd_cols)
        placed_gnds = len(placed_gnd_row)
        for ci in gnd_cols:
            if placed_gnds >= n_gnds:
                break
            gx = xs[ci] + rng.uniform(-14, 14)
            gy_rail = ys[-1] if (has_bot_bus and rng.random() < 0.72) else ys[rng.randint(1, n_rows - 1)]
            gy = gy_rail + rng.uniform(22, 32)
            if _can_place(gx - 22, gy - 15, gx + 22, gy + 19, pad=8.0, check_wires=True):
                sym = render_gnd(img, gx, gy, archetype, base_stroke, ink, rng)
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                _add_wire(sym.pins[0][0], gy_rail, sym.pins[0][0], sym.pins[0][1], thickness=base_stroke)
                placed_gnds += 1

    # Hard negative: vertical/horizontal BJT near tile border with edge-reaching C/E wires (`Q13` pattern!)
    bt_protected_boxes: List[Tuple[float, float, float, float]] = []
    if rng.random() < 0.85:
        bt_meta = place_near_border_transistor(img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng)
        if bt_meta is not None:
            for (wx1, wy1, wx2, wy2) in bt_meta["ce_wires"]:
                bt_protected_boxes.append((min(wx1, wx2) - 6.0, min(wy1, wy2) - 6.0, max(wx1, wx2) + 6.0, max(wy1, wy2) + 6.0))

    # Place 1..2 open-ended antennas (~55% of tiles, either sticking up from an interior/top rail or out left side!)
    ant_prob = 0.12 if archetype == "yamaha" else (0.72 if archetype == "mixed_dense" else 0.48)
    if rng.random() < ant_prob:
        placed_ant = False
        # Try above interior rails ys[1..2] or top rail ys[0] if sufficient headroom
        cand_rails = list(range(len(ys) - 1))
        rng.shuffle(cand_rails)
        for rj in cand_rails:
            ay_rail = ys[rj]
            ay = ay_rail - rng.uniform(28, 38)
            if ay < 36:
                continue
            cand_xs = list(xs)
            rng.shuffle(cand_xs)
            for ax_base in cand_xs:
                ax = ax_base + rng.uniform(-18, 18)
                if _can_place(ax - 24, ay - 26, ax + 24, ay + 22, pad=8.0, check_wires=True):
                    sym = render_antenna(img, ax, ay, "V", archetype, base_stroke, ink, rng)
                    symbols.append(sym)
                    occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                    # Connect antenna single pin cleanly straight down/sideways to rail
                    p0x, p0y = sym.pins[0]
                    dx, dy = sym.pin_dirs[0]
                    if abs(dy) >= abs(dx):
                        _add_wire(p0x, p0y, p0x, ay_rail, thickness=base_stroke)
                    else:
                        tx = min(xs, key=lambda x: abs(x - p0x))
                        _add_wire(p0x, p0y, tx, p0y, thickness=base_stroke)
                    placed_ant = True
                    break
            if placed_ant:
                break

    # --- STEP D: Add long feedback / cross-bus wires to create rich authentic crossings & T-junctions! ---
    n_long = rng.randint(6, 11) if archetype != "classic_gif" else rng.randint(4, 7)
    for _ in range(n_long):
        if rng.random() < 0.55:
            ly = rng.uniform(ys[0] + 16, ys[-1] - 16)
            c0 = rng.randint(0, max(0, n_cols - 3))
            c1 = rng.randint(c0 + 2, n_cols - 1)
            lx1 = 0.0 if (c0 == 0 and rng.random() < 0.35) else xs[c0]
            lx2 = float(W) if (c1 == n_cols - 1 and rng.random() < 0.35) else xs[c1]
            if not any(_segment_hits_box(lx1, ly, lx2, ly, b, margin=5.0) for b in occupied_boxes):
                wt = bus_stroke if (archetype != "classic_gif" and rng.random() < 0.28) else base_stroke
                _add_wire(lx1, ly, lx2, ly, thickness=wt)
        else:
            lx = rng.uniform(xs[0] + 16, xs[-1] - 16)
            r0 = rng.randint(0, max(0, n_rows - 3))
            r1 = rng.randint(r0 + 2, n_rows - 1)
            ly1 = 0.0 if (r0 == 0 and rng.random() < 0.35) else ys[r0]
            ly2 = float(H) if (r1 == n_rows - 1 and rng.random() < 0.35) else ys[r1]
            if not any(_segment_hits_box(lx, ly1, lx, ly2, b, margin=5.0) for b in occupied_boxes):
                wt = bus_stroke if (archetype != "classic_gif" and rng.random() < 0.28) else base_stroke
                _add_wire(lx, ly1, lx, ly2, thickness=wt)

    # --- STEP E: Draw ALL wires onto image (plus Yamaha translucent colored signal-rail overlays!) ---
    extra_crossings: List[Tuple[float, float, int]] = []
    if archetype == "yamaha":
        # Yamaha service manuals print translucent colored signal path stripes along wires + stage border boxes
        rail_palette = [
            (75, 75, 235),    # red/coral
            (150, 130, 240),  # pink
            (225, 140, 60),   # blue
            (90, 185, 85),    # green
            (195, 95, 180),   # purple
            (60, 165, 240),   # orange/yellow
        ]
        overlay = img.copy()
        drew_overlay = False
        chosen_rail_col = rng.choice(rail_palette)
        for w in wires:
            seg_len = math.hypot(w.x2 - w.x1, w.y2 - w.y1)
            if seg_len >= 70.0 and rng.random() < 0.36:
                rcol = chosen_rail_col if rng.random() < 0.65 else rng.choice(rail_palette)
                rw = rng.randint(7, 13)
                cv2.line(overlay, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), rcol, rw, cv2.LINE_AA)
                drew_overlay = True
        if drew_overlay:
            alpha = rng.uniform(0.32, 0.50)
            cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)
        # Colored stage enclosure frame line near one edge (~55% of Yamaha outline-positive tiles)
        if has_outlines and rng.random() < 0.55:
            fcol = rng.choice([(45, 50, 210), (185, 65, 170), (200, 95, 40), (60, 160, 60)])
            ft = rng.choice([3, 4])
            edge = rng.choice(["left", "right", "top", "bottom"])
            if edge in ("left", "right"):
                pref_x = rng.randint(14, 42) if edge == "left" else (W - rng.randint(14, 42))
                fx = _find_clear_coord(pref_x, 8, W - 8, True, 0.0, float(H - 1), wires, [], float(ft), margin=10.0, check_boxes=False)
                if fx is not None:
                    cv2.line(img, (fx, 0), (fx, H - 1), fcol, ft, cv2.LINE_AA)
                    if outline_mask is not None:
                        cv2.line(outline_mask, (fx, 0), (fx, H - 1), 255, ft, cv2.LINE_8)
            else:
                pref_y = rng.randint(14, 38) if edge == "top" else (H - rng.randint(14, 38))
                fy = _find_clear_coord(pref_y, 8, H - 8, False, 0.0, float(W - 1), wires, [], float(ft), margin=10.0, check_boxes=False)
                if fy is not None:
                    cv2.line(img, (0, fy), (W - 1, fy), fcol, ft, cv2.LINE_AA)
                    if outline_mask is not None:
                        cv2.line(outline_mask, (0, fy), (W - 1, fy), 255, ft, cv2.LINE_8)
        # Occasional unlabeled diagonal cross-coupled X wire pair (hard negative vs false opamp triangles!)
        if rng.random() < 0.25:
            for _ in range(8):
                xx = rng.randint(120, max(121, W - 260))
                yy = rng.randint(120, max(121, H - 240))
                xw, xh = rng.randint(100, 170), rng.randint(90, 150)
                if _can_place(xx, yy, xx + xw, yy + xh, pad=6.0):
                    _add_wire(xx, yy, xx + xw, yy + xh, thickness=base_stroke)
                    _add_wire(xx + xw, yy, xx, yy + xh, thickness=base_stroke)
                    extra_crossings.append((xx + 0.5 * xw, yy + 0.5 * xh, base_stroke))
                    occupied_boxes.append((float(xx), float(yy), float(xx + xw), float(yy + xh)))
                    break

    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    # Re-render component interiors/strokes cleanly? No need because wires don't cross occupied_boxes,
    # EXCEPT small wire endpoints touching pins which look natural!

    # --- STEP F: Draw PCB borders, RF/IF shield boxes, terminal posts, callouts & distractors ---
    exclusion_discs = draw_pcb_border_and_distractors(
        img,
        wires,
        occupied_boxes,
        archetype,
        ink,
        rng,
        outline_mask=outline_mask,
        allow_outlines=has_outlines,
        hollow_post_discs=hollow_post_discs,
        base_stroke=base_stroke,
        symbols=symbols,
        protected_boxes=bt_protected_boxes,
    )

    # Optional `T103`-style dashed RF shield box enclosing a placed crystal or standalone coil
    if has_outlines:
        scene_gnd_guards = [(s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0) for s in symbols if s.comp_type == "gnd"] + bt_protected_boxes
        shield_cands = [s for s in symbols if s.comp_type == "crystal"]
        if shield_cands and rng.random() < 0.55:
            csym = rng.choice(shield_cands)
            draw_rf_shield_box_around_box(
                img, (csym.x1, csym.y1, csym.x2, csym.y2), wires, ink, rng,
                pad=rng.uniform(10.0, 16.0), kind=rng.choice(["dashed", "dotted"]),
                open_box=(rng.random() < 0.25), outline_mask=outline_mask,
                strict_guard_boxes=scene_gnd_guards,
            )

    # --- STEP G: Exact intersection sweep -> draw solid junction dots + emit junction/crossing annotations! ---
    cross_prob = 0.72 if archetype == "mixed_dense" else 0.68
    jc_anns = resolve_intersections(
        img,
        wires,
        symbols,
        exclusion_discs,
        archetype,
        ink,
        rng,
        forced_crossing_prob=cross_prob,
        preset_crossings=extra_crossings or None,
    )

    # --- STEP H: Dense realistic component text labels (horizontal AND 90° vertical!) + voltage callouts ---
    text_boxes: List[Tuple[float, float, float, float]] = list(occupied_boxes)

    def _place_label_near(sym: PlacedSymbol, idx: int):
        if sym.comp_type in ("gnd",):
            return
        if sym.label_hint == "xfmr_secondary":
            return
        if sym.label_hint == "xfmr_primary":
            ref, val = random_component_label("transformer", idx, archetype, rng)
        else:
            ref, val = random_component_label(sym.comp_type, idx, archetype, rng)
        if not ref and not val:
            return
        if sym.comp_type == "ic":
            # ICs already have part number inside; add voltage readings near pins (like tile_05: 5.6V, 12.8V!)
            for (px, py) in sym.pins[:2]:
                if rng.random() < 0.55:
                    vtxt = rng.choice(["5.6V", "5.4V", "12.8V", "4.2V", "11.4V", "0V"])
                    draw_text_pil_or_cv(img, vtxt, int(px + 18), int(py - 8), size=14, bold=True, ink=ink, rng=rng, center=True)
            return

        cx = 0.5 * (sym.x1 + sym.x2)
        cy = 0.5 * (sym.y1 + sym.y2)
        if sym.label_hint == "varcap":
            # Authentic Pioneer RF trimmer labels: upright VC1 / TC1 / TC2 placed directly above top wire!
            vref = f"{rng.choice(['VC', 'TC'])}{rng.randint(1, 6)}"
            draw_text_pil_or_cv(img, vref, int(cx), max(14, int(sym.y1 - 14)), size=rng.randint(16, 20), bold=False, vertical=False, ink=ink, rng=rng, center=True)
            return
        if sym.comp_type == "crystal":
            fsize_c = rng.randint(14, 19)
            if val and rng.random() < 0.65:
                # Stacked 2-line refdes + frequency (authentic `Z101 / 10.7MM` style!)
                above = sym.y1 > 44
                y_l1 = max(14, int(sym.y1 - 28)) if above else min(H - 28, int(sym.y2 + 12))
                y_l2 = y_l1 + fsize_c + 2
                draw_text_pil_or_cv(img, ref, int(cx), y_l1, size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, int(cx), y_l2, size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
            else:
                draw_text_pil_or_cv(img, ref, int(cx), max(14, int(sym.y1 - 14)), size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
            return

        # Determine text orientation: Pioneer frequently rotates vertical component labels 90° CCW!
        is_vert_sym = sym.orient == "V" and sym.comp_type in ("res", "cap", "polcap", "ind", "diode", "zener")
        vert_text = is_vert_sym and (rng.random() < (0.72 if archetype == "pioneer" else 0.25))
        fsize = rng.randint(14, 19) if archetype == "pioneer" else rng.randint(12, 16)
        if sym.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            # RefDes near circle, bold part number slightly below/above (like Q13 / 2SC1312 in tile_01!)
            dy_off = (sym.y2 - cy) + 14 if rng.random() < 0.65 else -(cy - sym.y1) - 18
            draw_text_pil_or_cv(img, ref, int(cx), int(cy + dy_off), size=fsize, bold=False, ink=ink, rng=rng, center=True)
            if val and rng.random() < 0.72:
                draw_text_pil_or_cv(img, val, int(cx), int(cy + dy_off + (18 if dy_off > 0 else -18)), size=fsize + 3, bold=True, ink=ink, rng=rng, center=True)
            return

        # Standard 2-pin / transformer / opamp labels placed very close to symbol (clamped cleanly inside frame)
        if vert_text:
            lx_l = max(14, int(sym.x1 - 12))
            lx_r = min(W - 14, int(sym.x2 + 12))
            if rng.random() < 0.55 and val:
                draw_text_pil_or_cv(img, ref, lx_l, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, lx_r, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
            else:
                txt = f"{ref} {val}".strip()
                side_x = lx_l if rng.random() < 0.5 else lx_r
                draw_text_pil_or_cv(img, txt, side_x, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
        else:
            ly_t = max(14, int(sym.y1 - 12))
            ly_b = min(H - 14, int(sym.y2 + 12))
            if val and rng.random() < 0.55:
                draw_text_pil_or_cv(img, ref, int(cx), ly_t, size=fsize, bold=False, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, int(cx), ly_b, size=fsize, bold=False, ink=ink, rng=rng, center=True)
            else:
                txt = f"{ref} {val}".strip()
                side_y = ly_t if rng.random() < 0.5 else ly_b
                draw_text_pil_or_cv(img, txt, int(cx), side_y, size=fsize, bold=False, ink=ink, rng=rng, center=True)

    for idx, sym in enumerate(symbols):
        if rng.random() < 0.90:
            _place_label_near(sym, idx)

    # Add 2..4 bold node voltage callouts (like '12V', '1V', '-19.2V', '8.4V', '11.4V' with optional arrow!)
    if archetype in ("pioneer", "mixed_dense", "yamaha"):
        n_vcall = rng.randint(4, 8) if archetype == "yamaha" else rng.randint(2, 4)
        for _ in range(n_vcall):
            vx = rng.randint(55, W - 55)
            vy = rng.randint(45, H - 45)
            if not any(_boxes_overlap((vx - 26, vy - 12, vx + 26, vy + 12), b, pad=2) for b in text_boxes):
                if archetype == "yamaha":
                    vtxt = rng.choice(["0.1", "9.6", "10.7", "10.3", "38.7", "-38.5", "-2.9", "41.2", "3.0", "0", "0.6", "-0.5", "2.8", "13.2"])
                    v_ink = (40, 45, 215) if rng.random() < 0.85 else ink
                else:
                    vtxt = rng.choice(["12V", "1V", "11.4V", "-19.2V", "8.4V", "-18.5V", "5.6V", "-32V", "-48V", "14V", "21V", "2V"])
                    v_ink = ink
                draw_text_pil_or_cv(img, vtxt, vx, vy, size=rng.randint(15, 20), bold=True, ink=v_ink, rng=rng, center=True)
                if archetype != "yamaha" and rng.random() < 0.40:
                    # Small voltage callout pointer arrow (like 12V in tile_01!)
                    ax = vx + rng.choice([-24, 24])
                    ay = vy + rng.choice([-10, 10])
                    cv2.line(img, (vx, vy + 4), (ax, ay), ink, 2, cv2.LINE_AA)
                text_boxes.append((vx - 26, vy - 12, vx + 26, vy + 12))

    # Hard negative: hyphenated vintage labels (`CCT-IF-`, `R43-A`, `AF-AMP-1`, ...) — strictly `non_wire_outline == 0`!
    for _ in range(rng.randint(2, 3)):
        hx = rng.randint(55, max(56, W - 55))
        hy = rng.randint(40, max(41, H - 40))
        if not any(_boxes_overlap((hx - 34, hy - 12, hx + 34, hy + 12), b, pad=2) for b in text_boxes):
            htxt = rng.choice(_HYPHENATED_VINTAGE_LABELS)
            draw_text_pil_or_cv(img, htxt, hx, hy, size=rng.randint(13, 17), bold=(rng.random() < 0.35), ink=ink, rng=rng, center=True)
            text_boxes.append((hx - 34, hy - 12, hx + 34, hy + 12))

    # --- STEP I: Collect all annotations (components + ic_pins + junctions + crossings) ---
    anns: List[Annotation] = []
    for sym in symbols:
        cid = CLASS_TO_ID[sym.comp_type]
        kps: List[Tuple[float, float, int]] = []
        # Independent coil-winding contract: always allow up to 4 keypoints `(p0, p1, tap1, tap2)` for `ind`
        n_expected = 4 if sym.comp_type == "ind" else CLASS_PIN_COUNT[sym.comp_type]
        for k in range(NUM_KEYPOINTS):
            if k < n_expected and k < len(sym.pins):
                kps.append((float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE))
            else:
                kps.append((0.0, 0.0, KPT_VIS_UNUSED))
        anns.append(Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps))
        if sym.ic_pin_anns:
            anns.extend(sym.ic_pin_anns)
    anns.extend(jc_anns)

    # --- STEP J: Scan & Geometric Augmentations (exact bbox + keypoint + wire-mask transforms!) ---
    if return_wire_masks:
        wire_masks = build_wire_field_masks(
            H, W, wires, symbols, jc_anns, base_stroke,
            non_wire_outline=outline_mask,
            hollow_post_discs=hollow_post_discs,
        )
        img, anns, wire_masks = apply_scan_augmentations(img, anns, archetype, rng, wire_masks=wire_masks)
        return img, anns, wire_masks
    img, anns = apply_scan_augmentations(img, anns, archetype, rng)
    return img, anns


def apply_scan_augmentations(
    img: np.ndarray,
    anns: List[Annotation],
    archetype: str,
    rng: random.Random,
    *,
    wire_masks: Optional[Dict[str, np.ndarray]] = None,
):
    """Apply realistic vintage scan artifacts & exact geometric transforms to image + labels
    (and optionally 5-channel wire masks + `comp_body_mask` kept pixel-aligned!).
    """
    H, W = img.shape[:2]

    # 1) Mild ink bleed (erosion of bright bg = thicker ink) OR slight thinning (~18% each)
    r_morph = rng.random()
    if r_morph < 0.16:
        k = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, k, iterations=1)
    elif r_morph < 0.28:
        k = np.ones((2, 2), np.uint8)
        img = cv2.dilate(img, k, iterations=1)

    # 2) Faint scan fold crease (~15%)
    if rng.random() < 0.15:
        if rng.random() < 0.5:
            cx = rng.randint(W // 5, 4 * W // 5)
            cv2.line(img, (cx, 0), (cx + rng.randint(-6, 6), H), (210, 210, 210), rng.choice([1, 2]), cv2.LINE_AA)
        else:
            cy = rng.randint(H // 5, 4 * H // 5)
            cv2.line(img, (0, cy), (W, cy + rng.randint(-6, 6)), (210, 210, 210), rng.choice([1, 2]), cv2.LINE_AA)

    # 3) Slight ±2.0° affine skew/rotation (~45%), transforming ALL bboxes, keypoints & wire masks exactly!
    if rng.random() < 0.45:
        angle = rng.uniform(-2.0, 2.0)
        M = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), angle, 1.0)
        bg = int(np.median(img[0, :]))
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(bg, bg, bg))
        if wire_masks is not None:
            wire_masks = warp_wire_masks_affine(wire_masks, M, (W, H))

        new_anns: List[Annotation] = []
        for a in anns:
            corners = np.array([[a.x1, a.y1, 1.0], [a.x2, a.y1, 1.0], [a.x2, a.y2, 1.0], [a.x1, a.y2, 1.0]])
            tc = corners @ M.T
            nx1, ny1 = float(tc[:, 0].min()), float(tc[:, 1].min())
            nx2, ny2 = float(tc[:, 0].max()), float(tc[:, 1].max())
            # Slightly counter axis-aligned corner inflation from tiny rotation
            if abs(angle) > 0.4:
                bw0, bh0 = a.x2 - a.x1, a.y2 - a.y1
                cx0, cy0 = 0.5 * (nx1 + nx2), 0.5 * (ny1 + ny2)
                shrink = 1.0 - 0.012 * abs(angle)
                hw = max(bw0 * 0.5, 0.5 * (nx2 - nx1) * shrink)
                hh = max(bh0 * 0.5, 0.5 * (ny2 - ny1) * shrink)
                nx1, nx2 = cx0 - hw, cx0 + hw
                ny1, ny2 = cy0 - hh, cy0 + hh
            nkps = []
            for kx, ky, kv in a.keypoints:
                if kv == KPT_VIS_VISIBLE:
                    tkx = float(M[0, 0] * kx + M[0, 1] * ky + M[0, 2])
                    tky = float(M[1, 0] * kx + M[1, 1] * ky + M[1, 2])
                    nkps.append((tkx, tky, kv))
                else:
                    nkps.append((0.0, 0.0, KPT_VIS_UNUSED))
            new_anns.append(Annotation(a.class_id, nx1, ny1, nx2, ny2, nkps))
        anns = new_anns

    # 4) Occasional edge crop (~20%) so model handles border-clipped passives,
    #    while NEVER clipping any IC (15) or op-amp (14)!
    if rng.random() < 0.22:
        dx0 = rng.randint(0, int(W * 0.08))
        dy0 = rng.randint(0, int(H * 0.08))
        dx1 = W - rng.randint(0, int(W * 0.08))
        dy1 = H - rng.randint(0, int(H * 0.08))
        ic_pad = 18
        for a in anns:
            if a.class_id in (14, 15, IC_PIN_CLASS_ID, IND_CLASS_ID):
                dx0 = min(dx0, max(0, int(math.floor(a.x1)) - ic_pad))
                dy0 = min(dy0, max(0, int(math.floor(a.y1)) - ic_pad))
                dx1 = max(dx1, min(W, int(math.ceil(a.x2)) + ic_pad))
                dy1 = max(dy1, min(H, int(math.ceil(a.y2)) + ic_pad))
        if (dx1 - dx0) >= 480 and (dy1 - dy0) >= 420:
            img = img[dy0:dy1, dx0:dx1].copy()
            if wire_masks is not None:
                wire_masks = crop_wire_masks(wire_masks, dx0, dy0, dx1, dy1)
            shifted: List[Annotation] = []
            for a in anns:
                nkps = [
                    (kx - dx0, ky - dy0, kv) if kv == KPT_VIS_VISIBLE else (0.0, 0.0, KPT_VIS_UNUSED)
                    for (kx, ky, kv) in a.keypoints
                ]
                shifted.append(Annotation(a.class_id, a.x1 - dx0, a.y1 - dy0, a.x2 - dx0, a.y2 - dy0, nkps))
            anns = shifted
            H, W = img.shape[:2]

    # 5) Mild Gaussian blur / low-res overview downsample-upsample / paper grain / JPEG artifacts
    lowres_overview = (
        archetype in ("pioneer", "classic_gif", "mixed_dense")
        and rng.random() < (0.24 if archetype == "pioneer" else 0.18)
    )
    if lowres_overview:
        # Simulates upscaled low-res JPEG service manual overviews (e.g. 1024px -> 1850px)
        ds = rng.uniform(0.48, 0.65)
        small = cv2.resize(img, (max(64, int(round(W * ds))), max(64, int(round(H * ds)))), interpolation=cv2.INTER_AREA)
        ok_lr, enc_lr = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(52, 74)])
        if ok_lr:
            dec_lr = cv2.imdecode(enc_lr, cv2.IMREAD_COLOR)
            if dec_lr is not None:
                small = dec_lr
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.35:
        sigma = rng.uniform(0.35, 0.85)
        img = cv2.GaussianBlur(img, (3, 3), sigma)

    if rng.random() < 0.28:
        # Subtle paper grain / scanner noise
        noise_std = rng.uniform(3.0, 10.0)
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        noise = rng_np.normal(0.0, noise_std, size=(H, W, 1)).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.30:
        # Tiny sparse scanner dust specks (1px-2px)
        n_specks = rng.randint(15, 70)
        rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
        sxs = rng_np.integers(0, W, size=n_specks)
        sys_ = rng_np.integers(0, H, size=n_specks)
        img[sys_, sxs] = (20, 20, 20)

    if rng.random() < (0.62 if archetype == "yamaha" else 0.32):
        # Mild JPEG compression artifacts (matches Yamaha CR-620 JPEG scan texture)
        q = rng.randint(68, 88) if archetype == "yamaha" else rng.randint(68, 92)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                img = dec

    # 6) Clamp bboxes & keypoints cleanly to final (W, H) and filter truncated fragments
    final_anns: List[Annotation] = []
    for a in anns:
        orig_area = max(1.0, (a.x2 - a.x1) * (a.y2 - a.y1))
        cx1 = max(0.0, min(float(W), a.x1))
        cy1 = max(0.0, min(float(H), a.y1))
        cx2 = max(0.0, min(float(W), a.x2))
        cy2 = max(0.0, min(float(H), a.y2))
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw < 8.0 or ch < 8.0:
            continue
        if (cw * ch) / orig_area < 0.35:
            continue

        nkps: List[Tuple[float, float, int]] = []
        any_vis = False
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE and 0.0 <= kx <= float(W) and 0.0 <= ky <= float(H):
                nkps.append((kx, ky, KPT_VIS_VISIBLE))
                any_vis = True
            else:
                nkps.append((0.0, 0.0, KPT_VIS_UNUSED))
        # Drop junctions/crossings/ic_pins whose center fell outside frame
        if a.class_id in (JUNCTION_CLASS_ID, CROSSING_CLASS_ID, IC_PIN_CLASS_ID) and not any_vis:
            continue
        # Ensure `ind` windings always retain valid `(p0, p1)` endpoints and contiguous `(tap1, tap2)`
        if a.class_id == IND_CLASS_ID:
            if nkps[0][2] != KPT_VIS_VISIBLE or nkps[1][2] != KPT_VIS_VISIBLE:
                continue
            if nkps[2][2] == KPT_VIS_UNUSED and nkps[3][2] == KPT_VIS_VISIBLE:
                nkps[2] = nkps[3]
                nkps[3] = (0.0, 0.0, KPT_VIS_UNUSED)
        final_anns.append(Annotation(a.class_id, cx1, cy1, cx2, cy2, nkps))

    if wire_masks is not None:
        return img, final_anns, wire_masks
    return img, final_anns


# ---------------------------------------------------------------------------
# Dedicated Coil & Multi-Winding Transformer Specialist Tile Generator (Wave 2)
# ---------------------------------------------------------------------------

def generate_coil_specialist_sample(
    seed: int,
    archetype: Optional[str] = None,
    *,
    apply_augmentations: bool = True,
    return_wire_masks: bool = False,
):
    """Generate a clean, zero-poisoning, coil-dense synthetic schematic tile for Wave 2
    `training/datagen/build_symbol_pose.py` and `--coil-specialist` CLI training.

    Contains:
      - 1–2 multi-winding transformers / IF cans (2-winding & 3-winding, facing `R0<->R180`
        vertical and `R90<->R270` horizontal, iron/ferrite/tuning-slug/air cores, optional
        dashed shield box and labeled parallel tuning `cap`).
      - 3–5 standalone inductors covering all 4 rotations (`R0`, `R90`, `R180`, `R270`),
        all 4 styles (`semicircular`, `tight_scalloped`, `cursive`, `elongated_if`),
        3–7 loops, with ~42% 3-pin/4-pin tapped windings (both spine & bulge tap exits).
      - Clean contrast components (`res`, `cap`, `diode`, `zener`, `npn`, `pnp`, `njf`, `gnd`)
        on a connected Manhattan bus with exact `junction` + `crossing` annotations.
      - ZERO class 4 (`transformer`) boxes, ZERO unlabeled `cap_plus` marks, ZERO unlabeled
        border terminal pads!
      - When `return_wire_masks=True`, emits exact 6-channel masks `(6, H, W)` including
        Channel 5 (`non_wire_outline`) for transformer/coil shield boxes & module outlines.
    """
    rng = random.Random(seed)
    if archetype is None:
        archetype = rng.choices(["pioneer", "yamaha", "classic_gif", "mixed_dense"], weights=[0.42, 0.22, 0.16, 0.20])[0]

    W = rng.choice([832, 896, 960])
    H = rng.choice([768, 832, 896])
    base_stroke = rng.choices([2, 3], weights=[0.65, 0.35])[0] if archetype != "classic_gif" else rng.choices([1, 2], weights=[0.35, 0.65])[0]
    bus_stroke = max(base_stroke + 1, rng.choice([3, 4, 5]))
    bg_val = rng.randint(246, 255)
    ink_val = rng.randint(0, 18)

    # Balanced ~54% outline-positive / ~46% clean hard-negative coil tiles (identical RNG for return_wire_masks=False/True!)
    has_outlines = rng.random() < 0.54
    outline_mask: Optional[np.ndarray] = np.zeros((H, W), dtype=np.uint8) if return_wire_masks else None

    if archetype == "yamaha" and rng.random() < 0.65:
        img = np.full((H, W, 3), (bg_val - rng.randint(5, 12), bg_val - rng.randint(1, 4), bg_val), dtype=np.uint8)
    elif rng.random() < 0.25:
        img = np.full((H, W, 3), (bg_val - 5, bg_val - 2, bg_val), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), bg_val, dtype=np.uint8)
    ink = (ink_val, ink_val, ink_val)

    # Optional vintage halftone stipple bands behind circuit ink (pure dots only!)
    if (archetype == "pioneer" and rng.random() < 0.72) or (archetype == "mixed_dense" and rng.random() < 0.45):
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    # Manhattan routing tracks
    n_cols = 6
    n_rows = 5
    xs = sorted([68.0 + (W - 136.0) * i / (n_cols - 1) + rng.uniform(-8.0, 8.0) for i in range(n_cols)])
    ys = sorted([64.0 + (H - 136.0) * j / (n_rows - 1) + rng.uniform(-8.0, 8.0) for j in range(n_rows)])

    wires: List[WireSeg] = []
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []

    def _can_place(x1: float, y1: float, x2: float, y2: float, pad: float = 14.0) -> bool:
        if x1 < 30 or y1 < 30 or x2 > W - 30 or y2 > H - 40:
            return False
        for b in occupied_boxes:
            if _boxes_overlap((x1, y1, x2, y2), b, pad=pad):
                return False
        return True

    def _add_wire(x1: float, y1: float, x2: float, y2: float, thickness: int = base_stroke):
        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(thickness), ink))

    # Top & bottom power/ground bus rails
    _add_wire(xs[0], ys[0], xs[-1], ys[0], thickness=bus_stroke if rng.random() < 0.55 else base_stroke)
    _add_wire(xs[0], ys[-1], xs[-1], ys[-1], thickness=bus_stroke)

    # 1) Place 1-2 multi-winding transformers / IF cans cleanly spaced in opposite quadrants
    n_xfmrs = rng.choices([1, 2], weights=[0.30, 0.70])[0]
    quad_pairs = [
        [(W * rng.uniform(0.24, 0.30), H * rng.uniform(0.27, 0.36)), (W * rng.uniform(0.70, 0.77), H * rng.uniform(0.60, 0.70))],
        [(W * rng.uniform(0.24, 0.30), H * rng.uniform(0.60, 0.70)), (W * rng.uniform(0.70, 0.77), H * rng.uniform(0.27, 0.36))],
    ]
    xfmr_centers = rng.choice(quad_pairs)
    rng.shuffle(xfmr_centers)
    placed_xfmrs = 0
    drew_xfmr_shield = False
    for (xcx, xcy) in xfmr_centers:
        if placed_xfmrs >= n_xfmrs:
            break
        if not _can_place(xcx - 110, xcy - 100, xcx + 110, xcy + 100, pad=18.0):
            continue
        x_orient = "V" if (placed_xfmrs == 0) else "H"
        if rng.random() < 0.5:
            x_orient = "H" if x_orient == "V" else "V"
        want_shield = (True if (placed_xfmrs == 0 and rng.random() < 0.78) else (rng.random() < 0.45)) if has_outlines else False
        x_syms, x_wires, asm_box = render_transformer_assembly(
            img, xcx, xcy, x_orient, archetype, base_stroke, ink, rng,
            shield_box=want_shield,
            outline_mask=outline_mask,
        )
        if want_shield:
            drew_xfmr_shield = True
        symbols.extend(x_syms)
        wires.extend(x_wires)
        occupied_boxes.append(asm_box)
        for s_ in x_syms:
            occupied_boxes.append((s_.x1, s_.y1, s_.x2, s_.y2))
        placed_xfmrs += 1

    # 2) Place 4-5 standalone coils covering ALL 4 rotations (`R0`, `R90`, `R180`, `R270`)
    candidate_spots: List[Tuple[float, float]] = []
    for gx in np.linspace(115.0, W - 115.0, 5):
        for gy in np.linspace(115.0, H - 120.0, 4):
            candidate_spots.append((float(gx) + rng.uniform(-14.0, 14.0), float(gy) + rng.uniform(-12.0, 12.0)))
    rng.shuffle(candidate_spots)

    rots_cycle = [0, 90, 180, 270]
    rng.shuffle(rots_cycle)
    styles_cycle = ["semicircular", "tight_scalloped", "cursive", "elongated_if"]
    rng.shuffle(styles_cycle)
    target_standalone = rng.randint(4, 5)
    placed_standalone = 0
    for (scx, scy) in candidate_spots:
        if placed_standalone >= target_standalone:
            break
        rot_d = rots_cycle[placed_standalone % 4]
        fw, fh = (42.0, 62.0) if rot_d in (0, 180) else (62.0, 42.0)
        if not _can_place(scx - fw, scy - fh, scx + fw, scy + fh, pad=18.0):
            continue
        c_st = styles_cycle[placed_standalone % 4]
        l_st = rng.choices(["axial", "side_exit"], weights=[0.74, 0.26])[0]
        sym = render_ind(
            img,
            scx,
            scy,
            "V" if rot_d in (0, 180) else "H",
            archetype,
            base_stroke,
            ink,
            rng,
            rot_deg=rot_d,
            coil_style=c_st,
            lead_style=l_st,
            max_span=96.0,
        )
        symbols.append(sym)
        occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
        placed_standalone += 1

    # 3) Place 3-5 contrast components (res, cap, diode, zener, bjt/jfet, gnd — NO polcap so zero unlabeled cap_plus!)
    contrast_pool = ["res", "cap", "diode", "zener", "npn", "pnp", "njf"]
    target_contrast = rng.randint(3, 5)
    placed_contrast = 0
    for (ccx, ccy) in candidate_spots:
        if placed_contrast >= target_contrast:
            break
        ctype = rng.choice(contrast_pool)
        fw, fh = (46.0, 46.0) if ctype in ("npn", "pnp", "njf") else (38.0, 32.0)
        if not _can_place(ccx - fw, ccy - fh, ccx + fw, ccy + fh, pad=18.0):
            continue
        orient_c = rng.choice(["H", "V"])
        if ctype == "res":
            sym = render_res(img, ccx, ccy, orient_c, archetype, base_stroke, ink, rng)
        elif ctype == "cap":
            sym = render_cap(img, ccx, ccy, orient_c, archetype, base_stroke, ink, rng)
        elif ctype == "diode":
            sym = render_diode_or_zener(img, ccx, ccy, orient_c, False, archetype, base_stroke, ink, rng)
        elif ctype == "zener":
            sym = render_diode_or_zener(img, ccx, ccy, orient_c, True, archetype, base_stroke, ink, rng)
        elif ctype == "npn":
            sym = render_bjt(img, ccx, ccy, False, archetype, base_stroke, ink, rng)
        elif ctype == "pnp":
            sym = render_bjt(img, ccx, ccy, True, archetype, base_stroke, ink, rng)
        else:
            sym = render_jfet(img, ccx, ccy, False, archetype, base_stroke, ink, rng)
        symbols.append(sym)
        occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
        placed_contrast += 1

    # Place aligned row of 3-4 ground symbols off the bottom rail (hard negative: non_wire_outline == 0!)
    placed_gnd_row = place_aligned_gnd_row(
        img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng,
        y_rail=ys[-1], x_lo=xs[0] + 20.0, x_hi=xs[-1] - 20.0, count=rng.randint(3, 4),
    )
    if len(placed_gnd_row) < 2:
        for ci in rng.sample(range(n_cols), k=min(2, n_cols)):
            gx = xs[ci] + rng.uniform(-12.0, 12.0)
            gy = ys[-1] + rng.uniform(22.0, 30.0)
            if _can_place(gx - 22.0, gy - 16.0, gx + 22.0, gy + 20.0, pad=8.0):
                gsym = render_gnd(img, gx, gy, archetype, base_stroke, ink, rng)
                symbols.append(gsym)
                occupied_boxes.append((gsym.x1, gsym.y1, gsym.x2, gsym.y2))
                _add_wire(gsym.pins[0][0], ys[-1], gsym.pins[0][0], gsym.pins[0][1], thickness=base_stroke)

    # Hard negative: optional near-border BJT with edge-reaching C/E wires (zero-poisoning real `npn`/`pnp`!)
    coil_guard_boxes: List[Tuple[float, float, float, float]] = [
        (s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0) for s in symbols if s.comp_type == "gnd"
    ]
    if rng.random() < 0.65:
        bt_c = place_near_border_transistor(img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng)
        if bt_c is not None:
            for (wx1, wy1, wx2, wy2) in bt_c["ce_wires"]:
                coil_guard_boxes.append((min(wx1, wx2) - 6.0, min(wy1, wy2) - 6.0, max(wx1, wx2) + 6.0, max(wy1, wy2) + 6.0))

    # Add 2-3 clear vertical/horizontal trunk wires connecting top & bottom rails without crossing symbols
    for ci in rng.sample(range(n_cols), k=min(3, n_cols)):
        vx = xs[ci]
        if not any(_segment_hits_box(vx, ys[0], vx, ys[-1], b, margin=5.0) for b in occupied_boxes):
            _add_wire(vx, ys[0], vx, ys[-1], thickness=base_stroke)
    for ri in range(1, n_rows - 1):
        hy = ys[ri]
        if not any(_segment_hits_box(xs[0], hy, xs[-1], hy, b, margin=5.0) for b in occupied_boxes):
            _add_wire(xs[0], hy, xs[-1], hy, thickness=base_stroke)

    # 4) Route every component pin outward to nearest clear Manhattan track
    def _route_pin(px: float, py: float, dx: float, dy: float):
        if px < 6 or px > W - 6 or py < 6 or py > H - 6:
            return
        if abs(dx) >= abs(dy):
            cands = [x for x in xs if (x - px) * dx >= 14.0]
            tx = min(cands, key=lambda x: abs(x - px)) if cands else max(22.0, min(W - 22.0, px + dx * rng.uniform(24.0, 56.0)))
            for b in occupied_boxes:
                if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4.0):
                    continue
                if _segment_hits_box(px, py, tx, py, b, margin=2.0):
                    tx = (b[0] - 10.0) if dx > 0 else (b[2] + 10.0)
            if (tx - px) * dx >= 6.0:
                _add_wire(px, py, tx, py, thickness=base_stroke)
                if rng.random() < 0.70:
                    ty = min(ys, key=lambda y: abs(y - py))
                    if abs(ty - py) >= 12.0 and not any(_segment_hits_box(tx, py, tx, ty, b, margin=1.0) for b in occupied_boxes):
                        _add_wire(tx, py, tx, ty, thickness=base_stroke)
        else:
            cands = [y for y in ys if (y - py) * dy >= 14.0]
            ty = min(cands, key=lambda y: abs(y - py)) if cands else max(22.0, min(H - 22.0, py + dy * rng.uniform(24.0, 56.0)))
            for b in occupied_boxes:
                if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4.0):
                    continue
                if _segment_hits_box(px, py, px, ty, b, margin=2.0):
                    ty = (b[1] - 10.0) if dy > 0 else (b[3] + 10.0)
            if (ty - py) * dy >= 6.0:
                _add_wire(px, py, px, ty, thickness=base_stroke)
                if rng.random() < 0.65:
                    tx = min(xs, key=lambda x: abs(x - px))
                    if abs(tx - px) >= 12.0 and not any(_segment_hits_box(px, ty, tx, ty, b, margin=1.0) for b in occupied_boxes):
                        _add_wire(px, ty, tx, ty, thickness=base_stroke)

    for sym in symbols:
        for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
            _route_pin(px, py, dx, dy)
        for (px, py, (dx, dy)) in sym.extra_pins:
            _route_pin(px, py, dx, dy)

    # Render all wires + resolve exact junctions/crossings
    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    jc_anns = resolve_intersections(img, wires, symbols, [], archetype, ink, rng, forced_crossing_prob=0.65)

    # Optional coil-safe non-wire outlines when `has_outlines=True` (ZERO unlabeled terminal pads!)
    if has_outlines:
        drew_extra_outline = drew_xfmr_shield
        standalone_inds = [s for s in symbols if s.comp_type == "ind" and s.label_hint not in ("xfmr_primary", "xfmr_secondary")]
        if standalone_inds and (not drew_extra_outline or rng.random() < 0.38):
            target_ind = rng.choice(standalone_inds)
            sbox = draw_rf_shield_box_around_box(
                img, (target_ind.x1, target_ind.y1, target_ind.x2, target_ind.y2), wires, ink, rng,
                pad=rng.uniform(10.0, 15.0), kind=rng.choice(["dashed", "dotted"]),
                open_box=(rng.random() < 0.30), outline_mask=outline_mask,
                strict_guard_boxes=coil_guard_boxes,
            )
            if sbox is not None:
                drew_extra_outline = True
        if rng.random() < 0.28:
            # Coil-safe dash-dot board divider (NO unlabeled terminal pads!) OR heavy divider bar
            coil_block = list(occupied_boxes) + coil_guard_boxes
            if rng.random() < 0.72:
                div_res = draw_dashdot_board_divider(
                    img, wires, occupied_boxes, ink, rng,
                    base_stroke=base_stroke,
                    with_terminal_posts=False,
                    ensure_perp_crossings=1,
                    outline_mask=outline_mask,
                    strict_guard_boxes=coil_guard_boxes,
                )
                if div_res is not None:
                    drew_extra_outline = True
            else:
                hbar_t = rng.randint(8, 10)
                by = _find_clear_coord(rng.choice([22, H - 22]), 10, H - 10, False, 0.0, float(W - 1), wires, coil_block, float(hbar_t), margin=10.0, check_boxes=True)
                if by is not None:
                    draw_heavy_divider_bar(img, 0, by, W - 1, by, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                    drew_extra_outline = True
        if not drew_extra_outline:
            cx_fb = _find_clear_coord(W // 2, 24, W - 24, True, 0.0, float(H - 1), wires, coil_guard_boxes, 3.0, margin=8.0, check_boxes=True)
            if cx_fb is not None:
                draw_dashdot_line(img, cx_fb, 0, cx_fb, H - 1, 3, ink, outline_mask=outline_mask)
            else:
                cy_fb = _find_clear_coord(24, 12, H - 12, False, 0.0, float(W - 1), wires, coil_guard_boxes, 3.0, margin=8.0, check_boxes=True)
                if cy_fb is not None:
                    draw_dashdot_line(img, 0, cy_fb, W - 1, cy_fb, 3, ink, outline_mask=outline_mask)
        if rng.random() < 0.28:
            vx = rng.randint(60, max(61, W - 60))
            vy = rng.randint(40, max(41, H - 40))
            if not any(_boxes_overlap((vx - 36, vy - 18, vx + 36, vy + 18), b, pad=4.0) for b in occupied_boxes + coil_guard_boxes):
                draw_callout_box(
                    img, vx, vy, rng.choice(["10.7MHz", "455KHz", "IF CAN", "3V", "0.7V"]),
                    ink, rng, thickness=2, outline_mask=outline_mask,
                )

    # Add realistic RF/IF component labels cleanly outside symbol bodies
    placed_text_boxes: List[Tuple[float, float, float, float]] = list(occupied_boxes)
    for idx, sym in enumerate(symbols):
        if sym.comp_type == "gnd" or sym.label_hint == "xfmr_secondary":
            continue
        if sym.label_hint == "xfmr_primary":
            ref, val = random_component_label("transformer", idx, archetype, rng)
        else:
            ref, val = random_component_label(sym.comp_type, idx, archetype, rng)
        txt = f"{ref} {val}".strip() if (val and rng.random() < 0.60) else ref
        if not txt:
            continue
        cx_l = 0.5 * (sym.x1 + sym.x2)
        cy_l = 0.5 * (sym.y1 + sym.y2)
        tw_est = max(24.0, len(txt) * 8.0)
        candidates = [
            (cx_l, sym.y1 - 15.0),
            (cx_l, sym.y2 + 16.0),
            (sym.x2 + tw_est * 0.5 + 8.0, cy_l),
            (sym.x1 - tw_est * 0.5 - 8.0, cy_l),
        ]
        for lx_c, ly_c in candidates:
            tb = (lx_c - tw_est * 0.5, ly_c - 9.0, lx_c + tw_est * 0.5, ly_c + 9.0)
            if tb[0] < 10 or tb[1] < 10 or tb[2] > W - 10 or tb[3] > H - 10:
                continue
            if not any(_boxes_overlap(tb, ob, pad=2.0) for ob in placed_text_boxes):
                draw_text_pil_or_cv(img, txt, int(round(lx_c)), int(round(ly_c)), size=rng.randint(13, 17), bold=False, ink=ink, rng=rng, center=True)
                placed_text_boxes.append(tb)
                break

    # Hard negative: 1-2 hyphenated vintage RF labels (`CCT-IF-`, `R43-A`, `T103-1`) — `non_wire_outline == 0`!
    for _ in range(rng.randint(1, 2)):
        hx = rng.randint(55, max(56, W - 55))
        hy = rng.randint(40, max(41, H - 40))
        tb_h = (hx - 32.0, hy - 11.0, hx + 32.0, hy + 11.0)
        if not any(_boxes_overlap(tb_h, ob, pad=2.0) for ob in placed_text_boxes):
            draw_text_pil_or_cv(img, rng.choice(_HYPHENATED_VINTAGE_LABELS), hx, hy, size=14, bold=False, ink=ink, rng=rng, center=True)
            placed_text_boxes.append(tb_h)

    # Collect annotations (ZERO class 4 `transformer`, 4-keypoint `ind`)
    anns: List[Annotation] = []
    for sym in symbols:
        cid = CLASS_TO_ID[sym.comp_type]
        n_expected = 4 if sym.comp_type == "ind" else CLASS_PIN_COUNT[sym.comp_type]
        kps: List[Tuple[float, float, int]] = []
        for k in range(NUM_KEYPOINTS):
            if k < n_expected and k < len(sym.pins):
                kps.append((float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE))
            else:
                kps.append((0.0, 0.0, KPT_VIS_UNUSED))
        anns.append(Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps))
        if sym.ic_pin_anns:
            anns.extend(sym.ic_pin_anns)
    anns.extend(jc_anns)

    if return_wire_masks:
        wire_masks = build_wire_field_masks(
            H, W, wires, symbols, jc_anns, base_stroke,
            non_wire_outline=outline_mask,
        )
        if apply_augmentations:
            img, anns, wire_masks = apply_scan_augmentations(img, anns, archetype, rng, wire_masks=wire_masks)
        return img, anns, wire_masks

    if apply_augmentations:
        img, anns = apply_scan_augmentations(img, anns, archetype, rng)
    return img, anns


# ---------------------------------------------------------------------------
# Dedicated Hard-Wire Specialist Tile Generator (Stage 3 Wire-Field Training)
# ---------------------------------------------------------------------------

_WIRE_SPEC_LABELS: Tuple[str, ...] = (
    "100p", "0.47/50", "5.4V", "R21", "C22", "470n", "10/16", "4.7K",
    "22K", "12.8V", "0.01", "L3", "Q4", "47p", "2.2u", "100K", "0.047",
    "3.3K", "-18.5V", "1K", "C19", "R14", "0.1/35", "2SC945", "6.8K",
    "CCT-IF-", "R43-A", "IF-10.7M", "VR1-A", "Q13-E", "AF-AMP-1",
)


def _apply_wire_fade_dropout(
    img: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    half_w: float,
    bg_bgr: Tuple[int, int, int],
    rng: random.Random,
) -> Tuple[int, int, int, int]:
    """Paint a realistic 5-20 px photocopy fade or whiteout dropout over a wire span
    without touching GT wire masks. Returns affected pixel bbox `(bx0, by0, bx1, by1)`.
    """
    H, W = img.shape[:2]
    pad = int(math.ceil(half_w)) + 2
    bx0 = max(0, int(math.floor(min(x0, x1))) - pad)
    by0 = max(0, int(math.floor(min(y0, y1))) - pad)
    bx1 = min(W, int(math.ceil(max(x0, x1))) + pad + 1)
    by1 = min(H, int(math.ceil(max(y0, y1))) + pad + 1)
    if bx1 <= bx0 or by1 <= by0:
        return (bx0, by0, bx1, by1)

    roi = img[by0:by1, bx0:bx1]
    patch_mask = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
    p0 = (int(round(x0 - bx0)), int(round(y0 - by0)))
    p1 = (int(round(x1 - bx0)), int(round(y1 - by0)))
    cv2.line(patch_mask, p0, p1, 255, max(3, int(round(half_w * 2.0))), cv2.LINE_8)

    # Soften mask slightly for organic scanner/toner fade edges
    alpha_map = cv2.GaussianBlur(patch_mask.astype(np.float32) / 255.0, (3, 3), 0.6)
    rng_np = np.random.default_rng(rng.randint(0, 2**31 - 1))
    is_hard_whiteout = rng.random() < 0.50
    if is_hard_whiteout:
        strength = rng.uniform(0.88, 1.00)
        mottle = rng_np.uniform(0.92, 1.00, size=alpha_map.shape).astype(np.float32)
    else:
        strength = rng.uniform(0.70, 0.88)
        mottle = rng_np.uniform(0.82, 1.00, size=alpha_map.shape).astype(np.float32)

    a = np.clip(alpha_map * strength * mottle, 0.0, 1.0)[..., None]
    bg_arr = np.array(bg_bgr, dtype=np.float32).reshape(1, 1, 3)
    blended = roi.astype(np.float32) * (1.0 - a) + bg_arr * a
    img[by0:by1, bx0:bx1] = np.clip(blended, 0, 255).astype(np.uint8)

    # Return tight bbox covering the faded wire span (avoiding unfaded wire padding along axis)
    tx0 = max(0, int(math.floor(min(x0, x1))))
    ty0 = max(0, int(math.floor(min(y0, y1))))
    tx1 = min(W, int(math.ceil(max(x0, x1))) + 1)
    ty1 = min(H, int(math.ceil(max(y0, y1))) + 1)
    hw_i = max(2, int(math.ceil(half_w)))
    if (tx1 - tx0) >= (ty1 - ty0):
        ty0 = max(0, ty0 - hw_i)
        ty1 = min(H, ty1 + hw_i)
    else:
        tx0 = max(0, tx0 - hw_i)
        tx1 = min(W, tx1 + hw_i)
    return (tx0, ty0, tx1, ty1)


def generate_wire_specialist_sample(
    seed: int,
    *,
    stroke_w: Optional[int] = None,
    apply_augmentations: bool = True,
    return_meta: bool = False,
    include_outlines: Optional[bool] = None,
):
    """Generate a dedicated hard-wire specialist schematic tile `(img, anns, wire_masks)`
    with pixel-exact 6-channel masks `(wire_H, wire_V, wire_diag, junction, crossing,
    non_wire_outline)` + `comp_body_mask`, stressing all real-world Pioneer / Toshiba /
    Yamaha wire-tracing & outline-separation failure modes:

      1. Heavy text-crossing-wire & 90° L-corner grazing (`100p`, `0.47/50`, `5.4V`, `R21`,
         `C22`, `CCT-IF-`, `R43-A` directly across rails & corners while `wire_H`/`wire_V` GT stays solid).
      2. Scan fade / photocopy ink dropouts (5–20 px faint/broken gaps painted over wires
         while GT wire masks stay 100% continuous).
      3. Dense parallel buses (`4–8 px` spacing) crossing perpendicular buses + spaced mixed
         bare 4-way `crossing` and connected dot `junction` grid.
      4. 45° diamond diode bridges & slanted BJT leads populating `wire_diag` cleanly.
      5. Rich non-wire outlines (~60% positive by default; controllable via `include_outlines`):
         dash-dot board dividers (`2..9 px`, H & V) with collinear hollow `terminal_post`
         circles + perpendicular solid crossing wires (crossing preserved on `wire_perp` AND
         `non_wire_outline` with 0 parallel wire leakage!), closed & open dashed/dotted
         enclosure/RF shield boxes (`dash 8..45px, gap 4..22px, thickness 1.5..6px`),
         mechanical ganging lines, heavy `8..12 px` divider bars, and callout boxes.
      6. Explicit hard negatives (~100% of tiles, `non_wire_outline == 0`!): near-border
         vertical/horizontal BJT with C/E wires reaching the tile edge (`Q13` pattern),
         aligned horizontal row of 3–5 GND symbols (`toshiba_sa500` pattern), series caps /
         resistor banks, and hyphenated labels (`CCT-IF-`, `R43-A`).
      7. Multi-DPI stroke thickness diversity (`stroke_w` from `1 px` web GIFs to `5 px`
         hi-DPI Toshiba scans, plus varied contrast & paper tints).
    """
    rng = random.Random(seed)

    # 1) Multi-DPI stroke thickness (1..5 px) & varied paper/contrast domain
    if stroke_w is None:
        base_stroke = rng.choices([1, 2, 3, 4, 5], weights=[0.18, 0.28, 0.24, 0.16, 0.14])[0]
    else:
        base_stroke = max(1, min(5, int(stroke_w)))
    bus_stroke = min(6, base_stroke + rng.choice([0, 1, 1, 2]))

    if base_stroke <= 2:
        W = rng.choice([832, 896, 960])
        H = rng.choice([704, 768, 832])
    elif base_stroke == 3:
        W = rng.choice([896, 960, 1024])
        H = rng.choice([768, 832, 896])
    else:
        W = rng.choice([960, 1024, 1088])
        H = rng.choice([832, 896, 960])

    has_outlines = (rng.random() < 0.55) if include_outlines is None else bool(include_outlines)

    domain = rng.choices(
        ["web_gif", "pioneer_cream", "toshiba_cool", "xerox_lowcontrast"],
        weights=[0.22, 0.34, 0.24, 0.20],
    )[0]
    if domain == "web_gif":
        bg_bgr = (255, 255, 255)
        ink_v = rng.randint(0, 12)
        style = "classic_gif"
    elif domain == "pioneer_cream":
        b0 = rng.randint(245, 254)
        bg_bgr = (b0 - rng.randint(6, 14), b0 - rng.randint(1, 5), b0)
        ink_v = rng.randint(8, 28)
        style = "pioneer"
    elif domain == "toshiba_cool":
        b0 = rng.randint(242, 252)
        bg_bgr = (b0, b0 - rng.randint(1, 5), b0 - rng.randint(4, 10))
        ink_v = rng.randint(12, 34)
        style = "yamaha"
    else:
        b0 = rng.randint(228, 242)
        bg_bgr = (b0 - rng.randint(0, 4), b0, b0 + rng.randint(0, 4))
        ink_v = rng.randint(36, 72)
        style = "mixed_dense"

    img = np.full((H, W, 3), bg_bgr, dtype=np.uint8)
    ink = (ink_v, ink_v, ink_v)
    disc_r = max(4, int(round(2.5 * float(base_stroke))))
    outline_mask = np.zeros((H, W), dtype=np.uint8)
    exclusion_discs: List[Tuple[float, float, float]] = []
    hollow_post_discs: List[Tuple[float, float, float]] = []

    # Optional vintage halftone stipple bands underneath (pure dots — strictly 0 on all 6 channels!)
    if rng.random() < 0.52:
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    wires: List[WireSeg] = []
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []
    preset_junctions: List[Tuple[float, float, int, bool]] = []
    preset_crossings: List[Tuple[float, float, int]] = []
    l_corners: List[Tuple[float, float]] = []

    def _add_wire(x1: float, y1: float, x2: float, y2: float, thickness: int = base_stroke, color=None):
        c = ink if color is None else color
        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(thickness), c))

    # Reserve a dedicated clear border strip on ONE random edge for the `Q13` near-border BJT hard negative,
    # and a clear opposite margin strip for a full-span H/V dash-dot board divider (when `has_outlines=True`)!
    bt_edge = rng.choice(["left", "right", "top", "bottom"])
    if bt_edge == "left":
        x_left = float(rng.randint(106, 114))
        x_right = float(W - rng.randint(68, 76))
        y_top = float(rng.randint(30, 38))
        y_bot = float(H - rng.randint(32, 40))
        bt_center = (50.0, H * rng.uniform(0.32, 0.68))
        div_orient = "V"
        div_range = (int(x_right + 16), W - 18)
        div_pref = int(x_right + 34)
    elif bt_edge == "right":
        x_left = float(rng.randint(68, 76))
        x_right = float(W - rng.randint(106, 114))
        y_top = float(rng.randint(30, 38))
        y_bot = float(H - rng.randint(32, 40))
        bt_center = (W - 50.0, H * rng.uniform(0.32, 0.68))
        div_orient = "V"
        div_range = (18, int(x_left - 16))
        div_pref = int(x_left - 34)
    elif bt_edge == "top":
        x_left = float(rng.randint(30, 38))
        x_right = float(W - rng.randint(30, 38))
        y_top = float(rng.randint(98, 106))
        y_bot = float(H - rng.randint(68, 76))
        bt_center = (W * rng.uniform(0.32, 0.68), 46.0)
        div_orient = "H"
        div_range = (int(y_bot + 16), H - 18)
        div_pref = int(y_bot + 34)
    else:
        x_left = float(rng.randint(30, 38))
        x_right = float(W - rng.randint(30, 38))
        y_top = float(rng.randint(68, 76))
        y_bot = float(H - rng.randint(98, 106))
        bt_center = (W * rng.uniform(0.32, 0.68), H - 46.0)
        div_orient = "H"
        div_range = (18, int(y_top - 16))
        div_pref = int(y_top - 34)

    mid_x = float(int(round(0.5 * (x_left + x_right) + rng.uniform(-10.0, 10.0))))
    mid_y = float(int(round(0.5 * (y_top + y_bot) + rng.uniform(-10.0, 10.0))))

    # Global perimeter & center rails — extend cleanly across the opposite margin strip so
    # perpendicular rails cross any dash-dot board divider directly!
    hx_rail_lo = 6.0 if bt_edge == "right" else x_left
    hx_rail_hi = float(W - 6) if bt_edge == "left" else x_right
    vy_rail_lo = 6.0 if bt_edge == "bottom" else y_top
    vy_rail_hi = float(H - 6) if bt_edge == "top" else y_bot

    _add_wire(hx_rail_lo, y_top, hx_rail_hi, y_top, thickness=bus_stroke)
    _add_wire(hx_rail_lo, y_bot, hx_rail_hi, y_bot, thickness=bus_stroke)
    _add_wire(hx_rail_lo, mid_y, hx_rail_hi, mid_y, thickness=base_stroke)
    _add_wire(mid_x, vy_rail_lo, mid_x, vy_rail_hi, thickness=base_stroke)

    # Explicit Hard Negative #1: Near-border BJT (`Q13` pattern) with C/E leads reaching the tile edge!
    border_transistor_meta = place_near_border_transistor(
        img, wires, symbols, occupied_boxes, style, base_stroke, ink, rng,
        edge=bt_edge, center_override=bt_center, draw_wires_immediately=False,
    )

    # Partition into 4 spacious, collision-free quadrants and shuffle motif placement
    pad_q = 12.0
    quads = [
        (x_left + pad_q, y_top + pad_q, mid_x - pad_q, mid_y - pad_q),
        (mid_x + pad_q, y_top + pad_q, x_right - pad_q, mid_y - pad_q),
        (x_left + pad_q, mid_y + pad_q, mid_x - pad_q, y_bot - pad_q),
        (mid_x + pad_q, mid_y + pad_q, x_right - pad_q, y_bot - pad_q),
    ]
    rng.shuffle(quads)
    q_bus, q_bridge, q_bjt, q_analog = quads

    # --- ZONE A: Dense parallel bus crossing matrix (4-8 px spacing) + spaced mixed junc/cross grid ---
    zx0, zy0, zx1, zy1 = q_bus
    zw, zh = zx1 - zx0, zy1 - zy0
    split_x = zx0 + zw * 0.49

    # Sub-zone A1: Dense parallel bus (4-8 px spacing for stroke 1-2; crisp 2*stroke+2..+4 for thick hi-DPI)
    n_h_bus = rng.randint(3, 5)
    n_v_bus = rng.randint(3, 5)
    if base_stroke == 1:
        p_lo, p_hi = 4, 7
    elif base_stroke == 2:
        p_lo, p_hi = 6, 8
    else:
        p_lo, p_hi = base_stroke * 2 + 2, base_stroke * 2 + 4
    bus_pitch_h = rng.randint(p_lo, p_hi)
    bus_pitch_v = rng.randint(p_lo, p_hi)

    bcx = zx0 + (split_x - zx0) * 0.50
    bcy = zy0 + zh * 0.50
    hy_start = bcy - 0.5 * (n_h_bus - 1) * bus_pitch_h
    vx_start = bcx - 0.5 * (n_v_bus - 1) * bus_pitch_v
    bus_hys = [hy_start + i * bus_pitch_h for i in range(n_h_bus)]
    bus_vxs = [vx_start + j * bus_pitch_v for j in range(n_v_bus)]

    xh0 = zx0 + 10.0
    xh1 = split_x - max(14.0, float(disc_r) + 6.0)
    yv0 = zy0 + 18.0
    yv1 = zy1 - 18.0
    for hy in bus_hys:
        _add_wire(xh0, hy, xh1, hy, thickness=base_stroke)
    for vx in bus_vxs:
        _add_wire(vx, yv0, vx, yv1, thickness=base_stroke)
    for hy in bus_hys:
        for vx in bus_vxs:
            preset_crossings.append((vx, hy, base_stroke))

    # Add crisp L-corners at outer ends of dense parallel bus
    _add_wire(xh0, bus_hys[0], xh0, max(zy0 + 6.0, bus_hys[0] - rng.uniform(24.0, 42.0)), thickness=base_stroke)
    _add_wire(xh0, bus_hys[-1], xh0, min(zy1 - 6.0, bus_hys[-1] + rng.uniform(24.0, 42.0)), thickness=base_stroke)
    _add_wire(bus_vxs[0], yv0, max(zx0 + 6.0, bus_vxs[0] - 26.0), yv0, thickness=base_stroke)
    _add_wire(bus_vxs[-1], yv1, min(xh1, bus_vxs[-1] + 26.0), yv1, thickness=base_stroke)
    l_corners.extend([(xh0, bus_hys[0]), (xh0, bus_hys[-1]), (bus_vxs[0], yv0), (bus_vxs[-1], yv1)])

    # Sub-zone A2: Spaced mixed 4-way dot-junction + bare-crossing grid + clean 3-way T-junctions
    # Spacing guarantees dist >= 2 * disc_r + 10 px so every junction/crossing disc is full radius & disjoint!
    min_sep = float(2 * disc_r + 10)
    mx_left = split_x + max(18.0, float(disc_r) + 8.0)
    avail_mx = max(40.0, (zx1 - 16.0) - mx_left)
    avail_my = max(60.0, zh - 56.0)
    n_mcols = 3 if avail_mx >= 2.0 * min_sep + 36.0 else 2
    n_mrows = 3 if avail_my >= 2.0 * min_sep + 40.0 else 2
    step_mx = max(min_sep, min(44.0, (avail_mx - 32.0) / max(1, n_mcols - 1)))
    step_my = max(min_sep, min(46.0, (avail_my - 36.0) / max(1, n_mrows - 1)))
    mcx = 0.5 * (mx_left + zx1 - 10.0)
    mcy = zy0 + zh * 0.50
    mv_xs = [mcx + (i - 0.5 * (n_mcols - 1)) * step_mx for i in range(n_mcols)]
    mh_ys = [mcy + (j - 0.5 * (n_mrows - 1)) * step_my for j in range(n_mrows)]

    mh_x0 = max(mx_left, mv_xs[0] - 20.0)
    mh_x1 = min(zx1 - 6.0, mv_xs[-1] + 20.0)
    mv_y0 = max(zy0 + 16.0, mh_ys[0] - 24.0)
    mv_y1 = min(zy1 - 16.0, mh_ys[-1] + 24.0)
    for hy in mh_ys:
        _add_wire(mh_x0, hy, mh_x1, hy, thickness=base_stroke)
    for vx in mv_xs:
        _add_wire(vx, mv_y0, vx, mv_y1, thickness=base_stroke)

    grid_nodes = [(vx, hy) for hy in mh_ys for vx in mv_xs]
    rng.shuffle(grid_nodes)
    n_junc_grid = max(2, len(grid_nodes) // 2)
    for idx_n, (nx, ny) in enumerate(grid_nodes):
        if idx_n < n_junc_grid:
            preset_junctions.append((nx, ny, base_stroke, True))
        else:
            preset_crossings.append((nx, ny, base_stroke))

    # Add 2 well-spaced 3-way T-junction branches off outer rails (kept clear of border BJT & divider strips!)
    t_top_x = max(x_left + 44.0, min(mid_x - 44.0, x_left + (mid_x - x_left) * 0.28))
    t_bot_x = max(mid_x + 44.0, min(x_right - 44.0, mid_x + (x_right - mid_x) * 0.72))
    if bt_edge == "top" and abs(t_top_x - bt_center[0]) < 72.0:
        t_top_x = max(mid_x + 44.0, min(x_right - 44.0, mid_x + (x_right - mid_x) * 0.72))
    if bt_edge == "bottom" and abs(t_bot_x - bt_center[0]) < 72.0:
        t_bot_x = max(x_left + 44.0, min(mid_x - 44.0, x_left + (mid_x - x_left) * 0.28))
    stub_top_l = 16.0 if bt_edge == "bottom" else 22.0
    stub_bot_l = 16.0 if bt_edge == "top" else 22.0
    _add_wire(t_top_x, y_top, t_top_x, max(6.0, y_top - stub_top_l), thickness=base_stroke)
    preset_junctions.append((t_top_x, y_top, base_stroke, True))
    _add_wire(t_bot_x, y_bot, t_bot_x, min(float(H - 6), y_bot + stub_bot_l), thickness=base_stroke)
    preset_junctions.append((t_bot_x, y_bot, base_stroke, False))

    # --- ZONE B: 45° Diamond Diode Bridge Rectifier (clean `wire_diag` + 3-way bridge corners!) ---
    bx0, by0, bx1, by1 = q_bridge
    bw_z, bh_z = bx1 - bx0, by1 - by0
    bcx_d = 0.5 * (bx0 + bx1) + rng.uniform(-8.0, 8.0)
    bcy_d = 0.5 * (by0 + by1) + rng.uniform(-6.0, 6.0)
    r_bridge = min(0.35 * bw_z, 0.36 * bh_z, rng.uniform(76.0, 92.0))
    r_bridge = max(62.0, r_bridge)

    p_top = (bcx_d, bcy_d - r_bridge)
    p_bot = (bcx_d, bcy_d + r_bridge)
    p_lft = (bcx_d - r_bridge, bcy_d)
    p_rgt = (bcx_d + r_bridge, bcy_d)

    if rng.random() < 0.5:
        bridge_edges = [(p_lft, p_top), (p_top, p_rgt), (p_lft, p_bot), (p_bot, p_rgt)]
    else:
        bridge_edges = [(p_bot, p_lft), (p_lft, p_top), (p_bot, p_rgt), (p_rgt, p_top)]

    for pa, pb in bridge_edges:
        mx_e = 0.5 * (pa[0] + pb[0])
        my_e = 0.5 * (pa[1] + pb[1])
        ang_e = int(round(math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0])))) % 360
        dsym = render_diode_or_zener(
            img, mx_e, my_e, "H", False, style, base_stroke, ink, rng, rot_deg=ang_e
        )
        symbols.append(dsym)
        occupied_boxes.append((dsym.x1, dsym.y1, dsym.x2, dsym.y2))
        dp0, dp1 = dsym.pins[0], dsym.pins[1]
        if math.hypot(dp0[0] - pa[0], dp0[1] - pa[1]) <= math.hypot(dp1[0] - pa[0], dp1[1] - pa[1]):
            pin_a, pin_b = dp0, dp1
        else:
            pin_a, pin_b = dp1, dp0
        _add_wire(pa[0], pa[1], pin_a[0], pin_a[1], thickness=base_stroke)
        _add_wire(pin_b[0], pin_b[1], pb[0], pb[1], thickness=base_stroke)

    # Orthogonal feed/output rails exiting all 4 bridge corners + crisp L-corners + 3-way dot junctions!
    y_bt_out = max(by0 + 6.0, p_top[1] - 22.0)
    y_bb_out = min(by1 - 6.0, p_bot[1] + 22.0)
    x_bl_out = max(bx0 + 10.0, p_lft[0] - 28.0)
    x_br_out = min(bx1 - 10.0, p_rgt[0] + 28.0)
    _add_wire(p_top[0], p_top[1], p_top[0], y_bt_out, thickness=base_stroke)
    _add_wire(p_top[0], y_bt_out, min(bx1 - 10.0, p_top[0] + 55.0), y_bt_out, thickness=base_stroke)
    _add_wire(p_bot[0], p_bot[1], p_bot[0], y_bb_out, thickness=base_stroke)
    _add_wire(p_bot[0], y_bb_out, max(bx0 + 10.0, p_bot[0] - 55.0), y_bb_out, thickness=base_stroke)
    _add_wire(p_lft[0], p_lft[1], x_bl_out, p_lft[1], thickness=base_stroke)
    _add_wire(x_bl_out, p_lft[1], x_bl_out, min(by1 - 8.0, p_lft[1] + 38.0), thickness=base_stroke)
    _add_wire(p_rgt[0], p_rgt[1], x_br_out, p_rgt[1], thickness=base_stroke)
    _add_wire(x_br_out, p_rgt[1], x_br_out, max(by0 + 8.0, p_rgt[1] - 38.0), thickness=base_stroke)
    l_corners.extend([
        (p_top[0], y_bt_out),
        (p_bot[0], y_bb_out),
        (x_bl_out, p_lft[1]),
        (x_br_out, p_rgt[1]),
    ])
    for corner_pt in (p_top, p_bot, p_lft, p_rgt):
        preset_junctions.append((corner_pt[0], corner_pt[1], base_stroke, True))

    # --- ZONE C: Slanted BJT Leads + Differential Pair + Cross-Coupled 45° X-Crossover ---
    cx0, cy0, cx1, cy1 = q_bjt
    cw_z, ch_z = cx1 - cx0, cy1 - cy0
    ccx = 0.5 * (cx0 + cx1)
    ccy = 0.5 * (cy0 + cy1)
    q_dx = min(84.0, cw_z * 0.27)
    is_pnp_pair = rng.random() < 0.45
    bjt_style = "classic_gif" if cw_z < 340.0 else style
    q1 = render_bjt(img, ccx - q_dx, ccy, is_pnp_pair, bjt_style, base_stroke, ink, rng, rot_deg=0, flip_y=False)
    q2 = render_bjt(img, ccx + q_dx, ccy, is_pnp_pair, bjt_style, base_stroke, ink, rng, rot_deg=180, flip_y=True)
    symbols.extend([q1, q2])
    occupied_boxes.append((q1.x1, q1.y1, q1.x2, q1.y2))
    occupied_boxes.append((q2.x1, q2.y1, q2.x2, q2.y2))

    pB1, pC1, pE1 = q1.pins[0], q1.pins[1], q1.pins[2]
    pB2, pC2, pE2 = q2.pins[0], q2.pins[1], q2.pins[2]

    # Slanted 45° Collector exit leads turning cleanly into horizontal/vertical tracks
    diag_s = min(30.0, max(18.0, (pC1[1] - cy0) * 0.52))
    c1_el = (max(cx0 + 14.0, pC1[0] - diag_s), max(cy0 + 12.0, pC1[1] - diag_s))
    c2_el = (min(cx1 - 14.0, pC2[0] + diag_s), max(cy0 + 12.0, pC2[1] - diag_s))
    _add_wire(pC1[0], pC1[1], c1_el[0], c1_el[1], thickness=base_stroke)
    _add_wire(c1_el[0], c1_el[1], max(cx0 + 8.0, c1_el[0] - 28.0), c1_el[1], thickness=base_stroke)
    _add_wire(pC2[0], pC2[1], c2_el[0], c2_el[1], thickness=base_stroke)
    _add_wire(c2_el[0], c2_el[1], min(cx1 - 8.0, c2_el[0] + 28.0), c2_el[1], thickness=base_stroke)

    # Slanted BJT Emitter leads converging at shared 3-way differential tail junction!
    e_base_y = max(pE1[1], pE2[1], q1.y2 + 4.0, q2.y2 + 4.0)
    tail_y = min(cy1 - 28.0, e_base_y + min(42.0, max(20.0, abs(ccx - pE1[0]) * 0.65)))
    _add_wire(pE1[0], pE1[1], ccx, tail_y, thickness=base_stroke)
    _add_wire(pE2[0], pE2[1], ccx, tail_y, thickness=base_stroke)
    _add_wire(ccx, tail_y, ccx, cy1 - 6.0, thickness=base_stroke)
    preset_junctions.append((ccx, tail_y, base_stroke, True))

    # Base horizontal exit wires with crisp L-corners
    bx1_out = max(cx0 + 8.0, pB1[0] - 28.0)
    bx2_out = min(cx1 - 8.0, pB2[0] + 28.0)
    _add_wire(pB1[0], pB1[1], bx1_out, pB1[1], thickness=base_stroke)
    _add_wire(bx1_out, pB1[1], bx1_out, min(cy1 - 10.0, pB1[1] + 38.0), thickness=base_stroke)
    _add_wire(pB2[0], pB2[1], bx2_out, pB2[1], thickness=base_stroke)
    _add_wire(bx2_out, pB2[1], bx2_out, min(cy1 - 10.0, pB2[1] + 38.0), thickness=base_stroke)
    l_corners.extend([(bx1_out, pB1[1]), (bx2_out, pB2[1])])

    # Cross-coupled 45° X-crossover in the clear corridor between Q1 and Q2 (if room permits)
    gap_x0 = max(q1.x2 + 8.0, ccx - 30.0)
    gap_x1 = min(q2.x1 - 8.0, ccx + 30.0)
    if gap_x1 - gap_x0 >= 32.0:
        x_span = min(gap_x1 - gap_x0, 56.0)
        xa = ccx - 0.5 * x_span
        xb = ccx + 0.5 * x_span
        ya = ccy - 0.5 * x_span
        yb = ccy + 0.5 * x_span
        _add_wire(xa, ya, xb, yb, thickness=base_stroke)
        _add_wire(xa, yb, xb, ya, thickness=base_stroke)
        preset_crossings.append((ccx, ccy, base_stroke))

    # --- ZONE D: Analog Passive Ladder + Ground Symbols + Multi-Bend L-Corner Rails ---
    ax0, ay0, ax1, ay1 = q_analog
    aw_z, ah_z = ax1 - ax0, ay1 - ay0
    dy_top = ay0 + 26.0
    dy_bot = ay1 - 46.0
    dx0 = ax0 + 24.0
    dx1 = ax0 + aw_z * 0.50
    dx2 = ax1 - 24.0

    # Top rail passives: horizontal resistor (dx0..dx1) + horizontal cap/polcap (dx1..dx2)
    r_top = render_res(img, 0.5 * (dx0 + dx1), dy_top, "H", style, base_stroke, ink, rng)
    c_top = (
        render_polcap(img, 0.5 * (dx1 + dx2), dy_top, "H", style, base_stroke, ink, rng)
        if rng.random() < 0.5
        else render_cap(img, 0.5 * (dx1 + dx2), dy_top, "H", style, base_stroke, ink, rng)
    )
    symbols.extend([r_top, c_top])
    occupied_boxes.extend([(r_top.x1, r_top.y1, r_top.x2, r_top.y2), (c_top.x1, c_top.y1, c_top.x2, c_top.y2)])

    rp_lo, rp_hi = (r_top.pins[0], r_top.pins[1]) if r_top.pins[0][0] <= r_top.pins[1][0] else (r_top.pins[1], r_top.pins[0])
    cp_lo, cp_hi = (c_top.pins[0], c_top.pins[1]) if c_top.pins[0][0] <= c_top.pins[1][0] else (c_top.pins[1], c_top.pins[0])
    _add_wire(dx0, dy_top, rp_lo[0], rp_lo[1], thickness=base_stroke)
    _add_wire(rp_hi[0], rp_hi[1], cp_lo[0], cp_lo[1], thickness=base_stroke)
    _add_wire(cp_hi[0], cp_hi[1], dx2, dy_top, thickness=base_stroke)

    # Vertical ladder branches: left res, middle standalone coil (ind), right cap/zener
    vy_mid = 0.5 * (dy_top + dy_bot)
    v_span = dy_bot - dy_top
    v_left = render_res(img, dx0, vy_mid, "V", style, base_stroke, ink, rng)
    v_mid = render_ind(
        img, dx1, vy_mid, "V", style, base_stroke, ink, rng,
        n_taps=0, lead_style="axial", max_span=max(36.0, min(68.0, v_span - 44.0)),
    )
    v_right = (
        render_diode_or_zener(img, dx2, vy_mid, "V", True, style, base_stroke, ink, rng)
        if rng.random() < 0.5
        else render_cap(img, dx2, vy_mid, "V", style, base_stroke, ink, rng)
    )
    for vsym, vx_col in ((v_left, dx0), (v_mid, dx1), (v_right, dx2)):
        symbols.append(vsym)
        occupied_boxes.append((vsym.x1, vsym.y1, vsym.x2, vsym.y2))
        vp0, vp1 = vsym.pins[0], vsym.pins[1]
        vp_lo, vp_hi = (vp0, vp1) if vp0[1] <= vp1[1] else (vp1, vp0)
        _add_wire(vx_col, dy_top, vp_lo[0], vp_lo[1], thickness=base_stroke)
        _add_wire(vp_hi[0], vp_hi[1], vx_col, dy_bot, thickness=base_stroke)

    # Bottom rail of Zone D + aligned horizontal row of 3–5 GND symbols (Hard Negative #2: `toshiba_sa500` pattern!)
    _add_wire(dx0, dy_bot, dx2, dy_bot, thickness=base_stroke)
    l_corners.extend([(dx0, dy_top), (dx2, dy_top), (dx0, dy_bot), (dx2, dy_bot)])
    preset_junctions.append((dx1, dy_top, base_stroke, True))
    preset_junctions.append((dx1, dy_bot, base_stroke, True))

    gnd_row_syms = place_aligned_gnd_row(
        img, wires, symbols, occupied_boxes, style, base_stroke, ink, rng,
        y_rail=dy_bot, x_lo=dx0 + 14.0, x_hi=dx2 - 14.0, count=rng.randint(3, 5), drop_len=24.0,
        preset_junctions=preset_junctions, draw_wires_immediately=False,
    )
    gnd_row_boxes: List[Tuple[float, float, float, float]] = [(g.x1, g.y1, g.x2, g.y2) for g in gnd_row_syms]

    # Draw ALL real electrical wires onto image
    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    # --- NON-WIRE OUTLINES (`has_outlines=True` -> pixel-exact Ch 5 `non_wire_outline`, NEVER on Ch 0..4!) ---
    dividers_meta: List[Dict[str, object]] = []
    enclosure_boxes: List[Tuple[int, int, int, int, str]] = []
    rf_shield_boxes: List[Tuple[int, int, int, int]] = []
    ganging_lines_meta: List[Tuple[int, int, int, int]] = []
    heavy_dividers_meta: List[Dict[str, object]] = []
    callout_boxes_meta: List[Tuple[int, int, int, int]] = []

    if has_outlines:
        # Build strict guard boxes around GND row & near-border transistor C/E leads so ZERO outlines touch them!
        ws_guard_boxes: List[Tuple[float, float, float, float]] = [
            (gx1 - 4.0, gy1 - 4.0, gx2 + 4.0, gy2 + 4.0) for (gx1, gy1, gx2, gy2) in gnd_row_boxes
        ]
        if border_transistor_meta is not None:
            bx1_t, by1_t, bx2_t, by2_t = border_transistor_meta["bbox"]
            ws_guard_boxes.append((bx1_t - 6.0, by1_t - 6.0, bx2_t + 6.0, by2_t + 6.0))
            for (wx1, wy1, wx2, wy2) in border_transistor_meta["ce_wires"]:
                ws_guard_boxes.append((min(wx1, wx2) - 8.0, min(wy1, wy2) - 8.0, max(wx1, wx2) + 8.0, max(wy1, wy2) + 8.0))

        # 1) Dash-dot board divider (`2..9 px`, H & V) with collinear hollow terminal posts + perpendicular crossings!
        t_div_ws = rng.choices([2, 3, 4, 5, 6, 7, 8, 9], weights=[0.28, 0.26, 0.18, 0.10, 0.06, 0.05, 0.04, 0.03])[0]
        div_res = draw_dashdot_board_divider(
            img, wires, occupied_boxes, ink, rng,
            orient=div_orient,
            preferred_coord=div_pref,
            coord_range=div_range,
            thickness=t_div_ws,
            base_stroke=base_stroke,
            with_terminal_posts=True,
            ensure_perp_crossings=2,
            outline_mask=outline_mask,
            exclusion_discs=exclusion_discs,
            hollow_post_discs=hollow_post_discs,
            strict_guard_boxes=ws_guard_boxes,
        )
        if div_res is not None:
            dividers_meta.append(div_res)

        # 2) 2 clean Dotted / Dashed / Dash-Dot enclosure boxes (edges strictly clear of parallel wires & GND/BJT guards;
        #    full range dash 8..45px, gap 4..22px, thickness 1.5..5.5px; optional 3rd open 2/3-sided module box!)
        encl_kinds = ["dotted", "dashed", "dashdot"]
        rng.shuffle(encl_kinds)
        # Keep q_analog box strictly above the aligned GND row (`dy_bot - 6`) so GND bars NEVER get touched!
        cand_encl = [
            (int(round(mid_x - 68)), int(round(mid_y - 58)), int(round(mid_x + 68)), int(round(mid_y + 58))),
            (int(round(q_bridge[0] + 10)), int(round(q_bridge[1] + 10)), int(round(q_bridge[2] - 10)), int(round(q_bridge[3] - 10))),
            (int(round(q_analog[0] + 10)), int(round(q_analog[1] + 8)), int(round(q_analog[2] - 10)), int(round(dy_bot - 8))),
        ]
        n_encl = 3 if rng.random() < 0.20 else 2
        for idx_e in range(n_encl):
            rx0, ry0, rx1, ry1 = cand_encl[idx_e]
            ekind = encl_kinds[idx_e % len(encl_kinds)]
            ethick = rng.uniform(1.5, 3.5) if ekind == "dashed" else float(max(1, min(3, base_stroke)))
            ex0 = _find_clear_coord(max(12, rx0), max(10, rx0 - 18), min(rx0 + 18, rx1 - 40), True, float(ry0), float(ry1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
            ex1 = _find_clear_coord(min(W - 12, rx1), max((ex0 or rx0) + 40, rx1 - 18), min(W - 10, rx1 + 18), True, float(ry0), float(ry1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
            ey0 = _find_clear_coord(max(12, ry0), max(10, ry0 - 18), min(ry0 + 18, ry1 - 40), False, float(ex0 or rx0), float(ex1 or rx1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
            ey1 = _find_clear_coord(min(H - 12, ry1), max((ey0 or ry0) + 40, ry1 - 18), min(H - 10, ry1 + 18), False, float(ex0 or rx0), float(ex1 or rx1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
            if ex0 is None or ex1 is None or ey0 is None or ey1 is None or (ex1 - ex0) < 40 or (ey1 - ey0) < 40:
                continue
            sides_arg = None
            if idx_e == 2:
                sides_arg = tuple(rng.sample(["top", "bottom", "left", "right"], k=rng.choice([2, 3])))
            draw_enclosure_box(
                img, ex0, ey0, ex1, ey1, ekind, ethick, ink, rng,
                sides=sides_arg, outline_mask=outline_mask,
            )
            if sides_arg is None:
                enclosure_boxes.append((ex0, ey0, ex1, ey1, ekind))
            if rng.random() < 0.65:
                elbl = rng.choice(["SHIELD", "RF BLOCK", "RECTIFIER", "IF CAN", "MAIN PCB"])
                draw_text_pil_or_cv(img, elbl, (ex0 + ex1) // 2, max(12, ey0 - 10), size=14, bold=True, ink=ink, rng=rng, center=True)

        # 3) Dashed RF shield box tightly enclosing the `v_mid` inductor (leads cross top & bottom walls!)
        if rng.random() < 0.55:
            sb = draw_rf_shield_box_around_box(
                img, (v_mid.x1, v_mid.y1, v_mid.x2, v_mid.y2), wires, ink, rng,
                pad=9.0, kind="dashed", thickness=rng.uniform(1.5, 3.0),
                open_box=(rng.random() < 0.25), outline_mask=outline_mask,
                strict_guard_boxes=ws_guard_boxes,
            )
            if sb is not None:
                rf_shield_boxes.append(sb)

        # 4) Mechanical ganging line linking `v_left` and `v_mid` across clear horizontal corridor in `q_analog`
        if rng.random() < 0.60 and (v_mid.x1 - v_left.x2) >= 28.0:
            gp1 = (v_left.x2 + 5.0, vy_mid)
            gp2 = (v_mid.x1 - 5.0, vy_mid)
            if not _line_collides_parallel_wires(vy_mid, False, gp1[0], gp2[0], wires, 2.0, margin=8.0):
                gsegs = draw_mechanical_ganging_line(
                    img, gp1, gp2, max(1, min(3, base_stroke)), ink, rng,
                    double=(rng.random() < 0.25), jog=False, outline_mask=outline_mask,
                )
                ganging_lines_meta.extend(gsegs)

        # 5) Heavy PCB / sheet divider bar (`8..12 px`, Yamaha CR-620 style) strictly clear of border BJT strip (~16%)
        if rng.random() < 0.16:
            hbar_t = rng.randint(8, 12)
            if div_orient == "V":
                # Keep horizontal heavy bar strictly inside `[x_left, x_right]` so it NEVER hits the border BJT strip!
                bx_lo, bx_hi = int(round(x_left)), int(round(x_right))
                pref_hb = rng.choice([14, H - 14])
                hb_y = _find_clear_coord(pref_hb, 8, H - 8, False, float(bx_lo), float(bx_hi), wires, list(occupied_boxes) + ws_guard_boxes, float(hbar_t), margin=8.0, check_boxes=True)
                if hb_y is not None:
                    draw_heavy_divider_bar(img, bx_lo, hb_y, bx_hi, hb_y, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                    heavy_dividers_meta.append({"orient": "H", "coord": hb_y, "thickness": hbar_t})
            else:
                by_lo, by_hi = int(round(y_top)), int(round(y_bot))
                pref_vb = rng.choice([14, W - 14])
                hb_x = _find_clear_coord(pref_vb, 8, W - 8, True, float(by_lo), float(by_hi), wires, list(occupied_boxes) + ws_guard_boxes, float(hbar_t), margin=8.0, check_boxes=True)
                if hb_x is not None:
                    draw_heavy_divider_bar(img, hb_x, by_lo, hb_x, by_hi, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                    heavy_dividers_meta.append({"orient": "V", "coord": hb_x, "thickness": hbar_t})

        # 6) 2 compact Red / pink / blue / black decorative & DC voltage callout boxes (`[3V]`, `[0.7V]`, `[5.4V]`)
        annot_colors = [
            (38, 38, 225),    # red
            (145, 75, 235),   # pink
            (220, 105, 40),   # blue
            ink,              # classic black callout box
        ]
        rng.shuffle(annot_colors)
        annot_targets = [
            (int(round(x_left + (mid_x - x_left) * 0.45)), int(round(mid_y)), 68, 32),
            (int(round(mid_x)), int(round(y_top + (mid_y - y_top) * 0.45)), 46, 58),
        ]
        for idx_a, (acx, acy, aw_a, ah_a) in enumerate(annot_targets):
            acol = annot_colors[idx_a % len(annot_colors)]
            rx0 = max(8, acx - aw_a // 2)
            ry0 = max(8, acy - ah_a // 2)
            rx1 = min(W - 8, acx + aw_a // 2)
            ry1 = min(H - 8, acy + ah_a // 2)
            t_cb = 2
            sx0 = _find_clear_coord(rx0, max(6, rx0 - 10), rx0 + 10, True, float(ry0), float(ry1), wires, ws_guard_boxes, float(t_cb), margin=6.0, check_boxes=True)
            sx1 = _find_clear_coord(rx1, rx1 - 10, min(W - 6, rx1 + 10), True, float(ry0), float(ry1), wires, ws_guard_boxes, float(t_cb), margin=6.0, check_boxes=True)
            sy0 = _find_clear_coord(ry0, max(6, ry0 - 10), ry0 + 10, False, float(rx0), float(rx1), wires, ws_guard_boxes, float(t_cb), margin=6.0, check_boxes=True)
            sy1 = _find_clear_coord(ry1, ry1 - 10, min(H - 6, ry1 + 10), False, float(rx0), float(rx1), wires, ws_guard_boxes, float(t_cb), margin=6.0, check_boxes=True)
            if sx0 is None or sx1 is None or sy0 is None or sy1 is None or sx1 - sx0 < 24 or sy1 - sy0 < 18:
                continue
            cv2.rectangle(img, (sx0, sy0), (sx1, sy1), acol, t_cb, cv2.LINE_AA)
            cv2.rectangle(outline_mask, (sx0, sy0), (sx1, sy1), 255, t_cb, cv2.LINE_8)
            vtxt = rng.choice(["3V", "0.7V", "5.4V", "12.8V", "-19.2V", "0.6V", "24V", "+B", "TP1"])
            draw_text_pil_or_cv(img, vtxt, sx0 + 22, max(12, sy0 - 8), size=14, bold=True, ink=acol, rng=rng, center=True)
            callout_boxes_meta.append((sx0, sy0, sx1, sy1))

    # Optional translucent colored highlighter stripe along one global rail (real wire highlight -> `non_wire_outline == 0`!)
    if rng.random() < 0.45:
        ov = img.copy()
        hcol = rng.choice([(38, 38, 225), (145, 75, 235), (220, 105, 40)])
        cv2.line(ov, (int(round(x_left)), int(round(mid_y))), (int(round(x_right)), int(round(mid_y))), hcol, max(8, base_stroke * 3), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.34, img, 0.66, 0.0, dst=img)

    # Resolve ALL junctions & crossings (presets + auto sweep including diagonals; terminal posts excluded!)
    dedup_d = min(10.0, max(3.5, float(min(bus_pitch_h, bus_pitch_v)) - 0.5))
    jc_anns = resolve_intersections(
        img,
        wires,
        symbols,
        exclusion_discs,
        style,
        ink,
        rng,
        forced_crossing_prob=0.58,
        dedup_dist=dedup_d,
        preset_junctions=preset_junctions,
        preset_crossings=preset_crossings,
        include_diagonal=True,
    )

    # Capture EXACT 6-channel wire-field GT masks + comp_body_mask BEFORE text-over-wire & fade dropouts!
    wire_masks = build_wire_field_masks(
        H, W, wires, symbols, jc_anns, base_stroke,
        non_wire_outline=outline_mask,
        hollow_post_discs=hollow_post_discs,
    )

    # Collect junction/crossing coords so fades & text overlays keep key topology legible
    jc_pts: List[Tuple[float, float]] = [
        (float(a.keypoints[0][0]), float(a.keypoints[0][1]))
        for a in jc_anns
        if a.keypoints and a.keypoints[0][2] == KPT_VIS_VISIBLE
    ]

    # --- DISTRACTOR 3: Heavy text-crossing-wire & 90° L-corner grazing (GT stays 255 underneath!) ---
    text_over_wire_boxes: List[Tuple[int, int, int, int, str]] = []

    def _clear_of_symbols(px: float, py: float, pad: float = 10.0) -> bool:
        if any((b[0] - pad) <= px <= (b[2] + pad) and (b[1] - pad) <= py <= (b[3] + pad) for b in occupied_boxes):
            return False
        if any(math.hypot(px - hx, py - hy) <= (hr + pad + 14.0) for hx, hy, hr in hollow_post_discs):
            return False
        return True

    # (a) L-corner grazing: stamp text directly grazing 3-6 real 90° L-corners!
    rng.shuffle(l_corners)
    placed_lc = 0
    for lx, ly in l_corners:
        if placed_lc >= 5:
            break
        if lx < 28 or lx > W - 28 or ly < 28 or ly > H - 28:
            continue
        if not _clear_of_symbols(lx, ly, pad=6.0):
            continue
        txt = rng.choice(_WIRE_SPEC_LABELS)
        vert = rng.random() < 0.50
        ox = rng.randint(-4, 4)
        oy = rng.randint(-4, 4)
        fsize = rng.randint(13, 18)
        tb = draw_text_pil_or_cv(img, txt, int(round(lx + ox)), int(round(ly + oy)), size=fsize, bold=(rng.random() < 0.35), vertical=vert, ink=ink, rng=rng, center=True)
        text_over_wire_boxes.append((*tb, "L_corner"))
        placed_lc += 1

    # (b) Heavy text crossing horizontal & vertical wires directly (vertical text over H rails, horizontal over V!)
    long_h_wires = [w for w in wires if w.wire_channel == 0 and w.length >= 65.0]
    long_v_wires = [w for w in wires if w.wire_channel == 1 and w.length >= 65.0]
    rng.shuffle(long_h_wires)
    rng.shuffle(long_v_wires)

    def _stamp_text_on_wires(wire_list: Sequence[WireSeg], target_cnt: int, vertical_text: bool, tag: str):
        placed = 0
        for w in wire_list:
            if placed >= target_cnt:
                break
            for frac in (rng.uniform(0.22, 0.42), rng.uniform(0.58, 0.78)):
                if placed >= target_cnt:
                    break
                tx = w.x1 + (w.x2 - w.x1) * frac
                ty = w.y1 + (w.y2 - w.y1) * frac
                if tx < 26 or tx > W - 26 or ty < 26 or ty > H - 26:
                    continue
                if not _clear_of_symbols(tx, ty, pad=12.0):
                    continue
                if any(math.hypot(tx - jx, ty - jy) < 16.0 for jx, jy in jc_pts):
                    continue
                if any(tb[0] - 6 <= tx <= tb[2] + 6 and tb[1] - 6 <= ty <= tb[3] + 6 for tb in text_over_wire_boxes):
                    continue
                txt = rng.choice(_WIRE_SPEC_LABELS)
                fsize = rng.randint(13, 19)
                tb = draw_text_pil_or_cv(
                    img, txt, int(round(tx)), int(round(ty)),
                    size=fsize, bold=(rng.random() < 0.30), vertical=vertical_text, ink=ink, rng=rng, center=True,
                )
                text_over_wire_boxes.append((*tb, tag))
                placed += 1

    _stamp_text_on_wires(long_h_wires, target_cnt=5, vertical_text=True, tag="H_wire")
    _stamp_text_on_wires(long_v_wires, target_cnt=4, vertical_text=False, tag="V_wire")

    # Explicit Hard Negative #3: Standalone hyphenated labels (`CCT-IF-`, `R43-A`, `AF-AMP-1`, ...) — `non_wire_outline == 0`!
    hyphenated_label_boxes: List[Tuple[int, int, int, int]] = []
    for _ in range(3):
        for _try in range(12):
            hx = rng.randint(50, max(51, W - 50))
            hy = rng.randint(40, max(41, H - 40))
            if not _clear_of_symbols(float(hx), float(hy), pad=14.0):
                continue
            if int(outline_mask[max(0, hy - 14) : min(H, hy + 14), max(0, hx - 36) : min(W, hx + 36)].sum()) > 0:
                continue
            htxt = rng.choice(_HYPHENATED_VINTAGE_LABELS)
            hb = draw_text_pil_or_cv(img, htxt, hx, hy, size=rng.randint(13, 17), bold=False, ink=ink, rng=rng, center=True)
            hyphenated_label_boxes.append(hb)
            break

    # --- DISTRACTOR 4: Scan fade / photocopy ink dropouts (5-20 px gaps over real wires!) ---
    fade_boxes: List[Tuple[int, int, int, int, int]] = []
    fade_cands = [w for w in wires if w.length >= 44.0]
    rng.shuffle(fade_cands)
    target_fades = rng.randint(7, 11)
    for w in fade_cands:
        if len(fade_boxes) >= target_fades:
            break
        seg_len = w.length
        ux = (w.x2 - w.x1) / seg_len
        uy = (w.y2 - w.y1) / seg_len
        drop_len = rng.uniform(5.0, min(20.0, seg_len * 0.35))
        margin_end = max(14.0, 0.5 * drop_len + 6.0)
        if seg_len <= 2.0 * margin_end:
            continue
        t_center = rng.uniform(margin_end, seg_len - margin_end)
        fx = w.x1 + ux * t_center
        fy = w.y1 + uy * t_center
        if not _clear_of_symbols(fx, fy, pad=10.0):
            continue
        if any(math.hypot(fx - jx, fy - jy) < max(14.0, 0.5 * drop_len + 6.0) for jx, jy in jc_pts):
            continue
        if any(fb[0] - 8 <= fx <= fb[2] + 8 and fb[1] - 8 <= fy <= fb[3] + 8 for fb in fade_boxes):
            continue
        # Keep fade dropouts off non-wire outlines so dark outline ink never obscures the faded wire span
        pad_om = int(math.ceil(0.5 * drop_len)) + 6
        if int(outline_mask[max(0, int(fy) - pad_om) : min(H, int(fy) + pad_om), max(0, int(fx) - pad_om) : min(W, int(fx) + pad_om)].sum()) > 0:
            continue
        fx0, fy0 = fx - ux * 0.5 * drop_len, fy - uy * 0.5 * drop_len
        fx1, fy1 = fx + ux * 0.5 * drop_len, fy + uy * 0.5 * drop_len
        hw_f = max(2.0, w.thickness * 0.75 + rng.uniform(1.0, 2.0))
        fb = _apply_wire_fade_dropout(img, fx0, fy0, fx1, fy1, hw_f, bg_bgr, rng)
        fade_boxes.append((*fb, w.wire_channel))

    # Collect annotations (same YOLO-pose contract as `generate_scene`!)
    anns: List[Annotation] = []
    for sym in symbols:
        cid = CLASS_TO_ID[sym.comp_type]
        n_expected = 4 if sym.comp_type == "ind" else CLASS_PIN_COUNT[sym.comp_type]
        kps: List[Tuple[float, float, int]] = []
        for k in range(NUM_KEYPOINTS):
            if k < n_expected and k < len(sym.pins):
                kps.append((float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE))
            else:
                kps.append((0.0, 0.0, KPT_VIS_UNUSED))
        anns.append(Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps))
        if sym.ic_pin_anns:
            anns.extend(sym.ic_pin_anns)
    anns.extend(jc_anns)

    if apply_augmentations:
        img, anns, wire_masks = apply_scan_augmentations(img, anns, style, rng, wire_masks=wire_masks)

    if return_meta:
        meta = {
            "base_stroke": base_stroke,
            "domain": domain,
            "has_outlines": has_outlines,
            "dividers": dividers_meta,
            "enclosure_boxes": enclosure_boxes,
            "rf_shield_boxes": rf_shield_boxes,
            "ganging_lines": ganging_lines_meta,
            "heavy_dividers": heavy_dividers_meta,
            "callout_boxes": callout_boxes_meta,
            "border_transistor": border_transistor_meta,
            "gnd_row_boxes": gnd_row_boxes,
            "hyphenated_label_boxes": hyphenated_label_boxes,
            "text_over_wire_boxes": text_over_wire_boxes,
            "fade_boxes": fade_boxes,
            "l_corners": l_corners,
        }
        return img, anns, wire_masks, meta
    return img, anns, wire_masks


# ---------------------------------------------------------------------------
# YOLO-Pose Label Formatting & Verification Mosaic
# ---------------------------------------------------------------------------

def format_yolo_pose_lines(anns: List[Annotation], W: int, H: int) -> List[str]:
    lines: List[str] = []
    inv_w = 1.0 / float(W)
    inv_h = 1.0 / float(H)
    for a in anns:
        cx = max(0.0, min(1.0, 0.5 * (a.x1 + a.x2) * inv_w))
        cy = max(0.0, min(1.0, 0.5 * (a.y1 + a.y2) * inv_h))
        bw = max(1e-4, min(1.0, (a.x2 - a.x1) * inv_w))
        bh = max(1e-4, min(1.0, (a.y2 - a.y1) * inv_h))
        parts = [f"{a.class_id}", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
        for kx, ky, kv in a.keypoints:
            if kv == KPT_VIS_VISIBLE:
                parts.append(f"{max(0.0, min(1.0, kx * inv_w)):.6f}")
                parts.append(f"{max(0.0, min(1.0, ky * inv_h)):.6f}")
                parts.append(str(KPT_VIS_VISIBLE))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        lines.append(" ".join(parts))
    return lines


def draw_debug_overlay(img: np.ndarray, anns: List[Annotation]) -> np.ndarray:
    """Draw color-coded bboxes, class names, named pin keypoints, and right-hand-rule
    coil orientation arrows (`p0 -> p1` + bulge normal `b = (d_y, -d_x)`) for visual QC.
    """
    vis = img.copy()
    pin_colors = [(0, 0, 255), (255, 0, 0), (0, 175, 0), (210, 0, 210)]
    for a in anns:
        cname = CLASS_NAMES[a.class_id]
        x1, y1, x2, y2 = int(round(a.x1)), int(round(a.y1)), int(round(a.x2)), int(round(a.y2))
        if a.class_id == JUNCTION_CLASS_ID:
            col = (0, 185, 0)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            kx, ky, kv = a.keypoints[0]
            if kv == KPT_VIS_VISIBLE:
                cv2.circle(vis, (int(round(kx)), int(round(ky))), 4, col, -1)
        elif a.class_id == CROSSING_CLASS_ID:
            col = (0, 0, 230)
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            kx, ky, kv = a.keypoints[0]
            if kv == KPT_VIS_VISIBLE:
                ix, iy = int(round(kx)), int(round(ky))
                cv2.line(vis, (ix - 5, iy - 5), (ix + 5, iy + 5), col, 2)
                cv2.line(vis, (ix - 5, iy + 5), (ix + 5, iy - 5), col, 2)
        else:
            col = (210, 90, 210) if a.class_id == IC_PIN_CLASS_ID else ((60, 200, 110) if a.class_id == CRYSTAL_CLASS_ID else (230, 110, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
            lbl_txt = cname
            if a.class_id == IND_CLASS_ID and a.keypoints[0][2] == KPT_VIS_VISIBLE and a.keypoints[1][2] == KPT_VIS_VISIBLE:
                p0 = (a.keypoints[0][0], a.keypoints[0][1])
                p1 = (a.keypoints[1][0], a.keypoints[1][1])
                rot_tag = coil_orientation_from_pins(p0, p1)
                n_vis = sum(1 for _, _, kv in a.keypoints if kv == KPT_VIS_VISIBLE)
                lbl_txt = f"ind {rot_tag} {n_vis}p"
                # Directed p0 -> p1 arrow (cyan/teal)
                cv2.arrowedLine(
                    vis,
                    (int(round(p0[0])), int(round(p0[1]))),
                    (int(round(p1[0])), int(round(p1[1]))),
                    (200, 180, 0),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.22,
                )
                # Bulge normal arrow b = (d_y, -d_x) from chord midpoint (bright orange)
                bx, by = coil_bulge_normal_from_pins(p0, p1)
                mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
                arrow_len = max(16.0, min(26.0, 0.35 * math.hypot(p1[0] - p0[0], p1[1] - p0[1])))
                cv2.arrowedLine(
                    vis,
                    (int(round(mx)), int(round(my))),
                    (int(round(mx + bx * arrow_len)), int(round(my + by * arrow_len))),
                    (0, 130, 255),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.35,
                )
            cv2.putText(vis, lbl_txt, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
            pnames = IND_PIN_NAMES if cname == "ind" else CLASS_PIN_NAMES[cname]
            for idx, (kx, ky, kv) in enumerate(a.keypoints):
                if kv == KPT_VIS_VISIBLE:
                    pc = pin_colors[idx % len(pin_colors)]
                    ix, iy = int(round(kx)), int(round(ky))
                    cv2.circle(vis, (ix, iy), 4, pc, -1)
                    if idx < len(pnames):
                        cv2.putText(vis, pnames[idx], (ix + 4, iy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, pc, 1, cv2.LINE_AA)
    return vis


def save_coil_verification_mosaic(out_path: Path, base_seed: int = 202601) -> Path:
    """Render a 4x4 (16-panel) visual verification mosaic of synthetic coils & multi-winding
    transformers with `(p0, p1, tap1, tap2)` keypoints, directed `p0 -> p1` arrows, and
    bulge-normal `b = (d_y, -d_x)` arrows drawn on every winding.
    """
    cell_w, cell_h = 420, 340
    ink = (14, 14, 14)

    def _sym_to_ann(sym: PlacedSymbol) -> Annotation:
        cid = CLASS_TO_ID[sym.comp_type]
        n_exp = 4 if sym.comp_type == "ind" else CLASS_PIN_COUNT[sym.comp_type]
        kps = [
            (float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE)
            if (k < n_exp and k < len(sym.pins))
            else (0.0, 0.0, KPT_VIS_UNUSED)
            for k in range(NUM_KEYPOINTS)
        ]
        return Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps)

    def _draw_ext_stubs(img_p: np.ndarray, syms: Sequence[PlacedSymbol], stroke_p: int = 2):
        for s in syms:
            for (px, py), (dx, dy) in zip(s.pins, s.pin_dirs):
                cv2.line(
                    img_p,
                    (int(round(px)), int(round(py))),
                    (int(round(px + dx * 24.0)), int(round(py + dy * 24.0))),
                    ink,
                    stroke_p,
                    cv2.LINE_AA,
                )

    def _make_panel(title: str, fn, seed_i: int) -> np.ndarray:
        rng_p = random.Random(seed_i)
        raw_w, raw_h = 360, 320
        raw_canvas = np.full((raw_h, raw_w, 3), 252, dtype=np.uint8)
        syms, extra_wires = fn(raw_canvas, rng_p, raw_w * 0.5, raw_h * 0.5)
        for w in extra_wires:
            cv2.line(raw_canvas, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)
        _draw_ext_stubs(raw_canvas, syms, stroke_p=2)
        anns_p = [_sym_to_ann(s) for s in syms]

        # Zoom tightly around the rendered ink/symbols so every loop, core bar, tap, and arrow is huge & crisp!
        bx0 = min(a.x1 for a in anns_p)
        by0 = min(a.y1 for a in anns_p)
        bx1 = max(a.x2 for a in anns_p)
        by1 = max(a.y2 for a in anns_p)
        # Include shield box / arrows / stubs by checking ink bounds
        ink_ys, ink_xs = np.where(cv2.cvtColor(raw_canvas, cv2.COLOR_BGR2GRAY) < 220)
        if len(ink_xs) > 0:
            bx0 = min(bx0, float(ink_xs.min()))
            by0 = min(by0, float(ink_ys.min()))
            bx1 = max(bx1, float(ink_xs.max()))
            by1 = max(by1, float(ink_ys.max()))
        pad = 22.0
        cx0 = max(0, int(math.floor(bx0 - pad)))
        cy0 = max(0, int(math.floor(by0 - pad)))
        cx1 = min(raw_w, int(math.ceil(bx1 + pad)))
        cy1 = min(raw_h, int(math.ceil(by1 + pad)))
        crop = raw_canvas[cy0:cy1, cx0:cx1]
        ch, cw = crop.shape[:2]

        header_h = 30
        avail_w = cell_w - 20
        avail_h = cell_h - header_h - 16
        scale = min(2.45, avail_w / max(1.0, float(cw)), avail_h / max(1.0, float(ch)))
        nw = max(1, int(round(cw * scale)))
        nh = max(1, int(round(ch * scale)))
        zoomed = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)

        panel = np.full((cell_h, cell_w, 3), 252, dtype=np.uint8)
        ox = (cell_w - nw) // 2
        oy = header_h + (cell_h - header_h - nh) // 2
        panel[oy : oy + nh, ox : ox + nw] = zoomed

        scaled_anns: List[Annotation] = []
        for a in anns_p:
            nkps = [
                ((kx - cx0) * scale + ox, (ky - cy0) * scale + oy, kv) if kv == KPT_VIS_VISIBLE else (0.0, 0.0, KPT_VIS_UNUSED)
                for (kx, ky, kv) in a.keypoints
            ]
            scaled_anns.append(
                Annotation(
                    a.class_id,
                    (a.x1 - cx0) * scale + ox,
                    (a.y1 - cy0) * scale + oy,
                    (a.x2 - cx0) * scale + ox,
                    (a.y2 - cy0) * scale + oy,
                    nkps,
                )
            )

        vis = draw_debug_overlay(panel, scaled_anns)
        cv2.rectangle(vis, (0, 0), (cell_w - 1, header_h - 1), (235, 238, 244), -1)
        cv2.putText(vis, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.rectangle(vis, (0, 0), (cell_w - 1, cell_h - 1), (170, 175, 185), 1)
        return vis

    panel_specs = [
        # Row 1: Standalone 2-pin across ALL 4 rotations & ALL 4 styles + standalone core bars
        ("1. 2-pin R0 | semicircular + iron core", lambda im, r, x, y: ([render_ind(im, x, y, "V", "classic_gif", 2, ink, r, rot_deg=0, n_taps=0, coil_style="semicircular", n_loops=5, core_kind="double_bar")], [])),
        ("2. 2-pin R90 | tight_scalloped + dashed", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=0, coil_style="tight_scalloped", n_loops=4, core_kind="dashed")], [])),
        ("3. 2-pin R180 | cursive + tuning arrow", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=0, coil_style="cursive", n_loops=5, core_kind="tuning_arrow")], [])),
        ("4. 2-pin R270 | elongated_if (air)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "pioneer", 2, ink, r, rot_deg=270, n_taps=0, coil_style="elongated_if", n_loops=6, core_kind="none")], [])),
        # Row 2: Standalone 3-pin tapped across ALL 4 rotations (spine & bulge taps, center & off-center)
        ("5. 3-pin R0 | center tap (spine)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=0, n_taps=1, coil_style="semicircular", n_loops=4, tap_sides=[-1.0], core_kind="none")], [])),
        ("6. 3-pin R90 | off-center tap (bulge)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=1, coil_style="tight_scalloped", n_loops=5, tap_sides=[+1.0], core_kind="none")], [])),
        ("7. 3-pin R180 | tap (bulge, cursive)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=1, coil_style="cursive", n_loops=5, tap_sides=[+1.0], core_kind="none")], [])),
        ("8. 3-pin R270 | tap (spine, side_exit)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "yamaha", 2, ink, r, rot_deg=270, n_taps=1, coil_style="semicircular", n_loops=6, lead_style="side_exit", tap_sides=[-1.0], core_kind="none")], [])),
        # Row 3: Standalone 4-pin dual-tapped across ALL 4 rotations (spine, bulge, mixed!)
        ("9. 4-pin R0 | dual-tap (spine)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=0, n_taps=2, coil_style="semicircular", n_loops=6, tap_sides=[-1.0, -1.0], core_kind="none")], [])),
        ("10. 4-pin R90 | dual-tap (bulge)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "mixed_dense", 2, ink, r, rot_deg=90, n_taps=2, coil_style="tight_scalloped", n_loops=6, tap_sides=[+1.0, +1.0], core_kind="none")], [])),
        ("11. 4-pin R180 | dual-tap (mixed)", lambda im, r, x, y: ([render_ind(im, x, y, "V", "pioneer", 2, ink, r, rot_deg=180, n_taps=2, coil_style="cursive", n_loops=6, tap_sides=[-1.0, +1.0], core_kind="none")], [])),
        ("12. 4-pin R270 | dual-tap (elongated)", lambda im, r, x, y: ([render_ind(im, x, y, "H", "pioneer", 2, ink, r, rot_deg=270, n_taps=2, coil_style="elongated_if", n_loops=7, tap_sides=[-1.0, -1.0], core_kind="none")], [])),
        # Row 4: Multi-winding transformers & IF cans (2W/3W, V/H, ALL 4 core types, shield, tuning cap!)
        ("13. 2W Vert Iron | R0<->R180 CT sec", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "classic_gif", 2, ink, r, n_windings=2, core_style="iron_double", shield_box=False, add_tuning_cap=False, base_rot_deg=0, force_tap_counts=[0, 1])[:2]),
        ("14. 2W Horiz Ferrite | R90<->R270 tap", lambda im, r, x, y: render_transformer_assembly(im, x, y, "H", "mixed_dense", 2, ink, r, n_windings=2, core_style="ferrite_dashed", shield_box=False, add_tuning_cap=False, base_rot_deg=90, force_tap_counts=[1, 0])[:2]),
        ("15. 2W IF Can | Slug+Shield+TuneCap", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "pioneer", 2, ink, r, n_windings=2, core_style="tuning_slug", shield_box=True, add_tuning_cap=True, base_rot_deg=0, force_tap_counts=[0, 1])[:2]),
        ("16. 3W Split-Sec | Air Core + Taps", lambda im, r, x, y: render_transformer_assembly(im, x, y, "V", "pioneer", 2, ink, r, n_windings=3, core_style="air", shield_box=True, add_tuning_cap=False, base_rot_deg=0, force_tap_counts=[2, 0, 1], triple_parallel_mode=False)[:2]),
    ]

    panels = [_make_panel(title, fn, base_seed + idx * 31) for idx, (title, fn) in enumerate(panel_specs)]
    rows = [np.hstack(panels[r * 4 : (r + 1) * 4]) for r in range(4)]
    grid = np.vstack(rows)

    # Top legend strip
    legend_h = 38
    legend = np.full((legend_h, grid.shape[1], 3), 245, dtype=np.uint8)
    cv2.putText(
        legend,
        "Synthetic Independent Coil-Winding Verification (Class 3 `ind`, ZERO Class 4)  |  p0=Red  p1=Blue  tap1=Green  tap2=Magenta  |  Cyan=p0->p1  Orange=Bulge Normal b=(dy,-dx)",
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    out = np.vstack([legend, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


def save_sample_mosaic(out_path: Path, base_seed: int = 100001):
    """Render a 2x2 annotated verification mosaic covering all archetypes."""
    archetypes = ["pioneer", "pioneer", "classic_gif", "mixed_dense"]
    cell_w, cell_h = 840, 680
    panels = []
    for i, arch in enumerate(archetypes):
        im, anns = generate_scene(base_seed + i * 17, archetype=arch)
        vis = draw_debug_overlay(im, anns)
        # Fit into (cell_w, cell_h) preserving aspect ratio
        h, w = vis.shape[:2]
        scale = min(cell_w / w, cell_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(vis, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.full((cell_h, cell_w, 3), 240, dtype=np.uint8)
        ox, oy = (cell_w - nw) // 2, (cell_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized
        cv2.putText(canvas, f"{arch} ({len(anns)} objs)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2, cv2.LINE_AA)
        panels.append(canvas)

    top = np.hstack([panels[0], panels[1]])
    bot = np.hstack([panels[2], panels[3]])
    grid = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)


def save_wire_masks_mosaic(
    out_path: Path,
    base_seed: int = 303007,
    *,
    stroke_w: Optional[int] = None,
    apply_augmentations: bool = True,
) -> Path:
    """Render a crisp 2x4 visual inspection mosaic of a `generate_wire_specialist_sample` tile:
      Row 0: (RGB Scan | wire_H | wire_V | wire_diag)
      Row 1: (junction + crossing | non_wire_outline | comp_body_mask | Wires vs Outline + Crossings)
    Each mask panel blends bright binary mask pixels over a subtle 24% ghost of the RGB scan
    so pixel-exact alignment across text, fades, dash-dot dividers, shield boxes, and slight skew
    is immediately verifiable.
    """
    img, anns, wm = generate_wire_specialist_sample(
        base_seed, stroke_w=stroke_w, apply_augmentations=apply_augmentations, include_outlines=True
    )
    H, W = img.shape[:2]

    # Subtle faded grayscale ghost background for instant alignment inspection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ghost_l = np.clip(255.0 - (255.0 - gray.astype(np.float32)) * 0.24, 0, 255).astype(np.uint8)
    ghost_bgr = cv2.cvtColor(ghost_l, cv2.COLOR_GRAY2BGR)

    def _overlay_single(mask: np.ndarray, bgr_col: Tuple[int, int, int]) -> np.ndarray:
        vis = ghost_bgr.copy()
        vis[mask > 0] = bgr_col
        return vis

    vis_h = _overlay_single(wm["wire_H"], (210, 60, 0))                # vivid blue-cyan
    vis_v = _overlay_single(wm["wire_V"], (185, 0, 185))               # vivid magenta
    vis_d = _overlay_single(wm["wire_diag"], (0, 125, 245))            # vivid orange
    vis_jc = ghost_bgr.copy()
    vis_jc[wm["junction"] > 0] = (0, 185, 0)                           # vivid green = junction
    vis_jc[wm["crossing"] > 0] = (0, 0, 235)                           # vivid red = crossing
    vis_out = _overlay_single(wm["non_wire_outline"], (195, 175, 0))   # vivid teal-cyan
    vis_cb = _overlay_single(wm["comp_body_mask"], (190, 95, 40))      # steel blue

    wire_any = (wm["wire_H"] > 0) | (wm["wire_V"] > 0) | (wm["wire_diag"] > 0)
    out_any = wm["non_wire_outline"] > 0
    vis_cmp = ghost_bgr.copy()
    vis_cmp[wire_any] = (210, 80, 0)                                   # blue = electrical wires
    vis_cmp[out_any] = (0, 0, 225)                                     # red = non_wire_outline
    vis_cmp[wire_any & out_any] = (0, 230, 255)                        # bright yellow = wire-over-outline crossings!

    panel_specs = [
        (f"1. RGB Scan ({W}x{H}, {len(anns)} objs)", img),
        (f"2. Ch0: wire_H ({int((wm['wire_H'] > 0).sum()):,} px)", vis_h),
        (f"3. Ch1: wire_V ({int((wm['wire_V'] > 0).sum()):,} px)", vis_v),
        (f"4. Ch2: wire_diag ({int((wm['wire_diag'] > 0).sum()):,} px)", vis_d),
        (
            f"5. Ch3 Junc(G:{int((wm['junction'] > 0).sum()):,}) + Ch4 Cross(R:{int((wm['crossing'] > 0).sum()):,})",
            vis_jc,
        ),
        (f"6. Ch5: non_wire_outline ({int((wm['non_wire_outline'] > 0).sum()):,} px)", vis_out),
        (f"7. comp_body_mask ({int((wm['comp_body_mask'] > 0).sum()):,} px)", vis_cb),
        (f"8. Wire(B) vs Outline(R) | X-over(Y:{int((wire_any & out_any).sum()):,})", vis_cmp),
    ]

    header_h = 30
    cell_w = max(520, min(580, W))
    scale = cell_w / float(W)
    cell_h = int(round(H * scale))
    interp = cv2.INTER_NEAREST if scale != 1.0 else cv2.INTER_AREA

    rendered: List[np.ndarray] = []
    for idx_p, (title, p_img) in enumerate(panel_specs):
        p_interp = cv2.INTER_AREA if idx_p == 0 else interp
        resized = cv2.resize(p_img, (cell_w, cell_h), interpolation=p_interp) if (cell_w != W or cell_h != H) else p_img.copy()
        panel = np.full((cell_h + header_h, cell_w, 3), 240, dtype=np.uint8)
        panel[header_h:, :] = resized
        cv2.putText(panel, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.rectangle(panel, (0, 0), (cell_w - 1, cell_h + header_h - 1), (160, 165, 175), 1)
        rendered.append(panel)

    row0 = np.hstack(rendered[0:4])
    row1 = np.hstack(rendered[4:8])
    grid = np.vstack([row0, row1])

    legend_h = 36
    legend = np.full((legend_h, grid.shape[1], 3), 248, dtype=np.uint8)
    cv2.putText(
        legend,
        f"Phase 2A Wire-Field 6-Ch GT + comp_body_mask Verification (seed={base_seed})  |  Blue=wire_H  Magenta=wire_V  Orange=wire_diag  Green=junc  Red=cross  Teal=non_wire_outline  Yellow=wire-over-outline crossing",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (25, 25, 25),
        1,
        cv2.LINE_AA,
    )
    out = np.vstack([legend, grid])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


# ---------------------------------------------------------------------------
# Multiprocessing Worker & Main Driver
# ---------------------------------------------------------------------------

def _worker_generate_one(task: Tuple[int, str, str, str]) -> List[int]:
    seed, img_path, lbl_path, kind = task
    if kind == "coil_specialist":
        img, anns = generate_coil_specialist_sample(seed)
    else:
        img, anns = generate_scene(seed)
    H, W = img.shape[:2]
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    lines = format_yolo_pose_lines(anns, W, H)
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return [a.class_id for a in anns]


def write_data_yaml(out_dir: Path):
    lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"kpt_shape: [{NUM_KEYPOINTS}, 3]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for idx, name in enumerate(CLASS_NAMES):
        lines.append(f"  {idx}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ingest_gemini_ic_tiles(
    gemini_dir: Path,
    out_dir: Path,
    counts: List[int],
    copies_per_tile: int = 16,
    seed: int = 2026,
) -> Tuple[int, int]:
    """
    Mix augmented copies of Gemini-generated + distilled IC training tiles into
    `out_dir/images/{train,val}` and `out_dir/labels/{train,val}` (crop/pad/scale,
    stroke erosion/dilation, paper contrast, stipple/scan grain augmentations).
    """
    img_dir = gemini_dir / "images"
    lbl_dir = gemini_dir / "labels_distilled"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        return 0, 0

    rng = random.Random(seed)
    imgs = sorted(img_dir.glob("*.png"))
    added_tr, added_val = 0, 0

    for img_p in imgs:
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if not lbl_p.exists():
            continue
        base_bgr = cv2.imread(str(img_p))
        if base_bgr is None:
            continue
        bh, bw = base_bgr.shape[:2]
        raw_objs = []
        for ln in lbl_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) != 17:
                continue
            cid = int(parts[0])
            cx, cy, w_n, h_n = [float(v) for v in parts[1:5]]
            kps = [(float(parts[5 + 3 * k]), float(parts[6 + 3 * k]), int(parts[7 + 3 * k])) for k in range(4)]
            raw_objs.append((cid, cx * bw, cy * bh, w_n * bw, h_n * bh, kps))
        if not raw_objs:
            continue

        # Save 1 clean copy to val + `copies_per_tile` diverse augmented copies to train
        for copy_idx in range(copies_per_tile + 1):
            is_val = (copy_idx == 0)
            split = "val" if is_val else "train"
            if is_val:
                aug_img = base_bgr.copy()
                ox, oy, nw, nh = 0, 0, bw, bh
            else:
                # Random canvas pad/crop (simulating full-sheet tiling offsets & aspect shifts)
                pad_l = rng.randint(0, int(bw * 0.14))
                pad_r = rng.randint(0, int(bw * 0.14))
                pad_t = rng.randint(0, int(bh * 0.18))
                pad_b = rng.randint(0, int(bh * 0.18))
                padded = cv2.copyMakeBorder(base_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                ph, pw = padded.shape[:2]
                # Mild random crop keeping central IC cleanly inside
                crop_x0 = rng.randint(0, max(0, int(pw * 0.08)))
                crop_y0 = rng.randint(0, max(0, int(ph * 0.08)))
                crop_x1 = pw - rng.randint(0, max(0, int(pw * 0.08)))
                crop_y1 = ph - rng.randint(0, max(0, int(ph * 0.08)))
                aug_img = padded[crop_y0:crop_y1, crop_x0:crop_x1].copy()
                ox = pad_l - crop_x0
                oy = pad_t - crop_y0
                nh, nw = aug_img.shape[:2]

                # Vintage ink/scan realism augmentations
                if rng.random() < 0.35:
                    # Slight stroke thickening (erode dark ink) like 600 DPI Pioneer scans
                    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                    aug_img = cv2.erode(aug_img, k, iterations=1)
                elif rng.random() < 0.25:
                    aug_img = cv2.GaussianBlur(aug_img, (3, 3), 0.65)
                if rng.random() < 0.35:
                    # Faint halftone stipple band overlay
                    sx0 = rng.randint(0, max(1, nw - 80))
                    sw = rng.randint(40, min(140, nw - sx0))
                    aug_img[::5, sx0 : sx0 + sw : 5] = np.minimum(aug_img[::5, sx0 : sx0 + sw : 5], 175)
                if rng.random() < 0.35:
                    alpha = rng.uniform(0.90, 1.08)
                    beta = rng.uniform(-12, 8)
                    aug_img = np.clip(aug_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

            out_lines: List[str] = []
            for cid, ocx, ocy, obw, obh, kps in raw_objs:
                x0 = max(0.0, min(float(nw), ocx - obw * 0.5 + ox))
                y0 = max(0.0, min(float(nh), ocy - obh * 0.5 + oy))
                x1 = max(0.0, min(float(nw), ocx + obw * 0.5 + ox))
                y1 = max(0.0, min(float(nh), ocy + obh * 0.5 + oy))
                if (x1 - x0) < 6.0 or (y1 - y0) < 6.0:
                    continue
                ncx = 0.5 * (x0 + x1) / nw
                ncy = 0.5 * (y0 + y1) / nh
                nbw = (x1 - x0) / nw
                nbh = (y1 - y0) / nh
                kp_tokens = []
                for kxn, kyn, kv in kps:
                    if kv > 0:
                        kx = (kxn * bw + ox) / nw
                        ky = (kyn * bh + oy) / nh
                        if 0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0:
                            kp_tokens.append(f"{kx:.6f} {ky:.6f} {kv}")
                        else:
                            kp_tokens.append("0.000000 0.000000 0")
                    else:
                        kp_tokens.append("0.000000 0.000000 0")
                out_lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f} " + " ".join(kp_tokens))
                counts[cid] += 1

            if not out_lines:
                continue
            stem = f"gemini_{img_p.stem}_{copy_idx:02d}"
            cv2.imwrite(str(out_dir / "images" / split / f"{stem}.png"), aug_img)
            (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            if is_val:
                added_val += 1
            else:
                added_tr += 1

    return added_tr, added_val


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic vintage schematic YOLOv11-pose dataset.")
    parser.add_argument("--train", type=int, default=2800, help="Number of training tiles")
    parser.add_argument("--val", type=int, default=300, help="Number of validation tiles")
    parser.add_argument("--out", type=str, default=str(REPO_ROOT / "training" / "scratch" / "synth_scenes"), help="Output directory")
    parser.add_argument("--mosaic", type=str, default=str(REPO_ROOT / "training" / "scratch" / "synth_scenes" / "sample_mosaic.png"), help="2x2 verification mosaic path")
    parser.add_argument("--coil-specialist", nargs="?", const=400, default=0, type=int, help="Number of dedicated coil-specialist training tiles to mix in (+10%% val)")
    parser.add_argument("--coil-mosaic", type=str, default="", help="Optional path to save 4x4 coil & transformer verification mosaic")
    parser.add_argument("--gemini-ic-dir", type=str, default=str(REPO_ROOT / "training" / "sources" / "synth_ic_tiles"), help="Optional Gemini-generated IC tile dir to blend")
    parser.add_argument("--gemini-copies", type=int, default=18, help="Augmented train copies per Gemini IC tile")
    parser.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 8) - 2)), help="Parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed")
    parser.add_argument("--clean", action="store_true", help="Remove existing dataset output dir before generating")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.train):
        stem = f"train_{i:05d}"
        tasks.append((
            args.seed + i * 31 + 1,
            str(out_dir / "images" / "train" / f"{stem}.png"),
            str(out_dir / "labels" / "train" / f"{stem}.txt"),
            "train",
        ))
    for i in range(args.val):
        stem = f"val_{i:05d}"
        tasks.append((
            args.seed + 1_000_000 + i * 37 + 7,
            str(out_dir / "images" / "val" / f"{stem}.png"),
            str(out_dir / "labels" / "val" / f"{stem}.txt"),
            "val",
        ))
    if args.coil_specialist > 0:
        n_cs_train = int(args.coil_specialist)
        n_cs_val = max(1, n_cs_train // 10)
        for i in range(n_cs_train):
            stem = f"coil_spec_train_{i:05d}"
            tasks.append((
                args.seed + 2_000_000 + i * 41 + 13,
                str(out_dir / "images" / "train" / f"{stem}.png"),
                str(out_dir / "labels" / "train" / f"{stem}.txt"),
                "coil_specialist",
            ))
        for i in range(n_cs_val):
            stem = f"coil_spec_val_{i:05d}"
            tasks.append((
                args.seed + 3_000_000 + i * 43 + 17,
                str(out_dir / "images" / "val" / f"{stem}.png"),
                str(out_dir / "labels" / "val" / f"{stem}.txt"),
                "coil_specialist",
            ))

    counts = [0] * len(CLASS_NAMES)
    total = len(tasks)
    print(f"Generating {args.train} train + {args.val} val (+{args.coil_specialist} coil-specialist) = {total} tiles using {args.workers} workers...")

    if args.workers <= 1:
        for idx, task in enumerate(tasks, 1):
            for cid in _worker_generate_one(task):
                counts[cid] += 1
            if idx % 250 == 0 or idx == total:
                print(f"  [{idx}/{total}] elapsed {time.time() - t0:.1f}s", flush=True)
    else:
        with mp.Pool(processes=args.workers) as pool:
            for idx, cids in enumerate(pool.imap_unordered(_worker_generate_one, tasks, chunksize=16), 1):
                for cid in cids:
                    counts[cid] += 1
                if idx % 500 == 0 or idx == total:
                    print(f"  [{idx}/{total}] elapsed {time.time() - t0:.1f}s", flush=True)

    if args.gemini_ic_dir:
        gtr, gval = _ingest_gemini_ic_tiles(
            Path(args.gemini_ic_dir),
            out_dir,
            counts,
            copies_per_tile=args.gemini_copies,
            seed=args.seed + 777,
        )
        if gtr or gval:
            print(f"  Blended Gemini IC tiles: +{gtr} train, +{gval} val from {args.gemini_ic_dir}")

    write_data_yaml(out_dir)
    save_sample_mosaic(Path(args.mosaic), base_seed=args.seed + 99991)
    if args.coil_mosaic:
        save_coil_verification_mosaic(Path(args.coil_mosaic), base_seed=args.seed + 202601)

    dt = time.time() - t0
    print(f"\nDone in {dt:.1f}s ({total / max(0.1, dt):.1f} tiles/s).")
    print(f"Dataset YAML: {out_dir / 'data.yaml'}")
    print(f"Sample mosaic: {args.mosaic}")
    print("\nPer-class instance counts (train + val):")
    for cid, name in enumerate(CLASS_NAMES):
        print(f"  {cid:2d} {name:12s}: {counts[cid]:6d}")
    print(f"  TOTAL          : {sum(counts):6d}")


if __name__ == "__main__":
    main()
