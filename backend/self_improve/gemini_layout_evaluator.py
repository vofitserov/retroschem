"""
Gemini API Layout Evaluator & High-Clarity Side-by-Side Schematic Comparison Renderer.

Renders an original vintage schematic tile alongside a crisp, spatially-aligned vector
rendering of our extracted `SchematicModel` (supporting all discrete components, ICs &
triangular op-amps with numbered pins, 2-pin & 3-pin crystals/ceramic filters, external
ports, grounds, wires, junction dots, net labels, refdes, and values), then calls Gemini
(`gemini-4-neon` via Vertex AI ADC) with a strict JSON response schema to quantify layout
quality and surface prioritized model & algorithmic fixes.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import json
import logging
import math
import os
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from backend.models import ComponentModel, SchematicModel
from backend.netlist import ExtractedTopology, extract_topology
from backend.vintage_library import (
    SYMBOL_LIBRARY,
    get_component_world_bbox,
    get_component_world_pins,
    transform_point,
)

_log = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL: str = "gemini-4-neon"
DEFAULT_GEMINI_PROJECT: str = "vofitserov-retroschem-test"
DEFAULT_GEMINI_LOCATION: str = "global"
DEFAULT_TIMEOUT_MS: int = 180_000


# ---------------------------------------------------------------------------
# Strict Structured Output Schemas (Gemini JSON Response Schema)
# ---------------------------------------------------------------------------

ICPinErrorType = Literal[
    "missing_pin",
    "extra_pin",
    "wrong_pin_number",
    "bad_pin_position",
    "shorted_pins",
]

WireRoutingErrorType = Literal[
    "short_circuit",
    "missing_wire",
    "bad_elbow",
    "wire_through_component",
    "dangling_stub",
    "fake_ext_port_on_dot",
]

ActionableFixCategory = Literal["model", "algorithm"]


class MissingComponentError(BaseModel):
    type: str = Field(
        description=(
            "Component type missed in GENERATED LAYOUT: res, varres, cap, polcap, varcap, "
            "ind, ind_tapped, transformer, crystal, diode, zener, npn, pnp, njf, pjf, "
            "nmos, pmos, ic, opamp, antenna, voltage, gnd."
        )
    )
    refdes: str = Field(default="", description="Printed RefDes on original scan if visible, else empty string.")
    value: str = Field(default="", description="Printed value or part number if visible, else empty string.")
    region_hint: str = Field(
        default="",
        description="Concise spatial location on the tile (e.g. 'upper-left near Q401 pin 2', 'center-right').",
    )


class WrongComponentError(BaseModel):
    predicted: str = Field(description="Predicted type or false-positive symbol shown in GENERATED LAYOUT.")
    expected: str = Field(description="True component type on ORIGINAL SCAN, or 'none' if false positive.")
    refdes: str = Field(default="", description="RefDes if applicable, else empty string.")
    reason: str = Field(default="", description="Short factual reason (e.g. 'polcap classified as cap', 'crystal misread as cap').")


class ICPinError(BaseModel):
    ic_refdes: str = Field(default="", description="RefDes/part of the IC or op-amp (e.g. 'Q401/RC4558', 'IC701').")
    error_type: ICPinErrorType = Field(
        description="One of: missing_pin, extra_pin, wrong_pin_number, bad_pin_position, shorted_pins."
    )
    details: str = Field(description="Specific pin number(s), side, and observed mismatch vs original scan.")


class WireRoutingError(BaseModel):
    error_type: WireRoutingErrorType = Field(
        description=(
            "One of: short_circuit, missing_wire, bad_elbow, wire_through_component, "
            "dangling_stub, fake_ext_port_on_dot."
        )
    )
    details: str = Field(description="Specific pins, nets, or spatial region where the routing error occurs.")


class LabelError(BaseModel):
    refdes_pred: str = Field(default="", description="RefDes rendered in GENERATED LAYOUT (or empty if missing).")
    refdes_expected: str = Field(default="", description="RefDes visibly printed on ORIGINAL SCAN.")
    value_pred: str = Field(default="", description="Value/part number in GENERATED LAYOUT (or empty).")
    value_expected: str = Field(default="", description="Value/part number visibly printed on ORIGINAL SCAN.")


class ActionableFix(BaseModel):
    category: ActionableFixCategory = Field(
        description="'model' for detector/keypoint/OCR training fixes, or 'algorithm' for tracing/pin/port/OCR postprocessing."
    )
    target: str = Field(
        description="Concrete target class, component, or pipeline stage (e.g. 'crystal', 'ic_pin', 'graph_tracer', 'external_ports', 'ocr_annotator')."
    )
    description: str = Field(description="Concrete, prioritized fix that would improve this tile's layout score.")


class LayoutEvalResult(BaseModel):
    summary: str = Field(
        default="",
        description="Concise 1-2 sentence electrical & visual verdict comparing GENERATED LAYOUT against ORIGINAL SCAN.",
    )
    overall_layout_score: float = Field(ge=0.0, le=100.0, description="Calibrated overall layout fidelity score (0-100).")
    component_accuracy_score: float = Field(ge=0.0, le=100.0, description="Component recall, classification & orientation accuracy (0-100).")
    ic_pin_accuracy_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="IC/op-amp pin count, numbering, side placement & connectivity score (0-100), or null if tile has NO IC/op-amp.",
    )
    wire_routing_score: float = Field(ge=0.0, le=100.0, description="Wire connectivity, junctions, crossings, clean routing & external-port hygiene (0-100).")
    labeling_score: float = Field(ge=0.0, le=100.0, description="RefDes, part number, nominal value & net label accuracy (0-100).")
    missing_components: List[MissingComponentError] = Field(default_factory=list)
    wrong_components: List[WrongComponentError] = Field(default_factory=list)
    ic_pin_errors: List[ICPinError] = Field(default_factory=list)
    wire_routing_errors: List[WireRoutingError] = Field(default_factory=list)
    label_errors: List[LabelError] = Field(default_factory=list)
    top_actionable_fixes: List[ActionableFix] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Color Themes & Font Loader
# ---------------------------------------------------------------------------

_LIGHT_THEME: Dict[str, Tuple[int, int, int]] = {
    "bg": (252, 251, 248),             # Warm crisp engineering paper (RGB)
    "grid_dot": (208, 214, 224),
    "symbol": (20, 61, 115),           # Deep blueprint navy
    "symbol_fill": (235, 242, 252),    # Soft body tint
    "wire": (11, 122, 75),             # Crisp schematic green
    "junction": (6, 95, 70),
    "pin_conn": (15, 118, 110),
    "pin_unconn": (220, 38, 38),       # Unmistakable red square
    "pin_nc": (100, 116, 139),
    "ic_pin_num": (154, 52, 18),       # High-contrast burnt orange
    "plus_mark": (194, 65, 12),
    "refdes": (17, 24, 39),
    "part_num": (15, 118, 110),
    "value": (55, 65, 81),
    "tag": (180, 83, 9),
    "gnd": (4, 120, 87),
    "net_label": (29, 78, 216),
    "net_pill_bg": (240, 247, 255),
    "ext_port": (180, 83, 9),
    "ext_port_fill": (255, 255, 255),
    "banner_bg": (23, 33, 47),
    "banner_fg": (248, 250, 252),
    "banner_sub": (148, 163, 184),
    "divider": (148, 163, 184),
    "footer_bg": (241, 245, 249),
    "footer_fg": (30, 41, 59),
    "halo": (252, 251, 248),
}

_DARK_THEME: Dict[str, Tuple[int, int, int]] = {
    "bg": (10, 15, 21),
    "grid_dot": (42, 54, 70),
    "symbol": (242, 193, 102),
    "symbol_fill": (28, 36, 46),
    "wire": (45, 212, 191),
    "junction": (52, 211, 153),
    "pin_conn": (45, 212, 191),
    "pin_unconn": (248, 113, 113),
    "pin_nc": (148, 163, 184),
    "ic_pin_num": (253, 230, 138),
    "plus_mark": (251, 146, 60),
    "refdes": (238, 244, 251),
    "part_num": (94, 234, 212),
    "value": (141, 164, 190),
    "tag": (245, 166, 35),
    "gnd": (52, 211, 153),
    "net_label": (96, 165, 250),
    "net_pill_bg": (15, 23, 35),
    "ext_port": (245, 166, 35),
    "ext_port_fill": (11, 17, 24),
    "banner_bg": (15, 23, 42),
    "banner_fg": (248, 250, 252),
    "banner_sub": (148, 163, 184),
    "divider": (71, 85, 105),
    "footer_bg": (15, 23, 42),
    "footer_fg": (226, 232, 240),
    "halo": (10, 15, 21),
}

_FONT_CACHE_LOCK = threading.Lock()
_FONT_CACHE: Dict[Tuple[str, int], Any] = {}

_MONO_FONT_CANDIDATES: Tuple[Tuple[str, int], ...] = (
    ("/System/Library/Fonts/Menlo.ttc", 1),        # Menlo Bold on macOS
    ("/System/Library/Fonts/Menlo.ttc", 0),        # Menlo Regular
    ("/System/Library/Fonts/SFNSMono.ttf", 0),
    ("/System/Library/Fonts/Supplemental/Courier New Bold.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf", 0),
)

_SANS_FONT_CANDIDATES: Tuple[Tuple[str, int], ...] = (
    ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 0),
    ("/System/Library/Fonts/Helvetica.ttc", 1),
    ("/System/Library/Fonts/Helvetica.ttc", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0),
)


def _get_font(size: int, *, kind: str = "mono") -> Any:
    sz = max(9, int(round(size)))
    key = (kind, sz)
    with _FONT_CACHE_LOCK:
        cached = _FONT_CACHE.get(key)
        if cached is not None:
            return cached
        candidates = _MONO_FONT_CANDIDATES if kind == "mono" else _SANS_FONT_CANDIDATES
        font_obj = None
        for path, idx in candidates:
            if not os.path.isfile(path):
                continue
            try:
                font_obj = ImageFont.truetype(path, sz, index=idx)
                break
            except Exception:
                try:
                    font_obj = ImageFont.truetype(path, sz)
                    break
                except Exception:
                    continue
        if font_obj is None:
            try:
                font_obj = ImageFont.load_default(size=sz)
            except TypeError:
                font_obj = ImageFont.load_default()
        _FONT_CACHE[key] = font_obj
        return font_obj


def _rgb_to_bgr(rgb: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return (rgb[2], rgb[1], rgb[0])


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _coerce_schematic(schematic: Union[SchematicModel, Dict[str, Any]]) -> SchematicModel:
    if isinstance(schematic, SchematicModel):
        return schematic
    if isinstance(schematic, dict):
        return SchematicModel.model_validate(schematic)
    raise TypeError(f"Unsupported schematic type: {type(schematic).__name__}")


def _load_original_bgr(image_or_path: Union[Path, str, bytes, np.ndarray]) -> np.ndarray:
    if isinstance(image_or_path, (Path, str)):
        raw = Path(image_or_path).read_bytes()
        image_or_path = raw
    if isinstance(image_or_path, (bytes, bytearray)):
        arr = cv2.imdecode(np.frombuffer(image_or_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            with Image.open(io.BytesIO(image_or_path)) as im:
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = np.array(Image.alpha_composite(bg, rgba).convert("RGB"))
                return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 4:
            a = (arr[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
            comp = arr[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)
            return np.clip(comp, 0, 255).astype(np.uint8)
        return arr
    arr = np.asarray(image_or_path)
    if arr.size == 0:
        raise ValueError("Empty original image array")
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr.copy()


# ---------------------------------------------------------------------------
# Symbol Geometry Helpers (Faithful Mirror of frontend/js/symbols.js + Crystals)
# ---------------------------------------------------------------------------

_FALLBACK_BBOXES: Dict[str, Tuple[int, int, int, int]] = {
    "crystal": (0, 0, 32, 64),
    "crystal3": (-8, 0, 40, 64),
    "ext_port": (-8, -8, 8, 8),
    "varres": (0, 16, 48, 96),
    "varcap": (0, 0, 32, 64),
    "ind_tapped": (0, 16, 48, 96),
}

_FALLBACK_PINS: Dict[str, Tuple[Tuple[str, int, int, int], ...]] = {
    "crystal": (("1", 16, 0, 1), ("2", 16, 64, 2)),
    "crystal3": (("1", 0, 0, 1), ("2", 32, 0, 2), ("3", 16, 64, 3)),
}


def _is_3pin_crystal(comp: ComponentModel) -> bool:
    if comp.type != "crystal":
        return False
    if comp.custom_pins and len(comp.custom_pins) >= 3:
        return True
    if int(comp.params.get("terminals") or 0) == 3:
        return True
    if int(comp.annotations.get("terminals") or 0) == 3:
        return True
    if int(comp.annotations.get("crystal_pins") or 0) == 3:
        return True
    if bool(comp.annotations.get("is_3pin") or comp.annotations.get("three_pin")):
        return True
    return False


def _get_comp_world_pins_safe(comp: ComponentModel) -> List[Dict[str, Any]]:
    pins = get_component_world_pins(comp)
    if pins:
        return pins
    if comp.type == "crystal":
        key = "crystal3" if _is_3pin_crystal(comp) else "crystal"
        out: List[Dict[str, Any]] = []
        for pname, dx, dy, order in _FALLBACK_PINS[key]:
            tx, ty = transform_point(dx, dy, comp.rotation)
            out.append({"name": pname, "order": order, "x": int(comp.x) + tx, "y": int(comp.y) + ty})
        return out
    return []


def _get_custom_bbox_local(comp: ComponentModel) -> Optional[Tuple[float, float, float, float]]:
    is_ind = comp.type in ("ind", "ind_tapped")
    box: Optional[Tuple[float, float, float, float]] = None
    if comp.custom_bbox and len(comp.custom_bbox) == 4:
        box = (
            float(comp.custom_bbox[0]),
            float(comp.custom_bbox[1]),
            float(comp.custom_bbox[2]),
            float(comp.custom_bbox[3]),
        )
        if not is_ind:
            return box
    if comp.custom_pins:
        dxs = [float(p.get("dx", 0)) for p in comp.custom_pins]
        dys = [float(p.get("dy", 0)) for p in comp.custom_pins]
        x0, x1 = min(dxs), max(dxs)
        y0, y1 = min(dys), max(dys)
        if is_ind:
            x0, x1 = min(0.0, x0), max(32.0, x1)
            y0, y1 = min(16.0, y0), max(96.0, y1)
        else:
            if x1 - x0 < 32:
                x0 -= 16
                x1 += 16
            if y1 - y0 < 32:
                y0 -= 16
                y1 += 16
        if box is not None:
            return (min(box[0], x0), min(box[1], y0), max(box[2], x1), max(box[3], y1))
        return (x0, y0, x1, y1)
    return box


def _get_dynamic_ic_dims(comp: ComponentModel) -> Optional[Dict[str, Any]]:
    ic_pins = (comp.annotations or {}).get("ic_pins")
    if comp.type != "ic" or not isinstance(ic_pins, list) or len(ic_pins) <= 4:
        return None
    top_pins = [q for q in ic_pins if isinstance(q, dict) and q.get("side") == "T"]
    bot_pins = [q for q in ic_pins if isinstance(q, dict) and q.get("side") == "B"]
    left_pins = [q for q in ic_pins if isinstance(q, dict) and q.get("side") == "L"]
    right_pins = [q for q in ic_pins if isinstance(q, dict) and q.get("side") == "R"]
    is_horiz = (len(top_pins) + len(bot_pins)) >= (len(left_pins) + len(right_pins))
    max_per_side = (
        max(len(top_pins), len(bot_pins), 4)
        if is_horiz
        else max(len(left_pins), len(right_pins), 4)
    )
    cx, cy = 8.0, 48.0
    if is_horiz:
        body_w = float(max(96, min(260, max_per_side * 26 + 18)))
        body_h = 62.0
    else:
        body_w = 68.0
        body_h = float(max(92, min(240, max_per_side * 22 + 18)))
    return {
        "is_horiz": is_horiz,
        "x0": cx - body_w / 2.0,
        "y0": cy - body_h / 2.0,
        "x1": cx + body_w / 2.0,
        "y1": cy + body_h / 2.0,
        "top_pins": top_pins,
        "bot_pins": bot_pins,
        "left_pins": left_pins,
        "right_pins": right_pins,
    }


def _get_comp_world_bbox_safe(comp: ComponentModel) -> Tuple[float, float, float, float]:
    cbox = _get_custom_bbox_local(comp)
    if cbox is not None:
        bx0, by0, bx1, by1 = cbox
    else:
        dyn = _get_dynamic_ic_dims(comp)
        if dyn is not None:
            bx0, by0, bx1, by1 = dyn["x0"] - 10, dyn["y0"] - 10, dyn["x1"] + 10, dyn["y1"] + 10
        else:
            wb = get_component_world_bbox(comp)
            if wb is not None:
                return (float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3]))
            key = "crystal3" if _is_3pin_crystal(comp) else comp.type
            bx0, by0, bx1, by1 = _FALLBACK_BBOXES.get(key, (-16, -16, 16, 16))

    corners = [
        transform_point(int(round(bx0)), int(round(by0)), comp.rotation),
        transform_point(int(round(bx1)), int(round(by0)), comp.rotation),
        transform_point(int(round(bx0)), int(round(by1)), comp.rotation),
        transform_point(int(round(bx1)), int(round(by1)), comp.rotation),
    ]
    xs = [comp.x + c[0] for c in corners]
    ys = [comp.y + c[1] for c in corners]
    return (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))


def _build_connected_pin_set(schematic: SchematicModel) -> Set[Tuple[int, int]]:
    """
    Build set of world `(x, y)` coordinates connected to at least one wire or
    shared by >=2 pins/labels, matching frontend canvas connectivity rendering.
    """
    connected: Set[Tuple[int, int]] = set()
    # Wire endpoints + interior segments
    for w in schematic.wires:
        connected.add((int(w.x1), int(w.y1)))
        connected.add((int(w.x2), int(w.y2)))

    # Pin-on-wire segment check & direct pin-to-pin / pin-to-label contact
    pin_counts: Counter[Tuple[int, int]] = Counter()
    all_pin_pts: List[Tuple[int, int]] = []
    for c in schematic.components:
        for p in _get_comp_world_pins_safe(c):
            pt = (int(p["x"]), int(p["y"]))
            pin_counts[pt] += 1
            all_pin_pts.append(pt)
    for lbl in schematic.labels:
        pt = (int(lbl.x), int(lbl.y))
        pin_counts[pt] += 1

    for pt, cnt in pin_counts.items():
        if cnt >= 2:
            connected.add(pt)

    # Check if any pin sits strictly on an orthogonal wire segment
    for px, py in set(all_pin_pts):
        if (px, py) in connected:
            continue
        for w in schematic.wires:
            if w.y1 == w.y2 == py and min(w.x1, w.x2) <= px <= max(w.x1, w.x2):
                connected.add((px, py))
                break
            if w.x1 == w.x2 == px and min(w.y1, w.y2) <= py <= max(w.y1, w.y2):
                connected.add((px, py))
                break
    return connected


def _compute_aligned_world_bounds(
    schematic: SchematicModel,
    orig_w: int,
    orig_h: int,
) -> Tuple[float, float, float, float]:
    """
    Compute world `(wx0, wy0, wx1, wy1)` aligned with the original scan's aspect
    ratio and spatial transform so Left (ORIGINAL SCAN) and Right (GENERATED LAYOUT)
    correspond 1:1 visually without clipping edge labels.
    """
    tf = schematic.image_transform or {}
    scale = float(tf.get("scale") or 0.0)
    img_w = float(tf.get("img_width") or orig_w or 0.0)
    img_h = float(tf.get("img_height") or orig_h or 0.0)
    ox = float(tf.get("offset_x") or 0.0)
    oy = float(tf.get("offset_y") or 0.0)

    xs: List[float] = []
    ys: List[float] = []
    for c in schematic.components:
        bx0, by0, bx1, by1 = _get_comp_world_bbox_safe(c)
        xs.extend([bx0 - 20.0, bx1 + 48.0])
        ys.extend([by0 - 28.0, by1 + 20.0])
    for w in schematic.wires:
        xs.extend([float(w.x1), float(w.x2)])
        ys.extend([float(w.y1), float(w.y2)])
    for j in schematic.junctions:
        xs.append(float(j.x))
        ys.append(float(j.y))
    for lbl in schematic.labels:
        xs.extend([float(lbl.x) - 24.0, float(lbl.x) + 24.0])
        ys.extend([float(lbl.y) - 30.0, float(lbl.y) + 28.0])

    if scale > 1e-4 and img_w > 1.0 and img_h > 1.0:
        ix0, iy0 = ox, oy
        ix1, iy1 = ox + img_w * scale, oy + img_h * scale
        pad = max(24.0, 0.03 * max(ix1 - ix0, iy1 - iy0))
        wx0, wy0, wx1, wy1 = ix0 - pad, iy0 - pad, ix1 + pad, iy1 + pad
        if xs and ys:
            # Expand gently to keep all real components/labels inside, capped so outliers don't crush scale
            max_expand = 0.25 * max(ix1 - ix0, iy1 - iy0)
            wx0 = min(wx0, max(ix0 - max_expand, min(xs) - 16.0))
            wy0 = min(wy0, max(iy0 - max_expand, min(ys) - 16.0))
            wx1 = max(wx1, min(ix1 + max_expand, max(xs) + 16.0))
            wy1 = max(wy1, min(iy1 + max_expand, max(ys) + 16.0))
    elif xs and ys:
        pad = 64.0
        wx0, wy0, wx1, wy1 = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    else:
        wx0, wy0 = 0.0, 0.0
        wx1 = float(max(320, schematic.sheet_width))
        wy1 = float(max(240, schematic.sheet_height))

    # Match aspect ratio of original image cleanly by expanding the shorter span symmetrically
    target_aspect = float(max(1, orig_w)) / float(max(1, orig_h))
    span_w = max(160.0, wx1 - wx0)
    span_h = max(160.0, wy1 - wy0)
    cur_aspect = span_w / span_h
    if cur_aspect < target_aspect:
        need_w = span_h * target_aspect
        diff = 0.5 * (need_w - span_w)
        wx0 -= diff
        wx1 += diff
    elif cur_aspect > target_aspect:
        need_h = span_w / target_aspect
        diff = 0.5 * (need_h - span_h)
        wy0 -= diff
        wy1 += diff

    return (wx0, wy0, wx1, wy1)


# ---------------------------------------------------------------------------
# High-Clarity Schematic Vector Renderer (OpenCV AA Geometry + PIL TrueType)
# ---------------------------------------------------------------------------

class _VectorCanvas:
    """Anti-aliased world-to-pixel canvas supporting OpenCV geometry + crisp PIL text."""

    def __init__(
        self,
        width: int,
        height: int,
        world_bounds: Tuple[float, float, float, float],
        *,
        theme: Dict[str, Tuple[int, int, int]],
        bg_bgr: Optional[np.ndarray] = None,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.wx0, self.wy0, self.wx1, self.wy1 = world_bounds
        self.theme = theme
        span_w = max(1e-3, self.wx1 - self.wx0)
        span_h = max(1e-3, self.wy1 - self.wy0)
        self.scale = min(self.width / span_w, self.height / span_h)
        self.ox = 0.5 * (self.width - span_w * self.scale) - self.wx0 * self.scale
        self.oy = 0.5 * (self.height - span_h * self.scale) - self.wy0 * self.scale

        if bg_bgr is not None:
            self.bgr = bg_bgr.copy()
        else:
            bg_c = _rgb_to_bgr(theme["bg"])
            self.bgr = np.full((self.height, self.width, 3), bg_c, dtype=np.uint8)

        # Deferred text commands rendered via PIL TrueType after all vector geometry
        self._text_ops: List[Dict[str, Any]] = []

    def w2p(self, wx: float, wy: float) -> Tuple[float, float]:
        return (wx * self.scale + self.ox, wy * self.scale + self.oy)

    def px(self, world_len: float, *, min_px: float = 1.0) -> float:
        return max(min_px, world_len * self.scale)

    def draw_grid(self, grid_size: float = 16.0) -> None:
        step_px = grid_size * self.scale
        if step_px < 8.0:
            return
        col = _rgb_to_bgr(self.theme["grid_dot"])
        gx_start = math.floor(self.wx0 / grid_size) * grid_size
        gy_start = math.floor(self.wy0 / grid_size) * grid_size
        gx = gx_start
        while gx <= self.wx1:
            px_i = int(round(gx * self.scale + self.ox))
            if 0 <= px_i < self.width:
                gy = gy_start
                while gy <= self.wy1:
                    py_i = int(round(gy * self.scale + self.oy))
                    if 0 <= py_i < self.height:
                        self.bgr[py_i, px_i] = col
                    gy += grid_size
            gx += grid_size

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color_rgb: Tuple[int, int, int],
        width_world: float = 2.0,
        *,
        min_px: int = 1,
    ) -> None:
        p1 = self.w2p(x1, y1)
        p2 = self.w2p(x2, y2)
        th = max(min_px, int(round(width_world * self.scale)))
        shift = 4
        m = 1 << shift
        cv2.line(
            self.bgr,
            (int(round(p1[0] * m)), int(round(p1[1] * m))),
            (int(round(p2[0] * m)), int(round(p2[1] * m))),
            _rgb_to_bgr(color_rgb),
            th,
            cv2.LINE_AA,
            shift=shift,
        )

    def dashed_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color_rgb: Tuple[int, int, int],
        width_world: float = 2.0,
        *,
        dash_world: float = 6.0,
        gap_world: float = 4.0,
        min_px: int = 1,
    ) -> None:
        dx = x2 - x1
        dy = y2 - y1
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return
        ux, uy = dx / dist, dy / dist
        step = max(1.0, dash_world + gap_world)
        pos = 0.0
        while pos < dist:
            end = min(dist, pos + dash_world)
            self.line(
                x1 + ux * pos,
                y1 + uy * pos,
                x1 + ux * end,
                y1 + uy * end,
                color_rgb,
                width_world,
                min_px=min_px,
            )
            pos += step

    def polyline(
        self,
        pts_world: Sequence[Tuple[float, float]],
        color_rgb: Tuple[int, int, int],
        width_world: float = 2.0,
        *,
        closed: bool = False,
        fill_rgb: Optional[Tuple[int, int, int]] = None,
        min_px: int = 1,
    ) -> None:
        if len(pts_world) < 2:
            return
        shift = 4
        m = 1 << shift
        pts_px = np.asarray(
            [[int(round(self.w2p(x, y)[0] * m)), int(round(self.w2p(x, y)[1] * m))] for x, y in pts_world],
            dtype=np.int32,
        )
        if fill_rgb is not None and len(pts_world) >= 3:
            cv2.fillPoly(self.bgr, [pts_px], _rgb_to_bgr(fill_rgb), lineType=cv2.LINE_AA, shift=shift)
        th = max(min_px, int(round(width_world * self.scale)))
        cv2.polylines(
            self.bgr,
            [pts_px],
            bool(closed),
            _rgb_to_bgr(color_rgb),
            th,
            cv2.LINE_AA,
            shift=shift,
        )

    def circle(
        self,
        cx: float,
        cy: float,
        r_world: float,
        color_rgb: Tuple[int, int, int],
        width_world: float = 2.0,
        *,
        fill_rgb: Optional[Tuple[int, int, int]] = None,
        min_r_px: int = 2,
    ) -> None:
        px, py = self.w2p(cx, cy)
        r_px = max(min_r_px, int(round(r_world * self.scale)))
        if fill_rgb is not None:
            cv2.circle(self.bgr, (int(round(px)), int(round(py))), r_px, _rgb_to_bgr(fill_rgb), -1, cv2.LINE_AA)
        if width_world > 0:
            th = max(1, int(round(width_world * self.scale)))
            cv2.circle(self.bgr, (int(round(px)), int(round(py))), r_px, _rgb_to_bgr(color_rgb), th, cv2.LINE_AA)

    def rect_screen_outline(
        self,
        wx: float,
        wy: float,
        half_world: float,
        color_rgb: Tuple[int, int, int],
        width_world: float = 1.6,
        *,
        min_half_px: int = 3,
    ) -> None:
        px, py = self.w2p(wx, wy)
        hr = max(min_half_px, int(round(half_world * self.scale)))
        th = max(1, int(round(width_world * self.scale)))
        cv2.rectangle(
            self.bgr,
            (int(round(px - hr)), int(round(py - hr))),
            (int(round(px + hr)), int(round(py + hr))),
            _rgb_to_bgr(color_rgb),
            th,
            cv2.LINE_AA,
        )

    def add_text(
        self,
        text: str,
        wx: float,
        wy: float,
        color_rgb: Tuple[int, int, int],
        size_world: float = 14.0,
        *,
        align: str = "center",
        valign: str = "middle",
        min_px: int = 11,
        max_px: int = 26,
        halo: bool = True,
        pill_bg: Optional[Tuple[int, int, int]] = None,
        pill_border: Optional[Tuple[int, int, int]] = None,
        max_width_world: Optional[float] = None,
    ) -> None:
        if not text:
            return
        px, py = self.w2p(wx, wy)
        font_px = max(min_px, min(max_px, int(round(size_world * self.scale))))
        max_w_px = None if max_width_world is None else max(24.0, max_width_world * self.scale)
        self._text_ops.append(
            {
                "text": str(text),
                "px": px,
                "py": py,
                "color": color_rgb,
                "font_px": font_px,
                "align": align,
                "valign": valign,
                "halo": halo,
                "pill_bg": pill_bg,
                "pill_border": pill_border,
                "max_w_px": max_w_px,
            }
        )

    def finalize_rgb(self) -> Image.Image:
        rgb = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        if not self._text_ops:
            return im
        draw = ImageDraw.Draw(im, "RGBA")
        halo_rgb = self.theme["halo"]

        for op in self._text_ops:
            txt = op["text"]
            font_px = op["font_px"]
            font = _get_font(font_px, kind="mono")
            max_w_px = op["max_w_px"]

            if max_w_px is not None:
                bb = draw.textbbox((0, 0), txt, font=font)
                tw = bb[2] - bb[0]
                if tw > max_w_px and font_px > 10:
                    font = _get_font(max(10, int(font_px * 0.82)), kind="mono")
                    bb = draw.textbbox((0, 0), txt, font=font)
                    tw = bb[2] - bb[0]
                if tw > max_w_px:
                    while len(txt) > 3:
                        txt = txt[:-1]
                        bb = draw.textbbox((0, 0), txt + "…", font=font)
                        if (bb[2] - bb[0]) <= max_w_px:
                            txt = txt + "…"
                            break

            bb = draw.textbbox((0, 0), txt, font=font)
            tw = bb[2] - bb[0]
            th = bb[3] - bb[1]

            x = op["px"]
            y = op["py"]
            if op["align"] == "center":
                x -= tw / 2.0
            elif op["align"] == "right":
                x -= tw
            if op["valign"] == "middle":
                y -= th / 2.0
            elif op["valign"] == "bottom":
                y -= th

            # Soft clamp inside canvas edges so labels are never cut off
            pad_edge = 4.0
            x = max(pad_edge, min(float(self.width) - tw - pad_edge, x))
            y = max(pad_edge, min(float(self.height) - th - pad_edge, y))

            if op["pill_bg"] is not None:
                px0, py0 = x - 5.0, y - 3.0
                px1, py1 = x + tw + 5.0, y + th + 4.0
                draw.rounded_rectangle(
                    [px0, py0, px1, py1],
                    radius=4,
                    fill=(*op["pill_bg"], 235),
                    outline=(*op["pill_border"], 255) if op["pill_border"] else None,
                    width=2,
                )
            elif op["halo"]:
                draw.rounded_rectangle(
                    [x - 2.5, y - 1.5, x + tw + 2.5, y + th + 2.5],
                    radius=3,
                    fill=(*halo_rgb, 210),
                )

            draw.text((x - bb[0], y - bb[1]), txt, fill=(*op["color"], 255), font=font)

        return im


def _draw_crystal_component(
    canvas: _VectorCanvas,
    comp: ComponentModel,
    p_fn: Callable[[float, float], Tuple[float, float]],
    stroke: Tuple[int, int, int],
    body_fill: Tuple[int, int, int],
) -> None:
    """
    Draw 2-pin quartz crystal (`—|[ ]|—`, like T103) or 3-pin ceramic crystal filter
    (`┴ ┴ / [ ] / ┬`, like Z101 10.7MM), honoring exact `custom_pins` when present.
    """
    is_3pin = _is_3pin_crystal(comp)
    custom_pins = comp.custom_pins or []

    def _line(x1: float, y1: float, x2: float, y2: float, w: float = 2.0) -> None:
        a = p_fn(x1, y1)
        b = p_fn(x2, y2)
        canvas.line(a[0], a[1], b[0], b[1], stroke, w)

    def _poly(pts: Sequence[Tuple[float, float]], closed: bool = False, fill: Optional[Tuple[int, int, int]] = None) -> None:
        canvas.polyline([p_fn(x, y) for x, y in pts], stroke, 2.0, closed=closed, fill_rgb=fill)

    if custom_pins and len(custom_pins) == 2:
        p0 = (float(custom_pins[0].get("dx", 16)), float(custom_pins[0].get("dy", 0)))
        p1 = (float(custom_pins[1].get("dx", 16)), float(custom_pins[1].get("dy", 64)))
        vx, vy = p1[0] - p0[0], p1[1] - p0[1]
        dist = max(24.0, math.hypot(vx, vy))
        ux, uy = vx / dist, vy / dist
        nx, ny = -uy, ux
        mx, my = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        plate_off = min(14.0, dist * 0.24)
        rect_half_a = min(8.0, plate_off * 0.58)
        plate_half_w = min(14.0, dist * 0.26)
        rect_half_w = plate_half_w * 0.78

        # Leads to outer plates
        c0 = (mx - ux * plate_off, my - uy * plate_off)
        c1 = (mx + ux * plate_off, my + uy * plate_off)
        _line(p0[0], p0[1], c0[0], c0[1])
        _line(p1[0], p1[1], c1[0], c1[1])
        # Two electrode plates
        _line(c0[0] - nx * plate_half_w, c0[1] - ny * plate_half_w, c0[0] + nx * plate_half_w, c0[1] + ny * plate_half_w, 2.4)
        _line(c1[0] - nx * plate_half_w, c1[1] - ny * plate_half_w, c1[0] + nx * plate_half_w, c1[1] + ny * plate_half_w, 2.4)
        # Center hollow crystal slab
        r_pts = [
            (mx - ux * rect_half_a - nx * rect_half_w, my - uy * rect_half_a - ny * rect_half_w),
            (mx + ux * rect_half_a - nx * rect_half_w, my + uy * rect_half_a - ny * rect_half_w),
            (mx + ux * rect_half_a + nx * rect_half_w, my + uy * rect_half_a + ny * rect_half_w),
            (mx - ux * rect_half_a + nx * rect_half_w, my - uy * rect_half_a + ny * rect_half_w),
        ]
        _poly(r_pts, closed=True, fill=body_fill)
        return

    if custom_pins and len(custom_pins) >= 3:
        # Identify the 1 center/GND pin vs 2 split pins on the opposite side
        pts = [(float(cp.get("dx", 0)), float(cp.get("dy", 0)), str(cp.get("name", "")).upper()) for cp in custom_pins[:3]]
        gnd_idx = next((i for i, (_, _, nm) in enumerate(pts) if nm in ("GND", "3", "G", "C")), None)
        if gnd_idx is None:
            # Find the pin farthest from the other two paired pins (largest min-distance to its pair partner)
            d01 = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
            d02 = math.hypot(pts[0][0] - pts[2][0], pts[0][1] - pts[2][1])
            d12 = math.hypot(pts[1][0] - pts[2][0], pts[1][1] - pts[2][1])
            if d01 <= d02 and d01 <= d12:
                gnd_idx = 2
            elif d02 <= d01 and d02 <= d12:
                gnd_idx = 1
            else:
                gnd_idx = 0
        split_pts = [pts[i][:2] for i in range(3) if i != gnd_idx]
        gnd_pt = pts[gnd_idx][:2]
        smx = 0.5 * (split_pts[0][0] + split_pts[1][0])
        smy = 0.5 * (split_pts[0][1] + split_pts[1][1])

        vx, vy = gnd_pt[0] - smx, gnd_pt[1] - smy
        dist = max(24.0, math.hypot(vx, vy))
        ux, uy = vx / dist, vy / dist          # axis from split side -> center GND pin
        nx, ny = -uy, ux                       # axis along crystal body length
        mx, my = 0.5 * (smx + gnd_pt[0]), 0.5 * (smy + gnd_pt[1])
        split_sep = max(16.0, math.hypot(split_pts[1][0] - split_pts[0][0], split_pts[1][1] - split_pts[0][1]))

        plate_off = min(13.0, dist * 0.24)
        rect_half_t = min(7.0, plate_off * 0.56)
        rect_half_l = max(14.0, split_sep * 0.52)
        split_plate_half = max(6.0, split_sep * 0.22)
        gnd_plate_half = max(9.0, rect_half_l * 0.52)

        # Hollow rectangular ceramic slab
        slab = [
            (mx - ux * rect_half_t - nx * rect_half_l, my - uy * rect_half_t - ny * rect_half_l),
            (mx + ux * rect_half_t - nx * rect_half_l, my + uy * rect_half_t - ny * rect_half_l),
            (mx + ux * rect_half_t + nx * rect_half_l, my + uy * rect_half_t + ny * rect_half_l),
            (mx - ux * rect_half_t + nx * rect_half_l, my - uy * rect_half_t + ny * rect_half_l),
        ]
        _poly(slab, closed=True, fill=body_fill)

        # Split-side leads & dual plates (┴ ┴)
        for sp in split_pts:
            proj_n = (sp[0] - mx) * nx + (sp[1] - my) * ny
            pl_c = (mx - ux * plate_off + nx * proj_n, my - uy * plate_off + ny * proj_n)
            _line(sp[0], sp[1], pl_c[0], pl_c[1])
            _line(
                pl_c[0] - nx * split_plate_half,
                pl_c[1] - ny * split_plate_half,
                pl_c[0] + nx * split_plate_half,
                pl_c[1] + ny * split_plate_half,
                2.4,
            )

        # Opposite single center plate & lead (┬)
        gnd_c = (mx + ux * plate_off, my + uy * plate_off)
        _line(gnd_pt[0], gnd_pt[1], gnd_c[0], gnd_c[1])
        _line(
            gnd_c[0] - nx * gnd_plate_half,
            gnd_c[1] - ny * gnd_plate_half,
            gnd_c[0] + nx * gnd_plate_half,
            gnd_c[1] + ny * gnd_plate_half,
            2.4,
        )
        return

    if is_3pin:
        # Default R0 3-pin ceramic filter (pins (0,0), (32,0) top split + (16,64) bottom center)
        _poly([(2, 26), (30, 26), (30, 40), (2, 40)], closed=True, fill=body_fill)
        _line(0, 0, 0, 20)
        _line(-6, 20, 10, 20, 2.4)
        _line(32, 0, 32, 20)
        _line(22, 20, 38, 20, 2.4)
        _line(16, 46, 16, 64)
        _line(6, 46, 26, 46, 2.4)
    else:
        # Default R0 2-pin quartz crystal (pins (16,0) & (16,64))
        _line(16, 0, 16, 20)
        _line(16, 44, 16, 64)
        _line(4, 20, 28, 20, 2.4)
        _line(4, 44, 28, 44, 2.4)
        _poly([(6, 25), (26, 25), (26, 39), (6, 39)], closed=True, fill=body_fill)


def _draw_component_on_canvas(
    canvas: _VectorCanvas,
    comp: ComponentModel,
    connected_pins: Set[Tuple[int, int]],
) -> None:
    theme = canvas.theme
    stroke = theme["symbol"]
    body_fill = theme["symbol_fill"]
    ct = comp.type

    def p(dx: float, dy: float) -> Tuple[float, float]:
        r = (comp.rotation or "R0").upper()
        if r == "R0":
            tx, ty = dx, dy
        elif r == "R90":
            tx, ty = -dy, dx
        elif r == "R180":
            tx, ty = -dx, -dy
        elif r == "R270":
            tx, ty = dy, -dx
        elif r == "M0":
            tx, ty = -dx, dy
        elif r == "M90":
            tx, ty = -dy, -dx
        elif r == "M180":
            tx, ty = dx, -dy
        elif r == "M270":
            tx, ty = dy, dx
        else:
            tx, ty = dx, dy
        return (comp.x + tx, comp.y + ty)

    def line(x1: float, y1: float, x2: float, y2: float, w: float = 2.0, col: Optional[Tuple[int, int, int]] = None) -> None:
        a = p(x1, y1)
        b = p(x2, y2)
        canvas.line(a[0], a[1], b[0], b[1], col or stroke, w)

    def poly(
        pts: Sequence[Tuple[float, float]],
        closed: bool = False,
        fill: Optional[Tuple[int, int, int]] = None,
        w: float = 2.0,
        col: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        canvas.polyline([p(x, y) for x, y in pts], col or stroke, w, closed=closed, fill_rgb=fill)

    def circle(cx: float, cy: float, rad: float, w: float = 2.0, fill: Optional[Tuple[int, int, int]] = None, col: Optional[Tuple[int, int, int]] = None) -> None:
        wx, wy = p(cx, cy)
        canvas.circle(wx, wy, rad, col or stroke, w, fill_rgb=fill)

    has_custom_pins = bool(comp.custom_pins)
    is_tri_ic = ct == "ic" and str((comp.annotations or {}).get("ic_shape") or "").lower() == "triangle"
    has_custom_opamp = (ct in ("opamp", "opamp2") or is_tri_ic) and has_custom_pins
    has_custom_ic = ct == "ic" and (not is_tri_ic) and has_custom_pins
    rendered_centered_ic_label = False

    if has_custom_opamp:
        cbox = _get_custom_bbox_local(comp)
        assert cbox is not None
        x0, y0, x1, y1 = cbox
        body_w = max(48.0, x1 - x0)
        body_h = max(48.0, y1 - y0)

        pins_by_side: Dict[str, List[Tuple[Dict[str, Any], float, float]]] = {"T": [], "B": [], "L": [], "R": []}
        for cp in comp.custom_pins or []:
            dx = float(cp.get("dx", 0))
            dy = float(cp.get("dy", 0))
            side = str(cp.get("side") or "").upper()
            if side not in ("T", "B", "L", "R"):
                dists = {"T": abs(dy - y0), "B": abs(dy - y1), "L": abs(dx - x0), "R": abs(dx - x1)}
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            pins_by_side[side].append((cp, dx, dy))

        apex_dir = str((comp.annotations or {}).get("apex_dir") or "").upper()
        if apex_dir not in ("R", "L", "U", "D"):
            if len(pins_by_side["R"]) == 1 and len(pins_by_side["L"]) >= 1:
                apex_dir = "R"
            elif len(pins_by_side["L"]) == 1 and len(pins_by_side["R"]) >= 1:
                apex_dir = "L"
            elif len(pins_by_side["B"]) == 1 and len(pins_by_side["T"]) >= 1:
                apex_dir = "D"
            elif len(pins_by_side["T"]) == 1 and len(pins_by_side["B"]) >= 1:
                apex_dir = "U"
            else:
                apex_dir = "R"

        if apex_dir == "R":
            base_side, apex_side = "L", "R"
            apex_y = pins_by_side["R"][0][2] if len(pins_by_side["R"]) == 1 else 0.5 * (y0 + y1)
            v_a, v_b, v_apex = (x0, y0), (x0, y1), (x1, apex_y)
        elif apex_dir == "L":
            base_side, apex_side = "R", "L"
            apex_y = pins_by_side["L"][0][2] if len(pins_by_side["L"]) == 1 else 0.5 * (y0 + y1)
            v_a, v_b, v_apex = (x1, y0), (x1, y1), (x0, apex_y)
        elif apex_dir == "D":
            base_side, apex_side = "T", "B"
            apex_x = pins_by_side["B"][0][1] if len(pins_by_side["B"]) == 1 else 0.5 * (x0 + x1)
            v_a, v_b, v_apex = (x0, y0), (x1, y0), (apex_x, y1)
        else:
            base_side, apex_side = "B", "T"
            apex_x = pins_by_side["T"][0][1] if len(pins_by_side["T"]) == 1 else 0.5 * (x0 + x1)
            v_a, v_b, v_apex = (x0, y1), (x1, y1), (apex_x, y0)

        poly([v_a, v_b, v_apex], closed=True, fill=body_fill, w=2.2)

        # Draw '-' and '+' input polarity glyphs inside flat base
        base_pins = sorted(
            pins_by_side[base_side],
            key=lambda it: it[2] if apex_dir in ("R", "L") else it[1],
        )
        flipped_pol = bool((comp.annotations or {}).get("invert_polarity_flipped"))
        if len(base_pins) >= 2:
            in_sx = 1.0 if apex_dir == "R" else (-1.0 if apex_dir == "L" else 0.0)
            in_sy = 1.0 if apex_dir == "D" else (-1.0 if apex_dir == "U" else 0.0)
            for idx_b, (_, bdx, bdy) in enumerate((base_pins[0], base_pins[-1])):
                gx, gy = bdx + in_sx * 12.0, bdy + in_sy * 12.0
                is_plus = flipped_pol if idx_b == 0 else (not flipped_pol)
                line(gx - 4.0, gy, gx + 4.0, gy, 1.8)
                if is_plus:
                    line(gx, gy - 4.0, gx, gy + 4.0, 1.8)

        # Lead stubs from sloped walls + crisp pin numbers
        for side in ("T", "B", "L", "R"):
            for cp, dx, dy in pins_by_side[side]:
                is_conn_pin = cp.get("connected", True) is not False
                wx_w, wy_w = dx, dy
                if side == base_side:
                    ox_s = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
                    oy_s = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)
                    lbl_x = dx + ox_s * 12.0 + (-10.0 if oy_s != 0 else 0.0)
                    lbl_y = dy + oy_s * 12.0 + (-10.0 if ox_s != 0 else 0.0)
                elif side == apex_side:
                    ox_s = -1.0 if side == "L" else (1.0 if side == "R" else 0.0)
                    oy_s = -1.0 if side == "T" else (1.0 if side == "B" else 0.0)
                    lbl_x = dx + ox_s * 12.0 + (10.0 if oy_s != 0 else 0.0)
                    lbl_y = dy + oy_s * 12.0 + (-11.0 if ox_s != 0 else 0.0)
                elif apex_dir in ("R", "L"):
                    base_x = v_a[0]
                    denom = v_apex[0] - base_x
                    t_param = max(0.02, min(0.98, (dx - base_x) / denom if abs(denom) > 1e-6 else 0.5))
                    v_start = v_a if side == "T" else v_b
                    wy_w = v_start[1] + t_param * (v_apex[1] - v_start[1])
                    lbl_x = dx + (-2.0 if apex_dir == "R" else 2.0)
                    lbl_y = wy_w + (13.0 if side == "T" else -13.0)
                else:
                    base_y = v_a[1]
                    denom = v_apex[1] - base_y
                    t_param = max(0.02, min(0.98, (dy - base_y) / denom if abs(denom) > 1e-6 else 0.5))
                    v_start = v_a if side == "L" else v_b
                    wx_w = v_start[0] + t_param * (v_apex[0] - v_start[0])
                    lbl_x = wx_w + (13.0 if side == "L" else -13.0)
                    lbl_y = dy + (-2.0 if apex_dir == "D" else 2.0)

                if is_conn_pin:
                    if math.hypot(dx - wx_w, dy - wy_w) >= 1.5:
                        line(dx, dy, wx_w, wy_w, 1.9)
                else:
                    wpx, wpy = p(dx, dy)
                    canvas.line(wpx - 4, wpy - 4, wpx + 4, wpy + 4, theme["pin_nc"], 1.4)
                    canvas.line(wpx + 4, wpy - 4, wpx - 4, wpy + 4, theme["pin_nc"], 1.4)

                wtx, wty = p(lbl_x, lbl_y)
                canvas.add_text(
                    str(cp.get("name", "")),
                    wtx,
                    wty,
                    theme["ic_pin_num"] if is_conn_pin else theme["pin_nc"],
                    size_world=12.0,
                    min_px=11,
                    halo=True,
                )

        # Centered RefDes & Part Number inside triangle centroid
        ref_str = (comp.refdes or "").strip()
        pn_str = (comp.part_number or comp.model or comp.value or "").strip()
        tcx = (v_a[0] + v_b[0] + v_apex[0]) / 3.0
        tcy = (v_a[1] + v_b[1] + v_apex[1]) / 3.0
        icx, icy = p(tcx, tcy)
        if body_w >= 80 and body_h >= 64:
            rendered_centered_ic_label = True
            max_lw = max(46.0, min(body_w, body_h) * 0.78)
            if ref_str and pn_str and ref_str.lower() != pn_str.lower():
                canvas.add_text(ref_str, icx, icy - 11.0, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
                canvas.add_text(pn_str, icx, icy + 11.0, theme["part_num"], 14.5, min_px=12, max_width_world=max_lw)
            elif ref_str or pn_str:
                canvas.add_text(ref_str or pn_str, icx, icy, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)

    elif has_custom_ic:
        cbox = _get_custom_bbox_local(comp)
        assert cbox is not None
        x0, y0, x1, y1 = cbox
        body_w = max(32.0, x1 - x0)
        body_h = max(32.0, y1 - y0)
        is_horiz_body = body_w >= body_h

        poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=body_fill, w=2.2)

        # Pin-1 semicircle notch
        notch_r = max(4.0, min(7.0, min(body_w, body_h) * 0.12))
        notch_pts: List[Tuple[float, float]] = []
        if is_horiz_body:
            cyn = 0.5 * (y0 + y1)
            for k in range(9):
                th = -math.pi / 2.0 + (math.pi * k) / 8.0
                notch_pts.append((x0 + notch_r * math.cos(th), cyn + notch_r * math.sin(th)))
        else:
            cxn = 0.5 * (x0 + x1)
            for k in range(9):
                th = (math.pi * k) / 8.0
                notch_pts.append((cxn - notch_r * math.cos(th), y0 + notch_r * math.sin(th)))
        poly(notch_pts, closed=False, w=1.8)

        for cp in comp.custom_pins or []:
            dx = float(cp.get("dx", 0))
            dy = float(cp.get("dy", 0))
            side = str(cp.get("side") or "").upper()
            if side not in ("T", "B", "L", "R"):
                dists = {"T": abs(dy - y0), "B": abs(dy - y1), "L": abs(dx - x0), "R": abs(dx - x1)}
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            inx = 1.0 if side == "L" else (-1.0 if side == "R" else 0.0)
            iny = 1.0 if side == "T" else (-1.0 if side == "B" else 0.0)
            is_conn_pin = cp.get("connected", True) is not False

            if is_conn_pin:
                line(dx, dy, dx + inx * 4.0, dy + iny * 4.0, 1.8)
            else:
                wpx, wpy = p(dx, dy)
                canvas.line(wpx - 4, wpy - 4, wpx + 4, wpy + 4, theme["pin_nc"], 1.4)
                canvas.line(wpx + 4, wpy - 4, wpx - 4, wpy + 4, theme["pin_nc"], 1.4)

            wtx, wty = p(dx + inx * 13.5, dy + iny * 13.5)
            canvas.add_text(
                str(cp.get("name", "")),
                wtx,
                wty,
                theme["ic_pin_num"] if is_conn_pin else theme["pin_nc"],
                size_world=12.0,
                min_px=11,
                halo=True,
            )

        ref_str = (comp.refdes or "").strip()
        pn_str = (comp.part_number or comp.model or comp.value or "").strip()
        icx, icy = p(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        if body_w >= 60 and body_h >= 48:
            rendered_centered_ic_label = True
            max_lw = max(40.0, (body_w if is_horiz_body else body_h) - 26.0)
            if ref_str and pn_str and ref_str.lower() != pn_str.lower():
                canvas.add_text(ref_str, icx, icy - 11.0, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
                canvas.add_text(pn_str, icx, icy + 11.0, theme["part_num"], 15.0, min_px=12, max_width_world=max_lw)
            elif ref_str or pn_str:
                canvas.add_text(ref_str or pn_str, icx, icy, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)

    elif ct in ("res", "varres"):
        poly(
            [
                (16, 16), (16, 28),
                (25, 33), (7, 41), (25, 49), (7, 57), (25, 65), (7, 73), (25, 81),
                (16, 85), (16, 96),
            ]
        )
        if ct == "varres":
            line(48, 48, 26, 48)
            poly([(24, 48), (33, 43), (33, 53)], closed=True, fill=stroke)
            line(4, 75, 28, 35, 1.7)
            poly([(29, 34), (22, 38), (27, 42)], closed=True, fill=stroke, w=1.4)

    elif ct in ("cap", "polcap", "varcap"):
        line(16, 0, 16, 27)
        line(16, 37, 16, 64)
        line(2, 27, 30, 27, 2.3)
        if ct == "polcap":
            pts = [(2.0 + (28.0 * k) / 8.0, 41.0 - 4.5 * math.sin((math.pi * k) / 8.0)) for k in range(9)]
            poly(pts, w=2.3)
            px_p, py_p = p(26, 15)
            canvas.line(px_p - 5.0, py_p, px_p + 5.0, py_p, theme["plus_mark"], 2.2)
            canvas.line(px_p, py_p - 5.0, px_p, py_p + 5.0, theme["plus_mark"], 2.2)
        else:
            line(2, 37, 30, 37, 2.3)
            if ct == "varcap":
                line(3, 52, 29, 12, 1.8)
                poly([(29, 12), (27.5, 20.5), (21.5, 16.5)], closed=True, fill=stroke, w=1.4)

    elif ct in ("ind", "ind_tapped"):
        line(16, 16, 16, 24)
        for k in range(4):
            y0_l = 24.0 + k * 16.0
            pts = [(16.0 + 10.0 * math.sin((math.pi * t) / 8.0), y0_l + (16.0 * t) / 8.0) for t in range(9)]
            poly(pts)
        line(16, 88, 16, 96)
        custom_taps = [
            (
                float(cp["dx"]) if cp.get("dx") is not None else 48.0,
                float(cp["dy"]) if cp.get("dy") is not None else 48.0,
            )
            for cp in (comp.custom_pins or [])
            if str(cp.get("name") or "").upper().startswith("TAP")
            or str(cp.get("name") or "").upper() == "CT"
        ]
        if not custom_taps and (ct == "ind_tapped" or bool((comp.annotations or {}).get("is_tapped_coil"))):
            custom_taps = [(48.0, 48.0)]
        for tdx, tdy in custom_taps:
            if tdx >= 16.0:
                if 24.0 <= tdy <= 88.0:
                    phase = ((tdy - 24.0) % 16.0 + 16.0) % 16.0
                    body_x = 16.0 + 10.0 * math.sin((math.pi * phase) / 16.0)
                else:
                    body_x = 26.0
            else:
                body_x = 16.0
            line(body_x, tdy, tdx, tdy)
            circle(body_x, tdy, 2.5, w=0, fill=stroke)

    elif ct == "transformer":
        line(0, 16, 14, 16)
        line(0, 96, 14, 96)
        for k in range(4):
            y0_l = 16.0 + k * 20.0
            pts = [(14.0 + 9.0 * math.sin((math.pi * t) / 8.0), y0_l + (20.0 * t) / 8.0) for t in range(9)]
            poly(pts)
        line(29, 20, 29, 92, 2.2)
        line(35, 20, 35, 92, 2.2)
        line(50, 16, 64, 16)
        line(50, 96, 64, 96)
        for k in range(4):
            y0_l = 16.0 + k * 20.0
            pts = [(50.0 - 9.0 * math.sin((math.pi * t) / 8.0), y0_l + (20.0 * t) / 8.0) for t in range(9)]
            poly(pts)
        circle(8, 26, 2.6, w=0, fill=stroke)
        circle(56, 26, 2.6, w=0, fill=stroke)

    elif ct == "crystal":
        _draw_crystal_component(canvas, comp, p, stroke, body_fill)

    elif ct in ("diode", "zener"):
        line(16, 0, 16, 20)
        line(16, 44, 16, 64)
        if ct == "diode":
            poly([(5, 20), (27, 20), (16, 44)], closed=True, fill=body_fill)
            line(5, 44, 27, 44, 2.3)
        else:
            poly([(5, 44), (27, 44), (16, 20)], closed=True, fill=body_fill)
            line(5, 20, 27, 20, 2.3)
            line(5, 20, 1, 14, 2.0)
            line(27, 20, 31, 26, 2.0)

    elif ct in ("npn", "pnp"):
        circle(48, 48, 28, w=2.0, fill=body_fill)
        line(0, 48, 36, 48)
        line(36, 28, 36, 68, 3.2)
        cp_map = {str(cp.get("name", "")): (int(cp.get("dx", 0)), int(cp.get("dy", 0))) for cp in (comp.custom_pins or ())}
        top_pt = cp_map.get("C" if ct == "npn" else "E", (64, 0))
        bot_pt = cp_map.get("E" if ct == "npn" else "C", (64, 96))
        line(36, 38, 64, 18)
        if top_pt[0] > 64:
            line(64, 18, 64, top_pt[1])
            line(64, top_pt[1], top_pt[0], top_pt[1])
        else:
            line(64, 18, 64, 0)
        line(36, 58, 64, 78)
        if bot_pt[0] > 64:
            line(64, 78, 64, bot_pt[1])
            line(64, bot_pt[1], bot_pt[0], bot_pt[1])
        else:
            line(64, 78, 64, 96)
        if ct == "npn":
            poly([(58, 74), (48, 72), (53, 65)], closed=True, fill=stroke)
        else:
            poly([(42, 34), (52, 31), (47, 24)], closed=True, fill=stroke)

    elif ct in ("njf", "pjf"):
        circle(38, 48, 26, w=2.0, fill=body_fill)
        line(30, 24, 30, 72, 3.0)
        cp_map = {str(cp.get("name", "")): (int(cp.get("dx", 0)), int(cp.get("dy", 0))) for cp in (comp.custom_pins or ())}
        top_pt = cp_map.get("D" if ct == "njf" else "S", (48, 0))
        bot_pt = cp_map.get("S" if ct == "njf" else "D", (48, 96))
        line(30, 32, 48, 32)
        if top_pt[0] > 48:
            line(48, 32, 48, top_pt[1])
            line(48, top_pt[1], top_pt[0], top_pt[1])
        else:
            line(48, 32, 48, 0)
        line(30, 64, 48, 64)
        if bot_pt[0] > 48:
            line(48, 64, 48, bot_pt[1])
            line(48, bot_pt[1], bot_pt[0], bot_pt[1])
        else:
            line(48, 64, 48, 96)
        line(0, 64, 30, 64)
        if ct == "njf":
            poly([(29, 64), (20, 59), (20, 69)], closed=True, fill=stroke)
        else:
            poly([(15, 64), (24, 59), (24, 69)], closed=True, fill=stroke)

    elif ct in ("nmos", "pmos"):
        circle(38, 48, 26, w=2.0, fill=body_fill)
        line(0, 80, 24, 80)
        line(24, 28, 24, 80)
        line(31, 24, 31, 40)
        line(31, 44, 31, 60)
        line(31, 64, 31, 80)
        line(31, 32, 48, 32)
        line(48, 32, 48, 0)
        line(31, 72, 48, 72)
        line(48, 72, 48, 96)
        line(31, 52, 48, 52)
        line(48, 52, 48, 72)

    elif ct in ("opamp", "opamp2"):
        poly([(-32, 30), (-32, 98), (32, 64)], closed=True, fill=body_fill)
        if ct == "opamp2":
            line(0, 32, 0, 47)
            line(0, 81, 0, 96)
        line(-26, 48, -18, 48, 1.7)
        line(-26, 80, -18, 80, 1.7)
        line(-22, 76, -22, 84, 1.7)
        op_pins = (comp.annotations or {}).get("ic_pins") or []
        if isinstance(op_pins, list) and len(op_pins) >= 3:
            by_side: Dict[str, List[Dict[str, Any]]] = {"L": [], "R": [], "T": [], "B": []}
            for ip in op_pins:
                if isinstance(ip, dict) and ip.get("side") in by_side:
                    by_side[ip["side"]].append(ip)
            for s in ("L", "R", "T", "B"):
                by_side[s].sort(key=lambda a: float(a.get("rel_pos", 0.0) or 0.0))
            for idx, ip in enumerate(by_side["L"]):
                y_off = 64.0 if len(by_side["L"]) == 1 else (44.0 if idx == 0 else 84.0)
                tx, ty = p(-38, y_off)
                canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
            for ip in by_side["R"]:
                tx, ty = p(39, 58)
                canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
            for idx, ip in enumerate(by_side["T"]):
                t_val = 0.45 if len(by_side["T"]) == 1 else (0.28 + 0.36 * (idx / max(1, len(by_side["T"]) - 1)))
                lx, ly = -32.0 + t_val * 64.0, 30.0 + t_val * 34.0
                line(lx, ly, lx, ly - 9.0, 1.6)
                tx, ty = p(lx, ly - 15.0)
                canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
            for idx, ip in enumerate(by_side["B"]):
                t_val = 0.45 if len(by_side["B"]) == 1 else (0.28 + 0.36 * (idx / max(1, len(by_side["B"]) - 1)))
                lx, ly = -32.0 + t_val * 64.0, 98.0 - t_val * 34.0
                line(lx, ly, lx, ly + 9.0, 1.6)
                tx, ty = p(lx, ly + 15.0)
                canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)

    elif ct == "ic":
        dyn = _get_dynamic_ic_dims(comp)
        if dyn is not None:
            x0, y0, x1, y1 = dyn["x0"], dyn["y0"], dyn["x1"], dyn["y1"]
            body_w, body_h = x1 - x0, y1 - y0
            poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=body_fill, w=2.2)
            for side, parr in (("T", dyn["top_pins"]), ("B", dyn["bot_pins"]), ("L", dyn["left_pins"]), ("R", dyn["right_pins"])):
                sorted_p = sorted(parr, key=lambda a: float(a.get("rel_pos", 0.0) or 0.0))
                n = len(sorted_p)
                for idx, ip in enumerate(sorted_p):
                    frac = 0.5 if n == 1 else (idx + 0.5) / n
                    is_conn = ip.get("connected", True) is not False
                    if side == "T":
                        bx, by, sx, sy, tx, ty = x0 + 8 + frac * (body_w - 16), y0, x0 + 8 + frac * (body_w - 16), y0 - 9, x0 + 8 + frac * (body_w - 16), y0 + 11
                    elif side == "B":
                        bx, by, sx, sy, tx, ty = x0 + 8 + frac * (body_w - 16), y1, x0 + 8 + frac * (body_w - 16), y1 + 9, x0 + 8 + frac * (body_w - 16), y1 - 11
                    elif side == "L":
                        bx, by, sx, sy, tx, ty = x0, y0 + 8 + frac * (body_h - 16), x0 - 9, y0 + 8 + frac * (body_h - 16), x0 + 12, y0 + 8 + frac * (body_h - 16)
                    else:
                        bx, by, sx, sy, tx, ty = x1, y0 + 8 + frac * (body_h - 16), x1 + 9, y0 + 8 + frac * (body_h - 16), x1 - 12, y0 + 8 + frac * (body_h - 16)
                    if is_conn:
                        line(bx, by, sx, sy, 1.8)
                    wtx, wty = p(tx, ty)
                    canvas.add_text(
                        str(ip.get("pin", "")),
                        wtx,
                        wty,
                        theme["ic_pin_num"] if is_conn else theme["pin_nc"],
                        11.5,
                        min_px=11,
                    )
            ic_txt = (comp.part_number or comp.value or comp.model or "IC").strip()
            icx, icy = p(0.5 * (x0 + x1), 0.5 * (y0 + y1))
            canvas.add_text(ic_txt, icx, icy, theme["refdes"], 15.0, min_px=12, max_width_world=body_w - 24)
        else:
            dip_pts: List[Tuple[float, float]] = [(-22, 18), (2, 18)]
            for k in range(1, 10):
                th = (math.pi * k) / 10.0
                dip_pts.append((8.0 - 6.0 * math.cos(th), 18.0 + 6.0 * math.sin(th)))
            dip_pts.extend([(14, 18), (38, 18), (38, 78), (-22, 78)])
            poly(dip_pts, closed=True, fill=body_fill)
            circle(-14, 26, 2.2, w=0, fill=stroke)
            line(-32, 32, -22, 32)
            line(-32, 64, -22, 64)
            line(38, 32, 48, 32)
            line(38, 64, 48, 64)
            ic_txt = (comp.part_number or comp.value or comp.model or "IC").strip()
            if ic_txt:
                icx, icy = p(8, 50)
                canvas.add_text(ic_txt, icx, icy, theme["refdes"], 12.5, min_px=10, max_width_world=54.0)

    elif ct == "antenna":
        poly([(-18, 6), (18, 6), (0, 30)], closed=True, fill=body_fill)
        line(0, 64, 0, 6)

    elif ct == "ext_port":
        wx, wy = p(0, 0)
        canvas.circle(wx, wy, 7.0, theme["ext_port"], 2.3, fill_rgb=theme["ext_port_fill"], min_r_px=5)

    elif ct in ("voltage", "current"):
        cy_v = 56.0 if ct == "voltage" else 40.0
        p_top = 16.0 if ct == "voltage" else 0.0
        p_bot = 96.0 if ct == "voltage" else 80.0
        circle(0, cy_v, 23, w=2.0, fill=body_fill)
        line(0, p_top, 0, cy_v - 23)
        line(0, cy_v + 23, 0, p_bot)
        if ct == "voltage":
            line(-5, cy_v - 11, 5, cy_v - 11, 1.7)
            line(0, cy_v - 16, 0, cy_v - 6, 1.7)
            line(-5, cy_v + 11, 5, cy_v + 11, 1.7)
        else:
            line(0, cy_v - 13, 0, cy_v + 13, 1.7)
            poly([(0, cy_v + 14), (-5, cy_v + 5), (5, cy_v + 5)], closed=True, fill=stroke)

    else:
        # Clean generic fallback box so any unknown future type still renders legibly
        bx0, by0, bx1, by1 = _get_comp_world_bbox_safe(comp)
        canvas.polyline([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], stroke, 2.0, closed=True, fill_rgb=body_fill)
        canvas.add_text(ct.upper(), 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), stroke, 11.0, min_px=10)

    # Pin connection indicators (teal dot = connected, unmistakable red square = unconnected!)
    has_dyn_ic = (not has_custom_ic) and (not has_custom_opamp) and (_get_dynamic_ic_dims(comp) is not None)
    wpins = [] if has_dyn_ic else _get_comp_world_pins_safe(comp)
    for pin in wpins:
        pt = (int(pin["x"]), int(pin["y"]))
        is_conn = pt in connected_pins
        if pin.get("connected") is False and not is_conn:
            continue
        if not is_conn:
            canvas.rect_screen_outline(pt[0], pt[1], 4.5, theme["pin_unconn"], 1.8, min_half_px=4)
        else:
            canvas.circle(pt[0], pt[1], 2.4, theme["pin_conn"], 0.0, fill_rgb=theme["pin_conn"], min_r_px=2)

    if rendered_centered_ic_label:
        return

    # External upright RefDes, Part Number & Value labels (matching symbols.js layout)
    bx0, by0, bx1, by1 = _get_comp_world_bbox_safe(comp)
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    is_horiz = (comp.rotation or "R0").upper() in ("R90", "R270", "M90", "M270")

    def _trunc(s: str, n: int = 20) -> str:
        return s if len(s) <= n else s[: n - 2] + "…"

    label_lines: List[Tuple[str, Tuple[int, int, int], float]] = []
    ref_clean = (comp.refdes or "").strip()
    if ref_clean and ref_clean != "?":
        label_lines.append((ref_clean, theme["refdes"], 15.0))
    part_num = (comp.part_number or "").strip()
    raw_val = (comp.value or "").strip()
    model_str = (comp.model or "").strip()
    semi_types = {"ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener"}

    if ct == "ext_port":
        ep_tag = ref_clean or raw_val or "EXT"
        # Place ext_port tag cleanly below-right so it avoids horizontal wires & net pills above
        canvas.add_text(
            f"EXT:{ep_tag}",
            cx + 11.0,
            cy + 13.0,
            theme["ext_port"],
            12.0,
            align="left",
            valign="middle",
            min_px=11,
            halo=True,
        )
        return
    elif part_num:
        label_lines.append((_trunc(part_num), theme["part_num"], 14.0))
        if raw_val and raw_val.lower() != part_num.lower():
            label_lines.append((_trunc(raw_val), theme["value"], 13.5))
    else:
        val_str = model_str if (model_str and ct in semi_types) else raw_val
        if val_str:
            label_lines.append((_trunc(val_str), theme["value"], 14.0))

    if ct == "transformer" and int((comp.annotations or {}).get("winding_count") or 0) > 2:
        label_lines.append((f"{comp.annotations['winding_count']}-coil", theme["tag"], 12.0))

    if not label_lines:
        return

    line_step = 17.5
    if is_horiz:
        n = len(label_lines)
        for idx, (txt, col, sz) in enumerate(label_lines):
            ly = by0 - 11.0 - (n - 1 - idx) * line_step
            canvas.add_text(txt, cx, ly, col, sz, align="center", valign="middle", min_px=11, halo=True)
    else:
        n = len(label_lines)
        start_y = cy - ((n - 1) * line_step) / 2.0
        for idx, (txt, col, sz) in enumerate(label_lines):
            canvas.add_text(txt, bx1 + 10.0, start_y + idx * line_step, col, sz, align="left", valign="middle", min_px=11, halo=True)


def _draw_net_label_on_canvas(
    canvas: _VectorCanvas,
    lbl_name: str,
    x: float,
    y: float,
    *,
    place_below: bool = False,
) -> None:
    theme = canvas.theme
    norm = (lbl_name or "").strip().upper()
    if norm in ("0", "GND", "AGND", "EARTH"):
        col = theme["gnd"]
        canvas.line(x, y, x, y + 12, col, 2.2)
        canvas.line(x - 12, y + 12, x + 12, y + 12, col, 2.2)
        canvas.line(x - 8, y + 17, x + 8, y + 17, col, 2.2)
        canvas.line(x - 4, y + 22, x + 4, y + 22, col, 2.2)
    else:
        col = theme["net_label"]
        canvas.circle(x, y, 3.4, col, 0.0, fill_rgb=col, min_r_px=3)
        pill_y = (y + 18.0) if place_below else (y - 16.0)
        canvas.add_text(
            lbl_name.strip(),
            x,
            pill_y,
            col,
            size_world=13.0,
            align="center",
            valign="middle",
            min_px=11,
            halo=False,
            pill_bg=theme["net_pill_bg"],
            pill_border=col,
        )


def _collect_bottom_ic_pin_points(schematic: SchematicModel) -> Set[Tuple[int, int]]:
    """Collect world coords of bottom-side IC/op-amp pins so net pills don't cover interior pin numbers."""
    pts: Set[Tuple[int, int]] = set()
    for comp in schematic.components:
        if comp.type not in ("ic", "opamp", "opamp2") or not comp.custom_pins:
            continue
        cbox = _get_custom_bbox_local(comp)
        for cp in comp.custom_pins:
            dx = float(cp.get("dx", 0))
            dy = float(cp.get("dy", 0))
            side = str(cp.get("side") or "").upper()
            if side not in ("T", "B", "L", "R") and cbox is not None:
                x0, y0, x1, y1 = cbox
                dists = {"T": abs(dy - y0), "B": abs(dy - y1), "L": abs(dx - x0), "R": abs(dx - x1)}
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            if side == "B":
                tx, ty = transform_point(int(round(dx)), int(round(dy)), comp.rotation)
                pts.add((int(comp.x) + tx, int(comp.y) + ty))
    return pts


def _draw_magnetic_cores_on_canvas(canvas: _VectorCanvas, sch: SchematicModel) -> None:
    """
    Draw magnetic core bars (`iron`, `ferrite`, `tuning_slug`, `air`) between coupled
    `ind`/`ind_tapped` windings sharing `annotations["magnetic_group_id"]`, mirroring
    `drawMagneticCores()` in `frontend/js/symbols.js`.
    """
    groups: Dict[str, List[ComponentModel]] = {}
    for comp in sch.components:
        if comp.type not in ("ind", "ind_tapped"):
            continue
        raw_gid = (comp.annotations or {}).get("magnetic_group_id")
        gid = str(raw_gid).strip() if raw_gid is not None else ""
        if gid:
            groups.setdefault(gid, []).append(comp)
    if not groups:
        return

    stroke = canvas.theme["symbol"]
    valid_cores = {"iron", "ferrite", "tuning_slug", "air"}

    for members in groups.values():
        if len(members) < 2:
            continue

        core_type = "iron"
        for c in members:
            ct = str((c.annotations or {}).get("core_type") or "").strip().lower()
            if ct in valid_cores:
                core_type = ct
                break
        if core_type == "air":
            continue

        axis = ""
        for c in members:
            ax = str((c.annotations or {}).get("magnetic_axis") or "").strip().upper()
            if ax in ("V", "H"):
                axis = ax
                break
        if not axis:
            horiz_cnt = sum(
                1
                for c in members
                if str(c.rotation or "R0").upper() in ("R90", "R270", "M90", "M270")
            )
            axis = "H" if horiz_cnt * 2 > len(members) else "V"

        items: List[Dict[str, float]] = []
        for c in members:
            corners = [
                transform_point(16, 24, c.rotation),
                transform_point(26, 24, c.rotation),
                transform_point(16, 88, c.rotation),
                transform_point(26, 88, c.rotation),
            ]
            xs = [float(c.x) + pt[0] for pt in corners]
            ys = [float(c.y) + pt[1] for pt in corners]
            wx0, wx1, wy0, wy1 = min(xs), max(xs), min(ys), max(ys)
            if axis == "V":
                items.append({
                    "perp0": wx0, "perp1": wx1, "perp_mid": 0.5 * (wx0 + wx1),
                    "ax0": wy0, "ax1": wy1,
                })
            else:
                items.append({
                    "perp0": wy0, "perp1": wy1, "perp_mid": 0.5 * (wy0 + wy1),
                    "ax0": wx0, "ax1": wx1,
                })
        items.sort(key=lambda it: it["perp_mid"])

        columns: List[Dict[str, float]] = []
        for it in items:
            if columns and abs(it["perp_mid"] - columns[-1]["perp_mid"]) <= 12.0:
                last = columns[-1]
                last["perp0"] = min(last["perp0"], it["perp0"])
                last["perp1"] = max(last["perp1"], it["perp1"])
                last["perp_mid"] = 0.5 * (last["perp0"] + last["perp1"])
                last["ax0"] = min(last["ax0"], it["ax0"])
                last["ax1"] = max(last["ax1"], it["ax1"])
            else:
                columns.append(dict(it))

        def _draw_axial(perp_pos: float, a0: float, a1: float, *, dashed: bool) -> None:
            x1, y1, x2, y2 = (perp_pos, a0, perp_pos, a1) if axis == "V" else (a0, perp_pos, a1, perp_pos)
            if dashed:
                canvas.dashed_line(x1, y1, x2, y2, stroke, 2.0, dash_world=6.0, gap_world=4.0)
            else:
                canvas.line(x1, y1, x2, y2, stroke, 2.0)

        for idx in range(len(columns) - 1):
            col_a, col_b = columns[idx], columns[idx + 1]
            ov0 = max(col_a["ax0"], col_b["ax0"])
            ov1 = min(col_a["ax1"], col_b["ax1"])
            if ov1 - ov0 < 8.0:
                continue
            gap_w = col_b["perp0"] - col_a["perp1"]
            mid_p = 0.5 * (col_a["perp1"] + col_b["perp0"])
            sep = min(6.0, max(3.0, abs(gap_w) * 0.35))

            if core_type == "iron":
                _draw_axial(mid_p - 0.5 * sep, ov0, ov1, dashed=False)
                _draw_axial(mid_p + 0.5 * sep, ov0, ov1, dashed=False)
            elif core_type == "ferrite":
                if abs(gap_w) >= 12.0:
                    _draw_axial(mid_p - 0.5 * sep, ov0, ov1, dashed=True)
                    _draw_axial(mid_p + 0.5 * sep, ov0, ov1, dashed=True)
                else:
                    _draw_axial(mid_p, ov0, ov1, dashed=True)
            elif core_type == "tuning_slug":
                if abs(gap_w) >= 12.0:
                    _draw_axial(mid_p - 0.5 * sep, ov0, ov1, dashed=True)
                    _draw_axial(mid_p + 0.5 * sep, ov0, ov1, dashed=True)
                else:
                    _draw_axial(mid_p, ov0, ov1, dashed=True)
                mx = mid_p if axis == "V" else 0.5 * (ov0 + ov1)
                my = 0.5 * (ov0 + ov1) if axis == "V" else mid_p
                ar = min(18.0, max(10.0, (ov1 - ov0) * 0.28))
                x_start, y_start = mx - ar, my + ar
                x_tip, y_tip = mx + ar, my - ar
                canvas.line(x_start, y_start, x_tip, y_tip, stroke, 1.8)
                inv_s2 = math.sqrt(0.5)
                head_len = 7.5
                head_hw = 3.8
                bx = x_tip - head_len * inv_s2
                by = y_tip + head_len * inv_s2
                canvas.polyline(
                    [
                        (x_tip, y_tip),
                        (bx + head_hw * inv_s2, by + head_hw * inv_s2),
                        (bx - head_hw * inv_s2, by - head_hw * inv_s2),
                    ],
                    stroke,
                    1.5,
                    closed=True,
                    fill_rgb=stroke,
                )


def render_schematic_panel(
    schematic: Union[SchematicModel, Dict[str, Any]],
    width: int,
    height: int,
    world_bounds: Tuple[float, float, float, float],
    *,
    theme: Literal["light", "dark"] = "light",
    ghost_bgr: Optional[np.ndarray] = None,
    ghost_alpha: float = 0.28,
) -> Image.Image:
    """Render a crisp vector schematic panel into a `(width, height)` PIL RGB image."""
    sch = _coerce_schematic(schematic)
    palette = _DARK_THEME if theme == "dark" else _LIGHT_THEME

    bg_bgr: Optional[np.ndarray] = None
    if ghost_bgr is not None:
        resized_ghost = cv2.resize(ghost_bgr, (width, height), interpolation=cv2.INTER_AREA)
        base_bgr = np.full((height, width, 3), _rgb_to_bgr(palette["bg"]), dtype=np.float32)
        blended = resized_ghost.astype(np.float32) * float(ghost_alpha) + base_bgr * (1.0 - float(ghost_alpha))
        bg_bgr = np.clip(blended, 0, 255).astype(np.uint8)

    canvas = _VectorCanvas(width, height, world_bounds, theme=palette, bg_bgr=bg_bgr)
    if ghost_bgr is None:
        canvas.draw_grid(16.0)

    # 1. Wires
    wire_col = palette["wire"]
    for w in sch.wires:
        canvas.line(float(w.x1), float(w.y1), float(w.x2), float(w.y2), wire_col, 2.2, min_px=2)

    # 2. Explicit junction dots
    seen_juncs: Set[Tuple[int, int]] = set()
    junc_col = palette["junction"]
    for j in sch.junctions:
        key = (int(j.x), int(j.y))
        if key in seen_juncs:
            continue
        seen_juncs.add(key)
        canvas.circle(float(j.x), float(j.y), 4.4, junc_col, 0.0, fill_rgb=junc_col, min_r_px=4)

    # 3. Components (every symbol, IC/op-amp pin numbers, crystals, ext ports, refdes/values)
    connected_pins = _build_connected_pin_set(sch)
    for comp in sch.components:
        _draw_component_on_canvas(canvas, comp, connected_pins)

    # 3b. Coupled magnetic core bars (iron / ferrite / tuning_slug between grouped windings)
    _draw_magnetic_cores_on_canvas(canvas, sch)

    # 4. Net & ground labels (place pills below bottom-side IC pins so pin numbers stay 100% legible)
    bot_ic_pins = _collect_bottom_ic_pin_points(sch)
    for lbl in sch.labels:
        near_bot_pin = any(abs(int(lbl.x) - px) <= 24 and abs(int(lbl.y) - py) <= 24 for px, py in bot_ic_pins)
        _draw_net_label_on_canvas(canvas, lbl.name, float(lbl.x), float(lbl.y), place_below=near_bot_pin)

    return canvas.finalize_rgb()


def render_layout_comparison_png(
    original_image: Union[Path, str, bytes, np.ndarray],
    schematic: Union[SchematicModel, Dict[str, Any]],
    *,
    tile_id: str = "",
    output_path: Optional[Union[Path, str]] = None,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
) -> bytes:
    """
    Render a high-clarity side-by-side comparison PNG:
      - Left panel: `ORIGINAL SCAN`
      - Right panel: `GENERATED LAYOUT` (faithful vector rendering of `SchematicModel`)
      - Optional 3rd panel (`include_overlay=True`): `ALIGNMENT OVERLAY`

    Returns lossless PNG bytes (and saves to `output_path` if provided).
    """
    sch = _coerce_schematic(schematic)
    orig_bgr = _load_original_bgr(original_image)
    oh, ow = orig_bgr.shape[:2]
    palette = _DARK_THEME if theme == "dark" else _LIGHT_THEME

    # Size each panel for crisp legibility without exceeding Gemini's high-res sweet spot
    scale_panel = float(panel_max_dim) / float(max(1, max(ow, oh)))
    scale_panel = min(2.0, scale_panel)
    panel_w = max(560, int(round(ow * scale_panel)))
    panel_h = max(440, int(round(oh * scale_panel)))
    # Keep exact aspect ratio of original tile on both panels
    if ow > 0 and oh > 0:
        if panel_w / panel_h > ow / oh:
            panel_w = max(480, int(round(panel_h * (ow / oh))))
        else:
            panel_h = max(380, int(round(panel_w * (oh / ow))))

    interp = cv2.INTER_AREA if panel_w < ow else cv2.INTER_CUBIC
    orig_resized_bgr = cv2.resize(orig_bgr, (panel_w, panel_h), interpolation=interp)
    orig_pil = Image.fromarray(cv2.cvtColor(orig_resized_bgr, cv2.COLOR_BGR2RGB))

    world_bounds = _compute_aligned_world_bounds(sch, ow, oh)
    gen_pil = render_schematic_panel(sch, panel_w, panel_h, world_bounds, theme=theme)

    panels: List[Tuple[str, str, Image.Image]] = []
    left_sub = f"{tile_id}  ({ow}x{oh})" if tile_id else f"{ow}x{oh}px"
    panels.append(("ORIGINAL SCAN", left_sub, orig_pil))

    topo = extract_topology(sch)
    n_ic = sum(1 for c in sch.components if c.type in ("ic", "opamp", "opamp2"))
    n_xtal = sum(1 for c in sch.components if c.type == "crystal")
    n_ext = sum(1 for c in sch.components if c.type == "ext_port")
    n_uncon = len(topo.unconnected_pins)
    right_bits = [f"{len(sch.components)} comps"]
    if n_ic:
        right_bits.append(f"{n_ic} IC/opamp")
    if n_xtal:
        right_bits.append(f"{n_xtal} crystal")
    if n_ext:
        right_bits.append(f"{n_ext} ext_port")
    right_bits.append(f"{len(sch.wires)} wires")
    right_bits.append(f"{len(sch.junctions)} juncs")
    right_bits.append(f"{n_uncon} uncon")
    panels.append(("GENERATED LAYOUT", " | ".join(right_bits), gen_pil))

    if include_overlay:
        ov_pil = render_schematic_panel(
            sch,
            panel_w,
            panel_h,
            world_bounds,
            theme=theme,
            ghost_bgr=orig_resized_bgr,
            ghost_alpha=0.32,
        )
        panels.append(("ALIGNMENT OVERLAY", "32% scan ghost + vector layout", ov_pil))

    banner_h = 44
    footer_h = 34
    div_w = 6
    n_panels = len(panels)
    total_w = n_panels * panel_w + (n_panels - 1) * div_w
    total_h = banner_h + panel_h + footer_h

    out_im = Image.new("RGB", (total_w, total_h), palette["bg"])
    draw = ImageDraw.Draw(out_im)
    title_font = _get_font(17, kind="sans")
    sub_font = _get_font(13, kind="mono")
    footer_font = _get_font(12, kind="mono")

    for idx, (title, subtitle, p_img) in enumerate(panels):
        x_off = idx * (panel_w + div_w)
        # Banner
        draw.rectangle([x_off, 0, x_off + panel_w, banner_h], fill=palette["banner_bg"])
        draw.text((x_off + 14, 11), title, fill=palette["banner_fg"], font=title_font)
        t_bb = draw.textbbox((0, 0), title, font=title_font)
        sub_x = x_off + 26 + (t_bb[2] - t_bb[0])
        if sub_x < x_off + panel_w - 80:
            draw.text((sub_x, 14), subtitle, fill=palette["banner_sub"], font=sub_font)
        # Panel body
        out_im.paste(p_img, (x_off, banner_h))
        # Vertical divider
        if idx + 1 < n_panels:
            draw.rectangle(
                [x_off + panel_w, 0, x_off + panel_w + div_w, banner_h + panel_h],
                fill=palette["divider"],
            )

    # Bottom visual legend strip so Gemini & human reviewers decode every marker unambiguously
    draw.rectangle([0, banner_h + panel_h, total_w, total_h], fill=palette["footer_bg"])
    legend_text = (
        "LEGEND:  Symbols=Navy | Wires & Junction Dots=Green | IC Pin Numbers & Polcap (+)=Orange | "
        "Unconnected Pin=Red Square | External Port=Amber Hollow Circle | GND=Emerald 3-Bar | Net Label=Blue Pill"
    )
    draw.text((14, banner_h + panel_h + 9), legend_text, fill=palette["footer_fg"], font=footer_font)

    bio = io.BytesIO()
    out_im.save(bio, format="PNG", compress_level=3)
    png_bytes = bio.getvalue()

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(png_bytes)

    return png_bytes


# ---------------------------------------------------------------------------
# Structured Text Summary of Extracted Schematic (Paired with PNG for Gemini)
# ---------------------------------------------------------------------------

def summarize_schematic_for_eval(
    schematic: Union[SchematicModel, Dict[str, Any]],
    *,
    meta: Optional[Dict[str, Any]] = None,
    max_components: int = 120,
    max_nets: int = 80,
) -> Tuple[str, Dict[str, Any]]:
    """
    Build a concise, spatially-sorted structured text digest of extracted components,
    IC/op-amp pin lists, crystal terminals, external ports, and net connectivity,
    along with machine-readable `extraction_stats`.
    """
    sch = _coerce_schematic(schematic)
    topo: ExtractedTopology = extract_topology(sch)
    type_counts = Counter(c.type for c in sch.components)
    uncon_by_comp: Dict[str, List[str]] = {}
    for comp, pname, _ in topo.unconnected_pins:
        uncon_by_comp.setdefault(comp.id, []).append(str(pname))

    lines: List[str] = []
    lines.append(
        f"EXTRACTED SCHEMATIC SUMMARY: {len(sch.components)} components, "
        f"{len(sch.wires)} wires, {len(sch.junctions)} junctions, "
        f"{len(sch.labels)} labels, {len(topo.net_to_pins)} nets, "
        f"{len(topo.unconnected_pins)} unconnected pins."
    )
    if type_counts:
        tc_str = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
        lines.append(f"Component types: {tc_str}")
    if meta:
        lines.append(
            f"Image metadata: orig={meta.get('orig_width', '?')}x{meta.get('orig_height', '?')}, "
            f"ocr_tokens={meta.get('ocr_tokens_detected', '?')}, "
            f"ext_ports={meta.get('external_ports_detected', type_counts.get('ext_port', 0))}"
        )

    # Spatially sort components top-to-bottom, left-to-right for easy scan correlation
    sorted_comps = sorted(sch.components, key=lambda c: (int(c.y // 64), int(c.x), c.id))
    lines.append("\nCOMPONENTS (top-to-bottom, left-to-right):")
    for idx, c in enumerate(sorted_comps[:max_components]):
        ref = (c.refdes or "").strip() or f"<unlabeled:{c.id}>"
        pn = (c.part_number or "").strip()
        val = (c.value or "").strip()
        val_bits: List[str] = []
        if pn:
            val_bits.append(f"part={pn}")
        if val and val.lower() != pn.lower():
            val_bits.append(f"val={val}")
        val_str = (" " + " ".join(val_bits)) if val_bits else ""
        pin_nets = topo.component_pin_nets.get(c.id, {})
        uncon_set = set(uncon_by_comp.get(c.id, []))

        if c.type in ("ic", "opamp", "opamp2"):
            pin_parts: List[str] = []
            if c.custom_pins:
                for cp in c.custom_pins:
                    pname = str(cp.get("name", "?"))
                    side = str(cp.get("side") or "?")
                    net = pin_nets.get(pname, "UNCON")
                    nc_tag = "[NC]" if cp.get("connected") is False else ("[!UNCON]" if pname in uncon_set else "")
                    pin_parts.append(f"{pname}({side}):{net}{nc_tag}")
            else:
                for pname, net in pin_nets.items():
                    u_tag = "[!UNCON]" if pname in uncon_set else ""
                    pin_parts.append(f"{pname}:{net}{u_tag}")
            apex = (c.annotations or {}).get("apex_dir")
            apex_s = f" apex={apex}" if apex else ""
            src = (c.annotations or {}).get("ic_pin_source")
            src_s = f" pin_src={src}" if src else ""
            lines.append(
                f"  - {ref} [{c.type}]{val_str} rot={c.rotation}{apex_s}{src_s} @({c.x},{c.y}) "
                f"pins({len(pin_parts)})=[{', '.join(pin_parts)}]"
            )
        elif c.type == "crystal":
            term_n = 3 if _is_3pin_crystal(c) else 2
            pstr = ", ".join(
                f"{pn_k}:{net}{'[!UNCON]' if pn_k in uncon_set else ''}"
                for pn_k, net in pin_nets.items()
            )
            lines.append(
                f"  - {ref} [crystal {term_n}-pin]{val_str} rot={c.rotation} @({c.x},{c.y}) pins=[{pstr}]"
            )
        else:
            pstr = ", ".join(
                f"{pn_k}:{net}{'[!UNCON]' if pn_k in uncon_set else ''}"
                for pn_k, net in pin_nets.items()
            )
            lines.append(
                f"  - {ref} [{c.type}]{val_str} rot={c.rotation} @({c.x},{c.y}) pins=[{pstr}]"
            )

    if len(sorted_comps) > max_components:
        lines.append(f"  ... ({len(sorted_comps) - max_components} more components omitted)")

    # Nets summary (multi-pin nets first, then notable single-pin/floating nets)
    lines.append("\nNET CONNECTIONS:")
    sorted_nets = sorted(
        topo.net_to_pins.items(),
        key=lambda kv: (0 if kv[0] == "0" else 1, -len(kv[1]), kv[0]),
    )
    for net_name, pins in sorted_nets[:max_nets]:
        pins_preview = ", ".join(pins[:18])
        if len(pins) > 18:
            pins_preview += f", ... (+{len(pins) - 18})"
        lines.append(f"  - {net_name} ({len(pins)} pins): {pins_preview}")
    if len(sorted_nets) > max_nets:
        lines.append(f"  ... ({len(sorted_nets) - max_nets} more nets omitted)")

    if topo.unconnected_pins:
        u_items = [
            f"{(c.refdes or c.id)}.{pname}@({pt[0]},{pt[1]})"
            for c, pname, pt in topo.unconnected_pins[:30]
        ]
        lines.append(f"\nUNCONNECTED PINS ({len(topo.unconnected_pins)}): " + ", ".join(u_items))

    stats = {
        "components": len(sch.components),
        "ics": type_counts.get("ic", 0),
        "opamps": type_counts.get("opamp", 0) + type_counts.get("opamp2", 0),
        "crystals": type_counts.get("crystal", 0),
        "ext_ports": type_counts.get("ext_port", 0),
        "wires": len(sch.wires),
        "junctions": len(sch.junctions),
        "labels": len(sch.labels),
        "nets": len(topo.net_to_pins),
        "unconnected_pins": len(topo.unconnected_pins),
        "type_counts": dict(type_counts),
    }
    return "\n".join(lines), stats


# ---------------------------------------------------------------------------
# Gemini Evaluation Prompt & Vertex AI ADC Client (unified via training.pipeline)
# ---------------------------------------------------------------------------

from training.pipeline.prompts.evaluation import LAYOUT_EVAL_PROMPT_TEMPLATE


def _ensure_ssl_certs() -> None:
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            _log.warning("gemini_layout_evaluator._ensure_ssl_certs: optional step failed", exc_info=True)


def build_gemini_client(
    project: Optional[str] = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> Any:
    """Construct the Vertex AI ADC / API-key `google.genai.Client` via `training.pipeline.gemini_client`."""
    _ensure_ssl_certs()
    try:
        from training.pipeline.gemini_client import build_gemini_client as _shared_build

        return _shared_build(project=project, location=location, timeout_ms=timeout_ms, cached=False)
    except Exception:
        _log.warning("gemini_layout_evaluator.build_gemini_client: shared client fallback", exc_info=True)

    from google import genai
    from google.genai import types

    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT") or DEFAULT_GEMINI_PROJECT
    if gcp_project and not api_key:
        return genai.Client(enterprise=True, project=gcp_project, location=location, http_options=http_opts)
    if api_key:
        return genai.Client(api_key=api_key, http_options=http_opts)
    raise RuntimeError("Set GOOGLE_CLOUD_PROJECT (with Vertex AI ADC) or GEMINI_API_KEY to evaluate layouts.")


def _call_gemini_eval_structured(
    client: Any,
    model: str,
    prompt_text: str,
    png_bytes: bytes,
    *,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    base_backoff_s: float = 2.0,
) -> LayoutEvalResult:
    from google.genai import types

    last_err: Optional[Exception] = None
    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    use_thinking = bool(thinking_level)

    contents = [
        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        prompt_text,
    ]

    for attempt in range(max(1, int(max_retries))):
        try:
            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": LayoutEvalResult,
                "temperature": 0.0,
                "max_output_tokens": 16384,
                "http_options": http_opts,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=str(thinking_level).upper())

            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if not txt:
                raise ValueError("Empty response text from Gemini layout evaluator")
            return LayoutEvalResult.model_validate_json(txt)
        except Exception as exc:
            last_err = exc
            if use_thinking and "thinking" in str(exc).lower():
                use_thinking = False
            if attempt + 1 < max(1, int(max_retries)):
                backoff = min(30.0, float(base_backoff_s) * (2.0 ** attempt))
                logger.warning(
                    "Gemini layout eval attempt %d/%d failed (%s: %s); sleeping %.1fs",
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Gemini layout evaluation failed after {max_retries} attempts: {last_err}")


def _coerce_eval_result(raw: Any) -> LayoutEvalResult:
    if isinstance(raw, LayoutEvalResult):
        return raw
    if isinstance(raw, str):
        return LayoutEvalResult.model_validate_json(raw)
    if isinstance(raw, dict):
        return LayoutEvalResult.model_validate(raw)
    if hasattr(raw, "model_dump"):
        return LayoutEvalResult.model_validate(raw.model_dump())
    raise TypeError(f"Unsupported evaluator response type: {type(raw).__name__}")


def evaluate_layout_with_gemini(
    original_image: Union[Path, str, bytes, np.ndarray],
    schematic: Union[SchematicModel, Dict[str, Any]],
    *,
    tile_id: str = "tile",
    brand: str = "",
    stage: str = "",
    meta: Optional[Dict[str, Any]] = None,
    comparison_png_bytes: Optional[bytes] = None,
    comparison_png_path: Optional[Union[Path, str]] = None,
    client: Optional[Any] = None,
    eval_fn: Optional[Callable[[bytes, str], Any]] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    project: str = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate one tile's generated schematic layout against its original scan using
    Gemini (`gemini-4-neon`) or an injected offline `eval_fn(png_bytes, prompt_text)`.

    Returns a flat, JSON-serializable record containing all `LayoutEvalResult` fields
    plus execution metadata (`tile_id`, `brand`, `stage`, `status`, `model`, `elapsed_s`,
    `comparison_png`, `extraction_stats`, `evaluated_at`).
    """
    t0 = time.perf_counter()
    sch = _coerce_schematic(schematic)

    if comparison_png_bytes is None:
        png_bytes = render_layout_comparison_png(
            original_image,
            sch,
            tile_id=tile_id,
            output_path=comparison_png_path,
            panel_max_dim=panel_max_dim,
            theme=theme,
            include_overlay=include_overlay,
        )
    else:
        png_bytes = comparison_png_bytes
        if comparison_png_path is not None:
            out_p = Path(comparison_png_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(png_bytes)

    summary_text, extraction_stats = summarize_schematic_for_eval(sch, meta=meta)
    prompt_text = LAYOUT_EVAL_PROMPT_TEMPLATE.format(schematic_summary=summary_text)

    try:
        if eval_fn is not None:
            raw = eval_fn(png_bytes, prompt_text)
            parsed = _coerce_eval_result(raw)
        else:
            api_client = client or build_gemini_client(
                project=project,
                location=location,
                timeout_ms=timeout_ms,
            )
            parsed = _call_gemini_eval_structured(
                api_client,
                model,
                prompt_text,
                png_bytes,
                thinking_level=thinking_level,
                max_retries=max_retries,
                timeout_ms=timeout_ms,
            )

        elapsed_s = round(time.perf_counter() - t0, 2)
        payload = parsed.model_dump()
        return {
            "tile_id": str(tile_id),
            "brand": str(brand),
            "stage": str(stage),
            "status": "ok",
            "error": None,
            "model": str(model),
            "elapsed_s": elapsed_s,
            "evaluated_at": _utc_now_iso(),
            "comparison_png": str(comparison_png_path) if comparison_png_path else None,
            "extraction_stats": extraction_stats,
            **payload,
        }
    except Exception as exc:
        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "tile_id": str(tile_id),
            "brand": str(brand),
            "stage": str(stage),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "model": str(model),
            "elapsed_s": elapsed_s,
            "evaluated_at": _utc_now_iso(),
            "comparison_png": str(comparison_png_path) if comparison_png_path else None,
            "extraction_stats": extraction_stats,
            "summary": "",
            "overall_layout_score": None,
            "component_accuracy_score": None,
            "ic_pin_accuracy_score": None,
            "wire_routing_score": None,
            "labeling_score": None,
            "missing_components": [],
            "wrong_components": [],
            "ic_pin_errors": [],
            "wire_routing_errors": [],
            "label_errors": [],
            "top_actionable_fixes": [],
        }


# ---------------------------------------------------------------------------
# Resumable ThreadPool Batch Evaluation & Aggregation
# ---------------------------------------------------------------------------

def load_resumable_jsonl(jsonl_path: Union[Path, str]) -> Dict[str, Dict[str, Any]]:
    """Load previously completed `status == 'ok'` evaluation records keyed by `tile_id`."""
    p = Path(jsonl_path)
    out: Dict[str, Dict[str, Any]] = {}
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("tile_id") and rec.get("status") == "ok":
                out[str(rec["tile_id"])] = rec
    return out


def evaluate_batch_with_gemini(
    items: Sequence[Dict[str, Any]],
    *,
    jsonl_path: Optional[Union[Path, str]] = None,
    workers: int = 5,
    force: bool = False,
    client: Optional[Any] = None,
    eval_fn: Optional[Callable[[bytes, str], Any]] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    project: str = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a batch of tile layouts in parallel with retries, exponential backoff,
    resumable JSONL persistence, and full aggregate summary computation.

    Each item in `items` must provide:
      - `tile_id`: str
      - `original_image`: Path | str | bytes | np.ndarray
      - `schematic`: SchematicModel | dict
    Optional item keys:
      - `brand`, `stage`, `meta`, `comparison_png_bytes`, `comparison_png_path`
    """
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    jpath: Optional[Path] = Path(jsonl_path) if jsonl_path is not None else None
    if jpath is not None:
        jpath.parent.mkdir(parents=True, exist_ok=True)
        if not force and jpath.is_file():
            cached_by_id = load_resumable_jsonl(jpath)
        elif force and jpath.is_file():
            jpath.unlink()

    pending: List[Dict[str, Any]] = []
    results_by_id: Dict[str, Dict[str, Any]] = {}
    for item in items:
        tid = str(item["tile_id"])
        if tid in cached_by_id:
            rec = dict(cached_by_id[tid])
            rec["cached"] = True
            results_by_id[tid] = rec
        else:
            pending.append(item)

    shared_client = client
    if pending and eval_fn is None and shared_client is None:
        shared_client = build_gemini_client(project=project, location=location, timeout_ms=timeout_ms)

    write_lock = threading.Lock()
    done_count = len(results_by_id)
    total_count = len(items)

    def _run_one(item: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_layout_with_gemini(
            item["original_image"],
            item["schematic"],
            tile_id=str(item["tile_id"]),
            brand=str(item.get("brand") or ""),
            stage=str(item.get("stage") or ""),
            meta=item.get("meta"),
            comparison_png_bytes=item.get("comparison_png_bytes"),
            comparison_png_path=item.get("comparison_png_path"),
            client=shared_client,
            eval_fn=eval_fn,
            model=model,
            project=project,
            location=location,
            thinking_level=thinking_level,
            max_retries=max_retries,
            timeout_ms=timeout_ms,
            panel_max_dim=panel_max_dim,
            theme=theme,
            include_overlay=include_overlay,
        )

    if pending:
        max_workers = max(1, min(int(workers), len(pending)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one, item): str(item["tile_id"]) for item in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                rec["cached"] = False
                tid = str(rec["tile_id"])
                results_by_id[tid] = rec
                if jpath is not None:
                    with write_lock:
                        with jpath.open("a", encoding="utf-8") as jf:
                            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            jf.flush()
                done_count += 1
                if progress_cb is not None:
                    progress_cb(done_count, total_count, rec)

    ordered_results = [results_by_id[str(item["tile_id"])] for item in items if str(item["tile_id"]) in results_by_id]
    summary = aggregate_eval_results(ordered_results)
    return {
        "results": ordered_results,
        "summary": summary,
    }


def _safe_mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(sum(vals)) / float(len(vals)), 2)


def aggregate_eval_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute calibrated aggregate metrics, error taxonomy counts, per-brand scores,
    worst-performing tiles, and top recurring failure modes across an evaluation batch.
    """
    ok_recs = [r for r in results if r.get("status") == "ok" and r.get("overall_layout_score") is not None]
    err_recs = [r for r in results if r.get("status") != "ok"]

    overall_scores = [float(r["overall_layout_score"]) for r in ok_recs]
    comp_scores = [float(r["component_accuracy_score"]) for r in ok_recs if r.get("component_accuracy_score") is not None]
    ic_pin_scores = [float(r["ic_pin_accuracy_score"]) for r in ok_recs if r.get("ic_pin_accuracy_score") is not None]
    routing_scores = [float(r["wire_routing_score"]) for r in ok_recs if r.get("wire_routing_score") is not None]
    label_scores = [float(r["labeling_score"]) for r in ok_recs if r.get("labeling_score") is not None]

    missing_by_type: Counter[str] = Counter()
    wrong_pairs: Counter[str] = Counter()
    ic_pin_by_type: Counter[str] = Counter()
    wire_by_type: Counter[str] = Counter()
    failure_modes: Counter[str] = Counter()
    fix_bucket_counts: Counter[Tuple[str, str]] = Counter()
    fix_examples: Dict[Tuple[str, str], List[str]] = {}

    n_missing = 0
    n_wrong = 0
    n_ic_pin_err = 0
    n_wire_err = 0
    n_label_err = 0

    by_brand_buckets: Dict[str, List[Dict[str, Any]]] = {}

    for r in ok_recs:
        br = str(r.get("brand") or "unknown").strip().lower() or "unknown"
        by_brand_buckets.setdefault(br, []).append(r)

        for mc in r.get("missing_components") or []:
            n_missing += 1
            mtype = str(mc.get("type") or "unknown").strip().lower()
            missing_by_type[mtype] += 1
            failure_modes[f"missing:{mtype}"] += 1

        for wc in r.get("wrong_components") or []:
            n_wrong += 1
            pred = str(wc.get("predicted") or "?").strip().lower()
            exp = str(wc.get("expected") or "?").strip().lower()
            pair = f"{pred}->{exp}"
            wrong_pairs[pair] += 1
            failure_modes[f"wrong:{pair}"] += 1

        for ie in r.get("ic_pin_errors") or []:
            n_ic_pin_err += 1
            et = str(ie.get("error_type") or "unknown").strip().lower()
            ic_pin_by_type[et] += 1
            failure_modes[f"ic_pin:{et}"] += 1

        for we in r.get("wire_routing_errors") or []:
            n_wire_err += 1
            et = str(we.get("error_type") or "unknown").strip().lower()
            wire_by_type[et] += 1
            failure_modes[f"wire:{et}"] += 1

        for _le in r.get("label_errors") or []:
            n_label_err += 1
            failure_modes["label:mismatch"] += 1

        for fx in r.get("top_actionable_fixes") or []:
            cat = str(fx.get("category") or "algorithm").strip().lower()
            tgt = str(fx.get("target") or "general").strip().lower()
            desc = str(fx.get("description") or "").strip()
            key = (cat, tgt)
            fix_bucket_counts[key] += 1
            if desc:
                bucket_ex = fix_examples.setdefault(key, [])
                if len(bucket_ex) < 3 and desc not in bucket_ex:
                    bucket_ex.append(desc)

    per_brand: Dict[str, Dict[str, Any]] = {}
    for br, brecs in sorted(by_brand_buckets.items()):
        b_ic = [float(x["ic_pin_accuracy_score"]) for x in brecs if x.get("ic_pin_accuracy_score") is not None]
        per_brand[br] = {
            "tiles": len(brecs),
            "mean_overall_score": _safe_mean([float(x["overall_layout_score"]) for x in brecs]),
            "mean_component_score": _safe_mean([float(x["component_accuracy_score"]) for x in brecs]),
            "mean_ic_pin_score": _safe_mean(b_ic),
            "mean_routing_score": _safe_mean([float(x["wire_routing_score"]) for x in brecs]),
            "mean_labeling_score": _safe_mean([float(x["labeling_score"]) for x in brecs]),
        }

    top_recurring_failure_modes = [
        {"mode": mode, "count": cnt}
        for mode, cnt in failure_modes.most_common(15)
    ]

    prioritized_fixes = [
        {
            "category": cat,
            "target": tgt,
            "mentions": cnt,
            "examples": fix_examples.get((cat, tgt), []),
        }
        for (cat, tgt), cnt in fix_bucket_counts.most_common(12)
    ]

    worst_tiles = [
        {
            "tile_id": r["tile_id"],
            "brand": r.get("brand", ""),
            "overall_layout_score": r["overall_layout_score"],
            "component_accuracy_score": r["component_accuracy_score"],
            "ic_pin_accuracy_score": r["ic_pin_accuracy_score"],
            "wire_routing_score": r["wire_routing_score"],
            "labeling_score": r["labeling_score"],
            "summary": r.get("summary", ""),
        }
        for r in sorted(ok_recs, key=lambda x: float(x["overall_layout_score"]))[:10]
    ]

    total_errors = n_missing + n_wrong + n_ic_pin_err + n_wire_err + n_label_err

    return {
        "tiles_total": len(results),
        "tiles_ok": len(ok_recs),
        "tiles_error": len(err_recs),
        "ic_tiles_evaluated": len(ic_pin_scores),
        "mean_overall_score": _safe_mean(overall_scores),
        "median_overall_score": round(float(statistics.median(overall_scores)), 2) if overall_scores else None,
        "min_overall_score": round(min(overall_scores), 2) if overall_scores else None,
        "max_overall_score": round(max(overall_scores), 2) if overall_scores else None,
        "mean_component_score": _safe_mean(comp_scores),
        "mean_ic_pin_score": _safe_mean(ic_pin_scores),
        "mean_routing_score": _safe_mean(routing_scores),
        "mean_labeling_score": _safe_mean(label_scores),
        "error_counts": {
            "total": total_errors,
            "missing_components": n_missing,
            "wrong_components": n_wrong,
            "ic_pin_errors": n_ic_pin_err,
            "wire_routing_errors": n_wire_err,
            "label_errors": n_label_err,
            "missing_by_type": dict(missing_by_type.most_common()),
            "wrong_by_pair": dict(wrong_pairs.most_common(15)),
            "ic_pin_by_type": dict(ic_pin_by_type.most_common()),
            "wire_by_type": dict(wire_by_type.most_common()),
        },
        "per_brand": per_brand,
        "top_recurring_failure_modes": top_recurring_failure_modes,
        "prioritized_fixes": prioritized_fixes,
        "worst_tiles": worst_tiles,
    }


def compare_eval_summaries(
    prev_summary: Dict[str, Any],
    curr_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare two iteration summaries (previous vs current) and return exact score deltas,
    error-count deltas, and a boolean `improved` verdict.
    """
    prev = prev_summary.get("summary", prev_summary)
    curr = curr_summary.get("summary", curr_summary)

    def _diff(key: str) -> Optional[float]:
        a = prev.get(key)
        b = curr.get(key)
        if a is None or b is None:
            return None
        return round(float(b) - float(a), 2)

    delta_overall = _diff("mean_overall_score")
    delta_component = _diff("mean_component_score")
    delta_ic_pin = _diff("mean_ic_pin_score")
    delta_routing = _diff("mean_routing_score")
    delta_labeling = _diff("mean_labeling_score")

    prev_err = prev.get("error_counts") or {}
    curr_err = curr.get("error_counts") or {}
    err_keys = (
        "total",
        "missing_components",
        "wrong_components",
        "ic_pin_errors",
        "wire_routing_errors",
        "label_errors",
    )
    error_deltas = {
        k: int(curr_err.get(k, 0)) - int(prev_err.get(k, 0))
        for k in err_keys
    }

    improved = False
    if delta_overall is not None:
        if delta_overall > 0.0:
            improved = True
        elif abs(delta_overall) < 0.05 and error_deltas["total"] < 0:
            improved = True

    return {
        "delta_overall": delta_overall,
        "delta_component": delta_component,
        "delta_ic_pin": delta_ic_pin,
        "delta_routing": delta_routing,
        "delta_labeling": delta_labeling,
        "error_deltas": error_deltas,
        "improved": improved,
    }


def format_eval_report_markdown(
    iteration: str,
    summary: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    *,
    comparison: Optional[Dict[str, Any]] = None,
    compare_label: Optional[str] = None,
) -> str:
    """Format a concise, actionable Markdown evaluation report (`report.md`)."""
    def _fmt_num(val: Optional[float]) -> str:
        return f"{val:.2f}" if val is not None else "n/a"

    def _fmt_delta(val: Optional[float]) -> str:
        if val is None:
            return "—"
        sign = "+" if val > 0 else ""
        return f"{sign}{val:.2f}"

    lines: List[str] = [
        f"# Gemini Layout Evaluation Report — `{iteration}`",
        "",
        f"- **Tiles Evaluated:** {summary['tiles_ok']}/{summary['tiles_total']} OK "
        f"(IC/op-amp tiles: {summary['ic_tiles_evaluated']}, errors: {summary['tiles_error']})",
    ]
    if comparison is not None:
        verdict = "IMPROVED" if comparison.get("improved") else "NOT IMPROVED"
        ref_lbl = f" vs `{compare_label}`" if compare_label else ""
        lines.append(
            f"- **Iteration Delta{ref_lbl}:** **{verdict}** "
            f"(overall `{_fmt_delta(comparison.get('delta_overall'))}`, "
            f"IC pin `{_fmt_delta(comparison.get('delta_ic_pin'))}`, "
            f"routing `{_fmt_delta(comparison.get('delta_routing'))}`, "
            f"total errors `{comparison['error_deltas']['total']:+d}`)"
        )

    lines.extend(
        [
            "",
            "## Aggregate Scores",
            "",
            "| Metric | Score (0-100) | Delta |",
            "| --- | ---: | ---: |",
            f"| **Overall Layout** | **{_fmt_num(summary.get('mean_overall_score'))}** | {_fmt_delta(comparison.get('delta_overall') if comparison else None)} |",
            f"| Component Accuracy | {_fmt_num(summary.get('mean_component_score'))} | {_fmt_delta(comparison.get('delta_component') if comparison else None)} |",
            f"| IC Pin Accuracy | {_fmt_num(summary.get('mean_ic_pin_score'))} | {_fmt_delta(comparison.get('delta_ic_pin') if comparison else None)} |",
            f"| Wire Routing | {_fmt_num(summary.get('mean_routing_score'))} | {_fmt_delta(comparison.get('delta_routing') if comparison else None)} |",
            f"| Labeling | {_fmt_num(summary.get('mean_labeling_score'))} | {_fmt_delta(comparison.get('delta_labeling') if comparison else None)} |",
        ]
    )

    ec = summary.get("error_counts") or {}
    ed = (comparison or {}).get("error_deltas") or {}
    lines.extend(
        [
            "",
            "## Error Breakdown",
            "",
            "| Error Category | Count | Delta | Top Subtypes |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    sub_maps = [
        ("Missing Components", "missing_components", ec.get("missing_by_type") or {}),
        ("Wrong Components", "wrong_components", ec.get("wrong_by_pair") or {}),
        ("IC Pin Errors", "ic_pin_errors", ec.get("ic_pin_by_type") or {}),
        ("Wire Routing Errors", "wire_routing_errors", ec.get("wire_by_type") or {}),
        ("Label Errors", "label_errors", {}),
    ]
    for title, key, sub in sub_maps:
        cnt = int(ec.get(key, 0))
        d_str = f"{int(ed[key]):+d}" if key in ed else "—"
        sub_str = ", ".join(f"`{k}` ({v})" for k, v in list(sub.items())[:5]) or "—"
        lines.append(f"| {title} | {cnt} | {d_str} | {sub_str} |")

    if summary.get("top_recurring_failure_modes"):
        lines.extend(["", "## Top Recurring Failure Modes", ""])
        for item in summary["top_recurring_failure_modes"][:10]:
            lines.append(f"- `{item['mode']}` — **{item['count']}** occurrences")

    if summary.get("prioritized_fixes"):
        lines.extend(["", "## Prioritized Actionable Fixes (Next Iteration)", ""])
        for idx, fx in enumerate(summary["prioritized_fixes"][:10], start=1):
            ex = fx["examples"][0] if fx.get("examples") else ""
            lines.append(
                f"{idx}. **[{fx['category'].upper()}] `{fx['target']}`** ({fx['mentions']} tiles): {ex}"
            )

    lines.extend(
        [
            "",
            "## Per-Tile Results",
            "",
            "| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in sorted(results, key=lambda x: float(x.get("overall_layout_score") or -1.0)):
        if r.get("status") != "ok":
            lines.append(f"| `{r['tile_id']}` | {r.get('brand', '')} | ERROR | — | — | — | — | `{r.get('error', '')}` |")
            continue
        err_tuple = (
            f"{len(r.get('missing_components') or [])}/"
            f"{len(r.get('wrong_components') or [])}/"
            f"{len(r.get('ic_pin_errors') or [])}/"
            f"{len(r.get('wire_routing_errors') or [])}/"
            f"{len(r.get('label_errors') or [])}"
        )
        lines.append(
            f"| `{r['tile_id']}` | {r.get('brand', '')} | {_fmt_num(r.get('overall_layout_score'))} | "
            f"{_fmt_num(r.get('component_accuracy_score'))} | {_fmt_num(r.get('ic_pin_accuracy_score'))} | "
            f"{_fmt_num(r.get('wire_routing_score'))} | {_fmt_num(r.get('labeling_score'))} | {err_tuple} |"
        )

    lines.append("")
    return "\n".join(lines)
