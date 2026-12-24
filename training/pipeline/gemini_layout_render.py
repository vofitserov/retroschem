"""
High-Clarity Schematic Vector & Side-by-Side Comparison PNG Renderer.

Renders an original vintage schematic tile alongside a crisp, spatially-aligned vector
rendering of an extracted `SchematicModel` (supporting discrete passives, inductors/tapped
coils/transformers with coupled magnetic cores, diodes/transistors, rectangular ICs &
triangular op-amps with numbered pins, 2-pin & 3-pin crystals/ceramic filters, external
ports, grounds, wires, junction dots, net labels, refdes, and values).
"""

from __future__ import annotations

from collections import Counter
import io
import math
import os
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.models import ComponentModel, SchematicModel
from backend.netlist import extract_topology
from backend.vintage_library import (
    get_component_world_bbox,
    get_component_world_pins,
    transform_point,
)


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
    for w in schematic.wires:
        connected.add((int(w.x1), int(w.y1)))
        connected.add((int(w.x2), int(w.y2)))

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


# ---------------------------------------------------------------------------
# Crystal Symbol Drawing Helpers
# ---------------------------------------------------------------------------

def _draw_crystal_2pin_custom(
    canvas: _VectorCanvas,
    custom_pins: Sequence[Dict[str, Any]],
    p_fn: Callable[[float, float], Tuple[float, float]],
    stroke: Tuple[int, int, int],
    body_fill: Tuple[int, int, int],
) -> None:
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

    c0 = (mx - ux * plate_off, my - uy * plate_off)
    c1 = (mx + ux * plate_off, my + uy * plate_off)
    for (x1, y1, x2, y2, w) in (
        (p0[0], p0[1], c0[0], c0[1], 2.0),
        (p1[0], p1[1], c1[0], c1[1], 2.0),
        (c0[0] - nx * plate_half_w, c0[1] - ny * plate_half_w, c0[0] + nx * plate_half_w, c0[1] + ny * plate_half_w, 2.4),
        (c1[0] - nx * plate_half_w, c1[1] - ny * plate_half_w, c1[0] + nx * plate_half_w, c1[1] + ny * plate_half_w, 2.4),
    ):
        a, b = p_fn(x1, y1), p_fn(x2, y2)
        canvas.line(a[0], a[1], b[0], b[1], stroke, w)

    r_pts = [
        (mx - ux * rect_half_a - nx * rect_half_w, my - uy * rect_half_a - ny * rect_half_w),
        (mx + ux * rect_half_a - nx * rect_half_w, my + uy * rect_half_a - ny * rect_half_w),
        (mx + ux * rect_half_a + nx * rect_half_w, my + uy * rect_half_a + ny * rect_half_w),
        (mx - ux * rect_half_a + nx * rect_half_w, my - uy * rect_half_a + ny * rect_half_w),
    ]
    canvas.polyline([p_fn(x, y) for x, y in r_pts], stroke, 2.0, closed=True, fill_rgb=body_fill)


def _draw_crystal_3pin_custom(
    canvas: _VectorCanvas,
    custom_pins: Sequence[Dict[str, Any]],
    p_fn: Callable[[float, float], Tuple[float, float]],
    stroke: Tuple[int, int, int],
    body_fill: Tuple[int, int, int],
) -> None:
    pts = [(float(cp.get("dx", 0)), float(cp.get("dy", 0)), str(cp.get("name", "")).upper()) for cp in custom_pins[:3]]
    gnd_idx = next((i for i, (_, _, nm) in enumerate(pts) if nm in ("GND", "3", "G", "C")), None)
    if gnd_idx is None:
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
    ux, uy = vx / dist, vy / dist
    nx, ny = -uy, ux
    mx, my = 0.5 * (smx + gnd_pt[0]), 0.5 * (smy + gnd_pt[1])
    split_sep = max(16.0, math.hypot(split_pts[1][0] - split_pts[0][0], split_pts[1][1] - split_pts[0][1]))

    plate_off = min(13.0, dist * 0.24)
    rect_half_t = min(7.0, plate_off * 0.56)
    rect_half_l = max(14.0, split_sep * 0.52)
    split_plate_half = max(6.0, split_sep * 0.22)
    gnd_plate_half = max(9.0, rect_half_l * 0.52)

    slab = [
        (mx - ux * rect_half_t - nx * rect_half_l, my - uy * rect_half_t - ny * rect_half_l),
        (mx + ux * rect_half_t - nx * rect_half_l, my + uy * rect_half_t - ny * rect_half_l),
        (mx + ux * rect_half_t + nx * rect_half_l, my + uy * rect_half_t + ny * rect_half_l),
        (mx - ux * rect_half_t + nx * rect_half_l, my - uy * rect_half_t + ny * rect_half_l),
    ]
    canvas.polyline([p_fn(x, y) for x, y in slab], stroke, 2.0, closed=True, fill_rgb=body_fill)

    def _seg(x1: float, y1: float, x2: float, y2: float, w: float = 2.0) -> None:
        a, b = p_fn(x1, y1), p_fn(x2, y2)
        canvas.line(a[0], a[1], b[0], b[1], stroke, w)

    for sp in split_pts:
        proj_n = (sp[0] - mx) * nx + (sp[1] - my) * ny
        pl_c = (mx - ux * plate_off + nx * proj_n, my - uy * plate_off + ny * proj_n)
        _seg(sp[0], sp[1], pl_c[0], pl_c[1])
        _seg(
            pl_c[0] - nx * split_plate_half,
            pl_c[1] - ny * split_plate_half,
            pl_c[0] + nx * split_plate_half,
            pl_c[1] + ny * split_plate_half,
            2.4,
        )

    gnd_c = (mx + ux * plate_off, my + uy * plate_off)
    _seg(gnd_pt[0], gnd_pt[1], gnd_c[0], gnd_c[1])
    _seg(
        gnd_c[0] - nx * gnd_plate_half,
        gnd_c[1] - ny * gnd_plate_half,
        gnd_c[0] + nx * gnd_plate_half,
        gnd_c[1] + ny * gnd_plate_half,
        2.4,
    )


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
    custom_pins = comp.custom_pins or []
    if len(custom_pins) == 2:
        _draw_crystal_2pin_custom(canvas, custom_pins, p_fn, stroke, body_fill)
        return
    if len(custom_pins) >= 3:
        _draw_crystal_3pin_custom(canvas, custom_pins, p_fn, stroke, body_fill)
        return

    def _line(x1: float, y1: float, x2: float, y2: float, w: float = 2.0) -> None:
        a, b = p_fn(x1, y1), p_fn(x2, y2)
        canvas.line(a[0], a[1], b[0], b[1], stroke, w)

    def _poly(pts: Sequence[Tuple[float, float]]) -> None:
        canvas.polyline([p_fn(x, y) for x, y in pts], stroke, 2.0, closed=True, fill_rgb=body_fill)

    if _is_3pin_crystal(comp):
        _poly([(2, 26), (30, 26), (30, 40), (2, 40)])
        _line(0, 0, 0, 20)
        _line(-6, 20, 10, 20, 2.4)
        _line(32, 0, 32, 20)
        _line(22, 20, 38, 20, 2.4)
        _line(16, 46, 16, 64)
        _line(6, 46, 26, 46, 2.4)
    else:
        _line(16, 0, 16, 20)
        _line(16, 44, 16, 64)
        _line(4, 20, 28, 20, 2.4)
        _line(4, 44, 28, 44, 2.4)
        _poly([(6, 25), (26, 25), (26, 39), (6, 39)])


# ---------------------------------------------------------------------------
# Per-Category Component Drawing Helpers
# ---------------------------------------------------------------------------

class _ComponentPen:
    """Local-to-world drawing helper bound to a single component's transform and palette."""

    def __init__(self, canvas: _VectorCanvas, comp: ComponentModel) -> None:
        self.canvas = canvas
        self.comp = comp
        self.theme = canvas.theme
        self.stroke = self.theme["symbol"]
        self.body_fill = self.theme["symbol_fill"]
        self._rot = (comp.rotation or "R0").upper()

    def p(self, dx: float, dy: float) -> Tuple[float, float]:
        r = self._rot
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
        return (self.comp.x + tx, self.comp.y + ty)

    def line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        w: float = 2.0,
        col: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        a = self.p(x1, y1)
        b = self.p(x2, y2)
        self.canvas.line(a[0], a[1], b[0], b[1], col or self.stroke, w)

    def poly(
        self,
        pts: Sequence[Tuple[float, float]],
        closed: bool = False,
        fill: Optional[Tuple[int, int, int]] = None,
        w: float = 2.0,
        col: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        self.canvas.polyline([self.p(x, y) for x, y in pts], col or self.stroke, w, closed=closed, fill_rgb=fill)

    def circle(
        self,
        cx: float,
        cy: float,
        rad: float,
        w: float = 2.0,
        fill: Optional[Tuple[int, int, int]] = None,
        col: Optional[Tuple[int, int, int]] = None,
    ) -> None:
        wx, wy = self.p(cx, cy)
        self.canvas.circle(wx, wy, rad, col or self.stroke, w, fill_rgb=fill)


def _resolve_opamp_triangle_geometry(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    pins_by_side: Dict[str, List[Tuple[Dict[str, Any], float, float]]],
    annotations: Dict[str, Any],
) -> Tuple[str, str, str, Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    apex_dir = str(annotations.get("apex_dir") or "").upper()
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
    return apex_dir, base_side, apex_side, v_a, v_b, v_apex


def _draw_custom_opamp_pins(
    pen: _ComponentPen,
    pins_by_side: Dict[str, List[Tuple[Dict[str, Any], float, float]]],
    apex_dir: str,
    base_side: str,
    apex_side: str,
    v_a: Tuple[float, float],
    v_b: Tuple[float, float],
    v_apex: Tuple[float, float],
) -> None:
    canvas, theme = pen.canvas, pen.theme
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
                    pen.line(dx, dy, wx_w, wy_w, 1.9)
            else:
                wpx, wpy = pen.p(dx, dy)
                canvas.line(wpx - 4, wpy - 4, wpx + 4, wpy + 4, theme["pin_nc"], 1.4)
                canvas.line(wpx + 4, wpy - 4, wpx - 4, wpy + 4, theme["pin_nc"], 1.4)

            wtx, wty = pen.p(lbl_x, lbl_y)
            canvas.add_text(
                str(cp.get("name", "")),
                wtx,
                wty,
                theme["ic_pin_num"] if is_conn_pin else theme["pin_nc"],
                size_world=12.0,
                min_px=11,
                halo=True,
            )


def _draw_custom_opamp(pen: _ComponentPen) -> bool:
    comp, canvas, theme = pen.comp, pen.canvas, pen.theme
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

    apex_dir, base_side, apex_side, v_a, v_b, v_apex = _resolve_opamp_triangle_geometry(
        x0, y0, x1, y1, pins_by_side, comp.annotations or {}
    )
    pen.poly([v_a, v_b, v_apex], closed=True, fill=pen.body_fill, w=2.2)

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
            pen.line(gx - 4.0, gy, gx + 4.0, gy, 1.8)
            if is_plus:
                pen.line(gx, gy - 4.0, gx, gy + 4.0, 1.8)

    _draw_custom_opamp_pins(pen, pins_by_side, apex_dir, base_side, apex_side, v_a, v_b, v_apex)

    ref_str = (comp.refdes or "").strip()
    pn_str = (comp.part_number or comp.model or comp.value or "").strip()
    tcx = (v_a[0] + v_b[0] + v_apex[0]) / 3.0
    tcy = (v_a[1] + v_b[1] + v_apex[1]) / 3.0
    icx, icy = pen.p(tcx, tcy)
    if body_w >= 80 and body_h >= 64:
        max_lw = max(46.0, min(body_w, body_h) * 0.78)
        if ref_str and pn_str and ref_str.lower() != pn_str.lower():
            canvas.add_text(ref_str, icx, icy - 11.0, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
            canvas.add_text(pn_str, icx, icy + 11.0, theme["part_num"], 14.5, min_px=12, max_width_world=max_lw)
        elif ref_str or pn_str:
            canvas.add_text(ref_str or pn_str, icx, icy, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
        return True
    return False


def _draw_custom_ic(pen: _ComponentPen) -> bool:
    comp, canvas, theme = pen.comp, pen.canvas, pen.theme
    cbox = _get_custom_bbox_local(comp)
    assert cbox is not None
    x0, y0, x1, y1 = cbox
    body_w = max(32.0, x1 - x0)
    body_h = max(32.0, y1 - y0)
    is_horiz_body = body_w >= body_h

    pen.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=pen.body_fill, w=2.2)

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
    pen.poly(notch_pts, closed=False, w=1.8)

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
            pen.line(dx, dy, dx + inx * 4.0, dy + iny * 4.0, 1.8)
        else:
            wpx, wpy = pen.p(dx, dy)
            canvas.line(wpx - 4, wpy - 4, wpx + 4, wpy + 4, theme["pin_nc"], 1.4)
            canvas.line(wpx + 4, wpy - 4, wpx - 4, wpy + 4, theme["pin_nc"], 1.4)

        wtx, wty = pen.p(dx + inx * 13.5, dy + iny * 13.5)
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
    icx, icy = pen.p(0.5 * (x0 + x1), 0.5 * (y0 + y1))
    if body_w >= 60 and body_h >= 48:
        max_lw = max(40.0, (body_w if is_horiz_body else body_h) - 26.0)
        if ref_str and pn_str and ref_str.lower() != pn_str.lower():
            canvas.add_text(ref_str, icx, icy - 11.0, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
            canvas.add_text(pn_str, icx, icy + 11.0, theme["part_num"], 15.0, min_px=12, max_width_world=max_lw)
        elif ref_str or pn_str:
            canvas.add_text(ref_str or pn_str, icx, icy, theme["refdes"], 16.0, min_px=13, max_width_world=max_lw)
        return True
    return False


def _draw_passive_symbol(pen: _ComponentPen) -> None:
    ct = pen.comp.type
    if ct in ("res", "varres"):
        pen.poly(
            [
                (16, 16), (16, 28),
                (25, 33), (7, 41), (25, 49), (7, 57), (25, 65), (7, 73), (25, 81),
                (16, 85), (16, 96),
            ]
        )
        if ct == "varres":
            pen.line(48, 48, 26, 48)
            pen.poly([(24, 48), (33, 43), (33, 53)], closed=True, fill=pen.stroke)
            pen.line(4, 75, 28, 35, 1.7)
            pen.poly([(29, 34), (22, 38), (27, 42)], closed=True, fill=pen.stroke, w=1.4)
        return

    pen.line(16, 0, 16, 27)
    pen.line(16, 37, 16, 64)
    pen.line(2, 27, 30, 27, 2.3)
    if ct == "polcap":
        pts = [(2.0 + (28.0 * k) / 8.0, 41.0 - 4.5 * math.sin((math.pi * k) / 8.0)) for k in range(9)]
        pen.poly(pts, w=2.3)
        px_p, py_p = pen.p(26, 15)
        pen.canvas.line(px_p - 5.0, py_p, px_p + 5.0, py_p, pen.theme["plus_mark"], 2.2)
        pen.canvas.line(px_p, py_p - 5.0, px_p, py_p + 5.0, pen.theme["plus_mark"], 2.2)
    else:
        pen.line(2, 37, 30, 37, 2.3)
        if ct == "varcap":
            pen.line(3, 52, 29, 12, 1.8)
            pen.poly([(29, 12), (27.5, 20.5), (21.5, 16.5)], closed=True, fill=pen.stroke, w=1.4)


def _draw_inductor_or_transformer_symbol(pen: _ComponentPen) -> None:
    comp = pen.comp
    ct = comp.type
    if ct in ("ind", "ind_tapped"):
        pen.line(16, 16, 16, 24)
        for k in range(4):
            y0_l = 24.0 + k * 16.0
            pts = [(16.0 + 10.0 * math.sin((math.pi * t) / 8.0), y0_l + (16.0 * t) / 8.0) for t in range(9)]
            pen.poly(pts)
        pen.line(16, 88, 16, 96)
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
            pen.line(body_x, tdy, tdx, tdy)
            pen.circle(body_x, tdy, 2.5, w=0, fill=pen.stroke)
        return

    pen.line(0, 16, 14, 16)
    pen.line(0, 96, 14, 96)
    for k in range(4):
        y0_l = 16.0 + k * 20.0
        pts = [(14.0 + 9.0 * math.sin((math.pi * t) / 8.0), y0_l + (20.0 * t) / 8.0) for t in range(9)]
        pen.poly(pts)
    pen.line(29, 20, 29, 92, 2.2)
    pen.line(35, 20, 35, 92, 2.2)
    pen.line(50, 16, 64, 16)
    pen.line(50, 96, 64, 96)
    for k in range(4):
        y0_l = 16.0 + k * 20.0
        pts = [(50.0 - 9.0 * math.sin((math.pi * t) / 8.0), y0_l + (20.0 * t) / 8.0) for t in range(9)]
        pen.poly(pts)
    pen.circle(8, 26, 2.6, w=0, fill=pen.stroke)
    pen.circle(56, 26, 2.6, w=0, fill=pen.stroke)


def _draw_diode_symbol(pen: _ComponentPen) -> None:
    ct = pen.comp.type
    pen.line(16, 0, 16, 20)
    pen.line(16, 44, 16, 64)
    if ct == "diode":
        pen.poly([(5, 20), (27, 20), (16, 44)], closed=True, fill=pen.body_fill)
        pen.line(5, 44, 27, 44, 2.3)
    else:
        pen.poly([(5, 44), (27, 44), (16, 20)], closed=True, fill=pen.body_fill)
        pen.line(5, 20, 27, 20, 2.3)
        pen.line(5, 20, 1, 14, 2.0)
        pen.line(27, 20, 31, 26, 2.0)


def _draw_transistor_symbol(pen: _ComponentPen) -> None:
    comp = pen.comp
    ct = comp.type
    if ct in ("npn", "pnp"):
        pen.circle(48, 48, 28, w=2.0, fill=pen.body_fill)
        pen.line(0, 48, 36, 48)
        pen.line(36, 28, 36, 68, 3.2)
        cp_map = {str(cp.get("name", "")): (int(cp.get("dx", 0)), int(cp.get("dy", 0))) for cp in (comp.custom_pins or ())}
        top_pt = cp_map.get("C" if ct == "npn" else "E", (64, 0))
        bot_pt = cp_map.get("E" if ct == "npn" else "C", (64, 96))
        pen.line(36, 38, 64, 18)
        if top_pt[0] > 64:
            pen.line(64, 18, 64, top_pt[1])
            pen.line(64, top_pt[1], top_pt[0], top_pt[1])
        else:
            pen.line(64, 18, 64, 0)
        pen.line(36, 58, 64, 78)
        if bot_pt[0] > 64:
            pen.line(64, 78, 64, bot_pt[1])
            pen.line(64, bot_pt[1], bot_pt[0], bot_pt[1])
        else:
            pen.line(64, 78, 64, 96)
        if ct == "npn":
            pen.poly([(58, 74), (48, 72), (53, 65)], closed=True, fill=pen.stroke)
        else:
            pen.poly([(42, 34), (52, 31), (47, 24)], closed=True, fill=pen.stroke)
        return

    if ct in ("njf", "pjf"):
        pen.circle(38, 48, 26, w=2.0, fill=pen.body_fill)
        pen.line(30, 24, 30, 72, 3.0)
        cp_map = {str(cp.get("name", "")): (int(cp.get("dx", 0)), int(cp.get("dy", 0))) for cp in (comp.custom_pins or ())}
        top_pt = cp_map.get("D" if ct == "njf" else "S", (48, 0))
        bot_pt = cp_map.get("S" if ct == "njf" else "D", (48, 96))
        pen.line(30, 32, 48, 32)
        if top_pt[0] > 48:
            pen.line(48, 32, 48, top_pt[1])
            pen.line(48, top_pt[1], top_pt[0], top_pt[1])
        else:
            pen.line(48, 32, 48, 0)
        pen.line(30, 64, 48, 64)
        if bot_pt[0] > 48:
            pen.line(48, 64, 48, bot_pt[1])
            pen.line(48, bot_pt[1], bot_pt[0], bot_pt[1])
        else:
            pen.line(48, 64, 48, 96)
        pen.line(0, 64, 30, 64)
        if ct == "njf":
            pen.poly([(29, 64), (20, 59), (20, 69)], closed=True, fill=pen.stroke)
        else:
            pen.poly([(15, 64), (24, 59), (24, 69)], closed=True, fill=pen.stroke)
        return

    pen.circle(38, 48, 26, w=2.0, fill=pen.body_fill)
    pen.line(0, 80, 24, 80)
    pen.line(24, 28, 24, 80)
    pen.line(31, 24, 31, 40)
    pen.line(31, 44, 31, 60)
    pen.line(31, 64, 31, 80)
    pen.line(31, 32, 48, 32)
    pen.line(48, 32, 48, 0)
    pen.line(31, 72, 48, 72)
    pen.line(48, 72, 48, 96)
    pen.line(31, 52, 48, 52)
    pen.line(48, 52, 48, 72)


def _draw_standard_opamp_symbol(pen: _ComponentPen) -> None:
    comp, canvas, theme = pen.comp, pen.canvas, pen.theme
    pen.poly([(-32, 30), (-32, 98), (32, 64)], closed=True, fill=pen.body_fill)
    if comp.type == "opamp2":
        pen.line(0, 32, 0, 47)
        pen.line(0, 81, 0, 96)
    pen.line(-26, 48, -18, 48, 1.7)
    pen.line(-26, 80, -18, 80, 1.7)
    pen.line(-22, 76, -22, 84, 1.7)

    op_pins = (comp.annotations or {}).get("ic_pins") or []
    if not (isinstance(op_pins, list) and len(op_pins) >= 3):
        return
    by_side: Dict[str, List[Dict[str, Any]]] = {"L": [], "R": [], "T": [], "B": []}
    for ip in op_pins:
        if isinstance(ip, dict) and ip.get("side") in by_side:
            by_side[ip["side"]].append(ip)
    for s in ("L", "R", "T", "B"):
        by_side[s].sort(key=lambda a: float(a.get("rel_pos", 0.0) or 0.0))
    for idx, ip in enumerate(by_side["L"]):
        y_off = 64.0 if len(by_side["L"]) == 1 else (44.0 if idx == 0 else 84.0)
        tx, ty = pen.p(-38, y_off)
        canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
    for ip in by_side["R"]:
        tx, ty = pen.p(39, 58)
        canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
    for idx, ip in enumerate(by_side["T"]):
        t_val = 0.45 if len(by_side["T"]) == 1 else (0.28 + 0.36 * (idx / max(1, len(by_side["T"]) - 1)))
        lx, ly = -32.0 + t_val * 64.0, 30.0 + t_val * 34.0
        pen.line(lx, ly, lx, ly - 9.0, 1.6)
        tx, ty = pen.p(lx, ly - 15.0)
        canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)
    for idx, ip in enumerate(by_side["B"]):
        t_val = 0.45 if len(by_side["B"]) == 1 else (0.28 + 0.36 * (idx / max(1, len(by_side["B"]) - 1)))
        lx, ly = -32.0 + t_val * 64.0, 98.0 - t_val * 34.0
        pen.line(lx, ly, lx, ly + 9.0, 1.6)
        tx, ty = pen.p(lx, ly + 15.0)
        canvas.add_text(str(ip.get("pin", "")), tx, ty, theme["ic_pin_num"], 11.5, min_px=11)


def _draw_standard_or_dynamic_ic_symbol(pen: _ComponentPen) -> None:
    comp, canvas, theme = pen.comp, pen.canvas, pen.theme
    dyn = _get_dynamic_ic_dims(comp)
    if dyn is not None:
        x0, y0, x1, y1 = dyn["x0"], dyn["y0"], dyn["x1"], dyn["y1"]
        body_w, body_h = x1 - x0, y1 - y0
        pen.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True, fill=pen.body_fill, w=2.2)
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
                    pen.line(bx, by, sx, sy, 1.8)
                wtx, wty = pen.p(tx, ty)
                canvas.add_text(
                    str(ip.get("pin", "")),
                    wtx,
                    wty,
                    theme["ic_pin_num"] if is_conn else theme["pin_nc"],
                    11.5,
                    min_px=11,
                )
        ic_txt = (comp.part_number or comp.value or comp.model or "IC").strip()
        icx, icy = pen.p(0.5 * (x0 + x1), 0.5 * (y0 + y1))
        canvas.add_text(ic_txt, icx, icy, theme["refdes"], 15.0, min_px=12, max_width_world=body_w - 24)
        return

    dip_pts: List[Tuple[float, float]] = [(-22, 18), (2, 18)]
    for k in range(1, 10):
        th = (math.pi * k) / 10.0
        dip_pts.append((8.0 - 6.0 * math.cos(th), 18.0 + 6.0 * math.sin(th)))
    dip_pts.extend([(14, 18), (38, 18), (38, 78), (-22, 78)])
    pen.poly(dip_pts, closed=True, fill=pen.body_fill)
    pen.circle(-14, 26, 2.2, w=0, fill=pen.stroke)
    pen.line(-32, 32, -22, 32)
    pen.line(-32, 64, -22, 64)
    pen.line(38, 32, 48, 32)
    pen.line(38, 64, 48, 64)
    ic_txt = (comp.part_number or comp.value or comp.model or "IC").strip()
    if ic_txt:
        icx, icy = pen.p(8, 50)
        canvas.add_text(ic_txt, icx, icy, theme["refdes"], 12.5, min_px=10, max_width_world=54.0)


def _draw_port_source_or_misc_symbol(pen: _ComponentPen) -> None:
    comp, canvas, theme = pen.comp, pen.canvas, pen.theme
    ct = comp.type
    if ct == "antenna":
        pen.poly([(-18, 6), (18, 6), (0, 30)], closed=True, fill=pen.body_fill)
        pen.line(0, 64, 0, 6)
    elif ct == "ext_port":
        wx, wy = pen.p(0, 0)
        canvas.circle(wx, wy, 7.0, theme["ext_port"], 2.3, fill_rgb=theme["ext_port_fill"], min_r_px=5)
    elif ct in ("voltage", "current"):
        cy_v = 56.0 if ct == "voltage" else 40.0
        p_top = 16.0 if ct == "voltage" else 0.0
        p_bot = 96.0 if ct == "voltage" else 80.0
        pen.circle(0, cy_v, 23, w=2.0, fill=pen.body_fill)
        pen.line(0, p_top, 0, cy_v - 23)
        pen.line(0, cy_v + 23, 0, p_bot)
        if ct == "voltage":
            pen.line(-5, cy_v - 11, 5, cy_v - 11, 1.7)
            pen.line(0, cy_v - 16, 0, cy_v - 6, 1.7)
            pen.line(-5, cy_v + 11, 5, cy_v + 11, 1.7)
        else:
            pen.line(0, cy_v - 13, 0, cy_v + 13, 1.7)
            pen.poly([(0, cy_v + 14), (-5, cy_v + 5), (5, cy_v + 5)], closed=True, fill=pen.stroke)
    else:
        bx0, by0, bx1, by1 = _get_comp_world_bbox_safe(comp)
        canvas.polyline([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], pen.stroke, 2.0, closed=True, fill_rgb=pen.body_fill)
        canvas.add_text(ct.upper(), 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), pen.stroke, 11.0, min_px=10)


def _draw_component_pin_markers(
    canvas: _VectorCanvas,
    comp: ComponentModel,
    connected_pins: Set[Tuple[int, int]],
    *,
    has_custom_ic: bool,
    has_custom_opamp: bool,
) -> None:
    theme = canvas.theme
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


def _draw_component_external_labels(canvas: _VectorCanvas, comp: ComponentModel) -> None:
    theme = canvas.theme
    ct = comp.type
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
    if part_num:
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
    n = len(label_lines)
    if is_horiz:
        for idx, (txt, col, sz) in enumerate(label_lines):
            ly = by0 - 11.0 - (n - 1 - idx) * line_step
            canvas.add_text(txt, cx, ly, col, sz, align="center", valign="middle", min_px=11, halo=True)
    else:
        start_y = cy - ((n - 1) * line_step) / 2.0
        for idx, (txt, col, sz) in enumerate(label_lines):
            canvas.add_text(txt, bx1 + 10.0, start_y + idx * line_step, col, sz, align="left", valign="middle", min_px=11, halo=True)


def _draw_component_on_canvas(
    canvas: _VectorCanvas,
    comp: ComponentModel,
    connected_pins: Set[Tuple[int, int]],
) -> None:
    pen = _ComponentPen(canvas, comp)
    ct = comp.type
    has_custom_pins = bool(comp.custom_pins)
    is_tri_ic = ct == "ic" and str((comp.annotations or {}).get("ic_shape") or "").lower() == "triangle"
    has_custom_opamp = (ct in ("opamp", "opamp2") or is_tri_ic) and has_custom_pins
    has_custom_ic = ct == "ic" and (not is_tri_ic) and has_custom_pins
    rendered_centered_ic_label = False

    if has_custom_opamp:
        rendered_centered_ic_label = _draw_custom_opamp(pen)
    elif has_custom_ic:
        rendered_centered_ic_label = _draw_custom_ic(pen)
    elif ct in ("res", "varres", "cap", "polcap", "varcap"):
        _draw_passive_symbol(pen)
    elif ct in ("ind", "ind_tapped", "transformer"):
        _draw_inductor_or_transformer_symbol(pen)
    elif ct == "crystal":
        _draw_crystal_component(canvas, comp, pen.p, pen.stroke, pen.body_fill)
    elif ct in ("diode", "zener"):
        _draw_diode_symbol(pen)
    elif ct in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
        _draw_transistor_symbol(pen)
    elif ct in ("opamp", "opamp2"):
        _draw_standard_opamp_symbol(pen)
    elif ct == "ic":
        _draw_standard_or_dynamic_ic_symbol(pen)
    else:
        _draw_port_source_or_misc_symbol(pen)

    _draw_component_pin_markers(
        canvas,
        comp,
        connected_pins,
        has_custom_ic=has_custom_ic,
        has_custom_opamp=has_custom_opamp,
    )
    if not rendered_centered_ic_label:
        _draw_component_external_labels(canvas, comp)


# ---------------------------------------------------------------------------
# Net Labels & Magnetic Cores
# ---------------------------------------------------------------------------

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


def _group_magnetic_winding_columns(
    members: Sequence[ComponentModel],
    axis: str,
) -> List[Dict[str, float]]:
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
    return columns


def _draw_magnetic_core_between_columns(
    canvas: _VectorCanvas,
    col_a: Dict[str, float],
    col_b: Dict[str, float],
    core_type: str,
    axis: str,
    stroke: Tuple[int, int, int],
) -> None:
    ov0 = max(col_a["ax0"], col_b["ax0"])
    ov1 = min(col_a["ax1"], col_b["ax1"])
    if ov1 - ov0 < 8.0:
        return
    gap_w = col_b["perp0"] - col_a["perp1"]
    mid_p = 0.5 * (col_a["perp1"] + col_b["perp0"])
    sep = min(6.0, max(3.0, abs(gap_w) * 0.35))

    def _draw_axial(perp_pos: float, *, dashed: bool) -> None:
        x1, y1, x2, y2 = (perp_pos, ov0, perp_pos, ov1) if axis == "V" else (ov0, perp_pos, ov1, perp_pos)
        if dashed:
            canvas.dashed_line(x1, y1, x2, y2, stroke, 2.0, dash_world=6.0, gap_world=4.0)
        else:
            canvas.line(x1, y1, x2, y2, stroke, 2.0)

    if core_type == "iron":
        _draw_axial(mid_p - 0.5 * sep, dashed=False)
        _draw_axial(mid_p + 0.5 * sep, dashed=False)
        return

    if core_type in ("ferrite", "tuning_slug"):
        if abs(gap_w) >= 12.0:
            _draw_axial(mid_p - 0.5 * sep, dashed=True)
            _draw_axial(mid_p + 0.5 * sep, dashed=True)
        else:
            _draw_axial(mid_p, dashed=True)
        if core_type == "tuning_slug":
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

        columns = _group_magnetic_winding_columns(members, axis)
        for idx in range(len(columns) - 1):
            _draw_magnetic_core_between_columns(canvas, columns[idx], columns[idx + 1], core_type, axis, stroke)


# ---------------------------------------------------------------------------
# Public Rendering API
# ---------------------------------------------------------------------------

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

    wire_col = palette["wire"]
    for w in sch.wires:
        canvas.line(float(w.x1), float(w.y1), float(w.x2), float(w.y2), wire_col, 2.2, min_px=2)

    seen_juncs: Set[Tuple[int, int]] = set()
    junc_col = palette["junction"]
    for j in sch.junctions:
        key = (int(j.x), int(j.y))
        if key in seen_juncs:
            continue
        seen_juncs.add(key)
        canvas.circle(float(j.x), float(j.y), 4.4, junc_col, 0.0, fill_rgb=junc_col, min_r_px=4)

    connected_pins = _build_connected_pin_set(sch)
    for comp in sch.components:
        _draw_component_on_canvas(canvas, comp, connected_pins)

    _draw_magnetic_cores_on_canvas(canvas, sch)

    bot_ic_pins = _collect_bottom_ic_pin_points(sch)
    for lbl in sch.labels:
        near_bot_pin = any(abs(int(lbl.x) - px) <= 24 and abs(int(lbl.y) - py) <= 24 for px, py in bot_ic_pins)
        _draw_net_label_on_canvas(canvas, lbl.name, float(lbl.x), float(lbl.y), place_below=near_bot_pin)

    return canvas.finalize_rgb()


def _compute_comparison_panel_dims(orig_w: int, orig_h: int, panel_max_dim: int) -> Tuple[int, int]:
    scale_panel = min(2.0, float(panel_max_dim) / float(max(1, max(orig_w, orig_h))))
    panel_w = max(560, int(round(orig_w * scale_panel)))
    panel_h = max(440, int(round(orig_h * scale_panel)))
    if orig_w > 0 and orig_h > 0:
        if panel_w / panel_h > orig_w / orig_h:
            panel_w = max(480, int(round(panel_h * (orig_w / orig_h))))
        else:
            panel_h = max(380, int(round(panel_w * (orig_h / orig_w))))
    return panel_w, panel_h


def _build_generated_panel_subtitle(sch: SchematicModel) -> str:
    topo = extract_topology(sch)
    n_ic = sum(1 for c in sch.components if c.type in ("ic", "opamp", "opamp2"))
    n_xtal = sum(1 for c in sch.components if c.type == "crystal")
    n_ext = sum(1 for c in sch.components if c.type == "ext_port")
    right_bits = [f"{len(sch.components)} comps"]
    if n_ic:
        right_bits.append(f"{n_ic} IC/opamp")
    if n_xtal:
        right_bits.append(f"{n_xtal} crystal")
    if n_ext:
        right_bits.append(f"{n_ext} ext_port")
    right_bits.append(f"{len(sch.wires)} wires")
    right_bits.append(f"{len(sch.junctions)} juncs")
    right_bits.append(f"{len(topo.unconnected_pins)} uncon")
    return " | ".join(right_bits)


def _compose_comparison_sheet(
    panels: Sequence[Tuple[str, str, Image.Image]],
    panel_w: int,
    panel_h: int,
    palette: Dict[str, Tuple[int, int, int]],
) -> Image.Image:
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
        draw.rectangle([x_off, 0, x_off + panel_w, banner_h], fill=palette["banner_bg"])
        draw.text((x_off + 14, 11), title, fill=palette["banner_fg"], font=title_font)
        t_bb = draw.textbbox((0, 0), title, font=title_font)
        sub_x = x_off + 26 + (t_bb[2] - t_bb[0])
        if sub_x < x_off + panel_w - 80:
            draw.text((sub_x, 14), subtitle, fill=palette["banner_sub"], font=sub_font)
        out_im.paste(p_img, (x_off, banner_h))
        if idx + 1 < n_panels:
            draw.rectangle(
                [x_off + panel_w, 0, x_off + panel_w + div_w, banner_h + panel_h],
                fill=palette["divider"],
            )

    draw.rectangle([0, banner_h + panel_h, total_w, total_h], fill=palette["footer_bg"])
    legend_text = (
        "LEGEND:  Symbols=Navy | Wires & Junction Dots=Green | IC Pin Numbers & Polcap (+)=Orange | "
        "Unconnected Pin=Red Square | External Port=Amber Hollow Circle | GND=Emerald 3-Bar | Net Label=Blue Pill"
    )
    draw.text((14, banner_h + panel_h + 9), legend_text, fill=palette["footer_fg"], font=footer_font)
    return out_im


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

    panel_w, panel_h = _compute_comparison_panel_dims(ow, oh, panel_max_dim)
    interp = cv2.INTER_AREA if panel_w < ow else cv2.INTER_CUBIC
    orig_resized_bgr = cv2.resize(orig_bgr, (panel_w, panel_h), interpolation=interp)
    orig_pil = Image.fromarray(cv2.cvtColor(orig_resized_bgr, cv2.COLOR_BGR2RGB))

    world_bounds = _compute_aligned_world_bounds(sch, ow, oh)
    gen_pil = render_schematic_panel(sch, panel_w, panel_h, world_bounds, theme=theme)

    left_sub = f"{tile_id}  ({ow}x{oh})" if tile_id else f"{ow}x{oh}px"
    panels: List[Tuple[str, str, Image.Image]] = [
        ("ORIGINAL SCAN", left_sub, orig_pil),
        ("GENERATED LAYOUT", _build_generated_panel_subtitle(sch), gen_pil),
    ]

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

    out_im = _compose_comparison_sheet(panels, panel_w, panel_h, palette)
    bio = io.BytesIO()
    out_im.save(bio, format="PNG", compress_level=3)
    png_bytes = bio.getvalue()

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(png_bytes)

    return png_bytes
