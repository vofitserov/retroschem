"""Pure OpenCV overlay drawing primitives shared by diagnostic and full-resolution previews.

Stage: Stage 8 (Reporting/Previews — Pure Drawing Primitives).
Contains ONLY pure drawing constants, palettes, geometry extractors, and OpenCV
rendering primitives. Zero algorithm logic, zero `backend.*` imports, and zero
deferred in-function imports so both `backend/recognition/report/previews.py` and
(lazily) `backend/fullres_previews.py` stay visually consistent and strictly isolated.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

Color = Tuple[int, int, int]

# ---------------------------------------------------------------------------
# Shared Color Constants (BGR for OpenCV canvases) & Indexed RGB Palettes
# ---------------------------------------------------------------------------

TEXT_CATEGORY_COLORS: Dict[str, Color] = {
    "refdes": (235, 130, 30),                # Blue
    "nominal_value": (40, 185, 95),          # Green
    "transistor_code": (190, 60, 235),       # Magenta
    "ic_code": (220, 90, 170),               # Purple
    "part_number": (180, 75, 235),           # Violet
    "voltage_point": (30, 150, 245),         # Orange
    "external_connection": (30, 200, 235),   # Yellow-gold
    "net_label": (210, 180, 40),             # Cyan
    "label": (140, 140, 150),                # Gray
}

NET_LINE_PALETTE: Tuple[Color, ...] = (
    (80, 220, 255), (110, 240, 140), (255, 190, 90), (235, 130, 245),
    (120, 200, 255), (180, 250, 120), (250, 150, 150),
)

COMPONENT_LAYER_COLORS: Dict[str, Color] = {
    "varres": (55, 205, 195), "varcap": (180, 225, 55), "polcap": (35, 165, 245),
    "ic": (225, 95, 180), "opamp": (225, 95, 180), "opamp2": (225, 95, 180),
    "ind": (200, 75, 230), "transformer": (200, 75, 230),
    "diode": (40, 175, 240), "zener": (40, 175, 240),
    "antenna": (40, 200, 235), "gnd": (90, 195, 90),
}
COMPONENT_LAYER_DEFAULT_COLOR: Color = (235, 130, 30)

DETECTION_COMPONENT_COLORS: Dict[str, Color] = {
    "transformer": (210, 80, 235), "antenna": (40, 200, 235), "ic": (240, 120, 175),
    "varres": (55, 205, 195), "varcap": (180, 225, 55), "crystal": (120, 225, 85),
    "polcap": (35, 165, 245),
}

PREPROCESSED_BGR_BG: Color = (20, 26, 33)
PREPROCESSED_BGR_INK: Color = (145, 240, 200)
PREPROCESSED_BGR_BLOCK: Color = (75, 85, 110)

BACKGROUND_BGR_BG: Color = (20, 24, 30)
BACKGROUND_BGR_INK: Color = (175, 235, 210)
BACKGROUND_BGR_OUTLINE: Color = (45, 145, 255)

WIRES_BGR_BG: Color = (18, 22, 28)
WIRES_BGR_INK: Color = (70, 82, 95)
WIRES_BGR_INK_SHEET: Color = (62, 74, 86)
WIRES_BGR_WIRE: Color = (80, 220, 255)
WIRES_BGR_JUNC: Color = (80, 255, 130)
WIRES_BGR_CROSS: Color = (70, 70, 255)

LINES_BGR_BG: Color = (18, 22, 28)
LINES_BGR_INK: Color = (55, 65, 78)
LINES_BGR_OUTLINE: Color = (28, 52, 82)

TEXT_MASK_TINT_BGR: Color = (210, 60, 225)
TEXT_REMOVED_FILL_BGR: Color = (248, 248, 248)
TEXT_REMOVED_SHEET_FILL_BGR: Color = (250, 250, 250)

PIN_VISION_BGR: Color = (0, 215, 255)
PIN_VECTOR_BGR: Color = (255, 200, 40)
PIN_BORDER_BGR: Color = (20, 20, 20)
JUNC_DOT_BGR: Color = (40, 220, 80)
JUNC_DET_BGR: Color = (30, 200, 90)
JUNC_LINE_BGR: Color = (70, 255, 120)
JUNC_TEE_BGR: Color = (235, 210, 40)
CROSSING_COMP_BGR: Color = (45, 45, 240)
CROSSING_DET_BGR: Color = (40, 40, 235)
CROSSING_LINE_BGR: Color = (70, 70, 255)
EXT_PORT_LINE_SQUARE_BGR: Color = (240, 95, 245)
DET_WIRE_BGR: Color = (210, 140, 30)

# Indexed PNG RGB palettes (matching BGR layer conventions above)
PALETTE_PREPROCESSED: Tuple[Color, ...] = ((33, 26, 20), (200, 240, 145), (110, 85, 75))
PALETTE_BACKGROUND: Tuple[Color, ...] = (
    (30, 24, 20), (210, 235, 175), (255, 145, 45), (130, 82, 92), (245, 105, 85),
)
PALETTE_VECTORS: Tuple[Color, ...] = (
    (13, 19, 26), (56, 189, 248), (251, 191, 36), (34, 197, 94),
    (244, 114, 182), (52, 211, 153), (163, 230, 53), (167, 139, 250),
)
PALETTE_WIRES: Tuple[Color, ...] = ((28, 22, 18), (86, 74, 62), (255, 220, 80), (130, 255, 80), (255, 70, 70))
PALETTE_LINES: Tuple[Color, ...] = (
    (28, 22, 18), (78, 65, 55), (255, 220, 80), (120, 255, 70), (255, 70, 70), (245, 95, 240),
)


# ---------------------------------------------------------------------------
# Color Lookups, Scaling & Geometry Extractors
# ---------------------------------------------------------------------------


def component_layer_color(comp_type: str) -> Color:
    """Look up the canonical BGR color for a component type on Layer 3 (`layer_components`).

    Stage: Stage 8 (Reporting/Previews — Overlay Styling).
    Inputs: `comp_type` canonical component type string.
    Outputs: BGR `(B, G, R)` integer color tuple.
    """
    return COMPONENT_LAYER_COLORS.get(comp_type, COMPONENT_LAYER_DEFAULT_COLOR)


def detection_component_color(comp_type: str, *, is_vision: bool = False, confidence: float = 0.0) -> Color:
    """Look up the canonical BGR color for a component box on the `detections` overlay.

    Stage: Stage 8 (Reporting/Previews — Overlay Styling).
    Inputs: `comp_type` string, `is_vision` provenance flag, and detection `confidence` score.
    Outputs: BGR `(B, G, R)` integer color tuple.
    """
    col = DETECTION_COMPONENT_COLORS.get(comp_type)
    if col is not None:
        return col
    if is_vision:
        return (235, 130, 30)
    return (40, 195, 110) if confidence >= 0.78 else (30, 170, 240)


def direction_badge(direction: str) -> str:
    """Map an OCR token direction code to a compact overlay badge string.

    Stage: Stage 8 (Reporting/Previews — Overlay Styling).
    Inputs: `direction` string (`"H"`, `"V"`, or `"V_DOWN"`).
    Outputs: Compact badge string (`"H"`, `"V"`, or `"V↓"`).
    """
    return "V↓" if direction == "V_DOWN" else ("V" if direction == "V" else "H")


def compute_fullres_scale(width: int, height: int) -> float:
    """Compute resolution-adaptive stroke thickness scale relative to a 2400px reference canvas.

    Stage: Stage 8 (Reporting/Previews — Overlay Scaling).
    Inputs: Target canvas `width` and `height` in pixels.
    Outputs: Float scale factor `>= 1.0`.
    """
    return max(1.0, float(max(width, height)) / 2400.0)


def compute_coord_scale(meta: Dict[str, Any], width: int, height: int) -> Tuple[float, float]:
    """Compute `(sx, sy)` scale factors mapping working-canvas annotations onto `(width, height)`.

    Stage: Stage 8 (Reporting/Previews — Coordinate Scaling).
    Inputs: Recognition `meta` dict (`work_width`, `work_height`) and target canvas `(width, height)`.
    Outputs: `(sx, sy)` float multiplier tuple converting `work_px` coordinates to preview canvas pixels.
    """
    work_w = float(meta.get("work_width") or width)
    work_h = float(meta.get("work_height") or height)
    return (float(width) / work_w if work_w > 1.0 else 1.0, float(height) / work_h if work_h > 1.0 else 1.0)


def extract_xy(pt: Any) -> Tuple[float, float]:
    """Extract float `(x, y)` coordinates from a point object, dict, or 2-sequence.

    Stage: Stage 8 (Reporting/Previews — Geometry Adapters).
    Inputs: `pt` mapping (`x`, `y`), `(x, y, ...)` sequence, or object with `.x`/`.y`.
    Outputs: Float `(x, y)` coordinate tuple.
    """
    if isinstance(pt, dict):
        return float(pt.get("x", 0.0)), float(pt.get("y", 0.0))
    if isinstance(pt, (tuple, list)):
        return float(pt[0]), float(pt[1])
    return float(pt.x), float(pt.y)


def extract_port_geom(ep: Any) -> Tuple[float, float, float, float, float, str]:
    """Extract position, ring center, radius, and label string from an external port record.

    Stage: Stage 8 (Reporting/Previews — Geometry Adapters).
    Inputs: `ep` external-port dict or object.
    Outputs: 6-tuple `(x, y, center_x, center_y, radius, label_name)`.
    """
    if isinstance(ep, dict):
        return (
            float(ep.get("x", 0.0)), float(ep.get("y", 0.0)),
            float(ep.get("center_x", 0.0)), float(ep.get("center_y", 0.0)),
            float(ep.get("radius", 0.0)), str(ep.get("label_name") or ep.get("name") or ""),
        )
    return (
        float(ep.x), float(ep.y),
        float(getattr(ep, "center_x", 0.0)), float(getattr(ep, "center_y", 0.0)),
        float(getattr(ep, "radius", 0.0)),
        str(getattr(ep, "label_name", "") or getattr(ep, "name", "") or ""),
    )


def _extract_bbox(obj: Any) -> Optional[Tuple[float, float, float, float]]:
    """Extract a `(x, y, w, h)` float bounding box from `bbox` or `source_bbox` on a dict or object.

    Stage: Stage 8 (Reporting/Previews — Geometry Adapters).
    Inputs: `obj` dict or object carrying `bbox` or `source_bbox`.
    Outputs: 4-tuple `(x, y, w, h)` of floats, or `None` if absent/malformed.
    """
    bb = obj.get("bbox") if isinstance(obj, dict) else getattr(obj, "bbox", None)
    if bb is None:
        bb = obj.get("source_bbox") if isinstance(obj, dict) else getattr(obj, "source_bbox", None)
    if isinstance(bb, (list, tuple)) and len(bb) == 4:
        return float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
    return None


_extract_xy = extract_xy
_extract_port_geom = extract_port_geom


# ---------------------------------------------------------------------------
# Text, Halo, Label Pill & Polarity (+) Badge Primitives
# ---------------------------------------------------------------------------


def draw_halo_text(
    canvas: np.ndarray, text: str, org: Tuple[int, int], *, color: Color,
    font_scale: float = 0.40, thickness: int = 1, halo: bool = True,
    halo_color: Color = (255, 255, 255), halo_pad: int = 2,
) -> None:
    """Draw anti-aliased OpenCV text with an optional contrasting outline halo.

    Stage: Stage 8 (Reporting/Previews — Text Drawing).
    Inputs: Target BGR `canvas`, `text`, baseline `org` `(x, y)`, `color`, font/thickness, and halo styling.
    Outputs: None; draws directly onto `canvas` in place.
    """
    if not text:
        return
    if halo:
        cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, halo_color, thickness + halo_pad, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def draw_label_pill(
    canvas: np.ndarray, text: str, org: Tuple[int, int], *, bg_color: Color,
    text_color: Color = (255, 255, 255), font_scale: float = 0.40, thickness: int = 1,
    pad_x: int = 4, pad_y: int = 3,
) -> Tuple[int, int, int, int]:
    """Draw a filled rectangular label pill anchored at baseline `org` and return its clamped bounds.

    Stage: Stage 8 (Reporting/Previews — Text Drawing).
    Inputs: Target BGR `canvas`, `text`, baseline `org`, `bg_color`, `text_color`, font params, and padding.
    Outputs: Clamped pill bounds `(x0, y0, x1, y1)`; draws onto `canvas` in place.
    """
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x0, y0 = max(0, org[0] - pad_x), max(0, org[1] - th - pad_y)
    x1, y1 = min(w - 1, org[0] + tw + pad_x), min(h - 1, org[1] + baseline + pad_y)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), bg_color, -1)
    cv2.putText(canvas, text, (max(0, org[0]), max(th, org[1])), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)
    return x0, y0, x1, y1


def draw_plus_badge(
    canvas: np.ndarray, drawn_plus: Optional[List[Tuple[int, int]]], pm_x: float, pm_y: float, side: str = "", *,
    radius: int = 7, border_thickness: int = 1, cross_thickness: int = 2,
    font_scale: float = 0.36, label_thickness: int = 1, show_label: bool = True, dedup_radius_px: int = 8,
) -> bool:
    """Draw a high-contrast electrolytic `+` polarity badge onto `canvas` with spatial deduplication.

    Stage: Stage 8 (Reporting/Previews — Polarity Overlay).
    Inputs: BGR `canvas`, optional mutable `drawn_plus` history list, `(pm_x, pm_y)` in canvas px, `side` tag, and badge styling.
    Outputs: `True` if drawn (or `False` if suppressed as duplicate); mutates `canvas` and `drawn_plus` in place.
    """
    px_i, py_i = int(round(pm_x)), int(round(pm_y))
    if drawn_plus is not None:
        r2 = dedup_radius_px * dedup_radius_px
        if any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= r2 for ox, oy in drawn_plus):
            return False
        drawn_plus.append((px_i, py_i))
    cv2.circle(canvas, (px_i, py_i), radius, (25, 195, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_i, py_i), radius + 1, PIN_BORDER_BGR, border_thickness, cv2.LINE_AA)
    arm = max(3, radius - 3) if radius >= 7 else max(3, radius - 2)
    cv2.line(canvas, (px_i - arm, py_i), (px_i + arm, py_i), (15, 15, 15), cross_thickness, cv2.LINE_AA)
    cv2.line(canvas, (px_i, py_i - arm), (px_i, py_i + arm), (15, 15, 15), cross_thickness, cv2.LINE_AA)
    if show_label:
        plbl = f"+{side}" if side else "+"
        draw_halo_text(canvas, plbl, (px_i + radius + 3, py_i + 4), color=(10, 125, 220), font_scale=font_scale, thickness=label_thickness, halo=True)
    return True


_draw_plus_badge = draw_plus_badge


def draw_plus_marks(
    canvas: np.ndarray, plus_marks: Sequence[Any], *,
    drawn_plus: Optional[List[Tuple[int, int]]] = None, sx: float = 1.0, sy: float = 1.0, **badge_kwargs: Any,
) -> None:
    """Draw a sequence of polarity `plus_marks` dicts scaled by `(sx, sy)` onto `canvas`.

    Stage: Stage 8 (Reporting/Previews — Polarity Overlay).
    Inputs: BGR `canvas`, `plus_marks` dicts (`x`, `y`, optional `side`), optional `drawn_plus` dedup list, scale `(sx, sy)`, and `badge_kwargs`.
    Outputs: None; draws badges onto `canvas` and appends drawn coords to `drawn_plus` in place.
    """
    for pm in plus_marks:
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            draw_plus_badge(canvas, drawn_plus, float(pm["x"]) * sx, float(pm["y"]) * sy, str(pm.get("side") or ""), **badge_kwargs)


# ---------------------------------------------------------------------------
# Blueprint Canvases, Dashed/Outline Tracks & Excluded Non-Circuit Blocks
# ---------------------------------------------------------------------------


def binarize_to_index(gray: np.ndarray, *, threshold: int = 215) -> np.ndarray:
    """Binarize a grayscale scan into a uint8 palette-index canvas (`0` paper, `1` ink).

    Stage: Stage 8 (Reporting/Previews — Indexed Canvas Rendering).
    Inputs: `gray` `(H, W)` uint8 array and inverse `threshold` (default `215`).
    Outputs: `(H, W)` uint8 index array with values in `{0, 1}`.
    """
    _, bin_full = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    return (bin_full > 0).astype(np.uint8)


def draw_blueprint_canvas(
    binary: np.ndarray, *, bg_bgr: Color = PREPROCESSED_BGR_BG, ink_bgr: Color = PREPROCESSED_BGR_INK,
) -> np.ndarray:
    """Create a 3-channel BGR blueprint canvas coloring `binary > 0` foreground pixels as `ink_bgr`.

    Stage: Stage 8 (Reporting/Previews — Blueprint Canvas).
    Inputs: Binary `(H, W)` ink mask and `(bg_bgr, ink_bgr)` colors.
    Outputs: New `(H, W, 3)` uint8 BGR image.
    """
    h, w = binary.shape[:2]
    vis = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
    vis[binary > 0] = ink_bgr
    return vis


def draw_outline_mask_overlay(
    canvas: np.ndarray, outline_mask: Optional[np.ndarray], *,
    color_bgr: Color = BACKGROUND_BGR_OUTLINE, copy_on_draw: bool = False,
) -> np.ndarray:
    """Paint a binary non-wire outline mask onto `canvas` in `color_bgr`, resizing if shapes differ.

    Stage: Stage 8 (Reporting/Previews — Outline Overlay).
    Inputs: BGR `canvas`, optional 2D `outline_mask`, `color_bgr`, and `copy_on_draw` flag.
    Outputs: Canvas array with outline pixels painted (mutated in place unless `copy_on_draw=True`).
    """
    if outline_mask is None or outline_mask.size == 0 or not np.any(outline_mask > 0):
        return canvas
    h, w = canvas.shape[:2]
    mask = outline_mask if outline_mask.shape[:2] == (h, w) else cv2.resize(outline_mask, (w, h), interpolation=cv2.INTER_NEAREST)
    out = canvas.copy() if copy_on_draw else canvas
    out[mask > 0] = color_bgr
    return out


def draw_dashed_track_bgr(
    canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int, *,
    color_bgr: Color = BACKGROUND_BGR_OUTLINE, thickness: int = 2, dash_len: int = 10, gap_len: int = 6,
) -> None:
    """Draw a dashed line segment on a BGR canvas for a non-wire outline track.

    Stage: Stage 8 (Reporting/Previews — Outline Overlay).
    Inputs: BGR `canvas`, segment endpoints `(x0, y0, x1, y1)`, `color_bgr`, `thickness`, `dash_len`, and `gap_len`.
    Outputs: None; draws dashes onto `canvas` in place.
    """
    dx, dy = float(x1 - x0), float(y1 - y0)
    dist = float(np.hypot(dx, dy))
    if dist < 1.0:
        return
    step, ux, uy = max(2.0, float(dash_len + gap_len)), dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + float(dash_len))
        p0 = (int(round(x0 + ux * pos)), int(round(y0 + uy * pos)))
        p1 = (int(round(x0 + ux * end)), int(round(y0 + uy * end)))
        cv2.line(canvas, p0, p1, color_bgr, thickness, cv2.LINE_AA)
        pos += step


def draw_dashed_outline_tracks_index(
    idx: np.ndarray, items: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0,
    track_index: int = 2, thickness: int = 2,
) -> List[Tuple[int, int, int, int]]:
    """Draw catalog background outline tracks onto a uint8 index canvas and collect excluded block rects.

    Stage: Stage 8 (Reporting/Previews — Indexed Background Overlay).
    Inputs: `(H, W)` uint8 index canvas `idx`, catalog `items` dicts, scale `(sx, sy)`, `track_index`, and `thickness`.
    Outputs: List of scaled `(x0, y0, x1, y1)` `excluded_block` rectangles; draws outline tracks into `idx` in place.
    """
    h, w = idx.shape[:2]
    excluded_blocks: List[Tuple[int, int, int, int]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        bb = _extract_bbox(item)
        if bb is None:
            continue
        ix, iy, iw_i, ih_i = bb
        x0, y0 = max(0, min(w - 1, int(round(ix * sx)))), max(0, min(h - 1, int(round(iy * sy))))
        x1, y1 = max(x0 + 1, min(w, int(round((ix + iw_i) * sx)))), max(y0 + 1, min(h, int(round((iy + ih_i) * sy))))
        if item.get("kind") == "excluded_block":
            excluded_blocks.append((x0, y0, x1, y1))
        elif (x1 - x0) >= (y1 - y0):
            cv2.line(idx, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), track_index, thickness, cv2.LINE_8)
        else:
            cv2.line(idx, ((x0 + x1) // 2, y0), ((x0 + x1) // 2, y1), track_index, thickness, cv2.LINE_8)
    return excluded_blocks


def draw_excluded_blocks_index(
    idx: np.ndarray, blocks: Sequence[Tuple[int, int, int, int]], *,
    ink_index: int = 1, muted_index: int = 3, border_index: int = 4, thickness: int = 2, hatch_step: int = 48,
) -> None:
    """Mute interior ink, draw borders, and hatch excluded non-circuit blocks on an index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Background Overlay).
    Inputs: `(H, W)` uint8 `idx`, `blocks` `(x0, y0, x1, y1)` rects, palette indices, `thickness`, and `hatch_step`.
    Outputs: None; mutates `idx` in place.
    """
    h, w = idx.shape[:2]
    hatch_t, step = max(1, thickness // 2), max(8, int(hatch_step))
    for bx0, by0, bx1, by1 in blocks:
        x0, y0 = max(0, min(w - 1, int(bx0))), max(0, min(h - 1, int(by0)))
        x1, y1 = max(x0 + 1, min(w - 1, int(bx1))), max(y0 + 1, min(h - 1, int(by1)))
        sub = idx[y0:y1, x0:x1]
        sub[sub == ink_index] = muted_index
        cv2.rectangle(idx, (x0, y0), (x1, y1), border_index, thickness, cv2.LINE_8)
        bw_b, bh_b = x1 - x0, y1 - y0
        for d in range(-bh_b, bw_b, step):
            px0, py0 = x0 + max(0, d), y0 + max(0, -d)
            px1, py1 = x0 + min(bw_b, d + bh_b), y0 + min(bh_b, bw_b - d)
            if px1 > px0 and py1 > py0:
                cv2.line(idx, (px0, py0), (px1, py1), muted_index, hatch_t, cv2.LINE_8)


def draw_excluded_blocks_bgr(
    canvas: np.ndarray, blocks: Sequence[Sequence[float]], *,
    color_bgr: Color = PREPROCESSED_BGR_BLOCK, scale: float = 1.0, thickness: int = 1,
) -> None:
    """Draw non-circuit excluded block outlines scaled by `scale` onto a BGR canvas.

    Stage: Stage 8 (Reporting/Previews — Preprocessed Overlay).
    Inputs: BGR `canvas`, `blocks` `(x0, y0, x1, y1)` rects, `color_bgr`, `scale`, and `thickness`.
    Outputs: None; draws rectangles onto `canvas` in place.
    """
    for blk in blocks:
        if len(blk) == 4:
            bx0, by0, bx1, by1 = blk
            cv2.rectangle(canvas, (int(bx0 * scale), int(by0 * scale)), (int(bx1 * scale), int(by1 * scale)), color_bgr, thickness)


# ---------------------------------------------------------------------------
# OCR Token & Text-Mask Overlays
# ---------------------------------------------------------------------------


def apply_text_mask_tint(
    canvas: np.ndarray, text_mask: Optional[np.ndarray], *, tint_bgr: Color = TEXT_MASK_TINT_BGR, alpha: float = 0.65,
) -> None:
    """Alpha-blend a translucent tint over `text_mask > 0` pixels on a BGR canvas.

    Stage: Stage 8 (Reporting/Previews — OCR Text Overlay).
    Inputs: BGR `canvas`, optional 2D `text_mask`, `tint_bgr`, and blend `alpha`.
    Outputs: None; blends tinted pixels onto `canvas` in place.
    """
    if text_mask is None or text_mask.size == 0:
        return
    tmask = text_mask > 0
    if np.any(tmask):
        tint = np.array(tint_bgr, dtype=np.float32)
        canvas[tmask] = (canvas[tmask].astype(np.float32) * (1.0 - alpha) + tint * alpha).astype(np.uint8)


def mask_text_boxes(
    canvas: np.ndarray, tokens: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0, fill_bgr: Color = TEXT_REMOVED_FILL_BGR,
) -> None:
    """Fill OCR token bounding boxes with `fill_bgr` to synthesize a text-removed preview.

    Stage: Stage 8 (Reporting/Previews — OCR Text Overlay).
    Inputs: BGR `canvas`, `tokens` dicts/objects, coordinate scales `(sx, sy)`, and `fill_bgr`.
    Outputs: None; fills clamped token rectangles in `canvas` in place.
    """
    h, w = canvas.shape[:2]
    for tok in tokens:
        bb = _extract_bbox(tok)
        if bb is None:
            continue
        bx, by, bw, bh = bb
        x0, y0 = max(0, min(w - 1, int(round(bx * sx)))), max(0, min(h - 1, int(round(by * sy))))
        x1, y1 = max(x0 + 1, min(w, int(round((bx + bw) * sx)))), max(y0 + 1, min(h, int(round((by + bh) * sy))))
        canvas[y0:y1, x0:x1] = fill_bgr


def draw_ocr_token_overlay(
    canvas: np.ndarray, tokens: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0,
    box_thickness: int = 2, draw_labels: bool = True, font_scale: float = 0.38, label_thickness: int = 1,
    halo: bool = False, category_colors: Optional[Dict[str, Color]] = None,
    default_color: Color = (140, 140, 150), fixed_color: Optional[Color] = None,
    label_pad_y: int = 3, min_box_px: int = 0,
) -> None:
    """Draw category-colored OCR token bounding boxes and optional `[H]/[V]/[V↓] text` tags.

    Stage: Stage 8 (Reporting/Previews — OCR Text Overlay).
    Inputs: BGR `canvas`, `tokens` dicts/objects, scales `(sx, sy)`, box/label styling, and optional `category_colors`/`fixed_color`.
    Outputs: None; renders boxes and optional labels onto `canvas` in place.
    """
    cmap = TEXT_CATEGORY_COLORS if category_colors is None else category_colors
    min_lbl_y = max(13, int(round(16 * font_scale)) + 3) if halo else 13
    for tok in tokens:
        bb = _extract_bbox(tok)
        if bb is None:
            continue
        bx, by, bw, bh = bb
        tx, ty = int(round(bx * sx)), int(round(by * sy))
        tw_b, th_b = max(min_box_px, int(round(bw * sx))), max(min_box_px, int(round(bh * sy)))
        if fixed_color is not None:
            col = fixed_color
        elif isinstance(tok, dict):
            col = cmap.get(str(tok.get("category") or tok.get("role") or tok.get("kind") or "label"), default_color)
        else:
            col = cmap.get(str(getattr(tok, "category", "") or "label"), default_color)
        cv2.rectangle(canvas, (tx, ty), (tx + tw_b, ty + th_b), col, box_thickness)
        if not draw_labels:
            continue
        tdir = str(tok.get("direction") or "H") if isinstance(tok, dict) else str(getattr(tok, "direction", "H") or "H")
        txt_s = str(tok.get("text") or "") if isinstance(tok, dict) else str(getattr(tok, "text", "") or "")
        if txt_s:
            tag = f"[{direction_badge(tdir)}] {txt_s}"
            draw_halo_text(canvas, tag, (tx, max(min_lbl_y, ty - label_pad_y)), color=col, font_scale=font_scale, thickness=label_thickness, halo=halo)


# ---------------------------------------------------------------------------
# Component, Pin, Port, Junction, Crossing & Module Overlays
# ---------------------------------------------------------------------------


def draw_pin_dot(
    canvas: np.ndarray, x: int, y: int, *, radius: int = 3, fill_bgr: Color = PIN_VISION_BGR,
    border_bgr: Color = PIN_BORDER_BGR, border_thickness: int = 1,
) -> None:
    """Draw a filled component pin dot with a contrasting circular border.

    Stage: Stage 8 (Reporting/Previews — Component Overlay).
    Inputs: BGR `canvas`, pixel center `(x, y)`, `radius`, `fill_bgr`, `border_bgr`, and `border_thickness`.
    Outputs: None; draws directly onto `canvas` in place.
    """
    cv2.circle(canvas, (x, y), radius, fill_bgr, -1)
    cv2.circle(canvas, (x, y), radius + 1, border_bgr, border_thickness)


def draw_component_pins(
    canvas: np.ndarray, pins: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0, radius: int = 3,
    vision_bgr: Color = PIN_VISION_BGR, default_bgr: Color = PIN_VECTOR_BGR, uniform_bgr: Optional[Color] = None,
) -> None:
    """Draw component pin keypoints colored by source (`vision` vs vector) or `uniform_bgr`.

    Stage: Stage 8 (Reporting/Previews — Component Overlay).
    Inputs: BGR `canvas`, `pins` (`Pin` objects or port dicts), scale `(sx, sy)`, `radius`, and color choices.
    Outputs: None; draws pin dots onto `canvas` in place.
    """
    for p in pins:
        px_val = p.get("x") if isinstance(p, dict) else getattr(p, "x", None)
        py_val = p.get("y") if isinstance(p, dict) else getattr(p, "y", None)
        if px_val is None or py_val is None:
            continue
        src = p.get("source") if isinstance(p, dict) else getattr(p, "source", None)
        col = uniform_bgr if uniform_bgr is not None else (vision_bgr if src == "vision" else default_bgr)
        draw_pin_dot(canvas, int(round(float(px_val) * sx)), int(round(float(py_val) * sy)), radius=radius, fill_bgr=col)


def draw_ic_pins(
    canvas: np.ndarray, ic_pins: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0, radius: int = 4,
    font_scale: float = 0.42, label_thickness: int = 1, label_bgr: Color = (200, 30, 180),
    offset_scale: Optional[float] = None,
) -> None:
    """Draw numbered IC perimeter pins with connectivity color and side-aware pin number labels.

    Stage: Stage 8 (Reporting/Previews — Component Overlay).
    Inputs: BGR `canvas`, `ic_pins` sequence (`Pin` or dict), scales `(sx, sy)`, `radius`, font/label styling, and optional `offset_scale`.
    Outputs: None; draws pins and labels onto `canvas` in place.
    """
    off_s = max(6, int(round(4.5 * offset_scale))) if offset_scale is not None else 0
    for ip in ic_pins:
        px_val = ip.get("x") if isinstance(ip, dict) else getattr(ip, "x", None)
        py_val = ip.get("y") if isinstance(ip, dict) else getattr(ip, "y", None)
        if px_val is None or py_val is None:
            continue
        px_i, py_i = int(round(float(px_val) * sx)), int(round(float(py_val) * sy))
        connected = (ip.get("connected", True) if isinstance(ip, dict) else getattr(ip, "connected", True)) is not False
        p_raw = ip.get("pin") if isinstance(ip, dict) else getattr(ip, "pin", None)
        pnum = str("" if p_raw is None else p_raw)
        sd = str((ip.get("side") if isinstance(ip, dict) else getattr(ip, "side", None)) or "T")
        draw_pin_dot(canvas, px_i, py_i, radius=radius, fill_bgr=(20, 220, 255) if connected else (150, 150, 150))
        if offset_scale is not None:
            tx = px_i - off_s if sd in ("T", "B") else (px_i - int(off_s * 2.5) if sd == "L" else px_i + off_s)
            ty = py_i + int(off_s * 1.8) if sd == "T" else (py_i - off_s if sd == "B" else py_i + int(off_s * 0.6))
        else:
            tx = px_i - 6 if sd in ("T", "B") else (px_i - 18 if sd == "L" else px_i + 7)
            ty = py_i + 15 if sd == "T" else (py_i - 7 if sd == "B" else py_i + 4)
        cv2.putText(canvas, pnum, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_bgr, label_thickness, cv2.LINE_AA)


def draw_junctions(
    canvas: np.ndarray, points: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0, kind: str = "dot",
    radius: int = 5, dot_bgr: Color = JUNC_DOT_BGR, tee_bgr: Color = JUNC_TEE_BGR,
    marker_size: int = 10, marker_thickness: int = 2, offset: float = 0.0,
) -> None:
    """Draw filled dot and/or diamond T-junction markers onto a BGR canvas.

    Stage: Stage 8 (Reporting/Previews — Topology Overlay).
    Inputs: BGR `canvas`, `points` objects/dicts/tuples, scales `(sx, sy)`, `kind` (`"dot"|"tee"|"auto"`), marker style, and `offset`.
    Outputs: None; draws markers onto `canvas` in place.
    """
    for pt in points:
        if isinstance(pt, dict) and ("x" not in pt or "y" not in pt):
            continue
        px, py = extract_xy(pt)
        ix, iy = int(round((px - offset) * sx)), int(round((py - offset) * sy))
        pt_kind = kind
        if kind == "auto":
            raw_k = pt.get("kind") if isinstance(pt, dict) else getattr(pt, "kind", None)
            pt_kind = "tee" if raw_k == "tee" else "dot"
        if pt_kind == "tee":
            cv2.drawMarker(canvas, (ix, iy), tee_bgr, cv2.MARKER_DIAMOND, marker_size, marker_thickness)
        else:
            cv2.circle(canvas, (ix, iy), radius, dot_bgr, -1)


def draw_crossings(
    canvas: np.ndarray, points: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0,
    color_bgr: Color = CROSSING_COMP_BGR, marker_size: int = 11, thickness: int = 2,
    circle_radius: int = 0, circle_thickness: int = 1,
) -> None:
    """Draw insulated wire-crossing `X` markers (with optional enclosing circle) onto `canvas`.

    Stage: Stage 8 (Reporting/Previews — Topology Overlay).
    Inputs: BGR `canvas`, crossing `points`, scales `(sx, sy)`, `color_bgr`, marker size/thickness, and optional `circle_radius`.
    Outputs: None; draws crossing markers onto `canvas` in place.
    """
    for pt in points:
        if isinstance(pt, dict) and ("x" not in pt or "y" not in pt):
            continue
        px, py = extract_xy(pt)
        ix, iy = int(round(px * sx)), int(round(py * sy))
        if circle_radius > 0:
            cv2.circle(canvas, (ix, iy), circle_radius, color_bgr, circle_thickness)
        cv2.drawMarker(canvas, (ix, iy), color_bgr, cv2.MARKER_TILTED_CROSS, marker_size, thickness)


def draw_external_ports(
    canvas: np.ndarray, ports: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0, style: str = "ring",
    ring_bgr: Color = (235, 190, 20), pin_bgr: Color = PIN_VISION_BGR, square_bgr: Color = (235, 65, 235),
    square_size: int = 11, thickness: int = 2, draw_labels: bool = True,
    label_bgr: Color = (210, 40, 210), font_scale: float = 0.40, label_thickness: int = 1, halo: bool = False,
) -> None:
    """Draw external connection port markers (`ring` with pin dot or `square`) and optional labels.

    Stage: Stage 8 (Reporting/Previews — External Port Overlay).
    Inputs: BGR `canvas`, `ports` objects/dicts, scales `(sx, sy)`, `style`, colors, sizes, and label options.
    Outputs: None; draws port markers and labels onto `canvas` in place.
    """
    for ep in ports:
        if isinstance(ep, dict) and ("x" not in ep or "y" not in ep):
            continue
        ex, ey, ep_cx, ep_cy, ep_rad, ep_lbl = extract_port_geom(ep)
        ex_i, ey_i = int(round(ex * sx)), int(round(ey * sy))
        if style == "ring":
            cx_i = int(round(ep_cx * sx)) if ep_cx > 0 else ex_i
            cy_i = int(round(ep_cy * sy)) if ep_cy > 0 else ey_i
            rad_i = max(7, int(round(ep_rad * 0.5 * (sx + sy))) if ep_rad > 0 else 10)
            cv2.circle(canvas, (cx_i, cy_i), rad_i, ring_bgr, thickness, cv2.LINE_AA)
            draw_pin_dot(canvas, ex_i, ey_i, radius=4, fill_bgr=pin_bgr)
            lbl_x, lbl_y = ex_i + 6, max(13, ey_i - 4)
        else:
            cv2.drawMarker(canvas, (ex_i, ey_i), square_bgr, cv2.MARKER_SQUARE, square_size, thickness)
            lbl_x, lbl_y = ex_i + square_size // 2 + 4, max(16, ey_i - 4)
        if draw_labels and ep_lbl:
            draw_halo_text(canvas, ep_lbl, (lbl_x, lbl_y), color=label_bgr, font_scale=font_scale, thickness=label_thickness, halo=halo)


def _iter_component_records(
    items: Sequence[Any], bbox_sx: float, bbox_sy: float,
) -> Iterator[Tuple[int, int, int, int, str, str, str, str, float, bool, Sequence[Any], Sequence[Any], Optional[Dict[str, Any]]]]:
    """Normalize `Element` objects or JSON component dicts into scaled overlay drawing tuples.

    Stage: Stage 8 (Reporting/Previews — Component Adapter).
    Inputs: `items` sequence of `Element` or JSON dict records and bbox scale factors `(bbox_sx, bbox_sy)`.
    Outputs: Iterator yielding `(bx, by, bw, bh, ctype, refdes, part_num, value, conf, is_vis, pins, ic_pins, plus_mark)`.
    """
    for item in items:
        bb = _extract_bbox(item)
        if bb is None:
            continue
        bx, by = int(round(bb[0] * bbox_sx)), int(round(bb[1] * bbox_sy))
        bw_b, bh_b = int(round(bb[2] * bbox_sx)), int(round(bb[3] * bbox_sy))
        if bw_b <= 1 or bh_b <= 1:
            continue
        if isinstance(item, dict):
            ann = item.get("annotations") or {}
            pins = ann.get("ports") or []
            vec_ev = ann.get("vector_evidence") or {}
            is_vis = vec_ev.get("source") == "vision" or any(isinstance(p, dict) and p.get("source") == "vision" for p in pins)
            pm = ann.get("plus_mark") if isinstance(ann.get("plus_mark"), dict) else None
            yield (
                bx, by, bw_b, bh_b, str(item.get("type") or item.get("comp_type") or ""),
                str(item.get("refdes") or "").strip(), str(item.get("part_number") or ""),
                str(item.get("value") or ""), float(item.get("confidence") or 0.0),
                is_vis, pins, ann.get("ic_pins") or [], pm,
            )
        else:
            pins = getattr(item, "pins", None) or ()
            ic_obj, pol_obj = getattr(item, "ic", None), getattr(item, "polarity", None)
            pm_raw = getattr(pol_obj, "plus_mark", None) if pol_obj is not None else None
            vec_ev = getattr(item, "vector_evidence", None) or {}
            is_vis = vec_ev.get("source") == "vision" or any(getattr(p, "source", None) == "vision" for p in pins)
            yield (
                bx, by, bw_b, bh_b, str(getattr(item, "comp_type", None) or getattr(item, "type", "") or ""),
                str(getattr(item, "refdes", "") or "").strip(), str(getattr(item, "part_number", "") or ""),
                str(getattr(item, "value", "") or ""), float(getattr(item, "confidence", 0.0) or 0.0),
                is_vis, pins, (getattr(ic_obj, "ic_pins", None) if ic_obj is not None else None) or (),
                pm_raw if isinstance(pm_raw, dict) else None,
            )


def draw_component_layer_elements(
    canvas: np.ndarray, items: Sequence[Any], *, bbox_sx: float = 1.0, bbox_sy: float = 1.0,
    ann_sx: float = 1.0, ann_sy: float = 1.0, box_thickness: int = 2, pin_radius: int = 3,
    font_scale: float = 0.40, label_thickness: int = 1, halo: bool = False, label_pad_y: int = 3,
    drawn_plus: Optional[List[Tuple[int, int]]] = None, draw_plus_inline: bool = True,
    plus_kwargs: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Tuple[int, int]], List[Dict[str, Any]]]:
    """Draw Layer 3 (`layer_components`) boxes, uniform pin dots, RefDes tags, and optional `+` badges.

    Stage: Stage 8 (Reporting/Previews — Component Overlay).
    Inputs: BGR `canvas`, component `items`, bbox/annotation scales, drawing style, `drawn_plus`, and `draw_plus_inline`.
    Outputs: Tuple `(seen_plus, deferred_plus)` of drawn badge positions and deferred plus-mark dicts; mutates `canvas`.
    """
    seen_plus: List[Tuple[int, int]] = [] if drawn_plus is None else drawn_plus
    deferred_plus: List[Dict[str, Any]] = []
    pk = plus_kwargs or {}
    min_lbl_y = max(13, int(round(16 * font_scale)) + 4) if halo else 13
    for bx, by, bw_b, bh_b, ctype, refdes, _, _, _, _, pins, _, pm in _iter_component_records(items, bbox_sx, bbox_sy):
        col = component_layer_color(ctype)
        cv2.rectangle(canvas, (bx, by), (bx + bw_b, by + bh_b), col, box_thickness)
        draw_component_pins(canvas, pins, sx=ann_sx, sy=ann_sy, radius=pin_radius, uniform_bgr=PIN_VISION_BGR)
        if pm is not None and "x" in pm and "y" in pm:
            if draw_plus_inline:
                draw_plus_badge(canvas, seen_plus, float(pm["x"]) * ann_sx, float(pm["y"]) * ann_sy, str(pm.get("side") or ""), **pk)
            else:
                deferred_plus.append(pm)
        draw_halo_text(canvas, refdes if refdes else ctype.upper(), (bx, max(min_lbl_y, by - label_pad_y)), color=col, font_scale=font_scale, thickness=label_thickness, halo=halo)
    return seen_plus, deferred_plus


def draw_detection_elements(
    canvas: np.ndarray, items: Sequence[Any], *, bbox_sx: float = 1.0, bbox_sy: float = 1.0,
    ann_sx: float = 1.0, ann_sy: float = 1.0, box_thickness: int = 2, pin_radius: int = 3, ic_pin_radius: int = 4,
    font_scale: float = 0.42, label_thickness: int = 1, halo: bool = False, show_confidence: bool = True,
    ic_font_scale: float = 0.42, ic_offset_scale: Optional[float] = None, ic_label_bgr: Color = (200, 30, 180),
    label_pad_y: int = 4, drawn_plus: Optional[List[Tuple[int, int]]] = None, plus_kwargs: Optional[Dict[str, Any]] = None,
) -> List[Tuple[int, int]]:
    """Draw `detections` boxes, numbered IC pins or pin dots, polarity badges, and detailed RefDes/value tags.

    Stage: Stage 8 (Reporting/Previews — Detections Overlay).
    Inputs: BGR `canvas`, component `items`, bbox/annotation scales, pin/font/confidence options, and optional `drawn_plus`.
    Outputs: Updated `seen_plus` list of drawn polarity badge centers; mutates `canvas` in place.
    """
    seen_plus: List[Tuple[int, int]] = [] if drawn_plus is None else drawn_plus
    pk = plus_kwargs or {}
    min_lbl_y = max(14, int(round(18 * font_scale)) + 4) if halo else 14
    for bx, by, bw_b, bh_b, ctype, refdes, part_num, value, conf, is_vis, pins, ic_pins, pm in _iter_component_records(items, bbox_sx, bbox_sy):
        col = detection_component_color(ctype, is_vision=is_vis, confidence=conf)
        cv2.rectangle(canvas, (bx, by), (bx + bw_b, by + bh_b), col, box_thickness)
        if ic_pins:
            draw_ic_pins(
                canvas, ic_pins, sx=ann_sx, sy=ann_sy, radius=ic_pin_radius,
                font_scale=ic_font_scale, label_thickness=label_thickness,
                label_bgr=ic_label_bgr, offset_scale=ic_offset_scale,
            )
        else:
            draw_component_pins(canvas, pins, sx=ann_sx, sy=ann_sy, radius=pin_radius)
        if pm is not None and "x" in pm and "y" in pm:
            draw_plus_badge(canvas, seen_plus, float(pm["x"]) * ann_sx, float(pm["y"]) * ann_sy, str(pm.get("side") or ""), **pk)
        lbl_parts = [refdes or ctype.upper()]
        if part_num:
            lbl_parts.append(part_num)
        elif value:
            lbl_parts.append(value)
        elif show_confidence and refdes:
            lbl_parts.append(ctype.upper())
        tag = f"{' '.join(lbl_parts)} {int(round(conf * 100))}%" if show_confidence else " ".join(lbl_parts)
        draw_halo_text(canvas, tag, (bx, max(min_lbl_y, by - label_pad_y)), color=col, font_scale=font_scale, thickness=label_thickness, halo=halo)
    return seen_plus


def draw_module_frames(
    canvas: np.ndarray, modules: Sequence[Any], *, thickness: int = 2, font_scale: float = 0.45, label_thickness: int = 1,
) -> None:
    """Draw normalized subcircuit module bounding frames and titles onto `canvas`.

    Stage: Stage 8 (Reporting/Previews — Module Overlay).
    Inputs: BGR `canvas`, `modules` dicts (`bbox_norm`, `name`, `component_count`), and stroke/font styling.
    Outputs: None; draws module frames and labels onto `canvas` in place.
    """
    h, w = canvas.shape[:2]
    for mod in modules:
        if not isinstance(mod, dict):
            continue
        bn = mod.get("bbox_norm")
        if not isinstance(bn, (list, tuple)) or len(bn) != 4:
            continue
        nx, ny, nw, nh = (float(v) for v in bn)
        mp0 = (int(round(nx * w)), int(round(ny * h)))
        mp1 = (int(round((nx + nw) * w)), int(round((ny + nh) * h)))
        cv2.rectangle(canvas, mp0, mp1, (190, 165, 50), thickness)
        mod_lbl = f"{mod.get('name', 'Module')} ({mod.get('component_count', 0)})"
        mty = max(int(round(24 * font_scale)) + 4, mp0[1] + int(round(26 * font_scale)))
        draw_halo_text(canvas, mod_lbl, (mp0[0] + 8, mty), color=(180, 130, 20), font_scale=font_scale, thickness=label_thickness, halo=True)


# ---------------------------------------------------------------------------
# Wire, Net & Indexed-Palette Topology Overlays
# ---------------------------------------------------------------------------


def _extract_seg_coords(seg: Any) -> Tuple[float, float, float, float]:
    """Extract `(x1, y1, x2, y2)` float endpoints from a segment tuple or object.

    Stage: Stage 8 (Reporting/Previews — Geometry Adapters).
    Inputs: `seg` 4-sequence or object with `.x1/.y1/.x2/.y2`.
    Outputs: 4-tuple `(x1, y1, x2, y2)` of float coordinates.
    """
    if isinstance(seg, (tuple, list)):
        return float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
    return float(seg.x1), float(seg.y1), float(seg.x2), float(seg.y2)


def draw_wire_segments(
    canvas: np.ndarray, segments: Sequence[Any], *, color_bgr: Color = WIRES_BGR_WIRE,
    thickness: int = 2, line_type: int = cv2.LINE_8, scale: float = 1.0, offset: float = 0.0,
) -> None:
    """Draw uniform-color wire segments onto a BGR canvas with optional offset and scaling.

    Stage: Stage 8 (Reporting/Previews — Wire Overlay).
    Inputs: BGR `canvas`, `segments` tuples/objects, `color_bgr`, `thickness`, `line_type`, `scale`, and `offset`.
    Outputs: None; draws line segments onto `canvas` in place.
    """
    for seg in segments:
        x1, y1, x2, y2 = _extract_seg_coords(seg)
        p1 = (int(round((x1 - offset) * scale)), int(round((y1 - offset) * scale)))
        p2 = (int(round((x2 - offset) * scale)), int(round((y2 - offset) * scale)))
        cv2.line(canvas, p1, p2, color_bgr, thickness, line_type)


def draw_net_colored_segments(
    canvas: np.ndarray, segments: Sequence[Any], *, palette: Sequence[Color] = NET_LINE_PALETTE,
    gnd_color: Color = (90, 235, 110), thickness: int = 2,
) -> Dict[str, Color]:
    """Draw traced wire segments color-coded by `net_name` (green for GND/`0`, cycling `palette` otherwise).

    Stage: Stage 8 (Reporting/Previews — Wire Overlay).
    Inputs: BGR `canvas`, traced `segments` with `.net_name`, `palette`, `gnd_color`, and `thickness`.
    Outputs: `Dict[str, Color]` mapping each rendered net name to its assigned BGR color; mutates `canvas`.
    """
    net_color_map: Dict[str, Color] = {}
    for seg in segments:
        net_k = str(getattr(seg, "net_name", "") or "")
        if net_k not in net_color_map:
            net_color_map[net_k] = gnd_color if net_k.upper() in ("0", "GND") else palette[len(net_color_map) % len(palette)]
        x1, y1, x2, y2 = _extract_seg_coords(seg)
        cv2.line(canvas, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), net_color_map[net_k], thickness)
    return net_color_map


def draw_wire_segments_index(
    idx: np.ndarray, segments: Sequence[Tuple[float, float, float, float]], *, color_index: int = 2, thickness: int = 2,
) -> None:
    """Draw wire segments onto a single-channel uint8 palette index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Topology Overlay).
    Inputs: `(H, W)` uint8 `idx`, `segments` `(x1, y1, x2, y2)` tuples, `color_index`, and `thickness`.
    Outputs: None; draws segments into `idx` in place.
    """
    for x1, y1, x2, y2 in segments:
        cv2.line(idx, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), color_index, thickness, cv2.LINE_8)


def draw_junctions_index(
    idx: np.ndarray, points: Sequence[Tuple[float, float]], *, color_index: int = 3, radius: int = 5,
) -> None:
    """Draw filled junction circles onto a single-channel uint8 palette index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Topology Overlay).
    Inputs: `(H, W)` uint8 `idx`, `(jx, jy)` `points`, `color_index`, and `radius`.
    Outputs: None; draws filled dots into `idx` in place.
    """
    for jx, jy in points:
        cv2.circle(idx, (int(round(jx)), int(round(jy))), radius, color_index, -1, cv2.LINE_8)


def draw_crossings_index(
    idx: np.ndarray, points: Sequence[Tuple[int, int]], *, color_index: int = 4, marker_size: int = 10, thickness: int = 2,
) -> None:
    """Draw insulated crossing `X` markers onto a single-channel uint8 palette index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Topology Overlay).
    Inputs: `(H, W)` uint8 `idx`, `(cx, cy)` `points`, `color_index`, `marker_size`, and `thickness`.
    Outputs: None; draws markers into `idx` in place.
    """
    for cx, cy in points:
        cv2.drawMarker(idx, (int(cx), int(cy)), color_index, cv2.MARKER_TILTED_CROSS, marker_size, thickness, cv2.LINE_8)


def draw_external_ports_index(
    idx: np.ndarray, ports: Sequence[Any], *, sx: float = 1.0, sy: float = 1.0,
    color_index: int = 5, marker_size: int = 12, thickness: int = 2,
) -> None:
    """Draw external-port square markers onto a single-channel uint8 palette index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Topology Overlay).
    Inputs: `(H, W)` uint8 `idx`, `ports` objects/dicts, scales `(sx, sy)`, `color_index`, `marker_size`, and `thickness`.
    Outputs: None; draws square markers into `idx` in place.
    """
    for ep in ports:
        if isinstance(ep, dict) and ("x" not in ep or "y" not in ep):
            continue
        ex, ey = extract_xy(ep)
        cv2.drawMarker(idx, (int(round(ex * sx)), int(round(ey * sy))), color_index, cv2.MARKER_SQUARE, marker_size, thickness, cv2.LINE_8)


def draw_wires_and_topology_index(
    idx: np.ndarray, wire_lines: Sequence[Tuple[float, float, float, float]],
    junctions: Sequence[Tuple[float, float]], crossings: Sequence[Tuple[int, int]], *,
    wire_t: int, junc_r: int, cross_sz: int, cross_t: int,
    external_ports: Optional[Sequence[Any]] = None, port_sx: float = 1.0, port_sy: float = 1.0, port_sq_sz: int = 12,
) -> None:
    """Render wires (2), junctions (3), crossings (4), and optional external ports (5) on an index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Topology Overlay).
    Inputs: `(H, W)` uint8 `idx`, `wire_lines`, `junctions`, `crossings`, marker/stroke sizes, and optional `external_ports` + scales.
    Outputs: None; composites topology primitives onto `idx` in place.
    """
    draw_wire_segments_index(idx, wire_lines, color_index=2, thickness=wire_t)
    draw_junctions_index(idx, junctions, color_index=3, radius=junc_r)
    draw_crossings_index(idx, crossings, color_index=4, marker_size=cross_sz, thickness=cross_t)
    if external_ports:
        draw_external_ports_index(idx, external_ports, sx=port_sx, sy=port_sy, color_index=5, marker_size=port_sq_sz, thickness=cross_t)


def draw_vector_primitives_index(
    idx: np.ndarray, *, wire_lines: Sequence[Tuple[float, float, float, float]],
    symbol_lines: Sequence[Tuple[float, float, float, float]], polylines: Sequence[Sequence[Tuple[float, float]]],
    circles: Sequence[Tuple[float, float, float, bool]], polygons: Sequence[Sequence[Tuple[float, float]]],
    rects: Sequence[Tuple[float, float, float, float, str]], components: Sequence[Dict[str, Any]],
    junctions: Sequence[Tuple[float, float]], wire_t: int, rect_t: int, junc_r: int,
) -> None:
    """Render parsed vector-graph primitives onto a single-channel uint8 palette index canvas.

    Stage: Stage 8 (Reporting/Previews — Indexed Vector Overlay).
    Inputs: `(H, W)` uint8 `idx`, parsed `wire_lines`, `symbol_lines`, `polylines`, `circles`, `polygons`, `rects`, fallback `components`, `junctions`, and sizes.
    Outputs: None; draws palette-coded vector primitives onto `idx` in place.
    """
    draw_wire_segments_index(idx, wire_lines, color_index=1, thickness=wire_t)
    draw_wire_segments_index(idx, symbol_lines, color_index=2, thickness=wire_t)
    for pts in polylines:
        cv2.polylines(idx, [np.asarray([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)], False, 4, wire_t, cv2.LINE_8)
    for cx, cy, rad, filled in circles:
        cv2.circle(idx, (int(round(cx)), int(round(cy))), max(2, int(round(rad))), 5, -1 if filled else max(1, wire_t - 1), cv2.LINE_8)
    for pts in polygons:
        cv2.polylines(idx, [np.asarray([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)], True, 6, wire_t, cv2.LINE_8)
    if rects:
        for rx, ry, rw, rh, stroke in rects:
            c_idx = 7 if stroke == "#a78bfa" else 2
            cv2.rectangle(idx, (int(round(rx)), int(round(ry))), (int(round(rx + rw)), int(round(ry + rh))), c_idx, rect_t, cv2.LINE_8)
    else:
        for comp in components:
            bb = _extract_bbox(comp)
            if bb is not None:
                bx, by, bw, bh = (int(round(v)) for v in bb)
                cv2.rectangle(idx, (bx, by), (bx + bw, by + bh), 2, rect_t, cv2.LINE_8)
    draw_junctions_index(idx, junctions, color_index=3, radius=junc_r)
