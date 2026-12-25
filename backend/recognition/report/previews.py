"""Pure read-only diagnostic previews, layer overlays, and vector SVG rendering.

Stage: Stage 8 (Reporting/Previews — Diagnostic Image & SVG Builders).
Delegates pure OpenCV overlay drawing primitives to `overlay_draw.py`.
Zero algorithm logic; zero imports from `cv_pipeline`, `layers`, `tiled_layered`, or `stages`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.geometry import encode_png_b64
from backend.models import ComponentModel, JunctionModel, WireModel
from backend.recognition.core.types import Element
from backend.recognition.wires.schema import GraphTraceResult
from backend.recognition.core.vector_graph import (
    AnnotatedTextToken,
    VecJunction,
    VecRect,
    VecSegment,
    VectorGraph,
)
from .vectorizer import render_vector_preview

from . import overlay_draw as od

_DEFAULT_GRID_OFFSET = 48.0

# Re-exported helper aliases preserved for callers referencing previews internals
_TEXT_CATEGORY_COLORS = od.TEXT_CATEGORY_COLORS
_NET_LINE_PALETTE = od.NET_LINE_PALETTE
_extract_xy = od.extract_xy
_extract_port_geom = od.extract_port_geom
_draw_plus_badge = od.draw_plus_badge


def populate_diagnostic_vector_graph(
    vg: VectorGraph,
    trace_result: GraphTraceResult,
    elements: Sequence[Element],
) -> VectorGraph:
    """Populate `vg` wire segments, junctions, and component rects from Stage 5 trace results for rendering.

    Stage: Stage 8 (Reporting/Previews — Vector Graph Population).
    Inputs: Mutable `vg` (`VectorGraph`), Stage 5 `trace_result`, and `elements` in `work_px`.
    Outputs: Mutated `vg` populated with `wire_segments`, `segments`, `junctions`, and `rects`.
    """
    wire_segs: List[VecSegment] = []
    for idx, s in enumerate(trace_result.traced_segments):
        slen = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
        wire_segs.append(
            VecSegment(
                id=idx, x1=float(s.x1), y1=float(s.y1), x2=float(s.x2), y2=float(s.y2),
                length=round(slen, 2), angle_deg=0.0 if s.orient == "H" else 90.0,
                width=round(max(1.2, float(s.hw) * 2.0), 2), orient=str(s.orient), role="wire",
            )
        )
    vg.wire_segments = wire_segs
    vg.segments = list(wire_segs)
    vg.junctions = [
        VecJunction(
            x=float(j.x), y=float(j.y), degree=int(j.degree),
            has_dot=(j.source != "tee"), kind=("tee" if j.source == "tee" else "dot"),
        )
        for j in trace_result.traced_junctions
    ]
    vg.rects = [
        VecRect(
            id=idx, x=int(el.bbox[0]), y=int(el.bbox[1]), w=int(el.bbox[2]), h=int(el.bbox[3]),
            aspect=round(float(max(1, el.bbox[2])) / float(max(1, el.bbox[3])), 2),
            fill_ratio=0.0, pin_count=len(el.pins), is_dashed=False,
        )
        for idx, el in enumerate(elements)
    ]
    return vg


def _unpack_layer_inputs(decomp: Optional[Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve explicit keyword arguments or duck-typed decomposition fields for layer preview rendering.

    Stage: Stage 8 (Reporting/Previews — Layer Preview Inputs).
    Inputs: Optional `decomp` container (`background`, `text`, `components`, `lines`) and `overrides` dict.
    Outputs: Normalized dict containing required rasters and sequences; raises `ValueError` if `orig_binary` or `orig_gray` is missing.
    """
    resolved = dict(overrides)
    if decomp is not None:
        bg, txt, comp, lines = decomp.background, decomp.text, decomp.components, decomp.lines
        defaults = {
            "orig_gray": bg.orig_gray, "orig_binary": bg.orig_binary, "dotted_mask": bg.dotted_mask,
            "text_mask": txt.text_mask, "no_text_gray": txt.no_text_gray, "no_text_binary": txt.no_text_binary,
            "ocr_tokens": txt.tokens, "elements": comp.all_elements, "plus_marks": comp.plus_marks,
            "dot_junctions": comp.dot_junctions, "t_junctions": comp.t_junctions,
            "plain_crossings": comp.plain_crossings, "external_ports": comp.external_ports,
            "trace_result": lines.trace_result if lines is not None else None,
        }
        for key, val in defaults.items():
            if resolved.get(key) is None:
                resolved[key] = val

    if resolved.get("orig_binary") is None or resolved.get("orig_gray") is None:
        raise ValueError("render_layer_previews requires `orig_binary` and `orig_gray` (or `decomp`).")
    if resolved.get("no_text_gray") is None:
        resolved["no_text_gray"] = resolved["orig_gray"]
    if resolved.get("no_text_binary") is None:
        resolved["no_text_binary"] = resolved["orig_binary"]
    for seq_key in ("ocr_tokens", "elements", "plus_marks", "dot_junctions", "t_junctions", "plain_crossings", "external_ports"):
        if resolved.get(seq_key) is None:
            resolved[seq_key] = ()
    return resolved


def _render_background_layer(orig_binary: np.ndarray, dotted_mask: Optional[np.ndarray]) -> np.ndarray:
    """Render Layer 1 (`layer_background`) showing blueprint ink with amber-orange non-wire outlines.

    Stage: Stage 8 (Reporting/Previews — Layer Previews).
    Inputs: `orig_binary` `(H, W)` and optional `dotted_mask` in `work_px`.
    Outputs: `(H, W, 3)` uint8 BGR preview image.
    """
    vis_bg = od.draw_blueprint_canvas(orig_binary, bg_bgr=od.BACKGROUND_BGR_BG, ink_bgr=od.BACKGROUND_BGR_INK)
    return od.draw_outline_mask_overlay(vis_bg, dotted_mask, color_bgr=od.BACKGROUND_BGR_OUTLINE)


def _render_text_layer(
    orig_gray: np.ndarray, text_mask: Optional[np.ndarray], tokens: Sequence[AnnotatedTextToken],
) -> np.ndarray:
    """Render Layer 2 (`layer_text`) with translucent text mask tint and category-colored OCR token boxes.

    Stage: Stage 8 (Reporting/Previews — Layer Previews).
    Inputs: `orig_gray` `(H, W)`, optional `text_mask`, and `tokens` in `work_px`.
    Outputs: `(H, W, 3)` uint8 BGR preview image.
    """
    vis_txt = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
    od.apply_text_mask_tint(vis_txt, text_mask)
    od.draw_ocr_token_overlay(vis_txt, tokens, box_thickness=2, draw_labels=True, font_scale=0.38, halo=False)
    return vis_txt


def _render_components_layer(
    no_text_gray: np.ndarray,
    elements: Sequence[Element],
    plus_marks: Sequence[Dict[str, Any]],
    dot_junctions: Sequence[Any],
    t_junctions: Sequence[Any],
    plain_crossings: Sequence[Any],
    external_ports: Sequence[Any],
) -> np.ndarray:
    """Render Layer 3 (`layer_components`) over text-free grayscale with boxes, pins, polarity, junctions, and ports.

    Stage: Stage 8 (Reporting/Previews — Layer Previews).
    Inputs: `no_text_gray` `(H, W)`, `elements`, `plus_marks`, `dot_junctions`, `t_junctions`, `plain_crossings`, and `external_ports` in `work_px`.
    Outputs: `(H, W, 3)` uint8 BGR preview image.
    """
    vis_comp = cv2.cvtColor(no_text_gray, cv2.COLOR_GRAY2BGR)
    drawn_plus, _ = od.draw_component_layer_elements(
        vis_comp, elements, box_thickness=2, pin_radius=3, font_scale=0.40, halo=False, label_pad_y=3,
    )
    od.draw_plus_marks(vis_comp, plus_marks, drawn_plus=drawn_plus)
    od.draw_junctions(vis_comp, dot_junctions, kind="dot", radius=5, dot_bgr=od.JUNC_DOT_BGR)
    od.draw_junctions(vis_comp, t_junctions, kind="tee", marker_size=10, marker_thickness=2)
    od.draw_crossings(vis_comp, plain_crossings, color_bgr=od.CROSSING_COMP_BGR, marker_size=11, thickness=2)
    od.draw_external_ports(vis_comp, external_ports, style="ring", draw_labels=True, font_scale=0.40, halo=False)
    return vis_comp


def _render_lines_layer(
    no_text_binary: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    trace_result: Optional[GraphTraceResult],
    external_ports: Sequence[Any],
) -> np.ndarray:
    """Render Layer 4 (`layer_lines`) showing net-colored traced wires, junctions, crossings, and external ports.

    Stage: Stage 8 (Reporting/Previews — Layer Previews).
    Inputs: `no_text_binary`, optional `dotted_mask`, optional `trace_result`, and `external_ports` in `work_px`.
    Outputs: `(H, W, 3)` uint8 BGR preview image.
    """
    vis_lines = od.draw_blueprint_canvas(no_text_binary, bg_bgr=od.LINES_BGR_BG, ink_bgr=od.LINES_BGR_INK)
    od.draw_outline_mask_overlay(vis_lines, dotted_mask, color_bgr=od.LINES_BGR_OUTLINE)
    if trace_result is not None:
        od.draw_net_colored_segments(vis_lines, trace_result.traced_segments, thickness=2)
        od.draw_junctions(vis_lines, trace_result.traced_junctions, kind="dot", radius=5, dot_bgr=od.JUNC_LINE_BGR)
        od.draw_crossings(vis_lines, trace_result.traced_crossings, color_bgr=od.CROSSING_LINE_BGR, marker_size=11, thickness=2)
    od.draw_external_ports(
        vis_lines, external_ports, style="square", square_bgr=od.EXT_PORT_LINE_SQUARE_BGR,
        square_size=11, thickness=2, draw_labels=False,
    )
    return vis_lines


def render_layer_previews(
    decomp: Optional[Any] = None,
    *,
    orig_gray: Optional[np.ndarray] = None,
    orig_binary: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    text_mask: Optional[np.ndarray] = None,
    no_text_gray: Optional[np.ndarray] = None,
    no_text_binary: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    elements: Optional[Sequence[Element]] = None,
    plus_marks: Optional[Sequence[Dict[str, Any]]] = None,
    dot_junctions: Optional[Sequence[Any]] = None,
    t_junctions: Optional[Sequence[Any]] = None,
    plain_crossings: Optional[Sequence[Any]] = None,
    external_ports: Optional[Sequence[Any]] = None,
    trace_result: Optional[GraphTraceResult] = None,
) -> Dict[str, str]:
    """Render base64 PNG diagnostic previews for all five independent decomposition layers.

    Stage: Stage 8 (Reporting/Previews — Layer Previews Entrypoint).
    Inputs: Either a duck-typed `decomp` bundle or explicit `work_px` rasters, `ocr_tokens`, `elements`, polarity marks, junctions/crossings, `external_ports`, and `trace_result`.
    Outputs: Dict with base64 PNG strings for `layer_background`, `layer_text`, `layer_text_removed`, `layer_components`, and `layer_lines`.
    """
    inp = _unpack_layer_inputs(
        decomp,
        {
            "orig_gray": orig_gray, "orig_binary": orig_binary, "dotted_mask": dotted_mask,
            "text_mask": text_mask, "no_text_gray": no_text_gray, "no_text_binary": no_text_binary,
            "ocr_tokens": ocr_tokens, "elements": elements, "plus_marks": plus_marks,
            "dot_junctions": dot_junctions, "t_junctions": t_junctions,
            "plain_crossings": plain_crossings, "external_ports": external_ports, "trace_result": trace_result,
        },
    )
    vis_bg = _render_background_layer(inp["orig_binary"], inp["dotted_mask"])
    vis_txt = _render_text_layer(inp["orig_gray"], inp["text_mask"], inp["ocr_tokens"])
    vis_text_removed = cv2.cvtColor(inp["no_text_gray"], cv2.COLOR_GRAY2BGR)
    vis_comp = _render_components_layer(
        inp["no_text_gray"], inp["elements"], inp["plus_marks"],
        inp["dot_junctions"], inp["t_junctions"], inp["plain_crossings"], inp["external_ports"],
    )
    vis_lines = _render_lines_layer(inp["no_text_binary"], inp["dotted_mask"], inp["trace_result"], inp["external_ports"])
    return {
        "layer_background": encode_png_b64(vis_bg),
        "layer_text": encode_png_b64(vis_txt),
        "layer_text_removed": encode_png_b64(vis_text_removed),
        "layer_components": encode_png_b64(vis_comp),
        "layer_lines": encode_png_b64(vis_lines),
    }


def build_diagnostic_previews(
    bgr: np.ndarray,
    gray: np.ndarray,
    binary: np.ndarray,
    vg: VectorGraph,
    elements: Sequence[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    trace_result: Optional[GraphTraceResult] = None,
    yolo_junctions: Optional[Sequence[Tuple[float, float, float]]] = None,
    yolo_crossings: Optional[Sequence[Tuple[float, float, float]]] = None,
    plus_marks: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Generate the five standard single-tile diagnostic inspection previews as base64 PNGs.

    Stage: Stage 8 (Reporting/Previews — Single-Tile Diagnostic Previews).
    Inputs: `bgr`, `gray`, `binary` rasters, `vg`, `elements`, `ocr_tokens` in `work_px`, plus optional `trace_result`, YOLO junctions/crossings, and `plus_marks`.
    Outputs: Dict with base64 PNGs for `original`, `preprocessed`, `vectors`, `wires`, and `detections`.
    """
    prep_vis = od.draw_blueprint_canvas(binary, bg_bgr=od.PREPROCESSED_BGR_BG, ink_bgr=od.PREPROCESSED_BGR_INK)
    vec_vis = render_vector_preview(vg)

    wires_vis = od.draw_blueprint_canvas(binary, bg_bgr=od.WIRES_BGR_BG, ink_bgr=od.WIRES_BGR_INK)
    wire_segs = trace_result.traced_segments if (trace_result is not None and trace_result.traced_segments) else vg.wire_segments
    od.draw_wire_segments(wires_vis, wire_segs, color_bgr=od.WIRES_BGR_WIRE, thickness=2)

    junc_pts: List[Tuple[int, int]] = (
        [(int(round(j.x)), int(round(j.y))) for j in trace_result.traced_junctions]
        if (trace_result is not None and trace_result.traced_junctions)
        else [(int(round(j.x)), int(round(j.y))) for j in vg.junctions]
    )
    if yolo_junctions:
        junc_pts.extend((int(round(jx)), int(round(jy))) for jx, jy, _ in yolo_junctions)

    cross_pts: List[Tuple[int, int]] = (
        [(int(round(c.x)), int(round(c.y))) for c in trace_result.traced_crossings]
        if (trace_result is not None and trace_result.traced_crossings)
        else []
    )
    if yolo_crossings:
        cross_pts.extend((int(round(cx_p)), int(round(cy_p))) for cx_p, cy_p, _ in yolo_crossings)

    od.draw_junctions(wires_vis, junc_pts, kind="dot", radius=6, dot_bgr=od.WIRES_BGR_JUNC)
    od.draw_crossings(wires_vis, cross_pts, color_bgr=od.WIRES_BGR_CROSS, marker_size=12, thickness=2)

    det_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    od.draw_wire_segments(det_vis, vg.wire_segments, color_bgr=od.DET_WIRE_BGR, thickness=2)
    od.draw_junctions(det_vis, junc_pts, kind="dot", radius=5, dot_bgr=od.JUNC_DET_BGR)
    od.draw_crossings(det_vis, cross_pts, color_bgr=od.CROSSING_DET_BGR, marker_size=10, thickness=2, circle_radius=6)

    drawn_plus = od.draw_detection_elements(
        det_vis, elements, box_thickness=2, pin_radius=3, ic_pin_radius=4,
        font_scale=0.42, halo=False, show_confidence=True, ic_font_scale=0.42,
        ic_offset_scale=None, ic_label_bgr=(200, 30, 180), label_pad_y=4,
    )
    od.draw_plus_marks(det_vis, plus_marks or (), drawn_plus=drawn_plus)
    od.draw_ocr_token_overlay(det_vis, ocr_tokens, box_thickness=1, draw_labels=False, fixed_color=(180, 95, 230))

    return {
        "original": encode_png_b64(bgr),
        "preprocessed": encode_png_b64(prep_vis),
        "vectors": encode_png_b64(vec_vis),
        "wires": encode_png_b64(wires_vis),
        "detections": encode_png_b64(det_vis),
    }


def build_sheet_previews(
    bgr: np.ndarray,
    comps: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    junctions: Sequence[JunctionModel],
    sheet_tokens: Sequence[Any],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    RS: float,
    max_side: int = 1600,
    dotted_preview_mask: Optional[np.ndarray] = None,
    *,
    offset: float = _DEFAULT_GRID_OFFSET,
) -> Dict[str, str]:
    """Render scaled base64 PNG previews covering all 10 standard and 5-layer keys for tiled sheets.

    Stage: Stage 8 (Reporting/Previews — Multi-Tile Sheet Previews).
    Inputs: Native `bgr` (`orig_px`), routed `comps`/`wires`/`junctions` (`schematic_grid`), `sheet_tokens`, `non_circuit_blocks`, scale `RS`, `max_side`, optional `dotted_preview_mask`, and `offset`.
    Outputs: Dict of 10 base64 PNG strings (`original`, `preprocessed`, `vectors`, `wires`, `detections`, and five `layer_*` keys).
    """
    H, W = bgr.shape[:2]
    sc = min(1.0, float(max_side) / max(1, max(H, W)))
    pw, ph = max(1, int(round(W * sc))), max(1, int(round(H * sc)))
    small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, bin_small = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)

    prep_vis = od.draw_blueprint_canvas(bin_small, bg_bgr=od.PREPROCESSED_BGR_BG, ink_bgr=od.PREPROCESSED_BGR_INK)
    od.draw_excluded_blocks_bgr(prep_vis, non_circuit_blocks, scale=sc, thickness=1)
    bg_vis = od.draw_outline_mask_overlay(prep_vis, dotted_preview_mask, color_bgr=od.BACKGROUND_BGR_OUTLINE, copy_on_draw=True)

    det_img = small.copy()
    for c in comps:
        if c.source_bbox and len(c.source_bbox) == 4:
            bx, by, bw, bh = c.source_bbox
            cv2.rectangle(det_img, (int(round(bx * sc)), int(round(by * sc))), (int(round((bx + bw) * sc)), int(round((by + bh) * sc))), od.COMPONENT_LAYER_DEFAULT_COLOR, 1)

    wire_img = od.draw_blueprint_canvas(bin_small, bg_bgr=od.WIRES_BGR_BG, ink_bgr=od.WIRES_BGR_INK_SHEET)
    inv_rs = sc / max(1e-6, RS)
    od.draw_wire_segments(wire_img, wires, color_bgr=od.WIRES_BGR_WIRE, thickness=1, line_type=cv2.LINE_AA, scale=inv_rs, offset=offset)
    od.draw_junctions(wire_img, junctions, sx=inv_rs, sy=inv_rs, kind="dot", radius=3, dot_bgr=od.WIRES_BGR_JUNC, offset=offset)

    txt_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    od.draw_ocr_token_overlay(txt_img, sheet_tokens, sx=sc, sy=sc, box_thickness=1, draw_labels=False, fixed_color=od.COMPONENT_LAYER_DEFAULT_COLOR)

    txt_rem = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    od.mask_text_boxes(txt_rem, sheet_tokens, sx=sc, sy=sc, fill_bgr=od.TEXT_REMOVED_SHEET_FILL_BGR)

    prep_b64 = encode_png_b64(prep_vis)
    bg_b64 = prep_b64 if bg_vis is prep_vis else encode_png_b64(bg_vis)
    wire_b64 = encode_png_b64(wire_img)
    det_b64 = encode_png_b64(det_img)
    return {
        "original": encode_png_b64(small),
        "preprocessed": prep_b64,
        "vectors": wire_b64,
        "wires": wire_b64,
        "detections": det_b64,
        "layer_background": bg_b64,
        "layer_text": encode_png_b64(txt_img),
        "layer_text_removed": encode_png_b64(txt_rem),
        "layer_components": det_b64,
        "layer_lines": wire_b64,
    }


def build_compact_vector_svg(
    orig_w: int,
    orig_h: int,
    wires: Sequence[WireModel],
    components: Sequence[ComponentModel],
    junctions: Sequence[JunctionModel],
    RS: float,
    *,
    offset: float = _DEFAULT_GRID_OFFSET,
) -> str:
    """Emit a compact native-coordinate SVG of routed wires, component boxes, and junctions.

    Stage: Stage 8 (Reporting/Previews — Compact Vector SVG).
    Inputs: Sheet `(orig_w, orig_h)` in `orig_px`, routed `wires`, `components`, `junctions` in `schematic_grid`, combined scale `RS`, and `offset`.
    Outputs: Standalone `<svg>...</svg>` string compatible with `fullres_previews._parse_vector_svg`.
    """
    inv_rs = 1.0 / max(1e-6, RS)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}" style="background:#0d131a">'
    ]
    for w in wires:
        x1, y1 = (w.x1 - offset) * inv_rs, (w.y1 - offset) * inv_rs
        x2, y2 = (w.x2 - offset) * inv_rs, (w.y2 - offset) * inv_rs
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/>')
    for c in components:
        sb = c.source_bbox
        if sb and len(sb) == 4:
            parts.append(f'<rect x="{int(sb[0])}" y="{int(sb[1])}" width="{int(sb[2])}" height="{int(sb[3])}" fill="none" stroke="#fbbf24" stroke-width="2.0"/>')
    for j in junctions:
        jx, jy = (j.x - offset) * inv_rs, (j.y - offset) * inv_rs
        parts.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="4.5" fill="#22c55e"/>')
    parts.append("</svg>")
    return "\n".join(parts)
