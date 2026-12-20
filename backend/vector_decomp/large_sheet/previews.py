"""Step D: crisp capped-resolution diagnostic previews and the compact vector SVG."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from ..external_ports import ExternalPort
from ..graph_tracer import GraphTraceResult
from ..schema import AnnotatedTextToken, DetectedElement
from .common import _encode_png_b64

_PlusDrawn = List[Tuple[int, int]]

_TEXT_CATEGORY_COLORS = {
    "refdes": (235, 130, 30),
    "nominal_value": (40, 185, 95),
    "transistor_code": (190, 60, 235),
    "ic_code": (220, 90, 170),
    "part_number": (180, 75, 235),
    "voltage_point": (30, 150, 245),
    "external_connection": (30, 200, 235),
    "net_label": (210, 180, 40),
    "label": (140, 140, 150),
}


class _Canvas:
    """Preview geometry: native-to-preview scale and output size."""

    def __init__(self, orig_w: int, orig_h: int, max_side: int) -> None:
        self.scale = min(1.0, float(max_side) / float(max(1, max(orig_h, orig_w))))
        self.pw = max(1, int(round(orig_w * self.scale)))
        self.ph = max(1, int(round(orig_h * self.scale)))

    def pt(self, x: float, y: float) -> Tuple[int, int]:
        return int(round(x * self.scale)), int(round(y * self.scale))

    def blank(self, color: Tuple[int, int, int]) -> np.ndarray:
        return np.full((self.ph, self.pw, 3), color, dtype=np.uint8)


def _comp_color(ctype: str) -> Tuple[int, int, int]:
    if ctype == "varres":
        return (55, 205, 195)
    if ctype == "varcap":
        return (180, 225, 55)
    if ctype == "polcap":
        return (35, 165, 245)
    if ctype == "transformer":
        return (210, 80, 235)
    if ctype == "ind":
        return (200, 75, 230)
    if ctype == "antenna":
        return (40, 200, 235)
    if ctype in ("ic", "opamp", "opamp2"):
        return (240, 120, 175)
    if ctype in ("diode", "zener"):
        return (40, 175, 240)
    if ctype == "gnd":
        return (90, 195, 90)
    return (235, 130, 30)


def _draw_plus_badge(
    cv: _Canvas, canvas: np.ndarray, gx: float, gy: float, side: str, drawn: _PlusDrawn
) -> None:
    px_i, py_i = cv.pt(gx, gy)
    if any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= 49 for ox, oy in drawn):
        return
    drawn.append((px_i, py_i))
    cv2.circle(canvas, (px_i, py_i), 6, (25, 195, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_i, py_i), 7, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(canvas, (px_i - 3, py_i), (px_i + 3, py_i), (15, 15, 15), 2, cv2.LINE_AA)
    cv2.line(canvas, (px_i, py_i - 3), (px_i, py_i + 3), (15, 15, 15), 2, cv2.LINE_AA)
    plbl = f"+{side}" if side else "+"
    cv2.putText(canvas, plbl, (px_i + 8, py_i + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, plbl, (px_i + 8, py_i + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (10, 125, 220), 1, cv2.LINE_AA)


def _draw_element_plus_mark(cv: _Canvas, canvas: np.ndarray, el: DetectedElement, drawn: _PlusDrawn) -> None:
    pm_el = (el.annotations or {}).get("plus_mark")
    if isinstance(pm_el, dict) and "x" in pm_el and "y" in pm_el:
        _draw_plus_badge(cv, canvas, float(pm_el["x"]), float(pm_el["y"]), str(pm_el.get("side") or ""), drawn)


def _draw_plus_marks(cv: _Canvas, canvas: np.ndarray, plus_marks: Sequence[Dict[str, Any]], drawn: _PlusDrawn) -> None:
    for pm in plus_marks:
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _draw_plus_badge(cv, canvas, float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""), drawn)


def _render_preprocessed(cv: _Canvas, bin_small: np.ndarray, non_circuit_blocks: Sequence[Tuple[int, int, int, int]]) -> np.ndarray:
    prep_vis = cv.blank((20, 26, 33))
    prep_vis[bin_small > 0] = (145, 240, 200)
    for bx0, by0, bx1, by1 in non_circuit_blocks:
        p0, p1 = cv.pt(bx0, by0), cv.pt(bx1, by1)
        cv2.rectangle(prep_vis, p0, p1, (75, 85, 110), 1)
    return prep_vis


def _render_vectors(cv: _Canvas, trace: GraphTraceResult, elements: Sequence[DetectedElement]) -> np.ndarray:
    vec_vis = cv.blank((13, 19, 26))
    for ts in trace.traced_segments:
        cv2.line(vec_vis, cv.pt(ts.x1, ts.y1), cv.pt(ts.x2, ts.y2), (248, 189, 56), 1, cv2.LINE_AA)
    for el in elements:
        bx, by, bw, bh = el.bbox
        cv2.rectangle(vec_vis, cv.pt(bx, by), cv.pt(bx + bw, by + bh), (36, 191, 251), 1)
    for tj in trace.traced_junctions:
        cv2.circle(vec_vis, cv.pt(tj.x, tj.y), 3, (94, 197, 34), -1)
    return vec_vis


def _render_wires(cv: _Canvas, bin_small: np.ndarray, trace: GraphTraceResult) -> np.ndarray:
    wires_vis = cv.blank((18, 22, 28))
    wires_vis[bin_small > 0] = (62, 74, 86)
    for ts in trace.traced_segments:
        cv2.line(wires_vis, cv.pt(ts.x1, ts.y1), cv.pt(ts.x2, ts.y2), (80, 220, 255), 2, cv2.LINE_AA)
    for tj in trace.traced_junctions:
        cv2.circle(wires_vis, cv.pt(tj.x, tj.y), 4, (80, 255, 130), -1)
    for tc in trace.traced_crossings:
        cv2.drawMarker(wires_vis, cv.pt(tc.x, tc.y), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 9, 2)
    return wires_vis


def _draw_detection_element(cv: _Canvas, det_vis: np.ndarray, el: DetectedElement, drawn_plus: _PlusDrawn) -> None:
    bx, by, bw, bh = el.bbox
    p0, p1 = cv.pt(bx, by), cv.pt(bx + bw, by + bh)
    col = _comp_color(el.comp_type)
    cv2.rectangle(det_vis, p0, p1, col, 2)

    ic_pins = (el.annotations or {}).get("ic_pins") or []
    if ic_pins:
        for ip in ic_pins:
            pp = cv.pt(float(ip["x"]), float(ip["y"]))
            pcol = (20, 220, 255) if ip.get("connected", True) else (150, 150, 150)
            cv2.circle(det_vis, pp, 2, pcol, -1)
            pnum = str(ip.get("pin", ""))
            sd = ip.get("side", "T")
            tx = pp[0] - 4 if sd in ("T", "B") else (pp[0] - 11 if sd == "L" else pp[0] + 4)
            ty = pp[1] + 9 if sd == "T" else (pp[1] - 3 if sd == "B" else pp[1] + 3)
            cv2.putText(det_vis, pnum, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.26, (210, 40, 195), 1, cv2.LINE_AA)
    else:
        for p in el.ports:
            if "x" in p and "y" in p:
                pp = cv.pt(float(p["x"]), float(p["y"]))
                cv2.circle(det_vis, pp, 2, (0, 215, 255), -1)

    _draw_element_plus_mark(cv, det_vis, el, drawn_plus)

    ref_clean = (el.refdes or "").strip()
    lbl_parts = [ref_clean or el.comp_type.upper()]
    if el.part_number:
        lbl_parts.append(el.part_number)
    elif el.value:
        lbl_parts.append(el.value)
    tag = " ".join(lbl_parts)
    cv2.putText(det_vis, tag, (p0[0], max(11, p0[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)


def _render_detections(
    cv: _Canvas,
    gray_small: np.ndarray,
    trace: GraphTraceResult,
    elements: Sequence[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
    modules: Sequence[Dict[str, Any]],
    plus_marks: Sequence[Dict[str, Any]],
) -> np.ndarray:
    """Detections + pins + polarity + junctions/crossings + OCR boxes + module regions."""
    det_vis = cv2.cvtColor(gray_small, cv2.COLOR_GRAY2BGR)
    for ts in trace.traced_segments:
        cv2.line(det_vis, cv.pt(ts.x1, ts.y1), cv.pt(ts.x2, ts.y2), (210, 140, 30), 1, cv2.LINE_AA)
    for tj in trace.traced_junctions:
        cv2.circle(det_vis, cv.pt(tj.x, tj.y), 3, (30, 200, 90), -1)
    for tc in trace.traced_crossings:
        cp = cv.pt(tc.x, tc.y)
        cv2.circle(det_vis, cp, 4, (40, 40, 235), 1)
        cv2.drawMarker(det_vis, cp, (40, 40, 235), cv2.MARKER_TILTED_CROSS, 7, 1)

    drawn_plus: _PlusDrawn = []
    for el in elements:
        _draw_detection_element(cv, det_vis, el, drawn_plus)
    _draw_plus_marks(cv, det_vis, plus_marks, drawn_plus)

    for tok in ocr_tokens:
        tx, ty, tw, th = tok.bbox
        cv2.rectangle(det_vis, cv.pt(tx, ty), cv.pt(tx + tw, ty + th), (180, 95, 230), 1)

    pw, ph = cv.pw, cv.ph
    for mod in modules:
        nx, ny, nw, nh = mod["bbox_norm"]
        mp0 = (int(round(nx * pw)), int(round(ny * ph)))
        mp1 = (int(round((nx + nw) * pw)), int(round((ny + nh) * ph)))
        cv2.rectangle(det_vis, mp0, mp1, (190, 165, 50), 1)
        cv2.putText(
            det_vis,
            f"{mod['name']} ({mod['component_count']})",
            (mp0[0] + 4, max(14, mp0[1] + 13)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (180, 130, 20),
            1,
            cv2.LINE_AA,
        )
    return det_vis


def _render_background_layer(
    cv: _Canvas,
    bin_small: np.ndarray,
    dotted_tracks: Sequence[Tuple[str, float, float, float]],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Layer 1: clean ink + amber dotted tracks + coral-tinted excluded blocks."""
    pw, ph = cv.pw, cv.ph
    layer_bg_vis = cv.blank((20, 24, 30))
    layer_bg_vis[bin_small > 0] = (175, 235, 210)
    for orient_t, coord_t, s0_t, s1_t in dotted_tracks:
        if orient_t == "H":
            cv2.line(layer_bg_vis, cv.pt(s0_t, coord_t), cv.pt(s1_t, coord_t), (45, 145, 255), 2, cv2.LINE_AA)
        elif orient_t == "V":
            cv2.line(layer_bg_vis, cv.pt(coord_t, s0_t), cv.pt(coord_t, s1_t), (45, 145, 255), 2, cv2.LINE_AA)
    for idx_blk, (bx0, by0, bx1, by1) in enumerate(non_circuit_blocks, start=1):
        p0_b, p1_b = cv.pt(bx0, by0), cv.pt(bx1, by1)
        x0_b, y0_b = max(0, min(pw - 1, p0_b[0])), max(0, min(ph - 1, p0_b[1]))
        x1_b, y1_b = max(x0_b + 1, min(pw, p1_b[0])), max(y0_b + 1, min(ph, p1_b[1]))
        sub_bg = layer_bg_vis[y0_b:y1_b, x0_b:x1_b]
        sub_bg[:] = (sub_bg.astype(np.float32) * 0.62 + np.array([58, 52, 108], dtype=np.float32) * 0.38).astype(np.uint8)
        cv2.rectangle(layer_bg_vis, (x0_b, y0_b), (x1_b, y1_b), (85, 105, 245), 2)
        cv2.putText(
            layer_bg_vis,
            f"EXCLUDED BLOCK #{idx_blk}",
            (x0_b + 6, min(ph - 6, y0_b + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (115, 135, 255),
            1,
            cv2.LINE_AA,
        )
    return layer_bg_vis


def _render_text_layer(cv: _Canvas, gray_small: np.ndarray, ocr_tokens: Sequence[AnnotatedTextToken]) -> np.ndarray:
    """Layer 2: OCR tokens color-coded by semantic category."""
    layer_txt_vis = cv2.cvtColor(gray_small, cv2.COLOR_GRAY2BGR)
    for tok in ocr_tokens:
        tx, ty, tw_t, th_t = tok.bbox
        p0_t, p1_t = cv.pt(tx, ty), cv.pt(tx + tw_t, ty + th_t)
        col_t = _TEXT_CATEGORY_COLORS.get(getattr(tok, "category", "") or "", (160, 100, 230))
        cv2.rectangle(layer_txt_vis, p0_t, p1_t, col_t, 1)
    return layer_txt_vis


def _render_components_layer(
    cv: _Canvas,
    base: np.ndarray,
    trace: GraphTraceResult,
    elements: Sequence[DetectedElement],
    plus_marks: Sequence[Dict[str, Any]],
    external_ports: Sequence[ExternalPort],
) -> np.ndarray:
    """Layer 3: components + polarity + ports + dot/T junctions + crossings + external ports."""
    layer_comp_vis = base.copy()
    drawn_plus: _PlusDrawn = []
    for el in elements:
        bx, by, bw, bh = el.bbox
        p0_e, p1_e = cv.pt(bx, by), cv.pt(bx + bw, by + bh)
        col_e = _comp_color(el.comp_type)
        cv2.rectangle(layer_comp_vis, p0_e, p1_e, col_e, 2)
        for p in el.ports:
            if "x" in p and "y" in p:
                cv2.circle(layer_comp_vis, cv.pt(float(p["x"]), float(p["y"])), 2, (0, 215, 255), -1)
        _draw_element_plus_mark(cv, layer_comp_vis, el, drawn_plus)
        ref_clean = (el.refdes or "").strip()
        tag_e = ref_clean if ref_clean else el.comp_type.upper()
        cv2.putText(layer_comp_vis, tag_e, (p0_e[0], max(11, p0_e[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.30, col_e, 1, cv2.LINE_AA)
    _draw_plus_marks(cv, layer_comp_vis, plus_marks, drawn_plus)
    for tj in trace.traced_junctions:
        if tj.degree == 3 and tj.source == "tee":
            cv2.drawMarker(layer_comp_vis, cv.pt(tj.x, tj.y), (235, 210, 40), cv2.MARKER_DIAMOND, 7, 1)
        else:
            cv2.circle(layer_comp_vis, cv.pt(tj.x, tj.y), 3, (40, 220, 80), -1)
    for tc in trace.traced_crossings:
        cv2.drawMarker(layer_comp_vis, cv.pt(tc.x, tc.y), (45, 45, 240), cv2.MARKER_TILTED_CROSS, 7, 1)
    for ep in external_ports:
        ex_i, ey_i = cv.pt(ep.x, ep.y)
        cx_i, cy_i = cv.pt(ep.center_x if ep.center_x > 0 else ep.x, ep.center_y if ep.center_y > 0 else ep.y)
        cv2.circle(layer_comp_vis, (cx_i, cy_i), 5, (235, 190, 20), 2, cv2.LINE_AA)
        cv2.circle(layer_comp_vis, (ex_i, ey_i), 2, (0, 215, 255), -1)
        cv2.putText(
            layer_comp_vis,
            ep.label_name,
            (ex_i + 6, max(12, ey_i - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (215, 170, 20),
            1,
            cv2.LINE_AA,
        )
    return layer_comp_vis


def _render_lines_layer(cv: _Canvas, wires_vis: np.ndarray, external_ports: Sequence[ExternalPort]) -> np.ndarray:
    """Layer 4: connected wire graph + external ports."""
    layer_lines_vis = wires_vis.copy()
    for ep in external_ports:
        ex_i, ey_i = cv.pt(ep.x, ep.y)
        cv2.circle(layer_lines_vis, (ex_i, ey_i), 5, (235, 190, 20), 2, cv2.LINE_AA)
        cv2.circle(layer_lines_vis, (ex_i, ey_i), 2, (0, 215, 255), -1)
    return layer_lines_vis


def _build_large_sheet_previews(
    bgr: np.ndarray,
    gray: np.ndarray,
    elements: Sequence[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
    trace: GraphTraceResult,
    modules: Sequence[Dict[str, Any]],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    *,
    max_side: int = 2400,
    plus_marks: Sequence[Dict[str, Any]] = (),
    external_ports: Sequence[ExternalPort] = (),
    dotted_tracks: Sequence[Tuple[str, float, float, float]] = (),
) -> Dict[str, str]:
    """
    Build all crisp diagnostic previews directly at capped resolution (<= 2400px max
    side) so they stay sharp under browser zoom while remaining lightweight.
    """
    from ..text_remover import render_wire_safe_text_removed_preview

    orig_h, orig_w = gray.shape[:2]
    cv = _Canvas(orig_w, orig_h, max_side)
    pw, ph = cv.pw, cv.ph

    orig_small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA) if cv.scale < 1.0 else bgr.copy()
    gray_small = cv2.resize(gray, (pw, ph), interpolation=cv2.INTER_AREA) if cv.scale < 1.0 else gray.copy()
    _, bin_small = cv2.threshold(gray_small, 215, 255, cv2.THRESH_BINARY_INV)

    prep_vis = _render_preprocessed(cv, bin_small, non_circuit_blocks)
    vec_vis = _render_vectors(cv, trace, elements)
    wires_vis = _render_wires(cv, bin_small, trace)
    det_vis = _render_detections(cv, gray_small, trace, elements, ocr_tokens, modules, plus_marks)
    layer_bg_vis = _render_background_layer(cv, bin_small, dotted_tracks, non_circuit_blocks)
    layer_txt_vis = _render_text_layer(cv, gray_small, ocr_tokens)
    layer_text_removed_vis = render_wire_safe_text_removed_preview(gray_small, cv.scale, ocr_tokens, elements)
    layer_comp_vis = _render_components_layer(cv, layer_text_removed_vis, trace, elements, plus_marks, external_ports)
    layer_lines_vis = _render_lines_layer(cv, wires_vis, external_ports)

    return {
        "original": _encode_png_b64(orig_small),
        "preprocessed": _encode_png_b64(prep_vis),
        "vectors": _encode_png_b64(vec_vis),
        "wires": _encode_png_b64(wires_vis),
        "detections": _encode_png_b64(det_vis),
        "layer_background": _encode_png_b64(layer_bg_vis),
        "layer_text": _encode_png_b64(layer_txt_vis),
        "layer_text_removed": _encode_png_b64(layer_text_removed_vis),
        "layer_components": _encode_png_b64(layer_comp_vis),
        "layer_lines": _encode_png_b64(layer_lines_vis),
    }


def _build_compact_vector_svg(
    orig_w: int,
    orig_h: int,
    trace: GraphTraceResult,
    elements: Sequence[DetectedElement],
) -> str:
    """Emit a crisp scalable vector SVG of the stitched full-sheet circuit."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}" style="background:#0d131a">'
    ]
    for s in trace.traced_segments:
        parts.append(
            f'<line x1="{s.x1:.1f}" y1="{s.y1:.1f}" x2="{s.x2:.1f}" y2="{s.y2:.1f}" '
            f'stroke="#38bdf8" stroke-width="{max(1.8, s.hw * 2.0):.1f}" stroke-linecap="round"/>'
        )
    for el in elements:
        bx, by, bw, bh = el.bbox
        parts.append(
            f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" '
            f'fill="none" stroke="#fbbf24" stroke-width="2.0"/>'
        )
    for j in trace.traced_junctions:
        parts.append(f'<circle cx="{j.x:.1f}" cy="{j.y:.1f}" r="4.5" fill="#22c55e"/>')
    parts.append("</svg>")
    return "\n".join(parts)
