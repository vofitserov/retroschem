"""Pure read-only diagnostic previews, layer overlays, and vector SVG rendering.

Extracted from `layers.py`, `cv_pipeline.py`, and `tiled_layered.py`.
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
from backend.vector_decomp.schema import (
    AnnotatedTextToken,
    VecJunction,
    VecRect,
    VecSegment,
    VectorGraph,
)
from backend.recognition.wires.schema import GraphTraceResult
from backend.vector_decomp.vectorizer import render_vector_preview

_DEFAULT_GRID_OFFSET = 48.0

_TEXT_CATEGORY_COLORS: Dict[str, Tuple[int, int, int]] = {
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

_NET_LINE_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (80, 220, 255),
    (110, 240, 140),
    (255, 190, 90),
    (235, 130, 245),
    (120, 200, 255),
    (180, 250, 120),
    (250, 150, 150),
)


def _extract_xy(pt: Any) -> Tuple[float, float]:
    """Extract `(x, y)` from a point object, dict, or tuple."""
    if isinstance(pt, dict):
        return float(pt.get("x", 0.0)), float(pt.get("y", 0.0))
    if isinstance(pt, (tuple, list)):
        return float(pt[0]), float(pt[1])
    return float(pt.x), float(pt.y)


def _extract_port_geom(ep: Any) -> Tuple[float, float, float, float, float, str]:
    """Extract `(x, y, center_x, center_y, radius, label_name)` from an external port object or dict."""
    if isinstance(ep, dict):
        x = float(ep.get("x", 0.0))
        y = float(ep.get("y", 0.0))
        cx = float(ep.get("center_x", 0.0))
        cy = float(ep.get("center_y", 0.0))
        rad = float(ep.get("radius", 0.0))
        lbl = str(ep.get("label_name") or ep.get("name") or "")
        return x, y, cx, cy, rad, lbl
    return (
        float(ep.x),
        float(ep.y),
        float(getattr(ep, "center_x", 0.0)),
        float(getattr(ep, "center_y", 0.0)),
        float(getattr(ep, "radius", 0.0)),
        str(getattr(ep, "label_name", "") or ""),
    )


def _draw_plus_badge(
    canvas: np.ndarray,
    drawn_plus: List[Tuple[int, int]],
    pm_x: float,
    pm_y: float,
    side: str,
) -> None:
    """Draw a high-contrast electrolytic `+` polarity badge onto `canvas`, deduplicating within 8px."""
    px_i, py_i = int(round(pm_x)), int(round(pm_y))
    if any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= 64 for ox, oy in drawn_plus):
        return
    drawn_plus.append((px_i, py_i))
    cv2.circle(canvas, (px_i, py_i), 7, (25, 195, 255), -1, cv2.LINE_AA)
    cv2.circle(canvas, (px_i, py_i), 8, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.line(canvas, (px_i - 4, py_i), (px_i + 4, py_i), (15, 15, 15), 2, cv2.LINE_AA)
    cv2.line(canvas, (px_i, py_i - 4), (px_i, py_i + 4), (15, 15, 15), 2, cv2.LINE_AA)
    plbl = f"+{side}" if side else "+"
    cv2.putText(canvas, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(canvas, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 125, 220), 1, cv2.LINE_AA)


def populate_diagnostic_vector_graph(
    vg: VectorGraph,
    trace_result: GraphTraceResult,
    elements: Sequence[Element],
) -> VectorGraph:
    """Populate `vg` from traced wires/junctions and component boxes for SVG & diagnostic previews."""
    wire_segs: List[VecSegment] = []
    for idx, s in enumerate(trace_result.traced_segments):
        slen = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
        wire_segs.append(
            VecSegment(
                id=idx,
                x1=float(s.x1),
                y1=float(s.y1),
                x2=float(s.x2),
                y2=float(s.y2),
                length=round(slen, 2),
                angle_deg=0.0 if s.orient == "H" else 90.0,
                width=round(max(1.2, float(s.hw) * 2.0), 2),
                orient=str(s.orient),
                role="wire",
            )
        )
    vg.wire_segments = wire_segs
    vg.segments = list(wire_segs)
    vg.junctions = [
        VecJunction(
            x=float(j.x),
            y=float(j.y),
            degree=int(j.degree),
            has_dot=(j.source != "tee"),
            kind=("tee" if j.source == "tee" else "dot"),
        )
        for j in trace_result.traced_junctions
    ]
    vg.rects = [
        VecRect(
            id=idx,
            x=int(el.bbox[0]),
            y=int(el.bbox[1]),
            w=int(el.bbox[2]),
            h=int(el.bbox[3]),
            aspect=round(float(max(1, el.bbox[2])) / float(max(1, el.bbox[3])), 2),
            fill_ratio=0.0,
            pin_count=len(el.pins),
            is_dashed=False,
        )
        for idx, el in enumerate(elements)
    ]
    return vg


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
    """Render crisp base64 PNG diagnostic previews for each of the independent decomposition layers.

    Accepts either a `LayeredDecomposition`-shaped object as `decomp` (duck-typed)
    or explicit masks, elements, OCR tokens, junctions, ports, and `trace_result`.

    Keys returned:
      - `layer_background`: clean ink + amber-orange masked non-wire outlines
      - `layer_text`: color-coded text tokens with direction badges + magenta masked text overlay
      - `layer_text_removed`: text-masked grayscale canvas fed into component detection
      - `layer_components`: text-free grayscale + component bboxes, ports, dot/T junctions,
                            plain crossings & external connection posts
      - `layer_lines`: connected wire net graph + pin/junction/crossing/external endpoints
    """
    if decomp is not None:
        bg = decomp.background
        txt = decomp.text
        comp = decomp.components
        lines = decomp.lines
        if orig_gray is None:
            orig_gray = bg.orig_gray
        if orig_binary is None:
            orig_binary = bg.orig_binary
        if dotted_mask is None:
            dotted_mask = bg.dotted_mask
        if text_mask is None:
            text_mask = txt.text_mask
        if no_text_gray is None:
            no_text_gray = txt.no_text_gray
        if no_text_binary is None:
            no_text_binary = txt.no_text_binary
        if ocr_tokens is None:
            ocr_tokens = txt.tokens
        if elements is None:
            elements = comp.all_elements
        if plus_marks is None:
            plus_marks = comp.plus_marks
        if dot_junctions is None:
            dot_junctions = comp.dot_junctions
        if t_junctions is None:
            t_junctions = comp.t_junctions
        if plain_crossings is None:
            plain_crossings = comp.plain_crossings
        if external_ports is None:
            external_ports = comp.external_ports
        if trace_result is None and lines is not None:
            trace_result = lines.trace_result

    if orig_binary is None or orig_gray is None:
        raise ValueError("render_layer_previews requires `orig_binary` and `orig_gray` (or `decomp`).")

    h, w = orig_binary.shape[:2]
    if no_text_gray is None:
        no_text_gray = orig_gray
    if no_text_binary is None:
        no_text_binary = orig_binary
    tokens_seq = ocr_tokens or ()
    elements_seq = elements or ()
    plus_seq = plus_marks or ()
    dot_seq = dot_junctions or ()
    tee_seq = t_junctions or ()
    cross_seq = plain_crossings or ()
    ext_seq = external_ports or ()

    # Step 4 — Neural Non-Wire Outlines (original binary ink in mint-white; soft-blocked outlines in amber-orange)
    vis_bg = np.full((h, w, 3), (20, 24, 30), dtype=np.uint8)
    vis_bg[orig_binary > 0] = (175, 235, 210)
    if dotted_mask is not None and dotted_mask.size > 0:
        vis_bg[dotted_mask > 0] = (45, 145, 255)  # BGR amber-orange for non-wire outlines (soft-blocked)

    # Step 2 — Text & OCR (drawn on orig_gray — the exact scan OCR runs on, dotted lines intact!)
    vis_txt = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
    if text_mask is not None and text_mask.size > 0:
        tmask = text_mask > 0
        if np.any(tmask):
            vis_txt[tmask] = (
                vis_txt[tmask].astype(np.float32) * 0.35 + np.array([210, 60, 225], dtype=np.float32) * 0.65
            ).astype(np.uint8)

    for tok in tokens_seq:
        tx, ty, tw_b, th_b = tok.bbox
        col = _TEXT_CATEGORY_COLORS.get(tok.category, (140, 140, 150))
        cv2.rectangle(vis_txt, (tx, ty), (tx + tw_b, ty + th_b), col, 2)
        dbadge = "V↓" if tok.direction == "V_DOWN" else ("V" if tok.direction == "V" else "H")
        cv2.putText(
            vis_txt,
            f"[{dbadge}] {tok.text}",
            (tx, max(13, ty - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            col,
            1,
            cv2.LINE_AA,
        )

    # Layer 3 — Components Layer (on clean text-free grayscale canvas!)
    vis_comp = cv2.cvtColor(no_text_gray, cv2.COLOR_GRAY2BGR)
    drawn_plus: List[Tuple[int, int]] = []

    for el in elements_seq:
        bx, by, bw_b, bh_b = el.bbox
        col = (235, 130, 30) if el.comp_type != "gnd" else (90, 195, 90)
        if el.comp_type == "varres":
            col = (55, 205, 195)   # Teal-gold for variable resistor
        elif el.comp_type == "varcap":
            col = (180, 225, 55)   # Cyan-green for variable capacitor
        elif el.comp_type == "polcap":
            col = (35, 165, 245)   # Warm amber-orange for polarized cap
        elif el.comp_type in ("ic", "opamp", "opamp2"):
            col = (225, 95, 180)
        elif el.comp_type == "ind":
            col = (200, 75, 230)
        elif el.comp_type in ("diode", "zener"):
            col = (40, 175, 240)
        cv2.rectangle(vis_comp, (bx, by), (bx + bw_b, by + bh_b), col, 2)
        for p in el.pins:
            if p.x is not None and p.y is not None:
                px_i, py_i = int(round(float(p.x))), int(round(float(p.y)))
                cv2.circle(vis_comp, (px_i, py_i), 3, (0, 215, 255), -1)
                cv2.circle(vis_comp, (px_i, py_i), 4, (20, 20, 20), 1)
        pm_el = el.polarity.plus_mark if el.polarity is not None else None
        if isinstance(pm_el, dict) and "x" in pm_el and "y" in pm_el:
            _draw_plus_badge(vis_comp, drawn_plus, float(pm_el["x"]), float(pm_el["y"]), str(pm_el.get("side") or ""))
        ref_clean = (el.refdes or "").strip()
        tag = ref_clean if ref_clean else el.comp_type.upper()
        cv2.putText(vis_comp, tag, (bx, max(13, by - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)

    for pm in plus_seq:
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _draw_plus_badge(vis_comp, drawn_plus, float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

    # Dot junctions (solid bright green circles), T-junctions (cyan diamonds), plain crossings (red X)
    for dj in dot_seq:
        dx, dy = _extract_xy(dj)
        cv2.circle(vis_comp, (int(round(dx)), int(round(dy))), 5, (40, 220, 80), -1)
    for tj in tee_seq:
        tx_j, ty_j = _extract_xy(tj)
        cv2.drawMarker(
            vis_comp,
            (int(round(tx_j)), int(round(ty_j))),
            (235, 210, 40),
            cv2.MARKER_DIAMOND,
            10,
            2,
        )
    for pc in cross_seq:
        cx_p, cy_p = _extract_xy(pc)
        cv2.drawMarker(
            vis_comp,
            (int(round(cx_p)), int(round(cy_p))),
            (45, 45, 240),
            cv2.MARKER_TILTED_CROSS,
            11,
            2,
        )
    for ep in ext_seq:
        ex, ey, ep_cx, ep_cy, ep_rad, ep_lbl = _extract_port_geom(ep)
        ex_i, ey_i = int(round(ex)), int(round(ey))
        cx_i = int(round(ep_cx)) if ep_cx > 0 else ex_i
        cy_i = int(round(ep_cy)) if ep_cy > 0 else ey_i
        rad_i = max(7, int(round(ep_rad)) if ep_rad > 0 else 10)
        # Unified external port style: single consistent cyan-amber hollow circle + yellow pin dot
        cv2.circle(vis_comp, (cx_i, cy_i), rad_i, (235, 190, 20), 2, cv2.LINE_AA)
        cv2.circle(vis_comp, (ex_i, ey_i), 4, (0, 215, 255), -1)
        cv2.circle(vis_comp, (ex_i, ey_i), 5, (20, 20, 20), 1)
        cv2.putText(
            vis_comp,
            ep_lbl,
            (ex_i + 6, max(13, ey_i - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (210, 40, 210),
            1,
            cv2.LINE_AA,
        )

    # Step 5 — Wire Tracing & Nets (connected wire graph over text-masked binary + faint soft-blocked outlines)
    vis_lines = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    vis_lines[no_text_binary > 0] = (55, 65, 78)
    if dotted_mask is not None and dotted_mask.size > 0 and np.any(dotted_mask > 0):
        vis_lines[dotted_mask > 0] = (28, 52, 82)  # Faint amber tint for soft-blocked non-wire outlines
    net_color_map: Dict[str, Tuple[int, int, int]] = {}
    if trace_result is not None:
        for ts in trace_result.traced_segments:
            net_k = ts.net_name or ""
            if net_k not in net_color_map:
                net_color_map[net_k] = (
                    (90, 235, 110)
                    if net_k.upper() in ("0", "GND")
                    else _NET_LINE_PALETTE[len(net_color_map) % len(_NET_LINE_PALETTE)]
                )
            cv2.line(
                vis_lines,
                (int(round(ts.x1)), int(round(ts.y1))),
                (int(round(ts.x2)), int(round(ts.y2))),
                net_color_map[net_k],
                2,
            )
        for j in trace_result.traced_junctions:
            cv2.circle(vis_lines, (int(round(j.x)), int(round(j.y))), 5, (70, 255, 120), -1)
        for c in trace_result.traced_crossings:
            cv2.drawMarker(
                vis_lines,
                (int(round(c.x)), int(round(c.y))),
                (70, 70, 255),
                cv2.MARKER_TILTED_CROSS,
                11,
                2,
            )
    for ep in ext_seq:
        ex, ey, *_ = _extract_port_geom(ep)
        cv2.drawMarker(
            vis_lines,
            (int(round(ex)), int(round(ey))),
            (240, 95, 245),
            cv2.MARKER_SQUARE,
            11,
            2,
        )

    # Step 2->3 auxiliary view: text-masked grayscale (dotted lines intact) fed into YOLOv11n-pose
    vis_text_removed = cv2.cvtColor(no_text_gray, cv2.COLOR_GRAY2BGR)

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
    """Generate diagnostic inspection overlays (original, preprocessed, vectors, wires, detections)."""
    h, w = binary.shape

    # 1. Preprocessed binary (vintage blueprint phosphor style)
    prep_vis = np.full((h, w, 3), (20, 26, 33), dtype=np.uint8)
    prep_vis[binary > 0] = (145, 240, 200)

    # 2. Vector primitives preview
    vec_vis = render_vector_preview(vg)

    # 3. Wires, Junctions (green) & Insulated Crossings (red X) overlay
    wires_vis = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    wires_vis[binary > 0] = (70, 82, 95)
    if trace_result is not None and trace_result.traced_segments:
        for ts in trace_result.traced_segments:
            cv2.line(
                wires_vis,
                (int(round(ts.x1)), int(round(ts.y1))),
                (int(round(ts.x2)), int(round(ts.y2))),
                (80, 220, 255),
                2,
            )
    else:
        for ws in vg.wire_segments:
            cv2.line(
                wires_vis,
                (int(round(ws.x1)), int(round(ws.y1))),
                (int(round(ws.x2)), int(round(ws.y2))),
                (80, 220, 255),
                2,
            )

    junc_pts: List[Tuple[int, int]] = []
    if trace_result is not None and trace_result.traced_junctions:
        junc_pts = [(int(round(j.x)), int(round(j.y))) for j in trace_result.traced_junctions]
    else:
        junc_pts = [(int(round(j.x)), int(round(j.y))) for j in vg.junctions]
    if yolo_junctions:
        for jx, jy, _ in yolo_junctions:
            junc_pts.append((int(round(jx)), int(round(jy))))

    cross_pts: List[Tuple[int, int]] = []
    if trace_result is not None and trace_result.traced_crossings:
        cross_pts = [(int(round(c.x)), int(round(c.y))) for c in trace_result.traced_crossings]
    if yolo_crossings:
        for cx_p, cy_p, _ in yolo_crossings:
            cross_pts.append((int(round(cx_p)), int(round(cy_p))))

    for jx, jy in junc_pts:
        cv2.circle(wires_vis, (jx, jy), 6, (80, 255, 130), -1)
    for cx_p, cy_p in cross_pts:
        cv2.drawMarker(wires_vis, (cx_p, cy_p), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 12, 2)

    # 4. Component + Pin Keypoints + Junctions + Crossings + OCR detections overlay
    det_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for ws in vg.wire_segments:
        cv2.line(
            det_vis,
            (int(round(ws.x1)), int(round(ws.y1))),
            (int(round(ws.x2)), int(round(ws.y2))),
            (210, 140, 30),
            2,
        )
    # Green filled circles for junctions, red X markers for insulated crossings
    for jx, jy in junc_pts:
        cv2.circle(det_vis, (jx, jy), 5, (30, 200, 90), -1)
    for cx_p, cy_p in cross_pts:
        cv2.circle(det_vis, (cx_p, cy_p), 6, (40, 40, 235), 1)
        cv2.drawMarker(det_vis, (cx_p, cy_p), (40, 40, 235), cv2.MARKER_TILTED_CROSS, 10, 2)

    drawn_plus: List[Tuple[int, int]] = []

    for el in elements:
        bx, by, bw_b, bh_b = el.bbox
        is_vision = (el.vector_evidence or {}).get("source") == "vision" or any(
            p.source == "vision" for p in el.pins
        )
        if el.comp_type == "antenna":
            col = (40, 200, 235)
        elif el.comp_type == "ic":
            col = (240, 120, 175)
        elif el.comp_type == "varres":
            col = (55, 205, 195)   # Teal-gold for variable resistor
        elif el.comp_type == "varcap":
            col = (180, 225, 55)   # Cyan-green for variable capacitor
        elif el.comp_type == "crystal":
            col = (120, 225, 85)   # Crisp emerald for 2-pin/3-pin crystal & ceramic filter
        elif el.comp_type == "polcap":
            col = (35, 165, 245)   # Warm amber-orange for polarized cap
        elif is_vision:
            col = (235, 130, 30)   # Distinct vivid blue-teal highlight for YOLO-detected boxes
        elif el.confidence >= 0.78:
            col = (40, 195, 110)
        else:
            col = (30, 170, 240)
        cv2.rectangle(det_vis, (bx, by), (bx + bw_b, by + bh_b), col, 2)

        # Render pin keypoint dots (magenta/cyan rings for exact pin keypoints)
        ic_pins = (el.ic.ic_pins if el.ic is not None else None) or []
        if ic_pins:
            for ip in ic_pins:
                if ip.x is None or ip.y is None:
                    continue
                px_i, py_i = int(round(float(ip.x))), int(round(float(ip.y)))
                pcol = (20, 220, 255) if (ip.connected is not False) else (150, 150, 150)
                cv2.circle(det_vis, (px_i, py_i), 4, pcol, -1)
                cv2.circle(det_vis, (px_i, py_i), 5, (20, 20, 20), 1)
                pnum = str("" if ip.pin is None else ip.pin)
                sd = ip.side or "T"
                tx = px_i - 6 if sd in ("T", "B") else (px_i - 18 if sd == "L" else px_i + 7)
                ty = py_i + 15 if sd == "T" else (py_i - 7 if sd == "B" else py_i + 4)
                cv2.putText(det_vis, pnum, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 30, 180), 1, cv2.LINE_AA)
        else:
            for p in el.pins:
                if p.x is not None and p.y is not None:
                    px_i, py_i = int(round(float(p.x))), int(round(float(p.y)))
                    pin_col = (0, 215, 255) if p.source == "vision" else (255, 200, 40)
                    cv2.circle(det_vis, (px_i, py_i), 3, pin_col, -1)
                    cv2.circle(det_vis, (px_i, py_i), 4, (20, 20, 20), 1)

        pm_el = el.polarity.plus_mark if el.polarity is not None else None
        if isinstance(pm_el, dict) and "x" in pm_el and "y" in pm_el:
            _draw_plus_badge(det_vis, drawn_plus, float(pm_el["x"]), float(pm_el["y"]), str(pm_el.get("side") or ""))

        ref_clean = (el.refdes or "").strip()
        lbl_parts = [ref_clean or el.comp_type.upper()]
        if el.part_number:
            lbl_parts.append(el.part_number)
        elif el.value:
            lbl_parts.append(el.value)
        elif ref_clean:
            lbl_parts.append(el.comp_type.upper())
        tag = f"{' '.join(lbl_parts)} {int(round(el.confidence * 100))}%"
        cv2.putText(det_vis, tag, (bx, max(14, by - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    for pm in plus_marks or ():
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _draw_plus_badge(det_vis, drawn_plus, float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

    for tok in ocr_tokens:
        tx, ty, tw, th = tok.bbox
        cv2.rectangle(det_vis, (tx, ty), (tx + tw, ty + th), (180, 95, 230), 1)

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
    """Fast scaled PNG previews covering all 10 standard + 5-layer preview keys for large/tiled sheets."""
    H, W = bgr.shape[:2]
    sc = min(1.0, float(max_side) / max(1, max(H, W)))
    pw, ph = max(1, int(round(W * sc))), max(1, int(round(H * sc)))
    small = cv2.resize(bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    _, bin_small = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)

    prep_vis = np.full((ph, pw, 3), (20, 26, 33), dtype=np.uint8)
    prep_vis[bin_small > 0] = (145, 240, 200)
    for bx0, by0, bx1, by1 in non_circuit_blocks:
        cv2.rectangle(prep_vis, (int(bx0 * sc), int(by0 * sc)), (int(bx1 * sc), int(by1 * sc)), (75, 85, 110), 1)

    bg_vis = prep_vis
    if dotted_preview_mask is not None and dotted_preview_mask.size > 0 and np.any(dotted_preview_mask):
        dm_s = (
            dotted_preview_mask
            if dotted_preview_mask.shape[:2] == (ph, pw)
            else cv2.resize(dotted_preview_mask, (pw, ph), interpolation=cv2.INTER_NEAREST)
        )
        bg_vis = prep_vis.copy()
        bg_vis[dm_s > 0] = (45, 145, 255)  # BGR amber-orange matching render_layer_previews

    det_img = small.copy()
    for c in comps:
        if not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = c.source_bbox
        cv2.rectangle(
            det_img,
            (int(round(bx * sc)), int(round(by * sc))),
            (int(round((bx + bw) * sc)), int(round((by + bh) * sc))),
            (235, 130, 30),
            1,
        )

    wire_img = np.full((ph, pw, 3), (18, 22, 28), dtype=np.uint8)
    wire_img[bin_small > 0] = (62, 74, 86)
    inv_rs = sc / max(1e-6, RS)
    for w in wires:
        p1 = (int(round((w.x1 - offset) * inv_rs)), int(round((w.y1 - offset) * inv_rs)))
        p2 = (int(round((w.x2 - offset) * inv_rs)), int(round((w.y2 - offset) * inv_rs)))
        cv2.line(wire_img, p1, p2, (80, 220, 255), 1, cv2.LINE_AA)
    for j in junctions:
        cv2.circle(
            wire_img,
            (int(round((j.x - offset) * inv_rs)), int(round((j.y - offset) * inv_rs))),
            3,
            (80, 255, 130),
            -1,
        )

    txt_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for tk in sheet_tokens:
        tx, ty, tw_t, th_t = tk.bbox
        cv2.rectangle(
            txt_img,
            (int(round(tx * sc)), int(round(ty * sc))),
            (int(round((tx + tw_t) * sc)), int(round((ty + th_t) * sc))),
            (235, 130, 30),
            1,
        )

    txt_rem = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for tk in sheet_tokens:
        tx, ty, tw_t, th_t = tk.bbox
        cv2.rectangle(
            txt_rem,
            (int(round(tx * sc)), int(round(ty * sc))),
            (int(round((tx + tw_t) * sc)), int(round((ty + th_t) * sc))),
            (250, 250, 250),
            -1,
        )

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
    """Emit compact native-coordinate SVG matching `fullres_previews._parse_vector_svg`."""
    inv_rs = 1.0 / max(1e-6, RS)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" '
        f'width="{orig_w}" height="{orig_h}" style="background:#0d131a">'
    ]
    for w in wires:
        x1 = (w.x1 - offset) * inv_rs
        y1 = (w.y1 - offset) * inv_rs
        x2 = (w.x2 - offset) * inv_rs
        y2 = (w.y2 - offset) * inv_rs
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round"/>'
        )
    for c in components:
        sb = c.source_bbox
        if sb and len(sb) == 4:
            parts.append(
                f'<rect x="{int(sb[0])}" y="{int(sb[1])}" width="{int(sb[2])}" height="{int(sb[3])}" '
                f'fill="none" stroke="#fbbf24" stroke-width="2.0"/>'
            )
    for j in junctions:
        jx = (j.x - offset) * inv_rs
        jy = (j.y - offset) * inv_rs
        parts.append(f'<circle cx="{jx:.1f}" cy="{jy:.1f}" r="4.5" fill="#22c55e"/>')
    parts.append("</svg>")
    return "\n".join(parts)
