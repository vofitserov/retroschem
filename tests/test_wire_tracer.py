"""Comprehensive unit and end-to-end tests for Soft-Cost 2-Layer Wire Tracer.

Covers:
- `WireCostField` & `build_analytical_wire_cost_field` (continuous neutral grayscale ink,
  chroma stripping, OCR axis-aligned bridge cost, blocked dotted/core masks, component
  interior isolation, Stage 3 plug-in `cost_field` override).
- L-corner under grazing OCR box (`470n` on `L3 <-> IC9` pattern).
- Wire crossing straight through vertical OCR text (`100p` on `C21 <-> C22` pattern)
  AND negative test: two unrelated parallel wires flanking `100p` MUST NOT short.
- Bare 4-way crossing (MUST NOT short, emits `TracedCrossing`) vs 4-way solid-dot
  junction (MUST unify all 4 pins, emits `TracedJunction`).
- 3-way T-junction.
- 45° transistor collector/emitter leads & 45° tilted diode bridge lead.
- Dotted/dashed enclosure isolation (MUST NOT connect across dashed line; solid
  perpendicular wire crossing dashed outline MUST stay connected).
- Component body isolation & anti-self-short.
- Default dispatch via `graph_tracer.trace_pin_connectivity`,
  plus class identity parity (`wire_schema` <-> `graph_tracer`).
- Non-tile full-sheet scale invariance (2400x800 canvas) & `seam_margins_px` preservation.
- End-to-end real-tile test on `pioneer_tr_h02_ha1137_center.png`.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytest

import backend.recognition.wires as wires_pkg
from backend.recognition.wires import schema as wire_schema
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from backend.recognition.wires.analytical_cost import build_analytical_wire_cost_field
from backend.recognition.wires.schema import WireCostField, compute_lattice_stride, px_to_lat
from backend.recognition.wires.tracer import trace_pin_connectivity as trace_pin_connectivity_direct


# ---------------------------------------------------------------------------
# Synthetic schematic builders
# ---------------------------------------------------------------------------

def _make_vg(h: int, w: int, stroke_w: float = 3.0) -> VectorGraph:
    return VectorGraph(width=w, height=h, avg_stroke_width=stroke_w)


def _draw_wire(bin_img: np.ndarray, gray_img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], t: int = 3) -> None:
    cv2.line(bin_img, p1, p2, 255, t, lineType=cv2.LINE_8)
    cv2.line(gray_img, p1, p2, 20, t, lineType=cv2.LINE_8)


def _make_res_h(eid: str, cx: int, cy: int, w: int = 44, h: int = 18) -> DetectedElement:
    x0, y0 = cx - w // 2, cy - h // 2
    return DetectedElement(
        id=eid,
        comp_type="res",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R0",
        ports=[
            {"name": "1", "x": float(x0), "y": float(cy), "side": "L", "source": "vision"},
            {"name": "2", "x": float(x0 + w), "y": float(cy), "side": "R", "source": "vision"},
        ],
    )


def _make_res_v(eid: str, cx: int, cy: int, w: int = 18, h: int = 44) -> DetectedElement:
    x0, y0 = cx - w // 2, cy - h // 2
    return DetectedElement(
        id=eid,
        comp_type="res",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R90",
        ports=[
            {"name": "1", "x": float(cx), "y": float(y0), "side": "T", "source": "vision"},
            {"name": "2", "x": float(cx), "y": float(y0 + h), "side": "B", "source": "vision"},
        ],
    )


def _make_cap_v(eid: str, cx: int, cy: int, w: int = 26, h: int = 24) -> DetectedElement:
    x0, y0 = cx - w // 2, cy - h // 2
    return DetectedElement(
        id=eid,
        comp_type="cap",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R90",
        ports=[
            {"name": "1", "x": float(cx), "y": float(y0), "side": "T", "source": "vision"},
            {"name": "2", "x": float(cx), "y": float(y0 + h), "side": "B", "source": "vision"},
        ],
    )


def _draw_res_body(bin_img: np.ndarray, gray_img: np.ndarray, el: DetectedElement, t: int = 2) -> None:
    x0, y0, bw, bh = el.bbox
    cv2.rectangle(bin_img, (x0 + 3, y0 + 3), (x0 + bw - 3, y0 + bh - 3), 255, t)
    cv2.rectangle(gray_img, (x0 + 3, y0 + 3), (x0 + bw - 3, y0 + bh - 3), 20, t)


def _make_token(text: str, bbox: Tuple[int, int, int, int], role: str = "value", direction: str = "H") -> AnnotatedTextToken:
    x, y, w, h = bbox
    return AnnotatedTextToken(
        text=text,
        raw_text=text,
        cx=x + 0.5 * w,
        cy=y + 0.5 * h,
        bbox=bbox,
        score=0.95,
        role=role,
        direction=direction,
    )


def _pin_net(res: wire_schema.GraphTraceResult, comp_idx: int, side: str) -> Optional[str]:
    for t in res.comp_touches.get(comp_idx, []):
        if t.side == side:
            return t.net_name
    return None


def _all_comp_nets(res: wire_schema.GraphTraceResult, comp_idx: int) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for t in res.comp_touches.get(comp_idx, []):
        key = t.port_name or t.side or f"{round(t.x)},{round(t.y)}"
        out[key] = t.net_name
    return out


# ---------------------------------------------------------------------------
# 1. Schema identity, dispatch & WireCostField unit tests
# ---------------------------------------------------------------------------

def test_schema_identity_and_dispatch() -> None:
    """`wires.schema` dataclasses preserve exact identity with `backend.recognition.wires`,
    and `trace_pin_connectivity` dispatches directly to `wires.tracer`."""
    assert wire_schema.GraphTraceResult is wires_pkg.GraphTraceResult
    assert wire_schema.TraceSegment is wires_pkg.TraceSegment
    assert wire_schema.PinTouch is wires_pkg.PinTouch
    assert wire_schema.TracedJunction is wires_pkg.TracedJunction
    assert wire_schema.TracedCrossing is wires_pkg.TracedCrossing

    h, w = 220, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    r1 = _make_res_h("R1", 70, 110)
    r2 = _make_res_h("R2", 250, 110)
    _draw_res_body(nt, gray, r1)
    _draw_res_body(nt, gray, r2)
    _draw_wire(nt, gray, (92, 110), (228, 110), t=3)
    vg = _make_vg(h, w, stroke_w=3.0)

    res_default = trace_pin_connectivity(nt, vg, [r1, r2], gray=gray, promote_boundary_ports=False)
    assert res_default.repair_stats.get("active_cells", 0) > 0
    assert _pin_net(res_default, 0, "R") is not None
    assert _pin_net(res_default, 0, "R") == _pin_net(res_default, 1, "L")

    res_direct = trace_pin_connectivity_direct(
        nt, vg, [r1, r2], gray=gray, promote_boundary_ports=False
    )
    assert res_direct.repair_stats.get("active_cells", 0) > 0
    assert _pin_net(res_direct, 0, "R") == _pin_net(res_direct, 1, "L")


def test_analytical_cost_field_chroma_ocr_blocked_and_plugin_override() -> None:
    """Verify `build_analytical_wire_cost_field` costs and Stage-3 plug-in `cost_field` injection."""
    h, w = 240, 320
    stroke_w = 3.0
    stride = compute_lattice_stride(stroke_w)
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    bgr = np.full((h, w, 3), 255, dtype=np.uint8)

    # Strong black wire at y=60
    cv2.line(nt, (30, 60), (290, 60), 255, 3)
    cv2.line(gray, (30, 60), (290, 60), 15, 3)
    cv2.line(bgr, (30, 60), (290, 60), (15, 15, 15), 3)

    # Faint gray wire at y=110 (not in binary nt, neutral gray ~175 -> raw_dark ~0.55)
    cv2.line(gray, (40, 110), (260, 110), 175, 3)
    cv2.line(bgr, (40, 110), (260, 110), (175, 175, 175), 3)

    # Saturated red annotation line at y=155 (not in nt; MUST be chroma-stripped!)
    cv2.line(bgr, (40, 155), (260, 155), (20, 20, 235), 3)
    cv2.line(gray, (40, 155), (260, 155), 80, 3)

    # Erased OCR box at (130, 185, 50, 24)
    tok = _make_token("100p", (130, 185, 50, 24), role="value")

    # Blocked dotted region at (20, 210..220)
    dotted = np.zeros((h, w), dtype=np.uint8)
    dotted[210:220, 20:120] = 255

    # Component body mask at (220..260, 185..215)
    body = np.zeros((h, w), dtype=np.uint8)
    body[185:215, 220:260] = 255

    cf = build_analytical_wire_cost_field(
        nt,
        stroke_w=stroke_w,
        comp_elements=[],
        comp_body_mask=body,
        gray=gray,
        bgr=bgr,
        ocr_tokens=[tok],
        dotted_mask=dotted,
    )
    assert cf.stride == stride
    lh, lw = cf.shape

    # Strong wire cell: cost == 1.0, support == 1.0
    r_s, c_s = px_to_lat(160, 60, stride, lh, lw)
    assert cf.cost_h[r_s, c_s] == pytest.approx(1.0)
    assert cf.ink_support[r_s, c_s] == pytest.approx(1.0)

    # Faint neutral gray stroke: smooth ramp cost in (1.0, 8.5), support in [0.25, 0.95]
    r_f, c_f = px_to_lat(160, 110, stride, lh, lw)
    assert 1.0 < cf.cost_h[r_f, c_f] < 8.5
    assert 0.25 <= cf.ink_support[r_f, c_f] <= 0.95

    # Saturated red markup: chroma-stripped -> NOT conductive ink!
    r_r, c_r = px_to_lat(160, 155, stride, lh, lw)
    assert cf.ink_support[r_r, c_r] < 0.05
    assert cf.cost_h[r_r, c_r] > 50.0

    # Erased OCR box: axis-aligned bridge cost == 3.5
    r_o, c_o = px_to_lat(155, 197, stride, lh, lw)
    assert cf.text_mask_lat[r_o, c_o]
    assert cf.cost_h[r_o, c_o] == pytest.approx(3.5)
    assert cf.cost_v[r_o, c_o] == pytest.approx(3.5)

    # Blocked dotted region: cost >= 1e4
    r_d, c_d = px_to_lat(60, 215, stride, lh, lw)
    assert cf.cost_h[r_d, c_d] >= 1e4

    # Component interior body mask: cost >= 1e5
    r_b, c_b = px_to_lat(240, 200, stride, lh, lw)
    assert cf.comp_body_lat[r_b, c_b]
    assert cf.cost_h[r_b, c_b] >= 1e5

    # Verify plug-in `cost_field` injection works end-to-end (Stage 3 neural contract)
    r1 = _make_res_h("R1", 70, 110)
    r2 = _make_res_h("R2", 250, 110)
    nt2 = np.zeros((h, w), dtype=np.uint8)
    g2 = np.full((h, w), 255, dtype=np.uint8)
    _draw_res_body(nt2, g2, r1)
    _draw_res_body(nt2, g2, r2)
    vg2 = _make_vg(h, w, stroke_w=3.0)
    # Inject a custom synthetic WireCostField (simulating neural wire_field.onnx!)
    # with zero pixels in nt2 along the connecting corridor, only low cost in the cost field!
    ch = np.full((lh, lw), 1e4, dtype=np.float32)
    cv = np.full((lh, lw), 1e4, dtype=np.float32)
    cd = np.full((lh, lw), 1e4, dtype=np.float32)
    sup = np.zeros((lh, lw), dtype=np.float32)
    r_w0, c_w0 = px_to_lat(88, 110, stride, lh, lw)
    _, c_w1 = px_to_lat(232, 110, stride, lh, lw)
    ch[r_w0, c_w0 : c_w1 + 1] = 1.0
    cv[r_w0, c_w0 : c_w1 + 1] = 1.0
    sup[r_w0, c_w0 : c_w1 + 1] = 1.0
    custom_cf = WireCostField(
        cost_h=ch,
        cost_v=cv,
        cost_d=cd,
        p_junc=np.zeros((lh, lw), dtype=np.float32),
        p_cross=np.zeros((lh, lw), dtype=np.float32),
        ink_support=sup,
        text_mask_lat=np.zeros((lh, lw), dtype=np.bool_),
        comp_body_lat=np.zeros((lh, lw), dtype=np.bool_),
        origin_hw=(h, w),
        stride=stride,
    )
    res_plug = trace_pin_connectivity(
        nt2, vg2, [r1, r2], gray=g2, promote_boundary_ports=False, cost_field=custom_cf
    )
    assert _pin_net(res_plug, 0, "R") is not None
    assert _pin_net(res_plug, 0, "R") == _pin_net(res_plug, 1, "L")


# ---------------------------------------------------------------------------
# 2. OCR grazing L-corner (`470n` on `L3 <-> IC9`) & text-crossing (`100p`)
# ---------------------------------------------------------------------------

def test_l_corner_under_grazing_ocr_box_470n_stays_connected() -> None:
    """A solid 28px L-corner inside a grazing `470n` OCR box (L3 <-> IC9 failure mode
    short L-corner grazing an OCR box MUST connect cleanly."""
    h, w = 260, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Vertical inductor L3 on right, IC box on bottom-left (exact L3 <-> Q4.pin8 geometry!)
    l3 = DetectedElement(
        id="L3",
        comp_type="ind",
        bbox=(200, 70, 26, 70),
        cx=213.0,
        cy=105.0,
        rotation="R90",
        ports=[
            {"name": "1", "x": 200.0, "y": 80.0, "side": "L", "source": "vision"},
            {"name": "2", "x": 200.0, "y": 130.0, "side": "L", "source": "vision"},
        ],
    )
    ic9 = DetectedElement(
        id="IC9",
        comp_type="ic",
        bbox=(60, 150, 130, 80),
        cx=125.0,
        cy=190.0,
        rotation="R0",
        ports=[
            {"name": "8", "x": 172.0, "y": 150.0, "side": "T", "source": "vision"},
            {"name": "7", "x": 110.0, "y": 150.0, "side": "T", "source": "vision"},
        ],
    )
    _draw_res_body(nt, gray, l3)
    _draw_res_body(nt, gray, ic9)

    # Short 28px horizontal arm (200 -> 172 at y=80) turning 90 deg down (172, 80 -> 150)
    _draw_wire(nt, gray, (200, 80), (172, 80), t=3)
    _draw_wire(nt, gray, (172, 80), (172, 150), t=3)

    # Grazing vertical OCR token "470n" overlapping the 28px L-corner at (172, 80)
    tok_470n = _make_token("470n", (142, 42, 40, 88), role="value", direction="V")
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [l3, ic9], ocr_tokens=[tok_470n], gray=gray, promote_boundary_ports=False
    )
    l3_nets = _all_comp_nets(res, 0)
    ic_nets = _all_comp_nets(res, 1)
    assert l3_nets.get("1") is not None
    assert l3_nets.get("1") == ic_nets.get("8")


def test_wire_crossing_vertical_text_100p_connects_without_shorting_parallel_rails() -> None:
    """A horizontal wire erased inside a `100p` OCR box (with continuous dark wire in
    `orig_gray`) bridges cleanly across `100p`, while two unrelated parallel wires
    flanking a `100p` box with inter-character white gaps MUST NOT short."""
    h, w = 280, 360
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Top pair C21 <-> C22 connected by a wire passing straight through OCR box "100p"
    c21 = _make_cap_v("C21", 80, 90)
    c22 = _make_cap_v("C22", 260, 90)
    _draw_res_body(nt, gray, c21)
    _draw_res_body(nt, gray, c22)
    # Full continuous wire in orig_gray, but erased inside the OCR box (150..192) in no_text_bin!
    cv2.line(gray, (80, 78), (80, 56), 20, 3)
    cv2.line(gray, (80, 56), (260, 56), 20, 3)
    cv2.line(gray, (260, 56), (260, 78), 20, 3)
    cv2.line(nt, (80, 78), (80, 56), 255, 3)
    cv2.line(nt, (80, 56), (149, 56), 255, 3)
    cv2.line(nt, (193, 56), (260, 56), 255, 3)
    cv2.line(nt, (260, 56), (260, 78), 255, 3)
    tok_cross = _make_token("100p", (150, 36, 42, 40), role="value")

    # Bottom pair: TWO unrelated parallel horizontal rails (y=170 and y=220) flanking a
    # vertical "100p" OCR box (y=172..218) with white inter-character paper gaps in orig_gray!
    r_top_l = _make_res_h("RT1", 60, 170)
    r_top_r = _make_res_h("RT2", 290, 170)
    r_bot_l = _make_res_h("RB1", 60, 220)
    r_bot_r = _make_res_h("RB2", 290, 220)
    for el in (r_top_l, r_top_r, r_bot_l, r_bot_r):
        _draw_res_body(nt, gray, el)
    _draw_wire(nt, gray, (82, 170), (268, 170), t=3)
    _draw_wire(nt, gray, (82, 220), (268, 220), t=3)
    # Draw separated text glyph strokes inside (162..188, 176..214) in orig_gray only
    cv2.putText(gray, "100", (164, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 25, 1)
    tok_between = _make_token("100p", (158, 173, 36, 44), role="value")

    vg = _make_vg(h, w, stroke_w=3.0)
    res = trace_pin_connectivity_direct(
        nt,
        vg,
        [c21, c22, r_top_l, r_top_r, r_bot_l, r_bot_r],
        ocr_tokens=[tok_cross, tok_between],
        gray=gray,
        promote_boundary_ports=False,
    )

    # Positive: C21.T <-> C22.T connected through "100p"
    assert _pin_net(res, 0, "T") is not None
    assert _pin_net(res, 0, "T") == _pin_net(res, 1, "T")

    # Negative: parallel top & bottom rails connected horizontally, MUST NOT short vertically!
    n_top_l = _pin_net(res, 2, "R")
    n_top_r = _pin_net(res, 3, "L")
    n_bot_l = _pin_net(res, 4, "R")
    n_bot_r = _pin_net(res, 5, "L")
    assert n_top_l is not None and n_top_l == n_top_r
    assert n_bot_l is not None and n_bot_l == n_bot_r
    assert n_top_l != n_bot_l


# ---------------------------------------------------------------------------
# 3. Bare 4-way crossing vs 4-way solid-dot junction vs 3-way T-junction
# ---------------------------------------------------------------------------

def test_bare_4way_crossing_does_not_short_and_emits_traced_crossing() -> None:
    """Two perpendicular wires crossing WITHOUT a dot stay on separate H/V layers
    and emit a `TracedCrossing`, NEVER shorting the 4 pins together."""
    h, w = 260, 260
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    rl = _make_res_h("RL", 45, 130)
    rr = _make_res_h("RR", 215, 130)
    rt = _make_res_v("RT", 130, 45)
    rb = _make_res_v("RB", 130, 215)
    for el in (rl, rr, rt, rb):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (67, 130), (193, 130), t=3)
    _draw_wire(nt, gray, (130, 67), (130, 193), t=3)
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [rl, rr, rt, rb], gray=gray, promote_boundary_ports=False
    )
    n_l = _pin_net(res, 0, "R")
    n_r = _pin_net(res, 1, "L")
    n_t = _pin_net(res, 2, "B")
    n_b = _pin_net(res, 3, "T")

    assert n_l is not None and n_l == n_r
    assert n_t is not None and n_t == n_b
    assert n_l != n_t, "Bare 4-way crossing must NEVER short H and V wires!"
    assert any(abs(c.x - 130) <= 8 and abs(c.y - 130) <= 8 for c in res.traced_crossings)
    assert not any(abs(j.x - 130) <= 8 and abs(j.y - 130) <= 8 for j in res.traced_junctions)


def test_4way_dot_junction_unifies_all_four_pins_and_emits_traced_junction() -> None:
    """Two perpendicular wires crossing WITH a solid filled junction dot unify all 4 pins
    onto the same net and emit a `TracedJunction`."""
    h, w = 260, 260
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    rl = _make_res_h("RL", 45, 130)
    rr = _make_res_h("RR", 215, 130)
    rt = _make_res_v("RT", 130, 45)
    rb = _make_res_v("RB", 130, 215)
    for el in (rl, rr, rt, rb):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (67, 130), (193, 130), t=3)
    _draw_wire(nt, gray, (130, 67), (130, 193), t=3)
    # Solid filled schematic junction dot (radius 8px on 3px stroke: ~2.6x stroke width)
    cv2.circle(nt, (130, 130), 8, 255, -1)
    cv2.circle(gray, (130, 130), 8, 15, -1)
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [rl, rr, rt, rb], gray=gray, promote_boundary_ports=False
    )
    nets = {_pin_net(res, 0, "R"), _pin_net(res, 1, "L"), _pin_net(res, 2, "B"), _pin_net(res, 3, "T")}
    assert None not in nets
    assert len(nets) == 1, f"4-way dot junction must unify all 4 pins, got {nets}"
    assert any(abs(j.x - 130) <= 8 and abs(j.y - 130) <= 8 for j in res.traced_junctions)

    # Also verify a smaller dot (radius 7px on 3px wire) corroborated by YOLO junction prior
    nt_s = np.zeros((h, w), dtype=np.uint8)
    gray_s = np.full((h, w), 255, dtype=np.uint8)
    for el in (rl, rr, rt, rb):
        _draw_res_body(nt_s, gray_s, el)
    _draw_wire(nt_s, gray_s, (67, 130), (193, 130), t=3)
    _draw_wire(nt_s, gray_s, (130, 67), (130, 193), t=3)
    cv2.circle(nt_s, (130, 130), 7, 255, -1)
    cv2.circle(gray_s, (130, 130), 7, 15, -1)
    res_yolo = trace_pin_connectivity_direct(
        nt_s,
        vg,
        [rl, rr, rt, rb],
        gray=gray_s,
        yolo_junctions=[(130.0, 130.0, 0.90)],
        promote_boundary_ports=False,
    )
    nets_y = {
        _pin_net(res_yolo, 0, "R"),
        _pin_net(res_yolo, 1, "L"),
        _pin_net(res_yolo, 2, "B"),
        _pin_net(res_yolo, 3, "T"),
    }
    assert None not in nets_y and len(nets_y) == 1


def test_3way_t_junction_connects_all_three_pins() -> None:
    """A 3-way T-junction connects left, right, and bottom pins onto one net."""
    h, w = 240, 260
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    rl = _make_res_h("RL", 45, 90)
    rr = _make_res_h("RR", 215, 90)
    rb = _make_res_v("RB", 130, 190)
    for el in (rl, rr, rb):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (67, 90), (193, 90), t=3)
    _draw_wire(nt, gray, (130, 90), (130, 168), t=3)
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [rl, rr, rb], gray=gray, promote_boundary_ports=False
    )
    n_l = _pin_net(res, 0, "R")
    n_r = _pin_net(res, 1, "L")
    n_b = _pin_net(res, 2, "T")
    assert n_l is not None and n_l == n_r == n_b
    assert any(abs(j.x - 130) <= 10 and abs(j.y - 90) <= 10 for j in res.traced_junctions)


# ---------------------------------------------------------------------------
# 4. 45° transistor & 45° tilted diode bridge leads
# ---------------------------------------------------------------------------

def test_45deg_transistor_leads_and_tilted_diode_lead() -> None:
    """Diagonal 45° leads exiting a BJT rim and a tilted diode bridge arm trace cleanly
    onto distinct nets without shorting across component bodies."""
    h, w = 280, 420
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # NPN transistor centered at (130, 140) with 45° slanted collector/emitter exits
    q1 = DetectedElement(
        id="Q1",
        comp_type="npn",
        bbox=(95, 105, 70, 70),
        cx=130.0,
        cy=140.0,
        rotation="R0",
        ports=[
            {"name": "B", "x": 95.0, "y": 140.0, "side": "L", "source": "vision"},
            {"name": "C", "x": 154.0, "y": 106.0, "side": "T", "source": "vision"},
            {"name": "E", "x": 154.0, "y": 174.0, "side": "B", "source": "vision"},
        ],
    )
    rb = _make_res_h("RB", 35, 140)
    rc = _make_res_v("RC", 174, 42)
    re = _make_res_v("RE", 174, 238)
    for el in (rb, rc, re):
        _draw_res_body(nt, gray, el)
    # Draw BJT envelope circle
    cv2.circle(nt, (130, 140), 30, 255, 2)
    cv2.circle(gray, (130, 140), 30, 20, 2)
    # Base horizontal lead, 45° Collector lead (154,106 -> 174,86 -> 174,64), 45° Emitter lead
    _draw_wire(nt, gray, (57, 140), (95, 140), t=3)
    _draw_wire(nt, gray, (154, 106), (174, 86), t=3)
    _draw_wire(nt, gray, (174, 86), (174, 64), t=3)
    _draw_wire(nt, gray, (154, 174), (174, 194), t=3)
    _draw_wire(nt, gray, (174, 194), (174, 216), t=3)

    # 45° tilted diode bridge arm centered at (300, 140) connecting diagonally to RD at (360, 70)
    d1 = DetectedElement(
        id="D1",
        comp_type="diode",
        bbox=(282, 122, 36, 36),
        cx=300.0,
        cy=140.0,
        rotation="R45",
        ports=[
            {"name": "A", "x": 286.0, "y": 154.0, "side": "L", "source": "vision"},
            {"name": "K", "x": 314.0, "y": 126.0, "side": "R", "source": "vision"},
        ],
        annotations={"diagonal_bridge_diode": True},
    )
    rd = _make_res_v("RD", 350, 50)
    _draw_res_body(nt, gray, rd)
    # Draw diode triangle body inside bbox + 45° exit wire (314,126 -> 350,90 -> 350,72)
    cv2.line(nt, (290, 150), (310, 130), 255, 3)
    cv2.line(gray, (290, 150), (310, 130), 20, 3)
    _draw_wire(nt, gray, (314, 126), (350, 90), t=3)
    _draw_wire(nt, gray, (350, 90), (350, 72), t=3)

    vg = _make_vg(h, w, stroke_w=3.0)
    res = trace_pin_connectivity_direct(
        nt, vg, [q1, rb, rc, re, d1, rd], gray=gray, promote_boundary_ports=False
    )

    q_nets = _all_comp_nets(res, 0)
    assert q_nets.get("B") == _pin_net(res, 1, "R")
    assert q_nets.get("C") == _pin_net(res, 2, "B")
    assert q_nets.get("E") == _pin_net(res, 3, "T")
    assert len({q_nets.get("B"), q_nets.get("C"), q_nets.get("E")}) == 3

    d_nets = _all_comp_nets(res, 4)
    assert d_nets.get("K") is not None
    assert d_nets.get("K") == _pin_net(res, 5, "B")


# ---------------------------------------------------------------------------
# 5. Dotted/dashed enclosure isolation & perpendicular solid wire pass-through
# ---------------------------------------------------------------------------

def test_dotted_box_isolates_components_but_passes_solid_perpendicular_wire() -> None:
    """Two components near a dotted/dashed shield-can outline MUST NOT connect along
    the dashed outline, while a solid wire crossing perpendicularly through it MUST stay
    connected."""
    h, w = 280, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Vertical dashed shield-can divider at x=160 (dashes 10px, gaps 8px)
    for y in range(20, 260, 18):
        cv2.line(nt, (160, y), (160, min(259, y + 9)), 255, 3)
        cv2.line(gray, (160, y), (160, min(259, y + 9)), 20, 3)

    # Top pair (R1, R2) connected by a SOLID horizontal wire crossing straight through x=160
    r1 = _make_res_h("R1", 70, 80)
    r2 = _make_res_h("R2", 250, 80)
    # Bottom pair (R3, R4) sitting near the dashed line on y=195 with NO connecting wire
    r3 = _make_res_v("R3", 142, 165)
    r4 = _make_res_v("R4", 178, 225)
    for el in (r1, r2, r3, r4):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (92, 80), (228, 80), t=3)
    # Short stubs from R3.B and R4.T touching the dashed divider at x=160 (must stay isolated!)
    _draw_wire(nt, gray, (142, 187), (156, 187), t=3)
    _draw_wire(nt, gray, (164, 203), (178, 203), t=3)

    from training.datagen.synth.outline_teacher import detect_dotted_dashed_outlines

    dotted_res = detect_dotted_dashed_outlines(nt, stroke_w=3.0)
    assert len(dotted_res.tracks) >= 1, "Expected vertical dashed track to be detected"

    vg = _make_vg(h, w, stroke_w=3.0)
    res = trace_pin_connectivity_direct(
        nt,
        vg,
        [r1, r2, r3, r4],
        gray=gray,
        dotted_mask=dotted_res.mask,
        dotted_tracks=dotted_res.tracks,
        promote_boundary_ports=False,
    )

    # Solid perpendicular wire passes straight through dashed divider
    assert _pin_net(res, 0, "R") is not None
    assert _pin_net(res, 0, "R") == _pin_net(res, 1, "L")

    # Components touching opposite sides of the dashed divider MUST NOT connect!
    n_r3 = _pin_net(res, 2, "B")
    n_r4 = _pin_net(res, 3, "T")
    assert not (n_r3 is not None and n_r3 == n_r4)


# ---------------------------------------------------------------------------
# 6. Component body anti-self-short & full-sheet scale invariance
# ---------------------------------------------------------------------------

def test_component_body_never_self_shorts_and_scales_beyond_tile_size() -> None:
    """A 2-pin resistor never shorts across its own body, and a 2400x800 full-sheet-scale
    wire traces cleanly with zero tile-size assumptions and preserves `seam_margins_px`."""
    h, w = 800, 2400
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    r_left = _make_res_h("RL", 100, 300)
    r_mid = _make_res_h("RM", 1200, 300)
    r_right = _make_res_h("RR", 2260, 300)
    for el in (r_left, r_mid, r_right):
        _draw_res_body(nt, gray, el)

    # Two separate 1000px-long wires on opposite sides of RM (must NEVER self-short across RM!)
    _draw_wire(nt, gray, (122, 300), (1178, 300), t=3)
    _draw_wire(nt, gray, (1222, 300), (2238, 300), t=3)
    # Plus a wire exiting the right seam at y=550
    r_seam = _make_res_h("RS", 2260, 550)
    _draw_res_body(nt, gray, r_seam)
    _draw_wire(nt, gray, (2282, 550), (2399, 550), t=3)

    vg = _make_vg(h, w, stroke_w=3.0)
    t0 = time.perf_counter()
    res = trace_pin_connectivity_direct(
        nt,
        vg,
        [r_left, r_mid, r_right, r_seam],
        gray=gray,
        promote_boundary_ports=False,
        seam_margins_px=(0, 0, 120, 0),
    )
    dt_s = time.perf_counter() - t0
    assert dt_s < 2.0, f"Full-sheet-scale sparse trace took too long: {dt_s:.2f}s"

    n_a = _pin_net(res, 0, "R")
    n_mid_l = _pin_net(res, 1, "L")
    n_mid_r = _pin_net(res, 1, "R")
    n_b = _pin_net(res, 2, "L")
    assert n_a is not None and n_a == n_mid_l
    assert n_b is not None and n_b == n_mid_r
    assert n_a != n_b, "Two-pin resistor RM must NEVER short across its own body!"
    # Right seam wire preserved via seam_margins_px
    assert _pin_net(res, 3, "R") is not None


# ---------------------------------------------------------------------------
# 7. Real-tile end-to-end test: pioneer_tr_h02_ha1137_center.png
# ---------------------------------------------------------------------------

def _resolve_h02_tile() -> Optional[Path]:
    rel = Path("training/multi_brand_tiles/images/pioneer_tr_h02_ha1137_center.png")
    cands = [Path.cwd() / rel]
    env_root = os.environ.get("RETROSCHEM_DATA_ROOT")
    if env_root:
        cands.append(Path(env_root) / rel)
    cands.append(Path("/Users/vofitserov/CircutConverter") / rel)
    for c in cands:
        if c.exists():
            return c
    return None


def test_pioneer_h02_ha1137_center_end_to_end() -> None:
    """End-to-end real-tile verification on `pioneer_tr_h02_ha1137_center.png`:
    - `L3` (18uH) pin 1 and `Q4` (HA1137) top-right pin share the SAME non-GND net.
    - `C21` (100p) and `C22` (470n) connect on GND (`"0"`) across bare 4-way crossing
      without shorting `C21.1`/`C20.+`/`Q4.7` or `C22.+`/`Q4.8`!
    """
    tile_path = _resolve_h02_tile()
    if tile_path is None:
        pytest.skip("pioneer_tr_h02_ha1137_center.png not available in RETROSCHEM_DATA_ROOT")

    from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
    from backend.models import CVOptions
    from backend.netlist import extract_topology

    res = extract_schematic_from_gif(tile_path.read_bytes(), filename=tile_path.name, options=CVOptions())
    sch = res["schematic"]
    topo = extract_topology(sch)
    pin_nets = topo.component_pin_nets

    by_ref = {c.refdes: c for c in sch.components if c.refdes}
    assert "L3" in by_ref and "Q4" in by_ref and "C21" in by_ref and "C22" in by_ref

    l3_nets = pin_nets.get(by_ref["L3"].id, {})
    q4_nets = pin_nets.get(by_ref["Q4"].id, {})
    c21_nets = pin_nets.get(by_ref["C21"].id, {})
    c22_nets = pin_nets.get(by_ref["C22"].id, {})

    # 1. L3 pin 1 and Q4 top-right pin (pin 8 post-Stage0 or pin 9 pre-Stage0) share a non-GND net
    l3_p1 = l3_nets.get("1")
    l3_p2 = l3_nets.get("2")
    assert l3_p1 is not None and l3_p1 != "0", f"L3.1 should be wired on a signal net, got {l3_nets}"
    assert l3_p2 is not None and l3_p2 != "0", f"L3.2 should be wired on a signal net, got {l3_nets}"
    assert l3_p1 != l3_p2, f"L3 pins must not self-short: {l3_nets}"
    q4_vals = set(q4_nets.values())
    assert l3_p1 in q4_vals, f"L3.1 ({l3_p1}) must connect to Q4 (HA1137) {q4_nets}"
    assert l3_p2 in q4_vals, f"L3.2 ({l3_p2}) must connect to Q4 (HA1137) {q4_nets}"

    # 2. C21 & C22 share GND "0" on one side, and stay cleanly isolated from each other's hot side!
    assert "0" in set(c21_nets.values()), f"C21 bottom should connect to GND '0': {c21_nets}"
    assert "0" in set(c22_nets.values()), f"C22 neg should connect to GND '0': {c22_nets}"
    c21_hot = next((n for n in c21_nets.values() if n != "0"), None)
    c22_hot = next((n for n in c22_nets.values() if n != "0"), None)
    assert c21_hot is not None and c22_hot is not None
    assert c21_hot != c22_hot, f"C21 hot ({c21_hot}) and C22 hot ({c22_hot}) must NOT short across 100p or bare crossing!"


# ---------------------------------------------------------------------------
# 8. Phase A surgical polish regression tests (tight bridges, offset double-T,
#    L-corner pinch, tall-coil corner leads, boundary-grazed Pass 2b pinch)
# ---------------------------------------------------------------------------

def test_tight_pin_to_pin_direct_bridge_connects_without_phantom_third_pin() -> None:
    """Two closely abutted 2-pin parts (4 px gap smeared by `comp_body_lat`) connect
    cleanly via direct bridge without self-shorting or emitting a phantom 3rd pin."""
    h, w = 220, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # R1 right pin at x=122, R2 left pin at x=126 -> only 4 px gap!
    r1 = _make_res_h("R1", 100, 110)
    r2 = _make_res_h("R2", 148, 110)
    r_left = _make_res_h("RL", 30, 110)
    r_right = _make_res_h("RR", 240, 110)
    for el in (r1, r2, r_left, r_right):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (52, 110), (78, 110), t=3)
    _draw_wire(nt, gray, (122, 110), (126, 110), t=3)
    _draw_wire(nt, gray, (170, 110), (218, 110), t=3)
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [r1, r2, r_left, r_right], gray=gray, promote_boundary_ports=False
    )
    n_r1_l = _pin_net(res, 0, "L")
    n_r1_r = _pin_net(res, 0, "R")
    n_r2_l = _pin_net(res, 1, "L")
    n_r2_r = _pin_net(res, 1, "R")

    assert n_r1_r is not None and n_r1_r == n_r2_l, f"4px abutted pins must bridge: {n_r1_r} vs {n_r2_l}"
    assert n_r1_l != n_r1_r and n_r2_l != n_r2_r, "Direct bridge must never self-short 2-pin parts"
    # R2 must only have touches on its two true nets (no phantom 3rd rim net!)
    r2_nets = {t.net_name for t in res.comp_touches.get(1, [])}
    assert r2_nets == {n_r2_l, n_r2_r}, f"Unexpected phantom touch on 2-pin R2: {r2_nets}"


def test_offset_double_t_junction_does_not_stamp_false_bare_crossing() -> None:
    """Two offset T-junctions on a horizontal bus (upper vertical arm offset 10 px from
    lower vertical arm -> zero shared vertical track) must NOT be stamped as an insulated
    bare 4-way crossing; all 4 pins unify onto one net."""
    h, w = 260, 280
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    rl = _make_res_h("RL", 40, 130)
    rr = _make_res_h("RR", 240, 130)
    rt = _make_res_v("RT", 132, 42)   # Upper arm at x=132
    rb = _make_res_v("RB", 142, 218)  # Lower arm offset 10 px right at x=142
    for el in (rl, rr, rt, rb):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (62, 130), (218, 130), t=4)
    _draw_wire(nt, gray, (132, 64), (132, 130), t=4)
    _draw_wire(nt, gray, (142, 130), (142, 196), t=4)
    vg = _make_vg(h, w, stroke_w=4.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [rl, rr, rt, rb], gray=gray, promote_boundary_ports=False
    )
    nets = {_pin_net(res, 0, "R"), _pin_net(res, 1, "L"), _pin_net(res, 2, "B"), _pin_net(res, 3, "T")}
    assert None not in nets and len(nets) == 1, f"Offset double-T must unify onto one net, got {nets}"


def test_l_corner_anti_alias_pinch_passes_while_parallel_rails_stay_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Analytical Stage-1 seam guard: a 1 px anti-alias gray seam right at a 90-degree
    L-corner connects cleanly, whereas two parallel 2px wires separated by a 3 px white
    gap stay strictly isolated."""
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")
    h, w = 240, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Top L-wire: R1(L) -> horizontal to x=160 -> vertical down to R2(T), with a 1px faint corner pixel
    r1 = _make_res_h("R1", 55, 70)
    r2 = _make_res_v("R2", 160, 170)
    # Parallel wire pair on right side separated by a 3px pure-white gap (y=70 vs y=75),
    # with staggered vertical risers so there is no collinear vertical fade gap
    r3 = _make_res_v("R3", 210, 35)
    r4 = _make_res_v("R4", 295, 35)
    r5 = _make_res_v("R5", 232, 125)
    r6 = _make_res_v("R6", 275, 125)
    for el in (r1, r2, r3, r4, r5, r6):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (77, 70), (159, 70), t=3)
    _draw_wire(nt, gray, (160, 71), (160, 148), t=3)
    # 1px anti-alias gray pinch right at corner (160, 70) (not black in binary, soft ink in gray)
    nt[69:72, 159:162] = 0
    gray[69:72, 159:162] = 155
    nt[70, 159] = 255
    nt[71, 160] = 255

    # Two parallel 2px wires at y=70 and y=75 (3px white gap between y=71 and y=74)
    _draw_wire(nt, gray, (210, 57), (210, 70), t=2)
    _draw_wire(nt, gray, (210, 70), (295, 70), t=2)
    _draw_wire(nt, gray, (295, 57), (295, 70), t=2)
    _draw_wire(nt, gray, (232, 75), (232, 103), t=2)
    _draw_wire(nt, gray, (232, 75), (275, 75), t=2)
    _draw_wire(nt, gray, (275, 75), (275, 103), t=2)
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [r1, r2, r3, r4, r5, r6], gray=gray, promote_boundary_ports=False
    )
    assert _pin_net(res, 0, "R") is not None and _pin_net(res, 0, "R") == _pin_net(res, 1, "T")
    n_top = _pin_net(res, 2, "B")
    n_bot = _pin_net(res, 4, "T")
    assert n_top is not None and n_top == _pin_net(res, 3, "B")
    assert n_bot is not None and n_bot == _pin_net(res, 5, "T")
    assert n_top != n_bot, "Parallel wires with white gap must NEVER short"


def test_tall_coil_corner_horizontal_lead_seeds_via_cardinal_rim_step() -> None:
    """A tall vertical coil whose top-left corner has a horizontal lead exiting left
    connects cleanly to an external terminal port via cardinal bbox-normal rim stepping."""
    h, w = 1100, 1100  # forces stride=4 (`comp_body_lat` smears 1..3px outside rim)
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    coil = DetectedElement(
        id="L1",
        comp_type="ind",
        bbox=(600, 300, 80, 320),
        cx=640.0,
        cy=460.0,
        rotation="R0",
        ports=[],  # rely on rim walk like multi-winding balun inductor
    )
    ep_top = DetectedElement(
        id="EP1",
        comp_type="ext_port",
        bbox=(420, 298, 28, 28),
        cx=434.0,
        cy=312.0,
        rotation="R0",
        ports=[{"name": "1", "x": 434.0, "y": 312.0, "side": "C", "source": "vision"}],
    )
    ep_bot = DetectedElement(
        id="EP2",
        comp_type="ext_port",
        bbox=(420, 594, 28, 28),
        cx=434.0,
        cy=608.0,
        rotation="R0",
        ports=[{"name": "1", "x": 434.0, "y": 608.0, "side": "C", "source": "vision"}],
    )
    # Draw coil body & two horizontal corner leads exiting left at y=312 and y=608
    cv2.rectangle(nt, (600, 300), (680, 620), 255, 3)
    cv2.rectangle(gray, (600, 300), (680, 620), 20, 3)
    cv2.circle(nt, (434, 312), 12, 255, 3)
    cv2.circle(gray, (434, 312), 12, 20, 3)
    cv2.circle(nt, (434, 608), 12, 255, 3)
    cv2.circle(gray, (434, 608), 12, 20, 3)
    _draw_wire(nt, gray, (446, 312), (600, 312), t=4)
    _draw_wire(nt, gray, (446, 608), (600, 608), t=4)

    vg = _make_vg(h, w, stroke_w=4.0)
    res = trace_pin_connectivity_direct(
        nt, vg, [coil, ep_top, ep_bot], gray=gray, promote_boundary_ports=False
    )
    n_ep1 = res.comp_touches.get(1, [None])[0]
    n_ep2 = res.comp_touches.get(2, [None])[0]
    coil_nets = {t.net_name for t in res.comp_touches.get(0, [])}
    assert n_ep1 is not None and n_ep1.net_name in coil_nets
    assert n_ep2 is not None and n_ep2.net_name in coil_nets
    assert n_ep1.net_name != n_ep2.net_name


def test_boundary_grazed_sloped_opamp_rim_pinch_bridges_via_pass2b() -> None:
    """When stride=4 block-max `comp_body_lat` pinches a solid wire hugging a sloped
    op-amp boundary between two orthogonally adjacent active cells, Pass 2b verifies exact
    pixel-level 8-connectivity strictly outside `comp_owner` and bridges the net cleanly."""
    h, w = 1040, 1040  # forces stride=4
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Op-amp body rectangle whose bottom-right corner sits at (481, 821) — inside stride=4
    # cell (205, 120) = x[480..483], y[820..823], leaving pixels (482..483, 820..823) &
    # (480..483, 822..823) OUTSIDE comp_owner!
    op = DetectedElement(
        id="U1",
        comp_type="opamp",
        bbox=(300, 680, 181, 141),  # x in [300..481), y in [680..821)
        cx=390.0,
        cy=750.0,
        rotation="R0",
        ports=[{"name": "pin7", "x": 476.0, "y": 821.0, "side": "B", "source": "vision"}],
    )
    c_bot = _make_res_v("C222", 476, 910)
    r_right = _make_res_h("R216", 620, 822)
    cv2.rectangle(nt, (300, 680), (481, 821), 255, 3)
    cv2.rectangle(gray, (300, 680), (481, 821), 20, 3)
    _draw_res_body(nt, gray, c_bot)
    _draw_res_body(nt, gray, r_right)

    # Wire hugs exterior of corner (481, 821): vertical down from (476, 822) to C222,
    # and horizontal right along y=822 from x=476 to R216 (strictly outside bbox y<821!)
    _draw_wire(nt, gray, (476, 822), (476, 888), t=4)
    _draw_wire(nt, gray, (476, 822), (598, 822), t=4)

    vg = _make_vg(h, w, stroke_w=4.0)
    res = trace_pin_connectivity_direct(
        nt, vg, [op, c_bot, r_right], gray=gray, promote_boundary_ports=False
    )
    n_c = _pin_net(res, 1, "T")
    n_r = _pin_net(res, 2, "L")
    assert n_c is not None and n_c == n_r, f"Pass 2b must bridge boundary-grazed pinch: {n_c} vs {n_r}"


# ---------------------------------------------------------------------------
# 9. Pioneer SX-550 regression tests (collinear terminal-post board divider,
#    GND top-bar bare-crossing guard, and fat 3-way T-junction dot)
# ---------------------------------------------------------------------------

def test_collinear_terminal_posts_on_dash_dot_divider_never_short() -> None:
    """Two hollow `terminal_post` circles sitting directly on a confirmed vertical
    dash-dot board divider (e.g. Pioneer SX-550 PIN_30 & PIN_1) MUST stay on distinct
    nets even when an unmasked collinear dash connects their outer rims."""
    h, w = 420, 420
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    ep1 = DetectedElement(
        id="EP30",
        comp_type="ext_port",
        bbox=(90, 40, 20, 20),
        cx=100.0,
        cy=50.0,
        rotation="R0",
        ports=[{"name": "1", "x": 100.0, "y": 50.0, "side": "C", "source": "vision"}],
        annotations={"port_kind": "terminal_post"},
    )
    ep2 = DetectedElement(
        id="EP1",
        comp_type="ext_port",
        bbox=(90, 90, 20, 20),
        cx=100.0,
        cy=100.0,
        rotation="R0",
        ports=[{"name": "1", "x": 100.0, "y": 100.0, "side": "C", "source": "vision"}],
        annotations={"port_kind": "terminal_post"},
    )
    r_top = _make_res_h("RT", 280, 50)
    r_bot = _make_res_h("RB", 280, 100)
    _draw_res_body(nt, gray, r_top)
    _draw_res_body(nt, gray, r_bot)

    # Draw hollow circles for both terminal posts and horizontal signal wires to RT / RB
    cv2.circle(nt, (100, 50), 9, 255, 3)
    cv2.circle(gray, (100, 50), 9, 20, 3)
    cv2.circle(nt, (100, 100), 9, 255, 3)
    cv2.circle(gray, (100, 100), 9, 20, 3)
    _draw_wire(nt, gray, (109, 50), (258, 50), t=3)
    _draw_wire(nt, gray, (109, 100), (258, 100), t=3)

    # Unmasked vertical board-divider dash directly between EP30 (y=59) and EP1 (y=91),
    # plus the actual vertical dash-dot board divider above EP30 and below EP1 so both
    # 6-channel neural `wire_field.onnx` and legacy track-extension heuristics see a real divider!
    _draw_wire(nt, gray, (100, 8), (100, 39), t=6)
    _draw_wire(nt, gray, (100, 60), (100, 90), t=6)
    y_cur = 112
    while y_cur < 385:
        _draw_wire(nt, gray, (100, y_cur), (100, min(390, y_cur + 48)), t=6)
        y_dot = y_cur + 58
        if y_dot < 385:
            _draw_wire(nt, gray, (100, y_dot), (100, y_dot + 8), t=6)
        y_cur += 76
    # Confirmed vertical dash-dot track below EP1 (y=112..390)
    dotted_tracks = [("V", 100.0, 112.0, 390.0)]
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt,
        vg,
        [ep1, ep2, r_top, r_bot],
        gray=gray,
        dotted_tracks=dotted_tracks,
        promote_boundary_ports=False,
    )
    n_ep1 = res.comp_touches[0][0].net_name if res.comp_touches.get(0) else None
    n_ep2 = res.comp_touches[1][0].net_name if res.comp_touches.get(1) else None
    n_rt = _pin_net(res, 2, "L")
    n_rb = _pin_net(res, 3, "L")
    assert n_ep1 is not None and n_ep1 == n_rt
    assert n_ep2 is not None and n_ep2 == n_rb
    assert n_ep1 != n_ep2, f"Collinear terminal posts on dash-dot divider must NOT short: {n_ep1} == {n_ep2}"


def test_gnd_horizontal_top_bar_not_blocked_by_spurious_bare_crossing() -> None:
    """A GND symbol whose horizontal top bar sits 1-2 px above `comp_body_mask` (with
    hatch ticks below) MUST NOT be stamped as a bare 4-way crossing; the incoming wire
    connects cleanly onto GND net `'0'`."""
    h, w = 260, 260
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    r_top = _make_res_v("R1", 130, 55)
    _draw_res_body(nt, gray, r_top)
    # Incoming vertical wire down to GND top bar at y=160
    _draw_wire(nt, gray, (130, 77), (130, 160), t=5)
    # GND top horizontal bar + 3 hatch strokes below
    _draw_wire(nt, gray, (112, 160), (148, 160), t=3)
    for dx in (-10, 0, 10):
        _draw_wire(nt, gray, (130 + dx, 161), (124 + dx, 174), t=2)

    gnd = DetectedElement(
        id="G1",
        comp_type="gnd",
        bbox=(112, 162, 36, 16),
        cx=130.0,
        cy=170.0,
        rotation="R0",
        ports=[{"name": "gnd", "x": 130.0, "y": 160.0, "side": "T", "source": "vision"}],
    )
    vg = _make_vg(h, w, stroke_w=3.0)

    res = trace_pin_connectivity_direct(
        nt, vg, [r_top, gnd], gray=gray, promote_boundary_ports=False
    )
    assert _pin_net(res, 0, "B") == "0", f"R1 bottom pin must connect to GND '0', got {_pin_net(res, 0, 'B')}"


def test_fat_3way_t_junction_dot_does_not_become_bare_crossing() -> None:
    """A fat circular 3-way T-junction dot (`r_peak >= 6 px` on a 3 px wire, with zero
    wire on the 4th side — Pioneer SX-550 C8 right pin) MUST connect all 3 arms cleanly
    without stamping a bogus 4-way `bare_img` crossing."""
    h, w = 260, 260
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)

    r_top = _make_res_v("RT", 160, 50)
    r_bot = _make_res_v("RB", 160, 210)
    r_left = _make_res_h("C8", 90, 130)
    for el in (r_top, r_bot, r_left):
        _draw_res_body(nt, gray, el)

    _draw_wire(nt, gray, (160, 72), (160, 188), t=3)
    _draw_wire(nt, gray, (112, 130), (160, 130), t=3)
    # Fat 15px diameter junction dot shifted 2px right of vertical wire center (like C8 dot)
    cv2.circle(nt, (162, 131), 8, 255, -1)
    cv2.circle(gray, (162, 131), 8, 15, -1)

    vg = _make_vg(h, w, stroke_w=2.6)
    res = trace_pin_connectivity_direct(
        nt, vg, [r_top, r_bot, r_left], gray=gray, promote_boundary_ports=False
    )
    nets = {_pin_net(res, 0, "B"), _pin_net(res, 1, "T"), _pin_net(res, 2, "R")}
    assert None not in nets and len(nets) == 1, f"Fat 3-way T-junction dot must connect all 3 arms, got {nets}"
    assert not any(abs(c.x - 160) < 15 and abs(c.y - 130) < 15 for c in res.traced_crossings)


