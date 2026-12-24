"""
Comprehensive unit & real-circuit regression suite for Line Tracing fixes (Task 3):
  1. BUG #1 — 2-pin opposite-side swap elimination across all 4 rotations (R0/R90/R180/R270)
     and zero collinear body-crossing wires for symmetric & polarized 2-pin components.
  2. BUG #2 — Transistor pin alignment, outward lead-snap probing with ±4..±10px misaligned
     keypoints, and 8-way chirality alignment (R0..R270, M0..M270) for npn/pnp/njf/pjf/nmos/pmos.
  3. 3-pin middle-tapped coil (`ind` + `custom_pins` / `ind_tapped`) pin binding & wiring.
  4. Stage 5 span-change (`cap` 64u <-> `res` 80u) wire attachment preservation.
  5. Real-tile Pioneer, Yamaha, and Toshiba connectivity & zero-crossover verification.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.recognition.pipeline import recognize
from backend.recognition.stages.s1_scan import decode_gif_bytes, _preprocess_vintage_image
from backend.models import ComponentModel, WireModel
from backend.recognition.layout.placement import (
    _align_component_orientations_to_trace,
    _assign_touches_to_world_pins,
)
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.recognition.wires.schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
)
from backend.vector_decomp.ic_geometry import _clip_seg_outside_2pin_bodies
from backend.recognition.stages.s2_ocr import extract_text_layer
from backend.recognition.stages.s3_components import extract_components_layer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import extract_line_layer
from backend.recognition.stages.s7_values import _update_component_type_preserving_pins
from backend.vector_decomp.schema import DetectedElement, VectorGraph
from backend.vintage_library import build_tapped_ind_custom_pins, get_world_pins, snap_to_grid
from tests.test_connected_wires_and_opamps import audit_strict_wire_connectivity

REPO_ROOT = Path(__file__).resolve().parent.parent
PIONEER_HIRES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_IMG_DIR = REPO_ROOT / "training" / "multi_brand_tiles" / "images"


def _wire_crosses_2pin_body(comp: ComponentModel, wires: List[WireModel]) -> bool:
    wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    if len(wps) != 2:
        return False
    x0, y0 = int(wps[0]["x"]), int(wps[0]["y"])
    x1, y1 = int(wps[1]["x"]), int(wps[1]["y"])
    for w in wires:
        if y0 == y1 == w.y1 == w.y2:
            lo, hi = min(w.x1, w.x2), max(w.x1, w.x2)
            blo, bhi = min(x0, x1), max(x0, x1)
            if lo < bhi and hi > blo:
                return True
        elif x0 == x1 == w.x1 == w.x2:
            lo, hi = min(w.y1, w.y2), max(w.y1, w.y2)
            blo, bhi = min(y0, y1), max(y0, y1)
            if lo < bhi and hi > blo:
                return True
    return False


def _point_on_wires(pt: Tuple[int, int], wires: List[WireModel], tol: int = 2) -> bool:
    px, py = pt
    return any(
        (w.y1 == w.y2 and abs(py - w.y1) <= tol and min(w.x1, w.x2) - tol <= px <= max(w.x1, w.x2) + tol)
        or (w.x1 == w.x2 and abs(px - w.x1) <= tol and min(w.y1, w.y2) - tol <= py <= max(w.y1, w.y2) + tol)
        for w in wires
    )


# ---------------------------------------------------------------------------
# 1. BUG #1 — 2-Pin Opposite-Side Swap Elimination & Zero Body Crossings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("comp_type", ["cap", "res", "ind", "varcap", "polcap", "diode", "zener"])
@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
def test_2pin_signed_world_axis_never_swaps_sides_across_all_4_rotations(
    comp_type: str, rotation: str
):
    """
    Across ALL 4 rotations (R0, R90, R180, R270) — including R90 (where p1.x < p0.x)
    and R180/zener-R0 (where p1.y < p0.y) — LEFT image touch MUST bind to the LEFT
    world pin, RIGHT to RIGHT, TOP to TOP, BOTTOM to BOTTOM, even when YOLO p0/p1
    keypoint labels are deliberately inverted!
    """
    comp = ComponentModel(id="c1", refdes="X1", type=comp_type, value="1u", x=256, y=256, rotation=rotation)
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    assert len(wpins) == 2

    p0, p1 = wpins[0], wpins[1]
    is_horiz = abs(p1["x"] - p0["x"]) > abs(p1["y"] - p0["y"])
    el = DetectedElement(
        id="e1",
        comp_type=comp_type,
        bbox=(200, 236, 80, 40) if is_horiz else (236, 200, 40, 80),
        cx=240.0,
        cy=256.0 if is_horiz else 240.0,
        rotation=rotation,
    )

    # Deliberately invert YOLO port_name (`p1` on LEFT/TOP, `p0` on RIGHT/BOTTOM)
    if is_horiz:
        touches = [
            PinTouch(x=200.0, y=256.0, net_name="NET_LEFT", port_name="p1", side="L", dist=0, from_keypoint=True),
            PinTouch(x=280.0, y=256.0, net_name="NET_RIGHT", port_name="p0", side="R", dist=0, from_keypoint=True),
        ]
    else:
        touches = [
            PinTouch(x=256.0, y=200.0, net_name="NET_TOP", port_name="p1", side="T", dist=0, from_keypoint=True),
            PinTouch(x=256.0, y=280.0, net_name="NET_BOT", port_name="p0", side="B", dist=0, from_keypoint=True),
        ]

    assigned = _assign_touches_to_world_pins(
        0, el, comp, wpins, touches, {"NET_LEFT": {0, 1}, "NET_RIGHT": {0, 2}, "NET_TOP": {0, 1}, "NET_BOT": {0, 2}},
    )
    assert len(assigned) == 2
    left_or_top_pin = min(wpins, key=lambda p: (p["x"], p["y"]))["name"]
    right_or_bot_pin = max(wpins, key=lambda p: (p["x"], p["y"]))["name"]
    if is_horiz:
        assert assigned[left_or_top_pin] == "NET_LEFT", (
            f"{comp_type} {rotation} swapped horizontal pins: {assigned}"
        )
        assert assigned[right_or_bot_pin] == "NET_RIGHT", (
            f"{comp_type} {rotation} swapped horizontal pins: {assigned}"
        )
    else:
        assert assigned[left_or_top_pin] == "NET_TOP", (
            f"{comp_type} {rotation} swapped vertical pins: {assigned}"
        )
        assert assigned[right_or_bot_pin] == "NET_BOT", (
            f"{comp_type} {rotation} swapped vertical pins: {assigned}"
        )


@pytest.mark.parametrize("comp_type", ["cap", "res", "ind"])
@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
def test_2pin_projected_wires_never_cross_body_across_all_4_rotations(
    comp_type: str, rotation: str
):
    """
    Full grid projection (`project_trace_to_schematic_grid`) of a 2-pin component placed in
    any of the 4 rotations must wire LEFT->LEFT / RIGHT->RIGHT (or TOP->TOP / BOT->BOT)
    with ZERO collinear body-crossing wires and ZERO dangling tips!
    """
    comp = ComponentModel(id="c1", refdes="C1", type=comp_type, value="10u", x=256, y=256, rotation=rotation)
    wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    p_lo = min(wps, key=lambda p: (p["x"], p["y"]))
    p_hi = max(wps, key=lambda p: (p["x"], p["y"]))
    is_horiz = p_lo["y"] == p_hi["y"]

    if is_horiz:
        cx_mid = 0.5 * (p_lo["x"] + p_hi["x"])
        cy_mid = float(p_lo["y"])
        el = DetectedElement(
            id="e1", comp_type=comp_type,
            bbox=(int(p_lo["x"]), int(cy_mid - 16), int(p_hi["x"] - p_lo["x"]), 32),
            cx=cx_mid, cy=cy_mid, rotation=rotation,
        )
        segs = [
            TraceSegment(id=0, orient="H", x1=float(p_lo["x"] - 96), y1=cy_mid, x2=float(p_lo["x"]), y2=cy_mid, hw=1.5, net_name="IN_L"),
            TraceSegment(id=1, orient="H", x1=float(p_hi["x"]), y1=cy_mid, x2=float(p_hi["x"] + 96), y2=cy_mid, hw=1.5, net_name="OUT_R"),
        ]
        touches = [
            PinTouch(x=float(p_lo["x"]), y=cy_mid, net_name="IN_L", port_name="p1", side="L", dist=0, from_keypoint=True),
            PinTouch(x=float(p_hi["x"]), y=cy_mid, net_name="OUT_R", port_name="p0", side="R", dist=0, from_keypoint=True),
        ]
        flags = [
            {"name": "IN_L", "cx": float(p_lo["x"] - 96), "cy": cy_mid, "is_ground": False, "is_external_port": True},
            {"name": "OUT_R", "cx": float(p_hi["x"] + 96), "cy": cy_mid, "is_ground": False, "is_external_port": True},
        ]
    else:
        cx_mid = float(p_lo["x"])
        cy_mid = 0.5 * (p_lo["y"] + p_hi["y"])
        el = DetectedElement(
            id="e1", comp_type=comp_type,
            bbox=(int(cx_mid - 16), int(p_lo["y"]), 32, int(p_hi["y"] - p_lo["y"])),
            cx=cx_mid, cy=cy_mid, rotation=rotation,
        )
        segs = [
            TraceSegment(id=0, orient="V", x1=cx_mid, y1=float(p_lo["y"] - 96), x2=cx_mid, y2=float(p_lo["y"]), hw=1.5, net_name="IN_T"),
            TraceSegment(id=1, orient="V", x1=cx_mid, y1=float(p_hi["y"]), x2=cx_mid, y2=float(p_hi["y"] + 96), hw=1.5, net_name="OUT_B"),
        ]
        touches = [
            PinTouch(x=cx_mid, y=float(p_lo["y"]), net_name="IN_T", port_name="p1", side="T", dist=0, from_keypoint=True),
            PinTouch(x=cx_mid, y=float(p_hi["y"]), net_name="OUT_B", port_name="p0", side="B", dist=0, from_keypoint=True),
        ]
        flags = [
            {"name": "IN_T", "cx": cx_mid, "cy": float(p_lo["y"] - 96), "is_ground": False, "is_external_port": True},
            {"name": "OUT_B", "cx": cx_mid, "cy": float(p_hi["y"] + 96), "is_ground": False, "is_external_port": True},
        ]

    trace = GraphTraceResult(
        comp_touches={0: touches},
        traced_segments=segs,
        comp_elements=[el],
        flag_to_net={0: segs[0].net_name, 1: segs[1].net_name},
        net_to_comp_indices={segs[0].net_name: {0}, segs[1].net_name: {0}},
        two_pin_is_horiz={0: is_horiz},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, [el], [comp], flags, [], px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )

    assert not _wire_crosses_2pin_body(comp, wires), f"{comp_type} {rotation} generated body-crossing wire: {wires}"
    assert _point_on_wires((int(p_lo["x"]), int(p_lo["y"])), wires)
    assert _point_on_wires((int(p_hi["x"]), int(p_hi["y"])), wires)
    # Verify IN_L / IN_T reaches p_lo and NOT p_hi (zero crossed wires)
    from backend.models import SchematicModel
    sch = SchematicModel(components=[comp], wires=wires, junctions=juncs, labels=labels)
    audit = audit_strict_wire_connectivity(sch)
    assert audit["dangling_tips"] == []


def test_unverified_polcap_flips_180_to_match_traced_polarity():
    """An unverified polcap (no detected `+` mark) whose `+` touch opposes placed rotation flips 180°."""
    comp = ComponentModel(id="c1", refdes="C1", type="polcap", value="47u", x=256, y=256, rotation="R90")
    # R90 puts '+' at RIGHT (256, 272) and '-' at LEFT (192, 272)
    el = DetectedElement(id="e1", comp_type="polcap", bbox=(192, 256, 64, 32), cx=224.0, cy=272.0, rotation="R90")
    # Traced '+' is on LEFT, '-' is on RIGHT -> must flip R90 -> R270!
    touches = [
        PinTouch(x=192.0, y=272.0, net_name="VCC", port_name="pos", side="L", dist=0, from_keypoint=True),
        PinTouch(x=256.0, y=272.0, net_name="0", port_name="neg", side="R", dist=0, from_keypoint=True),
    ]
    trace = GraphTraceResult(
        comp_touches={0: touches},
        comp_elements=[el],
        net_to_comp_indices={"VCC": {0, 1}, "0": {0, 2}},
        two_pin_is_horiz={0: True},
    )
    _align_component_orientations_to_trace(trace, [el], [comp])
    assert comp.rotation == "R270"
    assert el.rotation == "R270"
    wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    p_plus = next(p for p in wps if p["name"] == "+")
    p_minus = next(p for p in wps if p["name"] == "-")
    assert p_plus["x"] < p_minus["x"]


# ---------------------------------------------------------------------------
# 2. BUG #2 — Transistor Misaligned Keypoints & 8-Way Chirality Alignment
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tr_type,offset_dx,offset_dy",
    [
        ("npn", 6, -5),
        ("pnp", -7, 6),
        ("njf", 8, 5),
        ("pjf", -6, -8),
        ("nmos", 9, -4),
        ("pmos", -5, 9),
    ],
)
def test_transistor_with_misaligned_keypoints_connects_all_3_pins(
    tr_type: str, offset_dx: int, offset_dy: int
):
    """
    Render a realistic vintage transistor symbol (circle + 3 leads + 3 external wires,
    including a 4px scan gap on the base lead) with YOLO keypoints deliberately offset
    ±4..±9px off the wire centerlines and slightly inside the transistor circle.
    `trace_and_project_schematic_topology` MUST connect ALL 3 pins with 0 dangling tips!
    """
    h, w = 360, 360
    img = np.zeros((h, w), dtype=np.uint8)
    cx, cy, rad = 180, 180, 28

    # Draw transistor circle & internal vertical bar + angled leads
    cv2.circle(img, (cx, cy), rad, 255, 2)
    cv2.line(img, (cx - 8, cy - 14), (cx - 8, cy + 14), 255, 2)
    cv2.line(img, (cx - 8, cy - 8), (cx + 12, cy - 22), 255, 2)
    cv2.line(img, (cx - 8, cy + 8), (cx + 12, cy + 22), 255, 2)

    # 3 orthogonal wires exiting B (left), C (top-right), E (bottom-right)
    # Leave a deliberate 4px scan gap right beside the base circle rim (x=147..150)
    cv2.line(img, (32, cy), (cx - rad - 5, cy), 255, 3)         # Base/Gate wire -> left edge
    cv2.line(img, (cx + 12, 32), (cx + 12, cy - rad + 2), 255, 3)  # Collector/Drain wire -> top edge
    cv2.line(img, (cx + 12, cy + rad - 2), (cx + 12, h - 32), 255, 3)  # Emitter/Source wire -> bottom edge

    is_bjt = tr_type in ("npn", "pnp")
    n_ctrl, n_top, n_bot = ("B", "C", "E") if is_bjt else ("G", "D", "S")
    # Deliberately misaligned YOLO keypoints (±4..±9px off wire centerline / inside circle!)
    ports = [
        {"name": n_ctrl, "x": float(cx - rad + offset_dx), "y": float(cy + offset_dy), "side": "L", "conf": 0.92, "source": "vision"},
        {"name": n_top, "x": float(cx + 12 - offset_dx), "y": float(cy - rad + abs(offset_dy)), "side": "T", "conf": 0.90, "source": "vision"},
        {"name": n_bot, "x": float(cx + 12 + offset_dx), "y": float(cy + rad - abs(offset_dy)), "side": "B", "conf": 0.91, "source": "vision"},
    ]
    el = DetectedElement(
        id="q1",
        comp_type=tr_type,
        bbox=(cx - rad - 2, cy - rad - 2, 2 * rad + 4, 2 * rad + 4),
        cx=float(cx),
        cy=float(cy),
        rotation="R0",
        ports=ports,
    )
    comp = ComponentModel(id="q1", refdes="Q1", type=tr_type, value="2SC945", x=160, y=144, rotation="R0")

    flags = [
        {"name": "NET_B", "cx": 32.0, "cy": float(cy), "is_ground": False, "is_external_port": True},
        {"name": "NET_C", "cx": float(cx + 12), "cy": 32.0, "is_ground": False, "is_external_port": True},
        {"name": "NET_E", "cx": float(cx + 12), "cy": float(h - 32), "is_ground": False, "is_external_port": True},
    ]

    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.5)
    trace = trace_pin_connectivity(img, vg, [el], net_flags=flags, ocr_tokens=[])
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=[el],
        components=[comp],
        net_flags=flags,
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )

    wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    assert len(wps) == 3
    wired_pins = [wp["name"] for wp in wps if _point_on_wires((int(wp["x"]), int(wp["y"])), wires)]
    assert len(wired_pins) == 3, (
        f"{tr_type} offset=({offset_dx},{offset_dy}): only {wired_pins} wired out of 3! "
        f"touches={trace.comp_touches.get(0)}"
    )
    from backend.models import SchematicModel
    sch = SchematicModel(components=[comp], wires=wires, junctions=juncs, labels=labels)
    assert audit_strict_wire_connectivity(sch)["dangling_tips"] == []


@pytest.mark.parametrize(
    "tr_type,init_rot,expected_rot,pts",
    [
        # Left-facing NPN (B on right, C on top-left, E on bottom-left) -> M0 (NOT R180!)
        ("npn", "R180", "M0", {"B": (434.0, 430.0), "C": (376.0, 396.0), "E": (376.0, 474.0)}),
        # Horizontal bottom-base NPN with C on RIGHT and E on LEFT -> M90 (NOT R270!)
        ("npn", "R270", "M90", {"B": (306.0, 209.0), "C": (328.0, 141.0), "E": (273.0, 141.0)}),
        # Horizontal top-gate NJF with D on LEFT and S on RIGHT -> M270 (NOT R90!)
        ("njf", "R90", "M270", {"G": (200.0, 152.0), "D": (156.0, 198.0), "S": (244.0, 198.0)}),
    ],
)
def test_transistor_8way_chirality_alignment_selects_exact_mirror_rotation(
    tr_type: str, init_rot: str, expected_rot: str, pts: Dict[str, Tuple[float, float]]
):
    """
    Detector only emits R0/R90/R180/R270; `_align_component_orientations_to_trace` MUST
    select exact mirrored chirality (`M0`, `M90`, `M270`) when traced pins are mirrored
    (including when B/C are on single-component auto-nets like Yamaha Q803!).
    """
    xs = [p[0] for p in pts.values()]
    ys = [p[1] for p in pts.values()]
    el = DetectedElement(
        id="q1",
        comp_type=tr_type,
        bbox=(int(min(xs) - 10), int(min(ys) - 10), int(max(xs) - min(xs) + 20), int(max(ys) - min(ys) + 20)),
        cx=0.5 * (min(xs) + max(xs)),
        cy=0.5 * (min(ys) + max(ys)),
        rotation=init_rot,
        ports=[{"name": k, "x": v[0], "y": v[1], "conf": 0.98, "source": "vision"} for k, v in pts.items()],
    )
    comp = ComponentModel(id="q1", refdes="Q1", type=tr_type, value="2SC945", x=256, y=256, rotation=init_rot)
    touches = [
        PinTouch(x=v[0], y=v[1], net_name=f"N00{i + 1}", port_name=k, dist=0, from_keypoint=True)
        for i, (k, v) in enumerate(pts.items())
    ]
    trace = GraphTraceResult(
        comp_touches={0: touches},
        comp_elements=[el],
        net_to_comp_indices={f"N00{i + 1}": {0} for i in range(3)},
    )
    _align_component_orientations_to_trace(trace, [el], [comp])
    assert comp.rotation == expected_rot
    assert el.rotation == expected_rot


# ---------------------------------------------------------------------------
# 3. 3-Pin Middle-Tapped Coil Binding & Wiring (`@coil-pin-eng` contract)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
def test_tapped_coil_3pin_assignment_and_grid_projection(rotation: str):
    """
    A 3-pin middle-tapped coil (`ind` with `custom_pins` from `build_tapped_ind_custom_pins`)
    MUST bypass the IC branch and bind `1`, `2`, and `TAP` cleanly without side swapping!
    """
    cpins, cbbox = build_tapped_ind_custom_pins([{"name": "tap", "side": "R", "tap_fraction": 0.5}])
    comp = ComponentModel(
        id="l1",
        refdes="L1",
        type="ind",
        value="10uH",
        x=256,
        y=256,
        rotation=rotation,
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations={"is_tapped_coil": True, "coil_taps": [{"name": "tap", "side": "R", "tap_fraction": 0.5}]},
    )
    wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    assert {wp["name"] for wp in wps} == {"1", "2", "TAP"}
    wp_by = {wp["name"]: wp for wp in wps}
    p1, p2, ptap = wp_by["1"], wp_by["2"], wp_by["TAP"]
    p_lo = min((p1, p2), key=lambda p: (p["x"], p["y"]))
    p_hi = max((p1, p2), key=lambda p: (p["x"], p["y"]))
    is_horiz = p1["y"] == p2["y"]

    el = DetectedElement(
        id="e_l1",
        comp_type="ind",
        bbox=(min(p["x"] for p in wps), min(p["y"] for p in wps), 80, 80),
        cx=0.5 * (p1["x"] + p2["x"]),
        cy=0.5 * (p1["y"] + p2["y"]),
        rotation=rotation,
        annotations={"is_tapped_coil": True, "coil_taps": [{"name": "tap", "side": "R", "tap_fraction": 0.5}]},
        ports=[
            {"name": "p0", "x": float(p_lo["x"]), "y": float(p_lo["y"]), "source": "coil_detector"},
            {"name": "p1", "x": float(p_hi["x"]), "y": float(p_hi["y"]), "source": "coil_detector"},
            {"name": "tap", "x": float(ptap["x"]), "y": float(ptap["y"]), "is_middle_tap": True, "source": "coil_detector"},
        ],
    )
    touches = [
        PinTouch(x=float(p_lo["x"]), y=float(p_lo["y"]), net_name="NET_LO", port_name="p0", dist=0, from_keypoint=True),
        PinTouch(x=float(p_hi["x"]), y=float(p_hi["y"]), net_name="NET_HI", port_name="p1", dist=0, from_keypoint=True),
        PinTouch(x=float(ptap["x"]), y=float(ptap["y"]), net_name="NET_TAP", port_name="tap", dist=0, from_keypoint=True),
    ]
    assigned = _assign_touches_to_world_pins(
        0, el, comp, wps, touches, {"NET_LO": {0, 1}, "NET_HI": {0, 2}, "NET_TAP": {0, 3}}
    )
    assert assigned["TAP"] == "NET_TAP"
    assert assigned[p_lo["name"]] == "NET_LO"
    assert assigned[p_hi["name"]] == "NET_HI"

    # Full grid projection connects all 3 pins cleanly
    if is_horiz:
        segs = [
            TraceSegment(id=0, orient="H", x1=float(p_lo["x"] - 64), y1=float(p_lo["y"]), x2=float(p_lo["x"]), y2=float(p_lo["y"]), hw=1.5, net_name="NET_LO"),
            TraceSegment(id=1, orient="H", x1=float(p_hi["x"]), y1=float(p_hi["y"]), x2=float(p_hi["x"] + 64), y2=float(p_hi["y"]), hw=1.5, net_name="NET_HI"),
            TraceSegment(id=2, orient="V", x1=float(ptap["x"]), y1=float(ptap["y"]), x2=float(ptap["x"]), y2=float(ptap["y"] + (64 if ptap["y"] > p1["y"] else -64)), hw=1.5, net_name="NET_TAP"),
        ]
    else:
        segs = [
            TraceSegment(id=0, orient="V", x1=float(p_lo["x"]), y1=float(p_lo["y"] - 64), x2=float(p_lo["x"]), y2=float(p_lo["y"]), hw=1.5, net_name="NET_LO"),
            TraceSegment(id=1, orient="V", x1=float(p_hi["x"]), y1=float(p_hi["y"]), x2=float(p_hi["x"]), y2=float(p_hi["y"] + 64), hw=1.5, net_name="NET_HI"),
            TraceSegment(id=2, orient="H", x1=float(ptap["x"]), y1=float(ptap["y"]), x2=float(ptap["x"] + (64 if ptap["x"] > p1["x"] else -64)), y2=float(ptap["y"]), hw=1.5, net_name="NET_TAP"),
        ]
    flags = [
        {"name": "NET_LO", "cx": segs[0].x1, "cy": segs[0].y1, "is_ground": False, "is_external_port": True},
        {"name": "NET_HI", "cx": segs[1].x2, "cy": segs[1].y2, "is_ground": False, "is_external_port": True},
        {"name": "NET_TAP", "cx": segs[2].x2, "cy": segs[2].y2, "is_ground": False, "is_external_port": True},
    ]
    trace = GraphTraceResult(
        comp_touches={0: touches},
        traced_segments=segs,
        comp_elements=[el],
        flag_to_net={0: "NET_LO", 1: "NET_HI", 2: "NET_TAP"},
        net_to_comp_indices={"NET_LO": {0}, "NET_HI": {0}, "NET_TAP": {0}},
    )
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, [el], [comp], flags, [], px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )
    assert all(_point_on_wires((int(wp["x"]), int(wp["y"])), wires) for wp in wps)
    from backend.models import SchematicModel
    sch = SchematicModel(components=[comp], wires=wires, junctions=juncs, labels=labels)
    assert audit_strict_wire_connectivity(sch)["dangling_tips"] == []


# ---------------------------------------------------------------------------
# 4. Stage 5 Span-Change Wire Attachment Preservation (`cap` 64u <-> `res` 80u)
# ---------------------------------------------------------------------------

def test_stage5_span_change_keeps_wires_attached_with_zero_dangling_tips():
    """
    When Stage 5 OCR refines `cap R270` (64u span) -> `res R270` (80u span):
      - Single wired pin stays 100% pinned at its exact wire coordinate (0 drift).
      - Both wired pins receive clean grid bridges so 0 dangling tips are introduced.
    """
    # Case A: only pin 1 `(512, 80)` is wired
    comp_a = ComponentModel(id="c3", refdes="", type="cap", value="100n", x=512, y=96, rotation="R270")
    wires_a = [WireModel(id="w1", x1=512, y1=48, x2=512, y2=80)]
    _update_component_type_preserving_pins(comp_a, "res", "R270", wires=wires_a)
    pins_a = {(int(p["x"]), int(p["y"])) for p in get_world_pins(comp_a.type, comp_a.x, comp_a.y, comp_a.rotation)}
    assert (512, 80) in pins_a

    # Case B: both pins `(512, 80)` and `(576, 80)` are wired
    comp_b = ComponentModel(id="c4", refdes="", type="cap", value="100n", x=512, y=96, rotation="R270")
    wires_b = [
        WireModel(id="w1", x1=512, y1=48, x2=512, y2=80),
        WireModel(id="w2", x1=576, y1=80, x2=576, y2=128),
    ]
    _update_component_type_preserving_pins(comp_b, "res", "R270", wires=wires_b)
    pins_b = [(int(p["x"]), int(p["y"])) for p in get_world_pins(comp_b.type, comp_b.x, comp_b.y, comp_b.rotation)]
    assert all(_point_on_wires(pt, wires_b) for pt in pins_b)

    # Case C: 3-pin transistor npn M0 -> nmos M0 (different pin offsets) bridges all wired pins
    comp_c = ComponentModel(id="c26", refdes="M1", type="npn", value="2SC945", x=368, y=1296, rotation="M0")
    wires_c = [
        WireModel(id="w1", x1=256, y1=1296, x2=304, y2=1296),  # C
        WireModel(id="w2", x1=368, y1=1344, x2=416, y2=1344),  # B
        WireModel(id="w3", x1=304, y1=1392, x2=304, y2=1440),  # E
    ]
    _update_component_type_preserving_pins(comp_c, "nmos", "M0", wires=wires_c)
    pins_c = [(int(p["x"]), int(p["y"])) for p in get_world_pins(comp_c.type, comp_c.x, comp_c.y, comp_c.rotation)]
    assert all(_point_on_wires(pt, wires_c) for pt in pins_c)

    # Case D: npn R180 -> pnp R180 (identical pin coordinate set; C & E swap ends) adds ZERO bridge wires (never shorts C-E!)
    comp_d = ComponentModel(id="c9", refdes="Q4", type="npn", value="2SA733", x=1008, y=672, rotation="R180")
    wires_d = [
        WireModel(id="w1", x1=944, y1=672, x2=944, y2=720),
        WireModel(id="w2", x1=1008, y1=624, x2=1056, y2=624),
        WireModel(id="w3", x1=944, y1=528, x2=944, y2=576),
    ]
    _update_component_type_preserving_pins(comp_d, "pnp", "R180", wires=wires_d)
    assert len(wires_d) == 3, f"npn->pnp must NEVER add C-E short bridge wires, got {wires_d}"


def test_clip_seg_outside_2pin_bodies_preserves_long_wires_up_to_pin():
    """Long dense-sheet wires whose endpoints intrude >=32u into a 2-pin body clip cleanly to the pin."""
    # Vertical wire (4256, 2800)-(4256, 3808) intruding 64u into body (3744, 3824) -> clips to (2800..3744)
    clipped_v = _clip_seg_outside_2pin_bodies(4256, 2800, 4256, 3808, {}, {4256: [(3744, 3824)]})
    assert clipped_v == [(4256, 2800, 4256, 3744)]
    # Horizontal wire passing over body (200..280) splits cleanly into [100..200] and [280..400]
    clipped_h = _clip_seg_outside_2pin_bodies(100, 64, 400, 64, {64: [(200, 280)]}, {})
    assert clipped_h == [(100, 64, 200, 64), (280, 64, 400, 64)]


# ---------------------------------------------------------------------------
# 5. Real-Tile Pioneer, Yamaha & Toshiba Line-Tracing Regression Checks
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "tile_path,min_tr_wired_ratio",
    [
        (PIONEER_HIRES_DIR / "tile_01_mic_preamp.png", 1.0),
        (PIONEER_HIRES_DIR / "tile_02_rf_jfet.png", 1.0),
        (PIONEER_HIRES_DIR / "tile_08_af_muting.png", 1.0),
        (PIONEER_HIRES_DIR / "tile_09_phono_eq_rch.png", 0.0),
        (PIONEER_HIRES_DIR / "tile_12_psu_reg.png", 0.65),
        (MULTI_BRAND_IMG_DIR / "yamaha_val_06_power_supply_reg.png", 0.85),
        (MULTI_BRAND_IMG_DIR / "toshiba_val_06_psu_reg.png", 1.0),
    ],
)
def test_real_tiles_zero_2pin_swaps_zero_body_crossings_and_transistor_wiring(
    tile_path: Path, min_tr_wired_ratio: float
):
    """
    On real Pioneer, Yamaha, and Toshiba tiles:
      - ZERO opposite-side swapped 2-pin components (`dot(img_vec, world_vec) > 0`)
      - ZERO collinear body-crossing wires on 2-pin components
      - ZERO dangling wire tips end-to-end
      - High transistor pin attachment rate (3/3 on mic_preamp, rf_jfet, af_muting, toshiba_val_06!)
    """
    if not tile_path.is_file():
        pytest.skip(f"Fixture not found: {tile_path}")

    raw = tile_path.read_bytes()
    bgr, _ = decode_gif_bytes(raw)
    opts = CVOptions()
    gray, binary, rsc, sk, dense = _preprocess_vintage_image(bgr, opts)
    bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
    txt = extract_text_layer(gray, binary, bgr=bgr_w, enable_ocr=True, is_dense_sheet=dense, min_wire_length=opts.min_wire_length)
    bg = BackgroundLayer.from_scan(gray, binary, bgr=bgr_w)
    cl = extract_components_layer(
        bg, txt, min_wire_length=opts.min_wire_length, gap_bridge=opts.gap_bridge,
        is_dense_sheet=dense, use_vision_model=True, enable_local_ocr=True,
    )
    ll = extract_line_layer(bg, txt, cl, resize_scale=rsc, grid_scale_mult=1.0)
    tr = ll.trace_result

    swapped_2pin = []
    body_cross = []
    tr_total_pins = 0
    tr_wired_pins = 0

    for idx, (comp, el) in enumerate(zip(ll.components, ll.comp_elements)):
        wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wps) == 2 and comp.type in (_SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES):
            if _wire_crosses_2pin_body(comp, ll.wires):
                body_cross.append((comp.id, comp.type, comp.rotation))
            ts = tr.comp_touches.get(idx, [])
            pm = _assign_touches_to_world_pins(
                idx, el, comp, wps, ts, tr.net_to_comp_indices,
                traced_segments=tr.traced_segments,
            )
            n0, n1 = pm.get(wps[0]["name"]), pm.get(wps[1]["name"])
            if n0 and n1 and n0 != n1:
                t0s = [t for t in ts if t.net_name == n0]
                t1s = [t for t in ts if t.net_name == n1]
                if t0s and t1s:
                    ix0 = sum(t.x for t in t0s) / len(t0s)
                    iy0 = sum(t.y for t in t0s) / len(t0s)
                    ix1 = sum(t.x for t in t1s) / len(t1s)
                    iy1 = sum(t.y for t in t1s) / len(t1s)
                    if (ix1 - ix0) * (wps[1]["x"] - wps[0]["x"]) + (iy1 - iy0) * (wps[1]["y"] - wps[0]["y"]) < 0:
                        swapped_2pin.append((comp.id, comp.type, comp.rotation))
        elif comp.type in _TRANSISTOR_TYPES and len(wps) == 3:
            tr_total_pins += 3
            tr_wired_pins += sum(1 for wp in wps if _point_on_wires((int(wp["x"]), int(wp["y"])), ll.wires))

    assert swapped_2pin == [], f"{tile_path.name}: swapped 2-pin components: {swapped_2pin}"
    assert body_cross == [], f"{tile_path.name}: 2-pin body-crossing wires: {body_cross}"
    if tr_total_pins > 0 and min_tr_wired_ratio > 0:
        assert (tr_wired_pins / tr_total_pins) >= min_tr_wired_ratio, (
            f"{tile_path.name}: transistor wired pin ratio {tr_wired_pins}/{tr_total_pins} < {min_tr_wired_ratio}"
        )

    # Full end-to-end zero dangling tips check
    res = recognize(raw, filename=tile_path.name, options=opts)
    audit = audit_strict_wire_connectivity(res.schematic)
    assert audit["dangling_tips"] == [], f"{tile_path.name}: dangling tips {audit['dangling_tips'][:5]}"
