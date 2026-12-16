"""
Comprehensive unit & real-circuit test suite for Coil Recognition, Outer-Edge Pin
Alignment, Middle-Tap Detection, Distractor Immunity, and Tapped-Inductor Export/Sim.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import _preprocess_vintage_image, extract_schematic_from_gif
from backend.ltspice_asc import (
    export_ltspice_asc,
    export_ltspice_asy_files,
    import_ltspice_asc,
)
from backend.models import (
    CVOptions,
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    SimulationRequest,
    WireModel,
)
from backend.netlist import extract_topology, generate_spice_netlist
from backend.simulator import run_simulation
from backend.vector_decomp.coil_pin_detector import refine_coil_ports_and_taps
from backend.vector_decomp.layers import (
    extract_background_layer,
    extract_components_layer,
    extract_text_layer,
)
from backend.vector_decomp.magnetic_detector import detect_magnetic_and_antenna_elements
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vintage_library import (
    GRID_SIZE,
    SYMBOL_LIBRARY,
    build_tapped_ind_custom_pins,
    get_world_pins,
    is_tapped_inductor,
    split_tapped_inductance,
)

ROOT = Path(__file__).resolve().parents[1]
HIRES_TILES = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_IMGS = ROOT / "training" / "multi_brand_tiles" / "images"
NEW_BRAND_IMGS = ROOT / "training" / "new_brand_tiles" / "images"


# ---------------------------------------------------------------------------
# Synthetic Coil Drawing Helpers
# ---------------------------------------------------------------------------

def _draw_vertical_coil(
    canvas: np.ndarray,
    x_base: int,
    y0: int,
    n_loops: int = 4,
    radius: int = 10,
    *,
    bulge: str = "R",
    axial_leads: int = 36,
    side_leads: Tuple[str, str] = ("", ""),
    thickness: int = 2,
) -> Tuple[int, int, int, int]:
    """
    Draw a clean vertical coil of `n_loops` semicircular arcs stacked along Y,
    returning its tight `(bx, by, bw, bh)` bounding box.
    """
    y1 = y0 + n_loops * (2 * radius)
    sign = 1 if bulge == "R" else -1
    for k in range(n_loops):
        cy = y0 + radius + k * (2 * radius)
        if bulge == "R":
            cv2.ellipse(canvas, (x_base, cy), (radius, radius), 0, -90, 90, 255, thickness)
        else:
            cv2.ellipse(canvas, (x_base, cy), (radius, radius), 0, 90, 270, 255, thickness)

    # Top lead (axial or side-exit)
    if side_leads[0] == "L":
        cv2.line(canvas, (x_base, y0), (max(2, x_base - axial_leads), y0), 255, thickness)
    elif side_leads[0] == "R":
        cv2.line(canvas, (x_base, y0), (min(canvas.shape[1] - 3, x_base + axial_leads), y0), 255, thickness)
    elif axial_leads > 0:
        cv2.line(canvas, (x_base, max(2, y0 - axial_leads)), (x_base, y0), 255, thickness)

    # Bottom lead (axial or side-exit)
    if side_leads[1] == "L":
        cv2.line(canvas, (x_base, y1), (max(2, x_base - axial_leads), y1), 255, thickness)
    elif side_leads[1] == "R":
        cv2.line(canvas, (x_base, y1), (min(canvas.shape[1] - 3, x_base + axial_leads), y1), 255, thickness)
    elif axial_leads > 0:
        cv2.line(canvas, (x_base, y1), (x_base, min(canvas.shape[0] - 3, y1 + axial_leads)), 255, thickness)

    bx0 = min(x_base, x_base + sign * radius) - 2
    bx1 = max(x_base, x_base + sign * radius) + 2
    return (bx0, y0 - 1, bx1 - bx0, (y1 - y0) + 2)


def _draw_horizontal_coil(
    canvas: np.ndarray,
    x0: int,
    y_base: int,
    n_loops: int = 4,
    radius: int = 10,
    *,
    bulge: str = "U",
    axial_leads: int = 36,
    side_leads: Tuple[str, str] = ("", ""),
    thickness: int = 2,
) -> Tuple[int, int, int, int]:
    """Draw a clean horizontal coil of `n_loops` semicircular arcs along X."""
    x1 = x0 + n_loops * (2 * radius)
    sign = -1 if bulge == "U" else 1
    for k in range(n_loops):
        cx = x0 + radius + k * (2 * radius)
        if bulge == "U":
            cv2.ellipse(canvas, (cx, y_base), (radius, radius), 0, 180, 360, 255, thickness)
        else:
            cv2.ellipse(canvas, (cx, y_base), (radius, radius), 0, 0, 180, 255, thickness)

    if side_leads[0] == "T":
        cv2.line(canvas, (x0, y_base), (x0, max(2, y_base - axial_leads)), 255, thickness)
    elif side_leads[0] == "B":
        cv2.line(canvas, (x0, y_base), (x0, min(canvas.shape[0] - 3, y_base + axial_leads)), 255, thickness)
    elif axial_leads > 0:
        cv2.line(canvas, (max(2, x0 - axial_leads), y_base), (x0, y_base), 255, thickness)

    if side_leads[1] == "T":
        cv2.line(canvas, (x1, y_base), (x1, max(2, y_base - axial_leads)), 255, thickness)
    elif side_leads[1] == "B":
        cv2.line(canvas, (x1, y_base), (x1, min(canvas.shape[0] - 3, y_base + axial_leads)), 255, thickness)
    elif axial_leads > 0:
        cv2.line(canvas, (x1, y_base), (min(canvas.shape[1] - 3, x1 + axial_leads), y_base), 255, thickness)

    by0 = min(y_base, y_base + sign * radius) - 2
    by1 = max(y_base, y_base + sign * radius) + 2
    return (x0 - 1, by0, (x1 - x0) + 2, by1 - by0)


def _make_ind(
    el_id: str,
    bbox: Tuple[int, int, int, int],
    *,
    rotation: str = "R0",
    ports: List[dict] | None = None,
) -> DetectedElement:
    bx, by, bw, bh = bbox
    return DetectedElement(
        id=el_id,
        comp_type="ind",
        bbox=bbox,
        cx=bx + 0.5 * bw,
        cy=by + 0.5 * bh,
        rotation=rotation,
        confidence=0.85,
        ports=list(ports or []),
    )


# ---------------------------------------------------------------------------
# 1. Synthetic 2-Pin H/V Axial, Side-Exit & Mixed-Exit Coils
# ---------------------------------------------------------------------------

def test_synthetic_2pin_axial_coils_snap_outer_edges_and_fix_rotation():
    """
    Deliberately give bad interior YOLO keypoints & swapped rotation (`R270` on vertical,
    `R0` on horizontal): `refine_coil_ports_and_taps` must fix rotation, snap `p0`/`p1`
    onto the exact outer edges ordered T->B (V) and L->R (H), and detect 0 false taps!
    """
    binary = np.zeros((280, 440), dtype=np.uint8)
    # Vertical 4-loop axial coil at x=90, y=70..150
    vb = _draw_vertical_coil(binary, x_base=90, y0=70, n_loops=4, radius=10, bulge="R", axial_leads=40)
    # Horizontal 4-loop axial coil at x=240..320, y=140
    hb = _draw_horizontal_coil(binary, x0=240, y_base=140, n_loops=4, radius=10, bulge="U", axial_leads=40)

    el_v = _make_ind(
        "ind_v",
        vb,
        rotation="R270",  # Deliberately WRONG rotation
        ports=[
            {"name": "p0", "x": 96.0, "y": 100.0, "side": "L"},  # Deliberately buried inside loops!
            {"name": "p1", "x": 96.0, "y": 122.0, "side": "R"},
        ],
    )
    el_h = _make_ind(
        "ind_h",
        hb,
        rotation="R0",  # Deliberately WRONG rotation
        ports=[
            {"name": "p0", "x": 270.0, "y": 134.0, "side": "T"},
            {"name": "p1", "x": 292.0, "y": 134.0, "side": "B"},
        ],
    )

    stats = refine_coil_ports_and_taps(binary, [el_v, el_h])
    assert stats["coils_processed"] == 2
    assert stats["coils_refined"] == 2
    assert stats["rotations_corrected"] == 2
    assert stats["tapped_coils"] == 0

    # Vertical coil checks
    assert el_v.rotation == "R0"
    assert el_v.annotations["winding_axis"] == "V"
    assert el_v.annotations["is_tapped_coil"] is False
    assert len(el_v.ports) == 2
    vp0, vp1 = el_v.ports
    assert vp0["name"] == "p0" and vp0["side"] == "T" and vp0["lead_exit_dir"] == "T"
    assert vp1["name"] == "p1" and vp1["side"] == "B" and vp1["lead_exit_dir"] == "B"
    assert abs(vp0["x"] - 90.0) <= 3.0 and abs(vp0["y"] - 70.0) <= 4.0
    assert abs(vp1["x"] - 90.0) <= 3.0 and abs(vp1["y"] - 150.0) <= 4.0

    # Horizontal coil checks
    assert el_h.rotation == "R90"
    assert el_h.annotations["winding_axis"] == "H"
    assert el_h.annotations["is_tapped_coil"] is False
    assert len(el_h.ports) == 2
    hp0, hp1 = el_h.ports
    assert hp0["name"] == "p0" and hp0["side"] == "L" and hp0["lead_exit_dir"] == "L"
    assert hp1["name"] == "p1" and hp1["side"] == "R" and hp1["lead_exit_dir"] == "R"
    assert abs(hp0["x"] - 240.0) <= 4.0 and abs(hp0["y"] - 140.0) <= 3.0
    assert abs(hp1["x"] - 320.0) <= 4.0 and abs(hp1["y"] - 140.0) <= 3.0


def test_synthetic_side_exit_and_mixed_exit_rf_coils():
    """Side-exit RF coils (both leads exiting L) & mixed-exit coils (top L, bottom B)."""
    binary = np.zeros((300, 420), dtype=np.uint8)
    # 1. Vertical 5-loop RF coil with both top & bottom leads exiting LEFT
    b_side = _draw_vertical_coil(binary, x_base=110, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=45, side_leads=("L", "L"))
    # 2. Vertical 4-loop mixed-exit coil (top exits LEFT, bottom exits DOWN like Toshiba SA-400 L102)
    b_mix = _draw_vertical_coil(binary, x_base=280, y0=70, n_loops=4, radius=10, bulge="R", axial_leads=45, side_leads=("L", ""))

    el_side = _make_ind("rf_side", b_side, rotation="R270")
    el_mix = _make_ind("rf_mix", b_mix, rotation="R0")

    stats = refine_coil_ports_and_taps(binary, [el_side, el_mix])
    assert stats["tapped_coils"] == 0
    assert el_side.rotation == "R0"
    assert len(el_side.ports) == 2
    assert el_side.ports[0]["lead_exit_dir"] == "L" and abs(el_side.ports[0]["y"] - 60.0) <= 4.0
    assert el_side.ports[1]["lead_exit_dir"] == "L" and abs(el_side.ports[1]["y"] - 160.0) <= 4.0

    assert len(el_mix.ports) == 2
    assert el_mix.ports[0]["lead_exit_dir"] == "L" and abs(el_mix.ports[0]["y"] - 70.0) <= 4.0
    assert el_mix.ports[1]["lead_exit_dir"] == "B" and abs(el_mix.ports[1]["y"] - 150.0) <= 4.0


# ---------------------------------------------------------------------------
# 2. Synthetic Middle-Tapped H & V Coils (Center Tap, Off-Center RF Tap, 2-Tap)
# ---------------------------------------------------------------------------

def test_synthetic_middle_tapped_coils_all_four_orientations_and_multitap():
    """
    Verify middle-tap detection on vertical (L and R taps) and horizontal (T and B taps)
    coils, off-center RF taps (~25%), and multi-tap windings, checking exact canonical rotation!
    """
    # (a) Vertical coil with center tap on LEFT -> R180
    b_vl = np.zeros((280, 260), dtype=np.uint8)
    bb_vl = _draw_vertical_coil(b_vl, x_base=130, y0=60, n_loops=6, radius=10, bulge="R", axial_leads=40, side_leads=("L", "L"))
    cv2.line(b_vl, (130, 120), (70, 120), 255, 2)  # Center tap at y=120 (t=0.50) exiting LEFT
    el_vl = _make_ind("tap_vl", bb_vl)

    # (b) Vertical coil with off-center RF tap on RIGHT (~33%) -> R0
    b_vr = np.zeros((280, 260), dtype=np.uint8)
    bb_vr = _draw_vertical_coil(b_vr, x_base=110, y0=60, n_loops=6, radius=10, bulge="L", axial_leads=40)
    cv2.line(b_vr, (110, 100), (175, 100), 255, 2)  # Off-center tap at y=100 (t=0.33) exiting RIGHT
    el_vr = _make_ind("tap_vr", bb_vr)

    # (c) Horizontal coil with center tap on BOTTOM -> R90
    b_hb = np.zeros((260, 320), dtype=np.uint8)
    bb_hb = _draw_horizontal_coil(b_hb, x0=90, y_base=110, n_loops=6, radius=10, bulge="U", axial_leads=40)
    cv2.line(b_hb, (150, 110), (150, 175), 255, 2)  # Center tap at x=150 (t=0.50) exiting BOTTOM
    el_hb = _make_ind("tap_hb", bb_hb)

    # (d) Horizontal coil with center tap on TOP -> R270
    b_ht = np.zeros((260, 320), dtype=np.uint8)
    bb_ht = _draw_horizontal_coil(b_ht, x0=90, y_base=140, n_loops=6, radius=10, bulge="D", axial_leads=40)
    cv2.line(b_ht, (150, 140), (150, 75), 255, 2)  # Center tap at x=150 (t=0.50) exiting TOP
    el_ht = _make_ind("tap_ht", bb_ht)

    # (e) Multi-tap vertical coil (2 taps on LEFT at t=0.33 and t=0.67)
    b_mt = np.zeros((300, 260), dtype=np.uint8)
    bb_mt = _draw_vertical_coil(b_mt, x_base=130, y0=50, n_loops=6, radius=12, bulge="R", axial_leads=40)
    cv2.line(b_mt, (130, 98), (70, 98), 255, 2)
    cv2.line(b_mt, (130, 146), (70, 146), 255, 2)
    el_mt = _make_ind("tap_mt", bb_mt)

    for binary, el, exp_rot, exp_side, exp_t, exp_n_taps in (
        (b_vl, el_vl, "R180", "L", 0.50, 1),
        (b_vr, el_vr, "R0", "R", 0.33, 1),
        (b_hb, el_hb, "R90", "B", 0.50, 1),
        (b_ht, el_ht, "R270", "T", 0.50, 1),
        (b_mt, el_mt, "R180", "L", 0.33, 2),
    ):
        st = refine_coil_ports_and_taps(binary, [el])
        assert st["tapped_coils"] == 1, f"Failed to detect tap on {el.id}"
        assert st["taps_detected"] == exp_n_taps, f"Wrong tap count on {el.id}: {st}"
        assert el.rotation == exp_rot, f"Wrong rotation on {el.id}: {el.rotation} != {exp_rot}"
        assert el.annotations["is_tapped_coil"] is True
        tap_ports = [p for p in el.ports if p.get("is_middle_tap")]
        assert len(tap_ports) == exp_n_taps
        assert tap_ports[0]["side"] == exp_side
        assert abs(tap_ports[0]["tap_fraction"] - exp_t) <= 0.08
        if exp_n_taps == 1:
            assert tap_ports[0]["name"] == "tap"
        else:
            assert [p["name"] for p in tap_ports] == ["tap1", "tap2"]


# ---------------------------------------------------------------------------
# 3. Distractor Immunity Suite (ZERO False Taps!)
# ---------------------------------------------------------------------------

def test_distractors_never_produce_false_middle_taps():
    """
    Strictly verify ZERO false middle taps across all real-world coil distractors:
      1. Twin solid parallel iron core bars beside coil (included in bbox).
      2. Dashed ferrite core bar + vertical tuning slug arrow (`↑`) beside coil.
      3. 45-degree diagonal variable-tuning arrow crossing straight through coil.
      4. Straight pass-through wire crossing BOTH opposite sides at identical Y.
      5. Yamaha-style bright red highlight stripe crossing coil in BGR image.
      6. Dashed RF shield box + nearby disconnected text (`10uH`) + short touching tick.
    """
    # (1) Twin solid iron core bars parallel to vertical coil
    b1 = np.zeros((280, 260), dtype=np.uint8)
    bb1 = _draw_vertical_coil(b1, x_base=110, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=40)
    cv2.line(b1, (128, 60), (128, 160), 255, 2)
    cv2.line(b1, (135, 60), (135, 160), 255, 2)
    el1 = _make_ind("iron_core", (bb1[0], bb1[1], bb1[2] + 22, bb1[3]))

    # (2) Dashed ferrite core bar + vertical tuning slug arrow (like Pioneer T2/T3 & Toshiba L102)
    b2 = np.zeros((280, 260), dtype=np.uint8)
    bb2 = _draw_vertical_coil(b2, x_base=120, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=40, side_leads=("R", "R"))
    for y_d in range(62, 155, 14):
        cv2.line(b2, (108, y_d), (108, y_d + 8), 255, 2)
    cv2.fillPoly(b2, [np.array([[108, 56], [104, 65], [112, 65]], dtype=np.int32)], 255)
    el2 = _make_ind("ferrite_arrow", (bb2[0] - 18, bb2[1], bb2[2] + 18, bb2[3]))

    # (3) 45-degree diagonal tuning arrow crossing straight through coil
    b3 = np.zeros((280, 260), dtype=np.uint8)
    bb3 = _draw_vertical_coil(b3, x_base=120, y0=70, n_loops=4, radius=10, bulge="R", axial_leads=40)
    cv2.line(b3, (90, 145), (165, 70), 255, 2)
    cv2.fillPoly(b3, [np.array([[167, 68], [156, 71], [163, 78]], dtype=np.int32)], 255)
    el3 = _make_ind("diag_arrow", bb3)

    # (4) Pass-through straight horizontal wire crossing BOTH sides of vertical coil
    b4 = np.zeros((280, 280), dtype=np.uint8)
    bb4 = _draw_vertical_coil(b4, x_base=130, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=40)
    cv2.line(b4, (60, 110), (220, 110), 255, 2)
    el4 = _make_ind("pass_through", bb4)

    # (5) Yamaha-style bright red highlight band crossing coil in BGR (stripped by extract_clean_black_ink)
    b5 = np.zeros((280, 280), dtype=np.uint8)
    bb5 = _draw_vertical_coil(b5, x_base=130, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=40)
    bgr5 = np.full((280, 280, 3), 255, dtype=np.uint8)
    bgr5[b5 > 0] = (10, 10, 10)  # crisp black ink for coil
    # Draw bright red highlight stripe exiting LEFT (even one-sided in red!)
    cv2.line(bgr5, (50, 110), (145, 110), (35, 35, 225), 5)
    cv2.line(b5, (50, 110), (145, 110), 255, 5)
    el5 = _make_ind("red_highlight", bb5)

    # (6) Dashed shield box + nearby text + short dead-end tick touching coil (like unmasked `µ`)
    b6 = np.zeros((280, 280), dtype=np.uint8)
    bb6 = _draw_vertical_coil(b6, x_base=130, y0=60, n_loops=5, radius=10, bulge="R", axial_leads=40)
    for x_d in range(95, 175, 14):
        cv2.line(b6, (x_d, 44), (x_d + 7, 44), 255, 2)
        cv2.line(b6, (x_d, 176), (x_d + 7, 176), 255, 2)
    cv2.putText(b6, "10uH", (152, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 2)
    # Short 15px dead-end stub with glyph clutter above it
    cv2.line(b6, (115, 100), (130, 100), 255, 2)
    cv2.line(b6, (115, 95), (126, 95), 255, 2)
    el6 = _make_ind("shield_and_text", bb6)

    for binary, el, bgr in (
        (b1, el1, None),
        (b2, el2, None),
        (b3, el3, None),
        (b4, el4, None),
        (b5, el5, bgr5),
        (b6, el6, None),
    ):
        st = refine_coil_ports_and_taps(binary, [el], bgr=bgr)
        assert st["tapped_coils"] == 0, f"False tap on distractor {el.id}: {el.annotations.get('coil_taps')}"
        assert el.annotations.get("is_tapped_coil") is False
        assert len(el.ports) == 2


# ---------------------------------------------------------------------------
# 4. Vintage Library, SPICE Netlist, LTspice .asc Export/Import & MNA Simulation
# ---------------------------------------------------------------------------

def test_tapped_inductor_symbol_grid_and_spice_ltspice_mna_simulation():
    """
    Verify:
      - `SYMBOL_LIBRARY["ind"]` stays 100% backwards-compatible (2 pins).
      - `SYMBOL_LIBRARY["ind_tapped"]` and `build_tapped_ind_custom_pins()` are 100% 16px-grid aligned.
      - SPICE netlist emits 2 coupled halves `L1_1`, `L1_2` + `K_L1` with exact turns-ratio split.
      - LTspice `.asc` export splits into 2 `SYMBOL ind` halves + tap wires + `K_L1` across ALL
        4 rotations (`R0`, `R90`, `R180`, `R270`), produces ZERO `.asy` BLOCK files, and round-trips
        with exact shared tap node connectivity!
      - MNA AC simulation produces exact autotransformer divider voltage at TAP (`0.50V` @ `t=0.5`,
        `0.70V` @ `t=0.3`), and transient simulation converges cleanly!
    """
    # 1. Backwards-compatible `ind` + 16px-grid `ind_tapped` & `build_tapped_ind_custom_pins`
    assert len(SYMBOL_LIBRARY["ind"].pins) == 2
    assert "ind_tapped" in SYMBOL_LIBRARY
    for sym_key in ("ind", "ind_tapped"):
        for pin in SYMBOL_LIBRARY[sym_key].pins:
            assert pin.dx % GRID_SIZE == 0 and pin.dy % GRID_SIZE == 0

    cp1, cb1 = build_tapped_ind_custom_pins([{"name": "tap", "t": 0.5}])
    assert [p["name"] for p in cp1] == ["1", "2", "TAP"]
    assert all(p["dx"] % GRID_SIZE == 0 and p["dy"] % GRID_SIZE == 0 for p in cp1)
    assert cb1 == [0, 16, 48, 96]

    cp2, _ = build_tapped_ind_custom_pins([{"name": "tap1", "t": 0.33}, {"name": "tap2", "t": 0.67}])
    assert [p["name"] for p in cp2] == ["1", "2", "TAP1", "TAP2"]

    l1, l2, k = split_tapped_inductance(10e-3, tap_fraction=0.5, k=0.99)
    assert l1 == pytest.approx(2.5e-3, rel=1e-6)
    assert l2 == pytest.approx(2.5e-3, rel=1e-6)
    assert k == pytest.approx(0.99)

    def _build_tapped_circuit(comp_type: str, tap_frac: float, rotation: str = "R0") -> SchematicModel:
        custom_pins, custom_bbox = build_tapped_ind_custom_pins([{"name": "tap", "t": tap_frac}])
        l_comp = ComponentModel(
            id="l1",
            refdes="L1",
            type=comp_type,
            value="10m",
            x=256,
            y=128,
            rotation=rotation,
            custom_pins=custom_pins if comp_type == "ind" else None,
            custom_bbox=custom_bbox if comp_type == "ind" else None,
            params={"tap_fraction": tap_frac},
            annotations={"is_tapped_coil": True, "coil_taps": [{"name": "tap", "t": tap_frac}]},
        )
        assert is_tapped_inductor(l_comp)
        wp = {p["name"]: (p["x"], p["y"]) for p in get_world_pins(l_comp.type, l_comp.x, l_comp.y, l_comp.rotation, custom_pins=l_comp.custom_pins)}
        p1x, p1y = wp["1"]
        p2x, p2y = wp["2"]
        ptx, pty = wp["TAP"]
        return SchematicModel(
            title="Tapped Inductor Autotransformer Test",
            components=[
                ComponentModel(id="v1", refdes="V1", type="voltage", value="SINE(0 1 10k) AC 1", x=64, y=128, rotation="R0"),
                ComponentModel(id="rsrc", refdes="R1", type="res", value="10", x=128, y=128, rotation="R270"),
                l_comp,
                ComponentModel(id="rload", refdes="R2", type="res", value="1Meg", x=448, y=144, rotation="R0"),
            ],
            wires=[
                # Ground return bus cleanly below L1's footprint (y=256)
                WireModel(id="w_v1_g", x1=64, y1=224, x2=64, y2=256),
                WireModel(id="w_g_bus", x1=64, y1=256, x2=464, y2=256),
                WireModel(id="w_r2_g", x1=464, y1=240, x2=464, y2=256),
            ],
            labels=[
                NetLabelModel(id="lg0", name="0", x=64, y=256),
                NetLabelModel(id="l_vs", name="VSRC", x=64, y=144),
                NetLabelModel(id="l_r1a", name="VSRC", x=144, y=112),
                NetLabelModel(id="l_r1b", name="VIN", x=224, y=112),
                NetLabelModel(id="l_p1", name="VIN", x=p1x, y=p1y),
                NetLabelModel(id="l_p2", name="0", x=p2x, y=p2y),
                NetLabelModel(id="l_tap", name="VTAP", x=ptx, y=pty),
                NetLabelModel(id="l_r2t", name="VTAP", x=464, y=160),
            ],
        )

    # 2. SPICE netlist & AC autotransformer divider for BOTH `ind` (custom_pins) & `ind_tapped`
    for ctype, t_frac, exp_ratio in (("ind", 0.5, 0.50), ("ind_tapped", 0.3, 0.70)):
        sch = _build_tapped_circuit(ctype, t_frac, rotation="R0")
        cir = generate_spice_netlist(sch)
        assert "* Tapped Inductor L1" in cir
        assert "L1_1 VIN VTAP " in cir
        assert "L1_2 VTAP 0 " in cir
        assert "K_L1 L1_1 L1_2 0.99" in cir

        # MNA AC sweep at 10 kHz: reactive impedance jw*10mH ≈ 628 ohm >> 10 ohm source
        sim = run_simulation(
            SimulationRequest(
                schematic=sch,
                analysis="all",
                ac_start_hz=1000.0,
                ac_stop_hz=100_000.0,
                ac_points_per_dec=10,
                tran_stop_ms=0.5,
                tran_steps=80,
            )
        )
        assert sim["success"] is True, f"Sim failed: {sim.get('error')}"
        assert sim["op"]["converged"] is True
        freqs = sim["ac"]["frequencies_hz"]
        idx_10k = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 10_000.0))
        vin_db = sim["ac"]["magnitude_db"]["VIN"][idx_10k]
        vtap_db = sim["ac"]["magnitude_db"]["VTAP"][idx_10k]
        ratio = 10.0 ** ((vtap_db - vin_db) / 20.0)
        assert ratio == pytest.approx(exp_ratio, abs=0.03), (
            f"Expected autotransformer tap ratio {exp_ratio} for t={t_frac}, got {ratio:.4f}"
        )

    # 3. LTspice .asc export & round-trip connectivity across ALL 4 rotations (R0, R90, R180, R270)
    for rot in ("R0", "R90", "R180", "R270"):
        sch_r = _build_tapped_circuit("ind", 0.5, rotation=rot)
        asy_map = export_ltspice_asy_files(sch_r)
        assert asy_map == {}, f"Tapped inductor must NOT emit custom .asy BLOCK file, got {list(asy_map)}"
        asc = export_ltspice_asc(sch_r)
        assert "SYMATTR InstName L1_1" in asc
        assert "SYMATTR InstName L1_2" in asc
        assert "!K_L1 L1_1 L1_2 0.99" in asc
        assert ";TappedInd L1 10m (tap=50%)" in asc

        # Re-import .asc and confirm exact shared-tap connectivity!
        reimp = import_ltspice_asc(asc)
        topo = extract_topology(reimp)
        by_ref = {c.refdes: c for c in reimp.components}
        assert "L1_1" in by_ref and "L1_2" in by_ref
        l1_nets = topo.component_pin_nets[by_ref["L1_1"].id]
        l2_nets = topo.component_pin_nets[by_ref["L1_2"].id]
        assert l1_nets["1"] == "VIN", f"rot={rot}: L1_1.1 expected VIN, got {l1_nets}"
        assert l1_nets["2"] == "VTAP", f"rot={rot}: L1_1.2 expected VTAP, got {l1_nets}"
        assert l2_nets["1"] == "VTAP", f"rot={rot}: L1_2.1 expected VTAP, got {l2_nets}"
        assert l2_nets["2"] == "0", f"rot={rot}: L1_2.2 expected 0, got {l2_nets}"

    # 4. Frontend symbols.js check
    sym_js = (ROOT / "frontend" / "js" / "symbols.js").read_text(encoding="utf-8")
    assert "ind_tapped" in sym_js
    assert "is_tapped_coil" in sym_js


# ---------------------------------------------------------------------------
# 5. magnetic_detector Integration Test
# ---------------------------------------------------------------------------

def test_magnetic_detector_with_binary_refines_tapped_coil():
    """Verify `detect_magnetic_and_antenna_elements(vg, binary=...)` runs coil pin/tap refinement."""
    binary = np.zeros((300, 300), dtype=np.uint8)
    _draw_vertical_coil(binary, x_base=140, y0=70, n_loops=4, radius=12, bulge="R", axial_leads=45)
    # Center cusp of a 4-loop radius-12 coil (y=70..166) sits cleanly at (140, 118)
    cv2.line(binary, (140, 118), (75, 118), 255, 2)  # Center tap exiting LEFT
    gray = 255 - binary
    vg, _ = vectorize_schematic(gray, binary, min_wire_length=18, gap_bridge=4)
    mag_els = detect_magnetic_and_antenna_elements(vg, binary=binary, gray=gray)
    inds = [e for e in mag_els if e.comp_type == "ind"]
    assert len(inds) == 1, f"Expected 1 inductor from magnetic_detector, got {inds}"
    ind = inds[0]
    assert ind.annotations.get("coil_pins_refined") is True
    assert ind.annotations.get("is_tapped_coil") is True
    assert any(p.get("is_middle_tap") and p.get("side") == "L" for p in ind.ports)


# ---------------------------------------------------------------------------
# 6. Real-Circuit Coil Recognition & Pin/Tap Verification (Pioneer, Yamaha, Toshiba)
# ---------------------------------------------------------------------------

def _run_layer3_on_tile(img_path: Path):
    bgr = cv2.imread(str(img_path))
    assert bgr is not None
    opts = CVOptions()
    gray, binary, _, _, is_dense = _preprocess_vintage_image(bgr, opts)
    h, w = binary.shape[:2]
    work_bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA) if (bgr.shape[1] != w or bgr.shape[0] != h) else bgr
    bg = extract_background_layer(gray, binary, bgr=work_bgr)
    tl = extract_text_layer(bg, enable_ocr=True, is_dense_sheet=is_dense)
    cl = extract_components_layer(bg, tl, is_dense_sheet=is_dense, use_vision_model=True)
    return cl


@pytest.mark.skipif(not (HIRES_TILES / "tile_02_rf_jfet.png").is_file(), reason="SX-550 hires tiles not present")
def test_real_pioneer_rf_and_phono_coils():
    """
    Real Pioneer SX-550 tiles:
      - tile_02_rf_jfet: RF coil T2 outer-edge pins span full coil height (fixing YOLO interior dots!)
      - tile_03_rf_mixer: L1 2.2uH outer-edge pins, ZERO false taps from touching `µ` text!
      - tile_05_fm_if_disc: horizontal L3 18uH crisp left/right axial edge pins, 0 false taps!
      - tile_09_phono_eq_rch: regression guard (no spurious tapped coils on phono EQ).
    """
    cl02 = _run_layer3_on_tile(HIRES_TILES / "tile_02_rf_jfet.png")
    inds02 = [e for e in cl02.elements if e.comp_type == "ind"]
    assert len(inds02) >= 1
    for ind in inds02:
        bx, by, bw, bh = ind.bbox
        assert ind.annotations.get("coil_pins_refined") is True
        p0, p1 = ind.ports[0], ind.ports[1]
        # Outer-edge pins must span >= 80% of the tall coil height (YOLO baseline was only ~36%!)
        assert abs(p1["y"] - p0["y"]) >= 0.80 * bh
        assert ind.annotations.get("is_tapped_coil") is False

    cl03 = _run_layer3_on_tile(HIRES_TILES / "tile_03_rf_mixer.png")
    inds03 = [e for e in cl03.elements if e.comp_type == "ind"]
    assert len(inds03) >= 1
    for ind in inds03:
        assert ind.annotations.get("is_tapped_coil") is False, f"Unexpected false tap on tile_03: {ind.annotations}"
        assert len(ind.ports) == 2

    cl05 = _run_layer3_on_tile(HIRES_TILES / "tile_05_fm_if_disc.png")
    h_inds05 = [e for e in cl05.elements if e.comp_type == "ind" and e.annotations.get("winding_axis") == "H"]
    assert len(h_inds05) >= 1
    l3 = h_inds05[0]
    assert abs(l3.ports[1]["x"] - l3.ports[0]["x"]) >= 0.72 * l3.bbox[2]
    assert abs(l3.ports[1]["y"] - l3.ports[0]["y"]) <= 5.0
    assert l3.annotations.get("is_tapped_coil") is False

    cl09 = _run_layer3_on_tile(HIRES_TILES / "tile_09_phono_eq_rch.png")
    assert all(not e.annotations.get("is_tapped_coil") for e in cl09.elements if e.comp_type == "ind")


@pytest.mark.skipif(
    not (MULTI_BRAND_IMGS / "yamaha_tr_21_driver_l701_out_upper.png").is_file(),
    reason="Multi-brand Yamaha tiles not present",
)
def test_real_yamaha_zobel_tapped_if_and_red_highlight_coils():
    """
    Real Yamaha CR-620 coils:
      - L701 & L702 horizontal output Zobel coils: crisp L/R outer-edge pins, 0 false taps.
      - T101 (`yamaha_tr_05_if_ic101_t101.png`): REAL 3-pin middle-tapped IF coil with
        2 parallel vertical iron core bars on the RIGHT -> detects exact LEFT middle tap,
        0 false taps on core bars!
      - L104 (`yamaha_val_01_if_ic102_disc.png`): bright red highlight stripe crossing L104
        produces ZERO false taps!
    """
    for fname in ("yamaha_tr_21_driver_l701_out_upper.png", "yamaha_tr_22_driver_l702_out_lower.png"):
        cl = _run_layer3_on_tile(MULTI_BRAND_IMGS / fname)
        inds = [e for e in cl.elements if e.comp_type == "ind"]
        assert len(inds) == 1
        ind = inds[0]
        assert ind.annotations.get("winding_axis") == "H"
        assert ind.annotations.get("is_tapped_coil") is False
        assert len(ind.ports) == 2
        assert abs(ind.ports[1]["x"] - ind.ports[0]["x"]) >= 0.75 * ind.bbox[2]
        assert abs(ind.ports[1]["y"] - ind.ports[0]["y"]) <= 4.0

    # Real 3-pin middle-tapped coil Yamaha T101 (with 2 vertical iron core bars on right!)
    cl_t101 = _run_layer3_on_tile(MULTI_BRAND_IMGS / "yamaha_tr_05_if_ic101_t101.png")
    tapped = [e for e in cl_t101.elements if e.comp_type == "ind" and e.annotations.get("is_tapped_coil")]
    assert len(tapped) == 1, f"Expected real middle-tapped coil T101 on yamaha_tr_05, got {cl_t101.elements}"
    t101 = tapped[0]
    assert t101.rotation == "R180"  # Vertical with tap on LEFT
    assert len(t101.ports) == 3
    tap_p = next(p for p in t101.ports if p.get("is_middle_tap"))
    assert tap_p["side"] == "L"
    assert 0.35 <= tap_p["tap_fraction"] <= 0.65

    # Real Yamaha L104 with bright red signal highlight bar crossing middle -> ZERO false taps!
    cl_val1 = _run_layer3_on_tile(MULTI_BRAND_IMGS / "yamaha_val_01_if_ic102_disc.png")
    for ind in (e for e in cl_val1.elements if e.comp_type == "ind"):
        assert ind.annotations.get("is_tapped_coil") is False, f"Red highlight caused false tap: {ind.annotations}"


@pytest.mark.skipif(
    not (NEW_BRAND_IMGS / "train" / "toshiba_sa400_tr_01_rf_frontend.png").is_file(),
    reason="New 1200ppi Toshiba SA-400 tile not present",
)
def test_real_toshiba_sa400_tapped_rf_coil_with_vertical_tuning_arrow():
    """
    Real 1200ppi Toshiba SA-400 RF frontend (`L102`):
      - Mixed end leads (top exits L, bottom exits B) + middle tap exiting L + dashed
        vertical tuning slug arrow on R -> detects exact 3 pins (p0, p1, tap on L)
        with ZERO false taps on the tuning arrow!
    """
    cl = _run_layer3_on_tile(NEW_BRAND_IMGS / "train" / "toshiba_sa400_tr_01_rf_frontend.png")
    tapped = [e for e in cl.elements if e.comp_type == "ind" and e.annotations.get("is_tapped_coil")]
    assert len(tapped) == 1, f"Expected tapped L102 on Toshiba SA-400, got {[e.annotations for e in cl.elements if e.comp_type == 'ind']}"
    l102 = tapped[0]
    assert l102.rotation == "R180"
    assert len(l102.ports) == 3
    assert l102.ports[0]["lead_exit_dir"] == "L"
    assert l102.ports[1]["lead_exit_dir"] == "B"
    tap_p = next(p for p in l102.ports if p.get("is_middle_tap"))
    assert tap_p["side"] == "L"
    assert 0.25 <= tap_p["tap_fraction"] <= 0.55
