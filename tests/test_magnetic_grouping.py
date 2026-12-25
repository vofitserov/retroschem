"""
Unit & integration tests for Phase 4:
  - Fusion cleanup (retired transformer NMS removal) & NN `tap1`/`tap2` wiring
  - Local-to-world tap coordinate transform across all 4 rigid rotations (`R0/R90/R180/R270`)
  - Rare 5+-pin perpendicular spine wire fallback (`TAP3+`)
  - Coupled magnetic grouping, gap-strip core classification (`iron`/`ferrite`/`tuning_slug`/`air`),
    shared-axis alignment, canonical spacing, outward tap clearance, zero core wire crossings,
    and unified SPICE / LTspice `K` coupling export.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

from backend.ltspice_asc import export_ltspice_asc
from backend.models import ComponentModel, NetLabelModel, SchematicModel, WireModel
from backend.netlist import extract_topology, generate_spice_netlist
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.recognition.wires.schema import GraphTraceResult, PinTouch, TraceSegment
from backend.recognition.coils.grouping import (
    classify_core_bar_strip,
    detect_and_annotate_magnetic_groups,
)
from backend.recognition.coils.layout import (
    attach_extra_ind_spine_taps,
    get_magnetic_core_obstacles,
)
from backend.recognition.core import CoilInfo, Element, Pin
from backend.recognition.core.vector_graph import VectorGraph
from backend.vintage_library import (
    GRID_SIZE,
    build_tapped_ind_custom_pins,
    get_component_world_pins,
    snap_to_grid,
    transform_point,
    transform_side,
)
from backend.recognition.coils.tap_probe import compute_ind_tap_geometry
from backend.recognition.stages.fusion import fuse_vision_and_vector_geometry
from backend.vision_model.schema import (
    CLASS_TO_ID,
    VisionDetection,
    VisionKeypoint,
    VisionResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _draw_v_coil(
    img: np.ndarray,
    x_spine: int,
    y0: int,
    n_loops: int = 4,
    r: int = 10,
    *,
    bulge: str = "R",
    thickness: int = 2,
) -> Tuple[int, int, int, int]:
    """Draw a vertical coil of `n_loops` semicircular humps; return tight `(bx, by, bw, bh)`."""
    y1 = y0 + n_loops * (2 * r)
    for k in range(n_loops):
        cy = y0 + r + k * (2 * r)
        if bulge == "R":
            cv2.ellipse(img, (x_spine, cy), (r, r), 0, -90, 90, 255, thickness)
        else:
            cv2.ellipse(img, (x_spine, cy), (r, r), 0, 90, 270, 255, thickness)
    bx0 = min(x_spine, x_spine + (r if bulge == "R" else -r)) - 1
    bx1 = max(x_spine, x_spine + (r if bulge == "R" else -r)) + 1
    return (bx0, y0, bx1 - bx0, y1 - y0)


def _draw_h_coil(
    img: np.ndarray,
    x0: int,
    y_spine: int,
    n_loops: int = 4,
    r: int = 10,
    *,
    bulge: str = "D",
    thickness: int = 2,
) -> Tuple[int, int, int, int]:
    """Draw a horizontal coil of `n_loops` semicircular humps; return tight `(bx, by, bw, bh)`."""
    x1 = x0 + n_loops * (2 * r)
    for k in range(n_loops):
        cx = x0 + r + k * (2 * r)
        if bulge == "D":
            cv2.ellipse(img, (cx, y_spine), (r, r), 0, 0, 180, 255, thickness)
        else:
            cv2.ellipse(img, (cx, y_spine), (r, r), 0, 180, 360, 255, thickness)
    by0 = min(y_spine, y_spine + (r if bulge == "D" else -r)) - 1
    by1 = max(y_spine, y_spine + (r if bulge == "D" else -r)) + 1
    return (x0, by0, x1 - x0, by1 - by0)


def _make_ind_el(
    el_id: str,
    bbox: Tuple[int, int, int, int],
    rotation: str,
    *,
    pins: List[Pin] | None = None,
    taps: List[dict] | None = None,
    refdes: str = "",
) -> Element:
    bx, by, bw, bh = bbox
    axis = "H" if rotation in ("R90", "R270") else "V"
    coil = CoilInfo(
        winding_axis=axis,
        is_tapped_coil=True if taps else None,
        has_center_tap=True if taps else None,
        coil_taps=[dict(t) for t in taps] if taps else None,
    )
    vec_ev: Dict[str, object] = {
        "source": "vision",
        "winding_axis": axis,
    }
    if taps:
        vec_ev["is_tapped_coil"] = True
        vec_ev["has_center_tap"] = True
        vec_ev["coil_taps"] = [dict(t) for t in taps]
    return Element(
        id=el_id,
        comp_type="ind",
        bbox=bbox,
        cx=bx + 0.5 * bw,
        cy=by + 0.5 * bh,
        rotation=rotation,
        confidence=0.90,
        refdes=refdes or None,
        pins=list(pins or []),
        vector_evidence=vec_ev,
        coil=coil,
        extras={"source": "vision"},
    )


def _make_ind_comp(
    comp_id: str,
    refdes: str,
    el: Element,
    px_to_sch,
) -> ComponentModel:
    sx_c, sy_c = px_to_sch(el.cx, el.cy)
    # Center canonical 2-pin ind pins on (sx_c, sy_c)
    pins0 = get_component_world_pins(ComponentModel(id="tmp", refdes="", type="ind", x=0, y=0, rotation=el.rotation))
    mx = 0.5 * (min(p["x"] for p in pins0) + max(p["x"] for p in pins0))
    my = 0.5 * (min(p["y"] for p in pins0) + max(p["y"] for p in pins0))
    x0 = snap_to_grid(sx_c - mx)
    y0 = snap_to_grid(sy_c - my)
    ann = el.to_component_annotations()
    cpins = None
    cbbox = None
    if ann.get("coil_taps"):
        cpins, cbbox = build_tapped_ind_custom_pins(ann["coil_taps"])
    return ComponentModel(
        id=comp_id,
        refdes=refdes,
        type="ind",
        value="10m",
        x=x0,
        y=y0,
        rotation=el.rotation,
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations=ann,
    )


def _wire_crosses_box_interior(w: WireModel, box: Tuple[int, int, int, int]) -> bool:
    ix0, iy0, ix1, iy1 = box
    if w.y1 == w.y2:
        if iy0 < w.y1 < iy1:
            lo, hi = min(w.x1, w.x2), max(w.x1, w.x2)
            return lo < ix1 and hi > ix0
        return False
    if w.x1 == w.x2:
        if ix0 < w.x1 < ix1:
            lo, hi = min(w.y1, w.y2), max(w.y1, w.y2)
            return lo < iy1 and hi > iy0
        return False
    return False


# ---------------------------------------------------------------------------
# 1. Local-to-World Tap Transform & Fusion NN Tap Wiring Across All 4 Rotations
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rot,p0,p1,bulge_vec",
    [
        ("R0",   (200.0, 100.0), (200.0, 200.0), ( 1.0,  0.0)),
        ("R90",  (200.0, 200.0), (100.0, 200.0), ( 0.0,  1.0)),
        ("R180", (200.0, 200.0), (200.0, 100.0), (-1.0,  0.0)),
        ("R270", (100.0, 200.0), (200.0, 200.0), ( 0.0, -1.0)),
    ],
)
def test_standalone_3pin_and_4pin_local_to_world_tap_coords_all_4_rotations(
    rot: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    bulge_vec: Tuple[float, float],
):
    """
    Verify `compute_ind_tap_geometry` and `fuse_vision_and_vector_geometry` wire NN
    `tap1`/`tap2` on BOTH local `"L"` (spine) and `"R"` (bulge) sides with exact
    world exit coordinates matching `transform_point` & `build_tapped_ind_custom_pins`
    across all 4 rigid rotations (`R0`, `R90`, `R180`, `R270`).
    """
    bx_v, by_v = bulge_vec
    ux, uy = (p1[0] - p0[0]) / 100.0, (p1[1] - p0[1]) / 100.0
    # Verify bulge_vec matches `transform_point(1, 0, rot)` exactly
    assert transform_point(1, 0, rot) == (int(bx_v), int(by_v))
    assert transform_point(0, 1, rot) == (int(ux), int(uy))

    # Place tap1 at t=0.35 on local "L" (spine side: -bulge_vec) and tap2 at t=0.70 on local "R" (+bulge_vec)
    tap1_xy = (p0[0] + 35.0 * ux - 12.0 * bx_v, p0[1] + 35.0 * uy - 12.0 * by_v)
    tap2_xy = (p0[0] + 70.0 * ux + 14.0 * bx_v, p0[1] + 70.0 * uy + 14.0 * by_v)

    g1 = compute_ind_tap_geometry(rot, p0, p1, tap1_xy)
    g2 = compute_ind_tap_geometry(rot, p0, p1, tap2_xy)
    assert g1["t"] == pytest.approx(0.35, abs=1e-4)
    assert g1["local_side"] == "L"
    assert g1["world_side"] == transform_side("L", rot)
    assert g2["t"] == pytest.approx(0.70, abs=1e-4)
    assert g2["local_side"] == "R"
    assert g2["world_side"] == transform_side("R", rot)

    # Run full Layer-3 fusion on a 4-pin VisionDetection
    xs = [p0[0], p1[0], tap1_xy[0], tap2_xy[0]]
    ys = [p0[1], p1[1], tap1_xy[1], tap2_xy[1]]
    bbox = (int(min(xs)), int(min(ys)), max(20, int(max(xs) - min(xs))), max(20, int(max(ys) - min(ys))))
    det = VisionDetection(
        class_id=CLASS_TO_ID["ind"],
        comp_type="ind",
        bbox=bbox,
        cx=bbox[0] + 0.5 * bbox[2],
        cy=bbox[1] + 0.5 * bbox[3],
        confidence=0.91,
        rotation=rot,
        keypoints=[
            VisionKeypoint("p0", p0[0], p0[1], 0.96),
            VisionKeypoint("p1", p1[0], p1[1], 0.95),
            VisionKeypoint("tap1", tap1_xy[0], tap1_xy[1], 0.89),
            VisionKeypoint("tap2", tap2_xy[0], tap2_xy[1], 0.86),
        ],
    )
    vg = VectorGraph(width=400, height=400, avg_stroke_width=2.0)
    res = fuse_vision_and_vector_geometry(VisionResult(detections=[det], model_name="v8_02_coils"), vg)
    assert len(res.elements) == 1
    el = res.elements[0]
    assert el.comp_type == "ind"
    assert el.rotation == rot
    assert el.coil is not None
    assert el.coil.is_tapped_coil is True
    taps = el.coil.coil_taps
    assert taps is not None and len(taps) == 2
    assert taps[0]["side"] == "L" and taps[0]["t"] == pytest.approx(0.35, abs=0.01)
    assert taps[1]["side"] == "R" and taps[1]["t"] == pytest.approx(0.70, abs=0.01)

    # Materialize ComponentModel via `build_tapped_ind_custom_pins` and confirm world pins match directions!
    cpins, cbbox = build_tapped_ind_custom_pins(taps)
    comp = ComponentModel(
        id="l1", refdes="L1", type="ind", value="10m",
        x=256, y=256, rotation=rot, custom_pins=cpins, custom_bbox=cbbox,
        annotations=el.to_component_annotations(),
    )
    wp = {p["name"]: p for p in get_component_world_pins(comp)}
    assert set(wp.keys()) == {"1", "2", "TAP1", "TAP2"}
    # Axial direction 1 -> 2 matches (ux, uy)
    ax_dx = wp["2"]["x"] - wp["1"]["x"]
    ax_dy = wp["2"]["y"] - wp["1"]["y"]
    assert (ax_dx * ux + ax_dy * uy) == pytest.approx(80.0)
    # TAP1 exits along -bulge_vec (local "L"), TAP2 exits along +bulge_vec (local "R")
    t1_lat = (wp["TAP1"]["x"] - wp["1"]["x"]) * bx_v + (wp["TAP1"]["y"] - wp["1"]["y"]) * by_v
    t2_lat = (wp["TAP2"]["x"] - wp["1"]["x"]) * bx_v + (wp["TAP2"]["y"] - wp["1"]["y"]) * by_v
    assert t1_lat == pytest.approx(-32.0)
    assert t2_lat == pytest.approx(+32.0)
    assert wp["TAP1"]["side"] == transform_side("L", rot)
    assert wp["TAP2"]["side"] == transform_side("R", rot)


def test_fusion_filters_low_conf_ghost_tap_and_no_longer_absorbs_ind_into_transformer():
    """Verify `<0.30` ghost `tap1`/`tap2` do not create false taps and retired class-4
    `transformer` no longer suppresses overlapping `ind` windings in `fusion.py`."""
    det_2pin = VisionDetection(
        class_id=CLASS_TO_ID["ind"],
        comp_type="ind",
        bbox=(100, 100, 32, 90),
        cx=116.0,
        cy=145.0,
        confidence=0.88,
        rotation="R0",
        keypoints=[
            VisionKeypoint("p0", 110.0, 102.0, 0.95),
            VisionKeypoint("p1", 110.0, 188.0, 0.94),
            VisionKeypoint("tap1", 104.0, 145.0, 0.21),  # Ghost tap below 0.30
            VisionKeypoint("tap2", 0.0, 0.0, 0.03),
        ],
    )
    det_tx_legacy = VisionDetection(
        class_id=CLASS_TO_ID["transformer"],
        comp_type="transformer",
        bbox=(95, 95, 90, 100),
        cx=140.0,
        cy=145.0,
        confidence=0.92,
        rotation="R0",
        keypoints=[],
    )
    vg = VectorGraph(width=400, height=400, avg_stroke_width=2.0)
    res = fuse_vision_and_vector_geometry(
        VisionResult(detections=[det_2pin, det_tx_legacy], model_name="v8_02_coils"),
        vg,
    )
    inds = [e for e in res.elements if e.comp_type == "ind"]
    assert len(inds) == 1
    assert not (inds[0].coil and inds[0].coil.is_tapped_coil)
    assert [p.name for p in inds[0].pins] == ["p0", "p1"]


# ---------------------------------------------------------------------------
# 2. 2-Winding Vertical Iron Transformer (Alignment, Core Check, Zero Crossings, SPICE K)
# ---------------------------------------------------------------------------

def test_2winding_vertical_iron_transformer_grouping_alignment_zero_core_crossings_and_spice():
    """
    2-winding vertical iron-core transformer (`R0` left + `R180` right, slightly misaligned
    vertically in raw pixel space) with twin solid iron core bars in the gap and external
    circuit wires:
      - Grouped into ONE `magnetic_group_id` (`MG1`) with `core_type == "iron"`,
        `magnetic_axis == "V"`, `coupling_k == 0.99`.
      - Core bars masked out during wire tracing -> ZERO primary-secondary shorts!
      - Snapped onto exact shared vertical Y-endpoints & canonical 48u/64u spacing,
        preserving `R0` and `R180`.
      - ZERO wires cross the magnetic core obstacle corridor!
      - Emits ONE unified SPICE `K_MG1` directive in both `.cir` and `.asc`.
    """
    h, w = 360, 440
    img = np.zeros((h, w), dtype=np.uint8)

    # Left winding (R0, bulge R) at spine x=150, y=100..180; right winding (R180, bulge L)
    # slightly staggered vertically at spine x=206, y=108..188
    bb_l = _draw_v_coil(img, x_spine=150, y0=100, n_loops=4, r=10, bulge="R")
    bb_r = _draw_v_coil(img, x_spine=206, y0=108, n_loops=4, r=10, bulge="L")

    # Twin solid iron core bars strictly in the gap between x=160 and x=196
    cv2.line(img, (175, 102), (175, 186), 255, 2)
    cv2.line(img, (181, 102), (181, 186), 255, 2)

    # External wires to primary (left) and secondary (right)
    cv2.line(img, (60, 100), (150, 100), 255, 2)   # Pri top -> left port
    cv2.line(img, (60, 180), (150, 180), 255, 2)   # Pri bot -> left port
    cv2.line(img, (206, 108), (340, 108), 255, 2)  # Sec top -> right port
    cv2.line(img, (206, 188), (340, 188), 255, 2)  # Sec bot -> right port

    el_l = _make_ind_el(
        "ind_pri", bb_l, "R0",
        pins=[
            Pin(name="p0", x=150.0, y=100.0, side="T", source="vision"),
            Pin(name="p1", x=150.0, y=180.0, side="B", source="vision"),
        ],
    )
    el_r = _make_ind_el(
        "ind_sec", bb_r, "R180",
        pins=[
            Pin(name="p0", x=206.0, y=188.0, side="B", source="vision"),
            Pin(name="p1", x=206.0, y=108.0, side="T", source="vision"),
        ],
    )

    # Add simple load resistors on far left and far right so wires are anchored
    cv2.rectangle(img, (50, 100), (70, 180), 255, 2)
    cv2.rectangle(img, (330, 108), (350, 188), 255, 2)
    el_r1 = Element(
        id="r1", comp_type="res", bbox=(50, 100, 20, 80), cx=60.0, cy=140.0, rotation="R0",
        pins=[
            Pin(name="p0", x=60.0, y=100.0, side="T", source="vision"),
            Pin(name="p1", x=60.0, y=180.0, side="B", source="vision"),
        ],
    )
    el_r2 = Element(
        id="r2", comp_type="res", bbox=(330, 108, 20, 80), cx=340.0, cy=148.0, rotation="R0",
        pins=[
            Pin(name="p0", x=340.0, y=108.0, side="T", source="vision"),
            Pin(name="p1", x=340.0, y=188.0, side="B", source="vision"),
        ],
    )
    elements = [el_r1, el_l, el_r, el_r2]

    mag_res = detect_and_annotate_magnetic_groups(elements, binary=img, stroke_w=2.0)
    assert len(mag_res.groups) == 1
    grp = mag_res.groups[0]
    assert grp.group_id == "MG1"
    assert grp.axis == "V"
    assert grp.core_type == "iron"
    assert grp.coupling_k == pytest.approx(0.99)
    assert mag_res.core_bar_mask is not None and np.any(mag_res.core_bar_mask)
    assert el_l.coil is not None and el_l.coil.magnetic_group_id == "MG1"
    assert el_r.coil is not None and el_r.coil.magnetic_group_id == "MG1"

    px_to_sch = lambda px, py: (snap_to_grid(px + 48.0), snap_to_grid(py + 48.0))
    c_r1 = ComponentModel(id="c1", refdes="R1", type="res", value="1k", x=96, y=128, rotation="R0")
    c_l = _make_ind_comp("c2", "L1", el_l, px_to_sch)
    c_r = _make_ind_comp("c3", "L2", el_r, px_to_sch)
    c_r2 = ComponentModel(id="c4", refdes="R2", type="res", value="1k", x=368, y=144, rotation="R0")
    components = [c_r1, c_l, c_r, c_r2]

    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)
    _trace = trace_pin_connectivity(
        no_text_bin=img,
        vg=vg,
        elements=list(elements),
        net_flags=[],
        ocr_tokens=[],
        core_bar_mask=mag_res.core_bar_mask,
    )
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace=_trace,
        comp_elements=elements,
        components=components,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=px_to_sch,
    )

    # Preserved facing rotations + exact shared vertical axis alignment + canonical spacing
    assert c_l.rotation == "R0" and c_r.rotation == "R180"
    wp_l = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_l)}
    wp_r = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_r)}
    assert min(wp_l["1"][1], wp_l["2"][1]) == min(wp_r["1"][1], wp_r["2"][1])
    assert max(wp_l["1"][1], wp_l["2"][1]) == max(wp_r["1"][1], wp_r["2"][1])
    spine_sep = wp_r["1"][0] - wp_l["1"][0]
    assert spine_sep in (48, 64)

    # Zero wires crossing the magnetic core corridor!
    core_obs = get_magnetic_core_obstacles(components)
    assert len(core_obs) == 1
    obs_box = core_obs[0][:4]
    for w_seg in wires:
        assert not _wire_crosses_box_interior(w_seg, obs_box), f"Wire {w_seg} crossed iron core {obs_box}!"

    # Electrical isolation (primary nets disjoint from secondary nets) + unified SPICE K directive!
    sch = SchematicModel(title="V-Iron TX", components=components, wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)
    pri_nets = set(topo.component_pin_nets.get(c_l.id, {}).values())
    sec_nets = set(topo.component_pin_nets.get(c_r.id, {}).values())
    assert len(pri_nets) == 2 and len(sec_nets) == 2
    assert pri_nets.isdisjoint(sec_nets), f"Core bar shorted primary {pri_nets} to secondary {sec_nets}!"

    cir = generate_spice_netlist(sch)
    k_lines = [ln.strip() for ln in cir.splitlines() if ln.strip().upper().startswith("K")]
    assert k_lines == ["K_MG1 L1 L2 0.99"]
    asc = export_ltspice_asc(sch)
    assert "!K_MG1 L1 L2 0.99" in asc


# ---------------------------------------------------------------------------
# 3. 2-Winding Horizontal Ferrite Transformer + Tuning Slug & Air Core Checks
# ---------------------------------------------------------------------------

def test_2winding_horizontal_ferrite_transformer_and_core_style_classifier():
    """
    2-winding horizontal ferrite transformer (`R90` top + `R270` bottom) with dashed
    ferrite core bar in the gap -> grouped `MG1`, `core_type == "ferrite"`, `axis == "H"`,
    aligned shared horizontal endpoints, plus direct checks for `tuning_slug` and `air`.
    """
    h, w = 320, 360
    img = np.zeros((h, w), dtype=np.uint8)
    bb_top = _draw_h_coil(img, x0=100, y_spine=110, n_loops=4, r=10, bulge="D")
    bb_bot = _draw_h_coil(img, x0=108, y_spine=168, n_loops=4, r=10, bulge="U")

    # Dashed horizontal ferrite core bar strictly between y=120 and y=158
    for xd in range(104, 184, 14):
        cv2.line(img, (xd, 139), (xd + 7, 139), 255, 2)

    el_t = _make_ind_el("htop", bb_top, "R90")
    el_b = _make_ind_el("hbot", bb_bot, "R270")
    mag = detect_and_annotate_magnetic_groups([el_t, el_b], binary=img, stroke_w=2.0)
    assert len(mag.groups) == 1
    assert mag.groups[0].axis == "H"
    assert mag.groups[0].core_type == "ferrite"
    assert mag.groups[0].coupling_k == pytest.approx(0.99)

    px_to_sch = lambda px, py: (snap_to_grid(px + 48.0), snap_to_grid(py + 48.0))
    c_t = _make_ind_comp("c1", "L1", el_t, px_to_sch)
    c_b = _make_ind_comp("c2", "L2", el_b, px_to_sch)
    # Run projection with synthetic empty trace to test horizontal shared-axis alignment directly
    trace = GraphTraceResult()
    project_trace_to_schematic_grid(trace, [el_t, el_b], [c_t, c_b], [], [], px_to_sch)
    assert c_t.rotation == "R90" and c_b.rotation == "R270"
    wp_t = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_t)}
    wp_b = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_b)}
    assert min(wp_t["1"][0], wp_t["2"][0]) == min(wp_b["1"][0], wp_b["2"][0])
    assert max(wp_t["1"][0], wp_t["2"][0]) == max(wp_b["1"][0], wp_b["2"][0])
    assert (wp_b["1"][1] - wp_t["1"][1]) in (48, 64)

    # Direct classifier checks: air vs tuning_slug (diagonal arrow crossing gap)
    img_air = np.zeros((240, 240), dtype=np.uint8)
    ba = _draw_v_coil(img_air, x_spine=80, y0=60, n_loops=4, r=10, bulge="R")
    bb = _draw_v_coil(img_air, x_spine=146, y0=60, n_loops=4, r=10, bulge="L")
    ct_air, _, _ = classify_core_bar_strip(img_air, ba, bb, axis="V", stroke_w=2.0)
    assert ct_air == "air"

    img_slug = img_air.copy()
    for yd in range(64, 138, 12):
        cv2.line(img_slug, (113, yd), (113, yd + 6), 255, 2)
    cv2.line(img_slug, (95, 118), (131, 82), 255, 2)  # 45° diagonal tuning arrow crossing core
    ct_slug, _, _ = classify_core_bar_strip(img_slug, ba, bb, axis="V", stroke_w=2.0)
    assert ct_slug == "tuning_slug"


# ---------------------------------------------------------------------------
# 4. 3-Winding IF Cans (Split Secondary & Triple Parallel) -> ONE Unified SPICE K
# ---------------------------------------------------------------------------

def test_3winding_split_secondary_and_triple_parallel_if_cans_unified_group_and_k():
    """
    (A) 3-winding split-secondary IF can (`R0` tapped primary left + 2 coaxial stacked
        `R180` secondaries right): ONE `MG1`, coaxial secondaries share exact X-spine
        without overlap, primary tap clears outward away from core, ONE unified SPICE `K_MG1`.
    (B) 3-winding triple-parallel transformer inside Layer-1 dashed shield box: ONE `MG1`
        across all 3 columns with shared Y-axis and ONE unified SPICE `K_MG1`.
    """
    # (A) Split-secondary IF can
    img_a = np.zeros((380, 320), dtype=np.uint8)
    bb_p = _draw_v_coil(img_a, x_spine=110, y0=80, n_loops=5, r=10, bulge="R")
    bb_s1 = _draw_v_coil(img_a, x_spine=166, y0=82, n_loops=4, r=10, bulge="L")
    bb_s2 = _draw_v_coil(img_a, x_spine=168, y0=176, n_loops=3, r=10, bulge="L")
    # Ferrite core dashes between primary and secondaries
    for yd in range(84, 232, 14):
        cv2.line(img_a, (138, yd), (138, yd + 7), 255, 2)

    # Primary has an ambiguous on-spine tap accidentally initialized to local "R" (into core!)
    el_p = _make_ind_el(
        "pri", bb_p, "R0",
        pins=[
            Pin(name="p0", x=110.0, y=80.0, side="T", source="vision"),
            Pin(name="p1", x=110.0, y=180.0, side="B", source="vision"),
            Pin(name="tap", x=110.0, y=130.0, side="R", lead_exit_dir="R", local_side="R", is_middle_tap=True, source="vision"),
        ],
        taps=[{"name": "tap", "t": 0.50, "side": "R", "world_side": "R", "x": 110.0, "y": 130.0, "lat_px": 0.5}],
    )
    el_s1 = _make_ind_el("sec1", bb_s1, "R180")
    el_s2 = _make_ind_el("sec2", bb_s2, "R180")

    mag_a = detect_and_annotate_magnetic_groups([el_p, el_s1, el_s2], binary=img_a, stroke_w=2.0)
    assert len(mag_a.groups) == 1
    assert set(mag_a.groups[0].member_indices) == {0, 1, 2}
    assert mag_a.groups[0].core_type == "ferrite"
    # Ambiguous inward tap flipped cleanly outward to local "L" (world "L" away from core!)
    assert el_p.coil is not None and el_p.coil.coil_taps is not None and el_p.coil.coil_taps[0]["side"] == "L"

    px_to_sch = lambda px, py: (snap_to_grid(px + 48.0), snap_to_grid(py + 48.0))
    c_p = _make_ind_comp("c1", "L1", el_p, px_to_sch)
    c_s1 = _make_ind_comp("c2", "L2", el_s1, px_to_sch)
    c_s2 = _make_ind_comp("c3", "L3", el_s2, px_to_sch)
    project_trace_to_schematic_grid(GraphTraceResult(), [el_p, el_s1, el_s2], [c_p, c_s1, c_s2], [], [], px_to_sch)

    wp_p = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_p)}
    wp_s1 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_s1)}
    wp_s2 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(c_s2)}
    # Both split secondaries share the EXACT same spine X and do not overlap in Y
    assert wp_s1["1"][0] == wp_s2["1"][0]
    assert min(wp_s2["1"][1], wp_s2["2"][1]) >= max(wp_s1["1"][1], wp_s1["2"][1]) + 16
    # Primary tap exits LEFT (strictly less X than primary spine, away from secondary)
    assert wp_p["TAP"][0] < wp_p["1"][0] < wp_s1["1"][0]

    sch_a = SchematicModel(
        title="Split Sec IF Can",
        components=[c_p, c_s1, c_s2],
        labels=[
            NetLabelModel(id="lp1", name="PRI_A", x=wp_p["1"][0], y=wp_p["1"][1]),
            NetLabelModel(id="lp2", name="PRI_B", x=wp_p["2"][0], y=wp_p["2"][1]),
            NetLabelModel(id="lpt", name="PRI_TAP", x=wp_p["TAP"][0], y=wp_p["TAP"][1]),
            NetLabelModel(id="ls1a", name="SEC1_A", x=wp_s1["1"][0], y=wp_s1["1"][1]),
            NetLabelModel(id="ls1b", name="SEC1_B", x=wp_s1["2"][0], y=wp_s1["2"][1]),
            NetLabelModel(id="ls2a", name="SEC2_A", x=wp_s2["1"][0], y=wp_s2["1"][1]),
            NetLabelModel(id="ls2b", name="SEC2_B", x=wp_s2["2"][0], y=wp_s2["2"][1]),
        ],
    )
    cir_a = generate_spice_netlist(sch_a)
    k_a = [ln.strip() for ln in cir_a.splitlines() if ln.strip().upper().startswith("K")]
    assert k_a == ["K_MG1 L1_1 L1_2 L2 L3 0.99"]

    # (B) Triple-parallel 3-winding IF can enclosed by Layer-1 dashed shield box
    img_b = np.zeros((300, 360), dtype=np.uint8)
    b1 = _draw_v_coil(img_b, x_spine=90, y0=80, n_loops=4, r=10, bulge="R")
    b2 = _draw_v_coil(img_b, x_spine=145, y0=86, n_loops=4, r=10, bulge="L")
    b3 = _draw_v_coil(img_b, x_spine=195, y0=78, n_loops=4, r=10, bulge="L")
    # Solid iron core bars in both gaps + enclosing dashed shield box tracks
    cv2.line(img_b, (117, 82), (117, 162), 255, 2)
    cv2.line(img_b, (169, 82), (169, 162), 255, 2)
    shield_tracks = [
        ("H", 60.0, 65.0, 230.0),
        ("H", 190.0, 65.0, 230.0),
        ("V", 65.0, 60.0, 190.0),
        ("V", 230.0, 60.0, 190.0),
    ]
    e1, e2, e3 = _make_ind_el("w1", b1, "R0"), _make_ind_el("w2", b2, "R180"), _make_ind_el("w3", b3, "R180")
    mag_b = detect_and_annotate_magnetic_groups([e1, e2, e3], binary=img_b, dotted_tracks=shield_tracks, stroke_w=2.0)
    assert len(mag_b.groups) == 1
    assert set(mag_b.groups[0].member_indices) == {0, 1, 2}
    assert mag_b.groups[0].shield_enclosed is True
    assert mag_b.groups[0].core_type == "iron"

    cs_b = [_make_ind_comp("c1", "L1", e1, px_to_sch), _make_ind_comp("c2", "L2", e2, px_to_sch), _make_ind_comp("c3", "L3", e3, px_to_sch)]
    project_trace_to_schematic_grid(GraphTraceResult(), [e1, e2, e3], cs_b, [], [], px_to_sch)
    tops = [min(p["y"] for p in get_component_world_pins(c)) for c in cs_b]
    assert tops[0] == tops[1] == tops[2]
    cir_b = generate_spice_netlist(SchematicModel(title="Triple IF", components=cs_b))
    k_b = [ln.strip() for ln in cir_b.splitlines() if ln.strip().upper().startswith("K")]
    assert k_b == ["K_MG1 L1 L2 L3 0.99"]


# ---------------------------------------------------------------------------
# 5. Rare 5+-Pin Perpendicular Spine Wire Fallback (`TAP3+`)
# ---------------------------------------------------------------------------

def test_rare_5pin_perpendicular_spine_wire_fallback_attaches_tap3_and_rejects_passthrough():
    """
    A 4-pin NN coil (`p0`, `p1`, `tap1` at t=0.25, `tap2` at t=0.50) has:
      - A genuine 3rd perpendicular wire terminating on the spine at t=0.75 (LEFT side, net `N_TAP3`), AND
      - A collinear pass-through crossing wire on net `N_PASS` exiting BOTH sides at t=0.62.
    Verify `attach_extra_ind_spine_taps` attaches ONLY `TAP3` (`t≈0.75`, local `"L"`),
    rebuilds 5-pin `custom_pins` (`1, 2, TAP1, TAP2, TAP3`), rejects the pass-through wire,
    and exports 4 coupled sub-inductors `L1_1 L1_2 L1_3 L1_4`!
    """
    bbox = (140, 100, 28, 120)
    el = _make_ind_el(
        "ind_5pin",
        bbox,
        "R0",
        pins=[
            Pin(name="p0", x=144.0, y=100.0, side="T", source="vision"),
            Pin(name="p1", x=144.0, y=220.0, side="B", source="vision"),
            Pin(name="tap1", x=140.0, y=130.0, side="L", lead_exit_dir="L", local_side="L", tap_fraction=0.25, is_middle_tap=True, source="vision"),
            Pin(name="tap2", x=168.0, y=160.0, side="R", lead_exit_dir="R", local_side="R", tap_fraction=0.50, is_middle_tap=True, source="vision"),
        ],
        taps=[
            {"name": "tap1", "t": 0.25, "side": "L", "world_side": "L", "x": 140.0, "y": 130.0},
            {"name": "tap2", "t": 0.50, "side": "R", "world_side": "R", "x": 168.0, "y": 160.0},
        ],
    )
    px_to_sch = lambda px, py: (snap_to_grid(px + 48.0), snap_to_grid(py + 48.0))
    comp = _make_ind_comp("c1", "L1", el, px_to_sch)

    trace = GraphTraceResult(
        traced_segments=[
            TraceSegment(1, "V", 144.0, 50.0, 144.0, 100.0, 1.0, "N_TOP"),
            TraceSegment(2, "V", 144.0, 220.0, 144.0, 270.0, 1.0, "N_BOT"),
            TraceSegment(3, "H", 80.0, 130.0, 140.0, 130.0, 1.0, "N_T1"),
            TraceSegment(4, "H", 168.0, 160.0, 230.0, 160.0, 1.0, "N_T2"),
            # Genuine 3rd perpendicular spine tap at y=190 (t=0.75) exiting LEFT
            TraceSegment(5, "H", 80.0, 190.0, 140.0, 190.0, 1.0, "N_T3"),
            # Pass-through crossing wire on BOTH sides at y=174 (t=0.62) -> must be REJECTED!
            TraceSegment(6, "H", 70.0, 174.0, 139.0, 174.0, 1.0, "N_PASS"),
            TraceSegment(7, "H", 169.0, 174.0, 240.0, 174.0, 1.0, "N_PASS"),
        ],
        comp_touches={
            0: [
                PinTouch(144.0, 100.0, "N_TOP", "p0", "T", 0, True),
                PinTouch(144.0, 220.0, "N_BOT", "p1", "B", 0, True),
                PinTouch(140.0, 130.0, "N_T1", "tap1", "L", 0, True),
                PinTouch(168.0, 160.0, "N_T2", "tap2", "R", 0, True),
            ]
        },
        net_to_comp_indices={"N_TOP": {0}, "N_BOT": {0}, "N_T1": {0}, "N_T2": {0}},
    )

    added = attach_extra_ind_spine_taps(trace, [el], [comp])
    assert added == 1
    assert [p["name"] for p in comp.custom_pins] == ["1", "2", "TAP1", "TAP2", "TAP3"]
    assert len(comp.annotations["coil_taps"]) == 3
    assert comp.annotations["coil_taps"][2]["t"] == pytest.approx(0.75, abs=0.02)
    assert comp.annotations["coil_taps"][2]["side"] == "L"
    # Verify pass-through net was NOT attached
    touch_nets = {t.net_name for t in trace.comp_touches[0]}
    assert "N_T3" in touch_nets
    assert "N_PASS" not in touch_nets

    wp_5 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(comp)}
    sch_5 = SchematicModel(
        title="5-Pin Spine Fallback",
        components=[comp],
        labels=[
            NetLabelModel(id="l1", name="N_TOP", x=wp_5["1"][0], y=wp_5["1"][1]),
            NetLabelModel(id="l2", name="N_BOT", x=wp_5["2"][0], y=wp_5["2"][1]),
            NetLabelModel(id="lt1", name="N_T1", x=wp_5["TAP1"][0], y=wp_5["TAP1"][1]),
            NetLabelModel(id="lt2", name="N_T2", x=wp_5["TAP2"][0], y=wp_5["TAP2"][1]),
            NetLabelModel(id="lt3", name="N_T3", x=wp_5["TAP3"][0], y=wp_5["TAP3"][1]),
        ],
    )
    cir = generate_spice_netlist(sch_5)
    k_lines = [ln.strip() for ln in cir.splitlines() if ln.strip().upper().startswith("K")]
    assert k_lines == ["K_L1 L1_1 L1_2 L1_3 L1_4 0.99"]


# ---------------------------------------------------------------------------
# 6. Non-Coupled Distant & Blocked Inductors MUST NOT Be Falsely Grouped
# ---------------------------------------------------------------------------

def test_non_coupled_distant_and_intervening_inductors_not_falsely_grouped():
    """
    Verify ZERO false magnetic groups for:
      1. Distant parallel facing inductors separated by > 2.5x winding width.
      2. Facing inductors with an intervening capacitor sitting strictly in the gap.
      3. Same-facing (`R0` + `R0`) coils with no core bar, no shield box, and no shared RefDes.
    """
    img = np.zeros((320, 520), dtype=np.uint8)
    # 1. Distant facing pair (180px apart)
    b_far_a = _draw_v_coil(img, x_spine=60, y0=40, n_loops=4, r=10, bulge="R")
    b_far_b = _draw_v_coil(img, x_spine=260, y0=40, n_loops=4, r=10, bulge="L")
    el_far_a = _make_ind_el("far_a", b_far_a, "R0")
    el_far_b = _make_ind_el("far_b", b_far_b, "R180")
    assert detect_and_annotate_magnetic_groups([el_far_a, el_far_b], binary=img).groups == []

    # 2. Close facing pair blocked by an intervening capacitor right in the middle
    img2 = np.zeros((280, 280), dtype=np.uint8)
    b_blk_a = _draw_v_coil(img2, x_spine=80, y0=80, n_loops=4, r=10, bulge="R")
    b_blk_b = _draw_v_coil(img2, x_spine=145, y0=80, n_loops=4, r=10, bulge="L")
    el_blk_a = _make_ind_el("blk_a", b_blk_a, "R0")
    el_blk_b = _make_ind_el("blk_b", b_blk_b, "R180")
    el_cap = Element(id="c_mid", comp_type="cap", bbox=(105, 105, 16, 30), cx=113.0, cy=120.0, rotation="R0")
    assert detect_and_annotate_magnetic_groups([el_blk_a, el_cap, el_blk_b], binary=img2).groups == []

    # 3. Same-facing (`R0` + `R0`) inductors ~50px apart with NO core bar and NO shield box
    img3 = np.zeros((280, 300), dtype=np.uint8)
    b_same_a = _draw_v_coil(img3, x_spine=80, y0=80, n_loops=4, r=10, bulge="R")
    b_same_b = _draw_v_coil(img3, x_spine=150, y0=80, n_loops=4, r=10, bulge="R")
    el_same_a = _make_ind_el("same_a", b_same_a, "R0", refdes="L101")
    el_same_b = _make_ind_el("same_b", b_same_b, "R0", refdes="L102")
    assert detect_and_annotate_magnetic_groups([el_same_a, el_same_b], binary=img3).groups == []
