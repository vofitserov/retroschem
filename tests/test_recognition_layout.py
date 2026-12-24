"""Unit & architecture tests for `backend/recognition/layout` and `s6_layout.py` (Phase 2).

Covers:
  1. Strict DAG isolation, zero deferred in-function imports, and clean subprocess import
     isolation for `backend/recognition/layout/` and `backend/recognition/stages/s6_layout.py`.
  2. Strict separation between pre-routing component placement (`placement.py`) and pure
     Steiner A* routing / wire cleanup / junction & label emission (`router.py`):
       - Canonical `__module__` ownership of placement-mutation vs pure-routing helpers.
       - Two-phase `place_components_on_grid` -> `route_placed_components` parity with
         `project_trace_to_schematic_grid` and strict post-placement immutability of
         placed component `(x, y, rotation, custom_pins)` during routing.
       - Wire-only fallback when `components` is empty, plus `bind_transistor_fn` hook.
  3. Thin backward-compatible facade symbol parity & identity across
     `backend/vector_decomp/grid_placement.py`, `backend/vector_decomp/grid_router.py`,
     and `backend/vector_decomp/graph_tracer.py`.
  4. `s6_layout.py` behavior (`build_line_layer_components`, `route_schematic_grid`,
     orphan `ext_port` pruning, IC pin net binding, `sync_ic_pin_nets`).
"""

from __future__ import annotations

import ast
import copy
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Dict, List, Tuple

from backend.models import ComponentModel
from backend.netlist import extract_topology
from backend.models import SchematicModel
import backend.recognition.layout as layout_pkg
from backend.recognition.layout import (
    AStarRouteResult,
    GridPlacementResult,
    NetRouteSpec,
    enforce_strictly_connected_wires,
    place_components_on_grid,
    project_trace_to_schematic_grid,
    route_placed_components,
    route_schematic_nets_astar,
)
from backend.recognition.layout import placement as layout_placement
from backend.recognition.layout import router as layout_router
from backend.recognition.stages import s6_layout
from backend.vector_decomp import graph_tracer, grid_placement, grid_router
from backend.vector_decomp.external_ports import ExternalPort
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.wire_schema import GraphTraceResult, PinTouch, TraceSegment
from backend.vintage_library import get_world_pins, snap_to_grid

REPO_ROOT = Path(__file__).resolve().parents[1]
LAYOUT_DIR = REPO_ROOT / "backend" / "recognition" / "layout"
S6_LAYOUT_PATH = REPO_ROOT / "backend" / "recognition" / "stages" / "s6_layout.py"
FACADE_PLACEMENT_PATH = REPO_ROOT / "backend" / "vector_decomp" / "grid_placement.py"
FACADE_ROUTER_PATH = REPO_ROOT / "backend" / "vector_decomp" / "grid_router.py"


def _parse_imports(path: Path) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level
            mod = node.module or ""
            found.append(f"{prefix}{mod}")
            for alias in node.names:
                found.append(f"{prefix}{mod}.{alias.name}" if mod else f"{prefix}{alias.name}")
    return found


def _find_deferred_imports(path: Path) -> List[Tuple[str, int]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    deferred: List[Tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    deferred.append((node.name, child.lineno))
    return deferred


# ---------------------------------------------------------------------------
# 1. Strict DAG Isolation & Zero Deferred Imports
# ---------------------------------------------------------------------------


def test_layout_package_obeys_strict_dag_and_zero_deferred_imports():
    """`backend/recognition/layout/` must have zero forbidden imports, zero deferred
    in-function imports, and strict one-way `router -> placement` dependency."""
    forbidden = (
        "cv_pipeline",
        "vector_decomp.layers",
        "vector_decomp.tiled_layered",
        "recognition.pipeline",
        "recognition.tiling",
        "recognition.stages",
        "ocr_annotator",
        "backend.ocr",
        "vision_model",
        "graph_tracer",
        "grid_placement",
        "grid_router",
    )
    py_files = sorted(LAYOUT_DIR.glob("*.py"))
    assert [p.name for p in py_files] == ["__init__.py", "placement.py", "router.py"]

    for path in py_files:
        imports = _parse_imports(path)
        for imp in imports:
            for bad in forbidden:
                assert bad not in imp, f"{path.name} imports forbidden module {imp!r}"
        deferred = _find_deferred_imports(path)
        assert not deferred, f"{path.name} has deferred in-function imports: {deferred}"

    # placement.py must NEVER depend on router.py, netlist, or wire/junction/label models
    placement_imports = _parse_imports(LAYOUT_DIR / "placement.py")
    for imp in placement_imports:
        assert "router" not in imp, f"placement.py must not import router: {imp!r}"
        assert "backend.netlist" not in imp, f"placement.py must not import netlist: {imp!r}"
        for wire_model in ("WireModel", "JunctionModel", "NetLabelModel"):
            assert wire_model not in imp, f"placement.py must not import {wire_model}: {imp!r}"

    # s6_layout.py imports directly from backend.recognition.layout, not graph_tracer/grid_router
    s6_imports = _parse_imports(S6_LAYOUT_PATH)
    assert any("backend.recognition.layout" in imp for imp in s6_imports)
    for bad in ("graph_tracer", "grid_placement", "grid_router", "cv_pipeline", "layers", "tiled_layered"):
        assert not any(bad in imp for imp in s6_imports), f"s6_layout.py should not import {bad}"
    assert _find_deferred_imports(S6_LAYOUT_PATH) == []


def test_layout_import_is_isolated_in_fresh_subprocess():
    """Importing `backend.recognition.layout` in a clean interpreter must not load legacy
    facades, pipeline orchestrators, OCR, or vision model modules."""
    code = (
        "import sys; "
        "import backend.recognition.layout as lay; "
        "loaded = [m for m in sys.modules if any(b in m for b in ("
        "'backend.cv_pipeline', 'backend.vector_decomp.layers', 'backend.vector_decomp.tiled_layered', "
        "'backend.vector_decomp.graph_tracer', 'backend.vector_decomp.grid_placement', "
        "'backend.vector_decomp.grid_router', 'backend.recognition.pipeline', "
        "'backend.ocr', 'backend.vision_model'))]; "
        "assert not loaded, f'Unexpected modules pulled in: {loaded}'; "
        "assert hasattr(lay, 'place_components_on_grid') and hasattr(lay, 'route_placed_components')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Placement-vs-Routing Ownership & Two-Phase Separation
# ---------------------------------------------------------------------------


def test_canonical_module_ownership_placement_vs_router():
    """All component-mutation helpers belong to `placement.py`; all pure routing, wire
    cleanup, junction, and label helpers belong to `router.py`."""
    placement_owned = (
        layout_placement.place_components_on_grid,
        layout_placement._align_component_orientations_to_trace,
        layout_placement._bind_transistor_pins,
        layout_placement._align_components_to_wire_tracks,
        layout_placement._reconcile_partial_border_components,
        layout_placement._resolve_grid_pin_collisions,
        layout_placement._separate_overlapping_2pin_bodies,
        layout_placement._index_projected_pins,
        layout_placement._assign_component_pin_nets,
        layout_placement._build_snapped_wire_tracks,
    )
    for fn in placement_owned:
        assert fn.__module__ == "backend.recognition.layout.placement", f"{fn.__name__} in {fn.__module__}"

    router_owned = (
        layout_router.route_schematic_nets_astar,
        layout_router.route_placed_components,
        layout_router.project_trace_to_schematic_grid,
        layout_router.enforce_strictly_connected_wires,
        layout_router._GridWireIndex,
        layout_router._ElbowStraightener,
        layout_router._LabelEmitter,
        layout_router._emit_clean_same_net_junctions,
        layout_router._verify_zero_cross_net_shorts,
    )
    for obj in router_owned:
        assert obj.__module__ == "backend.recognition.layout.router", f"{obj.__name__} in {obj.__module__}"


def _build_separation_fixture() -> Tuple[GraphTraceResult, List[DetectedElement], List[ComponentModel]]:
    """Build a scene exercising placement mutations (overlapping collinear diodes +
    border-clipped 2-lead transistor + off-track resistor) before A* routing."""
    d1 = ComponentModel(id="d1", refdes="D1", type="diode", value="1S1555", x=288, y=224, rotation="R0")
    d2 = ComponentModel(id="d2", refdes="D2", type="diode", value="1S1555", x=288, y=256, rotation="R0")
    r_top = ComponentModel(id="r1", refdes="R1", type="res", value="10k", x=144, y=160, rotation="R270")
    r_mid = ComponentModel(id="r2", refdes="R2", type="res", value="10k", x=416, y=272, rotation="R270")
    r_bot = ComponentModel(id="r3", refdes="R3", type="res", value="10k", x=144, y=352, rotation="R270")
    q1 = ComponentModel(id="q1", refdes="Q1", type="npn", value="2SC", x=560, y=224, rotation="R180")
    r_q = ComponentModel(id="rq", refdes="R4", type="res", value="4.7k", x=688, y=224, rotation="R270")

    comps = [d1, d2, r_top, r_mid, r_bot, q1, r_q]
    els = [
        DetectedElement(id="e_d1", comp_type="diode", bbox=(292, 224, 24, 64), cx=304.0, cy=256.0, rotation="R0"),
        DetectedElement(id="e_d2", comp_type="diode", bbox=(292, 256, 24, 64), cx=304.0, cy=288.0, rotation="R0"),
        DetectedElement(id="e_r1", comp_type="res", bbox=(160, 148, 80, 24), cx=200.0, cy=160.0, rotation="R270"),
        DetectedElement(id="e_r2", comp_type="res", bbox=(432, 260, 80, 24), cx=472.0, cy=272.0, rotation="R270"),
        DetectedElement(id="e_r3", comp_type="res", bbox=(160, 340, 80, 24), cx=200.0, cy=352.0, rotation="R270"),
        DetectedElement(
            id="e_q1",
            comp_type="npn",
            bbox=(512, 160, 64, 80),
            cx=544.0,
            cy=200.0,
            rotation="R180",
            ports=[
                {"name": "B", "x": 572.0, "y": 200.0, "side": "R", "conf": 0.98, "source": "vision"},
                {"name": "C", "x": 544.0, "y": 176.0, "side": "T", "conf": 0.36, "source": "vision"},
            ],
            annotations={"body_ring": [544.0, 200.0, 28.0, 6.0]},
        ),
        DetectedElement(id="e_rq", comp_type="res", bbox=(704, 196, 80, 24), cx=744.0, cy=208.0, rotation="R270"),
    ]
    segs = [
        TraceSegment(id=1, orient="H", x1=240.0, y1=160.0, x2=304.0, y2=160.0, hw=2.0, net_name="N_TOP"),
        TraceSegment(id=2, orient="H", x1=304.0, y1=272.0, x2=432.0, y2=272.0, hw=2.0, net_name="N_MID"),
        TraceSegment(id=3, orient="H", x1=240.0, y1=352.0, x2=304.0, y2=352.0, hw=2.0, net_name="N_BOT"),
        TraceSegment(id=4, orient="H", x1=576.0, y1=208.0, x2=704.0, y2=208.0, hw=2.0, net_name="N_QB"),
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [PinTouch(304.0, 224.0, "N_TOP", "A", "T", 0, True), PinTouch(304.0, 288.0, "N_MID", "K", "B", 0, True)],
            1: [PinTouch(304.0, 256.0, "N_MID", "A", "T", 0, True), PinTouch(304.0, 320.0, "N_BOT", "K", "B", 0, True)],
            2: [PinTouch(240.0, 160.0, "N_TOP", "p1", "R", 0, True)],
            3: [PinTouch(432.0, 272.0, "N_MID", "p0", "L", 0, True)],
            4: [PinTouch(240.0, 352.0, "N_BOT", "p1", "R", 0, True)],
            5: [PinTouch(572.0, 200.0, "N_QB", "B", "R", 0, True), PinTouch(544.0, 176.0, "N_TOP", "C", "T", 0, True)],
            6: [PinTouch(704.0, 208.0, "N_QB", "p0", "L", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={
            "N_TOP": {0, 2, 5},
            "N_MID": {0, 1, 3},
            "N_BOT": {1, 4},
            "N_QB": {5, 6},
        },
        two_pin_is_horiz={0: False, 1: False, 2: True, 3: True, 4: True, 6: True},
    )
    return trace, els, comps


def test_placement_runs_strictly_before_pure_routing_with_bit_identical_outputs():
    """`place_components_on_grid` performs all component placement mutations up front;
    `route_placed_components` never mutates placed non-ext_port components and produces
    outputs bit-identical to `project_trace_to_schematic_grid`."""
    px_to_sch = lambda x, y: (snap_to_grid(x), snap_to_grid(y))

    # Run 1: explicit two-phase placement -> routing
    trace_a, els_a, comps_a = _build_separation_fixture()
    before_coords = [(c.x, c.y, c.rotation) for c in comps_a]
    placement = place_components_on_grid(
        trace=trace_a,
        comp_elements=els_a,
        components=comps_a,
        px_to_sch=px_to_sch,
    )
    assert isinstance(placement, GridPlacementResult)

    # Placement phase separated overlapping diodes d1/d2 cleanly!
    p_d1 = {wp["name"]: (int(wp["x"]), int(wp["y"])) for wp in get_world_pins(comps_a[0].type, comps_a[0].x, comps_a[0].y, comps_a[0].rotation)}
    p_d2 = {wp["name"]: (int(wp["x"]), int(wp["y"])) for wp in get_world_pins(comps_a[1].type, comps_a[1].x, comps_a[1].y, comps_a[1].rotation)}
    assert max(p_d1["A"][1], p_d1["K"][1]) <= min(p_d2["A"][1], p_d2["K"][1])
    after_placement_state = [(c.x, c.y, c.rotation, copy.deepcopy(c.custom_pins)) for c in comps_a]
    assert [(c.x, c.y, c.rotation) for c in comps_a] != before_coords

    wires_a, juncs_a, labels_a = route_placed_components(
        trace=trace_a,
        components=comps_a,
        placement=placement,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=px_to_sch,
    )

    # Routing phase must NOT mutate any placed component's (x, y, rotation, custom_pins)!
    after_routing_state = [(c.x, c.y, c.rotation, copy.deepcopy(c.custom_pins)) for c in comps_a]
    assert after_routing_state == after_placement_state

    # Run 2: unified `project_trace_to_schematic_grid` must match bit-for-bit
    trace_b, els_b, comps_b = _build_separation_fixture()
    wires_b, juncs_b, labels_b = project_trace_to_schematic_grid(
        trace=trace_b,
        comp_elements=els_b,
        components=comps_b,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=px_to_sch,
    )
    assert [c.model_dump() for c in comps_a] == [c.model_dump() for c in comps_b]
    assert [w.model_dump() for w in wires_a] == [w.model_dump() for w in wires_b]
    assert [j.model_dump() for j in juncs_a] == [j.model_dump() for j in juncs_b]
    assert [l.model_dump() for l in labels_a] == [l.model_dump() for l in labels_b]


def test_wire_only_empty_components_and_bind_transistor_hook():
    """Empty-components wire-only fallback and `bind_transistor_fn` injection both work cleanly."""
    px_to_sch = lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    trace_empty = GraphTraceResult(
        traced_segments=[
            TraceSegment(id=1, orient="H", x1=64.0, y1=128.0, x2=256.0, y2=128.0, hw=2.0, net_name="N1"),
            TraceSegment(id=2, orient="V", x1=160.0, y1=128.0, x2=160.0, y2=240.0, hw=2.0, net_name="N1"),
        ],
    )
    pl = place_components_on_grid(trace_empty, [], [], px_to_sch)
    assert pl.comp_pin_tnet == {} and pl.ic_world_boxes == [] and len(pl.seg_grid_map) == 2
    wires_1, juncs_1, labels_1 = route_placed_components(
        trace=trace_empty, components=[], placement=pl, net_flags=[], ocr_tokens=[], px_to_sch=px_to_sch
    )
    wires_2, juncs_2, labels_2 = project_trace_to_schematic_grid(trace_empty, [], [], [], [], px_to_sch)
    assert [w.model_dump() for w in wires_1] == [w.model_dump() for w in wires_2]
    assert [j.model_dump() for j in juncs_1] == [j.model_dump() for j in juncs_2]
    assert [l.model_dump() for l in labels_1] == [l.model_dump() for l in labels_2]
    assert len(wires_1) == 2 and len(juncs_1) == 1

    # Custom `bind_transistor_fn` hook propagates cleanly through `place_components_on_grid`
    called = {"n": 0}

    def _spy_bind(*args, **kwargs):
        called["n"] += 1
        return layout_placement._bind_transistor_pins(*args, **kwargs)

    el_q = DetectedElement(id="q1", comp_type="npn", bbox=(40, 40, 40, 40), cx=60.0, cy=60.0)
    comp_q = ComponentModel(id="q1", type="npn", refdes="Q1", x=160, y=160, rotation="R0")
    tr_q = GraphTraceResult(
        comp_elements=[el_q],
        comp_touches={0: [PinTouch(x=40.0, y=60.0, net_name="NB", port_name="B", from_keypoint=True)]},
    )
    place_components_on_grid(tr_q, [el_q], [comp_q], px_to_sch, bind_transistor_fn=_spy_bind)
    assert called["n"] == 1


# ---------------------------------------------------------------------------
# 3. Thin Facade Symbol Parity & Identity
# ---------------------------------------------------------------------------


def test_legacy_facades_are_thin_and_preserve_every_symbol_identity():
    """`grid_placement.py` and `grid_router.py` must be thin re-export facades preserving
    exact object identity for every historical public and private symbol."""
    gp_loc = len(FACADE_PLACEMENT_PATH.read_text(encoding="utf-8").splitlines())
    gr_loc = len(FACADE_ROUTER_PATH.read_text(encoding="utf-8").splitlines())
    assert gp_loc <= 130, f"grid_placement.py facade too large: {gp_loc} LOC"
    assert gr_loc <= 110, f"grid_router.py facade too large: {gr_loc} LOC"

    # Placement symbols on grid_placement facade -> exact identity with layout.placement
    placement_syms = (
        "GridPlacementResult",
        "SchPt",
        "_FLIP_180",
        "_ProjectedPinIndex",
        "_WireTrackAligner",
        "_align_component_orientations_to_trace",
        "_align_components_to_wire_tracks",
        "_align_ext_ports_to_tracks",
        "_align_transistors_to_tracks",
        "_align_two_pin_orientation",
        "_align_two_pins_to_tracks",
        "_anchor_ic_pins_to_tracks",
        "_assign_2pin_along_world_axis",
        "_assign_3pin_crystal_pins",
        "_assign_axial_plus_side_pins",
        "_assign_component_pin_nets",
        "_assign_custom_ic_pins",
        "_assign_named_keypoint_touches",
        "_assign_remaining_pins_by_geometry",
        "_assign_touches_to_world_pins",
        "_bind_transistor_pins",
        "_build_snapped_wire_tracks",
        "_index_projected_pins",
        "_is_anchored_net",
        "_pt_to_segment_dist",
        "_reconcile_partial_border_components",
        "_resolve_grid_pin_collisions",
        "_separate_overlapping_2pin_bodies",
        "_set_rotation_preserving_pin_midpoint",
        "_transistor_track_shift",
        "_two_pin_track_shift",
        "place_components_on_grid",
    )
    for name in placement_syms:
        assert getattr(grid_placement, name) is getattr(layout_placement, name), f"grid_placement.{name} mismatch"

    # Moved wire/junction/label symbols still re-exported on grid_placement facade -> layout.router
    moved_to_router_syms = (
        "_ElbowStraightener",
        "_GridWireIndex",
        "_LabelEmitter",
        "_axis_of",
        "_choose_emit_net_names",
        "_drop_net_merging_labels",
        "_emit_clean_same_net_junctions",
        "_emit_ground_labels",
        "_emit_net_flag_labels",
        "_fast_indexed_point_to_net",
        "_index_pin_outward_axes",
        "_label_floating_custom_pins",
        "_label_split_net_clusters",
        "_merge_1d_intervals",
        "_planarize_net_segments",
        "_pt_on_same_net_adj",
        "_reconstruct_maximal_wires",
        "_snap_flag_label_point",
        "enforce_strictly_connected_wires",
    )
    for name in moved_to_router_syms:
        assert getattr(grid_placement, name) is getattr(layout_router, name), f"grid_placement.{name} mismatch"

    # Router symbols on grid_router facade -> layout.router (+ moved placement helpers -> layout.placement)
    router_syms = (
        "AStarRouteResult",
        "GridPt",
        "NetRouteSpec",
        "SchPt",
        "_AXIS_H",
        "_AXIS_V",
        "_CorridorField",
        "_DIR_TO_VEC",
        "_OPPOSITE_DIR",
        "_ObstacleMap",
        "_RouterOccupancy",
        "_astar_connect_to_terminal",
        "_build_net_route_specs",
        "_collect_pin_outward_sides_and_soft_interiors",
        "_compute_net_bbox_g",
        "_nudge_anchor_off_obstacles",
        "_pin_exit_penalty",
        "_project_wire_only_fallback",
        "_pt_to_orth_seg_dist",
        "_route_single_net_steiner",
        "_split_global_rail_into_spatial_clusters",
        "_step_dir_label",
        "_to_grid",
        "_to_sch",
        "_verify_zero_cross_net_shorts",
        "project_trace_to_schematic_grid",
        "route_placed_components",
        "route_schematic_nets_astar",
    )
    for name in router_syms:
        assert getattr(grid_router, name) is getattr(layout_router, name), f"grid_router.{name} mismatch"
    assert grid_router._reconcile_partial_border_components is layout_placement._reconcile_partial_border_components
    assert grid_router._separate_overlapping_2pin_bodies is layout_placement._separate_overlapping_2pin_bodies

    # Package & graph_tracer identity checks
    assert layout_pkg.place_components_on_grid is layout_placement.place_components_on_grid
    assert layout_pkg.route_placed_components is layout_router.route_placed_components
    assert layout_pkg.project_trace_to_schematic_grid is layout_router.project_trace_to_schematic_grid
    assert layout_pkg.route_schematic_nets_astar is layout_router.route_schematic_nets_astar
    assert layout_pkg.NetRouteSpec is NetRouteSpec
    assert layout_pkg.AStarRouteResult is AStarRouteResult
    assert layout_pkg.enforce_strictly_connected_wires is enforce_strictly_connected_wires
    assert graph_tracer._project_trace_to_schematic_grid is layout_router.project_trace_to_schematic_grid
    assert graph_tracer._GridWireIndex is layout_router._GridWireIndex
    assert graph_tracer._ElbowStraightener is layout_router._ElbowStraightener
    assert graph_tracer.enforce_strictly_connected_wires is layout_router.enforce_strictly_connected_wires


# ---------------------------------------------------------------------------
# 4. `s6_layout.py` Behavior
# ---------------------------------------------------------------------------


def test_s6_layout_build_route_prune_and_sync_ic_pin_nets():
    """`s6_layout` places components, routes directly via `backend.recognition.layout`,
    prunes orphan `ext_port`s, binds traced IC pin nets, and syncs final topology nets."""
    px_to_sch = lambda x, y: (snap_to_grid(x), snap_to_grid(y))

    el_ic = DetectedElement(
        id="e_ic",
        comp_type="ic",
        bbox=(160, 160, 128, 96),
        cx=224.0,
        cy=208.0,
        rotation="R0",
        annotations={
            "ic_pins": [
                {"pin": "1", "side": "L", "x": 160.0, "y": 192.0, "connected": True},
                {"pin": "2", "side": "R", "x": 288.0, "y": 192.0, "connected": True},
            ]
        },
    )
    el_r1 = DetectedElement(id="e_r1", comp_type="res", bbox=(368, 180, 80, 24), cx=408.0, cy=192.0, rotation="R270")
    ep_connected = ExternalPort(x=96.0, y=192.0, pin_number="1", label_name="IN_1", edge_side="L", wire_dir="R")
    ep_orphan = ExternalPort(x=640.0, y=480.0, pin_number="2", label_name="NC_2", edge_side="R", wire_dir="L")

    comps, comp_els, ext_start = s6_layout.build_line_layer_components(
        [el_ic, el_r1],
        [ep_connected, ep_orphan],
        px_to_sch=px_to_sch,
        grid_scale=1.0,
        offset_x=0.0,
        offset_y=0.0,
    )
    assert ext_start == 2
    assert sorted(c.type for c in comps[:ext_start]) == ["ic", "res"]
    assert [c.type for c in comps[ext_start:]] == ["ext_port", "ext_port"]

    # Wire IC.1 <-> ep_connected (IN_1) and IC.2 <-> R1.1 (N_SIG); leave ep_orphan unwired
    ic_idx = next(i for i, c in enumerate(comps) if c.type == "ic")
    r1_idx = next(i for i, c in enumerate(comps) if c.type == "res")
    ep_conn_idx = ext_start
    trace = GraphTraceResult(
        comp_touches={
            ic_idx: [
                PinTouch(160.0, 192.0, "IN_1", "pin1", "L", 0, True),
                PinTouch(288.0, 192.0, "N_SIG", "pin2", "R", 0, True),
            ],
            r1_idx: [PinTouch(368.0, 192.0, "N_SIG", "p0", "L", 0, True)],
            ep_conn_idx: [PinTouch(96.0, 192.0, "IN_1", "1", "R", 0, True)],
        },
        traced_segments=[
            TraceSegment(id=1, orient="H", x1=96.0, y1=192.0, x2=160.0, y2=192.0, hw=2.0, net_name="IN_1"),
            TraceSegment(id=2, orient="H", x1=288.0, y1=192.0, x2=368.0, y2=192.0, hw=2.0, net_name="N_SIG"),
        ],
        comp_elements=comp_els,
        net_to_comp_indices={"IN_1": {ic_idx, ep_conn_idx}, "N_SIG": {ic_idx, r1_idx}},
        two_pin_is_horiz={r1_idx: True},
    )

    comps_out, els_out, wires, juncs, labels = s6_layout.route_schematic_grid(
        trace=trace,
        comp_elements=comp_els,
        components=comps,
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=px_to_sch,
        ext_port_start_idx=ext_start,
    )
    # Orphan ext_port was pruned while connected ext_port survived!
    assert sorted(c.type for c in comps_out) == ["ext_port", "ic", "res"]
    assert len(els_out) == 3
    assert len(wires) >= 2

    # Final topology sync updates `ic_pins[*]['net']` cleanly
    topo = extract_topology(SchematicModel(components=comps_out, wires=wires, junctions=juncs, labels=labels))
    s6_layout.sync_ic_pin_nets(comps_out, topo)
    ic_comp = next(c for c in comps_out if c.type == "ic")
    pin_nets_by_num: Dict[str, str] = {str(ip["pin"]): str(ip.get("net", "")) for ip in ic_comp.annotations["ic_pins"]}
    assert pin_nets_by_num["1"] == topo.component_pin_nets[ic_comp.id]["1"]
    assert pin_nets_by_num["2"] == topo.component_pin_nets[ic_comp.id]["2"]
    assert pin_nets_by_num["1"] != pin_nets_by_num["2"]
