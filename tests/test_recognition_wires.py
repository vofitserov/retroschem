"""Unit tests for ``backend.recognition.wires`` modular architecture, strict DAG, facade parity,
and per-module wire tracing behavior.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest

from backend.recognition import wires as wires_pkg
from backend.recognition.wires import (
    ComponentWireProfile,
    DottedDashedResult,
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    analytical_cost,
    body_masks,
    build_analytical_wire_cost_field,
    compute_lattice_stride,
    empty_dotted_dashed_result,
    estimate_wire_stroke_width,
    find_2d_stipple_dot_ids,
    get_component_wire_profile,
    get_element_wire_profile,
    hv_graph,
    lat_to_px,
    net_naming,
    path_verifier,
    profiles,
    px_to_lat,
    repair,
    schema,
    terminal_seeding,
    trace_pin_connectivity,
    tracer,
    voronoi_kruskal,
)
from backend.recognition.core import AnnotatedTextToken, Element, Pin, VectorGraph

REPO_ROOT = Path(__file__).resolve().parent.parent
WIRES_DIR = REPO_ROOT / "backend" / "recognition" / "wires"


# ---------------------------------------------------------------------------
# Helpers for Synthetic Schematic Fixtures
# ---------------------------------------------------------------------------


def _make_vg(h: int, w: int, stroke_w: float = 3.0) -> VectorGraph:
    return VectorGraph(width=w, height=h, avg_stroke_width=stroke_w)


def _make_res_h(eid: str, cx: int, cy: int, w: int = 44, h: int = 18) -> Element:
    x0, y0 = cx - w // 2, cy - h // 2
    return Element(
        id=eid,
        comp_type="res",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R0",
        pins=[
            Pin(name="1", x=float(x0), y=float(cy), side="L", source="vision"),
            Pin(name="2", x=float(x0 + w), y=float(cy), side="R", source="vision"),
        ],
    )


def _make_res_v(eid: str, cx: int, cy: int, w: int = 18, h: int = 44) -> Element:
    x0, y0 = cx - w // 2, cy - h // 2
    return Element(
        id=eid,
        comp_type="res",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R90",
        pins=[
            Pin(name="1", x=float(cx), y=float(y0), side="T", source="vision"),
            Pin(name="2", x=float(cx), y=float(y0 + h), side="B", source="vision"),
        ],
    )


def _draw_wire(bin_img: np.ndarray, gray_img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], t: int = 3) -> None:
    cv2.line(bin_img, p1, p2, 255, t, lineType=cv2.LINE_8)
    cv2.line(gray_img, p1, p2, 20, t, lineType=cv2.LINE_8)


def _draw_body(bin_img: np.ndarray, gray_img: np.ndarray, el: Element, t: int = 2) -> None:
    x0, y0, bw, bh = el.bbox
    cv2.rectangle(bin_img, (x0 + 3, y0 + 3), (x0 + bw - 3, y0 + bh - 3), 255, t)
    cv2.rectangle(gray_img, (x0 + 3, y0 + 3), (x0 + bw - 3, y0 + bh - 3), 20, t)


def _pin_net(res: GraphTraceResult, comp_idx: int, side: str) -> str | None:
    for touch in res.comp_touches.get(comp_idx, []):
        if touch.side == side:
            return touch.net_name
    return None


# ---------------------------------------------------------------------------
# 1. Strict Acyclic DAG & Import Isolation (AST + Subprocess)
# ---------------------------------------------------------------------------


def _collect_wires_import_graph() -> Tuple[Dict[str, Set[str]], List[Tuple[str, str, int]]]:
    """Return ``(intra_pkg_deps, all_imports)`` across ``backend/recognition/wires/*.py``."""
    expected_mods = {p.stem for p in WIRES_DIR.glob("*.py")}
    intra_deps: Dict[str, Set[str]] = {m: set() for m in expected_mods}
    all_imports: List[Tuple[str, str, int]] = []

    for py_file in sorted(WIRES_DIR.glob("*.py")):
        mod_name = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    all_imports.append((mod_name, alias.name, node.lineno))
                    if alias.name.startswith("backend.recognition.wires."):
                        target = alias.name.split(".")[3]
                        if target in expected_mods:
                            intra_deps[mod_name].add(target)
            elif isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    if node.module:
                        target = node.module.split(".")[0]
                        if target in expected_mods:
                            intra_deps[mod_name].add(target)
                        all_imports.append((mod_name, f".{node.module}", node.lineno))
                    else:
                        for alias in node.names:
                            if alias.name in expected_mods:
                                intra_deps[mod_name].add(alias.name)
                            all_imports.append((mod_name, f".{alias.name}", node.lineno))
                else:
                    mod = node.module or ""
                    all_imports.append((mod_name, mod, node.lineno))
                    if mod.startswith("backend.recognition.wires."):
                        target = mod.split(".")[3]
                        if target in expected_mods:
                            intra_deps[mod_name].add(target)
    return intra_deps, all_imports


def test_wires_package_has_expected_modules_and_strict_acyclic_dag() -> None:
    expected = {
        "__init__",
        "schema",
        "profiles",
        "repair",
        "body_masks",
        "hv_graph",
        "analytical_cost",
        "neural_outlines",
        "neural_cost",
        "terminal_seeding",
        "path_verifier",
        "voronoi_kruskal",
        "net_naming",
        "tracer",
    }
    actual = {p.stem for p in WIRES_DIR.glob("*.py")}
    assert actual == expected

    deps, _ = _collect_wires_import_graph()

    # Kahn topological sort verifies strictly zero cycles
    in_deg: Dict[str, int] = {m: 0 for m in expected}
    rev: Dict[str, Set[str]] = defaultdict(set)
    for src, targets in deps.items():
        assert src not in targets, f"Self-import in {src}.py"
        for tgt in targets:
            rev[tgt].add(src)
            in_deg[src] += 1

    queue = deque(sorted(m for m, d in in_deg.items() if d == 0))
    order: List[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in sorted(rev[cur]):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                queue.append(nxt)
    assert len(order) == len(expected), f"Cycle detected in wires DAG! Remaining: {set(expected) - set(order)}"

    # Explicit layer-boundary assertions
    assert deps["schema"] == set()
    assert deps["profiles"] == set()
    assert deps["repair"] == set()
    assert deps["body_masks"] <= {"schema", "profiles"}
    assert deps["hv_graph"] <= {"schema"}
    assert deps["path_verifier"] <= {"schema"}
    assert deps["analytical_cost"] <= {"schema", "body_masks", "hv_graph"}
    assert deps["neural_outlines"] <= {"schema", "repair"}
    assert deps["neural_cost"] <= {"schema", "profiles", "analytical_cost"}
    assert deps["terminal_seeding"] <= {"schema", "profiles", "body_masks"}
    assert deps["voronoi_kruskal"] <= {"schema", "profiles", "path_verifier"}
    assert deps["net_naming"] <= {"schema", "body_masks"}
    assert "tracer" not in deps["analytical_cost"]
    assert "tracer" not in deps["neural_cost"]
    assert "tracer" not in deps["neural_outlines"]
    assert "tracer" not in deps["voronoi_kruskal"]


def test_wires_package_forbids_pipeline_and_legacy_imports() -> None:
    _, all_imports = _collect_wires_import_graph()
    forbidden_substrings = (
        "cv_pipeline",
        "vector_decomp",
        "layers",
        "tiled_layered",
        "pipeline",
        "backend.ocr",
        "external_ports",
        "grid_router",
        "grid_placement",
        "graph_tracer",
        "wire_schema",
        "wire_tracer",
    )
    for mod_name, imp_str, lineno in all_imports:
        for bad in forbidden_substrings:
            assert bad not in imp_str, (
                f"Forbidden import {imp_str!r} (matched {bad!r}) in wires/{mod_name}.py:{lineno}"
            )

    # schema.py must stay lightweight (zero cv2 or scipy runtime imports)
    schema_tree = ast.parse((WIRES_DIR / "schema.py").read_text(encoding="utf-8"))
    for node in schema_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in {"cv2", "scipy"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"cv2", "scipy"}

    # No unnecessary deferred in-function imports inside wires/ (except optional on-demand
    # backend.recognition.wires.neural_cost inside tracer._resolve_wire_cost_field)
    for py_file in sorted(WIRES_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    if isinstance(sub, (ast.Import, ast.ImportFrom)):
                        mod_target = (
                            sub.module
                            if isinstance(sub, ast.ImportFrom)
                            else ",".join(a.name for a in sub.names)
                        )
                        assert py_file.stem == "tracer" and mod_target == "backend.recognition.wires.neural_cost", (
                            f"Unexpected deferred import {mod_target!r} in {py_file.name}:{node.name}"
                        )


def test_wires_import_is_isolated_in_fresh_subprocess() -> None:
    """Importing ``backend.recognition.wires`` must never pull in pipeline, layers, OCR, or vision_model."""
    code = (
        "import sys; "
        "import backend.recognition.wires as w; "
        "bad = [m for m in sys.modules if any(k in m for k in ("
        "'backend.cv_pipeline', 'backend.vector_decomp', "
        "'backend.recognition.pipeline', 'backend.ocr', 'backend.vision_model'))]; "
        "assert not bad, f'Unexpected loaded modules: {bad}'; "
        "assert hasattr(w, 'trace_pin_connectivity') and hasattr(w, 'WireCostField') "
        "and hasattr(w, 'estimate_wire_stroke_width')"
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
# 2. Backward-Compatible Facade Parity & Slimness
# ---------------------------------------------------------------------------


def test_wires_package_schema_slimness_and_retired_facades() -> None:
    assert not (REPO_ROOT / "backend" / "vector_decomp").exists()
    assert not (REPO_ROOT / "backend" / "vision_model" / "wire_field.py").exists()
    schema_loc = len((WIRES_DIR / "schema.py").read_text(encoding="utf-8").splitlines())
    assert 150 <= schema_loc <= 380, f"wires/schema.py should hold schema types only, got {schema_loc} LOC"

    assert wires_pkg.GraphTraceResult is schema.GraphTraceResult
    assert wires_pkg.WireCostField is schema.WireCostField
    assert wires_pkg.PinTouch is PinTouch is schema.PinTouch
    assert wires_pkg.TraceSegment is TraceSegment is schema.TraceSegment
    assert wires_pkg.TracedCrossing is TracedCrossing is schema.TracedCrossing
    assert wires_pkg.TracedJunction is TracedJunction is schema.TracedJunction
    assert wires_pkg.DottedDashedResult is DottedDashedResult is repair.DottedDashedResult
    assert wires_pkg.empty_dotted_dashed_result is empty_dotted_dashed_result is repair.empty_dotted_dashed_result
    assert wires_pkg.estimate_wire_stroke_width is estimate_wire_stroke_width is repair.estimate_wire_stroke_width
    assert wires_pkg.find_2d_stipple_dot_ids is find_2d_stipple_dot_ids is repair.find_2d_stipple_dot_ids
    assert wires_pkg.trace_pin_connectivity is tracer.trace_pin_connectivity
    assert wires_pkg.build_analytical_wire_cost_field is analytical_cost.build_analytical_wire_cost_field
    assert hasattr(body_masks, "_build_component_body_masks")
    assert hasattr(hv_graph, "_detect_hv_crossings_and_junctions")
    assert hasattr(terminal_seeding, "_seed_all_terminals")
    assert hasattr(path_verifier, "_verify_candidate_path")
    assert hasattr(voronoi_kruskal, "_run_voronoi_kruskal_and_rescue")
    assert hasattr(net_naming, "_coalesce_net_segments")


# ---------------------------------------------------------------------------
# 3. Modular Component & End-to-End Wire Tracing Tests
# ---------------------------------------------------------------------------


def test_component_wire_profile_registry_and_geometry_rules() -> None:
    assert wires_pkg.ComponentWireProfile is ComponentWireProfile is profiles.ComponentWireProfile
    assert wires_pkg.get_component_wire_profile is get_component_wire_profile
    assert wires_pkg.get_element_wire_profile is get_element_wire_profile

    res_p = get_component_wire_profile("res")
    assert res_p.body_shape == "axial" and res_p.register_two_pin_orientation is True
    assert res_p.compute_kp_transverse_max_half(60.0) == 20
    assert res_p.compute_diag_zone_pad(40, 20) is None

    cap_p = get_component_wire_profile("polcap")
    assert cap_p.body_shape == "capacitor" and cap_p.compute_plate_expand_max_ext(3.0) == 8

    tx_p = get_component_wire_profile("npn")
    assert tx_p.is_transistor and tx_p.body_shape == "round" and tx_p.rim_roi_pad == 12
    assert tx_p.compute_diag_zone_pad(70, 70) == 10

    diode_p = get_component_wire_profile("diode")
    assert diode_p.compute_diag_zone_pad(36, 36, is_diagonal=False) is None
    assert diode_p.compute_diag_zone_pad(36, 36, is_diagonal=True) == 14

    ic_p = get_component_wire_profile("ic")
    assert ic_p.body_shape == "ic_box" and ic_p.rim_roi_pad == 18 and ic_p.compute_direct_bridge_max_snap(200, 100) == 16.0
    assert get_component_wire_profile("gnd").is_ground
    assert get_component_wire_profile("ext_port").is_ext_port
    assert get_component_wire_profile("ext_port").compute_fallback_body_rect(10, 10, 20, 20, 200, 200) is None
    assert get_component_wire_profile("res").compute_fallback_body_rect(10, 20, 50, 20, 200, 200) == (15, 22, 55, 38)


def test_schema_lattice_coordinate_helpers() -> None:
    assert compute_lattice_stride(1.5) == 2
    assert compute_lattice_stride(3.0) == 3
    assert compute_lattice_stride(6.0) == 4

    r, c = px_to_lat(10.0, 20.0, 3, 40, 40)
    assert (r, c) == (6, 3)
    assert px_to_lat(-5.0, 999.0, 3, 40, 40) == (39, 0)
    x, y = lat_to_px(6, 3, 3, 120, 120)
    assert (x, y) == pytest.approx((10.0, 19.0))


def test_body_masks_cropped_mask_and_component_owner() -> None:
    h, w = 160, 220
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    r1 = _make_res_h("R1", 70, 80)
    r2 = _make_res_h("R2", 160, 80)
    _draw_body(nt, gray, r1)
    _draw_body(nt, gray, r2)

    body_mask, el_masks, two_pin_horiz = body_masks._build_component_body_masks(
        h, w, [r1, r2], [], nt, stroke_w=3.0
    )
    assert len(el_masks) == 2
    assert all(isinstance(m, body_masks._CroppedMask) for m in el_masks)
    assert two_pin_horiz == {0: True, 1: True}
    assert body_mask[80, 70] == 255
    assert body_mask[80, 160] == 255
    assert body_mask[20, 20] == 0

    owner = body_masks._build_comp_owner_image(h, w, el_masks)
    assert int(owner[80, 70]) == 0
    assert int(owner[80, 160]) == 1
    assert int(owner[20, 20]) == -1


def test_hv_graph_and_analytical_cost_crossing_vs_dot_junction() -> None:
    h, w = 260, 260
    stroke_w = 3.0
    vg = _make_vg(h, w, stroke_w=stroke_w)

    # Case A: Bare 4-way crossing (MUST stay insulated)
    nt_cross = np.zeros((h, w), dtype=np.uint8)
    gray_cross = np.full((h, w), 255, dtype=np.uint8)
    r_l = _make_res_h("RL", 45, 130)
    r_r = _make_res_h("RR", 215, 130)
    r_t = _make_res_v("RT", 130, 45)
    r_b = _make_res_v("RB", 130, 215)
    for el in (r_l, r_r, r_t, r_b):
        _draw_body(nt_cross, gray_cross, el)
    _draw_wire(nt_cross, gray_cross, (67, 130), (193, 130), t=3)
    _draw_wire(nt_cross, gray_cross, (130, 67), (130, 193), t=3)

    res_cross = trace_pin_connectivity(
        nt_cross, vg, [r_l, r_r, r_t, r_b], gray=gray_cross, promote_boundary_ports=False
    )
    n_h = _pin_net(res_cross, 0, "R")
    n_v = _pin_net(res_cross, 2, "B")
    assert n_h is not None and n_v is not None
    assert n_h == _pin_net(res_cross, 1, "L")
    assert n_v == _pin_net(res_cross, 3, "T")
    assert n_h != n_v, "Bare 4-way crossing must remain electrically insulated"
    assert len(res_cross.traced_crossings) >= 1

    # Case B: Solid-dot 4-way junction (MUST unify all 4 pins)
    nt_dot = nt_cross.copy()
    gray_dot = gray_cross.copy()
    cv2.circle(nt_dot, (130, 130), 6, 255, -1)
    cv2.circle(gray_dot, (130, 130), 6, 15, -1)

    res_dot = trace_pin_connectivity(
        nt_dot, vg, [r_l, r_r, r_t, r_b], gray=gray_dot, promote_boundary_ports=False
    )
    nets_dot = {
        _pin_net(res_dot, 0, "R"),
        _pin_net(res_dot, 1, "L"),
        _pin_net(res_dot, 2, "B"),
        _pin_net(res_dot, 3, "T"),
    }
    assert len(nets_dot) == 1 and None not in nets_dot
    assert len(res_dot.traced_junctions) >= 1


def test_net_naming_global_rail_classification_and_facade_trace_parity() -> None:
    assert net_naming._is_global_rail_flag_name("GND", False) is True
    assert net_naming._is_global_rail_flag_name("VCC", False) is True
    assert net_naming._is_global_rail_flag_name("+15V", False) is True
    assert net_naming._is_global_rail_flag_name("-12.5V", False) is True
    assert net_naming._is_global_rail_flag_name("6.3V", False) is False
    assert net_naming._is_global_rail_flag_name("OUT_L", False) is False

    h, w = 220, 340
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    r1 = _make_res_h("R1", 70, 110)
    r2 = _make_res_h("R2", 270, 110)
    _draw_body(nt, gray, r1)
    _draw_body(nt, gray, r2)
    _draw_wire(nt, gray, (92, 110), (248, 110), t=3)
    tok = AnnotatedTextToken(
        text="10k", raw_text="10k", cx=170.0, cy=80.0, bbox=(150, 70, 40, 20), score=0.95, role="value"
    )
    vg = _make_vg(h, w, stroke_w=3.0)

    # Build cost field directly and compare modular package vs legacy facade
    body_m, _, _ = body_masks._build_component_body_masks(h, w, [r1, r2], [], nt, 3.0)
    cf = build_analytical_wire_cost_field(
        nt, stroke_w=3.0, comp_elements=[r1, r2], comp_body_mask=body_m, gray=gray, ocr_tokens=[tok]
    )
    assert isinstance(cf, WireCostField)

    res_new = trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, ocr_tokens=[tok], promote_boundary_ports=False, cost_field=cf
    )
    res_pkg = wires_pkg.trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, ocr_tokens=[tok], promote_boundary_ports=False, cost_field=cf
    )
    assert res_new.element_pin_nets == res_pkg.element_pin_nets
    assert res_new.traced_segments == res_pkg.traced_segments
    assert _pin_net(res_new, 0, "R") == _pin_net(res_new, 1, "L")


def test_wire_field_infer_has_zero_recognition_imports_and_no_switch_lat_property() -> None:
    """`wire_field_infer.py` is strictly pure ONNX inference (0 recognition imports),
    and `WireCostField.no_switch_lat` uses exact `(p_cross > 0.5) & (p_junc <= 0.5)` semantics."""
    wfi_path = REPO_ROOT / "backend" / "vision_model" / "wire_field_infer.py"
    tree = ast.parse(wfi_path.read_text(encoding="utf-8"), filename=str(wfi_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "backend.recognition" not in alias.name, f"Forbidden import {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            assert "backend.recognition" not in (node.module or ""), f"Forbidden import {node.module!r}"

    p_cross = np.array([[0.5, 0.51], [0.9, 0.9]], dtype=np.float32)
    p_junc = np.array([[0.0, 0.50], [0.51, 0.49]], dtype=np.float32)
    z = np.zeros((2, 2), dtype=np.float32)
    b = np.zeros((2, 2), dtype=np.bool_)
    cf = WireCostField(
        cost_h=z, cost_v=z, cost_d=z, p_junc=p_junc, p_cross=p_cross,
        ink_support=z, text_mask_lat=b, comp_body_lat=b, origin_hw=(4, 4), stride=2,
    )
    expected = np.array([[False, True], [False, True]], dtype=np.bool_)
    np.testing.assert_array_equal(cf.no_switch_lat, expected)


def test_vectorized_diagonal_edges_and_pass1_pure_root_grids() -> None:
    """Vectorized `_collect_diagonal_edges` and `_build_pass1_pure_root_grids` match exact semantics."""
    rng = np.random.default_rng(19)
    h, w, st = 123, 145, 3
    lh = (h + st - 1) // st
    lw = (w + st - 1) // st
    cell_id = np.arange(lh * lw, dtype=np.int32).reshape(lh, lw)
    cell_id[rng.random((lh, lw)) < 0.25] = -1
    ink_px = rng.random((h, w), dtype=np.float32)
    ink_px[rng.random((h, w)) < 0.08] = np.float32(0.70)
    cf = WireCostField(
        cost_h=np.ones((lh, lw), np.float32),
        cost_v=np.ones((lh, lw), np.float32),
        cost_d=rng.uniform(1.0, 5.0, (lh, lw)).astype(np.float32),
        p_junc=np.zeros((lh, lw), np.float32),
        p_cross=np.zeros((lh, lw), np.float32),
        ink_support=rng.random((lh, lw), dtype=np.float32),
        text_mask_lat=rng.random((lh, lw)) < 0.1,
        comp_body_lat=np.zeros((lh, lw), dtype=np.bool_),
        origin_hw=(h, w),
        stride=st,
        ink_px=ink_px,
    )
    ns = rng.random((lh, lw)) < 0.05
    u_vec: List[np.ndarray] = []
    v_vec: List[np.ndarray] = []
    w_vec: List[np.ndarray] = []
    i_vec: List[np.ndarray] = []
    voronoi_kruskal._collect_diagonal_edges(cell_id, lh * lw, ns, cf, u_vec, v_vec, w_vec, i_vec)

    # Scalar reference verification
    u_ref: List[np.ndarray] = []
    v_ref: List[np.ndarray] = []
    w_ref: List[np.ndarray] = []
    i_ref: List[np.ndarray] = []
    for is_dr, (r0_sl, c0_sl, r1_sl, c1_sl) in (
        (True, (slice(None, -1), slice(None, -1), slice(1, None), slice(1, None))),
        (False, (slice(None, -1), slice(1, None), slice(1, None), slice(None, -1))),
    ):
        ud = cell_id[r0_sl, c0_sl]
        vd = cell_id[r1_sl, c1_sl]
        cd0 = cf.cost_d[r0_sl, c0_sl]
        cd1 = cf.cost_d[r1_sl, c1_sl]
        md = (
            (ud >= 0) & (vd >= 0) & (cd0 < 4.0) & (cd1 < 4.0)
            & (~ns[r0_sl, c0_sl]) & (~ns[r1_sl, c1_sl])
            & (~cf.text_mask_lat[r0_sl, c0_sl]) & (~cf.text_mask_lat[r1_sl, c1_sl])
        )
        rs_m, cs_m = np.nonzero(md)
        keep = []
        for rm, cm in zip(rs_m.tolist(), cs_m.tolist()):
            yb = min(h - 1, (rm + 1) * st)
            xb = min(w - 1, (cm + 1) * st)
            if yb <= 0 or xb <= 0:
                keep.append(False)
                continue
            if is_dr:
                ok = float(ink_px[yb - 1, xb - 1]) >= 0.70 and float(ink_px[yb, xb]) >= 0.70
            else:
                ok = float(ink_px[yb - 1, xb]) >= 0.70 and float(ink_px[yb, xb - 1]) >= 0.70
            keep.append(ok)
        km = np.array(keep, dtype=np.bool_)
        if not np.any(km):
            continue
        uu = ud[rs_m[km], cs_m[km]]
        vv = vd[rs_m[km], cs_m[km]]
        ww = (1.4142135 * 0.5 * (cd0[rs_m[km], cs_m[km]] + cd1[rs_m[km], cs_m[km]]) + 0.5).astype(np.float32)
        s0 = cf.ink_support[r0_sl, c0_sl][rs_m[km], cs_m[km]]
        s1 = cf.ink_support[r1_sl, c1_sl][rs_m[km], cs_m[km]]
        ii = (s0 >= 0.70) & (s1 >= 0.70)
        u_ref.extend([uu, uu + lh * lw])
        v_ref.extend([vv, vv + lh * lw])
        w_ref.extend([ww, ww])
        i_ref.extend([ii, ii])

    for a, b in ((u_vec, u_ref), (v_vec, v_ref), (w_vec, w_ref), (i_vec, i_ref)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    # Verify `_build_pass1_pure_root_grids` across H-only, V-only, agreeing, and conflicting cells
    uf = schema._IntUnionFind()
    for tid in range(6):
        uf.add(tid)
    uf.union(1, 3)  # root 1
    cr = np.array([0, 0, 1, 1, 2], dtype=np.int32)
    cc = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    sup = np.full((3, 2), 0.9, dtype=np.float32)
    sup[2, 0] = 0.2  # below 0.35 -> skipped
    ns_small = np.zeros((3, 2), dtype=np.bool_)
    cf_s = WireCostField(
        cost_h=sup, cost_v=sup, cost_d=sup, p_junc=np.zeros((3, 2), np.float32),
        p_cross=np.zeros((3, 2), np.float32), ink_support=sup,
        text_mask_lat=np.zeros((3, 2), bool), comp_body_lat=np.zeros((3, 2), bool),
        origin_hw=(6, 4), stride=2,
    )
    from scipy.sparse import csr_matrix
    empty = csr_matrix((10, 10), dtype=np.float32)
    lg = schema._LatticeGraph(5, np.full((3, 2), -1, np.int32), cr, cc, empty, empty, ns_small)
    env = schema._TraceEnv(
        cf=cf_s, comp_owner=np.full((6, 4), -1, np.int32),
        comp_body_mask=np.zeros((6, 4), np.uint8), solid_bin=np.zeros((6, 4), np.uint8),
        raw_solid_bin=np.zeros((6, 4), np.uint8), ink_px=np.zeros((6, 4), np.float32),
        text_box_px=np.zeros((6, 4), bool), blocked_px=np.zeros((6, 4), bool),
        blocked_lat=np.zeros((3, 2), bool), no_sw=ns_small, stroke_w=2.0,
    )
    # cells: 0=(1,3 agree->root 1, node 0), 1=(2,-1 -> root 2, node 1),
    #        2=(-1,4 -> root 4, node 2+5=7), 3=(1,4 disagree -> -1), 4=(0,0 low ink -> -1)
    owner1 = np.array([1, 2, -1, 1, 0, 3, -1, 4, 4, 0], dtype=np.int32)
    pr, pn = voronoi_kruskal._build_pass1_pure_root_grids(owner1, lg, env, uf)
    assert pr.tolist() == [[1, 2], [4, -1], [-1, -1]]
    assert pn.tolist() == [[0, 1], [7, -1], [-1, -1]]


def test_vectorized_hv_graph_extract_runs_single_and_multi_track() -> None:
    """Vectorized `_extract_runs_from_axis_mask` extracts single-track and parallel multi-track runs identically."""
    mask = np.zeros((100, 140), dtype=np.uint8)
    # Single-track wire with junction dot bulge
    cv2.line(mask, (10, 20), (120, 20), 255, 3)
    cv2.circle(mask, (60, 20), 5, 255, -1)
    # Multi-track connected parallel wires joined by a tall vertical bridge (rh > max_bus_t + 6)
    cv2.line(mask, (15, 50), (115, 50), 255, 2)
    cv2.line(mask, (15, 80), (115, 80), 255, 2)
    cv2.line(mask, (55, 50), (55, 80), 255, 2)

    segs, next_id = hv_graph._extract_runs_from_axis_mask(
        mask, "H", min_run=10, max_bus_t=16, border_tracks=[], next_id=0
    )
    ys = sorted(round(s.y1, 1) for s in segs)
    assert next_id == len(segs)
    assert len(ys) == 3
    assert abs(ys[0] - 20.0) <= 1.0
    assert abs(ys[1] - 50.0) <= 1.5
    assert abs(ys[2] - 80.0) <= 1.5

    # Also verify `_build_multi_track_col_runs` matches per-column scalar diff on arbitrary boolean ROI
    rng = np.random.default_rng(7)
    roi = rng.random((24, 30)) < 0.35
    roi[:, 4] = False  # empty column
    roi[5:12, 7] = True
    roi[:5, 7] = False
    roi[12:, 7] = False  # single-run column
    col_sums = roi.sum(axis=0, dtype=np.int32)
    non_empty = col_sums > 0
    first = roi.argmax(axis=0)
    last = (roi.shape[0] - 1) - roi[::-1].argmax(axis=0)
    is_single = non_empty & ((last - first + 1) == col_sums)
    got = hv_graph._build_multi_track_col_runs(roi, first, last, non_empty, is_single)
    expected_runs = []
    for dx in range(roi.shape[1]):
        padded = np.zeros(roi.shape[0] + 2, dtype=np.int8)
        padded[1:-1] = roi[:, dx]
        d = np.diff(padded)
        expected_runs.append([(int(s), int(e)) for s, e in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1)])
    assert got == expected_runs
