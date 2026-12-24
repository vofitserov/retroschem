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
    hv_graph,
    lat_to_px,
    net_naming,
    path_verifier,
    px_to_lat,
    schema,
    terminal_seeding,
    trace_pin_connectivity,
    tracer,
    voronoi_kruskal,
)
from backend.vector_decomp import graph_tracer, wire_schema, wire_tracer
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph

REPO_ROOT = Path(__file__).resolve().parent.parent
WIRES_DIR = REPO_ROOT / "backend" / "recognition" / "wires"


# ---------------------------------------------------------------------------
# Helpers for Synthetic Schematic Fixtures
# ---------------------------------------------------------------------------


def _make_vg(h: int, w: int, stroke_w: float = 3.0) -> VectorGraph:
    return VectorGraph(width=w, height=h, avg_stroke_width=stroke_w)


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


def _draw_wire(bin_img: np.ndarray, gray_img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], t: int = 3) -> None:
    cv2.line(bin_img, p1, p2, 255, t, lineType=cv2.LINE_8)
    cv2.line(gray_img, p1, p2, 20, t, lineType=cv2.LINE_8)


def _draw_body(bin_img: np.ndarray, gray_img: np.ndarray, el: DetectedElement, t: int = 2) -> None:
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
        "body_masks",
        "hv_graph",
        "analytical_cost",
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
    assert deps["body_masks"] <= {"schema"}
    assert deps["hv_graph"] <= {"schema"}
    assert deps["path_verifier"] <= {"schema"}
    assert deps["analytical_cost"] <= {"schema", "body_masks", "hv_graph"}
    assert deps["terminal_seeding"] <= {"schema", "body_masks"}
    assert deps["voronoi_kruskal"] <= {"schema", "path_verifier"}
    assert deps["net_naming"] <= {"schema", "body_masks"}
    assert "tracer" not in deps["analytical_cost"]
    assert "tracer" not in deps["voronoi_kruskal"]


def test_wires_package_forbids_pipeline_and_legacy_imports() -> None:
    _, all_imports = _collect_wires_import_graph()
    forbidden_substrings = (
        "cv_pipeline",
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
    # backend.vision_model.wire_field inside tracer._resolve_wire_cost_field)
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
                        assert py_file.stem == "tracer" and mod_target == "backend.vision_model.wire_field", (
                            f"Unexpected deferred import {mod_target!r} in {py_file.name}:{node.name}"
                        )


def test_wires_import_is_isolated_in_fresh_subprocess() -> None:
    """Importing ``backend.recognition.wires`` must never pull in pipeline, layers, OCR, or vision_model."""
    code = (
        "import sys; "
        "import backend.recognition.wires as w; "
        "bad = [m for m in sys.modules if any(k in m for k in ("
        "'backend.cv_pipeline', 'backend.vector_decomp.layers', 'backend.vector_decomp.tiled_layered', "
        "'backend.recognition.pipeline', 'backend.ocr', 'backend.vision_model'))]; "
        "assert not bad, f'Unexpected loaded modules: {bad}'; "
        "assert hasattr(w, 'trace_pin_connectivity') and hasattr(w, 'WireCostField')"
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


def test_backward_compat_facades_preserve_exact_identity_and_slimness() -> None:
    ws_loc = len((REPO_ROOT / "backend/vector_decomp/wire_schema.py").read_text(encoding="utf-8").splitlines())
    wt_loc = len((REPO_ROOT / "backend/vector_decomp/wire_tracer.py").read_text(encoding="utf-8").splitlines())
    gt_loc = len((REPO_ROOT / "backend/vector_decomp/graph_tracer.py").read_text(encoding="utf-8").splitlines())
    schema_loc = len((WIRES_DIR / "schema.py").read_text(encoding="utf-8").splitlines())

    assert ws_loc <= 160, f"wire_schema.py facade should be slim, got {ws_loc} LOC"
    assert wt_loc <= 90, f"wire_tracer.py facade should be slim, got {wt_loc} LOC"
    assert 120 <= gt_loc <= 260, f"graph_tracer.py facade must stay in [120, 260], got {gt_loc} LOC"
    assert 150 <= schema_loc <= 300, f"wires/schema.py should hold schema types only, got {schema_loc} LOC"

    # Public + private symbol identity across wires -> wire_schema -> graph_tracer
    for name in (
        "GraphTraceResult",
        "PinTouch",
        "TraceSegment",
        "TracedCrossing",
        "TracedJunction",
        "WireCostField",
        "compute_lattice_stride",
        "lat_to_px",
        "px_to_lat",
        "_VISION_PIN_TO_LTSPICE",
        "_TRANSISTOR_TYPES",
        "_SYMMETRIC_2PIN_TYPES",
        "_POLARIZED_2PIN_TYPES",
        "_DIR_VECS",
        "_IntUnionFind",
        "_INF_COST",
        "_BODY_COST",
        "_HALO_COST",
        "_OCR_BRIDGE_COST",
    ):
        assert getattr(wire_schema, name) is getattr(schema, name)

    for name in (
        "_CroppedMask",
        "_build_component_body_masks",
        "_is_valid_gnd_element",
        "_fill_small_pinholes",
        "_line_hits_mask",
        "_build_text_box_mask",
        "_build_diag_zone_mask",
        "_gnd_anchor_px",
    ):
        assert getattr(wire_schema, name) is getattr(body_masks, name)

    for name in (
        "_extract_runs_from_axis_mask",
        "_detect_hv_crossings_and_junctions",
        "_classify_4way_intersection",
        "_normalize_xyc_list",
        "_vg_border_tracks",
    ):
        assert getattr(wire_schema, name) is getattr(hv_graph, name)

    assert wire_schema.build_analytical_wire_cost_field is analytical_cost.build_analytical_wire_cost_field
    assert wire_schema._block_max_2d is analytical_cost._block_max_2d
    assert wire_schema._is_global_rail_flag_name is net_naming._is_global_rail_flag_name

    # wire_tracer & graph_tracer facade parity
    assert wire_tracer.trace_pin_connectivity is tracer.trace_pin_connectivity
    assert wire_tracer.trace_pin_connectivity is wires_pkg.trace_pin_connectivity
    assert wire_tracer._build_comp_owner_image is body_masks._build_comp_owner_image
    assert wire_tracer._seed_all_terminals is terminal_seeding._seed_all_terminals
    assert wire_tracer._verify_candidate_path is path_verifier._verify_candidate_path
    assert wire_tracer._run_voronoi_kruskal_and_rescue is voronoi_kruskal._run_voronoi_kruskal_and_rescue
    assert wire_tracer._coalesce_net_segments is net_naming._coalesce_net_segments

    assert graph_tracer.GraphTraceResult is GraphTraceResult
    assert graph_tracer.WireCostField is WireCostField
    assert graph_tracer._trace_pin_connectivity is trace_pin_connectivity
    assert graph_tracer._build_comp_owner_image is body_masks._build_comp_owner_image
    assert callable(graph_tracer.trace_and_project_schematic_topology)


# ---------------------------------------------------------------------------
# 3. Modular Component & End-to-End Wire Tracing Tests
# ---------------------------------------------------------------------------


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
        h, w, [r1, r2], [], _make_vg(h, w), nt, stroke_w=3.0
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
    body_m, _, _ = body_masks._build_component_body_masks(h, w, [r1, r2], [], vg, nt, 3.0)
    cf = build_analytical_wire_cost_field(
        nt, stroke_w=3.0, comp_elements=[r1, r2], comp_body_mask=body_m, gray=gray, ocr_tokens=[tok]
    )
    assert isinstance(cf, WireCostField)

    res_new = trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, ocr_tokens=[tok], promote_boundary_ports=False, cost_field=cf
    )
    res_old = graph_tracer.trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, ocr_tokens=[tok], promote_boundary_ports=False, cost_field=cf
    )
    assert res_new.element_pin_nets == res_old.element_pin_nets
    assert res_new.traced_segments == res_old.traced_segments
    assert _pin_net(res_new, 0, "R") == _pin_net(res_new, 1, "L")
