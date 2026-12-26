"""Unit & architecture tests for ``backend.recognition.ic`` (Phase 3).

Covers:
  1. Strict acyclic intra-package DAG (`frame_snap, pin_binding < geometry, pin_ocr < hybrid_pins < nn_pins < __init__`),
     zero forbidden imports, zero deferred in-function imports, and clean fresh-subprocess
     import isolation.
  2. Canonical ``backend.recognition.ic`` exports and verification that legacy facades and
     ablated legacy paths stay deleted.
  3. Per-module unit tests for `frame_snap`, `pin_binding`, `pin_ocr`, `nn_pins` (NN-primary
     DIP, circled badges, zero-NN rect IC deletion, port synthesis, net binding), and
     `hybrid_pins` isolation.
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest

from backend.recognition import ic as ic_pkg
from backend.recognition.ic import (
    IcObstacle,
    bind_traced_nets_to_ic_pins,
    build_grid_aligned_ic_geometry,
    enrich_ic_elements_with_pins,
    extract_ic_pins_and_numbers,
    frame_snap,
    geometry,
    has_valid_ic_frame,
    hybrid_pins,
    measure_ic_frame_walls,
    nn_pins,
    pin_binding,
    pin_ocr,
    resolve_opamp_apex_dir,
    snap_ic_bbox_to_frame,
)
from backend.recognition.core import AnnotatedTextToken, Element, Pin
from backend.vision_model.schema import IC_PIN_CLASS_ID, VisionDetection, VisionKeypoint

REPO_ROOT = Path(__file__).resolve().parent.parent
IC_DIR = REPO_ROOT / "backend" / "recognition" / "ic"


def _make_nn_pin(px: float, py: float, ex: float, ey: float, conf: float = 0.92, r: int = 12) -> VisionDetection:
    return VisionDetection(
        class_id=IC_PIN_CLASS_ID,
        comp_type="ic_pin",
        bbox=(int(round(px - r)), int(round(py - r)), 2 * r, 2 * r),
        cx=float(px),
        cy=float(py),
        confidence=float(conf),
        rotation="R0",
        keypoints=[
            VisionKeypoint("pin", float(px), float(py), 0.96),
            VisionKeypoint("exit", float(ex), float(ey), 0.94),
        ],
    )


# ---------------------------------------------------------------------------
# 1. Strict Acyclic DAG, Zero Deferred Imports & Subprocess Isolation
# ---------------------------------------------------------------------------


def _collect_ic_import_graph() -> Tuple[Dict[str, Set[str]], List[Tuple[str, str, int]]]:
    expected_mods = {p.stem for p in IC_DIR.glob("*.py")}
    intra_deps: Dict[str, Set[str]] = {m: set() for m in expected_mods}
    all_imports: List[Tuple[str, str, int]] = []

    for py_file in sorted(IC_DIR.glob("*.py")):
        mod_name = py_file.stem
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    all_imports.append((mod_name, alias.name, node.lineno))
                    if alias.name.startswith("backend.recognition.ic."):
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
                    if mod.startswith("backend.recognition.ic."):
                        target = mod.split(".")[3]
                        if target in expected_mods:
                            intra_deps[mod_name].add(target)
    return intra_deps, all_imports


def test_ic_package_has_expected_modules_and_strict_acyclic_dag() -> None:
    expected = {"__init__", "frame_snap", "geometry", "pin_binding", "pin_ocr", "hybrid_pins", "nn_pins"}
    actual = {p.stem for p in IC_DIR.glob("*.py")}
    assert actual == expected

    deps, _ = _collect_ic_import_graph()

    # Kahn topological sort verifies zero cycles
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
    assert len(order) == len(expected), f"Cycle detected in ic DAG! Remaining: {set(expected) - set(order)}"

    # Explicit strict rank boundaries: frame_snap, pin_binding < geometry, pin_ocr < hybrid_pins < nn_pins < __init__
    assert deps["frame_snap"] == set()
    assert deps["pin_binding"] == set()
    assert deps["geometry"] <= {"frame_snap"}
    assert deps["pin_ocr"] <= {"frame_snap"}
    assert deps["hybrid_pins"] <= {"frame_snap", "pin_ocr"}
    assert deps["nn_pins"] <= {"frame_snap", "pin_binding", "pin_ocr", "hybrid_pins"}
    assert "nn_pins" not in deps["hybrid_pins"]
    assert "nn_pins" not in deps["pin_binding"]
    assert "hybrid_pins" not in deps["pin_ocr"]
    assert "hybrid_pins" not in deps["frame_snap"]
    assert "hybrid_pins" not in deps["pin_binding"]


def test_ic_package_forbids_legacy_pipeline_imports_and_deferred_imports() -> None:
    _, all_imports = _collect_ic_import_graph()
    forbidden_substrings = (
        "cv_pipeline",
        "vector_decomp",
        "recognition.pipeline",
        "recognition.tiling",
        "recognition.stages",
        "vision_model",
    )
    for mod_name, imp_str, lineno in all_imports:
        for bad in forbidden_substrings:
            assert bad not in imp_str, (
                f"Forbidden import {imp_str!r} (matched {bad!r}) in ic/{mod_name}.py:{lineno}"
            )

    # Zero deferred in-function imports anywhere in backend/recognition/ic/
    for py_file in sorted(IC_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for sub in ast.walk(node):
                    assert not isinstance(sub, (ast.Import, ast.ImportFrom)), (
                        f"Unexpected deferred import in {py_file.name}:{node.name}:L{sub.lineno}"
                    )


def test_ic_package_import_is_isolated_in_fresh_subprocess() -> None:
    """Importing ``backend.recognition.ic`` must not load pipeline, layers, vision_model, or external_ports."""
    code = (
        "import sys; "
        "import backend.recognition.ic as ic; "
        "bad = [m for m in sys.modules if any(k in m for k in ("
        "'backend.cv_pipeline', 'backend.vector_decomp', "
        "'backend.recognition.pipeline', 'backend.vision_model'))]; "
        "assert not bad, f'Unexpected loaded modules: {bad}'; "
        "assert hasattr(ic, 'extract_ic_pins_and_numbers') "
        "and hasattr(ic, 'enrich_ic_elements_with_pins') "
        "and hasattr(ic, 'build_grid_aligned_ic_geometry')"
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
# 2. Backward-Compatible Facade Parity, Slimness & Ablated Legacy Deletions
# ---------------------------------------------------------------------------


def test_ic_exports_identity_and_deleted_legacy_paths() -> None:
    assert not (REPO_ROOT / "backend" / "vector_decomp").exists()

    # Public + private symbol identity across backend.recognition.ic
    assert not hasattr(ic_pkg, "extract_ic_pins_and_geometry")
    assert ic_pkg.build_grid_aligned_ic_geometry is geometry.build_grid_aligned_ic_geometry
    assert ic_pkg.IcObstacle is IcObstacle is geometry.IcObstacle
    assert build_grid_aligned_ic_geometry is geometry.build_grid_aligned_ic_geometry
    assert ic_pkg.extract_ic_pins_and_numbers is nn_pins.extract_ic_pins_and_numbers
    assert ic_pkg.bind_traced_nets_to_ic_pins is pin_binding.bind_traced_nets_to_ic_pins
    assert nn_pins.bind_traced_nets_to_ic_pins is pin_binding.bind_traced_nets_to_ic_pins
    assert nn_pins._build_ic_pin_ports is pin_binding._build_ic_pin_ports
    assert ic_pkg.measure_ic_frame_walls is frame_snap.measure_ic_frame_walls
    assert ic_pkg.has_valid_ic_frame is frame_snap.has_valid_ic_frame
    assert ic_pkg.snap_ic_bbox_to_frame is frame_snap.snap_ic_bbox_to_frame
    assert ic_pkg.resolve_opamp_apex_dir is resolve_opamp_apex_dir is frame_snap.resolve_opamp_apex_dir
    assert not (IC_DIR / "legacy_pins.py").exists()

    # Verify all Wave 3 + Wave 7 ablation-pruned legacy functions stay deleted
    deleted_legacy = (
        "_extract_legacy_rect_ic_leads",
        "_discover_dip_interior_digit_pins",
        "_fuse_rect_leads_and_interior_digits",
        "_reverify_dip_unconnected_leads",
        "_reverify_low_conf_nn_wall_pins",
        "_infer_single_missing_opamp_pin",
        "_rescan_nn_badges_at_median_radius",
        "_enforce_rect_badge_outward_sides",
        "_align_tri_base_badges",
        "_complete_nn_triangle_ic_leads",
        "_extract_legacy_opamp_leads",
        "_classify_opamp_polarity_patch",
        "_detect_opamp_input_polarities",
        "_promote_triangular_multi_pin_ic",
        "_extrapolate_tri_edge_sequence",
    )
    for gone in deleted_legacy:
        assert not hasattr(ic_pkg, gone), f"Deleted legacy helper {gone} leaked in ic_pkg"
        assert not hasattr(nn_pins, gone), f"Deleted legacy helper {gone} leaked in nn_pins"
        assert not hasattr(pin_binding, gone), f"Deleted legacy helper {gone} leaked in pin_binding"
        assert not hasattr(hybrid_pins, gone), f"Deleted legacy helper {gone} leaked in hybrid_pins"


# ---------------------------------------------------------------------------
# 3. Module Unit Tests: frame_snap, pin_ocr, nn_pins, hybrid_pins
# ---------------------------------------------------------------------------


def test_frame_snap_walls_validity_and_bbox_snapping() -> None:
    binary = np.zeros((320, 460), dtype=np.uint8)
    cv2.rectangle(binary, (100, 100), (340, 200), 255, 3)

    # Predict a slightly shifted/clipped bbox -> snaps accurately onto exact ink frame
    snapped = snap_ic_bbox_to_frame(binary, (112, 106, 200, 88))
    assert abs(snapped[0] - 100) <= 3
    assert abs(snapped[1] - 100) <= 3
    assert abs((snapped[0] + snapped[2]) - 340) <= 3
    assert abs((snapped[1] + snapped[3]) - 200) <= 3
    assert has_valid_ic_frame(binary, snapped) is True

    walls = measure_ic_frame_walls(binary, snapped)
    assert all(c >= 0.90 for c in walls)

    # Open 3-sided loop in interior fails has_valid_ic_frame
    open_bin = binary.copy()
    open_bin[100:201, 336:345] = 0
    assert has_valid_ic_frame(open_bin, (100, 100, 240, 100)) is False


def test_pin_ocr_parsing_and_voltage_callouts() -> None:
    assert pin_ocr._parse_pin_int("1") == 1
    assert pin_ocr._parse_pin_int("16") == 16
    assert pin_ocr._parse_pin_int("I") == 1
    assert pin_ocr._parse_pin_int("l4") == 14
    assert pin_ocr._parse_pin_int("0") is None
    assert pin_ocr._parse_pin_int("41", max_pin=40) is None
    assert pin_ocr._parse_pin_int("5.6V") is None
    assert pin_ocr._parse_pin_int("R12") is None

    assert pin_ocr._parse_voltage_callout("5.6V") == "5.6V"
    assert pin_ocr._parse_voltage_callout("-17.5 v") == "-17.5V"
    assert pin_ocr._parse_voltage_callout("12") is None


def test_nn_primary_dip_extraction_and_zero_nn_rect_fallback_deleted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Complete NN class-24 pins drive DIP extraction cleanly without invoking legacy perimeter scan,
    and zero-NN rectangular ICs return empty pins (no legacy rect fallback)."""
    h, w = 360, 560
    clean_bin = np.zeros((h, w), dtype=np.uint8)
    x0, y0, bw, bh = 100, 130, 360, 100
    cv2.rectangle(clean_bin, (x0, y0), (x0 + bw, y0 + bh), 255, 3)
    xs = [135, 205, 275, 345, 415]
    for lx in xs:
        cv2.line(clean_bin, (lx, y0), (lx, y0 - 55), 255, 3)
        cv2.line(clean_bin, (lx, y0 + bh), (lx, y0 + bh + 55), 255, 3)
    gray = 255 - clean_bin

    nn_list = (
        [_make_nn_pin(lx, y0, lx, y0 - 20) for lx in xs]
        + [_make_nn_pin(lx, y0 + bh, lx, y0 + bh + 20) for lx in xs]
    )
    toks = [
        AnnotatedTextToken(str(i + 1), str(i + 1), float(lx), float(y0 + 18), (lx - 7, y0 + 9, 14, 18), 0.96, "other")
        for i, lx in enumerate(xs)
    ] + [
        AnnotatedTextToken(str(10 - i), str(10 - i), float(lx), float(y0 + bh - 18), (lx - 8, y0 + bh - 27, 16, 18), 0.96, "other")
        for i, lx in enumerate(xs)
    ]

    # Hybrid perimeter lead scanner must NOT be called when NN supplies all 10 DIP pins
    monkeypatch.setattr(
        hybrid_pins,
        "_detect_rect_perimeter_leads",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Hybrid rect perimeter scan should not run")),
    )

    el_nn = Element("ic_nn", "ic", (x0, y0, bw, bh), x0 + bw / 2.0, y0 + bh / 2.0, "R0")
    frame, pins = extract_ic_pins_and_numbers(gray, clean_bin, el_nn, ocr_tokens=toks, vision_ic_pins=nn_list)
    assert el_nn.ic is not None and el_nn.ic.ic_pin_source == "nn"
    assert len(pins) == 10
    top = [p.pin for p in sorted((p for p in pins if p.side == "T"), key=lambda d: d.x or 0.0)]
    bot = [p.pin for p in sorted((p for p in pins if p.side == "B"), key=lambda d: d.x or 0.0)]
    assert top == ["1", "2", "3", "4", "5"]
    assert bot == ["10", "9", "8", "7", "6"]
    assert all(p.connected for p in pins)
    assert abs(frame[0] - x0) <= 4 and abs(frame[1] - y0) <= 4

    # Zero-NN rectangular IC: legacy zero-NN rect fallback was ablated & deleted -> returns []
    el_zero = Element("ic_zero", "ic", (x0, y0, bw, bh), x0 + bw / 2.0, y0 + bh / 2.0, "R0")
    snap_f, zero_pins = extract_ic_pins_and_numbers(gray, clean_bin, el_zero, ocr_tokens=toks, vision_ic_pins=[])
    assert zero_pins == []
    assert abs(snap_f[0] - x0) <= 4 and abs(snap_f[2] - bw) <= 6


def test_enrich_and_bind_traced_nets_end_to_end() -> None:
    h, w = 320, 420
    img = np.full((h, w), 255, dtype=np.uint8)
    cv2.rectangle(img, (100, 110), (320, 210), 0, 3)
    r = 16
    badges = [(150, 110, "1", "T", True), (270, 110, "2", "T", True), (150, 210, "3", "B", False), (270, 210, "4", "B", True)]
    nn_list = []
    for bx, by, num, sd, wired in badges:
        ey = (by - r - 8) if sd == "T" else (by + r + 8)
        if wired:
            cv2.line(img, (bx, by - r if sd == "T" else by + r), (bx, 30 if sd == "T" else 290), 0, 3)
        cv2.circle(img, (bx, by), r, 255, -1)
        cv2.circle(img, (bx, by), r, 0, 2)
        cv2.putText(img, num, (bx - 6, by + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 2, cv2.LINE_AA)
        nn_list.append(_make_nn_pin(bx, by, bx, ey, r=r + 2))
    binary = (img < 180).astype(np.uint8) * 255

    el = Element("ic_badge", "ic", (102, 112, 216, 96), 210.0, 160.0, "R0")
    n_enr = enrich_ic_elements_with_pins(img, binary, [el], ocr_tokens=[], vision_ic_pins=nn_list)
    assert n_enr == 1
    assert el.ic is not None
    assert el.ic.ic_pin_source == "nn"
    assert el.ic.has_circled_badges is True
    assert el.ic.ic_pins is not None and len(el.ic.ic_pins) == 4
    assert len(el.pins) == 3

    # Bind traced nets onto connected vs NC pins
    comp = SimpleNamespace(annotations={"ic_pins": [p.to_dict() for p in el.ic.ic_pins]})
    net_map = {f"pin{p.pin}": f"NET_{p.pin}" for p in el.ic.ic_pins if p.connected}
    trace = SimpleNamespace(element_pin_nets={"ic_badge": net_map}, comp_touches={}, traced_segments=[])
    bind_traced_nets_to_ic_pins([el], [comp], trace)
    by_conn = {p["connected"]: p["net"] for p in comp.annotations["ic_pins"]}
    assert by_conn[False] == "NC"
    assert by_conn[True].startswith("NET_")


def test_pin_binding_port_synthesis_and_touch_segment_fallbacks() -> None:
    el = Element("ic_bind", "ic", (40, 40, 120, 60), 100.0, 70.0, "R0")
    el.ensure_ic().ic_pin_source = "nn"
    pins = [
        Pin(pin="1", side="L", x=3.0, y=50.0, connected=True),
        Pin(pin="2", side="T", x=80.0, y=40.0, port_x=80.0, port_y=32.0, connected=True),
        Pin(pin="3", side="R", x=160.0, y=50.0, connected=False),
    ]
    ports = pin_binding._build_ic_pin_ports(el, pins, (120, 200))
    assert len(ports) == 2
    assert ports[0].name == "pin1" and ports[0].x == 0.0 and ports[0].source == "nn_ic_pin"
    assert ports[1].name == "pin2" and ports[1].y == 32.0

    # Exercise direct net_map, nearest touch fallback, segment fallback, and NC
    comp = SimpleNamespace(
        annotations={
            "ic_pins": [
                {"pin": "1", "x": 10.0, "y": 50.0, "connected": True},
                {"pin": "2", "port_x": 80.0, "port_y": 32.0, "connected": True},
                {"pin": "3", "x": 160.0, "y": 50.0, "connected": False},
                {"pin": "4", "port_x": 120.0, "port_y": 100.0, "connected": True},
            ]
        }
    )
    touch = SimpleNamespace(x=92.0, y=32.0, net_name="NET_TOUCH")
    seg = SimpleNamespace(x1=120.0, y1=110.0, x2=180.0, y2=110.0, net_name="NET_SEG")
    trace = SimpleNamespace(
        element_pin_nets={"ic_bind": {"pin1": "NET_DIRECT"}},
        comp_touches={0: [touch]},
        traced_segments=[seg],
    )
    pin_binding.bind_traced_nets_to_ic_pins([el], [comp], trace)
    nets = {p["pin"]: p.get("net") for p in comp.annotations["ic_pins"]}
    assert nets == {"1": "NET_DIRECT", "2": "NET_TOUCH", "3": "NC", "4": "NET_SEG"}
    assert el.ic is not None and el.ic.ic_pins is not None
    assert {p.pin: p.net for p in el.ic.ic_pins} == nets


def test_triangle_fit_memoization_and_resolve_opamp_apex_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """`_IcGeomCache` memoizes `_fit_opamp_triangle_geom` per unique bbox and `resolve_opamp_apex_dir` obeys priority."""
    # 1. Priority: pose keypoints > explicit > side_counts > rotation > default
    kps = [
        Pin(name="out", x=100.0, y=220.0, conf=0.9),
        Pin(name="in_pos", x=80.0, y=100.0, conf=0.9),
        Pin(name="in_neg", x=120.0, y=100.0, conf=0.9),
    ]
    assert resolve_opamp_apex_dir(explicit="L", keypoints=kps, frame_size=(120, 120), rotation="R0") == "D"
    assert resolve_opamp_apex_dir(explicit="u", side_counts={"L": 2, "R": 1}, rotation="R0") == "U"
    assert resolve_opamp_apex_dir(side_counts={"T": 1, "B": 2}, rotation="R0") == "U"
    assert resolve_opamp_apex_dir(rotation="M0") == "L"
    assert resolve_opamp_apex_dir() == "R"

    # 2. Triangle fit runs at most once per unique bbox during enrich_ic_elements_with_pins
    img = np.full((300, 340), 255, dtype=np.uint8)
    tri = np.array([[90, 70], [90, 210], [230, 140]], dtype=np.int32)
    cv2.polylines(img, [tri], True, 0, 3)
    cv2.line(img, (30, 105), (90, 105), 0, 3)
    cv2.line(img, (30, 175), (90, 175), 0, 3)
    cv2.line(img, (230, 140), (290, 140), 0, 3)
    binary = (img < 180).astype(np.uint8) * 255

    # Exact bbox enclosing all lead centers + 2px margin so final_frame == el.bbox
    op_el = Element("op_memo", "opamp", (88, 68, 144, 144), 160.0, 140.0, "R0")
    nn_list = [
        _make_nn_pin(90.0, 105.0, 72.0, 105.0),
        _make_nn_pin(90.0, 175.0, 72.0, 175.0),
        _make_nn_pin(230.0, 140.0, 248.0, 140.0),
    ]
    fit_calls: List[Tuple[int, int, int, int]] = []
    orig_fit = frame_snap._fit_opamp_triangle_geom

    def _spy_fit(bin_img: np.ndarray, bbox: Tuple[int, int, int, int]):
        fit_calls.append(tuple(int(v) for v in bbox))
        return orig_fit(bin_img, bbox)

    monkeypatch.setattr(frame_snap, "_fit_opamp_triangle_geom", _spy_fit)
    enriched = enrich_ic_elements_with_pins(img, binary, [op_el], vision_ic_pins=nn_list)
    assert enriched == 1
    assert len(fit_calls) == len(set(fit_calls)), f"Duplicate _fit_opamp_triangle_geom calls: {fit_calls}"
    assert len(fit_calls) == 1, f"Expected 1 cached triangle fit for op_memo, got {fit_calls}"


def test_reconcile_triangle_pin_side_all_orientations_and_apex_guard() -> None:
    """Slanted-edge pins with drifted NN exit vectors snap to their true triangle edge while apex/base pins stay intact."""
    # Right-pointing triangle: base on L (x=100, y in [100, 300]), apex at (400, 200)
    tri_r = ((100.0, 100.0), (100.0, 300.0), (400.0, 200.0), "R")
    # Pin on top slanted edge (x=180, y=126.7) wrongly labeled 'L'
    assert nn_pins._reconcile_triangle_pin_side(180.0, 126.7, "L", tri_r) == "T"
    # Pin on bottom slanted edge (x=310, y=230.0) wrongly labeled 'R' (apex side)
    assert nn_pins._reconcile_triangle_pin_side(310.0, 230.0, "R", tri_r) == "B"
    # True apex pin stays 'R'
    assert nn_pins._reconcile_triangle_pin_side(404.0, 200.0, "R", tri_r) == "R"
    # True base pin stays 'L'
    assert nn_pins._reconcile_triangle_pin_side(100.0, 155.0, "L", tri_r) == "L"

    # Left-pointing triangle: base on R (x=400, y in [100, 300]), apex at (100, 200)
    tri_l = ((400.0, 100.0), (400.0, 300.0), (100.0, 200.0), "L")
    assert nn_pins._reconcile_triangle_pin_side(320.0, 126.7, "R", tri_l) == "T"
    assert nn_pins._reconcile_triangle_pin_side(190.0, 230.0, "L", tri_l) == "B"
    assert nn_pins._reconcile_triangle_pin_side(96.0, 200.0, "L", tri_l) == "L"

    # Down-pointing triangle: base on T (y=100, x in [100, 300]), apex at (200, 400)
    tri_d = ((100.0, 100.0), (300.0, 100.0), (200.0, 400.0), "D")
    assert nn_pins._reconcile_triangle_pin_side(126.7, 180.0, "T", tri_d) == "L"
    assert nn_pins._reconcile_triangle_pin_side(230.0, 310.0, "B", tri_d) == "R"
    assert nn_pins._reconcile_triangle_pin_side(200.0, 404.0, "B", tri_d) == "B"

    # Up-pointing triangle: base on B (y=400, x in [100, 300]), apex at (200, 100)
    tri_u = ((100.0, 400.0), (300.0, 400.0), (200.0, 100.0), "U")
    assert nn_pins._reconcile_triangle_pin_side(273.3, 320.0, "B", tri_u) == "R"
    assert nn_pins._reconcile_triangle_pin_side(170.0, 190.0, "T", tri_u) == "L"
    assert nn_pins._reconcile_triangle_pin_side(200.0, 96.0, "T", tri_u) == "T"


def test_slanted_opamp_pin_drifted_exit_reprobes_vertical_and_keeps_base_pin() -> None:
    """Overriding a slanted op-amp pin from 'L' to 'T' re-probes upward from (px, py) and preserves nearby base pins."""
    img = np.full((340, 420), 255, dtype=np.uint8)
    tri = np.array([[90, 70], [90, 270], [330, 170]], dtype=np.int32)
    cv2.polylines(img, [tri], True, 0, 3)
    # Two base wires (L), one apex wire (R), and one vertical wire exiting UP from top slanted edge at x=138, y=90
    cv2.line(img, (30, 105), (90, 105), 0, 3)
    cv2.line(img, (30, 235), (90, 235), 0, 3)
    cv2.line(img, (330, 170), (390, 170), 0, 3)
    cv2.line(img, (138, 25), (138, 90), 0, 3)
    binary = (img < 180).astype(np.uint8) * 255

    op_el = Element("op_slant", "opamp", (88, 68, 244, 204), 210.0, 170.0, "R0")
    nn_list = [
        _make_nn_pin(90.0, 105.0, 72.0, 105.0, conf=0.85),
        _make_nn_pin(90.0, 235.0, 72.0, 235.0, conf=0.85),
        _make_nn_pin(330.0, 170.0, 348.0, 170.0, conf=0.90),
        # Slanted top pin at (138, 90) whose NN exit drifted left along the slanted wall -> raw side='L'
        _make_nn_pin(138.0, 90.0, 126.0, 86.0, conf=0.92),
    ]
    enriched = enrich_ic_elements_with_pins(img, binary, [op_el], vision_ic_pins=nn_list)
    assert enriched == 1
    assert op_el.ic is not None and op_el.ic.ic_pins is not None
    pins = op_el.ic.ic_pins
    top_pins = [p for p in pins if p.side == "T"]
    left_pins = [p for p in pins if p.side == "L"]
    right_pins = [p for p in pins if p.side == "R"]
    assert len(top_pins) == 1, f"Expected 1 top slanted pin, got {pins}"
    assert len(left_pins) == 2, f"Expected both base pins preserved, got {pins}"
    assert len(right_pins) == 1
    tp = top_pins[0]
    assert tp.connected is True
    assert tp.port_x is not None and abs(tp.port_x - 138.0) <= 3.0
    assert tp.port_y is not None and tp.port_y < 86.0


def test_toshiba_sa400_th9014p_pin4_placed_on_top_slanted_edge() -> None:
    """Regression: TH-9014P pin 4 sits on the top slanted edge ('T'), leaving only pins 5 & 6 on base ('L')."""
    from pathlib import Path
    from backend.recognition.pipeline import recognize

    tile_path = Path("training/sources/tiles/images/toshiba_sa400_tr_016_opamp.png")
    if not tile_path.exists():
        pytest.skip("Real op-amp tile fixture not present")

    res = recognize(tile_path.read_bytes(), filename=tile_path.name)
    tri_comps = [
        c for c in res.schematic.components
        if (c.annotations or {}).get("ic_shape") == "triangle" and c.custom_pins
    ]
    assert len(tri_comps) == 1
    comp = tri_comps[0]
    cp_by_name = {str(p["name"]): p for p in comp.custom_pins}
    assert cp_by_name["4"]["side"] == "T", f"Pin 4 should sit on top slanted edge, got {cp_by_name['4']}"
    assert cp_by_name["4"]["connected"] is True
    left_names = sorted(str(p["name"]) for p in comp.custom_pins if p["side"] == "L")
    assert left_names == ["5", "6"], f"Base wall should contain only input pins 5 & 6, got {left_names}"
    assert cp_by_name["2"]["side"] == "R"


def test_snap_and_validate_wide_slightly_tilted_ic_frame() -> None:
    """Wide DIP-16 box (~960x360) with ~0.6 deg scan skew still snaps to full outer walls and validates."""
    h, w = 640, 1280
    img = np.zeros((h, w), dtype=np.uint8)
    # Four slightly tilted corners (~0.6 deg clockwise: +10px y drop across 960px width, -4px x drift across 360px height)
    pts = np.array([[160, 130], [1120, 140], [1116, 500], [156, 490]], dtype=np.int32)
    cv2.polylines(img, [pts], isClosed=True, color=255, thickness=4)
    # Add pin leads along top and bottom walls to ensure vertical crossings don't derail wall tracking
    for k in range(8):
        px = 240 + k * 110
        yt = int(round(130 + (px - 160) * 10.0 / 960.0))
        yb = int(round(490 + (px - 156) * 10.0 / 960.0))
        cv2.line(img, (px, yt - 50), (px, yt), 255, 3)
        cv2.line(img, (px, yb), (px, yb + 50), 255, 3)

    # Clipped YOLO bbox missing ~140px on the left and ~120px on the right
    raw_bbox = (300, 120, 700, 395)
    snapped = frame_snap.snap_ic_bbox_to_frame(img, raw_bbox)
    sx, sy, sw, sh = snapped
    assert abs(sx - 158) <= 6, f"Expected left wall near 158, got {snapped}"
    assert abs((sx + sw) - 1118) <= 6, f"Expected right wall near 1118, got {snapped}"
    assert abs(sh - 360) <= 10, f"Expected height near 360, got {snapped}"
    assert frame_snap.has_valid_ic_frame(img, snapped) is True, (
        f"Tilted wide IC frame rejected: covs={frame_snap.measure_ic_frame_walls(img, snapped)}"
    )


@pytest.mark.parametrize(
    ("tile_rel", "expected_part"),
    [
        ("training/sources/tiles/images/pioneer_sx626_val_003_ic.png", "HA1137"),
        ("training/sources/tiles/images/pioneer_sx626_val_004_ic.png", "HA1137"),
        ("training/sources/tiles/images/pioneer_sx626_tr_015_ic.png", "HA1138"),
    ],
)
def test_pioneer_sx626_wide_dips_keep_full_snapped_frame_and_margins(
    tile_rel: str,
    expected_part: str,
) -> None:
    """Regression: wide tilted Pioneer SX-626 DIP-16s (HA1137/HA1138) snap cleanly to full walls with left/right margins."""
    from pathlib import Path
    from backend.recognition.pipeline import recognize

    tile_path = Path(tile_rel)
    if not tile_path.exists():
        pytest.skip(f"Real IC tile fixture missing: {tile_rel}")

    sch = recognize(tile_path.read_bytes(), filename=tile_path.name).schematic
    ics = [c for c in sch.components if c.type == "ic" and c.custom_bbox and c.custom_pins]
    assert ics, f"Expected at least one custom-pin IC in {tile_path.name}"
    comp = next((c for c in ics if expected_part in (c.part_number or "")), ics[0])
    x0, _, x1, _ = comp.custom_bbox
    top_pins = sorted((p for p in comp.custom_pins if p["side"] == "T"), key=lambda p: p["dx"])
    assert len(comp.custom_pins) == 16, f"Expected 16 pins on {expected_part}, got {len(comp.custom_pins)}"
    assert len(top_pins) == 8
    # Outermost pins must retain realistic package end margins (not jammed 16u against a clipped wall)
    assert (top_pins[0]["dx"] - x0) >= 48, f"Left wall clipped on {tile_path.name}: x0={x0}, p_left={top_pins[0]}"
    assert (x1 - top_pins[-1]["dx"]) >= 48, f"Right wall clipped on {tile_path.name}: x1={x1}, p_right={top_pins[-1]}"


