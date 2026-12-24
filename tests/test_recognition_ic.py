"""Unit & architecture tests for ``backend.recognition.ic`` (Phase 3).

Covers:
  1. Strict acyclic intra-package DAG (`frame_snap, pin_binding < pin_ocr < legacy_pins < nn_pins < __init__`),
     zero forbidden imports, zero deferred in-function imports, and clean fresh-subprocess
     import isolation.
  2. Thin backward-compatible facade (`backend/vector_decomp/ic_pin_extractor.py`) symbol
     identity, slimness, and verification that ablated legacy paths stay deleted.
  3. Per-module unit tests for `frame_snap`, `pin_binding`, `pin_ocr`, `nn_pins` (NN-primary
     DIP, circled badges, zero-NN rect IC deletion, port synthesis, net binding), and
     `legacy_pins` isolation.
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
    bind_traced_nets_to_ic_pins,
    enrich_ic_elements_with_pins,
    extract_ic_pins_and_numbers,
    frame_snap,
    has_valid_ic_frame,
    legacy_pins,
    measure_ic_frame_walls,
    nn_pins,
    pin_binding,
    pin_ocr,
    snap_ic_bbox_to_frame,
)
from backend.recognition.core import Element, Pin
from backend.vector_decomp.schema import AnnotatedTextToken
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
    expected = {"__init__", "frame_snap", "pin_binding", "pin_ocr", "legacy_pins", "nn_pins"}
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

    # Explicit strict rank boundaries: frame_snap, pin_binding < pin_ocr < legacy_pins < nn_pins < __init__
    assert deps["frame_snap"] == set()
    assert deps["pin_binding"] == set()
    assert deps["pin_ocr"] <= {"frame_snap"}
    assert deps["legacy_pins"] <= {"frame_snap", "pin_ocr"}
    assert deps["nn_pins"] <= {"frame_snap", "pin_binding", "pin_ocr", "legacy_pins"}
    assert "nn_pins" not in deps["legacy_pins"]
    assert "nn_pins" not in deps["pin_binding"]
    assert "legacy_pins" not in deps["pin_ocr"]
    assert "legacy_pins" not in deps["frame_snap"]
    assert "legacy_pins" not in deps["pin_binding"]


def test_ic_package_forbids_legacy_pipeline_imports_and_deferred_imports() -> None:
    _, all_imports = _collect_ic_import_graph()
    forbidden_substrings = (
        "cv_pipeline",
        "vector_decomp.layers",
        "vector_decomp.tiled_layered",
        "vector_decomp.external_ports",
        "vector_decomp.graph_tracer",
        "vector_decomp.grid_placement",
        "vector_decomp.grid_router",
        "vector_decomp.ocr_annotator",
        "vector_decomp.electronics_ocr",
        "vector_decomp.ic_pin_extractor",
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
        "'backend.cv_pipeline', 'backend.vector_decomp.layers', 'backend.vector_decomp.tiled_layered', "
        "'backend.vector_decomp.external_ports', 'backend.vector_decomp.graph_tracer', "
        "'backend.recognition.pipeline', 'backend.vision_model'))]; "
        "assert not bad, f'Unexpected loaded modules: {bad}'; "
        "assert hasattr(ic, 'extract_ic_pins_and_numbers') and hasattr(ic, 'enrich_ic_elements_with_pins')"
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
    assert not (REPO_ROOT / "backend" / "vector_decomp" / "ic_pin_extractor.py").exists()

    # Public + private symbol identity across backend.recognition.ic
    assert not hasattr(ic_pkg, "extract_ic_pins_and_geometry")
    assert ic_pkg.extract_ic_pins_and_numbers is nn_pins.extract_ic_pins_and_numbers
    assert ic_pkg.bind_traced_nets_to_ic_pins is pin_binding.bind_traced_nets_to_ic_pins
    assert nn_pins.bind_traced_nets_to_ic_pins is pin_binding.bind_traced_nets_to_ic_pins
    assert nn_pins._build_ic_pin_ports is pin_binding._build_ic_pin_ports
    assert ic_pkg.measure_ic_frame_walls is frame_snap.measure_ic_frame_walls
    assert ic_pkg.has_valid_ic_frame is frame_snap.has_valid_ic_frame
    assert ic_pkg.snap_ic_bbox_to_frame is frame_snap.snap_ic_bbox_to_frame

    # Verify all 9 ablation-pruned legacy functions stay deleted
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
    )
    for gone in deleted_legacy:
        assert not hasattr(ic_pkg, gone), f"Deleted legacy helper {gone} leaked in ic_pkg"
        assert not hasattr(nn_pins, gone), f"Deleted legacy helper {gone} leaked in nn_pins"
        assert not hasattr(pin_binding, gone), f"Deleted legacy helper {gone} leaked in pin_binding"
        assert not hasattr(legacy_pins, gone), f"Deleted legacy helper {gone} leaked in legacy_pins"


# ---------------------------------------------------------------------------
# 3. Module Unit Tests: frame_snap, pin_ocr, nn_pins, legacy_pins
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

    # Legacy perimeter lead scanner must NOT be called when NN supplies all 10 DIP pins
    monkeypatch.setattr(
        legacy_pins,
        "_detect_rect_perimeter_leads",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Legacy rect perimeter scan should not run")),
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
