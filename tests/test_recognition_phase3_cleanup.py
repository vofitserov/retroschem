"""Phase 3 cleanup regression tests: acyclic imports, zero deferred imports in
cleaned modules, text-removal & analytical wire cost fallback integrity, and
eliminated dead computations.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.ocr.ocr_recall_config import OCRRecallConfig
from backend.ocr.text_remover import (
    TextRemovalBox,
    _box_overlaps_any_pass1,
    _build_local_external_wire_masks,
    remove_text_from_schematic,
    should_erase_box,
    verify_and_clean_residual_text_pass2,
)
from backend.recognition.core import Element, Pin, PolarityInfo, VecSegment, VectorGraph
from backend.recognition.report import modules as modules_mod
from backend.recognition.report import vectorizer as vectorizer_mod
from backend.recognition.verifiers import transistor_arrow as tx_arrow_mod
from backend.recognition.wires import (
    WireCostField,
    build_analytical_wire_cost_field,
    trace_pin_connectivity,
)
from backend.recognition.wires import analytical_cost as analytical_cost_mod
from backend.recognition.wires import body_masks as body_masks_mod
from backend.recognition.wires import repair as wire_repair_mod
from backend.recognition.wires import tracer as tracer_mod
from backend.recognition.wires.schema import compute_lattice_stride
from backend.recognition.verifiers import polarity_tta as polarity_tta_mod

REPO_ROOT = Path(__file__).resolve().parent.parent

_ZERO_DEFERRED_MODULES: Tuple[str, ...] = (
    "backend/ocr/text_remover.py",
    "backend/recognition/wires/analytical_cost.py",
    "backend/recognition/wires/neural_cost.py",
    "backend/recognition/wires/neural_outlines.py",
    "backend/recognition/report/vectorizer.py",
    "backend/recognition/verifiers/transistor_arrow.py",
    "backend/recognition/wires/repair.py",
    "backend/recognition/report/modules.py",
    "backend/recognition/coils/tap_probe.py",
    "backend/recognition/stages/fusion.py",
    "backend/recognition/verifiers/polcap_plus.py",
    "backend/recognition/verifiers/polarity_tta.py",
    "backend/vision_model/wire_field_infer.py",
    "backend/vision_model/tile_planner.py",
    "backend/vision_model/tile_stitcher.py",
    "backend/vision_model/tiler.py",
)

_ALL_CLEANED_IMPORT_NAMES: Tuple[str, ...] = (
    "backend.ocr.text_remover",
    "backend.recognition.wires.analytical_cost",
    "backend.recognition.wires.neural_cost",
    "backend.recognition.wires.neural_outlines",
    "backend.recognition.wires.tracer",
    "backend.recognition.report.vectorizer",
    "backend.recognition.verifiers.transistor_arrow",
    "backend.recognition.wires.repair",
    "backend.recognition.report.modules",
    "backend.vision_model.onnx_runtime",
    "backend.recognition.coils.tap_probe",
    "backend.recognition.verifiers.polcap_plus",
    "backend.recognition.verifiers.polarity_tta",
    "backend.vision_model.wire_field_infer",
    "backend.vision_model.tile_planner",
    "backend.vision_model.tile_stitcher",
    "backend.vision_model.tiler",
)


def _find_deferred_imports(py_path: Path) -> List[Tuple[str, int, str]]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    found: List[Tuple[str, int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    target = (
                        child.module or ""
                        if isinstance(child, ast.ImportFrom)
                        else ",".join(a.name for a in child.names)
                    )
                    found.append((node.name, child.lineno, target))
    return sorted(found, key=lambda item: item[1])


# ---------------------------------------------------------------------------
# 1. Zero Deferred Imports & Acyclic Subprocess Import Isolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rel_path", _ZERO_DEFERRED_MODULES)
def test_cleaned_modules_have_zero_deferred_imports(rel_path: str) -> None:
    """Every cleaned module (outside tracer's intentional lazy ML hook) has 0 in-function imports."""
    found = _find_deferred_imports(REPO_ROOT / rel_path)
    assert found == [], f"Unexpected deferred imports in {rel_path}: {found}"


def test_tracer_only_defers_optional_wire_field_ml_hook() -> None:
    """`tracer.py` keeps ONLY the cycle-free lazy `backend.recognition.wires.neural_cost` import."""
    found = _find_deferred_imports(REPO_ROOT / "backend/recognition/wires/tracer.py")
    assert len(found) == 1
    fn_name, _, mod_target = found[0]
    assert fn_name == "_resolve_wire_cost_field"
    assert mod_target == "backend.recognition.wires.neural_cost"


def test_cleaned_modules_import_acyclically_in_fresh_subprocesses() -> None:
    """Every cleaned module imports cleanly in isolation, and `backend.main` stays lazy."""
    for mod_name in _ALL_CLEANED_IMPORT_NAMES:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            cwd=str(REPO_ROOT),
            env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Failed importing {mod_name}:\n{proc.stderr}"

    # Importing `backend.recognition.wires` must remain isolated from vision_model/onnxruntime
    iso_code = (
        "import sys; import backend.recognition.wires; "
        "leaked = [m for m in sys.modules if m.startswith(('backend.vision_model', 'onnxruntime'))]; "
        "assert not leaked, f'Leaked ML modules: {leaked}'"
    )
    proc_iso = subprocess.run(
        [sys.executable, "-c", iso_code],
        cwd=str(REPO_ROOT),
        env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_iso.returncode == 0, proc_iso.stderr

    # Promoting `cv2` (transistor_arrow) and `cKDTree` (wire_repair) must not affect cold startup
    cold_code = (
        "import sys; import backend.main; "
        "leaked = [m for m in ('cv2', 'scipy', 'numpy', 'onnxruntime') if m in sys.modules]; "
        "assert not leaked, f'Cold startup leaked heavy modules: {leaked}'"
    )
    proc_cold = subprocess.run(
        [sys.executable, "-c", cold_code],
        cwd=str(REPO_ROOT),
        env={**dict(os.environ), "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_cold.returncode == 0, proc_cold.stderr


def test_dead_duplicates_and_unused_globals_removed() -> None:
    """Verify removed unused logger in `text_remover.py` and duplicate `_UnionFind` in `modules.py`."""
    tr_src = (REPO_ROOT / "backend/ocr/text_remover.py").read_text(encoding="utf-8")
    tr_tree = ast.parse(tr_src)
    top_imports = {
        a.name
        for n in tr_tree.body
        if isinstance(n, ast.Import)
        for a in n.names
    }
    assert "logging" not in top_imports

    mod_src = (REPO_ROOT / "backend/recognition/report/modules.py").read_text(encoding="utf-8")
    mod_tree = ast.parse(mod_src)
    mod_classes = {n.name for n in mod_tree.body if isinstance(n, ast.ClassDef)}
    assert "_UnionFind" not in mod_classes
    assert not hasattr(modules_mod, "_UnionFind")


# ---------------------------------------------------------------------------
# 2. Text Removal Integrity (Empty Paths, Inter-Wire Connectors, Pass-2 API)
# ---------------------------------------------------------------------------


def test_text_remover_empty_and_interwire_connector_protection() -> None:
    """Empty inputs return exact schema, and short H/V inter-wire connectors stay protected."""
    blank = np.zeros((160, 220), dtype=np.uint8)
    res_empty = remove_text_from_schematic(blank, [])
    assert res_empty.erased_boxes == []
    assert res_empty.stats == {
        "boxes_in": 0,
        "boxes_eligible": 0,
        "boxes_erased": 0,
        "bin_pixels_erased": 0,
        "gray_extra_pixels": 0,
    }

    # Two long vertical rails bridged by a short horizontal wire strictly inside/under a box
    sub = np.zeros((160, 200), dtype=np.uint8)
    cv2.line(sub, (40, 10), (40, 150), 255, 2)
    cv2.line(sub, (120, 10), (120, 150), 255, 2)
    cv2.line(sub, (40, 95), (120, 95), 255, 2)  # short inter-wire H connector
    ext_h, ext_v, _ = _build_local_external_wire_masks(
        sub, 36, 60, 124, 102, char_h=24.0, stroke_w=2.0, is_vertical=False, min_wire_length=24
    )
    assert np.any(ext_v[20:140, 39:42] > 0)
    assert np.any(ext_v[20:140, 119:122] > 0)
    assert int(np.count_nonzero(ext_h[94:97, 45:115] > 0)) >= 50

    # Symmetric vertical connector bridging two horizontal rails
    sub_v = np.zeros((200, 160), dtype=np.uint8)
    cv2.line(sub_v, (10, 40), (150, 40), 255, 2)
    cv2.line(sub_v, (10, 120), (150, 120), 255, 2)
    cv2.line(sub_v, (95, 40), (95, 120), 255, 2)  # short inter-wire V connector
    ext_h2, ext_v2, _ = _build_local_external_wire_masks(
        sub_v, 60, 36, 102, 124, char_h=24.0, stroke_w=2.0, is_vertical=True, min_wire_length=24
    )
    assert np.any(ext_h2[39:42, 20:140] > 0)
    assert np.any(ext_h2[119:122, 20:140] > 0)
    assert int(np.count_nonzero(ext_v2[45:115, 94:97] > 0)) >= 50


def test_text_remover_pass2_public_contract_preserved() -> None:
    """Active Pass-2 entrypoints and guards stay functional for `s2_ocr.py` and existing tests."""
    blank = np.zeros((100, 140), dtype=np.uint8)
    gray = np.full((100, 140), 255, dtype=np.uint8)
    res, telem = verify_and_clean_residual_text_pass2(gray, blank)
    assert res.erased_boxes == []
    assert telem["pass2_ran"] is False
    assert _box_overlaps_any_pass1(100, 10, 130, 30, [(10, 10, 95, 30)]) is True
    ok, _ = should_erase_box(
        TextRemovalBox(
            x0=20, y0=20, x1=70, y1=45, raw_text="R12", score=0.95, det_conf=0.5,
            source="pass2_yolo", has_domain_token=True, domain_roles=("refdes",),
        ),
        400, 400, OCRRecallConfig(), is_pass2=True,
    )
    assert ok is True


# ---------------------------------------------------------------------------
# 3. Analytical Wire Cost Fallback & Eliminated Dead Distance Transforms
# ---------------------------------------------------------------------------


def _make_res_h(eid: str, cx: int, cy: int) -> Element:
    w, h = 44, 18
    x0, y0 = cx - w // 2, cy - h // 2
    return Element(
        id=eid,
        comp_type="res",
        bbox=(x0, y0, w, h),
        cx=float(cx),
        cy=float(cy),
        rotation="R0",
        confidence=0.95,
        pins=[
            Pin(name="1", x=float(x0), y=float(cy), side="L", source="vision"),
            Pin(name="2", x=float(x0 + w), y=float(cy), side="R", source="vision"),
        ],
    )


def test_analytical_cost_field_skips_dead_dt_and_preserves_fallback_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`build_analytical_wire_cost_field` computes distanceTransform only once (on despeckled wire mask)
    and `RETROSCHEM_WIRE_FIELD=off` routes analytically."""
    h, w = 200, 320
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    r1 = _make_res_h("R1", 70, 100)
    r2 = _make_res_h("R2", 250, 100)
    for el in (r1, r2):
        bx, by, bw, bh = el.bbox
        cv2.rectangle(nt, (bx + 3, by + 3), (bx + bw - 3, by + bh - 3), 255, 2)
        cv2.rectangle(gray, (bx + 3, by + 3), (bx + bw - 3, by + bh - 3), 20, 2)
    cv2.line(nt, (92, 100), (228, 100), 255, 3)
    cv2.line(gray, (92, 100), (228, 100), 20, 3)

    vg = VectorGraph(width=w, height=h, avg_stroke_width=3.0)
    body, _, _ = body_masks_mod._build_component_body_masks(h, w, [r1, r2], [], nt, stroke_w=3.0)

    dt_calls = {"count": 0}
    orig_dt = cv2.distanceTransform

    def _spy_dt(*args, **kwargs):
        dt_calls["count"] += 1
        return orig_dt(*args, **kwargs)

    monkeypatch.setattr(analytical_cost_mod.cv2, "distanceTransform", _spy_dt)

    # Only ONE distanceTransform (dt_wire) should execute
    cf = build_analytical_wire_cost_field(
        nt, stroke_w=3.0, comp_elements=[r1, r2], comp_body_mask=body, gray=gray
    )
    assert dt_calls["count"] == 1
    assert isinstance(cf, WireCostField)

    # `trace_pin_connectivity` with an injected `cost_field` must run ZERO distanceTransform calls!
    dt_calls["count"] = 0
    res_inj = trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, cost_field=cf, promote_boundary_ports=False
    )
    assert dt_calls["count"] == 0
    r1_nets = set(res_inj.element_pin_nets["R1"].values())
    r2_nets = set(res_inj.element_pin_nets["R2"].values())
    assert r1_nets and r1_nets == r2_nets

    # `RETROSCHEM_WIRE_FIELD=off` cleanly uses the analytical fallback without neural wire_field
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")
    dt_calls["count"] = 0
    res_off = trace_pin_connectivity(
        nt, vg, [r1, r2], gray=gray, promote_boundary_ports=False
    )
    assert dt_calls["count"] == 1
    assert res_off.element_pin_nets == res_inj.element_pin_nets


def test_resolve_wire_cost_field_runs_heuristic_dotted_at_most_once_on_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When neural wire_field fails after heuristic dotted returns None, fallback must not re-run it."""
    import backend.recognition.wires.neural_cost as nc_mod

    h, w = 120, 160
    nt = np.zeros((h, w), dtype=np.uint8)
    gray = np.full((h, w), 255, dtype=np.uint8)
    body = np.zeros((h, w), dtype=np.uint8)
    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)

    dotted_calls = {"count": 0}

    def _spy_dotted(*args, **kwargs):
        dotted_calls["count"] += 1
        return None, {}

    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "auto")
    monkeypatch.setattr(tracer_mod, "_resolve_heuristic_dotted_mask", _spy_dotted)
    monkeypatch.setattr(nc_mod, "is_wire_field_available", lambda: True)
    monkeypatch.setattr(nc_mod, "is_neural_outlines_enabled", lambda: False)
    monkeypatch.setattr(
        nc_mod, "build_neural_wire_cost_field", lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    )

    cf, _ = tracer_mod._resolve_wire_cost_field(
        None,
        nt,
        vg,
        [],
        [],
        body,
        nt,
        2.0,
        gray=gray,
        bgr=None,
        ocr_tokens=None,
        yolo_junctions=None,
        yolo_crossings=None,
        core_bar_mask=None,
        dotted_mask=None,
        dotted_tracks=None,
        dotted_counts=None,
    )
    assert isinstance(cf, WireCostField)
    assert dotted_calls["count"] == 1


def test_tracer_board_track_extension_handles_h_and_v_symmetrically() -> None:
    """Unified H/V `_extend_board_tracks_across_terminal_posts` masks collinear dashes and keeps crossing wires."""
    h, w = 260, 260
    solid = np.zeros((h, w), dtype=np.uint8)
    body = np.zeros((h, w), dtype=np.uint8)

    # Horizontal track at y=80 spanning x=20..160 with collinear terminal post at x=210 and crossing V wire at x=190
    cv2.line(solid, (165, 80), (208, 80), 255, 2)
    cv2.line(solid, (190, 50), (190, 110), 255, 2)
    post_h = Element(
        id="P1", comp_type="ext_port", bbox=(204, 74, 12, 12), cx=210.0, cy=80.0,
        extras={"port_kind": "terminal_post"},
    )
    mask_h = tracer_mod._extend_board_tracks_across_terminal_posts(
        None, [("H", 80.0, 20.0, 160.0)], [post_h], solid, body, stroke_w=2.0
    )
    assert mask_h is not None
    assert mask_h[80, 175] == 255, "Collinear dash between track and terminal post should be masked"
    assert mask_h[80, 190] == 0, "Perpendicular crossing wire must remain unmasked"

    # Symmetric vertical track at x=80 spanning y=20..160 with post at y=210 and crossing H wire at y=190
    solid_v = np.zeros((h, w), dtype=np.uint8)
    cv2.line(solid_v, (80, 165), (80, 208), 255, 2)
    cv2.line(solid_v, (50, 190), (110, 190), 255, 2)
    post_v = Element(
        id="P2", comp_type="ext_port", bbox=(74, 204, 12, 12), cx=80.0, cy=210.0,
        extras={"port_kind": "terminal_post"},
    )
    mask_v = tracer_mod._extend_board_tracks_across_terminal_posts(
        None, [("V", 80.0, 20.0, 160.0)], [post_v], solid_v, body, stroke_w=2.0
    )
    assert mask_v is not None
    assert mask_v[175, 80] == 255
    assert mask_v[190, 80] == 0


# ---------------------------------------------------------------------------
# 4. Small Legacy Modules Integrity (transistor_arrow, modules, wire_repair, vectorizer, polarity_tta)
# ---------------------------------------------------------------------------


def test_transistor_arrow_fits_body_ring_once_per_bjt_with_identical_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`annotate_transistor_pixels` calls `_fit_ring` ONCE per BJT and matches standalone helpers."""
    gray = np.full((180, 180), 255, dtype=np.uint8)
    cx, cy, rad = 90, 90, 28
    cv2.circle(gray, (cx, cy), rad, 0, 2)
    cv2.line(gray, (cx - 10, cy - 14), (cx - 10, cy + 14), 0, 2)
    cv2.line(gray, (cx - 10, cy - 6), (cx + 16, cy - 22), 0, 2)
    cv2.line(gray, (cx - 10, cy + 6), (cx + 16, cy + 22), 0, 2)
    # Thick arrowhead blob along emitter lead
    tri = np.array([[cx + 14, cy + 20], [cx + 2, cy + 18], [cx + 7, cy + 9]], dtype=np.int32)
    cv2.fillPoly(gray, [tri], 0)

    bbox = (cx - rad, cy - rad, 2 * rad, 2 * rad)
    c_pt = (float(cx + 16), float(cy - 22))
    e_pt = (float(cx + 16), float(cy + 22))
    expected_ring = tx_arrow_mod.body_ring(gray, bbox)
    expected_verdict = tx_arrow_mod.bjt_arrow_verdict(gray, bbox, c_pt, e_pt)
    assert expected_ring is not None

    fit_calls = {"count": 0}
    orig_fit = tx_arrow_mod._fit_ring

    def _spy_fit(*args, **kwargs):
        fit_calls["count"] += 1
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(tx_arrow_mod, "_fit_ring", _spy_fit)

    el = Element(
        id="Q1",
        comp_type="npn",
        bbox=bbox,
        cx=float(cx),
        cy=float(cy),
        pins=[
            Pin(name="C", x=c_pt[0], y=c_pt[1], conf=0.95),
            Pin(name="E", x=e_pt[0], y=e_pt[1], conf=0.95),
        ],
    )
    tx_arrow_mod.annotate_transistor_pixels([el], gray)
    assert fit_calls["count"] == 1, f"Expected single _fit_ring call per BJT, got {fit_calls['count']}"
    assert el.polarity is not None
    assert el.polarity.body_ring == [round(v, 1) for v in expected_ring]
    assert el.polarity.arrow_polarity == expected_verdict.polarity
    assert el.polarity.arrow_emitter == expected_verdict.emitter
    assert el.polarity.arrow_margin == round(expected_verdict.margin, 2)


def test_small_cleaned_modules_live_contracts() -> None:
    """Verify live contracts of `modules.py`, `wire_repair.py`, `vectorizer.py`, and `polarity_tta.py`."""
    # modules.cluster_detected_modules (using canonical common.geometry.UnionFind)
    els = [
        Element(id="Q1", comp_type="npn", bbox=(100, 100, 40, 40), cx=120.0, cy=120.0, part_number="2SC1815"),
        Element(id="R1", comp_type="res", bbox=(160, 100, 30, 15), cx=175.0, cy=108.0),
        Element(id="R2", comp_type="res", bbox=(160, 140, 30, 15), cx=175.0, cy=148.0),
    ]
    mods = modules_mod.cluster_detected_modules(els, 1000, 800, estimated_symbol_px=60.0)
    assert len(mods) == 1
    assert mods[0]["name"] == "Transistor Stage (2SC1815)"
    assert mods[0]["component_count"] == 3

    # wire_repair.find_2d_stipple_dot_ids (top-level cKDTree)
    ids = list(range(1, 10))
    pts = [(float(x * 4), float(y * 4)) for x in range(3) for y in range(3)]
    stipple = wire_repair_mod.find_2d_stipple_dot_ids(ids, pts, radius=15.0, min_neighbors=4, min_span=6.0, min_total=6)
    assert stipple == set(ids)

    # vectorizer.render_vector_preview
    vg = VectorGraph(
        width=120,
        height=80,
        wire_segments=[VecSegment(id=0, x1=10.0, y1=40.0, x2=110.0, y2=40.0, width=2.0, length=100.0, angle_deg=0.0)],
    )
    vis = vectorizer_mod.render_vector_preview(vg)
    assert vis.shape == (80, 120, 3) and vis.dtype == np.uint8
    assert int(np.count_nonzero(vis[:, :, 0] != 26)) > 50

    # polarity_tta.part_number_overrides_polarity
    assert polarity_tta_mod.part_number_overrides_polarity(PolarityInfo(arrow_polarity="npn"), "npn", "pnp") is False
    assert polarity_tta_mod.part_number_overrides_polarity(PolarityInfo(arrow_polarity="pnp"), "npn", "pnp") is True
    assert compute_lattice_stride(2.0) == 2
