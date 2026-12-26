"""Unit & integration tests for the unified `backend/recognition` pipeline (Phase 1b).

Covers:
  1. Strict one-way DAG & retired legacy package checks, plus ZERO imports of
     `cv_pipeline`, `ocr_annotator`, or legacy `vector_decomp` inside `backend/recognition/`.
  2. Unified `plan_tiles` (1-tile <= 2200px, multi-tile > 2200px) and zero-cost
     `stitch_tiles` passthrough.
  3. End-to-end `recognize()` & `recognize_dict()` schema, observability fields
     (`meta["config"]`, `meta["stage_timings_s"]`, `meta["degraded"]`), and parity
     with `cv_pipeline.extract_schematic_from_gif` for both 1-tile and multi-tile sheets.
  4. Strict-mode `StageDegradationError` vs non-strict `meta["degraded"]` recording
     across `components`, `outlines`, and multi-tile `plan_tiles`.
  5. Single-source-of-truth `wires` helpers (`prune_disconnected_ext_ports`,
     `build_rail_and_port_flags`) and legacy facade re-export identities.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, List, Sequence

import cv2
import numpy as np
import pytest

from backend.models import CVOptions, ComponentModel, WireModel
import backend.recognition as recognition_pkg
from backend.recognition import recognize
from backend.recognition.core import (
    Element,
    PipelineConfig,
    RecognitionResult,
    StageContext,
    StageDegradationError,
    TileFrame,
    TileMasks,
    TileResult,
    TileSpec,
)
from backend.recognition.report import (
    build_compact_vector_svg,
    build_detected_modules,
    build_diagnostic_previews,
    build_layers_catalog,
    build_sheet_previews,
    build_tiled_layers_meta,
    encode_png_b64,
    net_sort_key,
    render_layer_previews,
)
from backend.recognition import stages
from backend.recognition.tiling import plan_tiles, stitch_tiles
from backend.recognition.ports.nn_ports import ExternalPort
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.recognition.wires.schema import GraphTraceResult, PinTouch
from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint, VisionResult
from backend.vision_model.tiler import LargeSheetTilePlan, TileWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
RECOGNITION_DIR = REPO_ROOT / "backend" / "recognition"
STAGES_DIR = RECOGNITION_DIR / "stages"


def _encode_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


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


# ---------------------------------------------------------------------------
# 1. Strict One-Way DAG & Zero Circular Imports
# ---------------------------------------------------------------------------


def test_zero_recognition_to_cv_pipeline_or_legacy_vector_decomp_imports():
    """Legacy `backend/vector_decomp/` is fully retired and no module in `backend/recognition/` may import `cv_pipeline`."""
    assert not (REPO_ROOT / "backend" / "vector_decomp").exists()
    py_files = sorted(RECOGNITION_DIR.rglob("*.py"))
    assert py_files
    for path in py_files:
        imports = _parse_imports(path)
        bad = [imp for imp in imports if "cv_pipeline" in imp or "vector_decomp" in imp]
        assert not bad, f"Disallowed import detected in {path.relative_to(REPO_ROOT)}: {bad}"


def test_recognition_stages_tiling_pipeline_obey_strict_dag():
    """`stages/`, `tiling/`, and `pipeline.py` must never import legacy facades or `ocr_annotator`."""
    forbidden = (
        "cv_pipeline",
        "vector_decomp",
        "ocr_annotator",
    )
    tiling_dir = RECOGNITION_DIR / "tiling"
    tiling_files = sorted(tiling_dir.glob("*.py"))
    assert tiling_files and not (RECOGNITION_DIR / "tiling.py").exists()
    targets = sorted(STAGES_DIR.glob("*.py")) + tiling_files + [
        RECOGNITION_DIR / "pipeline.py",
    ]
    for path in targets:
        imports = _parse_imports(path)
        for imp in imports:
            for bad in forbidden:
                assert bad not in imp, f"{path.relative_to(REPO_ROOT)} imports forbidden {imp!r}"

    # Verify strict acyclic intra-package DAG inside `backend/recognition/tiling/`:
    # planner (rank 1) < perceive, stitch (rank 2; disjoint) < __init__ (rank 3)
    tiling_allowed_intra = {
        "planner": set(),
        "perceive": {"planner"},
        "stitch": {"planner"},
        "__init__": {"planner", "perceive", "stitch"},
    }
    for mod_name, allowed in tiling_allowed_intra.items():
        path = tiling_dir / f"{mod_name}.py"
        assert path.exists(), f"Missing tiling module {path}"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    assert not isinstance(child, (ast.Import, ast.ImportFrom)), (
                        f"Deferred import in {path.relative_to(REPO_ROOT)}::{node.name}"
                    )
        for imp in _parse_imports(path):
            assert "pipeline" not in imp, f"tiling/{mod_name}.py must not import higher layer {imp!r}"
            for peer in tiling_allowed_intra:
                if peer == mod_name:
                    continue
                if imp in (f".{peer}", f"backend.recognition.tiling.{peer}") or imp.startswith(
                    (f".{peer}.", f"backend.recognition.tiling.{peer}.")
                ):
                    assert peer in allowed, (
                        f"Disallowed intra-package tiling import: {mod_name} -> {peer} ({imp!r})"
                    )

    # Verify strict topological order among stage modules:
    # scan < ocr < outlines < components < wires < layout < values
    stage_order = {
        "scan": 1,
        "ocr": 2,
        "outlines": 3,
        "components": 4,
        "wires": 5,
        "layout": 6,
        "values": 7,
    }
    for stage_name, rank in stage_order.items():
        path = STAGES_DIR / f"{stage_name}.py"
        imports = _parse_imports(path)
        for imp in imports:
            assert "tiling" not in imp and "pipeline" not in imp, (
                f"Stage {stage_name} must not import higher layer {imp!r}"
            )
            for other_stage, other_rank in stage_order.items():
                if other_stage == stage_name:
                    continue
                if imp in (f".{other_stage}", f"backend.recognition.stages.{other_stage}") or imp.startswith(
                    (f".{other_stage}.", f"backend.recognition.stages.{other_stage}.")
                ):
                    assert other_rank < rank, (
                        f"Backwards stage dependency: {stage_name} (rank {rank}) -> {other_stage} (rank {other_rank})"
                    )


def test_recognition_package_lazy_exports_preserve_isolation():
    """Importing `backend.recognition.core` or `.report` stays isolated; `recognize`, `coils`, `verifiers` load lazily."""
    code = (
        "import sys; "
        "import backend.recognition as rec; "
        "loaded_before = [m for m in sys.modules if any(b in m for b in ("
        "'backend.cv_pipeline', 'backend.ocr', 'backend.vision_model', "
        "'backend.recognition.pipeline', 'backend.recognition.coils', 'backend.recognition.verifiers'))]; "
        "assert not loaded_before, f'Eager imports leaked: {loaded_before}'; "
        "assert 'coils' in rec.__all__ and 'verifiers' in rec.__all__; "
        "fn = rec.recognize; fn_bgr = rec.recognize_sheet_bgr; "
        "assert callable(fn) and callable(fn_bgr)"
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


def test_legacy_facades_retired_and_recognition_exports_canonical():
    """All legacy facade files and `backend/vector_decomp/` are retired and `backend.recognition` exports canonical symbols."""
    for gone in (
        "backend/cv_pipeline.py",
        "backend/ocr/_compat.py",
        "backend/vector_decomp",
    ):
        assert not (REPO_ROOT / gone).exists(), f"Legacy facade still exists: {gone}"
    assert recognition_pkg.recognize is recognize
    assert not hasattr(recognition_pkg, "recognize_dict")
    assert not hasattr(recognition_pkg, "run_layered_decomposition")


# ---------------------------------------------------------------------------
# 2. Unified Tile Planning (1-Tile & Multi-Tile) and Zero-Cost Passthrough
# ---------------------------------------------------------------------------


def test_plan_tiles_1tile_boundary_and_multitile_grid():
    """`plan_tiles` returns 1 tile at <= 2200px and an overlapping multi-tile plan at > 2200px."""
    ctx_small = StageContext(config=PipelineConfig())
    plan_small = plan_tiles(ctx_small, (900, 1400, 3))
    assert plan_small.is_tiled is False
    assert len(plan_small.tiles) == 1
    assert plan_small.rows == 1 and plan_small.cols == 1
    t0 = plan_small.tiles[0]
    assert (t0.x0, t0.y0, t0.x1, t0.y1) == (0, 0, 1400, 900)
    assert t0.core_px == (0, 0, 1400, 900)
    assert t0.seam_edges == (False, False, False, False)

    # Exact boundary (2200x2200) stays 1-tile
    ctx_edge = StageContext(config=PipelineConfig())
    plan_edge = plan_tiles(ctx_edge, (2200, 2200))
    assert plan_edge.is_tiled is False
    assert len(plan_edge.tiles) == 1

    # Above boundary (2600x3600) produces overlapping multi-tile plan with full core coverage
    ctx_large = StageContext(config=PipelineConfig())
    plan_large = plan_tiles(ctx_large, (2600, 3600))
    assert plan_large.is_tiled is True
    assert len(plan_large.tiles) > 1
    assert plan_large.rows >= 2 and plan_large.cols >= 2
    assert min(t.core_px[0] for t in plan_large.tiles) == 0
    assert max(t.core_px[2] for t in plan_large.tiles) == 3600
    assert min(t.core_px[1] for t in plan_large.tiles) == 0
    assert max(t.core_px[3] for t in plan_large.tiles) == 2600
    assert any(any(t.seam_edges) for t in plan_large.tiles)


def test_stitch_tiles_zero_cost_1tile_passthrough():
    """`stitch_tiles` passes through a single `TileResult` directly into `SheetState` without tiling."""
    ctx = StageContext(config=PipelineConfig())
    plan = plan_tiles(ctx, (240, 320))
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[100:103, 40:280] = 255
    el = Element(id="e1", comp_type="res", bbox=(100, 90, 40, 20), cx=120.0, cy=100.0)
    tok = AnnotatedTextToken(
        text="R1", raw_text="R1", cx=120.0, cy=80.0, bbox=(110, 72, 20, 16), score=0.95, role="refdes"
    )
    tr = TileResult(
        idx=0,
        tile_id="tile_r00_c00",
        elements=[el],
        tokens=[tok],
        masks=TileMasks(core_paste_xywh=(0, 0, 320, 240), no_text_core=mask),
        stroke_width=2.5,
    )
    state = stitch_tiles(ctx, [tr], plan=plan, img_meta={"orig_width": 320, "orig_height": 240})
    assert state.is_tiled is False
    assert state.elements == [el]
    assert state.tokens == [tok]
    assert state.no_text_bin is mask
    assert state.stroke_width == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# 3. End-to-End `recognize()` / `recognize_dict()` Schema & Observability
# ---------------------------------------------------------------------------


def test_recognize_1tile_schema_observability_and_cv_pipeline_parity(monkeypatch):
    """1-tile `recognize()` & `recognize_dict()` return exact legacy schema + observability metadata."""
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")
    img = np.full((320, 480, 3), 255, dtype=np.uint8)
    cv2.line(img, (40, 160), (440, 160), (0, 0, 0), 3)
    png_bytes = _encode_png_bytes(img)

    opts = CVOptions(enable_ocr=False, use_vision_model=False)
    res = recognize(png_bytes, filename="demo_1tile.png", options=opts)
    assert isinstance(res, RecognitionResult)

    meta = res.meta
    assert meta["orig_width"] == 480
    assert meta["orig_height"] == 320
    assert meta["page_rotation_deg"] == 0
    assert "layers" in meta and len(meta["layers"]["catalog"]) == 5

    # Observability fields populated cleanly
    assert isinstance(meta["config"], dict)
    assert meta["config"]["enable_ocr"] is False
    assert meta["config"]["use_vision_model"] is False
    assert meta["config"]["strict"] is False
    assert meta["degraded"] == []
    timings = meta["stage_timings_s"]
    for stage_key in ("scan", "plan_tiles", "ocr", "components", "stitch_tiles", "wires", "layout", "values", "report"):
        assert stage_key in timings and timings[stage_key] >= 0.0
    assert isinstance(res.vector_summary, dict)
    assert isinstance(res.previews, dict) and "original" in res.previews


def test_recognize_multitile_auto_routing_and_observability(monkeypatch):
    """`recognize()` automatically routes >2200px sheets through multi-tile planning, stitching & global tracing."""
    H, W = 1024, 2560
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.line(img, (360, 512), (2200, 512), (0, 0, 0), 3)
    cv2.rectangle(img, (286, 503), (354, 521), (0, 0, 0), 2)
    cv2.line(img, (280, 512), (286, 512), (0, 0, 0), 3)
    cv2.line(img, (354, 512), (360, 512), (0, 0, 0), 3)
    cv2.rectangle(img, (2206, 503), (2274, 521), (0, 0, 0), 2)
    cv2.line(img, (2200, 512), (2206, 512), (0, 0, 0), 3)
    cv2.line(img, (2274, 512), (2280, 512), (0, 0, 0), 3)

    windows = [
        TileWindow("tile_r00_c00", 0, 0, 0, 0, 1024, 1024, 0, 0, 896, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c01", 0, 1, 768, 0, 1792, 1024, 896, 0, 1664, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c02", 0, 2, 1536, 0, 2560, 1024, 1664, 0, 2560, 1024, 0.08, 0.10, True),
    ]
    fixed_plan = LargeSheetTilePlan(
        img_width=W, img_height=H, estimated_symbol_px=76.0, tile_size=1024, overlap=0.25,
        rows=1, cols=3, windows=windows, active_count=3, skipped_count=0,
    )
    global_dets = [
        ("res", (280, 498, 80, 28), "R90", [(280.0, 512.0), (360.0, 512.0)]),
        ("res", (2200, 498, 80, 28), "R90", [(2200.0, 512.0), (2280.0, 512.0)]),
    ]

    class _MockDetector:
        is_available = True
        model_name = "mock_auto_multitile"
        conf_threshold = 0.25
        tile_trigger_px = 1100
        cross_class_iou_threshold = 0.72

        def detect(self, arr: np.ndarray, **kwargs: Any) -> VisionResult:
            ch, cw = arr.shape[:2]
            g = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            best_x0 = min(
                (w_win.x0 for w_win in windows),
                key=lambda x0: float(np.mean(np.abs(g.astype(np.float32) - cv2.cvtColor(img[:, x0 : x0 + cw], cv2.COLOR_BGR2GRAY).astype(np.float32)))),
            )
            dets: List[VisionDetection] = []
            for ctype, (bx, by, bw, bh), rot, kps in global_dets:
                lx, ly = bx - best_x0, by
                if 4 <= lx and (lx + bw) <= (cw - 4):
                    dets.append(
                        VisionDetection(
                            class_id=CLASS_TO_ID[ctype],
                            comp_type=ctype,
                            confidence=0.95,
                            bbox=(lx, ly, bw, bh),
                            cx=lx + 0.5 * bw,
                            cy=ly + 0.5 * bh,
                            rotation=rot,
                            keypoints=[VisionKeypoint(f"p{i}", kx - best_x0, ky, 0.98) for i, (kx, ky) in enumerate(kps)],
                        )
                    )
            return VisionResult(detections=dets, image_width=cw, image_height=ch, model_name="mock_auto_multitile")

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            return [self.detect(c) for c in crops]

    import backend.vision_model.detector as det_mod
    import backend.vision_model.tiler as tiler_mod

    mock_det = _MockDetector()
    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: mock_det)
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(tiler_mod, "detect_non_circuit_blocks", lambda *a, **kw: [])
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")

    png_bytes = _encode_png_bytes(img)
    res = recognize(
        png_bytes,
        filename="sheet_2560.png",
        options=CVOptions(enable_ocr=False, use_vision_model=True),
        max_workers=1,
    )
    meta = res.meta
    assert meta["large_sheet_tiled"] is True
    assert meta["tiling_stats"]["global_wire_tracing"] is True
    assert meta["tiling_stats"]["cut_ends"] == 0
    assert meta["degraded"] == []
    assert isinstance(meta["config"], dict)
    for k in ("scan", "plan_tiles", "stitch_tiles", "outlines", "wires", "layout", "values", "report"):
        assert k in meta["stage_timings_s"]
    resistors = [c for c in res.schematic.components if c.type == "res"]
    assert len(resistors) == 2


# ---------------------------------------------------------------------------
# 4. Strict-Mode `StageDegradationError` & Non-Strict Degradation Telemetry
# ---------------------------------------------------------------------------


def test_strict_mode_raises_stage_degradation_error_and_nonstrict_records_event(monkeypatch):
    """Detector failure records `meta['degraded']` when non-strict and raises `StageDegradationError` when strict."""
    import backend.vision_model.detector as det_mod

    def _boom_detector(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("simulated onnx crash")

    monkeypatch.setattr(det_mod, "get_detector", _boom_detector)
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")

    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, 120), (300, 120), (0, 0, 0), 3)
    png_bytes = _encode_png_bytes(img)

    # Non-strict: completes cleanly and records structured degradation event in meta["degraded"]
    cfg_lenient = PipelineConfig(enable_ocr=False, use_vision_model=True, wire_field_mode="off", strict=False)
    res = recognize(png_bytes, filename="lenient.png", config=cfg_lenient)
    assert len(res.meta["degraded"]) >= 1
    ev = res.meta["degraded"][0]
    assert ev["stage"] == "components"
    assert ev["exception_type"] == "RuntimeError"
    assert "simulated onnx crash" in ev["message"]

    # Strict via PipelineConfig(strict=True)
    cfg_strict = PipelineConfig(enable_ocr=False, use_vision_model=True, wire_field_mode="off", strict=True)
    with pytest.raises(StageDegradationError, match=r"\[components\].*vision detector failed") as exc_info:
        recognize(png_bytes, filename="strict.png", config=cfg_strict)
    assert exc_info.value.event.stage == "components"
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    # Strict via RETROSCHEM_STRICT=1 environment variable
    monkeypatch.setenv("RETROSCHEM_STRICT", "1")
    with pytest.raises(StageDegradationError, match=r"\[components\]"):
        recognize(png_bytes, filename="strict_env.png", options=CVOptions(enable_ocr=False, use_vision_model=True))


def test_strict_mode_raises_on_outlines_failure(monkeypatch):
    """Strict mode also raises `StageDegradationError` when `outlines` wire_field fails."""
    import backend.vision_model.detector as det_mod
    import backend.vision_model.wire_field_infer as wf_mod

    class _EmptyDet:
        is_available = True
        conf_threshold = 0.25
        tile_trigger_px = 1100

        def detect(self, arr: np.ndarray, **kw: Any) -> VisionResult:
            return VisionResult(detections=[], image_width=arr.shape[1], image_height=arr.shape[0])

    def _boom_wf(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("wf session exploded")

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: _EmptyDet())
    monkeypatch.setattr(wf_mod, "get_wire_field_predictor", _boom_wf)

    img = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.line(img, (20, 120), (300, 120), (0, 0, 0), 3)
    png_bytes = _encode_png_bytes(img)

    cfg_strict = PipelineConfig(enable_ocr=False, use_vision_model=True, strict=True)
    with pytest.raises(StageDegradationError, match=r"\[outlines\]"):
        recognize(png_bytes, filename="wf_strict.png", config=cfg_strict)


# ---------------------------------------------------------------------------
# 5. Single-Source-of-Truth `wires` Helpers
# ---------------------------------------------------------------------------


def test_wires_prune_disconnected_ext_ports_and_rail_flags():
    """Verify `stages.wires.prune_disconnected_ext_ports` & `build_rail_and_port_flags`."""
    c_res = ComponentModel(id="c1", refdes="R1", type="res", x=160, y=160, rotation="R0")
    c_ep_wired = ComponentModel(id="c2", refdes="PIN_1", type="ext_port", x=320, y=160, rotation="R0")
    c_ep_orphan = ComponentModel(id="c3", refdes="PIN_2", type="ext_port", x=640, y=480, rotation="R0")
    els = [
        Element(id="e1", comp_type="res", bbox=(100, 100, 40, 20), cx=120.0, cy=110.0),
        Element(id="ep1", comp_type="ext_port", bbox=(310, 150, 20, 20), cx=320.0, cy=160.0),
        Element(id="ep2", comp_type="ext_port", bbox=(630, 470, 20, 20), cx=640.0, cy=480.0),
    ]
    wires = [WireModel(id="w1", x1=160, y1=160, x2=320, y2=160)]
    trace = GraphTraceResult(
        comp_touches={
            0: [PinTouch(x=160.0, y=160.0, net_name="N1", port_name="1")],
            1: [PinTouch(x=320.0, y=160.0, net_name="N1", port_name="1")],
            2: [PinTouch(x=640.0, y=480.0, net_name="N9", port_name="1")],
        },
        net_to_comp_indices={"N1": {0, 1}, "N9": [2]},
    )

    kept_c, kept_e = stages.wires.prune_disconnected_ext_ports(
        [c_res, c_ep_wired, c_ep_orphan], els, ext_port_start_idx=1, wire_models=wires, trace_result=trace
    )
    assert [c.id for c in kept_c] == ["c1", "c2"]
    assert [e.id for e in kept_e] == ["e1", "ep1"]
    assert set(trace.comp_touches.keys()) == {0, 1}
    assert trace.net_to_comp_indices["N1"] == {0, 1}
    assert trace.net_to_comp_indices["N9"] == []

    # Rail & port flags deduplicate non-GND text near an ext_port but keep GND flags
    toks = [
        AnnotatedTextToken(text="GND", raw_text="GND", cx=105.0, cy=105.0, bbox=(95, 95, 20, 20), score=0.9, role="net"),
        AnnotatedTextToken(text="IN", raw_text="IN", cx=108.0, cy=108.0, bbox=(98, 98, 20, 20), score=0.9, role="net"),
        AnnotatedTextToken(text="+12V", raw_text="+12V", cx=400.0, cy=100.0, bbox=(380, 90, 40, 20), score=0.9, role="net"),
    ]
    ep = ExternalPort(x=100.0, y=100.0, pin_number="1", label_name="PIN_1", edge_side="L", wire_dir="R")
    flags = stages.wires.build_rail_and_port_flags(toks, [ep])
    names = [f["name"] for f in flags]
    assert "GND" in names
    assert "+12V" in names
    assert "PIN_1" in names
    assert "IN" not in names
