"""Phase 2 recognition pipeline tests: verifier pipeline, single-pass magnetic grouping & OCR, and strict mode.

Covers:
  1. Pure `vision_to_elements` + configurable `VERIFIER_PIPELINE` / `run_verifiers` + zero deferred imports in `fusion.py`.
  2. Independent toggling of every `VerifierFlags` switch (`diode_pixel`, `polcap_plus`,
     `bjt_polarity_tta`, `junction_dot_vs_tee`, `ind_tap_sides`, `ocr_type_reconcile`).
  3. Real-tile execution with `PipelineConfig(strict=True)` and `RETROSCHEM_STRICT=1`
     producing ZERO `meta["degraded"]` events.
  4. Forced stage failures raising `StageDegradationError` in strict mode and recording
     structured `meta["degraded"]` entries in non-strict mode (`plan_tiles`, `s5_wires`, `s7_values`).
  5. Single global `apply_magnetic_grouping_and_sync_taps` call on multi-tile sheets (even with
     `wire_field_mode="off"`) and single global OCR labeling pass on both 1-tile and multi-tile sheets.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Any, List, Sequence

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.ocr import associate as ocr_associate_mod
from backend.ocr import large_sheet as ocr_large_sheet_mod
from backend.recognition import recognize
from backend.recognition.core import (
    Element,
    PipelineConfig,
    PolarityInfo,
    StageContext,
    StageDegradationError,
    VerifierFlags,
)
from backend.recognition.stages import s3_components, s5_wires
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.vision_model import fusion as fusion_mod
from backend.vision_model.fusion import (
    VERIFIER_PIPELINE,
    fuse_vision_and_vector_geometry,
    run_verifiers,
    vision_to_elements,
)
from backend.vision_model.schema import (
    CLASS_TO_ID,
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from backend.vision_model.tiler import LargeSheetTilePlan, TileWindow

REPO_ROOT = Path(__file__).resolve().parents[1]
HIRES_TILES = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
TILE_01 = HIRES_TILES / "tile_01_mic_preamp.png"
TILE_08 = HIRES_TILES / "tile_08_af_muting.png"


def _encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# 1. Pure vision_to_elements, VERIFIER_PIPELINE & Top-Level Imports in fusion.py
# ---------------------------------------------------------------------------


def test_fusion_has_no_deferred_in_function_imports_and_canonical_verifier_pipeline():
    """`fusion.py` must have zero deferred in-function imports and expose all 5 ordered verifier steps."""
    fusion_path = REPO_ROOT / "backend" / "vision_model" / "fusion.py"
    tree = ast.parse(fusion_path.read_text(encoding="utf-8"), filename=str(fusion_path))
    deferred: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for child in ast.walk(node):
                if isinstance(child, (ast.Import, ast.ImportFrom)):
                    deferred.append(f"{node.name}:L{child.lineno}")
    assert deferred == [], f"Unexpected deferred in-function imports in fusion.py: {deferred}"

    step_names = [step.name for step in VERIFIER_PIPELINE]
    assert step_names == [
        "bjt_polarity_tta",
        "diode_pixel",
        "ind_tap_sides",
        "polcap_plus",
        "junction_dot_vs_tee",
    ]


def test_vision_to_elements_is_pure_without_pixel_verifiers():
    """`vision_to_elements` converts NN detections/junctions/crossings without touching pixels or running verifiers."""
    vg = VectorGraph(width=400, height=400, avg_stroke_width=2.0)
    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=CLASS_TO_ID["cap"],
                comp_type="cap",
                bbox=(100, 100, 32, 44),
                cx=116.0,
                cy=122.0,
                confidence=0.88,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("p0", 116.0, 100.0, 0.95),
                    VisionKeypoint("p1", 116.0, 144.0, 0.95),
                ],
            ),
            VisionDetection(
                class_id=CLASS_TO_ID["npn"],
                comp_type="npn",
                bbox=(220, 200, 56, 56),
                cx=248.0,
                cy=228.0,
                confidence=0.90,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("B", 220.0, 228.0, 0.95),
                    VisionKeypoint("C", 268.0, 204.0, 0.95),
                    VisionKeypoint("E", 268.0, 252.0, 0.95),
                ],
            ),
        ],
        junctions=[VisionJunction(x=50.0, y=50.0, confidence=0.92)],
        crossings=[VisionCrossing(x=320.0, y=60.0, confidence=0.91)],
        cap_plus_marks=[VisionCapPlus(x=104.0, y=92.0, confidence=0.90, bbox=(99, 87, 10, 10))],
        model_name="mock_yolo.onnx",
    )

    pure = vision_to_elements(vres, vg)
    assert pure.vision_active is True
    assert [e.id for e in pure.elements] == ["vis_1", "vis_2"]
    cap_el = next(e for e in pure.elements if e.comp_type == "cap")
    npn_el = next(e for e in pure.elements if e.comp_type == "npn")
    # No verifier mutations applied
    assert cap_el.polarity is None or cap_el.polarity.plus_mark is None
    assert npn_el.polarity is None or npn_el.polarity.polarity_votes is None
    assert npn_el.polarity is None or npn_el.polarity.arrow_polarity is None
    assert len(pure.junctions) == 1
    assert pure.dot_junctions == pure.junctions
    assert pure.t_junctions == []
    assert len(pure.crossings) == 1
    assert "verifiers_run" not in pure.stats


# ---------------------------------------------------------------------------
# 2. Independent Toggling of All 6 VerifierFlags Switches
# ---------------------------------------------------------------------------


def test_verifier_flag_diode_pixel_toggle(monkeypatch: pytest.MonkeyPatch):
    """Toggling `VerifierFlags.diode_pixel` independently enables/skips pixel diode verification & bridge diodes."""
    calls = {"diag": 0, "reconcile": 0}

    def _spy_diag(binary: np.ndarray, **kw: Any) -> List[Element]:
        calls["diag"] += 1
        return [
            Element(
                id="",
                comp_type="diode",
                bbox=(80, 80, 32, 32),
                cx=96.0,
                cy=96.0,
                rotation="R0",
                confidence=0.85,
                polarity=PolarityInfo(diagonal_bridge_diode=True),
            )
        ]

    def _spy_reconcile(binary: np.ndarray, elements: List[Element], **kw: Any) -> None:
        calls["reconcile"] += 1
        for el in elements:
            if el.comp_type == "diode":
                el.ensure_polarity().pixel_verified_diode = True

    monkeypatch.setattr(fusion_mod, "detect_diagonal_bridge_diodes", _spy_diag)
    monkeypatch.setattr(fusion_mod, "reconcile_diodes_and_polcaps_pixel", _spy_reconcile)

    binary = np.zeros((200, 200), dtype=np.uint8)
    vg = VectorGraph(width=200, height=200, avg_stroke_width=2.0)

    res_off = fuse_vision_and_vector_geometry(
        None, vg, binary=binary, verifiers=VerifierFlags(diode_pixel=False)
    )
    assert calls == {"diag": 0, "reconcile": 0}
    assert "diode_pixel" not in res_off.stats["verifiers_run"]
    assert res_off.elements == []

    res_on = fuse_vision_and_vector_geometry(
        None, vg, binary=binary, verifiers=VerifierFlags(diode_pixel=True)
    )
    assert calls == {"diag": 1, "reconcile": 1}
    assert "diode_pixel" in res_on.stats["verifiers_run"]
    assert len(res_on.elements) == 1
    assert res_on.elements[0].polarity is not None
    assert res_on.elements[0].polarity.pixel_verified_diode is True


def test_verifier_flag_polcap_plus_toggle():
    """Toggling `VerifierFlags.polcap_plus` independently controls `cap_plus` attachment & `cap -> polcap` promotion."""
    vg = VectorGraph(width=240, height=240, avg_stroke_width=2.0)
    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=CLASS_TO_ID["cap"],
                comp_type="cap",
                bbox=(100, 100, 32, 48),
                cx=116.0,
                cy=124.0,
                confidence=0.85,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("p0", 116.0, 100.0, 0.95),
                    VisionKeypoint("p1", 116.0, 148.0, 0.95),
                ],
            )
        ],
        cap_plus_marks=[VisionCapPlus(x=104.0, y=90.0, confidence=0.88, bbox=(99, 85, 10, 10))],
        model_name="mock.onnx",
    )

    res_off = fuse_vision_and_vector_geometry(
        vres, vg, verifiers=VerifierFlags(polcap_plus=False)
    )
    assert "polcap_plus" not in res_off.stats["verifiers_run"]
    assert res_off.elements[0].comp_type == "cap"
    assert res_off.elements[0].polarity is None or res_off.elements[0].polarity.plus_mark is None
    assert res_off.stats["cap_plus_attached"] == 0

    res_on = fuse_vision_and_vector_geometry(
        vres, vg, verifiers=VerifierFlags(polcap_plus=True)
    )
    assert "polcap_plus" in res_on.stats["verifiers_run"]
    assert res_on.elements[0].comp_type == "polcap"
    assert res_on.elements[0].rotation == "R0"
    assert res_on.elements[0].polarity is not None
    assert res_on.elements[0].polarity.plus_mark is not None
    assert res_on.elements[0].polarity.plus_mark["side"] == "T"
    assert res_on.stats["cap_plus_attached"] == 1
    assert res_on.stats["cap_plus_promoted_polcaps"] == 1


def test_verifier_flag_bjt_polarity_tta_toggle():
    """Toggling `VerifierFlags.bjt_polarity_tta` independently enables/skips BJT arrow + multi-view TTA refinement."""
    gray = np.full((240, 240), 255, dtype=np.uint8)
    cv2.circle(gray, (120, 120), 24, 0, 2)
    vg = VectorGraph(width=240, height=240, avg_stroke_width=2.0)

    class _FlipToPnpDetector:
        is_available = True
        calls = 0

        def detect(self, canvas: np.ndarray, **kw: Any) -> VisionResult:
            self.calls += 1
            # Return high-confidence `pnp` centered on every cell placed in the 640x640 TTA canvas
            dets: List[VisionDetection] = []
            for cell_sz in (200, 264):
                per_row = max(1, 640 // cell_sz)
                for k in range(per_row * per_row):
                    ox = (k % per_row) * cell_sz + cell_sz // 2 - 4
                    oy = (k // per_row) * cell_sz + cell_sz // 2 - 4
                    dets.append(
                        VisionDetection(
                            class_id=CLASS_TO_ID["pnp"],
                            comp_type="pnp",
                            bbox=(ox - 24, oy - 24, 48, 48),
                            cx=float(ox),
                            cy=float(oy),
                            confidence=0.95,
                            rotation="R0",
                        )
                    )
            return VisionResult(detections=dets, image_width=640, image_height=640, model_name="mock_tta")

    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=CLASS_TO_ID["npn"],
                comp_type="npn",
                bbox=(92, 92, 56, 56),
                cx=120.0,
                cy=120.0,
                confidence=0.70,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("B", 92.0, 120.0, 0.95),
                    VisionKeypoint("C", 140.0, 96.0, 0.95),
                    VisionKeypoint("E", 140.0, 144.0, 0.95),
                ],
            )
        ],
        model_name="mock.onnx",
    )

    det_off = _FlipToPnpDetector()
    res_off = fuse_vision_and_vector_geometry(
        vres, vg, gray=gray, verifiers=VerifierFlags(bjt_polarity_tta=False), detector=det_off
    )
    assert det_off.calls == 0
    assert "bjt_polarity_tta" not in res_off.stats["verifiers_run"]
    assert res_off.elements[0].comp_type == "npn"
    assert res_off.elements[0].polarity is None or res_off.elements[0].polarity.polarity_votes is None
    assert res_off.elements[0].polarity is None or res_off.elements[0].polarity.arrow_polarity is None

    det_on = _FlipToPnpDetector()
    res_on = fuse_vision_and_vector_geometry(
        vres, vg, gray=gray, verifiers=VerifierFlags(bjt_polarity_tta=True), detector=det_on
    )
    assert det_on.calls >= 1
    assert "bjt_polarity_tta" in res_on.stats["verifiers_run"]
    assert res_on.elements[0].comp_type == "pnp"
    assert res_on.elements[0].polarity is not None
    assert res_on.elements[0].polarity.polarity_votes is not None


def test_verifier_flag_junction_dot_vs_tee_toggle():
    """Toggling `VerifierFlags.junction_dot_vs_tee` controls pixel dot vs 3-way T-junction separation."""
    binary = np.zeros((240, 240), dtype=np.uint8)
    # 1. Clean 3-way T-junction at (60, 120) — NO filled solder dot
    cv2.line(binary, (20, 120), (100, 120), 255, 2)
    cv2.line(binary, (60, 120), (60, 180), 255, 2)
    # 2. Filled 4-way solder dot at (170, 120)
    cv2.line(binary, (130, 120), (210, 120), 255, 2)
    cv2.line(binary, (170, 60), (170, 180), 255, 2)
    cv2.circle(binary, (170, 120), 5, 255, -1)

    vg = VectorGraph(width=240, height=240, avg_stroke_width=2.0)
    vres = VisionResult(
        junctions=[
            VisionJunction(x=60.0, y=120.0, confidence=0.90),
            VisionJunction(x=170.0, y=120.0, confidence=0.92),
        ],
        model_name="mock.onnx",
    )

    res_off = fuse_vision_and_vector_geometry(
        vres, vg, binary=binary, verifiers=VerifierFlags(junction_dot_vs_tee=False)
    )
    assert "junction_dot_vs_tee" not in res_off.stats["verifiers_run"]
    assert len(res_off.dot_junctions) == 2
    assert res_off.t_junctions == []

    res_on = fuse_vision_and_vector_geometry(
        vres, vg, binary=binary, verifiers=VerifierFlags(junction_dot_vs_tee=True)
    )
    assert "junction_dot_vs_tee" in res_on.stats["verifiers_run"]
    assert len(res_on.dot_junctions) == 1
    assert len(res_on.t_junctions) == 1
    assert abs(res_on.t_junctions[0][0] - 60.0) <= 1.0
    assert abs(res_on.dot_junctions[0][0] - 170.0) <= 1.0


def test_verifier_flag_ind_tap_sides_toggle():
    """Toggling `VerifierFlags.ind_tap_sides` controls pixel wire probing on spine-aligned coil taps."""
    binary = np.zeros((260, 260), dtype=np.uint8)
    # Draw an exiting tap wire strictly on the RIGHT (+x, local "R") of a vertical R0 coil bbox (100..124, 80..180)
    cv2.line(binary, (124, 130), (165, 130), 255, 2)

    vg = VectorGraph(width=260, height=260, avg_stroke_width=2.0)
    # tap1 sits right on the spine chord (x=110 -> lat_px=0.0 -> default local_side="L")
    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=CLASS_TO_ID["ind"],
                comp_type="ind",
                bbox=(100, 80, 24, 100),
                cx=112.0,
                cy=130.0,
                confidence=0.92,
                rotation="R0",
                keypoints=[
                    VisionKeypoint("p0", 110.0, 82.0, 0.96),
                    VisionKeypoint("p1", 110.0, 178.0, 0.95),
                    VisionKeypoint("tap1", 110.0, 130.0, 0.88),
                    VisionKeypoint("tap2", 0.0, 0.0, 0.01),
                ],
            )
        ],
        model_name="mock.onnx",
    )

    res_off = fuse_vision_and_vector_geometry(
        vres, vg, binary=binary, verifiers=VerifierFlags(ind_tap_sides=False)
    )
    assert "ind_tap_sides" not in res_off.stats["verifiers_run"]
    assert res_off.elements[0].coil is not None and res_off.elements[0].coil.coil_taps is not None
    assert res_off.elements[0].coil.coil_taps[0]["side"] == "L"

    res_on = fuse_vision_and_vector_geometry(
        vres, vg, binary=binary, verifiers=VerifierFlags(ind_tap_sides=True)
    )
    assert "ind_tap_sides" in res_on.stats["verifiers_run"]
    assert res_on.elements[0].coil is not None and res_on.elements[0].coil.coil_taps is not None
    assert res_on.elements[0].coil.coil_taps[0]["side"] == "R"


def test_verifier_flag_ocr_type_reconcile_toggle_and_lightweight_contract():
    """`ocr_type_reconcile` updates ambiguous types only when enabled, and NEVER stamps refdes/value/part_number."""
    def _make_scene():
        els = [
            Element(id="e1", comp_type="res", bbox=(80, 80, 48, 20), cx=104.0, cy=90.0, rotation="R90", confidence=0.86),
            Element(id="e2", comp_type="cap", bbox=(280, 80, 28, 40), cx=294.0, cy=100.0, rotation="R0", confidence=0.72),
            Element(id="e3", comp_type="diode", bbox=(480, 80, 28, 40), cx=494.0, cy=100.0, rotation="R0", confidence=0.80),
        ]
        toks = [
            AnnotatedTextToken("VR702", "VR702", 104.0, 62.0, (86, 54, 36, 16), 0.95, "refdes", "varres"),
            AnnotatedTextToken("470n", "0.47/50", 322.0, 100.0, (310, 92, 42, 16), 0.94, "value", "polcap", 4.7e-7),
            AnnotatedTextToken("02Z15A", "02Z15A", 522.0, 100.0, (512, 92, 46, 16), 0.95, "part_number", "zener"),
        ]
        return els, toks

    els_off, toks_off = _make_scene()
    n_off = s3_components.ocr_type_reconcile(
        els_off, toks_off, verifiers=VerifierFlags(ocr_type_reconcile=False)
    )
    assert n_off == 0
    assert [e.comp_type for e in els_off] == ["res", "cap", "diode"]

    els_on, toks_on = _make_scene()
    n_on = s3_components.ocr_type_reconcile(
        els_on, toks_on, verifiers=VerifierFlags(ocr_type_reconcile=True)
    )
    assert n_on == 3
    assert [e.comp_type for e in els_on] == ["varres", "polcap", "zener"]
    # Diode -> zener syncs 180-deg rotation
    assert els_on[2].rotation == "R180"
    # Lightweight contract: NEVER stamps refdes/value/part_number or mutates token assignment!
    for e in els_on:
        assert e.refdes is None
        assert e.value is None
        assert e.part_number is None
    assert all(t.assigned_element_id is None for t in toks_on)


def test_extract_components_layer_passes_ctx_verifiers_to_fusion():
    """`s3_components.extract_components_layer` threads `ctx.config.verifiers` directly to fusion."""
    h, w = 240, 240
    gray = np.full((h, w), 255, dtype=np.uint8)
    binary = np.zeros((h, w), dtype=np.uint8)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    bg = BackgroundLayer(orig_gray=gray, orig_binary=binary, orig_bgr=bgr, stroke_width=2.0)
    txt = TextLayer(
        tokens=[],
        no_text_gray=gray,
        no_text_binary=binary,
        no_text_bgr=bgr,
        text_mask=np.zeros((h, w), dtype=np.uint8),
    )

    class _CapPlusDet:
        is_available = True
        conf_threshold = 0.25
        tile_trigger_px = 1100

        def detect(self, arr: np.ndarray, **kw: Any) -> VisionResult:
            return VisionResult(
                detections=[
                    VisionDetection(
                        class_id=CLASS_TO_ID["cap"],
                        comp_type="cap",
                        bbox=(100, 100, 32, 48),
                        cx=116.0,
                        cy=124.0,
                        confidence=0.86,
                        rotation="R0",
                        keypoints=[
                            VisionKeypoint("p0", 116.0, 100.0, 0.95),
                            VisionKeypoint("p1", 116.0, 148.0, 0.95),
                        ],
                    )
                ],
                cap_plus_marks=[VisionCapPlus(x=104.0, y=90.0, confidence=0.90, bbox=(99, 85, 10, 10))],
                image_width=w,
                image_height=h,
                model_name="mock_cp.onnx",
            )

    ctx_off = StageContext(
        config=PipelineConfig(
            enable_ocr=False,
            use_vision_model=True,
            wire_field_mode="off",
            verifiers=VerifierFlags(polcap_plus=False),
        )
    )
    comp_off = s3_components.extract_components_layer(
        bg, txt, use_vision_model=True, enable_local_ocr=False, ctx=ctx_off, get_detector_fn=lambda: _CapPlusDet()
    )
    assert comp_off.elements[0].comp_type == "cap"
    assert "polcap_plus" not in comp_off.fusion_stats["verifiers_run"]

    ctx_on = StageContext(
        config=PipelineConfig(
            enable_ocr=False,
            use_vision_model=True,
            wire_field_mode="off",
            verifiers=VerifierFlags(polcap_plus=True),
        )
    )
    comp_on = s3_components.extract_components_layer(
        bg, txt, use_vision_model=True, enable_local_ocr=False, ctx=ctx_on, get_detector_fn=lambda: _CapPlusDet()
    )
    assert comp_on.elements[0].comp_type == "polcap"
    assert "polcap_plus" in comp_on.fusion_stats["verifiers_run"]


# ---------------------------------------------------------------------------
# 3. Real Tiles Under strict=True / RETROSCHEM_STRICT=1 (ZERO Degradations)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_path", [TILE_01, TILE_08])
def test_real_tiles_succeed_under_strict_mode_with_zero_degradations(
    tile_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Real vintage tiles run cleanly with `strict=True` and `RETROSCHEM_STRICT=1`, emitting 0 degradations."""
    if not tile_path.is_file():
        pytest.skip(f"Missing real tile fixture: {tile_path}")

    raw = tile_path.read_bytes()
    res_cfg = recognize(raw, filename=tile_path.name, config=PipelineConfig(strict=True))
    assert res_cfg.meta["config"]["strict"] is True
    assert res_cfg.meta["degraded"] == []
    assert len(res_cfg.schematic.components) >= 12
    assert len(res_cfg.schematic.wires) >= 20

    monkeypatch.setenv("RETROSCHEM_STRICT", "1")
    res_env = recognize(raw, filename=tile_path.name, options=CVOptions())
    assert res_env.meta["config"]["strict"] is True
    assert res_env.meta["degraded"] == []
    assert len(res_env.schematic.components) == len(res_cfg.schematic.components)


# ---------------------------------------------------------------------------
# 4. Forced Stage Errors: Strict StageDegradationError vs Non-Strict meta["degraded"]
# ---------------------------------------------------------------------------


def test_forced_s7_values_error_strict_vs_nonstrict(monkeypatch: pytest.MonkeyPatch):
    """Forced `s7_values` OCR failure raises `StageDegradationError` when strict and records `meta['degraded']` when lenient."""
    if not TILE_01.is_file():
        pytest.skip("tile_01_mic_preamp.png not present")

    def _boom_ocr(*a: Any, **kw: Any) -> Any:
        raise RuntimeError("forced s7 ocr crash")

    monkeypatch.setattr(ocr_associate_mod, "annotate_elements_with_ocr", _boom_ocr)
    raw = TILE_01.read_bytes()

    res_lenient = recognize(raw, filename=TILE_01.name, config=PipelineConfig(strict=False))
    s7_events = [ev for ev in res_lenient.meta["degraded"] if ev["stage"] == "s7_values"]
    assert len(s7_events) == 1
    assert s7_events[0]["exception_type"] == "RuntimeError"
    assert "forced s7 ocr crash" in s7_events[0]["message"]

    with pytest.raises(StageDegradationError, match=r"\[s7_values\]") as exc_info:
        recognize(raw, filename=TILE_01.name, config=PipelineConfig(strict=True))
    assert exc_info.value.event.stage == "s7_values"
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    monkeypatch.setenv("RETROSCHEM_STRICT", "1")
    with pytest.raises(StageDegradationError, match=r"\[s7_values\]"):
        recognize(raw, filename=TILE_01.name, options=CVOptions())


def test_forced_s5_magnetic_grouping_error_strict_vs_nonstrict(monkeypatch: pytest.MonkeyPatch):
    """Forced `s5_wires` magnetic grouping failure raises in strict mode and degrades cleanly when non-strict."""
    img = np.full((320, 420, 3), 255, dtype=np.uint8)
    cv2.line(img, (100, 100), (100, 220), (0, 0, 0), 3)
    cv2.line(img, (180, 100), (180, 220), (0, 0, 0), 3)
    raw = _encode_png(img)

    class _TwoIndDetector:
        is_available = True
        conf_threshold = 0.25
        tile_trigger_px = 1100
        model_name = "mock_2ind"

        def detect(self, arr: np.ndarray, **kw: Any) -> VisionResult:
            h, w = arr.shape[:2]
            return VisionResult(
                detections=[
                    VisionDetection(
                        class_id=CLASS_TO_ID["ind"], comp_type="ind",
                        bbox=(90, 100, 24, 80), cx=102.0, cy=140.0, confidence=0.92, rotation="R0",
                        keypoints=[VisionKeypoint("p0", 100.0, 100.0, 0.95), VisionKeypoint("p1", 100.0, 180.0, 0.95)],
                    ),
                    VisionDetection(
                        class_id=CLASS_TO_ID["ind"], comp_type="ind",
                        bbox=(160, 100, 24, 80), cx=172.0, cy=140.0, confidence=0.92, rotation="R180",
                        keypoints=[VisionKeypoint("p0", 172.0, 180.0, 0.95), VisionKeypoint("p1", 172.0, 100.0, 0.95)],
                    ),
                ],
                image_width=w, image_height=h, model_name="mock_2ind",
            )

    import backend.vision_model.detector as det_mod

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: _TwoIndDetector())
    monkeypatch.setattr(
        s5_wires,
        "apply_magnetic_grouping_and_sync_taps",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("forced mag crash")),
    )

    cfg_lenient = PipelineConfig(enable_ocr=False, use_vision_model=True, wire_field_mode="off", strict=False)
    res_lenient = recognize(raw, filename="mag_err.png", config=cfg_lenient)
    assert any(ev["stage"] == "s5_wires" and "forced mag crash" in ev["message"] for ev in res_lenient.meta["degraded"])

    cfg_strict = PipelineConfig(enable_ocr=False, use_vision_model=True, wire_field_mode="off", strict=True)
    with pytest.raises(StageDegradationError, match=r"\[s5_wires\].*magnetic grouping failed"):
        recognize(raw, filename="mag_err.png", config=cfg_strict)


def test_forced_plan_tiles_coarse_prescan_error_strict_vs_nonstrict(monkeypatch: pytest.MonkeyPatch):
    """Forced `plan_tiles` coarse pre-scan error raises in strict mode and records `meta['degraded']` when non-strict."""
    from backend.recognition.tiling import plan_tiles
    import backend.vision_model.tiler as tiler_mod

    H, W = 1024, 2560
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    windows = [
        TileWindow("tile_r00_c00", 0, 0, 0, 0, 1024, 1024, 0, 0, 896, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c01", 0, 1, 768, 0, 1792, 1024, 896, 0, 1664, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c02", 0, 2, 1536, 0, 2560, 1024, 1664, 0, 2560, 1024, 0.08, 0.10, True),
    ]
    fixed_plan = LargeSheetTilePlan(
        img_width=W, img_height=H, estimated_symbol_px=76.0, tile_size=1024, overlap=0.25,
        rows=1, cols=3, windows=windows, active_count=3, skipped_count=0,
    )
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(
        tiler_mod,
        "detect_large_schematic_tiled",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("forced coarse prescan boom")),
    )

    class _DummyDet:
        is_available = True

    ctx_lenient = StageContext(config=PipelineConfig(strict=False))
    plan = plan_tiles(ctx_lenient, img.shape, bgr=img, detector=_DummyDet(), force_tiled=True)
    assert plan.is_tiled is True
    assert len(plan.tiles) == 3
    assert any(ev.stage == "plan_tiles" and "forced coarse prescan boom" in ev.message for ev in ctx_lenient.degraded)

    ctx_strict = StageContext(config=PipelineConfig(strict=True))
    with pytest.raises(StageDegradationError, match=r"\[plan_tiles\].*coarse tiled vision pre-scan failed"):
        plan_tiles(ctx_strict, img.shape, bgr=img, detector=_DummyDet(), force_tiled=True)


# ---------------------------------------------------------------------------
# 5. Single Global Magnetic Grouping & Single Global Labeling Pass
# ---------------------------------------------------------------------------


def test_single_global_magnetic_grouping_on_multitile_sheet(monkeypatch: pytest.MonkeyPatch):
    """Multi-tile pipeline runs `apply_magnetic_grouping_and_sync_taps` ONCE globally (zero per-tile runs)."""
    H, W = 1024, 2560
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Draw a 2-winding vertical iron-core transformer in Tile 0 (R0 left + R180 right + twin iron core bars)
    for k in range(4):
        cy = 440 + k * 20
        cv2.ellipse(img, (340, cy), (10, 10), 0, -90, 90, (0, 0, 0), 2)
        cv2.ellipse(img, (396, cy), (10, 10), 0, 90, 270, (0, 0, 0), 2)
    # Twin iron core bars strictly in the gap
    cv2.line(img, (365, 432), (365, 512), (0, 0, 0), 2)
    cv2.line(img, (371, 432), (371, 512), (0, 0, 0), 2)
    # External leads
    cv2.line(img, (240, 430), (340, 430), (0, 0, 0), 3)
    cv2.line(img, (240, 510), (340, 510), (0, 0, 0), 3)
    cv2.line(img, (396, 430), (500, 430), (0, 0, 0), 3)
    cv2.line(img, (396, 510), (500, 510), (0, 0, 0), 3)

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
        ("ind", (338, 430, 14, 80), "R0", [(340.0, 430.0), (340.0, 510.0)]),
        ("ind", (384, 430, 14, 80), "R180", [(396.0, 510.0), (396.0, 430.0)]),
    ]

    class _TxDetector:
        is_available = True
        model_name = "mock_tx_sheet"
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
            return VisionResult(detections=dets, image_width=cw, image_height=ch, model_name="mock_tx_sheet")

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            return [self.detect(c) for c in crops]

    import backend.vision_model.detector as det_mod
    import backend.vision_model.tiler as tiler_mod

    orig_mag = s5_wires.apply_magnetic_grouping_and_sync_taps
    mag_calls = {"n": 0}

    def _spy_mag(*a: Any, **kw: Any) -> Any:
        mag_calls["n"] += 1
        return orig_mag(*a, **kw)

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: _TxDetector())
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(tiler_mod, "detect_non_circuit_blocks", lambda *a, **kw: [])
    monkeypatch.setattr(s5_wires, "apply_magnetic_grouping_and_sync_taps", _spy_mag)

    # Works cleanly even with wire_field_mode="off" (no longer gated on outlines.probs_u8!)
    cfg = PipelineConfig(enable_ocr=False, use_vision_model=True, wire_field_mode="off", strict=True)
    res = recognize(_encode_png(img), filename="tx_multitile.png", config=cfg, max_workers=1)

    assert mag_calls["n"] == 1, f"Expected magnetic grouping ONCE globally, got {mag_calls['n']} calls"
    assert res.meta["degraded"] == []
    inds = [c for c in res.schematic.components if c.type == "ind"]
    assert len(inds) == 2
    gids = {c.annotations.get("magnetic_group_id") for c in inds}
    assert len(gids) == 1 and next(iter(gids)) is not None
    assert all(c.annotations.get("core_type") == "iron" for c in inds)


def test_single_global_ocr_labeling_pass_on_1tile_and_legacy_env_deprecation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """1-tile runs `annotate_elements_with_ocr` ONCE (in s7_values, not s3_components), and legacy RETROSCHEM_TILED_OCR logs deprecation."""
    if not TILE_01.is_file():
        pytest.skip("tile_01_mic_preamp.png not present")

    with caplog.at_level(logging.WARNING, logger="backend.recognition.core.config"):
        cfg_legacy = PipelineConfig.from_options(env={"RETROSCHEM_TILED_OCR": "fill"})
    assert cfg_legacy.tiled_ocr_mode == "fill"
    assert any("RETROSCHEM_TILED_OCR" in r.message and "deprecated" in r.message for r in caplog.records)

    orig_assoc = ocr_associate_mod.annotate_elements_with_ocr
    orig_rec = s3_components.ocr_type_reconcile
    counts = {"assoc": 0, "reconcile": 0}

    def _spy_assoc(*a: Any, **kw: Any) -> Any:
        counts["assoc"] += 1
        return orig_assoc(*a, **kw)

    def _spy_rec(*a: Any, **kw: Any) -> Any:
        counts["reconcile"] += 1
        return orig_rec(*a, **kw)

    monkeypatch.setattr(ocr_associate_mod, "annotate_elements_with_ocr", _spy_assoc)
    monkeypatch.setattr(s3_components, "ocr_type_reconcile", _spy_rec)

    res = recognize(TILE_01.read_bytes(), filename=TILE_01.name, config=PipelineConfig(strict=True))
    assert counts["reconcile"] == 1
    assert counts["assoc"] == 1
    assert res.meta["degraded"] == []
    assert any(c.refdes for c in res.schematic.components)


def test_single_global_ocr_labeling_pass_on_multitile_sheet(monkeypatch: pytest.MonkeyPatch):
    """Multi-tile sheet runs `annotate_large_sheet_elements` ONCE globally and NEVER runs per-tile full OCR association."""
    H, W = 1024, 2560
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    cv2.rectangle(img, (286, 503), (354, 521), (0, 0, 0), 2)
    cv2.line(img, (220, 512), (286, 512), (0, 0, 0), 3)
    cv2.line(img, (354, 512), (2206, 512), (0, 0, 0), 3)
    cv2.rectangle(img, (2206, 503), (2274, 521), (0, 0, 0), 2)
    cv2.line(img, (2274, 512), (2340, 512), (0, 0, 0), 3)
    cv2.putText(img, "R101", (292, 488), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "10K", (292, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "R102", (2212, 488), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, "47K", (2212, 548), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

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

    class _ResDetector:
        is_available = True
        model_name = "mock_res_ocr"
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
            return VisionResult(detections=dets, image_width=cw, image_height=ch, model_name="mock_res_ocr")

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            return [self.detect(c) for c in crops]

    import backend.vision_model.detector as det_mod
    import backend.vision_model.tiler as tiler_mod

    orig_large = ocr_large_sheet_mod.annotate_large_sheet_elements
    orig_assoc = ocr_associate_mod.annotate_elements_with_ocr
    calls = {"large": 0, "per_tile_assoc": 0}

    def _spy_large(*a: Any, **kw: Any) -> Any:
        calls["large"] += 1
        return orig_large(*a, **kw)

    def _spy_assoc(*a: Any, **kw: Any) -> Any:
        if not kw.get("_is_large_sheet_cluster"):
            calls["per_tile_assoc"] += 1
        return orig_assoc(*a, **kw)

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: _ResDetector())
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(tiler_mod, "detect_non_circuit_blocks", lambda *a, **kw: [])
    monkeypatch.setattr(ocr_large_sheet_mod, "annotate_large_sheet_elements", _spy_large)
    monkeypatch.setattr(ocr_associate_mod, "annotate_elements_with_ocr", _spy_assoc)

    # Even with legacy tiled_ocr_mode="fill", unified single global pass runs ONCE (0 per-tile full OCR!)
    cfg = PipelineConfig(
        enable_ocr=True,
        use_vision_model=True,
        wire_field_mode="off",
        tiled_ocr_mode="fill",
        strict=True,
    )
    res = recognize(_encode_png(img), filename="ocr_multitile.png", config=cfg, max_workers=1)
    assert calls["large"] == 1
    assert calls["per_tile_assoc"] == 0
    assert res.meta["tiling_stats"]["sheet_ocr_mode"] == "unified"
    assert res.meta["degraded"] == []
    resistors = [c for c in res.schematic.components if c.type == "res"]
    assert len(resistors) == 2
    assert {c.refdes for c in resistors} == {"R101", "R102"}
