"""Focused unit tests for Wave 2 vision/tiler/IC-pin bug fixes and perf optimizations."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, List, Sequence

import cv2
import numpy as np
import pytest

import backend.recognition.ic.frame_snap as ic_frame_mod
import backend.recognition.ic.nn_pins as ic_pin_mod
import backend.vision_model.detector as detector_mod
import backend.vision_model.tiler as tiler_mod
from backend.recognition.core import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph
from backend.vision_model.detector import (
    VisionDetector,
    compute_crystal_cross_class_suppressed,
    suppress_crystal_cross_class_conflicts,
)
from backend.recognition.stages.fusion import (
    _filter_and_dedup_vision_detections,
    fuse_vision_and_vector_geometry,
)
from backend.vision_model.schema import (
    CLASS_TO_ID,
    VisionCapPlus,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from backend.vision_model.tiler import (
    LargeSheetTilePlan,
    TileWindow,
    detect_large_schematic_tiled,
)


def _make_det(ctype: str, bbox: tuple[int, int, int, int], conf: float) -> VisionDetection:
    x, y, bw, bh = bbox
    return VisionDetection(
        class_id=CLASS_TO_ID[ctype],
        comp_type=ctype,
        bbox=bbox,
        cx=x + 0.5 * bw,
        cy=y + 0.5 * bh,
        confidence=conf,
        rotation="R0" if bw >= bh else "R90",
    )


def _make_nn_ic_pin(px: float, py: float, ex: float, ey: float, conf: float = 0.92) -> VisionDetection:
    x0 = int(round(min(px, ex) - 8))
    y0 = int(round(min(py, ey) - 8))
    bw = max(16, int(round(abs(px - ex) + 16)))
    bh = max(16, int(round(abs(py - ey) + 16)))
    return VisionDetection(
        class_id=CLASS_TO_ID["ic_pin"],
        comp_type="ic_pin",
        bbox=(x0, y0, bw, bh),
        cx=float(px),
        cy=float(py),
        confidence=float(conf),
        keypoints=[
            VisionKeypoint(name="pin", x=float(px), y=float(py), conf=float(conf)),
            VisionKeypoint(name="exit", x=float(ex), y=float(ey), conf=float(conf)),
        ],
    )


def _two_tile_plan() -> LargeSheetTilePlan:
    w0 = TileWindow(
        tile_id="tile_r00_c00",
        row=0,
        col=0,
        x0=0,
        y0=0,
        x1=1000,
        y1=1000,
        core_x0=0,
        core_y0=0,
        core_x1=874,
        core_y1=1000,
        ink_density=0.10,
        edge_density=0.12,
        active=True,
    )
    w1 = TileWindow(
        tile_id="tile_r00_c01",
        row=0,
        col=1,
        x0=720,
        y0=0,
        x1=1720,
        y1=1000,
        core_x0=846,
        core_y0=0,
        core_x1=1720,
        core_y1=1000,
        ink_density=0.10,
        edge_density=0.12,
        active=True,
    )
    return LargeSheetTilePlan(
        img_width=1720,
        img_height=1000,
        estimated_symbol_px=55.0,
        tile_size=1000,
        overlap=0.28,
        rows=1,
        cols=2,
        windows=[w0, w1],
        active_count=2,
        skipped_count=0,
    )


# ---------------------------------------------------------------------------
# Task 1: cap_plus_marks survive tiled stitching & deduplicate across overlap
# ---------------------------------------------------------------------------


def test_tiled_stitching_preserves_translates_and_deduplicates_cap_plus_marks():
    """cap_plus_marks must survive Keep-Core tiled stitching, translate to global coords,
    deduplicate across overlapping tiles, and stay independent of junctions/crossings."""
    img = np.full((1000, 1720, 3), 255, dtype=np.uint8)
    plan = _two_tile_plan()

    class _CapPlusMockDetector:
        weights_path = Path("mock_yolo.onnx")
        cross_class_iou_threshold = 0.72

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            # Tile 0 (offset x=0, y=0; core x in [0..874]):
            # 1. Seam '+' mark at global (860, 400) inside BOTH cores -> merges with Tile 1
            # 2. Clipped margin '+' mark at global (950, 500) outside w0 core -> dropped by w0
            # 3. Interior '+' mark at (300, 300) overlapping a higher-conf false junction -> MUST survive!
            res0 = VisionResult(
                detections=[],
                junctions=[VisionJunction(x=300.0, y=300.0, confidence=0.95, bbox=(294, 294, 12, 12))],
                crossings=[],
                cap_plus_marks=[
                    VisionCapPlus(x=860.0, y=400.0, confidence=0.82, bbox=(853, 393, 14, 14)),
                    VisionCapPlus(x=950.0, y=500.0, confidence=0.55, bbox=(943, 493, 14, 14)),
                    VisionCapPlus(x=300.0, y=300.0, confidence=0.78, bbox=(293, 293, 14, 14)),
                ],
                model_name="mock_yolo.onnx",
            )
            # Tile 1 (offset x=720, y=0; core x in [846..1720]):
            # 1. Duplicate seam '+' mark at local (144, 403) -> global (864, 403), dist=5px <= 14px -> dedup!
            # 2. Clean interior '+' mark at local (230, 500) -> global (950, 500) -> translated!
            # 3. Distinct far '+' mark at local (500, 620) -> global (1220, 620) -> survives!
            res1 = VisionResult(
                detections=[],
                junctions=[],
                crossings=[],
                cap_plus_marks=[
                    VisionCapPlus(x=144.0, y=403.0, confidence=0.91, bbox=(137, 396, 14, 14)),
                    VisionCapPlus(x=230.0, y=500.0, confidence=0.88, bbox=(222, 492, 16, 16)),
                    VisionCapPlus(x=500.0, y=620.0, confidence=0.84, bbox=(492, 612, 16, 16)),
                ],
                model_name="mock_yolo.onnx",
            )
            return [res0, res1]

    vres, _ = detect_large_schematic_tiled(img, _CapPlusMockDetector(), plan=plan, batch_size=4)
    assert len(vres.cap_plus_marks) == 4, f"Expected 4 deduplicated cap_plus_marks, got {vres.cap_plus_marks}"

    marks_sorted = sorted(vres.cap_plus_marks, key=lambda m: m.x)
    # 1. Mark overlapping higher-conf junction at (300, 300) survived independently
    assert marks_sorted[0].x == pytest.approx(300.0, abs=0.5)
    assert marks_sorted[0].y == pytest.approx(300.0, abs=0.5)
    assert marks_sorted[0].bbox == (293, 293, 14, 14)

    # 2. Overlapping seam '+' marks at (860, 400) and (864, 403) fused to ONE refined mark
    assert 860.0 <= marks_sorted[1].x <= 864.0
    assert 400.0 <= marks_sorted[1].y <= 403.0
    assert marks_sorted[1].confidence == pytest.approx(0.91, abs=1e-4)

    # 3. Interior Tile 1 mark translated by +720 (and clipped Tile 0 copy dropped)
    assert marks_sorted[2].x == pytest.approx(950.0, abs=0.5)
    assert marks_sorted[2].y == pytest.approx(500.0, abs=0.5)
    assert marks_sorted[2].bbox == (942, 492, 16, 16)
    assert marks_sorted[2].confidence == pytest.approx(0.88, abs=1e-4)

    # 4. Far Tile 1 mark translated cleanly
    assert marks_sorted[3].x == pytest.approx(1220.0, abs=0.5)
    assert marks_sorted[3].y == pytest.approx(620.0, abs=0.5)
    assert marks_sorted[3].bbox == (1212, 612, 16, 16)


# ---------------------------------------------------------------------------
# Task 2: _associate_vision_ic_pins runs at most once per IC in enrich_ic_elements_with_pins
# ---------------------------------------------------------------------------


def test_enrich_ic_elements_caches_associate_vision_ic_pins_and_frame_snap(monkeypatch: pytest.MonkeyPatch):
    """Spy on _associate_vision_ic_pins & snap_ic_bbox_to_frame: at most 1 call per IC."""
    h, w = 520, 960
    clean_bin = np.zeros((h, w), dtype=np.uint8)

    # IC 1: Crisp drawn 8-pin DIP rectangle (valid rect frame)
    x0, y0, bw, bh = 80, 140, 260, 100
    cv2.rectangle(clean_bin, (x0, y0), (x0 + bw, y0 + bh), 255, 3)
    dip_xs = [120, 180, 240, 300]
    for lx in dip_xs:
        cv2.line(clean_bin, (lx, y0), (lx, y0 - 50), 255, 3)
        cv2.line(clean_bin, (lx, y0 + bh), (lx, y0 + bh + 50), 255, 3)

    # IC 2: Un-snapped circled-badge IC (no solid 4-wall rect frame -> exercises _screen_ic_element NN check!)
    badge_pts = [(540, 150, 540, 110), (620, 150, 620, 110), (540, 250, 540, 290), (620, 250, 620, 290)]
    for bx_p, by_p, ex_p, ey_p in badge_pts:
        cv2.circle(clean_bin, (bx_p, by_p), 14, 255, 2)
        cv2.line(clean_bin, (bx_p, by_p + (14 if ey_p > by_p else -14)), (ex_p, ey_p), 255, 2)

    # Op-amp 3: Right-pointing triangle
    tri = np.array([[760, 140], [760, 280], [900, 210]], dtype=np.int32)
    cv2.polylines(clean_bin, [tri], isClosed=True, color=255, thickness=3)
    cv2.line(clean_bin, (760, 175), (720, 175), 255, 3)
    cv2.line(clean_bin, (760, 245), (720, 245), 255, 3)
    cv2.line(clean_bin, (900, 210), (940, 210), 255, 3)

    gray = 255 - clean_bin

    nn_pins = (
        [_make_nn_ic_pin(lx, y0, lx, y0 - 24) for lx in dip_xs]
        + [_make_nn_ic_pin(lx, y0 + bh, lx, y0 + bh + 24) for lx in dip_xs]
        + [_make_nn_ic_pin(bx_p, by_p, ex_p, ey_p) for bx_p, by_p, ex_p, ey_p in badge_pts]
        + [
            _make_nn_ic_pin(760, 175, 735, 175),
            _make_nn_ic_pin(760, 245, 735, 245),
            _make_nn_ic_pin(900, 210, 925, 210),
        ]
    )

    ic_rect = Element(
        id="ic_rect", comp_type="ic", bbox=(x0 - 4, y0 - 3, bw + 8, bh + 6), cx=x0 + bw / 2.0, cy=y0 + bh / 2.0, rotation="R0"
    )
    ic_badge = Element(
        id="ic_badge", comp_type="ic", bbox=(520, 140, 120, 120), cx=580.0, cy=200.0, rotation="R0"
    )
    op_tri = Element(
        id="op_tri", comp_type="opamp", bbox=(756, 138, 148, 144), cx=830.0, cy=210.0, rotation="R0"
    )
    ocr_tokens = [
        AnnotatedTextToken(
            text=str(i + 1), raw_text=str(i + 1), role="other", comp_hint=None,
            bbox=(lx - 6, y0 + 8, 12, 16), cx=float(lx), cy=float(y0 + 16), score=0.95,
        )
        for i, lx in enumerate(dip_xs)
    ]

    assoc_calls: Counter[str] = Counter()
    orig_assoc = ic_pin_mod._associate_vision_ic_pins

    def _spy_assoc(element: Element, *args: Any, **kwargs: Any) -> List[Any]:
        assoc_calls[element.id] += 1
        return orig_assoc(element, *args, **kwargs)

    snap_calls = 0
    orig_snap = ic_frame_mod.snap_ic_bbox_to_frame

    def _spy_snap(*args: Any, **kwargs: Any) -> tuple[int, int, int, int]:
        nonlocal snap_calls
        snap_calls += 1
        return orig_snap(*args, **kwargs)

    monkeypatch.setattr(ic_pin_mod, "_associate_vision_ic_pins", _spy_assoc)
    monkeypatch.setattr(ic_frame_mod, "snap_ic_bbox_to_frame", _spy_snap)

    elements = [ic_rect, ic_badge, op_tri]
    enriched = ic_pin_mod.enrich_ic_elements_with_pins(
        gray, clean_bin, elements, ocr_tokens=ocr_tokens, vision_ic_pins=nn_pins
    )

    assert enriched == 3
    for el_id in ("ic_rect", "ic_badge", "op_tri"):
        assert assoc_calls[el_id] == 1, f"Expected _associate_vision_ic_pins once for {el_id}, got {assoc_calls}"
    # Each unique bbox snapped at most once (ic_rect pre- & post-snap, ic_badge, and op_tri)
    assert snap_calls <= 4, f"Expected <= 4 snap_ic_bbox_to_frame calls (1 per unique bbox), got {snap_calls}"
    assert ic_rect.ic is not None and ic_rect.ic.ic_pin_source == "nn"
    assert len(ic_rect.ic.ic_pins or []) == 8
    assert ic_badge.ic is not None and ic_badge.ic.ic_pin_source == "nn"
    assert len(ic_badge.ic.ic_pins or []) == 4
    assert op_tri.ic is not None and op_tri.ic.ic_pin_source == "nn"


# ---------------------------------------------------------------------------
# Task 3A: Shared crystal cross-class conflict helper parity (detector + fusion)
# ---------------------------------------------------------------------------


def test_shared_crystal_cross_class_conflicts_detector_and_fusion_parity():
    """Shared crystal cross-class NMS helper matches across detector._postprocess_raw and fusion."""
    vg = VectorGraph(width=1200, height=1200)

    # 1. Enclosing crystal evicts smaller contained plate-cap sub-box
    z101 = _make_det("crystal", (244, 834, 152, 169), 0.45)
    plate_cap = _make_det("cap", (331, 858, 62, 40), 0.70)
    assert [d.comp_type for d in suppress_crystal_cross_class_conflicts([plate_cap, z101])] == ["crystal"]
    assert [d.comp_type for d, _ in _filter_and_dedup_vision_detections([plate_cap, z101], vg, 0.25)] == ["crystal"]

    # 2. Same-size higher-conf polcap suppresses lower-conf false crystal
    real_polcap = _make_det("polcap", (950, 1063, 67, 64), 0.72)
    fake_xtal = _make_det("crystal", (949, 1061, 65, 72), 0.48)
    assert [d.comp_type for d in suppress_crystal_cross_class_conflicts([fake_xtal, real_polcap])] == ["polcap"]
    assert [d.comp_type for d, _ in _filter_and_dedup_vision_detections([fake_xtal, real_polcap], vg, 0.25)] == ["polcap"]

    # 3. 3-way conflict: confident IC kills overlapping false crystal BEFORE crystal can evict nearby cap
    ic_det = _make_det("ic", (50, 395, 304, 62), 0.76)
    ic_xtal = _make_det("crystal", (225, 374, 129, 98), 0.41)
    side_cap = _make_det("cap", (295, 420, 44, 34), 0.50)
    kept_3 = suppress_crystal_cross_class_conflicts([ic_xtal, side_cap, ic_det])
    assert sorted(d.comp_type for d in kept_3) == ["cap", "ic"]

    # 4. Detector._postprocess_raw delegates to the exact same conflict rules
    det = VisionDetector()
    boxes = np.array(
        [
            [244, 834, 396, 1003],  # z101 crystal
            [331, 858, 393, 898],   # plate_cap inside z101
            [950, 1063, 1017, 1127],  # real_polcap
            [949, 1061, 1014, 1133],  # fake_xtal
            [50, 395, 354, 457],    # ic
            [225, 374, 354, 472],   # false crystal on ic
        ],
        dtype=np.float32,
    )
    scores = np.array([0.45, 0.70, 0.72, 0.48, 0.76, 0.41], dtype=np.float32)
    cids = np.array(
        [
            CLASS_TO_ID["crystal"],
            CLASS_TO_ID["cap"],
            CLASS_TO_ID["polcap"],
            CLASS_TO_ID["crystal"],
            CLASS_TO_ID["ic"],
            CLASS_TO_ID["crystal"],
        ],
        dtype=np.int32,
    )
    kpts = np.zeros((6, 4, 3), dtype=np.float32)
    res = det._postprocess_raw(
        boxes, scores, cids, kpts,
        img_w=1200, img_h=1200,
        comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.45,
        model_name="unit_test", elapsed_ms=1.0, tiled=False,
    )
    assert sorted(d.comp_type for d in res.detections) == ["crystal", "ic", "polcap"]

    # Verify compute_crystal_cross_class_suppressed directly matches
    mask = compute_crystal_cross_class_suppressed(
        ["crystal", "cap", "polcap", "crystal", "ic", "crystal"], scores.tolist(), boxes
    )
    assert mask == [False, True, False, True, False, True]


# ---------------------------------------------------------------------------
# Task 3B: merge_collinear_ic_detections runs ONCE (no tiler + fusion double run)
# ---------------------------------------------------------------------------


def test_collinear_ic_merge_runs_once_for_tiled_and_single_tile_paths(monkeypatch: pytest.MonkeyPatch):
    """Tiled results merge collinear ICs once in tiler and single-tile results merge once in
    detector._postprocess_raw; fusion never redundantly re-runs merge_collinear_ic_detections."""
    img = np.full((1000, 1720, 3), 255, dtype=np.uint8)
    plan = _two_tile_plan()
    vg = VectorGraph(width=1720, height=1000)

    calls = 0
    orig_merge = tiler_mod.merge_collinear_ic_detections

    def _spy_merge(*args: Any, **kwargs: Any) -> List[VisionDetection]:
        nonlocal calls
        calls += 1
        return orig_merge(*args, **kwargs)

    monkeypatch.setattr(tiler_mod, "merge_collinear_ic_detections", _spy_merge)
    monkeypatch.setattr(detector_mod, "merge_collinear_ic_detections", _spy_merge)

    # --- Path 1: Tiled -> Fusion ---
    class _SplitICMockDetector:
        weights_path = Path("mock_yolo.onnx")
        cross_class_iou_threshold = 0.72

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            # Left half of a wide DIP-16 IC in Tile 0, right half in Tile 1 (straddling seam x=860)
            res0 = VisionResult(
                detections=[_make_det("ic", (460, 360, 405, 140), 0.84)],
                model_name="mock_yolo.onnx",
            )
            res1 = VisionResult(
                detections=[_make_det("ic", (140, 362, 400, 138), 0.88)],
                model_name="mock_yolo.onnx",
            )
            return [res0, res1]

    tiled_res, _ = detect_large_schematic_tiled(img, _SplitICMockDetector(), plan=plan, batch_size=4)
    assert tiled_res.postprocessed is True
    assert not hasattr(tiled_res, "_collinear_ics_merged")
    assert calls == 1, f"Expected 1 collinear IC merge in tiler, got {calls}"
    assert len([d for d in tiled_res.detections if d.comp_type == "ic"]) == 1

    fused_tiled = fuse_vision_and_vector_geometry(tiled_res, vg)
    assert calls == 1, f"Fusion redundantly re-ran merge_collinear_ic_detections on tiled VisionResult (calls={calls})"
    assert len([e for e in fused_tiled.elements if e.comp_type == "ic"]) == 1

    # --- Path 2: Single-tile Detector._postprocess_raw -> Fusion ---
    calls = 0
    det = VisionDetector()
    boxes = np.array(
        [
            [160.0, 360.0, 570.0, 505.0],
            [520.0, 362.0, 925.0, 504.0],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.82, 0.88], dtype=np.float32)
    cids = np.array([CLASS_TO_ID["ic"], CLASS_TO_ID["ic"]], dtype=np.int32)
    kpts = np.zeros((2, 4, 3), dtype=np.float32)
    single_res = det._postprocess_raw(
        boxes, scores, cids, kpts,
        img_w=1200, img_h=850,
        comp_thr=0.25, junc_thr=0.25, cross_thr=0.25,
        comp_iou=0.45, jc_iou=0.45,
        model_name="mock_yolo.onnx", elapsed_ms=1.0, tiled=False,
    )
    assert single_res.postprocessed is True
    assert calls == 1, f"Expected 1 collinear IC merge in detector._postprocess_raw, got {calls}"
    fused_single = fuse_vision_and_vector_geometry(single_res, vg)
    assert calls == 1, f"Fusion redundantly re-ran merge_collinear_ic_detections on single-tile result (calls={calls})"
    ics_single = [e for e in fused_single.elements if e.comp_type == "ic"]
    assert len(ics_single) == 1
    assert ics_single[0].bbox == (160, 360, 765, 145)
