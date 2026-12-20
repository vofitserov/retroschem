"""
Comprehensive unit & end-to-end verification tests for the Large-Schematic Strategy:
1. Auto-Scale Calibration + Ink-Gated Tiling + Keep-Core Stitching + Non-Circuit Block Detection (@tile-scale)
2. Detect-First Component-Guided Local OCR + Local Spatial Partitioning (@local-ocr)
3. Tile-Local Wire Tracing + Boundary-Portal Global Net Stitching (@portal-wire)
4. Full-Sheet 9527x6806 Pioneer SX-550 End-to-End Integration + 12-Tile Gemini Ground-Truth Projection Accuracy
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from backend.cv_pipeline import extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc
from backend.models import CVOptions
from backend.netlist import extract_topology, generate_spice_netlist
from backend.vector_decomp.large_sheet_pipeline import (
    stitch_tile_traces,
    trace_tile_local,
)
from backend.vector_decomp.ocr_annotator import (
    annotate_large_sheet_elements,
    extract_local_ocr_for_elements,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vision_model import (
    CLASS_TO_ID,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
    get_detector,
)
from backend.vision_model.tiler import (
    LargeSheetTilePlan,
    TileWindow,
    detect_large_schematic_tiled,
    detect_non_circuit_blocks,
    estimate_symbol_scale_and_plan_tiles,
)
from tests.tile_benchmark.gemini_oracle import extract_ground_truth_with_gemini
from tests.tile_benchmark.validator import IGNORED_ORACLE_TYPES, TYPE_FAMILY

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent / "tile_benchmark"
TILE01_PATH = BENCH_DIR / "tiles_sx550_hires" / "tile_01_mic_preamp.png"
FULL_SX550_PATH = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"
HIRES_MANIFEST = BENCH_DIR / "tiles_sx550_hires" / "manifest.json"
HIRES_CACHE = BENCH_DIR / "oracle_cache_hires"


# ===========================================================================
# 1. Unit Tests for @tile-scale (Auto-Scale, Ink-Gating, Keep-Core, Legends)
# ===========================================================================


def test_tiler_auto_scale_estimation_and_ink_gated_tile_skipping():
    """Verify auto-scale estimation (both detector and fallback) and blank-margin tile skipping."""
    assert TILE01_PATH.is_file(), f"Missing fixture: {TILE01_PATH}"
    tile01 = cv2.imread(str(TILE01_PATH), cv2.IMREAD_COLOR)
    assert tile01 is not None
    th, tw = tile01.shape[:2]

    # Embed a real hi-res Pioneer circuit block inside a large 3600x2600 white sheet with wide blank margins
    sheet = np.full((2600, 3600, 3), 255, dtype=np.uint8)
    px0, py0 = 1200, 850
    sheet[py0 : py0 + th, px0 : px0 + tw] = tile01
    # Also draw an outer page-border frame to verify border suppression ignores empty frame strips
    cv2.rectangle(sheet, (40, 40), (3560, 2560), (20, 20, 20), 4)

    # 1. Deterministic fallback (detector=None)
    plan_fb = estimate_symbol_scale_and_plan_tiles(sheet, detector=None, overlap=0.28)
    assert plan_fb.img_width == 3600 and plan_fb.img_height == 2600
    assert 24.0 <= plan_fb.estimated_symbol_px <= 120.0
    assert 640 <= plan_fb.tile_size <= 1280
    assert plan_fb.active_count >= 1
    assert plan_fb.skipped_count >= 1
    assert plan_fb.skip_ratio >= 0.45, f"Expected blank margins skipped (>=45%), got {plan_fb.skip_ratio:.2%}"

    # 2. Real ONNX detector scale probing
    detector = get_detector()
    plan_det = estimate_symbol_scale_and_plan_tiles(sheet, detector=detector, overlap=0.28)
    assert 25.0 <= plan_det.estimated_symbol_px <= 110.0
    expected_ts = int(min(1280, max(640, round(18.0 * plan_det.estimated_symbol_px))))
    assert abs(plan_det.tile_size - expected_ts) <= 18
    assert plan_det.active_count >= 1
    assert plan_det.skipped_count > plan_det.active_count
    assert plan_det.skip_ratio >= 0.50, f"Expected >=50% blank tiles skipped, got {plan_det.skip_ratio:.2%}"

    # Verify Keep-Core geometry invariants: outer edges flush, interior edges inset
    for win in plan_det.windows:
        if win.col == 0:
            assert win.core_x0 == 0
        else:
            assert win.core_x0 > win.x0
        if win.col == plan_det.cols - 1:
            assert win.core_x1 == plan_det.img_width
        else:
            assert win.core_x1 < win.x1
        if win.row == 0:
            assert win.core_y0 == 0
        else:
            assert win.core_y0 > win.y0
        if win.row == plan_det.rows - 1:
            assert win.core_y1 == plan_det.img_height
        else:
            assert win.core_y1 < win.y1

    # Circuit center must be covered by at least one ACTIVE tile's Keep-Core
    circuit_cx = px0 + tw / 2.0
    circuit_cy = py0 + th / 2.0
    assert any(w.active and w.contains_core(circuit_cx, circuit_cy) for w in plan_det.windows)
    # Far blank corner (200, 200) must be skipped (inactive)
    corner_wins = [w for w in plan_det.windows if w.x0 <= 200 <= w.x1 and w.y0 <= 200 <= w.y1]
    assert corner_wins and all(not w.active for w in corner_wins)


def test_tiler_keep_core_stitching_border_dedup_and_inactive_skipping():
    """Verify Keep-Core drops clipped border detections, fuses seam duplicates with aligned keypoints, and skips inactive tiles."""
    # Construct a controlled 1720x2000 image with 2 active overlapping top tiles + 1 inactive bottom blank tile
    img = np.full((2000, 1720, 3), 255, dtype=np.uint8)
    w0 = TileWindow(
        tile_id="tile_r00_c00", row=0, col=0,
        x0=0, y0=0, x1=1000, y1=1000,
        core_x0=0, core_y0=0, core_x1=874, core_y1=874,
        ink_density=0.10, edge_density=0.12, active=True,
    )
    w1 = TileWindow(
        tile_id="tile_r00_c01", row=0, col=1,
        x0=720, y0=0, x1=1720, y1=1000,
        core_x0=846, core_y0=0, core_x1=1720, core_y1=874,
        ink_density=0.10, edge_density=0.12, active=True,
    )
    w_blank = TileWindow(
        tile_id="tile_r01_c00", row=1, col=0,
        x0=0, y0=1000, x1=1000, y1=2000,
        core_x0=0, core_y0=1126, core_x1=874, core_y1=2000,
        ink_density=0.0, edge_density=0.0, active=False,
    )
    plan = LargeSheetTilePlan(
        img_width=1720, img_height=2000,
        estimated_symbol_px=55.0, tile_size=1000, overlap=0.28,
        rows=2, cols=2, windows=[w0, w1, w_blank],
        active_count=2, skipped_count=1,
    )

    class _MockDetector:
        weights_path = Path("mock_yolo.onnx")
        cross_class_iou_threshold = 0.72
        called_batch_len = 0

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            self.called_batch_len = len(crops)
            assert len(crops) == 2, "Inactive tile MUST NOT be passed to ONNX detect_batch"

            # Tile 0 (offset x=0, y=0):
            # - Clipped edge cap at x=950 (outside core_x1=874) -> MUST be discarded!
            # - Seam-overlap resistor at global x=860 (inside BOTH cores) with pins (830,200)-(890,200)
            # - Seam junction at (860, 400) & crossing at (860, 600)
            res0 = VisionResult(
                detections=[
                    VisionDetection(
                        class_id=CLASS_TO_ID["cap"], comp_type="cap",
                        bbox=(935, 180, 30, 40), cx=950.0, cy=200.0, confidence=0.62, rotation="R0",
                        keypoints=[VisionKeypoint("p0", 950.0, 180.0, 0.9), VisionKeypoint("p1", 950.0, 220.0, 0.9)],
                    ),
                    VisionDetection(
                        class_id=CLASS_TO_ID["res"], comp_type="res",
                        bbox=(830, 188, 60, 24), cx=860.0, cy=200.0, confidence=0.82, rotation="R90",
                        keypoints=[VisionKeypoint("p0", 830.0, 200.0, 0.95), VisionKeypoint("p1", 890.0, 200.0, 0.95)],
                    ),
                ],
                junctions=[VisionJunction(x=860.0, y=400.0, confidence=0.88, bbox=(854, 394, 12, 12))],
                crossings=[VisionCrossing(x=860.0, y=600.0, confidence=0.94, bbox=(854, 594, 12, 12))],
                model_name="mock_yolo.onnx",
            )

            # Tile 1 (offset x=720, y=0 -> local x = global x - 720):
            # - Full interior cap at global x=950 (local x=230, inside core) -> MUST survive cleanly!
            # - Same seam-overlap resistor at global x=862 (local x=142) with SWAPPED p0/p1 order!
            # - Same junction at global (864, 403) -> MUST merge into 1 junction!
            # - Lower-confidence conflicting junction right on top of crossing (862, 601) -> suppressed!
            res1 = VisionResult(
                detections=[
                    VisionDetection(
                        class_id=CLASS_TO_ID["cap"], comp_type="cap",
                        bbox=(210, 175, 40, 50), cx=230.0, cy=200.0, confidence=0.95, rotation="R0",
                        keypoints=[VisionKeypoint("p0", 230.0, 175.0, 0.98), VisionKeypoint("p1", 230.0, 225.0, 0.98)],
                    ),
                    VisionDetection(
                        class_id=CLASS_TO_ID["res"], comp_type="res",
                        bbox=(112, 188, 60, 24), cx=142.0, cy=200.0, confidence=0.91, rotation="R90",
                        keypoints=[VisionKeypoint("p0", 172.0, 200.0, 0.99), VisionKeypoint("p1", 112.0, 200.0, 0.99)],
                    ),
                ],
                junctions=[
                    VisionJunction(x=144.0, y=403.0, confidence=0.93, bbox=(138, 397, 12, 12)),
                    VisionJunction(x=142.0, y=601.0, confidence=0.70, bbox=(136, 595, 12, 12)),
                ],
                crossings=[],
                model_name="mock_yolo.onnx",
            )
            return [res0, res1]

    mock_det = _MockDetector()
    vres, used_plan = detect_large_schematic_tiled(img, mock_det, plan=plan, batch_size=4)
    assert mock_det.called_batch_len == 2
    assert vres.tiled is True
    assert used_plan is plan

    # Exactly 2 deduplicated components: 1 fused seam resistor + 1 interior cap (clipped edge cap discarded!)
    assert len(vres.detections) == 2
    by_type = {d.comp_type: d for d in vres.detections}
    assert set(by_type.keys()) == {"res", "cap"}

    # Interior cap came strictly from tile 1 (high confidence 0.95, full 40x50 bbox)
    cap = by_type["cap"]
    assert cap.confidence == pytest.approx(0.95, abs=1e-3)
    assert cap.bbox == (930, 175, 40, 50)

    # Seam resistor fused properly with aligned symmetric keypoints (NOT collapsed to center!)
    res = by_type["res"]
    assert 859.0 <= res.cx <= 863.0
    kp_xs = sorted(kp.x for kp in res.keypoints)
    assert kp_xs[1] - kp_xs[0] >= 55.0, f"Swapped symmetric keypoints collapsed during fusion: {res.keypoints}"

    # Junction deduplicated to 1; conflicting lower-conf junction at crossing suppressed!
    assert len(vres.junctions) == 1
    assert 860.0 <= vres.junctions[0].x <= 865.0
    assert len(vres.crossings) == 1
    assert abs(vres.crossings[0].x - 860.0) <= 3.0


def test_tiler_non_circuit_legend_block_detection():
    """Verify high-ink 0-component tiles (title/switch/notes tables) are flagged, merged, and safety-trimmed."""
    # Row 0: Tile (0,0) has circuit components; Tiles (0,1) & (0,2) are a wide switch legend table (0 components)
    w_circuit = TileWindow(
        tile_id="tile_r00_c00", row=0, col=0,
        x0=0, y0=0, x1=1000, y1=1000,
        core_x0=0, core_y0=0, core_x1=874, core_y1=1000,
        ink_density=0.12, edge_density=0.14, active=True,
    )
    w_legend_l = TileWindow(
        tile_id="tile_r00_c01", row=0, col=1,
        x0=720, y0=0, x1=1720, y1=1000,
        core_x0=846, core_y0=0, core_x1=1594, core_y1=1000,
        ink_density=0.18, edge_density=0.20, active=True,
    )
    w_legend_r = TileWindow(
        tile_id="tile_r00_c02", row=0, col=2,
        x0=1440, y0=0, x1=2440, y1=1000,
        core_x0=1566, core_y0=0, core_x1=2440, core_y1=1000,
        ink_density=0.16, edge_density=0.19, active=True,
    )
    plan = LargeSheetTilePlan(
        img_width=2440, img_height=1000,
        estimated_symbol_px=50.0, tile_size=1000, overlap=0.28,
        rows=1, cols=3, windows=[w_circuit, w_legend_l, w_legend_r],
        active_count=3, skipped_count=0,
    )
    # Place 1 component inside w_circuit near its right edge (x=780..835) so safety trim protects its nearby label
    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=CLASS_TO_ID["res"], comp_type="res",
                bbox=(780, 450, 55, 24), cx=807.5, cy=462.0, confidence=0.92,
            )
        ],
        image_width=2440,
        image_height=1000,
        tiled=True,
    )

    blocks = detect_non_circuit_blocks(plan, vres)
    # The two adjacent legend tiles must merge into 1 non-circuit block covering x ~ [860..2440]
    assert len(blocks) == 1, f"Expected 1 merged non-circuit legend block, got {blocks}"
    bx0, by0, bx1, by1 = blocks[0]
    # Must NOT cover the circuit component at x=807.5 and must leave safety padding (> 835 + 24 = 859)
    assert bx0 >= 859, f"Expected safety trim away from component right edge 835, got bx0={bx0}"
    assert bx1 == 2440 and by0 == 0 and by1 == 1000


def test_merge_adjacent_rects_does_not_bridge_trimmed_disjoint_tiles():
    """A right-side trimmed tile (y1 smaller by <=4px) must never merge across a gap with x0=0."""
    from backend.vision_model.tiler import _merge_adjacent_rects

    # Reproduces the exact Yamaha row-7 geometry: far-left block (0..794), middle block (4039..4718),
    # and two adjacent right-hand blocks where the rightmost block is trimmed by 4px on y1.
    raw = [
        (0, 4693, 794, 5372),
        (4039, 4693, 4718, 5372),
        (9271, 4693, 9950, 5372),
        (9925, 4693, 10604, 5368),
    ]
    merged = _merge_adjacent_rects(raw, gap_px=32)
    assert merged == [
        (0, 4693, 794, 5372),
        (4039, 4693, 4718, 5372),
        (9271, 4693, 10604, 5372),
    ], f"Disjoint row blocks must not bridge across circuit tiles, got {merged}"

    # Symmetric vertical case: bottom block trimmed by 4px on x1 must not bridge with y0=0.
    raw_v = [
        (1000, 0, 1700, 700),
        (1000, 3000, 1700, 3700),
        (1000, 3680, 1696, 4400),
    ]
    merged_v = _merge_adjacent_rects(raw_v, gap_px=32)
    assert merged_v == [
        (1000, 0, 1700, 700),
        (1000, 3000, 1700, 4400),
    ], f"Disjoint column blocks must not bridge across circuit tiles, got {merged_v}"


# ===========================================================================
# 2. Unit Tests for @local-ocr (Detect-First Local OCR & Spatial Partitioning)
# ===========================================================================


def _draw_rotated_text(
    canvas: np.ndarray,
    text: str,
    center_x: int,
    center_y: int,
    font_scale: float = 0.85,
    thickness: int = 2,
) -> None:
    """Render 90-degree CCW vertical text (reading bottom-to-top) onto a grayscale canvas."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 8
    patch = np.full((th + baseline + 2 * pad, tw + 2 * pad), 255, dtype=np.uint8)
    cv2.putText(patch, text, (pad, th + pad), font, font_scale, 0, thickness, cv2.LINE_AA)
    rot = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    rh, rw = rot.shape[:2]
    x0 = max(0, center_x - rw // 2)
    y0 = max(0, center_y - rh // 2)
    x1 = min(canvas.shape[1], x0 + rw)
    y1 = min(canvas.shape[0], y0 + rh)
    roi = canvas[y0:y1, x0:x1]
    sub = rot[: y1 - y0, : x1 - x0]
    canvas[y0:y1, x0:x1] = np.minimum(roi, sub)


def test_local_ocr_skips_excluded_blocks_and_reads_horizontal_and_vertical_labels():
    """Verify detect-first local OCR skips exclude_rects and reads both horizontal & vertical labels."""
    gray = np.full((900, 1300), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Circuit element 1: horizontal resistor at (160, 220, 76, 26) with horizontal labels above & below
    cv2.rectangle(gray, (160, 220), (236, 246), 0, 2)
    cv2.putText(gray, "R12", (170, 206), font, 0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "4.7K", (166, 282), font, 0.85, 0, 2, cv2.LINE_AA)

    # Circuit element 2: vertical resistor at (410, 200, 26, 76) with 90-deg CCW vertical labels beside it
    cv2.rectangle(gray, (410, 200), (436, 276), 0, 2)
    _draw_rotated_text(gray, "R15", center_x=378, center_y=238, font_scale=0.85, thickness=2)
    _draw_rotated_text(gray, "22K", center_x=472, center_y=238, font_scale=0.85, thickness=2)

    # Circuit element 3: NPN transistor at (240, 500, 66, 66) with horizontal JIS part number beside it
    cv2.circle(gray, (273, 533), 30, 0, 2)
    cv2.putText(gray, "Q13", (315, 522), font, 0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "2SC1312", (315, 558), font, 0.85, 0, 2, cv2.LINE_AA)

    # Non-circuit excluded legend block on the right (x=760..1240, y=100..800) filled with tempting labels
    exclude_rects = [(760, 100, 1240, 800)]
    cv2.rectangle(gray, (780, 120), (1220, 780), 0, 2)
    cv2.putText(gray, "SWITCH TABLE", (820, 200), font, 0.95, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "R99  999K", (820, 290), font, 0.95, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "Q99  2N2222", (820, 380), font, 0.95, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "C88  100/50", (820, 470), font, 0.95, 0, 2, cv2.LINE_AA)

    elements = [
        DetectedElement(id="el_r12", comp_type="res", bbox=(160, 220, 76, 26), cx=198.0, cy=233.0, confidence=0.92),
        DetectedElement(id="el_r15", comp_type="res", bbox=(410, 200, 26, 76), cx=423.0, cy=238.0, confidence=0.92),
        DetectedElement(id="el_q13", comp_type="npn", bbox=(240, 500, 66, 66), cx=273.0, cy=533.0, confidence=0.94),
    ]

    tokens = extract_local_ocr_for_elements(
        gray,
        None,
        elements,
        exclude_rects=exclude_rects,
        target_tile_px=960,
        max_workers=2,
    )
    assert len(tokens) >= 4, f"Expected >=4 local OCR tokens, got {tokens}"

    # 1. ZERO tokens inside excluded non-circuit block
    ex0, ey0, ex1, ey1 = exclude_rects[0]
    leaked = [t for t in tokens if ex0 <= t.cx <= ex1 and ey0 <= t.cy <= ey1]
    assert not leaked, f"Tokens leaked from excluded legend block: {leaked}"
    texts_upper = {t.text.upper() for t in tokens}
    for forbidden in ("R99", "999K", "2N2222", "Q99", "C88"):
        assert forbidden not in texts_upper, f"Excluded legend token '{forbidden}' should never be read!"

    # 2. Horizontal labels extracted cleanly
    assert "R12" in texts_upper, f"Missing horizontal RefDes R12 in {texts_upper}"
    assert "4.7K" in texts_upper, f"Missing horizontal value 4.7K in {texts_upper}"
    assert "2SC1312" in texts_upper, f"Missing horizontal part number 2SC1312 in {texts_upper}"

    # 3. Vertical labels extracted cleanly via selective 90° CW pass
    assert ("R15" in texts_upper) or ("22K" in texts_upper), (
        f"Expected vertical label R15 or 22K to be read around el_r15, got {texts_upper}"
    )

    # 4. End-to-end local annotation attaches horizontal & vertical labels accurately
    annotated_els, _, _ = annotate_large_sheet_elements(elements, tokens)
    by_id = {e.id: e for e in annotated_els}
    assert by_id["el_r12"].refdes == "R12"
    assert (by_id["el_r12"].value or "").lower() == "4.7k"
    assert by_id["el_q13"].part_number == "2SC1312"
    assert by_id["el_r15"].refdes == "R15" or (by_id["el_r15"].value or "").lower() == "22k"


def test_local_ocr_spatial_partitioning_linear_time_and_no_cross_module_collisions():
    """Verify locality-partitioned annotation avoids cross-module RefDes collisions and runs in O(N) time."""
    # Part A: Two distinct modules on a large sheet that BOTH reuse RefDes R1 & Q1
    el_mod_a_r = DetectedElement(id="modA_r", comp_type="res", bbox=(180, 180, 60, 24), cx=210.0, cy=192.0)
    el_mod_a_q = DetectedElement(id="modA_q", comp_type="npn", bbox=(300, 170, 56, 56), cx=328.0, cy=198.0)
    el_mod_b_r = DetectedElement(id="modB_r", comp_type="res", bbox=(3180, 2180, 60, 24), cx=3210.0, cy=2192.0)
    el_mod_b_q = DetectedElement(id="modB_q", comp_type="pnp", bbox=(3300, 2170, 56, 56), cx=3328.0, cy=2198.0)

    tokens_ab = [
        # Module A labels
        AnnotatedTextToken("R1", "R1", 210.0, 165.0, (195, 155, 30, 18), 0.95, "refdes", "res"),
        AnnotatedTextToken("10k", "10K", 210.0, 222.0, (192, 212, 36, 18), 0.94, "value", "res", 1e4),
        AnnotatedTextToken("Q1", "Q1", 328.0, 154.0, (315, 145, 26, 18), 0.94, "refdes", "npn"),
        AnnotatedTextToken("2SC1312", "2SC1312", 385.0, 198.0, (360, 188, 66, 18), 0.95, "part_number", "npn"),
        # Module B labels (same RefDes R1 & Q1, completely different values & parts!)
        AnnotatedTextToken("R1", "R1", 3210.0, 2165.0, (3195, 2155, 30, 18), 0.95, "refdes", "res"),
        AnnotatedTextToken("47k", "47K", 3210.0, 2222.0, (3192, 2212, 36, 18), 0.94, "value", "res", 4.7e4),
        AnnotatedTextToken("Q1", "Q1", 3328.0, 2154.0, (3315, 2145, 26, 18), 0.94, "refdes", "pnp"),
        AnnotatedTextToken("2SA733", "2SA733", 3385.0, 2198.0, (3360, 2188, 66, 18), 0.95, "part_number", "pnp"),
    ]

    annotated, _, _ = annotate_large_sheet_elements(
        [el_mod_a_r, el_mod_a_q, el_mod_b_r, el_mod_b_q], tokens_ab
    )
    by_id = {e.id: e for e in annotated}
    assert by_id["modA_r"].refdes == "R1" and (by_id["modA_r"].value or "").lower() == "10k"
    assert by_id["modA_q"].refdes == "Q1" and by_id["modA_q"].part_number == "2SC1312"
    assert by_id["modB_r"].refdes == "R1" and (by_id["modB_r"].value or "").lower() == "47k"
    assert by_id["modB_q"].refdes == "Q1" and by_id["modB_q"].part_number == "2SA733"

    # Part B: Linear-time scaling on 400 elements / 800 tokens across 20 modules
    large_els: List[DetectedElement] = []
    large_toks: List[AnnotatedTextToken] = []
    for m in range(20):
        ox = (m % 5) * 1800
        oy = (m // 5) * 1500
        for k in range(20):
            ex = ox + 120 + (k % 5) * 200
            ey = oy + 120 + (k // 5) * 200
            ref = f"R{k + 1}"
            val = f"{(k + 1) * 10}k"
            large_els.append(
                DetectedElement(
                    id=f"m{m}_r{k}",
                    comp_type="res",
                    bbox=(ex - 28, ey - 12, 56, 24),
                    cx=float(ex),
                    cy=float(ey),
                    confidence=0.92,
                )
            )
            large_toks.append(
                AnnotatedTextToken(ref, ref, float(ex), float(ey - 24), (ex - 16, ey - 32, 32, 16), 0.95, "refdes", "res")
            )
            large_toks.append(
                AnnotatedTextToken(val, val.upper(), float(ex), float(ey + 26), (ex - 20, ey + 18, 40, 16), 0.94, "value", "res", float((k + 1) * 1e4))
            )

    t0 = time.perf_counter()
    res_els, _, _ = annotate_large_sheet_elements(large_els, large_toks)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 2.0, f"Expected fast linear spatial partitioning (<2.0s for 400 els / 800 toks), took {elapsed_s:.2f}s"

    correct = sum(
        1 for m in range(20) for k in range(20)
        if res_els[m * 20 + k].refdes == f"R{k + 1}"
        and (res_els[m * 20 + k].value or "").lower() == f"{(k + 1) * 10}k"
    )
    assert correct >= 390, f"Expected >=390/400 exact local partitioned annotations, got {correct}/400"


# ===========================================================================
# 3. Unit Tests for @portal-wire (Boundary-Portal Stitching & Crossing Safety)
# ===========================================================================


def test_portal_wire_stitches_adjacent_tiles_and_preserves_insulated_crossing():
    """Verify boundary-portal stitching connects wires crossing a tile seam WITHOUT shorting a dotless '+' crossing."""
    # Full 1600x700 grayscale canvas (white background, crisp 2px black strokes)
    # Two overlapping tiles:
    #   Tile 0: x=[0..960],   core=[0..830]
    #   Tile 1: x=[640..1600], core=[770..1600]
    # Overlap band: x=[640..960].
    # Horizontal wire at y=220 runs from R_left (Tile 0) across the seam to R_right (Tile 1).
    # Vertical wire at x=800 crosses y=220 RIGHT INSIDE THE SEAM with NO dot (insulated '+')!
    gray = np.full((700, 1600), 255, dtype=np.uint8)

    # Horizontal wire y=220 connecting R_left.p1 (140,220) to R_right.p0 (1460,220)
    cv2.line(gray, (140, 220), (1460, 220), 0, 2)
    # Vertical wire x=800 connecting R_top.p1 (800,100) to R_bot.p0 (800,560) — dotless '+' crossing at (800, 220)!
    cv2.line(gray, (800, 100), (800, 560), 0, 2)

    # Component body outlines
    cv2.rectangle(gray, (84, 208), (140, 232), 0, 2)     # R_left (only in Tile 0)
    cv2.rectangle(gray, (1460, 208), (1516, 232), 0, 2)  # R_right (only in Tile 1)
    cv2.rectangle(gray, (788, 44), (812, 100), 0, 2)     # R_top (in overlap seam)
    cv2.rectangle(gray, (788, 560), (812, 616), 0, 2)    # R_bot (in overlap seam)

    elements = [
        DetectedElement(
            id="R_left", comp_type="res", bbox=(84, 208, 56, 24), cx=112.0, cy=220.0, rotation="R90",
            ports=[
                {"name": "p0", "x": 84.0, "y": 220.0, "side": "L", "source": "vision"},
                {"name": "p1", "x": 140.0, "y": 220.0, "side": "R", "source": "vision"},
            ],
        ),
        DetectedElement(
            id="R_right", comp_type="res", bbox=(1460, 208, 56, 24), cx=1488.0, cy=220.0, rotation="R90",
            ports=[
                {"name": "p0", "x": 1460.0, "y": 220.0, "side": "L", "source": "vision"},
                {"name": "p1", "x": 1516.0, "y": 220.0, "side": "R", "source": "vision"},
            ],
        ),
        DetectedElement(
            id="R_top", comp_type="res", bbox=(788, 44, 24, 56), cx=800.0, cy=72.0, rotation="R0",
            ports=[
                {"name": "p0", "x": 800.0, "y": 44.0, "side": "T", "source": "vision"},
                {"name": "p1", "x": 800.0, "y": 100.0, "side": "B", "source": "vision"},
            ],
        ),
        DetectedElement(
            id="R_bot", comp_type="res", bbox=(788, 560, 24, 56), cx=800.0, cy=588.0, rotation="R0",
            ports=[
                {"name": "p0", "x": 800.0, "y": 560.0, "side": "T", "source": "vision"},
                {"name": "p1", "x": 800.0, "y": 616.0, "side": "B", "source": "vision"},
            ],
        ),
    ]

    opts = CVOptions()
    crossings = [(800.0, 220.0, 0.96)]

    to0 = trace_tile_local(
        gray[0:700, 0:960],
        tile_id="tile_r00_c00",
        x0=0, y0=0, x1=960, y1=700,
        core_x0=0, core_y0=0, core_x1=830, core_y1=700,
        global_elements=elements,
        global_junctions=[],
        global_crossings=crossings,
        global_ocr_tokens=[],
        global_net_flags=[],
        opts=opts,
    )
    to1 = trace_tile_local(
        gray[0:700, 640:1600],
        tile_id="tile_r00_c01",
        x0=640, y0=0, x1=1600, y1=700,
        core_x0=770, core_y0=0, core_x1=1600, core_y1=700,
        global_elements=elements,
        global_junctions=[],
        global_crossings=crossings,
        global_ocr_tokens=[],
        global_net_flags=[],
        opts=opts,
    )

    # Both tiles must emit horizontal boundary portals for the seam-crossing wire at y=220
    assert any(p.orient == "H" and abs(p.y - 220.0) <= 6.0 for p in to0.portals), f"Tile 0 missing H portal: {to0.portals}"
    assert any(p.orient == "H" and abs(p.y - 220.0) <= 6.0 for p in to1.portals), f"Tile 1 missing H portal: {to1.portals}"

    stitched = stitch_tile_traces([to0, to1], elements)
    pin_nets = stitched.trace.element_pin_nets
    left_nets = set(pin_nets.get("R_left", {}).values())
    right_nets = set(pin_nets.get("R_right", {}).values())
    top_nets = set(pin_nets.get("R_top", {}).values())
    bot_nets = set(pin_nets.get("R_bot", {}).values())

    assert stitched.portal_stitches >= 1, f"Expected >=1 portal stitch across seam, got {stitched.portal_stitches}"
    assert left_nets & right_nets, f"Cross-seam horizontal wire R_left--R_right failed to stitch: {pin_nets}"
    assert top_nets & bot_nets, f"Vertical crossing wire R_top--R_bot failed to stay connected: {pin_nets}"
    assert not (left_nets & top_nets), (
        f"Insulated dotless '+' crossing at tile seam (800, 220) was FALSELY SHORTED: {pin_nets}"
    )
    assert len(stitched.trace.traced_crossings) >= 1


def test_portal_wire_corridor_bridging_and_global_ground_unification():
    """Verify 0-component corridor tile bridges two non-overlapping active tiles and grounds unify to '0'."""
    # Three abutting 600px tiles (0px overlap!) spanning 1800x400:
    #   Tile 0 [0..600] contains R_src + GND_left
    #   Tile 1 [600..1200] is a 0-component corridor carrying only the horizontal signal wire
    #   Tile 2 [1200..1800] contains R_dst + GND_right
    gray = np.full((400, 1800), 255, dtype=np.uint8)
    # Signal bus across all 3 tiles at y=160
    cv2.line(gray, (180, 160), (1620, 160), 0, 2)
    # Ground drops on the far ends
    cv2.line(gray, (120, 160), (120, 260), 0, 2)
    cv2.line(gray, (1680, 160), (1680, 260), 0, 2)
    # Ground triangle / fork bars
    cv2.line(gray, (104, 260), (136, 260), 0, 2)
    cv2.line(gray, (110, 268), (130, 268), 0, 2)
    cv2.line(gray, (1664, 260), (1696, 260), 0, 2)
    cv2.line(gray, (1670, 268), (1690, 268), 0, 2)
    # Component bodies
    cv2.rectangle(gray, (124, 148), (180, 172), 0, 2)    # R_src
    cv2.rectangle(gray, (1620, 148), (1676, 172), 0, 2)  # R_dst

    elements = [
        DetectedElement(
            id="R_src", comp_type="res", bbox=(124, 148, 56, 24), cx=152.0, cy=160.0, rotation="R90",
            ports=[
                {"name": "p0", "x": 124.0, "y": 160.0, "side": "L", "source": "vision"},
                {"name": "p1", "x": 180.0, "y": 160.0, "side": "R", "source": "vision"},
            ],
        ),
        DetectedElement(
            id="R_dst", comp_type="res", bbox=(1620, 148, 56, 24), cx=1648.0, cy=160.0, rotation="R90",
            ports=[
                {"name": "p0", "x": 1620.0, "y": 160.0, "side": "L", "source": "vision"},
                {"name": "p1", "x": 1676.0, "y": 160.0, "side": "R", "source": "vision"},
            ],
        ),
        DetectedElement(
            id="GND_L", comp_type="gnd", bbox=(102, 255, 36, 22), cx=120.0, cy=264.0,
            ports=[{"name": "gnd", "x": 120.0, "y": 255.0, "side": "T", "source": "vision"}],
        ),
        DetectedElement(
            id="GND_R", comp_type="gnd", bbox=(1662, 255, 36, 22), cx=1680.0, cy=264.0,
            ports=[{"name": "gnd", "x": 1680.0, "y": 255.0, "side": "T", "source": "vision"}],
        ),
    ]

    opts = CVOptions()
    tiles = [
        ("tile_0", 0, 600, False),
        ("tile_1", 600, 1200, True),
        ("tile_2", 1200, 1800, False),
    ]
    outputs = []
    for tid, x0, x1, is_corr in tiles:
        sub_els = [e for e in elements if x0 <= e.cx <= x1]
        outputs.append(
            trace_tile_local(
                gray[0:400, x0:x1],
                tile_id=tid,
                x0=x0, y0=0, x1=x1, y1=400,
                core_x0=x0, core_y0=0, core_x1=x1, core_y1=400,
                global_elements=sub_els,
                global_junctions=[],
                global_crossings=[],
                global_ocr_tokens=[],
                global_net_flags=[],
                opts=opts,
                corridor_only=is_corr,
            )
        )

    stitched = stitch_tile_traces(outputs, elements)
    src_nets = stitched.trace.element_pin_nets.get("R_src", {})
    dst_nets = stitched.trace.element_pin_nets.get("R_dst", {})

    # Signal pins bridged across the 0-component corridor tile onto the same non-ground net
    sig_src = {n for n in src_nets.values() if n != "0"}
    sig_dst = {n for n in dst_nets.values() if n != "0"}
    assert sig_src & sig_dst, f"Corridor tile failed to bridge R_src--R_dst: src={src_nets}, dst={dst_nets}"
    # Ground pins on opposite tiles both unified cleanly to canonical net "0"
    assert "0" in src_nets.values() and "0" in dst_nets.values(), (
        f"Expected global ground '0' on both outer pins: src={src_nets}, dst={dst_nets}"
    )


def test_tiler_soft_keep_core_rescues_unclipped_missed_seam_symbol():
    """Verify unclipped margin-zone symbols missed by the core tile are rescued while clipped edge fragments stay rejected."""
    img = np.full((1000, 1720, 3), 255, dtype=np.uint8)
    w0 = TileWindow(
        tile_id="tile_r00_c00", row=0, col=0,
        x0=0, y0=0, x1=1000, y1=1000,
        core_x0=0, core_y0=0, core_x1=874, core_y1=1000,
        ink_density=0.10, edge_density=0.12, active=True,
    )
    w1 = TileWindow(
        tile_id="tile_r00_c01", row=0, col=1,
        x0=720, y0=0, x1=1720, y1=1000,
        core_x0=846, core_y0=0, core_x1=1720, core_y1=1000,
        ink_density=0.10, edge_density=0.12, active=True,
    )
    plan = LargeSheetTilePlan(
        img_width=1720, img_height=1000,
        estimated_symbol_px=55.0, tile_size=1000, overlap=0.28,
        rows=1, cols=2, windows=[w0, w1], active_count=2, skipped_count=0,
    )

    class _SeamMissDetector:
        weights_path = Path("mock.onnx")
        cross_class_iou_threshold = 0.72

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            # Tile 0 misses the NPN at global x=825 (inside w0 core [0..874], 21px left of w1 core_x0=846)
            res0 = VisionResult(detections=[], junctions=[], crossings=[], model_name="mock.onnx")
            # Tile 1 (offset x0=720) detects:
            #   1. Unclipped NPN at global x=825 (local x=105, bbox x=[80..130] -> 80px clearance from left cut edge!) -> RESCUED!
            #   2. Clipped edge resistor at global x=730 (local x=10, bbox x=[0..24] -> touches left cut edge!) -> REJECTED!
            res1 = VisionResult(
                detections=[
                    VisionDetection(
                        class_id=CLASS_TO_ID["npn"], comp_type="npn",
                        bbox=(80, 300, 50, 50), cx=105.0, cy=325.0, confidence=0.70, rotation="R0",
                        keypoints=[
                            VisionKeypoint("B", 80.0, 325.0, 0.95),
                            VisionKeypoint("C", 126.0, 302.0, 0.95),
                            VisionKeypoint("E", 126.0, 348.0, 0.95),
                        ],
                    ),
                    VisionDetection(
                        class_id=CLASS_TO_ID["res"], comp_type="res",
                        bbox=(2, 600, 26, 16), cx=15.0, cy=608.0, confidence=0.80, rotation="R90",
                    ),
                ],
                junctions=[], crossings=[], model_name="mock.onnx",
            )
            return [res0, res1]

    vres, _ = detect_large_schematic_tiled(img, _SeamMissDetector(), plan=plan)
    assert len(vres.detections) == 1, f"Expected only unclipped NPN rescued (clipped edge res rejected), got {vres.detections}"
    assert vres.detections[0].comp_type == "npn"
    assert abs(vres.detections[0].cx - 825.0) <= 1.0


def test_portal_wire_interior_core_portal_does_not_jump_intentional_gap():
    """Regression test: interior Keep-Core portal MUST NOT jump an 8px gap into an unrelated collinear net."""
    from backend.vector_decomp.graph_tracer import GraphTraceResult, TraceSegment
    from backend.vector_decomp.large_sheet_pipeline import BoundaryPortal, TileTraceOutput

    # Tile 0 [0..1000] core [0..874]: ground net '0' ends at x=875, y=200 (right at CR=874)
    # Tile 1 [720..1720] core [846..1720]: unrelated rail net 'N056' starts 8px right & 5px down at (883, 205)
    t0_trace = GraphTraceResult(
        traced_segments=[TraceSegment(0, "H", 500.0, 200.0, 875.0, 200.0, 1.5, "0")],
    )
    t1_trace = GraphTraceResult(
        traced_segments=[TraceSegment(0, "H", 883.0, 205.0, 1100.0, 205.0, 2.0, "N056")],
    )
    to0 = TileTraceOutput(
        tile_id="tile_r00_c00", x0=0, y0=0, x1=1000, y1=500,
        core_x0=0, core_y0=0, core_x1=874, core_y1=500,
        trace=t0_trace,
        portals=[BoundaryPortal("tile_r00_c00", "CR", 874.0, 200.0, "0", "H", hw=1.5)],
    )
    to1 = TileTraceOutput(
        tile_id="tile_r00_c01", x0=720, y0=0, x1=1720, y1=500,
        core_x0=846, core_y0=0, core_x1=1720, core_y1=500,
        trace=t1_trace,
        portals=[],
    )
    stitched = stitch_tile_traces([to0, to1], global_elements=[])
    assert stitched.portal_stitches == 0, f"Interior CR portal falsely jumped 8px gap! stitches={stitched.portal_stitches}"
    nets = {s.net_name for s in stitched.trace.traced_segments}
    assert len(nets) == 2 and "0" in nets, f"Expected 2 separate nets ('0' and signal), got {nets}"


# ===========================================================================
# 4. Full-Sheet 9527x6806 Pioneer SX-550 End-to-End Integration & Accuracy
# ===========================================================================


@pytest.mark.skipif(not FULL_SX550_PATH.is_file(), reason="Full 9527x6806 Pioneer SX-550 scan not present")
def test_full_sheet_pioneer_sx550_9527x6806_end_to_end_and_12_tile_gemini_accuracy():
    """
    Run extract_schematic_from_gif directly on the FULL uncropped 9527x6806 Pioneer SX-550 PNG,
    verify native-resolution tiling, component diversity, vintage OCR part extraction, stitched
    global nets, valid LTspice .asc / SPICE .cir export, and project the full-sheet output into
    all 12 Pioneer SX-550 hi-res tile bounding boxes to verify true full-sheet accuracy against
    cached Gemini ground truth.
    """
    raw = FULL_SX550_PATH.read_bytes()
    res = extract_schematic_from_gif(raw, filename=FULL_SX550_PATH.name, options=CVOptions())

    sch = res["schematic"]
    meta = res["meta"]
    topo = extract_topology(sch)

    # 1. Native-resolution tiled path engaged cleanly (NO 2000px downscale crush!)
    assert meta["orig_width"] == 9527 and meta["orig_height"] == 6806
    assert meta["work_width"] == 9527 and meta["work_height"] == 6806
    assert meta["large_sheet_tiled"] is True
    assert meta["vision_model_active"] is True

    tstats = meta["tiling_stats"]
    assert tstats["native_size"] == [9527, 6806]
    assert 640 <= tstats["tile_size"] <= 1280
    assert tstats["total_tiles"] >= 80
    assert tstats["active_tiles"] >= 40
    assert tstats["skipped_tiles"] >= 20
    skip_frac = tstats["skipped_tiles"] / float(tstats["total_tiles"])
    assert skip_frac >= 0.30, f"Expected >=30% empty tiles skipped, got {skip_frac:.2%}"
    assert tstats["non_circuit_blocks"] >= 1
    assert tstats["stitched_nets"] >= 100
    assert tstats["portal_stitches"] >= 200

    # Auto-discovered analog modules & crisp zoomable previews
    modules = meta.get("detected_modules", [])
    assert len(modules) >= 5, f"Expected >=5 detected subcircuit modules, got {len(modules)}"
    for layer in ("original", "preprocessed", "vectors", "wires", "detections"):
        assert res["previews"][layer].startswith("data:image/png;base64,")

    # 2. Rich multi-stage analog component coverage (>= 150 components across all major families)
    comps = sch.components
    assert len(comps) >= 150, f"Expected >=150 analog components on full sheet, got {len(comps)}"
    type_set = {c.type for c in comps}
    for required_type in ("res", "cap", "polcap", "opamp", "diode", "ic"):
        assert required_type in type_set, f"Missing expected component class '{required_type}' in {sorted(type_set)}"
    assert type_set & {"npn", "pnp", "njf", "pjf"}, "Expected BJT/JFET transistors on full sheet"
    assert type_set & {"ind", "transformer"}, "Expected inductors/transformers on full sheet"
    assert any(lbl.name == "0" for lbl in sch.labels), "Expected global ground '0' flags on full sheet"

    # 3. Vintage OCR part-number & RefDes extraction
    ocr_texts = {str(t.get("text", "")).upper() for t in res.get("ocr_tokens", [])}
    comp_pns = {str(c.part_number or "").upper() for c in comps if c.part_number}
    all_ocr = ocr_texts | comp_pns
    for target_part in ("2SC1312", "2SA733", "2SK55", "TA7136P", "HA1137", "HA1156"):
        assert any(target_part in s for s in all_ocr), (
            f"Expected iconic Pioneer SX-550 part '{target_part}' in full-sheet OCR/components"
        )

    # 4. Stitched multi-tile electrical nets & valid LTspice .asc / SPICE .cir exports
    assert len(sch.wires) >= 500
    assert len(topo.nets) >= 100
    gnd_nets = [n for n in topo.nets if n.name == "0"]
    assert gnd_nets and len(gnd_nets[0].pins) >= 10, "Expected stitched chassis ground net '0' with >=10 pins"

    # Strict zero-dangling & zero-0-pin-floating wire invariant on full 9527x6806 Pioneer SX-550
    from tests.test_connected_wires_and_opamps import audit_strict_wire_connectivity

    p_audit = audit_strict_wire_connectivity(sch)
    assert p_audit["dangling_tips"] == [], f"Pioneer SX-550 has dangling tips: {p_audit['dangling_tips'][:5]}"
    assert p_audit["zero_pin_wire_components"] == [], f"Pioneer SX-550 has 0-pin floating wires: {p_audit['zero_pin_wire_components'][:5]}"
    assert p_audit["single_anchor_wire_components"] == [], f"Pioneer SX-550 has 1-anchor dead wires: {p_audit['single_anchor_wire_components'][:5]}"

    asc = export_ltspice_asc(sch)
    assert asc.startswith("Version 4\n")
    assert "SHEET 1 " in asc
    assert "SYMBOL " in asc
    assert "WIRE " in asc
    assert "FLAG " in asc

    cir = generate_spice_netlist(sch, topo)
    assert ".end" in cir.lower()
    assert len(cir.splitlines()) >= 100

    # 5. Bonus Accuracy Check: Project FULL-SHEET extraction into the 12 Pioneer SX-550 tile
    #    bounding boxes and score against the 12 cached Gemini ground truths!
    if not (HIRES_MANIFEST.is_file() and HIRES_CACHE.is_dir()):
        return

    manifest = json.loads(HIRES_MANIFEST.read_text(encoding="utf-8"))
    assert len(manifest) == 12

    tot_m = tot_o = tot_e = 0
    tot_cm = tot_co = tot_ce_adj = 0
    macro_ef1s: List[float] = []

    for entry in manifest:
        tid = entry["tile_id"]
        tx, ty, tw, th = entry["pixel_bbox"]
        cache_file = HIRES_CACHE / f"{tid}.json"
        assert cache_file.is_file(), f"Missing cached Gemini oracle: {cache_file}"
        gt = extract_ground_truth_with_gemini(REPO_ROOT / entry["image_path"], cache_path=cache_file)

        oracle_els = [
            el for el in gt.elements
            if (not el.is_partial_on_border) and (el.type not in IGNORED_ORACLE_TYPES) and (el.type != "gnd")
        ]

        tile_comps = []
        tile_centers = []
        for c in comps:
            if c.type == "ext_port":
                continue
            if not c.source_bbox or len(c.source_bbox) != 4:
                continue
            bx, by, bw, bh = c.source_bbox
            cx = bx + 0.5 * bw
            cy = by + 0.5 * bh
            if tx <= cx <= tx + tw and ty <= cy <= ty + th:
                tile_comps.append(c)
                tile_centers.append(((cx - tx) / float(tw), (cy - ty) / float(th)))

        matches = []
        if oracle_els and tile_comps:
            cost = np.full((len(oracle_els), len(tile_comps)), 1e6, dtype=np.float64)
            for i, oel in enumerate(oracle_els):
                ofam = TYPE_FAMILY.get(oel.type, oel.type)
                for j, ec in enumerate(tile_comps):
                    ex, ey = tile_centers[j]
                    dist = math.hypot(oel.cx_norm - ex, oel.cy_norm - ey)
                    if dist > 0.24:
                        continue
                    efam = TYPE_FAMILY.get(ec.type, ec.type)
                    type_pen = 0.0 if ec.type == oel.type else (0.04 if efam == ofam else 0.14)
                    ref_bonus = 0.0
                    if oel.refdes and ec.refdes and oel.refdes.strip().upper() == ec.refdes.strip().upper():
                        ref_bonus = -0.08
                    if oel.part_number and ec.part_number and oel.part_number.strip().upper() == ec.part_number.strip().upper():
                        ref_bonus -= 0.08
                    cost[i, j] = max(0.0, dist + type_pen + ref_bonus)
            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] < 0.26:
                    matches.append((int(r), int(c)))

        matched_e = {c for _, c in matches}

        def _touches_tile_border(comp) -> bool:
            bx, by, bw, bh = comp.source_bbox
            lx, ly = bx - tx, by - ty
            mx, my = max(2.0, tw * 0.025), max(2.0, th * 0.025)
            return lx <= mx or ly <= my or (lx + bw) >= (tw - mx) or (ly + bh) >= (th - my)

        interior_e = {j for j, c in enumerate(tile_comps) if (j in matched_e) or (not _touches_tile_border(c))}
        n_o_tot = len(oracle_els)
        n_e_tot = len(interior_e)
        n_m = len(matches)
        ep = n_m / n_e_tot if n_e_tot else 1.0
        er = n_m / n_o_tot if n_o_tot else 1.0
        ef1 = (2.0 * ep * er / (ep + er)) if (ep + er) > 0 else 0.0
        macro_ef1s.append(ef1)
        tot_m += n_m
        tot_o += n_o_tot
        tot_e += n_e_tot

        # Evaluate stitched connectivity on matched interior elements
        oracle_id_to_ext = {oracle_els[r].id: tile_comps[c] for r, c in matches}
        oracle_pairs = set()
        for conn in gt.connections:
            vm = sorted({m for m in conn.members if m in oracle_id_to_ext})
            for i in range(len(vm)):
                for j in range(i + 1, len(vm)):
                    oracle_pairs.add((vm[i], vm[j]))

        comp_nets = {oid: set(topo.component_pin_nets.get(ec.id, {}).values()) for oid, ec in oracle_id_to_ext.items()}
        comp_nets_nognd = {oid: {n for n in ns if n != "0"} for oid, ns in comp_nets.items()}
        ext_pairs = set()
        ext_pairs_nognd = set()
        m_oids = sorted(oracle_id_to_ext.keys())
        for i in range(len(m_oids)):
            for j in range(i + 1, len(m_oids)):
                a, b = m_oids[i], m_oids[j]
                if comp_nets[a] & comp_nets[b]:
                    ext_pairs.add((a, b))
                if comp_nets_nognd[a] & comp_nets_nognd[b]:
                    ext_pairs_nognd.add((a, b))

        # Adjusted precision excludes legitimate full-sheet chassis-GND unification across crop edges
        ext_pairs_adj = ext_pairs_nognd | (ext_pairs & oracle_pairs)
        matched_pairs = oracle_pairs & ext_pairs
        tot_cm += len(matched_pairs)
        tot_co += len(oracle_pairs)
        tot_ce_adj += len(ext_pairs_adj)

    micro_ep = tot_m / max(1, tot_e)
    micro_er = tot_m / max(1, tot_o)
    micro_ef1 = 2.0 * micro_ep * micro_er / max(1e-9, micro_ep + micro_er)
    macro_ef1 = sum(macro_ef1s) / len(macro_ef1s)

    micro_cr = tot_cm / max(1, tot_co)
    micro_cp_adj = tot_cm / max(1, tot_ce_adj)
    micro_cf1_adj = 2.0 * micro_cp_adj * micro_cr / max(1e-9, micro_cp_adj + micro_cr)

    assert micro_ef1 >= 0.93, f"Full-sheet 12-tile Micro Element F1 regression: {micro_ef1:.3f} (P={micro_ep:.3f} R={micro_er:.3f})"
    assert macro_ef1 >= 0.92, f"Full-sheet 12-tile Macro Element F1 regression: {macro_ef1:.3f}"
    assert micro_er >= 0.93, f"Full-sheet 12-tile Micro Element Recall regression: {micro_er:.3f}"
    assert micro_cr >= 0.90, f"Full-sheet 12-tile Micro Connection Recall regression: {micro_cr:.3f}"
    assert micro_cf1_adj >= 0.92, f"Full-sheet 12-tile Adjusted Micro Conn F1 regression: {micro_cf1_adj:.3f}"
