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

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc
from backend.models import CVOptions
from backend.netlist import extract_topology, generate_spice_netlist
from backend.recognition.layout.router import project_trace_to_schematic_grid
from backend.ocr.large_sheet import annotate_large_sheet_elements
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from backend.recognition.wires.tracer import trace_pin_connectivity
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
# 2. Unit Tests for Large-Sheet OCR Spatial Partitioning
# ===========================================================================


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
# 3. Unit Tests for Global V2 Wire Tracing (Zero-Seam Continuity & Crossings)
# ===========================================================================


def test_portal_wire_stitches_adjacent_tiles_and_preserves_insulated_crossing():
    """Verify full-sheet global V2 wire tracing connects wires across a tile seam
    WITHOUT shorting a dotless '+' crossing sitting right on the seam."""
    from backend.recognition.stages.s6_layout import build_line_layer_components

    h, w = 640, 1600
    no_text_bin = np.zeros((h, w), dtype=np.uint8)
    # Four resistors forming an insulated '+' crossing right at x=800, y=320:
    #   R_left  at x=140..220, y=308..332 (H) -> right pin at (220, 320)
    #   R_right at x=1380..1460, y=308..332 (H) -> left pin at (1380, 320)
    #   R_top   at x=788..812, y=80..160 (V) -> bottom pin at (800, 160)
    #   R_bot   at x=788..812, y=480..560 (V) -> top pin at (800, 480)
    cv2.line(no_text_bin, (220, 320), (1380, 320), 255, 3)  # H bus crossing seam x=800
    cv2.line(no_text_bin, (800, 160), (800, 480), 255, 3)   # V wire crossing dotlessly at (800, 320)
    cv2.line(no_text_bin, (60, 320), (140, 320), 255, 3)
    cv2.line(no_text_bin, (1460, 320), (1540, 320), 255, 3)
    cv2.line(no_text_bin, (800, 20), (800, 80), 255, 3)
    cv2.line(no_text_bin, (800, 560), (800, 620), 255, 3)
    # Draw component bodies
    cv2.rectangle(no_text_bin, (140, 308), (220, 332), 255, 2)
    cv2.rectangle(no_text_bin, (1380, 308), (1460, 332), 255, 2)
    cv2.rectangle(no_text_bin, (788, 80), (812, 160), 255, 2)
    cv2.rectangle(no_text_bin, (788, 480), (812, 560), 255, 2)

    els = [
        DetectedElement(
            id="r_left", comp_type="res", bbox=(140, 308, 80, 24), cx=180.0, cy=320.0, rotation="R90",
            ports=[{"name": "1", "x": 140.0, "y": 320.0, "side": "L"}, {"name": "2", "x": 220.0, "y": 320.0, "side": "R"}],
        ),
        DetectedElement(
            id="r_right", comp_type="res", bbox=(1380, 308, 80, 24), cx=1420.0, cy=320.0, rotation="R90",
            ports=[{"name": "1", "x": 1380.0, "y": 320.0, "side": "L"}, {"name": "2", "x": 1460.0, "y": 320.0, "side": "R"}],
        ),
        DetectedElement(
            id="r_top", comp_type="res", bbox=(788, 80, 24, 80), cx=800.0, cy=120.0, rotation="R0",
            ports=[{"name": "1", "x": 800.0, "y": 80.0, "side": "T"}, {"name": "2", "x": 800.0, "y": 160.0, "side": "B"}],
        ),
        DetectedElement(
            id="r_bot", comp_type="res", bbox=(788, 480, 24, 80), cx=800.0, cy=520.0, rotation="R0",
            ports=[{"name": "1", "x": 800.0, "y": 480.0, "side": "T"}, {"name": "2", "x": 800.0, "y": 560.0, "side": "B"}],
        ),
    ]
    gray = 255 - no_text_bin
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vg = VectorGraph(width=w, height=h, avg_stroke_width=3.0)
    px_to_sch = lambda px, py: (int(round((px + 48.0) / 16.0) * 16), int(round((py + 48.0) / 16.0) * 16))
    comps, comp_els, _ = build_line_layer_components(els, [], px_to_sch=px_to_sch, grid_scale=1.0, offset_x=48.0, offset_y=48.0)
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin, vg=vg, elements=comp_els, gray=gray, bgr=bgr, dotted_tracks=()
    )
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace=trace, comp_elements=comp_els, components=comps, net_flags=[], ocr_tokens=[], px_to_sch=px_to_sch
    )
    from backend.models import SchematicModel

    sch = SchematicModel(title="global_cross", sheet_width=1760, sheet_height=720, components=comps, wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)
    id_by_el = {el.id: c.id for el, c in zip(comp_els, comps)}
    lr_shared = set(topo.component_pin_nets.get(id_by_el["r_left"], {}).values()) & set(topo.component_pin_nets.get(id_by_el["r_right"], {}).values())
    tb_shared = set(topo.component_pin_nets.get(id_by_el["r_top"], {}).values()) & set(topo.component_pin_nets.get(id_by_el["r_bot"], {}).values())
    assert lr_shared, "Global V2 tracer failed to connect horizontal bus across center seam"
    assert tb_shared, "Global V2 tracer failed to connect vertical bus"
    assert lr_shared.isdisjoint(tb_shared), f"Insulated dotless '+' crossing was FALSELY SHORTED: {lr_shared} vs {tb_shared}"


def test_portal_wire_corridor_bridging_and_global_ground_unification():
    """Verify global V2 wire tracing bridges across a wide 0-component corridor and unifies separate grounds to '0'."""
    from backend.models import SchematicModel
    from backend.recognition.stages.s6_layout import build_line_layer_components

    h, w = 480, 1600
    no_text_bin = np.zeros((h, w), dtype=np.uint8)
    # R_src on left (x=140..220, y=148..172), R_dst on right (x=1380..1460, y=148..172)
    # Connected across a wide 1160px empty corridor by a signal wire at y=160,
    # with two separate ground drops on outer leads into two GND symbols.
    cv2.line(no_text_bin, (220, 160), (1380, 160), 255, 3)
    cv2.line(no_text_bin, (140, 160), (100, 160), 255, 3)
    cv2.line(no_text_bin, (100, 160), (100, 290), 255, 3)
    cv2.line(no_text_bin, (1460, 160), (1500, 160), 255, 3)
    cv2.line(no_text_bin, (1500, 160), (1500, 290), 255, 3)
    # Draw resistor boxes & ground symbol bars
    cv2.rectangle(no_text_bin, (140, 148), (220, 172), 255, 2)
    cv2.rectangle(no_text_bin, (1380, 148), (1460, 172), 255, 2)
    for gx in (100, 1500):
        cv2.line(no_text_bin, (gx - 18, 290), (gx + 18, 290), 255, 3)
        cv2.line(no_text_bin, (gx - 11, 298), (gx + 11, 298), 255, 3)
        cv2.line(no_text_bin, (gx - 5, 306), (gx + 5, 306), 255, 3)

    els = [
        DetectedElement(
            id="r_src", comp_type="res", bbox=(140, 148, 80, 24), cx=180.0, cy=160.0, rotation="R90",
            ports=[{"name": "1", "x": 140.0, "y": 160.0, "side": "L"}, {"name": "2", "x": 220.0, "y": 160.0, "side": "R"}],
        ),
        DetectedElement(
            id="r_dst", comp_type="res", bbox=(1380, 148, 80, 24), cx=1420.0, cy=160.0, rotation="R90",
            ports=[{"name": "1", "x": 1380.0, "y": 160.0, "side": "L"}, {"name": "2", "x": 1460.0, "y": 160.0, "side": "R"}],
        ),
    ]
    gnds = [
        DetectedElement(id="g_l", comp_type="gnd", bbox=(82, 286, 36, 24), cx=100.0, cy=298.0, ports=[{"name": "1", "x": 100.0, "y": 290.0, "side": "T"}]),
        DetectedElement(id="g_r", comp_type="gnd", bbox=(1482, 286, 36, 24), cx=1500.0, cy=298.0, ports=[{"name": "1", "x": 1500.0, "y": 290.0, "side": "T"}]),
    ]
    gray = 255 - no_text_bin
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    vg = VectorGraph(width=w, height=h, avg_stroke_width=3.0)
    px_to_sch = lambda px, py: (int(round((px + 48.0) / 16.0) * 16), int(round((py + 48.0) / 16.0) * 16))
    comps, comp_els, _ = build_line_layer_components(els, [], px_to_sch=px_to_sch, grid_scale=1.0, offset_x=48.0, offset_y=48.0)
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin, vg=vg, elements=list(comp_els) + gnds, gray=gray, bgr=bgr, dotted_tracks=()
    )
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace=trace, comp_elements=comp_els, components=comps, net_flags=[], ocr_tokens=[], px_to_sch=px_to_sch
    )
    sch = SchematicModel(title="corridor", sheet_width=1760, sheet_height=560, components=comps, wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)
    id_by_el = {el.id: c.id for el, c in zip(comp_els, comps)}
    src_nets = set(topo.component_pin_nets.get(id_by_el["r_src"], {}).values())
    dst_nets = set(topo.component_pin_nets.get(id_by_el["r_dst"], {}).values())
    shared_sig = (src_nets & dst_nets) - {"0"}
    assert shared_sig, f"Corridor signal bus failed to bridge R_src and R_dst: {src_nets} vs {dst_nets}"
    assert "0" in src_nets and "0" in dst_nets, f"Expected global ground '0' on both outer pins: {src_nets}, {dst_nets}"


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
    """Regression test: global V2 wire tracing MUST NOT jump an intentional white-space gap
    between two unrelated collinear wires."""
    h, w = 480, 1200
    no_text_bin = np.zeros((h, w), dtype=np.uint8)
    # Left resistor R1 wired to dead-end stub ending at x=560; right resistor R2 wired from x=640 (80px gap!)
    cv2.rectangle(no_text_bin, (140, 228), (220, 252), 255, 2)
    cv2.line(no_text_bin, (220, 240), (560, 240), 255, 3)
    cv2.rectangle(no_text_bin, (980, 228), (1060, 252), 255, 2)
    cv2.line(no_text_bin, (640, 240), (980, 240), 255, 3)
    els = [
        DetectedElement(
            id="r1", comp_type="res", bbox=(140, 228, 80, 24), cx=180.0, cy=240.0, rotation="R90",
            ports=[{"name": "1", "x": 140.0, "y": 240.0, "side": "L"}, {"name": "2", "x": 220.0, "y": 240.0, "side": "R"}],
        ),
        DetectedElement(
            id="r2", comp_type="res", bbox=(980, 228, 80, 24), cx=1020.0, cy=240.0, rotation="R90",
            ports=[{"name": "1", "x": 980.0, "y": 240.0, "side": "L"}, {"name": "2", "x": 1060.0, "y": 240.0, "side": "R"}],
        ),
    ]
    gray = 255 - no_text_bin
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=VectorGraph(width=w, height=h, avg_stroke_width=3.0),
        elements=els,
        gray=gray,
        bgr=bgr,
        dotted_tracks=(),
    )
    r1_nets = set(trace.element_pin_nets.get("r1", {}).values())
    r2_nets = set(trace.element_pin_nets.get("r2", {}).values())
    assert r1_nets.isdisjoint(r2_nets), f"Intentional 80px white gap was falsely bridged: {r1_nets} vs {r2_nets}"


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
    assert tstats["global_wire_tracing"] is True
    assert tstats["cut_ends"] == 0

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
