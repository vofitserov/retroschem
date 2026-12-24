"""Unit tests for Wave 4c vision/geometry deduplications, wire_repair split,
scale_params cleanup, and text_remover Pass-2 reading-axis / 'H' capacitor guards."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.common.geometry import iou_cover_xywh
from backend.common.scale import PARAMS_PATH, registry
from backend.recognition.stages.s1_scan import (
    probe_symbol_span_from_image as _probe_symbol_span,
    _remove_halftone_stipple_bands,
)
from backend.recognition.ports.legacy_ports import (
    _verify_circled_number_ring,
    _verify_hollow_ring,
    measure_circular_interior_hollowness,
    sample_circular_ring_coverage,
)
from backend.recognition.ic.frame_snap import (
    _estimate_side_pitches,
    _median_pin_pitch,
    _point_to_segment_dist,
    _side_min_separations,
)
from backend.recognition.ic.legacy_pins import _opamp_leads_horizontal, _opamp_leads_vertical
from backend.recognition.ic.nn_pins import bind_traced_nets_to_ic_pins
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.vector_decomp.schema import DetectedElement, VectorGraph
from backend.ocr.text_remover import (
    _AMBIGUOUS_SINGLE_CHARS,
    TextRemovalBox,
    _box_overlaps_any_pass1,
    remove_text_from_schematic,
    should_erase_box,
)
from backend.ocr.ocr_recall_config import OCRRecallConfig
from backend.vector_decomp.wire_repair import find_2d_stipple_dot_ids
from backend.vision_model.detector import _compute_tile_windows
from backend.vision_model.fusion import _bbox_metrics
from backend.vision_model.scale_norm import _PROBE_CLASSES, probe_symbol_span
from backend.vision_model.schema import VisionDetection, VisionResult
from backend.vision_model.tiler import (
    _SCALE_PROBE_CLASSES,
    build_medium_tile_plan,
    compute_tile_windows,
)


# ---------------------------------------------------------------------------
# 1. Vision & tiling unification
# ---------------------------------------------------------------------------


def test_probe_symbol_span_shared_and_consistent(monkeypatch):
    assert _SCALE_PROBE_CLASSES is _PROBE_CLASSES

    def _det(ct: str, span: int, conf: float = 0.8) -> VisionDetection:
        return VisionDetection(0, ct, (10, 10, span, 12), 10 + span / 2.0, 16.0, conf)

    res_strict = VisionResult(detections=[_det("res", 36), _det("cap", 48), _det("diode", 60)])
    assert probe_symbol_span(res_strict) == pytest.approx(48.0)

    # Transformer/ic/opamp/ext_port excluded in relaxed fallback
    res_excl = VisionResult(
        detections=[_det("ic", 200), _det("opamp", 140), _det("transformer", 180), _det("ext_port", 20)]
    )
    assert probe_symbol_span(res_excl) is None

    # s1_scan.probe_symbol_span_from_image delegates to canonical probe_symbol_span
    class _FakeDet:
        is_available = True

        def detect(self, _img, **_kw):
            return res_strict

    dummy = np.full((64, 64, 3), 255, dtype=np.uint8)
    assert _probe_symbol_span(dummy, get_detector_fn=lambda: _FakeDet()) == pytest.approx(48.0)


@pytest.mark.parametrize(
    "img_w,img_h,tile_size,overlap",
    [
        (800, 600, 1024, 0.25),
        (1800, 900, 800, 0.28),
        (2400, 2100, 1024, 0.30),
        (1400, 1400, 768, 0.25),
    ],
)
def test_compute_tile_windows_parity_across_detector_and_tiler(img_w, img_h, tile_size, overlap):
    rows, cols, windows = compute_tile_windows(img_w, img_h, tile_size, overlap, id_prefix="tile")
    assert len(windows) == rows * cols >= 1
    # Full coverage from 0 to img_w / img_h
    assert min(w.x0 for w in windows) == 0
    assert min(w.y0 for w in windows) == 0
    assert max(w.x1 for w in windows) == img_w
    assert max(w.y1 for w in windows) == img_h
    # Core bounds partition seamlessly at outer edges
    assert min(w.core_x0 for w in windows) == 0
    assert max(w.core_x1 for w in windows) == img_w
    assert min(w.core_y0 for w in windows) == 0
    assert max(w.core_y1 for w in windows) == img_h

    # detector._compute_tile_windows returns identical (x0, y0, x1, y1) rectangles
    det_rects = _compute_tile_windows(img_w, img_h, tile_size, overlap)
    assert det_rects == [w.rect for w in windows]

    # build_medium_tile_plan uses the exact same window grid
    plan = build_medium_tile_plan(
        img_w, img_h, estimated_symbol_px=45.0, tile_size_override=tile_size, overlap=overlap, min_tile_px=64, max_tile_px=2048
    )
    eff_ov = float(np.clip(overlap, 0.05, 0.49))
    _, _, expected_med = compute_tile_windows(img_w, img_h, tile_size, eff_ov, id_prefix="med")
    assert [w.rect for w in plan.windows] == [w.rect for w in expected_med]
    assert [w.core_rect for w in plan.windows] == [w.core_rect for w in expected_med]


def test_fusion_bbox_metrics_uses_iou_cover_xywh():
    cases = [
        ((0, 0, 20, 20), (0, 0, 20, 20)),       # identical
        ((0, 0, 20, 20), (50, 50, 10, 10)),     # disjoint
        ((0, 0, 40, 40), (10, 10, 10, 10)),     # nested
        ((10, 10, 30, 20), (20, 15, 30, 20)),   # partial overlap
    ]
    for b1, b2 in cases:
        iou, contain, cdist = _bbox_metrics(b1, b2)
        g_iou, cov1, cov2 = iou_cover_xywh(b1, b2)
        exp_cd = math.hypot((b1[0] + 0.5 * b1[2]) - (b2[0] + 0.5 * b2[2]), (b1[1] + 0.5 * b1[3]) - (b2[1] + 0.5 * b2[3]))
        assert iou == pytest.approx(g_iou)
        assert contain == pytest.approx(max(cov1, cov2))
        assert cdist == pytest.approx(exp_cd)


# ---------------------------------------------------------------------------
# 2. ic_pin_extractor & external_ports deduplications
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("horiz_dir,vert_dir", [("R", "D"), ("L", "U")])
def test_opamp_leads_vertical_is_exact_transpose_of_horizontal(horiz_dir, vert_dir):
    ink = np.zeros((220, 220), dtype=np.uint8)
    if horiz_dir == "R":
        v_a, v_b, v_apex = (60.0, 50.0), (60.0, 170.0), (160.0, 110.0)
        # Base inputs (L), apex output (R), top & bottom slanted supply leads
        cv2.line(ink, (30, 80), (60, 80), 1, 2)
        cv2.line(ink, (30, 140), (60, 140), 1, 2)
        cv2.line(ink, (160, 110), (190, 110), 1, 2)
        cv2.line(ink, (110, 40), (110, 80), 1, 2)
        cv2.line(ink, (110, 140), (110, 180), 1, 2)
    else:
        v_a, v_b, v_apex = (160.0, 50.0), (160.0, 170.0), (60.0, 110.0)
        cv2.line(ink, (160, 80), (190, 80), 1, 2)
        cv2.line(ink, (160, 140), (190, 140), 1, 2)
        cv2.line(ink, (30, 110), (60, 110), 1, 2)
        cv2.line(ink, (110, 40), (110, 80), 1, 2)
        cv2.line(ink, (110, 140), (110, 180), 1, 2)
    pts = np.array([[int(v_a[0]), int(v_a[1])], [int(v_b[0]), int(v_b[1])], [int(v_apex[0]), int(v_apex[1])]])
    cv2.polylines(ink, [pts], isClosed=True, color=1, thickness=2)

    h_leads = _opamp_leads_horizontal(ink, v_a, v_b, v_apex, horiz_dir)
    v_leads = _opamp_leads_vertical(
        ink.T, (v_a[1], v_a[0]), (v_b[1], v_b[0]), (v_apex[1], v_apex[0]), vert_dir
    )
    assert len(h_leads) >= 4
    side_map = {"L": "T", "R": "B", "T": "L", "B": "R"}
    expected = [
        {**ld, "side": side_map[ld["side"]], "x": ld["y"], "y": ld["x"]}
        for ld in h_leads
    ]
    assert v_leads == expected


def test_median_pin_pitch_and_side_estimators():
    assert _median_pin_pitch([], default=42.0) == 42.0
    assert _median_pin_pitch([10.0], default=42.0) == 42.0
    # Unsorted input + sub-threshold jitter diff ignored
    assert _median_pin_pitch([100.0, 40.0, 70.0, 72.0, 10.0], min_diff=6.0) == pytest.approx(30.0)
    assert _median_pin_pitch([10.0, 40.0], min_diff=6.0, min_diffs=2, default=-1.0) == -1.0

    leads = [
        {"side": "T", "x": 20.0, "y": 10.0},
        {"side": "T", "x": 60.0, "y": 10.0},
        {"side": "T", "x": 100.0, "y": 10.0},
        {"side": "L", "x": 10.0, "y": 30.0},
    ]
    pitches = _estimate_side_pitches(leads, default=48.0)
    assert pitches["T"] == pytest.approx(40.0)
    assert pitches["L"] == pytest.approx(48.0)
    seps = _side_min_separations(leads, lo=8.0, hi=24.0)
    assert seps["T"] == pytest.approx(18.0)  # 0.45 * 40
    assert seps["L"] == pytest.approx(14.4)  # 0.45 * 32


def test_point_to_segment_dist_and_ic_pin_net_binding():
    assert _point_to_segment_dist(5.0, 3.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(3.0)
    assert _point_to_segment_dist(-4.0, 3.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(5.0)
    assert _point_to_segment_dist(2.0, 2.0, 2.0, 2.0, 2.0, 2.0) == pytest.approx(0.0)

    el = DetectedElement(id="ic1", comp_type="ic", bbox=(10, 10, 80, 40), cx=50.0, cy=30.0)
    comp = SimpleNamespace(annotations={"ic_pins": [{"pin": "1", "x": 20.0, "y": 10.0, "connected": True}]})
    seg = SimpleNamespace(x1=20.0, y1=0.0, x2=20.0, y2=8.0, net_name="NET_VCC")
    trace = SimpleNamespace(element_pin_nets={}, comp_touches={}, traced_segments=[seg])
    bind_traced_nets_to_ic_pins([el], [comp], trace)
    assert comp.annotations["ic_pins"][0]["net"] == "NET_VCC"


def test_circular_ring_coverage_and_hollowness_helpers():
    # Hollow circle ring on white paper
    bin_hollow = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(bin_hollow, (50, 50), 14, 255, thickness=2)
    gray_hollow = np.where(bin_hollow > 0, 20, 250).astype(np.uint8)

    cov, qmin, n_val = sample_circular_ring_coverage(bin_hollow, 50.0, 50.0, 14.0, band=2.0)
    assert cov >= 0.95 and qmin >= 0.95 and n_val >= 32
    ok_d, fill, p75 = measure_circular_interior_hollowness(bin_hollow, 50.0, 50.0, 11.0, gray=gray_hollow)
    assert ok_d and fill < 0.05 and p75 >= 240.0
    assert _verify_hollow_ring(bin_hollow, 50.0, 50.0, 14.0, stroke_w=2.0)[0] is True

    # Solid black dot must fail both hollow and circled-number checks
    bin_solid = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(bin_solid, (50, 50), 14, 255, thickness=-1)
    gray_solid = np.where(bin_solid > 0, 15, 250).astype(np.uint8)
    assert _verify_hollow_ring(bin_solid, 50.0, 50.0, 14.0, stroke_w=2.0)[0] is False
    assert _verify_circled_number_ring(gray_solid, bin_solid, 50.0, 50.0, 14.0, stroke_w=2.0)[0] is False


# ---------------------------------------------------------------------------
# 3. wire_repair decomposition & 2D stipple cloud helper
# ---------------------------------------------------------------------------


def test_find_2d_stipple_dot_ids_and_halftone_removal():
    # 2D stipple grid vs 1D dotted line
    grid_pts = [(float(20 + 6 * ix), float(20 + 6 * iy)) for ix in range(8) for iy in range(6)]
    line_pts = [(float(150 + 8 * ix), 20.0) for ix in range(10)]
    all_pts = grid_pts + line_pts
    all_ids = list(range(1, len(all_pts) + 1))

    found = find_2d_stipple_dot_ids(all_ids, all_pts, radius=20.0, min_neighbors=6, min_span=8.0, min_total=35)
    grid_ids = set(range(1, len(grid_pts) + 1))
    line_ids = set(range(len(grid_pts) + 1, len(all_pts) + 1))
    assert grid_ids.issubset(found)
    assert not (line_ids & found)

    # Full raster check via _remove_halftone_stipple_bands
    binary = np.zeros((120, 260), dtype=np.uint8)
    for x, y in grid_pts:
        binary[int(y) : int(y) + 2, int(x) : int(x) + 2] = 255
    for x, y in line_pts:
        binary[int(y) : int(y) + 2, int(x) : int(x) + 2] = 255
    # Add a solid horizontal wire below
    binary[90:92, 10:250] = 255
    gray = np.where(binary > 0, 30, 250).astype(np.uint8)

    g_clean, b_clean = _remove_halftone_stipple_bands(gray, binary)
    assert np.count_nonzero(b_clean[18:56, 18:70]) == 0          # 2D stipple stripped
    assert np.count_nonzero(b_clean[19:23, 148:230]) > 0         # 1D dotted line preserved
    assert np.count_nonzero(b_clean[90:92, 10:250]) == 2 * 240   # solid wire intact
    assert float(np.median(g_clean[18:56, 18:70])) >= 250.0


def test_wire_tracer_recovers_faint_gray_wires_and_pins():
    """The soft-cost wire tracer natively bridges faint gray pin-to-wire, broken-wire, and pin-to-pin strokes."""
    h, w = 220, 220
    gray = np.full((h, w), 255, dtype=np.uint8)
    binary = np.zeros((h, w), dtype=np.uint8)

    # 1. Faint pin-to-wire bridge + solid wire at y=40 between R1 (p1 at 60,40) and R4 (p0 at 150,40)
    gray[39:42, 60:151] = 165
    gray[39:42, 85:151] = 20
    binary[39:42, 85:151] = 255

    # 2. Broken collinear wire at y=100 between R5 (p1 at 30,100) and R6 (p0 at 170,100) with faint gap (70..90)
    gray[99:102, 30:171] = 165
    gray[99:102, 30:71] = 20
    gray[99:102, 90:171] = 20
    binary[99:102, 30:71] = 255
    binary[99:102, 90:171] = 255

    # 3. Direct faint gray pin-to-pin wire at y=160 between R2 (p1 at 40,160) and R3 (p0 at 110,160)
    gray[159:162, 40:111] = 165

    els = [
        DetectedElement(
            id="R1", comp_type="res", bbox=(20, 30, 40, 20), cx=40.0, cy=40.0,
            ports=[{"name": "p1", "side": "R", "x": 60.0, "y": 40.0, "source": "vision"}],
        ),
        DetectedElement(
            id="R4", comp_type="res", bbox=(150, 30, 30, 20), cx=165.0, cy=40.0,
            ports=[{"name": "p0", "side": "L", "x": 150.0, "y": 40.0, "source": "vision"}],
        ),
        DetectedElement(
            id="R5", comp_type="res", bbox=(10, 90, 20, 20), cx=20.0, cy=100.0,
            ports=[{"name": "p1", "side": "R", "x": 30.0, "y": 100.0, "source": "vision"}],
        ),
        DetectedElement(
            id="R6", comp_type="res", bbox=(170, 90, 20, 20), cx=180.0, cy=100.0,
            ports=[{"name": "p0", "side": "L", "x": 170.0, "y": 100.0, "source": "vision"}],
        ),
        DetectedElement(
            id="R2", comp_type="res", bbox=(10, 150, 30, 20), cx=25.0, cy=160.0,
            ports=[{"name": "p1", "side": "R", "x": 40.0, "y": 160.0, "source": "vision"}],
        ),
        DetectedElement(
            id="R3", comp_type="res", bbox=(110, 150, 30, 20), cx=125.0, cy=160.0,
            ports=[{"name": "p0", "side": "L", "x": 110.0, "y": 160.0, "source": "vision"}],
        ),
    ]
    res = trace_pin_connectivity(
        binary,
        VectorGraph(width=w, height=h, avg_stroke_width=2.5),
        els,
        gray=gray,
        promote_boundary_ports=False,
    )
    epn = res.element_pin_nets
    assert epn["R1"].get("p1") is not None and epn["R1"].get("p1") == epn["R4"].get("p0")
    assert epn["R5"].get("p1") is not None and epn["R5"].get("p1") == epn["R6"].get("p0")
    assert epn["R2"].get("p1") is not None and epn["R2"].get("p1") == epn["R3"].get("p0")
    assert len({epn["R1"]["p1"], epn["R5"]["p1"], epn["R2"]["p1"]}) == 3


# ---------------------------------------------------------------------------
# 4. text_remover Pass-2 reading-axis overlap & 'H' capacitor guard
# ---------------------------------------------------------------------------


def test_text_remover_pass2_reading_axis_and_h_capacitor_guard():
    # Horizontal Pass-1 box '/16' at (0, 1204, 98, 1266)
    pass1 = [(0, 1204, 98, 1266)]
    # Disjoint capacitor box directly below it must NOT inherit overlaps_pass1
    assert _box_overlaps_any_pass1(0, 1268, 59, 1333, pass1) is False
    # Clipped remnant sitting beside it along the horizontal reading axis MUST match
    assert _box_overlaps_any_pass1(100, 1210, 126, 1260, pass1) is True

    # Vertical Pass-1 box: remnant below along vertical reading axis matches, side box does not
    pass1_v = [(200, 100, 240, 220)]
    assert _box_overlaps_any_pass1(204, 224, 236, 252, pass1_v) is True
    assert _box_overlaps_any_pass1(246, 120, 290, 180, pass1_v) is False

    # 'H' is capacitor-shaped and treated as ambiguous on unanchored Pass-2 boxes
    assert "H" in _AMBIGUOUS_SINGLE_CHARS
    cap_h = TextRemovalBox(
        x0=0, y0=1268, x1=59, y1=1333, raw_text="H", score=0.94, det_conf=0.34,
        source="pass2_yolo", overlaps_pass1=False,
    )
    ok, _ = should_erase_box(cap_h, 1840, 1820, OCRRecallConfig(), is_pass2=True)
    assert ok is False


def test_text_remover_colored_ink_whitening_is_hue_agnostic():
    # Faint blue-ink annotation halo (gray > faint_thr=232) must still be caught in
    # gray_erase_mask via hue-agnostic non_neutral_ink_mask (not only red R-max(G,B)!).
    h, w = 300, 400
    bgr = np.full((h, w, 3), 250, dtype=np.uint8)
    # Draw crisp dark glyph 'R1' plus a faint pale-blue halo (BGR=[255, 232, 195], gray=227..235)
    cv2.putText(bgr, "R1", (66, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 236, 195), 5)
    cv2.putText(bgr, "R1", (66, 124), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 70, 30), 2)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = (gray < 180).astype(np.uint8) * 255
    box = TextRemovalBox(
        x0=56, y0=94, x1=122, y1=132, raw_text="R1", score=0.95, det_conf=0.85,
        has_domain_token=True, domain_roles=("refdes",),
    )
    res = remove_text_from_schematic(binary, [box], gray=gray, bgr=bgr, stroke_w=2.0)
    assert int(np.count_nonzero(res.bin_erase_mask)) > 0
    assert int(np.count_nonzero(res.gray_erase_mask)) > 0


# ---------------------------------------------------------------------------
# 5. scale_params.json dead-key cleanup audit
# ---------------------------------------------------------------------------


def test_scale_params_dead_color_keys_pruned_and_live_keys_kept():
    data = json.loads(PARAMS_PATH.read_text())
    params = data["params"]
    pruned = {
        "color_hl_red_min_rg", "color_hl_red_min_r",
        "color_hl_pink_min_rb", "color_hl_pink_min_r", "color_hl_pink_min_g",
        "color_ic_min_rg", "color_ic_min_rb", "color_ic_min_r",
        "color_dot_min_rb", "color_dot_min_rg", "color_dot_min_gray",
        "color_txt_min_r_maxgb", "color_txt_min_r",
        "color_dcv_min_r_maxgb", "color_dcv_min_r",
        "color_pale_min_rb", "color_pale_min_r", "color_pale_min_g",
    }
    assert pruned.isdisjoint(params.keys())
    assert "color_dark_ink_max" in params
    assert "color_dcv_majority_frac" in params
    assert set(registry().specs.keys()) == set(params.keys())

    # Every non-alpha param must have at least one reader in backend/
    backend_root = Path(__file__).resolve().parents[1] / "backend"
    py_text = "\n".join(p.read_text(errors="ignore") for p in backend_root.rglob("*.py"))
    missing = [k for k in params if not k.startswith("alpha_") and k not in py_text]
    assert missing == [], f"Unused scale_params.json keys: {missing}"
