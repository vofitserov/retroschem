"""Unit & integration tests for Plan Section 3.5 Full-Sheet Global Wire Tracing & CAD Routing.

Verifies:
1. `layers.run_layered_decomposition(..., skip_layer4=True)` executes Layers 1-3 ONLY
   and skips per-tile Layer 4 wire tracing & Stage 5 labeling completely.
2. Global perception assembly shifts ALL coordinate fields (`bbox`, `ports`, `ic_pins`,
   `coil_taps`, `tri_vertices`, `body_ring`, `plus_mark`, `arrow_anchors`,
   `magnetic_group_id`) cleanly into global working coordinates and deduplicates
   cross-seam components, grounds, external ports, junctions, and crossings.
3. `tiled_layered.py` has ZERO imports from legacy `wire_mask`, `grid_layout`, or
   `pin_tracer`, and retires all obsolete per-tile wire-stitching helpers.
4. Multi-tile end-to-end `extract_tiled_layered(...)` traces wires ONCE globally across
   all tiles with ZERO cut ends (`cut_ends == 0`), connects cross-seam buses across a
   0-component corridor tile, preserves insulated dotless '+' crossings right on a tile
   seam, unifies grounds onto `"0"`, and preserves the full API response contract.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, List, Sequence

import cv2
import numpy as np

from types import SimpleNamespace
from backend.models import CVOptions
from backend.netlist import extract_topology
from backend.recognition import pipeline as rec_pipeline
from backend.recognition import report as rec_report
from backend.recognition import tiling as tiled_layered
from backend.recognition.core import (
    CoilInfo,
    Element,
    IcInfo,
    Pin,
    PipelineConfig,
    PolarityInfo,
    StageContext,
    TileFrame,
    TileSpec,
)
from backend.recognition.stages import s2_ocr, s3_components, s4_outlines, s6_layout, s7_values
from backend.recognition.ports.nn_ports import ExternalPort
from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint, VisionResult
from backend.vision_model.tiler import LargeSheetTilePlan, TileWindow

TILED_LAYERED_DIR = Path(__file__).resolve().parents[1] / "backend" / "recognition" / "tiling"


def test_tiled_layered_has_no_legacy_imports_or_obsolete_stitchers():
    """Verify merge safety with wire-phase-c-cleanup and complete removal of per-tile seam hacks."""
    py_files = sorted(TILED_LAYERED_DIR.glob("*.py"))
    assert py_files, f"Expected tiling package modules under {TILED_LAYERED_DIR}"
    imported_modules: List[str] = []
    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)
            elif isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)

    for forbidden in ("wire_mask", "grid_layout", "pin_tracer"):
        assert not any(forbidden in m for m in imported_modules), (
            f"backend/recognition/tiling/ must NOT import from legacy '{forbidden}': {imported_modules}"
        )

    retired_symbols = (
        "_clip_wire",
        "_clip_wire_excluding",
        "_SeamWireGuard",
        "_heal_dangling_tips",
        "_join_unmatched_cut_ends",
        "_merge_collinear_at_crossings",
        "_straighten_seam_jogs",
        "_enforce_connected_with_nets",
        "_enforce_connected",
        "_rebuild_clean_junctions",
    )
    for sym in retired_symbols:
        assert not hasattr(tiled_layered, sym), f"Obsolete per-tile seam helper '{sym}' still present!"


def test_perceive_tile_runs_perception_only_without_layer4_or_stage5(monkeypatch):
    """`perceive_tile` must run Stages 1-3 only and NEVER invoke `extract_line_layer` or `label_circuit_from_layers`."""
    called = {"layer4": 0, "stage5": 0}

    def _boom_l4(*args: Any, **kwargs: Any) -> Any:
        called["layer4"] += 1
        raise AssertionError("extract_line_layer must not be called during tile perception")

    def _boom_s5(*args: Any, **kwargs: Any) -> Any:
        called["stage5"] += 1
        raise AssertionError("label_circuit_from_layers must not be called during tile perception")

    monkeypatch.setattr(s6_layout, "extract_line_layer", _boom_l4)
    monkeypatch.setattr(s7_values, "label_circuit_from_layers", _boom_s5)

    gray = np.full((256, 256), 255, dtype=np.uint8)
    cv2.line(gray, (32, 128), (224, 128), 0, 3)
    binary = (gray < 128).astype(np.uint8) * 255
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cfg = PipelineConfig(enable_ocr=False, use_vision_model=False, wire_field_mode="off")
    ctx = StageContext(config=cfg)
    spec = TileSpec(
        idx=0,
        tile_id="t0",
        frame=TileFrame(tile_id="t0", x0=0, y0=0, w=256, h=256),
        core_px=(0, 0, 256, 256),
        seam_edges=(False, False, True, False),
    )
    tr = tiled_layered.perceive_tile(ctx, spec, bgr, is_tiled=True)
    assert called["layer4"] == 0
    assert called["stage5"] == 0
    assert tr.tile_id == "t0"

    # Diagnostic metadata & previews must still succeed gracefully when lines is None
    bg = s4_outlines.BackgroundLayer.from_scan(gray, binary, bgr=bgr)
    tl = s2_ocr.extract_text_layer(gray, binary, bgr=bgr, enable_ocr=False)
    cl = s3_components.extract_components_layer(bg, tl, use_vision_model=False, enable_local_ocr=False)
    decomp = SimpleNamespace(background=bg, text=tl, components=cl, lines=None, labeled_components=[], labels=[], notes=[], labeling_stats={})
    meta = rec_report.build_layered_decomposition_meta(decomp)
    assert meta["lines"]["wire_count"] == 0
    previews = rec_report.render_layer_previews(decomp)
    assert "layer_components" in previews and "layer_lines" in previews


def test_shift_element_and_cross_seam_dedup_helpers():
    """Verify shifting of EVERY pixel coordinate field and cross-seam deduplication across tiles."""
    el = Element(
        id="e1",
        comp_type="npn",
        bbox=(100, 200, 60, 60),
        cx=130.0,
        cy=230.0,
        rotation="R0",
        confidence=0.91,
        pins=[Pin(name="B", x=100.0, y=230.0, side="L")],
        ic=IcInfo(
            tri_vertices=[[100.0, 200.0], [100.0, 260.0], [160.0, 230.0]],
            ic_pins=[Pin(pin="1", x=100.0, y=210.0, port_x=96.0, port_y=210.0, side="L")],
        ),
        coil=CoilInfo(
            coil_taps=[{"name": "tap1", "x": 130.0, "y": 230.0, "side": "R"}],
            magnetic_group_id="M1",
        ),
        polarity=PolarityInfo(
            body_ring=[130.0, 230.0, 25.0, 0.92],
            plus_mark={"x": 105.0, "y": 195.0, "side": "T"},
            arrow_anchors=[[100, 200, 60, 60], [150.0, 205.0], [150.0, 255.0], [1024, 1024]],
        ),
        vector_evidence={"magnetic_group_id": "M1", "coil_taps": [{"name": "tap1", "x": 130.0, "y": 230.0}]},
    )

    shifted = tiled_layered._shift_element_to_global_work(
        el, tile_idx=4, dx_w=1000.0, dy_w=500.0, sc_w=1.0, W_work=4000, H_work=3000
    )
    assert shifted.id == "t4_e1"
    assert shifted.bbox == (1100, 700, 60, 60)
    assert (shifted.cx, shifted.cy) == (1130.0, 730.0)
    assert shifted.pins[0].x == 1100.0 and shifted.pins[0].y == 730.0
    assert shifted.polarity is not None
    assert shifted.polarity.body_ring == [1130.0, 730.0, 25.0, 0.92]
    assert shifted.ic is not None
    assert shifted.ic.tri_vertices == [[1100.0, 700.0], [1100.0, 760.0], [1160.0, 730.0]]
    assert shifted.ic.ic_pins is not None
    assert shifted.ic.ic_pins[0].x == 1100.0 and shifted.ic.ic_pins[0].port_x == 1096.0
    assert shifted.coil is not None
    assert shifted.coil.coil_taps is not None
    assert shifted.coil.coil_taps[0]["x"] == 1130.0 and shifted.coil.coil_taps[0]["y"] == 730.0
    assert shifted.polarity.plus_mark is not None
    assert shifted.polarity.plus_mark["x"] == 1105.0 and shifted.polarity.plus_mark["y"] == 695.0
    assert shifted.polarity.arrow_anchors is not None
    assert shifted.polarity.arrow_anchors[0] == [1100, 700, 60, 60]
    assert shifted.polarity.arrow_anchors[1] == [1150.0, 705.0]
    assert shifted.polarity.arrow_anchors[3] == [4000, 3000]
    assert shifted.coil.magnetic_group_id == "T4_M1"
    assert shifted.vector_evidence["magnetic_group_id"] == "T4_M1"

    # Cross-seam dedup prefers IC-tile / more pins / higher confidence across different tiles
    dup_low = Element(id="t0_ic", comp_type="ic", bbox=(500, 500, 120, 160), cx=560.0, cy=580.0, confidence=0.80)
    dup_ic = Element(
        id="t1_ic", comp_type="ic", bbox=(504, 502, 118, 158), cx=563.0, cy=581.0, confidence=0.78,
        ic=IcInfo(ic_pins=[Pin(pin="1", x=504.0, y=520.0)]),
    )
    kept_els = tiled_layered._dedupe_cross_seam_elements([dup_low, dup_ic], [0, 1], [False, True])
    assert len(kept_els) == 1 and kept_els[0].id == "t1_ic"

    # Ground, ExternalPort & junction dedup
    g0 = Element(id="t0_g", comp_type="gnd", bbox=(400, 400, 30, 24), cx=415.0, cy=412.0, confidence=0.75)
    g1 = Element(id="t1_g", comp_type="gnd", bbox=(404, 401, 30, 24), cx=419.0, cy=413.0, confidence=0.90)
    kept_g = tiled_layered._dedupe_cross_seam_grounds([g0, g1], [0, 1], [False, False])
    assert len(kept_g) == 1 and kept_g[0].id == "t1_g"

    ep0 = ExternalPort(x=200.0, y=300.0, pin_number=None, label_name="EXT_1", confidence=0.7)
    ep1 = ExternalPort(x=206.0, y=302.0, pin_number="12", label_name="PIN_12", confidence=0.85)
    kept_ep = tiled_layered._dedupe_external_ports([ep0, ep1], [0, 1], [False, False])
    assert len(kept_ep) == 1 and kept_ep[0].pin_number == "12"

    kept_j = tiled_layered._dedupe_xyc_points([(100.0, 200.0, 0.70), (103.0, 202.0, 0.92), (300.0, 200.0, 0.80)], radius=10.0)
    assert len(kept_j) == 2
    assert any(abs(x - 103.0) < 0.1 and abs(c - 0.92) < 1e-3 for x, _, c in kept_j)


def test_extract_tiled_layered_global_v2_end_to_end_zero_seams(monkeypatch):
    """End-to-end multi-tile `extract_tiled_layered` test on a 2560x1024 3-tile schematic:
      - Tile 0 [0..1024]:    R_left + left GND drop + signal wire exiting right across seam x=900
      - Tile 1 [768..1792]:  0-component corridor + R_top/R_bot crossing the horizontal signal bus
                             dotlessly right at x=1280, y=512!
      - Tile 2 [1536..2560]: R_right + right GND drop
    Verifies:
      - `extract_line_layer` is NEVER called per tile (0 calls)
      - `tiling_stats` reports `global_wire_tracing=True`, `cut_ends=0`, `cut_pairs_joined=0`,
        `unpaired_cut_ends=0`, `jog_wires=0`, `healed_tips=0`, `global_trace_s >= 0`, `global_route_s >= 0`
      - Cross-seam horizontal bus connects R_left <-> R_right through Tile 1 with zero seam breaks
      - Dotless '+' crossing at (1280, 512) stays strictly insulated from the horizontal bus
      - Both ground drops unify onto global net `'0'`
      - Full API response contract (`schematic`, `meta`, `ocr_tokens`, `previews`, `vector_summary`, `vector_svg`)
    """
    H, W = 1024, 2560
    img = np.full((H, W, 3), 255, dtype=np.uint8)

    # Horizontal signal bus spanning ALL 3 tiles from R_left (right pin x=360) to R_right (left pin x=2200) at y=512
    cv2.line(img, (360, 512), (2200, 512), (0, 0, 0), 3)
    # R_left body inside bbox [280..360, 498..526] + left lead down to GND at (180, 720)
    cv2.rectangle(img, (286, 503), (354, 521), (0, 0, 0), 2)
    cv2.line(img, (280, 512), (286, 512), (0, 0, 0), 3)
    cv2.line(img, (354, 512), (360, 512), (0, 0, 0), 3)
    cv2.line(img, (280, 512), (180, 512), (0, 0, 0), 3)
    cv2.line(img, (180, 512), (180, 720), (0, 0, 0), 3)
    # R_right body inside bbox [2200..2280, 498..526] + right lead down to GND at (2380, 720)
    cv2.rectangle(img, (2206, 503), (2274, 521), (0, 0, 0), 2)
    cv2.line(img, (2200, 512), (2206, 512), (0, 0, 0), 3)
    cv2.line(img, (2274, 512), (2280, 512), (0, 0, 0), 3)
    cv2.line(img, (2280, 512), (2380, 512), (0, 0, 0), 3)
    cv2.line(img, (2380, 512), (2380, 720), (0, 0, 0), 3)
    # Two ground symbols
    for gx in (180, 2380):
        cv2.line(img, (gx - 20, 720), (gx + 20, 720), (0, 0, 0), 3)
        cv2.line(img, (gx - 12, 729), (gx + 12, 729), (0, 0, 0), 3)
        cv2.line(img, (gx - 5, 738), (gx + 5, 738), (0, 0, 0), 3)
    # Vertical branch crossing the horizontal bus dotlessly at (1280, 512):
    # R_top inside [1266..1294, 200..280], R_bot inside [1266..1294, 744..824], vertical wire y=280..744
    cv2.rectangle(img, (1271, 206), (1289, 274), (0, 0, 0), 2)
    cv2.line(img, (1280, 200), (1280, 206), (0, 0, 0), 3)
    cv2.line(img, (1280, 274), (1280, 280), (0, 0, 0), 3)
    cv2.rectangle(img, (1271, 750), (1289, 818), (0, 0, 0), 2)
    cv2.line(img, (1280, 744), (1280, 750), (0, 0, 0), 3)
    cv2.line(img, (1280, 818), (1280, 824), (0, 0, 0), 3)
    cv2.line(img, (1280, 280), (1280, 744), (0, 0, 0), 3)
    cv2.line(img, (1280, 120), (1280, 200), (0, 0, 0), 3)
    cv2.line(img, (1280, 824), (1280, 900), (0, 0, 0), 3)

    # Known global component boxes in image coords (used by deterministic mock detector per tile crop)
    global_dets = [
        ("res", (280, 498, 80, 28), "R90", [(280.0, 512.0), (360.0, 512.0)]),
        ("res", (2200, 498, 80, 28), "R90", [(2200.0, 512.0), (2280.0, 512.0)]),
        ("res", (1266, 200, 28, 80), "R0", [(1280.0, 200.0), (1280.0, 280.0)]),
        ("res", (1266, 744, 28, 80), "R0", [(1280.0, 744.0), (1280.0, 824.0)]),
        ("gnd", (160, 718, 40, 24), "R0", [(180.0, 720.0)]),
        ("gnd", (2360, 718, 40, 24), "R0", [(2380.0, 720.0)]),
    ]

    # Deterministic 3-tile plan matching the 2560x1024 synthetic sheet
    windows = [
        TileWindow("tile_r00_c00", 0, 0, 0, 0, 1024, 1024, 0, 0, 896, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c01", 0, 1, 768, 0, 1792, 1024, 896, 0, 1664, 1024, 0.08, 0.10, True),
        TileWindow("tile_r00_c02", 0, 2, 1536, 0, 2560, 1024, 1664, 0, 2560, 1024, 0.08, 0.10, True),
    ]
    fixed_plan = LargeSheetTilePlan(
        img_width=W, img_height=H, estimated_symbol_px=76.0, tile_size=1024, overlap=0.25,
        rows=1, cols=3, windows=windows, active_count=3, skipped_count=0,
    )

    # Identify each crop's global origin by matching its pixels against `img` (exact and thread-safe)
    def _dets_for_crop(crop_x0: int, crop_y0: int, cw: int, ch: int) -> VisionResult:
        dets: List[VisionDetection] = []
        for ctype, (bx, by, bw, bh), rot, kps in global_dets:
            lx, ly = bx - crop_x0, by - crop_y0
            if 4 <= lx and 4 <= ly and (lx + bw) <= (cw - 4) and (ly + bh) <= (ch - 4):
                dets.append(
                    VisionDetection(
                        class_id=CLASS_TO_ID[ctype],
                        comp_type=ctype,
                        confidence=0.95,
                        bbox=(lx, ly, bw, bh),
                        cx=lx + 0.5 * bw,
                        cy=ly + 0.5 * bh,
                        rotation=rot,
                        keypoints=[VisionKeypoint(f"p{i}", kx - crop_x0, ky - crop_y0, 0.98) for i, (kx, ky) in enumerate(kps)],
                    )
                )
        return VisionResult(detections=dets, image_width=cw, image_height=ch, model_name="mock_global")

    # Map tile crop x0 by matching the crop's content against the 3 known tile windows
    tile_x0_by_bytes = {}
    for w_win in windows:
        crop_g = cv2.cvtColor(img[w_win.y0 : w_win.y1, w_win.x0 : w_win.x1], cv2.COLOR_BGR2GRAY)
        tile_x0_by_bytes[int(np.sum(crop_g[:, :128]))] = w_win.x0

    class _MockDetector:
        is_available = True
        model_name = "mock_global"
        conf_threshold = 0.25
        tile_trigger_px = 1100
        cross_class_iou_threshold = 0.72

        def detect(self, arr: np.ndarray, **kwargs: Any) -> VisionResult:
            ch, cw = arr.shape[:2]
            g = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            # Match to the nearest tile window by ink signature
            best_x0 = min(
                (w_win.x0 for w_win in windows),
                key=lambda x0: float(np.mean(np.abs(g.astype(np.float32) - cv2.cvtColor(img[:, x0 : x0 + cw], cv2.COLOR_BGR2GRAY).astype(np.float32)))),
            )
            return _dets_for_crop(best_x0, 0, cw, ch)

        def detect_batch(self, crops: Sequence[np.ndarray], **kwargs: Any) -> List[VisionResult]:
            return [self.detect(c) for c in crops]

    mock_det = _MockDetector()

    import backend.vision_model.detector as det_mod
    import backend.vision_model.tiler as tiler_mod

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: mock_det)
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(tiler_mod, "detect_non_circuit_blocks", lambda *a, **kw: [])
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")  # Deterministic analytical test on synthetic clean lines

    # Assert per-tile Layer 4 is NEVER called!
    l4_calls = {"n": 0}

    def _forbid_layer4(*args: Any, **kwargs: Any) -> Any:
        l4_calls["n"] += 1
        raise AssertionError("Per-tile extract_line_layer MUST NOT be called in global tiled pipeline!")

    monkeypatch.setattr(s6_layout, "extract_line_layer", _forbid_layer4)

    res = rec_pipeline.recognize_sheet_bgr(
        bgr=img,
        img_meta={"orig_width": W, "orig_height": H},
        filename="synthetic_3tile_global.png",
        options=CVOptions(enable_ocr=False, use_vision_model=True),
        force_tiled=True,
        max_workers=1,
        get_detector_fn=lambda: mock_det,
    )

    assert l4_calls["n"] == 0, f"extract_line_layer was called {l4_calls['n']} times!"

    # 1. API contract & tiling_stats checks
    for attr in ("schematic", "meta", "ocr_tokens", "previews", "vector_summary", "vector_svg"):
        assert hasattr(res, attr)
    meta = res.meta
    tstats = meta["tiling_stats"]
    assert tstats["global_wire_tracing"] is True
    assert tstats["cut_ends"] == 0
    assert tstats["cut_pairs_joined"] == 0
    assert tstats["raw_unpaired_cut_ends"] == 0
    assert tstats["unpaired_cut_ends"] == 0
    assert tstats["jog_wires"] == 0
    assert tstats["healed_tips"] == 0
    assert tstats["global_trace_s"] >= 0.0
    assert tstats["global_route_s"] >= 0.0
    assert meta["layers"]["architecture"] == "5_stage_layered_global"
    assert res.vector_svg.startswith("<svg ")

    # 2. Electrical topology verification across ALL 3 tiles (zero tile seams!)
    sch = res.schematic
    topo = extract_topology(sch)
    resistors = [c for c in sch.components if c.type == "res"]
    assert len(resistors) == 4, f"Expected 4 resistors across 3 tiles, got {len(resistors)}"

    def _comp_near(tx: float, ty: float):
        return min(
            resistors,
            key=lambda c: (c.source_bbox[0] + 0.5 * c.source_bbox[2] - tx) ** 2
            + (c.source_bbox[1] + 0.5 * c.source_bbox[3] - ty) ** 2,
        )

    c_left = _comp_near(320, 512)
    c_right = _comp_near(2240, 512)
    c_top = _comp_near(1280, 240)
    c_bot = _comp_near(1280, 784)

    n_left = set(topo.component_pin_nets.get(c_left.id, {}).values())
    n_right = set(topo.component_pin_nets.get(c_right.id, {}).values())
    n_top = set(topo.component_pin_nets.get(c_top.id, {}).values())
    n_bot = set(topo.component_pin_nets.get(c_bot.id, {}).values())

    shared_h = (n_left & n_right) - {"0"}
    shared_v = (n_top & n_bot) - {"0"}
    assert shared_h, f"Cross-seam horizontal bus failed to connect R_left <-> R_right: {n_left} vs {n_right}"
    assert shared_v, f"Vertical branch failed to connect R_top <-> R_bot: {n_top} vs {n_bot}"
    assert shared_h.isdisjoint(shared_v), f"Insulated dotless '+' crossing shorted H & V buses: {shared_h} vs {shared_v}"
    assert "0" in n_left and "0" in n_right, f"Expected unified ground net '0' on both outer pins: {n_left}, {n_right}"


def test_sheet_assembly_inputs_dataclass_replaces_20_param_signature():
    """`stitch._assemble_multi_tile_sheet_state` accepts a single frozen `SheetAssemblyInputs` dataclass."""
    import dataclasses
    import inspect
    from backend.recognition.tiling import stitch as stitch_mod

    assert dataclasses.is_dataclass(stitch_mod.SheetAssemblyInputs)
    assert stitch_mod.SheetAssemblyInputs.__dataclass_params__.frozen is True
    sig = inspect.signature(stitch_mod._assemble_multi_tile_sheet_state)
    assert list(sig.parameters) == ["inputs"]
