"""
End-to-end verification suite for the hybrid YOLOv11n-pose ONNX vision model,
vision+vector+OCR fusion, deterministic crossing-aware wire graph tracer, and
the 12-tile Pioneer SX-550 hi-res Gemini ground-truth benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import extract_schematic_from_gif
from backend.models import CVOptions
from backend.netlist import extract_topology
from backend.vector_decomp.graph_tracer import trace_pin_connectivity
from backend.vector_decomp.schema import (
    AnnotatedTextToken,
    DetectedElement,
    VecJunction,
    VecSegment,
    VectorGraph,
)
from backend.vision_model import (
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    COMPONENT_CLASS_NAMES,
    DEFAULT_WEIGHTS_PATH,
    VisionCrossing,
    VisionDetection,
    VisionDetector,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
    fuse_vision_and_vector,
    get_detector,
)
from tests.tile_benchmark.gemini_oracle import extract_ground_truth_with_gemini
from tests.tile_benchmark.validator import validate_tile_against_oracle

BENCH_DIR = Path(__file__).resolve().parent / "tile_benchmark"
HIRES_MANIFEST = BENCH_DIR / "tiles_sx550_hires" / "manifest.json"
HIRES_CACHE = BENCH_DIR / "oracle_cache_hires"


def test_onnx_model_exists_is_lightweight_and_runs_offline():
    """Verify ONNX weights exist, are lightweight (<= 9 MB), and run offline in onnxruntime."""
    assert DEFAULT_WEIGHTS_PATH.is_file(), f"Missing ONNX weights at {DEFAULT_WEIGHTS_PATH}"
    size_mb = DEFAULT_WEIGHTS_PATH.stat().st_size / (1024.0 * 1024.0)
    assert 1.0 <= size_mb <= 9.5, f"Expected lightweight ONNX (~5-8 MB), got {size_mb:.2f} MB"

    detector = get_detector()
    assert isinstance(detector, VisionDetector)
    assert detector.is_available is True

    tile_path = BENCH_DIR / "tiles_sx550_hires" / "tile_01_mic_preamp.png"
    assert tile_path.is_file()
    img = cv2.imread(str(tile_path), cv2.IMREAD_COLOR)
    assert img is not None

    vres = detector.detect(img)
    assert vres is not None
    assert vres.model_name == DEFAULT_WEIGHTS_PATH.name
    assert vres.inference_ms > 0.0 and vres.inference_ms < 2000.0
    assert len(vres.detections) >= 10
    assert len(vres.junctions) >= 5
    assert len(vres.crossings) >= 1

    # Verify every component detection has valid class, bbox, rotation, and pin keypoints
    valid_types = set(COMPONENT_CLASS_NAMES)
    for det in vres.detections:
        assert det.comp_type in valid_types
        bx, by, bw, bh = det.bbox
        assert bw >= 2 and bh >= 2
        assert det.rotation in ("R0", "R90", "R180", "R270")
        assert len(det.keypoints) <= CLASS_PIN_COUNT[det.comp_type]
        ports = det.to_ports(min_conf=0.20)
        if ports:
            for p in ports:
                assert p["source"] == "vision"
                assert p["side"] in ("L", "R", "T", "B")


def test_vision_fusion_enrichment_reconciliation_and_fallback():
    """Verify hybrid fusion preserves YOLO keypoints, vector metadata, OCR ratings, and clean fallback."""
    vg = VectorGraph(
        width=640,
        height=640,
        junctions=[
            VecJunction(x=100.0, y=100.0, degree=4, has_dot=True, kind="dot"),
            VecJunction(x=250.0, y=250.0, degree=3, has_dot=False, kind="tee"),
        ],
    )
    mag = [
        DetectedElement(
            id="mag_1",
            comp_type="transformer",
            bbox=(180, 180, 90, 100),
            cx=225.0,
            cy=230.0,
            confidence=0.92,
            vector_evidence={"winding_count": 2, "core_type": "iron", "core_bar_count": 2},
            annotations={"winding_count": 2, "core_type": "iron"},
        )
    ]
    vec = [
        DetectedElement(
            id="vec_1",
            comp_type="npn",
            bbox=(340, 340, 56, 56),
            cx=368.0,
            cy=368.0,
            confidence=0.93,
            vector_evidence={"circled": True, "circle_radius": 28.0, "diagonal_leg_count": 2, "port_count": 3},
        ),
        DetectedElement(
            id="vec_ic",
            comp_type="ic",
            bbox=(460, 80, 110, 60),
            cx=515.0,
            cy=110.0,
            confidence=0.91,
            vector_evidence={"pin_count": 14},
            annotations={"pin_count": 14},
        ),
    ]
    ocr_tokens = [
        AnnotatedTextToken(
            text="2SA726", raw_text="2SA726", cx=415.0, cy=368.0, bbox=(400, 360, 48, 16),
            score=0.94, role="part_number", comp_hint="pnp",
        ),
        AnnotatedTextToken(
            text="10u", raw_text="10/25", cx=150.0, cy=125.0, bbox=(138, 118, 36, 16),
            score=0.91, role="value", comp_hint="polcap", parsed_value=1e-5,
        ),
        AnnotatedTextToken(
            text="HA1137", raw_text="HA1137", cx=515.0, cy=110.0, bbox=(490, 102, 50, 16),
            score=0.90, role="part_number", comp_hint="ic",
        ),
        AnnotatedTextToken(
            text="2SC945A", raw_text="2SC945A", cx=100.0, cy=480.0, bbox=(60, 465, 80, 30),
            score=0.88, role="part_number", comp_hint="npn",
        ),
    ]

    # 1. Pure-vector fallback when vision_res is None
    fb = fuse_vision_and_vector(None, vg, mag, vec, ocr_tokens)
    assert fb.vision_active is False
    assert len(fb.elements) == 3
    assert len(fb.junctions) == 2
    assert fb.crossings == []

    # 2. Hybrid fusion with VisionResult
    vres = VisionResult(
        detections=[
            VisionDetection(
                class_id=4, comp_type="transformer", bbox=(178, 178, 94, 104), cx=225.0, cy=230.0,
                confidence=0.91, rotation="R0",
                keypoints=[
                    VisionKeypoint("pri1", 180.0, 195.0, 0.99),
                    VisionKeypoint("pri2", 180.0, 265.0, 0.99),
                    VisionKeypoint("sec1", 270.0, 195.0, 0.98),
                    VisionKeypoint("sec2", 270.0, 265.0, 0.98),
                ],
            ),
            VisionDetection(
                class_id=8, comp_type="npn", bbox=(338, 338, 60, 60), cx=368.0, cy=368.0,
                confidence=0.86, rotation="R0",
                keypoints=[
                    VisionKeypoint("B", 338.0, 368.0, 0.99),
                    VisionKeypoint("C", 386.0, 340.0, 0.99),
                    VisionKeypoint("E", 386.0, 396.0, 0.99),
                ],
            ),
            # Compact Pioneer polcap misread as diode by vision -> OCR '10/25' reconciles to polcap!
            VisionDetection(
                class_id=6, comp_type="diode", bbox=(102, 108, 32, 34), cx=118.0, cy=125.0,
                confidence=0.68, rotation="R0",
                keypoints=[
                    VisionKeypoint("anode", 118.0, 108.0, 0.97),
                    VisionKeypoint("cathode", 118.0, 142.0, 0.97),
                ],
            ),
            # Vision-only `ind` text-ghost fired directly on bold '2SC945A' label -> suppressed!
            VisionDetection(
                class_id=3, comp_type="ind", bbox=(65, 466, 70, 28), cx=100.0, cy=480.0,
                confidence=0.75, rotation="R90",
                keypoints=[VisionKeypoint("p0", 65.0, 480.0, 0.9), VisionKeypoint("p1", 135.0, 480.0, 0.9)],
            ),
        ],
        junctions=[VisionJunction(x=101.0, y=99.0, confidence=0.93)],
        crossings=[VisionCrossing(x=310.0, y=200.0, confidence=0.95)],
        model_name="yolov11n_pose_circuit.onnx",
        inference_ms=15.0,
    )

    fused = fuse_vision_and_vector(vres, vg, mag, vec, ocr_tokens)
    assert fused.vision_active is True
    assert fused.stats["text_ghosts_suppressed"] == 1

    by_type = {e.comp_type: e for e in fused.elements}
    # No ghost inductor kept, no duplicate vector transformer/transistor emitted
    assert "ind" not in by_type
    assert len(fused.elements) == 4  # transformer, pnp, polcap, fallback DIP ic

    # Transformer enriched with iron core & 2 windings + carries exact 4 YOLO pose pins
    tx = by_type["transformer"]
    assert tx.annotations.get("core_type") == "iron"
    assert tx.annotations.get("winding_count") == 2
    assert len(tx.ports) == 4
    assert all(p["source"] == "vision" for p in tx.ports)

    # Transistor reconciled npn -> pnp via 2SA726 + keeps circled=True + 3 exact YOLO B/C/E pins
    q = by_type["pnp"]
    assert q.part_number == "2SA726"
    assert q.annotations.get("circled") is True
    assert {p["name"] for p in q.ports} == {"B", "C", "E"}

    # Pioneer '10/25' reconciled diode -> polcap with SPICE value 10u
    pc = by_type["polcap"]
    assert pc.value == "10u"

    # Unmatched multi-pin DIP IC preserved via vector fallback and annotated HA1137
    ic = by_type["ic"]
    assert ic.part_number == "HA1137"
    assert ic.annotations.get("pin_count") == 14

    # Unified junctions & crossings stay conflict-free
    assert len(fused.junctions) == 2
    assert len(fused.crossings) == 1


def test_deterministic_graph_tracer_crossing_vs_junction_isolation():
    """Verify deterministic graph_tracer keeps dotless '+' crossings insulated and connects solid-dot junctions."""
    def _build_scene(with_dot: bool):
        # 240x240 binary canvas: horizontal wire (y=120, x=20..220) crosses vertical wire (x=120, y=20..220)
        # Four resistors attached cleanly to the 4 outer ends: Left, Right, Top, Bottom.
        canvas = np.zeros((240, 240), dtype=np.uint8)
        cv2.line(canvas, (40, 120), (200, 120), 255, 2)
        cv2.line(canvas, (120, 40), (120, 200), 255, 2)
        if with_dot:
            cv2.circle(canvas, (120, 120), 6, 255, -1)

        # Draw small resistor stub boxes at each end so component bodies exist cleanly
        cv2.rectangle(canvas, (16, 112), (40, 128), 255, 2)   # Left R1
        cv2.rectangle(canvas, (200, 112), (224, 128), 255, 2) # Right R2
        cv2.rectangle(canvas, (112, 16), (128, 40), 255, 2)   # Top R3
        cv2.rectangle(canvas, (112, 200), (128, 224), 255, 2) # Bottom R4

        elements = [
            DetectedElement(
                id="R1", comp_type="res", bbox=(16, 112, 24, 16), cx=28.0, cy=120.0, rotation="R90",
                ports=[{"name": "p0", "x": 16.0, "y": 120.0, "side": "L", "source": "vision"},
                       {"name": "p1", "x": 40.0, "y": 120.0, "side": "R", "source": "vision"}],
            ),
            DetectedElement(
                id="R2", comp_type="res", bbox=(200, 112, 24, 16), cx=212.0, cy=120.0, rotation="R90",
                ports=[{"name": "p0", "x": 200.0, "y": 120.0, "side": "L", "source": "vision"},
                       {"name": "p1", "x": 224.0, "y": 120.0, "side": "R", "source": "vision"}],
            ),
            DetectedElement(
                id="R3", comp_type="res", bbox=(112, 16, 16, 24), cx=120.0, cy=28.0, rotation="R0",
                ports=[{"name": "p0", "x": 120.0, "y": 16.0, "side": "T", "source": "vision"},
                       {"name": "p1", "x": 120.0, "y": 40.0, "side": "B", "source": "vision"}],
            ),
            DetectedElement(
                id="R4", comp_type="res", bbox=(112, 200, 16, 24), cx=120.0, cy=212.0, rotation="R0",
                ports=[{"name": "p0", "x": 120.0, "y": 200.0, "side": "T", "source": "vision"},
                       {"name": "p1", "x": 120.0, "y": 224.0, "side": "B", "source": "vision"}],
            ),
        ]
        vg = VectorGraph(
            width=240,
            height=240,
            wire_segments=[
                VecSegment(0, 40.0, 120.0, 200.0, 120.0, 160.0, 0.0, 2.0, "H", "wire"),
                VecSegment(1, 120.0, 40.0, 120.0, 200.0, 160.0, 90.0, 2.0, "V", "wire"),
            ],
            junctions=[VecJunction(120.0, 120.0, 4, has_dot=True, kind="dot")] if with_dot else [],
            avg_stroke_width=2.0,
        )
        return canvas, vg, elements

    # Case 1: Insulated 4-way '+' crossing -> R1--R2 connected, R3--R4 connected, H != V!
    c_cross, vg_cross, els_cross = _build_scene(with_dot=False)
    tr_cross = trace_pin_connectivity(
        c_cross, vg_cross, els_cross, yolo_crossings=[(120.0, 120.0, 0.95)]
    )
    r1_nets = set(tr_cross.element_pin_nets["R1"].values())
    r2_nets = set(tr_cross.element_pin_nets["R2"].values())
    r3_nets = set(tr_cross.element_pin_nets["R3"].values())
    r4_nets = set(tr_cross.element_pin_nets["R4"].values())
    assert r1_nets & r2_nets, f"Horizontal crossing arms R1--R2 disconnected: {tr_cross.element_pin_nets}"
    assert r3_nets & r4_nets, f"Vertical crossing arms R3--R4 disconnected: {tr_cross.element_pin_nets}"
    assert not (r1_nets & r3_nets), f"Insulated crossing falsely shorted H & V: {tr_cross.element_pin_nets}"
    assert len(tr_cross.traced_crossings) >= 1

    # Case 2: Solid-dot 4-way junction -> ALL 4 arms R1, R2, R3, R4 share ONE net!
    c_junc, vg_junc, els_junc = _build_scene(with_dot=True)
    tr_junc = trace_pin_connectivity(
        c_junc, vg_junc, els_junc, yolo_junctions=[(120.0, 120.0, 0.95)]
    )
    j_r1 = set(tr_junc.element_pin_nets["R1"].values())
    j_r2 = set(tr_junc.element_pin_nets["R2"].values())
    j_r3 = set(tr_junc.element_pin_nets["R3"].values())
    j_r4 = set(tr_junc.element_pin_nets["R4"].values())
    assert j_r1 & j_r2 & j_r3 & j_r4, f"Solid-dot 4-way junction did not unify all 4 arms: {tr_junc.element_pin_nets}"
    assert len(tr_junc.traced_junctions) >= 1


def test_cv_pipeline_vision_metadata_and_toggle():
    """Verify cv_pipeline exposes vision metadata and supports toggling use_vision_model cleanly."""
    tile_path = BENCH_DIR / "tiles_sx550_hires" / "tile_01_mic_preamp.png"
    raw = tile_path.read_bytes()

    res_on = extract_schematic_from_gif(raw, tile_path.name, CVOptions(use_vision_model=True))
    assert res_on["meta"]["vision_model_active"] is True
    assert res_on["meta"]["vision_model_name"] == DEFAULT_WEIGHTS_PATH.name
    assert res_on["meta"]["vision_detections"] >= 10
    assert res_on["meta"]["vision_junctions"] >= 5
    assert res_on["previews"]["detections"].startswith("data:image/png;base64,")
    assert len(res_on["schematic"].components) >= 12
    assert extract_topology(res_on["schematic"]).nets

    res_off = extract_schematic_from_gif(raw, tile_path.name, CVOptions(use_vision_model=False))
    assert res_off["meta"]["vision_model_active"] is False
    assert res_off["meta"]["vision_detections"] == 0
    assert len(res_off["schematic"].components) >= 10


@pytest.mark.skipif(not HIRES_MANIFEST.is_file(), reason="SX-550 hi-res benchmark manifest not present")
def test_pioneer_sx550_12_tile_gemini_benchmark_high_accuracy():
    """End-to-end 12-tile Pioneer SX-550 hi-res benchmark vs cached Gemini ground truth."""
    manifest = json.loads(HIRES_MANIFEST.read_text(encoding="utf-8"))
    assert len(manifest) == 12

    reports = []
    repo_root = Path(__file__).resolve().parents[1]
    for entry in manifest:
        tid = entry["tile_id"]
        raw_p = Path(entry["image_path"])
        img_path = raw_p if raw_p.is_absolute() else (repo_root / raw_p)
        cache_file = HIRES_CACHE / f"{tid}.json"
        assert cache_file.is_file(), f"Missing cached Gemini ground truth: {cache_file}"
        gt = extract_ground_truth_with_gemini(img_path, cache_path=cache_file)
        reports.append(validate_tile_against_oracle(tid, img_path, gt))

    tot_m = sum(r.matched_elements for r in reports)
    tot_o = sum(r.oracle_complete_elements for r in reports)
    tot_e = sum(r.extracted_interior_elements for r in reports)
    tot_cm = sum(r.matched_connection_pairs for r in reports)
    tot_co = sum(r.oracle_connection_pairs for r in reports)
    tot_ce = sum(r.extracted_connection_pairs for r in reports)

    micro_ep = tot_m / max(1, tot_e)
    micro_er = tot_m / max(1, tot_o)
    micro_ef1 = 2 * micro_ep * micro_er / max(1e-9, micro_ep + micro_er)
    micro_cp = tot_cm / max(1, tot_ce)
    micro_cr = tot_cm / max(1, tot_co)
    micro_cf1 = 2 * micro_cp * micro_cr / max(1e-9, micro_cp + micro_cr)

    macro_ef1 = sum(r.element_f1 for r in reports) / len(reports)
    macro_cf1 = sum(r.connection_f1 for r in reports) / len(reports)

    assert micro_ef1 >= 0.95, f"Micro Element F1 dropped below 0.95: {micro_ef1:.3f}"
    assert macro_ef1 >= 0.95, f"Macro Element F1 dropped below 0.95: {macro_ef1:.3f}"
    assert micro_cf1 >= 0.95, f"Micro Connection F1 dropped below 0.95: {micro_cf1:.3f}"
    assert macro_cf1 >= 0.95, f"Macro Connection F1 dropped below 0.95: {macro_cf1:.3f}"
