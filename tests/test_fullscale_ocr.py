"""
Focused unit & integration verification tests for Issue 1:
1. Zero downscaling in `_preprocess_vintage_image`, `extract_local_ocr_for_elements`,
   and inside our 100% RapidOCR-free native ONNX `SchematicOCREngine` (`YoloTextDetector`).
2. Vintage semiconductor/IC/diode OCR repair (`25C`->`2SC`, `IS2473`->`1S2473`, `ERCO1-02`->`ERC01-02`,
   `DeW06A`->`W06A`, `SA725`->`2SA725`, `25AB16`->`2SA816`), detached `x2`/`x4` merging,
   noisy subscript RefDes pair recovery, and garbage RefDes guards (`J0Q`, `Q6V`, `C24/50`, `2SC13`).
3. Global optimal Hungarian callout-legend & dual-package (`2SA798`) assignment without greedy stealing.
4. Full-sheet `9527x6806` Pioneer SX-550 (`pioneer_sx550.png`) zero-downscale & part-number accuracy gate.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import _preprocess_vintage_image, extract_schematic_from_gif
from backend.models import CVOptions
from backend.vector_decomp.ocr_annotator import (
    _get_ocr_engine,
    _get_ocr_worker_engines,
    _link_stacked_multi_refdes,
    _pad_crop_for_native_ocr,
    _repair_noisy_refdes_pair,
    annotate_large_sheet_elements,
    classify_text_token,
    extract_local_ocr_for_elements,
    parse_shared_legend,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vector_decomp.schematic_ocr_engine import SchematicOCREngine, YoloTextDetector

FULL_SX550_PATH = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"


def test_preprocess_vintage_image_never_downscales_large_schematics():
    """Verify `_preprocess_vintage_image` keeps full native resolution (>= 1.0x) on images > 2200px."""
    bgr = np.full((2400, 3200, 3), 255, dtype=np.uint8)
    cv2.line(bgr, (200, 1200), (3000, 1200), (0, 0, 0), 3)
    cv2.rectangle(bgr, (1400, 1140), (1600, 1260), (0, 0, 0), 3)

    gray, binary, resize_scale, _, _ = _preprocess_vintage_image(bgr, CVOptions(auto_deskew=False))
    assert resize_scale >= 1.0, f"Expected zero downscaling (>=1.0), got scale={resize_scale}"
    assert gray.shape == (2400, 3200)
    assert binary.shape == (2400, 3200)


def test_schematic_ocr_engine_and_local_crops_never_downscale():
    """
    Verify our 100% RapidOCR-free native ONNX `SchematicOCREngine` (`YoloTextDetector`)
    enforces `no_downscale is True` and that `_pad_crop_for_native_ocr` +
    `extract_local_ocr_for_elements` NEVER downscale crops (even on non-multiple-of-32
    dims or giant 1200+ DPI med_span > 140px).
    """
    assert SchematicOCREngine.no_downscale is True
    eng = _get_ocr_engine()
    assert isinstance(eng, SchematicOCREngine)
    assert eng.no_downscale is True
    assert isinstance(eng.detector, YoloTextDetector)
    assert eng.detector.no_downscale is True

    for eng_w in _get_ocr_worker_engines(2):
        assert isinstance(eng_w, SchematicOCREngine)
        assert eng_w.no_downscale is True
        assert eng_w.detector.no_downscale is True

    # Check `_pad_crop_for_native_ocr` never downscales across tricky non-multiple-of-32 dimensions
    test_shapes = [
        (1220, 1220),
        (1022, 784),
        (778, 1003),
        (900, 1500),
        (750, 735),
        (207, 402),
        (48, 48),
        (1800, 2400),
    ]
    for h, w in test_shapes:
        dummy = np.full((h, w, 3), 255, dtype=np.uint8)
        padded = _pad_crop_for_native_ocr(dummy, min_side=64)
        ph, pw = padded.shape[:2]
        assert ph >= max(64, h) and pw >= max(64, w), (
            f"Native OCR padding shrunk ({h}x{w}) -> ({ph}x{pw})"
        )
        assert ph % 32 == 0 and pw % 32 == 0

    # Spy on `SchematicOCREngine.detect_boxes` & `YoloTextDetector.detect` during
    # `extract_local_ocr_for_elements` on a giant-DPI sheet (med_span=180 > 140)
    canvas = np.full((1500, 1900), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (300, 400), (480, 480), 0, 3)
    cv2.rectangle(canvas, (700, 400), (880, 480), 0, 3)
    cv2.rectangle(canvas, (1100, 400), (1280, 480), 0, 3)
    cv2.putText(canvas, "2SC1312", (310, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)
    cv2.putText(canvas, "ERC01-02", (710, 370), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2, cv2.LINE_AA)

    elements = [
        DetectedElement(id="e1", comp_type="npn", bbox=(300, 400, 180, 180), cx=390.0, cy=490.0, confidence=0.95),
        DetectedElement(id="e2", comp_type="diode", bbox=(700, 400, 180, 180), cx=790.0, cy=490.0, confidence=0.95),
        DetectedElement(id="e3", comp_type="res", bbox=(1100, 400, 180, 80), cx=1190.0, cy=440.0, confidence=0.95),
    ]

    detect_boxes_shapes: List[Tuple[int, int]] = []
    yolo_detect_shapes: List[Tuple[int, int]] = []
    workers = _get_ocr_worker_engines(2)
    originals = []
    for w_eng in workers:
        orig_db = w_eng.detect_boxes
        orig_yd = w_eng.detector.detect
        originals.append((w_eng, orig_db, orig_yd))

        def _make_db_spy(fn):
            def _spy(img, *args, **kwargs):
                detect_boxes_shapes.append((int(img.shape[0]), int(img.shape[1])))
                return fn(img, *args, **kwargs)
            return _spy

        def _make_yd_spy(fn):
            def _spy(img, *args, **kwargs):
                yolo_detect_shapes.append((int(img.shape[0]), int(img.shape[1])))
                return fn(img, *args, **kwargs)
            return _spy

        w_eng.detect_boxes = _make_db_spy(orig_db)
        w_eng.detector.detect = _make_yd_spy(orig_yd)

    try:
        toks = extract_local_ocr_for_elements(
            canvas,
            None,
            elements,
            target_tile_px=960,
            max_workers=2,
        )
    finally:
        for w_eng, orig_db, orig_yd in originals:
            w_eng.detect_boxes = orig_db
            w_eng.detector.detect = orig_yd

    assert detect_boxes_shapes, "Expected SchematicOCREngine.detect_boxes to run on synthetic high-DPI crop"
    assert yolo_detect_shapes == detect_boxes_shapes, (
        "Expected YoloTextDetector.detect to receive identical native-resolution crops as detect_boxes"
    )
    # Elements span x=[300..1280], y=[400..580]; crops must stay at full native scale (never shrunk!)
    assert max(w for _, w in yolo_detect_shapes) >= 600 and max(h for h, _ in yolo_detect_shapes) >= 350, (
        f"Unexpectedly small/downscaled crop shapes passed to YoloTextDetector.detect: {yolo_detect_shapes}"
    )
    assert "rapidocr_onnxruntime" not in sys.modules
    texts = {t.text.upper() for t in toks}
    assert "2SC1312" in texts and "ERC01-02" in texts, f"Expected 2SC1312 & ERC01-02, got {texts}"


def test_part_number_ocr_repair_and_garbage_refdes_guards():
    """Verify part-number OCR repairs, Fuji ERC / W06A / JIS support, and false-RefDes guards."""
    part_cases = [
        ("25C1312", "2SC1312", "npn"),
        ("25A725", "2SA725", "pnp"),
        ("25D526", "2SD526", "npn"),
        ("25B596", "2SB596", "pnp"),
        ("25K55", "2SK55", "njf"),
        ("25AB16", "2SA816", "pnp"),
        ("2SAB16", "2SA816", "pnp"),
        ("IS2473", "1S2473", "diode"),
        ("IS1886", "1S1886", "diode"),
        ("152473", "1S2473", "diode"),
        ("ERCO1-02", "ERC01-02", "diode"),
        ("ERC01-02", "ERC01-02", "diode"),
        ("ERC01-O2", "ERC01-02", "diode"),
        ("WO6A", "W06A", "diode"),
        ("DeW06A", "W06A", "diode"),
        ("Q2Sk55", "2SK55", "njf"),
        ("SA725", "2SA725", "pnp"),
        ("SC1312", "2SC1312", "npn"),
        ("BZ320", "BZ-320", "zener"),
        ("WZ140", "WZ-140", "zener"),
        ("STV3Hx", "STV3H", "diode"),
    ]
    for raw, exp_text, exp_hint in part_cases:
        info = classify_text_token(raw)
        assert info["role"] == "part_number", f"{raw!r} -> expected part_number, got {info}"
        assert info["text"] == exp_text, f"{raw!r} -> expected {exp_text!r}, got {info['text']!r}"
        assert info["comp_hint"] == exp_hint, f"{raw!r} -> expected hint {exp_hint!r}, got {info['comp_hint']!r}"

    # Clipped 2-digit BJT fragments must NEVER classify as part_number
    assert classify_text_token("2SC13")["role"] != "part_number"
    assert classify_text_token("2SA72")["role"] != "part_number"

    # Garbage OCR voltage/cap-rating RefDes guards
    assert classify_text_token("Q6V")["role"] != "refdes"
    assert classify_text_token("J0Q")["role"] != "refdes"
    assert classify_text_token("D001L")["role"] != "refdes"
    assert parse_shared_legend("j0Q/35") is None
    assert parse_shared_legend("C24/50") is None

    # Noisy vintage subscript RefDes pair/range recovery
    pair_cases = [
        ("Qs, Q6", ["Q5", "Q6"]),
        ("Q14, Qt5", ["Q14", "Q15"]),
        ("Qn, Q8", ["Q7", "Q8"]),
        ("Qn, Q12", ["Q11", "Q12"]),
        ("Ds, D4", ["D3", "D4"]),
        ("Ds, De", ["D5", "D6"]),
        ("Dr~ D10", ["D7", "D8", "D9", "D10"]),
    ]
    for raw_pair, exp_refs in pair_cases:
        refs, _ = _repair_noisy_refdes_pair(raw_pair)
        assert refs == exp_refs, f"{raw_pair!r} -> expected {exp_refs}, got {refs}"


def test_detached_multiplicity_and_global_optimal_callout_assignment():
    """
    Verify detached `×2`/`×4` merging, dual matched transistor package (`2SA798`) pairing,
    and global Hungarian callout assignment without greedy stealing across competing legends.
    """
    # Layout:
    # - Dual matched 2SA798 pair (q1a, q1b) at y=2400 with callout `2SA798` right above (x=6880, y=2290)
    # - Driver pair (q3, q4) at x=7190, y=2600 & y=3100 with legend `2SC1438` + detached `×2` at (6680, 2880)
    # - Diode pair (d1, d2) at x=7060, y=2800 & y=2960 with `1S2473` + detached `×2` at (6910, 2960)
    # - Bias diode pair (d3, d4) at x=7315, y=2390 & y=3440 with `STV3H` + detached `×2` at (7240, 2030)
    elements = [
        DetectedElement(id="q1a", comp_type="npn", bbox=(6680, 2395, 92, 90), cx=6726.0, cy=2440.0, confidence=0.80),
        DetectedElement(id="q1b", comp_type="npn", bbox=(6780, 2395, 92, 90), cx=6826.0, cy=2440.0, confidence=0.92),
        DetectedElement(id="q3", comp_type="npn", bbox=(7140, 2585, 92, 90), cx=7186.0, cy=2630.0, confidence=0.90),
        DetectedElement(id="q4", comp_type="npn", bbox=(7140, 3090, 92, 90), cx=7186.0, cy=3135.0, confidence=0.90),
        DetectedElement(id="d1", comp_type="diode", bbox=(7040, 2780, 40, 42), cx=7060.0, cy=2801.0, confidence=0.90),
        DetectedElement(id="d2", comp_type="diode", bbox=(7040, 2940, 40, 42), cx=7060.0, cy=2961.0, confidence=0.90),
        DetectedElement(id="d3", comp_type="diode", bbox=(7295, 2370, 40, 42), cx=7315.0, cy=2391.0, confidence=0.90),
        DetectedElement(id="d4", comp_type="diode", bbox=(7295, 3420, 40, 42), cx=7315.0, cy=3441.0, confidence=0.90),
    ]
    tokens = [
        AnnotatedTextToken("2SA798", "2SA798", 6880.0, 2295.0, (6810, 2275, 140, 42), 0.88, "part_number", "pnp"),
        AnnotatedTextToken("2SC1438", "2SC1438", 6660.0, 2880.0, (6580, 2858, 160, 44), 0.85, "part_number", "npn"),
        AnnotatedTextToken("2", "×2", 6765.0, 2880.0, (6748, 2862, 34, 36), 0.65, "other", None),
        AnnotatedTextToken("1S2473", "1S2473", 6890.0, 2960.0, (6815, 2938, 150, 44), 0.86, "part_number", "diode"),
        AnnotatedTextToken("2", "×2", 6990.0, 2960.0, (6972, 2942, 36, 36), 0.65, "other", None),
        AnnotatedTextToken("STV3H", "STV3H", 7220.0, 2030.0, (7150, 2008, 140, 44), 0.84, "part_number", "diode"),
        AnnotatedTextToken("2", "×2", 7315.0, 2030.0, (7298, 2012, 34, 36), 0.64, "other", None),
        AnnotatedTextToken("D3", "D3", 7265.0, 2345.0, (7248, 2328, 34, 34), 0.82, "refdes", "diode"),
    ]

    _link_stacked_multi_refdes(tokens)
    ann_els, _, _ = annotate_large_sheet_elements(elements, tokens)
    by_id = {e.id: e for e in ann_els}

    assert by_id["q1a"].part_number == "2SA798" and by_id["q1b"].part_number == "2SA798"
    assert by_id["q1a"].comp_type == "pnp" and by_id["q1b"].comp_type == "pnp"
    assert by_id["q3"].part_number == "2SC1438" and by_id["q4"].part_number == "2SC1438"
    assert by_id["d1"].part_number == "1S2473" and by_id["d2"].part_number == "1S2473"
    assert by_id["d3"].part_number == "STV3H" and by_id["d4"].part_number == "STV3H"


@pytest.mark.skipif(not FULL_SX550_PATH.is_file(), reason="Full 9527x6806 Pioneer SX-550 scan not present")
def test_full_sheet_pioneer_sx550_zero_downscale_and_part_number_accuracy():
    """
    End-to-end verification on the full 9527x6806 Pioneer SX-550 scan:
      1. ZERO downscaling occurs (`SchematicOCREngine.no_downscale is True`, native-scale
         full-resolution crops fed to `YoloTextDetector.detect`, zero `rapidocr_onnxruntime`).
      2. Accurate part-number recognition & assignment across all major Pioneer SX-550
         transistors, FETs, diodes, zeners, op-amps, and DIP ICs with zero garbage RefDes.
    """
    assert SchematicOCREngine.no_downscale is True
    detect_boxes_shapes: List[Tuple[int, int]] = []
    yolo_detect_shapes: List[Tuple[int, int]] = []
    workers = _get_ocr_worker_engines(3)
    originals = []
    for w_eng in workers:
        assert isinstance(w_eng, SchematicOCREngine)
        assert w_eng.no_downscale is True
        assert w_eng.detector.no_downscale is True
        orig_db = w_eng.detect_boxes
        orig_yd = w_eng.detector.detect
        originals.append((w_eng, orig_db, orig_yd))

        def _make_db_spy(fn):
            def _spy(img, *args, **kwargs):
                detect_boxes_shapes.append((int(img.shape[0]), int(img.shape[1])))
                return fn(img, *args, **kwargs)
            return _spy

        def _make_yd_spy(fn):
            def _spy(img, *args, **kwargs):
                yolo_detect_shapes.append((int(img.shape[0]), int(img.shape[1])))
                return fn(img, *args, **kwargs)
            return _spy

        w_eng.detect_boxes = _make_db_spy(orig_db)
        w_eng.detector.detect = _make_yd_spy(orig_yd)

    try:
        res = extract_schematic_from_gif(
            FULL_SX550_PATH.read_bytes(),
            filename=FULL_SX550_PATH.name,
            options=CVOptions(),
        )
    finally:
        for w_eng, orig_db, orig_yd in originals:
            w_eng.detect_boxes = orig_db
            w_eng.detector.detect = orig_yd

    assert len(detect_boxes_shapes) >= 20, (
        f"Expected >=20 native SchematicOCREngine.detect_boxes calls, got {len(detect_boxes_shapes)}"
    )
    assert len(yolo_detect_shapes) == len(detect_boxes_shapes)
    assert max(max(h, w) for h, w in yolo_detect_shapes) >= 960, (
        f"Expected full-scale native local crops (>=960px), got max dim {max(max(h, w) for h, w in yolo_detect_shapes)}"
    )
    assert "rapidocr_onnxruntime" not in sys.modules

    meta = res["meta"]
    assert (meta["orig_width"], meta["orig_height"]) == (meta["work_width"], meta["work_height"])

    sch = res["schematic"]
    comps = sch.components
    comp_pns = Counter((c.part_number or "").upper() for c in comps if c.part_number)
    comp_refs = {(c.refdes or "").upper() for c in comps}

    # Garbage RefDes & clipped part-number fragments must stay eliminated
    for bad_ref in ("J0Q", "Q6V", "D001L"):
        assert bad_ref not in comp_refs, f"Garbage RefDes {bad_ref!r} leaked onto component!"
    assert "2SC13" not in comp_pns, "Clipped fragment '2SC13' should never be assigned!"

    # High part-number coverage across semiconductors/ICs (baseline was 38 comps / 22 distinct)
    assigned_pn_count = sum(1 for c in comps if c.part_number)
    assert assigned_pn_count >= 50, f"Expected >=50 components with part_number, got {assigned_pn_count}"

    printed_sx550_parts = [
        "2SK55", "2SC535", "2SC461", "HA1137", "HA1138", "HA1156W-P",
        "2SC945", "2SC945A", "2SA725", "2SC1312", "TA7136P", "2SK30AW",
        "2SA733", "2SC1438", "2SC1211", "2SA697", "2SD526", "2SB596",
        "2SD313", "2SA816", "2SA798", "WZ-140", "STV3H", "1S2473",
        "1S1886", "BZ-320", "ERC01-02", "W06A",
    ]
    missing_parts = [p for p in printed_sx550_parts if comp_pns.get(p, 0) == 0]
    assert len(missing_parts) <= 1, (
        f"Expected >=27/28 printed Pioneer SX-550 part numbers assigned on components, missing: {missing_parts}"
    )
