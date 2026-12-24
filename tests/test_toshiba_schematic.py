"""
End-to-end & tiling tests for the Toshiba SA-725 Stereo Receiver service manual
schematic (`schematics/toshiba_sa725.jpg`, 13200x10200 = 134.6 MP,
pink-halftone shaded DIP/hybrid ICs, red boxed DC voltage callouts, left 3D package column).

Covers:
1. Fast zero-warning 134.6 MP JPEG decode (`decode_gif_bytes`) without Pillow
   `DecompressionBombWarning` or upright-rotation regressions (`detect_page_orientation_90 == 0`).
2. Overlapping tile sizing audit across BOTH large full sheets (`tiler.py`) AND
   medium-dense schematics (`1100..2200px`, `detector.py`), verifying symbol-scale
   calibration (`tile_size in [640..1360]`, `overlap in [0.28..0.32]`, small-circuit
   tiles rather than cramming 50+ elements into a single 640x640 forward pass).
3. Full-sheet Toshiba SA-725 end-to-end extraction verifying:
   - Detection & part-number recognition of Toshiba pink-shaded ICs & hybrid op-amps
     (`HA11211`, `uPC1161`, `RC4558P-L`, `STK-463`).
   - Suppression of false positives on the left 3D semiconductor/IC package drawings
     and red boxed DC voltage callouts (`[30V]`, `[0V]`, `[14.5V]`).
   - Valid topology extraction, SPICE `.cir`, LTspice `.asc`, and custom `.asy` export.
"""

from __future__ import annotations

import time
import warnings
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.recognition.stages.s1_scan import decode_gif_bytes, detect_page_orientation_90
from backend.ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
from backend.models import CVOptions
from backend.netlist import extract_topology, generate_spice_netlist
from backend.vision_model import get_detector
from backend.vision_model.tiler import detect_large_schematic_tiled

TOSHIBA_PATH = Path(__file__).resolve().parent.parent / "schematics" / "toshiba_sa725.jpg"
PIONEER_PATH = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"


@pytest.mark.skipif(not TOSHIBA_PATH.is_file(), reason="Toshiba SA-725 134.6MP schematic not present")
def test_toshiba_134mp_fast_zero_warning_decode_and_orientation():
    """Verify fast (<3s) zero-warning 134.6 MP decode and upright 0° page orientation."""
    raw = TOSHIBA_PATH.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        t0 = time.perf_counter()
        bgr, meta = decode_gif_bytes(raw)
        decode_sec = time.perf_counter() - t0

    assert meta["format"] == "JPEG"
    assert (meta["orig_width"], meta["orig_height"]) == (13200, 10200)
    assert bgr.shape == (10200, 13200, 3)
    assert decode_sec < 3.0, f"134.6 MP Toshiba JPEG decode unexpectedly slow: {decode_sec:.2f}s"
    assert detect_page_orientation_90(bgr) == 0


@pytest.mark.skipif(not TOSHIBA_PATH.is_file(), reason="Toshiba SA-725 134.6MP schematic not present")
def test_overlapping_tile_sizing_large_and_medium_dense_schematics():
    """
    Verify BOTH large sheets (tiler.py) and medium-dense schematics (1100..2200px,
    detector.py) split into symbol-scale-matched overlapping tiles (640..1360px,
    overlap 0.28..0.32) giving the detector small circuits (~8-25 elements/tile)
    instead of cramming 50+ elements into a single 640x640 forward pass.
    """
    det = get_detector()
    assert det.is_available

    # 1. Large sheet (Toshiba SA-725 13200x10200) via tiler.py
    t_img = cv2.imread(str(TOSHIBA_PATH), cv2.IMREAD_COLOR)
    assert t_img is not None
    vres_t, plan_t = detect_large_schematic_tiled(t_img, det)
    assert 640 <= plan_t.tile_size <= 1360
    assert 0.28 <= plan_t.overlap <= 0.32
    assert 65.0 <= plan_t.estimated_symbol_px <= 125.0
    assert plan_t.active_count < plan_t.total_tiles  # blank margins gated out

    # Count elements per non-empty active overlapping window (small circuits, not 50+!)
    el_per_win = [
        sum(1 for d in vres_t.detections if w.x0 <= d.cx <= w.x1 and w.y0 <= d.cy <= w.y1)
        for w in plan_t.active_windows
    ]
    nz_el = [n for n in el_per_win if n > 0]
    assert nz_el, "Expected active circuit tiles on Toshiba SA-725"
    med_el = float(np.median(nz_el))
    assert 5.0 <= med_el <= 25.0, f"Expected small-circuit median elements/tile (~8-20), got {med_el:.1f}"

    # 2. Medium-dense schematics (1100..2200px) via detector.py auto-scale splitting
    toshiba_med = t_img[1500:3350, 7200:9080]  # 1880x1850 around pink Q201 uPC1161
    res_t_med = det.detect(toshiba_med)
    assert res_t_med is not None and res_t_med.tiled is True
    assert any(d.comp_type == "ic" for d in res_t_med.detections), "Expected Q201 uPC1161 pink IC on medium crop"

    if PIONEER_PATH.is_file():
        p_img = cv2.imread(str(PIONEER_PATH), cv2.IMREAD_COLOR)
        assert p_img is not None
        p_dense_1180 = p_img[4650:5830, 950:2130]  # 1180x1180 dense phono/EQ crop (>45 comps)
        res_p_med = det.detect(p_dense_1180)
        assert res_p_med is not None
        assert res_p_med.tiled is True, "Dense 1180x1180 crop (>40 elements) must split into overlapping tiles!"
        assert len(res_p_med.detections) >= 40


@pytest.mark.skipif(not TOSHIBA_PATH.is_file(), reason="Toshiba SA-725 134.6MP schematic not present")
def test_full_sheet_toshiba_sa725_end_to_end():
    """
    Full-sheet E2E test on Toshiba SA-725 (`13200x10200` 134.6 MP):
      - Fast zero-warning decode + native-resolution overlapping tiling
      - Detects all 4 Toshiba pink IC / hybrid op-amp families:
        `HA11211`, `uPC1161`, `RC4558P-L` (x2), `STK-463` (x2)
      - Suppresses false positives on left 3D packages (x < 1850, y > 3300) and red DC voltage boxes
      - Produces rich stitched topology + valid SPICE `.cir`, LTspice `.asc`, and `.asy` symbols
    """
    raw = TOSHIBA_PATH.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        res = extract_schematic_from_gif(raw, filename=TOSHIBA_PATH.name, options=CVOptions())

    meta = res["meta"]
    sch = res["schematic"]

    # 1. Native upright geometry & tiled path engaged cleanly
    assert (meta["orig_width"], meta["orig_height"]) == (13200, 10200)
    assert (meta["work_width"], meta["work_height"]) == (13200, 10200)
    assert meta.get("large_sheet_tiled") is True
    assert meta.get("page_rotation_deg", 0) == 0

    # 2. Component diversity & anti-FP guards (no bogus voltage/antenna hallucinations on red boxes / gnd combs)
    comps = sch.components
    type_counts = Counter(c.type for c in comps)
    assert len(comps) >= 280, f"Expected >=280 components on Toshiba SA-725, got {len(comps)}"
    # Unified tiled-layered routing merges collinear seam wires cleanly & drops pilot-lamp inductor FPs
    # while increasing wired pins (>=780, ~810 actual).
    assert len(sch.wires) >= 1100, f"Expected >=1100 strictly connected stitched wires, got {len(sch.wires)}"
    for req_type, min_n in (
        ("res", 110),
        ("cap", 70),
        ("polcap", 30),
        ("diode", 10),
        ("ind", 6),
        ("transformer", 6),
        ("ic", 2),
        ("opamp2", 2),
    ):
        # Allow opamp or opamp2 interchangeably
        cnt = type_counts["opamp"] + type_counts["opamp2"] if req_type == "opamp2" else type_counts[req_type]
        assert cnt >= min_n, f"Expected >={min_n} {req_type}, got {cnt} (all={dict(type_counts)})"
    assert type_counts["antenna"] <= 4, f"Too many false antennas on Toshiba ground combs: {type_counts['antenna']}"
    assert type_counts["voltage"] <= 2, f"Red boxed DC voltage callouts leaked as voltage sources: {type_counts['voltage']}"

    # 3. All 6 Toshiba pink-shaded ICs / hybrid op-amps detected at their physical locations
    pink_targets = {
        "Q103_HA11211": ({"ic"}, (5050, 2750, 6950, 3950)),
        "Q201_uPC1161": ({"ic"}, (7500, 2000, 8950, 3350)),
        "Q301_RC4558P-L": ({"opamp", "opamp2", "ic"}, (3450, 5800, 4550, 6800)),
        "Q401_RC4558P-L": ({"opamp", "opamp2", "ic"}, (7650, 6500, 8750, 7500)),
        "Q501-1_STK-463": ({"opamp", "opamp2", "ic"}, (9350, 5350, 10500, 6400)),
        "Q501-2_STK-463": ({"opamp", "opamp2", "ic"}, (10650, 5300, 11900, 6350)),
    }
    for label, (allowed_types, (tx0, ty0, tx1, ty1)) in pink_targets.items():
        matched = [
            c for c in comps
            if c.type in allowed_types
            and c.source_bbox is not None
            and tx0 <= (c.source_bbox[0] + 0.5 * c.source_bbox[2]) <= tx1
            and ty0 <= (c.source_bbox[1] + 0.5 * c.source_bbox[3]) <= ty1
        ]
        assert matched, f"Missing Toshiba pink IC/opamp {label} in box {(tx0, ty0, tx1, ty1)}"

    # Verify iconic Toshiba IC part numbers are recognized in circuit components (excluding left legend)
    circuit_pns = Counter(
        (c.part_number or "").upper()
        for c in comps
        if c.part_number
        and not (
            c.source_bbox is not None
            and (c.source_bbox[0] + 0.5 * c.source_bbox[2]) < 1850
            and (c.source_bbox[1] + 0.5 * c.source_bbox[3]) > 3300
        )
    )
    for expected_pn in ("HA11211", "UPC1161", "RC4558P-L", "STK-463"):
        assert circuit_pns[expected_pn] >= 1, (
            f"Missing Toshiba pink IC part number {expected_pn!r} in circuit components: {dict(circuit_pns)}"
        )

    # 3b. Crystal oscillators / ceramic filters (`Z101 10.7MHz` 3-pin, `Z102 10.7MHz` 3-pin, `T103` 2-pin)
    #     and inline-collector `BL CR ED` transistors (`Q101`, `Q102`)!
    from backend.vintage_library import is_3pin_crystal, is_inline_transistor

    xtals_by_ref = {(c.refdes or "").upper(): c for c in comps if c.type == "crystal"}
    assert "Z101" in xtals_by_ref, f"Missing Z101 10.7MM 3-pin ceramic filter on Toshiba SA-725: {list(xtals_by_ref)}"
    assert is_3pin_crystal(xtals_by_ref["Z101"]) and xtals_by_ref["Z101"].value == "10.7MHz"
    assert "Z102" in xtals_by_ref and is_3pin_crystal(xtals_by_ref["Z102"]) and xtals_by_ref["Z102"].value == "10.7MHz"
    assert "T103" in xtals_by_ref and not is_3pin_crystal(xtals_by_ref["T103"]), (
        "2-pin horizontal quartz crystal T103 must not be misclassified as 3-pin"
    )
    assert any(c.type == "res" and c.refdes == "R101" and c.value == "1k" for c in comps), (
        "Expected R101 1k resistor adjacent to Z101 without truncation"
    )
    inline_bjts = [c for c in comps if is_inline_transistor(c)]
    assert len(inline_bjts) >= 3, f"Expected >=3 inline-collector (BL CR ED) transistors on Toshiba SA-725, got {len(inline_bjts)}"

    # 4. Left 3D semiconductor/IC package drawings (x < 1850, y > 3300) strongly suppressed
    left_pkg_fps = [
        (c.refdes, c.type, c.source_bbox)
        for c in comps
        if c.source_bbox is not None
        and (c.source_bbox[0] + 0.5 * c.source_bbox[2]) < 1850
        and (c.source_bbox[1] + 0.5 * c.source_bbox[3]) > 3300
    ]
    assert len(left_pkg_fps) <= 2, f"Too many false positives on left 3D package drawings: {left_pkg_fps}"

    # Verify zero red-box voltage tokens leaked as bogus resistor values
    bad_red_vals = [
        (c.refdes, c.value)
        for c in comps
        if c.type == "res" and str(c.value or "").strip() in ("29.5", "30", "14.5", "16.8", "-1.25", "-30")
    ]
    assert not bad_red_vals, f"Red voltage callout values leaked into resistors: {bad_red_vals}"

    # 5. Valid topology, SPICE .cir, LTspice .asc, and custom .asy symbol export
    t_topo = time.perf_counter()
    topo = extract_topology(sch)
    assert (time.perf_counter() - t_topo) < 2.5
    assert len(topo.nets) >= 230, f"Expected >=230 component-anchored stitched nets on Toshiba SA-725, got {len(topo.nets)}"
    connected_pins = sum(len(pm) for pm in topo.component_pin_nets.values())
    assert connected_pins >= 780, f"Expected >=780 connected component pins on Toshiba SA-725, got {connected_pins}"

    cir = generate_spice_netlist(sch, topology=topo)
    asc = export_ltspice_asc(sch)
    asy_files = export_ltspice_asy_files(sch)

    assert ".end" in cir and len(cir.splitlines()) >= 300
    for ic_name in ("HA11211", "UPC1161", "STK-463"):
        assert ic_name in cir.upper(), f"Expected {ic_name} in exported SPICE netlist"
    assert asc.startswith("Version 4\nSHEET 1 ") and "\nWIRE " in asc and "\nSYMBOL " in asc
    assert len(asy_files) >= 3, f"Expected >=3 custom .asy IC symbols, got {list(asy_files.keys())}"

    # 6. Strict zero-dangling & zero-0-pin-floating wire invariant on full 134.6 MP Toshiba sheet
    from tests.test_connected_wires_and_opamps import audit_strict_wire_connectivity

    t_audit = audit_strict_wire_connectivity(sch)
    assert t_audit["dangling_tips"] == [], f"Toshiba SA-725 has dangling tips: {t_audit['dangling_tips'][:5]}"
    assert t_audit["zero_pin_wire_components"] == [], f"Toshiba SA-725 has 0-pin floating wires: {t_audit['zero_pin_wire_components'][:5]}"
    assert t_audit["single_anchor_wire_components"] == [], f"Toshiba SA-725 has 1-anchor dead wires: {t_audit['single_anchor_wire_components'][:5]}"
