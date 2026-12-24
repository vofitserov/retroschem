"""
Regression tests for vintage schematic RefDes recognition:
  - Trailing digit-alias repair in `classify_text_token` (preserving valid L/R/A/B suffixes)
  - Vintage Japanese `Q*` RefDes compatibility on ICs & op-amps without type flipping
  - Two-pass collision-free RefDes assignment (`assign_collision_free_refdes` + `refdes_source`)
  - Smooth-grayscale border stripping, lowered-subscript segmentation & anti-doubling CTC decode
  - Real Pioneer SX-550 tiles (`tile_01`, `tile_09`, `tile_12`) & full 9527x6806 sheet (`R57` fix!)
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.ocr.associate import _compatibility_weight, annotate_elements_with_ocr
from backend.ocr.classify import classify_text_token
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.ocr.subscript_refdes import (
    _extract_nonblank_runs,
    assign_collision_free_refdes,
    decode_full_refdes_ctc,
    segment_prefix_and_subscript,
    strip_crop_borders_smooth,
)

ROOT = Path(__file__).resolve().parent.parent


def test_classify_text_token_repairs_trailing_digit_aliases_and_preserves_valid_suffixes():
    # Garbled vintage subscript digit-alias suffixes
    assert classify_text_token("R6S")["role"] == "refdes"
    assert classify_text_token("R6S")["text"] == "R65"
    assert classify_text_token("R6s")["text"] == "R65"
    assert classify_text_token("C1o")["text"] == "C10"
    assert classify_text_token("C5O")["text"] == "C50"
    assert classify_text_token("R5T")["text"] == "R57"
    assert classify_text_token("R6g")["text"] == "R69"
    assert classify_text_token("R6I")["text"] == "R61"

    # Legitimate stereo-channel & multi-section suffixes MUST stay intact
    assert classify_text_token("U1A")["text"] == "U1A"
    assert classify_text_token("U2B")["text"] == "U2B"
    assert classify_text_token("IC1A")["text"] == "IC1A"
    assert classify_text_token("R2L")["text"] == "R2L"
    assert classify_text_token("C1L")["text"] == "C1L"
    assert classify_text_token("R7R")["text"] == "R7R"

    # Glued unit / voltage guards MUST still be rejected as RefDes
    assert classify_text_token("R220K")["role"] != "refdes"
    assert classify_text_token("R1M")["role"] != "refdes"
    assert classify_text_token("C10P")["role"] != "refdes"
    assert classify_text_token("Q6V")["role"] != "refdes"


def test_japanese_q_refdes_compatible_with_ic_and_opamp_without_flipping_type():
    ic_el = DetectedElement(
        id="ic1",
        comp_type="ic",
        bbox=(200, 200, 300, 100),
        cx=350.0,
        cy=250.0,
        rotation="R0",
        confidence=0.95,
    )
    op_el = DetectedElement(
        id="op1",
        comp_type="opamp",
        bbox=(200, 500, 160, 120),
        cx=280.0,
        cy=560.0,
        rotation="R0",
        confidence=0.95,
    )
    bjt_el = DetectedElement(
        id="q_bjt",
        comp_type="npn",
        bbox=(600, 200, 60, 60),
        cx=630.0,
        cy=230.0,
        rotation="R0",
        confidence=0.95,
    )

    tok_q4 = AnnotatedTextToken("Q4", "Q4", 310.0, 240.0, (295, 228, 30, 24), 0.94, "refdes", "npn")
    tok_q10 = AnnotatedTextToken("Q10", "Q10", 260.0, 555.0, (240, 542, 40, 24), 0.96, "refdes", "npn")
    tok_ha = AnnotatedTextToken("HA1137", "HA1137", 360.0, 255.0, (320, 242, 80, 24), 0.98, "part_number", "ic")

    w_ic = _compatibility_weight(tok_q4, ic_el)
    w_op = _compatibility_weight(tok_q10, op_el)
    w_bjt = _compatibility_weight(tok_q4, bjt_el)
    assert w_ic is not None and w_op is not None and w_bjt is not None
    # Discrete transistors still take priority over ICs when equidistant
    assert w_bjt < w_ic

    annotated, _, _ = annotate_elements_with_ocr([ic_el, op_el, bjt_el], [tok_q4, tok_q10, tok_ha])
    by_id = {e.id: e for e in annotated}
    assert by_id["ic1"].refdes == "Q4"
    assert by_id["ic1"].comp_type == "ic"
    assert by_id["ic1"].part_number == "HA1137"
    assert by_id["op1"].refdes == "Q10"
    assert by_id["op1"].comp_type == "opamp"


def test_assign_collision_free_refdes_prevents_stealing_and_tags_source():
    def _el(eid: str, ref: str | None) -> DetectedElement:
        return DetectedElement(
            id=eid, comp_type="res", bbox=(0, 0, 20, 40), cx=10.0, cy=20.0, rotation="R0", confidence=0.9, refdes=ref
        )

    # 1. Unlabeled resistor appearing BEFORE real OCR R57 stays "" (no auto-number!) & never steals R57!
    items = [
        (_el("r_unlabeled_top", None), "R"),
        (_el("r_ocr_1", "R1"), "R"),
        (_el("r_ocr_57", "R57"), "R"),
        (_el("r_ocr_1_board2", "R1"), "R"),  # multi-board duplicate printed R1 preserved verbatim
    ]
    assigned = assign_collision_free_refdes(items)
    assert assigned[0] == ("", "none", None)
    assert assigned[1] == ("R1", "ocr", None)
    assert assigned[2] == ("R57", "ocr", None)
    assert assigned[3] == ("R1", "ocr", None)

    # 2. Synthetic schematic with 0 OCR RefDes emits "" with refdes_source=="none" (zero invented auto-numbers)
    synth = [(_el("r1", None), "R"), (_el("r2", None), "R"), (_el("c1", None), "C")]
    synth_out = assign_collision_free_refdes(synth)
    assert [r for r, _, _ in synth_out] == ["", "", ""]
    assert all(src == "none" for _, src, _ in synth_out)

    # 3. Single extreme OCR outlier (e.g. C991 among C10..C100) still leaves unlabeled component empty ""
    outlier_items = [(_el(f"c{i}", f"C{10 * i}"), "C") for i in range(1, 11)] + [
        (_el("c_outlier", "C991"), "C"),
        (_el("c_auto", None), "C"),
    ]
    out_res = assign_collision_free_refdes(outlier_items)
    assert out_res[-2] == ("C991", "ocr", None)
    assert out_res[-1] == ("", "none", None)


def test_ctc_nonblank_runs_do_not_double_oscillating_alias_frames():
    vocab = ["blank", "R", "5", "s", "7", "?"]
    c2i = {ch: i for i, ch in enumerate(vocab)}
    # Simulate T=12 timesteps where digit '5' oscillates s->5 across t=5..6 and '7' oscillates ?->7 across t=9..10
    probs = np.zeros((12, len(vocab)), dtype=np.float32)
    probs[:, 0] = 0.98  # default blank
    probs[2] = [0.02, 0.96, 0.0, 0.0, 0.0, 0.02]   # R
    probs[5] = [0.05, 0.0, 0.25, 0.70, 0.0, 0.0]   # s (alias of 5)
    probs[6] = [0.05, 0.0, 0.70, 0.25, 0.0, 0.0]   # 5 (same digit!)
    probs[9] = [0.05, 0.0, 0.0, 0.0, 0.30, 0.65]   # ? (alias of 7)
    probs[10] = [0.05, 0.0, 0.0, 0.0, 0.65, 0.30]  # 7 (same digit!)

    cand, conf = decode_full_refdes_ctc(probs, vocab, c2i)
    # MUST decode R57 (NOT R557 or R5577)!
    assert cand == "R57"
    assert conf >= 0.80


def test_strip_borders_and_segment_lowered_subscript_synthetic():
    # Build a synthetic 44x64 vintage crop with top wire, bottom resistor teeth, tall 'R' and lowered '57'
    canvas = np.full((44, 64), 255, dtype=np.uint8)
    cv2.line(canvas, (0, 0), (63, 0), 20, 2)  # top wire
    cv2.line(canvas, (10, 42), (16, 39), 20, 2)  # bottom tooth 1
    cv2.line(canvas, (26, 42), (32, 39), 20, 2)  # bottom tooth 2
    cv2.putText(canvas, "R", (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.95, 25, 2, cv2.LINE_AA)
    cv2.putText(canvas, "57", (27, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 25, 2, cv2.LINE_AA)

    cleaned = strip_crop_borders_smooth(canvas)
    # Top wire row must be stripped cleanly
    assert float(np.mean(cleaned[0, :])) > 230.0
    seg = segment_prefix_and_subscript(canvas)
    assert seg is not None
    orig_bgr, comb_bgr, pref_bgr, sub_bgr, sub_aspect = seg
    assert orig_bgr.shape[0] == 48 and comb_bgr.shape[0] == 48
    assert pref_bgr.shape[0] == 48 and sub_bgr.shape[0] == 48
    assert sub_aspect > 0.6


def test_pioneer_tiles_recover_r57_and_subscript_refdes():
    tile09 = ROOT / "tests/tile_benchmark/tiles_sx550_hires/tile_09_phono_eq_rch.png"
    tile01 = ROOT / "tests/tile_benchmark/tiles_sx550_hires/tile_01_mic_preamp.png"
    tile12 = ROOT / "tests/tile_benchmark/tiles_sx550_hires/tile_12_psu_reg.png"
    if not (tile09.exists() and tile01.exists() and tile12.exists()):
        pytest.skip("Pioneer hires benchmark tiles not present")

    # 1. tile_09_phono_eq_rch.png: exact R57 (100k) resistor at ~[368, 328, 34, 69]
    res09 = extract_schematic_from_gif(tile09.read_bytes(), tile09.name, CVOptions(enable_ocr=True))
    comps09 = res09["schematic"].components
    r57_cands = [
        c for c in comps09
        if c.type == "res"
        and c.source_bbox
        and abs(c.source_bbox[0] - 368) <= 25
        and abs(c.source_bbox[1] - 328) <= 25
    ]
    assert len(r57_cands) == 1
    assert r57_cands[0].refdes == "R57"
    assert r57_cands[0].annotations.get("refdes_source") == "ocr"
    assert (r57_cands[0].value or "").lower() == "100k"
    refs09 = {c.refdes for c in comps09 if c.annotations.get("refdes_source") == "ocr"}
    assert {"R57", "R53", "R55", "R71", "C64", "C75"}.issubset(refs09)

    # 2. tile_01_mic_preamp.png: strong OCR RefDes recall including R121 (was R12!)
    res01 = extract_schematic_from_gif(tile01.read_bytes(), tile01.name, CVOptions(enable_ocr=True))
    comps01 = res01["schematic"].components
    ocr01 = [c for c in comps01 if c.annotations.get("refdes_source") == "ocr"]
    assert len(ocr01) >= 10
    refs01 = {c.refdes for c in ocr01}
    assert {"R118", "R120", "R121", "R122", "R124", "Q13", "C108", "C110", "C111"}.issubset(refs01)

    # 3. tile_12_psu_reg.png: R56, R61, C50, R55, R60, R64 recovered
    res12 = extract_schematic_from_gif(tile12.read_bytes(), tile12.name, CVOptions(enable_ocr=True))
    comps12 = res12["schematic"].components
    refs12 = {c.refdes for c in comps12 if c.annotations.get("refdes_source") == "ocr"}
    assert {"R55", "R56", "R60", "R61", "R64", "C50"}.issubset(refs12)


def test_full_pioneer_sx550_r57_and_ic_refdes_e2e():
    full_path = ROOT / "schematics" / "pioneer_sx550.png"
    if not full_path.exists():
        pytest.skip("Full Pioneer SX-550 schematic not present")

    res = extract_schematic_from_gif(full_path.read_bytes(), full_path.name, CVOptions(enable_ocr=True))
    comps = res["schematic"].components

    # 1. Exact user-reported R57 at [1463, 5092, 37, 71] is labeled R57 (100k, refdes_source='ocr')
    r57_near = [
        c for c in comps
        if c.type == "res"
        and c.source_bbox
        and abs(c.source_bbox[0] - 1463) <= 30
        and abs(c.source_bbox[1] - 5092) <= 30
    ]
    assert len(r57_near) == 1
    assert r57_near[0].refdes == "R57"
    assert r57_near[0].annotations.get("refdes_source") == "ocr"
    assert (r57_near[0].value or "").lower() == "100k"

    # No unrelated component on the Tuner/Phono board (x < 5000) stole R57!
    # Pioneer SX-550 also has a genuine second R57 (22Ω) on the Power Amp/PSU board at ~[6685, 5256].
    tuner_r57 = [
        c for c in comps
        if (c.refdes or "").upper() == "R57"
        and c.source_bbox
        and c.source_bbox[0] < 5000
    ]
    assert len(tuner_r57) == 1 and tuner_r57[0] is r57_near[0]

    pwr_r57 = [
        c for c in comps
        if (c.refdes or "").upper() == "R57"
        and c.source_bbox
        and c.source_bbox[0] >= 5000
    ]
    assert len(pwr_r57) <= 1, f"Unexpected duplicate Power Amp R57 components: {pwr_r57}"
    if pwr_r57:
        p57 = pwr_r57[0]
        assert p57.type == "res"
        assert p57.annotations.get("refdes_source") == "ocr"
        assert abs(p57.source_bbox[0] - 6685) <= 45 and abs(p57.source_bbox[1] - 5256) <= 45, (
            f"Unexpected Power Amp R57 position: {p57.source_bbox}"
        )
        assert (p57.value or "").strip().lower().rstrip("ωohm") in ("22", "22r"), (
            f"Expected Power Amp R57 value 22Ω, got {p57.value!r}"
        )

    # 2. All 5 ICs & Op-Amps (Q4 HA1137, Q5 HA1156W-P, Q9 HA1138, Q10 & Q11 TA7136P) have Q* OCR RefDes!
    ics_ops = [c for c in comps if c.type in ("ic", "opamp", "opamp2")]
    assert len(ics_ops) >= 5
    ocr_ics = [c for c in ics_ops if c.annotations.get("refdes_source") == "ocr" and (c.refdes or "").startswith("Q")]
    assert len(ocr_ics) >= 5

    # 3. Strong OCR RefDes coverage across resistors & full sheet (up from 48.5% / ~33%)
    res_all = [c for c in comps if c.type == "res"]
    res_ocr = [c for c in res_all if c.annotations.get("refdes_source") == "ocr"]
    assert len(res_ocr) / max(1, len(res_all)) >= 0.70

    tot_ocr = [c for c in comps if c.annotations.get("refdes_source") == "ocr"]
    assert len(tot_ocr) / max(1, len(comps)) >= 0.58
