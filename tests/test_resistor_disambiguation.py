"""
Comprehensive unit & integration test suite for Resistor OCR & E24 / Stage-Series
Disambiguation (`backend/vector_decomp/ocr_annotator.py`):

1. E12/E24 standard bare resistor value prior + non-E24 clipped-RefDes guard +
   electrolytic capacitor voltage-rating adjacency guard (`16`, `25`, `35`, `50`, `63`, `/25`).
2. Stage-local & sheet-wide RefDes numbering series consistency (clipped non-E24 RefDes
   recovery like `707` -> `R707`, E24-colliding recovery like `220` + `10K` -> `R220` + `10k`,
   and anti-same-ID duplication guard for overlapping vs physically distinct tokens).
3. Expanded vintage resistor & potentiometer grammar:
   - Unhyphenated pot tapers (`10KB`, `50KA`, `100KB`, `250KA`, `10KC`, `500KB`, `1MB`, `50KW`)
     while protecting `10mA` current.
   - Japanese power-resistor wattage prefixes (`5P0.47`, `2P390`, `2P10`, `2P22`, `1P4.7`,
     `1P47`, `3P100`, `1/2P2.2M`) while protecting single-digit RKM picofarad caps (`2p2`, `4p7`).
   - Toshiba fusible/solid resistors (`S100(1)`, `SI00(I)`, `S1K(1)`, `S330(1)`, `S220(1)`)
     and fractional wattage parentheticals (`1.5M(1/2)`, `150(5W)`).
   - Context-aware European RKM sub-ohm values (`R47` -> `0.47`, `R22` -> `0.22`) beside
     high-series RefDeses (`R721`, `R105`) without affecting low-series `R1..R99` stages.
4. Color-aware red-ink DC bias voltage rejection (`bgr` kwarg on `extract_ocr_tokens` and
   `extract_local_ocr_for_elements`) on synthetic red-on-white & real Yamaha/Toshiba crops.
5. Joint dual-token `(RefDes, Value)` stack scoring & explicit-unit resistor value preference.
6. Real-world integration gates on Pioneer SX-550 (`pioneer_sx550.png`) and Yamaha CR-620 tiles.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import _preprocess_vintage_image, extract_schematic_from_gif
from backend.models import CVOptions
from backend.vector_decomp.ocr_annotator import (
    _E24_BARE_RES_VALS,
    _dedup_local_tokens,
    _extract_tokens_from_raw_box,
    annotate_elements_with_ocr,
    annotate_large_sheet_elements,
    classify_text_token,
    extract_local_ocr_for_elements,
    extract_ocr_tokens,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vintage_library import parse_spice_value

ROOT_DIR = Path(__file__).resolve().parent.parent
SX550_PATH = Path(__file__).resolve().parent.parent / "schematics" / "pioneer_sx550.png"
YAMAHA_TILE_DIR = ROOT_DIR / "training" / "yamaha_tiles" / "images"
TOSHIBA_TILE_DIR = ROOT_DIR / "training" / "multi_brand_tiles" / "images"


def test_e24_bare_int_prior_and_non_e24_clipped_refdes_guard():
    """Non-E24 bare integers, bare decimals >= 10, and split '/V' cap ratings must never become resistor values."""
    rejected_non_e24 = [
        "707", "23", "34", "38", "42", "58", "94", "25", "35", "63",
        "600", "225", "309", "310", "316", "901",
    ]
    for raw in rejected_non_e24:
        info = classify_text_token(raw)
        assert info["role"] == "other", f"{raw!r} must be rejected as bare resistor value, got {info}"
        assert info["comp_hint"] is None
        assert info["parsed_value"] is None
        assert info["extra"].get("bare_int") == int(raw)
        assert info["extra"].get("clipped_refdes_candidate") is True

    # Bare decimals >= 10 without unit (DC bias voltages on grayscale scans) must be rejected
    for dec_raw in ("41.2", "38.7", "133.0", "10.7", "14.2", "41.8"):
        info = classify_text_token(dec_raw)
        assert info["role"] == "other", f"Bare decimal {dec_raw!r} leaked as value: {info}"
        assert info["parsed_value"] is None

    # Split electrolytic cap voltage denominators ('/25', '/16', '/35', '/50', '/63') must stay 'other'
    for slash_v in ("/25", "/16", "/35", "/50", "/63", "/25V"):
        info = classify_text_token(slash_v)
        assert info["role"] == "other", f"Split cap voltage {slash_v!r} leaked as value: {info}"
        assert info["extra"].get("cap_voltage_rating_fragment") is True

    # Standard vintage E24 + trimmer bare integers must still be accepted
    accepted_e24 = ["10", "22", "47", "50", "68", "100", "220", "250", "390", "470", "500", "1000"]
    for raw in accepted_e24:
        info = classify_text_token(raw)
        assert info["role"] == "value", f"Standard E24 bare int {raw!r} should be accepted, got {info}"
        assert info["comp_hint"] is None
        assert info["parsed_value"] == pytest.approx(float(raw))
        assert info["extra"].get("is_bare_e24") is True

    # Adjacent electrolytic cap voltage guard: bare '16' or '50' right beside '47uF' / '10/' must be demoted
    el_r = DetectedElement(id="r1", comp_type="res", bbox=(200, 100, 50, 22), cx=225.0, cy=111.0)
    el_c = DetectedElement(id="c1", comp_type="polcap", bbox=(120, 100, 24, 34), cx=132.0, cy=117.0)
    toks = [
        AnnotatedTextToken("47u", "47uF", 160.0, 96.0, (144, 86, 32, 20), 0.90, "value", "polcap", 47e-6),
        AnnotatedTextToken("16", "16", 174.0, 118.0, (164, 108, 22, 20), 0.85, "value", None, 16.0),
        AnnotatedTextToken("R10", "R10", 225.0, 82.0, (210, 72, 32, 18), 0.92, "refdes", "res"),
    ]
    ann_els, _, _ = annotate_elements_with_ocr([el_r, el_c], toks)
    r_out = next(e for e in ann_els if e.id == "r1")
    assert r_out.value is None, f"Cap rating '16' adjacent to '47uF' leaked onto resistor: {r_out.value!r}"


def test_expanded_vintage_resistor_and_potentiometer_grammar():
    """Verify unhyphenated pot tapers, Japanese wattage prefixes, Toshiba fusible resistors, and safe guards."""
    cases = [
        # Unhyphenated & hyphenated potentiometer tapers
        ("10KB", "10k", 1e4, "res", "pot_taper", "B"),
        ("50KA", "50k", 5e4, "res", "pot_taper", "A"),
        ("100KB", "100k", 1e5, "res", "pot_taper", "B"),
        ("250KA", "250k", 2.5e5, "res", "pot_taper", "A"),
        ("10KC", "10k", 1e4, "res", "pot_taper", "C"),
        ("500KB", "500k", 5e5, "res", "pot_taper", "B"),
        ("1MB", "1Meg", 1e6, "res", "pot_taper", "B"),
        ("50KW", "50k", 5e4, "res", "pot_taper", "W"),
        ("10K-B", "10k", 1e4, "res", "pot_taper", "B"),
        ("100-B", "100", 100.0, "res", "pot_taper", "B"),
        # Japanese power-resistor wattage prefixes
        ("5P0.47", "0.47", 0.47, "res", "wattage", "5W"),
        ("2P390", "390", 390.0, "res", "wattage", "2W"),
        ("2P10", "10", 10.0, "res", "wattage", "2W"),
        ("2P22", "22", 22.0, "res", "wattage", "2W"),
        ("1P4.7", "4.7", 4.7, "res", "wattage", "1W"),
        ("1P47", "47", 47.0, "res", "wattage", "1W"),
        ("3P100", "100", 100.0, "res", "wattage", "3W"),
        ("1/2P2.2M", "2.2Meg", 2.2e6, "res", "wattage", "1/2W"),
        # Toshiba fusible / solid & parenthetical wattage resistors
        ("S100(1)", "100", 100.0, "res", "wattage", "1W"),
        ("SI00(I)", "100", 100.0, "res", "wattage", "1W"),
        ("S1K(1)", "1k", 1000.0, "res", "wattage", "1W"),
        ("S330(1)", "330", 330.0, "res", "wattage", "1W"),
        ("S220(1)", "220", 220.0, "res", "wattage", "1W"),
        ("1.5M(1/2)", "1.5Meg", 1.5e6, "res", "wattage", "1/2W"),
        ("150(5W)", "150", 150.0, "res", "wattage", "5W"),
    ]
    for raw, exp_text, exp_val, exp_hint, extra_k, extra_v in cases:
        info = classify_text_token(raw)
        assert info["role"] == "value", f"{raw!r} expected value, got {info}"
        assert info["text"] == exp_text, f"{raw!r} expected text {exp_text!r}, got {info['text']!r}"
        assert info["comp_hint"] == exp_hint, f"{raw!r} expected hint {exp_hint!r}, got {info['comp_hint']!r}"
        assert info["parsed_value"] == pytest.approx(exp_val, rel=1e-5)
        assert info["extra"].get(extra_k) == extra_v, f"{raw!r} extra mismatch: {info['extra']}"

    # Raw box extraction must NOT strip '(I)' on Toshiba 'SI00(I)' as an hFE rank tag
    raw_s = _extract_tokens_from_raw_box("SI00(I)", 10, 10, 80, 34, 0.85)
    assert len(raw_s) == 1 and raw_s[0].role == "value" and raw_s[0].text == "100" and raw_s[0].comp_hint == "res"

    # Guard: '10mA' stays current, NOT a pot taper; 'KB' / '10kb' / '.6K' / '.9K' / '1P104' are NOT resistor values
    ma = classify_text_token("10mA")
    assert ma["role"] == "value" and ma["comp_hint"] == "current" and ma["text"] == "10mA"
    assert classify_text_token("KB")["role"] == "other"
    assert classify_text_token("10kb")["role"] == "other"
    assert classify_text_token(".6K")["role"] == "other"
    assert classify_text_token(".9K")["role"] == "other"
    assert classify_text_token("1P104")["role"] == "other"
    assert classify_text_token("104R404")["role"] == "other"

    # Guard: single-digit RKM picofarad caps and plain pF values stay capacitors
    for cap_raw, exp_pf in (("2p2", 2.2e-12), ("4p7", 4.7e-12), ("33P", 33e-12), ("5P", 5e-12)):
        c_info = classify_text_token(cap_raw)
        assert c_info["role"] == "value" and c_info["comp_hint"] == "cap", f"{cap_raw!r} -> {c_info}"
        assert c_info["parsed_value"] == pytest.approx(exp_pf, rel=1e-4)

    # Toshiba part numbers noted in audit (including halftone-OCR HA11211 repairs)
    for pn_raw, exp_pn, exp_hint in (
        ("HA11211", "HA11211", "ic"),
        ("HA/1211", "HA11211", "ic"),
        ("HA1121I", "HA11211", "ic"),
        ("HA/211", "HA11211", "ic"),
        ("STK-463/2", "STK-463", "ic"),
        ("RC4558P-L", "RC4558P-L", "opamp2"),
        ("2SC941-Y", "2SC941-Y", "npn"),
    ):
        p_info = classify_text_token(pn_raw)
        assert p_info["role"] == "part_number" and p_info["text"] == exp_pn and p_info["comp_hint"] == exp_hint
        box_toks = _extract_tokens_from_raw_box(pn_raw, 10, 10, 120, 40, 0.85)
        assert any(t.role == "part_number" and t.text == exp_pn for t in box_toks), f"{pn_raw!r} -> {box_toks}"


def test_stage_local_clipped_refdes_recovery_and_e24_collision_promotion():
    """
    Verify:
      1. Non-E24 clipped RefDes '707' near R701..R720 recovers R707 on unlabeled resistor.
      2. E24-colliding bare integer '220' near R218..R225 when '10K' is present promotes to R220 + 10k.
      3. Works identically in both `annotate_elements_with_ocr` and `annotate_large_sheet_elements`.
    """
    # Case 1: Non-E24 '707' near R701..R720
    def _make_stage_700():
        els = [
            DetectedElement(id="r1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0),
            DetectedElement(id="r2", comp_type="res", bbox=(260, 100, 48, 22), cx=284.0, cy=111.0),
            DetectedElement(id="r3", comp_type="res", bbox=(420, 100, 48, 22), cx=444.0, cy=111.0),
            DetectedElement(id="r4", comp_type="res", bbox=(580, 100, 48, 22), cx=604.0, cy=111.0),
        ]
        toks = (
            _extract_tokens_from_raw_box("R701", 104, 72, 148, 92, 0.90)
            + _extract_tokens_from_raw_box("10K", 108, 128, 142, 148, 0.90)
            + _extract_tokens_from_raw_box("707", 268, 72, 302, 92, 0.85)
            + _extract_tokens_from_raw_box("33K", 268, 128, 302, 148, 0.88)
            + _extract_tokens_from_raw_box("R711", 424, 72, 468, 92, 0.90)
            + _extract_tokens_from_raw_box("68K", 428, 128, 462, 148, 0.90)
            + _extract_tokens_from_raw_box("R720", 584, 72, 628, 92, 0.90)
            + _extract_tokens_from_raw_box("4.7K", 584, 128, 624, 148, 0.90)
        )
        return els, toks

    for solver in (annotate_elements_with_ocr, annotate_large_sheet_elements):
        els, toks = _make_stage_700()
        ann, _, _ = solver(els, toks)
        by_id = {e.id: e for e in ann}
        assert by_id["r2"].refdes == "R707", f"{solver.__name__}: expected R707, got {by_id['r2'].refdes}"
        assert by_id["r2"].value == "33k"
        assert by_id["r2"].annotations.get("recovered_clipped_refdes") is True

    # Case 2: E24-colliding '220' near R218..R225 when explicit '10K' is present -> R220 + 10k!
    els_200 = [
        DetectedElement(id="a1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0),
        DetectedElement(id="a2", comp_type="res", bbox=(260, 100, 48, 22), cx=284.0, cy=111.0),
        DetectedElement(id="a3", comp_type="res", bbox=(420, 100, 48, 22), cx=444.0, cy=111.0),
    ]
    toks_200 = (
        _extract_tokens_from_raw_box("R218", 104, 72, 148, 92, 0.90)
        + _extract_tokens_from_raw_box("39K", 108, 128, 142, 148, 0.90)
        + _extract_tokens_from_raw_box("220", 268, 72, 302, 92, 0.85)
        + _extract_tokens_from_raw_box("10K", 268, 128, 302, 148, 0.90)
        + _extract_tokens_from_raw_box("R225", 424, 72, 468, 92, 0.90)
        + _extract_tokens_from_raw_box("4.7K", 424, 128, 464, 148, 0.90)
    )
    ann_200, _, _ = annotate_elements_with_ocr(els_200, toks_200)
    by_id_200 = {e.id: e for e in ann_200}
    assert by_id_200["a2"].refdes == "R220"
    assert by_id_200["a2"].value == "10k"

    # Case 3: E24 bare '220' with NO other value token nearby must stay resistance value '220'
    els_solo = [
        DetectedElement(id="s1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0),
        DetectedElement(id="s2", comp_type="res", bbox=(260, 100, 48, 22), cx=284.0, cy=111.0),
        DetectedElement(id="s3", comp_type="res", bbox=(420, 100, 48, 22), cx=444.0, cy=111.0),
    ]
    toks_solo = (
        _extract_tokens_from_raw_box("R218", 104, 72, 148, 92, 0.90)
        + _extract_tokens_from_raw_box("220", 268, 128, 302, 148, 0.85)
        + _extract_tokens_from_raw_box("R225", 424, 72, 468, 92, 0.90)
    )
    ann_solo, _, _ = annotate_elements_with_ocr(els_solo, toks_solo)
    s2_out = next(e for e in ann_solo if e.id == "s2")
    assert s2_out.refdes is None
    assert s2_out.value == "220"


def test_anti_same_id_duplication_overlapping_vs_distinct_tokens():
    """
    Never assign the same numeric ID as BOTH RefDes number and bare value from an overlapping
    seam-clipped duplicate ('R220' + overlapping '220'), while ALLOWING it when two physically
    separate OCR tokens exist ('R220' above and a distinct '220' below).
    """
    # 1. Overlapping seam-clipped duplicate ('R220' covering '220') -> deduped AND blocked in solver
    t_ref = AnnotatedTextToken("R220", "R220", 130.0, 82.0, (100, 72, 60, 20), 0.86, "refdes", "res")
    t_clip = AnnotatedTextToken("220", "220", 138.0, 82.0, (116, 72, 44, 20), 0.89, "value", None, 220.0)
    deduped = _dedup_local_tokens([t_clip, t_ref])
    assert len(deduped) == 1 and deduped[0].role == "refdes" and deduped[0].text == "R220"

    el_ov = DetectedElement(id="r_ov", comp_type="res", bbox=(105, 100, 50, 22), cx=130.0, cy=111.0)
    t_ref2 = AnnotatedTextToken("R220", "R220", 130.0, 82.0, (100, 72, 60, 20), 0.86, "refdes", "res")
    t_clip2 = AnnotatedTextToken("220", "220", 138.0, 82.0, (116, 72, 44, 20), 0.89, "value", None, 220.0)
    ann_ov, _, _ = annotate_elements_with_ocr([el_ov], [t_ref2, t_clip2])
    assert ann_ov[0].refdes == "R220"
    assert ann_ov[0].value is None, f"Overlapping clipped '220' leaked onto R220 as value: {ann_ov[0].value!r}"

    # 2. Two physically distinct tokens ('R220' at y=72 and separate '220' at y=132) -> BOTH allowed!
    el_sep = DetectedElement(id="r_sep", comp_type="res", bbox=(105, 100, 50, 22), cx=130.0, cy=111.0)
    t_ref_sep = AnnotatedTextToken("R220", "R220", 130.0, 82.0, (100, 72, 60, 20), 0.90, "refdes", "res")
    t_val_sep = AnnotatedTextToken("220", "220", 130.0, 142.0, (110, 132, 40, 20), 0.88, "value", None, 220.0)
    ann_sep, _, _ = annotate_elements_with_ocr([el_sep], [t_ref_sep, t_val_sep])
    assert ann_sep[0].refdes == "R220"
    assert ann_sep[0].value == "220"


def test_contextual_rkm_subohm_disambiguation():
    """
    European RKM sub-ohm 'R47' -> '0.47' beside high-series 'R721' / 'R105', while preserving
    'R47' as a true RefDes in low-series R1..R99 stages.
    """
    # High-series R7xx: R721 + R47 right next to same resistor -> R721 = 0.47
    els_hi = [
        DetectedElement(id="r1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0),
        DetectedElement(id="r2", comp_type="res", bbox=(260, 100, 48, 22), cx=284.0, cy=111.0),
    ]
    toks_hi = (
        _extract_tokens_from_raw_box("R721", 104, 66, 148, 86, 0.88)
        + _extract_tokens_from_raw_box("R47", 108, 124, 144, 142, 0.90)  # closer than R721!
        + _extract_tokens_from_raw_box("R723", 264, 68, 308, 88, 0.88)
        + _extract_tokens_from_raw_box("10K", 268, 126, 302, 144, 0.90)
    )
    ann_hi, _, _ = annotate_elements_with_ocr(els_hi, toks_hi)
    by_id = {e.id: e for e in ann_hi}
    assert by_id["r1"].refdes == "R721"
    assert by_id["r1"].value == "0.47"
    assert by_id["r2"].refdes == "R723"
    assert by_id["r2"].value == "10k"

    # Low-series R45..R48: R47 MUST stay RefDes 'R47'
    els_lo = [
        DetectedElement(id="l1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0),
        DetectedElement(id="l2", comp_type="res", bbox=(240, 100, 48, 22), cx=264.0, cy=111.0),
        DetectedElement(id="l3", comp_type="res", bbox=(380, 100, 48, 22), cx=404.0, cy=111.0),
    ]
    toks_lo = (
        _extract_tokens_from_raw_box("R46", 106, 72, 142, 92, 0.90)
        + _extract_tokens_from_raw_box("10K", 106, 128, 142, 148, 0.90)
        + _extract_tokens_from_raw_box("R47", 246, 72, 282, 92, 0.90)
        + _extract_tokens_from_raw_box("22K", 246, 128, 282, 148, 0.90)
        + _extract_tokens_from_raw_box("R48", 386, 72, 422, 92, 0.90)
        + _extract_tokens_from_raw_box("47K", 386, 128, 422, 148, 0.90)
    )
    ann_lo, _, _ = annotate_elements_with_ocr(els_lo, toks_lo)
    by_lo = {e.id: e for e in ann_lo}
    assert by_lo["l2"].refdes == "R47"
    assert by_lo["l2"].value == "22k"


def test_joint_dual_token_stack_scoring_and_explicit_unit_preference():
    """
    Verify:
      1. Explicit-unit resistor value ('10K') beats closer stray bare E24 integer ('22').
      2. Tightly stacked `(R309, 220)` and `(R310, 10K)` pairs bind cleanly without cross-swapping.
    """
    # 1. Explicit-unit preference over stray bare E24 integer
    el = DetectedElement(id="r1", comp_type="res", bbox=(100, 100, 48, 22), cx=124.0, cy=111.0)
    toks_pref = (
        _extract_tokens_from_raw_box("R10", 108, 72, 142, 90, 0.92)
        + _extract_tokens_from_raw_box("22", 156, 102, 182, 120, 0.85)    # 14px away, unanchored bare E24
        + _extract_tokens_from_raw_box("10K", 106, 144, 142, 162, 0.90)  # 33px away, explicit-unit res
    )
    ann_p, _, _ = annotate_elements_with_ocr([el], toks_pref)
    assert ann_p[0].refdes == "R10"
    assert ann_p[0].value == "10k", f"Stray bare '22' stole value from explicit '10K': {ann_p[0].value!r}"

    # 2. Tight stacked `(R309, 220)` and `(R310, 10K)` beside neighboring resistors without cross-swap
    els_pair = [
        DetectedElement(id="ra", comp_type="res", bbox=(100, 140, 48, 22), cx=124.0, cy=151.0),
        DetectedElement(id="rb", comp_type="res", bbox=(196, 140, 48, 22), cx=220.0, cy=151.0),
    ]
    toks_pair = (
        _extract_tokens_from_raw_box("R309", 104, 82, 148, 100, 0.90)
        + _extract_tokens_from_raw_box("220", 108, 106, 144, 124, 0.88)
        + _extract_tokens_from_raw_box("R310", 200, 82, 244, 100, 0.90)
        + _extract_tokens_from_raw_box("10K", 204, 106, 240, 124, 0.90)
    )
    ann_pair, _, _ = annotate_elements_with_ocr(els_pair, toks_pair)
    by_p = {e.id: e for e in ann_pair}
    assert by_p["ra"].refdes == "R309" and by_p["ra"].value == "220"
    assert by_p["rb"].refdes == "R310" and by_p["rb"].value == "10k"


def test_red_ink_dc_bias_voltage_rejection_synthetic_and_real():
    """
    Verify color-aware red-ink DC bias voltage rejection on:
      1. Synthetic red-on-white + black-on-white schematic (including fused black+red line).
      2. Grayscale-stored-as-BGR control (must NEVER falsely reject black values!).
      3. Real Yamaha CR-620 (`tr_18`) and Toshiba SA-725 (`toshiba_tr_h07`) color crops.
    """
    # 1. Synthetic white canvas with black component labels and RED DC bias voltage callouts
    canvas = np.full((420, 760, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Black component labels
    cv2.putText(canvas, "R701", (40, 80), font, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "10K", (40, 130), font, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "220", (40, 190), font, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    # Red DC bias voltages (BGR = (30, 30, 220))
    red = (30, 30, 220)
    cv2.putText(canvas, "41.2", (260, 80), font, 0.9, red, 2, cv2.LINE_AA)
    cv2.putText(canvas, "30V", (260, 140), font, 0.9, red, 2, cv2.LINE_AA)
    cv2.putText(canvas, "-2.9", (260, 200), font, 0.9, red, 2, cv2.LINE_AA)
    cv2.putText(canvas, "0.6", (260, 260), font, 0.9, red, 2, cv2.LINE_AA)
    cv2.putText(canvas, "0V", (440, 80), font, 0.9, red, 2, cv2.LINE_AA)
    cv2.putText(canvas, "29.5V", (440, 140), font, 0.9, red, 2, cv2.LINE_AA)
    # Fused same-line black RefDes + red DC voltage ('R104  14.5V')
    cv2.putText(canvas, "R104", (40, 320), font, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "14.5V", (130, 320), font, 0.9, red, 2, cv2.LINE_AA)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    binary = (gray < 200).astype(np.uint8) * 255

    toks_color, _ = extract_ocr_tokens(gray, binary, bgr=canvas)
    by_txt = {t.text: t for t in toks_color}

    # Black labels preserved with their proper electronics roles
    assert "R701" in by_txt and by_txt["R701"].role == "refdes"
    assert "10k" in by_txt and by_txt["10k"].role == "value" and by_txt["10k"].comp_hint == "res"
    assert "220" in by_txt and by_txt["220"].role == "value"
    assert "R104" in by_txt and by_txt["R104"].role == "refdes"

    # Every red DC voltage reading is kept in ocr_tokens (for ic_pin_extractor) with role='other' & is_red_ink=True
    red_tagged = [t for t in toks_color if getattr(t, "extra", {}).get("is_red_ink")]
    red_texts = {t.text.upper() for t in red_tagged}
    for expected_red in ("41.2", "30V", "0.6", "29.5V"):
        assert expected_red in red_texts, f"Expected red DC voltage {expected_red!r} tagged is_red_ink, got {red_texts}"
    for rt in red_tagged:
        assert rt.role == "other", f"Red DC voltage {rt.text!r} must have role='other', got {rt.role!r}"
        assert getattr(rt, "extra", {}).get("dc_voltage_note") is True
        assert rt.parsed_value is None

    # Also verify extract_local_ocr_for_elements(..., bgr=canvas) filters red DC voltages
    dummy_el = DetectedElement(id="e1", comp_type="res", bbox=(200, 120, 48, 22), cx=224.0, cy=131.0)
    local_toks = extract_local_ocr_for_elements(gray, binary, [dummy_el], bgr=canvas, max_workers=1)
    local_red = [t for t in local_toks if getattr(t, "extra", {}).get("is_red_ink")]
    assert len(local_red) >= 3, f"Expected >=3 red DC voltage tokens filtered in local OCR, got {local_red}"
    assert all(t.role == "other" for t in local_red)

    # 2. Grayscale control: same text rendered in pure grayscale BGR must NOT be flagged as red ink
    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    toks_gray, _ = extract_ocr_tokens(gray, binary, bgr=gray_bgr)
    assert not any(getattr(t, "extra", {}).get("is_red_ink") for t in toks_gray)

    # 3. Real Yamaha CR-620 & Toshiba SA-725 color crops
    yamaha_tr18 = YAMAHA_TILE_DIR / "tr_18_driver_upper_ic701_ic703.png"
    if yamaha_tr18.is_file():
        y_bgr = cv2.imread(str(yamaha_tr18))
        y_gray, y_bin, _, _, y_dense = _preprocess_vintage_image(y_bgr, CVOptions(auto_deskew=False))
        y_toks, _ = extract_ocr_tokens(y_gray, y_bin, is_dense_sheet=y_dense, bgr=y_bgr)
        y_red = [t for t in y_toks if getattr(t, "extra", {}).get("is_red_ink")]
        y_red_txts = {t.text for t in y_red}
        assert len(y_red) >= 6, f"Expected >=6 red DC voltages on Yamaha tr_18, got {y_red_txts}"
        assert {"38.7", "41.2", "0.6"}.issubset(y_red_txts), f"Missing key Yamaha red voltages in {y_red_txts}"
        assert all(t.role == "other" for t in y_red)
        # Black resistor values must survive untouched
        y_res_vals = {t.text for t in y_toks if t.role == "value" and t.comp_hint == "res"}
        assert {"10k", "33k", "68k", "390", "4.7k"}.issubset(y_res_vals), f"Got {y_res_vals}"

    toshiba_h07 = TOSHIBA_TILE_DIR / "toshiba_tr_h07_pwr_stk463_l_top.png"
    if toshiba_h07.is_file():
        t_bgr = cv2.imread(str(toshiba_h07))
        t_gray, t_bin, _, _, t_dense = _preprocess_vintage_image(t_bgr, CVOptions(auto_deskew=False))
        t_toks, _ = extract_ocr_tokens(t_gray, t_bin, is_dense_sheet=t_dense, bgr=t_bgr)
        t_red = [t for t in t_toks if getattr(t, "extra", {}).get("is_red_ink")]
        t_red_txts = {t.text.upper() for t in t_red}
        assert "29.5V" in t_red_txts or "30V" in t_red_txts, f"Expected Toshiba red voltage in {t_red_txts}"
        assert all(t.role == "other" for t in t_red)


@pytest.mark.skipif(
    not (YAMAHA_TILE_DIR / "tr_18_driver_upper_ic701_ic703.png").is_file(),
    reason="Yamaha CR-620 tiles not present",
)
def test_real_yamaha_tiles_vr701_power_resistors_and_no_cap_rating_leak():
    """
    End-to-end verification on real Yamaha CR-620 tiles:
      - `tr_18_driver_upper_ic701_ic703.png`: VR701 gets '10k' (NOT '707'!), R717 gets '390' from '2P390'.
      - `val_02_mpx_ic201.png`: zero '25' cap-rating leak onto resistors, R225 recovered from clipped '225'.
      - `tr_21_driver_l701_out_upper.png`: R721/R723 parse '5P0.47' (~0.47Ω) and R725 parses '1P4.7' (4.7Ω).
    """
    def _assert_no_non_e24_bare_res(comps, label: str):
        bad = []
        for c in comps:
            if c.type not in ("res", "varres"):
                continue
            v = (c.value or "").strip()
            if re.fullmatch(r"\d+(?:\.\d+)?", v):
                fv = float(v)
                iv = int(round(fv))
                if abs(fv - iv) > 1e-6:
                    if fv >= 10.0:
                        bad.append((c.refdes, v))
                elif iv >= 10 and iv not in _E24_BARE_RES_VALS:
                    bad.append((c.refdes, v))
        assert not bad, f"{label} has non-E24/decimal>=10 bare resistor values: {bad}"

    # 1. Yamaha Power Driver (tr_18): VR701='10k' (now classified as varres, not '707'), R717='390' (from '2P390')
    p_tr18 = YAMAHA_TILE_DIR / "tr_18_driver_upper_ic701_ic703.png"
    res18 = extract_schematic_from_gif(p_tr18.read_bytes(), filename=p_tr18.name, options=CVOptions())
    comps18 = res18["schematic"].components
    _assert_no_non_e24_bare_res(comps18, "Yamaha tr_18")
    by_ref18 = {(c.refdes or "").upper(): c for c in comps18 if c.type in ("res", "varres")}
    assert "VR701" in by_ref18 and by_ref18["VR701"].value == "10k" and by_ref18["VR701"].type == "varres", (
        f"VR701 wrong: {by_ref18.get('VR701')}"
    )
    assert "R717" in by_ref18 and by_ref18["R717"].value == "390", f"R717 wrong: {by_ref18.get('R717')}"

    # 2. Yamaha MPX (val_02): no '25' cap-rating leak, R225 recovered
    p_v02 = YAMAHA_TILE_DIR / "val_02_mpx_ic201.png"
    if p_v02.is_file():
        res02 = extract_schematic_from_gif(p_v02.read_bytes(), filename=p_v02.name, options=CVOptions())
        comps02 = res02["schematic"].components
        _assert_no_non_e24_bare_res(comps02, "Yamaha val_02")
        res02_list = [c for c in comps02 if c.type == "res"]
        assert all((c.value or "").strip() != "25" for c in res02_list), "Cap rating '25' leaked onto resistor!"
        by_ref02 = {(c.refdes or "").upper(): c for c in res02_list}
        assert "R225" in by_ref02, f"Expected clipped '225' recovered as R225 in {sorted(by_ref02)}"

    # 3. Yamaha Power Output (tr_21): 5P0.47 -> 0.47Ω, 1P4.7 -> 4.7Ω
    p_tr21 = YAMAHA_TILE_DIR / "tr_21_driver_l701_out_upper.png"
    if p_tr21.is_file():
        res21 = extract_schematic_from_gif(p_tr21.read_bytes(), filename=p_tr21.name, options=CVOptions())
        comps21 = res21["schematic"].components
        _assert_no_non_e24_bare_res(comps21, "Yamaha tr_21")
        by_ref21 = {(c.refdes or "").upper(): c for c in comps21 if c.type == "res"}
        assert "R721" in by_ref21 and parse_spice_value(by_ref21["R721"].value) == pytest.approx(0.47, rel=1e-2)
        assert "R723" in by_ref21 and parse_spice_value(by_ref21["R723"].value) == pytest.approx(0.47, rel=1e-2)
        assert "R725" in by_ref21 and parse_spice_value(by_ref21["R725"].value) == pytest.approx(4.7, rel=1e-2)


@pytest.mark.skipif(not SX550_PATH.is_file(), reason="Full Pioneer SX-550 scan not present")
def test_real_pioneer_sx550_zero_non_e24_resistor_errors_and_all_28_part_numbers():
    """
    Full-sheet Pioneer SX-550 (`pioneer_sx550.png`) regression & accuracy gate:
      - ZERO non-E24 bare-integer resistor values (baseline had 7: R57=23, R81=38, R88=42,
        R104=34, R127=94, R189=58, R182=600).
      - All 28/28 printed Pioneer SX-550 part numbers remain matched!
    """
    res = extract_schematic_from_gif(SX550_PATH.read_bytes(), filename=SX550_PATH.name, options=CVOptions())
    comps = res["schematic"].components

    bad_res = []
    for c in comps:
        if c.type != "res":
            continue
        v = (c.value or "").strip()
        if re.fullmatch(r"\d+(?:\.\d+)?", v):
            fv = float(v)
            iv = int(round(fv))
            if abs(fv - iv) > 1e-6:
                if fv >= 10.0:
                    bad_res.append((c.refdes, v))
            elif iv >= 10 and iv not in _E24_BARE_RES_VALS:
                bad_res.append((c.refdes, v))

    assert bad_res == [], f"Pioneer SX-550 still has non-E24 bare resistor errors: {bad_res}"

    comp_pns = Counter((c.part_number or "").upper() for c in comps if c.part_number)
    printed_sx550_parts = [
        "2SK55", "2SC535", "2SC461", "HA1137", "HA1138", "HA1156W-P",
        "2SC945", "2SC945A", "2SA725", "2SC1312", "TA7136P", "2SK30AW",
        "2SA733", "2SC1438", "2SC1211", "2SA697", "2SD526", "2SB596",
        "2SD313", "2SA816", "2SA798", "WZ-140", "STV3H", "1S2473",
        "1S1886", "BZ-320", "ERC01-02", "W06A",
    ]
    missing = [p for p in printed_sx550_parts if comp_pns.get(p, 0) == 0]
    assert missing == [], f"Expected 28/28 Pioneer SX-550 part numbers intact, missing: {missing}"
