"""Unit tests for generic, data-driven and scale-relative OCR normalization & association rules."""

from __future__ import annotations

from typing import List

import pytest

from backend.ocr.associate import (
    _auto_scale_search_radius,
    _compatibility_weight,
    _refine_comp_type_from_evidence,
    annotate_elements_with_ocr,
)
from backend.ocr.associate_res import _res_series_neighborhood_radius
from backend.ocr.classify import _repair_e24_digit_confusion, classify_text_token, parse_shared_legend
from backend.ocr.extract import _merge_split_tokens, _rescue_clipped_part_numbers
from backend.ocr.large_sheet import (
    _PnRadii,
    _large_sheet_radii,
    _propagate_dual_transistor_packages,
    annotate_large_sheet_elements,
)
from backend.ocr.repair import _repair_noisy_refdes_pair, _repair_part_number_ocr
from backend.recognition.core import Element, IcInfo
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.ocr.schematic_ocr_engine import (
    DEFAULT_COARSE_MIN_BOX_RATIO,
    DEFAULT_COARSE_MIN_IMAGE_RATIO,
    YoloTextDetector,
)


# ---------------------------------------------------------------------------
# 1. Generic E24 single-digit OCR confusion & declarative RefDes prefix repair
# ---------------------------------------------------------------------------


def test_generic_e24_single_digit_ocr_confusion():
    """Unique single-digit OCR-confusion neighbors snap into E24; ambiguous, protected, and E24 values stay intact."""
    # Unique single-digit OCR confusions -> E24
    for raw, exp_text in (
        ("55K", "56k"),
        ("5.5K", "5.6k"),
        ("550K", "560k"),
        ("5.5M", "5.6Meg"),
        ("66K", "56k"),
        ("63K", "68k"),
        ("4.8K", "4.3k"),
        ("3.5K", "3.6k"),
        ("8.6K", "3.6k"),
        ("8.9K", "3.9k"),
    ):
        info = classify_text_token(raw)
        assert info["role"] == "value" and info["text"] == exp_text, f"{raw!r} -> {info}"

    # Ambiguous non-E24 mantissas (multiple E24 neighbors) must NOT be rewritten
    assert _repair_e24_digit_confusion("38K") == "38K"
    assert _repair_e24_digit_confusion("76K") == "76K"

    # Protected round / trimmer / potentiometer values must NOT be rewritten
    for protected in ("25K", "50K", "60K", "70K", "80K", "250K", "500K", "50KB", "455K"):
        info = classify_text_token(protected)
        assert info["role"] == "value"
        assert info["text"].lower().startswith(protected.rstrip("KkMmBb").lower()), f"{protected!r} -> {info}"

    # Standard E24 values pass through unchanged
    for e24 in ("10K", "4.7K", "56K", "68K", "82K", "91K", "2.2M"):
        assert _repair_e24_digit_confusion(e24) == e24


def test_declarative_refdes_prefix_confusion():
    """Declarative multi-letter RefDes prefix confusions (GF -> CF) work without leaking onto non-RefDes tokens."""
    for raw, exp in (("GF104", "CF104"), ("GF02", "CF02"), ("CF104", "CF104")):
        info = classify_text_token(raw)
        assert info["role"] == "refdes" and info["text"] == exp and info["comp_hint"] == "crystal"
    assert classify_text_token("G100")["role"] != "refdes"


# ---------------------------------------------------------------------------
# 2. Lexicon-derived hyphen preservation, glued tails, and generic RefDes pairs
# ---------------------------------------------------------------------------


def test_lexicon_derived_hyphen_preservation_and_glued_tails():
    """Hyphenated known parts preserve hyphens via _KNOWN_PART_HINTS; glued tails strip generically."""
    # Known hyphenated parts & clipped prefixes preserved (not stripped by sub-unit '-d' rule)
    assert _repair_part_number_ocr("WZ-140") == "WZ-140"
    assert _repair_part_number_ocr("BZ-320") == "BZ-320"
    assert _repair_part_number_ocr("ERC01-02") == "ERC01-02"
    assert _repair_part_number_ocr("M4C-41") == "M4C-41"
    assert _repair_part_number_ocr("M4C-4") == "M4C-4"
    assert _repair_part_number_ocr("S1B01-02") == "S1B01-02"
    assert _repair_part_number_ocr("EQA01-06R") == "EQA01-06R"
    assert _repair_part_number_ocr("TA-7054P") == "TA-7054P"
    assert _repair_part_number_ocr("STV-3") == "STV-3"

    # Sub-unit '-1'/'-2' stripped when base is a valid part and NOT a hyphenated family stem
    assert _repair_part_number_ocr("2SC1815-1") == "2SC1815"
    assert _repair_part_number_ocr("STK-463-1") == "STK-463"
    assert _repair_part_number_ocr("TA-7054P-1") == "TA-7054P"

    # Declarative glued tails across diverse families (no single-part special cases)
    for raw, exp in (
        ("WZ1300R", "WZ-130"),
        ("WZ130or", "WZ-130"),
        ("W06COR", "W06C"),
        ("2SD7340R", "2SD734"),
        ("1N4007OR", "1N4007"),
        ("STK-463/2", "STK-463"),
        ("STV3HX", "STV3H"),
        ("2SC1438K", "2SC1438"),
        ("1S1886K4", "1S1886"),
        ("M4C-415", "M4C-41"),
    ):
        assert _repair_part_number_ocr(raw) == exp, f"{raw!r} -> {_repair_part_number_ocr(raw)!r}"

    # Non-parts ending in OR/X/K must never become part numbers
    for noise in ("SELECTOR", "MONITOR", "RESISTOR", "CAPACITOR"):
        assert classify_text_token(noise)["role"] != "part_number"


def test_generic_noisy_refdes_pair_up_to_999_and_glued_shared_legend():
    """RefDes pair repair works generically across 1..999 (no 80 cap) and TR/ZD/CR/Q/D prefixes."""
    cases = [
        ("Qs, Q6", ["Q5", "Q6"]),
        ("Q10s, Q106", ["Q105", "Q106"]),
        ("D80s, D804", ["D803", "D804"]),
        ("Q70n, Q708", ["Q707", "Q708"]),
        ("TR20s, TR206", ["Q205", "Q206"]),
        ("D998, D99g", ["D998", "D999"]),
        ("Dr~ D10", ["D7", "D8", "D9", "D10"]),
    ]
    for raw, exp in cases:
        refs, _ = _repair_noisy_refdes_pair(raw)
        assert refs == exp, f"{raw!r} -> {refs}"

    # Generic glued shared legends across JEDEC / Pro-Electron / JIS families
    leg1 = parse_shared_legend("D1, D21N4148")
    assert leg1 is not None and leg1["refdes_list"] == ["D1", "D2"] and leg1["part_number"] == "1N4148"
    leg2 = parse_shared_legend("Q101, Q102BC547")
    assert leg2 is not None and leg2["refdes_list"] == ["Q101", "Q102"] and leg2["part_number"] == "BC547"
    leg3 = parse_shared_legend("Ds, DeW06A")
    assert leg3 is not None and leg3["refdes_list"] == ["D5", "D6"] and leg3["part_number"] == "W06A"
    leg4 = parse_shared_legend("Q1, Q22SC1815")
    assert leg4 is not None and leg4["refdes_list"] == ["Q1", "Q2"] and leg4["part_number"] == "2SC1815"


# ---------------------------------------------------------------------------
# 3. Generic stacked two-line merge & unified clipped part-number completion
# ---------------------------------------------------------------------------


def test_generic_stacked_two_line_part_number_merge():
    """Stacked two-line merge works across all known part families without hardcoding PC+16C."""
    for top, bot, exp_pn, exp_hint in (
        ("PC", "16C", "uPC16C", "ic"),
        ("uPC", "16C", "uPC16C", "ic"),
        ("HA", "1137", "HA1137", "ic"),
        ("STK", "463", "STK-463", "ic"),
        ("2SC", "1815", "2SC1815", "npn"),
        ("NE", "5532", "NE5532", "opamp2"),
    ):
        t_top = AnnotatedTextToken(top, top, 120.0, 100.0, (100, 90, 40, 20), 0.90, "other", None)
        t_bot = AnnotatedTextToken(bot, bot, 122.0, 126.0, (98, 116, 48, 20), 0.92, "other", None)
        merged = _merge_split_tokens([t_top, t_bot])
        assert len(merged) == 1, f"{top}+{bot} failed to merge: {merged}"
        assert merged[0].role == "part_number"
        assert merged[0].text == exp_pn
        assert merged[0].comp_hint == exp_hint

    # Unrelated stacked noise must NOT merge
    t_tp = AnnotatedTextToken("TP", "TP", 120.0, 100.0, (100, 90, 30, 20), 0.90, "other", None)
    t_num = AnnotatedTextToken("101", "101", 120.0, 126.0, (100, 116, 36, 20), 0.90, "other", None)
    unmerged = _merge_split_tokens([t_tp, t_num])
    assert len(unmerged) == 2


def test_generic_edge_clipped_part_number_completion():
    """Unified edge-clipped part completion handles arbitrary known-part families while rejecting real RefDes & ambiguous prefixes."""
    tok_left_jis = AnnotatedTextToken("C380A", "C380A", 30.0, 100.0, (2, 90, 56, 20), 0.90, "refdes", "cap")
    tok_left_dio = AnnotatedTextToken("S2473", "S2473", 30.0, 160.0, (1, 150, 56, 20), 0.90, "other", None)
    tok_left_cap = AnnotatedTextToken("C307", "C307", 30.0, 220.0, (2, 210, 48, 20), 0.92, "refdes", "cap")
    tok_right_ic = AnnotatedTextToken("HA120", "HA120", 970.0, 100.0, (942, 90, 56, 20), 0.90, "other", None)
    tok_right_bjt = AnnotatedTextToken("2SC181", "2SC181", 968.0, 160.0, (938, 150, 60, 20), 0.90, "other", None)
    tok_right_amb = AnnotatedTextToken("2N54", "2N54", 974.0, 220.0, (950, 210, 48, 20), 0.90, "other", None)

    toks = [tok_left_jis, tok_left_dio, tok_left_cap, tok_right_ic, tok_right_bjt, tok_right_amb]
    _rescue_clipped_part_numbers(None, toks, w=1000)

    assert tok_left_jis.role == "part_number" and tok_left_jis.text == "2SC380A" and tok_left_jis.comp_hint == "npn"
    assert tok_left_dio.role == "part_number" and tok_left_dio.text == "1S2473" and tok_left_dio.comp_hint == "diode"
    assert tok_left_cap.role == "refdes" and tok_left_cap.text == "C307"
    assert tok_right_ic.role == "part_number" and tok_right_ic.text == "HA120" and tok_right_ic.comp_hint == "ic"
    assert tok_right_bjt.role == "part_number" and tok_right_bjt.text == "2SC181" and tok_right_bjt.comp_hint == "npn"
    assert tok_right_amb.role == "other"  # 2N54 matches pnp + njf + pjf -> ambiguous


# ---------------------------------------------------------------------------
# 4. Continuous scale-relative geometry & declarative cross-family affinities
# ---------------------------------------------------------------------------


def test_auto_scale_search_radius_continuous_and_monotonic():
    """Search radius scales continuously across all DPIs with zero step-function cliff at 58px."""
    radii: List[float] = []
    for span in range(20, 141, 2):
        els = [
            Element(id=f"r{i}", comp_type="res", bbox=(100 * i, 100, span, max(10, span // 2)), cx=100.0 * i + span / 2, cy=110.0)
            for i in range(6)
        ]
        radii.append(_auto_scale_search_radius(els, 95.0, False))

    for prev, cur in zip(radii, radii[1:]):
        assert cur >= prev, f"Non-monotonic radius: {prev} -> {cur}"
        assert cur - prev <= 6.0, f"Step discontinuity detected: {prev} -> {cur}"
    assert radii[0] == 95.0
    assert radii[-1] == 340.0


def test_declarative_cross_family_compatibility_table():
    """Declarative cross-family table handles T*->crystal, Q*->ic/opamp, IC*->opamp while blocking TC*->crystal."""
    xtal = Element(id="x1", comp_type="crystal", bbox=(100, 100, 40, 20), cx=120.0, cy=110.0)
    ic = Element(id="u1", comp_type="ic", bbox=(100, 100, 120, 120), cx=160.0, cy=160.0)
    op = Element(id="u2", comp_type="opamp2", bbox=(100, 100, 80, 80), cx=140.0, cy=140.0)

    t_t103 = AnnotatedTextToken("T103", "T103", 120.0, 80.0, (100, 70, 40, 20), 0.95, "refdes", "transformer")
    t_tc1 = AnnotatedTextToken("TC1", "TC1", 120.0, 80.0, (100, 70, 40, 20), 0.95, "refdes", "varcap")
    t_q103 = AnnotatedTextToken("Q103", "Q103", 160.0, 80.0, (140, 70, 40, 20), 0.95, "refdes", "npn")
    t_ic1 = AnnotatedTextToken("IC1", "IC1", 140.0, 80.0, (120, 70, 40, 20), 0.95, "refdes", "ic")

    assert _compatibility_weight(t_t103, xtal) == pytest.approx(0.78)
    assert _compatibility_weight(t_tc1, xtal) is None
    assert _compatibility_weight(t_q103, ic) == pytest.approx(0.78)
    assert _compatibility_weight(t_q103, op) == pytest.approx(0.78)
    assert _compatibility_weight(t_ic1, op) == pytest.approx(0.72)


def test_generic_confused_diode_refdes_recovery():
    """Leading '0'/'O' -> 'D' diode RefDes recovery works across 1-3 digits and protects diode drop '07'."""
    els = [
        Element(id="d1", comp_type="zener", bbox=(100, 100, 36, 40), cx=118.0, cy=120.0),
        Element(id="d2", comp_type="diode", bbox=(300, 100, 36, 40), cx=318.0, cy=120.0),
        Element(id="d3", comp_type="diode", bbox=(500, 100, 36, 40), cx=518.0, cy=120.0),
        Element(id="d4", comp_type="diode", bbox=(700, 100, 36, 40), cx=718.0, cy=120.0),
    ]
    toks = [
        AnnotatedTextToken("0807", "0807", 118.0, 78.0, (98, 68, 40, 20), 0.85, "other", None),
        AnnotatedTextToken("O5", "O5", 318.0, 78.0, (304, 68, 28, 20), 0.85, "other", None),
        AnnotatedTextToken("012A", "012A", 518.0, 78.0, (498, 68, 40, 20), 0.85, "other", None),
        AnnotatedTextToken("07", "07", 718.0, 78.0, (704, 68, 28, 20), 0.85, "other", None),  # possible 0.7V drop
    ]
    ann, _, _ = annotate_elements_with_ocr(els, toks)
    by_id = {e.id: e for e in ann}
    assert by_id["d1"].refdes == "D807"
    assert by_id["d2"].refdes == "D5"
    assert by_id["d3"].refdes == "D12A"
    assert by_id["d4"].refdes is None


def test_scale_relative_resistor_series_dual_bjt_and_stereo_mirror():
    """Resistor-series radius, dual-package pairing, margin BJT fallback, and stereo-mirror reach all scale with DPI."""
    # 1. Resistor-series neighborhood scales linearly with symbol span
    els_1x = [Element(id=f"r{i}", comp_type="res", bbox=(i * 100, 0, 44, 20), cx=i * 100 + 22.0, cy=10.0) for i in range(4)]
    els_2x = [Element(id=f"r{i}", comp_type="res", bbox=(i * 200, 0, 88, 40), cx=i * 200 + 44.0, cy=20.0) for i in range(4)]
    assert _res_series_neighborhood_radius(els_2x) == pytest.approx(2.0 * _res_series_neighborhood_radius(els_1x))

    # 2. Dual matched transistor pairing + stereo mirror reach are invariant under uniform 2x DPI scaling
    def _make_sheet(scale: float):
        def _b(x, y, w, h):
            return (int(round(x * scale)), int(round(y * scale)), int(round(w * scale)), int(round(h * scale)))

        els = [
            Element(id="q1a", comp_type="npn", bbox=_b(1000, 1000, 90, 90), cx=1045.0 * scale, cy=1045.0 * scale),
            Element(id="q1b", comp_type="npn", bbox=_b(1100, 1000, 90, 90), cx=1145.0 * scale, cy=1045.0 * scale),
            Element(id="d3", comp_type="diode", bbox=_b(1500, 1000, 42, 42), cx=1521.0 * scale, cy=1021.0 * scale),
            Element(id="d4", comp_type="diode", bbox=_b(1500, 2050, 42, 42), cx=1521.0 * scale, cy=2071.0 * scale),
            Element(id="r1", comp_type="res", bbox=_b(200, 200, 42, 20), cx=221.0 * scale, cy=210.0 * scale),
            Element(id="r2", comp_type="res", bbox=_b(300, 200, 42, 20), cx=321.0 * scale, cy=210.0 * scale),
            Element(id="r3", comp_type="res", bbox=_b(400, 200, 42, 20), cx=421.0 * scale, cy=210.0 * scale),
        ]
        toks = [
            AnnotatedTextToken("2SA798", "2SA798", 1045.0 * scale, 920.0 * scale, _b(990, 900, 110, 36), 0.90, "part_number", "pnp"),
            AnnotatedTextToken("STV3H", "STV3H x2", 1480.0 * scale, 650.0 * scale, _b(1410, 630, 140, 36), 0.90, "part_number", "diode"),
        ]
        return els, toks

    for sc in (1.0, 2.0):
        els, toks = _make_sheet(sc)
        ann, _, _ = annotate_large_sheet_elements(els, toks)
        by_id = {e.id: e for e in ann}
        assert by_id["q1a"].part_number == "2SA798" and by_id["q1b"].part_number == "2SA798"
        assert by_id["d3"].part_number == "STV3H" and by_id["d4"].part_number == "STV3H"

    # 3. Large-sheet stereo radii scale proportionally with med_span
    r1 = _large_sheet_radii(els_1x, None)
    r2 = _large_sheet_radii(els_2x, None)
    p1 = _PnRadii.from_scale(r1.eff, r1.med_span)
    p2 = _PnRadii.from_scale(r2.eff, r2.med_span)
    assert p2.stereo_multi == pytest.approx(2.0 * p1.stereo_multi)
    assert p2.stereo_sib_tol == pytest.approx(2.0 * p1.stereo_sib_tol)
    assert p2.stereo_hdr_tol == pytest.approx(2.0 * p1.stereo_hdr_tol)

    # 4. Direct dual-package helper scales at 2x DPI (dx=200px, dy=40px exceeds legacy 145px/26px literals!)
    q_a = Element(id="qa", comp_type="pnp", bbox=(100, 100, 180, 180), cx=190.0, cy=190.0, part_number="2SA798")
    q_b = Element(id="qb", comp_type="pnp", bbox=(300, 140, 180, 180), cx=390.0, cy=230.0)
    _propagate_dual_transistor_packages([q_a, q_b], med_span=88.0)
    assert q_b.part_number == "2SA798"


def test_symbol_body_cc_residual_artifact_does_not_steal_capacitor_value():
    """A `cc_residual` token read directly off a capacitor's parallel plates (`1P`) must not beat the real `0.018` (`18n`) value."""
    cap = Element(id="c107", comp_type="cap", bbox=(669, 234, 38, 40), cx=688.0, cy=254.0)
    tok_ref = AnnotatedTextToken("C107", "C107", 684.0, 215.5, (657, 197, 54, 37), 1.0, "refdes", "cap")
    tok_ref.extra = {"source": "yolo_text"}
    tok_real_val = AnnotatedTextToken("18n", "0.018", 692.5, 290.5, (657, 274, 71, 33), 1.0, "value", "cap", parsed_value=1.8e-8)
    tok_real_val.extra = {"implied_uf": True, "source": "yolo_text"}
    tok_cc_plate = AnnotatedTextToken("1p", "1P", 699.5, 253.5, (671, 234, 57, 39), 0.93, "value", "cap", parsed_value=1e-12)
    tok_cc_plate.extra = {"source": "cc_residual"}
    ann, _, _ = annotate_elements_with_ocr([cap], [tok_ref, tok_real_val, tok_cc_plate])
    assert ann[0].refdes == "C107"
    assert ann[0].value == "18n"
    assert tok_cc_plate.assigned_element_id is None


def test_margin_bjt_part_number_scales_across_dpi():
    """Margin-callout BJT fallback binds rail-aligned BJT part numbers proportionally at 1x and 2x DPI."""
    for sc in (1.0, 2.0):
        els = [
            Element(id=f"r{i}", comp_type="res", bbox=(int(100 * i * sc), int(50 * sc), int(48 * sc), int(22 * sc)), cx=(100 * i + 24) * sc, cy=61.0 * sc)
            for i in range(4)
        ] + [
            Element(id="q804", comp_type="pnp", bbox=(int(600 * sc), int(200 * sc), int(88 * sc), int(88 * sc)), cx=644.0 * sc, cy=244.0 * sc),
        ]
        # Place part number 3.6x BJT span (~317px at 1x, ~634px at 2x) below the transistor!
        tok = AnnotatedTextToken(
            "2SA999", "2SA999",
            644.0 * sc, 560.0 * sc,
            (int(590 * sc), int(544 * sc), int(108 * sc), int(32 * sc)),
            0.94, "part_number", "pnp",
        )
        ann, _, _ = annotate_elements_with_ocr(els, [tok])
        q_out = next(e for e in ann if e.id == "q804")
        assert q_out.part_number == "2SA999", f"scale={sc} failed to bind margin BJT part number"


def test_yolo_text_detector_coarse_pass_relative_to_tile_size():
    """Coarse large-text overview trigger thresholds derive from tile_size ratios (with optional overrides)."""
    det_default = YoloTextDetector(tile_size=640)
    assert det_default.coarse_min_image_dim is None
    assert det_default.coarse_min_box_span is None
    assert det_default.coarse_min_image_ratio == pytest.approx(DEFAULT_COARSE_MIN_IMAGE_RATIO)
    assert det_default.coarse_min_box_ratio == pytest.approx(DEFAULT_COARSE_MIN_BOX_RATIO)
    assert int(round(det_default.coarse_min_image_ratio * 640)) == 1280
    assert int(round(det_default.coarse_min_image_ratio * 1024)) == 2048
    assert int(round(det_default.coarse_min_box_ratio * 640)) == 134
    assert int(round(det_default.coarse_min_box_ratio * 1024)) == 215

    det_override = YoloTextDetector(tile_size=640, coarse_min_image_dim=900, coarse_min_box_span=100)
    assert det_override.coarse_min_image_dim == 900
    assert det_override.coarse_min_box_span == 100


def test_triangular_opamp_not_overwritten_by_generic_ic_part_hint():
    """Confirmed triangular op-amps keep comp_type='opamp'/'opamp2' under generic 'ic' part hints,
    while non-triangular misclassified op-amps still refine to 'ic'."""
    tri_op = Element(
        id="ic102",
        comp_type="opamp",
        bbox=(100, 100, 200, 200),
        cx=200.0,
        cy=200.0,
        ic=IcInfo(ic_shape="triangle"),
    )
    tok_pn = AnnotatedTextToken("uPC16C", "uPC16C", 200.0, 200.0, (160, 185, 80, 30), 0.95, "part_number", "ic")
    ann, _, _ = annotate_elements_with_ocr([tri_op], [tok_pn])
    assert ann[0].part_number == "uPC16C"
    assert ann[0].comp_type == "opamp"
    assert not (ann[0].labels and ann[0].labels.type_refined_from)

    # Also applies via vector_evidence and for opamp2
    tri_op2 = Element(
        id="u2",
        comp_type="opamp2",
        bbox=(400, 100, 200, 200),
        cx=500.0,
        cy=200.0,
        vector_evidence={"ic_shape": "triangle"},
    )
    _refine_comp_type_from_evidence(tri_op2, "ic", source="part_number")
    assert tri_op2.comp_type == "opamp2"

    # Non-triangular op-amp box still refines to 'ic' under an explicit 'ic' part hint
    box_op = Element(id="q4", comp_type="opamp", bbox=(100, 400, 260, 120), cx=230.0, cy=460.0)
    _refine_comp_type_from_evidence(box_op, "ic", source="part_number")
    assert box_op.comp_type == "ic"
    assert box_op.labels is not None and box_op.labels.type_refined_from == "opamp"
