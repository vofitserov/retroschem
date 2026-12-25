"""Regression & structural unit tests for Wave 8 OCR dead-code cleanup,
declarative nesting refactors, and `backend/ocr/parts.py` retirement.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.common import part_registry as reg
from backend.ocr import (
    associate,
    associate_cost,
    associate_res,
    classify,
    common,
    electronics_ocr,
    engine,
    large_sheet,
    ocr_recall_config,
    primitives,
    repair,
    schematic_ocr_engine,
    subscript_refdes,
    text_remover,
    text_remover_masks,
    vertical_ocr,
)
from backend.recognition.core import Element, IcInfo, PolarityInfo
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.recognition.stages import s3_components

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ast_max_nesting_depth(node: ast.AST, depth: int = 0) -> int:
    control = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try, ast.Match)
    next_d = depth + (1 if isinstance(node, control) else 0)
    return max([next_d] + [_ast_max_nesting_depth(c, next_d) for c in ast.iter_child_nodes(node)])


# ---------------------------------------------------------------------------
# 1. Dead-Code Removal & `ocr/parts.py` Retirement Invariants
# ---------------------------------------------------------------------------

def test_retired_dead_ocr_helpers_and_parts_shim():
    assert not (REPO_ROOT / "backend" / "ocr" / "parts.py").exists()

    # Zero backend modules reference `backend.ocr.parts` or relative `.parts`
    for py_file in sorted((REPO_ROOT / "backend").rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        assert "backend.ocr.parts" not in src, f"Stale backend.ocr.parts ref in {py_file}"
        if py_file.parent == REPO_ROOT / "backend" / "ocr":
            assert "from .parts import" not in src, f"Stale relative .parts import in {py_file}"

    # Dead helpers and trivial aliases are gone
    assert not hasattr(vertical_ocr, "align_lowered_subscript_crop")
    assert not hasattr(vertical_ocr, "strip_red_highlights_for_ocr")
    assert not hasattr(vertical_ocr, "_electronics_domain_bonus")
    assert not hasattr(primitives, "extract_wire_erased_roi_mask")
    assert not hasattr(schematic_ocr_engine, "_extract_wire_erased_roi_mask")
    assert not hasattr(common, "_has_cjk_chars")
    assert not hasattr(common, "_extract_any_refdes_num_str")
    assert not hasattr(common, "_point_in_any_rect")
    assert not hasattr(associate_cost, "_detect_association_ghost_tokens")
    assert not hasattr(associate, "_detect_association_ghost_tokens")
    assert not hasattr(associate, "_sync_diode_zener_rotation")
    assert not hasattr(classify, "_quick_domain_bonus")
    assert not hasattr(subscript_refdes, "assign_collision_free_refdes")
    assert not hasattr(subscript_refdes, "decode_full_refdes_ctc")
    assert not hasattr(text_remover_masks, "_score_plus_cross_patch")
    assert not hasattr(text_remover, "_score_plus_cross_patch")
    assert not hasattr(text_remover, "_compute_local_red_ink_mask")
    assert not hasattr(large_sheet, "reconcile_polcap_diode_spatial")
    assert hasattr(s3_components, "reconcile_polcap_diode_spatial")

    # Stale compat kwargs removed from function signatures
    assert "limit_side_len" not in inspect.signature(engine._pad_crop_for_native_ocr).parameters
    assert "eng" not in inspect.signature(subscript_refdes.rescue_subscript_refdes_tokens).parameters
    assert "min_conf" not in inspect.signature(subscript_refdes.rescue_subscript_refdes_tokens).parameters
    assert "binary" not in inspect.signature(subscript_refdes.rescue_missing_component_refdes).parameters
    assert "eng" not in inspect.signature(subscript_refdes.rescue_missing_component_refdes).parameters
    assert "eng" not in inspect.signature(vertical_ocr.recognize_vertical_crops_dual_orientation).parameters
    assert "enable_subscript_retry" not in inspect.signature(vertical_ocr.recognize_vertical_crops_dual_orientation).parameters
    assert "snap_boxes" not in inspect.signature(schematic_ocr_engine.YoloTextDetector.detect).parameters
    assert "snap_boxes" not in inspect.signature(schematic_ocr_engine.SchematicOCREngine.detect_boxes).parameters

    # Dead & shadowed OCRRecallConfig knobs removed, yet legacy JSON dicts still deserialize cleanly
    cfg_fields = {f for f in ocr_recall_config.OCRRecallConfig.__dataclass_fields__}
    for dead_key in (
        "yolo_text_snap_boxes",
        "native_eocr_erase_min_score",
        "enable_merged_box_split",
        "erase_single_char_in_no_text_bin",
        "erase_cc_residual_in_no_text_bin",
    ):
        assert dead_key not in cfg_fields
    loaded = ocr_recall_config.OCRRecallConfig.from_dict(
        {
            "yolo_text_conf_thresh": 0.31,
            "yolo_text_snap_boxes": True,
            "enable_merged_box_split": False,
            "erase_single_char_in_no_text_bin": False,
            "erase_cc_residual_in_no_text_bin": False,
        }
    )
    assert loaded.yolo_text_conf_thresh == pytest.approx(0.31)


# ---------------------------------------------------------------------------
# 2. Nesting Depth Caps on All 5 Refactored Hotspots
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "rel_path,fn_name,max_allowed_depth",
    [
        ("backend/ocr/associate.py", "_refine_comp_type_from_evidence", 3),
        ("backend/ocr/associate.py", "_link_noisy_pair_headers", 3),
        ("backend/ocr/repair.py", "_split_glued_refdes_value", 3),
        ("backend/ocr/repair.py", "_split_suffix_int_unit", 3),
        ("backend/ocr/associate_res.py", "_recover_clipped_resistor_refdes", 3),
        ("backend/ocr/associate_res.py", "_resolve_contextual_rkm_subohm", 3),
        ("backend/recognition/stages/s3_components.py", "rescue_component_anchored_tokens", 3),
        ("backend/recognition/stages/s3_components.py", "_merge_rescued_tokens", 3),
    ],
)
def test_refactored_ocr_hotspots_respect_nesting_depth_cap(rel_path: str, fn_name: str, max_allowed_depth: int):
    tree = ast.parse((REPO_ROOT / rel_path).read_text(encoding="utf-8"))
    fn_node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    got = _ast_max_nesting_depth(fn_node)
    assert got <= max_allowed_depth, f"{rel_path}:{fn_name} depth={got} exceeds {max_allowed_depth}"


# ---------------------------------------------------------------------------
# 3. Declarative Component-Type Transitions & Shared Applier
# ---------------------------------------------------------------------------

def test_declarative_comp_type_transitions_and_guards():
    # Diode -> Zener flips rotation 180° and records type_refined_from
    d = Element(id="d1", comp_type="diode", bbox=(0, 0, 20, 20), cx=10.0, cy=10.0, rotation="R180")
    assert associate._refine_comp_type_from_evidence(d, "zener", source="refdes") is True
    assert d.comp_type == "zener" and d.rotation == "R0"
    assert d.labels is not None and d.labels.type_refined_from == "diode"

    # Triangle op-amp refuses part_number -> 'ic', whereas rectangular box accepts it
    tri = Element(id="u1", comp_type="opamp2", bbox=(0, 0, 60, 60), cx=30.0, cy=30.0, ic=IcInfo(ic_shape="triangle"))
    assert associate._refine_comp_type_from_evidence(tri, "ic", source="part_number") is False
    assert tri.comp_type == "opamp2"

    rect = Element(id="u2", comp_type="opamp2", bbox=(0, 0, 60, 60), cx=30.0, cy=30.0, ic=IcInfo(ic_shape="rect"))
    assert associate._refine_comp_type_from_evidence(rect, "ic", source="part_number") is True
    assert rect.comp_type == "ic"

    # BJT polarity guard blocks flip when arrow_polarity contradicts part number
    q_locked = Element(
        id="q1", comp_type="npn", bbox=(0, 0, 40, 40), cx=20.0, cy=20.0,
        rotation="R0", polarity=PolarityInfo(arrow_polarity="npn"),
    )
    assert associate._refine_comp_type_from_evidence(q_locked, "pnp", source="part_number") is False
    assert q_locked.comp_type == "npn"

    # Role-preserving transistor transition updates rotation when preserve_transistor_roles=True
    q_free = Element(id="q2", comp_type="npn", bbox=(0, 0, 40, 40), cx=20.0, cy=20.0, rotation="R0")
    assert associate._refine_comp_type_from_evidence(
        q_free, "pnp", source="part_number", preserve_transistor_roles=True
    ) is True
    assert q_free.comp_type == "pnp" and q_free.rotation == "M180"

    # Ground / ext_port never refine
    gnd = Element(id="g1", comp_type="gnd", bbox=(0, 0, 16, 16), cx=8.0, cy=8.0)
    assert associate._refine_comp_type_from_evidence(gnd, "res", source="cross_family") is False
    assert gnd.comp_type == "gnd"


# ---------------------------------------------------------------------------
# 4. Flattened Noisy Pair Headers, Glued RefDes+Value & ResSeriesIndex
# ---------------------------------------------------------------------------

def test_link_noisy_pair_headers_single_and_split_fragments():
    pn1 = AnnotatedTextToken("2SC1815", "2SC1815", 200.0, 140.0, (160, 130, 80, 20), 0.9, "part_number", "npn")
    hdr_single = AnnotatedTextToken("Qs, Q6", "Qs, Q6", 198.0, 110.0, (170, 100, 56, 18), 0.7, "other", None)
    associate._link_noisy_pair_headers([pn1, hdr_single])
    assert pn1.refdes_list == ["Q5", "Q6"]

    pn2 = AnnotatedTextToken("2SC1815", "2SC1815", 400.0, 140.0, (360, 130, 80, 20), 0.9, "part_number", "npn")
    frag_a = AnnotatedTextToken("Qn,", "Qn,", 375.0, 110.0, (360, 100, 30, 18), 0.7, "other", None)
    frag_b = AnnotatedTextToken("Q12", "Q12", 420.0, 112.0, (405, 102, 30, 18), 0.8, "refdes", "npn")
    associate._link_noisy_pair_headers([pn2, frag_a, frag_b])
    assert pn2.refdes_list == ["Q11", "Q12"]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("R603.6K", ("R60", "3.6K")),
        ("R9560K", ("R9", "560K")),
        ("Rn560K", (None, "560K")),
        ("R2100", ("R2", "100")),
        ("Ru100", (None, "100")),
        ("Cios10/25", (None, "10/25")),
        ("Cn0.0035", (None, "0.0035")),
        ("C10839P", ("C108", "39P")),
        ("L918uH", ("L9", "18uH")),
        ("Ln2.2uH", (None, "2.2uH")),
        ("R57", None),
    ],
)
def test_split_glued_refdes_value_all_three_families(raw: str, expected):
    assert repair._split_glued_refdes_value(raw) == expected


def test_res_series_index_rkm_subohm_and_clipped_refdes():
    els = [
        Element(id="r1", comp_type="res", bbox=(100, 100, 20, 40), cx=110.0, cy=120.0, refdes="R701"),
        Element(id="r2", comp_type="res", bbox=(200, 100, 20, 40), cx=210.0, cy=120.0, refdes="R705"),
        Element(id="r3", comp_type="res", bbox=(300, 100, 20, 40), cx=310.0, cy=120.0, refdes=None),
    ]
    tok_sub = AnnotatedTextToken("R47", "R47", 130.0, 120.0, (120, 112, 20, 16), 0.9, "refdes", "res")
    tok_clip = AnnotatedTextToken("707", "707", 330.0, 120.0, (320, 112, 22, 16), 0.85, "other", None)
    associate_res._resolve_contextual_rkm_subohm(els, [tok_sub], search_radius=95.0, after_pass1=True)
    assert tok_sub.role == "value" and tok_sub.text == "0.47" and tok_sub.parsed_value == pytest.approx(0.47)

    anchors = {}
    scores = {e.id: [] for e in els}
    associate_res._recover_clipped_resistor_refdes(
        els, [tok_clip], search_radius=95.0, refdes_anchor=anchors, assigned_scores=scores
    )
    assert els[2].refdes == "R707" and tok_clip.role == "refdes" and tok_clip.text == "R707"


# ---------------------------------------------------------------------------
# 5. Merged Rescue Tokens, Plus-Cross Helper & Part-Registry Regex Derivation
# ---------------------------------------------------------------------------

def test_merge_rescued_tokens_vertical_and_refdes_modes():
    existing = [
        AnnotatedTextToken("foo", "foo", 50.0, 50.0, (40, 40, 20, 20), 0.50, "other", None),
        AnnotatedTextToken("10k", "10K", 150.0, 50.0, (140, 40, 20, 20), 0.90, "value", "res"),
    ]
    rescued = [
        AnnotatedTextToken("R12", "R12", 50.0, 50.0, (40, 40, 20, 20), 0.88, "refdes", "res"),
        AnnotatedTextToken("R99", "R99", 150.0, 50.0, (140, 40, 20, 20), 0.80, "refdes", "res"),
    ]
    merged, added = s3_components._merge_rescued_tokens(existing, rescued, role_mode="refdes")
    assert added == 1
    assert [t.text for t in merged] == ["10k", "R12"]


def test_is_plus_cross_cc_accepts_crisp_and_bold_rejects_box():
    crisp = np.zeros((11, 11), dtype=np.uint8)
    crisp[5, :] = 1
    crisp[:, 5] = 1
    assert text_remover_masks.is_plus_cross_cc(crisp > 0) is True

    bold = np.zeros((13, 13), dtype=np.uint8)
    bold[5:8, :] = 1
    bold[:, 5:8] = 1
    assert text_remover_masks.is_plus_cross_cc(bold > 0) is True

    solid_box = np.ones((12, 12), dtype=np.uint8)
    assert text_remover_masks.is_plus_cross_cc(solid_box > 0) is False


def test_part_family_regexes_derived_from_part_registry():
    for part in ("2SC1815", "2SJ74", "3SK45", "1S2473", "1N4148", "HA1137", "TA7060", "LA1240", "UPC577", "TL072", "WZ-061", "ERC01", "02Z12"):
        assert subscript_refdes._RE_NOT_REFDES_CAND.fullmatch(part), f"_RE_NOT_REFDES_CAND missed {part}"
        assert electronics_ocr._RE_DEFINITE_VALUE_OR_PART.fullmatch(part), f"_RE_DEFINITE_VALUE_OR_PART missed {part}"
    for refdes in ("R57", "C108", "Q13", "D4", "VR1", "TC2", "IC1", "ZD12", "U1A", "J201"):
        assert not subscript_refdes._RE_NOT_REFDES_CAND.fullmatch(refdes), f"False match on RefDes {refdes}"
        assert not electronics_ocr._RE_DEFINITE_VALUE_OR_PART.fullmatch(refdes), f"False match on RefDes {refdes}"

    # Neither file carries hardcoded brand part-family literals anymore
    for mod in (subscript_refdes, electronics_ocr):
        src = inspect.getsource(mod)
        assert "HA\\d{4}" not in src and "TA\\d{4}" not in src and "LA\\d{4}" not in src


def test_component_anchored_rescues_share_single_clean_image_and_single_crnn_batch(monkeypatch):
    """Both vertical and missing-RefDes rescues share ONE clean_image_for_vertical_ocr and ONE CRNN batch."""
    from types import SimpleNamespace

    gray = np.full((240, 260), 255, dtype=np.uint8)
    # Draw vertical resistor label 'R12' to the left of a vertical resistor and horizontal 'C4' above a cap
    cv2.putText(gray, "C4", (152, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 10, 2, cv2.LINE_AA)
    vpatch = np.full((34, 80), 255, dtype=np.uint8)
    cv2.putText(vpatch, "R12", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 10, 2, cv2.LINE_AA)
    vrot = cv2.rotate(vpatch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray[90 : 90 + vrot.shape[0], 24 : 24 + vrot.shape[1]] = vrot
    binary = (gray < 160).astype(np.uint8) * 255

    els = [
        Element(id="r1", comp_type="res", bbox=(72, 95, 24, 64), cx=84.0, cy=127.0, rotation="R0"),
        Element(id="c1", comp_type="cap", bbox=(150, 88, 52, 24), cx=176.0, cy=100.0, rotation="R90"),
    ]
    existing = [AnnotatedTextToken("GND", "GND", 220.0, 210.0, (200, 198, 40, 20), 0.95, "net", None)]

    clean_calls = 0
    infer_calls = 0
    orig_clean = vertical_ocr.clean_image_for_vertical_ocr
    orig_infer = electronics_ocr._infer_probs_batched

    def _counted_clean(*args, **kwargs):
        nonlocal clean_calls
        clean_calls += 1
        return orig_clean(*args, **kwargs)

    def _counted_infer(*args, **kwargs):
        nonlocal infer_calls
        infer_calls += 1
        return orig_infer(*args, **kwargs)

    monkeypatch.setattr(vertical_ocr, "clean_image_for_vertical_ocr", _counted_clean)
    monkeypatch.setattr(subscript_refdes, "clean_image_for_vertical_ocr", _counted_clean)
    monkeypatch.setattr(electronics_ocr, "_infer_probs_batched", _counted_infer)

    bg_layer = SimpleNamespace(orig_gray=gray, orig_binary=binary, orig_bgr=None)
    text_layer = SimpleNamespace(tokens=list(existing), counts_by_category={}, counts_by_direction={})
    comp_layer = SimpleNamespace(fusion_stats={"vision_active": True})

    s3_components.rescue_component_anchored_tokens(bg_layer, text_layer, comp_layer, els)
    assert clean_calls == 1, f"Expected 1 shared clean_image_for_vertical_ocr call, got {clean_calls}"
    assert infer_calls == 1, f"Expected 1 shared _infer_probs_batched CRNN call, got {infer_calls}"
