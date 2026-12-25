"""
Comprehensive Regression Benchmark Suite for RetroSchem OCR Recall & Electronics-OCR v2.

Covers 4 core layers of the upgraded vintage-schematic OCR pipeline:
1. Gemini Real-Schematic OCR Dataset (`training/sources/ocr_labels/manifest.json`)
   integrity, orientation/category/subscript/number coverage, and strict zero-leakage
   between `train` tiles, `val` tiles, and `training/benchmarks/golden/manifest.json`.
2. Centralized `OCRRecallConfig` + `backend/ocr/ocr_recall_tuned.json`
   loading, tuned parameter verification, round-trip serialization, and context override.
3. Standalone `recognize_general_ocr_crops` & `recognize_general_dual_orientation`
   accuracy across the full 570-crop held-out real schematic validation set
   (`training/sources/ocr_labels/crops_val.jsonl`, Pioneer/Yamaha/Toshiba).
4. End-to-end `extract_ocr_tokens` recall floors across all 10 held-out Val tiles
   (H, V, numbers, pin numbers, lowered subscripts, RefDes, values) plus strict
   `no_text_bin` structural-preservation safety checks for Layers 3 & 4.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import pytest

from backend.models import CVOptions
from backend.recognition.stages.s1_scan import _preprocess_vintage_image
from training.pipeline.golden_eval import (
    DEFAULT_GOLDEN_MANIFEST_PATH,
    load_golden_exclusions,
)
from backend.ocr.electronics_ocr import (
    DEFAULT_VOCAB_CHARS,
    is_electronics_ocr_available,
    recognize_general_dual_orientation,
    recognize_general_ocr_crops,
)
from backend.ocr.extract import extract_ocr_tokens
from backend.ocr.ocr_recall_config import (
    LEGACY_BASELINE_CONFIG,
    OCRRecallConfig,
    TUNED_CONFIG_PATH,
    clear_ocr_recall_config_cache,
    get_ocr_recall_config,
    load_ocr_recall_config,
    ocr_recall_config_override,
)
from training.tune_ocr_recall import (
    _gt_is_number,
    _gt_is_short,
    _is_spatial_match,
    _text_match_grade,
    load_gemini_ocr_dataset,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
_DATA_ROOT_ENV = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
DATA_ROOT = Path(_DATA_ROOT_ENV) if _DATA_ROOT_ENV else REPO_ROOT


def _resolve_repo_or_data_path(rel_path: str) -> Path:
    p = REPO_ROOT / rel_path
    if p.is_file():
        return p
    dp = DATA_ROOT / rel_path
    if dp.is_file():
        return dp
    return p
GEMINI_OCR_DIR = REPO_ROOT / "training" / "sources" / "ocr_labels"
GEMINI_MANIFEST_PATH = GEMINI_OCR_DIR / "manifest.json"
CROPS_TRAIN_JSONL = GEMINI_OCR_DIR / "crops_train.jsonl"
CROPS_VAL_JSONL = GEMINI_OCR_DIR / "crops_val.jsonl"

_ALLOWED_EOCR_CHARS: Set[str] = set(DEFAULT_VOCAB_CHARS) | {"µ", "Ω"}
_ROT180_SYMMETRIC_TOKENS: Set[str] = {
    "0", "1", "8", "00", "11", "69", "88", "96", "101", "111", "181", "808", "888",
    "I", "O", "X", "S", "Z", "H", "N", "NO", "ON", "SW", "MW",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_crop_text(text: str) -> str:
    """Canonical crop text normalization (handles micro/multiply/ohm Unicode aliases)."""
    s = (text or "").strip().upper()
    s = s.replace("μ", "U").replace("µ", "U").replace("×", "X").replace("Ω", "Ω")
    s = re.sub(r"\s+", "", s)
    return s


def _load_crops_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ===========================================================================
# 1. Gemini Real-Schematic OCR Dataset Integrity & Zero-Leakage Audit
# ===========================================================================


@pytest.mark.skipif(
    not GEMINI_MANIFEST_PATH.is_file(),
    reason="Gemini real-schematic OCR dataset manifest not present",
)
def test_gemini_ocr_dataset_manifest_integrity_and_zero_leakage():
    """Verify dataset scale, split hygiene, zero golden leakage, and rich token coverage."""
    manifest = json.loads(GEMINI_MANIFEST_PATH.read_text(encoding="utf-8"))
    summary = manifest["summary"]
    tiles = manifest["tiles"]

    # Scale & split presence
    assert summary["total_tiles"] >= 30, f"Expected >= 30 tiles, got {summary['total_tiles']}"
    assert len(tiles) == summary["total_tiles"]
    assert summary["total_boxes"] >= 1500, f"Expected >= 1,500 boxes, got {summary['total_boxes']}"
    assert summary["train_tiles"] >= 20
    assert summary["val_tiles"] >= 8
    assert summary["train_boxes"] >= 1000
    assert summary["val_boxes"] >= 400
    assert summary["train_boxes"] + summary["val_boxes"] == summary["total_boxes"]

    train_tiles = [t for t in tiles if t["split"] == "train"]
    val_tiles = [t for t in tiles if t["split"] == "val"]
    assert len(train_tiles) == summary["train_tiles"]
    assert len(val_tiles) == summary["val_tiles"]

    # All 3 real vintage service-manual brands represented in BOTH train and val
    for brand in ("pioneer", "yamaha", "toshiba"):
        assert any(t["brand"] == brand for t in train_tiles), f"Missing {brand} in train split"
        assert any(t["brand"] == brand for t in val_tiles), f"Missing {brand} in val split"

    # Zero train/val tile ID, path, or image-content overlap
    train_ids = {t["tile_id"] for t in train_tiles}
    val_ids = {t["tile_id"] for t in val_tiles}
    assert train_ids.isdisjoint(val_ids), f"Train/val tile_id overlap: {train_ids & val_ids}"

    train_paths = {str((REPO_ROOT / t["image_path"]).resolve()) for t in train_tiles}
    val_paths = {str((REPO_ROOT / t["image_path"]).resolve()) for t in val_tiles}
    assert train_paths.isdisjoint(val_paths), "Train/val image_path overlap detected"

    train_shas: Set[str] = set()
    val_shas: Set[str] = set()
    for t in tiles:
        img_p = _resolve_repo_or_data_path(t["image_path"])
        ann_p = _resolve_repo_or_data_path(t["annotation_path"])
        assert img_p.is_file(), f"Missing tile image: {img_p}"
        assert ann_p.is_file(), f"Missing tile annotation JSON: {ann_p}"
        sha = _sha256_file(img_p)
        if t["split"] == "train":
            train_shas.add(sha)
        else:
            val_shas.add(sha)
    assert train_shas.isdisjoint(val_shas), "Train/val image SHA-256 overlap detected"

    # Zero leakage between train split and Frozen Golden Eval manifest
    assert manifest.get("zero_leakage_audit", {}).get("verified") is True
    assert DEFAULT_GOLDEN_MANIFEST_PATH.is_file()
    excl = load_golden_exclusions(DEFAULT_GOLDEN_MANIFEST_PATH)
    golden_manifest = json.loads(DEFAULT_GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    golden_paths = {
        str((REPO_ROOT / gt["image_path"]).resolve())
        for gt in golden_manifest.get("tiles", [])
    }

    assert train_ids.isdisjoint(excl["all_excluded_tile_ids"]), (
        f"Train tiles leaked into golden exclusions: {train_ids & excl['all_excluded_tile_ids']}"
    )
    assert train_shas.isdisjoint(excl["excluded_image_sha256s"]), (
        "Train image SHA-256 leaked into Frozen Golden Eval exclusions"
    )
    assert train_paths.isdisjoint(golden_paths), "Train image path leaked into Frozen Golden Eval"

    # Strong coverage of H, V, pin_number, voltage/number, and lowered subscripts
    by_orient = summary["by_orientation"]
    by_cat = summary["by_category"]
    sub_counts = summary["subscript_count"]

    assert by_orient["H"] >= 800, f"Weak horizontal coverage: {by_orient['H']}"
    assert by_orient["V"] + by_orient.get("V_DOWN", 0) >= 400, f"Weak vertical coverage: {by_orient}"
    assert by_cat["pin_number"] >= 150, f"Weak pin_number coverage: {by_cat['pin_number']}"
    assert by_cat["voltage"] + by_cat["number"] >= 150, (
        f"Weak voltage+number coverage: {by_cat['voltage']} + {by_cat['number']}"
    )
    assert sub_counts["total"] >= 200 and sub_counts["train"] >= 120 and sub_counts["val"] >= 50, (
        f"Weak subscript coverage: {sub_counts}"
    )
    assert by_cat["refdes"] >= 500 and by_cat["value"] >= 400

    # Crops JSONL files exist and align with manifest box totals
    assert CROPS_TRAIN_JSONL.is_file() and CROPS_VAL_JSONL.is_file()
    train_crops = _load_crops_jsonl(CROPS_TRAIN_JSONL)
    val_crops = _load_crops_jsonl(CROPS_VAL_JSONL)
    assert len(train_crops) == summary["train_boxes"]
    assert len(val_crops) == summary["val_boxes"]
    assert any(c.get("has_subscript") for c in val_crops)
    assert any(c.get("orientation") == "V" for c in val_crops)
    assert any(c.get("category") == "pin_number" for c in val_crops)


# ===========================================================================
# 2. OCRRecallConfig & Tuned JSON Loading
# ===========================================================================


def test_ocr_recall_config_and_tuned_json_loads_cleanly():
    """Verify `ocr_recall_tuned.json` loads with expected tuned recall & safety params."""
    assert TUNED_CONFIG_PATH.is_file(), f"Missing tuned config JSON: {TUNED_CONFIG_PATH}"
    raw_payload = json.loads(TUNED_CONFIG_PATH.read_text(encoding="utf-8"))
    assert isinstance(raw_payload.get("config"), dict)

    clear_ocr_recall_config_cache()
    loaded = load_ocr_recall_config(TUNED_CONFIG_PATH)
    active = get_ocr_recall_config()
    assert loaded == active

    # Expected tuned score gate & CC residual recall parameters
    assert 0.15 <= active.det_text_score <= 0.30
    assert active.det_text_score < LEGACY_BASELINE_CONFIG.det_text_score
    assert active.enable_cc_residual_pass is True

    # Canonical text-remover safe single-char & CC-residual flags (no shadowed duplicates)
    assert active.text_remover_erase_safe_single_char is True
    assert active.text_remover_erase_safe_cc_residual is True
    assert not hasattr(active, "erase_single_char_in_no_text_bin")
    assert not hasattr(active, "erase_cc_residual_in_no_text_bin")
    # Native YOLOv11n-Text detector config fields
    assert 0.15 <= active.yolo_text_conf_thresh <= 0.40

    # Round-trip serialization & context-manager override
    assert OCRRecallConfig.from_dict(active.to_dict()) == active
    with ocr_recall_config_override(LEGACY_BASELINE_CONFIG):
        assert get_ocr_recall_config() == LEGACY_BASELINE_CONFIG
    assert get_ocr_recall_config() == active


def test_zero_rapidocr_dependency_anywhere():
    """
    Airtight regression test guaranteeing 100% RapidOCR removal:
      1. `rapidocr` is absent from `requirements.txt`.
      2. Zero Python files under `backend/` import `rapidocr_onnxruntime` (or `rapidocr*`) via AST check.
      3. `rapidocr_onnxruntime` is not installed/importable and never appears in `sys.modules`
         during a real `extract_ocr_tokens` execution.
    """
    # 1. requirements.txt contains zero rapidocr entries
    req_path = REPO_ROOT / "requirements.txt"
    assert req_path.is_file()
    req_text = req_path.read_text(encoding="utf-8").lower()
    assert "rapidocr" not in req_text, "rapidocr must be completely absent from requirements.txt"

    # 2. Strict AST import scan across EVERY Python file in backend/
    backend_dir = REPO_ROOT / "backend"
    offenders: List[str] = []
    for py_file in sorted(backend_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.lower().startswith("rapidocr"):
                        offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = (node.module or "").lower()
                if mod.startswith("rapidocr"):
                    offenders.append(f"{py_file.relative_to(REPO_ROOT)}:{node.lineno} from {node.module} import ...")
    assert offenders == [], f"Found forbidden RapidOCR imports in backend/: {offenders}"

    # 3. rapidocr_onnxruntime is physically uninstalled & never loaded during extract_ocr_tokens
    assert importlib.util.find_spec("rapidocr_onnxruntime") is None, (
        "rapidocr_onnxruntime must be physically uninstalled from the runtime .venv"
    )
    with pytest.raises(ModuleNotFoundError):
        __import__("rapidocr_onnxruntime")
    assert "rapidocr_onnxruntime" not in sys.modules

    # Execute full native extract_ocr_tokens on a synthetic schematic crop
    canvas = np.full((320, 480, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "R57", (60, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "100K", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    gray, binary, _, _, _ = _preprocess_vintage_image(canvas, CVOptions(auto_deskew=False))
    preds, no_text_bin = extract_ocr_tokens(gray, binary, is_dense_sheet=False, bgr=canvas)
    assert no_text_bin.shape == binary.shape
    assert any(t.text.upper() == "R57" for t in preds)
    assert not any(m.startswith("rapidocr") for m in sys.modules), (
        f"rapidocr module leaked into sys.modules: {[m for m in sys.modules if m.startswith('rapidocr')]}"
    )


# ===========================================================================
# 3. General Electronics-OCR Crop & Dual-Orientation Accuracy (Held-Out Val)
# ===========================================================================


@pytest.mark.skipif(
    not CROPS_VAL_JSONL.is_file(),
    reason="Gemini OCR val crops manifest not present",
)
def test_recognize_general_ocr_crops_on_full_held_out_val_set():
    """Assert >=88% exact match across all 570 real held-out val crops (raw & stripped)."""
    assert is_electronics_ocr_available(), "Active electronics_ocr.onnx weights must be available"

    entries = _load_crops_jsonl(CROPS_VAL_JSONL)
    assert len(entries) >= 500

    crops_gray: List[np.ndarray] = []
    for e in entries:
        p = REPO_ROOT / e["image_path"]
        assert p.is_file(), f"Missing val crop PNG: {p}"
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        assert im is not None and im.ndim == 2 and min(im.shape[:2]) >= 6
        crops_gray.append(im)

    preds_raw = recognize_general_ocr_crops(crops_gray, strip_borders=False)
    preds_stripped = recognize_general_ocr_crops(crops_gray, strip_borders=True)
    assert len(preds_raw) == len(entries) == len(preds_stripped)

    # Verify electronics-only vocabulary (zero CJK or unexpected Unicode garbage)
    for txt, conf in preds_raw + preds_stripped:
        assert 0.0 <= float(conf) <= 1.0 + 1e-6
        assert all(ch in _ALLOWED_EOCR_CHARS for ch in txt), f"Unexpected char in OCR pred {txt!r}"

    def _exact_acc(preds: List[Tuple[str, float]], mask: List[bool] | None = None) -> float:
        hits = 0
        total = 0
        for idx, ((pred_txt, _), e) in enumerate(zip(preds, entries)):
            if mask is not None and not mask[idx]:
                continue
            total += 1
            if _norm_crop_text(pred_txt) == _norm_crop_text(e["text"]):
                hits += 1
        return hits / float(max(1, total))

    raw_acc = _exact_acc(preds_raw)
    stripped_acc = _exact_acc(preds_stripped)
    assert raw_acc >= 0.88, f"Expected >= 88% raw exact acc on 570 val crops, got {raw_acc:.2%}"
    assert stripped_acc >= 0.88, (
        f"Expected >= 88% strip_borders exact acc on 570 val crops, got {stripped_acc:.2%}"
    )

    # Strong category & orientation floors on raw held-out val crops
    h_acc = _exact_acc(preds_raw, [e["orientation"] == "H" for e in entries])
    v_acc = _exact_acc(preds_raw, [e["orientation"] == "V" for e in entries])
    sub_acc = _exact_acc(preds_raw, [bool(e.get("has_subscript")) for e in entries])
    pin_acc = _exact_acc(preds_raw, [e["category"] == "pin_number" for e in entries])
    ref_acc = _exact_acc(preds_raw, [e["category"] == "refdes" for e in entries])
    val_acc = _exact_acc(preds_raw, [e["category"] == "value" for e in entries])
    volt_acc = _exact_acc(preds_raw, [e["category"] == "voltage" for e in entries])

    assert h_acc >= 0.88, f"Horizontal crop acc regression: {h_acc:.2%}"
    assert v_acc >= 0.88, f"Vertical crop acc regression: {v_acc:.2%}"
    assert sub_acc >= 0.85, f"Subscript crop acc regression: {sub_acc:.2%}"
    assert pin_acc >= 0.90, f"Pin-number crop acc regression: {pin_acc:.2%}"
    assert ref_acc >= 0.88, f"RefDes crop acc regression: {ref_acc:.2%}"
    assert val_acc >= 0.88, f"Value crop acc regression: {val_acc:.2%}"
    assert volt_acc >= 0.80, f"Voltage crop acc regression: {volt_acc:.2%}"


@pytest.mark.skipif(
    not CROPS_VAL_JSONL.is_file(),
    reason="Gemini OCR val crops manifest not present",
)
def test_recognize_general_dual_orientation_on_real_vertical_val_crops():
    """Verify dual-orientation (`V` 0° vs `V_DOWN` 180°) discrimination on real vertical crops."""
    assert is_electronics_ocr_available()
    entries = _load_crops_jsonl(CROPS_VAL_JSONL)

    # Deterministic multi-brand selection of asymmetric vertical crops (len >= 2)
    by_brand: Dict[str, List[Dict[str, Any]]] = {"pioneer": [], "yamaha": [], "toshiba": []}
    for e in entries:
        if e.get("orientation") != "V":
            continue
        norm_t = _norm_crop_text(e["text"])
        if len(norm_t) < 2 or norm_t in _ROT180_SYMMETRIC_TOKENS:
            continue
        b = e.get("brand", "")
        if b in by_brand and len(by_brand[b]) < 15:
            by_brand[b].append(e)

    selected = by_brand["pioneer"] + by_brand["yamaha"] + by_brand["toshiba"]
    assert len(selected) >= 30

    upright_crops: List[np.ndarray] = []
    flipped_crops: List[np.ndarray] = []
    gt_norms: List[str] = []
    for e in selected:
        im = cv2.imread(str(REPO_ROOT / e["image_path"]), cv2.IMREAD_GRAYSCALE)
        assert im is not None
        upright_crops.append(im)
        flipped_crops.append(cv2.rotate(im, cv2.ROTATE_180))
        gt_norms.append(_norm_crop_text(e["text"]))

    res_up = recognize_general_dual_orientation(upright_crops, strip_borders=False)
    res_dn = recognize_general_dual_orientation(flipped_crops, strip_borders=False)
    assert len(res_up) == len(selected) == len(res_dn)

    up_dir_hits = sum(1 for _, _, d in res_up if d == "V")
    up_txt_hits = sum(1 for (t, _, _), gt in zip(res_up, gt_norms) if _norm_crop_text(t) == gt)
    dn_dir_hits = sum(1 for _, _, d in res_dn if d == "V_DOWN")
    dn_txt_hits = sum(1 for (t, _, _), gt in zip(res_dn, gt_norms) if _norm_crop_text(t) == gt)

    n = float(len(selected))
    assert up_dir_hits / n >= 0.90, f"Upright V orientation acc too low: {up_dir_hits}/{len(selected)}"
    assert up_txt_hits / n >= 0.85, f"Upright V text exact acc too low: {up_txt_hits}/{len(selected)}"
    assert dn_dir_hits / n >= 0.85, f"Inverted V_DOWN orientation acc too low: {dn_dir_hits}/{len(selected)}"
    assert dn_txt_hits / n >= 0.85, f"Inverted V_DOWN text exact acc too low: {dn_txt_hits}/{len(selected)}"
    assert (up_dir_hits + dn_dir_hits) / (2.0 * n) >= 0.90


# ===========================================================================
# 4. End-to-End `extract_ocr_tokens` Recall & `no_text_bin` Safety on Val Tiles
# ===========================================================================


@pytest.mark.skipif(
    not GEMINI_MANIFEST_PATH.is_file(),
    reason="Gemini real-schematic OCR dataset not present",
)
def test_end_to_end_extract_ocr_tokens_recall_and_no_text_bin_safety_on_held_out_val():
    """
    Evaluate `extract_ocr_tokens` end-to-end across all 10 held-out multi-brand Val tiles
    (570 GT boxes across Pioneer, Yamaha, and Toshiba):
      - Asserts strong recall floors well above the legacy baseline across every category.
      - Verifies `no_text_bin` preserves dark schematic structure & long orthogonal wires.
    """
    _, val_samples = load_gemini_ocr_dataset(GEMINI_OCR_DIR)
    assert len(val_samples) == 10

    cat_keys = (
        "overall",
        "horizontal",
        "vertical",
        "subscript",
        "numbers",
        "short_1_2",
        "pin_number",
        "refdes",
        "value",
    )
    counts: Dict[str, Dict[str, int]] = {
        k: {"total": 0, "det_tp": 0, "exact_tp": 0, "fuzzy_tp": 0}
        for k in cat_keys
    }
    total_preds = 0
    pred_det_tp = 0
    tile_latencies_ms: List[float] = []

    for sample in val_samples:
        bgr = cv2.imread(str(sample.image_path))
        assert bgr is not None, f"Failed to load val tile: {sample.image_path}"
        gray, binary, _, _, _ = _preprocess_vintage_image(bgr, CVOptions(auto_deskew=False))

        t0 = time.perf_counter()
        preds, no_text_bin = extract_ocr_tokens(
            gray,
            binary,
            is_dense_sheet=False,
            bgr=bgr,
        )
        tile_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        # --- Safety check 1: `no_text_bin` integrity & schematic structure preservation ---
        assert no_text_bin.shape == binary.shape
        assert no_text_bin.dtype == binary.dtype
        # Masking may only erase foreground ink, never synthesize new dark pixels
        assert int(np.count_nonzero((no_text_bin > 0) & (binary == 0))) == 0, (
            f"{sample.tile_id}: no_text_bin invented foreground pixels outside binary"
        )
        orig_fg = int(np.count_nonzero(binary > 0))
        kept_fg = int(np.count_nonzero(no_text_bin > 0))
        assert orig_fg > 0
        kept_ratio = kept_fg / float(orig_fg)
        assert kept_ratio >= 0.55, (
            f"{sample.tile_id}: no_text_bin wiped too much schematic structure "
            f"(retained {kept_ratio:.1%} of foreground pixels)"
        )

        # Long orthogonal black-ink wires (scaled strictly above local glyph height and
        # excluding red-ink voltage annotation borders so tall 65px+ letters and Toshiba
        # red voltage frames aren't miscounted as circuit wires) must remain overwhelmingly
        # intact for Layer 4 tracing.
        char_heights = [
            (gt.bbox[3] if gt.orientation not in ("V", "V_DOWN") else gt.bbox[2])
            for gt in sample.gt_boxes
        ]
        med_char_h = float(np.median(char_heights)) if char_heights else 24.0
        wire_k = max(48, int(round(1.9 * med_char_h)))
        wire_src = binary
        if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == binary.shape[:2]:
            b_ch = bgr[:, :, 0].astype(np.int16)
            g_ch = bgr[:, :, 1].astype(np.int16)
            r_ch = bgr[:, :, 2].astype(np.int16)
            is_red_ink = (r_ch - np.maximum(b_ch, g_ch) >= 35) & (r_ch >= 90)
            wire_src = np.where((binary > 0) & (~is_red_ink), 255, 0).astype(np.uint8)
        h_wires = cv2.morphologyEx(wire_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wire_k, 1)))
        v_wires = cv2.morphologyEx(wire_src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_k)))
        long_wires = cv2.bitwise_or(h_wires, v_wires)
        wire_px = int(np.count_nonzero(long_wires > 0))
        if wire_px >= 200:
            kept_wire_px = int(np.count_nonzero((long_wires > 0) & (no_text_bin > 0)))
            wire_keep_ratio = kept_wire_px / float(wire_px)
            assert wire_keep_ratio >= 0.97, (
                f"{sample.tile_id}: no_text_bin damaged long black wires (wk={wire_k}, kept {wire_keep_ratio:.2%})"
            )

        # --- Recall & precision evaluation against Gemini GT boxes ---
        pred_matched = [False] * len(preds)
        for gt in sample.gt_boxes:
            best_det = False
            best_grade = 0
            for pi, ptok in enumerate(preds):
                if _is_spatial_match(gt.bbox, ptok.bbox):
                    best_det = True
                    pred_matched[pi] = True
                    grade = _text_match_grade(gt.text, ptok)
                    if grade > best_grade:
                        best_grade = grade

            buckets = ["overall", "vertical" if gt.orientation in ("V", "V_DOWN") else "horizontal"]
            if gt.has_subscript:
                buckets.append("subscript")
            if _gt_is_number(gt):
                buckets.append("numbers")
            if _gt_is_short(gt):
                buckets.append("short_1_2")
            if gt.category in ("pin_number", "refdes", "value"):
                buckets.append(gt.category)

            for bk in buckets:
                counts[bk]["total"] += 1
                if best_det:
                    counts[bk]["det_tp"] += 1
                if best_grade >= 2:
                    counts[bk]["exact_tp"] += 1
                if best_grade >= 1:
                    counts[bk]["fuzzy_tp"] += 1

        total_preds += len(preds)
        pred_det_tp += sum(1 for m in pred_matched if m)

    def _rec(bucket: str, kind: str) -> float:
        c = counts[bucket]
        return c[kind] / float(max(1, c["total"]))

    det_prec = pred_det_tp / float(max(1, total_preds))
    mean_ms_per_tile = sum(tile_latencies_ms) / float(max(1, len(tile_latencies_ms)))

    # Strict 100% RapidOCR-free native ONNX (YOLOv11n-Text + electronics_ocr v4) recall & speed floors
    # (Legacy RapidOCR baseline was: 77.5% DetRec, 62.1% ExactRec, 50.0% Numbers Det,
    # 15.4% PinNums Det, 68.5% Subscripts Det, 1489 ms/tile!)
    assert _rec("overall", "det_tp") >= 0.96, f"Overall DetRec too low: {_rec('overall', 'det_tp'):.2%}"
    assert _rec("overall", "exact_tp") >= 0.87, f"Overall ExactRec too low: {_rec('overall', 'exact_tp'):.2%}"
    assert _rec("overall", "fuzzy_tp") >= 0.90, f"Overall FuzzyRec too low: {_rec('overall', 'fuzzy_tp'):.2%}"
    assert det_prec >= 0.72, f"Detection precision collapsed: {det_prec:.2%}"
    assert mean_ms_per_tile < 800.0, f"Native ONNX OCR too slow: {mean_ms_per_tile:.1f} ms/tile (limit < 800 ms)"

    assert _rec("horizontal", "exact_tp") >= 0.85, f"H ExactRec too low: {_rec('horizontal', 'exact_tp'):.2%}"
    assert _rec("vertical", "det_tp") >= 0.94, f"V DetRec too low: {_rec('vertical', 'det_tp'):.2%}"
    assert _rec("vertical", "exact_tp") >= 0.85, f"V ExactRec too low: {_rec('vertical', 'exact_tp'):.2%}"

    assert _rec("numbers", "det_tp") >= 0.90, f"Numbers DetRec too low: {_rec('numbers', 'det_tp'):.2%}"
    assert _rec("numbers", "exact_tp") >= 0.75, f"Numbers ExactRec too low: {_rec('numbers', 'exact_tp'):.2%}"
    assert _rec("pin_number", "det_tp") >= 0.85, f"PinNums DetRec too low: {_rec('pin_number', 'det_tp'):.2%}"
    assert _rec("pin_number", "exact_tp") >= 0.75, f"PinNums ExactRec too low: {_rec('pin_number', 'exact_tp'):.2%}"
    assert _rec("subscript", "det_tp") >= 0.94, f"Subscripts DetRec too low: {_rec('subscript', 'det_tp'):.2%}"
    assert _rec("subscript", "exact_tp") >= 0.90, f"Subscripts ExactRec too low: {_rec('subscript', 'exact_tp'):.2%}"

    assert _rec("refdes", "det_tp") >= 0.95, f"RefDes DetRec too low: {_rec('refdes', 'det_tp'):.2%}"
    assert _rec("refdes", "exact_tp") >= 0.90, f"RefDes ExactRec too low: {_rec('refdes', 'exact_tp'):.2%}"
    assert _rec("value", "det_tp") >= 0.95, f"Values DetRec too low: {_rec('value', 'det_tp'):.2%}"
    assert _rec("value", "exact_tp") >= 0.90, f"Values ExactRec too low: {_rec('value', 'exact_tp'):.2%}"
    assert "rapidocr_onnxruntime" not in sys.modules
