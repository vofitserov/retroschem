#!/usr/bin/env python3
"""
Exhaustive OCR Recall Evaluation & Multi-Stage Parameter Tuning Harness.

Evaluates `extract_ocr_tokens` AND `extract_local_ocr_for_elements` against the
Gemini real-schematic OCR dataset (`training/gemini_ocr_dataset/`), tuning
strictly on the **Train** split and reporting unbiased generalization on the
**Held-Out Val** split.

Metrics computed (overall + by H, V, Subscripts, Numbers, Short 1-2 char,
RefDes, Values, Part Numbers):
  - Detection Recall, Detection Precision, Detection F1
  - End-to-End Text Recall (Exact & Fuzzy/Normalized)
  - End-to-End Text Precision & F1
  - Mean runtime per tile (ms)

Usage:
  .venv/bin/python training/tune_ocr_recall.py --eval-only --split both --mode both
  .venv/bin/python training/tune_ocr_recall.py --save-config
  .venv/bin/python training/tune_ocr_recall.py --weights training/self_improve_staging/candidates/electronics_ocr_v2_candidate.onnx --save-config
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.cv_pipeline import CVOptions, _preprocess_vintage_image
from backend.vector_decomp.electronics_ocr import (
    clear_electronics_ocr_cache,
    set_electronics_ocr_weights_override,
)
from backend.vector_decomp.ocr_annotator import (
    classify_text_token,
    extract_local_ocr_for_elements,
    extract_ocr_tokens,
)
from backend.vector_decomp.ocr_recall_config import (
    LEGACY_BASELINE_CONFIG,
    OCRRecallConfig,
    TUNED_CONFIG_PATH,
    get_ocr_recall_config,
    ocr_recall_config_override,
    save_ocr_recall_config,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement

DEFAULT_DATASET_DIR = ROOT / "training" / "gemini_ocr_dataset"


# ---------------------------------------------------------------------------
# 1. Dataset Loading (Resilient to Minor Schema Variations)
# ---------------------------------------------------------------------------

@dataclass
class GTBox:
    text: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    orientation: str                 # "H" | "V" | "V_DOWN"
    category: str                    # refdes, value, part_number, pin_number, voltage, net_label, number, other
    has_subscript: bool = False


@dataclass
class TileSample:
    tile_id: str
    brand: str
    split: str
    image_path: Path
    img_w: int
    img_h: int
    gt_boxes: List[GTBox]
    # Lazily cached preprocessed arrays & elements so sweeps run fast
    bgr: Optional[np.ndarray] = field(default=None, repr=False)
    gray: Optional[np.ndarray] = field(default=None, repr=False)
    binary: Optional[np.ndarray] = field(default=None, repr=False)
    elements: Optional[List[DetectedElement]] = field(default=None, repr=False)


def _resolve_image_path(raw_path: str, dataset_dir: Path) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    if (ROOT / p).is_file():
        return ROOT / p
    if (dataset_dir / p).is_file():
        return dataset_dir / p
    # Fallback search by filename in known tile directories
    name = p.name
    for base in (
        ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires",
        ROOT / "training" / "multi_brand_tiles" / "images",
        ROOT / "training" / "gemini_ic_tiles" / "images",
        ROOT / "training" / "yamaha_tiles" / "images",
        dataset_dir / "tiles",
    ):
        cand = base / name
        if cand.is_file():
            return cand
    return p


def _parse_gt_bbox(item: Dict[str, Any], img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    if "bbox" in item and isinstance(item["bbox"], (list, tuple)) and len(item["bbox"]) == 4:
        b = [float(v) for v in item["bbox"]]
        x, y, w, h = int(round(b[0])), int(round(b[1])), int(round(b[2])), int(round(b[3]))
        if w > 0 and h > 0:
            return (max(0, x), max(0, y), min(img_w - max(0, x), w), min(img_h - max(0, y), h))
    if "xyxy" in item and isinstance(item["xyxy"], (list, tuple)) and len(item["xyxy"]) == 4:
        x0, y0, x1, y1 = [int(round(float(v))) for v in item["xyxy"]]
        if x1 > x0 and y1 > y0:
            return (max(0, x0), max(0, y0), min(img_w, x1) - max(0, x0), min(img_h, y1) - max(0, y0))
    if "box_2d" in item and isinstance(item["box_2d"], (list, tuple)) and len(item["box_2d"]) == 4:
        ymin, xmin, ymax, xmax = [float(v) for v in item["box_2d"]]
        x0 = int(round(xmin * img_w / 1000.0))
        y0 = int(round(ymin * img_h / 1000.0))
        x1 = int(round(xmax * img_w / 1000.0))
        y1 = int(round(ymax * img_h / 1000.0))
        if x1 > x0 and y1 > y0:
            return (max(0, x0), max(0, y0), min(img_w, x1) - max(0, x0), min(img_h, y1) - max(0, y0))
    return None


def load_gemini_ocr_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> Tuple[List[TileSample], List[TileSample]]:
    """Load Train and Held-Out Val tiles from `training/gemini_ocr_dataset/`."""
    tiles_dir = dataset_dir / "tiles"
    manifest_path = dataset_dir / "manifest.json"

    tile_files: List[Tuple[Path, Optional[str]]] = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Support either list of tile dicts under "tiles" or split-keyed lists
        if isinstance(manifest.get("tiles"), list):
            for entry in manifest["tiles"]:
                if isinstance(entry, dict):
                    tid = entry.get("tile_id") or entry.get("id")
                    sp = entry.get("split")
                    tp = entry.get("annotation_path") or entry.get("tile_json") or entry.get("json_path")
                    if tp:
                        p = _resolve_image_path(str(tp), dataset_dir)
                    elif tid:
                        p = tiles_dir / f"{tid}.json"
                    else:
                        continue
                    if p.is_file():
                        tile_files.append((p, sp))
        else:
            for sp_key in ("train", "val"):
                entries = manifest.get(f"{sp_key}_tiles") or manifest.get(sp_key)
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, str):
                            p = tiles_dir / (entry if entry.endswith(".json") else f"{entry}.json")
                        elif isinstance(entry, dict):
                            tid = entry.get("tile_id") or entry.get("id")
                            tp = entry.get("annotation_path") or entry.get("tile_json") or entry.get("json_path")
                            p = _resolve_image_path(str(tp), dataset_dir) if tp else (tiles_dir / f"{tid}.json")
                        else:
                            continue
                        if p.is_file():
                            tile_files.append((p, sp_key))

    if not tile_files and tiles_dir.is_dir():
        for p in sorted(tiles_dir.glob("*.json")):
            tile_files.append((p, None))

    seen_ids: Set[str] = set()
    train_samples: List[TileSample] = []
    val_samples: List[TileSample] = []

    for json_path, split_hint in tile_files:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        tile_id = str(raw.get("tile_id") or json_path.stem)
        if tile_id in seen_ids:
            continue
        seen_ids.add(tile_id)

        split = str(raw.get("split") or split_hint or ("val" if "val" in tile_id or tile_id.startswith("tile_") else "train")).lower()
        brand = str(raw.get("brand") or ("pioneer" if "pioneer" in tile_id or tile_id.startswith("tile_") else ("yamaha" if "yamaha" in tile_id else "toshiba")))
        img_path = _resolve_image_path(str(raw.get("image_path") or ""), dataset_dir)
        if not img_path.is_file():
            continue

        img_w = int(raw.get("img_w") or raw.get("width") or 0)
        img_h = int(raw.get("img_h") or raw.get("height") or 0)
        if img_w <= 0 or img_h <= 0:
            im = cv2.imread(str(img_path))
            if im is None:
                continue
            img_h, img_w = im.shape[:2]

        raw_boxes = (
            raw.get("boxes")
            or raw.get("tokens")
            or raw.get("annotations")
            or raw.get("items")
            or raw.get("detections")
            or []
        )
        gt_boxes: List[GTBox] = []
        for item in raw_boxes:
            if not isinstance(item, dict):
                continue
            txt = str(item.get("text") or "").strip()
            if not txt:
                continue
            bb = _parse_gt_bbox(item, img_w, img_h)
            if bb is None:
                continue
            orient = str(item.get("orientation") or item.get("direction") or "H").upper()
            if orient not in ("H", "V", "V_DOWN"):
                orient = "V" if bb[3] > 1.35 * bb[2] else "H"
            cat = str(item.get("category") or "other").lower()
            has_sub = bool(item.get("has_subscript", False))
            gt_boxes.append(GTBox(text=txt, bbox=bb, orientation=orient, category=cat, has_subscript=has_sub))

        sample = TileSample(
            tile_id=tile_id,
            brand=brand,
            split=split,
            image_path=img_path,
            img_w=img_w,
            img_h=img_h,
            gt_boxes=gt_boxes,
        )
        if split == "val":
            val_samples.append(sample)
        else:
            train_samples.append(sample)

    return train_samples, val_samples


def _ensure_tile_prepared(sample: TileSample, *, need_elements: bool = False) -> None:
    if sample.bgr is None:
        bgr = cv2.imread(str(sample.image_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read tile image: {sample.image_path}")
        gray, binary, _, _, _ = _preprocess_vintage_image(bgr, CVOptions(auto_deskew=False))
        sample.bgr = bgr
        sample.gray = gray
        sample.binary = binary

    if need_elements and sample.elements is None:
        # Build real detected elements (or fallback dummy grid if YOLO unavailable) once per tile
        try:
            from backend.vision_model.detector import detect_schematic_elements_yolo

            els = detect_schematic_elements_yolo(sample.gray, sample.binary)
            if els:
                sample.elements = list(els)
        except Exception:
            sample.elements = None

        if not sample.elements:
            # Ensure local-OCR path covers the full tile even without YOLO weights
            h, w = sample.gray.shape[:2]
            sample.elements = [
                DetectedElement(
                    id="anchor_0",
                    comp_type="res",
                    bbox=(max(0, w // 4), max(0, h // 4), max(32, w // 2), max(32, h // 2)),
                    cx=w / 2.0,
                    cy=h / 2.0,
                    confidence=0.95,
                )
            ]


# ---------------------------------------------------------------------------
# 2. Honest Text Normalization & Spatial Matching Metrics
# ---------------------------------------------------------------------------

def _canon_text(s: str) -> str:
    t = (s or "").strip().upper()
    t = t.replace("μ", "U").replace("µ", "U").replace("Ω", "Ω")
    t = t.replace("（", "(").replace("）", ")").replace("，", ",")
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"^[,:;'\"]+|[,:;'\"]+$", "", t)
    return t


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _spatial_overlap(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> Tuple[float, float, bool]:
    """Return `(iou, contain_min, center_match)` between two `(x, y, w, h)` boxes."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh

    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0, 0.0, False

    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    iou = inter / max(1.0, area_a + area_b - inter)
    contain_min = inter / max(1.0, min(area_a, area_b))

    acx, acy = ax0 + 0.5 * aw, ay0 + 0.5 * ah
    bcx, bcy = bx0 + 0.5 * bw, by0 + 0.5 * bh
    center_in = (
        (bx0 - 2 <= acx <= bx1 + 2 and by0 - 2 <= acy <= by1 + 2)
        or (ax0 - 2 <= bcx <= ax1 + 2 and ay0 - 2 <= bcy <= ay1 + 2)
    )
    return iou, contain_min, center_in


def _is_spatial_match(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    iou, contain_min, center_in = _spatial_overlap(a, b)
    return iou >= 0.25 or contain_min >= 0.50 or center_in


def _text_match_grade(gt_text: str, tok: AnnotatedTextToken) -> int:
    """
    Compare GT text against an emitted `AnnotatedTextToken`.
    Returns:
      2 = Exact match (including canonical SPICE equivalence for values/nets, e.g. '4.7M'=='4.7Meg', '10/25' via raw_text)
      1 = Fuzzy / normalized match (<=1 edit on len>=4, or clean sub-token containment on combined boxes)
      0 = No match
    """
    gt_c = _canon_text(gt_text)
    if not gt_c:
        return 0

    pred_cands: Set[str] = set()
    for s in (tok.text, tok.raw_text):
        c = _canon_text(s)
        if c:
            pred_cands.add(c)
        # Also split multi-token raw boxes like "R57 100K" or "Q1, Q2 2SK30AW"
        for sub in re.split(r"[\s,:;=]+", (s or "").strip()):
            sc = _canon_text(sub)
            if sc:
                pred_cands.add(sc)

    if gt_c in pred_cands:
        return 2

    # Check canonical electronics value equivalence (e.g. GT "4.7M" -> "4.7MEG", GT "0.01" -> "10N", GT "GND" -> "0")
    try:
        gt_info = classify_text_token(gt_text)
        gt_norm = _canon_text(gt_info.get("text", ""))
        if gt_norm and gt_norm in pred_cands:
            # Guard against unrelated bare '0' matching 'GND' unless gt is actually GND/0V
            if not (gt_norm == "0" and gt_c not in ("0", "0V", "GND", "AGND", "DGND", "COM")):
                return 2
    except Exception:
        pass

    # Strip trailing 'V' / 'Ω' / 'OHM' / 'F' / 'H' equivalence (e.g. '12.4V' vs '12.4', '47UF' vs '47U', '100PF' vs '100P')
    def _strip_unit_alias(s: str) -> str:
        s2 = re.sub(r"MEG$", "M", s)
        s2 = re.sub(r"([UNP])F$", r"\1", s2)
        s2 = re.sub(r"OHM$", "", s2)
        s2 = s2.rstrip("Ω")
        return s2

    gt_u = _strip_unit_alias(gt_c)
    if gt_u and any(_strip_unit_alias(pc) == gt_u for pc in pred_cands):
        return 2

    # Strict: 1-character tokens NEVER get fuzzy credit for a different character!
    if len(gt_c) <= 1:
        return 0

    # Fuzzy match: sub-token containment on combined strings (len >= 2) or Levenshtein dist <= 1 (len >= 4)
    for pc in pred_cands:
        if len(pc) < 2:
            continue
        if len(gt_c) >= 2 and (gt_c in pc or pc in gt_c):
            # Avoid e.g. "10" matching "100K" as fuzzy unless lengths are close or GT is glued RefDes/value
            if min(len(gt_c), len(pc)) / float(max(len(gt_c), len(pc))) >= 0.50:
                return 1
        if len(gt_c) >= 4 and len(pc) >= 4:
            dist = _levenshtein(gt_c, pc)
            if dist <= 1 or (max(len(gt_c), len(pc)) >= 6 and dist <= 2):
                return 1
        elif len(gt_c) == 3 and len(pc) == 3:
            # Allow 1-char OCR confusable on 3-char tokens (e.g. 1/I, 0/O, 5/S) only
            if _levenshtein(gt_c, pc) == 1:
                return 1

    return 0


def _gt_is_number(gt: GTBox) -> bool:
    if gt.category in ("pin_number", "number", "voltage"):
        return True
    c = _canon_text(gt.text)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+)?V?", c):
        return True
    return False


def _gt_is_short(gt: GTBox) -> bool:
    alnum = re.sub(r"[^A-Za-z0-9]", "", gt.text)
    return 1 <= len(alnum) <= 2


def evaluate_dataset(
    samples: Sequence[TileSample],
    config: OCRRecallConfig,
    *,
    mode: str = "single",
    collect_misses: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate `extract_ocr_tokens` (`mode="single"`) or `extract_local_ocr_for_elements`
    (`mode="local"`) on `samples` under `config`.
    """
    cat_keys = [
        "overall",
        "horizontal",
        "vertical",
        "subscript",
        "numbers",
        "short_1_2",
        "pin_number",
        "refdes",
        "value",
        "part_number",
    ]
    counts: Dict[str, Dict[str, int]] = {
        k: {"total": 0, "det_tp": 0, "exact_tp": 0, "fuzzy_tp": 0}
        for k in cat_keys
    }

    total_preds = 0
    pred_det_tp = 0
    pred_exact_tp = 0
    pred_fuzzy_tp = 0
    runtimes_ms: List[float] = []
    per_tile: List[Dict[str, Any]] = []
    missed_examples: List[Dict[str, Any]] = []

    need_els = mode == "local"

    with ocr_recall_config_override(config):
        for sample in samples:
            _ensure_tile_prepared(sample, need_elements=need_els)
            assert sample.gray is not None and sample.binary is not None and sample.bgr is not None

            t0 = time.perf_counter()
            if mode == "local":
                h_t, w_t = sample.gray.shape[:2]
                preds = extract_local_ocr_for_elements(
                    sample.gray,
                    sample.binary,
                    sample.elements or [],
                    tile_windows=[(0, 0, w_t, h_t)],
                    target_tile_px=max(960, max(w_t, h_t)),
                    max_workers=1,
                    bgr=sample.bgr,
                )
            else:
                preds, _ = extract_ocr_tokens(
                    sample.gray,
                    sample.binary,
                    is_dense_sheet=False,
                    bgr=sample.bgr,
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            runtimes_ms.append(dt_ms)

            # Match each GT box against overlapping predicted tokens
            tile_det = 0
            tile_exact = 0
            tile_fuzzy = 0
            pred_matched_det = [False] * len(preds)
            pred_matched_exact = [False] * len(preds)
            pred_matched_fuzzy = [False] * len(preds)

            for gt in sample.gt_boxes:
                best_det = False
                best_grade = 0
                best_pred_txt = ""
                for pi, ptok in enumerate(preds):
                    if _is_spatial_match(gt.bbox, ptok.bbox):
                        best_det = True
                        pred_matched_det[pi] = True
                        grade = _text_match_grade(gt.text, ptok)
                        if grade >= 1:
                            pred_matched_fuzzy[pi] = True
                        if grade >= 2:
                            pred_matched_exact[pi] = True
                        if grade > best_grade:
                            best_grade = grade
                            best_pred_txt = ptok.text
                        elif best_grade == 0 and not best_pred_txt:
                            best_pred_txt = ptok.text

                buckets = ["overall"]
                if gt.orientation in ("V", "V_DOWN"):
                    buckets.append("vertical")
                else:
                    buckets.append("horizontal")
                if gt.has_subscript:
                    buckets.append("subscript")
                if _gt_is_number(gt):
                    buckets.append("numbers")
                if _gt_is_short(gt):
                    buckets.append("short_1_2")
                if gt.category == "pin_number":
                    buckets.append("pin_number")
                elif gt.category == "refdes":
                    buckets.append("refdes")
                elif gt.category == "value":
                    buckets.append("value")
                elif gt.category == "part_number":
                    buckets.append("part_number")

                for bk in buckets:
                    counts[bk]["total"] += 1
                    if best_det:
                        counts[bk]["det_tp"] += 1
                    if best_grade >= 2:
                        counts[bk]["exact_tp"] += 1
                    if best_grade >= 1:
                        counts[bk]["fuzzy_tp"] += 1

                if best_det:
                    tile_det += 1
                if best_grade >= 2:
                    tile_exact += 1
                if best_grade >= 1:
                    tile_fuzzy += 1

                if collect_misses and best_grade < 2:
                    missed_examples.append(
                        {
                            "tile_id": sample.tile_id,
                            "gt_text": gt.text,
                            "orientation": gt.orientation,
                            "category": gt.category,
                            "has_subscript": gt.has_subscript,
                            "bbox": list(gt.bbox),
                            "detected": best_det,
                            "pred_text": best_pred_txt,
                        }
                    )

            total_preds += len(preds)
            pred_det_tp += sum(1 for m in pred_matched_det if m)
            pred_exact_tp += sum(1 for m in pred_matched_exact if m)
            pred_fuzzy_tp += sum(1 for m in pred_matched_fuzzy if m)

            n_gt = max(1, len(sample.gt_boxes))
            per_tile.append(
                {
                    "tile_id": sample.tile_id,
                    "brand": sample.brand,
                    "n_gt": len(sample.gt_boxes),
                    "n_pred": len(preds),
                    "det_recall": tile_det / n_gt,
                    "exact_recall": tile_exact / n_gt,
                    "fuzzy_recall": tile_fuzzy / n_gt,
                    "runtime_ms": round(dt_ms, 1),
                }
            )

    def _safe_div(num: float, den: float) -> float:
        return (num / den) if den > 0 else 0.0

    def _f1(p: float, r: float) -> float:
        return (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0

    breakdown: Dict[str, Dict[str, Any]] = {}
    for k, c in counts.items():
        tot = c["total"]
        breakdown[k] = {
            "total": tot,
            "det_tp": c["det_tp"],
            "exact_tp": c["exact_tp"],
            "fuzzy_tp": c["fuzzy_tp"],
            "det_recall": _safe_div(c["det_tp"], tot),
            "exact_recall": _safe_div(c["exact_tp"], tot),
            "fuzzy_recall": _safe_div(c["fuzzy_tp"], tot),
        }

    det_prec = _safe_div(pred_det_tp, total_preds)
    exact_prec = _safe_div(pred_exact_tp, total_preds)
    fuzzy_prec = _safe_div(pred_fuzzy_tp, total_preds)

    ov = breakdown["overall"]
    summary = {
        "mode": mode,
        "n_tiles": len(samples),
        "total_gt": ov["total"],
        "total_preds": total_preds,
        "det_recall": ov["det_recall"],
        "det_precision": det_prec,
        "det_f1": _f1(det_prec, ov["det_recall"]),
        "exact_recall": ov["exact_recall"],
        "exact_precision": exact_prec,
        "exact_f1": _f1(exact_prec, ov["exact_recall"]),
        "fuzzy_recall": ov["fuzzy_recall"],
        "fuzzy_precision": fuzzy_prec,
        "fuzzy_f1": _f1(fuzzy_prec, ov["fuzzy_recall"]),
        "mean_runtime_ms": float(np.mean(runtimes_ms)) if runtimes_ms else 0.0,
        "breakdown": breakdown,
        "per_tile": per_tile,
    }
    if collect_misses:
        summary["missed_examples"] = missed_examples
    return summary


def compute_tuning_objective(metrics: Dict[str, Any]) -> float:
    """
    Balanced multi-category objective on the Train split:
    rewards high Exact/Fuzzy Recall across ALL categories (Overall, Numbers,
    Vertical, Subscripts, Short 1-2 char) while guarding Precision & Runtime.
    """
    bd = metrics["breakdown"]
    ov_exact_f1 = float(metrics["exact_f1"])
    ov_fuzzy_f1 = float(metrics["fuzzy_f1"])
    ov_exact_rec = float(metrics["exact_recall"])
    ov_det_rec = float(metrics["det_recall"])
    det_prec = float(metrics["det_precision"])
    fuzzy_prec = float(metrics["fuzzy_precision"])

    num_rec = float(bd["numbers"]["exact_recall"]) if bd["numbers"]["total"] > 0 else ov_exact_rec
    vert_rec = float(bd["vertical"]["exact_recall"]) if bd["vertical"]["total"] > 0 else ov_exact_rec
    sub_rec = float(bd["subscript"]["exact_recall"]) if bd["subscript"]["total"] > 0 else ov_exact_rec
    short_rec = float(bd["short_1_2"]["exact_recall"]) if bd["short_1_2"]["total"] > 0 else ov_exact_rec

    score = (
        0.28 * ov_exact_f1
        + 0.12 * ov_fuzzy_f1
        + 0.20 * ov_exact_rec
        + 0.10 * ov_det_rec
        + 0.10 * num_rec
        + 0.08 * vert_rec
        + 0.06 * sub_rec
        + 0.06 * short_rec
    )

    # Guard against precision collapse (wire/symbol noise flood)
    if det_prec < 0.72:
        score -= 0.45 * (0.72 - det_prec)
    if fuzzy_prec < 0.62:
        score -= 0.40 * (0.62 - fuzzy_prec)

    # Gentle latency regularization so full-sheet 9527x6806 stays snappy
    ms = float(metrics["mean_runtime_ms"])
    if ms > 1800.0:
        score -= 0.00004 * (ms - 1800.0)
    return score


def format_metrics_table(label: str, m: Dict[str, Any]) -> str:
    bd = m["breakdown"]
    lines = [
        f"=== {label} ({m['mode']}, {m['n_tiles']} tiles, {m['total_gt']} GT / {m['total_preds']} preds, {m['mean_runtime_ms']:.0f} ms/tile) ===",
        f"  Overall   : DetRec={m['det_recall']*100:5.1f}%  ExactRec={m['exact_recall']*100:5.1f}%  FuzzyRec={m['fuzzy_recall']*100:5.1f}%  DetPrec={m['det_precision']*100:5.1f}%  ExactPrec={m['exact_precision']*100:5.1f}%  ExactF1={m['exact_f1']*100:5.1f}%",
    ]
    for key, title in (
        ("horizontal", "Horiz (H) "),
        ("vertical", "Vert (V)  "),
        ("subscript", "Subscripts"),
        ("numbers", "Numbers   "),
        ("pin_number", "Pin Nums  "),
        ("short_1_2", "Short 1-2 "),
        ("refdes", "RefDes    "),
        ("value", "Values    "),
        ("part_number", "Part Nums "),
    ):
        c = bd[key]
        if c["total"] == 0:
            continue
        lines.append(
            f"  {title}: n={c['total']:4d}  DetRec={c['det_recall']*100:5.1f}%  ExactRec={c['exact_recall']*100:5.1f}%  FuzzyRec={c['fuzzy_recall']*100:5.1f}%"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Structured Multi-Stage Parameter Search (Strictly on Train Split)
# ---------------------------------------------------------------------------

def run_parameter_sweep(
    train_samples: Sequence[TileSample],
    *,
    verbose: bool = True,
) -> Tuple[OCRRecallConfig, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run a structured 5-stage coordinate/grid search strictly on `train_samples`.
    Returns `(best_config, best_train_metrics, sweep_log)`.
    """
    sweep_log: List[Dict[str, Any]] = []

    def _eval_cand(stage: str, name: str, cfg: OCRRecallConfig) -> Tuple[float, Dict[str, Any]]:
        m = evaluate_dataset(train_samples, cfg, mode="single")
        obj = compute_tuning_objective(m)
        rec = {
            "stage": stage,
            "name": name,
            "objective": round(obj, 5),
            "det_recall": round(m["det_recall"], 4),
            "exact_recall": round(m["exact_recall"], 4),
            "fuzzy_recall": round(m["fuzzy_recall"], 4),
            "det_precision": round(m["det_precision"], 4),
            "exact_precision": round(m["exact_precision"], 4),
            "exact_f1": round(m["exact_f1"], 4),
            "numbers_exact": round(m["breakdown"]["numbers"]["exact_recall"], 4),
            "vert_exact": round(m["breakdown"]["vertical"]["exact_recall"], 4),
            "sub_exact": round(m["breakdown"]["subscript"]["exact_recall"], 4),
            "mean_ms": round(m["mean_runtime_ms"], 1),
        }
        sweep_log.append(rec)
        if verbose:
            print(
                f"[{stage}] {name:30s} | obj={obj:.4f} | "
                f"DetR={m['det_recall']*100:5.1f}% ExR={m['exact_recall']*100:5.1f}% "
                f"DetP={m['det_precision']*100:5.1f}% ExF1={m['exact_f1']*100:5.1f}% | "
                f"Num={m['breakdown']['numbers']['exact_recall']*100:4.1f}% "
                f"V={m['breakdown']['vertical']['exact_recall']*100:4.1f}% "
                f"Sub={m['breakdown']['subscript']['exact_recall']*100:4.1f}% | "
                f"{m['mean_runtime_ms']:5.0f}ms",
                flush=True,
            )
        return obj, m

    # Stage 0: Legacy baseline
    base_obj, base_m = _eval_cand("S0_base", "legacy_baseline", LEGACY_BASELINE_CONFIG)
    best_cfg = LEGACY_BASELINE_CONFIG
    best_obj = base_obj
    best_m = base_m

    # Stage 1: DBNet H + V Thresholds, Unclip Ratios, Always-Run Vertical
    s1_grid = [
        ("db_030_bt024_ur160", dict(det_db_thresh=0.30, det_db_box_thresh=0.24, det_db_unclip_ratio=1.60, det_text_score=0.26, vert_det_db_thresh=0.30, vert_box_thresh=0.24, vert_unclip_ratio=1.60, vert_text_score=0.26, vert_min_aspect=0.46, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
        ("db_028_bt024_ur160", dict(det_db_thresh=0.28, det_db_box_thresh=0.24, det_db_unclip_ratio=1.60, det_text_score=0.25, vert_det_db_thresh=0.28, vert_box_thresh=0.24, vert_unclip_ratio=1.60, vert_text_score=0.25, vert_min_aspect=0.45, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
        ("db_028_bt020_ur160", dict(det_db_thresh=0.28, det_db_box_thresh=0.20, det_db_unclip_ratio=1.60, det_text_score=0.24, vert_det_db_thresh=0.28, vert_box_thresh=0.20, vert_unclip_ratio=1.60, vert_text_score=0.24, vert_min_aspect=0.44, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
        ("db_024_bt022_ur160", dict(det_db_thresh=0.24, det_db_box_thresh=0.22, det_db_unclip_ratio=1.60, det_text_score=0.24, vert_det_db_thresh=0.26, vert_box_thresh=0.22, vert_unclip_ratio=1.60, vert_text_score=0.24, vert_min_aspect=0.45, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
        ("db_024_bt024_ur170", dict(det_db_thresh=0.24, det_db_box_thresh=0.24, det_db_unclip_ratio=1.70, det_text_score=0.25, vert_det_db_thresh=0.24, vert_box_thresh=0.24, vert_unclip_ratio=1.70, vert_text_score=0.25, vert_min_aspect=0.45, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
        ("db_020_bt020_ur180", dict(det_db_thresh=0.20, det_db_box_thresh=0.20, det_db_unclip_ratio=1.80, det_text_score=0.22, vert_det_db_thresh=0.20, vert_box_thresh=0.20, vert_unclip_ratio=1.75, vert_text_score=0.22, vert_min_aspect=0.42, always_run_vertical_pass=True, run_vertical_on_dense_tiles=True)),
    ]
    s1_best_cfg = best_cfg
    s1_best_obj = -1e9
    for name, upd in s1_grid:
        cand = LEGACY_BASELINE_CONFIG.copy_with(**upd)
        obj, m = _eval_cand("S1_dbnet", name, cand)
        if obj > s1_best_obj:
            s1_best_obj, s1_best_cfg = obj, cand
        if obj > best_obj:
            best_obj, best_cfg, best_m = obj, cand, m

    # Stage 2: Electronics-OCR Rescue + Short-Token / Bare-Number Acceptance
    s2_grid = [
        ("eocr_H_cons_sc48", dict(enable_electronics_ocr_rescue=True, eocr_rescue_trigger_score=0.68, eocr_rescue_min_score=0.72, eocr_rescue_empty_min_score=0.84, single_char_min_score=0.48, single_char_eocr_min_score=0.74, bare_num_min_score=0.32, bare_num_eocr_min_score=0.66, eocr_rescue_vertical=False)),
        ("eocr_HV_cons_sc48", dict(enable_electronics_ocr_rescue=True, eocr_rescue_trigger_score=0.68, eocr_rescue_min_score=0.72, eocr_rescue_empty_min_score=0.84, single_char_min_score=0.48, single_char_eocr_min_score=0.74, bare_num_min_score=0.32, bare_num_eocr_min_score=0.66, eocr_rescue_vertical=True)),
        ("eocr_HV_bal_sc44", dict(enable_electronics_ocr_rescue=True, eocr_rescue_trigger_score=0.70, eocr_rescue_min_score=0.68, eocr_rescue_empty_min_score=0.80, single_char_min_score=0.44, single_char_eocr_min_score=0.70, bare_num_min_score=0.30, bare_num_eocr_min_score=0.62, eocr_rescue_vertical=True)),
        ("eocr_H_bal_sc44", dict(enable_electronics_ocr_rescue=True, eocr_rescue_trigger_score=0.70, eocr_rescue_min_score=0.68, eocr_rescue_empty_min_score=0.80, single_char_min_score=0.44, single_char_eocr_min_score=0.70, bare_num_min_score=0.30, bare_num_eocr_min_score=0.62, eocr_rescue_vertical=False)),
        ("eocr_HV_aggr_sc38", dict(enable_electronics_ocr_rescue=True, eocr_rescue_trigger_score=0.74, eocr_rescue_min_score=0.62, eocr_rescue_empty_min_score=0.76, single_char_min_score=0.38, single_char_eocr_min_score=0.64, bare_num_min_score=0.26, bare_num_eocr_min_score=0.58, eocr_rescue_vertical=True)),
    ]
    s2_best_cfg = s1_best_cfg
    s2_best_obj = s1_best_obj
    for name, upd in s2_grid:
        cand = s1_best_cfg.copy_with(**upd)
        obj, m = _eval_cand("S2_eocr", name, cand)
        if obj > s2_best_obj:
            s2_best_obj, s2_best_cfg = obj, cand
        if obj > best_obj:
            best_obj, best_cfg, best_m = obj, cand, m

    # Stage 3: Multi-Scale Upscaled Pass (1.5x / 1.75x)
    s3_grid = [
        ("upscale_off", dict(enable_upscale_pass=False)),
        ("upscale_150_h", dict(enable_upscale_pass=True, upscale_factor=1.50, upscale_db_thresh=0.22, upscale_box_thresh=0.26, upscale_unclip_ratio=1.80, upscale_run_vertical=False)),
        ("upscale_150_hv", dict(enable_upscale_pass=True, upscale_factor=1.50, upscale_db_thresh=0.22, upscale_box_thresh=0.26, upscale_unclip_ratio=1.80, upscale_run_vertical=True)),
        ("upscale_175_h", dict(enable_upscale_pass=True, upscale_factor=1.75, upscale_db_thresh=0.22, upscale_box_thresh=0.26, upscale_unclip_ratio=1.80, upscale_run_vertical=False)),
    ]
    s3_best_cfg = s2_best_cfg
    s3_best_obj = s2_best_obj
    for name, upd in s3_grid:
        cand = s2_best_cfg.copy_with(**upd)
        obj, m = _eval_cand("S3_scale", name, cand)
        if obj > s3_best_obj:
            s3_best_obj, s3_best_cfg = obj, cand
        if obj > best_obj:
            best_obj, best_cfg, best_m = obj, cand, m

    # Stage 4: Wire-Erased Connected-Component Residual Text Proposal Pass
    s4_grid = [
        ("cc_strict_84_88", dict(enable_cc_residual_pass=True, cc_min_wire_len=38, cc_min_score=0.84, cc_min_score_single=0.88, cc_enable_vertical=True, cc_cross_check_rapidocr=True)),
        ("cc_bal_78_84", dict(enable_cc_residual_pass=True, cc_min_wire_len=36, cc_min_score=0.78, cc_min_score_single=0.84, cc_enable_vertical=True, cc_cross_check_rapidocr=True)),
        ("cc_rec_72_78", dict(enable_cc_residual_pass=True, cc_min_wire_len=36, cc_min_score=0.72, cc_min_score_single=0.78, cc_enable_vertical=True, cc_cross_check_rapidocr=True)),
        ("cc_aggr_68_74", dict(enable_cc_residual_pass=True, cc_min_wire_len=32, cc_min_score=0.68, cc_min_score_single=0.74, cc_enable_vertical=True, cc_cross_check_rapidocr=True)),
        ("cc_h_only_76_82", dict(enable_cc_residual_pass=True, cc_min_wire_len=36, cc_min_score=0.76, cc_min_score_single=0.82, cc_enable_vertical=False, cc_cross_check_rapidocr=True)),
    ]
    s4_best_cfg = s3_best_cfg
    s4_best_obj = s3_best_obj
    for name, upd in s4_grid:
        cand = s3_best_cfg.copy_with(**upd)
        obj, m = _eval_cand("S4_cc_res", name, cand)
        if obj > s4_best_obj:
            s4_best_obj, s4_best_cfg = obj, cand
        if obj > best_obj:
            best_obj, best_cfg, best_m = obj, cand, m

    # Stage 5: Joint Polish around winning Stage 4 configuration
    # Check whether turning upscale off when CC residual is active gives nearly identical recall at 2x speed,
    # and check slight unclip / single-char threshold refinements!
    s5_cands: List[Tuple[str, Dict[str, Any]]] = [
        ("polish_inset2", dict(vert_whiten_h_inset=2)),
        ("polish_single_tight", dict(single_char_eocr_min_score=min(0.92, s4_best_cfg.single_char_eocr_min_score + 0.06), cc_min_score_single=min(0.94, s4_best_cfg.cc_min_score_single + 0.04))),
        ("polish_single_loose", dict(single_char_eocr_min_score=max(0.58, s4_best_cfg.single_char_eocr_min_score - 0.06), cc_min_score_single=max(0.68, s4_best_cfg.cc_min_score_single - 0.04))),
        ("polish_ur_plus01", dict(det_db_unclip_ratio=min(2.20, round(s4_best_cfg.det_db_unclip_ratio + 0.15, 2)), vert_unclip_ratio=min(2.15, round(s4_best_cfg.vert_unclip_ratio + 0.10, 2)))),
    ]
    if s4_best_cfg.enable_upscale_pass:
        s5_cands.append(("polish_no_upscale_with_cc", dict(enable_upscale_pass=False)))
    else:
        s5_cands.append(("polish_upscale150_with_cc", dict(enable_upscale_pass=True, upscale_factor=1.50, upscale_run_vertical=False)))

    for name, upd in s5_cands:
        cand = s4_best_cfg.copy_with(**upd)
        obj, m = _eval_cand("S5_polish", name, cand)
        if obj > best_obj:
            best_obj, best_cfg, best_m = obj, cand, m

    return best_cfg, best_m, sweep_log


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate & tune OCR recall on Gemini schematic OCR dataset.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate baseline vs current active config (no sweep).")
    parser.add_argument("--split", choices=["train", "val", "both"], default="both")
    parser.add_argument("--mode", choices=["single", "local", "both"], default="both")
    parser.add_argument("--weights", type=Path, default=None, help="Optional electronics_ocr ONNX weights override.")
    parser.add_argument("--max-tiles", type=int, default=0, help="Optional cap on tiles per split for quick smoke tests.")
    parser.add_argument("--save-config", action="store_true", help="Save tuned config to backend/vector_decomp/ocr_recall_tuned.json.")
    parser.add_argument("--report-out", type=Path, default=None, help="Path to save full JSON metrics report.")
    args = parser.parse_args()

    if args.weights is not None:
        set_electronics_ocr_weights_override(args.weights)
        clear_electronics_ocr_cache()
        print(f"Using electronics_ocr weights override: {args.weights}", flush=True)

    train_samples, val_samples = load_gemini_ocr_dataset(args.dataset_dir)
    if args.max_tiles > 0:
        train_samples = train_samples[: args.max_tiles]
        val_samples = val_samples[: args.max_tiles]

    print(
        f"Loaded Gemini OCR dataset from {args.dataset_dir}: "
        f"{len(train_samples)} train tiles ({sum(len(s.gt_boxes) for s in train_samples)} boxes), "
        f"{len(val_samples)} val tiles ({sum(len(s.gt_boxes) for s in val_samples)} boxes).",
        flush=True,
    )
    if not train_samples and not val_samples:
        print("ERROR: No tiles found in dataset directory!", file=sys.stderr)
        return 1

    modes = ["single", "local"] if args.mode == "both" else [args.mode]
    report: Dict[str, Any] = {"dataset_dir": str(args.dataset_dir), "modes": modes}

    if args.eval_only:
        active_cfg = get_ocr_recall_config()
        for m_name in modes:
            report[m_name] = {}
            if args.split in ("train", "both") and train_samples:
                b_tr = evaluate_dataset(train_samples, LEGACY_BASELINE_CONFIG, mode=m_name)
                a_tr = evaluate_dataset(train_samples, active_cfg, mode=m_name)
                print(format_metrics_table("BEFORE Train (Legacy)", b_tr))
                print(format_metrics_table("AFTER  Train (Active)", a_tr))
                report[m_name]["train_before"] = b_tr
                report[m_name]["train_after"] = a_tr
            if args.split in ("val", "both") and val_samples:
                b_va = evaluate_dataset(val_samples, LEGACY_BASELINE_CONFIG, mode=m_name, collect_misses=True)
                a_va = evaluate_dataset(val_samples, active_cfg, mode=m_name, collect_misses=True)
                print(format_metrics_table("BEFORE Val   (Legacy)", b_va))
                print(format_metrics_table("AFTER  Val   (Active)", a_va))
                report[m_name]["val_before"] = b_va
                report[m_name]["val_after"] = a_va
    else:
        if not train_samples:
            print("ERROR: Cannot run parameter sweep with 0 train tiles!", file=sys.stderr)
            return 1
        print("\n--- Running Multi-Stage Parameter Sweep Strictly on Train Split ---", flush=True)
        best_cfg, best_train_single, sweep_log = run_parameter_sweep(train_samples, verbose=True)
        report["best_config"] = best_cfg.to_dict()
        report["sweep_log"] = sweep_log

        print("\n=== BEST TUNED CONFIG ===")
        print(json.dumps(best_cfg.to_dict(), indent=2))

        for m_name in modes:
            report[m_name] = {}
            if train_samples:
                b_tr = evaluate_dataset(train_samples, LEGACY_BASELINE_CONFIG, mode=m_name)
                a_tr = best_train_single if m_name == "single" else evaluate_dataset(train_samples, best_cfg, mode=m_name)
                print("\n" + format_metrics_table("BEFORE Train (Legacy)", b_tr))
                print(format_metrics_table("AFTER  Train (Tuned) ", a_tr))
                report[m_name]["train_before"] = b_tr
                report[m_name]["train_after"] = a_tr
            if val_samples:
                b_va = evaluate_dataset(val_samples, LEGACY_BASELINE_CONFIG, mode=m_name, collect_misses=True)
                a_va = evaluate_dataset(val_samples, best_cfg, mode=m_name, collect_misses=True)
                print("\n" + format_metrics_table("BEFORE Held-Out Val (Legacy)", b_va))
                print(format_metrics_table("AFTER  Held-Out Val (Tuned) ", a_va))
                report[m_name]["val_before"] = b_va
                report[m_name]["val_after"] = a_va

        if args.save_config:
            meta = {
                "tuned_on_train_tiles": len(train_samples),
                "validated_on_val_tiles": len(val_samples),
                "weights_used": str(args.weights) if args.weights else "default",
                "train_single_exact_recall": round(report.get("single", {}).get("train_after", {}).get("exact_recall", 0.0), 4),
                "val_single_exact_recall": round(report.get("single", {}).get("val_after", {}).get("exact_recall", 0.0), 4),
                "val_single_det_recall": round(report.get("single", {}).get("val_after", {}).get("det_recall", 0.0), 4),
                "val_single_exact_f1": round(report.get("single", {}).get("val_after", {}).get("exact_f1", 0.0), 4),
            }
            out_cfg = save_ocr_recall_config(best_cfg, TUNED_CONFIG_PATH, metadata=meta)
            print(f"\nSaved tuned OCR recall config to: {out_cfg}", flush=True)

    rep_path = args.report_out or (args.dataset_dir / "tuning_report.json")
    try:
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved detailed evaluation report to: {rep_path}", flush=True)
    except Exception as exc:
        print(f"Warning: could not write report {rep_path}: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
