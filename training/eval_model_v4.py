#!/usr/bin/env python3
"""
Side-by-side benchmark harness comparing YOLOv11n-pose ONNX models (v3b vs v4a/v4b/...)
in the lean runtime `.venv` (zero PyTorch/Ultralytics dependency).

Evaluates:
  1. Model footprint (MB, target <= 6.5 MB) & CPU ONNX inference latency (ms).
  2. Held-out Yamaha CR-620 validation tiles (`training/yamaha_tiles/`):
     - Per-class Precision / Recall / F1 (components, junctions, crossings),
     - `gnd` recall, `antenna` FPs (and `gnd -> antenna` confusions),
     - Hard-negative legend tile FPs (especially `opamp` FPs),
     - Yamaha `ic` / `opamp` recall & precision,
     - Mean pin keypoint error (px) on matched TPs.
  3. Full Yamaha CR-620 E2E extraction (`tests/real_circuits/yamaha_schematic_2a6e70.jpg`):
     - Component counts by type, false `antenna` drop, false legend `opamp` drop,
       non-circuit blocks excluded, 8/8 Yamaha ICs + pin counts, distinct & total part numbers.
  4. Pioneer SX-550 regression gates:
     - 12-tile hi-res Gemini benchmark (all 4 F1 metrics MUST stay >= 0.95),
     - 4 Pioneer IC tile tests (`HA1137` 16p, `HA1138` 16p, `HA1156W-P` 14p, `TA7136P` 7p+7p = 60/60 pins!).

Usage:
    ./.venv/bin/python training/eval_model_v4.py \
        --baseline training/runs/pose/v3b_backup.onnx \
        --candidate training/runs/pose/yolov11n_circuit_v4a/weights/yolov11n_pose_circuit_v4a.onnx
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time
import warnings
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.vision_model.detector as detector_mod
from backend.cv_pipeline import extract_schematic_from_gif
from backend.models import CVOptions
from backend.vision_model.detector import VisionDetector
from backend.vision_model.schema import (
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    COMPONENT_CLASS_IDS,
    CROSSING_CLASS_ID,
    ID_TO_CLASS,
    JUNCTION_CLASS_ID,
    NUM_KEYPOINTS,
)
from tests.tile_benchmark.gemini_oracle import extract_ground_truth_with_gemini
from tests.tile_benchmark.validator import validate_tile_against_oracle

BENCH_DIR = REPO_ROOT / "tests" / "tile_benchmark"
HIRES_MANIFEST = BENCH_DIR / "tiles_sx550_hires" / "manifest.json"
HIRES_CACHE = BENCH_DIR / "oracle_cache_hires"
IC_TILES_DIR = BENCH_DIR / "tiles_sx550_ics"
YAMAHA_FULL_PATH = REPO_ROOT / "tests" / "real_circuits" / "yamaha_schematic_2a6e70.jpg"
DEFAULT_BASELINE = REPO_ROOT / "training" / "runs" / "pose" / "v3b_backup.onnx"
DEFAULT_YAMAHA_DIR = REPO_ROOT / "training" / "yamaha_tiles"

# Known non-circuit legend regions on upright 13200x10200 Yamaha CR-620 schematic:
# 1. Right-side TRANSISTOR, DIODE CONNECTION 3D package outline legend table
# 2. Bottom-left RESISTOR / CAPACITOR / FUSE symbol & rating tables
# 3. Bottom-left regional power-cord / model variant inset notes
YAMAHA_LEGEND_REGIONS_DEFAULT: List[Tuple[str, Tuple[int, int, int, int]]] = [
    ("right_pkg_legend", (10800, 1000, 13200, 8700)),
    ("bottom_left_symbol_table", (450, 6650, 4200, 8350)),
    ("bottom_left_model_notes", (450, 8800, 4200, 9950)),
]


@contextmanager
def use_onnx_weights(onnx_path: Path) -> Iterator[VisionDetector]:
    """Temporarily direct backend's singleton detector to `onnx_path` without overwriting production weights."""
    resolved = onnx_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"ONNX model not found: {resolved}")
    orig_default_path = detector_mod.DEFAULT_WEIGHTS_PATH
    orig_singleton = detector_mod._DEFAULT_DETECTOR
    det = VisionDetector(weights_path=resolved)
    detector_mod.DEFAULT_WEIGHTS_PATH = resolved
    detector_mod._DEFAULT_DETECTOR = det
    try:
        yield det
    finally:
        detector_mod.DEFAULT_WEIGHTS_PATH = orig_default_path
        detector_mod._DEFAULT_DETECTOR = orig_singleton


def _box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    p = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    r = tp / max(1, tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2.0 * p * r / max(1e-9, p + r) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def eval_footprint_and_latency(onnx_path: Path) -> Dict[str, Any]:
    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    sample_path = BENCH_DIR / "tiles_sx550_hires" / "tile_01_mic_preamp.png"
    img = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    det = VisionDetector(weights_path=onnx_path)
    # Warmup
    _ = det.detect(img)
    times_ms: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = det.detect(img)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "size_mb": round(size_mb, 3),
        "size_ok_le_6_5mb": size_mb <= 6.5,
        "median_ms": round(float(np.median(times_ms)), 2),
        "p90_ms": round(float(np.percentile(times_ms, 90)), 2),
    }


def _discover_yamaha_val_tiles(yamaha_dir: Path) -> List[Dict[str, Any]]:
    """
    Discover held-out Yamaha validation tiles from `yamaha_dir/manifest.json`.
    Handles flexible manifest layouts (`{"tiles": [...]}`, `{"val": [...]}`, or `[...]`).
    """
    manifest_path = yamaha_dir / "manifest.json"
    if not manifest_path.is_file():
        return []
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))

    entries: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("tiles"), list):
            entries = raw["tiles"]
        elif isinstance(raw.get("val"), list):
            for item in raw["val"]:
                if isinstance(item, dict):
                    item = dict(item)
                    item.setdefault("split", "val")
                    entries.append(item)
                elif isinstance(item, str):
                    entries.append({"tile_id": item, "split": "val"})

    val_items: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        split = str(entry.get("split", "")).lower()
        is_val = split in ("val", "valid", "validation", "test") or bool(entry.get("is_val"))
        if not is_val:
            continue
        tid = str(entry.get("tile_id") or entry.get("id") or entry.get("name") or "")
        # Resolve image path
        img_p: Optional[Path] = None
        for key in ("image_path", "image", "path", "filename"):
            if entry.get(key):
                cand = Path(str(entry[key]))
                if not cand.is_absolute():
                    if (REPO_ROOT / cand).is_file():
                        cand = REPO_ROOT / cand
                    elif (yamaha_dir / cand).is_file():
                        cand = yamaha_dir / cand
                    elif (yamaha_dir / "images" / cand.name).is_file():
                        cand = yamaha_dir / "images" / cand.name
                if cand.is_file():
                    img_p = cand
                    break
        if img_p is None and tid:
            for ext in (".png", ".jpg", ".jpeg"):
                cand = yamaha_dir / "images" / f"{tid}{ext}"
                if cand.is_file():
                    img_p = cand
                    break
        if img_p is None:
            continue
        if not tid:
            tid = img_p.stem

        # Resolve distilled label path
        lbl_p: Optional[Path] = None
        for ldir in (yamaha_dir / "labels_distilled", yamaha_dir / "labels"):
            cand = ldir / f"{img_p.stem}.txt"
            if cand.is_file():
                lbl_p = cand
                break
        if lbl_p is None:
            continue

        is_neg = bool(
            entry.get("hard_negative")
            or entry.get("is_hard_negative")
            or entry.get("is_negative")
            or entry.get("negative")
            or ("legend" in tid.lower())
            or ("neg" in tid.lower())
            or ("table" in tid.lower())
        )
        val_items.append({
            "tile_id": tid,
            "image_path": img_p,
            "label_path": lbl_p,
            "is_hard_negative": is_neg,
            "meta": entry,
        })
    return val_items


def _parse_yolo_pose_label(lbl_path: Path, img_w: int, img_h: int) -> List[Dict[str, Any]]:
    objs: List[Dict[str, Any]] = []
    text = lbl_path.read_text(encoding="utf-8").strip()
    if not text:
        return objs
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx = float(parts[1]) * img_w
        cy = float(parts[2]) * img_h
        bw = float(parts[3]) * img_w
        bh = float(parts[4]) * img_h
        box = (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh)
        kpts: List[Tuple[float, float, int]] = []
        if len(parts) >= 5 + 3 * NUM_KEYPOINTS:
            for k in range(NUM_KEYPOINTS):
                kx = float(parts[5 + 3 * k]) * img_w
                ky = float(parts[6 + 3 * k]) * img_h
                kv = int(float(parts[7 + 3 * k]))
                kpts.append((kx, ky, kv))
        objs.append({
            "class_id": cid,
            "comp_type": ID_TO_CLASS[cid],
            "box": box,
            "cx": cx,
            "cy": cy,
            "kpts": kpts,
        })
    return objs


def eval_yamaha_val_tiles(
    onnx_path: Path,
    yamaha_dir: Path,
    *,
    iou_thr: float = 0.45,
    jc_dist_px: float = 18.0,
    collect_errors: bool = False,
) -> Optional[Dict[str, Any]]:
    val_items = _discover_yamaha_val_tiles(yamaha_dir)
    if not val_items:
        return None

    det = VisionDetector(weights_path=onnx_path)
    per_cls_tp: Counter[str] = Counter()
    per_cls_fp: Counter[str] = Counter()
    per_cls_fn: Counter[str] = Counter()
    gnd_as_antenna = 0
    legend_fp_total = 0
    legend_fp_by_cls: Counter[str] = Counter()
    kpt_errors_px: List[float] = []
    tile_details: List[Dict[str, Any]] = []

    comp_ids_set = set(COMPONENT_CLASS_IDS)
    n_circuit_tiles = 0
    n_legend_tiles = 0

    for item in val_items:
        tid = item["tile_id"]
        img = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        gt_all = _parse_yolo_pose_label(item["label_path"], iw, ih)
        gt_comps = [o for o in gt_all if o["class_id"] in comp_ids_set]
        gt_juncs = [o for o in gt_all if o["class_id"] == JUNCTION_CLASS_ID]
        gt_cross = [o for o in gt_all if o["class_id"] == CROSSING_CLASS_ID]

        is_legend = item["is_hard_negative"] or (len(gt_all) == 0)
        if is_legend:
            n_legend_tiles += 1
        else:
            n_circuit_tiles += 1

        vres = det.detect(img)
        assert vres is not None

        pred_comps = [
            {
                "class_id": d.class_id,
                "comp_type": d.comp_type,
                "box": (float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3])),
                "conf": d.confidence,
                "kpts": [(kp.x, kp.y, kp.conf) for kp in d.keypoints],
            }
            for d in vres.detections
        ]

        if is_legend:
            legend_fp_total += len(pred_comps)
            for p in pred_comps:
                legend_fp_by_cls[p["comp_type"]] += 1
                per_cls_fp[p["comp_type"]] += 1
            if collect_errors:
                tile_details.append({
                    "tile_id": tid,
                    "is_legend": True,
                    "pred_count": len(pred_comps),
                    "pred_by_cls": dict(Counter(p["comp_type"] for p in pred_comps)),
                })
            continue

        # Exact-class optimal bipartite matching per class for components
        matched_gt: set[int] = set()
        matched_pred: set[int] = set()
        tile_tp = 0
        tile_fp = 0
        tile_fn = 0
        tile_errs: List[str] = []

        all_comp_classes = sorted({o["comp_type"] for o in gt_comps} | {p["comp_type"] for p in pred_comps})
        for cname in all_comp_classes:
            g_idxs = [i for i, o in enumerate(gt_comps) if o["comp_type"] == cname]
            p_idxs = [i for i, p in enumerate(pred_comps) if p["comp_type"] == cname]
            if not g_idxs:
                per_cls_fp[cname] += len(p_idxs)
                tile_fp += len(p_idxs)
                continue
            if not p_idxs:
                per_cls_fn[cname] += len(g_idxs)
                tile_fn += len(g_idxs)
                continue

            cost = np.ones((len(g_idxs), len(p_idxs)), dtype=np.float64)
            for r, gi in enumerate(g_idxs):
                for c, pi in enumerate(p_idxs):
                    iou = _box_iou(gt_comps[gi]["box"], pred_comps[pi]["box"])
                    cost[r, c] = 1.0 - iou
            rows, cols = linear_sum_assignment(cost)
            cls_tp = 0
            for r, c in zip(rows, cols):
                iou = 1.0 - float(cost[r, c])
                if iou >= iou_thr:
                    gi, pi = g_idxs[r], p_idxs[c]
                    matched_gt.add(gi)
                    matched_pred.add(pi)
                    cls_tp += 1
                    # Pin keypoint error on matched TPs
                    gt_kps = gt_comps[gi]["kpts"]
                    pr_kps = pred_comps[pi]["kpts"]
                    n_pins = min(CLASS_PIN_COUNT.get(cname, 0), len(gt_kps), len(pr_kps))
                    for k in range(n_pins):
                        gkx, gky, gkv = gt_kps[k]
                        pkx, pky, pkv = pr_kps[k]
                        if gkv > 0 and pkv >= 0.20:
                            kpt_errors_px.append(math.hypot(pkx - gkx, pky - gky))

            per_cls_tp[cname] += cls_tp
            per_cls_fp[cname] += len(p_idxs) - cls_tp
            per_cls_fn[cname] += len(g_idxs) - cls_tp
            tile_tp += cls_tp
            tile_fp += len(p_idxs) - cls_tp
            tile_fn += len(g_idxs) - cls_tp

        # Count specific `gnd -> antenna` confusions among unmatched preds
        for pi, p in enumerate(pred_comps):
            if pi in matched_pred:
                continue
            if p["comp_type"] == "antenna":
                for gi, g in enumerate(gt_comps):
                    if g["comp_type"] == "gnd" and _box_iou(g["box"], p["box"]) >= 0.25:
                        gnd_as_antenna += 1
                        break
            if collect_errors:
                # Check if it overlaps a different GT class
                best_g, best_iou = None, 0.0
                for gi, g in enumerate(gt_comps):
                    ov = _box_iou(g["box"], p["box"])
                    if ov > best_iou:
                        best_iou, best_g = ov, g["comp_type"]
                if best_iou >= 0.25:
                    tile_errs.append(f"MISCLS pred={p['comp_type']}({p['conf']:.2f}) vs gt={best_g} iou={best_iou:.2f}")
                else:
                    tile_errs.append(f"FP {p['comp_type']}({p['conf']:.2f}) at ({int(p['box'][0])},{int(p['box'][1])})")

        if collect_errors:
            for gi, g in enumerate(gt_comps):
                if gi not in matched_gt:
                    tile_errs.append(f"FN {g['comp_type']} at ({int(g['box'][0])},{int(g['box'][1])})")

        # Junctions & Crossings point-distance matching
        for cname, g_pts, p_pts in (
            ("junction", [(g["cx"], g["cy"]) for g in gt_juncs], [(j.x, j.y) for j in vres.junctions]),
            ("crossing", [(g["cx"], g["cy"]) for g in gt_cross], [(c.x, c.y) for c in vres.crossings]),
        ):
            if not g_pts:
                per_cls_fp[cname] += len(p_pts)
                continue
            if not p_pts:
                per_cls_fn[cname] += len(g_pts)
                continue
            dmat = np.zeros((len(g_pts), len(p_pts)), dtype=np.float64)
            for r, (gx, gy) in enumerate(g_pts):
                for c, (px, py) in enumerate(p_pts):
                    dmat[r, c] = math.hypot(px - gx, py - gy)
            rows, cols = linear_sum_assignment(dmat)
            tp_jc = sum(1 for r, c in zip(rows, cols) if dmat[r, c] <= jc_dist_px)
            per_cls_tp[cname] += tp_jc
            per_cls_fp[cname] += len(p_pts) - tp_jc
            per_cls_fn[cname] += len(g_pts) - tp_jc

        if collect_errors:
            tile_details.append({
                "tile_id": tid,
                "is_legend": False,
                "gt_comps": len(gt_comps),
                "pred_comps": len(pred_comps),
                "tp": tile_tp,
                "fp": tile_fp,
                "fn": tile_fn,
                "errors": tile_errs[:20],
            })

    # Aggregate component metrics (classes 0..17, including legend FPs!)
    comp_names = [CLASS_NAMES[i] for i in COMPONENT_CLASS_IDS]
    tot_tp = sum(per_cls_tp[c] for c in comp_names)
    tot_fp = sum(per_cls_fp[c] for c in comp_names)
    tot_fn = sum(per_cls_fn[c] for c in comp_names)

    per_class: Dict[str, Any] = {}
    for cname in CLASS_NAMES:
        tp, fp, fn = per_cls_tp[cname], per_cls_fp[cname], per_cls_fn[cname]
        if tp + fp + fn > 0:
            per_class[cname] = _prf(tp, fp, fn)

    return {
        "n_val_tiles": len(val_items),
        "n_circuit_tiles": n_circuit_tiles,
        "n_legend_tiles": n_legend_tiles,
        "overall_components": _prf(tot_tp, tot_fp, tot_fn),
        "junction": _prf(per_cls_tp["junction"], per_cls_fp["junction"], per_cls_fn["junction"]),
        "crossing": _prf(per_cls_tp["crossing"], per_cls_fp["crossing"], per_cls_fn["crossing"]),
        "gnd_as_antenna_confusions": gnd_as_antenna,
        "antenna_fp": per_cls_fp["antenna"],
        "legend_fp_total": legend_fp_total,
        "legend_opamp_fp": legend_fp_by_cls["opamp"],
        "legend_fp_by_cls": dict(legend_fp_by_cls),
        "mean_kpt_err_px": round(float(np.mean(kpt_errors_px)), 2) if kpt_errors_px else None,
        "per_class": per_class,
        "tile_details": tile_details if collect_errors else [],
    }


def eval_yamaha_full_sheet(onnx_path: Path) -> Optional[Dict[str, Any]]:
    if not YAMAHA_FULL_PATH.is_file():
        return None
    raw = YAMAHA_FULL_PATH.read_bytes()
    with use_onnx_weights(onnx_path):
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            t0 = time.perf_counter()
            res = extract_schematic_from_gif(raw, filename=YAMAHA_FULL_PATH.name, options=CVOptions())
            elapsed_s = time.perf_counter() - t0

    sch = res["schematic"]
    meta = res["meta"]
    comps = sch.components
    type_counts = Counter(c.type for c in comps)

    def _in_rect(comp: Any, rect: Tuple[int, int, int, int]) -> bool:
        rx0, ry0, rx1, ry1 = rect
        if comp.source_bbox and len(comp.source_bbox) == 4:
            bx, by, bw, bh = comp.source_bbox
            cx, cy = bx + 0.5 * bw, by + 0.5 * bh
        else:
            cx, cy = float(comp.x), float(comp.y)
        return rx0 <= cx <= rx1 and ry0 <= cy <= ry1

    legend_comps_total = 0
    legend_opamps = 0
    legend_by_region: Dict[str, Dict[str, int]] = {}
    for rname, rect in YAMAHA_LEGEND_REGIONS_DEFAULT:
        in_r = [c for c in comps if _in_rect(c, rect)]
        cnt = Counter(c.type for c in in_r)
        legend_by_region[rname] = dict(cnt)
        legend_comps_total += len(in_r)
        legend_opamps += cnt["opamp"] + cnt["opamp2"]

    # Iconic 8 Yamaha CR-620 ICs:
    # 1x LA1240 (16p), 1x IG02920 (20p), 2x uPC577H, 2x IG02950, 2x IG02980
    target_ics = {"LA1240": 1, "IG02920": 1, "UPC577H": 2, "IG02950": 2, "IG02980": 2}
    pn_counts = Counter((c.part_number or "").upper() for c in comps if c.part_number)

    ic_inventory: List[Dict[str, Any]] = []
    matched_target_ics = 0
    for pn_key, expected_n in target_ics.items():
        matched_target_ics += min(expected_n, pn_counts[pn_key])

    for c in comps:
        pn_u = (c.part_number or "").upper()
        if c.type in ("ic", "opamp", "opamp2") and pn_u in target_ics:
            pins = (c.annotations or {}).get("ic_pins") or []
            ic_inventory.append({
                "refdes": c.refdes,
                "type": c.type,
                "part_number": c.part_number,
                "pin_count": len(pins),
                "bbox": list(c.source_bbox) if c.source_bbox else None,
            })

    la1240_pins = max(
        (len((c.annotations or {}).get("ic_pins") or []) for c in comps if (c.part_number or "").upper() == "LA1240"),
        default=0,
    )
    ig02920_pins = max(
        (len((c.annotations or {}).get("ic_pins") or []) for c in comps if (c.part_number or "").upper() == "IG02920"),
        default=0,
    )

    gnd_labels = sum(
        1 for lbl in sch.labels
        if str(getattr(lbl, "name", "") or "").upper() in ("0", "GND")
    )
    ncb = meta.get("non_circuit_blocks", 0)
    non_circuit_count = len(ncb) if isinstance(ncb, (list, tuple)) else int(ncb or 0)
    core_semis = ("2SC1815", "2SC2320", "2SC2240", "2SA999", "2SD669", "1S1555", "1S1885", "W06C", "W03B")
    core_semis_found = sum(1 for s in core_semis if pn_counts[s] >= 1)
    hz_zener_found = (pn_counts["HZ6C"] + pn_counts["HZ12C"] + pn_counts["HZ6B"]) >= 1

    # Check test_yamaha_schematic.py thresholds
    test_gates = {
        "comps_ge_500": len(comps) >= 500,
        "wires_ge_2500": len(sch.wires) >= 2500,
        "la1240_pins_ge_14": la1240_pins >= 14,
        "ig02920_pins_ge_16": ig02920_pins >= 16,
        "target_ics_8_of_8": matched_target_ics == 8,
        "core_semis_9_of_9": core_semis_found == len(core_semis),
        "hz_zener_found": hz_zener_found,
        "distinct_pns_ge_20": len(pn_counts) >= 20,
        "total_pns_ge_40": sum(pn_counts.values()) >= 40,
    }

    return {
        "elapsed_s": round(elapsed_s, 2),
        "total_components": len(comps),
        "total_wires": len(sch.wires),
        "total_junctions": len(sch.junctions),
        "gnd_labels": gnd_labels,
        "vision_detections": int(meta.get("vision_detections", 0)),
        "vision_junctions": int(meta.get("vision_junctions", 0)),
        "vision_crossings": int(meta.get("vision_crossings", 0)),
        "non_circuit_blocks": non_circuit_count,
        "type_counts": dict(type_counts),
        "antenna_count": int(type_counts["antenna"]),
        "opamp_count": int(type_counts["opamp"] + type_counts["opamp2"]),
        "ic_count": int(type_counts["ic"]),
        "legend_comps_total": legend_comps_total,
        "legend_opamp_fp": legend_opamps,
        "legend_by_region": legend_by_region,
        "target_ics_found": matched_target_ics,
        "target_ics_breakdown": {k: int(pn_counts[k]) for k in target_ics},
        "la1240_pins": la1240_pins,
        "ig02920_pins": ig02920_pins,
        "ic_inventory": ic_inventory,
        "distinct_part_numbers": len(pn_counts),
        "total_assigned_part_numbers": int(sum(pn_counts.values())),
        "core_semis_found": core_semis_found,
        "all_yamaha_test_gates_pass": all(test_gates.values()),
        "test_gates": test_gates,
    }


def eval_pioneer_benchmarks(onnx_path: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    with use_onnx_weights(onnx_path):
        # 1. Pioneer SX-550 12-tile Gemini benchmark
        if HIRES_MANIFEST.is_file():
            manifest = json.loads(HIRES_MANIFEST.read_text(encoding="utf-8"))
            reports = []
            t0 = time.perf_counter()
            for entry in manifest:
                tid = entry["tile_id"]
                raw_p = Path(entry["image_path"])
                img_path = raw_p if raw_p.is_absolute() else (REPO_ROOT / raw_p)
                cache_file = HIRES_CACHE / f"{tid}.json"
                gt = extract_ground_truth_with_gemini(img_path, cache_path=cache_file)
                reports.append(validate_tile_against_oracle(tid, img_path, gt))
            dt_12 = time.perf_counter() - t0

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

            per_tile = {
                r.tile_id: {
                    "elem_f1": round(r.element_f1, 4),
                    "conn_f1": round(r.connection_f1, 4),
                    "matched": f"{r.matched_elements}/{r.oracle_complete_elements}",
                }
                for r in reports
            }
            out["sx550_12_tile"] = {
                "elapsed_s": round(dt_12, 2),
                "micro_elem_f1": round(micro_ef1, 4),
                "macro_elem_f1": round(macro_ef1, 4),
                "micro_conn_f1": round(micro_cf1, 4),
                "macro_conn_f1": round(macro_cf1, 4),
                "pass_ge_095": all(v >= 0.95 for v in (micro_ef1, macro_ef1, micro_cf1, macro_cf1)),
                "per_tile": per_tile,
            }

        # 2. 4 Pioneer IC tile tests (must stay 60/60 pins!)
        dip_specs = [
            ("ic_01_fm_if_ha1137.png", "HA1137", 16, {"15"}),
            ("ic_02_am_tuner_ha1138.png", "HA1138", 16, set()),
            ("ic_03_mpx_ha1156w.png", "HA1156W-P", 14, set()),
        ]
        ic_results: Dict[str, Any] = {}
        total_pins_matched = 0
        all_ic_pass = True

        for fname, exp_part, exp_pins, exp_nc in dip_specs:
            tp = IC_TILES_DIR / fname
            if not tp.is_file():
                continue
            res = extract_schematic_from_gif(tp.read_bytes(), filename=fname, options=CVOptions())
            sch = res["schematic"]
            ics = [c for c in sch.components if c.type == "ic"]
            ok = True
            pin_cnt = 0
            part_got = None
            if len(ics) != 1:
                ok = False
            else:
                ic = ics[0]
                part_got = ic.part_number
                if not (part_got and exp_part.split("-")[0] in part_got.upper()):
                    ok = False
                ic_pins = (ic.annotations or {}).get("ic_pins") or []
                pin_nums = {str(p["pin"]) for p in ic_pins}
                exp_set = {str(i) for i in range(1, exp_pins + 1)}
                pin_cnt = len(pin_nums & exp_set)
                if len(ic_pins) != exp_pins or pin_nums != exp_set:
                    ok = False
                for ncp in exp_nc:
                    m = [p for p in ic_pins if str(p["pin"]) == ncp]
                    if not (m and m[0].get("connected") is False):
                        ok = False
                conn_nets = [p for p in ic_pins if p.get("connected", True) and p.get("net") and p["net"] != "NC"]
                if len(conn_nets) < exp_pins - len(exp_nc) - 2:
                    ok = False
            total_pins_matched += pin_cnt
            all_ic_pass = all_ic_pass and ok
            ic_results[fname] = {
                "ok": ok,
                "ics_found": len(ics),
                "part_number": part_got,
                "pins_matched": f"{pin_cnt}/{exp_pins}",
            }

        # Dual 7-pin TA7136P op-amp tile
        op_path = IC_TILES_DIR / "ic_04_phono_ta7136p.png"
        if op_path.is_file():
            res = extract_schematic_from_gif(op_path.read_bytes(), filename=op_path.name, options=CVOptions())
            sch = res["schematic"]
            opamps = [c for c in sch.components if c.type in ("opamp", "opamp2")]
            ok = len(opamps) == 2
            pin_cnt = 0
            for op in opamps:
                if not (op.part_number and "TA7136" in op.part_number.upper()):
                    ok = False
                ic_pins = (op.annotations or {}).get("ic_pins") or []
                pin_nums = {str(p["pin"]) for p in ic_pins}
                pin_cnt += len(pin_nums & {"1", "2", "3", "4", "5", "6", "7"})
                if len(ic_pins) != 7 or pin_nums != {"1", "2", "3", "4", "5", "6", "7"}:
                    ok = False
                traced = [p for p in ic_pins if p.get("net") and p["net"] != "NC"]
                if len(traced) < 5:
                    ok = False
            total_pins_matched += pin_cnt
            all_ic_pass = all_ic_pass and ok
            ic_results[op_path.name] = {
                "ok": ok,
                "opamps_found": len(opamps),
                "pins_matched": f"{pin_cnt}/14",
            }

        out["pioneer_ic_tiles"] = {
            "total_pins": f"{total_pins_matched}/60",
            "pass_60_of_60": all_ic_pass and (total_pins_matched == 60),
            "tiles": ic_results,
        }

    return out


def evaluate_model(
    label: str,
    onnx_path: Path,
    yamaha_dir: Path,
    *,
    skip_yamaha_full: bool = False,
    skip_pioneer: bool = False,
    collect_errors: bool = False,
) -> Dict[str, Any]:
    print(f"\n{'=' * 78}\nEvaluating [{label}]: {onnx_path}\n{'=' * 78}")
    res: Dict[str, Any] = {
        "label": label,
        "onnx_path": str(onnx_path),
    }

    res["footprint"] = eval_footprint_and_latency(onnx_path)
    fp = res["footprint"]
    print(f"  Footprint : {fp['size_mb']:.3f} MB (<=6.5MB: {fp['size_ok_le_6_5mb']}) | CPU latency median={fp['median_ms']}ms p90={fp['p90_ms']}ms")

    yv = eval_yamaha_val_tiles(onnx_path, yamaha_dir, collect_errors=collect_errors)
    res["yamaha_val"] = yv
    if yv is not None:
        oc = yv["overall_components"]
        print(
            f"  Yamaha Val: ({yv['n_circuit_tiles']} circuit + {yv['n_legend_tiles']} legend tiles) "
            f"Comp P={oc['precision']:.4f} R={oc['recall']:.4f} F1={oc['f1']:.4f} "
            f"| gnd_as_ant={yv['gnd_as_antenna_confusions']} ant_FP={yv['antenna_fp']} "
            f"| legend_FP={yv['legend_fp_total']} (opamp={yv['legend_opamp_fp']}) "
            f"| kpt_err={yv['mean_kpt_err_px']}px"
        )
        for key_cls in ("gnd", "antenna", "opamp", "ic", "res", "cap", "polcap", "npn", "pnp", "diode", "zener", "ind", "transformer", "junction", "crossing"):
            if key_cls in yv["per_class"]:
                m = yv["per_class"][key_cls]
                print(f"    - {key_cls:11s}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (TP={m['tp']} FP={m['fp']} FN={m['fn']})")
        if collect_errors and yv["tile_details"]:
            print("  Yamaha Val Per-Tile Errors:")
            for td in yv["tile_details"]:
                if td["is_legend"]:
                    print(f"    [LEGEND] {td['tile_id']}: preds={td['pred_count']} {td['pred_by_cls']}")
                else:
                    print(f"    [CIRC]   {td['tile_id']}: TP={td['tp']} FP={td['fp']} FN={td['fn']} | {td['errors'][:8]}")
    else:
        print(f"  Yamaha Val: (skipped — no manifest/val tiles yet under {yamaha_dir})")

    if not skip_yamaha_full:
        yf = eval_yamaha_full_sheet(onnx_path)
        res["yamaha_full"] = yf
        if yf is not None:
            print(
                f"  Yamaha Full: {yf['elapsed_s']}s | comps={yf['total_components']} wires={yf['total_wires']} "
                f"non_circ_blks={yf['non_circuit_blocks']} | gnd_lbls={yf['gnd_labels']} "
                f"| ant={yf['antenna_count']} opamp={yf['opamp_count']} (legend_opamp={yf['legend_opamp_fp']}, legend_all={yf['legend_comps_total']}) "
                f"| ICs={yf['target_ics_found']}/8 (LA1240={yf['la1240_pins']}p, IG02920={yf['ig02920_pins']}p) "
                f"| PNs={yf['distinct_part_numbers']} distinct / {yf['total_assigned_part_numbers']} total "
                f"| gates_ok={yf['all_yamaha_test_gates_pass']}"
            )
            print(f"    Type counts: {yf['type_counts']}")
            print(f"    Legend regions: {yf['legend_by_region']}")
            print(f"    Target ICs: {yf['target_ics_breakdown']}")

    if not skip_pioneer:
        pb = eval_pioneer_benchmarks(onnx_path)
        res["pioneer"] = pb
        s12 = pb.get("sx550_12_tile")
        if s12:
            print(
                f"  Pioneer 12T: micro_EF1={s12['micro_elem_f1']:.4f} macro_EF1={s12['macro_elem_f1']:.4f} "
                f"micro_CF1={s12['micro_conn_f1']:.4f} macro_CF1={s12['macro_conn_f1']:.4f} "
                f"PASS(>=0.95)={s12['pass_ge_095']} ({s12['elapsed_s']}s)"
            )
        pic = pb.get("pioneer_ic_tiles")
        if pic:
            print(f"  Pioneer ICs: {pic['total_pins']} PASS(60/60)={pic['pass_60_of_60']} | {pic['tiles']}")

    return res


def print_comparison_table(results: Sequence[Dict[str, Any]]) -> None:
    if len(results) < 2:
        return
    print(f"\n{'=' * 96}\nSIDE-BY-SIDE COMPARISON TABLE\n{'=' * 96}")
    headers = ["Metric"] + [r["label"] for r in results]
    rows: List[List[str]] = []

    def _add(name: str, getter):
        vals = [str(getter(r)) for r in results]
        rows.append([name] + vals)

    _add("ONNX size (MB) [<=6.5]", lambda r: f"{r['footprint']['size_mb']:.3f}")
    _add("CPU latency median (ms)", lambda r: f"{r['footprint']['median_ms']:.2f}")

    if any(r.get("yamaha_val") for r in results):
        _add("Yamaha Val Comp F1", lambda r: f"{r['yamaha_val']['overall_components']['f1']:.4f}" if r.get("yamaha_val") else "-")
        _add("Yamaha Val Comp P / R", lambda r: f"{r['yamaha_val']['overall_components']['precision']:.3f}/{r['yamaha_val']['overall_components']['recall']:.3f}" if r.get("yamaha_val") else "-")
        _add("Yamaha Val gnd F1 (R)", lambda r: (
            f"{r['yamaha_val']['per_class']['gnd']['f1']:.3f} ({r['yamaha_val']['per_class']['gnd']['recall']:.3f})"
            if r.get("yamaha_val") and "gnd" in r["yamaha_val"]["per_class"] else "-"
        ))
        _add("Yamaha Val antenna FP (gnd->ant)", lambda r: f"{r['yamaha_val']['antenna_fp']} ({r['yamaha_val']['gnd_as_antenna_confusions']})" if r.get("yamaha_val") else "-")
        _add("Yamaha Val legend FP (opamp)", lambda r: f"{r['yamaha_val']['legend_fp_total']} ({r['yamaha_val']['legend_opamp_fp']})" if r.get("yamaha_val") else "-")
        _add("Yamaha Val ic F1", lambda r: f"{r['yamaha_val']['per_class']['ic']['f1']:.3f}" if r.get("yamaha_val") and "ic" in r["yamaha_val"]["per_class"] else "-")
        _add("Yamaha Val opamp F1", lambda r: f"{r['yamaha_val']['per_class']['opamp']['f1']:.3f}" if r.get("yamaha_val") and "opamp" in r["yamaha_val"]["per_class"] else "-")
        _add("Yamaha Val junction / crossing F1", lambda r: f"{r['yamaha_val']['junction']['f1']:.3f} / {r['yamaha_val']['crossing']['f1']:.3f}" if r.get("yamaha_val") else "-")
        _add("Yamaha Val mean kpt err (px)", lambda r: f"{r['yamaha_val']['mean_kpt_err_px']}" if r.get("yamaha_val") else "-")

    if any(r.get("yamaha_full") for r in results):
        _add("Yamaha Full components", lambda r: r["yamaha_full"]["total_components"] if r.get("yamaha_full") else "-")
        _add("Yamaha Full antenna (false drop)", lambda r: r["yamaha_full"]["antenna_count"] if r.get("yamaha_full") else "-")
        _add("Yamaha Full legend opamp / all", lambda r: f"{r['yamaha_full']['legend_opamp_fp']} / {r['yamaha_full']['legend_comps_total']}" if r.get("yamaha_full") else "-")
        _add("Yamaha Full non_circuit_blocks", lambda r: r["yamaha_full"]["non_circuit_blocks"] if r.get("yamaha_full") else "-")
        _add("Yamaha Full GND labels", lambda r: r["yamaha_full"]["gnd_labels"] if r.get("yamaha_full") else "-")
        _add("Yamaha Full target ICs (/8)", lambda r: f"{r['yamaha_full']['target_ics_found']}/8 (LA={r['yamaha_full']['la1240_pins']}p,IG={r['yamaha_full']['ig02920_pins']}p)" if r.get("yamaha_full") else "-")
        _add("Yamaha Full PNs (distinct/tot)", lambda r: f"{r['yamaha_full']['distinct_part_numbers']}/{r['yamaha_full']['total_assigned_part_numbers']}" if r.get("yamaha_full") else "-")
        _add("Yamaha Full test gates PASS", lambda r: r["yamaha_full"]["all_yamaha_test_gates_pass"] if r.get("yamaha_full") else "-")

    if any(r.get("pioneer") for r in results):
        _add("Pioneer 12T micro_EF1 [>=0.95]", lambda r: f"{r['pioneer']['sx550_12_tile']['micro_elem_f1']:.4f}" if r.get("pioneer") else "-")
        _add("Pioneer 12T macro_EF1 [>=0.95]", lambda r: f"{r['pioneer']['sx550_12_tile']['macro_elem_f1']:.4f}" if r.get("pioneer") else "-")
        _add("Pioneer 12T micro_CF1 [>=0.95]", lambda r: f"{r['pioneer']['sx550_12_tile']['micro_conn_f1']:.4f}" if r.get("pioneer") else "-")
        _add("Pioneer 12T macro_CF1 [>=0.95]", lambda r: f"{r['pioneer']['sx550_12_tile']['macro_conn_f1']:.4f}" if r.get("pioneer") else "-")
        _add("Pioneer 4 IC tiles [60/60]", lambda r: f"{r['pioneer']['pioneer_ic_tiles']['total_pins']} ({r['pioneer']['pioneer_ic_tiles']['pass_60_of_60']})" if r.get("pioneer") else "-")

    col_w = [max(len(headers[i]), max(len(row[i]) for row in rows)) + 2 for i in range(len(headers))]
    fmt = " | ".join(f"{{:<{w}}}" for w in col_w)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in col_w))
    for row in rows:
        print(fmt.format(*row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv11n-pose ONNX models on Yamaha CR-620 + Pioneer SX-550.")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="Baseline ONNX path (v3b_backup.onnx)")
    parser.add_argument("--candidate", type=Path, action="append", default=[], help="Candidate ONNX path(s) to compare")
    parser.add_argument("--yamaha-dir", type=Path, default=DEFAULT_YAMAHA_DIR, help="Yamaha tiles directory")
    parser.add_argument("--skip-yamaha-full", action="store_true", help="Skip full 134.6MP Yamaha extraction")
    parser.add_argument("--skip-pioneer", action="store_true", help="Skip Pioneer SX-550 12-tile + IC benchmarks")
    parser.add_argument("--errors", action="store_true", help="Print per-tile FP/FN errors on Yamaha val tiles")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report destination")
    args = parser.parse_args()

    models_to_eval: List[Tuple[str, Path]] = []
    if args.baseline is not None and args.baseline.is_file():
        models_to_eval.append((args.baseline.stem, args.baseline))
    for cand in args.candidate:
        models_to_eval.append((cand.stem, cand))

    if not models_to_eval:
        raise SystemExit("No valid ONNX model paths provided.")

    all_results: List[Dict[str, Any]] = []
    for label, path in models_to_eval:
        all_results.append(
            evaluate_model(
                label,
                path,
                args.yamaha_dir,
                skip_yamaha_full=args.skip_yamaha_full,
                skip_pioneer=args.skip_pioneer,
                collect_errors=args.errors,
            )
        )

    print_comparison_table(all_results)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
