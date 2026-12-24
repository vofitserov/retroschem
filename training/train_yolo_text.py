#!/usr/bin/env python3
"""
Train the 5-Class Native-Scale Vintage Schematic Text Detector (`YOLOv11n-Text`)
on Apple Silicon MPS (`.venv-train/bin/python`), export a compact (~5.0 MB) FP16
weight-packed ONNX model (opset 17, output0 shape `[1, 9, 8400]`), and benchmark
Detection Recall / Precision / F1 / Subscripts / Latency on the 10 frozen held-out
Gemini Val tiles (`570` GT boxes).

Key feature — Surgical Backbone + Neck Warm-Start (Zero Internet Dependency):
  Loads `training/runs/pose/yolov11n_circuit_v5_final/best.pt` (our battle-tested
  vintage schematic YOLO model) and transfers 493/499 tensors (100% of backbone,
  FPN/PAN neck, and DFL box-regression head!) into a fresh 5-class `DetectionModel`
  (`text_H`, `text_V`, `text_sub_H`, `text_sub_V`, `text_prose`).

Outputs:
  - Candidate: `training/staging/candidates/yolov11n_text_candidate.onnx` + `.json`
  - Initial weights (unless `--candidate-only`): `backend/vision_model/weights/yolov11n_text_circuit.onnx`

Usage:
    # Full train + FP16 ONNX export + Gemini Val benchmark (run inside .venv-train):
    .venv-train/bin/python training/train_yolo_text.py --epochs 45 --batch 16

    # Benchmark an existing ONNX on the 10 frozen Gemini Val tiles (works in .venv OR .venv-train):
    .venv/bin/python training/train_yolo_text.py --eval-only --onnx backend/vision_model/weights/yolov11n_text_circuit.onnx
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from backend.vector_decomp.schematic_ocr_engine import (
    DEFAULT_YOLO_TEXT_WEIGHTS_PATH,
    NUM_TEXT_CLASSES,
    SchematicOCREngine,
    TEXT_CLASS_NAMES,
    YoloTextDetector,
    clear_yolo_text_cache,
)

DEFAULT_DATA_YAML = REPO_ROOT / "training" / "scratch" / "text_boxes" / "data.yaml"
DEFAULT_PROJECT_DIR = REPO_ROOT / "training" / "runs" / "text_boxes"
DEFAULT_CANDIDATE_ONNX = (
    REPO_ROOT
    / "training"
    / "staging"
    / "candidates"
    / "yolov11n_text_candidate.onnx"
)
DEFAULT_GEMINI_DIR = REPO_ROOT / "training" / "sources" / "ocr_labels"

_DEFAULT_BASE_CANDIDATES: Tuple[Path, ...] = (
    REPO_ROOT / "training" / "runs" / "symbol_pose" / "yolov11n_circuit_v5_final" / "best.pt",
    REPO_ROOT / "training" / "runs" / "symbol_pose" / "yolov11n_circuit_v5e" / "weights" / "best.pt",
    REPO_ROOT / "training" / "yolo11n-pose.pt",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_default_base_weights() -> Path:
    for p in _DEFAULT_BASE_CANDIDATES:
        if p.is_file():
            return p
    return REPO_ROOT / "training" / "yolo11n-pose.pt"


def build_warmstart_text_detect_checkpoint(
    base_weights: Path,
    out_pt: Path,
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build a 5-class `DetectionModel` warm-started from `base_weights`
    (copies 493/499 backbone+neck+DFL tensors from `yolov11n_circuit_v5_final/best.pt`,
    or copies directly if `base_weights` is already a 5-class Detect checkpoint).
    """
    import torch
    from ultralytics.nn.tasks import DetectionModel

    if not base_weights.is_file():
        raise FileNotFoundError(f"Base weights not found: {base_weights}")

    ckpt = torch.load(str(base_weights), map_location="cpu", weights_only=False)
    src_m = ckpt.get("ema") or ckpt.get("model")
    if src_m is None:
        raise ValueError(f"Checkpoint {base_weights} has neither 'ema' nor 'model'")
    src_m = src_m.float()

    # If already a 5-class DetectionModel, copy verbatim for fine-tuning!
    if isinstance(src_m, DetectionModel) and int(getattr(src_m, "nc", 0) or 0) == NUM_TEXT_CLASSES:
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_weights, out_pt)
        return {
            "mode": "direct_5cls_detect_resume",
            "source": str(base_weights),
            "out_pt": str(out_pt),
        }

    torch.manual_seed(seed)
    cfg = copy.deepcopy(src_m.yaml)
    cfg.pop("kpt_shape", None)
    cfg["nc"] = NUM_TEXT_CLASSES
    cfg["head"][-1] = [[16, 19, 22], 1, "Detect", ["nc"]]

    dst_m = DetectionModel(cfg=cfg, ch=3, nc=NUM_TEXT_CLASSES, verbose=False)
    dst_m.names = {i: name for i, name in enumerate(TEXT_CLASS_NAMES)}
    dst_m.nc = NUM_TEXT_CLASSES

    src_sd = src_m.state_dict()
    dst_sd = dst_m.state_dict()
    matched = 0
    unmatched: List[str] = []
    for k, v in dst_sd.items():
        if k in src_sd and src_sd[k].shape == v.shape:
            dst_sd[k] = src_sd[k].clone()
            matched += 1
        else:
            unmatched.append(k)
    dst_m.load_state_dict(dst_sd)

    # Save minimal clean Ultralytics-loadable checkpoint
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    save_ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": dst_m.half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {"task": "detect", "nc": NUM_TEXT_CLASSES},
        "date": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(save_ckpt, str(out_pt))
    return {
        "mode": "surgical_backbone_neck_warmstart",
        "source": str(base_weights),
        "out_pt": str(out_pt),
        "matched_tensors": matched,
        "total_tensors": len(dst_sd),
        "unmatched_keys": unmatched,
    }


def export_text_detector_onnx(
    best_pt: Path,
    candidate_onnx: Path,
    *,
    production_onnx: Optional[Path] = None,
    imgsz: int = 640,
    precision: str = "fp16_weights",
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export trained YOLOv11n-Text PyTorch checkpoint to ~5 MB FP16-packed ONNX (opset 17)."""
    import onnxruntime as ort
    from ultralytics import YOLO
    from training.train_yolo_pose import compress_onnx_weights_fp16

    print(f"\n[Export] Loading checkpoint: {best_pt}")
    model = YOLO(str(best_pt))
    fp32_exported_str = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
        device="cpu",
    )
    fp32_exported = Path(fp32_exported_str)
    candidate_onnx.parent.mkdir(parents=True, exist_ok=True)

    if precision == "fp16_weights":
        compress_info = compress_onnx_weights_fp16(fp32_exported, candidate_onnx)
    else:
        shutil.copy2(fp32_exported, candidate_onnx)
        sz = candidate_onnx.stat().st_size / (1024 * 1024)
        compress_info = {"fp32_mb": round(sz, 3), "exported_mb": round(sz, 3)}

    # Verify FP32 vs exported ONNX parity & measure CPU latency
    def _make_sess(p: Path) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.log_severity_level = 4
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        return ort.InferenceSession(str(p), sess_options=so, providers=["CPUExecutionProvider"])

    if sample_image is not None and sample_image.is_file():
        bgr = cv2.imread(str(sample_image))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
        x = (rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)) / 255.0
    else:
        x = np.random.default_rng(42).random((1, 3, imgsz, imgsz), dtype=np.float32)

    s_fp32 = _make_sess(fp32_exported)
    y_fp32 = s_fp32.run([s_fp32.get_outputs()[0].name], {s_fp32.get_inputs()[0].name: x})[0].astype(np.float32)

    s_exp = _make_sess(candidate_onnx)
    inp = s_exp.get_inputs()[0]
    out_name = s_exp.get_outputs()[0].name
    x_in = x.astype(np.float16) if "float16" in (inp.type or "") else x

    # Warmup + 10-run latency timing
    y_exp = s_exp.run([out_name], {inp.name: x_in})[0].astype(np.float32)
    times_ms: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        y_exp = s_exp.run([out_name], {inp.name: x_in})[0].astype(np.float32)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    expected_ch = 4 + NUM_TEXT_CLASSES
    diff = np.abs(y_fp32[0] - y_exp[0])
    if diff.shape[0] != expected_ch and diff.shape[1] == expected_ch:
        diff = diff.T
    box_max_diff = float(np.max(diff[:4]))
    cls_max_diff = float(np.max(diff[4 : 4 + NUM_TEXT_CLASSES]))

    if production_onnx is not None:
        production_onnx.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate_onnx, production_onnx)

    clear_yolo_text_cache()
    sha = _sha256_file(candidate_onnx)
    size_bytes = candidate_onnx.stat().st_size
    report = {
        "best_pt": str(best_pt),
        "candidate_onnx": str(candidate_onnx),
        "production_onnx": str(production_onnx) if production_onnx is not None else None,
        "sha256": sha,
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "class_names": list(TEXT_CLASS_NAMES),
        "output_shape": list(y_exp.shape),
        "expected_channels": expected_ch,
        "median_single_tile_ms": round(float(np.median(times_ms)), 2),
        "p90_single_tile_ms": round(float(np.percentile(times_ms, 90)), 2),
        "box_max_abs_diff_px": round(box_max_diff, 5),
        "cls_max_abs_diff": round(cls_max_diff, 6),
        "compression": compress_info,
    }
    print("[Export] Summary:")
    print(json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# Held-Out Gemini Val Benchmark (10 Frozen Tiles, 570 GT Boxes — Zero RapidOCR!)
# ---------------------------------------------------------------------------

def _canon_text(s: str) -> str:
    t = (s or "").strip().upper()
    t = t.replace("μ", "U").replace("µ", "U").replace("Ω", "Ω")
    t = t.replace("（", "(").replace("）", ")").replace("，", ",")
    t = re.sub(r"\s+", "", t)
    t = re.sub(r"^[,:;'\"]+|[,:;'\"]+$", "", t)
    return t


def _spatial_match(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> Tuple[bool, float]:
    """Exact apples-to-apples spatial match rule from `training/tune_ocr_recall.py`."""
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    iw = max(0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0, min(ay1, by1) - max(ay0, by0))
    inter = float(iw * ih)
    if inter <= 0.0:
        return False, 0.0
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
    ok = iou >= 0.25 or contain_min >= 0.50 or center_in
    return ok, max(iou, 0.5 * contain_min)


def _gt_categories(box: Dict[str, Any]) -> List[str]:
    cats = ["overall"]
    orient = str(box.get("orientation") or "H").upper()
    cats.append("vertical" if orient in ("V", "V_DOWN") else "horizontal")
    if bool(box.get("has_subscript", False)):
        cats.append("subscript")
    cat = str(box.get("category") or "other").lower()
    if cat in ("refdes", "value", "part_number", "pin_number", "voltage", "net_label", "number"):
        cats.append(cat)
    c = _canon_text(str(box.get("text") or ""))
    if cat in ("pin_number", "number", "voltage") or re.fullmatch(r"[+-]?\d+(?:\.\d+)?V?", c):
        cats.append("numbers")
    alnum = re.sub(r"[^A-Za-z0-9]", "", str(box.get("text") or ""))
    if 1 <= len(alnum) <= 2:
        cats.append("short_1_2")
    return cats


def evaluate_on_gemini_split(
    onnx_path: Path,
    *,
    gemini_dir: Path = DEFAULT_GEMINI_DIR,
    split: str = "val",
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.45,
    overlap: int = 192,
    snap_boxes: bool = True,
    enable_coarse: bool = True,
    run_e2e_rec: bool = True,
) -> Dict[str, Any]:
    """
    Benchmark `YOLOv11n-Text` (+ optional `electronics_ocr` E2E recognition) on the
    frozen held-out Gemini Val tiles (`10` tiles, `570` boxes). Zero RapidOCR imports!
    """
    manifest = json.loads((gemini_dir / "manifest.json").read_text(encoding="utf-8"))
    tiles = [t for t in manifest.get("tiles", []) if str(t.get("split", "")).lower() == split.lower()]

    engine = SchematicOCREngine(
        yolo_weights_path=onnx_path,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        overlap=overlap,
        enable_coarse_large_text_pass=enable_coarse,
    )

    # Warmup ONNX session once
    if tiles:
        wp = REPO_ROOT / str(tiles[0]["image_path"])
        if wp.is_file():
            wim = cv2.imread(str(wp))
            if wim is not None:
                engine.detect_boxes(wim[:640, :640], snap_boxes=snap_boxes)

    cat_gt: Dict[str, int] = defaultdict(int)
    cat_det_hit: Dict[str, int] = defaultdict(int)
    cat_exact_hit: Dict[str, int] = defaultdict(int)
    brand_gt: Dict[str, int] = defaultdict(int)
    brand_det_hit: Dict[str, int] = defaultdict(int)
    brand_exact_hit: Dict[str, int] = defaultdict(int)

    total_preds = 0
    matched_preds = 0
    det_times_ms: List[float] = []
    tot_times_ms: List[float] = []
    missed_examples: List[Dict[str, Any]] = []

    for entry in tiles:
        ann_p = REPO_ROOT / str(entry["annotation_path"])
        raw = json.loads(ann_p.read_text(encoding="utf-8"))
        img_p = REPO_ROOT / str(raw.get("image_path") or entry["image_path"])
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        brand = str(raw.get("brand") or entry.get("brand") or "unknown")
        gt_boxes = raw.get("boxes", [])

        t0 = time.perf_counter()
        dets = engine.detect_boxes(bgr, conf_thresh=conf_thresh, iou_thresh=iou_thresh, include_prose=True, snap_boxes=snap_boxes)
        t1 = time.perf_counter()
        if run_e2e_rec:
            rec_items = engine.recognize_boxes(bgr, dets, strip_borders=True)
        else:
            rec_items = [(d, "", d.confidence, d.orientation) for d in dets]
        t2 = time.perf_counter()

        det_times_ms.append((t1 - t0) * 1000.0)
        tot_times_ms.append((t2 - t0) * 1000.0)

        # Evaluate precision against non-prose detections (or all detections matching any GT)
        eval_preds = [item for item in rec_items if not item[0].is_prose]
        total_preds += len(eval_preds)
        pred_matched_flags = [False] * len(eval_preds)

        for g in gt_boxes:
            g_bb = tuple(int(round(float(v))) for v in g["bbox"])
            g_cats = _gt_categories(g)
            g_canon = _canon_text(str(g.get("text") or ""))
            for ck in g_cats:
                cat_gt[ck] += 1
            brand_gt[brand] += 1

            # Check spatial match against ALL dets (incl. prose in case GT 'other' was tagged prose)
            det_hit = False
            exact_hit = False
            for pi, (d, txt, _sc, _dir) in enumerate(rec_items):
                ok, _ov = _spatial_match(g_bb, d.bbox)
                if ok:
                    det_hit = True
                    if run_e2e_rec and g_canon:
                        p_canon = _canon_text(txt)
                        if p_canon == g_canon or (
                            p_canon.rstrip("Ω").replace("PF", "P").replace("UF", "U").replace("MEG", "M")
                            == g_canon.rstrip("Ω").replace("PF", "P").replace("UF", "U").replace("MEG", "M")
                        ):
                            exact_hit = True

            # Mark precision flags on non-prose preds
            for pi, (d, _txt, _sc, _dir) in enumerate(eval_preds):
                ok, _ = _spatial_match(g_bb, d.bbox)
                if ok:
                    pred_matched_flags[pi] = True

            if det_hit:
                for ck in g_cats:
                    cat_det_hit[ck] += 1
                brand_det_hit[brand] += 1
            else:
                if len(missed_examples) < 40:
                    missed_examples.append({
                        "tile_id": raw.get("tile_id"),
                        "brand": brand,
                        "text": g.get("text"),
                        "category": g.get("category"),
                        "orientation": g.get("orientation"),
                        "has_subscript": bool(g.get("has_subscript", False)),
                        "bbox": list(g_bb),
                    })
            if exact_hit:
                for ck in g_cats:
                    cat_exact_hit[ck] += 1
                brand_exact_hit[brand] += 1

        matched_preds += sum(1 for f in pred_matched_flags if f)

    n_gt = max(1, cat_gt["overall"])
    det_rec = cat_det_hit["overall"] / float(n_gt)
    det_prec = matched_preds / float(max(1, total_preds))
    det_f1 = (2.0 * det_rec * det_prec / (det_rec + det_prec)) if (det_rec + det_prec) > 0 else 0.0

    by_cat: Dict[str, Dict[str, Any]] = {}
    for ck in ("overall", "horizontal", "vertical", "subscript", "refdes", "value", "numbers", "pin_number", "voltage", "part_number", "short_1_2"):
        n_c = cat_gt.get(ck, 0)
        if n_c == 0:
            continue
        by_cat[ck] = {
            "n_gt": n_c,
            "det_hits": cat_det_hit.get(ck, 0),
            "det_recall": round(cat_det_hit.get(ck, 0) / float(n_c), 4),
            "e2e_exact_hits": cat_exact_hit.get(ck, 0),
            "e2e_exact_recall": round(cat_exact_hit.get(ck, 0) / float(n_c), 4),
        }

    by_brand: Dict[str, Dict[str, Any]] = {}
    for br in sorted(brand_gt.keys()):
        n_b = max(1, brand_gt[br])
        by_brand[br] = {
            "n_gt": brand_gt[br],
            "det_recall": round(brand_det_hit[br] / float(n_b), 4),
            "e2e_exact_recall": round(brand_exact_hit[br] / float(n_b), 4),
        }

    return {
        "split": split,
        "num_tiles": len(tiles),
        "num_gt_boxes": cat_gt["overall"],
        "num_pred_non_prose": total_preds,
        "conf_thresh": conf_thresh,
        "iou_thresh": iou_thresh,
        "overlap": overlap,
        "snap_boxes": snap_boxes,
        "enable_coarse": enable_coarse,
        "det_recall": round(det_rec, 4),
        "det_precision": round(det_prec, 4),
        "det_f1": round(det_f1, 4),
        "e2e_exact_recall": round(cat_exact_hit["overall"] / float(n_gt), 4),
        "mean_det_ms_per_tile": round(float(np.mean(det_times_ms)) if det_times_ms else 0.0, 1),
        "mean_total_ms_per_tile": round(float(np.mean(tot_times_ms)) if tot_times_ms else 0.0, 1),
        "by_category": by_cat,
        "by_brand": by_brand,
        "missed_examples": missed_examples[:25],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export 5-class YOLOv11n-Text ONNX detector")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    ap.add_argument("--base-weights", type=Path, default=None)
    ap.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR)
    ap.add_argument("--name", type=str, default="yolov11n_text_v1")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--close-mosaic", type=int, default=0, help="Epochs at end without mosaic (0=auto)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--candidate-onnx", type=Path, default=DEFAULT_CANDIDATE_ONNX)
    ap.add_argument("--production-onnx", type=Path, default=DEFAULT_YOLO_TEXT_WEIGHTS_PATH)
    ap.add_argument("--candidate-only", action="store_true", help="Do not overwrite production weights")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--onnx", type=Path, default=None, help="ONNX path for --eval-only")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--overlap", type=int, default=192)
    ap.add_argument("--no-snap", action="store_true")
    ap.add_argument("--no-coarse", action="store_true")
    ap.add_argument("--sweep-conf", action="store_true", help="Sweep conf thresholds during --eval-only")
    args = ap.parse_args()

    if args.eval_only:
        onnx_p = args.onnx or (args.production_onnx if args.production_onnx.is_file() else args.candidate_onnx)
        if not onnx_p.is_file():
            raise FileNotFoundError(f"ONNX model not found: {onnx_p}")
        if args.sweep_conf:
            for c in (0.15, 0.20, 0.25, 0.30, 0.35):
                res = evaluate_on_gemini_split(
                    onnx_p, split="val", conf_thresh=c, iou_thresh=args.iou,
                    overlap=args.overlap, snap_boxes=not args.no_snap, enable_coarse=not args.no_coarse,
                )
                bc = res["by_category"]
                print(
                    f"conf={c:.2f} | DetRec={res['det_recall']*100:.2f}% DetPrec={res['det_precision']*100:.2f}% "
                    f"DetF1={res['det_f1']*100:.2f}% | Sub={bc.get('subscript',{}).get('det_recall',0)*100:.1f}% "
                    f"RefDes={bc.get('refdes',{}).get('det_recall',0)*100:.1f}% Val={bc.get('value',{}).get('det_recall',0)*100:.1f}% "
                    f"Num={bc.get('numbers',{}).get('det_recall',0)*100:.1f}% | E2E={res['e2e_exact_recall']*100:.2f}% | "
                    f"det={res['mean_det_ms_per_tile']:.1f}ms tot={res['mean_total_ms_per_tile']:.1f}ms"
                )
            return
        res = evaluate_on_gemini_split(
            onnx_p, split="val", conf_thresh=args.conf, iou_thresh=args.iou,
            overlap=args.overlap, snap_boxes=not args.no_snap, enable_coarse=not args.no_coarse,
        )
        print(json.dumps(res, indent=2))
        return

    # Full training mode (requires .venv-train with torch + ultralytics)
    import torch
    from ultralytics import YOLO
    from training.train_yolo_pose import select_device

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}. Run `python training/cli.py build-dataset --model text` first!")

    base_w = args.base_weights or resolve_default_base_weights()
    warm_pt = args.project / args.name / "warmstart_init.pt"
    warm_info = build_warmstart_text_detect_checkpoint(base_w, warm_pt, seed=args.seed)
    print("[TrainYoloText] Warm-start info:")
    print(json.dumps(warm_info, indent=2))

    device = select_device(args.device)
    print(f"[TrainYoloText] Starting YOLOv11n-Text training on device={device} (epochs={args.epochs}, batch={args.batch}, imgsz={args.imgsz})")

    close_mos = int(args.close_mosaic) if int(args.close_mosaic) > 0 else (5 if int(args.epochs) <= 20 else 10)
    model = YOLO(str(warm_pt))
    train_t0 = time.perf_counter()
    model.train(
        data=str(args.data),
        epochs=int(args.epochs),
        imgsz=int(args.imgsz),
        batch=int(args.batch),
        device=device,
        workers=int(args.workers),
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=float(args.lr0),
        lrf=0.02,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=1.5 if warm_info.get("mode") == "direct_5cls_detect_resume" else 3.0,
        patience=15,
        seed=int(args.seed),
        # Typography-safe augmentations (preserve upright chars & right-side lowered subscripts!)
        fliplr=0.0,
        flipud=0.0,
        degrees=2.0,
        translate=0.08,
        scale=0.35,
        shear=0.0,
        perspective=0.0,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.30,
        mosaic=0.65,
        close_mosaic=close_mos,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        max_det=300,
        amp=False if device == "mps" else True,
        plots=True,
        verbose=True,
    )
    train_elapsed_s = time.perf_counter() - train_t0

    best_pt = args.project / args.name / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = args.project / args.name / "weights" / "last.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found under {args.project / args.name / 'weights'}")

    val_imgs = sorted((args.data.parent / "images" / "val").glob("*.jpg"))
    sample_img = val_imgs[0] if val_imgs else None

    export_report = export_text_detector_onnx(
        best_pt,
        args.candidate_onnx,
        production_onnx=(None if args.candidate_only else args.production_onnx),
        imgsz=int(args.imgsz),
        precision="fp16_weights",
        sample_image=sample_img,
    )

    # Benchmark immediately on the 10 frozen held-out Gemini Val tiles
    val_bench = evaluate_on_gemini_split(
        args.candidate_onnx,
        split="val",
        conf_thresh=args.conf,
        iou_thresh=args.iou,
        overlap=args.overlap,
        snap_boxes=not args.no_snap,
        enable_coarse=not args.no_coarse,
        run_e2e_rec=True,
    )
    print("\n[TrainYoloText] Held-Out Gemini Val Benchmark (10 frozen tiles, 570 GT boxes):")
    print(json.dumps({
        "det_recall": val_bench["det_recall"],
        "det_precision": val_bench["det_precision"],
        "det_f1": val_bench["det_f1"],
        "e2e_exact_recall": val_bench["e2e_exact_recall"],
        "mean_det_ms_per_tile": val_bench["mean_det_ms_per_tile"],
        "mean_total_ms_per_tile": val_bench["mean_total_ms_per_tile"],
        "by_category": val_bench["by_category"],
        "by_brand": val_bench["by_brand"],
    }, indent=2))

    # Write candidate JSON sidecar metadata
    meta_out = {
        "model_family": "yolo_text",
        "architecture": "yolov11n_detect_5cls",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "train_elapsed_s": round(train_elapsed_s, 1),
        "epochs": int(args.epochs),
        "imgsz": int(args.imgsz),
        "class_names": list(TEXT_CLASS_NAMES),
        "warmstart": warm_info,
        "export": export_report,
        "gemini_val_benchmark": val_bench,
    }
    meta_path = args.candidate_onnx.with_suffix(".json")
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[TrainYoloText] Saved candidate metadata -> {meta_path}")


if __name__ == "__main__":
    main()
