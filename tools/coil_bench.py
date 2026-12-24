#!/usr/bin/env python3
"""Frozen real-data Coil-Winding Benchmark (`training/benchmarks/coils/`).

Evaluates a YOLOv11n-Pose ONNX model on held-out real Pioneer, Yamaha, and Toshiba
schematic tiles containing standalone 2/3/4-pin coils and 2/3/4-winding transformers
across all 4 canonical right-hand-rule orientations (`R0`, `R90`, `R180`, `R270`).

Metrics reported:
  - Winding detection F1 / precision / recall:
      * `strict_ind`: 1-to-1 matching on class `ind` (ID 3) — Wave 2 promotion metric.
      * `legacy_with_transformer`: also credits monolithic class `transformer` (ID 4)
        coverage during baseline evaluation prior to winding decomposition retraining.
  - 4-way loop-facing orientation accuracy (`R0`, `R90`, `R180`, `R270`), plus 2-way
    axis accuracy and 180°-flip rate.
  - Pin-count accuracy (2 vs. 3 vs. 4 pins) + per-pin-count breakdown + tap recall/precision.
  - Per-pin localization error (px): mean / median / p90 across `p0`, `p1`, `tap1`, `tap2`
    (directed canonical order and swap-invariant endpoint error).

Usage:
  ./.venv/bin/python tools/coil_bench.py
  ./.venv/bin/python tools/coil_bench.py --weights backend/vision_model/weights/yolov11n_pose_circuit.onnx --json
  ./.venv/bin/python tools/coil_bench.py --out training/benchmarks/coils/baseline_metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.detector import (
    DEFAULT_WEIGHTS_PATH,
    VisionDetector,
    _compute_tile_windows,
    _to_rgb,
)
from backend.vision_model.schema import (
    CLASS_PIN_COUNT,
    CLASS_TO_ID,
    NUM_KEYPOINTS,
)

DEFAULT_MANIFEST_PATH: Path = REPO_ROOT / "training" / "benchmarks" / "coils" / "manifest.json"
IND_CLASS_ID: int = CLASS_TO_ID["ind"]
TX_CLASS_ID: int = CLASS_TO_ID["transformer"]
IND_4PIN_NAMES: Tuple[str, str, str, str] = ("p0", "p1", "tap1", "tap2")
CANONICAL_ROTATIONS: Tuple[str, str, str, str] = ("R0", "R90", "R180", "R270")
ROT_TO_BULGE_SIDE: Dict[str, str] = {"R0": "R", "R90": "B", "R180": "L", "R270": "T"}
BULGE_SIDE_TO_ROT: Dict[str, str] = {v: k for k, v in ROT_TO_BULGE_SIDE.items()}


# ---------------------------------------------------------------------------
# Canonical 4-Way Coil Geometry & Pixel Bulge-Side Ink Check
# ---------------------------------------------------------------------------

def orientation_from_p0_p1(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> str:
    """Map directed end-lead vector `p0 -> p1` (screen coords: +x right, +y down)
    to canonical 4-way coil rotation matching `frontend/js/symbols.js`:
      - R0:   p0 top -> p1 bottom   (0, +1), bulge RIGHT (+1, 0)
      - R90:  p0 right -> p1 left   (-1, 0), bulge DOWN  (0, +1)
      - R180: p0 bottom -> p1 top   (0, -1), bulge LEFT  (-1, 0)
      - R270: p0 left -> p1 right   (+1, 0), bulge UP    (0, -1)
    """
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    if abs(dx) >= abs(dy):
        return "R270" if dx >= 0.0 else "R90"
    return "R0" if dy >= 0.0 else "R180"


def bulge_normal_from_p0_p1(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> Tuple[float, float]:
    """Return canonical right-hand-rule loop-bulge unit vector `b = (d_y, -d_x)` in screen coords."""
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0, 0.0)
    ux, uy = dx / norm, dy / norm
    return (uy, -ux)


def measure_pixel_bulge_margin(
    image: np.ndarray,
    bbox_xyxy: Tuple[float, float, float, float],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> Dict[str, Any]:
    """Measure foreground ink center-of-mass relative to the directed `p0 -> p1` chord.

    Positive `bulge_margin` confirms foreground coil ink bulges to the canonical
    right-hand-rule side `b = (d_y, -d_x)`; negative `bulge_margin` indicates the
    loops bulge to the opposite side (i.e. `(p0, p1)` are swapped by 180°).
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    h, w = gray.shape[:2]
    x0 = max(0, int(math.floor(bbox_xyxy[0])))
    y0 = max(0, int(math.floor(bbox_xyxy[1])))
    x1 = min(w, int(math.ceil(bbox_xyxy[2])))
    y1 = min(h, int(math.ceil(bbox_xyxy[3])))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return {"ink_pixels": 0, "bulge_margin": 0.0, "bulge_px": 0.0, "agrees": False}

    crop = gray[y0:y1, x0:x1]
    bg_med = float(np.median(crop))
    thr = min(195.0, max(90.0, bg_med - 30.0))
    ink_mask = crop < thr
    ys, xs = np.nonzero(ink_mask)
    if xs.size < 8:
        return {"ink_pixels": int(xs.size), "bulge_margin": 0.0, "bulge_px": 0.0, "agrees": False}

    gx = xs.astype(np.float64) + float(x0)
    gy = ys.astype(np.float64) + float(y0)
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    span = max(1.0, math.hypot(dx, dy))
    ux, uy = dx / span, dy / span
    bx, by = uy, -ux

    # Trim outer 8% at each axial end so straight lead stubs don't dominate lateral CoM
    rel_x = gx - float(p0[0])
    rel_y = gy - float(p0[1])
    t_axial = (rel_x * ux + rel_y * uy) / span
    keep = (t_axial >= 0.08) & (t_axial <= 0.92)
    if int(np.sum(keep)) >= 8:
        rel_x = rel_x[keep]
        rel_y = rel_y[keep]

    signed_lat = rel_x * bx + rel_y * by
    mean_lat = float(np.mean(signed_lat))
    bw = max(1.0, float(bbox_xyxy[2] - bbox_xyxy[0]))
    bh = max(1.0, float(bbox_xyxy[3] - bbox_xyxy[1]))
    thickness = bw if abs(uy) >= abs(ux) else bh
    margin = mean_lat / max(1.0, thickness)
    pos_frac = float(np.mean(signed_lat > 0.0))
    return {
        "ink_pixels": int(signed_lat.size),
        "bulge_px": round(mean_lat, 2),
        "bulge_margin": round(margin, 4),
        "pos_side_frac": round(pos_frac, 4),
        "agrees": bool(mean_lat > 0.0),
    }


# ---------------------------------------------------------------------------
# Box Geometry Helpers
# ---------------------------------------------------------------------------

def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = aa + ab - inter
    return inter / union if union > 1e-6 else 0.0


def box_containment(inner: Sequence[float], outer: Sequence[float]) -> float:
    """Fraction of `inner`'s area covered by `outer`."""
    x1 = max(float(inner[0]), float(outer[0]))
    y1 = max(float(inner[1]), float(outer[1]))
    x2 = min(float(inner[2]), float(outer[2]))
    y2 = min(float(inner[3]), float(outer[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ai = max(0.0, float(inner[2]) - float(inner[0])) * max(0.0, float(inner[3]) - float(inner[1]))
    return inter / ai if ai > 1e-6 else 0.0


# ---------------------------------------------------------------------------
# ONNX VisionDetector Inference (2-kpt legacy & 4-kpt ind compatible)
# ---------------------------------------------------------------------------

def _dedup_ind_tx_raw(
    boxes: np.ndarray,
    scores: np.ndarray,
    cids: np.ndarray,
    kpts: np.ndarray,
    *,
    conf_thr: float,
    iou_thr: float = 0.45,
) -> List[Dict[str, Any]]:
    """Class-aware NMS on raw decoded `ind` (3) and `transformer` (4) predictions preserving all 4 keypoints."""
    out: List[Dict[str, Any]] = []
    for cid, cname in ((IND_CLASS_ID, "ind"), (TX_CLASS_ID, "transformer")):
        mask = (cids == cid) & (scores >= conf_thr)
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            continue
        order = idx[np.argsort(-scores[idx])]
        kept: List[int] = []
        while order.size > 0:
            i = int(order[0])
            kept.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            b_i = boxes[i]
            b_r = boxes[rest]
            xx1 = np.maximum(b_i[0], b_r[:, 0])
            yy1 = np.maximum(b_i[1], b_r[:, 1])
            xx2 = np.minimum(b_i[2], b_r[:, 2])
            yy2 = np.minimum(b_i[3], b_r[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            ai = max(0.0, b_i[2] - b_i[0]) * max(0.0, b_i[3] - b_i[1])
            ar = np.maximum(0.0, b_r[:, 2] - b_r[:, 0]) * np.maximum(0.0, b_r[:, 3] - b_r[:, 1])
            union = ai + ar - inter
            iou = np.where(union > 1e-6, inter / union, 0.0)
            order = rest[iou <= iou_thr]

        pin_names = IND_4PIN_NAMES if cid == IND_CLASS_ID else ("pri1", "pri2", "sec1", "sec2")
        for gi in kept:
            bx0, by0, bx1, by1 = [float(v) for v in boxes[gi]]
            kp_dict: Dict[str, Dict[str, float]] = {}
            for p_idx in range(min(len(pin_names), NUM_KEYPOINTS)):
                kp_dict[pin_names[p_idx]] = {
                    "x": float(kpts[gi, p_idx, 0]),
                    "y": float(kpts[gi, p_idx, 1]),
                    "conf": float(kpts[gi, p_idx, 2]),
                }
            if cid == IND_CLASS_ID:
                p0 = kp_dict["p0"]
                p1 = kp_dict["p1"]
                if p0["conf"] >= 0.20 and p1["conf"] >= 0.20 and math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"]) >= 2.0:
                    rot = orientation_from_p0_p1((p0["x"], p0["y"]), (p1["x"], p1["y"]))
                else:
                    rot = "R90" if (bx1 - bx0) > (by1 - by0) * 1.15 else "R0"
            else:
                rot = "R90" if (by1 - by0) > (bx1 - bx0) * 1.25 else "R0"
            out.append({
                "comp_type": cname,
                "class_id": cid,
                "bbox_xyxy": [bx0, by0, bx1, by1],
                "confidence": float(scores[gi]),
                "rotation": rot,
                "keypoints": kp_dict,
            })
    return out


def predict_tile_windings(
    detector: VisionDetector,
    image: np.ndarray,
    *,
    conf_threshold: float = 0.25,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run ONNX pose inference on one tile and return `ind` + `transformer` detections
    with all 4 keypoints `(p0, p1, tap1, tap2)` preserved for `ind` regardless of whether
    `schema.py` has been migrated from 2 to 4 pins yet.
    """
    t0 = time.perf_counter()
    if CLASS_PIN_COUNT.get("ind", 2) >= 4:
        vres = detector.detect(image, conf_threshold=conf_threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if vres is None:
            return [], elapsed_ms
        preds: List[Dict[str, Any]] = []
        for d in vres.detections:
            if d.comp_type not in ("ind", "transformer"):
                continue
            x0, y0, x1, y1 = d.bbox_xyxy
            kp_dict = {
                kp.name: {"x": float(kp.x), "y": float(kp.y), "conf": float(kp.conf)}
                for kp in d.keypoints
            }
            rot = d.rotation
            if d.comp_type == "ind" and "p0" in kp_dict and "p1" in kp_dict:
                p0, p1 = kp_dict["p0"], kp_dict["p1"]
                if p0["conf"] >= 0.20 and p1["conf"] >= 0.20 and math.hypot(p1["x"] - p0["x"], p1["y"] - p0["y"]) >= 2.0:
                    rot = orientation_from_p0_p1((p0["x"], p0["y"]), (p1["x"], p1["y"]))
            preds.append({
                "comp_type": d.comp_type,
                "class_id": d.class_id,
                "bbox_xyxy": [float(x0), float(y0), float(x1), float(y1)],
                "confidence": float(d.confidence),
                "rotation": rot,
                "keypoints": kp_dict,
            })
        return preds, elapsed_ms

    # Legacy schema (CLASS_PIN_COUNT["ind"] == 2): read all 4 raw ONNX keypoints directly
    sess_bundle = detector._ensure_session()
    if sess_bundle is None:
        return [], (time.perf_counter() - t0) * 1000.0
    session, meta = sess_bundle
    rgb = _to_rgb(image)
    h, w = rgb.shape[:2]

    all_boxes: List[np.ndarray] = []
    all_scores: List[np.ndarray] = []
    all_cids: List[np.ndarray] = []
    all_kpts: List[np.ndarray] = []

    if max(h, w) <= detector.tile_trigger_px:
        windows = [(0, 0, w, h)]
    else:
        windows = _compute_tile_windows(w, h, detector.tile_size, detector.tile_overlap)

    for wx0, wy0, wx1, wy1 in windows:
        crop = rgb[wy0:wy1, wx0:wx1]
        b, s, c, k = detector._run_raw_crop(session, meta, crop, float(wx0), float(wy0), conf_threshold)
        if len(s) > 0:
            all_boxes.append(b)
            all_scores.append(s)
            all_cids.append(c)
            all_kpts.append(k)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not all_scores:
        return [], elapsed_ms

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    cids = np.concatenate(all_cids, axis=0)
    kpts = np.concatenate(all_kpts, axis=0)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h))
    kpts[:, :, 0] = np.clip(kpts[:, :, 0], 0.0, float(w))
    kpts[:, :, 1] = np.clip(kpts[:, :, 1], 0.0, float(h))
    preds = _dedup_ind_tx_raw(boxes, scores, cids, kpts, conf_thr=conf_threshold, iou_thr=detector.iou_threshold)
    return preds, elapsed_ms


# ---------------------------------------------------------------------------
# Pure Scoring Engine (Unit-Testable Without ONNX)
# ---------------------------------------------------------------------------

def _gt_pin_count(gt: Dict[str, Any]) -> int:
    if gt.get("pin_count") is not None:
        return int(gt["pin_count"])
    kpts = gt.get("keypoints") or {}
    return 2 + (1 if kpts.get("tap1") is not None else 0) + (1 if kpts.get("tap2") is not None else 0)


def _pred_pin_count(pred: Dict[str, Any], kpt_conf_thr: float) -> Tuple[int, bool, bool]:
    kpts = pred.get("keypoints") or {}
    t1 = kpts.get("tap1")
    t2 = kpts.get("tap2")
    has_t1 = bool(t1 is not None and float(t1.get("conf", 0.0)) >= kpt_conf_thr)
    has_t2 = bool(t2 is not None and float(t2.get("conf", 0.0)) >= kpt_conf_thr)
    return 2 + (1 if has_t1 else 0) + (1 if has_t2 else 0), has_t1, has_t2


def _match_score_pair(gt_box: Sequence[float], pred_box: Sequence[float]) -> Optional[float]:
    """Return match score (> 0) if `pred_box` matches `gt_box`, else None."""
    iou = box_iou(gt_box, pred_box)
    if iou >= 0.25:
        return 1.0 + iou
    # Center-distance fallback for thin coils with slightly shifted boxes
    gcx = 0.5 * (float(gt_box[0]) + float(gt_box[2]))
    gcy = 0.5 * (float(gt_box[1]) + float(gt_box[3]))
    pcx = 0.5 * (float(pred_box[0]) + float(pred_box[2]))
    pcy = 0.5 * (float(pred_box[1]) + float(pred_box[3]))
    gmax = max(12.0, float(gt_box[2]) - float(gt_box[0]), float(gt_box[3]) - float(gt_box[1]))
    dist = math.hypot(pcx - gcx, pcy - gcy)
    cont_g = box_containment(gt_box, pred_box)
    cont_p = box_containment(pred_box, gt_box)
    if (iou >= 0.12 or max(cont_g, cont_p) >= 0.50) and dist <= 0.55 * gmax:
        return iou + 0.5 * max(cont_g, cont_p)
    return None


def score_tile(
    gt_windings: Sequence[Dict[str, Any]],
    predictions: Sequence[Dict[str, Any]],
    *,
    tile_ctx: Optional[Dict[str, Any]] = None,
    kpt_conf_thr: float = 0.30,
    allow_legacy_transformer: bool = True,
) -> Dict[str, Any]:
    """Score one tile's predictions against ground-truth windings."""
    ctx = dict(tile_ctx or {})
    complete_gt = [g for g in gt_windings if not g.get("is_partial_on_border")]
    partial_gt = [g for g in gt_windings if g.get("is_partial_on_border")]

    ind_preds = [p for p in predictions if p.get("comp_type") == "ind"]
    tx_preds = [p for p in predictions if p.get("comp_type") == "transformer"]

    # 1. Greedy 1-to-1 matching of `ind` predictions to complete GT windings
    cands: List[Tuple[float, int, int]] = []
    for gi, g in enumerate(complete_gt):
        gb = g["bbox_xyxy"]
        for pi, p in enumerate(ind_preds):
            sc = _match_score_pair(gb, p["bbox_xyxy"])
            if sc is not None:
                cands.append((sc, gi, pi))
    cands.sort(key=lambda x: x[0], reverse=True)

    gt_to_ind: Dict[int, int] = {}
    used_ind: set[int] = set()
    for _, gi, pi in cands:
        if gi in gt_to_ind or pi in used_ind:
            continue
        gt_to_ind[gi] = pi
        used_ind.add(pi)

    # Ignore unmatched `ind` predictions that clearly sit on a border-clipped partial coil
    ignored_partial_ind: set[int] = set()
    for pi, p in enumerate(ind_preds):
        if pi in used_ind:
            continue
        for pg in partial_gt:
            if _match_score_pair(pg["bbox_xyxy"], p["bbox_xyxy"]) is not None:
                ignored_partial_ind.add(pi)
                break

    strict_fp_indices = [pi for pi in range(len(ind_preds)) if pi not in used_ind and pi not in ignored_partial_ind]

    # 2. Optional legacy `transformer` fallback coverage for unmatched GT windings
    gt_to_tx: Dict[int, int] = {}
    used_tx: set[int] = set()
    if allow_legacy_transformer and tx_preds:
        for gi, g in enumerate(complete_gt):
            if gi in gt_to_ind:
                continue
            gb = g["bbox_xyxy"]
            best_tx: Optional[Tuple[float, int]] = None
            for ti, tx in enumerate(tx_preds):
                cont = box_containment(gb, tx["bbox_xyxy"])
                iou = box_iou(gb, tx["bbox_xyxy"])
                if cont >= 0.45 or iou >= 0.20:
                    sc = cont + iou
                    if best_tx is None or sc > best_tx[0]:
                        best_tx = (sc, ti)
            if best_tx is not None:
                gt_to_tx[gi] = best_tx[1]
                used_tx.add(best_tx[1])

    ignored_partial_tx: set[int] = set()
    for ti, tx in enumerate(tx_preds):
        if ti in used_tx:
            continue
        for pg in partial_gt:
            if box_containment(pg["bbox_xyxy"], tx["bbox_xyxy"]) >= 0.45 or box_iou(pg["bbox_xyxy"], tx["bbox_xyxy"]) >= 0.20:
                ignored_partial_tx.add(ti)
                break
    legacy_tx_fp = [ti for ti in range(len(tx_preds)) if ti not in used_tx and ti not in ignored_partial_tx]

    rows: List[Dict[str, Any]] = []
    for gi, g in enumerate(complete_gt):
        gt_rot = str(g["rotation"])
        gt_pc = _gt_pin_count(g)
        gt_kpts = g["keypoints"]
        row: Dict[str, Any] = {
            **ctx,
            "winding_id": g.get("winding_id", f"w{gi}"),
            "refdes": g.get("refdes"),
            "group_id": g.get("group_id"),
            "topology": g.get("topology", "standalone"),
            "gt_rotation": gt_rot,
            "gt_pin_count": gt_pc,
            "gt_bbox_xyxy": [round(float(v), 1) for v in g["bbox_xyxy"]],
            "matched_ind": gi in gt_to_ind,
            "matched_legacy_tx": gi in gt_to_tx,
            "matched_any": (gi in gt_to_ind) or (gi in gt_to_tx),
        }
        if gi in gt_to_ind:
            p = ind_preds[gt_to_ind[gi]]
            pk = p.get("keypoints") or {}
            pred_rot = str(p.get("rotation") or "R0")
            pred_pc, has_t1, has_t2 = _pred_pin_count(p, kpt_conf_thr)

            # Axis & 4-way orientation check
            gt_is_v = gt_rot in ("R0", "R180")
            pred_is_v = pred_rot in ("R0", "R180")
            orient_ok_4way = pred_rot == gt_rot
            axis_ok_2way = gt_is_v == pred_is_v
            flipped_180 = axis_ok_2way and (not orient_ok_4way)

            # Per-pin localization error (px)
            pin_err: Dict[str, Optional[float]] = {}
            for pname in ("p0", "p1"):
                gp = gt_kpts.get(pname)
                pp = pk.get(pname)
                if gp is not None and pp is not None:
                    pin_err[pname] = round(math.hypot(float(pp["x"]) - float(gp["x"]), float(pp["y"]) - float(gp["y"])), 2)
                else:
                    pin_err[pname] = None

            # Swap-invariant endpoint error (min of directed vs swapped p0/p1)
            unordered_end_err: Optional[float] = None
            if all(gt_kpts.get(n) is not None and pk.get(n) is not None for n in ("p0", "p1")):
                d_dir = 0.5 * (pin_err["p0"] + pin_err["p1"])  # type: ignore[operator]
                d_swp = 0.5 * (
                    math.hypot(float(pk["p0"]["x"]) - float(gt_kpts["p1"]["x"]), float(pk["p0"]["y"]) - float(gt_kpts["p1"]["y"]))
                    + math.hypot(float(pk["p1"]["x"]) - float(gt_kpts["p0"]["x"]), float(pk["p1"]["y"]) - float(gt_kpts["p0"]["y"]))
                )
                unordered_end_err = round(min(d_dir, d_swp), 2)

            # Tap localization & tap recall/precision
            gt_taps = [n for n in ("tap1", "tap2") if gt_kpts.get(n) is not None]
            pred_taps = [n for n, vis in (("tap1", has_t1), ("tap2", has_t2)) if vis]
            tap_tp = 0
            for tname in ("tap1", "tap2"):
                gp = gt_kpts.get(tname)
                pp = pk.get(tname) if (tname == "tap1" and has_t1) or (tname == "tap2" and has_t2) else None
                if gp is not None and pp is not None:
                    pin_err[tname] = round(math.hypot(float(pp["x"]) - float(gp["x"]), float(pp["y"]) - float(gp["y"])), 2)
                    tap_tp += 1
                else:
                    pin_err[tname] = None

            row.update({
                "pred_class": "ind",
                "pred_conf": round(float(p["confidence"]), 4),
                "iou": round(box_iou(g["bbox_xyxy"], p["bbox_xyxy"]), 4),
                "pred_rotation": pred_rot,
                "orient_ok_4way": orient_ok_4way,
                "axis_ok_2way": axis_ok_2way,
                "flipped_180": flipped_180,
                "pred_pin_count": pred_pc,
                "pin_count_ok": pred_pc == gt_pc,
                "pin_err_px": pin_err,
                "unordered_end_err_px": unordered_end_err,
                "gt_tap_count": len(gt_taps),
                "pred_tap_count": len(pred_taps),
                "tap_tp": tap_tp,
            })
        elif gi in gt_to_tx:
            tx = tx_preds[gt_to_tx[gi]]
            row.update({
                "pred_class": "transformer",
                "pred_conf": round(float(tx["confidence"]), 4),
                "containment": round(box_containment(g["bbox_xyxy"], tx["bbox_xyxy"]), 4),
            })
        rows.append(row)

    return {
        "rows": rows,
        "gt_complete": len(complete_gt),
        "gt_partial": len(partial_gt),
        "strict_tp": len(gt_to_ind),
        "strict_fp": len(strict_fp_indices),
        "strict_fn": len(complete_gt) - len(gt_to_ind),
        "legacy_tp": len(gt_to_ind) + len(gt_to_tx),
        "legacy_fp": len(strict_fp_indices) + len(legacy_tx_fp),
        "legacy_fn": len(complete_gt) - len(gt_to_ind) - len(gt_to_tx),
        "legacy_tx_matched_windings": len(gt_to_tx),
        "pred_ind_count": len(ind_preds),
        "pred_tx_count": len(tx_preds),
    }


def _f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(prec, 4), round(rec, 4), round(f1, 4)


def _err_stats(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"count": 0, "mean_px": None, "median_px": None, "p90_px": None}
    s = sorted(float(v) for v in vals)
    p90_idx = min(len(s) - 1, int(math.floor(0.90 * (len(s) - 1))))
    return {
        "count": len(s),
        "mean_px": round(sum(s) / len(s), 2),
        "median_px": round(statistics.median(s), 2),
        "p90_px": round(s[p90_idx], 2),
    }


def aggregate_results(tile_results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-tile scoring dicts into overall & stratified benchmark metrics."""
    rows: List[Dict[str, Any]] = []
    strict_tp = strict_fp = strict_fn = 0
    legacy_tp = legacy_fp = legacy_fn = legacy_tx_w = 0
    pred_ind_tot = pred_tx_tot = 0
    for tr in tile_results:
        rows.extend(tr["rows"])
        strict_tp += tr["strict_tp"]
        strict_fp += tr["strict_fp"]
        strict_fn += tr["strict_fn"]
        legacy_tp += tr["legacy_tp"]
        legacy_fp += tr["legacy_fp"]
        legacy_fn += tr["legacy_fn"]
        legacy_tx_w += tr["legacy_tx_matched_windings"]
        pred_ind_tot += tr["pred_ind_count"]
        pred_tx_tot += tr["pred_tx_count"]

    sp, sr, sf1 = _f1(strict_tp, strict_fp, strict_fn)
    lp, lr, lf1 = _f1(legacy_tp, legacy_fp, legacy_fn)

    matched_ind = [r for r in rows if r["matched_ind"]]
    n_det = len(matched_ind)
    n_gt = len(rows)

    orient_4way_ok = sum(1 for r in matched_ind if r.get("orient_ok_4way"))
    axis_2way_ok = sum(1 for r in matched_ind if r.get("axis_ok_2way"))
    flipped_180 = sum(1 for r in matched_ind if r.get("flipped_180"))
    pin_count_ok = sum(1 for r in matched_ind if r.get("pin_count_ok"))

    all_pin_errs: List[float] = []
    per_pin_errs: Dict[str, List[float]] = {k: [] for k in IND_4PIN_NAMES}
    unordered_end_errs: List[float] = []
    gt_taps_det = pred_taps_det = tap_tp_det = 0
    for r in matched_ind:
        pe = r.get("pin_err_px") or {}
        for pname in IND_4PIN_NAMES:
            v = pe.get(pname)
            if v is not None:
                per_pin_errs[pname].append(float(v))
                all_pin_errs.append(float(v))
        if r.get("unordered_end_err_px") is not None:
            unordered_end_errs.append(float(r["unordered_end_err_px"]))
        gt_taps_det += int(r.get("gt_tap_count", 0))
        pred_taps_det += int(r.get("pred_tap_count", 0))
        tap_tp_det += int(r.get("tap_tp", 0))

    def _stratify(key_fn) -> Dict[str, Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            buckets[str(key_fn(r))].append(r)
        out: Dict[str, Dict[str, Any]] = {}
        for k in sorted(buckets):
            rs = buckets[k]
            det = [r for r in rs if r["matched_ind"]]
            leg = [r for r in rs if r["matched_any"]]
            nd = len(det)
            out[k] = {
                "gt": len(rs),
                "ind_matched": nd,
                "ind_recall": round(nd / len(rs), 4) if rs else 0.0,
                "legacy_recall": round(len(leg) / len(rs), 4) if rs else 0.0,
                "orient_4way_acc": round(sum(1 for r in det if r.get("orient_ok_4way")) / nd, 4) if nd else None,
                "axis_2way_acc": round(sum(1 for r in det if r.get("axis_ok_2way")) / nd, 4) if nd else None,
                "pin_count_acc": round(sum(1 for r in det if r.get("pin_count_ok")) / nd, 4) if nd else None,
            }
        return out

    return {
        "total_gt_windings": n_gt,
        "pred_ind_count": pred_ind_tot,
        "pred_transformer_count": pred_tx_tot,
        "strict_ind": {
            "tp": strict_tp,
            "fp": strict_fp,
            "fn": strict_fn,
            "precision": sp,
            "recall": sr,
            "winding_f1": sf1,
        },
        "legacy_with_transformer": {
            "tp": legacy_tp,
            "fp": legacy_fp,
            "fn": legacy_fn,
            "transformer_covered_windings": legacy_tx_w,
            "precision": lp,
            "recall": lr,
            "winding_f1": lf1,
        },
        "orientation": {
            "evaluated_ind": n_det,
            "orient_4way_ok": orient_4way_ok,
            "orient_4way_acc": round(orient_4way_ok / n_det, 4) if n_det else 0.0,
            "axis_2way_ok": axis_2way_ok,
            "axis_2way_acc": round(axis_2way_ok / n_det, 4) if n_det else 0.0,
            "flipped_180_count": flipped_180,
            "orient_4way_end_to_end_recall": round(orient_4way_ok / n_gt, 4) if n_gt else 0.0,
        },
        "pin_count": {
            "evaluated_ind": n_det,
            "exact_ok": pin_count_ok,
            "pin_count_acc": round(pin_count_ok / n_det, 4) if n_det else 0.0,
            "tap_gt_on_matched": gt_taps_det,
            "tap_pred_on_matched": pred_taps_det,
            "tap_tp": tap_tp_det,
            "tap_recall": round(tap_tp_det / gt_taps_det, 4) if gt_taps_det else None,
            "tap_precision": round(tap_tp_det / pred_taps_det, 4) if pred_taps_det else None,
        },
        "pin_localization_px": {
            "all_matched_pins": _err_stats(all_pin_errs),
            "unordered_endpoints": _err_stats(unordered_end_errs),
            "by_pin": {pname: _err_stats(per_pin_errs[pname]) for pname in IND_4PIN_NAMES},
        },
        "by_brand": _stratify(lambda r: r.get("brand", "unknown")),
        "by_rotation": _stratify(lambda r: r["gt_rotation"]),
        "by_pin_count": _stratify(lambda r: f"{r['gt_pin_count']}_pin"),
        "by_topology": _stratify(lambda r: r.get("topology", "standalone")),
    }


# ---------------------------------------------------------------------------
# Benchmark Runner & CLI
# ---------------------------------------------------------------------------

def evaluate_coil_bench(
    *,
    weights_path: Path = DEFAULT_WEIGHTS_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    conf_threshold: float = 0.25,
    kpt_conf_thr: float = 0.30,
    allow_legacy_transformer: bool = True,
    tile_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    detector = VisionDetector(weights_path=weights_path, conf_threshold=conf_threshold)
    if not detector.is_available:
        raise FileNotFoundError(f"ONNX weights unavailable or onnxruntime missing: {weights_path}")

    tiles = list(man.get("tiles") or [])
    if tile_filter:
        wanted = set(tile_filter)
        tiles = [t for t in tiles if t["tile_id"] in wanted]

    tile_results: List[Dict[str, Any]] = []
    per_tile_summary: List[Dict[str, Any]] = []
    total_ms = 0.0

    for t in tiles:
        img_path = REPO_ROOT / t["image_path"]
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Missing coil_bench image: {img_path}")
        preds, dt_ms = predict_tile_windings(detector, img, conf_threshold=conf_threshold)
        total_ms += dt_ms
        ctx = {
            "tile_id": t["tile_id"],
            "brand": t["brand"],
            "schematic_id": t["schematic_id"],
        }
        tr = score_tile(
            t["windings"],
            preds,
            tile_ctx=ctx,
            kpt_conf_thr=kpt_conf_thr,
            allow_legacy_transformer=allow_legacy_transformer,
        )
        tile_results.append(tr)
        per_tile_summary.append({
            "tile_id": t["tile_id"],
            "brand": t["brand"],
            "gt_windings": tr["gt_complete"],
            "strict_tp": tr["strict_tp"],
            "strict_fp": tr["strict_fp"],
            "legacy_tx_covered": tr["legacy_tx_matched_windings"],
            "pred_ind": tr["pred_ind_count"],
            "pred_tx": tr["pred_tx_count"],
            "inference_ms": round(dt_ms, 1),
        })

    agg = aggregate_results(tile_results)
    return {
        "benchmark": "coil_bench",
        "manifest_version": man.get("version"),
        "weights_path": str(weights_path),
        "weights_name": Path(weights_path).name,
        "conf_threshold": conf_threshold,
        "kpt_conf_thr": kpt_conf_thr,
        "num_tiles": len(tiles),
        "total_inference_ms": round(total_ms, 1),
        "mean_tile_ms": round(total_ms / max(1, len(tiles)), 1),
        "metrics": agg,
        "per_tile": per_tile_summary,
        "instances": [r for tr in tile_results for r in tr["rows"]],
    }


def _fmt_pct(val: Optional[float]) -> str:
    return f"{100.0 * val:5.1f}%" if val is not None else "    - "


def print_report(report: Dict[str, Any]) -> None:
    m = report["metrics"]
    si = m["strict_ind"]
    lg = m["legacy_with_transformer"]
    ori = m["orientation"]
    pc = m["pin_count"]
    loc = m["pin_localization_px"]

    print(f"=== Coil-Winding Benchmark ({report['num_tiles']} tiles, {m['total_gt_windings']} GT windings) ===")
    print(f"Weights: {report['weights_path']}  ({report['mean_tile_ms']:.1f} ms/tile)")
    print(
        f"  Strict `ind` F1        : {si['winding_f1']:.4f}  "
        f"(P={si['precision']:.4f} R={si['recall']:.4f} | TP={si['tp']} FP={si['fp']} FN={si['fn']})"
    )
    print(
        f"  Legacy `ind`+`tx` F1   : {lg['winding_f1']:.4f}  "
        f"(P={lg['precision']:.4f} R={lg['recall']:.4f} | TP={lg['tp']} FP={lg['fp']} FN={lg['fn']}, tx_covered={lg['transformer_covered_windings']})"
    )
    print(
        f"  4-way Orientation Acc  : {_fmt_pct(ori['orient_4way_acc'])} ({ori['orient_4way_ok']}/{ori['evaluated_ind']})  "
        f"| 2-way Axis: {_fmt_pct(ori['axis_2way_acc'])} | 180-flips: {ori['flipped_180_count']}"
    )
    print(
        f"  Pin-Count (2/3/4) Acc  : {_fmt_pct(pc['pin_count_acc'])} ({pc['exact_ok']}/{pc['evaluated_ind']})  "
        f"| Tap recall: {_fmt_pct(pc['tap_recall'])} ({pc['tap_tp']}/{pc['tap_gt_on_matched']})"
    )
    ap = loc["all_matched_pins"]
    ue = loc["unordered_endpoints"]
    print(
        f"  Per-Pin Loc Error (px) : mean={ap['mean_px']} median={ap['median_px']} p90={ap['p90_px']} (n={ap['count']})  "
        f"| unordered p0/p1 mean={ue['mean_px']}px"
    )
    for section, title in (
        ("by_brand", "Brand"),
        ("by_rotation", "Rotation"),
        ("by_pin_count", "Pin Count"),
        ("by_topology", "Topology"),
    ):
        print(f"\n  [{title}]")
        for k, s in m[section].items():
            print(
                f"    {k:18s} gt={s['gt']:2d}  ind_R={_fmt_pct(s['ind_recall'])}  "
                f"leg_R={_fmt_pct(s['legacy_recall'])}  ori4={_fmt_pct(s['orient_4way_acc'])}  "
                f"pins={_fmt_pct(s['pin_count_acc'])}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Evaluate YOLOv11n-Pose ONNX weights on frozen training/benchmarks/coils/.")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path to pose ONNX weights.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH, help="Path to coil_bench manifest.json.")
    ap.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    ap.add_argument("--kpt-conf", type=float, default=0.30, help="Keypoint visibility threshold for tap1/tap2.")
    ap.add_argument("--strict-ind", action="store_true", help="Disable legacy transformer fallback matching.")
    ap.add_argument("--tiles", nargs="*", default=None, help="Optional subset of tile_ids to evaluate.")
    ap.add_argument("--json", action="store_true", help="Print compact machine-readable JSON metrics to stdout.")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write full JSON report.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = evaluate_coil_bench(
        weights_path=args.weights,
        manifest_path=args.manifest,
        conf_threshold=args.conf,
        kpt_conf_thr=args.kpt_conf,
        allow_legacy_transformer=(not args.strict_ind),
        tile_filter=args.tiles,
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.json:
        summary_out = {k: v for k, v in report.items() if k != "instances"}
        print(json.dumps(summary_out, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
