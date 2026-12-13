#!/usr/bin/env python3
"""
Distill verified 2-pass Gemini annotations across ALL THREE vintage brands
(Toshiba SA-725, Pioneer SX-550, Yamaha CR-620) in `training/multi_brand_tiles/`
into complete 20-class 17-column YOLOv11n-pose `.txt` labels.

Brand-aware refinements:
  - Hard-negative tiles (3D transistor/IC package diagrams, switch/resistor/cap
    tables, title banners, terminal blocks) -> 100% EMPTY 0-byte `.txt` files.
  - Toshiba pink-shaded DIP ICs (`HA11211`, `uPC1161`) & triangular hybrid ICs
    (`RC4558P-L`, `STK-463`): preserve Gemini's full shaded-body + circled-pin-badge
    bounds directly (with 4 corner / 3 vertex keypoints).
  - Pioneer & Yamaha rectangular DIP/SIP ICs (`HA1137`, `HA1138`, `HA1156W-P`,
    `uPC577H`, `IG02920`, `LA1240`): snap cleanly to rectangular black-ink frames
    with safety guards via `distill_yamaha_labels._refine_and_keypoint_object`.
  - Solid-dot `junction` (18) and dotless 4-way `crossing` (19) labels on circuit
    tiles distilled from the v4 ONNX teacher + deterministic VectorGraph solid dots,
    strictly filtered by black-ink cardinal wire arms (>=3 for junction, >=4 for crossing)
    so red voltage boxes, pink shading, and Yamaha bullseye icons are never mislabeled.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import (
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
)
from training.distill_yamaha_labels import (
    Box,
    Kpt,
    _count_cardinal_wire_arms,
    _extract_black_ink_mask,
    _fmt_yolo,
    _inside_frac,
    _iou,
    _refine_and_keypoint_object,
    _render_distilled_preview,
    _save_mosaic,
)
from training.generate_yamaha_tiles import YamahaObject, YamahaPass2Annotation

DEFAULT_BASE_DIR = REPO_ROOT / "training" / "multi_brand_tiles"


def _toshiba_shaded_ic_or_opamp_entry(
    obj: YamahaObject,
    w: int,
    h: int,
) -> Optional[Tuple[int, str, Box, List[Kpt], str]]:
    """
    Preserve Gemini's tight bounding box for Toshiba pink-halftone shaded ICs
    and triangular hybrid op-amps (whose perimeter carries circled pin badges).
    """
    x0 = max(0.0, min(float(w - 1), obj.xmin * w / 1000.0))
    y0 = max(0.0, min(float(h - 1), obj.ymin * h / 1000.0))
    x1 = max(x0 + 4.0, min(float(w), obj.xmax * w / 1000.0))
    y1 = max(y0 + 4.0, min(float(h), obj.ymax * h / 1000.0))
    bw, bh = x1 - x0, y1 - y0
    if bw < 20.0 or bh < 20.0:
        return None
    box: Box = (x0, y0, x1, y1)
    cid = CLASS_TO_ID[obj.cls]
    if obj.cls == "ic":
        kpts: List[Kpt] = [
            (x0 + 0.12 * bw, y0, 2),
            (x1 - 0.12 * bw, y0, 2),
            (x1 - 0.12 * bw, y1, 2),
            (x0 + 0.12 * bw, y1, 2),
        ]
        return cid, "ic", box, kpts, "toshiba_ic_box"
    # Triangular op-amp / STK-463 hybrid: 3 keypoints on left-top, left-bot, right-apex (or mirrored)
    kpts = [
        (x0, y0 + 0.25 * bh, 2),
        (x0, y0 + 0.75 * bh, 2),
        (x1, y0 + 0.50 * bh, 2),
    ]
    return cid, "opamp", box, kpts, "toshiba_opamp_box"


def distill_multi_brand(base_dir: Path = DEFAULT_BASE_DIR, teacher_path: Optional[Path] = None) -> dict:
    manifest_path = base_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    out_lbl_dir = base_dir / "labels_distilled"
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Prefer v4 ONNX backup or current production weights as teacher for pose keypoints/junctions/crossings
    if teacher_path is None:
        v4_cand = REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v4_final" / "yolov11n_pose_circuit_v4.onnx"
        teacher_path = v4_cand if v4_cand.is_file() else None
    det = VisionDetector(weights_path=teacher_path) if teacher_path is not None else get_detector()
    print(f"Distilling {len(manifest['tiles'])} multi-brand tiles using teacher={det.weights_path.name}...")

    train_cls_counts: Counter = Counter()
    val_cls_counts: Counter = Counter()
    brand_cls_counts: Dict[str, Counter] = {"toshiba": Counter(), "pioneer": Counter(), "yamaha": Counter()}
    kp_source_counts: Counter = Counter()
    per_tile_stats: List[dict] = []

    val_cells_by_brand: Dict[str, List[Tuple[str, np.ndarray]]] = {"toshiba": [], "pioneer": [], "yamaha": []}
    train_sample_cells: List[Tuple[str, np.ndarray]] = []
    train_sample_per_brand: Counter = Counter()

    for idx, entry in enumerate(manifest["tiles"], 1):
        tid = entry["tile_id"]
        brand = entry["brand"]
        split = entry["split"]
        is_hn = bool(entry["hard_negative"])
        img_path = base_dir / entry["image_path"]
        lbl_path = out_lbl_dir / f"{tid}.txt"

        bgr = cv2.imread(str(img_path))
        if bgr is None:
            raise FileNotFoundError(f"Missing tile image: {img_path}")
        h, w = bgr.shape[:2]

        if is_hn:
            lbl_path.write_text("", encoding="utf-8")
            per_tile_stats.append({
                "tile_id": tid,
                "brand": brand,
                "split": split,
                "hard_negative": True,
                "components": 0,
                "junctions": 0,
                "crossings": 0,
                "total": 0,
            })
            vis = bgr.copy()
            cv2.putText(vis, f"{brand.upper()} HARD NEG (0 LABELS)", (24, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 3, cv2.LINE_AA)
            if split == "val":
                val_cells_by_brand[brand].append((f"{tid} [VAL HN: 0]", vis))
            continue

        anno_path = base_dir / "annotations" / f"{tid}.json"
        if not anno_path.is_file():
            raise FileNotFoundError(f"Missing Pass-2 Gemini annotation: {anno_path}")
        anno = YamahaPass2Annotation.model_validate_json(anno_path.read_text(encoding="utf-8"))

        gray, black_ink = _extract_black_ink_mask(bgr)
        vres = det.detect(bgr, conf_threshold=0.28, junction_conf_threshold=0.22, crossing_conf_threshold=0.24)
        teacher_dets = vres.detections if vres is not None else []
        vg, _ = vectorize_schematic(gray, black_ink, min_wire_length=20, gap_bridge=2)

        kept: List[Tuple[int, str, Box, List[Kpt]]] = []
        comp_boxes: List[Tuple[str, Box]] = []
        priority = {"ic": 0, "opamp": 1, "transformer": 2}
        objs_sorted = sorted(anno.objects, key=lambda o: priority.get(o.cls, 10))

        for obj in objs_sorted:
            if brand == "toshiba" and obj.cls in ("ic", "opamp"):
                refined = _toshiba_shaded_ic_or_opamp_entry(obj, w, h)
            else:
                refined = _refine_and_keypoint_object(obj, w, h, black_ink, teacher_dets)
            if refined is None:
                continue
            cid, cname, box, kpts, ksrc = refined
            dup = False
            for ec, eb in comp_boxes:
                ov = _iou(box, eb)
                if (ec == cname and ov >= 0.60) or (ec != cname and ov >= 0.78):
                    dup = True
                    break
                if ec == "ic" and cname not in ("ic", "opamp") and _inside_frac(box, eb) > 0.55:
                    dup = True
                    break
            if dup:
                continue
            kept.append((cid, cname, box, kpts))
            comp_boxes.append((cname, box))
            kp_source_counts[ksrc] += 1

        n_comp = len(kept)

        # Wire-verified solid-dot junctions and 4-way crossings
        kept_junc_pts: List[Tuple[float, float]] = []
        n_junc = 0
        n_cross = 0
        # Scale junction/crossing box half-size to match Toshiba's larger 1360px scale cleanly
        j_half = 16.0 if brand == "toshiba" else 12.0
        c_half = 18.0 if brand == "toshiba" else 14.0
        min_j_sep = 16.0 if brand == "toshiba" else 13.0

        def _blocked_by_component(px: float, py: float) -> bool:
            for cname, cb in comp_boxes:
                if cname == "opamp":
                    x0_t, y0_t, x1_t, y1_t = cb
                    if (x0_t + 8.0) <= px <= (x1_t - 8.0) and (y0_t + 8.0) <= py <= (y1_t - 8.0):
                        u = (px - x0_t) / max(1.0, x1_t - x0_t)
                        cy_t = 0.5 * (y0_t + y1_t)
                        half_h = 0.5 * (y1_t - y0_t) * (1.0 - u)
                        if abs(py - cy_t) < max(0.0, half_h - 6.0):
                            return True
                    continue
                inset = 6.0 if cname in ("ic", "transformer") else 3.0
                if (cb[0] + inset) <= px <= (cb[2] - inset) and (cb[1] + inset) <= py <= (cb[3] - inset):
                    return True
            return False

        if vres is not None:
            for j in vres.junctions:
                jx, jy = float(j.x), float(j.y)
                if _blocked_by_component(jx, jy):
                    continue
                if _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
                    continue
                if any((jx - ax) ** 2 + (jy - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
                    continue
                jb: Box = (max(0.0, jx - j_half), max(0.0, jy - j_half), min(float(w), jx + j_half), min(float(h), jy + j_half))
                kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
                kept_junc_pts.append((jx, jy))
                n_junc += 1

        for gj in vg.junctions:
            if not gj.has_dot:
                continue
            jx, jy = float(gj.x), float(gj.y)
            if _blocked_by_component(jx, jy):
                continue
            if _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
                continue
            if any((jx - ax) ** 2 + (jy - ay) ** 2 <= (min_j_sep + 1.0) ** 2 for ax, ay in kept_junc_pts):
                continue
            jb = (max(0.0, jx - j_half), max(0.0, jy - j_half), min(float(w), jx + j_half), min(float(h), jy + j_half))
            kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
            kept_junc_pts.append((jx, jy))
            n_junc += 1

        kept_cross_pts: List[Tuple[float, float]] = []
        if vres is not None:
            for cr in vres.crossings:
                cx_p, cy_p = float(cr.x), float(cr.y)
                if _blocked_by_component(cx_p, cy_p):
                    continue
                if _count_cardinal_wire_arms(black_ink, cx_p, cy_p) < 4:
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_cross_pts):
                    continue
                cb_box: Box = (
                    max(0.0, cx_p - c_half),
                    max(0.0, cy_p - c_half),
                    min(float(w), cx_p + c_half),
                    min(float(h), cy_p + c_half),
                )
                kept.append((CROSSING_CLASS_ID, "crossing", cb_box, [(cx_p, cy_p, 2)]))
                kept_cross_pts.append((cx_p, cy_p))
                n_cross += 1

        lines = [_fmt_yolo(cid, box, kpts, w, h) for cid, _, box, kpts in kept]
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        tile_cls = Counter(cname for _, cname, _, _ in kept)
        brand_cls_counts[brand].update(tile_cls)
        if split == "val":
            val_cls_counts.update(tile_cls)
        else:
            train_cls_counts.update(tile_cls)

        per_tile_stats.append({
            "tile_id": tid,
            "brand": brand,
            "split": split,
            "hard_negative": False,
            "components": n_comp,
            "junctions": n_junc,
            "crossings": n_cross,
            "total": len(kept),
            "classes": dict(tile_cls),
        })
        if idx % 20 == 0 or split == "val":
            print(f"  [{idx:3d}/{len(manifest['tiles'])}] {tid:34s} [{split:5s}] comp={n_comp:2d} junc={n_junc:2d} cross={n_cross:2d}", flush=True)

        if split == "val":
            vis = _render_distilled_preview(bgr, kept)
            val_cells_by_brand[brand].append((f"{tid} [{n_comp}c {n_junc}j {n_cross}x]", vis))
        elif train_sample_per_brand[brand] < 4 and ("_h0" in tid or "_h1" in tid or "_tr_0" in tid):
            vis = _render_distilled_preview(bgr, kept)
            train_sample_cells.append((f"{tid} [{n_comp}c {n_junc}j]", vis))
            train_sample_per_brand[brand] += 1

    # Save per-brand VAL QC mosaics + 12-cell multi-brand train hero sample mosaic
    for brand in ("toshiba", "pioneer", "yamaha"):
        _save_mosaic(val_cells_by_brand[brand], base_dir / f"mosaic_{brand}_val.png", cols=4, cw=560, ch=500)
    _save_mosaic(train_sample_cells, base_dir / "mosaic_train_heroes.png", cols=4, cw=560, ch=500)

    total_cls = train_cls_counts + val_cls_counts
    stats = {
        "total_tiles": len(per_tile_stats),
        "train_tiles": sum(1 for t in per_tile_stats if t["split"] == "train"),
        "val_tiles": sum(1 for t in per_tile_stats if t["split"] == "val"),
        "total_labels": sum(total_cls.values()),
        "train_total_labels": sum(train_cls_counts.values()),
        "val_total_labels": sum(val_cls_counts.values()),
        "total_class_counts": dict(total_cls.most_common()),
        "train_class_counts": dict(train_cls_counts.most_common()),
        "val_class_counts": dict(val_cls_counts.most_common()),
        "by_brand_class_counts": {b: dict(c.most_common()) for b, c in brand_cls_counts.items()},
        "keypoint_sources": dict(kp_source_counts.most_common()),
        "per_tile": per_tile_stats,
    }
    (base_dir / "distill_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nMulti-brand distillation complete! Total labels={stats['total_labels']} (train={stats['train_total_labels']}, val={stats['val_total_labels']})")
    for b in ("toshiba", "pioneer", "yamaha"):
        print(f"  {b:8s} classes:", stats["by_brand_class_counts"][b])
    return stats


if __name__ == "__main__":
    distill_multi_brand(DEFAULT_BASE_DIR)
