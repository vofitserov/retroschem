#!/usr/bin/env python3
"""
Distill complete 20-class YOLOv11n-pose labels for the 12 Gemini-generated IC training
tiles (`training/gemini_ic_tiles/`) by combining:
  1. Gemini 4 Neon's exact full-width `ic` bounding boxes (snapped to the drawn ink
     rectangle frame via `snap_ic_bbox_to_frame`), plus `opamp` boxes;
  2. Existing YOLOv11n-pose v2 teacher detections for all surrounding discrete components,
     junctions, and crossings (suppressing v2's split `ic` boxes over Gemini's exact IC);
  3. Clean visual QC mosaic (`mosaic_distilled.png`) so every box can be inspected.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.ic_pin_extractor import snap_ic_bbox_to_frame
from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import CLASS_TO_ID, NUM_KEYPOINTS
from training.generate_gemini_ic_tiles import GeminiTileAnnotation


def _iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _inside_frac(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix1, iy1 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def _fmt_yolo(
    cls_id: int,
    box_px: Tuple[float, float, float, float],
    kpts_px: List[Tuple[float, float, int]],
    w: int,
    h: int,
) -> str:
    x0, y0, x1, y1 = box_px
    cx = max(0.0, min(1.0, 0.5 * (x0 + x1) / w))
    cy = max(0.0, min(1.0, 0.5 * (y0 + y1) / h))
    bw = max(0.002, min(1.0, (x1 - x0) / w))
    bh = max(0.002, min(1.0, (y1 - y0) / h))
    ks = list(kpts_px[:NUM_KEYPOINTS])
    while len(ks) < NUM_KEYPOINTS:
        ks.append((0.0, 0.0, 0))
    kp_str = " ".join(
        f"{max(0.0, min(1.0, kx / w)):.6f} {max(0.0, min(1.0, ky / h)):.6f} {vis}"
        if vis > 0
        else "0.000000 0.000000 0"
        for kx, ky, vis in ks
    )
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kp_str}"


def distill_all(base_dir: Path) -> None:
    img_dir = base_dir / "images"
    anno_dir = base_dir / "annotations"
    out_lbl_dir = base_dir / "labels_distilled"
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    # Always use the proven v2 teacher checkpoint if present so junction/crossing recall stays sharp
    v2_teacher = REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v2" / "weights" / "yolov11n_pose_circuit_v2.onnx"
    det = VisionDetector(weights_path=v2_teacher) if v2_teacher.is_file() else get_detector()
    imgs = sorted(img_dir.glob("*.png"))
    vis_cells: List[Tuple[str, np.ndarray]] = []

    for img_p in imgs:
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 195, 255, cv2.THRESH_BINARY_INV)

        anno = GeminiTileAnnotation.model_validate_json((anno_dir / f"{img_p.stem}.json").read_text(encoding="utf-8"))
        # Low junction/crossing thresholds + deterministic CV solid-dot junctions prevent unlabeled-junction drift!
        vres = det.detect(bgr, conf_threshold=0.32, junction_conf_threshold=0.20, crossing_conf_threshold=0.22)
        vg, _ = vectorize_schematic(gray, binary, min_wire_length=20, gap_bridge=2)

        kept: List[Tuple[int, str, Tuple[float, float, float, float], List[Tuple[float, float, int]]]] = []
        ic_boxes: List[Tuple[float, float, float, float]] = []

        # 1. Authoritative Gemini IC & OpAmp boxes (snapped cleanly to exact ink frame for DIP ICs!)
        for obj in anno.objects:
            if obj.cls not in ("ic", "opamp"):
                continue
            bx0, by0 = obj.x0 * w, obj.y0 * h
            bx1, by1 = obj.x1 * w, obj.y1 * h
            if obj.cls == "ic":
                sx, sy, sw, sh = snap_ic_bbox_to_frame(binary, (int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0)))
                # Pad 4px vertically/horizontally to match render_ic stub convention
                pad_v = 5 if sw >= sh else 2
                pad_h = 2 if sw >= sh else 5
                bx0, by0 = max(0.0, sx - pad_h), max(0.0, sy - pad_v)
                bx1, by1 = min(float(w), sx + sw + pad_h), min(float(h), sy + sh + pad_v)
                if any(_iou((bx0, by0, bx1, by1), ib) > 0.45 for ib in ic_boxes):
                    continue
                kpts = [(bx0 + 0.1 * sw, by0, 2), (bx1 - 0.1 * sw, by0, 2), (bx1 - 0.1 * sw, by1, 2), (bx0 + 0.1 * sw, by1, 2)]
                ic_boxes.append((bx0, by0, bx1, by1))
            else:
                if any(_iou((bx0, by0, bx1, by1), ib) > 0.45 for ib in ic_boxes):
                    continue
                kpts = [(bx0, by0 + 0.3 * (by1 - by0), 2), (bx0, by0 + 0.7 * (by1 - by0), 2), (bx1, 0.5 * (by0 + by1), 2)]
                ic_boxes.append((bx0, by0, bx1, by1))
            kept.append((CLASS_TO_ID[obj.cls], obj.cls, (bx0, by0, bx1, by1), kpts))

        # 2. v2 teacher for surrounding components, junctions, crossings (and second IC/opamp if Gemini missed one!)
        if vres is not None:
            for d in vres.detections:
                dx0, dy0, dw, dh = d.bbox
                dbox = (float(dx0), float(dy0), float(dx0 + dw), float(dy0 + dh))
                # Never allow v2 boxes inside an already-kept IC/opamp box (stops split IC boxes & text-as-res inside IC!)
                if any(_inside_frac(dbox, ib) > 0.35 or _iou(dbox, ib) > 0.20 for ib in ic_boxes):
                    continue
                if d.comp_type in ("ic", "opamp"):
                    # Only keep an extra v2 IC/opamp if clearly large & high-confidence (e.g. second IC/opamp in multi-IC tile)
                    if d.confidence < 0.72 or min(dw, dh) < 68:
                        continue
                    if d.comp_type == "ic":
                        sx, sy, sw, sh = snap_ic_bbox_to_frame(binary, (int(dx0), int(dy0), int(dw), int(dh)))
                        dbox = (float(sx), float(sy), float(sx + sw), float(sy + sh))
                    ic_boxes.append(dbox)
                kpts = [(kp.x, kp.y, 2 if kp.conf >= 0.35 else 0) for kp in d.keypoints]
                kept.append((d.class_id, d.comp_type, dbox, kpts))

            kept_junc_pts: List[Tuple[float, float]] = []
            for j in vres.junctions:
                jb = (j.x - 12.0, j.y - 12.0, j.x + 12.0, j.y + 12.0)
                if any(_inside_frac(jb, ib) > 0.60 for ib in ic_boxes):
                    continue
                kept.append((CLASS_TO_ID["junction"], "junction", jb, [(j.x, j.y, 2)]))
                kept_junc_pts.append((float(j.x), float(j.y)))

            # Supplement any missed solid black dot junctions from deterministic VectorGraph
            for gj in vg.junctions:
                if not gj.has_dot:
                    continue
                if any((gj.x - px) ** 2 + (gj.y - py) ** 2 <= 14.0 ** 2 for px, py in kept_junc_pts):
                    continue
                jb = (gj.x - 12.0, gj.y - 12.0, gj.x + 12.0, gj.y + 12.0)
                if any(_inside_frac(jb, ib) > 0.60 for ib in ic_boxes):
                    continue
                kept.append((CLASS_TO_ID["junction"], "junction", jb, [(float(gj.x), float(gj.y), 2)]))
                kept_junc_pts.append((float(gj.x), float(gj.y)))

            for cr in vres.crossings:
                cb = (cr.x - 14.0, cr.y - 14.0, cr.x + 14.0, cr.y + 14.0)
                if any(_inside_frac(cb, ib) > 0.60 for ib in ic_boxes):
                    continue
                if any((cr.x - px) ** 2 + (cr.y - py) ** 2 <= 12.0 ** 2 for px, py in kept_junc_pts):
                    continue
                kept.append((CLASS_TO_ID["crossing"], "crossing", cb, [(cr.x, cr.y, 2)]))

        lines = [_fmt_yolo(cid, box, kpts, w, h) for cid, _, box, kpts in kept]
        (out_lbl_dir / f"{img_p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        n_ic = sum(1 for _, c, _, _ in kept if c in ("ic", "opamp"))
        print(f"  {img_p.stem:30s}: total={len(kept):3d} (ic/opamp={n_ic})")

        # Render preview
        vis = bgr.copy()
        for _, cname, (x0, y0, x1, y1), _ in kept:
            if cname in ("ic", "opamp"):
                col, th = (210, 40, 200), 4
            elif cname == "junction":
                col, th = (30, 185, 60), 2
            elif cname == "crossing":
                col, th = (0, 50, 235), 2
            else:
                col, th = (225, 115, 25), 2
            cv2.rectangle(vis, (int(x0), int(y0)), (int(x1), int(y1)), col, th)
            if cname in ("ic", "opamp"):
                cv2.putText(vis, cname.upper(), (int(x0), max(24, int(y0) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
        vis_cells.append((f"{img_p.stem} ({len(kept)} objs, {n_ic} IC)", vis))

    # Build 4x3 mosaic of all 12 distilled Gemini IC training tiles
    cols, rows = 3, 4
    cw, ch = 520, 320
    canvas = np.full((rows * ch, cols * cw, 3), 245, dtype=np.uint8)
    for idx, (title, vis) in enumerate(vis_cells[:12]):
        r, c = divmod(idx, cols)
        rs = cv2.resize(vis, (cw - 10, ch - 28), interpolation=cv2.INTER_AREA)
        oy, ox = r * ch + 24, c * cw + 5
        canvas[oy : oy + rs.shape[0], ox : ox + rs.shape[1]] = rs
        cv2.putText(canvas, title, (ox, oy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 20, 20), 1, cv2.LINE_AA)
    out_m = base_dir / "mosaic_distilled.png"
    cv2.imwrite(str(out_m), canvas)
    print("Saved distilled mosaic:", out_m)


if __name__ == "__main__":
    distill_all(REPO_ROOT / "training" / "gemini_ic_tiles")
