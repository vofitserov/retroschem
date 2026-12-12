#!/usr/bin/env python3
"""
Assemble `training/dataset_v4/` for YOLOv11n-pose v4 training by combining:
  1. Existing synthetic dataset + Pioneer Gemini IC tiles (`training/dataset/`, fast hardlinked),
  2. Fresh Yamaha-style color-rail + 4-tooth chassis ground comb synthetic scenes (`archetype="yamaha"`),
  3. Real Gemini-annotated Yamaha CR-620 training tiles + hard-negative legend tiles (`training/yamaha_tiles/`),
     with schematic-safe train-only augmentations and ZERO held-out validation leakage.

Usage:
    ./.venv/bin/python training/build_dataset_v4.py \
        --yamaha-dir training/yamaha_tiles \
        --out training/dataset_v4 \
        --yamaha-synth-train 350 \
        --yamaha-circuit-copies 14 \
        --yamaha-neg-copies 20
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import CLASS_NAMES, NUM_CLASSES, NUM_KEYPOINTS
from training.synth_dataset import (
    draw_debug_overlay,
    format_yolo_pose_lines,
    generate_scene,
    write_data_yaml,
)


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _worker_archetype_synth(task: Tuple[int, str, str, str]) -> List[int]:
    seed, img_path, lbl_path, archetype = task
    img, anns = generate_scene(seed, archetype=archetype)
    h, w = img.shape[:2]
    cv2.imwrite(img_path, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    lines = format_yolo_pose_lines(anns, w, h)
    Path(lbl_path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return [a.class_id for a in anns]


def _load_yamaha_manifest(yamaha_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    manifest_path = yamaha_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Yamaha manifest not found: {manifest_path}")

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: List[Dict[str, Any]] = []
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("tiles"), list):
            entries = raw["tiles"]
        else:
            for split_key, split_name in (("train", "train"), ("val", "val"), ("validation", "val")):
                if isinstance(raw.get(split_key), list):
                    for item in raw[split_key]:
                        if isinstance(item, dict):
                            d = dict(item)
                            d.setdefault("split", split_name)
                            entries.append(d)
                        elif isinstance(item, str):
                            entries.append({"tile_id": item, "split": split_name})

    train_items: List[Dict[str, Any]] = []
    val_items: List[Dict[str, Any]] = []

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        split_raw = str(entry.get("split", "train")).lower()
        is_val = split_raw in ("val", "valid", "validation", "test") or bool(entry.get("is_val"))
        tid = str(entry.get("tile_id") or entry.get("id") or entry.get("name") or "")

        img_p: Optional[Path] = None
        for key in ("image_path", "image", "path", "filename"):
            if entry.get(key):
                cand = Path(str(entry[key]))
                if not cand.is_absolute():
                    for base in (REPO_ROOT, yamaha_dir, yamaha_dir / "images"):
                        c2 = base / (cand.name if base == yamaha_dir / "images" else cand)
                        if c2.is_file():
                            cand = c2
                            break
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
            raise FileNotFoundError(f"Missing image for manifest entry: {entry}")
        if not tid:
            tid = img_p.stem

        lbl_p: Optional[Path] = None
        for ldir in (yamaha_dir / "labels_distilled", yamaha_dir / "labels"):
            cand = ldir / f"{img_p.stem}.txt"
            if cand.is_file():
                lbl_p = cand
                break
        if lbl_p is None:
            raise FileNotFoundError(f"Missing distilled label for {tid}: checked {yamaha_dir}/labels_distilled/{img_p.stem}.txt")

        raw_txt = lbl_p.read_text(encoding="utf-8").strip()
        is_neg = bool(
            entry.get("hard_negative")
            or entry.get("is_hard_negative")
            or entry.get("is_negative")
            or entry.get("negative")
            or (len(raw_txt) == 0)
        )
        item = {
            "tile_id": tid,
            "image_path": img_p,
            "label_path": lbl_p,
            "is_hard_negative": is_neg,
            "meta": entry,
        }
        if is_val:
            val_items.append(item)
        else:
            train_items.append(item)

    # Strict disjointness check
    tr_ids = {it["tile_id"] for it in train_items}
    va_ids = {it["tile_id"] for it in val_items}
    overlap = tr_ids & va_ids
    if overlap:
        raise ValueError(f"TRAIN/VAL LEAKAGE DETECTED in manifest: {sorted(overlap)}")

    return train_items, val_items


def _parse_label_file(lbl_path: Path, bw: int, bh: int) -> List[Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]]:
    objs: List[Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]] = []
    txt = lbl_path.read_text(encoding="utf-8").strip()
    if not txt:
        return objs
    for ln_idx, ln in enumerate(txt.splitlines(), 1):
        parts = ln.strip().split()
        if not parts:
            continue
        if len(parts) != 5 + 3 * NUM_KEYPOINTS:
            raise ValueError(f"{lbl_path}:{ln_idx}: expected {5 + 3 * NUM_KEYPOINTS} columns, got {len(parts)}")
        cid = int(parts[0])
        if not (0 <= cid < NUM_CLASSES):
            raise ValueError(f"{lbl_path}:{ln_idx}: invalid class_id {cid}")
        cx = float(parts[1]) * bw
        cy = float(parts[2]) * bh
        w_px = float(parts[3]) * bw
        h_px = float(parts[4]) * bh
        kps: List[Tuple[float, float, int]] = []
        for k in range(NUM_KEYPOINTS):
            kx = float(parts[5 + 3 * k]) * bw
            ky = float(parts[6 + 3 * k]) * bh
            kv = int(float(parts[7 + 3 * k]))
            kps.append((kx, ky, 2 if kv > 0 else 0))
        objs.append((cid, cx, cy, w_px, h_px, kps))
    return objs


def _augment_color_and_scan(img: np.ndarray, rng: random.Random) -> np.ndarray:
    out = img.copy()
    # Mild saturation jitter for colored signal rails (leaves monochrome grayscale pixels unchanged)
    if rng.random() < 0.55:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        sat_scale = rng.uniform(0.70, 1.30)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
        if rng.random() < 0.25:
            # Small hue shift only on clearly saturated colored rails (S > 45)
            h_shift = rng.uniform(-12.0, 12.0)
            sat_mask = hsv[:, :, 1] > 45.0
            hsv[:, :, 0] = np.where(sat_mask, (hsv[:, :, 0] + h_shift) % 180.0, hsv[:, :, 0])
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # Mild brightness/contrast jitter
    if rng.random() < 0.50:
        alpha = rng.uniform(0.90, 1.08)
        beta = rng.uniform(-12.0, 10.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

    # Mild stroke morph or gentle blur
    r_m = rng.random()
    if r_m < 0.16:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        out = cv2.erode(out, k, iterations=1)
    elif r_m < 0.28:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 0.7))

    # Mild JPEG recompression
    if rng.random() < 0.35:
        q = rng.randint(72, 94)
        ok, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


def _rotate_90_k(
    img: np.ndarray,
    objs: List[Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]],
    k_ccw: int,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]]]:
    """Rigid 90° CCW * k_ccw rotation preserving exact class semantics & pin keypoints."""
    k = k_ccw % 4
    if k == 0:
        return img, objs
    h, w = img.shape[:2]
    if k == 1:
        r_img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        def _pt(x: float, y: float) -> Tuple[float, float]:
            return (y, w - x)
        swap_wh = True
    elif k == 2:
        r_img = cv2.rotate(img, cv2.ROTATE_180)
        def _pt(x: float, y: float) -> Tuple[float, float]:
            return (w - x, h - y)
        swap_wh = False
    else:
        r_img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        def _pt(x: float, y: float) -> Tuple[float, float]:
            return (h - y, x)
        swap_wh = True

    r_objs = []
    for cid, cx, cy, bw, bh, kps in objs:
        ncx, ncy = _pt(cx, cy)
        nbw, nbh = (bh, bw) if swap_wh else (bw, bh)
        nkps = [(*_pt(kx, ky), kv) if kv > 0 else (0.0, 0.0, 0) for kx, ky, kv in kps]
        r_objs.append((cid, ncx, ncy, nbw, nbh, nkps))
    return r_img, r_objs


def _format_objs_yolo(
    objs: List[Tuple[int, float, float, float, float, List[Tuple[float, float, int]]]],
    ox: float,
    oy: float,
    nw: int,
    nh: int,
    counts: Counter[int],
) -> List[str]:
    lines: List[str] = []
    for cid, ocx, ocy, obw, obh, kps in objs:
        orig_area = max(1.0, obw * obh)
        rx0 = ocx - 0.5 * obw + ox
        ry0 = ocy - 0.5 * obh + oy
        rx1 = ocx + 0.5 * obw + ox
        ry1 = ocy + 0.5 * obh + oy
        x0 = max(0.0, min(float(nw), rx0))
        y0 = max(0.0, min(float(nh), ry0))
        x1 = max(0.0, min(float(nw), rx1))
        y1 = max(0.0, min(float(nh), ry1))
        cw, ch = x1 - x0, y1 - y0
        if cw < 6.0 or ch < 6.0:
            continue
        if (cw * ch) / orig_area < 0.42:
            continue
        ncx = max(0.0, min(1.0, 0.5 * (x0 + x1) / nw))
        ncy = max(0.0, min(1.0, 0.5 * (y0 + y1) / nh))
        nbw = max(1e-4, min(1.0, cw / nw))
        nbh = max(1e-4, min(1.0, ch / nh))
        kp_parts: List[str] = []
        for kx, ky, kv in kps:
            if kv > 0:
                nkx = (kx + ox) / nw
                nky = (ky + oy) / nh
                if 0.0 <= nkx <= 1.0 and 0.0 <= nky <= 1.0:
                    kp_parts.append(f"{nkx:.6f} {nky:.6f} 2")
                else:
                    kp_parts.append("0.000000 0.000000 0")
            else:
                kp_parts.append("0.000000 0.000000 0")
        lines.append(f"{cid} {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f} " + " ".join(kp_parts))
        counts[cid] += 1
    return lines


def _render_qc_tile(img: np.ndarray, lines: List[str]) -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    for ln in lines:
        parts = ln.split()
        cid = int(parts[0])
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        x0 = int((cx - 0.5 * bw) * w)
        y0 = int((cy - 0.5 * bh) * h)
        x1 = int((cx + 0.5 * bw) * w)
        y1 = int((cy + 0.5 * bh) * h)
        cname = CLASS_NAMES[cid]
        if cname in ("ic", "opamp"):
            col, th = (210, 40, 200), 3
        elif cname == "gnd":
            col, th = (0, 170, 230), 2
        elif cname == "junction":
            col, th = (30, 185, 60), 2
        elif cname == "crossing":
            col, th = (0, 50, 235), 2
        else:
            col, th = (225, 115, 25), 2
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, th)
        if cname not in ("junction", "crossing"):
            cv2.putText(vis, cname, (x0, max(14, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training/dataset_v4 combining synthetic + Pioneer IC + Yamaha tiles.")
    parser.add_argument("--base-dataset", type=Path, default=REPO_ROOT / "training" / "dataset")
    parser.add_argument("--yamaha-dir", type=Path, default=REPO_ROOT / "training" / "yamaha_tiles")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "training" / "dataset_v4")
    parser.add_argument("--yamaha-synth-train", type=int, default=240)
    parser.add_argument("--yamaha-synth-val", type=int, default=30)
    parser.add_argument("--classic-gif-synth-train", type=int, default=160,
                        help="Fresh classic_gif tiles with thin 2-bar iron-core inductors (BuckRegulator style)")
    parser.add_argument("--yamaha-circuit-copies", type=int, default=8)
    parser.add_argument("--yamaha-rare-copies", type=int, default=14,
                        help="Augmented copies for Yamaha train tiles containing rare classes (zener, ic, opamp)")
    parser.add_argument("--yamaha-pnp-copies", type=int, default=22,
                        help="Augmented copies (incl. exact 90/180/270 rotations) for Yamaha train tiles containing pnp")
    parser.add_argument("--yamaha-neg-copies", type=int, default=8)
    parser.add_argument("--yamaha-discrete-pad-px", type=float, default=3.5,
                        help="Per-side padding (px) on tight Yamaha train discrete boxes to match synth/v3b stub convention")
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--seed", type=int, default=4042)
    parser.add_argument("--clean", action="store_true", help="Remove existing --out directory before building")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_cls_counts: Counter[int] = Counter()
    val_cls_counts: Counter[int] = Counter()
    source_stats: Dict[str, int] = {}

    # 1. Link/copy existing synthetic + Pioneer Gemini IC dataset (`training/dataset/`)
    for split, counter in (("train", train_cls_counts), ("val", val_cls_counts)):
        src_img_dir = args.base_dataset / "images" / split
        src_lbl_dir = args.base_dataset / "labels" / split
        n_base = 0
        for img_p in sorted(src_img_dir.glob("*.png")):
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            _link_or_copy(img_p, out_dir / "images" / split / img_p.name)
            _link_or_copy(lbl_p, out_dir / "labels" / split / lbl_p.name)
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                p = ln.strip().split()
                if p:
                    counter[int(p[0])] += 1
            n_base += 1
        source_stats[f"base_{split}"] = n_base
    print(f"[1/3] Linked base dataset: train={source_stats['base_train']} val={source_stats['base_val']} ({time.perf_counter()-t0:.1f}s)")

    # 2. Generate fresh Yamaha-style + classic_gif (2-bar thin iron-core ind) synthetic tiles
    ys_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.yamaha_synth_train):
        stem = f"yamaha_synth_train_{i:04d}"
        ys_tasks.append((
            args.seed + i * 43 + 11,
            str(out_dir / "images" / "train" / f"{stem}.png"),
            str(out_dir / "labels" / "train" / f"{stem}.txt"),
            "yamaha",
        ))
    for i in range(args.classic_gif_synth_train):
        stem = f"classic_gif_ind_train_{i:04d}"
        ys_tasks.append((
            args.seed + 500_000 + i * 47 + 19,
            str(out_dir / "images" / "train" / f"{stem}.png"),
            str(out_dir / "labels" / "train" / f"{stem}.txt"),
            "classic_gif",
        ))
    ys_val_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.yamaha_synth_val):
        stem = f"yamaha_synth_val_{i:04d}"
        ys_val_tasks.append((
            args.seed + 900_000 + i * 53 + 17,
            str(out_dir / "images" / "val" / f"{stem}.png"),
            str(out_dir / "labels" / "val" / f"{stem}.txt"),
            "yamaha",
        ))

    if ys_tasks or ys_val_tasks:
        with mp.Pool(processes=args.workers) as pool:
            for cids in pool.imap_unordered(_worker_archetype_synth, ys_tasks, chunksize=8):
                train_cls_counts.update(cids)
            for cids in pool.imap_unordered(_worker_archetype_synth, ys_val_tasks, chunksize=8):
                val_cls_counts.update(cids)
    source_stats["yamaha_synth_train"] = len(ys_tasks)
    source_stats["yamaha_synth_val"] = len(ys_val_tasks)
    print(f"[2/3] Generated Yamaha+classic_gif synthetic: train={len(ys_tasks)} (yamaha={args.yamaha_synth_train}, classic_gif={args.classic_gif_synth_train}) val={len(ys_val_tasks)} ({time.perf_counter()-t0:.1f}s)")

    # 3. Ingest real Gemini-annotated Yamaha tiles (STRICT zero leakage between train & val!)
    yamaha_train, yamaha_val = _load_yamaha_manifest(args.yamaha_dir)
    rng = random.Random(args.seed + 1337)
    qc_panels: List[Tuple[str, np.ndarray]] = []

    n_ym_tr_circ = 0
    n_ym_tr_neg = 0
    for item in yamaha_train:
        tid = item["tile_id"]
        base_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if base_bgr is None:
            raise RuntimeError(f"Failed to read {item['image_path']}")
        bh, bw = base_bgr.shape[:2]
        raw_objs = _parse_label_file(item["label_path"], bw, bh)
        # Clean label hygiene for training:
        # 1. In tr_07_am_coils_t302_t303, the single-winding iron-core coil at bottom-left (cx<150, cy>800)
        #    is an iron-core inductor (`ind`), NOT a 2-winding `transformer` (prevents BuckRegulator L1 -> T1!).
        # 2. Align tight bare-ink Yamaha discrete boxes (`res`, `cap`, `polcap`, `diode`, `zener`, `gnd`)
        #    with synth/v3b lead-stub bbox padding so Pioneer SX-550 auto-scale S stays invariant!
        pad_discrete_cids = {0, 1, 2, 6, 7, 17}
        dpad = float(args.yamaha_discrete_pad_px)
        cleaned_objs = []
        for cid, ocx, ocy, obw, obh, kps in raw_objs:
            if tid == "tr_07_am_coils_t302_t303" and cid == 4 and ocx < 160.0 and ocy > 800.0:
                cid = 3  # ind (single-winding iron-core coil)
                # Keep only 2 pin keypoints for 2-pin ind
                kps = [kps[0], kps[1], (0.0, 0.0, 0), (0.0, 0.0, 0)]
            if dpad > 0.0 and cid in pad_discrete_cids:
                obw = min(float(bw), obw + 2.0 * dpad)
                obh = min(float(bh), obh + 2.0 * dpad)
            cleaned_objs.append((cid, ocx, ocy, obw, obh, kps))
        raw_objs = cleaned_objs
        is_neg = item["is_hard_negative"] or (len(raw_objs) == 0)
        has_pnp = any(CLASS_NAMES[o[0]] == "pnp" for o in raw_objs)
        rare_class_names = {"zener", "ic", "opamp"}
        has_rare = any(CLASS_NAMES[o[0]] in rare_class_names for o in raw_objs)
        if is_neg:
            n_copies = args.yamaha_neg_copies
        elif has_pnp:
            n_copies = max(args.yamaha_circuit_copies, args.yamaha_pnp_copies)
        elif has_rare:
            n_copies = max(args.yamaha_circuit_copies, args.yamaha_rare_copies)
        else:
            n_copies = args.yamaha_circuit_copies

        for copy_idx in range(n_copies):
            cur_bgr = base_bgr
            cur_objs = raw_objs
            # For PNP-bearing real Yamaha tiles, apply exact rigid 90/180/270 rotations on 65% of copies
            # so real Yamaha PNPs appear in all 4 orientations (base L/R/T/B) with zero data leakage!
            if (not is_neg) and has_pnp and copy_idx > 0 and rng.random() < 0.65:
                k_rot = rng.choice([1, 2, 3])
                cur_bgr, cur_objs = _rotate_90_k(base_bgr, raw_objs, k_rot)
            ch_cur, cw_cur = cur_bgr.shape[:2]

            if copy_idx == 0:
                aug_img = cur_bgr.copy()
                ox, oy = 0.0, 0.0
            else:
                if is_neg:
                    # Hard-negative legend tiles: varied crops (62%..100%) + padding + scan/color jitter
                    if rng.random() < 0.70:
                        frac_w = rng.uniform(0.62, 0.96)
                        frac_h = rng.uniform(0.62, 0.96)
                        cw = max(256, int(cw_cur * frac_w))
                        ch = max(256, int(ch_cur * frac_h))
                        x0 = rng.randint(0, max(0, cw_cur - cw))
                        y0 = rng.randint(0, max(0, ch_cur - ch))
                        aug_img = cur_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
                    else:
                        pad_l = rng.randint(0, int(cw_cur * 0.14))
                        pad_r = rng.randint(0, int(cw_cur * 0.14))
                        pad_t = rng.randint(0, int(ch_cur * 0.14))
                        pad_b = rng.randint(0, int(ch_cur * 0.14))
                        aug_img = cv2.copyMakeBorder(
                            cur_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                        )
                    aug_img = _augment_color_and_scan(aug_img, rng)
                    ox, oy = 0.0, 0.0
                else:
                    # Circuit tiles: mild white pad + mild border crop preserving interior components & keypoints
                    pad_l = rng.randint(0, int(cw_cur * 0.12))
                    pad_r = rng.randint(0, int(cw_cur * 0.12))
                    pad_t = rng.randint(0, int(ch_cur * 0.12))
                    pad_b = rng.randint(0, int(ch_cur * 0.12))
                    padded = cv2.copyMakeBorder(
                        cur_bgr, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(255, 255, 255)
                    )
                    ph, pw = padded.shape[:2]
                    cx0 = rng.randint(0, int(pw * 0.08))
                    cy0 = rng.randint(0, int(ph * 0.08))
                    cx1 = pw - rng.randint(0, int(pw * 0.08))
                    cy1 = ph - rng.randint(0, int(ph * 0.08))
                    aug_img = padded[cy0:cy1, cx0:cx1].copy()
                    aug_img = _augment_color_and_scan(aug_img, rng)
                    ox = float(pad_l - cx0)
                    oy = float(pad_t - cy0)

            nh, nw = aug_img.shape[:2]
            if is_neg:
                out_lines: List[str] = []
                n_ym_tr_neg += 1
            else:
                out_lines = _format_objs_yolo(cur_objs, ox, oy, nw, nh, train_cls_counts)
                if not out_lines:
                    continue
                n_ym_tr_circ += 1

            stem = f"yamaha_real_{tid}_{copy_idx:02d}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug_img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(
                "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
            )
            if copy_idx == 1 and not is_neg and len(qc_panels) < 4:
                qc_panels.append((stem, _render_qc_tile(aug_img, out_lines)))

    # Held-out Yamaha VAL tiles -> 1 clean copy each into val/ ONLY!
    n_ym_val_circ = 0
    n_ym_val_neg = 0
    for item in yamaha_val:
        tid = item["tile_id"]
        base_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if base_bgr is None:
            raise RuntimeError(f"Failed to read {item['image_path']}")
        bh, bw = base_bgr.shape[:2]
        raw_objs = _parse_label_file(item["label_path"], bw, bh)
        # Clean label hygiene for training:
        # 1. In tr_07_am_coils_t302_t303, the single-winding iron-core coil at bottom-left (cx<150, cy>800)
        #    is an iron-core inductor (`ind`), NOT a 2-winding `transformer` (prevents BuckRegulator L1 -> T1!).
        # 2. Align tight bare-ink Yamaha discrete boxes (`res`, `cap`, `polcap`, `diode`, `zener`, `gnd`)
        #    with synth/v3b lead-stub bbox padding so Pioneer SX-550 auto-scale S stays invariant!
        pad_discrete_cids = {0, 1, 2, 6, 7, 17}
        dpad = float(args.yamaha_discrete_pad_px)
        cleaned_objs = []
        for cid, ocx, ocy, obw, obh, kps in raw_objs:
            if tid == "tr_07_am_coils_t302_t303" and cid == 4 and ocx < 160.0 and ocy > 800.0:
                cid = 3  # ind (single-winding iron-core coil)
                # Keep only 2 pin keypoints for 2-pin ind
                kps = [kps[0], kps[1], (0.0, 0.0, 0), (0.0, 0.0, 0)]
            if dpad > 0.0 and cid in pad_discrete_cids:
                obw = min(float(bw), obw + 2.0 * dpad)
                obh = min(float(bh), obh + 2.0 * dpad)
            cleaned_objs.append((cid, ocx, ocy, obw, obh, kps))
        raw_objs = cleaned_objs
        is_neg = item["is_hard_negative"] or (len(raw_objs) == 0)
        out_lines = [] if is_neg else _format_objs_yolo(raw_objs, 0.0, 0.0, bw, bh, val_cls_counts)
        if is_neg:
            n_ym_val_neg += 1
        else:
            n_ym_val_circ += 1
        stem = f"yamaha_val_{tid}"
        cv2.imwrite(str(out_dir / "images" / "val" / f"{stem}.png"), base_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        (out_dir / "labels" / "val" / f"{stem}.txt").write_text(
            "\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8"
        )

    source_stats["yamaha_real_train_circuit"] = n_ym_tr_circ
    source_stats["yamaha_real_train_hard_neg"] = n_ym_tr_neg
    source_stats["yamaha_real_val_circuit"] = n_ym_val_circ
    source_stats["yamaha_real_val_hard_neg"] = n_ym_val_neg
    source_stats["total_train_images"] = (
        source_stats["base_train"]
        + source_stats["yamaha_synth_train"]
        + n_ym_tr_circ
        + n_ym_tr_neg
    )
    source_stats["total_val_images"] = (
        source_stats["base_val"]
        + source_stats["yamaha_synth_val"]
        + n_ym_val_circ
        + n_ym_val_neg
    )

    write_data_yaml(out_dir)

    if qc_panels:
        while len(qc_panels) < 4:
            qc_panels.append(qc_panels[-1])
        cells = []
        for title, vis in qc_panels[:4]:
            rs = cv2.resize(vis, (720, 640), interpolation=cv2.INTER_AREA)
            cv2.putText(rs, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2, cv2.LINE_AA)
            cells.append(rs)
        grid = np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])])
        cv2.imwrite(str(out_dir / "yamaha_aug_qc_mosaic.png"), grid)

    summary = {
        "source_stats": source_stats,
        "yamaha_train_tile_ids": [it["tile_id"] for it in yamaha_train],
        "yamaha_val_tile_ids": [it["tile_id"] for it in yamaha_val],
        "train_class_counts": {CLASS_NAMES[i]: int(train_cls_counts[i]) for i in range(NUM_CLASSES)},
        "val_class_counts": {CLASS_NAMES[i]: int(val_cls_counts[i]) for i in range(NUM_CLASSES)},
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"[3/3] Ingested Yamaha real tiles: train=+{n_ym_tr_circ} circuit / +{n_ym_tr_neg} hard-neg "
        f"(from {len(yamaha_train)} unique), val=+{n_ym_val_circ} circuit / +{n_ym_val_neg} hard-neg "
        f"(ZERO leakage) -> TOTAL train={source_stats['total_train_images']}, val={source_stats['total_val_images']} "
        f"in {summary['elapsed_s']}s"
    )
    print("Train per-class counts:", summary["train_class_counts"])


if __name__ == "__main__":
    main()
