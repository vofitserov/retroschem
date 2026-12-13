#!/usr/bin/env python3
"""
Assemble `training/dataset_v5/` for YOLOv11n-pose v5 training by combining:
  1. Existing synthetic dataset + 12 Pioneer Gemini synthetic IC tiles (`training/dataset/`, fast hardlinked),
  2. Fresh Yamaha-style color-rail + classic_gif 2-bar iron-core inductor synthetic scenes,
  3. ALL 150 overlapping real-world multi-brand training tiles from Toshiba SA-725,
     Pioneer SX-550, and Yamaha CR-620 (`training/multi_brand_tiles/`), including
     19 hard-negative 3D-package / legend / switch-table tiles, with balanced
     per-brand & rare-class oversampling + schematic-safe train-only augmentations,
  4. ALL 22 spatially disjoint real-world held-out validation tiles (7 Toshiba +
     7 Pioneer + 8 Yamaha) cleanly placed into `val/` with ZERO train/val leakage!
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import CLASS_NAMES, NUM_CLASSES, NUM_KEYPOINTS
from training.build_dataset_v4 import (
    _augment_color_and_scan,
    _format_objs_yolo,
    _link_or_copy,
    _load_yamaha_manifest,
    _parse_label_file,
    _render_qc_tile,
    _rotate_90_k,
    _worker_archetype_synth,
)
from training.synth_dataset import write_data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Build training/dataset_v5 combining synthetic + Toshiba/Pioneer/Yamaha overlapping tiles.")
    parser.add_argument("--base-dataset", type=Path, default=REPO_ROOT / "training" / "dataset")
    parser.add_argument("--multi-dir", type=Path, default=REPO_ROOT / "training" / "multi_brand_tiles")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "training" / "dataset_v5")
    parser.add_argument("--yamaha-synth-train", type=int, default=200)
    parser.add_argument("--classic-gif-synth-train", type=int, default=160)
    parser.add_argument("--partial-board-synth-train", type=int, default=180)
    parser.add_argument("--pioneer-synth-train", type=int, default=0)
    parser.add_argument("--yamaha-synth-val", type=int, default=20)
    parser.add_argument("--partial-board-synth-val", type=int, default=15)
    parser.add_argument("--circuit-copies", type=int, default=5, help="Base augmented copies per real overlapping circuit tile")
    parser.add_argument("--rare-copies", type=int, default=10, help="Copies for real tiles containing ic/opamp/zener/nmos/njf/transformer")
    parser.add_argument("--pnp-copies", type=int, default=12, help="Copies (incl. 90/180/270 rotations) for real tiles containing pnp")
    parser.add_argument("--neg-copies", type=int, default=6, help="Copies per real hard-negative tile")
    parser.add_argument("--toshiba-boost", type=int, default=2, help="Extra copies for newly added Toshiba tiles")
    parser.add_argument("--discrete-pad-px", type=float, default=3.5)
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--seed", type=int, default=5055)
    parser.add_argument("--clean", action="store_true")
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

    # 1. Hardlink base synthetic + Pioneer Gemini synthetic IC tiles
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

    # 2. Fresh Yamaha + classic_gif synthetic scenes (keeps 2-bar iron-core inductors & color rails strong)
    ys_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.yamaha_synth_train):
        stem = f"yamaha_synth_train_{i:04d}"
        ys_tasks.append((args.seed + i * 43 + 11, str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt"), "yamaha"))
    for i in range(args.classic_gif_synth_train):
        stem = f"classic_gif_ind_train_{i:04d}"
        ys_tasks.append((args.seed + 500_000 + i * 47 + 19, str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt"), "classic_gif"))
    for i in range(args.partial_board_synth_train):
        stem = f"partial_board_edge_train_{i:04d}"
        ys_tasks.append((args.seed + 700_000 + i * 59 + 23, str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt"), "partial_board"))
    for i in range(args.pioneer_synth_train):
        stem = f"pioneer_blur_train_{i:04d}"
        ys_tasks.append((args.seed + 800_000 + i * 67 + 31, str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt"), "pioneer"))
    ys_val_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(args.yamaha_synth_val):
        stem = f"yamaha_synth_val_{i:04d}"
        ys_val_tasks.append((args.seed + 900_000 + i * 53 + 17, str(out_dir / "images" / "val" / f"{stem}.png"), str(out_dir / "labels" / "val" / f"{stem}.txt"), "yamaha"))
    for i in range(args.partial_board_synth_val):
        stem = f"partial_board_edge_val_{i:04d}"
        ys_val_tasks.append((args.seed + 1_100_000 + i * 61 + 29, str(out_dir / "images" / "val" / f"{stem}.png"), str(out_dir / "labels" / "val" / f"{stem}.txt"), "partial_board"))

    if ys_tasks or ys_val_tasks:
        with mp.Pool(processes=args.workers) as pool:
            for cids in pool.imap_unordered(_worker_archetype_synth, ys_tasks, chunksize=8):
                train_cls_counts.update(cids)
            for cids in pool.imap_unordered(_worker_archetype_synth, ys_val_tasks, chunksize=8):
                val_cls_counts.update(cids)
    source_stats["extra_synth_train"] = len(ys_tasks)
    source_stats["extra_synth_val"] = len(ys_val_tasks)
    print(f"[2/3] Generated extra synthetic: train={len(ys_tasks)} val={len(ys_val_tasks)} ({time.perf_counter()-t0:.1f}s)")

    # 3. Ingest ALL real multi-brand tiles (Toshiba + Pioneer + Yamaha) with ZERO train/val leakage!
    real_train, real_val = _load_yamaha_manifest(args.multi_dir)
    rng = random.Random(args.seed + 2027)
    pad_discrete_cids = {0, 1, 2, 6, 7, 17}
    dpad = float(args.discrete_pad_px)

    brand_train_copies: Counter = Counter()
    brand_val_count: Counter = Counter()

    for item in real_train:
        tid = item["tile_id"]
        brand = str(item["meta"].get("brand", "unknown"))
        base_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if base_bgr is None:
            raise RuntimeError(f"Failed to read {item['image_path']}")
        bh, bw = base_bgr.shape[:2]
        raw_objs = _parse_label_file(item["label_path"], bw, bh)

        # Apply subtle discrete lead-stub padding so real boxes match synthetic/v3b stub convention
        cleaned_objs = []
        for cid, ocx, ocy, obw, obh, kps in raw_objs:
            if tid == "yamaha_tr_07_am_coils_t302_t303" and cid == 4 and ocx < 160.0 and ocy > 800.0:
                cid = 3
                kps = [kps[0], kps[1], (0.0, 0.0, 0), (0.0, 0.0, 0)]
            if dpad > 0.0 and cid in pad_discrete_cids:
                # Scale padding gently for Toshiba's larger 100px native symbols
                p_eff = dpad * (1.5 if brand == "toshiba" else 1.0)
                obw = min(float(bw), obw + 2.0 * p_eff)
                obh = min(float(bh), obh + 2.0 * p_eff)
            cleaned_objs.append((cid, ocx, ocy, obw, obh, kps))
        raw_objs = cleaned_objs

        is_neg = item["is_hard_negative"] or (len(raw_objs) == 0)
        present_names = {CLASS_NAMES[o[0]] for o in raw_objs}
        has_pnp = "pnp" in present_names
        has_rare = bool(present_names & {"ic", "opamp", "zener", "nmos", "njf", "transformer"})

        if is_neg:
            n_copies = args.neg_copies + (args.toshiba_boost if brand == "toshiba" else 0)
        elif has_pnp:
            n_copies = max(args.circuit_copies, args.pnp_copies)
        elif has_rare:
            n_copies = max(args.circuit_copies, args.rare_copies) + (args.toshiba_boost if brand == "toshiba" else 0)
        else:
            n_copies = args.circuit_copies + (args.toshiba_boost if brand == "toshiba" else 0)

        for copy_idx in range(n_copies):
            cur_bgr = base_bgr
            cur_objs = raw_objs
            # Rigid 90/180/270 rotations on 40% of rare/PNP copies (never on Toshiba pink DIPs to keep horizontal orientation sharp, fine on discrete/PNP!)
            if (not is_neg) and (has_pnp or ("nmos" in present_names)) and ("ic" not in present_names) and copy_idx > 0 and rng.random() < 0.50:
                cur_bgr, cur_objs = _rotate_90_k(base_bgr, raw_objs, rng.choice([1, 2, 3]))
            ch_cur, cw_cur = cur_bgr.shape[:2]

            if copy_idx == 0:
                aug_img = cur_bgr.copy()
                ox, oy = 0.0, 0.0
            else:
                if is_neg:
                    if rng.random() < 0.70:
                        cw = max(256, int(cw_cur * rng.uniform(0.62, 0.96)))
                        ch = max(256, int(ch_cur * rng.uniform(0.62, 0.96)))
                        x0 = rng.randint(0, max(0, cw_cur - cw))
                        y0 = rng.randint(0, max(0, ch_cur - ch))
                        aug_img = cur_bgr[y0 : y0 + ch, x0 : x0 + cw].copy()
                    else:
                        pl, pr = rng.randint(0, int(cw_cur * 0.14)), rng.randint(0, int(cw_cur * 0.14))
                        pt, pb = rng.randint(0, int(ch_cur * 0.14)), rng.randint(0, int(ch_cur * 0.14))
                        aug_img = cv2.copyMakeBorder(cur_bgr, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    aug_img = _augment_color_and_scan(aug_img, rng)
                    ox, oy = 0.0, 0.0
                else:
                    pl, pr = rng.randint(0, int(cw_cur * 0.12)), rng.randint(0, int(cw_cur * 0.12))
                    pt, pb = rng.randint(0, int(ch_cur * 0.12)), rng.randint(0, int(ch_cur * 0.12))
                    padded = cv2.copyMakeBorder(cur_bgr, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                    ph, pw = padded.shape[:2]
                    cx0, cy0 = rng.randint(0, int(pw * 0.08)), rng.randint(0, int(ph * 0.08))
                    cx1, cy1 = pw - rng.randint(0, int(pw * 0.08)), ph - rng.randint(0, int(ph * 0.08))
                    aug_img = _augment_color_and_scan(padded[cy0:cy1, cx0:cx1].copy(), rng)
                    ox, oy = float(pl - cx0), float(pt - cy0)

            nh, nw = aug_img.shape[:2]
            if is_neg:
                out_lines: List[str] = []
            else:
                out_lines = _format_objs_yolo(cur_objs, ox, oy, nw, nh, train_cls_counts)
                if not out_lines:
                    continue
            brand_train_copies[f"{brand}_{'neg' if is_neg else 'circ'}"] += 1
            stem = f"mb_tr_{tid}_{copy_idx:02d}"
            cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), aug_img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    # Held-out VAL tiles (1 clean copy each, strictly zero train overlap!)
    for item in real_val:
        tid = item["tile_id"]
        brand = str(item["meta"].get("brand", "unknown"))
        base_bgr = cv2.imread(str(item["image_path"]), cv2.IMREAD_COLOR)
        if base_bgr is None:
            raise RuntimeError(f"Failed to read {item['image_path']}")
        bh, bw = base_bgr.shape[:2]
        raw_objs = _parse_label_file(item["label_path"], bw, bh)
        cleaned_objs = []
        for cid, ocx, ocy, obw, obh, kps in raw_objs:
            if dpad > 0.0 and cid in pad_discrete_cids:
                p_eff = dpad * (1.5 if brand == "toshiba" else 1.0)
                obw = min(float(bw), obw + 2.0 * p_eff)
                obh = min(float(bh), obh + 2.0 * p_eff)
            cleaned_objs.append((cid, ocx, ocy, obw, obh, kps))
        is_neg = item["is_hard_negative"] or (len(cleaned_objs) == 0)
        out_lines = [] if is_neg else _format_objs_yolo(cleaned_objs, 0.0, 0.0, bw, bh, val_cls_counts)
        brand_val_count[brand] += 1
        stem = f"mb_val_{tid}"
        cv2.imwrite(str(out_dir / "images" / "val" / f"{stem}.png"), base_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        (out_dir / "labels" / "val" / f"{stem}.txt").write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")

    write_data_yaml(out_dir)
    n_tr = len(list((out_dir / "images" / "train").glob("*.png")))
    n_va = len(list((out_dir / "images" / "val").glob("*.png")))
    summary = {
        "train_images": n_tr,
        "val_images": n_va,
        "source_stats": source_stats,
        "real_brand_train_copies": dict(brand_train_copies),
        "real_brand_val_count": dict(brand_val_count),
        "train_class_counts": {CLASS_NAMES[k]: v for k, v in sorted(train_cls_counts.items())},
        "val_class_counts": {CLASS_NAMES[k]: v for k, v in sorted(val_cls_counts.items())},
    }
    (out_dir / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[3/3] Built dataset_v5 in {time.perf_counter()-t0:.1f}s | train={n_tr} val={n_va}")
    print("  Real train copies:", dict(brand_train_copies))
    print("  Real val tiles   :", dict(brand_val_count))


if __name__ == "__main__":
    main()
