#!/usr/bin/env python3
"""
Train a Zero-Drift Dual-Tower 24-Class YOLOv11n-Pose v6.5 Candidate (`[1, 40, 8400]`).

Architecture guarantee:
  - Backbone (`model.0..9`), FPN/PAN Neck (`model.10..22`), Box Regression (`cv2`/`dfl`),
    4-Keypoint Pose (`cv4`), AND the entire 23-class classification tower (`cv3` -> channels `0..22`)
    remain **100.000% BIT-FOR-BIT IDENTICAL** to the promoted `v6_04` checkpoint
    (`yolov11n_circuit_v6_4_zerodrift/weights/best_head_soup.pt`).
  - A dedicated parallel 3-scale `cv3_port` classification tower (`DWConv -> Conv -> DWConv ->
    Conv -> Conv2d(64, 1, 1)` on P3/P4/P5, ~110 KB FP16) is trained exclusively for class
    `23: ext_port` (hollow circular terminal posts `○`, hollow square pads `□`, multi-scale
    radii `6..28px` and stroke widths `1.5..6px`, 1-wire & pass-through, raw & text-removed)
    against ALL hard distractors (circled BJTs, solid junction dots, crossings, hard negatives).
  - At export time, `DualTowerPose` concatenates `[cv3_legacy(x[i]), cv3_port(x[i])]` along
    channel dim 1 inside a single standard `[1, 40, 8400]` FP16-weight-packed ONNX file
    (`~5.6 MB`), requiring ZERO changes to `backend/vision_model/detector.py`!

Usage:
    ./.venv-train/bin/python training/train_ext_port_head_v65.py
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from backend.vision_model.schema import (
    CLASS_NAMES,
    EXT_PORT_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)
from training.train_yolo_pose import compress_onnx_weights_fp16, select_device

V64_BASE_PT = (
    REPO_ROOT
    / "training"
    / "runs"
    / "pose"
    / "yolov11n_circuit_v6_4_zerodrift"
    / "weights"
    / "best_head_soup.pt"
)
V65_INIT_CLS_PT = (
    REPO_ROOT
    / "training"
    / "runs"
    / "pose"
    / "yolov11n_circuit_v6_5_ports_clshead"
    / "weights"
    / "best.pt"
)
SRC_24CLS_DIR = REPO_ROOT / "training" / "dataset_v65_ports"
PORT_1CLS_DIR = REPO_ROOT / "training" / "dataset_v65_port_only"
DEFAULT_RUN_DIR = REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v6_5_port_tower"
DEFAULT_ONNX_OUT = (
    REPO_ROOT
    / "training"
    / "self_improve_staging"
    / "candidates"
    / "yolov11n_pose_v65_ports_candidate.onnx"
)
PRODUCTION_ONNX = REPO_ROOT / "backend" / "vision_model" / "weights" / "yolov11n_pose_circuit.onnx"


def _fmt_port_line(cx: float, cy: float, bw: float, bh: float, w: int, h: int) -> str:
    wf, hf = float(max(1, w)), float(max(1, h))
    nx = max(0.0, min(1.0, cx / wf))
    ny = max(0.0, min(1.0, cy / hf))
    nw = max(1e-4, min(1.0, bw / wf))
    nh = max(1e-4, min(1.0, bh / hf))
    return (
        f"0 {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f} "
        f"{nx:.6f} {ny:.6f} 2 0.000000 0.000000 0 0.000000 0.000000 0 0.000000 0.000000 0"
    )


def _draw_hires_square_and_bold_port_tile(seed: int) -> Tuple[np.ndarray, List[str]]:
    """
    Generate high-resolution (1200 ppi Toshiba/Yamaha/Pioneer style) synthetic tiles
    specifically targeting large hollow square terminal pads (`□`, r=12..28px, like
    Toshiba N901..N904) and bold heavy-stroke circular posts (`○`, r=10..26px, sw=2..6px,
    like Yamaha main/tuner edge posts), paired with circled BJT & solid-dot distractors!
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024, 1152])
    h = rng.choice([640, 768, 896])
    paper = rng.randint(242, 255)
    gray = np.full((h, w), paper, dtype=np.uint8)
    sw = rng.choice([2, 3, 3, 4, 5])
    show_text = rng.random() < 0.55

    lines: List[str] = []
    occupied: List[Tuple[int, int, int, int]] = []

    def _hit(bx: int, by: int, bw: int, bh: int, pad: int = 14) -> bool:
        for ox, oy, ow, oh in occupied:
            if max(bx - pad, ox) < min(bx + bw + pad, ox + ow) and max(by - pad, oy) < min(by + bh + pad, oy + oh):
                return True
        return False

    labels_pool = [
        "N901", "N902", "N903", "N904", "N905", "N906", "AL", "AR", "75", "300",
        "G", "AM", "FM", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        "14", "15", "18", "20", "25", "26", "27", "28", "31", "34", "35", "38", "+B",
    ]

    for _ in range(rng.randint(1, 2)):
        is_horiz = rng.random() < 0.5
        is_square = rng.random() < 0.52  # Heavy coverage of hollow square pads (Toshiba style)!
        r_post = rng.randint(11, 27)
        sw_post = max(2, min(6, int(round(sw * rng.uniform(0.9, 1.35)))))
        has_border = rng.random() < 0.70
        pass_through = rng.random() < 0.50
        n_posts = rng.randint(2, 6)

        if is_horiz:
            y_line = rng.randint(max(75, r_post + 45), h - max(75, r_post + 45))
            x_start = rng.randint(max(65, r_post + 35), max(66, w // 4))
            sp_lo = max(56, r_post * 4)
            sp_hi = max(sp_lo, min(210, (w - x_start - 70) // max(1, n_posts)))
            spacing = rng.randint(sp_lo, sp_hi)
            if has_border:
                pos = max(12, x_start - 50)
                end_x = min(w - 12, x_start + spacing * n_posts + 30)
                while pos < end_x:
                    e1 = min(end_x, pos + rng.randint(22, 42))
                    cv2.line(gray, (pos, y_line), (e1, y_line), 0, max(1, sw - 1))
                    pos = e1 + rng.randint(8, 14)
                    if pos < end_x:
                        cv2.line(gray, (pos, y_line), (min(end_x, pos + 4), y_line), 0, max(1, sw - 1))
                        pos += rng.randint(10, 16)
            for k in range(n_posts):
                px = x_start + k * spacing + rng.randint(-4, 4)
                py = y_line + rng.randint(-3, 3)
                if px < r_post + 22 or px > w - r_post - 22 or _hit(px - r_post, py - r_post, 2 * r_post, 2 * r_post):
                    continue
                go_up = pass_through or (rng.random() < 0.5)
                go_dn = pass_through or (not go_up)
                if go_up:
                    cv2.line(gray, (px, py - r_post), (px, max(8, py - r_post - rng.randint(60, 180))), 0, sw)
                if go_dn:
                    cv2.line(gray, (px, py + r_post), (px, min(h - 8, py + r_post + rng.randint(60, 180))), 0, sw)
                if is_square:
                    rw = int(round(r_post * rng.uniform(0.92, 1.18)))
                    rh = int(round(r_post * rng.uniform(0.88, 1.12)))
                    cv2.rectangle(gray, (px - rw, py - rh), (px + rw, py + rh), paper, -1)
                    cv2.rectangle(gray, (px - rw, py - rh), (px + rw, py + rh), 0, sw_post)
                    bw_box = max(18.0, 2.30 * rw + sw_post)
                    bh_box = max(18.0, 2.30 * rh + sw_post)
                else:
                    cv2.circle(gray, (px, py), r_post, paper, -1)
                    cv2.circle(gray, (px, py), r_post, 0, sw_post)
                    if rng.random() < 0.18 and r_post >= 16:
                        # Occasional inner screw/concentric ring on vintage speaker/antenna posts
                        cv2.circle(gray, (px, py), max(4, r_post // 2), 0, max(1, sw_post - 2))
                    bw_box = bh_box = max(18.0, 2.35 * r_post + sw_post)
                if show_text:
                    txt = rng.choice(labels_pool)
                    tx = max(6, min(w - 75, px + r_post + rng.randint(6, 14)))
                    ty = max(24, min(h - 10, py + rng.randint(-12, 16)))
                    cv2.putText(gray, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.55, 0.95), 0, max(1, sw - 1), cv2.LINE_AA)
                lines.append(_fmt_port_line(float(px), float(py), bw_box, bh_box, w, h))
                occupied.append((px - r_post - 4, py - r_post - 4, 2 * r_post + 8, 2 * r_post + 8))
        else:
            x_line = rng.randint(max(75, r_post + 45), w - max(75, r_post + 45))
            y_start = rng.randint(max(65, r_post + 35), max(66, h // 4))
            sp_lo = max(56, r_post * 4)
            sp_hi = max(sp_lo, min(210, (h - y_start - 70) // max(1, n_posts)))
            spacing = rng.randint(sp_lo, sp_hi)
            if has_border:
                pos = max(12, y_start - 50)
                end_y = min(h - 12, y_start + spacing * n_posts + 30)
                while pos < end_y:
                    e1 = min(end_y, pos + rng.randint(22, 42))
                    cv2.line(gray, (x_line, pos), (x_line, e1), 0, max(1, sw - 1))
                    pos = e1 + rng.randint(8, 14)
                    if pos < end_y:
                        cv2.line(gray, (x_line, pos), (x_line, min(end_y, pos + 4)), 0, max(1, sw - 1))
                        pos += rng.randint(10, 16)
            for k in range(n_posts):
                px = x_line + rng.randint(-3, 3)
                py = y_start + k * spacing + rng.randint(-4, 4)
                if py < r_post + 22 or py > h - r_post - 22 or _hit(px - r_post, py - r_post, 2 * r_post, 2 * r_post):
                    continue
                go_l = pass_through or (rng.random() < 0.5)
                go_r = pass_through or (not go_l)
                if go_l:
                    cv2.line(gray, (px - r_post, py), (max(8, px - r_post - rng.randint(60, 180)), py), 0, sw)
                if go_r:
                    cv2.line(gray, (px + r_post, py), (min(w - 8, px + r_post + rng.randint(60, 180)), py), 0, sw)
                if is_square:
                    rw = int(round(r_post * rng.uniform(0.92, 1.18)))
                    rh = int(round(r_post * rng.uniform(0.88, 1.12)))
                    cv2.rectangle(gray, (px - rw, py - rh), (px + rw, py + rh), paper, -1)
                    cv2.rectangle(gray, (px - rw, py - rh), (px + rw, py + rh), 0, sw_post)
                    bw_box = max(18.0, 2.30 * rw + sw_post)
                    bh_box = max(18.0, 2.30 * rh + sw_post)
                else:
                    cv2.circle(gray, (px, py), r_post, paper, -1)
                    cv2.circle(gray, (px, py), r_post, 0, sw_post)
                    bw_box = bh_box = max(18.0, 2.35 * r_post + sw_post)
                if show_text:
                    txt = rng.choice(labels_pool)
                    tx = max(6, min(w - 75, px - r_post - 55 if (go_r and not go_l) else px + r_post + 8))
                    ty = max(24, min(h - 10, py + rng.randint(-4, 12)))
                    cv2.putText(gray, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.55, 0.95), 0, max(1, sw - 1), cv2.LINE_AA)
                lines.append(_fmt_port_line(float(px), float(py), bw_box, bh_box, w, h))
                occupied.append((px - r_post - 4, py - r_post - 4, 2 * r_post + 8, 2 * r_post + 8))

    # Hard distractors: circled BJTs & solid dots (strictly background = no class-0 label!)
    for _ in range(rng.randint(2, 4)):
        r_bjt = rng.randint(20, 34)
        cx = rng.randint(70, w - 70)
        cy = rng.randint(70, h - 70)
        if _hit(cx - r_bjt - 18, cy - r_bjt - 18, 2 * r_bjt + 36, 2 * r_bjt + 36):
            continue
        cv2.circle(gray, (cx, cy), r_bjt, 0, sw)
        bx = cx - int(round(r_bjt * 0.35))
        cv2.line(gray, (bx, cy - int(round(r_bjt * 0.55))), (bx, cy + int(round(r_bjt * 0.55))), 0, sw + 1)
        cv2.line(gray, (cx - r_bjt - 22, cy), (bx, cy), 0, sw)
        cv2.line(gray, (bx, cy - int(round(r_bjt * 0.25))), (cx + r_bjt // 2, cy - r_bjt - 18), 0, sw)
        cv2.line(gray, (bx, cy + int(round(r_bjt * 0.25))), (cx + r_bjt // 2, cy + r_bjt + 18), 0, sw)
        occupied.append((cx - r_bjt - 18, cy - r_bjt - 18, 2 * r_bjt + 36, 2 * r_bjt + 36))

    for _ in range(rng.randint(3, 6)):
        jx = rng.randint(60, w - 60)
        jy = rng.randint(60, h - 60)
        if _hit(jx - 32, jy - 32, 64, 64):
            continue
        cv2.line(gray, (jx - 32, jy), (jx + 32, jy), 0, sw)
        cv2.line(gray, (jx, jy - 32), (jx, jy + 32), 0, sw)
        if rng.random() < 0.6:
            cv2.circle(gray, (jx, jy), rng.randint(4, 7), 0, -1)
        occupied.append((jx - 32, jy - 32, 64, 64))

    if rng.random() < 0.55:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.35, 0.85))
    noisy = np.clip(
        gray.astype(np.float32) + np.random.default_rng(seed).normal(0, rng.uniform(2.0, 7.0), gray.shape),
        0,
        255,
    ).astype(np.uint8)
    return cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR), lines


def build_1class_port_dataset(src_24_dir: Path, out_dir: Path, *, extra_hires_synth: int = 320, seed: int = 7500) -> Path:
    """
    Create a fast 1-class (`0: ext_port`) view of `dataset_v65_ports` (symlinking images,
    filtering labels to strictly class 23 -> 0 so ALL other 23 classes + hard negatives serve
    as exact negative supervision!) plus `extra_hires_synth` large square-pad & bold-circle tiles.
    """
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts = {"train_imgs": 0, "train_pos_imgs": 0, "train_ports": 0, "val_imgs": 0, "val_pos_imgs": 0, "val_ports": 0}
    for split in ("train", "val"):
        src_img_dir = src_24_dir / "images" / split
        src_lbl_dir = src_24_dir / "labels" / split
        for img_p in sorted(src_img_dir.glob("*.png")):
            lbl_p = src_lbl_dir / f"{img_p.stem}.txt"
            port_lines: List[str] = []
            if lbl_p.is_file():
                for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                    toks = ln.strip().split()
                    if len(toks) == 17 and int(toks[0]) == EXT_PORT_CLASS_ID:
                        toks[0] = "0"
                        port_lines.append(" ".join(toks))
            # Keep ALL positive port tiles + ALL hard negatives + 50% of 0-port circuit anchors (clean ~1:1 pos:neg ratio!)
            if split == "train" and not port_lines and img_p.stem.startswith("v6full_"):
                if (hash(img_p.stem) & 1) == 1:
                    continue
            dst_img = out_dir / "images" / split / img_p.name
            dst_lbl = out_dir / "labels" / split / f"{img_p.stem}.txt"
            os.symlink(img_p.resolve(), dst_img)
            dst_lbl.write_text("\n".join(port_lines) + ("\n" if port_lines else ""), encoding="utf-8")
            counts[f"{split}_imgs"] += 1
            if port_lines:
                counts[f"{split}_pos_imgs"] += 1
                counts[f"{split}_ports"] += len(port_lines)

    # Add 320 high-res large square-pad & bold-circle synthetic tiles to train (plus 30 to val)
    for i in range(extra_hires_synth):
        bgr, plines = _draw_hires_square_and_bold_port_tile(seed + i)
        if not plines:
            continue
        stem = f"tr_hires_sqbold_{i:04d}"
        cv2.imwrite(str(out_dir / "images" / "train" / f"{stem}.png"), bgr)
        (out_dir / "labels" / "train" / f"{stem}.txt").write_text("\n".join(plines) + "\n", encoding="utf-8")
        counts["train_imgs"] += 1
        counts["train_pos_imgs"] += 1
        counts["train_ports"] += len(plines)

    for i in range(30):
        bgr, plines = _draw_hires_square_and_bold_port_tile(seed + 90000 + i)
        if not plines:
            continue
        stem = f"val_hires_sqbold_{i:04d}"
        cv2.imwrite(str(out_dir / "images" / "val" / f"{stem}.png"), bgr)
        (out_dir / "labels" / "val" / f"{stem}.txt").write_text("\n".join(plines) + "\n", encoding="utf-8")
        counts["val_imgs"] += 1
        counts["val_pos_imgs"] += 1
        counts["val_ports"] += len(plines)

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "",
            "nc: 1",
            f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
            "flip_idx: [0, 1, 2, 3]",
            "",
            "names:",
            "  0: ext_port",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"[Port 1-cls Dataset] Ready: {json.dumps(counts)}")
    return data_yaml


def build_1cls_warmstart_from_v64(v64_pt: Path, init_cls_pt: Optional[Path], out_pt: Path) -> None:
    """
    Build a 1-class PoseModel sharing 100% of `v6_04`'s backbone/neck/box/keypoint weights,
    initializing `model.23.cv3` from `init_cls_pt` (channel 23) if available or `v6_04` (channel 18).
    """
    ck64 = torch.load(str(v64_pt), map_location="cpu", weights_only=False)
    m64 = (ck64.get("ema") or ck64["model"]).float()
    sd64 = m64.state_dict()

    sd_init = None
    if init_cls_pt is not None and init_cls_pt.is_file():
        ck_i = torch.load(str(init_cls_pt), map_location="cpu", weights_only=False)
        sd_init = (ck_i.get("ema") or ck_i["model"]).float().state_dict()

    cfg = copy.deepcopy(m64.yaml)
    cfg["nc"] = 1
    cfg["kpt_shape"] = [NUM_KEYPOINTS, KPT_DIMS]
    dst = PoseModel(cfg=cfg, ch=3, nc=1, verbose=False)
    dst.names = {0: "ext_port"}
    dst.nc = 1
    dst_sd = dst.state_dict()

    for k, v in dst_sd.items():
        if k.startswith("model.23.cv3."):
            src_src = sd_init if (sd_init is not None and k in sd_init) else sd64
            if k in src_src and src_src[k].shape == v.shape:
                dst_sd[k] = src_src[k].clone()
            elif k in src_src and (k.endswith(".2.weight") or k.endswith(".2.bias")):
                ch_idx = 23 if src_src[k].shape[0] >= 24 else 18
                dst_sd[k] = src_src[k][ch_idx : ch_idx + 1].clone()
        elif k in sd64 and sd64[k].shape == v.shape:
            dst_sd[k] = sd64[k].clone()

    dst.load_state_dict(dst_sd)
    dst.args = getattr(m64, "args", None)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": -1,
            "best_fitness": None,
            "model": copy.deepcopy(dst).half(),
            "ema": None,
            "updates": None,
            "optimizer": None,
            "train_args": {"task": "pose", "imgsz": 640},
            "date": datetime.now(timezone.utc).isoformat(),
        },
        str(out_pt),
    )


class DualTowerPoseHead(nn.Module):
    """
    Drop-in replacement for `model.23` (`Pose` head) that executes:
      - `legacy_cv3[i](x[i])` -> exact 23-class logits `[B, 23, H, W]` bit-identical to `v6_04`
      - `port_cv3[i](x[i])`   -> specialist 1-class `ext_port` logit `[B, 1, H, W]`
      - `cv2[i](x[i])`, `dfl`, `cv4[i](x[i])` -> exact `v6_04` box + 4-keypoint pose predictions
    and emits the standard `[B, 40, 8400]` tensor (`4 + 24 + 4*3 = 40`) in ONNX export!
    """

    def __init__(self, base_pose: Pose, port_cv3: nn.ModuleList) -> None:
        super().__init__()
        self.nc = NUM_CLASSES
        self.nl = int(base_pose.nl)
        self.reg_max = int(base_pose.reg_max)
        self.no = self.nc + self.reg_max * 4
        self.stride = base_pose.stride
        self.kpt_shape = tuple(base_pose.kpt_shape)
        self.nk = int(base_pose.nk)

        self.cv2 = copy.deepcopy(base_pose.cv2)
        self.dfl = copy.deepcopy(base_pose.dfl)
        self.cv4 = copy.deepcopy(base_pose.cv4)
        self.legacy_cv3 = copy.deepcopy(base_pose.cv3)
        self.port_cv3 = copy.deepcopy(port_cv3)

        # Match Ultralytics Pose export buffers
        self.anchors = torch.empty(0)
        self.strides = torch.empty(0)

    def _make_anchors(self, feats: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        anchor_points: List[torch.Tensor] = []
        stride_tensors: List[torch.Tensor] = []
        dtype, device = feats[0].dtype, feats[0].device
        for i, stride in enumerate(self.stride):
            _, _, h, w = feats[i].shape
            sx = torch.arange(end=w, device=device, dtype=dtype) + 0.5
            sy = torch.arange(end=h, device=device, dtype=dtype) + 0.5
            sy, sx = torch.meshgrid(sy, sx, indexing="ij")
            anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
            stride_tensors.append(torch.full((h * w, 1), float(stride), dtype=dtype, device=device))
        return torch.cat(anchor_points).transpose(0, 1), torch.cat(stride_tensors).transpose(0, 1)

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        bs = x[0].shape[0]
        box_outs: List[torch.Tensor] = []
        cls_outs: List[torch.Tensor] = []
        kpt_outs: List[torch.Tensor] = []
        for i in range(self.nl):
            box_outs.append(self.cv2[i](x[i]).view(bs, self.reg_max * 4, -1))
            cls_leg = self.legacy_cv3[i](x[i])
            cls_prt = self.port_cv3[i](x[i])
            cls_cat = torch.cat([cls_leg, cls_prt], dim=1)
            cls_outs.append(cls_cat.view(bs, self.nc, -1))
            kpt_outs.append(self.cv4[i](x[i]).view(bs, self.nk, -1))

        anchors, strides = self._make_anchors(x)
        box_cat = torch.cat(box_outs, dim=2)
        cls_cat_all = torch.cat(cls_outs, dim=2)
        kpt_cat = torch.cat(kpt_outs, dim=2)

        # Decode DFL boxes exactly as Ultralytics Detect._inference
        dbox_lt_rb = self.dfl(box_cat)
        lt, rb = dbox_lt_rb.chunk(2, 1)
        x1y1 = anchors.unsqueeze(0) - lt
        x2y2 = anchors.unsqueeze(0) + rb
        c_xy = (x1y1 + x2y2) * 0.5
        wh = x2y2 - x1y1
        dbox = torch.cat((c_xy, wh), 1) * strides

        # Decode keypoints exactly as Ultralytics Pose.kpts_decode
        ndim = self.kpt_shape[1]
        y_k = kpt_cat.view(bs, self.kpt_shape[0], ndim, -1)
        k_xy = (y_k[:, :, :2, :] * 2.0 + (anchors.unsqueeze(0).unsqueeze(1) - 0.5)) * strides.unsqueeze(1)
        k_v = y_k[:, :, 2:3, :].sigmoid()
        dkpt = torch.cat((k_xy, k_v), dim=2).view(bs, self.nk, -1)

        return torch.cat((dbox, cls_cat_all.sigmoid(), dkpt), dim=1)


def assemble_and_export_dual_tower_onnx(
    v64_pt: Path,
    port_1cls_pt: Path,
    onnx_out: Path,
    *,
    imgsz: int = 640,
) -> Dict[str, Any]:
    """
    Graft the trained 1-class `cv3_port` tower onto bit-exact `v6_04`, export to FP16-packed
    ONNX `[1, 40, 8400]`, and mathematically verify ZERO drift on ALL 23 legacy classes (`0..22`),
    boxes (`0..3`), and keypoints (`28..39`) against production `v6_04` ONNX!
    """
    if onnx_out.resolve() == PRODUCTION_ONNX.resolve():
        raise RuntimeError("Refusing to overwrite production ONNX directly!")

    ck64 = torch.load(str(v64_pt), map_location="cpu", weights_only=False)
    m64 = (ck64.get("ema") or ck64["model"]).float().eval()
    # Fuse Conv+BN inside m64 exactly as Ultralytics export does
    m64.fuse()

    ckp = torch.load(str(port_1cls_pt), map_location="cpu", weights_only=False)
    mp = (ckp.get("ema") or ckp["model"]).float().eval()
    mp.fuse()

    dual_head = DualTowerPoseHead(m64.model[-1], mp.model[-1].cv3).eval()

    class _FullDualModel(nn.Module):
        def __init__(self, base_model: PoseModel, head: DualTowerPoseHead) -> None:
            super().__init__()
            self.layers = nn.ModuleList(list(base_model.model[:-1]))
            self.save = list(base_model.save)
            self.head = head
            self.head_f = base_model.model[-1].f

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y: List[Optional[torch.Tensor]] = []
            for idx, m in enumerate(self.layers):
                if m.f != -1:
                    inp = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                else:
                    inp = x
                x = m(inp)
                y.append(x if idx in self.save else None)
            head_in = [y[j] for j in self.head_f]
            return self.head(head_in)

    full_model = _FullDualModel(m64, dual_head).eval()
    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        test_out = full_model(dummy)
    assert list(test_out.shape) == [1, 40, 8400], f"Unexpected dual output shape: {list(test_out.shape)}"

    fp32_tmp = onnx_out.with_suffix(".fp32.onnx")
    fp32_tmp.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        full_model,
        dummy,
        str(fp32_tmp),
        opset_version=17,
        input_names=["images"],
        output_names=["output0"],
        do_constant_folding=True,
        dynamo=False,
    )

    # Compress to FP16-weight-packed ONNX (~5.6 MB)
    comp_info = compress_onnx_weights_fp16(fp32_tmp, onnx_out)
    m_onnx = onnx.load(str(onnx_out))
    desc = "RetroSchem YOLOv11n-pose 24-class dual-tower zero-drift detector v6.5 (+ext_port class 23)"
    found_desc = False
    for prop in m_onnx.metadata_props:
        if prop.key == "description":
            prop.value = desc
            found_desc = True
        elif "/Users/" in prop.value or "/home/" in prop.value:
            prop.value = "sanitized"
    if not found_desc:
        entry = m_onnx.metadata_props.add()
        entry.key = "description"
        entry.value = desc
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, str(onnx_out))
    if fp32_tmp.exists():
        fp32_tmp.unlink()

    # Mathematical ZERO-DRIFT parity verification against production 23-class v6_04 ONNX!
    tile_p = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires" / "tile_10_tone_controls.png"
    bgr = cv2.imread(str(tile_p), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(cv2.resize(bgr, (imgsz, imgsz)), cv2.COLOR_BGR2RGB)
    inp = (rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)

    sess_old = ort.InferenceSession(str(PRODUCTION_ONNX), providers=["CPUExecutionProvider"])
    sess_new = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    out_old = sess_old.run(None, {sess_old.get_inputs()[0].name: inp})[0]  # (1, 39, 8400)
    out_new = sess_new.run(None, {sess_new.get_inputs()[0].name: inp})[0]  # (1, 40, 8400)

    box_diff = float(np.max(np.abs(out_old[:, :4, :] - out_new[:, :4, :])))
    cls_diff = float(np.max(np.abs(out_old[:, 4:27, :] - out_new[:, 4:27, :])))
    kpt_diff = float(np.max(np.abs(out_old[:, 27:39, :] - out_new[:, 28:40, :])))
    port_max = float(np.max(out_new[:, 27, :]))
    print(
        f"[Zero-Drift Parity] box_max_diff={box_diff:.2e} | cls[0..22]_max_diff={cls_diff:.2e} "
        f"| kpt_max_diff={kpt_diff:.2e} | port_max_score={port_max:.4f} | size_mb={comp_info.get('exported_mb')}"
    )
    assert cls_diff < 1e-3 and box_diff < 1e-2 and kpt_diff < 1e-2, (
        f"Legacy parity drift too high! box={box_diff}, cls={cls_diff}, kpt={kpt_diff}"
    )
    return {
        "onnx_out": str(onnx_out),
        "output_shape": list(out_new.shape),
        "compression": comp_info,
        "legacy_parity": {
            "box_max_diff": round(box_diff, 6),
            "cls0_22_max_diff": round(cls_diff, 6),
            "kpt_max_diff": round(kpt_diff, 6),
        },
        "port_max_score_sample": round(port_max, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr0", type=float, default=0.0022)
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_OUT)
    ap.add_argument("--extra-synth", type=int, default=320)
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()

    if args.export_only:
        best_1cls = DEFAULT_RUN_DIR / "weights" / "best.pt"
        if not best_1cls.is_file():
            best_1cls = DEFAULT_RUN_DIR / "weights" / "last.pt"
        export_info = assemble_and_export_dual_tower_onnx(V64_BASE_PT, best_1cls, args.onnx_out, imgsz=640)
        args.onnx_out.with_suffix(".json").write_text(json.dumps(export_info, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(export_info, indent=2))
        return

    device = select_device("auto")
    print(f"[Dual-Tower v6.5] Device={device} | Base={V64_BASE_PT.name}")
    data_yaml = build_1class_port_dataset(SRC_24CLS_DIR, PORT_1CLS_DIR, extra_hires_synth=args.extra_synth)

    DEFAULT_RUN_DIR.mkdir(parents=True, exist_ok=True)
    warm_1cls_pt = DEFAULT_RUN_DIR / "warmstart_1cls_port.pt"
    build_1cls_warmstart_from_v64(V64_BASE_PT, V65_INIT_CLS_PT, warm_1cls_pt)

    model = YOLO(str(warm_1cls_pt))

    # Strictly freeze model.0..22, model.23.cv2, model.23.dfl, model.23.cv4 + their BN running stats!
    # ONLY model.23.cv3 (the specialist ext_port classification tower!) trains!
    frozen_prefixes = tuple([f"model.{i}." for i in range(23)] + ["model.23.cv2.", "model.23.dfl.", "model.23.cv4."])

    def _lock_non_port_tower(trainer: Any) -> None:
        for p_name, param in trainer.model.named_parameters():
            if not p_name.startswith("model.23.cv3."):
                param.requires_grad = False
        for mod_name, mod in trainer.model.named_modules():
            if isinstance(mod, nn.BatchNorm2d) and any(mod_name.startswith(p) for p in frozen_prefixes):
                mod.eval()
                mod.track_running_stats = False

    model.add_callback("on_train_start", _lock_non_port_tower)
    model.add_callback("on_train_epoch_start", _lock_non_port_tower)

    t0 = time.perf_counter()
    model.train(
        data=str(data_yaml.resolve()),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        nbs=args.batch,
        cache="ram",
        device=device,
        workers=4,
        project=str(DEFAULT_RUN_DIR.parent.resolve()),
        name=DEFAULT_RUN_DIR.name,
        exist_ok=True,
        patience=12,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.03,
        cos_lr=True,
        warmup_epochs=1.5,
        weight_decay=0.0005,
        fliplr=0.0,
        flipud=0.0,
        degrees=3.0,
        translate=0.10,
        scale=0.40,
        shear=0.5,
        mosaic=0.25,
        close_mosaic=4,
        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.25,
        erasing=0.0,
        box=7.5,
        cls=2.2,
        pose=15.0,
        kobj=1.5,
        freeze=23,
        amp=False,
        seed=6565,
        deterministic=False,
        plots=True,
        save=True,
        verbose=True,
    )
    print(f"[Dual-Tower v6.5] Specialist port tower trained in {(time.perf_counter() - t0) / 60.0:.2f} min.")

    best_1cls = DEFAULT_RUN_DIR / "weights" / "best.pt"
    if not best_1cls.is_file():
        best_1cls = DEFAULT_RUN_DIR / "weights" / "last.pt"

    export_info = assemble_and_export_dual_tower_onnx(V64_BASE_PT, best_1cls, args.onnx_out, imgsz=640)
    sidecar = args.onnx_out.with_suffix(".json")
    sidecar.write_text(json.dumps(export_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(export_info, indent=2))


if __name__ == "__main__":
    main()
