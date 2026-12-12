#!/usr/bin/env python3
"""
Assemble a weight-space Model Soup (Wortsman et al., ICML 2022) from v4 YOLOv11n-pose
checkpoints fine-tuned from the same v3b initialization, and export FP16-packed ONNX.

Default winning v4 recipe (0.74 * v4d + 0.14 * v4e + 0.12 * v4f):
  - v4d: balanced Yamaha + Pioneer fine-tune (10 ep, lr0=3.2e-4) -> 8/8 Yamaha ICs, 9/9 core semis, ant=2
  - v4e: classic_gif 2-bar iron-core inductor + legend hard-neg fine-tune (10 ep, lr0=3.2e-4) -> gnd F1=0.971
  - v4f: low-LR Pioneer-preserving fine-tune (9 ep, lr0=2.4e-4) -> Pioneer 12T 0.982 CF1, 28/28 SX-550 parts

Usage:
    ./.venv-train/bin/python training/make_v4_soup.py \
        --out-pt training/runs/pose/yolov11n_circuit_v4_final/best.pt \
        --out-onnx training/runs/pose/yolov11n_circuit_v4_final/yolov11n_pose_circuit_v4.onnx
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import List, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.train_yolo_pose import export_model


def parse_weighted_checkpoint(spec: str) -> Tuple[Path, float]:
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"Expected PATH=WEIGHT, got {spec!r}")
    path_str, weight_str = spec.rsplit("=", 1)
    p = Path(path_str)
    if not p.is_absolute():
        p = REPO_ROOT / p
    if not p.is_file():
        raise argparse.ArgumentTypeError(f"Checkpoint not found: {p}")
    w = float(weight_str)
    if w <= 0.0:
        raise argparse.ArgumentTypeError(f"Weight must be > 0, got {w}")
    return p, w


def build_model_soup(
    weighted_ckpts: List[Tuple[Path, float]],
    out_pt: Path,
    out_onnx: Path,
    imgsz: int = 640,
) -> None:
    total_w = sum(w for _, w in weighted_ckpts)
    normed = [(p, w / total_w) for p, w in weighted_ckpts]

    loaded = []
    for p, w in normed:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = (ckpt.get("ema") or ckpt["model"]).float().state_dict()
        loaded.append((ckpt, sd, w, p))

    base_ckpt, base_sd, _, _ = loaded[0]
    soup_ckpt = copy.deepcopy(base_ckpt)
    soup_sd = {}
    for k, v in base_sd.items():
        if v.is_floating_point():
            acc = torch.zeros_like(v, dtype=torch.float32)
            for _, sd, w, _ in loaded:
                acc += float(w) * sd[k].float()
            soup_sd[k] = acc.to(v.dtype)
        else:
            soup_sd[k] = v.clone()

    if soup_ckpt.get("ema") is not None:
        soup_ckpt["ema"].float().load_state_dict(soup_sd)
        soup_ckpt["ema"].half()
    soup_ckpt["model"].float().load_state_dict(soup_sd)
    soup_ckpt["model"].half()

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, out_pt)
    print(f"[Soup] Saved blended checkpoint to {out_pt}")
    for _, _, w, p in loaded:
        print(f"  - {w:.4f} * {p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p}")

    export_model(out_pt, out_onnx, imgsz=imgsz, precision="fp16_weights")
    fp32_sidecar = out_pt.with_suffix(".onnx")
    if fp32_sidecar.exists() and fp32_sidecar.resolve() != out_onnx.resolve():
        fp32_sidecar.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a YOLOv11n-pose v4 Model Soup and export FP16 ONNX.")
    parser.add_argument(
        "--ckpt",
        action="append",
        type=parse_weighted_checkpoint,
        default=None,
        help="Weighted checkpoint spec PATH=WEIGHT (repeatable). Defaults to winning v4 recipe (0.74*v4d + 0.14*v4e + 0.12*v4f).",
    )
    parser.add_argument(
        "--out-pt",
        type=Path,
        default=REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4_final/best.pt",
    )
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4_final/yolov11n_pose_circuit_v4.onnx",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    ckpts = args.ckpt or [
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4d/weights/best.pt", 0.74),
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4e/weights/best.pt", 0.14),
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4f/weights/best.pt", 0.12),
    ]
    out_pt = args.out_pt if args.out_pt.is_absolute() else REPO_ROOT / args.out_pt
    out_onnx = args.out_onnx if args.out_onnx.is_absolute() else REPO_ROOT / args.out_onnx
    build_model_soup(ckpts, out_pt, out_onnx, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
