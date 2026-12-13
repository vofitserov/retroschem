#!/usr/bin/env python3
"""
Assemble the winning YOLOv11n-pose v5 weight-space Model Soup (Wortsman et al., ICML 2022)
from v5 checkpoints fine-tuned from v4_final and export FP16-packed ONNX with sanitized metadata.

Winning v5 recipe (0.82 * v5e + 0.10 * v5b + 0.08 * v4_final):
  - v5e: multi-brand (Toshiba SA-725 + Pioneer SX-550 + Yamaha CR-620) + partial_board external
         edge pins/dashed enclosures + unlabeled SPST toggle switches + compact 2-bar iron-core
         inductors + low-res JPEG-blurred JIS scenes (fine-tuned directly from v5b) -> 6/6 Toshiba
         pink ICs, 0 hard-neg FPs, BuckRegulator 10mH iron-core inductor with 0 switch FPs.
  - v5b: same-basin multi-brand + boosted Yamaha PNP anchor (9/9 Yamaha PNPs, Toshiba F1=0.980).
  - v4_final: vintage schematic & Pioneer/Yamaha stabilizer anchor (28/28 SX-550 parts).

Usage:
    ./.venv-train/bin/python training/make_v5_soup.py \
        --out-pt training/runs/pose/yolov11n_circuit_v5_final/best.pt \
        --out-onnx training/runs/pose/yolov11n_circuit_v5_final/yolov11n_pose_circuit_v5.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.make_v4_soup import build_model_soup, parse_weighted_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Build YOLOv11n-pose v5 Model Soup and export FP16 ONNX.")
    parser.add_argument(
        "--ckpt",
        action="append",
        type=parse_weighted_checkpoint,
        default=None,
        help="Weighted checkpoint spec PATH=WEIGHT (repeatable). Defaults to winning v5 recipe (0.82*v5e + 0.10*v5b + 0.08*v4_final).",
    )
    parser.add_argument(
        "--out-pt",
        type=Path,
        default=REPO_ROOT / "training/runs/pose/yolov11n_circuit_v5_final/best.pt",
    )
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=REPO_ROOT / "training/runs/pose/yolov11n_circuit_v5_final/yolov11n_pose_circuit_v5.onnx",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    ckpts = args.ckpt or [
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v5e/weights/best.pt", 0.82),
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v5b/weights/best.pt", 0.10),
        (REPO_ROOT / "training/runs/pose/yolov11n_circuit_v4_final/best.pt", 0.08),
    ]
    build_model_soup(ckpts, args.out_pt, args.out_onnx, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
