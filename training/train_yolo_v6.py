#!/usr/bin/env python3
"""
Train the 23-class backward-compatible YOLOv11n-pose v6 candidate model on Apple
Silicon MPS (`.venv-train/bin/python`) and export a lightweight (~5.5-5.9 MB)
FP16-weight-packed ONNX candidate to:
    `training/self_improve_staging/candidates/yolov11n_pose_v6_candidate.onnx`
with `output0` shape `[1, 39, 8400]` (`4 + 23 + 4*3 = 39` channels).

Key feature — Surgical 20 -> 23 Classification-Head Warm-Start:
  When starting from the winning 20-class v5 checkpoint (`yolov11n_circuit_v5_final/best.pt`),
  copies 100% of backbone, neck, box-regression, DFL, and 4-keypoint pose weights (535/535
  tensors) AND preserves channels `0..19` (`res`..`crossing`) verbatim in all 3 detection-head
  classification layers (`model.23.cv3.{0,1,2}.2`), while warm-initializing the 3 new channels:
    - `20: varres`   <- `0: res` (+ tiny noise, bias - 0.5)
    - `21: varcap`   <- `1: cap` (+ tiny noise, bias - 0.5)
    - `22: cap_plus` <- `19: crossing` (+ tiny noise, bias - 0.5)

SAFETY INVARIANT:
  Never overwrites `backend/vision_model/weights/yolov11n_pose_circuit.onnx` directly —
  candidate promotion is strictly gated by `backend.self_improve.model_registry`.

Usage:
    ./.venv-train/bin/python training/train_yolo_v6.py
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel

from backend.vision_model.schema import CLASS_NAMES, KPT_DIMS, NUM_CLASSES, NUM_KEYPOINTS
from training.train_yolo_pose import (
    compress_onnx_weights_fp16,
    extract_metrics,
    select_device,
    verify_onnx_export,
)

DEFAULT_DATA_YAML = REPO_ROOT / "training" / "dataset_v6" / "data.yaml"
DEFAULT_PROJECT_DIR = REPO_ROOT / "training" / "runs" / "pose"
DEFAULT_CANDIDATE_ONNX = (
    REPO_ROOT
    / "training"
    / "self_improve_staging"
    / "candidates"
    / "yolov11n_pose_v6_candidate.onnx"
)
PRODUCTION_WEIGHTS_PATH = (
    REPO_ROOT / "backend" / "vision_model" / "weights" / "yolov11n_pose_circuit.onnx"
)

_DEFAULT_V5_CANDIDATES: Tuple[Path, ...] = (
    REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v6_4_zerodrift" / "weights" / "best_head_soup.pt",
    REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v5_final" / "best.pt",
    REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v5e" / "weights" / "best.pt",
    REPO_ROOT / "training" / "runs" / "pose" / "yolov11n_circuit_v5b" / "weights" / "best.pt",
    REPO_ROOT / "training" / "yolo11n-pose.pt",
)


def resolve_default_base_weights() -> Path:
    for p in _DEFAULT_V5_CANDIDATES:
        if p.is_file():
            return p
    return REPO_ROOT / "training" / "yolo11n-pose.pt"


def build_warmstart_23cls_checkpoint(
    base_weights: Path,
    out_pt: Path,
    *,
    seed: int = 42,
    new_cls_bias_offset: float = -0.45,
) -> Dict[str, Any]:
    """
    Build a 23-class PoseModel checkpoint from a 20-class v5 checkpoint (preserving
    all 535 shared tensors + all 20 original class channels verbatim!) or pass through
    if `base_weights` is already 23-class.
    """
    if not base_weights.is_file():
        raise FileNotFoundError(f"Base weights not found: {base_weights}")

    ckpt = torch.load(str(base_weights), map_location="cpu", weights_only=False)
    src_m = ckpt.get("ema") or ckpt.get("model")
    if src_m is None:
        raise ValueError(f"Checkpoint {base_weights} has neither 'ema' nor 'model'")
    src_m = src_m.float()
    src_nc = int(getattr(src_m, "nc", 0) or 0)

    if src_nc == NUM_CLASSES:
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_weights, out_pt)
        return {
            "mode": f"direct_{NUM_CLASSES}cls",
            "source": str(base_weights),
            "out_pt": str(out_pt),
            "src_nc": src_nc,
            "dst_nc": NUM_CLASSES,
        }

    if src_nc not in (20, 23):
        # Generic Ultralytics fallback (e.g. COCO 1-class yolo11n-pose.pt)
        out_pt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_weights, out_pt)
        return {
            "mode": "ultralytics_pretrained_fallback",
            "source": str(base_weights),
            "out_pt": str(out_pt),
            "src_nc": src_nc,
            "dst_nc": NUM_CLASSES,
        }

    # Exact surgical src_nc (20 or 23) -> NUM_CLASSES (24) expansion
    torch.manual_seed(seed)
    cfg = copy.deepcopy(src_m.yaml)
    cfg["nc"] = NUM_CLASSES
    cfg["kpt_shape"] = [NUM_KEYPOINTS, KPT_DIMS]
    dst_m = PoseModel(cfg=cfg, ch=3, nc=NUM_CLASSES, verbose=False)
    dst_m.names = {i: name for i, name in enumerate(CLASS_NAMES)}
    dst_m.nc = NUM_CLASSES

    src_sd = src_m.state_dict()
    dst_sd = dst_m.state_dict()

    matched = 0
    expanded = 0
    skipped: List[str] = []

    # Warm-init map: new class -> closest parent class in 0..(src_nc-1)
    warm_parent = {
        20: 0,   # varres   <- res
        21: 1,   # varcap   <- cap
        22: 19,  # cap_plus <- crossing
        23: 18,  # ext_port <- junction (compact 1-pin center terminal marker)
    }

    for k, v in dst_sd.items():
        if k in src_sd and src_sd[k].shape == v.shape:
            dst_sd[k] = src_sd[k].clone()
            matched += 1
        elif (
            k in src_sd
            and ".cv3." in k
            and src_sd[k].shape[0] == src_nc
            and v.shape[0] == NUM_CLASSES
            and src_sd[k].shape[1:] == v.shape[1:]
        ):
            new_t = v.clone()
            new_t[:src_nc] = src_sd[k]
            for new_c in range(src_nc, NUM_CLASSES):
                old_c = warm_parent.get(new_c, 18)
                if new_t.ndim == 1:
                    # Slightly lower initial bias so new classes fire cleanly only on real cues
                    new_t[new_c] = src_sd[k][old_c] + float(new_cls_bias_offset)
                else:
                    std = float(src_sd[k][old_c].std().item())
                    noise = 0.015 * max(std, 1e-4) * torch.randn_like(src_sd[k][old_c])
                    new_t[new_c] = src_sd[k][old_c] + noise
            dst_sd[k] = new_t
            expanded += 1
        else:
            skipped.append(k)

    dst_m.load_state_dict(dst_sd)
    dst_m.args = getattr(src_m, "args", None)

    # Verify forward shape is strictly [1, 39, 8400] before saving
    dst_m.eval()
    with torch.no_grad():
        dummy_out = dst_m(torch.zeros(1, 3, 640, 640))
    out_shape = list(dummy_out[0].shape)
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if out_shape[1] != expected_c:
        raise RuntimeError(f"Expected expanded head output channels {expected_c}, got {out_shape}")

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    save_ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": copy.deepcopy(dst_m).half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {"task": "pose", "imgsz": 640},
        "date": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(save_ckpt, str(out_pt))
    return {
        "mode": f"surgical_{src_nc}_to_{NUM_CLASSES}_warmstart",
        "source": str(base_weights),
        "out_pt": str(out_pt),
        "src_nc": src_nc,
        "dst_nc": NUM_CLASSES,
        "matched_tensors": matched,
        "expanded_tensors": expanded,
        "skipped_tensors": skipped,
        "verified_output_shape": out_shape,
    }


def export_candidate_onnx_v6(
    best_pt: Path,
    onnx_out: Path,
    *,
    imgsz: int = 640,
    precision: str = "fp16_weights",
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export 23-class best.pt to opset=17 ONNX `[1, 39, 8400]` with sanitized metadata."""
    if onnx_out.resolve() == PRODUCTION_WEIGHTS_PATH.resolve():
        raise RuntimeError(
            "Refusing to overwrite production weights directly! Export to candidate staging "
            "and promote via backend.self_improve.model_registry."
        )

    print(f"\n[Export v6] Loading checkpoint: {best_pt}")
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
    onnx_out.parent.mkdir(parents=True, exist_ok=True)

    if precision == "fp16_weights":
        compress_info = compress_onnx_weights_fp16(fp32_exported, onnx_out)
    elif precision == "fp32":
        shutil.copy2(fp32_exported, onnx_out)
        sz = onnx_out.stat().st_size / (1024 * 1024)
        compress_info = {"fp32_mb": round(sz, 3), "exported_mb": round(sz, 3)}
    else:
        raise ValueError(f"Unsupported precision mode: {precision}")

    # Update description metadata to current NUM_CLASSES
    m_onnx = onnx.load(str(onnx_out))
    desc = f"RetroSchem YOLOv11n-pose {NUM_CLASSES}-class circuit symbol, varres/varcap, cap_plus, ext_port, junction & crossing detector v6"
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

    verify_info = verify_onnx_export(
        fp32_exported,
        onnx_out,
        imgsz=imgsz,
        sample_image=sample_image,
    )
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if verify_info["output_shape"] != [1, expected_c, 8400] and imgsz == 640:
        raise RuntimeError(
            f"Unexpected v6 ONNX output shape {verify_info['output_shape']}, expected [1, {expected_c}, 8400]"
        )

    return {
        "best_pt": str(best_pt),
        "onnx_out": str(onnx_out),
        "precision": precision,
        "compression": compress_info,
        "verification": verify_info,
    }


def build_channel_aware_v5_v6_soup(
    v5_weights: Path,
    v6_weights: Path,
    out_pt: Path,
    out_onnx: Path,
    *,
    alpha: float = 0.0,
    box_alpha: Optional[float] = 0.0,
    kpt_alpha: Optional[float] = 0.30,
    p3_alpha: float = 1.00,
    p4_alpha: float = 0.22,
    p5_alpha: float = 0.10,
    cls_head_p3_alpha: float = 1.00,
    cls_head_p4_alpha: float = 0.22,
    cls_head_p4_res_alpha: float = 0.65,
    cls_head_p5_alpha: float = 0.10,
    cls_head_alpha: Optional[float] = None,
    preserve_nc: int = 20,
    imgsz: int = 640,
    precision: str = "fp16_weights",
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Assemble a scale- and channel-aware weight-space Model Soup (Wortsman et al., ICML 2022)
    between the 20-class `v5` anchor and a same-basin 23-class `v6` checkpoint:
      - Backbone/neck tensors (`model.0..22`): `alpha * v6 + (1 - alpha) * v5`
        (for `freeze=23` head-trained checkpoints, `v6 == v5` identically on `model.0..22`).
      - Box regression (`model.23.cv2`): `box_alpha * v6 + (1 - box_alpha) * v5`
        (preserves `v5`'s tight pixel bounding boxes for OCR/vertical labels).
      - Keypoints (`model.23.cv4`): `kpt_alpha * v6 + (1 - kpt_alpha) * v5`
        (preserves `v5` pin accuracy while learning the 3rd wiper pin `W` on `varres`).
      - Classification branches (`model.23.cv3.{0,1,2}`):
        - P3 (`cv3.0`, small symbols: `cap_plus`, `varcap`, `varres`): `p3_alpha`
        - P4 (`cv3.1`, medium symbols + low-res `opamp`): `p4_alpha`
        - P5 (`cv3.2`, large ICs & transformers): `p5_alpha`
      - Final classification output conv (`model.23.cv3.*.2`):
        - Channels `0..19` anchored toward `v5` per-scale (preserving low-res `opamp`, `IC102`, etc.)
        - Channels `20..22` (`varres`, `varcap`, `cap_plus`): **100% pure `v6`**!
    """
    if not v5_weights.is_file():
        raise FileNotFoundError(f"v5 anchor weights not found: {v5_weights}")
    if not v6_weights.is_file():
        raise FileNotFoundError(f"v6 weights not found: {v6_weights}")

    ck5 = torch.load(str(v5_weights), map_location="cpu", weights_only=False)
    ck6 = torch.load(str(v6_weights), map_location="cpu", weights_only=False)
    m5 = (ck5.get("ema") or ck5["model"]).float()
    m6 = (ck6.get("ema") or ck6["model"]).float()
    sd5 = m5.state_dict()
    sd6 = m6.state_dict()

    a_base = float(alpha)
    a_box = a_base if box_alpha is None else float(box_alpha)
    a_kpt = a_base if kpt_alpha is None else float(kpt_alpha)
    a_p3 = float(p3_alpha)
    a_p4 = float(p4_alpha)
    a_p5 = float(p5_alpha)
    a_c3 = float(cls_head_p3_alpha if cls_head_alpha is None else cls_head_alpha)
    a_c4 = float(cls_head_p4_alpha if cls_head_alpha is None else cls_head_alpha)
    a_c4_res = float(cls_head_p4_res_alpha)
    a_c5 = float(cls_head_p5_alpha if cls_head_alpha is None else cls_head_alpha)

    soup_sd: Dict[str, torch.Tensor] = {}
    blended_shared = 0
    blended_cls_20 = 0

    for k, v6 in sd6.items():
        if k not in sd5 or not v6.is_floating_point():
            soup_sd[k] = v6.clone()
            continue
        v5 = sd5[k]
        p_nc = min(int(preserve_nc), int(v5.shape[0]), int(v6.shape[0]))
        is_cls_final = (
            k.startswith("model.23.cv3.")
            and (k.endswith(".2.weight") or k.endswith(".2.bias"))
            and v5.shape[0] in (20, 23, 24, NUM_CLASSES)
            and v6.shape[0] == NUM_CLASSES
            and v5.shape[1:] == v6.shape[1:]
        )
        if is_cls_final:
            t = v6.float().clone()
            v5_p = v5[:p_nc].float()
            if k.startswith("model.23.cv3.0."):
                t[:p_nc] = a_c3 * v6[:p_nc].float() + (1.0 - a_c3) * v5_p
            elif k.startswith("model.23.cv3.1."):
                t[:p_nc] = a_c4 * v6[:p_nc].float() + (1.0 - a_c4) * v5_p
                if p_nc > 0 and a_c4_res != a_c4:
                    t[0] = a_c4_res * v6[0].float() + (1.0 - a_c4_res) * v5_p[0]
            else:
                t[:p_nc] = a_c5 * v6[:p_nc].float() + (1.0 - a_c5) * v5_p
            # Keep new classes [p_nc..NUM_CLASSES-1] 100% pure trained v6!
            soup_sd[k] = t.to(v6.dtype)
            blended_cls_20 += 1
        elif v5.shape == v6.shape:
            if k.startswith("model.23.cv2."):
                w6 = a_box
            elif k.startswith("model.23.cv4."):
                w6 = a_kpt
            elif k.startswith("model.23.cv3.0."):
                w6 = a_p3
            elif k.startswith("model.23.cv3.1."):
                w6 = a_p4
            elif k.startswith("model.23.cv3.2."):
                w6 = a_p5
            else:
                w6 = a_base
            soup_sd[k] = (w6 * v6.float() + (1.0 - w6) * v5.float()).to(v6.dtype)
            blended_shared += 1
        else:
            soup_sd[k] = v6.clone()

    soup_ckpt = copy.deepcopy(ck6)
    soup_ckpt["model"].float().load_state_dict(soup_sd)
    soup_ckpt["model"].half()
    if soup_ckpt.get("ema") is not None:
        soup_ckpt["ema"].float().load_state_dict(soup_sd)
        soup_ckpt["ema"].half()

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, str(out_pt))
    export_report = export_candidate_onnx_v6(
        out_pt,
        out_onnx,
        imgsz=imgsz,
        precision=precision,
        sample_image=sample_image,
    )
    return {
        "mode": "scale_and_channel_aware_v5_v6_soup",
        "v5_weights": str(v5_weights),
        "v6_weights": str(v6_weights),
        "alpha": a_base,
        "box_alpha": a_box,
        "kpt_alpha": a_kpt,
        "p3_alpha": a_p3,
        "p4_alpha": a_p4,
        "p5_alpha": a_p5,
        "cls_head_p3_alpha": a_c3,
        "cls_head_p4_alpha": a_c4,
        "cls_head_p4_res_alpha": a_c4_res,
        "cls_head_p5_alpha": a_c5,
        "new_classes_v6_weight": 1.0,
        "blended_shared_tensors": blended_shared,
        "blended_cls20_tensors": blended_cls_20,
        "out_pt": str(out_pt),
        "export": export_report,
    }


def build_backbone_identical_neck_head_soup(
    v5_weights: Path,
    neckhead_weights: Path,
    headfreeze_weights: Path,
    out_pt: Path,
    *,
    neckhead_weight: float = 0.30,
    headfreeze_weight: float = 0.70,
    p5_v6_scale: float = 1.0,
    box_source: str = "headfreeze",
    kpt_source: str = "headfreeze",
) -> Dict[str, Any]:
    """
    Assemble a backbone-identical 3-way Model Soup combining:
      - `v5_weights`: 20-class v5_final anchor (`model.0..9` backbone bit-exact across all 3)
      - `neckhead_weights`: `freeze=10` neck+head 23-class checkpoint (adapts neck for HNs & new classes)
      - `headfreeze_weights`: `freeze=23` head-only 23-class checkpoint (`model.0..22` bit-exact v5_final)
    Remainder weight `1 - neckhead_weight - headfreeze_weight` goes to `v5_weights` on `0..19`.
    Designed to be followed by `--exact-v5-preserve` 3-row calibration on `cv3.*.2[20:23]`.
    """
    for label, p in (
        ("v5_weights", v5_weights),
        ("neckhead_weights", neckhead_weights),
        ("headfreeze_weights", headfreeze_weights),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"{label} not found: {p}")

    ck5 = torch.load(str(v5_weights), map_location="cpu", weights_only=False)
    ckc = torch.load(str(neckhead_weights), map_location="cpu", weights_only=False)
    ckd = torch.load(str(headfreeze_weights), map_location="cpu", weights_only=False)
    sd5 = (ck5.get("ema") or ck5["model"]).float().state_dict()
    sdc = (ckc.get("ema") or ckc["model"]).float().state_dict()
    sdd = (ckd.get("ema") or ckd["model"]).float().state_dict()

    wc = float(neckhead_weight)
    wd = float(headfreeze_weight)
    w5 = max(0.0, 1.0 - wc - wd)
    s_cd = max(1e-6, wc + wd)
    p5_s = float(p5_v6_scale)

    neck_prefixes = tuple(f"model.{i}." for i in range(10, 23))
    soup_sd: Dict[str, torch.Tensor] = {}
    for k, vc in sdc.items():
        if k not in sd5 or not vc.is_floating_point():
            soup_sd[k] = vc.clone()
            continue
        v5 = sd5[k].float()
        vd = sdd[k].float()
        vcf = vc.float()
        is_cls_final = (
            k.startswith("model.23.cv3.")
            and (k.endswith(".2.weight") or k.endswith(".2.bias"))
            and v5.shape[0] in (20, 23, 24, NUM_CLASSES)
            and vc.shape[0] == NUM_CLASSES
            and v5.shape[1:] == vc.shape[1:]
        )
        if is_cls_final:
            t = vcf.clone()
            comb20 = wc * vcf[:20] + wd * vd[:20] + w5 * v5[:20]
            if k.startswith("model.23.cv3.2.") and p5_s < 1.0:
                t[:20] = p5_s * comb20 + (1.0 - p5_s) * v5[:20]
            else:
                t[:20] = comb20
            t[20:] = (wc / s_cd) * vcf[20:] + (wd / s_cd) * vd[20:]
            soup_sd[k] = t.to(vc.dtype)
        elif v5.shape == vc.shape:
            if k.startswith("model.23.cv2."):
                t = v5 if box_source == "v5" else vd
            elif k.startswith("model.23.cv4."):
                if kpt_source == "v5":
                    t = v5
                elif kpt_source == "k25":
                    k_src = (wc / s_cd) * vcf + (wd / s_cd) * vd
                    t = 0.25 * k_src + 0.75 * v5
                elif kpt_source == "k30":
                    t = 0.30 * vd + 0.70 * v5
                else:
                    t = vd
            elif k.startswith("model.23.cv3."):
                comb = wc * vcf + wd * vd + w5 * v5
                if k.startswith("model.23.cv3.2.") and p5_s < 1.0:
                    t = p5_s * comb + (1.0 - p5_s) * v5
                else:
                    t = comb
            elif k.startswith(neck_prefixes):
                # Since headfreeze neck == v5 neck identically, weight wc on neckhead and (1-wc) on v5
                t = wc * vcf + (1.0 - wc) * v5
            else:
                t = v5
            soup_sd[k] = t.to(vc.dtype)
        else:
            soup_sd[k] = vc.clone()

    soup_ckpt = copy.deepcopy(ckc)
    soup_ckpt["model"].float().load_state_dict(soup_sd)
    soup_ckpt["model"].half()
    if soup_ckpt.get("ema") is not None:
        soup_ckpt["ema"].float().load_state_dict(soup_sd)
        soup_ckpt["ema"].half()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, str(out_pt))
    return {
        "mode": "backbone_identical_neck_head_soup",
        "v5_weights": str(v5_weights),
        "neckhead_weights": str(neckhead_weights),
        "headfreeze_weights": str(headfreeze_weights),
        "neckhead_weight": wc,
        "headfreeze_weight": wd,
        "v5_weight": round(w5, 4),
        "p5_v6_scale": p5_s,
        "box_source": box_source,
        "kpt_source": kpt_source,
        "out_pt": str(out_pt),
    }


def audit_val_hard_negatives(
    onnx_path: Path,
    data_yaml: Path,
    *,
    conf_threshold: float = 0.25,
) -> Dict[str, Any]:
    """Count false positives emitted by the exported ONNX on empty-label val hard-negative images."""
    import cv2
    from backend.vision_model.detector import VisionDetector

    val_img_dir = data_yaml.parent / "images" / "val"
    val_lbl_dir = data_yaml.parent / "labels" / "val"
    if not val_img_dir.is_dir() or not val_lbl_dir.is_dir():
        return {"val_hn_tiles": 0, "total_fps": 0, "per_tile": []}

    hn_imgs: List[Path] = []
    for img_p in sorted(val_img_dir.glob("*.png")):
        lbl_p = val_lbl_dir / f"{img_p.stem}.txt"
        if lbl_p.is_file() and not lbl_p.read_text(encoding="utf-8").strip():
            hn_imgs.append(img_p)

    if not hn_imgs:
        return {"val_hn_tiles": 0, "total_fps": 0, "per_tile": []}

    det = VisionDetector(weights_path=onnx_path)
    total_fps = 0
    per_tile: List[Dict[str, Any]] = []
    for img_p in hn_imgs:
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        res = det.detect(bgr, conf_threshold=conf_threshold)
        dets = res.detections if res is not None else []
        total_fps += len(dets)
        if dets:
            per_tile.append({
                "tile": img_p.name,
                "fps": len(dets),
                "classes": [(d.comp_type, round(float(d.confidence), 3)) for d in dets[:6]],
            })
    return {
        "val_hn_tiles": len(hn_imgs),
        "total_fps": total_fps,
        "mean_fps_per_tile": round(float(total_fps) / float(max(1, len(hn_imgs))), 4),
        "tiles_with_fps": len(per_tile),
        "per_tile": per_tile[:10],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune 23-class YOLOv11n-pose v6 candidate on Apple MPS and export ONNX."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--base-weights", type=Path, default=resolve_default_base_weights())
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR)
    parser.add_argument("--name", type=str, default="yolov11n_circuit_v6_3_candidate")
    parser.add_argument("--onnx-out", type=Path, default=DEFAULT_CANDIDATE_ONNX)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--nbs", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.00033)
    parser.add_argument("--lrf", type=float, default=0.02)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--mosaic", type=float, default=0.30)
    parser.add_argument("--close-mosaic", type=int, default=6)
    parser.add_argument("--box-gain", type=float, default=7.5)
    parser.add_argument("--cls-gain", type=float, default=1.25)
    parser.add_argument("--pose-gain", type=float, default=15.0)
    parser.add_argument("--kobj-gain", type=float, default=1.5)
    parser.add_argument("--new-cls-bias-offset", type=float, default=-0.45)
    parser.add_argument("--warmup-epochs", type=float, default=2.5)
    parser.add_argument("--cache", type=str, default="ram")
    parser.add_argument("--freeze", type=int, default=None, help="Optional number of leading layers to freeze (e.g. 10 for backbone or 23 for backbone+neck)")
    parser.add_argument(
        "--freeze-boxes",
        action="store_true",
        help="When combined with --freeze > 0, also freeze model.23.cv2 (box regression) & model.23.dfl + their BN stats bit-exact to base weights",
    )
    parser.add_argument(
        "--exact-v5-preserve",
        action="store_true",
        help="Strictly freeze ALL base weights/BN stats (model.0..22, cv2, cv4, cv3.*.0/1, cv3.*.2[:preserve_nc]) and train ONLY new classes [preserve_nc..nc-1] for mathematically zero legacy drift",
    )
    parser.add_argument(
        "--preserve-nc",
        type=int,
        default=20,
        help="Number of leading classes to preserve verbatim when --exact-v5-preserve or --soup-only is set (20 for v5->v6, 23 for v6.4->v6.5)",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--precision", choices=("fp16_weights", "fp32"), default="fp16_weights")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--soup-only", action="store_true", help="Build channel-aware v5+v6 soup from --base-weights (v5) and --v6-weights without training")
    parser.add_argument("--v6-weights", type=Path, default=None, help="Trained 23-class v6 .pt checkpoint for --soup-only")
    parser.add_argument("--neckhead-weights", type=Path, default=None, help="Optional freeze=10 neck+head 23-class checkpoint for backbone-identical 3-way anchor soup")
    parser.add_argument("--headfreeze-weights", type=Path, default=None, help="Optional freeze=23 head-only 23-class checkpoint for backbone-identical 3-way anchor soup")
    parser.add_argument("--neckhead-weight", type=float, default=0.30)
    parser.add_argument("--headfreeze-weight", type=float, default=0.70)
    parser.add_argument("--p5-v6-scale", type=float, default=1.0, help="Optional v6 scale factor on P5 large-object cls tower cv3.2 (remainder anchored to v5_final to preserve large IC vs opamp discrimination)")
    parser.add_argument("--box-source", choices=("headfreeze", "v5"), default="headfreeze")
    parser.add_argument("--kpt-source", choices=("headfreeze", "v5", "k25", "k30"), default="headfreeze")
    parser.add_argument("--soup-alpha", type=float, default=None, help="If set (0..1), blend final v6 with v5 base weights keeping classes 20..22 100% v6")
    parser.add_argument("--soup-box-alpha", type=float, default=None)
    parser.add_argument("--soup-kpt-alpha", type=float, default=None)
    parser.add_argument("--soup-cls-alpha", type=float, default=None)
    parser.add_argument(
        "--uniform-soup",
        action="store_true",
        help="Set p3/p4/p5 and cls_head_p3/p4/p5 uniformly to --soup-alpha (prevents P4/P5 feature mismatch for varres/varcap)",
    )
    parser.add_argument(
        "--cls-head-only-soup",
        action="store_true",
        help="Keep model.0..22 & box regression (cv2) 100% v5 anchor while taking 100% trained cv3 classification towers (zero feature mismatch, zero box/neck drift)",
    )
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--seed", type=int, default=6066)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    print(
        f"[Train v6] Device: {device} | PyTorch: {torch.__version__} | "
        f"MPS: {torch.backends.mps.is_available()} | nc={NUM_CLASSES}"
    )

    sample_tile = (
        REPO_ROOT
        / "tests"
        / "tile_benchmark"
        / "tiles_sx550_hires"
        / "tile_10_tone_controls.png"
    )
    sample_img = sample_tile if sample_tile.is_file() else None

    if args.soup_only:
        if args.neckhead_weights is not None and args.headfreeze_weights is not None:
            run_dir = (args.project / args.name).resolve()
            soup_pt = run_dir / "weights" / "best_head_soup.pt"
            soup_report = build_backbone_identical_neck_head_soup(
                args.base_weights,
                args.neckhead_weights,
                args.headfreeze_weights,
                soup_pt,
                neckhead_weight=args.neckhead_weight,
                headfreeze_weight=args.headfreeze_weight,
                p5_v6_scale=args.p5_v6_scale,
                box_source=args.box_source,
                kpt_source=args.kpt_source,
            )
            export_report = export_candidate_onnx_v6(
                soup_pt,
                args.onnx_out,
                imgsz=args.imgsz,
                precision=args.precision,
                sample_image=sample_img,
            )
            val_metrics_soup: Dict[str, Any] = {}
            if not args.skip_val and args.data.is_file():
                val_res = YOLO(str(soup_pt)).val(
                    data=str(args.data.resolve()),
                    imgsz=args.imgsz,
                    batch=max(1, min(args.batch, 16)),
                    device=device,
                    workers=args.workers,
                    plots=False,
                    verbose=True,
                )
                val_metrics_soup = extract_metrics(val_res)
            val_hn_audit = audit_val_hard_negatives(args.onnx_out, args.data)
            summary_payload = {
                "run_name": args.name,
                "nc": NUM_CLASSES,
                "class_names": list(CLASS_NAMES),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "soup": soup_report,
                "val_metrics": val_metrics_soup,
                "val_hn_audit": val_hn_audit,
                "export": export_report,
            }
            sidecar_json = args.onnx_out.with_suffix(".json")
            sidecar_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
            print(json.dumps(summary_payload, indent=2))
            return
        v6_pt = args.v6_weights
        if v6_pt is None:
            raise ValueError("--soup-only requires --v6-weights PATH")
        soup_alpha = 0.0 if args.soup_alpha is None else float(args.soup_alpha)
        soup_pt = v6_pt.parent / "best_soup.pt"
        extra_soup_kw: Dict[str, Any] = {}
        if args.uniform_soup:
            c_a = soup_alpha if args.soup_cls_alpha is None else float(args.soup_cls_alpha)
            extra_soup_kw = dict(
                p3_alpha=soup_alpha,
                p4_alpha=soup_alpha,
                p5_alpha=soup_alpha,
                cls_head_p3_alpha=c_a,
                cls_head_p4_alpha=c_a,
                cls_head_p4_res_alpha=c_a,
                cls_head_p5_alpha=c_a,
            )
        soup_report = build_channel_aware_v5_v6_soup(
            args.base_weights,
            v6_pt,
            soup_pt,
            args.onnx_out,
            alpha=soup_alpha,
            box_alpha=0.0 if args.soup_box_alpha is None else args.soup_box_alpha,
            kpt_alpha=0.30 if args.soup_kpt_alpha is None else args.soup_kpt_alpha,
            cls_head_alpha=args.soup_cls_alpha if not args.uniform_soup else None,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
            **extra_soup_kw,
        )
        val_hn_audit = audit_val_hard_negatives(args.onnx_out, args.data)
        soup_report["val_hn_audit"] = val_hn_audit
        sidecar_json = args.onnx_out.with_suffix(".json")
        sidecar_json.write_text(json.dumps(soup_report, indent=2), encoding="utf-8")
        print(json.dumps(soup_report, indent=2))
        return

    if args.export_only:
        export_report = export_candidate_onnx_v6(
            args.base_weights,
            args.onnx_out,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        print(json.dumps(export_report, indent=2))
        return

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {args.data}. Run training/build_dataset_v6_self_improve.py first."
        )

    run_dir = (args.project / args.name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    warmstart_pt = run_dir / "warmstart_23cls.pt"
    anchor_weights = args.base_weights
    if args.neckhead_weights is not None and args.headfreeze_weights is not None:
        warm_info = build_backbone_identical_neck_head_soup(
            args.base_weights,
            args.neckhead_weights,
            args.headfreeze_weights,
            warmstart_pt,
            neckhead_weight=args.neckhead_weight,
            headfreeze_weight=args.headfreeze_weight,
            box_source=args.box_source,
            kpt_source=args.kpt_source,
        )
        anchor_weights = warmstart_pt
    else:
        warm_info = build_warmstart_23cls_checkpoint(
            args.base_weights,
            warmstart_pt,
            seed=args.seed,
            new_cls_bias_offset=args.new_cls_bias_offset,
        )
    print("[Train v6] Warm-start summary:")
    print(json.dumps(warm_info, indent=2))

    model = YOLO(str(warmstart_pt))
    cache_val: Any = False if args.cache.lower() in ("false", "none", "0", "") else args.cache

    preserve_nc = int(args.preserve_nc)
    if args.exact_v5_preserve:
        # Snapshot exact base cls[:preserve_nc] weights & lock EVERY layer/BN except cv3.*.2[preserve_nc:]
        orig_cls_ref: Dict[str, torch.Tensor] = {}

        def _lock_exact_base_on_train_start(trainer: Any) -> None:
            m = trainer.model
            for name, param in m.named_parameters():
                is_cls_out = name.startswith("model.23.cv3.") and (
                    name.endswith(".2.weight") or name.endswith(".2.bias")
                )
                if is_cls_out:
                    param.requires_grad = True
                    orig_cls_ref[name] = param.detach()[:preserve_nc].clone()
                    def _zero_legacy_grad(grad: torch.Tensor) -> torch.Tensor:
                        g = grad.clone()
                        g[:preserve_nc].zero_()
                        return g
                    param.register_hook(_zero_legacy_grad)
                else:
                    param.requires_grad = False
            # Keep every BatchNorm layer strictly in eval mode so running stats never drift!
            for mod in m.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()
                    mod.track_running_stats = False

        def _keep_bn_eval_on_epoch_start(trainer: Any) -> None:
            for mod in trainer.model.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eval()

        def _restore_cls_on_batch_end(trainer: Any) -> None:
            with torch.no_grad():
                for name, param in trainer.model.named_parameters():
                    if name in orig_cls_ref:
                        ref = orig_cls_ref[name].to(param.device, dtype=param.dtype)
                        param.data[:preserve_nc].copy_(ref)

        model.add_callback("on_train_start", _lock_exact_base_on_train_start)
        model.add_callback("on_train_epoch_start", _keep_bn_eval_on_epoch_start)
        model.add_callback("on_train_batch_end", _restore_cls_on_batch_end)
    elif args.freeze is not None and int(args.freeze) > 0:
        # Lock BatchNorm running stats strictly in eval mode for frozen backbone/neck layers
        # `model.0..(freeze-1)` (and optionally `model.23.cv2`/`dfl` when --freeze-boxes is set)
        # so v5_final's features & exact box regression geometry remain bit-exact!
        freeze_n = int(args.freeze)
        frozen_prefixes_list = [f"model.{i}." for i in range(freeze_n)]
        if args.freeze_boxes:
            frozen_prefixes_list.extend(["model.23.cv2.", "model.23.dfl."])
        frozen_prefixes = tuple(frozen_prefixes_list)

        def _lock_frozen_layers(trainer: Any) -> None:
            if args.freeze_boxes:
                for p_name, param in trainer.model.named_parameters():
                    if p_name.startswith(("model.23.cv2.", "model.23.dfl.")):
                        param.requires_grad = False
            for mod_name, mod in trainer.model.named_modules():
                if isinstance(mod, torch.nn.BatchNorm2d) and any(mod_name.startswith(p) for p in frozen_prefixes):
                    mod.eval()
                    mod.track_running_stats = False

        model.add_callback("on_train_start", _lock_frozen_layers)
        model.add_callback("on_train_epoch_start", _lock_frozen_layers)

    train_kwargs: Dict[str, Any] = dict(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=args.nbs,
        cache=cache_val,
        device=device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        warmup_epochs=args.warmup_epochs,
        weight_decay=0.0005,
        # Strictly preserve schematic polarity & pin geometry (NO flips!)
        fliplr=0.0,
        flipud=0.0,
        degrees=3.0,
        translate=0.10,
        scale=0.35,
        shear=0.5,
        perspective=0.0,
        mosaic=args.mosaic,
        close_mosaic=min(args.close_mosaic, max(1, args.epochs // 4)),
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.25,
        erasing=0.0,
        box=args.box_gain,
        cls=args.cls_gain,
        pose=args.pose_gain,
        kobj=args.kobj_gain,
        freeze=args.freeze,
        amp=args.amp,
        seed=args.seed,
        deterministic=False,
        plots=True,
        save=True,
        verbose=True,
    )

    print("[Train v6] Starting 23-class YOLOv11n-pose fine-tuning...")
    t0 = time.perf_counter()
    model.train(**train_kwargs)
    train_mins = (time.perf_counter() - t0) / 60.0
    print(f"\n[Train v6] Completed in {train_mins:.2f} min.")

    save_dir = Path(getattr(model.trainer, "save_dir", run_dir))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"No trained checkpoint found under {save_dir / 'weights'}")

    if args.exact_v5_preserve:
        # Surgically transplant ONLY trained channels [preserve_nc..NUM_CLASSES-1] onto bit-exact anchor!
        exact_pt = save_dir / "weights" / f"best_exact_{preserve_nc}cls.pt"
        soup_report = build_channel_aware_v5_v6_soup(
            anchor_weights,
            best_pt,
            exact_pt,
            args.onnx_out,
            alpha=0.0,
            box_alpha=0.0,
            kpt_alpha=0.0,
            p3_alpha=0.0,
            p4_alpha=0.0,
            p5_alpha=0.0,
            cls_head_p3_alpha=0.0,
            cls_head_p4_alpha=0.0,
            cls_head_p4_res_alpha=0.0,
            cls_head_p5_alpha=0.0,
            preserve_nc=preserve_nc,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        soup_report["mode"] = f"exact_anchor_zero_drift_{NUM_CLASSES}cls"
        export_report = soup_report["export"]
        eval_pt = exact_pt
    elif args.cls_head_only_soup:
        soup_pt = save_dir / "weights" / "best_soup.pt"
        soup_report = build_channel_aware_v5_v6_soup(
            anchor_weights,
            best_pt,
            soup_pt,
            args.onnx_out,
            alpha=0.0,
            box_alpha=0.0,
            kpt_alpha=0.25 if args.soup_kpt_alpha is None else args.soup_kpt_alpha,
            p3_alpha=1.0,
            p4_alpha=1.0,
            p5_alpha=1.0,
            cls_head_p3_alpha=1.0,
            cls_head_p4_alpha=1.0,
            cls_head_p4_res_alpha=1.0,
            cls_head_p5_alpha=1.0,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        soup_report["mode"] = "zero_neck_box_drift_cls_head_23cls"
        export_report = soup_report["export"]
        eval_pt = soup_pt
    elif args.soup_alpha is not None:
        soup_pt = save_dir / "weights" / "best_soup.pt"
        soup_report = build_channel_aware_v5_v6_soup(
            anchor_weights,
            best_pt,
            soup_pt,
            args.onnx_out,
            alpha=float(args.soup_alpha),
            box_alpha=args.soup_box_alpha,
            kpt_alpha=args.soup_kpt_alpha,
            cls_head_alpha=args.soup_cls_alpha,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        export_report = soup_report["export"]
        eval_pt = soup_pt
    else:
        soup_report = None
        export_report = export_candidate_onnx_v6(
            best_pt,
            args.onnx_out,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        eval_pt = best_pt

    val_metrics: Dict[str, Any] = {}
    if not args.skip_val:
        print(f"\n[Val v6] Evaluating {eval_pt} on dataset_v6 val split...")
        eval_model = YOLO(str(eval_pt))
        val_res = eval_model.val(
            data=str(args.data.resolve()),
            imgsz=args.imgsz,
            batch=max(1, min(args.batch, 16)),
            device=device,
            workers=args.workers,
            plots=False,
            verbose=True,
        )
        val_metrics = extract_metrics(val_res)
        print("[Val v6] Metrics:")
        print(json.dumps(val_metrics, indent=2))

    val_hn_audit = audit_val_hard_negatives(args.onnx_out, args.data)
    print("\n[Val HN Audit]", json.dumps(val_hn_audit, indent=2))

    summary_payload = {
        "run_name": args.name,
        "nc": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_minutes": round(train_mins, 2),
        "warmstart": warm_info,
        "soup": soup_report,
        "val_metrics": val_metrics,
        "val_hn_audit": val_hn_audit,
        "export": export_report,
    }
    (save_dir / "train_export_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    sidecar_json = args.onnx_out.with_suffix(".json")
    sidecar_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[Done v6] Candidate ONNX: {args.onnx_out}")
    print(f"[Done v6] Sidecar JSON  : {sidecar_json}")


if __name__ == "__main__":
    main()
