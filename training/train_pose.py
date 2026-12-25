#!/usr/bin/env python3
"""
Train the unified 26-class YOLOv11n-Pose v8 model on the audited 1,000-tile dataset
(`training/scratch/symbol_pose/data.yaml`) using Apple Silicon MPS
(`/Users/vofitserov/CircutConverter/.venv-train/bin/python`) and export a compact
FP16-weight-packed ONNX (`[1, 42, 8400]`, ~5.5 MB, opset 17).

Warm-Start Strategy:
  - Surgical 26-class unified PoseModel initialization:
      * Backbone, neck, box (`cv2`, `dfl`), keypoint (`cv4`), and cls `0..22` verbatim from
        `v6.4` (`yolov11n_circuit_v6_4_zerodrift/weights/best_head_soup.pt`) — Golden Eval `0.9579` anchor.
      * Channel `23: ext_port` from `v6.5` (`yolov11n_circuit_v6_5_ports_clshead/weights/best.pt`).
      * Channels `24: ic_pin` and `25: crystal` from `v7_iter1b` (`yolov11n_circuit_v7_iter1b/weights/best.pt`)
        if present (falling back cleanly to parent channels `18`/`2`).
  - 2-Stage Apple Silicon MPS Training:
      * Stage 1 (`freeze=23`, eval-locked BN stats, 3 epochs, AdamW `lr0=0.0015`): aligns the
        26-class Pose head (`cap_plus`, `ext_port`, `ic_pin`, `crystal`, `varres`) cleanly on the
        new audited dataset before unfreezing the backbone.
      * Stage 2 (`freeze=0`, 36 epochs, cosine AdamW `lr0=0.00055 -> lrf=0.02`, `fliplr=0.0`,
        `flipud=0.0`, `amp=False` for MPS precision): jointly adapts all layers across raw +
        no_text_gray real tiles, rare classes, stipple-band crystals, 45-deg bridge diodes,
        and hard negatives.
  - Also supports `--soup-only` (optional channel-aware Model Soup with `v6.4`/`v6.5` preserving
    pure v8 on improved channels!) and `--export-only`.

SAFETY INVARIANT:
  NEVER overwrites `backend/vision_model/weights/yolov11n_pose_circuit.onnx` directly — exports
  to `training/staging/candidates/` for benchmark gating first!

Usage:
    ./.venv-train/bin/python training/train_pose.py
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
from typing import Any, Dict, List, Optional, Sequence

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_CHECKOUT = Path("/Users/vofitserov/CircutConverter")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
    TRANSFORMER_CLASS_ID,
)
from training.pipeline.onnx_utils import (
    compress_onnx_weights_fp16,
    extract_metrics,
    select_device,
    verify_onnx_export,
)


def _resolve_ckpt(rel: str) -> Path:
    for root in (REPO_ROOT, Path(os.environ.get("RETROSCHEM_DATA_ROOT", "")), MAIN_CHECKOUT):
        if str(root) and (root / rel).is_file():
            return root / rel
    return REPO_ROOT / rel


DEFAULT_DATA_YAML = REPO_ROOT / "training" / "scratch" / "symbol_pose" / "data.yaml"
DEFAULT_PROJECT_DIR = REPO_ROOT / "training" / "runs" / "symbol_pose"
DEFAULT_CANDIDATE_ONNX = (
    REPO_ROOT / "training" / "staging" / "candidates" / "yolov11n_pose_v8_iter1.onnx"
)
PRODUCTION_WEIGHTS_PATH = (
    REPO_ROOT / "backend" / "vision_model" / "weights" / "yolov11n_pose_circuit.onnx"
)

DEFAULT_V64_PT = _resolve_ckpt("training/runs/symbol_pose/yolov11n_circuit_v6_4_zerodrift/weights/best_head_soup.pt")
DEFAULT_V65_PT = _resolve_ckpt("training/runs/symbol_pose/yolov11n_circuit_v6_5_ports_clshead/weights/best.pt")
DEFAULT_V7_PT = _resolve_ckpt("training/runs/symbol_pose/yolov11n_circuit_v7_iter1b/weights/best.pt")


def _add_frozen_bn_lock(model: Any, freeze_n: int) -> None:
    import torch.nn as nn

    frozen_prefixes = tuple(f"model.{i}." for i in range(int(freeze_n)))

    def _lock(trainer: Any) -> None:
        for mod_name, mod in trainer.model.named_modules():
            if isinstance(mod, nn.BatchNorm2d) and any(mod_name.startswith(p) for p in frozen_prefixes):
                mod.eval()
                mod.track_running_stats = False

    model.add_callback("on_train_start", _lock)
    model.add_callback("on_train_epoch_start", _lock)


def build_warmstart_v8_26cls(
    v64_pt: Path,
    v65_pt: Optional[Path],
    v7_pt: Optional[Path],
    out_pt: Path,
    *,
    seed: int = 808,
    new_cls_bias_offset: float = -0.35,
) -> Dict[str, Any]:
    import torch
    from ultralytics.nn.tasks import PoseModel

    if not v64_pt.is_file():
        raise FileNotFoundError(f"v6.4 anchor weights not found: {v64_pt}")

    ck64 = torch.load(str(v64_pt), map_location="cpu", weights_only=False)
    m64 = (ck64.get("ema") or ck64["model"]).float()
    sd64 = m64.state_dict()
    src_nc = int(getattr(m64, "nc", 23) or 23)

    sd65 = None
    if v65_pt is not None and v65_pt.is_file():
        ck65 = torch.load(str(v65_pt), map_location="cpu", weights_only=False)
        sd65 = (ck65.get("ema") or ck65["model"]).float().state_dict()

    sd7 = None
    if v7_pt is not None and v7_pt.is_file():
        ck7 = torch.load(str(v7_pt), map_location="cpu", weights_only=False)
        sd7 = (ck7.get("ema") or ck7["model"]).float().state_dict()

    torch.manual_seed(seed)
    cfg = copy.deepcopy(m64.yaml)
    cfg["nc"] = NUM_CLASSES
    cfg["kpt_shape"] = [NUM_KEYPOINTS, KPT_DIMS]
    dst_m = PoseModel(cfg=cfg, ch=3, nc=NUM_CLASSES, verbose=False)
    dst_m.names = {i: name for i, name in enumerate(CLASS_NAMES)}
    dst_m.nc = NUM_CLASSES
    dst_sd = dst_m.state_dict()

    warm_parent = {
        EXT_PORT_CLASS_ID: 18,
        IC_PIN_CLASS_ID: 18,
        CRYSTAL_CLASS_ID: 2,
        SWITCH_PIN_CLASS_ID: IC_PIN_CLASS_ID if src_nc > IC_PIN_CLASS_ID else 18,
    }
    matched = expanded = from_v65 = from_v7 = 0
    skipped: List[str] = []

    for k, v in dst_sd.items():
        if k in sd64 and sd64[k].shape == v.shape:
            dst_sd[k] = sd64[k].clone()
            matched += 1
        elif (
            k in sd64
            and ".cv3." in k
            and sd64[k].shape[0] == src_nc
            and v.shape[0] == NUM_CLASSES
            and sd64[k].shape[1:] == v.shape[1:]
        ):
            new_t = v.clone()
            new_t[:src_nc] = sd64[k]
            # Silence retired slot 4 (`transformer`) at warm-start so 0-label channel starts suppressed
            # and never wastes gradients fighting stale monolithic transformer activations!
            if src_nc > TRANSFORMER_CLASS_ID:
                if new_t.ndim == 1:
                    new_t[TRANSFORMER_CLASS_ID] = -6.0
                else:
                    new_t[TRANSFORMER_CLASS_ID] = sd64[k][TRANSFORMER_CLASS_ID] * 0.1
            for new_c in range(src_nc, NUM_CLASSES):
                if new_c == EXT_PORT_CLASS_ID and sd65 is not None and k in sd65 and sd65[k].shape[0] > EXT_PORT_CLASS_ID:
                    new_t[new_c] = sd65[k][EXT_PORT_CLASS_ID].clone()
                    from_v65 += 1
                    continue
                if new_c in (IC_PIN_CLASS_ID, CRYSTAL_CLASS_ID) and sd7 is not None and k in sd7 and sd7[k].shape[0] > new_c and sd7[k].shape[1:] == v.shape[1:]:
                    new_t[new_c] = sd7[k][new_c].clone()
                    from_v7 += 1
                    continue
                old_c = warm_parent.get(new_c, 18)
                if new_t.ndim == 1:
                    new_t[new_c] = sd64[k][old_c] + float(new_cls_bias_offset)
                else:
                    std = float(sd64[k][old_c].std().item())
                    new_t[new_c] = sd64[k][old_c] + 0.015 * max(std, 1e-4) * torch.randn_like(sd64[k][old_c])
            dst_sd[k] = new_t
            expanded += 1
        else:
            skipped.append(k)

    dst_m.load_state_dict(dst_sd)
    dst_m.args = getattr(m64, "args", None)
    dst_m.eval()
    with torch.no_grad():
        dummy_out = dst_m(torch.zeros(1, 3, 640, 640))
    out_shape = list(dummy_out[0].shape)
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if out_shape != [1, expected_c, 8400]:
        raise RuntimeError(f"Expected [1, {expected_c}, 8400], got {out_shape}")

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": -1,
            "best_fitness": None,
            "model": copy.deepcopy(dst_m).half(),
            "ema": None,
            "updates": None,
            "optimizer": None,
            "train_args": {"task": "pose", "imgsz": 640},
            "date": datetime.now(timezone.utc).isoformat(),
        },
        str(out_pt),
    )
    return {
        "mode": f"surgical_v8_26cls_warmstart",
        "v64_pt": str(v64_pt),
        "v65_pt": str(v65_pt) if (v65_pt and v65_pt.is_file()) else None,
        "v7_pt": str(v7_pt) if (v7_pt and v7_pt.is_file()) else None,
        "out_pt": str(out_pt),
        "matched_tensors": matched,
        "expanded_tensors": expanded,
        "from_v65": from_v65,
        "from_v7": from_v7,
        "skipped": skipped,
        "verified_output_shape": out_shape,
    }


def export_candidate_onnx_v8(
    best_pt: Path,
    onnx_out: Path,
    *,
    imgsz: int = 640,
    precision: str = "fp16_weights",
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    import onnx
    from ultralytics import YOLO

    if onnx_out.resolve() == PRODUCTION_WEIGHTS_PATH.resolve():
        raise RuntimeError("Refusing to overwrite production ONNX directly! Export to staging candidates.")

    print(f"\n[Export v8] Loading checkpoint: {best_pt}")
    model = YOLO(str(best_pt))
    fp32_exported = Path(
        model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False, device="cpu")
    )
    onnx_out.parent.mkdir(parents=True, exist_ok=True)

    if precision == "fp16_weights":
        compress_info = compress_onnx_weights_fp16(fp32_exported, onnx_out)
    else:
        shutil.copy2(fp32_exported, onnx_out)
        sz = onnx_out.stat().st_size / (1024 * 1024)
        compress_info = {"fp32_mb": round(sz, 3), "exported_mb": round(sz, 3)}

    m_onnx = onnx.load(str(onnx_out))
    desc = (
        f"RetroSchem YOLOv11n-pose {NUM_CLASSES}-class unified detector v8 "
        f"(tiles_1000_gt audited 26-class incl. crystal, ic_pin, ext_port, cap_plus, junction, crossing)"
    )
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

    verify_info = verify_onnx_export(fp32_exported, onnx_out, imgsz=imgsz, sample_image=sample_image)
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if verify_info["output_shape"] != [1, expected_c, 8400] and imgsz == 640:
        raise RuntimeError(f"Unexpected v8 ONNX output shape {verify_info['output_shape']}, expected [1, {expected_c}, 8400]")

    if fp32_exported.is_file() and fp32_exported.resolve() != onnx_out.resolve():
        fp32_exported.unlink()

    return {
        "best_pt": str(best_pt),
        "onnx_out": str(onnx_out),
        "precision": precision,
        "compression": compress_info,
        "verification": verify_info,
    }


def build_channel_aware_soup_v8(
    v64_pt: Path,
    v8_pt: Path,
    out_pt: Path,
    out_onnx: Path,
    *,
    alpha: float = 0.80,
    box_alpha: float = 0.85,
    kpt_alpha: float = 0.90,
    cls_legacy_alpha: float = 0.80,
    imgsz: int = 640,
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Optional channel-aware soup blending v8 toward v6.4 while keeping 20..25 (varres..crystal) 100% pure v8."""
    import torch

    ck64 = torch.load(str(v64_pt), map_location="cpu", weights_only=False)
    ck8 = torch.load(str(v8_pt), map_location="cpu", weights_only=False)
    sd64 = (ck64.get("ema") or ck64["model"]).float().state_dict()
    sd8 = (ck8.get("ema") or ck8["model"]).float().state_dict()

    soup_sd: Dict[str, torch.Tensor] = {}
    for k, v8 in sd8.items():
        if k not in sd64 or not v8.is_floating_point():
            soup_sd[k] = v8.clone()
            continue
        v64 = sd64[k]
        is_cls_final = (
            k.startswith("model.23.cv3.")
            and (k.endswith(".2.weight") or k.endswith(".2.bias"))
            and v64.shape[0] == 23
            and v8.shape[0] == NUM_CLASSES
            and v64.shape[1:] == v8.shape[1:]
        )
        if is_cls_final:
            t = v8.float().clone()
            # Keep 3 (`ind`), 4 (retired `transformer`), and 20..25 (`varres`..`crystal`) 100% pure v8!
            for c_idx in range(20):
                if c_idx in (3, TRANSFORMER_CLASS_ID):
                    continue
                t[c_idx] = float(cls_legacy_alpha) * v8[c_idx].float() + (1.0 - float(cls_legacy_alpha)) * v64[c_idx].float()
            soup_sd[k] = t.to(v8.dtype)
        elif v64.shape == v8.shape:
            w8 = float(box_alpha) if k.startswith("model.23.cv2.") else (float(kpt_alpha) if k.startswith("model.23.cv4.") else float(alpha))
            soup_sd[k] = (w8 * v8.float() + (1.0 - w8) * v64.float()).to(v8.dtype)
        else:
            soup_sd[k] = v8.clone()

    soup_ckpt = copy.deepcopy(ck8)
    soup_ckpt["model"].float().load_state_dict(soup_sd)
    soup_ckpt["model"].half()
    if soup_ckpt.get("ema") is not None:
        soup_ckpt["ema"].float().load_state_dict(soup_sd)
        soup_ckpt["ema"].half()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, str(out_pt))

    exp = export_candidate_onnx_v8(out_pt, out_onnx, imgsz=imgsz, sample_image=sample_image)
    return {
        "mode": "channel_aware_v64_v8_soup",
        "alpha": alpha,
        "box_alpha": box_alpha,
        "kpt_alpha": kpt_alpha,
        "cls_legacy_alpha": cls_legacy_alpha,
        "out_pt": str(out_pt),
        "export": exp,
    }


def build_same_basin_v8_soup(
    ckpts: Sequence[Path],
    weights: Sequence[float],
    cv2_weights: Sequence[float],
    out_pt: Path,
    out_onnx: Path,
    *,
    imgsz: int = 640,
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build a same-basin WiSE-FT soup across v8 checkpoints with independent `cv2` box-head weights."""
    import torch

    if not (len(ckpts) == len(weights) == len(cv2_weights) and len(ckpts) >= 2):
        raise ValueError("ckpts, weights, and cv2_weights must share the same length >= 2")
    loaded = [torch.load(str(p), map_location="cpu", weights_only=False) for p in ckpts]
    sds = [(ck.get("ema") or ck["model"]).float().state_dict() for ck in loaded]
    base_ck = loaded[-1]
    base_sd = sds[-1]

    w_sum = sum(weights) or 1.0
    b_sum = sum(cv2_weights) or 1.0
    wn = [float(w) / w_sum for w in weights]
    bn = [float(w) / b_sum for w in cv2_weights]

    soup_sd: Dict[str, torch.Tensor] = {}
    for k, v_ref in base_sd.items():
        if v_ref.is_floating_point() and all(k in sd and sd[k].shape == v_ref.shape for sd in sds):
            coeffs = bn if k.startswith("model.23.cv2.") else wn
            acc = sum(c * sd[k].float() for c, sd in zip(coeffs, sds))
            soup_sd[k] = acc.to(v_ref.dtype)
        else:
            soup_sd[k] = v_ref.clone()

    soup_ckpt = copy.deepcopy(base_ck)
    if soup_ckpt.get("model") is None and soup_ckpt.get("ema") is not None:
        soup_ckpt["model"] = copy.deepcopy(soup_ckpt["ema"])
    soup_ckpt["model"].float().load_state_dict(soup_sd)
    soup_ckpt["model"].half()
    if soup_ckpt.get("ema") is not None:
        soup_ckpt["ema"].float().load_state_dict(soup_sd)
        soup_ckpt["ema"].half()
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, str(out_pt))

    exp = export_candidate_onnx_v8(out_pt, out_onnx, imgsz=imgsz, sample_image=sample_image)
    return {
        "mode": "same_basin_v8_soup",
        "checkpoints": [str(p) for p in ckpts],
        "weights": wn,
        "cv2_weights": bn,
        "out_pt": str(out_pt),
        "export": exp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train unified 26-class YOLOv11n-Pose v8 on Apple Silicon MPS.")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    ap.add_argument("--v64-weights", type=Path, default=DEFAULT_V64_PT)
    ap.add_argument("--v65-weights", type=Path, default=DEFAULT_V65_PT)
    ap.add_argument("--v7-weights", type=Path, default=DEFAULT_V7_PT)
    ap.add_argument("--project", type=Path, default=DEFAULT_PROJECT_DIR)
    ap.add_argument("--name", type=str, default="yolov11n_circuit_v8_iter1")
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_CANDIDATE_ONNX)
    ap.add_argument("--warmup-freeze-epochs", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--lr0-stage1", type=float, default=0.0015)
    ap.add_argument("--lr0-stage2", type=float, default=0.00055)
    ap.add_argument("--lrf", type=float, default=0.02)
    ap.add_argument("--cls-gain", type=float, default=1.25)
    ap.add_argument("--pose-gain", type=float, default=18.0)
    ap.add_argument("--kobj-gain", type=float, default=3.0)
    ap.add_argument("--scale-aug", type=float, default=0.50)
    ap.add_argument("--save-period", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=808)
    ap.add_argument("--resume-from-pt", type=Path, default=None)
    ap.add_argument("--expand-from-pt", type=Path, default=None, help="Warm-start from an existing N-class PoseModel checkpoint (e.g. 26-class v8_coils) expanding to NUM_CLASSES (27).")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--soup-only", action="store_true")
    ap.add_argument("--soup-same-basin", type=Path, nargs="+", default=None)
    ap.add_argument("--soup-weights", type=float, nargs="+", default=None)
    ap.add_argument("--soup-cv2-weights", type=float, nargs="+", default=None)
    ap.add_argument("--v8-weights", type=Path, default=None)
    ap.add_argument("--alpha", type=float, default=0.80)
    ap.add_argument("--box-alpha", type=float, default=0.85)
    ap.add_argument("--kpt-alpha", type=float, default=0.90)
    ap.add_argument("--cls-legacy-alpha", type=float, default=0.80)
    args = ap.parse_args()

    sample_img = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires" / "tile_10_tone_controls.png"
    if not sample_img.is_file():
        sample_img = None

    if args.soup_same_basin:
        n = len(args.soup_same_basin)
        ws = args.soup_weights if args.soup_weights is not None else [1.0 / n] * n
        bws = args.soup_cv2_weights if args.soup_cv2_weights is not None else ws
        soup_pt = args.onnx_out.with_suffix(".pt")
        rep = build_same_basin_v8_soup(
            args.soup_same_basin, ws, bws, soup_pt, args.onnx_out,
            imgsz=args.imgsz, sample_image=sample_img,
        )
        args.onnx_out.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return

    if args.soup_only:
        v8_pt = args.v8_weights or (args.project / args.name / "weights" / "best.pt")
        soup_pt = v8_pt.parent / f"best_v8_soup_a{int(round(args.alpha * 100))}.pt"
        rep = build_channel_aware_soup_v8(
            args.v64_weights, v8_pt, soup_pt, args.onnx_out,
            alpha=args.alpha, box_alpha=args.box_alpha, kpt_alpha=args.kpt_alpha,
            cls_legacy_alpha=args.cls_legacy_alpha, imgsz=args.imgsz, sample_image=sample_img,
        )
        args.onnx_out.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return

    if args.export_only:
        pt = args.v8_weights or (args.project / args.name / "weights" / "best.pt")
        rep = export_candidate_onnx_v8(pt, args.onnx_out, imgsz=args.imgsz, sample_image=sample_img)
        args.onnx_out.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(rep, indent=2))
        return

    if not args.data.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {args.data}")

    from ultralytics import YOLO

    device = select_device(args.device)
    run_dir = (args.project / args.name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.resume_from_pt is not None:
        if not args.resume_from_pt.is_file():
            raise FileNotFoundError(f"--resume-from-pt not found: {args.resume_from_pt}")
        warm_pt = args.resume_from_pt
        warm_info = {"mode": f"resume_{NUM_CLASSES}cls", "source": str(warm_pt)}
    elif args.expand_from_pt is not None:
        if not args.expand_from_pt.is_file():
            raise FileNotFoundError(f"--expand-from-pt not found: {args.expand_from_pt}")
        warm_pt = run_dir / f"warmstart_expand_{NUM_CLASSES}cls.pt"
        warm_info = build_warmstart_v8_26cls(
            args.expand_from_pt, None, None, warm_pt, seed=args.seed,
        )
    else:
        warm_pt = run_dir / f"warmstart_v8_{NUM_CLASSES}cls.pt"
        warm_info = build_warmstart_v8_26cls(
            args.v64_weights, args.v65_weights, args.v7_weights, warm_pt, seed=args.seed,
        )
    print(f"[Train v8] Device={device} | Warm-start:\n{json.dumps(warm_info, indent=2)}")

    # Schematic-safe augmentations (strictly NO fliplr/flipud so polarity/arrow/pin geometry stays exact!)
    common_aug: Dict[str, Any] = dict(
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=max(32, args.batch),
        cache=False,
        device=device,
        workers=args.workers,
        optimizer="AdamW",
        cos_lr=True,
        weight_decay=0.0005,
        fliplr=0.0,
        flipud=0.0,
        degrees=2.5,
        translate=0.10,
        scale=args.scale_aug,
        shear=0.5,
        perspective=0.0,
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=0.0,
        hsv_s=0.10,
        hsv_v=0.25,
        erasing=0.0,
        box=7.5,
        cls=args.cls_gain,
        pose=args.pose_gain,
        kobj=args.kobj_gain,
        amp=False,
        seed=args.seed,
        deterministic=False,
        plots=True,
        save=True,
        save_period=args.save_period,
        verbose=True,
    )

    t_total = time.perf_counter()
    stage2_init_pt = warm_pt

    if args.warmup_freeze_epochs > 0 and args.resume_from_pt is None:
        s1_name = f"{args.name}_s1_warmup"
        print(f"\n[Train v8 Stage 1] Head warmup (freeze=23, {args.warmup_freeze_epochs} epochs, lr0={args.lr0_stage1})...")
        m1 = YOLO(str(warm_pt))
        _add_frozen_bn_lock(m1, 23)
        t1 = time.perf_counter()
        m1.train(
            data=str(args.data.resolve()),
            epochs=args.warmup_freeze_epochs,
            project=str(args.project.resolve()),
            name=s1_name,
            exist_ok=True,
            patience=args.warmup_freeze_epochs,
            lr0=args.lr0_stage1,
            lrf=0.20,
            warmup_epochs=0.8,
            mosaic=0.20,
            close_mosaic=1,
            freeze=23,
            **common_aug,
        )
        print(f"[Train v8 Stage 1] Done in {(time.perf_counter() - t1) / 60.0:.2f} min.")
        s1_dir = Path(getattr(m1.trainer, "save_dir", args.project / s1_name))
        cand_s1 = s1_dir / "weights" / "best.pt"
        if not cand_s1.is_file():
            cand_s1 = s1_dir / "weights" / "last.pt"
        if cand_s1.is_file():
            stage2_init_pt = cand_s1

    print(f"\n[Train v8 Stage 2] Full 26-class fine-tune ({args.epochs} epochs, lr0={args.lr0_stage2} -> lrf={args.lrf}) from {stage2_init_pt.name}...")
    m2 = YOLO(str(stage2_init_pt))
    t2 = time.perf_counter()
    m2.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        patience=14,
        lr0=args.lr0_stage2,
        lrf=args.lrf,
        warmup_epochs=2.0,
        mosaic=0.35,
        close_mosaic=min(8, max(2, args.epochs // 4)),
        **common_aug,
    )
    train_mins = (time.perf_counter() - t_total) / 60.0
    print(f"\n[Train v8] Finished in {train_mins:.2f} min (Stage 2: {(time.perf_counter() - t2) / 60.0:.2f} min).")

    s2_dir = Path(getattr(m2.trainer, "save_dir", run_dir))
    best_pt = s2_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = s2_dir / "weights" / "last.pt"

    val_metrics: Dict[str, Any] = {}
    try:
        val_res = YOLO(str(best_pt)).val(data=str(args.data.resolve()), imgsz=args.imgsz, batch=args.batch, device=device, plots=False, verbose=False)
        val_metrics = extract_metrics(val_res)
    except Exception as exc:
        val_metrics = {"val_error": str(exc)}

    export_report = export_candidate_onnx_v8(best_pt, args.onnx_out, imgsz=args.imgsz, sample_image=sample_img)

    summary = {
        "run_name": args.name,
        "nc": NUM_CLASSES,
        "class_names": list(CLASS_NAMES),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train_minutes": round(train_mins, 2),
        "warmstart": warm_info,
        "stage2_init_pt": str(stage2_init_pt),
        "best_pt": str(best_pt),
        "val_metrics": val_metrics,
        "export": export_report,
    }
    args.onnx_out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n[Train v8 Summary]")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
