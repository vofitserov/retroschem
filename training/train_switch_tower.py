#!/usr/bin/env python3
"""
Train a mathematically zero-drift parallel `switch_pin` Pose sub-head (`ZeroDriftSwitchPose`)
on top of the 100%-frozen `v8_coils` YOLOv11n-Pose backbone, neck, and 26-class Pose head.

Architecture:
  - Frozen `v8_coils` backbone+neck (`model.0..22`, eval-locked BN) produces `[P3, P4, P5]`
    feature maps `(64, 80, 80)`, `(128, 40, 40)`, `(256, 20, 20)` ONCE per forward pass.
  - Frozen `v8_coils` 26-class `Pose` head (`model.23`) produces the EXACT original
    `dbox_base [B, 4, 8400]`, `scores_base [B, 26, 8400]`, `kpts_base [B, 12, 8400]`.
  - Trainable `SwitchContextAdapter` (lightweight top-down `P5 -> P4 -> P3` + `5x5` DWConv
    zero-initialized residual adapter, ~150K params) feeds a dedicated 1-class Ultralytics
    `Pose(nc=1, kpt_shape=(4, 3))` head (`head_sw`, ~315K params) warm-started from `v8_coils`
    `cv2`, `cv4`, `dfl`, and `cv3[ic_pin]`.
  - At export (`ZeroDriftMergedPoseModel`), predictions merge into the exact unified
    `[B, 43, 8400]` tensor (`4 box + 27 cls + 12 kpt`):
        use_sw = (score_sw > 0.15) & (max(scores_base) < 0.17)
        dbox   = where(use_sw, dbox_sw, dbox_base)
        kpts   = where(use_sw, kpts_sw, kpts_base)
        scores = cat([scores_base, score_sw], dim=1)
    Because every existing class (`0..25`) uses confidence thresholds >= 0.18 in runtime
    `backend/vision_model/detector.py`, EVERY detection of classes `0..25` is mathematically
    identical to `v8_coils` (zero drift), while `switch_pin` gets full dedicated nonlinear
    classification, box, and `(pin, exit)` keypoint capacity!

SAFETY INVARIANT:
  NEVER overwrites `backend/vision_model/weights/yolov11n_pose_circuit.onnx` directly — exports
  to `training/staging/candidates/` for benchmark gating first!

Usage:
    ./.venv-train/bin/python training/train_switch_tower.py
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.vision_model.schema import (
    CLASS_NAMES,
    IC_PIN_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
)
from training.pipeline.onnx_utils import (
    compress_onnx_weights_fp16,
    select_device,
    verify_onnx_export,
)

DEFAULT_BASE_PT = (
    REPO_ROOT / "training" / "runs" / "symbol_pose" / "yolov11n_circuit_v8_coils" / "weights" / "best.pt"
)
DEFAULT_DATA_YAML = REPO_ROOT / "training" / "scratch" / "symbol_pose" / "data.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "runs" / "symbol_pose" / "yolov11n_circuit_v9_zerodrift_tower"
DEFAULT_ONNX_OUT = (
    REPO_ROOT / "training" / "staging" / "candidates" / "yolov11n_pose_v9_zerodrift_tower.onnx"
)
PRODUCTION_WEIGHTS_PATH = (
    REPO_ROOT / "backend" / "vision_model" / "weights" / "yolov11n_pose_circuit.onnx"
)


class _DWResBlock(nn.Module):
    """Lightweight depthwise-separable residual block with zero-initialized output BN."""

    def __init__(self, ch: int, k: int = 5) -> None:
        super().__init__()
        p = k // 2
        self.dw = nn.Conv2d(ch, ch, kernel_size=k, padding=p, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch, eps=1e-3, momentum=0.03)
        # Zero-init final BN gamma so the residual starts as exact identity!
        nn.init.zeros_(self.bn2.weight)
        nn.init.zeros_(self.bn2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn2(self.pw(self.act(self.bn1(self.dw(x)))))


class SwitchContextAdapter(nn.Module):
    """Top-down cross-scale residual adapter (`P5 -> P4 -> P3`) for switch/socket context.

    At initialization, every scale outputs `feat_s + 0 == feat_s` so the warm-started
    `head_sw` begins perfectly aligned with frozen `v8_coils` neck features.
    """

    def __init__(self, channels: Tuple[int, int, int] = (64, 128, 256)) -> None:
        super().__init__()
        c3, c4, c5 = channels
        self.b5 = _DWResBlock(c5, k=3)
        self.b4 = _DWResBlock(c4, k=5)
        self.b3 = _DWResBlock(c3, k=5)

        self.td54 = nn.Conv2d(c5, c4, kernel_size=1, bias=False)
        self.td54_bn = nn.BatchNorm2d(c4, eps=1e-3, momentum=0.03)
        nn.init.zeros_(self.td54_bn.weight)
        nn.init.zeros_(self.td54_bn.bias)

        self.td43 = nn.Conv2d(c4, c3, kernel_size=1, bias=False)
        self.td43_bn = nn.BatchNorm2d(c3, eps=1e-3, momentum=0.03)
        nn.init.zeros_(self.td43_bn.weight)
        nn.init.zeros_(self.td43_bn.bias)

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        f3, f4, f5 = feats[0], feats[1], feats[2]
        o5 = f5 + self.b5(f5)
        u54 = F.interpolate(self.td54_bn(self.td54(o5)), size=f4.shape[-2:], mode="nearest")
        o4 = f4 + self.b4(f4) + u54
        u43 = F.interpolate(self.td43_bn(self.td43(o4)), size=f3.shape[-2:], mode="nearest")
        o3 = f3 + self.b3(f3) + u43
        return [o3, o4, o5]


class FrozenBackboneNeck(nn.Module):
    """Runs layers `0..22` of the frozen `v8_coils` PoseModel and returns `[P3, P4, P5]`."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList(list(base_model.model[:-1]))
        self.save_set = set(int(i) for i in base_model.save)
        self.head_from = [int(i) for i in base_model.model[-1].f]
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FrozenBackboneNeck":
        # Permanently eval-locked (no BN stat drift ever)
        return super().train(False)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        y: List[Optional[torch.Tensor]] = []
        h = x
        for mod in self.layers:
            if mod.f != -1:
                h = y[mod.f] if isinstance(mod.f, int) else [h if j == -1 else y[j] for j in mod.f]
            h = mod(h)
            y.append(h if mod.i in self.save_set else None)
        return [y[j] for j in self.head_from]


def build_warmstart_switch_head(base_head: nn.Module) -> nn.Module:
    """Create a 1-class Ultralytics `Pose` head initialized from `v8_coils` (`ic_pin` channel)."""
    from ultralytics.nn.modules.head import Pose

    ch = [int(base_head.cv2[i][0].conv.in_channels) for i in range(int(base_head.nl))]
    head_sw = Pose(
        nc=1,
        kpt_shape=tuple(int(v) for v in base_head.kpt_shape),
        reg_max=int(base_head.reg_max),
        end2end=False,
        ch=tuple(ch),
    )
    head_sw.stride = base_head.stride.clone()
    head_sw.export = False

    # Copy cv2 (box), cv4 (kpts), and dfl verbatim from frozen v8_coils
    head_sw.cv2.load_state_dict(base_head.cv2.state_dict())
    head_sw.cv4.load_state_dict(base_head.cv4.state_dict())
    head_sw.dfl.load_state_dict(base_head.dfl.state_dict())

    # Copy cv3 conv towers (0, 1) verbatim and slice final 1x1 conv from `ic_pin` (channel 24)
    src_ch = min(IC_PIN_CLASS_ID, int(base_head.nc) - 1)
    with torch.no_grad():
        for s in range(int(base_head.nl)):
            head_sw.cv3[s][0].load_state_dict(base_head.cv3[s][0].state_dict())
            head_sw.cv3[s][1].load_state_dict(base_head.cv3[s][1].state_dict())
            head_sw.cv3[s][2].weight.copy_(base_head.cv3[s][2].weight[src_ch : src_ch + 1])
            # Start slightly negative bias so background starts suppressed cleanly
            head_sw.cv3[s][2].bias.copy_(base_head.cv3[s][2].bias[src_ch : src_ch + 1] - 0.5)

    return head_sw


class SwitchTowerModule(nn.Module):
    """Trainable switch_pin adapter + 1-class Pose head (compatible with Ultralytics `v8PoseLoss`)."""

    def __init__(self, adapter: SwitchContextAdapter, head_sw: nn.Module, loss_hyp: SimpleNamespace) -> None:
        super().__init__()
        self.adapter = adapter
        self.head_sw = head_sw
        # Attributes expected by Ultralytics `v8PoseLoss(model)`
        self.model = nn.ModuleList([head_sw])
        self.args = loss_hyp

    def forward(self, feats: List[torch.Tensor]) -> Any:
        adapted = self.adapter(feats)
        return self.head_sw(adapted)


class ZeroDriftMergedPoseModel(nn.Module):
    """Unified 27-class export module with MATHEMATICAL zero drift on classes 0..25.

    Output tensor shape: `[B, 43, 8400]` (`4 dbox + 27 cls_probs + 12 kpts`).
    """

    def __init__(
        self,
        backbone_neck: FrozenBackboneNeck,
        base_head: nn.Module,
        adapter: SwitchContextAdapter,
        head_sw: nn.Module,
        *,
        sw_gate_thr: float = 0.15,
        base_protect_thr: float = 0.17,
    ) -> None:
        super().__init__()
        self.backbone_neck = backbone_neck
        self.base_head = copy.deepcopy(base_head).float().eval()
        self.adapter = copy.deepcopy(adapter).float().eval()
        self.head_sw = copy.deepcopy(head_sw).float().eval()
        self.base_head.export = True
        self.head_sw.export = True
        self.sw_gate_thr = float(sw_gate_thr)
        self.base_protect_thr = float(base_protect_thr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone_neck(x)
        y_base = self.base_head(feats)             # [B, 42, 8400]
        y_sw = self.head_sw(self.adapter(feats))   # [B, 17, 8400]

        dbox_base = y_base[:, :4, :]
        scores_base = y_base[:, 4:30, :]           # 26 classes (exact v8_coils!)
        kpts_base = y_base[:, 30:42, :]

        dbox_sw = y_sw[:, :4, :]
        score_sw = y_sw[:, 4:5, :]                 # 1 class (switch_pin, channel 26)
        kpts_sw = y_sw[:, 5:17, :]

        # Zero-drift gate: NEVER touch dbox or kpts at any anchor where ANY base class >= 0.17
        max_base = scores_base.max(dim=1, keepdim=True).values
        use_sw = (score_sw > self.sw_gate_thr) & (max_base < self.base_protect_thr)

        dbox = torch.where(use_sw, dbox_sw, dbox_base)
        kpts = torch.where(use_sw, kpts_sw, kpts_base)
        scores = torch.cat([scores_base, score_sw], dim=1)  # [B, 27, 8400]
        return torch.cat([dbox, scores, kpts], dim=1)       # [B, 43, 8400]


class ZeroDriftDualBranchPoseModel(nn.Module):
    """Zero-drift unified 27-class export merging frozen `v8_coils` (classes 0..25)
    with a pruned 1-class `switch_pin` specialist branch (class 26) from `v9_switches`.

    Every detection of classes 0..25 (where max base score >= 0.17) is mathematically
    identical to `v8_coils`, while `switch_pin` retains full backbone-adapted rotary/slide/DIN
    representation capacity in a single `[B, 43, 8400]` ONNX model.
    """

    def __init__(
        self,
        base_model: nn.Module,
        sw_model: nn.Module,
        *,
        sw_gate_thr: float = 0.15,
        base_protect_thr: float = 0.17,
    ) -> None:
        super().__init__()
        self.base_model = copy.deepcopy(base_model).float().eval()
        if hasattr(self.base_model, "fuse"):
            self.base_model.fuse()
        self.base_model.model[-1].export = True

        self.sw_model = copy.deepcopy(sw_model).float().eval()
        if hasattr(self.sw_model, "fuse"):
            self.sw_model.fuse()
        sw_head = self.sw_model.model[-1]
        # Prune `sw_model` classification head to channel 26 (`switch_pin`) only!
        with torch.no_grad():
            for s in range(int(sw_head.nl)):
                old_conv = sw_head.cv3[s][2]
                new_conv = nn.Conv2d(old_conv.in_channels, 1, kernel_size=1, stride=1, bias=old_conv.bias is not None)
                new_conv.weight.copy_(old_conv.weight[SWITCH_PIN_CLASS_ID : SWITCH_PIN_CLASS_ID + 1])
                if old_conv.bias is not None:
                    new_conv.bias.copy_(old_conv.bias[SWITCH_PIN_CLASS_ID : SWITCH_PIN_CLASS_ID + 1])
                sw_head.cv3[s][2] = new_conv
        sw_head.nc = 1
        sw_head.no = int(sw_head.reg_max) * 4 + 1
        sw_head.export = True

        self.sw_gate_thr = float(sw_gate_thr)
        self.base_protect_thr = float(base_protect_thr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_base = self.base_model(x)  # [B, 42, 8400]
        y_sw = self.sw_model(x)      # [B, 17, 8400]

        dbox_base = y_base[:, :4, :]
        scores_base = y_base[:, 4:30, :]
        kpts_base = y_base[:, 30:42, :]

        dbox_sw = y_sw[:, :4, :]
        score_sw = y_sw[:, 4:5, :]
        kpts_sw = y_sw[:, 5:17, :]

        max_base = scores_base.max(dim=1, keepdim=True).values
        use_sw = (score_sw > self.sw_gate_thr) & (max_base < self.base_protect_thr)

        dbox = torch.where(use_sw, dbox_sw, dbox_base)
        kpts = torch.where(use_sw, kpts_sw, kpts_base)
        scores = torch.cat([scores_base, score_sw], dim=1)
        return torch.cat([dbox, scores, kpts], dim=1)


def export_zero_drift_dual_onnx(
    base_pt: Path,
    sw_pt: Path,
    onnx_out: Path,
    *,
    imgsz: int = 640,
    sw_gate_thr: float = 0.15,
    base_protect_thr: float = 0.17,
    backup_v8_onnx: Optional[Path] = None,
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble and export a zero-drift merged 27-class ONNX from `base_pt` (0..25) + `sw_pt` (26)."""
    import onnx
    import onnxruntime as ort

    if onnx_out.resolve() == PRODUCTION_WEIGHTS_PATH.resolve():
        raise RuntimeError("Refusing to overwrite production ONNX directly! Export to staging candidates.")

    ck_base = torch.load(str(base_pt), map_location="cpu", weights_only=False)
    base_model = (ck_base.get("ema") or ck_base["model"]).float().eval()

    ck_sw = torch.load(str(sw_pt), map_location="cpu", weights_only=False)
    sw_model = (ck_sw.get("ema") or ck_sw["model"]).float().eval()

    merged = ZeroDriftDualBranchPoseModel(
        base_model=base_model,
        sw_model=sw_model,
        sw_gate_thr=sw_gate_thr,
        base_protect_thr=base_protect_thr,
    ).eval()

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        out_t = merged(dummy)
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if list(out_t.shape) != [1, expected_c, 8400]:
        raise RuntimeError(f"Expected merged output [1, {expected_c}, 8400], got {list(out_t.shape)}")

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_tmp = onnx_out.with_name(onnx_out.stem + "_fp32_tmp.onnx")
    torch.onnx.export(
        merged,
        dummy,
        str(fp32_tmp),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
    )
    compress_info = compress_onnx_weights_fp16(fp32_tmp, onnx_out)

    m_onnx = onnx.load(str(onnx_out))
    meta = {
        "description": (
            f"RetroSchem YOLOv11n-pose {NUM_CLASSES}-class Zero-Drift Unified Detector "
            f"(frozen v8_coils 0..25 + pruned v9_switches switch_pin branch)"
        ),
        "names": str({i: n for i, n in enumerate(CLASS_NAMES)}),
        "kpt_shape": f"[{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "imgsz": f"[{imgsz}, {imgsz}]",
    }
    existing = {p.key: p for p in m_onnx.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            p = m_onnx.metadata_props.add()
            p.key = k
            p.value = v
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, str(onnx_out))

    verify_info = verify_onnx_export(fp32_tmp, onnx_out, imgsz=imgsz, sample_image=sample_image)
    if fp32_tmp.is_file():
        fp32_tmp.unlink()

    zero_drift_check: Dict[str, Any] = {}
    if backup_v8_onnx is not None and backup_v8_onnx.is_file():
        import cv2
        from backend.vision_model.detector import _letterbox

        s_v8 = ort.InferenceSession(str(backup_v8_onnx), providers=["CPUExecutionProvider"])
        s_new = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
        if sample_image is not None and sample_image.is_file():
            rgb = cv2.cvtColor(cv2.imread(str(sample_image)), cv2.COLOR_BGR2RGB)
            lb, *_ = _letterbox(rgb, imgsz, imgsz)
            blob = lb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        else:
            blob = np.random.default_rng(42).uniform(0.0, 1.0, (1, 3, imgsz, imgsz)).astype(np.float32)

        p8 = s_v8.run(None, {s_v8.get_inputs()[0].name: blob})[0][0]
        pn = s_new.run(None, {s_new.get_inputs()[0].name: blob})[0][0]
        cls_max_diff = float(np.max(np.abs(pn[4:30] - p8[4:30])))
        active_base = np.max(p8[4:30], axis=0) >= base_protect_thr
        box_active_diff = (
            float(np.max(np.abs(pn[:4, active_base] - p8[:4, active_base])))
            if active_base.any()
            else 0.0
        )
        kpt_active_diff = (
            float(np.max(np.abs(pn[31:43, active_base] - p8[30:42, active_base])))
            if active_base.any()
            else 0.0
        )
        zero_drift_check = {
            "cls_0_25_max_abs_diff": round(cls_max_diff, 6),
            "active_base_anchors": int(active_base.sum()),
            "active_box_max_abs_diff": round(box_active_diff, 6),
            "active_kpt_max_abs_diff": round(kpt_active_diff, 6),
            "passed": bool(cls_max_diff < 5e-3 and box_active_diff < 0.1 and kpt_active_diff < 0.1),
        }
        print(f"[Zero-Drift Dual Check vs v8_coils] {json.dumps(zero_drift_check)}")
        if not zero_drift_check["passed"]:
            raise RuntimeError(f"Zero-drift dual verification failed: {zero_drift_check}")

    return {
        "base_pt": str(base_pt),
        "sw_pt": str(sw_pt),
        "onnx_out": str(onnx_out),
        "compression": compress_info,
        "verification": verify_info,
        "zero_drift_check": zero_drift_check,
    }


def _filter_batch_to_switch_pin(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Filter an Ultralytics pose batch to keep ONLY `switch_pin` (class 26 -> 0).

    Images without any `switch_pin` remain in `batch["img"]` with zero GT boxes so
    BCE loss actively suppresses all non-switch symbols, board ports, IC pins, and spare lugs.
    """
    cls = batch["cls"]
    mask = (cls.view(-1).long() == SWITCH_PIN_CLASS_ID)
    out = dict(batch)
    out["cls"] = torch.zeros((int(mask.sum().item()), 1), dtype=cls.dtype, device=cls.device)
    out["bboxes"] = batch["bboxes"][mask]
    out["batch_idx"] = batch["batch_idx"][mask]
    if "keypoints" in batch:
        out["keypoints"] = batch["keypoints"][mask]
    return out


def _build_pose_loader(
    data_yaml: Path,
    split: str,
    *,
    imgsz: int,
    batch_size: int,
    workers: int,
    augment: bool,
) -> Any:
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.data.build import build_dataloader
    from ultralytics.data.dataset import YOLODataset

    data_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(data_cfg.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = (data_yaml.parent / root).resolve()
    img_path = str((root / data_cfg[split]).resolve())

    hyp = get_cfg()
    hyp.task = "pose"
    hyp.imgsz = imgsz
    hyp.fliplr = 0.0
    hyp.flipud = 0.0
    hyp.mosaic = 0.35 if augment else 0.0
    hyp.close_mosaic = 5
    hyp.mixup = 0.0
    hyp.copy_paste = 0.0
    hyp.degrees = 0.0
    hyp.shear = 0.0
    hyp.perspective = 0.0
    hyp.translate = 0.10 if augment else 0.0
    hyp.scale = 0.50 if augment else 0.0
    hyp.hsv_h = 0.0
    hyp.hsv_s = 0.05 if augment else 0.0
    hyp.hsv_v = 0.25 if augment else 0.0
    hyp.erasing = 0.0
    hyp.bgr = 0.0
    hyp.cache = False

    ds = YOLODataset(
        img_path=img_path,
        imgsz=imgsz,
        batch_size=batch_size,
        augment=augment,
        hyp=hyp,
        rect=not augment,
        cache=None,
        single_cls=False,
        stride=32,
        pad=0.0 if augment else 0.5,
        prefix=f"{split}: ",
        task="pose",
        classes=None,
        data=data_cfg,
        fraction=1.0,
    )
    return (
        build_dataloader(
            ds,
            batch=batch_size,
            workers=workers,
            shuffle=augment,
            rank=-1,
            drop_last=False,
        ),
        hyp,
    )


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] * 0.5
    out[:, 1] = boxes[:, 1] - boxes[:, 3] * 0.5
    out[:, 2] = boxes[:, 0] + boxes[:, 2] * 0.5
    out[:, 3] = boxes[:, 1] + boxes[:, 3] * 0.5
    return out


def _nms_np(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thr: float = 0.35) -> List[int]:
    if len(scores) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(1e-6, areas[i] + areas[rest] - inter)
        order = rest[iou <= iou_thr]
    return keep


@torch.no_grad()
def evaluate_switch_val(
    backbone_neck: FrozenBackboneNeck,
    tower: SwitchTowerModule,
    val_loader: Any,
    device: torch.device,
    *,
    conf_thr: float = 0.25,
) -> Dict[str, float]:
    """Compute switch_pin val Precision, Recall, F1, AP50, exit-dir accuracy, and neg-image FP count."""
    tower.eval()
    all_dets: List[Tuple[float, int, float]] = []  # (score, is_tp, exit_cos)
    total_gt = 0
    neg_img_fps = 0
    neg_imgs = 0

    for batch in val_loader:
        imgs = batch["img"].to(device=device, dtype=torch.float32) / 255.0
        sw_batch = _filter_batch_to_switch_pin(batch)
        h_img, w_img = imgs.shape[2], imgs.shape[3]
        feats = backbone_neck(imgs)
        y_pred, _ = tower(feats)  # y_pred: [B, 17, N]
        y_np = y_pred.detach().cpu().numpy()

        b_idx = sw_batch["batch_idx"].cpu().numpy()
        gt_boxes_n = sw_batch["bboxes"].cpu().numpy()  # normalized xywh
        gt_kpts_n = sw_batch["keypoints"].cpu().numpy()  # normalized [M, 4, 3]

        for bi in range(imgs.shape[0]):
            pred = y_np[bi]  # (17, N)
            scores = pred[4]
            sel = np.where(scores >= 0.05)[0]
            if len(sel) > 0:
                boxes = _xywh_to_xyxy(pred[:4, sel].T)
                sc = scores[sel]
                kpts = pred[5:17, sel].T.reshape(-1, 4, 3)
                keep = _nms_np(boxes, sc, iou_thr=0.35)
                boxes = boxes[keep]
                sc = sc[keep]
                kpts = kpts[keep]
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                sc = np.zeros((0,), dtype=np.float32)
                kpts = np.zeros((0, 4, 3), dtype=np.float32)

            m_bi = np.where(b_idx == bi)[0]
            n_gt = len(m_bi)
            total_gt += n_gt
            if n_gt == 0:
                neg_imgs += 1
                neg_img_fps += int((sc >= conf_thr).sum())
                for s_val in sc:
                    all_dets.append((float(s_val), 0, float("nan")))
                continue

            g_xywh = gt_boxes_n[m_bi].copy()
            g_xywh[:, [0, 2]] *= w_img
            g_xywh[:, [1, 3]] *= h_img
            g_xyxy = _xywh_to_xyxy(g_xywh)
            g_k = gt_kpts_n[m_bi].copy()
            g_k[:, :, 0] *= w_img
            g_k[:, :, 1] *= h_img

            matched_gt = np.zeros(n_gt, dtype=bool)
            for di in range(len(sc)):
                bx = boxes[di]
                xx1 = np.maximum(bx[0], g_xyxy[:, 0])
                yy1 = np.maximum(bx[1], g_xyxy[:, 1])
                xx2 = np.minimum(bx[2], g_xyxy[:, 2])
                yy2 = np.minimum(bx[3], g_xyxy[:, 3])
                inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
                a_p = max(1e-6, (bx[2] - bx[0]) * (bx[3] - bx[1]))
                a_g = np.maximum(1e-6, (g_xyxy[:, 2] - g_xyxy[:, 0]) * (g_xyxy[:, 3] - g_xyxy[:, 1]))
                ious = inter / np.maximum(1e-6, a_p + a_g - inter)
                best_g = int(np.argmax(ious))
                if ious[best_g] >= 0.50 and not matched_gt[best_g]:
                    matched_gt[best_g] = True
                    # Check exit vector cosine similarity (kp1 - kp0)
                    vp = kpts[di, 1, :2] - kpts[di, 0, :2]
                    vg = g_k[best_g, 1, :2] - g_k[best_g, 0, :2]
                    np_v = float(np.hypot(vp[0], vp[1]))
                    ng_v = float(np.hypot(vg[0], vg[1]))
                    cos_v = (
                        float((vp[0] * vg[0] + vp[1] * vg[1]) / (np_v * ng_v))
                        if (np_v > 1e-3 and ng_v > 1e-3 and g_k[best_g, 1, 2] > 0.5)
                        else float("nan")
                    )
                    all_dets.append((float(sc[di]), 1, cos_v))
                else:
                    all_dets.append((float(sc[di]), 0, float("nan")))

    if not all_dets or total_gt == 0:
        return {"ap50": 0.0, "p25": 0.0, "r25": 0.0, "f1_25": 0.0, "dir_acc": 0.0, "neg_fps": float(neg_img_fps)}

    all_dets.sort(key=lambda t: -t[0])
    scores_arr = np.array([t[0] for t in all_dets], dtype=np.float64)
    tps = np.array([t[1] for t in all_dets], dtype=np.float64)
    fps = 1.0 - tps
    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    rec = tp_cum / float(total_gt)
    prec = tp_cum / np.maximum(1e-9, tp_cum + fp_cum)
    # 101-point COCO-style AP50
    ap50 = 0.0
    for r_thr in np.linspace(0.0, 1.0, 101):
        mask = rec >= r_thr
        ap50 += float(prec[mask].max()) if mask.any() else 0.0
    ap50 /= 101.0

    m25 = scores_arr >= conf_thr
    tp25 = float(tps[m25].sum())
    fp25 = float(fps[m25].sum())
    p25 = tp25 / max(1e-9, tp25 + fp25)
    r25 = tp25 / float(total_gt)
    f1_25 = 2.0 * p25 * r25 / max(1e-9, p25 + r25)

    dir_vals = [t[2] for t in all_dets if t[0] >= conf_thr and t[1] == 1 and not math.isnan(t[2])]
    dir_acc = float(np.mean([v > 0.5 for v in dir_vals])) if dir_vals else 0.0

    return {
        "ap50": round(ap50, 4),
        "p25": round(p25, 4),
        "r25": round(r25, 4),
        "f1_25": round(f1_25, 4),
        "dir_acc": round(dir_acc, 4),
        "neg_fps": float(neg_img_fps),
        "neg_imgs": float(neg_imgs),
        "total_gt": float(total_gt),
    }


def export_zero_drift_onnx(
    base_pt: Path,
    tower_pt: Path,
    onnx_out: Path,
    *,
    imgsz: int = 640,
    sw_gate_thr: float = 0.15,
    base_protect_thr: float = 0.17,
    backup_v8_onnx: Optional[Path] = None,
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Assemble and export the zero-drift 27-class merged FP16-weight ONNX and verify 0-drift."""
    import onnx
    import onnxruntime as ort

    if onnx_out.resolve() == PRODUCTION_WEIGHTS_PATH.resolve():
        raise RuntimeError("Refusing to overwrite production ONNX directly! Export to staging candidates.")

    ck_base = torch.load(str(base_pt), map_location="cpu", weights_only=False)
    base_model = (ck_base.get("ema") or ck_base["model"]).float().eval()
    backbone_neck = FrozenBackboneNeck(base_model)
    base_head = base_model.model[-1]

    ck_tw = torch.load(str(tower_pt), map_location="cpu", weights_only=False)
    adapter = SwitchContextAdapter()
    head_sw = build_warmstart_switch_head(base_head)
    adapter.load_state_dict(ck_tw["adapter"])
    head_sw.load_state_dict(ck_tw["head_sw"])

    merged = ZeroDriftMergedPoseModel(
        backbone_neck=backbone_neck,
        base_head=base_head,
        adapter=adapter,
        head_sw=head_sw,
        sw_gate_thr=sw_gate_thr,
        base_protect_thr=base_protect_thr,
    ).eval()

    dummy = torch.zeros(1, 3, imgsz, imgsz, dtype=torch.float32)
    with torch.no_grad():
        out_t = merged(dummy)
    expected_c = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    if list(out_t.shape) != [1, expected_c, 8400]:
        raise RuntimeError(f"Expected merged output [1, {expected_c}, 8400], got {list(out_t.shape)}")

    onnx_out.parent.mkdir(parents=True, exist_ok=True)
    fp32_tmp = onnx_out.with_name(onnx_out.stem + "_fp32_tmp.onnx")
    torch.onnx.export(
        merged,
        dummy,
        str(fp32_tmp),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["output0"],
        dynamo=False,
    )
    try:
        import onnxsim

        m_sim, ok = onnxsim.simplify(onnx.load(str(fp32_tmp)))
        if ok:
            onnx.save(m_sim, str(fp32_tmp))
    except Exception as exc:
        print(f"[Zero-Drift Export] onnxsim skipped ({exc})")

    compress_info = compress_onnx_weights_fp16(fp32_tmp, onnx_out)

    # Set clean metadata
    m_onnx = onnx.load(str(onnx_out))
    names_map = {i: n for i, n in enumerate(CLASS_NAMES)}
    meta = {
        "description": (
            f"RetroSchem YOLOv11n-pose {NUM_CLASSES}-class Zero-Drift Switch Tower "
            f"(frozen v8_coils 0..25 + parallel switch_pin Pose sub-head)"
        ),
        "names": str(names_map),
        "kpt_shape": f"[{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "imgsz": f"[{imgsz}, {imgsz}]",
    }
    existing = {p.key: p for p in m_onnx.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            p = m_onnx.metadata_props.add()
            p.key = k
            p.value = v
    onnx.checker.check_model(m_onnx)
    onnx.save(m_onnx, str(onnx_out))

    verify_info = verify_onnx_export(fp32_tmp, onnx_out, imgsz=imgsz, sample_image=sample_image)
    if fp32_tmp.is_file():
        fp32_tmp.unlink()

    # Mathematical zero-drift verification against v8_coils production ONNX!
    zero_drift_check: Dict[str, Any] = {}
    if backup_v8_onnx is not None and backup_v8_onnx.is_file():
        import cv2
        from backend.vision_model.detector import _letterbox

        s_v8 = ort.InferenceSession(str(backup_v8_onnx), providers=["CPUExecutionProvider"])
        s_new = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
        if sample_image is not None and sample_image.is_file():
            rgb = cv2.cvtColor(cv2.imread(str(sample_image)), cv2.COLOR_BGR2RGB)
            lb, *_ = _letterbox(rgb, imgsz, imgsz)
            blob = lb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        else:
            rng = np.random.default_rng(42)
            blob = rng.uniform(0.0, 1.0, (1, 3, imgsz, imgsz)).astype(np.float32)

        p8 = s_v8.run(None, {s_v8.get_inputs()[0].name: blob})[0][0]      # (42, 8400)
        pn = s_new.run(None, {s_new.get_inputs()[0].name: blob})[0][0]    # (43, 8400)
        cls_max_diff = float(np.max(np.abs(pn[4:30] - p8[4:30])))
        active_base = np.max(p8[4:30], axis=0) >= base_protect_thr
        box_active_diff = (
            float(np.max(np.abs(pn[:4, active_base] - p8[:4, active_base])))
            if active_base.any()
            else 0.0
        )
        kpt_active_diff = (
            float(np.max(np.abs(pn[31:43, active_base] - p8[30:42, active_base])))
            if active_base.any()
            else 0.0
        )
        zero_drift_check = {
            "cls_0_25_max_abs_diff": round(cls_max_diff, 6),
            "active_base_anchors": int(active_base.sum()),
            "active_box_max_abs_diff": round(box_active_diff, 6),
            "active_kpt_max_abs_diff": round(kpt_active_diff, 6),
            "passed": bool(cls_max_diff < 5e-3 and box_active_diff < 0.1 and kpt_active_diff < 0.1),
        }
        print(f"[Zero-Drift Check vs v8_coils] {json.dumps(zero_drift_check)}")
        if not zero_drift_check["passed"]:
            raise RuntimeError(f"Zero-drift verification failed: {zero_drift_check}")

    return {
        "onnx_out": str(onnx_out),
        "compression": compress_info,
        "verification": verify_info,
        "zero_drift_check": zero_drift_check,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train zero-drift parallel switch_pin Pose tower on MPS.")
    ap.add_argument("--base-pt", type=Path, default=DEFAULT_BASE_PT)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--onnx-out", type=Path, default=DEFAULT_ONNX_OUT)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lr0", type=float, default=0.0022)
    ap.add_argument("--lrf", type=float, default=0.02)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--cls-gain", type=float, default=1.5)
    ap.add_argument("--pose-gain", type=float, default=20.0)
    ap.add_argument("--kobj-gain", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=909)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--smoke-test", action="store_true", help="Run 2 batches + export verification only.")
    ap.add_argument("--export-only", type=Path, default=None, help="Export an existing tower checkpoint.")
    ap.add_argument(
        "--merge-switch-pt",
        type=Path,
        default=None,
        help="Merge frozen --base-pt (0..25) with a full 27-class --merge-switch-pt (pruned to cls 26 only).",
    )
    args = ap.parse_args()

    sample_img = None
    val_imgs = sorted((args.data.parent / "images" / "val").glob("*.png"))
    if val_imgs:
        sample_img = val_imgs[0]
    backup_v8_onnx = REPO_ROOT / "training" / "staging" / "backup_v8_coils_yolov11n_pose_circuit.onnx"

    if args.merge_switch_pt is not None:
        info = export_zero_drift_dual_onnx(
            args.base_pt,
            args.merge_switch_pt,
            args.onnx_out,
            imgsz=args.imgsz,
            backup_v8_onnx=backup_v8_onnx,
            sample_image=sample_img,
        )
        args.onnx_out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        print(json.dumps(info, indent=2))
        return

    if args.export_only is not None:
        info = export_zero_drift_onnx(
            args.base_pt,
            args.export_only,
            args.onnx_out,
            imgsz=args.imgsz,
            backup_v8_onnx=backup_v8_onnx,
            sample_image=sample_img,
        )
        print(json.dumps(info, indent=2))
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dev_str = select_device(args.device)
    device = torch.device(dev_str)
    print(f"[SwitchTower] device={device} base={args.base_pt.name} epochs={args.epochs} batch={args.batch}")

    ck_base = torch.load(str(args.base_pt), map_location="cpu", weights_only=False)
    base_model = (ck_base.get("ema") or ck_base["model"]).float().eval()
    backbone_neck = FrozenBackboneNeck(base_model).to(device)
    base_head = base_model.model[-1]

    adapter = SwitchContextAdapter()
    head_sw = build_warmstart_switch_head(base_head)
    loss_hyp = SimpleNamespace(
        box=7.5,
        cls=float(args.cls_gain),
        dfl=1.5,
        pose=float(args.pose_gain),
        kobj=float(args.kobj_gain),
    )
    tower = SwitchTowerModule(adapter, head_sw, loss_hyp).to(device)
    n_trainable = sum(p.numel() for p in tower.parameters() if p.requires_grad)
    print(f"[SwitchTower] Trainable params: {n_trainable:,} (frozen v8_coils backbone+neck+base_head: 100% untouched)")

    from ultralytics.utils.loss import v8PoseLoss

    criterion = v8PoseLoss(tower)

    train_loader, train_hyp = _build_pose_loader(
        args.data, "train", imgsz=args.imgsz, batch_size=args.batch, workers=args.workers, augment=True
    )
    val_loader, _ = _build_pose_loader(
        args.data, "val", imgsz=args.imgsz, batch_size=args.batch, workers=args.workers, augment=False
    )

    # Separate weight decay (no decay on biases and BN weights)
    decay_params, no_decay_params = [], []
    for name, p in tower.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "bn" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr0,
        betas=(0.9, 0.999),
    )

    ema_adapter = copy.deepcopy(adapter).eval().to(device)
    ema_head = copy.deepcopy(head_sw).eval().to(device)
    ema_tower = SwitchTowerModule(ema_adapter, ema_head, loss_hyp).to(device)
    ema_updates = 0

    def _update_ema() -> None:
        nonlocal ema_updates
        ema_updates += 1
        d = 0.9985 * (1.0 - math.exp(-ema_updates / 200.0))
        with torch.no_grad():
            for pe, p in zip(ema_tower.parameters(), tower.parameters()):
                pe.mul_(d).add_(p, alpha=1.0 - d)
            for be, b in zip(ema_tower.buffers(), tower.buffers()):
                be.copy_(b)

    weights_dir = args.out_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"

    total_epochs = 1 if args.smoke_test else int(args.epochs)
    close_mosaic_ep = max(2, total_epochs - 4) if not args.smoke_test else 999
    best_score = -1e9
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, total_epochs + 1):
        if epoch == close_mosaic_ep and hasattr(train_loader.dataset, "close_mosaic"):
            train_loader.dataset.close_mosaic(hyp=train_hyp)
            print(f"[SwitchTower] Epoch {epoch}: closed mosaic augmentation for final fine-tuning")

        # Cosine LR with 1-epoch linear warmup
        if epoch == 1 and not args.smoke_test:
            lr_epoch = args.lr0
        else:
            progress = (epoch - 1) / max(1, total_epochs - 1)
            lr_epoch = args.lr0 * (args.lrf + 0.5 * (1.0 - args.lrf) * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_epoch

        tower.train()
        backbone_neck.eval()
        loss_acc = np.zeros(5, dtype=np.float64)
        n_batches = 0
        t_ep = time.time()

        for bi, batch in enumerate(train_loader):
            if epoch == 1 and not args.smoke_test:
                warm_frac = min(1.0, (bi + 1) / max(1, min(150, len(train_loader))))
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr0 * (0.1 + 0.9 * warm_frac)

            imgs = batch["img"].to(device=device, dtype=torch.float32) / 255.0
            sw_batch = _filter_batch_to_switch_pin(batch)
            for k in ("cls", "bboxes", "batch_idx", "keypoints"):
                if k in sw_batch and isinstance(sw_batch[k], torch.Tensor):
                    sw_batch[k] = sw_batch[k].to(device)

            with torch.no_grad():
                feats = backbone_neck(imgs)

            optimizer.zero_grad(set_to_none=True)
            preds = tower(feats)
            loss_vec, _ = criterion(preds, sw_batch)
            total_loss = loss_vec.sum()
            if torch.isfinite(total_loss):
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(tower.parameters(), max_norm=10.0)
                optimizer.step()
                _update_ema()
                loss_acc += loss_vec.detach().cpu().numpy() / max(1, imgs.shape[0])
                n_batches += 1

            if args.smoke_test and bi >= 2:
                break

        mean_losses = loss_acc / max(1, n_batches)
        val_m = evaluate_switch_val(backbone_neck, ema_tower, val_loader, device)
        # Composite score: emphasize AP50 + F1@0.25 + exit-dir accuracy, penalize negative-image FPs
        comp_score = (
            0.50 * val_m["ap50"]
            + 0.35 * val_m["f1_25"]
            + 0.15 * val_m["dir_acc"]
            - 0.005 * val_m["neg_fps"]
        )
        ep_s = time.time() - t_ep
        row = {
            "epoch": epoch,
            "lr": round(lr_epoch, 6),
            "box": round(float(mean_losses[0]), 4),
            "pose": round(float(mean_losses[1]), 4),
            "kobj": round(float(mean_losses[2]), 4),
            "cls": round(float(mean_losses[3]), 4),
            "dfl": round(float(mean_losses[4]), 4),
            "val": val_m,
            "score": round(comp_score, 4),
            "sec": round(ep_s, 1),
        }
        history.append(row)
        print(
            f"[Ep {epoch:02d}/{total_epochs:02d}] {ep_s:5.1f}s lr={lr_epoch:.5f} "
            f"loss(box={row['box']:.3f} pose={row['pose']:.3f} cls={row['cls']:.3f}) "
            f"| val AP50={val_m['ap50']:.4f} P={val_m['p25']:.3f} R={val_m['r25']:.3f} "
            f"F1={val_m['f1_25']:.4f} dir={val_m['dir_acc']:.3f} negFP={int(val_m['neg_fps'])} "
            f"score={comp_score:.4f}",
            flush=True,
        )

        ckpt_payload = {
            "epoch": epoch,
            "score": comp_score,
            "val": val_m,
            "adapter": {k: v.cpu() for k, v in ema_adapter.state_dict().items()},
            "head_sw": {k: v.cpu() for k, v in ema_head.state_dict().items()},
            "base_pt": str(args.base_pt),
            "date": datetime.now(timezone.utc).isoformat(),
        }
        torch.save(ckpt_payload, str(last_pt))
        if comp_score > best_score:
            best_score = comp_score
            torch.save(ckpt_payload, str(best_pt))

    (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    out_onnx = (
        args.out_dir / "smoke_test.onnx"
        if args.smoke_test
        else args.onnx_out
    )
    export_info = export_zero_drift_onnx(
        args.base_pt,
        best_pt,
        out_onnx,
        imgsz=args.imgsz,
        backup_v8_onnx=backup_v8_onnx,
        sample_image=sample_img,
    )
    summary = {
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 1),
        "best_score": round(best_score, 4),
        "best_pt": str(best_pt),
        "export": export_info,
    }
    if not args.smoke_test:
        args.onnx_out.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        if out_onnx.is_file():
            out_onnx.unlink()
    print("\n[SwitchTower] Done:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
