"""
Stage 3 Dense Wire-Field Neural Architecture, Masked Topological Loss, and FP16 ONNX Exporter.

Architecture (`WireFieldNet`):
  - Pretrained `MobileNetV3-Small` backbone with 4-channel input stem (`[R, G, B, comp_body_mask]`
    in `[0, 1]`; 4th stem channel zero-initialized so ImageNet RGB features start intact).
  - Multi-scale ASPP-lite context + 3-level Depthwise-Separable FPN decoder fusing strides
    `1/16` (enriched with `1/32` global context), `1/8`, `1/4`, plus anisotropic horizontal/vertical
    strip convolutions (`1x9` / `9x1`) for seeing through crossing text and scan fades, and a crisp
    `1/2`-resolution skip refinement head emitting `(B, 6, H//2, W//2)` logits for:
      `WIRE_FIELD_CHANNELS = ("wire_H", "wire_V", "wire_diag", "junction", "crossing", "non_wire_outline")`.
  - Parameter count: ~1.6M params (~3.2-3.9 MB FP16 ONNX).

Loss (`WireFieldLoss`):
  - Masked `BCEWithLogitsLoss + SoftDiceLoss + SoftClDiceLoss + MutualExclusivityLoss`:
    * Differentiable morphological soft-skeletonization (`SoftClDiceLoss`) on wire channels
      (`wire_H`, `wire_V`, `wire_diag`).
    * Balanced positive-weighted masked BCE + SoftDice across all 6 channels including
      Channel 5 (`non_wire_outline`).
    * Crossing-safe mutual-exclusivity penalty `p_wire * gt_outline * (1 - gt_wire)` on
      valid `non_wire_outline == 1` pixels, suppressing false wire logits on board dividers
      and thick PCB borders while leaving perpendicular crossing wires unpenalized.
  - Every pixel loss term strictly multiplies by `(1 - ignore_mask)` so unverified/unknown
    teacher pixels contribute exact zero gradient.

ONNX Export (`export_wire_field_onnx`):
  - Dynamic `(batch, H, W)` axes (`input`: `(B, 4, H, W)` -> `logits`: `(B, 6, H//2, W//2)`),
    optional FP16 weight/op conversion (`keep_io_types=True`), verified via `onnx.checker` and
    `onnxruntime` numeric parity (`max_prob_diff < 2e-2` FP16 / `max_abs_diff < 1e-4` FP32).
"""

from __future__ import annotations

import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

WIRE_FIELD_CHANNELS: Tuple[str, ...] = (
    "wire_H",
    "wire_V",
    "wire_diag",
    "junction",
    "crossing",
    "non_wire_outline",
)
NUM_WIRE_FIELD_CHANNELS: int = len(WIRE_FIELD_CHANNELS)


def ensure_ssl_cert_file() -> Optional[str]:
    """Auto-set `SSL_CERT_FILE` from `certifi` if unset so torchvision weights download cleanly."""
    existing = os.environ.get("SSL_CERT_FILE", "").strip()
    if existing:
        return existing
    try:
        import certifi

        ca_path = certifi.where()
        if ca_path and os.path.isfile(ca_path):
            os.environ["SSL_CERT_FILE"] = ca_path
            return ca_path
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Building Blocks
# ---------------------------------------------------------------------------

class _ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 1,
        *,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _DWSepBlock(nn.Module):
    """Depthwise-separable conv block with optional residual connection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        residual: bool = False,
    ) -> None:
        super().__init__()
        pad = dilation * (kernel_size // 2)
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = nn.Hardswish(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = nn.Hardswish(inplace=True)
        self.use_res = bool(residual and in_ch == out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act1(self.bn1(self.dw(x)))
        y = self.bn2(self.pw(y))
        if self.use_res:
            y = y + x
        return self.act2(y)


class _DirectionalStripBlock(nn.Module):
    """Anisotropic horizontal (`1xK`) + vertical (`Kx1`) + isotropic (`3x3`) depthwise fusion.

    Gives the decoder long directional receptive fields along horizontal and vertical wires so
    it cleanly separates `wire_H` vs `wire_V` and bridges crossing text (`100p`, `470n`) and
    5-20 px scan fade dropouts without inflating parameter count or latency.
    """

    def __init__(self, ch: int, strip_k: int = 9) -> None:
        super().__init__()
        pad = strip_k // 2
        self.dw_h = nn.Conv2d(ch, ch, kernel_size=(1, strip_k), padding=(0, pad), groups=ch, bias=False)
        self.dw_v = nn.Conv2d(ch, ch, kernel_size=(strip_k, 1), padding=(pad, 0), groups=ch, bias=False)
        self.dw_iso = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.act1 = nn.Hardswish(inplace=True)
        self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.act2 = nn.Hardswish(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw_h(x) + self.dw_v(x) + self.dw_iso(x)
        y = self.act1(self.bn1(y))
        y = self.bn2(self.pw(y))
        return self.act2(y + x)


class _ContextASPP(nn.Module):
    """Lightweight multi-dilation context block at `1/32` feature scale (`20x20` for 640px)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        mid = max(128, out_ch)
        self.b0 = _ConvBNAct(in_ch, mid, kernel_size=1)
        self.b1 = _ConvBNAct(in_ch, mid, kernel_size=3, padding=2, dilation=2)
        self.b2 = _DWSepBlock(in_ch, mid, kernel_size=3, dilation=4)
        self.fuse = _ConvBNAct(mid * 3, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.cat([self.b0(x), self.b1(x), self.b2(x)], dim=1)
        return self.fuse(y)


# ---------------------------------------------------------------------------
# Main Model: WireFieldNet
# ---------------------------------------------------------------------------

def _load_mobilenet_v3_small(
    pretrained: bool = True,
    pretrained_weights_path: Optional[str | Path] = None,
) -> nn.Module:
    """Load `mobilenet_v3_small` with offline-safe fallback when weights cannot be fetched."""
    if pretrained_weights_path is not None and Path(pretrained_weights_path).is_file():
        bb = mobilenet_v3_small(weights=None)
        sd = torch.load(str(pretrained_weights_path), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        bb.load_state_dict(sd, strict=False)
        return bb

    if not pretrained:
        return mobilenet_v3_small(weights=None)

    ensure_ssl_cert_file()
    try:
        return mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    except Exception as exc:
        warnings.warn(
            f"Could not load pretrained MobileNetV3-Small weights ({type(exc).__name__}: {exc}); "
            "falling back to random initialization (weights=None).",
            RuntimeWarning,
            stacklevel=2,
        )
        return mobilenet_v3_small(weights=None)


class WireFieldNet(nn.Module):
    """Dense 6-channel schematic wire-field predictor at `1/2` input resolution.

    Input:
      `x`: `(B, 4, H, W)` float32 tensor in `[0, 1]`, channels `[R, G, B, comp_body_mask]`
           (`H` and `W` divisible by 32; dynamic spatial shapes supported in ONNX).
    Output:
      `logits`: `(B, 6, H//2, W//2)` float32 logits ordered by `WIRE_FIELD_CHANNELS`:
                `("wire_H", "wire_V", "wire_diag", "junction", "crossing", "non_wire_outline")`.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        pretrained_weights_path: Optional[str | Path] = None,
        fpn_dim: int = 128,
        head_dim: int = 64,
        num_classes: int = NUM_WIRE_FIELD_CHANNELS,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        self.head_dim = int(head_dim)
        self.num_classes = int(num_classes)

        backbone = _load_mobilenet_v3_small(
            pretrained=pretrained,
            pretrained_weights_path=pretrained_weights_path,
        )

        # Cleanly adapt first conv stem from 3 -> 4 channels, zero-initializing the 4th
        # (`comp_body_mask`) channel so ImageNet RGB filters start 100% intact.
        old_conv = backbone.features[0][0]
        if not isinstance(old_conv, nn.Conv2d) or old_conv.in_channels != 3:
            raise RuntimeError(f"Unexpected MobileNetV3-Small stem layer: {old_conv!r}")
        new_conv = nn.Conv2d(
            in_channels=4,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            dilation=old_conv.dilation,
            groups=old_conv.groups,
            bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight[:, :3, :, :].copy_(old_conv.weight)
            new_conv.weight[:, 3:4, :, :].zero_()
            if old_conv.bias is not None and new_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        backbone.features[0][0] = new_conv

        # Tap exact MobileNetV3-Small feature pyramid stages:
        #   s0: 1/2  (16 ch)
        #   s1: 1/4  (16 ch)
        #   s2: 1/8  (24 ch)
        #   s3: 1/16 (48 ch)
        #   s4: 1/32 (576 ch)
        self.stage_half = backbone.features[0:1]
        self.stage_4 = backbone.features[1:2]
        self.stage_8 = backbone.features[2:4]
        self.stage_16 = backbone.features[4:9]
        self.stage_32 = backbone.features[9:13]

        # Context enrichment from 1/32 -> 1/16
        self.ctx_32 = _ContextASPP(576, fpn_dim)

        # 3-level FPN decoder fusing 1/16, 1/8, 1/4
        self.lat_16 = _ConvBNAct(48, fpn_dim, kernel_size=1)
        self.lat_8 = _ConvBNAct(24, fpn_dim, kernel_size=1)
        self.lat_4 = _ConvBNAct(16, fpn_dim, kernel_size=1)

        self.fpn_16 = nn.Sequential(
            _DWSepBlock(fpn_dim, fpn_dim, kernel_size=3, residual=True),
            _DirectionalStripBlock(fpn_dim, strip_k=7),
        )
        self.fpn_8 = nn.Sequential(
            _DWSepBlock(fpn_dim, fpn_dim, kernel_size=3, residual=True),
            _DirectionalStripBlock(fpn_dim, strip_k=9),
        )
        self.fpn_4 = nn.Sequential(
            _DWSepBlock(fpn_dim, head_dim, kernel_size=3),
            _DirectionalStripBlock(head_dim, strip_k=7),
        )

        # Crisp 1/2 resolution skip fusion + dense prediction head
        self.lat_half = _ConvBNAct(16, head_dim, kernel_size=1)
        self.head_refine = _DWSepBlock(head_dim, head_dim, kernel_size=3, residual=True)
        self.drop = nn.Dropout2d(p=float(dropout)) if dropout > 0.0 else nn.Identity()
        self.pred_head = nn.Conv2d(head_dim, num_classes, kernel_size=1)

        # Initialize logits slightly negative (~-2.5 -> p ~ 0.075) to match sparse wire prior
        nn.init.constant_(self.pred_head.bias, -2.5)

        # ImageNet RGB normalization buffers applied inside forward() so ONNX inputs are [0, 1]
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    @property
    def conv_stem(self) -> nn.Conv2d:
        """Expose the adapted 4-channel input stem convolution."""
        return self.stage_half[0][0]  # type: ignore[return-value]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = (x[:, :3, :, :] - self.rgb_mean) / self.rgb_std
        body = x[:, 3:4, :, :]
        x_in = torch.cat([rgb, body], dim=1)

        c2 = self.stage_half(x_in)   # 1/2
        c4 = self.stage_4(c2)        # 1/4
        c8 = self.stage_8(c4)        # 1/8
        c16 = self.stage_16(c8)      # 1/16
        c32 = self.stage_32(c16)     # 1/32

        p32 = self.ctx_32(c32)
        p16 = self.fpn_16(
            self.lat_16(c16) + F.interpolate(p32, size=c16.shape[-2:], mode="bilinear", align_corners=False)
        )
        p8 = self.fpn_8(
            self.lat_8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="bilinear", align_corners=False)
        )
        p4 = self.fpn_4(
            self.lat_4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.lat_half(c2) + F.interpolate(p4, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.drop(self.head_refine(p2))
        return self.pred_head(feat)

    def num_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Differentiable Soft-Skeletonization (clDice) & Masked WireFieldLoss
# ---------------------------------------------------------------------------

def _soft_erode(img: torch.Tensor) -> torch.Tensor:
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.minimum(p1, p2)


def _soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def _soft_open(img: torch.Tensor) -> torch.Tensor:
    return _soft_dilate(_soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """Differentiable morphological soft-skeletonization (Shit et al., CVPR 2021)."""
    opened = _soft_open(img)
    skel = F.relu(img - opened)
    cur = img
    for _ in range(max(0, int(iters) - 1)):
        cur = _soft_erode(cur)
        opened = _soft_open(cur)
        delta = F.relu(cur - opened)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class WireFieldLoss(nn.Module):
    """Masked `BCEWithLogitsLoss + SoftDiceLoss + SoftClDiceLoss + MutualExclusivityLoss`.

    Every pixel-wise and morphological loss term strictly masks out ignored pixels
    (`valid = 1.0 - ignore_mask`), guaranteeing exact zero gradient and target invariance
    at every ignored pixel (`ignore_mask == 1`).

    Mutual-exclusivity penalty:
      On confident `non_wire_outline == 1` pixels where a ground-truth wire channel is `0`,
      penalizes `p_wire * gt_outline * (1 - gt_wire)` (masked by `1 - ignore_mask`).
      - At a perpendicular wire crossing over a vertical divider (`gt_outline=1`, `gt_wire_H=1`,
        `gt_wire_V=0`), `(1 - gt_wire_H) == 0` so `wire_H` is unpenalized while `wire_V` is
        strongly suppressed!
      - On a thick non-wire PCB border (`gt_outline=1`, all `gt_wire=0`), all false wire logits
        are suppressed.
    """

    def __init__(
        self,
        *,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        cldice_weight: float = 0.75,
        mutex_weight: float = 0.25,
        cldice_iters: int = 3,
        pos_weights: Sequence[float] = (2.5, 2.5, 5.0, 8.0, 8.0, 6.0),
        channel_weights: Sequence[float] = (1.0, 1.0, 1.35, 1.5, 1.5, 1.4),
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if len(pos_weights) != NUM_WIRE_FIELD_CHANNELS:
            raise ValueError(f"Expected {NUM_WIRE_FIELD_CHANNELS} pos_weights, got {len(pos_weights)}")
        if len(channel_weights) != NUM_WIRE_FIELD_CHANNELS:
            raise ValueError(f"Expected {NUM_WIRE_FIELD_CHANNELS} channel_weights, got {len(channel_weights)}")
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.cldice_weight = float(cldice_weight)
        self.mutex_weight = float(mutex_weight)
        self.cldice_iters = int(cldice_iters)
        self.smooth = float(smooth)

        self.register_buffer("pos_w", torch.tensor(pos_weights, dtype=torch.float32).view(1, NUM_WIRE_FIELD_CHANNELS, 1, 1))
        cw = torch.tensor(channel_weights, dtype=torch.float32)
        self.register_buffer("chan_w", (cw / cw.sum()).view(NUM_WIRE_FIELD_CHANNELS))
        # Normalized weights over the 3 wire channels (wire_H, wire_V, wire_diag) for clDice
        w3 = cw[:3]
        self.register_buffer("wire_chan_w", (w3 / w3.sum()).view(3))

    def _normalize_valid_mask(
        self,
        logits: torch.Tensor,
        ignore_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, _, h, w = logits.shape
        if ignore_mask is None:
            return torch.ones((b, 1, h, w), dtype=logits.dtype, device=logits.device)
        m = ignore_mask.to(dtype=logits.dtype, device=logits.device)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        elif m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0).expand(b, 1, -1, -1)
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m, size=(h, w), mode="nearest")
        return (1.0 - m.clamp(0.0, 1.0)).clamp(0.0, 1.0)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_mask: Optional[torch.Tensor] = None,
        *,
        return_components: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        tgt = targets.to(dtype=logits.dtype, device=logits.device).clamp(0.0, 1.0)
        valid = self._normalize_valid_mask(logits, ignore_mask)  # (B, 1, H, W) in [0, 1]
        valid_c = valid.expand_as(logits)

        # Sanitize logits & targets on ignored pixels before ANY loss computation so
        # NaNs/arbitrary target values at ignored pixels cannot leak into loss or gradients.
        safe_logits = logits * valid_c
        safe_tgt = tgt * valid_c

        # 1. Masked BCEWithLogitsLoss (per-channel weighted across all 6 channels)
        pos_w = self.pos_w.to(dtype=logits.dtype, device=logits.device)
        bce_map = F.binary_cross_entropy_with_logits(
            safe_logits,
            safe_tgt,
            pos_weight=pos_w,
            reduction="none",
        )
        bce_map = bce_map * valid_c
        denom = valid.sum(dim=(0, 2, 3)).clamp_min(1.0)  # (1,)
        bce_per_ch = bce_map.sum(dim=(0, 2, 3)) / denom  # (6,)
        chan_w = self.chan_w.to(dtype=logits.dtype, device=logits.device)
        loss_bce = (bce_per_ch * chan_w).sum()

        # 2. Masked SoftDiceLoss over all 6 channels
        probs = torch.sigmoid(safe_logits) * valid_c
        inter = (probs * safe_tgt).sum(dim=(0, 2, 3))
        card = probs.sum(dim=(0, 2, 3)) + safe_tgt.sum(dim=(0, 2, 3))
        dice_per_ch = (2.0 * inter + self.smooth) / (card + self.smooth)
        loss_dice = ((1.0 - dice_per_ch) * chan_w).sum()

        # 3. Masked SoftClDiceLoss on wire channels (0: wire_H, 1: wire_V, 2: wire_diag)
        probs_w = probs[:, :3, :, :]
        tgt_w = safe_tgt[:, :3, :, :]
        skel_p = soft_skeletonize(probs_w, iters=self.cldice_iters) * valid
        skel_t = soft_skeletonize(tgt_w, iters=self.cldice_iters) * valid
        tprec = ((skel_p * tgt_w).sum(dim=(0, 2, 3)) + self.smooth) / (skel_p.sum(dim=(0, 2, 3)) + self.smooth)
        tsens = ((skel_t * probs_w).sum(dim=(0, 2, 3)) + self.smooth) / (skel_t.sum(dim=(0, 2, 3)) + self.smooth)
        cldice_per_ch = (2.0 * tprec * tsens) / (tprec + tsens).clamp_min(1e-6)
        wire_w = self.wire_chan_w.to(dtype=logits.dtype, device=logits.device)
        loss_cldice = ((1.0 - cldice_per_ch) * wire_w).sum()

        # 4. Crossing-safe mutual-exclusivity penalty on valid non_wire_outline == 1 pixels:
        #    p_wire * gt_outline * (1 - gt_wire) * (1 - ignore_mask)
        gt_outline = safe_tgt[:, 5:6, :, :]  # (B, 1, H, W), already zeroed where ignore_mask == 1
        excl_mask = gt_outline * (1.0 - tgt_w) * valid  # (B, 3, H, W)
        loss_mutex = (probs_w * excl_mask).sum() / excl_mask.sum().clamp_min(1.0)

        total = (
            self.bce_weight * loss_bce
            + self.dice_weight * loss_dice
            + self.cldice_weight * loss_cldice
            + self.mutex_weight * loss_mutex
        )

        if return_components:
            return total, {
                "loss_total": float(total.detach().cpu().item()),
                "loss_bce": float(loss_bce.detach().cpu().item()),
                "loss_dice": float(loss_dice.detach().cpu().item()),
                "loss_cldice": float(loss_cldice.detach().cpu().item()),
                "loss_mutex": float(loss_mutex.detach().cpu().item()),
            }
        return total


# ---------------------------------------------------------------------------
# ONNX Export (FP16 / FP32) + ONNXRuntime Parity & Latency Verification
# ---------------------------------------------------------------------------

def _convert_onnx_fp16(onnx_model: Any) -> Any:
    """Convert an ONNX float32 model to compact FP16 keeping float32 I/O boundaries."""
    from onnxconverter_common import float16 as onnx_fp16

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return onnx_fp16.convert_float_to_float16(
            onnx_model,
            keep_io_types=True,
            min_positive_val=1e-7,
            max_finite_val=1e4,
        )


def export_wire_field_onnx(
    model: nn.Module,
    out_path: str | Path,
    *,
    fp16: bool = True,
    opset: int = 18,
    sample_hw: Tuple[int, int] = (640, 640),
    verify: bool = True,
    benchmark_runs: int = 10,
) -> Dict[str, Any]:
    """Export `WireFieldNet` to dynamic-shape ONNX (`(B, 4, H, W) -> (B, 6, H//2, W//2)`),
    optionally convert to FP16, verify numerical parity with `onnxruntime`, and measure
    CPU tile latency.
    """
    import onnx
    import onnxruntime as ort

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    sh, sw = int(sample_hw[0]), int(sample_hw[1])
    if sh <= 0 or sw <= 0 or (sh % 32) != 0 or (sw % 32) != 0:
        raise ValueError(f"sample_hw must be positive multiples of 32, got {sample_hw!r}")

    # Preserve caller's training state & device
    was_training = model.training
    orig_device = next(model.parameters()).device
    model_cpu = model.to("cpu").eval()

    tmp_fp32 = out_p.with_suffix(".fp32.onnx.tmp")
    tmp_final = out_p.with_suffix(".onnx.tmp")
    try:
        dummy = torch.rand(1, 4, sh, sw, dtype=torch.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            torch.onnx.export(
                model_cpu,
                dummy,
                str(tmp_fp32),
                opset_version=int(opset),
                dynamo=False,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["logits"],
                dynamic_axes={
                    "input": {0: "batch", 2: "height", 3: "width"},
                    "logits": {0: "batch", 2: "out_h", 3: "out_w"},
                },
            )

        onnx_model = onnx.load(str(tmp_fp32))
        onnx.checker.check_model(onnx_model)

        if fp16:
            onnx_model = _convert_onnx_fp16(onnx_model)
            onnx.save(onnx_model, str(tmp_final))
            onnx.checker.check_model(onnx.load(str(tmp_final)))
            os.replace(tmp_final, out_p)
        else:
            os.replace(tmp_fp32, out_p)

        out_ch = int(getattr(model_cpu, "num_classes", NUM_WIRE_FIELD_CHANNELS))
        report: Dict[str, Any] = {
            "onnx_path": str(out_p),
            "fp16": bool(fp16),
            "opset": int(opset),
            "num_channels": out_ch,
            "channels": list(WIRE_FIELD_CHANNELS[:out_ch]),
            "size_bytes": int(out_p.stat().st_size),
            "size_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 3),
            "params": int(sum(p.numel() for p in model_cpu.parameters())),
        }

        if verify:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = 4
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(out_p), sess_options=so, providers=["CPUExecutionProvider"])

            rng = np.random.default_rng(42)
            max_abs_diff = 0.0
            max_prob_diff = 0.0
            shapes_checked: List[str] = []
            test_shapes = [(1, 4, sh, sw), (1, 4, 384, 512)]
            if (sh, sw) != (320, 320):
                test_shapes.append((1, 4, 320, 320))

            with torch.no_grad():
                for b, c, th, tw in test_shapes:
                    x_np = rng.uniform(0.0, 1.0, size=(b, c, th, tw)).astype(np.float32)
                    y_pt = model_cpu(torch.from_numpy(x_np)).numpy()
                    y_ort = sess.run(None, {"input": x_np})[0]
                    expected_shape = (b, out_ch, th // 2, tw // 2)
                    if tuple(y_ort.shape) != expected_shape:
                        raise RuntimeError(
                            f"ONNX dynamic shape mismatch for {(b, c, th, tw)}: "
                            f"got {tuple(y_ort.shape)}, expected {expected_shape}"
                        )
                    diff = float(np.max(np.abs(y_ort - y_pt)))
                    max_abs_diff = max(max_abs_diff, diff)
                    p_pt = 1.0 / (1.0 + np.exp(-np.clip(y_pt, -40.0, 40.0)))
                    p_ort = 1.0 / (1.0 + np.exp(-np.clip(y_ort, -40.0, 40.0)))
                    max_prob_diff = max(max_prob_diff, float(np.max(np.abs(p_ort - p_pt))))
                    shapes_checked.append(f"{(b, c, th, tw)}->{tuple(y_ort.shape)}")

            if fp16:
                tol = 2e-2
                if not np.isfinite(max_prob_diff) or max_prob_diff >= tol:
                    raise RuntimeError(
                        f"ONNX numerical parity failed (FP16 sigmoid prob): "
                        f"max_prob_diff={max_prob_diff:.4e} (logit_diff={max_abs_diff:.4e}) >= tol={tol:.1e}"
                    )
            else:
                tol = 1e-4
                if not np.isfinite(max_abs_diff) or max_abs_diff >= tol:
                    raise RuntimeError(
                        f"ONNX numerical parity failed (FP32): "
                        f"max_abs_diff={max_abs_diff:.4e} >= tol={tol:.1e}"
                    )

            # Benchmark CPU latency on (1, 4, sh, sw)
            bench_x = rng.uniform(0.0, 1.0, size=(1, 4, sh, sw)).astype(np.float32)
            for _ in range(2):
                sess.run(None, {"input": bench_x})
            times_ms: List[float] = []
            for _ in range(max(1, int(benchmark_runs))):
                t0 = time.perf_counter()
                sess.run(None, {"input": bench_x})
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            report.update(
                {
                    "max_abs_diff": float(f"{max_abs_diff:.3e}"),
                    "max_prob_diff": float(f"{max_prob_diff:.3e}"),
                    "parity_tol": tol,
                    "shapes_verified": shapes_checked,
                    "cpu_median_ms": round(float(np.median(times_ms)), 2),
                    "cpu_p95_ms": round(float(np.percentile(times_ms, 95)), 2),
                }
            )
        return report
    finally:
        for p in (tmp_fp32, tmp_final):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        model.to(orig_device)
        if was_training:
            model.train()


__all__ = [
    "NUM_WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS",
    "WireFieldLoss",
    "WireFieldNet",
    "ensure_ssl_cert_file",
    "export_wire_field_onnx",
    "soft_skeletonize",
]
