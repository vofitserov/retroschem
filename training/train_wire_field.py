#!/usr/bin/env python3
"""
Stage 3 MPS Trainer & FP16 ONNX Exporter for 6-channel `wire_field.onnx`.

Runs cleanly under `.venv-train` (`torch 2.15.0` on Apple Silicon MPS, `torchvision 0.29.2`,
`onnx 1.23.2`, `onnxruntime 1.32.0`, `cv2`, `numpy`; ZERO scipy dependency!).

Features:
  - 6 output channels: `("wire_H", "wire_V", "wire_diag", "junction", "crossing", "non_wire_outline")`.
  - Backward-compatible bit-packed PNG codec supporting BOTH 6-channel PNGs (bit 7 =
    `non_wire_outline`, bits 0..4 = wire/junc/cross, bit 5 = `comp_body_mask`, bit 6 = `ignore_mask`)
    AND legacy 5-channel PNGs (bit 7 == 0 -> `non_wire_outline` all zeros).
  - Schematic-specific augmentations on `(RGB, comp_body_mask, masks_6ch, ignore_mask)`:
      1. Exact 90°/180°/270° rotation with strict `wire_H <-> wire_V` swap on 90°/270°
         while preserving `wire_diag`, `junction`, `crossing`, and `non_wire_outline`!
      2. H/V flips, random scale jitter (`0.75x..1.35x`) + random `640x640` crop/pad.
      3. Brightness/contrast/gamma/paper-tint jitter & random `comp_body_mask` dropout (15%).
      4. Simulated photocopy fade dropouts over wires (keeping GT wire mask = 1).
      5. Random synthetic text & colored callout overlays over wires (keeping GT wire mask = 1
         so the network learns to hallucinate wires right through text and scan fades!).
  - 2-Stage Curriculum:
      * Stage A (default 15 epochs): Synthetic pre-training (`synth_train`, pixel-exact supervision).
      * Stage B (default 25 epochs): Balanced 50% real GT-distilled + 50% synthetic fine-tuning
        with CosineAnnealingLR (`lr=3e-4 -> 1e-5`, AdamW `wd=1e-4`).
  - Optional `--init-ckpt <path.pt>` warm-start (strict=False; copies matching backbone/FPN weights
    and copies the first 5 channels of `pred_head` when upgrading from a 5-channel checkpoint).
  - Best-checkpoint selection on
    `0.42 * wire_clDice + 0.25 * wire_mIoU + 0.18 * junc_cross_f1 + 0.15 * outline_f1`
    computed strictly over non-ignored pixels on `real_val` + `synth_val` (gracefully
    re-normalizing by `/ 0.85` if a val split has zero positive `non_wire_outline` pixels).
  - Safe macOS MPS `--workers 0` default (avoids `torch_shm_manager`) & automatic `SSL_CERT_FILE`
    setup from `certifi` when unset.
  - Exports best checkpoint to compact FP16 ONNX (`--out-onnx`), verifies ONNXRuntime numeric
    parity (`max_prob_diff < 2e-2`) + `640x640` CPU latency benchmark, and writes `metrics.json`.

Usage:
  ./.venv-train/bin/python training/train_wire_field.py \
      --dataset-dir training/wire_field_dataset \
      --out-onnx training/self_improve_staging/candidates/wire_field_candidate.onnx

Smoke verification:
  ./.venv-train/bin/python training/train_wire_field.py \
      --dataset-dir /tmp/wire_field_smoke \
      --work-dir /tmp/wire_field_smoke_run \
      --out-onnx /tmp/wire_field_smoke_run/wire_field_smoke.onnx \
      --epochs-a 1 --epochs-b 0 --max-steps 2 --batch-size 2 --workers 0 --no-pretrained
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.wire_field_net import (
    NUM_WIRE_FIELD_CHANNELS,
    WIRE_FIELD_CHANNELS,
    WireFieldLoss,
    WireFieldNet,
    ensure_ssl_cert_file,
    export_wire_field_onnx,
)


# ---------------------------------------------------------------------------
# Bit-Packed 8-Bit Mask Codec (6-Channel + Legacy 5-Channel Compatible)
# ---------------------------------------------------------------------------

def pack_wire_field_label_bits(
    masks: np.ndarray,
    comp_body_mask: np.ndarray,
    ignore_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Bit-pack `(5|6, H, W)` masks + `comp_body_mask` + `ignore_mask` into `(H, W)` uint8.

    Bit layout:
      - bits 0..4: `wire_H`, `wire_V`, `wire_diag`, `junction`, `crossing`
      - bit 5:     `comp_body_mask`
      - bit 6:     `ignore_mask`
      - bit 7:     `non_wire_outline` (channel 5 when present; 0 for legacy 5-ch inputs)
    """
    if masks.ndim != 3 or masks.shape[0] not in (5, NUM_WIRE_FIELD_CHANNELS):
        raise ValueError(f"Expected masks shape (5|{NUM_WIRE_FIELD_CHANNELS}, H, W), got {masks.shape}")
    h, w = masks.shape[1:]
    if comp_body_mask.shape[:2] != (h, w):
        raise ValueError(f"comp_body_mask shape {comp_body_mask.shape} != {(h, w)}")
    packed = np.zeros((h, w), dtype=np.uint8)
    for b in range(5):
        packed |= ((masks[b] > 127).astype(np.uint8) << b)
    packed |= ((comp_body_mask > 127).astype(np.uint8) << 5)
    if ignore_mask is not None:
        if ignore_mask.shape[:2] != (h, w):
            raise ValueError(f"ignore_mask shape {ignore_mask.shape} != {(h, w)}")
        packed |= ((ignore_mask > 127).astype(np.uint8) << 6)
    if masks.shape[0] == NUM_WIRE_FIELD_CHANNELS:
        packed |= ((masks[5] > 127).astype(np.uint8) << 7)
    return packed


def unpack_wire_field_label_bits(packed: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode bit-packed `(H, W)` uint8 PNG -> `(masks_6ch, comp_body_mask, ignore_mask)` in `{0, 255}`.

    Handles BOTH 6-channel PNGs (bit 7 = `non_wire_outline`) and legacy 5-channel PNGs
    (bit 7 == 0 -> `masks_6ch[5]` is all zeros) without relying on `build_wire_field_dataset.py`.
    """
    if packed.ndim != 2:
        raise ValueError(f"Expected 2D packed label array, got {packed.shape}")
    h, w = packed.shape
    masks_6ch = np.empty((NUM_WIRE_FIELD_CHANNELS, h, w), dtype=np.uint8)
    for b in range(5):
        masks_6ch[b] = np.where((packed & (1 << b)) != 0, 255, 0).astype(np.uint8)
    masks_6ch[5] = np.where((packed & (1 << 7)) != 0, 255, 0).astype(np.uint8)
    comp_body_mask = np.where((packed & (1 << 5)) != 0, 255, 0).astype(np.uint8)
    ignore_mask = np.where((packed & (1 << 6)) != 0, 255, 0).astype(np.uint8)
    return masks_6ch, comp_body_mask, ignore_mask

_OVERLAY_LABELS: Tuple[str, ...] = (
    "100p", "470n", "0.47/50", "5.4V", "R21", "C22", "10/16", "4.7K",
    "22K", "12.8V", "0.01", "L3", "Q4", "47p", "2.2u", "100K", "0.047",
    "3.3K", "-18.5V", "1K", "C19", "R14", "0.1/35", "2SC945", "6.8K",
    "IC1", "D12", "VR2", "24V", "+B", "GND", "560", "8.2K", "330p",
)


# ---------------------------------------------------------------------------
# Schematic-Specific Augmentations (Exact 90° H/V Swap, Fades & Text Over Wires)
# ---------------------------------------------------------------------------

def rotate_wire_field_sample_90(
    rgb: np.ndarray,
    comp_body: np.ndarray,
    masks: np.ndarray,
    ignore_mask: np.ndarray,
    k: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate `(rgb, comp_body, masks, ignore_mask)` by `90 * k` degrees CCW (`np.rot90`),
    strictly swapping `wire_H` (ch 0) <-> `wire_V` (ch 1) when `k % 2 == 1` (90° or 270°),
    while preserving `wire_diag` (2), `junction` (3), `crossing` (4), and `non_wire_outline` (5).
    """
    if masks.ndim != 3 or masks.shape[0] < 2:
        raise ValueError(f"Expected masks shape (C>=2, H, W), got {masks.shape}")
    k_mod = int(k) % 4
    if k_mod == 0:
        return rgb.copy(), comp_body.copy(), masks.copy(), ignore_mask.copy()

    out_rgb = np.ascontiguousarray(np.rot90(rgb, k=k_mod))
    out_cb = np.ascontiguousarray(np.rot90(comp_body, k=k_mod))
    out_ign = np.ascontiguousarray(np.rot90(ignore_mask, k=k_mod))
    n_ch = int(masks.shape[0])
    rot_ch = [np.ascontiguousarray(np.rot90(masks[c], k=k_mod)) for c in range(n_ch)]
    if k_mod in (1, 3):
        rot_ch[0], rot_ch[1] = rot_ch[1], rot_ch[0]
    out_masks = np.stack(rot_ch, axis=0)
    return out_rgb, out_cb, out_masks, out_ign


def _resize_binary_preserve_thin(mask_u8: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """Resize binary `{0, 255}` mask while preserving thin 1-2 px wire continuity on downscale."""
    in_h, in_w = mask_u8.shape[:2]
    if in_h == out_h and in_w == out_w:
        return mask_u8
    if out_h < in_h or out_w < in_w:
        down = cv2.resize(mask_u8, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return np.where(down > 0, 255, 0).astype(np.uint8)
    return cv2.resize(mask_u8, (out_w, out_h), interpolation=cv2.INTER_NEAREST)


def _apply_photocopy_fade_over_wires(
    rgb: np.ndarray,
    masks: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Paint realistic 6-22 px photocopy fades/dropouts directly over wire pixels (GT stays 1)."""
    h, w = rgb.shape[:2]
    wire_union = (masks[0] > 127) | (masks[1] > 127) | (masks[2] > 127)
    ys, xs = np.nonzero(wire_union)
    if ys.size < 20:
        return rgb

    # Estimate paper background tint from bright pixels
    bg_rgb = np.percentile(rgb[::8, ::8].reshape(-1, 3), 90, axis=0).astype(np.float32)
    out = rgb.copy()
    n_fades = rng.randint(2, 5)
    for _ in range(n_fades):
        idx = int(np_rng.integers(0, ys.size))
        cy, cx = int(ys[idx]), int(xs[idx])
        span = rng.randint(6, 22)
        thick = rng.randint(3, 8)
        horiz = bool(masks[0, cy, cx] > 127) or (not bool(masks[1, cy, cx] > 127) and rng.random() < 0.5)
        if horiz:
            x0, x1 = max(0, cx - span // 2), min(w, cx + span // 2 + 1)
            y0, y1 = max(0, cy - thick // 2), min(h, cy + thick // 2 + 1)
        else:
            x0, x1 = max(0, cx - thick // 2), min(w, cx + thick // 2 + 1)
            y0, y1 = max(0, cy - span // 2), min(h, cy + span // 2 + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = out[y0:y1, x0:x1].astype(np.float32)
        strength = rng.uniform(0.65, 0.98)
        mottle = np_rng.uniform(0.80, 1.00, size=(y1 - y0, x1 - x0, 1)).astype(np.float32)
        alpha = np.clip(strength * mottle, 0.0, 1.0)
        blended = roi * (1.0 - alpha) + bg_rgb.reshape(1, 1, 3) * alpha
        out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def _apply_text_callout_over_wires(
    rgb: np.ndarray,
    masks: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Stamp schematic labels (`100p`, `470n`, `R21`, `5.4V`) & colored callouts directly over
    positive wires on RGB while leaving GT wire masks 100% intact (see-through-text learning!).
    """
    h, w = rgb.shape[:2]
    wire_union = (masks[0] > 127) | (masks[1] > 127)
    ys, xs = np.nonzero(wire_union)
    if ys.size < 20:
        return rgb

    out = rgb.copy()
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN)
    n_overlays = rng.randint(2, 6)
    for _ in range(n_overlays):
        idx = int(np_rng.integers(0, ys.size))
        cy, cx = int(ys[idx]), int(xs[idx])
        text = rng.choice(_OVERLAY_LABELS)
        font = rng.choice(fonts)
        scale = rng.uniform(0.38, 0.72)
        thickness = rng.choice([1, 1, 2])
        # Dark neutral ink most of the time; occasional red/blue vintage annotation callout
        if rng.random() < 0.18:
            color = rng.choice([(210, 35, 35), (225, 65, 95), (35, 70, 210)])
        else:
            v = rng.randint(0, 55)
            color = (v, v, v)

        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        if tw < 4 or th < 4:
            continue
        vertical = rng.random() < 0.35
        if not vertical:
            org_x = max(2, min(w - tw - 2, cx - tw // 2 + rng.randint(-6, 6)))
            org_y = max(th + 2, min(h - baseline - 2, cy + th // 2 + rng.randint(-4, 4)))
            cv2.putText(out, text, (org_x, org_y), font, scale, color, thickness, cv2.LINE_AA)
        else:
            # Render onto tiny scratch patch, rotate 90 deg, alpha-composite onto out
            pad = 4
            ph, pw = th + baseline + 2 * pad, tw + 2 * pad
            patch = np.full((ph, pw), 255, dtype=np.uint8)
            cv2.putText(patch, text, (pad, th + pad), font, scale, 0, thickness, cv2.LINE_AA)
            rot = np.rot90(patch, k=rng.choice([1, 3]))
            rh, rw = rot.shape[:2]
            x0 = max(0, min(w - rw, cx - rw // 2 + rng.randint(-5, 5)))
            y0 = max(0, min(h - rh, cy - rh // 2 + rng.randint(-5, 5)))
            if x0 >= 0 and y0 >= 0 and x0 + rw <= w and y0 + rh <= h:
                alpha = ((255.0 - rot.astype(np.float32)) / 255.0)[..., None]
                roi = out[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
                col_arr = np.array(color, dtype=np.float32).reshape(1, 1, 3)
                out[y0 : y0 + rh, x0 : x0 + rw] = np.clip(roi * (1.0 - alpha) + col_arr * alpha, 0, 255).astype(np.uint8)

    # Occasional red/pink/blue highlighter stripe over wires (GT unchanged)
    if rng.random() < 0.20:
        idx = int(np_rng.integers(0, ys.size))
        cy, cx = int(ys[idx]), int(xs[idx])
        x0, x1 = max(0, cx - rng.randint(25, 70)), min(w, cx + rng.randint(25, 70))
        y0, y1 = max(0, cy - rng.randint(6, 16)), min(h, cy + rng.randint(6, 16))
        if x1 > x0 and y1 > y0:
            tint = np.array(rng.choice([(255, 190, 200), (255, 245, 165), (195, 225, 255)]), dtype=np.float32)
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip(roi * 0.72 + tint * 0.28, 0, 255).astype(np.uint8)
    return out


def _apply_photometric_jitter(
    rgb: np.ndarray,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> np.ndarray:
    """Brightness, contrast, gamma, paper-tint, and mild blur/noise jitter."""
    arr = rgb.astype(np.float32) * (1.0 / 255.0)
    # Gamma
    if rng.random() < 0.70:
        gamma = rng.uniform(0.75, 1.35)
        arr = np.power(np.clip(arr, 1e-4, 1.0), gamma)
    # Contrast & brightness
    if rng.random() < 0.80:
        contrast = rng.uniform(0.80, 1.25)
        bright = rng.uniform(-0.08, 0.08)
        arr = (arr - 0.5) * contrast + 0.5 + bright
    # Paper-tint shift (aged cream, yellow, cool blue-gray scans)
    if rng.random() < 0.60:
        tint = np.array(
            [rng.uniform(0.92, 1.04), rng.uniform(0.92, 1.03), rng.uniform(0.86, 1.03)],
            dtype=np.float32,
        ).reshape(1, 1, 3)
        arr = arr * tint
    out = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    # Mild Gaussian blur or scanner grain
    if rng.random() < 0.25:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.35:
        sigma = rng.uniform(2.0, 8.0)
        noise = np_rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return out


def augment_wire_field_sample(
    rgb: np.ndarray,
    comp_body: np.ndarray,
    masks: np.ndarray,
    ignore_mask: np.ndarray,
    *,
    crop_size: int = 640,
    rng: Optional[random.Random] = None,
    np_rng: Optional[np.random.Generator] = None,
    comp_body_dropout_prob: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply full schematic-specific augmentation pipeline returning exact `(crop_size, crop_size)` arrays."""
    if rng is None:
        rng = random.Random()
    if np_rng is None:
        np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))

    n_ch = int(masks.shape[0])

    # 1. Exact 90°/180°/270° rotation with strict wire_H <-> wire_V swap (preserving ch 2..5)
    k_rot = rng.randint(0, 3)
    rgb, comp_body, masks, ignore_mask = rotate_wire_field_sample_90(
        rgb, comp_body, masks, ignore_mask, k_rot
    )

    # 2. Horizontal & vertical flips (preserve H/V/diag/outline semantics!)
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        comp_body = np.ascontiguousarray(comp_body[:, ::-1])
        masks = np.ascontiguousarray(masks[:, :, ::-1])
        ignore_mask = np.ascontiguousarray(ignore_mask[:, ::-1])
    if rng.random() < 0.5:
        rgb = np.ascontiguousarray(rgb[::-1, :, :])
        comp_body = np.ascontiguousarray(comp_body[::-1, :])
        masks = np.ascontiguousarray(masks[:, ::-1, :])
        ignore_mask = np.ascontiguousarray(ignore_mask[::-1, :])

    # 3. Random scale jitter (0.75x..1.35x)
    h, w = rgb.shape[:2]
    scale = rng.uniform(0.75, 1.35)
    nh = max(64, int(round(h * scale)))
    nw = max(64, int(round(w * scale)))
    if nh != h or nw != w:
        interp_rgb = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (nw, nh), interpolation=interp_rgb)
        comp_body = _resize_binary_preserve_thin(comp_body, nw, nh)
        ignore_mask = _resize_binary_preserve_thin(ignore_mask, nw, nh)
        m_scaled = np.empty((n_ch, nh, nw), dtype=np.uint8)
        for c in range(n_ch):
            m_scaled[c] = _resize_binary_preserve_thin(masks[c], nw, nh)
        masks = m_scaled
        h, w = nh, nw

    # 4. Random crop (or pad if smaller than crop_size; padded border marked ignore=255)
    cs = int(crop_size)
    if h < cs or w < cs:
        pad_b = max(0, cs - h)
        pad_r = max(0, cs - w)
        bg_val = tuple(int(v) for v in np.percentile(rgb[::8, ::8].reshape(-1, 3), 90, axis=0))
        rgb = cv2.copyMakeBorder(rgb, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=bg_val)
        comp_body = cv2.copyMakeBorder(comp_body, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=0)
        ignore_mask = cv2.copyMakeBorder(ignore_mask, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=255)
        m_pad = np.zeros((n_ch, h + pad_b, w + pad_r), dtype=np.uint8)
        m_pad[:, :h, :w] = masks
        masks = m_pad
        h, w = h + pad_b, w + pad_r

    y0 = rng.randint(0, h - cs) if h > cs else 0
    x0 = rng.randint(0, w - cs) if w > cs else 0
    rgb = np.ascontiguousarray(rgb[y0 : y0 + cs, x0 : x0 + cs])
    comp_body = np.ascontiguousarray(comp_body[y0 : y0 + cs, x0 : x0 + cs])
    masks = np.ascontiguousarray(masks[:, y0 : y0 + cs, x0 : x0 + cs])
    ignore_mask = np.ascontiguousarray(ignore_mask[y0 : y0 + cs, x0 : x0 + cs])

    # 5. Simulated photocopy fade dropouts over wires (GT masks stay 255!)
    if rng.random() < 0.45:
        rgb = _apply_photocopy_fade_over_wires(rgb, masks, rng, np_rng)

    # 6. Random synthetic text & callout overlays over wires (GT masks stay 255!)
    if rng.random() < 0.55:
        rgb = _apply_text_callout_over_wires(rgb, masks, rng, np_rng)

    # 7. Photometric brightness/contrast/gamma/paper-tint jitter
    rgb = _apply_photometric_jitter(rgb, rng, np_rng)

    # 8. Random comp_body_mask channel dropout (15% robustness against Layer-3 misses)
    if rng.random() < float(comp_body_dropout_prob):
        comp_body = np.zeros_like(comp_body)

    return rgb, comp_body, masks, ignore_mask


def _downsample_targets_half(
    masks: np.ndarray,
    ignore_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Max-pool `(C, H, W)` targets & `(H, W)` ignore mask to `1/2` resolution `(H//2, W//2)`.

    2x2 block max-pooling guarantees 1-px thin wires and dotted outlines never break at `1/2` stride.
    """
    n_ch = int(masks.shape[0])
    h, w = ignore_mask.shape
    h2, w2 = h // 2, w // 2
    m_c = (masks[:, : h2 * 2, : w2 * 2] > 127).astype(np.float32)
    m_half = m_c.reshape(n_ch, h2, 2, w2, 2).max(axis=(2, 4))

    ign_c = (ignore_mask[: h2 * 2, : w2 * 2] > 127).astype(np.float32)
    ign_half = ign_c.reshape(h2, 2, w2, 2).max(axis=(1, 3))
    # Never drop a verified positive pixel that sits adjacent to an ignored pixel
    has_pos = m_half.max(axis=0) > 0.5
    ign_half[has_pos] = 0.0
    return m_half.astype(np.float32), ign_half[None, :, :].astype(np.float32)


def _pad_eval_to_32(
    rgb: np.ndarray,
    comp_body: np.ndarray,
    masks: np.ndarray,
    ignore_mask: np.ndarray,
    max_side: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic center-crop (if > max_side) & pad to multiple of 32 for validation."""
    n_ch = int(masks.shape[0])
    h, w = rgb.shape[:2]
    if h > max_side or w > max_side:
        nh, nw = min(h, max_side), min(w, max_side)
        y0, x0 = (h - nh) // 2, (w - nw) // 2
        rgb = rgb[y0 : y0 + nh, x0 : x0 + nw]
        comp_body = comp_body[y0 : y0 + nh, x0 : x0 + nw]
        masks = masks[:, y0 : y0 + nh, x0 : x0 + nw]
        ignore_mask = ignore_mask[y0 : y0 + nh, x0 : x0 + nw]
        h, w = nh, nw

    pad_h = (32 - (h % 32)) % 32
    pad_w = (32 - (w % 32)) % 32
    if pad_h > 0 or pad_w > 0:
        rgb = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
        comp_body = cv2.copyMakeBorder(comp_body, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
        ignore_mask = cv2.copyMakeBorder(ignore_mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255)
        m_p = np.zeros((n_ch, h + pad_h, w + pad_w), dtype=np.uint8)
        m_p[:, :h, :w] = masks
        masks = m_p
    return rgb, comp_body, masks, ignore_mask


# ---------------------------------------------------------------------------
# PyTorch Datasets (Stage A Pure-Synth, Stage B 50/50 Real+Synth, Validation)
# ---------------------------------------------------------------------------

def _load_sample_files(dataset_dir: Path, rec: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bgr = cv2.imread(str(dataset_dir / rec["image_rel"]), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing image: {dataset_dir / rec['image_rel']}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    packed = cv2.imread(str(dataset_dir / rec["label_rel"]), cv2.IMREAD_GRAYSCALE)
    if packed is None:
        raise FileNotFoundError(f"Missing labels: {dataset_dir / rec['label_rel']}")
    masks_6ch, comp_body, ignore_mask = unpack_wire_field_label_bits(packed)
    return rgb, comp_body, masks_6ch, ignore_mask


def _to_tensors(
    rgb: np.ndarray,
    comp_body: np.ndarray,
    masks: np.ndarray,
    ignore_mask: np.ndarray,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h, w = rgb.shape[:2]
    x = np.empty((4, h, w), dtype=np.float32)
    x[0:3] = np.transpose(rgb, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
    x[3] = (comp_body > 127).astype(np.float32)
    tgt_half, ign_half = _downsample_targets_half(masks, ignore_mask)
    return torch.from_numpy(x), torch.from_numpy(tgt_half), torch.from_numpy(ign_half)


class WireFieldDataset(Dataset):
    """Single-split or validation dataset loading bit-packed wire-field samples."""

    def __init__(
        self,
        dataset_dir: Path,
        records: Sequence[Dict[str, Any]],
        *,
        train: bool = True,
        crop_size: int = 640,
        seed: int = 42,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.records = list(records)
        self.train = bool(train)
        self.crop_size = int(crop_size)
        self.base_seed = int(seed)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rec = self.records[idx]
        rgb, comp_body, masks_6ch, ignore_mask = _load_sample_files(self.dataset_dir, rec)
        if self.train:
            rgb, comp_body, masks_6ch, ignore_mask = augment_wire_field_sample(
                rgb, comp_body, masks_6ch, ignore_mask, crop_size=self.crop_size
            )
        else:
            rgb, comp_body, masks_6ch, ignore_mask = _pad_eval_to_32(
                rgb, comp_body, masks_6ch, ignore_mask
            )
        return _to_tensors(rgb, comp_body, masks_6ch, ignore_mask)


class BalancedRealSynthDataset(Dataset):
    """Stage B dataset sampling exactly `50%` real GT-distilled + `50%` synthetic per epoch."""

    def __init__(
        self,
        dataset_dir: Path,
        real_records: Sequence[Dict[str, Any]],
        synth_records: Sequence[Dict[str, Any]],
        *,
        epoch_samples: Optional[int] = None,
        crop_size: int = 640,
        real_ratio: float = 0.50,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.real_records = list(real_records)
        self.synth_records = list(synth_records)
        self.crop_size = int(crop_size)
        self.real_ratio = float(real_ratio)
        if epoch_samples is not None:
            self._length = max(1, int(epoch_samples))
        else:
            self._length = max(len(self.real_records) * 2, len(self.synth_records))

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_real = bool(self.real_records) and (
            not self.synth_records or random.random() < self.real_ratio
        )
        if use_real:
            rec = self.real_records[random.randrange(len(self.real_records))]
        else:
            rec = self.synth_records[random.randrange(len(self.synth_records))]
        rgb, comp_body, masks_6ch, ignore_mask = _load_sample_files(self.dataset_dir, rec)
        rgb, comp_body, masks_6ch, ignore_mask = augment_wire_field_sample(
            rgb, comp_body, masks_6ch, ignore_mask, crop_size=self.crop_size
        )
        return _to_tensors(rgb, comp_body, masks_6ch, ignore_mask)


# ---------------------------------------------------------------------------
# Validation Metrics (Zero-SciPy Morphological clDice, Wire mIoU, Junc/Cross F1)
# ---------------------------------------------------------------------------

_SKEL_KERNEL = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def _binary_skeleton_cv2(mask_bool: np.ndarray, max_iters: int = 12) -> np.ndarray:
    """Fast pure-OpenCV morphological skeletonization (zero scipy/skimage dependency)."""
    img = (mask_bool.astype(np.uint8)) * 255
    if not np.any(img):
        return np.zeros_like(mask_bool, dtype=np.bool_)
    skel = np.zeros_like(img)
    for _ in range(max_iters):
        eroded = cv2.erode(img, _SKEL_KERNEL)
        opened = cv2.dilate(eroded, _SKEL_KERNEL)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if not np.any(img):
            break
    return skel > 0


@torch.no_grad()
def evaluate_split(
    model: WireFieldNet,
    dataset_dir: Path,
    records: Sequence[Dict[str, Any]],
    device: torch.device,
    *,
    thr: float = 0.50,
    max_samples: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate `wire_clDice`, `wire_mIoU`, `junc_cross_f1`, `outline_f1`, `outline_iou`,
    and composite selection score strictly over valid (`ignore_mask == 0`) pixels:
      `0.42 * wire_clDice + 0.25 * wire_mIoU + 0.18 * junc_cross_f1 + 0.15 * outline_f1`
    (re-normalized over `0.85` if a val set has zero positive `non_wire_outline` pixels).
    """
    if not records:
        return {
            "wire_clDice": 0.0,
            "wire_mIoU": 0.0,
            "junc_cross_f1": 0.0,
            "outline_f1": 0.0,
            "outline_iou": 0.0,
            "outline_has_gt": 0.0,
            "score": 0.0,
            "n_samples": 0.0,
        }

    model.eval()
    eval_recs = list(records[:max_samples]) if max_samples is not None else list(records)

    tp = np.zeros(NUM_WIRE_FIELD_CHANNELS, dtype=np.float64)
    fp = np.zeros(NUM_WIRE_FIELD_CHANNELS, dtype=np.float64)
    fn = np.zeros(NUM_WIRE_FIELD_CHANNELS, dtype=np.float64)

    cl_tprec_num = np.zeros(3, dtype=np.float64)
    cl_tprec_den = np.zeros(3, dtype=np.float64)
    cl_tsens_num = np.zeros(3, dtype=np.float64)
    cl_tsens_den = np.zeros(3, dtype=np.float64)

    for rec in eval_recs:
        rgb, comp_body, masks_6ch, ignore_mask = _load_sample_files(dataset_dir, rec)
        rgb, comp_body, masks_6ch, ignore_mask = _pad_eval_to_32(rgb, comp_body, masks_6ch, ignore_mask)
        x_t, tgt_t, ign_t = _to_tensors(rgb, comp_body, masks_6ch, ignore_mask)

        logits = model(x_t.unsqueeze(0).to(device))
        probs = torch.sigmoid(logits)[0].detach().cpu().numpy()  # (6, H2, W2)
        tgt = tgt_t.numpy() > 0.5                                 # (6, H2, W2)
        valid = ign_t.numpy()[0] < 0.5                            # (H2, W2)

        for c in range(NUM_WIRE_FIELD_CHANNELS):
            p_b = (probs[c] >= thr) & valid
            t_b = tgt[c] & valid
            tp[c] += float(np.count_nonzero(p_b & t_b))
            fp[c] += float(np.count_nonzero(p_b & (~t_b)))
            fn[c] += float(np.count_nonzero((~p_b) & t_b))

            if c < 3:
                sp = _binary_skeleton_cv2(p_b)
                st = _binary_skeleton_cv2(t_b)
                cl_tprec_num[c] += float(np.count_nonzero(sp & t_b))
                cl_tprec_den[c] += float(np.count_nonzero(sp))
                cl_tsens_num[c] += float(np.count_nonzero(st & p_b))
                cl_tsens_den[c] += float(np.count_nonzero(st))

    eps = 1e-6
    ious = (tp + eps) / (tp + fp + fn + eps)
    f1s = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)

    tprec = (cl_tprec_num + eps) / (cl_tprec_den + eps)
    tsens = (cl_tsens_num + eps) / (cl_tsens_den + eps)
    cldices = (2.0 * tprec * tsens) / np.maximum(tprec + tsens, eps)

    # Average over active ground-truth wire channels (handles tiny smoke val splits lacking wire_diag cleanly)
    active_w = [c for c in range(3) if (tp[c] + fn[c]) > 0] or [0, 1, 2]
    active_jc = [c for c in (3, 4) if (tp[c] + fn[c]) > 0] or [3, 4]

    wire_miou = float(np.mean([ious[c] for c in active_w]))
    wire_cldice = float(np.mean([cldices[c] for c in active_w]))
    junc_cross_f1 = float(np.mean([f1s[c] for c in active_jc]))

    has_outline_gt = (tp[5] + fn[5]) > 0
    outline_f1 = float(f1s[5]) if has_outline_gt else 0.0
    outline_iou = float(ious[5]) if has_outline_gt else 0.0

    if has_outline_gt:
        score = 0.42 * wire_cldice + 0.25 * wire_miou + 0.18 * junc_cross_f1 + 0.15 * outline_f1
    else:
        score = (0.42 * wire_cldice + 0.25 * wire_miou + 0.18 * junc_cross_f1) / 0.85

    return {
        "wire_clDice": round(wire_cldice, 4),
        "wire_mIoU": round(wire_miou, 4),
        "junc_cross_f1": round(junc_cross_f1, 4),
        "outline_f1": round(outline_f1, 4),
        "outline_iou": round(outline_iou, 4),
        "outline_has_gt": float(1.0 if has_outline_gt else 0.0),
        "score": round(score, 4),
        "iou_wire_H": round(float(ious[0]), 4),
        "iou_wire_V": round(float(ious[1]), 4),
        "iou_wire_diag": round(float(ious[2]), 4),
        "f1_junction": round(float(f1s[3]), 4),
        "f1_crossing": round(float(f1s[4]), 4),
        "n_samples": float(len(eval_recs)),
    }


# ---------------------------------------------------------------------------
# Device, Warm-Start Loader & Curriculum Trainer
# ---------------------------------------------------------------------------

def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_arg)


def load_init_checkpoint(
    model: WireFieldNet,
    ckpt_path: Path,
    *,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Warm-start `model` from a prior `.pt` checkpoint (`strict=False`).

    Copies all matching backbone/FPN/decoder weights verbatim and, if the final head
    (`pred_head.weight` / `pred_head.bias`) has a different channel count (e.g. 5 -> 6),
    copies the first `min(src_ch, dst_ch)` channels while keeping new channels freshly initialized.
    """
    ckpt_p = Path(ckpt_path)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Init checkpoint not found: {ckpt_p}")

    raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "model_state_dict" in raw:
        src_sd = raw["model_state_dict"]
    elif isinstance(raw, dict) and "state_dict" in raw:
        src_sd = raw["state_dict"]
    elif isinstance(raw, dict):
        src_sd = raw
    else:
        raise ValueError(f"Unsupported checkpoint format at {ckpt_p}: {type(raw)!r}")

    dst_sd = model.state_dict()
    to_load: Dict[str, torch.Tensor] = {}
    matched = 0
    partial: List[str] = []
    skipped: List[str] = []

    for k, src_t in src_sd.items():
        if k not in dst_sd:
            skipped.append(f"{k}:unexpected")
            continue
        dst_t = dst_sd[k]
        if tuple(src_t.shape) == tuple(dst_t.shape):
            to_load[k] = src_t.to(dtype=dst_t.dtype)
            matched += 1
        elif (
            src_t.ndim == dst_t.ndim
            and src_t.ndim >= 1
            and tuple(src_t.shape[1:]) == tuple(dst_t.shape[1:])
        ):
            min_c = min(int(src_t.shape[0]), int(dst_t.shape[0]))
            merged = dst_t.detach().clone()
            merged[:min_c].copy_(src_t[:min_c].to(dtype=dst_t.dtype))
            to_load[k] = merged
            partial.append(f"{k}:{tuple(src_t.shape)}->{tuple(dst_t.shape)}[:{min_c}]")
        else:
            skipped.append(f"{k}:{tuple(src_t.shape)}!={tuple(dst_t.shape)}")

    incompat = model.load_state_dict(to_load, strict=False)
    summary = {
        "ckpt_path": str(ckpt_p),
        "matched_keys": matched,
        "partial_keys": partial,
        "skipped_keys": skipped,
        "missing_keys": list(incompat.missing_keys),
    }
    if verbose:
        print(
            f"[train-wire-field] Warm-started from {ckpt_p}: "
            f"matched={matched}, partial={len(partial)} ({', '.join(partial) or 'none'}), "
            f"missing={len(incompat.missing_keys)}, skipped={len(skipped)}"
        )
    return summary


def _train_one_epoch(
    model: WireFieldNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: WireFieldLoss,
    device: torch.device,
    *,
    max_steps: Optional[int] = None,
    grad_clip: float = 2.0,
) -> Dict[str, float]:
    model.train()
    totals: Dict[str, float] = {
        "loss_total": 0.0,
        "loss_bce": 0.0,
        "loss_dice": 0.0,
        "loss_cldice": 0.0,
        "loss_mutex": 0.0,
    }
    n_steps = 0

    for x, tgt, ign in loader:
        x = x.to(device, non_blocking=False)
        tgt = tgt.to(device, non_blocking=False)
        ign = ign.to(device, non_blocking=False)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss, comps = loss_fn(logits, tgt, ign, return_components=True)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        for k, v in comps.items():
            totals[k] = totals.get(k, 0.0) + v
        n_steps += 1
        if max_steps is not None and n_steps >= int(max_steps):
            break

    if device.type == "mps":
        torch.mps.empty_cache()

    denom = float(max(1, n_steps))
    return {k: round(v / denom, 5) for k, v in totals.items()} | {"steps": n_steps}


def train_wire_field(
    *,
    dataset_dir: Path,
    work_dir: Path,
    out_onnx: Path,
    epochs_a: int = 15,
    epochs_b: int = 25,
    batch_size: int = 8,
    crop_size: int = 640,
    lr_a: float = 1e-3,
    lr_b: float = 3e-4,
    lr_min: float = 1e-5,
    weight_decay: float = 1e-4,
    num_workers: int = 0,
    device_str: str = "auto",
    pretrained: bool = True,
    pretrained_weights_path: Optional[Path] = None,
    resume: Optional[Path] = None,
    init_ckpt: Optional[Path] = None,
    seed: int = 42,
    max_steps: Optional[int] = None,
    fp16_onnx: bool = True,
    opset: int = 18,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run 2-stage MPS curriculum training + best-checkpoint FP16 ONNX export."""
    if resume is not None and init_ckpt is not None:
        raise ValueError("Pass at most one of `resume` or `init_ckpt`, not both.")

    ensure_ssl_cert_file()
    t_start = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    man_path = Path(dataset_dir) / "manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    if not manifest.get("zero_leakage_verified"):
        raise RuntimeError(f"Refusing to train on dataset without zero_leakage_verified=True: {man_path}")

    splits = manifest.get("splits") or {}
    synth_train = list(splits.get("synth_train") or ())
    synth_val = list(splits.get("synth_val") or ())
    real_train = list(splits.get("real_train") or ())
    real_val = list(splits.get("real_val") or ())
    if not synth_train and not real_train:
        raise RuntimeError(f"Dataset at {dataset_dir} has zero training samples!")

    work_p = Path(work_dir)
    work_p.mkdir(parents=True, exist_ok=True)
    device = select_device(device_str)

    model = WireFieldNet(
        pretrained=pretrained and (resume is None) and (init_ckpt is None),
        pretrained_weights_path=pretrained_weights_path,
    ).to(device)
    init_ckpt_summary: Optional[Dict[str, Any]] = None
    if resume is not None:
        resume_p = Path(resume)
        if not resume_p.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_p}")
        ckpt_in = torch.load(str(resume_p), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt_in["model_state_dict"])
        if verbose:
            print(
                f"[train-wire-field] Resumed weights from {resume_p} "
                f"(stage={ckpt_in.get('stage')} ep={ckpt_in.get('epoch')} "
                f"val={ckpt_in.get('combined_val_score')})"
            )
    elif init_ckpt is not None:
        init_ckpt_summary = load_init_checkpoint(model, Path(init_ckpt), verbose=verbose)
    loss_fn = WireFieldLoss().to(device)

    if verbose:
        print(
            f"[train-wire-field] device={device} channels={NUM_WIRE_FIELD_CHANNELS} "
            f"params={model.num_parameters():,} workers={num_workers} "
            f"splits=(synth_tr={len(synth_train)}, real_tr={len(real_train)}, "
            f"synth_val={len(synth_val)}, real_val={len(real_val)})"
        )

    best_score = -1.0
    best_epoch_info: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    best_ckpt_path = work_p / "best.pt"
    last_ckpt_path = work_p / "last.pt"

    def _eval_and_checkpoint(stage: str, epoch_idx: int, train_metrics: Dict[str, float]) -> float:
        nonlocal best_score, best_epoch_info
        m_synth = evaluate_split(model, Path(dataset_dir), synth_val, device) if synth_val else None
        m_real = evaluate_split(model, Path(dataset_dir), real_val, device) if real_val else None
        scores = [m["score"] for m in (m_real, m_synth) if m is not None and m["n_samples"] > 0]
        combined_score = float(np.mean(scores)) if scores else 0.0

        rec = {
            "stage": stage,
            "epoch": epoch_idx,
            "train": train_metrics,
            "synth_val": m_synth,
            "real_val": m_real,
            "combined_val_score": round(combined_score, 4),
        }
        history.append(rec)

        ckpt_payload = {
            "model_state_dict": model.state_dict(),
            "stage": stage,
            "epoch": epoch_idx,
            "combined_val_score": combined_score,
            "channels": list(WIRE_FIELD_CHANNELS),
            "fpn_dim": model.fpn_dim,
            "head_dim": model.head_dim,
        }
        torch.save(ckpt_payload, str(last_ckpt_path))
        is_best = combined_score >= best_score
        if is_best:
            best_score = combined_score
            best_epoch_info = rec
            torch.save(ckpt_payload, str(best_ckpt_path))

        if verbose:
            sv = m_synth["score"] if m_synth else float("nan")
            rv = m_real["score"] if m_real else float("nan")
            of1_vals = [
                m["outline_f1"]
                for m in (m_real, m_synth)
                if m is not None and m.get("outline_has_gt", 0.0) > 0.5
            ]
            of1_s = f"{float(np.mean(of1_vals)):.4f}" if of1_vals else "n/a"
            print(
                f"  [{stage} ep {epoch_idx:02d}] loss={train_metrics['loss_total']:.4f} "
                f"(bce={train_metrics['loss_bce']:.3f} dice={train_metrics['loss_dice']:.3f} "
                f"cl={train_metrics['loss_cldice']:.3f} mx={train_metrics.get('loss_mutex', 0.0):.3f}) | "
                f"val={combined_score:.4f} (real={rv:.4f}, synth={sv:.4f}, out_f1={of1_s})"
                f"{' *BEST*' if is_best else ''}"
            )
        return combined_score

    # --- Stage A: Synthetic Pre-Training (dense pixel-exact supervision) ---
    if epochs_a > 0 and synth_train:
        ds_a = WireFieldDataset(Path(dataset_dir), synth_train, train=True, crop_size=crop_size, seed=seed)
        loader_a = DataLoader(
            ds_a,
            batch_size=min(batch_size, len(ds_a)),
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        )
        opt_a = torch.optim.AdamW(model.parameters(), lr=lr_a, weight_decay=weight_decay)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(1, epochs_a), eta_min=max(lr_min, lr_a * 0.1))
        for ep in range(1, epochs_a + 1):
            tr = _train_one_epoch(model, loader_a, opt_a, loss_fn, device, max_steps=max_steps)
            tr["lr"] = round(float(opt_a.param_groups[0]["lr"]), 7)
            sched_a.step()
            _eval_and_checkpoint("stage_a", ep, tr)

    # --- Stage B: Mixed 50% Real GT-Distilled + 50% Synthetic Fine-Tuning ---
    if epochs_b > 0 and (real_train or synth_train):
        epoch_n = None
        if max_steps is not None:
            epoch_n = max(batch_size, int(max_steps) * batch_size)
        ds_b = BalancedRealSynthDataset(
            Path(dataset_dir),
            real_train,
            synth_train,
            epoch_samples=epoch_n,
            crop_size=crop_size,
            real_ratio=0.50,
        )
        loader_b = DataLoader(
            ds_b,
            batch_size=min(batch_size, len(ds_b)),
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        )
        opt_b = torch.optim.AdamW(model.parameters(), lr=lr_b, weight_decay=weight_decay)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, epochs_b), eta_min=lr_min)
        for ep in range(1, epochs_b + 1):
            tr = _train_one_epoch(model, loader_b, opt_b, loss_fn, device, max_steps=max_steps)
            tr["lr"] = round(float(opt_b.param_groups[0]["lr"]), 7)
            sched_b.step()
            _eval_and_checkpoint("stage_b", ep, tr)

    # Load best checkpoint for export
    if best_ckpt_path.is_file():
        ckpt = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    onnx_report = export_wire_field_onnx(
        model,
        out_onnx,
        fp16=fp16_onnx,
        opset=opset,
        sample_hw=(crop_size, crop_size),
        verify=True,
    )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    metrics_payload: Dict[str, Any] = {
        "created_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_dir": str(dataset_dir),
        "work_dir": str(work_p),
        "device": str(device),
        "elapsed_sec": elapsed_s,
        "config": {
            "num_channels": NUM_WIRE_FIELD_CHANNELS,
            "channels": list(WIRE_FIELD_CHANNELS),
            "epochs_a": epochs_a,
            "epochs_b": epochs_b,
            "batch_size": batch_size,
            "crop_size": crop_size,
            "lr_a": lr_a,
            "lr_b": lr_b,
            "lr_min": lr_min,
            "weight_decay": weight_decay,
            "num_workers": num_workers,
            "pretrained": pretrained,
            "init_ckpt": str(init_ckpt) if init_ckpt is not None else None,
            "init_ckpt_summary": init_ckpt_summary,
            "fp16_onnx": fp16_onnx,
            "opset": opset,
            "max_steps": max_steps,
        },
        "best_val_score": round(best_score, 4),
        "best_epoch": best_epoch_info,
        "onnx_export": onnx_report,
        "history": history,
    }

    metrics_path = work_p / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(
            f"[train-wire-field] Finished in {elapsed_s:.1f}s | best_val={best_score:.4f} | "
            f"ONNX={onnx_report['size_mb']} MB ({'FP16' if fp16_onnx else 'FP32'}, {onnx_report['num_channels']}ch) | "
            f"prob_parity={onnx_report['max_prob_diff']:.2e} (logit={onnx_report['max_abs_diff']:.2e}) | "
            f"CPU={onnx_report['cpu_median_ms']} ms -> {out_onnx}"
        )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 3 6-channel wire_field.onnx on Apple Silicon MPS.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "training" / "wire_field_dataset",
        help="Dataset directory produced by build_wire_field_dataset.py.",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "training" / "runs" / "wire_field_v2_6ch",
        help="Directory for checkpoints (best.pt, last.pt) and metrics.json.",
    )
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=REPO_ROOT / "training" / "self_improve_staging" / "candidates" / "wire_field_candidate.onnx",
        help="Output path for exported FP16 ONNX weights.",
    )
    parser.add_argument("--epochs-a", type=int, default=15, help="Stage A synthetic pre-training epochs.")
    parser.add_argument("--epochs-b", type=int, default=25, help="Stage B 50/50 real+synth fine-tuning epochs.")
    parser.add_argument("--batch-size", type=int, default=8, help="Mini-batch size.")
    parser.add_argument("--crop-size", type=int, default=640, help="Square crop size (multiple of 32).")
    parser.add_argument("--lr-a", type=float, default=1e-3, help="Stage A peak learning rate.")
    parser.add_argument("--lr-b", type=float, default=3e-4, help="Stage B peak learning rate.")
    parser.add_argument("--lr-min", type=float, default=1e-5, help="CosineAnnealingLR minimum learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="DataLoader worker processes (default 0; safe on macOS MPS to avoid torch_shm_manager).",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained backbone.")
    parser.add_argument("--pretrained-weights", type=Path, default=None, help="Optional local MobileNetV3 .pth file.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional exact checkpoint (.pt) to resume from.")
    parser.add_argument(
        "--init-ckpt",
        type=Path,
        default=None,
        help="Optional prior checkpoint (.pt) for strict=False warm-start (supports 5ch -> 6ch head copy).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional max optimizer steps per epoch (smoke tests).")
    parser.add_argument("--fp32", action="store_true", help="Export FP32 ONNX instead of default FP16.")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version.")
    args = parser.parse_args()

    train_wire_field(
        dataset_dir=args.dataset_dir,
        work_dir=args.work_dir,
        out_onnx=args.out_onnx,
        epochs_a=args.epochs_a,
        epochs_b=args.epochs_b,
        batch_size=args.batch_size,
        crop_size=args.crop_size,
        lr_a=args.lr_a,
        lr_b=args.lr_b,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        num_workers=args.workers,
        device_str=args.device,
        pretrained=not args.no_pretrained,
        pretrained_weights_path=args.pretrained_weights,
        resume=args.resume,
        init_ckpt=args.init_ckpt,
        seed=args.seed,
        max_steps=args.max_steps,
        fp16_onnx=not args.fp32,
        opset=args.opset,
        verbose=True,
    )


if __name__ == "__main__":
    main()
