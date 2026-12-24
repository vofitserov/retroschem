#!/usr/bin/env python3
"""
MPS Trainer, Comprehensive Gemini-Val Evaluator & Dynamic-Width ONNX Exporter
for Dedicated Vintage Electronics OCR CRNN (v1 / v2).

v2 Architecture (~3.33 MB FP32 ONNX, ~0.81 ms/crop CPU, zero Chinese / zero lowercase):
  Input:  `images`  (B, 1, 48, W) float32 normalized to [-1, 1] via (gray/255 - 0.5)/0.5
  CNN:    5-stage Conv-BN-ReLU + asymmetric MaxPool -> (B, 128, 1, W//4)
          (Stage 5 Conv(3, 1) explicitly preserves top/middle/bottom vertical cues
           for tall uppercase prefixes vs lowered vintage subscript digits!)
  RNN:    2-layer BiLSTM (128 -> 96*2 = 192)
  Head:   Linear(192 -> 47) over 47-token Electronics-Only vocab
  Output: `logits`  (B, W//4, 47) float32 (dynamic batch & width)

Usage:
  .venv-train/bin/python training/train_electronics_ocr.py \
      --arch v2 --epochs 26 --batch-size 96 \
      --out-onnx training/staging/candidates/electronics_ocr_v2_candidate.onnx
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from backend.ocr.electronics_ocr import DEFAULT_VOCAB_CHARS as VOCAB_CHARS
except ImportError:  # `.venv-train` omits runtime-only `pydantic` imported transitively by `backend.ocr`
    from training.datagen.synth.ocr_synth import VOCAB_CHARS
from training.pipeline.utils import levenshtein as _levenshtein

VOCAB_LIST: List[str] = ["<blank>"] + list(VOCAB_CHARS)
CHAR_TO_IDX: Dict[str, int] = {ch: idx for idx, ch in enumerate(VOCAB_LIST)}
INPUT_HEIGHT: int = 48
MIN_WIDTH: int = 24
MAX_WIDTH: int = 384
WIDTH_STRIDE: int = 4

_ARCH_PRESETS: Dict[str, Tuple[Tuple[int, int, int, int, int], int]] = {
    "v1": ((24, 48, 76, 104, 104), 76),
    "v2": ((32, 64, 96, 128, 128), 96),
    "v3": ((32, 64, 96, 128, 128), 96),
    "v4": ((32, 64, 96, 128, 128), 96),
    "v5": ((32, 64, 96, 128, 128), 96),
}


# ---------------------------------------------------------------------------
# 1. Pure-ONNX-Exportable Vintage Electronics CRNN (v1 ~2.12 MB / v2 ~3.33 MB)
# ---------------------------------------------------------------------------

class ElectronicsCRNN(nn.Module):
    def __init__(
        self,
        vocab_size: int = len(VOCAB_LIST),
        lstm_hidden: int = 96,
        dropout: float = 0.14,
        cnn_channels: Tuple[int, int, int, int, int] = (32, 64, 96, 128, 128),
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.cnn_channels = tuple(int(c) for c in cnn_channels)
        self.lstm_hidden = int(lstm_hidden)
        c1, c2, c3, c4, c5 = self.cnn_channels
        self.cnn = nn.Sequential(
            # Stage 1: (B, 1, 48, W) -> (B, c1, 24, W/2)
            nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 2: (B, c1, 24, W/2) -> (B, c2, 12, W/4)
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 3: (B, c2, 12, W/4) -> (B, c3, 6, W/4)
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Stage 4: (B, c3, 6, W/4) -> (B, c4, 3, W/4)
            nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Stage 5: Collapse H=3 -> H=1 with learned vertical-position kernel (3, 1)!
            nn.Conv2d(c4, c5, kernel_size=(3, 1), stride=1, padding=(0, 0), bias=False),
            nn.BatchNorm2d(c5),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.LSTM(
            input_size=c5,
            hidden_size=lstm_hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.head_drop = nn.Dropout(p=dropout)
        self.fc = nn.Linear(lstm_hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, 48, W)
        feat = self.cnn(x)                       # (B, c5, 1, T) where T = W // 4
        seq = feat.squeeze(2).permute(0, 2, 1)   # (B, T, c5)
        rnn_out, _ = self.rnn(seq)               # (B, T, 2*H)
        return self.fc(self.head_drop(rnn_out))  # (B, T, V)


class ModelEMA:
    """Exponential Moving Average shadow weights (stabilizes CTC against batch spikes)."""

    def __init__(self, model: nn.Module, decay: float = 0.996):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, float(1 + self.updates) / float(10 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(mv, alpha=1.0 - d)
            else:
                v.copy_(mv)


def load_warm_start_weights(model: nn.Module, ckpt_path: Path) -> int:
    """Load matching-shape tensors from a PyTorch `.pt` checkpoint into `model`."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
    msd = model.state_dict()
    loaded = 0
    for k, v in state.items():
        if k in msd and tuple(msd[k].shape) == tuple(v.shape):
            msd[k].copy_(v)
            loaded += 1
    model.load_state_dict(msd)
    return loaded


def apply_wise_ft_and_recalibrate_bn(
    model: ElectronicsCRNN,
    base_state: Dict[str, torch.Tensor],
    ft_state: Dict[str, torch.Tensor],
    alpha: float,
    *,
    calib_dataset: Optional["PackedOCRDataset"] = None,
    calib_device: Optional[torch.device] = None,
    calib_batches: int = 60,
) -> None:
    """
    WiSE-FT (Wortsman et al., CVPR 2022) weight-space ensemble inside a shared continual
    fine-tuning basin: `theta_soup = (1 - alpha) * base_state + alpha * ft_state`,
    followed by exact cumulative BatchNorm running-stat recalibration on the train split.
    """
    a = float(np.clip(alpha, 0.0, 1.0))
    soup_sd: Dict[str, torch.Tensor] = {}
    for k, base_t in base_state.items():
        ft_t = ft_state[k]
        if base_t.is_floating_point():
            soup_sd[k] = ((1.0 - a) * base_t.detach().cpu().float() + a * ft_t.detach().cpu().float()).to(base_t.dtype)
        else:
            soup_sd[k] = ft_t.detach().cpu().clone()
    model.load_state_dict(soup_sd)

    if 0.0 < a < 1.0 and calib_dataset is not None and len(calib_dataset) > 0:
        dev = calib_device or next(model.parameters()).device
        model.to(dev)
        saved_momenta: List[Tuple[nn.BatchNorm2d, Optional[float]]] = []
        for mod in model.modules():
            if isinstance(mod, nn.BatchNorm2d):
                saved_momenta.append((mod, mod.momentum))
                mod.reset_running_stats()
                mod.momentum = None  # Exact cumulative moving average
        model.train()
        try:
            batches = make_width_bucketed_batches(calib_dataset, 96, shuffle=True, seed=999)[:calib_batches]
            with torch.no_grad():
                for b_idx in batches:
                    imgs, _, _, _, _, _ = collate_ocr_batch(calib_dataset, b_idx)
                    _ = model.cnn(imgs.to(dev))
        finally:
            for mod, orig_m in saved_momenta:
                mod.momentum = orig_m
            model.eval()


def _onnx_to_pt_lstm_gates(arr_4h: np.ndarray) -> np.ndarray:
    h = arr_4h.shape[0] // 4
    i, o, f, c = arr_4h[0:h], arr_4h[h : 2 * h], arr_4h[2 * h : 3 * h], arr_4h[3 * h : 4 * h]
    return np.ascontiguousarray(np.concatenate([i, f, c, o], axis=0))


def _load_onnx_tensors_into_crnn(
    model: ElectronicsCRNN,
    om: Any,
    inits: Dict[str, np.ndarray],
    conv_bn_pairs: List[Tuple[nn.Conv2d, nn.BatchNorm2d]],
) -> Tuple[List[torch.Tensor], int]:
    """Copy Conv, BiLSTM (gate-permuted), and FC weights from ONNX initializers into `model`."""
    conv_nodes = [n for n in om.graph.node if n.op_type == "Conv"]
    lstm_nodes = [n for n in om.graph.node if n.op_type == "LSTM"]
    matmul_nodes = [n for n in om.graph.node if n.op_type == "MatMul"]
    if len(conv_nodes) != len(conv_bn_pairs) or len(lstm_nodes) != model.rnn.num_layers:
        raise ValueError(
            f"ONNX topology mismatch: convs={len(conv_nodes)} vs {len(conv_bn_pairs)}, "
            f"lstms={len(lstm_nodes)} vs {model.rnn.num_layers}"
        )

    fused_biases: List[torch.Tensor] = []
    loaded = 0
    with torch.no_grad():
        for node, (conv, bn) in zip(conv_nodes, conv_bn_pairs):
            w = torch.from_numpy(inits[node.input[1]])
            b = torch.from_numpy(inits[node.input[2]])
            if tuple(conv.weight.shape) != tuple(w.shape):
                raise ValueError(f"Conv shape mismatch: {conv.weight.shape} vs {w.shape}")
            conv.weight.copy_(w)
            bn.weight.fill_(1.0)
            bn.bias.copy_(b)
            bn.running_mean.zero_()
            bn.running_var.fill_(1.0 - bn.eps)
            fused_biases.append(b.clone())
            loaded += 2

        for layer_idx, node in enumerate(lstm_nodes):
            W, R, B = inits[node.input[1]], inits[node.input[2]], inits[node.input[3]]
            half = B.shape[1] // 2
            for d, suffix in [(0, f"_l{layer_idx}"), (1, f"_l{layer_idx}_reverse")]:
                getattr(model.rnn, f"weight_ih{suffix}").copy_(torch.from_numpy(_onnx_to_pt_lstm_gates(W[d])))
                getattr(model.rnn, f"weight_hh{suffix}").copy_(torch.from_numpy(_onnx_to_pt_lstm_gates(R[d])))
                getattr(model.rnn, f"bias_ih{suffix}").copy_(torch.from_numpy(_onnx_to_pt_lstm_gates(B[d, :half])))
                getattr(model.rnn, f"bias_hh{suffix}").copy_(torch.from_numpy(_onnx_to_pt_lstm_gates(B[d, half:])))
                loaded += 4

        w_fc = torch.from_numpy(np.ascontiguousarray(inits[matmul_nodes[-1].input[1]].T))
        b_fc_name = "fc.bias" if "fc.bias" in inits else [n.input[1] for n in om.graph.node if n.op_type == "Add"][-1]
        b_fc = torch.from_numpy(inits[b_fc_name])
        if tuple(model.fc.weight.shape) == tuple(w_fc.shape):
            model.fc.weight.copy_(w_fc)
            model.fc.bias.copy_(b_fc)
            loaded += 2
        elif model.fc.weight.shape[1] == w_fc.shape[1] and model.fc.weight.shape[0] > w_fc.shape[0]:
            n_prev = w_fc.shape[0]
            model.fc.weight[:n_prev].copy_(w_fc)
            model.fc.bias[:n_prev].copy_(b_fc)
            loaded += 2
    return fused_biases, loaded


def _reparameterize_bn_zero_shock(
    model: ElectronicsCRNN,
    conv_bn_pairs: List[Tuple[nn.Conv2d, nn.BatchNorm2d]],
    fused_biases: List[torch.Tensor],
    calib_dataset: "PackedOCRDataset",
    calib_device: Optional[torch.device],
    calib_batches: int,
) -> None:
    """Measure pre-BN Conv stats on calibration batches and re-parameterize BN algebraically."""
    dev = calib_device or next(model.parameters()).device
    model.eval()
    sums: List[Optional[torch.Tensor]] = [None] * len(conv_bn_pairs)
    sq_sums: List[Optional[torch.Tensor]] = [None] * len(conv_bn_pairs)
    counts: List[int] = [0] * len(conv_bn_pairs)

    def _make_hook(idx: int):
        def _hook(_mod, inp):
            z = inp[0].detach().float()
            s, sq = z.sum(dim=(0, 2, 3)), (z * z).sum(dim=(0, 2, 3))
            sums[idx] = s if sums[idx] is None else (sums[idx] + s)
            sq_sums[idx] = sq if sq_sums[idx] is None else (sq_sums[idx] + sq)
            counts[idx] += int(z.shape[0] * z.shape[2] * z.shape[3])
        return _hook

    hooks = [bn.register_forward_pre_hook(_make_hook(idx)) for idx, (_, bn) in enumerate(conv_bn_pairs)]
    try:
        batches = make_width_bucketed_batches(calib_dataset, 96, shuffle=True, seed=1337)[:calib_batches]
        with torch.no_grad():
            for b_idx in batches:
                imgs, _, _, _, _, _ = collate_ocr_batch(calib_dataset, b_idx)
                _ = model.cnn(imgs.to(dev))
    finally:
        for h in hooks:
            h.remove()

    with torch.no_grad():
        for idx, ((_, bn), b_fused) in enumerate(zip(conv_bn_pairs, fused_biases)):
            if counts[idx] > 0 and sums[idx] is not None and sq_sums[idx] is not None:
                mu = (sums[idx] / float(counts[idx])).to(bn.running_mean.device)
                var = (sq_sums[idx] / float(counts[idx]) - mu * mu).clamp(min=1e-5).to(bn.running_var.device)
                bn.running_mean.copy_(mu)
                bn.running_var.copy_(var)
                bn.weight.copy_(torch.sqrt(var + bn.eps))
                bn.bias.copy_(b_fused.to(bn.bias.device) + mu)


def load_warm_start_onnx(
    model: ElectronicsCRNN,
    onnx_path: Path,
    *,
    calib_dataset: Optional["PackedOCRDataset"] = None,
    calib_device: Optional[torch.device] = None,
    calib_batches: int = 32,
) -> int:
    """Losslessly warm-start an `ElectronicsCRNN` from a same-architecture exported ONNX file."""
    import onnx
    from onnx import numpy_helper

    om = onnx.load(str(onnx_path))
    inits = {init.name: np.array(numpy_helper.to_array(init), copy=True) for init in om.graph.initializer}
    mods = list(model.cnn)
    conv_bn_pairs: List[Tuple[nn.Conv2d, nn.BatchNorm2d]] = [
        (mods[i], mods[i + 1])
        for i in range(len(mods) - 1)
        if isinstance(mods[i], nn.Conv2d) and isinstance(mods[i + 1], nn.BatchNorm2d)
    ]
    fused_biases, loaded = _load_onnx_tensors_into_crnn(model, om, inits, conv_bn_pairs)
    if calib_dataset is not None and len(calib_dataset) > 0:
        _reparameterize_bn_zero_shock(model, conv_bn_pairs, fused_biases, calib_dataset, calib_device, calib_batches)
    return loaded


# ---------------------------------------------------------------------------
# 2. Fast In-RAM Packed Dataset + Width-Bucketed Batching
# ---------------------------------------------------------------------------

class PackedOCRDataset(Dataset):
    def __init__(self, npz_path: Path, augment: bool = False, seed: int = 42):
        data = np.load(npz_path, allow_pickle=True)
        self.pixels: np.ndarray = data["pixels"]      # (48, total_cols) uint8
        self.offsets: np.ndarray = data["offsets"]    # (N,) int64
        self.widths: np.ndarray = data["widths"]      # (N,) int32
        self.labels: List[str] = [str(x) for x in data["labels"].tolist()]
        self.categories: List[str] = [str(x) for x in data["categories"].tolist()]
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        # Pre-encode CTC target index sequences & filter invalid samples (where T < target_len)
        self.valid_indices: List[int] = []
        self.encoded: List[List[int]] = []
        for i, lbl in enumerate(self.labels):
            cat = self.categories[i]
            if not lbl:
                # Allow explicit empty-target blank negatives (`neg_sideways`, `neg_symbol`)
                if cat.startswith("neg_"):
                    self.valid_indices.append(i)
                    self.encoded.append([])
                continue
            ids = [CHAR_TO_IDX[c] for c in lbl if c in CHAR_TO_IDX]
            if not ids:
                continue
            w = int(self.widths[i])
            t_len = max(1, (w + 16) // WIDTH_STRIDE)
            # CTC requires at least len(ids) + count_adjacent_repeats timesteps
            repeats = sum(1 for a, b in zip(ids, ids[1:]) if a == b)
            if t_len >= len(ids) + repeats:
                self.valid_indices.append(i)
                self.encoded.append(ids)

    def __len__(self) -> int:
        return len(self.valid_indices)

    def get_width(self, pos: int) -> int:
        return int(self.widths[self.valid_indices[pos]])

    def __getitem__(self, pos: int) -> Tuple[np.ndarray, List[int], str, str]:
        orig_i = self.valid_indices[pos]
        off = int(self.offsets[orig_i])
        w = int(self.widths[orig_i])
        img = self.pixels[:, off : off + w].copy()  # (48, w) uint8

        if self.augment:
            paper = max(232, int(np.percentile(img, 92)))
            # 1. Random small horizontal margin jitter (0..6px) for translation invariance
            pl = int(self.rng.integers(0, 7))
            pr = int(self.rng.integers(0, 7))
            if (pl > 0 or pr > 0) and (w + pl + pr <= MAX_WIDTH):
                padded = np.full((INPUT_HEIGHT, w + pl + pr), paper, dtype=np.uint8)
                padded[:, pl : pl + w] = img
                img = padded

            # 2. Random mild vertical shift (-2..+2px) for vertical crop alignment invariance
            if self.rng.random() < 0.40:
                dy = int(self.rng.integers(-2, 3))
                if dy != 0:
                    shifted = np.full_like(img, paper)
                    if dy > 0:
                        shifted[dy:, :] = img[:-dy, :]
                    else:
                        shifted[:dy, :] = img[-dy:, :]
                    img = shifted

            # 3. Random mild ink-weight gamma + contrast / brightness / noise jitter (preserves faint decimal dots)
            if self.rng.random() < 0.72:
                f = img.astype(np.float32)
                if self.rng.random() < 0.20:
                    gamma = float(self.rng.uniform(0.90, 1.12))
                    f = np.power(np.clip(f / 255.0, 0.0, 1.0), gamma) * 255.0
                alpha = float(self.rng.uniform(0.86, 1.15))
                beta = float(self.rng.uniform(-14.0, 14.0))
                f = f * alpha + beta
                if self.rng.random() < 0.50:
                    f += self.rng.normal(0.0, float(self.rng.uniform(1.0, 5.5)), f.shape)
                img = np.clip(f, 0.0, 255.0).astype(np.uint8)

        return img, self.encoded[pos], self.labels[orig_i], self.categories[orig_i]


def make_width_bucketed_batches(
    dataset: PackedOCRDataset,
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 0,
) -> List[List[int]]:
    """Group similar-width crops into mini-batches to minimize right-padding waste (~3x faster!)."""
    n = len(dataset)
    if n == 0:
        return []
    rng = random.Random(seed)
    if shuffle:
        # Add small width jitter before sorting so batch compositions vary every epoch
        order = sorted(range(n), key=lambda idx: dataset.get_width(idx) + rng.uniform(-14.0, 14.0))
    else:
        order = sorted(range(n), key=lambda idx: dataset.get_width(idx))

    batches = [order[i : i + batch_size] for i in range(0, n, batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


_WIDTH_BUCKETS: Tuple[int, ...] = (64, 128, 192, 288, 384, 416)


def _quantize_width_bucket(max_w: int) -> int:
    for bw in _WIDTH_BUCKETS:
        if max_w <= bw:
            return bw
    return int(math.ceil(max_w / float(WIDTH_STRIDE))) * WIDTH_STRIDE


def collate_ocr_batch(
    dataset: PackedOCRDataset,
    indices: Sequence[int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
    items = [dataset[i] for i in indices]
    max_w = max(im.shape[1] for im, _, _, _ in items)
    # Add 16px right paper margin (matching runtime +24px right pad) and quantize into fixed buckets
    # so Apple Silicon MPS Metal graphs compile ONCE and never stall!
    pad_w = _quantize_width_bucket(max_w + 16)

    bsz = len(items)
    # Paper white padding (+1.0 after (x/255 - 0.5)/0.5)
    batch_np = np.ones((bsz, 1, INPUT_HEIGHT, pad_w), dtype=np.float32)
    input_lengths = np.empty(bsz, dtype=np.int64)
    target_lengths = np.empty(bsz, dtype=np.int64)
    targets_flat: List[int] = []
    labels: List[str] = []
    cats: List[str] = []

    t_max = pad_w // WIDTH_STRIDE
    for bi, (im, enc, lbl, cat) in enumerate(items):
        w = im.shape[1]
        batch_np[bi, 0, :, :w] = (im.astype(np.float32) / 255.0 - 0.5) / 0.5
        input_lengths[bi] = t_max
        target_lengths[bi] = len(enc)
        targets_flat.extend(enc)
        labels.append(lbl)
        cats.append(cat)

    return (
        torch.from_numpy(batch_np),
        torch.tensor(targets_flat, dtype=torch.long),
        torch.from_numpy(input_lengths),
        torch.from_numpy(target_lengths),
        labels,
        cats,
    )


# ---------------------------------------------------------------------------
# 3. Greedy CTC Decode & Metrics (Exact Match + CER + Gemini Val Breakdown)
# ---------------------------------------------------------------------------

def greedy_ctc_decode_batch(logits_btv: np.ndarray) -> List[str]:
    top_ids = np.argmax(logits_btv, axis=2)  # (B, T)
    results: List[str] = []
    for row in top_ids:
        chars: List[str] = []
        prev = 0
        for idx in row:
            ci = int(idx)
            if ci != 0 and ci != prev:
                chars.append(VOCAB_LIST[ci])
            prev = ci
        results.append(re.sub(r"\s+", " ", "".join(chars)).strip())
    return results


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    dataset: PackedOCRDataset,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    if len(dataset) == 0:
        return {"count": 0, "exact_match": 0.0, "cer": 1.0, "refdes_exact_match": 0.0, "sample_errors": []}
    model.eval()
    batches = make_width_bucketed_batches(dataset, batch_size, shuffle=False)
    total = 0
    exact = 0
    ref_total = 0
    ref_exact = 0
    edit_sum = 0
    char_sum = 0
    cat_stats: Dict[str, List[int]] = defaultdict(lambda: [0, 0])  # [exact, total]
    errors: List[Tuple[str, str, str]] = []

    for b_idx in batches:
        imgs, _, _, _, labels, cats = collate_ocr_batch(dataset, b_idx)
        logits = model(imgs.to(device)).cpu().numpy()
        preds = greedy_ctc_decode_batch(logits)
        for pred, gt, cat in zip(preds, labels, cats):
            total += 1
            ok = (pred == gt)
            if ok:
                exact += 1
            elif len(errors) < 12:
                errors.append((gt, pred, cat))
            cat_stats[cat][1] += 1
            if ok:
                cat_stats[cat][0] += 1
            if "refdes" in cat:
                ref_total += 1
                if ok:
                    ref_exact += 1
            edit_sum += _levenshtein(pred, gt)
            char_sum += max(1, len(gt))

    per_cat = {
        k: {"count": v[1], "exact_match": round(v[0] / max(1, v[1]), 4)}
        for k, v in sorted(cat_stats.items())
    }
    return {
        "count": total,
        "exact_match": round(exact / max(1, total), 4),
        "cer": round(edit_sum / max(1, char_sum), 4),
        "char_accuracy": round(max(0.0, 1.0 - edit_sum / max(1, char_sum)), 4),
        "refdes_count": ref_total,
        "refdes_exact_match": round(ref_exact / max(1, ref_total), 4) if ref_total > 0 else 0.0,
        "by_category": per_cat,
        "sample_errors": errors,
    }


def _norm_eval_label(text: str) -> str:
    """Normalize Gemini val label identically to training vocabulary."""
    from training.datagen.synth.ocr_synth import normalize_electronics_label

    return normalize_electronics_label(text)


def _resolve_val_crop_path(img_ref: str, base_dir: Path) -> Optional[Path]:
    p = Path(img_ref)
    if p.is_absolute():
        return p if p.exists() else None
    main_repo = Path("/Users/vofitserov/CircutConverter")
    for cand in (REPO_ROOT / p, base_dir / p, main_repo / p):
        if cand.exists():
            return cand
    return None


def _load_gemini_val_crops(val_jsonl: Path) -> Tuple[List[Dict[str, Any]], List[np.ndarray], int]:
    """Load grayscale crop arrays and normalized metadata from `crops_val.jsonl`."""
    import cv2

    base_dir = val_jsonl.parent
    records: List[Dict[str, Any]] = []
    crops: List[np.ndarray] = []
    skipped = 0
    for line in val_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            skipped += 1
            continue
        gt = _norm_eval_label(str(rec.get("text") or rec.get("label") or ""))
        img_ref = str(rec.get("image_path") or rec.get("crop_path") or rec.get("png_path") or "")
        img_p = _resolve_val_crop_path(img_ref, base_dir) if gt else None
        if img_p is None:
            skipped += 1
            continue
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            skipped += 1
            continue
        records.append({
            "gt": gt,
            "raw_text": str(rec.get("text") or ""),
            "orientation": str(rec.get("orientation") or rec.get("direction") or "H").upper(),
            "category": str(rec.get("category") or "other").lower(),
            "has_subscript": bool(rec.get("has_subscript", False)),
            "brand": str(rec.get("brand") or "unknown").lower(),
            "tile_id": str(rec.get("tile_id") or ""),
        })
        crops.append(gray)
    return records, crops, skipped


def _aggregate_gemini_val_slices(
    records: Sequence[Dict[str, Any]],
    preds: Sequence[Tuple[str, float]],
) -> Tuple[Dict[str, Any], Dict[str, List[Tuple[str, str, str]]]]:
    """Compute per-slice exact-match, μ/U-relaxed exact, CER, and char accuracy metrics."""
    buckets: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    sample_errors: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)

    def _add(bname: str, exact_ok: bool, mu_ok: bool, ed: int, ch_len: int) -> None:
        st = buckets[bname]
        st[0] += int(exact_ok)
        st[1] += int(mu_ok)
        st[2] += ed
        st[3] += ch_len
        st[4] += 1

    for rec, (pred_raw, conf) in zip(records, preds):
        gt = rec["gt"]
        pred = _norm_eval_label(pred_raw)
        exact_ok = (pred == gt)
        mu_ok = (pred.replace("μ", "U") == gt.replace("μ", "U"))
        ed = _levenshtein(pred, gt)
        ch_len = max(1, len(gt))
        orient, cat, has_sub, brand = rec["orientation"], rec["category"], rec["has_subscript"], rec["brand"]
        is_short_num = cat in ("pin_number", "number") or (len(gt) <= 2 and gt.isdigit()) or bool(re.fullmatch(r"\d{1,3}", gt))

        _add("overall", exact_ok, mu_ok, ed, ch_len)
        _add("horizontal" if orient == "H" else "vertical", exact_ok, mu_ok, ed, ch_len)
        if has_sub:
            _add("subscripts", exact_ok, mu_ok, ed, ch_len)
        if is_short_num:
            _add("single_short_numbers", exact_ok, mu_ok, ed, ch_len)
        if len(gt) == 1:
            _add("single_char", exact_ok, mu_ok, ed, ch_len)
        _add(f"cat_{cat}", exact_ok, mu_ok, ed, ch_len)
        _add(f"brand_{brand}", exact_ok, mu_ok, ed, ch_len)
        if not exact_ok and len(sample_errors[cat]) < 8:
            sample_errors[cat].append((gt, pred, f"{orient}{'_sub' if has_sub else ''} conf={conf:.2f} {rec['tile_id']}"))

    slices = {}
    for k, st in sorted(buckets.items()):
        cnt = max(1, st[4])
        cer = st[2] / max(1, st[3])
        slices[k] = {
            "count": st[4],
            "exact_match": round(st[0] / cnt, 4),
            "mu_u_exact": round(st[1] / cnt, 4),
            "cer": round(cer, 4),
            "char_accuracy": round(max(0.0, 1.0 - cer), 4),
        }
    return slices, dict(sample_errors)


def evaluate_onnx_on_gemini_val(
    onnx_path: Path,
    val_jsonl: Path,
    *,
    strip_borders: bool = False,
    batch_size: int = 32,
) -> Dict[str, Any]:
    """Evaluate exported ONNX via production runtime on held-out `crops_val.jsonl`."""
    from backend.ocr.electronics_ocr import clear_electronics_ocr_cache, recognize_general_ocr_crops

    if not onnx_path.is_file() or not val_jsonl.is_file():
        return {"error": f"Missing onnx ({onnx_path.is_file()}) or val_jsonl ({val_jsonl.is_file()})"}

    records, crops, skipped = _load_gemini_val_crops(val_jsonl)
    if not crops:
        return {"count": 0, "skipped": skipped}

    clear_electronics_ocr_cache()
    _ = recognize_general_ocr_crops(crops[: min(8, len(crops))], strip_borders=strip_borders, weights_path=onnx_path, batch_size=batch_size)

    t0 = time.perf_counter()
    preds = recognize_general_ocr_crops(crops, strip_borders=strip_borders, weights_path=onnx_path, batch_size=batch_size)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    slices, sample_errors = _aggregate_gemini_val_slices(records, preds)
    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3),
        "strip_borders": strip_borders,
        "count": len(crops),
        "skipped": skipped,
        "total_ms": round(elapsed_ms, 2),
        "ms_per_crop": round(elapsed_ms / max(1, len(crops)), 3),
        "slices": slices,
        "sample_errors": sample_errors,
    }


def print_v1_vs_v2_table(
    v1_res: Dict[str, Any],
    v2_res: Dict[str, Any],
    label: str = "",
    base_tag: str = "base",
    cand_tag: str = "cand",
) -> None:
    keys = [
        ("overall", "Overall"),
        ("horizontal", "Horizontal (H)"),
        ("vertical", "Vertical (V/V_DOWN)"),
        ("subscripts", "Subscripts"),
        ("single_short_numbers", "Single/Short Numbers"),
        ("single_char", "Single-Char Tokens"),
        ("cat_refdes", "RefDes"),
        ("cat_value", "Values"),
        ("cat_part_number", "Part Numbers"),
        ("cat_pin_number", "Pin Numbers"),
        ("cat_number", "Bare Numbers"),
        ("cat_voltage", "Voltages"),
        ("cat_net_label", "Net Labels"),
        ("cat_other", "Other"),
        ("brand_pioneer", "Brand: Pioneer"),
        ("brand_yamaha", "Brand: Yamaha"),
        ("brand_toshiba", "Brand: Toshiba"),
    ]
    print(f"\n=== Gemini Held-Out Val Benchmark {label} ===", flush=True)
    print(
        f"{base_tag}: {v1_res.get('onnx_size_mb')} MB | {v1_res.get('ms_per_crop')} ms/crop   vs   "
        f"{cand_tag}: {v2_res.get('onnx_size_mb')} MB | {v2_res.get('ms_per_crop')} ms/crop",
        flush=True,
    )
    print(
        f"{'Slice':<24} {'N':>5} | {base_tag+' EM':>8} {cand_tag+' EM':>8} {'Delta':>8} | "
        f"{base_tag+' CER':>8} {cand_tag+' CER':>8} {cand_tag+' ChAcc':>9}",
        flush=True,
    )
    print("-" * 90, flush=True)
    s1 = v1_res.get("slices", {})
    s2 = v2_res.get("slices", {})
    for k, title in keys:
        if k not in s2 and k not in s1:
            continue
        d1 = s1.get(k, {"count": 0, "exact_match": 0.0, "cer": 1.0, "char_accuracy": 0.0})
        d2 = s2.get(k, {"count": 0, "exact_match": 0.0, "cer": 1.0, "char_accuracy": 0.0})
        n = d2["count"] or d1["count"]
        delta = (d2["exact_match"] - d1["exact_match"]) * 100.0
        print(
            f"{title:<24} {n:>5} | {d1['exact_match']*100:>7.2f}% {d2['exact_match']*100:>7.2f}% "
            f"{delta:>+7.2f}% | {d1['cer']:>8.4f} {d2['cer']:>8.4f} {d2['char_accuracy']*100:>8.2f}%",
            flush=True,
        )


def evaluate_golden_crops_comparison(
    base_onnx: Optional[Path],
    cand_onnx: Path,
    *,
    base_tag: str = "base",
    cand_tag: str = "cand",
) -> Dict[str, Any]:
    """Benchmark baseline vs candidate ONNX on the Frozen Golden OCR crops (read-only held-out check)."""
    try:
        from training.pipeline.golden_eval import evaluate_ocr_model_on_golden_crops
    except ImportError as exc:
        print(f"[train_ocr] Skipping golden crops eval (missing runtime dep in this venv: {exc})", flush=True)
        return {"available": False, "error": str(exc)}

    out: Dict[str, Any] = {}
    cand_r = evaluate_ocr_model_on_golden_crops(cand_onnx)
    out["candidate"] = cand_r
    base_r = evaluate_ocr_model_on_golden_crops(base_onnx) if (base_onnx is not None and base_onnx.is_file()) else None
    if base_r is not None:
        out["baseline"] = base_r

    print(f"\n=== Frozen Golden OCR Crops Benchmark ({cand_r.get('total_crops', 0)} crops) ===", flush=True)
    if base_r is not None and base_r.get("available"):
        d_em = (cand_r.get("exact_match_accuracy", 0.0) - base_r.get("exact_match_accuracy", 0.0)) * 100.0
        d_ref = (cand_r.get("refdes_exact_match", 0.0) - base_r.get("refdes_exact_match", 0.0)) * 100.0
        d_val = (cand_r.get("value_exact_match", 0.0) - base_r.get("value_exact_match", 0.0)) * 100.0
        d_ch = (cand_r.get("char_accuracy", 0.0) - base_r.get("char_accuracy", 0.0)) * 100.0
        print(
            f"Overall EM : {base_tag}={base_r['exact_match_accuracy']*100:.2f}% -> "
            f"{cand_tag}={cand_r['exact_match_accuracy']*100:.2f}% ({d_em:+.2f} pp)",
            flush=True,
        )
        print(
            f"RefDes EM  : {base_tag}={base_r['refdes_exact_match']*100:.2f}% -> "
            f"{cand_tag}={cand_r['refdes_exact_match']*100:.2f}% ({d_ref:+.2f} pp) | "
            f"Value EM: {base_r['value_exact_match']*100:.2f}% -> {cand_r['value_exact_match']*100:.2f}% ({d_val:+.2f} pp) | "
            f"CharAcc: {base_r['char_accuracy']*100:.2f}% -> {cand_r['char_accuracy']*100:.2f}% ({d_ch:+.2f} pp)",
            flush=True,
        )
        for brand in sorted(set(base_r.get("by_brand", {})) | set(cand_r.get("by_brand", {}))):
            b1 = base_r.get("by_brand", {}).get(brand, {})
            b2 = cand_r.get("by_brand", {}).get(brand, {})
            print(
                f"  Brand {brand:<8}: {b1.get('exact', 0)}/{b1.get('total', 0)} ({b1.get('exact_match_accuracy', 0.0)*100:.1f}%) -> "
                f"{b2.get('exact', 0)}/{b2.get('total', 0)} ({b2.get('exact_match_accuracy', 0.0)*100:.1f}%)",
                flush=True,
            )
    else:
        print(
            f"{cand_tag}: EM={cand_r.get('exact_match_accuracy', 0.0)*100:.2f}%, "
            f"RefDes={cand_r.get('refdes_exact_match', 0.0)*100:.2f}%, "
            f"Val={cand_r.get('value_exact_match', 0.0)*100:.2f}%, "
            f"CharAcc={cand_r.get('char_accuracy', 0.0)*100:.2f}%",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 4. Dynamic-Width ONNX Export & Verification
# ---------------------------------------------------------------------------

def export_and_verify_onnx(
    model: nn.Module,
    onnx_path: Path,
    *,
    opset: int = 17,
) -> Dict[str, Any]:
    import onnx
    import onnxruntime as ort

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    # Export with B=1 dummy so ONNX LSTM zero-state initialization generalizes cleanly to ANY batch size!
    dummy = torch.randn(1, 1, INPUT_HEIGHT, 128, dtype=torch.float32)

    tmp_path = onnx_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model_cpu,
        dummy,
        str(tmp_path),
        opset_version=opset,
        dynamo=False,
        do_constant_folding=True,
        input_names=["images"],
        output_names=["logits"],
        dynamic_axes={
            "images": {0: "batch", 3: "width"},
            "logits": {0: "batch", 1: "time"},
        },
    )
    os.replace(tmp_path, onnx_path)

    # Validate ONNX graph integrity
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Validate dynamic batch + dynamic width numerical parity in onnxruntime CPU
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    max_diff = 0.0
    shapes_verified: List[str] = []
    with torch.no_grad():
        for b, w in [(1, 24), (1, 32), (1, 72), (4, 128), (12, 240)]:
            arr = np.random.uniform(-1.0, 1.0, size=(b, 1, INPUT_HEIGHT, w)).astype(np.float32)
            ort_out = sess.run(None, {"images": arr})[0]
            pt_out = model_cpu(torch.from_numpy(arr)).numpy()
            diff = float(np.max(np.abs(ort_out - pt_out)))
            max_diff = max(max_diff, diff)
            shapes_verified.append(f"({b},1,48,{w})->{tuple(ort_out.shape)}")

    # Benchmark CPU latency per crop on a realistic 25-crop batch
    bench_x = np.random.uniform(-1.0, 1.0, size=(25, 1, INPUT_HEIGHT, 128)).astype(np.float32)
    for _ in range(4):
        sess.run(None, {"images": bench_x})
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        sess.run(None, {"images": bench_x})
        times.append((time.perf_counter() - t0) * 1000.0 / 25.0)

    size_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "onnx_size_mb": size_mb,
        "cpu_ms_per_crop_bench": round(float(np.median(times)), 3),
        "max_parity_diff": float(f"{max_diff:.2e}"),
        "shapes_verified": shapes_verified,
    }


# ---------------------------------------------------------------------------
# 5. Training Loop
# ---------------------------------------------------------------------------

def _build_ocr_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train compact Vintage Electronics OCR CRNN on MPS and export ONNX.")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "training" / "scratch" / "ocr_crops")
    parser.add_argument(
        "--out-onnx",
        type=Path,
        default=REPO_ROOT / "training" / "staging" / "candidates" / "electronics_ocr_candidate.onnx",
    )
    parser.add_argument("--arch", type=str, default="v5", choices=["v1", "v2", "v3", "v4", "v5"])
    parser.add_argument("--real-val-weight", type=float, default=0.45, help="Weight of real_val exact_match in checkpoint selection.")
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=1.6e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lstm-hidden", type=int, default=None, help="Override arch default lstm_hidden.")
    parser.add_argument("--dropout", type=float, default=0.14)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--warm-start-pt", type=Path, default=None)
    parser.add_argument("--warm-start-onnx", type=Path, default=None, help="Losslessly warm-start from a same-architecture ONNX model (continual v2->v3 fine-tuning).")
    parser.add_argument("--wise-ft-alpha", type=float, default=1.0, help="WiSE-FT weight-space blend alpha in (0, 1] with warm-start anchor (1.0 = pure fine-tuned, 0.5 = 50/50 soup + BN recalibration).")
    parser.add_argument("--soup-from-pt", type=Path, default=None, help="Skip training and build exact WiSE-FT soup between --warm-start-onnx and --soup-from-pt using --wise-ft-alpha.")
    parser.add_argument("--save-pt", type=Path, default=None, help="Optional checkpoint path (e.g. training/runs/ocr_crops/best.pt).")
    parser.add_argument(
        "--gemini-val-jsonl",
        type=Path,
        default=REPO_ROOT / "training" / "sources" / "ocr_labels" / "crops_val.jsonl",
    )
    parser.add_argument(
        "--compare-v1-onnx",
        type=Path,
        default=REPO_ROOT / "backend" / "vision_model" / "weights" / "electronics_ocr.onnx",
    )
    parser.add_argument("--eval-golden-crops", action="store_true", help="Also benchmark baseline vs candidate on Frozen Golden OCR crops.")
    parser.add_argument("--eval-only", action="store_true", help="Skip training; compare --compare-v1-onnx vs --out-onnx on --gemini-val-jsonl.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    return parser


def _select_ocr_device(device_arg: str) -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _init_ocr_model_and_warmstart(
    args: argparse.Namespace,
    train_npz: Path,
    device: torch.device,
) -> Tuple[ElectronicsCRNN, Tuple[int, ...], int, int, Optional[Dict[str, torch.Tensor]]]:
    cnn_chs, default_lh = _ARCH_PRESETS[args.arch]
    lstm_h = int(args.lstm_hidden) if args.lstm_hidden is not None else default_lh
    model = ElectronicsCRNN(
        vocab_size=len(VOCAB_LIST),
        lstm_hidden=lstm_h,
        dropout=args.dropout,
        cnn_channels=cnn_chs,
    ).to(device)

    warm_base_state: Optional[Dict[str, torch.Tensor]] = None
    if args.warm_start_pt is not None and args.warm_start_pt.is_file():
        n_loaded = load_warm_start_weights(model, args.warm_start_pt)
        warm_base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[train_ocr] Warm-started {n_loaded} matching tensors from {args.warm_start_pt}", flush=True)
    elif args.warm_start_onnx is not None and args.warm_start_onnx.is_file():
        calib_ds_clean = PackedOCRDataset(train_npz, augment=False, seed=args.seed)
        n_loaded = load_warm_start_onnx(model, args.warm_start_onnx, calib_dataset=calib_ds_clean, calib_device=device)
        warm_base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[train_ocr] Losslessly warm-started {n_loaded} tensors (zero-shock BN calibrated) from {args.warm_start_onnx}", flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[train_ocr] ElectronicsCRNN ({args.arch}) cnn={cnn_chs} lstm_h={lstm_h} "
        f"params={n_params:,} (~{n_params * 4 / 1e6:.2f} MB fp32), vocab={len(VOCAB_LIST)}",
        flush=True,
    )
    return model, cnn_chs, lstm_h, n_params, warm_base_state


def _build_wise_ft_soup_only(
    args: argparse.Namespace,
    model: ElectronicsCRNN,
    warm_base_state: Optional[Dict[str, torch.Tensor]],
    train_npz: Path,
    val_ds: PackedOCRDataset,
    real_val_ds: Optional[PackedOCRDataset],
    device: torch.device,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if warm_base_state is None:
        raise ValueError("--soup-from-pt requires --warm-start-onnx or --warm-start-pt as the base anchor.")
    ft_ckpt = torch.load(str(args.soup_from_pt), map_location="cpu", weights_only=False)
    ft_sd = ft_ckpt.get("state_dict", ft_ckpt) if isinstance(ft_ckpt, dict) else ft_ckpt
    calib_ds_clean = PackedOCRDataset(train_npz, augment=False, seed=args.seed)
    apply_wise_ft_and_recalibrate_bn(
        model, warm_base_state, ft_sd, args.wise_ft_alpha,
        calib_dataset=calib_ds_clean, calib_device=device, calib_batches=60,
    )
    sv = evaluate_dataset(model, val_ds, device, batch_size=128)
    rv = evaluate_dataset(model, real_val_ds, device, batch_size=128) if (real_val_ds is not None and len(real_val_ds) > 0) else None
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metrics = {
        "best_epoch": f"wise_ft_{args.wise_ft_alpha:.2f}",
        "best_weights_tag": f"wise_ft_a{args.wise_ft_alpha:.2f}",
        "combined_score": round(0.45 * rv["exact_match"] + 0.15 * rv["char_accuracy"] + 0.40 * sv["exact_match"], 4) if (rv and rv["count"] >= 20) else sv["exact_match"],
        "synth_val": sv,
        "real_val": rv,
    }
    print(
        f"[train_ocr] Built WiSE-FT soup (alpha={args.wise_ft_alpha:.2f}) | "
        f"synth_exact={sv['exact_match']*100:.2f}% (cer={sv['cer']:.4f}) | "
        f"real_exact={(rv['exact_match']*100 if rv else 0.0):.2f}%",
        flush=True,
    )
    return best_state, best_metrics


def _train_one_ocr_epoch(
    model: ElectronicsCRNN,
    train_ds: PackedOCRDataset,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    ema: Optional[ModelEMA],
    device: torch.device,
    batch_size: int,
    seed: int,
) -> float:
    model.train()
    batches = make_width_bucketed_batches(train_ds, batch_size, shuffle=True, seed=seed)
    loss_sum = 0.0
    n_batches = 0
    for b_idx in batches:
        imgs, targets, in_lens, tgt_lens, _, _ = collate_ocr_batch(train_ds, b_idx)
        imgs = imgs.to(device)
        optimizer.zero_grad(set_to_none=True)
        log_probs = model(imgs).log_softmax(dim=2).permute(1, 0, 2)
        if device.type == "mps":
            raw_losses = criterion(log_probs.cpu(), targets, in_lens, tgt_lens)
            tgt_l_f = tgt_lens.float()
        else:
            in_l_dev, tgt_l_dev = in_lens.to(device), tgt_lens.to(device)
            raw_losses = criterion(log_probs, targets.to(device), in_l_dev, tgt_l_dev)
            tgt_l_f = tgt_l_dev.float()
        per_sample = torch.where(tgt_l_f > 0, raw_losses / tgt_l_f.clamp(min=1.0), 0.25 * (raw_losses / 3.5))
        finite_mask = torch.isfinite(per_sample)
        if not finite_mask.any():
            continue
        loss = per_sample[finite_mask].mean()
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 4.5)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        loss_sum += float(loss.detach().cpu())
        n_batches += 1
    return loss_sum / max(1, n_batches)


def _evaluate_epoch_candidates(
    model: ElectronicsCRNN,
    ema: Optional[ModelEMA],
    epoch: int,
    val_ds: PackedOCRDataset,
    real_val_ds: Optional[PackedOCRDataset],
    device: torch.device,
    real_val_weight: float,
) -> Tuple[str, float, Dict[str, Any], Optional[Dict[str, Any]], nn.Module]:
    candidates: List[Tuple[str, nn.Module]] = [("raw", model)]
    if ema is not None and epoch >= 3:
        candidates.append(("ema", ema.ema))

    best_tag, best_score, best_sv, best_rv, best_mod = "raw", -1.0, {}, None, model
    for tag, cand_mod in candidates:
        sv = evaluate_dataset(cand_mod, val_ds, device, batch_size=128)
        rv = evaluate_dataset(cand_mod, real_val_ds, device, batch_size=128) if (real_val_ds is not None and len(real_val_ds) > 0) else None
        if rv is not None and rv["count"] >= 20:
            rw = float(np.clip(real_val_weight, 0.1, 0.85))
            sw = max(0.05, 1.0 - rw - 0.15)
            sc = rw * rv["exact_match"] + 0.15 * rv["char_accuracy"] + sw * sv["exact_match"]
        else:
            sc = sv["exact_match"]
        if sc > best_score:
            best_tag, best_score, best_sv, best_rv, best_mod = tag, sc, sv, rv, cand_mod
    return best_tag, best_score, best_sv, best_rv, best_mod


def _apply_post_train_wise_ft(
    args: argparse.Namespace,
    model: ElectronicsCRNN,
    warm_base_state: Dict[str, torch.Tensor],
    best_state: Optional[Dict[str, torch.Tensor]],
    best_metrics: Dict[str, Any],
    train_npz: Path,
    val_ds: PackedOCRDataset,
    real_val_ds: Optional[PackedOCRDataset],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    calib_ds_clean = PackedOCRDataset(train_npz, augment=False, seed=args.seed)
    apply_wise_ft_and_recalibrate_bn(
        model, warm_base_state, best_state or model.state_dict(), args.wise_ft_alpha,
        calib_dataset=calib_ds_clean, calib_device=device, calib_batches=60,
    )
    sv_soup = evaluate_dataset(model, val_ds, device, batch_size=128)
    rv_soup = evaluate_dataset(model, real_val_ds, device, batch_size=128) if (real_val_ds is not None and len(real_val_ds) > 0) else None
    souped_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metrics["best_weights_tag"] = f"{best_metrics.get('best_weights_tag')}+wise_ft_a{args.wise_ft_alpha:.2f}"
    best_metrics["synth_val"] = sv_soup
    best_metrics["real_val"] = rv_soup
    print(
        f"[train_ocr] Applied WiSE-FT soup (alpha={args.wise_ft_alpha:.2f}) | "
        f"synth_exact={sv_soup['exact_match']*100:.2f}% | real_exact={(rv_soup['exact_match']*100 if rv_soup else 0.0):.2f}%",
        flush=True,
    )
    return souped_state


def _run_ocr_training_loop(
    args: argparse.Namespace,
    model: ElectronicsCRNN,
    warm_base_state: Optional[Dict[str, torch.Tensor]],
    train_npz: Path,
    train_ds: PackedOCRDataset,
    val_ds: PackedOCRDataset,
    real_val_ds: Optional[PackedOCRDataset],
    device: torch.device,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Dict[str, Any], List[Dict[str, Any]], float]:
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    criterion = nn.CTCLoss(blank=0, reduction="none", zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = max(1, int(math.ceil(len(train_ds) / float(args.batch_size))))
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(steps_per_epoch, max(20, total_steps // 14))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
    best_score = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_metrics: Dict[str, Any] = {}
    history: List[Dict[str, Any]] = []
    t_train0 = time.time()
    is_warm = (args.warm_start_pt is not None and args.warm_start_pt.is_file()) or (
        args.warm_start_onnx is not None and args.warm_start_onnx.is_file()
    )
    min_commit_ep = 2 if (is_warm and args.epochs >= 4) else 1

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        avg_loss = _train_one_ocr_epoch(
            model, train_ds, criterion, optimizer, scheduler, ema, device, args.batch_size, args.seed + epoch * 31
        )
        ep_tag, ep_score, ep_sv, ep_rv, ep_mod = _evaluate_epoch_candidates(
            model, ema, epoch, val_ds, real_val_ds, device, args.real_val_weight
        )
        ep_s = time.time() - ep_t0
        rv_str = (
            f"real_exact={ep_rv['exact_match']*100:.2f}% (ref={ep_rv['refdes_exact_match']*100:.1f}%, cer={ep_rv['cer']:.4f})"
            if ep_rv else "real=n/a"
        )
        print(
            f"[ep {epoch:02d}/{args.epochs:02d} ({ep_tag})] loss={avg_loss:.4f} | "
            f"synth_exact={ep_sv['exact_match']*100:.2f}% (cer={ep_sv['cer']:.4f}) | "
            f"{rv_str} | lr={scheduler.get_last_lr()[0]:.5f} | {ep_s:.1f}s",
            flush=True,
        )
        history.append({
            "epoch": epoch, "weights_used": ep_tag, "train_loss": round(avg_loss, 4),
            "synth_val_exact": ep_sv["exact_match"], "synth_val_cer": ep_sv["cer"],
            "real_val_exact": ep_rv["exact_match"] if ep_rv else None,
            "real_val_cer": ep_rv["cer"] if ep_rv else None,
            "real_refdes_exact": ep_rv["refdes_exact_match"] if ep_rv else None,
            "combined_score": round(ep_score, 4), "epoch_s": round(ep_s, 2),
        })
        if epoch >= min_commit_ep and ep_score > best_score:
            best_score = ep_score
            best_state = {k: v.detach().cpu().clone() for k, v in ep_mod.state_dict().items()}
            best_metrics = {
                "best_epoch": epoch, "best_weights_tag": ep_tag,
                "combined_score": round(ep_score, 4), "synth_val": ep_sv, "real_val": ep_rv,
            }

    total_train_s = round(time.time() - t_train0, 2)
    print(
        f"[train_ocr] Finished {args.epochs} epochs in {total_train_s}s. "
        f"Best epoch={best_metrics['best_epoch']} ({best_metrics.get('best_weights_tag')}, score={best_score:.4f})",
        flush=True,
    )
    if best_state is not None:
        model.load_state_dict(best_state)
    if warm_base_state is not None and 0.0 < args.wise_ft_alpha < 1.0:
        best_state = _apply_post_train_wise_ft(
            args, model, warm_base_state, best_state, best_metrics, train_npz, val_ds, real_val_ds, device
        )
    return best_state, best_metrics, history, total_train_s


def _run_post_export_benchmarks(args: argparse.Namespace) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    gemini_val_eval: Optional[Dict[str, Any]] = None
    if args.gemini_val_jsonl.is_file():
        v2_raw = evaluate_onnx_on_gemini_val(args.out_onnx, args.gemini_val_jsonl, strip_borders=False)
        v2_strip = evaluate_onnx_on_gemini_val(args.out_onnx, args.gemini_val_jsonl, strip_borders=True)
        gemini_val_eval = {"v2_raw": v2_raw, "v2_strip": v2_strip}
        if args.compare_v1_onnx.is_file():
            v1_raw = evaluate_onnx_on_gemini_val(args.compare_v1_onnx, args.gemini_val_jsonl, strip_borders=False)
            v1_strip = evaluate_onnx_on_gemini_val(args.compare_v1_onnx, args.gemini_val_jsonl, strip_borders=True)
            gemini_val_eval["v1_raw"] = v1_raw
            gemini_val_eval["v1_strip"] = v1_strip
            print_v1_vs_v2_table(v1_raw, v2_raw, label="(strip_borders=False, tight Gemini crops)", base_tag="active", cand_tag=args.arch)
            print_v1_vs_v2_table(v1_strip, v2_strip, label="(strip_borders=True, general runtime default)", base_tag="active", cand_tag=args.arch)

    golden_crops_eval: Optional[Dict[str, Any]] = None
    if args.eval_golden_crops:
        golden_crops_eval = evaluate_golden_crops_comparison(
            args.compare_v1_onnx if args.compare_v1_onnx.is_file() else None,
            args.out_onnx,
            base_tag="active",
            cand_tag=args.arch,
        )
    return gemini_val_eval, golden_crops_eval


def _write_ocr_sidecar_metadata(
    args: argparse.Namespace,
    cnn_chs: Tuple[int, ...],
    lstm_h: int,
    n_params: int,
    onnx_info: Dict[str, Any],
    total_train_s: float,
    device: torch.device,
    best_metrics: Dict[str, Any],
    gemini_val_eval: Optional[Dict[str, Any]],
    golden_crops_eval: Optional[Dict[str, Any]],
    train_ds: PackedOCRDataset,
    val_ds: PackedOCRDataset,
    real_val_ds: Optional[PackedOCRDataset],
    history: List[Dict[str, Any]],
) -> Path:
    sidecar_path = args.out_onnx.with_suffix(".json")
    dataset_stats_path = args.dataset_dir / "dataset_stats.json"
    dataset_stats = json.loads(dataset_stats_path.read_text(encoding="utf-8")) if dataset_stats_path.exists() else {}
    sidecar = {
        "model_kind": "electronics_ocr",
        "model_version": args.arch,
        "architecture": f"ElectronicsCRNN_5Conv_{'x'.join(map(str, cnn_chs))}_2BiLSTM{lstm_h}",
        "vocab": VOCAB_LIST,
        "vocab_size": len(VOCAB_LIST),
        "blank_idx": 0,
        "input_name": "images",
        "output_name": "logits",
        "input_height": INPUT_HEIGHT,
        "min_width": MIN_WIDTH,
        "max_width": MAX_WIDTH,
        "width_stride": WIDTH_STRIDE,
        "norm_mean": 0.5,
        "norm_std": 0.5,
        "pad_value": 255,
        "num_params": n_params,
        "onnx_path": str(args.out_onnx.relative_to(REPO_ROOT)) if args.out_onnx.is_relative_to(REPO_ROOT) else str(args.out_onnx),
        "onnx_size_mb": onnx_info["onnx_size_mb"],
        "cpu_ms_per_crop_bench": onnx_info["cpu_ms_per_crop_bench"],
        "max_parity_diff": onnx_info["max_parity_diff"],
        "shapes_verified": onnx_info["shapes_verified"],
        "trained_epochs": args.epochs,
        "wise_ft_alpha": args.wise_ft_alpha,
        "train_time_s": total_train_s,
        "device": str(device),
        "best_epoch": best_metrics.get("best_epoch"),
        "best_weights_tag": best_metrics.get("best_weights_tag"),
        "synth_val_exact_match": best_metrics.get("synth_val", {}).get("exact_match", 0.0),
        "synth_val_cer": best_metrics.get("synth_val", {}).get("cer", 1.0),
        "synth_val_refdes_exact_match": best_metrics.get("synth_val", {}).get("refdes_exact_match", 0.0),
        "synth_val_by_category": best_metrics.get("synth_val", {}).get("by_category"),
        "real_val_exact_match": (best_metrics.get("real_val") or {}).get("exact_match"),
        "real_val_cer": (best_metrics.get("real_val") or {}).get("cer"),
        "real_val_refdes_exact_match": (best_metrics.get("real_val") or {}).get("refdes_exact_match"),
        "real_val_count": (best_metrics.get("real_val") or {}).get("count", 0),
        "gemini_val_eval": gemini_val_eval,
        "golden_crops_eval": golden_crops_eval,
        "dataset_summary": {
            "train_count": len(train_ds),
            "synth_val_count": len(val_ds),
            "real_val_count": len(real_val_ds) if real_val_ds else 0,
            "gemini_train_unique": dataset_stats.get("gemini_train_unique"),
            "gemini_train_expanded": dataset_stats.get("gemini_train_expanded"),
            "accepted_ocr_unique": dataset_stats.get("accepted_ocr_unique"),
            "accepted_ocr_expanded": dataset_stats.get("accepted_ocr_expanded"),
            "accepted_ocr_stats": dataset_stats.get("accepted_ocr_stats"),
            "real_train_unique": dataset_stats.get("real_train_unique"),
        },
        "history": history,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[train_ocr] Wrote sidecar metadata -> {sidecar_path}", flush=True)
    return sidecar_path


def main() -> None:
    args = _build_ocr_arg_parser().parse_args()

    if args.eval_only:
        for sb in (False, True):
            v1_r = evaluate_onnx_on_gemini_val(args.compare_v1_onnx, args.gemini_val_jsonl, strip_borders=sb)
            v2_r = evaluate_onnx_on_gemini_val(args.out_onnx, args.gemini_val_jsonl, strip_borders=sb)
            print_v1_vs_v2_table(v1_r, v2_r, label=f"(strip_borders={sb})", base_tag="active", cand_tag=args.arch)
        if args.eval_golden_crops:
            evaluate_golden_crops_comparison(args.compare_v1_onnx, args.out_onnx, base_tag="active", cand_tag=args.arch)
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = _select_ocr_device(args.device)

    train_npz = args.dataset_dir / "train_packed.npz"
    val_npz = args.dataset_dir / "val_packed.npz"
    real_val_npz = args.dataset_dir / "real_val_packed.npz"
    if not train_npz.exists():
        raise FileNotFoundError(f"Dataset not found at {train_npz}. Run `python training/cli.py build-dataset --model ocr` first.")

    t_load = time.time()
    train_ds = PackedOCRDataset(train_npz, augment=True, seed=args.seed)
    val_ds = PackedOCRDataset(val_npz, augment=False, seed=args.seed + 1)
    real_val_ds = PackedOCRDataset(real_val_npz, augment=False, seed=args.seed + 2) if real_val_npz.exists() else None
    print(
        f"[train_ocr] Loaded datasets in {time.time() - t_load:.2f}s | "
        f"train={len(train_ds)}, synth_val={len(val_ds)}, "
        f"real_val={len(real_val_ds) if real_val_ds else 0} | device={device}",
        flush=True,
    )

    model, cnn_chs, lstm_h, n_params, warm_base_state = _init_ocr_model_and_warmstart(args, train_npz, device)

    if args.soup_from_pt is not None and args.soup_from_pt.is_file():
        best_state, best_metrics = _build_wise_ft_soup_only(
            args, model, warm_base_state, train_npz, val_ds, real_val_ds, device
        )
        history: List[Dict[str, Any]] = []
        total_train_s = 0.0
    else:
        best_state, best_metrics, history, total_train_s = _run_ocr_training_loop(
            args, model, warm_base_state, train_npz, train_ds, val_ds, real_val_ds, device
        )

    if args.save_pt is not None:
        args.save_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "arch": args.arch,
                "cnn_channels": cnn_chs,
                "lstm_hidden": lstm_h,
                "vocab": VOCAB_LIST,
                "state_dict": best_state or model.state_dict(),
                "best_metrics": best_metrics,
            },
            str(args.save_pt),
        )
        print(f"[train_ocr] Saved PyTorch checkpoint -> {args.save_pt}", flush=True)

    if device.type == "mps":
        torch.mps.empty_cache()

    onnx_info = export_and_verify_onnx(model, args.out_onnx, opset=17)
    print(
        f"[train_ocr] Exported ONNX -> {args.out_onnx} ({onnx_info['onnx_size_mb']} MB, "
        f"{onnx_info['cpu_ms_per_crop_bench']} ms/crop CPU, max_parity_diff={onnx_info['max_parity_diff']})",
        flush=True,
    )
    gemini_val_eval, golden_crops_eval = _run_post_export_benchmarks(args)
    _write_ocr_sidecar_metadata(
        args, cnn_chs, lstm_h, n_params, onnx_info, total_train_s, device,
        best_metrics, gemini_val_eval, golden_crops_eval, train_ds, val_ds, real_val_ds, history,
    )


if __name__ == "__main__":
    main()
