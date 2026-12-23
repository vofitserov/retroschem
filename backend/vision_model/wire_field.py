"""
Zero-PyTorch ONNX Runtime inference & full-sheet cost-field builder for Stage 3 `wire_field.onnx`.

Dependencies: Python stdlib + numpy + cv2 + onnxruntime (NO PyTorch!).
Safe to import and execute inside the lean serving runtime `.venv`.

Full-Sheet Global Architecture (Plan Section 3.5):
  - `WireFieldPredictor.predict_full_image(...)` tiles arbitrarily large schematics
    (up to 135 MP `13200 x 10200`) into overlapping `640 x 640` windows (`96 px` overlap),
    blends probabilities with a border-aware 2D separable Hann / raised-cosine feather
    window via a low-memory rolling row-strip accumulator, and quantizes directly into
    ONE global `uint8 [5, H // out_stride, W // out_stride]` array (~30-60 MB RAM even on
    135 MP sheets!).
  - `build_neural_wire_cost_field(...)` converts those 5 neural probability channels
    `(wire_H, wire_V, wire_diag, junction, crossing)` into a drop-in `WireCostField` for
    `wire_tracer_v2.trace_pin_connectivity_v2(...)`, running ONCE globally across the
    complete circuit with zero tile seams.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime .venv always includes onnxruntime
    ort = None  # type: ignore[assignment]


WIRE_FIELD_CHANNELS: Tuple[str, ...] = (
    "wire_H",
    "wire_V",
    "wire_diag",
    "junction",
    "crossing",
)
NUM_WIRE_FIELD_CHANNELS: int = len(WIRE_FIELD_CHANNELS)

DEFAULT_WIRE_FIELD_WEIGHTS: Path = (
    Path(__file__).resolve().parent / "weights" / "wire_field.onnx"
)
WIRE_FIELD_WEIGHTS_ENV: str = "RETROSCHEM_WIRE_FIELD_WEIGHTS"

# Component types excluded from `comp_body_mask` (strictly matching `synth_dataset.py` & Stage 1)
COMP_BODY_EXCLUDED_TYPES: frozenset[str] = frozenset(
    {"gnd", "junction", "crossing", "ext_port", "ic_pin", "cap_plus"}
)

# Process-wide lazy caches
_SESSION_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
_DEFAULT_PREDICTOR: Optional["WireFieldPredictor"] = None


# ---------------------------------------------------------------------------
# Path & ONNX Runtime Session Management
# ---------------------------------------------------------------------------

def resolve_wire_field_weights_path(weights_path: Optional[str | Path] = None) -> Path:
    """Resolve `wire_field.onnx` weights path (explicit arg > env var > default path).

    Setting `RETROSCHEM_WIRE_FIELD_WEIGHTS=""` or `"off"` / `"none"` explicitly disables loading.
    """
    if weights_path is not None:
        return Path(weights_path)
    if WIRE_FIELD_WEIGHTS_ENV in os.environ:
        env_override = os.environ.get(WIRE_FIELD_WEIGHTS_ENV, "").strip()
        if env_override.lower() in ("", "off", "none", "0", "false"):
            return Path("__wire_field_disabled__.onnx")
        return Path(env_override)
    return DEFAULT_WIRE_FIELD_WEIGHTS


def is_wire_field_available(weights_path: Optional[str | Path] = None) -> bool:
    """Return True iff ONNX Runtime is installed and resolved `wire_field.onnx` exists on disk."""
    if ort is None:
        return False
    return resolve_wire_field_weights_path(weights_path).is_file()


def _get_or_create_session(weights_path: Path) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Lazily load and cache an `onnxruntime.InferenceSession` on CPUExecutionProvider."""
    if ort is None:
        return None
    resolved = weights_path.resolve()
    if not resolved.is_file():
        return None
    key = str(resolved)
    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        key,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    input_type = inp.type or "tensor(float)"
    input_dtype = np.float16 if "float16" in input_type else np.float32
    in_shape = inp.shape
    supports_dynamic_batch = False
    if len(in_shape) == 4:
        bdim = in_shape[0]
        supports_dynamic_batch = (
            bdim is None
            or isinstance(bdim, str)
            or (isinstance(bdim, int) and bdim <= 0)
        )

    meta = {
        "input_name": inp.name,
        "output_name": out.name,
        "input_dtype": input_dtype,
        "supports_dynamic_batch": supports_dynamic_batch,
        "model_name": resolved.name,
        "weights_path": key,
    }
    _SESSION_CACHE[key] = (session, meta)
    return session, meta


def reset_wire_field_cache() -> None:
    """Clear cached `wire_field.onnx` ONNX Runtime sessions and lazy singleton predictor.

    Called by `training/pipeline/model_registry.py` on weight promotion or rollback.
    """
    global _DEFAULT_PREDICTOR
    _SESSION_CACHE.clear()
    _DEFAULT_PREDICTOR = None


# Alias matching `detector.py` / `model_registry.py` naming conventions
clear_wire_field_cache = reset_wire_field_cache


# ---------------------------------------------------------------------------
# Image & Feather Helpers
# ---------------------------------------------------------------------------

def _to_rgb_u8(image: np.ndarray) -> np.ndarray:
    """Normalize input OpenCV image (BGR, BGRA, or Grayscale) to 3-channel uint8 RGB."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported image shape for WireFieldPredictor: {image.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _normalize_body_mask_f32(comp_body_mask: Optional[np.ndarray], h: int, w: int) -> np.ndarray:
    """Normalize optional `comp_body_mask` to `(H, W)` float32 in `[0.0, 1.0]`."""
    if comp_body_mask is None:
        return np.zeros((h, w), dtype=np.float32)
    m = comp_body_mask
    if m.ndim == 3:
        m = m[:, :, 0]
    if m.shape[:2] != (h, w):
        m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    if m.dtype == np.bool_:
        return m.astype(np.float32)
    mf = m.astype(np.float32, copy=False)
    if float(np.max(mf)) > 1.5 if mf.size else False:
        return np.clip(mf / 255.0, 0.0, 1.0)
    return np.clip(mf, 0.0, 1.0)


def _sigmoid_f32(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid on float32 logits."""
    x = np.clip(logits.astype(np.float32, copy=False), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32, copy=False)


def _tile_origins(total: int, tile_size: int, overlap: int) -> List[int]:
    """Compute sorted unique tile start coordinates covering `[0, total)`."""
    if total <= tile_size:
        return [0]
    step = max(32, int(tile_size) - int(overlap))
    coords: List[int] = []
    pos = 0
    last = total - tile_size
    while pos < last:
        coords.append(pos)
        pos += step
    if not coords or coords[-1] != last:
        coords.append(last)
    return coords


def _feather_1d(
    length: int,
    ramp_start: int,
    ramp_end: int,
    *,
    eps: float = 1e-3,
) -> np.ndarray:
    """Border-aware 1D raised-cosine (Hann) feather weight in `[eps, 1.0]`.

    - Outer image boundaries (`ramp_start == 0` or `ramp_end == 0`) keep weight `1.0`
      so there is zero edge attenuation.
    - Interior overlapping margins smoothly ramp via `0.5 * (1 - cos(pi * t))`, which
      satisfies exact partition-of-unity across adjacent tiles.
    """
    w = np.ones(length, dtype=np.float32)
    rs = min(max(0, int(ramp_start)), length // 2)
    re = min(max(0, int(ramp_end)), length - rs)
    if rs > 0:
        t = (np.arange(rs, dtype=np.float32) + 0.5) / float(rs)
        w[:rs] = np.maximum(eps, 0.5 * (1.0 - np.cos(math.pi * t))).astype(np.float32)
    if re > 0:
        t = (np.arange(re, dtype=np.float32) + 0.5) / float(re)
        ramp = np.maximum(eps, 0.5 * (1.0 - np.cos(math.pi * t))).astype(np.float32)
        w[length - re :] = np.minimum(w[length - re :], ramp[::-1])
    return w


def _resize_probs_5ch(probs: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize `(5, H, W)` float32 probabilities cleanly to `(5, out_h, out_w)`."""
    if probs.shape[1] == out_h and probs.shape[2] == out_w:
        return probs
    interp = cv2.INTER_AREA if (out_h < probs.shape[1] or out_w < probs.shape[2]) else cv2.INTER_LINEAR
    out = np.empty((probs.shape[0], out_h, out_w), dtype=np.float32)
    for c in range(probs.shape[0]):
        out[c] = cv2.resize(probs[c], (out_w, out_h), interpolation=interp)
    return out


# ---------------------------------------------------------------------------
# WireFieldPredictor (Lazy Singleton + Feathered Full-Sheet Streaming)
# ---------------------------------------------------------------------------

class WireFieldPredictor:
    """Zero-PyTorch ONNX Runtime predictor for dense 5-channel schematic wire fields."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        *,
        session: Optional[Any] = None,
        input_name: Optional[str] = None,
        output_name: Optional[str] = None,
        input_dtype: Optional[np.dtype] = None,
        supports_dynamic_batch: Optional[bool] = None,
    ) -> None:
        self._explicit_weights = Path(weights_path) if weights_path is not None else None
        self._injected_session = session
        self._injected_meta: Optional[Dict[str, Any]] = None
        if session is not None:
            in_name = input_name
            out_name = output_name
            in_dtype = input_dtype or np.float32
            dyn_b = supports_dynamic_batch
            if in_name is None and hasattr(session, "get_inputs"):
                inps = session.get_inputs()
                if inps:
                    in_name = inps[0].name
                    if input_dtype is None and hasattr(inps[0], "type"):
                        in_dtype = np.float16 if "float16" in str(inps[0].type) else np.float32
                    if dyn_b is None and hasattr(inps[0], "shape") and len(inps[0].shape) == 4:
                        bdim = inps[0].shape[0]
                        dyn_b = bdim is None or isinstance(bdim, str) or (isinstance(bdim, int) and bdim <= 0)
            if out_name is None and hasattr(session, "get_outputs"):
                outs = session.get_outputs()
                if outs:
                    out_name = outs[0].name
            self._injected_meta = {
                "input_name": in_name or "input",
                "output_name": out_name or "logits",
                "input_dtype": in_dtype,
                "supports_dynamic_batch": bool(dyn_b) if dyn_b is not None else False,
                "model_name": "injected_session",
                "weights_path": "<injected>",
            }

    @property
    def weights_path(self) -> Path:
        return resolve_wire_field_weights_path(self._explicit_weights)

    def is_available(self) -> bool:
        """Return True if an ONNX session is injected or weights file + onnxruntime exist."""
        if self._injected_session is not None:
            return True
        if ort is None:
            return False
        return self.weights_path.is_file()

    def _get_session_and_meta(self) -> Tuple[Any, Dict[str, Any]]:
        if self._injected_session is not None and self._injected_meta is not None:
            return self._injected_session, self._injected_meta
        res = _get_or_create_session(self.weights_path)
        if res is None:
            raise FileNotFoundError(
                f"Wire-field ONNX weights unavailable at {self.weights_path} "
                f"(onnxruntime installed: {ort is not None})."
            )
        return res

    def _prepare_tile_tensor(
        self,
        rgb_u8: np.ndarray,
        body_f32: np.ndarray,
        input_dtype: Any,
    ) -> Tuple[np.ndarray, int, int]:
        """Pad `(H, W)` RGB + `comp_body_mask` to multiples of 32 and build `(1, 4, Hp, Wp)`."""
        h, w = rgb_u8.shape[:2]
        pad_h = (32 - (h % 32)) % 32
        pad_w = (32 - (w % 32)) % 32
        if pad_h > 0 or pad_w > 0:
            rgb_pad = cv2.copyMakeBorder(rgb_u8, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE)
            body_pad = cv2.copyMakeBorder(body_f32, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0.0)
        else:
            rgb_pad = rgb_u8
            body_pad = body_f32

        hp, wp = rgb_pad.shape[:2]
        x = np.empty((1, 4, hp, wp), dtype=np.float32)
        x[0, 0:3, :, :] = np.transpose(rgb_pad, (2, 0, 1)).astype(np.float32) * (1.0 / 255.0)
        x[0, 3, :, :] = body_pad
        if input_dtype != np.float32:
            x = x.astype(input_dtype, copy=False)
        return x, hp, wp

    def _run_batch(
        self,
        session: Any,
        meta: Dict[str, Any],
        tensors: Sequence[np.ndarray],
    ) -> List[np.ndarray]:
        """Run one or more `(1, 4, Hp, Wp)` tile tensors through the ONNX session."""
        if not tensors:
            return []
        in_name = meta["input_name"]
        out_name = meta["output_name"]
        if len(tensors) == 1 or not meta.get("supports_dynamic_batch", False):
            outs: List[np.ndarray] = []
            for t in tensors:
                y = session.run([out_name], {in_name: t})[0]
                outs.append(_sigmoid_f32(y[0]))
            return outs

        # Check all tensors in batch share identical spatial size
        shape0 = tensors[0].shape[2:]
        if all(t.shape[2:] == shape0 for t in tensors):
            batch = np.concatenate(tensors, axis=0)
            y_batch = session.run([out_name], {in_name: batch})[0]
            probs_batch = _sigmoid_f32(y_batch)
            return [probs_batch[i] for i in range(probs_batch.shape[0])]

        outs = []
        for t in tensors:
            y = session.run([out_name], {in_name: t})[0]
            outs.append(_sigmoid_f32(y[0]))
        return outs

    def predict_tile(
        self,
        bgr: np.ndarray,
        comp_body_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict 5-channel wire-field probabilities `(5, H//2, W//2)` float32 on a single tile."""
        session, meta = self._get_session_and_meta()
        rgb_u8 = _to_rgb_u8(bgr)
        h, w = rgb_u8.shape[:2]
        body_f32 = _normalize_body_mask_f32(comp_body_mask, h, w)
        x, _, _ = self._prepare_tile_tensor(rgb_u8, body_f32, meta["input_dtype"])
        probs = self._run_batch(session, meta, [x])[0]  # (5, Hp//2, Wp//2)
        out_h = max(1, h // 2)
        out_w = max(1, w // 2)
        return np.ascontiguousarray(probs[:, :out_h, :out_w], dtype=np.float32)

    def predict_full_image(
        self,
        bgr: np.ndarray,
        comp_body_mask: Optional[np.ndarray] = None,
        *,
        tile_size: int = 640,
        overlap: int = 96,
        batch_size: int = 1,
        out_stride: int = 2,
    ) -> np.ndarray:
        """Run tiled 2D Hann-feathered inference streaming into ONE global `uint8` array.

        Args:
            bgr: Full image or tile (`(H, W, 3)` BGR, `(H, W)` gray, or `(H, W, 4)` BGRA).
            comp_body_mask: Optional `(H, W)` component interior body mask (`{0, 255}` or `[0, 1]`).
            tile_size: Inference window size (default `640`, rounded up to multiple of 32).
            overlap: Tile overlap in input pixels (default `96`).
            batch_size: Optional inference batch size along tile rows (default `1`).
            out_stride: Output downsampling stride (`2`, `3`, `4`, ...; default `2`).
                        When `out_stride >= 2` matches the global tracing lattice stride,
                        tiles stream directly into `[5, H // out_stride, W // out_stride]`
                        uint8 (~30-60 MB RAM even for 135 MP full schematics!).

        Returns:
            `probs_u8`: `(5, max(1, H // out_stride), max(1, W // out_stride))` `uint8`
                        in `[0, 255]` (`P = probs_u8 / 255.0`).
        """
        tile_sz = max(64, int(math.ceil(int(tile_size) / 32.0) * 32))
        ov = max(0, min(int(overlap), tile_sz // 2))
        stride = max(2, int(out_stride))
        bs = max(1, int(batch_size))

        rgb_u8 = _to_rgb_u8(bgr)
        h, w = rgb_u8.shape[:2]
        body_f32 = _normalize_body_mask_f32(comp_body_mask, h, w)
        out_h = max(1, h // stride)
        out_w = max(1, w // stride)

        # Single-tile fast path (zero tiling overhead for small/medium tiles)
        if h <= tile_sz and w <= tile_sz:
            probs = self.predict_tile(bgr, comp_body_mask)
            probs = _resize_probs_5ch(probs, out_h, out_w)
            return np.rint(np.clip(probs, 0.0, 1.0) * 255.0).astype(np.uint8)

        session, meta = self._get_session_and_meta()
        ys = _tile_origins(h, tile_sz, ov)
        xs = _tile_origins(w, tile_sz, ov)

        out_u8 = np.zeros((NUM_WIRE_FIELD_CHANNELS, out_h, out_w), dtype=np.uint8)
        scale = float(out_h) / float(h)
        scale_x = float(out_w) / float(w)

        def _px_span_to_out(p0: int, p1: int, total_px: int, total_out: int) -> Tuple[int, int]:
            o0 = int(round(p0 * (float(total_out) / float(total_px))))
            o1 = int(round(p1 * (float(total_out) / float(total_px))))
            o0 = max(0, min(total_out - 1, o0))
            o1 = max(o0 + 1, min(total_out, o1))
            return o0, o1

        # Rolling row-strip float32 accumulator: keeps peak RAM tiny even on 135 MP sheets!
        strip_y0 = 0
        strip_h = 0
        strip_acc = np.zeros((NUM_WIRE_FIELD_CHANNELS, 0, out_w), dtype=np.float32)
        strip_wgt = np.zeros((0, out_w), dtype=np.float32)

        for row_idx, y0 in enumerate(ys):
            y1 = min(h, y0 + tile_sz)
            ry0, ry1 = _px_span_to_out(y0, y1, h, out_h)

            # Determine next tile row's start so we know which rows are finalized after this row
            if row_idx + 1 < len(ys):
                next_y0_out, _ = _px_span_to_out(ys[row_idx + 1], min(h, ys[row_idx + 1] + tile_sz), h, out_h)
            else:
                next_y0_out = out_h

            # Resize/shift rolling strip buffer to cover [min(strip_y0, ry0) .. ry1)
            new_y0 = ry0 if strip_h == 0 else min(strip_y0, ry0)
            new_h = max(1, ry1 - new_y0)
            if strip_h == 0:
                strip_y0 = new_y0
                strip_h = new_h
                strip_acc = np.zeros((NUM_WIRE_FIELD_CHANNELS, strip_h, out_w), dtype=np.float32)
                strip_wgt = np.zeros((strip_h, out_w), dtype=np.float32)
            elif new_y0 != strip_y0 or new_h > strip_h:
                next_acc = np.zeros((NUM_WIRE_FIELD_CHANNELS, new_h, out_w), dtype=np.float32)
                next_wgt = np.zeros((new_h, out_w), dtype=np.float32)
                # Copy any surviving overlap rows from previous strip
                copy_y0 = max(strip_y0, new_y0)
                copy_y1 = min(strip_y0 + strip_h, new_y0 + new_h)
                if copy_y1 > copy_y0:
                    next_acc[:, copy_y0 - new_y0 : copy_y1 - new_y0, :] = strip_acc[
                        :, copy_y0 - strip_y0 : copy_y1 - strip_y0, :
                    ]
                    next_wgt[copy_y0 - new_y0 : copy_y1 - new_y0, :] = strip_wgt[
                        copy_y0 - strip_y0 : copy_y1 - strip_y0, :
                    ]
                strip_y0 = new_y0
                strip_h = new_h
                strip_acc = next_acc
                strip_wgt = next_wgt

            # Compute vertical feather ramp for this tile row (flat 1.0 on outer image borders)
            ramp_top = int(round(ov * scale)) if y0 > 0 else 0
            ramp_bot = int(round(ov * scale)) if y1 < h else 0
            wy = _feather_1d(ry1 - ry0, ramp_top, ramp_bot)  # (th_out,)

            # Process tiles across this row in batches of `bs`
            for b_start in range(0, len(xs), bs):
                x_chunk = xs[b_start : b_start + bs]
                tensors: List[np.ndarray] = []
                spans: List[Tuple[int, int, int, int, int, int]] = []
                for x0 in x_chunk:
                    x1 = min(w, x0 + tile_sz)
                    rgb_crop = rgb_u8[y0:y1, x0:x1]
                    body_crop = body_f32[y0:y1, x0:x1]
                    t_in, _, _ = self._prepare_tile_tensor(rgb_crop, body_crop, meta["input_dtype"])
                    tensors.append(t_in)
                    rx0, rx1 = _px_span_to_out(x0, x1, w, out_w)
                    spans.append((x0, x1, y1 - y0, x1 - x0, rx0, rx1))

                probs_list = self._run_batch(session, meta, tensors)
                for probs_raw, (x0, x1, th_px, tw_px, rx0, rx1) in zip(probs_list, spans):
                    # Slice off padding at model's native 1/2 output scale
                    p_half = probs_raw[:, : max(1, th_px // 2), : max(1, tw_px // 2)]
                    th_out = ry1 - ry0
                    tw_out = rx1 - rx0
                    p_tile = _resize_probs_5ch(p_half, th_out, tw_out)

                    ramp_left = int(round(ov * scale_x)) if x0 > 0 else 0
                    ramp_right = int(round(ov * scale_x)) if x1 < w else 0
                    wx = _feather_1d(tw_out, ramp_left, ramp_right)  # (tw_out,)
                    w2d = wy[:, None] * wx[None, :]  # (th_out, tw_out)

                    sy0 = ry0 - strip_y0
                    sy1 = ry1 - strip_y0
                    strip_acc[:, sy0:sy1, rx0:rx1] += p_tile * w2d[None, :, :]
                    strip_wgt[sy0:sy1, rx0:rx1] += w2d

            # Flush finalized rows [strip_y0 .. flush_end) straight into global uint8 output!
            flush_end = min(out_h, max(strip_y0, next_y0_out))
            if flush_end > strip_y0:
                n_flush = flush_end - strip_y0
                denom = np.maximum(strip_wgt[:n_flush, :], 1e-6)[None, :, :]
                blended = np.clip(strip_acc[:, :n_flush, :] / denom, 0.0, 1.0)
                out_u8[:, strip_y0:flush_end, :] = np.rint(blended * 255.0).astype(np.uint8)

                rem = strip_h - n_flush
                if rem > 0:
                    strip_acc = strip_acc[:, n_flush:, :].copy()
                    strip_wgt = strip_wgt[n_flush:, :].copy()
                    strip_y0 = flush_end
                    strip_h = rem
                else:
                    strip_acc = np.zeros((NUM_WIRE_FIELD_CHANNELS, 0, out_w), dtype=np.float32)
                    strip_wgt = np.zeros((0, out_w), dtype=np.float32)
                    strip_y0 = flush_end
                    strip_h = 0

        return out_u8


def get_wire_field_predictor(weights_path: Optional[str | Path] = None) -> WireFieldPredictor:
    """Return process-wide lazy singleton `WireFieldPredictor` (or a dedicated instance for custom path)."""
    global _DEFAULT_PREDICTOR
    if weights_path is not None:
        return WireFieldPredictor(weights_path=weights_path)
    if _DEFAULT_PREDICTOR is None:
        _DEFAULT_PREDICTOR = WireFieldPredictor()
    return _DEFAULT_PREDICTOR


# ---------------------------------------------------------------------------
# Stage 3 Drop-In Neural WireCostField Builder
# ---------------------------------------------------------------------------

def _build_comp_body_mask_fallback(
    h: int,
    w: int,
    elements: Optional[Sequence[Any]],
    el_masks: Optional[Sequence[Any]],
) -> np.ndarray:
    """Construct `(H, W)` uint8 `{0, 255}` component interior mask from `el_masks` or `elements`."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if el_masks:
        for m in el_masks:
            if m is None:
                continue
            if hasattr(m, "stamp_value"):
                m.stamp_value(mask, 255)
            elif hasattr(m, "to_dense"):
                mask[m.to_dense() > 0] = 255
            else:
                arr = np.asarray(m)
                if arr.shape[:2] == (h, w):
                    mask[arr > 0] = 255
        return mask

    if elements:
        for el in elements:
            ct = str(getattr(el, "comp_type", "") or "").lower()
            if ct in COMP_BODY_EXCLUDED_TYPES:
                continue
            bbox = getattr(el, "bbox", None)
            if not bbox or len(bbox) != 4:
                continue
            bx, by, bw, bh = (int(round(float(v))) for v in bbox)
            if bw <= 2 or bh <= 2:
                continue
            ix = min(5, max(1, int(round(bw * 0.12))))
            iy = min(5, max(1, int(round(bh * 0.12))))
            x0 = max(0, bx + ix)
            y0 = max(0, by + iy)
            x1 = min(w - 1, bx + bw - ix)
            y1 = min(h - 1, by + bh - iy)
            if x1 > x0 and y1 > y0:
                cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
    return mask


def _extract_blob_priors(
    prob_map: np.ndarray,
    *,
    thr: float,
    stride: int,
    h: int,
    w: int,
    min_radius_px: int,
) -> List[Tuple[float, float, int, int]]:
    """Extract connected-component `(cx_px, cy_px, rx_px, ry_px)` centroids & radii from a lattice map."""
    bin_m = (prob_map > thr).astype(np.uint8)
    if not np.any(bin_m):
        return []
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    out: List[Tuple[float, float, int, int]] = []
    off = 0.5 * (stride - 1)
    for cid in range(1, n_cc):
        cx_l = float(cents[cid][0])
        cy_l = float(cents[cid][1])
        cw_l = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch_l = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx_px = min(float(w - 1), cx_l * stride + off)
        cy_px = min(float(h - 1), cy_l * stride + off)
        rx_px = max(min_radius_px, int(math.ceil(0.5 * cw_l * stride)) + stride)
        ry_px = max(min_radius_px, int(math.ceil(0.5 * ch_l * stride)) + stride)
        out.append((cx_px, cy_px, rx_px, ry_px))
    return out


def build_neural_wire_cost_field(
    bgr: np.ndarray,
    gray: Optional[np.ndarray] = None,
    no_text_bin: Optional[np.ndarray] = None,
    elements: Optional[Sequence[Any]] = None,
    el_masks: Optional[Sequence[Any]] = None,
    *,
    predictor: Optional[WireFieldPredictor] = None,
    probs_u8: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
    stride: Optional[int] = None,
    comp_body_mask: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[Any]] = None,
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    tile_size: int = 640,
    overlap: int = 96,
    batch_size: int = 1,
    nll_scale: float = 2.0,
    bg_prob_thr: float = 0.06,
    diag_prob_thr: float = 0.35,
    junc_thr: float = 0.45,
    cross_thr: float = 0.50,
) -> Any:
    """Build Stage 3's drop-in neural `WireCostField` for `wire_tracer_v2.py`.

    Accepts EITHER a precomputed full-sheet `probs_u8` (`(5, H/s, W/s)` uint8 or float32)
    OR invokes `predictor.predict_full_image(...)` on demand, then maps:
      - `cost_h`, `cost_v`, `cost_d`: smooth `-log(clamp(P, 1e-3, 1.0))` scaled to V2's
        Dijkstra cost units (`1.0` = strong wire, `1.0..8.0` = faint/text-bridged wire,
        `25.0` = narrow white halo, `1e4` = background/blocked, `1e5` = component body).
      - `p_junc`, `p_cross`: neural channels 3 & 4 (optionally fused with YOLO priors),
        strictly disjoint and populating `crossing_zones`, `crossing_priors`, and
        `junction_priors`.
      - Geometry masks (`comp_body_lat`, `blocked_lat`, `diag_zone_lat`, `text_mask_lat`,
        `ink_support`, `ink_px`) aligned to `WireCostField`'s exact contract.
    """
    from backend.vector_decomp.wire_schema import (
        WireCostField,
        _BODY_COST,
        _HALO_COST,
        _INF_COST,
        _OCR_BRIDGE_COST,
        _block_max_2d,
        _build_diag_zone_mask,
        _build_text_box_mask,
        _fill_small_pinholes,
        _normalize_xyc_list,
        build_analytical_wire_cost_field,
        compute_lattice_stride,
        px_to_lat,
    )

    h, w = bgr.shape[:2]
    lat_stride = int(stride) if (stride is not None and int(stride) >= 2) else compute_lattice_stride(stroke_w)
    lh = (h + lat_stride - 1) // lat_stride
    lw = (w + lat_stride - 1) // lat_stride

    comp_elements = [el for el in (elements or ()) if str(getattr(el, "comp_type", "") or "").lower() != "gnd"]

    # 1. Component body mask (uint8 {0, 255})
    if comp_body_mask is not None and comp_body_mask.shape[:2] == (h, w):
        cb_u8 = np.where(comp_body_mask > 0, 255, 0).astype(np.uint8)
    else:
        cb_u8 = _build_comp_body_mask_fallback(h, w, comp_elements, el_masks)
    comp_body_px = cb_u8 > 0
    comp_body_lat = _block_max_2d(comp_body_px, lat_stride)

    # 2. Obtain neural 5-channel probabilities at lattice resolution (5, lh, lw) float32 in [0, 1]
    if probs_u8 is None:
        pred = predictor if predictor is not None else get_wire_field_predictor()
        probs_u8 = pred.predict_full_image(
            bgr,
            cb_u8,
            tile_size=tile_size,
            overlap=overlap,
            batch_size=batch_size,
            out_stride=lat_stride,
        )

    probs_arr = np.asarray(probs_u8)
    if probs_arr.ndim != 3 or probs_arr.shape[0] != NUM_WIRE_FIELD_CHANNELS:
        raise ValueError(f"Expected probs_u8 shape (5, H, W), got {probs_arr.shape}")
    if probs_arr.dtype == np.uint8:
        probs_f32 = probs_arr.astype(np.float32) * (1.0 / 255.0)
    else:
        probs_f32 = np.clip(probs_arr.astype(np.float32, copy=False), 0.0, 1.0)
    probs_lat = _resize_probs_5ch(probs_f32, lh, lw)

    p_h = np.clip(probs_lat[0], 0.0, 1.0)
    p_v = np.clip(probs_lat[1], 0.0, 1.0)
    p_d = np.clip(probs_lat[2], 0.0, 1.0)
    p_junc_nn = np.clip(probs_lat[3].copy(), 0.0, 1.0)
    p_cross_nn = np.clip(probs_lat[4].copy(), 0.0, 1.0)
    p_wire_max = np.maximum(np.maximum(p_h, p_v), p_d)

    def _prob_to_cost(p: np.ndarray, thr: float) -> np.ndarray:
        c = np.full(p.shape, _INF_COST, dtype=np.float32)
        active = p >= thr
        if np.any(active):
            nll = -np.log(np.clip(p[active], 1e-3, 1.0))
            c[active] = (1.0 + float(nll_scale) * nll).astype(np.float32)
        return c

    # 3. Hybrid Neural + Sub-Pixel Analytical Fusion (when `no_text_bin` is supplied):
    #    - Sub-pixel analytical base provides exact pixel-level white-space seam barriers
    #      (`seam_h_cost`, `seam_v_cost`), crisp 4-arm bare crossing insulation, thick-DPI
    #      ink continuity, and pin-rim/diagonal lead entry.
    #    - Neural `wire_field.onnx` upgrades it semantically: bridges wires straight through
    #      OCR text boxes, photocopy fades, and blurry scans; boosts confident T/dot junctions;
    #      insulates blurry bare crossings; and suppresses non-wire text/dashed artifacts.
    if no_text_bin is not None and no_text_bin.shape[:2] == (h, w):
        cf_base = build_analytical_wire_cost_field(
            no_text_bin,
            stroke_w=stroke_w,
            comp_elements=comp_elements,
            comp_body_mask=cb_u8,
            gray=gray,
            bgr=bgr,
            ocr_tokens=ocr_tokens,
            yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings,
            core_bar_mask=core_bar_mask,
            dotted_mask=dotted_mask,
        )
        lat_stride = cf_base.stride
        lh, lw = cf_base.shape
        if probs_lat.shape[1:] != (lh, lw):
            probs_lat = _resize_probs_5ch(probs_f32, lh, lw)
            p_h = np.clip(probs_lat[0], 0.0, 1.0)
            p_v = np.clip(probs_lat[1], 0.0, 1.0)
            p_d = np.clip(probs_lat[2], 0.0, 1.0)
            p_junc_nn = np.clip(probs_lat[3].copy(), 0.0, 1.0)
            p_cross_nn = np.clip(probs_lat[4].copy(), 0.0, 1.0)
            p_wire_max = np.maximum(np.maximum(p_h, p_v), p_d)
        cost_h = cf_base.cost_h.copy()
        cost_v = cf_base.cost_v.copy()
        cost_d = cf_base.cost_d.copy()
        p_junc = cf_base.p_junc.copy()
        p_cross = cf_base.p_cross.copy()
        ink_support = cf_base.ink_support.copy()
        blocked_lat = cf_base.blocked_lat if cf_base.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
        text_mask_lat = cf_base.text_mask_lat
        cb_lat = cf_base.comp_body_lat
        seam_h = cf_base.seam_h_cost.copy() if cf_base.seam_h_cost is not None else None
        seam_v = cf_base.seam_v_cost.copy() if cf_base.seam_v_cost is not None else None

        # 3a. Fuse crossings & junctions: preserve confirmed analytical 4-arm bare crossings
        #     unless neural sees an overwhelming solid dot (>= 0.88 with p_cross_nn <= 0.15),
        #     add confident neural bare crossings where analytical didn't see a dot junction,
        #     and boost confident neural T/dot junctions outside bare crossings.
        nn_strong_junc = (p_junc_nn >= 0.72) & (~cb_lat) & (~blocked_lat)
        nn_strong_cross = (p_cross_nn >= 0.65) & (p_junc_nn <= 0.30) & (p_junc < 0.85) & (~cb_lat) & (~blocked_lat)
        p_junc[nn_strong_junc & (p_cross <= 0.5)] = np.maximum(
            p_junc[nn_strong_junc & (p_cross <= 0.5)],
            p_junc_nn[nn_strong_junc & (p_cross <= 0.5)],
        )
        override_cross = (p_junc_nn >= 0.88) & (p_cross_nn <= 0.15) & (p_cross > 0.5)
        if np.any(override_cross):
            p_cross[override_cross] = 0.0
            p_junc[override_cross] = np.maximum(p_junc[override_cross], p_junc_nn[override_cross])
        if np.any(nn_strong_cross):
            p_cross[nn_strong_cross] = np.maximum(p_cross[nn_strong_cross], p_cross_nn[nn_strong_cross])
            p_junc[nn_strong_cross & (p_junc < 0.90)] = 0.0

        is_cross_lat = (p_cross > 0.5) & (p_junc <= 0.5)
        free_lat = (~cb_lat) & (~blocked_lat)

        # 3b. Directional neural bridging through fades, blurry scans & OCR text boxes:
        #     Where wire_field.onnx confidently predicts wire_H / wire_V / wire_diag (`>= 0.45`),
        #     lower directional traversal cost and open the matching directional seam barrier
        #     so wires flow continuously through text and photocopy dropouts without ever
        #     shorting parallel rails or bare crossings.
        nn_cost_h = _prob_to_cost(p_h, 0.35)
        nn_cost_v = _prob_to_cost(p_v, 0.35)
        nn_h_conf = free_lat & (p_h >= 0.45)
        nn_v_conf = free_lat & (p_v >= 0.45)
        if np.any(nn_h_conf):
            cost_h[nn_h_conf] = np.minimum(cost_h[nn_h_conf], nn_cost_h[nn_h_conf])
            ink_support[nn_h_conf] = np.maximum(ink_support[nn_h_conf], np.clip(p_h[nn_h_conf] / 0.60, 0.0, 1.0))
        if np.any(nn_v_conf):
            cost_v[nn_v_conf] = np.minimum(cost_v[nn_v_conf], nn_cost_v[nn_v_conf])
            ink_support[nn_v_conf] = np.maximum(ink_support[nn_v_conf], np.clip(p_v[nn_v_conf] / 0.60, 0.0, 1.0))

        # Open directional seams ONLY along a confirmed continuous neural wire (never across crossings!)
        if seam_h is not None and seam_h.shape == (lh, lw - 1):
            both_h = nn_h_conf[:, :-1] & nn_h_conf[:, 1:] & (~is_cross_lat[:, :-1]) & (~is_cross_lat[:, 1:]) & (p_h[:, :-1] >= 0.52) & (p_h[:, 1:] >= 0.52)
            if np.any(both_h):
                sh_nn = 0.5 * (nn_cost_h[:, :-1][both_h] + nn_cost_h[:, 1:][both_h])
                seam_h[both_h] = np.minimum(seam_h[both_h], sh_nn)
        if seam_v is not None and seam_v.shape == (lh - 1, lw):
            both_v = nn_v_conf[:-1, :] & nn_v_conf[1:, :] & (~is_cross_lat[:-1, :]) & (~is_cross_lat[1:, :]) & (p_v[:-1, :] >= 0.52) & (p_v[1:, :] >= 0.52)
            if np.any(both_v):
                sv_nn = 0.5 * (nn_cost_v[:-1, :][both_v] + nn_cost_v[1:, :][both_v])
                seam_v[both_v] = np.minimum(seam_v[both_v], sv_nn)

        # Seamless 90-deg corner handoff where neural bridged a text/fade corner outside crossings
        k3 = np.ones((3, 3), dtype=np.uint8)
        h_nb = cv2.dilate(nn_h_conf.astype(np.uint8), k3) > 0
        v_nb = cv2.dilate(nn_v_conf.astype(np.uint8), k3) > 0
        nn_corner = free_lat & (~is_cross_lat) & (p_cross <= 0.30) & (p_cross_nn <= 0.25) & (p_wire_max >= 0.45) & (h_nb & v_nb)
        if np.any(nn_corner):
            c_c = _prob_to_cost(p_wire_max, 0.35)
            cost_h[nn_corner] = np.minimum(cost_h[nn_corner], c_c[nn_corner])
            cost_v[nn_corner] = np.minimum(cost_v[nn_corner], c_c[nn_corner])

        # Neural diagonal leads (outside crossing & text zones)
        nn_d_conf = free_lat & (~is_cross_lat) & (~text_mask_lat) & (p_d >= diag_prob_thr)
        if np.any(nn_d_conf):
            nn_cost_d = _prob_to_cost(p_d, diag_prob_thr)
            cost_d[nn_d_conf] = np.minimum(cost_d[nn_d_conf], nn_cost_d[nn_d_conf])
            ink_support[nn_d_conf] = np.maximum(ink_support[nn_d_conf], np.clip(p_d[nn_d_conf] / 0.60, 0.0, 1.0))

        # 3c. Suppress false OCR-box bridges where neural wire_field is strongly confident
        #     there is NO wire underneath the text (`p_wire_max < 0.03`, outside actual ink):
        #     penalize empty text cells from 9.0 -> 22.0 so Dijkstra strongly prefers true
        #     neural wire paths over jumping across white inter-character text space!
        no_wire_txt = free_lat & text_mask_lat & (p_wire_max < 0.03) & (cf_base.ink_support < 0.25)
        if np.any(no_wire_txt):
            cost_h[no_wire_txt] = np.maximum(cost_h[no_wire_txt], np.float32(22.0))
            cost_v[no_wire_txt] = np.maximum(cost_v[no_wire_txt], np.float32(22.0))

        # Blend neural wire continuity into pixel-level `ink_px` ONLY where neural is confident
        # (so `_verify_candidate_path` verifies neural-bridged fade/text segments cleanly while
        # keeping analytical crispness everywhere else!)
        ink_px = cf_base.ink_px.copy() if cf_base.ink_px is not None else np.zeros((h, w), dtype=np.float32)
        nn_hi_lat = np.where(free_lat & (p_wire_max >= 0.50), np.clip(p_wire_max / 0.65, 0.0, 1.0), 0.0).astype(np.float32)
        if np.any(nn_hi_lat > 0.0):
            nn_hi_px = cv2.resize(nn_hi_lat, (w, h), interpolation=cv2.INTER_LINEAR)
            if cf_base.blocked_px is not None:
                nn_hi_px[cf_base.blocked_px] = 0.0
            nn_hi_px[comp_body_px] = 0.0
            ink_px = np.maximum(ink_px, nn_hi_px)

        # Merge any newly discovered neural-only crossing zones into crossing_zones / priors
        crossing_zones = list(cf_base.crossing_zones)
        crossing_priors = list(cf_base.crossing_priors)
        junction_priors = list(cf_base.junction_priors)
        if np.any(nn_strong_cross):
            nn_c_blobs = _extract_blob_priors(
                np.where(nn_strong_cross, p_cross_nn, 0.0),
                thr=0.65,
                stride=lat_stride,
                h=h,
                w=w,
                min_radius_px=max(4, lat_stride + 2),
            )
            for cx, cy, rx, ry in nn_c_blobs:
                if not any(math.hypot(cx - ox, cy - oy) <= max(10.0, stroke_w * 3.5) for ox, oy, _ in crossing_priors):
                    crossing_zones.append((int(round(cx)), int(round(cy)), int(rx), int(ry)))
                    crossing_priors.append((float(cx), float(cy), "neural_crossing"))

        return WireCostField(
            cost_h=cost_h,
            cost_v=cost_v,
            cost_d=cost_d,
            p_junc=p_junc,
            p_cross=p_cross,
            ink_support=ink_support,
            text_mask_lat=text_mask_lat,
            comp_body_lat=cb_lat,
            origin_hw=(h, w),
            stride=lat_stride,
            blocked_lat=blocked_lat,
            seam_h_cost=seam_h,
            seam_v_cost=seam_v,
            diag_zone_lat=cf_base.diag_zone_lat,
            crossing_zones=crossing_zones,
            junction_priors=junction_priors,
            crossing_priors=crossing_priors,
            solid_bin=cf_base.solid_bin,
            ink_px=ink_px,
            raw_dark_px=cf_base.raw_dark_px,
            text_box_px=cf_base.text_box_px,
            blocked_px=cf_base.blocked_px,
        )

    # Pure-neural path (when `no_text_bin` is not supplied, e.g. standalone neural unit tests)
    p_junc = p_junc_nn.copy()
    p_cross = p_cross_nn.copy()

    # 3. Blocked pixels (dotted outlines + magnetic core bars) & OCR boxes
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    # A lattice cell is blocked if it carries blocked ink and does NOT carry strong neural wire
    blocked_lat = _block_max_2d(blocked_px, lat_stride) & (p_wire_max < 0.65)

    text_box_px = _build_text_box_mask(h, w, ocr_tokens)
    text_mask_lat = _block_max_2d(text_box_px, lat_stride)

    # 4. Fuse optional YOLO junction / crossing priors with neural channels 3 & 4
    y_juncs = _normalize_xyc_list(yolo_junctions)
    y_cross = _normalize_xyc_list(yolo_crossings)
    j_rad = max(int(round(stroke_w * 1.5)), lat_stride + 1)
    c_rad = max(int(round(stroke_w * 1.6)) + lat_stride, lat_stride + 2, 4)

    for fx, fy, conf in y_juncs:
        if conf < 0.45:
            continue
        ix, iy = int(round(fx)), int(round(fy))
        if not (0 <= ix < w and 0 <= iy < h) or comp_body_px[iy, ix]:
            continue
        r0, c0 = px_to_lat(ix - j_rad, iy - j_rad, lat_stride, lh, lw)
        r1, c1 = px_to_lat(ix + j_rad, iy + j_rad, lat_stride, lh, lw)
        p_junc[r0 : r1 + 1, c0 : c1 + 1] = np.maximum(p_junc[r0 : r1 + 1, c0 : c1 + 1], float(min(1.0, conf)))

    for fx, fy, conf in y_cross:
        if conf < 0.45:
            continue
        ix, iy = int(round(fx)), int(round(fy))
        if not (0 <= ix < w and 0 <= iy < h) or comp_body_px[iy, ix]:
            continue
        r0, c0 = px_to_lat(ix - c_rad, iy - c_rad, lat_stride, lh, lw)
        r1, c1 = px_to_lat(ix + c_rad, iy + c_rad, lat_stride, lh, lw)
        # Do not stamp a YOLO crossing over a strong neural junction dot
        sub_j = p_junc[r0 : r1 + 1, c0 : c1 + 1]
        sub_c = p_cross[r0 : r1 + 1, c0 : c1 + 1]
        upd = sub_j < 0.75
        sub_c[upd] = np.maximum(sub_c[upd], float(min(1.0, conf)))

    # Enforce strict junction vs crossing disjointness on cells where both exceed threshold
    both_hi = (p_junc > junc_thr) & (p_cross > cross_thr)
    if np.any(both_hi):
        j_wins = both_hi & (p_junc >= p_cross)
        c_wins = both_hi & (p_cross > p_junc)
        p_cross[j_wins] = 0.0
        p_junc[c_wins] = 0.0
    p_junc[comp_body_lat | blocked_lat] = 0.0
    p_cross[comp_body_lat | blocked_lat] = 0.0

    # Extract crossing_zones, crossing_priors, and junction_priors from neural/fused maps
    cross_blobs = _extract_blob_priors(
        np.where(p_junc <= junc_thr, p_cross, 0.0),
        thr=cross_thr,
        stride=lat_stride,
        h=h,
        w=w,
        min_radius_px=max(4, lat_stride + 2),
    )
    crossing_zones = [
        (int(round(cx)), int(round(cy)), int(rx), int(ry)) for cx, cy, rx, ry in cross_blobs
    ]
    crossing_priors = [
        (float(cx), float(cy), "neural_crossing") for cx, cy, _, _ in cross_blobs
    ]
    junc_blobs = _extract_blob_priors(
        p_junc,
        thr=junc_thr,
        stride=lat_stride,
        h=h,
        w=w,
        min_radius_px=max(3, lat_stride + 1),
    )
    junction_priors = [
        (float(jx), float(jy), 4, "neural_junction") for jx, jy, _, _ in junc_blobs
    ]

    # 5. Pure-neural traversal costs + 90-deg corner bridging
    cost_h = _prob_to_cost(p_h, bg_prob_thr)
    cost_v = _prob_to_cost(p_v, bg_prob_thr)
    cost_d = np.full((lh, lw), _INF_COST, dtype=np.float32)

    is_cross_lat = (p_cross > cross_thr) & (p_junc <= junc_thr)
    k3 = np.ones((3, 3), dtype=np.uint8)
    has_h_nb = cv2.dilate((p_h >= 0.22).astype(np.uint8), k3) > 0
    has_v_nb = cv2.dilate((p_v >= 0.22).astype(np.uint8), k3) > 0
    corner_or_junc = (~is_cross_lat) & (p_cross <= 0.35) & (p_wire_max >= bg_prob_thr) & (
        (p_junc > junc_thr) | (has_h_nb & has_v_nb)
    )
    if np.any(corner_or_junc):
        p_bridge = cv2.dilate(p_wire_max, k3)
        p_corner_eff = np.maximum(p_wire_max, 0.85 * p_bridge)
        j_cost = _prob_to_cost(p_corner_eff, bg_prob_thr)
        cost_h[corner_or_junc] = np.minimum(cost_h[corner_or_junc], j_cost[corner_or_junc])
        cost_v[corner_or_junc] = np.minimum(cost_v[corner_or_junc], j_cost[corner_or_junc])

    ocr_bridge = text_mask_lat & (p_wire_max < 0.45) & (~comp_body_lat) & (~blocked_lat)
    cost_h[ocr_bridge] = np.minimum(cost_h[ocr_bridge], _OCR_BRIDGE_COST)
    cost_v[ocr_bridge] = np.minimum(cost_v[ocr_bridge], _OCR_BRIDGE_COST)

    halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(lat_stride)))))
    has_wire_lat = (p_wire_max >= 0.25).astype(np.uint8)
    k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
    halo_lat = (
        (cv2.dilate(has_wire_lat, k_halo) > 0)
        & (p_wire_max < bg_prob_thr)
        & (~text_mask_lat)
        & (~comp_body_lat)
        & (~blocked_lat)
    )
    cost_h[halo_lat] = np.minimum(cost_h[halo_lat], _HALO_COST)
    cost_v[halo_lat] = np.minimum(cost_v[halo_lat], _HALO_COST)

    if crossing_zones:
        armpit_pad = max(8, int(round(4.0 * stroke_w)))
        for cx_z, cy_z, rx_z, ry_z in crossing_zones:
            r0, c0 = px_to_lat(cx_z - rx_z - armpit_pad, cy_z - ry_z - armpit_pad, lat_stride, lh, lw)
            r1, c1 = px_to_lat(cx_z + rx_z + armpit_pad, cy_z + ry_z + armpit_pad, lat_stride, lh, lw)
            sub_halo = (p_wire_max[r0 : r1 + 1, c0 : c1 + 1] < 0.20) & (~text_mask_lat[r0 : r1 + 1, c0 : c1 + 1])
            cost_h[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST
            cost_v[r0 : r1 + 1, c0 : c1 + 1][sub_halo] = _INF_COST

    diag_zone_lat = _build_diag_zone_mask(h, w, comp_elements, lat_stride, lh, lw)
    diag_ok = (~comp_body_lat) & (~blocked_lat) & (~text_mask_lat) & (p_cross <= cross_thr)
    diag_active = diag_ok & ((p_d >= diag_prob_thr) | (diag_zone_lat & (p_wire_max >= 0.65)))
    if np.any(diag_active):
        p_d_eff = np.where(p_d >= diag_prob_thr, p_d, p_wire_max)
        nll_d = -np.log(np.clip(p_d_eff[diag_active], 1e-3, 1.0))
        cost_d[diag_active] = (1.0 + float(nll_scale) * nll_d).astype(np.float32)

    ink_support = np.clip(p_wire_max / 0.55, 0.0, 1.0).astype(np.float32)
    ink_support[blocked_lat] = 0.0
    ink_support[comp_body_lat] = 0.0

    cost_h[blocked_lat] = _INF_COST
    cost_v[blocked_lat] = _INF_COST
    cost_d[blocked_lat] = _INF_COST

    cost_h[comp_body_lat] = _BODY_COST
    cost_v[comp_body_lat] = _BODY_COST
    cost_d[comp_body_lat] = _BODY_COST

    neural_px = cv2.resize(ink_support, (w, h), interpolation=cv2.INTER_LINEAR)
    solid_bin_out = np.where(neural_px >= 0.45, 255, 0).astype(np.uint8)
    neural_px[comp_body_px | blocked_px] = 0.0

    raw_dark_px: Optional[np.ndarray] = None
    if gray is not None and gray.shape[:2] == (h, w):
        g_sub = gray[:: max(1, h // 256), :: max(1, w // 256)]
        bg_lum = float(np.clip(np.percentile(g_sub, 85), 180.0, 255.0))
        ink_lum = float(np.clip(np.percentile(g_sub, 2), 0.0, min(110.0, bg_lum - 60.0)))
        denom = max(40.0, bg_lum - ink_lum)
        raw_dark_px = np.clip((bg_lum - gray.astype(np.float32)) / denom, 0.0, 1.0)
        raw_dark_px[blocked_px] = 0.0

    return WireCostField(
        cost_h=cost_h,
        cost_v=cost_v,
        cost_d=cost_d,
        p_junc=p_junc,
        p_cross=p_cross,
        ink_support=ink_support,
        text_mask_lat=text_mask_lat,
        comp_body_lat=comp_body_lat,
        origin_hw=(h, w),
        stride=lat_stride,
        blocked_lat=blocked_lat,
        seam_h_cost=None,
        seam_v_cost=None,
        diag_zone_lat=diag_zone_lat,
        crossing_zones=crossing_zones,
        junction_priors=junction_priors,
        crossing_priors=crossing_priors,
        solid_bin=solid_bin_out,
        ink_px=neural_px,
        raw_dark_px=raw_dark_px,
        text_box_px=text_box_px,
        blocked_px=blocked_px,
    )


__all__ = [
    "COMP_BODY_EXCLUDED_TYPES",
    "DEFAULT_WIRE_FIELD_WEIGHTS",
    "NUM_WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_WEIGHTS_ENV",
    "WireFieldPredictor",
    "build_neural_wire_cost_field",
    "clear_wire_field_cache",
    "get_wire_field_predictor",
    "is_wire_field_available",
    "reset_wire_field_cache",
    "resolve_wire_field_weights_path",
]
