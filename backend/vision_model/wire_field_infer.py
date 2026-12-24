"""
Zero-PyTorch ONNX Runtime inference, session caching, tiled 6-channel streaming,
and Phase 3A neural outline extraction for Stage 3 `wire_field.onnx`.

Dependencies: Python stdlib + numpy + cv2 + onnxruntime (NO PyTorch!).
Safe to import and execute inside the lean serving runtime `.venv`.

Public symbols are re-exported from `backend.vision_model.wire_field` for
100% backward compatibility with callers and test monkeypatches.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime .venv always includes onnxruntime
    ort = None  # type: ignore[assignment]


WIRE_FIELD_CHANNELS_5CH: Tuple[str, ...] = (
    "wire_H",
    "wire_V",
    "wire_diag",
    "junction",
    "crossing",
)
WIRE_FIELD_CHANNELS: Tuple[str, ...] = (
    "wire_H",
    "wire_V",
    "wire_diag",
    "junction",
    "crossing",
    "non_wire_outline",
)
NUM_WIRE_FIELD_CHANNELS: int = len(WIRE_FIELD_CHANNELS)
SUPPORTED_WIRE_FIELD_CHANNELS: Tuple[int, ...] = (5, 6)

DEFAULT_WIRE_FIELD_WEIGHTS: Path = (
    Path(__file__).resolve().parent / "weights" / "wire_field.onnx"
)
WIRE_FIELD_WEIGHTS_ENV: str = "RETROSCHEM_WIRE_FIELD_WEIGHTS"
NEURAL_OUTLINES_ENV: str = "RETROSCHEM_NEURAL_OUTLINES"

# Component types excluded from `comp_body_mask` (strictly matching `training/datagen/synth/synth_circuits.py` & Stage 1)
COMP_BODY_EXCLUDED_TYPES: frozenset[str] = frozenset(
    {"gnd", "junction", "crossing", "ext_port", "ic_pin", "cap_plus"}
)

# Process-wide lazy caches (thread-safe for tiled_layered worker pools)
_SESSION_LOCK = threading.RLock()
_SESSION_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}
_DEFAULT_PREDICTOR: Optional["WireFieldPredictor"] = None


def _wf_callable(name: str, fallback: Any) -> Any:
    """Resolve `name` through `backend.vision_model.wire_field` if loaded so test monkeypatches propagate."""
    wf_mod = sys.modules.get("backend.vision_model.wire_field")
    if wf_mod is not None:
        return getattr(wf_mod, name, fallback)
    return fallback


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


def get_neural_outlines_mode() -> str:
    """Return normalized `RETROSCHEM_NEURAL_OUTLINES` mode (`auto` | `on` | `off`)."""
    raw = os.environ.get(NEURAL_OUTLINES_ENV, "auto").strip().lower()
    if raw in ("off", "0", "false", "none"):
        return "off"
    if raw in ("on", "1", "true", "force"):
        return "on"
    return "auto"


def is_neural_outlines_enabled(predictor: Optional["WireFieldPredictor"] = None) -> bool:
    """Return True iff 6-channel neural outline runtime mode is active.

    Requires:
      - `RETROSCHEM_WIRE_FIELD` not disabled (`off`/`0`/`false`/`none`)
      - `RETROSCHEM_NEURAL_OUTLINES` not disabled (`off`/`0`/`false`/`none`)
      - Available `WireFieldPredictor` with `has_outline_channel` (`out_channels >= 6`).
    """
    wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()
    if wf_mode in ("off", "0", "false", "none"):
        return False
    if get_neural_outlines_mode() == "off":
        return False
    get_pred = _wf_callable("get_wire_field_predictor", get_wire_field_predictor)
    pred = predictor if predictor is not None else get_pred()
    return bool(pred.is_available() and pred.has_outline_channel)


def _get_or_create_session(weights_path: Path) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Lazily load and cache an `onnxruntime.InferenceSession` on CPUExecutionProvider."""
    if ort is None:
        return None
    resolved = weights_path.resolve()
    if not resolved.is_file():
        return None
    key = str(resolved)
    with _SESSION_LOCK:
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

        out_shape = out.shape
        out_channels: Optional[int] = None
        if len(out_shape) >= 2 and isinstance(out_shape[1], (int, np.integer)) and int(out_shape[1]) > 0:
            out_channels = int(out_shape[1])

        meta = {
            "input_name": inp.name,
            "output_name": out.name,
            "input_dtype": input_dtype,
            "supports_dynamic_batch": supports_dynamic_batch,
            "out_channels": out_channels,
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
    with _SESSION_LOCK:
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


def _resize_probs(probs: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Resize `(C, H, W)` float32 probabilities cleanly to `(C, out_h, out_w)` for `C in (5, 6)`."""
    if probs.shape[1] == out_h and probs.shape[2] == out_w:
        return probs
    interp = cv2.INTER_AREA if (out_h < probs.shape[1] or out_w < probs.shape[2]) else cv2.INTER_LINEAR
    out = np.empty((probs.shape[0], out_h, out_w), dtype=np.float32)
    for c in range(probs.shape[0]):
        out[c] = cv2.resize(probs[c], (out_w, out_h), interpolation=interp)
    return out


# Backward-compatible alias
_resize_probs_5ch = _resize_probs


def rot90_wire_field_probs(probs: np.ndarray, k: int = 1) -> np.ndarray:
    """Rotate `(C, H, W)` wire-field probabilities by `k * 90°` CCW (`C in (5, 6)`).

    On odd 90° rotations (`k % 2 == 1`), channel 0 (`wire_H`) and channel 1 (`wire_V`)
    swap cleanly while channels 2..C-1 (`wire_diag`, `junction`, `crossing`, and
    6-ch `non_wire_outline`) stay channel-invariant!
    """
    k_mod = int(k) % 4
    if k_mod == 0:
        return np.ascontiguousarray(probs)
    rot = np.rot90(probs, k=k_mod, axes=(1, 2))
    if k_mod % 2 == 1 and rot.shape[0] >= 2:
        out = np.empty_like(rot)
        out[0] = rot[1]
        out[1] = rot[0]
        if rot.shape[0] > 2:
            out[2:] = rot[2:]
        return np.ascontiguousarray(out)
    return np.ascontiguousarray(rot)


def _px_span_to_out(p0: int, p1: int, total_px: int, total_out: int) -> Tuple[int, int]:
    """Map an input pixel span `[p0, p1)` onto clamped output lattice rows/cols `[o0, o1)`."""
    o0 = int(round(p0 * (float(total_out) / float(total_px))))
    o1 = int(round(p1 * (float(total_out) / float(total_px))))
    o0 = max(0, min(total_out - 1, o0))
    o1 = max(o0 + 1, min(total_out, o1))
    return o0, o1


def _resize_rolling_strip(
    strip_y0: int,
    strip_h: int,
    strip_acc: Optional[np.ndarray],
    strip_wgt: np.ndarray,
    ry0: int,
    ry1: int,
    n_ch: Optional[int],
    out_w: int,
) -> Tuple[int, int, Optional[np.ndarray], np.ndarray]:
    """Grow/shift the rolling row-strip accumulator to cover `[min(strip_y0, ry0) .. ry1)`."""
    new_y0 = ry0 if strip_h == 0 else min(strip_y0, ry0)
    new_h = max(1, ry1 - new_y0)
    if strip_h == 0:
        next_wgt = np.zeros((new_h, out_w), dtype=np.float32)
        next_acc = np.zeros((n_ch, new_h, out_w), dtype=np.float32) if n_ch is not None else None
        return new_y0, new_h, next_acc, next_wgt
    if new_y0 == strip_y0 and new_h <= strip_h:
        return strip_y0, strip_h, strip_acc, strip_wgt

    assert n_ch is not None and strip_acc is not None
    next_acc = np.zeros((n_ch, new_h, out_w), dtype=np.float32)
    next_wgt = np.zeros((new_h, out_w), dtype=np.float32)
    copy_y0 = max(strip_y0, new_y0)
    copy_y1 = min(strip_y0 + strip_h, new_y0 + new_h)
    if copy_y1 > copy_y0:
        next_acc[:, copy_y0 - new_y0 : copy_y1 - new_y0, :] = strip_acc[
            :, copy_y0 - strip_y0 : copy_y1 - strip_y0, :
        ]
        next_wgt[copy_y0 - new_y0 : copy_y1 - new_y0, :] = strip_wgt[
            copy_y0 - strip_y0 : copy_y1 - strip_y0, :
        ]
    return new_y0, new_h, next_acc, next_wgt


def _flush_rolling_strip(
    out_u8: np.ndarray,
    strip_y0: int,
    strip_h: int,
    strip_acc: np.ndarray,
    strip_wgt: np.ndarray,
    flush_end: int,
    n_ch: int,
    out_w: int,
) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Quantize finalized rows `[strip_y0 .. flush_end)` into `out_u8` and compact the strip."""
    n_flush = flush_end - strip_y0
    denom = np.maximum(strip_wgt[:n_flush, :], 1e-6)[None, :, :]
    blended = np.clip(strip_acc[:, :n_flush, :] / denom, 0.0, 1.0)
    out_u8[:, strip_y0:flush_end, :] = np.rint(blended * 255.0).astype(np.uint8)

    rem = strip_h - n_flush
    if rem > 0:
        return (
            flush_end,
            rem,
            strip_acc[:, n_flush:, :].copy(),
            strip_wgt[n_flush:, :].copy(),
        )
    return (
        flush_end,
        0,
        np.zeros((n_ch, 0, out_w), dtype=np.float32),
        np.zeros((0, out_w), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# WireFieldPredictor (Lazy Singleton + Feathered Full-Sheet Streaming)
# ---------------------------------------------------------------------------

class WireFieldPredictor:
    """Zero-PyTorch ONNX Runtime predictor for dense 5- or 6-channel schematic wire fields."""

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        *,
        session: Optional[Any] = None,
        input_name: Optional[str] = None,
        output_name: Optional[str] = None,
        input_dtype: Optional[np.dtype] = None,
        supports_dynamic_batch: Optional[bool] = None,
        out_channels: Optional[int] = None,
    ) -> None:
        self._explicit_weights = Path(weights_path) if weights_path is not None else None
        self._injected_session = session
        self._injected_meta: Optional[Dict[str, Any]] = None
        if session is not None:
            self._injected_meta = self._build_injected_meta(
                session,
                input_name=input_name,
                output_name=output_name,
                input_dtype=input_dtype,
                supports_dynamic_batch=supports_dynamic_batch,
                out_channels=out_channels,
            )

    @staticmethod
    def _build_injected_meta(
        session: Any,
        *,
        input_name: Optional[str],
        output_name: Optional[str],
        input_dtype: Optional[np.dtype],
        supports_dynamic_batch: Optional[bool],
        out_channels: Optional[int],
    ) -> Dict[str, Any]:
        in_name = input_name
        out_name = output_name
        in_dtype = input_dtype or np.float32
        dyn_b = supports_dynamic_batch
        oc_det: Optional[int] = int(out_channels) if out_channels is not None else None
        if in_name is None and hasattr(session, "get_inputs"):
            inps = session.get_inputs()
            if inps:
                in_name = inps[0].name
                if input_dtype is None and hasattr(inps[0], "type"):
                    in_dtype = np.float16 if "float16" in str(inps[0].type) else np.float32
                if dyn_b is None and hasattr(inps[0], "shape") and len(inps[0].shape) == 4:
                    bdim = inps[0].shape[0]
                    dyn_b = bdim is None or isinstance(bdim, str) or (isinstance(bdim, int) and bdim <= 0)
        if hasattr(session, "get_outputs"):
            outs = session.get_outputs()
            if outs:
                if out_name is None:
                    out_name = outs[0].name
                if oc_det is None and hasattr(outs[0], "shape") and len(outs[0].shape) >= 2:
                    cdim = outs[0].shape[1]
                    if isinstance(cdim, (int, np.integer)) and int(cdim) > 0:
                        oc_det = int(cdim)
        if oc_det is None:
            sess_oc = getattr(session, "out_channels", None)
            if isinstance(sess_oc, (int, np.integer)) and int(sess_oc) > 0:
                oc_det = int(sess_oc)
        return {
            "input_name": in_name or "input",
            "output_name": out_name or "logits",
            "input_dtype": in_dtype,
            "supports_dynamic_batch": bool(dyn_b) if dyn_b is not None else False,
            "out_channels": oc_det,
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

    @property
    def out_channels(self) -> int:
        """Number of ONNX output channels (`5` legacy, `6` with `non_wire_outline`, `0` if unavailable)."""
        if not self.is_available():
            return 0
        session, meta = self._get_session_and_meta()
        oc = meta.get("out_channels")
        if isinstance(oc, (int, np.integer)) and int(oc) > 0:
            return int(oc)
        probe = np.zeros((1, 4, 32, 32), dtype=meta["input_dtype"])
        probs = self._run_batch(session, meta, [probe])[0]
        oc_i = int(probs.shape[0])
        meta["out_channels"] = oc_i
        return oc_i

    @property
    def has_outline_channel(self) -> bool:
        """Return True iff the loaded ONNX model outputs channel 5 (`non_wire_outline`)."""
        return self.out_channels >= 6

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
        """Predict `C`-channel wire-field probabilities `(C, H//2, W//2)` float32 (`C in (5, 6)`)."""
        session, meta = self._get_session_and_meta()
        rgb_u8 = _to_rgb_u8(bgr)
        h, w = rgb_u8.shape[:2]
        body_f32 = _normalize_body_mask_f32(comp_body_mask, h, w)
        x, _, _ = self._prepare_tile_tensor(rgb_u8, body_f32, meta["input_dtype"])
        probs = self._run_batch(session, meta, [x])[0]
        if probs.ndim != 3 or probs.shape[0] not in SUPPORTED_WIRE_FIELD_CHANNELS:
            raise ValueError(
                f"Unsupported WireField output shape {probs.shape}; expected C in {SUPPORTED_WIRE_FIELD_CHANNELS}"
            )
        if meta.get("out_channels") is None:
            meta["out_channels"] = int(probs.shape[0])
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
        """Run tiled 2D Hann-feathered inference streaming into ONE global `uint8` array."""
        tile_sz = max(64, int(math.ceil(int(tile_size) / 32.0) * 32))
        ov = max(0, min(int(overlap), tile_sz // 2))
        stride = max(2, int(out_stride))
        bs = max(1, int(batch_size))

        rgb_u8 = _to_rgb_u8(bgr)
        h, w = rgb_u8.shape[:2]
        body_f32 = _normalize_body_mask_f32(comp_body_mask, h, w)
        out_h = max(1, h // stride)
        out_w = max(1, w // stride)

        if h <= tile_sz and w <= tile_sz:
            probs = self.predict_tile(bgr, comp_body_mask)
            probs = _resize_probs(probs, out_h, out_w)
            return np.rint(np.clip(probs, 0.0, 1.0) * 255.0).astype(np.uint8)

        session, meta = self._get_session_and_meta()
        ys = _tile_origins(h, tile_sz, ov)
        xs = _tile_origins(w, tile_sz, ov)

        n_ch_raw = meta.get("out_channels")
        n_ch: Optional[int] = (
            int(n_ch_raw) if (isinstance(n_ch_raw, (int, np.integer)) and int(n_ch_raw) > 0) else None
        )
        out_u8: Optional[np.ndarray] = (
            np.zeros((n_ch, out_h, out_w), dtype=np.uint8) if n_ch is not None else None
        )
        scale = float(out_h) / float(h)
        scale_x = float(out_w) / float(w)

        strip_y0 = 0
        strip_h = 0
        strip_acc: Optional[np.ndarray] = (
            np.zeros((n_ch, 0, out_w), dtype=np.float32) if n_ch is not None else None
        )
        strip_wgt = np.zeros((0, out_w), dtype=np.float32)

        for row_idx, y0 in enumerate(ys):
            y1 = min(h, y0 + tile_sz)
            ry0, ry1 = _px_span_to_out(y0, y1, h, out_h)
            if row_idx + 1 < len(ys):
                next_y0_out, _ = _px_span_to_out(ys[row_idx + 1], min(h, ys[row_idx + 1] + tile_sz), h, out_h)
            else:
                next_y0_out = out_h

            strip_y0, strip_h, strip_acc, strip_wgt = _resize_rolling_strip(
                strip_y0, strip_h, strip_acc, strip_wgt, ry0, ry1, n_ch, out_w
            )
            ramp_top = int(round(ov * scale)) if y0 > 0 else 0
            ramp_bot = int(round(ov * scale)) if y1 < h else 0
            wy = _feather_1d(ry1 - ry0, ramp_top, ramp_bot)

            for b_start in range(0, len(xs), bs):
                x_chunk = xs[b_start : b_start + bs]
                tensors: List[np.ndarray] = []
                spans: List[Tuple[int, int, int, int, int, int]] = []
                for x0 in x_chunk:
                    x1 = min(w, x0 + tile_sz)
                    t_in, _, _ = self._prepare_tile_tensor(
                        rgb_u8[y0:y1, x0:x1], body_f32[y0:y1, x0:x1], meta["input_dtype"]
                    )
                    tensors.append(t_in)
                    rx0, rx1 = _px_span_to_out(x0, x1, w, out_w)
                    spans.append((x0, x1, y1 - y0, x1 - x0, rx0, rx1))

                probs_list = self._run_batch(session, meta, tensors)
                if n_ch is None and probs_list:
                    n_ch = int(probs_list[0].shape[0])
                    if n_ch not in SUPPORTED_WIRE_FIELD_CHANNELS:
                        raise ValueError(
                            f"Unsupported WireField output channels {n_ch}; expected in {SUPPORTED_WIRE_FIELD_CHANNELS}"
                        )
                    meta["out_channels"] = n_ch
                    out_u8 = np.zeros((n_ch, out_h, out_w), dtype=np.uint8)
                    strip_acc = np.zeros((n_ch, strip_h, out_w), dtype=np.float32)

                assert strip_acc is not None
                for probs_raw, (x0, x1, th_px, tw_px, rx0, rx1) in zip(probs_list, spans):
                    p_half = probs_raw[:, : max(1, th_px // 2), : max(1, tw_px // 2)]
                    p_tile = _resize_probs(p_half, ry1 - ry0, rx1 - rx0)
                    ramp_left = int(round(ov * scale_x)) if x0 > 0 else 0
                    ramp_right = int(round(ov * scale_x)) if x1 < w else 0
                    wx = _feather_1d(rx1 - rx0, ramp_left, ramp_right)
                    w2d = wy[:, None] * wx[None, :]
                    sy0, sy1 = ry0 - strip_y0, ry1 - strip_y0
                    strip_acc[:, sy0:sy1, rx0:rx1] += p_tile * w2d[None, :, :]
                    strip_wgt[sy0:sy1, rx0:rx1] += w2d

            flush_end = min(out_h, max(strip_y0, next_y0_out))
            if flush_end > strip_y0:
                assert out_u8 is not None and strip_acc is not None and n_ch is not None
                strip_y0, strip_h, strip_acc, strip_wgt = _flush_rolling_strip(
                    out_u8, strip_y0, strip_h, strip_acc, strip_wgt, flush_end, n_ch, out_w
                )

        if out_u8 is None:
            fallback_ch = n_ch if n_ch is not None else NUM_WIRE_FIELD_CHANNELS
            return np.zeros((fallback_ch, out_h, out_w), dtype=np.uint8)
        return out_u8

    # Public alias matching full-sheet naming convention
    predict_full_sheet = predict_full_image


def get_wire_field_predictor(weights_path: Optional[str | Path] = None) -> WireFieldPredictor:
    """Return process-wide lazy singleton `WireFieldPredictor` (or a dedicated instance for custom path)."""
    global _DEFAULT_PREDICTOR
    if weights_path is not None:
        return WireFieldPredictor(weights_path=weights_path)
    with _SESSION_LOCK:
        if _DEFAULT_PREDICTOR is None:
            _DEFAULT_PREDICTOR = WireFieldPredictor()
        return _DEFAULT_PREDICTOR


# ---------------------------------------------------------------------------
# Phase 3A: Neural Outline Mask & Track / Shield-Box Extraction
# ---------------------------------------------------------------------------

def _norm_prob_f32_2d(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D probability map, got shape {a.shape}")
    if a.dtype == np.uint8:
        return a.astype(np.float32) * (1.0 / 255.0)
    return np.clip(a.astype(np.float32, copy=False), 0.0, 1.0)


def _extract_raw_axis_tracks(
    work: np.ndarray,
    opened: np.ndarray,
    *,
    k_open: int,
    max_band_lat: int,
    min_track_px: float,
    axis_scale: float,
    perp_scale: float,
    axis_px_total: float,
    perp_px_total: float,
) -> List[Tuple[float, float, float, float]]:
    """Extract raw `(coord_px, s0_px, s1_px, thick_px)` track candidates from `opened` CCs."""
    raw_tracks: List[Tuple[float, float, float, float]] = []
    n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    for cid in range(1, n_cc):
        x0_l = int(stats[cid, cv2.CC_STAT_LEFT])
        y0_l = int(stats[cid, cv2.CC_STAT_TOP])
        cw_l = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch_l = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if cw_l < k_open:
            continue

        if ch_l <= max_band_lat:
            sub_orig = work[y0_l : y0_l + ch_l, x0_l : x0_l + cw_l] > 0
            cols_on = np.nonzero(np.any(sub_orig, axis=0))[0]
            if cols_on.size == 0:
                continue
            c_lo = x0_l + int(cols_on[0])
            c_hi = x0_l + int(cols_on[-1]) + 1
            rows_on = np.nonzero(np.any(sub_orig, axis=1))[0]
            r_mid = y0_l + float(np.mean(rows_on)) if rows_on.size else float(cents[cid][1])
            thick_l = max(1.0, float(rows_on[-1] - rows_on[0] + 1) if rows_on.size else float(ch_l))

            coord_px = min(perp_px_total - 1.0, (r_mid + 0.5) * perp_scale)
            s0_px = max(0.0, float(c_lo) * axis_scale)
            s1_px = min(axis_px_total - 1.0, float(c_hi) * axis_scale)
            if (s1_px - s0_px) >= min_track_px:
                raw_tracks.append((coord_px, s0_px, s1_px, thick_l * perp_scale))
        else:
            roi_mask = labels[y0_l : y0_l + ch_l, x0_l : x0_l + cw_l] == cid
            active_rows = np.sum(roi_mask, axis=1) >= k_open
            r_idx = 0
            while r_idx < ch_l:
                if not active_rows[r_idx]:
                    r_idx += 1
                    continue
                r_start = r_idx
                while r_idx < ch_l and active_rows[r_idx] and (r_idx - r_start) < max_band_lat:
                    r_idx += 1
                r_end = r_idx
                band = roi_mask[r_start:r_end, :] & (work[y0_l + r_start : y0_l + r_end, x0_l : x0_l + cw_l] > 0)
                cols_on = np.nonzero(np.any(band, axis=0))[0]
                if cols_on.size == 0:
                    continue
                c_lo = x0_l + int(cols_on[0])
                c_hi = x0_l + int(cols_on[-1]) + 1
                coord_px = min(perp_px_total - 1.0, (y0_l + 0.5 * (r_start + r_end - 1) + 0.5) * perp_scale)
                s0_px = max(0.0, float(c_lo) * axis_scale)
                s1_px = min(axis_px_total - 1.0, float(c_hi) * axis_scale)
                if (s1_px - s0_px) >= min_track_px:
                    raw_tracks.append((coord_px, s0_px, s1_px, float(r_end - r_start) * perp_scale))
    return raw_tracks


def _merge_collinear_tracks(
    raw_tracks: List[Tuple[float, float, float, float]],
    *,
    sw: float,
) -> List[List[float]]:
    """Merge collinear track segments across hollow terminal posts and crossing wires."""
    coord_tol = max(6.0, sw * 2.5)
    short_merge_gap = max(32.0, min(44.0, sw * 12.0))
    long_merge_gap = max(56.0, min(80.0, sw * 22.0))

    raw_tracks.sort(key=lambda t: (t[0], t[1]))
    merged: List[List[float]] = []  # [coord_weighted_sum, weight_sum, s0, s1, max_thick]
    for coord_px, s0_px, s1_px, thick_px in raw_tracks:
        span = max(1.0, s1_px - s0_px)
        best_idx = -1
        best_dc = coord_tol + 1.0
        for m_i, m in enumerate(merged):
            m_coord = m[0] / m[1]
            dc = abs(coord_px - m_coord)
            if dc > coord_tol:
                continue
            gap = max(s0_px - m[3], m[2] - s1_px)
            comb_span = max(m[3], s1_px) - min(m[2], s0_px)
            gap_lim = long_merge_gap if (comb_span >= 180.0 and (m[3] - m[2] >= 75.0 or span >= 75.0)) else short_merge_gap
            if gap <= gap_lim and dc < best_dc:
                best_dc = dc
                best_idx = m_i
        if best_idx >= 0:
            m = merged[best_idx]
            m[0] += coord_px * span
            m[1] += span
            m[2] = min(m[2], s0_px)
            m[3] = max(m[3], s1_px)
            m[4] = max(m[4], thick_px)
        else:
            merged.append([coord_px * span, span, s0_px, s1_px, thick_px])

    changed = True
    while changed and len(merged) > 1:
        changed = False
        merged.sort(key=lambda m: (m[0] / m[1], m[2]))
        nxt: List[List[float]] = []
        for m in merged:
            mc = m[0] / m[1]
            ms0, ms1 = m[2], m[3]
            if nxt:
                prev = nxt[-1]
                pc = prev[0] / prev[1]
                gap = max(ms0 - prev[3], prev[2] - ms1)
                comb_span = max(prev[3], ms1) - min(prev[2], ms0)
                gap_lim = long_merge_gap if (comb_span >= 180.0 and (prev[3] - prev[2] >= 75.0 or ms1 - ms0 >= 75.0)) else short_merge_gap
                if abs(mc - pc) <= coord_tol and gap <= gap_lim:
                    prev[0] += m[0]
                    prev[1] += m[1]
                    prev[2] = min(prev[2], ms0)
                    prev[3] = max(prev[3], ms1)
                    prev[4] = max(prev[4], m[4])
                    changed = True
                    continue
            nxt.append(m)
        merged = nxt
    return merged


def _extract_axis_tracks_from_lattice(
    om_bin: np.ndarray,
    orient: str,
    *,
    h: int,
    w: int,
    stroke_w: float,
) -> List[Tuple[str, float, float, float, float]]:
    """Extract clean merged 1D tracks `(orient, coord_px, s0_px, s1_px, thick_px)` from `om_bin`."""
    lh, lw = om_bin.shape[:2]
    if lh == 0 or lw == 0 or not np.any(om_bin):
        return []

    work = om_bin if orient == "H" else om_bin.T
    wh, ww = work.shape
    axis_px_total = float(w if orient == "H" else h)
    perp_px_total = float(h if orient == "H" else w)
    axis_scale = axis_px_total / float(max(1, ww))
    perp_scale = perp_px_total / float(max(1, wh))
    sw = max(1.2, float(stroke_w))

    k_close_px = max(20.0, min(32.0, sw * 10.0))
    k_open_px = max(18.0, min(30.0, sw * 7.5))
    k_close = max(3, min(max(3, ww // 2), int(round(k_close_px / max(1e-3, axis_scale))) | 1))
    k_open = max(3, min(max(3, ww // 2), int(round(k_open_px / max(1e-3, axis_scale)))))

    close_h = 3 if wh >= 5 else 1
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((close_h, k_close), dtype=np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((1, k_open), dtype=np.uint8))
    if not np.any(opened):
        return []

    max_band_px = max(18.0, sw * 5.0)
    max_band_lat = max(3, int(math.ceil(max_band_px / max(1e-3, perp_scale))))
    min_track_px = max(28.0, sw * 9.0)

    raw_tracks = _extract_raw_axis_tracks(
        work,
        opened,
        k_open=k_open,
        max_band_lat=max_band_lat,
        min_track_px=min_track_px,
        axis_scale=axis_scale,
        perp_scale=perp_scale,
        axis_px_total=axis_px_total,
        perp_px_total=perp_px_total,
    )
    if not raw_tracks:
        return []

    merged = _merge_collinear_tracks(raw_tracks, sw=sw)

    out: List[Tuple[str, float, float, float, float]] = []
    for m in merged:
        coord_f = round(m[0] / m[1], 2)
        s0_f = round(m[2], 2)
        s1_f = round(m[3], 2)
        if (s1_f - s0_f) < min_track_px:
            continue
        c_l = max(0, min(wh - 1, int(round(coord_f / max(1e-3, perp_scale) - 0.5))))
        r0_chk = max(0, c_l - 2)
        r1_chk = min(wh, c_l + 3)
        x0_chk = max(0, min(ww - 1, int(math.floor(s0_f / max(1e-3, axis_scale)))))
        x1_chk = max(x0_chk + 1, min(ww, int(math.ceil(s1_f / max(1e-3, axis_scale)))))
        supp = float(np.mean(np.any(work[r0_chk:r1_chk, x0_chk:x1_chk] > 0, axis=0)))
        if supp < 0.12:
            continue
        out.append((orient, coord_f, s0_f, s1_f, round(max(1.0, m[4]), 2)))
    return out


def _build_wire_protected_outline_px(
    p_out_f32: np.ndarray,
    bin_bool: np.ndarray,
    *,
    thr: float,
    p_wire_max_lat: Optional[np.ndarray],
    p_h_lat: Optional[np.ndarray],
    p_v_lat: Optional[np.ndarray],
) -> Tuple[np.ndarray, bool]:
    """Upsample `p_out_f32` to pixel resolution, intersect with ink, and protect neural wires."""
    h, w = bin_bool.shape
    p_out_px = cv2.resize(p_out_f32, (w, h), interpolation=cv2.INTER_LINEAR)
    outline_px = bin_bool & (p_out_px >= thr)

    wire_prot = np.zeros((h, w), dtype=np.bool_)
    p_wmax_px: Optional[np.ndarray] = None
    has_wire_priors = (p_h_lat is not None) or (p_v_lat is not None) or (p_wire_max_lat is not None)
    for lat_map in (p_h_lat, p_v_lat, p_wire_max_lat):
        if lat_map is None:
            continue
        px_map = cv2.resize(_norm_prob_f32_2d(lat_map), (w, h), interpolation=cv2.INTER_LINEAR)
        wire_prot |= px_map >= 0.55
        p_wmax_px = px_map if p_wmax_px is None else np.maximum(p_wmax_px, px_map)

    if np.any(wire_prot):
        k3 = np.ones((3, 3), dtype=np.uint8)
        fringe = (cv2.dilate(wire_prot.astype(np.uint8), k3) > 0) & bin_bool
        if p_wmax_px is not None:
            fringe &= p_wmax_px >= 0.35
        wire_prot |= fringe
        outline_px &= ~wire_prot
    return outline_px, has_wire_priors


def _apply_geometric_crossing_protection(
    outline_px: np.ndarray,
    bin_bool: np.ndarray,
    h_tracks_full: Sequence[Tuple[str, float, float, float, float]],
    v_tracks_full: Sequence[Tuple[str, float, float, float, float]],
    *,
    stroke_w: float,
) -> None:
    """Protect perpendicular solid wires crossing outline tracks when neural wire probs were omitted."""
    h, w = bin_bool.shape
    bin_u8 = np.where(bin_bool, 255, 0).astype(np.uint8)
    sw = max(1.2, float(stroke_w))
    k_perp = max(14, int(round(sw * 6.5)))
    band = max(4, int(round(sw * 2.2)))
    if h_tracks_full and h > k_perp:
        long_v = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, np.ones((k_perp, 1), dtype=np.uint8))
        for _, y_t, x0_t, x1_t, _ in h_tracks_full:
            ya = max(0, int(round(y_t)) - band)
            yb = min(h, int(round(y_t)) + band + 1)
            xa = max(0, int(math.floor(x0_t)) - 2)
            xb = min(w, int(math.ceil(x1_t)) + 3)
            if yb > ya and xb > xa:
                outline_px[ya:yb, xa:xb] &= long_v[ya:yb, xa:xb] == 0
    if v_tracks_full and w > k_perp:
        long_h = cv2.morphologyEx(bin_u8, cv2.MORPH_OPEN, np.ones((1, k_perp), dtype=np.uint8))
        for _, x_t, y0_t, y1_t, _ in v_tracks_full:
            xa = max(0, int(round(x_t)) - band)
            xb = min(w, int(round(x_t)) + band + 1)
            ya = max(0, int(math.floor(y0_t)) - 2)
            yb = min(h, int(math.ceil(y1_t)) + 3)
            if yb > ya and xb > xa:
                outline_px[ya:yb, xa:xb] &= long_h[ya:yb, xa:xb] == 0


def extract_neural_outline_tracks_and_mask(
    p_outline_lat: np.ndarray,
    orig_binary: np.ndarray,
    *,
    stride: int = 2,
    stroke_w: float = 2.0,
    p_wire_max_lat: Optional[np.ndarray] = None,
    p_h_lat: Optional[np.ndarray] = None,
    p_v_lat: Optional[np.ndarray] = None,
    prob_thr: float = 0.50,
) -> Tuple[np.ndarray, List[Tuple[str, float, float, float]], List[Any]]:
    """Extract wire-preserving pixel outline mask, H/V `dotted_tracks`, and `VecSegment` borders."""
    from backend.recognition.core.vector_graph import VecSegment

    if orig_binary is None or orig_binary.size == 0 or p_outline_lat is None or np.asarray(p_outline_lat).size == 0:
        empty = np.zeros((0, 0), dtype=np.uint8) if (orig_binary is None or orig_binary.size == 0) else np.zeros(orig_binary.shape[:2], dtype=np.uint8)
        return empty, [], []

    h, w = orig_binary.shape[:2]
    bin_bool = orig_binary > 0
    p_out_f32 = _norm_prob_f32_2d(p_outline_lat)
    thr = float(prob_thr)

    om_bin = np.where(p_out_f32 >= thr, 255, 0).astype(np.uint8)
    if not np.any(om_bin):
        return np.zeros((h, w), dtype=np.uint8), [], []

    outline_px, has_wire_priors = _build_wire_protected_outline_px(
        p_out_f32,
        bin_bool,
        thr=thr,
        p_wire_max_lat=p_wire_max_lat,
        p_h_lat=p_h_lat,
        p_v_lat=p_v_lat,
    )

    _ = stride  # lattice pixel scale derived directly from `(h, w) / om_bin.shape`
    h_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "H", h=h, w=w, stroke_w=stroke_w)
    v_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "V", h=h, w=w, stroke_w=stroke_w)
    all_tracks_full = h_tracks_full + v_tracks_full

    if (not has_wire_priors) and all_tracks_full and np.any(outline_px):
        _apply_geometric_crossing_protection(
            outline_px, bin_bool, h_tracks_full, v_tracks_full, stroke_w=stroke_w
        )

    neural_dotted_mask = np.where(outline_px, 255, 0).astype(np.uint8)
    dotted_tracks: List[Tuple[str, float, float, float]] = [
        (orient, coord, s0, s1) for orient, coord, s0, s1, _ in all_tracks_full
    ]
    border_segments: List[VecSegment] = []
    for idx_s, (orient, coord, s0, s1, thick_px) in enumerate(all_tracks_full):
        if orient == "H":
            x1, y1, x2, y2, ang = s0, coord, s1, coord, 0.0
        else:
            x1, y1, x2, y2, ang = coord, s0, coord, s1, 90.0
        border_segments.append(
            VecSegment(
                id=idx_s,
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                length=round(float(max(0.0, s1 - s0)), 2),
                angle_deg=ang,
                width=round(max(1.0, float(thick_px)), 2),
                orient=orient,
                role="border",
            )
        )

    return neural_dotted_mask, dotted_tracks, border_segments


def detect_neural_outlines(
    orig_binary: np.ndarray,
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
    comp_body_mask: Optional[np.ndarray] = None,
    prob_thr: float = 0.50,
) -> Optional[Any]:
    """Run the 6-channel `wire_field` model to return a `DottedDashedResult` (or `None` if unavailable)."""
    from backend.recognition.wires.repair import (
        DottedDashedResult,
        empty_dotted_dashed_result,
        estimate_wire_stroke_width,
    )
    from backend.recognition.wires.schema import compute_lattice_stride

    if orig_binary is None or orig_binary.size == 0:
        return empty_dotted_dashed_result((0, 0))
    if bgr is None and gray is None:
        return None
    get_pred = _wf_callable("get_wire_field_predictor", get_wire_field_predictor)
    outlines_enabled = _wf_callable("is_neural_outlines_enabled", is_neural_outlines_enabled)
    pred = get_pred()
    if not outlines_enabled(pred):
        return None
    bin_u8 = np.where(orig_binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)
    if bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w):
        bgr_in = bgr
    elif gray is not None and gray.shape[:2] == (h, w):
        bgr_in = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        return None
    lat_stride = compute_lattice_stride(sw)
    probs_u8 = pred.predict_full_image(bgr_in, comp_body_mask, out_stride=lat_stride)
    if probs_u8 is None or probs_u8.shape[0] < 6:
        return None
    p_h_lat = probs_u8[0].astype(np.float32) * (1.0 / 255.0)
    p_v_lat = probs_u8[1].astype(np.float32) * (1.0 / 255.0)
    p_d_lat = probs_u8[2].astype(np.float32) * (1.0 / 255.0)
    p_wmax_lat = np.maximum(np.maximum(p_h_lat, p_v_lat), p_d_lat)
    p_out_lat = probs_u8[5].astype(np.float32) * (1.0 / 255.0)
    extract_fn = _wf_callable("extract_neural_outline_tracks_and_mask", extract_neural_outline_tracks_and_mask)
    neural_mask, neural_tracks, neural_borders = extract_fn(
        p_out_lat,
        bin_u8,
        stride=lat_stride,
        stroke_w=sw,
        p_wire_max_lat=p_wmax_lat,
        p_h_lat=p_h_lat,
        p_v_lat=p_v_lat,
        prob_thr=prob_thr,
    )
    return DottedDashedResult(
        mask=neural_mask,
        border_segments=list(neural_borders),
        tracks=list(neural_tracks),
        counts_by_kind={
            "dotted": 0,
            "dashed": 0,
            "dash_dot": 0,
            "neural_outline": len(neural_tracks),
        },
    )


__all__ = [
    "COMP_BODY_EXCLUDED_TYPES",
    "DEFAULT_WIRE_FIELD_WEIGHTS",
    "NEURAL_OUTLINES_ENV",
    "NUM_WIRE_FIELD_CHANNELS",
    "SUPPORTED_WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS_5CH",
    "WIRE_FIELD_WEIGHTS_ENV",
    "WireFieldPredictor",
    "clear_wire_field_cache",
    "detect_neural_outlines",
    "extract_neural_outline_tracks_and_mask",
    "get_neural_outlines_mode",
    "get_wire_field_predictor",
    "is_neural_outlines_enabled",
    "is_wire_field_available",
    "reset_wire_field_cache",
    "resolve_wire_field_weights_path",
    "rot90_wire_field_probs",
]
