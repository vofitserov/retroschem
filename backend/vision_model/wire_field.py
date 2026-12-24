"""
Zero-PyTorch ONNX Runtime inference & full-sheet cost-field builder for Stage 3 `wire_field.onnx`.

Dependencies: Python stdlib + numpy + cv2 + onnxruntime (NO PyTorch!).
Safe to import and execute inside the lean serving runtime `.venv`.

Full-Sheet Global Architecture (Plan Section 3.5 + Phase 3A 6-Channel Neural Outlines):
  - `WireFieldPredictor.predict_full_image(...)` (alias `predict_full_sheet(...)`) tiles
    arbitrarily large schematics (up to 135 MP `13200 x 10200`) into overlapping `640 x 640`
    windows (`96 px` overlap), blends probabilities with a border-aware 2D separable Hann /
    raised-cosine feather window via a low-memory rolling row-strip accumulator, and quantizes
    directly into ONE global `uint8 [C, H // out_stride, W // out_stride]` array where `C` is
    dynamically `5` (legacy) or `6` (`+ non_wire_outline`).
  - `build_neural_wire_cost_field(...)` converts 5-channel `(wire_H, wire_V, wire_diag,
    junction, crossing)` OR 6-channel `(+ non_wire_outline)` neural probabilities into a
    drop-in `WireCostField` for `wire_tracer.trace_pin_connectivity(...)`, applying
    non-destructive directional soft blocking when channel 5 (`non_wire_outline`) is active.
  - `extract_neural_outline_tracks_and_mask(...)` extracts a wire-preserving pixel outline
    mask, clean H/V `dotted_tracks`, and `VecSegment` borders for `external_ports.py`,
    `magnetic_grouping.py`, and the UI's `layer_background` preview.
"""

from __future__ import annotations

import math
import os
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
    pred = predictor if predictor is not None else get_wire_field_predictor()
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
            self._injected_meta = {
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
        # Fallback single tiny probe for dynamic-channel / mock sessions without static out.shape[1]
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
        """Predict `C`-channel wire-field probabilities `(C, H//2, W//2)` float32 (`C in (5, 6)`)."""
        session, meta = self._get_session_and_meta()
        rgb_u8 = _to_rgb_u8(bgr)
        h, w = rgb_u8.shape[:2]
        body_f32 = _normalize_body_mask_f32(comp_body_mask, h, w)
        x, _, _ = self._prepare_tile_tensor(rgb_u8, body_f32, meta["input_dtype"])
        probs = self._run_batch(session, meta, [x])[0]  # (C, Hp//2, Wp//2)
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
        """Run tiled 2D Hann-feathered inference streaming into ONE global `uint8` array.

        Args:
            bgr: Full image or tile (`(H, W, 3)` BGR, `(H, W)` gray, or `(H, W, 4)` BGRA).
            comp_body_mask: Optional `(H, W)` component interior body mask (`{0, 255}` or `[0, 1]`).
            tile_size: Inference window size (default `640`, rounded up to multiple of 32).
            overlap: Tile overlap in input pixels (default `96`).
            batch_size: Optional inference batch size along tile rows (default `1`).
            out_stride: Output downsampling stride (`2`, `3`, `4`, ...; default `2`).
                        When `out_stride >= 2` matches the global tracing lattice stride,
                        tiles stream directly into `[C, H // out_stride, W // out_stride]`
                        uint8 (~30-60 MB RAM even for 135 MP full schematics!).

        Returns:
            `probs_u8`: `(C, max(1, H // out_stride), max(1, W // out_stride))` `uint8`
                        in `[0, 255]` (`P = probs_u8 / 255.0`), where `C in (5, 6)`.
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

        def _px_span_to_out(p0: int, p1: int, total_px: int, total_out: int) -> Tuple[int, int]:
            o0 = int(round(p0 * (float(total_out) / float(total_px))))
            o1 = int(round(p1 * (float(total_out) / float(total_px))))
            o0 = max(0, min(total_out - 1, o0))
            o1 = max(o0 + 1, min(total_out, o1))
            return o0, o1

        # Rolling row-strip float32 accumulator: keeps peak RAM tiny even on 135 MP sheets!
        strip_y0 = 0
        strip_h = 0
        strip_acc: Optional[np.ndarray] = (
            np.zeros((n_ch, 0, out_w), dtype=np.float32) if n_ch is not None else None
        )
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
                strip_wgt = np.zeros((strip_h, out_w), dtype=np.float32)
                if n_ch is not None:
                    strip_acc = np.zeros((n_ch, strip_h, out_w), dtype=np.float32)
            elif new_y0 != strip_y0 or new_h > strip_h:
                assert n_ch is not None and strip_acc is not None
                next_acc = np.zeros((n_ch, new_h, out_w), dtype=np.float32)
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
                    # Slice off padding at model's native 1/2 output scale
                    p_half = probs_raw[:, : max(1, th_px // 2), : max(1, tw_px // 2)]
                    th_out = ry1 - ry0
                    tw_out = rx1 - rx0
                    p_tile = _resize_probs(p_half, th_out, tw_out)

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
                assert out_u8 is not None and strip_acc is not None and n_ch is not None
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
                    strip_acc = np.zeros((n_ch, 0, out_w), dtype=np.float32)
                    strip_wgt = np.zeros((0, out_w), dtype=np.float32)
                    strip_y0 = flush_end
                    strip_h = 0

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


def _apply_directional_outline_soft_blocking(
    *,
    p_outline: np.ndarray,
    p_h: np.ndarray,
    p_v: np.ndarray,
    p_wire_max: np.ndarray,
    p_junc_nn: np.ndarray,
    p_cross_nn: np.ndarray,
    free_lat: np.ndarray,
    text_mask_lat: np.ndarray,
    cost_h: np.ndarray,
    cost_v: np.ndarray,
    cost_d: np.ndarray,
    seam_h: Optional[np.ndarray],
    seam_v: Optional[np.ndarray],
    p_junc: np.ndarray,
    p_cross: np.ndarray,
    ink_support: np.ndarray,
    ink_px: Optional[np.ndarray],
    solid_bin: Optional[np.ndarray],
    raw_dark_px: Optional[np.ndarray],
    crossing_zones: List[Tuple[int, int, int, int]],
    crossing_priors: List[Tuple[float, float, str]],
    junction_priors: List[Tuple[float, float, int, str]],
    h: int,
    w: int,
    lat_stride: int,
    stroke_w: float,
    bg_prob_thr: float,
    halo_cost: float,
    inf_cost: float,
) -> Tuple[
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, str]],
    List[Tuple[float, float, int, str]],
]:
    """Apply non-destructive 6-channel directional soft blocking from `p_outline`.

    - Blocks horizontal traversal (`cost_h >= 120`, adjacent `seam_h >= 120`) on
      `outline_block_h = free_lat & (p_outline >= 0.55) & (p_h < 0.35)` while leaving
      perpendicular vertical solid wires (`p_v >= 0.45`) completely untouched!
    - Blocks vertical traversal (`cost_v >= 120`, adjacent `seam_v >= 120`) on
      `outline_block_v = free_lat & (p_outline >= 0.55) & (p_v < 0.35)` while leaving
      perpendicular horizontal solid wires (`p_h >= 0.45`) completely untouched!
    - On `outline_pure = free_lat & (p_outline >= 0.65) & (p_wire_max < 0.30)`:
      raises `cost_d >= 120`, zeros `p_junc`/`p_cross`, suppresses `ink_support`, `ink_px`,
      `solid_bin`, and `raw_dark_px` strictly on pure outline pixels, clears orphan white
      halos adjacent only to pure outlines, and prunes spurious outline crossing/junction priors.
    """
    from backend.recognition.wires.schema import px_to_lat

    lh, lw = p_outline.shape
    block_cost = np.float32(120.0)

    outline_block_h = free_lat & (p_outline >= 0.55) & (p_h < 0.35)
    outline_block_v = free_lat & (p_outline >= 0.55) & (p_v < 0.35)
    outline_pure = free_lat & (p_outline >= 0.65) & (p_wire_max < 0.30)

    if np.any(outline_block_h):
        cost_h[outline_block_h] = np.maximum(cost_h[outline_block_h], block_cost)
        if lw >= 2:
            if seam_h is None:
                seam_h = np.zeros((lh, lw - 1), dtype=np.float32)
            if seam_h.shape == (lh, lw - 1):
                sh_blk = outline_block_h[:, :-1] | outline_block_h[:, 1:]
                if np.any(sh_blk):
                    seam_h[sh_blk] = np.maximum(seam_h[sh_blk], block_cost)

    if np.any(outline_block_v):
        cost_v[outline_block_v] = np.maximum(cost_v[outline_block_v], block_cost)
        if lh >= 2:
            if seam_v is None:
                seam_v = np.zeros((lh - 1, lw), dtype=np.float32)
            if seam_v.shape == (lh - 1, lw):
                sv_blk = outline_block_v[:-1, :] | outline_block_v[1:, :]
                if np.any(sv_blk):
                    seam_v[sv_blk] = np.maximum(seam_v[sv_blk], block_cost)

    # Clear spurious analytical crossings/junctions on outline-blocked pixels where
    # neural does NOT confirm a genuine wire-wire crossing or dot junction.
    outline_any_block = outline_block_h | outline_block_v
    clear_cross = outline_pure | (outline_any_block & (p_cross_nn < 0.40))
    clear_junc = outline_pure | (outline_any_block & (p_junc_nn < 0.40))

    if np.any(clear_cross):
        p_cross[clear_cross] = 0.0
    if np.any(clear_junc):
        p_junc[clear_junc] = 0.0

    if np.any(outline_pure):
        cost_d[outline_pure] = np.maximum(cost_d[outline_pure], block_cost)
        ink_support[outline_pure] = 0.0

        # Exact lattice-to-pixel footprint (zero linear-interpolation bleed into crossing wires!)
        outline_pure_px = np.repeat(np.repeat(outline_pure, lat_stride, axis=0), lat_stride, axis=1)[:h, :w]
        if ink_px is not None and ink_px.shape[:2] == (h, w):
            ink_px[outline_pure_px] = 0.0
        if solid_bin is not None and solid_bin.shape[:2] == (h, w):
            solid_bin = solid_bin.copy()
            solid_bin[outline_pure_px] = 0
        if raw_dark_px is not None and raw_dark_px.shape[:2] == (h, w):
            raw_dark_px = raw_dark_px.copy()
            raw_dark_px[outline_pure_px] = 0.0

        # Restore orphan white-halo cells that only bordered suppressed pure-outline ink
        halo_r = max(1, min(2, int(math.ceil(1.4 * stroke_w / float(lat_stride)))))
        k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_r + 1, 2 * halo_r + 1))
        no_real_ink_nb = cv2.dilate((ink_support >= 0.25).astype(np.uint8), k_halo) == 0
        orphan_halo = free_lat & no_real_ink_nb & (~text_mask_lat) & (p_wire_max < bg_prob_thr)
        if np.any(orphan_halo):
            oh_h = orphan_halo & (cost_h >= halo_cost - 0.5) & (cost_h < inf_cost)
            oh_v = orphan_halo & (cost_v >= halo_cost - 0.5) & (cost_v < inf_cost)
            cost_h[oh_h] = np.float32(inf_cost)
            cost_v[oh_v] = np.float32(inf_cost)

    # Prune analytical crossing/junction priors anchored inside cleared outline cells
    if crossing_priors and np.any(clear_cross):
        new_cz: List[Tuple[int, int, int, int]] = []
        new_cp: List[Tuple[float, float, str]] = []
        for idx_c, (cx_p, cy_p, src_p) in enumerate(crossing_priors):
            r_c, c_c = px_to_lat(cx_p, cy_p, lat_stride, lh, lw)
            if clear_cross[r_c, c_c] and p_cross[r_c, c_c] <= 0.5:
                continue
            new_cp.append((cx_p, cy_p, src_p))
            if idx_c < len(crossing_zones):
                new_cz.append(crossing_zones[idx_c])
        crossing_zones = new_cz
        crossing_priors = new_cp

    if junction_priors and np.any(clear_junc):
        new_jp: List[Tuple[float, float, int, str]] = []
        for jx_p, jy_p, deg_p, src_p in junction_priors:
            r_j, c_j = px_to_lat(jx_p, jy_p, lat_stride, lh, lw)
            if clear_junc[r_j, c_j] and p_junc[r_j, c_j] <= 0.35:
                continue
            new_jp.append((jx_p, jy_p, deg_p, src_p))
        junction_priors = new_jp

    return (
        seam_h,
        seam_v,
        ink_px,
        solid_bin,
        raw_dark_px,
        crossing_zones,
        crossing_priors,
        junction_priors,
    )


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
    """Build drop-in neural `WireCostField` for `wire_tracer.py` (5-ch legacy OR 6-ch neural outlines).

    Accepts EITHER a precomputed full-sheet `probs_u8` (`(C, H/s, W/s)` uint8 or float32 with
    `C in (5, 6)`) OR invokes `predictor.predict_full_image(...)` on demand, then maps:
      - `cost_h`, `cost_v`, `cost_d`: smooth `-log(clamp(P, 1e-3, 1.0))` scaled to the tracer's
        Dijkstra cost units (`1.0` = strong wire, `1.0..8.0` = faint/text-bridged wire,
        `25.0` = narrow white halo, `1e4` = background/blocked, `1e5` = component body).
      - `p_junc`, `p_cross`: neural channels 3 & 4 (optionally fused with YOLO priors),
        strictly disjoint and populating `crossing_zones`, `crossing_priors`, and
        `junction_priors`.
      - `p_outline` (when 6-ch & `RETROSCHEM_NEURAL_OUTLINES != "off"`): non-destructive
        directional soft blocking along non-wire outlines (`cost_h`/`cost_v >= 120` +
        adjacent seams) while leaving perpendicular solid crossing wires untouched and
        ignoring heuristic `dotted_mask` over-masking!
    """
    from backend.recognition.wires.analytical_cost import (
        _block_max_2d,
        build_analytical_wire_cost_field,
    )
    from backend.recognition.wires.body_masks import (
        _build_diag_zone_mask,
        _build_text_box_mask,
    )
    from backend.recognition.wires.hv_graph import _normalize_xyc_list
    from backend.recognition.wires.schema import (
        WireCostField,
        _BODY_COST,
        _HALO_COST,
        _INF_COST,
        _OCR_BRIDGE_COST,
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

    # 2. Obtain neural 5- or 6-channel probabilities at lattice resolution (C, lh, lw) float32 in [0, 1]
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
    if probs_arr.ndim != 3 or probs_arr.shape[0] not in SUPPORTED_WIRE_FIELD_CHANNELS:
        raise ValueError(
            f"Expected probs_u8 shape (C, H, W) with C in {SUPPORTED_WIRE_FIELD_CHANNELS}, got {probs_arr.shape}"
        )
    if probs_arr.dtype == np.uint8:
        probs_f32 = probs_arr.astype(np.float32) * (1.0 / 255.0)
    else:
        probs_f32 = np.clip(probs_arr.astype(np.float32, copy=False), 0.0, 1.0)
    probs_lat = _resize_probs(probs_f32, lh, lw)

    has_outline_ch = probs_lat.shape[0] >= 6
    neural_outlines_active = has_outline_ch and (get_neural_outlines_mode() != "off")

    p_h = np.clip(probs_lat[0], 0.0, 1.0)
    p_v = np.clip(probs_lat[1], 0.0, 1.0)
    p_d = np.clip(probs_lat[2], 0.0, 1.0)
    p_junc_nn = np.clip(probs_lat[3].copy(), 0.0, 1.0)
    p_cross_nn = np.clip(probs_lat[4].copy(), 0.0, 1.0)
    p_outline: Optional[np.ndarray] = np.clip(probs_lat[5], 0.0, 1.0) if neural_outlines_active else None
    p_wire_max = np.maximum(np.maximum(p_h, p_v), p_d)

    def _prob_to_cost(p: np.ndarray, thr: float) -> np.ndarray:
        c = np.full(p.shape, _INF_COST, dtype=np.float32)
        active = p >= thr
        if np.any(active):
            nll = -np.log(np.clip(p[active], 1e-3, 1.0))
            c[active] = (1.0 + float(nll_scale) * nll).astype(np.float32)
        return c

    # 3. Hybrid Neural + Sub-Pixel Analytical Fusion (when `no_text_bin` is supplied):
    #    - When 6-ch neural outlines are active, pass `dotted_mask=None` to
    #      `build_analytical_wire_cost_field` so heuristic over-masking (e.g. Q13)
    #      can NEVER hard-block a real solid wire; channel 5 `p_outline` handles
    #      non-destructive directional soft blocking cleanly instead.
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
            dotted_mask=(None if neural_outlines_active else dotted_mask),
        )
        lat_stride = cf_base.stride
        lh, lw = cf_base.shape
        if probs_lat.shape[1:] != (lh, lw):
            probs_lat = _resize_probs(probs_f32, lh, lw)
            p_h = np.clip(probs_lat[0], 0.0, 1.0)
            p_v = np.clip(probs_lat[1], 0.0, 1.0)
            p_d = np.clip(probs_lat[2], 0.0, 1.0)
            p_junc_nn = np.clip(probs_lat[3].copy(), 0.0, 1.0)
            p_cross_nn = np.clip(probs_lat[4].copy(), 0.0, 1.0)
            p_outline = np.clip(probs_lat[5], 0.0, 1.0) if neural_outlines_active else None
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
        solid_bin_out = cf_base.solid_bin
        raw_dark_px_out = cf_base.raw_dark_px

        # 3a. Fuse crossings & junctions: preserve confirmed analytical 4-arm bare crossings
        #     unless neural sees an overwhelming solid dot (>= 0.88 with p_cross_nn <= 0.15),
        #     add confident neural bare crossings where analytical didn't see a dot junction,
        #     and boost confident neural T/dot junctions outside bare crossings.
        free_lat = (~cb_lat) & (~blocked_lat)
        outline_pure_pre = (
            (free_lat & (p_outline >= 0.65) & (p_wire_max < 0.30))
            if p_outline is not None
            else np.zeros((lh, lw), dtype=np.bool_)
        )
        nn_strong_junc = (p_junc_nn >= 0.72) & free_lat & (~outline_pure_pre)
        nn_strong_cross = (
            (p_cross_nn >= 0.65)
            & (p_junc_nn <= 0.30)
            & (p_junc < 0.85)
            & free_lat
            & (~outline_pure_pre)
        )
        p_junc[nn_strong_junc & (p_cross <= 0.5)] = np.maximum(
            p_junc[nn_strong_junc & (p_cross <= 0.5)],
            p_junc_nn[nn_strong_junc & (p_cross <= 0.5)],
        )
        override_cross = (p_junc_nn >= 0.88) & (p_cross_nn <= 0.15) & (p_cross > 0.5) & (~outline_pure_pre)
        if np.any(override_cross):
            p_cross[override_cross] = 0.0
            p_junc[override_cross] = np.maximum(p_junc[override_cross], p_junc_nn[override_cross])
        if np.any(nn_strong_cross):
            p_cross[nn_strong_cross] = np.maximum(p_cross[nn_strong_cross], p_cross_nn[nn_strong_cross])
            p_junc[nn_strong_cross & (p_junc < 0.90)] = 0.0

        is_cross_lat = (p_cross > 0.5) & (p_junc <= 0.5)

        # 3b. Directional neural bridging through fades, blurry scans & OCR text boxes:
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

        # 3c. Suppress false OCR-box bridges where neural wire_field sees NO wire underneath text
        no_wire_txt = free_lat & text_mask_lat & (p_wire_max < 0.03) & (cf_base.ink_support < 0.25)
        if np.any(no_wire_txt):
            cost_h[no_wire_txt] = np.maximum(cost_h[no_wire_txt], np.float32(22.0))
            cost_v[no_wire_txt] = np.maximum(cost_v[no_wire_txt], np.float32(22.0))

        # Blend neural wire continuity into pixel-level `ink_px` ONLY where neural is confident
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

        # 3d. Phase 3A: 6-channel directional soft blocking on `p_outline`
        if p_outline is not None:
            (
                seam_h,
                seam_v,
                ink_px,
                solid_bin_out,
                raw_dark_px_out,
                crossing_zones,
                crossing_priors,
                junction_priors,
            ) = _apply_directional_outline_soft_blocking(
                p_outline=p_outline,
                p_h=p_h,
                p_v=p_v,
                p_wire_max=p_wire_max,
                p_junc_nn=p_junc_nn,
                p_cross_nn=p_cross_nn,
                free_lat=free_lat,
                text_mask_lat=text_mask_lat,
                cost_h=cost_h,
                cost_v=cost_v,
                cost_d=cost_d,
                seam_h=seam_h,
                seam_v=seam_v,
                p_junc=p_junc,
                p_cross=p_cross,
                ink_support=ink_support,
                ink_px=ink_px,
                solid_bin=solid_bin_out,
                raw_dark_px=raw_dark_px_out,
                crossing_zones=crossing_zones,
                crossing_priors=crossing_priors,
                junction_priors=junction_priors,
                h=h,
                w=w,
                lat_stride=lat_stride,
                stroke_w=stroke_w,
                bg_prob_thr=bg_prob_thr,
                halo_cost=_HALO_COST,
                inf_cost=_INF_COST,
            )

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
            p_outline=p_outline,
            blocked_lat=blocked_lat,
            seam_h_cost=seam_h,
            seam_v_cost=seam_v,
            diag_zone_lat=cf_base.diag_zone_lat,
            crossing_zones=crossing_zones,
            junction_priors=junction_priors,
            crossing_priors=crossing_priors,
            solid_bin=solid_bin_out,
            ink_px=ink_px,
            raw_dark_px=raw_dark_px_out,
            text_box_px=cf_base.text_box_px,
            blocked_px=cf_base.blocked_px,
        )

    # Pure-neural path (when `no_text_bin` is not supplied, e.g. standalone neural unit tests)
    p_junc = p_junc_nn.copy()
    p_cross = p_cross_nn.copy()

    # 3. Blocked pixels (magnetic core bars + heuristic dotted outlines ONLY when 6-ch neural outlines inactive)
    blocked_px = np.zeros((h, w), dtype=np.bool_)
    if (not neural_outlines_active) and dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        blocked_px |= dotted_mask > 0
    if core_bar_mask is not None and core_bar_mask.shape[:2] == (h, w):
        blocked_px |= core_bar_mask > 0
    # A lattice cell is blocked if it carries blocked ink and does NOT carry strong neural wire
    blocked_lat = _block_max_2d(blocked_px, lat_stride) & (p_wire_max < 0.65)
    free_lat = (~comp_body_lat) & (~blocked_lat)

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
    if p_outline is not None:
        outline_pure_nn = free_lat & (p_outline >= 0.65) & (p_wire_max < 0.30)
        p_junc[outline_pure_nn] = 0.0
        p_cross[outline_pure_nn] = 0.0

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

    seam_h_nn: Optional[np.ndarray] = None
    seam_v_nn: Optional[np.ndarray] = None
    if p_outline is not None:
        (
            seam_h_nn,
            seam_v_nn,
            neural_px,
            solid_bin_out,
            raw_dark_px,
            crossing_zones,
            crossing_priors,
            junction_priors,
        ) = _apply_directional_outline_soft_blocking(
            p_outline=p_outline,
            p_h=p_h,
            p_v=p_v,
            p_wire_max=p_wire_max,
            p_junc_nn=p_junc_nn,
            p_cross_nn=p_cross_nn,
            free_lat=free_lat,
            text_mask_lat=text_mask_lat,
            cost_h=cost_h,
            cost_v=cost_v,
            cost_d=cost_d,
            seam_h=seam_h_nn,
            seam_v=seam_v_nn,
            p_junc=p_junc,
            p_cross=p_cross,
            ink_support=ink_support,
            ink_px=neural_px,
            solid_bin=solid_bin_out,
            raw_dark_px=raw_dark_px,
            crossing_zones=crossing_zones,
            crossing_priors=crossing_priors,
            junction_priors=junction_priors,
            h=h,
            w=w,
            lat_stride=lat_stride,
            stroke_w=stroke_w,
            bg_prob_thr=bg_prob_thr,
            halo_cost=_HALO_COST,
            inf_cost=_INF_COST,
        )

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
        p_outline=p_outline,
        blocked_lat=blocked_lat,
        seam_h_cost=seam_h_nn,
        seam_v_cost=seam_v_nn,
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


def _extract_axis_tracks_from_lattice(
    om_bin: np.ndarray,
    orient: str,
    *,
    h: int,
    w: int,
    stroke_w: float,
) -> List[Tuple[str, float, float, float, float]]:
    """Extract clean merged 1D tracks `(orient, coord_px, s0_px, s1_px, thick_px)` from `om_bin`.

    Uses fast directional `(3 x k_close)` closing + `(1 x k_open)` opening on the lattice
    mask (~1-5 ms even on full sheets), handles slight scan tilt (±1 lattice cell) and
    short/long dash gaps without filling hollow shield-box interiors, and merges collinear
    segments across hollow terminal posts / crossing wires.
    """
    lh, lw = om_bin.shape[:2]
    if lh == 0 or lw == 0 or not np.any(om_bin):
        return []

    work = om_bin if orient == "H" else om_bin.T
    wh, ww = work.shape  # wh = perpendicular dim, ww = axis dim
    axis_px_total = float(w if orient == "H" else h)
    perp_px_total = float(h if orient == "H" else w)
    axis_scale = axis_px_total / float(max(1, ww))
    perp_scale = perp_px_total / float(max(1, wh))
    sw = max(1.2, float(stroke_w))

    # Cap closing width strictly below shield-box min_dim (42px) so hollow shield cans never fill in!
    k_close_px = max(20.0, min(32.0, sw * 10.0))
    k_open_px = max(18.0, min(30.0, sw * 7.5))
    k_close = max(3, min(max(3, ww // 2), int(round(k_close_px / max(1e-3, axis_scale))) | 1))
    k_open = max(3, min(max(3, ww // 2), int(round(k_open_px / max(1e-3, axis_scale)))))

    # 3-row directional close bridges ±1-cell skew along dashes while preserving orthogonal narrowness
    close_h = 3 if wh >= 5 else 1
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((close_h, k_close), dtype=np.uint8))
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, np.ones((1, k_open), dtype=np.uint8))
    if not np.any(opened):
        return []

    max_band_px = max(18.0, sw * 5.0)
    max_band_lat = max(3, int(math.ceil(max_band_px / max(1e-3, perp_scale))))
    min_track_px = max(28.0, sw * 9.0)

    raw_tracks: List[Tuple[float, float, float, float]] = []  # (coord_px, s0_px, s1_px, thick_px)
    n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    for cid in range(1, n_cc):
        x0_l = int(stats[cid, cv2.CC_STAT_LEFT])
        y0_l = int(stats[cid, cv2.CC_STAT_TOP])
        cw_l = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch_l = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if cw_l < k_open:
            continue

        if ch_l <= max_band_lat:
            # Trim exact span using original `work` pixels inside the CC band so morphological
            # close never overshoots true outline endpoints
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
            # Rare tall CC (e.g. two close parallel bands joined at a thick corner): split by row bands
            roi_mask = labels[y0_l : y0_l + ch_l, x0_l : x0_l + cw_l] == cid
            row_counts = np.sum(roi_mask, axis=1)
            active_rows = row_counts >= k_open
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

    if not raw_tracks:
        return []

    # Collinear track merging: bridges wider gaps across hollow terminal posts & labels
    # while keeping distinct neighboring shield boxes separated!
    coord_tol = max(6.0, sw * 2.5)
    short_merge_gap = max(32.0, min(44.0, sw * 12.0))
    long_merge_gap = max(56.0, min(80.0, sw * 22.0))

    raw_tracks.sort(key=lambda t: (t[0], t[1]))
    # Group tracks by close perpendicular coordinate, then sweep left-to-right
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

    # Second pass in case merging extended a span across a third segment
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

    out: List[Tuple[str, float, float, float, float]] = []
    for m in merged:
        coord_f = round(m[0] / m[1], 2)
        s0_f = round(m[2], 2)
        s1_f = round(m[3], 2)
        if (s1_f - s0_f) < min_track_px:
            continue
        # Verify real outline support along the merged track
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
    """Extract wire-preserving pixel outline mask, H/V `dotted_tracks`, and `VecSegment` borders.

    Args:
        p_outline_lat: `(lh, lw)` float32 in `[0, 1]` (or uint8 `[0, 255]`) channel-5 probabilities.
        orig_binary: `(H, W)` binary schematic ink image (`> 0` = foreground ink).
        stride: Lattice downsampling stride (default `2`).
        stroke_w: Estimated schematic wire stroke width in pixels (default `2.0`).
        p_wire_max_lat: Optional `(lh, lw)` max wire probability across H/V/diag channels.
        p_h_lat: Optional `(lh, lw)` horizontal wire probability (`wire_H`).
        p_v_lat: Optional `(lh, lw)` vertical wire probability (`wire_V`).
        prob_thr: Outline probability threshold (default `0.50`).

    Returns:
        `(neural_dotted_mask, dotted_tracks, border_segments)`:
          - `neural_dotted_mask`: `(H, W)` `uint8` `{0, 255}` intersected with `orig_binary > 0`,
            strictly preserving perpendicular crossing solid wires!
          - `dotted_tracks`: `[(orient, coord, s0, s1), ...]` compatible with both
            `external_ports.detect_external_edge_ports` and
            `magnetic_grouping._extract_dashed_shield_boxes`.
          - `border_segments`: `List[VecSegment]` with `role="border"` for `VectorGraph` & previews.
    """
    from backend.vector_decomp.schema import VecSegment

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

    # 1. Upsample `p_outline_lat` to pixel resolution, intersect with `orig_binary > 0`,
    #    and strictly preserve perpendicular crossing solid wires!
    p_out_px = cv2.resize(p_out_f32, (w, h), interpolation=cv2.INTER_LINEAR)
    outline_px = bin_bool & (p_out_px >= thr)

    wire_prot = np.zeros((h, w), dtype=np.bool_)
    p_wmax_px: Optional[np.ndarray] = None
    has_wire_priors = (p_h_lat is not None) or (p_v_lat is not None) or (p_wire_max_lat is not None)
    if p_h_lat is not None:
        p_h_px = cv2.resize(_norm_prob_f32_2d(p_h_lat), (w, h), interpolation=cv2.INTER_LINEAR)
        wire_prot |= p_h_px >= 0.55
        p_wmax_px = p_h_px if p_wmax_px is None else np.maximum(p_wmax_px, p_h_px)
    if p_v_lat is not None:
        p_v_px = cv2.resize(_norm_prob_f32_2d(p_v_lat), (w, h), interpolation=cv2.INTER_LINEAR)
        wire_prot |= p_v_px >= 0.55
        p_wmax_px = p_v_px if p_wmax_px is None else np.maximum(p_wmax_px, p_v_px)
    if p_wire_max_lat is not None:
        pw_px = cv2.resize(_norm_prob_f32_2d(p_wire_max_lat), (w, h), interpolation=cv2.INTER_LINEAR)
        wire_prot |= pw_px >= 0.55
        p_wmax_px = pw_px if p_wmax_px is None else np.maximum(p_wmax_px, pw_px)

    if np.any(wire_prot):
        k3 = np.ones((3, 3), dtype=np.uint8)
        fringe = (cv2.dilate(wire_prot.astype(np.uint8), k3) > 0) & bin_bool
        if p_wmax_px is not None:
            fringe &= p_wmax_px >= 0.35
        wire_prot |= fringe
        outline_px &= ~wire_prot

    # 2. Extract clean H & V tracks on the lattice mask (~1-5 ms!)
    _ = stride  # lattice pixel scale derived directly from `(h, w) / om_bin.shape`
    h_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "H", h=h, w=w, stroke_w=stroke_w)
    v_tracks_full = _extract_axis_tracks_from_lattice(om_bin, "V", h=h, w=w, stroke_w=stroke_w)
    all_tracks_full = h_tracks_full + v_tracks_full

    # Fallback geometric perpendicular-crossing wire protection ONLY when caller omitted wire probs
    if (not has_wire_priors) and all_tracks_full and np.any(outline_px):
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
    from backend.vector_decomp.wire_repair import (
        DottedDashedResult,
        empty_dotted_dashed_result,
        estimate_wire_stroke_width,
    )
    from backend.recognition.wires.schema import compute_lattice_stride

    if orig_binary is None or orig_binary.size == 0:
        return empty_dotted_dashed_result((0, 0))
    if bgr is None and gray is None:
        return None
    pred = get_wire_field_predictor()
    if not is_neural_outlines_enabled(pred):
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
    neural_mask, neural_tracks, neural_borders = extract_neural_outline_tracks_and_mask(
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
    "build_neural_wire_cost_field",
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
