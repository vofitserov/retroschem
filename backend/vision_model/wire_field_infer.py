"""
Zero-PyTorch ONNX Runtime inference, session caching, and tiled 6-channel
streaming for Stage 4/5 ``wire_field.onnx``.

Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference).
Strictly pure ONNX inference layer: depends ONLY on Python stdlib + numpy + cv2 +
``backend.vision_model.onnx_runtime`` (zero ``backend.recognition`` imports, zero
PyTorch, zero deferred imports).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model.onnx_runtime import (
    SESSION_LOCK as _SESSION_LOCK,
    clear_session_cache as _clear_shared_session_cache,
    get_or_create_session as _get_shared_session,
    input_supports_dynamic_batch as _input_supports_dynamic_batch,
    is_onnxruntime_available as _is_onnxruntime_available,
    parse_input_dtype as _parse_input_dtype,
    to_rgb as _to_rgb_u8,
)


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

_WIRE_FIELD_CACHE_NS: str = "wire_field"
_DEFAULT_PREDICTOR: Optional["WireFieldPredictor"] = None


# ---------------------------------------------------------------------------
# Path & ONNX Runtime Session Management
# ---------------------------------------------------------------------------

def resolve_wire_field_weights_path(weights_path: Optional[str | Path] = None) -> Path:
    """Resolve the ``wire_field.onnx`` path with precedence: explicit arg > env var > default.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Configuration).
    Inputs: Optional explicit ``weights_path``; consults ``RETROSCHEM_WIRE_FIELD_WEIGHTS``
        (``""``/``"off"``/``"none"``/``"0"``/``"false"`` maps to a sentinel non-existent path).
    Outputs: Resolved ``Path`` to candidate ONNX weights file.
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
    """Check whether ONNX Runtime is importable and ``wire_field.onnx`` exists on disk.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Configuration).
    Inputs: Optional ``weights_path`` forwarded to ``resolve_wire_field_weights_path``.
    Outputs: ``True`` iff ORT is available and the resolved weights file exists.
    """
    if not _is_onnxruntime_available():
        return False
    return resolve_wire_field_weights_path(weights_path).is_file()


def get_neural_outlines_mode() -> str:
    """Read and normalize the ``RETROSCHEM_NEURAL_OUTLINES`` environment flag.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Configuration).
    Inputs: None (reads ``os.environ["RETROSCHEM_NEURAL_OUTLINES"]``, default ``"auto"``).
    Outputs: Normalized mode string: ``"auto"``, ``"on"``, or ``"off"``.
    """
    raw = os.environ.get(NEURAL_OUTLINES_ENV, "auto").strip().lower()
    if raw in ("off", "0", "false", "none"):
        return "off"
    if raw in ("on", "1", "true", "force"):
        return "on"
    return "auto"


def is_neural_outlines_enabled(predictor: Optional["WireFieldPredictor"] = None) -> bool:
    """Check whether 6-channel neural outline inference (channel 5) is active at runtime.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Configuration).
    Inputs: Optional ``predictor`` (defaults to singleton via ``get_wire_field_predictor()``);
        checks ``RETROSCHEM_WIRE_FIELD`` and ``RETROSCHEM_NEURAL_OUTLINES`` env flags.
    Outputs: ``True`` iff not disabled by env and predictor is available with ``out_channels >= 6``.
    """
    wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()
    if wf_mode in ("off", "0", "false", "none"):
        return False
    if get_neural_outlines_mode() == "off":
        return False
    pred = predictor if predictor is not None else get_wire_field_predictor()
    return bool(pred.is_available() and pred.has_outline_channel)


def _build_wire_field_meta(session: Any, resolved: Path) -> Dict[str, Any]:
    """Inspect a wire-field ONNX session and extract normalized runtime metadata.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Session Management).
    Inputs: ``session`` ``onnxruntime.InferenceSession`` and ``resolved`` weights ``Path``.
    Outputs: Metadata dict with tensor names, ``input_dtype``, ``supports_dynamic_batch``,
        ``out_channels`` (5 or 6 when statically known), ``model_name``, and ``weights_path``.
    """
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    out_shape = out.shape
    out_channels: Optional[int] = None
    if len(out_shape) >= 2 and isinstance(out_shape[1], (int, np.integer)) and int(out_shape[1]) > 0:
        out_channels = int(out_shape[1])
    return {
        "input_name": inp.name,
        "output_name": out.name,
        "input_dtype": _parse_input_dtype(inp),
        "supports_dynamic_batch": _input_supports_dynamic_batch(inp),
        "out_channels": out_channels,
        "model_name": resolved.name,
        "weights_path": str(resolved),
    }


def _get_or_create_session(weights_path: Path) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Thread-safely load and cache a wire-field ``onnxruntime.InferenceSession``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Session Management).
    Inputs: ``weights_path`` path to ``wire_field.onnx``.
    Outputs: ``(session, meta)`` tuple cached under ``_WIRE_FIELD_CACHE_NS``, or ``None``.
    """
    return _get_shared_session(
        weights_path,
        namespace=_WIRE_FIELD_CACHE_NS,
        build_meta=_build_wire_field_meta,
    )


def reset_wire_field_cache() -> None:
    """Evict cached wire-field ONNX sessions and reset the lazy singleton predictor.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Session Management).
    Inputs: None (acquires ``_SESSION_LOCK``).
    Outputs: ``None``; clears ``_WIRE_FIELD_CACHE_NS`` cache and resets ``_DEFAULT_PREDICTOR``.
    """
    global _DEFAULT_PREDICTOR
    with _SESSION_LOCK:
        _clear_shared_session_cache(_WIRE_FIELD_CACHE_NS)
        _DEFAULT_PREDICTOR = None


clear_wire_field_cache = reset_wire_field_cache


# ---------------------------------------------------------------------------
# Image, Feather & Rolling-Strip Helpers
# ---------------------------------------------------------------------------

def _normalize_body_mask_f32(comp_body_mask: Optional[np.ndarray], h: int, w: int) -> np.ndarray:
    """Normalize an optional component-body mask to ``(h, w)`` ``float32`` in ``[0.0, 1.0]``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Input Preprocessing).
    Inputs: Optional 2D/3D ``comp_body_mask`` (bool, ``0..1``, or ``0..255``) and target
        image dimensions ``(h, w)`` in ``work_px``/``tile_px``.
    Outputs: ``(h, w)`` ``float32`` mask scaled and clipped to ``[0.0, 1.0]`` (zeros if ``None``).
    """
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
    """Apply numerically stable sigmoid to float32 logits clipped to ``[-40.0, 40.0]``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Output Decoding).
    Inputs: ``logits`` ndarray of arbitrary shape in raw ONNX output space.
    Outputs: ``float32`` probability array of identical shape in ``(0, 1)``.
    """
    x = np.clip(logits.astype(np.float32, copy=False), -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32, copy=False)


def _tile_origins(total: int, tile_size: int, overlap: int) -> List[int]:
    """Compute sorted unique 1D tile start coordinates covering ``[0, total)``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: Axis span ``total`` in input px, ``tile_size`` in px, and ``overlap`` in px.
    Outputs: Ascending list of integer tile origins ending at ``max(0, total - tile_size)``.
    """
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
    """Build a border-aware 1D raised-cosine (Hann) feather weight vector in ``[eps, 1.0]``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: Output tile axis ``length``, interior ramp widths ``(ramp_start, ramp_end)``
        in output lattice cells (0 on outer sheet edges), and minimum floor ``eps``.
    Outputs: 1D ``float32`` feather weight vector of shape ``(length,)``.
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
    """Resize a ``(C, H, W)`` float32 probability tensor channel-wise to ``(C, out_h, out_w)``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: ``probs`` ``(C, H, W)`` ``float32`` array and target lattice dims ``(out_h, out_w)``
        (uses ``INTER_AREA`` when downsampling and ``INTER_LINEAR`` when upsampling).
    Outputs: ``(C, out_h, out_w)`` ``float32`` probability array.
    """
    if probs.shape[1] == out_h and probs.shape[2] == out_w:
        return probs
    interp = cv2.INTER_AREA if (out_h < probs.shape[1] or out_w < probs.shape[2]) else cv2.INTER_LINEAR
    out = np.empty((probs.shape[0], out_h, out_w), dtype=np.float32)
    for c in range(probs.shape[0]):
        out[c] = cv2.resize(probs[c], (out_w, out_h), interpolation=interp)
    return out


_resize_probs_5ch = _resize_probs


def rot90_wire_field_probs(probs: np.ndarray, k: int = 1) -> np.ndarray:
    """Rotate ``(C, H, W)`` wire-field maps by ``k * 90°`` CCW, swapping H/V channels on odd ``k``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Orientation Utility).
    Inputs: ``probs`` ``(C, H, W)`` wire-field tensor (ch0=``wire_H``, ch1=``wire_V``) and
        quarter-turn count ``k``.
    Outputs: Contiguous rotated ``(C, H', W')`` array with channels 0 and 1 swapped when ``k % 2 == 1``.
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
    """Map an input pixel span ``[p0, p1)`` onto clamped output lattice indices ``[o0, o1)``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: Input span ``(p0, p1)`` in ``work_px``, full input extent ``total_px``, and
        strided output lattice extent ``total_out``.
    Outputs: Non-empty clamped ``(o0, o1)`` index pair in ``[0, total_out]``.
    """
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
    """Grow or shift the rolling row-strip accumulator to cover output rows through ``ry1``.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: Current strip state ``(strip_y0, strip_h, strip_acc, strip_wgt)``, target row
        span ``(ry0, ry1)`` in output lattice coords, optional channel count ``n_ch``, and ``out_w``.
    Outputs: Updated ``(new_y0, new_h, next_acc, next_wgt)`` preserving overlapping rows.
    """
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
    """Normalize and quantize finalized rolling-strip rows into ``out_u8`` and compact the strip.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Tiled Streaming).
    Inputs: Mutable ``out_u8`` ``(C, out_h, out_w)`` target array, current strip state
        ``(strip_y0, strip_h, strip_acc, strip_wgt)``, exclusive ``flush_end`` row, ``n_ch``, and ``out_w``.
    Outputs: Compacted ``(next_y0, rem_h, next_acc, next_wgt)``; writes ``uint8`` rows
        ``[strip_y0, flush_end)`` into ``out_u8`` in place.
    """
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
        """Initialize predictor with a lazy ONNX weights path or an injected inference session.

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Predictor Setup).
        Inputs: Optional ``weights_path`` or pre-built ``session`` plus optional tensor
            metadata overrides (``input_name``, ``output_name``, ``input_dtype``,
            ``supports_dynamic_batch``, ``out_channels``).
        Outputs: ``None``; initializes lazy session configuration without running inference.
        """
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
        """Derive normalized session metadata for a caller-injected or mock ONNX session.

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Predictor Setup).
        Inputs: Injected ``session`` object and optional explicit overrides for tensor names,
            ``input_dtype``, ``supports_dynamic_batch``, and ``out_channels``.
        Outputs: Metadata dict matching ``_build_wire_field_meta`` schema.
        """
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
                    in_dtype = _parse_input_dtype(inps[0])
                if dyn_b is None:
                    dyn_b = _input_supports_dynamic_batch(inps[0])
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
        """Resolve the active ``wire_field.onnx`` path for this predictor instance.

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Configuration).
        Inputs: ``self._explicit_weights`` (falls back to env var / default path).
        Outputs: Resolved ``Path`` to the ONNX weights file.
        """
        return resolve_wire_field_weights_path(self._explicit_weights)

    def is_available(self) -> bool:
        """Check whether an injected session or on-disk ONNX weights + ORT are available.

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Availability).
        Inputs: ``self`` (injected session or ``self.weights_path``).
        Outputs: ``True`` if inference can be executed, else ``False``.
        """
        if self._injected_session is not None:
            return True
        if not _is_onnxruntime_available():
            return False
        return self.weights_path.is_file()

    def _get_session_and_meta(self) -> Tuple[Any, Dict[str, Any]]:
        """Retrieve the injected or cached ``(session, meta)`` pair, raising if unavailable.

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Session Management).
        Inputs: ``self`` (injected session or ``self.weights_path``).
        Outputs: ``(session, meta)`` tuple (raises ``FileNotFoundError`` when missing).
        """
        if self._injected_session is not None and self._injected_meta is not None:
            return self._injected_session, self._injected_meta
        res = _get_or_create_session(self.weights_path)
        if res is None:
            raise FileNotFoundError(
                f"Wire-field ONNX weights unavailable at {self.weights_path} "
                f"(onnxruntime installed: {_is_onnxruntime_available()})."
            )
        return res

    @property
    def out_channels(self) -> int:
        """Inspect or probe the ONNX output channel count (5 legacy, 6 with outline, 0 unavailable).

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Availability).
        Inputs: ``self`` (runs one ``32x32`` zero probe if output shape is dynamic).
        Outputs: Integer channel count (caches discovered count in ``meta["out_channels"]``).
        """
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
        """Check whether the loaded wire-field model outputs channel 5 (``non_wire_outline``).

        Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Availability).
        Inputs: ``self.out_channels``.
        Outputs: ``True`` iff ``self.out_channels >= 6``.
        """
        return self.out_channels >= 6

    def _prepare_tile_tensor(
        self,
        rgb_u8: np.ndarray,
        body_f32: np.ndarray,
        input_dtype: Any,
    ) -> Tuple[np.ndarray, int, int]:
        """Pad RGB and component-body mask to multiples of 32 and pack a ``(1, 4, Hp, Wp)`` tensor.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Input Preprocessing).
    Inputs: ``rgb_u8`` ``(H, W, 3)`` ``uint8`` RGB crop in ``tile_px``, ``body_f32``
        ``(H, W)`` ``float32`` body mask in ``[0, 1]``, and target ``input_dtype``.
    Outputs: ``(tensor, hp, wp)`` with 4-channel normalized NCHW tensor (RGB/255 + body mask)
        and padded dimensions ``(hp, wp)``.
    """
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
        """Execute one or more ``(1, 4, Hp, Wp)`` tile tensors and return sigmoid probabilities.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Batched Inference).
    Inputs: ``session``, ``meta``, and ``tensors`` sequence of 4-channel NCHW tile arrays
        (concatenates into one batch when dynamic batching is supported and shapes match).
    Outputs: List of ``(C, Hp//2, Wp//2)`` ``float32`` sigmoid probability tensors.
    """
        if not tensors:
            return []
        in_name = meta["input_name"]
        out_name = meta["output_name"]
        if len(tensors) == 1 or not meta.get("supports_dynamic_batch", False):
            return [_sigmoid_f32(session.run([out_name], {in_name: t})[0][0]) for t in tensors]

        shape0 = tensors[0].shape[2:]
        if all(t.shape[2:] == shape0 for t in tensors):
            batch = np.concatenate(tensors, axis=0)
            probs_batch = _sigmoid_f32(session.run([out_name], {in_name: batch})[0])
            return [probs_batch[i] for i in range(probs_batch.shape[0])]

        return [_sigmoid_f32(session.run([out_name], {in_name: t})[0][0]) for t in tensors]

    def predict_tile(
        self,
        bgr: np.ndarray,
        comp_body_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict half-resolution C-channel wire-field probabilities for a single tile crop.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Single-Tile Inference).
    Inputs: ``bgr`` ``(H, W[, C])`` OpenCV crop in ``tile_px``/``work_px`` and optional
        ``comp_body_mask`` ``(H, W)`` mask.
    Outputs: Contiguous ``(C, max(1, H//2), max(1, W//2))`` ``float32`` probabilities in
        ``(0, 1)`` where ``C`` is 5 or 6 (caches ``meta["out_channels"]`` if unknown).
    """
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
        """Run Hann-feathered tiled inference streaming row-strips into one global ``uint8`` map.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Full-Sheet Streaming).
    Inputs: ``bgr`` ``(H, W[, C])`` schematic image in ``work_px``, optional
        ``comp_body_mask``, ``tile_size`` (rounded up to multiple of 32), ``overlap`` px,
        ``batch_size``, and ``out_stride`` (>= 2) downsampling factor.
    Outputs: Global ``(C, H//out_stride, W//out_stride)`` ``uint8`` probability map scaled
        to ``[0, 255]`` where ``C`` is 5 or 6.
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

    predict_full_sheet = predict_full_image


def get_wire_field_predictor(weights_path: Optional[str | Path] = None) -> WireFieldPredictor:
    """Return the process-wide lazy ``WireFieldPredictor`` singleton or a custom-path instance.

    Stage: Stage 4/5 (Pure ONNX 6-Channel Wire Field Inference — Public Entry Point).
    Inputs: Optional ``weights_path`` override (``None`` returns thread-safe singleton).
    Outputs: Configured ``WireFieldPredictor`` instance.
    """
    global _DEFAULT_PREDICTOR
    if weights_path is not None:
        return WireFieldPredictor(weights_path=weights_path)
    with _SESSION_LOCK:
        if _DEFAULT_PREDICTOR is None:
            _DEFAULT_PREDICTOR = WireFieldPredictor()
        return _DEFAULT_PREDICTOR


__all__ = [
    "DEFAULT_WIRE_FIELD_WEIGHTS",
    "NEURAL_OUTLINES_ENV",
    "NUM_WIRE_FIELD_CHANNELS",
    "SUPPORTED_WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS",
    "WIRE_FIELD_CHANNELS_5CH",
    "WIRE_FIELD_WEIGHTS_ENV",
    "WireFieldPredictor",
    "_feather_1d",
    "_normalize_body_mask_f32",
    "_resize_probs",
    "_resize_probs_5ch",
    "_sigmoid_f32",
    "_tile_origins",
    "_to_rgb_u8",
    "clear_wire_field_cache",
    "get_neural_outlines_mode",
    "get_wire_field_predictor",
    "is_neural_outlines_enabled",
    "is_wire_field_available",
    "reset_wire_field_cache",
    "resolve_wire_field_weights_path",
    "rot90_wire_field_probs",
]
