"""Shared thread-safe ONNX Runtime session cache and image normalization helpers.

Used by both ``detector.py`` (YOLOv11n-pose) and ``wire_field_infer.py`` (6-ch
wire-field CNN), plus ``tile_planner.py`` for ``to_gray_uint8``. Imports
``onnxruntime`` lazily on first session/availability call so callers that only
need image conversion never eagerly pull in ORT.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np

_ORT_UNLOADED = object()
_ORT_MOD: Any = _ORT_UNLOADED

SESSION_LOCK = threading.RLock()
_SESSION_CACHE: Dict[Tuple[str, str], Tuple[Any, Dict[str, Any]]] = {}


def get_ort() -> Any:
    """Lazily import and return ``onnxruntime`` (or ``None`` if not installed)."""
    global _ORT_MOD
    if _ORT_MOD is _ORT_UNLOADED:
        with SESSION_LOCK:
            if _ORT_MOD is _ORT_UNLOADED:
                try:
                    import onnxruntime as ort_mod
                except ImportError:  # pragma: no cover - runtime .venv includes onnxruntime
                    ort_mod = None
                _ORT_MOD = ort_mod
    return _ORT_MOD


def is_onnxruntime_available() -> bool:
    """Return True iff ``onnxruntime`` can be imported in this environment."""
    return get_ort() is not None


def parse_input_dtype(inp: Any) -> Any:
    """Resolve numpy input dtype (float16 vs float32) from an ONNX NodeArg."""
    input_type = getattr(inp, "type", None) or "tensor(float)"
    return np.float16 if "float16" in str(input_type) else np.float32


def input_supports_dynamic_batch(inp: Any) -> bool:
    """Return True iff a 4D ONNX input tensor declares a dynamic batch axis."""
    in_shape = getattr(inp, "shape", None)
    if not in_shape or len(in_shape) != 4:
        return False
    bdim = in_shape[0]
    return bdim is None or isinstance(bdim, str) or (isinstance(bdim, int) and bdim <= 0)


def get_or_create_session(
    weights_path: Path,
    *,
    namespace: str = "default",
    build_meta: Optional[Callable[[Any, Path], Dict[str, Any]]] = None,
    intra_op_num_threads: int = 4,
    inter_op_num_threads: int = 1,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Thread-safely load and cache an ``onnxruntime.InferenceSession`` on CPUExecutionProvider."""
    ort = get_ort()
    if ort is None:
        return None
    resolved = Path(weights_path).resolve()
    if not resolved.is_file():
        return None
    key = (namespace, str(resolved))
    with SESSION_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = int(intra_op_num_threads)
        sess_opts.inter_op_num_threads = int(inter_op_num_threads)

        session = ort.InferenceSession(
            str(resolved),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        if build_meta is not None:
            meta = build_meta(session, resolved)
        else:
            inp = session.get_inputs()[0]
            out = session.get_outputs()[0]
            meta = {
                "input_name": inp.name,
                "output_name": out.name,
                "input_dtype": parse_input_dtype(inp),
                "supports_dynamic_batch": input_supports_dynamic_batch(inp),
                "model_name": resolved.name,
                "weights_path": str(resolved),
            }
        _SESSION_CACHE[key] = (session, meta)
        return session, meta


def clear_session_cache(namespace: Optional[str] = None) -> None:
    """Thread-safely clear cached ONNX Runtime sessions (all or one namespace)."""
    with SESSION_LOCK:
        if namespace is None:
            _SESSION_CACHE.clear()
            return
        stale = [k for k in _SESSION_CACHE if k[0] == namespace]
        for k in stale:
            del _SESSION_CACHE[k]


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize an OpenCV image (BGR, BGRA, or Grayscale) to 3-channel uint8 RGB."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 3:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError(f"Unsupported image shape for RGB conversion: {image.shape}")
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Normalize an OpenCV image (BGR, BGRA, or Grayscale) to 2D uint8 grayscale."""
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 1:
        gray = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")
    return gray if gray.dtype == np.uint8 else np.clip(gray, 0, 255).astype(np.uint8)


__all__ = [
    "SESSION_LOCK",
    "clear_session_cache",
    "get_or_create_session",
    "get_ort",
    "input_supports_dynamic_batch",
    "is_onnxruntime_available",
    "parse_input_dtype",
    "to_gray_uint8",
    "to_rgb",
]
