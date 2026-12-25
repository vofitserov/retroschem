"""Shared thread-safe ONNX Runtime session cache and image normalization helpers.

Stage: Shared ONNX Runtime Infrastructure (used by Stage 0 ``tile_planner.py``,
Stage 3 ``detector.py`` YOLOv11n-pose, and Stage 4/5 ``wire_field_infer.py``
6-ch wire-field CNN). Imports ``onnxruntime`` lazily on first session or
availability call so callers that only need image conversion never eagerly
pull in ORT.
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
    """Lazily import and cache ``onnxruntime`` under a thread-safe double-checked lock.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: None (reads/updates module-level ``_ORT_MOD`` guarded by ``SESSION_LOCK``).
    Outputs: Imported ``onnxruntime`` module, or ``None`` if not installed.
    """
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
    """Check whether ``onnxruntime`` can be imported in the active runtime environment.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: None.
    Outputs: ``True`` if ``get_ort()`` succeeds, else ``False``.
    """
    return get_ort() is not None


def parse_input_dtype(inp: Any) -> Any:
    """Resolve the NumPy input dtype (``float16`` vs ``float32``) from an ONNX NodeArg.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: ``inp`` ONNX Runtime ``NodeArg`` exposing ``.type`` (defaults to ``"tensor(float)"``).
    Outputs: ``np.float16`` if ``"float16"`` appears in ``inp.type``, else ``np.float32``.
    """
    input_type = getattr(inp, "type", None) or "tensor(float)"
    return np.float16 if "float16" in str(input_type) else np.float32


def input_supports_dynamic_batch(inp: Any) -> bool:
    """Check whether a 4D NCHW ONNX input tensor declares a dynamic batch axis.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: ``inp`` ONNX Runtime ``NodeArg`` exposing ``.shape``.
    Outputs: ``True`` if ``inp.shape`` has rank 4 and axis 0 is ``None``, symbolic ``str``, or ``<= 0``.
    """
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
    """Thread-safely load and cache a CPU ``onnxruntime.InferenceSession`` and metadata.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: ``weights_path`` ONNX file path, ``namespace`` cache bucket, optional
        ``build_meta(session, resolved)`` metadata builder, and ORT thread counts
        (``intra_op_num_threads``, ``inter_op_num_threads``).
    Outputs: ``(session, meta)`` tuple cached in ``_SESSION_CACHE``, or ``None`` if
        ``onnxruntime`` or the resolved weights file is unavailable.
    """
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
    """Thread-safely evict cached ONNX Runtime sessions for one or all namespaces.

    Stage: Shared ONNX Runtime Infrastructure.
    Inputs: ``namespace`` optional cache bucket key (``None`` clears every cached session).
    Outputs: ``None``; mutates module-level ``_SESSION_CACHE`` in place.
    """
    with SESSION_LOCK:
        if namespace is None:
            _SESSION_CACHE.clear()
            return
        stale = [k for k in _SESSION_CACHE if k[0] == namespace]
        for k in stale:
            del _SESSION_CACHE[k]


def to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize a BGR, BGRA, or grayscale OpenCV image to 3-channel ``uint8`` RGB.

    Stage: Shared ONNX Runtime Infrastructure (Image Normalization).
    Inputs: ``image`` ndarray of shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)`` (BGR),
        or ``(H, W, 4)`` (BGRA) in ``orig_px``/``work_px``/``tile_px``.
    Outputs: ``(H, W, 3)`` ``uint8`` RGB ndarray (raises ``ValueError`` on unsupported shapes).
    """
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
    """Normalize a BGR, BGRA, or grayscale OpenCV image to 2D ``uint8`` grayscale.

    Stage: Shared ONNX Runtime Infrastructure (Image Normalization).
    Inputs: ``image`` ndarray of shape ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)`` (BGR),
        or ``(H, W, 4)`` (BGRA) in ``orig_px``/``work_px``/``tile_px``.
    Outputs: ``(H, W)`` ``uint8`` grayscale ndarray (raises ``ValueError`` on unsupported shapes).
    """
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
