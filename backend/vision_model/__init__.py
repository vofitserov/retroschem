"""Pure offline ONNX vision inference package (zero recognition/OCR dependencies).

Provides zero-PyTorch ONNX Runtime symbol/keypoint/junction/crossing inference
(`detector`, `tiler`, `tile_planner`, `tile_stitcher`, `scale_norm`), 6-channel
wire-field inference (`wire_field_infer`), and the pure-stdlib detection schema
(`schema`).
"""

from __future__ import annotations

import importlib
from typing import Any

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    COMPONENT_CLASS_IDS,
    COMPONENT_CLASS_NAMES,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    ID_TO_CLASS,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    KPT_SHAPE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
    TRANSFORMER_CLASS_ID,
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
    infer_port_side,
)

_LAZY_EXPORTS = {
    # Detector
    "DEFAULT_IMGSZ": ("backend.vision_model.detector", "DEFAULT_IMGSZ"),
    "DEFAULT_WEIGHTS_PATH": ("backend.vision_model.detector", "DEFAULT_WEIGHTS_PATH"),
    "VisionDetector": ("backend.vision_model.detector", "VisionDetector"),
    "clear_session_cache": ("backend.vision_model.detector", "clear_session_cache"),
    "detect_schematic": ("backend.vision_model.detector", "detect_schematic"),
    "get_detector": ("backend.vision_model.detector", "get_detector"),
    "infer_rotation_from_keypoints": ("backend.vision_model.tile_geometry", "infer_rotation_from_keypoints"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy ONNX detector symbols on first attribute access (PEP 562).

    Stage: Shared ONNX Runtime Infrastructure (Package Facade).
    Inputs: Requested attribute `name` string from `_LAZY_EXPORTS`.
    Outputs: Resolved attribute value cached into module globals; raises `AttributeError` if unknown.
    """
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    """Return sorted public and already-bound symbol names for `backend.vision_model`.

    Stage: Shared ONNX Runtime Infrastructure (Package Facade).
    Inputs: None.
    Outputs: Sorted list of exported attribute names.
    """
    return sorted(set(globals()) | set(__all__))

__all__ = [
    # Schema
    "CAP_PLUS_CLASS_ID",
    "CLASS_NAMES",
    "CLASS_PIN_COUNT",
    "CLASS_PIN_NAMES",
    "CLASS_TO_ID",
    "COMPONENT_CLASS_IDS",
    "COMPONENT_CLASS_NAMES",
    "CROSSING_CLASS_ID",
    "CRYSTAL_CLASS_ID",
    "EXT_PORT_CLASS_ID",
    "IC_PIN_CLASS_ID",
    "ID_TO_CLASS",
    "JUNCTION_CLASS_ID",
    "KPT_DIMS",
    "KPT_SHAPE",
    "NUM_CLASSES",
    "NUM_KEYPOINTS",
    "SWITCH_PIN_CLASS_ID",
    "TRANSFORMER_CLASS_ID",
    "VisionCapPlus",
    "VisionCrossing",
    "VisionDetection",
    "VisionJunction",
    "VisionKeypoint",
    "VisionResult",
    "infer_port_side",
    # Detector
    "DEFAULT_IMGSZ",
    "DEFAULT_WEIGHTS_PATH",
    "VisionDetector",
    "clear_session_cache",
    "detect_schematic",
    "get_detector",
    "infer_rotation_from_keypoints",
]
