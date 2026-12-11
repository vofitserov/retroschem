"""
Offline YOLOv11n-pose vision recognition + hybrid vector/OCR fusion package.

Provides zero-PyTorch ONNX Runtime inference (`VisionDetector`), unified class
& pin-keypoint schema (`schema`), and hybrid vision+vector+OCR fusion (`fusion`).
"""

from __future__ import annotations

from backend.vision_model.schema import (
    CLASS_NAMES,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    CLASS_TO_ID,
    COMPONENT_CLASS_IDS,
    COMPONENT_CLASS_NAMES,
    CROSSING_CLASS_ID,
    ID_TO_CLASS,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    KPT_SHAPE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
    infer_port_side,
)
from backend.vision_model.detector import (
    DEFAULT_IMGSZ,
    DEFAULT_WEIGHTS_PATH,
    VisionDetector,
    clear_session_cache,
    detect_schematic,
    get_detector,
    infer_rotation_from_keypoints,
)
from backend.vision_model.fusion import (
    FusionResult,
    fuse_vision_and_vector,
)

__all__ = [
    # Schema
    "CLASS_NAMES",
    "CLASS_PIN_COUNT",
    "CLASS_PIN_NAMES",
    "CLASS_TO_ID",
    "COMPONENT_CLASS_IDS",
    "COMPONENT_CLASS_NAMES",
    "CROSSING_CLASS_ID",
    "ID_TO_CLASS",
    "JUNCTION_CLASS_ID",
    "KPT_DIMS",
    "KPT_SHAPE",
    "NUM_CLASSES",
    "NUM_KEYPOINTS",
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
    # Fusion
    "FusionResult",
    "fuse_vision_and_vector",
]
