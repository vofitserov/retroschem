"""
Vector-first analog schematic decomposition package.

Pipeline stages:
1. vectorizer.py         - Raster-to-vector line/polyline/arc/circle/rect/triangle extraction
2. element_classifier.py - Vector-based analog component classifier (R, C, BJT/FET, Diode, OpAmp, IC, GND)
3. magnetic_detector.py  - Dedicated coil, antenna, and multi-coil transformer grouping detector
4. ocr_annotator.py      - Text extraction + joint component annotation (RefDes, Value, Part Number)
"""

from .schema import (
    AnnotatedTextToken,
    DetectedElement,
    VecArc,
    VecCircle,
    VecJunction,
    VecPolyline,
    VecRect,
    VecSegment,
    VecTriangle,
    VectorGraph,
)

__all__ = [
    "AnnotatedTextToken",
    "DetectedElement",
    "VecArc",
    "VecCircle",
    "VecJunction",
    "VecPolyline",
    "VecRect",
    "VecSegment",
    "VecTriangle",
    "VectorGraph",
]
