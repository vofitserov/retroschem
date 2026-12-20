"""
Vector-first analog schematic decomposition package.

Pipeline stages:
1. vectorizer.py         - Raster-to-vector line/polyline/arc/circle/rect/triangle extraction
2. layers.py             - Layered decomposition (background, text, YOLO components, lines, labeling)
3. ports.py              - Wire port detection for component bounding boxes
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
