"""
Shared vector schema and auxiliary geometry/physics verifiers.

Core staged schematic recognition lives in ``backend.recognition`` and OCR lives
in ``backend.ocr``. This package holds leaf vector dataclasses (``schema.py``)
and specialized pixel/geometry helpers (``diode_verifier.py``, ``ic_geometry.py``,
``magnetic_grouping.py``, ``modules.py``, ``transistor_arrow.py``,
``transistor_pins.py``, ``vectorizer.py``, ``wire_repair.py``).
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
