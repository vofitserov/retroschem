"""Core typed data model, coordinate frames, frozen config, and stage context.

Stage: Core Shared Types/Frames (Package Re-exports).
Re-exports configuration dataclasses, coordinate transforms, canonical recognition
types, vector graph primitives, and stage execution context without importing
heavy CV or ONNX dependencies.
"""

from __future__ import annotations

from .config import (
    DEFAULT_GRID_OFFSET,
    DEFAULT_GRID_STEP,
    DEFAULT_LARGE_SHEET_MIN_PX,
    DEFAULT_REF_SYM_PX,
    DEFAULT_TILE_MAX_PX,
    DEFAULT_TILE_MIN_PX,
    DEFAULT_TILE_OVERLAP,
    PipelineConfig,
    VerifierFlags,
)
from .context import (
    DegradationEvent,
    StageContext,
    StageDegradationError,
)
from .frames import (
    CoordFrames,
    TileFrame,
)
from .types import (
    CoilInfo,
    Element,
    IcInfo,
    Junction,
    LabelInfo,
    Pin,
    PolarityInfo,
    RecognitionResult,
    SheetState,
    TileMasks,
    TileResult,
    TileSpec,
)
from .vector_graph import (
    AnnotatedTextToken,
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
    "CoilInfo",
    "CoordFrames",
    "DEFAULT_GRID_OFFSET",
    "DEFAULT_GRID_STEP",
    "DEFAULT_LARGE_SHEET_MIN_PX",
    "DEFAULT_REF_SYM_PX",
    "DEFAULT_TILE_MAX_PX",
    "DEFAULT_TILE_MIN_PX",
    "DEFAULT_TILE_OVERLAP",
    "DegradationEvent",
    "Element",
    "IcInfo",
    "Junction",
    "LabelInfo",
    "Pin",
    "PipelineConfig",
    "PolarityInfo",
    "RecognitionResult",
    "SheetState",
    "StageContext",
    "StageDegradationError",
    "TileFrame",
    "TileMasks",
    "TileResult",
    "TileSpec",
    "VecArc",
    "VecCircle",
    "VecJunction",
    "VecPolyline",
    "VecRect",
    "VecSegment",
    "VecTriangle",
    "VectorGraph",
    "VerifierFlags",
]
