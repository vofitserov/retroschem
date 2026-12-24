"""Core typed data model, coordinate frames, frozen config, and stage context."""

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

__all__ = [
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
    "VerifierFlags",
]
