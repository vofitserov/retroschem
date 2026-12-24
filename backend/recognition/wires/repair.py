"""
Non-wire outline result container, wire stroke-width estimation, and 2D halftone
stipple dot detection for vintage analog schematics.

Runtime non-wire outline segmentation (dash-dot PCB dividers, dashed RF/IF shield
cans, dotted module frames, voltage callout boxes, and bold borders) is performed
by the 6-channel neural `wire_field.onnx` model (`backend.recognition.wires.neural_outlines`).
The legacy offline 1D heuristic outline detector lives in `training/datagen/synth/outline_teacher.py`
for reproducible dataset distillation.

Public API:
  - DottedDashedResult
  - empty_dotted_dashed_result(shape) -> DottedDashedResult
  - estimate_wire_stroke_width(binary) -> float
  - find_2d_stipple_dot_ids(...) -> Set[int]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from scipy.spatial import cKDTree

from backend.common.geometry import stroke_width
from backend.recognition.core.vector_graph import VecSegment


@dataclass
class DottedDashedResult:
    """Result of dotted, short/medium/bold dashed, dash-dot, or neural outline detection."""

    mask: np.ndarray  # uint8 (H, W), 255 = non-wire outline ink only (preserves crossing wires)
    border_segments: List[VecSegment] = field(default_factory=list)
    tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)  # (orient, coord, lo, hi)
    counts_by_kind: Dict[str, int] = field(
        default_factory=lambda: {"dotted": 0, "dashed": 0, "dash_dot": 0}
    )


def empty_dotted_dashed_result(shape: Sequence[int]) -> DottedDashedResult:
    """Return an empty `DottedDashedResult` matching `(H, W)`."""
    h, w = int(shape[0]), int(shape[1])
    return DottedDashedResult(mask=np.zeros((h, w), dtype=np.uint8))


def estimate_wire_stroke_width(binary: np.ndarray) -> float:
    """Wire-tuned stroke width (65th percentile of distance transform)."""
    return stroke_width(binary, percentile=65, offset=-0.6, lo=1.0, hi=6.0, default=1.8, mask_size=5)


def find_2d_stipple_dot_ids(
    tiny_ids: Sequence[int],
    tiny_pts: Sequence[Tuple[float, float]],
    radius: float = 26.0,
    *,
    min_neighbors: int = 4,
    min_span: float = 7.0,
    min_total: int = 6,
) -> Set[int]:
    """
    Identify tiny dot CCs belonging to a 2D halftone stipple shading cloud
    (>= `min_neighbors` tiny dots within `radius` spanning >= `min_span` px in BOTH X and Y)
    so 2D stipple is cleanly stripped in preprocessing and never mistaken for a 1D dotted line.
    """
    if len(tiny_ids) < min_total:
        return set()

    pts = np.asarray(tiny_pts, dtype=np.float32)
    tree = cKDTree(pts)
    nbr_lists = tree.query_ball_point(pts, r=float(radius))
    stipple_ids: Set[int] = set()
    for idx, js in enumerate(nbr_lists):
        if len(js) < min_neighbors:
            continue
        sub = pts[js]
        if (
            float(sub[:, 0].max() - sub[:, 0].min()) >= min_span
            and float(sub[:, 1].max() - sub[:, 1].min()) >= min_span
        ):
            stipple_ids.add(tiny_ids[idx])
    return stipple_ids


__all__ = [
    "DottedDashedResult",
    "empty_dotted_dashed_result",
    "estimate_wire_stroke_width",
    "find_2d_stipple_dot_ids",
]
