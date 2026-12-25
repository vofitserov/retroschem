"""Non-wire outline container, wire stroke-width estimation, and 2D stipple detection.

Algorithm stage: Stage 4 (Neural Non-Wire Outlines) and Stage 5 (Wire Tracing —
Preprocessing) operating in the ``work_px`` pixel coordinate frame.

Runtime non-wire outline segmentation (dash-dot PCB dividers, dashed RF/IF shield
cans, dotted module frames, voltage callout boxes, and bold borders) is performed
by the 6-channel neural ``wire_field.onnx`` model (``backend.recognition.wires.neural_outlines``).

Public API:
  - ``DottedDashedResult``
  - ``empty_dotted_dashed_result(shape) -> DottedDashedResult``
  - ``estimate_wire_stroke_width(binary) -> float``
  - ``find_2d_stipple_dot_ids(...) -> Set[int]``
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
    """Result container for non-wire outline segmentation in ``work_px`` coordinates.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Holds the wire-preserving ``uint8`` outline mask, vector border segments,
    axis-aligned ``(orient, coord, lo, hi)`` tracks, and per-kind track counts.
    """

    mask: np.ndarray  # uint8 (H, W), 255 = non-wire outline ink only (preserves crossing wires)
    border_segments: List[VecSegment] = field(default_factory=list)
    tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)  # (orient, coord, lo, hi)
    counts_by_kind: Dict[str, int] = field(
        default_factory=lambda: {"dotted": 0, "dashed": 0, "dash_dot": 0}
    )


def empty_dotted_dashed_result(shape: Sequence[int]) -> DottedDashedResult:
    """Construct an empty ``DottedDashedResult`` with a zeroed mask of the requested shape.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines).
    Inputs: `shape` (sequence of at least 2 ints ``(H, W)`` in ``work_px``).
    Outputs: ``DottedDashedResult`` with an all-zero ``uint8`` ``(H, W)`` mask and empty lists/counts.
    """
    h, w = int(shape[0]), int(shape[1])
    return DottedDashedResult(mask=np.zeros((h, w), dtype=np.uint8))


def estimate_wire_stroke_width(binary: np.ndarray) -> float:
    """Estimate median wire stroke thickness in pixels from a binary schematic mask.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines) / Stage 5 (Wire Tracing — Preprocessing).
    Inputs: `binary` (2D ``uint8``/bool foreground mask in ``work_px``).
    Outputs: Clamped stroke width in ``[1.0, 6.0]`` ``work_px`` (65th-percentile DT with -0.6 offset, default 1.8).
    """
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
    """Identify tiny dot connected components forming a 2D halftone stipple shading cloud.

    Algorithm stage: Stage 4 (Neural Non-Wire Outlines) / Stage 5 (Wire Tracing — Preprocessing).
    Inputs: `tiny_ids` (sequence of CC label IDs), `tiny_pts` (matching ``(x, y)`` centroids in
        ``work_px``), `radius` (KD-tree search radius in ``work_px``), `min_neighbors`, `min_span`
        (minimum X and Y spread in ``work_px``), and `min_total` (minimum dot count to trigger).
    Outputs: ``Set[int]`` of CC IDs belonging to 2D stipple clouds so preprocessing strips them
        without confusing them for 1D dotted outlines.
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
