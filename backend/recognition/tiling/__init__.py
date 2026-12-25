"""Unified 1-tile / N-tile planning, per-tile perception, and sheet stitching.

Stage: Stage 0 (Tiling/Planning — Package Re-exports).
Strictly layered acyclic intra-package DAG:
  - ``planner`` (Layer 0): ``TilePlan``, ``plan_tiles``, ``_plan_dedicated_ic_cores``,
    ``_sheet_resize``, ``_partition``, ``_merge_disjoint_rects``
  - ``perceive`` (Layer 1 -> ``planner``): ``perceive_tile``, ``perceive_tiles``,
    ``_crop_core_mask``
  - ``stitch`` (Layer 1 -> ``planner``): ``stitch_tiles``, coordinate shifters,
    cross-seam deduplicators, ``_scale_tokens_to_work``, ``_detect_sheet_non_circuit_blocks``
  - ``__init__`` (Layer 2 -> ``planner``, ``perceive``, ``stitch``): canonical re-exports.
"""

from __future__ import annotations

from .perceive import _crop_core_mask, perceive_tile, perceive_tiles
from .planner import (
    TilePlan,
    _merge_disjoint_rects,
    _partition,
    _plan_dedicated_ic_cores,
    _sheet_resize,
    plan_tiles,
)
from .stitch import (
    _dedupe_cross_seam_elements,
    _dedupe_cross_seam_grounds,
    _dedupe_external_ports,
    _dedupe_sheet_tokens,
    _dedupe_xyc_points,
    _detect_sheet_non_circuit_blocks,
    _in_half_open,
    _pt_in_rect,
    _scale_tokens_to_work,
    _shift_element_to_global_work,
    _shift_pin,
    _shift_port_dict,
    _snap,
    stitch_tiles,
)

__all__ = [
    "TilePlan",
    "_crop_core_mask",
    "_dedupe_cross_seam_elements",
    "_dedupe_cross_seam_grounds",
    "_dedupe_external_ports",
    "_dedupe_sheet_tokens",
    "_dedupe_xyc_points",
    "_detect_sheet_non_circuit_blocks",
    "_in_half_open",
    "_merge_disjoint_rects",
    "_partition",
    "_plan_dedicated_ic_cores",
    "_pt_in_rect",
    "_scale_tokens_to_work",
    "_sheet_resize",
    "_shift_element_to_global_work",
    "_shift_pin",
    "_shift_port_dict",
    "_snap",
    "perceive_tile",
    "perceive_tiles",
    "plan_tiles",
    "stitch_tiles",
]
