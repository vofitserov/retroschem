"""Coupled magnetic winding grouping, core classification, and grid layout package.

Acyclic intra-package DAG:
  - ``grouping`` (Rank 0): image-space coupled winding clustering & core-bar pixel detection
  - ``layout`` (Rank 1): schematic-grid alignment, core-corridor wire obstacles, and spine tap attachment
"""

from __future__ import annotations

from . import grouping, layout
from .grouping import (
    MagneticGroupInfo,
    MagneticGroupingResult,
    VALID_CORE_TYPES,
    classify_core_bar_strip,
    detect_and_annotate_magnetic_groups,
)
from .layout import (
    align_magnetic_groups_on_grid,
    attach_extra_ind_spine_taps,
    get_magnetic_core_obstacles,
)

__all__ = [
    "MagneticGroupInfo",
    "MagneticGroupingResult",
    "VALID_CORE_TYPES",
    "align_magnetic_groups_on_grid",
    "attach_extra_ind_spine_taps",
    "classify_core_bar_strip",
    "detect_and_annotate_magnetic_groups",
    "get_magnetic_core_obstacles",
    "grouping",
    "layout",
]
