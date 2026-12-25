"""Coupled magnetic winding grouping, tap probing, core classification, and grid layout package.

Acyclic intra-package DAG:
  - ``grouping`` (Rank 0): image-space coupled winding clustering & core-bar pixel detection
  - ``extra_taps`` (Rank 0): rare 5+-pin perpendicular spine tap attachment fallback
  - ``tap_probe`` (Rank 0): inductor tap axial/bulge geometry & pixel exit-side probing
  - ``layout`` (Rank 1): schematic-grid alignment & core-corridor wire obstacles
"""

from __future__ import annotations

from . import extra_taps, grouping, layout, tap_probe
from .extra_taps import attach_extra_ind_spine_taps
from .grouping import (
    MagneticGroupInfo,
    MagneticGroupingResult,
    VALID_CORE_TYPES,
    classify_core_bar_strip,
    detect_and_annotate_magnetic_groups,
)
from .layout import (
    align_magnetic_groups_on_grid,
    get_magnetic_core_obstacles,
)
from .tap_probe import (
    build_ind_pins_and_taps,
    compute_ind_tap_geometry,
    refine_ind_tap_sides_pixel,
)

__all__ = [
    "MagneticGroupInfo",
    "MagneticGroupingResult",
    "VALID_CORE_TYPES",
    "align_magnetic_groups_on_grid",
    "attach_extra_ind_spine_taps",
    "build_ind_pins_and_taps",
    "classify_core_bar_strip",
    "compute_ind_tap_geometry",
    "detect_and_annotate_magnetic_groups",
    "extra_taps",
    "get_magnetic_core_obstacles",
    "grouping",
    "layout",
    "refine_ind_tap_sides_pixel",
    "tap_probe",
]
