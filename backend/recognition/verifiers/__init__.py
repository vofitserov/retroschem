"""Pixel-level semiconductor and polarity verifier package.

Provides diode/Zener/polcap axial silhouette verification, BJT emitter arrowhead
pixel verification, and role-preserving transistor pin identity & orientation rules.
"""

from __future__ import annotations

from . import diode, transistor_arrow, transistor_pins
from .diode import (
    BBox,
    DIODE_DIR_TO_ROT,
    DIODE_ROT_TO_DIR,
    DiodeAnalysis,
    ZENER_DIR_TO_ROT,
    ZENER_ROT_TO_DIR,
    cathode_dir_to_rotation,
    classify_diode_or_polcap,
    detect_diagonal_bridge_diodes,
    extract_clean_black_ink,
    flip_rotation_180,
    reconcile_diodes_and_polcaps_pixel,
    rotation_to_cathode_dir,
    sync_diode_zener_rotation,
)
from .transistor_arrow import (
    ArrowVerdict,
    Pt,
    anchor_points,
    annotate_transistor_pixels,
    bjt_arrow_verdict,
    body_ring,
)
from .transistor_pins import (
    ALL_ROTATIONS,
    ROLES,
    TRANSISTOR_TYPES,
    best_rotation,
    conventional_rotations,
    detect_inline_transistor_pins,
    pin_name,
    resolve_transistor_pins,
    role_of,
    rotation_preserving_roles,
    stock_role_dirs,
)

__all__ = [
    "ALL_ROTATIONS",
    "ArrowVerdict",
    "BBox",
    "DIODE_DIR_TO_ROT",
    "DIODE_ROT_TO_DIR",
    "DiodeAnalysis",
    "Pt",
    "ROLES",
    "TRANSISTOR_TYPES",
    "ZENER_DIR_TO_ROT",
    "ZENER_ROT_TO_DIR",
    "anchor_points",
    "annotate_transistor_pixels",
    "best_rotation",
    "bjt_arrow_verdict",
    "body_ring",
    "cathode_dir_to_rotation",
    "classify_diode_or_polcap",
    "conventional_rotations",
    "detect_diagonal_bridge_diodes",
    "detect_inline_transistor_pins",
    "diode",
    "extract_clean_black_ink",
    "flip_rotation_180",
    "pin_name",
    "reconcile_diodes_and_polcaps_pixel",
    "resolve_transistor_pins",
    "role_of",
    "rotation_preserving_roles",
    "rotation_to_cathode_dir",
    "stock_role_dirs",
    "sync_diode_zener_rotation",
    "transistor_arrow",
    "transistor_pins",
]
