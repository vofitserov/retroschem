"""Pixel-level semiconductor and polarity verifier package.

Provides diode/Zener/polcap axial silhouette verification, capacitor `+` mark
attachment & pin ordering, BJT emitter arrowhead pixel verification, multi-view
BJT polarity TTA refinement, and role-preserving transistor pin rules.
"""

from __future__ import annotations

from . import diode, dual_gate_mosfet, polcap_plus, polarity_tta, transistor_arrow, transistor_pins
from .dual_gate_mosfet import (
    annotate_dual_gate_mosfets,
    verify_dual_gate_mosfet,
)
from .diode import (
    BBox,
    DIODE_DIR_TO_ROT,
    DIODE_ROT_TO_DIR,
    DiodeAnalysis,
    ZENER_DIR_TO_ROT,
    ZENER_ROT_TO_DIR,
    cathode_dir_to_rotation,
    classify_diode_or_polcap,
    extract_clean_black_ink,
    flip_rotation_180,
    reconcile_diodes_and_polcaps_pixel,
    rotation_to_cathode_dir,
    sync_diode_zener_rotation,
)
from .polcap_plus import (
    PLUS_SIDE_TO_POLCAP_ROT,
    attach_vision_cap_plus_marks,
    order_and_set_polcap_pins,
)
from .polarity_tta import (
    part_number_overrides_polarity,
    refine_bjt_polarity,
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
    DG_ROLES,
    ROLES,
    TRANSISTOR_TYPES,
    best_rotation,
    conventional_rotations,
    detect_inline_transistor_pins,
    pin_name,
    resolve_dual_gate_mosfet_pins,
    resolve_transistor_pins,
    role_of,
    rotation_preserving_roles,
    stock_dual_gate_dirs,
    stock_role_dirs,
)

__all__ = [
    "ALL_ROTATIONS",
    "ArrowVerdict",
    "BBox",
    "DG_ROLES",
    "DIODE_DIR_TO_ROT",
    "DIODE_ROT_TO_DIR",
    "DiodeAnalysis",
    "PLUS_SIDE_TO_POLCAP_ROT",
    "Pt",
    "ROLES",
    "TRANSISTOR_TYPES",
    "ZENER_DIR_TO_ROT",
    "ZENER_ROT_TO_DIR",
    "anchor_points",
    "annotate_dual_gate_mosfets",
    "annotate_transistor_pixels",
    "attach_vision_cap_plus_marks",
    "best_rotation",
    "bjt_arrow_verdict",
    "body_ring",
    "cathode_dir_to_rotation",
    "classify_diode_or_polcap",
    "conventional_rotations",
    "detect_inline_transistor_pins",
    "diode",
    "dual_gate_mosfet",
    "extract_clean_black_ink",
    "flip_rotation_180",
    "order_and_set_polcap_pins",
    "part_number_overrides_polarity",
    "pin_name",
    "polcap_plus",
    "polarity_tta",
    "reconcile_diodes_and_polcaps_pixel",
    "refine_bjt_polarity",
    "resolve_dual_gate_mosfet_pins",
    "resolve_transistor_pins",
    "stock_dual_gate_dirs",
    "verify_dual_gate_mosfet",
    "role_of",
    "rotation_preserving_roles",
    "rotation_to_cathode_dir",
    "stock_role_dirs",
    "sync_diode_zener_rotation",
    "transistor_arrow",
    "transistor_pins",
]
