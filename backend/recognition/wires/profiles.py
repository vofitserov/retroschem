"""Declarative per-component-family wire-tracing geometry profiles.

Algorithm stage: Stage 5 (Wire Tracing — Profiles / Body Masks / Seeding).
Rank-0 leaf of ``backend.recognition.wires``: pure Python stdlib with zero OpenCV,
SciPy, ML, or sibling-module dependencies. Encodes ``work_px`` body-mask, keep-out,
diagonal-zone, lead-probing, and direct-bridge rules per component family.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, FrozenSet, Optional, Tuple


@dataclass(frozen=True)
class ComponentWireProfile:
    """Immutable geometry and probing rule set for one component family in ``work_px``.

    Algorithm stage: Stage 5 (Wire Tracing — Profiles / Body Masks / Terminal Seeding).
    Centralizes body-mask shape, plate expansion, diagonal routing zone, lead-probe,
    and direct-bridge snap parameters consumed across Stage 5 modules.
    """

    family: str
    # --- Body-mask geometry ---
    body_shape: str = "none"
    # "triangle" | "round" | "capacitor" | "axial" | "crystal" | "antenna" | "ic_box" | "gnd" | "none"
    exclude_from_neural_body_mask: bool = False
    is_ground: bool = False
    is_ext_port: bool = False
    is_transistor: bool = False
    is_coil: bool = False
    is_multi_pin_block: bool = False

    # Fallback inset (used by neural wire_field when exact el_masks are absent)
    fallback_body_inset_frac: float = 0.12
    fallback_body_inset_min: int = 1
    fallback_body_inset_max: int = 5

    # Body-mask padding, plate expansion, and transverse keypoint clamping
    axial_pad_uses_stroke: bool = False
    plate_expand_stroke_k: float = 0.0
    plate_expand_min: int = 0
    kp_transverse_frac: float = 0.0
    kp_transverse_min: int = 0
    kp_transverse_max: Optional[int] = None
    kp_orient_min_sep_px: float = 12.0
    kp_orient_min_sep_frac: float = 0.42
    use_end_pins_for_orientation: bool = False
    register_two_pin_orientation: bool = False
    gnd_top_inset_frac: float = 0.15
    crystal_2pin_axial_inset: int = 2
    crystal_3pin_inset_frac: float = 0.08
    crystal_3pin_inset_bounds: Tuple[int, int] = (2, 5)
    antenna_bottom_inset: int = 4

    # --- Diagonal routing zone ---
    diag_zone_mode: str = "never"  # "never" | "always" | "when_diagonal"
    diag_zone_pad_frac: float = 0.0
    diag_zone_pad_bounds: Tuple[int, int] = (0, 0)

    # --- Lead probing & rim-fallback seeding ---
    probe_dir_mode: str = "cardinal_and_radial"
    # "cardinal_only" | "cardinal_and_radial" | "transistor" | "ind"
    prefer_continuing_lead: bool = False
    use_bjt_step_out: bool = False
    rim_fallback_always: bool = False
    rim_roi_pad: int = 8

    # --- Direct-bridge snap rules ---
    direct_bridge_snap_fixed: Optional[float] = None

    def compute_diag_zone_pad(self, bw: int, bh: int, *, is_diagonal: bool = False) -> Optional[int]:
        """Compute pixel padding around a component bbox enabling local 45-degree diagonal routing.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Body Masks).
        Inputs: `bw`, `bh` (component bbox dimensions in ``work_px``), `is_diagonal` (whether
            the component's body is oriented diagonally).
        Outputs: Clamped integer padding in ``work_px``, or ``None`` if diagonal routing is disabled.
        """
        if self.diag_zone_mode == "never":
            return None
        if self.diag_zone_mode == "when_diagonal" and not is_diagonal:
            return None
        lo, hi = self.diag_zone_pad_bounds
        return max(lo, min(hi, int(round(self.diag_zone_pad_frac * max(bw, bh)))))

    def compute_fallback_body_rect(
        self, bx: int, by: int, bw: int, bh: int, img_w: int, img_h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        """Compute an inset component body rectangle clipped to image bounds for fallback neural masking.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Neural Cost).
        Inputs: `bx`, `by`, `bw`, `bh` (component bbox in ``work_px``), `img_w`, `img_h`
            (image dimensions in ``work_px``).
        Outputs: Clipped ``(x0, y0, x1, y1)`` tuple in ``work_px``, or ``None`` if excluded or degenerate.
        """
        if self.exclude_from_neural_body_mask or bw <= 2 or bh <= 2:
            return None
        ix = min(self.fallback_body_inset_max, max(self.fallback_body_inset_min, int(round(bw * self.fallback_body_inset_frac))))
        iy = min(self.fallback_body_inset_max, max(self.fallback_body_inset_min, int(round(bh * self.fallback_body_inset_frac))))
        x0 = max(0, bx + ix)
        y0 = max(0, by + iy)
        x1 = min(img_w - 1, bx + bw - ix)
        y1 = min(img_h - 1, by + bh - iy)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1)

    def compute_kp_transverse_max_half(self, kp_span: float) -> Optional[int]:
        """Compute the maximum transverse body half-width allowed from an axial keypoint span.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Body Masks).
        Inputs: `kp_span` (distance between opposing end-pin keypoints in ``work_px``).
        Outputs: Clamped integer half-width in ``work_px``, or ``None`` if unclamped.
        """
        if self.kp_transverse_frac <= 0.0:
            return None
        val = max(self.kp_transverse_min, int(round(kp_span * self.kp_transverse_frac)))
        if self.kp_transverse_max is not None:
            val = min(self.kp_transverse_max, val)
        return val

    def compute_plate_expand_max_ext(self, stroke_w: float) -> int:
        """Compute maximum outward scan distance to absorb thick capacitor or diode plate bars.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Body Masks).
        Inputs: `stroke_w` (estimated wire stroke width in ``work_px``).
        Outputs: Non-negative integer outward scan distance in ``work_px`` (0 if disabled).
        """
        if self.plate_expand_stroke_k <= 0.0 and self.plate_expand_min <= 0:
            return 0
        return max(self.plate_expand_min, int(math.ceil(stroke_w * self.plate_expand_stroke_k)))

    def compute_perp_half(self, stroke_w: float, bw: int, bh: int) -> int:
        """Compute perpendicular corridor half-width when probing outward along a component lead.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Terminal Seeding).
        Inputs: `stroke_w` (wire stroke width in ``work_px``), `bw`, `bh` (component bbox size in ``work_px``).
        Outputs: Integer corridor half-width in ``work_px``.
        """
        if self.is_transistor:
            return max(5, min(11, int(round(max(stroke_w * 1.8, 0.12 * max(bw, bh))))))
        return max(3, int(round(stroke_w * 1.1)))

    def compute_direct_bridge_max_snap(self, bw: int, bh: int) -> float:
        """Compute maximum snap radius for forming direct inter-component bridges.

        Algorithm stage: Stage 5 (Wire Tracing — Profiles / Terminal Seeding).
        Inputs: `bw`, `bh` (component bbox dimensions in ``work_px``).
        Outputs: Float maximum snap distance in ``work_px``.
        """
        if self.direct_bridge_snap_fixed is not None:
            return float(self.direct_bridge_snap_fixed)
        return max(24.0, min(34.0, 0.58 * float(max(bw, bh))))


# ---------------------------------------------------------------------------
# Canonical Family Profiles & Registry
# ---------------------------------------------------------------------------

_DEFAULT_PROFILE = ComponentWireProfile(family="default", body_shape="none")

_RES_PROFILE = ComponentWireProfile(
    family="res",
    body_shape="axial",
    register_two_pin_orientation=True,
    kp_transverse_frac=0.34,
    kp_transverse_min=16,
    kp_transverse_max=24,
)

_VARRES_PROFILE = ComponentWireProfile(
    family="varres",
    body_shape="axial",
    register_two_pin_orientation=False,
    kp_transverse_frac=0.50,
    kp_transverse_min=18,
    rim_fallback_always=True,
)

_CAP_PROFILE = ComponentWireProfile(
    family="cap",
    body_shape="capacitor",
    axial_pad_uses_stroke=True,
    register_two_pin_orientation=True,
    plate_expand_stroke_k=2.5,
    plate_expand_min=6,
    kp_transverse_frac=0.72,
    kp_transverse_min=22,
    diag_zone_mode="when_diagonal",
    diag_zone_pad_frac=0.38,
    diag_zone_pad_bounds=(12, 22),
)

_IND_PROFILE = ComponentWireProfile(
    family="ind",
    body_shape="axial",
    is_coil=True,
    axial_pad_uses_stroke=True,
    register_two_pin_orientation=True,
    kp_transverse_frac=0.50,
    kp_transverse_min=18,
    kp_orient_min_sep_px=10.0,
    kp_orient_min_sep_frac=0.38,
    use_end_pins_for_orientation=True,
    probe_dir_mode="ind",
    prefer_continuing_lead=True,
    rim_fallback_always=True,
)

_IND_TAPPED_PROFILE = ComponentWireProfile(
    family="ind",
    body_shape="axial",
    is_coil=True,
    axial_pad_uses_stroke=True,
    register_two_pin_orientation=False,
    kp_transverse_frac=0.50,
    kp_transverse_min=18,
    kp_orient_min_sep_px=10.0,
    kp_orient_min_sep_frac=0.38,
    use_end_pins_for_orientation=True,
    probe_dir_mode="ind",
    prefer_continuing_lead=True,
    rim_fallback_always=True,
)

_DIODE_PROFILE = ComponentWireProfile(
    family="diode",
    body_shape="axial",
    register_two_pin_orientation=True,
    axial_pad_uses_stroke=True,
    plate_expand_stroke_k=2.0,
    plate_expand_min=5,
    kp_transverse_frac=0.50,
    kp_transverse_min=18,
    diag_zone_mode="when_diagonal",
    diag_zone_pad_frac=0.38,
    diag_zone_pad_bounds=(12, 22),
)

_TRANSISTOR_PROFILE = ComponentWireProfile(
    family="transistor",
    body_shape="round",
    is_transistor=True,
    diag_zone_mode="always",
    diag_zone_pad_frac=0.14,
    diag_zone_pad_bounds=(6, 14),
    probe_dir_mode="transistor",
    prefer_continuing_lead=True,
    use_bjt_step_out=True,
    rim_roi_pad=12,
)

_SOURCE_PROFILE = ComponentWireProfile(
    family="source",
    body_shape="round",
)

_OPAMP_PROFILE = ComponentWireProfile(
    family="opamp",
    body_shape="triangle",
    is_multi_pin_block=True,
    probe_dir_mode="cardinal_only",
    rim_fallback_always=True,
    rim_roi_pad=8,
    direct_bridge_snap_fixed=16.0,
)

_IC_BOX_PROFILE = ComponentWireProfile(
    family="ic",
    body_shape="ic_box",
    is_multi_pin_block=True,
    probe_dir_mode="cardinal_only",
    rim_fallback_always=True,
    rim_roi_pad=18,
    direct_bridge_snap_fixed=16.0,
)

_IC_TRIANGLE_PROFILE = ComponentWireProfile(
    family="ic",
    body_shape="triangle",
    is_multi_pin_block=True,
    probe_dir_mode="cardinal_only",
    rim_fallback_always=True,
    rim_roi_pad=18,
    direct_bridge_snap_fixed=16.0,
)

_CRYSTAL_PROFILE = ComponentWireProfile(
    family="crystal",
    body_shape="crystal",
    register_two_pin_orientation=True,
    rim_fallback_always=True,
)

_ANTENNA_PROFILE = ComponentWireProfile(
    family="antenna",
    body_shape="antenna",
)

_EXT_PORT_PROFILE = ComponentWireProfile(
    family="ext_port",
    body_shape="none",
    exclude_from_neural_body_mask=True,
    is_ext_port=True,
)

_GND_PROFILE = ComponentWireProfile(
    family="gnd",
    body_shape="gnd",
    exclude_from_neural_body_mask=True,
    is_ground=True,
)

_ANNOTATION_PROFILE = ComponentWireProfile(
    family="annotation",
    body_shape="none",
    exclude_from_neural_body_mask=True,
)

COMPONENT_WIRE_PROFILES: Dict[str, ComponentWireProfile] = {
    "res": _RES_PROFILE,
    "varres": _VARRES_PROFILE,
    "cap": _CAP_PROFILE,
    "varcap": _CAP_PROFILE,
    "polcap": _CAP_PROFILE,
    "ind": _IND_PROFILE,
    "ind_tapped": _IND_TAPPED_PROFILE,
    "diode": _DIODE_PROFILE,
    "zener": _DIODE_PROFILE,
    "npn": _TRANSISTOR_PROFILE,
    "pnp": _TRANSISTOR_PROFILE,
    "njf": _TRANSISTOR_PROFILE,
    "pjf": _TRANSISTOR_PROFILE,
    "nmos": _TRANSISTOR_PROFILE,
    "pmos": _TRANSISTOR_PROFILE,
    "nmos_dg": _TRANSISTOR_PROFILE,
    "voltage": _SOURCE_PROFILE,
    "current": _SOURCE_PROFILE,
    "opamp": _OPAMP_PROFILE,
    "opamp2": _OPAMP_PROFILE,
    "ic": _IC_BOX_PROFILE,
    "crystal": _CRYSTAL_PROFILE,
    "antenna": _ANTENNA_PROFILE,
    "ext_port": _EXT_PORT_PROFILE,
    "gnd": _GND_PROFILE,
    "junction": _ANNOTATION_PROFILE,
    "crossing": _ANNOTATION_PROFILE,
    "ic_pin": _ANNOTATION_PROFILE,
    "cap_plus": _ANNOTATION_PROFILE,
}

NEURAL_BODY_EXCLUDED_TYPES: FrozenSet[str] = frozenset(
    ct for ct, prof in COMPONENT_WIRE_PROFILES.items() if prof.exclude_from_neural_body_mask
)


def get_component_wire_profile(comp_type: Optional[str]) -> ComponentWireProfile:
    """Look up the declarative wire-tracing profile for a component type string.

    Algorithm stage: Stage 5 (Wire Tracing — Profiles).
    Inputs: `comp_type` (optional component type string such as ``"res"``, ``"npn"``, ``"ic"``).
    Outputs: Matching ``ComponentWireProfile`` from ``COMPONENT_WIRE_PROFILES``, or ``_DEFAULT_PROFILE``.
    """
    key = str(comp_type or "").strip().lower()
    return COMPONENT_WIRE_PROFILES.get(key, _DEFAULT_PROFILE)


def get_element_wire_profile(el: Any) -> ComponentWireProfile:
    """Resolve the effective wire-tracing profile for a detected ``Element``, handling triangular ICs.

    Algorithm stage: Stage 5 (Wire Tracing — Profiles).
    Inputs: `el` (component ``Element`` with ``comp_type`` and optional ``ic.ic_shape`` attribute).
    Outputs: ``_IC_TRIANGLE_PROFILE`` for triangular ICs, or the registry/default ``ComponentWireProfile``.
    """
    ct = str(getattr(el, "comp_type", "") or "").strip().lower()
    if ct == "ic":
        ic_info = getattr(el, "ic", None)
        ic_shape = str(getattr(ic_info, "ic_shape", "") or "").strip().lower()
        if ic_shape == "triangle":
            return _IC_TRIANGLE_PROFILE
    return COMPONENT_WIRE_PROFILES.get(ct, _DEFAULT_PROFILE)


__all__ = [
    "COMPONENT_WIRE_PROFILES",
    "ComponentWireProfile",
    "NEURAL_BODY_EXCLUDED_TYPES",
    "get_component_wire_profile",
    "get_element_wire_profile",
]
