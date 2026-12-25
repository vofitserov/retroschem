"""Typed data models and lossless legacy adapters for the recognition pipeline.

Stage: Core Shared Types/Frames (Canonical Recognition Data Contracts).
Defines `Pin`, `Junction`, `Element` (with structured `IcInfo`, `CoilInfo`,
`PolarityInfo`, and `LabelInfo` sub-records), per-tile containers (`TileSpec`,
`TileMasks`, `TileResult`), full-sheet `SheetState`, and `RecognitionResult`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from .vector_graph import AnnotatedTextToken, VectorGraph

from .frames import CoordFrames, TileFrame

# ---------------------------------------------------------------------------
# Annotation key groups for ComponentModel.annotations projection
# ---------------------------------------------------------------------------

_IC_ANNOTATION_KEYS = frozenset(
    {
        "ic_pins",
        "pin_count",
        "ic_shape",
        "apex_dir",
        "tri_vertices",
        "ic_pin_source",
        "has_circled_badges",
        "invert_polarity_flipped",
    }
)

_COIL_ANNOTATION_KEYS = frozenset(
    {
        "is_tapped_coil",
        "has_center_tap",
        "coil_taps",
        "winding_axis",
        "winding_count",
        "magnetic_group_id",
        "magnetic_axis",
        "core_type",
        "coupling_k",
        "core_bar_count",
        "has_shield_can",
    }
)

_POLARITY_ANNOTATION_KEYS = frozenset(
    {
        "plus_mark",
        "positive_terminal_side",
        "pixel_diode_score",
        "pixel_diode_verdict",
        "pixel_verified_diode",
        "diode_verified",
        "diagonal_bridge_diode",
        "diagonal_rot_dir",
        "rotation_corrected_from",
        "arrow_polarity",
        "arrow_emitter",
        "arrow_margin",
        "arrow_anchors",
        "body_ring",
        "polarity_votes",
        "bjt_inline_c",
        "bjt_inline_e",
    }
)

_LABEL_ANNOTATION_KEYS = frozenset(
    {
        "orig_refdes",
        "refdes_source",
        "value_source",
        "parsed_value",
        "ocr_confidence",
        "spice_model",
        "alt_part_numbers",
        "shared_legend",
        "shared_refdes_group",
        "dual_package_pair",
        "propagated_part_from",
        "token_roles",
        "type_refined_from",
        "recovered_clipped_refdes",
        "recovered_micro_unit",
        "frequency_hz",
        "voltage_rating",
    }
)

_ELEMENT_VISION_KEYS = (
    "vision_type",
    "vision_conf",
    "vision_alt_class",
    "vision_alt_conf",
    "variable_symbol",
)

_VECTOR_EVIDENCE_PROMOTED_KEYS = (
    "winding_count",
    "winding_axis",
    "core_type",
    "core_bar_count",
    "magnetic_group_id",
    "magnetic_axis",
    "coupling_k",
    "has_center_tap",
    "is_tapped_coil",
    "coil_taps",
    "has_shield_can",
    "pin_count",
    "ic_shape",
    "apex_dir",
    "invert_polarity_flipped",
    "antenna_type",
    "loop_count",
    "circled",
    "source",
    "plus_mark",
    "positive_terminal_side",
    "variable_symbol",
    "crystal_terminals",
    "ic_pin_source",
    "has_circled_badges",
)

_PIN_KNOWN_FIELDS = (
    "name",
    "pin",
    "x",
    "y",
    "side",
    "conf",
    "source",
    "connected",
    "net",
    "port_x",
    "port_y",
    "badge_radius",
    "is_middle_tap",
    "lead_exit_dir",
    "local_side",
    "tap_fraction",
    "lat_px",
    "voltage",
    "ocr_pin",
    "rel_pos",
    "nn_conf",
)


# ---------------------------------------------------------------------------
# Pin & Junction primitives
# ---------------------------------------------------------------------------


@dataclass
class Pin:
    """Typed component port / IC perimeter pin with lossless dict round-trip."""

    name: Optional[str] = None
    pin: Optional[Union[str, int]] = None
    x: Optional[float] = None
    y: Optional[float] = None
    side: Optional[str] = None
    conf: Optional[float] = None
    source: Optional[str] = None
    connected: Optional[bool] = None
    net: Optional[str] = None
    port_x: Optional[float] = None
    port_y: Optional[float] = None
    badge_radius: Optional[float] = None
    is_middle_tap: Optional[bool] = None
    lead_exit_dir: Optional[str] = None
    local_side: Optional[str] = None
    tap_fraction: Optional[float] = None
    lat_px: Optional[float] = None
    voltage: Optional[str] = None
    ocr_pin: Optional[Union[str, int]] = None
    rel_pos: Optional[float] = None
    nn_conf: Optional[float] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Pin":
        """Build a `Pin` from a legacy port or `ic_pins` dict without losing keys.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `data` mapping of legacy pin attributes (coordinates typically in `work_px`).
        Outputs: `Pin` instance preserving unknown or explicit-`None` keys in `extras`.
        """
        kwargs: Dict[str, Any] = {}
        extras: Dict[str, Any] = {}
        known_set = set(_PIN_KNOWN_FIELDS)
        for k, v in data.items():
            if k in known_set:
                if v is None:
                    # Preserve explicit None entries verbatim in extras.
                    extras[k] = None
                else:
                    kwargs[k] = copy.deepcopy(v)
            else:
                extras[k] = copy.deepcopy(v)
        kwargs["extras"] = extras
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this `Pin` back into a legacy port or `ic_pins` dictionary.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Pin` instance.
        Outputs: Deep-copied `Dict[str, Any]` containing populated known fields and `extras`.
        """
        out: Dict[str, Any] = {}
        for k in _PIN_KNOWN_FIELDS:
            v = getattr(self, k)
            if v is not None:
                out[k] = copy.deepcopy(v)
        for k, v in self.extras.items():
            if k not in out:
                out[k] = copy.deepcopy(v)
        return out


@dataclass
class Junction:
    """Typed wire junction (dot / T-junction) or insulated crossing point."""

    x: float
    y: float
    kind: str = "dot"  # "dot" | "tee" | "crossing"
    confidence: float = 0.85
    source: str = "fused"
    degree: Optional[int] = None
    net_name: str = ""
    h_net: str = ""
    v_net: str = ""

    @classmethod
    def from_tuple(
        cls,
        pt: Sequence[float],
        *,
        kind: str = "dot",
        source: str = "vision",
    ) -> "Junction":
        """Construct a `Junction` from an `(x, y)` or `(x, y, conf)` sequence.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `pt` coordinate sequence in `work_px`, junction `kind`, and `source` tag.
        Outputs: Typed `Junction` instance with default confidence `1.0` if omitted.
        """
        conf = float(pt[2]) if len(pt) >= 3 else 1.0
        return cls(x=float(pt[0]), y=float(pt[1]), kind=kind, confidence=conf, source=source)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Junction":
        """Construct a `Junction` from a serialized junction dictionary.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `data` mapping containing `x`, `y`, and optional `kind`, `confidence`, `source`, `degree`, and net names.
        Outputs: Typed `Junction` instance.
        """
        return cls(
            x=float(data["x"]),
            y=float(data["y"]),
            kind=str(data.get("kind", "dot")),
            confidence=float(data.get("confidence", 0.85)),
            source=str(data.get("source", "fused")),
            degree=None if data.get("degree") is None else int(data["degree"]),
            net_name=str(data.get("net_name", "")),
            h_net=str(data.get("h_net", "")),
            v_net=str(data.get("v_net", "")),
        )

    def to_tuple(self, *, rounded: bool = False) -> Tuple[float, float, float]:
        """Convert this junction to a `(x, y, confidence)` 3-tuple.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Junction` and `rounded` flag to round coordinates/confidence.
        Outputs: `(x, y, confidence)` float tuple in `work_px`.
        """
        if rounded:
            return (round(float(self.x), 2), round(float(self.y), 2), round(float(self.confidence), 4))
        return (float(self.x), float(self.y), float(self.confidence))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this junction into a JSON-ready diagnostic dictionary.

        Stage: Stage 8 (Reporting — Junction Serialization).
        Inputs: `self` `Junction`.
        Outputs: Dictionary with rounded `x`, `y`, `kind`, `confidence`, `source`, plus optional `degree`/net fields.
        """
        out: Dict[str, Any] = {
            "x": round(float(self.x), 2),
            "y": round(float(self.y), 2),
            "kind": self.kind,
            "confidence": round(float(self.confidence), 3),
            "source": self.source,
        }
        if self.degree is not None:
            out["degree"] = self.degree
        if self.net_name:
            out["net_name"] = self.net_name
        if self.h_net:
            out["h_net"] = self.h_net
        if self.v_net:
            out["v_net"] = self.v_net
        return out


# ---------------------------------------------------------------------------
# Structured Element sub-records
# ---------------------------------------------------------------------------


@dataclass
class IcInfo:
    """Structured IC / multi-pin op-amp geometry and perimeter pin metadata."""

    ic_pins: Optional[List[Pin]] = None
    pin_count: Optional[int] = None
    ic_shape: Optional[str] = None
    apex_dir: Optional[str] = None
    tri_vertices: Optional[List[Any]] = None
    ic_pin_source: Optional[str] = None
    has_circled_badges: Optional[bool] = None
    invert_polarity_flipped: Optional[bool] = None

    def is_empty(self) -> bool:
        """Check whether all IC metadata fields on this sub-record are unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `IcInfo`.
        Outputs: `True` iff every optional IC field is `None`.
        """
        return all(
            v is None
            for v in (
                self.ic_pins,
                self.pin_count,
                self.ic_shape,
                self.apex_dir,
                self.tri_vertices,
                self.ic_pin_source,
                self.has_circled_badges,
                self.invert_polarity_flipped,
            )
        )


@dataclass
class CoilInfo:
    """Structured inductor, center-tap, and coupled magnetic-group metadata."""

    is_tapped_coil: Optional[bool] = None
    has_center_tap: Optional[bool] = None
    coil_taps: Optional[List[Dict[str, Any]]] = None
    winding_axis: Optional[str] = None
    winding_count: Optional[int] = None
    magnetic_group_id: Optional[str] = None
    magnetic_axis: Optional[str] = None
    core_type: Optional[str] = None
    coupling_k: Optional[float] = None
    core_bar_count: Optional[int] = None
    has_shield_can: Optional[bool] = None

    def is_empty(self) -> bool:
        """Check whether all coil and magnetic-group fields on this sub-record are unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `CoilInfo`.
        Outputs: `True` iff every optional coil field is `None`.
        """
        return all(
            v is None
            for v in (
                self.is_tapped_coil,
                self.has_center_tap,
                self.coil_taps,
                self.winding_axis,
                self.winding_count,
                self.magnetic_group_id,
                self.magnetic_axis,
                self.core_type,
                self.coupling_k,
                self.core_bar_count,
                self.has_shield_can,
            )
        )


@dataclass
class PolarityInfo:
    """Structured polarity, diode/polcap verification, and BJT arrow/inline metadata."""

    plus_mark: Optional[Dict[str, Any]] = None
    positive_terminal_side: Optional[str] = None
    pixel_diode_score: Optional[float] = None
    pixel_diode_verdict: Optional[str] = None
    pixel_verified_diode: Optional[bool] = None
    diode_verified: Optional[bool] = None
    diagonal_bridge_diode: Optional[bool] = None
    diagonal_rot_dir: Optional[str] = None
    rotation_corrected_from: Optional[str] = None
    arrow_polarity: Optional[str] = None
    arrow_emitter: Optional[str] = None
    arrow_margin: Optional[float] = None
    arrow_anchors: Optional[List[Any]] = None
    body_ring: Optional[List[float]] = None
    polarity_votes: Optional[Dict[str, float]] = None
    bjt_inline_c: Optional[bool] = None
    bjt_inline_e: Optional[bool] = None

    def is_empty(self) -> bool:
        """Check whether all polarity and verifier fields on this sub-record are unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `PolarityInfo`.
        Outputs: `True` iff every optional polarity/verifier field is `None`.
        """
        return all(
            v is None
            for v in (
                self.plus_mark,
                self.positive_terminal_side,
                self.pixel_diode_score,
                self.pixel_diode_verdict,
                self.pixel_verified_diode,
                self.diode_verified,
                self.diagonal_bridge_diode,
                self.diagonal_rot_dir,
                self.rotation_corrected_from,
                self.arrow_polarity,
                self.arrow_emitter,
                self.arrow_margin,
                self.arrow_anchors,
                self.body_ring,
                self.polarity_votes,
                self.bjt_inline_c,
                self.bjt_inline_e,
            )
        )


@dataclass
class LabelInfo:
    """Structured OCR association, RefDes provenance, value parsing, and class-refinement metadata."""

    orig_refdes: Optional[str] = None
    refdes_source: Optional[str] = None
    value_source: Optional[str] = None
    parsed_value: Optional[float] = None
    ocr_confidence: Optional[float] = None
    spice_model: Optional[str] = None
    alt_part_numbers: Optional[List[str]] = None
    shared_legend: Optional[Any] = None
    shared_refdes_group: Optional[List[str]] = None
    dual_package_pair: Optional[str] = None
    propagated_part_from: Optional[str] = None
    token_roles: Optional[List[str]] = None
    type_refined_from: Optional[str] = None
    recovered_clipped_refdes: Optional[bool] = None
    recovered_micro_unit: Optional[bool] = None
    frequency_hz: Optional[float] = None
    voltage_rating: Optional[Any] = None

    def is_empty(self) -> bool:
        """Check whether all OCR label provenance fields on this sub-record are unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `LabelInfo`.
        Outputs: `True` iff every optional label field is `None`.
        """
        return all(
            v is None
            for v in (
                self.orig_refdes,
                self.refdes_source,
                self.value_source,
                self.parsed_value,
                self.ocr_confidence,
                self.spice_model,
                self.alt_part_numbers,
                self.shared_legend,
                self.shared_refdes_group,
                self.dual_package_pair,
                self.propagated_part_from,
                self.token_roles,
                self.type_refined_from,
                self.recovered_clipped_refdes,
                self.recovered_micro_unit,
                self.frequency_hz,
                self.voltage_rating,
            )
        )


# ---------------------------------------------------------------------------
# Element (native typed circuit element)
# ---------------------------------------------------------------------------


@dataclass
class Element:
    """Typed detected circuit element with structured sub-records and lossless `extras`."""

    id: str
    comp_type: str
    bbox: Tuple[int, int, int, int]
    cx: float
    cy: float
    rotation: str = "R0"
    confidence: float = 0.75
    pins: List[Pin] = field(default_factory=list)
    vector_evidence: Dict[str, Any] = field(default_factory=dict)
    refdes: Optional[str] = None
    value: Optional[str] = None
    part_number: Optional[str] = None
    crystal_terminals: Optional[int] = None
    vision_type: Optional[str] = None
    vision_conf: Optional[float] = None
    vision_alt_class: Optional[str] = None
    vision_alt_conf: Optional[float] = None
    variable_symbol: Optional[Union[bool, Dict[str, Any]]] = None
    ic: Optional[IcInfo] = None
    coil: Optional[CoilInfo] = None
    polarity: Optional[PolarityInfo] = None
    labels: Optional[LabelInfo] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    def ensure_ic(self) -> IcInfo:
        """Return `self.ic`, lazily instantiating an empty `IcInfo` if unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Element`.
        Outputs: `self.ic` (`IcInfo`), mutating `self.ic` in place when previously `None`.
        """
        if self.ic is None:
            self.ic = IcInfo()
        return self.ic

    def ensure_coil(self) -> CoilInfo:
        """Return `self.coil`, lazily instantiating an empty `CoilInfo` if unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Element`.
        Outputs: `self.coil` (`CoilInfo`), mutating `self.coil` in place when previously `None`.
        """
        if self.coil is None:
            self.coil = CoilInfo()
        return self.coil

    def ensure_polarity(self) -> PolarityInfo:
        """Return `self.polarity`, lazily instantiating an empty `PolarityInfo` if unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Element`.
        Outputs: `self.polarity` (`PolarityInfo`), mutating `self.polarity` in place when previously `None`.
        """
        if self.polarity is None:
            self.polarity = PolarityInfo()
        return self.polarity

    def ensure_labels(self) -> LabelInfo:
        """Return `self.labels`, lazily instantiating an empty `LabelInfo` if unset.

        Stage: Core Shared Types/Frames (Canonical Data Contracts).
        Inputs: `self` `Element`.
        Outputs: `self.labels` (`LabelInfo`), mutating `self.labels` in place when previously `None`.
        """
        if self.labels is None:
            self.labels = LabelInfo()
        return self.labels

    def to_component_annotations(self, *, include_vector_evidence: bool = True) -> Dict[str, Any]:
        """Serialize typed `Element` sub-records into a JSON-safe `ComponentModel.annotations` dict.

        Stage: Stage 8 (Reporting — Component Serialization).
        Inputs: `self` `Element` and `include_vector_evidence` flag to embed and promote `vector_evidence` keys.
        Outputs: Deep-copied `Dict[str, Any]` flattening `extras`, vision, `ic`, `coil`, `polarity`, and `labels` fields.
        """
        ann: Dict[str, Any] = {k: copy.deepcopy(v) for k, v in self.extras.items()}

        if self.crystal_terminals is not None:
            ann["crystal_terminals"] = self.crystal_terminals
        for k in _ELEMENT_VISION_KEYS:
            v = getattr(self, k)
            if v is not None:
                ann[k] = copy.deepcopy(v)

        if self.ic is not None:
            for k in _IC_ANNOTATION_KEYS:
                v = getattr(self.ic, k)
                if v is None:
                    continue
                if k == "ic_pins":
                    ann["ic_pins"] = [
                        p.to_dict() if isinstance(p, Pin) else copy.deepcopy(p) for p in v
                    ]
                else:
                    ann[k] = copy.deepcopy(v)

        if self.coil is not None:
            for k in _COIL_ANNOTATION_KEYS:
                v = getattr(self.coil, k)
                if v is not None:
                    ann[k] = copy.deepcopy(v)

        if self.polarity is not None:
            for k in _POLARITY_ANNOTATION_KEYS:
                v = getattr(self.polarity, k)
                if v is not None:
                    ann[k] = copy.deepcopy(v)

        if self.labels is not None:
            for k in _LABEL_ANNOTATION_KEYS:
                v = getattr(self.labels, k)
                if v is not None:
                    ann[k] = copy.deepcopy(v)

        if include_vector_evidence and self.vector_evidence:
            ev = copy.deepcopy(self.vector_evidence)
            for key in _VECTOR_EVIDENCE_PROMOTED_KEYS:
                if key in ev and key not in ann:
                    ann[key] = copy.deepcopy(ev[key])
            ann["vector_evidence"] = ev

        return ann


# ---------------------------------------------------------------------------
# Tiling & Sheet State Containers
# ---------------------------------------------------------------------------


@dataclass
class TileSpec:
    """Execution specification for a single tile window in tiled recognition."""

    idx: int
    tile_id: str
    frame: TileFrame
    core_px: Tuple[int, int, int, int]
    is_ic_tile: bool = False
    seam_edges: Tuple[bool, bool, bool, bool] = (False, False, False, False)
    row: int = 0
    col: int = 0
    ink_density: float = 0.0
    edge_density: float = 0.0
    active: bool = True

    @property
    def x0(self) -> int:
        """Return the tile left edge `x0` in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.x0` in `orig_px`.
        """
        return self.frame.x0

    @property
    def y0(self) -> int:
        """Return the tile top edge `y0` in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.y0` in `orig_px`.
        """
        return self.frame.y0

    @property
    def x1(self) -> int:
        """Return the tile exclusive right edge `x1` in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.x1` in `orig_px`.
        """
        return self.frame.x1

    @property
    def y1(self) -> int:
        """Return the tile exclusive bottom edge `y1` in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.y1` in `orig_px`.
        """
        return self.frame.y1

    @property
    def w(self) -> int:
        """Return the tile width in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.w` in `orig_px`.
        """
        return self.frame.w

    @property
    def h(self) -> int:
        """Return the tile height in sheet-native pixels.

        Stage: Stage 0 (Tiling — Tile Specification).
        Inputs: `self` `TileSpec`.
        Outputs: Integer `self.frame.h` in `orig_px`.
        """
        return self.frame.h


@dataclass
class TileMasks:
    """Raster core mask slices produced by one tile perception worker."""

    core_paste_xywh: Tuple[int, int, int, int] = (0, 0, 0, 0)
    no_text_core: Optional[np.ndarray] = None
    dotted_core: Optional[np.ndarray] = None
    core_bar_core: Optional[np.ndarray] = None
    probs_core: Optional[np.ndarray] = None

    def release(self) -> None:
        """Drop references to per-tile raster arrays once pasted onto the global canvas.

        Stage: Stage 0 (Tiling — Memory Lifecycle).
        Inputs: `self` `TileMasks`.
        Outputs: None; sets `no_text_core`, `dotted_core`, `core_bar_core`, and `probs_core` to `None` in place.
        """
        self.no_text_core = None
        self.dotted_core = None
        self.core_bar_core = None
        self.probs_core = None


@dataclass
class TileResult:
    """Typed result of running Layers 1-3 perception on one tile (replaces `_run_one_tile` dict)."""

    idx: int
    tile_id: str
    is_ic_tile: bool = False
    elements: List[Element] = field(default_factory=list)
    grounds: List[Element] = field(default_factory=list)
    external_ports: List[Any] = field(default_factory=list)
    junctions: List[Junction] = field(default_factory=list)
    crossings: List[Junction] = field(default_factory=list)
    tokens: List[AnnotatedTextToken] = field(default_factory=list)
    masks: TileMasks = field(default_factory=TileMasks)
    neural_outlines_used: bool = False
    resize_scale: float = 1.0
    dense: bool = False
    vision_detections: int = 0
    vision_junctions: int = 0
    vision_crossings: int = 0
    plus_marks: List[Dict[str, Any]] = field(default_factory=list)
    plus_junctions_suppressed: int = 0
    dotted_pixels_masked: int = 0
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    dotted_counts: Dict[str, int] = field(default_factory=dict)
    bg_healed: int = 0
    text_pixels_masked: int = 0
    text_healed: int = 0
    stroke_width: float = 2.0
    vg_stroke_width: float = 2.0
    runtime_s: float = 0.0
    extras: Dict[str, Any] = field(default_factory=dict)

    @property
    def junction_tuples(self) -> List[Tuple[float, float, float]]:
        """Return all tile junctions as unrounded `(x, y, confidence)` tuples.

        Stage: Stage 0 (Tiling — Tile Result Accessor).
        Inputs: `self` `TileResult` in `tile_px`.
        Outputs: List of `(x, y, confidence)` float 3-tuples.
        """
        return [j.to_tuple(rounded=False) for j in self.junctions]

    @property
    def crossing_tuples(self) -> List[Tuple[float, float, float]]:
        """Return all tile crossings as unrounded `(x, y, confidence)` tuples.

        Stage: Stage 0 (Tiling — Tile Result Accessor).
        Inputs: `self` `TileResult` in `tile_px`.
        Outputs: List of `(x, y, confidence)` float 3-tuples.
        """
        return [c.to_tuple(rounded=False) for c in self.crossings]


@dataclass
class SheetState:
    """Assembled full-sheet state shared across perception, tracing, routing, and reporting."""

    frames: CoordFrames
    elements: List[Element] = field(default_factory=list)
    grounds: List[Element] = field(default_factory=list)
    external_ports: List[Any] = field(default_factory=list)
    junctions: List[Junction] = field(default_factory=list)
    crossings: List[Junction] = field(default_factory=list)
    tokens: List[AnnotatedTextToken] = field(default_factory=list)
    tokens_work: List[AnnotatedTextToken] = field(default_factory=list)
    net_flags: List[Dict[str, Any]] = field(default_factory=list)
    plus_marks: List[Dict[str, Any]] = field(default_factory=list)
    dotted_tracks: List[Tuple[str, float, float, float]] = field(default_factory=list)
    dotted_counts: Dict[str, int] = field(default_factory=dict)
    non_circuit_blocks: List[Tuple[int, int, int, int]] = field(default_factory=list)
    vector_graph: Optional[VectorGraph] = None
    no_text_bin: Optional[np.ndarray] = None
    dotted_mask: Optional[np.ndarray] = None
    core_bar_mask: Optional[np.ndarray] = None
    work_bgr: Optional[np.ndarray] = None
    work_gray: Optional[np.ndarray] = None
    stroke_width: float = 2.0
    vg_stroke_width: float = 2.0
    is_dense_sheet: bool = False
    is_tiled: bool = False
    tile_specs: List[TileSpec] = field(default_factory=list)
    tile_results: List[TileResult] = field(default_factory=list)
    trace_result: Optional[Any] = None
    components: List[ComponentModel] = field(default_factory=list)
    wires: List[WireModel] = field(default_factory=list)
    schematic_junctions: List[JunctionModel] = field(default_factory=list)
    labels: List[NetLabelModel] = field(default_factory=list)
    notes: List[TextNoteModel] = field(default_factory=list)
    img_meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def all_elements(self) -> List[Element]:
        """Return a combined list of regular circuit elements followed by ground elements.

        Stage: Core Shared Types/Frames (Sheet State).
        Inputs: `self` `SheetState`.
        Outputs: Shallow-concatenated `List[Element]` (`elements + grounds`).
        """
        return list(self.elements) + list(self.grounds)

    def release_rasters(self) -> None:
        """Release large full-sheet pixel buffers once wire tracing completes.

        Stage: Core Shared Types/Frames (Sheet State Memory Lifecycle).
        Inputs: `self` `SheetState`.
        Outputs: None; clears `no_text_bin`, `dotted_mask`, `core_bar_mask`, `work_bgr`, and `work_gray` in place.
        """
        self.no_text_bin = None
        self.dotted_mask = None
        self.core_bar_mask = None
        self.work_bgr = None
        self.work_gray = None


@dataclass
class RecognitionResult:
    """Top-level typed recognition output."""

    schematic: SchematicModel
    meta: Dict[str, Any] = field(default_factory=dict)
    ocr_tokens: List[Dict[str, Any]] = field(default_factory=list)
    previews: Dict[str, str] = field(default_factory=dict)
    vector_summary: Dict[str, Any] = field(default_factory=dict)
    vector_svg: str = ""


__all__ = [
    "CoilInfo",
    "Element",
    "IcInfo",
    "Junction",
    "LabelInfo",
    "Pin",
    "PolarityInfo",
    "RecognitionResult",
    "SheetState",
    "TileMasks",
    "TileResult",
    "TileSpec",
]
