"""Typed data models and lossless legacy adapters for the recognition pipeline."""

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
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph

from .frames import CoordFrames, TileFrame

# ---------------------------------------------------------------------------
# Annotation key partitions for lossless Element <-> DetectedElement adapters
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

_TILE_RESULT_KNOWN_KEYS = frozenset(
    {
        "idx",
        "tile_id",
        "is_ic_tile",
        "elements",
        "grounds",
        "external_ports",
        "junction_tuples",
        "crossing_tuples",
        "tokens",
        "core_paste_xywh",
        "no_text_core",
        "dotted_core",
        "core_bar_core",
        "probs_core",
        "neural_outlines_used",
        "resize_scale",
        "dense",
        "vision_detections",
        "vision_junctions",
        "vision_crossings",
        "plus_marks",
        "plus_junctions_suppressed",
        "dotted_pixels_masked",
        "dotted_tracks",
        "dotted_counts",
        "bg_healed",
        "text_pixels_masked",
        "text_healed",
        "stroke_width",
        "vg_stroke_width",
        "runtime_s",
    }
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
        """Build a `Pin` from a legacy port or `ic_pins` dict without losing any keys."""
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
        """Serialize back into a legacy port / `ic_pins` dict."""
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
        conf = float(pt[2]) if len(pt) >= 3 else 1.0
        return cls(x=float(pt[0]), y=float(pt[1]), kind=kind, confidence=conf, source=source)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Junction":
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
        if rounded:
            return (round(float(self.x), 2), round(float(self.y), 2), round(float(self.confidence), 4))
        return (float(self.x), float(self.y), float(self.confidence))

    def to_dict(self) -> Dict[str, Any]:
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
# Element (typed replacement for DetectedElement with lossless adapters)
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
    ic: Optional[IcInfo] = None
    coil: Optional[CoilInfo] = None
    polarity: Optional[PolarityInfo] = None
    labels: Optional[LabelInfo] = None
    extras: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_detected_element(cls, det: DetectedElement) -> "Element":
        """Convert a legacy `DetectedElement` into a typed `Element` without data loss."""
        ann = det.annotations or {}
        ic_kwargs: Dict[str, Any] = {}
        coil_kwargs: Dict[str, Any] = {}
        pol_kwargs: Dict[str, Any] = {}
        lbl_kwargs: Dict[str, Any] = {}
        crystal_terminals: Optional[int] = None
        extras: Dict[str, Any] = {}

        for k, v in ann.items():
            if v is None:
                # Preserve explicit None values (e.g., arrow_polarity=None, pin_number=None) verbatim.
                extras[k] = None
                continue
            if k == "crystal_terminals":
                crystal_terminals = copy.deepcopy(v)
            elif k in _IC_ANNOTATION_KEYS:
                if k == "ic_pins" and isinstance(v, list):
                    ic_kwargs["ic_pins"] = [
                        p if isinstance(p, Pin) else Pin.from_dict(p) for p in v
                    ]
                else:
                    ic_kwargs[k] = copy.deepcopy(v)
            elif k in _COIL_ANNOTATION_KEYS:
                coil_kwargs[k] = copy.deepcopy(v)
            elif k in _POLARITY_ANNOTATION_KEYS:
                pol_kwargs[k] = copy.deepcopy(v)
            elif k in _LABEL_ANNOTATION_KEYS:
                lbl_kwargs[k] = copy.deepcopy(v)
            else:
                extras[k] = copy.deepcopy(v)

        ic = IcInfo(**ic_kwargs) if ic_kwargs else None
        coil = CoilInfo(**coil_kwargs) if coil_kwargs else None
        polarity = PolarityInfo(**pol_kwargs) if pol_kwargs else None
        labels = LabelInfo(**lbl_kwargs) if lbl_kwargs else None

        pins = [
            p if isinstance(p, Pin) else Pin.from_dict(p)
            for p in (det.ports or ())
        ]
        bx, by, bw, bh = det.bbox
        return cls(
            id=str(det.id),
            comp_type=str(det.comp_type),
            bbox=(int(bx), int(by), int(bw), int(bh)),
            cx=float(det.cx),
            cy=float(det.cy),
            rotation=str(det.rotation),
            confidence=float(det.confidence),
            pins=pins,
            vector_evidence=copy.deepcopy(dict(det.vector_evidence or {})),
            refdes=det.refdes,
            value=det.value,
            part_number=det.part_number,
            crystal_terminals=crystal_terminals,
            ic=ic,
            coil=coil,
            polarity=polarity,
            labels=labels,
            extras=extras,
        )

    def to_detected_element(self) -> DetectedElement:
        """Convert back to a legacy `DetectedElement`, faithfully reconstructing `annotations` & `ports`."""
        ann: Dict[str, Any] = {k: copy.deepcopy(v) for k, v in self.extras.items()}

        if self.crystal_terminals is not None:
            ann["crystal_terminals"] = self.crystal_terminals

        if self.ic is not None:
            for k in _IC_ANNOTATION_KEYS:
                v = getattr(self.ic, k)
                if v is None:
                    continue
                if k == "ic_pins":
                    if isinstance(v, list):
                        ann["ic_pins"] = [
                            p.to_dict() if isinstance(p, Pin) else copy.deepcopy(p) for p in v
                        ]
                    else:
                        ann["ic_pins"] = copy.deepcopy(v)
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

        return DetectedElement(
            id=self.id,
            comp_type=self.comp_type,
            bbox=(int(self.bbox[0]), int(self.bbox[1]), int(self.bbox[2]), int(self.bbox[3])),
            cx=float(self.cx),
            cy=float(self.cy),
            rotation=self.rotation,
            confidence=float(self.confidence),
            ports=[p.to_dict() for p in self.pins],
            vector_evidence=copy.deepcopy(self.vector_evidence),
            refdes=self.refdes,
            value=self.value,
            part_number=self.part_number,
            annotations=ann,
        )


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
        return self.frame.x0

    @property
    def y0(self) -> int:
        return self.frame.y0

    @property
    def x1(self) -> int:
        return self.frame.x1

    @property
    def y1(self) -> int:
        return self.frame.y1

    @property
    def w(self) -> int:
        return self.frame.w

    @property
    def h(self) -> int:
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
        """Drop references to per-tile raster arrays once pasted onto the global canvas."""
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
        return [j.to_tuple(rounded=False) for j in self.junctions]

    @property
    def crossing_tuples(self) -> List[Tuple[float, float, float]]:
        return [c.to_tuple(rounded=False) for c in self.crossings]

    @classmethod
    def from_legacy_dict(cls, data: Mapping[str, Any]) -> "TileResult":
        """Adapt a legacy `_run_one_tile` return dict into a typed `TileResult`."""
        raw_elements = data.get("elements") or ()
        elements = [
            el if isinstance(el, Element) else Element.from_detected_element(el)
            for el in raw_elements
        ]
        raw_grounds = data.get("grounds") or ()
        grounds = [
            g if isinstance(g, Element) else Element.from_detected_element(g)
            for g in raw_grounds
        ]
        junctions = [
            j if isinstance(j, Junction) else Junction.from_tuple(j, kind="dot", source="vision")
            for j in (data.get("junction_tuples") or ())
        ]
        crossings = [
            c if isinstance(c, Junction) else Junction.from_tuple(c, kind="crossing", source="vision")
            for c in (data.get("crossing_tuples") or ())
        ]
        paste_raw = data.get("core_paste_xywh") or (0, 0, 0, 0)
        masks = TileMasks(
            core_paste_xywh=(
                int(paste_raw[0]),
                int(paste_raw[1]),
                int(paste_raw[2]),
                int(paste_raw[3]),
            ),
            no_text_core=data.get("no_text_core"),
            dotted_core=data.get("dotted_core"),
            core_bar_core=data.get("core_bar_core"),
            probs_core=data.get("probs_core"),
        )
        extras = {
            k: copy.deepcopy(v)
            for k, v in data.items()
            if k not in _TILE_RESULT_KNOWN_KEYS
        }
        return cls(
            idx=int(data["idx"]),
            tile_id=str(data["tile_id"]),
            is_ic_tile=bool(data.get("is_ic_tile", False)),
            elements=elements,
            grounds=grounds,
            external_ports=list(data.get("external_ports") or ()),
            junctions=junctions,
            crossings=crossings,
            tokens=list(data.get("tokens") or ()),
            masks=masks,
            neural_outlines_used=bool(data.get("neural_outlines_used", False)),
            resize_scale=float(data.get("resize_scale", 1.0)),
            dense=bool(data.get("dense", False)),
            vision_detections=int(data.get("vision_detections", 0)),
            vision_junctions=int(data.get("vision_junctions", 0)),
            vision_crossings=int(data.get("vision_crossings", 0)),
            plus_marks=[dict(pm) for pm in (data.get("plus_marks") or ())],
            plus_junctions_suppressed=int(data.get("plus_junctions_suppressed", 0)),
            dotted_pixels_masked=int(data.get("dotted_pixels_masked", 0)),
            dotted_tracks=[tuple(t) for t in (data.get("dotted_tracks") or ())],  # type: ignore[misc]
            dotted_counts=dict(data.get("dotted_counts") or {}),
            bg_healed=int(data.get("bg_healed", 0)),
            text_pixels_masked=int(data.get("text_pixels_masked", 0)),
            text_healed=int(data.get("text_healed", 0)),
            stroke_width=float(data.get("stroke_width", 2.0)),
            vg_stroke_width=float(data.get("vg_stroke_width", 2.0)),
            runtime_s=float(data.get("runtime_s", 0.0)),
            extras=extras,
        )

    def to_legacy_dict(self) -> Dict[str, Any]:
        """Convert back into the exact dict layout returned by legacy `_run_one_tile`."""
        out: Dict[str, Any] = {
            "idx": self.idx,
            "tile_id": self.tile_id,
            "is_ic_tile": self.is_ic_tile,
            "elements": [el.to_detected_element() for el in self.elements],
            "grounds": [g.to_detected_element() for g in self.grounds],
            "external_ports": list(self.external_ports),
            "junction_tuples": self.junction_tuples,
            "crossing_tuples": self.crossing_tuples,
            "tokens": list(self.tokens),
            "core_paste_xywh": self.masks.core_paste_xywh,
            "no_text_core": self.masks.no_text_core,
            "dotted_core": self.masks.dotted_core,
            "core_bar_core": self.masks.core_bar_core,
            "probs_core": self.masks.probs_core,
            "neural_outlines_used": self.neural_outlines_used,
            "resize_scale": float(self.resize_scale),
            "dense": bool(self.dense),
            "vision_detections": int(self.vision_detections),
            "vision_junctions": int(self.vision_junctions),
            "vision_crossings": int(self.vision_crossings),
            "plus_marks": [dict(pm) for pm in self.plus_marks],
            "plus_junctions_suppressed": int(self.plus_junctions_suppressed),
            "dotted_pixels_masked": int(self.dotted_pixels_masked),
            "dotted_tracks": list(self.dotted_tracks),
            "dotted_counts": dict(self.dotted_counts),
            "bg_healed": int(self.bg_healed),
            "text_pixels_masked": int(self.text_pixels_masked),
            "text_healed": int(self.text_healed),
            "stroke_width": float(self.stroke_width),
            "vg_stroke_width": float(self.vg_stroke_width),
            "runtime_s": float(self.runtime_s),
        }
        for k, v in self.extras.items():
            if k not in out:
                out[k] = copy.deepcopy(v)
        return out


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
        return list(self.elements) + list(self.grounds)

    def release_rasters(self) -> None:
        """Release large full-sheet pixel buffers once wire tracing completes."""
        self.no_text_bin = None
        self.dotted_mask = None
        self.core_bar_mask = None
        self.work_bgr = None
        self.work_gray = None


@dataclass
class RecognitionResult:
    """Top-level typed recognition output matching the legacy 6-key API contract."""

    schematic: SchematicModel
    meta: Dict[str, Any] = field(default_factory=dict)
    ocr_tokens: List[Dict[str, Any]] = field(default_factory=list)
    previews: Dict[str, str] = field(default_factory=dict)
    vector_summary: Dict[str, Any] = field(default_factory=dict)
    vector_svg: str = ""

    def to_legacy_dict(self) -> Dict[str, Any]:
        return {
            "schematic": self.schematic,
            "meta": self.meta,
            "ocr_tokens": self.ocr_tokens,
            "previews": self.previews,
            "vector_summary": self.vector_summary,
            "vector_svg": self.vector_svg,
        }

    @classmethod
    def from_legacy_dict(cls, data: Mapping[str, Any]) -> "RecognitionResult":
        return cls(
            schematic=data["schematic"],
            meta=dict(data.get("meta") or {}),
            ocr_tokens=list(data.get("ocr_tokens") or ()),
            previews=dict(data.get("previews") or {}),
            vector_summary=dict(data.get("vector_summary") or {}),
            vector_svg=str(data.get("vector_svg") or ""),
        )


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
