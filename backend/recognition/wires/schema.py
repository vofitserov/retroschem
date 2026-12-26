"""Stage 5 wire-tracing data structures, constants, and lattice coordinate helpers.

Layer 0 of ``backend.recognition.wires`` (zero OpenCV/SciPy/sibling imports) covering
public/internal ``work_px`` and ``wire_lattice`` schemas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.common.geometry import UnionFind
from backend.recognition.core.types import Element

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


# ---------------------------------------------------------------------------
# Public Wire-Tracing Schema Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TraceSegment:
    """Clean orthogonal wire centerline segment in ``work_px`` (Stage 5 — Schema / Net Naming)."""

    id: int
    orient: str  # "H" | "V"
    x1: float
    y1: float
    x2: float
    y2: float
    hw: float  # Estimated ink half-width in px
    net_name: str = ""


@dataclass
class TracedJunction:
    """Verified electrical wire junction (T or 4-way dot) in ``work_px`` (Stage 5 — Schema)."""

    x: float
    y: float
    degree: int
    net_name: str = ""
    source: str = "dot_img"  # "dot_img" | "dot_yolo" | "vg_dot" | "tee"


@dataclass
class TracedCrossing:
    """Verified insulated 4-way wire crossing in ``work_px`` (Stage 5 — Schema)."""

    x: float
    y: float
    h_net: str = ""
    v_net: str = ""
    source: str = "bare_img"  # "bare_img" | "yolo_crossing"


@dataclass
class PinTouch:
    """Single traced electrical contact from a component pin/port or rim in ``work_px`` (Stage 5)."""

    x: float
    y: float
    net_name: str
    port_name: Optional[str] = None
    side: Optional[str] = None
    dist: int = 0
    from_keypoint: bool = False


@dataclass
class GraphTraceResult:
    """Complete ``work_px`` electrical connectivity trace output contract to Stage 6 (Stage 5)."""

    element_pin_nets: Dict[str, Dict[str, str]] = field(default_factory=dict)
    comp_touches: Dict[int, List[PinTouch]] = field(default_factory=dict)
    traced_segments: List[TraceSegment] = field(default_factory=list)
    traced_junctions: List[TracedJunction] = field(default_factory=list)
    traced_crossings: List[TracedCrossing] = field(default_factory=list)
    valid_gnd_elements: List[Element] = field(default_factory=list)
    comp_elements: List[Element] = field(default_factory=list)
    flag_to_net: Dict[int, str] = field(default_factory=dict)
    crossing_zones: List[Tuple[int, int, int, int]] = field(default_factory=list)
    net_to_comp_indices: Dict[str, Set[int]] = field(default_factory=dict)
    two_pin_is_horiz: Dict[int, bool] = field(default_factory=dict)
    repair_stats: Dict[str, int] = field(default_factory=dict)
    dotted_counts: Dict[str, int] = field(default_factory=dict)
    promoted_boundary_flags: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class WireCostField:
    """``wire_lattice`` soft traversal costs, topology priors, and ``work_px`` masks (Stage 5 — Analytical/Neural Cost)."""

    cost_h: np.ndarray  # (lh, lw) float32
    cost_v: np.ndarray  # (lh, lw) float32
    cost_d: np.ndarray  # (lh, lw) float32
    p_junc: np.ndarray  # (lh, lw) float32 in [0, 1]
    p_cross: np.ndarray  # (lh, lw) float32 in [0, 1]
    ink_support: np.ndarray  # (lh, lw) float32 in [0, 1]
    text_mask_lat: np.ndarray  # (lh, lw) bool
    comp_body_lat: np.ndarray  # (lh, lw) bool
    origin_hw: Tuple[int, int]
    stride: int

    # Optional auxiliary fields populated by analytical/neural builders (None for legacy callers)
    p_outline: Optional[np.ndarray] = None  # (lh, lw) float32 in [0, 1] (6-ch neural ch 5)
    blocked_lat: Optional[np.ndarray] = None
    seam_h_cost: Optional[np.ndarray] = None
    seam_v_cost: Optional[np.ndarray] = None
    diag_zone_lat: Optional[np.ndarray] = None
    crossing_zones: List[Tuple[int, int, int, int]] = field(default_factory=list)
    junction_priors: List[Tuple[float, float, int, str]] = field(default_factory=list)
    crossing_priors: List[Tuple[float, float, str]] = field(default_factory=list)
    solid_bin: Optional[np.ndarray] = None
    ink_px: Optional[np.ndarray] = None
    raw_dark_px: Optional[np.ndarray] = None
    text_box_px: Optional[np.ndarray] = None
    blocked_px: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, int]:
        """Return ``wire_lattice`` shape ``(lh, lw)`` (Algorithm stage: Stage 5 — Schema;
        Inputs: None; Outputs: ``Tuple[int, int]`` ``(lh, lw)`` from ``self.cost_h.shape``)."""
        return (int(self.cost_h.shape[0]), int(self.cost_h.shape[1]))

    @property
    def no_switch_lat(self) -> np.ndarray:
        """Boolean ``wire_lattice`` mask blocking H<->V switching on bare crossings (Algorithm stage:
        Stage 5 — Schema; Inputs: None; Outputs: ``(lh, lw)`` bool ``(p_cross > 0.5) & (p_junc <= 0.5)``)."""
        return (self.p_cross > 0.5) & (self.p_junc <= 0.5)


# ---------------------------------------------------------------------------
# Internal Tracing Data Structures
# ---------------------------------------------------------------------------


@dataclass
class _Terminal:
    """Electrical seed terminal linking a ``work_px`` anchor to ``wire_lattice`` cells (Stage 5 — Seeding)."""

    tid: int
    kind: str  # "pin" | "ext_port" | "gnd" | "flag" | "border" | "seam"
    x: float
    y: float
    seed_cells: List[Tuple[int, int]]
    seed_layer: Optional[int] = None  # None = both H(0) & V(1); 0 = H only; 1 = V only
    comp_idx: int = -1
    port_name: Optional[str] = None
    side: Optional[str] = None
    dist: int = 0
    from_keypoint: bool = False
    flag_idx: int = -1
    gnd_idx: int = -1
    border_side: Optional[str] = None


@dataclass
class _DirectBridge:
    """Verified direct component-to-component contact with zero lattice gap (Stage 5 — Seeding)."""

    tid_a: int
    other_comp_idx: int
    other_x: float
    other_y: float
    steps: int


@dataclass
class _LatticeGraph:
    """Sparse 2-layer (H/V) + diagonal CSR graphs over active ``wire_lattice`` cells (Stage 5 — Voronoi-Kruskal)."""

    n_cells: int
    cell_id: np.ndarray  # (lh, lw) int32, -1 if inactive
    cell_r: np.ndarray  # (n_cells,) int32
    cell_c: np.ndarray  # (n_cells,) int32
    g_ink: csr_matrix  # (2*n_cells, 2*n_cells) pure-ink subgraph
    g_full: csr_matrix  # (2*n_cells, 2*n_cells) full soft-cost graph
    no_switch_lat: np.ndarray  # (lh, lw) bool


@dataclass(frozen=True)
class _TraceEnv:
    """Immutable ``work_px``/``wire_lattice`` masks and cost-field bundle for one Stage 5 trace run."""

    cf: WireCostField
    comp_owner: np.ndarray
    comp_body_mask: np.ndarray
    solid_bin: np.ndarray
    raw_solid_bin: np.ndarray
    ink_px: np.ndarray
    text_box_px: np.ndarray
    blocked_px: np.ndarray
    blocked_lat: np.ndarray
    no_sw: np.ndarray
    stroke_w: float
    comp_elements: Sequence[Element] = ()
    el_masks: Sequence[_MaskLike] = ()
    two_pin_is_horiz: Dict[int, bool] = field(default_factory=dict)

    @property
    def origin_hw(self) -> Tuple[int, int]:
        """Return full image ``(h, w)`` in ``work_px`` (Algorithm stage: Stage 5 — Schema;
        Inputs: None; Outputs: ``Tuple[int, int]`` delegated from ``self.cf.origin_hw``)."""
        return self.cf.origin_hw

    @property
    def shape(self) -> Tuple[int, int]:
        """Return ``wire_lattice`` grid ``(lh, lw)`` (Algorithm stage: Stage 5 — Schema;
        Inputs: None; Outputs: ``Tuple[int, int]`` delegated from ``self.cf.shape``)."""
        return self.cf.shape

    @property
    def stride(self) -> int:
        """Return integer ``work_px``-to-``wire_lattice`` stride (Algorithm stage: Stage 5 — Schema;
        Inputs: None; Outputs: ``int`` pixel stride delegated from ``self.cf.stride``)."""
        return self.cf.stride


@dataclass
class _SolveState:
    """Mutable solver state across Voronoi-Kruskal, pinch, and rescue passes (Stage 5 — Voronoi-Kruskal)."""

    terminals: List[_Terminal]
    uf: _IntUnionFind
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]] = field(default_factory=list)
    term_connected: Set[int] = field(default_factory=set)
    stats: Dict[str, int] = field(default_factory=dict)
    pin_seed_nodes: Set[int] = field(default_factory=set)
    pin_seed_side: Dict[int, Optional[str]] = field(default_factory=dict)


class _IntUnionFind(UnionFind[int]):
    """Deterministic integer Union-Find attaching larger roots under smaller roots (Stage 5)."""

    def __init__(self) -> None:
        """Initialize an empty min-root integer Union-Find (Algorithm stage: Stage 5 — Schema;
        Inputs: None; Outputs: Initializes parent map with ``prefer_min=True``)."""
        super().__init__(prefer_min=True)


_MaskLike = Any


# ---------------------------------------------------------------------------
# Shared Pin / Component Classification & Cost Constants
# ---------------------------------------------------------------------------

_IND_PIN_MAP: Dict[str, str] = {
    "p0": "1", "p1": "2", "tap": "TAP", "CT": "TAP", "TAP": "TAP",
    "tap1": "TAP1", "TAP1": "TAP1", "tap2": "TAP2", "TAP2": "TAP2",
    "tap3": "TAP3", "TAP3": "TAP3", "tap4": "TAP4", "TAP4": "TAP4",
}

_VISION_PIN_TO_LTSPICE: Dict[str, Dict[str, str]] = {
    "res": {"p0": "1", "p1": "2"},
    "varres": {"p0": "1", "p1": "2", "W": "W"},
    "cap": {"p0": "1", "p1": "2"},
    "varcap": {"p0": "1", "p1": "2"},
    "polcap": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "ind": dict(_IND_PIN_MAP),
    "ind_tapped": dict(_IND_PIN_MAP),
    "diode": {"anode": "A", "cathode": "K", "A": "A", "K": "K"},
    "zener": {"anode": "A", "cathode": "K", "A": "A", "K": "K"},
    "voltage": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "current": {"pos": "+", "neg": "-", "+": "+", "-": "-"},
    "npn": {"B": "B", "C": "C", "E": "E"},
    "pnp": {"B": "B", "C": "C", "E": "E"},
    "njf": {"G": "G", "D": "D", "S": "S"},
    "pjf": {"G": "G", "D": "D", "S": "S"},
    "nmos": {"G": "G", "D": "D", "S": "S"},
    "pmos": {"G": "G", "D": "D", "S": "S"},
    "nmos_dg": {"D": "D", "G2": "G2", "G1": "G1", "S": "S", "G": "G1"},
    "opamp": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "opamp2": {"in_pos": "IN+", "in_neg": "IN-", "out": "OUT"},
    "crystal": {"p0": "1", "p1": "2", "gnd": "GND", "1": "1", "2": "2", "3": "GND", "GND": "GND"},
    "ic": {"p0": "IN1", "p1": "IN2", "p2": "OUT1", "p3": "OUT2"},
    "antenna": {"p0": "RF"},
    "ext_port": {"pin": "1", "p0": "1", "1": "1"},
}

_TRANSISTOR_TYPES: frozenset[str] = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"})
_SYMMETRIC_2PIN_TYPES: frozenset[str] = frozenset({"cap", "varcap", "res", "ind", "crystal"})
_POLARIZED_2PIN_TYPES: frozenset[str] = frozenset({"polcap", "diode", "zener", "voltage", "current"})

_DIR_VECS: Dict[str, Tuple[float, float]] = {
    "L": (-1.0, 0.0), "R": (1.0, 0.0), "T": (0.0, -1.0), "B": (0.0, 1.0),
}
_OPPOSITE_SIDE: Dict[str, str] = {"L": "R", "R": "L", "T": "B", "B": "T"}

_INF_COST: float = 1e4
_BODY_COST: float = 1e5
_HALO_COST: float = 25.0
_OCR_BRIDGE_COST: float = 3.5


# ---------------------------------------------------------------------------
# Lattice Coordinate Helpers
# ---------------------------------------------------------------------------


def compute_lattice_stride(stroke_w: float) -> int:
    """Choose the integer ``wire_lattice`` downsampling stride matching wire thickness.
    Algorithm stage: Stage 4 (Outlines) / Stage 5 (Wire Tracing — Schema).
    Inputs: `stroke_w` (wire thickness in ``work_px``). Outputs: ``int`` stride in ``[2, 4]``.
    """
    return max(2, min(4, int(round(float(stroke_w) * 0.85))))


def px_to_lat(x: float, y: float, stride: int, lh: int, lw: int) -> Tuple[int, int]:
    """Map full-resolution ``work_px`` coordinates to a clamped ``wire_lattice`` cell.
    Algorithm stage: Stage 5 (Wire Tracing — Schema).
    Inputs: `x`, `y` (``work_px``), `stride`, `lh`, `lw`. Outputs: Clamped ``(r, c)`` in ``wire_lattice``.
    """
    r = max(0, min(lh - 1, int(y) // stride))
    c = max(0, min(lw - 1, int(x) // stride))
    return r, c


def lat_to_px(r: int, c: int, stride: int, h: int, w: int) -> Tuple[float, float]:
    """Map a ``wire_lattice`` cell index to its clamped ``work_px`` block center.
    Algorithm stage: Stage 5 (Wire Tracing — Schema).
    Inputs: `r`, `c` (``wire_lattice``), `stride`, `h`, `w` (``work_px``). Outputs: ``(x, y)`` in ``work_px``.
    """
    off = 0.5 * (stride - 1)
    x = min(float(w - 1), float(c * stride) + off)
    y = min(float(h - 1), float(r * stride) + off)
    return x, y


__all__ = [
    "GraphTraceResult",
    "PinTouch",
    "TraceSegment",
    "TracedCrossing",
    "TracedJunction",
    "WireCostField",
    "_BODY_COST",
    "_DIR_VECS",
    "_DirectBridge",
    "_HALO_COST",
    "_INF_COST",
    "_IntUnionFind",
    "_LatticeGraph",
    "_MaskLike",
    "_OCR_BRIDGE_COST",
    "_OPPOSITE_SIDE",
    "_POLARIZED_2PIN_TYPES",
    "_SYMMETRIC_2PIN_TYPES",
    "_SolveState",
    "_TRANSISTOR_TYPES",
    "_Terminal",
    "_TraceEnv",
    "_VISION_PIN_TO_LTSPICE",
    "compute_lattice_stride",
    "lat_to_px",
    "px_to_lat",
]
