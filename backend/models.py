"""Pydantic data models for schematics, CV results, ERC reports, and simulation outputs.

Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ComponentModel(BaseModel):
    """Placed electronic schematic component on the 16-unit LTspice grid with optional CV metadata.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    id: str
    refdes: str
    type: str  # Key in SYMBOL_LIBRARY (res, varres, cap, varcap, polcap, ind, ind_tapped, transformer, crystal, antenna, ext_port, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, opamp2, ic, voltage, current)
    value: str = ""
    model: Optional[str] = None
    part_number: Optional[str] = None
    x: int
    y: int
    rotation: str = "R0"  # R0, R90, R180, R270, M0, M90, M180, M270
    confidence: float = 1.0
    source_bbox: Optional[List[int]] = None  # [x, y, w, h] in original GIF image coords
    custom_pins: Optional[List[Dict[str, Any]]] = None  # [{name, dx, dy, order, side, connected}] on 16-unit grid relative to (x, y)
    custom_bbox: Optional[List[int]] = None  # [bx0, by0, bx1, by1] local 16-unit-grid body box relative to (x, y)
    params: Dict[str, Any] = Field(default_factory=dict)
    annotations: Dict[str, Any] = Field(default_factory=dict)


class WireModel(BaseModel):
    """Orthogonal conductive wire segment connecting two schematic grid coordinates.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    id: str
    x1: int
    y1: int
    x2: int
    y2: int


class JunctionModel(BaseModel):
    """Explicit electrical solder dot joining intersecting schematic wire segments.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    x: int
    y: int


class NetLabelModel(BaseModel):
    """Named electrical net flag (such as '0' for GND, 'VCC', 'IN', or 'OUT') placed on a node.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    id: str
    name: str  # "0" for GND, or "VCC", "IN", "OUT", etc.
    x: int
    y: int


class TextNoteModel(BaseModel):
    """Free-form schematic annotation or SPICE directive text positioned on the sheet.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    id: str
    text: str
    x: int
    y: int
    is_spice: bool = False


class SchematicModel(BaseModel):
    """Complete circuit schematic graph containing components, wires, junctions, labels, and notes.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    title: str = "Untitled Vintage Circuit"
    sheet_width: int = 880
    sheet_height: int = 680
    components: List[ComponentModel] = Field(default_factory=list)
    wires: List[WireModel] = Field(default_factory=list)
    junctions: List[JunctionModel] = Field(default_factory=list)
    labels: List[NetLabelModel] = Field(default_factory=list)
    notes: List[TextNoteModel] = Field(default_factory=list)
    image_transform: Optional[Dict[str, float]] = None  # scale & offset mapping GIF -> schematic coords


class CVOptions(BaseModel):
    """Configurable computer-vision, OCR, ROI crop, and scaling options for schematic recognition.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    threshold_offset: int = 12       # Adaptive threshold C constant (higher = cleaner/thinner)
    denoise_strength: int = 1        # 0..3 median/morph despeckle
    min_wire_length: int = 22        # Minimum pixel run for orthogonal wire extraction
    gap_bridge: int = 6              # Bridge tiny gaps in scanned GIF traces
    auto_deskew: bool = True
    enable_ocr: bool = True
    use_vision_model: bool = True    # Enable local ONNX YOLOv11n-pose symbol/keypoint/junction detector when weights exist
    grid_scale: float = 1.0          # Scale factor into LTspice 16-unit grid
    crop_x: Optional[float] = None   # Optional normalized ROI crop (0.0 .. 1.0)
    crop_y: Optional[float] = None
    crop_w: Optional[float] = None
    crop_h: Optional[float] = None
    # Resize layered-path (<=2200px) inputs so the NN-probed median symbol span matches
    # `symbol_norm_target_px` before preprocessing. None -> ScaleParams `symbol_norm_enabled`.
    normalize_symbol_scale: Optional[bool] = None
    # Deprecated compatibility flag: large schematics (> LARGE_SHEET_MIN_PX) always run the
    # unified tiled-layered pipeline (backend.recognition.tiling).
    unified_tiling: bool = True


class ERCIssue(BaseModel):
    """Single Electrical Rules Check diagnostic item with severity, location, and fix hint.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    id: str
    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    suggestion: str
    x: Optional[int] = None
    y: Optional[int] = None
    component_id: Optional[str] = None
    net_name: Optional[str] = None
    auto_fixable: bool = False


class NetInfo(BaseModel):
    """Resolved electrical connectivity net listing attached component pins and grid coordinates.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    name: str
    pins: List[str]
    points: List[List[int]]


class ERCReport(BaseModel):
    """Aggregated Electrical Rules Check validation summary, issue list, and extracted net graph.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    valid: bool
    error_count: int
    warning_count: int
    info_count: int
    issues: List[ERCIssue]
    nets: List[NetInfo]
    node_count: int
    component_count: int


class SimulationRequest(BaseModel):
    """Request payload specifying a schematic and DC/AC/transient MNA SPICE analysis parameters.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Pydantic Domain Models).
    """

    schematic: SchematicModel
    analysis: Literal["op", "ac", "tran", "all"] = "all"
    ac_start_hz: float = 10.0
    ac_stop_hz: float = 1_000_000.0
    ac_points_per_dec: int = 25
    ac_input_source: Optional[str] = None
    tran_stop_ms: float = 5.0
    tran_steps: int = 400
    probe_nets: List[str] = Field(default_factory=list)
