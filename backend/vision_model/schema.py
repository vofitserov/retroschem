"""
Unified YOLOv11n-pose class, keypoint, and detection schema for vintage schematic
symbol + pin-keypoint + junction + crossing recognition.

Pure Python stdlib only (zero torch / ultralytics / numpy / cv2 dependencies) so
both training scripts (`.venv-train`) and runtime inference (`.venv`) share one
single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


# ---------------------------------------------------------------------------
# Class definitions (27 classes: IDs 0..25 preserved bit-for-bit; 26 appended)
# ---------------------------------------------------------------------------

CLASS_NAMES: Tuple[str, ...] = (
    "res",          # 0
    "cap",          # 1
    "polcap",       # 2
    "ind",          # 3 (2-to-4-pin independent coil winding: p0, p1, tap1, tap2)
    "transformer",  # 4 (retired reserved slot so IDs 5..26 never shift; windings use `ind`)
    "antenna",      # 5
    "diode",        # 6
    "zener",        # 7
    "npn",          # 8
    "pnp",          # 9
    "njf",          # 10
    "pjf",          # 11
    "nmos",         # 12
    "pmos",         # 13
    "opamp",        # 14
    "ic",           # 15
    "voltage",      # 16
    "gnd",          # 17
    "junction",     # 18
    "crossing",     # 19
    "varres",       # 20
    "varcap",       # 21
    "cap_plus",     # 22
    "ext_port",     # 23
    "ic_pin",       # 24
    "crystal",      # 25
    "switch_pin",   # 26 (wired switch/socket terminal pin: center `pin` + outward wire `exit`)
)

NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

TRANSFORMER_CLASS_ID: int = 4
JUNCTION_CLASS_ID: int = 18
CROSSING_CLASS_ID: int = 19
CAP_PLUS_CLASS_ID: int = 22
EXT_PORT_CLASS_ID: int = 23
IC_PIN_CLASS_ID: int = 24
CRYSTAL_CLASS_ID: int = 25
SWITCH_PIN_CLASS_ID: int = 26

COMPONENT_CLASS_IDS: Tuple[int, ...] = tuple(range(18)) + (20, 21, 23, 25)
COMPONENT_CLASS_NAMES: Tuple[str, ...] = tuple(CLASS_NAMES[i] for i in COMPONENT_CLASS_IDS)


# ---------------------------------------------------------------------------
# Keypoint (pin) definitions: YOLOv11-pose kpt_shape = [4, 3] -> (x, y, vis)
# ---------------------------------------------------------------------------

NUM_KEYPOINTS: int = 4
KPT_DIMS: int = 3
KPT_SHAPE: Tuple[int, int] = (NUM_KEYPOINTS, KPT_DIMS)

KPT_VIS_UNUSED: int = 0
KPT_VIS_OCCLUDED: int = 1
KPT_VIS_VISIBLE: int = 2

CLASS_PIN_NAMES: Dict[str, Tuple[str, ...]] = {
    # 1-pin (terminal / center)
    "gnd": ("gnd",),
    "antenna": ("p0",),
    "ext_port": ("pin",),
    "junction": ("center",),
    "crossing": ("center",),
    "cap_plus": ("center",),
    # 2-pin
    "res": ("p0", "p1"),
    "cap": ("p0", "p1"),
    "varcap": ("p0", "p1"),
    "polcap": ("pos", "neg"),
    "diode": ("anode", "cathode"),
    "zener": ("anode", "cathode"),
    "voltage": ("pos", "neg"),
    "ic_pin": ("pin", "exit"),
    "switch_pin": ("pin", "exit"),
    # 2-to-4-pin independent coil winding (end leads p0->p1 encode 4-way R0/R90/R180/R270;
    # tap1 visible on 3+ pin coils closest to p0, tap2 visible on 4-pin coils closer to p1)
    "ind": ("p0", "p1", "tap1", "tap2"),
    # 3-pin (crystal uses 2 visible keypoints p0, p1 for 2-pin quartz crystals, or all 3 for 3-pin ceramic filters)
    "crystal": ("p0", "p1", "gnd"),
    "varres": ("p0", "p1", "W"),
    "npn": ("B", "C", "E"),
    "pnp": ("B", "C", "E"),
    "njf": ("G", "D", "S"),
    "pjf": ("G", "D", "S"),
    "nmos": ("G", "D", "S"),
    "pmos": ("G", "D", "S"),
    "opamp": ("in_pos", "in_neg", "out"),
    # 4-pin
    "transformer": ("pri1", "pri2", "sec1", "sec2"),
    "ic": ("p0", "p1", "p2", "p3"),
}

CLASS_PIN_COUNT: Dict[str, int] = {
    name: len(pins) for name, pins in CLASS_PIN_NAMES.items()
}


def infer_port_side(px: float, py: float, bbox: Tuple[int, int, int, int]) -> str:
    """Return the nearest bounding-box side (`'L'`, `'R'`, `'T'`, `'B'`) for a pin coordinate.

    Stage: Stage 3 (Pure ONNX Detection Schema).
    Inputs: Pin coordinates `(px, py)` and bounding box `bbox` `(x, y, w, h)` in pixel coords.
    Outputs: Single-character side string `'L'`, `'R'`, `'T'`, or `'B'`.
    """
    x, y, w, h = bbox
    cx = x + 0.5 * max(1, w)
    cy = y + 0.5 * max(1, h)
    dx = (px - cx) / max(1.0, 0.5 * w)
    dy = (py - cy) / max(1.0, 0.5 * h)
    if abs(dx) >= abs(dy):
        return "L" if dx < 0 else "R"
    return "T" if dy < 0 else "B"


# ---------------------------------------------------------------------------
# Vision output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class VisionKeypoint:
    """Single predicted pin / terminal keypoint in original image pixel coords."""
    name: str
    x: float
    y: float
    conf: float = 1.0


@dataclass
class VisionDetection:
    """Detected circuit symbol with bounding box, inferred orientation, and pin keypoints."""
    class_id: int
    comp_type: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in original image coords
    cx: float
    cy: float
    confidence: float
    rotation: str = "R0"             # R0, R90, R180, R270
    keypoints: List[VisionKeypoint] = field(default_factory=list)
    alt_class: str = ""
    alt_conf: float = 0.0

    @property
    def bbox_xyxy(self) -> Tuple[int, int, int, int]:
        """Convert `(x, y, w, h)` bounding box into `(x1, y1, x2, y2)` corners.

        Stage: Stage 3 (Pure ONNX Detection Schema).
        Inputs: Instance `self.bbox` `(x, y, w, h)`.
        Outputs: 4-tuple `(x, y, x + w, y + h)` in the detection's pixel coordinate frame.
        """
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)

    def to_ports(self, min_conf: float = 0.25) -> List[Dict[str, Any]]:
        """Convert visible keypoints into pure stdlib Element-compatible port dicts.

        Stage: Stage 3 (Pure ONNX Detection Schema).
        Inputs: `min_conf` minimum keypoint confidence threshold (default `0.25`).
        Outputs: List of dicts with keys `name`, `x`, `y`, `conf`, `side`, and `source="vision"`.
        """
        ports: List[Dict[str, Any]] = []
        for kp in self.keypoints:
            if kp.conf < min_conf:
                continue
            ports.append(
                {
                    "name": kp.name,
                    "x": float(kp.x),
                    "y": float(kp.y),
                    "conf": float(kp.conf),
                    "side": infer_port_side(kp.x, kp.y, self.bbox),
                    "source": "vision",
                }
            )
        return ports


@dataclass
class VisionJunction:
    """Detected wire junction (solid dot or clean T-junction)."""
    x: float
    y: float
    confidence: float
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)


@dataclass
class VisionCrossing:
    """Detected non-connecting (insulated) 4-way wire crossing."""
    x: float
    y: float
    confidence: float
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)


@dataclass
class VisionCapPlus:
    """Detected capacitor positive-terminal ('+') polarity mark."""
    x: float
    y: float
    confidence: float
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h)

    @property
    def conf(self) -> float:
        """Alias returning `self.confidence` for uniform confidence access.

        Stage: Stage 3 (Pure ONNX Detection Schema).
        Inputs: Instance `self.confidence`.
        Outputs: Float detection confidence score.
        """
        return self.confidence


@dataclass
class VisionResult:
    """Complete YOLOv11n-pose inference result for a schematic image."""
    detections: List[VisionDetection] = field(default_factory=list)
    junctions: List[VisionJunction] = field(default_factory=list)
    crossings: List[VisionCrossing] = field(default_factory=list)
    cap_plus_marks: List[VisionCapPlus] = field(default_factory=list)
    ic_pins: List[VisionDetection] = field(default_factory=list)
    switch_pins: List[VisionDetection] = field(default_factory=list)
    model_name: str = ""
    inference_ms: float = 0.0
    image_width: int = 0
    image_height: int = 0
    tiled: bool = False
    postprocessed: bool = False

    @property
    def ext_ports(self) -> List[VisionDetection]:
        """Return detected external ports (class 23: `ext_port`) with 1 pin keypoint.

        Stage: Stage 3 (Pure ONNX Detection Schema).
        Inputs: Instance `self.detections`.
        Outputs: Filtered list of `VisionDetection` items whose `comp_type == "ext_port"`.
        """
        return [d for d in self.detections if d.comp_type == "ext_port"]

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize compact inference telemetry and entity counts into a JSON-safe dict.

        Stage: Stage 3 & Stage 8 (Pure ONNX Detection Schema / Telemetry).
        Inputs: Instance detection, junction, crossing, cap-plus, and timing fields.
        Outputs: Dict summarizing model name, `inference_ms`, entity counts, and `tiled` flag.
        """
        return {
            "model_name": self.model_name,
            "inference_ms": round(self.inference_ms, 2),
            "detections": len(self.detections),
            "ext_ports": len(self.ext_ports),
            "ic_pins": len(self.ic_pins),
            "switch_pins": len(self.switch_pins),
            "junctions": len(self.junctions),
            "crossings": len(self.crossings),
            "cap_plus_marks": len(self.cap_plus_marks),
            "tiled": self.tiled,
        }
