"""
External edge-pin / board-terminal detection and pin-number OCR for partial and
full vintage analog schematics.

Detects external electrical connections in two complementary ways:
  1. Hollow circular (`○`) and hollow square (`□`) board-edge / module-border /
     terminal-strip posts attached to 1–2 electrical wires (strictly excluding
     transistor envelopes, meters, lamps, junction dots, letters, and internal
     transformer shield rings).
  2. Boundary-exiting electrical wires on partial schematics / cropped tiles
     that run straight to the outer edge margin and carry an adjacent pin number
     or signal/rail port label.

Uses existing `ocr_tokens` first and runs crisp padded native-scale local
OCR micro-crops (`_get_ocr_engine()`, with direct batched `electronics_ocr`
`recognize_general_ocr_crops` fallback for isolated single digits) when no
token sits within ~3.5x terminal radius.

Public API:
  - ExternalPort
  - detect_external_edge_ports(gray, binary, elements, ocr_tokens, ...) -> List[ExternalPort]
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.scale import current_scale, param, px as _spx
from ..ocr.classify import classify_text_token
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import detect_dotted_dashed_outlines, estimate_wire_stroke_width
import logging

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data Model
# ---------------------------------------------------------------------------

@dataclass
class ExternalPort:
    """Detected board-edge terminal post or partial-schematic boundary wire port."""

    x: float  # Exact wire attachment x in working image coordinates
    y: float  # Exact wire attachment y in working image coordinates
    pin_number: Optional[str]  # Parsed pin number if present ("25", "14", "37", "300", "N901")
    label_name: str  # Clean LTspice/SPICE-safe port label ("PIN_25", "26_MUT", "N901", "IN")
    edge_side: str = "PORT"  # Optional legacy metadata ("L" | "R" | "T" | "B" | "BOARD" | "PORT")
    wire_dir: str = "R"  # Direction wire enters the circuit from port: "L" | "R" | "T" | "B"
    confidence: float = 0.85  # Detection + OCR confidence in [0.0, 1.0]
    kind: str = "terminal_post"  # "terminal_post" | "square_pad" | "boundary_wire"
    raw_text: str = ""
    center_x: float = 0.0
    center_y: float = 0.0
    radius: float = 0.0
    source: str = "deterministic"  # "deterministic" | "vision" | "fused"
    base_label: str = ""  # Printed port label prior to unique SPICE suffix disambiguation (_1/_2)

    def to_detected_element(self, idx: int = 1) -> DetectedElement:
        """
        Convert this external port into a unified 1-pin `DetectedElement` (`comp_type="ext_port"`)
        with pin `"1"` at its exact connection point `(x, y)` so line layout wires cleanly
        to and from the port in any direction.
        """
        cx = float(self.center_x) if self.center_x > 0.0 else float(self.x)
        cy = float(self.center_y) if self.center_y > 0.0 else float(self.y)
        rad = max(6.0, float(self.radius) if self.radius > 0.0 else 10.0)
        bx = int(round(cx - rad))
        by = int(round(cy - rad))
        bsz = max(8, int(round(2.0 * rad)))
        disp_label = (self.base_label or self.label_name or "").strip()
        has_ocr_label = bool(
            self.pin_number
            or (self.raw_text or "").strip()
            or (
                disp_label
                and not disp_label.upper().startswith("EXT_")
            )
        )
        return DetectedElement(
            id=f"ext_port_{idx}",
            comp_type="ext_port",
            bbox=(bx, by, bsz, bsz),
            cx=cx,
            cy=cy,
            rotation="R0",
            confidence=float(self.confidence),
            ports=[
                {
                    "name": "1",
                    "x": float(self.x),
                    "y": float(self.y),
                    "side": "C",
                    "source": self.source,
                }
            ],
            refdes=(disp_label if has_ocr_label else None),
            value=(self.pin_number or disp_label or self.label_name),
            annotations={
                "port_label": self.label_name,
                "pin_number": self.pin_number,
                "port_kind": self.kind,
                "edge_side": self.edge_side,
                "raw_text": self.raw_text,
                "radius": float(self.radius),
                "source": self.source,
                "refdes_source": ("ocr" if has_ocr_label else "none"),
            },
            vector_evidence={
                "source": self.source,
                "port_kind": self.kind,
                "radius": float(self.radius),
            },
        )

    def to_net_flag_dict(self) -> Dict[str, Any]:
        """Convert into the `net_flags` dict format consumed by `graph_tracer.py`."""
        return {
            "name": self.label_name,
            "cx": float(self.x),
            "cy": float(self.y),
            "is_ground": self.label_name.upper() in ("GND", "0", "EARTH"),
            "is_external_port": True,
            "pin_number": self.pin_number,
            "edge_side": self.edge_side,
            "wire_dir": self.wire_dir,
            "kind": self.kind,
            "confidence": float(self.confidence),
            "raw_text": self.raw_text,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Port Label Grammar & Normalization (Generic — Delegates to ocr.classify)
# ---------------------------------------------------------------------------

# Universal global power/ground rail names that may repeat across distinct ports
# without unique _1/_2 SPICE suffix disambiguation.
_GLOBAL_PORT_NAMES: Set[str] = {
    "GND",
    "0",
    "EARTH",
    "VCC",
    "VDD",
    "VEE",
    "VSS",
    "+B",
    "-B",
    "B+",
    "B-",
}

# Generic power/ground rail syntax (+B, -B, +B1, +BR, B+, VCC, VDD, VEE, VSS, GND, EARTH)
_POWER_RAIL_RE = re.compile(
    r"^(?:[+-]B[A-Z0-9]{0,4}|B[+-]|VCC|VDD|VEE|VSS|GND|EARTH)$",
    re.IGNORECASE,
)

# Minimal universal electronics I/O & test-point tags (accepted even on un-posted boundary wires)
_CORE_IO_TAGS: Set[str] = {
    "IN",
    "OUT",
    "INPUT",
    "OUTPUT",
    "GND",
    "EARTH",
    "VCC",
    "VDD",
    "VEE",
    "VSS",
    "ANT",
    "TP",
    "AC",
    "DC",
    "RF",
    "IF",
    "AF",
    "AUDIO",
    "VIDEO",
    "CLK",
    "RST",
    "AUX",
    "MIC",
    "LINE",
    "SPK",
    "PRE",
    "MAIN",
    "MONO",
    "STEREO",
    "E",
    "G",
    "L",
    "R",
}

# Universal component RefDes pattern (strictly standard IEEE/IEC RefDes prefixes — no vendor part prefixes!)
_COMPONENT_REFDES_RE = re.compile(
    r"^(?:[RCQLDTUYZFX]\d{1,4}[A-Z]?|(?:VR|TR|IC|SW|CF|ZD|CR|RV|VC|TC)\d{1,4}[A-Z]?)$",
    re.IGNORECASE,
)
_COMPONENT_REFDES_PREFIXES: Set[str] = {
    "R", "C", "Q", "L", "D", "T", "U", "Y", "Z", "F", "X",
    "VR", "TR", "IC", "SW", "CF", "ZD", "CR", "RV", "VC", "TC",
}
_VOLTAGE_CALLOUT_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?\s*V$", re.IGNORECASE)
_DECIMAL_VAL_RE = re.compile(r"^[+-]?\d*\.\d+$")

# Valid alphanumeric connector / board terminal IDs (N901, J301, P14, TP1, CN2, K1)
_TERMINAL_ID_RE = re.compile(r"^(?:N\d{2,4}|J\d{2,4}|P\d{1,3}|TP\d{1,3}|CN\d{1,3}|K\d{1,3})$", re.IGNORECASE)
_BARE_PIN_NUM_RE = re.compile(r"^(\d{1,3})$")
_IMPEDANCE_UNIT_RE = re.compile(r"^(300|75|50|600)\s*(?:Ω|Ω|OHM|OHMS)$", re.IGNORECASE)
# Short board-terminal alphanumeric tags (e.g. A1, B1, E1, M1, P1) excluding standard component RefDes prefixes
_SHORT_PORT_ALNUM_RE = re.compile(r"^[ABEHMNPVWXY]\d$", re.IGNORECASE)
# Units and common English schematic prose words never accepted as standalone signal tags
_SI_UNIT_WORDS: Set[str] = {
    "V", "K", "M", "P", "U", "F", "H", "W", "A", "R",
    "OHM", "OHMS", "KHZ", "MHZ", "GHZ", "PF", "NF", "UF", "MH", "UH", "MA", "MV", "KV", "DB", "HZ",
}
_SHORT_PORT_REJECT_WORDS: Set[str] = _SI_UNIT_WORDS | {
    "OR", "TO", "BY", "OF", "AT", "ON", "NO", "NC", "OK", "IS", "AS", "AN", "IF",
    "OFF", "SEE", "FIG", "ALL", "USE", "FOR", "THE", "AND", "NOT", "MAX", "MIN", "TYP", "NOTE",
    "DC", "AC", "GND", "VCC", "VDD", "VEE", "VSS",
}
_SINGLE_CHAR_PORT_ALLOWED: Set[str] = {"A", "E", "G", "H", "L", "N", "R", "V", "W", "Y"}


def _is_global_port_name(name: str) -> bool:
    up = (name or "").strip().upper()
    return up in _GLOBAL_PORT_NAMES or bool(_POWER_RAIL_RE.fullmatch(up))


def _resolve_symbol_px(elements: Sequence[DetectedElement]) -> float:
    """Resolve current drawing symbol scale (`symbol_px`) from ScaleContext, elements, or reference default."""
    spx = current_scale().symbol_px
    if spx is not None and spx > 0.0:
        return float(spx)
    spans = [
        float(max(el.bbox[2], el.bbox[3]))
        for el in elements
        if el.comp_type not in ("gnd", "ic", "opamp", "opamp2", "ext_port")
        and max(el.bbox[2], el.bbox[3]) > 0
    ]
    if spans:
        return float(np.median(spans))
    return float(param("ref_symbol_px"))


def _is_rejected_component_token(
    compact: str,
    *,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> bool:
    """Return True if `compact` is a component RefDes, value, voltage callout, or semiconductor part number.

    Delegates part-number / value / RefDes classification to `backend.ocr.classify.classify_text_token()`
    rather than maintaining a parallel vendor regex list.
    """
    if not compact:
        return True
    if _VOLTAGE_CALLOUT_RE.fullmatch(compact) or _DECIMAL_VAL_RE.fullmatch(compact):
        return True
    if _COMPONENT_REFDES_RE.fullmatch(compact):
        return True

    # Allow bare pin numbers (1..99, 0, 300, 75) to be judged by the pin-number rule
    # even though E24 values like "27"/"47"/"300" also classify as bare-int values.
    if _BARE_PIN_NUM_RE.fullmatch(compact):
        return False
    if allow_bare_impedance and _IMPEDANCE_UNIT_RE.fullmatch(compact):
        return False
    if _TERMINAL_ID_RE.fullmatch(compact):
        return False

    info = classify_text_token(compact)
    role = info.get("role", "other")
    hint = info.get("comp_hint")
    extra = info.get("extra") or {}

    if role == "part_number":
        return True
    if role == "value":
        if extra.get("is_bare_e24") and compact.isdigit():
            return False
        return True
    if role in ("refdes", "multi_refdes"):
        # Allow un-numbered signal word "ANT" and short alphanumeric terminal tags like "B1"
        if hint == "antenna" and not any(ch.isdigit() for ch in compact):
            return False
        if allow_short_terminal_tag and _SHORT_PORT_ALNUM_RE.fullmatch(compact):
            return False
        return True
    return False


def _is_valid_signal_tag(tag_raw: str) -> bool:
    """Return True if `tag_raw` is a clean short alphabetic/dotted/hyphenated signal tag (not a unit/stopword/part)."""
    t = tag_raw.strip().upper()
    if not t:
        return False
    parts = [p for p in re.split(r"[\s.\-]+", t) if p]
    if not parts or len(parts) > 2:
        return False
    if any(not p.isalpha() for p in parts):
        return False
    joined = "".join(parts)
    if not (2 <= len(joined) <= 6):
        return False
    if joined in _SHORT_PORT_REJECT_WORDS or any(p in _SHORT_PORT_REJECT_WORDS for p in parts if len(p) >= 2):
        return False
    if _is_rejected_component_token(joined, allow_bare_impedance=False, allow_short_terminal_tag=False):
        return False
    return True


def _sanitize_spice_label(text: str) -> str:
    """Produce a compact whitespace-free SPICE/LTspice-safe label name."""
    s = text.strip().upper()
    s = s.replace("Ω", "OHM").replace("Ω", "OHM")
    # Convert interior hyphens between word parts (e.g. "AM-EXT" -> "AM_EXT") while keeping rail signs (+B/-B/B+)
    s = re.sub(r"(?<=[A-Z0-9])-(?=[A-Z0-9])", "_", s)
    s = re.sub(r"[^A-Z0-9_+-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _normalize_port_label(
    raw_text: str,
    *,
    allow_single_letter_ground: bool = True,
    allow_bare_impedance: bool = True,
    allow_short_terminal_tag: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse raw OCR text near a terminal post or boundary wire into
    `(pin_number, clean_label_name)`. Returns `(None, None)` if the text looks
    like a component RefDes, component value, part number, DC voltage, or noise.
    """
    if not raw_text:
        return None, None
    cleaned = re.sub(r"\s+", " ", raw_text.strip())
    # Strip leading/trailing decorative brackets/periods/colons
    cleaned = cleaned.strip(".,:;()[]{}\"'`~|\\")
    if not cleaned:
        return None, None

    # Universal test-point notation: "T.P. 31" / "TP 31" / "T.P.31"
    m_tp = re.match(r"^T\.?\s*P\.?\s*(\d{1,3})$", cleaned, re.IGNORECASE)
    if m_tp:
        num = m_tp.group(1)
        return num, f"TP_{num}"

    # Explicit RF/audio characteristic impedance label (e.g. "300Ω", "75Ω") when requested
    if allow_bare_impedance:
        m_imp = _IMPEDANCE_UNIT_RE.fullmatch(cleaned)
        if m_imp:
            num = m_imp.group(1)
            return num, f"ANT_{num}"

    compact = cleaned.replace(" ", "")

    # Power rail patterns: +B, -B, +B1, +BR, B+, VCC, VDD, VEE, VSS, GND, EARTH
    # (never fuse space-separated tokens like "+B 02" into "+B02")
    if " " not in cleaned and _POWER_RAIL_RE.fullmatch(compact):
        up = compact.upper()
        return None, ("GND" if up == "EARTH" else up)

    # Reject component values, RefDes, DC voltages, and semiconductor/IC part numbers
    if _is_rejected_component_token(
        compact,
        allow_bare_impedance=allow_bare_impedance,
        allow_short_terminal_tag=allow_short_terminal_tag,
    ):
        return None, None

    # Bare terminal number: 1..99 (or 300/75 for antenna posts).
    # Strictly reject leading-zero multi-digit fragments like "047" or "010" (clipped decimal caps!).
    m_num = _BARE_PIN_NUM_RE.fullmatch(compact)
    if m_num:
        num_str = m_num.group(1)
        if len(num_str) > 1 and num_str.startswith("0"):
            return None, None
        val = int(num_str)
        if 1 <= val <= 99:
            return num_str, f"PIN_{num_str}"
        if allow_bare_impedance and val in (300, 75):
            return num_str, f"ANT_{num_str}"
        if val == 0:
            return "0", "PIN_0"
        return None, None

    # Alphanumeric terminal ID: N901..N999, J301, P14, TP1 (no internal whitespace so "K 15" isn't misread as K15)
    if " " not in cleaned and _TERMINAL_ID_RE.fullmatch(compact):
        up = compact.upper()
        return up, up

    # Generic compound: "<num> <TAG>" or "<TAG> <num>" (e.g. "25 S.MET", "26 MUT", "MUT 27", "12 AUX")
    m_num_tag = re.match(r"^(\d{1,2})\s+([A-Z][A-Z0-9.\-]{0,7})$", cleaned, re.IGNORECASE)
    if m_num_tag:
        num_str, tag_raw = m_num_tag.group(1), m_num_tag.group(2).upper()
        if not (len(num_str) > 1 and num_str.startswith("0")) and not _is_rejected_component_token(
            tag_raw, allow_bare_impedance=False, allow_short_terminal_tag=False
        ):
            tag_key = tag_raw.replace(".", "")
            if tag_key in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_raw)):
                return num_str, f"{num_str}_{_sanitize_spice_label(tag_key)}"
            # Even if a trailing tag was partially clipped at a micro-crop edge, preserve the pin number
            # cleanly as long as the trailing fragment is not an SI unit!
            if tag_key not in _SI_UNIT_WORDS:
                return num_str, f"PIN_{num_str}"

    m_tag_num = re.match(r"^([A-Z][A-Z0-9.\-]{1,7})\s+(\d{1,2})$", cleaned, re.IGNORECASE)
    if m_tag_num:
        tag_raw, num_str = m_tag_num.group(1).upper(), m_tag_num.group(2)
        if not (len(num_str) > 1 and num_str.startswith("0")) and not _is_rejected_component_token(
            tag_raw, allow_bare_impedance=False, allow_short_terminal_tag=False
        ):
            tag_key = tag_raw.replace(".", "")
            if tag_key not in _COMPONENT_REFDES_PREFIXES and (
                tag_key in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_raw))
            ):
                return num_str, f"{_sanitize_spice_label(tag_key)}_{num_str}"

    # Generic fused "<num><TAG>" or "<TAG><num>" without space (excluding units, RefDes, and part numbers)
    if " " not in cleaned:
        m_fused1 = re.fullmatch(r"(\d{1,2})([A-Z]{2,5})", compact, re.IGNORECASE)
        if m_fused1:
            num_str, tag_k = m_fused1.group(1), m_fused1.group(2).upper()
            if not (len(num_str) > 1 and num_str.startswith("0")) and (
                tag_k in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_k))
            ):
                return num_str, f"{num_str}_{tag_k}"
        m_fused2 = re.fullmatch(r"([A-Z]{2,5})(\d{1,2})", compact, re.IGNORECASE)
        if m_fused2:
            tag_k, num_str = m_fused2.group(1).upper(), m_fused2.group(2)
            if (
                not (len(num_str) > 1 and num_str.startswith("0"))
                and tag_k not in _COMPONENT_REFDES_PREFIXES
                and (tag_k in _CORE_IO_TAGS or (allow_short_terminal_tag and _is_valid_signal_tag(tag_k)))
            ):
                return num_str, f"{tag_k}_{num_str}"

    up_sp = cleaned.upper()
    up_ns = compact.upper().replace(".", "")

    # Universal core I/O & ground tags (also valid on boundary-exiting wires)
    if up_sp in _CORE_IO_TAGS or up_ns in _CORE_IO_TAGS:
        if len(up_ns) == 1:
            if not allow_single_letter_ground:
                return None, None
            if up_ns in ("G", "E", "L", "R"):
                return (up_ns if up_ns == "G" else None), up_ns
            return None, None
        return None, _sanitize_spice_label(up_ns if up_ns == "TP" else up_sp)

    # Generic short signal/terminal labels beside confirmed hollow/circled terminal posts
    # (e.g. A, Y, H, V, W, N, AL, AR, FM, AM, AM-EXT, L CH, R CH, AFC, VR, AB, A1, B1)
    if allow_short_terminal_tag:
        if " " not in cleaned:
            if len(up_ns) == 1 and up_ns in _SINGLE_CHAR_PORT_ALLOWED:
                return (up_ns if up_ns == "G" else None), up_ns
            if _SHORT_PORT_ALNUM_RE.fullmatch(up_ns):
                return None, up_ns
        if _is_valid_signal_tag(cleaned):
            return None, _sanitize_spice_label(cleaned)

    return None, None


# ---------------------------------------------------------------------------
# Geometric Terminal Post Detection (Hollow `○` and Square `□`)
# ---------------------------------------------------------------------------

def _element_exclusion_boxes(
    elements: Sequence[DetectedElement],
    *,
    symbol_px: float = 67.5,
) -> Tuple[
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[int, int, int, int]],
    List[Tuple[float, float, float]],
]:
    """
    Return:
      - comp_boxes: bboxes `(bx, by, bw, bh)` of real circuit components (including crystal/ind)
      - mag_boxes: bboxes of large inductors/crystals/shield cans (padded exclusion for corner rings!)
      - ic_boxes: bboxes of ICs & op-amps (reject circled IC pin badges around perimeter!)
      - ic_badges: `(cx, cy, radius)` circles of extracted IC/op-amp pin badges
    """
    comp_boxes: List[Tuple[int, int, int, int]] = []
    mag_boxes: List[Tuple[int, int, int, int]] = []
    ic_boxes: List[Tuple[int, int, int, int]] = []
    ic_badges: List[Tuple[float, float, float]] = []
    shield_min_dim = max(36.0, 0.72 * symbol_px)
    for el in elements:
        if el.comp_type == "gnd":
            continue
        bx, by, bw, bh = el.bbox
        if el.comp_type == "crystal":
            # Exclude crystal / ceramic filter bodies directly (both interior and tight rim)
            comp_boxes.append((bx, by, bw, bh))
            if min(bw, bh) >= shield_min_dim:
                mag_boxes.append((bx, by, bw, bh))
        elif el.comp_type == "ind":
            comp_boxes.append((bx, by, bw, bh))
            if min(bw, bh) >= shield_min_dim:
                mag_boxes.append((bx, by, bw, bh))
        elif el.comp_type in ("ic", "opamp", "opamp2"):
            ic_boxes.append((bx, by, bw, bh))
            comp_boxes.append((bx, by, bw, bh))
            for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
                br = float(pin_d.get("badge_radius", 0.0) or 0.0)
                if br > 0.0 and "x" in pin_d and "y" in pin_d:
                    ic_badges.append((float(pin_d["x"]), float(pin_d["y"]), br))
        else:
            # Exclude all active/passive symbols (BJTs, FETs, voltage sources, diodes, resistors, caps)
            comp_boxes.append((bx, by, bw, bh))
    return comp_boxes, mag_boxes, ic_boxes, ic_badges


def _near_ic_perimeter_or_badge(
    x: float,
    y: float,
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    *,
    symbol_px: float = 67.5,
) -> bool:
    badge_pad = max(12.0, 0.24 * symbol_px)
    for bcx, bcy, br in ic_badges:
        if math.hypot(x - bcx, y - bcy) <= max(0.40 * symbol_px, br + badge_pad):
            return True
    large_ic_min = max(120.0, 1.75 * symbol_px)
    large_ic_pad = max(16.0, 0.33 * symbol_px)
    small_ic_pad = max(8.0, min(10.0, 0.15 * symbol_px))
    for bx, by, bw, bh in ic_boxes:
        pad = large_ic_pad if min(bw, bh) >= large_ic_min else small_ic_pad
        if (bx - pad) <= x <= (bx + bw + pad) and (by - pad) <= y <= (by + bh + pad):
            return True
    return False


def _is_solid_dot_not_hollow_post(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
) -> bool:
    """
    Return True if `(cx, cy, r)` is a SOLID black wire junction dot (`●`) or dark
    ink smudge rather than a hollow white-centered circular/square external terminal
    post (`○` / `□`).

    Critically checks `gray` directly (not just `bin_u8`!), because adaptive
    thresholding hollows out large 25-35px solid black Toshiba junction dots into
    fake white rings in `bin_u8` even though their `gray` interior is jet-black (`0..15`)!
    """
    h, w = gray.shape[:2]
    r_core = max(2.0, min(8.0, r * 0.45))
    ri = int(math.ceil(r_core))
    ix, iy = int(round(cx)), int(round(cy))
    x0, x1 = max(0, ix - ri), min(w, ix + ri + 1)
    y0, y1 = max(0, iy - ri), min(h, iy + ri + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_core * r_core)
    dcnt = int(np.sum(disk))
    if dcnt < 4:
        return False
    sub_g = gray[y0:y1, x0:x1]
    disk_g = sub_g[disk]
    mean_g = float(np.mean(disk_g))
    p75_g = float(np.percentile(disk_g, 75))
    max_g = float(np.max(disk_g))
    # Genuine hollow terminal posts (`○`/`□`) have bright white paper inside their core
    # (`p75_g >= 155`, `max_g >= 175`); solid black dots & ink smudges are dark throughout!
    if mean_g < 130.0 and p75_g < 155.0:
        return True
    if max_g < 145.0:
        return True
    # Also check an inner 5x5 patch right at center (catches small solid dots inside larger boxes)
    c5 = gray[max(0, iy - 2) : min(h, iy + 3), max(0, ix - 2) : min(w, ix + 3)]
    if c5.size >= 4 and float(np.mean(c5)) < 95.0 and float(np.max(c5)) < 135.0:
        return True
    return False


def _gnd_exclusion_boxes(elements: Sequence[DetectedElement]) -> List[Tuple[int, int, int, int]]:
    """Return bboxes of detected GND symbols (for scale-relative geometric exclusion)."""
    out: List[Tuple[int, int, int, int]] = []
    for el in elements:
        if el.comp_type == "gnd":
            bx, by, bw, bh = el.bbox
            if bw > 0 and bh > 0:
                out.append((int(bx), int(by), int(bw), int(bh)))
    return out


def _point_near_gnd_box(
    x: float,
    y: float,
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    *,
    margin_frac: float = 0.30,
) -> bool:
    """Return True if `(x, y)` lies on or within `margin_frac * max(gw, gh)` of a detected GND symbol."""
    for gx, gy, gw, gh in gnd_boxes:
        pad = max(6.0, margin_frac * float(max(gw, gh)))
        if (gx - pad) <= x <= (gx + gw + pad) and (gy - pad) <= y <= (gy + gh + pad):
            return True
    return False


def _point_in_boxes(x: float, y: float, boxes: Sequence[Tuple[int, int, int, int]], pad: float = 2.0) -> bool:
    for bx, by, bw, bh in boxes:
        if (bx - pad) <= x <= (bx + bw + pad) and (by - pad) <= y <= (by + bh + pad):
            return True
    return False


def _probe_terminal_wires(
    wire_bin: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    stroke_w: float,
) -> List[Tuple[str, float, float, float]]:
    """
    Probe the 4 cardinal directions (`L`, `R`, `T`, `B`) radiating outward from
    a terminal post `(cx, cy, r)` on `wire_bin` (with dotted/dashed borders
    already removed!) to find genuine straight electrical wire leads attached
    to the post.

    Returns list of `(dir_name, attach_x, attach_y, wire_run_len)`.
    """
    h, w = wire_bin.shape[:2]
    min_run = max(10, int(round(max(r * 1.15, stroke_w * 3.5))))
    max_probe = max(min_run + 16, int(round(max(r * 3.5, stroke_w * 10.0))))
    band_half = max(3, int(round(max(stroke_w * 1.35, r * 0.38))))
    perp_check = max(band_half + 4, int(round(stroke_w * 2.5)) + 3)

    dirs = (("L", -1, 0), ("R", 1, 0), ("T", 0, -1), ("B", 0, 1))
    found: List[Tuple[str, float, float, float]] = []

    for dname, dx, dy in dirs:
        # Walk outward from rim r+1 .. r+max_probe counting continuous wire ink
        start_d = max(2, int(math.floor(r)) + 1)
        end_d = int(math.ceil(r)) + max_probe
        hits = 0
        max_cont = 0
        cur_cont = 0
        gap_allow = 0
        perp_wide = 0
        last_hit_d = start_d

        for step in range(start_d, end_d + 1):
            px = int(round(cx + dx * step))
            py = int(round(cy + dy * step))
            if px < 0 or px >= w or py < 0 or py >= h:
                # Reached tile edge smoothly -> treat as valid exiting wire if already >5px
                if cur_cont >= max(5, int(round(r * 0.6))):
                    max_cont = max(max_cont, min_run)
                break

            if dx != 0:
                y0, y1 = max(0, py - band_half), min(h, py + band_half + 1)
                has_ink = bool(np.any(wire_bin[y0:y1, px] > 0))
                # Check not running along a thick solid block wall
                ya, yb = max(0, py - perp_check), min(h, py + perp_check + 1)
                col_sum = int(np.sum(wire_bin[ya:yb, px] > 0))
            else:
                x0, x1 = max(0, px - band_half), min(w, px + band_half + 1)
                has_ink = bool(np.any(wire_bin[py, x0:x1] > 0))
                xa, xb = max(0, px - perp_check), min(w, px + perp_check + 1)
                col_sum = int(np.sum(wire_bin[py, xa:xb] > 0))

            if has_ink:
                hits += 1
                cur_cont += 1
                gap_allow = 0
                last_hit_d = step
                if cur_cont > max_cont:
                    max_cont = cur_cont
                if col_sum > max(14, int(round(stroke_w * 4.2))):
                    perp_wide += 1
            else:
                gap_allow += 1
                if gap_allow > 3:
                    if cur_cont >= min_run:
                        break
                    cur_cont = 0
                    if step > start_d + max(8, int(round(r * 0.8))) and hits < 4:
                        break

        if max_cont >= min_run and (perp_wide / float(max(1, hits))) < 0.72:
            attach_x = cx + dx * (r + 1.0)
            attach_y = cy + dy * (r + 1.0)
            found.append((dname, attach_x, attach_y, float(last_hit_d - start_d + 1)))

    return found


def sample_circular_ring_coverage(
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    *,
    band: float = 0.0,
    n_ang: Optional[int] = None,
    min_valid: int = 0,
    mean_over_valid: bool = False,
) -> Tuple[float, float, int]:
    """Sample circular rim ink coverage around `(cx, cy)` at radius `r`.

    Returns `(ring_cov, min_quadrant_cov, n_valid)`.
    When `band > 0`, ORs five radial rings in `r + [-band, -0.5*band, 0, +0.5*band, +band]`.
    When `mean_over_valid=True`, `ring_cov` averages over in-bounds samples only.
    """
    h, w = bin_u8.shape[:2]
    n = int(n_ang) if n_ang is not None else max(32, min(72, int(round(2.0 * math.pi * r))))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    offsets = (-band, -0.5 * band, 0.0, 0.5 * band, band) if band > 0.0 else (0.0,)
    hit = np.zeros(n, dtype=np.bool_)
    any_valid = np.zeros(n, dtype=np.bool_)
    for dr in offsets:
        rr = max(1.0, r + dr) if band > 0.0 else r
        xs = np.round(cx + rr * cos_a).astype(np.int32)
        ys = np.round(cy + rr * sin_a).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        any_valid |= valid
        if np.any(valid):
            vi = np.nonzero(valid)[0]
            hit[vi] |= (bin_u8[ys[vi], xs[vi]] > 0)
    n_valid = int(any_valid.sum())
    if n_valid < min_valid or (mean_over_valid and n_valid == 0):
        return 0.0, 0.0, n_valid
    ring_cov = float(np.mean(hit[any_valid])) if mean_over_valid else float(np.mean(hit))
    q_step = max(1, n // 4)
    q_min = min(float(np.mean(hit[q * q_step : (q + 1) * q_step])) for q in range(4))
    return ring_cov, q_min, n_valid


def measure_circular_interior_hollowness(
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r_in: float,
    *,
    gray: Optional[np.ndarray] = None,
    min_disk_px: int = 4,
) -> Tuple[bool, float, float]:
    """Measure foreground ink fill and optional 75th-pct gray brightness inside disk `r_in`.

    Returns `(valid_disk, interior_fill, p75_gray)`.
    """
    h, w = bin_u8.shape[:2]
    ri = int(math.ceil(r_in))
    x0, x1 = max(0, int(round(cx)) - ri), min(w, int(round(cx)) + ri + 1)
    y0, y1 = max(0, int(round(cy)) - ri), min(h, int(round(cy)) + ri + 1)
    if x1 <= x0 or y1 <= y0:
        return False, 1.0, 0.0
    yy, xx = np.ogrid[y0:y1, x0:x1]
    disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (r_in * r_in)
    dcnt = int(np.sum(disk))
    if dcnt < min_disk_px:
        return False, 1.0, 0.0
    p75 = float(np.percentile(gray[y0:y1, x0:x1][disk], 75)) if gray is not None else 255.0
    fill = float(np.sum((bin_u8[y0:y1, x0:x1] > 0) & disk)) / float(dcnt)
    return True, fill, p75


def _verify_circled_number_ring(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    stroke_w: float,
) -> Tuple[bool, float, float]:
    """
    Verify `(cx, cy, r)` is a circled-number terminal post (e.g. `⑦`, `⑧`, `52`):
    crisp full circular rim across all 4 quadrants (`ring_cov >= 0.80`, `quad_min >= 0.65`),
    bright paper moat inside (`p75_gray >= 165`, NEVER a solid black dot!), and moderate
    interior digit ink (`interior_fill <= 0.56`).
    """
    band = max(1.8, min(4.2, stroke_w * 0.85))
    ring_cov, q_min, _ = sample_circular_ring_coverage(bin_u8, cx, cy, r, band=band)
    if ring_cov < 0.80 or q_min < 0.65:
        return False, ring_cov, 1.0

    r_in = max(2.0, r - max(2.0, stroke_w * 0.90))
    ok_disk, interior_fill, p75 = measure_circular_interior_hollowness(
        bin_u8, cx, cy, r_in, gray=gray, min_disk_px=9
    )
    if not ok_disk or p75 < 165.0:
        return False, ring_cov, 1.0
    if interior_fill > 0.56:
        return False, ring_cov, interior_fill
    return True, ring_cov, interior_fill


def _detect_circled_number_posts(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    stroke_w: float,
    ocr_tokens: Sequence[AnnotatedTextToken],
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes: Sequence[Tuple[int, int, int, int]],
    ic_badges: Sequence[Tuple[float, float, float]],
    gnd_boxes: Sequence[Tuple[int, int, int, int]],
    existing_cands: Sequence[Dict[str, Any]],
    *,
    symbol_px: float = 67.5,
) -> List[Dict[str, Any]]:
    """
    Detect circled-number board terminal posts (e.g. `⑦`, `⑧`, `⑨`, `⑩`, `⑪`, `52`)
    whose interior digit ink fails hollow-interior checks (`interior_fill <= 0.16`).
    Strictly requires a bare pin-number OCR token (`1..99`) enclosed by a full 4-quadrant
    circular rim with bright paper moat and >= 1 attached electrical wire, strictly outside
    all component / IC / badge / GND boxes.
    """
    added: List[Dict[str, Any]] = []
    max_tok_dim = max(32.0, 0.56 * symbol_px)
    max_circled_r = max(18.0, 0.35 * symbol_px)
    mag_pad = max(12.0, 0.24 * symbol_px)
    for tok in ocr_tokens:
        if tok.assigned_element_id is not None or float(tok.score) < 0.50:
            continue
        raw_t = (tok.text or "").strip()
        if not _BARE_PIN_NUM_RE.match(raw_t):
            continue
        if len(raw_t) > 1 and raw_t.startswith("0"):
            continue
        val = int(raw_t)
        if not (1 <= val <= 99):
            continue
        tbx, tby, tbw, tbh = tok.bbox
        if max(tbw, tbh) > max_tok_dim or min(tbw, tbh) < 5:
            continue
        cx, cy = float(tok.cx), float(tok.cy)
        if (
            _point_in_boxes(cx, cy, comp_boxes, pad=4.0)
            or _point_in_boxes(cx, cy, mag_boxes, pad=mag_pad)
            or (gnd_boxes and _point_near_gnd_box(cx, cy, gnd_boxes, margin_frac=0.30))
            or _near_ic_perimeter_or_badge(cx, cy, ic_boxes, ic_badges, symbol_px=symbol_px)
        ):
            continue
        if any(math.hypot(cx - float(ec["cx"]), cy - float(ec["cy"])) <= max(14.0, float(ec["r"]) * 1.4) for ec in existing_cands):
            continue
        if any(math.hypot(cx - float(ec["cx"]), cy - float(ec["cy"])) <= max(14.0, float(ec["r"]) * 1.4) for ec in added):
            continue

        span = max(float(tbw), float(tbh))
        r_lo = max(9.5, 0.55 * span)
        # Scale-relative radius ceiling so oversized rotary-switch contact circles are rejected
        r_hi = min(max_circled_r, max(r_lo + 3.0, 1.25 * span))
        if r_hi < r_lo:
            continue
        best_r: Optional[Tuple[float, float]] = None
        for r_try in np.linspace(r_lo, r_hi, 8):
            ok_c, rcov_c, _ = _verify_circled_number_ring(gray, bin_u8, cx, cy, float(r_try), stroke_w)
            if ok_c and rcov_c >= 0.85:
                if best_r is None or rcov_c > best_r[0]:
                    best_r = (rcov_c, float(r_try))
        if best_r is None:
            continue
        rcov_f, r_f = best_r
        wires = _probe_terminal_wires(wire_bin, cx, cy, r_f, stroke_w)
        if not wires:
            wires = _probe_terminal_wires(bin_u8, cx, cy, r_f, stroke_w)
        if not (1 <= len(wires) <= 4):
            continue
        added.append(
            {
                "cx": cx,
                "cy": cy,
                "r": r_f,
                "kind": "terminal_post",
                "geom_score": min(0.95, 0.72 + 0.25 * rcov_f),
                "wires": wires,
                "source": "deterministic",
                "circled_num": raw_t,
            }
        )
    return added


def _verify_hollow_ring(
    bin_u8: np.ndarray, cx: float, cy: float, r: float, stroke_w: float
) -> Tuple[bool, float, float]:
    """
    Verify `(cx, cy, r)` is a crisp hollow ring (`○`) with high circumference
    ink coverage (`>= 0.78`) and an empty white interior (`fill < 0.16`, NEVER
    a transistor envelope with base bar/arrows or a meter with arrow!).
    """
    band = max(1.5, min(4.0, stroke_w * 0.75))
    ring_cov, _, _ = sample_circular_ring_coverage(bin_u8, cx, cy, r, band=band)
    if ring_cov < 0.78:
        return False, ring_cov, 1.0

    r_in = max(1.5, r - max(1.5, stroke_w * 0.85))
    ok_disk, interior_fill, _ = measure_circular_interior_hollowness(
        bin_u8, cx, cy, r_in, min_disk_px=4
    )
    if not ok_disk:
        return False, ring_cov, 1.0
    max_fill = 0.20 if ring_cov >= 0.90 else 0.16
    if interior_fill > max_fill:
        return False, ring_cov, interior_fill

    return True, ring_cov, interior_fill


def _detect_terminal_post_candidates(
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    stroke_w: float,
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    mag_boxes: Sequence[Tuple[int, int, int, int]],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    symbol_px: float = 67.5,
) -> List[Dict[str, Any]]:
    """
    Detect candidate hollow circular (`○`) and hollow square (`□`) terminal posts
    directly from interior hole contours, filtering out letters,
    components, meters, and transformer corner rings.
    """
    h, w = bin_u8.shape[:2]
    ref_sym = float(param("ref_symbol_px"))
    sym_scale = max(0.75, symbol_px / max(1.0, ref_sym))
    min_r = 4.0
    max_r = min(36.0 * sym_scale, max(20.0 * sym_scale, stroke_w * 9.0))
    max_sq_r = min(20.0 * sym_scale, max(14.0 * sym_scale, stroke_w * 5.0))

    # Build quick OCR text bboxes (for rejecting hollow letters 'O', '0', 'D', 'P', '8')
    text_boxes = [
        (tok.bbox[0], tok.bbox[1], tok.bbox[2], tok.bbox[3], len(tok.text.strip()))
        for tok in ocr_tokens
        if tok.bbox[2] >= 4 and tok.bbox[3] >= 4 and tok.score >= 0.40
    ]

    raw_cands: List[Tuple[float, float, float, str, float]] = []  # (cx, cy, r, kind, geom_score)

    # 1. Extract interior hole contours via RETR_TREE (works even when post is fused to wires & borders!)
    contours, hierarchy = cv2.findContours(bin_u8, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if contours and hierarchy is not None:
        hier = hierarchy[0]
        for idx, cnt in enumerate(contours):
            if hier[idx][3] < 0:
                continue  # Must be an interior white hole!
            area = float(cv2.contourArea(cnt))
            if area < 14.0 or area > math.pi * (max_r + 2.0) ** 2:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if min(bw, bh) < 4 or max(bw, bh) > int(round(2.0 * max_r + 6)):
                continue
            aspect = max(bw, bh) / float(max(1, min(bw, bh)))
            if aspect > 1.42:
                continue
            perim = float(cv2.arcLength(cnt, True))
            if perim < 12.0:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)

            cx = bx + 0.5 * bw
            cy = by + 0.5 * bh
            r_inner = 0.25 * (bw + bh)
            r_outer = r_inner + max(1.0, stroke_w * 0.55)
            if not (min_r <= r_outer <= max_r):
                continue

            # Reject if inside any detected component or near a transformer/inductor shield can
            if _point_in_boxes(cx, cy, comp_boxes, pad=3.0):
                continue
            if _point_in_boxes(cx, cy, mag_boxes, pad=max(16.0, r_outer * 1.6)):
                continue

            # Reject if strictly inside a multi-char OCR text word (e.g. 'O'/'0' in "300" / "100K")
            # without rejecting a genuine terminal circle merely grazed by a tall DBNet label box!
            in_text = False
            for tbx, tby, tbw, tbh, tlen in text_boxes:
                if tlen >= 2 and tbx <= cx <= tbx + tbw and tby <= cy <= tby + tbh:
                    if (2.0 * r_outer) <= 0.92 * min(tbw, tbh) and max(tbw, tbh) >= 2.0 * r_outer:
                        in_text = True
                        break
            if in_text:
                continue

            # Distinguish hollow square/rectangular contours (rect_fill >= 0.85) from hollow
            # circles (rect_fill <= ~0.785): compact 4-vertex squares within max_sq_r are square
            # terminal pads; larger square/rectangular component bodies never fall through to circles.
            rect_fill = area / float(max(1, bw * bh))
            approx = cv2.approxPolyDP(cnt, 0.06 * perim, True)
            if rect_fill >= 0.85:
                if len(approx) == 4 and aspect <= 1.25 and min(bw, bh) >= 7 and r_outer <= max_sq_r:
                    raw_cands.append((cx, cy, r_outer, "square_pad", rect_fill))
            elif circ >= 0.58:
                # Confirm crisp hollow circle ring (tolerant of 1-2px stipple graze inside contour
                # because _verify_hollow_ring strictly enforces ring_cov >= 0.78 & interior_fill <= 0.16!)
                ok_ring, ring_cov, int_fill = _verify_hollow_ring(bin_u8, cx, cy, r_outer, stroke_w)
                if ok_ring:
                    raw_cands.append((cx, cy, r_outer, "terminal_post", ring_cov - 0.5 * int_fill))

    # Deduplicate overlapping circle/square candidates (prefer higher geom_score)
    raw_cands.sort(key=lambda t: t[4], reverse=True)
    dedup: List[Dict[str, Any]] = []
    for cx, cy, r, kind, gscore in raw_cands:
        if any(math.hypot(cx - d["cx"], cy - d["cy"]) <= max(8.0, 1.15 * max(r, d["r"])) for d in dedup):
            continue
        wires = _probe_terminal_wires(wire_bin, cx, cy, r, stroke_w)
        # Allow up to 4 arms (a terminal post sitting on an unerased border dash + pass-through wire
        # naturally has 2 border arms + 2 wire arms; 4-way wire junctions are filled dots, never hollow rings!).
        if not (1 <= len(wires) <= 4):
            # Fallback: probe on full bin_u8 ONLY if wire_bin masked out a single wire touching a border
            wires_fb = _probe_terminal_wires(bin_u8, cx, cy, r, stroke_w)
            if not (1 <= len(wires_fb) <= 4):
                continue
            wires = wires_fb
        dedup.append(
            {
                "cx": cx,
                "cy": cy,
                "r": r,
                "kind": kind,
                "geom_score": gscore,
                "wires": wires,
            }
        )

    return dedup


def _dist_to_border_tracks(
    x: float, y: float, border_tracks: Sequence[Tuple[str, float, float, float]]
) -> Tuple[float, Optional[str]]:
    """Return (min_dist, track_orient) from point (x, y) to any dotted/dashed border track."""
    best_d = 1e9
    best_o: Optional[str] = None
    for bo, bc, ba, bb in border_tracks:
        if bo == "H":
            px = min(max(x, ba), bb)
            d = math.hypot(x - px, y - bc)
        else:
            py = min(max(y, ba), bb)
            d = math.hypot(x - bc, y - py)
        if d < best_d:
            best_d = d
            best_o = bo
    return best_d, best_o


# ---------------------------------------------------------------------------
# Local Native OCR Micro-Crop + Pure electronics_ocr Single-Digit Fallback
# ---------------------------------------------------------------------------

def _run_local_port_ocr(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    stroke_w: float,
    *,
    is_strip_terminal: bool = False,
) -> List[Tuple[str, float, float, float]]:
    """
    Run crisp padded native-scale local OCR (`_get_ocr_engine()`) + direct batched
    `electronics_ocr` (`recognize_general_ocr_crops`) on a tight local neighborhood
    around `(cx, cy)` when existing `ocr_tokens` had no match within ~3.5x radius.
    Returns list of `(text, score, global_cx, global_cy)`.
    """
    h, w = gray.shape[:2]
    # Search box around terminal post; widen opposite the wire direction on terminal strips
    rad_base = max(68, int(round(r * 6.0)))
    left_ext = rad_base
    right_ext = rad_base
    top_ext = rad_base
    bot_ext = rad_base

    if len(wire_dirs) == 1:
        wd = wire_dirs[0]
        opp_ext = max(160, int(round(r * 13.5))) if is_strip_terminal else max(112, int(round(r * 9.5)))
        near_ext = max(62, int(round(r * 2.2))) if is_strip_terminal else rad_base
        if wd == "R":
            left_ext = opp_ext
            right_ext = near_ext
        elif wd == "L":
            right_ext = opp_ext
            left_ext = near_ext
        elif wd == "B":
            top_ext = opp_ext
            bot_ext = near_ext
        elif wd == "T":
            bot_ext = opp_ext
            top_ext = near_ext

    x0 = max(0, int(math.floor(cx - left_ext)))
    x1 = min(w, int(math.ceil(cx + right_ext)))
    y0 = max(0, int(math.floor(cy - top_ext)))
    y1 = min(h, int(math.ceil(cy + bot_ext)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return []

    crop_g = gray[y0:y1, x0:x1].copy()
    # Mask out the terminal circle ring itself & dotted border ink so DBNet isolates adjacent digits cleanly
    lcx = int(round(cx - x0))
    lcy = int(round(cy - y0))
    bg_fill = int(round(float(np.percentile(crop_g, 88))))
    cv2.circle(crop_g, (lcx, lcy), int(math.ceil(r + max(2.0, stroke_w * 0.9))), bg_fill, -1)
    if dotted_mask is not None and dotted_mask.shape[:2] == gray.shape[:2]:
        dm_sub = dotted_mask[y0:y1, x0:x1] > 0
        if np.any(dm_sub):
            crop_g[dm_sub] = bg_fill

    # Remove long straight wires from crop copy so detector and electronics_ocr see crisp isolated digits!
    sub_bin_crop = (bin_u8[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
    cv2.circle(sub_bin_crop, (lcx, lcy), int(math.ceil(r + max(2.0, stroke_w * 0.9))), 0, -1)
    if dotted_mask is not None and dotted_mask.shape[:2] == gray.shape[:2]:
        sub_bin_crop[dotted_mask[y0:y1, x0:x1] > 0] = 0
    wl_clean = max(28, int(round(r * 2.8)))
    h_wire_m = cv2.morphologyEx(sub_bin_crop, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wl_clean, 1)))
    v_wire_m = cv2.morphologyEx(sub_bin_crop, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wl_clean)))
    wire_erase_m = cv2.dilate(cv2.bitwise_or(h_wire_m, v_wire_m), np.ones((3, 3), dtype=np.uint8))
    crop_g_clean = crop_g.copy()
    crop_g_clean[wire_erase_m > 0] = bg_fill

    # Upscale small crops so tiny 10-18px pin numbers sit in the detector's ~28-38px sweet spot
    scale = 2.0 if r < 16.0 else 1.0
    if scale > 1.01:
        crop_scaled = cv2.resize(crop_g_clean, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        crop_scaled = crop_g_clean
    crop_bgr = cv2.cvtColor(crop_scaled, cv2.COLOR_GRAY2BGR)

    raw_res = None
    try:
        from .ocr_annotator import _get_ocr_engine, _pad_crop_for_native_ocr

        ocr = _get_ocr_engine()
        padded = _pad_crop_for_native_ocr(crop_bgr, min_side=64)
        raw_res, _ = ocr(padded)
    except Exception:
        raw_res = None

    results: List[Tuple[str, float, float, float]] = []
    min_rim_dist = r + max(5.0, stroke_w * 1.2)
    if raw_res:
        for item in raw_res:
            if not item or len(item) < 3:
                continue
            pts, txt, score = item[0], str(item[1]).strip(), float(item[2])
            if not txt or score < 0.35 or txt == "0":
                continue
            xs = [float(p[0]) / scale for p in pts]
            ys = [float(p[1]) / scale for p in pts]
            gx = x0 + 0.5 * (min(xs) + max(xs))
            gy = y0 + 0.5 * (min(ys) + max(ys))
            # Reject stray detections centered on the erased terminal ring rim itself
            if math.hypot(gx - cx, gy - cy) < min_rim_dist:
                continue
            # On single-wire terminal strips, reject single-digit artifacts on the wire-exiting side
            if is_strip_terminal and len(wire_dirs) == 1 and len(txt) <= 1:
                wd_c = wire_dirs[0]
                if (
                    (wd_c == "R" and gx > cx + r)
                    or (wd_c == "L" and gx < cx - r)
                    or (wd_c == "B" and gy > cy + r)
                    or (wd_c == "T" and gy < cy - r)
                ):
                    continue
            results.append((txt, score, gx, gy))

    # Pure `electronics_ocr` isolated-glyph fallback for single digits ('1'..'9', 'G', 'E')
    has_valid_port_tok = any(_normalize_port_label(t[0])[1] is not None for t in results)
    if not has_valid_port_tok:
        try:
            from .electronics_ocr import is_electronics_ocr_available, recognize_general_ocr_crops

            if is_electronics_ocr_available():
                sub_glyph = cv2.bitwise_and(sub_bin_crop, cv2.bitwise_not(wire_erase_m))

                # Group nearby glyph CCs horizontally into tight word boxes
                dil = cv2.dilate(sub_glyph, cv2.getStructuringElement(cv2.MORPH_RECT, (max(7, int(round(r * 0.75))), 3)))
                n_c, _, st, ct = cv2.connectedComponentsWithStats(dil, connectivity=8)
                glyph_crops: List[Tuple[np.ndarray, float, float, float]] = []
                min_glyph_h = max(7, int(round(r * 0.65)))
                min_rim_dist = r + max(5.0, stroke_w * 1.2)
                for ci in range(1, n_c):
                    gx0 = int(st[ci, cv2.CC_STAT_LEFT])
                    gy0 = int(st[ci, cv2.CC_STAT_TOP])
                    gbw = int(st[ci, cv2.CC_STAT_WIDTH])
                    gbh = int(st[ci, cv2.CC_STAT_HEIGHT])
                    if not (min_glyph_h <= gbh <= max(52, int(round(r * 4.0))) and 3 <= gbw <= max(140, int(round(r * 9.0)))):
                        continue
                    gcx = float(ct[ci][0])
                    gcy = float(ct[ci][1])
                    d_c = math.hypot(gcx - lcx, gcy - lcy)
                    if d_c < min_rim_dist or d_c > max(58.0, r * 5.0):
                        continue
                    pad_g = 4
                    cx0 = max(0, gx0 - pad_g)
                    cy0 = max(0, gy0 - pad_g)
                    cx1 = min(crop_g_clean.shape[1], gx0 + gbw + pad_g)
                    cy1 = min(crop_g_clean.shape[0], gy0 + gbh + pad_g)
                    gpatch = crop_g_clean[cy0:cy1, cx0:cx1]
                    if gpatch.size == 0:
                        continue
                    gpatch_pad = cv2.copyMakeBorder(gpatch, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=bg_fill)
                    glyph_crops.append((gpatch_pad, d_c, x0 + gcx, y0 + gcy))

                glyph_crops.sort(key=lambda t: t[1])
                glyph_crops = glyph_crops[:6]
                if glyph_crops:
                    rec_out = recognize_general_ocr_crops([gc[0] for gc in glyph_crops], strip_borders=True)
                    retry_idxs: List[int] = []
                    for gi, ((txt_r, sc_r), (_, _, gx_c, gy_c)) in enumerate(zip(rec_out, glyph_crops)):
                        txt_s = str(txt_r).strip()
                        min_cc_sc = 0.82 if len(txt_s) <= 1 else 0.72
                        if txt_s and txt_s != "0" and float(sc_r) >= min_cc_sc:
                            results.append((txt_s, float(sc_r), gx_c, gy_c))
                        else:
                            retry_idxs.append(gi)
                    if retry_idxs:
                        rec_raw = recognize_general_ocr_crops(
                            [glyph_crops[gi][0] for gi in retry_idxs],
                            strip_borders=False,
                        )
                        for gi, (txt_r, sc_r) in zip(retry_idxs, rec_raw):
                            txt_s = str(txt_r).strip()
                            min_cc_sc = 0.84 if len(txt_s) <= 1 else 0.75
                            if txt_s and txt_s != "0" and float(sc_r) >= min_cc_sc:
                                _, _, gx_c, gy_c = glyph_crops[gi]
                                results.append((txt_s, float(sc_r), gx_c, gy_c))
        except Exception:
            _log.warning("external_ports._run_local_port_ocr: optional step failed", exc_info=True)

    return results


def _match_label_for_terminal(
    cx: float,
    cy: float,
    r: float,
    wire_dirs: Sequence[str],
    all_terminal_centers: Sequence[Tuple[float, float]],
    ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_tok_idxs: Set[int],
    gray: np.ndarray,
    bin_u8: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
    *,
    is_strip_terminal: bool,
    enable_local_ocr: bool,
    ocr_budget: List[int],
    claimed_tok_pts: Optional[List[Tuple[float, float]]] = None,
    symbol_px: float = 67.5,
) -> Tuple[Optional[str], Optional[str], str, float]:
    """
    Find & normalize the pin number / port label adjacent to terminal `(cx, cy, r)`.
    Uses Voronoi nearest-terminal ownership + `claimed_tok_idxs` / `claimed_tok_pts` so
    adjacent posts NEVER steal each other's pin numbers (even via local OCR fallback).
    Returns `(pin_number, label_name, raw_text, confidence)`.
    """
    def _owned_by_other_terminal(tx: float, ty: float, d_self: float) -> bool:
        for ocx, ocy in all_terminal_centers:
            if abs(ocx - cx) < 1.0 and abs(ocy - cy) < 1.0:
                continue
            if math.hypot(tx - ocx, ty - ocy) < d_self * 0.86:
                return True
        return False

    claimed_tol = max(14.0, 0.27 * symbol_px)

    def _near_claimed_pt(tx: float, ty: float) -> bool:
        if not claimed_tok_pts:
            return False
        return any(math.hypot(tx - px, ty - py) <= claimed_tol for px, py in claimed_tok_pts)

    # Gather candidate OCR tokens around (cx, cy)
    search_r = max(1.15 * symbol_px, r * 6.5)
    strip_r = max(2.65 * symbol_px, r * 14.0) if is_strip_terminal else search_r

    near_toks: List[Tuple[float, str, float, float, float, int, bool]] = []  # (dist, text, score, tx, ty, tidx, is_val)
    for tidx, tok in enumerate(ocr_tokens):
        if tidx in claimed_tok_idxs or tok.assigned_element_id is not None:
            continue
        if _near_claimed_pt(tok.cx, tok.cy):
            continue
        if tok.role in ("refdes", "part_number", "multi_refdes"):
            # Allow terminal IDs like N901 / J301 even if OCR tagged them as refdes-like
            if not _TERMINAL_ID_RE.match(tok.text.strip()):
                continue
        # Never steal passive component values (e.g. '.047' -> PIN_47, '100K' -> PIN_10,
        # '0.64' -> PIN_64) as external terminal port labels; keep bare integers & '300'/'75'.
        if tok.role == "value" and tok.comp_hint in ("cap", "polcap", "varcap", "res", "varres", "ind", "crystal"):
            continue
        dx = tok.cx - cx
        dy = tok.cy - cy
        d = math.hypot(dx, dy)
        # Never match a hollow terminal circle itself misread as '0' / 'O' / 'C' by text detection!
        t_clean_g = tok.text.strip().upper()
        if d < r + max(4.0, stroke_w * 1.2) and len(t_clean_g) <= 1 and t_clean_g in ("0", "O", "C", "Q"):
            continue
        if _owned_by_other_terminal(tok.cx, tok.cy, d):
            continue
        is_val_tok = tok.role == "value" and t_clean_g not in ("300", "75")
        if d <= search_r:
            near_toks.append((d, tok.text, float(tok.score), tok.cx, tok.cy, tidx, is_val_tok))
        elif is_strip_terminal and len(wire_dirs) == 1 and d <= strip_r:
            wd = wire_dirs[0]
            # Strictly opposite side of exiting wire & aligned along the perpendicular axis
            if (
                (wd == "R" and dx < -r and abs(dy) <= max(56.0, r * 3.2))
                or (wd == "L" and dx > r and abs(dy) <= max(56.0, r * 3.2))
                or (wd == "B" and dy < -r and abs(dx) <= max(56.0, r * 3.2))
                or (wd == "T" and dy > r and abs(dx) <= max(56.0, r * 3.2))
            ):
                near_toks.append((d * 0.65, tok.text, float(tok.score), tok.cx, tok.cy, tidx, is_val_tok))

    def _pick_best(
        cands: List[Tuple[float, str, float, float, float, int, bool]],
    ) -> Tuple[Optional[str], Optional[str], str, float, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]:
        # Evaluate single tokens AND tightly paired compound tokens (e.g. "25" + "S.MET", "T.P." + "31")
        scored: List[Tuple[float, Optional[str], str, str, float, float, Tuple[int, ...], Tuple[Tuple[float, float], ...]]] = []
        short_tag_max_d = strip_r if is_strip_terminal else max(0.80 * symbol_px, r * 5.2)
        # Single tokens
        for d, txt, sc, tx, ty, tidx, is_val_tok in cands:
            allow_short = (d <= short_tag_max_d and sc >= 0.55)
            pnum, lname = _normalize_port_label(txt, allow_short_terminal_tag=allow_short)
            if lname is not None:
                # Strong preference for a pin number centered INSIDE a circled-number terminal post
                inside_bonus = 45.0 if (pnum is not None and d <= max(8.0, r * 0.65)) else 0.0
                t_up = txt.strip().upper().replace(".", "")
                is_core = (t_up in _CORE_IO_TAGS) or bool(_POWER_RAIL_RE.fullmatch(t_up))
                is_multi_tag = (not pnum) and (2 <= len(t_up) <= 6)
                # Balanced preference: numeric pins & core/multi-char port tags tie cleanly by distance,
                # while OCR tokens classified as component values get a mild tie-break penalty (+8px).
                num_bonus = 6.0 if (pnum is not None or is_core) else (4.0 if is_multi_tag else 0.0)
                val_pen = 8.0 if is_val_tok else 0.0
                rank = d + val_pen - inside_bonus - num_bonus - 10.0 * sc
                scored.append((rank, pnum, lname, txt, sc, d, (tidx,) if tidx >= 0 else (), ((tx, ty),)))
        # Adjacent compound pairs
        n_c = len(cands)
        for i in range(n_c):
            d1, t1, s1, x1, y1, ti1, _ = cands[i]
            for j in range(i + 1, n_c):
                d2, t2, s2, x2, y2, ti2, _ = cands[j]
                if math.hypot(x1 - x2, y1 - y2) > max(1.55 * symbol_px, r * 7.2):
                    continue
                # Never fuse two unrelated bare pin numbers (e.g. "4" + "5" -> "45")
                t1_c, t2_c = t1.strip().strip("()."), t2.strip().strip("().")
                if t1_c.isdigit() and t2_c.isdigit():
                    continue
                # Only pair two non-numeric tokens when they sit on the SAME horizontal text line
                # (prevents vertically stacked column labels like "B" above "FM" from fusing!).
                has_digit_part = t1_c.isdigit() or t2_c.isdigit()
                same_h_line = abs(y1 - y2) <= max(12.0, r * 0.85)
                if not has_digit_part and not same_h_line:
                    continue
                # Order left-to-right or top-to-bottom
                if abs(y1 - y2) <= max(20.0, r * 1.5):
                    comb = f"{t1} {t2}" if x1 <= x2 else f"{t2} {t1}"
                else:
                    comb = f"{t1} {t2}" if y1 <= y2 else f"{t2} {t1}"
                d_pair = min(d1, d2)
                pnum, lname = _normalize_port_label(
                    comb, allow_short_terminal_tag=(d_pair <= short_tag_max_d)
                )
                # Require the compound pair to actually preserve BOTH pieces (never award a
                # compound bonus when the trailing token was discarded into a bare PIN_N!)
                if lname is not None and not (pnum is not None and lname == f"PIN_{pnum}"):
                    sc_pair = 0.5 * (s1 + s2)
                    tids = tuple(t for t in (ti1, ti2) if t >= 0)
                    # Strong preference for rich compound labels ("25 S.MET", "26 MUT", "T.P. 31")
                    rank = d_pair - 40.0 - 10.0 * sc_pair
                    scored.append((rank, pnum, lname, comb, sc_pair, d_pair, tids, ((x1, y1), (x2, y2))))

        if not scored:
            return None, None, "", 0.0, 1e9, (), ()
        scored.sort(key=lambda t: t[0])
        _, pnum, lname, raw_t, sc, best_d, used_tids, used_pts = scored[0]
        return pnum, lname, raw_t, sc, best_d, used_tids, used_pts

    pnum, lname, raw_t, sc, best_d, used_tids, used_pts = _pick_best(near_toks)

    # Trigger crisp padded local OCR micro-crop when no existing valid token sits within ~3.5x radius
    # (skip when global OCR already found a high-confidence pin number or close port tag!)
    already_clean_pin = (
        lname is not None
        and sc >= 0.85
        and ((pnum is not None and best_d <= max(54.0, r * 4.8)) or best_d <= max(38.0, r * 3.8))
    )
    need_local = (
        (lname is None or (not already_clean_pin and best_d > max(38.0, r * 3.5)))
        and enable_local_ocr
        and ocr_budget[0] > 0
    )
    if need_local:
        ocr_budget[0] -= 1
        loc_hits = _run_local_port_ocr(
            gray,
            bin_u8,
            dotted_mask,
            cx,
            cy,
            r,
            wire_dirs,
            stroke_w,
            is_strip_terminal=is_strip_terminal,
        )
        if loc_hits:
            loc_cands = []
            for txt, lsc, gx, gy in loc_hits:
                d_loc = math.hypot(gx - cx, gy - cy)
                if _owned_by_other_terminal(gx, gy, d_loc) or _near_claimed_pt(gx, gy):
                    continue
                loc_cands.append((d_loc, txt, lsc, gx, gy, -1, False))
            if loc_cands:
                lpnum, llname, lraw, lsc, lbest_d, lused_tids, lused_pts = _pick_best(loc_cands + near_toks)
                # Never let a local-OCR single-digit guess overwrite an already-valid global letter/tag label!
                is_weak_1d_override = (
                    lname is not None
                    and not pnum
                    and lpnum is not None
                    and len(lpnum) == 1
                    and lbest_d >= best_d - 10.0
                )
                if llname is not None and not is_weak_1d_override and (lname is None or lbest_d < best_d - 6.0):
                    pnum, lname, raw_t, sc, used_tids, used_pts = lpnum, llname, lraw, lsc, lused_tids, lused_pts

    for tid in used_tids:
        if tid >= 0:
            claimed_tok_idxs.add(tid)
    if claimed_tok_pts is not None and used_pts:
        claimed_tok_pts.extend(used_pts)

    return pnum, lname, raw_t, sc


# ---------------------------------------------------------------------------
# Boundary-Exiting Wire Detection (Partial Schematics / Cropped Tiles)
# ---------------------------------------------------------------------------

def _detect_boundary_wire_ports(
    gray: np.ndarray,
    bin_u8: np.ndarray,
    wire_bin: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    ocr_tokens: Sequence[AnnotatedTextToken],
    claimed_tok_idxs: Set[int],
    comp_boxes: Sequence[Tuple[int, int, int, int]],
    existing_terminal_pts: Sequence[Tuple[float, float, float]],
    traced_segments: Optional[Sequence[Any]],
    stroke_w: float,
    *,
    enable_local_ocr: bool,
    ocr_budget: List[int],
    ic_boxes: Sequence[Tuple[int, int, int, int]] = (),
    gnd_boxes: Sequence[Tuple[int, int, int, int]] = (),
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> List[ExternalPort]:
    """
    Detect wires running straight to the outer edge margin (within ~5% of tile
    border) on partial schematics / cropped tiles that carry an adjacent OCR
    pin number (`1..99`, `N901..N999`) or port/rail label (`IN`, `OUT`, `+B`,
    `+BR`, `GND`, `300Ω`, `L CH`, `R CH`).
    Edges marked True in `seam_edges = (L, T, R, B)` are interior tile seams
    on a tiled sheet and are skipped so seam-crossing wires are not misclassified
    as external ports or burned on local OCR crops.
    """
    seam_l, seam_t, seam_r, seam_b = seam_edges if seam_edges is not None else (False, False, False, False)
    if seam_l and seam_t and seam_r and seam_b:
        return []
    h, w = bin_u8.shape[:2]
    margin_x = max(14, min(64, int(round(w * 0.05))))
    margin_y = max(14, min(64, int(round(h * 0.05))))
    min_run = max(20, int(round(stroke_w * 6.5)))

    # Collect boundary wire entry points: (x, y, edge_side, wire_dir)
    boundary_tips: List[Tuple[float, float, str, str]] = []

    # 1. Use traced_segments if available
    if traced_segments:
        for seg in traced_segments:
            if seg.orient == "H":
                x_lo, x_hi = min(float(seg.x1), float(seg.x2)), max(float(seg.x1), float(seg.x2))
                yc = 0.5 * (float(seg.y1) + float(seg.y2))
                if x_hi - x_lo >= min_run:
                    if not seam_l and x_lo <= margin_x:
                        boundary_tips.append((x_lo, yc, "L", "R"))
                    if not seam_r and x_hi >= w - margin_x:
                        boundary_tips.append((x_hi, yc, "R", "L"))
            else:
                y_lo, y_hi = min(float(seg.y1), float(seg.y2)), max(float(seg.y1), float(seg.y2))
                xc = 0.5 * (float(seg.x1) + float(seg.x2))
                if y_hi - y_lo >= min_run:
                    if not seam_t and y_lo <= margin_y:
                        boundary_tips.append((xc, y_lo, "T", "B"))
                    if not seam_b and y_hi >= h - margin_y:
                        boundary_tips.append((xc, y_hi, "B", "T"))

    # 2. Direct directional open on wire_bin (always catches boundary wires even when traced_segments is None!)
    max_wire_t = max(12, int(round(stroke_w * 3.8)))
    if not (seam_l and seam_r):
        h_open = cv2.morphologyEx(wire_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_run, 1)))
        nh, _, sh, ch = cv2.connectedComponentsWithStats(h_open, connectivity=8)
        for i in range(1, nh):
            bx = int(sh[i, cv2.CC_STAT_LEFT])
            bw = int(sh[i, cv2.CC_STAT_WIDTH])
            bh = int(sh[i, cv2.CC_STAT_HEIGHT])
            yc = float(ch[i][1])
            if bw < min_run or bh > max_wire_t:
                continue
            if not seam_l and bx <= margin_x:
                boundary_tips.append((float(bx), yc, "L", "R"))
            if not seam_r and bx + bw >= w - margin_x:
                boundary_tips.append((float(bx + bw), yc, "R", "L"))

    if not (seam_t and seam_b):
        v_open = cv2.morphologyEx(wire_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_run)))
        nv, _, sv, cv_c = cv2.connectedComponentsWithStats(v_open, connectivity=8)
        for i in range(1, nv):
            by = int(sv[i, cv2.CC_STAT_TOP])
            bw = int(sv[i, cv2.CC_STAT_WIDTH])
            bh = int(sv[i, cv2.CC_STAT_HEIGHT])
            xc = float(cv_c[i][0])
            if bh < min_run or bw > max_wire_t:
                continue
            if not seam_t and by <= margin_y:
                boundary_tips.append((xc, float(by), "T", "B"))
            if not seam_b and by + bh >= h - margin_y:
                boundary_tips.append((xc, float(by + bh), "B", "T"))

    # Deduplicate boundary tips within 14px
    dedup_tips: List[Tuple[float, float, str, str]] = []
    for bx, by, es, wd in boundary_tips:
        if _point_in_boxes(bx, by, comp_boxes, pad=4.0):
            continue
        if any(math.hypot(bx - tx, by - ty) <= max(42.0, tr * 3.0) for tx, ty, tr in existing_terminal_pts):
            continue
        if any(es == oes and math.hypot(bx - ox, by - oy) <= 14.0 for ox, oy, oes, _ in dedup_tips):
            continue
        dedup_tips.append((bx, by, es, wd))

    # Match each boundary wire tip to an adjacent external OCR pin number or port/rail label
    ports: List[ExternalPort] = []
    used_tok_idxs: Set[int] = set(claimed_tok_idxs)
    along_max = max(120.0, min(220.0, 0.14 * max(w, h)))
    perp_max = max(48.0, min(80.0, 0.07 * min(w, h)))

    for bx, by, es, wd in dedup_tips:
        best: Optional[Tuple[float, int, Optional[str], str, str, float]] = None
        for tidx, tok in enumerate(ocr_tokens):
            if tidx in used_tok_idxs or tok.assigned_element_id is not None:
                continue
            tok_ex = getattr(tok, "extra", None) or {}
            if (
                tok_ex.get("gnd_hatch_artifact")
                or tok_ex.get("dc_voltage_note")
                or tok_ex.get("dc_voltage_callout")
                or tok_ex.get("implied_uf")
            ):
                continue
            # Never steal component values (e.g. '100K', '0.047', '330', '15') as boundary port labels!
            if tok.role == "value":
                continue
            if tok.role in ("refdes", "part_number", "multi_refdes"):
                if not _TERMINAL_ID_RE.match(tok.text.strip()):
                    continue
            # Never steal IC interior pin numbers or tokens hugging non-port component bodies
            if ic_boxes and _point_in_boxes(tok.cx, tok.cy, ic_boxes, pad=6.0):
                continue
            if comp_boxes and _point_in_boxes(tok.cx, tok.cy, comp_boxes, pad=18.0):
                continue
            dx = tok.cx - bx
            dy = tok.cy - by
            if es in ("L", "R"):
                d_along = dx if wd == "R" else -dx
                d_perp = abs(dy)
            else:
                d_along = dy if wd == "B" else -dy
                d_perp = abs(dx)
            if not (-18.0 <= d_along <= along_max and d_perp <= perp_max):
                continue
            pnum, lname = _normalize_port_label(tok.text, allow_single_letter_ground=False)
            if lname is None:
                continue
            # For bare numeric PIN_XX labels on arbitrary boundary wires, require tight border
            # proximity so clipped tile edges NEVER reach deep inside to steal interior numbers!
            if pnum is not None and lname == f"PIN_{pnum}":
                if d_along > min(along_max, 84.0) or d_perp > min(perp_max, 38.0):
                    continue
            # Reject non-GND tokens or boundary tips sitting on a detected GND symbol
            if gnd_boxes and lname.upper() not in ("GND", "EARTH"):
                if _point_near_gnd_box(tok.cx, tok.cy, gnd_boxes, margin_frac=0.35) or _point_near_gnd_box(
                    bx, by, gnd_boxes, margin_frac=0.30
                ):
                    continue
            # Reject single-digit '1'/'0' noise on arbitrary boundary wires (often stray vertical bars)
            if pnum in ("0", "1") and len(tok.text.strip()) <= 2:
                continue
            d_euc = math.hypot(dx, dy)
            score_rank = d_euc - (12.0 if pnum is not None else 0.0)
            if best is None or score_rank < best[0]:
                best = (score_rank, tidx, pnum, lname, tok.text, float(tok.score))

        # Local OCR fallback near the boundary tip if no existing ocr_token matched:
        # STRICTLY suppress hallucinated bare-numeric `PIN_XX` labels when global Layer-2 OCR
        # found no numeric token near the border (kills PIN_51/PIN_54/PIN_17/PIN_10 hallucinations
        # from clipped edge components while keeping explicit rail/terminal tags like +B/IN/N901!).
        if best is None and enable_local_ocr and ocr_budget[0] > 0:
            in_off = 28.0
            px_probe = bx + (in_off if wd == "R" else (-in_off if wd == "L" else 0.0))
            py_probe = by + (in_off if wd == "B" else (-in_off if wd == "T" else 0.0))
            rx0, rx1 = max(0, int(px_probe - 44)), min(w, int(px_probe + 44))
            ry0, ry1 = max(0, int(py_probe - 44)), min(h, int(py_probe + 44))
            sub_b = bin_u8[ry0:ry1, rx0:rx1]
            if sub_b.size > 0 and int(np.sum(sub_b > 0)) > 20:
                ocr_budget[0] -= 1
                loc_hits = _run_local_port_ocr(
                    gray, bin_u8, dotted_mask, px_probe, py_probe, 8.0, [wd], stroke_w, is_strip_terminal=False
                )
                for txt, lsc, gx, gy in loc_hits:
                    if len(txt.strip().strip(".")) <= 1:
                        continue
                    pnum, lname = _normalize_port_label(txt, allow_single_letter_ground=False)
                    if lname is None:
                        continue
                    # Never fabricate a bare `PIN_XX` port from local edge-crop noise!
                    if pnum is not None and lname == f"PIN_{pnum}":
                        continue
                    if gnd_boxes and lname.upper() not in ("GND", "EARTH"):
                        if _point_near_gnd_box(gx, gy, gnd_boxes, margin_frac=0.35) or _point_near_gnd_box(
                            bx, by, gnd_boxes, margin_frac=0.30
                        ):
                            continue
                    if comp_boxes and _point_in_boxes(gx, gy, comp_boxes, pad=16.0):
                        continue
                    d_euc = math.hypot(gx - bx, gy - by)
                    if d_euc <= min(along_max, 84.0):
                        score_rank = d_euc
                        if best is None or score_rank < best[0]:
                            best = (score_rank, -1, pnum, lname, txt, lsc)

        if best is not None:
            _, tidx, pnum, lname, raw_t, sc = best
            # Deduplicate collinear stacked boundary ports sharing the same label within 64px on the same edge
            if any(
                prev_p.edge_side == es
                and prev_p.label_name.upper() == lname.upper()
                and math.hypot(prev_p.x - bx, prev_p.y - by) <= 64.0
                for prev_p in ports
            ):
                continue
            if tidx >= 0:
                used_tok_idxs.add(tidx)
            ports.append(
                ExternalPort(
                    x=round(bx, 1),
                    y=round(by, 1),
                    pin_number=pnum,
                    label_name=lname,
                    edge_side=es,
                    wire_dir=wd,
                    confidence=round(min(0.96, max(0.55, 0.55 + 0.40 * sc)), 3),
                    kind="boundary_wire",
                    raw_text=raw_t,
                    center_x=round(bx, 1),
                    center_y=round(by, 1),
                    radius=0.0,
                )
            )

    return ports


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_external_edge_ports(
    gray: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
    *,
    vg: Optional[VectorGraph] = None,
    dotted_mask: Optional[np.ndarray] = None,
    border_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    traced_segments: Optional[Sequence[Any]] = None,
    vision_ext_ports: Optional[Sequence[Any]] = None,
    enable_local_ocr: bool = True,
    max_local_ocr_crops: int = 32,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> List[ExternalPort]:
    """
    Detect external edge-pin / board-terminal posts (`○` / `□`) and labeled
    boundary-exiting wires on partial or full schematics, OCR their adjacent
    pin numbers or port names, and return structured `ExternalPort` specs with
    exact wire-attachment `(x, y)` coordinates and unique LTspice-safe labels.
    """
    if binary is None or binary.size == 0 or gray is None or gray.size == 0:
        return []

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if not np.any(bin_u8):
        return []

    sw = (
        float(getattr(vg, "avg_stroke_width", 0.0) or 0.0)
        if vg is not None
        else 0.0
    )
    if sw <= 0.0:
        sw = estimate_wire_stroke_width(bin_u8)

    # Ensure we have dotted/dashed outline mask & border tracks so board-edge terminal
    # posts sitting on dash-dot / dashed module frames are cleanly separated from borders!
    tracks_list: List[Tuple[str, float, float, float]] = list(border_tracks or [])
    if dotted_mask is None or not tracks_list:
        dd = detect_dotted_dashed_outlines(bin_u8, stroke_w=sw, vg=vg)
        if dotted_mask is None:
            dotted_mask = dd.mask
        if not tracks_list:
            tracks_list = list(dd.tracks)
    if vg is not None:
        for bs in getattr(vg, "border_segments", []) or []:
            if bs.orient == "H":
                tracks_list.append(("H", 0.5 * (bs.y1 + bs.y2), min(bs.x1, bs.x2), max(bs.x1, bs.x2)))
            elif bs.orient == "V":
                tracks_list.append(("V", 0.5 * (bs.x1 + bs.x2), min(bs.y1, bs.y2), max(bs.y1, bs.y2)))

    # Wire-only binary with dotted/dashed borders subtracted (preserving crossing solid wires!)
    wire_bin = bin_u8.copy()
    if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
        wire_bin[dotted_mask > 0] = 0

    sym_px = _resolve_symbol_px(elements)
    comp_boxes, mag_boxes, ic_boxes, ic_badges = _element_exclusion_boxes(elements, symbol_px=sym_px)
    gnd_boxes = _gnd_exclusion_boxes(elements)
    # Filter out GND hatch / DC bias voltage tokens and OCR artifacts sitting directly on detected GND symbols
    clean_ocr_tokens = [
        t for t in ocr_tokens
        if not (getattr(t, "extra", None) or {}).get("gnd_hatch_artifact")
        and not (getattr(t, "extra", None) or {}).get("dc_voltage_note")
        and not (getattr(t, "extra", None) or {}).get("dc_voltage_callout")
        and not (
            gnd_boxes
            and (t.text or "").strip().upper() not in ("GND", "EARTH", "0V")
            and _point_near_gnd_box(float(t.cx), float(t.cy), gnd_boxes, margin_frac=0.35)
        )
    ]
    cands = _detect_terminal_post_candidates(
        bin_u8, wire_bin, sw, comp_boxes, mag_boxes, clean_ocr_tokens, symbol_px=sym_px
    )
    # Reject solid black junction dots (`●`) hollowed out by adaptive thresholding in `bin_u8`
    # and candidates sitting directly on detected GND symbols!
    cands = [
        c
        for c in cands
        if not _is_solid_dot_not_hollow_post(gray, bin_u8, float(c["cx"]), float(c["cy"]), float(c["r"]))
        and not (gnd_boxes and _point_near_gnd_box(float(c["cx"]), float(c["cy"]), gnd_boxes, margin_frac=0.30))
    ]
    # Reject kissing coil-loop chains (2+ compact circles spaced <3.2*r center-to-center)
    coil_r_cap = max(8.5, min(11.0, 0.14 * sym_px))
    if len(cands) >= 2:
        _coil_chain_drop: Set[int] = set()
        for i in range(len(cands)):
            if float(cands[i]["r"]) >= coil_r_cap:
                continue
            close_same = [
                j
                for j in range(len(cands))
                if j != i
                and float(cands[j]["r"]) < coil_r_cap
                and math.hypot(float(cands[i]["cx"]) - float(cands[j]["cx"]), float(cands[i]["cy"]) - float(cands[j]["cy"]))
                <= 3.2 * max(float(cands[i]["r"]), float(cands[j]["r"]))
            ]
            if len(close_same) >= 1:
                _coil_chain_drop.add(i)
                _coil_chain_drop.update(close_same)
        if _coil_chain_drop:
            cands = [c for idx_c, c in enumerate(cands) if idx_c not in _coil_chain_drop]
    # Never classify circled IC/op-amp pin badges (`①..⑱`) as external board ports!
    if ic_boxes or ic_badges:
        cands = [
            c
            for c in cands
            if not _near_ic_perimeter_or_badge(float(c["cx"]), float(c["cy"]), ic_boxes, ic_badges, symbol_px=sym_px)
        ]

    # Also detect circled-number board terminal posts (`⑦`, `⑧`, `52`) whose interior digit
    # ink fails hollow-interior checks (`interior_fill <= 0.16`).
    circled_cands = _detect_circled_number_posts(
        gray, bin_u8, wire_bin, sw, clean_ocr_tokens,
        comp_boxes, mag_boxes, ic_boxes, ic_badges, gnd_boxes, cands,
        symbol_px=sym_px,
    )
    if circled_cands:
        cands.extend(circled_cands)

    # Fuse native YOLOv11n-Pose class-23 `ext_port` detections (with 1 pin keypoint)
    # cleanly into the terminal-post candidate pool:
    #   - Boosts confidence & refines pin coordinate when matching a deterministic post
    #   - Adds newly discovered posts/pads missed by deterministic contour filters,
    #     strictly requiring a hollow interior (NEVER solid black wire junction dots!),
    #     at least 1 real attached electrical wire, and zero overlap with existing
    #     circuit component bodies, GND symbols, coils, or IC/op-amp pin badges.
    if vision_ext_ports:
        max_vis_r = max(28.0, 0.48 * sym_px)
        for vdet in vision_ext_ports:
            vconf = float(getattr(vdet, "confidence", 0.0) or 0.0)
            if vconf < 0.35:
                continue
            vbx, vby, vbw, vbh = getattr(vdet, "bbox", (0, 0, 0, 0))
            if vbw <= 2 or vbh <= 2:
                continue
            vcx = float(getattr(vdet, "cx", vbx + 0.5 * vbw))
            vcy = float(getattr(vdet, "cy", vby + 0.5 * vbh))
            vr = max(5.0, min(max_vis_r, 0.5 * max(float(vbw), float(vbh))))

            # Use predicted pin keypoint `(kp.x, kp.y)` when confident and inside/near bbox
            vpx, vpy = vcx, vcy
            vkpts = getattr(vdet, "keypoints", None) or []
            if vkpts:
                kp0 = vkpts[0]
                kconf = float(getattr(kp0, "conf", 0.0) or 0.0)
                kx = float(getattr(kp0, "x", vcx))
                ky = float(getattr(kp0, "y", vcy))
                if kconf >= 0.30 and math.hypot(kx - vcx, ky - vcy) <= max(12.0, vr * 1.4):
                    vpx, vpy = kx, ky

            # Never turn an existing component body (transistor, meter, coil, crystal, GND, IC/opamp badge) into a port
            if (
                _point_in_boxes(vcx, vcy, comp_boxes, pad=4.0)
                or _point_in_boxes(vcx, vcy, mag_boxes, pad=max(14.0, vr * 1.4))
                or (gnd_boxes and _point_near_gnd_box(vcx, vcy, gnd_boxes, margin_frac=0.30))
                or _near_ic_perimeter_or_badge(vcx, vcy, ic_boxes, ic_badges, symbol_px=sym_px)
            ):
                continue

            # Check if a deterministic candidate already exists at this terminal post
            matched_c = None
            best_d = max(18.0, vr * 1.55)
            for existing_c in cands:
                d_ex = math.hypot(existing_c["cx"] - vcx, existing_c["cy"] - vcy)
                if d_ex <= best_d:
                    best_d = d_ex
                    matched_c = existing_c
            if matched_c is not None:
                matched_c["geom_score"] = max(float(matched_c.get("geom_score", 0.7)), vconf)
                matched_c["source"] = "fused"
                matched_c["vision_pin"] = (vpx, vpy)
                continue

            # Reject solid black wire junction dots (`●`) that YOLOv11n class 23 occasionally mistakes
            # for terminal posts on high-DPI schematics (e.g. Toshiba 10-12px solid junction dots!)
            if _is_solid_dot_not_hollow_post(gray, bin_u8, vpx, vpy, vr) or _is_solid_dot_not_hollow_post(
                gray, bin_u8, vcx, vcy, vr
            ):
                continue

            # Require genuine electrical wire contact on `wire_bin` so floating text/noise is rejected
            vwires = _probe_terminal_wires(wire_bin, vpx, vpy, vr, sw)
            if not vwires:
                vwires = _probe_terminal_wires(wire_bin, vcx, vcy, vr, sw)
            if not vwires:
                continue
            # Also reject un-bordered interior 3/4-way wire junctions (not on any dashed/dotted border)
            # EXCEPT when an OCR pin number (`1..99`) sits centered inside a full circular rim (circled-number post!).
            d_vb, _ = _dist_to_border_tracks(vcx, vcy, tracks_list)
            in_num_tok = next(
                (
                    tk
                    for tk in clean_ocr_tokens
                    if tk.assigned_element_id is None
                    and _BARE_PIN_NUM_RE.match((tk.text or "").strip())
                    and not (len((tk.text or "").strip()) > 1 and (tk.text or "").strip().startswith("0"))
                    and 1 <= int((tk.text or "").strip()) <= 99
                    and math.hypot(tk.cx - vcx, tk.cy - vcy) <= max(8.0, 0.55 * vr)
                ),
                None,
            )
            is_circled_v = False
            if in_num_tok is not None:
                for r_try in (vr * 0.72, vr * 0.86, vr):
                    if r_try < 8.5:
                        continue
                    ok_cv, _, _ = _verify_circled_number_ring(gray, bin_u8, vcx, vcy, r_try, sw)
                    if ok_cv:
                        is_circled_v = True
                        break
            if len(vwires) >= 3 and d_vb > max(18.0, vr * 2.0) and not is_circled_v:
                continue
            # For vision-only candidates NOT sitting on a detected dashed/dotted border track,
            # strictly verify a real hollow ring (or circled-number rim) exists at one of the plausible radii!
            if d_vb > max(18.0, vr * 1.85) and not is_circled_v:
                has_ring = False
                for r_try in (vr * 0.65, vr * 0.80, vr):
                    if r_try < 4.5:
                        continue
                    ok_vr, rcov_vr, ifill_vr = _verify_hollow_ring(bin_u8, vcx, vcy, r_try, sw)
                    if ok_vr or (rcov_vr >= 0.76 and ifill_vr <= 0.22):
                        has_ring = True
                        break
                if not has_ring:
                    continue
            v_entry: Dict[str, Any] = {
                "cx": vcx,
                "cy": vcy,
                "r": vr,
                "kind": "terminal_post",
                "wires": vwires,
                "geom_score": max(0.72, vconf),
                "source": "vision",
                "vision_pin": (vpx, vpy),
            }
            if is_circled_v and in_num_tok is not None:
                v_entry["circled_num"] = (in_num_tok.text or "").strip()
            cands.append(v_entry)

    # Identify collinear terminal-strip / board-edge terminal groups:
    #   - Single-wire strip (e.g. Toshiba J001, Yamaha TUNER left strip): >=2 same-radius circles
    #     (r >= 9.0, spaced cleanly >= 2.6*r) aligned along X or Y with identical single exiting wire direction.
    #   - Board-edge row/column (e.g. Pioneer top/bottom/left borders, Yamaha MAIN right edge):
    #     >=2 same-radius circles (r >= 9.0) aligned along X (with H wires) or Y (with V wires),
    #     requiring >=3 posts OR at least one post on a border track / near tile edge!
    edge_margin_x = max(56.0, w * 0.14)
    edge_margin_y = max(56.0, h * 0.14)
    # Scale-relative radius floor for collinear board-edge columns / terminal strips
    min_col_r = max(6.5, min(8.5, 0.14 * sym_px))
    strip_indices: Set[int] = set()
    board_col_indices: Set[int] = set()
    for i in range(len(cands)):
        ci = cands[i]
        ri = float(ci["r"])
        if ri < min_col_r:
            continue
        dirs_i = {w_it[0] for w_it in ci["wires"]}
        has_h_i = bool(dirs_i & {"L", "R"})
        has_v_i = bool(dirs_i & {"T", "B"})
        v_col_members = [i]
        h_row_members = [i]
        aligned_1w = 1
        wd_i = ci["wires"][0][0] if len(ci["wires"]) == 1 else None
        for j in range(len(cands)):
            if j == i:
                continue
            cj = cands[j]
            rj = float(cj["r"])
            if rj < min_col_r:
                continue
            rmax = max(ri, rj)
            if abs(ri - rj) > max(4.0, 0.28 * rmax):
                continue
            dist_ij = math.hypot(float(ci["cx"]) - float(cj["cx"]), float(ci["cy"]) - float(cj["cy"]))
            if dist_ij < 2.5 * rmax or dist_ij > max(480.0, 32.0 * rmax):
                continue
            dirs_j = {w_it[0] for w_it in cj["wires"]}
            align_tol = max(14.0, ri * 1.15)
            if abs(ci["cx"] - cj["cx"]) <= align_tol and has_h_i and bool(dirs_j & {"L", "R"}):
                v_col_members.append(j)
                if wd_i is not None and len(cj["wires"]) == 1 and cj["wires"][0][0] == wd_i:
                    aligned_1w += 1
            if abs(ci["cy"] - cj["cy"]) <= align_tol and has_v_i and bool(dirs_j & {"T", "B"}):
                h_row_members.append(j)
                if wd_i is not None and len(cj["wires"]) == 1 and cj["wires"][0][0] == wd_i:
                    aligned_1w += 1
        if aligned_1w >= 2:
            strip_indices.add(i)

        def _group_anchored(members: List[int]) -> bool:
            if len(members) >= 3:
                return True
            if len(members) < 2:
                return False
            for m_idx in members:
                mc = cands[m_idx]
                mcx, mcy, mr = float(mc["cx"]), float(mc["cy"]), float(mc["r"])
                md_b, _ = _dist_to_border_tracks(mcx, mcy, tracks_list)
                if (
                    md_b <= max(18.0, mr * 1.85)
                    or mcx <= edge_margin_x
                    or mcx >= w - edge_margin_x
                    or mcy <= edge_margin_y
                    or mcy >= h - edge_margin_y
                ):
                    return True
            return False

        if _group_anchored(v_col_members) or _group_anchored(h_row_members):
            board_col_indices.add(i)

    ocr_budget = [max(0, int(max_local_ocr_crops))]
    claimed_tok_idxs: Set[int] = set()
    claimed_tok_pts: List[Tuple[float, float]] = []

    ports: List[ExternalPort] = []
    terminal_pts: List[Tuple[float, float, float]] = []
    unlabeled_idx = 1

    # Precompute plausible external terminal centers for Voronoi label ownership
    plausible_centers: List[Tuple[float, float]] = []
    for idx, c in enumerate(cands):
        cx_i, cy_i, r_i = float(c["cx"]), float(c["cy"]), float(c["r"])
        d_b_i, _ = _dist_to_border_tracks(cx_i, cy_i, tracks_list)
        if (
            d_b_i <= max(16.0, r_i * 1.85)
            or idx in strip_indices
            or idx in board_col_indices
            or bool(c.get("circled_num"))
            or str(c.get("source") or "") == "fused"
            or cx_i <= edge_margin_x
            or cx_i >= w - edge_margin_x
            or cy_i <= edge_margin_y
            or cy_i >= h - edge_margin_y
        ):
            plausible_centers.append((cx_i, cy_i))

    # Process candidates in reading order so unique token claiming is deterministic
    ordered_cands = sorted(enumerate(cands), key=lambda it: (int(it[1]["cy"] // 32), int(it[1]["cx"])))
    min_r_interior = _spx("ports_min_r_interior")
    min_r_edge = _spx("ports_min_r_edge")
    for idx, c in ordered_cands:
        cx, cy, r = float(c["cx"]), float(c["cy"]), float(c["r"])
        wires = c["wires"]
        wire_dirs = [w_item[0] for w_item in wires]
        cand_source = str(c.get("source") or "deterministic")
        is_circled_num = bool(c.get("circled_num"))
        is_fused_post = cand_source == "fused" and float(c.get("geom_score", 0.0)) >= 0.55

        d_border, border_o = _dist_to_border_tracks(cx, cy, tracks_list)
        on_border = d_border <= max(16.0, r * 1.85)
        is_strip = idx in strip_indices
        in_board_col = idx in board_col_indices
        near_l = cx <= edge_margin_x
        near_r = cx >= w - edge_margin_x
        near_t = cy <= edge_margin_y
        near_b = cy >= h - edge_margin_y
        near_edge = near_l or near_r or near_t or near_b
        edge_frac = min(cx / max(1.0, float(w)), (w - cx) / max(1.0, float(w)), cy / max(1.0, float(h)), (h - cy) / max(1.0, float(h)))
        is_interior = (edge_frac > 0.12) and (not on_border)

        # Strict geometric gate for non-border candidates:
        # Allow scale-relative compact posts (r >= min_col_r) ONLY when confirmed by a 3+ member
        # collinear board column or a single-wire test point; otherwise require min_r_interior / min_r_edge.
        eff_min_r_int = min_col_r if (in_board_col or is_strip or (len(wires) == 1 and r >= 7.0)) else min_r_interior
        if is_interior and r < eff_min_r_int:
            continue
        if (not on_border) and (not is_strip) and (not in_board_col) and (not is_circled_num) and not (len(wires) == 1 and r >= 7.0):
            if r < min_r_edge:
                continue

        # Pick primary electrical wire direction (preferring perpendicular to module border!)
        if on_border and border_o == "H":
            elec_dirs = [d for d in wire_dirs if d in ("T", "B")] or wire_dirs
        elif on_border and border_o == "V":
            elec_dirs = [d for d in wire_dirs if d in ("L", "R")] or wire_dirs
        else:
            elec_dirs = wire_dirs

        # Determine edge_side & primary wire_dir
        if is_strip and len(wire_dirs) == 1:
            opp = {"R": "L", "L": "R", "B": "T", "T": "B"}
            edge_side = opp[wire_dirs[0]]
            wire_dir = wire_dirs[0]
        elif on_border:
            if border_o == "V" and near_l:
                edge_side = "L"
            elif border_o == "V" and near_r:
                edge_side = "R"
            elif border_o == "H" and near_t:
                edge_side = "T"
            elif border_o == "H" and near_b:
                edge_side = "B"
            else:
                edge_side = "BOARD"
            wire_dir = elec_dirs[0]
        elif near_edge:
            dists_e = [("L", cx), ("R", w - cx), ("T", cy), ("B", h - cy)]
            edge_side = min(dists_e, key=lambda t: t[1])[0]
            wire_dir = elec_dirs[0]
        else:
            edge_side = "BOARD"
            wire_dir = elec_dirs[0]

        # Standalone interior circles (far from tile boundary >12%, NOT on a border track,
        # NOT part of a collinear strip/board-edge column) face strict ring verification!
        # Exempt verified circled-number posts (`⑦..52`) and fused (deterministic + YOLO >=0.55) hollow posts!
        standalone_interior = is_interior and (not is_strip) and (not in_board_col) and (not is_circled_num)
        if standalone_interior and not is_fused_post:
            is_small_1w_tp = (len(wires) == 1 and r >= 7.0)
            if (r < 10.0 and not is_small_1w_tp) or len(wires) > 2:
                continue
            ok_ir, rcov_ir, ifill_ir = _verify_hollow_ring(bin_u8, cx, cy, r, sw)
            if not (ok_ir and rcov_ir >= 0.82 and ifill_ir <= 0.14):
                continue

        # Only spend OCR on genuinely plausible external terminal posts:
        is_plausible_external = (
            on_border
            or is_strip
            or in_board_col
            or near_edge
            or is_circled_num
            or is_fused_post
            or (standalone_interior and len(wires) == 1)
        )
        if not is_plausible_external:
            continue

        pnum, lname, raw_t, ocr_sc = _match_label_for_terminal(
            cx,
            cy,
            r,
            elec_dirs,
            plausible_centers,
            clean_ocr_tokens,
            claimed_tok_idxs,
            gray,
            bin_u8,
            dotted_mask,
            sw,
            is_strip_terminal=is_strip,
            enable_local_ocr=enable_local_ocr,
            ocr_budget=ocr_budget,
            claimed_tok_pts=claimed_tok_pts,
            symbol_px=sym_px,
        )

        # Circled-number post fallback: preserve its interior digit if label matching didn't claim it
        if is_circled_num and lname is None:
            cnum = str(c["circled_num"]).strip()
            pnum, lname, raw_t, ocr_sc = cnum, f"PIN_{cnum}", cnum, 0.88

        # Standalone interior circles (unless fused hollow post with YOLO >= 0.55 or circled-number)
        # NEVER get an unlabeled EXT_N fallback, and require a rich terminal label (explicit terminal
        # ID like N901/TP1/TP, core multi-char port tag, rail, or >=2-digit pin) so stray single digits
        # ('1'..'9') near interior components never spawn fake ports!
        if standalone_interior and not is_fused_post:
            if lname is None:
                continue
            is_bare_1digit = (pnum is not None and len(pnum) == 1 and lname == f"PIN_{pnum}")
            is_bare_1letter = (len(lname) == 1 and r < 12.0)
            if is_bare_1digit or is_bare_1letter:
                continue
            # Compact r<10 standalone 1-wire posts require an explicit core multi-char port/rail/ID tag
            if r < 10.0 and (
                lname not in _CORE_IO_TAGS
                and not _POWER_RAIL_RE.fullmatch(lname)
                and not _TERMINAL_ID_RE.fullmatch(lname)
            ):
                continue

        # Border, terminal-strip, anchored collinear board-column, and fused hollow posts keep EXT_N fallback
        is_vision_confirmed = (
            cand_source in ("vision", "fused")
            and float(c.get("geom_score", 0.0)) >= 0.55
            and (on_border or near_edge or is_strip or in_board_col or is_fused_post)
        )
        if lname is None:
            if not (on_border or is_strip or in_board_col or is_vision_confirmed):
                continue
            lname = f"EXT_{unlabeled_idx}"
            unlabeled_idx += 1
            conf = round(min(0.82, 0.50 + 0.30 * float(c["geom_score"])), 3)
        else:
            conf = round(min(0.98, 0.55 + 0.25 * float(c["geom_score"]) + 0.20 * ocr_sc), 3)

        # Choose exact wire attachment coordinate:
        # Prefer vision keypoint when closely aligned; for 1-wire posts use rim point; for pass-through use center.
        vpin = c.get("vision_pin")
        if vpin is not None and len(wires) != 1:
            ax, ay = float(vpin[0]), float(vpin[1])
        elif len(wires) == 1:
            ax, ay = float(wires[0][1]), float(wires[0][2])
        else:
            ax, ay = cx, cy

        ports.append(
            ExternalPort(
                x=round(ax, 1),
                y=round(ay, 1),
                pin_number=pnum,
                label_name=lname,
                edge_side=edge_side,
                wire_dir=wire_dir,
                confidence=conf,
                kind=str(c["kind"]),
                raw_text=raw_t,
                center_x=round(cx, 1),
                center_y=round(cy, 1),
                radius=round(r, 1),
                source=cand_source,
            )
        )
        terminal_pts.append((cx, cy, r))

    # Detect labeled boundary-exiting wires on partial schematics / cropped tiles
    boundary_ports = _detect_boundary_wire_ports(
        gray,
        bin_u8,
        wire_bin,
        dotted_mask,
        clean_ocr_tokens,
        claimed_tok_idxs,
        comp_boxes,
        terminal_pts,
        traced_segments,
        sw,
        enable_local_ocr=enable_local_ocr,
        ocr_budget=ocr_budget,
        ic_boxes=ic_boxes,
        gnd_boxes=gnd_boxes,
        seam_edges=seam_edges,
    )
    ports.extend(boundary_ports)

    # Sort deterministically (top-to-bottom bands, left-to-right)
    ports.sort(key=lambda p: (int(p.y // 32), int(p.x)))

    # Deduplicate tightly stacked ports within scale-relative radius (preferring higher confidence / named posts)
    dedup_r = max(16.0, 0.30 * sym_px)
    if len(ports) >= 2:
        dedup_ports: List[ExternalPort] = []
        for p in sorted(ports, key=lambda ep: (1 if ep.kind == "terminal_post" else 0, ep.confidence), reverse=True):
            if any(math.hypot(p.center_x - q.center_x, p.center_y - q.center_y) <= dedup_r for q in dedup_ports):
                continue
            dedup_ports.append(p)
        ports = sorted(dedup_ports, key=lambda p: (int(p.y // 32), int(p.x)))

    # Guarantee unique LTspice/SPICE label names for distinct non-global external ports
    # so `netlist.py` never accidentally shorts two distinct board terminals (e.g. two "FM" posts),
    # while preserving `base_label` as the printed schematic label on the component itself!
    counts: Dict[str, int] = defaultdict(int)
    for p in ports:
        p.base_label = p.label_name
        if not _is_global_port_name(p.label_name):
            counts[p.label_name.upper()] += 1
    seen_idx: Dict[str, int] = defaultdict(int)
    for p in ports:
        key = p.label_name.upper()
        if not _is_global_port_name(p.label_name) and counts[key] > 1:
            seen_idx[key] += 1
            p.label_name = f"{p.label_name}_{seen_idx[key]}"

    return ports
