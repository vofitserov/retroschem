"""
Vintage solid-state electronic component symbol definitions, LTspice pin geometry,
SPICE value parsing (including vintage European notation like 4K7, 2u2, 100p),
and authentic vintage SPICE device models (BJTs, JFETs, MOSFETs, diodes, op-amps).
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .common.part_registry import VINTAGE_MODELS

GRID_SIZE = 16


@dataclass(frozen=True)
class PinDef:
    name: str
    dx: int
    dy: int
    order: int  # 1-based SPICE pin order


@dataclass(frozen=True)
class SymbolDef:
    comp_type: str
    ltspice_symbol: str
    display_name: str
    prefix: str
    category: str
    default_value: str
    pins: Tuple[PinDef, ...]
    # Bounding box in local R0 coordinates (x0, y0, x1, y1) for hit-testing & layout
    bbox: Tuple[int, int, int, int]
    default_model: Optional[str] = None


# Exact standard LTspice R0 pin coordinates (Y increases downward, 16-unit grid)
SYMBOL_LIBRARY: Dict[str, SymbolDef] = {
    "res": SymbolDef(
        comp_type="res",
        ltspice_symbol="res",
        display_name="Resistor",
        prefix="R",
        category="Passive",
        default_value="10k",
        pins=(
            PinDef("1", 16, 16, 1),
            PinDef("2", 16, 96, 2),
        ),
        bbox=(0, 16, 32, 96),
    ),
    "varres": SymbolDef(
        comp_type="varres",
        ltspice_symbol="res",
        display_name="Variable Resistor",
        prefix="VR",
        category="Passive",
        default_value="10k",
        pins=(
            PinDef("1", 16, 16, 1),
            PinDef("2", 16, 96, 2),
            PinDef("W", 48, 48, 3),
        ),
        bbox=(0, 16, 48, 96),
    ),
    "cap": SymbolDef(
        comp_type="cap",
        ltspice_symbol="cap",
        display_name="Capacitor",
        prefix="C",
        category="Passive",
        default_value="100n",
        pins=(
            PinDef("1", 16, 0, 1),
            PinDef("2", 16, 64, 2),
        ),
        bbox=(0, 0, 32, 64),
    ),
    "varcap": SymbolDef(
        comp_type="varcap",
        ltspice_symbol="cap",
        display_name="Variable Capacitor",
        prefix="VC",
        category="Passive",
        default_value="50p",
        pins=(
            PinDef("1", 16, 0, 1),
            PinDef("2", 16, 64, 2),
        ),
        bbox=(0, 0, 32, 64),
    ),
    "polcap": SymbolDef(
        comp_type="polcap",
        ltspice_symbol="polcap",
        display_name="Electrolytic Cap",
        prefix="C",
        category="Passive",
        default_value="10u",
        pins=(
            PinDef("+", 16, 0, 1),
            PinDef("-", 16, 64, 2),
        ),
        bbox=(0, 0, 32, 64),
    ),
    "ind": SymbolDef(
        comp_type="ind",
        ltspice_symbol="ind",
        display_name="Inductor",
        prefix="L",
        category="Passive",
        default_value="10m",
        pins=(
            PinDef("1", 16, 16, 1),
            PinDef("2", 16, 96, 2),
        ),
        bbox=(0, 16, 32, 96),
    ),
    "ind_tapped": SymbolDef(
        comp_type="ind_tapped",
        ltspice_symbol="ind",  # Exported as coupled ind pair + K directive sharing TAP node
        display_name="Tapped Inductor",
        prefix="L",
        category="Passive",
        default_value="10m",
        pins=(
            PinDef("1", 16, 16, 1),
            PinDef("2", 16, 96, 2),
            PinDef("TAP", 48, 48, 3),
        ),
        bbox=(0, 16, 48, 96),
    ),
    "transformer": SymbolDef(
        comp_type="transformer",
        ltspice_symbol="ind",  # Exported as coupled ind pair + K directive
        display_name="Transformer",
        prefix="T",
        category="Passive",
        default_value="10m:10m k=0.99",
        pins=(
            PinDef("P1", 0, 16, 1),
            PinDef("P2", 0, 96, 2),
            PinDef("S1", 64, 16, 3),
            PinDef("S2", 64, 96, 4),
        ),
        bbox=(-8, 16, 72, 96),
    ),
    "crystal": SymbolDef(
        comp_type="crystal",
        ltspice_symbol="xtal",
        display_name="Crystal / Ceramic Filter",
        prefix="X",
        category="RF",
        default_value="10.7MHz",
        pins=(
            PinDef("1", 16, 0, 1),
            PinDef("2", 16, 64, 2),
        ),
        bbox=(0, 0, 32, 64),
    ),
    "diode": SymbolDef(
        comp_type="diode",
        ltspice_symbol="diode",
        display_name="Diode",
        prefix="D",
        category="Semiconductor",
        default_value="1N4148",
        pins=(
            PinDef("A", 16, 0, 1),
            PinDef("K", 16, 64, 2),
        ),
        bbox=(0, 0, 32, 64),
        default_model="1N4148",
    ),
    "zener": SymbolDef(
        comp_type="zener",
        ltspice_symbol="zener",
        display_name="Zener Diode",
        prefix="D",
        category="Semiconductor",
        default_value="1N4733A",
        # Matches authentic LTspice zener.asy: cathode at top (16,0), anode at bottom (16,64)
        pins=(
            PinDef("A", 16, 64, 1),
            PinDef("K", 16, 0, 2),
        ),
        bbox=(0, 0, 32, 64),
        default_model="1N4733A",
    ),
    "npn": SymbolDef(
        comp_type="npn",
        ltspice_symbol="npn",
        display_name="NPN Transistor",
        prefix="Q",
        category="Transistor",
        default_value="2N2222",
        pins=(
            PinDef("C", 64, 0, 1),
            PinDef("B", 0, 48, 2),
            PinDef("E", 64, 96, 3),
        ),
        bbox=(0, 0, 80, 96),
        default_model="2N2222",
    ),
    "pnp": SymbolDef(
        comp_type="pnp",
        ltspice_symbol="pnp",
        display_name="PNP Transistor",
        prefix="Q",
        category="Transistor",
        default_value="2N3906",
        # Matches authentic LTspice pnp.asy: emitter top (64,0), base left (0,48), collector bottom (64,96)
        pins=(
            PinDef("C", 64, 96, 1),
            PinDef("B", 0, 48, 2),
            PinDef("E", 64, 0, 3),
        ),
        bbox=(0, 0, 80, 96),
        default_model="2N3906",
    ),
    "njf": SymbolDef(
        comp_type="njf",
        ltspice_symbol="njf",
        display_name="N-JFET",
        prefix="J",
        category="Transistor",
        default_value="2N5457",
        pins=(
            PinDef("D", 48, 0, 1),
            PinDef("G", 0, 64, 2),
            PinDef("S", 48, 96, 3),
        ),
        bbox=(0, 0, 64, 96),
        default_model="2N5457",
    ),
    "pjf": SymbolDef(
        comp_type="pjf",
        ltspice_symbol="pjf",
        display_name="P-JFET",
        prefix="J",
        category="Transistor",
        default_value="2N5460",
        pins=(
            PinDef("D", 48, 96, 1),
            PinDef("G", 0, 64, 2),
            PinDef("S", 48, 0, 3),
        ),
        bbox=(0, 0, 64, 96),
        default_model="2N5460",
    ),
    "nmos": SymbolDef(
        comp_type="nmos",
        ltspice_symbol="nmos",
        display_name="N-MOSFET",
        prefix="M",
        category="Transistor",
        default_value="2N7000",
        pins=(
            PinDef("D", 48, 0, 1),
            PinDef("G", 0, 80, 2),
            PinDef("S", 48, 96, 3),
        ),
        bbox=(0, 0, 64, 96),
        default_model="2N7000",
    ),
    "pmos": SymbolDef(
        comp_type="pmos",
        ltspice_symbol="pmos",
        display_name="P-MOSFET",
        prefix="M",
        category="Transistor",
        default_value="BS250",
        pins=(
            PinDef("D", 48, 96, 1),
            PinDef("G", 0, 80, 2),
            PinDef("S", 48, 0, 3),
        ),
        bbox=(0, 0, 64, 96),
        default_model="BS250",
    ),
    "opamp": SymbolDef(
        comp_type="opamp",
        ltspice_symbol="Opamps\\opamp",
        display_name="Op-Amp (3-pin)",
        prefix="U",
        category="IC",
        default_value="uA741",
        pins=(
            PinDef("IN+", -32, 80, 1),
            PinDef("IN-", -32, 48, 2),
            PinDef("OUT", 32, 64, 3),
        ),
        bbox=(-32, 32, 32, 96),
        default_model="uA741",
    ),
    "opamp2": SymbolDef(
        comp_type="opamp2",
        ltspice_symbol="Opamps\\UniversalOpAmp2",
        display_name="Op-Amp (5-pin)",
        prefix="U",
        category="IC",
        default_value="TL072",
        pins=(
            PinDef("IN+", -32, 80, 1),
            PinDef("IN-", -32, 48, 2),
            PinDef("V+", 0, 32, 3),
            PinDef("V-", 0, 96, 4),
            PinDef("OUT", 32, 64, 5),
        ),
        bbox=(-32, 32, 32, 96),
        default_model="TL072",
    ),
    "ic": SymbolDef(
        comp_type="ic",
        ltspice_symbol="Opamps\\UniversalOpAmp2",
        display_name="Integrated Circuit",
        prefix="IC",
        category="IC",
        default_value="IC",
        pins=(
            PinDef("IN1", -32, 32, 1),
            PinDef("IN2", -32, 64, 2),
            PinDef("OUT1", 48, 32, 3),
            PinDef("OUT2", 48, 64, 4),
        ),
        bbox=(-32, 16, 48, 80),
        default_model="IC",
    ),
    "antenna": SymbolDef(
        comp_type="antenna",
        ltspice_symbol="voltage",
        display_name="Antenna",
        prefix="ANT",
        category="RF",
        default_value="SINE(0 0.01 1Meg) AC 1",
        pins=(
            PinDef("RF", 0, 64, 1),
        ),
        bbox=(-24, 0, 24, 64),
    ),
    "ext_port": SymbolDef(
        comp_type="ext_port",
        ltspice_symbol="FLAG",
        display_name="External Port",
        prefix="P",
        category="Terminal",
        default_value="",
        pins=(
            PinDef("1", 0, 0, 1),
        ),
        bbox=(-8, -8, 8, 8),
    ),
    "voltage": SymbolDef(
        comp_type="voltage",
        ltspice_symbol="voltage",
        display_name="Voltage Source",
        prefix="V",
        category="Source",
        default_value="12",
        pins=(
            PinDef("+", 0, 16, 1),
            PinDef("-", 0, 96, 2),
        ),
        bbox=(-32, 16, 32, 96),
    ),
    "current": SymbolDef(
        comp_type="current",
        ltspice_symbol="current",
        display_name="Current Source",
        prefix="I",
        category="Source",
        default_value="1m",
        pins=(
            PinDef("+", 0, 0, 1),
            PinDef("-", 0, 80, 2),
        ),
        bbox=(-32, 0, 32, 80),
    ),
}

# Authentic vintage discrete solid-state SPICE device models live in
# `backend/common/vintage_models.json` and are re-exported above via
# `backend.common.part_registry.VINTAGE_MODELS`.


def transform_point(dx: int, dy: int, rotation: str) -> Tuple[int, int]:
    """
    Apply authentic LTspice symbol orientation transform (R0..R270, M0..M270)
    in schematic coordinates where +X is right and +Y is down.
    """
    r = (rotation or "R0").upper()
    if r == "R0":
        return dx, dy
    if r == "R90":
        return -dy, dx
    if r == "R180":
        return -dx, -dy
    if r == "R270":
        return dy, -dx
    if r == "M0":
        return -dx, dy
    if r == "M90":
        return -dy, -dx
    if r == "M180":
        return dx, -dy
    if r == "M270":
        return dy, dx
    return dx, dy


_SIDE_TO_VEC: Dict[str, Tuple[int, int]] = {
    "T": (0, -1),
    "B": (0, 1),
    "L": (-1, 0),
    "R": (1, 0),
}
_VEC_TO_SIDE: Dict[Tuple[int, int], str] = {v: k for k, v in _SIDE_TO_VEC.items()}


def transform_side(side: str, rotation: str = "R0") -> str:
    """Rotate/mirror a cardinal pin side ('T'|'B'|'L'|'R') through LTspice `rotation`."""
    su = (side or "").strip().upper()
    vec = _SIDE_TO_VEC.get(su)
    if vec is None:
        return su
    return _VEC_TO_SIDE.get(transform_point(vec[0], vec[1], rotation), su)


def get_world_pins(
    comp_type: str,
    x: int,
    y: int,
    rotation: str = "R0",
    custom_pins: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Return world coordinates of every pin of a component on the schematic grid.
    When `custom_pins` is provided (e.g. dynamic multi-pin DIP/SIP ICs, 3-pin crystals,
    or inline-collector/emitter BJTs), transforms each per-instance `(dx, dy)` offset
    and cardinal `side` through `transform_point(..., rotation)` while preserving exact
    backwards compatibility when `custom_pins` is omitted or empty.
    """
    if custom_pins:
        result: List[Dict[str, Any]] = []
        for idx, p in enumerate(custom_pins, start=1):
            dx = int(p["dx"])
            dy = int(p["dy"])
            tx, ty = transform_point(dx, dy, rotation)
            entry: Dict[str, Any] = {
                "name": str(p.get("name", idx)),
                "order": int(p.get("order", idx)),
                "x": int(x) + tx,
                "y": int(y) + ty,
            }
            if "side" in p and p["side"] is not None:
                entry["side"] = transform_side(str(p["side"]), rotation)
            if "connected" in p:
                entry["connected"] = bool(p["connected"])
            result.append(entry)
        return result

    sym = SYMBOL_LIBRARY.get(comp_type)
    if not sym:
        return []
    result = []
    for p in sym.pins:
        tx, ty = transform_point(p.dx, p.dy, rotation)
        result.append({
            "name": p.name,
            "order": p.order,
            "x": int(x) + tx,
            "y": int(y) + ty,
        })
    return result


def get_component_world_pins(comp: Any) -> List[Dict[str, Any]]:
    """Return world coordinates of every pin for a `ComponentModel` (honoring `custom_pins` and 3-pin crystals)."""
    cpins = getattr(comp, "custom_pins", None)
    if not cpins and is_3pin_crystal(comp):
        cpins, _ = build_crystal_3pin_custom_pins()
    return get_world_pins(
        comp.type,
        comp.x,
        comp.y,
        comp.rotation,
        custom_pins=cpins,
    )


def get_component_world_bbox(comp: Any) -> Optional[Tuple[int, int, int, int]]:
    """Return world `(x0, y0, x1, y1)` bounding box for a `ComponentModel` (honoring `custom_bbox` and `custom_pins`)."""
    cb = getattr(comp, "custom_bbox", None)
    ctype = getattr(comp, "type", None) or getattr(comp, "comp_type", "")
    cpins = getattr(comp, "custom_pins", None) or ()
    if cb and len(cb) == 4:
        bx0, by0, bx1, by1 = int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3])
        if ctype in ("ind", "ind_tapped") and cpins:
            dxs = [int(p.get("dx", 0)) for p in cpins]
            dys = [int(p.get("dy", 0)) for p in cpins]
            bx0 = min(bx0, 0, *dxs)
            by0 = min(by0, 16, *dys)
            bx1 = max(bx1, 32, *dxs)
            by1 = max(by1, 96, *dys)
    elif ctype in ("ind", "ind_tapped") and cpins:
        dxs = [int(p.get("dx", 0)) for p in cpins]
        dys = [int(p.get("dy", 0)) for p in cpins]
        bx0 = min(0, *dxs)
        by0 = min(16, *dys)
        bx1 = max(32, *dxs)
        by1 = max(96, *dys)
    elif is_3pin_crystal(comp):
        _, cb3 = build_crystal_3pin_custom_pins()
        bx0, by0, bx1, by1 = cb3
    else:
        sym = SYMBOL_LIBRARY.get(comp.type)
        if not sym:
            return None
        bx0, by0, bx1, by1 = sym.bbox
    corners = [
        transform_point(bx0, by0, comp.rotation),
        transform_point(bx1, by0, comp.rotation),
        transform_point(bx0, by1, comp.rotation),
        transform_point(bx1, by1, comp.rotation),
    ]
    xs = [int(comp.x) + c[0] for c in corners]
    ys = [int(comp.y) + c[1] for c in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def build_inline_transistor_custom_pins(
    comp_type: str,
    inline_c: bool = False,
    inline_e: bool = False,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """
    Build canonical 16-unit LTspice grid `(custom_pins, custom_bbox)` for an inline-collector
    and/or inline-emitter transistor (e.g. Toshiba/Pioneer/Yamaha `BL CR ED`, `BL CU ER`,
    `BL CR ER`, `BR CL ED`, `BL CD ER`):
      - Keeps the vintage body circle centered at `(48, 48)` (BJT) or `(38, 48)` (JFET)
        and the control pin at `(0, 48)` (`B`) / `(0, 64)` (`G`), identical to the stock symbol.
      - Routes an inline top leg horizontally out the right side to `(80, 32)` instead of `(64, 0)`/`(48, 0)`.
      - Routes an inline bottom leg horizontally out the right side to `(80, 64)` instead of `(64, 96)`/`(48, 96)`.
      - Preserves strict rotational `|dx| > |dy|` / `|dy| > |dx|` margins across all 8 LTspice transforms.
    """
    ct = (comp_type or "").lower()
    if ct == "npn":
        pins = [
            {"name": "C", "dx": 96 if inline_c else 64, "dy": 16 if inline_c else 0, "order": 1, "side": "R" if inline_c else "T", "connected": True},
            {"name": "B", "dx": 0, "dy": 48, "order": 2, "side": "L", "connected": True},
            {"name": "E", "dx": 96 if inline_e else 64, "dy": 80 if inline_e else 96, "order": 3, "side": "R" if inline_e else "B", "connected": True},
        ]
        bbox = [0, 16 if inline_c else 0, 96 if (inline_c or inline_e) else 80, 80 if inline_e else 96]
        return pins, bbox
    if ct == "pnp":
        pins = [
            {"name": "C", "dx": 96 if inline_c else 64, "dy": 80 if inline_c else 96, "order": 1, "side": "R" if inline_c else "B", "connected": True},
            {"name": "B", "dx": 0, "dy": 48, "order": 2, "side": "L", "connected": True},
            {"name": "E", "dx": 96 if inline_e else 64, "dy": 16 if inline_e else 0, "order": 3, "side": "R" if inline_e else "T", "connected": True},
        ]
        bbox = [0, 16 if inline_e else 0, 96 if (inline_c or inline_e) else 80, 80 if inline_c else 96]
        return pins, bbox
    if ct == "njf":
        pins = [
            {"name": "D", "dx": 96 if inline_c else 48, "dy": 16 if inline_c else 0, "order": 1, "side": "R" if inline_c else "T", "connected": True},
            {"name": "G", "dx": 0, "dy": 64, "order": 2, "side": "L", "connected": True},
            {"name": "S", "dx": 96 if inline_e else 48, "dy": 80 if inline_e else 96, "order": 3, "side": "R" if inline_e else "B", "connected": True},
        ]
        bbox = [0, 16 if inline_c else 0, 96 if (inline_c or inline_e) else 64, 80 if inline_e else 96]
        return pins, bbox
    if ct == "pjf":
        pins = [
            {"name": "D", "dx": 96 if inline_c else 48, "dy": 80 if inline_c else 96, "order": 1, "side": "R" if inline_c else "B", "connected": True},
            {"name": "G", "dx": 0, "dy": 64, "order": 2, "side": "L", "connected": True},
            {"name": "S", "dx": 96 if inline_e else 48, "dy": 16 if inline_e else 0, "order": 3, "side": "R" if inline_e else "T", "connected": True},
        ]
        bbox = [0, 16 if inline_e else 0, 96 if (inline_c or inline_e) else 64, 80 if inline_c else 96]
        return pins, bbox
    sym = SYMBOL_LIBRARY.get(ct)
    if sym:
        return (
            [{"name": p.name, "dx": p.dx, "dy": p.dy, "order": p.order, "connected": True} for p in sym.pins],
            list(sym.bbox),
        )
    return [], [0, 0, 80, 96]


def is_inline_transistor(comp: Any) -> bool:
    """Return True if `comp` is a transistor carrying inline-collector or inline-emitter custom pins."""
    ctype = (getattr(comp, "type", None) or getattr(comp, "comp_type", "") or "").lower()
    if ctype not in ("npn", "pnp", "njf", "pjf"):
        return False
    ann = getattr(comp, "annotations", None) or {}
    if ann.get("bjt_inline_c") or ann.get("bjt_inline_e"):
        return True
    cpins = getattr(comp, "custom_pins", None) or ()
    return len(cpins) == 3 and any(int(p.get("dx", 0)) >= 80 for p in cpins)


def build_crystal_3pin_custom_pins() -> Tuple[List[Dict[str, Any]], List[int]]:
    """
    Build canonical 16-unit LTspice grid `(custom_pins, custom_bbox)` for a 3-pin
    ceramic crystal filter / resonator (`Z101 10.7MM` style):
      - Pin "1"   at (16, 0)  (TOP-LEFT in R0)
      - Pin "2"   at (48, 0)  (TOP-RIGHT in R0)
      - Pin "GND" at (32, 64) (BOTTOM-CENTER in R0)
      - Local bbox `[0, 0, 64, 64]` (rotates cleanly through R0/R90/R180/R270).
    """
    pins: List[Dict[str, Any]] = [
        {"name": "1", "dx": 16, "dy": 0, "order": 1, "side": "T", "connected": True},
        {"name": "2", "dx": 48, "dy": 0, "order": 2, "side": "T", "connected": True},
        {"name": "GND", "dx": 32, "dy": 64, "order": 3, "side": "B", "connected": True},
    ]
    return pins, [0, 0, 64, 64]


def is_3pin_crystal(comp: Any) -> bool:
    """Return True if `comp` is a 3-terminal crystal / ceramic resonator (`Z101` style)."""
    ctype = getattr(comp, "type", None) or getattr(comp, "comp_type", "")
    if ctype != "crystal":
        return False
    params = getattr(comp, "params", None) or {}
    try:
        if int(params.get("terminals", 0)) == 3:
            return True
    except (TypeError, ValueError):
        pass
    cpins = getattr(comp, "custom_pins", None) or ()
    if len(cpins) >= 3:
        return True
    try:
        if int(getattr(comp, "crystal_terminals", 0) or 0) == 3:
            return True
    except (TypeError, ValueError):
        pass
    ann = getattr(comp, "annotations", None) or {}
    try:
        if int(ann.get("crystal_terminals", 0)) == 3:
            return True
    except (TypeError, ValueError):
        pass
    pins = getattr(comp, "pins", None) or ()
    return any(
        str(getattr(p, "name", "") if not isinstance(p, dict) else p.get("name", "")).strip().lower() in ("gnd", "3")
        for p in pins
    )


def parse_crystal_frequency_hz(text: str) -> Optional[float]:
    """
    Parse crystal / ceramic filter frequency strings into Hz:
      '10.7MHz', '10.7MM', '10.7MC', '10.7M' -> 10.7e6
      '455kHz', '455KC', '455K', '19K' -> 455e3 / 19e3
      '3.58M', '4.5M', '32.768kHz', '100Hz', '1.2GHz'
    """
    if not text:
        return None
    s = str(text).strip().replace(" ", "")
    m = re.fullmatch(
        r"(\d+(?:\.\d+)?)(GHz|MHz|kHz|Hz|MM|MC|KC|Meg|G|M|k|K)",
        s,
        re.IGNORECASE,
    )
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).lower()
    if num <= 0:
        return None
    if unit in ("ghz", "g"):
        return num * 1e9
    if unit in ("mhz", "mm", "mc", "meg", "m"):
        return num * 1e6
    if unit in ("khz", "kc", "k"):
        return num * 1e3
    return num


def format_frequency_hz(freq_hz: float) -> str:
    """Format a frequency in Hz into crisp schematic notation (e.g. '10.7MHz', '455kHz', '3.58MHz')."""
    if freq_hz <= 0:
        return "0Hz"
    for factor, unit in ((1e9, "GHz"), (1e6, "MHz"), (1e3, "kHz"), (1.0, "Hz")):
        if freq_hz >= factor * 0.9999:
            scaled = freq_hz / factor
            if abs(scaled - round(scaled)) < 1e-6:
                num_str = str(int(round(scaled)))
            else:
                num_str = f"{scaled:.6g}"
            return f"{num_str}{unit}"
    return f"{freq_hz:.3g}Hz"


_TAPPED_IND_DY_SLOTS: Tuple[int, ...] = (32, 48, 64, 80)


def _assign_tap_dys_for_side(fractions: Sequence[float]) -> List[int]:
    """
    Assign strictly increasing 16-unit grid `dy` slots in `[32, 48, 64, 80]` for
    taps on the same side sorted by fractional axial position `t in [0.1, 0.9]`.
    Avoids duplicate `dy` on the same side while minimizing snapping error
    (tie-breaking toward `dy=48` so `t=0.5` maps to canonical `48`).
    """
    m = len(fractions)
    if m == 0:
        return []
    raw_dys = [16.0 + 80.0 * float(t) for t in fractions]
    slots = _TAPPED_IND_DY_SLOTS
    if m <= len(slots):
        best_comb = min(
            itertools.combinations(slots, m),
            key=lambda comb: (
                sum(abs(d - r) for d, r in zip(comb, raw_dys)),
                sum(abs(d - 48) for d in comb),
                comb,
            ),
        )
        return list(best_comb)
    # Rare >4 taps on one side: spread across the 4 interior slots monotonically
    out: List[int] = []
    for r in raw_dys:
        out.append(min(slots, key=lambda d: (abs(d - r), abs(d - 48), d)))
    return out


def build_tapped_ind_custom_pins(
    coil_taps: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """
    Build canonical 16-unit LTspice grid `(custom_pins, custom_bbox)` for a tapped
    inductor (`comp.type == "ind"` with 1+ verified middle taps):
      - Pin "1" at (16, 16) (TOP in R0)
      - Pin "2" at (16, 96) (BOTTOM in R0)
      - Each middle tap supports local `side` (`"L"` -> `dx=-16` spine side,
        `"R"` -> `dx=48` bulge side, default `"R"` for backwards compatibility)
        and fractional position `t` (`"t"` or `"tap_fraction"`, `dy` snapped to
        `[32, 48, 64, 80]` without duplicates on the same side).
      - Pin names: `"TAP"` for 1 tap; `"TAP1"`, `"TAP2"`, ... in axial order for 2+ taps.
      - Dynamic `custom_bbox`: `[-16, 16, 48, 96]` if any left tap, else `[0, 16, 48, 96]`.
    """
    raw_taps: List[Dict[str, Any]] = list(coil_taps) if coil_taps else [{"t": 0.5, "side": "R"}]
    n_taps = len(raw_taps)
    parsed: List[Dict[str, Any]] = []
    for orig_idx, item in enumerate(raw_taps):
        tap = item if isinstance(item, dict) else {"t": item}
        t_val: Optional[float] = None
        for key in ("t", "tap_fraction"):
            if key in tap and tap[key] is not None:
                try:
                    t_val = float(tap[key])
                    break
                except (TypeError, ValueError):
                    pass
        if t_val is None:
            t_val = 0.5 if n_taps == 1 else float(orig_idx + 1) / float(n_taps + 1)
        t_clamped = max(0.1, min(0.9, t_val))

        raw_side = str(tap.get("local_side") or tap.get("side") or "").strip().upper()
        if raw_side == "L":
            side = "L"
            dx = -16
        elif raw_side == "R":
            side = "R"
            dx = 48
        else:
            side = "R"
            dx = 48
            if "dx" in tap and tap["dx"] is not None:
                try:
                    if float(tap["dx"]) < 16.0:
                        side = "L"
                        dx = -16
                except (TypeError, ValueError):
                    pass

        parsed.append({"t": t_clamped, "side": side, "dx": dx, "orig_idx": orig_idx})

    # Canonical axial order from Pin "1" (t=0) toward Pin "2" (t=1)
    parsed.sort(key=lambda entry: (entry["t"], entry["orig_idx"]))

    for side_key in ("L", "R"):
        side_entries = [entry for entry in parsed if entry["side"] == side_key]
        if side_entries:
            assigned_dys = _assign_tap_dys_for_side([entry["t"] for entry in side_entries])
            for entry, dy_val in zip(side_entries, assigned_dys):
                entry["dy"] = dy_val

    pins: List[Dict[str, Any]] = [
        {"name": "1", "dx": 16, "dy": 16, "order": 1, "side": "T", "connected": True},
        {"name": "2", "dx": 16, "dy": 96, "order": 2, "side": "B", "connected": True},
    ]
    for idx, entry in enumerate(parsed):
        pin_name = "TAP" if len(parsed) == 1 else f"TAP{idx + 1}"
        pins.append({
            "name": pin_name,
            "dx": int(entry["dx"]),
            "dy": int(entry["dy"]),
            "order": 3 + idx,
            "side": entry["side"],
            "connected": True,
        })

    has_left = any(int(p["dx"]) < 0 for p in pins)
    bbox = [-16, 16, 48, 96] if has_left else [0, 16, 48, 96]
    return pins, bbox


def is_tapped_inductor(comp: Any) -> bool:
    """Return True if `comp` represents a tapped inductor (`ind_tapped` or `ind` with TAP pin/annotation)."""
    ctype = getattr(comp, "type", None) or getattr(comp, "comp_type", "")
    if ctype == "ind_tapped":
        return True
    if ctype != "ind":
        return False
    cpins = getattr(comp, "custom_pins", None) or ()
    if any(
        str(p.get("name", "")).upper().startswith("TAP") or str(p.get("name", "")).upper() == "CT"
        for p in cpins
    ):
        return True
    ann = getattr(comp, "annotations", None) or {}
    return bool(ann.get("is_tapped_coil"))


def get_tapped_ind_ordered_tap_pins(comp: Any) -> List[Dict[str, Any]]:
    """
    Return the middle-tap pin definitions for a tapped inductor ordered axially
    from Pin `"1"` (`dy=16`) toward Pin `"2"` (`dy=96`).
    """
    cpins = getattr(comp, "custom_pins", None) or ()
    tap_pins = [
        dict(p)
        for p in cpins
        if isinstance(p, dict)
        and (
            str(p.get("name", "")).upper().startswith("TAP")
            or str(p.get("name", "")).upper() == "CT"
        )
    ]
    if tap_pins:
        tap_pins.sort(
            key=lambda p: (
                float(p.get("dy", 48)),
                int(p.get("order", 999)),
                str(p.get("name", "")),
            )
        )
        return tap_pins
    if is_tapped_inductor(comp):
        return [{"name": "TAP", "dx": 48, "dy": 48, "order": 3, "side": "R", "connected": True}]
    return []


def _clean_sorted_tap_fractions(raw_values: Sequence[Any]) -> List[float]:
    """Clamp valid numeric tap fractions into `[0.1, 0.9]`, sort ascending, and deduplicate."""
    vals: List[float] = []
    for item in raw_values:
        try:
            v = float(item)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        vals.append(max(0.1, min(0.9, v)))
    vals.sort()
    unique: List[float] = []
    for v in vals:
        if not unique or abs(v - unique[-1]) > 1e-4:
            unique.append(v)
    return unique


def get_tapped_ind_tap_fractions(comp: Any) -> List[float]:
    """
    Return sorted unique fractional tap positions in `[0.1, 0.9]` from pin 1 toward pin 2.
    Checks (in priority order):
      1. `comp.params["tap_fractions"]`
      2. `comp.annotations["coil_taps"]` (when 2+ taps, or when `params["tap_fraction"]` is unset)
      3. `comp.params["tap_fraction"]` (legacy single-tap scalar)
      4. `comp.custom_pins` middle-tap `dy` coordinates (`(dy - 16) / 80`, with single `dy=48` -> `0.5`)
    """
    params = getattr(comp, "params", None) or {}
    if isinstance(params.get("tap_fractions"), (list, tuple)) and params["tap_fractions"]:
        cleaned = _clean_sorted_tap_fractions(params["tap_fractions"])
        if cleaned:
            return cleaned

    ann = getattr(comp, "annotations", None) or {}
    raw_taps = ann.get("coil_taps") or []
    ann_vals: List[Any] = []
    if isinstance(raw_taps, (list, tuple)):
        for entry in raw_taps:
            if isinstance(entry, dict):
                if "t" in entry and entry["t"] is not None:
                    ann_vals.append(entry["t"])
                elif "tap_fraction" in entry and entry["tap_fraction"] is not None:
                    ann_vals.append(entry["tap_fraction"])
            else:
                ann_vals.append(entry)
    ann_cleaned = _clean_sorted_tap_fractions(ann_vals)

    has_scalar = "tap_fraction" in params and params["tap_fraction"] is not None
    if len(ann_cleaned) >= 2:
        return ann_cleaned
    if has_scalar:
        scalar_cleaned = _clean_sorted_tap_fractions([params["tap_fraction"]])
        if scalar_cleaned:
            return scalar_cleaned
    if ann_cleaned:
        return ann_cleaned

    tap_pins = get_tapped_ind_ordered_tap_pins(comp)
    if tap_pins:
        if len(tap_pins) == 1 and int(round(float(tap_pins[0].get("dy", 48)))) == 48:
            return [0.5]
        derived = [(float(p.get("dy", 48)) - 16.0) / 80.0 for p in tap_pins]
        cleaned_pins = _clean_sorted_tap_fractions(derived)
        if cleaned_pins:
            return cleaned_pins

    return [0.5] if is_tapped_inductor(comp) else []


def get_tapped_ind_tap_fraction(comp: Any) -> float:
    """Return fractional tap position `t in [0.1, 0.9]` from pin 1 toward pin 2 (default 0.5)."""
    params = getattr(comp, "params", None) or {}
    if "tap_fraction" in params and params["tap_fraction"] is not None:
        try:
            return max(0.1, min(0.9, float(params["tap_fraction"])))
        except (TypeError, ValueError):
            pass
    fracs = get_tapped_ind_tap_fractions(comp)
    return fracs[0] if fracs else 0.5


def split_multi_tapped_inductance(
    total_l: float,
    tap_fractions: Sequence[float],
    k: float = 0.99,
) -> Tuple[List[float], float]:
    """
    Split total inductance `total_l` across `N` sorted unique taps in `[0.1, 0.9]`
    into `N + 1` mutually coupled sub-inductors with turns fractions `dt_i`
    (`sum(dt_i) == 1.0`, `L_i = dt_i^2 * total_l`), satisfying:
        `sum(L_i) + 2*k*sum_{i<j} sqrt(L_i * L_j) ≈ total_l`.
    """
    ltot = max(1e-12, float(total_l))
    k_clamped = max(0.0, min(0.999, float(k)))
    cleaned = _clean_sorted_tap_fractions(tap_fractions)
    if not cleaned:
        return [ltot], k_clamped
    pts = [0.0, *cleaned, 1.0]
    seg_ls: List[float] = []
    for idx in range(len(pts) - 1):
        dt = pts[idx + 1] - pts[idx]
        seg_ls.append(max(1e-12, ltot * (dt * dt)))
    return seg_ls, k_clamped


def split_tapped_inductance(
    total_l: float,
    tap_fraction: float = 0.5,
    k: float = 0.99,
) -> Tuple[float, float, float]:
    """
    Split total inductance `total_l` at winding turns ratio `tap_fraction` (`N1/N = t`, `N2/N = 1-t`)
    into mutually coupled half-windings `(L1, L2, k)` such that `L1 = t^2 * L`, `L2 = (1-t)^2 * L`,
    and `L1 + L2 + 2*k*sqrt(L1*L2) ≈ total_l` with AC tap ratio `V_tap / V_total ≈ (1 - t)`.
    """
    ltot = max(1e-12, float(total_l))
    t = max(0.1, min(0.9, float(tap_fraction)))
    k_clamped = max(0.0, min(0.999, float(k)))
    l1 = max(1e-12, ltot * (t * t))
    l2 = max(1e-12, ltot * ((1.0 - t) * (1.0 - t)))
    return l1, l2, k_clamped


def get_magnetic_group_id(comp: Any) -> Optional[str]:
    """Return stripped `magnetic_group_id` annotation if present on `comp`, else `None`."""
    ann = getattr(comp, "annotations", None) or {}
    raw = ann.get("magnetic_group_id")
    if raw is None:
        return None
    s = str(raw).strip()
    return s if s else None


def get_magnetic_group_core_type(comps: Sequence[Any]) -> str:
    """Return canonical magnetic core style (`iron`/`ferrite`/`tuning_slug`/`air`, default `iron`)."""
    valid = {"iron", "ferrite", "tuning_slug", "air"}
    for c in comps:
        ann = getattr(c, "annotations", None) or {}
        ct = str(ann.get("core_type") or "").strip().lower()
        if ct in valid:
            return ct
    return "iron"


def get_magnetic_group_coupling_k(comps: Sequence[Any]) -> float:
    """
    Return mutual coupling coefficient `k` for a coupled magnetic group:
      - Uses explicit `annotations["coupling_k"]` if present on any member (clamped to `(0, 0.9999]`),
      - Otherwise defaults to `0.95` for `air` cores and `0.99` for `iron`/`ferrite`/`tuning_slug`.
    """
    for c in comps:
        ann = getattr(c, "annotations", None) or {}
        if "coupling_k" in ann and ann["coupling_k"] is not None:
            try:
                kv = float(ann["coupling_k"])
                if math.isfinite(kv) and kv > 0.0:
                    return max(0.0, min(0.9999, kv))
            except (TypeError, ValueError):
                pass
    core_type = get_magnetic_group_core_type(comps)
    return 0.95 if core_type == "air" else 0.99


def snap_to_grid(val: float, grid: int = GRID_SIZE) -> int:
    return int(round(val / grid) * grid)


# SPICE / vintage engineering multiplier suffixes
_SPICE_MULTIPLIERS: Dict[str, float] = {
    "t": 1e12,
    "g": 1e9,
    "meg": 1e6,
    "k": 1e3,
    "m": 1e-3,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "n": 1e-9,
    "p": 1e-12,
    "f": 1e-15,
}


def parse_spice_value(text: str) -> Optional[float]:
    """
    Parse SPICE and vintage European component values into SI floats:
    Examples:
      '10k', '4.7k', '4K7' -> 4700.0
      '100uF', '2u2', '0.1u', '47µF' -> farads
      '22pF', '470p', '10nF' -> farads
      '1Meg', '2M2' (resistor/general), '10mH', '100R', '4R7', '12V', '10mV'
    """
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None

    # Strip trailing units (Ohm, Ω, F, H, V, A, Hz) while preserving 'Meg', 'm', 'u', 'n', 'p', 'k'
    s_clean = s.replace("Ω", "").replace("ohm", "").replace("OHM", "").replace("Ohm", "").strip()
    s_clean = re.sub(r"(?i)(farads?|henr(?:y|ies)|volts?|amps?|hz)$", "", s_clean).strip()

    # Handle vintage European RKM notation: e.g. 4K7, 2u2, 4R7, 1M5, 3n3, 6p8
    rkm = re.fullmatch(r"([+-]?\d+)([RrKkMmUuµμNnPp])(\d+)", s_clean)
    if rkm:
        whole, unit, frac = rkm.groups()
        base = float(f"{whole}.{frac}")
        u_low = unit.lower()
        if u_low == "r":
            return base
        if unit == "M":
            # In vintage resistor notation, uppercase 2M2 means 2.2 Megaohm
            return base * 1e6
        mult = _SPICE_MULTIPLIERS.get(u_low, 1.0)
        return base * mult

    # Standard numeric + optional suffix (e.g. 10k, 100uF, 1Meg, 470, 1e-6, 10mH, 0.01u)
    m = re.match(
        r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*([mM][eE][gG]|[tTgGkKmMuUµμnNpPfFrR])?[fFhHvVaA]?\s*$",
        s_clean,
    )
    if not m:
        return None
    num = float(m.group(1))
    suf = m.group(2)
    if not suf:
        return num
    if suf.lower() == "r":
        return num
    if suf == "M" and any(ch in s.lower() for ch in ("meg", "ω", "ohm")):
        return num * 1e6
    mult = _SPICE_MULTIPLIERS.get(suf.lower(), 1.0)
    return num * mult


def normalize_vintage_value(text: str, comp_type: str = "res") -> str:
    """Convert European/vintage notations like '4K7', '100uF', '100Ω' into clean LTspice values."""
    if not text:
        return ""
    s = text.strip()
    # Don't mutate device model names or SPICE source functions like SINE(...) / AC 1
    if comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic", "antenna", "transformer", "crystal"):
        return s
    if re.search(r"(?i)\b(sin|sine|pulse|ac|exp|pwl)\b", s):
        return s
    val = parse_spice_value(s)
    if val is None:
        return s
    if comp_type == "ind":
        return f"{format_si_value(val)}H"
    return format_si_value(val)


def format_si_value(val: float) -> str:
    """Format a float into crisp LTspice engineering notation (e.g. 4.7k, 100n, 10u)."""
    if val == 0:
        return "0"
    av = abs(val)
    sign = "-" if val < 0 else ""
    scales = [
        (1e9, "G"),
        (1e6, "Meg"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "u"),
        (1e-9, "n"),
        (1e-12, "p"),
        (1e-15, "f"),
    ]
    for factor, unit in scales:
        if av >= factor * 0.9999:
            scaled = av / factor
            if abs(scaled - round(scaled)) < 1e-6:
                num_str = str(int(round(scaled)))
            else:
                num_str = f"{scaled:.3g}"
            return f"{sign}{num_str}{unit}"
    return f"{val:.3e}"


def parse_transformer_value(val: str) -> Tuple[float, float, float]:
    """Parse transformer spec like '10m:10m k=0.99' or '100m:25m k=0.98' -> (Lp, Ls, k)."""
    lp, ls, k = 10e-3, 10e-3, 0.99
    if not val:
        return lp, ls, k
    m_ind = re.search(r"([0-9.]+[a-zA-Zµμ]*)\s*:\s*([0-9.]+[a-zA-Zµμ]*)", val)
    if m_ind:
        v1 = parse_spice_value(m_ind.group(1))
        v2 = parse_spice_value(m_ind.group(2))
        if v1 and v1 > 0:
            lp = v1
        if v2 and v2 > 0:
            ls = v2
    m_k = re.search(r"k\s*=\s*([0-9.]+)", val, re.IGNORECASE)
    if m_k:
        kv = float(m_k.group(1))
        if 0.0 < kv < 1.0:
            k = kv
    return lp, ls, k


def parse_source_spec(value: str, extra: Optional[Dict] = None) -> Dict:
    """
    Parse LTspice-compatible Voltage/Current source specification:
    Supports:
      - Plain DC: '12', '9V', '-15'
      - AC small-signal: 'AC 1', 'DC 0 AC 1', 'SINE(0 0.05 1k) AC 1'
      - SINE / SIN: 'SINE(Voff Vamp Freq [Td Theta Phi])'
      - PULSE: 'PULSE(V1 V2 Td Tr Tf Ton Per)'
    """
    spec = {
        "dc": 0.0,
        "ac_mag": 0.0,
        "ac_phase": 0.0,
        "wave": "dc",
        "voff": 0.0,
        "vamp": 0.0,
        "freq": 1000.0,
        "td": 0.0,
        "v1": 0.0,
        "v2": 0.0,
        "tr": 1e-6,
        "tf": 1e-6,
        "ton": 0.5e-3,
        "per": 1e-3,
    }
    s = (value or "0").strip()

    # Parse AC mag [phase]
    m_ac = re.search(r"(?i)\bAC\s+([^\s()]+)(?:\s+([+-]?\d*\.?\d+))?", s)
    if m_ac:
        mag = parse_spice_value(m_ac.group(1))
        if mag is not None:
            spec["ac_mag"] = mag
        if m_ac.group(2):
            spec["ac_phase"] = float(m_ac.group(2))

    # Parse SINE(...) or SIN(...)
    m_sin = re.search(r"(?i)\bSINE?\s*\(([^)]+)\)", s)
    if m_sin:
        parts = [p.strip() for p in re.split(r"[\s,]+", m_sin.group(1).strip()) if p.strip()]
        vals = [parse_spice_value(p) for p in parts]
        spec["wave"] = "sine"
        if len(vals) >= 1 and vals[0] is not None:
            spec["voff"] = vals[0]
            spec["dc"] = vals[0]
        if len(vals) >= 2 and vals[1] is not None:
            spec["vamp"] = vals[1]
        if len(vals) >= 3 and vals[2] is not None:
            spec["freq"] = vals[2]
        if len(vals) >= 4 and vals[3] is not None:
            spec["td"] = vals[3]

    # Parse PULSE(...)
    m_pls = re.search(r"(?i)\bPULSE\s*\(([^)]+)\)", s)
    if m_pls:
        parts = [p.strip() for p in re.split(r"[\s,]+", m_pls.group(1).strip()) if p.strip()]
        vals = [parse_spice_value(p) for p in parts]
        spec["wave"] = "pulse"
        if len(vals) >= 1 and vals[0] is not None:
            spec["v1"] = vals[0]
            spec["dc"] = vals[0]
        if len(vals) >= 2 and vals[1] is not None:
            spec["v2"] = vals[1]
        if len(vals) >= 3 and vals[2] is not None:
            spec["td"] = vals[2]
        if len(vals) >= 4 and vals[3] is not None:
            spec["tr"] = max(vals[3], 1e-9)
        if len(vals) >= 5 and vals[4] is not None:
            spec["tf"] = max(vals[4], 1e-9)
        if len(vals) >= 6 and vals[5] is not None:
            spec["ton"] = vals[5]
        if len(vals) >= 7 and vals[6] is not None:
            spec["per"] = max(vals[6], 1e-9)

    # Parse explicit DC <val> or standalone numeric value
    m_dc = re.search(r"(?i)\bDC\s+([^\s()]+)", s)
    if m_dc:
        vdc = parse_spice_value(m_dc.group(1))
        if vdc is not None:
            spec["dc"] = vdc
    elif spec["wave"] == "dc":
        # Strip AC part and parse remaining numeric
        rem = re.sub(r"(?i)\bAC\s+[^\s()]+(?:\s+[+-]?\d*\.?\d+)?", "", s).strip()
        if rem:
            vdc = parse_spice_value(rem)
            if vdc is not None:
                spec["dc"] = vdc

    if extra:
        for key in ("dc", "ac_mag", "ac_phase", "voff", "vamp", "freq"):
            if key in extra and extra[key] is not None:
                try:
                    spec[key] = float(extra[key])
                except (TypeError, ValueError):
                    pass
    return spec


def eval_source_at_time(spec: Dict, t: float) -> float:
    """Evaluate voltage or current source waveform at time t (seconds)."""
    wave = spec.get("wave", "dc")
    if wave == "sine":
        td = spec.get("td", 0.0)
        if t < td:
            return spec.get("voff", 0.0)
        return spec.get("voff", 0.0) + spec.get("vamp", 0.0) * math.sin(
            2.0 * math.pi * spec.get("freq", 1000.0) * (t - td)
        )
    if wave == "pulse":
        v1 = spec.get("v1", 0.0)
        v2 = spec.get("v2", 5.0)
        td = spec.get("td", 0.0)
        tr = max(spec.get("tr", 1e-6), 1e-9)
        tf = max(spec.get("tf", 1e-6), 1e-9)
        ton = spec.get("ton", 0.5e-3)
        per = max(spec.get("per", 1e-3), tr + ton + tf + 1e-9)
        if t < td:
            return v1
        tau = (t - td) % per
        if tau < tr:
            return v1 + (v2 - v1) * (tau / tr)
        if tau < tr + ton:
            return v2
        if tau < tr + ton + tf:
            return v2 - (v2 - v1) * ((tau - tr - ton) / tf)
        return v1
    return spec.get("dc", 0.0)
