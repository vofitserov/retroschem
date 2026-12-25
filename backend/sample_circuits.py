"""
Built-in vintage solid-state electronic circuits (1970s analog classics)
and authentic vintage-manual GIF diagram generator.

Each sample provides:
- A clean, verified reference SchematicModel (valid ERC, accurate DC/AC/Transient)
- A genuine palette-indexed .gif rendering in vintage technical-handbook style
  (zig-zag resistors, circled transistors, curved electrolytics, junction dots,
   vintage cream paper & scan texture) that can be fed directly into our local
   OpenCV + RapidOCR pipeline or downloaded by the user to test uploads!

Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from typing import Any, Callable, Dict, List, Tuple

from .models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    WireModel,
)
from .vintage_library import get_world_pins, transform_point


def _build_ce_preamp() -> SchematicModel:
    """Build the 1974 2N2222 common-emitter audio preamp reference schematic.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: None.
    Outputs: Verified SchematicModel with +12V voltage-divider bias, coupling/bypass caps, wires, junctions, and net labels.
    """
    # Key tracks (16-unit LTspice grid):
    # VCC rail: y = 80
    # GND rail: y = 448
    # Input source V2: x = 96, + at (96, 288), - at (96, 368)
    # C1 (polcap, R270): pins (0,-16) -> wait let's check R270 for polcap!
    # polcap R0: '+' at (16, 0), '-' at (16, 64)
    # R270 transform(dx, dy) = (dy, -dx):
    #   '+' at (0, -16), '-' at (64, -16)
    # So placing C1 at (144, 304) R270 -> '+' at (144, 288), '-' at (208, 288)!
    # Base node B at x = 288, y = 288!
    # R1 (47k, R0): pins (16, 16), (16, 96) -> placed at (272, 112) -> (288, 128) to (288, 208)
    # R2 (10k, R0): placed at (272, 320) -> (288, 336) to (288, 416)
    # Q1 (2N2222 npn, R0): C=(64,0), B=(0,48), E=(64,96)
    #   Placed at (368, 240) -> C=(432, 240), B=(368, 288), E=(432, 336)!
    # Rc (R3=2.2k, R0): placed at (416, 112) -> (432, 128) to (432, 208)
    # Re (R4=470, R0): placed at (416, 336) -> (432, 352) to (432, 432)
    # C3 (100u emitter bypass polcap, R0): placed at (512, 352) -> '+'(528,352), '-'(528,416)
    # C2 (10u output coupling polcap, R270): placed at (512, 240) -> '+'(512,224), '-'(576,224)
    # R5 (10k load, R0): placed at (624, 272) -> (640, 288) to (640, 368)
    # V1 (+12V DC supply, R0): '+'=(0,16), '-'=(0,96) -> placed at (752, 224) -> '+'(752,240), '-'(752,320)
    comps = [
        ComponentModel(id="c1", refdes="V2", type="voltage", value="SINE(0 0.015 1k) AC 1", x=96, y=272, rotation="R0"),
        ComponentModel(id="c2", refdes="C1", type="polcap", value="10u", x=208, y=272, rotation="R90"),
        ComponentModel(id="c3", refdes="R1", type="res", value="47k", x=272, y=112, rotation="R0"),
        ComponentModel(id="c4", refdes="R2", type="res", value="10k", x=272, y=320, rotation="R0"),
        ComponentModel(id="c5", refdes="Q1", type="npn", value="2N2222", model="2N2222", x=368, y=240, rotation="R0"),
        ComponentModel(id="c6", refdes="R3", type="res", value="2.2k", x=416, y=112, rotation="R0"),
        ComponentModel(id="c7", refdes="R4", type="res", value="470", x=416, y=336, rotation="R0"),
        ComponentModel(id="c8", refdes="C3", type="polcap", value="100u", x=512, y=352, rotation="R0"),
        ComponentModel(id="c9", refdes="C2", type="polcap", value="10u", x=512, y=240, rotation="R270"),
        ComponentModel(id="c10", refdes="R5", type="res", value="10k", x=624, y=272, rotation="R0"),
        ComponentModel(id="c11", refdes="V1", type="voltage", value="12", x=752, y=224, rotation="R0"),
    ]
    wires = [
        # VCC rail (y=80)
        WireModel(id="w1", x1=288, y1=80, x2=752, y2=80),
        WireModel(id="w2", x1=288, y1=80, x2=288, y2=128),
        WireModel(id="w3", x1=432, y1=80, x2=432, y2=128),
        WireModel(id="w4", x1=752, y1=80, x2=752, y2=240),
        # Input signal path
        WireModel(id="w5", x1=96, y1=288, x2=144, y2=288),
        WireModel(id="w6", x1=208, y1=288, x2=368, y2=288),
        # Base divider vertical bus
        WireModel(id="w7", x1=288, y1=208, x2=288, y2=336),
        # Collector to Rc and C2
        WireModel(id="w8", x1=432, y1=208, x2=432, y2=240),
        WireModel(id="w9", x1=432, y1=224, x2=512, y2=224),
        # Output coupling C2 to load R5
        WireModel(id="w10", x1=576, y1=224, x2=640, y2=224),
        WireModel(id="w11", x1=640, y1=224, x2=640, y2=288),
        # Emitter to Re and C3
        WireModel(id="w12", x1=432, y1=336, x2=432, y2=352),
        WireModel(id="w13", x1=432, y1=336, x2=528, y2=336),
        WireModel(id="w14", x1=528, y1=336, x2=528, y2=352),
        # Ground rail (y=448)
        WireModel(id="w15", x1=96, y1=448, x2=752, y2=448),
        WireModel(id="w16", x1=96, y1=368, x2=96, y2=448),
        WireModel(id="w17", x1=288, y1=416, x2=288, y2=448),
        WireModel(id="w18", x1=432, y1=432, x2=432, y2=448),
        WireModel(id="w19", x1=528, y1=416, x2=528, y2=448),
        WireModel(id="w20", x1=640, y1=368, x2=640, y2=448),
        WireModel(id="w21", x1=752, y1=320, x2=752, y2=448),
    ]
    junctions = [
        JunctionModel(x=432, y=80),
        JunctionModel(x=288, y=288),
        JunctionModel(x=432, y=224),
        JunctionModel(x=432, y=336),
        JunctionModel(x=288, y=448),
        JunctionModel(x=432, y=448),
        JunctionModel(x=528, y=448),
        JunctionModel(x=640, y=448),
    ]
    labels = [
        NetLabelModel(id="lbl1", name="0", x=432, y=448),
        NetLabelModel(id="lbl2", name="VCC", x=592, y=80),
        NetLabelModel(id="lbl3", name="IN", x=112, y=288),
        NetLabelModel(id="lbl4", name="OUT", x=640, y=224),
    ]
    return SchematicModel(
        title="1974 Common-Emitter Audio Preamp (2N2222)",
        sheet_width=880,
        sheet_height=560,
        components=comps,
        wires=wires,
        junctions=junctions,
        labels=labels,
    )


def _build_opamp_lpf() -> SchematicModel:
    """Build the 1976 uA741 active inverting low-pass filter reference schematic.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: None.
    Outputs: Verified SchematicModel for a -10 (+20 dB) gain, 1.59 kHz corner uA741 inverting filter.
    """
    # V1 (input SINE + AC) at (112, 224) R0 -> '+'(112, 240), '-'(112, 320)
    # R1 (10k, R90): res R90 pins (-16,16) and (-96,16)
    #   Place R1 at (288, 224) R90 -> pins (272, 240) and (192, 240)!
    # U1 (opamp 3-pin, R0): IN-=(-32,48), IN+=(-32,80), OUT=(32,64)
    #   Place U1 at (416, 192) R0 -> IN-=(384, 240), IN+=(384, 272), OUT=(448, 256)!
    # Feedback R2 (100k, R90) above U1 at y=144:
    #   Place R2 at (464, 128) R90 -> pins (448, 144) and (368, 144)!
    # Feedback C1 (1n, R270) above R2 at y=96:
    #   cap R270 pins (0,-16) and (64,-16)
    #   Place C1 at (384, 112) R270 -> pins (384, 96) and (448, 96)!
    # Load R3 (10k, R0) at x=576:
    #   Place R3 at (560, 272) R0 -> pins (576, 288) and (576, 368)!
    comps = [
        ComponentModel(id="c1", refdes="V1", type="voltage", value="SINE(0 0.25 500) AC 1", x=112, y=224, rotation="R0"),
        ComponentModel(id="c2", refdes="R1", type="res", value="10k", x=288, y=224, rotation="R90"),
        ComponentModel(id="c3", refdes="U1", type="opamp", value="uA741", model="uA741", x=416, y=192, rotation="R0"),
        ComponentModel(id="c4", refdes="R2", type="res", value="100k", x=464, y=128, rotation="R90"),
        ComponentModel(id="c5", refdes="C1", type="cap", value="1n", x=384, y=112, rotation="R270"),
        ComponentModel(id="c6", refdes="R3", type="res", value="10k", x=560, y=272, rotation="R0"),
    ]
    wires = [
        # Input V1 -> R1 -> IN-
        WireModel(id="w1", x1=112, y1=240, x2=192, y2=240),
        WireModel(id="w2", x1=272, y1=240, x2=384, y2=240),
        # Summing node up to feedback R2 and C1
        WireModel(id="w3", x1=336, y1=96, x2=336, y2=240),
        WireModel(id="w4", x1=336, y1=144, x2=368, y2=144),
        WireModel(id="w5", x1=336, y1=96, x2=384, y2=96),
        # Feedback right side down to OUT
        WireModel(id="w6", x1=448, y1=96, x2=496, y2=96),
        WireModel(id="w7", x1=448, y1=144, x2=496, y2=144),
        WireModel(id="w8", x1=496, y1=96, x2=496, y2=256),
        # OUT to load R3
        WireModel(id="w9", x1=448, y1=256, x2=576, y2=256),
        WireModel(id="w10", x1=576, y1=256, x2=576, y2=288),
        # IN+ to GND rail (y=400)
        WireModel(id="w11", x1=384, y1=272, x2=352, y2=272),
        WireModel(id="w12", x1=352, y1=272, x2=352, y2=400),
        # Ground rail
        WireModel(id="w13", x1=112, y1=320, x2=112, y2=400),
        WireModel(id="w14", x1=576, y1=368, x2=576, y2=400),
        WireModel(id="w15", x1=112, y1=400, x2=576, y2=400),
    ]
    junctions = [
        JunctionModel(x=336, y=240),
        JunctionModel(x=336, y=144),
        JunctionModel(x=496, y=144),
        JunctionModel(x=496, y=256),
        JunctionModel(x=352, y=400),
    ]
    labels = [
        NetLabelModel(id="lbl1", name="0", x=352, y=400),
        NetLabelModel(id="lbl2", name="IN", x=144, y=240),
        NetLabelModel(id="lbl3", name="OUT", x=544, y=256),
    ]
    return SchematicModel(
        title="1976 uA741 Active Inverting Low-Pass Filter",
        sheet_width=760,
        sheet_height=500,
        components=comps,
        wires=wires,
        junctions=junctions,
        labels=labels,
    )


def _build_zener_psu() -> SchematicModel:
    """Build the 1972 half-wave rectified 5.1V Zener regulated power supply schematic.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: None.
    Outputs: Verified SchematicModel combining 1N4007 rectification, 47uF filtering, and 1N4733A regulation.
    """
    # V1 (14Vpeak 500Hz AC) at (112, 224) R0 -> '+'(112,240), '-'(112,320)
    # D1 (1N4007, R270): diode R0 A=(16,0), K=(16,64); R270 -> A=(0,-16), K=(64,-16)
    #   Place D1 at (176, 176) R270 -> A=(176,160), K=(240,160)!
    # C1 (47u filter cap, R0): '+'=(16,0), '-'=(16,64) -> place at (288, 224) -> '+'(304,224), '-'(304,288)
    # R1 (220 dropper, R90): pins (-16,16) and (-96,16) -> place at (464, 144) R90 -> (448,160), (368,160)
    # D2 (1N4733A zener, R0): K=(16,0) top, A=(16,64) bottom -> place at (496, 224) -> K=(512,224), A=(512,288)
    # R2 (1k load, R0): pins (16,16), (16,96) -> place at (608, 208) -> (624,224), (624,304)
    comps = [
        ComponentModel(id="c1", refdes="V1", type="voltage", value="SINE(0 14 500) AC 1", x=112, y=224, rotation="R0"),
        ComponentModel(id="c2", refdes="D1", type="diode", value="1N4007", model="1N4007", x=176, y=176, rotation="R270"),
        ComponentModel(id="c3", refdes="C1", type="polcap", value="47u", x=288, y=224, rotation="R0"),
        ComponentModel(id="c4", refdes="R1", type="res", value="220", x=464, y=144, rotation="R90"),
        ComponentModel(id="c5", refdes="D2", type="zener", value="1N4733A", model="1N4733A", x=496, y=224, rotation="R0"),
        ComponentModel(id="c6", refdes="R2", type="res", value="1k", x=608, y=208, rotation="R0"),
    ]
    wires = [
        # AC source up to diode D1
        WireModel(id="w1", x1=112, y1=160, x2=112, y2=240),
        WireModel(id="w2", x1=112, y1=160, x2=176, y2=160),
        # Rectified DC bus to C1 and R1
        WireModel(id="w3", x1=240, y1=160, x2=368, y2=160),
        WireModel(id="w4", x1=304, y1=160, x2=304, y2=224),
        # Regulated 5.1V bus to Zener D2 and Load R2
        WireModel(id="w5", x1=448, y1=160, x2=624, y2=160),
        WireModel(id="w6", x1=512, y1=160, x2=512, y2=224),
        WireModel(id="w7", x1=624, y1=160, x2=624, y2=224),
        # Ground rail (y=368)
        WireModel(id="w8", x1=112, y1=320, x2=112, y2=368),
        WireModel(id="w9", x1=304, y1=288, x2=304, y2=368),
        WireModel(id="w10", x1=512, y1=288, x2=512, y2=368),
        WireModel(id="w11", x1=624, y1=304, x2=624, y2=368),
        WireModel(id="w12", x1=112, y1=368, x2=624, y2=368),
    ]
    junctions = [
        JunctionModel(x=304, y=160),
        JunctionModel(x=512, y=160),
        JunctionModel(x=304, y=368),
        JunctionModel(x=512, y=368),
    ]
    labels = [
        NetLabelModel(id="lbl1", name="0", x=304, y=368),
        NetLabelModel(id="lbl2", name="VAC", x=128, y=160),
        NetLabelModel(id="lbl3", name="VRECT", x=304, y=160),
        NetLabelModel(id="lbl4", name="VREG", x=576, y=160),
    ]
    return SchematicModel(
        title="1972 Rectified 5.1V Zener Regulator (1N4007 + 1N4733A)",
        sheet_width=760,
        sheet_height=480,
        components=comps,
        wires=wires,
        junctions=junctions,
        labels=labels,
    )


def _build_jfet_clipper() -> SchematicModel:
    """Build the 1978 2N5457 JFET preamp and symmetric 1N4148 overdrive clipper schematic.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: None.
    Outputs: Verified SchematicModel with a +9V self-biased N-JFET stage driving anti-parallel clipping diodes.
    """
    # V2 (signal) at (96, 256) -> '+'(96,272), '-'(96,352)
    # C1 (100n, R270) at (144, 288) -> (144,272) to (208,272)
    # R1 (1Meg gate bias, R0) at (240, 288) -> (256,304) to (256,384)
    # J1 (2N5457 njf, R0): D=(48,0), G=(0,64), S=(48,96)
    #   Place J1 at (320, 208) -> D=(368,208), G=(320,272), S=(368,304)!
    # R2 (10k drain load, R0) at (352, 96) -> (368,112) to (368,192)
    # R3 (1.5k source self-bias, R0) at (352, 304) -> (368,320) to (368,400)
    # C2 (1u coupling, R270) at (432, 224) -> (432,208) to (496,208)
    # R4 (2.2k clip series, R90) at (608, 192) -> (592,208) to (512,208)
    # D1 (1N4148 down, R0) at (624, 256) -> A=(640,256), K=(640,320)
    # D2 (1N4148 up, R180): R180 -> A=(-16,0), K=(-16,-64) -> place at (720, 320) -> A=(704,320), K=(704,256)
    # R5 (47k output load, R0) at (752, 240) -> (768,256) to (768,336)
    # V1 (+9V battery, R0) at (832, 208) -> '+'(832,224), '-'(832,304)
    comps = [
        ComponentModel(id="c1", refdes="V2", type="voltage", value="SINE(0 0.45 1k) AC 1", x=96, y=256, rotation="R0"),
        ComponentModel(id="c2", refdes="C1", type="cap", value="100n", x=144, y=288, rotation="R270"),
        ComponentModel(id="c3", refdes="R1", type="res", value="1Meg", x=240, y=288, rotation="R0"),
        ComponentModel(id="c4", refdes="J1", type="njf", value="2N5457", model="2N5457", x=320, y=208, rotation="R0"),
        ComponentModel(id="c5", refdes="R2", type="res", value="10k", x=352, y=96, rotation="R0"),
        ComponentModel(id="c6", refdes="R3", type="res", value="1.5k", x=352, y=304, rotation="R0"),
        ComponentModel(id="c7", refdes="C2", type="polcap", value="1u", x=432, y=224, rotation="R270"),
        ComponentModel(id="c8", refdes="R4", type="res", value="2.2k", x=608, y=192, rotation="R90"),
        ComponentModel(id="c9", refdes="D1", type="diode", value="1N4148", model="1N4148", x=624, y=256, rotation="R0"),
        ComponentModel(id="c10", refdes="D2", type="diode", value="1N4148", model="1N4148", x=720, y=320, rotation="R180"),
        ComponentModel(id="c11", refdes="R5", type="res", value="47k", x=752, y=240, rotation="R0"),
        ComponentModel(id="c12", refdes="V1", type="voltage", value="9", x=832, y=208, rotation="R0"),
    ]
    wires = [
        # +9V rail (y=64)
        WireModel(id="w1", x1=368, y1=64, x2=832, y2=64),
        WireModel(id="w2", x1=368, y1=64, x2=368, y2=112),
        WireModel(id="w3", x1=832, y1=64, x2=832, y2=224),
        # Input to Gate
        WireModel(id="w4", x1=96, y1=272, x2=144, y2=272),
        WireModel(id="w5", x1=208, y1=272, x2=320, y2=272),
        WireModel(id="w6", x1=256, y1=272, x2=256, y2=304),
        # Drain to R2 & C2
        WireModel(id="w7", x1=368, y1=192, x2=368, y2=208),
        WireModel(id="w8", x1=368, y1=208, x2=432, y2=208),
        # Source to R3
        WireModel(id="w9", x1=368, y1=304, x2=368, y2=320),
        # C2 to R4 to Clipper diodes & output load
        WireModel(id="w10", x1=496, y1=208, x2=512, y2=208),
        WireModel(id="w11", x1=592, y1=208, x2=768, y2=208),
        WireModel(id="w12", x1=640, y1=208, x2=640, y2=256),
        WireModel(id="w13", x1=704, y1=208, x2=704, y2=256),
        WireModel(id="w14", x1=768, y1=208, x2=768, y2=256),
        # Ground rail (y=432)
        WireModel(id="w15", x1=96, y1=432, x2=832, y2=432),
        WireModel(id="w16", x1=96, y1=352, x2=96, y2=432),
        WireModel(id="w17", x1=256, y1=384, x2=256, y2=432),
        WireModel(id="w18", x1=368, y1=400, x2=368, y2=432),
        WireModel(id="w19", x1=640, y1=320, x2=640, y2=432),
        WireModel(id="w20", x1=704, y1=320, x2=704, y2=432),
        WireModel(id="w21", x1=768, y1=336, x2=768, y2=432),
        WireModel(id="w22", x1=832, y1=304, x2=832, y2=432),
    ]
    junctions = [
        JunctionModel(x=256, y=272),
        JunctionModel(x=368, y=208),
        JunctionModel(x=640, y=208),
        JunctionModel(x=704, y=208),
        JunctionModel(x=256, y=432),
        JunctionModel(x=368, y=432),
        JunctionModel(x=640, y=432),
        JunctionModel(x=704, y=432),
        JunctionModel(x=768, y=432),
    ]
    labels = [
        NetLabelModel(id="lbl1", name="0", x=368, y=432),
        NetLabelModel(id="lbl2", name="VDD", x=608, y=64),
        NetLabelModel(id="lbl3", name="IN", x=112, y=272),
        NetLabelModel(id="lbl4", name="DRAIN", x=400, y=208),
        NetLabelModel(id="lbl5", name="OUT", x=752, y=208),
    ]
    return SchematicModel(
        title="1978 Vintage 2N5457 JFET Overdrive & 1N4148 Clipper",
        sheet_width=928,
        sheet_height=520,
        components=comps,
        wires=wires,
        junctions=junctions,
        labels=labels,
    )


SAMPLE_CIRCUITS: Dict[str, Dict[str, Any]] = {
    "ce_preamp": {
        "id": "ce_preamp",
        "name": "1974 Common-Emitter Audio Preamp (2N2222)",
        "era": "1974 Discrete Transistor",
        "description": "Classic voltage-divider biased 2N2222 NPN audio amplifier with electrolytic bypass & coupling capacitors.",
        "builder": _build_ce_preamp,
        "recommended_probes": ["IN", "OUT"],
        "tran_stop_ms": 4.0,
    },
    "opamp_lpf": {
        "id": "opamp_lpf",
        "name": "1976 uA741 Active Low-Pass Filter",
        "era": "1976 Analog IC",
        "description": "Inverting active audio low-pass filter (+20 dB gain, 1.59 kHz corner) using the iconic uA741 op-amp.",
        "builder": _build_opamp_lpf,
        "recommended_probes": ["IN", "OUT"],
        "tran_stop_ms": 6.0,
    },
    "zener_psu": {
        "id": "zener_psu",
        "name": "1972 Rectified 5.1V Zener Regulator",
        "era": "1972 Power Supply",
        "description": "Half-wave 1N4007 rectifier with 47uF electrolytic filter and 1N4733A 5.1V Zener regulation.",
        "builder": _build_zener_psu,
        "recommended_probes": ["VAC", "VRECT", "VREG"],
        "tran_stop_ms": 8.0,
    },
    "jfet_clipper": {
        "id": "jfet_clipper",
        "name": "1978 2N5457 JFET Overdrive & 1N4148 Clipper",
        "era": "1978 Vintage Audio FX",
        "description": "Self-biased 2N5457 N-JFET gain stage driving anti-parallel 1N4148 soft-clipping diodes.",
        "builder": _build_jfet_clipper,
        "recommended_probes": ["IN", "DRAIN", "OUT"],
        "tran_stop_ms": 4.0,
    },
}


@dataclass
class _GifCanvas:
    """Drawing context holding lazily imported `cv2`/`np` handles and pixel buffer.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    """

    img: Any
    ink: Tuple[int, int, int]
    w: int
    h: int
    cv2: Any
    np: Any

    def pt(self, comp: ComponentModel, dx: float, dy: float) -> Tuple[int, int]:
        """Transform a component-local offset into integer canvas pixel coordinates.

        Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
        Inputs: comp (ComponentModel) with origin (x, y) and rotation; dx, dy (float) local symbol coordinates.
        Outputs: Tuple (x, y) of integer canvas pixel coordinates after rotation/mirroring and translation.
        """
        tx, ty = transform_point(int(round(dx)), int(round(dy)), comp.rotation)
        return comp.x + tx, comp.y + ty


def _draw_gif_frame_and_net_geometry(canvas: _GifCanvas, schematic: SchematicModel) -> None:
    """Render the sheet border, uppercase title, wires, junction dots, GND symbols, and net labels.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) BGR pixel buffer and OpenCV handles; schematic (SchematicModel) geometry.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink = canvas.cv2, canvas.img, canvas.ink
    cv2.rectangle(img, (10, 10), (canvas.w - 11, canvas.h - 11), (130, 138, 145), 1)
    cv2.putText(
        img,
        schematic.title.upper(),
        (24, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (60, 64, 70),
        1,
        cv2.LINE_AA,
    )

    for wire in schematic.wires:
        cv2.line(img, (wire.x1, wire.y1), (wire.x2, wire.y2), ink, 2, cv2.LINE_AA)

    for j in schematic.junctions:
        cv2.circle(img, (j.x, j.y), 5, ink, -1, cv2.LINE_AA)

    for lbl in schematic.labels:
        if lbl.name == "0":
            gx, gy = lbl.x, lbl.y
            cv2.line(img, (gx, gy), (gx, gy + 14), ink, 2)
            cv2.line(img, (gx - 15, gy + 14), (gx + 15, gy + 14), ink, 2)
            cv2.line(img, (gx - 10, gy + 21), (gx + 10, gy + 21), ink, 2)
            cv2.line(img, (gx - 5, gy + 28), (gx + 5, gy + 28), ink, 2)
        else:
            cv2.putText(
                img,
                lbl.name,
                (lbl.x - 14, max(24, lbl.y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                ink,
                1,
                cv2.LINE_AA,
            )


def _draw_gif_res(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a US-style 6-peak zig-zag resistor symbol between local pins (16, 16) and (16, 96).

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) resistor placement and rotation.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    pts = [
        (16, 16), (16, 28),
        (26, 33), (6, 41), (26, 49), (6, 57), (26, 65), (6, 73), (26, 81),
        (16, 85), (16, 96),
    ]
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, pt(comp, a[0], a[1]), pt(comp, b[0], b[1]), ink, 2, cv2.LINE_AA)


def _draw_gif_cap(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a parallel-plate capacitor or curved-plate polarized electrolytic capacitor symbol.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) with type 'cap' or 'polcap'.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    cv2.line(img, pt(comp, 16, 0), pt(comp, 16, 27), ink, 2)
    cv2.line(img, pt(comp, 16, 37), pt(comp, 16, 64), ink, 2)
    cv2.line(img, pt(comp, 2, 27), pt(comp, 30, 27), ink, 2)
    if comp.type == "polcap":
        arc_pts = [pt(comp, 2 + k * 4, 41 - int(round(4 * math.sin(math.pi * k / 7.0)))) for k in range(8)]
        for a, b in zip(arc_pts[:-1], arc_pts[1:]):
            cv2.line(img, a, b, ink, 2, cv2.LINE_AA)
        cv2.line(img, pt(comp, 24, 15), pt(comp, 30, 15), ink, 1)
        cv2.line(img, pt(comp, 27, 12), pt(comp, 27, 18), ink, 1)
    else:
        cv2.line(img, pt(comp, 2, 37), pt(comp, 30, 37), ink, 2)


def _draw_gif_ind(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a 4-loop vintage inductor coil symbol between local pins (16, 16) and (16, 96).

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) inductor placement and rotation.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    cv2.line(img, pt(comp, 16, 16), pt(comp, 16, 24), ink, 2)
    for k in range(4):
        y0 = 24 + k * 16
        arc = [
            pt(comp, 16 + int(round(10 * math.sin(math.pi * t / 8.0))), y0 + int(round(16 * t / 8.0)))
            for t in range(9)
        ]
        for a, b in zip(arc[:-1], arc[1:]):
            cv2.line(img, a, b, ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 16, 88), pt(comp, 16, 96), ink, 2)


def _draw_gif_diode(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a standard diode (pointing down in R0) or Zener diode (pointing up with wings in R0).

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) with type 'diode' or 'zener'.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, np, img, ink, pt = canvas.cv2, canvas.np, canvas.img, canvas.ink, canvas.pt
    cv2.line(img, pt(comp, 16, 0), pt(comp, 16, 20), ink, 2)
    cv2.line(img, pt(comp, 16, 44), pt(comp, 16, 64), ink, 2)
    if comp.type == "diode":
        tri = np.array([pt(comp, 5, 20), pt(comp, 27, 20), pt(comp, 16, 44)], dtype=np.int32)
        cv2.polylines(img, [tri], True, ink, 2, cv2.LINE_AA)
        cv2.line(img, pt(comp, 5, 44), pt(comp, 27, 44), ink, 2)
    else:
        tri = np.array([pt(comp, 5, 44), pt(comp, 27, 44), pt(comp, 16, 20)], dtype=np.int32)
        cv2.polylines(img, [tri], True, ink, 2, cv2.LINE_AA)
        cv2.line(img, pt(comp, 5, 20), pt(comp, 27, 20), ink, 2)
        cv2.line(img, pt(comp, 5, 20), pt(comp, 2, 14), ink, 2)
        cv2.line(img, pt(comp, 27, 20), pt(comp, 30, 26), ink, 2)


def _draw_gif_bjt(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a circled vintage NPN or PNP bipolar junction transistor symbol.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) with type 'npn' or 'pnp'.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    cv2.circle(img, pt(comp, 48, 48), 28, ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 0, 48), pt(comp, 36, 48), ink, 2)
    cv2.line(img, pt(comp, 36, 28), pt(comp, 36, 68), ink, 3)
    cv2.line(img, pt(comp, 36, 38), pt(comp, 64, 18), ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 64, 18), pt(comp, 64, 0), ink, 2)
    cv2.line(img, pt(comp, 36, 58), pt(comp, 64, 78), ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 64, 78), pt(comp, 64, 96), ink, 2)
    if comp.type == "npn":
        cv2.arrowedLine(img, pt(comp, 44, 64), pt(comp, 60, 75), ink, 2, tipLength=0.45)
    else:
        cv2.arrowedLine(img, pt(comp, 58, 22), pt(comp, 42, 34), ink, 2, tipLength=0.45)


def _draw_gif_fet(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a circled vintage JFET or MOSFET symbol with channel, leads, and gate arrow.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) with type njf/pjf/nmos/pmos.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    cv2.circle(img, pt(comp, 38, 48), 26, ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 32, 24), pt(comp, 32, 72), ink, 3)
    cv2.line(img, pt(comp, 32, 32), pt(comp, 48, 32), ink, 2)
    cv2.line(img, pt(comp, 48, 32), pt(comp, 48, 0), ink, 2)
    cv2.line(img, pt(comp, 32, 64), pt(comp, 48, 64), ink, 2)
    cv2.line(img, pt(comp, 48, 64), pt(comp, 48, 96), ink, 2)
    gy = 64 if comp.type in ("njf", "pjf") else 80
    cv2.line(img, pt(comp, 0, gy), pt(comp, 30, gy), ink, 2)
    if comp.type == "njf":
        cv2.arrowedLine(img, pt(comp, 14, 64), pt(comp, 30, 64), ink, 2, tipLength=0.45)


def _draw_gif_opamp(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a triangular operational amplifier symbol with '-' and '+' input markings.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) opamp placement and rotation.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, np, img, ink, pt = canvas.cv2, canvas.np, canvas.img, canvas.ink, canvas.pt
    tri = np.array([pt(comp, -32, 30), pt(comp, -32, 98), pt(comp, 32, 64)], dtype=np.int32)
    cv2.polylines(img, [tri], True, ink, 2, cv2.LINE_AA)
    cv2.putText(img, "-", pt(comp, -27, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1)
    cv2.putText(img, "+", pt(comp, -27, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, 1)


def _draw_gif_source(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Draw a circled independent voltage or current source symbol with '+' and '-' polarity marks.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) voltage/current source placement.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink, pt = canvas.cv2, canvas.img, canvas.ink, canvas.pt
    cv2.circle(img, pt(comp, 0, 56), 24, ink, 2, cv2.LINE_AA)
    cv2.line(img, pt(comp, 0, 16), pt(comp, 0, 32), ink, 2)
    cv2.line(img, pt(comp, 0, 80), pt(comp, 0, 96), ink, 2)
    cv2.putText(img, "+", pt(comp, -5, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1)
    cv2.putText(img, "-", pt(comp, -4, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1)


_GIF_SYMBOL_DRAWERS: Dict[str, Callable[[_GifCanvas, ComponentModel], None]] = {
    "res": _draw_gif_res,
    "cap": _draw_gif_cap,
    "polcap": _draw_gif_cap,
    "ind": _draw_gif_ind,
    "diode": _draw_gif_diode,
    "zener": _draw_gif_diode,
    "npn": _draw_gif_bjt,
    "pnp": _draw_gif_bjt,
    "njf": _draw_gif_fet,
    "pjf": _draw_gif_fet,
    "nmos": _draw_gif_fet,
    "pmos": _draw_gif_fet,
    "opamp": _draw_gif_opamp,
    "opamp2": _draw_gif_opamp,
    "voltage": _draw_gif_source,
    "current": _draw_gif_source,
}


def _draw_gif_component_label(canvas: _GifCanvas, comp: ComponentModel) -> None:
    """Render component reference designator and shortened value text beside its symbol pins.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: canvas (_GifCanvas) drawing context; comp (ComponentModel) whose refdes and value/model are drawn.
    Outputs: None (mutates canvas.img in place).
    """
    cv2, img, ink = canvas.cv2, canvas.img, canvas.ink
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
    pxs = [p["x"] for p in wpins]
    pys = [p["y"] for p in wpins]
    cx = int(sum(pxs) / max(1, len(pxs)))
    cy = int(sum(pys) / max(1, len(pys)))
    val_short = comp.model or comp.value
    if "SINE" in val_short.upper():
        val_short = "AC"
    elif comp.type == "voltage":
        val_short = f"{val_short}V"

    if comp.rotation in ("R90", "R270"):
        tx, ty = cx - 18, min(pys) - 22
        cv2.putText(img, comp.refdes, (tx, max(24, ty)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ink, 1, cv2.LINE_AA)
        cv2.putText(img, val_short, (tx, max(38, ty + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (45, 50, 58), 1, cv2.LINE_AA)
    else:
        tx, ty = max(pxs) + 18, cy - 6
        if tx > canvas.w - 85:
            tx = min(pxs) - 64
        cv2.putText(img, comp.refdes, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.46, ink, 1, cv2.LINE_AA)
        cv2.putText(img, val_short, (tx, ty + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (45, 50, 58), 1, cv2.LINE_AA)


def render_vintage_schematic_gif(schematic: SchematicModel, add_scan_grain: bool = True) -> bytes:
    """Render a SchematicModel into an authentic 1970s-style palette-indexed GIF image.

    Algorithm stage: Stage 8: Circuit Domain / Netlist / LTspice Export / ERC / MNA Simulator (Reference Circuits & Vintage GIF Renderer).
    Inputs: schematic (SchematicModel) circuit to draw; add_scan_grain (bool) whether to add
        deterministic paper noise (seed 42) before 32-color adaptive GIF quantization.
    Outputs: Raw palette-indexed GIF image bytes suitable for download or CV pipeline testing.
    """
    import cv2
    import numpy as np
    from PIL import Image

    w = max(760, schematic.sheet_width)
    h = max(480, schematic.sheet_height)

    # Warm vintage datasheet paper background (cream #F5F1E6)
    img = np.full((h, w, 3), (230, 241, 245), dtype=np.uint8)  # BGR
    canvas = _GifCanvas(img=img, ink=(22, 24, 28), w=w, h=h, cv2=cv2, np=np)

    _draw_gif_frame_and_net_geometry(canvas, schematic)

    for comp in schematic.components:
        drawer = _GIF_SYMBOL_DRAWERS.get(comp.type)
        if drawer is not None:
            drawer(canvas, comp)
        _draw_gif_component_label(canvas, comp)

    # Optional subtle vintage paper grain (keeps lines crisp while feeling authentic)
    if add_scan_grain:
        rng = np.random.default_rng(42)
        noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Convert BGR -> RGB -> genuine palette-indexed GIF bytes!
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE, colors=32)
    buf = io.BytesIO()
    pil_img.save(buf, format="GIF")
    return buf.getvalue()
