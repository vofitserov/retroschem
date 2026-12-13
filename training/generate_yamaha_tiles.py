#!/usr/bin/env python3
"""
Slice diverse native-resolution training & spatially-disjoint held-out validation tiles
from the Yamaha CR-620 service manual schematic (`tests/real_circuits/yamaha_schematic_2a6e70.jpg`,
rotated 90° CCW to upright 13200x10200) and run iterative two-pass Gemini API annotation
(Pass 1 structured detection -> color-coded visual overlay -> Pass 2 self-verification & refinement).

Uses GOOGLE_CLOUD_PROJECT (Vertex AI ADC) or GEMINI_API_KEY via `google-genai` (`.venv`).
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

YAMAHA_SRC_PATH = REPO_ROOT / "tests" / "real_circuits" / "yamaha_schematic_2a6e70.jpg"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "yamaha_tiles"

# 18 electronic component classes (junction/crossing are distilled deterministically + teacher)
ComponentClass = Literal[
    "res",
    "cap",
    "polcap",
    "ind",
    "transformer",
    "antenna",
    "diode",
    "zener",
    "npn",
    "pnp",
    "njf",
    "pjf",
    "nmos",
    "pmos",
    "opamp",
    "ic",
    "voltage",
    "gnd",
]


@dataclass(frozen=True)
class TileSpec:
    tile_id: str
    split: Literal["train", "val"]
    hard_negative: bool
    stage: str
    x: int
    y: int
    w: int
    h: int
    notes: str = ""

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


# ---------------------------------------------------------------------------
# 43 curated native-resolution tiles (35 train + 8 spatially-disjoint val)
# Tile dimensions: 940..1260 px (matching runtime adaptive tiler ~945..1243 px)
# Guaranteed ZERO pixel overlap between ANY train tile and ANY val tile!
# ---------------------------------------------------------------------------
YAMAHA_TILE_SPECS: List[TileSpec] = [
    # === TRAIN: Circuit tiles (28 tiles covering all receiver stages) ===
    TileSpec("tr_01_ant_balun_input", "train", False, "front_end", 620, 1840, 1120, 1120, "FM/AM input balun, L401, R301/R302, caps, chassis gnd combs"),
    TileSpec("tr_02_frontend_rf_fet", "train", False, "front_end", 1750, 1820, 1020, 1120, "PK101 Front End: TR1 2SK61 NJF, L1..L6, VC1..VC4, C1..C9, gnds"),
    TileSpec("tr_03_frontend_ic1_tr101", "train", False, "front_end_if", 2740, 1720, 1060, 1060, "Front End IC1 triangle, R7, CF101, TR101 2SC2240, VR101, caps, gnds"),
    TileSpec("tr_04_if_tr102_tr104_d104", "train", False, "if_amp", 3780, 1620, 850, 1080, "IF Amp TR102..TR104, D104/D105, CF102/CF103, R108..R117, caps, gnds"),
    TileSpec("tr_05_if_ic101_t101", "train", False, "if_amp", 4340, 1680, 960, 1100, "IF Amp IC101 uPC577H (7-pin SIP), T101, VR102, C114/C115/C139, gnds"),
    TileSpec("tr_06_disc_tr201_mpx_in", "train", False, "discriminator", 6450, 1860, 950, 1060, "Discriminator output & TR201 buffer, R201..R206, C201/C202, gnds"),
    TileSpec("tr_07_am_coils_t302_t303", "train", False, "am_if", 2060, 2760, 1140, 960, "AM IF transformers T302/T303, L302, C303..C307, gnds"),
    TileSpec("tr_08_am_ic301_la1240", "train", False, "am_if", 1960, 3520, 1200, 1120, "AM IC301 LA1240 (16-pin DIP), T301, R304..R310, C308..C322, gnds"),
    TileSpec("tr_09_if_muting_left", "train", False, "if_muting", 3700, 2800, 1200, 1120, "FM Muting TR106..TR108, D103 HZ6B zener, R128..R138, C129..C133, gnds"),
    TileSpec("tr_10_mpx_lpf_tr202_tr203", "train", False, "mpx", 8580, 1840, 1120, 1140, "MPX LPF T201/T202, TR202/TR203 buffers, R229..R238, C221..C232, gnds"),
    TileSpec("tr_11_mpx_lower_diodes", "train", False, "mpx", 7300, 3000, 1160, 1160, "MPX lower stage D201/D202, VR203/VR204, TR205, C203..C211, R214..R222"),
    TileSpec("tr_12_mpx_tr204_d204_d206", "train", False, "mpx", 8480, 3000, 1140, 1120, "MPX TR204, D204..D206 LEDs, R239..R244, gnds"),
    TileSpec("tr_13_tuning_meter_area", "train", False, "mpx_meter", 9680, 1760, 1080, 1080, "C219 polcap + TUNING METER + arrows (suppresses antenna FP)"),
    TileSpec("tr_14_equalizer_upper", "train", False, "equalizer", 920, 4860, 1080, 1020, "Phono Equalizer upper ch: TR401/TR403/TR405, RIAA R/C/polcap, gnds"),
    TileSpec("tr_15_tone_upper", "train", False, "tone_control", 4520, 4860, 1120, 1040, "Tone Control upper ch: TR501/TR503/TR505, VR501, R/C/polcap, gnds"),
    TileSpec("tr_16_filters_upper", "train", False, "filters", 5920, 4880, 1140, 1020, "Filters/Loudness upper: VR601/VR602, SW601, R601..R609, C601..C611, gnds"),
    TileSpec("tr_17_filters_lower", "train", False, "filters", 5780, 5800, 1040, 940, "Filters/Loudness lower: R602..R608, C602..C614, SW601-2, gnds"),
    TileSpec("tr_18_driver_upper_ic701_ic703", "train", False, "power_driver", 7420, 4780, 1260, 980, "Pre/Power Driver upper ch: IC701 IG02950 + IC703 IG02980 + VR701 + R/C/polcap"),
    TileSpec("tr_19_driver_ic701_close", "train", False, "power_driver", 7080, 4820, 980, 940, "Pre-Driver IC701 IG02950 + C703/C705/C707/C713/C715 + VR701"),
    TileSpec("tr_20_driver_ic703_close", "train", False, "power_driver", 7980, 4820, 960, 940, "Power Driver IC703 IG02980 + C717/C721/C723/C725/C727 + R717"),
    TileSpec("tr_21_driver_l701_out_upper", "train", False, "power_driver", 8700, 4820, 1080, 1040, "Output coil L701, R725/R727, C729/C731/C739, speaker SW701, gnds"),
    TileSpec("tr_22_driver_l702_out_lower", "train", False, "power_driver", 8700, 5880, 1080, 1120, "Output coil L702, R726..R732, C730..C737, headphone jacks, gnds"),
    TileSpec("tr_23_protect_circuit", "train", False, "protect", 6560, 6760, 1180, 960, "Protect Circuit: TR901..TR904, D901..D903, D805/D806 bridges, R/C/polcap"),
    TileSpec("tr_24_psu_d803_bridges_left", "train", False, "power_supply", 5940, 7320, 1060, 1160, "Power Supply bridges D805/D806, D803, C821, C806/C807, R817/R818"),
    TileSpec("tr_25_power_xfmr_ac", "train", False, "power_supply", 4820, 6960, 1100, 1240, "Main Power Transformer GA6240, F801, C801, AC switch"),
    TileSpec("tr_26_tuner_c_board_bottom", "train", False, "tuner_board", 3920, 8000, 1160, 1000, "Tuner C. Board (6): R437..R448 resistors and chassis gnd combs"),
    TileSpec("tr_27_lamp_d808_led", "train", False, "power_supply", 9200, 7320, 1160, 1160, "D808 SLP141B LED, R816, MAIN 4/4, lamp circuit (suppresses opamp FP)"),
    TileSpec("tr_28_textnote_wirebus", "train", False, "if_bus", 4300, 3960, 1160, 880, "TR105~110 text note box + parallel bus wires (suppresses false ic FP)"),
    TileSpec("tr_29_mpx_tr806_d809_zener", "train", False, "mpx_reg", 8200, 3540, 1160, 1060, "MPX regulator TR806 2SD669, D809 WZ130/HZ12C zener, C818..C820, R815, R242"),
    # === TRAIN: Hard-Negative non-circuit tiles (7 tiles, 100% empty YOLO labels) ===
    TileSpec("tr_hn_01_legend_semi_top", "train", True, "hard_neg_legend", 10980, 1080, 1280, 1200, "TRANSISTOR/DIODE CONNECTION 3D packages: 2SC1815, HZ6B, 1S1555"),
    TileSpec("tr_hn_02_legend_semi_mid", "train", True, "hard_neg_legend", 10980, 2360, 1280, 1200, "TRANSISTOR/DIODE CONNECTION 3D packages: 2SA1015, WZ130/HZ12C, 2SC2240, W06C"),
    TileSpec("tr_hn_03_legend_semi_bot1", "train", True, "hard_neg_legend", 10980, 4960, 1280, 1200, "TRANSISTOR/DIODE CONNECTION 3D packages: 2SD734, W03B, 2SA667, SLP141B"),
    TileSpec("tr_hn_04_legend_semi_bot2", "train", True, "hard_neg_legend", 10980, 6240, 1280, 1100, "3D packages 2SA999/2SB649 + WIRE COLOR ABBREVIATIONS arrows"),
    TileSpec("tr_hn_05_legend_wire_colors", "train", True, "hard_neg_legend", 11100, 7360, 1160, 1060, "Lower 2SB649 + WIRE COLOR ABBREVIATIONS black triangles (kills antenna FPs)"),
    TileSpec("tr_hn_06_table_fuse_cap", "train", True, "hard_neg_table", 2010, 6850, 1180, 1150, "Bottom-left FUSE / CAPACITOR ratings table"),
    TileSpec("tr_hn_07_table_res_legend", "train", True, "hard_neg_table", 660, 6860, 1080, 1120, "Bottom-left RESISTOR / CAPACITOR symbol legend table"),
    # === VAL: Spatially-disjoint held-out validation tiles (8 tiles) ===
    TileSpec("val_01_if_ic102_disc", "val", False, "if_amp", 5310, 1680, 1120, 1120, "IF Amp IC102 uPC577H (7-pin SIP) + Discriminator T102, D101/D102, L104, gnds"),
    TileSpec("val_02_mpx_ic201", "val", False, "mpx", 7420, 1840, 1140, 1140, "MPX IC201 IG02920/IG02921 (20-pin wide DIP) + VR201 + R/C/polcap + gnds"),
    TileSpec("val_03_driver_ic702_ic704", "val", False, "power_driver", 7420, 5770, 1260, 960, "Pre/Power Driver lower ch: IC702 IG02950 + IC704 IG02980 + VR702 + R/C/polcap"),
    TileSpec("val_04_equalizer_lower", "val", False, "equalizer", 920, 5890, 1080, 950, "Phono Equalizer lower ch: TR402/TR404/TR406, RIAA R/C/polcap, gnds"),
    TileSpec("val_05_tone_lower", "val", False, "tone_control", 4520, 5920, 1120, 1040, "Tone Control lower ch: TR502/TR504/TR506, VR502/VR503, R/C/polcap, gnds"),
    TileSpec("val_06_power_supply_reg", "val", False, "power_supply", 7020, 7740, 1160, 1160, "Power Supply regulators: TR801..TR805, D801/D802/D804/D807 HZ6C, C805..C816"),
    TileSpec("val_07_if_muting_right", "val", False, "if_muting", 4920, 2840, 1180, 1100, "FM Muting right: TR109..TR116 (NPN+PNP), R137..R150, VR103, colored rails, gnds"),
    TileSpec("val_08_hn_legend_semi", "val", True, "hard_neg_legend", 10980, 3680, 1280, 1200, "Held-out hard-negative 3D package legend: 2SD655, W06C, 2SD669, HZ6C"),
]


def verify_disjoint_splits(specs: Sequence[TileSpec], img_w: int = 13200, img_h: int = 10200) -> None:
    """Assert every tile is in-bounds and ZERO train tile overlaps ANY val tile."""
    trains = [s for s in specs if s.split == "train"]
    vals = [s for s in specs if s.split == "val"]
    seen_ids = set()
    for s in specs:
        assert s.tile_id not in seen_ids, f"Duplicate tile_id: {s.tile_id}"
        seen_ids.add(s.tile_id)
        x0, y0, x1, y1 = s.xyxy
        assert 0 <= x0 < x1 <= img_w and 0 <= y0 < y1 <= img_h, f"Out of bounds: {s}"
    for t in trains:
        tx0, ty0, tx1, ty1 = t.xyxy
        for v in vals:
            vx0, vy0, vx1, vy1 = v.xyxy
            ix = min(tx1, vx1) - max(tx0, vx0)
            iy = min(ty1, vy1) - max(ty0, vy0)
            if ix > 0 and iy > 0:
                raise AssertionError(
                    f"TRAIN/VAL OVERLAP ({ix}x{iy}px) between {t.tile_id} {t.xyxy} and {v.tile_id} {v.xyxy}!"
                )


def _ensure_ssl_certs() -> None:
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def _build_client(project: Optional[str] = None, location: str = "global", timeout_ms: int = 90_000):
    _ensure_ssl_certs()
    from google import genai
    from google.genai import types

    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    if gcp_project and not api_key:
        return genai.Client(enterprise=True, project=gcp_project, location=location, http_options=http_opts)
    if api_key:
        return genai.Client(api_key=api_key, http_options=http_opts)
    raise RuntimeError("Set GOOGLE_CLOUD_PROJECT (with ADC) or GEMINI_API_KEY to run Gemini annotation.")


# ---------------------------------------------------------------------------
# Structured Gemini schemas (using 0..1000 integer coordinates which match
# Gemini's native spatial grounding representation for crisp box precision!)
# ---------------------------------------------------------------------------
class YamahaObject(BaseModel):
    cls: ComponentClass = Field(description="Exact YOLO component class name.")
    ymin: int = Field(description="Tight bounding box top Y in [0..1000] (0=top edge, 1000=bottom edge).")
    xmin: int = Field(description="Tight bounding box left X in [0..1000] (0=left edge, 1000=right edge).")
    ymax: int = Field(description="Tight bounding box bottom Y in [0..1000].")
    xmax: int = Field(description="Tight bounding box right X in [0..1000].")
    refdes: Optional[str] = Field(default=None, description="Nearby reference designator if legible (e.g. R101, C126, TR101, IC101, D103, T102).")
    part_number: Optional[str] = Field(default=None, description="Semiconductor/IC part number if legible (e.g. uPC577H, IG02920, LA1240, IG02950, IG02980, 2SC1815, HZ6B).")


class YamahaPass1Annotation(BaseModel):
    summary: str = Field(description="One-sentence summary of the circuit stage shown in this tile.")
    objects: List[YamahaObject] = Field(
        description="Complete list of every visible electronic component symbol in this tile."
    )


class YamahaPass2Annotation(BaseModel):
    audit_summary: str = Field(description="Brief audit summary of what was added, removed, reclassified, or tightened compared to Pass 1.")
    added_count: int = Field(description="Number of missed components added in Pass 2.")
    removed_count: int = Field(description="Number of false-positive Pass 1 boxes removed in Pass 2.")
    reclassified_count: int = Field(description="Number of Pass 1 boxes whose class was corrected in Pass 2.")
    adjusted_count: int = Field(description="Number of Pass 1 boxes whose bbox coordinates were tightened/shifted in Pass 2.")
    objects: List[YamahaObject] = Field(
        description="Final verified and corrected complete list of every electronic component symbol in this tile."
    )


PASS1_PROMPT = """You are an expert electronics schematic annotator labeling a native-resolution tile from a 1977 Yamaha CR-620 stereo receiver service manual for YOLOv11n-pose object detection.

Coordinates: Return tight bounding boxes `[ymin, xmin, ymax, xmax]` as integers in `[0..1000]` where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right.

STRICT YAMAHA CR-620 CLASS RULES:
1. `gnd` (CRITICAL!): Yamaha draws chassis ground as a short horizontal bar with 4 short diagonal downward-left teeth (`⏚`) at the end of vertical wires. ALWAYS label EVERY 4-tooth chassis ground comb as `gnd`! NEVER label them as `antenna`! (Only use `antenna` if there is a classic upward Y-shaped RF aerial fork.)
2. `ic` (CRITICAL!): Rectangular integrated circuit packages — `IC101 uPC577H`, `IC102 uPC577H` (thin wide horizontal SIP rectangles!), `IC201 IG02920`/`IG02921` (20-pin wide horizontal DIP rectangle), `IC301 LA1240` (16-pin wide horizontal DIP rectangle). Draw ONE single tight box covering the exact black rectangle frame of the IC. NEVER split one IC into multiple boxes!
3. `opamp` (CRITICAL!): Large triangular amplifier/driver ICs — `IC701 IG02950`, `IC702 IG02950`, `IC703 IG02980`, `IC704 IG02980`, and `IC1` triangle in Front End. Draw ONE single tight box tightly framing the triangle body.
4. `polcap` vs `cap`:
   - `polcap`: Polarized electrolytic capacitor — in Yamaha's drafting style, ONE plate is a **filled/hatched dark rectangular block** and the other is a thin bar, usually with a `+` sign and rating like `1/50`, `4.7/63`, `33/16`, `47/16`, `100/6.3`, `470/50`, `10000/45`.
   - `cap`: Non-polarized capacitor — TWO thin parallel straight bars (`||` or `=`), or variable/trimmer capacitor with diagonal arrow (`TC101`, `VC1..VC4`).
5. `res`: Zig-zag resistors (`R...`) AND trimmer/variable potentiometers (`VR...` with wiper arrow). Tight box around the zig-zag symbol (do NOT include text labels!).
6. `ind` vs `transformer`:
   - `ind`: Single-winding coil / choke (`L...`, or single tapped coil inside a dashed tuning can like `T101`).
   - `transformer`: Two or more magnetically coupled coil windings side-by-side (`T102`, `T301`, `T302`, `T303`, `T201/T202`, main power transformer `GA6240`). Tight box covering the coupled windings.
7. `diode` vs `zener`:
   - `diode`: Triangle + straight cathode bar (`D101`, `D102`, `D104`, `D105`, `D201`, `D202`, `D801..D804`, `D901..D903`, LEDs `D204..D206`, `D808`, and each individual diode inside bridges `D805`/`D806`).
   - `zener`: Triangle + bent/winged Z-shaped cathode bar (`D103 HZ6B`, `D807 HZ6C/WZ061`, `D809 WZ130/HZ12C`).
8. `npn`, `pnp`, `njf`:
   - `npn`: Circled BJT with emitter arrow pointing OUTWARD (`2SC...`, `2SD...`).
   - `pnp`: Circled BJT with emitter arrow pointing INWARD (`2SA...`, `2SB...`).
   - `njf`: JFET / dual-gate FET (`TR1 2SK61`).
   - Tight box framing the circular transistor symbol.
9. DO NOT LABEL:
   - Tiny Yamaha part-type marker icons printed beside caps/resistors: concentric circles `◎`, bullseye dots `◉`, tiny solid/hollow triangles `△`/`▲`, tiny squares `□`/`☒`, slashed circles `⊘`.
   - Text callouts, red DC voltage numbers, RefDes labels, note boxes (`TR105~110...`), dashed shield cans, rotary switches (`SW...`), fuses (`F...`), ceramic filters (`CF...`), meters (`SIGNAL METER`, `TUNING METER`), jacks/connectors (`PJ...`, `JK...`), relays, lamps, wires, junction dots, or wire crossings.
   - Heavily clipped fragments at image borders (<50% of symbol visible).
   - If the tile has NO electronic components (e.g. only wires and text notes), return an empty `objects: []` list!

Be thorough: scan systematically top-to-bottom, left-to-right so you don't miss ANY `res`, `cap`, `polcap`, `gnd`, `npn`, `pnp`, `diode`, `zener`, `ind`, `transformer`, `ic`, or `opamp`. Return strictly valid JSON."""


PASS2_PROMPT_TEMPLATE = """You are auditing and refining Pass-1 object detection labels on a Yamaha CR-620 schematic tile.

You are given TWO images of the exact same tile:
- Image 1: Clean original schematic tile (unoccluded).
- Image 2: The same tile with Pass-1 bounding boxes overlaid and labeled `#idx class` (color-coded by class).

Pass-1 JSON annotations (coordinates `[ymin, xmin, ymax, xmax]` in `0..1000`):
```json
{pass1_json}
```

Perform a careful, thorough visual audit comparing Image 1 and Image 2:
1. **FIND MISSED COMPONENTS (ADD)**: Scan every quadrant of Image 1 carefully! Did Pass 1 miss ANY 4-tooth chassis ground combs (`gnd`), resistors (`res`), potentiometers (`res`), ceramic caps (`cap`), hatched electrolytic caps (`polcap`), diodes (`diode`), zeners (`zener`), transistors (`npn`/`pnp`/`njf`), coils (`ind`), transformers (`transformer`), rectangular ICs (`ic`), or triangular driver ICs (`opamp`)? Add every real visible component!
2. **FIX MISCLASSIFICATIONS (RECLASSIFY)**:
   - Any 4-tooth chassis ground comb (`⏚`) labeled `antenna` -> MUST be `gnd`!
   - Any hatched-block + `+` electrolytic capacitor labeled `cap` -> MUST be `polcap`! (And any plain 2-bar capacitor labeled `polcap` -> `cap`!)
   - Any bent-cathode zener (`D103`, `D807`, `D809`) labeled `diode` -> `zener`!
   - Check EVERY transistor arrow (`npn` arrow pointing OUT, `pnp` arrow pointing IN)!
   - Rectangular ICs (`IC101`, `IC102`, `IC201`, `IC301`) -> single unified `ic` box; triangular ICs (`IC701..704`, `IC1`) -> single unified `opamp` box!
   - Coupled multi-winding coils (`T102`, `T301`, `T302`, `T303`, power xfmr) -> `transformer`; single coils (`L...`, `T101` coil) -> `ind`!
3. **REMOVE FALSE POSITIVES (REMOVE)**:
   - Delete any box sitting on Yamaha legend markers (`◎`, `◉`, `△`, `▲`, `□`, `☒`, `⊘`), text labels, note boxes, dashed shield outlines, ceramic filters (`CF101..105`), rotary switches (`SW...`), fuses, meters, jacks, lamps, or empty wires/dots!
   - Delete duplicate overlapping boxes covering the same physical symbol!
4. **TIGHTEN / FIX SHIFTED BOXES (ADJUST)**:
   - Inspect every box in Image 2: if a box is offset from the drawn black symbol ink, cuts off part of the symbol, or includes excessive surrounding wire/text, adjust `[ymin, xmin, ymax, xmax]` so it tightly and accurately frames the symbol body!

Return the COMPLETE, final corrected list of all `objects` (not just the diff!) in strictly valid JSON matching the schema."""


# Color palette (BGR) for Pass-1 visual overlay sent to Pass-2 & QC renders
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "ic": (210, 0, 210),          # bright magenta
    "opamp": (180, 0, 255),       # vivid purple-pink
    "res": (220, 90, 0),          # strong blue
    "cap": (190, 150, 0),         # teal-cyan
    "polcap": (0, 130, 255),      # vivid orange
    "ind": (20, 100, 175),        # warm brown
    "transformer": (0, 75, 160),  # dark amber-brown
    "diode": (0, 0, 230),         # bright red
    "zener": (90, 0, 220),        # crimson
    "npn": (170, 30, 130),        # deep violet
    "pnp": (230, 60, 160),        # orchid purple
    "njf": (140, 60, 190),
    "pjf": (140, 60, 190),
    "nmos": (140, 60, 190),
    "pmos": (140, 60, 190),
    "gnd": (0, 175, 40),          # crisp green
    "antenna": (0, 210, 230),     # bright yellow
    "voltage": (40, 180, 180),
}


def render_annotation_overlay(
    bgr: np.ndarray,
    objects: Sequence[YamahaObject],
    show_indices: bool = True,
) -> np.ndarray:
    """Draw color-coded bounding boxes and compact class/index tags onto a copy of `bgr`."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    for idx, obj in enumerate(objects):
        x0 = max(0, min(w - 1, int(round(obj.xmin * w / 1000.0))))
        y0 = max(0, min(h - 1, int(round(obj.ymin * h / 1000.0))))
        x1 = max(0, min(w - 1, int(round(obj.xmax * w / 1000.0))))
        y1 = max(0, min(h - 1, int(round(obj.ymax * h / 1000.0))))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue
        col = CLASS_COLORS_BGR.get(obj.cls, (120, 120, 120))
        thick = 3 if obj.cls in ("ic", "opamp", "transformer") else 2
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, thick)
        tag = f"#{idx} {obj.cls}" if show_indices else f"{obj.cls}"
        if obj.cls in ("ic", "opamp") and obj.refdes:
            tag += f" {obj.refdes}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale = 0.44 if obj.cls not in ("ic", "opamp") else 0.58
        (tw, th), _ = cv2.getTextSize(tag, font, fscale, 1)
        ty = y0 - 4 if y0 - th - 6 >= 0 else min(h - 3, y1 + th + 4)
        tx = max(0, min(w - tw - 4, x0))
        # Subtle semi-opaque white pill behind text so labels stay crisp without hiding ink
        y_bg0 = max(0, ty - th - 2)
        y_bg1 = min(h, ty + 2)
        x_bg1 = min(w, tx + tw + 3)
        sub = vis[y_bg0:y_bg1, tx:x_bg1]
        if sub.size > 0:
            vis[y_bg0:y_bg1, tx:x_bg1] = (sub.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
        cv2.putText(vis, tag, (tx + 1, ty), font, fscale, col, 1, cv2.LINE_AA)
    return vis


def _encode_png_b64(img_or_path: np.ndarray | Path) -> str:
    if isinstance(img_or_path, Path):
        return base64.b64encode(img_or_path.read_bytes()).decode("ascii")
    ok, buf = cv2.imencode(".png", img_or_path)
    if not ok:
        raise RuntimeError("Failed to PNG-encode overlay image")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _call_gemini_json(
    client,
    model: str,
    inputs: List[dict],
    schema_cls,
    thinking_level: str = "medium",
    max_retries: int = 3,
):
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            inter = client.interactions.create(
                model=model,
                input=inputs,
                generation_config={"thinking_level": thinking_level},
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema_cls.model_json_schema(),
                },
                store=False,
            )
            return schema_cls.model_validate_json(inter.output_text)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(2.5 * attempt)
    assert last_exc is not None
    raise last_exc


def slice_all_tiles(
    src_path: Path = YAMAHA_SRC_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    specs: Sequence[TileSpec] = YAMAHA_TILE_SPECS,
    force: bool = False,
) -> Path:
    """Rotate Yamaha CR-620 90° CCW to upright 13200x10200, slice tiles, verify disjoint splits, save manifest & overview."""
    verify_disjoint_splits(specs)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    need_slice = force or any(not (img_dir / f"{s.tile_id}.png").is_file() for s in specs)
    up = None
    if need_slice or not (out_dir / "tile_layout_overview.jpg").is_file():
        raw = cv2.imread(str(src_path))
        if raw is None:
            raise FileNotFoundError(f"Could not read source schematic: {src_path}")
        up = cv2.rotate(raw, cv2.ROTATE_90_COUNTERCLOCKWISE)
        ih, iw = up.shape[:2]
        assert (iw, ih) == (13200, 10200), f"Unexpected upright size: {iw}x{ih}"
        verify_disjoint_splits(specs, img_w=iw, img_h=ih)

        for s in specs:
            p = img_dir / f"{s.tile_id}.png"
            if force or not p.is_file():
                crop = up[s.y : s.y + s.h, s.x : s.x + s.w]
                cv2.imwrite(str(p), crop)

        # Render full-sheet tile layout overview for visual audit
        scale = 0.25
        ov = cv2.resize(up, (int(iw * scale), int(ih * scale)), interpolation=cv2.INTER_AREA)
        for s in specs:
            x0, y0, x1, y1 = [int(v * scale) for v in s.xyxy]
            if s.split == "val":
                col = (0, 140, 255) if s.hard_negative else (0, 0, 235)
                th = 3
            else:
                col = (230, 120, 0) if s.hard_negative else (0, 175, 40)
                th = 2
            cv2.rectangle(ov, (x0, y0), (x1, y1), col, th)
            cv2.putText(ov, s.tile_id, (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / "tile_layout_overview.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])

    manifest = {
        "source_schematic": str(src_path.relative_to(REPO_ROOT)),
        "upright_size": [13200, 10200],
        "rotation_applied": "cv2.ROTATE_90_COUNTERCLOCKWISE",
        "total_tiles": len(specs),
        "train_tiles": sum(1 for s in specs if s.split == "train"),
        "val_tiles": sum(1 for s in specs if s.split == "val"),
        "train_circuit_tiles": sum(1 for s in specs if s.split == "train" and not s.hard_negative),
        "train_hard_negative_tiles": sum(1 for s in specs if s.split == "train" and s.hard_negative),
        "val_circuit_tiles": sum(1 for s in specs if s.split == "val" and not s.hard_negative),
        "val_hard_negative_tiles": sum(1 for s in specs if s.split == "val" and s.hard_negative),
        "train_val_overlap_verified_zero": True,
        "tiles": [
            {
                **asdict(s),
                "image_path": f"images/{s.tile_id}.png",
                "annotation_path": None if s.hard_negative else f"annotations/{s.tile_id}.json",
                "label_path": f"labels_distilled/{s.tile_id}.txt",
            }
            for s in specs
        ],
    }
    m_path = out_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return m_path


def annotate_one_tile(
    spec: TileSpec,
    out_dir: Path,
    model: str = "gemini-4-neon",
    project: Optional[str] = None,
    run_pass2: bool = True,
    force_pass1: bool = False,
    force_pass2: bool = False,
) -> dict:
    """Run Pass 1 -> visual overlay -> Pass 2 self-verification for one circuit tile."""
    if spec.hard_negative:
        return {"tile_id": spec.tile_id, "hard_negative": True, "skipped": True}

    img_path = out_dir / "images" / f"{spec.tile_id}.png"
    p1_dir = out_dir / "annotations_pass1"
    ov_dir = out_dir / "pass1_overlays"
    p2_dir = out_dir / "annotations"
    p2_ov_dir = out_dir / "pass2_overlays"
    for d in (p1_dir, ov_dir, p2_dir, p2_ov_dir):
        d.mkdir(parents=True, exist_ok=True)

    p1_path = p1_dir / f"{spec.tile_id}.json"
    p1_ov_path = ov_dir / f"{spec.tile_id}.png"
    p2_path = p2_dir / f"{spec.tile_id}.json"
    p2_ov_path = p2_ov_dir / f"{spec.tile_id}.png"

    client = _build_client(project=project)
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise FileNotFoundError(f"Missing sliced tile image: {img_path}")
    b64_orig = _encode_png_b64(img_path)

    # --- Pass 1 ---
    t0 = time.time()
    if force_pass1 or not p1_path.is_file():
        prompt1 = PASS1_PROMPT + f"\n\nTile context: stage={spec.stage} ({spec.notes})."
        p1_anno: YamahaPass1Annotation = _call_gemini_json(
            client=client,
            model=model,
            inputs=[
                {"type": "text", "text": prompt1},
                {"type": "image", "data": b64_orig, "mime_type": "image/png"},
            ],
            schema_cls=YamahaPass1Annotation,
            thinking_level="medium",
        )
        p1_path.write_text(p1_anno.model_dump_json(indent=2), encoding="utf-8")
        p1_sec = time.time() - t0
    else:
        p1_anno = YamahaPass1Annotation.model_validate_json(p1_path.read_text(encoding="utf-8"))
        p1_sec = 0.0

    # Render Pass-1 color-coded overlay
    ov1 = render_annotation_overlay(bgr, p1_anno.objects, show_indices=True)
    cv2.imwrite(str(p1_ov_path), ov1)

    if not run_pass2:
        return {
            "tile_id": spec.tile_id,
            "split": spec.split,
            "pass1_count": len(p1_anno.objects),
            "pass1_s": round(p1_sec, 1),
        }

    # --- Pass 2: Visual Self-Verification & Refinement ---
    t1 = time.time()
    if force_pass2 or not p2_path.is_file():
        compact_p1 = [
            {
                "idx": i,
                "cls": o.cls,
                "ymin": o.ymin,
                "xmin": o.xmin,
                "ymax": o.ymax,
                "xmax": o.xmax,
                **({"refdes": o.refdes} if o.refdes else {}),
                **({"part_number": o.part_number} if o.part_number else {}),
            }
            for i, o in enumerate(p1_anno.objects)
        ]
        prompt2 = PASS2_PROMPT_TEMPLATE.format(pass1_json=json.dumps(compact_p1, separators=(",", ":")))
        prompt2 += f"\n\nTile context: stage={spec.stage} ({spec.notes})."
        b64_ov1 = _encode_png_b64(ov1)
        p2_anno: Optional[YamahaPass2Annotation] = None
        for p2_try in range(2):
            cand: YamahaPass2Annotation = _call_gemini_json(
                client=client,
                model=model,
                inputs=[
                    {"type": "text", "text": prompt2},
                    {"type": "image", "data": b64_orig, "mime_type": "image/png"},
                    {"type": "image", "data": b64_ov1, "mime_type": "image/png"},
                ],
                schema_cls=YamahaPass2Annotation,
                thinking_level="medium",
            )
            # Guard against accidental Pass-2 output truncation (dropping >35% of Pass-1 objects without reporting removals)
            drop = len(p1_anno.objects) - len(cand.objects)
            if len(p1_anno.objects) >= 10 and drop > max(4, int(0.35 * len(p1_anno.objects))) and cand.removed_count < drop // 2:
                if p2_try == 0:
                    continue
            p2_anno = cand
            break
        assert p2_anno is not None
        p2_path.write_text(p2_anno.model_dump_json(indent=2), encoding="utf-8")
        p2_sec = time.time() - t1
    else:
        p2_anno = YamahaPass2Annotation.model_validate_json(p2_path.read_text(encoding="utf-8"))
        p2_sec = 0.0

    ov2 = render_annotation_overlay(bgr, p2_anno.objects, show_indices=False)
    cv2.imwrite(str(p2_ov_path), ov2)

    p1_cls = Counter(o.cls for o in p1_anno.objects)
    p2_cls = Counter(o.cls for o in p2_anno.objects)
    return {
        "tile_id": spec.tile_id,
        "split": spec.split,
        "stage": spec.stage,
        "pass1_count": len(p1_anno.objects),
        "pass2_count": len(p2_anno.objects),
        "added": p2_anno.added_count,
        "removed": p2_anno.removed_count,
        "reclassified": p2_anno.reclassified_count,
        "adjusted": p2_anno.adjusted_count,
        "pass1_classes": dict(p1_cls),
        "pass2_classes": dict(p2_cls),
        "audit_summary": p2_anno.audit_summary,
        "pass1_s": round(p1_sec, 1),
        "pass2_s": round(p2_sec, 1),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Slice Yamaha CR-620 tiles and run iterative 2-pass Gemini annotation.")
    ap.add_argument("--src", default=str(YAMAHA_SRC_PATH))
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--slice-only", action="store_true", help="Only slice tiles and generate manifest + layout overview.")
    ap.add_argument("--tiles", nargs="*", help="Optional subset of tile_ids to annotate.")
    ap.add_argument("--no-pass2", action="store_true", help="Run Pass 1 only.")
    ap.add_argument("--force-slice", action="store_true")
    ap.add_argument("--force-pass1", action="store_true")
    ap.add_argument("--force-pass2", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    m_path = slice_all_tiles(Path(args.src), out_dir, YAMAHA_TILE_SPECS, force=args.force_slice)
    print(f"Sliced {len(YAMAHA_TILE_SPECS)} tiles & saved manifest: {m_path}")

    if args.slice_only:
        return

    selected = [s for s in YAMAHA_TILE_SPECS if not s.hard_negative]
    if args.tiles:
        wanted = set(args.tiles)
        selected = [s for s in selected if s.tile_id in wanted]
        if not selected:
            raise SystemExit(f"No matching circuit tiles for: {args.tiles}")

    print(f"Annotating {len(selected)} circuit tiles with {args.model} (workers={args.workers}, pass2={not args.no_pass2})...")
    results: List[dict] = []

    def _job(spec: TileSpec) -> dict:
        try:
            res = annotate_one_tile(
                spec=spec,
                out_dir=out_dir,
                model=args.model,
                project=args.project,
                run_pass2=not args.no_pass2,
                force_pass1=args.force_pass1,
                force_pass2=args.force_pass2,
            )
            p2c = res.get("pass2_count", "-")
            print(
                f"  [OK] {spec.tile_id:32s} p1={res['pass1_count']:2d} -> p2={p2c} "
                f"(+{res.get('added', 0)} -{res.get('removed', 0)} ~cls={res.get('reclassified', 0)} ~box={res.get('adjusted', 0)}) "
                f"[{res['pass1_s']}s / {res.get('pass2_s', 0)}s]",
                flush=True,
            )
            return res
        except Exception as exc:
            print(f"  [ERR] {spec.tile_id}: {type(exc).__name__}: {exc}", flush=True)
            return {"tile_id": spec.tile_id, "error": f"{type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, len(selected)))) as pool:
        futs = [pool.submit(_job, s) for s in selected]
        for fut in as_completed(futs):
            results.append(fut.result())

    results.sort(key=lambda r: r["tile_id"])
    ok_res = [r for r in results if "error" not in r]
    err_res = [r for r in results if "error" in r]

    # Aggregate Pass-1 -> Pass-2 refinement summary when running full batch
    tot_p1 = sum(r.get("pass1_count", 0) for r in ok_res)
    tot_p2 = sum(r.get("pass2_count", 0) for r in ok_res)
    tot_add = sum(r.get("added", 0) for r in ok_res)
    tot_rem = sum(r.get("removed", 0) for r in ok_res)
    tot_recls = sum(r.get("reclassified", 0) for r in ok_res)
    tot_adj = sum(r.get("adjusted", 0) for r in ok_res)
    p1_cls_tot: Counter = Counter()
    p2_cls_tot: Counter = Counter()
    for r in ok_res:
        p1_cls_tot.update(r.get("pass1_classes", {}))
        p2_cls_tot.update(r.get("pass2_classes", {}))

    summary = {
        "model": args.model,
        "tiles_requested": len(selected),
        "tiles_ok": len(ok_res),
        "tiles_err": len(err_res),
        "pass1_total_objects": tot_p1,
        "pass2_total_objects": tot_p2,
        "pass2_added_reported": tot_add,
        "pass2_removed_reported": tot_rem,
        "pass2_reclassified_reported": tot_recls,
        "pass2_adjusted_reported": tot_adj,
        "pass1_class_counts": dict(p1_cls_tot.most_common()),
        "pass2_class_counts": dict(p2_cls_tot.most_common()),
        "per_tile": results,
    }
    if not args.tiles:
        (out_dir / "refinement_stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nSummary: {len(ok_res)}/{len(selected)} ok, {len(err_res)} err | "
        f"Pass1={tot_p1} -> Pass2={tot_p2} (+{tot_add} -{tot_rem} recls={tot_recls} adj={tot_adj})"
    )
    print("Pass-2 class counts:", dict(p2_cls_tot.most_common()))


if __name__ == "__main__":
    main()
