#!/usr/bin/env python3
"""
Generate a high-precision, exhaustive REAL-SCHEMATIC OCR dataset using the live Gemini API
(`gemini-4-neon` via Vertex AI ADC, `project="vofitserov-retroschem-test"`).

Covers EVERY readable text element written BOTH horizontally and vertically across
all 3 vintage service manuals (Pioneer SX-550, Yamaha CR-620, Toshiba SA-725) plus
2 multi-pin DIP IC schematic tiles:
  - Component RefDes (including lowered vintage subscripts like R57, C107, Q16, VR1b)
  - Nominal values (100K, 4.7M, 10/25, 47/6.3, 0.01, 56P, 18μH, 2.2K)
  - Semiconductor & IC part numbers (2SC1312, HA1137, TA7136P, uPC577H, LA1240, WZ-140)
  - ALL numbers: IC pin numbers (1..24), switch/terminal pin numbers, bare ohm/cap values (47, 100, 470, 560)
  - Voltages & currents (12.4V, -30V, +12V, 5.6V, 150mV)
  - Single letters & net labels (B, E, C, L, R, +B, -B, GND, IN, OUT, T.P., S.MET, MUT)
  - BOTH orientations: H (horizontal), V (vertical bottom-to-top, 90° CW to read), V_DOWN (top-to-bottom, 90° CCW)

Pipeline:
  1. Strict Zero-Leakage verification against `training/golden_eval/manifest.json`
     (checks excluded IDs, SHA-256 hashes, AND 0px parent-sheet rect overlap).
  2. Pass 1: Exhaustive full-tile Gemini structured extraction (Pydantic JSON).
  3. Visual Overlay Render + Pass 2: Dual-image (raw + numbered Pass-1 overlay) self-audit
     finding every left-behind number, pin number, single letter, vertical label, and subscript,
     fixing misread digits/shifted boxes, and pruning false positives.
  4. Safe ±6px connected-component ink-tightening pixel snap (never expands onto wires or clips strokes).
  5. Export:
     - `training/gemini_ocr_dataset/manifest.json`
     - `training/gemini_ocr_dataset/tiles/<tile_id>.json`
     - `training/gemini_ocr_dataset/crops/<split>/<tile_id>_<idx:03d>.png` (upright grayscale crops)
     - `training/gemini_ocr_dataset/crops_train.jsonl` & `crops_val.jsonl`
     - `training/gemini_ocr_dataset/overlays/<tile_id>_audit.png`
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.generate_yamaha_tiles import _build_client

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "gemini_ocr_dataset"
GOLDEN_MANIFEST_PATH = REPO_ROOT / "training" / "golden_eval" / "manifest.json"
MULTI_BRAND_MANIFEST_PATH = REPO_ROOT / "training" / "multi_brand_tiles" / "manifest.json"
GEMINI_IC_MANIFEST_PATH = REPO_ROOT / "training" / "gemini_ic_tiles" / "manifest.json"

DEFAULT_PROJECT = "vofitserov-retroschem-test"
DEFAULT_MODEL = "gemini-4-neon"

Orientation = Literal["H", "V", "V_DOWN"]
TextCategory = Literal[
    "refdes",
    "value",
    "part_number",
    "pin_number",
    "voltage",
    "net_label",
    "number",
    "prose",
    "other",
]

# ---------------------------------------------------------------------------
# Curated 36-tile Base Dataset Selection (26 train + 10 frozen held-out val)
# ---------------------------------------------------------------------------
TRAIN_MULTI_BRAND_IDS: List[str] = [
    # Pioneer SX-550 (9 real dense tiles: subscripts, vertical R/C, DIP pins, switch circles, voltages)
    "pioneer_tr_h02_ha1137_center",
    "pioneer_tr_h05_ha1156_center",
    "pioneer_tr_h07_rf_osc_2sc461",
    "pioneer_tr_h10_pwr_upper_r",
    "pioneer_tr_h11_tone_vol_top",
    "pioneer_tr_h12_tone_vol_bot",
    "pioneer_tr_h13_psu_xfmr_rect",
    "pioneer_tr_ov_02",
    "pioneer_tr_ov_07",
    # Yamaha CR-620 (8 real dense tiles: clean vertical labels, SIP/DIP ICs, red voltages, bare numbers)
    "yamaha_tr_02_frontend_rf_fet",
    "yamaha_tr_05_if_ic101_t101",
    "yamaha_tr_08_am_ic301_la1240",
    "yamaha_tr_09_if_muting_left",
    "yamaha_tr_14_equalizer_upper",
    "yamaha_tr_15_tone_upper",
    "yamaha_tr_18_driver_upper_ic701_ic703",
    "yamaha_tr_23_protect_circuit",
    # Toshiba SA-725 (7 real dense tiles: circled pins 1..18, red boxed voltages, pink ICs, vertical/horiz text)
    "toshiba_tr_h02_if_ha11211_center",
    "toshiba_tr_h05_tone_rc4558_center",
    "toshiba_tr_h08_pwr_stk463_l_mid",
    "toshiba_tr_h10_frontend_2sc535",
    "toshiba_tr_h12_fm_if_q101",
    "toshiba_tr_h14_am_if_q102",
    "toshiba_tr_h17_psu_bridge_low",
]

TRAIN_GEMINI_IC_IDS: List[str] = [
    # 2 dense multi-pin DIP IC tiles (16-pin & 18-pin numbers, voltages, net labels)
    "gem_ic_01_dip16_fm_if",
    "gem_ic_04_dip18_dolby_nr",
]

# ---------------------------------------------------------------------------
# Curated +42 NEW Zero-Leakage Expansion Train Tiles (32 dense circuit + 10 prose/legend)
# Strictly disjoint from golden_eval (47 IDs, 34 SHAs, 28 rects) & all 10 frozen val tiles.
# ---------------------------------------------------------------------------
EXPAND_TRAIN_CIRCUIT_IDS: List[str] = [
    # Pioneer SX-550 (12 dense circuit tiles: lowered subscripts, vertical 2-char C1/C2/R*, switch pins, values)
    "pioneer_tr_h01_ha1137_left",
    "pioneer_tr_h03_ha1137_right",
    "pioneer_tr_h04_ha1156_left",
    "pioneer_tr_h06_ha1156_right",
    "pioneer_tr_ov_01",
    "pioneer_tr_ov_03",
    "pioneer_tr_ov_04",
    "pioneer_tr_ov_08",
    "pioneer_tr_ov_10",
    "pioneer_tr_ov_11",
    "pioneer_tr_ov_14",
    "pioneer_tr_ov_17",
    # Yamaha CR-620 (12 dense circuit tiles: vertical RefDes/values, bare ohm numbers, ICs, voltages, part numbers)
    "yamaha_tr_01_ant_balun_input",
    "yamaha_tr_03_frontend_ic1_tr101",
    "yamaha_tr_04_if_tr102_tr104_d104",
    "yamaha_tr_06_disc_tr201_mpx_in",
    "yamaha_tr_07_am_coils_t302_t303",
    "yamaha_tr_10_mpx_lpf_tr202_tr203",
    "yamaha_tr_11_mpx_lower_diodes",
    "yamaha_tr_16_filters_upper",
    "yamaha_tr_21_driver_l701_out_upper",
    "yamaha_tr_22_driver_l702_out_lower",
    "yamaha_tr_24_psu_d803_bridges_left",
    "yamaha_tr_29_mpx_tr806_d809_zener",
    # Toshiba SA-725 (8 dense circuit tiles: circled pins, red boxed voltages, pink ICs, tight RefDes/values)
    "toshiba_tr_h04_tone_rc4558_upper",
    "toshiba_tr_h06_tone_rc4558_lower",
    "toshiba_tr_h11_frontend_2sc461",
    "toshiba_tr_h13_if_t101_top",
    "toshiba_tr_h15_am_t103_left",
    "toshiba_tr_h16_mpx_diodes",
    "toshiba_tr_h18_psu_t901_ac",
    "toshiba_tr_ov_09",
]

EXPAND_TRAIN_PROSE_IDS: List[str] = [
    # Pioneer SX-550 (3 non-circuit tiles: title banner, notes prose block, speaker/headphone jack legend)
    "pioneer_tr_hn01_title_banner",
    "pioneer_tr_hn02_notes_res_cap",
    "pioneer_tr_hn06_sp_jacks_r",
    # Yamaha CR-620 (4 non-circuit tiles: semi legend, wire color legend, fuse/area table, resistor/cap symbol table)
    "yamaha_tr_hn_01_legend_semi_top",
    "yamaha_tr_hn_04_legend_semi_bot2",
    "yamaha_tr_hn_06_table_fuse_cap",
    "yamaha_tr_hn_07_table_res_legend",
    # Toshiba SA-725 (3 non-circuit tiles: 3D TO-92 package drawings, schematic title banner, switch position table)
    "toshiba_tr_hn01_pkg_bjts",
    "toshiba_tr_hn03_title_banner",
    "toshiba_tr_hn04_switch_table",
]

VAL_GOLDEN_IDS: List[str] = [
    # Pioneer SX-550 (4 held-out golden tiles)
    "tile_01_mic_preamp",
    "tile_08_af_muting",
    "tile_09_phono_eq_rch",
    "tile_12_psu_reg",
    # Yamaha CR-620 (3 held-out golden tiles)
    "yamaha_val_01_if_ic102_disc",
    "yamaha_val_03_driver_ic702_ic704",
    "yamaha_val_06_power_supply_reg",
    # Toshiba SA-725 (3 held-out golden tiles)
    "toshiba_val_01_mpx_upc1161",
    "toshiba_val_05_if_t104_diodes",
    "toshiba_val_06_psu_reg",
]


@dataclass(frozen=True)
class OCRTileSpec:
    tile_id: str
    split: Literal["train", "val"]
    brand: str
    stage: str
    image_path: str  # repo-relative path
    notes: str = ""
    parent_bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h) on parent sheet
    is_non_circuit: bool = False


# ---------------------------------------------------------------------------
# Pydantic Structured Output Schemas (0..1000 native Gemini coordinates)
# ---------------------------------------------------------------------------
class OCRTextItem(BaseModel):
    text: str = Field(
        description=(
            "Exact readable text token transcribed in normal inline characters "
            "(transcribe lowered subscripts as normal digits/letters, e.g. 'R57' NOT 'R₅₇' or 'RsT')."
        )
    )
    ymin: int = Field(description="Tight bounding box top Y in [0..1000] (0=top, 1000=bottom).")
    xmin: int = Field(description="Tight bounding box left X in [0..1000] (0=left, 1000=right).")
    ymax: int = Field(description="Tight bounding box bottom Y in [0..1000].")
    xmax: int = Field(description="Tight bounding box right X in [0..1000].")
    orientation: Orientation = Field(
        description=(
            "'H' for horizontal left-to-right; 'V' for vertical reading bottom-to-top "
            "(rotate 90° clockwise to read upright); 'V_DOWN' for vertical reading top-to-bottom "
            "(rotate 90° counter-clockwise to read upright)."
        )
    )
    category: TextCategory = Field(
        description=(
            "Semantic category: refdes, value, part_number, pin_number, voltage, net_label, "
            "number, prose (title banners, notes, legends, table headers/cells), or other."
        )
    )
    has_subscript: bool = Field(
        default=False,
        description="True iff the printed label visibly uses lowered/smaller subscript characters (e.g. Pioneer R₅₇, C₁₀₇, Q₄, VR₁b).",
    )


class OCRPass1Response(BaseModel):
    tile_summary: str = Field(description="Brief 1-sentence summary of the schematic tile and its text density.")
    items: List[OCRTextItem] = Field(
        description="Exhaustive list of EVERY readable text token anywhere in this tile."
    )


class OCRTextUpdate(BaseModel):
    idx: int = Field(description="0-based index from the Pass-1 list to update/correct.")
    text: str = Field(description="Corrected exact text transcription.")
    ymin: int = Field(description="Corrected tight top Y in [0..1000].")
    xmin: int = Field(description="Corrected tight left X in [0..1000].")
    ymax: int = Field(description="Corrected tight bottom Y in [0..1000].")
    xmax: int = Field(description="Corrected tight right X in [0..1000].")
    orientation: Orientation = Field(description="Corrected orientation: 'H', 'V', or 'V_DOWN'.")
    category: TextCategory = Field(description="Corrected semantic category.")
    has_subscript: bool = Field(default=False, description="Corrected has_subscript flag.")


class OCRPass2AuditResponse(BaseModel):
    audit_summary: str = Field(
        description="Brief summary of missed tokens added, misreads/boxes fixed, and false positives removed."
    )
    add: List[OCRTextItem] = Field(
        default_factory=list,
        description="ALL readable text tokens missed in Pass 1 (not covered by a colored box in Image 2).",
    )
    update: List[OCRTextUpdate] = Field(
        default_factory=list,
        description="Pass-1 items (#idx) whose text, bbox, orientation, category, or has_subscript needs fixing.",
    )
    remove_indices: List[int] = Field(
        default_factory=list,
        description="Pass-1 indices (#idx) that are false positives (no text, cap '+' mark, symbol/icon) or exact duplicates.",
    )


# ---------------------------------------------------------------------------
# Brand-Specific Guidance + Exhaustive Pass 1 & Pass 2 Prompts
# ---------------------------------------------------------------------------
BRAND_HINTS: Dict[str, str] = {
    "pioneer": (
        "Pioneer SX-550 drafting style: Component RefDes almost always use LOWERED SUBSCRIPTS "
        "(e.g. R₅₇ -> 'R57', C₁₀₇ -> 'C107', Q₄ -> 'Q4', VR₁b -> 'VR1b', T₅ -> 'T5', L₃ -> 'L3', D₇ -> 'D7', S₃ -> 'S3') — "
        "set has_subscript=true on those and transcribe subscripts as normal digits/letters! Watch for vertical bottom-to-top "
        "labels next to vertical resistors/capacitors, IC pin numbers (1..16) inside IC rectangles, circled rotary-switch pin "
        "numbers (1..12), bold DC voltage readings (1.9V, 5.6V, 12.8V), terminal numbers (25, 26, 30, 8, 5), and single letters (B, E, C, L, R)."
    ),
    "yamaha": (
        "Yamaha CR-620 drafting style: Clean sans-serif horizontal AND vertical bottom-to-top labels "
        "(e.g. TR101, IC301, LA1240, uPC577H, IG02950, R304, C308, 470/6.3, 0.01, (K)0.01, bare ohm values like 100, 470, 560). "
        "Pin numbers (1..20) sit just outside IC borders. Red numbers/voltages may appear next to pins/rails. "
        "IGNORE small concentric-circle/bullseye/triangle component-type icons (◎, ◉, △, ▲, □) and standalone electrolytic '+' polarity signs."
    ),
    "toshiba": (
        "Toshiba SA-725 drafting style: Pink shaded ICs with CIRCLED pin numbers around the perimeter "
        "(every single circled number 1..18 MUST be labeled as its own individual 'pin_number' box tightly framing the digit(s)!), "
        "RED BOXED voltage callouts (e.g. [5.6V], [12V], [5.4V] -> transcribe the text inside like '5.6V', '12V', tight box around the text), "
        "clean RefDes (Q103, R109, C111, L102, D902), values (5.6K, 10/16, 18μH, 0.047, 330P), and part numbers (HA11211, uPC1161, RC4558P-L, STK-463, 1S1885, 02Z15A). "
        "IGNORE standalone electrolytic '+' polarity signs and severely cut-off unreadable half-digits on the outer tile border."
    ),
    "gemini_ic": (
        "Clean DIP IC schematic tile: Label EVERY single pin number (1..18) individually as 'pin_number', "
        "every IC RefDes/part number (IC1, IC3, LA1235, NE645B), every voltage (+12V, -12V, 1.9V, 5.6V, 12.4V), "
        "every net label (GND, PLAY, IN, REC, OUT, BIAS, N.F.), and every R/C RefDes. Ignore standalone cap '+' polarity signs."
    ),
}

PROSE_TILE_HINT = (
    "\nNON-CIRCUIT / PROSE / LEGEND / TABLE TILE INSTRUCTIONS:\n"
    "- This tile comes from a title banner, schematic notes block, ratings/switch table, 3D package legend, or connector legend.\n"
    "- Label EVERY readable word or compact 1-2 word phrase cleanly with tight boxes — NEVER merge an entire sentence, table row, or multi-line paragraph into one giant box!\n"
    "- Tag all title-banner words, schematic notes words, table headers/descriptions, switch descriptions, wire-color words, and legend headings (e.g. 'SCHEMATIC', 'DIAGRAM', 'RESISTORS', 'TOLERANCE', 'CARBON', 'MYLAR', 'CAPACITOR', 'FUSE', 'AREA', 'GENERAL', 'AUSTRALIAN', 'TRANSISTOR', 'CONNECTION', 'Anode', 'Cathode', 'WIRE', 'COLOR', 'Black', 'Brown', 'Position', 'Muting', 'Switch', 'HEADPHONES', 'SPEAKER') as `category=\"prose\"`.\n"
    "- Keep explicit electronics tokens inside legends/tables/connectors in their semantic electronics categories where unambiguous (e.g. `2SC941`, `2SC1815`, `HZ6B`, `1S1555` -> `part_number`; `S101`, `F801`, `TR804`, `D103`, `R44` -> `refdes`; `250V`, `14V`, `150mV` -> `voltage`; `1/4W`, `4A`, `1.5A`, `0.022`, `150(2W)` -> `value`; `E`, `C`, `B`, `L`, `R` -> `net_label`; circled switch digits `1`..`12` -> `pin_number`), and tag all surrounding English prose/headers/labels as `category=\"prose\"`.\n"
    "- IGNORE pure graphic legend icons (triangles, squares, concentric circles, stars, arrowheads, dotted leader lines '-----', 3D package outlines, border lines)."
)

PASS1_PROMPT_TEMPLATE = """You are an ultra-thorough electronics schematic OCR annotator extracting EVERY SINGLE readable text token from a high-resolution vintage circuit schematic tile.

CRITICAL GOAL — ZERO LEFT-BEHIND TEXT OR NUMBERS:
Scan systematically across ALL quadrants (top-to-bottom, left-to-right) and extract EVERY single readable text token written BOTH horizontally AND vertically — DO NOT skip ANY number, single digit, pin number, voltage, single letter, lowered subscript, or title/note/table word!

WHAT YOU MUST EXTRACT (every instance!):
1. `refdes`: Component RefDes including compact 2-char square lowered vintage subscripts (`R1`..`R99`, `R57`, `R121`, `C1`..`C99`, `C107`, `Q1`..`Q16`, `D1`..`D14`, `TR101`, `VR1`, `VR1b`, `VR2b`, `VC2`, `TC3`, `IC102`, `L1`, `T1`, `S3`, `CF101`, `Z101`, `F901`). ALWAYS include the exact leading prefix letter(s) (`R/C/Q/D/L/T/S/F/VR/IC/TR`) AND the lowered subscript digit(s) together in ONE tight box; transcribe lowered subscripts as normal inline ASCII digits/letters (`R57`, `C1`, `C2`, `Q7`, NOT `R₅₇`, NOT `RsT`!) and set `has_subscript=true`.
2. `value`: Nominal values with exact trailing unit letters, decimals, or voltage slashes (`39P`, `470P`, `560P`, `1500P`, `9100P`, `100K`, `2.2K`, `5.1K`, `910K`, `4.7M`, `10/25`, `4.7/35`, `0.47/35`, `100/25`, `47/6.3`, `0.01`, `0.022`, `0.047`, `5P0.47`, `18μH`, `2.2μH`, `(K)0.01`, `1/4W`, `1/2W`, `2W`). NEVER drop trailing unit letters (`P`, `K`, `M`, `V`, `W`, `μH`, `Ω`) or decimal points!
3. `part_number`: Semiconductor/IC/transformer/diode part numbers (`2SC1312`, `2SC941`, `2SA725`, `2SA733`, `2SK61`, `HA1137`, `HA1156W-P`, `HA11211`, `TA7136P`, `LA1240`, `uPC577H`, `uPC1161`, `IG02950`, `IG02980`, `RC4558P-L`, `STK-463`, `1S2473`, `1S1555`, `1S1885`, `STV3H`, `W06A`, `WZ-140`, `HZ6B`, `02Z15A`, `M4C-41`, `GE10023`).
4. `pin_number`: EVERY individual IC pin number (`1`..`24`), circled IC/switch pin number (`1`..`18`), and terminal/connector pin number (`1`, `2`, `5`, `8`, `15`, `24`, `25`, `26`, `30`). NEVER merge multiple pin numbers into one box — each pin number MUST get its own tight box!
5. `voltage`: EVERY voltage/current reading WITH ITS EXACT LEADING SIGN (`-19.2V`, `-19V`, `-30V`, `-12V`, `+28V`, `+12V`, `1.9V`, `5.6V`, `6.3V`, `11.2V`, `12.4V`, `13.4V`, `0.6V`, `0V`, `150mV`, `50mA`). NEVER drop leading `-` or `+` signs or trailing `V`/`mV`/`mA`!
6. `net_label`: Standalone single letters and signal/rail/terminal labels (`B`, `E`, `C`, `G`, `D`, `S`, `L`, `R`, `+B`, `-B`, `GND`, `IN`, `OUT`, `AM`, `FM`, `T.P.`, `S.MET`, `MUT`, `REC`, `PB`, `DIN`, `PLAY`, `BIAS`, `MONO`, `STEREO`).
7. `number`: Standalone bare numbers that are NOT IC/switch/terminal pins — especially bare unitless resistor/cap numbers (`47`, `100`, `150`, `220`, `330`, `470`, `560`, `680`, `820`, `10`, `22`, `33`, `68`, `82`).
8. `prose`: Non-electronics printed words/short phrases in title banners, notes blocks, legends, switch/ratings tables, and panel/stage callouts (e.g. `SCHEMATIC`, `DIAGRAM`, `MODEL`, `RESISTORS`, `CAPACITORS`, `TOLERANCE`, `SIGNAL`, `VOLTAGE`, `OUTPUT`, `POWER`, `BALANCE`, `CONTROL`, `HEADPHONES`, `SPEAKER`, `TRANSISTOR`, `CONNECTION`, `SYMBOL`, `PART`, `NAME`, `CARBON`, `MYLAR`, `WIRE`, `COLOR`, `Black`, `Switch`, `Position`, `Anode`, `Cathode`). Emit tight word or short 1-2 word boxes, NEVER giant paragraph boxes!
9. `other`: Any other real printed text not covered above (e.g. `2/2`, `F`, `R ch`, `L ch`, `a,b`, `x2`).

ORIENTATION RULES (CRITICAL!):
- `"H"`: Horizontal text reading left-to-right.
- `"V"`: Vertical text reading bottom-to-top (rotate the crop 90° clockwise to read upright left-to-right — standard vertical schematic text!).
- `"V_DOWN"`: Vertical text reading top-to-bottom (rotate 90° counter-clockwise to read upright left-to-right).

TOKEN SPLITTING & TIGHT BOUNDING BOX RULES (CRITICAL!):
- Return normalized integer boxes `[ymin, xmin, ymax, xmax]` in `[0..1000]` tightly framing ONLY the ink of that single token (do NOT clip leading `R/C/Q/D/-`, lowered subscripts, or trailing `P/K/M/V/W`, and do NOT include surrounding wires, resistor zig-zags, or empty whitespace).
- NEVER MERGE adjacent `RefDes` and `value` tokens! Even when printed tightly side-by-side or stacked right next to each other (e.g. `R65` + `910K`, `R35` + `10K`, `R37` + `5.1K`, `C42` + `0.47/35`, `C34` + `9100P`, `R98` + `15K`, `C1` + `9100P`, `Q4` + `HA1137`, `25` + `S.MET`, `R304` + `3.3K`), ALWAYS emit TWO SEPARATE tight boxes!
- Carefully distinguish easily confused vintage digits: hooked `7` vs `1`, `5` vs `6`, `0` vs `8`, `3` vs `8`, `4` vs `9`, `2` vs `Z`.

DO NOT LABEL:
- Standalone capacitor polarity `+` signs next to electrolytic capacitors (DO label signed tokens like `+B`, `+12V`, `+28V`, `-19.2V`, `-12V`!).
- Pure graphic symbols/icons: Yamaha concentric circles `◎`/`◉`, tiny triangles `△`/`▲`, squares `□`, stars `★`, dotted leader lines `-----`, wires, junction dots, component symbols.
- Severely truncated unreadable half-characters sliced off by the outer tile boundary (only label tokens that are genuinely readable inside the tile).

BRAND-SPECIFIC NOTES:
{brand_hint}{extra_hint}

Tile context: tile_id={tile_id}, stage={stage} ({notes}).
Return strictly valid JSON matching the schema."""


PASS2_PROMPT_TEMPLATE = """You are performing a meticulous Pass-2 visual OCR audit on a vintage schematic tile to achieve near-100% recall and razor-sharp transcription & box accuracy.

You are given TWO images of the exact same tile:
- Image 1: Clean original schematic tile (unoccluded).
- Image 2: The same tile with every Pass-1 detection drawn as a colored rectangle labeled with its `#idx` number (green=H, blue=V, orange=V_DOWN, magenta=pin/number, red=voltage, cyan=prose).

Pass-1 detections (`idx`, `t`=text, `o`=orientation, `c`=category, `s`=has_subscript, `b`=[ymin,xmin,ymax,xmax] in 0..1000):
```json
{pass1_json}
```

AUDIT INSTRUCTIONS (CHECK EVERY QUADRANT OF IMAGE 1 vs IMAGE 2!):
1. **FIND EVERY LEFT-BEHIND TEXT TOKEN (`add`)** — THIS IS #1 PRIORITY!
   Look across the ENTIRE Image 2 for ANY readable text that does NOT have a colored box around it:
   - Missed compact 2-char square lowered subscripts (`R1`..`R99`, `C1`..`C99`, `Q1`..`Q15`, `D1`..`D12`, both horizontal AND vertical `V`/`V_DOWN`)!
   - Missed single digits & IC/switch/terminal pin numbers (`1`..`24`, circled numbers, connector numbers)!
   - Missed bare resistance/capacitance numbers (`47`, `100`, `150`, `220`, `470`, `560`) and nominal values with units (`39P`, `470P`, `2.2K`, `4.7/35`, `100/25`, `5P0.47`)!
   - Missed standalone single letters (`B`, `E`, `C`, `L`, `R`, `F`, `S`) & short net tags (`+B`, `-B`, `GND`, `IN`, `OUT`, `T.P.`)!
   - Missed vertical (`V` / `V_DOWN`) RefDes or nominal values next to vertical resistors/capacitors/coils!
   - Missed voltages (`-19.2V`, `+28V`, `1.9V`, `5.6V`, `12V`) or prose/title/table/legend words (`category="prose"`)!
   Add EVERY missed readable token to `add` with tight `[ymin, xmin, ymax, xmax]`, accurate `orientation`, `category`, and `has_subscript`.
2. **FIX MISREADS, CLIPPED CHARACTERS, WRONG ORIENTATIONS, OR LOOSE/SHIFTED BOXES (`update`)**:
   - Inspect every Pass-1 box `#idx`:
     - Check that NO box clips a leading prefix letter (`R/C/Q/D/L/T`), leading minus/plus sign (`-19.2V`, `+28V`), lowered subscript digit, or trailing unit letter (`P/K/M/V/W`)!
     - Fix misread vintage digits (hooked `7` vs `1`, `5` vs `6`, `0` vs `8`, `3` vs `8`, lowered subscripts misread as letters, missing decimal points like `0.01` vs `001` or `4.7/35` vs `47/35`!).
     - Fix wrong `orientation` (`H` vs `V` vs `V_DOWN`), wrong `category` (including `prose` for title/notes/table/legend words), or wrong `has_subscript`.
     - Tighten or shift any box that clips characters or is offset from the text ink!
3. **REMOVE FALSE POSITIVES & SPLIT ANY MERGED `RefDes + Value` BOXES (`remove_indices` + `add`)**:
   - Put `#idx` in `remove_indices` if it has NO real text (pure wire/symbol, Yamaha `◎`/`◉`/`△`/`★` icon, dotted leader `-----`, standalone electrolytic cap `+` mark, severely cut-off unreadable border fragment) or is an exact duplicate of another box.
   - CRITICAL: If ANY Pass-1 box `#idx` merged adjacent `RefDes` and `value` tokens (e.g. `"R65 910K"`, `"R35 10K"`, `"R37 5.1K"`, `"C42 0.47/35"`, `"C34 9100P"`, `"R98 15K"`, or merged pin numbers `"1 2 3 4"`), put `idx` in `remove_indices` AND put the cleanly split individual tight boxes into `add`!

BRAND-SPECIFIC NOTES:
{brand_hint}{extra_hint}

Tile context: tile_id={tile_id}, stage={stage} ({notes}).
Return ONLY the diff (`add`, `update`, `remove_indices`, `audit_summary`) in strictly valid JSON — every Pass-1 item NOT listed in `update` or `remove_indices` is kept automatically!"""


# ---------------------------------------------------------------------------
# Zero-Leakage Verification & Tile Manifest Assembly
# ---------------------------------------------------------------------------
def _rect_intersects(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return min(ax + aw, bx + bw) > max(ax, bx) and min(ay + ah, by + bh) > max(ay, by)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_and_verify_tile_specs(include_expanded: bool = False) -> Tuple[List[OCRTileSpec], Dict[str, Any]]:
    """Build the tile spec list (base 26+10=36, or expanded 68+10=78) and assert ZERO leakage."""
    golden = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    multi = json.loads(MULTI_BRAND_MANIFEST_PATH.read_text(encoding="utf-8"))
    gem_ic = json.loads(GEMINI_IC_MANIFEST_PATH.read_text(encoding="utf-8"))

    excl = golden["exclusions"]
    excl_ids = set(excl["all_excluded_tile_ids"])
    excl_shas = set(excl["excluded_image_sha256s"].keys())
    excl_rects_by_brand = excl["exclusion_rects_by_brand"]

    multi_by_id = {t["tile_id"]: t for t in multi["tiles"]}
    golden_by_id = {t["tile_id"]: t for t in golden["tiles"]}
    gem_by_id = {t["tile_id"]: t for t in gem_ic}

    specs: List[OCRTileSpec] = []
    seen_train_ids: set[str] = set()
    train_shas: set[str] = set()

    def _add_multi_train(tid: str, *, allow_hard_negative: bool) -> None:
        assert tid not in seen_train_ids, f"Duplicate train tile_id: {tid}"
        assert tid not in excl_ids, f"LEAKAGE: train tile {tid} is in golden all_excluded_tile_ids!"
        t = multi_by_id[tid]
        is_hn = bool(t.get("hard_negative", False))
        assert t["split"] == "train", f"Invalid split for train tile: {tid} ({t['split']})"
        if not allow_hard_negative:
            assert not is_hn, f"Unexpected hard_negative tile in circuit list: {tid}"
        rel_path = f"training/multi_brand_tiles/{t['image_path']}"
        abs_path = REPO_ROOT / rel_path
        assert abs_path.is_file(), f"Missing train image: {abs_path}"
        sha = _sha256_file(abs_path)
        assert sha not in excl_shas, f"LEAKAGE: train tile {tid} matches excluded SHA-256!"
        rect = (int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"]))
        for er in excl_rects_by_brand.get(t["brand"], []):
            er_rect = tuple(int(v) for v in er["pixel_bbox"])
            if _rect_intersects(rect, er_rect):
                raise AssertionError(
                    f"LEAKAGE: train tile {tid} {rect} overlaps excluded rect {er['tile_id']} {er_rect}!"
                )
        seen_train_ids.add(tid)
        train_shas.add(sha)
        specs.append(
            OCRTileSpec(
                tile_id=tid,
                split="train",
                brand=str(t["brand"]),
                stage=str(t.get("stage", "circuit")),
                image_path=rel_path,
                notes=str(t.get("notes", "")),
                parent_bbox=rect,
                is_non_circuit=is_hn,
            )
        )

    # 1. Base train tiles from multi_brand_tiles (24 circuit tiles)
    for tid in TRAIN_MULTI_BRAND_IDS:
        _add_multi_train(tid, allow_hard_negative=False)

    # 1b. Expanded train tiles (32 dense circuit + 10 non-circuit prose/legend/table tiles)
    if include_expanded:
        for tid in EXPAND_TRAIN_CIRCUIT_IDS:
            _add_multi_train(tid, allow_hard_negative=False)
        for tid in EXPAND_TRAIN_PROSE_IDS:
            _add_multi_train(tid, allow_hard_negative=True)

    # 2. Train tiles from gemini_ic_tiles (2 multi-pin DIP IC tiles)
    for tid in TRAIN_GEMINI_IC_IDS:
        assert tid not in seen_train_ids, f"Duplicate train tile_id: {tid}"
        assert tid not in excl_ids, f"LEAKAGE: train tile {tid} is in excluded IDs!"
        t = gem_by_id[tid]
        rel_path = str(t["image_path"])
        abs_path = REPO_ROOT / rel_path
        assert abs_path.is_file(), f"Missing gemini_ic image: {abs_path}"
        sha = _sha256_file(abs_path)
        assert sha not in excl_shas, f"LEAKAGE: train tile {tid} matches excluded SHA-256!"
        seen_train_ids.add(tid)
        train_shas.add(sha)
        specs.append(
            OCRTileSpec(
                tile_id=tid,
                split="train",
                brand="gemini_ic",
                stage="ic_schematic",
                image_path=rel_path,
                notes=f"Synthetic multi-pin DIP IC schematic ({tid})",
                parent_bbox=None,
                is_non_circuit=False,
            )
        )

    # 3. Frozen Held-out Val tiles from golden_eval (10 tiles — NEVER modified!)
    val_ids_seen: set[str] = set()
    val_shas: set[str] = set()
    for tid in VAL_GOLDEN_IDS:
        t = golden_by_id[tid]
        assert not t.get("hard_negative", False), f"Val tile must be real circuit tile: {tid}"
        rel_path = str(t["image_path"])
        abs_path = REPO_ROOT / rel_path
        assert abs_path.is_file(), f"Missing val image: {abs_path}"
        val_ids_seen.add(tid)
        val_shas.add(_sha256_file(abs_path))
        pb = tuple(int(v) for v in t["pixel_bbox"]) if t.get("pixel_bbox") else None
        specs.append(
            OCRTileSpec(
                tile_id=tid,
                split="val",
                brand=str(t["brand"]),
                stage=str(t.get("source_dataset", "golden_eval")),
                image_path=rel_path,
                notes=str(t.get("notes", "")),
                parent_bbox=pb,
                is_non_circuit=False,
            )
        )

    # 4. Double-check zero overlap (ID, SHA-256, AND 0px parent-sheet rect) between train & val specs
    train_specs = [s for s in specs if s.split == "train"]
    val_specs = [s for s in specs if s.split == "val"]
    assert not (seen_train_ids & val_ids_seen), "Train/Val ID overlap!"
    assert not (train_shas & val_shas), "Train/Val SHA-256 overlap!"
    for ts in train_specs:
        if ts.parent_bbox is None:
            continue
        for vs in val_specs:
            if vs.brand == ts.brand and vs.parent_bbox is not None:
                if _rect_intersects(ts.parent_bbox, vs.parent_bbox):
                    raise AssertionError(f"Train/Val overlap: {ts.tile_id} vs {vs.tile_id}")

    leakage_audit = {
        "verified": True,
        "excluded_tile_ids_checked": len(excl_ids),
        "excluded_sha256s_checked": len(excl_shas),
        "excluded_rects_checked": sum(len(v) for v in excl_rects_by_brand.values()),
        "train_tiles": len(train_specs),
        "train_circuit_tiles": sum(1 for s in train_specs if not s.is_non_circuit),
        "train_prose_non_circuit_tiles": sum(1 for s in train_specs if s.is_non_circuit),
        "val_tiles": len(val_specs),
        "val_frozen": True,
    }
    return specs, leakage_audit


# ---------------------------------------------------------------------------
# Text Normalization & Safe Filtering
# ---------------------------------------------------------------------------
_SUB_SUPER_TRANS = str.maketrans(
    {
        "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
        "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
        "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
        "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
        "₊": "+", "₋": "-", "⁺": "+", "⁻": "-",
        "ₐ": "a", "ₑ": "e", "ᵢ": "i", "ⱼ": "j", "ₖ": "k",
        "ₗ": "l", "ₘ": "m", "ₙ": "n", "ₒ": "o", "ₚ": "p",
        "ᵣ": "r", "ₛ": "s", "ₜ": "t", "ᵤ": "u", "ᵥ": "v", "ₓ": "x",
        "µ": "μ",  # U+00B5 MICRO SIGN -> U+03BC GREEK SMALL LETTER MU (electronics_ocr vocab!)
        "Ω": "Ω",  # U+2126 OHM SIGN -> U+03A9 GREEK CAPITAL LETTER OMEGA
        "−": "-",  # minus sign
        "–": "-",  # en dash
        "—": "-",  # em dash
        "／": "/",
        "．": ".",
    }
)

_RE_ALNUM = re.compile(r"[A-Za-z0-9]")


def normalize_ocr_text(raw: str) -> str:
    txt = raw.translate(_SUB_SUPER_TRANS)
    # Normalize full-width ASCII digits/letters without destroying μ or Ω
    out_chars: List[str] = []
    for ch in txt:
        if ch in ("μ", "Ω"):
            out_chars.append(ch)
        else:
            out_chars.append(unicodedata.normalize("NFKC", ch))
    txt = "".join(out_chars)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def is_valid_ocr_item(text: str, ymin: int, xmin: int, ymax: int, xmax: int) -> bool:
    if not text:
        return False
    # Reject standalone capacitor polarity '+' or pure punctuation with no alphanumerics
    if text in ("+", "-", ".", ",", ":", ";", "~", "*", "•", "◎", "◉", "△", "▲", "□"):
        return False
    if not _RE_ALNUM.search(text):
        return False
    if xmax <= xmin or ymax <= ymin:
        return False
    if (xmax - xmin) < 2 or (ymax - ymin) < 2:
        return False
    return True


def _sanitize_item(item: OCRTextItem) -> Optional[OCRTextItem]:
    txt = normalize_ocr_text(item.text)
    y0, y1 = sorted((max(0, min(1000, int(item.ymin))), max(0, min(1000, int(item.ymax)))))
    x0, x1 = sorted((max(0, min(1000, int(item.xmin))), max(0, min(1000, int(item.xmax)))))
    if not is_valid_ocr_item(txt, y0, x0, y1, x1):
        return None
    return OCRTextItem(
        text=txt,
        ymin=y0,
        xmin=x0,
        ymax=y1,
        xmax=x1,
        orientation=item.orientation,
        category=item.category,
        has_subscript=bool(item.has_subscript),
    )


def _iou_norm(a: OCRTextItem, b: OCRTextItem) -> float:
    ix0 = max(a.xmin, b.xmin)
    iy0 = max(a.ymin, b.ymin)
    ix1 = min(a.xmax, b.xmax)
    iy1 = min(a.ymax, b.ymax)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    aa = float(max(1, (a.xmax - a.xmin) * (a.ymax - a.ymin)))
    ba = float(max(1, (b.xmax - b.xmin) * (b.ymax - b.ymin)))
    return inter / max(1.0, aa + ba - inter)


def apply_pass2_diff(
    pass1_items: Sequence[OCRTextItem],
    audit: OCRPass2AuditResponse,
) -> Tuple[List[OCRTextItem], Dict[str, int]]:
    """Apply Pass-2 diff cleanly onto Pass-1 items, sanitize, deduplicate, and sort."""
    n1 = len(pass1_items)
    removed_set = {int(i) for i in audit.remove_indices if 0 <= int(i) < n1}

    updated_map: Dict[int, OCRTextItem] = {}
    for upd in audit.update:
        idx = int(upd.idx)
        if 0 <= idx < n1 and idx not in removed_set:
            cand = _sanitize_item(
                OCRTextItem(
                    text=upd.text,
                    ymin=upd.ymin,
                    xmin=upd.xmin,
                    ymax=upd.ymax,
                    xmax=upd.xmax,
                    orientation=upd.orientation,
                    category=upd.category,
                    has_subscript=upd.has_subscript,
                )
            )
            if cand is not None:
                updated_map[idx] = cand

    merged: List[Tuple[int, OCRTextItem]] = []  # (priority: 1=pass1, 2=pass2_upd, 3=pass2_add)
    for i, item in enumerate(pass1_items):
        if i in removed_set:
            continue
        if i in updated_map:
            merged.append((2, updated_map[i]))
        else:
            s = _sanitize_item(item)
            if s is not None:
                merged.append((1, s))

    added_valid = 0
    for add_item in audit.add:
        s = _sanitize_item(add_item)
        if s is not None:
            merged.append((3, s))
            added_valid += 1

    # Deduplicate near-identical overlapping boxes (prefer higher priority / Pass-2 entries)
    merged.sort(key=lambda pair: (-pair[0], pair[1].ymin, pair[1].xmin))
    deduped: List[OCRTextItem] = []
    for _prio, cand in merged:
        c_txt = cand.text.upper().replace(" ", "")
        is_dup = False
        for kept in deduped:
            iou = _iou_norm(cand, kept)
            k_txt = kept.text.upper().replace(" ", "")
            if iou >= 0.60 and c_txt == k_txt:
                is_dup = True
                break
            if iou >= 0.82:
                is_dup = True
                break
        if not is_dup:
            deduped.append(cand)

    # Sort deterministically top-to-bottom (row bands of ~2% height), left-to-right
    deduped.sort(key=lambda o: (o.ymin // 20, o.xmin, o.ymin, o.text))
    stats = {
        "pass1_count": n1,
        "pass2_added": added_valid,
        "pass2_updated": len(updated_map),
        "pass2_removed": len(removed_set),
        "final_count": len(deduped),
    }
    return deduped, stats


# ---------------------------------------------------------------------------
# Safe Connected-Component Ink-Tightening Pixel Snap (±6px)
# ---------------------------------------------------------------------------
def _ensure_min_box_dim(
    bbox: Tuple[int, int, int, int], img_w: int, img_h: int, min_dim: int = 6
) -> Tuple[int, int, int, int]:
    """Ensure snapped pixel bbox is at least `min_dim x min_dim` (clamped to image bounds)."""
    x, y, bw, bh = bbox
    x0, y0, x1, y1 = int(x), int(y), int(x + bw), int(y + bh)
    if (x1 - x0) < min_dim:
        need = min_dim - (x1 - x0)
        x0 = max(0, x0 - need // 2)
        x1 = min(img_w, x0 + min_dim)
        x0 = max(0, x1 - min_dim)
    if (y1 - y0) < min_dim:
        need = min_dim - (y1 - y0)
        y0 = max(0, y0 - need // 2)
        y1 = min(img_h, y0 + min_dim)
        y0 = max(0, y1 - min_dim)
    return (int(x0), int(y0), max(1, int(x1 - x0)), max(1, int(y1 - y0)))


def snap_box_to_ink(
    bgr: np.ndarray,
    gray: np.ndarray,
    norm_box: Tuple[int, int, int, int],
    *,
    max_shift: int = 6,
    pad_px: int = 2,
    min_dim: int = 6,
) -> Tuple[int, int, int, int]:
    """
    Convert Gemini normalized `[ymin, xmin, ymax, xmax]` (0..1000) to pixel `[x, y, w, h]`
    with gentle ±6px connected-component ink-tightening.

    Safety guarantees:
      - Ignores light gray halftone stipple, pink IC shading, and salmon highlighter bands
        when dark neutral text ink is present; falls back to colored-ink channel for red text.
      - Rejects long horizontal/vertical wire lines & border walls so boxes never jump onto wires.
      - Never expands any side beyond `max_shift` (6px) from Gemini's raw box.
      - Adds `pad_px` (2px) breathing room so anti-aliased strokes are never clipped.
      - Falls back cleanly to Gemini's box + 1px pad if CCs are degenerate.
    """
    img_h, img_w = gray.shape[:2]
    ymin, xmin, ymax, xmax = norm_box

    x0 = max(0, min(img_w - 1, int(round(xmin * img_w / 1000.0))))
    y0 = max(0, min(img_h - 1, int(round(ymin * img_h / 1000.0))))
    x1 = max(x0 + 2, min(img_w, int(round(xmax * img_w / 1000.0))))
    y1 = max(y0 + 2, min(img_h, int(round(ymax * img_h / 1000.0))))
    bw = x1 - x0
    bh = y1 - y0

    sx0 = max(0, x0 - max_shift)
    sy0 = max(0, y0 - max_shift)
    sx1 = min(img_w, x1 + max_shift)
    sy1 = min(img_h, y1 + max_shift)

    g_patch = gray[sy0:sy1, sx0:sx1]
    b_patch = bgr[sy0:sy1, sx0:sx1]
    ph, pw = g_patch.shape[:2]
    if ph < 4 or pw < 4:
        return _ensure_min_box_dim((x0, y0, max(2, bw), max(2, bh)), img_w, img_h, min_dim=min_dim)

    ix0, iy0 = x0 - sx0, y0 - sy0
    ix1, iy1 = x1 - sx0, y1 - sy0

    # Primary mask: neutral dark ink (< 148) ignores pink IC halftone & faint stipple
    ink = (g_patch < 148).astype(np.uint8)
    inner_ink = int(ink[iy0:iy1, ix0:ix1].sum())

    # Fallback mask for colored ink (e.g. bright red voltage callouts)
    if inner_ink < 6:
        min_bg = np.minimum(b_patch[:, :, 0], b_patch[:, :, 1])
        ink_col = (min_bg < 165).astype(np.uint8)
        if int(ink_col[iy0:iy1, ix0:ix1].sum()) > inner_ink:
            ink = ink_col
            inner_ink = int(ink[iy0:iy1, ix0:ix1].sum())

    if inner_ink < 3:
        fx0 = max(0, x0 - 1)
        fy0 = max(0, y0 - 1)
        fx1 = min(img_w, x1 + 1)
        fy1 = min(img_h, y1 + 1)
        return _ensure_min_box_dim((fx0, fy0, max(2, fx1 - fx0), max(2, fy1 - fy0)), img_w, img_h, min_dim=min_dim)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # 1. Start from ALL foreground ink strictly inside Gemini's raw box so a letter
    #    touching a wire/circle (e.g. 'C' in C17 touching a capacitor lead) is NEVER clipped!
    #    Filter out only wall-to-wall 1..3px wire strokes running across the full inner box.
    inner_ink_mask = ink[iy0:iy1, ix0:ix1].copy()
    ih_in, iw_in = inner_ink_mask.shape[:2]
    ys_in, xs_in = np.nonzero(inner_ink_mask)
    if xs_in.size >= 3:
        ux0 = ix0 + int(xs_in.min())
        uy0 = iy0 + int(ys_in.min())
        ux1 = ix0 + int(xs_in.max()) + 1
        uy1 = iy0 + int(ys_in.max()) + 1
    else:
        ux0, uy0, ux1, uy1 = pw, ph, 0, 0

    # 2. Gently expand outward (up to ±max_shift) ONLY for genuine non-wire glyph CCs
    #    whose pixels mostly lie inside Gemini's box (recovers strokes clipped by Gemini
    #    without ever jumping onto external wires!).
    accepted_area = int(xs_in.size)
    for k in range(1, num_labels):
        cx = int(stats[k, cv2.CC_STAT_LEFT])
        cy = int(stats[k, cv2.CC_STAT_TOP])
        cw = int(stats[k, cv2.CC_STAT_WIDTH])
        ch = int(stats[k, cv2.CC_STAT_HEIGHT])
        area = int(stats[k, cv2.CC_STAT_AREA])

        if area <= 1:
            continue
        # Reject pure long thin wire segments running wall-to-wall across search patch
        if cw >= pw - 1 and ch <= 4:
            continue
        if ch >= ph - 1 and cw <= 4:
            continue

        ov_x0, ov_y0 = max(cx, ix0), max(cy, iy0)
        ov_x1, ov_y1 = min(cx + cw, ix1), min(cy + ch, iy1)
        if ov_x1 <= ov_x0 or ov_y1 <= ov_y0:
            continue

        cc_mask_inner = (labels[ov_y0:ov_y1, ov_x0:ov_x1] == k)
        in_px = int(cc_mask_inner.sum())
        if in_px == 0:
            continue
        in_frac = float(in_px) / float(max(1, area))

        if in_frac >= 0.45 or (area <= 25 and in_frac >= 0.30):
            ux0 = min(ux0, max(ix0 - max_shift, cx))
            uy0 = min(uy0, max(iy0 - max_shift, cy))
            ux1 = max(ux1, min(ix1 + max_shift, cx + cw))
            uy1 = max(uy1, min(iy1 + max_shift, cy + ch))
            accepted_area += in_px

    if accepted_area < 3 or ux1 <= ux0 or uy1 <= uy0:
        fx0 = max(0, x0 - 1)
        fy0 = max(0, y0 - 1)
        fx1 = min(img_w, x1 + 1)
        fy1 = min(img_h, y1 + 1)
        return _ensure_min_box_dim((fx0, fy0, max(2, fx1 - fx0), max(2, fy1 - fy0)), img_w, img_h, min_dim=min_dim)

    # Convert back to full-tile pixel coordinates with breathing pad
    cand_x0 = sx0 + ux0 - pad_px
    cand_y0 = sy0 + uy0 - pad_px
    cand_x1 = sx0 + ux1 + pad_px
    cand_y1 = sy0 + uy1 + pad_px

    # Clamp shifts safely: expansion <= max_shift, shrink <= max(max_shift, 30% of dim)
    max_shrink_x = max(max_shift, int(round(0.30 * bw)))
    max_shrink_y = max(max_shift, int(round(0.30 * bh)))

    nx0 = max(0, max(x0 - max_shift, min(x0 + max_shrink_x, cand_x0)))
    ny0 = max(0, max(y0 - max_shift, min(y0 + max_shrink_y, cand_y0)))
    nx1 = min(img_w, min(x1 + max_shift, max(x1 - max_shrink_x, cand_x1)))
    ny1 = min(img_h, min(y1 + max_shift, max(y1 - max_shrink_y, cand_y1)))

    # Guard against accidental degenerate collapse
    if (nx1 - nx0) < min_dim or (ny1 - ny0) < min_dim or ((nx1 - nx0) * (ny1 - ny0)) < int(0.22 * bw * bh):
        fx0 = max(0, x0 - 1)
        fy0 = max(0, y0 - 1)
        fx1 = min(img_w, x1 + 1)
        fy1 = min(img_h, y1 + 1)
        return _ensure_min_box_dim((fx0, fy0, max(2, fx1 - fx0), max(2, fy1 - fy0)), img_w, img_h, min_dim=min_dim)

    return _ensure_min_box_dim((int(nx0), int(ny0), int(nx1 - nx0), int(ny1 - ny0)), img_w, img_h, min_dim=min_dim)


def extract_upright_gray_crop(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    orientation: Orientation,
) -> np.ndarray:
    """Crop tight grayscale region and rotate upright (left-to-right horizontal)."""
    x, y, w, h = bbox
    crop = gray[y : y + h, x : x + w]
    if crop.size == 0:
        return np.full((16, 16), 255, dtype=np.uint8)
    if orientation == "V":
        # Vertical reading bottom-to-top -> rotate 90° clockwise to read left-to-right
        return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    if orientation == "V_DOWN":
        # Vertical reading top-to-bottom -> rotate 90° counter-clockwise to read left-to-right
        return cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop.copy()


# ---------------------------------------------------------------------------
# Visual Overlays (Pass-1 Audit Input + Final Audit QC Render)
# ---------------------------------------------------------------------------
def _box_color_bgr(orientation: str, category: str) -> Tuple[int, int, int]:
    if category == "prose":
        return (195, 155, 0)  # vivid cyan-teal for prose/title/legend/table text
    if category == "pin_number":
        return (210, 0, 210)  # vivid magenta
    if category == "voltage":
        return (0, 0, 230)  # bright red
    if category == "number":
        return (180, 0, 140)  # purple-magenta
    if orientation == "V":
        return (220, 95, 0)  # strong blue
    if orientation == "V_DOWN":
        return (0, 130, 255)  # vivid orange
    return (0, 175, 45)  # crisp green for H


def render_pass1_overlay(bgr: np.ndarray, items: Sequence[OCRTextItem]) -> np.ndarray:
    """Draw compact numbered Pass-1 boxes onto tile copy for Pass-2 visual self-audit."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, it in enumerate(items):
        x0 = max(0, min(w - 1, int(round(it.xmin * w / 1000.0))))
        y0 = max(0, min(h - 1, int(round(it.ymin * h / 1000.0))))
        x1 = max(0, min(w - 1, int(round(it.xmax * w / 1000.0))))
        y1 = max(0, min(h - 1, int(round(it.ymax * h / 1000.0))))
        if x1 <= x0 + 1 or y1 <= y0 + 1:
            continue
        col = _box_color_bgr(it.orientation, it.category)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, 2)
        tag = f"#{idx}"
        fscale = 0.36
        (tw, th), _ = cv2.getTextSize(tag, font, fscale, 1)
        ty = y0 - 2 if y0 - th - 3 >= 0 else min(h - 2, y1 + th + 2)
        tx = max(0, min(w - tw - 2, x0))
        y_bg0 = max(0, ty - th - 1)
        y_bg1 = min(h, ty + 2)
        x_bg1 = min(w, tx + tw + 2)
        sub = vis[y_bg0:y_bg1, tx:x_bg1]
        if sub.size > 0:
            vis[y_bg0:y_bg1, tx:x_bg1] = (sub.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
        cv2.putText(vis, tag, (tx + 1, ty), font, fscale, col, 1, cv2.LINE_AA)
    return vis


def render_final_audit_overlay(bgr: np.ndarray, boxes: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Draw snapped final pixel boxes + transcription tags for human/QA visual audit."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for b in boxes:
        x, y, bw, bh = b["bbox"]
        col = _box_color_bgr(b["orientation"], b["category"])
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), col, 2)
        orient_tag = "" if b["orientation"] == "H" else f"[{b['orientation']}]"
        sub_tag = "*" if b["has_subscript"] else ""
        # ASCII-safe label for OpenCV putText
        safe_txt = b["text"].replace("μ", "u").replace("Ω", "Ohm")
        tag = f"{safe_txt}{sub_tag}{orient_tag}"
        fscale = 0.36
        (tw, th), _ = cv2.getTextSize(tag, font, fscale, 1)
        ty = y - 3 if y - th - 4 >= 0 else min(h - 2, y + bh + th + 2)
        tx = max(0, min(w - tw - 2, x))
        y_bg0 = max(0, ty - th - 1)
        y_bg1 = min(h, ty + 2)
        x_bg1 = min(w, tx + tw + 2)
        sub = vis[y_bg0:y_bg1, tx:x_bg1]
        if sub.size > 0:
            vis[y_bg0:y_bg1, tx:x_bg1] = (sub.astype(np.float32) * 0.22 + 255.0 * 0.78).astype(np.uint8)
        cv2.putText(vis, tag, (tx + 1, ty), font, fscale, col, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Live Gemini Structured API Helper (with retry/backoff)
# ---------------------------------------------------------------------------
def _call_gemini_structured(
    client: Any,
    model: str,
    contents: List[Any],
    schema_cls: Any,
    *,
    max_retries: int = 4,
    timeout_ms: int = 180_000,
    max_output_tokens: int = 32768,
    thinking_level: Optional[str] = "MEDIUM",
):
    from google.genai import types

    last_err: Optional[Exception] = None
    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    tcfg = types.ThinkingConfig(thinking_level=thinking_level) if thinking_level else None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                    thinking_config=tcfg,
                    http_options=http_opts,
                ),
            )
            txt = (resp.text or "").strip()
            if not txt:
                raise ValueError("Empty response text from Gemini")
            return schema_cls.model_validate_json(txt)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                backoff = min(20.0, 2.5 * (attempt + 1))
                print(
                    f"    [retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {str(exc)[:180]} "
                    f"(sleep {backoff:.1f}s)",
                    flush=True,
                )
                time.sleep(backoff)
    raise RuntimeError(f"Gemini call failed after {max_retries} retries: {last_err}")


def _encode_png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to PNG-encode image")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Per-Tile End-to-End Pipeline (Pass 1 -> Overlay -> Pass 2 -> Snap -> Crops)
# ---------------------------------------------------------------------------
def process_one_tile(
    spec: OCRTileSpec,
    out_dir: Path,
    *,
    model: str = DEFAULT_MODEL,
    project: str = DEFAULT_PROJECT,
    timeout_ms: int = 180_000,
    thinking_level: str = "MEDIUM",
    force_pass1: bool = False,
    force_pass2: bool = False,
    export_only: bool = False,
    save_overlay: bool = True,
) -> Dict[str, Any]:
    from google.genai import types

    abs_img_path = REPO_ROOT / spec.image_path
    bgr = cv2.imread(str(abs_img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read tile image: {abs_img_path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape[:2]

    cache_p1_dir = out_dir / "cache_pass1"
    cache_p2_dir = out_dir / "cache_pass2"
    tiles_dir = out_dir / "tiles"
    crops_split_dir = out_dir / "crops" / spec.split
    overlays_dir = out_dir / "overlays"
    for d in (cache_p1_dir, cache_p2_dir, tiles_dir, crops_split_dir, overlays_dir):
        d.mkdir(parents=True, exist_ok=True)

    p1_cache_path = cache_p1_dir / f"{spec.tile_id}.json"
    p2_cache_path = cache_p2_dir / f"{spec.tile_id}.json"
    tile_json_path = tiles_dir / f"{spec.tile_id}.json"

    brand_hint = BRAND_HINTS.get(spec.brand, BRAND_HINTS["pioneer"])
    extra_hint = PROSE_TILE_HINT if spec.is_non_circuit else ""
    client = None

    def _get_client():
        nonlocal client
        if client is None:
            client = _build_client(project=project, timeout_ms=timeout_ms)
        return client

    raw_png = abs_img_path.read_bytes()

    # --- Pass 1 ---
    t0 = time.time()
    if not force_pass1 and p1_cache_path.is_file():
        p1_resp = OCRPass1Response.model_validate_json(p1_cache_path.read_text(encoding="utf-8"))
        p1_sec = 0.0
    elif export_only:
        raise FileNotFoundError(f"--export-only requested but Pass-1 cache missing: {p1_cache_path}")
    else:
        prompt1 = PASS1_PROMPT_TEMPLATE.format(
            brand_hint=brand_hint,
            extra_hint=extra_hint,
            tile_id=spec.tile_id,
            stage=spec.stage,
            notes=spec.notes,
        )
        p1_resp = _call_gemini_structured(
            _get_client(),
            model,
            [types.Part.from_bytes(data=raw_png, mime_type="image/png"), prompt1],
            OCRPass1Response,
            max_retries=5,
            timeout_ms=timeout_ms,
            thinking_level=thinking_level,
        )
        # Sanitize Pass-1 items immediately so indices align identically with overlay
        cleaned_p1 = [s for it in p1_resp.items if (s := _sanitize_item(it)) is not None]
        p1_resp = OCRPass1Response(tile_summary=p1_resp.tile_summary, items=cleaned_p1)
        p1_cache_path.write_text(p1_resp.model_dump_json(indent=2), encoding="utf-8")
        p1_sec = time.time() - t0

    # --- Pass 2 Visual Overlay Self-Audit ---
    t1 = time.time()
    if not force_pass2 and not force_pass1 and p2_cache_path.is_file():
        p2_resp = OCRPass2AuditResponse.model_validate_json(p2_cache_path.read_text(encoding="utf-8"))
        p2_sec = 0.0
    elif export_only:
        raise FileNotFoundError(f"--export-only requested but Pass-2 cache missing: {p2_cache_path}")
    else:
        ov1 = render_pass1_overlay(bgr, p1_resp.items)
        ov1_png = _encode_png_bytes(ov1)
        compact_p1 = [
            {
                "idx": i,
                "t": it.text,
                "o": it.orientation,
                "c": it.category,
                **({"s": True} if it.has_subscript else {}),
                "b": [it.ymin, it.xmin, it.ymax, it.xmax],
            }
            for i, it in enumerate(p1_resp.items)
        ]
        prompt2 = PASS2_PROMPT_TEMPLATE.format(
            pass1_json=json.dumps(compact_p1, ensure_ascii=False, separators=(",", ":")),
            brand_hint=brand_hint,
            extra_hint=extra_hint,
            tile_id=spec.tile_id,
            stage=spec.stage,
            notes=spec.notes,
        )
        p2_resp = _call_gemini_structured(
            _get_client(),
            model,
            [
                types.Part.from_bytes(data=raw_png, mime_type="image/png"),
                types.Part.from_bytes(data=ov1_png, mime_type="image/png"),
                prompt2,
            ],
            OCRPass2AuditResponse,
            max_retries=5,
            timeout_ms=timeout_ms,
            thinking_level=thinking_level,
        )
        p2_cache_path.write_text(p2_resp.model_dump_json(indent=2), encoding="utf-8")
        p2_sec = time.time() - t1

    # --- Apply Pass-2 Diff + Pixel-Snap + Export Upright Grayscale Crops ---
    final_items, diff_stats = apply_pass2_diff(p1_resp.items, p2_resp)

    # Remove stale crops from any previous run of this tile
    for old_crop in crops_split_dir.glob(f"{spec.tile_id}_*.png"):
        old_crop.unlink()

    exported_boxes: List[Dict[str, Any]] = []
    crop_records: List[Dict[str, Any]] = []

    for idx, it in enumerate(final_items):
        x, y, bw, bh = snap_box_to_ink(bgr, gray, (it.ymin, it.xmin, it.ymax, it.xmax))
        crop = extract_upright_gray_crop(gray, (x, y, bw, bh), it.orientation)
        crop_rel = f"training/gemini_ocr_dataset/crops/{spec.split}/{spec.tile_id}_{idx:03d}.png"
        crop_abs = REPO_ROOT / crop_rel
        cv2.imwrite(str(crop_abs), crop)

        ch, cw = crop.shape[:2]
        box_entry = {
            "idx": idx,
            "text": it.text,
            "orientation": it.orientation,
            "category": it.category,
            "has_subscript": bool(it.has_subscript),
            "bbox": [x, y, bw, bh],
            "bbox_xyxy": [x, y, x + bw, y + bh],
            "raw_norm_box": [it.ymin, it.xmin, it.ymax, it.xmax],
            "crop_path": crop_rel,
            "crop_w": int(cw),
            "crop_h": int(ch),
        }
        exported_boxes.append(box_entry)

        crop_records.append(
            {
                "image_path": crop_rel,
                "text": it.text,
                "orientation": it.orientation,
                "category": it.category,
                "has_subscript": bool(it.has_subscript),
                "brand": spec.brand,
                "tile_id": spec.tile_id,
                "bbox": [x, y, bw, bh],
                "idx": idx,
                "crop_w": int(cw),
                "crop_h": int(ch),
                "tile_image_path": spec.image_path,
            }
        )

    # Write final per-tile JSON
    tile_doc = {
        "tile_id": spec.tile_id,
        "brand": spec.brand,
        "split": spec.split,
        "stage": spec.stage,
        "is_non_circuit": bool(spec.is_non_circuit),
        "notes": spec.notes,
        "image_path": spec.image_path,
        "img_w": int(img_w),
        "img_h": int(img_h),
        "model": model,
        "tile_summary": p1_resp.tile_summary,
        "audit_summary": p2_resp.audit_summary,
        **diff_stats,
        "boxes": exported_boxes,
    }
    tile_json_path.write_text(json.dumps(tile_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save visual audit overlay
    overlay_rel: Optional[str] = None
    if save_overlay:
        ov_final = render_final_audit_overlay(bgr, exported_boxes)
        ov_abs = overlays_dir / f"{spec.tile_id}_audit.png"
        cv2.imwrite(str(ov_abs), ov_final)
        overlay_rel = f"training/gemini_ocr_dataset/overlays/{spec.tile_id}_audit.png"

    orient_cnt = Counter(b["orientation"] for b in exported_boxes)
    cat_cnt = Counter(b["category"] for b in exported_boxes)
    sub_cnt = sum(1 for b in exported_boxes if b["has_subscript"])
    num_cnt = sum(
        1
        for b in exported_boxes
        if b["category"] in ("pin_number", "number", "voltage") or b["text"].replace(".", "").replace("-", "").replace("+", "").isdigit()
    )

    return {
        "tile_id": spec.tile_id,
        "split": spec.split,
        "brand": spec.brand,
        "stage": spec.stage,
        "is_non_circuit": bool(spec.is_non_circuit),
        "image_path": spec.image_path,
        "annotation_path": f"training/gemini_ocr_dataset/tiles/{spec.tile_id}.json",
        "overlay_path": overlay_rel,
        "img_w": int(img_w),
        "img_h": int(img_h),
        "box_count": len(exported_boxes),
        "by_orientation": {k: int(orient_cnt.get(k, 0)) for k in ("H", "V", "V_DOWN")},
        "by_category": dict(cat_cnt),
        "subscript_count": int(sub_cnt),
        "numbers_count": int(num_cnt),
        **diff_stats,
        "pass1_s": round(p1_sec, 1),
        "pass2_s": round(p2_sec, 1),
        "_crop_records": crop_records,
    }


def load_preserved_tile_result(
    spec: OCRTileSpec,
    out_dir: Path,
    existing_manifest_by_id: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Read an existing completed tile cleanly WITHOUT modifying its tile JSON, crops, or overlay.
    Returns None if the tile JSON or any referenced crop PNG is missing.
    """
    tile_json_path = out_dir / "tiles" / f"{spec.tile_id}.json"
    if not tile_json_path.is_file():
        return None
    doc = json.loads(tile_json_path.read_text(encoding="utf-8"))
    boxes = doc.get("boxes", [])
    crop_records: List[Dict[str, Any]] = []
    for b in boxes:
        crop_rel = str(b["crop_path"])
        if not (REPO_ROOT / crop_rel).is_file():
            return None
        crop_records.append(
            {
                "image_path": crop_rel,
                "text": b["text"],
                "orientation": b["orientation"],
                "category": b["category"],
                "has_subscript": bool(b.get("has_subscript", False)),
                "brand": doc.get("brand", spec.brand),
                "tile_id": spec.tile_id,
                "bbox": list(b["bbox"]),
                "idx": int(b["idx"]),
                "crop_w": int(b["crop_w"]),
                "crop_h": int(b["crop_h"]),
                "tile_image_path": doc.get("image_path", spec.image_path),
            }
        )

    orient_cnt = Counter(b["orientation"] for b in boxes)
    cat_cnt = Counter(b["category"] for b in boxes)
    sub_cnt = sum(1 for b in boxes if b.get("has_subscript", False))
    num_cnt = sum(
        1
        for b in boxes
        if b["category"] in ("pin_number", "number", "voltage")
        or str(b["text"]).replace(".", "").replace("-", "").replace("+", "").isdigit()
    )
    prev = existing_manifest_by_id.get(spec.tile_id, {})
    ov_rel = prev.get("overlay_path")
    if ov_rel is None and (out_dir / "overlays" / f"{spec.tile_id}_audit.png").is_file():
        ov_rel = f"training/gemini_ocr_dataset/overlays/{spec.tile_id}_audit.png"

    return {
        "tile_id": spec.tile_id,
        "split": spec.split,
        "brand": str(doc.get("brand", spec.brand)),
        "stage": str(doc.get("stage", spec.stage)),
        "is_non_circuit": bool(doc.get("is_non_circuit", spec.is_non_circuit)),
        "image_path": str(doc.get("image_path", spec.image_path)),
        "annotation_path": f"training/gemini_ocr_dataset/tiles/{spec.tile_id}.json",
        "overlay_path": ov_rel,
        "img_w": int(doc["img_w"]),
        "img_h": int(doc["img_h"]),
        "box_count": len(boxes),
        "by_orientation": {k: int(orient_cnt.get(k, 0)) for k in ("H", "V", "V_DOWN")},
        "by_category": dict(cat_cnt),
        "subscript_count": int(sub_cnt),
        "numbers_count": int(num_cnt),
        "pass1_count": int(doc.get("pass1_count", len(boxes))),
        "pass2_added": int(doc.get("pass2_added", 0)),
        "pass2_updated": int(doc.get("pass2_updated", 0)),
        "pass2_removed": int(doc.get("pass2_removed", 0)),
        "final_count": int(doc.get("final_count", len(boxes))),
        "pass1_s": float(prev.get("pass1_s", 0.0)),
        "pass2_s": float(prev.get("pass2_s", 0.0)),
        "_crop_records": crop_records,
    }


def write_manifest_and_jsonls(
    out_dir: Path,
    results: Sequence[Dict[str, Any]],
    leakage_audit: Dict[str, Any],
    *,
    model: str,
    project: str,
    preserve_val_jsonl: bool = True,
    dataset_version: str = "2.0.0",
) -> Dict[str, Any]:
    """Aggregate all completed tile results into manifest.json & crops_train.jsonl (keeping frozen crops_val.jsonl untouched!)."""
    train_crops: List[Dict[str, Any]] = []
    val_crops: List[Dict[str, Any]] = []
    tile_summaries: List[Dict[str, Any]] = []

    orient_all: Counter = Counter()
    orient_train: Counter = Counter()
    orient_val: Counter = Counter()
    cat_all: Counter = Counter()
    cat_train: Counter = Counter()
    cat_val: Counter = Counter()
    brand_stats: Dict[str, Dict[str, int]] = {}

    sub_all = sub_train = sub_val = 0
    num_all = num_train = num_val = 0
    p1_tot = p2_add = p2_upd = p2_rem = p2_fin = 0

    for res in sorted(results, key=lambda r: (0 if r["split"] == "train" else 1, r["brand"], r["tile_id"])):
        recs = res["_crop_records"]
        is_tr = res["split"] == "train"
        if is_tr:
            train_crops.extend(recs)
        else:
            val_crops.extend(recs)

        br = res["brand"]
        bs = brand_stats.setdefault(
            br,
            {"tiles": 0, "train_tiles": 0, "val_tiles": 0, "boxes": 0, "train_boxes": 0, "val_boxes": 0},
        )
        bs["tiles"] += 1
        bs["boxes"] += res["box_count"]
        if is_tr:
            bs["train_tiles"] += 1
            bs["train_boxes"] += res["box_count"]
        else:
            bs["val_tiles"] += 1
            bs["val_boxes"] += res["box_count"]

        for k, v in res["by_orientation"].items():
            orient_all[k] += v
            (orient_train if is_tr else orient_val)[k] += v
        for k, v in res["by_category"].items():
            cat_all[k] += v
            (cat_train if is_tr else cat_val)[k] += v

        sub_all += res["subscript_count"]
        num_all += res["numbers_count"]
        if is_tr:
            sub_train += res["subscript_count"]
            num_train += res["numbers_count"]
        else:
            sub_val += res["subscript_count"]
            num_val += res["numbers_count"]

        p1_tot += res["pass1_count"]
        p2_add += res["pass2_added"]
        p2_upd += res["pass2_updated"]
        p2_rem += res["pass2_removed"]
        p2_fin += res["final_count"]

        tile_summaries.append({k: v for k, v in res.items() if k != "_crop_records"})

    # Write crops_train.jsonl; NEVER overwrite frozen crops_val.jsonl when preserve_val_jsonl=True
    tr_jsonl = out_dir / "crops_train.jsonl"
    va_jsonl = out_dir / "crops_val.jsonl"
    tr_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_crops),
        encoding="utf-8",
    )
    if preserve_val_jsonl and va_jsonl.is_file():
        existing_val_lines = [ln for ln in va_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(existing_val_lines) == len(val_crops), (
            f"Frozen crops_val.jsonl line count mismatch: disk={len(existing_val_lines)} vs loaded={len(val_crops)}"
        )
    else:
        va_jsonl.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_crops),
            encoding="utf-8",
        )

    all_cats = ("refdes", "value", "part_number", "pin_number", "voltage", "net_label", "number", "prose", "other")
    all_orients = ("H", "V", "V_DOWN")

    train_summaries = [t for t in tile_summaries if t["split"] == "train"]
    val_summaries = [t for t in tile_summaries if t["split"] == "val"]

    manifest = {
        "dataset_version": dataset_version,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model": model,
        "project": project,
        "zero_leakage_audit": leakage_audit,
        "paths": {
            "manifest": "training/gemini_ocr_dataset/manifest.json",
            "tiles_dir": "training/gemini_ocr_dataset/tiles",
            "crops_dir": "training/gemini_ocr_dataset/crops",
            "overlays_dir": "training/gemini_ocr_dataset/overlays",
            "crops_train_jsonl": "training/gemini_ocr_dataset/crops_train.jsonl",
            "crops_val_jsonl": "training/gemini_ocr_dataset/crops_val.jsonl",
        },
        "summary": {
            "total_tiles": len(tile_summaries),
            "train_tiles": len(train_summaries),
            "train_circuit_tiles": sum(1 for t in train_summaries if not t.get("is_non_circuit", False)),
            "train_prose_non_circuit_tiles": sum(1 for t in train_summaries if t.get("is_non_circuit", False)),
            "val_tiles": len(val_summaries),
            "total_boxes": len(train_crops) + len(val_crops),
            "train_boxes": len(train_crops),
            "val_boxes": len(val_crops),
            "by_orientation": {k: int(orient_all.get(k, 0)) for k in all_orients},
            "by_orientation_train": {k: int(orient_train.get(k, 0)) for k in all_orients},
            "by_orientation_val": {k: int(orient_val.get(k, 0)) for k in all_orients},
            "by_category": {k: int(cat_all.get(k, 0)) for k in all_cats},
            "by_category_train": {k: int(cat_train.get(k, 0)) for k in all_cats},
            "by_category_val": {k: int(cat_val.get(k, 0)) for k in all_cats},
            "subscript_count": {"total": sub_all, "train": sub_train, "val": sub_val},
            "numbers_count": {"total": num_all, "train": num_train, "val": num_val},
            "prose_count": {
                "total": int(cat_all.get("prose", 0)),
                "train": int(cat_train.get("prose", 0)),
                "val": int(cat_val.get("prose", 0)),
            },
            "by_brand": brand_stats,
            "pass1_vs_pass2": {
                "pass1_total": p1_tot,
                "pass2_added": p2_add,
                "pass2_updated": p2_upd,
                "pass2_removed": p2_rem,
                "final_total": p2_fin,
            },
        },
        "tiles": tile_summaries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def verify_dataset_integrity(
    out_dir: Path,
    specs: Sequence[OCRTileSpec],
    *,
    expected_val_sha256: Optional[str] = None,
    min_crop_dim: int = 6,
) -> Dict[str, Any]:
    """Verify crop existence, >=6px dimensions, frozen val byte-for-byte hash, and zero leakage."""
    va_jsonl = out_dir / "crops_val.jsonl"
    tr_jsonl = out_dir / "crops_train.jsonl"
    assert va_jsonl.is_file(), f"Missing {va_jsonl}"
    assert tr_jsonl.is_file(), f"Missing {tr_jsonl}"

    val_sha = _sha256_file(va_jsonl)
    if expected_val_sha256 is not None:
        assert val_sha == expected_val_sha256, (
            f"FROZEN VAL VIOLATION: crops_val.jsonl sha256 changed {expected_val_sha256} -> {val_sha}!"
        )

    missing_crops: List[str] = []
    small_crops: List[Tuple[str, int, int]] = []
    unreadable_crops: List[str] = []
    counts = {"train": 0, "val": 0}

    for split, jpath in (("train", tr_jsonl), ("val", va_jsonl)):
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            counts[split] += 1
            cp = REPO_ROOT / rec["image_path"]
            if not cp.is_file():
                missing_crops.append(rec["image_path"])
                continue
            img = cv2.imread(str(cp), cv2.IMREAD_GRAYSCALE)
            if img is None or img.size == 0:
                unreadable_crops.append(rec["image_path"])
                continue
            ch, cw = img.shape[:2]
            if cw < min_crop_dim or ch < min_crop_dim:
                small_crops.append((rec["image_path"], cw, ch))

    assert counts["val"] == 570, f"Frozen val box count must be 570, got {counts['val']}"
    assert not missing_crops, f"Found {len(missing_crops)} missing crops: {missing_crops[:5]}"
    assert not unreadable_crops, f"Found {len(unreadable_crops)} unreadable crops: {unreadable_crops[:5]}"
    assert not small_crops, f"Found {len(small_crops)} crops <{min_crop_dim}px: {small_crops[:10]}"

    # Re-verify every train tile in manifest against golden_eval + frozen val rects
    golden = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
    excl = golden["exclusions"]
    excl_ids = set(excl["all_excluded_tile_ids"])
    excl_shas = set(excl["excluded_image_sha256s"].keys())
    excl_rects = excl["exclusion_rects_by_brand"]

    val_specs = [s for s in specs if s.split == "val"]
    train_specs = [s for s in specs if s.split == "train"]
    for ts in train_specs:
        assert ts.tile_id not in excl_ids, f"LEAKAGE: {ts.tile_id} in excluded IDs"
        sha = _sha256_file(REPO_ROOT / ts.image_path)
        assert sha not in excl_shas, f"LEAKAGE: {ts.tile_id} matches excluded SHA-256"
        if ts.parent_bbox is not None:
            for er in excl_rects.get(ts.brand, []):
                if _rect_intersects(ts.parent_bbox, tuple(int(v) for v in er["pixel_bbox"])):
                    raise AssertionError(f"LEAKAGE: {ts.tile_id} overlaps golden rect {er['tile_id']}")
            for vs in val_specs:
                if vs.brand == ts.brand and vs.parent_bbox is not None:
                    if _rect_intersects(ts.parent_bbox, vs.parent_bbox):
                        raise AssertionError(f"LEAKAGE: {ts.tile_id} overlaps frozen val tile {vs.tile_id}")

    return {
        "verified": True,
        "train_crops": counts["train"],
        "val_crops": counts["val"],
        "val_jsonl_sha256": val_sha,
        "missing_crops": 0,
        "unreadable_crops": 0,
        "small_crops_lt_6px": 0,
        "zero_leakage_reverified": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate exhaustive 2-pass Gemini OCR dataset across Pioneer, Yamaha, Toshiba, and DIP IC tiles."
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="Output directory.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name.")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT))
    ap.add_argument("--workers", type=int, default=6, help="Parallel Gemini worker threads.")
    ap.add_argument("--timeout-ms", type=int, default=180_000, help="Per-request HTTP timeout in ms.")
    ap.add_argument("--thinking-level", default="MEDIUM", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"], help="Gemini thinking level.")
    ap.add_argument(
        "--expand-train",
        action="store_true",
        help="Incremental expansion mode: preserve all 10 frozen val tiles + 26 existing train tiles and extract +42 NEW train tiles (32 circuit + 10 prose/legend).",
    )
    ap.add_argument("--dry-run", action="store_true", help="Verify zero-leakage and print planned preserved vs extracted tiles without calling Gemini.")
    ap.add_argument("--verify-only", action="store_true", help="Verify existing dataset crop integrity, frozen val SHA-256, and zero-leakage.")
    ap.add_argument("--tiles", nargs="*", help="Optional subset of tile_ids to process.")
    ap.add_argument("--force-pass1", action="store_true", help="Re-run Pass 1 ignoring cache (never touches frozen val tiles under --expand-train).")
    ap.add_argument("--force-pass2", action="store_true", help="Re-run Pass 2 ignoring cache (never touches frozen val tiles under --expand-train).")
    ap.add_argument("--export-only", action="store_true", help="Rebuild crops/manifest/overlays from cached Pass-1/2 JSON.")
    ap.add_argument("--no-overlays", action="store_true", help="Skip rendering final audit overlays.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    va_jsonl_path = out_dir / "crops_val.jsonl"
    pre_val_sha256 = _sha256_file(va_jsonl_path) if va_jsonl_path.is_file() else None

    all_specs, leakage_audit = build_and_verify_tile_specs(include_expanded=args.expand_train)
    print(
        f"[zero-leakage OK] Verified {leakage_audit['train_tiles']} train "
        f"({leakage_audit['train_circuit_tiles']} circuit + {leakage_audit['train_prose_non_circuit_tiles']} prose/legend) "
        f"+ {leakage_audit['val_tiles']} frozen val tiles "
        f"(checked {leakage_audit['excluded_tile_ids_checked']} excl IDs, "
        f"{leakage_audit['excluded_sha256s_checked']} SHA-256s, "
        f"{leakage_audit['excluded_rects_checked']} golden exclusion rects -> 0px overlap).",
        flush=True,
    )

    if args.verify_only:
        rep = verify_dataset_integrity(out_dir, all_specs, expected_val_sha256=pre_val_sha256)
        print("[integrity OK]", json.dumps(rep, indent=2), flush=True)
        return

    existing_manifest_by_id: Dict[str, Dict[str, Any]] = {}
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for t in prev_manifest.get("tiles", []):
            existing_manifest_by_id[t["tile_id"]] = t

    selected = all_specs
    if args.tiles:
        wanted = set(args.tiles)
        selected = [s for s in all_specs if s.tile_id in wanted]
        if not selected:
            raise SystemExit(f"No matching tile_ids found for: {args.tiles}")

    preserved_results: List[Dict[str, Any]] = []
    to_extract: List[OCRTileSpec] = []

    for sp in selected:
        # ALWAYS freeze all 10 val tiles when they already exist on disk!
        if sp.split == "val":
            loaded = load_preserved_tile_result(sp, out_dir, existing_manifest_by_id)
            if loaded is not None:
                preserved_results.append(loaded)
                continue
            if args.expand_train:
                raise RuntimeError(f"Frozen val tile missing from disk under --expand-train: {sp.tile_id}")
        # In --expand-train mode, preserve already-completed train tiles intact unless --force-pass1/--force-pass2/--export-only
        if args.expand_train and not args.force_pass1 and not args.force_pass2 and not args.export_only:
            loaded = load_preserved_tile_result(sp, out_dir, existing_manifest_by_id)
            if loaded is not None:
                preserved_results.append(loaded)
                continue
        to_extract.append(sp)

    print(
        f"Plan: preserving {len(preserved_results)} existing tiles untouched "
        f"({sum(1 for r in preserved_results if r['split'] == 'val')} frozen val, "
        f"{sum(1 for r in preserved_results if r['split'] == 'train')} existing train) | "
        f"extracting {len(to_extract)} tiles via 2-pass Gemini "
        f"(model={args.model}, project={args.project}, workers={args.workers})...",
        flush=True,
    )

    if args.dry_run:
        for sp in to_extract:
            kind = "PROSE/HN" if sp.is_non_circuit else "CIRCUIT "
            print(f"  [EXTRACT] {kind} | {sp.brand:8s} | {sp.tile_id:38s} | {sp.stage}")
        return

    t_start = time.time()
    results: List[Dict[str, Any]] = list(preserved_results)
    errors: List[Dict[str, str]] = []

    def _job(spec: OCRTileSpec) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, str]]]:
        try:
            assert spec.split == "train" or not args.expand_train, f"Refusing to modify frozen val tile: {spec.tile_id}"
            res = process_one_tile(
                spec=spec,
                out_dir=out_dir,
                model=args.model,
                project=args.project,
                timeout_ms=args.timeout_ms,
                thinking_level=args.thinking_level,
                force_pass1=args.force_pass1,
                force_pass2=args.force_pass2,
                export_only=args.export_only,
                save_overlay=not args.no_overlays,
            )
            ori = res["by_orientation"]
            prose_n = int(res["by_category"].get("prose", 0))
            print(
                f"  [OK] {spec.split:5s} | {spec.brand:9s} | {spec.tile_id:36s} | "
                f"p1={res['pass1_count']:3d} -> final={res['final_count']:3d} "
                f"(+{res['pass2_added']:2d} ~{res['pass2_updated']:2d} -{res['pass2_removed']:2d}) | "
                f"H={ori['H']:3d} V={ori['V']:2d} Vd={ori['V_DOWN']:1d} sub={res['subscript_count']:2d} prose={prose_n:2d} | "
                f"[{res['pass1_s']:.1f}s / {res['pass2_s']:.1f}s]",
                flush=True,
            )
            return res, None
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"  [ERR] {spec.tile_id}: {msg}", flush=True)
            return None, {"tile_id": spec.tile_id, "error": msg}

    if to_extract:
        max_workers = max(1, min(args.workers, len(to_extract)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_job, sp) for sp in to_extract]
            for fut in as_completed(futs):
                res, err = fut.result()
                if res is not None:
                    results.append(res)
                if err is not None:
                    errors.append(err)

    elapsed = time.time() - t_start
    print(
        f"\nCompleted {len(results) - len(preserved_results)}/{len(to_extract)} new tiles "
        f"({len(preserved_results)} preserved, {len(errors)} errors) in {elapsed:.1f}s.",
        flush=True,
    )

    if errors:
        print("\nErrors encountered (manifest not overwritten — re-run to resume cached tiles):", json.dumps(errors, indent=2), flush=True)
        sys.exit(1)

    if not args.tiles and results:
        manifest = write_manifest_and_jsonls(
            out_dir,
            results,
            leakage_audit,
            model=args.model,
            project=args.project,
            preserve_val_jsonl=True,
            dataset_version="2.0.0" if args.expand_train else "1.0.0",
        )
        integrity = verify_dataset_integrity(out_dir, all_specs, expected_val_sha256=pre_val_sha256)
        s = manifest["summary"]
        print(
            f"\n=== DATASET SUMMARY ({out_dir / 'manifest.json'}) ===\n"
            f"  Version: {manifest['dataset_version']}\n"
            f"  Tiles  : {s['total_tiles']} ({s['train_tiles']} train [{s['train_circuit_tiles']} circuit + {s['train_prose_non_circuit_tiles']} prose] / {s['val_tiles']} frozen val)\n"
            f"  Boxes  : {s['total_boxes']} ({s['train_boxes']} train / {s['val_boxes']} frozen val)\n"
            f"  Orient : {s['by_orientation']} (train={s['by_orientation_train']}, val={s['by_orientation_val']})\n"
            f"  Cats   : {s['by_category']} (train={s['by_category_train']})\n"
            f"  Subs   : {s['subscript_count']}\n"
            f"  Nums   : {s['numbers_count']}\n"
            f"  Prose  : {s['prose_count']}\n"
            f"  Pass1->2: {s['pass1_vs_pass2']}\n"
            f"  Brands : {s['by_brand']}\n"
            f"  Integrity: {integrity}",
            flush=True,
        )


if __name__ == "__main__":
    main()
