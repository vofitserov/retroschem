#!/usr/bin/env python3
"""
Multi-Brand 1200ppi Schematic Tile Generator, 2-Pass Gemini-4-Neon Annotator,
and 23-Class YOLOv11n-Pose Label Distiller (`training/new_brand_tiles/`).

Covers 11 newly added 1200ppi vintage receiver schematics (100% disjoint from the
Frozen Golden Eval schematics Pioneer SX-550, Toshiba SA-725, and Yamaha CR-620):

  Train Pool (8 completely unseen receiver models — 40 curated tiles):
    - Pioneer: SX-626, SX-727, SX-750, SX-3700
    - Toshiba: SA-304, SA-400
    - Yamaha:  CR-600, CR-800

  Held-Out Validation Pool (3 completely separate unseen receiver models — 14 curated tiles):
    - Pioneer: SX-780
    - Toshiba: SA-500
    - Yamaha:  CR-1020

Key engineering guarantees:
  1. Sets `OPENCV_IO_MAX_IMAGE_PIXELS = 2**32` BEFORE importing `cv2` and disables PIL's
     decompression-bomb cap for 115–758 MP 1200ppi scans.
  2. Memory-lean single-schematic streaming: opens one huge scan at a time, slices its
     curated native crops, anti-aliases (`cv2.INTER_AREA`) to crisp ~1248–1280px tiles
     matching the YOLO-Pose + YOLO-Text + Electronics OCR scale sweet spot (~50–75px avg
     symbol box, ~24–38px text height), and frees memory (`gc.collect()`) before moving on.
  3. 100% model-level holdout verified programmatically:
       - Zero shared schematic between train and val
       - Zero shared schematic or image SHA-256 with `training/golden_eval/manifest.json`
  4. Parallel 2-Pass Gemini-4-Neon annotation (`ThreadPoolExecutor(max_workers=6)`):
     23-class schema (`res`, `varres`, `cap`, `polcap`, `varcap`, `ind`, `transformer`,
     `antenna`, `diode`, `zener`, `npn`, `pnp`, `njf`, `pjf`, `nmos`, `pmos`, `opamp`,
     `ic`, `voltage`, `gnd`, `cap_plus`) with RefDes, value, part number, AND explicit
     per-coil `coil_has_middle_tap: bool` & `coil_pin_count: 2|3|4` metadata!
  5. Clean 23-class YOLOv11n-pose `.txt` label distillation (`labels/{train,val}/`) +
     visual overlays (`overlays/`) + QC mosaics (`mosaic_new_train.png`, `mosaic_new_val.png`).
"""

from __future__ import annotations

import os

# MUST be set BEFORE importing cv2 to handle 300-758 MP 1200ppi schematic scans!
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**32)

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vector_decomp.cap_polarity_detector import detect_capacitor_plus_marks
from backend.vector_decomp.coil_pin_detector import refine_coil_ports_and_taps
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_PIN_COUNT,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
    NUM_KEYPOINTS,
    VisionDetection,
)
from training.distill_yamaha_labels import (
    Box,
    Kpt,
    _best_exit,
    _count_cardinal_wire_arms,
    _extract_black_ink_mask,
    _fmt_yolo,
    _inside_frac,
    _iou,
    _match_teacher,
    _probe_side_wire_exits,
    _refine_and_keypoint_object,
    _save_mosaic,
    _teacher_kpts_valid,
)
from training.generate_yamaha_tiles import CLASS_COLORS_BGR as BASE_COLORS_BGR
from training.generate_yamaha_tiles import YamahaObject, _build_client

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "new_brand_tiles"
GOLDEN_MANIFEST_PATH = REPO_ROOT / "training" / "golden_eval" / "manifest.json"
DEFAULT_PROJECT = "vofitserov-retroschem-test"
DEFAULT_MODEL = "gemini-4-neon"

# Extended 23-class color palette (BGR)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    **BASE_COLORS_BGR,
    "varres": (255, 140, 0),      # vivid azure-blue
    "varcap": (200, 210, 0),      # bright cyan-teal
    "cap_plus": (0, 215, 255),    # bright gold-yellow
}


# ---------------------------------------------------------------------------
# Schematic Registry (11 New 1200ppi Schematics: 8 Train + 3 Held-Out Val)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SchematicSource:
    schematic_id: str
    brand: Literal["pioneer", "toshiba", "yamaha"]
    model_name: str
    split: Literal["train", "val"]
    rel_path: str
    rotate_ccw: int = 0
    default_out_w: int = 1280


SCHEMATIC_SOURCES: Dict[str, SchematicSource] = {
    # === TRAIN POOL (8 unseen receiver schematics) ===
    "pioneer_sx626": SchematicSource(
        "pioneer_sx626", "pioneer", "Pioneer SX-626", "train",
        "schematics/pioneer_sx626.png", rotate_ccw=0, default_out_w=1260,
    ),
    "pioneer_sx727": SchematicSource(
        "pioneer_sx727", "pioneer", "Pioneer SX-727", "train",
        "schematics/pioneer_sx727.png", rotate_ccw=0, default_out_w=1248,
    ),
    "pioneer_sx750": SchematicSource(
        "pioneer_sx750", "pioneer", "Pioneer SX-750", "train",
        "schematics/pioneer_sx750.png", rotate_ccw=0, default_out_w=1260,
    ),
    "pioneer_sx3700": SchematicSource(
        "pioneer_sx3700", "pioneer", "Pioneer SX-3700", "train",
        "schematics/pioneer_sx3700.jpg", rotate_ccw=0, default_out_w=1280,
    ),
    "toshiba_sa304": SchematicSource(
        "toshiba_sa304", "toshiba", "Toshiba SA-304", "train",
        "schematics/toshiba_sa304.png", rotate_ccw=0, default_out_w=1280,
    ),
    "toshiba_sa400": SchematicSource(
        "toshiba_sa400", "toshiba", "Toshiba SA-400", "train",
        "schematics/toshiba_sa400.png", rotate_ccw=0, default_out_w=1280,
    ),
    "yamaha_cr600": SchematicSource(
        "yamaha_cr600", "yamaha", "Yamaha CR-600", "train",
        "schematics/yamaha_cr600.png", rotate_ccw=0, default_out_w=1260,
    ),
    "yamaha_cr800": SchematicSource(
        "yamaha_cr800", "yamaha", "Yamaha CR-800", "train",
        "schematics/yamaha_cr800.png", rotate_ccw=0, default_out_w=1260,
    ),
    # === HELD-OUT VALIDATION POOL (3 completely separate unseen receiver models) ===
    "pioneer_sx780": SchematicSource(
        "pioneer_sx780", "pioneer", "Pioneer SX-780", "val",
        "schematics/pioneer_sx780.png", rotate_ccw=0, default_out_w=1280,
    ),
    "toshiba_sa500": SchematicSource(
        "toshiba_sa500", "toshiba", "Toshiba SA-500", "val",
        "schematics/toshiba_sa500.png", rotate_ccw=0, default_out_w=1280,
    ),
    "yamaha_cr1020": SchematicSource(
        "yamaha_cr1020", "yamaha", "Yamaha CR-1020", "val",
        "schematics/yamaha_cr1020.png", rotate_ccw=0, default_out_w=1260,
    ),
}


@dataclass(frozen=True)
class NewTileSpec:
    tile_id: str
    schematic_id: str
    brand: Literal["pioneer", "toshiba", "yamaha"]
    split: Literal["train", "val"]
    hard_negative: bool
    coil_rich: bool
    stage: str
    x: int
    y: int
    w: int
    h: int
    out_w: int = 1280
    notes: str = ""


# ---------------------------------------------------------------------------
# 54 Curated High-Value Tiles (40 Train across 8 sheets + 14 Val across 3 sheets)
# ---------------------------------------------------------------------------

CURATED_TILE_SPECS: List[NewTileSpec] = [
    # ==================== TRAIN: Pioneer SX-626 (6 tiles) ====================
    NewTileSpec(
        "pioneer_sx626_tr_01_rf_frontend", "pioneer_sx626", "pioneer", "train",
        False, True, "rf_frontend", 5450, 3450, 3100, 2480, 1260,
        "FM Front-End Q1 3SK45, Q3 2SC535, T1 middle-tapped coil, T4 coil, L5 2.2uH, TC1/VC1/TC4/VC4 varcaps",
    ),
    NewTileSpec(
        "pioneer_sx626_tr_02_rf_mix_if", "pioneer_sx626", "pioneer", "train",
        False, True, "rf_if", 8300, 3450, 3200, 2560, 1260,
        "FM Mixer Q2 2SC535, T2/T3 coupled RF coils, L2 22uH, Q4 HA1201, ceramic filters, L6 2.2uH",
    ),
    NewTileSpec(
        "pioneer_sx626_tr_03_mpx_if_coils", "pioneer_sx626", "pioneer", "train",
        False, True, "mpx_if", 9450, 6450, 3850, 3700, 1386,
        "Full Q7 HA1142 14-pin DIP IC (complete body & pins), T7/T8/T9 IF/MPX coils/transformers, VR1 trimpot, D4/D5 diodes, surrounding R/C",
    ),
    NewTileSpec(
        "pioneer_sx626_tr_04_pwr_amp", "pioneer_sx626", "pioneer", "train",
        False, False, "power_amp", 23200, 10200, 3800, 3040, 1260,
        "Power Amp AWH-002 upper ch: 2SC732, 2SC497, 2SA497, 2SC793, STV-3 diode, VR trimpots, polcaps",
    ),
    NewTileSpec(
        "pioneer_sx626_tr_05_psu_reg", "pioneer_sx626", "pioneer", "train",
        False, False, "power_supply", 22500, 4850, 3600, 2880, 1260,
        "Power Supply AWR-028: 2SC945, 2SD313P, WZ-140 zener, SR3AM/SIB01 diode bridges, polcaps",
    ),
    NewTileSpec(
        "pioneer_sx626_tr_hn01_notes", "pioneer_sx626", "pioneer", "train",
        True, False, "hard_negative_notes", 1800, 20050, 4600, 2750, 1260,
        "Hard negative: bottom-left NOTES / RESISTORS / CAPACITORS text block",
    ),

    # ==================== TRAIN: Pioneer SX-727 (3 tiles) ====================
    NewTileSpec(
        "pioneer_sx727_tr_01_ant_balun", "pioneer_sx727", "pioneer", "train",
        False, True, "rf_antenna", 3650, 2450, 2600, 2080, 1248,
        "AM Ferrite Antenna dual coils + FM 300/75 balun transformer + 100uH coil + VC1..VC3 varcaps",
    ),
    NewTileSpec(
        "pioneer_sx727_tr_02_psu_xfmr", "pioneer_sx727", "pioneer", "train",
        False, False, "power_supply", 11800, 3700, 2900, 2320, 1248,
        "AC Power Supply multi-tap transformer + fuses + AC outlets + 6800/50 filter polcaps",
    ),
    NewTileSpec(
        "pioneer_sx727_tr_hn01_notes", "pioneer_sx727", "pioneer", "train",
        True, False, "hard_negative_notes", 9400, 9450, 4100, 2250, 1248,
        "Hard negative: RESISTORS / CAPACITORS / OTHER SWITCHES legend notes (pure text, 0 components)",
    ),

    # ==================== TRAIN: Pioneer SX-750 (6 tiles) ====================
    NewTileSpec(
        "pioneer_sx750_tr_01_rf_frontend", "pioneer_sx750", "pioneer", "train",
        False, True, "rf_frontend", 2600, 2050, 2100, 1680, 1260,
        "FM Front-End Q1 3SK45, T1 middle-tapped coil, TC1/VC1/TC3/VC3 varcaps, T2/T3 coupled coils, L1 22uH",
    ),
    NewTileSpec(
        "pioneer_sx750_tr_02_rf_osc_if", "pioneer_sx750", "pioneer", "train",
        False, True, "rf_if", 4150, 2050, 2200, 1760, 1260,
        "Q2 2SC535, Q3 2SC717, T4 osc coil, T5 shielded IF transformer, L2 22uH, Q4 HA1201",
    ),
    NewTileSpec(
        "pioneer_sx750_tr_03_phono_opamp", "pioneer_sx750", "pioneer", "train",
        False, False, "phono_eq", 2750, 5950, 2200, 1850, 1260,
        "Phono EQ BOTH full Q9 & Q10 TA7136P triangular op-amps, WZ-192/WZ-210 zeners, RIAA passives & polcaps",
    ),
    NewTileSpec(
        "pioneer_sx750_tr_04_psu_protect", "pioneer_sx750", "pioneer", "train",
        False, False, "power_supply", 11200, 5000, 2400, 1920, 1260,
        "PSU & Protection AWR-099: 2SC1649/2SA823/2SC1166, 1S1554/1S1555 diodes, WZ-140/WZ-240 zeners",
    ),
    NewTileSpec(
        "pioneer_sx750_tr_05_pwr_amp", "pioneer_sx750", "pioneer", "train",
        False, False, "power_amp", 11100, 8250, 2500, 2000, 1260,
        "Power Amp AWH-046: 2SA798, 2SC1438, 2SD357, 2SB527, STV4H, VR trimpots, output coil",
    ),
    NewTileSpec(
        "pioneer_sx750_tr_hn01_switches", "pioneer_sx750", "pioneer", "train",
        True, False, "hard_negative_notes", 2050, 8750, 3900, 2400, 1260,
        "Hard negative: SWITCHES / RESISTORS / CAPACITORS / NOTES legend block",
    ),

    # ==================== TRAIN: Pioneer SX-3700 (6 tiles) ====================
    NewTileSpec(
        "pioneer_sx3700_tr_01_rf_frontend", "pioneer_sx3700", "pioneer", "train",
        False, True, "rf_frontend", 3450, 1750, 2500, 2000, 1280,
        "FM Front-End Q1 3SK73, L1/L2 (middle-tapped), L3/L4 (middle-tapped), VC1/TC1/VC2, Q7 2SK61, Q8 2SC461",
    ),
    NewTileSpec(
        "pioneer_sx3700_tr_02_rf_osc_if", "pioneer_sx3700", "pioneer", "train",
        False, True, "rf_if", 5050, 2150, 2500, 2000, 1280,
        "Q2 2SC535, L5/L6 2.2uH, L9 middle-tapped osc coil, TC3/VC3 varcaps, D1 1SV69, T1 IF transformer",
    ),
    NewTileSpec(
        "pioneer_sx3700_tr_03_if_mpx_ic", "pioneer_sx3700", "pioneer", "train",
        False, True, "if_mpx", 11250, 2000, 2600, 2080, 1280,
        "FM IF/Detector Q5 PA3001-A 16-pin DIP IC + T4 discriminator transformer + coils + passives",
    ),
    NewTileSpec(
        "pioneer_sx3700_tr_04_pwr_amp", "pioneer_sx3700", "pioneer", "train",
        False, False, "power_amp", 22550, 3450, 2500, 2000, 1280,
        "Power Amp discrete NPN/PNP driver & output pairs + VR bias trimpots + diodes + polcaps",
    ),
    NewTileSpec(
        "pioneer_sx3700_tr_05_psu_bridge", "pioneer_sx3700", "pioneer", "train",
        False, False, "power_supply", 23800, 1500, 2600, 2080, 1280,
        "PSU SR3AM diode bridge, zeners, regulator transistors, filter polcaps",
    ),
    NewTileSpec(
        "pioneer_sx3700_tr_hn01_notes", "pioneer_sx3700", "pioneer", "train",
        True, False, "hard_negative_notes", 28450, 7250, 3600, 3100, 1280,
        "Hard negative: right-side RESISTORS / CAPACITORS / VOLTAGE / SWITCHES legend block",
    ),

    # ==================== TRAIN: Toshiba SA-304 (5 tiles) ====================
    NewTileSpec(
        "toshiba_sa304_tr_01_rf_frontend", "toshiba_sa304", "toshiba", "train",
        False, True, "rf_frontend", 1150, 1550, 2250, 1800, 1280,
        "FM Front-End TR01/TR02 2SK19, L01 transformer, L02 middle-tapped coil, L04 coil, IT01, VC01 varcaps",
    ),
    NewTileSpec(
        "toshiba_sa304_tr_02_if_disc", "toshiba_sa304", "toshiba", "train",
        False, True, "if_detector", 6750, 1550, 2300, 1840, 1280,
        "FM IF Amp TR05/TR06, IT01/IT02 IF transformers, D01/D02 1N60 ratio detector diodes, gnd combs",
    ),
    NewTileSpec(
        "toshiba_sa304_tr_03_mpx_coils", "toshiba_sa304", "toshiba", "train",
        False, True, "mpx", 9850, 1550, 2550, 2040, 1280,
        "MPX TR07/TR08, T03/T04/T05/T06 MPX coils/transformers, D05..D12 1S1555 diode ring",
    ),
    NewTileSpec(
        "toshiba_sa304_tr_04_am_coils", "toshiba_sa304", "toshiba", "train",
        False, True, "am_if", 4350, 3950, 2350, 1880, 1280,
        "AM MIX/IF TR15/TR16/TR17, IT03/IT04/IT05 AM IF transformers + coils + L01 choke",
    ),
    NewTileSpec(
        "toshiba_sa304_tr_05_pwr_amp", "toshiba_sa304", "toshiba", "train",
        False, False, "power_amp", 13650, 6250, 2350, 1880, 1280,
        "Power Amp CCT-PA-C02: complementary NPN/PNP driver & output pairs, VR trimpots, polcaps",
    ),

    # ==================== TRAIN: Toshiba SA-400 (5 tiles) ====================
    NewTileSpec(
        "toshiba_sa400_tr_01_rf_frontend", "toshiba_sa400", "toshiba", "train",
        False, True, "rf_frontend", 4500, 1750, 2550, 2040, 1280,
        "FM Front-End TR101 2SK19-Y, L101 xfmr, L102 middle-tapped coil w/ vertical slug arrow, L104 coil, CT1 varcaps",
    ),
    NewTileSpec(
        "toshiba_sa400_tr_02_if_ic", "toshiba_sa400", "toshiba", "train",
        False, True, "if_ic", 8650, 1650, 2600, 2080, 1280,
        "TR-7046P IC + IT202/IT204/IT205 IF transformers + L203 coil + TR202 2SC941",
    ),
    NewTileSpec(
        "toshiba_sa400_tr_03_mpx_ic", "toshiba_sa400", "toshiba", "train",
        False, True, "mpx_ic", 12350, 1950, 2600, 2080, 1280,
        "TA-7054P MPX IC + T301/T302/T303 MPX transformers/coils + D201/D202 diodes",
    ),
    NewTileSpec(
        "toshiba_sa400_tr_04_psu_bridge", "toshiba_sa400", "toshiba", "train",
        False, False, "power_supply", 7750, 9600, 2800, 2240, 1280,
        "Power Supply SPLY-10: PT-7018 AC transformer + D801/D802 diode bridges + filter polcaps",
    ),
    NewTileSpec(
        "toshiba_sa400_tr_hn01_sp_term", "toshiba_sa400", "toshiba", "train",
        True, False, "hard_negative_conn", 15900, 9550, 2900, 2400, 1280,
        "Hard negative: SPEAKER TERMINAL Section DTE, DSE, Model switch/terminal block",
    ),

    # ==================== TRAIN: Yamaha CR-600 (4 tiles) ====================
    NewTileSpec(
        "yamaha_cr600_tr_01_rf_frontend", "yamaha_cr600", "yamaha", "train",
        False, True, "rf_frontend", 1750, 1600, 1650, 1320, 1260,
        "Front-End FL523U: 3SK40, LA middle-tapped coil, GE30007 balun, GE00005 AM ferrite xfmr, VC/TC varcaps",
    ),
    NewTileSpec(
        "yamaha_cr600_tr_02_tuner_if", "yamaha_cr600", "yamaha", "train",
        False, True, "if_amp", 4700, 1700, 1750, 1400, 1260,
        "Tuner IF TR101..TR105, IF transformers T101/T102, L101, D101..D103, Yamaha 4-tooth gnd combs",
    ),
    NewTileSpec(
        "yamaha_cr600_tr_03_main_amp", "yamaha_cr600", "yamaha", "train",
        False, False, "power_amp", 7500, 5650, 1800, 1440, 1260,
        "Main Power Amp LC63111: differential + driver + output NPN/PNP pairs, VR trimpots, L701 output coil",
    ),
    NewTileSpec(
        "yamaha_cr600_tr_hn01_wire_colors", "yamaha_cr600", "yamaha", "train",
        True, False, "hard_negative_legend", 10750, 5150, 1550, 2200, 1260,
        "Hard negative: WIRE COLOR ABBREVIATIONS arrow legend table",
    ),

    # ==================== TRAIN: Yamaha CR-800 (5 tiles) ====================
    NewTileSpec(
        "yamaha_cr800_tr_01_rf_frontend", "yamaha_cr800", "yamaha", "train",
        False, True, "rf_frontend", 1450, 1450, 2200, 1760, 1280,
        "RF Front-End FL422J: TR1..TR3 3SK40, LA middle-tapped coil, LR1/LR2 slug coils, LO osc coil, VC varcaps",
    ),
    NewTileSpec(
        "yamaha_cr800_tr_02_am_tuner", "yamaha_cr800", "yamaha", "train",
        False, True, "am_tuner", 7900, 4100, 2100, 1680, 1260,
        "AM Tuner NA06410: TR301..TR306, AM IF transformers & coils, D301..D303 diodes, gnd combs",
    ),
    NewTileSpec(
        "yamaha_cr800_tr_03_phono_eq", "yamaha_cr800", "yamaha", "train",
        False, False, "phono_eq", 2100, 3600, 1950, 1560, 1260,
        "Phono EQ NA06411: TR401..TR408 discrete transistors, RIAA passives, polcaps + cap_plus, D401",
    ),
    NewTileSpec(
        "yamaha_cr800_tr_04_main_amp", "yamaha_cr800", "yamaha", "train",
        False, False, "power_amp", 10800, 7400, 2200, 1760, 1260,
        "Main Power Amp NA06408: complementary NPN/PNP driver & output pairs, VR701/VR702, D702 WZ-120 zener",
    ),
    NewTileSpec(
        "yamaha_cr800_tr_05_psu_reg", "yamaha_cr800", "yamaha", "train",
        False, False, "power_supply", 12450, 3900, 2000, 1600, 1260,
        "Power Supply NA06407: TR801..TR806, D801..D811 diode bridges & zeners, filter polcaps",
    ),

    # ==================== HELD-OUT VAL: Pioneer SX-780 (5 tiles) ====================
    NewTileSpec(
        "pioneer_sx780_val_01_rf_frontend", "pioneer_sx780", "pioneer", "val",
        False, True, "rf_frontend", 5600, 2550, 2400, 1920, 1280,
        "FM Front-End Q1 3SK59, L1/L2 (middle-tapped), L3/L4 (middle-tapped), L5 osc coil, L6 2.2uH, VC/TC varcaps",
    ),
    NewTileSpec(
        "pioneer_sx780_val_02_if_mpx_ic", "pioneer_sx780", "pioneer", "val",
        False, True, "if_mpx", 10000, 4050, 3450, 2200, 1600,
        "Full Q5 PA3001-A 16-pin DIP IC (all 16 pins + body) + T2 discriminator transformer + L7 coil + VR1 trimpot + D1/D2 diodes + surrounding R/C",
    ),
    NewTileSpec(
        "pioneer_sx780_val_03_phono_opamp", "pioneer_sx780", "pioneer", "val",
        False, False, "phono_eq", 16800, 2450, 2700, 2750, 1382,
        "Phono/AF Amp BOTH full Q1 & Q2 HA1457 triangular op-amps + RIAA R/C/polcaps + gnds",
    ),
    NewTileSpec(
        "pioneer_sx780_val_04_pwr_amp", "pioneer_sx780", "pioneer", "val",
        False, False, "power_amp", 23400, 2400, 2500, 2000, 1280,
        "Power Amp discrete driver NPN/PNP pairs + STK-0050 stage + VR trimpots + diodes",
    ),
    NewTileSpec(
        "pioneer_sx780_val_hn01_switches", "pioneer_sx780", "pioneer", "val",
        True, False, "hard_negative_notes", 5200, 9600, 4800, 2100, 1280,
        "Hard negative: bottom SWITCHES / RESISTORS / CAPACITORS legend block",
    ),

    # ==================== HELD-OUT VAL: Toshiba SA-500 (4 tiles) ====================
    NewTileSpec(
        "toshiba_sa500_val_01_rf_frontend", "toshiba_sa500", "toshiba", "val",
        False, True, "rf_frontend", 1950, 2050, 2450, 1960, 1280,
        "FM Front-End TR01 3SK35-GR, L01 middle-tapped coil, L02 middle-tapped coil, L03 coil, VC01 varcaps, 2SC785",
    ),
    NewTileSpec(
        "toshiba_sa500_val_02_if_am_coils", "toshiba_sa500", "toshiba", "val",
        False, True, "if_amp", 5600, 2050, 2400, 1920, 1280,
        "FM/AM IF Amp TR03..TR05, L04/L05/L06 chokes, IT01..IT03 IF transformers, D01..D04 1S1555 diodes",
    ),
    NewTileSpec(
        "toshiba_sa500_val_03_driver_amp", "toshiba_sa500", "toshiba", "val",
        False, False, "power_amp", 11200, 7700, 2500, 2000, 1280,
        "Driver/Power Amp CCT-AF-C04: 2SA561/2SC497/2SA497 complementary pairs, VR trimpots, D01..D04, polcaps",
    ),
    NewTileSpec(
        "toshiba_sa500_val_hn01_switches", "toshiba_sa500", "toshiba", "val",
        True, False, "hard_negative_notes", 16650, 9550, 2400, 2600, 1280,
        "Hard negative: bottom-right S1..S12 SELECTOR SW legend text block",
    ),

    # ==================== HELD-OUT VAL: Yamaha CR-1020 (5 tiles) ====================
    NewTileSpec(
        "yamaha_cr1020_val_01_rf_frontend", "yamaha_cr1020", "yamaha", "val",
        False, True, "rf_frontend", 2600, 3150, 2750, 2100, 1320,
        "Pack C Board TR1 3SK45, LA middle-tapped coil, LR1 coil, LR2 & LO middle-tapped coils w/ arrows, VC/TC varcaps",
    ),
    NewTileSpec(
        "yamaha_cr1020_val_02_if_ic", "yamaha_cr1020", "yamaha", "val",
        False, True, "if_ic", 7500, 3350, 2350, 1880, 1260,
        "Tuner IF: IC101/IC102 uPC577H, IC103 TA7136P, IF coils/transformers, ceramic filters, gnd combs",
    ),
    NewTileSpec(
        "yamaha_cr1020_val_03_main_amp", "yamaha_cr1020", "yamaha", "val",
        False, False, "power_amp", 15600, 3150, 2400, 1920, 1260,
        "Main C. Board-R: complementary NPN/PNP driver & output pairs, VR trimpots, D602 HZ-6C zener, polcaps",
    ),
    NewTileSpec(
        "yamaha_cr1020_val_04_psu_reg", "yamaha_cr1020", "yamaha", "val",
        False, False, "power_supply", 15400, 11800, 2400, 1920, 1260,
        "Power Supply C. Board-1: TR701..TR715 regulators, D713..D717 diodes & HZ-12 zeners, polcaps",
    ),
    NewTileSpec(
        "yamaha_cr1020_val_hn01_legend", "yamaha_cr1020", "yamaha", "val",
        True, False, "hard_negative_legend", 4600, 15600, 5600, 2200, 1260,
        "Hard negative: bottom RESISTORS / CAPACITORS / WIRE COLOR ABBREVIATIONS legend block",
    ),
]


# ---------------------------------------------------------------------------
# 23-Class Gemini Structured Schemas (with Coil Middle-Tap & Pin Count!)
# ---------------------------------------------------------------------------

ComponentClass23 = Literal[
    "res",
    "varres",
    "cap",
    "polcap",
    "varcap",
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
    "cap_plus",
]


class SchematicObject23(BaseModel):
    cls: ComponentClass23 = Field(description="Exact 23-class YOLO component class name.")
    ymin: int = Field(description="Tight bounding box top Y in [0..1000].")
    xmin: int = Field(description="Tight bounding box left X in [0..1000].")
    ymax: int = Field(description="Tight bounding box bottom Y in [0..1000].")
    xmax: int = Field(description="Tight bounding box right X in [0..1000].")
    refdes: Optional[str] = Field(
        default=None,
        description="Nearby reference designator if legible (e.g. R1, C12, L01, T1, Q1, TR01, VR1, TC1, VC1, D1, IC101).",
    )
    value: Optional[str] = Field(
        default=None,
        description="Component value/rating if legible (e.g. 4.7K, 100P, 0.01, 47/25, 2.2uH, 100K-B).",
    )
    part_number: Optional[str] = Field(
        default=None,
        description="Semiconductor/IC part number if legible (e.g. 3SK45, 2SC535, HA1137, TA7136P, WZ-140, 1S1555).",
    )
    coil_has_middle_tap: Optional[bool] = Field(
        default=None,
        description=(
            "REQUIRED for every `ind` (set null for non-`ind`): true ONLY if a genuine perpendicular "
            "electrical wire tap connects to an interior loop between the two coil ends; false for a "
            "standard 2-pin end-connected coil. Parallel ferrite core bars or diagonal tuning arrows are NOT middle taps!"
        ),
    )
    coil_pin_count: Optional[int] = Field(
        default=None,
        description=(
            "REQUIRED for every `ind` (set null for non-`ind`): integer 2, 3, or 4 giving total electrical "
            "wire terminals on this coil (2 = standard end-to-end coil, 3 = single middle-tapped coil, "
            "4 = double-tapped coil)."
        ),
    )


class Pass1Annotation23(BaseModel):
    summary: str = Field(description="One-sentence summary of the circuit stage shown in this tile.")
    objects: List[SchematicObject23] = Field(
        description="Complete list of every visible electronic component symbol and capacitor '+' polarity mark in this tile."
    )


class Pass2Annotation23(BaseModel):
    audit_summary: str = Field(
        description="Brief audit summary of what was added, removed, reclassified, tightened, or coil-tap-verified vs Pass 1."
    )
    added_count: int = Field(description="Number of missed components added in Pass 2.")
    removed_count: int = Field(description="Number of false-positive Pass 1 boxes removed in Pass 2.")
    reclassified_count: int = Field(description="Number of Pass 1 boxes whose class was corrected in Pass 2.")
    adjusted_count: int = Field(description="Number of Pass 1 boxes whose bbox coordinates were tightened/shifted in Pass 2.")
    objects: List[SchematicObject23] = Field(
        description="Complete, final verified list of EVERY component symbol and `cap_plus` mark in this tile."
    )


def _sanitize_objects_23(objs: Sequence[SchematicObject23]) -> List[SchematicObject23]:
    cleaned: List[SchematicObject23] = []
    for o in objs:
        y0 = max(0, min(1000, int(min(o.ymin, o.ymax))))
        y1 = max(0, min(1000, int(max(o.ymin, o.ymax))))
        x0 = max(0, min(1000, int(min(o.xmin, o.xmax))))
        x1 = max(0, min(1000, int(max(o.xmin, o.xmax))))
        min_dim = 3 if o.cls == "cap_plus" else 4
        if (x1 - x0) < min_dim or (y1 - y0) < min_dim:
            continue
        has_tap = o.coil_has_middle_tap if o.cls == "ind" else None
        pin_cnt = o.coil_pin_count if o.cls == "ind" else None
        if o.cls == "ind":
            if pin_cnt is not None:
                pin_cnt = max(2, min(4, int(pin_cnt)))
            if has_tap is None:
                has_tap = bool(pin_cnt is not None and pin_cnt >= 3)
            if pin_cnt is None:
                pin_cnt = 3 if has_tap else 2
            elif has_tap and pin_cnt < 3:
                pin_cnt = 3
            elif not has_tap and pin_cnt > 2:
                has_tap = True
        cleaned.append(
            SchematicObject23(
                cls=o.cls,
                ymin=y0,
                xmin=x0,
                ymax=y1,
                xmax=x1,
                refdes=(o.refdes.strip() if o.refdes else None) or None,
                value=(o.value.strip() if o.value else None) or None,
                part_number=(o.part_number.strip() if o.part_number else None) or None,
                coil_has_middle_tap=has_tap,
                coil_pin_count=pin_cnt,
            )
        )
    return cleaned


# ---------------------------------------------------------------------------
# 23-Class Brand-Aware Pass-1 & Pass-2 Prompts
# ---------------------------------------------------------------------------

BRAND_STYLE_NOTES: Dict[str, str] = {
    "pioneer": (
        "Pioneer 1970s service manual style: chassis ground is a 3-tooth diagonal comb (`⏚`) or downward earth triangle; "
        "electrolytic `polcap` has one curved or thick hatched/hollow plate + `+` mark; variable resistors (`VR*`) have a wiper arrow; "
        "variable/trimmer capacitors (`VC*`, `TC*`) have a diagonal arrow or T-bar across the capacitor plates; "
        "DIP ICs (`HA1137`, `HA1138`, `HA1142`, `PA3001`, `PA1001`) are wide black rectangles; op-amps (`TA7136P`, `HA1457`) are triangles; "
        "dual-gate MOSFETs (`3SK45`, `3SK59`, `3SK73`) are `nmos`; JFETs (`2SK61`, `2SK30`) are `njf`; "
        "ignore boxed DC voltage callouts (`[12.8]`, `[8.7]`), ceramic filters (`F1`, `F2`), switches (`S1..S9`), fuses, meters, jacks, lamps, and dashed module borders."
    ),
    "toshiba": (
        "Toshiba 1970s monochrome service manual style: chassis ground is a 3-tooth diagonal comb (`⏚`) — ALWAYS `gnd`, NEVER `antenna`; "
        "electrolytic `polcap` has one thick/hatched plate + `+` mark; variable resistors (`VR*`) have a wiper arrow (`varres`); "
        "variable/trimmer capacitors (`VC01`, `CT1`, `TC*`) have a diagonal arrow (`varcap`); "
        "rectangular ICs (`TR-7046P`, `TA-7054P`, `TA7060`) are ONE unified `ic` box; dual-gate MOSFETs (`3SK35`) are `nmos`; JFETs (`2SK19`) are `njf`; "
        "watch closely for RF front-end coils (`L01`, `L02`, `L102`) with genuine perpendicular middle taps vs parallel vertical ferrite tuning slug arrows!"
    ),
    "yamaha": (
        "Yamaha 1970s service manual style: chassis ground is a 4-tooth diagonal comb (`⏚`) — ALWAYS `gnd`, NEVER `antenna`; "
        "electrolytic `polcap` has one dark filled/hatched block plate + thin bar + `+` mark; variable resistors (`VR*`) are `varres`; "
        "variable/trimmer capacitors (`VC*`, `TC*`) are `varcap`; rectangular ICs (`uPC577H`, `LA3350`) are ONE unified `ic` box; "
        "triangular op-amps (`TA7136P`) are `opamp`; dual-gate MOSFETs (`3SK40`, `3SK45`) are `nmos`; "
        "ignore tiny Yamaha part-type marker icons (`◎`, `◉`, `△`, `▲`, `□`, `☒`), ceramic filters (`CF*`), switches, fuses, meters, jacks, and dashed shield outlines."
    ),
}

PASS1_PROMPT_TEMPLATE = """You are an expert vintage electronics schematic annotator labeling a crisp anti-aliased tile from a {model_name} stereo receiver service manual for 23-class YOLOv11n-pose training.

Coordinates: Return tight bounding boxes `[ymin, xmin, ymax, xmax]` as integers in `[0..1000]` where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right.

BRAND NOTES ({brand_upper}):
{brand_notes}

STRICT 23-CLASS RULES (annotate ALL 21 component/symbol classes below; do NOT label wire junctions or crossings):
1. `res` vs `varres`:
   - `res`: Fixed zig-zag resistor (`R*`). Tight box around the zig-zag body only (exclude text).
   - `varres`: Variable resistor / potentiometer / trimpot (`VR*`) with a wiper arrow touching or crossing the zig-zag body! Tight box covering zig-zag + wiper arrow.
2. `cap` vs `polcap` vs `varcap` + `cap_plus`:
   - `cap`: Plain fixed non-polarized 2-bar capacitor (`||` or `=`).
   - `varcap`: Variable or trimmer capacitor (`VC*`, `TC*`, `CT*`) with a diagonal arrow or trimmer T-bar crossing the plates!
   - `polcap`: Polarized electrolytic capacitor (thick/curved/hatched/shaded plate + thin bar, usually with a `+` sign and rating like `47/25`, `100/16`, `220/35`, `10/35`, `1/50`).
   - `cap_plus`: EVERY small `+` polarity sign printed right next to a `polcap`! Draw a tight box around the `+` glyph itself (exclude nearby letters/numbers).
3. `ind` vs `transformer` (**CRITICAL COIL-TAP AUDIT!**):
   - `ind`: Single-winding coil / choke / RF coil (`L*`, `LA`, `LR1`, `LR2`, `LO`, single-winding `T1`, `T4`). Tight box covering the coil loops (include closely attached core bar/slug arrow if part of the symbol, exclude distant text).
     - **REQUIRED FOR EVERY `ind`**: Set `coil_has_middle_tap` (`true` or `false`) and `coil_pin_count` (`2`, `3`, or `4`)!
     - `coil_has_middle_tap: true` (`coil_pin_count: 3` or `4`) ONLY when a **genuine electrical wire** connects directly to an interior loop between the two outer ends of the coil and exits perpendicular to the coil axis (e.g., tapped RF tank / antenna / oscillator coil)!
     - `coil_has_middle_tap: false` (`coil_pin_count: 2`) for standard 2-pin end-connected coils! A parallel ferrite/iron core bar beside the loops or a diagonal/vertical tuning-slug arrow is **NOT** a middle tap!
   - `transformer`: TWO or more magnetically coupled coil windings drawn side-by-side (RF/IF coupled transformers `T2/T3`, `IT01..IT05`, `T201`, balun transformers `GE30007`, AM ferrite dual-winding transformers, AC power transformers). Draw ONE tight box covering the coupled windings together. (Set `coil_has_middle_tap: null, coil_pin_count: null`.)
4. `diode` vs `zener`:
   - `diode`: Triangle + straight cathode bar (`1S1555`, `1S2076`, `1S2473`, `1N60`, `SR3AM`, varactor `1SV69`, LEDs, and each individual diode inside a 4-diode bridge!).
   - `zener`: Triangle + bent/winged Z-shaped cathode bar (`WZ-140`, `WZ-192`, `02Z15A`, `HZ-6C`, `HZ-12`, `RD*`).
5. Transistors & FETs (`npn`, `pnp`, `njf`, `pjf`, `nmos`, `pmos`):
   - `npn`: BJT with emitter arrow pointing OUTWARD (`2SC*`, `2SD*`).
   - `pnp`: BJT with emitter arrow pointing INWARD (`2SA*`, `2SB*`). Note: each BJT inside a dual matched pair (`2SA798`) gets its own box!
   - `njf`: N-channel JFET (`2SK19`, `2SK30`, `2SK55`, `2SK61` if single-gate JFET).
   - `nmos`: N-channel MOSFET / dual-gate MOSFET (`3SK35`, `3SK40`, `3SK45`, `3SK59`, `3SK73`, dual-gate `2SK61`).
   - `pjf` / `pmos`: P-channel JFET / MOSFET if present.
6. `ic` vs `opamp`:
   - `ic`: Rectangular DIP/SIP integrated circuit (`HA1137`, `HA1142`, `PA3001`, `TR-7046P`, `TA-7054P`, `uPC577H`, `LA3350`). ONE single tight box covering the entire IC rectangle.
   - `opamp`: Triangular operational amplifier / hybrid driver IC (`TA7136P`, `HA1457`, `STK-0050` if triangular). ONE tight box around the triangle.
7. `gnd` vs `antenna` vs `voltage`:
   - `gnd`: EVERY chassis ground comb (`⏚`, 3 or 4 diagonal teeth) or earth triangle (`▽`). NEVER label ground combs as `antenna`!
   - `antenna`: Only explicit RF aerial fork / dipole symbol (`Y` or dipole fork).
   - `voltage`: Only explicit circle/battery DC/AC voltage source symbol (NEVER text voltage callouts like `12.8V` or `[8.7]`!).
8. DO NOT LABEL:
   - Text callouts, DC voltage boxes (`[12.8]`, `13.3V`), ceramic filters (`CF*`, `F1`), switches (`S*`, `SW*`), fuses (`F*`, `FU*`), meters, lamps, jacks/terminals/plugs, relays, dashed shield boxes, dotted alignment gang lines, wires, junction dots, or crossings.
   - Heavily clipped border fragments (<50% visible).

For every object, also fill `refdes`, `value`, and `part_number` whenever legible nearby!
Tile context: stage={stage} ({notes}).
Scan systematically top-to-bottom, left-to-right. Return strictly valid JSON."""


PASS2_AUDIT_PROMPT_TEMPLATE = """You are auditing and refining Pass-1 23-class object detection labels on a {model_name} ({brand_upper}) schematic tile.

You are given TWO images of the exact same tile:
- Image 1: Clean original schematic tile (unoccluded).
- Image 2: The same tile with Pass-1 bounding boxes overlaid and labeled `#idx class` (with `[TAP]` tag on coils flagged as middle-tapped).

Pass-1 JSON annotations (`[ymin, xmin, ymax, xmax]` in `0..1000`):
```json
{pass1_json}
```

Perform a rigorous visual audit comparing Image 1 and Image 2:
1. **ADD MISSED COMPONENTS**: Scan all 4 quadrants of Image 1 carefully — add every missed `gnd` comb, `res`, `varres`, `cap`, `varcap`, `polcap`, `cap_plus` (`+` sign next to every `polcap`!), `ind`, `transformer`, `diode`, `zener`, `npn`, `pnp`, `njf`, `nmos`, `ic`, or `opamp`.
2. **VERIFY EVERY COIL (`ind`) MIDDLE TAP**:
   - Inspect EVERY `ind` symbol directly on Image 1!
   - Is there a **real wire** touching an interior loop (between top and bottom / left and right ends) and exiting perpendicular out into the circuit? If YES -> `coil_has_middle_tap: true, coil_pin_count: 3` (or `4` if two interior taps).
   - If the only lines near the middle are a parallel ferrite core bar or a tuning slug arrow (NOT an electrical wire connected to a loop) -> `coil_has_middle_tap: false, coil_pin_count: 2`!
   - If two separate coil windings are side-by-side and magnetically coupled -> reclassify as ONE `transformer` (`coil_has_middle_tap: null, coil_pin_count: null`)!
3. **FIX MISCLASSIFICATIONS**:
   - Variable trimmer/tuning caps (`VC*`, `TC*`, `CT*` with arrow/T-bar) MUST be `varcap` (not `cap`)!
   - Variable pots/trimpots (`VR*` with wiper arrow) MUST be `varres` (not `res`)!
   - Chassis ground combs (`⏚`) MUST be `gnd` (NEVER `antenna`).
   - Electrolytic caps with thick/hatched/curved plate + `+` MUST be `polcap` (AND add tight `cap_plus` on the `+` sign!).
   - Bent-cathode Zeners MUST be `zener`; verify BJT emitter arrows (`npn` outward vs `pnp` inward); dual-gate MOSFETs (`3SK*`) MUST be `nmos`.
4. **REMOVE FALSE POSITIVES**: Delete boxes on voltage callouts (`[12.8]`), switches, ceramic filters, fuses, meters, jacks, lamps, dashed shield lines, Yamaha marker icons, duplicate overlapping boxes, or empty wires/dots.
5. **TIGHTEN BOXES**: Adjust any offset or loose `[ymin, xmin, ymax, xmax]` so every box tightly frames its drawn component ink.

Tile context: stage={stage} ({notes}).
Return the COMPLETE final corrected list of all `objects` in strictly valid JSON matching the schema."""


# ---------------------------------------------------------------------------
# Overlay Renderer (with [TAP] badge on middle-tapped coils!)
# ---------------------------------------------------------------------------

def render_overlay_23(
    bgr: np.ndarray,
    objects: Sequence[SchematicObject23],
    show_indices: bool = True,
) -> np.ndarray:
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
        if obj.cls == "ind" and obj.coil_has_middle_tap:
            col = (0, 60, 255)  # vivid red-orange highlight for tapped coils
        thick = 3 if obj.cls in ("ic", "opamp", "transformer") or (obj.cls == "ind" and obj.coil_has_middle_tap) else 2
        cv2.rectangle(vis, (x0, y0), (x1, y1), col, thick)
        tag = f"#{idx} {obj.cls}" if show_indices else f"{obj.cls}"
        if obj.cls == "ind" and obj.coil_has_middle_tap:
            tag += f"[TAP:{obj.coil_pin_count or 3}p]"
        elif obj.cls in ("ic", "opamp", "ind") and obj.refdes:
            tag += f" {obj.refdes}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        fscale = 0.42 if obj.cls not in ("ic", "opamp") else 0.54
        (tw, th), _ = cv2.getTextSize(tag, font, fscale, 1)
        ty = y0 - 4 if y0 - th - 6 >= 0 else min(h - 3, y1 + th + 4)
        tx = max(0, min(w - tw - 4, x0))
        y_bg0 = max(0, ty - th - 2)
        y_bg1 = min(h, ty + 2)
        x_bg1 = min(w, tx + tw + 3)
        sub = vis[y_bg0:y_bg1, tx:x_bg1]
        if sub.size > 0:
            vis[y_bg0:y_bg1, tx:x_bg1] = (sub.astype(np.float32) * 0.25 + 255.0 * 0.75).astype(np.uint8)
        cv2.putText(vis, tag, (tx + 1, ty), font, fscale, col, 1, cv2.LINE_AA)
    return vis


# ---------------------------------------------------------------------------
# Phase 1: Memory-Lean Single-Schematic Slicing & Zero-Leakage Verification
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_zero_leakage(specs: Sequence[NewTileSpec], tile_sha256_by_id: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Programmatically verify 100% model-level holdout & zero overlap with Golden Eval."""
    seen_ids = set()
    train_schematics = set()
    val_schematics = set()
    for s in specs:
        assert s.tile_id not in seen_ids, f"Duplicate tile_id: {s.tile_id}"
        seen_ids.add(s.tile_id)
        src = SCHEMATIC_SOURCES[s.schematic_id]
        assert src.split == s.split, f"Split mismatch on {s.tile_id}: spec={s.split}, src={src.split}"
        assert src.brand == s.brand, f"Brand mismatch on {s.tile_id}"
        if s.split == "train":
            train_schematics.add(src.rel_path)
        else:
            val_schematics.add(src.rel_path)

    shared_tv = train_schematics & val_schematics
    if shared_tv:
        raise AssertionError(f"TRAIN/VAL MODEL LEAKAGE: shared schematics {shared_tv}")

    golden_schematics = set()
    golden_tile_ids = set()
    golden_shas = set()
    if GOLDEN_MANIFEST_PATH.is_file():
        gm = json.loads(GOLDEN_MANIFEST_PATH.read_text(encoding="utf-8"))
        for ps in gm.get("parent_schematics", {}).values():
            if ps.get("source_schematic"):
                golden_schematics.add(ps["source_schematic"])
        for gt in gm.get("tiles", []):
            golden_tile_ids.add(gt["tile_id"])
            if gt.get("image_sha256"):
                golden_shas.add(gt["image_sha256"])

    all_new_schematics = train_schematics | val_schematics
    shared_golden = all_new_schematics & golden_schematics
    if shared_golden:
        raise AssertionError(f"GOLDEN EVAL LEAKAGE: shared schematics {shared_golden}")
    shared_ids = seen_ids & golden_tile_ids
    if shared_ids:
        raise AssertionError(f"GOLDEN EVAL LEAKAGE: shared tile_ids {shared_ids}")

    if tile_sha256_by_id:
        train_shas = {tile_sha256_by_id[s.tile_id] for s in specs if s.split == "train" and s.tile_id in tile_sha256_by_id}
        val_shas = {tile_sha256_by_id[s.tile_id] for s in specs if s.split == "val" and s.tile_id in tile_sha256_by_id}
        assert not (train_shas & val_shas), "SHA-256 collision between train and val tiles!"
        assert not ((train_shas | val_shas) & golden_shas), "SHA-256 collision with golden_eval!"

    return {
        "model_level_holdout_verified": True,
        "train_schematics": sorted(train_schematics),
        "val_schematics": sorted(val_schematics),
        "shared_train_val_schematics": [],
        "shared_with_golden_eval_schematics": [],
        "golden_eval_sha256_overlap": 0,
    }


def slice_all_new_schematics(
    out_dir: Path = DEFAULT_OUT_DIR,
    specs: Sequence[NewTileSpec] = CURATED_TILE_SPECS,
    force: bool = False,
) -> Path:
    """Stream one 1200ppi schematic at a time, slice anti-aliased tiles, verify zero-leakage, save manifest."""
    verify_zero_leakage(specs)
    for sub in (
        "images/train",
        "images/val",
        "annotations",
        "annotations_pass1",
        "labels/train",
        "labels/val",
        "overlays",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    specs_by_sheet: Dict[str, List[NewTileSpec]] = defaultdict(list)
    for s in specs:
        specs_by_sheet[s.schematic_id].append(s)

    sheet_meta: Dict[str, Dict[str, Any]] = {}
    manifest_tiles: List[Dict[str, Any]] = []
    sha_by_id: Dict[str, str] = {}

    for sheet_id, sheet_specs in specs_by_sheet.items():
        src = SCHEMATIC_SOURCES[sheet_id]
        src_path = REPO_ROOT / src.rel_path
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing schematic file: {src_path}")

        need_load = force or any(
            not (out_dir / "images" / s.split / f"{s.tile_id}.png").is_file()
            for s in sheet_specs
        )
        with Image.open(src_path) as im:
            raw_w, raw_h = im.size
            dpi = im.info.get("dpi")
        if src.rotate_ccw in (90, 270):
            iw, ih = raw_h, raw_w
        else:
            iw, ih = raw_w, raw_h

        img: Optional[np.ndarray] = None
        if need_load:
            t0 = time.perf_counter()
            img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError(f"cv2.imread failed on {src_path}")
            if src.rotate_ccw == 90:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif src.rotate_ccw == 180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            elif src.rotate_ccw == 270:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            ih, iw = img.shape[:2]
            print(
                f"Loaded {sheet_id:16s} ({iw}x{ih}, {iw*ih/1e6:.1f}MP) in {time.perf_counter()-t0:.1f}s -> slicing {len(sheet_specs)} tiles",
                flush=True,
            )

        sheet_meta[sheet_id] = {
            "brand": src.brand,
            "model_name": src.model_name,
            "split": src.split,
            "source_schematic": src.rel_path,
            "upright_size": [int(iw), int(ih)],
            "rotate_ccw": int(src.rotate_ccw),
            "dpi": [float(dpi[0]), float(dpi[1])] if isinstance(dpi, tuple) and len(dpi) >= 2 else None,
            "tile_count": len(sheet_specs),
        }

        for s in sheet_specs:
            x0 = max(0, min(iw - 1, int(s.x)))
            y0 = max(0, min(ih - 1, int(s.y)))
            x1 = max(x0 + 1, min(iw, int(s.x + s.w)))
            y1 = max(y0 + 1, min(ih, int(s.y + s.h)))
            cw, ch = x1 - x0, y1 - y0
            scale_factor = float(s.out_w) / float(cw)
            out_w = int(s.out_w)
            out_h = max(1, int(round(ch * scale_factor)))

            rel_img = f"images/{s.split}/{s.tile_id}.png"
            dst_img = out_dir / rel_img
            if force or not dst_img.is_file():
                assert img is not None
                crop = img[y0:y1, x0:x1]
                resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst_img), resized)
                del crop, resized
            else:
                with Image.open(dst_img) as tim:
                    out_w, out_h = tim.size
                scale_factor = float(out_w) / float(cw)

            img_sha = _sha256_file(dst_img)
            sha_by_id[s.tile_id] = img_sha
            manifest_tiles.append(
                {
                    "tile_id": s.tile_id,
                    "schematic_id": s.schematic_id,
                    "brand": s.brand,
                    "model_name": src.model_name,
                    "split": s.split,
                    "hard_negative": bool(s.hard_negative),
                    "coil_rich": bool(s.coil_rich),
                    "stage": s.stage,
                    "source_schematic": src.rel_path,
                    "rotate_ccw": int(src.rotate_ccw),
                    "source_crop_bbox": [x0, y0, cw, ch],
                    "tile_size": [out_w, out_h],
                    "scale_factor": round(scale_factor, 5),
                    "image_path": rel_img,
                    "annotation_path": None if s.hard_negative else f"annotations/{s.tile_id}.json",
                    "label_path": f"labels/{s.split}/{s.tile_id}.txt",
                    "overlay_path": f"overlays/{s.tile_id}.png",
                    "image_sha256": img_sha,
                    "notes": s.notes,
                }
            )

        if img is not None:
            del img
            gc.collect()

    leakage_report = verify_zero_leakage(specs, tile_sha256_by_id=sha_by_id)

    by_split: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val"):
        sub = [t for t in manifest_tiles if t["split"] == sp]
        by_split[sp] = {
            "total": len(sub),
            "circuit": sum(1 for t in sub if not t["hard_negative"]),
            "hard_negative": sum(1 for t in sub if t["hard_negative"]),
            "coil_rich": sum(1 for t in sub if t["coil_rich"]),
        }

    by_brand: Dict[str, Dict[str, int]] = {}
    for br in ("pioneer", "toshiba", "yamaha"):
        sub = [t for t in manifest_tiles if t["brand"] == br]
        by_brand[br] = {
            "total": len(sub),
            "train": sum(1 for t in sub if t["split"] == "train"),
            "val": sum(1 for t in sub if t["split"] == "val"),
            "coil_rich": sum(1 for t in sub if t["coil_rich"]),
            "hard_negative": sum(1 for t in sub if t["hard_negative"]),
        }

    manifest = {
        "dataset_name": "new_brand_tiles_1200ppi_v1",
        "schema_classes": 23,
        "total_tiles": len(manifest_tiles),
        "train_tiles": by_split["train"]["total"],
        "val_tiles": by_split["val"]["total"],
        "by_split": by_split,
        "by_brand": by_brand,
        "schematics": sheet_meta,
        "zero_leakage": leakage_report,
        "tiles": manifest_tiles,
    }
    m_path = out_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return m_path


# ---------------------------------------------------------------------------
# Phase 2: Parallel 2-Pass Live Gemini-4-Neon Auditing
# ---------------------------------------------------------------------------

def _call_gemini_structured(
    client: Any,
    model: str,
    contents: List[Any],
    schema: Any,
    max_retries: int = 4,
    timeout_ms: int = 240_000,
):
    from google.genai import types

    last_err: Optional[Exception] = None
    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    use_thinking = True
    for attempt in range(max_retries):
        try:
            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": schema,
                "temperature": 0.05 if attempt == 0 else 0.0,
                "max_output_tokens": 65536,
                "http_options": http_opts,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="MEDIUM")
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            txt = (resp.text or "").strip()
            if not txt:
                raise ValueError("Empty response text from Gemini")
            return schema.model_validate_json(txt)
        except Exception as exc:
            last_err = exc
            if use_thinking and "thinking" in str(exc).lower():
                use_thinking = False
            if attempt + 1 < max_retries:
                backoff = min(18.0, 2.5 * (attempt + 1))
                print(
                    f"  [retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc} (sleep {backoff:.1f}s)",
                    flush=True,
                )
                time.sleep(backoff)
    raise RuntimeError(f"Gemini call failed after {max_retries} retries: {last_err}")


def annotate_one_tile(
    client: Any,
    model: str,
    spec: NewTileSpec,
    out_dir: Path,
    *,
    run_pass2: bool = True,
    force_pass1: bool = False,
    force_pass2: bool = False,
    timeout_ms: int = 120_000,
) -> Dict[str, Any]:
    if spec.hard_negative:
        return {
            "tile_id": spec.tile_id,
            "schematic_id": spec.schematic_id,
            "brand": spec.brand,
            "split": spec.split,
            "status": "hard_negative_empty",
            "p1": 0,
            "p2": 0,
            "coils": 0,
            "tapped_coils": 0,
        }

    src = SCHEMATIC_SOURCES[spec.schematic_id]
    img_path = out_dir / "images" / spec.split / f"{spec.tile_id}.png"
    p1_path = out_dir / "annotations_pass1" / f"{spec.tile_id}.json"
    p2_path = out_dir / "annotations" / f"{spec.tile_id}.json"
    p1_ov_dir = out_dir / "overlays" / "pass1"
    p1_ov_dir.mkdir(parents=True, exist_ok=True)
    p1_ov_path = p1_ov_dir / f"{spec.tile_id}.png"
    p2_ov_path = out_dir / "overlays" / f"{spec.tile_id}.png"

    if p2_path.is_file() and not force_pass1 and not force_pass2:
        p2 = Pass2Annotation23.model_validate_json(p2_path.read_text(encoding="utf-8"))
        p1_cnt = (
            len(Pass1Annotation23.model_validate_json(p1_path.read_text(encoding="utf-8")).objects)
            if p1_path.is_file()
            else len(p2.objects)
        )
        coils = [o for o in p2.objects if o.cls == "ind"]
        tapped = [o for o in coils if o.coil_has_middle_tap]
        return {
            "tile_id": spec.tile_id,
            "schematic_id": spec.schematic_id,
            "brand": spec.brand,
            "split": spec.split,
            "status": "cached",
            "p1": p1_cnt,
            "p2": len(p2.objects),
            "coils": len(coils),
            "tapped_coils": len(tapped),
        }

    from google.genai import types

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Missing tile image: {img_path}")
    raw_png = img_path.read_bytes()

    # --- Pass 1 ---
    t0 = time.perf_counter()
    if p1_path.is_file() and not force_pass1:
        p1 = Pass1Annotation23.model_validate_json(p1_path.read_text(encoding="utf-8"))
        p1_s = 0.0
    else:
        p1_prompt = PASS1_PROMPT_TEMPLATE.format(
            model_name=src.model_name,
            brand_upper=spec.brand.upper(),
            brand_notes=BRAND_STYLE_NOTES[spec.brand],
            stage=spec.stage,
            notes=spec.notes,
        )
        p1 = _call_gemini_structured(
            client,
            model,
            [types.Part.from_bytes(data=raw_png, mime_type="image/png"), p1_prompt],
            Pass1Annotation23,
            timeout_ms=timeout_ms,
        )
        p1.objects = _sanitize_objects_23(p1.objects)
        p1_path.write_text(p1.model_dump_json(indent=2), encoding="utf-8")
        p1_s = time.perf_counter() - t0

    ov1 = render_overlay_23(img_bgr, p1.objects, show_indices=True)
    cv2.imwrite(str(p1_ov_path), ov1)

    if not run_pass2:
        p2 = Pass2Annotation23(
            audit_summary="Pass-1 only",
            added_count=0,
            removed_count=0,
            reclassified_count=0,
            adjusted_count=0,
            objects=p1.objects,
        )
        p2_path.write_text(p2.model_dump_json(indent=2), encoding="utf-8")
        ov2 = render_overlay_23(img_bgr, p2.objects, show_indices=False)
        cv2.imwrite(str(p2_ov_path), ov2)
        coils = [o for o in p2.objects if o.cls == "ind"]
        tapped = [o for o in coils if o.coil_has_middle_tap]
        return {
            "tile_id": spec.tile_id,
            "schematic_id": spec.schematic_id,
            "brand": spec.brand,
            "split": spec.split,
            "status": "p1_only",
            "p1": len(p1.objects),
            "p2": len(p2.objects),
            "coils": len(coils),
            "tapped_coils": len(tapped),
            "p1_s": round(p1_s, 1),
            "p2_s": 0.0,
        }

    # --- Pass 2: Dual-Image Visual Self-Audit ---
    t1 = time.perf_counter()
    p1_compact = json.dumps(
        [
            {
                "idx": i,
                "cls": o.cls,
                "box": [o.ymin, o.xmin, o.ymax, o.xmax],
                **({"ref": o.refdes} if o.refdes else {}),
                **({"val": o.value} if o.value else {}),
                **({"pn": o.part_number} if o.part_number else {}),
                **(
                    {"tap": o.coil_has_middle_tap, "pins": o.coil_pin_count}
                    if o.cls == "ind"
                    else {}
                ),
            }
            for i, o in enumerate(p1.objects)
        ],
        separators=(",", ":"),
    )
    p2_prompt = PASS2_AUDIT_PROMPT_TEMPLATE.format(
        model_name=src.model_name,
        brand_upper=spec.brand.upper(),
        pass1_json=p1_compact,
        stage=spec.stage,
        notes=spec.notes,
    )
    ov1_bytes = p1_ov_path.read_bytes()
    p2 = _call_gemini_structured(
        client,
        model,
        [
            types.Part.from_bytes(data=raw_png, mime_type="image/png"),
            types.Part.from_bytes(data=ov1_bytes, mime_type="image/png"),
            p2_prompt,
        ],
        Pass2Annotation23,
        timeout_ms=timeout_ms,
    )
    p2.objects = _sanitize_objects_23(p2.objects)
    # Truncation safety guard: if Pass 2 drops >40% of >=8 Pass-1 objects unexpectedly, keep Pass-1
    if len(p1.objects) >= 8 and len(p2.objects) < int(0.60 * len(p1.objects)) and p2.removed_count < (len(p1.objects) - len(p2.objects)) // 2:
        p2.audit_summary = (
            f"[TRUNCATION GUARD: kept Pass-1 ({len(p1.objects)}) over short Pass-2 ({len(p2.objects)})] "
            + p2.audit_summary
        )
        p2.objects = p1.objects

    p2_path.write_text(p2.model_dump_json(indent=2), encoding="utf-8")
    p2_s = time.perf_counter() - t1

    ov2 = render_overlay_23(img_bgr, p2.objects, show_indices=False)
    cv2.imwrite(str(p2_ov_path), ov2)

    coils = [o for o in p2.objects if o.cls == "ind"]
    tapped = [o for o in coils if o.coil_has_middle_tap]
    return {
        "tile_id": spec.tile_id,
        "schematic_id": spec.schematic_id,
        "brand": spec.brand,
        "split": spec.split,
        "status": "annotated",
        "p1": len(p1.objects),
        "p2": len(p2.objects),
        "added": p2.added_count,
        "removed": p2.removed_count,
        "reclassified": p2.reclassified_count,
        "adjusted": p2.adjusted_count,
        "coils": len(coils),
        "tapped_coils": len(tapped),
        "p1_s": round(p1_s, 1),
        "p2_s": round(p2_s, 1),
    }


# ---------------------------------------------------------------------------
# Phase 3: 23-Class YOLOv11n-Pose Label Distillation & Visual QC Mosaics
# ---------------------------------------------------------------------------

def _refine_and_keypoint_object_23(
    obj: SchematicObject23,
    w: int,
    h: int,
    ink: np.ndarray,
    teacher_dets: Sequence[VisionDetection],
    cap_plus_centers: Sequence[Tuple[float, float]],
) -> Optional[Tuple[int, str, Box, List[Kpt], str]]:
    """
    Distill one 23-class Gemini SchematicObject23 into (cls_id, cls_name, box_px, kpts_px, kp_source).
    Handles all 23 classes cleanly including `varres` (3 kpts), `varcap` (2 kpts), `cap_plus` (1 kpt),
    and `polcap` polarity inferred from nearby `cap_plus` marks or teacher keypoints!
    """
    cls_name = obj.cls
    cls_id = CLASS_TO_ID.get(cls_name)
    if cls_id is None:
        return None

    x0 = max(0.0, min(float(w), obj.xmin * w / 1000.0))
    y0 = max(0.0, min(float(h), obj.ymin * h / 1000.0))
    x1 = max(0.0, min(float(w), obj.xmax * w / 1000.0))
    y1 = max(0.0, min(float(h), obj.ymax * h / 1000.0))
    min_px = 4.0 if cls_name == "cap_plus" else 5.0
    if x1 <= x0 + min_px or y1 <= y0 + min_px:
        return None
    gbox: Box = (x0, y0, x1, y1)
    bw, bh = x1 - x0, y1 - y0
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    # 1. `cap_plus` (class 22): 1 center keypoint snapped to local ink centroid
    if cls_name == "cap_plus":
        roi = ink[int(y0):int(y1), int(x0):int(x1)]
        ys, xs = np.where(roi > 0)
        if xs.size >= 3:
            px = float(x0 + xs.mean())
            py = float(y0 + ys.mean())
        else:
            px, py = cx, cy
        return cls_id, cls_name, gbox, [(px, py, 2)], "cap_plus_centroid"

    # 2. `varcap` (class 21): 2 symmetric keypoints `(p0, p1)`
    if cls_name == "varcap":
        td = _match_teacher("varcap", gbox, teacher_dets, min_iou=0.45)
        if td is None:
            td = _match_teacher("cap", gbox, teacher_dets, min_iou=0.45)
        if td is not None:
            tk = _teacher_kpts_valid(td, "varcap", gbox, min_kp_conf=0.40)
            if tk is not None:
                return cls_id, cls_name, gbox, tk, "teacher_varcap"
        exits = _probe_side_wire_exits(ink, gbox)
        pt_l = _best_exit(exits["L"], cy, False)
        pt_r = _best_exit(exits["R"], cy, False)
        pt_t = _best_exit(exits["T"], cx, True)
        pt_b = _best_exit(exits["B"], cx, True)
        h_sc = (pt_l[2] if pt_l else 0.0) + (pt_r[2] if pt_r else 0.0)
        v_sc = (pt_t[2] if pt_t else 0.0) + (pt_b[2] if pt_b else 0.0)
        if abs(h_sc - v_sc) >= 0.20:
            horiz = h_sc > v_sc
        else:
            horiz = bh > bw
        if horiz:
            kpts = [(x0, pt_l[1] if pt_l else cy, 2), (x1, pt_r[1] if pt_r else cy, 2)]
        else:
            kpts = [(pt_t[0] if pt_t else cx, y0, 2), (pt_b[0] if pt_b else cx, y1, 2)]
        return cls_id, cls_name, gbox, kpts, "varcap_exits"

    # 3. `varres` (class 20): 3 keypoints `(p0, p1, W)`
    if cls_name == "varres":
        td = _match_teacher("varres", gbox, teacher_dets, min_iou=0.45)
        if td is not None:
            tk = _teacher_kpts_valid(td, "varres", gbox, min_kp_conf=0.40)
            if tk is not None:
                return cls_id, cls_name, gbox, tk, "teacher_varres"
        exits = _probe_side_wire_exits(ink, gbox)
        pt_l = _best_exit(exits["L"], cy, False)
        pt_r = _best_exit(exits["R"], cy, False)
        pt_t = _best_exit(exits["T"], cx, True)
        pt_b = _best_exit(exits["B"], cx, True)
        h_sc = (pt_l[2] if pt_l else 0.0) + (pt_r[2] if pt_r else 0.0)
        v_sc = (pt_t[2] if pt_t else 0.0) + (pt_b[2] if pt_b else 0.0)
        horiz = h_sc > v_sc if abs(h_sc - v_sc) >= 0.20 else (bw >= bh)
        if horiz:
            p0 = (x0, pt_l[1] if pt_l else cy, 2)
            p1 = (x1, pt_r[1] if pt_r else cy, 2)
            # Wiper on top or bottom
            if pt_t and (not pt_b or pt_t[2] >= pt_b[2]):
                pw = (pt_t[0], y0, 2)
            elif pt_b:
                pw = (pt_b[0], y1, 2)
            else:
                pw = (0.0, 0.0, 0)
        else:
            p0 = (pt_t[0] if pt_t else cx, y0, 2)
            p1 = (pt_b[0] if pt_b else cx, y1, 2)
            if pt_l and (not pt_r or pt_l[2] >= pt_r[2]):
                pw = (x0, pt_l[1], 2)
            elif pt_r:
                pw = (x1, pt_r[1], 2)
            else:
                pw = (0.0, 0.0, 0)
        return cls_id, cls_name, gbox, [p0, p1, pw], "varres_exits"

    # 3b. `ind` (class 3): ALWAYS snap `p0`, `p1` to pixel-verified outer-edge wire exits
    # via `refine_coil_ports_and_taps` so distilled labels NEVER inherit interior-body teacher keypoints!
    if cls_name == "ind":
        bx_i, by_i = int(round(x0)), int(round(y0))
        bw_i, bh_i = max(4, int(round(bw))), max(4, int(round(bh)))
        el = DetectedElement(
            id="ind_0",
            comp_type="ind",
            bbox=(bx_i, by_i, bw_i, bh_i),
            cx=cx,
            cy=cy,
        )
        try:
            refine_coil_ports_and_taps(ink, [el])
            p0_d = next((p for p in el.ports if p.get("name") == "p0"), None)
            p1_d = next((p for p in el.ports if p.get("name") == "p1"), None)
            if p0_d is not None and p1_d is not None:
                kpts = [
                    (max(0.0, min(float(w), float(p0_d["x"]))), max(0.0, min(float(h), float(p0_d["y"]))), 2),
                    (max(0.0, min(float(w), float(p1_d["x"]))), max(0.0, min(float(h), float(p1_d["y"]))), 2),
                ]
                return cls_id, cls_name, gbox, kpts, "coil_pin_detector"
        except Exception:
            pass

    # 4. `polcap` (class 2): use teacher OR nearby `cap_plus` mark to resolve exact `(pos, neg)`!
    if cls_name == "polcap":
        td = _match_teacher("polcap", gbox, teacher_dets, min_iou=0.45)
        if td is not None and td.comp_type == "polcap":
            tk = _teacher_kpts_valid(td, "polcap", gbox, min_kp_conf=0.42)
            if tk is not None:
                return cls_id, cls_name, gbox, tk, "teacher_polcap"
        exits = _probe_side_wire_exits(ink, gbox)
        pt_l = _best_exit(exits["L"], cy, False)
        pt_r = _best_exit(exits["R"], cy, False)
        pt_t = _best_exit(exits["T"], cx, True)
        pt_b = _best_exit(exits["B"], cx, True)
        h_sc = (pt_l[2] if pt_l else 0.0) + (pt_r[2] if pt_r else 0.0)
        v_sc = (pt_t[2] if pt_t else 0.0) + (pt_b[2] if pt_b else 0.0)
        horiz = h_sc > v_sc if abs(h_sc - v_sc) >= 0.25 else (bh > bw)
        if horiz:
            low_pt = (x0, pt_l[1] if pt_l else cy)
            high_pt = (x1, pt_r[1] if pt_r else cy)
        else:
            low_pt = (pt_t[0] if pt_t else cx, y0)
            high_pt = (pt_b[0] if pt_b else cx, y1)
        # Check if a verified `cap_plus` center clearly lies closer to one terminal
        max_r = max(48.0, 1.45 * max(bw, bh))
        best_cp = None
        best_d = 1e9
        for cpx, cpy in cap_plus_centers:
            d = float(np.hypot(cpx - cx, cpy - cy))
            if d <= max_r and d < best_d:
                best_d = d
                best_cp = (cpx, cpy)
        if best_cp is not None:
            d_low = float(np.hypot(best_cp[0] - low_pt[0], best_cp[1] - low_pt[1]))
            d_high = float(np.hypot(best_cp[0] - high_pt[0], best_cp[1] - high_pt[1]))
            if abs(d_low - d_high) >= 6.0:
                if d_low < d_high:
                    return cls_id, cls_name, gbox, [(low_pt[0], low_pt[1], 2), (high_pt[0], high_pt[1], 2)], "polcap_cap_plus"
                return cls_id, cls_name, gbox, [(high_pt[0], high_pt[1], 2), (low_pt[0], low_pt[1], 2)], "polcap_cap_plus"
        return cls_id, cls_name, gbox, [(0.0, 0.0, 0), (0.0, 0.0, 0)], "masked_uncertain"

    # 5. All other 17 component classes reuse the proven `_refine_and_keypoint_object`!
    compat = YamahaObject(
        cls=cls_name,  # type: ignore[arg-type]
        ymin=obj.ymin,
        xmin=obj.xmin,
        ymax=obj.ymax,
        xmax=obj.xmax,
        refdes=obj.refdes,
        part_number=obj.part_number,
    )
    return _refine_and_keypoint_object(compat, w, h, ink, teacher_dets)


def _render_distilled_preview_23(
    bgr: np.ndarray,
    kept: Sequence[Tuple[int, str, Box, List[Kpt]]],
    tapped_boxes: Sequence[Box] = (),
) -> np.ndarray:
    vis = bgr.copy()
    for _, cname, (x0, y0, x1, y1), kpts in kept:
        if cname == "junction":
            cx, cy = int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))
            cv2.circle(vis, (cx, cy), 7, (0, 200, 40), 2)
            continue
        if cname == "crossing":
            cx, cy = int(round(0.5 * (x0 + x1))), int(round(0.5 * (y0 + y1)))
            cv2.rectangle(vis, (cx - 7, cy - 7), (cx + 7, cy + 7), (0, 60, 235), 2)
            continue
        if cname == "cap_plus":
            cv2.rectangle(vis, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), (0, 200, 255), 2)
            continue
        is_tap = cname == "ind" and any(_iou((x0, y0, x1, y1), tb) >= 0.65 for tb in tapped_boxes)
        col = (0, 55, 255) if is_tap else CLASS_COLORS_BGR.get(cname, (180, 120, 40))
        th = 4 if (cname in ("ic", "opamp", "transformer") or is_tap) else 3
        cv2.rectangle(vis, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), col, th)
        for kx, ky, vis_flag in kpts:
            if vis_flag > 0:
                cv2.circle(vis, (int(round(kx)), int(round(ky))), 4, (0, 165, 255), -1)
        if is_tap or cname in ("ic", "opamp", "transformer", "ind", "varres", "varcap", "polcap", "zener", "npn", "pnp", "nmos", "njf"):
            lbl = "ind[TAP]" if is_tap else cname
            cv2.putText(
                vis,
                lbl,
                (int(round(x0)), max(16, int(round(y0)) - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54 if cname not in ("ic", "opamp") else 0.72,
                col,
                2 if (cname in ("ic", "opamp") or is_tap) else 1,
                cv2.LINE_AA,
            )
    return vis


def distill_new_brand_tiles(out_dir: Path = DEFAULT_OUT_DIR) -> Dict[str, Any]:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    (out_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)

    det = get_detector()
    print(f"Distilling {len(manifest['tiles'])} tiles into 23-class YOLO-pose labels using teacher={det.weights_path.name}...", flush=True)

    train_cls_counts: Counter = Counter()
    val_cls_counts: Counter = Counter()
    brand_cls_counts: Dict[str, Counter] = {b: Counter() for b in ("pioneer", "toshiba", "yamaha")}
    kp_source_counts: Counter = Counter()
    per_tile_stats: List[Dict[str, Any]] = []

    total_coils_train = 0
    tapped_coils_train = 0
    total_coils_val = 0
    tapped_coils_val = 0
    tapped_coil_catalog: List[Dict[str, Any]] = []

    train_mosaic_cells: List[Tuple[str, np.ndarray]] = []
    val_mosaic_cells: List[Tuple[str, np.ndarray]] = []

    for idx, entry in enumerate(manifest["tiles"], 1):
        tid = entry["tile_id"]
        brand = entry["brand"]
        split = entry["split"]
        is_hn = bool(entry["hard_negative"])
        img_path = out_dir / entry["image_path"]
        lbl_path = out_dir / entry["label_path"]
        ov_path = out_dir / entry["overlay_path"]

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing tile image: {img_path}")
        h, w = bgr.shape[:2]

        if is_hn:
            lbl_path.write_text("", encoding="utf-8")
            vis = bgr.copy()
            cv2.putText(
                vis,
                f"{brand.upper()} {split.upper()} HARD NEG (0 LABELS)",
                (24, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 220),
                3,
                cv2.LINE_AA,
            )
            cv2.imwrite(str(ov_path), vis)
            per_tile_stats.append(
                {
                    "tile_id": tid,
                    "schematic_id": entry["schematic_id"],
                    "brand": brand,
                    "split": split,
                    "hard_negative": True,
                    "components": 0,
                    "cap_plus": 0,
                    "junctions": 0,
                    "crossings": 0,
                    "coils": 0,
                    "tapped_coils": 0,
                    "total": 0,
                }
            )
            if split == "val":
                val_mosaic_cells.append((f"{tid} [VAL HN: 0]", vis))
            else:
                train_mosaic_cells.append((f"{tid} [TR HN: 0]", vis))
            continue

        anno_path = out_dir / "annotations" / f"{tid}.json"
        if not anno_path.is_file():
            raise FileNotFoundError(f"Missing Pass-2 Gemini annotation: {anno_path}")
        anno = Pass2Annotation23.model_validate_json(anno_path.read_text(encoding="utf-8"))

        gray, black_ink = _extract_black_ink_mask(bgr)
        vres = det.detect(bgr, conf_threshold=0.28, junction_conf_threshold=0.22, crossing_conf_threshold=0.24)
        teacher_dets = vres.detections if vres is not None else []
        vg, _ = vectorize_schematic(gray, black_ink, min_wire_length=18, gap_bridge=2)

        # Collect Gemini `cap_plus` centers first so `polcap` polarity can use them!
        gemini_cap_plus_centers: List[Tuple[float, float]] = []
        for o in anno.objects:
            if o.cls == "cap_plus":
                gemini_cap_plus_centers.append(
                    (0.5 * (o.xmin + o.xmax) * w / 1000.0, 0.5 * (o.ymin + o.ymax) * h / 1000.0)
                )

        # Track middle-tapped coils explicitly
        tapped_boxes: List[Box] = []
        tile_coils = 0
        tile_tapped = 0
        for o in anno.objects:
            if o.cls == "ind":
                tile_coils += 1
                if o.coil_has_middle_tap:
                    tile_tapped += 1
                    tapped_boxes.append(
                        (o.xmin * w / 1000.0, o.ymin * h / 1000.0, o.xmax * w / 1000.0, o.ymax * h / 1000.0)
                    )
                    tapped_coil_catalog.append(
                        {
                            "tile_id": tid,
                            "schematic_id": entry["schematic_id"],
                            "brand": brand,
                            "split": split,
                            "refdes": o.refdes,
                            "value": o.value,
                            "pin_count": o.coil_pin_count or 3,
                            "bbox_1000": [o.ymin, o.xmin, o.ymax, o.xmax],
                        }
                    )
        if split == "val":
            total_coils_val += tile_coils
            tapped_coils_val += tile_tapped
        else:
            total_coils_train += tile_coils
            tapped_coils_train += tile_tapped

        kept: List[Tuple[int, str, Box, List[Kpt]]] = []
        comp_boxes: List[Tuple[str, Box]] = []
        cap_plus_boxes: List[Box] = []
        priority = {"ic": 0, "opamp": 1, "transformer": 2, "polcap": 3, "cap_plus": 20}
        objs_sorted = sorted(anno.objects, key=lambda o: priority.get(o.cls, 10))

        for obj in objs_sorted:
            refined = _refine_and_keypoint_object_23(obj, w, h, black_ink, teacher_dets, gemini_cap_plus_centers)
            if refined is None:
                continue
            cid, cname, box, kpts, ksrc = refined
            dup = False
            for ec, eb in comp_boxes:
                ov = _iou(box, eb)
                if cname == "cap_plus" and ec == "cap_plus" and ov >= 0.40:
                    dup = True
                    break
                if cname != "cap_plus" and ec != "cap_plus":
                    if (ec == cname and ov >= 0.60) or (ec != cname and ov >= 0.78):
                        dup = True
                        break
                    if ec == "ic" and cname not in ("ic", "opamp") and _inside_frac(box, eb) > 0.55:
                        dup = True
                        break
            if dup:
                continue
            kept.append((cid, cname, box, kpts))
            comp_boxes.append((cname, box))
            if cname == "cap_plus":
                cap_plus_boxes.append(box)
            kp_source_counts[ksrc] += 1

        # Also check pixel-verified `cap_plus` marks near annotated `polcap`s if Gemini missed any `+`
        polcap_els: List[DetectedElement] = []
        for idx_p, (cname, cb) in enumerate(comp_boxes):
            if cname == "polcap":
                bx, by = int(round(cb[0])), int(round(cb[1]))
                bw_i, bh_i = max(4, int(round(cb[2] - cb[0]))), max(4, int(round(cb[3] - cb[1])))
                polcap_els.append(
                    DetectedElement(
                        id=f"pc_{idx_p}",
                        comp_type="polcap",
                        bbox=(bx, by, bw_i, bh_i),
                        cx=0.5 * (cb[0] + cb[2]),
                        cy=0.5 * (cb[1] + cb[3]),
                    )
                )
        if polcap_els:
            try:
                cp_res = detect_capacitor_plus_marks(black_ink, polcap_els, gray=gray)
                for pm in cp_res.get("plus_marks", []):
                    px, py = float(pm["x"]), float(pm["y"])
                    pbox_raw = pm.get("bbox")
                    if pbox_raw and len(pbox_raw) == 4:
                        pb: Box = (
                            float(pbox_raw[0]),
                            float(pbox_raw[1]),
                            float(pbox_raw[0] + pbox_raw[2]),
                            float(pbox_raw[1] + pbox_raw[3]),
                        )
                    else:
                        pb = (max(0.0, px - 10.0), max(0.0, py - 10.0), min(float(w), px + 10.0), min(float(h), py + 10.0))
                    if not any(_iou(pb, ex) >= 0.25 or np.hypot(px - 0.5 * (ex[0] + ex[2]), py - 0.5 * (ex[1] + ex[3])) < 14.0 for ex in cap_plus_boxes):
                        kept.append((CAP_PLUS_CLASS_ID, "cap_plus", pb, [(px, py, 2)]))
                        comp_boxes.append(("cap_plus", pb))
                        cap_plus_boxes.append(pb)
                        kp_source_counts["pixel_cap_plus"] += 1
            except Exception:
                pass

        n_cap_plus = sum(1 for _, c, _, _ in kept if c == "cap_plus")
        n_comp = len(kept) - n_cap_plus

        # Wire-verified solid-dot junctions and 4-way crossings (never overlapping components or `cap_plus`!)
        kept_junc_pts: List[Tuple[float, float]] = []
        n_junc = 0
        n_cross = 0
        j_half = 13.0
        c_half = 15.0
        min_j_sep = 14.0

        def _blocked(px: float, py: float) -> bool:
            for cpb in cap_plus_boxes:
                if (cpb[0] - 8.0) <= px <= (cpb[2] + 8.0) and (cpb[1] - 8.0) <= py <= (cpb[3] + 8.0):
                    return True
            for cname, cb in comp_boxes:
                if cname == "cap_plus":
                    continue
                if cname == "opamp":
                    x0_t, y0_t, x1_t, y1_t = cb
                    if (x0_t + 8.0) <= px <= (x1_t - 8.0) and (y0_t + 8.0) <= py <= (y1_t - 8.0):
                        u = (px - x0_t) / max(1.0, x1_t - x0_t)
                        cy_t = 0.5 * (y0_t + y1_t)
                        half_h = 0.5 * (y1_t - y0_t) * (1.0 - u)
                        if abs(py - cy_t) < max(0.0, half_h - 6.0):
                            return True
                    continue
                inset = 6.0 if cname in ("ic", "transformer") else 3.0
                if (cb[0] + inset) <= px <= (cb[2] - inset) and (cb[1] + inset) <= py <= (cb[3] - inset):
                    return True
            return False

        def _near_real_wire(px: float, py: float, max_dist: float = 9.0) -> bool:
            for ws in vg.wire_segments:
                if ws.length < 22.0:
                    continue
                x1w, y1w, x2w, y2w = float(ws.x1), float(ws.y1), float(ws.x2), float(ws.y2)
                vx, vy = x2w - x1w, y2w - y1w
                l2 = vx * vx + vy * vy
                if l2 < 1e-6:
                    continue
                t = max(0.0, min(1.0, ((px - x1w) * vx + (py - y1w) * vy) / l2))
                dx = px - (x1w + t * vx)
                dy = py - (y1w + t * vy)
                if dx * dx + dy * dy <= max_dist * max_dist:
                    return True
            return False

        if vres is not None:
            for j in vres.junctions:
                jx, jy = float(j.x), float(j.y)
                if _blocked(jx, jy) or _count_cardinal_wire_arms(black_ink, jx, jy) < 3 or not _near_real_wire(jx, jy):
                    continue
                if any((jx - ax) ** 2 + (jy - ay) ** 2 <= min_j_sep**2 for ax, ay in kept_junc_pts):
                    continue
                jb: Box = (max(0.0, jx - j_half), max(0.0, jy - j_half), min(float(w), jx + j_half), min(float(h), jy + j_half))
                kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
                kept_junc_pts.append((jx, jy))
                n_junc += 1

        for gj in vg.junctions:
            if not gj.has_dot:
                continue
            jx, jy = float(gj.x), float(gj.y)
            if _blocked(jx, jy) or _count_cardinal_wire_arms(black_ink, jx, jy) < 3 or not _near_real_wire(jx, jy):
                continue
            if any((jx - ax) ** 2 + (jy - ay) ** 2 <= (min_j_sep + 1.0) ** 2 for ax, ay in kept_junc_pts):
                continue
            jb = (max(0.0, jx - j_half), max(0.0, jy - j_half), min(float(w), jx + j_half), min(float(h), jy + j_half))
            kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
            kept_junc_pts.append((jx, jy))
            n_junc += 1

        kept_cross_pts: List[Tuple[float, float]] = []
        if vres is not None:
            for cr in vres.crossings:
                cx_p, cy_p = float(cr.x), float(cr.y)
                if _blocked(cx_p, cy_p) or _count_cardinal_wire_arms(black_ink, cx_p, cy_p) < 4 or not _near_real_wire(cx_p, cy_p):
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep**2 for ax, ay in kept_junc_pts):
                    continue
                if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep**2 for ax, ay in kept_cross_pts):
                    continue
                cb_box: Box = (
                    max(0.0, cx_p - c_half),
                    max(0.0, cy_p - c_half),
                    min(float(w), cx_p + c_half),
                    min(float(h), cy_p + c_half),
                )
                kept.append((CROSSING_CLASS_ID, "crossing", cb_box, [(cx_p, cy_p, 2)]))
                kept_cross_pts.append((cx_p, cy_p))
                n_cross += 1

        lines = [_fmt_yolo(cid, box, kpts, w, h) for cid, _, box, kpts in kept]
        lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        vis = _render_distilled_preview_23(bgr, kept, tapped_boxes=tapped_boxes)
        cv2.imwrite(str(ov_path), vis)

        tile_cls = Counter(cname for _, cname, _, _ in kept)
        brand_cls_counts[brand].update(tile_cls)
        if split == "val":
            val_cls_counts.update(tile_cls)
            val_mosaic_cells.append((f"{tid} [{n_comp}c {tile_coils}L/{tile_tapped}tap {n_junc}j]", vis))
        else:
            train_cls_counts.update(tile_cls)
            train_mosaic_cells.append((f"{tid} [{n_comp}c {tile_coils}L/{tile_tapped}tap {n_junc}j]", vis))

        per_tile_stats.append(
            {
                "tile_id": tid,
                "schematic_id": entry["schematic_id"],
                "brand": brand,
                "split": split,
                "hard_negative": False,
                "components": n_comp,
                "cap_plus": n_cap_plus,
                "junctions": n_junc,
                "crossings": n_cross,
                "coils": tile_coils,
                "tapped_coils": tile_tapped,
                "total": len(kept),
                "classes": dict(tile_cls),
            }
        )
        print(
            f"  [{idx:2d}/{len(manifest['tiles'])}] {tid:36s} [{split:5s}] comp={n_comp:2d} ind={tile_coils} (tap={tile_tapped}) +={n_cap_plus} j={n_junc} x={n_cross}",
            flush=True,
        )

    # Save visual QC mosaics (`mosaic_new_train.png`, `mosaic_new_val.png`)
    _save_mosaic(train_mosaic_cells, out_dir / "mosaic_new_train.png", cols=5, cw=520, ch=440)
    _save_mosaic(val_mosaic_cells, out_dir / "mosaic_new_val.png", cols=4, cw=600, ch=500)

    total_cls = train_cls_counts + val_cls_counts
    total_components = sum(t["components"] for t in per_tile_stats)
    stats = {
        "total_tiles": len(per_tile_stats),
        "train_tiles": sum(1 for t in per_tile_stats if t["split"] == "train"),
        "val_tiles": sum(1 for t in per_tile_stats if t["split"] == "val"),
        "total_labels_all_23_classes": sum(total_cls.values()),
        "total_components_excl_junc_cross_plus": total_components,
        "train_total_labels": sum(train_cls_counts.values()),
        "val_total_labels": sum(val_cls_counts.values()),
        "coils": {
            "total": total_coils_train + total_coils_val,
            "tapped_total": tapped_coils_train + tapped_coils_val,
            "train_coils": total_coils_train,
            "train_tapped": tapped_coils_train,
            "val_coils": total_coils_val,
            "val_tapped": tapped_coils_val,
            "tapped_catalog": tapped_coil_catalog,
        },
        "total_class_counts": dict(total_cls.most_common()),
        "train_class_counts": dict(train_cls_counts.most_common()),
        "val_class_counts": dict(val_cls_counts.most_common()),
        "by_brand_class_counts": {b: dict(c.most_common()) for b, c in brand_cls_counts.items()},
        "keypoint_sources": dict(kp_source_counts.most_common()),
        "zero_leakage": manifest["zero_leakage"],
        "per_tile": per_tile_stats,
    }
    (out_dir / "distill_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Update manifest with summary stats too
    manifest["distill_summary"] = {
        "total_labels_all_23_classes": stats["total_labels_all_23_classes"],
        "total_components": total_components,
        "total_coils": stats["coils"]["total"],
        "tapped_coils": stats["coils"]["tapped_total"],
        "class_counts": stats["total_class_counts"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nDistillation complete! Total 23-class labels={stats['total_labels_all_23_classes']} "
        f"(components={total_components}, coils={stats['coils']['total']} / tapped={stats['coils']['tapped_total']})",
        flush=True,
    )
    return stats


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Slice 11 new 1200ppi schematics, run 2-pass Gemini-4-Neon auditing, and distill 23-class YOLO-pose labels."
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT") or DEFAULT_PROJECT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout-ms", type=int, default=240_000)
    ap.add_argument("--slice-only", action="store_true")
    ap.add_argument("--annotate-only", action="store_true")
    ap.add_argument("--distill-only", action="store_true")
    ap.add_argument("--tiles", nargs="*", help="Optional subset of tile_ids to annotate.")
    ap.add_argument("--no-pass2", action="store_true")
    ap.add_argument("--force-slice", action="store_true")
    ap.add_argument("--force-pass1", action="store_true")
    ap.add_argument("--force-pass2", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)

    if not args.distill_only:
        m_path = slice_all_new_schematics(out_dir, CURATED_TILE_SPECS, force=args.force_slice)
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        print(
            f"Sliced {manifest['total_tiles']} tiles "
            f"(train={manifest['train_tiles']} [{manifest['by_split']['train']['circuit']} circuit + {manifest['by_split']['train']['hard_negative']} HN], "
            f"val={manifest['val_tiles']} [{manifest['by_split']['val']['circuit']} circuit + {manifest['by_split']['val']['hard_negative']} HN], "
            f"zero_leakage={manifest['zero_leakage']['model_level_holdout_verified']})"
        )
        if args.slice_only:
            return

        client = _build_client(project=args.project, timeout_ms=args.timeout_ms)
        targets = list(CURATED_TILE_SPECS)
        if args.tiles:
            wanted = set(args.tiles)
            targets = [s for s in targets if s.tile_id in wanted]
            if not targets:
                raise SystemExit(f"No matching tiles for: {args.tiles}")

        circuit_targets = [s for s in targets if not s.hard_negative]
        print(
            f"\nRunning 2-pass Gemini ({args.model}, project={args.project}) on {len(circuit_targets)} circuit tiles "
            f"({len(targets) - len(circuit_targets)} hard-neg empty) with {args.workers} workers...",
            flush=True,
        )
        t0 = time.perf_counter()
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, max(1, len(targets))))) as pool:
            futs = {
                pool.submit(
                    annotate_one_tile,
                    client,
                    args.model,
                    s,
                    out_dir,
                    run_pass2=not args.no_pass2,
                    force_pass1=args.force_pass1,
                    force_pass2=args.force_pass2,
                    timeout_ms=args.timeout_ms,
                ): s
                for s in targets
            }
            done_n = 0
            for fut in as_completed(futs):
                spec = futs[fut]
                done_n += 1
                try:
                    r = fut.result()
                    results.append(r)
                    if r["status"] != "hard_negative_empty":
                        print(
                            f"[{done_n:2d}/{len(targets)}] {spec.tile_id:36s} {r['status']:9s} "
                            f"p1={r['p1']:2d} -> p2={r['p2']:2d} coils={r['coils']} (tap={r['tapped_coils']})",
                            flush=True,
                        )
                except Exception as exc:
                    errors.append({"tile_id": spec.tile_id, "error": str(exc)})
                    print(f"[{done_n:2d}/{len(targets)}] ERROR {spec.tile_id}: {exc}", flush=True)

        dt = time.perf_counter() - t0
        ref_stats = {
            "model": args.model,
            "project": args.project,
            "elapsed_sec": round(dt, 1),
            "total_targets": len(targets),
            "errors": errors,
            "by_status": dict(Counter(r["status"] for r in results)),
            "total_p1_objects": sum(r["p1"] for r in results),
            "total_p2_objects": sum(r["p2"] for r in results),
            "total_coils": sum(r["coils"] for r in results),
            "total_tapped_coils": sum(r["tapped_coils"] for r in results),
            "tiles": sorted(results, key=lambda r: r["tile_id"]),
        }
        (out_dir / "refinement_stats.json").write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")
        print(
            f"\nGemini annotation finished in {dt:.1f}s | status={ref_stats['by_status']} | "
            f"p1={ref_stats['total_p1_objects']} -> p2={ref_stats['total_p2_objects']} | "
            f"coils={ref_stats['total_coils']} (tapped={ref_stats['total_tapped_coils']}) | errors={len(errors)}",
            flush=True,
        )
        if errors:
            sys.exit(1)
        if args.annotate_only:
            return

    distill_new_brand_tiles(out_dir)


if __name__ == "__main__":
    main()
