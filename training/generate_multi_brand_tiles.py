#!/usr/bin/env python3
"""
Multi-Brand Overlapping Schematic Tile Extractor & Iterative 2-Pass Gemini Annotator
covering THREE vintage service-manual schematics:
  1. Toshiba SA-725 (`schematics/toshiba_sa725.jpg`, 13200x10200)
  2. Pioneer SX-550 (`schematics/pioneer_sx550.png`, 9527x6806)
  3. Yamaha CR-620  (`schematics/yamaha_cr620.jpg`, 10200x13200 -> 13200x10200 upright)

Design guarantees:
  - Sets aside a small, representative, spatially disjoint validation set for EACH brand
    (7 Toshiba + 7 Pioneer + 8 Yamaha = 22 held-out val tiles, including 1 hard-negative
    legend/package tile per brand).
  - Extracts MANY overlapping native-resolution training tiles (35-45% overlap) across
    all circuit stages + hard-negative legend/table/3D-package regions of all 3 brands,
    while programmatically guaranteeing **strictly 0 px overlap** between EVERY train
    tile and EVERY val tile on the same schematic!
  - Automatically reuses existing verified Yamaha annotations from `training/yamaha_tiles/`
    to avoid redundant Gemini API calls.
  - Annotates all new circuit tiles using iterative 2-pass Gemini (`gemini-4-neon` via
    Vertex AI ADC or GEMINI_API_KEY): Pass 1 structured 0..1000 localization -> visual
    color-coded overlay -> Pass 2 dual-image audit & refinement.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS < 300_000_000:
    Image.MAX_IMAGE_PIXELS = 300_000_000

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.generate_yamaha_tiles import (
    CLASS_COLORS_BGR,
    ComponentClass,
    YamahaObject,
    YamahaPass1Annotation,
    YamahaPass2Annotation,
    _build_client,
    render_annotation_overlay,
)


def _sanitize_objects(objs: Sequence[YamahaObject]) -> List[YamahaObject]:
    cleaned: List[YamahaObject] = []
    for o in objs:
        y0 = max(0, min(1000, int(min(o.ymin, o.ymax))))
        y1 = max(0, min(1000, int(max(o.ymin, o.ymax))))
        x0 = max(0, min(1000, int(min(o.xmin, o.xmax))))
        x1 = max(0, min(1000, int(max(o.xmin, o.xmax))))
        if (x1 - x0) < 4 or (y1 - y0) < 4:
            continue
        cleaned.append(
            YamahaObject(
                cls=o.cls,
                ymin=y0,
                xmin=x0,
                ymax=y1,
                xmax=x1,
                refdes=o.refdes,
                part_number=o.part_number,
            )
        )
    return cleaned

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "multi_brand_tiles"
EXISTING_YAMAHA_DIR = REPO_ROOT / "training" / "yamaha_tiles"

BRAND_SOURCES: Dict[str, Dict[str, Any]] = {
    "toshiba": {
        "name": "Toshiba SA-725",
        "path": REPO_ROOT / "schematics" / "toshiba_sa725.jpg",
        "rotate_ccw": 0,
        "base_tile_size": 1360,
        "overlap_stride": 820,
        "circuit_roi": (1100, 1250, 12500, 8950),
    },
    "pioneer": {
        "name": "Pioneer SX-550",
        "path": REPO_ROOT / "schematics" / "pioneer_sx550.png",
        "rotate_ccw": 0,
        "base_tile_size": 980,
        "overlap_stride": 590,
        "circuit_roi": (820, 1250, 8450, 5780),
    },
    "yamaha": {
        "name": "Yamaha CR-620",
        "path": REPO_ROOT / "schematics" / "yamaha_cr620.jpg",
        "rotate_ccw": 90,
        "base_tile_size": 1000,
        "overlap_stride": 620,
        "circuit_roi": (550, 1500, 10850, 8850),
    },
}


@dataclass(frozen=True)
class MultiBrandTileSpec:
    tile_id: str
    brand: str
    split: Literal["train", "val"]
    hard_negative: bool
    stage: str
    x: int
    y: int
    w: int
    h: int
    notes: str = ""
    reuse_yamaha_id: Optional[str] = None


def _rects_overlap(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
    margin: int = 0,
) -> bool:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return not (
        ax0 + aw + margin <= bx0
        or bx0 + bw + margin <= ax0
        or ay0 + ah + margin <= by0
        or by0 + bh + margin <= ay0
    )


def _rect_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax0 + aw, bx0 + bw), min(ay0 + ah, by0 + bh)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    return float(inter) / float(max(1, aw * ah + bw * bh - inter))


# ---------------------------------------------------------------------------
# Held-Out Validation Tile Definitions (Spatially Disjoint Per Brand!)
# ---------------------------------------------------------------------------

TOSHIBA_VAL_SPECS: List[MultiBrandTileSpec] = [
    MultiBrandTileSpec(
        "toshiba_val_01_mpx_upc1161", "toshiba", "val", False, "mpx",
        7260, 1560, 1840, 1820,
        "Pink 16-pin DIP Q201 uPC1161, L201/L202, R203..R209, C202..C217, red voltage boxes",
    ),
    MultiBrandTileSpec(
        "toshiba_val_02_eq_rc4558", "toshiba", "val", False, "equalizer",
        2920, 5480, 1840, 1620,
        "EQ Amp pink dual op-amp Q301 RC4558P-L, RIAA R301..R316, C301..C316",
    ),
    MultiBrandTileSpec(
        "toshiba_val_03_pwr_stk463_r", "toshiba", "val", False, "power_amp",
        10560, 5080, 1460, 1740,
        "Right Power Amp pink hybrid triangle Q501-2 STK-463 1/2, R501..R513, C503..C509",
    ),
    MultiBrandTileSpec(
        "toshiba_val_04_frontend_rf", "toshiba", "val", False, "front_end",
        1460, 1420, 1500, 1380,
        "FM Front-End 3SK45 dual-gate MOSFET, coils, TC01/TC02 trimcaps, 300/75 antenna",
    ),
    MultiBrandTileSpec(
        "toshiba_val_05_if_t104_diodes", "toshiba", "val", False, "if_detector",
        5780, 3880, 1320, 1320,
        "IF detector transformer T104, D102..D105 1N60 diodes, R118..R123, C126..C131",
    ),
    MultiBrandTileSpec(
        "toshiba_val_06_psu_reg", "toshiba", "val", False, "power_supply",
        9540, 1720, 1260, 1780,
        "PSU Q901 2SC496, D902 1S1885, D907 02Z15A zener, C904..C908, F902",
    ),
    MultiBrandTileSpec(
        "toshiba_val_07_hn_pkg_left", "toshiba", "val", True, "hard_negative_pkg",
        540, 6820, 1320, 1880,
        "Hard negative: left 3D IC package drawings HA-11211 & STK-463",
    ),
]

TOSHIBA_HERO_TRAIN_SPECS: List[MultiBrandTileSpec] = [
    # Pink 18-pin DIP IC Q103 HA11211 — 3 overlapping shifted framings (all cleanly disjoint from val_05 at x>=5780,y>=3880!)
    MultiBrandTileSpec(
        "toshiba_tr_h01_if_ha11211_left", "toshiba", "train", False, "if_ic",
        4780, 2450, 2220, 1425,
        "Left-shifted overlapping view of full pink 18-pin DIP Q103 HA11211 + Z102 + R107 + L103 + C104/C105",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h02_if_ha11211_center", "toshiba", "train", False, "if_ic",
        5080, 2460, 2040, 1415,
        "Centered overlapping view of full pink 18-pin DIP Q103 HA11211 + L103 + T101 + R125..R127",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h03_if_ha11211_right", "toshiba", "train", False, "if_ic",
        5180, 2480, 2070, 1395,
        "Right-shifted overlapping view of full pink 18-pin DIP Q103 HA11211 + D108 + C132 + R201/R202",
    ),
    # Pink 8-pin dual op-amp Q401 RC4558P-L (Tone Amp) — 3 overlapping framings
    MultiBrandTileSpec(
        "toshiba_tr_h04_tone_rc4558_upper", "toshiba", "train", False, "tone_amp",
        7320, 5880, 1680, 1740,
        "Upper Tone Amp full pink dual op-amp Q401 RC4558P-L + R421..R434 + C407..C417",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h05_tone_rc4558_center", "toshiba", "train", False, "tone_amp",
        7420, 6220, 1680, 1520,
        "Centered Tone Amp pink dual op-amp Q401 RC4558P-L + feedback caps/resistors",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h06_tone_rc4558_lower", "toshiba", "train", False, "tone_amp",
        7340, 6820, 1680, 1520,
        "Lower Tone Amp Q401 RC4558P-L + R419..R444 + C412..C424 + S405",
    ),
    # Left Power Amp pink hybrid triangle Q501-1 STK-463 1/2 — 3 overlapping framings (x+w <= 10555 < val_03 x=10560)
    MultiBrandTileSpec(
        "toshiba_tr_h07_pwr_stk463_l_top", "toshiba", "train", False, "power_amp",
        9080, 5050, 1475, 1420,
        "Upper Left Power Amp full pink triangle Q501-1 STK-463 1/2 + C501/C511 + R517 + red voltages",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h08_pwr_stk463_l_mid", "toshiba", "train", False, "power_amp",
        9080, 5360, 1475, 1540,
        "Full Left Power Amp pink triangle Q501-1 STK-463 1/2 + R502..R514 + C504..C510",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h09_pwr_stk463_l_low", "toshiba", "train", False, "power_amp",
        9180, 5420, 1375, 1780,
        "Lower Left Power Amp full pink triangle Q501-1 STK-463 1/2 + R504..R514 + C504..C510 + F502",
    ),
    # FM IF Q101 2SC1923-0 & AM IF Q102 2SC941-Y + Front End 2SC535/2SC461
    MultiBrandTileSpec(
        "toshiba_tr_h10_frontend_2sc535", "toshiba", "train", False, "front_end",
        2990, 1360, 1440, 1440,
        "Front-End 2SC535 NPN, IFT coil, R001..R003, C004..C006",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h11_frontend_2sc461", "toshiba", "train", False, "front_end",
        2100, 2830, 1460, 1180,
        "Front-End 2SC461 local oscillator, TC03, C001..C005, coils, grounds",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h12_fm_if_q101", "toshiba", "train", False, "if_amp",
        4380, 1260, 1500, 1380,
        "FM-IF Q101 2SC1923-0, Z101 ceramic filter, L101/L102, R101..R106, C101..C105",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h13_if_t101_top", "toshiba", "train", False, "if_amp",
        5520, 1320, 1620, 1380,
        "IF Amp T101 dual-coil transformer, R108..R111, C106..C111",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h14_am_if_q102", "toshiba", "train", False, "am_if",
        2480, 3720, 1680, 1460,
        "AM-IF Q102 2SC941-Y, L104/L105/L106 AM ANT coils, T102 transformer, R112..R115",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h15_am_t103_left", "toshiba", "train", False, "am_if",
        4120, 3855, 1620, 1360,
        "AM-IF T103 transformer, D101 1S1555, R116/R117, C123..C125 (shifted below HA11211)",
    ),
    # MPX diodes & PSU transformer / bridge rectifier
    MultiBrandTileSpec(
        "toshiba_tr_h16_mpx_diodes", "toshiba", "train", False, "mpx",
        7180, 3420, 1740, 1560,
        "MPX D201/D202 1S1555, D104..D108 1S1555, R215..R218, C212..C214, C134",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h17_psu_bridge_low", "toshiba", "train", False, "power_supply",
        9600, 3540, 1760, 1480,
        "PSU M4C-41 diode bridge, D903..D906 RD22F zeners & 1S1555, R905..R908, C909..C912",
    ),
    MultiBrandTileSpec(
        "toshiba_tr_h18_psu_t901_ac", "toshiba", "train", False, "power_supply",
        10840, 1720, 1560, 1860,
        "AC Power Transformer T901, F901 fuse, C901..C903, S901",
    ),
    # Hard-negative empty tiles (left 3D packages above y=6780, title banner, bottom switch table)
    MultiBrandTileSpec("toshiba_tr_hn01_pkg_bjts", "toshiba", "train", True, "hard_negative_pkg", 520, 3450, 1180, 2150, "Hard neg: 2SC941, 2SC1923, 2SC496 3D TO-92 drawings"),
    MultiBrandTileSpec("toshiba_tr_hn02_pkg_rc4558_upc", "toshiba", "train", True, "hard_negative_pkg", 520, 5580, 1280, 1220, "Hard neg: RC4558P & uPC1161 3D DIP package drawings"),
    MultiBrandTileSpec("toshiba_tr_hn03_title_banner", "toshiba", "train", True, "hard_negative_text", 5200, 180, 3200, 920, "Hard neg: 9. SCHEMATIC DIAGRAM title banner"),
    MultiBrandTileSpec("toshiba_tr_hn04_switch_table", "toshiba", "train", True, "hard_negative_text", 7600, 8280, 1820, 940, "Hard neg: S101..S901 switch position legend table"),
    MultiBrandTileSpec("toshiba_tr_hn05_sp_terminals", "toshiba", "train", True, "hard_negative_conn", 9450, 8100, 2750, 1000, "Hard neg: SP TERMINAL A/B connector blocks"),
    MultiBrandTileSpec("toshiba_tr_hn06_footer_fig", "toshiba", "train", True, "hard_negative_text", 4800, 8950, 2400, 900, "Hard neg: Figure 16 / page number footer"),
]


PIONEER_VAL_SPECS: List[MultiBrandTileSpec] = [
    MultiBrandTileSpec(
        "pioneer_val_01_am_ic_ha1138", "pioneer", "val", False, "am_ic",
        1900, 3280, 1260, 1120,
        "AM Tuner 16-pin DIP Q2 HA1138, F1 ceramic filter, 1S2473 diodes, passives",
    ),
    MultiBrandTileSpec(
        "pioneer_val_02_phono_ta7136p", "pioneer", "val", False, "phono_eq",
        960, 4700, 1340, 1140,
        "Phono EQ dual 7-pin op-amp Q10/Q11 TA7136P + RIAA resistors/caps",
    ),
    MultiBrandTileSpec(
        "pioneer_val_03_rf_frontend", "pioneer", "val", False, "rf_frontend",
        880, 1360, 1360, 1100,
        "RF Front-End Q1 2SK55, Q2 2SC535, RF coils, transformers, 300/75 antenna",
    ),
    MultiBrandTileSpec(
        "pioneer_val_04_af_muting", "pioneer", "val", False, "af_muting",
        6000, 980, 1180, 1120,
        "AF Muting AWM-101: Q1/Q2 2SK30AW, 2SC945A, 2SA733, 1S2473 diodes",
    ),
    MultiBrandTileSpec(
        "pioneer_val_05_pwr_amp_lower", "pioneer", "val", False, "power_amp",
        6740, 2940, 1280, 1160,
        "Lower Power Amp: 2SA798, 2SA738, 2SC1438, 2SC1211, 2SA815, 2SD526, STV3H",
    ),
    MultiBrandTileSpec(
        "pioneer_val_06_psu_reg", "pioneer", "val", False, "power_supply",
        5840, 4600, 1260, 1140,
        "PSU Regulator: 2SC945A, 2SD313, 2SA816, WZ-140 zener, BZ-320",
    ),
    MultiBrandTileSpec(
        "pioneer_val_07_hn_switch_table", "pioneer", "val", True, "hard_negative_text",
        2760, 1020, 1660, 1120,
        "Hard negative: SWITCHES legend table",
    ),
]

PIONEER_HERO_TRAIN_SPECS: List[MultiBrandTileSpec] = [
    # 16-pin DIP Q4 HA1137 — 3 overlapping shifted framings (all 100% full IC, staying y+h <= 3260 < val_01 y=3280)
    MultiBrandTileSpec("pioneer_tr_h01_ha1137_left", "pioneer", "train", False, "fm_if_ic", 2280, 2240, 1320, 1020, "Left-shifted full Q4 HA1137 16-pin DIP IC + surrounding R/C"),
    MultiBrandTileSpec("pioneer_tr_h02_ha1137_center", "pioneer", "train", False, "fm_if_ic", 2400, 2240, 1320, 1020, "Centered full Q4 HA1137 16-pin DIP IC + T5 discriminator transformer"),
    MultiBrandTileSpec("pioneer_tr_h03_ha1137_right", "pioneer", "train", False, "fm_if_ic", 2430, 2240, 1480, 1020, "Right-shifted full Q4 HA1137 + T5 coil + bridge into MPX"),
    # 14-pin DIP Q5 HA1156W-P — 3 overlapping shifted framings (all 100% full IC)
    MultiBrandTileSpec("pioneer_tr_h04_ha1156_left", "pioneer", "train", False, "mpx_ic", 3920, 2220, 1120, 1080, "Left-shifted full Q5 HA1156W-P 14-pin DIP + 1S2473 diodes"),
    MultiBrandTileSpec("pioneer_tr_h05_ha1156_center", "pioneer", "train", False, "mpx_ic", 4000, 2220, 1280, 1080, "Centered full Q5 HA1156W-P 14-pin DIP + VR1 + surrounding caps/resistors"),
    MultiBrandTileSpec("pioneer_tr_h06_ha1156_right", "pioneer", "train", False, "mpx_ic", 4030, 2220, 1460, 1080, "Right-shifted full Q5 HA1156W-P + Q6 2SC945 + 1S2473"),
    # RF osc + AM antenna + Mic preamp + Upper Power Amp + Tone/Volume + AC Power Xfmr
    MultiBrandTileSpec("pioneer_tr_h07_rf_osc_2sc461", "pioneer", "train", False, "rf_osc", 920, 2480, 1280, 780, "Q3 2SC461 RF osc + coils + L1/T3 AM bar antenna"),
    MultiBrandTileSpec("pioneer_tr_h08_mic_preamp", "pioneer", "train", False, "mic_preamp", 920, 3520, 950, 1120, "Mic preamp Q13 2SC1312 + passives"),
    MultiBrandTileSpec("pioneer_tr_h09_pwr_upper_l", "pioneer", "train", False, "power_amp", 6020, 2120, 1120, 800, "Upper Power Amp input + 2SA798 + VR tone"),
    MultiBrandTileSpec("pioneer_tr_h10_pwr_upper_r", "pioneer", "train", False, "power_amp", 6740, 2120, 1180, 800, "Upper Power Amp drivers/outputs 2SA738, 2SC1438, 2SB536, STV3H, W06A"),
    MultiBrandTileSpec("pioneer_tr_h11_tone_vol_top", "pioneer", "train", False, "tone_amp", 4120, 3360, 1320, 1060, "AF Preamp/Tone Q1/Q2 2SA725 + passives"),
    MultiBrandTileSpec("pioneer_tr_h12_tone_vol_bot", "pioneer", "train", False, "tone_amp", 4320, 4120, 1340, 1140, "Volume/Balance Control + 2SA725/2SC1312 differential amps"),
    MultiBrandTileSpec("pioneer_tr_h13_psu_xfmr_rect", "pioneer", "train", False, "power_supply", 7130, 4120, 1280, 1240, "Power transformer T1 + ERC01-02 / 1S1886 rectifiers + AC line"),
    # Hard-negative empty tiles
    MultiBrandTileSpec("pioneer_tr_hn01_title_banner", "pioneer", "train", True, "hard_negative_text", 260, 240, 2200, 920, "Hard neg: 2. SX-550 HG MODEL title banner"),
    MultiBrandTileSpec("pioneer_tr_hn02_notes_res_cap", "pioneer", "train", True, "hard_negative_text", 4480, 1020, 1480, 1040, "Hard neg: RESISTORS/CAPACITORS/SIGNAL VOLTAGE notes block"),
    MultiBrandTileSpec("pioneer_tr_hn03_blank_top_r", "pioneer", "train", True, "hard_negative_blank", 7320, 350, 1700, 1200, "Hard neg: SX-550/HG top-right margin & border"),
    MultiBrandTileSpec("pioneer_tr_hn04_blank_bot_l", "pioneer", "train", True, "hard_negative_blank", 260, 5880, 2200, 820, "Hard neg: bottom-left sheet border frame"),
    MultiBrandTileSpec("pioneer_tr_hn05_blank_bot_r", "pioneer", "train", True, "hard_negative_blank", 6800, 5820, 2200, 860, "Hard neg: bottom-right sheet border frame"),
    MultiBrandTileSpec("pioneer_tr_hn06_sp_jacks_r", "pioneer", "train", True, "hard_negative_conn", 8020, 2200, 1000, 1120, "Hard neg: speaker/headphone jack legend & terminals"),
]


def _load_upright_brand_image(brand: str) -> np.ndarray:
    cfg = BRAND_SOURCES[brand]
    img = cv2.imread(str(cfg["path"]), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read {cfg['path']}")
    rot = int(cfg["rotate_ccw"])
    if rot == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif rot == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rot == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def _tile_ink_and_edge_stats(crop: np.ndarray) -> Tuple[float, float]:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    max_ch = crop.max(axis=2)
    ink = ((gray < 175) & (max_ch < 195)) | (gray < 145)
    ink_dens = float(ink.mean())
    edges = cv2.Canny(gray, 60, 160) > 0
    edge_dens = float(edges.mean())
    return ink_dens, edge_dens


def _generate_overlapping_grid_tiles(
    brand: str,
    img: np.ndarray,
    val_specs: Sequence[MultiBrandTileSpec],
    existing_train_specs: Sequence[MultiBrandTileSpec],
    *,
    max_new_tiles: int,
    val_margin: int = 16,
    max_iou_with_existing: float = 0.62,
) -> List[MultiBrandTileSpec]:
    """
    Generate dense overlapping native-resolution training tiles across ink-active
    circuit regions while guaranteeing STRICTLY 0 px overlap with every val tile
    and avoiding near-duplicate overlap (> max_iou_with_existing) with existing train tiles.
    """
    cfg = BRAND_SOURCES[brand]
    ih, iw = img.shape[:2]
    ts = int(cfg["base_tile_size"])
    stride = int(cfg["overlap_stride"])
    rx0, ry0, rx1, ry1 = cfg["circuit_roi"]
    rx0, ry0 = max(0, rx0), max(0, ry0)
    rx1, ry1 = min(iw, rx1), min(ih, ry1)

    val_rects = [(v.x, v.y, v.w, v.h) for v in val_specs]
    hn_rects = [(t.x, t.y, t.w, t.h) for t in existing_train_specs if t.hard_negative]
    kept_rects = [(t.x, t.y, t.w, t.h) for t in existing_train_specs]

    candidates: List[Tuple[float, int, int, int, int]] = []
    # Scan two staggered grids (offset 0 and offset stride//2) so gaps around val rects get rich coverage
    y_starts = list(range(ry0, max(ry0 + 1, ry1 - ts + 1), stride))
    if y_starts and y_starts[-1] + ts < ry1 - 120:
        y_starts.append(max(ry0, ry1 - ts))
    x_starts = list(range(rx0, max(rx0 + 1, rx1 - ts + 1), stride))
    if x_starts and x_starts[-1] + ts < rx1 - 120:
        x_starts.append(max(rx0, rx1 - ts))

    for y0 in y_starts:
        for x0 in x_starts:
            rect = (x0, y0, min(ts, iw - x0), min(ts, ih - y0))
            if rect[2] < int(ts * 0.7) or rect[3] < int(ts * 0.7):
                continue
            if any(_rects_overlap(rect, vr, margin=val_margin) for vr in val_rects):
                continue
            if any(_rects_overlap(rect, hr, margin=0) for hr in hn_rects):
                continue
            crop = img[rect[1] : rect[1] + rect[3], rect[0] : rect[0] + rect[2]]
            idens, edens = _tile_ink_and_edge_stats(crop)
            # Filter out empty/sparse wire-only margins and dense solid dark blocks
            if idens < 0.028 or idens > 0.24 or edens < 0.025:
                continue
            # Prefer richly detailed circuit tiles (around 6-14% ink, high edge activity)
            score = edens * (1.0 - min(0.7, abs(idens - 0.085) * 4.5))
            candidates.append((score, rect[0], rect[1], rect[2], rect[3]))

    # Sort descending by circuit richness, then greedily accept while keeping train overlap <= 62% IoU
    candidates.sort(key=lambda c: c[0], reverse=True)
    added: List[MultiBrandTileSpec] = []
    idx = 1
    for score, x0, y0, tw, th in candidates:
        if len(added) >= max_new_tiles:
            break
        rect = (x0, y0, tw, th)
        if any(_rect_iou(rect, kr) > max_iou_with_existing for kr in kept_rects):
            continue
        kept_rects.append(rect)
        added.append(
            MultiBrandTileSpec(
                tile_id=f"{brand}_tr_ov_{idx:02d}",
                brand=brand,
                split="train",
                hard_negative=False,
                stage="overlap_grid",
                x=x0,
                y=y0,
                w=tw,
                h=th,
                notes=f"Auto-selected overlapping grid tile (score={score:.4f})",
            )
        )
        idx += 1
    return added


def build_all_tile_specs(images_by_brand: Dict[str, np.ndarray]) -> List[MultiBrandTileSpec]:
    all_specs: List[MultiBrandTileSpec] = []

    # 1. Toshiba SA-725: 7 disjoint val + 24 hero/hn train + up to 28 overlapping grid train (~52 train, 7 val)
    toshiba_grid = _generate_overlapping_grid_tiles(
        "toshiba",
        images_by_brand["toshiba"],
        TOSHIBA_VAL_SPECS,
        TOSHIBA_HERO_TRAIN_SPECS,
        max_new_tiles=28,
        val_margin=16,
        max_iou_with_existing=0.58,
    )
    all_specs.extend(TOSHIBA_HERO_TRAIN_SPECS)
    all_specs.extend(toshiba_grid)
    all_specs.extend(TOSHIBA_VAL_SPECS)

    # 2. Pioneer SX-550: 7 disjoint val + 19 hero/hn train + up to 30 overlapping grid train (~49 train, 7 val)
    pioneer_grid = _generate_overlapping_grid_tiles(
        "pioneer",
        images_by_brand["pioneer"],
        PIONEER_VAL_SPECS,
        PIONEER_HERO_TRAIN_SPECS,
        max_new_tiles=30,
        val_margin=16,
        max_iou_with_existing=0.58,
    )
    all_specs.extend(PIONEER_HERO_TRAIN_SPECS)
    all_specs.extend(pioneer_grid)
    all_specs.extend(PIONEER_VAL_SPECS)

    # 3. Yamaha CR-620: reuse ALL 36 existing cached train + 8 existing disjoint val, PLUS up to 26 NEW overlapping train tiles!
    ym = json.loads((EXISTING_YAMAHA_DIR / "manifest.json").read_text(encoding="utf-8"))
    yamaha_existing_train: List[MultiBrandTileSpec] = []
    yamaha_val: List[MultiBrandTileSpec] = []
    for t in ym["tiles"]:
        spec = MultiBrandTileSpec(
            tile_id=f"yamaha_{t['tile_id']}",
            brand="yamaha",
            split=t["split"],
            hard_negative=bool(t["hard_negative"]),
            stage=str(t.get("stage", "yamaha")),
            x=int(t["x"]),
            y=int(t["y"]),
            w=int(t["w"]),
            h=int(t["h"]),
            notes=str(t.get("notes", "")),
            reuse_yamaha_id=str(t["tile_id"]),
        )
        if spec.split == "val":
            yamaha_val.append(spec)
        else:
            yamaha_existing_train.append(spec)

    yamaha_extra_grid = _generate_overlapping_grid_tiles(
        "yamaha",
        images_by_brand["yamaha"],
        yamaha_val,
        yamaha_existing_train,
        max_new_tiles=26,
        val_margin=16,
        max_iou_with_existing=0.55,
    )
    all_specs.extend(yamaha_existing_train)
    all_specs.extend(yamaha_extra_grid)
    all_specs.extend(yamaha_val)

    # Programmatic ZERO-OVERLAP verification between every train tile and every val tile per brand!
    for brand in ("toshiba", "pioneer", "yamaha"):
        b_tr = [s for s in all_specs if s.brand == brand and s.split == "train"]
        b_va = [s for s in all_specs if s.brand == brand and s.split == "val"]
        for tr in b_tr:
            for va in b_va:
                if _rects_overlap((tr.x, tr.y, tr.w, tr.h), (va.x, va.y, va.w, va.h), margin=0):
                    raise AssertionError(
                        f"TRAIN/VAL OVERLAP VIOLATION on {brand}: {tr.tile_id} {(tr.x,tr.y,tr.w,tr.h)} "
                        f"overlaps {va.tile_id} {(va.x,va.y,va.w,va.h)}"
                    )
    return all_specs


def _save_layout_overview(brand: str, img: np.ndarray, specs: Sequence[MultiBrandTileSpec], out_path: Path) -> None:
    h, w = img.shape[:2]
    scale = 2000.0 / float(max(w, h))
    ov = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    for s in specs:
        x0 = int(round(s.x * scale))
        y0 = int(round(s.y * scale))
        x1 = int(round((s.x + s.w) * scale))
        y1 = int(round((s.y + s.h) * scale))
        if s.split == "val":
            col = (0, 0, 235) if not s.hard_negative else (0, 120, 255)
            thick = 3
        else:
            col = (0, 175, 45) if not s.hard_negative else (180, 110, 20)
            thick = 2
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, thick)
        short = s.tile_id.replace(f"{brand}_", "")
        cv2.putText(ov, short[:18], (x0 + 4, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), ov, [cv2.IMWRITE_JPEG_QUALITY, 86])


def slice_all_brands(out_dir: Path, force: bool = False) -> Tuple[Path, List[MultiBrandTileSpec]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    anno_dir = out_dir / "annotations"
    p1_dir = out_dir / "annotations_pass1"
    img_dir.mkdir(parents=True, exist_ok=True)
    anno_dir.mkdir(parents=True, exist_ok=True)
    p1_dir.mkdir(parents=True, exist_ok=True)

    images_by_brand = {b: _load_upright_brand_image(b) for b in ("toshiba", "pioneer", "yamaha")}
    specs = build_all_tile_specs(images_by_brand)

    manifest_tiles: List[Dict[str, Any]] = []
    for s in specs:
        img = images_by_brand[s.brand]
        ih, iw = img.shape[:2]
        x0 = max(0, min(iw - 1, s.x))
        y0 = max(0, min(ih - 1, s.y))
        x1 = max(x0 + 1, min(iw, s.x + s.w))
        y1 = max(y0 + 1, min(ih, s.y + s.h))
        dst_img = img_dir / f"{s.tile_id}.png"
        if force or not dst_img.is_file():
            crop = img[y0:y1, x0:x1]
            cv2.imwrite(str(dst_img), crop)

        # Reuse cached Yamaha Gemini annotations cleanly when available (zero wasted API calls!)
        if s.reuse_yamaha_id and not s.hard_negative:
            src_p2 = EXISTING_YAMAHA_DIR / "annotations" / f"{s.reuse_yamaha_id}.json"
            src_p1 = EXISTING_YAMAHA_DIR / "annotations_pass1" / f"{s.reuse_yamaha_id}.json"
            dst_p2 = anno_dir / f"{s.tile_id}.json"
            dst_p1 = p1_dir / f"{s.tile_id}.json"
            if src_p2.is_file() and (force or not dst_p2.is_file()):
                shutil.copy2(src_p2, dst_p2)
            if src_p1.is_file() and (force or not dst_p1.is_file()):
                shutil.copy2(src_p1, dst_p1)

        d = asdict(s)
        d["x"], d["y"], d["w"], d["h"] = x0, y0, x1 - x0, y1 - y0
        d["image_path"] = f"images/{s.tile_id}.png"
        d["annotation_path"] = None if s.hard_negative else f"annotations/{s.tile_id}.json"
        d["label_path"] = f"labels_distilled/{s.tile_id}.txt"
        manifest_tiles.append(d)

    for brand in ("toshiba", "pioneer", "yamaha"):
        b_specs = [s for s in specs if s.brand == brand]
        _save_layout_overview(brand, images_by_brand[brand], b_specs, out_dir / f"layout_{brand}.jpg")

    by_brand: Dict[str, Dict[str, int]] = {}
    for brand in ("toshiba", "pioneer", "yamaha"):
        bs = [s for s in specs if s.brand == brand]
        by_brand[brand] = {
            "total": len(bs),
            "train": sum(1 for s in bs if s.split == "train"),
            "train_circuit": sum(1 for s in bs if s.split == "train" and not s.hard_negative),
            "train_hard_negative": sum(1 for s in bs if s.split == "train" and s.hard_negative),
            "val": sum(1 for s in bs if s.split == "val"),
            "val_circuit": sum(1 for s in bs if s.split == "val" and not s.hard_negative),
            "val_hard_negative": sum(1 for s in bs if s.split == "val" and s.hard_negative),
        }

    manifest = {
        "brands": {
            b: {
                "name": BRAND_SOURCES[b]["name"],
                "source_schematic": str(BRAND_SOURCES[b]["path"].relative_to(REPO_ROOT)),
                "upright_size": [int(images_by_brand[b].shape[1]), int(images_by_brand[b].shape[0])],
                "rotate_ccw": int(BRAND_SOURCES[b]["rotate_ccw"]),
            }
            for b in ("toshiba", "pioneer", "yamaha")
        },
        "total_tiles": len(specs),
        "train_tiles": sum(1 for s in specs if s.split == "train"),
        "val_tiles": sum(1 for s in specs if s.split == "val"),
        "by_brand": by_brand,
        "train_val_overlap_verified_zero": True,
        "tiles": manifest_tiles,
    }
    m_path = out_dir / "manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return m_path, specs


# ---------------------------------------------------------------------------
# Brand-Specific Gemini 2-Pass Annotation Prompts
# ---------------------------------------------------------------------------

BRAND_PASS1_RULES: Dict[str, str] = {
    "toshiba": """You are an expert electronics schematic annotator labeling a native-resolution tile from a 1970s Toshiba SA-725 stereo receiver service manual for YOLOv11n-pose object detection.

Coordinates: Return tight bounding boxes `[ymin, xmin, ymax, xmax]` as integers in `[0..1000]` where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right.

STRICT TOSHIBA SA-725 CLASS RULES:
1. `ic` (CRITICAL!): Pink/red halftone-shaded rectangular DIP integrated circuits (`Q103 HA11211` 18-pin, `Q201 uPC1161` 16-pin) with circled pin-number badges (`①..⑱`) sitting along their border. Draw ONE single tight bounding box covering the ENTIRE shaded rectangular IC body INCLUDING its perimeter circled pin badges. NEVER split one IC into multiple boxes!
2. `opamp` (CRITICAL!): Pink/red halftone-shaded triangular amplifier/hybrid ICs (`Q301 RC4558P-L`, `Q401 RC4558P-L`, `Q501-1 STK-463`, `Q501-2 STK-463`) with circled pin badges on their edges. Draw ONE single tight box covering the entire pink triangle body including its circled pin badges!
3. `gnd` (CRITICAL!): Toshiba draws chassis ground as a short horizontal bar with 3 diagonal downward-left teeth (`⏚`). ALWAYS label EVERY 3-tooth chassis ground comb as `gnd`! NEVER label them as `antenna`!
4. `antenna`: Only label FM/AM aerial terminals (`300Ω` / `75Ω` / AM-EXT) if an explicit antenna/fork symbol is drawn (NOT ground combs!).
5. `polcap` vs `cap`:
   - `polcap`: Electrolytic capacitor — ONE thick hollow/hatched rectangular plate + ONE thin bar + `+` sign (ratings like `4.7/35`, `47/50`, `100/16`, `470/16`, `6800/35`).
   - `cap`: Plain two-bar capacitor (`||` or `=`) or variable trimmer capacitor with diagonal arrow (`TC01..TC05`, `C001..C005`).
6. `res`: Zig-zag resistors (`R...`) and variable potentiometers (`R401..R404` with wiper arrow). Tight box around the zig-zag body only (exclude text).
7. `ind` vs `transformer`:
   - `ind`: Single coil / choke (`L101..L106`, `L201/L202`, single RF coils).
   - `transformer`: Coupled multi-winding IF cans (`T101..T104`, `IFT`) and AC power transformer (`T901`). Tight box covering the coupled windings.
8. `diode` vs `zener`:
   - `diode`: Solid triangle + straight bar (`1N60`, `1S1555`, `1S1885`, and each of the 4 diodes inside bridge `M4C-41` if distinct, OR the individual bridge diodes).
   - `zener`: Triangle + bent/Z-shaped cathode bar (`D907 02Z15A`, `D903/D904 RD22F`).
9. `npn`, `pnp`, `nmos`, `njf`:
   - `nmos`: Dual-gate MOSFET `3SK45` in FM Front End.
   - `npn`: Circled BJT with outward emitter arrow (`2SC535`, `2SC461`, `2SC1923`, `2SC941`, `2SC496`).
   - `pnp`: Circled BJT with inward emitter arrow.
10. DO NOT LABEL:
   - **Red boxed DC voltage callouts** (`[30V]`, `[29.5V]`, `[0V]`, `[-1.25V]`, `[14.5V]`, `[5.6V]`, `[13V]`, `[1.9V]`) and their red pointer arrows — NEVER label these!
   - Stippled pink/gray highlight bands along wires, ceramic filters (`Z101`, `Z102`), rotary switches (`S401..S501`), fuses (`F901/F902`, `F501/F502`), meters (`N201`, `N202`), DIN/RCA jacks (`J301..J503`), terminal blocks, dashed shield boxes, text labels, wires, junction dots, or crossings.
   - Heavily clipped border fragments (<50% visible). If no components exist, return `objects: []`.

Scan systematically top-to-bottom, left-to-right. Return strictly valid JSON.""",
    "pioneer": """You are an expert electronics schematic annotator labeling a native-resolution tile from a 1976 Pioneer SX-550 stereo receiver service manual for YOLOv11n-pose object detection.

Coordinates: Return tight bounding boxes `[ymin, xmin, ymax, xmax]` as integers in `[0..1000]` where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right.

STRICT PIONEER SX-550 CLASS RULES:
1. `ic` (CRITICAL!): Wide horizontal rectangular DIP integrated circuits (`Q1 HA1137` 16-pin, `Q2 HA1138` 16-pin, `Q5 HA1156W-P` 14-pin). Draw ONE single tight bounding box covering the ENTIRE rectangular black IC outline. NEVER split one IC into multiple boxes!
2. `opamp` (CRITICAL!): Triangular 7-pin op-amp ICs (`Q10`, `Q11` `TA7136P`). Draw ONE single tight box framing each triangle body.
3. `gnd` (CRITICAL!): Chassis ground rake/comb (`⏚`) and downward earth triangle symbols (`▽`). ALWAYS label as `gnd`! NEVER label ground combs as `antenna`!
4. `antenna`: Classic FM/AM dipole/whip aerial symbols (`300Ω`, `75Ω`, `AM`) on the far left of the RF board.
5. `polcap` vs `cap`:
   - `polcap`: Electrolytic capacitor — one curved/thick/shaded plate + `+` sign (ratings like `10/16`, `47/25`, `100/16`, `330/25`, `470/35`, `8000/35`).
   - `cap`: Two parallel straight bars (`||` or `=`) or trimmer/variable cap with arrow (`VC`, `TC`).
6. `res`: Zig-zag resistors (`R...`) and variable potentiometers (`VR...`). Tight box around the zig-zag symbol only (exclude text).
7. `ind` vs `transformer`:
   - `ind`: Single-winding coil / choke (`L...`, RF coils).
   - `transformer`: Multi-winding coupled IF/RF transformers (`T1..T6`) and main AC power transformer. Tight box covering the coupled windings.
8. `diode` vs `zener`:
   - `diode`: Triangle + straight bar (`1S2473`, `1S1886`, `W06A`, `ERC01-02`, `STV3H`).
   - `zener`: Triangle + bent/winged Z-shaped cathode bar (`WZ-140`, `BZ-320`).
9. `npn`, `pnp`, `njf`:
   - `npn`: Circled BJT with outward emitter arrow (`2SC535`, `2SC461`, `2SC945`, `2SC1312`, `2SC1438`, `2SC1211`, `2SD313`, `2SD526`).
   - `pnp`: Circled BJT with inward emitter arrow (`2SA725`, `2SA733`, `2SA738`, `2SA798` — note each transistor inside a dual matched 2SA798 dashed pair gets its own `pnp` box!, `2SA815`, `2SA816`, `2SB536`).
   - `njf`: N-channel JFET (`2SK55`, `2SK30AW`).
10. DO NOT LABEL:
   - Text callouts, DC voltage notes (`12V`, `-30V`), rotary switches (`S1..S7`), fuses (`FU1..FU5`), pilot lamps (`PL1..PL5`), ceramic filters (`F1`), jacks/DIN/speaker terminals, dashed module frames, stipple shading bands, wires, junction dots, or crossings.
   - Heavily clipped border fragments (<50% visible). If no components exist, return `objects: []`.

Scan systematically top-to-bottom, left-to-right. Return strictly valid JSON.""",
    "yamaha": """You are an expert electronics schematic annotator labeling a native-resolution tile from a 1977 Yamaha CR-620 stereo receiver service manual for YOLOv11n-pose object detection.

Coordinates: Return tight bounding boxes `[ymin, xmin, ymax, xmax]` as integers in `[0..1000]` where `(0, 0)` is top-left and `(1000, 1000)` is bottom-right.

STRICT YAMAHA CR-620 CLASS RULES:
1. `gnd` (CRITICAL!): Yamaha draws chassis ground as a short horizontal bar with 4 diagonal downward-left teeth (`⏚`). ALWAYS label EVERY 4-tooth chassis ground comb as `gnd`! NEVER label them as `antenna`!
2. `ic` (CRITICAL!): Rectangular integrated circuits (`IC101 uPC577H`, `IC102 uPC577H`, `IC201 IG02920/IG02921`, `IC301 LA1240`). Draw ONE single tight box covering the exact black rectangle frame. NEVER split one IC!
3. `opamp` (CRITICAL!): Large triangular amplifier/driver ICs (`IC701/IC702 IG02950`, `IC703/IC704 IG02980`, `IC1`). Draw ONE single tight box framing the triangle body.
4. `polcap` vs `cap`:
   - `polcap`: Electrolytic capacitor (one hatched/filled dark block plate + thin bar + `+` sign).
   - `cap`: Two parallel thin bars or variable trimmer cap with diagonal arrow.
5. `res`: Zig-zag resistors (`R...`) and potentiometers (`VR...`). Tight box around the zig-zag only.
6. `ind` vs `transformer`: `ind` = single coil (`L...`, single-winding `T101`); `transformer` = coupled multi-winding coils (`T102`, `T301..T303`, `T201/T202`, AC power xfmr).
7. `diode` vs `zener`: `diode` = triangle + straight cathode bar (`1S1555`, `1S1885`, `1S1886`, `W06C`, `W03B`, LEDs); `zener` = bent cathode bar (`D103 HZ6B`, `D807 HZ6C/WZ061`, `D809 WZ130/HZ12C`).
8. `npn`, `pnp`, `njf`: `npn` = outward emitter arrow (`2SC...`, `2SD...`); `pnp` = inward arrow (`2SA...`, `2SB...`); `njf` = `2SK61`.
9. DO NOT LABEL tiny Yamaha marker icons (`◎`, `◉`, `△`, `▲`, `□`, `☒`, `⊘`), red voltage numbers, text notes, ceramic filters (`CF...`), switches (`SW...`), fuses, meters, jacks, relays, lamps, wires, dots, or crossings. Heavily clipped border fragments (<50%) excluded.

Scan systematically top-to-bottom, left-to-right. Return strictly valid JSON.""",
}

PASS2_AUDIT_PROMPT = """You are auditing and refining Pass-1 object detection labels on a {brand_name} vintage schematic tile.

You are given TWO images of the exact same tile:
- Image 1: Clean original schematic tile (unoccluded).
- Image 2: The same tile with Pass-1 bounding boxes overlaid and labeled `#idx class` (color-coded by class).

Pass-1 JSON annotations (coordinates `[ymin, xmin, ymax, xmax]` in `0..1000`):
```json
{pass1_json}
```

Perform a thorough visual audit comparing Image 1 and Image 2:
1. **ADD MISSED COMPONENTS**: Scan all 4 quadrants of Image 1 carefully — add every missed `gnd` comb/triangle, `res`, `cap`, `polcap`, `diode`, `zener`, `npn`, `pnp`, `njf`, `nmos`, `ind`, `transformer`, `ic`, or `opamp`.
2. **FIX MISCLASSIFICATIONS**:
   - Chassis ground combs (`⏚`) MUST be `gnd` (NEVER `antenna`).
   - Polarized electrolytic caps MUST be `polcap`; plain 2-bar caps MUST be `cap`.
   - Bent-cathode Zeners MUST be `zener`; check every BJT emitter arrow (`npn` outward vs `pnp` inward).
   - Rectangular ICs (including pink-shaded Toshiba DIPs with circled pin badges) MUST be ONE unified `ic` box; triangular ICs/op-amps MUST be ONE unified `opamp` box.
   - Coupled multi-winding coils MUST be `transformer`; single coils MUST be `ind`.
3. **REMOVE FALSE POSITIVES**: Delete any box on red boxed voltage callouts (`[30V]`, `[0V]`), legend icons (`◎`, `◉`, `△`), text labels, switches, fuses, ceramic filters, meters, jacks, lamps, dashed shield borders, duplicate overlapping boxes, or empty wires/dots.
4. **TIGHTEN BOXES**: Adjust any offset or loose `[ymin, xmin, ymax, xmax]` so every box tightly frames its drawn component symbol.

Return the COMPLETE final corrected list of all `objects` in strictly valid JSON matching the schema."""


def _call_gemini_structured(
    client: Any,
    model: str,
    contents: List[Any],
    schema: Any,
    max_retries: int = 4,
    timeout_ms: int = 90_000,
):
    from google.genai import types

    last_err = None
    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.05 if attempt == 0 else 0.0,
                    max_output_tokens=16384,
                    http_options=http_opts,
                ),
            )
            txt = (resp.text or "").strip()
            if not txt:
                raise ValueError("Empty response text from Gemini")
            return schema.model_validate_json(txt)
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                backoff = min(15.0, 2.0 * (attempt + 1))
                print(f"  [retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc} (sleep {backoff:.1f}s)", flush=True)
                time.sleep(backoff)
    raise RuntimeError(f"Gemini call failed after {max_retries} retries: {last_err}")


def annotate_one_tile(
    client: Any,
    model: str,
    spec: MultiBrandTileSpec,
    out_dir: Path,
    *,
    run_pass2: bool = True,
    force_pass1: bool = False,
    force_pass2: bool = False,
    timeout_ms: int = 90_000,
) -> Dict[str, Any]:
    if spec.hard_negative:
        return {"tile_id": spec.tile_id, "brand": spec.brand, "status": "hard_negative_empty", "p1": 0, "p2": 0}

    img_path = out_dir / "images" / f"{spec.tile_id}.png"
    p1_path = out_dir / "annotations_pass1" / f"{spec.tile_id}.json"
    p2_path = out_dir / "annotations" / f"{spec.tile_id}.json"
    p1_ov_dir = out_dir / "pass1_overlays"
    p2_ov_dir = out_dir / "pass2_overlays"
    p1_ov_dir.mkdir(parents=True, exist_ok=True)
    p2_ov_dir.mkdir(parents=True, exist_ok=True)

    # Fast cache hit: if final Pass-2 annotation already exists (including reused Yamaha tiles!)
    if p2_path.is_file() and not force_pass1 and not force_pass2:
        p2_data = YamahaPass2Annotation.model_validate_json(p2_path.read_text(encoding="utf-8"))
        p1_cnt = (
            len(YamahaPass1Annotation.model_validate_json(p1_path.read_text(encoding="utf-8")).objects)
            if p1_path.is_file()
            else len(p2_data.objects)
        )
        return {
            "tile_id": spec.tile_id,
            "brand": spec.brand,
            "status": "cached",
            "p1": p1_cnt,
            "p2": len(p2_data.objects),
        }

    from google.genai import types

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    assert img_bgr is not None, f"Missing image {img_path}"
    raw_png = img_path.read_bytes()

    # Pass 1
    if p1_path.is_file() and not force_pass1:
        p1 = YamahaPass1Annotation.model_validate_json(p1_path.read_text(encoding="utf-8"))
    else:
        p1_prompt = BRAND_PASS1_RULES[spec.brand]
        p1 = _call_gemini_structured(
            client,
            model,
            [types.Part.from_bytes(data=raw_png, mime_type="image/png"), p1_prompt],
            YamahaPass1Annotation,
            timeout_ms=timeout_ms,
        )
        p1.objects = _sanitize_objects(p1.objects)
        p1_path.write_text(p1.model_dump_json(indent=2), encoding="utf-8")

    # Render Pass-1 overlay
    ov1 = render_annotation_overlay(img_bgr, p1.objects)
    ov1_path = p1_ov_dir / f"{spec.tile_id}.png"
    cv2.imwrite(str(ov1_path), ov1)

    if not run_pass2:
        p2 = YamahaPass2Annotation(
            audit_summary="Pass-1 only",
            added_count=0,
            removed_count=0,
            reclassified_count=0,
            adjusted_count=0,
            objects=p1.objects,
        )
        p2_path.write_text(p2.model_dump_json(indent=2), encoding="utf-8")
        return {"tile_id": spec.tile_id, "brand": spec.brand, "status": "p1_only", "p1": len(p1.objects), "p2": len(p2.objects)}

    # Pass 2 visual self-audit
    p1_compact = json.dumps(
        [
            {"idx": i, "cls": o.cls, "box": [o.ymin, o.xmin, o.ymax, o.xmax], "ref": o.refdes, "pn": o.part_number}
            for i, o in enumerate(p1.objects)
        ],
        separators=(",", ":"),
    )
    p2_prompt = PASS2_AUDIT_PROMPT.format(
        brand_name=BRAND_SOURCES[spec.brand]["name"],
        pass1_json=p1_compact,
    )
    ov1_bytes = ov1_path.read_bytes()
    p2 = _call_gemini_structured(
        client,
        model,
        [
            types.Part.from_bytes(data=raw_png, mime_type="image/png"),
            types.Part.from_bytes(data=ov1_bytes, mime_type="image/png"),
            p2_prompt,
        ],
        YamahaPass2Annotation,
        timeout_ms=timeout_ms,
    )
    p2.objects = _sanitize_objects(p2.objects)
    # Truncation safety guard: if Pass 2 inexplicably drops >45% of >=6 Pass-1 objects, keep Pass-1
    if len(p1.objects) >= 6 and len(p2.objects) < int(0.55 * len(p1.objects)):
        p2.audit_summary = f"[TRUNCATION GUARD: kept Pass-1 ({len(p1.objects)}) over short Pass-2 ({len(p2.objects)})] " + p2.audit_summary
        p2.objects = p1.objects
    p2_path.write_text(p2.model_dump_json(indent=2), encoding="utf-8")

    ov2 = render_annotation_overlay(img_bgr, p2.objects)
    cv2.imwrite(str(p2_ov_dir / f"{spec.tile_id}.png"), ov2)

    return {
        "tile_id": spec.tile_id,
        "brand": spec.brand,
        "status": "annotated",
        "p1": len(p1.objects),
        "p2": len(p2.objects),
        "added": p2.added_count,
        "removed": p2.removed_count,
        "reclassified": p2.reclassified_count,
        "adjusted": p2.adjusted_count,
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Extract overlapping multi-brand tiles (Toshiba, Pioneer, Yamaha) & run 2-pass Gemini annotation.")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--model", default="gemini-4-neon")
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout-ms", type=int, default=90_000, help="Per-request HTTP timeout in milliseconds.")
    ap.add_argument("--slice-only", action="store_true")
    ap.add_argument("--brands", nargs="*", choices=["toshiba", "pioneer", "yamaha"])
    ap.add_argument("--no-pass2", action="store_true")
    ap.add_argument("--force-slice", action="store_true")
    ap.add_argument("--force-pass1", action="store_true")
    ap.add_argument("--force-pass2", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    m_path, specs = slice_all_brands(out_dir, force=args.force_slice)
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    print(f"Sliced {manifest['total_tiles']} total tiles (train={manifest['train_tiles']}, val={manifest['val_tiles']}, overlap_zero={manifest['train_val_overlap_verified_zero']}):")
    for b, st in manifest["by_brand"].items():
        print(f"  {b:8s}: total={st['total']:2d} | train={st['train']:2d} ({st['train_circuit']} circuit + {st['train_hard_negative']} hn) | val={st['val']:2d} ({st['val_circuit']} circuit + {st['val_hard_negative']} hn)")

    if args.slice_only:
        return

    client = _build_client(project=args.project, timeout_ms=args.timeout_ms)
    targets = [s for s in specs if (not args.brands or s.brand in args.brands)]
    circuit_targets = [s for s in targets if not s.hard_negative]
    print(f"\nRunning 2-pass Gemini ({args.model}) annotation on {len(circuit_targets)} circuit tiles ({len(targets) - len(circuit_targets)} hard-neg empty) with {args.workers} workers (timeout={args.timeout_ms}ms)...")

    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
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
                        f"[{done_n:3d}/{len(targets)}] {spec.tile_id:34s} {r['status']:10s} p1={r['p1']:2d} -> p2={r['p2']:2d}",
                        flush=True,
                    )
            except Exception as exc:
                errors.append({"tile_id": spec.tile_id, "error": str(exc)})
                print(f"[{done_n:3d}/{len(targets)}] ERROR {spec.tile_id}: {exc}", flush=True)

    dt = time.perf_counter() - t0
    stats = {
        "model": args.model,
        "elapsed_sec": round(dt, 1),
        "total_targets": len(targets),
        "errors": errors,
        "by_status": dict(Counter(r["status"] for r in results)),
        "total_p1_objects": sum(r["p1"] for r in results),
        "total_p2_objects": sum(r["p2"] for r in results),
        "tiles": sorted(results, key=lambda r: r["tile_id"]),
    }
    (out_dir / "refinement_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nDone in {dt:.1f}s | status={stats['by_status']} | p1={stats['total_p1_objects']} -> p2={stats['total_p2_objects']} | errors={len(errors)}")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
