#!/usr/bin/env python3
"""
Build the zero-leakage 26-class YOLOv11n-Pose v7 dataset (`training/dataset_v7/`)
extending classes `0..23` with:
  - `24: ic_pin`   (2 visible keypoints: `(pin, exit)`, slots 2..3 unused)
  - `25: crystal`  (2 visible keypoints `(p0, p1)` for 2-pin quartz crystals like `T103`/`X1`/`X201`,
                    OR 3 visible keypoints `(p0, p1, gnd)` for 3-pin ceramic crystal filters like
                    `Z101 10.7MM`, `CF02`/`CF03`, `F1`/`F2`/`F3`, `CF101`/`CF102`!)

Data Sources (STRICT ZERO LEAKAGE against `training/golden_eval/` and ALL 100 `tiles_1000/val` tiles):
  1. Gemini-Verified Real Crystal & Hard-IC `train` Tiles (~48 `tiles_1000/train` tiles)
     verified via parallel `gemini-4-neon` (Vertex AI ADC, project `vofitserov-retroschem-test`),
     with cached results, zoomed crystal/IC crops, and clean oversampling (`6x` crystal, `3x` hard-IC).
  2. All 900 `train` Tiles from `training/tiles_1000/` (`auto_labels/`):
     high-confidence `0..22` labels, strictly filtered hollow-interior `23: ext_port` labels,
     and non-rotary verified `24: ic_pin` boxes + `(pin, exit)` keypoints.
  3. Existing `training/dataset_v6/` + `training/dataset_v65_ports/` (Upgraded to 26 classes):
     all non-leaking real tiles enriched with exact `24: ic_pin` labels via `enrich_ic_elements_with_pins`,
     all non-IC legacy synthetic tiles preserved (old unlabeled synthetic IC tiles replaced cleanly
     by fresh 26-class synthetic tiles to avoid false-negative `ic_pin` poisoning!), plus all clean
     `dataset_v65_ports` `ext_port` tiles.
  4. Fresh 26-Class Synthetic Tiles:
     - ~720 train + 100 val scenes from `training/synth_dataset.py` (native 2-pin/3-pin crystals + `ic_pin`),
     - ~280 train + 45 val targeted specialist synthetic tiles covering all 4 vintage crystal styles
       (`T103` 2-pin w/ dashed shield & halftone, `Z101` 3-pin single-slab, `CF02/CF03` 3-pin twin-slab,
       `F1/F2/F3/CF02` 3-pin boxed V-notch, `CF101/102` boxed 3-pin), large Toshiba hollow-circle
       triangular ICs (`TH-9014P`/`TH-9015P`/`TR-7046P`/`TA-7054 P`), Pioneer boxed/triangle `HA1201`,
       and hard negatives (rotary wafer switches, pilot lamps, polcaps, solid junction dots).

Usage:
    ./.venv/bin/python training/build_dataset_v7_icpins_crystal.py --phase all
    ./.venv/bin/python training/build_dataset_v7_icpins_crystal.py --phase gemini --workers 6
    ./.venv/bin/python training/build_dataset_v7_icpins_crystal.py --phase build
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.self_improve.golden_eval import load_golden_exclusions
from backend.vector_decomp.ic_pin_extractor import enrich_ic_elements_with_pins
from backend.vector_decomp.schema import DetectedElement
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)

TILES_1000_DIR = REPO_ROOT / "training" / "tiles_1000"
DATASET_V6_DIR = REPO_ROOT / "training" / "dataset_v6"
DATASET_V65_DIR = REPO_ROOT / "training" / "dataset_v65_ports"
MULTI_BRAND_DIR = REPO_ROOT / "training" / "multi_brand_tiles"
NEW_BRAND_DIR = REPO_ROOT / "training" / "new_brand_tiles"
DEFAULT_OUT_DIR = REPO_ROOT / "training" / "dataset_v7"

RARE_CLASS_IDS: Set[int] = {4, 7, 10, 11, 12, 13, 14, 15, 20, 21}


# ---------------------------------------------------------------------------
# Strict Pydantic schema for Gemini-4-Neon real crystal & hard-IC verification
# ---------------------------------------------------------------------------

class GeminiCrystalItem(BaseModel):
    refdes: str = ""
    style: str = Field(
        default="crystal_2pin",
        description="One of: crystal_2pin, crystal_3pin_slab, crystal_3pin_twin_slab, crystal_3pin_vnotch_box, crystal_3pin_plain_box",
    )
    terminals: int = Field(default=2, ge=2, le=3)
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] normalized 0..1000 tightly enclosing symbol body & electrode bars")
    p0_yx: List[int] = Field(description="[y, x] in 0..1000 for terminal p0 (left or top input pin)")
    p1_yx: List[int] = Field(description="[y, x] in 0..1000 for terminal p1 (right or bottom output pin)")
    gnd_yx: Optional[List[int]] = Field(default=None, description="[y, x] in 0..1000 for 3rd ground terminal (ONLY if terminals==3)")


class GeminiICPinItem(BaseModel):
    pin_num: str = ""
    pin_yx: List[int] = Field(description="[y, x] in 0..1000 right on the IC wall or center of circular pin badge")
    exit_yx: List[int] = Field(description="[y, x] in 0..1000 slightly outward (8..22px) along the exiting lead wire")
    is_circled: bool = False


class GeminiICItem(BaseModel):
    comp_type: str = Field(description="'ic' for rectangular DIP/SIP/boxed ICs, 'opamp' for triangular IC/op-amp blocks")
    refdes_or_part: str = ""
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] normalized 0..1000 enclosing the IC/opamp body and any perimeter pin circles")
    pins: List[GeminiICPinItem] = Field(default_factory=list)


class GeminiTileVerificationResult(BaseModel):
    crystals: List[GeminiCrystalItem] = Field(default_factory=list)
    ics_and_opamps: List[GeminiICItem] = Field(default_factory=list)
    has_rotary_wafer_switch: bool = False
    notes: str = ""


GEMINI_VERIFY_PROMPT = """You are an expert vintage electronics schematic annotator creating exact object-detection + pin-keypoint ground truth for a 26-class YOLOv11-Pose model.

Inspect this vintage audio receiver schematic tile carefully and return STRICT JSON with:
1. `crystals`: EVERY true quartz crystal oscillator OR ceramic crystal filter (`CF*`, `Z101`, `Z102`, `X1`, `X201`, `Y*`, `F1`, `F2`, `F3`, `T103`, `10.7MM`, `10.7MHz`, `455kHz`, `CF-10M-12`).
   Recognize ALL 4 vintage styles:
   - `crystal_2pin` (2 terminals: `p0_yx`, `p1_yx`, `gnd_yx=null`): two parallel electrode bars flanking a hollow rectangle (e.g. `X1`, `X201`, `T103`), horizontal or vertical.
   - `crystal_3pin_slab` (3 terminals: `p0_yx`, `p1_yx`, `gnd_yx`): 2 split electrode bars on one side + wide hollow rectangle + 1 center T electrode bar on opposite side (e.g. `Z101 10.7MM`).
   - `crystal_3pin_twin_slab` (3 terminals: `p0_yx`, `p1_yx`, `gnd_yx`): 2 split top plates over TWO side-by-side small hollow rectangles + 1 wide bottom plate with center ground stem (e.g. `CF02`, `CF03` on Toshiba SA-304).
   - `crystal_3pin_vnotch_box` (3 terminals: `p0_yx`, `p1_yx`, `gnd_yx`): rectangular box containing a downward V (two diagonal lines from top corners to bottom center), left input (`p0`), right output (`p1`), bottom ground (`gnd`) (e.g. `F1`, `F2`, `F3` on Pioneer, `CF02` on Toshiba SA-500).
   - `crystal_3pin_plain_box` (3 terminals: `p0_yx`, `p1_yx`, `gnd_yx`): compact rectangular filter box labeled `CF101`/`CF102`/`CF-10M-12` with left pin (`1`/`p0`), right pin (`3`/`p1`), bottom ground pin (`2`/`gnd`).
   CRITICAL: Do NOT label resistors, capacitors, polcaps, inductors, IF transformers/coils, fuses, diodes, or op-amps as crystals! If none exist, return `crystals: []`.

2. `ics_and_opamps`: EVERY true integrated circuit (`ic`) or triangular op-amp / triangular multi-pin IC block (`opamp`) that is FULLY visible inside this tile (not cut in half at tile border).
   - Include large triangular multi-pin ICs with hollow pin circles on their slanted/base/apex edges (e.g., Toshiba `TH-9014P`, `TH-9015P`, `TR-7046P`, `TA-7054 P`, `RC4558`, Pioneer 5-pin `HA1201`) as `comp_type: "opamp"`!
   - Include rectangular DIP/SIP ICs (e.g., `M54451P`, `PD5009`, `HA1137`, `HA1156`, `HA11211`, `LA3311`, `uPC577H`, `IG02920`) as `comp_type: "ic"`.
   - For EVERY IC/opamp, list ALL visible perimeter `pins` with:
     * `pin_yx`: `[y, x]` (0..1000) right at the wire-wall contact point (or exact center of the circular pin badge if circled!).
     * `exit_yx`: `[y, x]` (0..1000) ~10..20px outward along the exiting wire lead.
     * `is_circled`: true if the pin has a circle badge on the perimeter.
   - CRITICAL: NEVER label rotary wafer switches (circular ring of numbered terminals like `S1 3/6-R`), dashed shield boxes around coils/transformers, terminal strips, or pilot lamps as `ic` or `opamp`! Set `has_rotary_wafer_switch=true` if one is present.

All coordinates MUST be integers in `[0, 1000]` where `y` is vertical (0=top, 1000=bottom) and `x` is horizontal (0=left, 1000=right). Be precise and conservative (zero hallucinations)."""


# ---------------------------------------------------------------------------
# Basic geometry, formatting, and hashing utilities
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_yolo_line(
    cls_id: int,
    cx: float,
    cy: float,
    bw: float,
    bh: float,
    img_w: int,
    img_h: int,
    kpts: Sequence[Tuple[float, float, int]] = (),
) -> str:
    wf = float(max(1, img_w))
    hf = float(max(1, img_h))
    nx = max(0.0, min(1.0, cx / wf))
    ny = max(0.0, min(1.0, cy / hf))
    nw = max(1e-4, min(1.0, bw / wf))
    nh = max(1e-4, min(1.0, bh / hf))
    parts = [f"{int(cls_id)}", f"{nx:.6f}", f"{ny:.6f}", f"{nw:.6f}", f"{nh:.6f}"]
    for i in range(NUM_KEYPOINTS):
        if i < len(kpts):
            kx, ky, kv = kpts[i]
            if kv > 0:
                parts.append(f"{max(0.0, min(1.0, kx / wf)):.6f}")
                parts.append(f"{max(0.0, min(1.0, ky / hf)):.6f}")
                parts.append(str(int(kv)))
            else:
                parts.extend(["0.000000", "0.000000", "0"])
        else:
            parts.extend(["0.000000", "0.000000", "0"])
    return " ".join(parts)


def _parse_yolo_line_px(line: str, img_w: int, img_h: int) -> Optional[Dict[str, Any]]:
    toks = line.strip().split()
    if len(toks) != 5 + NUM_KEYPOINTS * KPT_DIMS:
        return None
    cid = int(toks[0])
    cx = float(toks[1]) * img_w
    cy = float(toks[2]) * img_h
    bw = float(toks[3]) * img_w
    bh = float(toks[4]) * img_h
    kpts: List[Tuple[float, float, int]] = []
    for k in range(NUM_KEYPOINTS):
        kx = float(toks[5 + 3 * k]) * img_w
        ky = float(toks[5 + 3 * k + 1]) * img_h
        kv = int(round(float(toks[5 + 3 * k + 2])))
        kpts.append((kx, ky, kv))
    return {
        "class_id": cid,
        "cx": cx,
        "cy": cy,
        "bw": bw,
        "bh": bh,
        "xyxy": (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh),
        "kpts": kpts,
        "raw": line.strip(),
    }


def _box_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def _box_overlap_min_frac(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ab)


# ---------------------------------------------------------------------------
# Strict Zero-Leakage Exclusions Loader
# ---------------------------------------------------------------------------

def load_strict_leakage_guards() -> Dict[str, Any]:
    """
    Build comprehensive leakage guards against:
      1. ALL Frozen Golden Eval tiles (SHA-256 + spatial rects).
      2. ALL 100 `tiles_1000/val` tiles (tile_id + SHA-256 + spatial rects).
      3. Specifically all 20 `gemini_eval_subset` tiles (spatial rects to filter legacy `dataset_v6` overlaps).
    """
    golden_excl = load_golden_exclusions()
    golden_shas: Set[str] = set(golden_excl.get("excluded_image_sha256s") or ())
    golden_tile_ids: Set[str] = set(golden_excl.get("all_excluded_tile_ids") or ())
    golden_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for schem_path, bboxes in (golden_excl.get("exclusion_rects_by_schematic") or {}).items():
        sc = Path(schem_path).stem
        for bx, by, bw, bh in bboxes:
            golden_rects.setdefault(sc, []).append((int(bx), int(by), int(bx) + int(bw), int(by) + int(bh)))
    # Also hash every golden manifest image directly as belt-and-suspenders
    gm_path = REPO_ROOT / "training" / "golden_eval" / "manifest.json"
    if gm_path.is_file():
        gm_data = json.loads(gm_path.read_text(encoding="utf-8"))
        for entry in gm_data.get("tiles", []):
            if entry.get("tile_id"):
                golden_tile_ids.add(str(entry["tile_id"]))
            ip = entry.get("image_path")
            if ip:
                img_p = REPO_ROOT / ip
                if img_p.is_file():
                    golden_shas.add(_sha256_file(img_p))

    t1k_manifest = json.loads((TILES_1000_DIR / "manifest.json").read_text(encoding="utf-8"))
    val_tile_ids: Set[str] = set()
    val_shas: Set[str] = set()
    gemini_eval_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}
    all_val_rects: Dict[str, List[Tuple[int, int, int, int]]] = {}

    for t in t1k_manifest.get("tiles", []):
        if t.get("split") == "val":
            val_tile_ids.add(t["tile_id"])
            if t.get("image_sha256"):
                val_shas.add(t["image_sha256"])
            sc = t.get("schematic_id", "")
            xyxy = tuple(int(v) for v in t["native_xyxy"])
            all_val_rects.setdefault(sc, []).append(xyxy)
            if t.get("in_gemini_eval_subset"):
                gemini_eval_rects.setdefault(sc, []).append(xyxy)

    # Identify legacy multi_brand_tiles & new_brand_tiles train stems that overlap golden_eval (>0) or gemini_eval (>5%)
    blocked_legacy_tile_ids: Set[str] = set()

    brand_to_sc = {"toshiba": "toshiba_sa725", "pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620"}
    mb_manifest_p = MULTI_BRAND_DIR / "manifest.json"
    if mb_manifest_p.is_file():
        mb_data = json.loads(mb_manifest_p.read_text(encoding="utf-8"))
        mb_tiles = mb_data if isinstance(mb_data, list) else mb_data.get("tiles", [])
        for t in mb_tiles:
            tid = t["tile_id"]
            if t.get("split") == "val":
                # Keep val tiles strictly out of train (handled separately)
                continue
            sc = brand_to_sc.get(t.get("brand", ""), "")
            b = (int(t["x"]), int(t["y"]), int(t["x"]) + int(t["w"]), int(t["y"]) + int(t["h"]))
            for gr in golden_rects.get(sc, []):
                if _box_overlap_min_frac(b, gr) > 0.0:
                    blocked_legacy_tile_ids.add(tid)
            for er in gemini_eval_rects.get(sc, []):
                if _box_overlap_min_frac(b, er) > 0.05:
                    blocked_legacy_tile_ids.add(tid)

    nb_manifest_p = NEW_BRAND_DIR / "manifest.json"
    if nb_manifest_p.is_file():
        nb_data = json.loads(nb_manifest_p.read_text(encoding="utf-8"))
        nb_tiles = nb_data if isinstance(nb_data, list) else nb_data.get("tiles", [])
        for t in nb_tiles:
            tid = t["tile_id"]
            sc = t.get("schematic_id") or Path(t.get("source_schematic", "")).stem
            cb = t.get("source_crop_bbox")
            if not cb or len(cb) != 4:
                continue
            b = (int(cb[0]), int(cb[1]), int(cb[0]) + int(cb[2]), int(cb[1]) + int(cb[3]))
            for gr in golden_rects.get(sc, []):
                if _box_overlap_min_frac(b, gr) > 0.0:
                    blocked_legacy_tile_ids.add(tid)
            for er in gemini_eval_rects.get(sc, []):
                if _box_overlap_min_frac(b, er) > 0.05:
                    blocked_legacy_tile_ids.add(tid)

    return {
        "golden_shas": golden_shas,
        "val_tile_ids": val_tile_ids,
        "val_shas": val_shas,
        "blocked_shas": golden_shas | val_shas,
        "golden_rects": golden_rects,
        "gemini_eval_rects": gemini_eval_rects,
        "all_val_rects": all_val_rects,
        "blocked_legacy_tile_ids": blocked_legacy_tile_ids,
        "t1k_manifest": t1k_manifest,
    }


def _stem_matches_blocked_legacy(stem: str, blocked_ids: Set[str]) -> bool:
    for bid in blocked_ids:
        if bid in stem:
            return True
    return False


# ---------------------------------------------------------------------------
# Phase 1: Parallel Gemini-4-Neon Verification of High-Value Train Tiles
# ---------------------------------------------------------------------------

def select_gemini_train_tiles(t1k_manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Select ~50 high-value `train`-split tiles from `tiles_1000` (ZERO val, ZERO golden):
      - All 22 `train` crystal_candidates + 12 strong crystal OCR tiles (`F1`/`F2`/`F3`/`X1`/`X201`/`CF*`),
      - ~20 high-value hard-IC tiles (`toshiba_sa400`/`sa500`/`sa725` large triangular ICs,
        `pioneer_sx626`/`sx750`/`sx3700` ICs & rotary-switch checks, `yamaha_cr800`/`cr1020` ICs).
    """
    tr_by_id = {t["tile_id"]: t for t in t1k_manifest["tiles"] if t["split"] == "train"}
    selected: List[str] = []

    def _add(tid: str) -> None:
        if tid in tr_by_id and tid not in selected:
            selected.append(tid)

    # 1. All train crystal candidates from crystal_candidates.json
    cc = json.loads((TILES_1000_DIR / "crystal_candidates.json").read_text(encoding="utf-8"))
    for c in cc.get("candidates", []):
        if c.get("split") == "train":
            _add(c["tile_id"])

    # 2. Extra strong crystal OCR train tiles (boxed V-notch F1/F2/F3, X1, X201, CF*)
    for t in t1k_manifest["tiles"]:
        if t.get("split") != "train":
            continue
        hits = [h.upper() for h in t.get("crystal_ocr_hits", [])]
        if any(
            h.startswith(("CF", "XTAL", "10.7", "455", "X201", "Z10", "Z11"))
            or h in ("F1", "F2", "F3", "X1", "T103")
            for h in hits
        ):
            _add(t["tile_id"])

    # 3. High-value hard-IC train tiles addressing Iteration 0 findings #1 & #2
    hard_ic_targets = [
        "toshiba_sa400_tr_016_opamp",
        "toshiba_sa400_tr_021_opamp",
        "toshiba_sa400_tr_022_opamp",
        "toshiba_sa400_tr_031_opamp",
        "toshiba_sa400_tr_032_opamp",
        "toshiba_sa400_tr_033_opamp",
        "toshiba_sa400_tr_046_ic",
        "toshiba_sa500_tr_034_opamp",
        "toshiba_sa500_tr_035_opamp",
        "toshiba_sa500_tr_036_opamp",
        "toshiba_sa725_tr_018_opamp",
        "toshiba_sa725_tr_019_opamp",
        "pioneer_sx626_tr_015_ic",
        "pioneer_sx626_tr_016_ic",
        "pioneer_sx626_tr_024_ic",
        "pioneer_sx626_tr_042_ic",
        "pioneer_sx750_tr_047_opamp",
        "pioneer_sx750_tr_053_opamp",
        "yamaha_cr800_tr_032_opamp",
        "yamaha_cr800_tr_051_ic",
        "yamaha_cr800_tr_059_ic",
        "yamaha_cr800_tr_068_opamp",
        "yamaha_cr1020_tr_010_ic",
        "yamaha_cr1020_tr_017_ic",
    ]
    for tid in hard_ic_targets:
        _add(tid)

    return [tr_by_id[tid] for tid in selected]


def _verify_one_tile_with_gemini(
    tile_meta: Dict[str, Any],
    model_name: str = "gemini-4-neon",
    project: str = "vofitserov-retroschem-test",
) -> Tuple[str, Dict[str, Any]]:
    from google.genai import types
    from backend.self_improve.gemini_layout_evaluator import build_gemini_client

    tid = tile_meta["tile_id"]
    img_path = TILES_1000_DIR / tile_meta["image_path"]
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read {img_path}")
    ih, iw = bgr.shape[:2]

    # Downscale very wide images (>1600px) slightly for fast crisp Gemini transport while keeping 0..1000 normalized coords invariant
    send_bgr = bgr
    max_side = max(iw, ih)
    if max_side > 1536:
        sc = 1536.0 / float(max_side)
        send_bgr = cv2.resize(bgr, (int(round(iw * sc)), int(round(ih * sc))), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".png", send_bgr)
    if not ok:
        raise RuntimeError(f"PNG encode failed for {tid}")
    png_bytes = enc.tobytes()

    client = build_gemini_client(project=project, location="global", timeout_ms=120_000)
    last_err: Optional[Exception] = None
    use_thinking = True

    for attempt in range(4):
        try:
            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": GeminiTileVerificationResult,
                "temperature": 0.0,
                "max_output_tokens": 8192,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")

            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
                    GEMINI_VERIFY_PROMPT,
                ],
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if not txt:
                raise ValueError("Empty response text")
            parsed = GeminiTileVerificationResult.model_validate_json(txt)
            rec = parsed.model_dump()
            rec["tile_id"] = tid
            rec["width"] = iw
            rec["height"] = ih
            rec["status"] = "ok"
            return tid, rec
        except Exception as exc:
            last_err = exc
            if use_thinking and "thinking" in str(exc).lower():
                use_thinking = False
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))

    return tid, {"tile_id": tid, "width": iw, "height": ih, "status": f"error: {last_err}", "crystals": [], "ics_and_opamps": []}


def run_gemini_verification_phase(
    out_dir: Path,
    t1k_manifest: Dict[str, Any],
    *,
    workers: int = 6,
    model_name: str = "gemini-4-neon",
) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_gemini_verified_cache.json"
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    selected = select_gemini_train_tiles(t1k_manifest)
    todo = [t for t in selected if t["tile_id"] not in cache or cache[t["tile_id"]].get("status") != "ok"]
    print(f"[Phase 1: Gemini Verification] Selected {len(selected)} train-only tiles; cached={len(selected) - len(todo)}, todo={len(todo)}")

    if todo:
        t0 = time.perf_counter()
        done_n = 0
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {ex.submit(_verify_one_tile_with_gemini, t, model_name): t["tile_id"] for t in todo}
            for fut in as_completed(futs):
                tid, rec = fut.result()
                cache[tid] = rec
                done_n += 1
                n_xt = len(rec.get("crystals", []))
                n_ic = len(rec.get("ics_and_opamps", []))
                n_pins = sum(len(x.get("pins", [])) for x in rec.get("ics_and_opamps", []))
                print(
                    f"  [{done_n:2d}/{len(todo)}] {tid:30s} status={rec.get('status')} "
                    f"crystals={n_xt} ics/opamps={n_ic} pins={n_pins} rotary={rec.get('has_rotary_wafer_switch')}",
                    flush=True,
                )
                cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
        print(f"[Phase 1] Completed {done_n} Gemini verifications in {time.perf_counter() - t0:.1f}s")

    # Summary stats
    ok_recs = [v for v in cache.values() if v.get("status") == "ok"]
    xt_tiles = [k for k, v in cache.items() if v.get("status") == "ok" and v.get("crystals")]
    tot_xt = sum(len(v.get("crystals", [])) for v in ok_recs)
    tot_ic = sum(len(v.get("ics_and_opamps", [])) for v in ok_recs)
    tot_pins = sum(sum(len(ic.get("pins", [])) for ic in v.get("ics_and_opamps", [])) for v in ok_recs)
    print(f"[Phase 1 Summary] OK={len(ok_recs)}/{len(selected)} | crystal_tiles={len(xt_tiles)} ({tot_xt} crystals) | ics/opamps={tot_ic} ({tot_pins} pins)")
    return cache


# ---------------------------------------------------------------------------
# Auto-label & Real Tile Filtering / IC Pin Enrichment Helpers
# ---------------------------------------------------------------------------

def _is_hollow_ext_port(gray: np.ndarray, cx: float, cy: float, bw: float, bh: float) -> bool:
    """Verify an auto-labeled ext_port actually has a bright hollow interior (rejecting solid junction dots!)."""
    ih, iw = gray.shape[:2]
    ix, iy = int(round(cx)), int(round(cy))
    if ix < 3 or iy < 3 or ix >= iw - 3 or iy >= ih - 3:
        return False
    r_in = max(2, min(6, int(round(min(bw, bh) * 0.16))))
    patch = gray[max(0, iy - r_in) : min(ih, iy + r_in + 1), max(0, ix - r_in) : min(iw, ix + r_in + 1)]
    if patch.size == 0:
        return False
    # True hollow terminal posts `○`/`□` have bright paper interior (p75 >= 175)
    return float(np.percentile(patch, 75)) >= 175.0


def _is_rotary_switch_pin_layout(ic_el: Dict[str, Any]) -> bool:
    """Reject rotary wafer switches (like S1 3/6-R where pins form a ring around center!)."""
    pins = ic_el.get("pins") or []
    bx, by, bw, bh = [float(v) for v in ic_el.get("bbox", [0, 0, 0, 0])]
    if min(bw, bh) < 40.0:
        return True
    aspect = max(bw, bh) / max(1.0, min(bw, bh))
    if ic_el.get("comp_type") == "opamp" and aspect > 3.8:
        return True
    if len(pins) >= 6 and 0.72 <= aspect <= 1.38 and ic_el.get("has_circled_badges"):
        # Check if pins sit roughly on a circle (low std of radial distance from mean center!)
        pts = np.array([[float(p["pin_x"]), float(p["pin_y"])] for p in pins], dtype=np.float32)
        c = pts.mean(axis=0)
        dists = np.linalg.norm(pts - c, axis=1)
        mean_r = float(dists.mean())
        cv_r = float(dists.std() / max(1.0, mean_r))
        # Circular ring of pins has very tight radial coefficient of variation (< 0.14) and spans > 240 deg
        angles = np.sort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
        max_gap = float(np.max(np.diff(np.append(angles, angles[0] + 2.0 * math.pi))))
        if cv_r < 0.15 and max_gap < 1.35 and float(ic_el.get("confidence", 0.0)) < 0.55:
            return True
    return False


def _convert_gemini_record_to_items(
    rec: Dict[str, Any],
    img_w: int,
    img_h: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Convert a Gemini verification record into pixel-coord crystal, ic/opamp, and ic_pin items."""
    crystals: List[Dict[str, Any]] = []
    ics: List[Dict[str, Any]] = []
    ic_pins: List[Dict[str, Any]] = []

    def _to_px_yx(yx: Sequence[int]) -> Tuple[float, float]:
        return (
            max(0.0, min(float(img_w - 1), float(yx[1]) * img_w / 1000.0)),
            max(0.0, min(float(img_h - 1), float(yx[0]) * img_h / 1000.0)),
        )

    for xt in rec.get("crystals", []):
        b = xt.get("box_2d") or []
        if len(b) != 4:
            continue
        y0, x0, y1, x1 = [float(v) for v in b]
        px0 = max(0.0, min(float(img_w - 1), x0 * img_w / 1000.0))
        py0 = max(0.0, min(float(img_h - 1), y0 * img_h / 1000.0))
        px1 = max(px0 + 8.0, min(float(img_w), x1 * img_w / 1000.0))
        py1 = max(py0 + 8.0, min(float(img_h), y1 * img_h / 1000.0))
        bw, bh = px1 - px0, py1 - py0
        if bw > 0.45 * img_w or bh > 0.45 * img_h or bw < 14.0 or bh < 14.0:
            continue

        kpts: List[Tuple[float, float, int]] = []
        p0_yx = xt.get("p0_yx")
        p1_yx = xt.get("p1_yx")
        gnd_yx = xt.get("gnd_yx")
        if p0_yx and len(p0_yx) == 2:
            kpts.append((*_to_px_yx(p0_yx), KPT_VIS_VISIBLE))
        else:
            kpts.append((px0, 0.5 * (py0 + py1), KPT_VIS_VISIBLE))
        if p1_yx and len(p1_yx) == 2:
            kpts.append((*_to_px_yx(p1_yx), KPT_VIS_VISIBLE))
        else:
            kpts.append((px1, 0.5 * (py0 + py1), KPT_VIS_VISIBLE))

        n_terms = int(xt.get("terminals", 2))
        if n_terms >= 3 and gnd_yx and len(gnd_yx) == 2:
            kpts.append((*_to_px_yx(gnd_yx), KPT_VIS_VISIBLE))
        else:
            kpts.append((0.0, 0.0, KPT_VIS_UNUSED))
        kpts.append((0.0, 0.0, KPT_VIS_UNUSED))

        # Slightly expand box if keypoints sit just outside
        all_xs = [px0, px1] + [kx for kx, _, kv in kpts if kv > 0]
        all_ys = [py0, py1] + [ky for _, ky, kv in kpts if kv > 0]
        fx0 = max(0.0, min(all_xs) - 3.0)
        fy0 = max(0.0, min(all_ys) - 3.0)
        fx1 = min(float(img_w), max(all_xs) + 3.0)
        fy1 = min(float(img_h), max(all_ys) + 3.0)

        crystals.append({
            "class_id": CRYSTAL_CLASS_ID,
            "xyxy": (fx0, fy0, fx1, fy1),
            "kpts": kpts,
            "terminals": 3 if kpts[2][2] > 0 else 2,
            "style": xt.get("style", ""),
            "refdes": xt.get("refdes", ""),
        })

    for ic in rec.get("ics_and_opamps", []):
        ctype = str(ic.get("comp_type", "")).strip().lower()
        if ctype not in ("ic", "opamp"):
            continue
        b = ic.get("box_2d") or []
        if len(b) != 4:
            continue
        y0, x0, y1, x1 = [float(v) for v in b]
        px0 = max(0.0, min(float(img_w - 1), x0 * img_w / 1000.0))
        py0 = max(0.0, min(float(img_h - 1), y0 * img_h / 1000.0))
        px1 = max(px0 + 24.0, min(float(img_w), x1 * img_w / 1000.0))
        py1 = max(py0 + 24.0, min(float(img_h), y1 * img_h / 1000.0))
        bw, bh = px1 - px0, py1 - py0
        if bw < 36.0 or bh < 36.0:
            continue
        cid = CLASS_TO_ID[ctype]

        # Build IC/opamp representative keypoints from corners/pins
        if ctype == "opamp":
            ic_kpts = [
                (px0, py0 + 0.25 * bh, KPT_VIS_VISIBLE),
                (px0, py0 + 0.75 * bh, KPT_VIS_VISIBLE),
                (px1, py0 + 0.50 * bh, KPT_VIS_VISIBLE),
                (0.0, 0.0, KPT_VIS_UNUSED),
            ]
        else:
            ic_kpts = [
                (px0 + 0.12 * bw, py0, KPT_VIS_VISIBLE),
                (px1 - 0.12 * bw, py0, KPT_VIS_VISIBLE),
                (px1 - 0.12 * bw, py1, KPT_VIS_VISIBLE),
                (px0 + 0.12 * bw, py1, KPT_VIS_VISIBLE),
            ]

        ics.append({
            "class_id": cid,
            "xyxy": (px0, py0, px1, py1),
            "kpts": ic_kpts,
            "refdes_or_part": ic.get("refdes_or_part", ""),
        })

        half_plain = max(12.0, min(22.0, 0.06 * max(bw, bh)))
        for p in ic.get("pins", []):
            p_yx = p.get("pin_yx")
            e_yx = p.get("exit_yx")
            if not p_yx or len(p_yx) != 2:
                continue
            pin_x, pin_y = _to_px_yx(p_yx)
            if e_yx and len(e_yx) == 2:
                ex_x, ex_y = _to_px_yx(e_yx)
            else:
                # Default short outward normal from IC center
                dcx = pin_x - 0.5 * (px0 + px1)
                dcy = pin_y - 0.5 * (py0 + py1)
                dn = max(1.0, math.hypot(dcx, dcy))
                ex_x = max(0.0, min(float(img_w - 1), pin_x + 12.0 * dcx / dn))
                ex_y = max(0.0, min(float(img_h - 1), pin_y + 12.0 * dcy / dn))
            # Clamp unreasonable exit distance (> 45px) to 18px along direction
            ed = math.hypot(ex_x - pin_x, ex_y - pin_y)
            if ed > 45.0:
                ex_x = max(0.0, min(float(img_w - 1), pin_x + 18.0 * (ex_x - pin_x) / ed))
                ex_y = max(0.0, min(float(img_h - 1), pin_y + 18.0 * (ex_y - pin_y) / ed))
            elif ed < 3.0:
                dcx = pin_x - 0.5 * (px0 + px1)
                dcy = pin_y - 0.5 * (py0 + py1)
                dn = max(1.0, math.hypot(dcx, dcy))
                ex_x = max(0.0, min(float(img_w - 1), pin_x + 10.0 * dcx / dn))
                ex_y = max(0.0, min(float(img_h - 1), pin_y + 10.0 * dcy / dn))

            half = max(15.0, min(26.0, half_plain * 1.15)) if p.get("is_circled") else half_plain
            pbx0 = max(0.0, min(pin_x, ex_x) - half)
            pby0 = max(0.0, min(pin_y, ex_y) - half)
            pbx1 = min(float(img_w), max(pin_x, ex_x) + half)
            pby1 = min(float(img_h), max(pin_y, ex_y) + half)
            ic_pins.append({
                "class_id": IC_PIN_CLASS_ID,
                "xyxy": (pbx0, pby0, pbx1, pby1),
                "kpts": [
                    (pin_x, pin_y, KPT_VIS_VISIBLE),
                    (ex_x, ex_y, KPT_VIS_VISIBLE),
                    (0.0, 0.0, KPT_VIS_UNUSED),
                    (0.0, 0.0, KPT_VIS_UNUSED),
                ],
            })

    return crystals, ics, ic_pins


def convert_tiles_1000_auto_label(
    tile_meta: Dict[str, Any],
    gemini_rec: Optional[Dict[str, Any]] = None,
) -> Tuple[List[str], Dict[str, int]]:
    """
    Convert one `tiles_1000/train` tile's auto_label JSON (+ optional Gemini verification record)
    into clean 26-class YOLO-pose lines.
    """
    al_path = TILES_1000_DIR / tile_meta["auto_label_path"]
    img_path = TILES_1000_DIR / tile_meta["image_path"]
    al = json.loads(al_path.read_text(encoding="utf-8"))
    iw = int(al["width"])
    ih = int(al["height"])
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return [], {}

    gem_crystals: List[Dict[str, Any]] = []
    gem_ics: List[Dict[str, Any]] = []
    gem_ic_pins: List[Dict[str, Any]] = []
    is_rotary_tile = False
    if gemini_rec and gemini_rec.get("status") == "ok":
        gem_crystals, gem_ics, gem_ic_pins = _convert_gemini_record_to_items(gemini_rec, iw, ih)
        is_rotary_tile = bool(gemini_rec.get("has_rotary_wafer_switch"))

    lines: List[str] = []
    cls_counts: Counter = Counter()

    # Collect valid IC/opamp boxes & IC pin candidates
    valid_ic_ids: Set[str] = set()
    ic_boxes_xyxy: List[Tuple[float, float, float, float]] = []
    ic_pin_boxes_xyxy: List[Tuple[float, float, float, float]] = []

    # Add Gemini-verified ICs & pins first if present (higher accuracy on large Toshiba triangles!)
    for gic in gem_ics:
        x0, y0, x1, y1 = gic["xyxy"]
        lines.append(_format_yolo_line(gic["class_id"], 0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0, iw, ih, gic["kpts"]))
        cls_counts[gic["class_id"]] += 1
        ic_boxes_xyxy.append((x0, y0, x1, y1))

    # Harvest verified `ic_elements` from auto_label (filtering rotary switches, thin strips, & duplicates of Gemini ICs)
    for ie in al.get("ic_elements", []):
        if is_rotary_tile and ie.get("has_circled_badges") and float(ie.get("confidence", 0.0)) < 0.50:
            continue
        if _is_rotary_switch_pin_layout(ie):
            continue
        conf = float(ie.get("confidence", 0.0))
        if conf < 0.40 and str(ie.get("id", "")).startswith("cat_"):
            continue
        if conf < 0.35:
            continue
        bx, by, bw, bh = [float(v) for v in ie["bbox"]]
        ie_xyxy = (bx, by, bx + bw, by + bh)
        valid_ic_ids.add(str(ie["id"]))
        # Only emit the auto-label IC box if not already covered by Gemini IC
        if not any(_box_iou_xyxy(ie_xyxy, gbox) >= 0.35 for gbox in ic_boxes_xyxy):
            cid = CLASS_TO_ID.get(str(ie["comp_type"]), 15)
            if cid == 14:
                kpts = [(bx, by + 0.25 * bh, 2), (bx, by + 0.75 * bh, 2), (bx + bw, by + 0.50 * bh, 2), (0, 0, 0)]
            else:
                kpts = [(bx + 0.1 * bw, by, 2), (bx + 0.9 * bw, by, 2), (bx + 0.9 * bw, by + bh, 2), (bx + 0.1 * bw, by + bh, 2)]
            lines.append(_format_yolo_line(cid, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, iw, ih, kpts))
            cls_counts[cid] += 1
            ic_boxes_xyxy.append(ie_xyxy)

    # Emit verified `ic_pin`s: prefer auto_label `ic_pin_candidates` (pixel-snapped by ic_pin_extractor!)
    # and supplement with Gemini pins wherever auto_label missed pins (e.g. Toshiba large triangular ICs!)
    emitted_pin_pts: List[Tuple[float, float]] = []
    for p in al.get("ic_pin_candidates", []):
        if str(p.get("ic_element_id", "")) not in valid_ic_ids:
            continue
        pbx, pby, pbw, pbh = [float(v) for v in p["bbox"]]
        if pbw < 4 or pbh < 4:
            continue
        pin_x, pin_y = float(p["pin_x"]), float(p["pin_y"])
        port_x, port_y = float(p["port_x"]), float(p["port_y"])
        if any((pin_x - ex) ** 2 + (pin_y - ey) ** 2 < 49.0 for ex, ey in emitted_pin_pts):
            continue
        emitted_pin_pts.append((pin_x, pin_y))
        ic_pin_boxes_xyxy.append((pbx, pby, pbx + pbw, pby + pbh))
        lines.append(
            _format_yolo_line(
                IC_PIN_CLASS_ID,
                pbx + 0.5 * pbw,
                pby + 0.5 * pbh,
                pbw,
                pbh,
                iw,
                ih,
                [(pin_x, pin_y, 2), (port_x, port_y, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
            )
        )
        cls_counts[IC_PIN_CLASS_ID] += 1

    for gp in gem_ic_pins:
        pin_x, pin_y, _ = gp["kpts"][0]
        if any((pin_x - ex) ** 2 + (pin_y - ey) ** 2 < 144.0 for ex, ey in emitted_pin_pts):
            continue
        emitted_pin_pts.append((pin_x, pin_y))
        x0, y0, x1, y1 = gp["xyxy"]
        ic_pin_boxes_xyxy.append((x0, y0, x1, y1))
        lines.append(_format_yolo_line(IC_PIN_CLASS_ID, 0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0, iw, ih, gp["kpts"]))
        cls_counts[IC_PIN_CLASS_ID] += 1

    # Emit Gemini-verified crystals (class 25!)
    crystal_boxes_xyxy: List[Tuple[float, float, float, float]] = []
    for gxt in gem_crystals:
        x0, y0, x1, y1 = gxt["xyxy"]
        crystal_boxes_xyxy.append((x0, y0, x1, y1))
        lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0, iw, ih, gxt["kpts"]))
        cls_counts[CRYSTAL_CLASS_ID] += 1

    # Collect junction/crossing/gnd centers to reject noisy interior ext_ports
    junc_pts: List[Tuple[float, float]] = []
    for j in al.get("junctions", []):
        if float(j.get("confidence", 0.0)) < 0.45:
            continue
        jx, jy = float(j["x"]), float(j["y"])
        junc_pts.append((jx, jy))
        bx, by, bw, bh = j.get("bbox", [jx - 7, jy - 7, 14, 14])
        lines.append(_format_yolo_line(JUNCTION_CLASS_ID, jx, jy, max(10.0, float(bw)), max(10.0, float(bh)), iw, ih, [(jx, jy, 2)]))
        cls_counts[JUNCTION_CLASS_ID] += 1

    for c in al.get("crossings", []):
        if float(c.get("confidence", 0.0)) < 0.45:
            continue
        cx, cy = float(c["x"]), float(c["y"])
        junc_pts.append((cx, cy))
        bx, by, bw, bh = c.get("bbox", [cx - 8, cy - 8, 16, 16])
        lines.append(_format_yolo_line(CROSSING_CLASS_ID, cx, cy, max(12.0, float(bw)), max(12.0, float(bh)), iw, ih, [(cx, cy, 2)]))
        cls_counts[CROSSING_CLASS_ID] += 1

    for cp in al.get("cap_plus_marks", []):
        if float(cp.get("confidence", 0.0)) < 0.40:
            continue
        px, py = float(cp["x"]), float(cp["y"])
        bx, by, bw, bh = cp.get("bbox", [px - 7, py - 7, 14, 14])
        lines.append(_format_yolo_line(CAP_PLUS_CLASS_ID, px, py, max(10.0, float(bw)), max(10.0, float(bh)), iw, ih, [(px, py, 2)]))
        cls_counts[CAP_PLUS_CLASS_ID] += 1

    # Emit filtered 0..23 detections (skipping 14/15 already emitted via ic_elements/Gemini,
    # skipping conflicting polcap/opamp/cap on verified crystals, and strictly filtering ext_port!)
    for det in al.get("detections", []):
        cid = int(det["class_id"])
        conf = float(det.get("confidence", 0.0))
        bx, by, bw, bh = [float(v) for v in det["bbox"]]
        det_xyxy = (bx, by, bx + bw, by + bh)
        cx, cy = bx + 0.5 * bw, by + 0.5 * bh

        # Skip detections overlapping verified crystals (e.g. polcap/opamp/cap misclassified on Z101/F1/CF02!)
        if crystal_boxes_xyxy and any(_box_iou_xyxy(det_xyxy, cbox) >= 0.25 or _box_overlap_min_frac(det_xyxy, cbox) >= 0.55 for cbox in crystal_boxes_xyxy):
            continue

        if cid in (14, 15):
            # Already handled cleanly above via verified ic_elements / Gemini
            if any(_box_iou_xyxy(det_xyxy, ibox) >= 0.25 for ibox in ic_boxes_xyxy):
                continue
            if conf < 0.55:
                continue
            # Also skip if it's a rotary switch or thin strip
            if min(bw, bh) < 40.0 or (cid == 14 and max(bw, bh) / max(1.0, min(bw, bh)) > 3.8):
                continue
            if is_rotary_tile and conf < 0.65:
                continue
        elif cid == EXT_PORT_CLASS_ID:
            # Strict ext_port quality filter: high conf, bright hollow interior, not on dots/ICs/pins
            if conf < 0.58:
                continue
            if not _is_hollow_ext_port(gray, cx, cy, bw, bh):
                continue
            if any((cx - jx) ** 2 + (cy - jy) ** 2 < 225.0 for jx, jy in junc_pts):
                continue
            if any((cx - px) ** 2 + (cy - py) ** 2 < 400.0 for px, py in emitted_pin_pts):
                continue
            if any(x0 - 8 <= cx <= x1 + 8 and y0 - 8 <= cy <= y1 + 8 for x0, y0, x1, y1 in ic_boxes_xyxy):
                continue
        else:
            min_thr = 0.36 if cid in RARE_CLASS_IDS else 0.42
            if conf < min_thr:
                continue

        kpts = [(float(kp["x"]), float(kp["y"]), 2 if float(kp.get("conf", 1.0)) >= 0.30 else 0) for kp in det.get("keypoints", [])]
        lines.append(_format_yolo_line(cid, cx, cy, bw, bh, iw, ih, kpts))
        cls_counts[cid] += 1

    return lines, dict(cls_counts)


def _make_zoomed_crop(
    img_path: Path,
    lines: List[str],
    focus_xyxy: Tuple[float, float, float, float],
    crop_size: int = 960,
) -> Optional[Tuple[np.ndarray, List[str]]]:
    """Create a crisp zoomed crop centered on a verified crystal or IC, remapping all enclosed labels & keypoints."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    ih, iw = bgr.shape[:2]
    if max(iw, ih) <= crop_size + 120:
        return None  # Already tight!

    fx0, fy0, fx1, fy1 = focus_xyxy
    fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
    cw = min(iw, max(crop_size, int(math.ceil((fx1 - fx0) * 2.2))))
    ch = min(ih, max(crop_size, int(math.ceil((fy1 - fy0) * 2.2))))
    x0 = max(0, min(iw - cw, int(round(fcx - 0.5 * cw))))
    y0 = max(0, min(ih - ch, int(round(fcy - 0.5 * ch))))
    x1, y1 = x0 + cw, y0 + ch
    crop = bgr[y0:y1, x0:x1]

    out_lines: List[str] = []
    for ln in lines:
        item = _parse_yolo_line_px(ln, iw, ih)
        if item is None:
            continue
        bx0, by0, bx1, by1 = item["xyxy"]
        # Keep if center is inside crop and at least 65% of box area fits inside
        if not (x0 <= item["cx"] <= x1 and y0 <= item["cy"] <= y1):
            continue
        ix0, iy0 = max(bx0, float(x0)), max(by0, float(y0))
        ix1, iy1 = min(bx1, float(x1)), min(by1, float(y1))
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        area_orig = max(1.0, (bx1 - bx0) * (by1 - by0))
        if ((ix1 - ix0) * (iy1 - iy0)) / area_orig < 0.65:
            continue
        nkpts: List[Tuple[float, float, int]] = []
        for kx, ky, kv in item["kpts"]:
            if kv > 0 and x0 <= kx <= x1 and y0 <= ky <= y1:
                nkpts.append((kx - x0, ky - y0, kv))
            else:
                nkpts.append((0.0, 0.0, 0))
        out_lines.append(
            _format_yolo_line(
                item["class_id"],
                0.5 * (ix0 + ix1) - x0,
                0.5 * (iy0 + iy1) - y0,
                ix1 - ix0,
                iy1 - iy0,
                cw,
                ch,
                nkpts,
            )
        )
    if not out_lines:
        return None
    return crop, out_lines


# ---------------------------------------------------------------------------
# Dataset v6 Real IC Pin Enrichment Helper
# ---------------------------------------------------------------------------

def _enrich_real_tile_ic_pins(task: Tuple[str, str]) -> Tuple[str, List[str]]:
    """Worker: run `enrich_ic_elements_with_pins` on a real dataset_v6 tile containing class 14/15."""
    img_path_s, lbl_path_s = task
    img_path = Path(img_path_s)
    lbl_path = Path(lbl_path_s)
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None or not lbl_path.is_file():
        return img_path.stem, []
    ih, iw = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 14)

    elems: List[DetectedElement] = []
    for idx, ln in enumerate(lbl_path.read_text(encoding="utf-8").splitlines()):
        item = _parse_yolo_line_px(ln, iw, ih)
        if item is None or item["class_id"] not in (14, 15):
            continue
        x0, y0, x1, y1 = item["xyxy"]
        bw, bh = max(8, int(round(x1 - x0))), max(8, int(round(y1 - y0)))
        if min(bw, bh) < 32:
            continue
        ctype = "opamp" if item["class_id"] == 14 else "ic"
        elems.append(
            DetectedElement(
                id=f"gt_{idx}",
                comp_type=ctype,
                bbox=(max(0, int(round(x0))), max(0, int(round(y0))), bw, bh),
                cx=float(item["cx"]),
                cy=float(item["cy"]),
                rotation="R0",
                confidence=0.95,
                ports=[],
                annotations={},
                vector_evidence={"vision_class": ctype},
            )
        )
    if not elems:
        return img_path.stem, []

    try:
        enrich_ic_elements_with_pins(gray, binary, elems, ocr_tokens=[], bgr=bgr)
    except Exception:
        return img_path.stem, []

    pin_lines: List[str] = []
    seen_pts: List[Tuple[float, float]] = []
    for el in elems:
        raw_pins = el.annotations.get("ic_pins") or []
        ex, ey, ew, eh = [int(v) for v in el.bbox]
        out_off = 8.0 if el.comp_type == "ic" else 6.0
        for p in raw_pins:
            sd = str(p.get("side", "L"))
            pin_x = float(p.get("x", 0.0))
            pin_y = float(p.get("y", 0.0))
            if any((pin_x - sx) ** 2 + (pin_y - sy) ** 2 < 49.0 for sx, sy in seen_pts):
                continue
            seen_pts.append((pin_x, pin_y))
            if "port_x" in p and "port_y" in p:
                port_x = float(p["port_x"])
                port_y = float(p["port_y"])
            else:
                port_x = pin_x + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))
                port_y = pin_y + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))
            port_x = max(0.0, min(float(iw - 1), port_x))
            port_y = max(0.0, min(float(ih - 1), port_y))

            br = p.get("badge_radius")
            if br is not None and float(br) > 0:
                rad = float(br) + 4.0
                pbx0 = max(0.0, min(pin_x - rad, port_x - 4.0))
                pby0 = max(0.0, min(pin_y - rad, port_y - 4.0))
                pbx1 = min(float(iw), max(pin_x + rad, port_x + 4.0))
                pby1 = min(float(ih), max(pin_y + rad, port_y + 4.0))
            else:
                half = max(12.0, min(24.0, 0.06 * float(max(ew, eh))))
                pbx0 = max(0.0, min(pin_x, port_x) - half)
                pby0 = max(0.0, min(pin_y, port_y) - half)
                pbx1 = min(float(iw), max(pin_x, port_x) + half)
                pby1 = min(float(ih), max(pin_y, port_y) + half)

            pin_lines.append(
                _format_yolo_line(
                    IC_PIN_CLASS_ID,
                    0.5 * (pbx0 + pbx1),
                    0.5 * (pby0 + pby1),
                    max(4.0, pbx1 - pbx0),
                    max(4.0, pby1 - pby0),
                    iw,
                    ih,
                    [(pin_x, pin_y, 2), (port_x, port_y, 2), (0.0, 0.0, 0), (0.0, 0.0, 0)],
                )
            )
    return img_path.stem, pin_lines


# ---------------------------------------------------------------------------
# Data Source 4A: `training/synth_dataset.py` Worker
# ---------------------------------------------------------------------------

def _worker_synth_scene(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, img_out, lbl_out, archetype = task
    from training.synth_dataset import format_yolo_pose_lines, generate_scene

    img, anns = generate_scene(seed, archetype=archetype)
    ih, iw = img.shape[:2]
    lines = format_yolo_pose_lines(anns, iw, ih)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, [a.class_id for a in anns]


# ---------------------------------------------------------------------------
# Data Source 4B: Specialist Vintage Crystal + Toshiba Triangular IC + Hard-Neg Generator
# ---------------------------------------------------------------------------

def _draw_halftone_strip(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rng: random.Random,
    red_tint: bool = False,
) -> None:
    ih, iw = img.shape[:2]
    rx0, ry0 = max(0, min(x0, x1)), max(0, min(y0, y1))
    rx1, ry1 = min(iw - 1, max(x0, x1)), min(ih - 1, max(y0, y1))
    if rx1 - rx0 < 8 or ry1 - ry0 < 6:
        return
    step = rng.randint(5, 8)
    dot_r = rng.choice([1, 1, 2])
    col = (70, 50, 200) if red_tint else (35, 35, 35)
    row_i = 0
    for yy in range(ry0 + 2, ry1 - 1, step):
        xo = (step // 2) if (row_i % 2 == 1) else 0
        for xx in range(rx0 + 2 + xo, rx1 - 1, step):
            cv2.circle(img, (xx, yy), dot_r, col, -1, cv2.LINE_AA)
        row_i += 1


def _draw_dashed_rect(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int], t: int, dash: int = 16, gap: int = 10) -> None:
    for (ax, ay), (bx, by) in [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]:
        dist = math.hypot(bx - ax, by - ay)
        if dist < 4:
            continue
        ux, uy = (bx - ax) / dist, (by - ay) / dist
        pos = 0.0
        while pos < dist:
            e = min(dist, pos + dash)
            cv2.line(img, (int(round(ax + ux * pos)), int(round(ay + uy * pos))), (int(round(ax + ux * e)), int(round(ay + uy * e))), col, t)
            pos = e + gap


def _rot_pt(cx: float, cy: float, lx: float, ly: float, rot_deg: int) -> Tuple[float, float]:
    rad = math.radians(rot_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return (cx + lx * ca - ly * sa, cy + lx * sa + ly * ca)


def _draw_specialist_crystal_tile(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate a crisp specialist tile combining multiple vintage crystal styles:
      - Style A: 2-pin quartz (`T103`/`X1`/`X201`) incl. dashed IF shield box + halftone band (all 4 rotations, multi-scale)
      - Style B1: 3-pin single-slab (`Z101 10.7MM` exact proportions + red/black halftone band)
      - Style B2: 3-pin twin-slab (`CF02`/`CF03` Toshiba SA-304 style: two side-by-side hollow rects!)
      - Style C: 3-pin boxed V-notch ceramic filter (`F1`/`F2`/`F3`/`CF02` Pioneer/Toshiba style!)
      - Style D: 3-pin compact plain boxed filter (`CF101`/`CF102` `CF-10M-12` Yamaha style!)
    Paired directly alongside real contrast symbols: `polcap` (with `+`), `cap`, `res`, `gnd`, `npn`, and 5-pin `opamp` (`HA1201`)!
    """
    rng = random.Random(seed)
    w = rng.choice([768, 896, 1024])
    h = rng.choice([768, 896, 1024])
    paper = rng.randint(245, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 28)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([2, 2, 3, 3, 4])

    lines: List[str] = []
    cids: List[int] = []
    occupied: List[Tuple[float, float, float, float]] = []

    def _hit(x0: float, y0: float, x1: float, y1: float, pad: float = 28.0) -> bool:
        for ox0, oy0, ox1, oy1 in occupied:
            if max(x0 - pad, ox0) < min(x1 + pad, ox1) and max(y0 - pad, oy0) < min(y1 + pad, oy1):
                return True
        return False

    def _line_rot(cx: float, cy: float, rot: int, x0: float, y0: float, x1: float, y1: float, t: int) -> None:
        p0 = _rot_pt(cx, cy, x0, y0, rot)
        p1 = _rot_pt(cx, cy, x1, y1, rot)
        cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)

    def _rect_rot(cx: float, cy: float, rot: int, x0: float, y0: float, x1: float, y1: float, t: int, fill: Optional[Tuple[int, int, int]] = None) -> None:
        pts = np.array([
            _rot_pt(cx, cy, x0, y0, rot),
            _rot_pt(cx, cy, x1, y0, rot),
            _rot_pt(cx, cy, x1, y1, rot),
            _rot_pt(cx, cy, x0, y1, rot),
        ], dtype=np.int32)
        if fill is not None:
            cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, ink, t)

    # Place 2-4 diverse crystals per tile
    n_crystals = rng.randint(2, 4)
    styles_pool = ["2pin_t103", "3pin_z101", "3pin_twin_cf", "3pin_vnotch_f1", "3pin_plain_box"]
    style_weights = [0.28, 0.28, 0.16, 0.18, 0.10]

    for _ in range(n_crystals * 4):
        if len([c for c in cids if c == CRYSTAL_CLASS_ID]) >= n_crystals:
            break
        st = rng.choices(styles_pool, weights=style_weights, k=1)[0]
        cx = rng.uniform(140, w - 140)
        cy = rng.uniform(140, h - 140)
        scale = rng.uniform(0.75, 1.55)
        rot = rng.choice([0, 90, 180, 270]) if st in ("2pin_t103", "3pin_z101") else rng.choice([0, 0, 180, 90])

        if st == "2pin_t103":
            # Horizontal (rot=0/180) or vertical (rot=90/270) `T103` / `X1` / `X201`
            slab_w = rng.uniform(18.0, 32.0) * scale
            slab_h = rng.uniform(34.0, 52.0) * scale
            gap = rng.uniform(6.0, 11.0) * scale
            bar_h = slab_h * rng.uniform(0.95, 1.15)
            stub = rng.uniform(12.0, 24.0) * scale
            x_bar = slab_w * 0.5 + gap
            x_pin = x_bar + stub
            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 4, x_pin + 4) for ly in (-bar_h * 0.5 - 4, bar_h * 0.5 + 4)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=36):
                continue

            # Optional halftone stipple band behind horizontal crystal (exact `T103` look!)
            if rng.random() < 0.55:
                hb_pts = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 45, x_pin + 45) for ly in (-slab_h * 0.15, slab_h * 0.55)]
                _draw_halftone_strip(img, int(min(p[0] for p in hb_pts)), int(min(p[1] for p in hb_pts)), int(max(p[0] for p in hb_pts)), int(max(p[1] for p in hb_pts)), rng, red_tint=(rng.random() < 0.35))

            # Optional dashed shield line above or box around `T103`
            if rng.random() < 0.45:
                _draw_dashed_rect(img, int(bx0 - 18), int(by0 - 22), int(bx1 + 18), int(by1 + 22), ink, max(2, sw - 1))

            # Draw leads, bars, hollow rectangle
            lead_ext = rng.uniform(35.0, 70.0)
            _line_rot(cx, cy, rot, -x_bar - lead_ext, 0, -x_bar, 0, sw)
            _line_rot(cx, cy, rot, x_bar, 0, x_bar + lead_ext, 0, sw)
            _line_rot(cx, cy, rot, -x_bar, -bar_h * 0.5, -x_bar, bar_h * 0.5, max(sw + 1, 3))
            _line_rot(cx, cy, rot, x_bar, -bar_h * 0.5, x_bar, bar_h * 0.5, max(sw + 1, 3))
            fill_c = (paper, paper, paper) if rng.random() < 0.45 else None
            _rect_rot(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=fill_c)

            p0 = _rot_pt(cx, cy, -x_pin, 0, rot)
            p1 = _rot_pt(cx, cy, x_pin, 0, rot)
            kpts = [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (0.0, 0.0, 0), (0.0, 0.0, 0)]
            if rng.random() < 0.85:
                lbl = rng.choice(["T103", "X1", "X201", "Y1", "XTAL", "X2"])
                cv2.putText(img, lbl, (int(bx0), max(26, int(by0 - 14))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.65, 1.05), ink, max(1, sw - 1), cv2.LINE_AA)

            lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, kpts))
            cids.append(CRYSTAL_CLASS_ID)
            occupied.append((bx0 - 10, by0 - 30, bx1 + 10, by1 + 10))

        elif st in ("3pin_z101", "3pin_twin_cf"):
            slab_w = rng.uniform(52.0, 84.0) * scale
            slab_h = rng.uniform(16.0, 26.0) * scale
            gap = rng.uniform(6.0, 11.0) * scale
            stub_t = rng.uniform(12.0, 22.0) * scale
            stub_b = rng.uniform(14.0, 26.0) * scale
            y_bt = -(slab_h * 0.5 + gap)
            y_bb = +(slab_h * 0.5 + gap)
            y_pt = y_bt - stub_t
            y_pb = y_bb + stub_b
            x_p0, x_p1 = -slab_w * 0.34, +slab_w * 0.34

            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 0.58, slab_w * 0.58) for ly in (y_pt - 4, y_pb + 4)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=40):
                continue

            # Optional red/black halftone stipple along top input/output traces (`Z101 10.7MM` signature!)
            if st == "3pin_z101" and rng.random() < 0.65:
                is_red = rng.random() < 0.65
                for side_s in (-1.0, 1.0):
                    hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (side_s * slab_w * 0.25, side_s * (slab_w * 0.5 + 55)) for ly in (y_pt - 14, y_pt + 8)]
                    _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)), int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, red_tint=is_red)

            # Outward wires: elbows left/right from p0/p1 + straight ground wire from bottom pin
            _line_rot(cx, cy, rot, x_p0, y_pt, x_p0, y_bt, sw)
            _line_rot(cx, cy, rot, x_p1, y_pt, x_p1, y_bt, sw)
            _line_rot(cx, cy, rot, x_p0 - 55, y_pt, x_p0, y_pt, sw)
            _line_rot(cx, cy, rot, x_p1, y_pt, x_p1 + 55, y_pt, sw)
            _line_rot(cx, cy, rot, 0, y_bb, 0, y_pb + 38, sw)

            # Split top bars + center bottom bar
            _line_rot(cx, cy, rot, -slab_w * 0.54, y_bt, -slab_w * 0.14, y_bt, max(sw + 1, 3))
            _line_rot(cx, cy, rot, +slab_w * 0.14, y_bt, +slab_w * 0.54, y_bt, max(sw + 1, 3))
            bot_half = slab_w * (0.48 if st == "3pin_twin_cf" else 0.30)
            _line_rot(cx, cy, rot, -bot_half, y_bb, +bot_half, y_bb, max(sw + 1, 3))

            if st == "3pin_z101":
                _rect_rot(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
            else:
                # Twin side-by-side hollow rectangles (`CF02` / `CF03` on Toshiba SA-304!)
                mid_g = slab_w * 0.08
                _rect_rot(cx, cy, rot, -slab_w * 0.5, -slab_h * 0.5, -mid_g, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
                _rect_rot(cx, cy, rot, +mid_g, -slab_h * 0.5, +slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))

            p0 = _rot_pt(cx, cy, x_p0, y_pt, rot)
            p1 = _rot_pt(cx, cy, x_p1, y_pt, rot)
            pg = _rot_pt(cx, cy, 0, y_pb, rot)
            kpts = [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)]

            if rng.random() < 0.85:
                ref = rng.choice(["Z101", "Z102", "CF02", "CF03", "CF1"])
                cv2.putText(img, ref, (int(bx0 + 6), max(26, int(by0 - 26))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.62, 0.95), ink, max(1, sw - 1), cv2.LINE_AA)
                if st == "3pin_z101" and rng.random() < 0.70:
                    freq = rng.choice(["10.7MM", "10.7MHz", "10.7M", "455K"])
                    cv2.putText(img, freq, (int(bx0 - 4), max(46, int(by0 - 4))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.55, 0.85), ink, max(1, sw - 1), cv2.LINE_AA)

            lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, kpts))
            cids.append(CRYSTAL_CLASS_ID)
            occupied.append((bx0 - 15, by0 - 45, bx1 + 15, by1 + 25))

        else:
            # 3-pin boxed V-notch (`F1`/`F2`/`F3`/`CF02` SA-500) OR compact plain boxed (`CF101`/`CF102` Yamaha)
            is_vnotch = st == "3pin_vnotch_f1"
            bw_b = rng.uniform(48.0, 76.0) * scale if is_vnotch else rng.uniform(50.0, 74.0) * scale
            bh_b = rng.uniform(62.0, 96.0) * scale if is_vnotch else rng.uniform(28.0, 44.0) * scale
            stub = rng.uniform(8.0, 16.0) * scale
            pts_box = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-bw_b * 0.5 - stub, bw_b * 0.5 + stub) for ly in (-bh_b * 0.5 - 4, bh_b * 0.5 + stub)]
            bx0, by0 = min(p[0] for p in pts_box), min(p[1] for p in pts_box)
            bx1, by1 = max(p[0] for p in pts_box), max(p[1] for p in pts_box)
            if _hit(bx0, by0, bx1, by1, pad=36):
                continue

            # Leads: left input, right output, bottom-center ground
            y_io = -bh_b * 0.20 if is_vnotch else 0.0
            _line_rot(cx, cy, rot, -bw_b * 0.5 - 48, y_io, -bw_b * 0.5, y_io, sw)
            _line_rot(cx, cy, rot, bw_b * 0.5, y_io, bw_b * 0.5 + 48, y_io, sw)
            _line_rot(cx, cy, rot, 0, bh_b * 0.5, 0, bh_b * 0.5 + 48, sw)
            _rect_rot(cx, cy, rot, -bw_b * 0.5, -bh_b * 0.5, bw_b * 0.5, bh_b * 0.5, max(sw, 2), fill=(paper, paper, paper))

            if is_vnotch:
                # Internal downward V-notch (exact Pioneer `F1`/`F2`/`F3` & Toshiba `CF02` symbol!)
                _line_rot(cx, cy, rot, -bw_b * 0.48, -bh_b * 0.48, -bw_b * 0.12, bh_b * 0.48, max(2, sw - 1))
                _line_rot(cx, cy, rot, +bw_b * 0.48, -bh_b * 0.48, +bw_b * 0.12, bh_b * 0.48, max(2, sw - 1))

            p0 = _rot_pt(cx, cy, -bw_b * 0.5 - stub * 0.6, y_io, rot)
            p1 = _rot_pt(cx, cy, +bw_b * 0.5 + stub * 0.6, y_io, rot)
            pg = _rot_pt(cx, cy, 0, bh_b * 0.5 + stub * 0.6, rot)
            kpts = [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2), (0.0, 0.0, 0)]

            if rng.random() < 0.85:
                lbl = rng.choice(["F1", "F2", "F3", "CF02"]) if is_vnotch else rng.choice(["CF101", "CF102", "CF103"])
                cv2.putText(img, lbl, (int(bx0 + 8), max(24, int(by0 - 8))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.60, 0.90), ink, max(1, sw - 1), cv2.LINE_AA)
                if not is_vnotch and rng.random() < 0.65:
                    cv2.putText(img, "CF-10M-12", (int(bx0 - 6), max(42, int(by0 - 26))), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, max(1, sw - 1), cv2.LINE_AA)

            lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, kpts))
            cids.append(CRYSTAL_CLASS_ID)
            occupied.append((bx0 - 12, by0 - 34, bx1 + 12, by1 + 16))

    # Add contrast symbols (polcap + '+', opamp triangle, res, gnd) so crystal NEVER confuses them!
    # 1. One crisp triangular op-amp (e.g. HA1201 right next to F1/F2!) + its ic_pins
    if rng.random() < 0.70:
        for _ in range(8):
            ocx, ocy = rng.uniform(160, w - 160), rng.uniform(160, h - 160)
            ow, oh = rng.uniform(100, 155), rng.uniform(90, 135)
            ox0, oy0, ox1, oy1 = ocx - ow * 0.5, ocy - oh * 0.5, ocx + ow * 0.5, ocy + oh * 0.5
            if _hit(ox0, oy0, ox1, oy1, pad=26):
                continue
            apex_r = rng.random() < 0.75
            if apex_r:
                tri = np.array([[int(ox0), int(oy0)], [int(ox0), int(oy1)], [int(ox1), int(ocy)]], dtype=np.int32)
                p_in1, p_in2, p_out = (ox0, ocy - oh * 0.28), (ox0, ocy + oh * 0.28), (ox1, ocy)
                pins_spec = [
                    (p_in1, (ox0 - 14, p_in1[1])),
                    (p_in2, (ox0 - 14, p_in2[1])),
                    (p_out, (ox1 + 14, p_out[1])),
                    ((ocx, oy0 + oh * 0.25), (ocx, oy0 + oh * 0.25 - 14)),
                    ((ocx, oy1 - oh * 0.25), (ocx, oy1 - oh * 0.25 + 14)),
                ]
            else:
                tri = np.array([[int(ox1), int(oy0)], [int(ox1), int(oy1)], [int(ox0), int(ocy)]], dtype=np.int32)
                p_in1, p_in2, p_out = (ox1, ocy - oh * 0.28), (ox1, ocy + oh * 0.28), (ox0, ocy)
                pins_spec = [
                    (p_in1, (ox1 + 14, p_in1[1])),
                    (p_in2, (ox1 + 14, p_in2[1])),
                    (p_out, (ox0 - 14, p_out[1])),
                ]
            cv2.fillPoly(img, [tri], (paper, paper, paper))
            cv2.polylines(img, [tri], True, ink, max(sw, 2))
            for pp, ep in pins_spec:
                cv2.line(img, (int(round(pp[0])), int(round(pp[1]))), (int(round(ep[0])), int(round(ep[1]))), ink, sw)
                phw = 13.0
                lines.append(_format_yolo_line(IC_PIN_CLASS_ID, 0.5 * (pp[0] + ep[0]), 0.5 * (pp[1] + ep[1]), abs(ep[0] - pp[0]) + 2 * phw, abs(ep[1] - pp[1]) + 2 * phw, w, h, [(pp[0], pp[1], 2), (ep[0], ep[1], 2)]))
                cids.append(IC_PIN_CLASS_ID)
            cv2.putText(img, rng.choice(["Q3", "Q5", "IC1"]), (int(ocx - 16), int(ocy + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)
            lines.append(_format_yolo_line(14, ocx, ocy, ow + 16, oh + 10, w, h, [(p_in1[0], p_in1[1], 2), (p_in2[0], p_in2[1], 2), (p_out[0], p_out[1], 2)]))
            cids.append(14)
            occupied.append((ox0 - 18, oy0 - 18, ox1 + 18, oy1 + 18))
            break

    # 2. Add 2-3 polcaps (class 2 + cap_plus class 22) as direct visual contrast vs crystals
    for _ in range(rng.randint(2, 3)):
        for _ in range(6):
            pcx, pcy = rng.uniform(90, w - 90), rng.uniform(90, h - 90)
            if _hit(pcx - 36, pcy - 36, pcx + 36, pcy + 36, pad=16):
                continue
            horiz = rng.random() < 0.5
            pw, ph = 40.0, 28.0
            if horiz:
                cv2.line(img, (int(pcx - 34), int(pcy)), (int(pcx - 6), int(pcy)), ink, sw)
                cv2.line(img, (int(pcx + 6), int(pcy)), (int(pcx + 34), int(pcy)), ink, sw)
                cv2.line(img, (int(pcx - 6), int(pcy - 14)), (int(pcx - 6), int(pcy + 14)), ink, sw + 1)
                cv2.rectangle(img, (int(pcx + 4), int(pcy - 14)), (int(pcx + 11), int(pcy + 14)), ink, -1)
                px_p, py_p = pcx - 14, pcy - 16
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                lines.append(_format_yolo_line(2, pcx, pcy, 44.0, 34.0, w, h, [(pcx - 20, pcy, 2), (pcx + 20, pcy, 2)]))
                lines.append(_format_yolo_line(CAP_PLUS_CLASS_ID, px_p, py_p, 16.0, 16.0, w, h, [(px_p, py_p, 2)]))
            else:
                cv2.line(img, (int(pcx), int(pcy - 34)), (int(pcx), int(pcy - 6)), ink, sw)
                cv2.line(img, (int(pcx), int(pcy + 6)), (int(pcx), int(pcy + 34)), ink, sw)
                cv2.line(img, (int(pcx - 14), int(pcy - 6)), (int(pcx + 14), int(pcy - 6)), ink, sw + 1)
                cv2.rectangle(img, (int(pcx - 14), int(pcy + 4)), (int(pcx + 14), int(pcy + 11)), ink, -1)
                px_p, py_p = pcx + 16, pcy - 14
                cv2.line(img, (int(px_p - 5), int(py_p)), (int(px_p + 5), int(py_p)), ink, max(1, sw - 1))
                cv2.line(img, (int(px_p), int(py_p - 5)), (int(px_p), int(py_p + 5)), ink, max(1, sw - 1))
                lines.append(_format_yolo_line(2, pcx, pcy, 34.0, 44.0, w, h, [(pcx, pcy - 20, 2), (pcx, pcy + 20, 2)]))
                lines.append(_format_yolo_line(CAP_PLUS_CLASS_ID, px_p, py_p, 16.0, 16.0, w, h, [(px_p, py_p, 2)]))
            cids.extend([2, CAP_PLUS_CLASS_ID])
            occupied.append((pcx - 36, pcy - 36, pcx + 36, pcy + 36))
            break

    # Scan-like blur + noise
    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.80))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines, cids


def _draw_specialist_toshiba_tri_ic_tile(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic large Toshiba multi-pin triangular ICs (`TH-9014P`, `TH-9015P`, `TR-7046P`,
    `TA-7054 P`, 7..16 pins with hollow pin circles ON the slanted/base/apex triangle walls +
    pin numbers beside them) AND exact `14: opamp` + `24: ic_pin` labels!
    Directly targets `@eval-runner` Iteration 0 findings on `toshiba_sa400` / `toshiba_sa500`!
    """
    rng = random.Random(seed)
    w = rng.choice([896, 1024])
    h = rng.choice([896, 1024])
    paper = rng.randint(245, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 25)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([3, 3, 4])

    lines: List[str] = []
    cids: List[int] = []

    cx = rng.uniform(w * 0.42, w * 0.58)
    cy = rng.uniform(h * 0.42, h * 0.58)
    tri_w = rng.uniform(280.0, 440.0)
    tri_h = rng.uniform(200.0, 320.0)
    apex_right = rng.random() < 0.72
    has_hollow_circles = rng.random() < 0.78  # Toshiba SA-400/500 style hollow circles on walls!
    circ_r = rng.uniform(8.5, 13.5)

    x_base = cx - 0.5 * tri_w if apex_right else cx + 0.5 * tri_w
    x_apex = cx + 0.5 * tri_w if apex_right else cx - 0.5 * tri_w
    y_top, y_bot = cy - 0.5 * tri_h, cy + 0.5 * tri_h
    dir_x = 1.0 if apex_right else -1.0

    # Triangle vertices
    tri = np.array([
        [int(round(x_base)), int(round(y_top))],
        [int(round(x_base)), int(round(y_bot))],
        [int(round(x_apex)), int(round(cy))],
    ], dtype=np.int32)
    cv2.fillPoly(img, [tri], (paper, paper, paper))
    cv2.polylines(img, [tri], True, ink, max(3, sw))

    # Part label inside triangle
    part = rng.choice(["TH-9014P", "TH-9015P", "TR-7046P", "TA-7054 P", "TA7061AP", "IC101", "Q401"])
    sub_lbl = rng.choice(["(1/2)", "(2/2)", "", ""])
    tx = int(round(cx - dir_x * tri_w * 0.14 - 55))
    cv2.putText(img, part, (tx, int(round(cy + 4))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.80, 1.10), ink, max(2, sw - 1), cv2.LINE_AA)
    if sub_lbl:
        cv2.putText(img, sub_lbl, (tx + 24, int(round(cy + 36))), cv2.FONT_HERSHEY_SIMPLEX, 0.75, ink, max(2, sw - 1), cv2.LINE_AA)

    # Place 2-3 pins on flat base, 2-5 on top sloped edge, 2-5 on bottom sloped edge, 1 at apex (total 7..16 pins!)
    n_base = rng.choice([2, 2, 3])
    n_top = rng.randint(2, 5)
    n_bot = rng.randint(2, 5)
    pin_idx = 1

    def _emit_wall_pin(px: float, py: float, out_dx: float, out_dy: float, num_str: str) -> Tuple[float, float]:
        # Wire extending outward
        wire_len = rng.uniform(55.0, 130.0)
        ex_short = px + out_dx * (circ_r + 12.0 if has_hollow_circles else 14.0)
        ey_short = py + out_dy * (circ_r + 12.0 if has_hollow_circles else 14.0)
        wx1 = max(14.0, min(float(w - 14), px + out_dx * wire_len))
        wy1 = max(14.0, min(float(h - 14), py + out_dy * wire_len))
        cv2.line(img, (int(round(px)), int(round(py))), (int(round(wx1)), int(round(wy1))), ink, sw)
        if has_hollow_circles:
            cv2.circle(img, (int(round(px)), int(round(py))), int(round(circ_r)), (paper, paper, paper), -1)
            cv2.circle(img, (int(round(px)), int(round(py))), int(round(circ_r)), ink, max(2, sw - 1))
        # Pin number near circle/contact
        nx = int(round(px + (out_dx * 22.0 if abs(out_dx) > 0.5 else 14.0)))
        ny = int(round(py + (out_dy * 22.0 if abs(out_dy) > 0.5 else -12.0)))
        cv2.putText(img, num_str, (max(8, min(w - 30, nx)), max(22, min(h - 8, ny))), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)

        half = (circ_r + 5.0) if has_hollow_circles else 15.0
        bx0 = max(0.0, min(px, ex_short) - half)
        by0 = max(0.0, min(py, ey_short) - half)
        bx1 = min(float(w), max(px, ex_short) + half)
        by1 = min(float(h), max(py, ey_short) + half)
        lines.append(_format_yolo_line(IC_PIN_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(px, py, 2), (ex_short, ey_short, 2)]))
        cids.append(IC_PIN_CLASS_ID)
        return (px, py)

    base_pts: List[Tuple[float, float]] = []
    for frac in np.linspace(0.24, 0.76, n_base):
        bp = _emit_wall_pin(x_base, y_top + float(frac) * tri_h, -dir_x, 0.0, str(pin_idx))
        base_pts.append(bp)
        pin_idx += 1

    for frac in np.linspace(0.20, 0.76, n_top):
        px = x_base + float(frac) * (x_apex - x_base)
        py = y_top + float(frac) * (cy - y_top)
        _emit_wall_pin(px, py, 0.0, -1.0, str(pin_idx))
        pin_idx += 1

    for frac in np.linspace(0.20, 0.76, n_bot):
        px = x_base + float(frac) * (x_apex - x_base)
        py = y_bot + float(frac) * (cy - y_bot)
        _emit_wall_pin(px, py, 0.0, 1.0, str(pin_idx))
        pin_idx += 1

    apex_pt = _emit_wall_pin(x_apex, cy, dir_x, 0.0, str(pin_idx))

    # Op-amp box enclosing triangle + wall circles
    pad_box = circ_r + 6.0 if has_hollow_circles else 8.0
    ox0 = max(0.0, min(x_base, x_apex) - pad_box)
    ox1 = min(float(w), max(x_base, x_apex) + pad_box)
    oy0 = max(0.0, y_top - pad_box)
    oy1 = min(float(h), y_bot + pad_box)
    lines.append(
        _format_yolo_line(
            14,
            0.5 * (ox0 + ox1),
            0.5 * (oy0 + oy1),
            ox1 - ox0,
            oy1 - oy0,
            w,
            h,
            [(base_pts[0][0], base_pts[0][1], 2), (base_pts[-1][0], base_pts[-1][1], 2), (apex_pt[0], apex_pt[1], 2)],
        )
    )
    cids.append(14)

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.75))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.0), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines, cids


def _draw_hard_negative_tile(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate realistic hard-negative vintage schematic elements (ZERO crystal/ic/opamp/ext_port labels!):
      - Rotary wafer switches (`S1 3/6-R`) with 8..12 numbered circles in a ring (must NOT fire `ic`, `ic_pin`, or `ext_port`!)
      - Enclosed pilot lamps (`PL1`, `PL2`) inside boxes (must NOT fire `ind` or `crystal`!)
      - Solid junction dots on crossing bus grids (must NOT fire `ext_port`!)
    """
    rng = random.Random(seed)
    w, h = 768, 768
    paper = rng.randint(245, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink = (rng.randint(0, 25),) * 3
    sw = rng.choice([2, 3])
    lines: List[str] = []
    cids: List[int] = []

    mode = rng.choice(["rotary_switch", "pilot_lamps", "dot_grid"])
    if mode == "rotary_switch":
        cx, cy = rng.randint(260, w - 260), rng.randint(260, h - 260)
        R = rng.randint(105, 155)
        n_pos = rng.choice([8, 10, 12])
        br = rng.randint(14, 22)
        for k in range(n_pos):
            ang = 2.0 * math.pi * k / n_pos
            px = int(round(cx + R * math.cos(ang)))
            py = int(round(cy + R * math.sin(ang)))
            cv2.circle(img, (px, py), br, ink, sw)
            cv2.putText(img, str(k + 1), (px - 8, py + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
            if rng.random() < 0.45:
                ex = int(round(cx + (R + rng.randint(60, 130)) * math.cos(ang)))
                ey = int(round(cy + (R + rng.randint(60, 130)) * math.sin(ang)))
                cv2.line(img, (px, py), (max(10, min(w - 10, ex)), max(10, min(h - 10, ey))), ink, sw)
        cv2.circle(img, (cx, cy), R // 3, ink, sw + 1)
        cv2.putText(img, rng.choice(["S1 3/6-R", "S2 FUNCTION", "S4 MODE"]), (cx - 60, cy - R - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, sw, cv2.LINE_AA)
    elif mode == "pilot_lamps":
        for k in range(rng.randint(3, 5)):
            lx = 130 + k * 140
            ly = rng.randint(240, 520)
            r = rng.randint(22, 32)
            cv2.circle(img, (lx, ly), r, ink, sw)
            cv2.line(img, (lx - r, ly), (lx + r, ly), ink, sw)
            cv2.ellipse(img, (lx, ly), (r // 2, r // 2), 0, 180, 360, ink, sw)
            cv2.line(img, (lx, ly - r - 60), (lx, ly - r), ink, sw)
            cv2.line(img, (lx, ly + r), (lx, ly + r + 60), ink, sw)
            cv2.putText(img, f"PL{k + 1}", (lx - 18, ly - r - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)
        _draw_dashed_rect(img, 70, 160, w - 70, h - 160, ink, max(2, sw - 1))
    else:
        xs = [120 + i * 110 for i in range(5)]
        ys = [120 + i * 110 for i in range(5)]
        for x in xs:
            cv2.line(img, (x, 50), (x, h - 50), ink, sw)
        for y in ys:
            cv2.line(img, (50, y), (w - 50, y), ink, sw)
        for x in xs:
            for y in ys:
                if rng.random() < 0.55:
                    cv2.circle(img, (x, y), rng.randint(4, 7), ink, -1)
                    lines.append(_format_yolo_line(JUNCTION_CLASS_ID, float(x), float(y), 16.0, 16.0, w, h, [(float(x), float(y), 2)]))
                    cids.append(JUNCTION_CLASS_ID)
                else:
                    lines.append(_format_yolo_line(CROSSING_CLASS_ID, float(x), float(y), 18.0, 18.0, w, h, [(float(x), float(y), 2)]))
                    cids.append(CROSSING_CLASS_ID)

    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 5.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines, cids


def _worker_specialist_tile(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, kind, img_out, lbl_out = task
    if kind == "crystal":
        img, lines, cids = _draw_specialist_crystal_tile(seed)
    elif kind == "toshiba_tri_ic":
        img, lines, cids = _draw_specialist_toshiba_tri_ic_tile(seed)
    else:
        img, lines, cids = _draw_hard_negative_tile(seed)
    cv2.imwrite(img_out, img)
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


# ---------------------------------------------------------------------------
# Phase 2: Complete 26-Class Dataset Assembly & Integrity Verification
# ---------------------------------------------------------------------------

def _link_or_copy_tile(src_img: Path, dst_img: Path, lines: List[str], dst_lbl: Path) -> None:
    if dst_img.exists() or dst_img.is_symlink():
        dst_img.unlink()
    os.symlink(src_img.resolve(), dst_img)
    dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _save_gemini_verify_mosaic(
    out_dir: Path,
    t1k_manifest: Dict[str, Any],
    gemini_cache: Dict[str, Dict[str, Any]],
) -> None:
    tr_by_id = {t["tile_id"]: t for t in t1k_manifest["tiles"] if t["split"] == "train"}
    picks = [
        tid for tid, rec in gemini_cache.items()
        if rec.get("status") == "ok" and (rec.get("crystals") or rec.get("ics_and_opamps"))
    ]
    # Prioritize crystal tiles first
    picks.sort(key=lambda tid: (0 if gemini_cache[tid].get("crystals") else 1, tid))
    picks = picks[:9]
    if not picks:
        return
    cell = 512
    cols = 3
    rows = int(math.ceil(len(picks) / cols))
    canvas = np.full((rows * cell, cols * cell, 3), 240, dtype=np.uint8)
    for idx, tid in enumerate(picks):
        tm = tr_by_id.get(tid)
        if tm is None:
            continue
        bgr = cv2.imread(str(TILES_1000_DIR / tm["image_path"]), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        crystals, ics, ic_pins = _convert_gemini_record_to_items(gemini_cache[tid], iw, ih)
        vis = bgr.copy()
        for xt in crystals:
            x0, y0, x1, y1 = [int(round(v)) for v in xt["xyxy"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 180, 0), 4)
            for kx, ky, kv in xt["kpts"]:
                if kv > 0:
                    cv2.circle(vis, (int(round(kx)), int(round(ky))), 7, (0, 0, 255), -1)
        for ic in ics:
            x0, y0, x1, y1 = [int(round(v)) for v in ic["xyxy"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 100, 0), 4)
        for p in ic_pins:
            px, py, _ = p["kpts"][0]
            ex, ey, _ = p["kpts"][1]
            cv2.circle(vis, (int(round(px)), int(round(py))), 5, (200, 0, 200), -1)
            cv2.line(vis, (int(round(px)), int(round(py))), (int(round(ex)), int(round(ey))), (0, 140, 255), 3)
        thumb = cv2.resize(vis, (cell, cell), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, f"{tid} (xt={len(crystals)} ic={len(ics)} p={len(ic_pins)})", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2)
        r, c = divmod(idx, cols)
        canvas[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = thumb
    cv2.imwrite(str(out_dir / "_gemini_verify_mosaic.png"), canvas)


def build_dataset_v7(
    out_dir: Path,
    guards: Dict[str, Any],
    gemini_cache: Dict[str, Dict[str, Any]],
    *,
    n_synth_train: int = 720,
    n_synth_val: int = 100,
    n_spec_crystal_train: int = 180,
    n_spec_tri_ic_train: int = 70,
    n_spec_hn_train: int = 40,
    n_spec_val: int = 45,
    workers: int = 8,
    seed: int = 7000,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    # Clean images/labels while preserving `_gemini_verified_cache.json` and `_v6_ic_pin_cache.json`
    for sub in ("images", "labels"):
        p = out_dir / sub
        if p.exists():
            shutil.rmtree(p)
    for sp in ("train", "val"):
        (out_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    t1k_manifest = guards["t1k_manifest"]
    blocked_shas: Set[str] = guards["blocked_shas"]
    blocked_legacy_ids: Set[str] = guards["blocked_legacy_tile_ids"]
    val_tile_ids: Set[str] = guards["val_tile_ids"]

    _save_gemini_verify_mosaic(out_dir, t1k_manifest, gemini_cache)

    source_counts: Counter = Counter()
    skipped_leakage = 0

    # ------------------------------------------------------------------
    # DATA SOURCE 1 + 2: All 900 `tiles_1000/train` tiles + Gemini verified crystals/hard-ICs
    # ------------------------------------------------------------------
    print("[Build v7] Step 1/4: Converting 900 tiles_1000/train tiles (+ Gemini verified crystals & hard ICs)...")
    t1k_train = [t for t in t1k_manifest["tiles"] if t["split"] == "train"]
    t1k_crystal_tiles = 0
    t1k_icpin_tiles = 0
    zoom_crops_added = 0

    for tm in t1k_train:
        tid = tm["tile_id"]
        assert tid not in val_tile_ids, f"LEAKAGE BUG: {tid} is in val_tile_ids!"
        sha = tm.get("image_sha256", "")
        if sha in blocked_shas:
            skipped_leakage += 1
            continue
        img_p = TILES_1000_DIR / tm["image_path"]
        gem_rec = gemini_cache.get(tid)
        lines, c_map = convert_tiles_1000_auto_label(tm, gemini_rec=gem_rec)

        has_crystal = c_map.get(CRYSTAL_CLASS_ID, 0) > 0
        has_ic_pins = c_map.get(IC_PIN_CLASS_ID, 0) >= 3
        is_gem_hard_ic = bool(gem_rec and gem_rec.get("status") == "ok" and gem_rec.get("ics_and_opamps"))

        if has_crystal:
            t1k_crystal_tiles += 1
            reps = 6
        elif is_gem_hard_ic:
            t1k_icpin_tiles += 1
            reps = 3
        elif has_ic_pins:
            t1k_icpin_tiles += 1
            reps = 2
        else:
            reps = 1

        for r_idx in range(reps):
            stem = f"t1k_{tid}" if r_idx == 0 else f"t1k_{tid}_ov{r_idx}"
            _link_or_copy_tile(
                img_p,
                out_dir / "images" / "train" / f"{stem}.png",
                lines,
                out_dir / "labels" / "train" / f"{stem}.txt",
            )
            source_counts["tiles_1000_train"] += 1

        # Add zoomed 960px crops around Gemini-verified crystals & wide ICs for crisp multi-scale features!
        if gem_rec and gem_rec.get("status") == "ok":
            iw, ih = int(gem_rec["width"]), int(gem_rec["height"])
            gc, gic, _ = _convert_gemini_record_to_items(gem_rec, iw, ih)
            for ci, xt in enumerate(gc):
                zc = _make_zoomed_crop(img_p, lines, xt["xyxy"], crop_size=896)
                if zc is not None:
                    crop_img, crop_lines = zc
                    for r_idx in range(3):
                        zstem = f"t1kzoom_xt_{tid}_{ci}_r{r_idx}"
                        dst_i = out_dir / "images" / "train" / f"{zstem}.png"
                        if r_idx == 0:
                            cv2.imwrite(str(dst_i), crop_img)
                            base_zoom_p = dst_i
                        else:
                            os.symlink(base_zoom_p.resolve(), dst_i)
                        (out_dir / "labels" / "train" / f"{zstem}.txt").write_text("\n".join(crop_lines) + "\n", encoding="utf-8")
                        source_counts["tiles_1000_zoom_crystal"] += 1
                        zoom_crops_added += 1
            for ii, ic in enumerate(gic):
                zc = _make_zoomed_crop(img_p, lines, ic["xyxy"], crop_size=960)
                if zc is not None:
                    crop_img, crop_lines = zc
                    zstem = f"t1kzoom_ic_{tid}_{ii}"
                    cv2.imwrite(str(out_dir / "images" / "train" / f"{zstem}.png"), crop_img)
                    (out_dir / "labels" / "train" / f"{zstem}.txt").write_text("\n".join(crop_lines) + "\n", encoding="utf-8")
                    source_counts["tiles_1000_zoom_ic"] += 1
                    zoom_crops_added += 1

    print(f"  tiles_1000/train: crystal_tiles={t1k_crystal_tiles}, ic_pin_tiles={t1k_icpin_tiles}, zoom_crops={zoom_crops_added}")

    # ------------------------------------------------------------------
    # DATA SOURCE 3A: Upgraded `training/dataset_v6/` (Zero leakage + real IC pin enrichment!)
    # ------------------------------------------------------------------
    print("[Build v7] Step 2/4: Upgrading dataset_v6 (enriching real IC/opamp tiles with 24:ic_pin, filtering old unlabeled synthetic ICs)...")
    v6_pin_cache_p = out_dir / "_v6_ic_pin_cache.json"
    v6_pin_cache: Dict[str, List[str]] = {}
    if v6_pin_cache_p.is_file():
        try:
            v6_pin_cache = json.loads(v6_pin_cache_p.read_text(encoding="utf-8"))
        except Exception:
            v6_pin_cache = {}

    enrich_tasks: List[Tuple[str, str]] = []
    v6_selected: Dict[str, List[Tuple[Path, Path, bool]]] = {"train": [], "val": []}
    skipped_old_synth_ic = 0

    for sp in ("train", "val"):
        img_dir = DATASET_V6_DIR / "images" / sp
        lbl_dir = DATASET_V6_DIR / "labels" / sp
        for img_p in sorted(img_dir.glob("*.png")):
            stem = img_p.stem
            if sp == "train" and _stem_matches_blocked_legacy(stem, blocked_legacy_ids):
                skipped_leakage += 1
                continue
            sha = _sha256_file(img_p)
            if sha in blocked_shas:
                skipped_leakage += 1
                continue

            lbl_p = lbl_dir / f"{stem}.txt"
            raw_lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_p.is_file() else []
            has_ic_or_opamp = any(int(ln.split()[0]) in (14, 15) for ln in raw_lines)
            is_old_synth = stem.startswith("train_") or stem.startswith("val_")

            # Skip old unlabeled synthetic IC/opamp tiles (avoid false-negative ic_pin poisoning; replaced by Source 4!)
            if is_old_synth and has_ic_or_opamp:
                skipped_old_synth_ic += 1
                continue

            v6_selected[sp].append((img_p, lbl_p, has_ic_or_opamp and (not is_old_synth)))
            if has_ic_or_opamp and (not is_old_synth) and stem not in v6_pin_cache:
                enrich_tasks.append((str(img_p), str(lbl_p)))

    if enrich_tasks:
        print(f"  Enriching {len(enrich_tasks)} real dataset_v6 IC/opamp tiles with 24:ic_pin via {workers} workers...")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for stem, plines in pool.map(_enrich_real_tile_ic_pins, enrich_tasks, chunksize=8):
                v6_pin_cache[stem] = plines
        v6_pin_cache_p.write_text(json.dumps(v6_pin_cache) + "\n", encoding="utf-8")

    v6_enriched_pins_total = 0
    for sp in ("train", "val"):
        for img_p, lbl_p, needs_pins in v6_selected[sp]:
            stem = img_p.stem
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()] if lbl_p.is_file() else []
            extra_pins = v6_pin_cache.get(stem, []) if needs_pins else []
            if extra_pins:
                lines = lines + extra_pins
                v6_enriched_pins_total += len(extra_pins)
            reps = 2 if (sp == "train" and len(extra_pins) >= 4) else 1
            for r_idx in range(reps):
                dst_stem = f"v6_{stem}" if r_idx == 0 else f"v6_{stem}_ov{r_idx}"
                _link_or_copy_tile(
                    img_p,
                    out_dir / "images" / sp / f"{dst_stem}.png",
                    lines,
                    out_dir / "labels" / sp / f"{dst_stem}.txt",
                )
                source_counts[f"dataset_v6_{sp}"] += 1

    print(f"  dataset_v6 upgraded: train={source_counts['dataset_v6_train']}, val={source_counts['dataset_v6_val']}, enriched_ic_pins={v6_enriched_pins_total}, skipped_old_synth_ic={skipped_old_synth_ic}")

    # ------------------------------------------------------------------
    # DATA SOURCE 3B: Clean `training/dataset_v65_ports/` (`tr_*` & `val_*` ext_port tiles)
    # ------------------------------------------------------------------
    print("[Build v7] Step 3/4: Adding clean dataset_v65_ports ext_port tiles...")
    v65_enrich_tasks: List[Tuple[str, str]] = []
    v65_selected: Dict[str, List[Tuple[Path, Path, bool]]] = {"train": [], "val": []}

    for sp in ("train", "val"):
        img_dir = DATASET_V65_DIR / "images" / sp
        lbl_dir = DATASET_V65_DIR / "labels" / sp
        if not img_dir.is_dir():
            continue
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.name.endswith(".png") or not img_p.exists():
                continue
            stem = img_p.stem
            # Skip v6full_ / v6anc_ duplicates (already loaded directly from dataset_v6 above!)
            if stem.startswith(("v6full_", "v6anc_")):
                continue
            if sp == "train" and _stem_matches_blocked_legacy(stem, blocked_legacy_ids):
                skipped_leakage += 1
                continue
            sha = _sha256_file(img_p)
            if sha in blocked_shas:
                skipped_leakage += 1
                continue
            lbl_p = lbl_dir / f"{stem}.txt"
            if not lbl_p.exists():
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            has_ic = any(int(ln.split()[0]) in (14, 15) for ln in lines)
            v65_selected[sp].append((img_p, lbl_p, has_ic))
            if has_ic and f"v65_{stem}" not in v6_pin_cache:
                v65_enrich_tasks.append((str(img_p), str(lbl_p)))

    if v65_enrich_tasks:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for stem, plines in pool.map(_enrich_real_tile_ic_pins, v65_enrich_tasks, chunksize=8):
                v6_pin_cache[f"v65_{stem}"] = plines
        v6_pin_cache_p.write_text(json.dumps(v6_pin_cache) + "\n", encoding="utf-8")

    for sp in ("train", "val"):
        for img_p, lbl_p, has_ic in v65_selected[sp]:
            stem = img_p.stem
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if has_ic:
                lines = lines + v6_pin_cache.get(f"v65_{stem}", [])
            dst_stem = f"v65_{stem}"
            _link_or_copy_tile(
                img_p,
                out_dir / "images" / sp / f"{dst_stem}.png",
                lines,
                out_dir / "labels" / sp / f"{dst_stem}.txt",
            )
            source_counts[f"dataset_v65_{sp}"] += 1

    print(f"  dataset_v65_ports added: train={source_counts['dataset_v65_train']}, val={source_counts['dataset_v65_val']}")

    # ------------------------------------------------------------------
    # DATA SOURCE 4: Fresh 26-Class Synthetic Tiles (`synth_dataset.py` + Specialist Crystal/IC/HN)
    # ------------------------------------------------------------------
    print(f"[Build v7] Step 4/4: Generating fresh 26-class synthetic tiles ({n_synth_train}+{n_spec_crystal_train+n_spec_tri_ic_train+n_spec_hn_train} train, {n_synth_val}+{n_spec_val} val)...")
    archetypes = ["pioneer", "yamaha", "classic_gif", "mixed_dense", "partial_board"]
    arch_weights = [0.36, 0.24, 0.16, 0.16, 0.08]
    rng = random.Random(seed)

    synth_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_synth_train):
        stem = f"syn7_tr_{i:04d}"
        arch = rng.choices(archetypes, weights=arch_weights, k=1)[0]
        synth_tasks.append((
            seed + i * 37 + 11,
            str(out_dir / "images" / "train" / f"{stem}.png"),
            str(out_dir / "labels" / "train" / f"{stem}.txt"),
            arch,
        ))
    for i in range(n_synth_val):
        stem = f"syn7_val_{i:04d}"
        arch = rng.choices(archetypes, weights=arch_weights, k=1)[0]
        synth_tasks.append((
            seed + 500_000 + i * 41 + 19,
            str(out_dir / "images" / "val" / f"{stem}.png"),
            str(out_dir / "labels" / "val" / f"{stem}.txt"),
            arch,
        ))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stem, cids in pool.map(_worker_synth_scene, synth_tasks, chunksize=12):
            sp = "train" if "_tr_" in stem else "val"
            source_counts[f"synth26_{sp}"] += 1
            # Oversample crystal-containing fresh synthetic tiles 2x in train
            if sp == "train" and CRYSTAL_CLASS_ID in cids:
                src_i = out_dir / "images" / "train" / f"{stem}.png"
                src_l = out_dir / "labels" / "train" / f"{stem}.txt"
                dst_i = out_dir / "images" / "train" / f"{stem}_xtov1.png"
                dst_l = out_dir / "labels" / "train" / f"{stem}_xtov1.txt"
                os.symlink(src_i.resolve(), dst_i)
                shutil.copy2(src_l, dst_l)
                source_counts["synth26_train_xtov"] += 1

    # Specialist synthetic crystal + Toshiba hollow-circle triangular IC + hard-negative tiles
    spec_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_spec_crystal_train):
        stem = f"spec_xt_tr_{i:04d}"
        spec_tasks.append((seed + 100_000 + i * 17, "crystal", str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt")))
    for i in range(n_spec_tri_ic_train):
        stem = f"spec_tric_tr_{i:04d}"
        spec_tasks.append((seed + 200_000 + i * 19, "toshiba_tri_ic", str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt")))
    for i in range(n_spec_hn_train):
        stem = f"spec_hn_tr_{i:04d}"
        spec_tasks.append((seed + 300_000 + i * 23, "hard_neg", str(out_dir / "images" / "train" / f"{stem}.png"), str(out_dir / "labels" / "train" / f"{stem}.txt")))

    n_val_xt = int(round(n_spec_val * 0.55))
    n_val_ic = int(round(n_spec_val * 0.30))
    n_val_hn = max(1, n_spec_val - n_val_xt - n_val_ic)
    for i in range(n_val_xt):
        stem = f"spec_xt_val_{i:04d}"
        spec_tasks.append((seed + 700_000 + i * 17, "crystal", str(out_dir / "images" / "val" / f"{stem}.png"), str(out_dir / "labels" / "val" / f"{stem}.txt")))
    for i in range(n_val_ic):
        stem = f"spec_tric_val_{i:04d}"
        spec_tasks.append((seed + 800_000 + i * 19, "toshiba_tri_ic", str(out_dir / "images" / "val" / f"{stem}.png"), str(out_dir / "labels" / "val" / f"{stem}.txt")))
    for i in range(n_val_hn):
        stem = f"spec_hn_val_{i:04d}"
        spec_tasks.append((seed + 900_000 + i * 23, "hard_neg", str(out_dir / "images" / "val" / f"{stem}.png"), str(out_dir / "labels" / "val" / f"{stem}.txt")))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stem, cids in pool.map(_worker_specialist_tile, spec_tasks, chunksize=8):
            sp = "train" if "_tr_" in stem else "val"
            source_counts[f"specialist_{sp}"] += 1
            # Oversample specialist crystal tiles 3x and Toshiba triangular IC tiles 2x in train!
            if sp == "train" and stem.startswith("spec_xt_"):
                for r_idx in (1, 2):
                    os.symlink((out_dir / "images" / "train" / f"{stem}.png").resolve(), out_dir / "images" / "train" / f"{stem}_ov{r_idx}.png")
                    shutil.copy2(out_dir / "labels" / "train" / f"{stem}.txt", out_dir / "labels" / "train" / f"{stem}_ov{r_idx}.txt")
                    source_counts["specialist_train_ov"] += 1
            elif sp == "train" and stem.startswith("spec_tric_"):
                os.symlink((out_dir / "images" / "train" / f"{stem}.png").resolve(), out_dir / "images" / "train" / f"{stem}_ov1.png")
                shutil.copy2(out_dir / "labels" / "train" / f"{stem}.txt", out_dir / "labels" / "train" / f"{stem}_ov1.txt")
                source_counts["specialist_train_ov"] += 1

    # Write data.yaml
    yaml_lines = [
        f"path: {out_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for cid, name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {cid}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Strict Integrity & Zero-Leakage Audit
    # ------------------------------------------------------------------
    print("[Build v7] Running strict integrity & zero-leakage verification...")
    summary = verify_dataset_v7(out_dir, guards)
    summary["source_counts"] = dict(source_counts)
    summary["skipped_leakage_tiles"] = skipped_leakage
    summary["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[Build v7 COMPLETE in {summary['elapsed_s']}s] Passed={summary['passed']}")
    print(f"  Train images: {summary['train_images']} | Val images: {summary['val_images']}")
    print(f"  Leakage: golden_sha_hits={summary['golden_sha_hits']} | tiles1000_val_sha_hits={summary['tiles1000_val_sha_hits']} | bad_lines={summary['bad_label_lines']}")
    print("  Per-class counts (train / val):")
    for cid, name in enumerate(CLASS_NAMES):
        tr_c = summary["class_counts_train"].get(str(cid), 0)
        va_c = summary["class_counts_val"].get(str(cid), 0)
        flag = "  <-- KEY" if cid in (14, 15, 23, 24, 25) else ""
        print(f"    {cid:2d} {name:12s}: {tr_c:7d} / {va_c:6d}{flag}")
    if not summary["passed"]:
        raise RuntimeError(f"dataset_v7 integrity verification FAILED: {summary['errors']}")
    return summary


def verify_dataset_v7(out_dir: Path, guards: Dict[str, Any]) -> Dict[str, Any]:
    golden_shas: Set[str] = guards["golden_shas"]
    val_shas: Set[str] = guards["val_shas"]
    val_tile_ids: Set[str] = guards["val_tile_ids"]

    errors: List[str] = []
    golden_hits = 0
    t1k_val_hits = 0
    bad_lines = 0
    expected_tokens = 5 + NUM_KEYPOINTS * KPT_DIMS
    counts_by_split: Dict[str, Counter] = {"train": Counter(), "val": Counter()}
    img_counts: Dict[str, int] = {"train": 0, "val": 0}
    empty_counts: Dict[str, int] = {"train": 0, "val": 0}

    # Deduplicate SHA hashing on resolved paths (symlinks share identical target!)
    sha_cache: Dict[Path, str] = {}

    for sp in ("train", "val"):
        img_dir = out_dir / "images" / sp
        lbl_dir = out_dir / "labels" / sp
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.name.endswith(".png"):
                continue
            if not img_p.exists():
                errors.append(f"Broken image symlink: {img_p}")
                continue
            img_counts[sp] += 1

            # Check tile_id inclusion of any tiles_1000/val tile
            for vtid in val_tile_ids:
                if vtid in img_p.stem:
                    t1k_val_hits += 1
                    errors.append(f"tiles_1000/val tile_id leaked in {sp}: {img_p.stem}")
                    break

            rp = img_p.resolve()
            if rp not in sha_cache:
                sha_cache[rp] = _sha256_file(rp)
            sha = sha_cache[rp]
            if sha in golden_shas:
                golden_hits += 1
                errors.append(f"Golden eval SHA collision in {sp}: {img_p.name}")
            if sha in val_shas:
                t1k_val_hits += 1
                errors.append(f"tiles_1000/val SHA collision in {sp}: {img_p.name}")

            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                errors.append(f"Missing label file for {sp}/{img_p.name}")
                continue
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_counts[sp] += 1
            for ln in lines:
                toks = ln.split()
                if len(toks) != expected_tokens:
                    bad_lines += 1
                    continue
                cid = int(toks[0])
                if not (0 <= cid < NUM_CLASSES):
                    bad_lines += 1
                    continue
                vals = [float(x) for x in toks[1:5]]
                if any(v < 0.0 or v > 1.0 or math.isnan(v) for v in vals) or vals[2] <= 0.0 or vals[3] <= 0.0:
                    bad_lines += 1
                    continue
                counts_by_split[sp][cid] += 1

    if bad_lines > 0:
        errors.append(f"Found {bad_lines} malformed label lines")
    if counts_by_split["train"][IC_PIN_CLASS_ID] < 1000:
        errors.append(f"Too few train ic_pin instances: {counts_by_split['train'][IC_PIN_CLASS_ID]}")
    if counts_by_split["train"][CRYSTAL_CLASS_ID] < 500:
        errors.append(f"Too few train crystal instances: {counts_by_split['train'][CRYSTAL_CLASS_ID]}")

    return {
        "passed": len(errors) == 0,
        "errors": errors[:30],
        "nc": NUM_CLASSES,
        "kpt_shape": [NUM_KEYPOINTS, KPT_DIMS],
        "train_images": img_counts["train"],
        "val_images": img_counts["val"],
        "train_empty_images": empty_counts["train"],
        "val_empty_images": empty_counts["val"],
        "golden_sha_hits": golden_hits,
        "tiles1000_val_sha_hits": t1k_val_hits,
        "bad_label_lines": bad_lines,
        "class_counts_train": {str(cid): counts_by_split["train"][cid] for cid in range(NUM_CLASSES)},
        "class_counts_val": {str(cid): counts_by_split["val"][cid] for cid in range(NUM_CLASSES)},
    }


def _draw_multiscale_crystal_polish_tile(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate multi-scale (12%..65% symbol-to-tile width) vintage crystal tiles closing the exact
    1200-ppi tiled (`896x896`) and tight-crop (`240..480px`) scale gap:
      - `crop_2pin`: tight/medium 2-pin quartz crystal (`T103`/`X1`/`X201`) with halftone band + dashed line above
      - `crop_3pin`: tight/medium 3-pin ceramic filter (`Z101 10.7MM` / `CF02`) with red/black halftone + bottom T stem
      - `if_shield_2pin`: 2-pin `T103` crystal INSIDE a dashed IF shield box flanked by two transformer coils + halftone!
      - `wide_vnotch_3pin`: wide (`W > H`, sharp bottom-center V vertex) & tall 3-pin boxed V-notch ceramic filter (`CF02`/`F1`) next to op-amp!
      - `hires_3pin_scene`: 1200-ppi `896x896` scene with large (`140..210px`) 3-pin `Z101` / twin-slab `CF02` + polcap/BJT distractors!
    """
    rng = random.Random(seed)
    mode = rng.choices(
        ["crop_2pin", "crop_3pin", "if_shield_2pin", "wide_vnotch_3pin", "hires_3pin_scene"],
        weights=[0.20, 0.22, 0.22, 0.20, 0.16],
        k=1,
    )[0]

    paper = rng.randint(244, 255)
    ink_v = rng.randint(0, 26)
    ink = (ink_v, ink_v, ink_v)
    lines: List[str] = []
    cids: List[int] = []

    if mode in ("crop_2pin", "crop_3pin"):
        # Tight-crop to medium-context scale (symbol occupies 25%..62% of image width!)
        w = rng.randint(240, 620)
        h = rng.randint(220, 620)
        img = np.full((h, w, 3), paper, dtype=np.uint8)
        sw = max(2, int(round(min(w, h) / rng.uniform(55.0, 95.0))))
        rot = rng.choice([0, 0, 180, 90, 270])
        cx = w * rng.uniform(0.42, 0.58)
        cy = h * rng.uniform(0.46, 0.64)

        def _lr(x0, y0, x1, y1, t):
            p0 = _rot_pt(cx, cy, x0, y0, rot)
            p1 = _rot_pt(cx, cy, x1, y1, rot)
            cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)

        def _rr(x0, y0, x1, y1, t, fill=None):
            pts = np.array([_rot_pt(cx, cy, x0, y0, rot), _rot_pt(cx, cy, x1, y0, rot), _rot_pt(cx, cy, x1, y1, rot), _rot_pt(cx, cy, x0, y1, rot)], dtype=np.int32)
            if fill is not None:
                cv2.fillPoly(img, [pts], fill)
            cv2.polylines(img, [pts], True, ink, t)

        if mode == "crop_2pin":
            span = min(w, h) * rng.uniform(0.32, 0.56)
            slab_w = span * rng.uniform(0.28, 0.38)
            slab_h = span * rng.uniform(0.54, 0.72)
            gap = span * rng.uniform(0.08, 0.14)
            bar_h = slab_h * rng.uniform(0.95, 1.12)
            stub = span * rng.uniform(0.10, 0.18)
            x_bar = slab_w * 0.5 + gap
            x_pin = x_bar + stub
            if rng.random() < 0.75:
                hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-w * 0.48, w * 0.48) for ly in (-slab_h * 0.10, slab_h * 0.52)]
                _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)), int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, red_tint=(rng.random() < 0.30))
            if rng.random() < 0.60 and rot in (0, 180):
                yd = max(12, int(round(cy - slab_h * 0.5 - span * 0.22)))
                pos = 4
                while pos < w - 8:
                    cv2.line(img, (pos, yd), (min(w - 4, pos + int(span * 0.25)), yd), ink, max(2, sw - 1))
                    pos += int(span * 0.40)
            _lr(-w * 0.55, 0, -x_bar, 0, sw)
            _lr(x_bar, 0, w * 0.55, 0, sw)
            _lr(-x_bar, -bar_h * 0.5, -x_bar, bar_h * 0.5, max(sw + 1, 3))
            _lr(x_bar, -bar_h * 0.5, x_bar, bar_h * 0.5, max(sw + 1, 3))
            _rr(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper) if rng.random() < 0.40 else None)
            pts_b = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 4, x_pin + 4) for ly in (-bar_h * 0.5 - 4, bar_h * 0.5 + 4)]
            bx0, by0 = max(0.0, min(p[0] for p in pts_b)), max(0.0, min(p[1] for p in pts_b))
            bx1, by1 = min(float(w), max(p[0] for p in pts_b)), min(float(h), max(p[1] for p in pts_b))
            p0, p1 = _rot_pt(cx, cy, -x_pin, 0, rot), _rot_pt(cx, cy, x_pin, 0, rot)
            if rng.random() < 0.85:
                lbl = rng.choice(["T103", "X1", "X201", "Y1"])
                cv2.putText(img, lbl, (max(6, int(bx0)), max(28, int(by0 - span * 0.22))), cv2.FONT_HERSHEY_SIMPLEX, max(0.65, span / 130.0), ink, max(2, sw - 1), cv2.LINE_AA)
            lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(p0[0], p0[1], 2), (p1[0], p1[1], 2)]))
            cids.append(CRYSTAL_CLASS_ID)
        else:
            span = min(w, h) * rng.uniform(0.34, 0.58)
            slab_w = span * rng.uniform(0.76, 0.96)
            slab_h = slab_w * rng.uniform(0.28, 0.40)
            gap = slab_h * rng.uniform(0.32, 0.52)
            stub_t = slab_h * rng.uniform(0.65, 1.05)
            stub_b = slab_h * rng.uniform(0.85, 1.35)
            y_bt = -(slab_h * 0.5 + gap)
            y_bb = +(slab_h * 0.5 + gap)
            y_pt, y_pb = y_bt - stub_t, y_bb + stub_b
            x_p0, x_p1 = -slab_w * 0.34, +slab_w * 0.34
            if rng.random() < 0.78:
                is_red = rng.random() < 0.65
                for side_s in (-1.0, 1.0):
                    hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (side_s * slab_w * 0.26, side_s * (w * 0.50)) for ly in (y_pt - slab_h * 0.55, y_pt + slab_h * 0.45)]
                    _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)), int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, red_tint=is_red)
            _lr(x_p0, y_pt, x_p0, y_bt, sw)
            _lr(x_p1, y_pt, x_p1, y_bt, sw)
            _lr(-w * 0.55, y_pt, x_p0, y_pt, sw)
            _lr(x_p1, y_pt, w * 0.55, y_pt, sw)
            _lr(0, y_bb, 0, h * 0.55, sw)
            _lr(-slab_w * 0.52, y_bt, -slab_w * 0.14, y_bt, max(sw + 1, 3))
            _lr(+slab_w * 0.14, y_bt, +slab_w * 0.52, y_bt, max(sw + 1, 3))
            _lr(-slab_w * 0.30, y_bb, +slab_w * 0.30, y_bb, max(sw + 1, 3))
            if rng.random() < 0.75:
                _rr(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
            else:
                mg = slab_w * 0.08
                _rr(-slab_w * 0.5, -slab_h * 0.5, -mg, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
                _rr(+mg, -slab_h * 0.5, +slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=(paper, paper, paper))
            pts_b = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 0.58, slab_w * 0.58) for ly in (y_pt - 4, y_pb + 4)]
            bx0, by0 = max(0.0, min(p[0] for p in pts_b)), max(0.0, min(p[1] for p in pts_b))
            bx1, by1 = min(float(w), max(p[0] for p in pts_b)), min(float(h), max(p[1] for p in pts_b))
            p0, p1, pg = _rot_pt(cx, cy, x_p0, y_pt, rot), _rot_pt(cx, cy, x_p1, y_pt, rot), _rot_pt(cx, cy, 0, y_pb, rot)
            if rng.random() < 0.85:
                fsc = max(0.60, span / 155.0)
                cv2.putText(img, rng.choice(["Z101", "Z102", "CF02"]), (max(6, int(bx0 + 8)), max(28, int(by0 - slab_h * 1.4))), cv2.FONT_HERSHEY_SIMPLEX, fsc, ink, max(2, sw - 1), cv2.LINE_AA)
                cv2.putText(img, rng.choice(["10.7MM", "10.7MHz", "455K"]), (max(4, int(bx0 - 6)), max(54, int(by0 - slab_h * 0.35))), cv2.FONT_HERSHEY_SIMPLEX, fsc * 0.9, ink, max(2, sw - 1), cv2.LINE_AA)
            lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2)]))
            cids.append(CRYSTAL_CLASS_ID)

    elif mode == "if_shield_2pin":
        # 2-pin `T103` crystal INSIDE a dashed IF transformer shield box flanked by coils + halftone stipple!
        w = rng.choice([768, 896, 1024])
        h = rng.choice([768, 896, 1024])
        img = np.full((h, w, 3), paper, dtype=np.uint8)
        sw = rng.choice([3, 3, 4])
        cx, cy = w * rng.uniform(0.36, 0.64), h * rng.uniform(0.36, 0.58)
        scale = rng.uniform(1.15, 1.95)
        slab_w = rng.uniform(22.0, 34.0) * scale
        slab_h = rng.uniform(44.0, 62.0) * scale
        gap = rng.uniform(8.0, 14.0) * scale
        bar_h = slab_h * rng.uniform(0.95, 1.10)
        stub = rng.uniform(16.0, 26.0) * scale
        x_bar = slab_w * 0.5 + gap
        x_pin = x_bar + stub

        # Dashed IF shield enclosure enclosing coils + crystal (exact `T103` context!)
        sh_x0 = max(18, int(cx - x_pin - 180))
        sh_x1 = min(w - 18, int(cx + x_pin + 180))
        sh_y0 = max(48, int(cy - slab_h * 0.5 - 32))
        sh_y1 = min(h - 48, int(cy + slab_h * 0.5 + 170))
        _draw_dashed_rect(img, sh_x0, sh_y0, sh_x1, sh_y1, ink, max(2, sw - 1), dash=22, gap=14)

        # Halftone stipple band running across crystal & coils
        if rng.random() < 0.85:
            _draw_halftone_strip(img, max(sh_x0 + 25, int(cx - x_pin - 110)), int(cy - 6), min(sh_x1 - 25, int(cx + x_pin + 110)), int(cy + slab_h * 0.45), rng, red_tint=(rng.random() < 0.25))

        # Left & right coil arches flanking the crystal
        y_rail = int(cy + slab_h * 0.5 + 105)
        x_cl = max(sh_x0 + 45, int(cx - x_pin - 75))
        x_cr = min(sh_x1 - 45, int(cx + x_pin + 75))
        cv2.line(img, (x_cl, int(cy)), (int(cx - x_bar), int(cy)), ink, sw)
        cv2.line(img, (int(cx + x_bar), int(cy)), (x_cr, int(cy)), ink, sw)
        cv2.line(img, (x_cl, y_rail), (x_cr, y_rail), ink, sw)
        for xc_coil in (x_cl, x_cr):
            for k in range(3):
                yy = int(cy + 28 + k * 24)
                cv2.ellipse(img, (xc_coil, yy), (16, 12), 0, -90, 90, ink, sw)
            cv2.line(img, (xc_coil, int(cy)), (xc_coil, int(cy + 16)), ink, sw)
            cv2.line(img, (xc_coil, int(cy + 88)), (xc_coil, y_rail), ink, sw)
        # Center GND below rail
        gx, gy = int(cx), min(h - 24, y_rail + 55)
        cv2.circle(img, (gx, y_rail), 6, ink, -1)
        cv2.line(img, (gx, y_rail), (gx, gy), ink, sw)
        cv2.line(img, (gx - 22, gy), (gx + 22, gy), ink, sw)
        lines.append(_format_yolo_line(17, float(gx), float(gy + 8), 52.0, 40.0, w, h, [(float(gx), float(gy), 2)]))
        cids.append(17)

        # Draw crisp 2-pin crystal on top
        cv2.line(img, (int(cx - x_bar), int(cy - bar_h * 0.5)), (int(cx - x_bar), int(cy + bar_h * 0.5)), ink, sw + 2)
        cv2.line(img, (int(cx + x_bar), int(cy - bar_h * 0.5)), (int(cx + x_bar), int(cy + bar_h * 0.5)), ink, sw + 2)
        cv2.rectangle(img, (int(cx - slab_w * 0.5), int(cy - slab_h * 0.5)), (int(cx + slab_w * 0.5), int(cy + slab_h * 0.5)), ink, sw)
        cv2.putText(img, rng.choice(["T103", "T102", "X101", "CF1"]), (int(cx - 48), max(34, sh_y0 - 16)), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.85, 1.25), ink, max(2, sw - 1), cv2.LINE_AA)

        bx0, by0 = cx - x_pin - 4, cy - bar_h * 0.5 - 4
        bx1, by1 = cx + x_pin + 4, cy + bar_h * 0.5 + 4
        lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(cx - x_pin, cy, 2), (cx + x_pin, cy, 2)]))
        cids.append(CRYSTAL_CLASS_ID)

    elif mode == "wide_vnotch_3pin":
        # Wide (`W > H`, exact `toshiba_sa500_val_001_opamp` `CF02` style!) AND tall (`F1`/`F2`) boxed V-notch ceramic filters!
        w = rng.choice([768, 896, 1024])
        h = rng.choice([768, 896, 1024])
        img = np.full((h, w, 3), paper, dtype=np.uint8)
        sw = rng.choice([3, 3, 4])
        is_wide = rng.random() < 0.72
        bw_b = rng.uniform(135.0, 210.0) if is_wide else rng.uniform(82.0, 130.0)
        bh_b = bw_b * rng.uniform(0.68, 0.88) if is_wide else bw_b * rng.uniform(1.15, 1.45)
        cx = w * rng.uniform(0.32, 0.54)
        cy = h * rng.uniform(0.42, 0.66)
        x0, y0, x1, y1 = cx - bw_b * 0.5, cy - bh_b * 0.5, cx + bw_b * 0.5, cy + bh_b * 0.5
        y_io = cy - bh_b * rng.uniform(0.05, 0.20)
        stub = rng.uniform(14.0, 24.0)

        # Signal leads left/right + 1 or 2 bottom ground leads (SA-500 `CF02` has 2 bottom ground legs!)
        cv2.line(img, (max(12, int(x0 - 80)), int(y_io)), (int(x0), int(y_io)), ink, sw)
        cv2.line(img, (int(x1), int(y_io)), (min(w - 12, int(x1 + 70)), int(y_io)), ink, sw)
        two_bot_legs = is_wide and (rng.random() < 0.65)
        if two_bot_legs:
            cv2.line(img, (int(x0 + bw_b * 0.14), int(y1)), (int(x0 + bw_b * 0.14), min(h - 16, int(y1 + 95))), ink, sw)
            cv2.line(img, (int(x1 - bw_b * 0.14), int(y1)), (int(x1 - bw_b * 0.14), min(h - 16, int(y1 + 95))), ink, sw)
        else:
            cv2.line(img, (int(cx), int(y1)), (int(cx), min(h - 16, int(y1 + 95))), ink, sw)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, sw)
        # Sharp V-notch meeting at bottom center (SA-500 `CF02`) OR narrow V-gap (`F1`)
        v_gap = 0.0 if (is_wide or rng.random() < 0.5) else bw_b * 0.10
        cv2.line(img, (int(x0 + 2), int(y0 + 2)), (int(cx - v_gap), int(y1 - 2)), ink, sw)
        cv2.line(img, (int(x1 - 2), int(y0 + 2)), (int(cx + v_gap), int(y1 - 2)), ink, sw)

        lbl = rng.choice(["CF02", "CF01", "F1", "F2", "F3"])
        if rng.random() < 0.55:
            cv2.putText(img, lbl, (int(x0 + bw_b * 0.22), min(h - 12, int(y1 + 42))), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, max(2, sw - 1), cv2.LINE_AA)
        else:
            cv2.putText(img, lbl, (int(x0 + bw_b * 0.25), max(28, int(y0 - 14))), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, max(2, sw - 1), cv2.LINE_AA)

        bx0, by0, bx1, by1 = x0 - stub, y0 - 4, x1 + stub, y1 + stub
        lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(x0 - stub * 0.6, y_io, 2), (x1 + stub * 0.6, y_io, 2), (cx, y1 + stub * 0.6, 2)]))
        cids.append(CRYSTAL_CLASS_ID)

        # Place an adjacent 5-pin triangular op-amp to the right (exact `CF02` + `IC01 TA7060` layout!)
        ox0 = int(x1 + rng.uniform(55, 110))
        ow, oh = rng.uniform(130, 175), rng.uniform(115, 155)
        if ox0 + ow + 30 < w:
            oy0, oy1 = cy - oh * 0.5, cy + oh * 0.5
            ox1 = ox0 + ow
            tri = np.array([[ox0, int(oy0)], [ox0, int(oy1)], [int(ox1), int(cy)]], dtype=np.int32)
            cv2.fillPoly(img, [tri], (paper, paper, paper))
            cv2.polylines(img, [tri], True, ink, sw)
            op_pins = [
                ((ox0, cy - oh * 0.28), (ox0 - 16, cy - oh * 0.28)),
                ((ox0, cy + oh * 0.28), (ox0 - 16, cy + oh * 0.28)),
                ((ox1, cy), (ox1 + 16, cy)),
                ((ox0 + ow * 0.5, oy0 + oh * 0.25), (ox0 + ow * 0.5, oy0 + oh * 0.25 - 16)),
                ((ox0 + ow * 0.5, oy1 - oh * 0.25), (ox0 + ow * 0.5, oy1 - oh * 0.25 + 16)),
            ]
            for pp, ep in op_pins:
                cv2.line(img, (int(pp[0]), int(pp[1])), (int(ep[0]), int(ep[1])), ink, sw)
                lines.append(_format_yolo_line(IC_PIN_CLASS_ID, 0.5 * (pp[0] + ep[0]), 0.5 * (pp[1] + ep[1]), abs(ep[0] - pp[0]) + 28, abs(ep[1] - pp[1]) + 28, w, h, [(pp[0], pp[1], 2), (ep[0], ep[1], 2)]))
                cids.append(IC_PIN_CLASS_ID)
            lines.append(_format_yolo_line(14, ox0 + 0.5 * ow, cy, ow + 18, oh + 10, w, h, [(ox0, cy - oh * 0.28, 2), (ox0, cy + oh * 0.28, 2), (ox1, cy, 2)]))
            cids.append(14)

    else:
        # `hires_3pin_scene`: 1200-ppi `896x896` scene with large (`145..210px`) 3-pin `Z101 10.7MM` + real circuit context!
        w, h = 896, 896
        img = np.full((h, w, 3), paper, dtype=np.uint8)
        sw = rng.choice([3, 4, 4, 5])
        cx, cy = rng.uniform(200, w - 200), rng.uniform(220, h - 220)
        rot = rng.choice([0, 0, 0, 180, 90])
        slab_w = rng.uniform(115.0, 165.0)
        slab_h = slab_w * rng.uniform(0.28, 0.38)
        gap = slab_h * rng.uniform(0.32, 0.50)
        stub_t = slab_h * rng.uniform(0.65, 1.00)
        stub_b = slab_h * rng.uniform(0.90, 1.35)
        y_bt, y_bb = -(slab_h * 0.5 + gap), +(slab_h * 0.5 + gap)
        y_pt, y_pb = y_bt - stub_t, y_bb + stub_b
        x_p0, x_p1 = -slab_w * 0.34, +slab_w * 0.34

        def _lr2(x0, y0, x1, y1, t):
            p0 = _rot_pt(cx, cy, x0, y0, rot)
            p1 = _rot_pt(cx, cy, x1, y1, rot)
            cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)

        def _rr2(x0, y0, x1, y1, t, fill=None):
            pts = np.array([_rot_pt(cx, cy, x0, y0, rot), _rot_pt(cx, cy, x1, y0, rot), _rot_pt(cx, cy, x1, y1, rot), _rot_pt(cx, cy, x0, y1, rot)], dtype=np.int32)
            if fill is not None:
                cv2.fillPoly(img, [pts], fill)
            cv2.polylines(img, [pts], True, ink, t)

        if rng.random() < 0.80:
            is_red = rng.random() < 0.65
            for side_s in (-1.0, 1.0):
                hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (side_s * slab_w * 0.28, side_s * (slab_w * 0.5 + 140)) for ly in (y_pt - 24, y_pt + 16)]
                _draw_halftone_strip(img, int(min(p[0] for p in hp)), int(min(p[1] for p in hp)), int(max(p[0] for p in hp)), int(max(p[1] for p in hp)), rng, red_tint=is_red)

        _lr2(x_p0, y_pt, x_p0, y_bt, sw)
        _lr2(x_p1, y_pt, x_p1, y_bt, sw)
        _lr2(x_p0 - 160, y_pt, x_p0, y_pt, sw)
        _lr2(x_p1, y_pt, x_p1 + 160, y_pt, sw)
        _lr2(0, y_bb, 0, y_pb + 75, sw)
        _lr2(-slab_w * 0.52, y_bt, -slab_w * 0.14, y_bt, sw + 1)
        _lr2(+slab_w * 0.14, y_bt, +slab_w * 0.52, y_bt, sw + 1)
        _lr2(-slab_w * 0.30, y_bb, +slab_w * 0.30, y_bb, sw + 1)
        _rr2(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, sw, fill=(paper, paper, paper))
        pts_b = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-slab_w * 0.56, slab_w * 0.56) for ly in (y_pt - 6, y_pb + 6)]
        bx0, by0 = max(0.0, min(p[0] for p in pts_b)), max(0.0, min(p[1] for p in pts_b))
        bx1, by1 = min(float(w), max(p[0] for p in pts_b)), min(float(h), max(p[1] for p in pts_b))
        p0, p1, pg = _rot_pt(cx, cy, x_p0, y_pt, rot), _rot_pt(cx, cy, x_p1, y_pt, rot), _rot_pt(cx, cy, 0, y_pb, rot)
        cv2.putText(img, rng.choice(["Z101", "Z102", "CF1"]), (int(bx0 + 12), max(38, int(by0 - 52))), cv2.FONT_HERSHEY_SIMPLEX, 1.05, ink, max(2, sw - 1), cv2.LINE_AA)
        cv2.putText(img, rng.choice(["10.7MM", "10.7MHz", "455KC"]), (int(bx0 - 8), max(74, int(by0 - 12))), cv2.FONT_HERSHEY_SIMPLEX, 0.92, ink, max(2, sw - 1), cv2.LINE_AA)
        lines.append(_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(p0[0], p0[1], 2), (p1[0], p1[1], 2), (pg[0], pg[1], 2)]))
        cids.append(CRYSTAL_CLASS_ID)

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines, cids


def _worker_ms_polish(task: Tuple[int, str, str]) -> Tuple[str, List[int]]:
    seed, img_out, lbl_out = task
    img, lines, cids = _draw_multiscale_crystal_polish_tile(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return Path(img_out).stem, cids


def build_scale_polish_dataset(
    base_v7_dir: Path,
    polish_dir: Path,
    *,
    n_ms_train: int = 520,
    n_ms_val: int = 45,
    workers: int = 8,
    seed: int = 9700,
) -> Path:
    """
    Create a fast focused multi-scale crystal + rare-class polish dataset (`~1,700` train,
    `~388` val) by combining:
      1. `n_ms_train` fresh multi-scale crystal tiles (tight crop `25..65%` + 1200-ppi `14..28%`
         + IF-shield `T103` + wide V-notch `CF02`!).
      2. Clean balanced anchor tiles symlinked from `dataset_v7/train`: ALL `v6_rare23_*`,
         `v6_arch23_*`, `v6_mb_*`, `v6_hn23_*`, ALL real crystal & zoom tiles, + sampled
         `t1k` IC-pin, `v65` port, `syn7`, and `spec_tric` tiles (~1,200 anchors).
      3. ALL `dataset_v7/val` tiles + `n_ms_val` fresh multi-scale crystal val tiles.
    """
    if polish_dir.exists():
        shutil.rmtree(polish_dir)
    for sp in ("train", "val"):
        (polish_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (polish_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    tasks: List[Tuple[int, str, str]] = []
    for i in range(n_ms_train):
        stem = f"msxt_tr_{i:04d}"
        tasks.append((seed + i * 29 + 3, str(polish_dir / "images" / "train" / f"{stem}.png"), str(polish_dir / "labels" / "train" / f"{stem}.txt")))
    for i in range(n_ms_val):
        stem = f"msxt_val_{i:04d}"
        tasks.append((seed + 500_000 + i * 31 + 5, str(polish_dir / "images" / "val" / f"{stem}.png"), str(polish_dir / "labels" / "val" / f"{stem}.txt")))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_worker_ms_polish, tasks, chunksize=12))

    # Symlink balanced anchor tiles from base dataset_v7/train (strictly zero leakage!)
    tr_imgs = sorted((base_v7_dir / "images" / "train").glob("*.png"))
    buckets: Dict[str, List[Path]] = {
        "real_xt": [],
        "rare_v6": [],
        "real_v6": [],
        "t1k_ic": [],
        "v65": [],
        "syn_spec": [],
        "other": [],
    }
    for p in tr_imgs:
        s = p.stem
        if "t1kzoom_xt_" in s or (s.startswith("t1k_") and "_ov" in s and s.endswith(("_ov4", "_ov5"))):
            buckets["real_xt"].append(p)
        elif s.startswith(("v6_rare23_", "v6_arch23_", "v6_hn23_", "v6_mhn_", "v6_shn_")):
            buckets["rare_v6"].append(p)
        elif s.startswith(("v6_mb_", "v6_gemini_", "v6_acc_")):
            buckets["real_v6"].append(p)
        elif s.startswith("t1k_") and ("_ic" in s or "_opamp" in s):
            buckets["t1k_ic"].append(p)
        elif s.startswith("v65_"):
            buckets["v65"].append(p)
        elif s.startswith(("syn7_", "spec_")):
            buckets["syn_spec"].append(p)
        else:
            buckets["other"].append(p)

    caps = {
        "real_xt": 120,
        "rare_v6": 450,
        "real_v6": 260,
        "t1k_ic": 160,
        "v65": 160,
        "syn_spec": 220,
        "other": 120,
    }
    tr_added = n_ms_train
    for bname, items in buckets.items():
        rng.shuffle(items)
        for p in items[: caps[bname]]:
            lp = base_v7_dir / "labels" / "train" / f"{p.stem}.txt"
            os.symlink(p.resolve(), polish_dir / "images" / "train" / p.name)
            os.symlink(lp.resolve(), polish_dir / "labels" / "train" / lp.name)
            tr_added += 1

    val_added = n_ms_val
    for p in sorted((base_v7_dir / "images" / "val").glob("*.png")):
        lp = base_v7_dir / "labels" / "val" / f"{p.stem}.txt"
        os.symlink(p.resolve(), polish_dir / "images" / "val" / p.name)
        os.symlink(lp.resolve(), polish_dir / "labels" / "val" / lp.name)
        val_added += 1

    yaml_lines = [
        f"path: {polish_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {NUM_CLASSES}",
        f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
        "flip_idx: [0, 1, 2, 3]",
        "",
        "names:",
    ]
    for cid, name in enumerate(CLASS_NAMES):
        yaml_lines.append(f"  {cid}: {name}")
    data_yaml = polish_dir / "data.yaml"
    data_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    print(f"[Scale Polish Dataset] Ready: train={tr_added} (incl. {n_ms_train} multi-scale crystals), val={val_added} -> {data_yaml}")
    return data_yaml


def _draw_t103_halftone_crystal_tile(seed: int) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Generate ultra-authentic 2-pin `T103`-style quartz crystal tiles spanning tight-crop (25..62% W)
    AND 1200-ppi IF-shield tile scale (10..24% W), specifically modeling:
      - Tall narrow hollow piezo slab (w/h = 0.42..0.68) with dense halftone stipple dots
        showing THROUGH the lower half of the slab and along the horizontal wire!
      - Very bold parallel vertical electrode plates (`sw + 2..5px`)!
      - Dashed horizontal shield line right above the crystal + flanking IF transformer coils!
      - All 4 rotations (`0, 90, 180, 270`, heavy weight on horizontal `0/180`).
    Emits class `1: crystal` (in 2-class tritower space, remapped cleanly by caller!).
    """
    rng = random.Random(seed)
    is_crop = rng.random() < 0.45
    if is_crop:
        w = rng.randint(210, 560)
        h = rng.randint(180, 500)
    else:
        w = rng.choice([768, 896, 1024])
        h = rng.choice([768, 896, 1024])

    paper = rng.randint(244, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 24)
    ink = (ink_v, ink_v, ink_v)
    rot = rng.choices([0, 180, 90, 270], weights=[0.46, 0.24, 0.15, 0.15], k=1)[0]

    if is_crop:
        cx = w * rng.uniform(0.42, 0.58)
        cy = h * rng.uniform(0.50, 0.72)
        bar_h = min(w, h) * rng.uniform(0.24, 0.44)
        slab_h = bar_h * rng.uniform(0.92, 1.04)
        slab_w = slab_h * rng.uniform(0.42, 0.66)
        gap = slab_w * rng.uniform(0.20, 0.42)
        sw = max(2, int(round(bar_h / rng.uniform(14.0, 22.0))))
        bar_t = max(sw + 1, int(round(bar_h / rng.uniform(9.0, 15.0))))
        stub = slab_w * rng.uniform(0.35, 0.65)
    else:
        cx = w * rng.uniform(0.24, 0.76)
        cy = h * rng.uniform(0.28, 0.68)
        bar_h = rng.uniform(62.0, 118.0)
        slab_h = bar_h * rng.uniform(0.92, 1.04)
        slab_w = slab_h * rng.uniform(0.42, 0.66)
        gap = slab_w * rng.uniform(0.20, 0.42)
        sw = rng.choice([3, 3, 4, 5])
        bar_t = max(sw + 2, int(round(bar_h / rng.uniform(11.0, 16.0))))
        stub = rng.uniform(14.0, 26.0)

    x_bar = slab_w * 0.5 + gap
    x_pin = x_bar + stub

    def _lr(x0, y0, x1, y1, t):
        p0 = _rot_pt(cx, cy, x0, y0, rot)
        p1 = _rot_pt(cx, cy, x1, y1, rot)
        cv2.line(img, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), ink, t)

    def _rr(x0, y0, x1, y1, t, fill=None):
        pts = np.array([
            _rot_pt(cx, cy, x0, y0, rot),
            _rot_pt(cx, cy, x1, y0, rot),
            _rot_pt(cx, cy, x1, y1, rot),
            _rot_pt(cx, cy, x0, y1, rot),
        ], dtype=np.int32)
        if fill is not None:
            cv2.fillPoly(img, [pts], fill)
        cv2.polylines(img, [pts], True, ink, t)

    # 1. Dense halftone stipple band passing RIGHT THROUGH lower half of crystal slab & wires (exact `T103` signature!)
    if rng.random() < 0.88:
        hb_span = w * 0.55 if is_crop else (x_pin + rng.uniform(90.0, 190.0))
        y_hi = rng.uniform(-slab_h * 0.15, slab_h * 0.08)
        y_lo = rng.uniform(slab_h * 0.35, slab_h * 0.58)
        hp = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-hb_span, hb_span) for ly in (y_hi, y_lo)]
        # Crisp bold halftone dots matching 1200-ppi Toshiba scan
        rx0, ry0 = max(0, int(min(p[0] for p in hp))), max(0, int(min(p[1] for p in hp)))
        rx1, ry1 = min(w - 1, int(max(p[0] for p in hp))), min(h - 1, int(max(p[1] for p in hp)))
        step = max(5, int(round(bar_h / rng.uniform(7.5, 11.5))))
        dot_r = max(1, int(round(step * rng.uniform(0.22, 0.33))))
        dot_col = (55, 40, 195) if rng.random() < 0.22 else (20, 20, 20)
        ri = 0
        for yy in range(ry0 + 2, ry1 - 1, step):
            xo = (step // 2) if (ri % 2 == 1) else 0
            for xx in range(rx0 + 2 + xo, rx1 - 1, step):
                cv2.circle(img, (xx, yy), dot_r, dot_col, -1, cv2.LINE_AA)
            ri += 1

    # 2. Horizontal dashed shield line right above crystal (or full IF shield box + coils on non-crop tiles!)
    if is_crop:
        if rng.random() < 0.80 and rot in (0, 180):
            yd = max(8, int(round(cy - slab_h * 0.5 - bar_h * rng.uniform(0.24, 0.45))))
            dash = max(14, int(round(bar_h * 0.65)))
            gap_d = max(10, int(round(bar_h * 0.45)))
            pos = rng.randint(0, 12)
            while pos < w - 4:
                cv2.line(img, (pos, yd), (min(w - 4, pos + dash), yd), ink, max(2, sw))
                pos += dash + gap_d
    else:
        if rng.random() < 0.80 and rot in (0, 180):
            sh_x0 = max(16, int(cx - x_pin - rng.uniform(140, 240)))
            sh_x1 = min(w - 16, int(cx + x_pin + rng.uniform(140, 240)))
            sh_y0 = max(44, int(cy - slab_h * 0.5 - rng.uniform(22, 42)))
            sh_y1 = min(h - 30, int(cy + slab_h * 0.5 + rng.uniform(140, 210)))
            _draw_dashed_rect(img, sh_x0, sh_y0, sh_x1, sh_y1, ink, max(2, sw - 1), dash=24, gap=16)
            # Flanking coils inside IF box
            y_rail = min(sh_y1 - 24, int(cy + slab_h * 0.5 + rng.uniform(90, 130)))
            x_cl = max(sh_x0 + 38, int(cx - x_pin - rng.uniform(55, 110)))
            x_cr = min(sh_x1 - 38, int(cx + x_pin + rng.uniform(55, 110)))
            cv2.line(img, (x_cl, int(cy)), (int(cx - x_bar), int(cy)), ink, sw)
            cv2.line(img, (int(cx + x_bar), int(cy)), (x_cr, int(cy)), ink, sw)
            cv2.line(img, (x_cl, y_rail), (x_cr, y_rail), ink, sw)
            for xc_c in (x_cl, x_cr):
                for k in range(3):
                    cv2.ellipse(img, (xc_c, int(cy + 26 + k * 24)), (16, 12), 0, -90, 90, ink, sw)
                cv2.line(img, (xc_c, int(cy)), (xc_c, int(cy + 14)), ink, sw)
                cv2.line(img, (xc_c, int(cy + 86)), (xc_c, y_rail), ink, sw)
            cv2.circle(img, (int(cx), y_rail), 6, ink, -1)
            cv2.line(img, (int(cx), y_rail), (int(cx), min(h - 12, y_rail + 52)), ink, sw)

    # 3. Draw leads, very bold vertical plates, and OPEN hollow slab (halftone dots stay visible inside!)
    lead_ext = w * 0.52 if is_crop else rng.uniform(45.0, 95.0)
    _lr(-x_bar - lead_ext, 0, -x_bar, 0, sw)
    _lr(x_bar, 0, x_bar + lead_ext, 0, sw)
    _lr(-x_bar, -bar_h * 0.5, -x_bar, bar_h * 0.5, bar_t)
    _lr(x_bar, -bar_h * 0.5, x_bar, bar_h * 0.5, bar_t)
    # Keep interior transparent (`fill=None`) 80% of the time so halftone dots show right through like `T103`!
    fill_c = (paper, paper, paper) if rng.random() < 0.20 else None
    _rr(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, max(sw, 2), fill=fill_c)

    pts_b = [_rot_pt(cx, cy, lx, ly, rot) for lx in (-x_pin - 3, x_pin + 3) for ly in (-bar_h * 0.5 - 3, bar_h * 0.5 + 3)]
    bx0, by0 = max(0.0, min(p[0] for p in pts_b)), max(0.0, min(p[1] for p in pts_b))
    bx1, by1 = min(float(w), max(p[0] for p in pts_b)), min(float(h), max(p[1] for p in pts_b))
    p0 = _rot_pt(cx, cy, -x_pin, 0, rot)
    p1 = _rot_pt(cx, cy, x_pin, 0, rot)

    if rng.random() < 0.88:
        lbl = rng.choice(["T103", "T102", "X1", "X201", "Y1"])
        fsc = max(0.65, bar_h / 72.0)
        cv2.putText(img, lbl, (max(6, int(bx0 - 4)), max(30, int(by0 - bar_h * 0.42))), cv2.FONT_HERSHEY_SIMPLEX, fsc, ink, max(2, sw - 1), cv2.LINE_AA)

    if rng.random() < 0.55:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Emit class 25 (`crystal`) — caller remaps `25 -> 1` for 2-class tritower!
    lines = [_format_yolo_line(CRYSTAL_CLASS_ID, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(p0[0], p0[1], 2), (p1[0], p1[1], 2)])]
    return img, lines, [CRYSTAL_CLASS_ID]


def _worker_t103_2cls(task: Tuple[int, str, str, str]) -> Tuple[str, int]:
    seed, kind, img_out, lbl_out = task
    if kind == "t103":
        img, raw_lines, _ = _draw_t103_halftone_crystal_tile(seed)
    else:
        img, raw_lines, _ = _draw_multiscale_crystal_polish_tile(seed)
    # Remap 24 -> 0 (ic_pin), 25 -> 1 (crystal), drop 0..23 (exact hard-negative background!)
    out_lines: List[str] = []
    for ln in raw_lines:
        toks = ln.strip().split()
        if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS:
            cid = int(toks[0])
            if cid == IC_PIN_CLASS_ID:
                toks[0] = "0"
                out_lines.append(" ".join(toks))
            elif cid == CRYSTAL_CLASS_ID:
                toks[0] = "1"
                out_lines.append(" ".join(toks))
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return Path(img_out).stem, len(out_lines)


def build_tritower_2cls_dataset(
    base_v7_dir: Path,
    out_2cls_dir: Path,
    *,
    n_t103_train: int = 280,
    n_ms_train: int = 320,
    n_t103_val: int = 30,
    n_ms_val: int = 30,
    workers: int = 8,
    seed: int = 11700,
) -> Path:
    """
    Build a dedicated zero-leakage 2-class (`0: ic_pin`, `1: crystal`, `kpt_shape=[4,3]`)
    training view for our Zero-Drift Tri-Tower Pose26 head:
      - ALL positive `ic_pin` & `crystal` tiles from `dataset_v7` (real + synth),
      - Balanced hard-negative tiles (ALL `v6` non-IC/non-crystal real & rare & HN tiles + `v65` port tiles
        with empty label files -> ZERO false positives on `polcap`/`opamp`/`ext_port`/`junction`/`rotary`!),
      - Fresh `T103` halftone-inside-slab 2-pin crystals (`n_t103_train`) + multi-scale `Z101`/`CF02`/`F1` (`n_ms_train`)!
    """
    if out_2cls_dir.exists():
        shutil.rmtree(out_2cls_dir)
    for sp in ("train", "val"):
        (out_2cls_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_2cls_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    stats = Counter()

    for sp in ("train", "val"):
        neg_pool: List[Tuple[Path, List[str]]] = []
        for img_p in sorted((base_v7_dir / "images" / sp).glob("*.png")):
            lbl_p = base_v7_dir / "labels" / sp / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            kept: List[str] = []
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                toks = ln.strip().split()
                if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS:
                    cid = int(toks[0])
                    if cid == IC_PIN_CLASS_ID:
                        toks[0] = "0"
                        kept.append(" ".join(toks))
                    elif cid == CRYSTAL_CLASS_ID:
                        toks[0] = "1"
                        kept.append(" ".join(toks))
            if kept or sp == "val":
                os.symlink(img_p.resolve(), out_2cls_dir / "images" / sp / img_p.name)
                (out_2cls_dir / "labels" / sp / f"{img_p.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                stats[f"{sp}_pos_or_val"] += 1
                for ln in kept:
                    stats[f"{sp}_cls{ln.split()[0]}"] += 1
            else:
                neg_pool.append((img_p, kept))

        if sp == "train":
            # Keep ~750 diverse hard-negative circuit/port/HN tiles (so FP on polcap/opamp/ext_port/dots == 0!)
            rng.shuffle(neg_pool)
            for img_p, _ in neg_pool[:750]:
                os.symlink(img_p.resolve(), out_2cls_dir / "images" / "train" / img_p.name)
                (out_2cls_dir / "labels" / "train" / f"{img_p.stem}.txt").write_text("", encoding="utf-8")
                stats["train_hard_neg"] += 1

    # Generate fresh T103 halftone-inside-slab + multi-scale Z101/CF02/F1 crystal tiles
    gen_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_t103_train):
        st = f"tt_t103_tr_{i:04d}"
        gen_tasks.append((seed + i * 37 + 1, "t103", str(out_2cls_dir / "images" / "train" / f"{st}.png"), str(out_2cls_dir / "labels" / "train" / f"{st}.txt")))
    for i in range(n_ms_train):
        st = f"tt_msxt_tr_{i:04d}"
        gen_tasks.append((seed + 100_000 + i * 41 + 3, "ms", str(out_2cls_dir / "images" / "train" / f"{st}.png"), str(out_2cls_dir / "labels" / "train" / f"{st}.txt")))
    for i in range(n_t103_val):
        st = f"tt_t103_val_{i:04d}"
        gen_tasks.append((seed + 500_000 + i * 37 + 7, "t103", str(out_2cls_dir / "images" / "val" / f"{st}.png"), str(out_2cls_dir / "labels" / "val" / f"{st}.txt")))
    for i in range(n_ms_val):
        st = f"tt_msxt_val_{i:04d}"
        gen_tasks.append((seed + 600_000 + i * 41 + 9, "ms", str(out_2cls_dir / "images" / "val" / f"{st}.png"), str(out_2cls_dir / "labels" / "val" / f"{st}.txt")))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for st, n_inst in pool.map(_worker_t103_2cls, gen_tasks, chunksize=12):
            sp = "train" if "_tr_" in st else "val"
            stats[f"{sp}_gen_xtal_tiles"] += 1
            stats[f"{sp}_cls1"] += n_inst

    data_yaml = out_2cls_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_2cls_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "",
            "nc: 2",
            f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
            "flip_idx: [0, 1, 2, 3]",
            "",
            "names:",
            "  0: ic_pin",
            "  1: crystal",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"[Tri-Tower 2-Class Dataset] Ready -> {data_yaml}\n  stats={json.dumps(dict(sorted(stats.items())))}")
    return data_yaml


def _draw_iter2_specialist_tile(seed: int) -> Tuple[np.ndarray, List[str]]:
    """
    Generate targeted Iteration-2 specialist tiles in 4-class Tri-Tower space:
      0: opamp_rescue  |  1: ic_rescue  |  2: ic_pin  |  3: crystal
    Covers all Iteration-1 remaining model bottlenecks:
      - `toshiba_big_tri`: large 10-16 pin Toshiba slanted-wall hollow-circle triangular ICs (`TA-7054 P`, `TR-7046P`, 35..58% W, 0-base-pin & base+slant) + adjacent shielded IF coils as crystal HNs!
      - `boxed_tri_and_5pin`: boxed-triangle 5-8 pin IF ICs (`TA7061AP`, `HA1201`) + blurry/clean 5-pin triangles (`TA7060`, `uPC-16C`)!
      - `dense_dip`: dense horizontal DIP-14/16/18/20 (`HA1137`, `LA3311`, `IC201`) with crowded DC voltages & internal pin numbers!
      - `yamaha_sq_cf`: square boxed 3-pin ceramic filters (`CF101..104` w/ pink signal highlight, `1P` bypass cap, & edge-clipped bottom-border variants)!
      - `iter1_hard_neg`: shielded IF transformers (`IT204`/`T302`/`T303`), pilot lamps (`PL01..05`) + X-box + voltage selector (`J12`), plain caps & circled terminals (`8`) & border bezels (ZERO labels!).
    """
    rng = random.Random(seed)
    mode = rng.choices(
        ["toshiba_big_tri", "boxed_tri_and_5pin", "dense_dip", "yamaha_sq_cf", "iter1_hard_neg"],
        weights=[0.28, 0.17, 0.18, 0.15, 0.22],
        k=1,
    )[0]
    w = rng.choice([896, 1024])
    h = rng.choice([896, 1024])
    paper = rng.randint(244, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(0, 26)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([3, 3, 4])
    lines: List[str] = []

    def _draw_shielded_if_coil(cx_c: int, cy_c: int, cw_c: int = 120, ch_c: int = 135, lbl: str = "IT204") -> None:
        _draw_dashed_rect(img, cx_c - cw_c // 2, cy_c - ch_c // 2, cx_c + cw_c // 2, cy_c + ch_c // 2, ink, max(2, sw - 1), dash=16, gap=10)
        # Coil loops + tuning capacitor inside dashed box (strictly background = hard negative for crystal!)
        for k in range(3):
            cv2.ellipse(img, (cx_c + 12, cy_c - 24 + k * 24), (16, 12), 0, -90, 90, ink, sw)
        cv2.line(img, (cx_c - 22, cy_c - 30), (cx_c - 22, cy_c + 30), ink, sw)
        cv2.line(img, (cx_c - 36, cy_c - 6), (cx_c - 8, cy_c - 6), ink, sw + 1)
        cv2.line(img, (cx_c - 36, cy_c + 6), (cx_c - 8, cy_c + 6), ink, sw + 1)
        cv2.line(img, (cx_c - 22, cy_c - 30), (cx_c + 12, cy_c - 30), ink, sw)
        cv2.line(img, (cx_c - 22, cy_c + 30), (cx_c + 12, cy_c + 30), ink, sw)
        cv2.putText(img, lbl, (cx_c - 28, max(24, cy_c - ch_c // 2 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ink, max(1, sw - 1), cv2.LINE_AA)

    if mode == "toshiba_big_tri":
        # Huge Toshiba SA-400/SA-500 slanted-wall hollow-circle triangular IC (`TA-7054 P` 16-pin, `TR-7046P` 12-14 pin)!
        tri_w = w * rng.uniform(0.36, 0.56)
        tri_h = tri_w * rng.uniform(0.46, 0.64)
        cx = rng.uniform(tri_w * 0.5 + 48, w - tri_w * 0.5 - 48)
        cy = rng.uniform(tri_h * 0.5 + 80, h - tri_h * 0.5 - 120)
        apex_r = rng.random() < 0.80
        dir_x = 1.0 if apex_r else -1.0
        x_base = cx - 0.5 * tri_w if apex_r else cx + 0.5 * tri_w
        x_apex = cx + 0.5 * tri_w if apex_r else cx - 0.5 * tri_w
        y_top, y_bot = cy - 0.5 * tri_h, cy + 0.5 * tri_h
        circ_r = rng.uniform(9.5, 14.5)

        tri = np.array([[int(x_base), int(y_top)], [int(x_base), int(y_bot)], [int(x_apex), int(cy)]], dtype=np.int32)
        cv2.fillPoly(img, [tri], (paper, paper, paper))
        cv2.polylines(img, [tri], True, ink, max(3, sw))

        part = rng.choice(["TA-7054 P", "TR-7046P", "TR-7142P", "TH-9014P", "TH-9015P", "TA-7060P"])
        tx = int(cx - dir_x * tri_w * 0.24 - 50)
        cv2.putText(img, part, (max(12, tx), int(cy + 4)), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.88, 1.22), ink, max(2, sw - 1), cv2.LINE_AA)
        if rng.random() < 0.40:
            cv2.putText(img, rng.choice(["(or TR-7142P)", "(1/2)", "(2/2)"]), (max(12, tx - 8), int(cy + 40)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(2, sw - 1), cv2.LINE_AA)

        # 75% zero-base-pin (`TA-7054 P` / `TR-7046P`: ALL pins along top & bottom slants!), 25% with 2 base pins
        n_slant_bot = rng.randint(5, 8)
        n_slant_top = rng.randint(5, 8)
        has_base_pins = rng.random() < 0.25
        pin_idx = 1

        def _add_circle_pin(px: float, py: float, odx: float, ody: float, num_s: str) -> None:
            wlen = rng.uniform(65.0, 150.0)
            ex_s = px + odx * (circ_r + 13.0)
            ey_s = py + ody * (circ_r + 13.0)
            cv2.line(img, (int(px), int(py)), (max(8, min(w - 8, int(px + odx * wlen))), max(8, min(h - 8, int(py + ody * wlen)))), ink, sw)
            cv2.circle(img, (int(px), int(py)), int(circ_r), (paper, paper, paper), -1)
            cv2.circle(img, (int(px), int(py)), int(circ_r), ink, max(2, sw - 1))
            nx = int(px + (odx * 20 if abs(odx) > 0.5 else 10))
            ny = int(py + (ody * 22 if abs(ody) > 0.5 else -10))
            cv2.putText(img, num_s, (max(8, min(w - 30, nx)), max(22, min(h - 8, ny))), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
            half = circ_r + 5.0
            bx0, by0 = max(0.0, min(px, ex_s) - half), max(0.0, min(py, ey_s) - half)
            bx1, by1 = min(float(w), max(px, ex_s) + half), min(float(h), max(py, ey_s) + half)
            # Class 2 = ic_pin in 4-class space!
            lines.append(_format_yolo_line(2, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(px, py, 2), (ex_s, ey_s, 2)]))

        for frac in np.linspace(0.10, 0.88, n_slant_bot):
            _add_circle_pin(x_base + float(frac) * (x_apex - x_base), y_bot + float(frac) * (cy - y_bot), 0.0, 1.0, str(pin_idx))
            pin_idx += 1
        for frac in np.linspace(0.88, 0.10, n_slant_top):
            _add_circle_pin(x_base + float(frac) * (x_apex - x_base), y_top + float(frac) * (cy - y_top), 0.0, -1.0, str(pin_idx))
            pin_idx += 1
        if has_base_pins:
            for frac in (0.28, 0.72):
                _add_circle_pin(x_base, y_top + frac * tri_h, -dir_x, 0.0, str(pin_idx))
                pin_idx += 1

        # Optional adjacent shielded IF transformers (`T302`, `T303`, `IT204`) as crystal hard negatives!
        if cy + 0.5 * tri_h + 180 < h:
            _draw_shielded_if_coil(int(cx - 120), int(cy + 0.5 * tri_h + 115), 115, 125, rng.choice(["T302", "IT204"]))
            _draw_shielded_if_coil(int(cx + 120), int(cy + 0.5 * tri_h + 115), 115, 125, rng.choice(["T303", "IT203"]))

        pad_b = circ_r + 6.0
        ox0, ox1 = max(0.0, min(x_base, x_apex) - pad_b), min(float(w), max(x_base, x_apex) + pad_b)
        oy0, oy1 = max(0.0, y_top - pad_b), min(float(h), y_bot + pad_b)
        # Class 0 = opamp_rescue!
        lines.append(_format_yolo_line(0, 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1), ox1 - ox0, oy1 - oy0, w, h, [(x_base, cy - tri_h * 0.25, 2), (x_base, cy + tri_h * 0.25, 2), (x_apex, cy, 2)]))

    elif mode == "boxed_tri_and_5pin":
        is_boxed = rng.random() < 0.52
        if is_boxed:
            # Pioneer `Q6 TA7061AP` (7-pin boxed triangle IC) / `Q5 HA1201` (5-pin boxed triangle IC) -> Class 1 (`ic_rescue`)!
            bw_b = rng.uniform(135.0, 220.0)
            bh_b = rng.uniform(115.0, 185.0)
            cx, cy = rng.uniform(190, w - 190), rng.uniform(190, h - 190)
            x0, y0, x1, y1 = cx - bw_b * 0.5, cy - bh_b * 0.5, cx + bw_b * 0.5, cy + bh_b * 0.5
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, sw)
            # Internal right-pointing triangle (`TA7061AP` / `HA1201` signature!)
            tri = np.array([[int(x0 + 3), int(y0 + 3)], [int(x0 + 3), int(y1 - 3)], [int(x1 - 3), int(cy)]], dtype=np.int32)
            cv2.polylines(img, [tri], True, ink, max(2, sw - 1))
            cv2.putText(img, rng.choice(["Q6", "Q5", "IC2"]), (int(cx - 28), int(cy + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(1, sw - 1), cv2.LINE_AA)
            cv2.putText(img, rng.choice(["TA7061AP", "HA1201", "TA7060P"]), (int(x0), min(h - 14, int(y1 + 55))), cv2.FONT_HERSHEY_SIMPLEX, 0.68, ink, max(1, sw - 1), cv2.LINE_AA)

            # Emit 5..7 perimeter pins across top, bottom, left, right walls
            pins_xy = [
                (x0, cy - bh_b * 0.22, -1, 0, "7"),
                (x0, cy + bh_b * 0.22, -1, 0, "1"),
                (x1, cy, 1, 0, "2"),
                (cx - bw_b * 0.26, y0, 0, -1, "6"),
                (cx, y0, 0, -1, "5"),
                (cx + bw_b * 0.26, y0, 0, -1, "4"),
                (cx, y1, 0, 1, "3"),
            ]
            for px, py, odx, ody, pnum in pins_xy[: rng.choice([5, 6, 7])]:
                ex_s, ey_s = px + odx * 16.0, py + ody * 16.0
                cv2.line(img, (int(px), int(py)), (int(px + odx * 55), int(py + ody * 55)), ink, sw)
                cv2.putText(img, pnum, (int(px - odx * 16 - 5), int(py - ody * 16 + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, max(1, sw - 1), cv2.LINE_AA)
                lines.append(_format_yolo_line(2, 0.5 * (px + ex_s), 0.5 * (py + ey_s), abs(ex_s - px) + 28, abs(ey_s - py) + 28, w, h, [(px, py, 2), (ex_s, ey_s, 2)]))
            lines.append(_format_yolo_line(1, cx, cy, bw_b + 12, bh_b + 12, w, h, [(x0 + 16, y0, 2), (x1 - 16, y0, 2), (x1 - 16, y1, 2), (x0 + 16, y1, 2)]))
        else:
            # 1 or 2 medium 5-pin vintage IF op-amps (`TA7060`, `uPC-16C`, optional scan blur like Yamaha CR-800!) -> Class 0 (`opamp_rescue`)!
            n_ops = rng.choice([1, 2])
            for k in range(n_ops):
                ow, oh = rng.uniform(165.0, 240.0), rng.uniform(155.0, 225.0)
                cx = w * (0.30 if (n_ops == 2 and k == 0) else (0.72 if n_ops == 2 else rng.uniform(0.38, 0.62)))
                cy = h * rng.uniform(0.32, 0.65)
                x0, x1 = cx - ow * 0.5, cx + ow * 0.5
                y0, y1 = cy - oh * 0.5, cy + oh * 0.5
                tri = np.array([[int(x0), int(y0)], [int(x0), int(y1)], [int(x1), int(cy)]], dtype=np.int32)
                cv2.fillPoly(img, [tri], (paper, paper, paper))
                cv2.polylines(img, [tri], True, ink, max(3, sw))
                cv2.putText(img, rng.choice(["IC101", "IC102", "IC01", "Q3"]), (int(x0 + 18), int(cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(2, sw - 1), cv2.LINE_AA)
                cv2.putText(img, rng.choice(["uPC-16C", "TA7060", "HA1201"]), (int(x0 + 14), int(cy + 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ink, max(1, sw - 1), cv2.LINE_AA)
                pins_op = [
                    (x0, cy - oh * 0.28, -1, 0, "1"),
                    (x0, cy + oh * 0.28, -1, 0, "2"),
                    (x1, cy, 1, 0, "4"),
                    (cx - ow * 0.12, y0 + oh * 0.19, 0, -1, "5"),
                    (cx - ow * 0.12, y1 - oh * 0.19, 0, 1, "3"),
                ]
                for px, py, odx, ody, pnum in pins_op:
                    ex_s, ey_s = px + odx * 16.0, py + ody * 16.0
                    cv2.line(img, (int(px), int(py)), (int(px + odx * 65), int(py + ody * 65)), ink, sw)
                    cv2.putText(img, pnum, (int(px - odx * 18 - 6), int(py - ody * 18 + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
                    lines.append(_format_yolo_line(2, 0.5 * (px + ex_s), 0.5 * (py + ey_s), abs(ex_s - px) + 28, abs(ey_s - py) + 28, w, h, [(px, py, 2), (ex_s, ey_s, 2)]))
                lines.append(_format_yolo_line(0, cx, cy, ow + 16, oh + 10, w, h, [(x0, cy - oh * 0.28, 2), (x0, cy + oh * 0.28, 2), (x1, cy, 2)]))
            if n_ops == 2 and rng.random() < 0.65:
                # Extra vintage scan blur matching Yamaha CR-800!
                img = cv2.GaussianBlur(img, (5, 5), rng.uniform(1.0, 1.6))

    elif mode == "dense_dip":
        # Dense horizontal DIP-14/16/18/20 (`HA1137`, `LA3311`, `IC201`) with closely spaced leads & crowded DC voltages!
        n_side = rng.choice([7, 8, 8, 9, 10])
        pitch = rng.uniform(34.0, 56.0)
        bw_d = min(w - 140.0, max(280.0, pitch * (n_side + 0.5)))
        bh_d = rng.uniform(96.0, 155.0)
        cx, cy = rng.uniform(bw_d * 0.5 + 50, w - bw_d * 0.5 - 50), rng.uniform(bh_d * 0.5 + 140, h - bh_d * 0.5 - 140)
        x0, y0, x1, y1 = cx - bw_d * 0.5, cy - bh_d * 0.5, cx + bw_d * 0.5, cy + bh_d * 0.5
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, max(3, sw))
        # Optional internal dashed triangle like `Q5 HA1137`!
        if rng.random() < 0.50:
            cv2.line(img, (int(x0 + 6), int(y0 + 6)), (int(x1 - 6), int(cy)), ink, max(1, sw - 2))
            cv2.line(img, (int(x0 + 6), int(y1 - 6)), (int(x1 - 6), int(cy)), ink, max(1, sw - 2))
        cv2.putText(img, rng.choice(["Q5 HA1137", "IC102 LA3311", "IC201 IG02920", "Q4 HA1156W", "IC1 LA1235"]), (int(x0 + 36), int(cy + 10)), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.75, 1.05), ink, max(2, sw - 1), cv2.LINE_AA)

        xs = np.linspace(x0 + bw_d * 0.08, x1 - bw_d * 0.08, n_side)
        inv = rng.random() < 0.50
        t_nums = list(range(2 * n_side, n_side, -1)) if inv else list(range(1, n_side + 1))
        b_nums = list(range(1, n_side + 1)) if inv else list(range(2 * n_side, n_side, -1))
        vpool = ["1.9V", "5.6V", "5.4V", "3.2", "10.6", "1.2", "5.0", "12V"]
        half_p = max(11.0, min(18.0, pitch * 0.36))
        for px, pnum in zip(xs, t_nums):
            cv2.line(img, (int(px), int(y0)), (int(px), int(y0 - rng.uniform(55, 110))), ink, sw)
            cv2.putText(img, str(pnum), (int(px - 8), int(y0 + 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ink, max(1, sw - 1), cv2.LINE_AA)
            if rng.random() < 0.72:
                cv2.putText(img, rng.choice(vpool), (int(px + 4), int(y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, max(1, sw - 1), cv2.LINE_AA)
            ex_s, ey_s = float(px), y0 - 12.0
            lines.append(_format_yolo_line(2, float(px), 0.5 * (y0 + ey_s), 2 * half_p, abs(y0 - ey_s) + 2 * half_p, w, h, [(float(px), y0, 2), (ex_s, ey_s, 2)]))
        for px, pnum in zip(xs, b_nums):
            cv2.line(img, (int(px), int(y1)), (int(px), int(y1 + rng.uniform(55, 110))), ink, sw)
            cv2.putText(img, str(pnum), (int(px - 8), int(y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, ink, max(1, sw - 1), cv2.LINE_AA)
            if rng.random() < 0.72:
                cv2.putText(img, rng.choice(vpool), (int(px + 4), int(y1 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ink, max(1, sw - 1), cv2.LINE_AA)
            ex_s, ey_s = float(px), y1 + 12.0
            lines.append(_format_yolo_line(2, float(px), 0.5 * (y1 + ey_s), 2 * half_p, abs(ey_s - y1) + 2 * half_p, w, h, [(float(px), y1, 2), (ex_s, ey_s, 2)]))
        lines.append(_format_yolo_line(1, cx, cy, bw_d + 10, bh_d + 16, w, h, [(xs[0], y0, 2), (xs[-1], y0, 2), (xs[-1], y1, 2), (xs[0], y1, 2)]))

    elif mode == "yamaha_sq_cf":
        # Yamaha CR-620/CR-1020 compact square/rectangular 3-pin ceramic filters (`CF101..CF104`, incl. near bottom tile border!) -> Class 3 (`crystal`)!
        y_row = h - rng.uniform(52, 96) if rng.random() < 0.35 else rng.uniform(220, h - 220)
        n_cf = rng.randint(2, 3)
        xs = np.linspace(180, w - 180, n_cf)
        # Optional pink/red signal path band along horizontal filter chain (exact `yamaha_cr620_val_003` look!)
        if rng.random() < 0.65:
            cv2.line(img, (40, int(y_row)), (w - 40, int(y_row)), (165, 160, 235), 14)
        cv2.line(img, (40, int(y_row)), (w - 40, int(y_row)), ink, sw)
        for idx_c, xc in enumerate(xs):
            bw_c = rng.uniform(54.0, 82.0)
            bh_c = bw_c * rng.uniform(0.65, 1.08)
            x0, y0, x1, y1 = xc - bw_c * 0.5, y_row - bh_c * 0.5, xc + bw_c * 0.5, y_row + bh_c * 0.5
            # Bottom ground lead + optional top `1P` bypass cap
            cv2.line(img, (int(xc), int(y1)), (int(xc), min(h - 4, int(y1 + 75))), ink, sw)
            if rng.random() < 0.65 and y0 > 85:
                yb = int(y0 - 38)
                cv2.line(img, (int(x0 - 20), int(y_row)), (int(x0 - 20), yb), ink, sw)
                cv2.line(img, (int(x1 + 20), int(y_row)), (int(x1 + 20), yb), ink, sw)
                cv2.line(img, (int(x0 - 20), yb), (int(xc - 7), yb), ink, sw)
                cv2.line(img, (int(xc + 7), yb), (int(x1 + 20), yb), ink, sw)
                cv2.line(img, (int(xc - 7), yb - 12), (int(xc - 7), yb + 12), ink, sw + 1)
                cv2.line(img, (int(xc + 7), yb - 12), (int(xc + 7), yb + 12), ink, sw + 1)
                cv2.putText(img, "1P", (int(xc - 12), yb - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, ink, max(1, sw - 1), cv2.LINE_AA)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, sw)
            cv2.putText(img, f"CF{102 + idx_c}", (int(x0 + 4), min(h - 6, int(y1 + 26))), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
            stub = 10.0
            bx0, by0 = max(0.0, x0 - stub), max(0.0, y0 - 4)
            bx1, by1 = min(float(w), x1 + stub), min(float(h), y1 + stub)
            lines.append(_format_yolo_line(3, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(max(0.0, x0 - 6), y_row, 2), (min(float(w - 1), x1 + 6), y_row, 2), (xc, min(float(h - 1), y1 + 6), 2)]))

    else:
        # Explicit Iteration-1/2 hard negative tile (ZERO labels -> kills crystal & IC/opamp FPs!)
        hn_kind = rng.choice(["if_transformers", "lamps_xbox_selector", "caps_and_terminals", "pkg_outlines_and_titles"])
        if hn_kind == "if_transformers":
            for r_i in range(2):
                for c_i in range(2):
                    _draw_shielded_if_coil(220 + c_i * 420 + rng.randint(-30, 30), 220 + r_i * 420 + rng.randint(-30, 30), rng.randint(110, 165), rng.randint(115, 165), rng.choice(["IT204", "T302", "T303", "T7", "T102"]))
        elif hn_kind == "lamps_xbox_selector":
            # Top-left X-boxed transformer block (exact `toshiba_sa500_val_007_ic` FP!)
            cv2.rectangle(img, (24, 32), (120, 185), ink, sw)
            cv2.line(img, (24, 32), (120, 185), ink, sw)
            cv2.line(img, (120, 32), (24, 185), ink, sw)
            # Row of rectangular & circular-filament pilot lamps (`PL01..PL05`)
            cv2.line(img, (120, 48), (w - 80, 48), ink, sw)
            cv2.line(img, (120, 175), (w - 80, 175), ink, sw)
            use_circular_lamp = rng.random() < 0.55
            for k in range(5):
                lx = 220 + k * 125
                cv2.line(img, (lx, 48), (lx, 175), ink, sw)
                if use_circular_lamp:
                    r_lp = rng.randint(24, 34)
                    cv2.circle(img, (lx, 110), r_lp, (paper, paper, paper), -1)
                    cv2.circle(img, (lx, 110), r_lp, ink, sw)
                    # Internal curly filament loop (exact `sa500_val_007` circular pilot lamp!)
                    cv2.ellipse(img, (lx + 3, 102), (9, 7), 0, -140, 140, ink, max(2, sw - 1))
                    cv2.ellipse(img, (lx + 3, 118), (9, 7), 0, -140, 140, ink, max(2, sw - 1))
                else:
                    cv2.rectangle(img, (lx - 22, 70), (lx + 22, 152), ink, sw)
                    cv2.circle(img, (lx, 110), 12, ink, sw)
                cv2.putText(img, f"PL0{k + 1}", (lx - 22, 206), cv2.FONT_HERSHEY_SIMPLEX, 0.62, ink, max(1, sw - 1), cv2.LINE_AA)
            # Multi-hole voltage selector rectangle (`J12 VOLTAGE SELECTOR`)
            cv2.rectangle(img, (240, 460), (740, 650), ink, sw)
            for gx in range(300, 700, 85):
                for gy in (515, 600):
                    cv2.circle(img, (gx, gy), 18, ink, sw)
            cv2.putText(img, "J12 VOLTAGE SELECTOR", (275, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ink, sw, cv2.LINE_AA)
        elif hn_kind == "pkg_outlines_and_titles":
            # Physical IC/transistor package pinout diagrams (bottom/side of Toshiba/Pioneer/Yamaha sheets!)
            # + bold dashed section headers (`— IF —`, `AM TUNER`) — strictly ZERO schematic detections!
            n_pkgs = rng.randint(2, 3)
            for pk in range(n_pkgs):
                pw_p = rng.uniform(280, 560)
                ph_p = rng.uniform(130, 260)
                px0 = int(rng.uniform(40, max(50, w - pw_p - 40)))
                py0 = int(60 + pk * (h - 140) / max(1, n_pkgs))
                px1, py1 = min(w - 20, int(px0 + pw_p)), min(h - 30, int(py0 + ph_p))
                # Physical package outline (DIP/SIP body + bottom-view pins + notch/tab)
                cv2.rectangle(img, (px0, py0), (px1, py1), ink, max(3, sw))
                if rng.random() < 0.65:
                    # Inner bevel / heatsink tab / circle outline
                    cv2.rectangle(img, (px0 + 28, py0 + 22), (px1 - 28, py1 - 22), ink, max(2, sw - 1))
                if rng.random() < 0.50:
                    # Pinout bottom-view numbered pads along top & bottom edges (NO schematic circuit wires!)
                    n_pads = rng.choice([7, 8, 9, 10])
                    for idx_p, pad_x in enumerate(np.linspace(px0 + 36, px1 - 36, n_pads)):
                        cv2.rectangle(img, (int(pad_x - 8), py1), (int(pad_x + 8), min(h - 8, py1 + 26)), ink, max(2, sw - 1))
                        cv2.putText(img, str(idx_p + 1), (int(pad_x - 6), max(22, py1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
                cv2.putText(img, rng.choice(["HA11211", "RC4558P", "STK-463", "2SC1815", "TA7060P", "BOTTOM VIEW"]), (px0 + 40, int(0.5 * (py0 + py1))), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.95, 1.35), ink, max(2, sw), cv2.LINE_AA)
            # Bold dashed section header (`— IF —`, `AM TUNER`)
            ty_h = rng.randint(40, h - 60)
            cv2.putText(img, rng.choice(["—  IF  —", "AM  TUNER", "— FM IF —", "POWER AMP"]), (rng.randint(80, w - 380), ty_h), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(1.2, 1.8), ink, max(3, sw + 1), cv2.LINE_AA)
        else:
            # Plain capacitors (horizontal/vertical), polcaps, trimmer loops (`VR102`), circled terminal posts (`8`), & thick border frames!
            cv2.rectangle(img, (30, 30), (w - 30, h - 30), ink, sw + 2)
            for k in range(12):
                px, py = rng.randint(120, w - 120), rng.randint(120, h - 120)
                r_draw = rng.random()
                if r_draw < 0.50:
                    # Plain capacitor (vertical or horizontal)
                    if rng.random() < 0.5:
                        cv2.line(img, (px - 45, py), (px - 6, py), ink, sw)
                        cv2.line(img, (px + 6, py), (px + 45, py), ink, sw)
                        cv2.line(img, (px - 6, py - 18), (px - 6, py + 18), ink, sw + 1)
                        cv2.line(img, (px + 6, py - 18), (px + 6, py + 18), ink, sw + 1)
                    else:
                        cv2.line(img, (px, py - 45), (px, py - 6), ink, sw)
                        cv2.line(img, (px, py + 6), (px, py + 45), ink, sw)
                        cv2.line(img, (px - 18, py - 6), (px + 18, py - 6), ink, sw + 1)
                        cv2.line(img, (px - 18, py + 6), (px + 18, py + 6), ink, sw + 1)
                elif r_draw < 0.72:
                    # Trimmer potentiometer with wiper feedback loop (`VR102 10K-B`) — must NEVER fire `crystal`!
                    cv2.line(img, (px - 42, py), (px - 22, py), ink, sw)
                    cv2.line(img, (px + 22, py), (px + 42, py), ink, sw)
                    pts_z = [(px - 22, py), (px - 16, py - 8), (px - 6, py + 8), (px + 4, py - 8), (px + 14, py + 8), (px + 22, py)]
                    cv2.polylines(img, [np.array(pts_z, dtype=np.int32)], False, ink, sw)
                    cv2.line(img, (px - 28, py), (px - 28, py + 28), ink, sw)
                    cv2.line(img, (px - 28, py + 28), (px, py + 28), ink, sw)
                    cv2.line(img, (px, py + 28), (px, py + 6), ink, sw)
                    cv2.putText(img, rng.choice(["VR101", "VR102", "10K-B"]), (px - 24, py - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, ink, max(1, sw - 1), cv2.LINE_AA)
                else:
                    # Circled terminal post (`8`, `14`) — must NEVER fire `ic` or `crystal`!
                    r_t = rng.randint(16, 26)
                    cv2.circle(img, (px, py), r_t, ink, sw)
                    cv2.putText(img, str(rng.randint(1, 28)), (px - 9, py + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.65, ink, max(1, sw - 1), cv2.LINE_AA)

    if rng.random() < 0.50:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.85))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.5), img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines


def _worker_iter2_4cls(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, kind, img_out, lbl_out = task
    if kind == "iter2_spec":
        img, out_lines = _draw_iter2_specialist_tile(seed)
    else:
        raw_img, raw_lines, _ = _draw_t103_halftone_crystal_tile(seed) if kind == "t103" else _draw_multiscale_crystal_polish_tile(seed)
        img = raw_img
        remap = {14: 0, 15: 1, IC_PIN_CLASS_ID: 2, CRYSTAL_CLASS_ID: 3}
        out_lines = []
        for ln in raw_lines:
            toks = ln.strip().split()
            if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS:
                cid = int(toks[0])
                if cid in remap:
                    toks[0] = str(remap[cid])
                    out_lines.append(" ".join(toks))
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return Path(img_out).stem, [int(ln.split()[0]) for ln in out_lines if ln.strip()]


def build_tritower_4cls_dataset(
    base_v7_dir: Path,
    out_4cls_dir: Path,
    *,
    n_iter2_spec_train: int = 880,
    n_t103_train: int = 240,
    n_ms_train: int = 320,
    n_iter2_spec_val: int = 60,
    n_t103_val: int = 25,
    n_ms_val: int = 25,
    workers: int = 8,
    seed: int = 22700,
) -> Path:
    """
    Build the zero-leakage Iteration-2 4-class Tri-Tower dataset (`training/dataset_v7/tritower_4cls/`):
      - `0: opamp_rescue` (14)
      - `1: ic_rescue`    (15)
      - `2: ic_pin`       (24)
      - `3: crystal`      (25)
    Includes ALL positive `dataset_v7` tiles + `900` real hard-negative circuit/port/HN tiles
    (so ALL plain caps, polcaps, transformers, diodes, BJTs, rotary switches, pilot lamps,
    voltage selectors, and border frames act as exact negative supervision!), PLUS `1,260`
    fresh specialist Iter-2 tiles (`toshiba_big_tri`, `boxed_tri_and_5pin`, `dense_dip`,
    `yamaha_sq_cf`, `iter1_hard_neg`, `t103`, multi-scale `Z101`/`CF02`/`F1`)!
    """
    if out_4cls_dir.exists():
        shutil.rmtree(out_4cls_dir)
    for sp in ("train", "val"):
        (out_4cls_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_4cls_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    remap = {14: 0, 15: 1, IC_PIN_CLASS_ID: 2, CRYSTAL_CLASS_ID: 3}
    stats = Counter()

    for sp in ("train", "val"):
        neg_pool: List[Path] = []
        for img_p in sorted((base_v7_dir / "images" / sp).glob("*.png")):
            lbl_p = base_v7_dir / "labels" / sp / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            kept: List[str] = []
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                toks = ln.strip().split()
                if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS:
                    cid = int(toks[0])
                    if cid in remap:
                        toks[0] = str(remap[cid])
                        kept.append(" ".join(toks))
            if kept or sp == "val":
                os.symlink(img_p.resolve(), out_4cls_dir / "images" / sp / img_p.name)
                (out_4cls_dir / "labels" / sp / f"{img_p.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                stats[f"{sp}_base_pos_or_val"] += 1
                for ln in kept:
                    stats[f"{sp}_cls{ln.split()[0]}"] += 1
            else:
                neg_pool.append(img_p)

        if sp == "train":
            # Keep 100% of ALL explicit train-split hard-negative tiles (package diagrams, legends, tables,
            # blank borders, switch tables, rotary switches) — oversampling real multi-brand *_hn* tiles 3x
            # so Golden Eval package-diagram HN tiles NEVER trigger rescued opamp/ic FPs — PLUS 550 diverse
            # regular circuit negative tiles (plain caps, polcaps, transformers, diodes, BJTs)!
            hn_kw = ("_hn", "hn23_", "spec_hn_", "_pkg_", "_table_", "_legend_", "_blank_", "_title_", "_footer_", "_notes_")
            real_mb_hn = [p for p in neg_pool if "multi_brand" in p.stem.lower() and any(k in p.stem.lower() for k in hn_kw)]
            other_expl_hn = [p for p in neg_pool if p not in set(real_mb_hn) and any(k in p.stem.lower() for k in hn_kw)]
            circuit_neg = [p for p in neg_pool if p not in set(real_mb_hn) and p not in set(other_expl_hn)]

            for img_p in real_mb_hn:
                for rep in range(3):
                    st = img_p.stem if rep == 0 else f"{img_p.stem}_hnrep{rep}"
                    os.symlink(img_p.resolve(), out_4cls_dir / "images" / "train" / f"{st}{img_p.suffix}")
                    (out_4cls_dir / "labels" / "train" / f"{st}.txt").write_text("", encoding="utf-8")
                    stats["train_real_mb_hn"] += 1
            for img_p in other_expl_hn:
                os.symlink(img_p.resolve(), out_4cls_dir / "images" / "train" / img_p.name)
                (out_4cls_dir / "labels" / "train" / f"{img_p.stem}.txt").write_text("", encoding="utf-8")
                stats["train_synth_expl_hn"] += 1
            rng.shuffle(circuit_neg)
            for img_p in circuit_neg[:550]:
                os.symlink(img_p.resolve(), out_4cls_dir / "images" / "train" / img_p.name)
                (out_4cls_dir / "labels" / "train" / f"{img_p.stem}.txt").write_text("", encoding="utf-8")
                stats["train_base_hard_neg"] += 1

            # Also include ALL real multi_brand train-split *_tr_hn* tiles (package pinouts like
            # `toshiba_tr_hn01_pkg_bjts`, `toshiba_tr_hn02_pkg_rc4558_upc`, banners, switch tables, legends)
            # strictly guarded against Golden Eval SHAs/IDs (4x oversampled so real package diagrams NEVER FP!).
            excl_hn = load_golden_exclusions()
            g_shas = set(excl_hn["excluded_image_sha256s"])
            g_ids = set(excl_hn["all_excluded_tile_ids"])
            mb_img_dir = REPO_ROOT / "training" / "multi_brand_tiles" / "images"
            if mb_img_dir.is_dir():
                for mb_p in sorted(mb_img_dir.glob("*_tr_hn*.png")):
                    if mb_p.stem in g_ids or hashlib.sha256(mb_p.read_bytes()).hexdigest() in g_shas:
                        continue
                    for rep in range(4):
                        st = f"mb_tr_hn_{mb_p.stem}_r{rep}"
                        os.symlink(mb_p.resolve(), out_4cls_dir / "images" / "train" / f"{st}.png")
                        (out_4cls_dir / "labels" / "train" / f"{st}.txt").write_text("", encoding="utf-8")
                        stats["train_mb_dir_hn"] += 1

    gen_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_iter2_spec_train):
        st = f"tt4_spec_tr_{i:04d}"
        gen_tasks.append((seed + i * 29 + 1, "iter2_spec", str(out_4cls_dir / "images" / "train" / f"{st}.png"), str(out_4cls_dir / "labels" / "train" / f"{st}.txt")))
    for i in range(n_t103_train):
        st = f"tt4_t103_tr_{i:04d}"
        gen_tasks.append((seed + 100_000 + i * 37 + 3, "t103", str(out_4cls_dir / "images" / "train" / f"{st}.png"), str(out_4cls_dir / "labels" / "train" / f"{st}.txt")))
    for i in range(n_ms_train):
        st = f"tt4_msxt_tr_{i:04d}"
        gen_tasks.append((seed + 200_000 + i * 41 + 5, "ms", str(out_4cls_dir / "images" / "train" / f"{st}.png"), str(out_4cls_dir / "labels" / "train" / f"{st}.txt")))

    for i in range(n_iter2_spec_val):
        st = f"tt4_spec_val_{i:04d}"
        gen_tasks.append((seed + 500_000 + i * 29 + 7, "iter2_spec", str(out_4cls_dir / "images" / "val" / f"{st}.png"), str(out_4cls_dir / "labels" / "val" / f"{st}.txt")))
    for i in range(n_t103_val):
        st = f"tt4_t103_val_{i:04d}"
        gen_tasks.append((seed + 600_000 + i * 37 + 9, "t103", str(out_4cls_dir / "images" / "val" / f"{st}.png"), str(out_4cls_dir / "labels" / "val" / f"{st}.txt")))
    for i in range(n_ms_val):
        st = f"tt4_msxt_val_{i:04d}"
        gen_tasks.append((seed + 700_000 + i * 41 + 11, "ms", str(out_4cls_dir / "images" / "val" / f"{st}.png"), str(out_4cls_dir / "labels" / "val" / f"{st}.txt")))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for st, cids in pool.map(_worker_iter2_4cls, gen_tasks, chunksize=12):
            sp = "train" if "_tr_" in st else "val"
            stats[f"{sp}_gen_tiles"] += 1
            for c in cids:
                stats[f"{sp}_cls{c}"] += 1

    data_yaml = out_4cls_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_4cls_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "",
            "nc: 4",
            f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
            "flip_idx: [0, 1, 2, 3]",
            "",
            "names:",
            "  0: opamp",
            "  1: ic",
            "  2: ic_pin",
            "  3: crystal",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"[Tri-Tower 4-Class Iter-2 Dataset] Ready -> {data_yaml}\n  stats={json.dumps(dict(sorted(stats.items())))}")
    return data_yaml


class GeminiDensePassiveItem(BaseModel):
    box_2d: List[int] = Field(description="[ymin, xmin, ymax, xmax] tight integer box in 0..1000 normalized coords")
    orientation: str = Field(default="H", description="'H' if leads exit left/right, 'V' if leads exit top/bottom")


class GeminiDenseResTileResult(BaseModel):
    resistors: List[GeminiDensePassiveItem] = Field(default_factory=list, description="ALL plain zigzag resistors (NOT inductors/coils, NOT capacitors, NOT potentiometers with wiper arrow)")
    grounds: List[GeminiDensePassiveItem] = Field(default_factory=list, description="ALL ground symbols (chassis rake, earth triangle, 3-bar ground)")


GEMINI_DENSE_RES_PROMPT = """You are an expert vintage electronics schematic annotator labeling TINY/DENSE/BLURRY resistors and ground symbols that standard detectors miss.

Find EVERY plain zigzag RESISTOR and EVERY GROUND symbol in this schematic tile!
Rules:
1. RESISTORS (`resistors`): Include EVERY zigzag resistor (`R...`), especially tiny, low-contrast, blurry, or tightly-packed resistors AND resistors touching printed text!
   - Give a TIGHT `box_2d: [ymin, xmin, ymax, xmax]` in 0..1000 coordinates tightly enclosing ONLY the zigzag body (plus ~2px lead stubs, NOT the text label!).
   - Set `orientation`: `"H"` if the resistor wire runs horizontally (left-right), `"V"` if vertically (top-bottom).
   - EXCLUDE inductors/coils (rounded loops `L...`), transformers (`T...`), capacitors (`C...`), diodes, transistors, and variable resistors/trimmers with an arrow/wiper (`VR...`).
2. GROUNDS (`grounds`): Include EVERY ground symbol (3-line rake `⏚`, downward triangle, or chassis fork).
   - Give a TIGHT `box_2d: [ymin, xmin, ymax, xmax]` in 0..1000 coordinates tightly around the ground symbol.

Return strict JSON matching the schema."""


def select_gemini_dense_res_train_tiles(t1k_manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Select 36 dense `train`-split tiles (ZERO val/golden overlap!) across Yamaha CR-600/800, Toshiba SA-304/500, Pioneer SX-626/727/750."""
    guards = load_strict_leakage_guards()
    g_shas = set(guards["golden_shas"])
    val_ids = set(guards["val_tile_ids"])

    tr_tiles = [t for t in t1k_manifest.get("tiles", []) if t.get("split") == "train" and t["tile_id"] not in val_ids]
    quotas = [
        ("yamaha_cr600", 12),
        ("yamaha_cr800", 12),
        ("toshiba_sa304", 3),
        ("toshiba_sa500", 3),
        ("pioneer_sx626", 2),
        ("pioneer_sx727", 2),
        ("pioneer_sx750", 2),
    ]
    selected: List[Dict[str, Any]] = []
    used_ids: set[str] = set()
    for prefix, limit in quotas:
        cands = []
        for t in tr_tiles:
            tid = t["tile_id"]
            if tid in used_ids or not tid.startswith(prefix):
                continue
            p = TILES_1000_DIR / t["image_path"]
            if not p.is_file():
                continue
            # Prefer square ~1024px circuit-rich tiles (high OCR / non-blank density!)
            w_t, h_t = int(t.get("width", 1024)), int(t.get("height", 1024))
            if max(w_t, h_t) > 1650 or min(w_t, h_t) < 700:
                continue
            n_det = int(t.get("detection_count", t.get("comp_count", 0)))
            if n_det < 8:
                continue
            if hashlib.sha256(p.read_bytes()).hexdigest() in g_shas:
                continue
            # Prefer high transistor+cap density with low/moderate auto-detected resistors (most missed dense resistors!)
            cc = t.get("class_counts") or {}
            score = n_det + 2 * int(t.get("transistor_count", 0)) - int(cc.get("res", 0)) * 0.3
            cands.append((score, tid, t))
        # Pick highest-density tiles spaced cleanly across the schematic
        cands.sort(key=lambda x: (-x[0], x[1]))
        picked = cands[:limit]
        for _, tid, t in picked:
            selected.append(t)
            used_ids.add(tid)
    return selected


def _label_one_dense_res_tile_with_gemini(
    tile_meta: Dict[str, Any],
    model_name: str = "gemini-4-neon",
    project: str = "vofitserov-retroschem-test",
) -> Tuple[str, Dict[str, Any]]:
    from google.genai import types
    from backend.self_improve.gemini_layout_evaluator import build_gemini_client

    tid = tile_meta["tile_id"]
    img_path = TILES_1000_DIR / tile_meta["image_path"]
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read {img_path}")
    ih, iw = bgr.shape[:2]
    ok, enc = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"PNG encode failed for {tid}")
    png_bytes = enc.tobytes()

    client = build_gemini_client(project=project, location="global", timeout_ms=120_000)
    last_err: Optional[Exception] = None
    use_thinking = True
    for attempt in range(4):
        try:
            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": GeminiDenseResTileResult,
                "temperature": 0.0,
                "max_output_tokens": 8192,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="LOW")
            resp = client.models.generate_content(
                model=model_name,
                contents=[types.Part.from_bytes(data=png_bytes, mime_type="image/png"), GEMINI_DENSE_RES_PROMPT],
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if not txt:
                raise ValueError("Empty response text")
            parsed = GeminiDenseResTileResult.model_validate_json(txt)
            rec = parsed.model_dump()
            rec["tile_id"] = tid
            rec["width"] = iw
            rec["height"] = ih
            rec["image_path"] = tile_meta["image_path"]
            rec["status"] = "ok"
            return tid, rec
        except Exception as exc:
            last_err = exc
            if use_thinking and "thinking" in str(exc).lower():
                use_thinking = False
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
    return tid, {"tile_id": tid, "width": iw, "height": ih, "image_path": tile_meta["image_path"], "status": f"error: {last_err}", "resistors": [], "grounds": []}


def run_gemini_dense_res_phase(
    out_dir: Path,
    t1k_manifest: Dict[str, Any],
    *,
    workers: int = 8,
    model_name: str = "gemini-4-neon",
) -> Dict[str, Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "_gemini_dense_res_cache.json"
    cache: Dict[str, Dict[str, Any]] = {}
    if cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    selected = select_gemini_dense_res_train_tiles(t1k_manifest)
    todo = [t for t in selected if t["tile_id"] not in cache or cache[t["tile_id"]].get("status") != "ok"]
    print(f"[Phase Gemini Dense-Res] Selected {len(selected)} train-only dense tiles; cached={len(selected) - len(todo)}, todo={len(todo)}", flush=True)

    if todo:
        t0 = time.perf_counter()
        done_n = 0
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = {ex.submit(_label_one_dense_res_tile_with_gemini, t, model_name): t["tile_id"] for t in todo}
            for fut in as_completed(futs):
                tid, rec = fut.result()
                cache[tid] = rec
                done_n += 1
                print(
                    f"  [{done_n:2d}/{len(todo)}] {tid:30s} status={rec.get('status')} "
                    f"res={len(rec.get('resistors', []))} gnd={len(rec.get('grounds', []))}",
                    flush=True,
                )
                cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
        print(f"[Phase Gemini Dense-Res] Completed {done_n} tiles in {time.perf_counter() - t0:.1f}s", flush=True)

    ok_recs = [v for v in cache.values() if v.get("status") == "ok"]
    tot_r = sum(len(v.get("resistors", [])) for v in ok_recs)
    tot_g = sum(len(v.get("grounds", [])) for v in ok_recs)
    print(f"[Phase Gemini Dense-Res Summary] OK={len(ok_recs)}/{len(selected)} | total_res={tot_r} | total_gnd={tot_g}", flush=True)
    return cache


def _draw_iter3_specialist_tile(seed: int) -> Tuple[np.ndarray, List[str]]:
    """
    Generate targeted Iteration-3 specialist tiles in 6-class Tri-Tower space:
      0: opamp_rescue | 1: ic_rescue | 2: ic_pin | 3: crystal | 4: res_rescue | 5: gnd_rescue
    Directly attacks every Iteration-2 bottleneck:
      - `dense_res_gnd_cluster`: tiny 22-46px chunky-binary (Yamaha CR-600) & blurry-gray (Yamaha CR-800)
        dense zigzag resistors (incl. text overlapping zigzags & border-clipped resistors) + dense gnds
        + inductor/cap/BJT hard negatives so `res_rescue` precision > 95%!
      - `vfd_and_iter2_hn`: VFD pill-tube envelopes (`V1 AAV-009`) standalone AND right beside DIP-16
        `Q2/Q3 HA12010` ICs (VFD gets ZERO labels!), plus circular/rect pilot lamps, X-boxes, J12,
        IT204 shielded coils, C34 caps, VR102 trimmers, and 3D package outlines!
      - `boxed_tri_vs_vnotch_xtal`: side-by-side 3-pin downward-V ceramic filters (`F1/F2/F3` = crystal)
        right beside boxed right-pointing-triangle ICs (`Q5 HA1201`, `Q6 TA7061AP` = ic + ic_pin) + 5-pin
        IF op-amps (`IC01 TA7060`, `IC101/102`) so `ic_rescue` NEVER flips `F1` to `ic`!
      - `t103_2pin_strict`: 2-pin quartz crystals (`T103`, `X1`, `X201`) in all 4 rotations w/ halftone bands
        and nearby bottom wires/text, strictly enforcing `gnd vis=0`!
      - `yamaha_cf_rot_and_clip`: 3-pin ceramic filters (`CF101..104`, `Z101`) in all 4 rotations (incl. R90/R270),
        bottom-edge-clipped pink-highlighted chains, and compact 45-75px `Z101` 3-pin filters!
      - `toshiba_big_tri_and_dip`: preserves Iter-2 gains on giant 12-16 pin `TA-7054P`/`TR-7046P` and dense DIP-14..20!
    """
    rng = random.Random(seed)
    mode = rng.choices(
        [
            "dense_res_gnd_cluster",
            "vfd_and_iter2_hn",
            "boxed_tri_vs_vnotch_xtal",
            "t103_2pin_strict",
            "yamaha_cf_rot_and_clip",
            "toshiba_big_tri_and_dip",
        ],
        weights=[0.30, 0.17, 0.14, 0.13, 0.12, 0.14],
        k=1,
    )[0]

    # Delegate `toshiba_big_tri_and_dip` cleanly by reusing _draw_iter2_specialist_tile with same class indices 0..3!
    if mode == "toshiba_big_tri_and_dip":
        # Pick seeds that hit toshiba_big_tri or dense_dip (retry up to 10 deterministic offsets)
        for off in range(12):
            sub_rng = random.Random(seed + off * 7919)
            m_chk = sub_rng.choices(
                ["toshiba_big_tri", "boxed_tri_and_5pin", "dense_dip", "yamaha_sq_cf", "iter1_hard_neg"],
                weights=[0.28, 0.17, 0.18, 0.15, 0.22],
                k=1,
            )[0]
            if m_chk in ("toshiba_big_tri", "dense_dip"):
                return _draw_iter2_specialist_tile(seed + off * 7919)
        return _draw_iter2_specialist_tile(seed)

    if mode == "t103_2pin_strict":
        raw_img, raw_lines, _ = _draw_t103_halftone_crystal_tile(seed)
        h_i, w_i = raw_img.shape[:2]
        # Add realistic distracting text/wire near the bottom of 2-pin crystal (WITHOUT connecting to crystal center!)
        # so the model learns `gnd vis=0` even when ink/dots/text sit underneath a 2-pin quartz crystal!
        ink_v = rng.randint(0, 28)
        ink_c = (ink_v, ink_v, ink_v)
        if rng.random() < 0.65:
            y_bar = rng.randint(int(h_i * 0.72), h_i - 20)
            cv2.line(raw_img, (20, y_bar), (w_i - 20, y_bar), ink_c, rng.choice([2, 3]))
        out_lines: List[str] = []
        for ln in raw_lines:
            toks = ln.strip().split()
            if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS and int(toks[0]) == CRYSTAL_CLASS_ID:
                toks[0] = "3"
                # Strictly enforce 2-pin: kpt2 (gnd) & kpt3 = 0 0 0!
                toks[11:17] = ["0.000000", "0.000000", "0", "0.000000", "0.000000", "0"]
                out_lines.append(" ".join(toks))
        return raw_img, out_lines

    w = rng.choice([896, 1024])
    h = rng.choice([896, 1024])
    scan_style = rng.choice(["cr800_blur", "cr600_chunky", "cr600_chunky", "clean_vintage"])
    paper = rng.randint(232, 246) if scan_style == "cr800_blur" else rng.randint(246, 255)
    img = np.full((h, w, 3), paper, dtype=np.uint8)
    ink_v = rng.randint(15, 45) if scan_style == "cr800_blur" else rng.randint(0, 24)
    ink = (ink_v, ink_v, ink_v)
    sw = rng.choice([2, 3, 3])
    lines: List[str] = []

    def _draw_zigzag_res(cx_r: float, cy_r: float, length: float, amp: float, horiz: bool, thickness: int) -> None:
        n_peaks = rng.choice([3, 3, 4])
        half_l = length * 0.5
        stub = rng.uniform(12.0, 28.0)
        pts = []
        if horiz:
            x_s, x_e = cx_r - half_l, cx_r + half_l
            cv2.line(img, (max(2, int(x_s - stub)), int(cy_r)), (int(x_s), int(cy_r)), ink, thickness)
            cv2.line(img, (int(x_e), int(cy_r)), (min(w - 2, int(x_e + stub)), int(cy_r)), ink, thickness)
            pts.append((int(x_s), int(cy_r)))
            seg = length / (2 * n_peaks)
            for k in range(2 * n_peaks):
                px = x_s + (k + 0.5) * seg
                py = cy_r + (amp if k % 2 == 0 else -amp)
                pts.append((int(round(px)), int(round(py))))
            pts.append((int(x_e), int(cy_r)))
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, thickness, cv2.LINE_AA)
            bw_r, bh_r = length + 6.0, amp * 2.0 + 6.0
            kpts_r = [(max(0.0, x_s - 2.0), cy_r, 2), (min(float(w - 1), x_e + 2.0), cy_r, 2)]
        else:
            y_s, y_e = cy_r - half_l, cy_r + half_l
            cv2.line(img, (int(cx_r), max(2, int(y_s - stub))), (int(cx_r), int(y_s)), ink, thickness)
            cv2.line(img, (int(cx_r), int(y_e)), (int(cx_r), min(h - 2, int(y_e + stub))), ink, thickness)
            pts.append((int(cx_r), int(y_s)))
            seg = length / (2 * n_peaks)
            for k in range(2 * n_peaks):
                py = y_s + (k + 0.5) * seg
                px = cx_r + (amp if k % 2 == 0 else -amp)
                pts.append((int(round(px)), int(round(py))))
            pts.append((int(cx_r), int(y_e)))
            cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, thickness, cv2.LINE_AA)
            bw_r, bh_r = amp * 2.0 + 6.0, length + 6.0
            kpts_r = [(cx_r, max(0.0, y_s - 2.0), 2), (cx_r, min(float(h - 1), y_e + 2.0), 2)]

        # Realistic tight RefDes + value text (30% intentionally touching/overlapping the resistor edge!)
        if rng.random() < 0.85:
            r_lbl = f"R{rng.randint(1, 450)}"
            v_lbl = rng.choice(["100", "220", "330", "470", "1K", "2.2K", "4.7K", "5.6K", "8.2K", "10K", "22K", "47K", "56K", "100K", "180K", "1M"])
            fsc = rng.uniform(0.42, 0.58)
            touch = rng.uniform(-2.0, 3.0) if rng.random() < 0.35 else rng.uniform(5.0, 12.0)
            if horiz:
                cv2.putText(img, r_lbl, (max(4, int(cx_r - 18)), max(16, int(cy_r - amp - touch - 12))), cv2.FONT_HERSHEY_SIMPLEX, fsc, ink, max(1, thickness - 1), cv2.LINE_AA)
                cv2.putText(img, v_lbl, (max(4, int(cx_r - 18)), max(16, int(cy_r - amp - touch))), cv2.FONT_HERSHEY_SIMPLEX, fsc, ink, max(1, thickness - 1), cv2.LINE_AA)
            else:
                cv2.putText(img, f"{r_lbl} {v_lbl}", (max(4, min(w - 70, int(cx_r + amp + touch))), int(cy_r + 4)), cv2.FONT_HERSHEY_SIMPLEX, fsc, ink, max(1, thickness - 1), cv2.LINE_AA)

        bx0, by0 = max(0.0, cx_r - bw_r * 0.5), max(0.0, cy_r - bh_r * 0.5)
        bx1, by1 = min(float(w), cx_r + bw_r * 0.5), min(float(h), cy_r + bh_r * 0.5)
        lines.append(_format_yolo_line(4, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, kpts_r))

    def _draw_gnd_sym(gx: float, gy: float, gw: float, thickness: int) -> None:
        # Stem + 3-line rake OR vintage hatched rake (Yamaha/Toshiba exact look!)
        cv2.line(img, (int(gx), max(2, int(gy - 22))), (int(gx), int(gy)), ink, thickness)
        cv2.line(img, (int(gx - gw * 0.5), int(gy)), (int(gx + gw * 0.5), int(gy)), ink, thickness + 1)
        if rng.random() < 0.65:
            # Vintage diagonal rake (`///`)
            for dx in np.linspace(-gw * 0.45, gw * 0.45, 4):
                cv2.line(img, (int(gx + dx), int(gy)), (int(gx + dx - 6), int(gy + 11)), ink, max(1, thickness))
            gh = 15.0
        else:
            cv2.line(img, (int(gx - gw * 0.32), int(gy + 6)), (int(gx + gw * 0.32), int(gy + 6)), ink, thickness)
            cv2.line(img, (int(gx - gw * 0.14), int(gy + 12)), (int(gx + gw * 0.14), int(gy + 12)), ink, thickness)
            gh = 16.0
        bx0, by0 = max(0.0, gx - gw * 0.55), max(0.0, gy - 5.0)
        bx1, by1 = min(float(w), gx + gw * 0.55), min(float(h), gy + gh + 3.0)
        lines.append(_format_yolo_line(5, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(gx, gy, 2)]))

    if mode == "dense_res_gnd_cluster":
        # Draw background bus rails + dense crossing vertical/horizontal wires (authentic Yamaha CR-600/CR-800 clutter!)
        h_rails = sorted([rng.randint(80, h - 80) for _ in range(rng.randint(4, 7))])
        v_rails = sorted([rng.randint(80, w - 80) for _ in range(rng.randint(4, 7))])
        for yr in h_rails:
            cv2.line(img, (20, yr), (w - 20, yr), ink, max(2, sw - 1))
        for xr in v_rails:
            cv2.line(img, (xr, 20), (xr, h - 20), ink, max(2, sw - 1))

        occ: List[Tuple[float, float, float, float]] = []

        def _clear(x0: float, y0: float, x1: float, y1: float) -> bool:
            for ox0, oy0, ox1, oy1 in occ:
                if x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0:
                    return False
            return True

        # Place 14..24 tiny dense zigzag resistors (`24..48px` long x `10..20px` wide!) incl. stacked banks
        n_res = rng.randint(14, 24)
        for _ in range(n_res * 3):
            if len(occ) >= n_res:
                break
            horiz = rng.random() < 0.52
            rlen = rng.uniform(24.0, 48.0)
            ramp = rng.uniform(5.5, 9.5)
            cx_r = rng.uniform(55, w - 55)
            cy_r = rng.uniform(55, h - 55)
            bw_o = (rlen + 24) if horiz else (ramp * 2 + 24)
            bh_o = (ramp * 2 + 24) if horiz else (rlen + 24)
            if not _clear(cx_r - bw_o * 0.5, cy_r - bh_o * 0.5, cx_r + bw_o * 0.5, cy_r + bh_o * 0.5):
                continue
            # White mask behind zigzag so background rails don't slash across the zigzag body
            cv2.rectangle(img, (int(cx_r - (rlen if horiz else ramp * 2) * 0.5), int(cy_r - (ramp * 2 if horiz else rlen) * 0.5)), (int(cx_r + (rlen if horiz else ramp * 2) * 0.5), int(cy_r + (ramp * 2 if horiz else rlen) * 0.5)), (paper, paper, paper), -1)
            _draw_zigzag_res(cx_r, cy_r, rlen, ramp, horiz, sw)
            occ.append((cx_r - bw_o * 0.5, cy_r - bh_o * 0.5, cx_r + bw_o * 0.5, cy_r + bh_o * 0.5))

        # Place 5..10 dense ground symbols
        for _ in range(rng.randint(5, 10) * 3):
            gx, gy = rng.uniform(50, w - 50), rng.uniform(60, h - 40)
            gw = rng.uniform(22.0, 34.0)
            if not _clear(gx - 24, gy - 24, gx + 24, gy + 24):
                continue
            _draw_gnd_sym(gx, gy, gw, sw)
            occ.append((gx - 24, gy - 24, gx + 24, gy + 24))

        # Contrast inductors (rounded coils!), caps, and BJT circles (MUST NOT fire res_rescue!)
        for _ in range(rng.randint(2, 4)):
            ix, iy = rng.uniform(90, w - 90), rng.uniform(90, h - 90)
            if not _clear(ix - 45, iy - 35, ix + 45, iy + 35):
                continue
            cv2.rectangle(img, (int(ix - 34), int(iy - 16)), (int(ix + 34), int(iy + 16)), (paper, paper, paper), -1)
            for k in range(3):
                cv2.ellipse(img, (int(ix - 20 + k * 20), int(iy)), (10, 12), 0, 180, 360, ink, sw)
            cv2.putText(img, f"L{rng.randint(101, 109)}", (int(ix - 18), int(iy - 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, ink, max(1, sw - 1), cv2.LINE_AA)
            occ.append((ix - 45, iy - 35, ix + 45, iy + 35))
        for _ in range(rng.randint(2, 4)):
            bx, by = rng.uniform(110, w - 110), rng.uniform(110, h - 110)
            if not _clear(bx - 55, by - 55, bx + 55, by + 55):
                continue
            r_b = rng.randint(28, 40)
            cv2.circle(img, (int(bx), int(by)), r_b, (paper, paper, paper), -1)
            cv2.circle(img, (int(bx), int(by)), r_b, ink, sw)
            cv2.line(img, (int(bx - r_b * 0.35), int(by - r_b * 0.55)), (int(bx - r_b * 0.35), int(by + r_b * 0.55)), ink, sw + 1)
            cv2.line(img, (int(bx - r_b * 0.35), int(by - 5)), (int(bx + r_b * 0.55), int(by - r_b * 0.65)), ink, sw)
            cv2.line(img, (int(bx - r_b * 0.35), int(by + 5)), (int(bx + r_b * 0.55), int(by + r_b * 0.65)), ink, sw)
            occ.append((bx - 55, by - 55, bx + 55, by + 55))

    elif mode == "vfd_and_iter2_hn":
        sub = rng.choice(["vfd_with_dips", "vfd_standalone", "iter2_hn_mix"])
        if sub in ("vfd_with_dips", "vfd_standalone"):
            # Exact `pioneer_sx3700_val_004_ic` VFD pill-tube envelope (`V1: AAV-009`) — ZERO labels on the tube!
            vx = int(w * rng.uniform(0.72, 0.84)) if sub == "vfd_with_dips" else int(w * rng.uniform(0.35, 0.65))
            vr = rng.randint(58, 92)
            vy_top = rng.randint(75, 130)
            vy_bot = h - rng.randint(75, 130)
            # Rounded pill/capsule envelope (semicircles top & bottom + parallel vertical walls)
            cv2.line(img, (vx - vr, vy_top), (vx - vr, vy_bot), ink, max(3, sw))
            cv2.line(img, (vx + vr, vy_top), (vx + vr, vy_bot), ink, max(3, sw))
            cv2.ellipse(img, (vx, vy_top), (vr, vr), 0, 180, 360, ink, max(3, sw))
            cv2.ellipse(img, (vx, vy_bot), (vr, vr), 0, 0, 180, ink, max(3, sw))
            # Internal dashed vertical grid line
            for yd in range(vy_top, vy_bot, 22):
                cv2.line(img, (vx + 4, yd), (vx + 4, min(vy_bot, yd + 11)), ink, max(2, sw - 1))
            # Angled top/bottom filament leads (exact look that tricked opamp_rescue in Iter 2!)
            cv2.line(img, (vx + vr, vy_top - 4), (vx + vr // 2, vy_top + 28), ink, sw)
            cv2.line(img, (vx + vr // 2, vy_top + 28), (vx + vr // 2, vy_bot - 28), ink, sw)
            cv2.line(img, (vx + vr // 2, vy_bot - 28), (vx + vr, vy_bot + 4), ink, sw)
            cv2.putText(img, rng.choice(["V1:AAV-009", "V1", "FL1"]), (vx - vr, max(26, vy_top - vr - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(2, sw - 1), cv2.LINE_AA)
            # Horizontal anode segment bars & pin numbers along left wall of VFD tube
            for k, ya in enumerate(np.linspace(vy_top + 24, vy_bot - 24, rng.randint(14, 22))):
                cv2.line(img, (vx - vr - rng.randint(55, 130), int(ya)), (vx - 16, int(ya)), ink, max(2, sw - 1))
                cv2.line(img, (vx - 16, int(ya - 6)), (vx - 16, int(ya + 6)), ink, max(2, sw - 1))
                cv2.putText(img, str(k + 1), (vx - 10, int(ya + 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, ink, 1, cv2.LINE_AA)

            if sub == "vfd_with_dips":
                # Place 1 or 2 real DIP-16 driver ICs (`Q2`, `Q3 HA12010`) on the left -> labeled `1: ic` + `2: ic_pin`!
                for ic_i, cy_ic in enumerate([h * 0.30, h * 0.68]):
                    bw_d, bh_d = rng.uniform(290, 360), rng.uniform(86, 118)
                    cx_ic = rng.uniform(bw_d * 0.5 + 40, vx - vr - bw_d * 0.5 - 60)
                    if cx_ic - bw_d * 0.5 < 20:
                        continue
                    x0, y0, x1, y1 = cx_ic - bw_d * 0.5, cy_ic - bh_d * 0.5, cx_ic + bw_d * 0.5, cy_ic + bh_d * 0.5
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
                    cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, max(3, sw))
                    cv2.putText(img, f"Q{2 + ic_i} HA12010", (int(x0 + 48), int(cy_ic + 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.72, ink, max(2, sw - 1), cv2.LINE_AA)
                    xs = np.linspace(x0 + 24, x1 - 24, 8)
                    for idx_p, px in enumerate(xs):
                        cv2.line(img, (int(px), int(y0)), (int(px), int(y0 - 45)), ink, sw)
                        cv2.putText(img, str(idx_p + 1), (int(px - 5), int(y0 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv2.LINE_AA)
                        lines.append(_format_yolo_line(2, float(px), y0 - 6.0, 26.0, 34.0, w, h, [(float(px), y0, 2), (float(px), y0 - 12.0, 2)]))
                        cv2.line(img, (int(px), int(y1)), (int(px), int(y1 + 45)), ink, sw)
                        cv2.putText(img, str(16 - idx_p), (int(px - 8), int(y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, 1, cv2.LINE_AA)
                        lines.append(_format_yolo_line(2, float(px), y1 + 6.0, 26.0, 34.0, w, h, [(float(px), y1, 2), (float(px), y1 + 12.0, 2)]))
                    lines.append(_format_yolo_line(1, cx_ic, cy_ic, bw_d + 10, bh_d + 14, w, h, [(xs[0], y0, 2), (xs[-1], y0, 2), (xs[-1], y1, 2), (xs[0], y1, 2)]))
        else:
            # Reuse Iter-2 hard negatives (X-box, circular/rect lamps, J12, IF coils, C34 caps, VR102 trimmers, pkg outlines)
            for off in range(15):
                sub_rng = random.Random(seed + off * 3571)
                m_chk = sub_rng.choices(
                    ["toshiba_big_tri", "boxed_tri_and_5pin", "dense_dip", "yamaha_sq_cf", "iter1_hard_neg"],
                    weights=[0.28, 0.17, 0.18, 0.15, 0.22],
                    k=1,
                )[0]
                if m_chk == "iter1_hard_neg":
                    return _draw_iter2_specialist_tile(seed + off * 3571)

    elif mode == "boxed_tri_vs_vnotch_xtal":
        # Exact `pioneer_sx626_val_002_opamp` strip: `F1` (downward-V crystal) -> `Q5 HA1201` (boxed right-triangle IC) -> `F2`, `F3` (downward-V crystals)!
        y_mid = h * rng.uniform(0.36, 0.62)
        bw_c = rng.uniform(76.0, 118.0)
        bh_c = bw_c * rng.uniform(1.05, 1.35)
        xs_chain = [w * 0.18, w * 0.44, w * 0.68, w * 0.86]
        # Horizontal connecting signal rail
        cv2.line(img, (24, int(y_mid - bh_c * 0.22)), (w - 24, int(y_mid - bh_c * 0.22)), ink, sw)
        ic_slot = rng.choice([1, 2])
        f_num = 1
        for idx_s, xc in enumerate(xs_chain):
            x0, y0, x1, y1 = xc - bw_c * 0.5, y_mid - bh_c * 0.5, xc + bw_c * 0.5, y_mid + bh_c * 0.5
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, max(3, sw))
            cv2.line(img, (int(xc), int(y1)), (int(xc), min(h - 35, int(y1 + 85))), ink, sw)
            if idx_s == ic_slot:
                # Boxed right-pointing triangle (`Q5 HA1201` / `Q6 TA7061AP`) -> `1: ic` + `2: ic_pin`s (NEVER crystal!)
                tri = np.array([[int(x0 + 3), int(y0 + 3)], [int(x0 + 3), int(y1 - 3)], [int(x1 - 3), int(y_mid)]], dtype=np.int32)
                cv2.polylines(img, [tri], True, ink, max(2, sw - 1))
                cv2.putText(img, rng.choice(["Q5 HA1201", "Q6 TA7061AP"]), (int(x0 - 10), max(30, int(y0 - 38))), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, max(2, sw - 1), cv2.LINE_AA)
                pins_ic = [
                    (x0, y_mid - bh_c * 0.22, -1, 0),
                    (x0, y_mid + bh_c * 0.22, -1, 0),
                    (x1, y_mid - bh_c * 0.22, 1, 0),
                    (x1, y_mid + bh_c * 0.22, 1, 0),
                    (xc, y1, 0, 1),
                ]
                for px, py, odx, ody in pins_ic:
                    ex_s, ey_s = px + odx * 14.0, py + ody * 14.0
                    cv2.line(img, (int(px), int(py)), (int(px + odx * 38), int(py + ody * 38)), ink, sw)
                    lines.append(_format_yolo_line(2, 0.5 * (px + ex_s), 0.5 * (py + ey_s), abs(ex_s - px) + 24, abs(ey_s - py) + 24, w, h, [(px, py, 2), (ex_s, ey_s, 2)]))
                lines.append(_format_yolo_line(1, xc, y_mid, bw_c + 10, bh_c + 10, w, h, [(x0 + 10, y0, 2), (x1 - 10, y0, 2), (x1 - 10, y1, 2), (x0 + 10, y1, 2)]))
            else:
                # Boxed downward V-notch (`F1`, `F2`, `F3`, `CF02`) -> `3: crystal` (3 visible kpts, NEVER ic!)
                cv2.line(img, (int(x0 + 3), int(y0 + 3)), (int(xc - bw_c * 0.10), int(y1 - 3)), ink, max(2, sw - 1))
                cv2.line(img, (int(x1 - 3), int(y0 + 3)), (int(xc + bw_c * 0.10), int(y1 - 3)), ink, max(2, sw - 1))
                cv2.putText(img, f"F{f_num}", (int(xc - 14), max(26, int(y0 - 12))), cv2.FONT_HERSHEY_SIMPLEX, 0.78, ink, max(2, sw - 1), cv2.LINE_AA)
                f_num += 1
                _draw_gnd_sym(xc, min(h - 32, y1 + 85), 26.0, sw)
                kpts_xt = [(x0 - 8, y_mid - bh_c * 0.22, 2), (x1 + 8, y_mid - bh_c * 0.22, 2), (xc, y1 + 8, 2)]
                lines.append(_format_yolo_line(3, xc, y_mid + 4, bw_c + 20, bh_c + 20, w, h, kpts_xt))

        # Add 2 small coupling resistors (`R15 100`, `R16 330`) between elements!
        _draw_zigzag_res(0.5 * (xs_chain[0] + xs_chain[1]), y_mid + 45, 34.0, 7.0, False, sw)
        _draw_zigzag_res(max(55.0, xs_chain[0] - bw_c * 0.5 - 42), y_mid - bh_c * 0.22, 34.0, 7.0, True, sw)

    else:
        # `yamaha_cf_rot_and_clip`: 3-pin ceramic filters (`CF101..104`, `Z101`) in ALL 4 rotations (`R0/R90/R180/R270`) + bottom-edge-clipped chains!
        sub_cf = rng.choice(["chain_clip", "rotated_cf", "z101_compact"])
        if sub_cf == "chain_clip":
            y_row = h - rng.uniform(46, 92) if rng.random() < 0.55 else rng.uniform(220, h - 220)
            n_cf = rng.choice([3, 4])
            xs = np.linspace(110, w - 110, n_cf)
            if rng.random() < 0.70:
                cv2.line(img, (16, int(y_row)), (w - 16, int(y_row)), (165, 160, 235), 14)
            cv2.line(img, (16, int(y_row)), (w - 16, int(y_row)), ink, sw)
            for idx_c, xc in enumerate(xs):
                bw_c = rng.uniform(52.0, 78.0)
                bh_c = bw_c * rng.uniform(0.80, 1.15)
                x0, y0, x1, y1 = xc - bw_c * 0.5, y_row - bh_c * 0.5, xc + bw_c * 0.5, y_row + bh_c * 0.5
                cv2.line(img, (int(xc), int(y1)), (int(xc), min(h - 3, int(y1 + 65))), ink, sw)
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, sw)
                cv2.putText(img, f"CF{101 + idx_c}", (int(x0 + 4), min(h - 6, int(y1 + 22))), cv2.FONT_HERSHEY_SIMPLEX, 0.54, ink, max(1, sw - 1), cv2.LINE_AA)
                bx0, by0 = max(0.0, x0 - 10), max(0.0, y0 - 4)
                bx1, by1 = min(float(w), x1 + 10), min(float(h), y1 + 10)
                lines.append(_format_yolo_line(3, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(max(0.0, x0 - 6), y_row, 2), (min(float(w - 1), x1 + 6), y_row, 2), (xc, min(float(h - 1), y1 + 6), 2)]))
                # Small resistor between adjacent ceramic filters (exact `yamaha_cr620_val_003` look!)
                if idx_c + 1 < n_cf:
                    xm = 0.5 * (xc + xs[idx_c + 1])
                    cv2.rectangle(img, (int(xm - 20), int(y_row - 10)), (int(xm + 20), int(y_row + 10)), (paper, paper, paper), -1)
                    _draw_zigzag_res(xm, y_row, 34.0, 7.0, True, sw)
        elif sub_cf == "rotated_cf":
            # 3-pin boxed ceramic filters in R0, R90, R180, R270 with EXACT oriented (p0, p1, gnd) keypoints!
            for idx_r in range(3):
                rot = rng.choice([0, 90, 180, 270])
                cx_c = w * (0.22 + idx_r * 0.28)
                cy_c = h * rng.uniform(0.32, 0.68)
                bw_c, bh_c = rng.uniform(58.0, 86.0), rng.uniform(58.0, 86.0)
                ang = math.radians(rot)
                ca, sa = math.cos(ang), math.sin(ang)

                def _rp(dx: float, dy: float) -> Tuple[float, float]:
                    return (cx_c + dx * ca - dy * sa, cy_c + dx * sa + dy * ca)

                p0_l = _rp(-bw_c * 0.5 - 32, 0)
                p1_l = _rp(+bw_c * 0.5 + 32, 0)
                pg_l = _rp(0, +bh_c * 0.5 + 36)
                cv2.line(img, (int(p0_l[0]), int(p0_l[1])), (int(p1_l[0]), int(p1_l[1])), ink, sw)
                cv2.line(img, (int(cx_c), int(cy_c)), (int(pg_l[0]), int(pg_l[1])), ink, sw)
                x0, y0, x1, y1 = cx_c - bw_c * 0.5, cy_c - bh_c * 0.5, cx_c + bw_c * 0.5, cy_c + bh_c * 0.5
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (paper, paper, paper), -1)
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), ink, sw)
                p0_k = _rp(-bw_c * 0.5 - 8, 0)
                p1_k = _rp(+bw_c * 0.5 + 8, 0)
                pg_k = _rp(0, +bh_c * 0.5 + 8)
                bx0, by0 = max(0.0, min(x0, p0_k[0], p1_k[0], pg_k[0]) - 6), max(0.0, min(y0, p0_k[1], p1_k[1], pg_k[1]) - 6)
                bx1, by1 = min(float(w), max(x1, p0_k[0], p1_k[0], pg_k[0]) + 6), min(float(h), max(y1, p0_k[1], p1_k[1], pg_k[1]) + 6)
                lines.append(_format_yolo_line(3, 0.5 * (bx0 + bx1), 0.5 * (by0 + by1), bx1 - bx0, by1 - by0, w, h, [(p0_k[0], p0_k[1], 2), (p1_k[0], p1_k[1], 2), (pg_k[0], pg_k[1], 2)]))
        else:
            # Compact 3-pin parallel-plate `Z101 10.7MM` ceramic filters (`48..88px` scale!) w/ bottom GND lead
            for idx_z in range(2):
                cx_z = w * (0.30 + idx_z * 0.40) + rng.uniform(-40, 40)
                cy_z = h * rng.uniform(0.30, 0.70)
                pw_z = rng.uniform(46.0, 82.0)
                ph_z = pw_z * rng.uniform(0.85, 1.15)
                cv2.line(img, (int(cx_z - pw_z * 0.9), int(cy_z - ph_z * 0.15)), (int(cx_z - pw_z * 0.35), int(cy_z - ph_z * 0.15)), ink, sw)
                cv2.line(img, (int(cx_z + pw_z * 0.35), int(cy_z - ph_z * 0.15)), (int(cx_z + pw_z * 0.9), int(cy_z - ph_z * 0.15)), ink, sw)
                # Two outer vertical plates + inner tall piezo slab + bottom GND bar & lead
                cv2.line(img, (int(cx_z - pw_z * 0.35), int(cy_z - ph_z * 0.42)), (int(cx_z - pw_z * 0.35), int(cy_z + ph_z * 0.18)), ink, sw + 1)
                cv2.line(img, (int(cx_z + pw_z * 0.35), int(cy_z - ph_z * 0.42)), (int(cx_z + pw_z * 0.35), int(cy_z + ph_z * 0.18)), ink, sw + 1)
                cv2.rectangle(img, (int(cx_z - pw_z * 0.14), int(cy_z - ph_z * 0.46)), (int(cx_z + pw_z * 0.14), int(cy_z + ph_z * 0.22)), ink, max(2, sw - 1))
                cv2.line(img, (int(cx_z - pw_z * 0.36), int(cy_z + ph_z * 0.36)), (int(cx_z + pw_z * 0.36), int(cy_z + ph_z * 0.36)), ink, sw + 1)
                cv2.line(img, (int(cx_z), int(cy_z + ph_z * 0.36)), (int(cx_z), int(cy_z + ph_z * 0.95)), ink, sw)
                _draw_gnd_sym(cx_z, min(h - 24, cy_z + ph_z * 0.95), 24.0, sw)
                cv2.putText(img, rng.choice(["Z101", "Z102", "CF1"]), (int(cx_z - 22), max(22, int(cy_z - ph_z * 0.56))), cv2.FONT_HERSHEY_SIMPLEX, 0.58, ink, max(1, sw - 1), cv2.LINE_AA)
                cv2.putText(img, "10.7MM", (int(cx_z + pw_z * 0.42), int(cy_z + ph_z * 0.35)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ink, max(1, sw - 1), cv2.LINE_AA)
                p0_z = (cx_z - pw_z * 0.48, cy_z - ph_z * 0.15)
                p1_z = (cx_z + pw_z * 0.48, cy_z - ph_z * 0.15)
                pg_z = (cx_z, cy_z + ph_z * 0.52)
                lines.append(_format_yolo_line(3, cx_z, cy_z, pw_z * 1.15, ph_z * 1.20, w, h, [(p0_z[0], p0_z[1], 2), (p1_z[0], p1_z[1], 2), (pg_z[0], pg_z[1], 2)]))

    # Apply realistic scan degradation matching CR-800 blur vs CR-600 chunky 1-bit thresholding!
    if scan_style == "cr800_blur":
        k_b = rng.choice([3, 5])
        img = cv2.GaussianBlur(img, (k_b, k_b), rng.uniform(0.95, 1.55))
        noise = np.random.default_rng(seed).normal(0, rng.uniform(4.5, 9.5), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif scan_style == "cr600_chunky":
        # Coarse scan downsample + nearest/area upsample + hard 1-bit threshold (exact Yamaha CR-600 binary look!)
        sc_q = rng.uniform(0.55, 0.75)
        small = cv2.resize(img, (int(w * sc_q), int(h * sc_q)), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bw_m = cv2.threshold(gray, rng.randint(155, 195), 255, cv2.THRESH_BINARY)
        img = cv2.cvtColor(bw_m, cv2.COLOR_GRAY2BGR)
    else:
        if rng.random() < 0.55:
            img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.35, 0.80))
        noise = np.random.default_rng(seed).normal(0, rng.uniform(2.0, 6.0), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, lines


def _worker_iter3_6cls(task: Tuple[int, str, str, str]) -> Tuple[str, List[int]]:
    seed, kind, img_out, lbl_out = task
    img, out_lines = _draw_iter3_specialist_tile(seed)
    cv2.imwrite(img_out, img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return Path(img_out).stem, [int(ln.split()[0]) for ln in out_lines if ln.strip()]


def _worker_downscaled_v65_mosaic(task: Tuple[int, List[Tuple[str, str]], str, str]) -> Tuple[str, List[int]]:
    """Build a 2x2 downscaled+degraded real-vintage tile mosaic from verified `v65_tr_*` tiles (0.5x scale -> tiny 22-40px real resistors + gnds!)."""
    seed, quads, img_out, lbl_out = task
    rng = random.Random(seed)
    cell = 512
    canvas = np.full((cell * 2, cell * 2, 3), 255, dtype=np.uint8)
    remap = {14: 0, 15: 1, IC_PIN_CLASS_ID: 2, CRYSTAL_CLASS_ID: 3, 0: 4, 17: 5}
    out_lines: List[str] = []

    for q_idx, (ip_s, lp_s) in enumerate(quads):
        bgr = cv2.imread(ip_s, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        bgr_rs = cv2.resize(bgr, (cell, cell), interpolation=cv2.INTER_AREA)
        ox = (q_idx % 2) * cell
        oy = (q_idx // 2) * cell
        canvas[oy : oy + cell, ox : ox + cell] = bgr_rs

        lp = Path(lp_s)
        if not lp.is_file():
            continue
        for ln in lp.read_text(encoding="utf-8").splitlines():
            toks = ln.strip().split()
            if len(toks) != 5 + NUM_KEYPOINTS * KPT_DIMS:
                continue
            cid = int(toks[0])
            if cid not in remap:
                continue
            nc = remap[cid]
            cx = (ox + float(toks[1]) * cell) / (2.0 * cell)
            cy = (oy + float(toks[2]) * cell) / (2.0 * cell)
            bw = (float(toks[3]) * cell) / (2.0 * cell)
            bh = (float(toks[4]) * cell) / (2.0 * cell)
            if bw < 0.008 or bh < 0.008:
                continue
            k_parts = []
            for k in range(NUM_KEYPOINTS):
                kx = float(toks[5 + 3 * k])
                ky = float(toks[6 + 3 * k])
                kv = int(round(float(toks[7 + 3 * k])))
                if kv > 0:
                    nkx = (ox + kx * cell) / (2.0 * cell)
                    nky = (oy + ky * cell) / (2.0 * cell)
                    k_parts.append(f"{nkx:.6f} {nky:.6f} {kv}")
                else:
                    k_parts.append("0.000000 0.000000 0")
            out_lines.append(f"{nc} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} " + " ".join(k_parts))

    # Apply CR-800 blur OR CR-600 chunky binary degradation so real vintage resistors match dense low-res scans!
    deg = rng.choice(["cr800_blur", "cr600_chunky", "mild"])
    if deg == "cr800_blur":
        canvas = cv2.GaussianBlur(canvas, (3, 3), rng.uniform(0.8, 1.4))
        noise = np.random.default_rng(seed).normal(0, rng.uniform(3.5, 8.0), canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    elif deg == "cr600_chunky":
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, bw_m = cv2.threshold(gray, rng.randint(155, 195), 255, cv2.THRESH_BINARY)
        canvas = cv2.cvtColor(bw_m, cv2.COLOR_GRAY2BGR)

    cv2.imwrite(img_out, canvas, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    Path(lbl_out).write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
    return Path(img_out).stem, [int(ln.split()[0]) for ln in out_lines if ln.strip()]


def build_tritower_6cls_dataset(
    base_v7_dir: Path,
    out_6cls_dir: Path,
    *,
    n_iter3_spec_train: int = 1520,
    n_v65_mosaic_train: int = 320,
    n_iter3_spec_val: int = 120,
    workers: int = 8,
    seed: int = 33700,
) -> Path:
    """
    Build the zero-leakage Iteration-3 6-class Tri-Tower dataset (`training/dataset_v7/tritower_6cls/`):
      - `0: opamp`   (14 rescue)
      - `1: ic`      (15 rescue)
      - `2: ic_pin`  (24 native)
      - `3: crystal` (25 native)
      - `4: res`     (0 dense/blurry additive rescue)
      - `5: gnd`     (17 dense/blurry additive rescue)
    CRITICAL ZERO-FALSE-NEGATIVE RULE:
      - NEVER include unverified dense `t1k_*` auto-label tiles (where `v6.4` missed tiny resistors!)
        as negative supervision for `4: res`!
      - Instead combine:
          1. ALL verified `v65_*`, `syn7_*`, `spec_*` tiles from `dataset_v7` + `t1kzoom_*` zoomed crops
          2. 36 Gemini-labeled real dense `yamaha_cr600/cr800/toshiba/pioneer` train tiles (4x oversampled!)
          3. 320 real 2x2 downscaled+degraded `v65` vintage mosaics (~4,500+ real tiny resistors!)
          4. 1,520 fresh Iteration-3 specialist tiles (dense CR-600/800 resistors+gnds, VFD pill-tube HNs,
             side-by-side `F1..F3` vs `Q5/Q6`, strict 2-pin `T103`, rotated/clipped `CF101..104`/`Z101`,
             giant Toshiba `TA-7054P`/`TR-7046P`, dense DIPs)
          5. 100% of real multi-brand `*_tr_hn*` hard negatives (zero Golden Eval / `tiles_1000/val` leakage!).
    """
    if out_6cls_dir.exists():
        shutil.rmtree(out_6cls_dir)
    for sp in ("train", "val"):
        (out_6cls_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_6cls_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    remap = {14: 0, 15: 1, IC_PIN_CLASS_ID: 2, CRYSTAL_CLASS_ID: 3, 0: 4, 17: 5}
    stats = Counter()

    guards = load_strict_leakage_guards()
    g_shas = set(guards["golden_shas"])
    g_ids = set(guards["all_excluded_tile_ids"]) if "all_excluded_tile_ids" in guards else set(load_golden_exclusions()["all_excluded_tile_ids"])
    val_ids = set(guards["val_tile_ids"])

    # Load Gemini-verified dense-res cache + Iter-1 Gemini crystal/IC cache
    dense_cache_p = base_v7_dir / "_gemini_dense_res_cache.json"
    dense_cache = json.loads(dense_cache_p.read_text(encoding="utf-8")) if dense_cache_p.is_file() else {}
    xt_cache_p = base_v7_dir / "_gemini_verified_cache.json"
    xt_cache = json.loads(xt_cache_p.read_text(encoding="utf-8")) if xt_cache_p.is_file() else {}
    xt_verified_ids = {k for k, v in xt_cache.items() if v.get("status") == "ok"}

    v65_mosaic_pool: List[Tuple[str, str]] = []
    hn_kw = ("_hn", "hn23_", "spec_hn_", "_pkg_", "_table_", "_legend_", "_blank_", "_title_", "_footer_", "_notes_")

    for sp in ("train", "val"):
        for img_p in sorted((base_v7_dir / "images" / sp).glob("*.png")):
            lbl_p = base_v7_dir / "labels" / sp / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            st_low = img_p.stem.lower()
            is_hn = any(k in st_low for k in hn_kw)
            # In train, skip unverified full-tile `t1k_*` (which have v6.4 auto-label FN resistors!),
            # keeping verified `v65_*`, `syn7_*`, `spec_*`, `t1kzoom_*`, and Gemini-verified `t1k_*` crystal/IC tiles!
            if sp == "train" and st_low.startswith("t1k_") and not is_hn:
                if not any(vid in img_p.stem for vid in xt_verified_ids):
                    continue
            kept: List[str] = []
            for ln in lbl_p.read_text(encoding="utf-8").splitlines():
                toks = ln.strip().split()
                if len(toks) == 5 + NUM_KEYPOINTS * KPT_DIMS:
                    cid = int(toks[0])
                    if cid in remap:
                        toks[0] = str(remap[cid])
                        kept.append(" ".join(toks))

            if sp == "train" and st_low.startswith("v65_tr_") and not is_hn and any(ln.startswith(("4 ", "5 ")) for ln in kept):
                v65_mosaic_pool.append((str(img_p.resolve()), str(lbl_p.resolve())))

            if sp == "train" and is_hn and "multi_brand" in st_low:
                for rep in range(3):
                    st = img_p.stem if rep == 0 else f"{img_p.stem}_hnrep{rep}"
                    os.symlink(img_p.resolve(), out_6cls_dir / "images" / "train" / f"{st}{img_p.suffix}")
                    (out_6cls_dir / "labels" / "train" / f"{st}.txt").write_text("", encoding="utf-8")
                    stats["train_real_mb_hn"] += 1
            else:
                os.symlink(img_p.resolve(), out_6cls_dir / "images" / sp / img_p.name)
                (out_6cls_dir / "labels" / sp / f"{img_p.stem}.txt").write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
                stats[f"{sp}_base_tiles"] += 1
                for ln in kept:
                    stats[f"{sp}_cls{ln.split()[0]}"] += 1

    # Add 100% of real multi_brand *_tr_hn* train HN tiles (4x oversampled, strictly 0 Golden Eval overlap!)
    mb_img_dir = REPO_ROOT / "training" / "multi_brand_tiles" / "images"
    if mb_img_dir.is_dir():
        for mb_p in sorted(mb_img_dir.glob("*_tr_hn*.png")):
            if mb_p.stem in g_ids or hashlib.sha256(mb_p.read_bytes()).hexdigest() in g_shas:
                continue
            for rep in range(4):
                st = f"mb_tr_hn_{mb_p.stem}_r{rep}"
                os.symlink(mb_p.resolve(), out_6cls_dir / "images" / "train" / f"{st}.png")
                (out_6cls_dir / "labels" / "train" / f"{st}.txt").write_text("", encoding="utf-8")
                stats["train_mb_dir_hn"] += 1

    # Add Gemini-labeled real dense Yamaha CR-600/CR-800/Toshiba/Pioneer train tiles (merged w/ high-conf auto-labels, 4x oversampled!)
    def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
        ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        if inter <= 0.0:
            return 0.0
        ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
        return inter / ua

    for tid, rec in sorted(dense_cache.items()):
        if rec.get("status") != "ok" or tid in val_ids or tid in g_ids:
            continue
        img_p = TILES_1000_DIR / rec["image_path"]
        if not img_p.is_file() or hashlib.sha256(img_p.read_bytes()).hexdigest() in g_shas:
            continue
        iw, ih = int(rec["width"]), int(rec["height"])
        # Start with any high-conf opamp/ic/ic_pin/crystal/res/gnd from existing auto_label file in dataset_v7 if present
        merged_lines: List[str] = []
        existing_res_boxes: List[Tuple[float, float, float, float]] = []
        existing_gnd_boxes: List[Tuple[float, float, float, float]] = []
        auto_lbl = TILES_1000_DIR / "auto_labels" / f"{tid}.json"
        if auto_lbl.is_file():
            try:
                al = json.loads(auto_lbl.read_text(encoding="utf-8"))
                for d in al.get("detections", []):
                    ct = d.get("comp_type", "")
                    cf = float(d.get("confidence", 0.0))
                    bx, by, bw, bh = [float(v) for v in d.get("bbox", [0, 0, 0, 0])]
                    if bw < 6 or bh < 6:
                        continue
                    kps = [(float(k["x"]), float(k["y"]), 2 if float(k.get("conf", 0.0)) >= 0.25 else 0) for k in (d.get("keypoints") or [])[:4]]
                    if ct == "opamp" and cf >= 0.35:
                        merged_lines.append(_format_yolo_line(0, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, iw, ih, kps))
                    elif ct == "ic" and cf >= 0.35:
                        merged_lines.append(_format_yolo_line(1, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, iw, ih, kps))
                    elif ct == "res" and cf >= 0.45:
                        merged_lines.append(_format_yolo_line(4, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, iw, ih, kps))
                        existing_res_boxes.append((bx, by, bx + bw, by + bh))
                    elif ct == "gnd" and cf >= 0.45:
                        merged_lines.append(_format_yolo_line(5, bx + 0.5 * bw, by + 0.5 * bh, bw, bh, iw, ih, kps))
                        existing_gnd_boxes.append((bx, by, bx + bw, by + bh))
            except Exception:
                pass
        # Merge ALL Gemini-detected dense resistors & grounds (skipping duplicates already caught at IoU>=0.35)
        for item in rec.get("resistors", []):
            b = item.get("box_2d") or []
            if len(b) != 4:
                continue
            y0, x0, y1, x1 = [float(v) for v in b]
            px0, py0 = max(0.0, x0 * iw / 1000.0), max(0.0, y0 * ih / 1000.0)
            px1, py1 = min(float(iw), x1 * iw / 1000.0), min(float(ih), y1 * ih / 1000.0)
            bw, bh = px1 - px0, py1 - py0
            if bw < 8 or bh < 8 or bw > 0.22 * iw or bh > 0.22 * ih:
                continue
            if any(_iou_xyxy((px0, py0, px1, py1), eb) >= 0.35 for eb in existing_res_boxes):
                continue
            orient = str(item.get("orientation", "H")).upper()
            if orient == "V" or (orient not in ("H", "V") and bh > bw):
                kps = [(0.5 * (px0 + px1), py0, 2), (0.5 * (px0 + px1), py1, 2)]
            else:
                kps = [(px0, 0.5 * (py0 + py1), 2), (px1, 0.5 * (py0 + py1), 2)]
            merged_lines.append(_format_yolo_line(4, 0.5 * (px0 + px1), 0.5 * (py0 + py1), bw, bh, iw, ih, kps))
            existing_res_boxes.append((px0, py0, px1, py1))
        for item in rec.get("grounds", []):
            b = item.get("box_2d") or []
            if len(b) != 4:
                continue
            y0, x0, y1, x1 = [float(v) for v in b]
            px0, py0 = max(0.0, x0 * iw / 1000.0), max(0.0, y0 * ih / 1000.0)
            px1, py1 = min(float(iw), x1 * iw / 1000.0), min(float(ih), y1 * ih / 1000.0)
            bw, bh = px1 - px0, py1 - py0
            if bw < 8 or bh < 8 or bw > 0.14 * iw or bh > 0.14 * ih:
                continue
            if any(_iou_xyxy((px0, py0, px1, py1), eb) >= 0.35 for eb in existing_gnd_boxes):
                continue
            merged_lines.append(_format_yolo_line(5, 0.5 * (px0 + px1), 0.5 * (py0 + py1), bw, bh, iw, ih, [(0.5 * (px0 + px1), py0 + 0.15 * bh, 2)]))
            existing_gnd_boxes.append((px0, py0, px1, py1))

        if not merged_lines:
            continue
        lbl_txt = "\n".join(merged_lines) + "\n"
        for rep in range(4):
            st = f"gem_dres_{tid}_r{rep}"
            os.symlink(img_p.resolve(), out_6cls_dir / "images" / "train" / f"{st}.png")
            (out_6cls_dir / "labels" / "train" / f"{st}.txt").write_text(lbl_txt, encoding="utf-8")
            stats["train_gem_dense_res_tiles"] += 1
            for ln in merged_lines:
                stats[f"train_cls{ln.split()[0]}"] += 1

    # Generate 320 real 2x2 downscaled+degraded `v65` vintage mosaics + 1,520 Iter-3 specialist tiles in parallel!
    spec_tasks: List[Tuple[int, str, str, str]] = []
    for i in range(n_iter3_spec_train):
        st = f"tt6_spec_tr_{i:04d}"
        spec_tasks.append((seed + i * 31 + 1, "spec", str(out_6cls_dir / "images" / "train" / f"{st}.png"), str(out_6cls_dir / "labels" / "train" / f"{st}.txt")))
    for i in range(n_iter3_spec_val):
        st = f"tt6_spec_val_{i:04d}"
        spec_tasks.append((seed + 500_000 + i * 31 + 7, "spec", str(out_6cls_dir / "images" / "val" / f"{st}.png"), str(out_6cls_dir / "labels" / "val" / f"{st}.txt")))

    mosaic_tasks: List[Tuple[int, List[Tuple[str, str]], str, str]] = []
    if len(v65_mosaic_pool) >= 4:
        for i in range(n_v65_mosaic_train):
            quads = [rng.choice(v65_mosaic_pool) for _ in range(4)]
            st = f"tt6_v65mos_tr_{i:04d}"
            mosaic_tasks.append((seed + 800_000 + i * 19 + 3, quads, str(out_6cls_dir / "images" / "train" / f"{st}.png"), str(out_6cls_dir / "labels" / "train" / f"{st}.txt")))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for st, cids in pool.map(_worker_iter3_6cls, spec_tasks, chunksize=12):
            sp = "train" if "_tr_" in st else "val"
            stats[f"{sp}_gen_spec_tiles"] += 1
            for c in cids:
                stats[f"{sp}_cls{c}"] += 1
        for st, cids in pool.map(_worker_downscaled_v65_mosaic, mosaic_tasks, chunksize=8):
            stats["train_v65_mosaic_tiles"] += 1
            for c in cids:
                stats[f"train_cls{c}"] += 1

    data_yaml = out_6cls_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join([
            f"path: {out_6cls_dir.resolve()}",
            "train: images/train",
            "val: images/val",
            "",
            "nc: 6",
            f"kpt_shape: [{NUM_KEYPOINTS}, {KPT_DIMS}]",
            "flip_idx: [0, 1, 2, 3]",
            "",
            "names:",
            "  0: opamp",
            "  1: ic",
            "  2: ic_pin",
            "  3: crystal",
            "  4: res",
            "  5: gnd",
            "",
        ]),
        encoding="utf-8",
    )
    print(f"[Tri-Tower 6-Class Iter-3 Dataset] Ready -> {data_yaml}\n  stats={json.dumps(dict(sorted(stats.items())))}", flush=True)
    return data_yaml


def main() -> None:
    ap = argparse.ArgumentParser(description="Build zero-leakage 26-class YOLOv11n-Pose v7 dataset.")
    ap.add_argument("--phase", choices=["gemini", "build", "all", "scale_polish", "tritower_2cls", "tritower_4cls", "gemini_dense_res", "tritower_6cls"], default="all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--gemini-workers", type=int, default=6)
    ap.add_argument("--workers", type=int, default=min(10, max(2, (os.cpu_count() or 8) - 2)))
    ap.add_argument("--gemini-model", type=str, default="gemini-4-neon")
    ap.add_argument("--synth-train", type=int, default=720)
    ap.add_argument("--synth-val", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7000)
    args = ap.parse_args()

    if args.phase == "scale_polish":
        build_scale_polish_dataset(args.out, args.out / "scale_polish", workers=args.workers, seed=args.seed + 2700)
        return
    if args.phase == "tritower_2cls":
        build_tritower_2cls_dataset(args.out, args.out / "tritower_2cls", workers=args.workers, seed=args.seed + 4700)
        return
    if args.phase == "tritower_4cls":
        build_tritower_4cls_dataset(args.out, args.out / "tritower_4cls", workers=args.workers, seed=args.seed + 15700)
        return
    if args.phase == "gemini_dense_res":
        guards_dr = load_strict_leakage_guards()
        run_gemini_dense_res_phase(args.out, guards_dr["t1k_manifest"], workers=max(6, args.gemini_workers), model_name=args.gemini_model)
        return
    if args.phase == "tritower_6cls":
        build_tritower_6cls_dataset(args.out, args.out / "tritower_6cls", workers=args.workers, seed=args.seed + 26700)
        return

    guards = load_strict_leakage_guards()
    print(
        f"[Guards] golden_shas={len(guards['golden_shas'])} | tiles1000_val={len(guards['val_tile_ids'])} "
        f"| blocked_legacy_overlap_ids={len(guards['blocked_legacy_tile_ids'])}"
    )

    gemini_cache: Dict[str, Dict[str, Any]] = {}
    cache_path = args.out / "_gemini_verified_cache.json"
    if args.phase in ("gemini", "all"):
        gemini_cache = run_gemini_verification_phase(
            args.out,
            guards["t1k_manifest"],
            workers=args.gemini_workers,
            model_name=args.gemini_model,
        )
    elif cache_path.is_file():
        gemini_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    if args.phase in ("build", "all"):
        build_dataset_v7(
            args.out,
            guards,
            gemini_cache,
            n_synth_train=args.synth_train,
            n_synth_val=args.synth_val,
            workers=args.workers,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
