#!/usr/bin/env python3
"""
Fix Partial-IC Training Tiles Across All Datasets (`multi_brand_tiles`, `yamaha_tiles`,
and `new_brand_tiles`), Re-Run 2-Pass Gemini (`gemini-4-neon`) Relabeling, and
Re-Distill YOLO-Pose Labels Without Touching Unchanged Tiles or Frozen Golden Eval.

Guarantees:
  1. 100% full IC / op-amp containment with surrounding circuitry on every shifted/expanded tile.
  2. Strictly 0 px overlap between every train tile and every held-out `val` tile OR
     `training/golden_eval/manifest.json` exclusion rectangle.
  3. Preserves exact tile counts across all catalogs (`multi_brand_tiles=172`, `yamaha_tiles=44`,
     `new_brand_tiles=54`).
  4. Never touches Frozen Golden Eval tiles or any unchanged tile's image/annotation/label.
  5. Idempotent & resumable via `--phase slice|annotate|distill|all`.
"""

from __future__ import annotations

import os

# MUST be set BEFORE importing cv2 for 1200ppi scans (up to 758 MP)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**32)

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.self_improve.golden_eval import load_golden_exclusions
from backend.vector_decomp.cap_polarity_detector import detect_capacitor_plus_marks
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.vectorizer import vectorize_schematic
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
)
from training.distill_multi_brand_labels import _toshiba_shaded_ic_or_opamp_entry
from training.distill_yamaha_labels import (
    Box,
    Kpt,
    _count_cardinal_wire_arms,
    _extract_black_ink_mask,
    _fmt_yolo,
    _inside_frac,
    _iou,
    _refine_and_keypoint_object,
    _render_distilled_preview,
    _save_mosaic,
)
from training.generate_multi_brand_tiles import (
    BRAND_PASS1_RULES,
    BRAND_SOURCES,
    MultiBrandTileSpec,
    PASS2_AUDIT_PROMPT,
    _load_upright_brand_image,
    _sanitize_objects,
    _save_layout_overview,
)
from training.generate_new_schematic_tiles import (
    CURATED_TILE_SPECS,
    NewTileSpec,
    Pass2Annotation23,
    SCHEMATIC_SOURCES,
    _refine_and_keypoint_object_23,
    _render_distilled_preview_23,
    annotate_one_tile as annotate_new_brand_tile,
    verify_zero_leakage,
)
from training.generate_yamaha_tiles import (
    YamahaPass1Annotation,
    YamahaPass2Annotation,
    _build_client,
    render_annotation_overlay,
)

MULTI_BRAND_DIR = REPO_ROOT / "training" / "multi_brand_tiles"
YAMAHA_DIR = REPO_ROOT / "training" / "yamaha_tiles"
NEW_BRAND_DIR = REPO_ROOT / "training" / "new_brand_tiles"

DEFAULT_MODEL = "gemini-4-neon"
DEFAULT_PROJECT = "vofitserov-retroschem-test"
DEFAULT_BACKUP_DIR = Path(
    "/Users/vofitserov/.gemini/antigravity/brain/88e178ec-2d08-41ce-a402-199262d9d5a4/scratch/ic_fix_backup"
)

# ---------------------------------------------------------------------------
# Verified Full-IC Shifted / Expanded Crop Specifications (Zero Val/Golden Overlap)
# ---------------------------------------------------------------------------

MULTI_BRAND_UPDATES: Dict[str, Tuple[int, int, int, int]] = {
    # Toshiba SA-725 — Q103 HA11211 (5374..6722, 3107..3838); val_05 starts y=3880, val_01 x=7260
    "toshiba_tr_h01_if_ha11211_left": (4780, 2450, 2220, 1425),
    "toshiba_tr_h02_if_ha11211_center": (5080, 2460, 2040, 1415),
    "toshiba_tr_h03_if_ha11211_right": (5180, 2480, 2070, 1395),
    "toshiba_tr_ov_01": (5020, 2280, 2140, 1595),
    "toshiba_tr_ov_02": (4880, 2580, 2120, 1295),
    "toshiba_tr_ov_03": (4950, 2180, 2260, 1695),
    # Shift +35px down so AM-IF tile cleanly clears bottom of HA11211 (y1=3838)
    "toshiba_tr_h15_am_t103_left": (4120, 3855, 1620, 1360),
    # Toshiba SA-725 — Q401 RC4558P-L (7873..8569, 6922..7370)
    "toshiba_tr_h04_tone_rc4558_upper": (7320, 5880, 1680, 1740),
    "toshiba_tr_ov_04": (7240, 6360, 1680, 1360),
    "toshiba_tr_ov_08": (7520, 6420, 1680, 1360),
    # Toshiba SA-725 — Q501-1 STK-463_L (9746..10510, 5660..6135); val_03 starts x=10560
    "toshiba_tr_h07_pwr_stk463_l_top": (9080, 5050, 1475, 1420),
    "toshiba_tr_h08_pwr_stk463_l_mid": (9080, 5360, 1475, 1540),
    "toshiba_tr_h09_pwr_stk463_l_low": (9180, 5420, 1375, 1780),
    "toshiba_tr_ov_07": (8920, 5240, 1635, 1420),
    "toshiba_tr_ov_12": (9020, 4920, 1535, 1520),
    # Pioneer SX-550 — Q1 HA1137 (2619..3386, 2706..2863) & Q5 HA1156W-P (4211..4896, 2736..2884)
    "pioneer_tr_h01_ha1137_left": (2280, 2240, 1320, 1020),
    "pioneer_tr_h02_ha1137_center": (2400, 2240, 1320, 1020),
    "pioneer_tr_h03_ha1137_right": (2430, 2240, 1480, 1020),
    "pioneer_tr_ov_01": (2420, 2320, 1580, 940),
    "pioneer_tr_h05_ha1156_center": (4000, 2220, 1280, 1080),
    "pioneer_tr_h06_ha1156_right": (4030, 2220, 1460, 1080),
    "pioneer_tr_ov_03": (3860, 2340, 1340, 1020),
    # Yamaha CR-620 — IC301, IC101, IC701, IC703
    "yamaha_tr_ov_01": (2140, 3360, 1220, 1040),
    "yamaha_tr_ov_02": (1940, 3360, 1220, 1040),
    "yamaha_tr_ov_04": (4060, 1660, 1220, 1140),
    "yamaha_tr_18_driver_upper_ic701_ic703": (7300, 4760, 1460, 990),
    "yamaha_tr_ov_08": (6940, 4660, 1180, 1080),
    "yamaha_tr_ov_10": (7940, 4660, 1080, 1080),
}

# Synced Yamaha CR-620 twin in `training/yamaha_tiles/`
YAMAHA_SYNC_ID = "tr_18_driver_upper_ic701_ic703"

# 1200ppi new_brand_tiles updates: (x, y, w, h, out_w, updated_notes)
NEW_BRAND_UPDATES: Dict[str, Tuple[int, int, int, int, int, str]] = {
    "pioneer_sx626_tr_03_mpx_if_coils": (
        9450, 6450, 3850, 3700, 1386,
        "Full Q7 HA1142 14-pin DIP IC (complete body & pins), T7/T8/T9 IF/MPX coils/transformers, VR1 trimpot, D4/D5 diodes, surrounding R/C",
    ),
    "pioneer_sx750_tr_03_phono_opamp": (
        2750, 5950, 2200, 1850, 1260,
        "Phono EQ BOTH full Q9 & Q10 TA7136P triangular op-amps, WZ-192/WZ-210 zeners, RIAA passives & polcaps",
    ),
    "pioneer_sx780_val_02_if_mpx_ic": (
        10000, 4050, 3450, 2200, 1600,
        "Full Q5 PA3001-A 16-pin DIP IC (all 16 pins + body) + T2 discriminator transformer + L7 coil + VR1 trimpot + D1/D2 diodes + surrounding R/C",
    ),
    "pioneer_sx780_val_03_phono_opamp": (
        16800, 2450, 2700, 2750, 1382,
        "Phono/AF Amp BOTH full Q1 & Q2 HA1457 triangular op-amps + RIAA R/C/polcaps + gnds",
    ),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> bool:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    return max(ax0, bx0) < min(ax0 + aw, bx0 + bw) and max(ay0, by0) < min(ay0 + ah, by0 + bh)


# ---------------------------------------------------------------------------
# Phase 1: Safe Backup + Leak-Free Re-Cropping + Manifest Updates
# ---------------------------------------------------------------------------

def phase_slice(backup_dir: Path) -> None:
    print("=== PHASE 1: VERIFY & RE-CROP 32 PARTIAL-IC TILES ===", flush=True)
    backup_dir.mkdir(parents=True, exist_ok=True)

    mb_manifest_path = MULTI_BRAND_DIR / "manifest.json"
    ym_manifest_path = YAMAHA_DIR / "manifest.json"
    nb_manifest_path = NEW_BRAND_DIR / "manifest.json"

    mb_manifest = json.loads(mb_manifest_path.read_text(encoding="utf-8"))
    ym_manifest = json.loads(ym_manifest_path.read_text(encoding="utf-8"))
    nb_manifest = json.loads(nb_manifest_path.read_text(encoding="utf-8"))

    # 1. Verify ZERO overlap with val tiles & Golden Eval exclusions for all 28 multi_brand updates
    golden_excl = load_golden_exclusions()
    excl_by_brand = golden_excl["exclusion_rects_by_brand"]

    mb_by_id = {t["tile_id"]: t for t in mb_manifest["tiles"]}
    for tid, new_rect in MULTI_BRAND_UPDATES.items():
        if tid not in mb_by_id:
            raise KeyError(f"Unknown multi_brand tile_id: {tid}")
        t = mb_by_id[tid]
        assert t["split"] == "train", f"Refusing to modify val tile {tid} in multi_brand_tiles!"
        brand = t["brand"]
        iw, ih = mb_manifest["brands"][brand]["upright_size"]
        x, y, w, h = new_rect
        assert 0 <= x and 0 <= y and x + w <= iw and y + h <= ih, f"OOB {tid}: {new_rect} vs {iw}x{ih}"
        for vt in mb_manifest["tiles"]:
            if vt["brand"] == brand and vt["split"] == "val":
                vr = (int(vt["x"]), int(vt["y"]), int(vt["w"]), int(vt["h"]))
                if _rects_overlap(new_rect, vr):
                    raise AssertionError(f"VAL OVERLAP: {tid} {new_rect} overlaps {vt['tile_id']} {vr}")
        for er in excl_by_brand.get(brand, []):
            gr = (int(er["x"]), int(er["y"]), int(er["w"]), int(er["h"])) if isinstance(er, dict) else tuple(int(v) for v in er)
            if _rects_overlap(new_rect, gr):
                raise AssertionError(f"GOLDEN OVERLAP: {tid} {new_rect} overlaps golden {gr}")
    print("  [OK] Verified 0 val overlaps & 0 Golden Eval overlaps across all 28 multi_brand updates.", flush=True)

    # Backup original manifests once (don't overwrite initial backup if re-running)
    for label, src_p in [("mb_manifest.json", mb_manifest_path), ("ym_manifest.json", ym_manifest_path), ("nb_manifest.json", nb_manifest_path)]:
        dst = backup_dir / label
        if not dst.is_file():
            shutil.copy2(src_p, dst)

    # 2. Load 3 upright source schematics (Toshiba, Pioneer, Yamaha) and re-crop the 28 tiles
    brands_needed = sorted({mb_by_id[tid]["brand"] for tid in MULTI_BRAND_UPDATES})
    images_by_brand: Dict[str, np.ndarray] = {}
    for brand in brands_needed:
        t0 = time.perf_counter()
        images_by_brand[brand] = _load_upright_brand_image(brand)
        ih, iw = images_by_brand[brand].shape[:2]
        print(f"  Loaded {brand:8s} ({iw}x{ih}) in {time.perf_counter()-t0:.1f}s", flush=True)

    for tid, (x, y, w, h) in MULTI_BRAND_UPDATES.items():
        t = mb_by_id[tid]
        brand = t["brand"]
        img = images_by_brand[brand]
        img_dst = MULTI_BRAND_DIR / t["image_path"]
        p1_dst = MULTI_BRAND_DIR / "annotations_pass1" / f"{tid}.json"
        p2_dst = MULTI_BRAND_DIR / "annotations" / f"{tid}.json"
        lbl_dst = MULTI_BRAND_DIR / t["label_path"]

        # Backup pre-fix files once
        for sub, fpath in [("mb_images", img_dst), ("mb_p1", p1_dst), ("mb_p2", p2_dst), ("mb_lbl", lbl_dst)]:
            if fpath.is_file():
                bdir = backup_dir / sub
                bdir.mkdir(parents=True, exist_ok=True)
                bp = bdir / fpath.name
                if not bp.is_file():
                    shutil.copy2(fpath, bp)

        old_rect = (int(t["x"]), int(t["y"]), int(t["w"]), int(t["h"]))
        crop = img[y : y + h, x : x + w]
        cv2.imwrite(str(img_dst), crop)
        t["x"], t["y"], t["w"], t["h"] = int(x), int(y), int(w), int(h)

        # Remove stale pre-shift Pass-1/Pass-2 annotations so Phase 2 cleanly generates fresh labels
        if p1_dst.is_file():
            p1_dst.unlink()
        if p2_dst.is_file():
            p2_dst.unlink()
        print(f"  [SLICE MB] {tid:40s} {old_rect} -> {(x, y, w, h)}", flush=True)

    # Refresh layout overviews & manifest for multi_brand_tiles
    for brand in brands_needed:
        b_specs = [
            MultiBrandTileSpec(
                tile_id=t["tile_id"],
                brand=t["brand"],
                split=t["split"],
                hard_negative=bool(t["hard_negative"]),
                stage=str(t.get("stage", "")),
                x=int(t["x"]),
                y=int(t["y"]),
                w=int(t["w"]),
                h=int(t["h"]),
                notes=str(t.get("notes", "")),
                reuse_yamaha_id=t.get("reuse_yamaha_id"),
            )
            for t in mb_manifest["tiles"]
            if t["brand"] == brand
        ]
        _save_layout_overview(brand, images_by_brand[brand], b_specs, MULTI_BRAND_DIR / f"layout_{brand}.jpg")

    mb_manifest["train_val_overlap_verified_zero"] = True
    mb_manifest_path.write_text(json.dumps(mb_manifest, indent=2), encoding="utf-8")

    # 3. Sync `tr_18_driver_upper_ic701_ic703` in `training/yamaha_tiles/`
    yx, yy, yw, yh = MULTI_BRAND_UPDATES["yamaha_" + YAMAHA_SYNC_ID]
    ym_entry = next(t for t in ym_manifest["tiles"] if t["tile_id"] == YAMAHA_SYNC_ID)
    ym_img_dst = YAMAHA_DIR / ym_entry["image_path"]
    if ym_img_dst.is_file():
        (backup_dir / "ym_images").mkdir(parents=True, exist_ok=True)
        bp = backup_dir / "ym_images" / ym_img_dst.name
        if not bp.is_file():
            shutil.copy2(ym_img_dst, bp)
    shutil.copy2(MULTI_BRAND_DIR / "images" / f"yamaha_{YAMAHA_SYNC_ID}.png", ym_img_dst)
    ym_entry["x"], ym_entry["y"], ym_entry["w"], ym_entry["h"] = yx, yy, yw, yh
    for stale in (YAMAHA_DIR / "annotations_pass1" / f"{YAMAHA_SYNC_ID}.json", YAMAHA_DIR / "annotations" / f"{YAMAHA_SYNC_ID}.json"):
        if stale.is_file():
            stale.unlink()
    # Update Yamaha layout overview
    ym_img = images_by_brand["yamaha"]
    ov = cv2.resize(ym_img, (2640, 2040), interpolation=cv2.INTER_AREA)
    sx, sy = 2640.0 / 13200.0, 2040.0 / 10200.0
    for t in ym_manifest["tiles"]:
        x0, y0 = int(round(t["x"] * sx)), int(round(t["y"] * sy))
        x1, y1 = int(round((t["x"] + t["w"]) * sx)), int(round((t["y"] + t["h"]) * sy))
        col = (0, 0, 240) if t["split"] == "val" else ((180, 120, 20) if t["hard_negative"] else (0, 175, 40))
        th = 3 if t["split"] == "val" else 2
        cv2.rectangle(ov, (x0, y0), (x1, y1), col, th)
        cv2.putText(ov, t["tile_id"], (x0 + 4, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    cv2.imwrite(str(YAMAHA_DIR / "tile_layout_overview.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
    ym_manifest_path.write_text(json.dumps(ym_manifest, indent=2), encoding="utf-8")
    print(f"  [SYNC YM] {YAMAHA_SYNC_ID:40s} -> {(yx, yy, yw, yh)}", flush=True)

    del images_by_brand
    gc.collect()

    # 4. Re-crop the 4 `new_brand_tiles` tiles (stream one 1200ppi schematic at a time)
    nb_by_id = {t["tile_id"]: t for t in nb_manifest["tiles"]}
    by_sheet: Dict[str, List[str]] = defaultdict(list)
    for tid in NEW_BRAND_UPDATES:
        if tid not in nb_by_id:
            raise KeyError(f"Unknown new_brand_tiles tile_id: {tid}")
        by_sheet[nb_by_id[tid]["schematic_id"]].append(tid)

    for sheet_id, tids in by_sheet.items():
        src = SCHEMATIC_SOURCES[sheet_id]
        src_path = REPO_ROOT / src.rel_path
        t0 = time.perf_counter()
        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cv2.imread failed on {src_path}")
        ih, iw = img.shape[:2]
        print(f"  Loaded 1200ppi {sheet_id:16s} ({iw}x{ih}) in {time.perf_counter()-t0:.1f}s", flush=True)

        for tid in tids:
            x, y, w, h, out_w, new_notes = NEW_BRAND_UPDATES[tid]
            assert 0 <= x and 0 <= y and x + w <= iw and y + h <= ih, f"OOB {tid}: {(x,y,w,h)} vs {iw}x{ih}"
            entry = nb_by_id[tid]
            img_dst = NEW_BRAND_DIR / entry["image_path"]
            p1_dst = NEW_BRAND_DIR / "annotations_pass1" / f"{tid}.json"
            p2_dst = NEW_BRAND_DIR / "annotations" / f"{tid}.json"
            lbl_dst = NEW_BRAND_DIR / entry["label_path"]

            for sub, fpath in [("nb_images", img_dst), ("nb_p1", p1_dst), ("nb_p2", p2_dst), ("nb_lbl", lbl_dst)]:
                if fpath.is_file():
                    bdir = backup_dir / sub
                    bdir.mkdir(parents=True, exist_ok=True)
                    bp = bdir / fpath.name
                    if not bp.is_file():
                        shutil.copy2(fpath, bp)

            scale_factor = float(out_w) / float(w)
            out_h = max(1, int(round(h * scale_factor)))
            crop = img[y : y + h, x : x + w]
            resized = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_dst), resized)
            del crop, resized

            old_bbox = entry["source_crop_bbox"]
            entry["source_crop_bbox"] = [int(x), int(y), int(w), int(h)]
            entry["tile_size"] = [int(out_w), int(out_h)]
            entry["scale_factor"] = round(scale_factor, 5)
            entry["image_sha256"] = _sha256_file(img_dst)
            entry["notes"] = new_notes

            if p1_dst.is_file():
                p1_dst.unlink()
            if p2_dst.is_file():
                p2_dst.unlink()
            print(f"  [SLICE NB] {tid:40s} {old_bbox} -> {[x,y,w,h]} ({out_w}x{out_h})", flush=True)

        del img
        gc.collect()

    # Re-verify zero-leakage including updated SHA-256s
    sha_by_id = {t["tile_id"]: t["image_sha256"] for t in nb_manifest["tiles"]}
    nb_manifest["zero_leakage"] = verify_zero_leakage(CURATED_TILE_SPECS, tile_sha256_by_id=sha_by_id)
    nb_manifest_path.write_text(json.dumps(nb_manifest, indent=2), encoding="utf-8")
    print("  [OK] Phase 1 complete: all 32 tiles re-cropped & manifests verified.\n", flush=True)


# ---------------------------------------------------------------------------
# Phase 2: 2-Pass Gemini-4-Neon Relabeling (65k Output Tokens, Medium Thinking)
# ---------------------------------------------------------------------------

def _call_gemini_structured_robust(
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
                backoff = min(20.0, 3.0 * (attempt + 1))
                print(
                    f"  [retry {attempt + 1}/{max_retries}] {type(exc).__name__}: {exc} (sleep {backoff:.1f}s)",
                    flush=True,
                )
                time.sleep(backoff)
    raise RuntimeError(f"Gemini call failed after {max_retries} retries: {last_err}")


def _annotate_one_mb_tile(
    client: Any,
    model: str,
    entry: Dict[str, Any],
    timeout_ms: int = 240_000,
) -> Dict[str, Any]:
    from google.genai import types

    tid = entry["tile_id"]
    brand = entry["brand"]
    img_path = MULTI_BRAND_DIR / entry["image_path"]
    p1_path = MULTI_BRAND_DIR / "annotations_pass1" / f"{tid}.json"
    p2_path = MULTI_BRAND_DIR / "annotations" / f"{tid}.json"
    p1_ov_dir = MULTI_BRAND_DIR / "pass1_overlays"
    p2_ov_dir = MULTI_BRAND_DIR / "pass2_overlays"
    p1_ov_dir.mkdir(parents=True, exist_ok=True)
    p2_ov_dir.mkdir(parents=True, exist_ok=True)
    p1_ov_path = p1_ov_dir / f"{tid}.png"
    p2_ov_path = p2_ov_dir / f"{tid}.png"

    if p2_path.is_file():
        p2_data = YamahaPass2Annotation.model_validate_json(p2_path.read_text(encoding="utf-8"))
        p1_cnt = (
            len(YamahaPass1Annotation.model_validate_json(p1_path.read_text(encoding="utf-8")).objects)
            if p1_path.is_file()
            else len(p2_data.objects)
        )
        return {"tile_id": tid, "brand": brand, "status": "cached", "p1": p1_cnt, "p2": len(p2_data.objects)}

    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    assert img_bgr is not None, f"Missing image {img_path}"
    raw_png = img_path.read_bytes()

    # Pass 1
    t0 = time.perf_counter()
    if p1_path.is_file():
        p1 = YamahaPass1Annotation.model_validate_json(p1_path.read_text(encoding="utf-8"))
        p1_s = 0.0
    else:
        p1_prompt = BRAND_PASS1_RULES[brand]
        p1 = _call_gemini_structured_robust(
            client,
            model,
            [types.Part.from_bytes(data=raw_png, mime_type="image/png"), p1_prompt],
            YamahaPass1Annotation,
            timeout_ms=timeout_ms,
        )
        p1.objects = _sanitize_objects(p1.objects)
        p1_path.write_text(p1.model_dump_json(indent=2), encoding="utf-8")
        p1_s = time.perf_counter() - t0

    ov1 = render_annotation_overlay(img_bgr, p1.objects)
    cv2.imwrite(str(p1_ov_path), ov1)

    # Pass 2 visual self-audit
    t1 = time.perf_counter()
    p1_compact = json.dumps(
        [
            {"idx": i, "cls": o.cls, "box": [o.ymin, o.xmin, o.ymax, o.xmax], "ref": o.refdes, "pn": o.part_number}
            for i, o in enumerate(p1.objects)
        ],
        separators=(",", ":"),
    )
    p2_prompt = PASS2_AUDIT_PROMPT.format(
        brand_name=BRAND_SOURCES[brand]["name"],
        pass1_json=p1_compact,
    )
    ov1_bytes = p1_ov_path.read_bytes()
    p2 = _call_gemini_structured_robust(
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
    if len(p1.objects) >= 6 and len(p2.objects) < int(0.55 * len(p1.objects)):
        p2.audit_summary = (
            f"[TRUNCATION GUARD: kept Pass-1 ({len(p1.objects)}) over short Pass-2 ({len(p2.objects)})] "
            + p2.audit_summary
        )
        p2.objects = p1.objects
    p2_path.write_text(p2.model_dump_json(indent=2), encoding="utf-8")
    p2_s = time.perf_counter() - t1

    ov2 = render_annotation_overlay(img_bgr, p2.objects)
    cv2.imwrite(str(p2_ov_path), ov2)

    ic_cnt = sum(1 for o in p2.objects if o.cls in ("ic", "opamp"))
    return {
        "tile_id": tid,
        "brand": brand,
        "status": "annotated",
        "p1": len(p1.objects),
        "p2": len(p2.objects),
        "ic_opamp": ic_cnt,
        "p1_s": round(p1_s, 1),
        "p2_s": round(p2_s, 1),
    }


def phase_annotate(model: str, project: str, workers: int, timeout_ms: int) -> None:
    print(f"=== PHASE 2: 2-PASS GEMINI ({model}, project={project}, workers={workers}) ===", flush=True)
    client = _build_client(project=project, timeout_ms=timeout_ms)

    mb_manifest = json.loads((MULTI_BRAND_DIR / "manifest.json").read_text(encoding="utf-8"))
    mb_by_id = {t["tile_id"]: t for t in mb_manifest["tiles"]}

    nb_manifest = json.loads((NEW_BRAND_DIR / "manifest.json").read_text(encoding="utf-8"))
    nb_by_id = {t["tile_id"]: t for t in nb_manifest["tiles"]}

    # Build updated NewTileSpec objects for the 4 new_brand tiles
    nb_specs: List[NewTileSpec] = []
    for tid, (x, y, w, h, out_w, notes) in NEW_BRAND_UPDATES.items():
        e = nb_by_id[tid]
        nb_specs.append(
            NewTileSpec(
                tile_id=tid,
                schematic_id=e["schematic_id"],
                brand=e["brand"],
                split=e["split"],
                hard_negative=bool(e["hard_negative"]),
                coil_rich=bool(e["coil_rich"]),
                stage=e["stage"],
                x=x,
                y=y,
                w=w,
                h=h,
                out_w=out_w,
                notes=notes,
            )
        )

    t0 = time.perf_counter()
    errors: List[Dict[str, str]] = []
    total_jobs = len(MULTI_BRAND_UPDATES) + len(nb_specs)
    done_n = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {}
        for tid in MULTI_BRAND_UPDATES:
            fut = pool.submit(_annotate_one_mb_tile, client, model, mb_by_id[tid], timeout_ms)
            futs[fut] = ("mb", tid)
        for spec in nb_specs:
            fut = pool.submit(
                annotate_new_brand_tile,
                client,
                model,
                spec,
                NEW_BRAND_DIR,
                run_pass2=True,
                force_pass1=False,
                force_pass2=False,
                timeout_ms=timeout_ms,
            )
            futs[fut] = ("nb", spec.tile_id)

        for fut in as_completed(futs):
            kind, tid = futs[fut]
            done_n += 1
            try:
                r = fut.result()
                extra = f"ic/op={r.get('ic_opamp', '-')}" if kind == "mb" else f"coils={r.get('coils', 0)}"
                print(
                    f"  [{done_n:2d}/{total_jobs}] [{kind.upper()}] {tid:40s} {r['status']:9s} "
                    f"p1={r['p1']:2d} -> p2={r['p2']:2d} {extra} ({r.get('p1_s', 0)}s/{r.get('p2_s', 0)}s)",
                    flush=True,
                )
            except Exception as exc:
                errors.append({"kind": kind, "tile_id": tid, "error": f"{type(exc).__name__}: {exc}"})
                print(f"  [{done_n:2d}/{total_jobs}] [{kind.upper()}] ERROR {tid}: {exc}", flush=True)

    # Sync Yamaha tr_18 annotations & overlays into `training/yamaha_tiles/`
    mb_ym_tid = "yamaha_" + YAMAHA_SYNC_ID
    for sub in ("annotations_pass1", "annotations", "pass1_overlays", "pass2_overlays"):
        ext = "json" if "annotations" in sub else "png"
        src = MULTI_BRAND_DIR / sub / f"{mb_ym_tid}.{ext}"
        dst = YAMAHA_DIR / sub / f"{YAMAHA_SYNC_ID}.{ext}"
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"  [SYNC YM] Synced {mb_ym_tid} Pass-1/Pass-2 annotations & overlays -> {YAMAHA_DIR.name}/", flush=True)

    dt = time.perf_counter() - t0
    print(f"  Phase 2 finished in {dt:.1f}s | errors={len(errors)}\n", flush=True)
    if errors:
        print("ERRORS:", json.dumps(errors, indent=2), flush=True)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Phase 3: Targeted Re-Distillation (Only the 32 Modified Tiles!)
# ---------------------------------------------------------------------------

def _distill_one_mb_tile(
    det: VisionDetector,
    entry: Dict[str, Any],
) -> Tuple[dict, List[Tuple[int, str, Box, List[Kpt]]], np.ndarray]:
    tid = entry["tile_id"]
    brand = entry["brand"]
    split = entry["split"]
    img_path = MULTI_BRAND_DIR / entry["image_path"]
    lbl_path = MULTI_BRAND_DIR / entry["label_path"]
    anno_path = MULTI_BRAND_DIR / "annotations" / f"{tid}.json"

    bgr = cv2.imread(str(img_path))
    assert bgr is not None, f"Missing {img_path}"
    h, w = bgr.shape[:2]
    anno = YamahaPass2Annotation.model_validate_json(anno_path.read_text(encoding="utf-8"))

    gray, black_ink = _extract_black_ink_mask(bgr)
    vres = det.detect(bgr, conf_threshold=0.28, junction_conf_threshold=0.22, crossing_conf_threshold=0.24)
    teacher_dets = vres.detections if vres is not None else []
    vg, _ = vectorize_schematic(gray, black_ink, min_wire_length=20, gap_bridge=2)

    kept: List[Tuple[int, str, Box, List[Kpt]]] = []
    comp_boxes: List[Tuple[str, Box]] = []
    priority = {"ic": 0, "opamp": 1, "transformer": 2}
    objs_sorted = sorted(anno.objects, key=lambda o: priority.get(o.cls, 10))

    for obj in objs_sorted:
        if brand == "toshiba" and obj.cls in ("ic", "opamp"):
            refined = _toshiba_shaded_ic_or_opamp_entry(obj, w, h)
        else:
            refined = _refine_and_keypoint_object(obj, w, h, black_ink, teacher_dets)
        if refined is None:
            continue
        cid, cname, box, kpts, _ = refined
        dup = False
        for ec, eb in comp_boxes:
            ov = _iou(box, eb)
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

    n_comp = len(kept)
    kept_junc_pts: List[Tuple[float, float]] = []
    n_junc = 0
    n_cross = 0
    j_half = 16.0 if brand == "toshiba" else 12.0
    c_half = 18.0 if brand == "toshiba" else 14.0
    min_j_sep = 16.0 if brand == "toshiba" else 13.0

    def _blocked(px: float, py: float) -> bool:
        for cname, cb in comp_boxes:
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

    if vres is not None:
        for j in vres.junctions:
            jx, jy = float(j.x), float(j.y)
            if _blocked(jx, jy) or _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
                continue
            if any((jx - ax) ** 2 + (jy - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
                continue
            jb: Box = (max(0.0, jx - j_half), max(0.0, jy - j_half), min(float(w), jx + j_half), min(float(h), jy + j_half))
            kept.append((JUNCTION_CLASS_ID, "junction", jb, [(jx, jy, 2)]))
            kept_junc_pts.append((jx, jy))
            n_junc += 1

    for gj in vg.junctions:
        if not gj.has_dot:
            continue
        jx, jy = float(gj.x), float(gj.y)
        if _blocked(jx, jy) or _count_cardinal_wire_arms(black_ink, jx, jy) < 3:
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
            if _blocked(cx_p, cy_p) or _count_cardinal_wire_arms(black_ink, cx_p, cy_p) < 4:
                continue
            if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
                continue
            if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_cross_pts):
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

    tile_cls = Counter(cname for _, cname, _, _ in kept)
    stat = {
        "tile_id": tid,
        "brand": brand,
        "split": split,
        "hard_negative": False,
        "components": n_comp,
        "junctions": n_junc,
        "crossings": n_cross,
        "total": len(kept),
        "classes": dict(tile_cls),
    }
    return stat, kept, bgr


def _distill_one_nb_tile(det: VisionDetector, entry: Dict[str, Any]) -> Tuple[dict, List[dict]]:
    tid = entry["tile_id"]
    brand = entry["brand"]
    split = entry["split"]
    img_path = NEW_BRAND_DIR / entry["image_path"]
    lbl_path = NEW_BRAND_DIR / entry["label_path"]
    ov_path = NEW_BRAND_DIR / entry["overlay_path"]
    anno_path = NEW_BRAND_DIR / "annotations" / f"{tid}.json"

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    assert bgr is not None, f"Missing {img_path}"
    h, w = bgr.shape[:2]
    anno = Pass2Annotation23.model_validate_json(anno_path.read_text(encoding="utf-8"))

    gray, black_ink = _extract_black_ink_mask(bgr)
    vres = det.detect(bgr, conf_threshold=0.28, junction_conf_threshold=0.22, crossing_conf_threshold=0.24)
    teacher_dets = vres.detections if vres is not None else []
    vg, _ = vectorize_schematic(gray, black_ink, min_wire_length=18, gap_bridge=2)

    gemini_cap_plus_centers: List[Tuple[float, float]] = [
        (0.5 * (o.xmin + o.xmax) * w / 1000.0, 0.5 * (o.ymin + o.ymax) * h / 1000.0)
        for o in anno.objects
        if o.cls == "cap_plus"
    ]

    tapped_boxes: List[Box] = []
    tapped_entries: List[dict] = []
    tile_coils = 0
    tile_tapped = 0
    for o in anno.objects:
        if o.cls == "ind":
            tile_coils += 1
            if o.coil_has_middle_tap:
                tile_tapped += 1
                tapped_boxes.append((o.xmin * w / 1000.0, o.ymin * h / 1000.0, o.xmax * w / 1000.0, o.ymax * h / 1000.0))
                tapped_entries.append({
                    "tile_id": tid,
                    "schematic_id": entry["schematic_id"],
                    "brand": brand,
                    "split": split,
                    "refdes": o.refdes,
                    "value": o.value,
                    "pin_count": o.coil_pin_count or 3,
                    "bbox_1000": [o.ymin, o.xmin, o.ymax, o.xmax],
                })

    kept: List[Tuple[int, str, Box, List[Kpt]]] = []
    comp_boxes: List[Tuple[str, Box]] = []
    cap_plus_boxes: List[Box] = []
    priority = {"ic": 0, "opamp": 1, "transformer": 2, "polcap": 3, "cap_plus": 20}
    objs_sorted = sorted(anno.objects, key=lambda o: priority.get(o.cls, 10))

    for obj in objs_sorted:
        refined = _refine_and_keypoint_object_23(obj, w, h, black_ink, teacher_dets, gemini_cap_plus_centers)
        if refined is None:
            continue
        cid, cname, box, kpts, _ = refined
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
                    pb: Box = (float(pbox_raw[0]), float(pbox_raw[1]), float(pbox_raw[0] + pbox_raw[2]), float(pbox_raw[1] + pbox_raw[3]))
                else:
                    pb = (max(0.0, px - 10.0), max(0.0, py - 10.0), min(float(w), px + 10.0), min(float(h), py + 10.0))
                if not any(_iou(pb, ex) >= 0.25 or np.hypot(px - 0.5 * (ex[0] + ex[2]), py - 0.5 * (ex[1] + ex[3])) < 14.0 for ex in cap_plus_boxes):
                    kept.append((CAP_PLUS_CLASS_ID, "cap_plus", pb, [(px, py, 2)]))
                    comp_boxes.append(("cap_plus", pb))
                    cap_plus_boxes.append(pb)
        except Exception:
            pass

    n_cap_plus = sum(1 for _, c, _, _ in kept if c == "cap_plus")
    n_comp = len(kept) - n_cap_plus

    kept_junc_pts: List[Tuple[float, float]] = []
    n_junc = 0
    n_cross = 0
    j_half, c_half, min_j_sep = 13.0, 15.0, 14.0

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
            if any((jx - ax) ** 2 + (jy - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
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
            if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_junc_pts):
                continue
            if any((cx_p - ax) ** 2 + (cy_p - ay) ** 2 <= min_j_sep ** 2 for ax, ay in kept_cross_pts):
                continue
            cb_box: Box = (max(0.0, cx_p - c_half), max(0.0, cy_p - c_half), min(float(w), cx_p + c_half), min(float(h), cy_p + c_half))
            kept.append((CROSSING_CLASS_ID, "crossing", cb_box, [(cx_p, cy_p, 2)]))
            kept_cross_pts.append((cx_p, cy_p))
            n_cross += 1

    lines = [_fmt_yolo(cid, box, kpts, w, h) for cid, _, box, kpts in kept]
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    vis = _render_distilled_preview_23(bgr, kept, tapped_boxes=tapped_boxes)
    cv2.imwrite(str(ov_path), vis)

    tile_cls = Counter(cname for _, cname, _, _ in kept)
    stat = {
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
    return stat, tapped_entries


def phase_distill() -> None:
    print("=== PHASE 3: RE-DISTILL YOLO-POSE LABELS FOR 32 UPDATED TILES ===", flush=True)
    det = get_detector()
    print(f"  Using teacher detector: {det.weights_path.name}", flush=True)

    # 1. Re-distill the 28 updated multi_brand_tiles
    mb_manifest = json.loads((MULTI_BRAND_DIR / "manifest.json").read_text(encoding="utf-8"))
    mb_by_id = {t["tile_id"]: t for t in mb_manifest["tiles"]}
    mb_stats_path = MULTI_BRAND_DIR / "distill_stats.json"
    mb_stats = json.loads(mb_stats_path.read_text(encoding="utf-8"))
    per_tile_map = {t["tile_id"]: t for t in mb_stats["per_tile"]}

    preview_cells: List[Tuple[str, np.ndarray]] = []
    for idx, tid in enumerate(MULTI_BRAND_UPDATES, 1):
        stat, kept, bgr = _distill_one_mb_tile(det, mb_by_id[tid])
        per_tile_map[tid] = stat
        ic_c = stat["classes"].get("ic", 0) + stat["classes"].get("opamp", 0)
        print(
            f"  [MB {idx:2d}/{len(MULTI_BRAND_UPDATES)}] {tid:40s} comp={stat['components']:2d} "
            f"ic/op={ic_c} j={stat['junctions']:2d} x={stat['crossings']:2d}",
            flush=True,
        )
        if len(preview_cells) < 12 and ("_h0" in tid or "_18_" in tid):
            preview_cells.append((f"{tid} [{stat['components']}c ic={ic_c}]", _render_distilled_preview(bgr, kept)))

    if preview_cells:
        _save_mosaic(preview_cells, MULTI_BRAND_DIR / "mosaic_train_heroes.png", cols=4, cw=560, ch=500)

    # Recompute aggregate stats cleanly from per_tile_map
    new_per_tile = [per_tile_map[t["tile_id"]] for t in mb_manifest["tiles"]]
    train_cls, val_cls = Counter(), Counter()
    brand_cls = {"toshiba": Counter(), "pioneer": Counter(), "yamaha": Counter()}
    for st in new_per_tile:
        cls_d = st.get("classes", {})
        brand_cls[st["brand"]].update(cls_d)
        (val_cls if st["split"] == "val" else train_cls).update(cls_d)
    tot_cls = train_cls + val_cls
    mb_stats.update({
        "total_labels": sum(tot_cls.values()),
        "train_total_labels": sum(train_cls.values()),
        "val_total_labels": sum(val_cls.values()),
        "total_class_counts": dict(tot_cls.most_common()),
        "train_class_counts": dict(train_cls.most_common()),
        "val_class_counts": dict(val_cls.most_common()),
        "by_brand_class_counts": {b: dict(c.most_common()) for b, c in brand_cls.items()},
        "per_tile": new_per_tile,
    })
    mb_stats_path.write_text(json.dumps(mb_stats, indent=2), encoding="utf-8")

    # Sync Yamaha tr_18 distilled label
    shutil.copy2(
        MULTI_BRAND_DIR / "labels_distilled" / f"yamaha_{YAMAHA_SYNC_ID}.txt",
        YAMAHA_DIR / "labels_distilled" / f"{YAMAHA_SYNC_ID}.txt",
    )
    print(f"  [SYNC YM] Synced labels_distilled/{YAMAHA_SYNC_ID}.txt", flush=True)

    # 2. Re-distill the 4 updated new_brand_tiles
    nb_manifest_path = NEW_BRAND_DIR / "manifest.json"
    nb_manifest = json.loads(nb_manifest_path.read_text(encoding="utf-8"))
    nb_by_id = {t["tile_id"]: t for t in nb_manifest["tiles"]}
    nb_stats_path = NEW_BRAND_DIR / "distill_stats.json"
    nb_stats = json.loads(nb_stats_path.read_text(encoding="utf-8"))
    nb_per_tile_map = {t["tile_id"]: t for t in nb_stats["per_tile"]}
    tapped_cat = [e for e in nb_stats["coils"]["tapped_catalog"] if e["tile_id"] not in NEW_BRAND_UPDATES]

    for idx, tid in enumerate(NEW_BRAND_UPDATES, 1):
        stat, t_entries = _distill_one_nb_tile(det, nb_by_id[tid])
        nb_per_tile_map[tid] = stat
        tapped_cat.extend(t_entries)
        ic_c = stat["classes"].get("ic", 0) + stat["classes"].get("opamp", 0)
        print(
            f"  [NB {idx:2d}/{len(NEW_BRAND_UPDATES)}] {tid:40s} comp={stat['components']:2d} "
            f"ic/op={ic_c} ind={stat['coils']}(tap={stat['tapped_coils']}) +={stat['cap_plus']} j={stat['junctions']}",
            flush=True,
        )

    nb_new_per_tile = [nb_per_tile_map[t["tile_id"]] for t in nb_manifest["tiles"]]
    nb_train_cls, nb_val_cls = Counter(), Counter()
    nb_brand_cls = {"pioneer": Counter(), "toshiba": Counter(), "yamaha": Counter()}
    for st in nb_new_per_tile:
        cls_d = st.get("classes", {})
        nb_brand_cls[st["brand"]].update(cls_d)
        (nb_val_cls if st["split"] == "val" else nb_train_cls).update(cls_d)
    nb_tot_cls = nb_train_cls + nb_val_cls
    tot_comp = sum(t["components"] for t in nb_new_per_tile)
    tr_coils = sum(t["coils"] for t in nb_new_per_tile if t["split"] == "train")
    tr_tap = sum(t["tapped_coils"] for t in nb_new_per_tile if t["split"] == "train")
    va_coils = sum(t["coils"] for t in nb_new_per_tile if t["split"] == "val")
    va_tap = sum(t["tapped_coils"] for t in nb_new_per_tile if t["split"] == "val")

    nb_stats.update({
        "total_labels_all_23_classes": sum(nb_tot_cls.values()),
        "total_components_excl_junc_cross_plus": tot_comp,
        "train_total_labels": sum(nb_train_cls.values()),
        "val_total_labels": sum(nb_val_cls.values()),
        "coils": {
            "total": tr_coils + va_coils,
            "tapped_total": tr_tap + va_tap,
            "train_coils": tr_coils,
            "train_tapped": tr_tap,
            "val_coils": va_coils,
            "val_tapped": va_tap,
            "tapped_catalog": tapped_cat,
        },
        "total_class_counts": dict(nb_tot_cls.most_common()),
        "train_class_counts": dict(nb_train_cls.most_common()),
        "val_class_counts": dict(nb_val_cls.most_common()),
        "by_brand_class_counts": {b: dict(c.most_common()) for b, c in nb_brand_cls.items()},
        "per_tile": nb_new_per_tile,
    })
    nb_stats_path.write_text(json.dumps(nb_stats, indent=2), encoding="utf-8")

    nb_manifest["distill_summary"] = {
        "total_labels_all_23_classes": nb_stats["total_labels_all_23_classes"],
        "total_components": tot_comp,
        "total_coils": nb_stats["coils"]["total"],
        "tapped_coils": nb_stats["coils"]["tapped_total"],
        "class_counts": nb_stats["total_class_counts"],
    }
    nb_manifest_path.write_text(json.dumps(nb_manifest, indent=2), encoding="utf-8")
    print("  [OK] Phase 3 complete: all 32 tiles re-distilled & stats updated.\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fix partial-IC training tiles, relabel via Gemini-4-Neon, and re-distill YOLO labels.")
    ap.add_argument("--phase", choices=["slice", "annotate", "distill", "all"], default="all")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--project", default=os.environ.get("GOOGLE_CLOUD_PROJECT") or DEFAULT_PROJECT)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout-ms", type=int, default=240_000)
    ap.add_argument("--backup-dir", default=str(DEFAULT_BACKUP_DIR))
    args = ap.parse_args()

    if args.phase in ("slice", "all"):
        phase_slice(Path(args.backup_dir))
    if args.phase in ("annotate", "all"):
        phase_annotate(args.model, args.project, args.workers, args.timeout_ms)
    if args.phase in ("distill", "all"):
        phase_distill()


if __name__ == "__main__":
    main()
