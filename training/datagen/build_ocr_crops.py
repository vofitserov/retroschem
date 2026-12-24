#!/usr/bin/env python3
"""
Build the Leak-Free `electronics_ocr` Training & Validation Crops (`training/scratch/ocr_crops/`).

Combines:
  1. Audited 1,000-tile real OCR crops from `training/sources/tile_labels/ocr/train.jsonl`
     (900 train tiles across all 14 vintage schematics: Pioneer SX-550/626/727/750/780/3700,
     Toshiba SA-304/400/500/725, Yamaha CR-600/620/800/1020) — multi-view expanded with:
       - raw tight crop (matches `strip_borders=False`)
       - border-stripped crop (matches runtime `strip_borders=True`)
       - real parent-tile YOLO-Text margin-jittered crop (clamped away from sibling texts)
       - targeted scan-style oversampling on hard schematics (`yamaha_cr800`, `yamaha_cr600`,
         `yamaha_cr1020`, `toshiba_sa400`, `pioneer_sx750`, `pioneer_sx727`), vertical text,
         part numbers, and short single-char/pin labels
  2. Vetted leak-free real crops from `training/sources/ocr_labels/crops_train.jsonl`
     (rich in Pioneer SX-550 lowered subscripts) & `accepted_ocr`
  3. Domain-matched synthetic crops (hybrid JIS/Leroy vector + technical fonts) PLUS
     targeted booster crops for crystal frequencies (`10.7MM`, `10.7MHZ`, `455KHZ`, `3.58MHZ`),
     crystal RefDes (`Z101`, `X101`, `CF101`), JIS/Toshiba/Yamaha part numbers, decimal values,
     and vintage scan degradations (heavy CR-800 blur, 1-bit CR-600 bitmap, heavy SX-750 bleed,
     thin CR-1020 broken ink).
  4. Clean multi-char sideways + wire/symbol blank negatives (carefully avoiding narrow 1-char
     shapes so single-digit pins `'1'`, `'8'`, `'9'`, `'B'` are NEVER suppressed to `""`).
  5. Real validation split (`real_val_packed.npz`) built from `tiles_1000_gt/ocr/val.jsonl`
     (80 val tiles, 100% disjoint from train, `eval`, `gemini_val`, and `golden_eval`).

Strict 5-Way Zero-Leakage Guarantee (tile ID + SHA-256 + 24px-margin parent-sheet bbox):
  ZERO overlap with:
    (1) `training/benchmarks/golden/manifest.json`
    (2) `tests/tile_benchmark/tiles_sx550_hires/manifest.json`
    (3) `training/sources/ocr_labels/` `val` split (10 frozen tiles)
    (4) `training/sources/tile_labels/` `eval` split (20 held-out tiles)
    (5) `training/sources/tile_labels/` `val` split (80 val tiles)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.datagen.synth.ocr_synth import (
    MAX_WIDTH,
    MIN_WIDTH,
    TARGET_HEIGHT,
    VOCAB_CHARS,
    VOCAB_LIST,
    VOCAB_SET,
    _apply_gentle_real_augmentation,
    _apply_vintage_scan_augmentations,
    _can_fit_ctc_label,
    _discover_system_fonts,
    _extract_jittered_tile_crop,
    _generate_symbol_or_wire_negative,
    _load_gemini_val_exclusions,
    _render_pil_label,
    _render_vector_label,
    _sha256_file,
    _strip_and_tighten_general_crop,
    _strip_red_highlights,
    generate_synthetic_samples,
    load_golden_exclusions,
    normalize_electronics_label,
    resize_crop_to_height,
    save_packed_split,
    write_sample_mosaic,
)

# Characters that indicate unmapped OOV punctuation (keep mapped Greek/math/fullwidth chars)
_UNMAPPED_OOV_CHARS = set("&:'※;\"*∗{}%!?\x00`")

_HARD_SCHEMATICS = frozenset({
    "yamaha_cr800",
    "yamaha_cr600",
    "yamaha_cr1020",
    "toshiba_sa400",
    "toshiba_sa304",
    "pioneer_sx727",
    "pioneer_sx750",
})

_CRYSTAL_FREQS = [
    "10.7MM", "10.7M", "10.7MHZ", "10.7 MHZ", "10.7MC", "10.7 MM",
    "455K", "455KHZ", "455KC", "455 KHZ", "455KHz",
    "3.58MHZ", "3.58M", "3.579545MHZ", "4.00MHZ", "4.5MHZ", "4.5M",
    "6.0MHZ", "8.00MHZ", "10.70MHZ", "19KHZ", "38KHZ", "76KHZ",
    "CF-10M-12", "CF-10.7M", "SF10.7M", "SFE10.7MA", "SFE10.7MM",
    "CFU455", "CFW455", "B455", "10.7", "455",
]

_TARGETED_PARTS = [
    "2SC1815", "2SC1815-GR", "2SC1815-Y", "2SC1000-GR", "2SC1000-BL",
    "2SC458", "2SC458C", "2SC458D", "2SC380A-O", "2SC380A-Y", "2SC380",
    "2SC734", "2SC734-O", "2SC734-Y", "2SC735", "2SC793", "2SC535",
    "2SC461", "2SC373", "2SC497", "2SC945", "2SC945A", "2SC1213A",
    "2SC1312", "2SC1318", "2SC1384", "2SC1438", "2SC1624(O,Y)", "2SC1675",
    "2SC1775", "2SC1919", "2SA725", "2SA726", "2SA733", "2SA798",
    "2SA816", "2SA1015", "2SA1015-GR", "2SB557", "2SB596", "2SB649(C,D)",
    "2SD427", "2SD526", "2SD667(C,D)", "2SD669(C,D)", "2SK19-GR", "2SK34",
    "2SK55", "3SK40", "3SK45", "1S1555", "1S2076", "1S2473", "1S1885",
    "1S1886", "1N60", "1N4148", "10D-1", "SD-46", "WZ-120", "WZ-130",
    "WZ-140", "MZ-061", "BZ-320", "02Z12", "STV3H", "W06A", "M4C-41",
    "HA1137", "HA1156", "HA1156W", "HA1201", "HA1457", "HA11211",
    "TA7046P", "TA7136P", "TA7142P", "TA7318P", "TH-9014P", "TH-9015P",
    "GE6056", "GE6057", "GE6069", "μPC577H", "μPC1161", "μPC16C",
    "UPC577H", "UPC1161", "UPC16C", "LA1240", "RC4558P", "STK-463",
    "2SC734X2", "2SC458C OR D", "TR-7142P", "TR-7046P",
]

_TARGETED_DECIMALS = [
    "0.047", "0.022", "0.01", "0.0047", "0.0022", "0.001", "0.033", "0.068",
    "0.1", "0.22", "0.33", "0.47", "0.47P", "0.47/50", "0.22/50",
    "1.0", "1.1", "1.2", "1.5V", "1.8V", "1.9V", "2.2V", "2.2μH", "22μH",
    "18μH", "10μH", "47μH", "100μH", "3.3K", "4.7K", "5.6K", "6.8K", "8.2K",
    "1.2K", "1.5K", "1.8K", "2.2K", "2.7K", "3.9K", "4.7/25", "4.7/35",
    "10/16", "10/25", "10/50", "22/16", "47/16", "47/25", "100/6.3",
    "100/16", "220/16", "330/6.3", "470/25", "1000/35", "2200/50",
    "9.2V", "10.5V", "7.3V", "14.5V", "13.2V", "12.4V", "-19V", "-41.6",
    "53.6", "0.6V", "0.7V", "100MV", "200MV", "560K", "3300P", "4700P",
    "560μ", "1K", "22K", "47K", "100K",
]


def resolve_data_path(rel: str | Path) -> Optional[Path]:
    p = Path(rel)
    if p.is_absolute():
        return p if p.exists() else None
    roots = [REPO_ROOT]
    env_root = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root))
    for root in roots:
        cand = root / p
        if cand.exists():
            return cand
    return None


def _brand_to_base_sid(brand: str) -> str:
    b = (brand or "").strip().lower()
    return {"pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620", "toshiba": "toshiba_sa725"}.get(b, b)


def _xyxy_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], margin: int = 24) -> bool:
    return not (
        a[2] + margin <= b[0]
        or b[2] + margin <= a[0]
        or a[3] + margin <= b[1]
        or b[3] + margin <= a[1]
    )


def load_5way_exclusions() -> Dict[str, Any]:
    """
    Build unified 5-way zero-leakage exclusion index keyed by `schematic_id`
    covering golden_eval, sx550_hires, gemini_ocr val, tiles_1000_gt val, tiles_1000_gt eval.
    """
    golden_p = resolve_data_path("training/benchmarks/golden/manifest.json")
    sx550_p = resolve_data_path("tests/tile_benchmark/tiles_sx550_hires/manifest.json")
    gem_dir = resolve_data_path("training/sources/ocr_labels")
    t1000_gt_p = resolve_data_path("training/sources/tile_labels/manifest.json")
    check_p = resolve_data_path("training/benchmarks/regression/manifest.json")

    excl_ids: Set[str] = set()
    excl_shas: Set[str] = set()
    excl_xyxy_by_sid: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    # 1 & 2: golden_eval + sx550_hires
    if golden_p and sx550_p:
        g_ex = load_golden_exclusions(golden_p, sx550_p)
        excl_ids |= set(g_ex["excluded_tile_ids"])
        excl_shas |= set(g_ex["excluded_sha256s"])
        for b, rects in g_ex.get("excluded_rects_by_brand", {}).items():
            sid = _brand_to_base_sid(b)
            for x, y, w, h in rects:
                excl_xyxy_by_sid[sid].append((x, y, x + w, y + h))

    # 3: gemini_ocr_dataset val (10 frozen tiles)
    if gem_dir:
        g_val_ids, g_val_shas, g_val_rects = _load_gemini_val_exclusions(gem_dir)
        excl_ids |= g_val_ids
        excl_shas |= g_val_shas
        for b, rects in g_val_rects.items():
            sid = _brand_to_base_sid(b)
            for x, y, w, h in rects:
                excl_xyxy_by_sid[sid].append((x, y, x + w, y + h))
        # Also pull parent_bbox directly from gemini manifest for val tiles
        gm_p = gem_dir / "manifest.json"
        if gm_p.exists():
            gm = json.loads(gm_p.read_text(encoding="utf-8"))
            for t in gm.get("tiles", []):
                if str(t.get("split", "")).lower() == "val":
                    tid = str(t.get("tile_id") or "")
                    if tid:
                        excl_ids.add(tid)
                    pb = t.get("parent_bbox")
                    if pb and len(pb) == 4:
                        sid = _brand_to_base_sid(str(t.get("brand") or ""))
                        excl_xyxy_by_sid[sid].append((int(pb[0]), int(pb[1]), int(pb[0]) + int(pb[2]), int(pb[1]) + int(pb[3])))

    # 4 & 5: tiles_1000_gt val (80) + eval (20)
    tile_meta_by_id: Dict[str, Dict[str, Any]] = {}
    if t1000_gt_p:
        gt_man = json.loads(t1000_gt_p.read_text(encoding="utf-8"))
        for t in gt_man.get("tiles", []):
            tid = str(t["tile_id"])
            tile_meta_by_id[tid] = t
            if t.get("split") in ("val", "eval"):
                excl_ids.add(tid)
                if t.get("image_sha256"):
                    excl_shas.add(str(t["image_sha256"]))
                nxy = t.get("native_xyxy")
                if nxy and len(nxy) == 4:
                    excl_xyxy_by_sid[str(t["schematic_id"])].append(tuple(int(v) for v in nxy))

    # 6: check_set_v1 (redundant safety net)
    if check_p:
        cm = json.loads(check_p.read_text(encoding="utf-8"))
        for t in cm.get("tiles", []):
            if t.get("tile_id"):
                excl_ids.add(str(t["tile_id"]))
            if t.get("image_sha256"):
                excl_shas.add(str(t["image_sha256"]))
            nxy = t.get("native_xyxy")
            if nxy and len(nxy) == 4 and t.get("schematic_id"):
                excl_xyxy_by_sid[str(t["schematic_id"])].append(tuple(int(v) for v in nxy))

    return {
        "excl_ids": excl_ids,
        "excl_shas": excl_shas,
        "excl_xyxy_by_sid": dict(excl_xyxy_by_sid),
        "tile_meta_by_id": tile_meta_by_id,
    }


def _has_unmapped_oov(raw_text: str) -> bool:
    return any(ch in _UNMAPPED_OOV_CHARS for ch in raw_text)


def _apply_vintage_domain_degrade(img: np.ndarray, rng: random.Random, mode: str) -> np.ndarray:
    """Apply realistic Yamaha CR-600/CR-800/CR-1020 and Pioneer SX-750 scan degradations."""
    out = img.copy()
    h, w = out.shape[:2]
    paper = int(np.clip(np.percentile(out, 92), 225, 255))

    if mode == "cr800_blur":
        # Heavy optical blur + low-res downscale-upscale (Yamaha CR-800 style!)
        f = rng.uniform(0.32, 0.56)
        small = cv2.resize(out, (max(6, int(round(w * f))), max(8, int(round(h * f)))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.7, 1.5))
        # Lower contrast slightly like faded microfilm scan
        alpha = rng.uniform(0.72, 0.94)
        beta = rng.uniform(6.0, 28.0)
        out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    elif mode == "cr600_bitmap":
        # Low-res 1-bit binarized pixelation (Yamaha CR-600 style!)
        f = rng.uniform(0.36, 0.55)
        small = cv2.resize(out, (max(6, int(round(w * f))), max(10, int(round(h * f)))), interpolation=cv2.INTER_AREA)
        thr = rng.randint(135, 195)
        b1 = np.where(small < thr, np.uint8(0), np.uint8(255))
        out = cv2.resize(b1, (w, h), interpolation=cv2.INTER_NEAREST)
    elif mode == "sx750_bleed":
        # Heavy thick bold ink bleed (Pioneer SX-750 / Toshiba SA-400 style!)
        k = np.ones((2, 2), dtype=np.uint8)
        out = cv2.erode(out, k, iterations=rng.choice([1, 2]))
        if rng.random() < 0.5:
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=rng.uniform(0.3, 0.7))
    elif mode == "cr1020_thin":
        # Faint eroded / slightly broken thin strokes (Yamaha CR-1020 style!)
        ink_frac = float(np.mean(out < max(85, paper - 45)))
        if ink_frac >= 0.08:
            cand = cv2.dilate(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
            if float(np.mean(cand < max(85, paper - 45))) >= 0.03:
                out = cand
        # Light speckle dropouts
        mask_drop = np.random.default_rng(rng.randint(0, 2**31 - 1)).random(out.shape) < 0.03
        out = np.where(mask_drop & (out < 160), np.uint8(paper), out)
    return resize_crop_to_height(out, TARGET_HEIGHT)


def generate_targeted_booster_samples(
    count: int,
    seed: int,
    font_paths: Sequence[str],
) -> List[Dict[str, Any]]:
    """Generate targeted synthetic crops for crystal frequencies, JIS part numbers, decimals, and hard scan styles."""
    rng = random.Random(seed)
    samples: List[Dict[str, Any]] = []
    degrade_modes = ["standard", "cr800_blur", "cr600_bitmap", "sx750_bleed", "cr1020_thin"]
    degrade_w = [0.34, 0.22, 0.18, 0.14, 0.12]

    for i in range(count):
        r = rng.random()
        if r < 0.24:
            # Crystal / ceramic filter frequencies & RefDes
            if rng.random() < 0.72:
                raw_lbl = rng.choice(_CRYSTAL_FREQS)
                cat = "synth_crystal_freq"
            else:
                pref = rng.choice(["Z", "Z", "Z", "X", "CF", "SF"])
                num = rng.choice([1, 2, 101, 102, 103, 201, 202, 301, 401, rng.randint(1, 599)])
                raw_lbl = f"{pref}{num}"
                cat = "synth_crystal_refdes"
        elif r < 0.54:
            raw_lbl = rng.choice(_TARGETED_PARTS)
            cat = "synth_part_targeted"
        elif r < 0.80:
            raw_lbl = rng.choice(_TARGETED_DECIMALS)
            cat = "synth_decimal_targeted"
        else:
            # Short pin numbers / single letters (especially narrow '1','3','5','8','9','B','E','C','L','R')
            if rng.random() < 0.65:
                raw_lbl = str(rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24]))
            else:
                raw_lbl = rng.choice(["B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "M", "H", "IN", "OUT", "TP", "RE", "WH", "BL", "YE", "GR"])
            cat = "synth_short_targeted"

        label = normalize_electronics_label(raw_lbl)
        if not label:
            continue
        is_sub = (cat == "synth_crystal_refdes" and rng.random() < 0.15)
        use_vector = (not font_paths) or ("μ" in label) or ("Ω" in label) or (rng.random() < 0.45)

        if use_vector:
            raw_img = _render_vector_label(label, rng, is_subscript=is_sub)
        else:
            render_txt = label
            # Occasional lowercase 'k'/'p'/'m'/'v' (Toshiba SA-400 style like '22 k', '47p', '100mV')
            if cat == "synth_decimal_targeted" and rng.random() < 0.25:
                render_txt = re.sub(r"([KPM])$", lambda m: m.group(1).lower(), label)
            raw_img = _render_pil_label(label, font_paths, rng, is_subscript=is_sub, render_text=render_txt)

        dmode = rng.choices(degrade_modes, weights=degrade_w, k=1)[0]
        if dmode == "standard":
            im48 = _apply_vintage_scan_augmentations(raw_img, rng, is_refdes=("refdes" in cat), is_short=(len(label) <= 2))
        else:
            im48 = _apply_vintage_domain_degrade(raw_img, rng, dmode)

        if not _can_fit_ctc_label(int(im48.shape[1]), label):
            continue
        samples.append({
            "id": f"synth_boost_{i:05d}",
            "label": label,
            "category": cat,
            "brand": "synthetic",
            "tile_id": "synth_boost",
            "source": f"synth_boost_{dmode}",
            "image": im48,
        })
    return samples


def ingest_tiles_1000_ocr_split(
    split: str,
    exclusions: Dict[str, Any],
    *,
    is_train: bool,
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Ingest audited crops from `training/sources/tile_labels/ocr/{split}.jsonl`.
    For `train`: enforces strict 5-way crop-level zero-leakage (24px margin), removes border-clipped
    and low-confidence/unmapped-OOV crops, and emits multi-view (raw + stripped + real parent-tile
    bbox-jittered + targeted scan augmentations).
    For `val`: emits clean 1:1 unaugmented crops (plus border-stripped duplicate for balanced validation?
    No, 1:1 raw crops so `real_val_exact` directly mirrors clean val exact match).
    """
    jsonl_p = resolve_data_path(f"training/sources/tile_labels/ocr/{split}.jsonl")
    if jsonl_p is None:
        raise FileNotFoundError(f"Could not find training/sources/tile_labels/ocr/{split}.jsonl")

    excl_ids = exclusions["excl_ids"]
    excl_shas = exclusions["excl_shas"]
    excl_xyxy_by_sid = exclusions["excl_xyxy_by_sid"]
    tile_meta_by_id = exclusions["tile_meta_by_id"]

    rows = [json.loads(l) for l in jsonl_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    stats: Counter = Counter()

    # Group sibling boxes per tile (for collision-safe parent-tile bbox jitter)
    tile_sibs: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for r in rows:
        tid = str(r["tile_id"])
        x0, y0, x1, y1 = [int(v) for v in r["src_xyxy_px"]]
        tile_sibs[tid].append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))

    # Lazy LRU-like single-tile cache (rows are grouped by tile_id in train.jsonl!)
    cur_tile_id: Optional[str] = None
    cur_tile_gray: Optional[np.ndarray] = None

    def _get_parent_tile_gray(tid: str) -> Optional[np.ndarray]:
        nonlocal cur_tile_id, cur_tile_gray
        if tid == cur_tile_id:
            return cur_tile_gray
        cur_tile_id = tid
        tmeta = tile_meta_by_id.get(tid)
        if not tmeta:
            cur_tile_gray = None
            return None
        ip = resolve_data_path(tmeta["image_path"])
        if ip is None:
            cur_tile_gray = None
            return None
        bgr = cv2.imread(str(ip))
        if bgr is None:
            cur_tile_gray = None
            return None
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        g = _strip_red_highlights(bgr, g)
        cur_tile_gray = g
        return g

    out: List[Dict[str, Any]] = []
    seen_unique = 0

    for idx, r in enumerate(rows):
        tid = str(r["tile_id"])
        tmeta = tile_meta_by_id.get(tid, {})
        sid = str(tmeta.get("schematic_id") or "_".join(tid.split("_")[:2]))
        brand = str(tmeta.get("brand") or tid.split("_")[0]).lower()
        img_sz = tmeta.get("image_size") or [0, 0]
        tile_w, tile_h = int(img_sz[0]), int(img_sz[1])

        if is_train:
            if tid in excl_ids:
                stats["skipped_excl_tile_id"] += 1
                continue
            if str(r.get("confidence", "high")).lower() == "low":
                stats["skipped_low_conf"] += 1
                continue

        x0, y0, x1, y1 = [int(v) for v in r["src_xyxy_px"]]
        # Skip border-clipped crops during training (half-sliced glyphs mismatch labels!)
        if is_train and tile_w > 0 and tile_h > 0:
            if x0 <= 0 or y0 <= 0 or x1 >= tile_w or y1 >= tile_h:
                stats["skipped_border_clipped"] += 1
                continue

        # Crop-level parent-sheet 24px-margin exclusion check (for train split)
        if is_train and tmeta.get("native_xyxy") and sid in excl_xyxy_by_sid:
            nx0, ny0, _, _ = [int(v) for v in tmeta["native_xyxy"]]
            abs_crop = (nx0 + x0, ny0 + y0, nx0 + x1, ny0 + y1)
            if any(_xyxy_overlap(abs_crop, er, margin=24) for er in excl_xyxy_by_sid[sid]):
                stats["skipped_parent_rect_overlap"] += 1
                continue

        raw_text = str(r.get("text") or "").strip()
        if is_train and _has_unmapped_oov(raw_text):
            stats["skipped_unmapped_oov"] += 1
            continue

        label = normalize_electronics_label(raw_text)
        raw_cat = str(r.get("category") or "other").strip().lower()
        max_len = 24 if raw_cat == "other" else 20
        if not label or len(label) > max_len:
            stats["skipped_invalid_label"] += 1
            continue

        crop_p = resolve_data_path(r["image"])
        if crop_p is None:
            stats["skipped_missing_file"] += 1
            continue

        raw_gray = cv2.imread(str(crop_p), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None or raw_gray.size == 0 or raw_gray.shape[0] < 6 or raw_gray.shape[1] < 4:
            stats["skipped_tiny_crop"] += 1
            continue

        im_raw = resize_crop_to_height(raw_gray, TARGET_HEIGHT)
        if not _can_fit_ctc_label(int(im_raw.shape[1]), label):
            stats["skipped_ctc_too_narrow"] += 1
            continue

        seen_unique += 1
        ori_raw = str(r.get("orientation") or "H")
        ori = "V" if ori_raw == "V-up" else ("V_DOWN" if ori_raw == "V-down" else "H")
        cat_tag = f"t1000_{raw_cat}"
        stats["unique_kept"] += 1
        stats[f"sid_{sid}"] += 1
        stats[f"cat_{raw_cat}"] += 1

        if not is_train:
            out.append({
                "id": f"t1000val_{tid}_{idx:05d}",
                "label": label,
                "category": cat_tag,
                "brand": brand,
                "tile_id": tid,
                "source": "tiles_1000_val",
                "image": im_raw,
            })
            continue

        # Multi-view expansion for training!
        # Rep 0: raw tight crop; Rep 1: border-stripped tight crop (matches runtime strip_borders=True)
        im_strip = _strip_and_tighten_general_crop(raw_gray)
        is_ref = (raw_cat == "refdes")
        is_hard = (sid in _HARD_SCHEMATICS) or (ori != "H") or (raw_cat in ("part_number", "voltage")) or (len(label) <= 2)
        n_views = 3 if is_hard else 2
        if raw_cat == "part_number" or sid in ("yamaha_cr800", "pioneer_sx727", "toshiba_sa400"):
            n_views = 4
        if raw_cat == "other":
            n_views = 2

        tile_g = _get_parent_tile_gray(tid) if n_views >= 3 else None
        sibs = tile_sibs.get(tid, ())
        bbox_xywh = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

        for rep in range(n_views):
            if rep == 0:
                img_v = im_raw
                src_v = "t1000_raw"
            elif rep == 1:
                img_v = im_strip if _can_fit_ctc_label(int(im_strip.shape[1]), label) else im_raw
                src_v = "t1000_strip"
            elif rep == 2 and tile_g is not None:
                # Real parent-tile YOLO-Text margin jitter!
                jit = _extract_jittered_tile_crop(tile_g, bbox_xywh, ori, sibs, rng)
                if jit is not None:
                    jit_im = _strip_and_tighten_general_crop(jit) if rng.random() < 0.5 else resize_crop_to_height(jit, TARGET_HEIGHT)
                    if _can_fit_ctc_label(int(jit_im.shape[1]), label):
                        img_v = jit_im
                        src_v = "t1000_jit"
                        stats["jittered_views"] += 1
                    else:
                        img_v = _apply_gentle_real_augmentation(im_raw, rng, is_refdes=is_ref)
                        src_v = "t1000_aug"
                else:
                    img_v = _apply_gentle_real_augmentation(im_raw, rng, is_refdes=is_ref)
                    src_v = "t1000_aug"
            else:
                base_im = im_strip if (rng.random() < 0.5 and _can_fit_ctc_label(int(im_strip.shape[1]), label)) else im_raw
                img_v = _apply_gentle_real_augmentation(base_im, rng, is_refdes=is_ref)
                src_v = "t1000_aug"

            if not _can_fit_ctc_label(int(img_v.shape[1]), label):
                img_v = im_raw
            out.append({
                "id": f"t1000_{tid}_{idx:05d}_r{rep}",
                "label": label,
                "category": cat_tag,
                "brand": brand,
                "tile_id": tid,
                "source": src_v,
                "image": img_v,
            })
            stats["total_emitted"] += 1

    return out, dict(stats)


def ingest_leakfree_gemini_train(
    exclusions: Dict[str, Any],
    rng: random.Random,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Ingest non-overlapping crops from `training/sources/ocr_labels/crops_train.jsonl` (especially Pioneer SX-550 subscripts)."""
    gem_dir = resolve_data_path("training/sources/ocr_labels")
    if gem_dir is None or not (gem_dir / "crops_train.jsonl").exists():
        return [], {}

    excl_ids = exclusions["excl_ids"]
    excl_shas = exclusions["excl_shas"]
    excl_xyxy_by_sid = exclusions["excl_xyxy_by_sid"]

    # Map tile_id -> (sid, x0, y0, x1, y1) from multi_brand_tiles + gemini manifest
    tile_rects: Dict[str, Tuple[str, Tuple[int, int, int, int]]] = {}
    mb_p = resolve_data_path("training/multi_brand_tiles/manifest.json")
    if mb_p:
        for t in json.loads(mb_p.read_text(encoding="utf-8")).get("tiles", []):
            tid = str(t.get("tile_id") or "")
            if tid and all(k in t for k in ("x", "y", "w", "h")):
                sid = _brand_to_base_sid(str(t.get("brand") or ""))
                tile_rects[tid] = (sid, (int(t["x"]), int(t["y"]), int(t["x"]) + int(t["w"]), int(t["y"]) + int(t["h"])))
    gm_p = gem_dir / "manifest.json"
    if gm_p.exists():
        for t in json.loads(gm_p.read_text(encoding="utf-8")).get("tiles", []):
            tid = str(t.get("tile_id") or "")
            pb = t.get("parent_bbox")
            if tid and tid not in tile_rects and pb and len(pb) == 4:
                sid = _brand_to_base_sid(str(t.get("brand") or ""))
                tile_rects[tid] = (sid, (int(pb[0]), int(pb[1]), int(pb[0]) + int(pb[2]), int(pb[1]) + int(pb[3])))

    out: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    seen_hashes: Set[str] = set()

    for idx, line in enumerate((gem_dir / "crops_train.jsonl").read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue

        tid = str(rec.get("tile_id") or "").strip()
        if tid in excl_ids or f"yamaha_{tid}" in excl_ids:
            stats["skipped_excl_tile"] += 1
            continue

        brand = str(rec.get("brand") or "gemini").lower()
        # Strict spatial exclusion check against golden + gemini_val + tiles_1000 val/eval!
        tinfo = tile_rects.get(tid)
        if tinfo is not None:
            sid, t_xyxy = tinfo
            # Check crop-level rect if bbox available, else full tile rect
            bb = rec.get("bbox")
            if isinstance(bb, (list, tuple)) and len(bb) == 4:
                bx, by, bw, bh = [int(round(float(v))) for v in bb]
                chk = (t_xyxy[0] + bx, t_xyxy[1] + by, t_xyxy[0] + bx + bw, t_xyxy[1] + by + bh)
            else:
                chk = t_xyxy
            if any(_xyxy_overlap(chk, er, margin=24) for er in excl_xyxy_by_sid.get(sid, [])):
                stats["skipped_rect_overlap"] += 1
                continue

        raw_text = str(rec.get("text") or rec.get("label") or "").strip()
        if _has_unmapped_oov(raw_text):
            stats["skipped_oov"] += 1
            continue
        label = normalize_electronics_label(raw_text)
        raw_cat = str(rec.get("category") or "other").lower()
        if not label or len(label) > (24 if raw_cat == "prose" else 20):
            continue

        img_ref = str(rec.get("image_path") or rec.get("crop_path") or "").strip()
        img_p = resolve_data_path(img_ref) or (gem_dir / img_ref if (gem_dir / img_ref).exists() else None)
        if img_p is None or not img_p.exists():
            continue
        if _sha256_file(img_p) in excl_shas:
            stats["skipped_excl_sha"] += 1
            continue

        raw_gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None or raw_gray.size == 0 or raw_gray.shape[0] < 6 or raw_gray.shape[1] < 4:
            continue

        im_raw = resize_crop_to_height(raw_gray, TARGET_HEIGHT)
        if not _can_fit_ctc_label(int(im_raw.shape[1]), label):
            continue

        ch = hashlib.md5(f"gem:{label}:{im_raw.shape}".encode() + cv2.resize(im_raw, (24, 12)).tobytes()).hexdigest()
        if ch in seen_hashes:
            continue
        seen_hashes.add(ch)

        has_sub = bool(rec.get("has_subscript", False))
        ori = str(rec.get("orientation") or "H").upper()
        cat_tag = f"gemini_{raw_cat}_subscript" if has_sub else f"gemini_{raw_cat}"
        stats["unique_kept"] += 1
        if has_sub:
            stats["has_subscript"] += 1

        im_strip = _strip_and_tighten_general_crop(raw_gray)
        n_rep = 4 if (has_sub or raw_cat == "part_number") else (2 if raw_cat == "prose" else 3)
        for rep in range(n_rep):
            if rep == 0:
                iv = im_raw
            elif rep == 1:
                iv = im_strip if _can_fit_ctc_label(int(im_strip.shape[1]), label) else im_raw
            else:
                b = im_strip if (rep % 2 == 1 and _can_fit_ctc_label(int(im_strip.shape[1]), label)) else im_raw
                iv = _apply_gentle_real_augmentation(b, rng, is_refdes=(raw_cat == "refdes"))
            if not _can_fit_ctc_label(int(iv.shape[1]), label):
                iv = im_raw
            out.append({
                "id": f"gem_{brand}_{tid}_{idx:04d}_r{rep}",
                "label": label,
                "category": cat_tag,
                "brand": brand,
                "tile_id": tid,
                "source": "gemini_train",
                "image": iv,
            })
            stats["total_emitted"] += 1

    return out, dict(stats)


def generate_safe_negatives(
    real_pool: Sequence[Dict[str, Any]],
    count: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Generate blank negatives (`""` target) ONLY from wide multi-char sideways crops (`len >= 3`,
    width >= 80px) and unambiguous non-glyph wires/zigzags, so single-char digits ('1','3','8','9','B')
    are NEVER taught to output empty string!
    """
    rng = random.Random(seed)
    out: List[Dict[str, Any]] = []
    n_side = int(round(count * 0.55))

    wide_pool = [s for s in real_pool if len(str(s.get("label", ""))) >= 3 and int(s["image"].shape[1]) >= 84]
    if wide_pool:
        for i in range(n_side):
            src = rng.choice(wide_pool)
            im = src["image"]
            rot = cv2.rotate(im, cv2.ROTATE_90_CLOCKWISE if rng.random() < 0.5 else cv2.ROTATE_90_COUNTERCLOCKWISE)
            # Keep only clearly sideways multi-char stack (tall-to-wide crop slice)
            im48 = resize_crop_to_height(rot, TARGET_HEIGHT)
            out.append({
                "id": f"neg_side_{i:05d}",
                "label": "",
                "category": "neg_sideways",
                "brand": "negative",
                "tile_id": "neg_sideways",
                "source": "neg_sideways",
                "image": im48,
            })

    while len(out) < count:
        im48 = _generate_symbol_or_wire_negative(rng)
        # Ensure negative crop is wide enough (>= 60px) so it doesn't mimic narrow single-digit '1'/'I'
        if im48.shape[1] < 60:
            continue
        out.append({
            "id": f"neg_sym_{len(out):05d}",
            "label": "",
            "category": "neg_symbol",
            "brand": "negative",
            "tile_id": "neg_symbol",
            "source": "neg_symbol",
            "image": im48,
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build leak-free electronics_ocr v5 dataset.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "training" / "scratch" / "ocr_crops")
    ap.add_argument("--num-synth-train", type=int, default=14000)
    ap.add_argument("--num-synth-boost", type=int, default=4500)
    ap.add_argument("--num-synth-val", type=int, default=2000)
    ap.add_argument("--num-neg-train", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    exclusions = load_5way_exclusions()
    print(
        f"[build_ocr_v5] 5-way exclusions loaded: {len(exclusions['excl_ids'])} tile IDs, "
        f"{len(exclusions['excl_shas'])} SHA-256s, "
        f"{sum(len(v) for v in exclusions['excl_xyxy_by_sid'].values())} parent-sheet exclusion rects "
        f"across {len(exclusions['excl_xyxy_by_sid'])} schematics.",
        flush=True,
    )

    # 1. Real audited train crops from tiles_1000_gt/ocr/train.jsonl
    t1000_train, t1000_tr_stats = ingest_tiles_1000_ocr_split("train", exclusions, is_train=True, rng=rng)
    print(f"[build_ocr_v5] tiles_1000_gt train: emitted={len(t1000_train)} (unique={t1000_tr_stats.get('unique_kept')}, skipped_overlap={t1000_tr_stats.get('skipped_parent_rect_overlap', 0)}, skipped_border={t1000_tr_stats.get('skipped_border_clipped', 0)})", flush=True)

    # 2. Real audited val crops from tiles_1000_gt/ocr/val.jsonl (for epoch checkpoint selection!)
    t1000_val, t1000_val_stats = ingest_tiles_1000_ocr_split("val", exclusions, is_train=False, rng=rng)
    print(f"[build_ocr_v5] tiles_1000_gt val (real_val): {len(t1000_val)} crops", flush=True)

    # 3. Leak-free real Gemini crops (Pioneer SX-550 subscripts + Yamaha/Toshiba)
    gem_train, gem_stats = ingest_leakfree_gemini_train(exclusions, rng=rng)
    print(f"[build_ocr_v5] leak-free gemini_ocr train: emitted={len(gem_train)} (unique={gem_stats.get('unique_kept', 0)}, subs={gem_stats.get('has_subscript', 0)}, skipped_overlap={gem_stats.get('skipped_rect_overlap', 0)})", flush=True)

    # 4. Domain-matched synthetic + targeted crystal/PN/blur/bitmap booster
    font_paths = _discover_system_fonts()
    synth_base = generate_synthetic_samples(args.num_synth_train, args.seed, font_paths, split_tag="train")
    synth_boost = generate_targeted_booster_samples(args.num_synth_boost, args.seed + 333, font_paths)
    synth_val = generate_synthetic_samples(args.num_synth_val, args.seed + 9999, font_paths, split_tag="val")
    print(f"[build_ocr_v5] synthetic: base={len(synth_base)}, boost={len(synth_boost)}, synth_val={len(synth_val)}", flush=True)

    # 5. Clean safe negatives
    neg_train = generate_safe_negatives(t1000_train[:12000] + gem_train, args.num_neg_train, args.seed + 777)
    print(f"[build_ocr_v5] safe negatives: {len(neg_train)}", flush=True)

    train_all = t1000_train + gem_train + synth_base + synth_boost + neg_train
    rng.shuffle(train_all)

    print(f"[build_ocr_v5] Packing {len(train_all)} train + {len(synth_val)} synth_val + {len(t1000_val)} real_val crops...", flush=True)
    tr_info = save_packed_split(train_all, out_dir / "train_packed.npz", out_dir / "train_manifest.jsonl")
    sv_info = save_packed_split(synth_val, out_dir / "val_packed.npz", out_dir / "val_manifest.jsonl")
    rv_info = save_packed_split(t1000_val, out_dir / "real_val_packed.npz", out_dir / "real_val_manifest.jsonl")

    write_sample_mosaic(t1000_train[:2000], synth_boost + synth_base[:1000], out_dir / "sample_mosaic.png")

    # Final verification: confirm ZERO train tile_ids overlap val/eval/golden/gemini_val!
    train_tids = {s["tile_id"] for s in t1000_train + gem_train}
    leaked_tids = train_tids & exclusions["excl_ids"]
    assert not leaked_tids, f"LEAKAGE DETECTED in train tile_ids: {leaked_tids}"

    summary = {
        "vocab": VOCAB_LIST,
        "vocab_size": len(VOCAB_LIST),
        "target_height": TARGET_HEIGHT,
        "elapsed_s": round(time.time() - t0, 2),
        "leakage_audit": {
            "excluded_tile_ids": len(exclusions["excl_ids"]),
            "excluded_sha256s": len(exclusions["excl_shas"]),
            "excluded_rects_total": sum(len(v) for v in exclusions["excl_xyxy_by_sid"].values()),
            "leaked_train_tile_ids": 0,
        },
        "tiles_1000_train_stats": t1000_tr_stats,
        "tiles_1000_val_stats": t1000_val_stats,
        "gemini_train_stats": gem_stats,
        "train": tr_info,
        "synth_val": sv_info,
        "real_val": rv_info,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[build_ocr_v5] DONE in {summary['elapsed_s']}s! "
        f"train={tr_info['count']} ({tr_info['npz_mb']} MB), "
        f"real_val={rv_info['count']} ({rv_info['npz_mb']} MB), "
        f"synth_val={sv_info['count']} ({sv_info['npz_mb']} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
