#!/usr/bin/env python3
"""
Zero-HITL Vintage Electronics OCR Dataset Harvester (Real + Domain-Matched Synthetic).

Builds `training/ocr_dataset/` containing:
  1. Real schematic label crops harvested from ALL non-val / non-golden tiles in:
       - `training/multi_brand_tiles/` (Pioneer SX-550, Yamaha CR-620, Toshiba SA-725)
       - `training/yamaha_tiles/` (deduplicated against multi_brand_tiles)
       - `training/gemini_ic_tiles/`
       - `training/self_improve_staging/accepted_ocr/` (consensus-accepted self-improve crops)
     Strictly enforces ZERO data leakage against `training/golden_eval/manifest.json`
     and `tests/tile_benchmark/tiles_sx550_hires/manifest.json` by BOTH tile-ID / SHA-256
     AND parent-sheet pixel-bbox intersection checks (with safety margin).
  2. ~25,000 train + ~2,000 synthetic val vintage electronics crops rendered with a
     hybrid Parametric Vintage JIS/Leroy Vector Drafting Renderer + System Technical
     Fonts, faithfully reproducing:
       - Lowered-subscript RefDes (`R57`, `C107`, `R61`, `C75`, `Q16`, `VR701`, `U1A`)
         with Japanese drafting hooked `7`, closed-loop `6`/`9`/`0`, touching digits,
         and clipped border wires / bottom resistor zigzag teeth
       - Full-height Yamaha / Toshiba RefDes
       - Nominal component values (`100K`, `4.7M`, `47/25`, `0.01`, `47P`, `10/16`)
       - Vintage semiconductor & IC part numbers (`2SC1312`, `HA1156W-P`, `WZ-140`, etc.)

Outputs:
  - `training/ocr_dataset/train_packed.npz`
  - `training/ocr_dataset/val_packed.npz`        (synthetic val)
  - `training/ocr_dataset/real_val_packed.npz`   (real tile-disjoint held-out val)
  - `training/ocr_dataset/train_manifest.jsonl`, `val_manifest.jsonl`, `real_val_manifest.jsonl`
  - `training/ocr_dataset/real_crops/*.png`
  - `training/ocr_dataset/dataset_stats.json`
  - `training/ocr_dataset/sample_mosaic.png`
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
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_ocr_runtime_venv() -> None:
    """If invoked via `.venv-train` (which lacks scipy/onnxruntime) for full real-tile scanning, re-exec via `.venv`."""
    if os.environ.get("_OCR_HARVEST_REEXEC") == "1" or "--skip-real" in sys.argv or "--reuse-real" in sys.argv:
        return
    try:
        import onnxruntime  # noqa: F401
        import scipy  # noqa: F401
        return
    except ImportError:
        venv_py = REPO_ROOT / ".venv" / "bin" / "python"
        if venv_py.exists() and os.path.abspath(sys.executable) != str(venv_py):
            os.environ["_OCR_HARVEST_REEXEC"] = "1"
            os.execv(str(venv_py), [str(venv_py), *sys.argv])


# ---------------------------------------------------------------------------
# Shared 47-Token Electronics-Only Vocabulary (index 0 = CTC blank)
# ---------------------------------------------------------------------------
VOCAB_CHARS: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/.+- μΩ(),"
VOCAB_LIST: List[str] = ["<blank>"] + list(VOCAB_CHARS)
VOCAB_SET: Set[str] = set(VOCAB_CHARS)
TARGET_HEIGHT: int = 48
MIN_WIDTH: int = 24
MAX_WIDTH: int = 384

_CHAR_NORM_MAP = str.maketrans({
    "µ": "μ",
    "Μ": "M",
    "ω": "Ω",
    "Ω": "Ω",
    "×": "X",
    "÷": "/",
    "–": "-",
    "—": "-",
    "−": "-",
    "‐": "-",
    "‑": "-",
    "‒": "-",
    "~": "-",
    "·": ".",
    "／": "/",
    "．": ".",
    "＋": "+",
    "（": "(",
    "）": ")",
    "，": ",",
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
})


def normalize_electronics_label(text: str) -> str:
    """Normalize a label strictly into the 46-char uppercase electronics vocabulary."""
    if not text:
        return ""
    s = str(text).strip().translate(_CHAR_NORM_MAP)
    out: List[str] = []
    for ch in s:
        if ch in ("μ", "Ω"):
            out.append(ch)
        else:
            u = ch.upper()
            if u in VOCAB_SET:
                out.append(u)
    cleaned = re.sub(r"\s+", " ", "".join(out)).strip()
    return cleaned


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rects_overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int], margin: int = 16) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw + margin <= bx
        or bx + bw + margin <= ax
        or ay + ah + margin <= by
        or by + bh + margin <= ay
    )


def resize_crop_to_height(gray: np.ndarray, target_h: int = TARGET_HEIGHT) -> np.ndarray:
    """
    Resize grayscale crop preserving exact aspect ratio to height `target_h`.
    Narrow single-char crops ('1', 'I', '7', '-') are symmetrically padded with
    paper white to `MIN_WIDTH` instead of horizontally stretched (1:1 parity with
    `backend/vector_decomp/electronics_ocr.py`).
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((target_h, MIN_WIDTH), 255, dtype=np.uint8)
    paper = int(np.clip(round(float(np.percentile(gray, 90))), 205, 255))
    scale = float(target_h) / float(h)
    raw_w = max(4, min(MAX_WIDTH, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(gray, (raw_w, target_h), interpolation=interp).astype(np.uint8)
    if raw_w < MIN_WIDTH:
        need = MIN_WIDTH - raw_w
        pl = need // 2
        pr = need - pl
        resized = cv2.copyMakeBorder(resized, 0, 0, pl, pr, cv2.BORDER_CONSTANT, value=paper)
    return resized


# ---------------------------------------------------------------------------
# 1. Strict Zero-Leakage Exclusion Loader
# ---------------------------------------------------------------------------

def load_golden_exclusions(
    golden_manifest_path: Path,
    sx550_manifest_path: Path,
) -> Dict[str, Any]:
    excluded_tile_ids: Set[str] = set()
    excluded_sha256s: Set[str] = set()
    excluded_rects_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    golden_rects_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    if golden_manifest_path.exists():
        data = json.loads(golden_manifest_path.read_text(encoding="utf-8"))
        excl = data.get("exclusions", {})
        for tid in excl.get("all_excluded_tile_ids", []):
            excluded_tile_ids.add(str(tid))
        for tid in excl.get("golden_tile_ids", []):
            excluded_tile_ids.add(str(tid))
        for sha in excl.get("excluded_image_sha256s", {}).keys():
            excluded_sha256s.add(str(sha))
        for brand, items in excl.get("exclusion_rects_by_brand", {}).items():
            for item in items:
                pb = item.get("pixel_bbox")
                if pb and len(pb) == 4:
                    rect = tuple(int(v) for v in pb)
                    excluded_rects_by_brand[brand.lower()].append(rect)
                    golden_rects_by_brand[brand.lower()].append(rect)

    # Also block literal sx550_hires tile files (IDs & SHAs), while keeping `golden_rects_by_brand`
    # strictly aligned with `golden_eval/manifest.json` so non-golden Pioneer train tiles are preserved.
    if sx550_manifest_path.exists():
        tb = json.loads(sx550_manifest_path.read_text(encoding="utf-8"))
        entries = tb.get("tiles", tb) if isinstance(tb, dict) else tb
        for item in entries:
            tid = item.get("tile_id")
            if tid:
                excluded_tile_ids.add(str(tid))
            pb = item.get("pixel_bbox")
            if pb and len(pb) == 4:
                rect = tuple(int(v) for v in pb)
                if rect not in excluded_rects_by_brand["pioneer"]:
                    excluded_rects_by_brand["pioneer"].append(rect)
            img_rel = item.get("image_path")
            if img_rel:
                ip = REPO_ROOT / img_rel
                if ip.exists():
                    excluded_sha256s.add(_sha256_file(ip))

    return {
        "excluded_tile_ids": excluded_tile_ids,
        "excluded_sha256s": excluded_sha256s,
        "excluded_rects_by_brand": dict(excluded_rects_by_brand),
        "golden_rects_by_brand": dict(golden_rects_by_brand),
    }


# ---------------------------------------------------------------------------
# 2. Real Schematic Label Crop Harvester
# ---------------------------------------------------------------------------

_RE_CLEAN_REFDES = re.compile(r"^(?:VR|RV|TC|VC|IC|ZD|TR|CR|[RCQLDTUJXZS])[1-9]\d{0,3}[A-DLR]?$")
_RE_CLEAN_VALUE = re.compile(
    r"^(?:[+-]?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?|[KMPUNVΩ]|PF|UF|NF|MF|μF|KHZ|MHZ|W)?|\d+(?:\.\d+)?K\([A-C]\))$"
)
_RE_CLEAN_PART = re.compile(r"^(?:2S[ABCDKJ]\d{2,4}[A-Z0-9-]*|3SK\d+[A-Z]*|1[SN]\d{3,4}[A-Z0-9-]*|"
                            r"HA\d{4,5}[A-Z0-9-]*|TA\d{4}[A-Z0-9-]*|LA\d{4}[A-Z0-9-]*|"
                            r"UPC\d{4}[A-Z0-9-]*|LM\d{3,4}[A-Z]*|NE\d{3,4}[A-Z]*|"
                            r"RC\d{4}[A-Z]*|TL\d{3}[A-Z]*|BC\d{3}[A-Z]*|BD\d{3}[A-Z]*|"
                            r"2N\d{3,4}[A-Z]*|WZ-?\d+[A-Z]*|02Z\d+[A-Z]*|EQA\d+-\d+[A-Z]*|RD\d+[A-Z]*)$")


def _strip_red_highlights(bgr: np.ndarray, gray: np.ndarray) -> np.ndarray:
    b_c = bgr[:, :, 0].astype(np.int16)
    g_c = bgr[:, :, 1].astype(np.int16)
    r_c = bgr[:, :, 2].astype(np.int16)
    red_hi = (((r_c - g_c) >= 18) & (r_c >= 95)) | (((r_c - b_c) >= 22) & (r_c >= 135) & (g_c >= 85))
    dark_ink = (r_c < 115) & (g_c < 115) & (b_c < 115)
    mask = red_hi & (~dark_ink)
    if np.any(mask):
        out = gray.copy()
        out[mask] = 255
        return out
    return gray


def _tighten_and_clean_crop(
    crop_gray: np.ndarray,
    expected_len: int,
    *,
    is_refdes: bool = False,
) -> Optional[np.ndarray]:
    """Strip border wires/teeth, tighten around ink, and reject badly contaminated crops."""
    from backend.vector_decomp.subscript_refdes import (
        segment_prefix_and_subscript,
        strip_crop_borders_smooth,
    )

    if crop_gray is None or crop_gray.size == 0:
        return None
    clean = strip_crop_borders_smooth(crop_gray)
    if clean is None or clean.size == 0:
        return None
    h_in, w_in = clean.shape[:2]
    if h_in < 10 or w_in < 10:
        return None

    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 240, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    ys, xs = np.nonzero(clean < thr)
    if ys.size < 14:
        return None

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    th, tw = y1 - y0, x1 - x0
    if th < 8 or tw < 8:
        return None

    aspect = float(tw) / float(max(1, th))
    # Reject combined RefDes+Value boxes where extra trailing text leaked into a RefDes crop
    max_expected_aspect = max(1.9, 1.08 * expected_len + 0.75)
    min_expected_aspect = max(0.35, 0.25 * expected_len)

    if is_refdes and aspect > max_expected_aspect:
        # Try clean lowered-subscript isolation (which strips trailing full-height values!)
        seg = segment_prefix_and_subscript(clean)
        if seg is not None:
            orig_bgr = seg[0]
            orig_g = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2GRAY)
            ys2, xs2 = np.nonzero(orig_g < thr)
            if ys2.size >= 14:
                th2 = int(ys2.max()) - int(ys2.min()) + 1
                tw2 = int(xs2.max()) - int(xs2.min()) + 1
                asp2 = float(tw2) / float(max(1, th2))
                if min_expected_aspect <= asp2 <= max_expected_aspect:
                    return resize_crop_to_height(orig_g, TARGET_HEIGHT)
        return None

    if aspect < min_expected_aspect or aspect > max_expected_aspect * 1.35:
        return None

    tight = clean[y0:y1, x0:x1]
    pad_y = max(3, int(round(0.14 * th)))
    pad_x = max(5, int(round(0.22 * th)))
    padded = cv2.copyMakeBorder(tight, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
    return resize_crop_to_height(padded, TARGET_HEIGHT)


def _parse_annotation_objects(ann_path: Path, img_w: int, img_h: int) -> List[Dict[str, Any]]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    raw_objs = data.get("objects", []) if isinstance(data, dict) else data
    out: List[Dict[str, Any]] = []
    for obj in raw_objs:
        if not isinstance(obj, dict):
            continue
        if "xmin" in obj and "ymin" in obj:
            x0 = int(round(float(obj["xmin"]) / 1000.0 * img_w))
            y0 = int(round(float(obj["ymin"]) / 1000.0 * img_h))
            x1 = int(round(float(obj["xmax"]) / 1000.0 * img_w))
            y1 = int(round(float(obj["ymax"]) / 1000.0 * img_h))
        elif "x0" in obj and "y0" in obj:
            x0 = int(round(float(obj["x0"]) * img_w))
            y0 = int(round(float(obj["y0"]) * img_h))
            x1 = int(round(float(obj["x1"]) * img_w))
            y1 = int(round(float(obj["y1"]) * img_h))
        else:
            continue
        ref = normalize_electronics_label(obj.get("refdes") or "")
        pn = normalize_electronics_label(obj.get("part_number") or "")
        val = normalize_electronics_label(obj.get("value") or "")
        out.append({
            "bbox": (x0, y0, max(1, x1 - x0), max(1, y1 - y0)),
            "refdes": ref if ref else None,
            "part_number": pn if pn else None,
            "value": val if val else None,
        })
    return out


def _box_edge_dist(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    dx = max(0.0, ax - (bx + bw), bx - (ax + aw))
    dy = max(0.0, ay - (by + bh), by - (ay + ah))
    return math.hypot(dx, dy)


def _collect_real_tile_specs(exclusions: Dict[str, Any]) -> List[Dict[str, Any]]:
    excl_ids = exclusions["excluded_tile_ids"]
    excl_shas = exclusions["excluded_sha256s"]
    excl_rects = exclusions["excluded_rects_by_brand"]

    specs: List[Dict[str, Any]] = []
    seen_yamaha_ids: Set[str] = set()
    seen_shas: Set[str] = set()

    # 1. multi_brand_tiles (Pioneer, Yamaha, Toshiba)
    mb_root = REPO_ROOT / "training" / "multi_brand_tiles"
    mb_manifest = mb_root / "manifest.json"
    if mb_manifest.exists():
        mb_data = json.loads(mb_manifest.read_text(encoding="utf-8"))
        for t in mb_data.get("tiles", []):
            tid = str(t.get("tile_id", ""))
            if t.get("split") != "train" or t.get("hard_negative"):
                continue
            if tid in excl_ids:
                continue
            if t.get("reuse_yamaha_id"):
                seen_yamaha_ids.add(str(t["reuse_yamaha_id"]))
            img_p = mb_root / t["image_path"]
            ann_rel = t.get("annotation_path")
            ann_p = (mb_root / ann_rel) if ann_rel else None
            if not img_p.exists() or ann_p is None or not ann_p.exists():
                continue
            sha = _sha256_file(img_p)
            if sha in excl_shas or sha in seen_shas:
                continue
            seen_shas.add(sha)
            brand = str(t.get("brand", "unknown")).lower()
            specs.append({
                "tile_id": tid,
                "brand": brand,
                "source": "multi_brand_tiles",
                "image_path": img_p,
                "annotation_path": ann_p,
                "tile_origin": (int(t.get("x", 0)), int(t.get("y", 0))),
                "excl_rects": excl_rects.get(brand, []),
            })

    # 2. yamaha_tiles (only tiles NOT already included via multi_brand_tiles)
    yt_root = REPO_ROOT / "training" / "yamaha_tiles"
    yt_manifest = yt_root / "manifest.json"
    if yt_manifest.exists():
        yt_data = json.loads(yt_manifest.read_text(encoding="utf-8"))
        for t in yt_data.get("tiles", []):
            tid = str(t.get("tile_id", ""))
            if t.get("split") != "train" or t.get("hard_negative"):
                continue
            if tid in excl_ids or tid in seen_yamaha_ids or f"yamaha_{tid}" in excl_ids:
                continue
            img_p = yt_root / t["image_path"]
            ann_rel = t.get("annotation_path")
            ann_p = (yt_root / ann_rel) if ann_rel else None
            if not img_p.exists() or ann_p is None or not ann_p.exists():
                continue
            sha = _sha256_file(img_p)
            if sha in excl_shas or sha in seen_shas:
                continue
            seen_shas.add(sha)
            specs.append({
                "tile_id": f"yt_{tid}",
                "brand": "yamaha",
                "source": "yamaha_tiles",
                "image_path": img_p,
                "annotation_path": ann_p,
                "tile_origin": (int(t.get("x", 0)), int(t.get("y", 0))),
                "excl_rects": excl_rects.get("yamaha", []),
            })

    # 3. gemini_ic_tiles (synthetic Gemini-generated IC sheets — no parent sheet overlap)
    gic_root = REPO_ROOT / "training" / "gemini_ic_tiles"
    gic_manifest = gic_root / "manifest.json"
    if gic_manifest.exists():
        gic_data = json.loads(gic_manifest.read_text(encoding="utf-8"))
        entries = gic_data if isinstance(gic_data, list) else gic_data.get("tiles", [])
        for t in entries:
            tid = str(t.get("tile_id", ""))
            if tid in excl_ids:
                continue
            img_p = REPO_ROOT / t["image_path"]
            ann_p = gic_root / "annotations" / f"{tid}.json"
            if not img_p.exists() or not ann_p.exists():
                continue
            sha = _sha256_file(img_p)
            if sha in excl_shas or sha in seen_shas:
                continue
            seen_shas.add(sha)
            specs.append({
                "tile_id": tid,
                "brand": "gemini_ic",
                "source": "gemini_ic_tiles",
                "image_path": img_p,
                "annotation_path": ann_p,
                "tile_origin": None,
                "excl_rects": [],
            })

    return specs


def harvest_real_crops(
    exclusions: Dict[str, Any],
    accepted_ocr_dir: Path,
    real_crops_dir: Path,
    *,
    max_tiles: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Harvest high-agreement real OCR crops from non-excluded tiles + accepted_ocr staging."""
    from backend.vector_decomp.ocr_annotator import extract_ocr_tokens

    real_crops_dir.mkdir(parents=True, exist_ok=True)
    specs = _collect_real_tile_specs(exclusions)
    if max_tiles is not None:
        specs = specs[:max_tiles]

    harvested: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    seen_crop_hashes: Set[str] = set()

    print(f"[harvest_real] Scanning {len(specs)} non-excluded real train tiles...")
    t0 = time.time()

    for idx, sp in enumerate(specs):
        img = cv2.imread(str(sp["image_path"]))
        if img is None:
            continue
        H, W = img.shape[:2]
        gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = _strip_red_highlights(img, gray_raw)
        binary = (gray < 180).astype(np.uint8) * 255

        objs = _parse_annotation_objects(sp["annotation_path"], W, H)
        try:
            tokens, _ = extract_ocr_tokens(gray_raw, binary, bgr=img)
        except Exception as exc:
            print(f"  [warn] OCR failed on {sp['tile_id']}: {exc}")
            continue

        origin = sp["tile_origin"]
        excl_rects = sp["excl_rects"]

        # Build tile-level verified RefDes & part_number lookup
        ref_objs = [o for o in objs if o["refdes"]]
        pn_objs = [o for o in objs if o["part_number"]]
        val_objs = [o for o in objs if o["value"]]

        for ti, tok in enumerate(tokens):
            tx, ty, tw, th = [int(v) for v in tok.bbox]
            if tw < 10 or th < 10 or max(tw, th) > 320:
                continue

            # Crop-level parent-sheet exclusion check (guarantees 0px overlap with golden/val!)
            if origin is not None and excl_rects:
                parent_box = (origin[0] + tx, origin[1] + ty, tw, th)
                if any(_rects_overlap(parent_box, er, margin=24) for er in excl_rects):
                    stats["skipped_golden_overlap"] += 1
                    continue

            tok_norm = normalize_electronics_label(tok.text)
            raw_norm = normalize_electronics_label(tok.raw_text or tok.text)
            if not tok_norm or len(tok_norm) > 14:
                continue

            matched_label: Optional[str] = None
            category: Optional[str] = None

            if tok.role == "refdes" and _RE_CLEAN_REFDES.fullmatch(tok_norm):
                # Require exact agreement with a nearby verified Gemini object's refdes!
                best_d = 1e9
                for o in ref_objs:
                    if o["refdes"] == tok_norm:
                        d = _box_edge_dist((tx, ty, tw, th), o["bbox"])
                        if d < best_d:
                            best_d = d
                if best_d <= 150.0 and tok.score >= 0.55:
                    # Prefer raw_norm ONLY if it matches tok_norm (e.g., avoid Yamaha 'TR1' -> 'Q1' mismatch!)
                    if raw_norm == tok_norm:
                        matched_label = tok_norm
                        category = "real_refdes"
                    elif _RE_CLEAN_REFDES.fullmatch(raw_norm) and raw_norm.startswith(("TR", "VR", "VC", "TC", "ZD", "CR")):
                        # Keep exact printed text (e.g. Yamaha 'TR1' printed when Gemini calls it 'Q1')
                        if re.sub(r"^[A-Z]+", "", raw_norm) == re.sub(r"^[A-Z]+", "", tok_norm) and tok.score >= 0.78:
                            matched_label = raw_norm
                            category = "real_refdes"
                    elif tok.score >= 0.56 and len(tok_norm) >= 2:
                        # Subscript-rescued exact match to Gemini ground truth (e.g. raw='RsT', rescued='R57' == Gemini 'R57'!)
                        # THIS IS HUGE: captures real Pioneer lowered-subscript crops verified by Gemini!
                        matched_label = tok_norm
                        category = "real_refdes_subscript"

            elif tok.role == "part_number" and len(tok_norm) >= 4:
                best_d = 1e9
                for o in pn_objs:
                    if o["part_number"] == tok_norm:
                        d = _box_edge_dist((tx, ty, tw, th), o["bbox"])
                        if d < best_d:
                            best_d = d
                if best_d <= 220.0 and tok.score >= 0.62 and (raw_norm == tok_norm or tok.score >= 0.78):
                    matched_label = tok_norm
                    category = "real_part_number"
                elif tok.score >= 0.85 and raw_norm == tok_norm and _RE_CLEAN_PART.fullmatch(raw_norm):
                    matched_label = raw_norm
                    category = "real_part_number"

            elif tok.role == "value" and tok.score >= 0.78:
                # High-agreement clean printed value (must match raw printed text so '4.7K' isn't stored as '4700'!)
                raw_compact = raw_norm.replace(" ", "")
                if _RE_CLEAN_VALUE.fullmatch(raw_compact) and len(raw_compact) >= 2:
                    # Reject values that look like combined RefDes+Value boxes
                    if tok.raw_text and not re.search(r"[RCQLD]\d+\s+", tok.raw_text):
                        if val_objs:
                            if any(o["value"] == raw_compact and _box_edge_dist((tx, ty, tw, th), o["bbox"]) <= 150.0 for o in val_objs):
                                matched_label = raw_compact
                                category = "real_value"
                        else:
                            matched_label = raw_compact
                            category = "real_value"

            if not matched_label or not category:
                continue

            # Extract & orient crop upright
            pad = 2
            x0, y0 = max(0, tx - pad), max(0, ty - pad)
            x1, y1 = min(W, tx + tw + pad), min(H, ty + th + pad)
            crop = gray[y0:y1, x0:x1]
            is_vert = (tok.direction in ("V", "V_DOWN")) or (th > 1.35 * max(1, tw))
            if is_vert:
                rot_code = (
                    cv2.ROTATE_90_COUNTERCLOCKWISE
                    if tok.direction == "V_DOWN"
                    else cv2.ROTATE_90_CLOCKWISE
                )
                crop = cv2.rotate(crop, rot_code)

            clean_img = _tighten_and_clean_crop(
                crop,
                expected_len=len(matched_label),
                is_refdes=category.startswith("real_refdes"),
            )
            if clean_img is None:
                stats["rejected_quality"] += 1
                continue

            # Deduplicate near-identical crops from overlapping train tiles
            c_hash = hashlib.md5(
                f"{matched_label}:{clean_img.shape}".encode() + cv2.resize(clean_img, (24, 12)).tobytes()
            ).hexdigest()
            if c_hash in seen_crop_hashes:
                stats["deduped"] += 1
                continue
            seen_crop_hashes.add(c_hash)

            crop_id = f"{sp['brand']}_{sp['tile_id']}_{ti:03d}_{c_hash[:8]}"
            out_png = real_crops_dir / f"{crop_id}.png"
            cv2.imwrite(str(out_png), clean_img)

            harvested.append({
                "id": crop_id,
                "label": matched_label,
                "category": category,
                "brand": sp["brand"],
                "tile_id": sp["tile_id"],
                "source": sp["source"],
                "image": clean_img,
                "png_path": str(out_png.relative_to(REPO_ROOT)),
            })
            stats[category] += 1
            stats[f"brand_{sp['brand']}"] += 1

        if (idx + 1) % 30 == 0 or (idx + 1) == len(specs):
            print(f"  [{idx + 1}/{len(specs)}] harvested={len(harvested)} ({time.time() - t0:.1f}s)")

    return harvested, dict(stats)


def _is_spice_reformatted_value(label: str, raw_text: Optional[str] = None) -> bool:
    """
    Detect SPICE-normalized values (e.g. '1MEG', '10N', '47U', '470N') that do NOT match
    vintage schematic printed typography ('1M', '0.01', '47/25', '0.47/10').
    If `raw_text` explicitly matches `label`, allow it; otherwise reject so we never
    train the CRNN to read '0.01' as '10N' or '47/25' as '47U'!
    """
    lbl = label.strip().upper()
    if raw_text:
        rt = normalize_electronics_label(raw_text).upper()
        if rt == lbl:
            return False
    if "MEG" in lbl:
        return True
    # Bare trailing 'U' or 'N' without 'F'/'H' (e.g. '47U', '10N', '4.7U', '470N')
    if re.fullmatch(r"\d+(?:\.\d+)?[UN]", lbl):
        return True
    return False


def _load_gemini_val_exclusions(gemini_dir: Path) -> Tuple[Set[str], Set[str], Dict[str, List[Tuple[int, int, int, int]]]]:
    """Load val tile_ids, crop SHA-256s, and parent-sheet rects from Gemini OCR dataset val split."""
    val_tids: Set[str] = set()
    val_shas: Set[str] = set()
    val_rects_by_brand: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    val_jsonl = gemini_dir / "crops_val.jsonl"
    if val_jsonl.exists():
        for line in val_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tid = str(rec.get("tile_id") or "").strip()
            if tid:
                val_tids.add(tid)
            img_ref = str(rec.get("image_path") or rec.get("crop_path") or rec.get("png_path") or "").strip()
            if img_ref:
                ip = _resolve_crop_path(img_ref, gemini_dir)
                if ip is not None:
                    val_shas.add(_sha256_file(ip))

    # Also cross-reference multi_brand_tiles manifest to get exact parent-sheet rects for val_tids
    mb_manifest = REPO_ROOT / "training" / "multi_brand_tiles" / "manifest.json"
    if val_tids and mb_manifest.exists():
        try:
            mb_data = json.loads(mb_manifest.read_text(encoding="utf-8"))
            for t in mb_data.get("tiles", []):
                if str(t.get("tile_id", "")) in val_tids:
                    brand = str(t.get("brand", "")).lower()
                    x, y, w, h = int(t.get("x", 0)), int(t.get("y", 0)), int(t.get("w", 0)), int(t.get("h", 0))
                    if brand and w > 0 and h > 0:
                        val_rects_by_brand[brand].append((x, y, w, h))
        except Exception:
            pass

    return val_tids, val_shas, dict(val_rects_by_brand)


def ingest_accepted_ocr_crops(
    accepted_dir: Path,
    exclusions: Dict[str, Any],
    *,
    real_crops_dir: Path,
    val_tile_ids: Optional[Set[str]] = None,
    val_sha256s: Optional[Set[str]] = None,
    val_rects_by_brand: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Ingest consensus-verified OCR crops from `training/self_improve_staging/accepted_ocr/manifest.jsonl`
    with 4-layer zero-leakage checks against BOTH `training/golden_eval/manifest.json` AND
    `training/gemini_ocr_dataset/crops_val.jsonl` (tile IDs, SHA-256s, and parent-sheet pixel rects!)
    plus printed-text fidelity checks for nominal values.
    """
    if not accepted_dir.exists():
        return [], {}

    excl_ids: Set[str] = set(exclusions.get("excluded_tile_ids", set())) | set(val_tile_ids or ())
    excl_shas: Set[str] = set(exclusions.get("excluded_sha256s", set())) | set(val_sha256s or ())
    excl_rects: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    golden_rect_src = exclusions.get("golden_rects_by_brand") or exclusions.get("excluded_rects_by_brand") or {}
    for b, rs in golden_rect_src.items():
        excl_rects[b.lower()].extend(rs)
    for b, rs in (val_rects_by_brand or {}).items():
        excl_rects[b.lower()].extend(rs)

    records: List[Dict[str, Any]] = []
    manifest_jsonl = accepted_dir / "manifest.jsonl"
    if manifest_jsonl.exists():
        for line in manifest_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    else:
        for jp in sorted(accepted_dir.glob("*.json")):
            try:
                records.append(json.loads(jp.read_text(encoding="utf-8")))
            except Exception:
                continue

    real_crops_dir.mkdir(parents=True, exist_ok=True)
    samples: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    seen_hashes: Set[str] = set()

    for idx, rec in enumerate(records):
        tid = str(rec.get("tile_id") or rec.get("source_id") or "").strip()
        if tid and (tid in excl_ids or tid.removeprefix("yt_") in excl_ids or f"yamaha_{tid}" in excl_ids):
            stats["skipped_excluded_tile"] += 1
            continue

        brand = str(rec.get("brand") or "staged").strip().lower()
        # Infer brand from source_schematic if generic
        if brand in ("staged", "unknown", ""):
            src_sch = str(rec.get("source_schematic") or "").lower()
            if "360edf" in src_sch or "pioneer" in src_sch or "sx550" in src_sch:
                brand = "pioneer"
            elif "yamaha" in src_sch or "2a6e70" in src_sch or "cr620" in src_sch:
                brand = "yamaha"
            elif "toshiba" in src_sch or "sa725" in src_sch:
                brand = "toshiba"

        # Spatial parent-sheet overlap check against BOTH golden & Gemini val rects (24px safety margin!)
        parent_pbb = rec.get("parent_pixel_bbox") or rec.get("pixel_bbox")
        crop_bb = rec.get("bbox")
        brand_rects = excl_rects.get(brand, [])
        if parent_pbb and len(parent_pbb) == 4 and brand_rects:
            px, py, pw, ph = [int(round(float(v))) for v in parent_pbb]
            check_rect = (px, py, pw, ph)
            if crop_bb and len(crop_bb) == 4:
                tx, ty, tw, th = [int(round(float(v))) for v in crop_bb]
                if tw > 0 and th > 0:
                    check_rect = (px + tx, py + ty, tw, th)
            if any(_rects_overlap(check_rect, er, margin=24) for er in brand_rects):
                stats["skipped_golden_or_val_rect_overlap"] += 1
                continue

        kind = str(rec.get("kind") or rec.get("category") or "ocr").strip().lower()
        raw_src_txt = rec.get("raw_text")
        raw_lbl = str(raw_src_txt or rec.get("label") or rec.get("text") or rec.get("refdes") or "").strip()
        label = normalize_electronics_label(raw_lbl)
        if not label or len(label) > 20:
            stats["skipped_invalid_label"] += 1
            continue

        # Protect CRNN from SPICE-reformatted values (e.g. '47U' / '10N' / '1MEG') whose crop image prints '47/25' / '0.01' / '1M'!
        if kind == "value" and _is_spice_reformatted_value(label, raw_src_txt):
            stats["skipped_spice_reformatted_value"] += 1
            continue

        img_ref = rec.get("image_path") or rec.get("png_path") or (f"{rec.get('crop_id')}.png" if rec.get("crop_id") else None)
        if not img_ref:
            stats["skipped_missing_path"] += 1
            continue
        img_p = Path(str(img_ref))
        if not img_p.is_absolute():
            img_p = (accepted_dir / img_p) if (accepted_dir / img_p).exists() else (REPO_ROOT / img_p)
        if not img_p.exists():
            stats["skipped_missing_file"] += 1
            continue
        if _sha256_file(img_p) in excl_shas:
            stats["skipped_excluded_sha"] += 1
            continue

        raw_gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None or raw_gray.size == 0 or raw_gray.shape[0] < 24 or raw_gray.shape[1] < 22:
            stats["skipped_tiny_crop"] += 1
            continue

        # Reject impossible vintage Farad values (e.g. '1F' misread from capacitor plate symbol '||')
        if kind == "value" and re.fullmatch(r"\d+(?:\.\d+)?F", label):
            stats["skipped_impossible_unit"] += 1
            continue

        has_sub = bool(rec.get("has_subscript", False))
        orient = str(rec.get("orientation") or rec.get("direction") or "H").strip().upper()
        teacher_ver = bool(rec.get("teacher_verified", False))

        # Active-OCR self-consistency & uprightness gate (blocks clipped/multi-token/SPICE/sideways noise
        # and auto-recovers un-rotated vertical crops when 90-deg rotation aligns cleanly with the literal label).
        dual_view_hard = False
        try:
            from backend.vector_decomp.electronics_ocr import (
                DEFAULT_WEIGHTS_PATH,
                recognize_general_ocr_crops,
            )

            def _edit_dist(a: str, b: str) -> int:
                if a == b:
                    return 0
                prev = list(range(len(b) + 1))
                for i, ca in enumerate(a, 1):
                    curr = [i]
                    for j, cb in enumerate(b, 1):
                        curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
                    prev = curr
                return prev[-1]

            def _check_upright(im: np.ndarray) -> Tuple[bool, bool]:
                (pr, cr) = recognize_general_ocr_crops([im], strip_borders=False)[0]
                (ps, cs) = recognize_general_ocr_crops([im], strip_borders=True)[0]
                pr_n = normalize_electronics_label(pr)
                ps_n = normalize_electronics_label(ps)
                if pr_n == label and cr >= 0.85:
                    return True, (ps_n != label)
                if (
                    ps_n == label
                    and cs >= 0.88
                    and len(pr_n) >= max(1, len(label) - 1)
                    and _edit_dist(pr_n, label) <= 1
                ):
                    return True, True
                return False, False

            if DEFAULT_WEIGHTS_PATH.is_file():
                ok_up, dual_view_hard = _check_upright(raw_gray)
                if not ok_up and orient in ("V", "V_DOWN"):
                    for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                        rot_im = cv2.rotate(raw_gray, rot_code)
                        ok_rot, dv_rot = _check_upright(rot_im)
                        if ok_rot:
                            raw_gray = rot_im
                            ok_up = True
                            dual_view_hard = dv_rot
                            stats["recovered_rotated_vertical"] += 1
                            break
                if not ok_up:
                    stats["skipped_ocr_label_mismatch"] += 1
                    continue
        except Exception:
            pass

        resized = resize_crop_to_height(raw_gray, TARGET_HEIGHT)
        if not _can_fit_ctc_label(int(resized.shape[1]), label):
            stats["skipped_ctc_too_narrow"] += 1
            continue

        c_hash = hashlib.md5(f"staged:{label}:{resized.shape}".encode() + cv2.resize(resized, (24, 12)).tobytes()).hexdigest()
        if c_hash in seen_hashes:
            stats["deduped"] += 1
            continue
        seen_hashes.add(c_hash)

        crop_id = f"staged_{brand}_{c_hash[:10]}"
        out_png = real_crops_dir / f"{crop_id}.png"
        cv2.imwrite(str(out_png), resized)

        cat = f"staged_{kind}_subscript" if has_sub else f"staged_{kind}"
        samples.append({
            "id": crop_id,
            "label": label,
            "raw_text": raw_lbl,
            "category": cat,
            "raw_category": kind,
            "orientation": orient,
            "has_subscript": has_sub,
            "teacher_verified": teacher_ver,
            "dual_view_hard": dual_view_hard,
            "brand": brand,
            "tile_id": tid or f"staged_{idx}",
            "source": "accepted_ocr",
            "image": resized,
            "raw_image": raw_gray,
            "png_path": str(out_png.relative_to(REPO_ROOT)),
        })
        stats["ingested"] += 1
        stats[cat] += 1
        stats[f"brand_{brand}"] += 1
        if has_sub:
            stats["has_subscript"] += 1
        if teacher_ver:
            stats["teacher_verified"] += 1
        if dual_view_hard:
            stats["dual_view_hard"] += 1

    return samples, dict(stats)


def _ingest_accepted_ocr(
    accepted_dir: Path,
    exclusions: Dict[str, Any],
    harvested: List[Dict[str, Any]],
    seen_hashes: Set[str],
    real_crops_dir: Path,
) -> int:
    samples, _ = ingest_accepted_ocr_crops(
        accepted_dir,
        exclusions,
        real_crops_dir=real_crops_dir,
    )
    added = 0
    for s in samples:
        c_hash = hashlib.md5(
            f"staged:{s['label']}:{s['image'].shape}".encode() + cv2.resize(s["image"], (24, 12)).tobytes()
        ).hexdigest()
        if c_hash in seen_hashes:
            continue
        seen_hashes.add(c_hash)
        harvested.append({k: v for k, v in s.items() if k != "raw_image"})
        added += 1
    return added


def _strip_and_tighten_general_crop(crop_gray: np.ndarray) -> np.ndarray:
    """
    Mirror `electronics_ocr._to_tight_grayscale_crop(..., strip_borders=True)` so
    real Gemini training crops cover BOTH raw tight crops AND border-stripped crops.
    """
    from backend.vector_decomp.subscript_refdes import strip_crop_borders_smooth

    gray = cv2.cvtColor(crop_gray, cv2.COLOR_BGR2GRAY) if crop_gray.ndim == 3 else crop_gray
    if gray is None or gray.size == 0 or gray.shape[0] < 5 or gray.shape[1] < 4:
        return resize_crop_to_height(gray, TARGET_HEIGHT)
    clean = strip_crop_borders_smooth(gray)
    if clean is None or clean.size == 0:
        clean = gray
    bg = float(np.percentile(clean, 90))
    paper = int(np.clip(round(bg), 205, 255))
    thr = min(205, max(125, int(round(bg - 35))))
    ys, xs = np.nonzero(clean < thr)
    if ys.size < 6:
        bg_raw = float(np.percentile(gray, 90))
        paper = int(np.clip(round(bg_raw), 205, 255))
        thr_raw = min(205, max(125, int(round(bg_raw - 35))))
        ys, xs = np.nonzero(gray < thr_raw)
        clean = gray
    if ys.size >= 6:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        th = max(1, y1 - y0)
        tight = clean[y0:y1, x0:x1]
        pad_y = max(3, int(round(0.14 * th)))
        pad_x = max(5, int(round(0.22 * th)))
        padded = cv2.copyMakeBorder(tight, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
        return resize_crop_to_height(padded, TARGET_HEIGHT)
    return resize_crop_to_height(clean, TARGET_HEIGHT)


def _resolve_crop_path(img_ref: str, base_dir: Path) -> Optional[Path]:
    p = Path(img_ref)
    if p.is_absolute():
        return p if p.exists() else None
    for cand in (REPO_ROOT / p, base_dir / p):
        if cand.exists():
            return cand
    return None


def _can_fit_ctc_label(width: int, label: str, stride: int = 4) -> bool:
    if not label:
        return False
    repeats = sum(1 for a, b in zip(label, label[1:]) if a == b)
    # Match inference 24px right padding headroom slightly conservatively
    t_len = max(1, (width + 16) // stride)
    return t_len >= len(label) + repeats


def _load_gemini_tile_ids(jsonl_path: Path) -> Set[str]:
    tids: Set[str] = set()
    if not jsonl_path.exists():
        return tids
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        tid = str(rec.get("tile_id") or "").strip()
        if tid:
            tids.add(tid)
    return tids


def _load_tile_origin_map() -> Dict[str, Tuple[str, int, int, int, int]]:
    """Map `tile_id -> (brand, x, y, w, h)` from `multi_brand_tiles/manifest.json` for parent-sheet leakage checks."""
    out: Dict[str, Tuple[str, int, int, int, int]] = {}
    mb_manifest = REPO_ROOT / "training" / "multi_brand_tiles" / "manifest.json"
    if mb_manifest.exists():
        try:
            mb_data = json.loads(mb_manifest.read_text(encoding="utf-8"))
            for t in mb_data.get("tiles", []):
                tid = str(t.get("tile_id", "")).strip()
                brand = str(t.get("brand", "")).strip().lower()
                x, y, w, h = int(t.get("x", 0)), int(t.get("y", 0)), int(t.get("w", 0)), int(t.get("h", 0))
                if tid and brand and w > 0 and h > 0:
                    out[tid] = (brand, x, y, w, h)
        except Exception:
            pass
    return out


def _extract_jittered_tile_crop(
    tile_gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    orientation: str,
    sibling_bboxes: Sequence[Tuple[int, int, int, int]],
    rng: random.Random,
) -> Optional[np.ndarray]:
    """
    Extract a real schematic crop from `tile_gray` with realistic YOLO-Text box margin
    jitter (`-1..+5px` scaled to font size, capturing real surrounding wire/stipple touches
    while strictly clamping away from adjacent sibling text boxes!).
    """
    th, tw = tile_gray.shape[:2]
    bx, by, bw, bh = bbox
    if bw < 4 or bh < 4:
        return None
    char_h = float(bw if orientation in ("V", "V_DOWN") else bh)
    max_exp = max(2, min(7, int(round(0.18 * char_h))))

    # Sample asymmetric YOLO-Text margin jitter (favoring slightly wider +1..+5px margins)
    dl = rng.randint(-1, max_exp)
    dr = rng.randint(-1, max_exp)
    dt = rng.randint(-1, max_exp)
    db = rng.randint(-1, max_exp)

    x0 = max(0, bx - dl)
    y0 = max(0, by - dt)
    x1 = min(tw, bx + bw + dr)
    y1 = min(th, by + bh + db)

    # Clamp expansion strictly outside any neighboring sibling text box on this tile
    for sx, sy, sw, sh in sibling_bboxes:
        if sx == bx and sy == by and sw == bw and sh == bh:
            continue
        sx1, sy1 = sx + sw, sy + sh
        # Check if expanded box intrudes into sibling
        if x1 > sx and x0 < sx1 and y1 > sy and y0 < sy1:
            if sx1 <= bx and x0 < sx1:
                x0 = min(bx, sx1)
            if sx >= bx + bw and x1 > sx:
                x1 = max(bx + bw, sx)
            if sy1 <= by and y0 < sy1:
                y0 = min(by, sy1)
            if sy >= by + bh and y1 > sy:
                y1 = max(by + bh, sy)

    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = tile_gray[y0:y1, x0:x1]
    if orientation == "V":
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    elif orientation == "V_DOWN":
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


def ingest_gemini_ocr_train_crops(
    gemini_dir: Path,
    exclusions: Dict[str, Any],
    *,
    val_tile_ids: Optional[Set[str]] = None,
    val_rects_by_brand: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Ingest ALL verified Train crops from `training/gemini_ocr_dataset/crops_train.jsonl`
    while strictly blocking any golden/val tile ID, SHA-256, or overlapping parent-sheet
    pixel rect (ZERO leakage!), and attaching parent-tile crop geometry for real
    YOLO-Text margin-jitter augmentation.
    """
    train_jsonl = gemini_dir / "crops_train.jsonl"
    if not train_jsonl.exists():
        return [], {}

    excl_ids: Set[str] = set(exclusions.get("excluded_tile_ids", set()))
    if val_tile_ids:
        excl_ids |= set(val_tile_ids)
    excl_shas: Set[str] = set(exclusions.get("excluded_sha256s", set()))
    excl_rects: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    golden_rect_src = exclusions.get("golden_rects_by_brand") or exclusions.get("excluded_rects_by_brand") or {}
    for b, rs in golden_rect_src.items():
        excl_rects[b.lower()].extend(rs)
    for b, rs in (val_rects_by_brand or {}).items():
        excl_rects[b.lower()].extend(rs)
    tile_origins = _load_tile_origin_map()

    # Pre-load tile_id -> tile_image_path map from manifest.json as fallback
    manifest_tile_imgs: Dict[str, str] = {}
    manifest_p = gemini_dir / "manifest.json"
    if manifest_p.exists():
        try:
            mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
            for t in mdata.get("tiles", []):
                if t.get("tile_id") and t.get("image_path"):
                    manifest_tile_imgs[str(t["tile_id"])] = str(t["image_path"])
        except Exception:
            pass

    samples: List[Dict[str, Any]] = []
    stats: Counter = Counter()
    seen_hashes: Set[str] = set()

    for idx, line in enumerate(train_jsonl.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            stats["skipped_bad_json"] += 1
            continue

        tid = str(rec.get("tile_id") or "").strip()
        if tid and (tid in excl_ids or f"yamaha_{tid}" in excl_ids):
            stats["skipped_excluded_tile"] += 1
            continue

        brand = str(rec.get("brand") or "gemini").strip().lower()
        # Strict parent-sheet 0px overlap check against golden & frozen val rects
        origin_info = tile_origins.get(tid)
        if origin_info is not None:
            obrand, ox, oy, ow, oh = origin_info
            brects = excl_rects.get(obrand, []) or excl_rects.get(brand, [])
            if brects and any(_rects_overlap((ox, oy, ow, oh), er, margin=0) for er in brects):
                stats["skipped_rect_overlap"] += 1
                continue

        raw_text = str(rec.get("text") or rec.get("label") or "").strip()
        label = normalize_electronics_label(raw_text)
        raw_cat = str(rec.get("category") or "other").strip().lower()
        max_lbl_len = 28 if raw_cat == "prose" else 22
        if not label or len(label) > max_lbl_len:
            stats["skipped_invalid_label"] += 1
            continue

        img_ref = str(rec.get("image_path") or rec.get("crop_path") or rec.get("png_path") or "").strip()
        if not img_ref:
            stats["skipped_missing_path"] += 1
            continue
        img_p = _resolve_crop_path(img_ref, gemini_dir)
        if img_p is None:
            stats["skipped_missing_file"] += 1
            continue
        if _sha256_file(img_p) in excl_shas:
            stats["skipped_excluded_sha"] += 1
            continue

        raw_gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if raw_gray is None or raw_gray.size == 0 or raw_gray.shape[0] < 5 or raw_gray.shape[1] < 4:
            stats["skipped_tiny_crop"] += 1
            continue

        resized = resize_crop_to_height(raw_gray, TARGET_HEIGHT)
        if not _can_fit_ctc_label(int(resized.shape[1]), label):
            stats["skipped_ctc_too_narrow"] += 1
            continue

        c_hash = hashlib.md5(
            f"gemini:{tid}:{label}:{resized.shape}".encode() + cv2.resize(resized, (24, 12)).tobytes()
        ).hexdigest()
        if c_hash in seen_hashes:
            stats["deduped"] += 1
            continue
        seen_hashes.add(c_hash)

        orientation = str(rec.get("orientation") or rec.get("direction") or "H").strip().upper()
        has_sub = bool(rec.get("has_subscript", False))

        if has_sub and raw_cat == "refdes":
            cat = "gemini_refdes_subscript"
        elif has_sub:
            cat = f"gemini_{raw_cat}_subscript"
        else:
            cat = f"gemini_{raw_cat}"

        bbox_raw = rec.get("bbox")
        bbox_tuple: Optional[Tuple[int, int, int, int]] = None
        if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4:
            bbox_tuple = tuple(int(round(float(v))) for v in bbox_raw)
        tile_img_ref = str(rec.get("tile_image_path") or manifest_tile_imgs.get(tid) or "").strip()

        rel_png = str(img_p.relative_to(REPO_ROOT)) if img_p.is_relative_to(REPO_ROOT) else str(img_p)
        samples.append({
            "id": f"gem_{brand}_{tid}_{idx:04d}_{c_hash[:6]}",
            "label": label,
            "raw_text": raw_text,
            "category": cat,
            "raw_category": raw_cat,
            "orientation": orientation,
            "has_subscript": has_sub,
            "brand": brand,
            "tile_id": tid,
            "bbox": bbox_tuple,
            "tile_image_path": tile_img_ref,
            "source": "gemini_ocr_train",
            "image": resized,
            "raw_image": raw_gray,
            "png_path": rel_png,
        })
        stats["ingested"] += 1
        stats[cat] += 1
        stats[f"orient_{orientation}"] += 1
        if has_sub:
            stats["has_subscript"] += 1
        stats[f"brand_{brand}"] += 1

    return samples, dict(stats)


def _gemini_crop_oversample_factor(sample: Dict[str, Any], base_oversample: int) -> int:
    """
    Boost oversampling (4-7x) on high-value real Gemini schematic crops:
    subscripts, vertical labels, pin numbers, bare numbers, voltages,
    part numbers, net labels, and short tags so real schematic fonts dominate!
    """
    base = max(1, int(base_oversample))
    has_sub = bool(sample.get("has_subscript", False))
    orient = str(sample.get("orientation", "H")).upper()
    raw_cat = str(sample.get("raw_category", "")).lower()
    lbl = str(sample.get("label", ""))

    boost = 0
    if has_sub:
        boost += 2
    if orient in ("V", "V_DOWN"):
        boost += 2
    if raw_cat in ("part_number", "net_label"):
        boost = max(boost, 3)
    elif raw_cat in ("pin_number", "number", "voltage", "other") or len(lbl) <= 2:
        boost = max(boost, 2)
    return min(base + 3, base + boost)


def _apply_gentle_real_augmentation(
    img: np.ndarray,
    rng: random.Random,
    *,
    is_refdes: bool = False,
) -> np.ndarray:
    """
    Gentle domain-preserving scan augmentation for real Gemini schematic crops
    (never destroys thin strokes of single digits / pin numbers).
    """
    out = img.copy()
    h, w = out.shape[:2]
    paper = int(np.clip(np.percentile(out, 92), 230, 255))

    # 1. Mild aspect jitter (0.90..1.10)
    if rng.random() < 0.65:
        sx = rng.uniform(0.90, 1.10)
        nw = max(12, int(round(w * sx)))
        out = cv2.resize(out, (nw, h), interpolation=cv2.INTER_CUBIC)
        h, w = out.shape[:2]

    # 2. Small rotation (-2.4..+2.4 deg)
    if rng.random() < 0.45:
        ang = rng.uniform(-2.4, 2.4)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    # 3. Occasional light vertical shift (+/- 2px)
    if rng.random() < 0.40:
        dy = rng.randint(-2, 2)
        if dy != 0:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, float(dy)]], dtype=np.float32)
            out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    # 4. Mild stroke-weight jitter (guard thin strokes!)
    mp = rng.random()
    if mp < 0.16:
        out = cv2.erode(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
    elif mp < 0.28:
        ink_frac = float(np.mean(out < max(85, paper - 45)))
        if ink_frac >= 0.12:
            cand = cv2.dilate(out, np.ones((2, 2), dtype=np.uint8), iterations=1)
            if float(np.mean(cand < max(85, paper - 45))) >= 0.04:
                out = cand

    # 5. Gentle blur / photocopy contrast / noise
    sm = rng.random()
    if sm < 0.35:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=rng.uniform(0.30, 0.90))
    elif sm < 0.50:
        f = rng.uniform(0.68, 0.88)
        small = cv2.resize(out, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif sm < 0.65:
        mid = rng.uniform(145, 190)
        gain = rng.uniform(1.15, 1.65)
        out = np.clip((out.astype(np.float32) - mid) * gain + mid, 0, 255).astype(np.uint8)

    if rng.random() < 0.65:
        alpha = rng.uniform(0.90, 1.10)
        beta = rng.uniform(-10.0, 10.0)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(1.2, 6.0), out.shape)
        out = np.clip(out.astype(np.float32) * alpha + beta + noise, 0, 255).astype(np.uint8)

    # 6. Occasional light border wire sliver (common when boxes sit near bus lines)
    if rng.random() < (0.14 if is_refdes else 0.08):
        wire_ink = rng.randint(35, 115)
        side = rng.choice(["top", "bottom"])
        y = 0 if side == "top" else (h - 1)
        x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
        cv2.line(out, (x0, y), (x1, y), wire_ink, 1)

    return resize_crop_to_height(out, TARGET_HEIGHT)


# ---------------------------------------------------------------------------
# 3. Domain-Matched Vintage Synthetic Label Generator
#    Engine A: Custom Parametric Vintage JIS/Leroy Vector Drafting Renderer
#    Engine B: Diverse System Technical Sans/Condensed/Mono Fonts (+ hooked 7)
# ---------------------------------------------------------------------------

def _arc_pts(cx: float, cy: float, rx: float, ry: float, a0_deg: float, a1_deg: float, n: int = 14) -> List[Tuple[float, float]]:
    pts = []
    for i in range(n + 1):
        a = math.radians(a0_deg + (a1_deg - a0_deg) * (i / float(n)))
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return pts


def _vector_glyph_strokes(ch: str, rng: random.Random) -> Tuple[List[List[Tuple[float, float]]], float]:
    """
    Return `(list_of_polylines, advance_width)` in normalized glyph space `x in [0, adv], y in [0, 1]`
    modeled directly on 1970s Japanese & US schematic Leroy / JIS technical drafting templates
    (Pioneer SX-550, Toshiba SA-725, Yamaha CR-620).
    """
    if ch == "0":
        r = rng.uniform(0.28, 0.34)
        return [_arc_pts(0.35, 0.50, r, 0.48, 0, 360, 20)], 0.72
    if ch == "1":
        style = rng.random()
        if style < 0.45:
            # Pure vertical drafting stem
            return [[(0.24, 0.02), (0.24, 0.98)]], 0.46
        elif style < 0.80:
            # Pioneer/Leroy top-left flag
            return [[(0.08, 0.19), (0.26, 0.02), (0.26, 0.98)]], 0.50
        else:
            # Flag + small base serif
            return [[(0.08, 0.19), (0.26, 0.02), (0.26, 0.98)], [(0.08, 0.98), (0.44, 0.98)]], 0.54
    if ch == "2":
        top_arc = _arc_pts(0.34, 0.26, 0.30, 0.24, 200, 385, 12)
        return [top_arc + [(0.05, 0.97), (0.66, 0.97)]], 0.72
    if ch == "3":
        top = _arc_pts(0.32, 0.25, 0.28, 0.23, 205, 450, 12)
        bot = _arc_pts(0.33, 0.72, 0.30, 0.26, 270, 520, 14)
        return [top, bot], 0.72
    if ch == "4":
        style = rng.random()
        if style < 0.65:
            return [[(0.49, 0.98), (0.49, 0.03), (0.04, 0.68), (0.68, 0.68)]], 0.74
        else:
            # Open-top drafting 4
            return [[(0.14, 0.04), (0.06, 0.65), (0.68, 0.65)], [(0.50, 0.12), (0.50, 0.98)]], 0.74
    if ch == "5":
        # Classic vintage open-left 5 with rounded lower loop
        belly = _arc_pts(0.34, 0.68, 0.31, 0.29, 235, 515, 14)
        return [[(0.60, 0.03), (0.12, 0.03), (0.08, 0.44)] + belly], 0.72
    if ch == "6":
        # Rounded closed-loop 6 (matching Pioneer/Toshiba)
        stem = _arc_pts(0.38, 0.48, 0.32, 0.46, 285, 180, 12)
        loop = _arc_pts(0.35, 0.69, 0.29, 0.28, 180, 540, 16)
        return [stem, loop], 0.72
    if ch == "7":
        style = rng.random()
        if style < 0.42:
            # Authentic Japanese JIS drafting HOOKED `7` (slanted stem)
            hook_len = rng.uniform(0.18, 0.36)
            x_bot = rng.uniform(0.22, 0.42)
            return [[(0.06, hook_len), (0.06, 0.03), (0.66, 0.03), (x_bot, 0.98)]], 0.72
        elif style < 0.74:
            # Pioneer SX-550 steep/vertical-stem hooked `7` (like C77, R71, C79, R57!)
            hook_len = rng.uniform(0.16, 0.36)
            x_bot = rng.uniform(0.42, 0.62)
            return [[(0.06, hook_len), (0.06, 0.03), (0.64, 0.03), (x_bot, 0.98)]], 0.72
        elif style < 0.88:
            # Straight drafting 7
            return [[(0.06, 0.03), (0.66, 0.03), (rng.uniform(0.24, 0.48), 0.98)]], 0.72
        else:
            # Curved-stem hooked 7
            hook_len = rng.uniform(0.16, 0.30)
            return [[(0.06, hook_len), (0.06, 0.03), (0.66, 0.03), (0.42, 0.48), (rng.uniform(0.26, 0.44), 0.98)]], 0.72
    if ch == "8":
        top = _arc_pts(0.34, 0.26, 0.26, 0.23, 0, 360, 16)
        bot = _arc_pts(0.34, 0.73, 0.30, 0.25, 0, 360, 16)
        return [top, bot], 0.72
    if ch == "9":
        # Closed circular top loop + curved stem
        loop = _arc_pts(0.34, 0.30, 0.29, 0.27, 0, 360, 16)
        stem = _arc_pts(0.32, 0.52, 0.31, 0.45, 0, 130, 10)
        return [loop, stem], 0.72

    # Uppercase Letters (authentic technical sans proportions)
    if ch == "R":
        bowl = [(0.10, 0.03), (0.42, 0.03)] + _arc_pts(0.42, 0.27, 0.24, 0.24, -90, 90, 10) + [(0.10, 0.51)]
        leg = [(0.38, 0.51), (0.68, 0.98)] if rng.random() < 0.75 else [(0.42, 0.51), (0.58, 0.70), (0.64, 0.98)]
        return [[(0.10, 0.98), (0.10, 0.03)], bowl, leg], 0.76
    if ch == "C":
        arc = _arc_pts(0.40, 0.50, 0.32, 0.47, 40, 320, 18)
        return [arc], 0.74
    if ch == "Q":
        oval = _arc_pts(0.38, 0.49, 0.32, 0.46, 0, 360, 20)
        tail = [(0.46, 0.72), (0.72, 0.99)]
        return [oval, tail], 0.78
    if ch == "D":
        arc = _arc_pts(0.34, 0.50, 0.33, 0.47, -90, 90, 14)
        return [[(0.10, 0.97), (0.10, 0.03), (0.34, 0.03)] + arc + [(0.10, 0.97)]], 0.76
    if ch == "V":
        return [[(0.05, 0.03), (0.36, 0.97), (0.67, 0.03)]], 0.74
    if ch == "T":
        return [[(0.04, 0.03), (0.68, 0.03)], [(0.36, 0.03), (0.36, 0.98)]], 0.74
    if ch == "L":
        return [[(0.12, 0.03), (0.12, 0.97), (0.64, 0.97)]], 0.70
    if ch == "U":
        arc = _arc_pts(0.37, 0.68, 0.28, 0.29, 0, 180, 12)
        return [[(0.09, 0.03), (0.09, 0.68)] + list(reversed(arc)) + [(0.65, 0.03)]], 0.76
    if ch == "I":
        if rng.random() < 0.55:
            return [[(0.24, 0.03), (0.24, 0.97)]], 0.46
        return [[(0.08, 0.03), (0.40, 0.03)], [(0.24, 0.03), (0.24, 0.97)], [(0.08, 0.97), (0.40, 0.97)]], 0.50
    if ch == "Z":
        return [[(0.06, 0.03), (0.64, 0.03), (0.06, 0.97), (0.66, 0.97)]], 0.74
    if ch == "K":
        return [[(0.10, 0.03), (0.10, 0.98)], [(0.66, 0.03), (0.10, 0.56)], [(0.28, 0.40), (0.68, 0.98)]], 0.76
    if ch == "M":
        return [[(0.08, 0.98), (0.08, 0.03), (0.42, 0.72), (0.76, 0.03), (0.76, 0.98)]], 0.86
    if ch == "P":
        bowl = [(0.10, 0.03), (0.42, 0.03)] + _arc_pts(0.42, 0.28, 0.24, 0.25, -90, 90, 10) + [(0.10, 0.53)]
        return [[(0.10, 0.98), (0.10, 0.03)], bowl], 0.74
    if ch == "A":
        return [[(0.04, 0.98), (0.36, 0.03), (0.68, 0.98)], [(0.16, 0.66), (0.56, 0.66)]], 0.74
    if ch == "B":
        b1 = [(0.10, 0.03), (0.40, 0.03)] + _arc_pts(0.40, 0.25, 0.23, 0.22, -90, 90, 10) + [(0.10, 0.47)]
        b2 = [(0.10, 0.47), (0.43, 0.47)] + _arc_pts(0.43, 0.72, 0.25, 0.25, -90, 90, 10) + [(0.10, 0.97)]
        return [[(0.10, 0.97), (0.10, 0.03)], b1, b2], 0.76
    if ch == "E":
        return [[(0.62, 0.03), (0.10, 0.03), (0.10, 0.97), (0.64, 0.97)], [(0.10, 0.49), (0.54, 0.49)]], 0.72
    if ch == "F":
        return [[(0.62, 0.03), (0.10, 0.03), (0.10, 0.98)], [(0.10, 0.49), (0.52, 0.49)]], 0.70
    if ch == "G":
        arc = _arc_pts(0.40, 0.50, 0.32, 0.47, 35, 325, 18)
        return [arc, [(0.42, 0.54), (0.70, 0.54), (0.70, 0.94)]], 0.78
    if ch == "H":
        return [[(0.10, 0.03), (0.10, 0.98)], [(0.66, 0.03), (0.66, 0.98)], [(0.10, 0.49), (0.66, 0.49)]], 0.78
    if ch == "J":
        arc = _arc_pts(0.32, 0.74, 0.24, 0.23, 0, 175, 10)
        return [[(0.56, 0.03), (0.56, 0.74)] + arc], 0.68
    if ch == "N":
        return [[(0.10, 0.98), (0.10, 0.03), (0.66, 0.98), (0.66, 0.03)]], 0.78
    if ch == "O":
        return [_arc_pts(0.38, 0.50, 0.32, 0.47, 0, 360, 20)], 0.78
    if ch == "S":
        top = _arc_pts(0.36, 0.25, 0.28, 0.22, -25, -265, 12)
        bot = _arc_pts(0.36, 0.72, 0.30, 0.25, -90, 155, 12)
        return [top + bot], 0.74
    if ch == "W":
        return [[(0.05, 0.03), (0.24, 0.97), (0.45, 0.34), (0.66, 0.97), (0.85, 0.03)]], 0.92
    if ch == "X":
        return [[(0.06, 0.03), (0.66, 0.97)], [(0.66, 0.03), (0.06, 0.97)]], 0.74
    if ch == "Y":
        return [[(0.05, 0.03), (0.36, 0.50), (0.67, 0.03)], [(0.36, 0.50), (0.36, 0.98)]], 0.74

    # Electronics punctuation & symbols
    if ch == "/":
        return [[(0.52, 0.02), (0.08, 0.98)]], 0.60
    if ch == ".":
        r_dot = rng.uniform(0.048, 0.092)
        return [_arc_pts(0.16, 0.90, r_dot, r_dot, 0, 360, 8)], 0.34
    if ch == ",":
        return [[(0.18, 0.86), (0.14, 1.04)]], 0.32
    if ch == "-":
        return [[(0.08, 0.52), (0.54, 0.52)]], 0.62
    if ch == "+":
        return [[(0.06, 0.52), (0.60, 0.52)], [(0.33, 0.22), (0.33, 0.82)]], 0.68
    if ch == "(":
        return [_arc_pts(0.46, 0.50, 0.32, 0.52, 120, 240, 12)], 0.44
    if ch == ")":
        return [_arc_pts(0.02, 0.50, 0.32, 0.52, -60, 60, 12)], 0.44
    if ch == "μ":
        u_arc = _arc_pts(0.36, 0.64, 0.22, 0.22, 0, 180, 10)
        return [[(0.14, 0.28), (0.14, 1.05)], [(0.14, 0.64)] + list(reversed(u_arc)) + [(0.58, 0.28), (0.58, 0.88)]], 0.72
    if ch == "Ω":
        arc = _arc_pts(0.38, 0.44, 0.30, 0.36, 130, 410, 16)
        return [[(0.05, 0.95), (0.24, 0.95)] + arc + [(0.52, 0.95), (0.71, 0.95)]], 0.78
    if ch == " ":
        return [], 0.42
    return [], 0.40


def _discover_system_fonts() -> List[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
        "/System/Library/Fonts/Supplemental/DIN Alternate Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Avenir Next Condensed.ttc",
        "/System/Library/Fonts/Supplemental/Futura.ttc",
        "/System/Library/Fonts/Supplemental/GillSans.ttc",
        "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFCompact.ttf",
        "/System/Library/Fonts/Geneva.ttf",
    ]
    found: List[str] = []
    for p in candidates:
        if os.path.exists(p):
            try:
                ImageFont.truetype(p, 24)
                found.append(p)
            except Exception:
                continue
    return found


def _discover_italic_fonts() -> List[str]:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
        "/System/Library/Fonts/Supplemental/Arial Narrow Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Verdana Bold Italic.ttf",
        "/System/Library/Fonts/Supplemental/Trebuchet MS Bold Italic.ttf",
    ]
    found: List[str] = []
    for p in candidates:
        if os.path.exists(p):
            try:
                ImageFont.truetype(p, 24)
                found.append(p)
            except Exception:
                continue
    return found


_FONT_CACHE: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}


def _get_pil_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    f = _FONT_CACHE.get(key)
    if f is None:
        f = ImageFont.truetype(path, size)
        _FONT_CACHE[key] = f
    return f


def _split_subscript_parts(text: str) -> Optional[Tuple[str, str]]:
    """Split a RefDes like `R57`, `VR701`, `C107`, `U1A` into `(prefix, subscript_tail)`."""
    m = re.match(r"^([A-Z]{1,2})(\d{1,3}[A-DLR]?)$", text)
    if not m:
        return None
    return m.group(1), m.group(2)


def _render_vector_label(
    text: str,
    rng: random.Random,
    *,
    is_subscript: bool = False,
) -> np.ndarray:
    """Render crisp anti-aliased vintage technical drafting text via 3x supersampled polylines."""
    ss = 3  # supersampling factor
    base_h = rng.uniform(24.0, 36.0)
    aspect_x = rng.uniform(0.72, 1.15)  # condensed Pioneer -> round Toshiba
    slant = rng.uniform(-0.07, 0.08)
    stroke_px = max(2, int(round(rng.uniform(1.3, 3.0) * ss)))
    ink = rng.randint(5, 115) if rng.random() < 0.22 else rng.randint(5, 65)
    paper = rng.randint(202, 232) if rng.random() < 0.16 else rng.randint(232, 255)

    parts = _split_subscript_parts(text) if is_subscript else None
    if parts is not None:
        pref, sub = parts
        sub_scale = rng.uniform(0.45, 0.72)
        sub_h = base_h * sub_scale
        # Authentic Pioneer lowered subscript: bottom of subscript sits at 0.96..1.28 * base_h
        # (so top of subscript sits genuinely lowered below prefix top by ~30..65% of base_h!)
        sub_bottom = base_h * rng.uniform(0.96, 1.28)
        sub_drop = max(base_h * 0.24, sub_bottom - sub_h)
        pref_sub_gap = rng.uniform(-0.07, 0.12) * base_h
        sub_kern = rng.uniform(-0.09, 0.08) * sub_h
        pref_kern = rng.uniform(0.02, 0.12) * base_h
        char_specs = []
        for i, ch in enumerate(pref):
            char_specs.append((ch, base_h, 0.0, pref_kern if i < len(pref) - 1 else pref_sub_gap))
        for i, ch in enumerate(sub):
            char_specs.append((ch, sub_h, sub_drop, sub_kern if i < len(sub) - 1 else 0.0))
    else:
        kern = rng.uniform(-0.02, 0.14) * base_h
        char_specs = [(ch, base_h, 0.0, kern if i < len(text) - 1 else 0.0) for i, ch in enumerate(text)]

    # Collect absolute polyline coordinates
    placed_strokes: List[Tuple[List[Tuple[float, float]], int]] = []
    cur_x = 0.0
    max_y = base_h
    min_y = 0.0

    for ch, ch_h, y_off, gap in char_specs:
        strokes, adv = _vector_glyph_strokes(ch, rng)
        ch_w_scale = ch_h * aspect_x
        ch_stroke = max(2, int(round(stroke_px * (0.86 if ch_h < base_h * 0.85 else 1.0))))
        y_jit = rng.uniform(-0.8, 0.8)
        for poly in strokes:
            pts = []
            for gx, gy in poly:
                px = cur_x + gx * ch_w_scale + (1.0 - gy) * ch_h * slant
                py = y_off + y_jit + gy * ch_h
                pts.append((px, py))
                max_y = max(max_y, py)
                min_y = min(min_y, py)
            placed_strokes.append((pts, ch_stroke))
        cur_x += adv * ch_w_scale + gap

    pad_l = rng.uniform(4.0, 12.0)
    pad_r = rng.uniform(4.0, 12.0)
    pad_t = rng.uniform(3.0, 9.0)
    pad_b = rng.uniform(3.0, 9.0)

    cw = max(16, int(math.ceil((cur_x + pad_l + pad_r) * ss)))
    ch_img = max(16, int(math.ceil((max_y - min_y + pad_t + pad_b) * ss)))
    canvas = np.full((ch_img, cw), paper, dtype=np.uint8)

    for pts, thick in placed_strokes:
        arr = np.array(
            [[int(round((px + pad_l) * ss)), int(round((py - min_y + pad_t) * ss))] for px, py in pts],
            dtype=np.int32,
        )
        if len(arr) >= 2:
            cv2.polylines(canvas, [arr], isClosed=False, color=ink, thickness=thick, lineType=cv2.LINE_AA)

    # Anti-aliased downsample from 3x supersampled canvas
    out_w = max(12, int(round(cw / ss)))
    out_h = max(12, int(round(ch_img / ss)))
    return cv2.resize(canvas, (out_w, out_h), interpolation=cv2.INTER_AREA)


def _render_pil_label(
    text: str,
    font_paths: Sequence[str],
    rng: random.Random,
    *,
    is_subscript: bool = False,
    render_text: Optional[str] = None,
    bitmap_gif_mode: bool = False,
) -> np.ndarray:
    """Render vintage or modern web-GIF label with macOS sans/italic/mono font + optional hooked 7."""
    draw_text = render_text if render_text is not None else text
    fpath = rng.choice(font_paths)
    base_sz = rng.randint(11, 16) if bitmap_gif_mode else rng.randint(24, 38)
    ink = rng.randint(0, 35) if bitmap_gif_mode else (rng.randint(5, 115) if rng.random() < 0.22 else rng.randint(5, 65))
    paper = rng.randint(242, 255) if bitmap_gif_mode else (rng.randint(202, 232) if rng.random() < 0.16 else rng.randint(232, 255))
    add_hook7 = (not bitmap_gif_mode) and (rng.random() < 0.45)

    parts = _split_subscript_parts(draw_text) if is_subscript else None
    if parts is not None:
        pref, sub = parts
        sub_scale = rng.uniform(0.46, 0.72)
        sub_sz = max(13, int(round(base_sz * sub_scale)))
        f_pref = _get_pil_font(fpath, base_sz)
        f_sub = _get_pil_font(fpath, sub_sz)
        # Shift subscript baseline BELOW prefix baseline by 10..32% of cap height (authentic Pioneer!)
        sub_baseline_drop = int(round(rng.uniform(0.08, 0.30) * base_sz))
        pref_sub_gap = rng.randint(-2, 2)
        sub_kern = rng.randint(-2, 1)
        items = [(ch, f_pref, 0, rng.randint(-1, 2) if i < len(pref) - 1 else pref_sub_gap) for i, ch in enumerate(pref)]
        items += [(ch, f_sub, sub_baseline_drop, sub_kern if i < len(sub) - 1 else 0) for i, ch in enumerate(sub)]
    else:
        f_main = _get_pil_font(fpath, base_sz)
        kern = rng.randint(-1, 1) if bitmap_gif_mode else rng.randint(-1, 3)
        items = [(ch, f_main, 0, kern if i < len(draw_text) - 1 else 0) for i, ch in enumerate(draw_text)]

    canvas = Image.new("L", (480, 140), color=paper)
    draw = ImageDraw.Draw(canvas)
    cur_x = 20
    baseline_y = 72  # shared typographic baseline so '.', ',', '-', '+' sit at exact true vertical height!

    for ch, fnt, y_drop, gap in items:
        y_base = baseline_y + y_drop
        bb = draw.textbbox((cur_x, y_base), ch, font=fnt, anchor="ls")
        gw = max(3, bb[2] - bb[0])
        gh = max(3, bb[3] - bb[1])
        # Shift x so glyph left edge starts cleanly at cur_x
        x_draw = cur_x + (cur_x - bb[0])
        draw.text((x_draw, y_base), ch, fill=ink, font=fnt, anchor="ls")

        # Optionally draw authentic Japanese drafting hook on top-left of '7'
        if ch == "7" and add_hook7:
            bb_actual = draw.textbbox((x_draw, y_base), ch, font=fnt, anchor="ls")
            hook_x = bb_actual[0] + max(0, int(round(0.05 * gw)))
            hook_y0 = bb_actual[1]
            hook_y1 = hook_y0 + max(3, int(round(rng.uniform(0.20, 0.32) * gh)))
            thick = max(1, int(round(gh * 0.11)))
            draw.line([(hook_x, hook_y0), (hook_x, hook_y1)], fill=ink, width=thick)

        cur_x += gw + gap

    arr = np.array(canvas, dtype=np.uint8)
    ys, xs = np.nonzero(arr < paper - 18)
    if ys.size < 10:
        return _render_vector_label(text, rng, is_subscript=is_subscript)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    pad_x = rng.randint(2, 5) if bitmap_gif_mode else rng.randint(4, 12)
    pad_y = rng.randint(1, 4) if bitmap_gif_mode else rng.randint(3, 9)
    y0 = max(0, y0 - pad_y)
    y1 = min(arr.shape[0], y1 + pad_y)
    x0 = max(0, x0 - pad_x)
    x1 = min(arr.shape[1], x1 + pad_x)
    crop = arr[y0:y1, x0:x1]
    if bitmap_gif_mode and crop.shape[0] >= 6 and crop.shape[1] >= 6:
        # Simulate crisp 1-bit / 2-color web GIF rasterization optionally followed by 2x cubic upscale
        if rng.random() < 0.65:
            thr_b = int(round(0.5 * (ink + paper)))
            crop = np.where(crop < thr_b, ink, paper).astype(np.uint8)
        if rng.random() < 0.75:
            up_f = rng.uniform(1.8, 2.3)
            crop = cv2.resize(
                crop,
                (max(8, int(round(crop.shape[1] * up_f))), max(10, int(round(crop.shape[0] * up_f)))),
                interpolation=cv2.INTER_CUBIC,
            )
    return crop


def _add_pin_enclosure(img: np.ndarray, rng: random.Random, *, box_only: bool = False) -> np.ndarray:
    """
    Optionally wrap a synthetic pin/terminal number or Toshiba voltage callout in a
    vintage schematic circle, oval, or square/rectangular box (complete or clipped).
    """
    paper = int(np.clip(np.percentile(img, 92), 205, 255))
    ink = rng.randint(15, 95)
    h, w = img.shape[:2]
    pad_x = rng.randint(5, 10)
    pad_y = rng.randint(4, 8)
    framed = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=paper)
    fh, fw = framed.shape[:2]
    thick = rng.randint(1, 2)

    shape = rng.random()
    if (not box_only) and shape < 0.55:
        # Circled / oval pin number (like Pioneer/Toshiba terminal pads)
        cx, cy = fw // 2, fh // 2
        rx = max(6, fw // 2 - rng.randint(1, 3))
        ry = max(6, fh // 2 - rng.randint(1, 3))
        cv2.ellipse(framed, (cx, cy), (rx, ry), 0, 0, 360, ink, thick, cv2.LINE_AA)
    else:
        # Boxed terminal / connector pin number or Toshiba red-boxed voltage callout
        m = rng.randint(1, 3)
        cv2.rectangle(framed, (m, m), (fw - 1 - m, fh - 1 - m), ink, thick, cv2.LINE_AA)

    # Occasionally clip one edge slightly to mimic tight detector boxes around circled/boxed items
    if rng.random() < 0.35:
        c = rng.randint(1, 3)
        framed = framed[c : max(c + 8, fh - c), c : max(c + 8, fw - c)]
    return framed


def _apply_vintage_scan_augmentations(
    img: np.ndarray,
    rng: random.Random,
    *,
    is_refdes: bool = False,
    is_short: bool = False,
) -> np.ndarray:
    """Apply authentic 1970s schematic scan degradations (blur, ink bold/thin, wires, resistor teeth, specks)."""
    out = img.copy()
    h, w = out.shape[:2]
    paper = int(np.clip(np.percentile(out, 92), 228, 255))

    # 1. Slight aspect stretch (Pioneer narrow vs Yamaha wider)
    if rng.random() < 0.65:
        sx = rng.uniform(0.88, 1.14) if is_short else rng.uniform(0.84, 1.18)
        nw = max(10, int(round(w * sx)))
        out = cv2.resize(out, (nw, h), interpolation=cv2.INTER_CUBIC)
        h, w = out.shape[:2]

    # 2. Stroke weight variation (erode dark ink = bolder; dilate dark ink = thinner/faded)
    morph_p = rng.random()
    if morph_p < 0.24:
        k = np.ones((2, 2), dtype=np.uint8)
        out = cv2.erode(out, k, iterations=1)  # thicker ink
    elif morph_p < 0.40:
        # Guard against erasing already-thin strokes! Only thin genuinely bold glyphs.
        ink_frac = float(np.mean(out < max(80, paper - 45)))
        if ink_frac >= 0.11:
            k = np.ones((2, 2), dtype=np.uint8)
            cand = cv2.dilate(out, k, iterations=1)
            if float(np.mean(cand < max(80, paper - 45))) >= 0.03:
                out = cand

    # 3. Slight rotation (-3.5..+3.5 deg)
    if rng.random() < 0.45:
        ang = rng.uniform(-3.2, 3.2) if is_short else rng.uniform(-3.5, 3.5)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=paper)

    # 4. Clipped border wires (top/bottom horizontal or left/right vertical)
    wire_prob = 0.16 if is_short else 0.22
    if rng.random() < wire_prob:
        wire_ink = rng.randint(15, 95)
        thick = 1 if is_short else rng.randint(1, 2)
        side = rng.choice(["top", "bottom", "left", "right"])
        if side == "top":
            y = rng.randint(0, min(2, h - 1))
            x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
            cv2.line(out, (x0, y), (x1, y), wire_ink, thick)
        elif side == "bottom":
            y = rng.randint(max(0, h - 3), h - 1)
            x0, x1 = rng.randint(0, max(1, w // 4)), rng.randint(max(1, w // 2), w - 1)
            cv2.line(out, (x0, y), (x1, y), wire_ink, thick)
        elif side == "left":
            x = rng.randint(0, min(2, w - 1))
            cv2.line(out, (x, 0), (x, h - 1), wire_ink, thick)
        else:
            x = rng.randint(max(0, w - 3), w - 1)
            cv2.line(out, (x, 0), (x, h - 1), wire_ink, thick)

    # 5. Clipped bottom resistor zigzag teeth (authentic Pioneer horizontal resistor overlap!)
    if is_refdes and rng.random() < 0.14:
        tooth_ink = rng.randint(10, 70)
        n_teeth = rng.randint(2, 4)
        step = max(6, w // (n_teeth + 1))
        x_start = rng.randint(2, max(3, w // 4))
        tooth_h = rng.randint(3, min(7, max(4, h // 5)))
        pts = []
        for k in range(n_teeth):
            tx = min(w - 1, x_start + k * step)
            pts.append([tx, h - 1])
            pts.append([min(w - 1, tx + step // 2), max(0, h - 1 - tooth_h)])
        pts.append([min(w - 1, x_start + n_teeth * step), h - 1])
        cv2.polylines(out, [np.array(pts, dtype=np.int32)], False, tooth_ink, rng.randint(1, 2), cv2.LINE_AA)

    # 6. Blur (Yamaha soft scan) OR scan crispness / binarized photocopy edge (Pioneer/Toshiba)
    scan_mode = rng.random()
    if scan_mode < 0.42:
        sigma = rng.uniform(0.35, 1.15 if is_short else 1.25)
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=sigma)
    elif scan_mode < 0.60:
        # Downsample then upsample (low-DPI scan effect)
        f = rng.uniform(0.60, 0.85) if is_short else rng.uniform(0.55, 0.82)
        small = cv2.resize(out, (max(8, int(w * f)), max(8, int(h * f))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    elif scan_mode < 0.72:
        # Subtle high-contrast photocopy push
        mid = rng.uniform(140, 195)
        gain = rng.uniform(1.4, 2.2)
        out = np.clip((out.astype(np.float32) - mid) * gain + mid, 0, 255).astype(np.uint8)

    # 7. Subtle uneven background + halftone specks / Gaussian sensor noise
    if rng.random() < 0.65:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(2.0, 9.0), out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    if rng.random() < 0.28:
        n_specks = rng.randint(1, 5 if is_short else 7)
        for _ in range(n_specks):
            sx_p = rng.randint(0, w - 1)
            sy_p = rng.randint(0, h - 1)
            out[sy_p, sx_p] = rng.randint(30, 140)

    return resize_crop_to_height(out, TARGET_HEIGHT)


# ---------------------------------------------------------------------------
# 4. Domain-Matched Vintage Label Samplers
# ---------------------------------------------------------------------------

_REFDES_PREFIX_WEIGHTS = [
    ("R", 28), ("C", 28), ("Q", 12), ("D", 10),
    ("VR", 4), ("VC", 3), ("TC", 3), ("ZD", 3),
    ("IC", 3), ("L", 3), ("T", 2), ("U", 2),
    ("TR", 1), ("CR", 1), ("RV", 1), ("J", 1),
]
_REFDES_PREFIXES = [p for p, _ in _REFDES_PREFIX_WEIGHTS]
_REFDES_WEIGHTS = [w for _, w in _REFDES_PREFIX_WEIGHTS]

_HARD_2DIGIT_NUMS = [
    10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
    22, 24, 25, 27, 28, 30, 31, 32, 34, 36, 37, 38, 42, 43, 46, 47, 50,
    51, 55, 56, 57, 58, 59, 60, 61, 62, 63,
    64, 65, 67, 68, 69, 70, 71, 73, 75, 77,
    79, 81, 87, 94, 97,
]
_HARD_3DIGIT_NUMS = [
    100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 114, 115, 117, 118, 120, 121, 122, 123, 124,
    201, 207, 215, 301, 305, 307, 308, 311, 405, 406, 410, 413, 414, 415, 416, 419, 421, 423, 424, 426, 427, 428, 429, 430, 443,
    501, 502, 504, 508, 602, 701, 702, 717, 721, 723, 725, 807, 809, 902, 906, 907, 908, 911, 912,
]

_NOMINAL_VALUES_CORE = [
    "100K", "4.7M", "2.2K", "47/25", "100/35", "0.01", "47P", "3.9K", "560", "10/16", "0.47/50",
    "10K", "47K", "22K", "33K", "68K", "82K", "15K", "18K", "12K", "1.2K", "1.5K", "1.8K",
    "2.7K", "3.3K", "5.6K", "6.8K", "8.2K", "1K", "1M", "2.2M", "4.7K", "220K", "470K", "560K",
    "680K", "150K", "270K", "330K", "390K", "820K", "910K", "110K", "240K", "430K", "51K", "62K",
    "75K", "11K", "3.6K", "4.3K", "510", "300", "220", "150", "100", "470", "680", "22", "10",
    "4.7", "0.47", "0.22", "100K(B)", "50K(A)", "250K(B)", "10K(B)",
    "100KA2", "50KB1", "250KA1", "10KB", "50KA", "100KB", "15KM", "10KJ", "47KM",
    "5P0.47", "2P390", "1P4.7", "1P47", "2P10", "S100(1)", "S2.2K(1)", "S330(1)", "150(5W)",
    "100/16", "100/25", "100/50", "220/16", "220/25", "220/35", "470/25", "470/35", "47/16",
    "47/50", "10/25", "10/35", "10/50", "22/16", "22/25", "33/16", "4.7/25", "4.7/50", "3.3/50",
    "4.7/35", "4.7/35L", "10/25L", "1/50L", "0.47/35", "0.47/10", "0.33/10", "470/6", "6800/35", "0.01/500", "0.01/500X4",
    "2.2/50", "1/50", "0.47/25", "0.22/50", "0.1/50", "1000/35", "2200/50",
    "0.047", "0.022", "0.033", "0.068", "0.001", "0.0022", "0.0039", "0.0047", "0.0033", "0.1", "0.22",
    "10P", "15P", "22P", "33P", "56P", "68P", "100P", "150P", "220P", "330P", "470P", "560P", "1000P", "2200P", "5600P",
    "1N", "1.5N", "2.2N", "3.3N", "4.7N", "6.8N", "10N", "15N", "22N", "33N", "47N", "68N", "100N", "220N", "470N",
    "1K5", "2K2", "3K3", "3K9", "4K7", "6K8", "8K2", "1N5", "2N2", "4N7", "22N", "10N", "100N", "47N",
    "10μF", "4.7μF", "100μF", "0.01μF", "2.2μH", "4.7μH", "10μH", "18μH", "47μH", "100μH",
    "(K)0.01", "(K)0.047", "(M)0.022", "470/6.3", "100/6.3", "47/6.3", "470Ω", "100Ω",
    "+12V", "-12V", "+15V", "-15V", "+35V",
]

_PART_NUMBERS_CORE = [
    "2SC1312", "2SC945A", "2SC945", "2SC461", "2SC1815", "2SC1775", "2SC828", "2SC1919", "2SC1345",
    "2SA733", "2SA725", "2SA726", "2SA1015", "2SA798", "2SA872", "2SB507", "2SB541", "2SD313", "2SD388",
    "2SK30AW", "2SK30A", "2SK61", "2SK68A", "2SJ49", "3SK45", "3SK35",
    "HA1137", "HA1137W", "HA1138", "HA1156W-P", "HA1156W", "HA11211", "HA1196", "HA1201",
    "TA7136P", "TA7061AP", "TA7205P", "TA7317P", "LA1235", "LA3350", "LA1222",
    "UPC1161", "UPC1161C3", "UPC577H", "μPC577H", "μPC1161", "μPC1161C3",
    "RC4558", "RC4558P-L", "NE5532", "TL072", "LM741", "LM358", "UA741", "IG02920", "STK-463",
    "OPA2134", "OPA134", "OPA2604", "LM4562", "OP07", "OP27",
    "1S2473", "1S1555", "1S1885", "1S2076", "1S188FM", "1N4148", "1N4004", "1N4733A", "1N60",
    "WZ-140", "WZ-061", "WZ-130", "02Z15A", "02Z12A", "MZ-140", "RD13E", "EQA01-13R", "SIB01-02",
    "STV3H", "W06A", "M4C-41",
    "BC109", "BC107", "BC547B", "BC549", "BC557", "BC559", "BC548", "BC558", "BD139", "BD140",
    "2N2222", "2N3904", "2N3906", "2N5457", "TIP31C",
]

_SINGLE_TERMINAL_LETTERS = [
    "B", "E", "C", "G", "D", "S", "L", "R", "A", "K", "P", "N", "H", "V", "M", "T", "X", "Y", "F", "I",
]

_SHORT_TAGS_CORE = [
    "IN", "OUT", "GND", "GND", "GND", "+VE", "-VE", "+B", "-B", "B+", "B-", "T.P.", "TP", "NC", "COM",
    "VCC", "VEE", "VDD", "VSS", "AC", "DC", "AM", "FM", "IF", "RF", "AF",
    "CH", "CH1", "CH2", "AUX", "MIC", "TAPE", "PHONO", "REC", "PB", "MON",
    "ANT", "OSC", "DET", "MPX", "AGC", "AFC", "MONO", "STEREO", "SP", "PWR",
    "S.MET", "MUT", "DIN", "PLAY", "BIAS", "N.F.", "R CH", "L CH", "AM ANT",
    "FM-IF", "FM IF", "AR ANT", "VOLUME", "CONTROL", "TUNER", "POWER", "FILTER",
    "DRIVER", "BUFFER", "MUTING", "OUTPUT", "INPUT", "X2", "2/2", "1/2", "(B1)",
    "OFF", "ON", "LO", "HI", "L-CH", "R-CH", "SW", "FUSE", "LAMP", "METER",
    "1/4W", "1/2W", "1W", "2W", "5W", "3W", "1/8W", "ET", "IND",
]

_VOLTAGES_AND_CURRENTS_CORE = [
    "0V", "0.1V", "0.2V", "0.3V", "0.5V", "0.6V", "0.7V", "0.8V", "1.1V", "1.2V",
    "1.5V", "1.8V", "2.1V", "2.4V", "2.7V", "3.0V", "3.3V", "4.5V", "4.8V", "5V",
    "5.2V", "6V", "6.2V", "6.3V", "6.8V", "7.5V", "8.4V", "9V", "10V", "10.5V",
    "11.5V", "12V", "12.4V", "12.5V", "13V", "13.2V", "13.5V", "14.2V", "15V",
    "18V", "19V", "21V", "22V", "24V", "25V", "28V", "28.5V", "30V", "32V", "35V",
    "38V", "40V", "42V", "45V", "50V", "63V", "100V", "120V", "220V", "240V",
    "-0.6V", "-0.7V", "-1.2V", "-3.3V", "-5V", "-6.2V", "-12V", "-12.5V", "-13.2V",
    "-15V", "-18V", "-24V", "-28V", "-30V", "-32V", "-35V", "-40V", "-42V", "-45V",
    "+0.6V", "+1.2V", "+3.3V", "+5V", "+6.2V", "+12V", "+12.4V", "+13.2V", "+13.5V",
    "+15V", "+18V", "+24V", "+28V", "+30V", "+32V", "+35V", "+40V", "+42V", "+45V",
    "1MA", "2MA", "5MA", "10MA", "15MA", "20MA", "25MA", "30MA", "50MA", "100MA",
    "200MA", "300MA", "500MA", "1A", "1.5A", "2A", "3A", "5A", "50μA", "100μA",
    "5MV", "10MV", "50MV", "100MV", "200MV", "500MV",
    "10.7MHZ", "455KHZ", "19KHZ", "38KHZ", "1KHZ", "50HZ", "60HZ",
]

_BARE_NUMBERS_CORE = [
    "10", "12", "15", "18", "22", "27", "33", "39", "47", "51", "56", "62", "68",
    "75", "82", "91", "100", "110", "120", "130", "150", "160", "180", "200", "220",
    "240", "270", "300", "330", "360", "390", "430", "470", "510", "560", "620",
    "680", "750", "820", "910", "1000", "1200", "1500", "2200", "3300", "4700",
    "0.001", "0.0022", "0.0033", "0.0047", "0.01", "0.022", "0.033", "0.047",
    "0.068", "0.1", "0.22", "0.33", "0.47", "0.68", "1.0", "1.2", "1.5", "2.2",
    "3.3", "4.7", "6.8", "8.2", "12.4", "13.2", "28.5",
]


def _sample_pin_number_label(rng: random.Random) -> Tuple[str, bool]:
    """Return `(label, add_enclosure)` for single digits `0..9` and pin numbers `10..28`."""
    r = rng.random()
    if r < 0.56:
        # Single digits 0..9 (slightly emphasize 1..9 and tricky 0, 1, 4, 6, 7, 8, 9)
        lbl = str(rng.randint(0, 9))
        add_box = rng.random() < 0.34
    elif r < 0.90:
        # Two-digit IC / terminal / connector pin numbers 10..28
        lbl = str(rng.randint(10, 28))
        add_box = rng.random() < 0.36
    elif r < 0.96:
        lbl = str(rng.choice([30, 32, 36, 40, 42, 44, 48]))
        add_box = rng.random() < 0.25
    else:
        # Parenthesized pin numbers like (1)..(16)
        lbl = f"({rng.randint(1, 16)})"
        add_box = False
    return lbl, add_box


def _sample_short_tag_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.44:
        # Single terminal letters: B, E, C, G, D, S, L, R (heavily weighted on B/E/C/L/R/G/D/S)
        if rng.random() < 0.72:
            return rng.choice(["B", "E", "C", "G", "D", "S", "L", "R"])
        return rng.choice(_SINGLE_TERMINAL_LETTERS)
    elif r < 0.84:
        return rng.choice(_SHORT_TAGS_CORE)
    else:
        # Numbered short tags: TP1..TP9, SW1..SW6, S1..S9, CN1..CN9, J1..J12, P1..P12, F1..F4, B1..B4
        pfx = rng.choice(["TP", "TP-", "SW", "S", "CN", "J", "P", "F", "B", "PL", "RY"])
        return f"{pfx}{rng.randint(1, 12)}"


def _sample_voltage_label(rng: random.Random) -> str:
    if rng.random() < 0.65:
        lbl = rng.choice(_VOLTAGES_AND_CURRENTS_CORE)
    else:
        sign = rng.choices(["", "+", "-"], weights=[45, 27, 28], k=1)[0]
        if rng.random() < 0.55:
            whole = rng.randint(0, 48)
            frac = rng.randint(0, 9)
            val = f"{whole}.{frac}" if (whole < 30 and rng.random() < 0.75) else str(whole)
            unit = "V"
        elif rng.random() < 0.75:
            val = str(rng.choice([1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 80, 100, 150, 200, 300, 500]))
            unit = rng.choice(["MA", "MV", "μA"])
            sign = ""
        else:
            val = rng.choice(["0.5", "1", "1.5", "2", "2.5", "3", "5"])
            unit = "A"
            sign = ""
        lbl = f"{sign}{val}{unit}"
    if rng.random() < 0.14:
        lbl = f"({lbl})"
    return lbl


def _sample_refdes_label(rng: random.Random) -> str:
    pref = rng.choices(_REFDES_PREFIXES, weights=_REFDES_WEIGHTS, k=1)[0]
    r = rng.random()
    if pref in ("VR", "VC", "TC", "ZD", "IC", "L", "T", "U", "TR", "CR", "RV", "J"):
        if r < 0.32:
            num = rng.randint(1, 9)
        elif r < 0.78:
            num = rng.randint(10, 99)
        else:
            num = rng.choice([101, 102, 103, 104, 201, 301, 401, 701, 702, 704, 901])
    else:
        if r < 0.22:
            num = rng.randint(1, 9)
        elif r < 0.45:
            num = rng.choice(_HARD_2DIGIT_NUMS)
        elif r < 0.68:
            num = rng.randint(10, 99)
        elif r < 0.85:
            num = rng.choice(_HARD_3DIGIT_NUMS)
        else:
            num = rng.randint(100, 999)

    suffix = ""
    if pref in ("U", "IC", "VR") and rng.random() < 0.16:
        suffix = rng.choice(["A", "B"])
    elif pref in ("R", "C") and num <= 20 and rng.random() < 0.05:
        suffix = rng.choice(["L", "R"])
    return f"{pref}{num}{suffix}"


def _sample_value_label(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        return rng.choice(_BARE_NUMBERS_CORE)
    if r < 0.72:
        return rng.choice(_NOMINAL_VALUES_CORE)
    mode = rng.random()
    e12 = ["1", "1.2", "1.5", "1.8", "2.2", "2.7", "3.3", "3.9", "4.7", "5.6", "6.8", "8.2",
           "10", "12", "15", "18", "22", "27", "33", "39", "47", "51", "56", "62", "68", "75", "82", "91",
           "100", "120", "150", "180", "220", "270", "330", "390", "470", "510", "560", "680", "820"]
    if mode < 0.40:
        return f"{rng.choice(e12)}{rng.choice(['K', 'M', '', 'Ω'])}"
    elif mode < 0.72:
        cap = rng.choice(["0.1", "0.22", "0.47", "1", "2.2", "3.3", "4.7", "10", "22", "33", "47", "100", "220", "330", "470", "1000"])
        v = rng.choice(["6", "6.3", "10", "16", "25", "35", "50", "63", "100"])
        return f"{cap}/{v}"
    elif mode < 0.90:
        return f"{rng.choice(['10', '15', '22', '33', '47', '56', '68', '100', '150', '220', '330', '470', '1000'])}{rng.choice(['P', 'PF'])}"
    else:
        return f"{rng.choice(['0.001', '0.0022', '0.0033', '0.0047', '0.01', '0.022', '0.033', '0.047', '0.068', '0.1', '0.22', '0.47'])}"


def _sample_part_number_label(rng: random.Random) -> str:
    if rng.random() < 0.62:
        return rng.choice(_PART_NUMBERS_CORE)
    fam = rng.random()
    if fam < 0.45:
        letter = rng.choice(["A", "B", "C", "D", "K", "J"])
        num = rng.randint(100, 2999)
        if rng.random() < 0.24:
            # Japanese transistor gain-grade parens with commas (e.g. 2SC1815(Y,GR), 2SD667(C,D), 2SC1624(O,Y))
            suf = rng.choice(["(C,D)", "(O,Y)", "(Y,GR)", "(P,Q)", "(B,C)", "(R,O)", "(BL,GR)", "(Q,R)", "(D,E)"])
        else:
            suf = rng.choice(["", "", "A", "B", "AW", "Y", "GR", "BL", "-O", "-Y", "-GR", "-BL", "-P", "-G"])
        return f"2S{letter}{num}{suf}"
    elif fam < 0.72:
        pfx = rng.choice(["HA", "TA", "LA", "LM", "NE", "RC", "UPC", "μPC", "AN", "IG", "STK-"])
        num = rng.randint(300, 12999) if pfx != "STK-" else rng.randint(400, 499)
        suf = rng.choice(["", "P", "W", "W-P", "P-L", "AP", "C", "H", "C3"])
        return f"{pfx}{num}{suf}"
    elif fam < 0.90:
        return rng.choice([
            f"1S{rng.randint(1000, 2999)}{rng.choice(['', '', 'X2'])}",
            f"1S {rng.randint(1000, 2999)}X2",
            f"1N{rng.randint(4001, 5819)}{rng.choice(['', 'A'])}",
            f"WZ-{rng.randint(50, 240):03d}",
            f"02Z{rng.randint(5, 24)}{rng.choice(['A', 'B'])}",
            f"ERC{rng.randint(1, 9):02d}-{rng.randint(1, 20):02d}",
            f"RD{rng.randint(5, 24)}{rng.choice(['E', 'F', 'A'])}",
        ])
    else:
        return rng.choice([f"BC{rng.randint(107, 560)}", f"2N{rng.randint(2219, 5551)}"])


def _generate_symbol_or_wire_negative(rng: random.Random) -> np.ndarray:
    """
    Generate a non-text schematic negative crop (wall-to-wall wire stub, L-corner,
    T-junction, wire cross, resistor zigzag, capacitor plates, concentric icon,
    standalone '+' polarity mark, or faint halftone speck) so v2 learns to emit
    empty blank instead of hallucinating '1'/'2' on schematic geometry!
    """
    h = rng.randint(24, 56)
    w = rng.randint(20, 76)
    paper = rng.randint(215, 255)
    ink = rng.randint(10, 90)
    img = np.full((h, w), paper, dtype=np.uint8)
    kind = rng.random()
    thick = rng.randint(1, 2)

    if kind < 0.22:
        # Wall-to-wall horizontal or vertical wire / T-junction / L-corner (always touches edges!)
        if rng.random() < 0.45:
            y = rng.randint(h // 4, 3 * h // 4)
            cv2.line(img, (0, y), (w - 1, y), ink, thick)
            if rng.random() < 0.65:
                x = rng.randint(w // 4, 3 * w // 4)
                y2 = 0 if rng.random() < 0.5 else h - 1
                cv2.line(img, (x, y), (x, y2), ink, thick)
        else:
            x = rng.randint(w // 4, 3 * w // 4)
            cv2.line(img, (x, 0), (x, h - 1), ink, thick)
            # Add a perpendicular stub or junction dot so it is unambiguously wire geometry, NOT '1'
            y = rng.randint(h // 4, 3 * h // 4)
            if rng.random() < 0.65:
                x2 = 0 if rng.random() < 0.5 else w - 1
                cv2.line(img, (x, y), (x2, y), ink, thick)
            else:
                cv2.circle(img, (x, y), rng.randint(2, 4), ink, -1, cv2.LINE_AA)
    elif kind < 0.40:
        # Wire crossing (+) spanning wall-to-wall
        x = rng.randint(w // 3, 2 * w // 3)
        y = rng.randint(h // 3, 2 * h // 3)
        cv2.line(img, (0, y), (w - 1, y), ink, thick)
        cv2.line(img, (x, 0), (x, h - 1), ink, thick)
        if rng.random() < 0.45:
            cv2.circle(img, (x, y), rng.randint(2, 4), ink, -1, cv2.LINE_AA)
    elif kind < 0.58:
        # Resistor zigzag fragment
        n_teeth = rng.randint(2, 5)
        y_mid = h // 2
        amp = max(4, rng.randint(h // 5, h // 3))
        pts = [[0, y_mid]]
        step = max(5, w // (n_teeth + 1))
        for k in range(n_teeth):
            pts.append([min(w - 1, (k + 1) * step), y_mid + (amp if k % 2 == 0 else -amp)])
        pts.append([w - 1, y_mid])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, ink, thick, cv2.LINE_AA)
    elif kind < 0.74:
        # Parallel capacitor plates / ground bars
        if rng.random() < 0.55:
            cx = w // 2
            gap = rng.randint(3, 6)
            cv2.line(img, (cx - gap, 4), (cx - gap, h - 5), ink, thick)
            cv2.line(img, (cx + gap, 4), (cx + gap, h - 5), ink, thick)
            cv2.line(img, (0, h // 2), (cx - gap, h // 2), ink, thick)
            cv2.line(img, (cx + gap, h // 2), (w - 1, h // 2), ink, thick)
        else:
            cx = w // 2
            cv2.line(img, (cx, 0), (cx, h // 2), ink, thick)
            for idx_b, span in enumerate([w // 3, w // 5, w // 8]):
                yy = min(h - 2, h // 2 + idx_b * 4)
                cv2.line(img, (max(1, cx - span), yy), (min(w - 2, cx + span), yy), ink, thick)
    elif kind < 0.88:
        # Yamaha concentric circle icon / diode triangle / arrow
        cx, cy = w // 2, h // 2
        r = max(4, min(w, h) // 3)
        if rng.random() < 0.5:
            cv2.circle(img, (cx, cy), r, ink, thick, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(2, r // 2), ink, -1 if rng.random() < 0.5 else 1, cv2.LINE_AA)
        else:
            pts = np.array([[cx - r, cy - r], [cx + r, cy], [cx - r, cy + r]], dtype=np.int32)
            cv2.polylines(img, [pts], True, ink, thick, cv2.LINE_AA)
            cv2.line(img, (cx + r, cy - r), (cx + r, cy + r), ink, thick)
    else:
        # Blank paper with halftone specks / smudge
        for _ in range(rng.randint(2, 10)):
            cv2.circle(img, (rng.randint(0, w - 1), rng.randint(0, h - 1)), rng.randint(0, 1), rng.randint(50, 170), -1)

    if rng.random() < 0.45:
        img = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(0.3, 0.9))
    if rng.random() < 0.55:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(1.5, 7.0), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return resize_crop_to_height(img, TARGET_HEIGHT)


def generate_negative_samples(
    source_crops: Sequence[Dict[str, Any]],
    count: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """
    Generate balanced non-text / sideways-text negative crops (`label=""`) so
    `recognize_general_ocr_crops` emits empty blank on rotated vertical text
    (e.g. sideways `C64`) and wire/symbol fragments instead of hallucinating digits!
    """
    rng = random.Random(seed)
    eligible_sideways = [
        s for s in source_crops
        if len(str(s.get("label", ""))) >= 2 and s.get("image") is not None
    ]
    out: List[Dict[str, Any]] = []
    n_sideways = int(round(count * 0.55)) if eligible_sideways else 0

    for i in range(n_sideways):
        src = rng.choice(eligible_sideways)
        raw_im = src.get("raw_image", src["image"])
        rot_code = cv2.ROTATE_90_CLOCKWISE if rng.random() < 0.5 else cv2.ROTATE_90_COUNTERCLOCKWISE
        rot_im = cv2.rotate(raw_im, rot_code)
        # Occasionally crop slightly tighter (like a near-square DBNet box on sideways C64!)
        if rng.random() < 0.40 and rot_im.shape[0] > 18 and rot_im.shape[1] > 14:
            rh, rw = rot_im.shape[:2]
            cy0 = rng.randint(0, max(1, rh // 6))
            cy1 = rh - rng.randint(0, max(1, rh // 6))
            if cy1 - cy0 >= 12:
                rot_im = rot_im[cy0:cy1, :]
        im48 = resize_crop_to_height(rot_im, TARGET_HEIGHT)
        out.append({
            "id": f"neg_sideways_{i:05d}",
            "label": "",
            "category": "neg_sideways",
            "brand": "negative",
            "tile_id": "neg_sideways",
            "source": "negative_sideways",
            "image": im48,
        })

    for i in range(count - n_sideways):
        im48 = _generate_symbol_or_wire_negative(rng)
        out.append({
            "id": f"neg_symbol_{i:05d}",
            "label": "",
            "category": "neg_symbol",
            "brand": "negative",
            "tile_id": "neg_symbol",
            "source": "negative_symbol",
            "image": im48,
        })
    return out


def _web_gif_render_variant(label: str, category: str, rng: random.Random) -> str:
    """Render modern web-GIF lowercase/mixed-case glyphs while keeping canonical uppercase CTC target."""
    if category == "synth_value":
        # Lowercase SI unit suffixes & RKM letters ('22N'->'22n', '10K'->'10k', '3K3'->'3k3', '47P'->'47p')
        out_chars = []
        for ch in label:
            if ch in ("N", "K", "P", "U", "M") and rng.random() < 0.90:
                out_chars.append(ch.lower())
            else:
                out_chars.append(ch)
        return "".join(out_chars)
    if category == "synth_short_tag":
        if label == "GND":
            return rng.choice(["Gnd", "gnd", "GND"])
        if label in ("+VE", "-VE"):
            return label[0] + "ve"
        if label in ("IN", "OUT", "OUTPUT", "INPUT"):
            return label.capitalize()
    return label


def generate_synthetic_samples(
    count: int,
    seed: int,
    font_paths: Sequence[str],
    *,
    split_tag: str = "train",
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    italic_fonts = _discover_italic_fonts()
    samples: List[Dict[str, Any]] = []
    t0 = time.time()

    for i in range(count):
        r = rng.random()
        add_enclosure = False
        is_short = False
        if r < 0.26:
            label = _sample_refdes_label(rng)
            category = "synth_refdes_subscript"
            is_sub = True
            is_ref = True
        elif r < 0.38:
            label = _sample_refdes_label(rng)
            category = "synth_refdes_full"
            is_sub = False
            is_ref = True
        elif r < 0.52:
            label, add_enclosure = _sample_pin_number_label(rng)
            category = "synth_pin_number"
            is_sub = False
            is_ref = False
            is_short = True
        elif r < 0.63:
            label = _sample_short_tag_label(rng)
            category = "synth_short_tag"
            is_sub = False
            is_ref = False
            is_short = len(label) <= 2
        elif r < 0.74:
            label = _sample_voltage_label(rng)
            category = "synth_voltage"
            is_sub = False
            is_ref = False
            # ~18% of voltages get a Toshiba-style rectangular callout box!
            add_enclosure = rng.random() < 0.18
        elif r < 0.89:
            label = _sample_value_label(rng)
            category = "synth_value"
            is_sub = False
            is_ref = False
        else:
            label = _sample_part_number_label(rng)
            category = "synth_part_number"
            is_sub = False
            is_ref = False

        label = normalize_electronics_label(label)
        if not label:
            continue

        use_vector = (not font_paths) or (rng.random() < 0.50)
        # Ensure μ / Ω always render crisply via our vector drafting renderer
        if "μ" in label or "Ω" in label:
            use_vector = True

        # Modern web-GIF styles (bold-italic RefDes '*R4*'/'*C1*', lowercase SI units '22n'/'10n'/'3k3',
        # mixed-case net flags 'Gnd'/'In'/'Out'/'+ve', crisp 10-15px bitmap GIF rasterization)
        web_italic = (
            (not use_vector)
            and bool(italic_fonts)
            and category == "synth_refdes_full"
            and (rng.random() < 0.30)
        )
        web_lower = (
            (not use_vector)
            and category in ("synth_value", "synth_short_tag")
            and (rng.random() < 0.42)
        )
        bitmap_gif = (not use_vector) and (web_italic or web_lower or (rng.random() < 0.16))

        if use_vector:
            raw_img = _render_vector_label(label, rng, is_subscript=is_sub)
        else:
            f_pool = italic_fonts if web_italic else font_paths
            r_txt = _web_gif_render_variant(label, category, rng) if web_lower else label
            raw_img = _render_pil_label(
                label,
                f_pool,
                rng,
                is_subscript=is_sub,
                render_text=r_txt,
                bitmap_gif_mode=bitmap_gif,
            )

        if add_enclosure:
            raw_img = _add_pin_enclosure(raw_img, rng, box_only=(category == "synth_voltage"))

        aug_img = _apply_vintage_scan_augmentations(raw_img, rng, is_refdes=is_ref, is_short=is_short)
        samples.append({
            "id": f"synth_{split_tag}_{i:06d}",
            "label": label,
            "category": category,
            "brand": "synthetic",
            "tile_id": f"synth_{split_tag}",
            "source": "synthetic_vector" if use_vector else "synthetic_pil",
            "image": aug_img,
        })

        if (i + 1) % 5000 == 0 or (i + 1) == count:
            print(f"[synth_{split_tag}] generated {i + 1}/{count} ({time.time() - t0:.1f}s)")

    return samples


# ---------------------------------------------------------------------------
# 5. Fast Packed `.npz` + JSONL Manifest Writer + Visual Sanity Mosaic
# ---------------------------------------------------------------------------

def save_packed_split(
    samples: Sequence[Dict[str, Any]],
    npz_path: Path,
    manifest_path: Path,
) -> Dict[str, Any]:
    """Pack variable-width `h=48` grayscale uint8 crops into a single fast `.npz` + JSONL."""
    total_cols = sum(int(s["image"].shape[1]) for s in samples)
    strip = np.empty((TARGET_HEIGHT, total_cols), dtype=np.uint8)
    offsets = np.empty(len(samples), dtype=np.int64)
    widths = np.empty(len(samples), dtype=np.int32)
    labels: List[str] = []
    categories: List[str] = []
    sources: List[str] = []

    cursor = 0
    with manifest_path.open("w", encoding="utf-8") as mf:
        for i, s in enumerate(samples):
            im = s["image"]
            assert im.shape[0] == TARGET_HEIGHT and im.dtype == np.uint8
            w = int(im.shape[1])
            strip[:, cursor : cursor + w] = im
            offsets[i] = cursor
            widths[i] = w
            cursor += w
            labels.append(s["label"])
            categories.append(s["category"])
            sources.append(s["source"])
            meta = {
                "idx": i,
                "id": s["id"],
                "label": s["label"],
                "width": w,
                "category": s["category"],
                "brand": s.get("brand", ""),
                "tile_id": s.get("tile_id", ""),
                "source": s["source"],
            }
            if "png_path" in s:
                meta["png_path"] = s["png_path"]
            mf.write(json.dumps(meta, ensure_ascii=False) + "\n")

    np.savez(
        npz_path,
        pixels=strip,
        offsets=offsets,
        widths=widths,
        labels=np.array(labels, dtype=object),
        categories=np.array(categories, dtype=object),
        sources=np.array(sources, dtype=object),
        height=np.int32(TARGET_HEIGHT),
    )
    return {
        "count": len(samples),
        "total_cols": total_cols,
        "categories": dict(Counter(categories)),
        "npz_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
    }


def write_sample_mosaic(
    real_samples: Sequence[Dict[str, Any]],
    synth_samples: Sequence[Dict[str, Any]],
    out_path: Path,
) -> None:
    rng = random.Random(42)
    real_pick = rng.sample(list(real_samples), min(20, len(real_samples))) if real_samples else []
    synth_sub = [s for s in synth_samples if s["category"] == "synth_refdes_subscript"]
    synth_other = [s for s in synth_samples if s["category"] != "synth_refdes_subscript"]
    synth_pick = (
        rng.sample(synth_sub, min(16, len(synth_sub)))
        + rng.sample(synth_other, min(14, len(synth_other)))
    )
    picks = real_pick + synth_pick
    if not picks:
        return

    cell_w, cell_h = 200, 70
    cols = 5
    rows = int(math.ceil(len(picks) / float(cols)))
    canvas = np.full((rows * cell_h, cols * cell_w), 242, dtype=np.uint8)
    for idx, s in enumerate(picks):
        r, c = divmod(idx, cols)
        y0, x0 = r * cell_h, c * cell_w
        im = s["image"]
        scale = min(1.0, (cell_w - 10) / float(max(1, im.shape[1])))
        nw = max(8, int(round(im.shape[1] * scale)))
        nh = max(8, int(round(im.shape[0] * scale)))
        rs = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas[y0 + 3 : y0 + 3 + nh, x0 + 5 : x0 + 5 + nw] = rs
        tag = f"{s['label']} [{s['category'].replace('synth_', 's_').replace('real_', 'r_')[:14]}]"
        cv2.putText(canvas, tag, (x0 + 5, y0 + cell_h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.34, 30, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (x0, y0), (x0 + cell_w - 1, y0 + cell_h - 1), 200, 1)
    cv2.imwrite(str(out_path), canvas)


def split_real_by_tile(
    real_samples: Sequence[Dict[str, Any]],
    val_frac: float = 0.15,
    seed: int = 1337,
    force_train_tile_ids: Optional[Set[str]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Deterministically split real harvested crops into train / real_val by tile_id
    (zero tile overlap). Any tile already assigned to `force_train_tile_ids`
    (e.g. from Gemini `crops_train.jsonl`) is strictly kept in `real_train` so
    `real_val` stays 100% tile-disjoint from ALL training tiles!
    """
    by_tile: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    forced = set(force_train_tile_ids or ())
    for s in real_samples:
        by_tile[f"{s['brand']}:{s['tile_id']}"].append(s)

    eligible_val_keys: List[str] = []
    for k, items in sorted(by_tile.items()):
        raw_tid = str(items[0].get("tile_id", ""))
        if raw_tid in forced or raw_tid.removeprefix("yt_") in forced:
            continue
        eligible_val_keys.append(k)

    rng = random.Random(seed)
    rng.shuffle(eligible_val_keys)
    n_val = max(1, int(round(len(eligible_val_keys) * val_frac))) if len(eligible_val_keys) >= 4 else 0
    val_tiles = set(eligible_val_keys[:n_val])

    real_train, real_val = [], []
    for k, items in by_tile.items():
        if k in val_tiles:
            real_val.extend(items)
        else:
            real_train.extend(items)
    return real_train, real_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest zero-HITL real + Gemini + synthetic vintage electronics OCR dataset.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "training" / "ocr_dataset")
    parser.add_argument("--golden-manifest", type=Path, default=REPO_ROOT / "training" / "golden_eval" / "manifest.json")
    parser.add_argument("--accepted-ocr-dir", type=Path, default=REPO_ROOT / "training" / "self_improve_staging" / "accepted_ocr")
    parser.add_argument(
        "--gemini-ocr-dir",
        type=Path,
        default=REPO_ROOT / "training" / "gemini_ocr_dataset",
        help="Directory containing Gemini-extracted crops_train.jsonl (crops_val.jsonl is strictly held out!).",
    )
    parser.add_argument("--num-synth-train", type=int, default=30000)
    parser.add_argument("--num-synth-val", type=int, default=3000)
    parser.add_argument("--num-neg-train", type=int, default=2200, help="Sideways-text + wire/symbol blank negative crops for FP rejection.")
    parser.add_argument("--real-oversample", type=int, default=3, help="Oversampling factor for legacy real crops in train split.")
    parser.add_argument("--gemini-oversample", type=int, default=4, help="Base oversampling factor for Gemini real train crops (boosted to 6-7x on subscripts/vertical/pins/numbers).")
    parser.add_argument("--accepted-oversample", type=int, default=4, help="Base oversampling factor for consensus-accepted self-improve OCR crops.")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--skip-accepted-ocr", action="store_true")
    parser.add_argument("--reuse-real", action="store_true", help="Reuse existing legacy real crops from manifests instead of re-running RapidOCR.")
    parser.add_argument("--max-real-tiles", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t_start = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    real_crops_dir = out_dir / "real_crops"

    sx550_manifest = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires" / "manifest.json"
    exclusions = load_golden_exclusions(args.golden_manifest, sx550_manifest)

    # Strictly block any tile_id, crop SHA-256, or parent-sheet rect present in crops_val.jsonl from ever entering train!
    gemini_val_tile_ids, gemini_val_shas, gemini_val_rects = _load_gemini_val_exclusions(args.gemini_ocr_dir)
    if gemini_val_tile_ids:
        exclusions["excluded_tile_ids"] = set(exclusions["excluded_tile_ids"]) | gemini_val_tile_ids
    if gemini_val_shas:
        exclusions["excluded_sha256s"] = set(exclusions["excluded_sha256s"]) | gemini_val_shas

    print(
        f"[harvest] Loaded zero-leakage exclusions: "
        f"{len(exclusions['excluded_tile_ids'])} tile IDs (incl. {len(gemini_val_tile_ids)} Gemini val tiles), "
        f"{len(exclusions['excluded_sha256s'])} SHA-256 hashes (incl. {len(gemini_val_shas)} Gemini val crops), "
        f"rects={ {k: len(v) for k, v in exclusions['excluded_rects_by_brand'].items()} }"
    )

    # 1. Ingest ALL Train crops from Gemini exhaustive OCR dataset (ZERO val leakage!)
    gemini_train_samples: List[Dict[str, Any]] = []
    gemini_stats: Dict[str, int] = {}
    gemini_train_tile_ids: Set[str] = set()
    if not args.skip_gemini and (args.gemini_ocr_dir / "crops_train.jsonl").exists():
        gemini_train_samples, gemini_stats = ingest_gemini_ocr_train_crops(
            args.gemini_ocr_dir,
            exclusions,
            val_tile_ids=gemini_val_tile_ids,
            val_rects_by_brand=gemini_val_rects,
        )
        gemini_train_tile_ids = {s["tile_id"] for s in gemini_train_samples if s.get("tile_id")}
        print(
            f"[harvest] Ingested {len(gemini_train_samples)} unique REAL Gemini train crops "
            f"across {len(gemini_train_tile_ids)} tiles (stats={gemini_stats})"
        )
    elif not args.skip_gemini:
        print(f"[harvest] Note: {args.gemini_ocr_dir / 'crops_train.jsonl'} not found; proceeding without Gemini OCR crops.")

    # 1b. Always ingest consensus-accepted self-improve OCR crops (`accepted_ocr/manifest.jsonl`, ZERO golden/val leakage!)
    accepted_ocr_samples: List[Dict[str, Any]] = []
    accepted_ocr_stats: Dict[str, int] = {}
    if not args.skip_accepted_ocr and args.accepted_ocr_dir.exists():
        accepted_ocr_samples, accepted_ocr_stats = ingest_accepted_ocr_crops(
            args.accepted_ocr_dir,
            exclusions,
            real_crops_dir=real_crops_dir,
            val_tile_ids=gemini_val_tile_ids,
            val_sha256s=gemini_val_shas,
            val_rects_by_brand=gemini_val_rects,
        )
        print(
            f"[harvest] Ingested {len(accepted_ocr_samples)} unique consensus-accepted OCR crops "
            f"from {args.accepted_ocr_dir} (stats={accepted_ocr_stats})"
        )

    # 2. Legacy real harvested crops (tile-disjoint from golden & Gemini val)
    real_samples: List[Dict[str, Any]] = []
    real_stats: Dict[str, int] = {}
    if args.reuse_real and not args.skip_real:
        seen_ids: Set[str] = set()
        excl_ids = exclusions["excluded_tile_ids"]
        for mname in ("train_manifest.jsonl", "real_val_manifest.jsonl"):
            mp = out_dir / mname
            if not mp.exists():
                continue
            for line in mp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if not str(rec.get("category", "")).startswith("real_"):
                    continue
                if str(rec.get("source", "")) == "accepted_ocr":
                    continue
                tid = str(rec.get("tile_id", ""))
                if tid in excl_ids or tid.removeprefix("yt_") in excl_ids:
                    continue
                base_id = re.sub(r"_rep\d+$", "", str(rec["id"]))
                if base_id in seen_ids:
                    continue
                pp = rec.get("png_path")
                if not pp or not (REPO_ROOT / pp).exists():
                    continue
                im = cv2.imread(str(REPO_ROOT / pp), cv2.IMREAD_GRAYSCALE)
                if im is None or im.shape[0] != TARGET_HEIGHT:
                    continue
                seen_ids.add(base_id)
                real_samples.append({
                    "id": base_id,
                    "label": normalize_electronics_label(rec["label"]),
                    "category": rec["category"],
                    "brand": rec.get("brand", ""),
                    "tile_id": tid,
                    "source": rec.get("source", ""),
                    "image": im,
                    "png_path": pp,
                })
        real_samples = [s for s in real_samples if s["label"]]
        real_stats = dict(Counter(s["category"] for s in real_samples))
        print(f"[harvest] Reused {len(real_samples)} unique legacy real crops from {out_dir}")
    elif not args.skip_real:
        real_samples, real_stats = harvest_real_crops(
            exclusions,
            args.accepted_ocr_dir,
            real_crops_dir,
            max_tiles=args.max_real_tiles,
        )

    real_train, real_val = split_real_by_tile(
        real_samples,
        val_frac=0.15,
        seed=args.seed,
        force_train_tile_ids=gemini_train_tile_ids,
    )
    print(f"[harvest] Legacy real crops split (100% tile-disjoint): real_train={len(real_train)}, real_val={len(real_val)}")

    font_paths = _discover_system_fonts()
    print(f"[harvest] Discovered {len(font_paths)} technical system fonts for hybrid rendering.")

    synth_train = generate_synthetic_samples(args.num_synth_train, args.seed, font_paths, split_tag="train")
    synth_val = generate_synthetic_samples(args.num_synth_val, args.seed + 9999, font_paths, split_tag="val")

    # Combine oversampled Gemini real train + oversampled legacy real train + synthetic train
    rng = random.Random(args.seed + 7)
    train_all: List[Dict[str, Any]] = list(synth_train)

    # Pre-cache grayscale train tiles & sibling boxes for real YOLO-Text bbox-jitter crops!
    tile_gray_cache: Dict[str, Optional[np.ndarray]] = {}
    tile_sibling_boxes: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for s in gemini_train_samples:
        if s.get("tile_id") and s.get("bbox"):
            tile_sibling_boxes[str(s["tile_id"])].append(s["bbox"])

    def _get_tile_gray(tile_img_ref: str) -> Optional[np.ndarray]:
        if not tile_img_ref:
            return None
        if tile_img_ref in tile_gray_cache:
            return tile_gray_cache[tile_img_ref]
        p = _resolve_crop_path(tile_img_ref, args.gemini_ocr_dir)
        if p is None or not p.is_file():
            tile_gray_cache[tile_img_ref] = None
            return None
        bgr_t = cv2.imread(str(p))
        if bgr_t is None:
            tile_gray_cache[tile_img_ref] = None
            return None
        g_t = cv2.cvtColor(bgr_t, cv2.COLOR_BGR2GRAY)
        g_t = _strip_red_highlights(bgr_t, g_t)
        tile_gray_cache[tile_img_ref] = g_t
        return g_t

    gemini_expanded = 0
    gemini_jittered_count = 0
    for s in gemini_train_samples:
        n_rep = _gemini_crop_oversample_factor(s, args.gemini_oversample)
        # Keep prose oversampling moderate (2x) so RefDes/values/pins/voltages stay dominant
        if str(s.get("raw_category", "")) == "prose":
            n_rep = min(n_rep, 2)
        raw_src = s.get("raw_image", s["image"])
        stripped_src = _strip_and_tighten_general_crop(raw_src)
        is_ref = str(s.get("raw_category", "")) == "refdes"
        tile_g = _get_tile_gray(str(s.get("tile_image_path") or "")) if s.get("bbox") else None
        sibs = tile_sibling_boxes.get(str(s.get("tile_id") or ""), ())
        for rep in range(n_rep):
            entry = {k: v for k, v in s.items() if k not in ("raw_image", "bbox", "tile_image_path")}
            if rep == 0:
                entry["image"] = s["image"]
            elif rep == 1:
                # Exact clean border-stripped tight view (1:1 matches runtime strip_borders=True!)
                entry["id"] = f"{s['id']}_rep1_strip"
                entry["image"] = stripped_src
            elif tile_g is not None and s.get("bbox") is not None and rep in (2, 3):
                # Real YOLO-Text bbox-margin jitter directly from full train tile!
                jit_raw = _extract_jittered_tile_crop(
                    tile_g,
                    s["bbox"],
                    str(s.get("orientation", "H")),
                    sibs,
                    rng,
                )
                if jit_raw is not None:
                    jit_im = (
                        _strip_and_tighten_general_crop(jit_raw)
                        if rep == 3
                        else resize_crop_to_height(jit_raw, TARGET_HEIGHT)
                    )
                    if _can_fit_ctc_label(int(jit_im.shape[1]), s["label"]):
                        entry["id"] = f"{s['id']}_rep{rep}_jit"
                        entry["image"] = jit_im
                        gemini_jittered_count += 1
                    else:
                        base_im = stripped_src if (rep % 2 == 1) else s["image"]
                        entry["id"] = f"{s['id']}_rep{rep}"
                        entry["image"] = _apply_gentle_real_augmentation(base_im, rng, is_refdes=is_ref)
                else:
                    base_im = stripped_src if (rep % 2 == 1) else s["image"]
                    entry["id"] = f"{s['id']}_rep{rep}"
                    entry["image"] = _apply_gentle_real_augmentation(base_im, rng, is_refdes=is_ref)
            else:
                base_im = stripped_src if (rep % 2 == 1) else s["image"]
                entry["id"] = f"{s['id']}_rep{rep}"
                entry["image"] = _apply_gentle_real_augmentation(base_im, rng, is_refdes=is_ref)
            train_all.append(entry)
            gemini_expanded += 1
    print(f"[harvest] Added {gemini_jittered_count} real YOLO-Text bbox-jittered Gemini crops from full tiles.")

    accepted_expanded = 0
    for s in accepted_ocr_samples:
        base_ov = max(1, int(args.accepted_oversample))
        n_rep = min(
            base_ov + 4,
            base_ov
            + (2 if s.get("has_subscript") else 0)
            + (1 if s.get("teacher_verified") else 0)
            + (1 if s.get("dual_view_hard") else 0)
            + (1 if str(s.get("orientation", "H")).upper() in ("V", "V_DOWN") else 0),
        )
        raw_src = s.get("raw_image", s["image"])
        stripped_src = _strip_and_tighten_general_crop(raw_src)
        is_ref = str(s.get("raw_category", "")) == "refdes"
        for rep in range(n_rep):
            entry = {k: v for k, v in s.items() if k != "raw_image"}
            if rep == 0:
                entry["image"] = s["image"]
            elif rep == 1:
                entry["id"] = f"{s['id']}_rep1_strip"
                entry["image"] = stripped_src
            else:
                base_im = stripped_src if (rep % 2 == 1) else s["image"]
                entry["id"] = f"{s['id']}_rep{rep}"
                entry["image"] = _apply_gentle_real_augmentation(base_im, rng, is_refdes=is_ref)
            train_all.append(entry)
            accepted_expanded += 1

    legacy_expanded = 0
    for rep in range(max(1, args.real_oversample)):
        for s in real_train:
            if rep == 0:
                train_all.append(s)
            else:
                aug_copy = dict(s)
                aug_copy["id"] = f"{s['id']}_rep{rep}"
                aug_copy["image"] = _apply_gentle_real_augmentation(
                    s["image"], rng, is_refdes=s["category"].startswith("real_refdes")
                )
                train_all.append(aug_copy)
            legacy_expanded += 1

    neg_samples: List[Dict[str, Any]] = []
    if args.num_neg_train > 0:
        neg_pool = gemini_train_samples + accepted_ocr_samples + synth_train[:4000]
        neg_samples = generate_negative_samples(neg_pool, args.num_neg_train, args.seed + 777)
        train_all.extend(neg_samples)

    rng.shuffle(train_all)
    print(
        f"[harvest] Combined train split: synth={len(synth_train)} + "
        f"gemini_real={gemini_expanded} ({len(gemini_train_samples)} unique) + "
        f"accepted_ocr={accepted_expanded} ({len(accepted_ocr_samples)} unique) + "
        f"legacy_real={legacy_expanded} ({len(real_train)} unique) + "
        f"neg={len(neg_samples)} = {len(train_all)} total"
    )

    train_info = save_packed_split(train_all, out_dir / "train_packed.npz", out_dir / "train_manifest.jsonl")
    val_info = save_packed_split(synth_val, out_dir / "val_packed.npz", out_dir / "val_manifest.jsonl")
    real_val_info = save_packed_split(real_val, out_dir / "real_val_packed.npz", out_dir / "real_val_manifest.jsonl")

    mosaic_real = (accepted_ocr_samples + gemini_train_samples + real_samples) if (accepted_ocr_samples or gemini_train_samples) else real_samples
    write_sample_mosaic(mosaic_real, synth_train, out_dir / "sample_mosaic.png")

    summary = {
        "vocab": VOCAB_LIST,
        "vocab_size": len(VOCAB_LIST),
        "target_height": TARGET_HEIGHT,
        "elapsed_s": round(time.time() - t_start, 2),
        "exclusions": {
            "tile_ids": len(exclusions["excluded_tile_ids"]),
            "gemini_val_tile_ids": len(gemini_val_tile_ids),
            "sha256s": len(exclusions["excluded_sha256s"]),
            "rects_by_brand": {k: len(v) for k, v in exclusions["excluded_rects_by_brand"].items()},
            "gemini_val_rects_by_brand": {k: len(v) for k, v in gemini_val_rects.items()},
        },
        "gemini_harvest_stats": gemini_stats,
        "gemini_train_unique": len(gemini_train_samples),
        "gemini_train_expanded": gemini_expanded,
        "accepted_ocr_stats": accepted_ocr_stats,
        "accepted_ocr_unique": len(accepted_ocr_samples),
        "accepted_ocr_expanded": accepted_expanded,
        "real_harvest_stats": real_stats,
        "real_train_unique": len(real_train),
        "real_val_unique": len(real_val),
        "train": train_info,
        "synth_val": val_info,
        "real_val": real_val_info,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[harvest] DONE in {summary['elapsed_s']}s! Stats saved to {out_dir / 'dataset_stats.json'}")
    print(f"  train={train_info['count']} ({train_info['npz_mb']} MB), synth_val={val_info['count']}, real_val={real_val_info['count']}")


if __name__ == "__main__":
    _ensure_ocr_runtime_venv()
    main()
