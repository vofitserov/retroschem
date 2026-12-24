#!/usr/bin/env python3
"""
1,000-Tile 33%-Overlapping Full-IC-Safe Tile Generator & Auto-Label Harvester
(`training/sources/tiles/`).

Covers ALL 14 large vintage receiver schematics in `schematics/`:
  - Pioneer (6): SX-550, SX-626, SX-727, SX-750, SX-780, SX-3700
  - Toshiba (4): SA-304, SA-400, SA-500, SA-725
  - Yamaha  (4): CR-600, CR-620, CR-800, CR-1020

Pipeline Phases (`--phase catalog|slice|harvest|verify|all`):
  1. `catalog`:
     - Loads each scan, verifies orientation (`detect_page_orientation_90` /
       `rotate_image_ccw`), calibrates working DPI scale for 1200ppi scans so all
       14 sheets share the optimal ~55–85px symbol scale sweet spot (while keeping
       Golden Eval scans Pioneer SX-550, Toshiba SA-725, Yamaha CR-620 at native 1.0x).
     - Runs a 2-scale overlapping batched YOLOv11n-pose detection pass (standard +
       macro IC rescue pass) with WBF/NMS merging and `ic_pin_extractor` ink-frame /
       circled-badge snapping to build `training/sources/tiles/sheet_ic_catalog.json`.
  2. `slice`:
     - Generates 33%-overlapping (`stride = int(round(tile_size * 0.67))`) active
       circuit windows across all 14 scans, skipping blank margins / legends / title
       blocks.
     - Enforces ZERO SPLIT ICs via an iterative fixed-point IC-safe window solver
       guaranteeing margin >= max(120, int(0.22 * max(ic_w, ic_h))) on all 4 sides
       of every included IC/op-amp (clipped only at physical image borders) and
       >= 16px clearance from every excluded IC/op-amp.
     - Strictly enforces ZERO spatial overlap and ZERO SHA-256 overlap with
       `training.pipeline.golden_eval.load_golden_exclusions()`.
     - Selects EXACTLY 1,000 diverse, circuit-rich tiles balanced across all 14 scans
       (keeping 100% of non-val-seam IC/op-amp tiles), creates a spatially disjoint
       stratified `train` (~900) / `val` (~100) split, and saves lossless PNGs in
       `training/sources/tiles/images/`.
  3. `harvest`:
     - Runs parallel multiprocess auto-labeling across all 1,000 tiles:
       * Full class 0..23 YOLOv11n-pose detections + keypoints + junctions/crossings/cap_plus
       * OCR token extraction (`extract_ocr_tokens`)
       * `enrich_ic_elements_with_pins` harvesting `ic_pin` boxes & `(pin_x, pin_y, port_x, port_y)`
         for every IC and op-amp
       * Multi-scale 4-rotation NCC + hollow-rectangle structural verification + OCR
         crystal/ceramic-filter miner against both reference crystal templates (`T103`
         2-pin crystal & `Z101 10.7MM` 3-pin ceramic filter)
     - Saves `training/sources/tiles/auto_labels/<tile_id>.json`,
       `training/sources/tiles/crystal_candidates.json`, and finalized
       `training/sources/tiles/manifest.json` (including curated 20-tile `gemini_eval_subset`).
  4. `verify`:
     - Programmatically asserts exact count = 1,000, 0/N split ICs, minimum IC border
       margins, 0 Golden Eval leakage, 0 train/val spatial overlap, 33% overlap stats,
       and emits a comprehensive verification report (`training/sources/tiles/verification_report.json`).
"""

from __future__ import annotations

import os

# MUST be set BEFORE importing cv2 for 1200ppi scans (up to 758 MP)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**32)

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models import CVOptions
from backend.recognition.stages.s1_scan import (
    _preprocess_vintage_image,
    detect_page_orientation_90,
    rotate_image_ccw,
)
from training.pipeline.golden_eval import load_golden_exclusions
from backend.recognition.ic.frame_snap import (
    _fit_opamp_triangle_geom,
    has_valid_ic_frame,
    snap_ic_bbox_to_frame,
)
from backend.recognition.ic.nn_pins import (
    _strip_chromatic_red_pink,
    enrich_ic_elements_with_pins,
)
from backend.ocr.extract import extract_ocr_tokens
from backend.recognition.core.types import Element
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import CLASS_NAMES, ID_TO_CLASS, VisionDetection
from backend.vision_model.tiler import (
    LargeSheetTilePlan,
    TileWindow,
    _build_lowres_activity_maps,
    _rect_mean_from_integral,
    detect_large_schematic_tiled,
    detect_non_circuit_blocks,
)

# Re-disable PIL decompression bomb cap AFTER importing cv_pipeline (which caps it at 600MP)
Image.MAX_IMAGE_PIXELS = None

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "sources" / "tiles"
TARGET_TOTAL_TILES = 1000
TARGET_VAL_TILES = 100
TARGET_TRAIN_TILES = TARGET_TOTAL_TILES - TARGET_VAL_TILES
TARGET_GEMINI_EVAL_TILES = 20

TARGET_OVERLAP = 0.33
IC_EXCL_PAD_PX = 16
GOLDEN_SAFETY_PAD_PX = 12

def _binarize_tile_fast(tile_gray: np.ndarray, opts: CVOptions) -> np.ndarray:
    """Binarize a grayscale crop at native scale via the unified `_preprocess_vintage_image` helper."""
    bgr = cv2.cvtColor(tile_gray, cv2.COLOR_GRAY2BGR) if tile_gray.ndim == 2 else tile_gray
    _, binary, _, _, _ = _preprocess_vintage_image(bgr, opts, scale_override=1.0)
    if binary.shape[:2] != tile_gray.shape[:2]:
        binary = cv2.resize(binary, (tile_gray.shape[1], tile_gray.shape[0]), interpolation=cv2.INTER_NEAREST)
    return binary


def has_valid_opamp_triangle(
    binary: np.ndarray, bbox: Tuple[int, int, int, int]
) -> Tuple[bool, str, Tuple[int, int, int, int]]:
    """Wrap `ic_pin_extractor._fit_opamp_triangle_geom` to verify & bound a triangular op-amp body."""
    va, vb, vapex, apex_dir, _, _, fitted_ok = _fit_opamp_triangle_geom(binary, bbox)
    if not fitted_ok:
        return False, apex_dir, bbox
    xs = [va[0], vb[0], vapex[0]]
    ys = [va[1], vb[1], vapex[1]]
    x0, y0 = int(math.floor(min(xs))), int(math.floor(min(ys)))
    x1, y1 = int(math.ceil(max(xs))), int(math.ceil(max(ys)))
    return True, apex_dir, (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


# Optional crystal reference crops (2-pin T103 & 3-pin Z101 10.7MM) used only by harvest/refine_crystals.
_c2_env = os.environ.get("RETROSCHEM_CRYSTAL_2PIN_REF", "").strip()
_c3_env = os.environ.get("RETROSCHEM_CRYSTAL_3PIN_REF", "").strip()
CRYSTAL_2PIN_REF_PATH: Optional[Path] = Path(_c2_env) if _c2_env else None
CRYSTAL_3PIN_REF_PATH: Optional[Path] = Path(_c3_env) if _c3_env else None


# ---------------------------------------------------------------------------
# All 14 Large Vintage Schematic Scans
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScanSpec:
    schematic_id: str
    brand: Literal["pioneer", "toshiba", "yamaha"]
    model_name: str
    rel_path: str
    expected_rotate_ccw: int
    work_scale: float
    base_tile_size: int
    slice_tile_size: int
    max_tile_size: int


ALL_14_SCANS: Tuple[ScanSpec, ...] = (
    # Pioneer (6) — calibrated slice_tile_size ~1024-1120 work px (~1024-2450 native px)
    ScanSpec("pioneer_sx550", "pioneer", "Pioneer SX-550", "schematics/pioneer_sx550.png", 0, 1.00, 1120, 1024, 1850),
    ScanSpec("pioneer_sx626", "pioneer", "Pioneer SX-626", "schematics/pioneer_sx626.png", 0, 0.44, 1280, 1088, 2200),
    ScanSpec("pioneer_sx727", "pioneer", "Pioneer SX-727", "schematics/pioneer_sx727.png", 0, 0.52, 1184, 1024, 2000),
    ScanSpec("pioneer_sx750", "pioneer", "Pioneer SX-750", "schematics/pioneer_sx750.png", 0, 0.60, 1184, 1024, 2000),
    ScanSpec("pioneer_sx780", "pioneer", "Pioneer SX-780", "schematics/pioneer_sx780.png", 0, 0.52, 1280, 1088, 2200),
    ScanSpec("pioneer_sx3700", "pioneer", "Pioneer SX-3700", "schematics/pioneer_sx3700.jpg", 0, 0.52, 1248, 1088, 2300),
    # Toshiba (4)
    ScanSpec("toshiba_sa304", "toshiba", "Toshiba SA-304", "schematics/toshiba_sa304.png", 0, 0.56, 1184, 1024, 2000),
    ScanSpec("toshiba_sa400", "toshiba", "Toshiba SA-400", "schematics/toshiba_sa400.png", 0, 0.52, 1184, 1024, 2000),
    ScanSpec("toshiba_sa500", "toshiba", "Toshiba SA-500", "schematics/toshiba_sa500.png", 0, 0.55, 1184, 1024, 2000),
    ScanSpec("toshiba_sa725", "toshiba", "Toshiba SA-725", "schematics/toshiba_sa725.jpg", 0, 1.00, 1472, 1344, 2400),
    # Yamaha (4)
    ScanSpec("yamaha_cr600", "yamaha", "Yamaha CR-600", "schematics/yamaha_cr600.png", 0, 0.74, 1152, 1024, 1950),
    ScanSpec("yamaha_cr620", "yamaha", "Yamaha CR-620", "schematics/yamaha_cr620.jpg", 90, 1.00, 1152, 1024, 1950),
    ScanSpec("yamaha_cr800", "yamaha", "Yamaha CR-800", "schematics/yamaha_cr800.png", 0, 0.64, 1184, 1024, 2000),
    ScanSpec("yamaha_cr1020", "yamaha", "Yamaha CR-1020", "schematics/yamaha_cr1020.png", 0, 0.55, 1248, 1088, 2200),
)
SCAN_BY_ID: Dict[str, ScanSpec] = {s.schematic_id: s for s in ALL_14_SCANS}


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _rect_intersects(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _rect_inter_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def _rect_area(r: Tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _rect_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    inter = _rect_inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = _rect_area(a) + _rect_area(b) - inter
    return inter / union if union > 1e-6 else 0.0


def _required_ic_margin(ic_w: int, ic_h: int) -> int:
    return max(120, int(math.ceil(0.22 * float(max(ic_w, ic_h)))))


def _required_ic_box(
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    ix0, iy0, ix1, iy1 = ic_xyxy
    m = _required_ic_margin(ix1 - ix0, iy1 - iy0)
    return (
        max(0, ix0 - m),
        max(0, iy0 - m),
        min(img_w, ix1 + m),
        min(img_h, iy1 + m),
    )


def _ic_excl_box(
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad: int = IC_EXCL_PAD_PX,
) -> Tuple[int, int, int, int]:
    ix0, iy0, ix1, iy1 = ic_xyxy
    return (
        max(0, ix0 - pad),
        max(0, iy0 - pad),
        min(img_w, ix1 + pad),
        min(img_h, iy1 + pad),
    )


def _rect_contains(
    outer: Tuple[int, int, int, int],
    inner: Tuple[int, int, int, int],
) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def _work_to_native_xyxy(
    work_xyxy: Tuple[int, int, int, int],
    work_scale: float,
    native_w: int,
    native_h: int,
) -> Tuple[int, int, int, int]:
    if abs(work_scale - 1.0) < 1e-6:
        return (
            max(0, min(native_w, int(work_xyxy[0]))),
            max(0, min(native_h, int(work_xyxy[1]))),
            max(0, min(native_w, int(work_xyxy[2]))),
            max(0, min(native_h, int(work_xyxy[3]))),
        )
    inv = 1.0 / work_scale
    x0 = max(0, min(native_w, int(math.floor(work_xyxy[0] * inv))))
    y0 = max(0, min(native_h, int(math.floor(work_xyxy[1] * inv))))
    x1 = max(x0 + 1, min(native_w, int(math.ceil(work_xyxy[2] * inv))))
    y1 = max(y0 + 1, min(native_h, int(math.ceil(work_xyxy[3] * inv))))
    return (x0, y0, x1, y1)


def _load_upright_and_work_image(
    spec: ScanSpec,
) -> Tuple[np.ndarray, int, int, int]:
    """
    Load schematic, verify/apply 90° CCW orientation via `detect_page_orientation_90`
    and `rotate_image_ccw`, and return `(work_bgr, native_w, native_h, rotate_ccw)`.
    """
    full_path = REPO_ROOT / spec.rel_path
    bgr = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read schematic image: {full_path}")

    raw_h, raw_w = bgr.shape[:2]
    preview_scale = min(1.0, 2000.0 / float(max(raw_w, raw_h)))
    preview = cv2.resize(
        bgr,
        (max(64, int(round(raw_w * preview_scale))), max(64, int(round(raw_h * preview_scale)))),
        interpolation=cv2.INTER_AREA,
    )
    det_rot = int(detect_page_orientation_90(preview))
    del preview
    rot_ccw = det_rot if det_rot in (0, 90, 180, 270) else spec.expected_rotate_ccw
    if rot_ccw != spec.expected_rotate_ccw:
        print(
            f"  [orient] {spec.schematic_id}: detected={det_rot}°, expected={spec.expected_rotate_ccw}° "
            f"-> using expected={spec.expected_rotate_ccw}°",
            flush=True,
        )
        rot_ccw = spec.expected_rotate_ccw

    if rot_ccw != 0:
        bgr = rotate_image_ccw(bgr, rot_ccw)

    native_h, native_w = bgr.shape[:2]
    if abs(spec.work_scale - 1.0) < 1e-6:
        work_bgr = bgr
    else:
        ww = max(64, int(round(native_w * spec.work_scale)))
        wh = max(64, int(round(native_h * spec.work_scale)))
        work_bgr = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA)
        del bgr
        gc.collect()

    return work_bgr, native_w, native_h, rot_ccw


def _build_grid_plan(
    image: np.ndarray,
    tile_size: int,
    overlap: float,
    *,
    skip_empty: bool = True,
) -> LargeSheetTilePlan:
    """Build an ink-gated overlapping tile plan with exact tile_size and overlap."""
    img_h, img_w = image.shape[:2]
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    tw = min(int(tile_size), img_w)
    th = min(int(tile_size), img_h)
    stride_x = max(64, int(round(tw * (1.0 - eff_overlap))))
    stride_y = max(64, int(round(th * (1.0 - eff_overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    rows, cols = len(ys), len(xs)

    scale, sw, sh, ink_ii, edge_ii, _ = _build_lowres_activity_maps(image, max_dim=1000)
    inset_x = int(round(tw * eff_overlap * 0.45))
    inset_y = int(round(th * eff_overlap * 0.45))

    raw_entries = []
    core_inks: List[float] = []
    core_edges: List[float] = []

    for r, y0 in enumerate(ys):
        y1 = min(img_h, y0 + th)
        cy0 = 0 if r == 0 else min(y1 - 1, y0 + inset_y)
        cy1 = img_h if r == rows - 1 else max(cy0 + 1, y1 - inset_y)
        sy0 = int(round(cy0 * scale))
        sy1 = max(sy0 + 1, int(round(cy1 * scale)))
        for c, x0 in enumerate(xs):
            x1 = min(img_w, x0 + tw)
            cx0 = 0 if c == 0 else min(x1 - 1, x0 + inset_x)
            cx1 = img_w if c == cols - 1 else max(cx0 + 1, x1 - inset_x)
            sx0 = int(round(cx0 * scale))
            sx1 = max(sx0 + 1, int(round(cx1 * scale)))
            ink_d = _rect_mean_from_integral(ink_ii, sx0, sy0, sx1, sy1)
            edge_d = _rect_mean_from_integral(edge_ii, sx0, sy0, sx1, sy1)
            core_inks.append(ink_d)
            core_edges.append(edge_d)
            raw_entries.append((r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d))

    p90_ink = float(np.percentile(core_inks, 90)) if core_inks else 0.0
    p90_edge = float(np.percentile(core_edges, 90)) if core_edges else 0.0
    ink_gate = max(0.0025, min(0.030, 0.09 * p90_ink))
    edge_gate = max(0.0035, min(0.032, 0.10 * p90_edge))

    windows: List[TileWindow] = []
    active_count = 0
    skipped_count = 0
    for r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d in raw_entries:
        is_active = True if not skip_empty else bool(ink_d >= ink_gate and edge_d >= edge_gate)
        if is_active:
            active_count += 1
        else:
            skipped_count += 1
        windows.append(
            TileWindow(
                tile_id=f"r{r:02d}_c{c:02d}",
                row=r,
                col=c,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                core_x0=cx0,
                core_y0=cy0,
                core_x1=cx1,
                core_y1=cy1,
                ink_density=round(float(ink_d), 6),
                edge_density=round(float(edge_d), 6),
                active=is_active,
            )
        )

    return LargeSheetTilePlan(
        img_width=img_w,
        img_height=img_h,
        estimated_symbol_px=round(tile_size / 18.0, 2),
        tile_size=int(tile_size),
        overlap=eff_overlap,
        rows=rows,
        cols=cols,
        windows=windows,
        active_count=active_count,
        skipped_count=skipped_count,
    )


# ---------------------------------------------------------------------------
# Phase 1: Full-Sheet IC / Op-Amp Catalog
# ---------------------------------------------------------------------------

def _merge_ic_candidates(
    raw_cands: List[Dict[str, Any]],
    img_w: int,
    img_h: int,
) -> List[Dict[str, Any]]:
    """
    Merge overlapping / co-linear fragment IC & op-amp detections across Pass A + Pass B.
    Uses union for adjacent/fragmented DIP IC boxes and confidence-weighted fusion for
    high-IoU duplicates.
    """
    if not raw_cands:
        return []

    items = [dict(c) for c in raw_cands]
    changed = True
    while changed:
        changed = False
        items.sort(key=lambda d: (-float(d["confidence"]), -_rect_area(tuple(d["xyxy"]))))
        merged: List[Dict[str, Any]] = []
        used = [False] * len(items)
        for i in range(len(items)):
            if used[i]:
                continue
            used[i] = True
            cur = dict(items[i])
            ax0, ay0, ax1, ay1 = cur["xyxy"]
            atype = cur["comp_type"]
            for j in range(i + 1, len(items)):
                if used[j]:
                    continue
                other = items[j]
                bx0, by0, bx1, by1 = other["xyxy"]
                btype = other["comp_type"]
                iou = _rect_iou((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1))
                inter = _rect_inter_area((ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1))
                min_a = max(1.0, min(_rect_area((ax0, ay0, ax1, ay1)), _rect_area((bx0, by0, bx1, by1))))
                contain = inter / min_a

                should_merge = False
                use_union = False
                if atype == btype:
                    if iou >= 0.45:
                        should_merge = True
                        use_union = False
                    elif iou >= 0.14 or contain >= 0.55:
                        should_merge = True
                        use_union = True
                    elif atype == "ic":
                        # Check co-linear adjacent DIP IC fragments split across a tile seam
                        aw, ah = ax1 - ax0, ay1 - ay0
                        bw, bh = bx1 - bx0, by1 - by0
                        v_ov = max(0.0, min(ay1, by1) - max(ay0, by0))
                        h_ov = max(0.0, min(ax1, bx1) - max(ax0, bx0))
                        h_gap = max(0.0, max(ax0, bx0) - min(ax1, bx1))
                        v_gap = max(0.0, max(ay0, by0) - min(ay1, by1))
                        if (
                            v_ov >= 0.65 * min(ah, bh)
                            and max(ah, bh) / max(1.0, min(ah, bh)) <= 1.45
                            and h_gap <= 36.0
                        ):
                            should_merge = True
                            use_union = True
                        elif (
                            h_ov >= 0.65 * min(aw, bw)
                            and max(aw, bw) / max(1.0, min(aw, bw)) <= 1.45
                            and v_gap <= 36.0
                        ):
                            should_merge = True
                            use_union = True
                else:
                    # Cross-class ic vs opamp with high overlap: keep higher confidence
                    if iou >= 0.50 or contain >= 0.70:
                        should_merge = True
                        use_union = False

                if should_merge:
                    used[j] = True
                    changed = True
                    if use_union:
                        ax0 = min(ax0, bx0)
                        ay0 = min(ay0, by0)
                        ax1 = max(ax1, bx1)
                        ay1 = max(ay1, by1)
                    else:
                        wa = float(cur["confidence"])
                        wb = float(other["confidence"])
                        ws = max(1e-6, wa + wb)
                        if atype == btype:
                            ax0 = int(round((wa * ax0 + wb * bx0) / ws))
                            ay0 = int(round((wa * ay0 + wb * by0) / ws))
                            ax1 = int(round((wa * ax1 + wb * bx1) / ws))
                            ay1 = int(round((wa * ay1 + wb * by1) / ws))
                    cur["xyxy"] = [
                        max(0, int(ax0)),
                        max(0, int(ay0)),
                        min(img_w, int(ax1)),
                        min(img_h, int(ay1)),
                    ]
                    cur["confidence"] = max(float(cur["confidence"]), float(other["confidence"]))
                    cur["sources"] = sorted(set(cur.get("sources", []) + other.get("sources", [])))
            merged.append(cur)
        items = merged

    return items


def _refine_ic_catalog_on_sheet(
    work_bgr: np.ndarray,
    merged_cands: List[Dict[str, Any]],
    all_other_dets: List[Tuple[float, float, float, float, str, float]],
    non_circuit_blocks: Sequence[Tuple[int, int, int, int]],
    spec: ScanSpec,
    native_w: int,
    native_h: int,
) -> List[Dict[str, Any]]:
    """
    Validate & snap each full-sheet IC/op-amp candidate onto its exact ink frame /
    circled pin badges using `ic_pin_extractor`, filtering out false-positive wire loops.
    """
    img_h, img_w = work_bgr.shape[:2]
    opts = CVOptions()
    refined: List[Dict[str, Any]] = []

    def _count_enclosed_others(xyxy: Tuple[int, int, int, int]) -> int:
        x0, y0, x1, y1 = xyxy
        cnt = 0
        for ox0, oy0, ox1, oy1, otype, oconf in all_other_dets:
            if otype in ("ic", "opamp", "gnd", "ext_port") or oconf < 0.30:
                continue
            ocx = 0.5 * (ox0 + ox1)
            ocy = 0.5 * (oy0 + oy1)
            if (x0 + 8) <= ocx <= (x1 - 8) and (y0 + 8) <= ocy <= (y1 - 8):
                cnt += 1
        return cnt

    for cand in merged_cands:
        x0, y0, x1, y1 = [int(v) for v in cand["xyxy"]]
        w, h = x1 - x0, y1 - y0
        conf = float(cand["confidence"])
        ctype = str(cand["comp_type"])

        if w < 28 or h < 28 or max(w, h) < 42:
            continue
        aspect = max(w, h) / max(1.0, float(min(w, h)))
        if aspect > 11.0:
            continue
        # Reject absurdly giant sheet-wide border rectangles
        if w > 0.35 * img_w or h > 0.35 * img_h:
            continue

        # Skip candidates sitting squarely inside non-circuit legend/title blocks unless very high conf
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        in_legend = any(
            bx0 <= cx <= bx1 and by0 <= cy <= by1
            for bx0, by0, bx1, by1 in non_circuit_blocks
        )
        if in_legend and conf < 0.72:
            continue

        if ctype == "ic" and _count_enclosed_others((x0, y0, x1, y1)) >= 2:
            continue

        # Local crop for exact ink-frame / triangle / circled-badge snapping
        pad = 220
        cx0 = max(0, x0 - pad)
        cy0 = max(0, y0 - pad)
        cx1 = min(img_w, x1 + pad)
        cy1 = min(img_h, y1 + pad)
        crop_bgr = work_bgr[cy0:cy1, cx0:cx1]
        crop_gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        crop_bin = _binarize_tile_fast(crop_gray, opts)
        clean_bin = _strip_chromatic_red_pink(crop_bin, crop_bgr)

        local_bbox = (x0 - cx0, y0 - cy0, w, h)
        final_type = ctype
        final_xyxy = (x0, y0, x1, y1)
        frame_verified = False
        badge_count = 0

        if ctype == "ic":
            snapped = snap_ic_bbox_to_frame(clean_bin, local_bbox)
            sx, sy, sw, sh = snapped
            snap_global = (cx0 + sx, cy0 + sy, cx0 + sx + sw, cy0 + sy + sh)

            # Check enclosed discrete components after snapping
            if _count_enclosed_others(snap_global) >= 2:
                continue

            # Guard against snapping exploding wildly away from YOLO box (> 2.6x)
            snap_ok = (
                sw >= 24
                and sh >= 24
                and sw <= max(w * 2.6, w + 320)
                and sh <= max(h * 2.6, h + 320)
                and max(sw, sh) / max(1.0, float(min(sw, sh))) <= 10.5
            )
            eff_local = snapped if snap_ok else local_bbox
            eff_global = snap_global if snap_ok else (x0, y0, x1, y1)

            valid_rect = has_valid_ic_frame(clean_bin, eff_local)
            # Legacy circled-badge heuristic was retired in favor of NN `ic_pin` + slice padding.
            badges: List[Dict[str, Any]] = []
            badge_count = 0

            if valid_rect or badge_count >= 4:
                frame_verified = True
                gx0, gy0, gx1, gy1 = eff_global
                if badge_count >= 4:
                    # Expand slightly to enclose outer rims of perimeter circled pin badges!
                    for bd in badges:
                        bx_b = float(bd.get("x", 0.0)) + cx0
                        by_b = float(bd.get("y", 0.0)) + cy0
                        br = float(bd.get("badge_radius", bd.get("r", 16.0))) + 4.0
                        gx0 = min(gx0, int(math.floor(bx_b - br)))
                        gy0 = min(gy0, int(math.floor(by_b - br)))
                        gx1 = max(gx1, int(math.ceil(bx_b + br)))
                        gy1 = max(gy1, int(math.ceil(by_b + br)))
                final_xyxy = (
                    max(0, gx0),
                    max(0, gy0),
                    min(img_w, gx1),
                    min(img_h, gy1),
                )
            else:
                # Check if YOLO 'ic' box is actually a triangular op-amp
                is_tri, apex_dir, tri_box = has_valid_opamp_triangle(clean_bin, local_bbox)
                if is_tri:
                    tx, ty, tw_t, th_t = tri_box
                    # Rect-wall guard (same as layers.py: prevent hatched DIP ICs turning into opamp)
                    rect_wall = False
                    if tw_t >= 32 and th_t >= 32:
                        if apex_dir in ("U", "D"):
                            lc = float((clean_bin[ty : ty + th_t, max(0, tx - 5) : tx + 6] > 0).any(axis=1).mean())
                            rc = float((clean_bin[ty : ty + th_t, max(0, tx + tw_t - 6) : tx + tw_t + 5] > 0).any(axis=1).mean())
                            rect_wall = max(lc, rc) >= 0.55
                        elif apex_dir in ("L", "R"):
                            tc = float((clean_bin[max(0, ty - 5) : ty + 6, tx : tx + tw_t] > 0).any(axis=0).mean())
                            bc = float((clean_bin[max(0, ty + th_t - 6) : ty + th_t + 5, tx : tx + tw_t] > 0).any(axis=0).mean())
                            rect_wall = max(tc, bc) >= 0.55
                    if not rect_wall:
                        final_type = "opamp"
                        frame_verified = True
                        final_xyxy = (
                            max(0, cx0 + tx),
                            max(0, cy0 + ty),
                            min(img_w, cx0 + tx + tw_t),
                            min(img_h, cy0 + ty + th_t),
                        )
                    else:
                        if conf < 0.38:
                            continue
                        final_xyxy = eff_global
                else:
                    # Keep medium-to-high conf unverified ICs conservatively so we never split them!
                    if conf < 0.38:
                        continue
                    final_xyxy = eff_global
        else:
            # opamp
            if conf < 0.28:
                continue
            is_tri, _, tri_box = has_valid_opamp_triangle(clean_bin, local_bbox)
            if is_tri:
                tx, ty, tw_t, th_t = tri_box
                frame_verified = True
                final_xyxy = (
                    max(0, cx0 + tx),
                    max(0, cy0 + ty),
                    min(img_w, cx0 + tx + tw_t),
                    min(img_h, cy0 + ty + th_t),
                )
            # Legacy circled-badge heuristic retired; keep op-amp bounds + slice margin.

        fw = final_xyxy[2] - final_xyxy[0]
        fh = final_xyxy[3] - final_xyxy[1]
        if fw < 24 or fh < 24:
            continue

        refined.append(
            {
                "comp_type": final_type,
                "xyxy": list(final_xyxy),
                "confidence": round(conf, 4),
                "frame_verified": frame_verified,
                "badge_count": badge_count,
                "sources": cand.get("sources", []),
            }
        )

    # One final deduplication pass after snapping
    refined = _merge_ic_candidates(refined, img_w, img_h)

    # Format final catalog entries
    out_entries: List[Dict[str, Any]] = []
    refined.sort(key=lambda d: (d["xyxy"][1], d["xyxy"][0]))
    for idx, item in enumerate(refined):
        wx0, wy0, wx1, wy1 = [int(v) for v in item["xyxy"]]
        ww, wh = wx1 - wx0, wy1 - wy0
        nx0, ny0, nx1, ny1 = _work_to_native_xyxy((wx0, wy0, wx1, wy1), spec.work_scale, native_w, native_h)
        out_entries.append(
            {
                "ic_id": f"{spec.schematic_id}_{item['comp_type']}_{idx:02d}",
                "schematic_id": spec.schematic_id,
                "brand": spec.brand,
                "comp_type": item["comp_type"],
                "work_xyxy": [wx0, wy0, wx1, wy1],
                "work_bbox": [wx0, wy0, ww, wh],
                "native_xyxy": [nx0, ny0, nx1, ny1],
                "native_bbox": [nx0, ny0, nx1 - nx0, ny1 - ny0],
                "required_margin_px": _required_ic_margin(ww, wh),
                "confidence": round(float(item["confidence"]), 4),
                "frame_verified": bool(item.get("frame_verified", False)),
                "badge_count": int(item.get("badge_count", 0)),
                "sources": item.get("sources", []),
            }
        )
    return out_entries


def run_phase_catalog(out_dir: Path, force: bool = False) -> Dict[str, Any]:
    """
    Phase 1: Full-sheet 2-scale overlapping YOLOv11n-pose pass on ALL 14 scans to
    build `sheet_ic_catalog.json` + per-sheet cached detections for Phase 2 slicing.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "_sheet_pass_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = out_dir / "sheet_ic_catalog.json"

    detector = get_detector()
    if detector is None or not detector.is_available:
        raise RuntimeError("YOLOv11n-pose ONNX detector is unavailable!")

    catalog_sheets: Dict[str, Any] = {}
    total_ics = 0
    total_opamps = 0
    t_all = time.perf_counter()

    for spec in ALL_14_SCANS:
        sheet_cache = cache_dir / f"{spec.schematic_id}.json"
        if sheet_cache.is_file() and not force:
            cached = json.loads(sheet_cache.read_text())
            catalog_sheets[spec.schematic_id] = {
                k: v for k, v in cached.items() if k != "pass_a_detections"
            }
            n_ic = sum(1 for x in cached["ics"] if x["comp_type"] == "ic")
            n_op = sum(1 for x in cached["ics"] if x["comp_type"] == "opamp")
            total_ics += n_ic
            total_opamps += n_op
            print(
                f"[catalog] {spec.schematic_id:16s} (cached) -> {n_ic:2d} ICs, {n_op:2d} opamps, "
                f"{len(cached['pass_a_detections'])} total dets",
                flush=True,
            )
            continue

        t0 = time.perf_counter()
        work_bgr, native_w, native_h, rot_ccw = _load_upright_and_work_image(spec)
        work_h, work_w = work_bgr.shape[:2]

        # Pass A: Standard 33%-overlapping full-sheet detection
        plan_a = _build_grid_plan(work_bgr, spec.base_tile_size, TARGET_OVERLAP, skip_empty=True)
        res_a, _ = detect_large_schematic_tiled(
            work_bgr,
            detector,
            plan=plan_a,
            conf_threshold=0.22,
            batch_size=8,
        )
        non_circuit_blocks = detect_non_circuit_blocks(plan_a, res_a)

        # Pass B: Macro-scale IC rescue pass (1.65x tile size, 45% overlap) for giant DIP ICs
        macro_tile = min(2304, int(round((spec.base_tile_size * 1.65) / 16.0)) * 16)
        plan_b = _build_grid_plan(work_bgr, macro_tile, 0.45, skip_empty=True)
        res_b, _ = detect_large_schematic_tiled(
            work_bgr,
            detector,
            plan=plan_b,
            conf_threshold=0.24,
            batch_size=8,
        )

        raw_ic_cands: List[Dict[str, Any]] = []
        all_other_dets: List[Tuple[float, float, float, float, str, float]] = []
        compact_dets: List[List[Any]] = []

        for det in res_a.detections:
            bx, by, bw, bh = det.bbox
            compact_dets.append([bx, by, bx + bw, by + bh, int(det.class_id), round(float(det.confidence), 3)])
            if det.comp_type in ("ic", "opamp"):
                raw_ic_cands.append(
                    {
                        "comp_type": det.comp_type,
                        "xyxy": [bx, by, bx + bw, by + bh],
                        "confidence": float(det.confidence),
                        "sources": ["pass_a"],
                    }
                )
            else:
                all_other_dets.append((float(bx), float(by), float(bx + bw), float(by + bh), det.comp_type, float(det.confidence)))

        for det in res_b.detections:
            if det.comp_type in ("ic", "opamp"):
                bx, by, bw, bh = det.bbox
                raw_ic_cands.append(
                    {
                        "comp_type": det.comp_type,
                        "xyxy": [bx, by, bx + bw, by + bh],
                        "confidence": float(det.confidence),
                        "sources": ["pass_b_macro"],
                    }
                )

        merged_cands = _merge_ic_candidates(raw_ic_cands, work_w, work_h)
        ic_entries = _refine_ic_catalog_on_sheet(
            work_bgr,
            merged_cands,
            all_other_dets,
            non_circuit_blocks,
            spec,
            native_w,
            native_h,
        )

        # Save active grid windows (x0, y0, x1, y1, row, col, ink_density, edge_density)
        active_grid = [
            {
                "row": w.row,
                "col": w.col,
                "xyxy": [w.x0, w.y0, w.x1, w.y1],
                "ink_density": w.ink_density,
                "edge_density": w.edge_density,
            }
            for w in plan_a.active_windows
        ]

        sheet_record = {
            "schematic_id": spec.schematic_id,
            "brand": spec.brand,
            "model_name": spec.model_name,
            "source_schematic": spec.rel_path,
            "rotate_ccw": rot_ccw,
            "native_size": [native_w, native_h],
            "work_size": [work_w, work_h],
            "work_scale": spec.work_scale,
            "base_tile_size": spec.base_tile_size,
            "max_tile_size": spec.max_tile_size,
            "stride_px": int(round(spec.base_tile_size * (1.0 - TARGET_OVERLAP))),
            "non_circuit_blocks": [list(r) for r in non_circuit_blocks],
            "active_grid_windows": active_grid,
            "ics": ic_entries,
            "pass_a_detections": compact_dets,
        }
        sheet_cache.write_text(json.dumps(sheet_record))

        catalog_sheets[spec.schematic_id] = {
            k: v for k, v in sheet_record.items() if k != "pass_a_detections"
        }
        n_ic = sum(1 for x in ic_entries if x["comp_type"] == "ic")
        n_op = sum(1 for x in ic_entries if x["comp_type"] == "opamp")
        total_ics += n_ic
        total_opamps += n_op

        dt = time.perf_counter() - t0
        print(
            f"[catalog] {spec.schematic_id:16s} ({work_w}x{work_h}, grid={len(active_grid):3d}, "
            f"macro={plan_b.active_count:2d}) -> {n_ic:2d} ICs, {n_op:2d} opamps, "
            f"{len(compact_dets):4d} dets [{dt:.1f}s]",
            flush=True,
        )

        del work_bgr
        gc.collect()

    catalog = {
        "version": "1.0.0",
        "total_schematics": len(ALL_14_SCANS),
        "total_ics": total_ics,
        "total_opamps": total_opamps,
        "total_ic_and_opamp": total_ics + total_opamps,
        "sheets": catalog_sheets,
    }
    catalog_path.write_text(json.dumps(catalog, indent=2))
    print(
        f"[catalog] Saved {catalog_path} — {total_ics} ICs + {total_opamps} op-amps "
        f"= {total_ics + total_opamps} total across {len(ALL_14_SCANS)} scans "
        f"({time.perf_counter() - t_all:.1f}s)",
        flush=True,
    )
    return catalog


# ---------------------------------------------------------------------------
# Phase 2: Fixed-Point Full-IC-Safe, Zero-Golden-Leakage Tile Window Solver
# ---------------------------------------------------------------------------

def _trim_away_from_rect(
    r: Tuple[int, int, int, int],
    avoid: Tuple[int, int, int, int],
    min_w: int,
    min_h: int,
    must_keep: Sequence[Tuple[int, int, int, int]] = (),
) -> Optional[Tuple[int, int, int, int]]:
    """
    Shrink rectangle `r` along the single edge with smallest area loss so it becomes
    strictly disjoint from `avoid` while remaining >= (min_w, min_h) and keeping
    every rectangle in `must_keep` fully enclosed.
    """
    x0, y0, x1, y1 = r
    ax0, ay0, ax1, ay1 = avoid
    if not _rect_intersects(r, avoid):
        return r

    candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []
    # Cut right side to ax0
    if ax0 > x0 and (ax0 - x0) >= min_w:
        cand = (x0, y0, ax0, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(x1 - ax0) * (y1 - y0), cand))
    # Cut left side to ax1
    if ax1 < x1 and (x1 - ax1) >= min_w:
        cand = (ax1, y0, x1, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(ax1 - x0) * (y1 - y0), cand))
    # Cut bottom side to ay0
    if ay0 > y0 and (ay0 - y0) >= min_h:
        cand = (x0, y0, x1, ay0)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(y1 - ay0) * (x1 - x0), cand))
    # Cut top side to ay1
    if ay1 < y1 and (y1 - ay1) >= min_h:
        cand = (x0, ay1, x1, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(ay1 - y0) * (x1 - x0), cand))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


def _include_req_minimal(
    r: Tuple[int, int, int, int],
    req: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    must_keep: Sequence[Tuple[int, int, int, int]],
) -> Tuple[int, int, int, int]:
    """
    Shift `r` first (preserving dimensions as much as possible without dropping
    any box in `must_keep`), then expand only as much as needed to enclose `req`.
    """
    x0, y0, x1, y1 = r
    rw, rh = x1 - x0, y1 - y0
    rx0, ry0, rx1, ry1 = req

    # Compute union of everything we MUST keep enclosed
    ux0, uy0, ux1, uy1 = rx0, ry0, rx1, ry1
    for mk in must_keep:
        ux0 = min(ux0, mk[0])
        uy0 = min(uy0, mk[1])
        ux1 = max(ux1, mk[2])
        uy1 = max(uy1, mk[3])

    # X axis: shift first if union fits inside current width rw
    if (ux1 - ux0) <= rw:
        nx0, nx1 = x0, x1
        if ux0 < nx0:
            shift = nx0 - ux0
            nx0 -= shift
            nx1 -= shift
        elif ux1 > nx1:
            shift = ux1 - nx1
            nx0 += shift
            nx1 += shift
        if nx0 < 0:
            nx1 = min(img_w, nx1 - nx0)
            nx0 = 0
        if nx1 > img_w:
            nx0 = max(0, nx0 - (nx1 - img_w))
            nx1 = img_w
        # Final safety clamp to ensure union fits
        nx0 = min(nx0, ux0)
        nx1 = max(nx1, ux1)
    else:
        nx0 = min(x0, ux0)
        nx1 = max(x1, ux1)

    # Y axis: shift first if union fits inside current height rh
    if (uy1 - uy0) <= rh:
        ny0, ny1 = y0, y1
        if uy0 < ny0:
            shift = ny0 - uy0
            ny0 -= shift
            ny1 -= shift
        elif uy1 > ny1:
            shift = uy1 - ny1
            ny0 += shift
            ny1 += shift
        if ny0 < 0:
            ny1 = min(img_h, ny1 - ny0)
            ny0 = 0
        if ny1 > img_h:
            ny0 = max(0, ny0 - (ny1 - img_h))
            ny1 = img_h
        ny0 = min(ny0, uy0)
        ny1 = max(ny1, uy1)
    else:
        ny0 = min(y0, uy0)
        ny1 = max(y1, uy1)

    return (max(0, int(nx0)), max(0, int(ny0)), min(img_w, int(nx1)), min(img_h, int(ny1)))


def resolve_ic_and_golden_safe_window(
    init_rect: Tuple[int, int, int, int],
    ics: Sequence[Dict[str, Any]],
    golden_work_rects: Sequence[Tuple[int, int, int, int]],
    golden_native_rects: Sequence[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    native_w: int,
    native_h: int,
    work_scale: float,
    base_tile_size: int,
    max_tile_size: int,
    *,
    force_include_ic_ids: Optional[set] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], List[str]]]:
    """
    Fixed-point solver transforming candidate window `init_rect` into a provably
    ZERO-SPLIT-IC, ZERO-GOLDEN-LEAKAGE tile window, or None if impossible.

    Returns `(final_work_xyxy, included_ic_ids)` or `None`.
    """
    min_dim = max(680, int(round(base_tile_size * 0.65)))
    ic_data = []
    for ic in ics:
        xyxy = tuple(int(v) for v in ic["work_xyxy"])
        req = _required_ic_box(xyxy, img_w, img_h)
        excl = _ic_excl_box(xyxy, img_w, img_h, IC_EXCL_PAD_PX)
        ic_data.append((ic["ic_id"], xyxy, req, excl))

    force_ids = force_include_ic_ids or set()
    cur = (
        max(0, int(init_rect[0])),
        max(0, int(init_rect[1])),
        min(img_w, int(init_rect[2])),
        min(img_h, int(init_rect[3])),
    )

    locked_reqs: List[Tuple[int, int, int, int]] = [
        req for ic_id, _, req, _ in ic_data if ic_id in force_ids
    ]

    for _ in range(18):
        # 1. Clear golden exclusions first
        for gr in golden_work_rects:
            if _rect_intersects(cur, gr):
                trimmed = _trim_away_from_rect(cur, gr, min_dim, min_dim, must_keep=locked_reqs)
                if trimmed is None:
                    return None
                cur = trimmed

        # 2. Identify already-satisfied ICs and violating ICs
        satisfied_reqs: List[Tuple[int, int, int, int]] = list(locked_reqs)
        violators = []
        for ic_id, xyxy, req, excl in ic_data:
            if _rect_contains(cur, req):
                satisfied_reqs.append(req)
            elif _rect_intersects(cur, excl) or ic_id in force_ids:
                ov_frac = _rect_inter_area(cur, xyxy) / max(1.0, _rect_area(xyxy))
                violators.append((ov_frac, ic_id, xyxy, req, excl))

        if not violators:
            break

        # Resolve highest-overlap / forced violator first
        violators.sort(key=lambda t: (t[1] in force_ids, t[0]), reverse=True)
        ov_frac, ic_id, xyxy, req, excl = violators[0]

        # Dynamic size cap: always allow at least req's own span + 64px if a single giant IC exceeds max_tile_size
        eff_max = max(max_tile_size, (req[2] - req[0]) + 64, (req[3] - req[1]) + 64)
        cand_inc = _include_req_minimal(cur, req, img_w, img_h, satisfied_reqs)
        inc_hits_golden = any(_rect_intersects(cand_inc, gr) for gr in golden_work_rects)
        inc_size_ok = (cand_inc[2] - cand_inc[0]) <= eff_max and (cand_inc[3] - cand_inc[1]) <= eff_max

        prefer_include = (ic_id in force_ids) or (ov_frac >= 0.25)

        if prefer_include and inc_size_ok and not inc_hits_golden:
            cur = cand_inc
            locked_reqs.append(req)
        elif not prefer_include:
            # Try clean exclusion first if IC barely clips our border
            trimmed = _trim_away_from_rect(cur, excl, min_dim, min_dim, must_keep=satisfied_reqs)
            if trimmed is not None:
                cur = trimmed
            elif inc_size_ok and not inc_hits_golden:
                cur = cand_inc
                locked_reqs.append(req)
            else:
                return None
        else:
            # Wanted to include, but hit golden or size cap -> fallback to clean exclusion unless forced
            if ic_id in force_ids:
                return None
            trimmed = _trim_away_from_rect(cur, excl, min_dim, min_dim, must_keep=satisfied_reqs)
            if trimmed is not None:
                cur = trimmed
            else:
                return None
    else:
        # Did not converge within 18 iterations
        return None

    # Final hard invariant checks (zero split ICs, zero golden overlap in work & native coords!)
    if (cur[2] - cur[0]) < min_dim or (cur[3] - cur[1]) < min_dim:
        return None

    for gr in golden_work_rects:
        if _rect_intersects(cur, gr):
            return None

    nat_xyxy = _work_to_native_xyxy(cur, work_scale, native_w, native_h)
    for gnr in golden_native_rects:
        if _rect_intersects(nat_xyxy, gnr):
            return None

    included_ids: List[str] = []
    for ic_id, xyxy, req, excl in ic_data:
        if _rect_contains(cur, req):
            included_ids.append(ic_id)
        elif _rect_intersects(cur, excl):
            return None

    return cur, included_ids


def _ic_min_margin_in_tile(
    tile_xyxy: Tuple[int, int, int, int],
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[int, bool]:
    """
    Return `(min_effective_margin_px, meets_requirement)` for an included IC inside a tile.
    Sides where the IC is within `req_margin` of the physical scan edge `0/W/H` are
    considered satisfied when the tile reaches the scan edge.
    """
    tx0, ty0, tx1, ty1 = tile_xyxy
    ix0, iy0, ix1, iy1 = ic_xyxy
    req_m = _required_ic_margin(ix1 - ix0, iy1 - iy0)

    margins = []
    ok = True
    # Left
    ml = ix0 - tx0
    if ix0 < req_m:
        ok = ok and (tx0 == 0)
    else:
        margins.append(ml)
        ok = ok and (ml >= req_m)
    # Right
    mr = tx1 - ix1
    if (img_w - ix1) < req_m:
        ok = ok and (tx1 == img_w)
    else:
        margins.append(mr)
        ok = ok and (mr >= req_m)
    # Top
    mt = iy0 - ty0
    if iy0 < req_m:
        ok = ok and (ty0 == 0)
    else:
        margins.append(mt)
        ok = ok and (mt >= req_m)
    # Bottom
    mb = ty1 - iy1
    if (img_h - iy1) < req_m:
        ok = ok and (ty1 == img_h)
    else:
        margins.append(mb)
        ok = ok and (mb >= req_m)

    min_m = min(margins) if margins else min(ml, mr, mt, mb)
    return int(min_m), bool(ok)


def run_phase_slice(out_dir: Path, force: bool = False) -> Dict[str, Any]:
    """
    Phase 2: Solve 33%-overlapping IC-safe & Golden-safe windows across all 14 scans,
    select EXACTLY 1,000 diverse tiles with spatially disjoint train (~900) / val (~100)
    splits, and write crisp PNGs to `training/sources/tiles/images/`.
    """
    cache_dir = out_dir / "_sheet_pass_cache"
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "tile_plan.json"

    golden = load_golden_exclusions()
    excl_by_schem: Dict[str, List[Tuple[int, int, int, int]]] = golden["exclusion_rects_by_schematic"]
    excl_shas: set = set(golden["excluded_image_sha256s"])

    # Known crystal-rich priority regions in upright native coordinates (boosted for val/train coverage)
    # Toshiba SA-725 Z101 10.7MM (~4380..5880, 1260..2640) & T103 (~4120..5740, 3855..5215)
    crystal_hint_native_rects: Dict[str, List[Tuple[int, int, int, int]]] = {
        "toshiba_sa725": [
            (4600, 1650, 5150, 2150),  # Z101 10.7MM 3-pin ceramic filter
            (4800, 4200, 5150, 4550),  # T103 2-pin crystal
        ],
        "pioneer_sx626": [
            (8900, 4000, 10800, 5400),  # ceramic filters near Q4 HA1201
        ],
        "yamaha_cr1020": [
            (7800, 3600, 9600, 5000),   # tuner IF ceramic filters near IC101/IC102
        ],
    }

    candidates_by_sheet: Dict[str, List[Dict[str, Any]]] = {}
    sheet_meta: Dict[str, Dict[str, Any]] = {}

    for spec in ALL_14_SCANS:
        sc_path = cache_dir / f"{spec.schematic_id}.json"
        if not sc_path.is_file():
            raise FileNotFoundError(f"Missing Phase-1 cache {sc_path}; run --phase catalog first.")
        sc = json.loads(sc_path.read_text())
        work_w, work_h = int(sc["work_size"][0]), int(sc["work_size"][1])
        native_w, native_h = int(sc["native_size"][0]), int(sc["native_size"][1])
        ics = sc["ics"]
        ic_by_id = {ic["ic_id"]: ic for ic in ics}
        dets = sc["pass_a_detections"]
        non_circuit = [tuple(int(v) for v in r) for r in sc["non_circuit_blocks"]]

        # Golden exclusions for this schematic (exact native xyxy + padded working xyxy)
        raw_g = excl_by_schem.get(spec.rel_path, [])
        golden_native_rects = [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in raw_g]
        golden_work_rects = [
            (
                max(0, int(math.floor(gx0 * spec.work_scale)) - GOLDEN_SAFETY_PAD_PX),
                max(0, int(math.floor(gy0 * spec.work_scale)) - GOLDEN_SAFETY_PAD_PX),
                min(work_w, int(math.ceil(gx1 * spec.work_scale)) + GOLDEN_SAFETY_PAD_PX),
                min(work_h, int(math.ceil(gy1 * spec.work_scale)) + GOLDEN_SAFETY_PAD_PX),
            )
            for gx0, gy0, gx1, gy1 in golden_native_rects
        ]

        sheet_meta[spec.schematic_id] = {
            "schematic_id": spec.schematic_id,
            "brand": spec.brand,
            "model_name": spec.model_name,
            "source_schematic": spec.rel_path,
            "rotate_ccw": int(sc["rotate_ccw"]),
            "native_size": [native_w, native_h],
            "work_size": [work_w, work_h],
            "work_scale": spec.work_scale,
            "base_tile_size": spec.slice_tile_size,
            "native_equiv_tile_size": int(round(spec.slice_tile_size / spec.work_scale)),
            "stride_px": int(round(spec.slice_tile_size * (1.0 - TARGET_OVERLAP))),
            "catalog_ic_count": sum(1 for x in ics if x["comp_type"] == "ic"),
            "catalog_opamp_count": sum(1 for x in ics if x["comp_type"] == "opamp"),
        }

        solved_windows: List[Dict[str, Any]] = []
        covered_ic_ids: set = set()

        def _score_window(
            w_xyxy: Tuple[int, int, int, int],
            inc_ids: List[str],
            row: int,
            col: int,
            origin: str,
        ) -> Optional[Dict[str, Any]]:
            wx0, wy0, wx1, wy1 = w_xyxy
            cls_counts: Counter[str] = Counter()
            comp_total = 0
            for dx0, dy0, dx1, dy1, cid, conf in dets:
                if conf < 0.24:
                    continue
                dcx = 0.5 * (dx0 + dx1)
                dcy = 0.5 * (dy0 + dy1)
                if wx0 <= dcx <= wx1 and wy0 <= dcy <= wy1:
                    cname = ID_TO_CLASS.get(int(cid), str(cid))
                    cls_counts[cname] += 1
                    if cname not in ("gnd", "ext_port", "cap_plus", "junction", "crossing"):
                        comp_total += 1

            n_ic = sum(1 for iid in inc_ids if ic_by_id[iid]["comp_type"] == "ic")
            n_op = sum(1 for iid in inc_ids if ic_by_id[iid]["comp_type"] == "opamp")

            # Skip title blocks / blank / legend tiles (no components & no ICs)
            if comp_total < 3 and n_ic == 0 and n_op == 0:
                return None

            # Reject if >70% of tile area falls inside a detected non-circuit legend block and has < 5 components
            tile_area = max(1.0, _rect_area(w_xyxy))
            nc_area = sum(_rect_inter_area(w_xyxy, ncb) for ncb in non_circuit)
            if (nc_area / tile_area) >= 0.65 and comp_total < 6 and n_ic == 0 and n_op == 0:
                return None

            nat_xyxy = _work_to_native_xyxy(w_xyxy, spec.work_scale, native_w, native_h)
            hints = crystal_hint_native_rects.get(spec.schematic_id, [])
            has_crystal_hint = any(_rect_contains(nat_xyxy, h) or (_rect_inter_area(nat_xyxy, h) / max(1.0, _rect_area(h)) >= 0.75) for h in hints)

            min_m_list = [
                _ic_min_margin_in_tile(w_xyxy, tuple(ic_by_id[iid]["work_xyxy"]), work_w, work_h)[0]
                for iid in inc_ids
            ]
            min_ic_margin = min(min_m_list) if min_m_list else None

            trans_cnt = sum(cls_counts[k] for k in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"))
            rare_cnt = sum(cls_counts[k] for k in ("diode", "zener", "transformer", "ind", "varres", "varcap"))
            richness = (
                120.0 * n_ic
                + 90.0 * n_op
                + (85.0 if has_crystal_hint else 0.0)
                + 3.5 * rare_cnt
                + 2.5 * trans_cnt
                + 1.0 * min(comp_total, 45)
            )
            return {
                "schematic_id": spec.schematic_id,
                "brand": spec.brand,
                "row": row,
                "col": col,
                "origin": origin,
                "work_xyxy": list(w_xyxy),
                "work_bbox": [wx0, wy0, wx1 - wx0, wy1 - wy0],
                "native_xyxy": list(nat_xyxy),
                "native_bbox": [nat_xyxy[0], nat_xyxy[1], nat_xyxy[2] - nat_xyxy[0], nat_xyxy[3] - nat_xyxy[1]],
                "included_ic_ids": sorted(inc_ids),
                "ic_count": n_ic,
                "opamp_count": n_op,
                "has_ic": n_ic > 0,
                "has_opamp": n_op > 0,
                "has_crystal_hint": has_crystal_hint,
                "comp_count": comp_total,
                "transistor_count": trans_cnt,
                "rare_count": rare_cnt,
                "min_ic_margin_px": min_ic_margin,
                "richness_score": round(richness, 2),
                "pass_a_class_counts": dict(cls_counts),
            }

        # 1. Generate exact 33%-overlapping grid (`stride = round(slice_tile_size * 0.67)`)
        #    over the full working sheet (using Pass-A detections + IC catalog for circuit gating!)
        tw = min(spec.slice_tile_size, work_w)
        th = min(spec.slice_tile_size, work_h)
        stride_x = max(64, int(round(tw * (1.0 - TARGET_OVERLAP))))
        stride_y = max(64, int(round(th * (1.0 - TARGET_OVERLAP))))

        xs: List[int] = []
        gx = 0
        while True:
            if gx + tw >= work_w:
                xs.append(max(0, work_w - tw))
                break
            xs.append(gx)
            gx += stride_x
        ys: List[int] = []
        gy = 0
        while True:
            if gy + th >= work_h:
                ys.append(max(0, work_h - th))
                break
            ys.append(gy)
            gy += stride_y
        xs = list(dict.fromkeys(xs))
        ys = list(dict.fromkeys(ys))

        for r_idx, y0 in enumerate(ys):
            y1 = min(work_h, y0 + th)
            for c_idx, x0 in enumerate(xs):
                x1 = min(work_w, x0 + tw)
                init_r = (x0, y0, x1, y1)
                solved = resolve_ic_and_golden_safe_window(
                    init_r,
                    ics,
                    golden_work_rects,
                    golden_native_rects,
                    work_w,
                    work_h,
                    native_w,
                    native_h,
                    spec.work_scale,
                    spec.slice_tile_size,
                    spec.max_tile_size,
                )
                if solved is None:
                    continue
                w_xyxy, inc_ids = solved
                rec = _score_window(w_xyxy, inc_ids, r_idx, c_idx, "grid_33pct")
                if rec is None:
                    continue
                solved_windows.append(rec)
                covered_ic_ids.update(inc_ids)

        # 2. Guarantee 100% coverage of EVERY non-golden cataloged IC/op-amp
        for ic in ics:
            iid = ic["ic_id"]
            if iid in covered_ic_ids:
                continue
            ix0, iy0, ix1, iy1 = [int(v) for v in ic["work_xyxy"]]
            req = _required_ic_box((ix0, iy0, ix1, iy1), work_w, work_h)
            if any(_rect_intersects(req, gr) for gr in golden_work_rects):
                continue
            icx = 0.5 * (ix0 + ix1)
            icy = 0.5 * (iy0 + iy1)
            half_w = max(spec.slice_tile_size // 2, (req[2] - req[0]) // 2 + 32)
            half_h = max(spec.slice_tile_size // 2, (req[3] - req[1]) // 2 + 32)
            init_c = (
                max(0, int(round(icx - half_w))),
                max(0, int(round(icy - half_h))),
                min(work_w, int(round(icx + half_w))),
                min(work_h, int(round(icy + half_h))),
            )
            solved = resolve_ic_and_golden_safe_window(
                init_c,
                ics,
                golden_work_rects,
                golden_native_rects,
                work_w,
                work_h,
                native_w,
                native_h,
                spec.work_scale,
                spec.slice_tile_size,
                spec.max_tile_size + 400,
                force_include_ic_ids={iid},
            )
            if solved is None:
                continue
            w_xyxy, inc_ids = solved
            rec = _score_window(w_xyxy, inc_ids, -1, -1, "ic_rescue")
            if rec is not None:
                solved_windows.append(rec)
                covered_ic_ids.update(inc_ids)

        # 3. Deduplicate near-identical shifted windows (IoU >= 0.84)
        solved_windows.sort(key=lambda d: (-d["richness_score"], -d["comp_count"]))
        deduped: List[Dict[str, Any]] = []
        for cand in solved_windows:
            cr = tuple(cand["work_xyxy"])
            if any(_rect_iou(cr, tuple(kept["work_xyxy"])) >= 0.84 for kept in deduped):
                continue
            deduped.append(cand)

        candidates_by_sheet[spec.schematic_id] = deduped
        print(
            f"[slice-plan] {spec.schematic_id:16s}: {len(deduped):3d} valid IC-safe circuit tiles "
            f"(IC tiles={sum(1 for d in deduped if d['has_ic']):2d}, "
            f"opamp tiles={sum(1 for d in deduped if d['has_opamp']):2d}, "
            f"ICs covered={len(covered_ic_ids)}/{len(ics)})",
            flush=True,
        )

    total_cands = sum(len(v) for v in candidates_by_sheet.values())
    print(f"[slice-plan] Total valid IC-safe circuit candidate pool across 14 scans: {total_cands}", flush=True)
    if total_cands < TARGET_TOTAL_TILES:
        raise RuntimeError(
            f"Only {total_cands} valid candidates generated (< {TARGET_TOTAL_TILES}); "
            "adjust base_tile_size or sparsity threshold."
        )

    # -----------------------------------------------------------------------
    # Stratified Spatially-Disjoint Train (900) / Val (100) Selection
    # -----------------------------------------------------------------------
    # Strategy:
    #   1. Pick ~100 spatially clean `val` tiles across all 14 scans (~7-8 per scan,
    #      balanced Pioneer / Toshiba / Yamaha), ensuring rich coverage of:
    #        - DIP ICs & circled-badge ICs across all 3 brands
    #        - Triangular op-amps across all 3 brands
    #        - Crystal / ceramic-filter tiles (including Toshiba Z101 & T103!)
    #        - Dense transistor / passive / coil tiles
    #      choosing spatially compact val clusters so the dropped seam buffer is minimal!
    #   2. Exclude any remaining candidate that spatially overlaps ANY chosen `val` tile
    #      (enforcing STRICTLY 0 px train/val spatial leakage!).
    #   3. From the strictly disjoint `train` pool, keep 100% of IC/op-amp tiles and fill
    #      to EXACTLY 900 `train` tiles balanced across all 14 scans!

    val_selected: List[Dict[str, Any]] = []
    val_rects_by_sheet: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    # Per-scan val quotas summing to exactly 100, balanced across Pioneer (~36), Toshiba (~32), Yamaha (~32)
    per_scan_val_quota: Dict[str, int] = {
        "pioneer_sx550": 6,
        "pioneer_sx626": 6,
        "pioneer_sx727": 5,
        "pioneer_sx750": 6,
        "pioneer_sx780": 7,
        "pioneer_sx3700": 6,
        "toshiba_sa304": 7,
        "toshiba_sa400": 8,
        "toshiba_sa500": 7,
        "toshiba_sa725": 10,
        "yamaha_cr600": 6,
        "yamaha_cr620": 9,
        "yamaha_cr800": 8,
        "yamaha_cr1020": 9,
    }
    assert sum(per_scan_val_quota.values()) == TARGET_VAL_TILES

    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        pool = list(candidates_by_sheet[sid])
        quota = min(per_scan_val_quota[sid], max(1, len(pool) // 5))
        chosen: List[Dict[str, Any]] = []

        # Helper: how many OTHER pool tiles would be blocked if we pick `cand`?
        def _seam_cost(cand: Dict[str, Any], already: List[Dict[str, Any]]) -> int:
            cr = tuple(cand["work_xyxy"])
            blocked = 0
            for other in pool:
                if other is cand or other in already:
                    continue
                orr = tuple(other["work_xyxy"])
                if _rect_intersects(cr, orr) and not any(_rect_intersects(tuple(a["work_xyxy"]), orr) for a in already):
                    blocked += 1
            return blocked

        # Seed val with high-value diverse anchors (crystal hint -> IC -> opamp) then grow contiguously!
        def _pick_one(filter_fn, prefer_adjacent: bool = True) -> bool:
            avail = [c for c in pool if c not in chosen and filter_fn(c)]
            if not avail:
                return False
            # Never steal ALL IC tiles from train if there are >= 2 distinct IC tiles
            def _key(c: Dict[str, Any]) -> Tuple[float, ...]:
                cr = tuple(c["work_xyxy"])
                adj = 1.0 if (prefer_adjacent and chosen and any(_rect_intersects(cr, tuple(a["work_xyxy"])) for a in chosen)) else 0.0
                sc = _seam_cost(c, chosen)
                return (
                    adj,
                    1.0 if c["has_crystal_hint"] else 0.0,
                    float(c["richness_score"]) - 8.0 * sc,
                )
            best = max(avail, key=_key)
            chosen.append(best)
            return True

        # 1) Crystal hint anchor (e.g. Z101 & T103 on toshiba_sa725!)
        if sid == "toshiba_sa725":
            # Pick one tile for Z101 and one for T103 if both exist
            for h_idx, h_rect in enumerate(crystal_hint_native_rects.get(sid, [])):
                if len(chosen) >= quota:
                    break
                _pick_one(
                    lambda c, hr=h_rect: _rect_inter_area(tuple(c["native_xyxy"]), hr) / max(1.0, _rect_area(hr)) >= 0.75,
                    prefer_adjacent=False,
                )
        else:
            if len(chosen) < quota:
                _pick_one(lambda c: c["has_crystal_hint"], prefer_adjacent=False)

        # 2) One IC anchor (if scan has >= 2 IC tiles so train also keeps ICs!)
        ic_pool = [c for c in pool if c["has_ic"]]
        if len(ic_pool) >= 2 and len(chosen) < quota:
            _pick_one(lambda c: c["has_ic"], prefer_adjacent=True)

        # 3) One op-amp anchor (if scan has >= 2 opamp tiles!)
        op_pool = [c for c in pool if c["has_opamp"] and not c["has_ic"]]
        if len(op_pool) >= 2 and len(chosen) < quota:
            _pick_one(lambda c: c["has_opamp"], prefer_adjacent=True)

        # 4) Grow remaining val quota contiguously around existing val seeds (minimizing seam loss!)
        while len(chosen) < quota:
            if not _pick_one(lambda c: True, prefer_adjacent=True):
                break

        for c in chosen:
            c["split"] = "val"
            val_selected.append(c)
            val_rects_by_sheet[sid].append(tuple(c["work_xyxy"]))

    # Top up val if any scan fell short of quota
    while len(val_selected) < TARGET_VAL_TILES:
        # Pick from scan with largest pool and minimum seam cost
        best_cand = None
        best_score = -1e9
        for spec in ALL_14_SCANS:
            sid = spec.schematic_id
            for c in candidates_by_sheet[sid]:
                if c.get("split") == "val":
                    continue
                cr = tuple(c["work_xyxy"])
                adj = 1.0 if any(_rect_intersects(cr, vr) for vr in val_rects_by_sheet[sid]) else 0.0
                score = 200.0 * adj + float(c["richness_score"])
                if score > best_score:
                    best_score = score
                    best_cand = (sid, c)
        if best_cand is None:
            break
        sid, c = best_cand
        c["split"] = "val"
        val_selected.append(c)
        val_rects_by_sheet[sid].append(tuple(c["work_xyxy"]))

    assert len(val_selected) == TARGET_VAL_TILES, f"Expected {TARGET_VAL_TILES} val tiles, got {len(val_selected)}"

    # Build strictly disjoint train candidate pool (ZERO overlap with any val tile!)
    train_pool_by_sheet: Dict[str, List[Dict[str, Any]]] = {}
    seam_dropped = 0
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        vrects = val_rects_by_sheet[sid]
        disjoint: List[Dict[str, Any]] = []
        for c in candidates_by_sheet[sid]:
            if c.get("split") == "val":
                continue
            cr = tuple(c["work_xyxy"])
            if any(_rect_intersects(cr, vr) for vr in vrects):
                seam_dropped += 1
                continue
            disjoint.append(c)
        train_pool_by_sheet[sid] = disjoint

    total_train_avail = sum(len(v) for v in train_pool_by_sheet.values())
    print(
        f"[slice-split] Selected {len(val_selected)} val tiles; dropped {seam_dropped} seam-buffer tiles; "
        f"{total_train_avail} strictly disjoint train candidates available (need {TARGET_TRAIN_TILES})",
        flush=True,
    )
    if total_train_avail < TARGET_TRAIN_TILES:
        raise RuntimeError(
            f"Only {total_train_avail} train candidates after val seam buffer (< {TARGET_TRAIN_TILES})!"
        )

    # Select EXACTLY 900 train tiles:
    #   Step A: Keep 100% of IC-containing & op-amp-containing tiles in train pool!
    #   Step B: Fill remaining quota proportionally across all 14 scans (with healthy floor),
    #           preferring rich contiguous 33%-overlapping circuit tiles!
    train_selected_by_sheet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    remaining_by_sheet: Dict[str, List[Dict[str, Any]]] = {}

    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        pool = train_pool_by_sheet[sid]
        # Compute neighbor overlap count within this scan's train pool to favor contiguous regions
        rects = [tuple(c["work_xyxy"]) for c in pool]
        for idx, c in enumerate(pool):
            r_i = rects[idx]
            c["_nbr_count"] = sum(
                1 for j, r_j in enumerate(rects) if j != idx and _rect_intersects(r_i, r_j)
            )

        must_keep = [c for c in pool if c["has_ic"] or c["has_opamp"] or c["has_crystal_hint"]]
        rest = [c for c in pool if c not in must_keep]
        rest.sort(key=lambda c: (c["_nbr_count"] > 0, c["richness_score"], c["_nbr_count"]), reverse=True)
        train_selected_by_sheet[sid].extend(must_keep)
        remaining_by_sheet[sid] = rest

    kept_so_far = sum(len(v) for v in train_selected_by_sheet.values())
    if kept_so_far > TARGET_TRAIN_TILES:
        # Unlikely, but if >900 must-keep tiles, trim lowest-richness non-IC opamp/hint duplicates
        all_mk = [c for v in train_selected_by_sheet.values() for c in v]
        all_mk.sort(key=lambda c: (c["has_ic"], c["has_crystal_hint"], c["has_opamp"], c["richness_score"]), reverse=True)
        train_selected_by_sheet = defaultdict(list)
        for c in all_mk[:TARGET_TRAIN_TILES]:
            train_selected_by_sheet[c["schematic_id"]].append(c)
        kept_so_far = TARGET_TRAIN_TILES

    need_more = TARGET_TRAIN_TILES - kept_so_far
    rem_total = sum(len(v) for v in remaining_by_sheet.values())

    # Proportional allocation across all 14 scans so every scan is cleanly represented
    alloc: Dict[str, int] = {}
    fracs: List[Tuple[float, str]] = []
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        avail = len(remaining_by_sheet[sid])
        exact = need_more * (avail / float(max(1, rem_total)))
        base = min(avail, int(math.floor(exact)))
        alloc[sid] = base
        fracs.append((exact - base, sid))

    leftover = need_more - sum(alloc.values())
    fracs.sort(reverse=True)
    while leftover > 0:
        progressed = False
        for _, sid in fracs:
            if leftover <= 0:
                break
            if alloc[sid] < len(remaining_by_sheet[sid]):
                alloc[sid] += 1
                leftover -= 1
                progressed = True
        if not progressed:
            break

    train_selected: List[Dict[str, Any]] = []
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        picked = train_selected_by_sheet[sid] + remaining_by_sheet[sid][: alloc[sid]]
        for c in picked:
            c["split"] = "train"
            c.pop("_nbr_count", None)
            train_selected.append(c)

    all_selected = train_selected + val_selected
    assert len(train_selected) == TARGET_TRAIN_TILES, f"train={len(train_selected)}"
    assert len(val_selected) == TARGET_VAL_TILES, f"val={len(val_selected)}"
    assert len(all_selected) == TARGET_TOTAL_TILES, f"total={len(all_selected)}"

    # Assign clean deterministic tile_ids grouped by schematic & spatial order
    selected_by_sheet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in all_selected:
        selected_by_sheet[rec["schematic_id"]].append(rec)

    final_records: List[Dict[str, Any]] = []
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        recs = selected_by_sheet[sid]
        recs.sort(key=lambda r: (0 if r["split"] == "train" else 1, r["work_xyxy"][1], r["work_xyxy"][0]))
        tr_idx = 0
        va_idx = 0
        for r in recs:
            if r["split"] == "train":
                tr_idx += 1
                tag = f"tr_{tr_idx:03d}"
            else:
                va_idx += 1
                tag = f"val_{va_idx:03d}"
            flags = []
            if r["has_ic"]:
                flags.append("ic")
            elif r["has_opamp"]:
                flags.append("opamp")
            if r["has_crystal_hint"]:
                flags.append("xtal")
            suffix = ("_" + "_".join(flags)) if flags else ""
            tile_id = f"{sid}_{tag}{suffix}"
            r["tile_id"] = tile_id
            r["image_path"] = f"images/{tile_id}.png"
            r["repo_image_path"] = f"training/sources/tiles/images/{tile_id}.png"
            r["auto_label_path"] = f"auto_labels/{tile_id}.json"
            r["source_schematic"] = spec.rel_path
            r["model_name"] = spec.model_name
            r["work_scale"] = spec.work_scale
            final_records.append(r)

    # Remove any stale PNGs not in the exact 1,000 set
    expected_pngs = {f"{r['tile_id']}.png" for r in final_records}
    for old_png in images_dir.glob("*.png"):
        if old_png.name not in expected_pngs:
            old_png.unlink()

    # Stream one scan at a time to slice & save crisp lossless PNGs!
    t_slice = time.perf_counter()
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        recs = selected_by_sheet[sid]
        if not recs:
            continue
        need_write = force or any(not (out_dir / r["image_path"]).is_file() for r in recs)
        if not need_write:
            for r in recs:
                p = out_dir / r["image_path"]
                r["image_sha256"] = _sha256_file(p)
                r["width"] = int(r["work_bbox"][2])
                r["height"] = int(r["work_bbox"][3])
            print(f"[slice-save] {sid:16s}: {len(recs):3d} PNGs already exist (verified)", flush=True)
            continue

        work_bgr, native_w, native_h, _ = _load_upright_and_work_image(spec)
        wh, ww = work_bgr.shape[:2]
        for r in recs:
            x0, y0, x1, y1 = [int(v) for v in r["work_xyxy"]]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(ww, x1), min(wh, y1)
            crop = work_bgr[y0:y1, x0:x1]
            out_p = out_dir / r["image_path"]
            cv2.imwrite(str(out_p), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            sha = _sha256_file(out_p)
            if sha in excl_shas:
                raise RuntimeError(f"GOLDEN EVAL SHA-256 COLLISION on {r['tile_id']} ({sha})!")
            r["image_sha256"] = sha
            r["width"] = int(crop.shape[1])
            r["height"] = int(crop.shape[0])

        del work_bgr
        gc.collect()
        n_tr = sum(1 for r in recs if r["split"] == "train")
        n_va = sum(1 for r in recs if r["split"] == "val")
        print(
            f"[slice-save] {sid:16s}: saved {len(recs):3d} PNGs (train={n_tr:3d}, val={n_va:2d})",
            flush=True,
        )

    plan_doc = {
        "total_tiles": len(final_records),
        "train_tiles": len(train_selected),
        "val_tiles": len(val_selected),
        "schematics": sheet_meta,
        "tiles": final_records,
    }
    plan_path.write_text(json.dumps(plan_doc, indent=2))
    print(
        f"[slice] Saved {len(final_records)} full-IC-safe PNG tiles in {time.perf_counter() - t_slice:.1f}s -> {plan_path}",
        flush=True,
    )
    return plan_doc


# ---------------------------------------------------------------------------
# Phase 3: Parallel Auto-Label Harvest + IC Pins + Multi-Scale 4-Rot Crystal Miner
# ---------------------------------------------------------------------------

# Crystal / ceramic-filter OCR token regexes (strict word boundaries to avoid voltages like 10.7V,
# diode part numbers like 1S2076K, or plain resistor values like 19k!)
_CRYSTAL_REFDES_STRONG_RE = re.compile(
    r"^(?:Z\d{2,3}[A-Z]?|CF\d{1,3}[A-Z]?|XTAL\d*|SF\d{1,3}[A-Z]?|T103)$",
    re.IGNORECASE,
)
_CRYSTAL_REFDES_WEAK_RE = re.compile(
    r"^(?:X\d{1,3}[A-Z]?|Y\d{1,3}[A-Z]?|F[1-9]|Z[1-9]|CR\d{1,3})$",
    re.IGNORECASE,
)
_CRYSTAL_FREQ_RE = re.compile(
    r"(?:\b10\.7\s*M(?:M|HZ|C)?\b|\b455\s*K(?:HZ|C)?\b|\b3\.58\s*M(?:HZ)?\b|"
    r"\b4\.5\s*M(?:HZ)?\b|\b19\s*KHZ\b|\b76\s*KHZ\b|"
    r"\bSFE\d*\b|\bCFU\d*\b|\bCDA\d*\b|\bCERAMIC\b|\bXTAL\b|\bCRYSTAL\b)",
    re.IGNORECASE,
)

# Worker-process global singletons
_W_DETECTOR: Optional[VisionDetector] = None
_W_TPL_2PIN: Optional[np.ndarray] = None
_W_TPL_3PIN: Optional[np.ndarray] = None
_W_OPTS: Optional[CVOptions] = None


def _build_crystal_templates() -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract clean, halftone-stripped, blurred normalized templates directly from the
    two user-uploaded crystal reference images (`T103` 2-pin & `Z101 10.7MM` 3-pin).
    """
    if CRYSTAL_2PIN_REF_PATH is None or CRYSTAL_3PIN_REF_PATH is None:
        raise FileNotFoundError(
            "Crystal reference images are not configured. Set RETROSCHEM_CRYSTAL_2PIN_REF and "
            "RETROSCHEM_CRYSTAL_3PIN_REF to run crystal template mining (harvest/refine_crystals)."
        )
    im2 = cv2.imread(str(CRYSTAL_2PIN_REF_PATH), cv2.IMREAD_COLOR)
    im3 = cv2.imread(str(CRYSTAL_3PIN_REF_PATH), cv2.IMREAD_COLOR)
    if im2 is None or im3 is None:
        raise FileNotFoundError(
            f"Crystal reference images not found: {CRYSTAL_2PIN_REF_PATH}, {CRYSTAL_3PIN_REF_PATH}"
        )

    # 2-pin crystal core (T103): parallel outer electrode bars + inner hollow rectangle
    crop2 = im2[104:174, 83:176]
    b2 = (cv2.cvtColor(crop2, cv2.COLOR_BGR2GRAY) < 115).astype(np.uint8) * 255
    n2, lbl2, st2, _ = cv2.connectedComponentsWithStats(b2, connectivity=8)
    c2 = np.zeros_like(b2)
    for i in range(1, n2):
        if st2[i, cv2.CC_STAT_AREA] >= 48:
            c2[lbl2 == i] = 255
    c2 = cv2.morphologyEx(c2, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    c2 = cv2.copyMakeBorder(c2, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    tpl2 = cv2.GaussianBlur(c2.astype(np.float32) / 255.0, (5, 5), 1.0)

    # 3-pin ceramic filter core (Z101 10.7MM): 2 split top bars + hollow rect + bottom center T
    crop3 = im3[166:272, 52:178]
    b3 = (cv2.cvtColor(crop3, cv2.COLOR_BGR2GRAY) < 140).astype(np.uint8) * 255
    b3 = _strip_chromatic_red_pink(b3, crop3)
    n3, lbl3, st3, _ = cv2.connectedComponentsWithStats(b3, connectivity=8)
    c3 = np.zeros_like(b3)
    for i in range(1, n3):
        if st3[i, cv2.CC_STAT_AREA] >= 35:
            c3[lbl3 == i] = 255
    c3 = cv2.copyMakeBorder(c3, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
    tpl3 = cv2.GaussianBlur(c3.astype(np.float32) / 255.0, (5, 5), 1.0)

    return tpl2, tpl3


def _init_harvest_worker() -> None:
    """Initialize per-process ONNX detector (2 threads/worker) & crystal templates."""
    global _W_DETECTOR, _W_TPL_2PIN, _W_TPL_3PIN, _W_OPTS
    import onnxruntime as ort

    # Limit intra-op threads per worker so 6 worker processes scale cleanly on 14 cores
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    _W_DETECTOR = get_detector()
    _W_TPL_2PIN, _W_TPL_3PIN = _build_crystal_templates()
    _W_OPTS = CVOptions()


def _has_hollow_crystal_rect(bin_patch: np.ndarray) -> bool:
    """
    Verify candidate crystal patch encloses a clean hollow white rectangle
    (separating genuine `| [] |` / `┴┴ [] ┬` crystals from ordinary `| |` capacitors).
    """
    h, w = bin_patch.shape[:2]
    if h < 14 or w < 14:
        return False
    inv = 255 - bin_patch
    n, _, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    patch_area = float(h * w)
    for i in range(1, n):
        x = int(st[i, cv2.CC_STAT_LEFT])
        y = int(st[i, cv2.CC_STAT_TOP])
        cw = int(st[i, cv2.CC_STAT_WIDTH])
        ch = int(st[i, cv2.CC_STAT_HEIGHT])
        area = int(st[i, cv2.CC_STAT_AREA])
        # Strictly enclosed inside black rectangle walls (never touches patch edge!)
        if x <= 1 or y <= 1 or (x + cw) >= (w - 1) or (y + ch) >= (h - 1):
            continue
        if cw < 5 or ch < 5:
            continue
        fill = float(area) / float(cw * ch)
        frac = float(cw * ch) / patch_area
        asp = float(max(cw, ch)) / float(min(cw, ch))
        if fill >= 0.70 and 0.055 <= frac <= 0.48 and 1.15 <= asp <= 5.8:
            return True
    return False


def _strip_all_red_pink_ink(binary: np.ndarray, bgr: np.ndarray) -> np.ndarray:
    """Remove red/pink annotations & halftone bands (e.g. Toshiba 3.1V/2.4V callout boxes)."""
    out = _strip_chromatic_red_pink(binary, bgr)
    if bgr is not None and bgr.ndim == 3 and bgr.shape[2] >= 3:
        b = bgr[:, :, 0].astype(np.int16)
        g = bgr[:, :, 1].astype(np.int16)
        r = bgr[:, :, 2].astype(np.int16)
        is_red = (r - np.maximum(g, b)) >= 28
        if np.any(is_red):
            out = out.copy()
            out[is_red] = 0
    return out


def _mine_crystals_on_tile(
    bgr: np.ndarray,
    gray: np.ndarray,
    ocr_tokens: Sequence[Any],
    ic_boxes_xyxy: Sequence[Tuple[int, int, int, int]],
    tpl2: np.ndarray,
    tpl3: np.ndarray,
) -> Dict[str, Any]:
    """
    Combine OCR token mining (`Z101`, `Z102`, `CF*`, `XTAL`, `X1`, `T103`, `10.7M`, `10.7MM`, `455K`)
    with multi-scale 4-rotation normalized cross-correlation + hollow-rectangle verification.
    """
    img_h, img_w = gray.shape[:2]

    # 1. OCR crystal / ceramic-filter token mining
    ocr_hits: List[Dict[str, Any]] = []
    ocr_text_boxes: List[Tuple[int, int, int, int]] = []
    for tok in ocr_tokens:
        tbx, tby, tbw, tbh = [int(v) for v in tok.bbox]
        ocr_text_boxes.append((tbx, tby, tbx + tbw, tby + tbh))
        raw = str(getattr(tok, "text", "") or "").strip()
        if not raw:
            continue
        cleaned = re.sub(r"\s+", "", raw).upper()
        matched_kind: Optional[str] = None
        if _CRYSTAL_FREQ_RE.search(raw):
            matched_kind = "freq_value"
        elif _CRYSTAL_REFDES_STRONG_RE.match(cleaned):
            matched_kind = "refdes_strong"
        elif _CRYSTAL_REFDES_WEAK_RE.match(cleaned):
            matched_kind = "refdes_weak"
        if matched_kind is not None:
            ocr_hits.append(
                {
                    "text": raw,
                    "kind": matched_kind,
                    "bbox": [tbx, tby, tbw, tbh],
                    "cx": round(float(tbx + 0.5 * tbw), 1),
                    "cy": round(float(tby + 0.5 * tbh), 1),
                    "conf": round(float(getattr(tok, "confidence", 1.0)), 3),
                }
            )

    # 2. Multi-scale 4-rotation NCC on clean black-ink map (red/pink stripped!)
    b_clean = (gray < 158).astype(np.uint8) * 255
    b_clean = _strip_all_red_pink_ink(b_clean, bgr)
    fimg = cv2.GaussianBlur(b_clean.astype(np.float32) / 255.0, (5, 5), 1.0)

    scales = (0.30, 0.36, 0.44, 0.54, 0.66, 0.82, 1.00, 1.20, 1.42)
    raw_ncc: List[Dict[str, Any]] = []

    for kind, tpl, thr in (
        ("crystal_2pin", tpl2, 0.56),
        ("crystal_3pin", tpl3, 0.52),
    ):
        for rot in (0, 90, 180, 270):
            rt = tpl if rot == 0 else np.rot90(tpl, rot // 90)
            for sc in scales:
                tw = max(16, int(round(rt.shape[1] * sc)))
                th = max(16, int(round(rt.shape[0] * sc)))
                if tw >= img_w - 4 or th >= img_h - 4:
                    continue
                resized = cv2.resize(rt, (tw, th), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(fimg, resized, cv2.TM_CCOEFF_NORMED)
                if float(res.max()) < thr:
                    continue
                ys, xs = np.where(res >= thr)
                vals = res[ys, xs]
                order = np.argsort(vals)[::-1]
                # Take top non-overlapping local peaks for this (kind, rot, sc)
                picked_locs: List[Tuple[int, int]] = []
                for idx in order[:40]:
                    x0, y0 = int(xs[idx]), int(ys[idx])
                    if any(abs(x0 - px) < tw * 0.5 and abs(y0 - py) < th * 0.5 for px, py in picked_locs):
                        continue
                    cx, cy = x0 + 0.5 * tw, y0 + 0.5 * th
                    # Reject matches inside OCR text boxes or inside cataloged IC bodies
                    if any((tx0 - 4) <= cx <= (tx1 + 4) and (ty0 - 4) <= cy <= (ty1 + 4) for tx0, ty0, tx1, ty1 in ocr_text_boxes):
                        continue
                    if any((ix0 + 8) <= cx <= (ix1 - 8) and (iy0 + 8) <= cy <= (iy1 - 8) for ix0, iy0, ix1, iy1 in ic_boxes_xyxy):
                        continue
                    patch = b_clean[y0 : y0 + th, x0 : x0 + tw]
                    if not _has_hollow_crystal_rect(patch):
                        continue
                    picked_locs.append((x0, y0))
                    raw_ncc.append(
                        {
                            "crystal_kind": kind,
                            "rotation_deg": rot,
                            "scale": sc,
                            "ncc_score": round(float(vals[idx]), 4),
                            "bbox": [x0, y0, tw, th],
                            "xyxy": [x0, y0, x0 + tw, y0 + th],
                            "cx": round(cx, 1),
                            "cy": round(cy, 1),
                        }
                    )
                    if len(picked_locs) >= 3:
                        break

    # NMS across scales/rotations/kinds
    raw_ncc.sort(key=lambda d: -d["ncc_score"])
    ncc_hits: List[Dict[str, Any]] = []
    for cand in raw_ncc:
        cr = tuple(cand["xyxy"])
        if any(_rect_iou(cr, tuple(kept["xyxy"])) >= 0.30 for kept in ncc_hits):
            continue
        # Attach nearby OCR crystal tokens within 240px!
        nearby_ocr = []
        ocr_boost = 0.0
        for oh in ocr_hits:
            dist = math.hypot(cand["cx"] - oh["cx"], cand["cy"] - oh["cy"])
            if dist <= 240.0:
                nearby_ocr.append({**oh, "dist_px": round(dist, 1)})
                if oh["kind"] in ("freq_value", "refdes_strong"):
                    ocr_boost = max(ocr_boost, 0.25)
                else:
                    ocr_boost = max(ocr_boost, 0.12)
        cand["nearby_ocr"] = nearby_ocr
        cand["combined_score"] = round(float(cand["ncc_score"]) + ocr_boost, 4)
        ncc_hits.append(cand)

    for h in ncc_hits:
        h.pop("xyxy", None)
    ncc_hits.sort(key=lambda d: -d["combined_score"])
    ncc_hits = ncc_hits[:8]

    strong_ocr = [oh for oh in ocr_hits if oh["kind"] in ("freq_value", "refdes_strong")]
    top_ncc = ncc_hits[0]["combined_score"] if ncc_hits else 0.0
    is_candidate = bool(
        (ncc_hits and (ncc_hits[0]["combined_score"] >= 0.72 or (ncc_hits[0]["ncc_score"] >= 0.62 and ncc_hits[0]["nearby_ocr"])))
        or len(strong_ocr) > 0
        or (ncc_hits and ncc_hits[0]["crystal_kind"] == "crystal_3pin" and ncc_hits[0]["ncc_score"] >= 0.56)
    )

    tile_score = max(
        top_ncc,
        0.78 if any(oh["kind"] == "freq_value" for oh in strong_ocr) else (0.68 if strong_ocr else 0.0),
    )
    return {
        "is_crystal_candidate": is_candidate,
        "tile_crystal_score": round(float(tile_score), 4),
        "ncc_matches": ncc_hits,
        "ocr_hits": ocr_hits,
    }


def _harvest_one_tile(task: Dict[str, Any]) -> Dict[str, Any]:
    """
    Worker function: run YOLOv11n-pose, OCR, IC pin extraction (`enrich_ic_elements_with_pins`),
    and crystal/ceramic-filter mining on one saved tile PNG, writing `auto_labels/<tile_id>.json`.
    """
    global _W_DETECTOR, _W_TPL_2PIN, _W_TPL_3PIN, _W_OPTS
    tile_id = task["tile_id"]
    img_path = Path(task["img_path"])
    out_label_path = Path(task["out_label_path"])
    catalog_ics_local: List[Dict[str, Any]] = task["catalog_ics_local"]

    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing tile PNG: {img_path}")
    img_h, img_w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = _binarize_tile_fast(gray, _W_OPTS)

    # 1. YOLOv11n-pose inference (classes 0..23 + keypoints + junctions/crossings/cap_plus)
    vres = _W_DETECTOR.detect(bgr, conf_threshold=0.22)
    det_records: List[Dict[str, Any]] = []
    elems: List[Element] = []
    class_counts: Counter[str] = Counter()

    if vres is not None:
        for idx, d in enumerate(vres.detections):
            class_counts[d.comp_type] += 1
            kpts = [
                {"name": kp.name, "x": round(float(kp.x), 1), "y": round(float(kp.y), 1), "conf": round(float(kp.conf), 3)}
                for kp in d.keypoints
            ]
            det_records.append(
                {
                    "id": f"det_{idx}",
                    "class_id": int(d.class_id),
                    "comp_type": d.comp_type,
                    "bbox": [int(v) for v in d.bbox],
                    "cx": round(float(d.cx), 1),
                    "cy": round(float(d.cy), 1),
                    "confidence": round(float(d.confidence), 4),
                    "rotation": d.rotation,
                    "keypoints": kpts,
                }
            )
            elems.append(
                Element(
                    id=f"det_{idx}",
                    comp_type=d.comp_type,
                    bbox=tuple(int(v) for v in d.bbox),
                    cx=float(d.cx),
                    cy=float(d.cy),
                    rotation=d.rotation,
                    confidence=float(d.confidence),
                    pins=d.to_pins(),
                    extras={"source": "vision"},
                    vector_evidence={"vision_class": d.comp_type},
                )
            )
        junctions = [
            {"x": round(float(j.x), 1), "y": round(float(j.y), 1), "confidence": round(float(j.confidence), 4), "bbox": [int(v) for v in j.bbox]}
            for j in vres.junctions
        ]
        crossings = [
            {"x": round(float(c.x), 1), "y": round(float(c.y), 1), "confidence": round(float(c.confidence), 4), "bbox": [int(v) for v in c.bbox]}
            for c in vres.crossings
        ]
        cap_plus_marks = [
            {"x": round(float(p.x), 1), "y": round(float(p.y), 1), "confidence": round(float(p.confidence), 4), "bbox": [int(v) for v in p.bbox]}
            for p in getattr(vres, "cap_plus_marks", [])
        ]
    else:
        junctions, crossings, cap_plus_marks = [], [], []

    # 2. OCR tokens (reused by both IC pin extractor and crystal miner)
    try:
        ocr_tokens, _ = extract_ocr_tokens(gray, binary, bgr=bgr)
    except Exception:
        ocr_tokens = []

    # 3. Seed any cataloged IC/op-amp that wasn't detected in this tile's single-tile YOLO pass
    for c_idx, cic in enumerate(catalog_ics_local):
        cbx, cby, cbw, cbh = [int(v) for v in cic["bbox"]]
        c_xyxy = (cbx, cby, cbx + cbw, cby + cbh)
        matched = any(
            el.comp_type in ("ic", "opamp")
            and _rect_iou(c_xyxy, (el.bbox[0], el.bbox[1], el.bbox[0] + el.bbox[2], el.bbox[1] + el.bbox[3])) >= 0.25
            for el in elems
        )
        if not matched:
            elems.append(
                Element(
                    id=f"cat_ic_{c_idx}",
                    comp_type=cic["comp_type"],
                    bbox=(cbx, cby, cbw, cbh),
                    cx=cbx + 0.5 * cbw,
                    cy=cby + 0.5 * cbh,
                    rotation="R0",
                    confidence=float(cic["confidence"]),
                    pins=[],
                    extras={"source": "sheet_ic_catalog", "catalog_ic_id": cic["ic_id"]},
                    vector_evidence={"vision_class": cic["comp_type"]},
                )
            )

    # 4. Harvest IC & op-amp pins (`enrich_ic_elements_with_pins`)
    has_any_ic_or_opamp = any(el.comp_type in ("ic", "opamp", "opamp2") for el in elems)
    ic_elements_out: List[Dict[str, Any]] = []
    ic_pin_candidates: List[Dict[str, Any]] = []

    if has_any_ic_or_opamp:
        try:
            enrich_ic_elements_with_pins(
                gray,
                binary,
                elems,
                ocr_tokens=ocr_tokens,
                bgr=bgr,
            )
        except Exception:
            pass

        for el in elems:
            if el.comp_type not in ("ic", "opamp", "opamp2"):
                continue
            raw_pins = (el.ic.ic_pins if el.ic is not None else None) or []
            ex, ey, ew, eh = [int(v) for v in el.bbox]
            out_off = 8.0 if el.comp_type == "ic" else 6.0
            el_pins_clean: List[Dict[str, Any]] = []

            for p in raw_pins:
                sd = str(p.side or "L")
                pin_x = float(p.x if p.x is not None else 0.0)
                pin_y = float(p.y if p.y is not None else 0.0)
                if p.port_x is not None and p.port_y is not None:
                    port_x = float(p.port_x)
                    port_y = float(p.port_y)
                else:
                    port_x = pin_x + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))
                    port_y = pin_y + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))
                port_x = max(0.0, min(float(img_w - 1), port_x))
                port_y = max(0.0, min(float(img_h - 1), port_y))

                br = p.badge_radius
                if br is not None and float(br) > 0:
                    rad = float(br) + 4.0
                    pbx0 = max(0, int(math.floor(min(pin_x - rad, port_x - 4.0))))
                    pby0 = max(0, int(math.floor(min(pin_y - rad, port_y - 4.0))))
                    pbx1 = min(img_w, int(math.ceil(max(pin_x + rad, port_x + 4.0))))
                    pby1 = min(img_h, int(math.ceil(max(pin_y + rad, port_y + 4.0))))
                else:
                    half = max(12.0, min(24.0, 0.06 * float(max(ew, eh))))
                    pbx0 = max(0, int(math.floor(min(pin_x, port_x) - half)))
                    pby0 = max(0, int(math.floor(min(pin_y, port_y) - half)))
                    pbx1 = min(img_w, int(math.ceil(max(pin_x, port_x) + half)))
                    pby1 = min(img_h, int(math.ceil(max(pin_y, port_y) + half)))

                pin_rec = {
                    "ic_element_id": el.id,
                    "ic_type": el.comp_type,
                    "pin": str("" if p.pin is None else p.pin),
                    "side": sd,
                    "connected": bool(True if p.connected is None else p.connected),
                    "pin_x": round(pin_x, 1),
                    "pin_y": round(pin_y, 1),
                    "port_x": round(port_x, 1),
                    "port_y": round(port_y, 1),
                    "badge_radius": round(float(br), 1) if br is not None else None,
                    "bbox": [pbx0, pby0, max(4, pbx1 - pbx0), max(4, pby1 - pby0)],
                    "source": str(p.source or "ic_pin_extractor"),
                    "voltage": p.voltage,
                }
                el_pins_clean.append(pin_rec)
                ic_pin_candidates.append(pin_rec)

            ic_shape = (
                el.ic.ic_shape
                if (el.ic is not None and el.ic.ic_shape is not None)
                else ("rect" if el.comp_type == "ic" else "triangle")
            )
            has_circled = bool(
                (el.ic is not None and el.ic.has_circled_badges)
                or any(pr["badge_radius"] is not None for pr in el_pins_clean)
            )
            ic_elements_out.append(
                {
                    "id": el.id,
                    "comp_type": el.comp_type,
                    "bbox": [ex, ey, ew, eh],
                    "confidence": round(float(el.confidence), 4),
                    "ic_shape": ic_shape,
                    "has_circled_badges": has_circled,
                    "pin_count": len(el_pins_clean),
                    "pins": el_pins_clean,
                }
            )

    # 5. Crystal / ceramic-filter template + OCR miner
    ic_boxes_xyxy = [
        (el["bbox"][0], el["bbox"][1], el["bbox"][0] + el["bbox"][2], el["bbox"][1] + el["bbox"][3])
        for el in ic_elements_out
    ]
    for cic in catalog_ics_local:
        bx, by, bw, bh = cic["bbox"]
        ic_boxes_xyxy.append((bx, by, bx + bw, by + bh))

    crystal_info = _mine_crystals_on_tile(
        bgr,
        gray,
        ocr_tokens,
        ic_boxes_xyxy,
        _W_TPL_2PIN,
        _W_TPL_3PIN,
    )

    label_doc = {
        "tile_id": tile_id,
        "schematic_id": task["schematic_id"],
        "brand": task["brand"],
        "split": task["split"],
        "width": img_w,
        "height": img_h,
        "detections": det_records,
        "junctions": junctions,
        "crossings": crossings,
        "cap_plus_marks": cap_plus_marks,
        "ic_elements": ic_elements_out,
        "ic_pin_candidates": ic_pin_candidates,
        "crystal_mining": crystal_info,
        "ocr_token_count": len(ocr_tokens),
        "class_counts": dict(class_counts),
    }
    out_label_path.write_text(json.dumps(label_doc))

    return {
        "tile_id": tile_id,
        "detection_count": len(det_records),
        "junction_count": len(junctions),
        "crossing_count": len(crossings),
        "cap_plus_count": len(cap_plus_marks),
        "ic_enriched_count": len([e for e in ic_elements_out if e["comp_type"] == "ic"]),
        "opamp_enriched_count": len([e for e in ic_elements_out if e["comp_type"] in ("opamp", "opamp2")]),
        "ic_pin_count": len(ic_pin_candidates),
        "circled_badge_pin_count": sum(1 for p in ic_pin_candidates if p["badge_radius"] is not None),
        "is_crystal_candidate": crystal_info["is_crystal_candidate"],
        "tile_crystal_score": crystal_info["tile_crystal_score"],
        "crystal_ncc_count": len(crystal_info["ncc_matches"]),
        "crystal_ocr_hits": [h["text"] for h in crystal_info["ocr_hits"]],
        "crystal_mining": crystal_info,
        "class_counts": dict(class_counts),
    }


def _select_gemini_eval_subset(
    tiles: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Curate a balanced 20-tile `gemini_eval_subset` drawn cleanly from the held-out
    `val` split spanning Pioneer, Toshiba, and Yamaha:
      - DIP IC tiles (plain-lead Pioneer/Yamaha + circled-badge Toshiba)
      - Triangular op-amp tiles
      - Crystal / ceramic-filter tiles (including Z101, T103, and Pioneer/Yamaha filters)
      - Dense transistor / passive / coil tiles
    """
    val_tiles = [t for t in tiles if t["split"] == "val"]
    chosen_ids: set = set()
    subset: List[Dict[str, Any]] = []

    def _add(tile: Dict[str, Any], category: str, reason: str) -> None:
        if tile["tile_id"] in chosen_ids:
            return
        chosen_ids.add(tile["tile_id"])
        subset.append(
            {
                "tile_id": tile["tile_id"],
                "brand": tile["brand"],
                "schematic_id": tile["schematic_id"],
                "model_name": tile["model_name"],
                "split": tile["split"],
                "category": category,
                "reason": reason,
                "image_path": tile["image_path"],
                "repo_image_path": tile["repo_image_path"],
                "auto_label_path": tile["auto_label_path"],
                "width": tile["width"],
                "height": tile["height"],
                "ic_count": tile["ic_count"],
                "opamp_count": tile["opamp_count"],
                "ic_pin_count": tile.get("ic_pin_count", 0),
                "is_crystal_candidate": tile.get("is_crystal_candidate", False),
                "crystal_ocr_hits": tile.get("crystal_ocr_hits", []),
                "detection_count": tile.get("detection_count", 0),
            }
        )

    def _pick_best(brand: str, pred, sort_key, category: str, reason_fn, limit: int = 1) -> int:
        cands = [t for t in val_tiles if t["brand"] == brand and t["tile_id"] not in chosen_ids and pred(t)]
        cands.sort(key=sort_key, reverse=True)
        added = 0
        for c in cands[:limit]:
            _add(c, category, reason_fn(c))
            added += 1
        return added

    # Target per brand: 7 Toshiba, 7 Pioneer, 6 Yamaha = 20 tiles (diverse across schematics & stages!)
    schem_counts: Counter[str] = Counter()

    def _pick_diverse(brand: str, pred, sort_key, category: str, reason_fn, limit: int = 1, max_per_schem: int = 2) -> int:
        cands = [t for t in val_tiles if t["brand"] == brand and t["tile_id"] not in chosen_ids and pred(t)]
        added = 0
        for _ in range(limit):
            avail = [t for t in cands if t["tile_id"] not in chosen_ids]
            if not avail:
                break
            avail.sort(
                key=lambda t: (
                    schem_counts[t["schematic_id"]] < max_per_schem,
                    -schem_counts[t["schematic_id"]],
                    sort_key(t),
                ),
                reverse=True,
            )
            best = avail[0]
            _add(best, category, reason_fn(best))
            schem_counts[best["schematic_id"]] += 1
            added += 1
        return added

    # 1. Crystal / ceramic-filter tiles across brands (Z101, Z102, T103, Yamaha CF102..104, Pioneer ceramic!)
    _pick_diverse(
        "toshiba",
        lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        lambda t: (
            any("Z101" in s.upper() or "10.7" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            any("T103" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            any("Z102" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            t.get("tile_crystal_score", 0.0),
        ),
        "crystal_ceramic_filter",
        lambda t: f"Toshiba crystal/ceramic filter tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=3,
        max_per_schem=3,
    )
    _pick_diverse(
        "yamaha",
        lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        lambda t: (
            any("CF" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            t.get("tile_crystal_score", 0.0),
            t.get("detection_count", 0),
        ),
        "crystal_ceramic_filter",
        lambda t: f"Yamaha ceramic filter tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=1,
        max_per_schem=2,
    )
    _pick_diverse(
        "pioneer",
        lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        lambda t: (t.get("tile_crystal_score", 0.0), t.get("has_crystal_hint", False), t.get("detection_count", 0)),
        "crystal_ceramic_filter",
        lambda t: f"Pioneer ceramic filter / RF-IF tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=1,
        max_per_schem=2,
    )

    # 2. DIP IC tiles (2 per brand, distinct schematics, high pin count + rich surrounding circuitry)
    for brand in ("pioneer", "toshiba", "yamaha"):
        _pick_diverse(
            brand,
            lambda t: t["has_ic"],
            lambda t: (
                t.get("ic_pin_count", 0) >= 8,
                t.get("ic_pin_count", 0),
                min(t.get("detection_count", 0), 40),
            ),
            "dip_ic",
            lambda t, b=brand: f"{b.title()} full DIP IC tile ({t['ic_count']} ICs, {t.get('ic_pin_count', 0)} harvested pins)",
            limit=2,
            max_per_schem=1,
        )

    # 3. Triangular op-amp tiles (1-2 per brand, prioritizing circled-badge & multi-pin opamps)
    for brand, lim in (("pioneer", 2), ("toshiba", 1), ("yamaha", 1)):
        _pick_diverse(
            brand,
            lambda t: t["has_opamp"] and not t["has_ic"],
            lambda t: (
                t.get("circled_badge_pin_count", 0) > 0,
                t.get("ic_pin_count", 0),
                t.get("detection_count", 0),
            ),
            "opamp_triangle",
            lambda t, b=brand: f"{b.title()} triangular op-amp tile ({t['opamp_count']} op-amps, {t.get('ic_pin_count', 0)} pins)",
            limit=lim,
            max_per_schem=2,
        )

    # 4. Dense non-IC transistor / coil / passive tiles to bring each brand to balanced total = 20
    brand_targets = {"pioneer": 7, "toshiba": 7, "yamaha": 6}
    for brand, target_n in brand_targets.items():
        cur_n = sum(1 for x in subset if x["brand"] == brand)
        need = max(0, target_n - cur_n)
        if need > 0:
            _pick_diverse(
                brand,
                lambda t: not t["has_ic"] and not t["has_opamp"],
                lambda t: (
                    t.get("transistor_count", 0) >= 2,
                    t.get("transistor_count", 0) + t.get("rare_count", 0),
                    t.get("detection_count", 0),
                ),
                "dense_transistor_passive",
                lambda t, b=brand: f"{b.title()} dense transistor/passive tile ({t.get('detection_count', 0)} dets, {t.get('transistor_count', 0)} transistors)",
                limit=need,
                max_per_schem=2,
            )
            cur_n = sum(1 for x in subset if x["brand"] == brand)
            need2 = max(0, target_n - cur_n)
            if need2 > 0:
                _pick_diverse(
                    brand,
                    lambda t: True,
                    lambda t: (t.get("transistor_count", 0) + t.get("rare_count", 0), t.get("detection_count", 0)),
                    "dense_circuit",
                    lambda t, b=brand: f"{b.title()} dense circuit tile ({t.get('detection_count', 0)} dets)",
                    limit=need2,
                    max_per_schem=2,
                )

    # Safety top-up if any brand had fewer val tiles
    if len(subset) < TARGET_GEMINI_EVAL_TILES:
        rem = [t for t in val_tiles if t["tile_id"] not in chosen_ids]
        rem.sort(key=lambda t: (t["has_ic"], t["has_opamp"], t.get("detection_count", 0)), reverse=True)
        for c in rem[: TARGET_GEMINI_EVAL_TILES - len(subset)]:
            _add(c, "dense_circuit", f"Held-out val circuit tile ({c.get('detection_count', 0)} dets)")

    return subset[:TARGET_GEMINI_EVAL_TILES]


def run_phase_harvest(out_dir: Path, workers: int = 6, force: bool = False) -> Dict[str, Any]:
    """
    Phase 3: Run parallel auto-labeling, IC-pin harvesting, and template+OCR crystal mining
    across ALL 1,000 tiles; write `auto_labels/*.json`, `crystal_candidates.json`, and
    final `manifest.json`.
    """
    plan_path = out_dir / "tile_plan.json"
    catalog_path = out_dir / "sheet_ic_catalog.json"
    if not plan_path.is_file() or not catalog_path.is_file():
        raise FileNotFoundError("Missing Phase-1/2 artifacts; run --phase catalog and --phase slice first.")

    plan_doc = json.loads(plan_path.read_text())
    catalog_doc = json.loads(catalog_path.read_text())
    auto_dir = out_dir / "auto_labels"
    auto_dir.mkdir(parents=True, exist_ok=True)

    # Index catalog ICs by schematic_id & ic_id
    ic_by_id: Dict[str, Dict[str, Any]] = {}
    for sid, sdata in catalog_doc["sheets"].items():
        for ic in sdata["ics"]:
            ic_by_id[ic["ic_id"]] = ic

    tasks: List[Dict[str, Any]] = []
    cached_summaries: Dict[str, Dict[str, Any]] = {}

    for tile in plan_doc["tiles"]:
        tid = tile["tile_id"]
        lbl_path = out_dir / tile["auto_label_path"]
        if lbl_path.is_file() and not force:
            doc = json.loads(lbl_path.read_text())
            cm = doc.get("crystal_mining", {})
            cached_summaries[tid] = {
                "tile_id": tid,
                "detection_count": len(doc.get("detections", [])),
                "junction_count": len(doc.get("junctions", [])),
                "crossing_count": len(doc.get("crossings", [])),
                "cap_plus_count": len(doc.get("cap_plus_marks", [])),
                "ic_enriched_count": len([e for e in doc.get("ic_elements", []) if e["comp_type"] == "ic"]),
                "opamp_enriched_count": len([e for e in doc.get("ic_elements", []) if e["comp_type"] in ("opamp", "opamp2")]),
                "ic_pin_count": len(doc.get("ic_pin_candidates", [])),
                "circled_badge_pin_count": sum(1 for p in doc.get("ic_pin_candidates", []) if p.get("badge_radius") is not None),
                "is_crystal_candidate": bool(cm.get("is_crystal_candidate", False)),
                "tile_crystal_score": float(cm.get("tile_crystal_score", 0.0)),
                "crystal_ncc_count": len(cm.get("ncc_matches", [])),
                "crystal_ocr_hits": [h["text"] for h in cm.get("ocr_hits", [])],
                "crystal_mining": cm,
                "class_counts": doc.get("class_counts", {}),
            }
            continue

        tx0, ty0 = int(tile["work_xyxy"][0]), int(tile["work_xyxy"][1])
        local_ics = []
        for iid in tile.get("included_ic_ids", []):
            ic = ic_by_id.get(iid)
            if ic is None:
                continue
            ix0, iy0, ix1, iy1 = [int(v) for v in ic["work_xyxy"]]
            local_ics.append(
                {
                    "ic_id": iid,
                    "comp_type": ic["comp_type"],
                    "bbox": [ix0 - tx0, iy0 - ty0, ix1 - ix0, iy1 - iy0],
                    "confidence": ic["confidence"],
                }
            )
        tasks.append(
            {
                "tile_id": tid,
                "schematic_id": tile["schematic_id"],
                "brand": tile["brand"],
                "split": tile["split"],
                "img_path": str(out_dir / tile["image_path"]),
                "out_label_path": str(lbl_path),
                "catalog_ics_local": local_ics,
            }
        )

    t0 = time.perf_counter()
    print(
        f"[harvest] Running on {len(tasks)} tiles ({len(cached_summaries)} cached) with {workers} workers...",
        flush=True,
    )
    summaries: Dict[str, Dict[str, Any]] = dict(cached_summaries)

    if tasks:
        eff_workers = max(1, min(int(workers), len(tasks)))
        done_n = 0
        with ProcessPoolExecutor(max_workers=eff_workers, initializer=_init_harvest_worker) as pool:
            futs = {pool.submit(_harvest_one_tile, t): t["tile_id"] for t in tasks}
            for fut in as_completed(futs):
                res = fut.result()
                summaries[res["tile_id"]] = res
                done_n += 1
                if done_n % 100 == 0 or done_n == len(tasks):
                    el = time.perf_counter() - t0
                    rate = done_n / max(0.01, el)
                    print(
                        f"[harvest] {done_n:4d}/{len(tasks)} tiles done ({rate:.1f} tiles/s, {el:.1f}s elapsed)",
                        flush=True,
                    )

    # Merge harvest metrics into tile records & aggregate crystal candidates
    crystal_cands_list: List[Dict[str, Any]] = []
    total_dets = 0
    total_ic_pins = 0
    total_circled_pins = 0
    global_class_counts: Counter[str] = Counter()

    for tile in plan_doc["tiles"]:
        s = summaries[tile["tile_id"]]
        tile["detection_count"] = s["detection_count"]
        tile["junction_count"] = s["junction_count"]
        tile["crossing_count"] = s["crossing_count"]
        tile["cap_plus_count"] = s["cap_plus_count"]
        tile["ic_enriched_count"] = s["ic_enriched_count"]
        tile["opamp_enriched_count"] = s["opamp_enriched_count"]
        tile["ic_pin_count"] = s["ic_pin_count"]
        tile["circled_badge_pin_count"] = s["circled_badge_pin_count"]
        tile["is_crystal_candidate"] = s["is_crystal_candidate"]
        tile["tile_crystal_score"] = s["tile_crystal_score"]
        tile["crystal_ocr_hits"] = s["crystal_ocr_hits"]
        tile["class_counts"] = s["class_counts"]

        total_dets += s["detection_count"]
        total_ic_pins += s["ic_pin_count"]
        total_circled_pins += s["circled_badge_pin_count"]
        for k, v in s["class_counts"].items():
            global_class_counts[k] += int(v)

        if s["is_crystal_candidate"] or tile.get("has_crystal_hint"):
            cm = s["crystal_mining"]
            crystal_cands_list.append(
                {
                    "tile_id": tile["tile_id"],
                    "brand": tile["brand"],
                    "schematic_id": tile["schematic_id"],
                    "split": tile["split"],
                    "image_path": tile["image_path"],
                    "repo_image_path": tile["repo_image_path"],
                    "tile_crystal_score": s["tile_crystal_score"],
                    "has_crystal_hint": bool(tile.get("has_crystal_hint", False)),
                    "ncc_matches": cm.get("ncc_matches", []),
                    "ocr_hits": cm.get("ocr_hits", []),
                }
            )

    crystal_cands_list.sort(key=lambda d: (-float(d["tile_crystal_score"]), -len(d["ncc_matches"])))

    crystal_doc = {
        "version": "1.0.0",
        "templates": {
            "2pin_ref": str(CRYSTAL_2PIN_REF_PATH),
            "3pin_ref": str(CRYSTAL_3PIN_REF_PATH),
        },
        "total_candidate_tiles": len(crystal_cands_list),
        "by_brand": dict(Counter(c["brand"] for c in crystal_cands_list)),
        "by_split": dict(Counter(c["split"] for c in crystal_cands_list)),
        "total_ncc_matches": sum(len(c["ncc_matches"]) for c in crystal_cands_list),
        "candidates": crystal_cands_list,
    }
    crystal_path = out_dir / "crystal_candidates.json"
    crystal_path.write_text(json.dumps(crystal_doc, indent=2))

    # Build curated 20-tile gemini_eval_subset from held-out val split
    gemini_subset = _select_gemini_eval_subset(plan_doc["tiles"])
    gemini_ids = {g["tile_id"] for g in gemini_subset}
    for tile in plan_doc["tiles"]:
        tile["in_gemini_eval_subset"] = tile["tile_id"] in gemini_ids

    # Build rich final manifest.json
    by_brand: Dict[str, Dict[str, int]] = {}
    for b in ("pioneer", "toshiba", "yamaha"):
        bt = [t for t in plan_doc["tiles"] if t["brand"] == b]
        by_brand[b] = {
            "total": len(bt),
            "train": sum(1 for t in bt if t["split"] == "train"),
            "val": sum(1 for t in bt if t["split"] == "val"),
            "ic_tiles": sum(1 for t in bt if t["has_ic"]),
            "opamp_tiles": sum(1 for t in bt if t["has_opamp"]),
            "crystal_candidate_tiles": sum(1 for t in bt if t["is_crystal_candidate"]),
            "ic_pins": sum(t["ic_pin_count"] for t in bt),
        }

    by_schematic: Dict[str, Dict[str, Any]] = {}
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        st = [t for t in plan_doc["tiles"] if t["schematic_id"] == sid]
        meta = dict(plan_doc["schematics"][sid])
        meta.update(
            {
                "tile_count": len(st),
                "train_count": sum(1 for t in st if t["split"] == "train"),
                "val_count": sum(1 for t in st if t["split"] == "val"),
                "ic_tiles": sum(1 for t in st if t["has_ic"]),
                "opamp_tiles": sum(1 for t in st if t["has_opamp"]),
                "crystal_candidate_tiles": sum(1 for t in st if t["is_crystal_candidate"]),
                "ic_pins": sum(t["ic_pin_count"] for t in st),
            }
        )
        by_schematic[sid] = meta

    manifest = {
        "dataset_name": "tiles_1000_overlapping_ic_safe_v1",
        "version": "1.0.0",
        "target_overlap": TARGET_OVERLAP,
        "total_tiles": len(plan_doc["tiles"]),
        "train_tiles": sum(1 for t in plan_doc["tiles"] if t["split"] == "train"),
        "val_tiles": sum(1 for t in plan_doc["tiles"] if t["split"] == "val"),
        "gemini_eval_subset_count": len(gemini_subset),
        "summary": {
            "total_schematics": len(ALL_14_SCANS),
            "ic_tiles": sum(1 for t in plan_doc["tiles"] if t["has_ic"]),
            "opamp_tiles": sum(1 for t in plan_doc["tiles"] if t["has_opamp"]),
            "ic_or_opamp_tiles": sum(1 for t in plan_doc["tiles"] if t["has_ic"] or t["has_opamp"]),
            "crystal_candidate_tiles": len(crystal_cands_list),
            "total_detections": total_dets,
            "total_ic_pins": total_ic_pins,
            "total_circled_badge_pins": total_circled_pins,
            "total_plain_lead_pins": total_ic_pins - total_circled_pins,
            "class_counts": dict(global_class_counts),
        },
        "by_brand": by_brand,
        "schematics": by_schematic,
        "gemini_eval_tile_ids": [g["tile_id"] for g in gemini_subset],
        "gemini_eval_subset": gemini_subset,
        "tiles": plan_doc["tiles"],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"[harvest] Complete! Manifest={manifest_path}, Crystals={crystal_path} "
        f"({len(crystal_cands_list)} candidate tiles, {total_ic_pins} harvested IC pins, "
        f"{total_dets} detections)",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# Phase 4: Strict Invariant Verification
# ---------------------------------------------------------------------------

def run_phase_verify(out_dir: Path) -> Dict[str, Any]:
    """
    Strictly verify every single guarantee required by #262:
      1. Exact count = 1,000 tiles (all PNGs & auto_labels present)
      2. All 14 schematics represented
      3. 0 / N split ICs + min IC border margin >= max(120, ceil(0.22 * max(ic_w, ic_h)))
      4. 0 Golden Eval spatial leakage & 0 SHA-256 leakage
      5. 0 train / val spatial overlap
      6. 33% neighbor overlap statistics
    """
    manifest_path = out_dir / "manifest.json"
    catalog_path = out_dir / "sheet_ic_catalog.json"
    crystal_path = out_dir / "crystal_candidates.json"

    manifest = json.loads(manifest_path.read_text())
    catalog = json.loads(catalog_path.read_text())
    crystals = json.loads(crystal_path.read_text())
    tiles = manifest["tiles"]

    errors: List[str] = []

    # 1. Exact tile count & file existence
    if len(tiles) != TARGET_TOTAL_TILES:
        errors.append(f"Expected {TARGET_TOTAL_TILES} tiles, got {len(tiles)}")

    png_files = list((out_dir / "images").glob("*.png"))
    if len(png_files) != TARGET_TOTAL_TILES:
        errors.append(f"Expected {TARGET_TOTAL_TILES} PNG files in images/, got {len(png_files)}")

    missing_pngs = [t["tile_id"] for t in tiles if not (out_dir / t["image_path"]).is_file()]
    missing_lbls = [t["tile_id"] for t in tiles if not (out_dir / t["auto_label_path"]).is_file()]
    if missing_pngs:
        errors.append(f"Missing {len(missing_pngs)} PNG files: {missing_pngs[:5]}")
    if missing_lbls:
        errors.append(f"Missing {len(missing_lbls)} auto_label JSONs: {missing_lbls[:5]}")

    # 2. All 14 schematics covered
    present_schems = {t["schematic_id"] for t in tiles}
    expected_schems = {s.schematic_id for s in ALL_14_SCANS}
    if present_schems != expected_schems:
        errors.append(f"Missing schematics: {sorted(expected_schems - present_schems)}")

    # 3. ZERO split ICs & minimum border margin stats across ALL 1,000 tiles!
    split_ic_violations: List[Dict[str, Any]] = []
    margin_violations: List[Dict[str, Any]] = []
    all_included_margins: List[int] = []
    total_ic_tile_checks = 0
    total_included_ic_instances = 0

    for tile in tiles:
        sid = tile["schematic_id"]
        sdata = catalog["sheets"][sid]
        work_w, work_h = int(sdata["work_size"][0]), int(sdata["work_size"][1])
        txyxy = tuple(int(v) for v in tile["work_xyxy"])
        for ic in sdata["ics"]:
            total_ic_tile_checks += 1
            ixyxy = tuple(int(v) for v in ic["work_xyxy"])
            req = _required_ic_box(ixyxy, work_w, work_h)
            excl = _ic_excl_box(ixyxy, work_w, work_h, IC_EXCL_PAD_PX)

            if _rect_contains(txyxy, req):
                total_included_ic_instances += 1
                min_m, ok = _ic_min_margin_in_tile(txyxy, ixyxy, work_w, work_h)
                all_included_margins.append(min_m)
                if not ok:
                    margin_violations.append(
                        {"tile_id": tile["tile_id"], "ic_id": ic["ic_id"], "min_margin_px": min_m}
                    )
            elif _rect_intersects(txyxy, excl):
                split_ic_violations.append(
                    {
                        "tile_id": tile["tile_id"],
                        "ic_id": ic["ic_id"],
                        "tile_xyxy": list(txyxy),
                        "ic_xyxy": list(ixyxy),
                    }
                )

    if split_ic_violations:
        errors.append(f"SPLIT IC VIOLATIONS: {len(split_ic_violations)} (e.g. {split_ic_violations[:3]})")
    if margin_violations:
        errors.append(f"IC MARGIN VIOLATIONS: {len(margin_violations)} (e.g. {margin_violations[:3]})")

    # 4. ZERO Golden Eval leakage (spatial + SHA-256)
    golden = load_golden_exclusions()
    excl_by_schem = golden["exclusion_rects_by_schematic"]
    excl_shas = set(golden["excluded_image_sha256s"])
    golden_spatial_leaks = 0
    golden_sha_leaks = 0

    for tile in tiles:
        nat_xyxy = tuple(int(v) for v in tile["native_xyxy"])
        for gx, gy, gw, gh in excl_by_schem.get(tile["source_schematic"], []):
            if _rect_intersects(nat_xyxy, (int(gx), int(gy), int(gx + gw), int(gy + gh))):
                golden_spatial_leaks += 1
        if tile.get("image_sha256") in excl_shas:
            golden_sha_leaks += 1

    if golden_spatial_leaks > 0:
        errors.append(f"GOLDEN EVAL SPATIAL LEAKAGE: {golden_spatial_leaks} overlaps!")
    if golden_sha_leaks > 0:
        errors.append(f"GOLDEN EVAL SHA-256 LEAKAGE: {golden_sha_leaks} collisions!")

    # 5. ZERO spatial overlap between train and val splits
    train_val_overlaps = 0
    tiles_by_sheet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in tiles:
        tiles_by_sheet[t["schematic_id"]].append(t)

    for sid, stiles in tiles_by_sheet.items():
        trs = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles if t["split"] == "train"]
        vas = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles if t["split"] == "val"]
        for tr in trs:
            for va in vas:
                if _rect_intersects(tr, va):
                    train_val_overlaps += 1

    if train_val_overlaps > 0:
        errors.append(f"TRAIN/VAL SPATIAL LEAKAGE: {train_val_overlaps} overlapping pairs!")

    # 6. 33% overlap statistics (measure neighbor 1D overlap on adjacent overlapping tile pairs)
    tiles_with_overlap_nbr = 0
    axis_overlap_fracs: List[float] = []
    for sid, stiles in tiles_by_sheet.items():
        rects = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles]
        for i, r1 in enumerate(rects):
            has_nbr = False
            w1, h1 = r1[2] - r1[0], r1[3] - r1[1]
            for j, r2 in enumerate(rects):
                if i == j:
                    continue
                if not _rect_intersects(r1, r2):
                    continue
                has_nbr = True
                if j > i:
                    w2, h2 = r2[2] - r2[0], r2[3] - r2[1]
                    iw = max(0, min(r1[2], r2[2]) - max(r1[0], r2[0]))
                    ih = max(0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
                    fx = iw / float(max(1, min(w1, w2)))
                    fy = ih / float(max(1, min(h1, h2)))
                    # Cardinal neighbor: high overlap along one axis (>= 0.65), ~0.33 along the stride axis
                    if fx >= 0.65 and 0.05 < fy < 0.85:
                        axis_overlap_fracs.append(fy)
                    elif fy >= 0.65 and 0.05 < fx < 0.85:
                        axis_overlap_fracs.append(fx)
            if has_nbr:
                tiles_with_overlap_nbr += 1

    # Gemini eval subset verification
    gsub = manifest.get("gemini_eval_subset", [])
    if len(gsub) != TARGET_GEMINI_EVAL_TILES:
        errors.append(f"Expected {TARGET_GEMINI_EVAL_TILES} gemini_eval_subset tiles, got {len(gsub)}")

    report = {
        "passed": len(errors) == 0,
        "errors": errors,
        "tile_counts": {
            "total": len(tiles),
            "train": manifest["train_tiles"],
            "val": manifest["val_tiles"],
            "gemini_eval_subset": len(gsub),
            "schematics_covered": len(present_schems),
        },
        "ic_safety": {
            "catalog_total_ics": catalog["total_ics"],
            "catalog_total_opamps": catalog["total_opamps"],
            "total_ic_tile_checks": total_ic_tile_checks,
            "total_included_ic_instances": total_included_ic_instances,
            "split_ic_violations": len(split_ic_violations),
            "margin_violations": len(margin_violations),
            "min_ic_margin_px": int(min(all_included_margins)) if all_included_margins else None,
            "p10_ic_margin_px": round(float(np.percentile(all_included_margins, 10)), 1) if all_included_margins else None,
            "median_ic_margin_px": round(float(np.median(all_included_margins)), 1) if all_included_margins else None,
        },
        "leakage_checks": {
            "golden_spatial_overlaps": golden_spatial_leaks,
            "golden_sha256_collisions": golden_sha_leaks,
            "train_val_spatial_overlaps": train_val_overlaps,
        },
        "overlap_stats": {
            "target_overlap": TARGET_OVERLAP,
            "tiles_with_overlapping_neighbor": tiles_with_overlap_nbr,
            "tiles_with_overlapping_neighbor_pct": round(100.0 * tiles_with_overlap_nbr / max(1, len(tiles)), 1),
            "cardinal_neighbor_pairs": len(axis_overlap_fracs),
            "median_neighbor_overlap": round(float(np.median(axis_overlap_fracs)), 4) if axis_overlap_fracs else 0.0,
            "mean_neighbor_overlap": round(float(np.mean(axis_overlap_fracs)), 4) if axis_overlap_fracs else 0.0,
        },
        "harvest_summary": manifest["summary"],
        "crystal_summary": {
            "candidate_tiles": crystals["total_candidate_tiles"],
            "total_ncc_matches": crystals["total_ncc_matches"],
            "by_brand": crystals["by_brand"],
            "top_10_tiles": [
                {
                    "tile_id": c["tile_id"],
                    "score": c["tile_crystal_score"],
                    "ocr": [h["text"] for h in c["ocr_hits"][:5]],
                    "ncc": [(m["crystal_kind"], m["ncc_score"], m["rotation_deg"]) for m in c["ncc_matches"][:2]],
                }
                for c in crystals["candidates"][:10]
            ],
        },
        "by_brand": manifest["by_brand"],
    }

    report_path = out_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise AssertionError(f"Verification FAILED with {len(errors)} error(s): {errors}")
    print(f"[verify] ALL ASSERTIONS PASSED! Report -> {report_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _refine_crystals_one_tile(task: Dict[str, Any]) -> str:
    """Fast worker: re-run expanded-scale 4-rot NCC + strict OCR regex on cached auto_label JSON."""
    global _W_TPL_2PIN, _W_TPL_3PIN
    if _W_TPL_2PIN is None or _W_TPL_3PIN is None:
        _W_TPL_2PIN, _W_TPL_3PIN = _build_crystal_templates()

    lbl_path = Path(task["lbl_path"])
    img_path = Path(task["img_path"])
    doc = json.loads(lbl_path.read_text())
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    # Re-build lightweight OCR token stubs from cached ocr_hits so strict regexes apply cleanly
    class _TokStub:
        __slots__ = ("text", "bbox", "confidence")
        def __init__(self, d: Dict[str, Any]) -> None:
            self.text = d["text"]
            self.bbox = d["bbox"]
            self.confidence = d.get("conf", 1.0)

    cached_ocr = doc.get("crystal_mining", {}).get("ocr_hits", [])
    tok_stubs = [_TokStub(h) for h in cached_ocr]
    ic_boxes_xyxy = [
        (el["bbox"][0], el["bbox"][1], el["bbox"][0] + el["bbox"][2], el["bbox"][1] + el["bbox"][3])
        for el in doc.get("ic_elements", [])
    ]
    doc["crystal_mining"] = _mine_crystals_on_tile(
        bgr, gray, tok_stubs, ic_boxes_xyxy, _W_TPL_2PIN, _W_TPL_3PIN
    )
    lbl_path.write_text(json.dumps(doc))
    return doc["tile_id"]


def run_phase_refine_crystals(out_dir: Path, workers: int = 8) -> None:
    """Fast (~10s) parallel crystal NCC+regex refinement across all 1,000 cached tiles, then rebuild manifest."""
    plan_path = out_dir / "tile_plan.json"
    plan_doc = json.loads(plan_path.read_text())
    tasks = [
        {
            "img_path": str(out_dir / t["image_path"]),
            "lbl_path": str(out_dir / t["auto_label_path"]),
        }
        for t in plan_doc["tiles"]
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futs = [pool.submit(_refine_crystals_one_tile, tk) for tk in tasks]
        for fut in as_completed(futs):
            fut.result()
    print(f"[refine_crystals] Re-mined 1000 tiles in {time.perf_counter() - t0:.1f}s", flush=True)
    # Rebuild crystal_candidates.json & manifest.json instantaneously from updated auto_labels/
    run_phase_harvest(out_dir, workers=workers, force=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate 1,000 33%-overlapping full-IC-safe tiles + auto-labels + crystal mining."
    )
    parser.add_argument(
        "--phase",
        choices=("catalog", "slice", "harvest", "refine_crystals", "verify", "all"),
        default="all",
        help="Pipeline phase to execute.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory (default: training/sources/tiles).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel worker processes for Phase 3 auto-label harvest.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute cached artifacts instead of resuming.",
    )
    args = parser.parse_args()

    out_dir = args.out.resolve()
    if args.phase in ("catalog", "all"):
        run_phase_catalog(out_dir, force=args.force)
    if args.phase in ("slice", "all"):
        run_phase_slice(out_dir, force=args.force)
    if args.phase in ("harvest", "all"):
        run_phase_harvest(out_dir, workers=args.workers, force=args.force)
    if args.phase == "refine_crystals":
        run_phase_refine_crystals(out_dir, workers=args.workers)
    if args.phase in ("verify", "all"):
        run_phase_verify(out_dir)


if __name__ == "__main__":
    main()
