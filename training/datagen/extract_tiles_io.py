"""
Scan catalog constants, hashing, IC catalog merging/refining, crystal template
mining & multiprocessing harvest workers, and JSON/manifest/report serialization
and verification helpers for `extract_tiles`.
"""

from __future__ import annotations

import os

# MUST be set BEFORE importing cv2 for 1200ppi scans (up to 758 MP)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**32)

from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models import CVOptions
from backend.ocr.extract import extract_ocr_tokens
from backend.recognition.core.types import Element
from backend.recognition.ic.frame_snap import has_valid_ic_frame, snap_ic_bbox_to_frame
from backend.recognition.ic.nn_pins import (
    _strip_chromatic_red_pink,
    enrich_ic_elements_with_pins,
)
from backend.vision_model.detector import VisionDetector, get_detector
from training.datagen.extract_tiles_geometry import (
    IC_EXCL_PAD_PX,
    TARGET_OVERLAP,
    _binarize_tile_fast,
    _ic_excl_box,
    _ic_min_margin_in_tile,
    _load_upright_and_work_image,
    _rect_area,
    _rect_contains,
    _rect_inter_area,
    _rect_intersects,
    _rect_iou,
    _required_ic_box,
    _required_ic_margin,
    _work_to_native_xyxy,
    has_valid_opamp_triangle,
)
from training.pipeline.golden_eval import load_golden_exclusions

# Re-disable PIL decompression bomb cap AFTER importing backend scan helpers
Image.MAX_IMAGE_PIXELS = None

DEFAULT_OUT_DIR = REPO_ROOT / "training" / "sources" / "tiles"
TARGET_TOTAL_TILES = 1000
TARGET_VAL_TILES = 100
TARGET_TRAIN_TILES = TARGET_TOTAL_TILES - TARGET_VAL_TILES
TARGET_GEMINI_EVAL_TILES = 20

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

# Known crystal-rich priority regions in upright native coordinates (boosted for val/train coverage)
CRYSTAL_HINT_NATIVE_RECTS: Dict[str, List[Tuple[int, int, int, int]]] = {
    "toshiba_sa725": [
        (4600, 1650, 5150, 2150),  # Z101 10.7MM 3-pin ceramic filter
        (4800, 4200, 5150, 4550),  # T103 2-pin crystal
    ],
    "pioneer_sx626": [
        (8900, 4000, 10800, 5400),  # ceramic filters near Q4 HA1201
    ],
    "yamaha_cr1020": [
        (7800, 3600, 9600, 5000),  # tuner IF ceramic filters near IC101/IC102
    ],
}

# Per-scan val quotas summing to exactly 100, balanced across Pioneer (~36), Toshiba (~32), Yamaha (~32)
PER_SCAN_VAL_QUOTA: Dict[str, int] = {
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


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Phase 1 Helpers: IC Catalog Candidate Merging & Refining
# ---------------------------------------------------------------------------


def _should_merge_ic_pair(
    atype: str,
    a_xyxy: Tuple[int, int, int, int],
    btype: str,
    b_xyxy: Tuple[int, int, int, int],
) -> Tuple[bool, bool]:
    """Return `(should_merge, use_union)` for a pair of IC / op-amp candidate boxes."""
    ax0, ay0, ax1, ay1 = a_xyxy
    bx0, by0, bx1, by1 = b_xyxy
    iou = _rect_iou(a_xyxy, b_xyxy)
    inter = _rect_inter_area(a_xyxy, b_xyxy)
    min_a = max(1.0, min(_rect_area(a_xyxy), _rect_area(b_xyxy)))
    contain = inter / min_a

    if atype != btype:
        return (iou >= 0.50 or contain >= 0.70), False

    if iou >= 0.45:
        return True, False
    if iou >= 0.14 or contain >= 0.55:
        return True, True
    if atype == "ic":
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
            return True, True
        if (
            h_ov >= 0.65 * min(aw, bw)
            and max(aw, bw) / max(1.0, min(aw, bw)) <= 1.45
            and v_gap <= 36.0
        ):
            return True, True
    return False, False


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
                should_merge, use_union = _should_merge_ic_pair(
                    atype, (ax0, ay0, ax1, ay1), btype, (bx0, by0, bx1, by1)
                )
                if not should_merge:
                    continue

                used[j] = True
                changed = True
                if use_union:
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                elif atype == btype:
                    wa = float(cur["confidence"])
                    wb = float(other["confidence"])
                    ws = max(1e-6, wa + wb)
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


def _count_enclosed_discrete_dets(
    xyxy: Tuple[int, int, int, int],
    all_other_dets: Sequence[Tuple[float, float, float, float, str, float]],
) -> int:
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


def _has_opamp_rect_wall(
    clean_bin: np.ndarray,
    apex_dir: str,
    tri_box: Tuple[int, int, int, int],
) -> bool:
    """Rect-wall guard (same as layers.py): prevent hatched DIP ICs turning into opamps."""
    tx, ty, tw_t, th_t = tri_box
    if tw_t < 32 or th_t < 32:
        return False
    if apex_dir in ("U", "D"):
        lc = float((clean_bin[ty : ty + th_t, max(0, tx - 5) : tx + 6] > 0).any(axis=1).mean())
        rc = float(
            (clean_bin[ty : ty + th_t, max(0, tx + tw_t - 6) : tx + tw_t + 5] > 0).any(axis=1).mean()
        )
        return max(lc, rc) >= 0.55
    if apex_dir in ("L", "R"):
        tc = float((clean_bin[max(0, ty - 5) : ty + 6, tx : tx + tw_t] > 0).any(axis=0).mean())
        bc = float(
            (clean_bin[max(0, ty + th_t - 6) : ty + th_t + 5, tx : tx + tw_t] > 0).any(axis=0).mean()
        )
        return max(tc, bc) >= 0.55
    return False


def _snap_and_verify_ic_candidate(
    clean_bin: np.ndarray,
    local_bbox: Tuple[int, int, int, int],
    cx0: int,
    cy0: int,
    raw_xyxy: Tuple[int, int, int, int],
    conf: float,
    img_w: int,
    img_h: int,
    all_other_dets: Sequence[Tuple[float, float, float, float, str, float]],
) -> Optional[Tuple[str, Tuple[int, int, int, int], bool, int]]:
    """Snap a YOLO `ic` box to its ink frame or verify triangular op-amp fallback."""
    x0, y0, x1, y1 = raw_xyxy
    w, h = x1 - x0, y1 - y0
    snapped = snap_ic_bbox_to_frame(clean_bin, local_bbox)
    sx, sy, sw, sh = snapped
    snap_global = (cx0 + sx, cy0 + sy, cx0 + sx + sw, cy0 + sy + sh)

    if _count_enclosed_discrete_dets(snap_global, all_other_dets) >= 2:
        return None

    # Guard against snapping exploding wildly away from YOLO box (> 2.6x)
    snap_ok = (
        sw >= 24
        and sh >= 24
        and sw <= max(w * 2.6, w + 320)
        and sh <= max(h * 2.6, h + 320)
        and max(sw, sh) / max(1.0, float(min(sw, sh))) <= 10.5
    )
    eff_local = snapped if snap_ok else local_bbox
    eff_global = snap_global if snap_ok else raw_xyxy

    valid_rect = has_valid_ic_frame(clean_bin, eff_local)
    # Legacy circled-badge heuristic was retired in favor of NN `ic_pin` + slice padding.
    badges: List[Dict[str, Any]] = []
    badge_count = 0

    if valid_rect or badge_count >= 4:
        gx0, gy0, gx1, gy1 = eff_global
        if badge_count >= 4:
            for bd in badges:
                bx_b = float(bd.get("x", 0.0)) + cx0
                by_b = float(bd.get("y", 0.0)) + cy0
                br = float(bd.get("badge_radius", bd.get("r", 16.0))) + 4.0
                gx0 = min(gx0, int(math.floor(bx_b - br)))
                gy0 = min(gy0, int(math.floor(by_b - br)))
                gx1 = max(gx1, int(math.ceil(bx_b + br)))
                gy1 = max(gy1, int(math.ceil(by_b + br)))
        return "ic", (max(0, gx0), max(0, gy0), min(img_w, gx1), min(img_h, gy1)), True, badge_count

    # Check if YOLO 'ic' box is actually a triangular op-amp
    is_tri, apex_dir, tri_box = has_valid_opamp_triangle(clean_bin, local_bbox)
    if is_tri and not _has_opamp_rect_wall(clean_bin, apex_dir, tri_box):
        tx, ty, tw_t, th_t = tri_box
        return (
            "opamp",
            (max(0, cx0 + tx), max(0, cy0 + ty), min(img_w, cx0 + tx + tw_t), min(img_h, cy0 + ty + th_t)),
            True,
            badge_count,
        )

    # Keep medium-to-high conf unverified ICs conservatively so we never split them
    if conf < 0.38:
        return None
    return "ic", eff_global, False, badge_count


def _snap_and_verify_opamp_candidate(
    clean_bin: np.ndarray,
    local_bbox: Tuple[int, int, int, int],
    cx0: int,
    cy0: int,
    raw_xyxy: Tuple[int, int, int, int],
    conf: float,
    img_w: int,
    img_h: int,
) -> Optional[Tuple[str, Tuple[int, int, int, int], bool, int]]:
    """Verify & optionally tighten a YOLO `opamp` candidate onto its ink triangle."""
    if conf < 0.28:
        return None
    is_tri, _, tri_box = has_valid_opamp_triangle(clean_bin, local_bbox)
    if is_tri:
        tx, ty, tw_t, th_t = tri_box
        return (
            "opamp",
            (max(0, cx0 + tx), max(0, cy0 + ty), min(img_w, cx0 + tx + tw_t), min(img_h, cy0 + ty + th_t)),
            True,
            0,
        )
    # Legacy circled-badge heuristic retired; keep op-amp bounds + slice margin.
    return "opamp", raw_xyxy, False, 0


def _format_ic_catalog_entries(
    refined: List[Dict[str, Any]],
    spec: ScanSpec,
    native_w: int,
    native_h: int,
) -> List[Dict[str, Any]]:
    """Sort & format deduplicated IC/op-amp records into `sheet_ic_catalog.json` entries."""
    out_entries: List[Dict[str, Any]] = []
    refined.sort(key=lambda d: (d["xyxy"][1], d["xyxy"][0]))
    for idx, item in enumerate(refined):
        wx0, wy0, wx1, wy1 = [int(v) for v in item["xyxy"]]
        ww, wh = wx1 - wx0, wy1 - wy0
        nx0, ny0, nx1, ny1 = _work_to_native_xyxy(
            (wx0, wy0, wx1, wy1), spec.work_scale, native_w, native_h
        )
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

    for cand in merged_cands:
        x0, y0, x1, y1 = [int(v) for v in cand["xyxy"]]
        w, h = x1 - x0, y1 - y0
        conf = float(cand["confidence"])
        ctype = str(cand["comp_type"])

        if w < 28 or h < 28 or max(w, h) < 42:
            continue
        if max(w, h) / max(1.0, float(min(w, h))) > 11.0:
            continue
        if w > 0.35 * img_w or h > 0.35 * img_h:
            continue

        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        in_legend = any(
            bx0 <= cx <= bx1 and by0 <= cy <= by1 for bx0, by0, bx1, by1 in non_circuit_blocks
        )
        if in_legend and conf < 0.72:
            continue
        if ctype == "ic" and _count_enclosed_discrete_dets((x0, y0, x1, y1), all_other_dets) >= 2:
            continue

        pad = 220
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(img_w, x1 + pad), min(img_h, y1 + pad)
        crop_bgr = work_bgr[cy0:cy1, cx0:cx1]
        crop_bin = _binarize_tile_fast(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY), opts)
        clean_bin = _strip_chromatic_red_pink(crop_bin, crop_bgr)
        local_bbox = (x0 - cx0, y0 - cy0, w, h)

        if ctype == "ic":
            ver = _snap_and_verify_ic_candidate(
                clean_bin, local_bbox, cx0, cy0, (x0, y0, x1, y1), conf, img_w, img_h, all_other_dets
            )
        else:
            ver = _snap_and_verify_opamp_candidate(
                clean_bin, local_bbox, cx0, cy0, (x0, y0, x1, y1), conf, img_w, img_h
            )
        if ver is None:
            continue

        final_type, final_xyxy, frame_verified, badge_count = ver
        if (final_xyxy[2] - final_xyxy[0]) < 24 or (final_xyxy[3] - final_xyxy[1]) < 24:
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

    refined = _merge_ic_candidates(refined, img_w, img_h)
    return _format_ic_catalog_entries(refined, spec, native_w, native_h)


# ---------------------------------------------------------------------------
# Phase 2 I/O: Lossless PNG Slicing & SHA-256 Collision Verification
# ---------------------------------------------------------------------------


def _save_sliced_tile_pngs(
    out_dir: Path,
    images_dir: Path,
    selected_by_sheet: Dict[str, List[Dict[str, Any]]],
    final_records: Sequence[Dict[str, Any]],
    excl_shas: set,
    *,
    force: bool = False,
) -> float:
    """Remove stale PNGs and stream one scan at a time to slice & save crisp lossless PNGs."""
    expected_pngs = {f"{r['tile_id']}.png" for r in final_records}
    for old_png in images_dir.glob("*.png"):
        if old_png.name not in expected_pngs:
            old_png.unlink()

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

        work_bgr, _, _, _ = _load_upright_and_work_image(spec)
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
    return time.perf_counter() - t_slice


# ---------------------------------------------------------------------------
# Phase 3: Crystal Mining & Multiprocessing Harvest Workers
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
    import onnxruntime as ort  # noqa: F401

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


def _extract_crystal_ocr_hits(
    ocr_tokens: Sequence[Any],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int, int]]]:
    """Match crystal/ceramic-filter refdes & frequency OCR tokens and collect all text boxes."""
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
    return ocr_hits, ocr_text_boxes


def _run_crystal_ncc_search(
    b_clean: np.ndarray,
    fimg: np.ndarray,
    tpl2: np.ndarray,
    tpl3: np.ndarray,
    ocr_text_boxes: Sequence[Tuple[int, int, int, int]],
    ic_boxes_xyxy: Sequence[Tuple[int, int, int, int]],
) -> List[Dict[str, Any]]:
    """Run multi-scale 4-rotation NCC with hollow-rectangle verification against crystal templates."""
    img_h, img_w = b_clean.shape[:2]
    scales = (0.30, 0.36, 0.44, 0.54, 0.66, 0.82, 1.00, 1.20, 1.42)
    raw_ncc: List[Dict[str, Any]] = []

    for kind, tpl, thr in (("crystal_2pin", tpl2, 0.56), ("crystal_3pin", tpl3, 0.52)):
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
                picked_locs: List[Tuple[int, int]] = []
                for idx in order[:40]:
                    x0, y0 = int(xs[idx]), int(ys[idx])
                    if any(abs(x0 - px) < tw * 0.5 and abs(y0 - py) < th * 0.5 for px, py in picked_locs):
                        continue
                    cx, cy = x0 + 0.5 * tw, y0 + 0.5 * th
                    if any(
                        (tx0 - 4) <= cx <= (tx1 + 4) and (ty0 - 4) <= cy <= (ty1 + 4)
                        for tx0, ty0, tx1, ty1 in ocr_text_boxes
                    ):
                        continue
                    if any(
                        (ix0 + 8) <= cx <= (ix1 - 8) and (iy0 + 8) <= cy <= (iy1 - 8)
                        for ix0, iy0, ix1, iy1 in ic_boxes_xyxy
                    ):
                        continue
                    if not _has_hollow_crystal_rect(b_clean[y0 : y0 + th, x0 : x0 + tw]):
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
    return raw_ncc


def _nms_and_fuse_crystal_ncc(
    raw_ncc: List[Dict[str, Any]],
    ocr_hits: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Apply NMS across scales/rotations/kinds and fuse nearby OCR crystal boosts."""
    raw_ncc.sort(key=lambda d: -d["ncc_score"])
    ncc_hits: List[Dict[str, Any]] = []
    for cand in raw_ncc:
        cr = tuple(cand["xyxy"])
        if any(_rect_iou(cr, tuple(kept["xyxy"])) >= 0.30 for kept in ncc_hits):
            continue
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
    return ncc_hits[:8]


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
    ocr_hits, ocr_text_boxes = _extract_crystal_ocr_hits(ocr_tokens)

    b_clean = (gray < 158).astype(np.uint8) * 255
    b_clean = _strip_all_red_pink_ink(b_clean, bgr)
    fimg = cv2.GaussianBlur(b_clean.astype(np.float32) / 255.0, (5, 5), 1.0)

    raw_ncc = _run_crystal_ncc_search(b_clean, fimg, tpl2, tpl3, ocr_text_boxes, ic_boxes_xyxy)
    ncc_hits = _nms_and_fuse_crystal_ncc(raw_ncc, ocr_hits)

    strong_ocr = [oh for oh in ocr_hits if oh["kind"] in ("freq_value", "refdes_strong")]
    top_ncc = ncc_hits[0]["combined_score"] if ncc_hits else 0.0
    is_candidate = bool(
        (
            ncc_hits
            and (
                ncc_hits[0]["combined_score"] >= 0.72
                or (ncc_hits[0]["ncc_score"] >= 0.62 and ncc_hits[0]["nearby_ocr"])
            )
        )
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


def _extract_vision_detections(
    vres: Any,
) -> Tuple[
    List[Dict[str, Any]],
    List[Element],
    Counter[str],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    """Serialize YOLOv11n-pose outputs into JSON records, `Element` objects, and mark lists."""
    det_records: List[Dict[str, Any]] = []
    elems: List[Element] = []
    class_counts: Counter[str] = Counter()
    if vres is None:
        return det_records, elems, class_counts, [], [], []

    for idx, d in enumerate(vres.detections):
        class_counts[d.comp_type] += 1
        kpts = [
            {
                "name": kp.name,
                "x": round(float(kp.x), 1),
                "y": round(float(kp.y), 1),
                "conf": round(float(kp.conf), 3),
            }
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
        {
            "x": round(float(j.x), 1),
            "y": round(float(j.y), 1),
            "confidence": round(float(j.confidence), 4),
            "bbox": [int(v) for v in j.bbox],
        }
        for j in vres.junctions
    ]
    crossings = [
        {
            "x": round(float(c.x), 1),
            "y": round(float(c.y), 1),
            "confidence": round(float(c.confidence), 4),
            "bbox": [int(v) for v in c.bbox],
        }
        for c in vres.crossings
    ]
    cap_plus_marks = [
        {
            "x": round(float(p.x), 1),
            "y": round(float(p.y), 1),
            "confidence": round(float(p.confidence), 4),
            "bbox": [int(v) for v in p.bbox],
        }
        for p in getattr(vres, "cap_plus_marks", [])
    ]
    return det_records, elems, class_counts, junctions, crossings, cap_plus_marks


def _seed_missing_catalog_ics(
    elems: List[Element],
    catalog_ics_local: Sequence[Dict[str, Any]],
) -> None:
    """Seed any cataloged IC/op-amp missing from this tile's single-tile YOLO pass."""
    for c_idx, cic in enumerate(catalog_ics_local):
        cbx, cby, cbw, cbh = [int(v) for v in cic["bbox"]]
        c_xyxy = (cbx, cby, cbx + cbw, cby + cbh)
        matched = any(
            el.comp_type in ("ic", "opamp")
            and _rect_iou(
                c_xyxy,
                (el.bbox[0], el.bbox[1], el.bbox[0] + el.bbox[2], el.bbox[1] + el.bbox[3]),
            )
            >= 0.25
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


def _build_ic_pin_record(
    el: Element,
    p: Any,
    img_w: int,
    img_h: int,
) -> Dict[str, Any]:
    """Format one harvested IC/op-amp pin with port coordinates and bounding box."""
    _, _, ew, eh = [int(v) for v in el.bbox]
    out_off = 8.0 if el.comp_type == "ic" else 6.0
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

    return {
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


def _harvest_ic_elements_and_pins(
    gray: np.ndarray,
    binary: np.ndarray,
    bgr: np.ndarray,
    elems: List[Element],
    ocr_tokens: Sequence[Any],
    img_w: int,
    img_h: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run `enrich_ic_elements_with_pins` and collect serialized IC elements & pin records."""
    if not any(el.comp_type in ("ic", "opamp", "opamp2") for el in elems):
        return [], []

    try:
        enrich_ic_elements_with_pins(gray, binary, elems, ocr_tokens=ocr_tokens, bgr=bgr)
    except Exception:
        pass

    ic_elements_out: List[Dict[str, Any]] = []
    ic_pin_candidates: List[Dict[str, Any]] = []
    for el in elems:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        raw_pins = (el.ic.ic_pins if el.ic is not None else None) or []
        ex, ey, ew, eh = [int(v) for v in el.bbox]
        el_pins_clean = [_build_ic_pin_record(el, p, img_w, img_h) for p in raw_pins]
        ic_pin_candidates.extend(el_pins_clean)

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
    return ic_elements_out, ic_pin_candidates


def _summarize_harvest_doc(tile_id: str, doc: Dict[str, Any]) -> Dict[str, Any]:
    """Extract compact per-tile harvest metrics from an `auto_labels/<tile_id>.json` dict."""
    cm = doc.get("crystal_mining", {})
    ic_elems = doc.get("ic_elements", [])
    ic_pins = doc.get("ic_pin_candidates", [])
    return {
        "tile_id": tile_id,
        "detection_count": len(doc.get("detections", [])),
        "junction_count": len(doc.get("junctions", [])),
        "crossing_count": len(doc.get("crossings", [])),
        "cap_plus_count": len(doc.get("cap_plus_marks", [])),
        "ic_enriched_count": len([e for e in ic_elems if e["comp_type"] == "ic"]),
        "opamp_enriched_count": len([e for e in ic_elems if e["comp_type"] in ("opamp", "opamp2")]),
        "ic_pin_count": len(ic_pins),
        "circled_badge_pin_count": sum(1 for p in ic_pins if p.get("badge_radius") is not None),
        "is_crystal_candidate": bool(cm.get("is_crystal_candidate", False)),
        "tile_crystal_score": float(cm.get("tile_crystal_score", 0.0)),
        "crystal_ncc_count": len(cm.get("ncc_matches", [])),
        "crystal_ocr_hits": [h["text"] for h in cm.get("ocr_hits", [])],
        "crystal_mining": cm,
        "class_counts": doc.get("class_counts", {}),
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
    det_records, elems, class_counts, junctions, crossings, cap_plus_marks = (
        _extract_vision_detections(vres)
    )

    # 2. OCR tokens (reused by both IC pin extractor and crystal miner)
    try:
        ocr_tokens, _ = extract_ocr_tokens(gray, binary, bgr=bgr)
    except Exception:
        ocr_tokens = []

    # 3. Seed cataloged ICs/op-amps & harvest IC/op-amp pins
    _seed_missing_catalog_ics(elems, catalog_ics_local)
    ic_elements_out, ic_pin_candidates = _harvest_ic_elements_and_pins(
        gray, binary, bgr, elems, ocr_tokens, img_w, img_h
    )

    # 4. Crystal / ceramic-filter template + OCR miner
    ic_boxes_xyxy = [
        (el["bbox"][0], el["bbox"][1], el["bbox"][0] + el["bbox"][2], el["bbox"][1] + el["bbox"][3])
        for el in ic_elements_out
    ]
    for cic in catalog_ics_local:
        bx, by, bw, bh = cic["bbox"]
        ic_boxes_xyxy.append((bx, by, bx + bw, by + bh))

    crystal_info = _mine_crystals_on_tile(
        bgr, gray, ocr_tokens, ic_boxes_xyxy, _W_TPL_2PIN, _W_TPL_3PIN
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
    return _summarize_harvest_doc(tile_id, label_doc)


class _OcrTokStub:
    """Lightweight OCR token stub reconstructed from cached crystal `ocr_hits`."""

    __slots__ = ("text", "bbox", "confidence")

    def __init__(self, d: Dict[str, Any]) -> None:
        self.text = d["text"]
        self.bbox = d["bbox"]
        self.confidence = d.get("conf", 1.0)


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

    cached_ocr = doc.get("crystal_mining", {}).get("ocr_hits", [])
    tok_stubs = [_OcrTokStub(h) for h in cached_ocr]
    ic_boxes_xyxy = [
        (el["bbox"][0], el["bbox"][1], el["bbox"][0] + el["bbox"][2], el["bbox"][1] + el["bbox"][3])
        for el in doc.get("ic_elements", [])
    ]
    doc["crystal_mining"] = _mine_crystals_on_tile(
        bgr, gray, tok_stubs, ic_boxes_xyxy, _W_TPL_2PIN, _W_TPL_3PIN
    )
    lbl_path.write_text(json.dumps(doc))
    return doc["tile_id"]


# ---------------------------------------------------------------------------
# Gemini Eval Subset Selection
# ---------------------------------------------------------------------------


def _make_gemini_eval_entry(tile: Dict[str, Any], category: str, reason: str) -> Dict[str, Any]:
    return {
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


def _pick_diverse_val_tiles(
    val_tiles: Sequence[Dict[str, Any]],
    chosen_ids: set,
    schem_counts: Counter[str],
    subset: List[Dict[str, Any]],
    *,
    brand: str,
    pred: Callable[[Dict[str, Any]], Any],
    sort_key: Callable[[Dict[str, Any]], Any],
    category: str,
    reason_fn: Callable[[Dict[str, Any]], str],
    limit: int = 1,
    max_per_schem: int = 2,
) -> int:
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
        chosen_ids.add(best["tile_id"])
        subset.append(_make_gemini_eval_entry(best, category, reason_fn(best)))
        schem_counts[best["schematic_id"]] += 1
        added += 1
    return added


def _select_gemini_crystal_tiles(
    val_tiles: Sequence[Dict[str, Any]],
    chosen_ids: set,
    schem_counts: Counter[str],
    subset: List[Dict[str, Any]],
) -> None:
    """Pick crystal / ceramic-filter anchor tiles across Toshiba, Yamaha, and Pioneer."""
    _pick_diverse_val_tiles(
        val_tiles,
        chosen_ids,
        schem_counts,
        subset,
        brand="toshiba",
        pred=lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        sort_key=lambda t: (
            any("Z101" in s.upper() or "10.7" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            any("T103" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            any("Z102" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            t.get("tile_crystal_score", 0.0),
        ),
        category="crystal_ceramic_filter",
        reason_fn=lambda t: f"Toshiba crystal/ceramic filter tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=3,
        max_per_schem=3,
    )
    _pick_diverse_val_tiles(
        val_tiles,
        chosen_ids,
        schem_counts,
        subset,
        brand="yamaha",
        pred=lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        sort_key=lambda t: (
            any("CF" in s.upper() for s in t.get("crystal_ocr_hits", [])),
            t.get("tile_crystal_score", 0.0),
            t.get("detection_count", 0),
        ),
        category="crystal_ceramic_filter",
        reason_fn=lambda t: f"Yamaha ceramic filter tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=1,
        max_per_schem=2,
    )
    _pick_diverse_val_tiles(
        val_tiles,
        chosen_ids,
        schem_counts,
        subset,
        brand="pioneer",
        pred=lambda t: t.get("is_crystal_candidate") or t.get("has_crystal_hint"),
        sort_key=lambda t: (
            t.get("tile_crystal_score", 0.0),
            t.get("has_crystal_hint", False),
            t.get("detection_count", 0),
        ),
        category="crystal_ceramic_filter",
        reason_fn=lambda t: f"Pioneer ceramic filter / RF-IF tile (OCR={t.get('crystal_ocr_hits', [])[:4]}, score={t.get('tile_crystal_score', 0):.2f})",
        limit=1,
        max_per_schem=2,
    )


def _select_gemini_ic_opamp_tiles(
    val_tiles: Sequence[Dict[str, Any]],
    chosen_ids: set,
    schem_counts: Counter[str],
    subset: List[Dict[str, Any]],
) -> None:
    """Pick DIP IC (2/brand) and triangular op-amp (1-2/brand) val tiles."""
    for brand in ("pioneer", "toshiba", "yamaha"):
        _pick_diverse_val_tiles(
            val_tiles,
            chosen_ids,
            schem_counts,
            subset,
            brand=brand,
            pred=lambda t: t["has_ic"],
            sort_key=lambda t: (
                t.get("ic_pin_count", 0) >= 8,
                t.get("ic_pin_count", 0),
                min(t.get("detection_count", 0), 40),
            ),
            category="dip_ic",
            reason_fn=lambda t, b=brand: f"{b.title()} full DIP IC tile ({t['ic_count']} ICs, {t.get('ic_pin_count', 0)} harvested pins)",
            limit=2,
            max_per_schem=1,
        )

    for brand, lim in (("pioneer", 2), ("toshiba", 1), ("yamaha", 1)):
        _pick_diverse_val_tiles(
            val_tiles,
            chosen_ids,
            schem_counts,
            subset,
            brand=brand,
            pred=lambda t: t["has_opamp"] and not t["has_ic"],
            sort_key=lambda t: (
                t.get("circled_badge_pin_count", 0) > 0,
                t.get("ic_pin_count", 0),
                t.get("detection_count", 0),
            ),
            category="opamp_triangle",
            reason_fn=lambda t, b=brand: f"{b.title()} triangular op-amp tile ({t['opamp_count']} op-amps, {t.get('ic_pin_count', 0)} pins)",
            limit=lim,
            max_per_schem=2,
        )


def _select_gemini_dense_tiles(
    val_tiles: Sequence[Dict[str, Any]],
    chosen_ids: set,
    schem_counts: Counter[str],
    subset: List[Dict[str, Any]],
) -> None:
    """Top up each brand (7 Pioneer, 7 Toshiba, 6 Yamaha) with dense transistor/passive tiles."""
    brand_targets = {"pioneer": 7, "toshiba": 7, "yamaha": 6}
    for brand, target_n in brand_targets.items():
        need = max(0, target_n - sum(1 for x in subset if x["brand"] == brand))
        if need > 0:
            _pick_diverse_val_tiles(
                val_tiles,
                chosen_ids,
                schem_counts,
                subset,
                brand=brand,
                pred=lambda t: not t["has_ic"] and not t["has_opamp"],
                sort_key=lambda t: (
                    t.get("transistor_count", 0) >= 2,
                    t.get("transistor_count", 0) + t.get("rare_count", 0),
                    t.get("detection_count", 0),
                ),
                category="dense_transistor_passive",
                reason_fn=lambda t, b=brand: f"{b.title()} dense transistor/passive tile ({t.get('detection_count', 0)} dets, {t.get('transistor_count', 0)} transistors)",
                limit=need,
                max_per_schem=2,
            )
            need2 = max(0, target_n - sum(1 for x in subset if x["brand"] == brand))
            if need2 > 0:
                _pick_diverse_val_tiles(
                    val_tiles,
                    chosen_ids,
                    schem_counts,
                    subset,
                    brand=brand,
                    pred=lambda t: True,
                    sort_key=lambda t: (
                        t.get("transistor_count", 0) + t.get("rare_count", 0),
                        t.get("detection_count", 0),
                    ),
                    category="dense_circuit",
                    reason_fn=lambda t, b=brand: f"{b.title()} dense circuit tile ({t.get('detection_count', 0)} dets)",
                    limit=need2,
                    max_per_schem=2,
                )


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
    schem_counts: Counter[str] = Counter()

    _select_gemini_crystal_tiles(val_tiles, chosen_ids, schem_counts, subset)
    _select_gemini_ic_opamp_tiles(val_tiles, chosen_ids, schem_counts, subset)
    _select_gemini_dense_tiles(val_tiles, chosen_ids, schem_counts, subset)

    if len(subset) < TARGET_GEMINI_EVAL_TILES:
        rem = [t for t in val_tiles if t["tile_id"] not in chosen_ids]
        rem.sort(key=lambda t: (t["has_ic"], t["has_opamp"], t.get("detection_count", 0)), reverse=True)
        for c in rem[: TARGET_GEMINI_EVAL_TILES - len(subset)]:
            chosen_ids.add(c["tile_id"])
            subset.append(
                _make_gemini_eval_entry(
                    c, "dense_circuit", f"Held-out val circuit tile ({c.get('detection_count', 0)} dets)"
                )
            )

    return subset[:TARGET_GEMINI_EVAL_TILES]


# ---------------------------------------------------------------------------
# Phase 3 Serialization: Harvest Tasks, Crystal Candidates & Manifest
# ---------------------------------------------------------------------------


def _prepare_harvest_tasks(
    plan_doc: Dict[str, Any],
    catalog_doc: Dict[str, Any],
    out_dir: Path,
    force: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Load cached auto_label summaries and build pending worker task dicts."""
    ic_by_id: Dict[str, Dict[str, Any]] = {}
    for sdata in catalog_doc["sheets"].values():
        for ic in sdata["ics"]:
            ic_by_id[ic["ic_id"]] = ic

    tasks: List[Dict[str, Any]] = []
    cached_summaries: Dict[str, Dict[str, Any]] = {}

    for tile in plan_doc["tiles"]:
        tid = tile["tile_id"]
        lbl_path = out_dir / tile["auto_label_path"]
        if lbl_path.is_file() and not force:
            cached_summaries[tid] = _summarize_harvest_doc(tid, json.loads(lbl_path.read_text()))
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
    return tasks, cached_summaries


def _merge_harvest_summaries_and_crystals(
    tiles: Sequence[Dict[str, Any]],
    summaries: Dict[str, Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int, int, int, Counter[str]]:
    """Attach harvest metrics onto each tile record and aggregate crystal candidates & totals."""
    crystal_cands_list: List[Dict[str, Any]] = []
    total_dets = 0
    total_ic_pins = 0
    total_circled_pins = 0
    global_class_counts: Counter[str] = Counter()

    for tile in tiles:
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
    return crystal_cands_list, total_dets, total_ic_pins, total_circled_pins, global_class_counts


def _build_crystal_candidates_doc(crystal_cands_list: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "version": "1.0.0",
        "templates": {
            "2pin_ref": str(CRYSTAL_2PIN_REF_PATH),
            "3pin_ref": str(CRYSTAL_3PIN_REF_PATH),
        },
        "total_candidate_tiles": len(crystal_cands_list),
        "by_brand": dict(Counter(c["brand"] for c in crystal_cands_list)),
        "by_split": dict(Counter(c["split"] for c in crystal_cands_list)),
        "total_ncc_matches": sum(len(c["ncc_matches"]) for c in crystal_cands_list),
        "candidates": list(crystal_cands_list),
    }


def _build_harvest_manifest(
    plan_doc: Dict[str, Any],
    crystal_cands_list: Sequence[Dict[str, Any]],
    gemini_subset: Sequence[Dict[str, Any]],
    total_dets: int,
    total_ic_pins: int,
    total_circled_pins: int,
    global_class_counts: Counter[str],
) -> Dict[str, Any]:
    tiles = plan_doc["tiles"]
    by_brand: Dict[str, Dict[str, int]] = {}
    for b in ("pioneer", "toshiba", "yamaha"):
        bt = [t for t in tiles if t["brand"] == b]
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
        st = [t for t in tiles if t["schematic_id"] == sid]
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

    return {
        "dataset_name": "tiles_1000_overlapping_ic_safe_v1",
        "version": "1.0.0",
        "target_overlap": TARGET_OVERLAP,
        "total_tiles": len(tiles),
        "train_tiles": sum(1 for t in tiles if t["split"] == "train"),
        "val_tiles": sum(1 for t in tiles if t["split"] == "val"),
        "gemini_eval_subset_count": len(gemini_subset),
        "summary": {
            "total_schematics": len(ALL_14_SCANS),
            "ic_tiles": sum(1 for t in tiles if t["has_ic"]),
            "opamp_tiles": sum(1 for t in tiles if t["has_opamp"]),
            "ic_or_opamp_tiles": sum(1 for t in tiles if t["has_ic"] or t["has_opamp"]),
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
        "gemini_eval_subset": list(gemini_subset),
        "tiles": tiles,
    }


# ---------------------------------------------------------------------------
# Phase 4 Verification Checks & Report Serialization
# ---------------------------------------------------------------------------


def _verify_counts_and_files(
    out_dir: Path,
    tiles: Sequence[Dict[str, Any]],
) -> Tuple[List[str], set]:
    """Verify exact tile count, PNG/auto_label presence, and 14-schematic coverage."""
    errors: List[str] = []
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

    present_schems = {t["schematic_id"] for t in tiles}
    expected_schems = {s.schematic_id for s in ALL_14_SCANS}
    if present_schems != expected_schems:
        errors.append(f"Missing schematics: {sorted(expected_schems - present_schems)}")
    return errors, present_schems


def _verify_ic_safety(
    tiles: Sequence[Dict[str, Any]],
    catalog: Dict[str, Any],
) -> Tuple[List[str], Dict[str, Any]]:
    """Verify ZERO split ICs and border margin compliance across all tiles."""
    split_ic_violations: List[Dict[str, Any]] = []
    margin_violations: List[Dict[str, Any]] = []
    all_included_margins: List[int] = []
    total_ic_tile_checks = 0
    total_included_ic_instances = 0

    for tile in tiles:
        sdata = catalog["sheets"][tile["schematic_id"]]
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

    errors: List[str] = []
    if split_ic_violations:
        errors.append(f"SPLIT IC VIOLATIONS: {len(split_ic_violations)} (e.g. {split_ic_violations[:3]})")
    if margin_violations:
        errors.append(f"IC MARGIN VIOLATIONS: {len(margin_violations)} (e.g. {margin_violations[:3]})")

    ic_safety = {
        "catalog_total_ics": catalog["total_ics"],
        "catalog_total_opamps": catalog["total_opamps"],
        "total_ic_tile_checks": total_ic_tile_checks,
        "total_included_ic_instances": total_included_ic_instances,
        "split_ic_violations": len(split_ic_violations),
        "margin_violations": len(margin_violations),
        "min_ic_margin_px": int(min(all_included_margins)) if all_included_margins else None,
        "p10_ic_margin_px": round(float(np.percentile(all_included_margins, 10)), 1) if all_included_margins else None,
        "median_ic_margin_px": round(float(np.median(all_included_margins)), 1) if all_included_margins else None,
    }
    return errors, ic_safety


def _verify_leakage(
    tiles: Sequence[Dict[str, Any]],
    tiles_by_sheet: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[str], Dict[str, int]]:
    """Verify ZERO Golden Eval spatial/SHA-256 leakage and ZERO train/val spatial overlap."""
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

    train_val_overlaps = 0
    for stiles in tiles_by_sheet.values():
        trs = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles if t["split"] == "train"]
        vas = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles if t["split"] == "val"]
        for tr in trs:
            for va in vas:
                if _rect_intersects(tr, va):
                    train_val_overlaps += 1

    errors: List[str] = []
    if golden_spatial_leaks > 0:
        errors.append(f"GOLDEN EVAL SPATIAL LEAKAGE: {golden_spatial_leaks} overlaps!")
    if golden_sha_leaks > 0:
        errors.append(f"GOLDEN EVAL SHA-256 LEAKAGE: {golden_sha_leaks} collisions!")
    if train_val_overlaps > 0:
        errors.append(f"TRAIN/VAL SPATIAL LEAKAGE: {train_val_overlaps} overlapping pairs!")

    leakage_checks = {
        "golden_spatial_overlaps": golden_spatial_leaks,
        "golden_sha256_collisions": golden_sha_leaks,
        "train_val_spatial_overlaps": train_val_overlaps,
    }
    return errors, leakage_checks


def _build_verification_report(
    manifest: Dict[str, Any],
    crystals: Dict[str, Any],
    present_schems: set,
    errors: Sequence[str],
    ic_safety: Dict[str, Any],
    leakage_checks: Dict[str, int],
    overlap_stats: Dict[str, Any],
) -> Dict[str, Any]:
    tiles = manifest["tiles"]
    gsub = manifest.get("gemini_eval_subset", [])
    return {
        "passed": len(errors) == 0,
        "errors": list(errors),
        "tile_counts": {
            "total": len(tiles),
            "train": manifest["train_tiles"],
            "val": manifest["val_tiles"],
            "gemini_eval_subset": len(gsub),
            "schematics_covered": len(present_schems),
        },
        "ic_safety": ic_safety,
        "leakage_checks": leakage_checks,
        "overlap_stats": overlap_stats,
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
