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
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2  # noqa: F401
import numpy as np  # noqa: F401
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models import CVOptions  # noqa: F401
from backend.ocr.extract import extract_ocr_tokens  # noqa: F401
from backend.recognition.core.types import Element  # noqa: F401
from backend.recognition.ic.frame_snap import (  # noqa: F401
    _fit_opamp_triangle_geom,
    has_valid_ic_frame,
    snap_ic_bbox_to_frame,
)
from backend.recognition.ic.nn_pins import (  # noqa: F401
    _strip_chromatic_red_pink,
    enrich_ic_elements_with_pins,
)
from backend.recognition.stages.s1_scan import (  # noqa: F401
    _preprocess_vintage_image,
    detect_page_orientation_90,
    rotate_image_ccw,
)
from backend.vision_model.detector import VisionDetector, get_detector
from backend.vision_model.schema import CLASS_NAMES, ID_TO_CLASS, VisionDetection  # noqa: F401
from backend.vision_model.tiler import (
    LargeSheetTilePlan,  # noqa: F401
    TileWindow,  # noqa: F401
    _build_lowres_activity_maps,  # noqa: F401
    _rect_mean_from_integral,  # noqa: F401
    detect_large_schematic_tiled,
    detect_non_circuit_blocks,
)
from training.pipeline.golden_eval import load_golden_exclusions

from training.datagen.extract_tiles_geometry import (
    GOLDEN_SAFETY_PAD_PX,
    IC_EXCL_PAD_PX,
    TARGET_OVERLAP,
    _binarize_tile_fast,
    _build_golden_rects,
    _build_grid_plan,
    _compute_neighbor_overlap_stats,
    _compute_overlapping_grid_axes,
    _ic_excl_box,
    _ic_min_margin_in_tile,
    _include_req_minimal,
    _load_upright_and_work_image,
    _rect_area,
    _rect_contains,
    _rect_inter_area,
    _rect_intersects,
    _rect_iou,
    _required_ic_box,
    _required_ic_margin,
    _trim_away_from_rect,
    _work_to_native_xyxy,
    has_valid_opamp_triangle,
    resolve_ic_and_golden_safe_window,
)
from training.datagen.extract_tiles_io import (
    ALL_14_SCANS,
    CRYSTAL_2PIN_REF_PATH,
    CRYSTAL_3PIN_REF_PATH,
    CRYSTAL_HINT_NATIVE_RECTS,
    DEFAULT_OUT_DIR,
    PER_SCAN_VAL_QUOTA,
    SCAN_BY_ID,
    TARGET_GEMINI_EVAL_TILES,
    TARGET_TOTAL_TILES,
    TARGET_TRAIN_TILES,
    TARGET_VAL_TILES,
    ScanSpec,
    _CRYSTAL_FREQ_RE,
    _CRYSTAL_REFDES_STRONG_RE,
    _CRYSTAL_REFDES_WEAK_RE,
    _W_DETECTOR,
    _W_OPTS,
    _W_TPL_2PIN,
    _W_TPL_3PIN,
    _build_crystal_candidates_doc,
    _build_crystal_templates,
    _build_harvest_manifest,
    _build_verification_report,
    _c2_env,
    _c3_env,
    _harvest_one_tile,
    _has_hollow_crystal_rect,
    _init_harvest_worker,
    _merge_harvest_summaries_and_crystals,
    _merge_ic_candidates,
    _mine_crystals_on_tile,
    _prepare_harvest_tasks,
    _refine_crystals_one_tile,
    _refine_ic_catalog_on_sheet,
    _save_sliced_tile_pngs,
    _select_gemini_eval_subset,
    _sha256_file,
    _strip_all_red_pink_ink,
    _verify_counts_and_files,
    _verify_ic_safety,
    _verify_leakage,
)

# Re-disable PIL decompression bomb cap AFTER importing backend scan helpers
Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------------------
# Phase 1: Full-Sheet IC / Op-Amp Catalog
# ---------------------------------------------------------------------------


def _collect_sheet_ic_candidates(
    res_a: Any,
    res_b: Any,
) -> Tuple[
    List[Dict[str, Any]],
    List[Tuple[float, float, float, float, str, float]],
    List[List[Any]],
]:
    """Extract raw IC/op-amp candidates, non-IC discrete boxes, and compact Pass-A records."""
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
            all_other_dets.append(
                (float(bx), float(by), float(bx + bw), float(by + bh), det.comp_type, float(det.confidence))
            )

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
    return raw_ic_cands, all_other_dets, compact_dets


def _catalog_single_sheet(
    spec: ScanSpec,
    detector: VisionDetector,
    sheet_cache: Path,
) -> Tuple[Dict[str, Any], int, int]:
    """Run Pass-A + macro Pass-B detection and IC frame refinement on one scan."""
    t0 = time.perf_counter()
    work_bgr, native_w, native_h, rot_ccw = _load_upright_and_work_image(spec)
    work_h, work_w = work_bgr.shape[:2]

    # Pass A: Standard 33%-overlapping full-sheet detection
    plan_a = _build_grid_plan(work_bgr, spec.base_tile_size, TARGET_OVERLAP, skip_empty=True)
    res_a, _ = detect_large_schematic_tiled(
        work_bgr, detector, plan=plan_a, conf_threshold=0.22, batch_size=8
    )
    non_circuit_blocks = detect_non_circuit_blocks(plan_a, res_a)

    # Pass B: Macro-scale IC rescue pass (1.65x tile size, 45% overlap) for giant DIP ICs
    macro_tile = min(2304, int(round((spec.base_tile_size * 1.65) / 16.0)) * 16)
    plan_b = _build_grid_plan(work_bgr, macro_tile, 0.45, skip_empty=True)
    res_b, _ = detect_large_schematic_tiled(
        work_bgr, detector, plan=plan_b, conf_threshold=0.24, batch_size=8
    )

    raw_ic_cands, all_other_dets, compact_dets = _collect_sheet_ic_candidates(res_a, res_b)
    merged_cands = _merge_ic_candidates(raw_ic_cands, work_w, work_h)
    ic_entries = _refine_ic_catalog_on_sheet(
        work_bgr, merged_cands, all_other_dets, non_circuit_blocks, spec, native_w, native_h
    )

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

    n_ic = sum(1 for x in ic_entries if x["comp_type"] == "ic")
    n_op = sum(1 for x in ic_entries if x["comp_type"] == "opamp")
    dt = time.perf_counter() - t0
    print(
        f"[catalog] {spec.schematic_id:16s} ({work_w}x{work_h}, grid={len(active_grid):3d}, "
        f"macro={plan_b.active_count:2d}) -> {n_ic:2d} ICs, {n_op:2d} opamps, "
        f"{len(compact_dets):4d} dets [{dt:.1f}s]",
        flush=True,
    )

    del work_bgr
    gc.collect()
    return {k: v for k, v in sheet_record.items() if k != "pass_a_detections"}, n_ic, n_op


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

        sheet_summary, n_ic, n_op = _catalog_single_sheet(spec, detector, sheet_cache)
        catalog_sheets[spec.schematic_id] = sheet_summary
        total_ics += n_ic
        total_opamps += n_op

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
# Phase 2: Candidate Window Generation, Stratified Split & Slicing
# ---------------------------------------------------------------------------


def _score_candidate_window(
    w_xyxy: Tuple[int, int, int, int],
    inc_ids: List[str],
    row: int,
    col: int,
    origin: str,
    *,
    spec: ScanSpec,
    dets: Sequence[Sequence[Any]],
    ic_by_id: Dict[str, Dict[str, Any]],
    non_circuit: Sequence[Tuple[int, int, int, int]],
    work_w: int,
    work_h: int,
    native_w: int,
    native_h: int,
) -> Optional[Dict[str, Any]]:
    """Score one IC-safe / golden-safe tile window; return None for blank/legend tiles."""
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

    if comp_total < 3 and n_ic == 0 and n_op == 0:
        return None

    tile_area = max(1.0, _rect_area(w_xyxy))
    nc_area = sum(_rect_inter_area(w_xyxy, ncb) for ncb in non_circuit)
    if (nc_area / tile_area) >= 0.65 and comp_total < 6 and n_ic == 0 and n_op == 0:
        return None

    nat_xyxy = _work_to_native_xyxy(w_xyxy, spec.work_scale, native_w, native_h)
    hints = CRYSTAL_HINT_NATIVE_RECTS.get(spec.schematic_id, [])
    has_crystal_hint = any(
        _rect_contains(nat_xyxy, h) or (_rect_inter_area(nat_xyxy, h) / max(1.0, _rect_area(h)) >= 0.75)
        for h in hints
    )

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


def _rescue_uncovered_ics(
    spec: ScanSpec,
    ics: Sequence[Dict[str, Any]],
    covered_ic_ids: set,
    golden_work_rects: Sequence[Tuple[int, int, int, int]],
    golden_native_rects: Sequence[Tuple[int, int, int, int]],
    work_w: int,
    work_h: int,
    native_w: int,
    native_h: int,
    score_fn: Any,
) -> List[Dict[str, Any]]:
    """Create forced-inclusion windows for any non-golden cataloged IC/op-amp missed by the grid."""
    rescued: List[Dict[str, Any]] = []
    for ic in ics:
        iid = ic["ic_id"]
        if iid in covered_ic_ids:
            continue
        ix0, iy0, ix1, iy1 = [int(v) for v in ic["work_xyxy"]]
        req = _required_ic_box((ix0, iy0, ix1, iy1), work_w, work_h)
        if any(_rect_intersects(req, gr) for gr in golden_work_rects):
            continue
        icx, icy = 0.5 * (ix0 + ix1), 0.5 * (iy0 + iy1)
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
        rec = score_fn(w_xyxy, inc_ids, -1, -1, "ic_rescue")
        if rec is not None:
            rescued.append(rec)
            covered_ic_ids.update(inc_ids)
    return rescued


def _generate_sheet_slice_candidates(
    spec: ScanSpec,
    sc: Dict[str, Any],
    excl_by_schem: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Generate deduplicated 33%-overlapping IC-safe & golden-safe candidate windows for one scan."""
    work_w, work_h = int(sc["work_size"][0]), int(sc["work_size"][1])
    native_w, native_h = int(sc["native_size"][0]), int(sc["native_size"][1])
    ics = sc["ics"]
    ic_by_id = {ic["ic_id"]: ic for ic in ics}
    dets = sc["pass_a_detections"]
    non_circuit = [tuple(int(v) for v in r) for r in sc["non_circuit_blocks"]]
    golden_native_rects, golden_work_rects = _build_golden_rects(
        excl_by_schem.get(spec.rel_path, []), spec.work_scale, work_w, work_h
    )

    meta = {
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

    def _score(w_xyxy: Tuple[int, int, int, int], inc_ids: List[str], r: int, c: int, origin: str) -> Optional[Dict[str, Any]]:
        return _score_candidate_window(
            w_xyxy,
            inc_ids,
            r,
            c,
            origin,
            spec=spec,
            dets=dets,
            ic_by_id=ic_by_id,
            non_circuit=non_circuit,
            work_w=work_w,
            work_h=work_h,
            native_w=native_w,
            native_h=native_h,
        )

    xs, ys, tw, th, _ = _compute_overlapping_grid_axes(work_w, work_h, spec.slice_tile_size, TARGET_OVERLAP)
    solved_windows: List[Dict[str, Any]] = []
    covered_ic_ids: set = set()

    for r_idx, y0 in enumerate(ys):
        y1 = min(work_h, y0 + th)
        for c_idx, x0 in enumerate(xs):
            x1 = min(work_w, x0 + tw)
            solved = resolve_ic_and_golden_safe_window(
                (x0, y0, x1, y1),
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
            rec = _score(w_xyxy, inc_ids, r_idx, c_idx, "grid_33pct")
            if rec is not None:
                solved_windows.append(rec)
                covered_ic_ids.update(inc_ids)

    solved_windows.extend(
        _rescue_uncovered_ics(
            spec,
            ics,
            covered_ic_ids,
            golden_work_rects,
            golden_native_rects,
            work_w,
            work_h,
            native_w,
            native_h,
            _score,
        )
    )

    # Deduplicate near-identical shifted windows (IoU >= 0.84)
    solved_windows.sort(key=lambda d: (-d["richness_score"], -d["comp_count"]))
    deduped: List[Dict[str, Any]] = []
    for cand in solved_windows:
        cr = tuple(cand["work_xyxy"])
        if any(_rect_iou(cr, tuple(kept["work_xyxy"])) >= 0.84 for kept in deduped):
            continue
        deduped.append(cand)

    print(
        f"[slice-plan] {spec.schematic_id:16s}: {len(deduped):3d} valid IC-safe circuit tiles "
        f"(IC tiles={sum(1 for d in deduped if d['has_ic']):2d}, "
        f"opamp tiles={sum(1 for d in deduped if d['has_opamp']):2d}, "
        f"ICs covered={len(covered_ic_ids)}/{len(ics)})",
        flush=True,
    )
    return meta, deduped


def _select_val_tiles_for_sheet(
    sid: str,
    pool: List[Dict[str, Any]],
    quota: int,
) -> List[Dict[str, Any]]:
    """Seed val with diverse anchors (crystal -> IC -> opamp) then grow contiguously to minimize seam loss."""
    chosen: List[Dict[str, Any]] = []

    def _seam_cost(cand: Dict[str, Any], already: List[Dict[str, Any]]) -> int:
        cr = tuple(cand["work_xyxy"])
        blocked = 0
        for other in pool:
            if other is cand or other in already:
                continue
            orr = tuple(other["work_xyxy"])
            if _rect_intersects(cr, orr) and not any(
                _rect_intersects(tuple(a["work_xyxy"]), orr) for a in already
            ):
                blocked += 1
        return blocked

    def _pick_one(filter_fn: Any, prefer_adjacent: bool = True) -> bool:
        avail = [c for c in pool if c not in chosen and filter_fn(c)]
        if not avail:
            return False

        def _key(c: Dict[str, Any]) -> Tuple[float, ...]:
            cr = tuple(c["work_xyxy"])
            adj = (
                1.0
                if (prefer_adjacent and chosen and any(_rect_intersects(cr, tuple(a["work_xyxy"])) for a in chosen))
                else 0.0
            )
            sc = _seam_cost(c, chosen)
            return (adj, 1.0 if c["has_crystal_hint"] else 0.0, float(c["richness_score"]) - 8.0 * sc)

        chosen.append(max(avail, key=_key))
        return True

    # 1) Crystal hint anchor (e.g. Z101 & T103 on toshiba_sa725)
    if sid == "toshiba_sa725":
        for h_rect in CRYSTAL_HINT_NATIVE_RECTS.get(sid, []):
            if len(chosen) >= quota:
                break
            _pick_one(
                lambda c, hr=h_rect: _rect_inter_area(tuple(c["native_xyxy"]), hr) / max(1.0, _rect_area(hr)) >= 0.75,
                prefer_adjacent=False,
            )
    elif len(chosen) < quota:
        _pick_one(lambda c: c["has_crystal_hint"], prefer_adjacent=False)

    # 2) One IC anchor (if scan has >= 2 IC tiles so train also keeps ICs)
    if sum(1 for c in pool if c["has_ic"]) >= 2 and len(chosen) < quota:
        _pick_one(lambda c: c["has_ic"], prefer_adjacent=True)

    # 3) One op-amp anchor (if scan has >= 2 opamp tiles)
    if sum(1 for c in pool if c["has_opamp"] and not c["has_ic"]) >= 2 and len(chosen) < quota:
        _pick_one(lambda c: c["has_opamp"], prefer_adjacent=True)

    # 4) Grow remaining val quota contiguously around existing val seeds
    while len(chosen) < quota:
        if not _pick_one(lambda c: True, prefer_adjacent=True):
            break

    return chosen


def _top_up_val_tiles(
    candidates_by_sheet: Dict[str, List[Dict[str, Any]]],
    val_selected: List[Dict[str, Any]],
    val_rects_by_sheet: Dict[str, List[Tuple[int, int, int, int]]],
) -> None:
    """Top up `val_selected` to exact `TARGET_VAL_TILES` if any scan fell short of quota."""
    while len(val_selected) < TARGET_VAL_TILES:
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


def _select_val_tiles(
    candidates_by_sheet: Dict[str, List[Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Tuple[int, int, int, int]]]]:
    """Select exact `TARGET_VAL_TILES` spatially compact held-out validation tiles across all 14 scans."""
    assert sum(PER_SCAN_VAL_QUOTA.values()) == TARGET_VAL_TILES
    val_selected: List[Dict[str, Any]] = []
    val_rects_by_sheet: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)

    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        pool = list(candidates_by_sheet[sid])
        quota = min(PER_SCAN_VAL_QUOTA[sid], max(1, len(pool) // 5))
        for c in _select_val_tiles_for_sheet(sid, pool, quota):
            c["split"] = "val"
            val_selected.append(c)
            val_rects_by_sheet[sid].append(tuple(c["work_xyxy"]))

    _top_up_val_tiles(candidates_by_sheet, val_selected, val_rects_by_sheet)
    assert len(val_selected) == TARGET_VAL_TILES, (
        f"Expected {TARGET_VAL_TILES} val tiles, got {len(val_selected)}"
    )
    return val_selected, val_rects_by_sheet


def _build_disjoint_train_pool(
    candidates_by_sheet: Dict[str, List[Dict[str, Any]]],
    val_rects_by_sheet: Dict[str, List[Tuple[int, int, int, int]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], int]:
    """Exclude any candidate overlapping a chosen val tile (STRICT 0 px train/val leakage)."""
    train_pool_by_sheet: Dict[str, List[Dict[str, Any]]] = {}
    seam_dropped = 0
    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        vrects = val_rects_by_sheet[sid]
        disjoint: List[Dict[str, Any]] = []
        for c in candidates_by_sheet[sid]:
            if c.get("split") == "val":
                continue
            if any(_rect_intersects(tuple(c["work_xyxy"]), vr) for vr in vrects):
                seam_dropped += 1
                continue
            disjoint.append(c)
        train_pool_by_sheet[sid] = disjoint
    return train_pool_by_sheet, seam_dropped


def _select_train_tiles(
    train_pool_by_sheet: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Keep 100% of IC/op-amp/crystal-hint tiles and proportionally fill to exact `TARGET_TRAIN_TILES`."""
    train_selected_by_sheet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    remaining_by_sheet: Dict[str, List[Dict[str, Any]]] = {}

    for spec in ALL_14_SCANS:
        sid = spec.schematic_id
        pool = train_pool_by_sheet[sid]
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
        all_mk = [c for v in train_selected_by_sheet.values() for c in v]
        all_mk.sort(
            key=lambda c: (c["has_ic"], c["has_crystal_hint"], c["has_opamp"], c["richness_score"]),
            reverse=True,
        )
        train_selected_by_sheet = defaultdict(list)
        for c in all_mk[:TARGET_TRAIN_TILES]:
            train_selected_by_sheet[c["schematic_id"]].append(c)
        kept_so_far = TARGET_TRAIN_TILES

    need_more = TARGET_TRAIN_TILES - kept_so_far
    rem_total = sum(len(v) for v in remaining_by_sheet.values())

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
    return train_selected


def _assign_deterministic_tile_ids(
    all_selected: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    """Assign deterministic `tile_id` and output paths grouped by schematic & spatial order."""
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

    return final_records, selected_by_sheet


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

    candidates_by_sheet: Dict[str, List[Dict[str, Any]]] = {}
    sheet_meta: Dict[str, Dict[str, Any]] = {}
    for spec in ALL_14_SCANS:
        sc_path = cache_dir / f"{spec.schematic_id}.json"
        if not sc_path.is_file():
            raise FileNotFoundError(f"Missing Phase-1 cache {sc_path}; run --phase catalog first.")
        meta, deduped = _generate_sheet_slice_candidates(spec, json.loads(sc_path.read_text()), excl_by_schem)
        sheet_meta[spec.schematic_id] = meta
        candidates_by_sheet[spec.schematic_id] = deduped

    total_cands = sum(len(v) for v in candidates_by_sheet.values())
    print(f"[slice-plan] Total valid IC-safe circuit candidate pool across 14 scans: {total_cands}", flush=True)
    if total_cands < TARGET_TOTAL_TILES:
        raise RuntimeError(
            f"Only {total_cands} valid candidates generated (< {TARGET_TOTAL_TILES}); "
            "adjust base_tile_size or sparsity threshold."
        )

    val_selected, val_rects_by_sheet = _select_val_tiles(candidates_by_sheet)
    train_pool_by_sheet, seam_dropped = _build_disjoint_train_pool(candidates_by_sheet, val_rects_by_sheet)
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

    train_selected = _select_train_tiles(train_pool_by_sheet)
    all_selected = train_selected + val_selected
    assert len(train_selected) == TARGET_TRAIN_TILES, f"train={len(train_selected)}"
    assert len(val_selected) == TARGET_VAL_TILES, f"val={len(val_selected)}"
    assert len(all_selected) == TARGET_TOTAL_TILES, f"total={len(all_selected)}"

    final_records, selected_by_sheet = _assign_deterministic_tile_ids(all_selected)
    elapsed_slice = _save_sliced_tile_pngs(
        out_dir, images_dir, selected_by_sheet, final_records, excl_shas, force=force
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
        f"[slice] Saved {len(final_records)} full-IC-safe PNG tiles in {elapsed_slice:.1f}s -> {plan_path}",
        flush=True,
    )
    return plan_doc


# ---------------------------------------------------------------------------
# Phase 3: Parallel Auto-Label Harvest + IC Pins + Crystal Mining
# ---------------------------------------------------------------------------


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
    (out_dir / "auto_labels").mkdir(parents=True, exist_ok=True)

    tasks, cached_summaries = _prepare_harvest_tasks(plan_doc, catalog_doc, out_dir, force)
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

    crystal_cands_list, total_dets, total_ic_pins, total_circled_pins, global_class_counts = (
        _merge_harvest_summaries_and_crystals(plan_doc["tiles"], summaries)
    )
    crystal_path = out_dir / "crystal_candidates.json"
    crystal_path.write_text(json.dumps(_build_crystal_candidates_doc(crystal_cands_list), indent=2))

    gemini_subset = _select_gemini_eval_subset(plan_doc["tiles"])
    gemini_ids = {g["tile_id"] for g in gemini_subset}
    for tile in plan_doc["tiles"]:
        tile["in_gemini_eval_subset"] = tile["tile_id"] in gemini_ids

    manifest = _build_harvest_manifest(
        plan_doc,
        crystal_cands_list,
        gemini_subset,
        total_dets,
        total_ic_pins,
        total_circled_pins,
        global_class_counts,
    )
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
    manifest = json.loads((out_dir / "manifest.json").read_text())
    catalog = json.loads((out_dir / "sheet_ic_catalog.json").read_text())
    crystals = json.loads((out_dir / "crystal_candidates.json").read_text())
    tiles = manifest["tiles"]

    errors, present_schems = _verify_counts_and_files(out_dir, tiles)
    ic_errors, ic_safety = _verify_ic_safety(tiles, catalog)
    errors.extend(ic_errors)

    tiles_by_sheet: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for t in tiles:
        tiles_by_sheet[t["schematic_id"]].append(t)

    leak_errors, leakage_checks = _verify_leakage(tiles, tiles_by_sheet)
    errors.extend(leak_errors)

    overlap_stats = _compute_neighbor_overlap_stats(tiles_by_sheet, len(tiles))

    gsub = manifest.get("gemini_eval_subset", [])
    if len(gsub) != TARGET_GEMINI_EVAL_TILES:
        errors.append(f"Expected {TARGET_GEMINI_EVAL_TILES} gemini_eval_subset tiles, got {len(gsub)}")

    report = _build_verification_report(
        manifest, crystals, present_schems, errors, ic_safety, leakage_checks, overlap_stats
    )
    report_path = out_dir / "verification_report.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if errors:
        raise AssertionError(f"Verification FAILED with {len(errors)} error(s): {errors}")
    print(f"[verify] ALL ASSERTIONS PASSED! Report -> {report_path}", flush=True)
    return report


# ---------------------------------------------------------------------------
# Phase 5: Fast Crystal Refinement & CLI Entrypoint
# ---------------------------------------------------------------------------


def run_phase_refine_crystals(out_dir: Path, workers: int = 8) -> None:
    """Fast (~10s) parallel crystal NCC+regex refinement across all 1,000 cached tiles, then rebuild manifest."""
    plan_doc = json.loads((out_dir / "tile_plan.json").read_text())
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
