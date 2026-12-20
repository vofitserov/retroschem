"""
Storefront Archive Harvester & Self-Labeled OCR Crop Miner (Zero-HITL).

Scans stored Storefront conversion jobs (`data/training_store/` and/or
`data/training_archive/`) where `store_for_training == True`, deduplicates
idempotently by `job_id` and image SHA-256, strictly enforces ZERO pixel
overlap with the Frozen Golden Evaluation Benchmark (`training/golden_eval/manifest.json`
and any caller-provided `exclude_golden_rects`), slices large sheets into
optimal native-scale overlapping tiles (800–1024px) while skipping blank/table
margins, runs the local student pipeline + ERC + Anomaly Miner, stages mined
tiles & 23-class YOLO-pose pseudo-labels, ranks tiles by `anomaly_score`, and
harvests high-confidence physics/consensus OCR crops for CRNN self-training.

Exports:
  - `load_golden_exclusions(...)`
  - `harvest_archive_uploads(...)`
  - `harvest_schematic_tiles(...)`
  - `harvest_hard_negative_tiles(...)`
  - `harvest_self_labeled_ocr_crops(...)`
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from .anomaly_miner import analyze_extraction_anomalies, extract_hard_crop_images
from ..common.geometry import iou_xywh
import logging

_log = logging.getLogger(__name__)


_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE_DIRS: Tuple[Path, ...] = (
    _REPO_ROOT / "data" / "training_store",
    _REPO_ROOT / "data" / "training_archive",
)
DEFAULT_STAGING_ROOT: Path = _REPO_ROOT / "training" / "self_improve_staging"
DEFAULT_GOLDEN_MANIFEST: Path = _REPO_ROOT / "training" / "golden_eval" / "manifest.json"
DEFAULT_GEMINI_OCR_VAL: Path = _REPO_ROOT / "training" / "gemini_ocr_dataset" / "crops_val.jsonl"

# Canonical 23-class mapping (backward-compatible with 20-class IDs 0..19 + 20..22)
YOLO_23_CLASS_TO_ID: Dict[str, int] = {
    "res": 0,
    "cap": 1,
    "polcap": 2,
    "ind": 3,
    "transformer": 4,
    "antenna": 5,
    "diode": 6,
    "zener": 7,
    "npn": 8,
    "pnp": 9,
    "njf": 10,
    "pjf": 11,
    "nmos": 12,
    "pmos": 13,
    "opamp": 14,
    "ic": 15,
    "voltage": 16,
    "gnd": 17,
    "junction": 18,
    "crossing": 19,
    "varres": 20,
    "varcap": 21,
    "cap_plus": 22,
}

# RefDes prefix -> compatible component types for physics-consistent OCR harvesting
_REFDES_PREFIX_COMPAT: Dict[str, Set[str]] = {
    "R": {"res", "varres"},
    "VR": {"varres", "res"},
    "RV": {"varres", "res"},
    "POT": {"varres", "res"},
    "RT": {"res", "varres"},
    "C": {"cap", "polcap", "varcap"},
    "VC": {"varcap", "cap"},
    "TC": {"varcap", "cap"},
    "CT": {"varcap", "cap"},
    "CV": {"varcap", "cap"},
    "L": {"ind", "transformer"},
    "T": {"transformer", "ind"},
    "D": {"diode", "zener"},
    "ZD": {"zener", "diode"},
    "CR": {"diode", "zener"},
    "Q": {"npn", "pnp", "njf", "pjf", "nmos", "pmos", "ic", "opamp"},
    "TR": {"npn", "pnp", "njf", "pjf", "nmos", "pmos"},
    "VT": {"npn", "pnp", "njf", "pjf"},
    "IC": {"ic", "opamp", "opamp2"},
    "U": {"ic", "opamp", "opamp2"},
    "A": {"ic", "opamp", "opamp2"},
    "ANT": {"antenna"},
}

_BRAND_HINTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("pioneer", ("pioneer", "sx550", "sx-550", "360edf")),
    ("yamaha", ("yamaha", "cr620", "cr-620", "2a6e70")),
    ("toshiba", ("toshiba", "sa725", "sa-725")),
)

_IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp")


# ---------------------------------------------------------------------------
# Helpers: Atomic JSON, Hashing, Rect Geometry & Golden Exclusion Loading
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _norm_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def _rects_overlap_strict(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    """Return True iff two [x, y, w, h] rects share >= 1 pixel of overlap."""
    ax, ay, aw, ah = int(a[0]), int(a[1]), int(a[2]), int(a[3])
    bx, by, bw, bh = int(b[0]), int(b[1]), int(b[2]), int(b[3])
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return False
    return (ax < bx + bw) and (bx < ax + aw) and (ay < by + bh) and (by < ay + ah)


def _infer_brand_from_name(name: str) -> Optional[str]:
    low = str(name or "").lower()
    for brand, tokens in _BRAND_HINTS:
        if any(tok in low for tok in tokens):
            return brand
    return None


def load_golden_exclusions(
    manifest_path: Optional[Path] = None,
    extra_rects: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
) -> Dict[str, Any]:
    """
    Load frozen golden evaluation exclusions (image SHA-256s, tile IDs, and
    parent-sheet exclusion rects) from `training/golden_eval/manifest.json`
    merged with any caller-supplied `extra_rects`.
    """
    mpath = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST
    excluded_sha256s: Set[str] = set()
    excluded_tile_ids: Set[str] = set()
    rects_by_key: Dict[str, List[Tuple[int, int, int, int]]] = {}
    explicit_rects_by_key: Dict[str, List[Tuple[int, int, int, int]]] = {}
    parent_sizes_by_key: Dict[str, Tuple[int, int]] = {}
    parent_sha_to_brand: Dict[str, str] = {}
    parent_schematics_by_brand: Dict[str, Dict[str, Any]] = {}
    excluded_ocr_tile_ids: Set[str] = set()

    def _add_rect(target: Dict[str, List[Tuple[int, int, int, int]]], key: str, rect: Sequence[int]) -> None:
        if not key or len(rect) != 4:
            return
        r = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if r[2] <= 0 or r[3] <= 0:
            return
        for k in (key, key.lower(), _norm_key(key)):
            if k:
                target.setdefault(k, []).append(r)

    def _add_parent_size(key: str, size: Sequence[int]) -> None:
        if not key or len(size) != 2:
            return
        sz = (int(size[0]), int(size[1]))
        if sz[0] <= 0 or sz[1] <= 0:
            return
        for k in (key, key.lower(), _norm_key(key)):
            if k:
                parent_sizes_by_key[k] = sz

    if mpath.is_file():
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            data = {}
        parents = data.get("parent_schematics") or {}
        for brand, pinfo in parents.items():
            if not isinstance(pinfo, dict):
                continue
            b_low = str(brand).strip().lower()
            parent_schematics_by_brand[b_low] = dict(pinfo)
            psha = str(pinfo.get("sha256") or "").strip().lower()
            pfile = str(pinfo.get("filename") or "").strip()
            psrc = str(pinfo.get("source_schematic") or "").strip()
            usize = pinfo.get("upright_size")
            if psha:
                parent_sha_to_brand[psha] = b_low
            if isinstance(usize, (list, tuple)) and len(usize) == 2:
                for k in (b_low, psha, pfile, Path(pfile).stem if pfile else "", psrc):
                    _add_parent_size(k, usize)

        excl = data.get("exclusions") or {}
        for sha_key in (excl.get("excluded_image_sha256s") or {}):
            if sha_key:
                excluded_sha256s.add(str(sha_key).strip().lower())
        for tid in (excl.get("all_excluded_tile_ids") or ()):
            if tid:
                excluded_tile_ids.add(str(tid).strip().lower())
                excluded_tile_ids.add(_norm_key(str(tid)))

        for tile in (data.get("tiles") or ()):
            if not isinstance(tile, dict):
                continue
            if tile.get("image_sha256"):
                excluded_sha256s.add(str(tile["image_sha256"]).strip().lower())
            if tile.get("tile_id"):
                excluded_tile_ids.add(str(tile["tile_id"]).strip().lower())
                excluded_tile_ids.add(_norm_key(str(tile["tile_id"])))

        # Brand-indexed parent-sheet rects
        for brand, entries in (excl.get("exclusion_rects_by_brand") or {}).items():
            pinfo = parents.get(brand) or {}
            alias_keys = [
                brand,
                str(pinfo.get("sha256") or ""),
                str(pinfo.get("filename") or ""),
                Path(str(pinfo.get("filename") or "")).stem,
                str(pinfo.get("source_schematic") or ""),
            ]
            for item in entries or ():
                bb = item.get("pixel_bbox") if isinstance(item, dict) else item
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    for ak in alias_keys:
                        _add_rect(rects_by_key, ak, bb)

        # Schematic-indexed parent-sheet rects
        for src_path, entries in (excl.get("exclusion_rects_by_schematic") or {}).items():
            alias_keys = [src_path, Path(src_path).name, Path(src_path).stem]
            for item in entries or ():
                bb = item.get("pixel_bbox") if isinstance(item, dict) else item
                if isinstance(bb, (list, tuple)) and len(bb) == 4:
                    for ak in alias_keys:
                        _add_rect(rects_by_key, ak, bb)

    # Also load held-out Gemini OCR val tile IDs so OCR harvesting never leaks val crops
    if DEFAULT_GEMINI_OCR_VAL.is_file():
        try:
            for line in DEFAULT_GEMINI_OCR_VAL.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                tid = str(rec.get("tile_id") or "").strip()
                if tid:
                    excluded_ocr_tile_ids.add(tid.lower())
                    excluded_ocr_tile_ids.add(_norm_key(tid))
        except Exception:
            _log.warning("upload_harvester.load_golden_exclusions: optional step failed", exc_info=True)

    # Merge explicit caller-provided exclude_golden_rects (applied directly in image coords)
    if extra_rects:
        for key, rect_list in extra_rects.items():
            for rect in rect_list or ():
                if isinstance(rect, (list, tuple)) and len(rect) == 4:
                    _add_rect(explicit_rects_by_key, str(key), rect)

    # Deduplicate rect lists per key
    for k, rlist in list(rects_by_key.items()):
        rects_by_key[k] = list(dict.fromkeys(rlist))
    for k, rlist in list(explicit_rects_by_key.items()):
        explicit_rects_by_key[k] = list(dict.fromkeys(rlist))

    return {
        "manifest_path": str(mpath) if mpath.is_file() else None,
        "excluded_sha256s": excluded_sha256s,
        "excluded_tile_ids": excluded_tile_ids,
        "excluded_ocr_tile_ids": excluded_ocr_tile_ids | excluded_tile_ids,
        "rects_by_key": rects_by_key,
        "explicit_rects_by_key": explicit_rects_by_key,
        "parent_sizes_by_key": parent_sizes_by_key,
        "parent_sha_to_brand": parent_sha_to_brand,
        "parent_schematics_by_brand": parent_schematics_by_brand,
    }


def _resolve_exclusion_rects_for_job(
    exclusions: Dict[str, Any],
    *,
    job_id: str,
    filename: str,
    sha256: str,
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Collect all pixel exclusion rects applicable to an archived job:
      1. Explicit caller-provided `exclude_golden_rects` always apply directly
         in the uploaded image's pixel coordinates.
      2. Parent-sheet golden exclusion rects from `manifest.json` apply when the
         upload matches a parent schematic by SHA-256 / filename, OR matches by
         brand name AND is a large full/multi-stage sheet (`max(w, h) > 1600`),
         scaling proportionally if it is a rescaled full sheet.
    """
    parent_rects_by_key: Dict[str, List[Tuple[int, int, int, int]]] = exclusions.get("rects_by_key") or {}
    explicit_by_key: Dict[str, List[Tuple[int, int, int, int]]] = exclusions.get("explicit_rects_by_key") or {}
    parent_sizes: Dict[str, Tuple[int, int]] = exclusions.get("parent_sizes_by_key") or {}
    parent_sha_to_brand: Dict[str, str] = exclusions.get("parent_sha_to_brand") or {}

    sha_low = str(sha256 or "").strip().lower()
    fname = str(filename or "").strip()
    stem = Path(fname).stem if fname else ""
    brand = parent_sha_to_brand.get(sha_low) or _infer_brand_from_name(fname)

    # 1. Explicit caller-supplied rects (never rescaled)
    explicit_keys: List[str] = ["*", "all", "default", job_id, sha_low, fname, stem]
    if brand:
        explicit_keys.append(brand)
    out_rects: List[Tuple[int, int, int, int]] = []
    for raw_k in explicit_keys:
        if not raw_k:
            continue
        for k in (raw_k, raw_k.lower(), _norm_key(raw_k)):
            if k in explicit_by_key:
                out_rects.extend(explicit_by_key[k])

    # 2. Parent-sheet rects from manifest.json (strictly for matching parent sheets, not small user crops!)
    direct_parent_keys: List[str] = [sha_low, fname, stem]
    if brand and max(img_w, img_h) > 1600:
        direct_parent_keys.append(brand)

    matched_parent: List[Tuple[int, int, int, int]] = []
    ref_size: Optional[Tuple[int, int]] = None
    for raw_k in direct_parent_keys:
        if not raw_k:
            continue
        for k in (raw_k, raw_k.lower(), _norm_key(raw_k)):
            if k in parent_rects_by_key:
                matched_parent.extend(parent_rects_by_key[k])
            if ref_size is None and k in parent_sizes:
                ref_size = parent_sizes[k]

    if matched_parent:
        deduped_parent = list(dict.fromkeys(matched_parent))
        if ref_size is not None and img_w > 0 and img_h > 0:
            rw, rh = ref_size
            if rw > 0 and rh > 0 and (abs(img_w - rw) > 32 or abs(img_h - rh) > 32):
                sx = float(img_w) / float(rw)
                sy = float(img_h) / float(rh)
                ar_ref = float(rw) / float(rh)
                ar_img = float(img_w) / float(img_h)
                ar_diff = abs(ar_img - ar_ref) / max(1e-6, ar_ref)
                # Guard against alternate/border-cropped scans of a parent schematic
                # (e.g., cropped lower-res Pioneer scan where framing shifts by 8-12%).
                if ar_diff > 0.04 and max(img_w, img_h) >= 2200:
                    pad_x = max(24, int(round(0.09 * img_w)))
                    pad_y = max(24, int(round(0.12 * img_h)))
                else:
                    pad_x = 16
                    pad_y = 16
                for rx, ry, rwid, rht in deduped_parent:
                    nx0 = max(0, int(math.floor(rx * sx)) - pad_x)
                    ny0 = max(0, int(math.floor(ry * sy)) - pad_y)
                    nx1 = min(img_w, int(math.ceil((rx + rwid) * sx)) + pad_x)
                    ny1 = min(img_h, int(math.ceil((ry + rht) * sy)) + pad_y)
                    if nx1 > nx0 and ny1 > ny0:
                        out_rects.append((nx0, ny0, nx1 - nx0, ny1 - ny0))
            else:
                out_rects.extend(deduped_parent)
        else:
            out_rects.extend(deduped_parent)

    return list(dict.fromkeys(out_rects))


# ---------------------------------------------------------------------------
# Native-Scale Tiling & Blank/Table Margin Filtering
# ---------------------------------------------------------------------------

def _score_tile_circuit_activity(tile_gray: np.ndarray) -> Tuple[bool, float, str]:
    """
    Fast content filter to skip blank margins, solid scan borders, and dense
    non-circuit text/table blocks while preserving genuine circuit tiles.

    Returns `(keep, activity_score, reason)`.
    """
    th, tw = tile_gray.shape[:2]
    if th < 64 or tw < 64:
        return False, 0.0, "too_small"

    std_val = float(np.std(tile_gray))
    if std_val < 10.0:
        return False, 0.0, "blank_low_contrast"

    # Estimate dark ink fraction on a clean adaptive/fixed threshold
    ink = (tile_gray < 195).astype(np.uint8)
    ink_ratio = float(np.count_nonzero(ink)) / float(max(1, th * tw))
    if ink_ratio < 0.010:
        return False, 0.0, f"blank_margin (ink={ink_ratio:.4f})"
    if ink_ratio > 0.42:
        return False, 0.0, f"solid_border_or_dark_block (ink={ink_ratio:.4f})"

    # Sub-grid spatial coverage check (blank margins have most quadrants empty)
    grid = 4
    sh = max(1, th // grid)
    sw = max(1, tw // grid)
    active_cells = 0
    for gy in range(grid):
        for gx in range(grid):
            cell = ink[gy * sh : (gy + 1) * sh, gx * sw : (gx + 1) * sw]
            if cell.size > 0 and (float(np.count_nonzero(cell)) / float(cell.size)) >= 0.008:
                active_cells += 1
    cell_coverage = active_cells / float(grid * grid)
    if cell_coverage < 0.25:
        return False, 0.0, f"sparse_margin (coverage={cell_coverage:.2f})"

    # Measure orthogonal wire-like long strokes (circuits have crisp H/V wires >= 28px;
    # pure text tables/paragraphs have high ink density with few clean medium-long wires
    # or very dense horizontal table grids).
    k_len = max(18, min(36, min(tw, th) // 28))
    h_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, k_len), np.uint8))
    v_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k_len, 1), np.uint8))
    wire_mask = cv2.bitwise_or(h_open, v_open)
    wire_ratio = float(np.count_nonzero(wire_mask)) / float(max(1, th * tw))
    non_wire_ink = max(0.0, ink_ratio - wire_ratio)

    # Reject pure text paragraphs / dense legend pages with virtually zero wires
    if wire_ratio < 0.0022 and ink_ratio > 0.05:
        return False, 0.0, f"text_block_no_wires (wire={wire_ratio:.4f}, ink={ink_ratio:.4f})"

    # Reject ruled specification tables where almost all ink is dense horizontal text rows
    h_ratio = float(np.count_nonzero(h_open)) / float(max(1, th * tw))
    v_ratio = float(np.count_nonzero(v_open)) / float(max(1, th * tw))
    if ink_ratio > 0.18 and wire_ratio > 0.08 and (h_ratio > 6.0 * max(1e-5, v_ratio)):
        return False, 0.0, f"ruled_table_margin (h={h_ratio:.4f}, v={v_ratio:.4f})"

    # Sweet-spot circuit score: moderate ink (0.03..0.16), balanced H+V wires, broad coverage
    ink_score = 1.0 - min(1.0, abs(ink_ratio - 0.075) / 0.14)
    wire_score = min(1.0, wire_ratio / 0.025)
    balance_score = min(h_ratio, v_ratio) / max(1e-5, max(h_ratio, v_ratio))
    symbol_score = min(1.0, non_wire_ink / 0.06)
    activity = round(
        0.30 * ink_score + 0.30 * wire_score + 0.20 * cell_coverage + 0.10 * balance_score + 0.10 * symbol_score,
        4,
    )
    return True, activity, "ok"


def slice_large_upload_tiles(
    bgr: np.ndarray,
    *,
    tile_size: int = 960,
    overlap: float = 0.25,
    large_threshold: int = 1360,
    exclude_rects: Sequence[Tuple[int, int, int, int]] = (),
    max_tiles: int = 12,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Slice an uploaded schematic at 1:1 native scale into optimal 800-1024px
    overlapping tiles when `max(w, h) > large_threshold` (or keep a single full
    tile when smaller), skipping blank/table margins and strictly enforcing
    0px overlap with `exclude_rects`.
    """
    ih, iw = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    stats = {
        "total_grid_candidates": 0,
        "skipped_golden_overlap": 0,
        "skipped_blank_or_table": 0,
        "kept_tiles": 0,
    }

    if max(iw, ih) <= int(large_threshold):
        stats["total_grid_candidates"] = 1
        full_rect = (0, 0, iw, ih)
        if any(_rects_overlap_strict(full_rect, er) for er in exclude_rects):
            stats["skipped_golden_overlap"] = 1
            return [], stats
        keep, act, _ = _score_tile_circuit_activity(gray)
        if not keep:
            stats["skipped_blank_or_table"] = 1
            return [], stats
        stats["kept_tiles"] = 1
        return [{
            "row": 0,
            "col": 0,
            "bbox": [0, 0, iw, ih],
            "activity_score": act,
        }], stats

    ts = max(800, min(1024, int(tile_size)))
    ov = max(0.05, min(0.50, float(overlap)))
    step = max(128, int(round(ts * (1.0 - ov))))

    def _axis_starts(length: int, win: int, stride: int) -> List[int]:
        if length <= win:
            return [0]
        starts = list(range(0, max(1, length - win + 1), stride))
        last = length - win
        if not starts or starts[-1] < last:
            starts.append(last)
        return starts

    xs = _axis_starts(iw, min(ts, iw), step)
    ys = _axis_starts(ih, min(ts, ih), step)

    candidates: List[Dict[str, Any]] = []
    for r_idx, y0 in enumerate(ys):
        th = min(ts, ih - y0)
        for c_idx, x0 in enumerate(xs):
            tw = min(ts, iw - x0)
            stats["total_grid_candidates"] += 1
            rect = (x0, y0, tw, th)

            # STRICT 0px overlap check against all golden eval exclusion rects
            if any(_rects_overlap_strict(rect, er) for er in exclude_rects):
                stats["skipped_golden_overlap"] += 1
                continue

            patch_gray = gray[y0 : y0 + th, x0 : x0 + tw]
            keep, act, _ = _score_tile_circuit_activity(patch_gray)
            if not keep:
                stats["skipped_blank_or_table"] += 1
                continue

            # Mild interior preference so margins/title corners rank lower than dense circuit interior
            cx_norm = abs((x0 + 0.5 * tw) / float(max(1, iw)) - 0.5)
            cy_norm = abs((y0 + 0.5 * th) / float(max(1, ih)) - 0.5)
            interior_bonus = 0.08 * (1.0 - min(1.0, math.hypot(cx_norm, cy_norm) * 1.4))
            candidates.append({
                "row": r_idx,
                "col": c_idx,
                "bbox": [int(x0), int(y0), int(tw), int(th)],
                "activity_score": round(act + interior_bonus, 4),
            })

    # Rank by circuit activity and select spatially diverse top-N tiles if max_tiles set
    candidates.sort(key=lambda t: (-t["activity_score"], t["row"], t["col"]))
    if max_tiles > 0 and len(candidates) > max_tiles:
        selected: List[Dict[str, Any]] = []
        # First pass: prefer non-overlapping diverse tiles across the sheet
        for cand in candidates:
            if len(selected) >= max_tiles:
                break
            cb = tuple(cand["bbox"])
            if all(not _rects_overlap_strict(cb, tuple(s["bbox"])) for s in selected):
                selected.append(cand)
        # Fill remaining quota if needed
        if len(selected) < max_tiles:
            sel_ids = {(s["row"], s["col"]) for s in selected}
            for cand in candidates:
                if len(selected) >= max_tiles:
                    break
                if (cand["row"], cand["col"]) not in sel_ids:
                    selected.append(cand)
        candidates = selected

    stats["kept_tiles"] = len(candidates)
    return candidates, stats


# ---------------------------------------------------------------------------
# 23-Class YOLO-Pose Pseudo-Label Writer (17 columns, 4 keypoints)
# ---------------------------------------------------------------------------

def _get_class_to_id() -> Dict[str, int]:
    mapping = dict(YOLO_23_CLASS_TO_ID)
    try:
        from backend.vision_model.schema import CLASS_TO_ID as SCHEMA_CLASS_TO_ID
        for name, cid in SCHEMA_CLASS_TO_ID.items():
            mapping[str(name)] = int(cid)
    except Exception:
        _log.warning("upload_harvester._get_class_to_id: optional step failed", exc_info=True)
    return mapping


def _format_yolo_pose_line(
    cls_id: int,
    bbox_xywh: Sequence[float],
    kpts: Sequence[Tuple[float, float, int]],
    img_w: int,
    img_h: int,
) -> Optional[str]:
    bx, by, bw, bh = [float(v) for v in bbox_xywh]
    if bw <= 1.0 or bh <= 1.0 or img_w <= 0 or img_h <= 0:
        return None
    iw, ih = float(img_w), float(img_h)
    cx = max(0.0, min(1.0, (bx + 0.5 * bw) / iw))
    cy = max(0.0, min(1.0, (by + 0.5 * bh) / ih))
    nw = max(0.001, min(1.0, bw / iw))
    nh = max(0.001, min(1.0, bh / ih))

    kp_vals: List[str] = []
    for i in range(4):
        if i < len(kpts):
            kx, ky, vis = kpts[i]
            nx = max(0.0, min(1.0, float(kx) / iw))
            ny = max(0.0, min(1.0, float(ky) / ih))
            kp_vals.append(f"{nx:.6f} {ny:.6f} {int(vis)}")
        else:
            kp_vals.append("0.000000 0.000000 0")
    return f"{int(cls_id)} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} " + " ".join(kp_vals)


def build_yolo23_pseudo_labels(
    cv_res: Dict[str, Any],
    img_w: int,
    img_h: int,
) -> Tuple[str, Dict[str, Any]]:
    """
    Export 23-class YOLO-pose labels (`0..19` + `20: varres`, `21: varcap`,
    `22: cap_plus`) from a student extraction result `cv_res`.

    Automatically suppresses any junction/crossing within 14px of a verified
    capacitor `+` mark and emits class 22 (`cap_plus`) boxes instead.
    """
    cls_map = _get_class_to_id()
    sch = cv_res.get("schematic")
    comps = sch.components if hasattr(sch, "components") else (sch.get("components", []) if isinstance(sch, dict) else [])

    lines: List[str] = []
    plus_centers: List[Tuple[float, float]] = []
    plus_marks_out: List[Dict[str, Any]] = []
    comp_records: List[Dict[str, Any]] = []

    for comp in comps:
        cid = comp.id if hasattr(comp, "id") else comp.get("id", "")
        ctype = comp.type if hasattr(comp, "type") else comp.get("type", "")
        norm_type = "opamp" if ctype == "opamp2" else str(ctype or "").lower()
        cls_id = cls_map.get(norm_type)
        bbox = comp.source_bbox if hasattr(comp, "source_bbox") else comp.get("source_bbox")
        ann = (comp.annotations if hasattr(comp, "annotations") else comp.get("annotations")) or {}
        refdes = str((comp.refdes if hasattr(comp, "refdes") else comp.get("refdes")) or "").strip()
        value = str((comp.value if hasattr(comp, "value") else comp.get("value")) or "").strip()
        part_number = str((comp.part_number if hasattr(comp, "part_number") else comp.get("part_number")) or "").strip()
        conf = float((comp.confidence if hasattr(comp, "confidence") else comp.get("confidence")) or 0.0)
        rotation = str((comp.rotation if hasattr(comp, "rotation") else comp.get("rotation")) or "R0")

        if bbox and len(bbox) == 4:
            ports = ann.get("ports") or []
            kpts: List[Tuple[float, float, int]] = []
            for p in ports[:4]:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    kpts.append((float(p["x"]), float(p["y"]), 2))
            if cls_id is not None:
                line = _format_yolo_pose_line(cls_id, bbox, kpts, img_w, img_h)
                if line:
                    lines.append(line)

            comp_records.append({
                "id": str(cid),
                "type": norm_type,
                "refdes": refdes,
                "refdes_source": str(ann.get("refdes_source") or ("ocr" if refdes else "none")),
                "value": value,
                "part_number": part_number,
                "rotation": rotation,
                "confidence": round(conf, 4),
                "bbox": [int(round(float(v))) for v in bbox],
                "ports": [
                    {
                        "name": str(p.get("name", "")),
                        "x": round(float(p["x"]), 2),
                        "y": round(float(p["y"]), 2),
                        "side": str(p.get("side", "")),
                        "source": str(p.get("source", "")),
                    }
                    for p in ports[:4]
                    if isinstance(p, dict) and "x" in p and "y" in p
                ],
                "vision_alt_class": ann.get("vision_alt_class"),
                "pixel_diode_verdict": ann.get("pixel_diode_verdict"),
                "variable_symbol": ann.get("variable_symbol"),
                "plus_mark": ann.get("plus_mark"),
            })

        pm = ann.get("plus_mark")
        if isinstance(pm, dict):
            pbb = pm.get("bbox")
            if not (isinstance(pbb, (list, tuple)) and len(pbb) == 4) and "x" in pm and "y" in pm:
                px, py = float(pm["x"]), float(pm["y"])
                pbb = [int(round(px - 8)), int(round(py - 8)), 16, 16]
            if isinstance(pbb, (list, tuple)) and len(pbb) == 4:
                px = float(pm.get("x", float(pbb[0]) + 0.5 * float(pbb[2])))
                py = float(pm.get("y", float(pbb[1]) + 0.5 * float(pbb[3])))
                plus_centers.append((px, py))
                plus_marks_out.append({
                    "component_id": str(cid),
                    "x": round(px, 2),
                    "y": round(py, 2),
                    "bbox": [int(round(float(v))) for v in pbb],
                    "side": str(pm.get("side") or ann.get("positive_terminal_side") or ""),
                    "confidence": round(float(pm.get("confidence", 0.9) or 0.9), 3),
                })
                cap_plus_id = cls_map.get("cap_plus", 22)
                pline = _format_yolo_pose_line(cap_plus_id, pbb, [(px, py, 2)], img_w, img_h)
                if pline:
                    lines.append(pline)

    # Emit junctions (18) & crossings (19) from Layer 3 catalog, strictly excluding any within 14px of cap_plus
    junctions_out: List[Dict[str, Any]] = []
    crossings_out: List[Dict[str, Any]] = []
    raw_junctions: List[Dict[str, Any]] = []
    raw_crossings: List[Dict[str, Any]] = []
    layers = (cv_res.get("meta") or {}).get("layers") or {}
    for stage in layers.get("catalog") or ():
        if not isinstance(stage, dict) or stage.get("id") != "layer_components":
            continue
        stage_items = stage.get("items")
        if isinstance(stage_items, dict):
            raw_junctions.extend(stage_items.get("junctions") or ())
            raw_crossings.extend(stage_items.get("crossings") or ())
        if stage.get("junctions"):
            raw_junctions.extend(stage.get("junctions") or ())
        if stage.get("crossings"):
            raw_crossings.extend(stage.get("crossings") or ())

    # Secondary fallback: SchematicModel.junctions when catalog omitted them
    if not raw_junctions and sch is not None:
        sch_juncs = sch.junctions if hasattr(sch, "junctions") else (sch.get("junctions", []) if isinstance(sch, dict) else [])
        tf = sch.image_transform if hasattr(sch, "image_transform") else (sch.get("image_transform") if isinstance(sch, dict) else None)
        tf_scale = float(tf.get("scale", 0.0) or 0.0) if isinstance(tf, dict) else 0.0
        tf_ox = float(tf.get("offset_x", 0.0) or 0.0) if isinstance(tf, dict) else 0.0
        tf_oy = float(tf.get("offset_y", 0.0) or 0.0) if isinstance(tf, dict) else 0.0
        for sj in sch_juncs or ():
            sx = sj.x if hasattr(sj, "x") else (sj.get("x") if isinstance(sj, dict) else None)
            sy = sj.y if hasattr(sj, "y") else (sj.get("y") if isinstance(sj, dict) else None)
            if sx is None or sy is None:
                continue
            if tf_scale > 0.0:
                raw_junctions.append({"x": (float(sx) - tf_ox) / tf_scale, "y": (float(sy) - tf_oy) / tf_scale, "confidence": 0.85})
            else:
                raw_junctions.append({"x": float(sx), "y": float(sy), "confidence": 0.85})

    seen_j_pts: List[Tuple[float, float]] = []
    for j in raw_junctions:
        if not isinstance(j, dict) or "x" not in j or "y" not in j:
            continue
        jx, jy = float(j["x"]), float(j["y"])
        if not (0.0 <= jx <= img_w and 0.0 <= jy <= img_h):
            continue
        if any(math.hypot(jx - px, jy - py) <= 14.0 for px, py in plus_centers):
            continue
        if any(math.hypot(jx - ox, jy - oy) <= 4.0 for ox, oy in seen_j_pts):
            continue
        seen_j_pts.append((jx, jy))
        junctions_out.append({"x": round(jx, 2), "y": round(jy, 2), "confidence": float(j.get("confidence", 0.85))})
        jline = _format_yolo_pose_line(
            cls_map.get("junction", 18),
            [jx - 7.0, jy - 7.0, 14.0, 14.0],
            [(jx, jy, 2)],
            img_w,
            img_h,
        )
        if jline:
            lines.append(jline)

    seen_c_pts: List[Tuple[float, float]] = []
    for cr in raw_crossings:
        if not isinstance(cr, dict) or "x" not in cr or "y" not in cr:
            continue
        cx_p, cy_p = float(cr["x"]), float(cr["y"])
        if not (0.0 <= cx_p <= img_w and 0.0 <= cy_p <= img_h):
            continue
        if any(math.hypot(cx_p - px, cy_p - py) <= 14.0 for px, py in plus_centers):
            continue
        if any(math.hypot(cx_p - ox, cy_p - oy) <= 4.0 for ox, oy in seen_c_pts):
            continue
        seen_c_pts.append((cx_p, cy_p))
        crossings_out.append({"x": round(cx_p, 2), "y": round(cy_p, 2), "confidence": float(cr.get("confidence", 0.85))})
        cline = _format_yolo_pose_line(
            cls_map.get("crossing", 19),
            [cx_p - 9.0, cy_p - 9.0, 18.0, 18.0],
            [(cx_p, cy_p, 2)],
            img_w,
            img_h,
        )
        if cline:
            lines.append(cline)

    return ("\n".join(lines) + ("\n" if lines else "")), {
        "yolo_label_count": len(lines),
        "components": comp_records,
        "plus_marks": plus_marks_out,
        "junctions": junctions_out,
        "crossings": crossings_out,
    }


def _extract_rich_ocr_tokens(cv_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract rich Layer-2 OCR token dicts preserving `assigned_element_id`,
    `raw_text`, `role`/`kind`, `category`, `direction`, `bbox`, `score`, `used`,
    and `comp_hint`. Prefers `meta.layers.catalog[layer_text].items` when present.
    """
    raw_top = cv_res.get("ocr_tokens") or []
    raw_cat: List[Dict[str, Any]] = []
    layers = (cv_res.get("meta") or {}).get("layers") or {}
    for stage in layers.get("catalog") or ():
        if isinstance(stage, dict) and stage.get("id") == "layer_text":
            items = stage.get("items")
            if isinstance(items, list):
                raw_cat = [it for it in items if isinstance(it, dict)]
            break

    src = raw_cat if raw_cat else [it for it in raw_top if isinstance(it, dict)]
    out: List[Dict[str, Any]] = []
    for tok in src:
        text = str(tok.get("text") or "").strip()
        role = str(tok.get("role") or tok.get("kind") or "other").strip().lower()
        used = bool(tok.get("used")) or bool(tok.get("assigned_element_id"))
        out.append({
            "text": text,
            "raw_text": str(tok.get("raw_text") or text).strip(),
            "kind": role,
            "role": role,
            "category": str(tok.get("category") or "").strip().lower(),
            "direction": str(tok.get("direction") or "H").strip().upper(),
            "angle_deg": float(tok.get("angle_deg", 0.0) or 0.0),
            "bbox": list(tok["bbox"]) if isinstance(tok.get("bbox"), (list, tuple)) and len(tok["bbox"]) == 4 else None,
            "score": round(float(tok.get("score", 0.0) or 0.0), 4),
            "used": used,
            "assigned_element_id": tok.get("assigned_element_id"),
            "comp_hint": tok.get("comp_hint"),
        })
    return out


# ---------------------------------------------------------------------------
# Archive Job Discovery & Image Loader
# ---------------------------------------------------------------------------

def _locate_job_image(job_dir: Path, metadata: Dict[str, Any]) -> Tuple[Optional[Path], bool]:
    """
    Locate the best native-resolution image inside an archived job directory.
    Returns `(image_path, already_upright)`.
    Prefers `training_input.*` (which already reflects `page_rotation_deg` and
    `crop_box`), UNLESS `cropped` is False and `training_input.*` was downscaled
    relative to `original.*` (older Storefront runs capped `training_input` to 2400px).
    """
    files_meta = metadata.get("files") or {}
    ti_path: Optional[Path] = None
    orig_path: Optional[Path] = None

    for key in ("training_input", "original"):
        rel = files_meta.get(key)
        if rel:
            cand = job_dir / str(rel)
            if cand.is_file():
                if key == "training_input":
                    ti_path = cand
                else:
                    orig_path = cand
    if ti_path is None:
        for ext in _IMAGE_EXTS:
            cand = job_dir / f"training_input{ext}"
            if cand.is_file():
                ti_path = cand
                break
    if orig_path is None:
        for ext in _IMAGE_EXTS:
            cand = job_dir / f"original{ext}"
            if cand.is_file():
                orig_path = cand
                break

    if ti_path is not None and orig_path is not None and not bool(metadata.get("cropped", False)):
        orig_max = max(int(metadata.get("orig_width") or 0), int(metadata.get("orig_height") or 0))
        if orig_max > 2600:
            try:
                from PIL import Image
                with Image.open(ti_path) as im_ti:
                    ti_max = max(im_ti.size)
                if ti_max < int(round(orig_max * 0.90)):
                    return orig_path, False
            except Exception:
                _log.warning("upload_harvester._locate_job_image: optional step failed", exc_info=True)

    if ti_path is not None:
        return ti_path, True
    if orig_path is not None:
        return orig_path, False
    return None, False


def _load_job_bgr(img_path: Path, metadata: Dict[str, Any], already_upright: bool) -> Optional[np.ndarray]:
    from backend.cv_pipeline import decode_gif_bytes, rotate_image_ccw

    try:
        raw_bytes = img_path.read_bytes()
        bgr, _ = decode_gif_bytes(raw_bytes)
    except Exception:
        bgr = cv2.imread(str(img_path))
    if bgr is None or bgr.size == 0:
        return None

    if not already_upright:
        rot = int(metadata.get("page_rotation_deg") or 0) % 360
        if rot in (90, 180, 270):
            bgr = rotate_image_ccw(bgr, rot)
    return bgr


# ---------------------------------------------------------------------------
# Public API 1: Harvest Storefront Archive Uploads
# ---------------------------------------------------------------------------

def harvest_archive_uploads(
    *,
    archive_root: Optional[Path] = None,
    staging_root: Optional[Path] = None,
    exclude_golden_rects: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
    golden_manifest_path: Optional[Path] = None,
    max_jobs: int = 20,
    max_tiles_per_job: int = 8,
    tile_size: int = 960,
    overlap: float = 0.25,
) -> Dict[str, Any]:
    """
    Scan Storefront archive uploads (`store_for_training == True`), skip
    already-harvested job IDs and duplicate/golden SHA-256s, slice large scans
    into native-scale overlapping tiles with strictly 0px overlap against frozen
    golden eval exclusion rects, run the local student pipeline + ERC + Anomaly
    Miner, and save ranked mined tiles to `staging_root/mined_tiles/`.

    Idempotent via `staging_root/harvested_jobs.json`.
    """
    from backend.cv_pipeline import extract_schematic_from_gif
    from backend.erc_validator import run_erc
    from backend.models import CVOptions

    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    mined_dir = stage_dir / "mined_tiles"
    crops_root = mined_dir / "hard_crops"
    state_path = stage_dir / "harvested_jobs.json"
    ranking_path = mined_dir / "ranking.json"

    stage_dir.mkdir(parents=True, exist_ok=True)
    mined_dir.mkdir(parents=True, exist_ok=True)
    crops_root.mkdir(parents=True, exist_ok=True)

    # Load idempotent harvesting state
    state: Dict[str, Any] = {
        "updated_at": _utc_now_iso(),
        "harvested_jobs": {},
        "harvested_sha256s": {},
        "skipped_golden_jobs": {},
    }
    if state_path.is_file():
        try:
            loaded = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            _log.warning("upload_harvester.harvest_archive_uploads: optional step failed", exc_info=True)
    harvested_jobs: Dict[str, Any] = dict(state.get("harvested_jobs") or {})
    harvested_shas: Dict[str, str] = dict(state.get("harvested_sha256s") or {})
    skipped_golden: Dict[str, Any] = dict(state.get("skipped_golden_jobs") or {})

    # Load frozen golden eval exclusions + caller overrides
    exclusions = load_golden_exclusions(
        manifest_path=golden_manifest_path,
        extra_rects=exclude_golden_rects,
    )
    excluded_shas: Set[str] = exclusions["excluded_sha256s"]
    excluded_tile_ids: Set[str] = exclusions["excluded_tile_ids"]

    # Determine archive roots to scan
    if archive_root is not None:
        roots = [Path(archive_root)]
    else:
        roots = [p for p in DEFAULT_ARCHIVE_DIRS if p.is_dir()]

    job_dirs: List[Path] = []
    seen_job_ids: Set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir():
                continue
            if child.name in seen_job_ids:
                continue
            if (child / "metadata.json").is_file():
                seen_job_ids.add(child.name)
                job_dirs.append(child)

    jobs_scanned = 0
    jobs_harvested_now = 0
    jobs_skipped_already = 0
    jobs_skipped_opt_out = 0
    jobs_skipped_duplicate_sha = 0
    jobs_skipped_golden = 0
    tiles_mined_now: List[Dict[str, Any]] = []
    total_golden_rect_skips = 0
    total_blank_skips = 0
    errors: List[Dict[str, str]] = []

    for jdir in job_dirs:
        if jobs_harvested_now >= max(1, int(max_jobs)):
            break

        job_id = jdir.name
        if job_id in harvested_jobs or job_id in skipped_golden:
            jobs_skipped_already += 1
            continue

        jobs_scanned += 1
        meta_path = jdir / "metadata.json"
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append({"job_id": job_id, "error": f"invalid metadata.json: {exc}"})
            continue

        if not bool(meta.get("store_for_training", False)):
            jobs_skipped_opt_out += 1
            continue

        img_path, already_upright = _locate_job_image(jdir, meta)
        if img_path is None:
            errors.append({"job_id": job_id, "error": "missing original/training_input image"})
            continue

        filename = str(meta.get("filename") or img_path.name)
        meta_sha = str(meta.get("sha256") or "").strip().lower()
        file_sha = _sha256_file(img_path).lower()
        orig_sha = ""
        orig_rel = (meta.get("files") or {}).get("original")
        if orig_rel:
            orig_cand = jdir / str(orig_rel)
            if orig_cand.is_file() and orig_cand != img_path:
                orig_sha = _sha256_file(orig_cand).lower()
        effective_sha = meta_sha or orig_sha or file_sha
        fname_stem_low = Path(filename).stem.lower()
        fname_stem_norm = _norm_key(fname_stem_low)

        # Strict golden tile check by SHA-256 or filename stem
        if (
            (meta_sha and meta_sha in excluded_shas)
            or (file_sha in excluded_shas)
            or (orig_sha and orig_sha in excluded_shas)
            or (fname_stem_low in excluded_tile_ids)
            or (fname_stem_norm in excluded_tile_ids)
        ):
            jobs_skipped_golden += 1
            skipped_golden[job_id] = {
                "filename": filename,
                "sha256": effective_sha,
                "reason": "matches_frozen_golden_eval_tile",
                "checked_at": _utc_now_iso(),
            }
            continue

        # Deduplicate identical uploaded schematics already harvested under an earlier job_id
        if effective_sha and effective_sha in harvested_shas:
            jobs_skipped_duplicate_sha += 1
            harvested_jobs[job_id] = {
                "filename": filename,
                "sha256": effective_sha,
                "duplicate_of_job": harvested_shas[effective_sha],
                "tiles_mined": [],
                "harvested_at": _utc_now_iso(),
            }
            continue

        bgr = _load_job_bgr(img_path, meta, already_upright=already_upright)
        if bgr is None:
            errors.append({"job_id": job_id, "error": f"failed to decode {img_path.name}"})
            continue

        ih, iw = bgr.shape[:2]
        brand = (
            (exclusions.get("parent_sha_to_brand") or {}).get(effective_sha)
            or _infer_brand_from_name(filename)
            or "unknown"
        )
        pinfo = (exclusions.get("parent_schematics_by_brand") or {}).get(brand) or {}
        parent_source = str(pinfo.get("source_schematic") or "") if pinfo else ""
        parent_usize = pinfo.get("upright_size") if isinstance(pinfo.get("upright_size"), (list, tuple)) else None
        is_native_parent = bool(
            parent_usize
            and len(parent_usize) == 2
            and abs(iw - int(parent_usize[0])) <= 32
            and abs(ih - int(parent_usize[1])) <= 32
        )

        excl_rects = _resolve_exclusion_rects_for_job(
            exclusions,
            job_id=job_id,
            filename=filename,
            sha256=effective_sha,
            img_w=iw,
            img_h=ih,
        )

        # Slice large uploads at 1:1 native scale (or keep single tile if <=1360px)
        tile_specs, slice_stats = slice_large_upload_tiles(
            bgr,
            tile_size=tile_size,
            overlap=overlap,
            exclude_rects=excl_rects,
            max_tiles=max_tiles_per_job,
        )
        total_golden_rect_skips += int(slice_stats["skipped_golden_overlap"])
        total_blank_skips += int(slice_stats["skipped_blank_or_table"])

        job_tile_ids: List[str] = []
        for t_idx, tspec in enumerate(tile_specs, start=1):
            tx, ty, tw, th = tspec["bbox"]
            tile_bgr = bgr[ty : ty + th, tx : tx + tw].copy()
            tile_gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY) if tile_bgr.ndim == 3 else tile_bgr
            tile_id = f"job_{job_id}_r{tspec['row']:02d}_c{tspec['col']:02d}_t{t_idx:02d}"

            ok_enc, png_buf = cv2.imencode(".png", tile_bgr)
            if not ok_enc:
                continue
            png_bytes = png_buf.tobytes()
            tile_sha = hashlib.sha256(png_bytes).hexdigest()
            if tile_sha in excluded_shas:
                total_golden_rect_skips += 1
                continue

            try:
                cv_res = extract_schematic_from_gif(
                    png_bytes,
                    filename=f"{tile_id}.png",
                    options=CVOptions(auto_deskew=False, enable_ocr=True, use_vision_model=True),
                )
                erc_report = run_erc(cv_res["schematic"])
                anomaly = analyze_extraction_anomalies(
                    cv_res,
                    erc_report,
                    source_id=tile_id,
                    tile_bbox=(tx, ty, tw, th),
                    image_gray=tile_gray,
                    image_bgr=tile_bgr,
                )
            except Exception as exc:
                errors.append({"job_id": job_id, "tile_id": tile_id, "error": str(exc)})
                continue

            # Save tile image, 23-class YOLO-pose pseudo-labels, hard crops & metadata
            tile_img_path = mined_dir / f"{tile_id}.png"
            tile_lbl_path = mined_dir / f"{tile_id}.txt"
            tile_meta_path = mined_dir / f"{tile_id}.meta.json"

            tile_img_path.write_bytes(png_bytes)
            yolo_txt, label_bundle = build_yolo23_pseudo_labels(cv_res, tw, th)
            tile_lbl_path.write_text(yolo_txt, encoding="utf-8")

            saved_crops = extract_hard_crop_images(
                tile_bgr,
                anomaly.get("hard_crops") or [],
                crops_root / tile_id,
                pad_px=48,
            )

            erc_summary = {
                "valid": bool(erc_report.valid),
                "error_count": int(erc_report.error_count),
                "warning_count": int(erc_report.warning_count),
                "info_count": int(erc_report.info_count),
                "issue_codes": dict(Counter(iss.code for iss in erc_report.issues)),
                "unconnected_comp_ids": sorted({
                    str(iss.component_id)
                    for iss in erc_report.issues
                    if iss.code in ("UNCONNECTED_PIN", "SHORTED_COMPONENT", "SHORTED_TRANSISTOR")
                    and iss.component_id
                }),
            }

            rich_ocr_tokens = _extract_rich_ocr_tokens(cv_res)
            tile_meta = {
                "tile_id": tile_id,
                "job_id": job_id,
                "brand": brand,
                "source_filename": filename,
                "source_schematic": parent_source if is_native_parent else filename,
                "source_sha256": effective_sha,
                "tile_image_sha256": tile_sha,
                "tile_bbox": [int(tx), int(ty), int(tw), int(th)],
                "pixel_bbox": [int(tx), int(ty), int(tw), int(th)] if is_native_parent else None,
                "image_size": [int(tw), int(th)],
                "activity_score": tspec["activity_score"],
                "image_path": str(tile_img_path),
                "label_path": str(tile_lbl_path),
                "harvested_at": _utc_now_iso(),
                "anomaly_score": anomaly["anomaly_score"],
                "needs_teacher": anomaly["needs_teacher"],
                "anomaly_report": anomaly,
                "erc_summary": erc_summary,
                "yolo_label_count": label_bundle["yolo_label_count"],
                "components": label_bundle["components"],
                "plus_marks": label_bundle["plus_marks"],
                "junctions": label_bundle["junctions"],
                "crossings": label_bundle["crossings"],
                "ocr_tokens": rich_ocr_tokens,
                "hard_crop_records": saved_crops,
            }
            _write_json_atomic(tile_meta_path, tile_meta)

            job_tile_ids.append(tile_id)
            tiles_mined_now.append({
                "tile_id": tile_id,
                "job_id": job_id,
                "source_filename": filename,
                "tile_bbox": [int(tx), int(ty), int(tw), int(th)],
                "anomaly_score": anomaly["anomaly_score"],
                "needs_teacher": anomaly["needs_teacher"],
                "hard_crops_count": len(saved_crops),
                "components_count": len(label_bundle["components"]),
                "erc_errors": erc_summary["error_count"],
                "meta_path": str(tile_meta_path),
            })

        harvested_jobs[job_id] = {
            "filename": filename,
            "sha256": effective_sha,
            "orig_size": [int(iw), int(ih)],
            "exclusion_rects_applied": len(excl_rects),
            "slice_stats": slice_stats,
            "tiles_mined": job_tile_ids,
            "harvested_at": _utc_now_iso(),
        }
        if effective_sha:
            harvested_shas[effective_sha] = job_id
        jobs_harvested_now += 1

    # Persist idempotent harvested state atomically
    state = {
        "updated_at": _utc_now_iso(),
        "harvested_jobs": harvested_jobs,
        "harvested_sha256s": harvested_shas,
        "skipped_golden_jobs": skipped_golden,
    }
    _write_json_atomic(state_path, state)

    # Rebuild full ranked tile index across ALL mined_tiles/*.meta.json
    ranked_tiles = _rebuild_mined_ranking(mined_dir)

    return {
        "staging_root": str(stage_dir),
        "mined_tiles_dir": str(mined_dir),
        "ranking_path": str(ranking_path),
        "archive_roots_scanned": [str(r) for r in roots],
        "jobs_scanned": jobs_scanned,
        "jobs_harvested": jobs_harvested_now,
        "jobs_skipped_already_harvested": jobs_skipped_already,
        "jobs_skipped_opt_out": jobs_skipped_opt_out,
        "jobs_skipped_duplicate_sha": jobs_skipped_duplicate_sha,
        "jobs_skipped_golden": jobs_skipped_golden,
        "tiles_mined_this_run": len(tiles_mined_now),
        "total_mined_tiles": len(ranked_tiles),
        "tiles_needing_teacher": sum(1 for r in ranked_tiles if r["needs_teacher"]),
        "skipped_golden_overlap_tiles": total_golden_rect_skips,
        "skipped_blank_or_table_tiles": total_blank_skips,
        "ranked_tiles": ranked_tiles,
        "errors": errors,
    }


def _rebuild_mined_ranking(mined_dir: Path) -> List[Dict[str, Any]]:
    """Rebuild `mined_dir/ranking.json` across all `*.meta.json` files."""
    ranking_path = mined_dir / "ranking.json"
    ranked_tiles: List[Dict[str, Any]] = []
    for mp in sorted(mined_dir.glob("*.meta.json")):
        try:
            tm = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        anom_counts = (tm.get("anomaly_report") or {}).get("counts") or {}
        ranked_tiles.append({
            "tile_id": tm.get("tile_id") or mp.stem.replace(".meta", ""),
            "job_id": tm.get("job_id", ""),
            "brand": tm.get("brand", "unknown"),
            "source_filename": tm.get("source_filename", ""),
            "source_schematic": tm.get("source_schematic", ""),
            "tile_bbox": tm.get("tile_bbox"),
            "pixel_bbox": tm.get("pixel_bbox"),
            "anomaly_score": float(tm.get("anomaly_score", 0.0)),
            "needs_teacher": bool(tm.get("needs_teacher", False)),
            "hard_crops_count": len(tm.get("hard_crop_records") or []),
            "components_count": len(tm.get("components") or []),
            "rare_class_count": int(anom_counts.get("rare_class_count", 0) or 0),
            "cap_plus_marks": int(anom_counts.get("cap_plus_marks", 0) or 0),
            "unlabeled_near_ocr": int(anom_counts.get("unlabeled_near_ocr", 0) or 0),
            "erc_errors": int((tm.get("erc_summary") or {}).get("error_count", 0)),
            "image_path": tm.get("image_path", ""),
            "label_path": tm.get("label_path", ""),
            "meta_path": str(mp),
        })
    ranked_tiles.sort(key=lambda r: (-float(r["anomaly_score"]), str(r["tile_id"])))
    _write_json_atomic(
        ranking_path,
        {
            "updated_at": _utc_now_iso(),
            "total_mined_tiles": len(ranked_tiles),
            "needs_teacher_count": sum(1 for r in ranked_tiles if r["needs_teacher"]),
            "tiles": ranked_tiles,
        },
    )
    return ranked_tiles


def harvest_schematic_tiles(
    schematic_path: Path,
    *,
    brand: Optional[str] = None,
    rotate_ccw: int = 0,
    staging_root: Optional[Path] = None,
    golden_manifest_path: Optional[Path] = None,
    exclude_golden_rects: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
    max_tiles: int = 8,
    tile_size: int = 960,
    overlap: float = 0.25,
    source_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Mine leak-free, native-scale overlapping circuit tiles directly from a real
    schematic image (e.g. `schematics/toshiba_sa725.jpg`, `schematics/pioneer_sx550.png`, or `schematics/yamaha_cr620.jpg`),
    strictly enforcing 0px overlap against `training/golden_eval/manifest.json`
    and saving results into `staging_root/mined_tiles/`.
    """
    from backend.cv_pipeline import extract_schematic_from_gif, rotate_image_ccw
    from backend.erc_validator import run_erc
    from backend.models import CVOptions

    sch_path = Path(schematic_path)
    if not sch_path.is_file():
        raise FileNotFoundError(f"Schematic file not found: {sch_path}")

    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    mined_dir = stage_dir / "mined_tiles"
    crops_root = mined_dir / "hard_crops"
    mined_dir.mkdir(parents=True, exist_ok=True)
    crops_root.mkdir(parents=True, exist_ok=True)

    exclusions = load_golden_exclusions(
        manifest_path=golden_manifest_path,
        extra_rects=exclude_golden_rects,
    )
    excluded_shas: Set[str] = exclusions["excluded_sha256s"]

    file_sha = _sha256_file(sch_path).lower()
    if file_sha in excluded_shas:
        return {
            "source": str(sch_path),
            "skipped_golden": True,
            "tiles_mined_this_run": 0,
            "total_mined_tiles": len(list(mined_dir.glob("*.meta.json"))),
            "errors": [],
        }

    bgr = cv2.imread(str(sch_path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise RuntimeError(f"Failed to read schematic image: {sch_path}")
    rot = int(rotate_ccw) % 360
    if rot in (90, 180, 270):
        bgr = rotate_image_ccw(bgr, rot)
    ih, iw = bgr.shape[:2]

    inferred_brand = (
        str(brand).strip().lower()
        if brand
        else ((exclusions.get("parent_sha_to_brand") or {}).get(file_sha) or _infer_brand_from_name(sch_path.name) or "unknown")
    )
    pinfo = (exclusions.get("parent_schematics_by_brand") or {}).get(inferred_brand) or {}
    parent_source = str(pinfo.get("source_schematic") or "")
    if not parent_source:
        try:
            parent_source = str(sch_path.resolve().relative_to(_REPO_ROOT))
        except Exception:
            parent_source = sch_path.name
    parent_usize = pinfo.get("upright_size") if isinstance(pinfo.get("upright_size"), (list, tuple)) else None
    is_native_parent = bool(
        parent_usize
        and len(parent_usize) == 2
        and abs(iw - int(parent_usize[0])) <= 32
        and abs(ih - int(parent_usize[1])) <= 32
    )

    excl_rects = _resolve_exclusion_rects_for_job(
        exclusions,
        job_id=source_tag or sch_path.stem,
        filename=sch_path.name,
        sha256=file_sha,
        img_w=iw,
        img_h=ih,
    )
    tile_specs, slice_stats = slice_large_upload_tiles(
        bgr,
        tile_size=tile_size,
        overlap=overlap,
        exclude_rects=excl_rects,
        max_tiles=max_tiles,
    )

    tag = re.sub(r"[^a-z0-9_]+", "_", (source_tag or f"sch_{inferred_brand}").lower()).strip("_")
    mined_now: List[str] = []
    errors: List[Dict[str, str]] = []

    for t_idx, tspec in enumerate(tile_specs, start=1):
        tx, ty, tw, th = tspec["bbox"]
        if any(_rects_overlap_strict((tx, ty, tw, th), er) for er in excl_rects):
            continue
        tile_id = f"{tag}_r{tspec['row']:02d}_c{tspec['col']:02d}_t{t_idx:02d}"
        tile_meta_path = mined_dir / f"{tile_id}.meta.json"
        if tile_meta_path.is_file():
            continue

        tile_bgr = bgr[ty : ty + th, tx : tx + tw].copy()
        tile_gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
        ok_enc, png_buf = cv2.imencode(".png", tile_bgr)
        if not ok_enc:
            continue
        png_bytes = png_buf.tobytes()
        tile_sha = hashlib.sha256(png_bytes).hexdigest()
        if tile_sha in excluded_shas:
            continue

        try:
            cv_res = extract_schematic_from_gif(
                png_bytes,
                filename=f"{tile_id}.png",
                options=CVOptions(auto_deskew=False, enable_ocr=True, use_vision_model=True),
            )
            erc_report = run_erc(cv_res["schematic"])
            anomaly = analyze_extraction_anomalies(
                cv_res,
                erc_report,
                source_id=tile_id,
                tile_bbox=(tx, ty, tw, th),
                image_gray=tile_gray,
                image_bgr=tile_bgr,
            )
        except Exception as exc:
            errors.append({"tile_id": tile_id, "error": str(exc)})
            continue

        tile_img_path = mined_dir / f"{tile_id}.png"
        tile_lbl_path = mined_dir / f"{tile_id}.txt"
        tile_img_path.write_bytes(png_bytes)
        yolo_txt, label_bundle = build_yolo23_pseudo_labels(cv_res, tw, th)
        tile_lbl_path.write_text(yolo_txt, encoding="utf-8")

        saved_crops = extract_hard_crop_images(
            tile_bgr,
            anomaly.get("hard_crops") or [],
            crops_root / tile_id,
            pad_px=48,
        )
        erc_summary = {
            "valid": bool(erc_report.valid),
            "error_count": int(erc_report.error_count),
            "warning_count": int(erc_report.warning_count),
            "info_count": int(erc_report.info_count),
            "issue_codes": dict(Counter(iss.code for iss in erc_report.issues)),
            "unconnected_comp_ids": sorted({
                str(iss.component_id)
                for iss in erc_report.issues
                if iss.code in ("UNCONNECTED_PIN", "SHORTED_COMPONENT", "SHORTED_TRANSISTOR")
                and iss.component_id
            }),
        }
        tile_meta = {
            "tile_id": tile_id,
            "job_id": tag,
            "brand": inferred_brand,
            "source_filename": sch_path.name,
            "source_schematic": parent_source,
            "source_sha256": file_sha,
            "tile_image_sha256": tile_sha,
            "tile_bbox": [int(tx), int(ty), int(tw), int(th)],
            "pixel_bbox": [int(tx), int(ty), int(tw), int(th)] if is_native_parent else None,
            "image_size": [int(tw), int(th)],
            "activity_score": tspec["activity_score"],
            "image_path": str(tile_img_path),
            "label_path": str(tile_lbl_path),
            "harvested_at": _utc_now_iso(),
            "anomaly_score": anomaly["anomaly_score"],
            "needs_teacher": anomaly["needs_teacher"],
            "anomaly_report": anomaly,
            "erc_summary": erc_summary,
            "yolo_label_count": label_bundle["yolo_label_count"],
            "components": label_bundle["components"],
            "plus_marks": label_bundle["plus_marks"],
            "junctions": label_bundle["junctions"],
            "crossings": label_bundle["crossings"],
            "ocr_tokens": _extract_rich_ocr_tokens(cv_res),
            "hard_crop_records": saved_crops,
        }
        _write_json_atomic(tile_meta_path, tile_meta)
        mined_now.append(tile_id)

    ranked_tiles = _rebuild_mined_ranking(mined_dir)
    return {
        "source": str(sch_path),
        "brand": inferred_brand,
        "exclusion_rects_applied": len(excl_rects),
        "slice_stats": slice_stats,
        "tiles_mined_this_run": len(mined_now),
        "tile_ids": mined_now,
        "total_mined_tiles": len(ranked_tiles),
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Public API 2: Autonomous Hard-Negative Tile Mining (Zero-HITL)
# ---------------------------------------------------------------------------

# Verified non-circuit margin/table/legend/3D-package search zones for known
# vintage service manual schematics (ALL coordinates are checked at runtime
# with strict 0px overlap against `training/golden_eval/manifest.json` AND
# multi-signal zero-HITL confirmation before any tile is admitted!).
_KNOWN_BRAND_HN_ZONES: Dict[str, List[Tuple[str, Tuple[int, int, int, int], int]]] = {
    "toshiba": [
        # (region_type, (x, y, w, h), priority)
        ("3d_package_legend", (350, 3380, 1500, 3420), 10),   # 2SC941, 2SC1923, 2SC496, RC4558P, uPC1161 (strictly y < 6800 < golden 6820!)
        ("switch_table", (7550, 8370, 1900, 960), 9),         # S101..S901 switch position legend table (strictly below dashed border y=8360)
        ("connector_block", (9450, 8240, 2900, 1020), 8),     # SP TERMINAL 'A' / 'B' J502/J503
        ("title_banner", (4400, 80, 4400, 1020), 7),          # 9. SCHEMATIC DIAGRAM title banner
        ("footer_border", (4200, 8920, 3400, 1100), 6),       # Figure 16. —12— footer
        ("sheet_border_margin", (0, 100, 1440, 3260), 5),     # Left margin above 3D packages (x < 1460)
        ("sheet_border_margin", (12120, 100, 1060, 9800), 5), # Right border margin (x > 12020)
    ],
    "pioneer": [
        ("text_notes", (4430, 920, 1560, 1180), 10),          # RESISTORS/CAPACITORS/SIGNAL VOLTAGE notes (x in (4420, 6000))
        ("title_banner", (150, 120, 2600, 1220), 9),          # 2. SX-550 HG MODEL / 2.1 SCHEMATIC DIAGRAM (y < 1340)
        ("connector_block", (8440, 2220, 1060, 1800), 8),     # HEADPHONES / SPEAKER A/B / 14V/8ohm right block (x > 8420)
        ("top_header_margin", (7200, 80, 2280, 1780), 7),     # SX-550/HG top-right header & grid frame
        ("top_header_margin", (2750, 80, 3240, 920), 6),      # Top-center grid 3/4 border above switch table
        ("sheet_border_margin", (120, 5860, 5700, 920), 6),   # Bottom-left sheet frame & grid 1/2/3/D
        ("sheet_border_margin", (7120, 5760, 2380, 1020), 6), # Bottom-right sheet frame & grid 5/6
        ("sheet_border_margin", (20, 1360, 840, 4480), 5),    # Left edge grid B/C/D & input jack text labels
    ],
    "yamaha": [
        ("3d_package_legend", (10880, 950, 1750, 2720), 10),  # Right 3D packages ABOVE golden y=3680
        ("3d_package_legend", (10880, 4900, 1750, 3780), 10), # Right 3D packages + WIRE COLOR arrows BELOW golden y=4880
        ("ratings_table", (450, 6860, 3450, 1620), 9),        # RESISTOR/CAPACITOR symbol legend + FUSE/CAP table (y in [6860, 8480])
        ("title_banner", (200, 50, 12400, 1580), 7),          # SCHEMATIC DIAGRAM red banner & grid 1..11 (y < 1680)
        ("sheet_border_margin", (8200, 8750, 4400, 1300), 6), # Bottom-right sheet border (x > 8180)
    ],
}

_CIRCUIT_REFDES_RE = re.compile(r"^(?:R|C|Q|TR|VR|VC|TC|D|ZD|L|T|IC|U)\d{1,4}[A-Za-z]?$", re.I)


def _analyze_hard_negative_geometry(patch_gray: np.ndarray) -> Dict[str, Any]:
    """
    Fast deterministic geometry & wire-connectivity analysis for candidate
    hard-negative tiles. Distinguishes borders/tables/text/3D-packages from
    dense wired schematic interiors.
    """
    th, tw = patch_gray.shape[:2]
    ink = (patch_gray < 195).astype(np.uint8)
    ink_ratio = float(np.count_nonzero(ink)) / float(max(1, th * tw))

    k_len = max(20, min(40, min(tw, th) // 24))
    h_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, k_len), np.uint8))
    v_open = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k_len, 1), np.uint8))
    wire_mask = cv2.bitwise_or(h_open, v_open)
    h_ratio = float(np.count_nonzero(h_open)) / float(max(1, th * tw))
    v_ratio = float(np.count_nonzero(v_open)) / float(max(1, th * tw))
    wire_ratio = float(np.count_nonzero(wire_mask)) / float(max(1, th * tw))
    wire_balance = min(h_ratio, v_ratio) / max(1e-5, max(h_ratio, v_ratio))

    # Count H/V wire intersections (true circuit tiles have many clean T/cross junctions;
    # pure text blocks and isolated 3D package outlines have near-zero wire junctions).
    hv_cross = cv2.bitwise_and(
        cv2.dilate(h_open, np.ones((3, 3), np.uint8)),
        cv2.dilate(v_open, np.ones((3, 3), np.uint8)),
    )
    n_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(hv_cross, connectivity=8)
    wire_intersections = max(0, int(n_cc) - 1)

    # Active 4x4 grid cells
    sh, sw = max(1, th // 4), max(1, tw // 4)
    active_cells = 0
    for gy in range(4):
        for gx in range(4):
            cell = ink[gy * sh : (gy + 1) * sh, gx * sw : (gx + 1) * sw]
            if cell.size > 0 and (float(np.count_nonzero(cell)) / float(cell.size)) >= 0.008:
                active_cells += 1
    cell_coverage = active_cells / 16.0

    # Strong deterministic indicator of a real wired schematic mesh (anti-contamination guard)
    looks_like_wired_circuit = (
        wire_ratio >= 0.018
        and wire_balance >= 0.30
        and wire_intersections >= 28
        and cell_coverage >= 0.56
    )

    return {
        "ink_ratio": round(ink_ratio, 5),
        "h_ratio": round(h_ratio, 5),
        "v_ratio": round(v_ratio, 5),
        "wire_ratio": round(wire_ratio, 5),
        "wire_balance": round(wire_balance, 4),
        "wire_intersections": wire_intersections,
        "cell_coverage": round(cell_coverage, 4),
        "looks_like_wired_circuit": looks_like_wired_circuit,
    }


def _discover_generic_hn_zones(bgr: np.ndarray) -> List[Tuple[str, Tuple[int, int, int, int], int]]:
    """
    Autonomous non-circuit perimeter zone proposal for arbitrary uploaded
    schematics not listed in `_KNOWN_BRAND_HN_ZONES`.
    """
    ih, iw = bgr.shape[:2]
    bw_top = max(640, min(1280, int(round(0.12 * ih))))
    bw_side = max(640, min(1400, int(round(0.11 * iw))))
    return [
        ("top_header_margin", (0, 0, iw, min(ih, bw_top)), 6),
        ("sheet_border_margin", (0, max(0, ih - bw_top), iw, min(ih, bw_top)), 6),
        ("sheet_border_margin", (0, 0, min(iw, bw_side), ih), 5),
        ("sheet_border_margin", (max(0, iw - bw_side), 0, min(iw, bw_side), ih), 5),
    ]


def harvest_hard_negative_tiles(
    *,
    staging_root: Optional[Path] = None,
    archive_root: Optional[Path] = None,
    schematic_sources: Optional[Sequence[Dict[str, Any]]] = None,
    golden_manifest_path: Optional[Path] = None,
    exclude_golden_rects: Optional[Dict[str, List[Tuple[int, int, int, int]]]] = None,
    distiller: Optional[Any] = None,
    target_total: int = 48,
    max_per_brand: int = 20,
    max_teacher_verifications: int = 10,
    yolo_conf_probe: float = 0.18,
) -> Dict[str, Any]:
    """
    Autonomous Zero-HITL Hard-Negative Tile Miner.

    Scans strictly non-golden margin, text/notes, switch/ratings table, title
    block, connector legend, and 3D semiconductor/IC package regions across
    stored & real schematics (Pioneer SX-550, Yamaha CR-620, Toshiba SA-725,
    plus any unique large sheets in `archive_root`), finds regions where active
    YOLO currently fires false positives (or high-value dense non-circuit
    structures at native runtime tile scales), and admits ONLY tiles confirmed
    by strict multi-signal zero-HITL checks:
      - Strictly 0px overlap against ALL frozen golden eval exclusion rects,
        tile IDs, and SHA-256 hashes (`training/golden_eval/manifest.json`);
      - Deterministic non-circuit geometry / zero-wired-circuit-mesh veto;
      - Selective Gemini Teacher confirmation (`verify_hard_negative_tile` ->
        `is_non_circuit == True` and `real_circuit_component_count == 0`) on
        top FP-triggering & borderline regions when `distiller` is supplied.

    Writes `<tile_id>.png`, empty `<tile_id>.txt` YOLO label, and `<tile_id>.json`
    provenance into `staging_root/hard_negatives/`.
    """
    from backend.cv_pipeline import rotate_image_ccw
    from backend.vision_model import DEFAULT_WEIGHTS_PATH, VisionDetector

    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    hn_dir = stage_dir / "hard_negatives"
    hn_dir.mkdir(parents=True, exist_ok=True)

    exclusions = load_golden_exclusions(
        manifest_path=golden_manifest_path,
        extra_rects=exclude_golden_rects,
    )
    excluded_shas: Set[str] = exclusions["excluded_sha256s"]
    excluded_tile_ids: Set[str] = exclusions["excluded_tile_ids"]

    # Build deduplicated list of full schematics to scan
    sources: List[Dict[str, Any]] = []
    seen_src_shas: Set[str] = set()

    if schematic_sources is not None:
        raw_sources = list(schematic_sources)
    else:
        raw_sources = []
        # 1. Canonical parent schematics from golden manifest (Pioneer, Yamaha, Toshiba)
        for brand_key, pinfo in sorted((exclusions.get("parent_schematics_by_brand") or {}).items()):
            rel = str(pinfo.get("source_schematic") or "")
            if not rel:
                continue
            cand_p = Path(rel)
            if not cand_p.is_absolute():
                cand_p = _REPO_ROOT / cand_p
            if cand_p.is_file():
                raw_sources.append({
                    "brand": brand_key,
                    "path": cand_p,
                    "source_schematic": rel,
                    "rotate_ccw": int(pinfo.get("rotate_ccw", 0) or 0),
                    "is_native_parent": True,
                })
        # 2. Any additional unique non-golden large sheets in archive_root
        roots = [Path(archive_root)] if archive_root is not None else [p for p in DEFAULT_ARCHIVE_DIRS if p.is_dir()]
        for root in roots:
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                mp = child / "metadata.json"
                if not child.is_dir() or not mp.is_file():
                    continue
                try:
                    meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not bool(meta.get("store_for_training", False)):
                    continue
                img_p, upright = _locate_job_image(child, meta)
                if img_p is None:
                    continue
                msha = str(meta.get("sha256") or "").strip().lower()
                fsha = _sha256_file(img_p).lower()
                if (msha and msha in excluded_shas) or (fsha in excluded_shas):
                    continue
                fname = str(meta.get("filename") or img_p.name)
                if Path(fname).stem.lower() in excluded_tile_ids or _norm_key(Path(fname).stem) in excluded_tile_ids:
                    continue
                eff_sha = msha or fsha
                # Skip lower-res alternate scans of a brand we already have at full native resolution
                b_guess = (exclusions.get("parent_sha_to_brand") or {}).get(eff_sha) or _infer_brand_from_name(fname)
                if b_guess and any(s.get("brand") == b_guess and s.get("is_native_parent") for s in raw_sources):
                    continue
                raw_sources.append({
                    "brand": b_guess or "archive",
                    "path": img_p,
                    "source_schematic": fname,
                    "rotate_ccw": 0 if upright else int(meta.get("page_rotation_deg") or 0),
                    "is_native_parent": False,
                    "sha256": eff_sha,
                })

    for src in raw_sources:
        p = Path(src["path"])
        if not p.is_file():
            continue
        sha = str(src.get("sha256") or _sha256_file(p)).lower()
        if sha in seen_src_shas or sha in excluded_shas:
            continue
        seen_src_shas.add(sha)
        sources.append({**src, "path": p, "sha256": sha})

    detector = VisionDetector(weights_path=DEFAULT_WEIGHTS_PATH)
    if not detector.is_available:
        raise RuntimeError(f"VisionDetector weights unavailable: {DEFAULT_WEIGHTS_PATH}")

    admitted_records: List[Dict[str, Any]] = []
    rejected_by_teacher: List[Dict[str, Any]] = []
    skipped_golden_overlap = 0
    teacher_checks_used = 0
    brand_counts: Counter = Counter()
    region_counts: Counter = Counter()

    for src in sources:
        brand = str(src["brand"]).lower()
        sch_path: Path = src["path"]
        src_rel = str(src.get("source_schematic") or sch_path.name)
        rot = int(src.get("rotate_ccw") or 0) % 360

        bgr = cv2.imread(str(sch_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.size == 0:
            continue
        if rot in (90, 180, 270):
            bgr = rotate_image_ccw(bgr, rot)
        ih, iw = bgr.shape[:2]
        if max(iw, ih) < 800:
            continue

        excl_rects = _resolve_exclusion_rects_for_job(
            exclusions,
            job_id=f"hn_{brand}",
            filename=sch_path.name,
            sha256=src["sha256"],
            img_w=iw,
            img_h=ih,
        )
        # Belt-and-suspenders: also directly merge brand/schematic rects from manifest
        for k in (brand, src_rel, sch_path.name):
            if k in (exclusions.get("rects_by_key") or {}):
                for r in exclusions["rects_by_key"][k]:
                    if r not in excl_rects:
                        excl_rects.append(r)

        zones = _KNOWN_BRAND_HN_ZONES.get(brand) if src.get("is_native_parent") else None
        if not zones:
            zones = _discover_generic_hn_zones(bgr)

        # Generate multi-scale native candidate windows inside non-circuit zones
        candidates: List[Dict[str, Any]] = []
        seen_boxes: Set[Tuple[int, int, int, int]] = set()

        for region_type, (zx, zy, zw, zh), prio in zones:
            zx0 = max(0, min(iw - 1, int(zx)))
            zy0 = max(0, min(ih - 1, int(zy)))
            zx1 = max(zx0 + 1, min(iw, int(zx + zw)))
            zy1 = max(zy0 + 1, min(ih, int(zy + zh)))
            act_w = zx1 - zx0
            act_h = zy1 - zy0
            if act_w < 512 or act_h < 512:
                continue

            # Probe native square & near-square runtime scales (matching YOLO 640px inference)
            scale_specs: List[Tuple[int, int, int]] = [
                (min(960, act_w), min(960, act_h), 560),
                (min(1120, act_w), min(1024, act_h), 720),
            ]
            if region_type in ("3d_package_legend", "text_notes", "switch_table", "ratings_table"):
                scale_specs.insert(0, (min(800, act_w), min(800, act_h), 480))

            for tw, th, stride in scale_specs:
                if tw < 512 or th < 512:
                    continue
                xs = list(range(zx0, max(zx0, zx1 - tw) + 1, stride))
                if not xs or xs[-1] < zx1 - tw:
                    xs.append(zx1 - tw)
                ys = list(range(zy0, max(zy0, zy1 - th) + 1, stride))
                if not ys or ys[-1] < zy1 - th:
                    ys.append(zy1 - th)

                for y0 in ys:
                    for x0 in xs:
                        rect = (int(x0), int(y0), int(tw), int(th))
                        if rect in seen_boxes:
                            continue
                        seen_boxes.add(rect)

                        # STRICT 0px overlap check against ALL frozen golden exclusion rects
                        if any(_rects_overlap_strict(rect, er) for er in excl_rects):
                            skipped_golden_overlap += 1
                            continue

                        patch_bgr = bgr[y0 : y0 + th, x0 : x0 + tw]
                        patch_gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
                        geom = _analyze_hard_negative_geometry(patch_gray)
                        if geom["ink_ratio"] < 0.010 or geom["ink_ratio"] > 0.48:
                            continue
                        # Anti-contamination deterministic veto on unknown/generic zones
                        if geom["looks_like_wired_circuit"] and not src.get("is_native_parent"):
                            continue

                        # Probe active YOLO for false positives at conf=yolo_conf_probe and 0.25
                        vres = detector.detect(patch_bgr, conf_threshold=float(yolo_conf_probe))
                        dets = list(vres.detections) if vres is not None else []
                        dets_025 = [d for d in dets if float(d.confidence) >= 0.25]
                        fp_classes_025 = Counter(str(d.comp_type) for d in dets_025)
                        fp_classes_all = Counter(str(d.comp_type) for d in dets)

                        # Keep windows that fire YOLO FPs OR represent dense high-value non-circuit
                        # tables/notes/3D-packages/banners/connectors (ink >= 0.022)
                        is_high_value_non_fp = (
                            region_type in ("3d_package_legend", "text_notes", "switch_table", "ratings_table", "connector_block", "title_banner")
                            and geom["ink_ratio"] >= 0.020
                        )
                        if len(dets) == 0 and not is_high_value_non_fp:
                            continue

                        candidates.append({
                            "brand": brand,
                            "source_schematic": src_rel,
                            "region_type": region_type,
                            "priority": prio,
                            "rect": rect,
                            "geom": geom,
                            "fps_025": len(dets_025),
                            "fps_018": len(dets),
                            "fp_classes_025": dict(fp_classes_025),
                            "fp_classes_018": dict(fp_classes_all),
                            "max_fp_conf": round(max((float(d.confidence) for d in dets), default=0.0), 4),
                            "is_native_parent": bool(src.get("is_native_parent")),
                        })

        # Rank candidates: prioritize YOLO FPs (especially >=0.25), high-priority 3D/table/notes zones, rich ink
        candidates.sort(
            key=lambda c: (
                -int(c["fps_025"] > 0),
                -int(c["fps_025"]),
                -int(c["fps_018"]),
                -int(c["priority"]),
                -float(c["geom"]["ink_ratio"]),
                c["rect"],
            )
        )

        # Select spatially diverse tiles (IoU <= 0.30) with multi-signal + selective Gemini confirmation
        selected_for_brand: List[Dict[str, Any]] = []
        per_region_cap = max(4, int(max_per_brand) // 2)
        brand_region_counts: Counter = Counter()

        for cand in candidates:
            if len(selected_for_brand) >= int(max_per_brand):
                break
            if len(admitted_records) + len(selected_for_brand) >= int(target_total):
                break
            rect = cand["rect"]
            rtype = cand["region_type"]
            if brand_region_counts[rtype] >= per_region_cap:
                continue
            if any(iou_xywh(rect, prev["rect"]) > 0.30 for prev in selected_for_brand):
                continue

            x0, y0, tw, th = rect
            patch_bgr = bgr[y0 : y0 + th, x0 : x0 + tw].copy()
            ok_enc, png_buf = cv2.imencode(".png", patch_bgr)
            if not ok_enc:
                continue
            png_bytes = png_buf.tobytes()
            tile_sha = hashlib.sha256(png_bytes).hexdigest()
            if tile_sha in excluded_shas:
                skipped_golden_overlap += 1
                continue

            # Decide whether to run selective Gemini Teacher confirmation:
            # Verify top FP-firing tiles, 3D package / connector / table tiles, or any borderline wire tile
            needs_teacher_check = (
                distiller is not None
                and hasattr(distiller, "verify_hard_negative_tile")
                and not getattr(distiller, "dry_run", True)
                and teacher_checks_used < int(max_teacher_verifications)
                and (
                    cand["fps_025"] >= 1
                    or cand["geom"]["looks_like_wired_circuit"]
                    or rtype in ("3d_package_legend", "connector_block", "text_notes", "switch_table", "ratings_table")
                    and brand_region_counts[rtype] == 0
                )
            )

            teacher_verified = False
            teacher_reason = ""
            confirmation_mode = "deterministic_non_circuit_heuristic"

            if needs_teacher_check:
                t_res = distiller.verify_hard_negative_tile(
                    patch_bgr,
                    {
                        "brand": brand,
                        "region_type": rtype,
                        "pixel_bbox": list(rect),
                        "yolo_fp_classes": cand["fp_classes_018"],
                    },
                )
                if t_res.get("teacher_status") == "ok":
                    teacher_checks_used += 1
                    is_hn_ok = bool(t_res.get("is_non_circuit", False)) and int(t_res.get("real_circuit_component_count", 0)) == 0
                    teacher_reason = str(t_res.get("reason") or "")
                    if not is_hn_ok:
                        rejected_by_teacher.append({
                            "brand": brand,
                            "region_type": rtype,
                            "pixel_bbox": list(rect),
                            "teacher_region_type": t_res.get("region_type"),
                            "real_circuit_component_count": t_res.get("real_circuit_component_count"),
                            "reason": teacher_reason,
                        })
                        continue
                    teacher_verified = True
                    confirmation_mode = "gemini_teacher_verified"
                    if t_res.get("region_type") and t_res["region_type"] not in ("unknown", "real_circuit", "mixed"):
                        rtype = str(t_res["region_type"])
            elif cand["geom"]["looks_like_wired_circuit"]:
                # Never admit a tile with dense wired circuit geometry without Teacher confirmation!
                continue

            idx_num = len(selected_for_brand) + 1
            safe_rt = re.sub(r"[^a-z0-9_]+", "_", rtype.lower()).strip("_")[:24]
            tile_id = f"hn_{brand}_{safe_rt}_{idx_num:02d}_x{x0}_y{y0}"

            img_file = hn_dir / f"{tile_id}.png"
            lbl_file = hn_dir / f"{tile_id}.txt"
            meta_file = hn_dir / f"{tile_id}.json"

            img_file.write_bytes(png_bytes)
            lbl_file.write_text("", encoding="utf-8")  # Strictly empty YOLO label (0 objects)

            prov = {
                "tile_id": tile_id,
                "brand": brand,
                "source_schematic": src_rel,
                "source_sha256": src["sha256"],
                "pixel_bbox": [int(x0), int(y0), int(tw), int(th)],
                "image_size": [int(tw), int(th)],
                "image_sha256": tile_sha,
                "image_path": str(img_file),
                "label_path": str(lbl_file),
                "hard_negative": True,
                "region_type": rtype,
                "yolo_fp_count": int(cand["fps_025"]),
                "yolo_fp_count_018": int(cand["fps_018"]),
                "yolo_fp_classes": cand["fp_classes_025"],
                "yolo_fp_classes_018": cand["fp_classes_018"],
                "max_fp_conf": cand["max_fp_conf"],
                "geometry": cand["geom"],
                "confirmation_mode": confirmation_mode,
                "teacher_verified": teacher_verified,
                "teacher_reason": teacher_reason,
                "golden_overlap_verified_zero": True,
                "created_at": _utc_now_iso(),
            }
            _write_json_atomic(meta_file, prov)

            selected_for_brand.append({**cand, "tile_id": tile_id, "provenance": prov})
            brand_region_counts[cand["region_type"]] += 1
            brand_counts[brand] += 1
            region_counts[rtype] += 1

        admitted_records.extend(s["provenance"] for s in selected_for_brand)

    manifest_payload = {
        "updated_at": _utc_now_iso(),
        "total_hard_negatives": len(admitted_records),
        "by_brand": dict(brand_counts),
        "by_region_type": dict(region_counts),
        "teacher_verified_count": sum(1 for r in admitted_records if r["teacher_verified"]),
        "teacher_checks_used": teacher_checks_used,
        "teacher_rejected_count": len(rejected_by_teacher),
        "with_yolo_fp_025": sum(1 for r in admitted_records if r["yolo_fp_count"] > 0),
        "with_yolo_fp_018": sum(1 for r in admitted_records if r["yolo_fp_count_018"] > 0),
        "skipped_golden_overlap_windows": skipped_golden_overlap,
        "golden_overlap_verified_zero": True,
        "tiles": admitted_records,
        "rejected_by_teacher": rejected_by_teacher,
    }
    _write_json_atomic(hn_dir / "manifest.json", manifest_payload)
    return {
        "output_dir": str(hn_dir),
        "manifest_path": str(hn_dir / "manifest.json"),
        **manifest_payload,
    }


# ---------------------------------------------------------------------------
# Public API 3: Harvest Self-Labeled High-Confidence OCR Crops (OCR v2 Ready)
# ---------------------------------------------------------------------------

_SUBSCRIPT_CHARS = frozenset("₀₁₂₃₄₅₆₇₈₉")


def _refdes_prefix(text: str) -> str:
    m = re.match(r"^([A-Za-z]{1,3})\d", str(text or "").strip())
    return m.group(1).upper() if m else ""


def _is_valid_ocr_label(text: str, kind: str) -> bool:
    s = str(text or "").strip()
    if not s or len(s) > 18:
        return False
    # Reject non-ASCII / CJK noise (vintage electronics vocab only)
    if any(ord(ch) > 127 for ch in s):
        return False
    if kind == "refdes":
        return bool(re.fullmatch(r"[A-Za-z]{1,3}\d{1,4}(?:-[A-Za-z0-9]{1,2}|[A-Za-z])?", s))
    if kind == "value":
        return bool(re.fullmatch(r"[0-9][0-9A-Za-z./+-]{0,11}", s))
    if kind == "part_number":
        return bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/-]{2,15}", s))
    return False


def _detect_lowered_subscript(patch_gray: np.ndarray, text: str, raw_text: str, direction: str) -> bool:
    """
    Detect whether a horizontal RefDes crop exhibits vintage lowered-subscript
    digits (e.g. Pioneer/Toshiba R₅₇, C₁₀₈) via raw Unicode subscripts or
    ink vertical centroid shift between leading letter(s) and trailing digits.
    """
    if any(ch in _SUBSCRIPT_CHARS for ch in str(raw_text or "")):
        return True
    if str(direction or "H").upper() != "H":
        return False
    if not re.fullmatch(r"[A-Za-z]{1,2}\d{1,4}[A-Za-z]?", str(text or "").strip()):
        return False
    if patch_gray is None or patch_gray.size == 0 or patch_gray.shape[0] < 10 or patch_gray.shape[1] < 12:
        return False
    bg = float(np.percentile(patch_gray, 88))
    thr = min(205, max(110, int(round(bg - 35))))
    ys, xs = np.nonzero(patch_gray < thr)
    if ys.size < 16:
        return False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    th, tw = y1 - y0, x1 - x0
    if th < 8 or tw < 10:
        return False
    split_x = x0 + max(3, int(round(tw * 0.36)))
    left_mask = xs < split_x
    right_mask = xs >= split_x
    if np.count_nonzero(left_mask) < 6 or np.count_nonzero(right_mask) < 6:
        return False
    left_cy = float(np.mean(ys[left_mask]))
    right_cy = float(np.mean(ys[right_mask]))
    left_bot = float(np.percentile(ys[left_mask], 92))
    right_bot = float(np.percentile(ys[right_mask], 92))
    return (right_cy - left_cy) >= 0.14 * th and (right_bot - left_bot) >= 0.06 * th


def _is_tile_excluded_for_ocr(
    tm: Dict[str, Any],
    img_path: Path,
    exclusions: Dict[str, Any],
) -> bool:
    """Strictly verify a tile does not overlap Golden Eval or Gemini OCR Val sets."""
    excl_ocr_ids: Set[str] = exclusions.get("excluded_ocr_tile_ids") or exclusions.get("excluded_tile_ids") or set()
    excl_shas: Set[str] = exclusions.get("excluded_sha256s") or set()

    tile_id = str(tm.get("tile_id") or img_path.stem).strip()
    if tile_id.lower() in excl_ocr_ids or _norm_key(tile_id) in excl_ocr_ids:
        return True
    src_fname = str(tm.get("source_filename") or "")
    if src_fname and (Path(src_fname).stem.lower() in excl_ocr_ids or _norm_key(Path(src_fname).stem) in excl_ocr_ids):
        return True

    for sha_cand in (tm.get("tile_image_sha256"), tm.get("source_sha256")):
        if sha_cand and str(sha_cand).strip().lower() in excl_shas:
            return True
    if img_path.is_file() and _sha256_file(img_path).lower() in excl_shas:
        return True

    pbb = tm.get("pixel_bbox")
    if isinstance(pbb, (list, tuple)) and len(pbb) == 4:
        brand = str(tm.get("brand") or "").strip().lower()
        src_sch = str(tm.get("source_schematic") or "").strip()
        rect = (int(pbb[0]), int(pbb[1]), int(pbb[2]), int(pbb[3]))
        rects_by_key = exclusions.get("rects_by_key") or {}
        for k in (brand, src_sch, Path(src_sch).name if src_sch else ""):
            if k and k in rects_by_key:
                if any(_rects_overlap_strict(rect, er) for er in rects_by_key[k]):
                    return True
    return False


def harvest_self_labeled_ocr_crops(
    staging_root: Optional[Path] = None,
    *,
    min_ocr_score: float = 0.72,
    min_comp_conf: float = 0.68,
    max_crops: int = 800,
    pad_px: int = 4,
    golden_manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Harvest high-value, physics-consistent & Teacher-verified OCR text crops
    from mined and consensus-accepted tiles into `staging_root/accepted_ocr/`
    for zero-HITL CRNN self-training.

    Strictly excludes ALL golden eval tiles/rects/SHA-256s AND all held-out
    `training/gemini_ocr_dataset/crops_val.jsonl` tiles!

    Accepts a token ONLY when:
      1. Physics + Prefix + OCR v2 match: assigned to a detected component with
         `confidence >= min_comp_conf` and ZERO ERC pin/short errors on that
         component, text matches the component's assigned `refdes`/`value`/
         `part_number` (NEVER synthetic auto-numbers!), satisfies electronics
         vocabulary/prefix consistency, AND has `score >= min_ocr_score`
         (or `score >= 0.60` for vertical/lowered-subscript tokens corroborated
         by `assigned_element_id` + prefix compatibility + high YOLO conf >= 0.78); OR
      2. Teacher-verified OCR match from `accepted/meta/*.json` (where Gemini
         Teacher corroborated the component & printed label on an unlabeled/
         low-conf/subscript/vertical crop).
    """
    stage_dir = Path(staging_root) if staging_root is not None else DEFAULT_STAGING_ROOT
    mined_dir = stage_dir / "mined_tiles"
    accepted_meta_dir = stage_dir / "accepted" / "meta"
    out_dir = stage_dir / "accepted_ocr"
    manifest_path = out_dir / "manifest.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    exclusions = load_golden_exclusions(manifest_path=golden_manifest_path)

    # Load existing manifest entries so harvesting is idempotent
    existing_records: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = str(rec.get("crop_id") or "")
                if cid:
                    existing_records[cid] = rec
            except Exception:
                continue

    meta_files: List[Tuple[Path, bool]] = []
    if mined_dir.is_dir():
        meta_files.extend((mp, False) for mp in sorted(mined_dir.glob("*.meta.json")))
    if accepted_meta_dir.is_dir():
        meta_files.extend((mp, True) for mp in sorted(accepted_meta_dir.glob("*.json")))

    new_count = 0
    skipped_excluded_tiles = 0
    by_kind: Counter = Counter(rec.get("kind", "unknown") for rec in existing_records.values())
    by_brand: Counter = Counter(rec.get("brand", "unknown") for rec in existing_records.values())
    by_orientation: Counter = Counter(rec.get("orientation", rec.get("direction", "H")) for rec in existing_records.values())
    subscript_count = sum(1 for rec in existing_records.values() if rec.get("has_subscript"))
    teacher_verified_count = sum(1 for rec in existing_records.values() if rec.get("teacher_verified"))

    # Deduplicate same physical (source_tile, bbox_bucket, normalized_text) across mined + accepted passes
    seen_geom_keys: Set[Tuple[str, int, int, str]] = set()
    for rec in existing_records.values():
        bb = rec.get("bbox")
        if isinstance(bb, list) and len(bb) == 4:
            seen_geom_keys.add((str(rec.get("source_id") or ""), int(bb[0]) // 8, int(bb[1]) // 8, str(rec.get("text") or "").upper()))

    for mp, is_accepted_meta in meta_files:
        if new_count >= int(max_crops):
            break
        try:
            tm = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue

        tile_id = str(tm.get("tile_id") or mp.stem.replace(".meta", ""))
        img_path = Path(str(tm.get("image_path") or ""))
        if not img_path.is_file():
            img_path = (stage_dir / "accepted" / "images" / f"{tile_id}.png") if is_accepted_meta else (mined_dir / f"{tile_id}.png")
        if not img_path.is_file():
            continue

        # STRICT ZERO-LEAKAGE GUARD (Golden Eval + Gemini OCR Val)
        if _is_tile_excluded_for_ocr(tm, img_path, exclusions):
            skipped_excluded_tiles += 1
            continue

        gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if gray is None or gray.size == 0:
            continue
        ih, iw = gray.shape[:2]

        brand = str(tm.get("brand") or _infer_brand_from_name(str(tm.get("source_filename") or tile_id)) or "unknown").lower()
        src_sch = str(tm.get("source_schematic") or tm.get("source_filename") or "")
        parent_pbb = tm.get("pixel_bbox")
        erc_bad_ids = set((tm.get("erc_summary") or {}).get("unconnected_comp_ids") or ())
        comps = tm.get("accepted_components") if is_accepted_meta else (tm.get("components") or [])
        tokens = tm.get("ocr_tokens") or []
        if is_accepted_meta and not tokens:
            # Pull rich OCR tokens from matching mined_tiles meta if accepted meta didn't embed them
            mined_mp = mined_dir / f"{tile_id}.meta.json"
            if mined_mp.is_file():
                try:
                    m_tm = json.loads(mined_mp.read_text(encoding="utf-8"))
                    tokens = m_tm.get("ocr_tokens") or []
                    if brand == "unknown":
                        brand = str(m_tm.get("brand") or "unknown").lower()
                    if not src_sch:
                        src_sch = str(m_tm.get("source_schematic") or "")
                    if parent_pbb is None:
                        parent_pbb = m_tm.get("pixel_bbox")
                except Exception:
                    _log.warning("upload_harvester.harvest_self_labeled_ocr_crops: optional step failed", exc_info=True)

        # Index clean high-confidence components
        clean_comps = [
            c for c in (comps or ())
            if isinstance(c, dict)
            and (is_accepted_meta or float(c.get("confidence", 0.0) or 0.0) >= float(min_comp_conf))
            and (is_accepted_meta or str(c.get("id") or "") not in erc_bad_ids)
            and isinstance(c.get("bbox"), list)
            and len(c["bbox"]) == 4
        ]
        comp_by_id = {str(c.get("id") or ""): c for c in clean_comps if c.get("id")}
        if not clean_comps or not tokens:
            continue

        for t_idx, tok in enumerate(tokens):
            if new_count >= int(max_crops):
                break
            if not isinstance(tok, dict):
                continue
            score = float(tok.get("score", 0.0) or 0.0)
            role = str(tok.get("kind") or tok.get("role") or "").lower()
            if role not in ("refdes", "value", "part_number"):
                continue
            text = str(tok.get("text") or "").strip()
            raw_text = str(tok.get("raw_text") or text).strip()
            if not _is_valid_ocr_label(text, role):
                continue
            tbb = tok.get("bbox")
            if not isinstance(tbb, list) or len(tbb) != 4:
                continue
            tx, ty, tw, th = [int(round(float(v))) for v in tbb]
            if tw < 6 or th < 6:
                continue

            direction = str(tok.get("direction") or "H").upper()
            is_vertical = direction in ("V", "V_DOWN")
            assigned_id = str(tok.get("assigned_element_id") or "")

            # Match component directly by assigned_element_id first, then nearest clean component
            matched_comp: Optional[Dict[str, Any]] = None
            tcx, tcy = tx + 0.5 * tw, ty + 0.5 * th

            def _comp_matches_token(c: Dict[str, Any]) -> bool:
                ctype = str(c.get("type") or "").lower()
                if role == "refdes":
                    # Never harvest auto-numbered RefDes!
                    if str(c.get("refdes_source") or "ocr").lower() not in ("ocr", "teacher", "consensus", ""):
                        return False
                    if str(c.get("refdes") or "").strip().upper() != text.upper():
                        return False
                    pref = _refdes_prefix(text)
                    compat = _REFDES_PREFIX_COMPAT.get(pref)
                    if compat is not None and ctype not in compat:
                        return False
                    return True
                if role == "value":
                    return str(c.get("value") or "").strip().lower() == text.lower()
                if role == "part_number":
                    return str(c.get("part_number") or "").strip().upper() == text.upper()
                return False

            if assigned_id and assigned_id in comp_by_id and _comp_matches_token(comp_by_id[assigned_id]):
                matched_comp = comp_by_id[assigned_id]
            else:
                best_dist = 120.0
                for c in clean_comps:
                    if not _comp_matches_token(c):
                        continue
                    cbx, cby, cbw, cbh = c["bbox"]
                    d = math.hypot(tcx - (cbx + 0.5 * cbw), tcy - (cby + 0.5 * cbh))
                    if d < best_dist:
                        best_dist = d
                        matched_comp = c

            if matched_comp is None:
                continue

            is_teacher_comp = is_accepted_meta and "teacher" in str(matched_comp.get("consensus_reason") or "").lower()
            comp_conf = float(matched_comp.get("confidence", 0.0) or 0.0)

            # Extract crop patch first so subscript check can run before thresholding
            x0 = max(0, tx - pad_px)
            y0 = max(0, ty - pad_px)
            x1 = min(iw, tx + tw + pad_px)
            y1 = min(ih, ty + th + pad_px)
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
                continue

            has_sub = (role == "refdes") and _detect_lowered_subscript(patch, text, raw_text, direction)

            # Score gate: allow slightly lower OCR score (0.60) for vertical/subscript tokens
            # corroborated by exact component match + high YOLO confidence, OR Teacher-verified!
            if not is_teacher_comp:
                if not bool(tok.get("used", False)):
                    continue
                eff_min_score = float(min_ocr_score)
                if (is_vertical or has_sub) and comp_conf >= 0.78:
                    eff_min_score = min(eff_min_score, 0.60)
                if score < eff_min_score:
                    continue

            norm_text = text.upper() if role in ("refdes", "part_number") else text
            gkey = (tile_id, tx // 8, ty // 8, norm_text.upper())
            if gkey in seen_geom_keys:
                continue

            crop_id = f"{tile_id}_ocr_{role}_{t_idx:03d}"
            if crop_id in existing_records:
                continue

            # Orient vertical bottom-to-top labels upright horizontally for CRNN ingestion
            if direction == "V" and patch.shape[0] > patch.shape[1] * 1.15:
                patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
            elif direction == "V_DOWN" and patch.shape[0] > patch.shape[1] * 1.15:
                patch = cv2.rotate(patch, cv2.ROTATE_90_COUNTERCLOCKWISE)

            png_file = out_dir / f"{crop_id}.png"
            json_file = out_dir / f"{crop_id}.json"
            if not cv2.imwrite(str(png_file), patch):
                continue

            reason_tag = (
                "teacher_corroborated_ocr_match"
                if is_teacher_comp
                else (
                    "physics_clean_subscript_ocr_match"
                    if has_sub
                    else ("physics_clean_vertical_ocr_match" if is_vertical else "physics_clean_component_ocr_match")
                )
            )
            rec = {
                "crop_id": crop_id,
                "text": norm_text,
                "label": norm_text,
                "kind": role,
                "category": role,
                "brand": brand,
                "tile_id": tile_id,
                "source_id": tile_id,
                "source_schematic": src_sch,
                "parent_pixel_bbox": parent_pbb,
                "comp_type": matched_comp["type"],
                "component_id": matched_comp["id"],
                "source_image": str(img_path),
                "image_path": str(png_file),
                "bbox": [tx, ty, tw, th],
                "direction": direction,
                "orientation": direction,
                "has_subscript": has_sub,
                "ocr_score": round(score, 4),
                "component_confidence": round(comp_conf, 4),
                "teacher_verified": is_teacher_comp,
                "consensus_reason": reason_tag,
                "created_at": _utc_now_iso(),
            }
            _write_json_atomic(json_file, rec)
            existing_records[crop_id] = rec
            seen_geom_keys.add(gkey)
            by_kind[role] += 1
            by_brand[brand] += 1
            by_orientation[direction] += 1
            if has_sub:
                subscript_count += 1
            if is_teacher_comp:
                teacher_verified_count += 1
            new_count += 1

    # Rewrite deduplicated manifest.jsonl atomically
    tmp_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as mf:
        for cid in sorted(existing_records.keys()):
            mf.write(json.dumps(existing_records[cid]) + "\n")
    os.replace(tmp_manifest, manifest_path)

    return {
        "crops_harvested_this_run": new_count,
        "total_accepted_ocr": len(existing_records),
        "skipped_excluded_tiles": skipped_excluded_tiles,
        "by_kind": dict(by_kind),
        "by_brand": dict(by_brand),
        "by_orientation": dict(by_orientation),
        "subscript_count": subscript_count,
        "teacher_verified_count": teacher_verified_count,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
    }
