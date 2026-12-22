"""
Single source of truth for RetroSchem training paths, brand & schematic metadata,
dataset registry (strictly separating `real` vs `synthetic` origins), and zero-leakage
evaluation exclusions.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
TRAINING_ROOT: Path = REPO_ROOT / "training"
SCHEMATICS_DIR: Path = REPO_ROOT / "schematics"
WEIGHTS_DIR: Path = REPO_ROOT / "backend" / "vision_model" / "weights"
STAGING_DIR: Path = TRAINING_ROOT / "self_improve_staging"
CATALOG_PATH: Path = TRAINING_ROOT / "catalog.json"

DEFAULT_GEMINI_PROJECT: str = os.environ.get("GOOGLE_CLOUD_PROJECT", "vofitserov-retroschem-test")
DEFAULT_GEMINI_MODEL: str = os.environ.get("RETROSCHEM_GEMINI_MODEL", "gemini-4-neon")

# ---------------------------------------------------------------------------
# Brand & Vintage Schematic Model Registry
# ---------------------------------------------------------------------------

BRAND_REGISTRY: Dict[str, Dict[str, Any]] = {
    "pioneer": {
        "name": "Pioneer",
        "origin": "real",
        "description": "Pioneer SX-series vintage stereo receiver schematics (SX-550, SX-626, SX-727, SX-750, SX-780, SX-3700).",
    },
    "yamaha": {
        "name": "Yamaha",
        "origin": "real",
        "description": "Yamaha CR-series Natural Sound stereo receiver schematics (CR-600, CR-620, CR-800, CR-1020).",
    },
    "toshiba": {
        "name": "Toshiba",
        "origin": "real",
        "description": "Toshiba SA-series vintage stereo receiver schematics (SA-304, SA-400, SA-500, SA-725).",
    },
    "gemini_ic": {
        "name": "Gemini Synthetic",
        "origin": "synthetic",
        "description": "Gemini AI-generated synthetic DIP/SIP multi-pin IC schematic tiles.",
    },
    "synthetic": {
        "name": "Procedural Synthetic",
        "origin": "synthetic",
        "description": "Programmatically synthesized schematic scenes, specialist crystals/bridges/ports, and 5-class text tiles.",
    },
}

BRAND_ORDER: Tuple[str, ...] = ("pioneer", "yamaha", "toshiba", "gemini_ic", "synthetic")

SCHEMATIC_MODEL_NAMES: Dict[str, Tuple[str, str]] = {
    # schematic_id -> (canonical_brand, human_model_name)
    "pioneer_sx550": ("pioneer", "Pioneer SX-550"),
    "pioneer_sx626": ("pioneer", "Pioneer SX-626"),
    "pioneer_sx727": ("pioneer", "Pioneer SX-727"),
    "pioneer_sx750": ("pioneer", "Pioneer SX-750"),
    "pioneer_sx780": ("pioneer", "Pioneer SX-780"),
    "pioneer_sx3700": ("pioneer", "Pioneer SX-3700"),
    "yamaha_cr600": ("yamaha", "Yamaha CR-600"),
    "yamaha_cr620": ("yamaha", "Yamaha CR-620"),
    "yamaha_cr800": ("yamaha", "Yamaha CR-800"),
    "yamaha_cr1020": ("yamaha", "Yamaha CR-1020"),
    "toshiba_sa304": ("toshiba", "Toshiba SA-304"),
    "toshiba_sa400": ("toshiba", "Toshiba SA-400"),
    "toshiba_sa500": ("toshiba", "Toshiba SA-500"),
    "toshiba_sa725": ("toshiba", "Toshiba SA-725"),
}

_SCHEMATIC_FILE_TO_ID: Dict[str, str] = {
    "360edf-tuner.png": "pioneer_sx550",
    "pioneer_sx550.png": "pioneer_sx550",
    "pioneer_sx550_overview.jpg": "pioneer_sx550",
    "pioneer_sx626.png": "pioneer_sx626",
    "pioneer_sx727.png": "pioneer_sx727",
    "pioneer_sx750.png": "pioneer_sx750",
    "pioneer_sx780.png": "pioneer_sx780",
    "pioneer_sx3700.jpg": "pioneer_sx3700",
    "yamaha_cr600.png": "yamaha_cr600",
    "yamaha_cr620.jpg": "yamaha_cr620",
    "yamaha_cr800.png": "yamaha_cr800",
    "yamaha_cr1020.png": "yamaha_cr1020",
    "toshiba_sa304.png": "toshiba_sa304",
    "toshiba_sa400.png": "toshiba_sa400",
    "toshiba_sa500.png": "toshiba_sa500",
    "toshiba_sa725.jpg": "toshiba_sa725",
}

_DEFAULT_MODEL_BY_BRAND: Dict[str, Tuple[str, str]] = {
    "pioneer": ("pioneer_sx550", "Pioneer SX-550"),
    "yamaha": ("yamaha_cr620", "Yamaha CR-620"),
    "toshiba": ("toshiba_sa725", "Toshiba SA-725"),
    "gemini_ic": ("gemini_ic", "Gemini IC Synthetic"),
    "synthetic": ("synthetic", "Procedural Synthetic"),
}

_MODEL_ID_RE = re.compile(
    r"(pioneer_sx\d+|yamaha_cr\d+|toshiba_sa\d+)",
    re.IGNORECASE,
)


def infer_brand_and_model(
    *,
    brand: Optional[str] = None,
    schematic_id: Optional[str] = None,
    model_name: Optional[str] = None,
    source_schematic: Optional[str] = None,
    tile_id: Optional[str] = None,
    origin: str = "real",
) -> Tuple[str, str, str, str]:
    """
    Resolve `(brand_id, brand_name, schematic_id, model_name)` consistently across
    all datasets.

    - `brand_id`: canonical manufacturer key (`pioneer`, `yamaha`, `toshiba`, `gemini_ic`, `synthetic`)
    - `brand_name`: clean manufacturer display label (`Pioneer`, `Yamaha`, `Toshiba`, ...)
    - `schematic_id`: normalized model slug (e.g. `pioneer_sx550`, `yamaha_cr1020`)
    - `model_name`: human-readable receiver model (e.g. `Pioneer SX-550`, `Yamaha CR-1020`)
    """
    raw_brand = str(brand or "").strip().lower()
    raw_sid = str(schematic_id or "").strip().lower()
    raw_model = str(model_name or "").strip()
    raw_src = str(source_schematic or "").strip()
    raw_tid = str(tile_id or "").strip().lower()

    if origin == "synthetic" and raw_brand in ("", "unknown", "synthetic", "procedural"):
        return ("synthetic", BRAND_REGISTRY["synthetic"]["name"], raw_sid or "synthetic", raw_model or "Procedural Synthetic")

    # 1. Try explicit schematic_id or source_schematic filename or tile_id regex
    sid = ""
    if raw_sid in SCHEMATIC_MODEL_NAMES:
        sid = raw_sid
    if not sid and raw_src:
        fname = Path(raw_src.replace("\\", "/")).name.lower()
        if fname in _SCHEMATIC_FILE_TO_ID:
            sid = _SCHEMATIC_FILE_TO_ID[fname]
        else:
            m = _MODEL_ID_RE.search(fname)
            if m and m.group(1).lower() in SCHEMATIC_MODEL_NAMES:
                sid = m.group(1).lower()
    if not sid and raw_tid:
        m = _MODEL_ID_RE.search(raw_tid)
        if m and m.group(1).lower() in SCHEMATIC_MODEL_NAMES:
            sid = m.group(1).lower()

    if sid and sid in SCHEMATIC_MODEL_NAMES:
        b_id, m_name = SCHEMATIC_MODEL_NAMES[sid]
        b_name = BRAND_REGISTRY.get(b_id, {}).get("name", b_id.title())
        return (b_id, b_name, sid, raw_model or m_name)

    # 2. Fall back to brand hint / tile_id prefix
    if raw_brand not in BRAND_REGISTRY:
        for cand in ("pioneer", "yamaha", "toshiba", "gemini_ic", "synthetic"):
            if cand in raw_brand or raw_tid.startswith(cand) or (cand == "gemini_ic" and raw_tid.startswith("gem_ic")):
                raw_brand = cand
                break
        if raw_brand not in BRAND_REGISTRY:
            if origin == "synthetic":
                raw_brand = "synthetic"
            elif raw_brand:
                pass
            else:
                raw_brand = "unknown"

    b_name = BRAND_REGISTRY.get(raw_brand, {}).get("name", raw_brand.replace("_", " ").title())
    def_sid, def_model = _DEFAULT_MODEL_BY_BRAND.get(raw_brand, (raw_brand, b_name))
    return (raw_brand, b_name, raw_sid or def_sid, raw_model or def_model)


# ---------------------------------------------------------------------------
# Unified Dataset Registry (Real Schematics vs. Synthetic Datasets)
# ---------------------------------------------------------------------------

DATASET_REGISTRY: Dict[str, Dict[str, Any]] = {
    # --- REAL-SCHEMATIC DATASETS (origin="real") ---
    "tiles_1000_gt": {
        "name": "1,000-Tile Audited GT",
        "origin": "real",
        "task": "pose",
        "rel_dir": "tiles_1000_gt",
        "editable": True,
        "description": (
            "1,000 overlapping IC-safe tiles across all 14 vintage Pioneer, Yamaha, and Toshiba "
            "schematics with 2-pass Gemini audits, zoom verification, 26-class YOLO-pose labels, "
            "OCR text tokens, and net connectivity (900 train / 80 val / 20 held-out eval)."
        ),
    },
    "multi_brand_tiles": {
        "name": "Multi-Brand Real Tiles",
        "origin": "real",
        "task": "pose",
        "rel_dir": "multi_brand_tiles",
        "editable": True,
        "description": (
            "Real vintage receiver schematic tiles across Pioneer SX-550, Yamaha CR-620, "
            "and Toshiba SA-725 with two-pass Gemini audits & distilled YOLO-pose labels."
        ),
    },
    "new_brand_tiles": {
        "name": "Multi-Model Coil & IC Tiles",
        "origin": "real",
        "task": "pose",
        "rel_dir": "new_brand_tiles",
        "editable": True,
        "description": (
            "54 curated coil-rich, IC, and hard-negative tiles spanning 11 additional vintage "
            "models (Pioneer SX-626/727/750/780/3700, Yamaha CR-600/800/1020, Toshiba SA-304/400/500)."
        ),
    },
    "yamaha_tiles": {
        "name": "Yamaha CR-620 Legacy",
        "origin": "real",
        "task": "pose",
        "rel_dir": "yamaha_tiles",
        "editable": True,
        "description": (
            "Yamaha CR-620 real schematic tiles (train/val + hard negatives) with "
            "Pass 1 / Pass 2 Gemini audits and distilled YOLO-pose keypoints."
        ),
    },
    "gemini_ocr_dataset": {
        "name": "Gemini OCR Ground Truth",
        "origin": "real",
        "task": "ocr",
        "rel_dir": "gemini_ocr_dataset",
        "editable": False,
        "description": (
            "Exhaustive two-pass Gemini OCR token boxes, horizontal/vertical orientations, "
            "subscripts, and transcriptions across Pioneer, Yamaha & Toshiba tiles (plus 2 Gemini IC tiles)."
        ),
    },
    "external_port_examples": {
        "name": "External Port Examples",
        "origin": "real",
        "task": "external_ports",
        "rel_dir": "external_port_examples",
        "editable": True,
        "description": (
            "Curated real-schematic board-edge & dash-dot module terminal post ground truth "
            "across Pioneer, Toshiba, and Yamaha (50 ports)."
        ),
    },
    "self_improve_staging": {
        "name": "Self-Improve Harvested Real",
        "origin": "real",
        "task": "pose",
        "rel_dir": "self_improve_staging",
        "editable": True,
        "description": (
            "Teacher-verified real tiles and mined sheet-margin/connector hard negatives "
            "staged by the autonomous self-improvement loop."
        ),
    },
    # --- SYNTHETICALLY GENERATED DATASETS (origin="synthetic", kept separate!) ---
    "gemini_ic_tiles": {
        "name": "Gemini Synthetic IC Tiles",
        "origin": "synthetic",
        "task": "pose",
        "rel_dir": "gemini_ic_tiles",
        "editable": True,
        "description": (
            "12 Gemini AI-generated DIP/SIP multi-pin IC schematic tiles with structured JSON "
            "annotations and distilled YOLO-pose labels."
        ),
    },
    "synth_pose_circuits": {
        "name": "Synthetic 26-Class Circuits",
        "origin": "synthetic",
        "task": "pose",
        "rel_dir": "dataset_v7",
        "editable": False,
        "description": (
            "Programmatically synthesized 26-class schematic scenes and specialist tiles "
            "(crystals, 45° bridge diodes, external ports, variable passives, hard negatives)."
        ),
    },
    "synth_text_tiles": {
        "name": "Synthetic 5-Class Text Tiles",
        "origin": "synthetic",
        "task": "text_det",
        "rel_dir": "dataset_text",
        "editable": False,
        "description": (
            "2,000 synthetically rendered vintage schematic text tiles with 5-class YOLO-Text "
            "boxes (text_H, text_V, text_sub_H, text_sub_V, text_prose)."
        ),
    },
}

DATASET_ORDER: Tuple[str, ...] = (
    # Real datasets first
    "tiles_1000_gt",
    "multi_brand_tiles",
    "new_brand_tiles",
    "yamaha_tiles",
    "gemini_ocr_dataset",
    "external_port_examples",
    "self_improve_staging",
    # Synthetic datasets cleanly separated
    "gemini_ic_tiles",
    "synth_pose_circuits",
    "synth_text_tiles",
)

REAL_DATASETS: Tuple[str, ...] = tuple(
    ds for ds in DATASET_ORDER if DATASET_REGISTRY[ds]["origin"] == "real"
)
SYNTHETIC_DATASETS: Tuple[str, ...] = tuple(
    ds for ds in DATASET_ORDER if DATASET_REGISTRY[ds]["origin"] == "synthetic"
)


# ---------------------------------------------------------------------------
# Path & Zero-Leakage Exclusions Helpers
# ---------------------------------------------------------------------------

def resolve_data_path(rel: str, *, extra_roots: Optional[List[Path]] = None) -> Path:
    """Resolve a repository-relative training path cleanly across worktrees and main checkout."""
    roots: List[Path] = [REPO_ROOT]
    env_root = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if env_root:
        roots.append(Path(env_root))
    if extra_roots:
        roots.extend(extra_roots)
    for root in roots:
        cand = root / rel
        if cand.exists():
            return cand
    return REPO_ROOT / rel


def load_all_exclusions(training_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Aggregate all held-out evaluation tile IDs, image SHA-256s, and parent-sheet exclusion
    rectangles across:
      1. `training/golden_eval/manifest.json` (frozen 15-tile golden benchmark)
      2. `training/tiles_1000_gt/manifest.json` (`split == 'eval'` 20 held-out tiles)
      3. `training/gemini_ocr_dataset/manifest.json` (`split == 'val'` 10 frozen OCR tiles)
      4. `training/coil_bench/manifest.json` (frozen held-out coil-winding benchmark)
    """
    troot = Path(training_root) if training_root is not None else TRAINING_ROOT
    tile_ids: Set[str] = set()
    sha256s: Set[str] = set()
    rects_by_schematic: Dict[str, List[Tuple[int, int, int, int]]] = {}

    # 1. Frozen golden_eval
    gp = troot / "golden_eval" / "manifest.json"
    if gp.is_file():
        g = json.loads(gp.read_text(encoding="utf-8"))
        excl = g.get("exclusions") or {}
        tile_ids.update(excl.get("all_excluded_tile_ids") or ())
        sha256s.update((excl.get("excluded_image_sha256s") or {}).keys())
        for sid, rects in (excl.get("exclusion_rects_by_schematic") or {}).items():
            for r in rects or ():
                if isinstance(r, list) and len(r) == 4:
                    rects_by_schematic.setdefault(str(sid), []).append(tuple(int(v) for v in r))

    # 2. tiles_1000_gt eval split
    tp = troot / "tiles_1000_gt" / "manifest.json"
    if tp.is_file():
        tm = json.loads(tp.read_text(encoding="utf-8"))
        for t in tm.get("tiles") or ():
            if str(t.get("split") or "").lower() == "eval":
                tid = str(t.get("tile_id") or "").strip()
                if tid:
                    tile_ids.add(tid)
                sha = str(t.get("image_sha256") or "").strip()
                if sha:
                    sha256s.add(sha)
                xyxy = t.get("native_xyxy")
                sid = str(t.get("schematic_id") or "").strip()
                if sid and isinstance(xyxy, list) and len(xyxy) == 4:
                    x0, y0, x1, y1 = (int(v) for v in xyxy)
                    rects_by_schematic.setdefault(sid, []).append((x0, y0, max(1, x1 - x0), max(1, y1 - y0)))

    # 3. gemini_ocr_dataset val split
    op = troot / "gemini_ocr_dataset" / "manifest.json"
    if op.is_file():
        om = json.loads(op.read_text(encoding="utf-8"))
        for t in om.get("tiles") or ():
            if str(t.get("split") or "").lower() == "val":
                tid = str(t.get("tile_id") or "").strip()
                if tid:
                    tile_ids.add(tid)
                sha = str(t.get("image_sha256") or "").strip()
                if sha:
                    sha256s.add(sha)

    # 4. Frozen coil_bench
    cp = troot / "coil_bench" / "manifest.json"
    if cp.is_file():
        cm = json.loads(cp.read_text(encoding="utf-8"))
        excl = cm.get("exclusions") or {}
        tile_ids.update(
            str(tid).strip() for tid in (excl.get("all_excluded_tile_ids") or ()) if str(tid).strip()
        )
        excl_shas = excl.get("excluded_image_sha256s") or {}
        if isinstance(excl_shas, dict):
            sha256s.update(str(s).strip() for s in excl_shas.keys() if str(s).strip())
        elif isinstance(excl_shas, list):
            sha256s.update(str(s).strip() for s in excl_shas if str(s).strip())
        for sid, rects in (excl.get("exclusion_rects_by_schematic") or {}).items():
            for r in rects or ():
                if isinstance(r, list) and len(r) == 4:
                    rect = tuple(int(v) for v in r)
                    bucket = rects_by_schematic.setdefault(str(sid), [])
                    if rect not in bucket:
                        bucket.append(rect)
        for t in cm.get("tiles") or ():
            for k in ("tile_id", "source_tile_id"):
                tid = str(t.get(k) or "").strip()
                if tid:
                    tile_ids.add(tid)
            sha = str(t.get("image_sha256") or "").strip()
            if sha:
                sha256s.add(sha)
            xyxy = t.get("native_xyxy")
            sid = str(t.get("schematic_id") or "").strip()
            if sid and isinstance(xyxy, list) and len(xyxy) == 4:
                x0, y0, x1, y1 = (int(v) for v in xyxy)
                rect = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
                bucket = rects_by_schematic.setdefault(sid, [])
                if rect not in bucket:
                    bucket.append(rect)

    return {
        "excluded_tile_ids": tile_ids,
        "excluded_sha256s": sha256s,
        "exclusion_rects_by_schematic": rects_by_schematic,
    }
