"""
Single source of truth for RetroSchem training paths, brand & schematic metadata,
dataset registry (strictly separating `real` vs `synthetic` origins), and zero-leakage
evaluation exclusions.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.common.dataset_registry import (
    BRAND_ORDER,
    BRAND_ORIGINS,
    CANONICAL_BRAND_NAMES,
    DATASET_META,
    DATASET_ORDER,
    REAL_DATASETS,
    SYNTHETIC_DATASETS,
    TEXT_CLASS_ID_TO_NAME,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
TRAINING_ROOT: Path = REPO_ROOT / "training"
SCHEMATICS_DIR: Path = REPO_ROOT / "schematics"
WEIGHTS_DIR: Path = REPO_ROOT / "backend" / "vision_model" / "weights"
STAGING_DIR: Path = TRAINING_ROOT / "staging"
CATALOG_PATH: Path = TRAINING_ROOT / "catalog.json"

DEFAULT_GEMINI_PROJECT: str = os.environ.get("GOOGLE_CLOUD_PROJECT", "vofitserov-retroschem-test")
DEFAULT_GEMINI_MODEL: str = os.environ.get("RETROSCHEM_GEMINI_MODEL", "gemini-4-neon")

# ---------------------------------------------------------------------------
# Brand & Vintage Schematic Model Registry
# ---------------------------------------------------------------------------

_BRAND_DESCRIPTIONS: Dict[str, str] = {
    "pioneer": "Pioneer SX-series vintage stereo receiver schematics (SX-550, SX-626, SX-727, SX-750, SX-780, SX-3700).",
    "yamaha": "Yamaha CR-series Natural Sound stereo receiver schematics (CR-600, CR-620, CR-800, CR-1020).",
    "toshiba": "Toshiba SA-series vintage stereo receiver schematics (SA-304, SA-400, SA-500, SA-725).",
    "gemini_ic": "Gemini AI-generated synthetic DIP/SIP multi-pin IC schematic tiles.",
    "synthetic": "Programmatically synthesized schematic scenes, specialist crystals/bridges/ports, and 5-class text tiles.",
}

BRAND_REGISTRY: Dict[str, Dict[str, Any]] = {
    brand_id: {
        "name": CANONICAL_BRAND_NAMES[brand_id],
        "origin": BRAND_ORIGINS[brand_id],
        "description": _BRAND_DESCRIPTIONS.get(brand_id, CANONICAL_BRAND_NAMES[brand_id]),
    }
    for brand_id in BRAND_ORDER
}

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

# Canonical dataset registry sourced directly from `backend.common.dataset_registry`
DATASET_REGISTRY: Dict[str, Dict[str, Any]] = DATASET_META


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


from .exclusions import load_all_exclusions  # noqa: E402, F401
