"""Shared runtime state accessors and demo-tile metadata for API routers.

Resolves `schematic_store`, `asset_cache`, `training_catalog`, `recognize`, and
`run_simulation` through `backend.main` when loaded so test fixtures that patch
`backend.main.*` continue to intercept router calls transparently.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

from ..fullres_previews import FullResAssetCache
from ..storage_payments import SchematicStore
from ..training_browser import TrainingDataCatalog

MAX_UPLOAD_BYTES = 35 * 1024 * 1024  # 35 MB limit for high-DPI full-sheet scans

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEMO_TILES_DIR = _REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
_SCHEMATICS_DIR = _REPO_ROOT / "schematics"

DEMO_TILES: Dict[str, Dict[str, str]] = {
    "tile_01_mic_preamp": {
        "name": "Pioneer SX-550 Mic Preamp (2SC1312)",
        "file": "tile_01_mic_preamp.png",
        "subtitle": "13 elements · 36 connections · 2 insulated crossings",
    },
    "tile_08_af_muting": {
        "name": "Pioneer SX-550 AF Muting (AWM-101)",
        "file": "tile_08_af_muting.png",
        "subtitle": "19 elements · JFETs, BJTs, polcaps & chassis GND",
    },
    "tile_09_phono_eq_rch": {
        "name": "Pioneer SX-550 Phono EQ (TA7136P)",
        "file": "tile_09_phono_eq_rch.png",
        "subtitle": "24 elements · Op-Amp + RIAA feedback network",
    },
    "full_sx550_hires": {
        "name": "Full Pioneer SX-550 Receiver (9527×6806)",
        "file": "pioneer_sx550.png",
        "path": str(_SCHEMATICS_DIR / "pioneer_sx550.png"),
        "subtitle": "Full-sheet auto-tiled conversion · 200+ elements · multi-stage net stitching",
    },
}

_FALLBACK_STORE: SchematicStore | None = None
_FALLBACK_ASSETS: FullResAssetCache | None = None
_FALLBACK_CATALOG: TrainingDataCatalog | None = None


def resolve_demo_tile_path(info: Dict[str, str]) -> Path:
    if "path" in info and info["path"]:
        return Path(info["path"])
    return _DEMO_TILES_DIR / info["file"]


def list_available_demo_tiles() -> List[Dict[str, str]]:
    """Return lightweight demo tile metadata using stat() only — never reads/decodes image bytes."""
    return [
        {"id": tid, "name": info["name"], "subtitle": info["subtitle"]}
        for tid, info in DEMO_TILES.items()
        if resolve_demo_tile_path(info).exists()
    ]


def _main_module() -> Any:
    return sys.modules.get("backend.main")


def get_schematic_store() -> SchematicStore:
    global _FALLBACK_STORE
    main_mod = _main_module()
    if main_mod is not None and "schematic_store" in vars(main_mod):
        return main_mod.schematic_store
    if _FALLBACK_STORE is None:
        _FALLBACK_STORE = SchematicStore()
    return _FALLBACK_STORE


def get_asset_cache() -> FullResAssetCache:
    global _FALLBACK_ASSETS
    main_mod = _main_module()
    if main_mod is not None and "asset_cache" in vars(main_mod):
        return main_mod.asset_cache
    if _FALLBACK_ASSETS is None:
        _FALLBACK_ASSETS = FullResAssetCache()
    return _FALLBACK_ASSETS


def get_training_catalog() -> TrainingDataCatalog:
    global _FALLBACK_CATALOG
    main_mod = _main_module()
    if main_mod is not None and "training_catalog" in vars(main_mod):
        return main_mod.training_catalog
    if _FALLBACK_CATALOG is None:
        _FALLBACK_CATALOG = TrainingDataCatalog()
    return _FALLBACK_CATALOG


def get_recognize_fn() -> Callable[..., Any]:
    main_mod = _main_module()
    if main_mod is not None and "recognize" in vars(main_mod):
        return main_mod.recognize
    from ..recognition.pipeline import recognize

    return recognize


def get_run_simulation_fn() -> Callable[..., Any]:
    main_mod = _main_module()
    if main_mod is not None and "run_simulation" in vars(main_mod):
        return main_mod.run_simulation
    from ..simulator import run_simulation

    return run_simulation
