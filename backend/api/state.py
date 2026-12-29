"""Shared runtime state accessors and demo-tile metadata for API routers.

Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).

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
    """Resolve a demo-tile metadata entry to its local image file path.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: `info` dictionary from `DEMO_TILES` containing `"file"` and optional `"path"`.
    Outputs: `Path` pointing to `info["path"]` when specified, otherwise `_DEMO_TILES_DIR / info["file"]`.
    """
    if "path" in info and info["path"]:
        return Path(info["path"])
    return _DEMO_TILES_DIR / info["file"]


def list_available_demo_tiles() -> List[Dict[str, str]]:
    """Return lightweight metadata for demo schematic tiles that exist on disk.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: List of `{id, name, subtitle}` dicts checked via `Path.exists()` only,
        without reading or decoding image bytes.
    """
    return [
        {"id": tid, "name": info["name"], "subtitle": info["subtitle"]}
        for tid, info in DEMO_TILES.items()
        if resolve_demo_tile_path(info).exists()
    ]


def _main_module() -> Any:
    """Look up the already-imported `backend.main` module without triggering an import.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: Loaded `backend.main` module object from `sys.modules`, or `None` if absent.
    """
    return sys.modules.get("backend.main")


def _studio_module() -> Any:
    """Look up the already-imported `backend.studio_main` module without triggering an import."""
    return sys.modules.get("backend.studio_main")


def get_schematic_store() -> SchematicStore:
    """Return the active `SchematicStore` singleton, honoring `backend.main` / `studio_main` patches.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: `SchematicStore` instance from `backend.main` or `backend.studio_main` if present,
        otherwise a lazily initialized module-level fallback store.
    """
    global _FALLBACK_STORE
    main_mod = _main_module()
    if main_mod is not None and "schematic_store" in vars(main_mod):
        return main_mod.schematic_store
    studio_mod = _studio_module()
    if studio_mod is not None and "schematic_store" in vars(studio_mod):
        return studio_mod.schematic_store
    if _FALLBACK_STORE is None:
        _FALLBACK_STORE = SchematicStore()
    return _FALLBACK_STORE


def get_asset_cache() -> FullResAssetCache:
    """Return the active `FullResAssetCache` singleton, honoring `backend.main` / `studio_main` patches.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: `FullResAssetCache` instance from `backend.main` or `backend.studio_main` if present,
        otherwise a lazily initialized module-level fallback cache.
    """
    global _FALLBACK_ASSETS
    main_mod = _main_module()
    if main_mod is not None and "asset_cache" in vars(main_mod):
        return main_mod.asset_cache
    studio_mod = _studio_module()
    if studio_mod is not None and "asset_cache" in vars(studio_mod):
        return studio_mod.asset_cache
    if _FALLBACK_ASSETS is None:
        _FALLBACK_ASSETS = FullResAssetCache()
    return _FALLBACK_ASSETS


def get_training_catalog() -> TrainingDataCatalog:
    """Return the active `TrainingDataCatalog` singleton, honoring `studio_main` / `backend.main` patches.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: `TrainingDataCatalog` instance from `backend.studio_main` or `backend.main` if present,
        otherwise a lazily initialized module-level fallback catalog.
    """
    global _FALLBACK_CATALOG
    studio_mod = _studio_module()
    if studio_mod is not None and "training_catalog" in vars(studio_mod):
        return studio_mod.training_catalog
    main_mod = _main_module()
    if main_mod is not None and "training_catalog" in vars(main_mod):
        return main_mod.training_catalog
    if _FALLBACK_CATALOG is None:
        _FALLBACK_CATALOG = TrainingDataCatalog()
    return _FALLBACK_CATALOG


def get_recognize_fn() -> Callable[..., Any]:
    """Resolve the active schematic recognition function with lazy fallback import.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: Callable `recognize` function from `backend.main` if loaded and defined there,
        otherwise lazily imported from `backend.recognition.pipeline`.
    """
    main_mod = _main_module()
    if main_mod is not None and "recognize" in vars(main_mod):
        return main_mod.recognize
    from ..recognition.pipeline import recognize

    return recognize


def get_run_simulation_fn() -> Callable[..., Any]:
    """Resolve the active circuit simulation runner with lazy fallback import.

    Algorithm stage: Web API Layer / Storefront & Workbench (runtime state and demo tile registry).
    Inputs: None.
    Outputs: Callable `run_simulation` function from `backend.main` if loaded and defined
        there, otherwise lazily imported from `backend.simulator`.
    """
    main_mod = _main_module()
    if main_mod is not None and "run_simulation" in vars(main_mod):
        return main_mod.run_simulation
    from ..simulator import run_simulation

    return run_simulation
