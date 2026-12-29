"""FastAPI app assembler for RetroSchem mounting domain routers with lazy ML/CV/SPICE loading.

Algorithm stage: Web API Layer / Storefront & Workbench (FastAPI App & Entrypoint)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api.routers import storefront_router, workbench_router
from .api.schemas import (
    CheckoutConfirmRequest,
    CheckoutCreateRequest,
    ExportRequest,
    ImportAscRequest,
)
from .api.service import get_symbol_library
from .api.state import (
    DEMO_TILES as _DEMO_TILES,
    MAX_UPLOAD_BYTES as _MAX_UPLOAD_BYTES,
    list_available_demo_tiles as _list_available_demo_tiles,
    resolve_demo_tile_path as _resolve_demo_tile_path,
)
from .fullres_previews import FullResAssetCache
from .storage_payments import SchematicStore
from .training_browser import TrainingDataCatalog


def __getattr__(name: str) -> Any:
    """Lazily resolve heavy recognition and simulation symbols on module attribute access.

    Algorithm stage: Web API Layer / Storefront & Workbench (FastAPI App & Entrypoint).
    Inputs: name (str) — requested module attribute name ('recognize' or 'run_simulation').
    Outputs: Imported callable for the requested symbol; raises AttributeError otherwise."""
    if name == "recognize":
        from .recognition.pipeline import recognize as _recognize

        return _recognize
    if name == "run_simulation":
        from .simulator import run_simulation as _sim

        return _sim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


app = FastAPI(
    title="RetroSchem — Vintage Circuit Schematic Converter",
    version="2.1.0",
)

schematic_store = SchematicStore()
asset_cache = FullResAssetCache()
training_catalog = TrainingDataCatalog()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return service health metadata and active billing mode for readiness checks.

    Algorithm stage: Web API Layer / Storefront & Workbench (FastAPI App & Entrypoint).
    Inputs: None.
    Outputs: JSON dict containing 'status', 'app', 'engine', and 'payment_mode'."""
    return {
        "status": "ok",
        "app": "storefront",
        "engine": "Local Offline YOLOv11n-Pose ONNX + Deterministic Graph Tracer + ONNX OCR + MNA SPICE",
        "payment_mode": schematic_store.payment_mode,
    }


@app.get("/api/library")
def get_library() -> Dict[str, Any]:
    """Return all supported vintage symbols with LTspice pin coordinates and device models.

    Algorithm stage: Web API Layer / Storefront & Workbench (FastAPI App & Entrypoint).
    Inputs: None.
    Outputs: JSON dict returned by get_symbol_library() listing symbols and SPICE models."""
    return get_symbol_library()


# Storefront ONLY mounts customer conversion, edit/simulate, and export endpoints —
# training catalog, training archive, and R&D Studio routes live exclusively on backend.studio_main.
app.include_router(workbench_router)
app.include_router(storefront_router)


_STOREFRONT_BLOCKED_PREFIXES = (
    "training.html",
    "js/training.js",
    "js/training/",
    "css/training.css",
)


class _StorefrontStaticFiles(StaticFiles):
    """StaticFiles enforcing ETag revalidation while hiding R&D Studio assets from the public Storefront."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        norm = path.lstrip("/")
        if any(norm == p or norm.startswith(p) for p in _STOREFRONT_BLOCKED_PREFIXES):
            raise HTTPException(status_code=404, detail="Not found")
        resp = await super().get_response(path, scope)
        resp.headers.setdefault("Cache-Control", "no-cache")
        return resp


# Serve static Storefront frontend
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/", _StorefrontStaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")


__all__ = [
    "CheckoutConfirmRequest",
    "CheckoutCreateRequest",
    "ExportRequest",
    "ImportAscRequest",
    "_DEMO_TILES",
    "_MAX_UPLOAD_BYTES",
    "_list_available_demo_tiles",
    "_resolve_demo_tile_path",
    "app",
    "asset_cache",
    "schematic_store",
    "training_catalog",
]
