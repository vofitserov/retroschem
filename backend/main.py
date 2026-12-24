"""
FastAPI Backend for RetroSchem — Vintage Electronics GIF to LTspice (.asc)
Converter, ERC Validator, and Analog Circuit Simulator.

Mounts domain routers from `backend.api.routers` and delegates backend
functionality to the thin `backend.api.service` facade while keeping heavy
ML/CV/SPICE imports strictly lazy at startup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api.routers import storefront_router, training_router, workbench_router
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
    """Lazy exports for heavy recognition/simulation symbols."""
    if name == "recognize":
        from .recognition.pipeline import recognize as _recognize

        return _recognize
    if name == "run_simulation":
        from .simulator import run_simulation as _sim

        return _sim
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


app = FastAPI(
    title="RetroSchem — Vintage Circuit Schematic Converter & $1 Download Store",
    version="2.0.0",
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
    return {
        "status": "ok",
        "engine": "Local Offline YOLOv11n-Pose ONNX + Deterministic Graph Tracer + ONNX OCR + MNA SPICE",
        "payment_mode": schematic_store.payment_mode,
    }


@app.get("/api/library")
def get_library() -> Dict[str, Any]:
    """Return all supported vintage symbols (with exact LTspice pin coords) and device models."""
    return get_symbol_library()


app.include_router(workbench_router)
app.include_router(storefront_router)
app.include_router(training_router)


class _RevalidatingStaticFiles(StaticFiles):
    """Force ETag revalidation (`Cache-Control: no-cache`) so updated ES modules/CSS never serve stale."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        resp = await super().get_response(path, scope)
        resp.headers.setdefault("Cache-Control", "no-cache")
        return resp


# Serve static frontend SPA
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/", _RevalidatingStaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")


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
