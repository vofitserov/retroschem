"""Dedicated FastAPI entrypoint for the internal RetroSchem R&D Training Studio (`:8001`).

Kept physically separate from the public Storefront (`backend.main`, `:8000`) so the
training dataset catalog, user-upload archive inbox, sheet auto-tiling, label editor,
and recognition issue tracker are never exposed on the public storefront server.

Run locally alongside the storefront:
    ./.venv/bin/uvicorn backend.studio_main:app --host 127.0.0.1 --port 8001

Algorithm stage: Web API Layer / R&D Training Studio (FastAPI App & Entrypoint).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api.routers import training_router, workbench_router
from .api.service import get_symbol_library
from .fullres_previews import FullResAssetCache
from .storage_payments import SchematicStore
from .training_browser import TrainingDataCatalog

app = FastAPI(
    title="RetroSchem — Internal R&D Training Studio",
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
    """Return R&D Studio service health metadata."""
    return {
        "status": "ok",
        "app": "studio",
        "engine": "RetroSchem R&D Training Studio (Catalog, Auto-Tiler, Issue Triage, Pipeline Inspector)",
        "payment_mode": schematic_store.payment_mode,
    }


@app.get("/api/library")
def get_library() -> Dict[str, Any]:
    """Return all supported vintage symbols with LTspice pin coordinates and device models."""
    return get_symbol_library()


app.include_router(training_router)
app.include_router(workbench_router)

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


@app.get("/")
def studio_index() -> FileResponse:
    """Serve the R&D Studio Training Data Explorer directly at `/`."""
    return FileResponse(str(_FRONTEND_DIR / "training.html"), headers={"Cache-Control": "no-cache"})


class _RevalidatingStaticFiles(StaticFiles):
    """StaticFiles forcing ETag revalidation (`Cache-Control: no-cache`)."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        resp = await super().get_response(path, scope)
        resp.headers.setdefault("Cache-Control", "no-cache")
        return resp


if _FRONTEND_DIR.exists():
    app.mount("/", _RevalidatingStaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")


__all__ = [
    "app",
    "asset_cache",
    "schematic_store",
    "training_catalog",
]
