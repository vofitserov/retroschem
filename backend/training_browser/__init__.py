"""
Lazy-loaded Unified Training Data Browser catalog, image server & label editor.

Serves ALL RetroSchem training datasets under `training/` via the unified
`training/catalog.json` index (with transparent live-scan fallback for isolated
test fixtures), strictly separating:
  - `origin == "real"`      — scanned vintage schematics (Pioneer, Yamaha, Toshiba; 14 models)
  - `origin == "synthetic"` — Gemini AI-generated IC tiles + procedural 26-class pose & 5-class text tiles

Design invariants:
- Pure Python stdlib at module import time (plus pure-stdlib `backend.common`
  registries and `VALID_LAYERS` from `backend.fullres_previews`). NEVER scans disk, reads manifests/images, or
  imports `training.*` / `cv2` / `numpy` / `PIL` / `onnxruntime` / `scipy` /
  `backend.vision_model` / `backend.api` / `backend.models` at import or startup.
- Lazily loads `training/catalog.json` on the first `/api/training-data/*`
  request under a thread-safe double-checked lock (~50ms cold for 5,300+ tiles),
  hydrating full per-tile boxes/keypoints/OCR tokens on demand.
- Strict path traversal protection: rejects `..`, `/`, `\\`, and verifies every
  resolved path satisfies `resolved.is_relative_to(training_root)`.
- Bounded LRU memory caches for fast JPEG thumbnails and live 5-stage full-res
  conversion layers, with exact pass-through original bytes when `thumb=0`.

Algorithm stage: Training Data Browser (Package Facade).
"""

from __future__ import annotations

from .catalog import TrainingDataCatalog
from .errors import (
    BackupNotFoundError,
    InvalidItemIdError,
    InvalidLabelDataError,
    InvalidLayerError,
    InvalidVariantError,
    OverlayNotFoundError,
    TrainingItemNotFoundError,
)
from .images import SUPPORTED_FULLRES_LAYERS
from .ingester import (
    get_ingested_sheet,
    get_ingested_sheet_image,
    ingest_schematic_sheet,
    list_ingested_sheets,
)
from .issues import IssueStore, VALID_ISSUE_CATEGORIES, VALID_ISSUE_STATUSES

__all__ = [
    "BackupNotFoundError",
    "InvalidItemIdError",
    "InvalidLabelDataError",
    "InvalidLayerError",
    "InvalidVariantError",
    "IssueStore",
    "OverlayNotFoundError",
    "SUPPORTED_FULLRES_LAYERS",
    "TrainingDataCatalog",
    "TrainingItemNotFoundError",
    "VALID_ISSUE_CATEGORIES",
    "VALID_ISSUE_STATUSES",
    "get_ingested_sheet",
    "get_ingested_sheet_image",
    "ingest_schematic_sheet",
    "list_ingested_sheets",
]
