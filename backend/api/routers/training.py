"""FastAPI router for R&D Studio: Training Data Browser, Label Editor, Sheet Tiler,
Storefront Uploads Inbox, and Recognition Issue Queue.

Algorithm stage: Web API Layer / Storefront & Workbench (R&D Studio training router).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ...training_browser import (
    BackupNotFoundError,
    InvalidItemIdError,
    InvalidLabelDataError,
    InvalidLayerError,
    InvalidVariantError,
    IssueStore,
    OverlayNotFoundError,
    TrainingItemNotFoundError,
    get_ingested_sheet,
    get_ingested_sheet_image,
    ingest_schematic_sheet,
    list_ingested_sheets,
)
from ..state import MAX_UPLOAD_BYTES, get_schematic_store, get_training_catalog

router = APIRouter(prefix="/api/training-data", tags=["training"])

_ISSUE_STORES: Dict[Path, IssueStore] = {}


def _get_issue_store() -> IssueStore:
    root = get_training_catalog().training_root
    store = _ISSUE_STORES.get(root)
    if store is None:
        store = IssueStore(root)
        _ISSUE_STORES[root] = store
    return store


class SliceUploadRequest(BaseModel):
    brand: str = ""
    model: str = ""
    sheet_name: str = ""


class CreateIssueRequest(BaseModel):
    item_id: str
    bbox: List[float] = Field(..., min_length=4, max_length=4)
    category: str = "other"
    note: str
    active_layer: str = "schematic"
    tile_id: str = ""
    dataset: str = ""
    sheet_id: Optional[str] = None
    job_id: Optional[str] = None
    context: Optional[Dict[str, Any]] = None


class UpdateIssueRequest(BaseModel):
    status: Optional[str] = None
    category: Optional[str] = None
    note: Optional[str] = None


def _find_job_original_image(job_dir: Path, filename: str) -> Optional[Path]:
    ext = Path(filename or "").suffix.lower()
    candidates = [job_dir / f"original{ext}"] if ext else []
    candidates.extend(sorted(job_dir.glob("original.*")))
    for p in candidates:
        if p.is_file():
            return p
    return None


# ---------------------------------------------------------------------------
# Catalog Summary, Filtering, Tile Images, Layers & Label Editor
# ---------------------------------------------------------------------------


@router.get("/summary")
def get_training_data_summary_endpoint(
    origin: Optional[str] = Query(None, description="Filter scope: 'real', 'synthetic', or 'all'"),
) -> Dict[str, Any]:
    """Return aggregate training catalog counts grouped by dataset, brand, split, and class."""
    return get_training_catalog().get_summary(origin=origin)


@router.post("/catalog/refresh")
def refresh_training_data_catalog_endpoint() -> Dict[str, Any]:
    """Rebuild the in-memory training dataset catalog index from disk."""
    return get_training_catalog().refresh_catalog()


@router.get("/items")
def list_training_data_items_endpoint(
    origin: Optional[str] = Query(None, description="Filter origin: 'real', 'synthetic', or 'all'"),
    dataset: Optional[str] = Query(None),
    brand: Optional[str] = Query(None),
    model: Optional[str] = Query(None, description="Filter by receiver schematic_id / synthetic subtype"),
    split: Optional[str] = Query(None),
    kind: Optional[str] = Query(None),
    cls: Optional[str] = Query(None),
    q: Optional[str] = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(24, ge=1, le=100),
) -> Dict[str, Any]:
    """List paginated training catalog items matching facet and text-search filters."""
    return get_training_catalog().list_items(
        origin=origin,
        dataset=dataset,
        brand=brand,
        model=model,
        split=split,
        kind=kind,
        cls=cls,
        q=q,
        page=page,
        page_size=page_size,
    )


@router.get("/items/{item_id}/image")
def get_training_data_item_image_endpoint(
    item_id: str,
    variant: str = Query("raw"),
    thumb: int = Query(0, ge=0),
) -> Response:
    """Serve the raw or overlay image bytes for a training catalog item."""
    try:
        content, media_type, w, h = get_training_catalog().get_item_image(
            item_id,
            variant=variant,
            thumb=thumb,
        )
    except (InvalidItemIdError, InvalidVariantError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TrainingItemNotFoundError, OverlayNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
        },
    )


@router.get("/items/{item_id}/layers")
def get_training_data_item_layers_endpoint(
    item_id: str,
    refresh: bool = Query(False),
) -> Dict[str, Any]:
    """Return recognition pipeline diagnostic layer metadata for a training item."""
    try:
        return get_training_catalog().get_item_layers(item_id, refresh=refresh)
    except InvalidItemIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/items/{item_id}/layers/image/{layer_name}")
def get_training_data_item_layer_image_endpoint(
    item_id: str,
    layer_name: str,
) -> Response:
    """Serve full-resolution diagnostic layer image bytes for a training catalog item."""
    try:
        content, media_type, w, h = get_training_catalog().get_item_layer_image(
            item_id,
            layer_name,
        )
    except (InvalidItemIdError, InvalidLayerError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "no-cache",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
            "X-Full-Resolution": "true",
        },
    )


@router.get("/items/{item_id}")
def get_training_data_item_detail_endpoint(item_id: str) -> Dict[str, Any]:
    """Fetch detailed metadata and annotations for a single training catalog item."""
    try:
        return get_training_catalog().get_item(item_id)
    except InvalidItemIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.put("/items/{item_id}/labels")
def save_training_data_item_labels_endpoint(
    item_id: str,
    payload: Dict[str, Any],
) -> Dict[str, Any]:
    """Validate and save edited ground-truth labels for an editable training item."""
    try:
        return get_training_catalog().save_item_labels(item_id, payload)
    except (InvalidItemIdError, InvalidLabelDataError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/items/{item_id}/revert")
def revert_training_data_item_labels_endpoint(item_id: str) -> Dict[str, Any]:
    """Revert an edited training item's annotations back to its saved backup snapshot."""
    try:
        return get_training_catalog().revert_item_labels(item_id)
    except InvalidItemIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TrainingItemNotFoundError, BackupNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# R&D Studio: Storefront Uploads Inbox
# ---------------------------------------------------------------------------


@router.get("/uploads")
def list_storefront_uploads_endpoint(limit: int = Query(100, ge=1, le=200)) -> Dict[str, Any]:
    """List every schematic uploaded via the Storefront so R&D Studio can inspect or slice them."""
    store = get_schematic_store()
    catalog = get_training_catalog()
    archive = store.list_training_archive(limit=limit)

    sheets_by_job: Dict[str, str] = {}
    for sh in list_ingested_sheets(catalog.training_root):
        if sh.get("source_job_id"):
            sheets_by_job[str(sh["source_job_id"])] = str(sh["sheet_id"])

    enriched: List[Dict[str, Any]] = []
    for item in archive.get("items") or ():
        jid = str(item["job_id"])
        row = store.get_job_row(jid)
        job_dir = Path(row["training_dir"]) if row is not None else None
        has_edited = bool(job_dir and (job_dir / "edited_schematic.json").is_file())
        out = dict(item)
        out["has_edited_schematic"] = has_edited
        out["sliced_sheet_id"] = sheets_by_job.get(jid)
        out["image_url"] = f"/api/training-data/uploads/{jid}/image/original"
        enriched.append(out)

    archive["items"] = enriched
    return archive


@router.get("/uploads/{job_id}")
def get_storefront_upload_detail_endpoint(job_id: str) -> Dict[str, Any]:
    """Return full conversion detail, training archive metadata, and any user edits for an upload."""
    store = get_schematic_store()
    try:
        resp = store.build_job_response(
            job_id,
            include_download_token=False,
            include_inline_previews=False,
            include_training_archive=True,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Storefront upload not found: {job_id}") from exc

    # Rewrite preview URLs to Studio's uploads image route
    raw_urls = resp.get("preview_urls") or {}
    resp["preview_urls"] = {
        layer: f"/api/training-data/uploads/{job_id}/image/{layer}"
        for layer in raw_urls.keys()
    }
    row = store.get_job_row(job_id)
    edited_sch = None
    if row is not None:
        edited_path = Path(row["training_dir"]) / "edited_schematic.json"
        if edited_path.is_file():
            try:
                edited_sch = json.loads(edited_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                edited_sch = None
    resp["edited_schematic"] = edited_sch
    resp["has_edited_schematic"] = edited_sch is not None
    return resp


@router.get("/uploads/{job_id}/image/{layer}")
def get_storefront_upload_image_endpoint(job_id: str, layer: str) -> Response:
    """Serve full-resolution original or diagnostic layer image for a Storefront upload."""
    try:
        content, media_type, w, h = get_schematic_store().get_job_image_layer(job_id, layer)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
            "X-Full-Resolution": "true",
        },
    )


@router.post("/uploads/{job_id}/slice")
def slice_storefront_upload_endpoint(
    job_id: str,
    req: SliceUploadRequest,
) -> Dict[str, Any]:
    """Slice a stored Storefront upload into overlapping training tiles and register in catalog."""
    store = get_schematic_store()
    row = store.get_job_row(job_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Storefront upload not found: {job_id}")

    job_dir = Path(row["training_dir"])
    orig_path = _find_job_original_image(job_dir, str(row["filename"]))
    if orig_path is None:
        raise HTTPException(status_code=404, detail=f"Original uploaded image missing for job {job_id}")

    catalog = get_training_catalog()
    try:
        manifest = ingest_schematic_sheet(
            orig_path.read_bytes(),
            str(row["filename"]),
            training_root=catalog.training_root,
            brand=req.brand,
            model=req.model or str(row["title"] or ""),
            sheet_name=req.sheet_name or str(row["title"] or row["filename"]),
            source_job_id=job_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    catalog.register_ingested_sheet(manifest)
    return manifest


# ---------------------------------------------------------------------------
# R&D Studio: Full Schematic Sheet Ingestion & Auto-Tiling
# ---------------------------------------------------------------------------


@router.get("/sheets")
def list_ingested_sheets_endpoint() -> Dict[str, Any]:
    """List all full schematics uploaded and tiled in R&D Studio."""
    sheets = list_ingested_sheets(get_training_catalog().training_root)
    return {"total": len(sheets), "sheets": sheets}


@router.get("/sheets/{sheet_id}")
def get_ingested_sheet_endpoint(sheet_id: str) -> Dict[str, Any]:
    """Fetch a single ingested sheet manifest including its tile rectangles."""
    try:
        return get_ingested_sheet(get_training_catalog().training_root, sheet_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sheets/upload")
async def upload_and_tile_sheet_endpoint(
    file: UploadFile = File(...),
    brand: str = Form(""),
    model: str = Form(""),
    sheet_name: str = Form(""),
) -> Dict[str, Any]:
    """Upload a schematic image in R&D Studio, slice into overlapping tiles, and register."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded schematic image is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 35 MB limit")

    catalog = get_training_catalog()
    try:
        manifest = ingest_schematic_sheet(
            raw,
            file.filename or "schematic.png",
            training_root=catalog.training_root,
            brand=brand,
            model=model,
            sheet_name=sheet_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to tile schematic image: {exc}") from exc

    catalog.register_ingested_sheet(manifest)
    return manifest


@router.get("/sheets/{sheet_id}/image")
def get_ingested_sheet_image_endpoint(
    sheet_id: str,
    max_dim: int = Query(0, ge=0, le=8000),
) -> Response:
    """Serve the source sheet image (full-res or resized preview for the Sheet Tile Map)."""
    try:
        content, media_type, w, h = get_ingested_sheet_image(
            get_training_catalog().training_root,
            sheet_id,
            max_dim=max_dim,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
        },
    )


# ---------------------------------------------------------------------------
# R&D Studio: Recognition Issue Flagger & Feedback Queue
# ---------------------------------------------------------------------------


@router.get("/issues")
def list_issues_endpoint(
    status: Optional[str] = Query(None),
    category: Optional[str] = Query(None),
    item_id: Optional[str] = Query(None),
    sheet_id: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """List flagged recognition issues with counts and optional filtering."""
    return _get_issue_store().list_issues(
        status=status,
        category=category,
        item_id=item_id,
        sheet_id=sheet_id,
    )


@router.post("/issues")
def create_issue_endpoint(req: CreateIssueRequest) -> Dict[str, Any]:
    """Flag a recognition issue on a tile or Storefront upload region and save a cropped snapshot."""
    catalog = get_training_catalog()
    source_path: Optional[Path] = None
    job_id = req.job_id

    if req.item_id.startswith("upload:"):
        job_id = job_id or req.item_id.split(":", 1)[1]
        row = get_schematic_store().get_job_row(job_id)
        if row is not None:
            source_path = _find_job_original_image(Path(row["training_dir"]), str(row["filename"]))
    else:
        try:
            source_path = catalog.resolve_item_image_path(req.item_id)
        except (InvalidItemIdError, TrainingItemNotFoundError):
            source_path = None

    try:
        return _get_issue_store().create_issue(
            item_id=req.item_id,
            bbox=req.bbox,
            category=req.category,
            note=req.note,
            active_layer=req.active_layer,
            tile_id=req.tile_id,
            dataset=req.dataset,
            sheet_id=req.sheet_id,
            job_id=job_id,
            context=req.context,
            source_image_path=source_path,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.patch("/issues/{issue_id}")
def update_issue_endpoint(issue_id: str, req: UpdateIssueRequest) -> Dict[str, Any]:
    """Update status, category, or note of an existing recognition issue."""
    try:
        return _get_issue_store().update_issue(
            issue_id,
            status=req.status,
            category=req.category,
            note=req.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/issues/{issue_id}")
def delete_issue_endpoint(issue_id: str) -> Dict[str, Any]:
    """Delete an issue and remove its cropped snapshot from disk."""
    try:
        return _get_issue_store().delete_issue(issue_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/issues/{issue_id}/crop")
def get_issue_crop_endpoint(issue_id: str) -> Response:
    """Serve the cropped PNG snapshot for a flagged recognition issue."""
    try:
        content, media_type = _get_issue_store().get_crop_bytes(issue_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/issues/{issue_id}/brief")
def get_issue_brief_endpoint(issue_id: str) -> Dict[str, Any]:
    """Return a copy-ready Markdown brief describing a flagged recognition issue."""
    try:
        return _get_issue_store().render_brief_markdown(issue_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
