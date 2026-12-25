"""FastAPI router for the Training Data Explorer & Interactive Label Editor.

Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from ...training_browser import (
    BackupNotFoundError,
    InvalidItemIdError,
    InvalidLabelDataError,
    InvalidLayerError,
    InvalidVariantError,
    OverlayNotFoundError,
    TrainingItemNotFoundError,
)
from ..state import get_training_catalog

router = APIRouter(prefix="/api/training-data", tags=["training"])


@router.get("/summary")
def get_training_data_summary_endpoint(
    origin: Optional[str] = Query(None, description="Filter scope: 'real', 'synthetic', or 'all'"),
) -> Dict[str, Any]:
    """Return aggregate training catalog counts grouped by dataset, brand, split, and class.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Optional `origin` query filter (`"real"`, `"synthetic"`, or `"all"`).
    Outputs: JSON summary dictionary produced by `TrainingDataCatalog.get_summary()`.
    """
    return get_training_catalog().get_summary(origin=origin)


@router.post("/catalog/refresh")
def refresh_training_data_catalog_endpoint() -> Dict[str, Any]:
    """Rebuild the in-memory training dataset catalog index from disk.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: None.
    Outputs: Refreshed catalog summary JSON dictionary from `TrainingDataCatalog.refresh_catalog()`.
    """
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
    """List paginated training catalog items matching facet and text-search filters.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Optional filter query params (`origin`, `dataset`, `brand`, `model`, `split`,
        `kind`, `cls`, `q`) plus 1-based `page` and `page_size` (`1..100`).
    Outputs: Paginated JSON payload returned by `TrainingDataCatalog.list_items()`.
    """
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
    """Serve the raw or overlay image bytes for a training catalog item.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path `item_id`, `variant` query string (default `"raw"`), and optional `thumb`
        max dimension (`0` for full size).
    Outputs: Binary image `Response` with `Cache-Control` and dimension headers; raises
        HTTP 400, 404, or 500 on catalog validation, lookup, or rendering errors.
    """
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
    """Return recognition pipeline diagnostic layer metadata for a training item.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path `item_id` and `refresh` boolean query flag to force recomputation.
    Outputs: JSON layer descriptor dictionary from `TrainingDataCatalog.get_item_layers()`;
        raises HTTP 400, 404, or 500 on invalid ID, missing item, or pipeline error.
    """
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
    """Serve full-resolution diagnostic layer image bytes for a training catalog item.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path parameters `item_id` and diagnostic `layer_name`.
    Outputs: Non-cached binary `Response` with `X-Image-Width`, `X-Image-Height`, and
        `X-Full-Resolution` headers; raises HTTP 400, 404, or 500 on catalog errors.
    """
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
    """Fetch detailed metadata and annotations for a single training catalog item.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path parameter `item_id`.
    Outputs: JSON item detail dictionary from `TrainingDataCatalog.get_item()`; raises
        HTTP 400 for malformed IDs or HTTP 404 if the item does not exist.
    """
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
    """Validate and save edited ground-truth labels for an editable training item.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path parameter `item_id` and JSON request body `payload` with updated labels.
    Outputs: Updated item dictionary from `TrainingDataCatalog.save_item_labels()`; raises
        HTTP 400 on invalid ID/label data or HTTP 404 if the item does not exist.
    """
    try:
        return get_training_catalog().save_item_labels(item_id, payload)
    except (InvalidItemIdError, InvalidLabelDataError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/items/{item_id}/revert")
def revert_training_data_item_labels_endpoint(item_id: str) -> Dict[str, Any]:
    """Revert an edited training item's annotations back to its saved backup snapshot.

    Algorithm stage: Web API Layer / Storefront & Workbench (training data explorer router).
    Inputs: Path parameter `item_id`.
    Outputs: Restored item dictionary from `TrainingDataCatalog.revert_item_labels()`;
        raises HTTP 400 on invalid ID or HTTP 404 if the item or backup is missing.
    """
    try:
        return get_training_catalog().revert_item_labels(item_id)
    except InvalidItemIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TrainingItemNotFoundError, BackupNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
