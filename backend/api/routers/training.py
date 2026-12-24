"""FastAPI router for the Training Data Explorer & Interactive Label Editor."""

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
    return get_training_catalog().get_summary(origin=origin)


@router.post("/catalog/refresh")
def refresh_training_data_catalog_endpoint() -> Dict[str, Any]:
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
    try:
        return get_training_catalog().save_item_labels(item_id, payload)
    except (InvalidItemIdError, InvalidLabelDataError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TrainingItemNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/items/{item_id}/revert")
def revert_training_data_item_labels_endpoint(item_id: str) -> Dict[str, Any]:
    try:
        return get_training_catalog().revert_item_labels(item_id)
    except InvalidItemIdError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (TrainingItemNotFoundError, BackupNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
