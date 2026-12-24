"""FastAPI router for Storefront conversion jobs, demo tiles, and $1.00 checkout/downloads."""

from __future__ import annotations

import hmac
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from ...models import CVOptions
from ..schemas import CheckoutConfirmRequest, CheckoutCreateRequest
from ..service import build_underlay_data_url, convert_image
from ..state import (
    DEMO_TILES,
    MAX_UPLOAD_BYTES,
    get_schematic_store,
    list_available_demo_tiles,
    resolve_demo_tile_path,
)

router = APIRouter(tags=["storefront"])


def _run_and_store_job(
    raw: bytes,
    filename: str,
    *,
    content_type: Optional[str] = None,
    store_for_training: bool = True,
    crop_x: Optional[float] = None,
    crop_y: Optional[float] = None,
    crop_w: Optional[float] = None,
    crop_h: Optional[float] = None,
) -> Dict[str, Any]:
    opts = CVOptions(
        use_vision_model=True,
        enable_ocr=True,
        auto_deskew=True,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
    )
    try:
        bundle = convert_image(raw, filename=filename, options=opts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode or convert schematic image: {exc}") from exc

    underlay_b64 = build_underlay_data_url(
        raw,
        filename=filename,
        content_type=content_type,
        meta=bundle.meta,
        previews=bundle.previews,
    )
    crop_box = (
        (crop_x, crop_y, crop_w, crop_h)
        if (crop_x is not None and crop_y is not None and crop_w is not None and crop_h is not None)
        else None
    )
    return get_schematic_store().save_conversion_job(
        raw_bytes=raw,
        filename=filename,
        recognition=bundle.recognition,
        erc_dict=bundle.erc.model_dump(),
        asc_text=bundle.asc,
        cir_text=bundle.cir,
        underlay_b64=underlay_b64,
        store_for_training=store_for_training,
        crop_box=crop_box,
        asy_files=bundle.asy_files,
    )


@router.get("/api/store/stats")
def get_store_stats_endpoint(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    archive = get_schematic_store().list_training_archive(limit=limit)
    archive["demo_tiles"] = list_available_demo_tiles()
    return archive


@router.get("/api/demo-tiles")
def list_demo_tiles_endpoint() -> Dict[str, Any]:
    return {"demo_tiles": list_available_demo_tiles()}


@router.get("/api/jobs")
def list_jobs_endpoint(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    return get_schematic_store().list_training_archive(limit=limit)


@router.get("/api/training/archive")
def list_training_archive_endpoint(limit: int = Query(50, ge=1, le=100)) -> Dict[str, Any]:
    return get_schematic_store().list_training_archive(limit=limit)


@router.post("/api/jobs/upload")
async def upload_and_convert_job_endpoint(
    file: UploadFile = File(...),
    store_for_training: bool = Form(True),
    crop_x: Optional[float] = Form(None),
    crop_y: Optional[float] = Form(None),
    crop_w: Optional[float] = Form(None),
    crop_h: Optional[float] = Form(None),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 35 MB limit")

    return _run_and_store_job(
        raw,
        file.filename or "uploaded_schematic.png",
        content_type=file.content_type,
        store_for_training=store_for_training,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
    )


@router.post("/api/jobs/demo/{tile_id}")
def convert_demo_tile_job_endpoint(tile_id: str, store_for_training: bool = Query(True)) -> Dict[str, Any]:
    info = DEMO_TILES.get(tile_id)
    if not info:
        raise HTTPException(status_code=404, detail="Demo tile not found")
    path = resolve_demo_tile_path(info)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Demo tile image not available")
    return _run_and_store_job(
        path.read_bytes(),
        info["file"],
        content_type="image/png",
        store_for_training=store_for_training,
    )


@router.get("/api/jobs/{job_id}")
def get_job_status_endpoint(
    job_id: str,
    session_id: Optional[str] = Query(None),
    token: Optional[str] = Query(None),
    include_previews: bool = Query(False),
) -> Dict[str, Any]:
    store = get_schematic_store()
    try:
        if session_id:
            return store.verify_stripe_session(job_id, session_id)
        row = store.get_job_row(job_id)
        if row is None:
            raise KeyError(job_id)
        stored_tok = row["download_token"] or ""
        token_ok = bool(row["paid"] and token and stored_tok and hmac.compare_digest(token, stored_tok))
        return store.build_job_response(
            job_id,
            include_download_token=token_ok,
            include_inline_previews=include_previews,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/checkout")
def create_job_checkout_endpoint(
    job_id: str,
    req: CheckoutCreateRequest,
    request: Request,
) -> Dict[str, Any]:
    try:
        base_url = str(request.base_url).rstrip("/")
        return get_schematic_store().create_checkout(job_id, base_url=base_url, buyer_email=req.buyer_email)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/checkout/confirm")
def confirm_job_checkout_endpoint(job_id: str, req: CheckoutConfirmRequest) -> Dict[str, Any]:
    try:
        return get_schematic_store().confirm_demo_checkout(
            job_id,
            order_id=req.order_id,
            buyer_email=req.buyer_email,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/api/payments/webhook")
async def stripe_webhook_endpoint(
    request: Request,
    stripe_signature: Optional[str] = Header(None, alias="Stripe-Signature"),
) -> Dict[str, Any]:
    payload = await request.body()
    try:
        return get_schematic_store().handle_stripe_webhook(payload, stripe_signature)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/jobs/{job_id}/image/{layer}")
def get_job_fullres_image_endpoint(job_id: str, layer: str) -> Response:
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


@router.get("/api/jobs/{job_id}/download/{fmt}")
def download_paid_schematic_endpoint(
    job_id: str,
    fmt: str,
    token: Optional[str] = Query(None),
) -> Response:
    try:
        content, media_type, dl_name = get_schematic_store().get_paid_download(job_id, fmt, token)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=402, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )
