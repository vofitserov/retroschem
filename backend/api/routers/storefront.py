"""FastAPI router for Storefront conversion jobs, demo tiles, and $1.00 checkout/downloads.

Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
"""

from __future__ import annotations

import hmac
from typing import Any, Dict, Optional

from fastapi import APIRouter, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response

from ...models import CVOptions, SchematicModel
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
    """Run full Storefront image conversion and persist the resulting job in storage.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Raw image bytes, `filename`, optional HTTP `content_type`, `store_for_training`
        consent flag, and optional normalized crop rectangle (`crop_x`, `crop_y`, `crop_w`, `crop_h`).
    Outputs: Persisted job status dictionary returned by `SchematicStore.save_conversion_job`;
        raises `HTTPException(400)` if image decoding or conversion fails.
    """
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
def get_store_stats_endpoint() -> Dict[str, Any]:
    """Return public Storefront configuration (billing mode and available demo tiles).

    Training archive counts and uploaded job listings are intentionally excluded from
    the public Storefront and exposed only on the separate R&D Studio server.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: None.
    Outputs: JSON response dictionary with `payment_mode`, `price_display`, and `demo_tiles`.
    """
    store = get_schematic_store()
    is_free = store.payment_mode == "free"
    return {
        "payment_mode": store.payment_mode,
        "price_cents": 0 if is_free else 100,
        "price_display": "Free" if is_free else "$1.00",
        "demo_tiles": list_available_demo_tiles(),
    }


@router.get("/api/demo-tiles")
def list_demo_tiles_endpoint() -> Dict[str, Any]:
    """Return lightweight metadata for demo schematic tiles available on disk.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: None.
    Outputs: JSON dictionary `{"demo_tiles": [...]}` from `list_available_demo_tiles()`.
    """
    return {"demo_tiles": list_available_demo_tiles()}


@router.post("/api/jobs/upload")
async def upload_and_convert_job_endpoint(
    file: UploadFile = File(...),
    crop_x: Optional[float] = Form(None),
    crop_y: Optional[float] = Form(None),
    crop_w: Optional[float] = Form(None),
    crop_h: Optional[float] = Form(None),
) -> Dict[str, Any]:
    """Accept an uploaded schematic image, persist it for R&D Studio, and convert it.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Multipart `file` (`UploadFile`) and optional crop bounds (`crop_x`, `crop_y`,
        `crop_w`, `crop_h`).
    Outputs: Persisted public job response payload from `_run_and_store_job`; raises
        `HTTPException(400)` for empty uploads or `HTTPException(413)` above `MAX_UPLOAD_BYTES`.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 35 MB limit")

    return _run_and_store_job(
        raw,
        file.filename or "uploaded_schematic.png",
        content_type=file.content_type,
        store_for_training=True,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
    )


@router.post("/api/jobs/demo/{tile_id}")
def convert_demo_tile_job_endpoint(tile_id: str) -> Dict[str, Any]:
    """Load a registered demo schematic tile from disk and run a Storefront conversion job.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path parameter `tile_id` matching `DEMO_TILES`.
    Outputs: Persisted public job response payload; raises `HTTPException(404)` when `tile_id`
        is unknown or its image file is absent on disk.
    """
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
        store_for_training=True,
    )


@router.get("/api/jobs/{job_id}")
def get_job_status_endpoint(
    job_id: str,
    session_id: Optional[str] = Query(None),
    token: Optional[str] = Query(None),
    include_previews: bool = Query(False),
) -> Dict[str, Any]:
    """Fetch a Storefront job's status, verifying Stripe session or download token when given.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path `job_id`, optional Stripe `session_id`, optional paid download `token`,
        and `include_previews` query boolean.
    Outputs: Serialized job response dictionary (including `download_token` only after
        constant-time token verification or Stripe session confirmation); raises HTTP 404/403/400.
    """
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
    """Create a Stripe or demo checkout session for an existing Storefront job.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path `job_id`, `req` (`CheckoutCreateRequest` with optional `buyer_email`),
        and FastAPI `request` providing the callback `base_url`.
    Outputs: Checkout session dictionary from `SchematicStore.create_checkout`; raises
        HTTP 404 if the job does not exist or HTTP 400 on checkout creation errors.
    """
    try:
        base_url = str(request.base_url).rstrip("/")
        return get_schematic_store().create_checkout(job_id, base_url=base_url, buyer_email=req.buyer_email)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/checkout/confirm")
def confirm_job_checkout_endpoint(job_id: str, req: CheckoutConfirmRequest) -> Dict[str, Any]:
    """Confirm a demo-mode Storefront checkout order and mark the job paid.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path `job_id` and `req` (`CheckoutConfirmRequest` with optional `order_id`
        and `buyer_email`).
    Outputs: Paid job response dictionary from `SchematicStore.confirm_demo_checkout`;
        raises HTTP 404 if missing or HTTP 403 if demo confirmation is disallowed.
    """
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
    """Verify and process an incoming Stripe payment webhook event.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: FastAPI `request` providing raw webhook payload bytes and optional
        `Stripe-Signature` HTTP header.
    Outputs: Webhook acknowledgement dictionary from `SchematicStore.handle_stripe_webhook`;
        raises `HTTPException(400)` if signature verification fails.
    """
    payload = await request.body()
    try:
        return get_schematic_store().handle_stripe_webhook(payload, stripe_signature)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/jobs/{job_id}/image/{layer}")
def get_job_fullres_image_endpoint(job_id: str, layer: str) -> Response:
    """Serve a full-resolution diagnostic or preview image layer for a Storefront job.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path parameters `job_id` and image `layer` name.
    Outputs: Binary `Response` with image bytes, `Cache-Control`, `X-Image-Width`,
        `X-Image-Height`, and `X-Full-Resolution` headers; raises HTTP 404 or 400 on error.
    """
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
    """Serve a paid schematic export download after validating job payment and token.

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path parameters `job_id` and export format `fmt`, plus optional `token` query string.
    Outputs: Binary attachment `Response` with `Content-Disposition` filename header; raises
        HTTP 404 if missing, HTTP 402 if unpaid/unauthorized, or HTTP 400 for invalid format.
    """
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


@router.post("/api/jobs/{job_id}/export/{fmt}")
def export_edited_job_schematic_endpoint(
    job_id: str,
    fmt: str,
    schematic: SchematicModel,
    token: Optional[str] = Query(None),
) -> Response:
    """Export an edited Storefront schematic directly into `.asc`, `.cir`, `.json`, `.svg`, or `.zip`.

    Persists `edited_schematic.json` alongside the original job so R&D Studio can inspect user
    corrections, while honoring `RETROSCHEM_BILLING_MODE` (`free` vs gated payment).

    Algorithm stage: Web API Layer / Storefront & Workbench (storefront jobs and checkout router).
    Inputs: Path `job_id`, format `fmt`, edited `schematic` (`SchematicModel`), optional `token`.
    Outputs: Binary attachment `Response` regenerated from the edited schematic.
    """
    try:
        content, media_type, dl_name = get_schematic_store().get_paid_download(
            job_id,
            fmt,
            token,
            override_schematic=schematic,
        )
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
