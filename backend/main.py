"""
FastAPI Backend for RetroSchem — Vintage Electronics GIF to LTspice (.asc)
Converter, ERC Validator, and Analog Circuit Simulator.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .erc_validator import auto_fix_schematic, run_erc
from .fullres_previews import FullResAssetCache
from .ltspice_asc import export_ltspice_asc, export_ltspice_asy_files, import_ltspice_asc
from .models import CVOptions, SchematicModel, SimulationRequest
from .netlist import extract_topology, generate_spice_netlist
from .sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from .storage_payments import SchematicStore
from .vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS


def _get_extract_schematic_from_gif():
    fn = globals().get("extract_schematic_from_gif")
    if fn is not None:
        return fn
    from .cv_pipeline import extract_schematic_from_gif as _extract

    return _extract


def _get_run_simulation():
    fn = globals().get("run_simulation")
    if fn is not None:
        return fn
    from .simulator import run_simulation as _sim

    return _sim


def __getattr__(name: str) -> Any:
    """Lazy backwards-compatible exports for heavy CV/simulation symbols."""
    if name == "extract_schematic_from_gif":
        from .cv_pipeline import extract_schematic_from_gif as _extract

        return _extract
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ExportRequest(BaseModel):
    schematic: SchematicModel
    sim_directive: Optional[str] = None
    include_models: bool = True


class ImportAscRequest(BaseModel):
    asc_text: str
    title: str = "Imported LTspice Schematic"


class CheckoutCreateRequest(BaseModel):
    buyer_email: Optional[str] = None


class CheckoutConfirmRequest(BaseModel):
    order_id: Optional[str] = None
    buyer_email: Optional[str] = None


_DEMO_TILES_DIR = Path(__file__).resolve().parent.parent / "tests" / "tile_benchmark" / "tiles_sx550_hires"
_REAL_CIRCUITS_DIR = Path(__file__).resolve().parent.parent / "tests" / "real_circuits"
_MAX_UPLOAD_BYTES = 35 * 1024 * 1024  # 35 MB limit for huge high-DPI full-sheet scans
_DEMO_TILES: Dict[str, Dict[str, str]] = {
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
        "file": "360edf-tuner.png",
        "path": str(_REAL_CIRCUITS_DIR / "360edf-tuner.png"),
        "subtitle": "Full-sheet auto-tiled conversion · 200+ elements · multi-stage net stitching",
    },
}


def _resolve_demo_tile_path(info: Dict[str, str]) -> Path:
    if "path" in info and info["path"]:
        return Path(info["path"])
    return _DEMO_TILES_DIR / info["file"]


def _list_available_demo_tiles() -> List[Dict[str, str]]:
    """Return lightweight demo tile metadata using stat() only — never reads/decodes image bytes."""
    return [
        {"id": tid, "name": info["name"], "subtitle": info["subtitle"]}
        for tid, info in _DEMO_TILES.items()
        if _resolve_demo_tile_path(info).exists()
    ]


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "engine": "Local Offline YOLOv11n-Pose ONNX + Deterministic Graph Tracer + RapidOCR + MNA SPICE",
        "payment_mode": schematic_store.payment_mode,
    }


@app.get("/api/library")
def get_library() -> Dict[str, Any]:
    """Return all supported vintage symbols (with exact LTspice pin coords) and device models."""
    symbols = {}
    for key, sym in SYMBOL_LIBRARY.items():
        symbols[key] = {
            "comp_type": sym.comp_type,
            "ltspice_symbol": sym.ltspice_symbol,
            "display_name": sym.display_name,
            "prefix": sym.prefix,
            "category": sym.category,
            "default_value": sym.default_value,
            "default_model": sym.default_model,
            "bbox": list(sym.bbox),
            "pins": [{"name": p.name, "dx": p.dx, "dy": p.dy, "order": p.order} for p in sym.pins],
        }
    return {"symbols": symbols, "models": VINTAGE_MODELS}


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    for sid, info in SAMPLE_CIRCUITS.items():
        items.append({
            "id": sid,
            "name": info["name"],
            "era": info["era"],
            "description": info["description"],
            "recommended_probes": info["recommended_probes"],
            "tran_stop_ms": info["tran_stop_ms"],
        })
    return {"samples": items}


@app.get("/api/samples/{sample_id}/gif")
def get_sample_gif(sample_id: str) -> Response:
    info = SAMPLE_CIRCUITS.get(sample_id)
    if not info:
        raise HTTPException(status_code=404, detail="Sample circuit not found")
    sch = info["builder"]()
    gif_bytes = render_vintage_schematic_gif(sch)
    return Response(
        content=gif_bytes,
        media_type="image/gif",
        headers={"Content-Disposition": f'inline; filename="{sample_id}.gif"'},
    )


@app.post("/api/samples/{sample_id}/load")
def load_sample(
    sample_id: str,
    mode: str = "cv",  # "cv" runs the real OpenCV GIF pipeline; "reference" loads verified reference + GIF underlay
    threshold_offset: int = 12,
    denoise_strength: int = 1,
    min_wire_length: int = 24,
    gap_bridge: int = 6,
    auto_deskew: bool = True,
    enable_ocr: bool = True,
) -> Dict[str, Any]:
    info = SAMPLE_CIRCUITS.get(sample_id)
    if not info:
        raise HTTPException(status_code=404, detail="Sample circuit not found")
    ref_sch: SchematicModel = info["builder"]()
    gif_bytes = render_vintage_schematic_gif(ref_sch)
    gif_data_url = "data:image/gif;base64," + base64.b64encode(gif_bytes).decode("ascii")

    if mode == "reference":
        # Fast path: verified reference schematic + rendered GIF underlay without loading ONNX/RapidOCR
        ref_sch.image_transform = {
            "scale": 1.0,
            "offset_x": 0.0,
            "offset_y": 0.0,
            "img_width": ref_sch.sheet_width,
            "img_height": ref_sch.sheet_height,
        }
        chosen_sch = ref_sch
        meta_dict: Dict[str, Any] = {
            "format": "GIF",
            "mode": "reference",
            "orig_width": max(760, ref_sch.sheet_width),
            "orig_height": max(480, ref_sch.sheet_height),
            "components_detected": len(ref_sch.components),
            "wire_segments_detected": len(ref_sch.wires),
            "ocr_tokens_detected": 0,
            "cropped": False,
        }
        ocr_tokens: List[Any] = []
        previews_dict: Dict[str, str] = {"original": gif_data_url}
        vector_summary: Dict[str, Any] = {}
        vector_svg = ""
    else:
        opts = CVOptions(
            threshold_offset=threshold_offset,
            denoise_strength=denoise_strength,
            min_wire_length=min_wire_length,
            gap_bridge=gap_bridge,
            auto_deskew=auto_deskew,
            enable_ocr=enable_ocr,
        )
        cv_res = _get_extract_schematic_from_gif()(gif_bytes, filename=f"{sample_id}.gif", options=opts)
        chosen_sch = cv_res["schematic"]
        meta_dict = cv_res["meta"]
        ocr_tokens = cv_res["ocr_tokens"]
        previews_dict = cv_res["previews"]
        vector_summary = cv_res["vector_summary"]
        vector_svg = cv_res["vector_svg"]

    topo = extract_topology(chosen_sch)
    erc = run_erc(chosen_sch, topo)
    asc = export_ltspice_asc(chosen_sch)
    cir = generate_spice_netlist(chosen_sch, topo)

    asset_id = asset_cache.register_session(
        raw_bytes=gif_bytes,
        filename=f"{sample_id}.gif",
        content_type="image/gif",
        schematic=chosen_sch.model_dump(),
        meta=meta_dict,
        vector_svg=vector_svg or "",
        previews=previews_dict,
    )

    return {
        "mode": mode,
        "sample_id": sample_id,
        "asset_id": asset_id,
        "recommended_probes": info["recommended_probes"],
        "tran_stop_ms": info["tran_stop_ms"],
        "schematic": chosen_sch.model_dump(),
        "meta": meta_dict,
        "ocr_tokens": ocr_tokens,
        "previews": previews_dict,
        "preview_urls": asset_cache.build_preview_urls(asset_id),
        "vector_summary": vector_summary,
        "vector_svg": vector_svg,
        "gif_b64": gif_data_url,
        "erc": erc.model_dump(),
        "asc": asc,
        "cir": cir,
    }


@app.post("/api/extract")
async def extract_from_upload(
    file: UploadFile = File(...),
    threshold_offset: int = Form(12),
    denoise_strength: int = Form(1),
    min_wire_length: int = Form(24),
    gap_bridge: int = Form(6),
    auto_deskew: bool = Form(True),
    enable_ocr: bool = Form(True),
    grid_scale: float = Form(1.0),
    crop_x: Optional[float] = Form(None),
    crop_y: Optional[float] = Form(None),
    crop_w: Optional[float] = Form(None),
    crop_h: Optional[float] = Form(None),
) -> Dict[str, Any]:
    """Upload a vintage circuit GIF (or PNG/JPG/BMP) and run local OpenCV + RapidOCR extraction."""
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 35 MB limit")

    opts = CVOptions(
        threshold_offset=threshold_offset,
        denoise_strength=denoise_strength,
        min_wire_length=min_wire_length,
        gap_bridge=gap_bridge,
        auto_deskew=auto_deskew,
        enable_ocr=enable_ocr,
        grid_scale=grid_scale,
        crop_x=crop_x,
        crop_y=crop_y,
        crop_w=crop_w,
        crop_h=crop_h,
    )
    try:
        cv_res = _get_extract_schematic_from_gif()(raw, filename=file.filename or "vintage.gif", options=opts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode or analyze image: {exc}") from exc

    sch: SchematicModel = cv_res["schematic"]
    sch_dict = sch.model_dump()
    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    asc = export_ltspice_asc(sch)
    asy_files = export_ltspice_asy_files(sch)
    cir = generate_spice_netlist(sch, topo)

    crop_box = (
        (crop_x, crop_y, crop_w, crop_h)
        if (crop_x is not None and crop_y is not None and crop_w is not None and crop_h is not None)
        else None
    )
    asset_id = asset_cache.register_session(
        raw_bytes=raw,
        filename=file.filename or "vintage.gif",
        content_type=file.content_type,
        schematic=sch_dict,
        meta=cv_res["meta"],
        vector_svg=cv_res.get("vector_svg") or "",
        previews=cv_res.get("previews") or {},
        crop_box=crop_box,
    )

    mime = "image/gif" if (file.filename or "").lower().endswith(".gif") else (file.content_type or "image/png")
    underlay_b64 = (
        cv_res["previews"]["original"]
        if (cv_res["meta"].get("cropped") or cv_res["meta"].get("large_sheet_tiled"))
        else f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
    )
    return {
        "asset_id": asset_id,
        "schematic": sch_dict,
        "meta": cv_res["meta"],
        "ocr_tokens": cv_res["ocr_tokens"],
        "previews": cv_res["previews"],
        "preview_urls": asset_cache.build_preview_urls(asset_id),
        "vector_summary": cv_res["vector_summary"],
        "vector_svg": cv_res["vector_svg"],
        "gif_b64": underlay_b64,
        "erc": erc.model_dump(),
        "asc": asc,
        "asy_files": asy_files,
        "cir": cir,
    }


@app.get("/api/assets/{asset_id}/{layer}")
def get_workbench_asset_layer(asset_id: str, layer: str) -> Response:
    """Serve 100% full-native-resolution image bytes for a Workbench session layer (zero 2400px downscale)."""
    try:
        content, media_type, w, h = asset_cache.get_layer(asset_id, layer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=3600",
            "X-Image-Width": str(w),
            "X-Image-Height": str(h),
            "X-Full-Resolution": "true",
        },
    )


@app.post("/api/validate")
def validate_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    topo = extract_topology(schematic)
    erc = run_erc(schematic, topo)
    asc = export_ltspice_asc(schematic)
    asy_files = export_ltspice_asy_files(schematic)
    cir = generate_spice_netlist(schematic, topo)
    return {
        "erc": erc.model_dump(),
        "asc": asc,
        "asy_files": asy_files,
        "cir": cir,
    }


@app.post("/api/autofix")
def autofix_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    fixed, changes = auto_fix_schematic(schematic)
    topo = extract_topology(fixed)
    erc = run_erc(fixed, topo)
    asc = export_ltspice_asc(fixed)
    asy_files = export_ltspice_asy_files(fixed)
    cir = generate_spice_netlist(fixed, topo)
    return {
        "schematic": fixed.model_dump(),
        "changes": changes,
        "erc": erc.model_dump(),
        "asc": asc,
        "asy_files": asy_files,
        "cir": cir,
    }


@app.post("/api/simulate")
def simulate_circuit(req: SimulationRequest) -> Dict[str, Any]:
    return _get_run_simulation()(req)


@app.post("/api/export/asc")
def export_asc_endpoint(req: ExportRequest) -> PlainTextResponse:
    asc = export_ltspice_asc(req.schematic, sim_directive=req.sim_directive, include_models=req.include_models)
    return PlainTextResponse(content=asc, media_type="text/plain; charset=utf-8")


@app.post("/api/export/asy")
def export_asy_endpoint(req: ExportRequest) -> Dict[str, Any]:
    """Export auto-generated LTspice `.asy` custom symbol files for multi-pin ICs."""
    return {"asy_files": export_ltspice_asy_files(req.schematic)}


@app.post("/api/export/cir")
def export_cir_endpoint(req: ExportRequest) -> PlainTextResponse:
    directives = [req.sim_directive] if req.sim_directive else None
    cir = generate_spice_netlist(req.schematic, analysis_directives=directives)
    return PlainTextResponse(content=cir, media_type="text/plain; charset=utf-8")


@app.post("/api/import/asc")
def import_asc_endpoint(req: ImportAscRequest) -> Dict[str, Any]:
    sch = import_ltspice_asc(req.asc_text, title=req.title)
    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    asc = export_ltspice_asc(sch)
    cir = generate_spice_netlist(sch, topo)
    return {
        "schematic": sch.model_dump(),
        "erc": erc.model_dump(),
        "asc": asc,
        "cir": cir,
    }


# ---------------------------------------------------------------------------
# Storefront API: Upload -> Store for Training -> Render -> $1 Paid Download
# ---------------------------------------------------------------------------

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
        cv_res = _get_extract_schematic_from_gif()(raw, filename=filename, options=opts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode or convert schematic image: {exc}") from exc

    sch: SchematicModel = cv_res["schematic"]
    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    asc = export_ltspice_asc(sch)
    asy_files = export_ltspice_asy_files(sch)
    cir = generate_spice_netlist(sch, topo)

    mime = "image/gif" if filename.lower().endswith(".gif") else (content_type or "image/png")
    underlay_b64 = (
        cv_res["previews"]["original"]
        if (cv_res["meta"].get("cropped") or cv_res["meta"].get("large_sheet_tiled"))
        else f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
    )
    crop_box = (
        (crop_x, crop_y, crop_w, crop_h)
        if (crop_x is not None and crop_y is not None and crop_w is not None and crop_h is not None)
        else None
    )
    return schematic_store.save_conversion_job(
        raw_bytes=raw,
        filename=filename,
        cv_res=cv_res,
        erc_dict=erc.model_dump(),
        asc_text=asc,
        cir_text=cir,
        underlay_b64=underlay_b64,
        store_for_training=store_for_training,
        crop_box=crop_box,
        asy_files=asy_files,
    )


@app.get("/api/store/stats")
def get_store_stats(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    """Return training archive stats, payment mode/price, demo tiles, and recent jobs."""
    archive = schematic_store.list_training_archive(limit=limit)
    archive["demo_tiles"] = _list_available_demo_tiles()
    return archive


@app.get("/api/demo-tiles")
def list_demo_tiles_endpoint() -> Dict[str, Any]:
    """Return lightweight built-in demo tile metadata without loading or decoding any image bytes."""
    return {"demo_tiles": _list_available_demo_tiles()}


@app.get("/api/jobs")
def list_jobs_endpoint(limit: int = Query(20, ge=1, le=100)) -> Dict[str, Any]:
    """Return lightweight metadata for recent conversion jobs from SQLite (zero image reads/base64)."""
    return schematic_store.list_training_archive(limit=limit)


@app.get("/api/training/archive")
def list_training_archive_endpoint(limit: int = Query(50, ge=1, le=100)) -> Dict[str, Any]:
    """Return schematics persisted on disk & SQLite for future YOLOv11n-pose training."""
    return schematic_store.list_training_archive(limit=limit)


@app.post("/api/jobs/upload")
async def upload_and_convert_job(
    file: UploadFile = File(...),
    store_for_training: bool = Form(True),
    crop_x: Optional[float] = Form(None),
    crop_y: Optional[float] = Form(None),
    crop_w: Optional[float] = Form(None),
    crop_h: Optional[float] = Form(None),
) -> Dict[str, Any]:
    """
    Upload any schematic image, persist it to the training archive, convert to schematic
    representation for live interactive rendering, and gate file downloads behind $1.00.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty")
    if len(raw) > _MAX_UPLOAD_BYTES:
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


@app.post("/api/jobs/demo/{tile_id}")
def convert_demo_tile_job(tile_id: str, store_for_training: bool = Query(True)) -> Dict[str, Any]:
    """Run a 1-click conversion on a built-in Pioneer SX-550 hi-res schematic tile."""
    info = _DEMO_TILES.get(tile_id)
    if not info:
        raise HTTPException(status_code=404, detail="Demo tile not found")
    path = _resolve_demo_tile_path(info)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Demo tile image not available")
    return _run_and_store_job(
        path.read_bytes(),
        info["file"],
        content_type="image/png",
        store_for_training=store_for_training,
    )


@app.get("/api/jobs/{job_id}")
def get_job_status(
    job_id: str,
    session_id: Optional[str] = Query(None),
    token: Optional[str] = Query(None),
    include_previews: bool = Query(False),
) -> Dict[str, Any]:
    """Load an existing conversion job and optionally verify a returning Stripe Checkout session."""
    try:
        if session_id:
            return schematic_store.verify_stripe_session(job_id, session_id)
        row = schematic_store.get_job_row(job_id)
        if row is None:
            raise KeyError(job_id)
        import hmac as _hmac

        stored_tok = row["download_token"] or ""
        token_ok = bool(row["paid"] and token and stored_tok and _hmac.compare_digest(token, stored_tok))
        return schematic_store.build_job_response(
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


@app.post("/api/jobs/{job_id}/checkout")
def create_job_checkout(
    job_id: str,
    req: CheckoutCreateRequest,
    request: Request,
) -> Dict[str, Any]:
    """Create a $1.00 USD checkout session (live Stripe if configured, else local test checkout)."""
    try:
        base_url = str(request.base_url).rstrip("/")
        return schematic_store.create_checkout(job_id, base_url=base_url, buyer_email=req.buyer_email)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/checkout/confirm")
def confirm_job_checkout(job_id: str, req: CheckoutConfirmRequest) -> Dict[str, Any]:
    """Confirm a local test-mode $1.00 payment and unlock all schematic downloads."""
    try:
        return schematic_store.confirm_demo_checkout(
            job_id,
            order_id=req.order_id,
            buyer_email=req.buyer_email,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/payments/webhook")
async def stripe_webhook_endpoint(
    request: Request,
    stripe_signature: Optional[str] = Header(None, alias="Stripe-Signature"),
) -> Dict[str, Any]:
    """Official Stripe webhook handler for `checkout.session.completed`."""
    payload = await request.body()
    try:
        return schematic_store.handle_stripe_webhook(payload, stripe_signature)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/image/{layer}")
def get_job_fullres_image(job_id: str, layer: str) -> Response:
    """Serve 100% full-native-resolution image bytes for any Storefront job layer (zero 2400px downscale)."""
    try:
        content, media_type, w, h = schematic_store.get_job_image_layer(job_id, layer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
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


@app.get("/api/jobs/{job_id}/download/{fmt}")
def download_paid_schematic(
    job_id: str,
    fmt: str,
    token: Optional[str] = Query(None),
) -> Response:
    """Server-enforced $1.00 gated schematic download (.asc, .cir, .json, .svg, .zip)."""
    try:
        content, media_type, dl_name = schematic_store.get_paid_download(job_id, fmt, token)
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


# Serve static frontend SPA
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
