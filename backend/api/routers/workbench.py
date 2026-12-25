"""FastAPI router for Workbench endpoints (extract, validate, autofix, simulate, export, samples, assets).

Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
"""

from __future__ import annotations

import base64
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, Response

from ...erc_validator import run_erc
from ...ltspice_asc import export_ltspice_asc
from ...models import CVOptions, SchematicModel, SimulationRequest
from ...netlist import extract_topology, generate_spice_netlist
from ...sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from ..schemas import ExportRequest, ImportAscRequest
from ..service import (
    autofix_schematic,
    build_underlay_data_url,
    convert_image,
    export_asc,
    export_asy,
    export_cir,
    import_asc,
    list_samples,
    render_sample_gif,
    simulate_circuit,
    validate_schematic,
)
from ..state import MAX_UPLOAD_BYTES, get_asset_cache

router = APIRouter(tags=["workbench"])


def _register_workbench_session(
    *,
    raw_bytes: bytes,
    filename: str,
    content_type: Optional[str],
    schematic: SchematicModel,
    meta: Dict[str, Any],
    ocr_tokens: List[Any],
    previews: Dict[str, str],
    vector_summary: Dict[str, Any],
    vector_svg: str,
    gif_b64: str,
    erc: Any,
    asc: str,
    cir: str,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Register a full-resolution workbench asset session and build its JSON payload.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: Raw image bytes, `filename`, `content_type`, `schematic`, recognition `meta`,
        `ocr_tokens`, `previews`, `vector_summary`, `vector_svg`, `gif_b64` underlay URI,
        `erc` report, `asc`/`cir` exports, optional `crop_box`, and optional `extra` keys.
    Outputs: Workbench API response dict containing `asset_id`, `preview_urls`, serialized
        `schematic` and `erc`, previews, vector data, exports, and merged `extra` fields.
    """
    sch_dict = schematic.model_dump()
    cache = get_asset_cache()
    asset_id = cache.register_session(
        raw_bytes=raw_bytes,
        filename=filename,
        content_type=content_type,
        schematic=sch_dict,
        meta=meta,
        vector_svg=vector_svg or "",
        previews=previews,
        crop_box=crop_box,
    )
    return {
        **(extra or {}),
        "asset_id": asset_id,
        "schematic": sch_dict,
        "meta": meta,
        "ocr_tokens": ocr_tokens,
        "previews": previews,
        "preview_urls": cache.build_preview_urls(asset_id),
        "vector_summary": vector_summary,
        "vector_svg": vector_svg,
        "gif_b64": gif_b64,
        "erc": erc.model_dump(),
        "asc": asc,
        "cir": cir,
    }


@router.get("/api/samples")
def list_samples_endpoint() -> Dict[str, Any]:
    """Return metadata for all built-in vintage sample circuits.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: None.
    Outputs: JSON dictionary `{"samples": [...]}` produced by `list_samples()`.
    """
    return list_samples()


@router.get("/api/samples/{sample_id}/gif")
def get_sample_gif_endpoint(sample_id: str) -> Response:
    """Serve an inline rendered vintage GIF image for a built-in sample circuit.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: Path parameter `sample_id` naming an entry in `SAMPLE_CIRCUITS`.
    Outputs: `image/gif` `Response` with inline `Content-Disposition`; raises HTTP 404
        when `sample_id` is unknown.
    """
    try:
        gif_bytes = render_sample_gif(sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Sample circuit not found") from exc
    return Response(
        content=gif_bytes,
        media_type="image/gif",
        headers={"Content-Disposition": f'inline; filename="{sample_id}.gif"'},
    )


@router.post("/api/samples/{sample_id}/load")
def load_sample_endpoint(
    sample_id: str,
    mode: str = "cv",
    threshold_offset: int = 12,
    denoise_strength: int = 1,
    min_wire_length: int = 24,
    gap_bridge: int = 6,
    auto_deskew: bool = True,
    enable_ocr: bool = True,
) -> Dict[str, Any]:
    """Load a built-in sample circuit into a Workbench session in reference or CV mode.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: Path `sample_id`, `mode` (`"cv"` or `"reference"`), and CV pipeline parameters
        (`threshold_offset`, `denoise_strength`, `min_wire_length`, `gap_bridge`,
        `auto_deskew`, `enable_ocr`).
    Outputs: Registered Workbench session payload including sample probe/transient metadata;
        raises `HTTPException(404)` if `sample_id` is not registered.
    """
    info = SAMPLE_CIRCUITS.get(sample_id)
    if not info:
        raise HTTPException(status_code=404, detail="Sample circuit not found")
    ref_sch: SchematicModel = info["builder"]()
    gif_bytes = render_vintage_schematic_gif(ref_sch)
    gif_data_url = "data:image/gif;base64," + base64.b64encode(gif_bytes).decode("ascii")

    if mode == "reference":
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
        topo = extract_topology(chosen_sch)
        erc = run_erc(chosen_sch, topo)
        asc = export_ltspice_asc(chosen_sch)
        cir = generate_spice_netlist(chosen_sch, topo)
    else:
        opts = CVOptions(
            threshold_offset=threshold_offset,
            denoise_strength=denoise_strength,
            min_wire_length=min_wire_length,
            gap_bridge=gap_bridge,
            auto_deskew=auto_deskew,
            enable_ocr=enable_ocr,
        )
        bundle = convert_image(gif_bytes, filename=f"{sample_id}.gif", options=opts)
        chosen_sch = bundle.schematic
        meta_dict = bundle.meta
        ocr_tokens = bundle.ocr_tokens
        previews_dict = bundle.previews
        vector_summary = bundle.vector_summary
        vector_svg = bundle.vector_svg
        erc = bundle.erc
        asc = bundle.asc
        cir = bundle.cir

    return _register_workbench_session(
        raw_bytes=gif_bytes,
        filename=f"{sample_id}.gif",
        content_type="image/gif",
        schematic=chosen_sch,
        meta=meta_dict,
        ocr_tokens=ocr_tokens,
        previews=previews_dict,
        vector_summary=vector_summary,
        vector_svg=vector_svg,
        gif_b64=gif_data_url,
        erc=erc,
        asc=asc,
        cir=cir,
        extra={
            "mode": mode,
            "sample_id": sample_id,
            "recommended_probes": info["recommended_probes"],
            "tran_stop_ms": info["tran_stop_ms"],
        },
    )


@router.post("/api/extract")
async def extract_from_upload_endpoint(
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
    """Convert an uploaded schematic image using local offline recognition for Workbench.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: Multipart `file` (`UploadFile`), CV form parameters (`threshold_offset`,
        `denoise_strength`, `min_wire_length`, `gap_bridge`, `auto_deskew`, `enable_ocr`,
        `grid_scale`), and optional crop box (`crop_x`, `crop_y`, `crop_w`, `crop_h`).
    Outputs: Registered Workbench session JSON dictionary including `asy_files`; raises
        HTTP 400 on empty/unreadable uploads or HTTP 413 when exceeding `MAX_UPLOAD_BYTES`.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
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
    fname = file.filename or "vintage.gif"
    try:
        bundle = convert_image(raw, filename=fname, options=opts)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to decode or analyze image: {exc}") from exc

    crop_box = (
        (crop_x, crop_y, crop_w, crop_h)
        if (crop_x is not None and crop_y is not None and crop_w is not None and crop_h is not None)
        else None
    )
    underlay_b64 = build_underlay_data_url(
        raw,
        filename=fname,
        content_type=file.content_type,
        meta=bundle.meta,
        previews=bundle.previews,
    )
    return _register_workbench_session(
        raw_bytes=raw,
        filename=fname,
        content_type=file.content_type,
        schematic=bundle.schematic,
        meta=bundle.meta,
        ocr_tokens=bundle.ocr_tokens,
        previews=bundle.previews,
        vector_summary=bundle.vector_summary,
        vector_svg=bundle.vector_svg,
        gif_b64=underlay_b64,
        erc=bundle.erc,
        asc=bundle.asc,
        cir=bundle.cir,
        crop_box=crop_box,
        extra={"asy_files": bundle.asy_files},
    )


@router.get("/api/assets/{asset_id}/{layer}")
def get_workbench_asset_layer_endpoint(asset_id: str, layer: str) -> Response:
    """Serve full-native-resolution image bytes for a cached Workbench session layer.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: Path parameters `asset_id` and `layer` name in `FullResAssetCache`.
    Outputs: Binary image `Response` with private `Cache-Control`, `X-Image-Width`,
        `X-Image-Height`, and `X-Full-Resolution` headers; raises HTTP 404 or 400 on error.
    """
    try:
        content, media_type, w, h = get_asset_cache().get_layer(asset_id, layer)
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


@router.post("/api/validate")
def validate_schematic_endpoint(schematic: SchematicModel) -> Dict[str, Any]:
    """Validate a Workbench schematic via ERC and return regenerated exports.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `schematic` (`SchematicModel`).
    Outputs: JSON dictionary with `erc`, `asc`, `asy_files`, and `cir` from `validate_schematic()`.
    """
    return validate_schematic(schematic)


@router.post("/api/autofix")
def autofix_schematic_endpoint(schematic: SchematicModel) -> Dict[str, Any]:
    """Auto-fix common ERC issues in a Workbench schematic and re-validate it.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `schematic` (`SchematicModel`).
    Outputs: JSON dictionary with `changes`, repaired `schematic`, `erc`, and exports
        from `autofix_schematic()`.
    """
    return autofix_schematic(schematic)


@router.post("/api/simulate")
def simulate_circuit_endpoint(req: SimulationRequest) -> Dict[str, Any]:
    """Run SPICE circuit simulation for a Workbench `SimulationRequest`.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `req` (`SimulationRequest`).
    Outputs: Serialized simulation result dictionary from `simulate_circuit()`.
    """
    return simulate_circuit(req)


@router.post("/api/export/asc")
def export_asc_endpoint(req: ExportRequest) -> PlainTextResponse:
    """Export a Workbench schematic as plain-text LTspice `.asc` content.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `req` (`ExportRequest`).
    Outputs: UTF-8 `PlainTextResponse` containing the `.asc` text from `export_asc()`.
    """
    return PlainTextResponse(export_asc(req), media_type="text/plain; charset=utf-8")


@router.post("/api/export/asy")
def export_asy_endpoint(req: ExportRequest) -> Dict[str, Any]:
    """Export custom LTspice `.asy` symbol definitions for a Workbench schematic.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `req` (`ExportRequest`).
    Outputs: JSON dictionary `{"asy_files": ...}` produced by `export_asy()`.
    """
    return export_asy(req)


@router.post("/api/export/cir")
def export_cir_endpoint(req: ExportRequest) -> PlainTextResponse:
    """Export a Workbench schematic as a plain-text SPICE `.cir` netlist.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `req` (`ExportRequest`).
    Outputs: UTF-8 `PlainTextResponse` containing the `.cir` netlist from `export_cir()`.
    """
    return PlainTextResponse(export_cir(req), media_type="text/plain; charset=utf-8")


@router.post("/api/import/asc")
def import_asc_endpoint(req: ImportAscRequest) -> Dict[str, Any]:
    """Import an LTspice `.asc` schematic into Workbench model, ERC, and export formats.

    Algorithm stage: Web API Layer / Storefront & Workbench (interactive workbench router).
    Inputs: JSON request body parsed into `req` (`ImportAscRequest`).
    Outputs: JSON dictionary with `schematic`, `erc`, `asc`, and `cir` from `import_asc()`.
    """
    return import_asc(req)
