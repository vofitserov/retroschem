"""Thin stateless service facade wrapping recognition, ERC, netlist, export, and simulation.

Heavy ML/CV/SPICE packages (`backend.recognition.pipeline`, `backend.simulator`) are
imported strictly lazily inside `convert_image()` and `simulate_circuit()` so cold
FastAPI startup stays near-zero.
"""

from __future__ import annotations

import base64
from typing import Any, Callable, Dict, List, Optional

from ..erc_validator import auto_fix_schematic, run_erc
from ..ltspice_asc import export_ltspice_asc, export_ltspice_asy_files, import_ltspice_asc
from ..models import CVOptions, SchematicModel, SimulationRequest
from ..netlist import extract_topology, generate_spice_netlist
from ..sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from ..vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS
from .schemas import ConversionBundle, ExportRequest, ImportAscRequest
from .state import get_recognize_fn, get_run_simulation_fn


def convert_image(
    image_bytes: bytes,
    *,
    filename: str,
    options: Optional[CVOptions] = None,
    include_exports: bool = True,
    recognize_fn: Optional[Callable[..., Any]] = None,
) -> ConversionBundle:
    """Single canonical image-to-schematic conversion pipeline used by all API & training routes."""
    fn = recognize_fn or get_recognize_fn()
    rec = fn(image_bytes, filename=filename, options=options)
    sch: SchematicModel = rec.schematic
    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    asc = export_ltspice_asc(sch) if include_exports else ""
    asy_files = export_ltspice_asy_files(sch) if include_exports else {}
    cir = generate_spice_netlist(sch, topo) if include_exports else ""
    return ConversionBundle(
        recognition=rec,
        schematic=sch,
        topology=topo,
        erc=erc,
        meta=dict(rec.meta or {}),
        ocr_tokens=list(rec.ocr_tokens or []),
        previews=dict(rec.previews or {}),
        vector_summary=dict(rec.vector_summary or {}),
        vector_svg=str(rec.vector_svg or ""),
        asc=asc,
        asy_files=asy_files,
        cir=cir,
    )


def build_underlay_data_url(
    raw_bytes: bytes,
    *,
    filename: str,
    content_type: Optional[str],
    meta: Dict[str, Any],
    previews: Dict[str, str],
) -> str:
    """Return preview underlay data URL for cropped/tiled sheets, or native raw data URL."""
    mime = "image/gif" if filename.lower().endswith(".gif") else (content_type or "image/png")
    if meta.get("cropped") or meta.get("large_sheet_tiled"):
        return previews["original"]
    return f"data:{mime};base64," + base64.b64encode(raw_bytes).decode("ascii")


def validate_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    topo = extract_topology(schematic)
    erc = run_erc(schematic, topo)
    return {
        "erc": erc.model_dump(),
        "asc": export_ltspice_asc(schematic),
        "asy_files": export_ltspice_asy_files(schematic),
        "cir": generate_spice_netlist(schematic, topo),
    }


def autofix_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    fixed, changes = auto_fix_schematic(schematic)
    topo = extract_topology(fixed)
    erc = run_erc(fixed, topo)
    return {
        "changes": changes,
        "schematic": fixed.model_dump(),
        "erc": erc.model_dump(),
        "asc": export_ltspice_asc(fixed),
        "asy_files": export_ltspice_asy_files(fixed),
        "cir": generate_spice_netlist(fixed, topo),
    }


def simulate_circuit(
    req: SimulationRequest,
    *,
    run_simulation_fn: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    fn = run_simulation_fn or get_run_simulation_fn()
    res = fn(req)
    return res.model_dump() if hasattr(res, "model_dump") else dict(res)


def export_asc(req: ExportRequest) -> str:
    return export_ltspice_asc(
        req.schematic,
        sim_directive=req.sim_directive,
        include_models=req.include_models,
    )


def export_asy(req: ExportRequest) -> Dict[str, Any]:
    return {"asy_files": export_ltspice_asy_files(req.schematic)}


def export_cir(req: ExportRequest) -> str:
    directives = [req.sim_directive] if req.sim_directive else None
    return generate_spice_netlist(req.schematic, analysis_directives=directives)


def import_asc(req: ImportAscRequest) -> Dict[str, Any]:
    sch = import_ltspice_asc(req.asc_text, title=req.title)
    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    return {
        "schematic": sch.model_dump(),
        "erc": erc.model_dump(),
        "asc": export_ltspice_asc(sch),
        "cir": generate_spice_netlist(sch, topo),
    }


def get_symbol_library() -> Dict[str, Any]:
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


def list_samples() -> Dict[str, Any]:
    items: List[Dict[str, Any]] = [
        {
            "id": sid,
            "name": info["name"],
            "era": info["era"],
            "description": info["description"],
            "recommended_probes": info["recommended_probes"],
            "tran_stop_ms": info["tran_stop_ms"],
        }
        for sid, info in SAMPLE_CIRCUITS.items()
    ]
    return {"samples": items}


def render_sample_gif(sample_id: str) -> bytes:
    info = SAMPLE_CIRCUITS.get(sample_id)
    if not info:
        raise KeyError(sample_id)
    return render_vintage_schematic_gif(info["builder"]())


__all__ = [
    "ConversionBundle",
    "autofix_schematic",
    "build_underlay_data_url",
    "convert_image",
    "export_asc",
    "export_asy",
    "export_cir",
    "get_symbol_library",
    "import_asc",
    "list_samples",
    "render_sample_gif",
    "simulate_circuit",
    "validate_schematic",
]
