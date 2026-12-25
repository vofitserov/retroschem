"""Thin stateless service facade wrapping recognition, ERC, netlist, export, and simulation.

Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).

Heavy ML/CV/SPICE packages (`backend.recognition.pipeline`, `backend.simulator`) are
imported strictly lazily inside `convert_image()` and `simulate_circuit()` so cold
FastAPI startup stays near-zero.
"""

from __future__ import annotations

import base64
from typing import Any, Callable, Dict, List, Optional

from ..erc_validator import auto_fix_schematic, run_erc
from ..ltspice_asc import export_ltspice_asc, export_ltspice_asy_files, import_ltspice_asc
from ..models import SchematicModel, SimulationRequest
from ..netlist import extract_topology, generate_spice_netlist
from ..sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from ..vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS
from .convert import convert_image
from .schemas import ConversionBundle, ExportRequest, ImportAscRequest
from .state import get_run_simulation_fn


def build_underlay_data_url(
    raw_bytes: bytes,
    *,
    filename: str,
    content_type: Optional[str],
    meta: Dict[str, Any],
    previews: Dict[str, str],
) -> str:
    """Build the base64 image underlay data URL for Storefront and Workbench viewers.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: Raw uploaded image bytes, `filename`, optional HTTP `content_type`,
        recognition `meta` flags (`cropped`, `large_sheet_tiled`), and `previews` map.
    Outputs: Data URL string — `previews["original"]` for cropped/tiled sheets, or a
        base64-encoded `data:<mime>;base64,...` URI derived from `raw_bytes`.
    """
    mime = "image/gif" if filename.lower().endswith(".gif") else (content_type or "image/png")
    if meta.get("cropped") or meta.get("large_sheet_tiled"):
        return previews["original"]
    return f"data:{mime};base64," + base64.b64encode(raw_bytes).decode("ascii")


def validate_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    """Extract topology, run ERC checks, and regenerate LTspice/SPICE exports for a schematic.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `schematic` (`SchematicModel`) containing components, wires, and sheet metadata.
    Outputs: Dictionary with serialized `erc` report plus freshly generated `asc`,
        `asy_files`, and `cir` export payloads.
    """
    topo = extract_topology(schematic)
    erc = run_erc(schematic, topo)
    return {
        "erc": erc.model_dump(),
        "asc": export_ltspice_asc(schematic),
        "asy_files": export_ltspice_asy_files(schematic),
        "cir": generate_spice_netlist(schematic, topo),
    }


def autofix_schematic(schematic: SchematicModel) -> Dict[str, Any]:
    """Apply automatic ERC repairs to a schematic and re-run validation and exports.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `schematic` (`SchematicModel`) to repair and re-validate.
    Outputs: Dictionary containing the `changes` list, repaired `schematic` dict,
        recomputed `erc` report, and regenerated `asc`, `asy_files`, and `cir` exports.
    """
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
    """Execute SPICE simulation for a request and normalize the result to a dictionary.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `req` (`SimulationRequest`) specifying schematic and analysis parameters, plus
        optional `run_simulation_fn` callable override.
    Outputs: Plain dictionary serialized via `model_dump()` (or `dict(res)`) containing
        simulation waveforms, operating-point results, and diagnostics.
    """
    fn = run_simulation_fn or get_run_simulation_fn()
    res = fn(req)
    return res.model_dump() if hasattr(res, "model_dump") else dict(res)


def export_asc(req: ExportRequest) -> str:
    """Export a schematic request payload to LTspice `.asc` ASCII format.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `req` (`ExportRequest`) providing `schematic`, optional `sim_directive`,
        and `include_models` flag.
    Outputs: LTspice `.asc` schematic text string.
    """
    return export_ltspice_asc(
        req.schematic,
        sim_directive=req.sim_directive,
        include_models=req.include_models,
    )


def export_asy(req: ExportRequest) -> Dict[str, Any]:
    """Export custom LTspice `.asy` symbol files required by a schematic.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `req` (`ExportRequest`) containing the target `SchematicModel`.
    Outputs: Dictionary `{"asy_files": ...}` mapping `.asy` filenames to symbol text.
    """
    return {"asy_files": export_ltspice_asy_files(req.schematic)}


def export_cir(req: ExportRequest) -> str:
    """Generate a SPICE `.cir` netlist string from an export request.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `req` (`ExportRequest`) containing `schematic` and optional `sim_directive`.
    Outputs: SPICE `.cir` netlist text string including any requested analysis directive.
    """
    directives = [req.sim_directive] if req.sim_directive else None
    return generate_spice_netlist(req.schematic, analysis_directives=directives)


def import_asc(req: ImportAscRequest) -> Dict[str, Any]:
    """Parse LTspice `.asc` text into a schematic model with ERC and normalized exports.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `req` (`ImportAscRequest`) carrying raw `asc_text` and schematic `title`.
    Outputs: Dictionary containing serialized `schematic`, `erc` report, re-exported
        `asc` text, and generated SPICE `cir` netlist.
    """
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
    """Serialize the vintage symbol catalog and SPICE device models for API clients.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: None.
    Outputs: Dictionary with `"symbols"` (per-symbol metadata, bbox, and pin offsets)
        and `"models"` (`VINTAGE_MODELS` dictionary).
    """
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
    """List metadata for all built-in vintage sample circuits.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: None.
    Outputs: Dictionary `{"samples": [...]}` listing each sample's `id`, `name`, `era`,
        `description`, `recommended_probes`, and `tran_stop_ms`.
    """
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
    """Render a built-in sample circuit as vintage schematic GIF bytes.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless service facade).
    Inputs: `sample_id` string key in `SAMPLE_CIRCUITS`.
    Outputs: Encoded GIF image bytes for the sample schematic; raises `KeyError` when
        `sample_id` is not found.
    """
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
