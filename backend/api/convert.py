"""Stateless image-to-schematic conversion leaf module.

Algorithm stage: Web API Layer / Storefront & Workbench (stateless image conversion).

Kept strictly independent of `backend.api.state` and `backend.training_browser` so
`backend.training_browser.images` can invoke `convert_image()` lazily without
creating any circular dependency across `backend/`. Heavy CV/ML/OCR modules
(`backend.recognition.pipeline`) are imported strictly lazily inside
`_resolve_recognize_fn()`.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Optional

from ..erc_validator import run_erc
from ..ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
from ..models import CVOptions, SchematicModel
from ..netlist import extract_topology, generate_spice_netlist
from .schemas import ConversionBundle


def _resolve_recognize_fn() -> Callable[..., Any]:
    """Resolve the active schematic recognition callable with lazy pipeline import.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless image conversion).
    Inputs: None.
    Outputs: Callable `recognize` function from `backend.main` if loaded and defined there,
        otherwise lazily imported from `backend.recognition.pipeline`.
    """
    main_mod = sys.modules.get("backend.main")
    if main_mod is not None and "recognize" in vars(main_mod):
        return main_mod.recognize
    from ..recognition.pipeline import recognize

    return recognize


def convert_image(
    image_bytes: bytes,
    *,
    filename: str,
    options: Optional[CVOptions] = None,
    include_exports: bool = True,
    recognize_fn: Optional[Callable[..., Any]] = None,
) -> ConversionBundle:
    """Run the canonical image-to-schematic recognition, ERC, and export pipeline.

    Algorithm stage: Web API Layer / Storefront & Workbench (stateless image conversion).
    Inputs: Raw `image_bytes`, source `filename`, optional `options` (`CVOptions`),
        `include_exports` flag controlling `.asc`/`.asy`/`.cir` generation, and optional
        `recognize_fn` override callable.
    Outputs: Frozen `ConversionBundle` containing the recognition result, `SchematicModel`,
        extracted topology, ERC report, metadata, OCR tokens, previews, vector artifacts,
        and optional LTspice/SPICE export strings.
    """
    fn = recognize_fn or _resolve_recognize_fn()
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


__all__ = [
    "ConversionBundle",
    "convert_image",
]
