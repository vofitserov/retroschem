"""Thin public API package wrapping RetroSchem backend recognition, validation, export, and simulation.

Algorithm stage: Web API Layer / Storefront & Workbench (public package exports).
"""

from __future__ import annotations

from .convert import convert_image
from .schemas import (
    CheckoutConfirmRequest,
    CheckoutCreateRequest,
    ConversionBundle,
    ExportRequest,
    ImportAscRequest,
)
from .service import (
    autofix_schematic,
    build_underlay_data_url,
    export_asc,
    export_asy,
    export_cir,
    get_symbol_library,
    import_asc,
    list_samples,
    render_sample_gif,
    simulate_circuit,
    validate_schematic,
)

__all__ = [
    "CheckoutConfirmRequest",
    "CheckoutCreateRequest",
    "ConversionBundle",
    "ExportRequest",
    "ImportAscRequest",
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
