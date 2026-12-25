"""Pydantic request DTOs and typed service bundles for the thin HTTP/Python API.

Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from ..models import SchematicModel


class ExportRequest(BaseModel):
    """Pydantic request schema for LTspice `.asc`/`.asy` and SPICE `.cir` export endpoints.

    Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
    """

    schematic: SchematicModel
    sim_directive: Optional[str] = None
    include_models: bool = True


class ImportAscRequest(BaseModel):
    """Pydantic request schema for importing an LTspice `.asc` schematic text payload.

    Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
    """

    asc_text: str
    title: str = "Imported LTspice Schematic"


class CheckoutCreateRequest(BaseModel):
    """Pydantic request schema for creating a Storefront checkout session.

    Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
    """

    buyer_email: Optional[str] = None


class CheckoutConfirmRequest(BaseModel):
    """Pydantic request schema for confirming a demo Storefront checkout order.

    Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
    """

    order_id: Optional[str] = None
    buyer_email: Optional[str] = None


@dataclass(frozen=True)
class ConversionBundle:
    """Immutable bundle of recognition, topology, ERC, preview, vector, and export artifacts.

    Algorithm stage: Web API Layer / Storefront & Workbench (request schemas and conversion bundle).
    """

    recognition: Any
    schematic: SchematicModel
    topology: Any
    erc: Any
    meta: Dict[str, Any]
    ocr_tokens: List[Dict[str, Any]]
    previews: Dict[str, str]
    vector_summary: Dict[str, Any]
    vector_svg: str
    asc: str = ""
    asy_files: Dict[str, str] = field(default_factory=dict)
    cir: str = ""


__all__ = [
    "CheckoutConfirmRequest",
    "CheckoutCreateRequest",
    "ConversionBundle",
    "ExportRequest",
    "ImportAscRequest",
]
