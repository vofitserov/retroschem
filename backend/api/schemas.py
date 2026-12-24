"""Pydantic request DTOs and typed service bundles for the thin HTTP/Python API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from ..models import SchematicModel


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


@dataclass(frozen=True)
class ConversionBundle:
    """Complete output of converting a schematic image through recognition + ERC + optional exports."""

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
