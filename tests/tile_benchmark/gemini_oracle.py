"""
Gemini API Ground-Truth Circuit Oracle using the official google-genai Interactions API.

For each cropped schematic tile, calls Gemini with strict JSON Schema structured output
to enumerate:
1. Every analog electronic element on the tile (with type, refdes, value, part_number,
   normalized center location, and whether it is clipped/partial at the tile border).
2. Every electrical net connecting 2+ elements inside the tile (ignoring connections
   that leave the tile boundary).

Results are cached locally under oracle_cache/ so iterative CV improvements can be
validated repeatedly without redundant API calls.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

ElementType = Literal[
    "res",
    "cap",
    "polcap",
    "ind",
    "transformer",
    "antenna",
    "diode",
    "zener",
    "npn",
    "pnp",
    "njf",
    "pjf",
    "nmos",
    "pmos",
    "opamp",
    "opamp2",
    "ic",
    "voltage",
    "current",
    "gnd",
    "switch",
    "other",
]


class OracleElement(BaseModel):
    id: str = Field(description="Unique local identifier in this tile, e.g. E1, E2, ...")
    type: ElementType = Field(description="Standardized analog component type.")
    refdes: Optional[str] = Field(default=None, description="Schematic number if legible, e.g. R1, C4, Q2, IC1, T1.")
    value: Optional[str] = Field(default=None, description="Component value if legible, e.g. 10k, 4.7u, 100n, 10mH.")
    part_number: Optional[str] = Field(
        default=None,
        description="Semiconductor/IC part number if legible, e.g. 2SC945, 2SA726, 2SK30AW, 1S2473, HA1137, TA7136P.",
    )
    cx_norm: float = Field(description="Normalized X center of component in tile [0.0..1.0].")
    cy_norm: float = Field(description="Normalized Y center of component in tile [0.0..1.0].")
    is_partial_on_border: bool = Field(
        default=False,
        description="True ONLY if the element itself is cut off / incomplete at the tile boundary.",
    )
    winding_count: Optional[int] = Field(
        default=None,
        description="For transformers/multi-coil assemblies grouped as one element, number of coils.",
    )


class OracleConnection(BaseModel):
    net_id: str = Field(description="Local net name, e.g. N1, N2, GND, VCC.")
    members: List[str] = Field(
        description="List of element IDs (from elements[].id) directly connected to this electrical node inside the tile. Exclude wires/elements outside the tile."
    )
    pin_details: List[str] = Field(
        default_factory=list,
        description="Optional pin-level annotations, e.g. ['Q1.C', 'R3.2', 'C2.+'].",
    )


class TileGroundTruth(BaseModel):
    tile_summary: str = Field(description="Brief 1-sentence description of the analog stage shown in this tile.")
    elements: List[OracleElement] = Field(description="All electronic components visible in the tile.")
    connections: List[OracleConnection] = Field(
        description="All internal electrical nets connecting 2 or more complete elements inside the tile."
    )


_ORACLE_PROMPT = """You are an expert vintage analog electronics engineer reading a cropped tile from a 1970s stereo receiver schematic (Pioneer SX-550).

Task:
1. Identify EVERY electronic element visible in this tile.
   - Standardize types to: res, cap, polcap, ind, transformer, antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, opamp2, ic, voltage, current, gnd, switch, other.
   - Group multi-coil transformers / coupled IF coils with core bars into ONE single `transformer` element (set `winding_count`).
   - Record `refdes` (schematic number), `value`, and `part_number` (for transistors/FETs/diodes/op-amps/ICs) whenever legible; leave null if illegible.
   - Provide accurate normalized center coordinates `cx_norm` and `cy_norm` in [0.0, 1.0].
   - Mark `is_partial_on_border: true` for any component that is partially cut off by the edge of the tile.
2. Trace all electrical connections (nets) strictly INSIDE this tile.
   - Each connection in `connections` must list `members` (2 or more element IDs from `elements` wired together on the same electrical node).
   - Respect schematic junction rules: two crossing wires ONLY connect if there is a junction dot or T-junction.
   - Ignore wires leaving the tile edge and ignore connections to elements outside the tile.

Return strictly valid JSON matching the schema."""


def _ensure_ssl_certs() -> None:
    """Ensure macOS Python.org installs find certifi CA bundle for httpx2 / google-genai."""
    if not os.environ.get("SSL_CERT_FILE"):
        try:
            import certifi

            os.environ["SSL_CERT_FILE"] = certifi.where()
        except Exception:
            pass


def _build_genai_client(project: Optional[str] = None, location: Optional[str] = None):
    """Create a google-genai Client for either Gemini Developer API or Enterprise/Vertex AI ADC."""
    _ensure_ssl_certs()
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    use_enterprise = (
        bool(project)
        or bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
        or os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").lower() in {"1", "true", "yes"}
    )

    if api_key and not use_enterprise:
        return genai.Client(api_key=api_key)

    gcp_project = project or os.environ.get("GOOGLE_CLOUD_PROJECT")
    gcp_location = location or os.environ.get("GOOGLE_CLOUD_LOCATION") or "global"
    if gcp_project:
        return genai.Client(enterprise=True, project=gcp_project, location=gcp_location)

    raise RuntimeError(
        "No Gemini credentials configured. Set GEMINI_API_KEY, or set GOOGLE_CLOUD_PROJECT "
        "with Application Default Credentials (`gcloud auth application-default login`)."
    )


def extract_ground_truth_with_gemini(
    tile_image_path: Path,
    cache_path: Optional[Path] = None,
    model: str = "gemini-4-neon",
    thinking_level: str = "medium",
    force_refresh: bool = False,
    project: Optional[str] = None,
    location: Optional[str] = None,
) -> TileGroundTruth:
    """Call Gemini Interactions API (with local JSON cache) to extract ground-truth elements & connections."""
    if cache_path and cache_path.exists() and not force_refresh:
        return TileGroundTruth.model_validate_json(cache_path.read_text(encoding="utf-8"))

    raw_bytes = tile_image_path.read_bytes()
    b64_img = base64.b64encode(raw_bytes).decode("ascii")
    ext = tile_image_path.suffix.lower()
    mime = "image/png" if ext == ".png" else ("image/gif" if ext == ".gif" else "image/jpeg")

    client = _build_genai_client(project=project, location=location)
    interaction = client.interactions.create(
        model=model,
        input=[
            {"type": "text", "text": _ORACLE_PROMPT},
            {"type": "image", "data": b64_img, "mime_type": mime},
        ],
        generation_config={"thinking_level": thinking_level},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": TileGroundTruth.model_json_schema(),
        },
        store=False,
    )

    gt = TileGroundTruth.model_validate_json(interaction.output_text)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(gt.model_dump_json(indent=2), encoding="utf-8")
    return gt
