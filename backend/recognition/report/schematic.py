"""Pure read-only `SchematicModel` assembly and detected-module clustering wrapper.

Stage: Stage 8 (Reporting/Previews — Schematic Model Assembly).
Extracted from `cv_pipeline.py` and `tiled_layered.py`.
Zero imports from `cv_pipeline`, `layers`, `tiled_layered`, or `stages`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from backend.recognition.core.types import Element
from .modules import cluster_detected_modules
from backend.vintage_library import snap_to_grid

_DEFAULT_GRID_OFFSET = 48.0


def format_schematic_title(filename: str, default: str = "Vintage Circuit Diagram") -> str:
    """Derive a clean human-readable schematic title from an uploaded filename.

    Stage: Stage 8 (Reporting/Previews — Schematic Model Assembly).
    Inputs: Uploaded `filename` string and `default` fallback title.
    Outputs: Extension-stripped, title-cased display name (or `default` if blank).
    """
    clean = re.sub(r"\.[^.]+$", "", filename or "").replace("_", " ").replace("-", " ").strip().title()
    return clean or default


def build_detected_modules(
    comps: Sequence[Any],
    img_w: int,
    img_h: int,
    est_sym_px: float,
) -> List[Dict[str, Any]]:
    """Adapt routed `ComponentModel` or `Element` records and cluster them into named subcircuit modules.

    Stage: Stage 8 (Reporting/Previews — Subcircuit Module Clustering).
    Inputs: `comps` (`Element` or `ComponentModel` sequence), image `(img_w, img_h)` matching bbox coords, and `est_sym_px`.
    Outputs: List of normalized module summary dicts from `cluster_detected_modules`.
    """
    els: List[Element] = []
    for c in comps:
        if isinstance(c, Element):
            if c.comp_type == "ext_port" or not c.bbox or len(c.bbox) != 4:
                continue
            els.append(c)
            continue
        if c.type == "ext_port" or not c.source_bbox or len(c.source_bbox) != 4:
            continue
        bx, by, bw, bh = (int(v) for v in c.source_bbox)
        els.append(
            Element(
                id=c.id,
                comp_type=c.type,
                bbox=(bx, by, bw, bh),
                cx=bx + 0.5 * bw,
                cy=by + 0.5 * bh,
                rotation=c.rotation,
                confidence=float(c.confidence or 0.8),
                refdes=c.refdes or None,
                part_number=c.part_number,
                value=c.value or None,
            )
        )
    return cluster_detected_modules(els, img_w, img_h, estimated_symbol_px=est_sym_px)


def build_schematic_model(
    *,
    filename: str = "vintage_circuit.gif",
    title: Optional[str] = None,
    components: Sequence[ComponentModel],
    wires: Sequence[WireModel],
    junctions: Sequence[JunctionModel],
    labels: Sequence[NetLabelModel],
    notes: Sequence[TextNoteModel] = (),
    canvas_width: int,
    canvas_height: int,
    grid_scale: float,
    resize_scale: float = 1.0,
    offset_x: float = _DEFAULT_GRID_OFFSET,
    offset_y: float = _DEFAULT_GRID_OFFSET,
    orig_width: Optional[int] = None,
    orig_height: Optional[int] = None,
    min_sheet_width: int = 880,
    min_sheet_height: int = 680,
    margin: float = 80.0,
) -> SchematicModel:
    """Assemble a grid-snapped `SchematicModel` from routed components, wires, junctions, labels, and notes.

    Stage: Stage 8 (Reporting/Previews — Schematic Model Assembly).
    Inputs:
        filename, title: Source filename and optional explicit title override.
        components, wires, junctions, labels, notes: Stage 6/7 `schematic_grid` models.
        canvas_width, canvas_height, grid_scale, resize_scale, offset_x, offset_y, orig_width, orig_height, min_sheet_width, min_sheet_height, margin: Coordinate-transform and sheet-bound parameters.
    Outputs:
        Populated `SchematicModel` with 16u-snapped sheet bounds and `image_transform` metadata.
    """
    sheet_w = max(int(min_sheet_width), snap_to_grid(canvas_width * grid_scale + offset_x * 2 + margin))
    sheet_h = max(int(min_sheet_height), snap_to_grid(canvas_height * grid_scale + offset_y * 2 + margin))
    resolved_title = title if (title is not None and title.strip()) else format_schematic_title(filename)
    img_w = canvas_width if orig_width is None else orig_width
    img_h = canvas_height if orig_height is None else orig_height
    return SchematicModel(
        title=resolved_title,
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        components=list(components),
        wires=list(wires),
        junctions=list(junctions),
        labels=list(labels),
        notes=list(notes),
        image_transform={
            "scale": round(float(grid_scale) * float(resize_scale), 4),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "img_width": img_w,
            "img_height": img_h,
        },
    )
