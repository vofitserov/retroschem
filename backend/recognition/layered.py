"""Direct 5-stage layered decomposition helper for preprocessed `(gray, binary)` inputs.

Provides `LayeredDecomposition` and `run_layered_decomposition` on top of the canonical
`backend.recognition.stages.*` modules without requiring raw encoded image bytes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.common.scale import (
    context_stroke_width,
    ensure_scale,
    median_text_height,
    update_scale,
)
from backend.models import ComponentModel, NetLabelModel, TextNoteModel
from backend.recognition.report import (
    build_layered_decomposition_meta,
    populate_diagnostic_vector_graph,
)
from backend.recognition.stages import (
    s2_ocr,
    s3_components,
    s4_outlines,
    s6_layout,
    s7_values,
)
from backend.recognition.stages.s2_ocr import TextLayer
from backend.recognition.stages.s3_components import ComponentsLayer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import LineLayer
from backend.vector_decomp.wire_repair import estimate_wire_stroke_width


@dataclass
class LayeredDecomposition:
    """Full 5-stage layered decomposition bundle (Layers 1-4 + Stage 5 Labeling)."""

    background: BackgroundLayer
    text: TextLayer
    components: ComponentsLayer
    lines: Optional[LineLayer]
    labeled_components: List[ComponentModel]
    labels: List[NetLabelModel]
    notes: List[TextNoteModel]
    labeling_stats: Dict[str, Any] = field(default_factory=dict)

    def to_meta_dict(self) -> Dict[str, Any]:
        return build_layered_decomposition_meta(self)


def run_layered_decomposition(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    enable_ocr: bool = True,
    use_vision_model: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 22,
    resize_scale: float = 1.0,
    grid_scale_mult: float = 1.0,
    skip_layer4: bool = False,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> LayeredDecomposition:
    """Execute the staged layered decomposition pipeline in order on preprocessed inputs."""
    with ensure_scale():
        update_scale(stroke_w=context_stroke_width(binary))

        bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
        sw = estimate_wire_stroke_width(bin_u8)
        text_layer = s2_ocr.extract_text_layer(
            gray,
            bin_u8,
            bgr=bgr,
            stroke_w=sw,
            enable_ocr=enable_ocr,
            is_dense_sheet=is_dense_sheet,
            min_wire_length=min_wire_length,
        )
        update_scale(text_h=median_text_height(text_layer.tokens))

        bg_layer = BackgroundLayer(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr, stroke_width=sw)
        comp_layer = s3_components.extract_components_layer(
            bg_layer,
            text_layer,
            is_dense_sheet=is_dense_sheet,
            use_vision_model=use_vision_model,
            enable_local_ocr=enable_ocr,
            is_tiled_crop=is_tiled_crop,
            seam_edges=seam_edges,
        )

        if skip_layer4:
            return LayeredDecomposition(
                background=bg_layer,
                text=text_layer,
                components=comp_layer,
                lines=None,
                labeled_components=[],
                labels=[],
                notes=[],
                labeling_stats={},
            )

        pre_annotated_counts: Optional[Tuple[int, int]] = None
        if enable_ocr and comp_layer.elements:
            ordered_for_ocr = sorted(
                [el for el in comp_layer.elements if el.comp_type != "ext_port"],
                key=lambda e: (int(e.cy // 40), int(e.cx)),
            )
            pre_annotated_counts = s3_components.reconcile_pre_wire_ocr_types(
                bg_layer,
                text_layer,
                comp_layer,
                ordered_for_ocr,
                is_dense_sheet=is_dense_sheet,
            )

        line_layer = s6_layout.extract_line_layer(
            bg_layer,
            text_layer,
            comp_layer,
            resize_scale=resize_scale,
            grid_scale_mult=grid_scale_mult,
        )
        populate_diagnostic_vector_graph(
            comp_layer.vector_graph,
            line_layer.trace_result,
            list(comp_layer.elements) + list(comp_layer.grounds),
        )

        labeled_components, labels, notes, labeling_stats = s7_values.label_circuit_from_layers(
            bg_layer,
            text_layer,
            comp_layer,
            line_layer,
            enable_ocr=enable_ocr,
            is_dense_sheet=is_dense_sheet,
            _pre_annotated_counts=pre_annotated_counts,
        )

        return LayeredDecomposition(
            background=bg_layer,
            text=text_layer,
            components=comp_layer,
            lines=line_layer,
            labeled_components=labeled_components,
            labels=labels,
            notes=notes,
            labeling_stats=labeling_stats,
        )


__all__ = [
    "LayeredDecomposition",
    "run_layered_decomposition",
]
