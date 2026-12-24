"""Backward-compatible facade for the 5-stage layered decomposition pipeline.

All stage implementations now live in `backend.recognition.stages.*` and all read-only
catalog / preview renderers live in `backend.recognition.report.*`. This module preserves
100% backward-compatible imports, signatures, and test monkeypatch hooks for direct
callers (`run_layered_decomposition`, `extract_text_layer`, `extract_components_layer`,
`extract_line_layer`, `label_circuit_from_layers`, `build_layers_catalog`,
`render_layer_previews`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.common.geometry import encode_png_b64 as _encode_png_b64
from backend.common.scale import (
    context_stroke_width,
    ensure_scale,
    median_text_height,
    update_scale,
)
from backend.models import ComponentModel, NetLabelModel, TextNoteModel
from backend.ocr.extract import extract_ocr_tokens
from backend.recognition.report import (
    build_layered_decomposition_meta,
    build_layers_catalog,
    net_sort_key as _net_sort_key,
    populate_diagnostic_vector_graph as _populate_diagnostic_vector_graph,
    render_layer_previews,
)
from backend.recognition.stages import (
    s2_ocr as _s2_ocr,
    s3_components as _s3_components,
    s4_outlines as _s4_outlines,
    s5_wires as _s5_wires,
    s6_layout as _s6_layout,
    s7_values as _s7_values,
)
from backend.recognition.stages.s2_ocr import (
    TextLayer,
    _build_thin_masks,
    _measure_h_arm,
    _measure_v_arm,
    _paint_erased_pixels_on_gray_and_bgr,
    _refresh_thin_masks_patch,
    heal_wire_intersections_across_mask,
)
from backend.recognition.stages.s3_components import (
    ComponentsLayer,
    JunctionPoint,
    ocr_oversized_ic_tokens,
    reconcile_pre_wire_ocr_types as _annotate_component_elements_with_ocr,
)
from backend.recognition.stages.s4_outlines import (
    BackgroundLayer,
    _protect_crossing_wires_and_heal_outlines,
    build_post_component_exclude_mask,
    extract_tile_outlines as _apply_post_component_outline_refinement,
    refine_dotted_outlines_post_components,
)
from backend.recognition.stages.s5_wires import (
    apply_magnetic_grouping_and_sync_taps,
    build_cached_neural_cost_field,
    build_rail_and_port_flags as _build_rail_and_port_flags,
    prune_disconnected_ext_ports,
)
from backend.recognition.stages.s6_layout import (
    LineLayer,
    _merge_element_annotations,
    _place_component_for_center,
    build_line_layer_components,
)
from backend.recognition.stages.s7_values import (
    _append_wire_bridges,
    _point_touches_any_wire,
    _trim_collinear_wire_tip,
    _update_component_type_preserving_pins,
    label_circuit_from_layers,
)
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_repair import estimate_wire_stroke_width

_log = logging.getLogger(__name__)

try:
    from backend.vision_model.detector import get_detector as _get_vision_detector
except Exception:  # pragma: no cover - optional vision model package
    _get_vision_detector = None  # type: ignore[assignment]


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


def _strip_red_annotation_ink(no_text_binary: np.ndarray, bg_layer: Any) -> np.ndarray:
    """Legacy wrapper delegating chromatic annotation ink stripping to `s5_wires`."""
    return _s5_wires.strip_red_annotation_ink(
        no_text_binary,
        bg_layer.orig_bgr,
        bg_layer.stroke_width,
    )


def _build_layer4_rail_and_port_flags(
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
) -> List[Dict[str, Any]]:
    """Legacy wrapper delegating rail/port flag assembly to `s5_wires`."""
    return _build_rail_and_port_flags(text_layer.tokens, comp_layer.external_ports)


def extract_text_layer(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
    enable_ocr: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
) -> TextLayer:
    """Stage 2 legacy entrypoint delegating to `backend.recognition.stages.s2_ocr`."""
    return _s2_ocr.extract_text_layer(
        gray,
        binary,
        bgr=bgr,
        stroke_w=stroke_w,
        enable_ocr=enable_ocr,
        is_dense_sheet=is_dense_sheet,
        min_wire_length=min_wire_length,
        extract_ocr_tokens_fn=extract_ocr_tokens,
        heal_wire_fn=heal_wire_intersections_across_mask,
    )


def extract_components_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    *,
    is_dense_sheet: bool = False,
    use_vision_model: bool = True,
    enable_local_ocr: bool = True,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
    **_deprecated_kwargs: Any,
) -> ComponentsLayer:
    """Stage 3 legacy entrypoint delegating to `backend.recognition.stages.s3_components`."""
    return _s3_components.extract_components_layer(
        bg_layer,
        text_layer,
        is_dense_sheet=is_dense_sheet,
        use_vision_model=use_vision_model,
        enable_local_ocr=enable_local_ocr,
        is_tiled_crop=is_tiled_crop,
        seam_edges=seam_edges,
        get_detector_fn=_get_vision_detector,
        log=_log,
        **_deprecated_kwargs,
    )


def extract_line_layer(
    bg_layer: BackgroundLayer,
    text_layer: TextLayer,
    comp_layer: ComponentsLayer,
    *,
    resize_scale: float = 1.0,
    grid_scale_mult: float = 1.0,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    grid_phase_offset: Tuple[float, float] = (0.0, 0.0),
) -> LineLayer:
    """Stages 5-6 legacy entrypoint delegating to `backend.recognition.stages.s6_layout`."""
    return _s6_layout.extract_line_layer(
        bg_layer,
        text_layer,
        comp_layer,
        resize_scale=resize_scale,
        grid_scale_mult=grid_scale_mult,
        seam_margins_px=seam_margins_px,
        grid_phase_offset=grid_phase_offset,
    )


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
    """Execute the 5-stage layered decomposition pipeline strictly in order."""
    with ensure_scale():
        return _run_layered_decomposition(
            gray,
            binary,
            bgr=bgr,
            enable_ocr=enable_ocr,
            use_vision_model=use_vision_model,
            is_dense_sheet=is_dense_sheet,
            min_wire_length=min_wire_length,
            resize_scale=resize_scale,
            grid_scale_mult=grid_scale_mult,
            skip_layer4=skip_layer4,
            is_tiled_crop=is_tiled_crop,
            seam_edges=seam_edges,
        )


def _run_layered_decomposition(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray],
    enable_ocr: bool,
    use_vision_model: bool,
    is_dense_sheet: bool,
    min_wire_length: int,
    resize_scale: float,
    grid_scale_mult: float,
    skip_layer4: bool = False,
    is_tiled_crop: bool = False,
    seam_edges: Optional[Tuple[bool, bool, bool, bool]] = None,
) -> LayeredDecomposition:
    update_scale(stroke_w=context_stroke_width(binary))

    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    sw = estimate_wire_stroke_width(bin_u8)
    text_layer = extract_text_layer(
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
    comp_layer = extract_components_layer(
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
        pre_annotated_counts = _annotate_component_elements_with_ocr(
            bg_layer,
            text_layer,
            comp_layer,
            ordered_for_ocr,
            is_dense_sheet=is_dense_sheet,
        )

    line_layer = extract_line_layer(
        bg_layer,
        text_layer,
        comp_layer,
        resize_scale=resize_scale,
        grid_scale_mult=grid_scale_mult,
    )
    _populate_diagnostic_vector_graph(
        comp_layer.vector_graph,
        line_layer.trace_result,
        list(comp_layer.elements) + list(comp_layer.grounds),
    )

    labeled_components, labels, notes, labeling_stats = label_circuit_from_layers(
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
    "AnnotatedTextToken",
    "BackgroundLayer",
    "ComponentsLayer",
    "DetectedElement",
    "JunctionPoint",
    "LayeredDecomposition",
    "LineLayer",
    "TextLayer",
    "VectorGraph",
    "_annotate_component_elements_with_ocr",
    "_append_wire_bridges",
    "_apply_post_component_outline_refinement",
    "_build_layer4_rail_and_port_flags",
    "_build_thin_masks",
    "_encode_png_b64",
    "_get_vision_detector",
    "_measure_h_arm",
    "_measure_v_arm",
    "_merge_element_annotations",
    "_net_sort_key",
    "_paint_erased_pixels_on_gray_and_bgr",
    "_place_component_for_center",
    "_point_touches_any_wire",
    "_populate_diagnostic_vector_graph",
    "_protect_crossing_wires_and_heal_outlines",
    "_refresh_thin_masks_patch",
    "_strip_red_annotation_ink",
    "_trim_collinear_wire_tip",
    "_update_component_type_preserving_pins",
    "apply_magnetic_grouping_and_sync_taps",
    "build_cached_neural_cost_field",
    "build_layers_catalog",
    "build_line_layer_components",
    "build_post_component_exclude_mask",
    "extract_components_layer",
    "extract_line_layer",
    "extract_ocr_tokens",
    "extract_text_layer",
    "heal_wire_intersections_across_mask",
    "label_circuit_from_layers",
    "ocr_oversized_ic_tokens",
    "prune_disconnected_ext_ports",
    "refine_dotted_outlines_post_components",
    "render_layer_previews",
    "run_layered_decomposition",
]
