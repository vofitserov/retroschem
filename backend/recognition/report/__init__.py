"""Stage 8 — Pure read-only recognition reporting package.

Consolidates preview rendering, UI layers catalog construction, unified recognition
metadata assembly (via typed ``RecognitionMetaInputs`` and ``TilingStatsInputs``),
and ``SchematicModel`` / module assembly with zero algorithm logic.
"""

from . import modules, overlay_draw, vectorizer
from .catalog import (
    PIPELINE_ORDER,
    TiledStageSummaryInputs,
    build_background_items,
    build_layered_decomposition_meta,
    build_layers_catalog,
    build_layers_meta,
    build_tiled_layers_meta,
    classify_token_category,
    net_sort_key,
)
from .meta import (
    OMITTED_DEAD_TILING_PLACEHOLDERS,
    PRESERVED_ZERO_TILING_FIELDS,
    RecognitionMetaInputs,
    TilingStatsInputs,
    build_quality_warning,
    build_recognition_meta,
    build_tiling_stats,
    build_vector_summary,
    serialize_external_ports,
    serialize_ocr_tokens,
)
from .modules import cluster_detected_modules
from .previews import (
    build_compact_vector_svg,
    build_diagnostic_previews,
    build_sheet_previews,
    encode_png_b64,
    populate_diagnostic_vector_graph,
    render_layer_previews,
)
from .schematic import (
    build_detected_modules,
    build_schematic_model,
    format_schematic_title,
)
from .vectorizer import render_vector_preview

__all__ = [
    # modules & vectorizer
    "modules",
    "cluster_detected_modules",
    "vectorizer",
    "render_vector_preview",
    # overlay_draw
    "overlay_draw",
    # previews
    "encode_png_b64",
    "render_layer_previews",
    "build_diagnostic_previews",
    "build_sheet_previews",
    "build_compact_vector_svg",
    "populate_diagnostic_vector_graph",
    # catalog
    "PIPELINE_ORDER",
    "TiledStageSummaryInputs",
    "net_sort_key",
    "classify_token_category",
    "build_background_items",
    "build_layers_catalog",
    "build_layers_meta",
    "build_layered_decomposition_meta",
    "build_tiled_layers_meta",
    # meta
    "OMITTED_DEAD_TILING_PLACEHOLDERS",
    "PRESERVED_ZERO_TILING_FIELDS",
    "RecognitionMetaInputs",
    "TilingStatsInputs",
    "build_quality_warning",
    "build_tiling_stats",
    "build_vector_summary",
    "serialize_external_ports",
    "serialize_ocr_tokens",
    "build_recognition_meta",
    # schematic
    "format_schematic_title",
    "build_detected_modules",
    "build_schematic_model",
]
