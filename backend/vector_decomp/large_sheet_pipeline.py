"""
Strategies 3 & 4: Native-Resolution Large-Schematic Pipeline — Tile-Local
Crossing-Aware Wire Tracing + Boundary-Portal Global Net Stitching + Spatial
Subcircuit Module Clustering & Crisp Scalable Diagnostic Previews.

Triggered automatically by `cv_pipeline.py` when `max(h, w) > 2200` and
`opts.use_vision_model` is enabled, keeping small/medium images (<= 2200px)
100% untouched.

Stages:
  Step A : Auto-scaled overlapping tiled YOLOv11n-pose detection at FULL native
           resolution (`vision_model.tiler.detect_large_schematic_tiled`) plus
           non-circuit title/legend block exclusion (`detect_non_circuit_blocks`).
  Step B : Detect-first local OCR around detected circuit elements
           (`ocr_annotator.extract_local_ocr_for_elements`) and spatially
           partitioned O(N) annotation (`annotate_large_sheet_elements`).
  Step C : Parallel tile-local binarization, halftone stipple cleanup, safe
           symbol-preserving OCR text masking, crossing-aware `trace_pin_connectivity`
           on active + inter-module corridor tiles, boundary-portal extraction,
           and O(N) Union-Find Global Net Stitching (shared overlapping pins +
           orientation-matched boundary portals + overlap-band collinear wires +
           unambiguous global ground/rail flags).
  Step D : Spatially-indexed O(N) LTspice 16-unit grid projection
           (`graph_tracer.project_trace_to_schematic_grid`), DBSCAN/cKDTree
           subcircuit module discovery (`meta["detected_modules"]`), tiling stats
           (`meta["tiling_stats"]`), and crisp <= 2400px diagnostic previews.
"""

from __future__ import annotations

from .large_sheet.common import (
    BoundaryPortal,
    StitchedGlobalTrace,
    TileTraceOutput,
    _UnionFind,
    _bbox_metrics,
    _build_comp_body_grid,
    _encode_png_b64,
    _is_large_sheet_global_rail,
    _point_in_any_comp_body,
    _shift_element_local,
    _shift_token_local,
)
from .large_sheet.detections import (
    _filter_ocr_text_ghosts_spatial,
    _reconcile_polcap_diode_spatial,
    _vision_result_to_global_elements,
)
from .large_sheet.extract import extract_large_schematic
from .large_sheet.modules import cluster_detected_modules
from .large_sheet.previews import _build_compact_vector_svg, _build_large_sheet_previews
from .large_sheet.project_stage import _merge_element_annotations, _place_component_for_center
from .large_sheet.stitching import stitch_tile_traces
from .large_sheet.tile_trace import (
    _binarize_tile_fast,
    _build_fast_tile_vg,
    _globalize_tile_trace,
    _mask_local_ocr_boxes,
    _remove_halftone_stipple_tile,
    extract_boundary_portals,
    trace_tile_local,
)

__all__ = [
    "BoundaryPortal",
    "cluster_detected_modules",
    "extract_boundary_portals",
    "extract_large_schematic",
    "stitch_tile_traces",
    "StitchedGlobalTrace",
    "TileTraceOutput",
    "trace_tile_local",
    "_bbox_metrics",
    "_binarize_tile_fast",
    "_build_comp_body_grid",
    "_build_compact_vector_svg",
    "_build_fast_tile_vg",
    "_build_large_sheet_previews",
    "_encode_png_b64",
    "_filter_ocr_text_ghosts_spatial",
    "_globalize_tile_trace",
    "_is_large_sheet_global_rail",
    "_mask_local_ocr_boxes",
    "_merge_element_annotations",
    "_place_component_for_center",
    "_point_in_any_comp_body",
    "_reconcile_polcap_diode_spatial",
    "_remove_halftone_stipple_tile",
    "_shift_element_local",
    "_shift_token_local",
    "_UnionFind",
    "_vision_result_to_global_elements",
]
