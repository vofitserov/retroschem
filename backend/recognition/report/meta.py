"""Pure read-only recognition metadata, tiling stats, OCR token, and vector summary builders.

Unifies single-tile (`cv_pipeline.py`) and multi-tile (`tiled_layered.py`) `meta` assembly
while preserving 100% API/UI/test schema compatibility and adding optional observability slots
(`config`, `degraded`, `stage_timings_s`).

Placeholder-field audit (`git grep` across `backend/`, `frontend/`, `tests/`, `tools/`, `training/`):
  - PRESERVED (explicitly asserted `== 0` in `tests/test_tiled_global.py` and/or
    `tests/test_large_schematic.py` as global-tracing zero-seam invariants):
      `cut_ends`, `cut_pairs_joined`, `raw_unpaired_cut_ends`,
      `unpaired_cut_ends`, `jog_wires`, `healed_tips`.
  - OMITTED (proven 100% unused dead legacy seam-stitching placeholders):
      `portal_stitches`, `seam_keep`, `raw_unpaired_cut_pct`,
      `near_joined_cut_ends`, `unpaired_cut_pct`, `jogs_straightened`, `pruned_wires`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from backend.models import ComponentModel
from backend.recognition.core.vector_graph import VectorGraph

from .catalog import classify_token_category

# Zero-seam invariant fields asserted by tests (`test_tiled_global.py`, `test_large_schematic.py`).
PRESERVED_ZERO_TILING_FIELDS: Tuple[str, ...] = (
    "cut_ends",
    "cut_pairs_joined",
    "raw_unpaired_cut_ends",
    "unpaired_cut_ends",
    "jog_wires",
    "healed_tips",
)

# Dead seam-stitching placeholders verified unused across the entire repository by `git grep`.
OMITTED_DEAD_TILING_PLACEHOLDERS: Tuple[str, ...] = (
    "portal_stitches",
    "seam_keep",
    "raw_unpaired_cut_pct",
    "near_joined_cut_ends",
    "unpaired_cut_pct",
    "jogs_straightened",
    "pruned_wires",
)


@dataclass(frozen=True)
class TilingStatsInputs:
    """Typed parameter bundle for assembling multi-tile ``meta['tiling_stats']`` telemetry.

    Algorithm stage: Stage 8 (Reporting, Previews, ERC, Simulation & LTspice Export).
    Inputs: Native sheet geometry, tile-grid counts, scale factors, per-stage timings, and tile logs.
    Outputs: Immutable dataclass consumed by :func:`build_tiling_stats`.
    """

    native_width: int
    native_height: int
    tile_size: int
    overlap: float
    estimated_symbol_px: float
    rows: int
    cols: int
    total_tiles: int
    active_tiles: int
    skipped_tiles: int
    skipped_ncb_tiles: int
    ic_tiles: int
    traced_tiles: int
    non_circuit_blocks_count: int
    stitched_nets: int
    resize_scale: float
    grid_scale: float
    dense_tile_frac: float
    workers: int
    sheet_ocr_mode: str
    t_plan: float
    t_tiles: float
    t_assemble: float
    t_global_trace: float
    t_global_route: float
    t_post: float
    runtime_total: float
    tile_stats: Sequence[Dict[str, Any]]


@dataclass(frozen=True)
class RecognitionMetaInputs:
    """Typed parameter bundle for assembling unified single-tile and multi-tile ``result['meta']``.

    Algorithm stage: Stage 8 (Reporting, Previews, ERC, Simulation & LTspice Export).
    Inputs: Scan metadata, work-canvas dimensions, detection/tracing counts, optional tiled stats, and observability slots.
    Outputs: Immutable dataclass consumed by :func:`build_recognition_meta`.
    """

    img_meta: Mapping[str, Any]
    work_width: int
    work_height: int
    skew_corrected_deg: float = 0.0
    dense_sheet_mode: bool = False
    wire_segments_detected: int = 0
    junctions_detected: int = 0
    components_detected: int = 0
    ocr_tokens_detected: int = 0
    vector_primitives_detected: int = 0
    vision_model_active: bool = False
    vision_model_name: Optional[str] = None
    vision_detections: int = 0
    vision_junctions: int = 0
    vision_crossings: int = 0
    traced_junctions: int = 0
    traced_crossings: int = 0
    external_ports: Sequence[Any] = ()
    layers: Optional[Dict[str, Any]] = None
    quality_warning: Optional[str] = None
    # Single-tile wire/outline telemetry (included when provided)
    wire_repair_stats: Optional[Mapping[str, Any]] = None
    dotted_outlines_suppressed: Optional[Mapping[str, Any]] = None
    # Multi-tile full-sheet telemetry (included when `large_sheet_tiled` or provided)
    large_sheet_tiled: bool = False
    tiling_stats: Optional[Dict[str, Any]] = None
    detected_modules: Optional[Sequence[Dict[str, Any]]] = None
    non_circuit_blocks: Optional[Sequence[Sequence[int]]] = None
    # Phase 1 observability slots (included when provided)
    config: Optional[Any] = None
    degraded: Optional[Sequence[Any]] = None
    stage_timings_s: Optional[Mapping[str, float]] = None


def build_quality_warning(
    orig_width: int,
    orig_height: int,
    *,
    is_dense_sheet: bool = False,
    cropped: bool = False,
    resize_scale: float = 1.0,
) -> Optional[str]:
    """Return a user-facing quality advisory for low-DPI crops or uncropped dense sheets.

    Algorithm stage: Stage 8 (Reporting — Quality Telemetry).
    Inputs: Original scan pixel dimensions ``orig_width``/``orig_height`` (``orig_px``), dense-sheet/crop flags, and ``resize_scale``.
    Outputs: Human-readable warning string or ``None`` when scan resolution is adequate.
    """
    if is_dense_sheet and not cropped:
        return (
            f"Dense multi-stage service manual detected ({orig_width}x{orig_height}). "
            "Small resistor values (<6px tall) are below OCR resolution — use 'Crop Subcircuit' to isolate an individual stage "
            "(e.g. Phono EQ, Power Amp, or Muting circuit) or upload a higher-DPI (2400px+) scan."
        )
    if cropped and max(orig_width, orig_height) < 260:
        return (
            f"Cropped subcircuit is low-DPI ({orig_width}x{orig_height}px, upscaled {resize_scale:.1f}x). "
            "Verify small RefDes/values against the Ghost GIF underlay."
        )
    return None


def serialize_ocr_tokens(
    ocr_tokens: Sequence[Any],
    *,
    normalize_missing: bool = False,
    classify_category_fn: Callable[[Any], str] = classify_token_category,
) -> List[Dict[str, Any]]:
    """Serialize ``AnnotatedTextToken`` instances into the public API ``ocr_tokens`` list without mutating inputs.

    Algorithm stage: Stage 8 (Reporting — OCR Metadata Serialization).
    Inputs: Sequence of OCR tokens in sheet/work pixels, optional ``normalize_missing`` backfill flag, and category classifier.
    Outputs: List of JSON-ready OCR token dicts with bbox, direction, category, score, and assignment status.
    """
    out: List[Dict[str, Any]] = []
    for t in ocr_tokens:
        direction = t.direction
        angle_deg = t.angle_deg
        category = t.category
        if normalize_missing:
            if direction not in ("H", "V", "V_DOWN"):
                direction = "V" if t.bbox[3] > t.bbox[2] * 1.45 else "H"
            angle_deg = 90.0 if direction == "V" else (270.0 if direction == "V_DOWN" else 0.0)
            if not category:
                category = classify_category_fn(t)
        out.append(
            {
                "text": t.text,
                "kind": t.role,
                "category": category,
                "direction": direction,
                "angle_deg": angle_deg,
                "bbox": list(t.bbox),
                "score": round(float(t.score), 2),
                "used": bool(t.assigned_element_id),
                "comp_hint": t.comp_hint,
            }
        )
    return out


def serialize_external_ports(items: Sequence[Any]) -> List[Dict[str, Any]]:
    """Serialize external ports from ``ExternalPort`` objects, ``ext_port`` ``ComponentModel``s, or dicts.

    Algorithm stage: Stage 8 (Reporting — External Port Serialization).
    Inputs: Homogeneous or mixed sequence of external port records in work/native pixel coordinates.
    Outputs: List of normalized JSON-ready external port dicts (non-``ext_port`` ``ComponentModel``s skipped).
    """
    out: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            out.append(
                {
                    "name": item.get("name", item.get("label_name", "")),
                    "pin_number": item.get("pin_number"),
                    "edge_side": item.get("edge_side"),
                    "kind": item.get("kind", "ext_port"),
                    "x": item.get("x"),
                    "y": item.get("y"),
                    "confidence": item.get("confidence"),
                }
            )
        elif isinstance(item, ComponentModel):
            if item.type != "ext_port":
                continue
            ann = item.annotations or {}
            out.append(
                {
                    "name": item.refdes or item.value or ann.get("port_label") or "",
                    "pin_number": ann.get("pin_number"),
                    "edge_side": ann.get("edge_side"),
                    "kind": ann.get("kind", "ext_port"),
                    "x": int(item.source_bbox[0] + item.source_bbox[2] // 2) if item.source_bbox else item.x,
                    "y": int(item.source_bbox[1] + item.source_bbox[3] // 2) if item.source_bbox else item.y,
                    "confidence": item.confidence,
                }
            )
        else:
            out.append(
                {
                    "name": item.label_name,
                    "pin_number": item.pin_number,
                    "edge_side": item.edge_side,
                    "kind": item.kind,
                    "x": item.x,
                    "y": item.y,
                    "confidence": item.confidence,
                }
            )
    return out


def build_tiling_stats(inputs: TilingStatsInputs) -> Dict[str, Any]:
    """Build ``meta['tiling_stats']`` telemetry for global-traced multi-tile runs.

    Algorithm stage: Stage 8 (Reporting — Multi-Tile Telemetry).
    Inputs: Frozen :class:`TilingStatsInputs` bundle with native dimensions, tile counts, timings, and per-tile stats.
    Outputs: Dict containing live tiling telemetry plus the 6 preserved zero-seam invariants, omitting dead legacy placeholders.
    """
    return {
        "native_size": [int(inputs.native_width), int(inputs.native_height)],
        "tile_size": int(inputs.tile_size),
        "overlap": round(float(inputs.overlap), 3),
        "estimated_symbol_px": round(float(inputs.estimated_symbol_px), 1),
        "rows": int(inputs.rows),
        "cols": int(inputs.cols),
        "total_tiles": int(inputs.total_tiles),
        "active_tiles": int(inputs.active_tiles),
        "skipped_tiles": int(inputs.skipped_tiles),
        "skipped_ncb_tiles": int(inputs.skipped_ncb_tiles),
        "ic_tiles": int(inputs.ic_tiles),
        "traced_tiles": int(inputs.traced_tiles),
        "non_circuit_blocks": int(inputs.non_circuit_blocks_count),
        "stitched_nets": int(inputs.stitched_nets),
        "global_wire_tracing": True,
        "resize_scale": inputs.resize_scale,
        "grid_scale": round(float(inputs.grid_scale), 4),
        "dense_tile_frac": round(float(inputs.dense_tile_frac), 3),
        "workers": int(inputs.workers),
        "sheet_ocr_mode": str(inputs.sheet_ocr_mode),
        # Zero-seam global-tracing invariants (asserted by test_tiled_global & test_large_schematic)
        "cut_ends": 0,
        "cut_pairs_joined": 0,
        "raw_unpaired_cut_ends": 0,
        "unpaired_cut_ends": 0,
        "jog_wires": 0,
        "healed_tips": 0,
        "global_trace_s": round(float(inputs.t_global_trace), 2),
        "global_route_s": round(float(inputs.t_global_route), 2),
        "elapsed_ms": round(float(inputs.runtime_total) * 1000.0, 1),
        "runtime_s": {
            "plan": round(float(inputs.t_plan), 1),
            "tiles": round(float(inputs.t_tiles), 1),
            "assemble": round(float(inputs.t_assemble), 1),
            "global_trace": round(float(inputs.t_global_trace), 1),
            "global_route": round(float(inputs.t_global_route), 1),
            "stitch": round(float(inputs.t_assemble + inputs.t_global_trace + inputs.t_global_route), 1),
            "post": round(float(inputs.t_post), 1),
            "total": round(float(inputs.runtime_total), 1),
        },
        "tiles": list(inputs.tile_stats),
    }


def build_vector_summary(
    *,
    vg: Optional[VectorGraph] = None,
    width: int = 0,
    height: int = 0,
    wire_count: int = 0,
    component_count: int = 0,
    junction_count: int = 0,
    avg_stroke_width: float = 2.0,
    is_dense_sheet: bool = False,
    large_sheet_tiled: bool = False,
) -> Dict[str, Any]:
    """Build the API ``vector_summary`` dict from a ``VectorGraph`` (single-tile) or sheet counts (multi-tile).

    Algorithm stage: Stage 8 (Reporting — Vector Summary).
    Inputs: Optional ``VectorGraph`` (preferred when present) or fallback sheet dimensions, primitive counts, and flags.
    Outputs: Dict matching the public API ``vector_summary`` contract.
    """
    if vg is not None:
        return vg.to_summary_dict()
    return {
        "width": int(width),
        "height": int(height),
        "total_segments": int(wire_count),
        "wire_segments": int(wire_count),
        "symbol_segments": 0,
        "polylines": 0,
        "arcs": 0,
        "circles": 0,
        "rects": int(component_count),
        "triangles": 0,
        "junctions": int(junction_count),
        "avg_stroke_width": float(avg_stroke_width),
        "is_dense_sheet": bool(is_dense_sheet),
        "large_sheet_tiled": bool(large_sheet_tiled),
    }


def _serialize_config(config: Any) -> Dict[str, Any]:
    """Convert a pipeline config object, dataclass, or mapping into a plain dict for ``meta['config']``.

    Algorithm stage: Stage 8 (Reporting — Observability Serialization).
    Inputs: ``PipelineConfig`` (exposing ``to_meta_dict()``), dataclass instance, or key-value mapping.
    Outputs: Shallow JSON-serializable dictionary of configuration parameters.
    """
    if hasattr(config, "to_meta_dict") and callable(config.to_meta_dict):
        return dict(config.to_meta_dict())
    if isinstance(config, Mapping):
        return dict(config)
    if is_dataclass(config) and not isinstance(config, type):
        return asdict(config)
    return dict(config)


def _serialize_degraded(degraded: Sequence[Any]) -> List[Dict[str, Any]]:
    """Serialize recorded pipeline degradation events into plain dicts for ``meta['degraded']``.

    Algorithm stage: Stage 8 (Reporting — Observability Serialization).
    Inputs: Sequence of ``DegradationEvent`` dataclasses, mappings, or duck-typed event objects.
    Outputs: List of JSON-serializable degradation event dicts.
    """
    out: List[Dict[str, Any]] = []
    for ev in degraded:
        if isinstance(ev, Mapping):
            out.append(dict(ev))
        elif hasattr(ev, "to_dict") and callable(ev.to_dict):
            out.append(dict(ev.to_dict()))
        elif is_dataclass(ev) and not isinstance(ev, type):
            out.append(asdict(ev))
        else:
            out.append(
                {
                    "stage": getattr(ev, "stage", ""),
                    "reason": getattr(ev, "reason", ""),
                    "exception_type": getattr(ev, "exception_type", None),
                    "message": getattr(ev, "message", ""),
                }
            )
    return out


def build_recognition_meta(inputs: RecognitionMetaInputs) -> Dict[str, Any]:
    """Assemble the unified ``result['meta']`` payload shared by single-tile and multi-tile pipelines.

    Algorithm stage: Stage 8 (Reporting — Unified Metadata Assembly).
    Inputs: Frozen :class:`RecognitionMetaInputs` bundle carrying scan metadata, work dimensions, telemetry counts, layers, and observability fields.
    Outputs: JSON-ready ``meta`` dictionary preserving legacy API/UI keys plus optional observability slots.
    """
    ext_port_list = serialize_external_ports(inputs.external_ports)
    meta: Dict[str, Any] = {
        **dict(inputs.img_meta),
        "work_width": int(inputs.work_width),
        "work_height": int(inputs.work_height),
        "skew_corrected_deg": round(float(inputs.skew_corrected_deg), 2),
        "dense_sheet_mode": bool(inputs.dense_sheet_mode),
    }

    if inputs.large_sheet_tiled:
        meta["large_sheet_tiled"] = True
        meta["unified_tiling"] = True
    if inputs.tiling_stats is not None:
        meta["tiling_stats"] = dict(inputs.tiling_stats)
    if inputs.detected_modules is not None:
        meta["detected_modules"] = list(inputs.detected_modules)
    if inputs.non_circuit_blocks is not None:
        meta["non_circuit_blocks"] = [[int(v) for v in b] for b in inputs.non_circuit_blocks]

    meta.update(
        {
            "wire_segments_detected": int(inputs.wire_segments_detected),
            "junctions_detected": int(inputs.junctions_detected),
            "components_detected": int(inputs.components_detected),
            "ocr_tokens_detected": int(inputs.ocr_tokens_detected),
            "vector_primitives_detected": int(inputs.vector_primitives_detected),
            "vision_model_active": bool(inputs.vision_model_active),
            "vision_model_name": inputs.vision_model_name,
            "vision_detections": int(inputs.vision_detections),
            "vision_junctions": int(inputs.vision_junctions),
            "vision_crossings": int(inputs.vision_crossings),
            "traced_junctions": int(inputs.traced_junctions),
            "traced_crossings": int(inputs.traced_crossings),
            "external_ports_detected": len(ext_port_list),
            "external_ports": ext_port_list,
        }
    )

    if inputs.wire_repair_stats is not None:
        meta["wire_repair_stats"] = dict(inputs.wire_repair_stats)
    if inputs.dotted_outlines_suppressed is not None:
        meta["dotted_outlines_suppressed"] = dict(inputs.dotted_outlines_suppressed)
    if inputs.layers is not None:
        meta["layers"] = inputs.layers
    meta["quality_warning"] = inputs.quality_warning

    if inputs.config is not None:
        meta["config"] = _serialize_config(inputs.config)
    if inputs.degraded is not None:
        meta["degraded"] = _serialize_degraded(inputs.degraded)
    if inputs.stage_timings_s is not None:
        meta["stage_timings_s"] = {str(k): round(float(v), 4) for k, v in inputs.stage_timings_s.items()}

    return meta
