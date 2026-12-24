#!/usr/bin/env python3
"""
Gemini API Layout Evaluator & Structured Schematic QA Pipeline.

Pairs a crisp side-by-side comparison PNG (rendered via `gemini_layout_render.py`) with a
structured text digest of an extracted `SchematicModel`, then calls Gemini (`gemini-4-neon`
via Vertex AI ADC) with a strict JSON response schema to quantify layout quality, run
resumable parallel batches, aggregate error taxonomies, compare iterations, and generate
actionable Markdown QA reports.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import statistics
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from pydantic import BaseModel, Field

from backend.models import ComponentModel, SchematicModel
from backend.netlist import ExtractedTopology, extract_topology
from training.pipeline.gemini_client import (
    build_gemini_client as _shared_build_gemini_client,
    ensure_ssl_certs as _ensure_ssl_certs,
)
from training.pipeline.gemini_layout_render import (  # noqa: F401  (re-exported for backwards compatibility)
    _DARK_THEME,
    _FALLBACK_BBOXES,
    _FALLBACK_PINS,
    _FONT_CACHE,
    _FONT_CACHE_LOCK,
    _LIGHT_THEME,
    _MONO_FONT_CANDIDATES,
    _SANS_FONT_CANDIDATES,
    _VectorCanvas,
    _build_connected_pin_set,
    _coerce_schematic,
    _collect_bottom_ic_pin_points,
    _compute_aligned_world_bounds,
    _draw_component_on_canvas,
    _draw_crystal_component,
    _draw_magnetic_cores_on_canvas,
    _draw_net_label_on_canvas,
    _get_comp_world_bbox_safe,
    _get_comp_world_pins_safe,
    _get_custom_bbox_local,
    _get_dynamic_ic_dims,
    _get_font,
    _is_3pin_crystal,
    _load_original_bgr,
    _rgb_to_bgr,
    render_layout_comparison_png,
    render_schematic_panel,
)
from training.pipeline.prompts.evaluation import LAYOUT_EVAL_PROMPT_TEMPLATE

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL: str = "gemini-4-neon"
DEFAULT_GEMINI_PROJECT: str = "vofitserov-retroschem-test"
DEFAULT_GEMINI_LOCATION: str = "global"
DEFAULT_TIMEOUT_MS: int = 180_000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Strict Structured Output Schemas (Gemini JSON Response Schema)
# ---------------------------------------------------------------------------

ICPinErrorType = Literal[
    "missing_pin",
    "extra_pin",
    "wrong_pin_number",
    "bad_pin_position",
    "shorted_pins",
]

WireRoutingErrorType = Literal[
    "short_circuit",
    "missing_wire",
    "bad_elbow",
    "wire_through_component",
    "dangling_stub",
    "fake_ext_port_on_dot",
]

ActionableFixCategory = Literal["model", "algorithm"]


class MissingComponentError(BaseModel):
    type: str = Field(
        description=(
            "Component type missed in GENERATED LAYOUT: res, varres, cap, polcap, varcap, "
            "ind, ind_tapped, crystal, diode, zener, npn, pnp, njf, pjf, "
            "nmos, pmos, ic, opamp, antenna, voltage, gnd."
        )
    )
    refdes: str = Field(default="", description="Printed RefDes on original scan if visible, else empty string.")
    value: str = Field(default="", description="Printed value or part number if visible, else empty string.")
    region_hint: str = Field(
        default="",
        description="Concise spatial location on the tile (e.g. 'upper-left near Q401 pin 2', 'center-right').",
    )


class WrongComponentError(BaseModel):
    predicted: str = Field(description="Predicted type or false-positive symbol shown in GENERATED LAYOUT.")
    expected: str = Field(description="True component type on ORIGINAL SCAN, or 'none' if false positive.")
    refdes: str = Field(default="", description="RefDes if applicable, else empty string.")
    reason: str = Field(default="", description="Short factual reason (e.g. 'polcap classified as cap', 'crystal misread as cap').")


class ICPinError(BaseModel):
    ic_refdes: str = Field(default="", description="RefDes/part of the IC or op-amp (e.g. 'Q401/RC4558', 'IC701').")
    error_type: ICPinErrorType = Field(
        description="One of: missing_pin, extra_pin, wrong_pin_number, bad_pin_position, shorted_pins."
    )
    details: str = Field(description="Specific pin number(s), side, and observed mismatch vs original scan.")


class WireRoutingError(BaseModel):
    error_type: WireRoutingErrorType = Field(
        description=(
            "One of: short_circuit, missing_wire, bad_elbow, wire_through_component, "
            "dangling_stub, fake_ext_port_on_dot."
        )
    )
    details: str = Field(description="Specific pins, nets, or spatial region where the routing error occurs.")


class LabelError(BaseModel):
    refdes_pred: str = Field(default="", description="RefDes rendered in GENERATED LAYOUT (or empty if missing).")
    refdes_expected: str = Field(default="", description="RefDes visibly printed on ORIGINAL SCAN.")
    value_pred: str = Field(default="", description="Value/part number in GENERATED LAYOUT (or empty).")
    value_expected: str = Field(default="", description="Value/part number visibly printed on ORIGINAL SCAN.")


class ActionableFix(BaseModel):
    category: ActionableFixCategory = Field(
        description="'model' for detector/keypoint/OCR training fixes, or 'algorithm' for tracing/pin/port/OCR postprocessing."
    )
    target: str = Field(
        description="Concrete target class, component, or pipeline stage (e.g. 'crystal', 'ic_pin', 'graph_tracer', 'external_ports', 'ocr_annotator')."
    )
    description: str = Field(description="Concrete, prioritized fix that would improve this tile's layout score.")


class LayoutEvalResult(BaseModel):
    summary: str = Field(
        default="",
        description="Concise 1-2 sentence electrical & visual verdict comparing GENERATED LAYOUT against ORIGINAL SCAN.",
    )
    overall_layout_score: float = Field(ge=0.0, le=100.0, description="Calibrated overall layout fidelity score (0-100).")
    component_accuracy_score: float = Field(ge=0.0, le=100.0, description="Component recall, classification & orientation accuracy (0-100).")
    ic_pin_accuracy_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="IC/op-amp pin count, numbering, side placement & connectivity score (0-100), or null if tile has NO IC/op-amp.",
    )
    wire_routing_score: float = Field(ge=0.0, le=100.0, description="Wire connectivity, junctions, crossings, clean routing & external-port hygiene (0-100).")
    labeling_score: float = Field(ge=0.0, le=100.0, description="RefDes, part number, nominal value & net label accuracy (0-100).")
    missing_components: List[MissingComponentError] = Field(default_factory=list)
    wrong_components: List[WrongComponentError] = Field(default_factory=list)
    ic_pin_errors: List[ICPinError] = Field(default_factory=list)
    wire_routing_errors: List[WireRoutingError] = Field(default_factory=list)
    label_errors: List[LabelError] = Field(default_factory=list)
    top_actionable_fixes: List[ActionableFix] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Structured Text Summary of Extracted Schematic (Paired with PNG for Gemini)
# ---------------------------------------------------------------------------

def _format_component_summary_line(
    c: ComponentModel,
    pin_nets: Dict[str, str],
    uncon_set: Set[str],
) -> str:
    ref = (c.refdes or "").strip() or f"<unlabeled:{c.id}>"
    pn = (c.part_number or "").strip()
    val = (c.value or "").strip()
    val_bits: List[str] = []
    if pn:
        val_bits.append(f"part={pn}")
    if val and val.lower() != pn.lower():
        val_bits.append(f"val={val}")
    val_str = (" " + " ".join(val_bits)) if val_bits else ""

    if c.type in ("ic", "opamp", "opamp2"):
        pin_parts: List[str] = []
        if c.custom_pins:
            for cp in c.custom_pins:
                pname = str(cp.get("name", "?"))
                side = str(cp.get("side") or "?")
                net = pin_nets.get(pname, "UNCON")
                nc_tag = "[NC]" if cp.get("connected") is False else ("[!UNCON]" if pname in uncon_set else "")
                pin_parts.append(f"{pname}({side}):{net}{nc_tag}")
        else:
            for pname, net in pin_nets.items():
                u_tag = "[!UNCON]" if pname in uncon_set else ""
                pin_parts.append(f"{pname}:{net}{u_tag}")
        apex = (c.annotations or {}).get("apex_dir")
        apex_s = f" apex={apex}" if apex else ""
        src = (c.annotations or {}).get("ic_pin_source")
        src_s = f" pin_src={src}" if src else ""
        return (
            f"  - {ref} [{c.type}]{val_str} rot={c.rotation}{apex_s}{src_s} @({c.x},{c.y}) "
            f"pins({len(pin_parts)})=[{', '.join(pin_parts)}]"
        )

    pstr = ", ".join(
        f"{pn_k}:{net}{'[!UNCON]' if pn_k in uncon_set else ''}"
        for pn_k, net in pin_nets.items()
    )
    if c.type == "crystal":
        term_n = 3 if _is_3pin_crystal(c) else 2
        return f"  - {ref} [crystal {term_n}-pin]{val_str} rot={c.rotation} @({c.x},{c.y}) pins=[{pstr}]"
    return f"  - {ref} [{c.type}]{val_str} rot={c.rotation} @({c.x},{c.y}) pins=[{pstr}]"


def _build_extraction_stats(
    sch: SchematicModel,
    topo: ExtractedTopology,
    type_counts: Counter[str],
) -> Dict[str, Any]:
    return {
        "components": len(sch.components),
        "ics": type_counts.get("ic", 0),
        "opamps": type_counts.get("opamp", 0) + type_counts.get("opamp2", 0),
        "crystals": type_counts.get("crystal", 0),
        "ext_ports": type_counts.get("ext_port", 0),
        "wires": len(sch.wires),
        "junctions": len(sch.junctions),
        "labels": len(sch.labels),
        "nets": len(topo.net_to_pins),
        "unconnected_pins": len(topo.unconnected_pins),
        "type_counts": dict(type_counts),
    }


def summarize_schematic_for_eval(
    schematic: Union[SchematicModel, Dict[str, Any]],
    *,
    meta: Optional[Dict[str, Any]] = None,
    max_components: int = 120,
    max_nets: int = 80,
) -> Tuple[str, Dict[str, Any]]:
    """
    Build a concise, spatially-sorted structured text digest of extracted components,
    IC/op-amp pin lists, crystal terminals, external ports, and net connectivity,
    along with machine-readable `extraction_stats`.
    """
    sch = _coerce_schematic(schematic)
    topo: ExtractedTopology = extract_topology(sch)
    type_counts = Counter(c.type for c in sch.components)
    uncon_by_comp: Dict[str, List[str]] = {}
    for comp, pname, _ in topo.unconnected_pins:
        uncon_by_comp.setdefault(comp.id, []).append(str(pname))

    lines: List[str] = [
        f"EXTRACTED SCHEMATIC SUMMARY: {len(sch.components)} components, "
        f"{len(sch.wires)} wires, {len(sch.junctions)} junctions, "
        f"{len(sch.labels)} labels, {len(topo.net_to_pins)} nets, "
        f"{len(topo.unconnected_pins)} unconnected pins."
    ]
    if type_counts:
        tc_str = ", ".join(f"{k}={v}" for k, v in sorted(type_counts.items()))
        lines.append(f"Component types: {tc_str}")
    if meta:
        lines.append(
            f"Image metadata: orig={meta.get('orig_width', '?')}x{meta.get('orig_height', '?')}, "
            f"ocr_tokens={meta.get('ocr_tokens_detected', '?')}, "
            f"ext_ports={meta.get('external_ports_detected', type_counts.get('ext_port', 0))}"
        )

    sorted_comps = sorted(sch.components, key=lambda c: (int(c.y // 64), int(c.x), c.id))
    lines.append("\nCOMPONENTS (top-to-bottom, left-to-right):")
    for c in sorted_comps[:max_components]:
        lines.append(
            _format_component_summary_line(
                c,
                topo.component_pin_nets.get(c.id, {}),
                set(uncon_by_comp.get(c.id, [])),
            )
        )
    if len(sorted_comps) > max_components:
        lines.append(f"  ... ({len(sorted_comps) - max_components} more components omitted)")

    lines.append("\nNET CONNECTIONS:")
    sorted_nets = sorted(
        topo.net_to_pins.items(),
        key=lambda kv: (0 if kv[0] == "0" else 1, -len(kv[1]), kv[0]),
    )
    for net_name, pins in sorted_nets[:max_nets]:
        pins_preview = ", ".join(pins[:18])
        if len(pins) > 18:
            pins_preview += f", ... (+{len(pins) - 18})"
        lines.append(f"  - {net_name} ({len(pins)} pins): {pins_preview}")
    if len(sorted_nets) > max_nets:
        lines.append(f"  ... ({len(sorted_nets) - max_nets} more nets omitted)")

    if topo.unconnected_pins:
        u_items = [
            f"{(c.refdes or c.id)}.{pname}@({pt[0]},{pt[1]})"
            for c, pname, pt in topo.unconnected_pins[:30]
        ]
        lines.append(f"\nUNCONNECTED PINS ({len(topo.unconnected_pins)}): " + ", ".join(u_items))

    return "\n".join(lines), _build_extraction_stats(sch, topo, type_counts)


# ---------------------------------------------------------------------------
# Gemini Vertex AI ADC Client & Structured Evaluation Call
# ---------------------------------------------------------------------------

def build_gemini_client(
    project: Optional[str] = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> Any:
    """Construct the Vertex AI ADC / API-key `google.genai.Client` via `training.pipeline.gemini_client`."""
    _ensure_ssl_certs()
    return _shared_build_gemini_client(
        project=project,
        location=location,
        timeout_ms=timeout_ms,
        cached=False,
    )


def _call_gemini_eval_structured(
    client: Any,
    model: str,
    prompt_text: str,
    png_bytes: bytes,
    *,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    base_backoff_s: float = 2.0,
) -> LayoutEvalResult:
    from google.genai import types

    last_err: Optional[Exception] = None
    http_opts = types.HttpOptions(timeout=int(timeout_ms)) if timeout_ms and timeout_ms > 0 else None
    use_thinking = bool(thinking_level)

    contents = [
        types.Part.from_bytes(data=png_bytes, mime_type="image/png"),
        prompt_text,
    ]

    for attempt in range(max(1, int(max_retries))):
        try:
            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "response_schema": LayoutEvalResult,
                "temperature": 0.0,
                "max_output_tokens": 16384,
                "http_options": http_opts,
            }
            if use_thinking:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=str(thinking_level).upper())

            resp = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            txt = (getattr(resp, "text", None) or "").strip()
            if not txt:
                raise ValueError("Empty response text from Gemini layout evaluator")
            return LayoutEvalResult.model_validate_json(txt)
        except Exception as exc:
            last_err = exc
            if use_thinking and "thinking" in str(exc).lower():
                use_thinking = False
            if attempt + 1 < max(1, int(max_retries)):
                backoff = min(30.0, float(base_backoff_s) * (2.0 ** attempt))
                logger.warning(
                    "Gemini layout eval attempt %d/%d failed (%s: %s); sleeping %.1fs",
                    attempt + 1,
                    max_retries,
                    type(exc).__name__,
                    exc,
                    backoff,
                )
                time.sleep(backoff)

    raise RuntimeError(f"Gemini layout evaluation failed after {max_retries} attempts: {last_err}")


def _coerce_eval_result(raw: Any) -> LayoutEvalResult:
    if isinstance(raw, LayoutEvalResult):
        return raw
    if isinstance(raw, str):
        return LayoutEvalResult.model_validate_json(raw)
    if isinstance(raw, dict):
        return LayoutEvalResult.model_validate(raw)
    if hasattr(raw, "model_dump"):
        return LayoutEvalResult.model_validate(raw.model_dump())
    raise TypeError(f"Unsupported evaluator response type: {type(raw).__name__}")


def _resolve_comparison_png_bytes(
    original_image: Union[Path, str, bytes, np.ndarray],
    sch: SchematicModel,
    *,
    tile_id: str,
    comparison_png_bytes: Optional[bytes],
    comparison_png_path: Optional[Union[Path, str]],
    panel_max_dim: int,
    theme: Literal["light", "dark"],
    include_overlay: bool,
) -> bytes:
    if comparison_png_bytes is None:
        return render_layout_comparison_png(
            original_image,
            sch,
            tile_id=tile_id,
            output_path=comparison_png_path,
            panel_max_dim=panel_max_dim,
            theme=theme,
            include_overlay=include_overlay,
        )
    if comparison_png_path is not None:
        out_p = Path(comparison_png_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(comparison_png_bytes)
    return comparison_png_bytes


def _build_eval_record(
    *,
    tile_id: str,
    brand: str,
    stage: str,
    model: str,
    elapsed_s: float,
    comparison_png_path: Optional[Union[Path, str]],
    extraction_stats: Dict[str, Any],
    parsed: Optional[LayoutEvalResult] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "tile_id": str(tile_id),
        "brand": str(brand),
        "stage": str(stage),
        "status": "ok" if parsed is not None else "error",
        "error": error,
        "model": str(model),
        "elapsed_s": elapsed_s,
        "evaluated_at": _utc_now_iso(),
        "comparison_png": str(comparison_png_path) if comparison_png_path else None,
        "extraction_stats": extraction_stats,
    }
    if parsed is not None:
        return {**base, **parsed.model_dump()}
    return {
        **base,
        "summary": "",
        "overall_layout_score": None,
        "component_accuracy_score": None,
        "ic_pin_accuracy_score": None,
        "wire_routing_score": None,
        "labeling_score": None,
        "missing_components": [],
        "wrong_components": [],
        "ic_pin_errors": [],
        "wire_routing_errors": [],
        "label_errors": [],
        "top_actionable_fixes": [],
    }


def evaluate_layout_with_gemini(
    original_image: Union[Path, str, bytes, np.ndarray],
    schematic: Union[SchematicModel, Dict[str, Any]],
    *,
    tile_id: str = "tile",
    brand: str = "",
    stage: str = "",
    meta: Optional[Dict[str, Any]] = None,
    comparison_png_bytes: Optional[bytes] = None,
    comparison_png_path: Optional[Union[Path, str]] = None,
    client: Optional[Any] = None,
    eval_fn: Optional[Callable[[bytes, str], Any]] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    project: str = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate one tile's generated schematic layout against its original scan using
    Gemini (`gemini-4-neon`) or an injected offline `eval_fn(png_bytes, prompt_text)`.

    Returns a flat, JSON-serializable record containing all `LayoutEvalResult` fields
    plus execution metadata (`tile_id`, `brand`, `stage`, `status`, `model`, `elapsed_s`,
    `comparison_png`, `extraction_stats`, `evaluated_at`).
    """
    t0 = time.perf_counter()
    sch = _coerce_schematic(schematic)
    png_bytes = _resolve_comparison_png_bytes(
        original_image,
        sch,
        tile_id=tile_id,
        comparison_png_bytes=comparison_png_bytes,
        comparison_png_path=comparison_png_path,
        panel_max_dim=panel_max_dim,
        theme=theme,
        include_overlay=include_overlay,
    )
    summary_text, extraction_stats = summarize_schematic_for_eval(sch, meta=meta)
    prompt_text = LAYOUT_EVAL_PROMPT_TEMPLATE.format(schematic_summary=summary_text)

    try:
        if eval_fn is not None:
            parsed = _coerce_eval_result(eval_fn(png_bytes, prompt_text))
        else:
            api_client = client or build_gemini_client(
                project=project,
                location=location,
                timeout_ms=timeout_ms,
            )
            parsed = _call_gemini_eval_structured(
                api_client,
                model,
                prompt_text,
                png_bytes,
                thinking_level=thinking_level,
                max_retries=max_retries,
                timeout_ms=timeout_ms,
            )
        return _build_eval_record(
            tile_id=tile_id,
            brand=brand,
            stage=stage,
            model=model,
            elapsed_s=round(time.perf_counter() - t0, 2),
            comparison_png_path=comparison_png_path,
            extraction_stats=extraction_stats,
            parsed=parsed,
        )
    except Exception as exc:
        return _build_eval_record(
            tile_id=tile_id,
            brand=brand,
            stage=stage,
            model=model,
            elapsed_s=round(time.perf_counter() - t0, 2),
            comparison_png_path=comparison_png_path,
            extraction_stats=extraction_stats,
            error=f"{type(exc).__name__}: {exc}",
        )


# ---------------------------------------------------------------------------
# Resumable ThreadPool Batch Evaluation & Aggregation
# ---------------------------------------------------------------------------

def load_resumable_jsonl(jsonl_path: Union[Path, str]) -> Dict[str, Dict[str, Any]]:
    """Load previously completed `status == 'ok'` evaluation records keyed by `tile_id`."""
    p = Path(jsonl_path)
    out: Dict[str, Dict[str, Any]] = {}
    if not p.is_file():
        return out
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("tile_id") and rec.get("status") == "ok":
                out[str(rec["tile_id"])] = rec
    return out


def _partition_cached_items(
    items: Sequence[Dict[str, Any]],
    jpath: Optional[Path],
    force: bool,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    cached_by_id: Dict[str, Dict[str, Any]] = {}
    if jpath is not None:
        jpath.parent.mkdir(parents=True, exist_ok=True)
        if not force and jpath.is_file():
            cached_by_id = load_resumable_jsonl(jpath)
        elif force and jpath.is_file():
            jpath.unlink()

    results_by_id: Dict[str, Dict[str, Any]] = {}
    pending: List[Dict[str, Any]] = []
    for item in items:
        tid = str(item["tile_id"])
        if tid in cached_by_id:
            rec = dict(cached_by_id[tid])
            rec["cached"] = True
            results_by_id[tid] = rec
        else:
            pending.append(item)
    return results_by_id, pending


def evaluate_batch_with_gemini(
    items: Sequence[Dict[str, Any]],
    *,
    jsonl_path: Optional[Union[Path, str]] = None,
    workers: int = 5,
    force: bool = False,
    client: Optional[Any] = None,
    eval_fn: Optional[Callable[[bytes, str], Any]] = None,
    model: str = DEFAULT_GEMINI_MODEL,
    project: str = DEFAULT_GEMINI_PROJECT,
    location: str = DEFAULT_GEMINI_LOCATION,
    thinking_level: str = "MEDIUM",
    max_retries: int = 4,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    panel_max_dim: int = 1280,
    theme: Literal["light", "dark"] = "light",
    include_overlay: bool = False,
    progress_cb: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Evaluate a batch of tile layouts in parallel with retries, exponential backoff,
    resumable JSONL persistence, and full aggregate summary computation.

    Each item in `items` must provide:
      - `tile_id`: str
      - `original_image`: Path | str | bytes | np.ndarray
      - `schematic`: SchematicModel | dict
    Optional item keys:
      - `brand`, `stage`, `meta`, `comparison_png_bytes`, `comparison_png_path`
    """
    jpath: Optional[Path] = Path(jsonl_path) if jsonl_path is not None else None
    results_by_id, pending = _partition_cached_items(items, jpath, force)

    shared_client = client
    if pending and eval_fn is None and shared_client is None:
        shared_client = build_gemini_client(project=project, location=location, timeout_ms=timeout_ms)

    write_lock = threading.Lock()
    done_count = len(results_by_id)
    total_count = len(items)

    def _run_one(item: Dict[str, Any]) -> Dict[str, Any]:
        return evaluate_layout_with_gemini(
            item["original_image"],
            item["schematic"],
            tile_id=str(item["tile_id"]),
            brand=str(item.get("brand") or ""),
            stage=str(item.get("stage") or ""),
            meta=item.get("meta"),
            comparison_png_bytes=item.get("comparison_png_bytes"),
            comparison_png_path=item.get("comparison_png_path"),
            client=shared_client,
            eval_fn=eval_fn,
            model=model,
            project=project,
            location=location,
            thinking_level=thinking_level,
            max_retries=max_retries,
            timeout_ms=timeout_ms,
            panel_max_dim=panel_max_dim,
            theme=theme,
            include_overlay=include_overlay,
        )

    if pending:
        max_workers = max(1, min(int(workers), len(pending)))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_run_one, item): str(item["tile_id"]) for item in pending}
            for fut in as_completed(futs):
                rec = fut.result()
                rec["cached"] = False
                results_by_id[str(rec["tile_id"])] = rec
                if jpath is not None:
                    with write_lock:
                        with jpath.open("a", encoding="utf-8") as jf:
                            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            jf.flush()
                done_count += 1
                if progress_cb is not None:
                    progress_cb(done_count, total_count, rec)

    ordered_results = [results_by_id[str(item["tile_id"])] for item in items if str(item["tile_id"]) in results_by_id]
    return {
        "results": ordered_results,
        "summary": aggregate_eval_results(ordered_results),
    }


# ---------------------------------------------------------------------------
# Scoring, Error Aggregation, Delta Comparison & Markdown Reporting
# ---------------------------------------------------------------------------

def _safe_mean(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(sum(vals)) / float(len(vals)), 2)


def _tally_eval_errors(ok_recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    missing_by_type: Counter[str] = Counter()
    wrong_pairs: Counter[str] = Counter()
    ic_pin_by_type: Counter[str] = Counter()
    wire_by_type: Counter[str] = Counter()
    failure_modes: Counter[str] = Counter()
    fix_bucket_counts: Counter[Tuple[str, str]] = Counter()
    fix_examples: Dict[Tuple[str, str], List[str]] = {}
    by_brand_buckets: Dict[str, List[Dict[str, Any]]] = {}

    n_missing = n_wrong = n_ic_pin_err = n_wire_err = n_label_err = 0

    for r in ok_recs:
        br = str(r.get("brand") or "unknown").strip().lower() or "unknown"
        by_brand_buckets.setdefault(br, []).append(r)

        for mc in r.get("missing_components") or []:
            n_missing += 1
            mtype = str(mc.get("type") or "unknown").strip().lower()
            missing_by_type[mtype] += 1
            failure_modes[f"missing:{mtype}"] += 1

        for wc in r.get("wrong_components") or []:
            n_wrong += 1
            pred = str(wc.get("predicted") or "?").strip().lower()
            exp = str(wc.get("expected") or "?").strip().lower()
            pair = f"{pred}->{exp}"
            wrong_pairs[pair] += 1
            failure_modes[f"wrong:{pair}"] += 1

        for ie in r.get("ic_pin_errors") or []:
            n_ic_pin_err += 1
            et = str(ie.get("error_type") or "unknown").strip().lower()
            ic_pin_by_type[et] += 1
            failure_modes[f"ic_pin:{et}"] += 1

        for we in r.get("wire_routing_errors") or []:
            n_wire_err += 1
            et = str(we.get("error_type") or "unknown").strip().lower()
            wire_by_type[et] += 1
            failure_modes[f"wire:{et}"] += 1

        for _le in r.get("label_errors") or []:
            n_label_err += 1
            failure_modes["label:mismatch"] += 1

        for fx in r.get("top_actionable_fixes") or []:
            cat = str(fx.get("category") or "algorithm").strip().lower()
            tgt = str(fx.get("target") or "general").strip().lower()
            desc = str(fx.get("description") or "").strip()
            key = (cat, tgt)
            fix_bucket_counts[key] += 1
            if desc:
                bucket_ex = fix_examples.setdefault(key, [])
                if len(bucket_ex) < 3 and desc not in bucket_ex:
                    bucket_ex.append(desc)

    return {
        "by_brand_buckets": by_brand_buckets,
        "error_counts": {
            "total": n_missing + n_wrong + n_ic_pin_err + n_wire_err + n_label_err,
            "missing_components": n_missing,
            "wrong_components": n_wrong,
            "ic_pin_errors": n_ic_pin_err,
            "wire_routing_errors": n_wire_err,
            "label_errors": n_label_err,
            "missing_by_type": dict(missing_by_type.most_common()),
            "wrong_by_pair": dict(wrong_pairs.most_common(15)),
            "ic_pin_by_type": dict(ic_pin_by_type.most_common()),
            "wire_by_type": dict(wire_by_type.most_common()),
        },
        "top_recurring_failure_modes": [
            {"mode": mode, "count": cnt}
            for mode, cnt in failure_modes.most_common(15)
        ],
        "prioritized_fixes": [
            {
                "category": cat,
                "target": tgt,
                "mentions": cnt,
                "examples": fix_examples.get((cat, tgt), []),
            }
            for (cat, tgt), cnt in fix_bucket_counts.most_common(12)
        ],
    }


def _aggregate_per_brand(by_brand_buckets: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    per_brand: Dict[str, Dict[str, Any]] = {}
    for br, brecs in sorted(by_brand_buckets.items()):
        b_ic = [float(x["ic_pin_accuracy_score"]) for x in brecs if x.get("ic_pin_accuracy_score") is not None]
        per_brand[br] = {
            "tiles": len(brecs),
            "mean_overall_score": _safe_mean([float(x["overall_layout_score"]) for x in brecs]),
            "mean_component_score": _safe_mean([float(x["component_accuracy_score"]) for x in brecs]),
            "mean_ic_pin_score": _safe_mean(b_ic),
            "mean_routing_score": _safe_mean([float(x["wire_routing_score"]) for x in brecs]),
            "mean_labeling_score": _safe_mean([float(x["labeling_score"]) for x in brecs]),
        }
    return per_brand


def _build_worst_tiles(ok_recs: Sequence[Dict[str, Any]], limit: int = 10) -> List[Dict[str, Any]]:
    return [
        {
            "tile_id": r["tile_id"],
            "brand": r.get("brand", ""),
            "overall_layout_score": r["overall_layout_score"],
            "component_accuracy_score": r["component_accuracy_score"],
            "ic_pin_accuracy_score": r["ic_pin_accuracy_score"],
            "wire_routing_score": r["wire_routing_score"],
            "labeling_score": r["labeling_score"],
            "summary": r.get("summary", ""),
        }
        for r in sorted(ok_recs, key=lambda x: float(x["overall_layout_score"]))[:limit]
    ]


def aggregate_eval_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute calibrated aggregate metrics, error taxonomy counts, per-brand scores,
    worst-performing tiles, and top recurring failure modes across an evaluation batch.
    """
    ok_recs = [r for r in results if r.get("status") == "ok" and r.get("overall_layout_score") is not None]
    err_recs = [r for r in results if r.get("status") != "ok"]

    overall_scores = [float(r["overall_layout_score"]) for r in ok_recs]
    comp_scores = [float(r["component_accuracy_score"]) for r in ok_recs if r.get("component_accuracy_score") is not None]
    ic_pin_scores = [float(r["ic_pin_accuracy_score"]) for r in ok_recs if r.get("ic_pin_accuracy_score") is not None]
    routing_scores = [float(r["wire_routing_score"]) for r in ok_recs if r.get("wire_routing_score") is not None]
    label_scores = [float(r["labeling_score"]) for r in ok_recs if r.get("labeling_score") is not None]

    tallied = _tally_eval_errors(ok_recs)

    return {
        "tiles_total": len(results),
        "tiles_ok": len(ok_recs),
        "tiles_error": len(err_recs),
        "ic_tiles_evaluated": len(ic_pin_scores),
        "mean_overall_score": _safe_mean(overall_scores),
        "median_overall_score": round(float(statistics.median(overall_scores)), 2) if overall_scores else None,
        "min_overall_score": round(min(overall_scores), 2) if overall_scores else None,
        "max_overall_score": round(max(overall_scores), 2) if overall_scores else None,
        "mean_component_score": _safe_mean(comp_scores),
        "mean_ic_pin_score": _safe_mean(ic_pin_scores),
        "mean_routing_score": _safe_mean(routing_scores),
        "mean_labeling_score": _safe_mean(label_scores),
        "error_counts": tallied["error_counts"],
        "per_brand": _aggregate_per_brand(tallied["by_brand_buckets"]),
        "top_recurring_failure_modes": tallied["top_recurring_failure_modes"],
        "prioritized_fixes": tallied["prioritized_fixes"],
        "worst_tiles": _build_worst_tiles(ok_recs),
    }


def compare_eval_summaries(
    prev_summary: Dict[str, Any],
    curr_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare two iteration summaries (previous vs current) and return exact score deltas,
    error-count deltas, and a boolean `improved` verdict.
    """
    prev = prev_summary.get("summary", prev_summary)
    curr = curr_summary.get("summary", curr_summary)

    def _diff(key: str) -> Optional[float]:
        a = prev.get(key)
        b = curr.get(key)
        if a is None or b is None:
            return None
        return round(float(b) - float(a), 2)

    delta_overall = _diff("mean_overall_score")
    delta_component = _diff("mean_component_score")
    delta_ic_pin = _diff("mean_ic_pin_score")
    delta_routing = _diff("mean_routing_score")
    delta_labeling = _diff("mean_labeling_score")

    prev_err = prev.get("error_counts") or {}
    curr_err = curr.get("error_counts") or {}
    err_keys = (
        "total",
        "missing_components",
        "wrong_components",
        "ic_pin_errors",
        "wire_routing_errors",
        "label_errors",
    )
    error_deltas = {
        k: int(curr_err.get(k, 0)) - int(prev_err.get(k, 0))
        for k in err_keys
    }

    improved = False
    if delta_overall is not None:
        if delta_overall > 0.0:
            improved = True
        elif abs(delta_overall) < 0.05 and error_deltas["total"] < 0:
            improved = True

    return {
        "delta_overall": delta_overall,
        "delta_component": delta_component,
        "delta_ic_pin": delta_ic_pin,
        "delta_routing": delta_routing,
        "delta_labeling": delta_labeling,
        "error_deltas": error_deltas,
        "improved": improved,
    }


def _fmt_report_num(val: Optional[float]) -> str:
    return f"{val:.2f}" if val is not None else "n/a"


def _fmt_report_delta(val: Optional[float]) -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    return f"{sign}{val:.2f}"


def _format_score_and_error_tables(
    summary: Dict[str, Any],
    comparison: Optional[Dict[str, Any]],
) -> List[str]:
    lines: List[str] = [
        "",
        "## Aggregate Scores",
        "",
        "| Metric | Score (0-100) | Delta |",
        "| --- | ---: | ---: |",
        f"| **Overall Layout** | **{_fmt_report_num(summary.get('mean_overall_score'))}** | {_fmt_report_delta(comparison.get('delta_overall') if comparison else None)} |",
        f"| Component Accuracy | {_fmt_report_num(summary.get('mean_component_score'))} | {_fmt_report_delta(comparison.get('delta_component') if comparison else None)} |",
        f"| IC Pin Accuracy | {_fmt_report_num(summary.get('mean_ic_pin_score'))} | {_fmt_report_delta(comparison.get('delta_ic_pin') if comparison else None)} |",
        f"| Wire Routing | {_fmt_report_num(summary.get('mean_routing_score'))} | {_fmt_report_delta(comparison.get('delta_routing') if comparison else None)} |",
        f"| Labeling | {_fmt_report_num(summary.get('mean_labeling_score'))} | {_fmt_report_delta(comparison.get('delta_labeling') if comparison else None)} |",
    ]

    ec = summary.get("error_counts") or {}
    ed = (comparison or {}).get("error_deltas") or {}
    lines.extend(
        [
            "",
            "## Error Breakdown",
            "",
            "| Error Category | Count | Delta | Top Subtypes |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    sub_maps = [
        ("Missing Components", "missing_components", ec.get("missing_by_type") or {}),
        ("Wrong Components", "wrong_components", ec.get("wrong_by_pair") or {}),
        ("IC Pin Errors", "ic_pin_errors", ec.get("ic_pin_by_type") or {}),
        ("Wire Routing Errors", "wire_routing_errors", ec.get("wire_by_type") or {}),
        ("Label Errors", "label_errors", {}),
    ]
    for title, key, sub in sub_maps:
        cnt = int(ec.get(key, 0))
        d_str = f"{int(ed[key]):+d}" if key in ed else "—"
        sub_str = ", ".join(f"`{k}` ({v})" for k, v in list(sub.items())[:5]) or "—"
        lines.append(f"| {title} | {cnt} | {d_str} | {sub_str} |")
    return lines


def _format_per_tile_table(results: Sequence[Dict[str, Any]]) -> List[str]:
    lines: List[str] = [
        "",
        "## Per-Tile Results",
        "",
        "| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in sorted(results, key=lambda x: float(x.get("overall_layout_score") or -1.0)):
        if r.get("status") != "ok":
            lines.append(f"| `{r['tile_id']}` | {r.get('brand', '')} | ERROR | — | — | — | — | `{r.get('error', '')}` |")
            continue
        err_tuple = (
            f"{len(r.get('missing_components') or [])}/"
            f"{len(r.get('wrong_components') or [])}/"
            f"{len(r.get('ic_pin_errors') or [])}/"
            f"{len(r.get('wire_routing_errors') or [])}/"
            f"{len(r.get('label_errors') or [])}"
        )
        lines.append(
            f"| `{r['tile_id']}` | {r.get('brand', '')} | {_fmt_report_num(r.get('overall_layout_score'))} | "
            f"{_fmt_report_num(r.get('component_accuracy_score'))} | {_fmt_report_num(r.get('ic_pin_accuracy_score'))} | "
            f"{_fmt_report_num(r.get('wire_routing_score'))} | {_fmt_report_num(r.get('labeling_score'))} | {err_tuple} |"
        )
    return lines


def format_eval_report_markdown(
    iteration: str,
    summary: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    *,
    comparison: Optional[Dict[str, Any]] = None,
    compare_label: Optional[str] = None,
) -> str:
    """Format a concise, actionable Markdown evaluation report (`report.md`)."""
    lines: List[str] = [
        f"# Gemini Layout Evaluation Report — `{iteration}`",
        "",
        f"- **Tiles Evaluated:** {summary['tiles_ok']}/{summary['tiles_total']} OK "
        f"(IC/op-amp tiles: {summary['ic_tiles_evaluated']}, errors: {summary['tiles_error']})",
    ]
    if comparison is not None:
        verdict = "IMPROVED" if comparison.get("improved") else "NOT IMPROVED"
        ref_lbl = f" vs `{compare_label}`" if compare_label else ""
        lines.append(
            f"- **Iteration Delta{ref_lbl}:** **{verdict}** "
            f"(overall `{_fmt_report_delta(comparison.get('delta_overall'))}`, "
            f"IC pin `{_fmt_report_delta(comparison.get('delta_ic_pin'))}`, "
            f"routing `{_fmt_report_delta(comparison.get('delta_routing'))}`, "
            f"total errors `{comparison['error_deltas']['total']:+d}`)"
        )

    lines.extend(_format_score_and_error_tables(summary, comparison))

    if summary.get("top_recurring_failure_modes"):
        lines.extend(["", "## Top Recurring Failure Modes", ""])
        for item in summary["top_recurring_failure_modes"][:10]:
            lines.append(f"- `{item['mode']}` — **{item['count']}** occurrences")

    if summary.get("prioritized_fixes"):
        lines.extend(["", "## Prioritized Actionable Fixes (Next Iteration)", ""])
        for idx, fx in enumerate(summary["prioritized_fixes"][:10], start=1):
            ex = fx["examples"][0] if fx.get("examples") else ""
            lines.append(
                f"{idx}. **[{fx['category'].upper()}] `{fx['target']}`** ({fx['mentions']} tiles): {ex}"
            )

    lines.extend(_format_per_tile_table(results))
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Standalone CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Render a side-by-side vintage schematic comparison PNG and optionally evaluate "
            "layout fidelity with Gemini structured JSON output."
        )
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to original schematic tile image.")
    parser.add_argument("--schematic", type=Path, required=True, help="Path to extracted SchematicModel JSON file.")
    parser.add_argument("--tile-id", default="", help="Tile identifier (defaults to image filename stem).")
    parser.add_argument("--brand", default="", help="Optional brand tag for evaluation metadata.")
    parser.add_argument("--stage", default="", help="Optional circuit stage tag for evaluation metadata.")
    parser.add_argument("--out-png", type=Path, default=None, help="Output path for side-by-side comparison PNG.")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output path for JSON evaluation record.")
    parser.add_argument("--render-only", action="store_true", help="Render comparison PNG only (skip Gemini API call).")
    parser.add_argument("--theme", choices=("light", "dark"), default="light", help="Vector renderer color theme.")
    parser.add_argument("--panel-max-dim", type=int, default=1280, help="Max pixel dimension per comparison panel.")
    parser.add_argument("--include-overlay", action="store_true", help="Include 3rd ghost-scan alignment overlay panel.")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL, help="Gemini model name.")
    parser.add_argument("--project", default=DEFAULT_GEMINI_PROJECT, help="Vertex AI GCP project.")
    parser.add_argument("--location", default=DEFAULT_GEMINI_LOCATION, help="Vertex AI location.")
    parser.add_argument("--thinking-level", default="MEDIUM", help="Gemini thinking level (e.g. LOW, MEDIUM, HIGH).")
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS, help="HTTP timeout in milliseconds.")
    parser.add_argument("--max-retries", type=int, default=4, help="Max Gemini API retry attempts.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    tile_id = args.tile_id or args.image.stem
    schematic_payload = json.loads(args.schematic.read_text(encoding="utf-8"))
    if isinstance(schematic_payload, dict) and "schematic" in schematic_payload and "components" not in schematic_payload:
        schematic_payload = schematic_payload["schematic"]

    if args.render_only:
        out_png = args.out_png or args.image.with_name(f"{tile_id}_comparison.png")
        render_layout_comparison_png(
            args.image,
            schematic_payload,
            tile_id=tile_id,
            output_path=out_png,
            panel_max_dim=args.panel_max_dim,
            theme=args.theme,
            include_overlay=args.include_overlay,
        )
        print(f"Rendered comparison PNG: {out_png}")
        return 0

    record = evaluate_layout_with_gemini(
        args.image,
        schematic_payload,
        tile_id=tile_id,
        brand=args.brand,
        stage=args.stage,
        comparison_png_path=args.out_png,
        model=args.model,
        project=args.project,
        location=args.location,
        thinking_level=args.thinking_level,
        max_retries=args.max_retries,
        timeout_ms=args.timeout_ms,
        panel_max_dim=args.panel_max_dim,
        theme=args.theme,
        include_overlay=args.include_overlay,
    )
    rendered_json = json.dumps(record, indent=2, ensure_ascii=False)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(rendered_json + "\n", encoding="utf-8")
    print(rendered_json)
    return 0 if record.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
