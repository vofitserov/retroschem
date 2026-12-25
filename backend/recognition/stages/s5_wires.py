"""Stage 5 — Single Source of Truth for Magnetic Grouping, Wire Cost Field, Wire Tracing & Port Pruning.

Consolidates all previously duplicated logic across `layers.py` and `tiled_layered.py`:
  - Single-hue chromatic annotation ink stripping (`strip_red_annotation_ink`)
  - Rail/ground/external-port net flag assembly (`build_rail_and_port_flags`)
  - Coupled magnetic winding grouping + tapped-coil custom-pin synchronization
    (`apply_magnetic_grouping_and_sync_taps`)
  - Cached 6-channel neural `WireCostField` builder (`build_cached_neural_cost_field`)
  - Crossing-aware wire connectivity tracing (`trace_wires` -> `graph_tracer.trace_pin_connectivity`)
  - Disconnected `ext_port` pruning (`prune_disconnected_ext_ports`)
"""

from __future__ import annotations

from collections import defaultdict
import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.color import non_neutral_ink_mask
from backend.models import ComponentModel, WireModel
from backend.recognition.core import Element, StageContext
from backend.recognition.stages.s2_ocr import heal_wire_intersections_across_mask
from backend.recognition.wires.body_masks import (
    _build_component_body_masks,
    _fill_small_pinholes,
    _is_valid_gnd_element,
)
from backend.recognition.wires.schema import GraphTraceResult, WireCostField
from backend.recognition.wires.tracer import trace_pin_connectivity
from backend.recognition.coils.grouping import MagneticGroupingResult, detect_and_annotate_magnetic_groups
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph

_log = logging.getLogger(__name__)


def strip_red_annotation_ink(
    no_text_binary: np.ndarray,
    orig_bgr: Optional[np.ndarray],
    stroke_width: float,
) -> np.ndarray:
    """Strip single-hue chromatic annotation ink from the wire mask and heal crossing black wires.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Chromatic Annotation Cleanup).
    Inputs: ``no_text_binary`` uint8 wire mask (``work_px``), optional ``orig_bgr`` scan, and estimated ``stroke_width``.
    Outputs: Cleaned uint8 binary wire mask (returns ``no_text_binary`` unchanged on grayscale or multi-color sheets).
    """
    wire_no_text_bin = no_text_binary
    if (
        orig_bgr is not None
        and orig_bgr.ndim == 3
        and orig_bgr.shape[:2] == wire_no_text_bin.shape[:2]
        and min(wire_no_text_bin.shape[:2]) >= 600
    ):
        _step = max(1, max(orig_bgr.shape[:2]) // 600)
        _sub = orig_bgr[::_step, ::_step]
        _sub_chr = non_neutral_ink_mask(_sub, sensitivity="default")
        if float(_sub_chr.mean()) >= 0.004:
            _dom = np.argmax(_sub[_sub_chr], axis=1)
            _total = max(1, int(_sub.shape[0] * _sub.shape[1]))
            _dom_counts = np.bincount(_dom, minlength=3)
            _top_ch = int(np.argmax(_dom_counts))
            _other_frac = float((int(_dom_counts.sum()) - int(_dom_counts[_top_ch])) / _total)
            if float(_dom_counts[_top_ch] / _total) >= 0.004 and _other_frac < 0.001:
                _chr_ann = non_neutral_ink_mask(orig_bgr, sensitivity="default")
                _chr_mask = ((wire_no_text_bin > 0) & _chr_ann).astype(np.uint8) * 255
                if np.any(_chr_mask):
                    _stripped = wire_no_text_bin.copy()
                    _stripped[_chr_mask > 0] = 0
                    wire_no_text_bin, _ = heal_wire_intersections_across_mask(
                        wire_no_text_bin,
                        _chr_mask,
                        _stripped,
                        stroke_w=stroke_width,
                        max_bridge_gap=max(14, int(round(stroke_width * 5.0))),
                    )
    return wire_no_text_bin


def build_rail_and_port_flags(
    tokens: Sequence[AnnotatedTextToken],
    external_ports: Sequence[Any],
) -> List[Dict[str, Any]]:
    """Build wire-anchoring rail, ground, and external-port net flags with spatial deduplication.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Net Flag Assembly).
    Inputs: Stage 2 OCR ``tokens`` and Stage 3 ``external_ports`` in ``work_px`` coordinates.
    Outputs: List of net-flag dicts (``name``, ``cx``, ``cy``, ``is_ground``, ``category``) consumed by wire tracing.
    """
    flags: List[Dict[str, Any]] = []
    for tok in tokens:
        if tok.role != "net":
            continue
        name = tok.text.strip()
        if not name:
            continue
        flags.append(
            {
                "name": name,
                "cx": float(tok.cx),
                "cy": float(tok.cy),
                "is_ground": name.upper() in ("0", "GND", "EARTH"),
                "category": tok.category or "net_label",
            }
        )

    if external_ports:
        ext_dicts = [p.to_net_flag_dict() for p in external_ports]
        ext_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = defaultdict(list)
        for ed in ext_dicts:
            ex, ey = float(ed["cx"]), float(ed["cy"])
            ext_grid[(int(ex) // 64, int(ey) // 64)].append((ex, ey))
        merged: List[Dict[str, Any]] = []
        for nf in flags:
            if nf.get("is_ground"):
                merged.append(nf)
                continue
            nx, ny = float(nf["cx"]), float(nf["cy"])
            gx, gy = int(nx) // 64, int(ny) // 64
            dup_ext = False
            for dyy in (-1, 0, 1):
                for dxx in (-1, 0, 1):
                    for ex, ey in ext_grid.get((gx + dxx, gy + dyy), ()):
                        if math.hypot(nx - ex, ny - ey) <= 32.0:
                            dup_ext = True
                            break
                    if dup_ext:
                        break
                if dup_ext:
                    break
            if not dup_ext:
                merged.append(nf)
        merged.extend(ext_dicts)
        return merged

    return flags


def _sync_coil_member_annotations(
    el_m: Element,
    comp_m: ComponentModel,
    build_tapped_fn: Any,
) -> None:
    """Synchronize one magnetic-group member's coil metadata and tapped-inductor custom pins onto ``comp_m``.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Magnetic Grouping Sync).
    Inputs: Coil ``Element`` ``el_m``, target ``ComponentModel`` ``comp_m``, and ``build_tapped_ind_custom_pins`` callable.
    Outputs: Mutates ``comp_m.annotations``, ``comp_m.custom_pins``, and ``comp_m.custom_bbox`` in place.
    """
    if comp_m.annotations is None:
        comp_m.annotations = {}
    coil_m = el_m.coil
    if coil_m is None:
        return
    for mk in ("magnetic_group_id", "core_type", "magnetic_axis", "coupling_k"):
        val_m = getattr(coil_m, mk, None)
        if val_m is not None:
            comp_m.annotations[mk] = val_m
    if comp_m.type == "ind" and coil_m.coil_taps:
        taps_m = coil_m.coil_taps
        cpins_m, cbbox_m = build_tapped_fn(taps_m)
        comp_m.custom_pins = cpins_m
        comp_m.custom_bbox = cbbox_m
        comp_m.annotations["is_tapped_coil"] = True
        comp_m.annotations["coil_taps"] = [dict(t) for t in taps_m]


def _sync_magnetic_group_components(
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    groups: Sequence[Any],
) -> None:
    """Propagate detected magnetic-group annotations and tapped-coil pin layouts onto all member components.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Magnetic Grouping Sync).
    Inputs: Stage 3 ``comp_elements``, initialized ``components`` list, and detected magnetic ``groups``.
    Outputs: Mutates member ``ComponentModel`` objects in place.
    """
    from backend.vintage_library import build_tapped_ind_custom_pins

    n_comps = len(components)
    for grp in groups:
        for m_idx in grp.member_indices:
            if 0 <= m_idx < n_comps:
                _sync_coil_member_annotations(comp_elements[m_idx], components[m_idx], build_tapped_ind_custom_pins)


def apply_magnetic_grouping_and_sync_taps(
    comp_elements: Sequence[Element],
    components: Optional[Sequence[ComponentModel]] = None,
    *,
    binary: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
    bgr: Optional[np.ndarray] = None,
    stroke_w: float = 2.0,
    existing_core_bar_mask: Optional[np.ndarray] = None,
) -> Tuple[MagneticGroupingResult, Optional[np.ndarray]]:
    """Detect coupled magnetic windings, merge core-bar masks, and synchronize tapped-coil pins onto ``components``.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Magnetic Grouping & Core-Bar Blocking).
    Inputs: ``comp_elements``, optional ``components`` to mutate, ink/dotted masks and ``bgr`` (``work_px``), ``ocr_tokens``, ``stroke_w``, and optional ``existing_core_bar_mask``.
    Outputs: Tuple ``(mag_grouping, merged_core_bar_mask)``; updates member ``ComponentModel`` annotations/custom pins in place.
    """
    mag_grouping = detect_and_annotate_magnetic_groups(
        comp_elements,
        binary=binary,
        dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks,
        ocr_tokens=ocr_tokens,
        bgr=bgr,
        stroke_w=stroke_w,
    )

    if components is not None and mag_grouping.groups:
        _sync_magnetic_group_components(comp_elements, components, mag_grouping.groups)

    merged_core_bar = existing_core_bar_mask
    new_cb = mag_grouping.core_bar_mask
    if new_cb is not None and new_cb.size > 0 and np.any(new_cb):
        if merged_core_bar is not None and merged_core_bar.shape == new_cb.shape:
            merged_core_bar = cv2.bitwise_or(merged_core_bar, new_cb)
        else:
            merged_core_bar = new_cb

    return mag_grouping, merged_core_bar


def build_cached_neural_cost_field(
    *,
    bgr: Optional[np.ndarray],
    gray: Optional[np.ndarray],
    no_text_bin: np.ndarray,
    elements: Sequence[Element],
    grounds: Sequence[Element],
    vg: VectorGraph,
    probs_u8: Optional[np.ndarray],
    stroke_w: float,
    ocr_tokens: Sequence[AnnotatedTextToken],
    yolo_junctions: Sequence[Tuple[float, float, float]],
    yolo_crossings: Sequence[Tuple[float, float, float]],
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    comp_body_mask: Optional[np.ndarray] = None,
    el_masks: Optional[Any] = None,
    ctx: Optional[StageContext] = None,
) -> Optional[WireCostField]:
    """Build a hybrid neural ``WireCostField`` directly from precomputed 6-channel ``probs_u8`` with zero redundant ONNX calls.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Cached Neural Cost Field).
    Inputs: Work-frame rasters (``bgr``, ``gray``, ``no_text_bin``), ``elements``/``grounds``, ``vg``, cached ``probs_u8``, priors, optional masks, and ``StageContext``.
    Outputs: Constructed ``WireCostField`` or ``None`` when disabled/uncached/degraded (records degradation on ``ctx`` on failure).
    """
    if probs_u8 is None:
        return None
    if ctx is not None:
        if not ctx.config.wire_field_enabled:
            return None
    else:
        wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()
        if wf_mode in ("off", "0", "false", "none"):
            return None

    if bgr is None and gray is None:
        return None

    h, w = no_text_bin.shape[:2]
    try:
        from backend.recognition.wires.neural_cost import (
            NeuralWireCostOptions,
            build_neural_wire_cost_field,
        )

        sw = max(1.0, float(stroke_w or 1.8))
        cb_use = comp_body_mask
        em_use = el_masks
        if cb_use is None or em_use is None:
            solid = _fill_small_pinholes(no_text_bin, max_area=10)
            valid_gnds = [g for g in grounds if _is_valid_gnd_element(g, solid, elements)]
            cb_use, em_use, _ = _build_component_body_masks(h, w, elements, valid_gnds, solid, sw)

        bgr_in = (
            bgr
            if (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
            else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # type: ignore[arg-type]
        )
        return build_neural_wire_cost_field(
            bgr=bgr_in,
            gray=gray,
            no_text_bin=no_text_bin,
            elements=elements,
            stroke_w=sw,
            options=NeuralWireCostOptions(
                el_masks=em_use,
                probs_u8=probs_u8,
                comp_body_mask=cb_use,
                ocr_tokens=ocr_tokens,
                yolo_junctions=yolo_junctions,
                yolo_crossings=yolo_crossings,
                core_bar_mask=core_bar_mask,
                dotted_mask=dotted_mask,
            ),
        )
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s5_wires", "failed building cached neural WireCostField", exc=exc)
        else:
            _log.warning("s5_wires.build_cached_neural_cost_field: failed building cached neural WireCostField", exc_info=True)
        return None


def prune_disconnected_ext_ports(
    components: List[ComponentModel],
    comp_elements: List[Element],
    ext_port_start_idx: int,
    wire_models: Sequence[WireModel],
    trace_result: GraphTraceResult,
    labels: Optional[List[Any]] = None,
) -> Tuple[List[ComponentModel], List[Element]]:
    """Drop orphan ``ext_port`` components whose schematic pin does not touch any routed wire.

    Algorithm stage: Stage 5 / Stage 6 (Wire Tracing & Schematic Layout — Orphan Port Pruning).
    Inputs: ``components`` (``schematic_grid``), ``comp_elements``, ``ext_port_start_idx``, routed ``wire_models``, ``trace_result``, and optional ``labels`` list to prune coincident orphan net flags.
    Outputs: Filtered ``(kept_components, kept_elements)`` lists; remaps ``trace_result.comp_touches`` and ``net_to_comp_indices`` and prunes orphaned ``labels`` in place.
    """
    if ext_port_start_idx >= len(components) or not wire_models:
        return components, comp_elements

    h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for w in wire_models:
        if w.y1 == w.y2:
            h_by_y[int(w.y1)].append((min(int(w.x1), int(w.x2)), max(int(w.x1), int(w.x2))))
        elif w.x1 == w.x2:
            v_by_x[int(w.x1)].append((min(int(w.y1), int(w.y2)), max(int(w.y1), int(w.y2))))

    def _touches_wire(px: int, py: int) -> bool:
        """Return ``True`` if schematic grid point ``(px, py)`` lies within 2u of any routed H/V wire.

        Algorithm stage: Stage 5 / Stage 6 (Orphan Port Pruning — Grid Hit Test).
        Inputs: Integer schematic coordinates ``px``, ``py`` (``schematic_grid``).
        Outputs: Boolean hit-test result against indexed ``h_by_y`` and ``v_by_x`` segments.
        """
        for yy in range(py - 2, py + 3):
            for lo, hi in h_by_y.get(yy, ()):
                if lo - 2 <= px <= hi + 2:
                    return True
        for xx in range(px - 2, px + 3):
            for lo, hi in v_by_x.get(xx, ()):
                if lo - 2 <= py <= hi + 2:
                    return True
        return False

    kept_comps: List[ComponentModel] = []
    kept_els: List[Element] = []
    idx_remap: Dict[int, int] = {}
    dropped_pts: set[Tuple[int, int]] = set()
    for old_i, (c_it, el_it) in enumerate(zip(components, comp_elements)):
        if c_it.type == "ext_port" and not _touches_wire(int(c_it.x), int(c_it.y)):
            dropped_pts.add((int(c_it.x), int(c_it.y)))
            continue
        idx_remap[old_i] = len(kept_comps)
        kept_comps.append(c_it)
        kept_els.append(el_it)

    if labels is not None and dropped_pts:
        labels[:] = [
            lbl
            for lbl in labels
            if not (
                (int(lbl.x), int(lbl.y)) in dropped_pts
                and not _touches_wire(int(lbl.x), int(lbl.y))
            )
        ]

    if len(kept_comps) != len(components):
        trace_result.comp_touches = {
            idx_remap[k]: v for k, v in (trace_result.comp_touches or {}).items() if k in idx_remap
        }
        remapped_nets: Dict[str, Any] = {}
        for n, idxs in (trace_result.net_to_comp_indices or {}).items():
            if isinstance(idxs, set):
                remapped_nets[n] = {idx_remap[i] for i in idxs if i in idx_remap}
            else:
                remapped_nets[n] = [idx_remap[i] for i in idxs if i in idx_remap]
        trace_result.net_to_comp_indices = remapped_nets
    return kept_comps, kept_els


def trace_wires(
    *,
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: Sequence[Element],
    gnd_elements: Sequence[Element],
    yolo_junctions: Optional[Sequence[Any]] = None,
    yolo_crossings: Optional[Sequence[Any]] = None,
    net_flags: Optional[List[Dict[str, Any]]] = None,
    ocr_tokens: Optional[List[AnnotatedTextToken]] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    external_ports: Optional[Sequence[Any]] = None,
    promote_boundary_ports: bool = True,
    prune_unanchored_segments: bool = True,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    core_bar_mask: Optional[np.ndarray] = None,
    dotted_mask: Optional[np.ndarray] = None,
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]] = None,
    dotted_counts: Optional[Dict[str, int]] = None,
    cost_field: Optional[WireCostField] = None,
) -> GraphTraceResult:
    """Trace crossing-aware planar wire connectivity across all component and ground elements.

    Algorithm stage: Stage 5 (Hybrid Soft-Cost Wire Tracing — Stage Entrypoint).
    Inputs: ``no_text_bin`` (``work_px``), ``VectorGraph``, ``comp_elements``, ``gnd_elements``, optional prebuilt ``cost_field``, rasters, priors, net flags, and masks.
    Outputs: ``GraphTraceResult`` returned by :func:`trace_pin_connectivity`.
    """
    _ = external_ports
    return trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg,
        elements=list(comp_elements) + list(gnd_elements),
        yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings,
        net_flags=net_flags,
        ocr_tokens=ocr_tokens,
        gray=gray,
        bgr=bgr,
        promote_boundary_ports=promote_boundary_ports,
        prune_unanchored_segments=prune_unanchored_segments,
        seam_margins_px=seam_margins_px,
        core_bar_mask=core_bar_mask,
        dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks,
        dotted_counts=dotted_counts,
        cost_field=cost_field,
    )


__all__ = [
    "apply_magnetic_grouping_and_sync_taps",
    "build_cached_neural_cost_field",
    "build_rail_and_port_flags",
    "prune_disconnected_ext_ports",
    "strip_red_annotation_ink",
    "trace_wires",
]
