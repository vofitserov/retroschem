"""Token -> component association (RefDes, legend, part-number, value, and cross-family passes)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.recognition.core.types import Element
from backend.recognition.verifiers.diode import sync_diode_zener_rotation
from backend.recognition.verifiers.polarity_tta import part_number_overrides_polarity
from backend.recognition.verifiers.transistor_pins import rotation_preserving_roles
from ..vintage_library import format_frequency_hz, format_si_value, parse_crystal_frequency_hz
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .associate_cost import (
    _AssignParams,
    _AssignRow,
    _CROSS_FAMILY_FAMILY_AFFINITY,
    _CROSS_FAMILY_REFDES_PREFIX_AFFINITY,
    _CROSS_FAMILY_TYPE_AFFINITY,
    _DIODE_REFDES_LEADING_CONFUSIONS,
    _apply_orientation_affinity,
    _apply_pair_affinity,
    _assignment_pair_cost,
    _base_pair_cost,
    _belongs_to_other_unassigned_refdes,
    _build_assignment_row,
    _compatibility_weight,
    _cross_family_compatibility_weight,
    _detect_ic_pin_tokens,
    _detect_symbol_body_cc_artifacts,
    _header_label_reach,
    _is_same_number_as_res_refdes,
    _load_cross_family_tables,
    _map_anchor_to_paired_value,
    _same_family_compatibility_weight,
    _solve_global_assignment,
    _stacked_pn_near_anchor_geom,
)
from .associate_res import (
    _find_res_refdes_value_pairs,
    _guard_adjacent_cap_voltage_tokens,
    _recover_clipped_resistor_refdes,
    _resolve_contextual_rkm_subohm,
)
from .classify import _format_normalized_value, _match_part_number, classify_text_token
from .common import (
    _DIODE_TYPES,
    _TRANSISTOR_TYPES,
    _family_of,
    _get_token_extra,
    _hints_same_family,
    _median_element_span,
    _set_token_extra,
    _strip_edge_noise,
    _token_element_distance,
)
from .repair import _repair_noisy_refdes_pair


_BJT_FET_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg")
_RE_MULT_SUFFIX = r"(?i)[x×]\s*[2-6]\s*$"


def _merge_detached_multiplicity_suffixes(tokens: List[AnnotatedTextToken]) -> None:
    """Merge detached multiplicity suffixes (`x2`..`x6`) right of a part number into `raw_text`.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Mutable `tokens` list (`AnnotatedTextToken` in `work_px` or `orig_px`).
    Outputs: None (updates `pt.raw_text` and marks absorbed suffix tokens as `merged_mult`).
    """
    for pt in tokens:
        if pt.role != "part_number":
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(_RE_MULT_SUFFIX, raw_p):
            continue
        px0, _, pw, ph = pt.bbox
        px1 = px0 + pw
        best_mt: Optional[AnnotatedTextToken] = None
        best_k: Optional[str] = None
        best_dx = 105.0
        for mt in tokens:
            if mt is pt or mt.assigned_element_id is not None:
                continue
            m_mult = re.fullmatch(r"(?i)[x×]\s*([2-6])", (mt.raw_text or "").strip())
            if not m_mult:
                continue
            gap_x = mt.bbox[0] - px1
            if -16.0 <= gap_x <= best_dx and abs(mt.cy - pt.cy) <= max(28.0, 0.85 * ph):
                best_dx = max(0.0, gap_x)
                best_mt = mt
                best_k = m_mult.group(1)
        if best_mt is not None and best_k is not None:
            pt.raw_text = f"{raw_p} x{best_k}"
            best_mt.assigned_element_id = "merged_mult"

    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(_RE_MULT_SUFFIX, raw_p):
            continue
        if re.match(r"^[QD][0-9A-Za-z.:?]{0,3}\s*,\s*[QD][0-9A-Za-z.:?]{0,3}\s+", raw_p, re.IGNORECASE):
            pt.raw_text = f"{raw_p} x2"


def _link_clean_multi_refdes_headers(tokens: List[AnnotatedTextToken]) -> None:
    """Link standalone `multi_refdes` headers (e.g. `'Q1, Q2'`) to their adjacent `part_number`.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Mutable `tokens` list (`AnnotatedTextToken`).
    Outputs: None (copies `mt.refdes_list` onto the matched `part_number` token in place).
    """
    for mt in tokens:
        if mt.role != "multi_refdes" or len(mt.refdes_list) < 2:
            continue
        if any(
            pt.role == "part_number"
            and pt.refdes_list == mt.refdes_list
            and math.hypot(pt.cx - mt.cx, pt.cy - mt.cy) <= 160.0
            for pt in tokens
        ):
            continue
        best_pt: Optional[AnnotatedTextToken] = None
        best_rank = float("inf")
        mx0, my0, mw, mh = mt.bbox
        mx1, my1 = mx0 + mw, my0 + mh
        for pt in tokens:
            if pt.role != "part_number" or len(pt.refdes_list) >= 2:
                continue
            if not _hints_same_family(mt.comp_hint, pt.comp_hint):
                continue
            px0, py0, pw, ph = pt.bbox
            dx, dy = pt.cx - mt.cx, pt.cy - mt.cy
            gap_y = py0 - my1
            is_stacked = (
                abs(dx) <= max(125.0, 0.65 * (mw + pw))
                and -16.0 <= gap_y <= max(65.0, 1.5 * ph)
                and -16.0 <= dy <= max(80.0, 1.8 * ph + 0.5 * mh)
            )
            gap_x = px0 - mx1
            is_inline = (
                -16.0 <= gap_x <= max(105.0, 1.8 * ph)
                and abs(dy) <= max(36.0, 0.75 * ph)
            )
            if not (is_stacked or is_inline):
                continue
            rank_d = max(0.0, gap_x) + 0.35 * abs(dy) if is_inline else max(0.0, gap_y) + 0.35 * abs(dx)
            if rank_d < best_rank:
                best_rank = rank_d
                best_pt = pt
        if best_pt is not None:
            best_pt.refdes_list = list(mt.refdes_list)
            if best_pt.comp_hint:
                mt.comp_hint = best_pt.comp_hint


def _best_noisy_pair_match(
    pt: AnnotatedTextToken,
    candidates: Sequence[Tuple[float, float, str]],
    *,
    max_dist: float = 140.0,
) -> List[str]:
    """Find the closest compatible repaired RefDes pair header near a `part_number` token.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Target `pt` (`part_number` token), candidate `(cx, cy, raw_text)` tuples, and `max_dist` px.
    Outputs: Repaired RefDes list (length >= 2) for the nearest match, or `[]`.
    """
    best_refs: List[str] = []
    best_d = max_dist
    for cx, cy, raw in candidates:
        d = math.hypot(pt.cx - cx, pt.cy - cy)
        if d >= best_d:
            continue
        refs, rhint = _repair_noisy_refdes_pair(raw)
        if len(refs) >= 2 and _hints_same_family(rhint, pt.comp_hint):
            best_d = d
            best_refs = refs
    return best_refs


def _link_noisy_pair_headers(tokens: List[AnnotatedTextToken]) -> None:
    """Link noisy vintage pair/range headers (single box or adjacent fragments) to a `part_number`.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Mutable `tokens` list (`AnnotatedTextToken`).
    Outputs: None (populates `pt.refdes_list` on matched `part_number` tokens in place).
    """
    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        pw = pt.bbox[2]
        above_left = [
            ht
            for ht in tokens
            if ht is not pt
            and ht.role not in ("part_number", "value", "net")
            and (
                (abs(pt.cx - ht.cx) <= max(135.0, 0.75 * pw + 55.0) and -14.0 <= (pt.cy - ht.cy) <= 76.0)
                or (-14.0 <= (pt.cx - ht.cx) <= max(145.0, 0.75 * pw + 75.0) and abs(pt.cy - ht.cy) <= 30.0)
            )
        ]
        if not above_left:
            continue

        best_refs = _best_noisy_pair_match(
            pt, [(ht.cx, ht.cy, ht.raw_text or ht.text) for ht in above_left]
        )
        if not best_refs and len(above_left) >= 2:
            ordered = sorted(above_left, key=lambda t: t.cx)
            pairs = [
                (
                    0.5 * (ta.cx + tb.cx),
                    0.5 * (ta.cy + tb.cy),
                    f"{(ta.raw_text or ta.text).strip()} {(tb.raw_text or tb.text).strip()}",
                )
                for i, ta in enumerate(ordered)
                for tb in ordered[i + 1 :]
                if abs(ta.cy - tb.cy) <= 22.0
                and -10.0 <= tb.bbox[0] - (ta.bbox[0] + ta.bbox[2]) <= 65.0
            ]
            best_refs = _best_noisy_pair_match(pt, pairs)

        if best_refs:
            pt.refdes_list = best_refs


def _link_single_refdes_callout_headers(tokens: List[AnnotatedTextToken]) -> None:
    """Link a single-device `refdes` sitting above or left of an unlinked `part_number` callout.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Mutable `tokens` list (`AnnotatedTextToken`).
    Outputs: None (sets `pt.refdes_list = [best_rt.text]` on matched callout tokens in place).
    """
    for pt in tokens:
        if pt.role != "part_number" or pt.refdes_list:
            continue
        pt_scale = max(1.0, min(3.0, float(pt.bbox[3]) / 36.0))
        best_rt: Optional[AnnotatedTextToken] = None
        best_d = 105.0 * pt_scale
        pt_fam = _family_of(pt.comp_hint)
        px0, _, _, ph = pt.bbox
        for rt in tokens:
            if rt.role != "refdes":
                continue
            same_fam = _hints_same_family(rt.comp_hint, pt.comp_hint) or (
                rt.text.upper().startswith("Q") and pt_fam in ("ic", "opamp")
            )
            if not same_fam:
                continue
            dx, dy = pt.cx - rt.cx, pt.cy - rt.cy
            d = math.hypot(dx, dy)
            rx0, _, rw, rh = rt.bbox
            gap_x_inline = px0 - (rx0 + rw)
            is_inline_edge = (
                -16.0 * pt_scale <= gap_x_inline <= max(115.0, 1.5 * max(ph, rh))
                and abs(dy) <= max(30.0 * pt_scale, 0.75 * max(ph, rh))
            )
            eff_d = (max(0.0, gap_x_inline) + 0.35 * abs(dy)) if is_inline_edge else d
            if is_inline_edge or (
                d < best_d
                and (
                    (abs(dx) <= 105.0 * pt_scale and -12.0 * pt_scale <= dy <= 68.0 * pt_scale)
                    or (-12.0 * pt_scale <= dx <= 115.0 * pt_scale and abs(dy) <= 30.0 * pt_scale)
                )
            ):
                if eff_d < best_d:
                    best_d = eff_d
                    best_rt = rt
        if best_rt is not None:
            pt.refdes_list = [best_rt.text]


def _link_stacked_multi_refdes(tokens: List[AnnotatedTextToken]) -> None:
    """Link multiplicity suffixes, multi-RefDes, noisy pair headers, and single callouts to part numbers.

    Stage: Stage 7 (Semantic Labeling — Multi-Device Callout Linking).
    Inputs: Mutable `tokens` list (`AnnotatedTextToken`).
    Outputs: None (mutates companion `part_number` tokens' `raw_text` and `refdes_list` in place).
    """
    _merge_detached_multiplicity_suffixes(tokens)
    _link_clean_multi_refdes_headers(tokens)
    _link_noisy_pair_headers(tokens)
    _link_single_refdes_callout_headers(tokens)


_TransitionGuard = Callable[[Element, str, str], bool]


def _guard_always(_el: Element, _old: str, _hint: str) -> bool:
    """Unconditionally approve a declarative component-type transition entry.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition Table).
    Inputs: Element `_el`, prior type `_old`, and target type `_hint`.
    Outputs: Always returns `True`.
    """
    return True


def _guard_bjt_polarity(el: Element, old: str, hint: str) -> bool:
    """Check whether a part-number hint may flip BJT polarity (`npn <-> pnp`) over pixel TTA votes.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition Table).
    Inputs: BJT `el` (`Element`), current type `old`, and part-number `hint`.
    Outputs: `True` when `part_number_overrides_polarity` approves the polarity change.
    """
    return part_number_overrides_polarity(el.polarity, old, hint)


def _guard_non_triangle_ic(el: Element, _old: str, _hint: str) -> bool:
    """Prevent triangular op-amp symbols from being downgraded to rectangular `ic` by part numbers.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition Table).
    Inputs: Element `el` (with optional `el.ic.ic_shape` / `vector_evidence["ic_shape"]`), `_old`, `_hint`.
    Outputs: `True` unless the symbol's detected outline shape is `'triangle'`.
    """
    shape = (el.ic.ic_shape if el.ic is not None else None) or (el.vector_evidence or {}).get("ic_shape") or ""
    return str(shape).lower() != "triangle"


def _guard_not_verified_dual_gate(el: Element, _old: str, _hint: str) -> bool:
    """Prevent visually verified 4-pin dual-gate MOSFETs from downgrading to 3-pin transistors.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition Table).
    Inputs: Element `el` (with optional `vector_evidence["dual_gate_verified"]`), `_old`, `_hint`.
    Outputs: `False` when `el` is visually confirmed as a 4-pin dual-gate MOSFET; else `True`.
    """
    return not bool((el.vector_evidence or {}).get("dual_gate_verified", False))


_COMP_TYPE_TRANSITIONS: Dict[Tuple[str, str, str], _TransitionGuard] = {
    **{
        ("part_number", old, hint): (
            _guard_not_verified_dual_gate
            if old == "nmos_dg"
            else (_guard_bjt_polarity if {old, hint} == {"npn", "pnp"} else _guard_always)
        )
        for old in _TRANSISTOR_TYPES
        for hint in _TRANSISTOR_TYPES
        if old != hint
    },
    ("part_number", "diode", "zener"): _guard_always,
    ("part_number", "zener", "diode"): _guard_always,
    ("part_number", "opamp", "opamp2"): _guard_always,
    ("part_number", "ic", "opamp2"): _guard_always,
    ("part_number", "ic", "opamp"): _guard_always,
    ("part_number", "opamp2", "opamp"): _guard_always,
    ("part_number", "opamp", "ic"): _guard_non_triangle_ic,
    ("part_number", "opamp2", "ic"): _guard_non_triangle_ic,
    ("refdes", "res", "varres"): _guard_always,
    ("refdes", "cap", "varcap"): _guard_always,
    ("refdes", "diode", "zener"): _guard_always,
    ("refdes", "ind", "antenna"): _guard_always,
    ("refdes", "npn", "njf"): _guard_always,
    ("refdes", "pnp", "njf"): _guard_always,
    ("refdes", "npn", "nmos"): _guard_always,
    ("refdes", "pnp", "nmos"): _guard_always,
    ("refdes", "npn", "nmos_dg"): _guard_always,
    ("refdes", "pnp", "nmos_dg"): _guard_always,
    ("value", "diode", "zener"): _guard_always,
    ("value", "cap", "polcap"): _guard_always,
    ("value", "voltage", "polcap"): _guard_always,
}

_CROSS_FAMILY_TARGET_TYPES: FrozenSet[str] = frozenset({
    "polcap", "cap", "varcap", "res", "varres", "diode", "zener",
    "ind", "npn", "pnp", "njf", "pjf", "opamp",
})


def apply_comp_type_transition(
    el: Element,
    new_type: str,
    *,
    preserve_transistor_roles: bool = False,
) -> bool:
    """Apply a component-type change while preserving diode/zener and optional transistor pin roles.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition).
    Inputs: Mutable `el` (`Element`), target `new_type`, and `preserve_transistor_roles` flag.
    Outputs: `True` if `el.comp_type` changed (recording `el.labels.type_refined_from`), else `False`.
    """
    old = el.comp_type
    if not new_type or new_type == old:
        return False
    lbl = el.ensure_labels()
    if lbl.type_refined_from is None:
        lbl.type_refined_from = old
    if old in _DIODE_TYPES and new_type in _DIODE_TYPES:
        sync_diode_zener_rotation(el, new_type)
    elif preserve_transistor_roles and old in _TRANSISTOR_TYPES and new_type in _TRANSISTOR_TYPES:
        el.rotation = rotation_preserving_roles(old, el.rotation, new_type)
        el.comp_type = new_type
    else:
        el.comp_type = new_type
    return True


def _refine_comp_type_from_evidence(
    el: Element,
    hint: Optional[str],
    source: str,
    *,
    preserve_transistor_roles: bool = False,
) -> bool:
    """Refine `el.comp_type` when OCR evidence satisfies the guarded transition table.

    Stage: Stage 3 & Stage 7 (Semantic Labeling — Component Type Transition).
    Inputs: Mutable `el` (`Element`), OCR `hint`, evidence `source` (`'part_number'|'refdes'|'value'|'cross_family'`),
        and `preserve_transistor_roles` flag.
    Outputs: `True` if `el.comp_type` was refined, else `False`.
    """
    old = el.comp_type
    if not hint or hint == old or old in ("gnd", "ext_port"):
        return False
    if source == "cross_family":
        allowed = hint in _CROSS_FAMILY_TARGET_TYPES
    else:
        guard = _COMP_TYPE_TRANSITIONS.get((source, old, hint))
        allowed = guard is not None and guard(el, old, hint)
    return apply_comp_type_transition(el, hint, preserve_transistor_roles=preserve_transistor_roles) if allowed else False


def _apply_part_number_to_element(
    el: Element,
    tok: AnnotatedTextToken,
    *,
    shared_legend: Optional[str] = None,
) -> None:
    """Attach a `part_number` token to `el`, refine its type, and record SPICE/legend metadata.

    Stage: Stage 7 (Semantic Labeling — Part-Number Attachment).
    Inputs: Mutable `el` (`Element`), `tok` (`AnnotatedTextToken`), and optional `shared_legend` string.
    Outputs: None (mutates `el.part_number`, `el.comp_type`, and `el.labels` in place).
    """
    el.part_number = tok.text
    _refine_comp_type_from_evidence(el, tok.comp_hint, source="part_number")

    lbl = el.ensure_labels()
    pn_match = _match_part_number(tok.text)
    if pn_match and pn_match[2]:
        lbl.spice_model = pn_match[2]
    if shared_legend:
        lbl.shared_legend = shared_legend

    if lbl.token_roles is None:
        lbl.token_roles = []
    if "part_number" not in lbl.token_roles:
        lbl.token_roles.append("part_number")


@dataclass
class _AnnotateCtx:
    """Shared state threaded through the association passes of `annotate_elements_with_ocr`."""

    elements: List[Element]
    tokens: List[AnnotatedTextToken]
    search_radius: float
    med_span: float
    is_large_sheet_cluster: bool
    stage_res_refdes_context: Optional[Sequence[Tuple[float, float, int, str]]]
    val_excluded_tok_ids: Set[int]
    refdes_anchor: Dict[str, AnnotatedTextToken] = field(default_factory=dict)
    assigned_scores: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def is_single_stage(self) -> bool:
        """Return whether the current solve covers a standalone single-stage schematic (`<= 85` elements).

        Stage: Stage 7 (Semantic Labeling — Association Context).
        Inputs: Instance `is_large_sheet_cluster` and `elements` count.
        Outputs: `True` for single-stage tiles, `False` for large-sheet clusters.
        """
        return (not self.is_large_sheet_cluster) and (len(self.elements) <= 85)


def _add_token_role(el: Element, role: str) -> None:
    """Append a matched OCR token role tag onto `el.labels.token_roles` without duplicates.

    Stage: Stage 7 (Semantic Labeling — Provenance Tracking).
    Inputs: `el` (`Element`) and `role` string (`'refdes'`, `'value'`, `'part_number'`).
    Outputs: None (mutates `el.labels.token_roles` in place).
    """
    lbl = el.ensure_labels()
    if lbl.token_roles is None:
        lbl.token_roles = []
    if role not in lbl.token_roles:
        lbl.token_roles.append(role)


def _auto_scale_search_radius(
    elements: List[Element], search_radius: float, is_large_sheet_cluster: bool
) -> float:
    """Scale the OCR association search radius continuously with median non-IC symbol span.

    Stage: Stage 7 (Semantic Labeling — Search Radius Calibration).
    Inputs: `elements` list, base `search_radius` in px, and `is_large_sheet_cluster` flag.
    Outputs: Effective float search radius in pixels (clamped up to `340.0` px on standalone tiles).
    """
    if not is_large_sheet_cluster and elements and search_radius <= 100.0:
        non_ic_spans = [
            float(max(el.bbox[2], el.bbox[3]))
            for el in elements
            if el.comp_type not in ("ic", "transformer", "gnd", "opamp", "opamp2")
            and max(el.bbox[2], el.bbox[3]) > 0
        ]
        if len(non_ic_spans) >= 4:
            med_span = float(np.median(non_ic_spans))
            search_radius = max(search_radius, min(340.0, 2.80 * med_span))
    return search_radius


def _suppress_dc_voltage_callouts(
    elements: List[Element], tokens: List[AnnotatedTextToken]
) -> None:
    """Demote DC bias voltage annotations near active devices so they do not label passive parts.

    Stage: Stage 7 (Semantic Labeling — Pre-Pass Token Filtering).
    Inputs: `elements` and mutable `tokens` list in shared pixel coordinates.
    Outputs: None (demotes qualifying `dc_voltage_callout` tokens to `role="other"` in place).
    """
    volt_zener_els = [el for el in elements if el.comp_type in ("voltage", "zener")]
    ic_bjt_els = [
        el
        for el in elements
        if el.comp_type in ("ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg")
    ]
    for tok in tokens:
        if tok.role == "value" and _get_token_extra(tok).get("dc_voltage_callout"):
            d_vz = min((_token_element_distance(tok, e)[0] for e in volt_zener_els), default=1e9)
            d_act = min((_token_element_distance(tok, e)[0] for e in ic_bjt_els), default=1e9)
            if d_vz > 38.0 or d_act < d_vz:
                tok.role = "other"
                tok.comp_hint = None
                _set_token_extra(tok, {"dc_voltage_note": True})


def _pass1_assign_refdes(ctx: _AnnotateCtx) -> None:
    """Assign single-device RefDes tokens globally via Hungarian matching with value-pair affinity.

    Stage: Stage 7 (Semantic Labeling — Pass 1: RefDes Assignment).
    Inputs: `ctx` (`_AnnotateCtx` holding elements, tokens, search radius, and anchor maps).
    Outputs: None (mutates matched elements' `refdes`/`labels`/`comp_type` and `ctx.refdes_anchor`).
    """
    elements, tokens = ctx.elements, ctx.tokens
    ref_to_val_pair, _ = _find_res_refdes_value_pairs(
        tokens,
        allow_assigned_refdes=False,
        search_radius=ctx.search_radius,
        include_caps=True,
        excluded_token_ids=ctx.val_excluded_tok_ids,
    )
    single_ref_toks = [
        t for t in tokens
        if t.role == "refdes" and t.assigned_element_id is None
    ]
    ref_matches = _solve_global_assignment(
        elements,
        single_ref_toks,
        search_radius=ctx.search_radius,
        paired_partner_map=ref_to_val_pair,
        is_value_pass=False,
    )
    for el_idx, tok_idx, _ in ref_matches:
        el = elements[el_idx]
        tok = single_ref_toks[tok_idx]
        el.refdes = tok.text
        tok.assigned_element_id = el.id
        ctx.refdes_anchor[el.id] = tok
        ctx.assigned_scores[el.id].append(tok.score)

        info = classify_text_token(tok.raw_text)
        orig_ref = info.get("orig_refdes")
        if orig_ref and orig_ref.upper() != tok.text.upper():
            el.ensure_labels().orig_refdes = orig_ref
        elif tok.raw_text.strip().upper() != tok.text.upper():
            raw_clean = _strip_edge_noise(tok.raw_text)
            if raw_clean and raw_clean.upper() != tok.text.upper():
                el.ensure_labels().orig_refdes = raw_clean

        _add_token_role(el, "refdes")
        _refine_comp_type_from_evidence(el, tok.comp_hint, source="refdes")


def _pass1b_recover_refdes(ctx: _AnnotateCtx) -> None:
    """Recover clipped resistor RefDes, post-Pass-1 sub-ohm RKM values, and confused diode RefDes.

    Stage: Stage 7 (Semantic Labeling — Pass 1b: RefDes Recovery).
    Inputs: `ctx` (`_AnnotateCtx` updated by Pass 1).
    Outputs: None (mutates elements, tokens, and `ctx.refdes_anchor` / `ctx.assigned_scores`).
    """
    _recover_clipped_resistor_refdes(
        ctx.elements,
        ctx.tokens,
        search_radius=ctx.search_radius,
        refdes_anchor=ctx.refdes_anchor,
        assigned_scores=ctx.assigned_scores,
        stage_context=ctx.stage_res_refdes_context,
        blocked_token_ids=ctx.val_excluded_tok_ids,
        med_span=ctx.med_span,
    )
    _resolve_contextual_rkm_subohm(
        ctx.elements,
        ctx.tokens,
        search_radius=ctx.search_radius,
        stage_context=ctx.stage_res_refdes_context,
        after_pass1=True,
        med_span=ctx.med_span,
    )
    _recover_confused_diode_refdes(ctx)


def _recover_confused_diode_refdes(ctx: _AnnotateCtx) -> None:
    """Recover diode/zener RefDes whose leading `'D'` was misread as `'0'` or `'O'` by OCR.

    Stage: Stage 7 (Semantic Labeling — Pass 1b: Confused Diode RefDes Recovery).
    Inputs: `ctx` (`_AnnotateCtx` with unassigned `'other'` tokens and unlabeled diodes).
    Outputs: None (assigns repaired `'D...'` RefDes and records `orig_refdes` in place).
    """
    elements, tokens = ctx.elements, ctx.tokens
    used_refs_upper = {e.refdes.upper() for e in elements if e.refdes}
    has_zero_padded_refs = any(
        bool(re.fullmatch(r"[A-Z]{1,2}0[1-9][A-Z]?", (e.refdes or "").upper())) for e in elements if e.refdes
    )
    other_els = [e for e in elements if e.comp_type not in _DIODE_TYPES and e.comp_type != "gnd"]
    max_dist = ctx.search_radius * 0.80
    for el in elements:
        if el.comp_type not in _DIODE_TYPES or el.refdes is not None:
            continue
        best_tok: Optional[AnnotatedTextToken] = None
        best_ref: Optional[str] = None
        best_dist = max_dist
        for tok in tokens:
            if tok.assigned_element_id is not None or tok.role != "other" or tok.score < 0.50:
                continue
            ext = _get_token_extra(tok)
            if ext.get("dc_voltage_note") or ext.get("is_red_ink") or ext.get("cap_voltage_rating_fragment"):
                continue
            t_up = (tok.text or "").strip().upper()
            if len(t_up) < 2 or t_up[0] not in _DIODE_REFDES_LEADING_CONFUSIONS:
                continue
            body = t_up[1:]
            if t_up[0] == "0":
                valid_body = bool(re.fullmatch(r"[1-9]\d{1,2}[A-Z]?", body)) or (
                    has_zero_padded_refs and bool(re.fullmatch(r"0[1-9][A-Z]?", body))
                )
            else:
                valid_body = bool(re.fullmatch(r"[1-9]\d{0,2}[A-Z]?", body))
            if not valid_body:
                continue
            cand_ref = f"D{body}"
            if cand_ref in used_refs_upper:
                continue
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce >= best_dist:
                continue
            if any(_token_element_distance(tok, oe)[0] < 0.70 * d_ce for oe in other_els):
                continue
            best_dist = d_ce
            best_tok = tok
            best_ref = cand_ref
        if best_tok is not None and best_ref is not None:
            el.refdes = best_ref
            el.ensure_labels().orig_refdes = best_tok.raw_text
            best_tok.assigned_element_id = el.id
            ctx.refdes_anchor[el.id] = best_tok
            ctx.assigned_scores[el.id].append(best_tok.score)
            used_refs_upper.add(best_ref.upper())


def _bind_named_legend_refs(
    ctx: _AnnotateCtx, pn_tok: AnnotatedTextToken, target_refs: List[str]
) -> Tuple[List[Element], List[str], List[AnnotatedTextToken]]:
    """Bind a shared multi-device legend to elements whose assigned RefDes matches `target_refs`.

    Stage: Stage 7 (Semantic Labeling — Pass 2a: Shared Legend Named Binding).
    Inputs: `ctx` (`_AnnotateCtx`), shared `pn_tok` (`part_number`), and `target_refs` list.
    Outputs: Tuple `(matched_elements, remaining_unmatched_refs, single_pn_tokens)`.
    """
    elements, tokens, search_radius = ctx.elements, ctx.tokens, ctx.search_radius
    matched_els: List[Element] = []
    remaining_refs: List[str] = []
    legend_name_radius = max(search_radius * 8.5, 820.0) if ctx.is_single_stage else max(search_radius * 2.4, 240.0)
    single_pn_all = [
        t for t in tokens
        if t.role == "part_number" and len(t.refdes_list) < 2 and t.assigned_element_id is None
    ]
    for r_name in target_refs:
        best_el: Optional[Element] = None
        best_d = legend_name_radius
        for el in elements:
            if el.refdes and el.refdes.upper() == r_name.upper():
                if _compatibility_weight(pn_tok, el) is None:
                    continue
                d_ce, _, _ = _token_element_distance(pn_tok, el)
                if d_ce > best_d:
                    continue
                has_closer_local_pn = any(
                    _compatibility_weight(spn, el) is not None
                    and _token_element_distance(spn, el)[0] + 15.0 < d_ce
                    for spn in single_pn_all
                )
                if has_closer_local_pn:
                    continue
                best_d = d_ce
                best_el = el
        if best_el is not None:
            matched_els.append(best_el)
        else:
            remaining_refs.append(r_name)
    return matched_els, remaining_refs, single_pn_all


def _bind_unnamed_legend_refs(
    ctx: _AnnotateCtx,
    pn_tok: AnnotatedTextToken,
    matched_els: List[Element],
    remaining_refs: List[str],
    single_pn_all: List[AnnotatedTextToken],
) -> None:
    """Bind remaining shared-legend RefDes names to nearest compatible unlabeled elements.

    Stage: Stage 7 (Semantic Labeling — Pass 2b: Shared Legend Proximity Binding).
    Inputs: `ctx`, shared `pn_tok`, mutable `matched_els`, `remaining_refs`, and `single_pn_all`.
    Outputs: None (stamps missing `el.refdes` in reading order and appends to `matched_els`).
    """
    search_radius = ctx.search_radius
    legend_radius = max(search_radius * 5.8, 560.0) if ctx.is_single_stage else max(search_radius * 2.2, 210.0)
    cands: List[Tuple[float, Element]] = []
    already_ids = {m.id for m in matched_els}
    for el in ctx.elements:
        if el.id in already_ids or el.part_number is not None:
            continue
        if el.refdes is not None and el.refdes.upper() not in {r.upper() for r in remaining_refs}:
            continue
        compat = _compatibility_weight(pn_tok, el)
        if compat is None:
            continue
        d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
        if d_ce <= legend_radius:
            has_closer_other_pn = any(
                spn is not pn_tok
                and _compatibility_weight(spn, el) is not None
                and _token_element_distance(spn, el)[0] + 25.0 < d_ce
                for spn in single_pn_all
            )
            if has_closer_other_pn:
                continue
            cands.append((geom_d * compat, el))
    cands.sort(key=lambda x: x[0])
    chosen = [el for _, el in cands[: len(remaining_refs)]]
    chosen.sort(key=lambda e: (int(e.cy // 35), e.cx))
    for el, r_name in zip(chosen, remaining_refs):
        if el.refdes is None:
            el.refdes = r_name
            _add_token_role(el, "refdes")
        matched_els.append(el)


def _pass2_shared_multi_device_legends(ctx: _AnnotateCtx) -> None:
    """Assign shared multi-device part-number legends (`Q1, Q2 2SK30AW`, etc.) on single-stage tiles.

    Stage: Stage 7 (Semantic Labeling — Pass 2: Shared Multi-Device Legends).
    Inputs: `ctx` (`_AnnotateCtx`; skipped when `is_large_sheet_cluster` is True).
    Outputs: None (attaches shared part numbers and `shared_refdes_group` metadata in place).
    """
    if ctx.is_large_sheet_cluster:
        return
    tokens = ctx.tokens
    shared_pn_toks = [
        t for t in tokens
        if t.role == "part_number" and len(t.refdes_list) >= 2 and t.assigned_element_id is None
    ]
    for pn_tok in shared_pn_toks:
        target_refs = list(pn_tok.refdes_list)
        matched_els, remaining_refs, single_pn_all = _bind_named_legend_refs(ctx, pn_tok, target_refs)
        if remaining_refs:
            _bind_unnamed_legend_refs(ctx, pn_tok, matched_els, remaining_refs, single_pn_all)

        if matched_els:
            ids_str = ",".join(e.id for e in matched_els)
            pn_tok.assigned_element_id = ids_str
            for mt in tokens:
                if mt.role == "multi_refdes" and mt.refdes_list == pn_tok.refdes_list and mt.assigned_element_id is None:
                    mt.assigned_element_id = ids_str
            for el in matched_els:
                _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                el.ensure_labels().shared_refdes_group = list(target_refs)
                ctx.assigned_scores[el.id].append(pn_tok.score)


def _pass2_multiplicity_part_numbers(ctx: _AnnotateCtx) -> None:
    """Propagate multiplicity-tagged part numbers (`x2`..`x6`) to the nearest compatible devices.

    Stage: Stage 7 (Semantic Labeling — Pass 2: Multiplicity Part-Number Legends).
    Inputs: `ctx` (`_AnnotateCtx`; skipped when `is_large_sheet_cluster` is True).
    Outputs: None (attaches part numbers and marks tokens assigned in place).
    """
    if ctx.is_large_sheet_cluster:
        return
    elements, tokens, search_radius = ctx.elements, ctx.tokens, ctx.search_radius
    all_unassigned_pns = [
        t for t in tokens
        if t.role == "part_number" and t.assigned_element_id is None
    ]
    mult_pn_toks = [
        t for t in all_unassigned_pns
        if len(t.refdes_list) < 2
        and re.search(_RE_MULT_SUFFIX, (t.raw_text or "").strip())
    ]
    for pn_tok in mult_pn_toks:
        m_cnt = re.search(r"(?i)[x×]\s*([2-6])\s*$", (pn_tok.raw_text or "").strip())
        if not m_cnt:
            continue
        target_n = int(m_cnt.group(1))
        mult_radius = max(search_radius * 8.5, 820.0) if ctx.is_single_stage else max(search_radius * 2.2, 230.0)
        cands: List[Tuple[float, Element]] = []
        for el in elements:
            if el.part_number is not None:
                continue
            compat = _compatibility_weight(pn_tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
            if d_ce > mult_radius:
                continue
            has_closer_other_pn = any(
                other_pn is not pn_tok
                and other_pn.text.upper() != pn_tok.text.upper()
                and _compatibility_weight(other_pn, el) is not None
                and _token_element_distance(other_pn, el)[0] + 25.0 < d_ce
                for other_pn in all_unassigned_pns
            )
            if has_closer_other_pn:
                continue
            cands.append((geom_d * compat, el))
        cands.sort(key=lambda x: x[0])
        chosen = [el for _, el in cands[:target_n]]
        if chosen:
            pn_tok.assigned_element_id = ",".join(e.id for e in chosen)
            for el in chosen:
                _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                ctx.assigned_scores[el.id].append(pn_tok.score)


def _find_callout_target(ctx: _AnnotateCtx, pn_tok: AnnotatedTextToken) -> Optional[Element]:
    """Locate the unique compatible element referenced by a single-device callout part number.

    Stage: Stage 7 (Semantic Labeling — Pass 2: Single-Device Callouts).
    Inputs: `ctx` (`_AnnotateCtx`) and callout `pn_tok` carrying a 1-item `refdes_list`.
    Outputs: Matched `Element` (stamping its missing RefDes if inferred uniquely), or `None`.
    """
    elements = ctx.elements
    r_name = pn_tok.refdes_list[0].upper()
    ref_hits = [
        el for el in elements
        if el.part_number is None
        and el.refdes and el.refdes.upper() == r_name
        and _compatibility_weight(pn_tok, el) is not None
    ]
    target_el: Optional[Element] = None
    if len(ref_hits) == 1:
        if _token_element_distance(pn_tok, ref_hits[0])[0] <= 580.0:
            target_el = ref_hits[0]
    elif len(ref_hits) > 1:
        ref_hits.sort(key=lambda e: _token_element_distance(pn_tok, e)[0])
        if _token_element_distance(pn_tok, ref_hits[0])[0] <= 260.0:
            target_el = ref_hits[0]
    else:
        compat_els = [
            el for el in elements
            if el.part_number is None
            and el.refdes is None
            and _compatibility_weight(pn_tok, el) is not None
            and _token_element_distance(pn_tok, el)[0] <= 520.0
        ]
        if len(compat_els) == 1:
            target_el = compat_els[0]
            target_el.refdes = pn_tok.refdes_list[0]
            _add_token_role(target_el, "refdes")
    return target_el


def _pass2_single_device_callouts(ctx: _AnnotateCtx) -> None:
    """Attach whitespace single-device callout legends (`Q3 2SC945A`) on single-stage schematics.

    Stage: Stage 7 (Semantic Labeling — Pass 2: Single-Device Callouts).
    Inputs: `ctx` (`_AnnotateCtx`; active only when `ctx.is_single_stage` is True).
    Outputs: None (attaches matched callout part numbers and updates `assigned_scores` in place).
    """
    if not ctx.is_single_stage:
        return
    callout_pn_toks = [
        t for t in ctx.tokens
        if t.role == "part_number" and len(t.refdes_list) == 1 and t.assigned_element_id is None
    ]
    for pn_tok in callout_pn_toks:
        target_el = _find_callout_target(ctx, pn_tok)
        if target_el is not None:
            pn_tok.assigned_element_id = target_el.id
            _apply_part_number_to_element(target_el, pn_tok, shared_legend=pn_tok.raw_text)
            ctx.assigned_scores[target_el.id].append(pn_tok.score)


def _pass3_assign_part_numbers(
    ctx: _AnnotateCtx, unassigned_refs: List[AnnotatedTextToken]
) -> None:
    """Assign single-device part-number tokens globally using Hungarian cost minimization.

    Stage: Stage 7 (Semantic Labeling — Pass 3: Part-Number Assignment).
    Inputs: `ctx` (`_AnnotateCtx`) and list of still-unassigned RefDes tokens `unassigned_refs`.
    Outputs: None (attaches part numbers, refines types, and records confidence scores in place).
    """
    elements = ctx.elements
    single_pn_toks = [
        t for t in ctx.tokens
        if t.role == "part_number"
        and t.assigned_element_id is None
        and (
            (not ctx.is_large_sheet_cluster)
            or (
                len(t.refdes_list) < 2
                and not re.search(_RE_MULT_SUFFIX, (t.raw_text or "").strip())
            )
        )
    ]
    already_has_pn = {el.id for el in elements if el.part_number is not None}
    pn_matches = _solve_global_assignment(
        elements,
        single_pn_toks,
        search_radius=ctx.search_radius * 1.15,
        anchor_tokens=ctx.refdes_anchor,
        blocked_element_ids=already_has_pn,
        unassigned_refdes=unassigned_refs,
    )
    for el_idx, tok_idx, _ in pn_matches:
        el = elements[el_idx]
        tok = single_pn_toks[tok_idx]
        tok.assigned_element_id = el.id
        _apply_part_number_to_element(el, tok)
        ctx.assigned_scores[el.id].append(tok.score)


def _pass3_margin_bjt_part_numbers(ctx: _AnnotateCtx) -> List[Tuple[float, float]]:
    """Assign distant high-confidence margin BJT/FET part-number callouts after Pass 3.

    Stage: Stage 7 (Semantic Labeling — Pass 3: Margin BJT/FET Fallback).
    Inputs: `ctx` (`_AnnotateCtx` post-Pass-3).
    Outputs: Updated list of `(cx, cy)` locations of all assigned part-number tokens.
    """
    tokens = ctx.tokens
    assigned_pn_locs = [
        (t.cx, t.cy)
        for t in tokens
        if t.role == "part_number" and t.assigned_element_id is not None
    ]
    alt_dx = max(0.78 * ctx.search_radius, 1.50 * ctx.med_span)
    alt_dy = max(0.74 * ctx.search_radius, 1.45 * ctx.med_span)
    min_espan = max(0.55 * ctx.search_radius, 1.25 * ctx.med_span)
    passive_cnt = sum(
        1 for e in ctx.elements if e.comp_type in ("res", "varres", "cap", "polcap", "varcap", "diode", "zener")
    )
    if passive_cnt < 3:
        min_espan = 0.55 * ctx.search_radius

    for pn_tok in tokens:
        if (
            pn_tok.role != "part_number"
            or pn_tok.assigned_element_id is not None
            or pn_tok.comp_hint not in _BJT_FET_TYPES
            or pn_tok.score < 0.85
        ):
            continue
        if ctx.is_large_sheet_cluster and (
            len(pn_tok.refdes_list) >= 2
            or bool(re.search(_RE_MULT_SUFFIX, (pn_tok.raw_text or "").strip()))
        ):
            continue
        if any(abs(pn_tok.cx - ax) <= alt_dx and 0.0 < (pn_tok.cy - ay) <= alt_dy for ax, ay in assigned_pn_locs):
            continue
        best_bjt: Optional[Element] = None
        best_d = 1e9
        for el in ctx.elements:
            if el.part_number is not None or el.comp_type not in _BJT_FET_TYPES:
                continue
            espan = float(max(el.bbox[2], el.bbox[3]))
            if espan < min_espan or _compatibility_weight(pn_tok, el) is None:
                continue
            max_r = min(4.2 * ctx.search_radius, 4.4 * espan)
            d_ce, _, _ = _token_element_distance(pn_tok, el)
            if d_ce > max_r or abs(el.cx - pn_tok.cx) > 1.85 * espan:
                continue
            if d_ce < best_d:
                best_d = d_ce
                best_bjt = el
        if best_bjt is not None:
            pn_tok.assigned_element_id = best_bjt.id
            _apply_part_number_to_element(best_bjt, pn_tok)
            ctx.assigned_scores[best_bjt.id].append(pn_tok.score)
            assigned_pn_locs.append((pn_tok.cx, pn_tok.cy))
    return assigned_pn_locs


def _refdes_prefix_and_int(rf: Optional[str]) -> Optional[Tuple[str, int]]:
    """Split a canonical RefDes like `'Q102'` into `(prefix, integer_index)`.

    Stage: Stage 7 (Semantic Labeling — Pass 3b: Shared Stage-Pair Propagation).
    Inputs: Optional RefDes string `rf`.
    Outputs: `(letters, number)` tuple when matching `[A-Z]+[0-9]+`, else `None`.
    """
    if not rf:
        return None
    m_ri = re.fullmatch(r"([A-Z]+)(\d+)", rf.strip().upper())
    return (m_ri.group(1), int(m_ri.group(2))) if m_ri else None


def _find_shared_bjt_pn_source(
    ctx: _AnnotateCtx,
    el_b: Element,
    pn_tok_by_el: Dict[str, AnnotatedTextToken],
    unassigned_bjt_pns: List[AnnotatedTextToken],
) -> Optional[Tuple[float, Element, Optional[AnnotatedTextToken]]]:
    """Find the closest same-polarity neighboring BJT/FET eligible to share its part number with `el_b`.

    Stage: Stage 7 (Semantic Labeling — Pass 3b: Shared Stage-Pair Propagation).
    Inputs: `ctx`, unlabeled target `el_b`, map `pn_tok_by_el`, and `unassigned_bjt_pns`.
    Outputs: Best `(rank_distance, donor_element, donor_pn_token)` tuple, or `None`.
    """
    search_radius = ctx.search_radius
    rb = _refdes_prefix_and_int(el_b.refdes)
    best_src: Optional[Tuple[float, Element, Optional[AnnotatedTextToken]]] = None
    for el_a in ctx.elements:
        if el_a is el_b or not el_a.part_number or el_a.comp_type != el_b.comp_type:
            continue
        pn_a = pn_tok_by_el.get(el_a.id)
        el_dist = math.hypot(el_a.cx - el_b.cx, el_a.cy - el_b.cy)
        max_pair_d = max(280.0, 3.0 * max(el_a.bbox[2], el_a.bbox[3], el_b.bbox[2], el_b.bbox[3]))
        if el_dist > max_pair_d:
            continue
        if any(
            u_pn.text.upper() != el_a.part_number.upper()
            and _compatibility_weight(u_pn, el_b) is not None
            and _token_element_distance(u_pn, el_b)[0] <= 120.0
            for u_pn in unassigned_bjt_pns
        ):
            continue
        is_shared_mid = False
        if pn_a is not None:
            da_pn = _token_element_distance(pn_a, el_a)[0]
            db_pn = _token_element_distance(pn_a, el_b)[0]
            between_x = min(el_a.cx, el_b.cx) - 45.0 <= pn_a.cx <= max(el_a.cx, el_b.cx) + 45.0
            if between_x and db_pn <= max(search_radius * 1.45, 155.0) and db_pn <= da_pn + 45.0:
                is_shared_mid = True
        ra = _refdes_prefix_and_int(el_a.refdes)
        is_consec_pair = (
            ra is not None
            and rb is not None
            and ra[0] == rb[0]
            and abs(ra[1] - rb[1]) == 1
            and abs(el_a.cy - el_b.cy) <= max(120.0, 1.4 * max(el_a.bbox[3], el_b.bbox[3]))
        )
        if is_shared_mid or is_consec_pair:
            rank_d = _token_element_distance(pn_a, el_b)[0] if pn_a is not None else el_dist
            if best_src is None or rank_d < best_src[0]:
                best_src = (rank_d, el_a, pn_a)
    return best_src


def _pass3b_propagate_shared_bjt_part_numbers(
    ctx: _AnnotateCtx, assigned_pn_locs: List[Tuple[float, float]]
) -> None:
    """Propagate part numbers across consecutive or midpoint-labeled same-polarity BJT/FET pairs.

    Stage: Stage 7 (Semantic Labeling — Pass 3b: Shared Stage-Pair Propagation).
    Inputs: `ctx` (`_AnnotateCtx`) and `assigned_pn_locs` coordinates of already-placed part numbers.
    Outputs: None (copies donor part number / SPICE model onto partner devices and sets `propagated_part_from`).
    """
    tokens = ctx.tokens
    pn_tok_by_el: Dict[str, AnnotatedTextToken] = {}
    for t_pn in tokens:
        if t_pn.role == "part_number" and t_pn.assigned_element_id:
            for eid_p in t_pn.assigned_element_id.split(","):
                pn_tok_by_el[eid_p.strip()] = t_pn
    unassigned_bjt_pns = [
        t_pn
        for t_pn in tokens
        if t_pn.role == "part_number"
        and t_pn.assigned_element_id is None
        and t_pn.comp_hint in _BJT_FET_TYPES
        and not any(
            abs(t_pn.cx - ax) <= 75.0 and 0.0 < (t_pn.cy - ay) <= 75.0
            for ax, ay in assigned_pn_locs
        )
    ]

    for el_b in ctx.elements:
        if el_b.part_number is not None or el_b.comp_type not in _BJT_FET_TYPES:
            continue
        best_src = _find_shared_bjt_pn_source(ctx, el_b, pn_tok_by_el, unassigned_bjt_pns)
        if best_src is None:
            continue
        _, el_a, pn_a = best_src
        if pn_a is not None:
            _apply_part_number_to_element(el_b, pn_a, shared_legend=pn_a.raw_text)
            ctx.assigned_scores[el_b.id].append(pn_a.score)
            pn_a.assigned_element_id = (
                f"{pn_a.assigned_element_id},{el_b.id}" if pn_a.assigned_element_id else el_b.id
            )
        else:
            el_b.part_number = el_a.part_number
            if el_b.value is None:
                el_b.value = el_a.part_number
            if el_a.labels is not None and el_a.labels.spice_model:
                el_b.ensure_labels().spice_model = el_a.labels.spice_model
        el_b.ensure_labels().propagated_part_from = el_a.refdes or el_a.id


def _apply_value_to_element(el: Element, tok: AnnotatedTextToken) -> None:
    """Attach a matched value token to `el` with polcap microfarad, crystal Hz, and resistor normalization.

    Stage: Stage 7 (Semantic Labeling — Pass 4: Value Assignment).
    Inputs: Mutable `el` (`Element`) and matched value `tok` (`AnnotatedTextToken`).
    Outputs: None (sets `el.value`, `el.labels.parsed_value`, and refines `cap -> polcap` when indicated).
    """
    val_str = tok.text
    parsed_v = tok.parsed_value

    if el.comp_type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", val_str):
        val_num = float(val_str)
        parsed_v = val_num * 1e-6
        val_str = format_si_value(parsed_v)
        el.ensure_labels().recovered_micro_unit = True
    elif el.comp_type == "crystal" and tok.comp_hint != "crystal":
        f_hz = parse_crystal_frequency_hz(tok.raw_text or val_str)
        if f_hz is not None and f_hz > 0:
            parsed_v = f_hz
            val_str = format_frequency_hz(f_hz)
            el.ensure_labels().frequency_hz = f_hz
    elif el.comp_type in ("res", "varres") and val_str.endswith("Ω"):
        val_str = format_si_value(parsed_v) if parsed_v is not None else val_str.replace("Ω", "")

    el.value = val_str
    if parsed_v is not None:
        el.ensure_labels().parsed_value = parsed_v

    _add_token_role(el, "value")
    _refine_comp_type_from_evidence(el, tok.comp_hint, source="value")

    if el.comp_type == "cap" and parsed_v is not None and 1e-6 <= parsed_v < 0.1 and "u" in val_str.lower():
        _refine_comp_type_from_evidence(el, "polcap", source="value")


def _pass4_assign_values(
    ctx: _AnnotateCtx, unassigned_refs: List[AnnotatedTextToken]
) -> None:
    """Assign component value tokens globally via Hungarian matching with RefDes-anchor affinity.

    Stage: Stage 7 (Semantic Labeling — Pass 4: Value Assignment).
    Inputs: `ctx` (`_AnnotateCtx`) and still-unassigned RefDes tokens `unassigned_refs`.
    Outputs: None (attaches values, updates `tok.assigned_element_id`, and records confidence scores).
    """
    _, val_to_ref_pair = _find_res_refdes_value_pairs(
        ctx.tokens,
        allow_assigned_refdes=True,
        search_radius=ctx.search_radius,
        include_caps=True,
        excluded_token_ids=ctx.val_excluded_tok_ids,
    )
    val_toks = [
        t for t in ctx.tokens
        if t.role == "value" and t.assigned_element_id is None and id(t) not in ctx.val_excluded_tok_ids
    ]
    val_matches = _solve_global_assignment(
        ctx.elements,
        val_toks,
        search_radius=ctx.search_radius,
        anchor_tokens=ctx.refdes_anchor,
        unassigned_refdes=unassigned_refs,
        paired_partner_map=val_to_ref_pair,
        is_value_pass=True,
    )
    for el_idx, tok_idx, _ in val_matches:
        el = ctx.elements[el_idx]
        tok = val_toks[tok_idx]
        tok.assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(tok.score)
        _apply_value_to_element(el, tok)


def _set_value_from_token(el: Element, tok: AnnotatedTextToken) -> None:
    """Copy `tok.text` and optional `tok.parsed_value` directly onto `el`.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: Mutable `el` (`Element`) and value token `tok`.
    Outputs: None (mutates `el.value` and `el.labels.parsed_value` in place).
    """
    el.value = tok.text
    if tok.parsed_value is not None:
        el.ensure_labels().parsed_value = tok.parsed_value


def _nearest_unassigned_refdes(
    tokens: List[AnnotatedTextToken], el: Element, comp_hint: str, max_d: float
) -> Optional[Tuple[float, AnnotatedTextToken]]:
    """Find the closest unassigned `refdes` token with matching `comp_hint` within `max_d` px.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `tokens` list, target `el`, expected `comp_hint`, and pixel cutoff `max_d`.
    Outputs: `(distance_px, token)` tuple for the nearest match, or `None`.
    """
    best: Optional[Tuple[float, AnnotatedTextToken]] = None
    for rt in tokens:
        if rt.assigned_element_id is None and rt.role == "refdes" and rt.comp_hint == comp_hint:
            dr, _, _ = _token_element_distance(rt, el)
            if dr <= max_d and (best is None or dr < best[0]):
                best = (dr, rt)
    return best


def _cross_family_polcap_rating(ctx: _AnnotateCtx, el: Element) -> bool:
    """Reclassify an unlabeled `voltage`/`cap` beside an electrolytic `uF/V` rating to `polcap`.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `ctx` (`_AnnotateCtx`) and unlabeled target `el`.
    Outputs: `True` if matched and refined (binding value and optional `C*` RefDes), else `False`.
    """
    if el.comp_type not in ("voltage", "cap"):
        return False
    best_pol: Optional[Tuple[float, AnnotatedTextToken]] = None
    for tok in ctx.tokens:
        if tok.assigned_element_id is not None or tok.role != "value" or tok.comp_hint != "polcap":
            continue
        if "/" not in tok.raw_text:
            continue
        d_ce, _, _ = _token_element_distance(tok, el)
        if d_ce <= 46.0 and (best_pol is None or d_ce < best_pol[0]):
            best_pol = (d_ce, tok)
    if best_pol is None:
        return False
    _, ptok = best_pol
    _refine_comp_type_from_evidence(el, "polcap", source="cross_family")
    _set_value_from_token(el, ptok)
    ptok.assigned_element_id = el.id
    ctx.assigned_scores[el.id].append(ptok.score)
    best_cref = _nearest_unassigned_refdes(ctx.tokens, el, "cap", 48.0)
    if best_cref is not None:
        el.refdes = best_cref[1].text
        best_cref[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(best_cref[1].score)
    return True


def _cross_family_zener_evidence(ctx: _AnnotateCtx, el: Element) -> bool:
    """Reclassify an unlabeled passive/diode beside an unambiguous Zener/diode part number or `ZD*` RefDes.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `ctx` (`_AnnotateCtx`) and unlabeled target `el`.
    Outputs: `True` if matched and refined (binding RefDes/part number), else `False`.
    """
    if el.comp_type not in ("cap", "polcap", "diode", "res", "voltage"):
        return False
    best_zd: Optional[Tuple[float, AnnotatedTextToken]] = None
    for tok in ctx.tokens:
        if tok.assigned_element_id is not None:
            continue
        if (tok.role == "part_number" and tok.comp_hint in ("zener", "diode")) or (
            tok.role == "refdes" and tok.comp_hint == "zener"
        ):
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce <= 46.0 and (best_zd is None or d_ce < best_zd[0]):
                best_zd = (d_ce, tok)
    if best_zd is None:
        return False
    _, ztok = best_zd
    _refine_comp_type_from_evidence(el, ztok.comp_hint, source="cross_family")
    if ztok.role == "part_number":
        _apply_part_number_to_element(el, ztok)
    else:
        el.refdes = ztok.text
    ztok.assigned_element_id = el.id
    ctx.assigned_scores[el.id].append(ztok.score)
    if ztok.role == "refdes":
        for p2 in ctx.tokens:
            if p2.assigned_element_id is None and p2.role == "part_number" and p2.comp_hint == "zener":
                if _token_element_distance(p2, el)[0] <= 85.0:
                    _apply_part_number_to_element(el, p2)
                    p2.assigned_element_id = el.id
                    ctx.assigned_scores[el.id].append(p2.score)
                    break
    return True


def _cross_family_resistor_evidence(ctx: _AnnotateCtx, el: Element) -> bool:
    """Reclassify an unlabeled non-resistor beside unambiguous resistor RefDes/value tokens.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `ctx` (`_AnnotateCtx`) and unlabeled target `el`.
    Outputs: `True` if matched and refined to `res`/`varres`, else `False`.
    """
    if el.comp_type not in ("cap", "polcap", "voltage", "ind"):
        return False
    near_r_ref: Optional[Tuple[float, AnnotatedTextToken]] = None
    near_r_val: Optional[Tuple[float, AnnotatedTextToken]] = None
    for tok in ctx.tokens:
        if tok.assigned_element_id is not None:
            continue
        d_ce, _, _ = _token_element_distance(tok, el)
        if d_ce > 38.0:
            continue
        if tok.role == "refdes" and tok.comp_hint in ("res", "varres"):
            if near_r_ref is None or d_ce < near_r_ref[0]:
                near_r_ref = (d_ce, tok)
        elif tok.role == "value" and tok.comp_hint in ("res", "varres"):
            if near_r_val is None or d_ce < near_r_val[0]:
                near_r_val = (d_ce, tok)
    if near_r_ref is not None and near_r_val is not None:
        _refine_comp_type_from_evidence(el, near_r_ref[1].comp_hint or "res", source="cross_family")
        el.refdes = near_r_ref[1].text
        near_r_ref[1].assigned_element_id = el.id
        _set_value_from_token(el, near_r_val[1])
        near_r_val[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].extend([near_r_ref[1].score, near_r_val[1].score])
        return True
    if (
        near_r_val is not None
        and near_r_val[0] <= 22.0
        and el.confidence < 0.88
        and not (
            el.comp_type == "polcap"
            and el.polarity is not None
            and el.polarity.pixel_diode_verdict == "polcap"
        )
    ):
        _refine_comp_type_from_evidence(el, "res", source="cross_family")
        _set_value_from_token(el, near_r_val[1])
        near_r_val[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(near_r_val[1].score)
        return True
    return False


def _cross_family_inductor_evidence(ctx: _AnnotateCtx, el: Element) -> bool:
    """Reclassify an unlabeled `cap`/`res` right beside an unambiguous `*uH`/`*mH` value to `ind`.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `ctx` (`_AnnotateCtx`) and unlabeled target `el`.
    Outputs: `True` if matched and refined (binding inductance value and optional `L*` RefDes), else `False`.
    """
    if el.comp_type not in ("cap", "res"):
        return False
    near_l_val: Optional[Tuple[float, AnnotatedTextToken]] = None
    for tok in ctx.tokens:
        if tok.assigned_element_id is None and tok.role == "value" and tok.comp_hint == "ind":
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce <= 36.0 and (near_l_val is None or d_ce < near_l_val[0]):
                near_l_val = (d_ce, tok)
    if near_l_val is None:
        return False
    _refine_comp_type_from_evidence(el, "ind", source="cross_family")
    _set_value_from_token(el, near_l_val[1])
    near_l_val[1].assigned_element_id = el.id
    ctx.assigned_scores[el.id].append(near_l_val[1].score)
    best_lref = _nearest_unassigned_refdes(ctx.tokens, el, "ind", 48.0)
    if best_lref is not None:
        el.refdes = best_lref[1].text
        best_lref[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(best_lref[1].score)
    return True


_CROSS_FAMILY_RULES = (
    _cross_family_polcap_rating,
    _cross_family_zener_evidence,
    _cross_family_resistor_evidence,
    _cross_family_inductor_evidence,
)


def _pass4b_cross_family_refinement(ctx: _AnnotateCtx) -> None:
    """Run high-confidence cross-family semantic type rescues on remaining unlabeled elements.

    Stage: Stage 7 (Semantic Labeling — Pass 4b: Cross-Family Refinement).
    Inputs: `ctx` (`_AnnotateCtx`).
    Outputs: None (mutates eligible unlabeled elements via `_CROSS_FAMILY_RULES`).
    """
    for el in ctx.elements:
        if el.comp_type in ("gnd", "ic", "opamp", "opamp2", "transformer", "crystal"):
            continue
        if el.refdes is not None or el.value is not None or el.part_number is not None:
            continue
        for rule in _CROSS_FAMILY_RULES:
            if rule(ctx, el):
                break


def _pass4c_bare_microhenry_values(ctx: _AnnotateCtx) -> None:
    """Recover bare 2–3 digit microhenry values for `L*`-labeled inductors lacking a value.

    Stage: Stage 7 (Semantic Labeling — Pass 4c: Bare Microhenry Recovery).
    Inputs: `ctx` (`_AnnotateCtx`).
    Outputs: None (sets normalized `*uH` `value` and `recovered_micro_unit` on matched inductors).
    """
    elements = ctx.elements
    for el in elements:
        if el.comp_type != "ind" or el.value is not None:
            continue
        if not (el.refdes and el.refdes.upper().startswith("L")):
            continue
        best_ind_bare: Optional[Tuple[float, AnnotatedTextToken]] = None
        for tok in ctx.tokens:
            if (
                tok.assigned_element_id is not None
                or id(tok) in ctx.val_excluded_tok_ids
                or tok.role != "value"
                or tok.comp_hint is not None
            ):
                continue
            t_bare = (tok.text or "").strip()
            if not re.fullmatch(r"\d{2,3}", t_bare):
                continue
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce > 48.0:
                continue
            has_closer_other = any(
                oe is not el
                and oe.comp_type in ("res", "varres", "cap", "polcap", "ind")
                and _token_element_distance(tok, oe)[0] + 6.0 < d_ce
                for oe in elements
            )
            if has_closer_other:
                continue
            if best_ind_bare is None or d_ce < best_ind_bare[0]:
                best_ind_bare = (d_ce, tok)
        if best_ind_bare is not None:
            _, btok = best_ind_bare
            iv_u = float(btok.text.strip()) * 1e-6
            el.value = _format_normalized_value(iv_u, "H", "ind")
            lbl = el.ensure_labels()
            lbl.parsed_value = iv_u
            lbl.recovered_micro_unit = True
            btok.assigned_element_id = el.id
            ctx.assigned_scores[el.id].append(btok.score)


def _summarize_ocr_confidence(elements: List[Element], assigned_scores: Dict[str, List[float]]) -> None:
    """Compute and store the mean OCR confidence of all tokens bound to each element.

    Stage: Stage 7 (Semantic Labeling — Pass 5: Confidence Summary).
    Inputs: `elements` list and `assigned_scores` mapping `element.id -> List[score]`.
    Outputs: None (sets `el.labels.ocr_confidence` in place for elements with assigned tokens).
    """
    for el in elements:
        scs = assigned_scores.get(el.id)
        if scs:
            el.ensure_labels().ocr_confidence = round(float(sum(scs) / len(scs)), 3)


def _refdes_claim_rank(
    e: Element, ref_key: str, refdes_anchor: Dict[str, AnnotatedTextToken]
) -> Tuple[int, float, float]:
    """Score an element's claim to a contested RefDes by raw exactness, OCR confidence, and proximity.

    Stage: Stage 7 (Semantic Labeling — Pass 5b: Unique RefDes Arbitration).
    Inputs: Contending element `e`, normalized `ref_key`, and `refdes_anchor` map.
    Outputs: Lexicographic rank tuple `(exact_raw_match, ocr_score, -distance_px)`.
    """
    anch = refdes_anchor.get(e.id)
    if anch is not None:
        exact_raw = int((anch.raw_text or "").strip().upper() == ref_key)
        d_ce = _token_element_distance(anch, e)[0]
        return (exact_raw, float(anch.score), -d_ce)
    lbl = e.labels
    exact_orig = int(not (lbl.orig_refdes if lbl is not None else None))
    ocr_conf = lbl.ocr_confidence if (lbl is not None and lbl.ocr_confidence is not None) else 0.5
    return (exact_orig, float(ocr_conf), 0.0)


def _release_and_rebind_duplicate_refdes(
    ctx: _AnnotateCtx, el: Element, all_taken_refs: Set[str]
) -> None:
    """Release a losing duplicate RefDes claim and rebind `el` to an unused nearby compatible RefDes.

    Stage: Stage 7 (Semantic Labeling — Pass 5b: Unique RefDes Arbitration).
    Inputs: `ctx` (`_AnnotateCtx`), losing `el`, and mutable `all_taken_refs` set of uppercase RefDes.
    Outputs: None (clears duplicate RefDes and optionally binds an unused compatible neighbor RefDes).
    """
    anch = ctx.refdes_anchor.pop(el.id, None)
    if anch is not None and anch.assigned_element_id == el.id:
        anch.assigned_element_id = None
    el.refdes = None
    if el.labels is not None:
        el.labels.orig_refdes = None
    best_alt: Optional[Tuple[float, AnnotatedTextToken]] = None
    for cand_t in ctx.tokens:
        if cand_t.assigned_element_id is not None or cand_t.role != "refdes":
            continue
        ct_key = (cand_t.text or "").strip().upper()
        if not ct_key or ct_key in all_taken_refs:
            continue
        cw = _compatibility_weight(cand_t, el)
        if cw is None:
            continue
        d_alt, g_alt, _ = _token_element_distance(cand_t, el)
        if d_alt <= ctx.search_radius:
            sc_alt = g_alt * cw
            if best_alt is None or sc_alt < best_alt[0]:
                best_alt = (sc_alt, cand_t)
    if best_alt is not None:
        alt_tok = best_alt[1]
        el.refdes = alt_tok.text
        alt_tok.assigned_element_id = el.id
        ctx.refdes_anchor[el.id] = alt_tok
        all_taken_refs.add(alt_tok.text.strip().upper())


def _pass5b_enforce_unique_refdes(ctx: _AnnotateCtx) -> None:
    """Deduplicate identical RefDes assignments within the same schematic region.

    Stage: Stage 7 (Semantic Labeling — Pass 5b: Unique RefDes Enforcement).
    Inputs: `ctx` (`_AnnotateCtx`).
    Outputs: None (retains highest-ranked claim per duplicate group and releases/rebinds losers).
    """
    ref_groups: Dict[str, List[Element]] = {}
    for el in ctx.elements:
        if el.comp_type in ("gnd", "ext_port") or not el.refdes or not el.refdes.strip():
            continue
        ref_groups.setdefault(el.refdes.strip().upper(), []).append(el)
    all_taken_refs = set(ref_groups.keys())
    dedup_dist = 1e9 if not ctx.is_large_sheet_cluster else 1200.0
    for ref_key, group in ref_groups.items():
        if len(group) < 2:
            continue
        kept_in_group: List[Element] = []
        ranked = sorted(group, key=lambda e: _refdes_claim_rank(e, ref_key, ctx.refdes_anchor), reverse=True)
        for el in ranked:
            if any(math.hypot(el.cx - k.cx, el.cy - k.cy) <= dedup_dist for k in kept_in_group):
                _release_and_rebind_duplicate_refdes(ctx, el, all_taken_refs)
            else:
                kept_in_group.append(el)


def _collect_net_flags(tokens: Sequence[AnnotatedTextToken]) -> List[Dict[str, Any]]:
    """Collect remaining unassigned net, power-rail, and port label tokens into net-flag dicts.

    Stage: Stage 7 (Semantic Labeling — Pass 6: Net Flag Collection).
    Inputs: Annotated `tokens` sequence (`AnnotatedTextToken`).
    Outputs: List of net-flag dictionaries (`name`, `raw_text`, `cx`, `cy`, `bbox`, `score`, `is_ground`).
    """
    net_flags: List[Dict[str, Any]] = []
    for tok in tokens:
        if tok.role == "net" and tok.assigned_element_id is None:
            net_flags.append(
                {
                    "name": tok.text,
                    "raw_text": tok.raw_text,
                    "cx": round(tok.cx, 1),
                    "cy": round(tok.cy, 1),
                    "bbox": tok.bbox,
                    "score": round(tok.score, 3),
                    "is_ground": bool(tok.text == "0" or tok.comp_hint == "gnd"),
                }
            )
    return net_flags


def annotate_elements_with_ocr(
    elements: List[Element],
    tokens: List[AnnotatedTextToken],
    *,
    search_radius: float = 95.0,
    _is_large_sheet_cluster: bool = False,
    _stage_res_refdes_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
) -> Tuple[List[Element], List[AnnotatedTextToken], List[Dict[str, Any]]]:
    """Jointly annotate circuit elements with RefDes, values, part numbers, and provenance metadata.

    Stage: Stage 7 (Semantic Labeling — Multi-Pass Proximity OCR Associator).
    Inputs: Mutable `elements` and `tokens` in shared pixel coordinates, `search_radius` in px,
        `_is_large_sheet_cluster` flag, and optional `_stage_res_refdes_context` series anchors.
    Outputs: Tuple `(elements, tokens, net_flags)` after Passes 1–6 (mutates inputs in place).
    """
    med_span = _median_element_span(elements)
    search_radius = _auto_scale_search_radius(elements, search_radius, _is_large_sheet_cluster)

    _suppress_dc_voltage_callouts(elements, tokens)
    _guard_adjacent_cap_voltage_tokens(tokens)
    _resolve_contextual_rkm_subohm(
        elements,
        tokens,
        search_radius=search_radius,
        stage_context=_stage_res_refdes_context,
        after_pass1=False,
        med_span=med_span,
    )
    _link_stacked_multi_refdes(tokens)

    symbol_cc_artifact_ids = _detect_symbol_body_cc_artifacts(elements, tokens)
    active_tokens = (
        [t for t in tokens if id(t) not in symbol_cc_artifact_ids]
        if symbol_cc_artifact_ids
        else tokens
    )
    ic_pin_tok_ids = _detect_ic_pin_tokens(elements, active_tokens)
    ctx = _AnnotateCtx(
        elements=elements,
        tokens=active_tokens,
        search_radius=search_radius,
        med_span=med_span,
        is_large_sheet_cluster=_is_large_sheet_cluster,
        stage_res_refdes_context=_stage_res_refdes_context,
        val_excluded_tok_ids=ic_pin_tok_ids,
        assigned_scores={el.id: [] for el in elements},
    )

    # Pass 1: RefDes
    _pass1_assign_refdes(ctx)
    _pass1b_recover_refdes(ctx)

    # Pass 2: shared multi-device & single-device callout legends
    _pass2_shared_multi_device_legends(ctx)
    _pass2_multiplicity_part_numbers(ctx)
    _pass2_single_device_callouts(ctx)

    # Pass 3: part numbers
    unassigned_refs = [
        t for t in active_tokens
        if t.role == "refdes" and t.assigned_element_id is None
    ]
    _pass3_assign_part_numbers(ctx, unassigned_refs)
    assigned_pn_locs = _pass3_margin_bjt_part_numbers(ctx)
    _pass3b_propagate_shared_bjt_part_numbers(ctx, assigned_pn_locs)

    # Pass 4: values & cross-family refinement
    _pass4_assign_values(ctx, unassigned_refs)
    _pass4b_cross_family_refinement(ctx)
    _pass4c_bare_microhenry_values(ctx)

    # Pass 5: confidence summary & unique RefDes
    _summarize_ocr_confidence(elements, ctx.assigned_scores)
    _pass5b_enforce_unique_refdes(ctx)

    return elements, tokens, _collect_net_flags(active_tokens)


__all__ = [
    "_AssignParams",
    "_AssignRow",
    "_CROSS_FAMILY_FAMILY_AFFINITY",
    "_CROSS_FAMILY_REFDES_PREFIX_AFFINITY",
    "_CROSS_FAMILY_TYPE_AFFINITY",
    "_DIODE_REFDES_LEADING_CONFUSIONS",
    "_apply_orientation_affinity",
    "_apply_pair_affinity",
    "_apply_part_number_to_element",
    "_assignment_pair_cost",
    "_auto_scale_search_radius",
    "_base_pair_cost",
    "_belongs_to_other_unassigned_refdes",
    "_build_assignment_row",
    "_collect_net_flags",
    "_compatibility_weight",
    "_cross_family_compatibility_weight",
    "_detect_ic_pin_tokens",
    "_detect_symbol_body_cc_artifacts",
    "_header_label_reach",
    "_is_same_number_as_res_refdes",
    "_link_stacked_multi_refdes",
    "_load_cross_family_tables",
    "_map_anchor_to_paired_value",
    "_refine_comp_type_from_evidence",
    "_same_family_compatibility_weight",
    "_solve_global_assignment",
    "_stacked_pn_near_anchor_geom",
    "annotate_elements_with_ocr",
    "apply_comp_type_transition",
]
