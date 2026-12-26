"""Cost matrix, compatibility weights, IC-pin token guard, and Hungarian assignment solver.

Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Affinity & Hungarian
Assignment Cost Helpers). Loads declarative cross-family affinity tables, filters IC pin
numbers, evaluates semantic/spatial/pair/orientation costs, and solves 1-to-1 bipartite
token-to-element assignment via SciPy's `linear_sum_assignment`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .common import (
    _extract_res_refdes_num,
    _family_of,
    _get_token_extra,
    _load_ocr_normalizations,
    _strip_edge_noise,
    _token_element_distance,
    _tokens_bbox_overlap_ratio,
)


def _load_cross_family_tables() -> Tuple[
    Dict[Tuple[str, str, str], float],
    Dict[Tuple[str, str], float],
    Dict[Tuple[str, str, str], float],
    Tuple[str, ...],
]:
    """Load declarative cross-family affinity lookup tables and diode prefix confusions.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Table Loading).
    Inputs: None; reads cached normalization tables from `_load_ocr_normalizations()`.
    Outputs: `(type_aff, pref_aff, fam_aff, diode_lead)` mapping `(role, token_hint, element_type)`,
        `(prefix, element_family)`, and `(role, token_family, element_family)` to weight floats plus
        uppercase leading-character confusions for diode RefDeses.
    """
    norm = _load_ocr_normalizations()
    type_aff = {
        (str(e["role"]), str(e["token_hint"]), str(e["element_type"])): float(e["weight"])
        for e in norm.get("cross_family_type_affinity", ())
    }
    pref_aff = {
        (str(e["prefix"]).upper(), str(e["element_family"])): float(e["weight"])
        for e in norm.get("cross_family_refdes_prefix_affinity", ())
    }
    fam_aff = {
        (str(e["role"]), str(e["token_family"]), str(e["element_family"])): float(e["weight"])
        for e in norm.get("cross_family_family_affinity", ())
    }
    diode_lead = tuple(str(ch).upper() for ch in norm.get("diode_refdes_leading_confusions", ("0", "O")))
    return type_aff, pref_aff, fam_aff, diode_lead


(
    _CROSS_FAMILY_TYPE_AFFINITY,
    _CROSS_FAMILY_REFDES_PREFIX_AFFINITY,
    _CROSS_FAMILY_FAMILY_AFFINITY,
    _DIODE_REFDES_LEADING_CONFUSIONS,
) = _load_cross_family_tables()


def _detect_ic_pin_tokens(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
) -> Set[int]:
    """Identify bare 2-digit integers (`10..44`) clustered along large IC/op-amp perimeters.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, IC Pin Guard).
    Inputs: `elements` (`Element` sequence in image/tile pixel coords) and `tokens` (`AnnotatedTextToken` sequence).
    Outputs: Set of `id(tok)` for unhinted `role='value'` tokens (`10..44`) within 36 px of an
        IC/op-amp (`span >= 90` px, `>= 2` pin-digit neighbors within 42 px) and not closer to a passive.
    """
    ic_pin_tok_ids: Set[int] = set()
    ic_els = [
        e for e in elements
        if e.comp_type in ("ic", "opamp", "opamp2") and max(e.bbox[2], e.bbox[3]) >= 90
    ]
    if not ic_els:
        return ic_pin_tok_ids

    passive_els = [
        e for e in elements
        if e.comp_type in ("res", "varres", "cap", "polcap", "varcap")
    ]
    pin_like_toks = [
        t for t in tokens
        if re.fullmatch(r"[1-9]\d?", (t.text or "").strip())
        and 1 <= int((t.text or "").strip()) <= 44
    ]
    for tok in tokens:
        if tok.role != "value" or tok.comp_hint is not None:
            continue
        txt_s = (tok.text or "").strip()
        if not re.fullmatch(r"[1-4]\d", txt_s):
            continue
        iv = int(txt_s)
        if not (10 <= iv <= 44):
            continue
        for ic_el in ic_els:
            d_ic, _, _ = _token_element_distance(tok, ic_el)
            if d_ic > 36.0:
                continue
            ic_pin_neighbors = sum(
                1 for pt in pin_like_toks
                if pt is not tok and _token_element_distance(pt, ic_el)[0] <= 42.0
            )
            if ic_pin_neighbors < 2:
                continue
            closer_passive = any(
                _token_element_distance(tok, pel)[0] <= min(20.0, 0.75 * max(1.0, d_ic))
                for pel in passive_els
            )
            if not closer_passive:
                ic_pin_tok_ids.add(id(tok))
                break

    return ic_pin_tok_ids


_NON_CONTAINER_SYMBOL_TYPES = frozenset(
    {"cap", "polcap", "varcap", "res", "varres", "ind", "diode", "zener", "gnd", "crystal", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "ext_port"}
)


def _detect_symbol_body_cc_artifacts(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
) -> Set[int]:
    """Identify `cc_residual` OCR hallucinations read directly off detected component symbol ink.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Symbol-Ink Guard).
    Inputs: `elements` (`Element` sequence in image/tile pixel coords) and `tokens` (`AnnotatedTextToken` sequence).
    Outputs: Set of `id(tok)` for `source == 'cc_residual'` tokens overlapping `>= 45%` of either
        their own area or a non-container symbol's bounding box (e.g. capacitor plates `||` misread as `1P`
        or resistor zigzags misread as `AAA` during pre-detection residual CC scanning).
    """
    artifact_ids: Set[int] = set()
    sym_boxes = [
        (el.bbox[0], el.bbox[1], el.bbox[2], el.bbox[3], max(1, el.bbox[2] * el.bbox[3]))
        for el in elements
        if el.comp_type in _NON_CONTAINER_SYMBOL_TYPES and el.bbox[2] > 0 and el.bbox[3] > 0
    ]
    if not sym_boxes:
        return artifact_ids

    for tok in tokens:
        if _get_token_extra(tok).get("source") != "cc_residual":
            continue
        tx, ty, tw, th = tok.bbox
        if tw <= 0 or th <= 0:
            continue
        t_area = max(1, tw * th)
        tx2, ty2 = tx + tw, ty + th
        for bx, by, bw, bh, e_area in sym_boxes:
            ix = min(tx2, bx + bw) - max(tx, bx)
            if ix <= 0:
                continue
            iy = min(ty2, by + bh) - max(ty, by)
            if iy <= 0:
                continue
            inter = ix * iy
            if (inter / e_area) >= 0.45 or (inter / t_area) >= 0.45:
                artifact_ids.add(id(tok))
                break
    return artifact_ids


def _same_family_compatibility_weight(
    tok: AnnotatedTextToken, ctype: str, hint: str, e_fam: Optional[str]
) -> float:
    """Compute the distance-cost multiplier when token hint and element share a semantic family.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Same-Family Weighting).
    Inputs: `tok` (`AnnotatedTextToken`), element `ctype`, token `hint`, and shared family `e_fam`.
    Outputs: Multiplier float (`0.45..0.62` for compatible intra-family pairs, `0.95` for FET
        RefDes fallback on BJTs, `1.45` to separate inductor vs transformer RefDeses).
    """
    if ctype == "varres" and tok.role == "value" and hint == "res":
        return 0.45
    if ctype in ("cap", "varcap") and tok.role == "value" and hint in ("cap", "polcap"):
        return 0.50
    if ctype == "polcap" and tok.role == "value" and hint == "cap":
        return 0.52
    if ctype == "res" and tok.role == "refdes" and hint == "varres":
        return 0.54
    if ctype == "cap" and tok.role == "refdes" and hint == "varcap":
        return 0.54
    # Keep inductor ('L*') vs transformer ('T*') RefDes distinct when both exist nearby
    if tok.role == "refdes" and e_fam == "mag" and hint != ctype:
        return 1.45
    # Standard BJT RefDes ('Q*', 'TR*' -> hint='npn') fits PNP strongly, whereas MOSFET/JFET
    # prefixes ('M*', 'J*') on BJT symbols carry softer fallback weight so stray 'M2'/'J6' never steals from 'Q*'!
    if tok.role == "refdes" and ctype in ("npn", "pnp"):
        if hint == "npn":
            return 0.56
        if hint in ("nmos", "pmos", "nmos_dg", "njf", "pjf"):
            return 0.95
    if tok.role == "part_number" and ctype in ("nmos", "nmos_dg") and hint == "nmos_dg":
        return 0.45
    return 0.62


def _cross_family_compatibility_weight(
    tok: AnnotatedTextToken,
    ctype: str,
    hint: str,
    t_fam: Optional[str],
    e_fam: Optional[str],
) -> Optional[float]:
    """Resolve cross-family compatibility weights via declarative tables and crystal shorthand rules.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Cross-Family Weighting).
    Inputs: `tok` (`AnnotatedTextToken`), element `ctype`, token `hint`, and family strings `t_fam`/`e_fam`.
    Outputs: Multiplier float from type, RefDes-prefix, or family tables (or `0.74` for unitless
        `k`/`M` frequencies `>= 15 kHz` on `crystal`), or `None` when incompatible.
    """
    type_w = _CROSS_FAMILY_TYPE_AFFINITY.get((tok.role, hint, ctype))
    if type_w is not None:
        return type_w
    if tok.role == "refdes" and e_fam is not None:
        m_pref = re.match(r"^([A-Z]+)", (tok.text or "").strip().upper())
        if m_pref:
            pref_w = _CROSS_FAMILY_REFDES_PREFIX_AFFINITY.get((m_pref.group(1), e_fam))
            if pref_w is not None:
                return pref_w
    if t_fam is not None and e_fam is not None:
        fam_w = _CROSS_FAMILY_FAMILY_AFFINITY.get((tok.role, t_fam, e_fam))
        if fam_w is not None:
            return fam_w
    # Shorthand crystal/ceramic filter frequencies without 'Hz' ('10.7M', '455K', '3.58M', '19K', '4.5M')
    # parse as generic k/M values (`hint='res'`); allow them on `crystal` with softer weight (0.74)
    # ONLY when frequency >= 15kHz so resistor/misread DC-voltage values like '1.5K' NEVER bind as '1.5kHz'!
    if tok.role == "value" and ctype == "crystal" and hint == "res":
        raw_clean = _strip_edge_noise((tok.raw_text or tok.text or "").replace(" ", ""))
        ext_t = _get_token_extra(tok)
        p_val = tok.parsed_value
        if (
            not ext_t.get("wattage")
            and not ext_t.get("pot_taper")
            and not ext_t.get("resistor_type")
            and not ext_t.get("dc_voltage_callout")
            and p_val is not None
            and float(p_val) >= 15_000.0
            and re.fullmatch(r"\d+(?:\.\d+)?[KkMm]", raw_clean)
        ):
            return 0.74
    return None


def _compatibility_weight(tok: AnnotatedTextToken, el: Element) -> Optional[float]:
    """Return the semantic compatibility distance-cost multiplier for assigning `tok` to `el`.

    Stage: Stage 7 (Semantic Labeling — Token-to-Component Compatibility, Compatibility Gate).
    Inputs: `tok` (`AnnotatedTextToken`) and candidate `el` (`Element`).
    Outputs: Multiplier float (`< 1.0` strong preference, `> 1.0` weak fallback for unhinted tokens),
        or `None` when strictly incompatible (ground, DC-voltage notes, or mismatched families).
    """
    ctype = el.comp_type
    if ctype == "gnd":
        return None

    tok_extra = _get_token_extra(tok)
    if tok_extra.get("dc_voltage_note"):
        return None
    if tok_extra.get("dc_voltage_callout") and ctype not in ("voltage", "zener"):
        return None

    hint = tok.comp_hint
    if hint is None:
        if tok.role == "value":
            if ctype in ("res", "varres"):
                return 1.28
            if ctype == "polcap":
                return 1.45
            if ctype == "cap":
                return 1.65
            return None
        return 1.25

    if hint == ctype:
        if ctype in ("res", "varres", "cap", "polcap", "varcap") and tok.role == "value":
            return 0.45
        if ctype in ("ic", "antenna", "zener", "crystal"):
            return 0.48
        return 0.52

    if tok.role == "part_number" and ctype == "nmos_dg" and hint in ("npn", "pnp", "njf", "pjf"):
        return None

    t_fam = _family_of(hint)
    e_fam = _family_of(ctype)
    if t_fam == e_fam:
        return _same_family_compatibility_weight(tok, ctype, hint, e_fam)

    return _cross_family_compatibility_weight(tok, ctype, hint, t_fam, e_fam)


@dataclass
class _AssignParams:
    """Per-solve constants and lookup maps shared across all `(element, token)` cost cells.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment Cost Helpers).
    Carries search radius, DPI scale factor, pass mode (`is_value_pass`), unassigned RefDes
    guards, and paired RefDes/value partner mappings for one Hungarian solve.
    """

    search_radius: float
    dpi_scale: float
    is_value_pass: bool
    unassigned_refdes: Optional[List[AnnotatedTextToken]]
    paired_partner_map: Optional[Dict[int, AnnotatedTextToken]]


@dataclass
class _AssignRow:
    """Per-element bounding box, reach scaling, and anchor context for one cost-matrix row.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment Cost Helpers).
    Caches element geometry, effective radius, large-element normalization, assigned RefDes
    anchor, paired value reachability, and resistor RefDes index for fast row evaluation.
    """

    el: Element
    bx: float
    by: float
    bw: float
    bh: float
    eff_radius: float
    large_el_norm: float
    anchor: Optional[AnnotatedTextToken]
    own_paired_val: Optional[AnnotatedTextToken]
    own_paired_val_in_reach: bool
    el_res_num: Optional[int]


def _map_anchor_to_paired_value(
    cand_tokens: List[AnnotatedTextToken],
    paired_partner_map: Optional[Dict[int, AnnotatedTextToken]],
    is_value_pass: bool,
) -> Dict[int, AnnotatedTextToken]:
    """Invert `paired_partner_map` during value passes to index each RefDes anchor's paired value.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Pair Context Setup).
    Inputs: `cand_tokens` for the current pass, optional `paired_partner_map` (`id(tok) -> partner`),
        and `is_value_pass` flag.
    Outputs: Dict mapping `id(refdes_anchor)` to its paired candidate value token (empty outside value passes).
    """
    anchor_to_paired_val: Dict[int, AnnotatedTextToken] = {}
    if is_value_pass and paired_partner_map:
        for _vtok in cand_tokens:
            _p_ref = paired_partner_map.get(id(_vtok))
            if _p_ref is not None and id(_p_ref) not in anchor_to_paired_val:
                anchor_to_paired_val[id(_p_ref)] = _vtok
    return anchor_to_paired_val


def _build_assignment_row(
    el: Element,
    p: _AssignParams,
    anchor_tokens: Optional[Dict[str, AnnotatedTextToken]],
    anchor_to_paired_val: Dict[int, AnnotatedTextToken],
) -> _AssignRow:
    """Build per-element reach, normalization, anchor, and paired-value context for one matrix row.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Cost-Matrix Row Setup).
    Inputs: `el` (`Element`), `p` (`_AssignParams`), optional `anchor_tokens` (`el.id -> refdes_tok`),
        and `anchor_to_paired_val` (`id(anchor) -> value_tok`).
    Outputs: Populated `_AssignRow` summarizing `el`'s geometry, `eff_radius`, `large_el_norm`, and anchor state.
    """
    search_radius = p.search_radius
    is_value_pass = p.is_value_pass
    bx, by, bw, bh = el.bbox
    eff_radius = max(search_radius, min(180.0, 0.9 * max(bw, bh) + 55.0))
    large_el_norm = (
        (search_radius / eff_radius)
        if (eff_radius > search_radius and el.comp_type in ("ic", "opamp", "opamp2", "transformer"))
        else 1.0
    )
    anchor = anchor_tokens.get(el.id) if anchor_tokens else None
    own_paired_val = anchor_to_paired_val.get(id(anchor)) if (is_value_pass and anchor is not None) else None
    own_paired_val_in_reach = (
        own_paired_val is not None
        and _token_element_distance(own_paired_val, el)[0] <= eff_radius
    )
    el_res_num = _extract_res_refdes_num(el.refdes) if (is_value_pass and el.comp_type in ("res", "varres")) else None
    return _AssignRow(
        el=el,
        bx=bx,
        by=by,
        bw=bw,
        bh=bh,
        eff_radius=eff_radius,
        large_el_norm=large_el_norm,
        anchor=anchor,
        own_paired_val=own_paired_val,
        own_paired_val_in_reach=own_paired_val_in_reach,
        el_res_num=el_res_num,
    )


def _header_label_reach(
    tok: AnnotatedTextToken, row: _AssignRow, p: _AssignParams, d_ce: float
) -> Tuple[float, float]:
    """Expand search reach and distance normalization for headers above active devices.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Header Reach Scaling).
    Inputs: `tok` (`AnnotatedTextToken`), `row` (`_AssignRow`), `p` (`_AssignParams`), and distance `d_ce` px.
    Outputs: `(tok_eff_radius, tok_header_norm)` widening reach up to 380 px and scaling distance
        (`>= 0.28`) for horizontally aligned `refdes`/`part_number` headers above transistors, ICs, or op-amps.
    """
    el = row.el
    bx, bw, bh = row.bx, row.bw, row.bh
    tok_eff_radius = row.eff_radius
    tok_header_norm = row.large_el_norm
    if (
        not p.is_value_pass
        and el.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "ic", "opamp", "opamp2")
        and tok.role in ("refdes", "part_number")
        and tok.cy < el.cy
        and abs(tok.cx - el.cx) <= max(180.0, 1.55 * max(bw, bh))
    ):
        tok_eff_radius = max(row.eff_radius, min(380.0, 1.55 * max(bw, bh) + 75.0))
        tx_h, _, tw_h, _ = tok.bbox
        horiz_overlap = min(tx_h + tw_h, bx + bw) >= max(tx_h, bx) - 48
        if tok_eff_radius > row.eff_radius and horiz_overlap and d_ce > row.eff_radius * 0.72:
            tok_header_norm = min(row.large_el_norm, max(0.28, p.search_radius / tok_eff_radius))
    return tok_eff_radius, tok_header_norm


def _stacked_pn_near_anchor_geom(
    tok: AnnotatedTextToken,
    row: _AssignRow,
    p: _AssignParams,
    d_ce: float,
    geom_d: float,
    tok_eff_radius: float,
) -> Optional[float]:
    """Allow an out-of-reach `part_number` stacked tightly next to the element's own RefDes anchor.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Anchor-Stacked Reach Rescue).
    Inputs: `tok`, `row` (`_AssignRow`), `p` (`_AssignParams`), `d_ce`/`geom_d` distances px, and `tok_eff_radius`.
    Outputs: Adjusted distance `min(geom_d, anchor_gap + 0.35 * d_ce)` when within `1.9 * tok_eff_radius`
        of `row.el` and `max(36.0, 0.45 * search_radius)` of `row.anchor`, else `None`.
    """
    anchor = row.anchor
    if anchor is not None and tok.role == "part_number" and d_ce <= tok_eff_radius * 1.9:
        ax, ay, aw, ah = anchor.bbox
        tx, ty, tw, th = tok.bbox
        a_dx = max(0.0, ax - (tx + tw), tx - (ax + aw))
        a_dy = max(0.0, ay - (ty + th), ty - (ay + ah))
        if math.hypot(a_dx, a_dy) <= max(36.0, 0.45 * p.search_radius):
            return min(geom_d, math.hypot(a_dx, a_dy) + 0.35 * d_ce)
    return None


def _is_same_number_as_res_refdes(tok: AnnotatedTextToken, row: _AssignRow, p: _AssignParams) -> bool:
    """Reject assigning a resistor's own RefDes digits back to it as an overlapping bare value.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Self-RefDes Value Guard).
    Inputs: `tok` (`AnnotatedTextToken`), `row` (`_AssignRow`), and `p` (`_AssignParams`).
    Outputs: `True` during value passes when bare `tok.text` equals `str(row.el_res_num)` and `tok`
        overlaps (`>= 0.25`) or sits physically co-located with `row.anchor`, else `False`.
    """
    anchor = row.anchor
    if not (
        p.is_value_pass
        and row.el_res_num is not None
        and tok.comp_hint is None
        and (tok.text or "").strip() == str(row.el_res_num)
    ):
        return False
    if anchor is None:
        return False
    same_phys = (
        tok is anchor
        or _tokens_bbox_overlap_ratio(tok, anchor) >= 0.25
        or math.hypot(tok.cx - anchor.cx, tok.cy - anchor.cy)
        < max(
            10.0,
            0.45 * min(max(tok.bbox[2], tok.bbox[3]), max(anchor.bbox[2], anchor.bbox[3])),
        )
    )
    return bool(same_phys)


def _belongs_to_other_unassigned_refdes(
    tok: AnnotatedTextToken, row: _AssignRow, p: _AssignParams, d_ce: float
) -> bool:
    """Guard against stealing a token tightly stacked under or beside a different unassigned RefDes.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Cross-RefDes Theft Guard).
    Inputs: `tok`, `row` (`_AssignRow`), `p` (`_AssignParams` with `unassigned_refdes` and `dpi_scale`),
        and element distance `d_ce` in pixels.
    Outputs: `True` when `row.el.refdes` is set, `d_ce > 28 * dpi_scale`, and another unassigned RefDes
        with a distinct text sits tightly above or beside `tok`, else `False`.
    """
    el = row.el
    dpi_scale = p.dpi_scale
    unassigned_refdes = p.unassigned_refdes
    if unassigned_refdes and el.refdes is not None and d_ce > 28.0 * dpi_scale:
        return any(
            uref.text.upper() != el.refdes.upper()
            and (
                (abs(tok.cx - uref.cx) <= 18.0 * dpi_scale and 4.0 <= (tok.cy - uref.cy) <= 34.0 * dpi_scale)
                or (abs(tok.cy - uref.cy) <= 22.0 * dpi_scale and 4.0 <= abs(tok.cx - uref.cx) <= 38.0 * dpi_scale)
            )
            for uref in unassigned_refdes
        )
    return False


def _base_pair_cost(
    tok: AnnotatedTextToken,
    row: _AssignRow,
    p: _AssignParams,
    compat: float,
    eff_geom: float,
    partner: Optional[AnnotatedTextToken],
) -> float:
    """Compute base `(element, token)` cost from convexified distance, compatibility, and pair geometry.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Base Pair Cost).
    Inputs: `tok`, `row` (`_AssignRow`), `p` (`_AssignParams`), compatibility multiplier `compat`,
        scaled distance `eff_geom`, and optional paired `partner` token.
    Outputs: Positive base cost float blending paired RefDes+value geometry (`* 0.84` on RefDes pass),
        rewarding own-pair bare resistor values (`* 0.48`), and penalizing unpaired bare integers (`+18`/`+22`).
    """
    el = row.el
    anchor = row.anchor
    search_radius = p.search_radius
    is_value_pass = p.is_value_pass
    if (
        not is_value_pass
        and tok.role == "refdes"
        and el.comp_type in ("res", "varres", "cap", "polcap", "varcap")
        and partner is not None
    ):
        d_ce_v, geom_d_v, _ = _token_element_distance(partner, el)
        if d_ce_v <= row.eff_radius:
            geom_v_scaled = geom_d_v * row.large_el_norm
            eff_geom_v = geom_v_scaled * (1.0 + 0.85 * (geom_v_scaled / max(search_radius, 40.0)))
            joint_geom = 0.65 * eff_geom + 0.35 * eff_geom_v
            return (joint_geom + 4.0) * compat * 0.84
        return (eff_geom + 4.0) * compat
    if is_value_pass and el.comp_type in ("res", "varres") and tok.role == "value" and tok.comp_hint is None:
        is_own_pair = anchor is not None and partner is anchor
        if is_own_pair:
            return (eff_geom + 4.0) * 0.48
        return (eff_geom + 18.0) * compat
    if is_value_pass and el.comp_type in ("cap", "polcap") and tok.role == "value" and tok.comp_hint is None:
        return (eff_geom + 22.0) * compat
    return (eff_geom + 4.0) * compat


def _apply_pair_affinity(
    c_val: float,
    tok: AnnotatedTextToken,
    row: _AssignRow,
    p: _AssignParams,
    partner: Optional[AnnotatedTextToken],
) -> float:
    """Apply dual-token pair-lock, cross-swap penalty, and RefDes-anchor stacking affinity multipliers.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Pair & Anchor Affinity).
    Inputs: Base cost `c_val`, `tok`, `row` (`_AssignRow`), `p` (`_AssignParams`), and optional `partner`.
    Outputs: Scaled cost float applying `0.36x` own-pair bonus, `1.85x` cross-swap penalty,
        `1.45x` stray-token penalty, or `0.58x`/`0.62x`/`0.78x` anchor-proximity discounts.
    """
    el = row.el
    anchor = row.anchor
    dpi_scale = p.dpi_scale
    is_value_pass = p.is_value_pass
    if is_value_pass and el.comp_type in ("res", "varres", "cap", "polcap", "varcap") and partner is not None:
        if anchor is not None and partner is anchor:
            c_val *= 0.36
        elif partner.assigned_element_id is not None and partner.assigned_element_id != el.id:
            c_val *= 1.85
    elif is_value_pass and row.own_paired_val_in_reach and tok is not row.own_paired_val and partner is None:
        c_val *= 1.45
    elif anchor is not None:
        adx = abs(tok.cx - anchor.cx)
        ady = tok.cy - anchor.cy
        both_vert = (tok.bbox[3] > 1.25 * tok.bbox[2]) and (anchor.bbox[3] > 1.25 * anchor.bbox[2])
        if both_vert and abs(ady) <= 28.0 * dpi_scale and adx <= 46.0 * dpi_scale:
            c_val *= 0.58
        elif adx <= 28.0 * dpi_scale and -10.0 * dpi_scale <= ady <= 42.0 * dpi_scale:
            c_val *= 0.62
        elif math.hypot(tok.cx - anchor.cx, tok.cy - anchor.cy) <= 42.0 * dpi_scale:
            c_val *= 0.78
    return c_val


def _apply_orientation_affinity(
    c_val: float,
    tok: AnnotatedTextToken,
    row: _AssignRow,
    geom_d: float,
    is_inside: bool,
    partner: Optional[AnnotatedTextToken],
) -> float:
    """Adjust 2-terminal pair cost using parallel/perpendicular orientation and end-cap geometry.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Orientation Affinity).
    Inputs: Current cost `c_val`, `tok`, `row` (`_AssignRow`), edge distance `geom_d` px,
        `is_inside` flag, and optional paired `partner`.
    Outputs: Adjusted cost float (`0.82x` parallel high-score match, `1.08x`/`1.20x` distant
        perpendicular penalty, `1.14x` elongated end-cap penalty; unchanged for non-2-terminal parts).
    """
    el = row.el
    anchor = row.anchor
    bx, by, bw, bh = row.bx, row.by, row.bw, row.bh
    if el.comp_type not in ("res", "varres", "cap", "polcap", "varcap", "ind", "diode", "zener"):
        return c_val
    rot_u = str(el.rotation or "R0").upper()
    if bh > 1.25 * max(1, bw):
        el_vert, el_horiz = True, False
    elif bw > 1.25 * max(1, bh):
        el_vert, el_horiz = False, True
    else:
        el_vert = rot_u in ("R0", "R180")
        el_horiz = rot_u in ("R90", "R270")
    tok_tw, tok_th = tok.bbox[2], tok.bbox[3]
    if tok_th > 1.25 * max(1, tok_tw):
        tok_vert, tok_horiz = True, False
    elif tok_tw > 1.25 * max(1, tok_th):
        tok_vert, tok_horiz = False, True
    else:
        tok_vert = tok.direction in ("V", "V_DOWN")
        tok_horiz = not tok_vert
    if ((el_vert and tok_vert) or (el_horiz and tok_horiz)) and tok.score >= 0.56:
        c_val *= 0.82
    elif ((el_vert and tok_horiz) or (el_horiz and tok_vert)) and geom_d >= 16.0:
        c_val *= 1.08 if (tok_horiz and tok.score >= 0.72) else 1.20

    if (
        not is_inside
        and not (anchor is not None and partner is anchor)
        and el.comp_type in ("res", "varres", "cap", "polcap", "varcap", "ind")
    ):
        tx_p, ty_p, tw_p, th_p = tok.bbox
        dx_bp = max(bx - (tx_p + tw_p), 0.0, tx_p - (bx + bw))
        dy_bp = max(by - (ty_p + th_p), 0.0, ty_p - (by + bh))
        if bh > 1.45 * max(1, bw) and dy_bp > max(8.0, 0.35 * bw) and dx_bp <= 4.0:
            c_val *= 1.14
        elif bw > 1.45 * max(1, bh) and dx_bp > max(8.0, 0.35 * bh) and dy_bp <= 4.0:
            c_val *= 1.14
    return c_val


def _assignment_pair_cost(tok: AnnotatedTextToken, row: _AssignRow, p: _AssignParams) -> Optional[float]:
    """Evaluate total feasible assignment cost of pairing `tok` with `row.el`, or `None` if infeasible.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Cost Matrix Cell).
    Inputs: `tok` (`AnnotatedTextToken`), `row` (`_AssignRow`), and `p` (`_AssignParams`).
    Outputs: Confidence-weighted cost float combining compatibility, reach/anchor rescue, inside-body
        and RefDes guards, base cost, and pair/orientation affinities, or `None` when disallowed.
    """
    el = row.el
    compat = _compatibility_weight(tok, el)
    if compat is None:
        return None
    d_ce, geom_d, is_inside = _token_element_distance(tok, el)
    tok_eff_radius, tok_header_norm = _header_label_reach(tok, row, p, d_ce)
    if d_ce > tok_eff_radius:
        stacked_geom = _stacked_pn_near_anchor_geom(tok, row, p, d_ce, geom_d, tok_eff_radius)
        if stacked_geom is None:
            return None
        geom_d = stacked_geom

    if (
        p.is_value_pass
        and tok.comp_hint is None
        and is_inside
        and el.comp_type in ("res", "varres", "cap", "polcap", "varcap")
    ):
        if max(row.bw, row.bh) <= 95 and tok.score < 0.60:
            return None
        geom_d = geom_d / 0.55

    if _is_same_number_as_res_refdes(tok, row, p):
        return None
    if _belongs_to_other_unassigned_refdes(tok, row, p, d_ce):
        return None

    partner = p.paired_partner_map.get(id(tok)) if p.paired_partner_map else None

    geom_scaled = geom_d * tok_header_norm
    eff_geom = geom_scaled * (1.0 + 0.85 * (geom_scaled / max(p.search_radius, 40.0)))

    c_val = _base_pair_cost(tok, row, p, compat, eff_geom, partner)
    c_val = _apply_pair_affinity(c_val, tok, row, p, partner)
    c_val = _apply_orientation_affinity(c_val, tok, row, geom_d, is_inside, partner)

    c_val *= 1.12 - 0.18 * min(1.0, max(0.0, tok.score))
    return c_val


def _solve_global_assignment(
    elements: List[Element],
    cand_tokens: List[AnnotatedTextToken],
    *,
    search_radius: float,
    anchor_tokens: Optional[Dict[str, AnnotatedTextToken]] = None,
    blocked_element_ids: Optional[Set[str]] = None,
    unassigned_refdes: Optional[List[AnnotatedTextToken]] = None,
    paired_partner_map: Optional[Dict[int, AnnotatedTextToken]] = None,
    is_value_pass: bool = False,
) -> List[Tuple[int, int, float]]:
    """Solve minimum-cost 1-to-1 bipartite token-to-element assignment with dummy unmatch columns.

    Stage: Stage 7 (Semantic Labeling — Hungarian Assignment, Global Bipartite Solver).
    Inputs: `elements` and `cand_tokens` in image/tile pixel coords, `search_radius` px, and optional
        `anchor_tokens`, `blocked_element_ids`, `unassigned_refdes`, `paired_partner_map`, `is_value_pass`.
    Outputs: List of accepted `(el_idx, tok_idx, cost)` matches strictly cheaper than
        `unmatch_cost = max(search_radius * 0.82, 78.0)` via `scipy.optimize.linear_sum_assignment`.
    """
    n_el = len(elements)
    n_tok = len(cand_tokens)
    if n_el == 0 or n_tok == 0:
        return []

    blocked = blocked_element_ids or set()
    big_m = 1e6
    params = _AssignParams(
        search_radius=search_radius,
        dpi_scale=max(1.0, float(search_radius) / 95.0),
        is_value_pass=is_value_pass,
        unassigned_refdes=unassigned_refdes,
        paired_partner_map=paired_partner_map,
    )

    unmatch_cost = max(search_radius * 0.82, 78.0)
    cost = np.full((n_el, n_tok + n_el), big_m, dtype=np.float64)
    for i in range(n_el):
        cost[i, n_tok + i] = unmatch_cost

    feasible_any = False
    anchor_to_paired_val = _map_anchor_to_paired_value(cand_tokens, paired_partner_map, is_value_pass)

    for i, el in enumerate(elements):
        if el.id in blocked or el.comp_type in ("gnd", "ext_port"):
            continue
        row = _build_assignment_row(el, params, anchor_tokens, anchor_to_paired_val)
        for j, tok in enumerate(cand_tokens):
            c_val = _assignment_pair_cost(tok, row, params)
            if c_val is not None and c_val < unmatch_cost:
                cost[i, j] = c_val
                feasible_any = True

    if not feasible_any:
        return []

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if c < n_tok and cost[r, c] < unmatch_cost:
            matches.append((int(r), int(c), float(cost[r, c])))
    return matches


__all__ = [
    "_AssignParams",
    "_AssignRow",
    "_CROSS_FAMILY_FAMILY_AFFINITY",
    "_CROSS_FAMILY_REFDES_PREFIX_AFFINITY",
    "_CROSS_FAMILY_TYPE_AFFINITY",
    "_DIODE_REFDES_LEADING_CONFUSIONS",
    "_apply_orientation_affinity",
    "_apply_pair_affinity",
    "_assignment_pair_cost",
    "_base_pair_cost",
    "_belongs_to_other_unassigned_refdes",
    "_build_assignment_row",
    "_compatibility_weight",
    "_cross_family_compatibility_weight",
    "_detect_ic_pin_tokens",
    "_detect_symbol_body_cc_artifacts",
    "_header_label_reach",
    "_is_same_number_as_res_refdes",
    "_load_cross_family_tables",
    "_map_anchor_to_paired_value",
    "_same_family_compatibility_weight",
    "_solve_global_assignment",
    "_stacked_pn_near_anchor_geom",
]
