"""Cost matrix, compatibility weights, IC-pin token guard, and Hungarian assignment solver."""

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
    """Identify bare unitless 2-digit integers (`10..44`, `role='value', comp_hint=None`)
    sitting along a large IC/op-amp perimeter accompanied by pin-number digits, so IC pin
    numbers never steal resistor/capacitor value slots or clipped RefDeses."""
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


def _detect_association_ghost_tokens(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[Set[int], Set[int]]:
    """Association-only token filter returning `(set(), ic_pin_tok_ids)`."""
    return set(), _detect_ic_pin_tokens(elements, tokens)


def _same_family_compatibility_weight(
    tok: AnnotatedTextToken, ctype: str, hint: str, e_fam: Optional[str]
) -> float:
    """Distance-cost multiplier when token hint and element share a semantic family."""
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
        if hint in ("nmos", "pmos", "njf", "pjf"):
            return 0.95
    return 0.62


def _cross_family_compatibility_weight(
    tok: AnnotatedTextToken,
    ctype: str,
    hint: str,
    t_fam: Optional[str],
    e_fam: Optional[str],
) -> Optional[float]:
    """Declarative cross-family domain affinities plus crystal shorthand frequency allowance."""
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
    """
    Return a distance-cost multiplier (< 1.0 = strong compatible preference, > 1.0 = weak fallback,
    None = strictly incompatible) for assigning `tok` to `el`.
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

    t_fam = _family_of(hint)
    e_fam = _family_of(ctype)
    if t_fam == e_fam:
        return _same_family_compatibility_weight(tok, ctype, hint, e_fam)

    return _cross_family_compatibility_weight(tok, ctype, hint, t_fam, e_fam)


@dataclass
class _AssignParams:
    """Per-solve constants shared by every (element, token) cost evaluation."""

    search_radius: float
    dpi_scale: float
    is_value_pass: bool
    unassigned_refdes: Optional[List[AnnotatedTextToken]]
    paired_partner_map: Optional[Dict[int, AnnotatedTextToken]]


@dataclass
class _AssignRow:
    """Per-element geometry and anchor context for one cost-matrix row."""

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
    """Map each RefDes anchor token id to its tightly paired value token in this value-pass batch,
    so stray noise tokens (e.g. tiny '4P' near C20) don't steal from a paired 'C20 15P' block."""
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
    """Return (tok_eff_radius, tok_header_norm).

    Prominent header RefDes/part_number labels sitting cleanly above a transistor/IC/op-amp
    (e.g. 'Q101 2SC1923-O', 'TR03'/'TR04', 'TA7060' above opamp2) get wider reach AND proportional
    cost normalization so valid stage headers don't exceed `unmatch_cost`.
    """
    el = row.el
    bx, bw, bh = row.bx, row.bw, row.bh
    tok_eff_radius = row.eff_radius
    tok_header_norm = row.large_el_norm
    if (
        not p.is_value_pass
        and el.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "ic", "opamp", "opamp2")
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
    """For an out-of-reach token: allow a part_number stacked right beside/under the element's OWN
    assigned RefDes (e.g. 'D902' + '1S1885'). Returns the adjusted geom_d, or None to skip."""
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
    """Never assign the same numeric ID as both a resistor's RefDes number and its bare value
    unless two physically separate, non-overlapping OCR tokens exist with that number."""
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
    """Guard against stealing a value/part_number tightly stacked beneath or beside a DIFFERENT
    unassigned RefDes label (e.g. R7L stealing R3L's stacked '10k')."""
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
    """Joint dual-token pair affinity & cross-swap guard (value pass) and stacked-label affinity."""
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
    """Parallel-orientation affinity for 2-terminal components using the token reading direction
    (`tok.direction`, with bbox fallback), plus perpendicular end-cap disambiguation."""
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
    """Cost of assigning `tok` to `row.el`, or None when the pair is infeasible."""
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
    """
    Solve global minimum-cost 1-to-1 bipartite assignment between `elements` and `cand_tokens`
    using SciPy's Hungarian algorithm (`linear_sum_assignment`) with calibrated per-element
    dummy unmatch columns and DPI-invariant mildly convex distance costs (preventing
    multi-element domino chain shifts when one neighbor's label was missed by OCR).
    Returns list of (el_idx, tok_idx, cost) for accepted assignments.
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
    "_detect_association_ghost_tokens",
    "_detect_ic_pin_tokens",
    "_header_label_reach",
    "_is_same_number_as_res_refdes",
    "_load_cross_family_tables",
    "_map_anchor_to_paired_value",
    "_same_family_compatibility_weight",
    "_solve_global_assignment",
    "_stacked_pn_near_anchor_geom",
]
