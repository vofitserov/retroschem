"""Token -> component association (global Hungarian assignment passes)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..vintage_library import format_si_value
from ..vector_decomp.schema import AnnotatedTextToken, DetectedElement
from .common import (
    _DIODE_TYPES,
    _TRANSISTOR_TYPES,
    _extract_res_refdes_num,
    _family_of,
    _get_token_extra,
    _hints_same_family,
    _load_ocr_normalizations,
    _median_element_span,
    _set_token_extra,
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
from .repair import _repair_noisy_refdes_pair
from .classify import _format_normalized_value, _match_part_number, classify_text_token
from .associate_res import (
    _find_res_refdes_value_pairs,
    _guard_adjacent_cap_voltage_tokens,
    _recover_clipped_resistor_refdes,
    _resolve_contextual_rkm_subohm,
)


def _link_stacked_multi_refdes(tokens: List[AnnotatedTextToken]) -> None:
    """
    Link detached multiplicity suffixes ('x2', '×4'), standalone `multi_refdes`
    (e.g. 'Q1, Q2'), noisy subscript callout headers ('Qs, Q6', 'Q14, Qt5',
    'Dr~ D10', 'Qn,' + 'Q12'), AND single-device callout `refdes` ('Q3' above
    '2SC945A', 'Q3' beside '2SC461') with their companion `part_number` token.
    """
    # 0. Merge detached multiplicity suffix tokens ('x2', '×2', 'X4', '× 4') directly right of a part_number
    for pt in tokens:
        if pt.role != "part_number":
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(r"(?i)[x×]\s*[2-6]\s*$", raw_p):
            continue
        px0, py0, pw, ph = pt.bbox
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
            mx0 = mt.bbox[0]
            gap_x = mx0 - px1
            if -16.0 <= gap_x <= best_dx and abs(mt.cy - pt.cy) <= max(28.0, 0.85 * ph):
                best_dx = max(0.0, gap_x)
                best_mt = mt
                best_k = m_mult.group(1)
        if best_mt is not None and best_k is not None:
            pt.raw_text = f"{raw_p} x{best_k}"
            best_mt.assigned_element_id = "merged_mult"

    # 0b. Preserve implicit x2 multiplicity when raw_text has an unreadable 2-item comma RefDes header
    #     (e.g. 'Qw, Q 2SC1312' or 'Qn,Q: 2SA697') without an explicit 'x2' suffix yet
    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        raw_p = (pt.raw_text or "").strip()
        if re.search(r"(?i)[x×]\s*[2-6]\s*$", raw_p):
            continue
        if re.match(r"^[QD][0-9A-Za-z.:?]{0,3}\s*,\s*[QD][0-9A-Za-z.:?]{0,3}\s+", raw_p, re.IGNORECASE):
            pt.raw_text = f"{raw_p} x2"

    # 1. Link clean standalone `multi_refdes` tokens to immediately adjacent `part_number`
    for mt in tokens:
        if mt.role != "multi_refdes" or len(mt.refdes_list) < 2:
            continue
        if any(
            pt.role == "part_number" and pt.refdes_list == mt.refdes_list
            and math.hypot(pt.cx - mt.cx, pt.cy - mt.cy) <= 160.0
            for pt in tokens
        ):
            continue
        best_pt: Optional[AnnotatedTextToken] = None
        best_rank = float("inf")
        mx0, my0, mw, mh = mt.bbox
        mx1 = mx0 + mw
        my1 = my0 + mh
        for pt in tokens:
            if pt.role != "part_number" or len(pt.refdes_list) >= 2:
                continue
            if not _hints_same_family(mt.comp_hint, pt.comp_hint):
                continue
            px0, py0, pw, ph = pt.bbox
            dx = pt.cx - mt.cx
            dy = pt.cy - mt.cy
            # Stacked vertical header (multi_refdes directly above part_number)
            gap_y = py0 - my1
            is_stacked = (
                abs(dx) <= max(125.0, 0.65 * (mw + pw))
                and -16.0 <= gap_y <= max(65.0, 1.5 * ph)
                and -16.0 <= dy <= max(80.0, 1.8 * ph + 0.5 * mh)
            )
            # Inline horizontal header (multi_refdes immediately left of part_number, e.g. 'D5, D6' + 'W06A')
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

    # 2. Link noisy vintage subscript pair/range headers (single box like 'Qs, Q6' / 'Dr~ D10' /
    #    'Q14, Qt5' / 'Ds, De', OR two adjacent tokens like 'Qn,' + 'Q12') sitting above/left of a part_number
    for pt in tokens:
        if pt.role != "part_number" or len(pt.refdes_list) >= 2:
            continue
        px0, py0, pw, ph = pt.bbox
        above_left: List[AnnotatedTextToken] = []
        for ht in tokens:
            if ht is pt or ht.role in ("part_number", "value", "net"):
                continue
            dx = pt.cx - ht.cx
            dy = pt.cy - ht.cy
            if (abs(dx) <= max(135.0, 0.75 * pw + 55.0) and -14.0 <= dy <= 76.0) or (
                -14.0 <= dx <= max(145.0, 0.75 * pw + 75.0) and abs(dy) <= 30.0
            ):
                above_left.append(ht)

        if not above_left:
            continue

        # 2a. Single noisy header box (e.g. 'Qs, Q6', 'Q14, Qt5', 'Ds, De', 'Dr~ D10', 'Qn, Q8')
        best_refs: List[str] = []
        best_d = 140.0
        for ht in above_left:
            refs, rhint = _repair_noisy_refdes_pair(ht.raw_text or ht.text)
            if len(refs) >= 2 and _hints_same_family(rhint, pt.comp_hint):
                d = math.hypot(pt.cx - ht.cx, pt.cy - ht.cy)
                if d < best_d:
                    best_d = d
                    best_refs = refs

        # 2b. Two side-by-side header fragments on same line (e.g. 'Qn,' + 'Q12' above '2SB596')
        if not best_refs and len(above_left) >= 2:
            above_left.sort(key=lambda t: t.cx)
            for i in range(len(above_left)):
                ta = above_left[i]
                for j in range(i + 1, len(above_left)):
                    tb = above_left[j]
                    if abs(ta.cy - tb.cy) > 22.0:
                        continue
                    gap = tb.bbox[0] - (ta.bbox[0] + ta.bbox[2])
                    if -10.0 <= gap <= 65.0:
                        combined = f"{(ta.raw_text or ta.text).strip()} {(tb.raw_text or tb.text).strip()}"
                        refs, rhint = _repair_noisy_refdes_pair(combined)
                        if len(refs) >= 2 and _hints_same_family(rhint, pt.comp_hint):
                            d = math.hypot(pt.cx - 0.5 * (ta.cx + tb.cx), pt.cy - 0.5 * (ta.cy + tb.cy))
                            if d < best_d:
                                best_d = d
                                best_refs = refs

        if best_refs:
            pt.refdes_list = best_refs

    # 3. Also link single-device '<RefDes>' sitting right above/left of an unlinked 'part_number'
    #    (e.g. 'Q3' above '2SC945A', 'D2' above '1S2473', 'Q6' beside '2SC945', 'Q1' beside '2SK55',
    #     and Toshiba/Pioneer high-DPI 'Q401' above 'RC4558P' / 'Q103' above 'HA11211')
    for pt in tokens:
        if pt.role != "part_number" or pt.refdes_list:
            continue
        pt_scale = max(1.0, min(3.0, float(pt.bbox[3]) / 36.0))
        best_rt: Optional[AnnotatedTextToken] = None
        best_d = 105.0 * pt_scale
        pt_fam = _family_of(pt.comp_hint)
        for rt in tokens:
            if rt.role != "refdes":
                continue
            same_fam = _hints_same_family(rt.comp_hint, pt.comp_hint) or (
                rt.text.upper().startswith("Q") and pt_fam in ("ic", "opamp")
            )
            if not same_fam:
                continue
            # Stacked right above or directly to the left of the part_number
            # (also support wide high-DPI inline headers like 'Q101' beside '2SC1923-O' via box-edge gap!)
            dx = pt.cx - rt.cx
            dy = pt.cy - rt.cy
            d = math.hypot(dx, dy)
            rx0, ry0, rw, rh = rt.bbox
            px0, py0, pw, ph = pt.bbox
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


def _detect_text_interior_vec_ghosts(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
) -> Set[str]:
    """
    When YOLO (`vis_*`) is active alongside vector fallback (`vec_*`), identify tiny
    `vec_*` false-positive artifacts sitting directly inside an OCR text glyph box
    (e.g., triangle inside '4' of 'Q401', strokes inside 'C423'/'C501') so they never
    steal RefDes/PartNumber/Value labels away from genuine `vis_*` components!
    Returns empty set on pure vector-only / synthetic unit-test runs (zero `vis_*`).
    """
    vis_els = [e for e in elements if str(e.id).startswith("vis_") and e.comp_type != "gnd"]
    if not vis_els:
        return set()
    vec_els = [e for e in elements if str(e.id).startswith("vec_") and e.comp_type != "gnd"]
    if not vec_els:
        return set()

    non_ic_spans = [
        max(e.bbox[2], e.bbox[3])
        for e in vis_els
        if e.comp_type not in ("ic", "transformer", "opamp", "opamp2")
    ]
    med_vis_span = float(np.median(non_ic_spans)) if non_ic_spans else 44.0
    has_vis_ic_opamp = any(e.comp_type in ("ic", "opamp", "opamp2") for e in vis_els)
    dom_toks = [
        t for t in tokens
        if t.role in ("refdes", "part_number", "value", "multi_refdes")
        and t.bbox[2] >= 12 and t.bbox[3] >= 12
    ]

    ghost_ids: Set[str] = set()
    for el in vec_els:
        ex, ey, ew, eh = el.bbox
        e_span = max(ew, eh)
        e_area = float(max(1, ew * eh))
        if has_vis_ic_opamp and el.comp_type in ("opamp", "opamp2", "ic") and e_span < 0.72 * med_vis_span:
            ghost_ids.add(el.id)
            continue
        if e_span >= 0.78 * med_vis_span:
            continue
        for tok in dom_toks:
            tx, ty, tw, th = tok.bbox
            t_area = float(max(1, tw * th))
            if e_area > 0.45 * t_area:
                continue
            ix0, iy0 = max(ex, tx), max(ey, ty)
            ix1, iy1 = min(ex + ew, tx + tw), min(ey + eh, ty + th)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                if (inter / e_area) >= 0.55:
                    ghost_ids.add(el.id)
                    break
    return ghost_ids


def _detect_association_ghost_tokens(
    elements: Sequence[DetectedElement],
    tokens: Sequence[AnnotatedTextToken],
) -> Tuple[Set[int], Set[int]]:
    """
    Identify Layer-5 association-only token filters (WITHOUT modifying or removing any
    Layer-2 OCR tokens):
      1. `ghost_tok_ids`:
         - Cross-line vertical ghosts from the 90° CW pass whose tall bbox spans across
           >= 2 vertically stacked horizontal labels (e.g. Toshiba 'R8' reading the left
           edge of 'R115' + '820', or '2K' reading the right edge of 'R112' + '68K').
         - Strongly horizontal-aspect low-confidence `V`/`V_DOWN` 2-char hallucinations
           (e.g. wide `82x39` box misread as `'Im'` at `sc=0.41` over a resistor body).
      2. `ic_pin_tok_ids`:
         - Bare unitless 2-digit integers (`10..44`, `role='value', comp_hint=None`)
           sitting along a large IC/op-amp perimeter accompanied by pin-number digits,
           so IC pin numbers never steal resistor/capacitor value slots or clipped RefDeses!
    """
    ghost_tok_ids: Set[int] = set()
    ic_pin_tok_ids: Set[int] = set()

    horiz_toks = [
        t for t in tokens
        if t.direction == "H"
        and t.bbox[2] > 1.10 * max(1, t.bbox[3])
        and t.role in ("refdes", "value", "part_number", "multi_refdes", "other")
    ]

    for tok in tokens:
        if tok.role not in ("refdes", "value"):
            continue
        tx, ty, tw, th = tok.bbox
        tx1, ty1 = tx + tw, ty + th

        # 1a. Aspect-contradictory low-conf vertical 2-char hallucination (e.g. 'Im' on 82x39 H box)
        raw_s = (tok.raw_text or tok.text or "").strip()
        if (
            tok.direction in ("V", "V_DOWN")
            and tw >= 1.50 * max(1, th)
            and tok.score < 0.56
            and len(raw_s) <= 2
        ):
            ghost_tok_ids.add(id(tok))
            continue

        # 1b. Cross-line vertical ghost spanning >= 2 vertically stacked horizontal tokens
        is_tall_v = (th > 1.25 * max(1, tw)) or (tok.direction in ("V", "V_DOWN") and th > tw)
        if is_tall_v and horiz_toks:
            overlapped_h: List[AnnotatedTextToken] = []
            for ht in horiz_toks:
                if ht is tok:
                    continue
                hx, hy, hw, hh = ht.bbox
                ix0, iy0 = max(tx, hx), max(ty, hy)
                ix1, iy1 = min(tx1, hx + hw), min(ty1, hy + hh)
                if ix1 > ix0 and iy1 > iy0:
                    if (ix1 - ix0) >= 0.25 * min(tw, hw) and (iy1 - iy0) >= 0.25 * min(th, hh):
                        overlapped_h.append(ht)
            if len(overlapped_h) >= 2:
                overlapped_h.sort(key=lambda t: t.cy)
                # Confirm at least two overlapped horizontal tokens sit on distinct vertical rows
                found_stack = False
                for a_i in range(len(overlapped_h)):
                    ha = overlapped_h[a_i]
                    for b_i in range(a_i + 1, len(overlapped_h)):
                        hb = overlapped_h[b_i]
                        if abs(hb.cy - ha.cy) >= 0.50 * min(ha.bbox[3], hb.bbox[3]):
                            # Require horizontal alignment between the stacked rows and clean domain/score superiority
                            h_ov = min(ha.bbox[0] + ha.bbox[2], hb.bbox[0] + hb.bbox[2]) - max(ha.bbox[0], hb.bbox[0])
                            has_dom = (ha.role in ("refdes", "value", "part_number")) or (hb.role in ("refdes", "value", "part_number"))
                            max_h_sc = max(ha.score, hb.score)
                            if h_ov > 0 and has_dom and (tok.score < 0.78 or max_h_sc > tok.score + 0.08):
                                found_stack = True
                                break
                    if found_stack:
                        break
                if found_stack:
                    ghost_tok_ids.add(id(tok))
                    continue

    # 2. IC / Op-Amp perimeter bare pin-number guard
    ic_els = [
        e for e in elements
        if e.comp_type in ("ic", "opamp", "opamp2") and max(e.bbox[2], e.bbox[3]) >= 90
    ]
    if ic_els:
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
                # Confirm this IC actually has other pin-like numbers along its perimeter
                ic_pin_neighbors = sum(
                    1 for pt in pin_like_toks
                    if pt is not tok and _token_element_distance(pt, ic_el)[0] <= 42.0
                )
                if ic_pin_neighbors < 2:
                    continue
                # Ensure not tightly hugging a passive element far closer than the IC
                closer_passive = any(
                    _token_element_distance(tok, pel)[0] <= min(20.0, 0.75 * max(1.0, d_ic))
                    for pel in passive_els
                )
                if not closer_passive:
                    ic_pin_tok_ids.add(id(tok))
                    break

    return ghost_tok_ids, ic_pin_tok_ids


def _compatibility_weight(tok: AnnotatedTextToken, el: DetectedElement) -> Optional[float]:
    """
    Return a distance-cost multiplier (< 1.0 = strong compatible preference, > 1.0 = weak fallback,
    None = strictly incompatible) for assigning `tok` to `el`.
    """
    ctype = el.comp_type
    if ctype == "gnd":
        return None

    tok_extra = _get_token_extra(tok)
    if tok_extra.get("dc_voltage_note") or tok_extra.get("gnd_hatch_artifact"):
        return None
    # Strictly filter DC voltage callouts ('1.5V', '3.1V', '2.4V', '5.6V') BEFORE crystal
    # frequency or passive value binding (only allowed on voltage/zener symbols)!
    if tok_extra.get("dc_voltage_callout") and ctype not in ("voltage", "zener"):
        return None

    hint = tok.comp_hint
    t_fam = _family_of(hint)
    e_fam = _family_of(ctype)

    # Neutral bare numeric values (e.g. '47', '100', '220', '390', '470'): allowed on resistors &
    # caps/polcaps with strictly weaker preference than explicit-unit values (never on varcaps!)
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

    # Exact type match -> strongest preference
    if hint == ctype:
        if ctype in ("res", "varres", "cap", "polcap", "varcap") and tok.role == "value":
            return 0.45
        if ctype in ("ic", "antenna", "zener", "crystal"):
            return 0.48
        return 0.52

    # Same semantic family (e.g. Q1(npn) <-> pnp/njf, 47u(polcap) <-> cap, VR1(varres) <-> res, VC1(varcap) <-> cap)
    if t_fam == e_fam:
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

    # Declarative cross-family domain affinities (loaded from ocr_normalizations.json):
    # covers standard vintage conventions (Q* for ICs/op-amps, T* for 2-pin resonators/crystals,
    # IC* <-> op-amp triangles, antenna impedance on res/ind, zener <-> voltage fallback).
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
    # ONLY when frequency >= 15kHz so resistor/misread DC-voltage values like '1.5K' (from '1.5V'!),
    # '2.2K', '3.3K', '5.6K', '10K' NEVER bind to a crystal as '1.5kHz'!
    if (
        tok.role == "value"
        and ctype == "crystal"
        and hint == "res"
    ):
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

    # Strictly block cross-family label stealing (e.g. R1/10k on a cap, C1/10n on a resistor, BC109 on a diode)
    return None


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

    el: DetectedElement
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
    el: DetectedElement,
    p: _AssignParams,
    anchor_tokens: Optional[Dict[str, AnnotatedTextToken]],
    anchor_to_paired_val: Dict[int, AnnotatedTextToken],
) -> _AssignRow:
    search_radius = p.search_radius
    is_value_pass = p.is_value_pass
    bx, by, bw, bh = el.bbox
    eff_radius = max(search_radius, min(180.0, 0.9 * max(bw, bh) + 55.0))
    large_el_norm = (search_radius / eff_radius) if (eff_radius > search_radius and el.comp_type in ("ic", "opamp", "opamp2", "transformer")) else 1.0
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
        # Joint dual-token (RefDes, Value) stack scoring in the RefDes pass:
        # blend the companion value's proximity so stacked pairs bind to the right component.
        d_ce_v, geom_d_v, _ = _token_element_distance(partner, el)
        if d_ce_v <= row.eff_radius:
            geom_v_scaled = geom_d_v * row.large_el_norm
            eff_geom_v = geom_v_scaled * (1.0 + 0.85 * (geom_v_scaled / max(search_radius, 40.0)))
            joint_geom = 0.65 * eff_geom + 0.35 * eff_geom_v
            return (joint_geom + 4.0) * compat * 0.84
        return (eff_geom + 4.0) * compat
    if is_value_pass and el.comp_type in ("res", "varres") and tok.role == "value" and tok.comp_hint is None:
        # Neutral bare E24 resistor integer: strongly yield to explicit-unit values
        # unless tightly paired with THIS element's own RefDes anchor.
        is_own_pair = (anchor is not None and partner is anchor)
        if is_own_pair:
            return (eff_geom + 4.0) * 0.48
        return (eff_geom + 18.0) * compat
    if is_value_pass and el.comp_type in ("cap", "polcap") and tok.role == "value" and tok.comp_hint is None:
        # Neutral bare integer on cap/polcap: yield strongly to explicit-unit ('560P', '0.47/10', '47/25').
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
        # Element's own RefDes already has a tightly paired value token in reach;
        # discourage stray unpaired noise tokens (e.g. '4P' overriding 'C20 15P').
        c_val *= 1.45
    elif anchor is not None:
        # DPI-scaled stacked / side-by-side label affinity (horizontal stacks & vertical side-by-side)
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
        c_val *= (1.08 if (tok_horiz and tok.score >= 0.72) else 1.20)

    # Gently penalize tokens sitting strictly off the narrow axial end-caps of clearly oriented
    # passives (likely belonging to an end-to-end stacked neighbor) when a flank token can claim it.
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

    # Guard against low-conf bare unhinted integers sitting directly inside a small 2-terminal
    # symbol body (e.g. curved capacitor plate misread as '33'), and never give bare unhinted
    # integers the `0.55x` inside-bbox bonus over explicit-unit values.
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

    # Mildly convex DPI-invariant distance prevents multi-component domino chain shifts
    geom_scaled = geom_d * tok_header_norm
    eff_geom = geom_scaled * (1.0 + 0.85 * (geom_scaled / max(p.search_radius, 40.0)))

    c_val = _base_pair_cost(tok, row, p, compat, eff_geom, partner)
    c_val = _apply_pair_affinity(c_val, tok, row, p, partner)
    c_val = _apply_orientation_affinity(c_val, tok, row, geom_d, is_inside, partner)

    # Confidence tie-breaker favoring clean OCR readings over low-conf ghosts
    c_val *= (1.12 - 0.18 * min(1.0, max(0.0, tok.score)))
    return c_val


def _solve_global_assignment(
    elements: List[DetectedElement],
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

    # Cost matrix: rows = elements, cols = cand_tokens + n_el dummy "no-token" columns.
    # Keep `unmatch_cost` UNIFORM across all rows so larger components (ICs, transformers) never
    # receive an artificial unmatch-subsidy to steal tokens from smaller neighbors; instead,
    # large-element distances are normalized by `search_radius / eff_radius`.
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


def _refine_comp_type_from_evidence(el: DetectedElement, hint: Optional[str], source: str) -> None:
    """
    Refine `el.comp_type` when OCR provides strong, unambiguous domain evidence.
    Records `el.annotations['type_refined_from']` whenever `comp_type` changes.
    """
    if not hint or hint == el.comp_type or el.comp_type in ("gnd", "ext_port"):
        return

    old = el.comp_type
    new_type: Optional[str] = None

    if source == "part_number":
        # Unambiguous semiconductor / op-amp / IC part numbers override generic family detections
        if hint in _TRANSISTOR_TYPES and old in _TRANSISTOR_TYPES:
            new_type = hint
            if {old, hint} == {"npn", "pnp"}:
                from ..vision_model.polarity_tta import part_number_overrides_polarity

                if not part_number_overrides_polarity(el.annotations, old, hint):
                    new_type = None
        elif hint in _DIODE_TYPES and old in _DIODE_TYPES:
            new_type = hint
        elif hint == "opamp2" and old in ("opamp", "ic"):
            new_type = "opamp2"
        elif hint == "opamp" and old in ("ic", "opamp2"):
            new_type = "opamp"
        elif hint == "ic" and old in ("opamp", "opamp2", "ic"):
            new_type = "ic"
    elif source == "refdes":
        if hint == "varres" and old == "res":
            new_type = "varres"
        elif hint == "varcap" and old == "cap":
            new_type = "varcap"
        elif hint == "zener" and old == "diode":
            new_type = "zener"
        elif hint == "antenna" and old in ("ind", "antenna"):
            new_type = "antenna"
        elif hint == "ic" and old == "ic":
            new_type = "ic"
        elif hint == "njf" and old in ("npn", "pnp"):
            # RefDes 'J1' on a transistor symbol strongly indicates JFET
            new_type = "njf"
        elif hint == "nmos" and old in ("npn", "pnp"):
            new_type = "nmos"
    elif source == "value":
        if hint == "zener" and old == "diode":
            new_type = "zener"
        elif hint == "polcap" and old in ("cap", "voltage"):
            new_type = "polcap"
        elif hint == "antenna" and old == "antenna":
            new_type = "antenna"
    elif source == "cross_family":
        if hint in ("polcap", "cap", "varcap", "res", "varres", "diode", "zener", "ind", "npn", "pnp", "njf", "pjf", "opamp"):
            new_type = hint

    if new_type and new_type != old:
        el.annotations.setdefault("type_refined_from", old)
        if old in _DIODE_TYPES and new_type in _DIODE_TYPES:
            from ..vector_decomp.diode_verifier import sync_diode_zener_rotation

            sync_diode_zener_rotation(el, new_type)
        else:
            el.comp_type = new_type


def _apply_part_number_to_element(
    el: DetectedElement,
    tok: AnnotatedTextToken,
    *,
    shared_legend: Optional[str] = None,
) -> None:
    """Attach a part_number token to `el`, refine `el.comp_type`, and populate metadata."""
    el.part_number = tok.text
    _refine_comp_type_from_evidence(el, tok.comp_hint, source="part_number")

    # Populate spice_model if matched in VINTAGE_MODELS
    pn_match = _match_part_number(tok.text)
    if pn_match and pn_match[2]:
        el.annotations["spice_model"] = pn_match[2]
    if shared_legend:
        el.annotations["shared_legend"] = shared_legend

    roles = el.annotations.setdefault("token_roles", [])
    if "part_number" not in roles:
        roles.append("part_number")


_BJT_FET_TYPES = ("npn", "pnp", "njf", "pjf", "nmos", "pmos")
_RE_MULT_SUFFIX = r"(?i)[x×]\s*[2-6]\s*$"


@dataclass
class _AnnotateCtx:
    """Shared state threaded through the association passes of `annotate_elements_with_ocr`."""

    elements: List[DetectedElement]
    tokens: List[AnnotatedTextToken]
    search_radius: float
    med_span: float
    is_large_sheet_cluster: bool
    stage_res_refdes_context: Optional[Sequence[Tuple[float, float, int, str]]]
    vec_ghost_ids: Set[str]
    ghost_tok_ids: Set[int]
    val_excluded_tok_ids: Set[int]
    refdes_anchor: Dict[str, AnnotatedTextToken] = field(default_factory=dict)
    assigned_scores: Dict[str, List[float]] = field(default_factory=dict)

    @property
    def is_single_stage(self) -> bool:
        return (not self.is_large_sheet_cluster) and (len(self.elements) <= 85)


def _add_token_role(el: DetectedElement, role: str) -> None:
    roles = el.annotations.setdefault("token_roles", [])
    if role not in roles:
        roles.append(role)


def _auto_scale_search_radius(
    elements: List[DetectedElement], search_radius: float, is_large_sheet_cluster: bool
) -> float:
    """Continuous scale-relative search radius with zero step-function discontinuities."""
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


def _suppress_gnd_hatch_and_dc_callouts(
    elements: List[DetectedElement], tokens: List[AnnotatedTextToken]
) -> None:
    """Demote GND hatch strokes misread as '77'/'777'/'7777' near GND symbols, and DC bias voltage
    callouts ('3.1V', '2.4V', ...) near IC/transistor nodes rather than a genuine voltage/zener."""
    _gnd_els = [el for el in elements if el.comp_type == "gnd"]
    _volt_zener_els = [el for el in elements if el.comp_type in ("voltage", "zener")]
    _ic_bjt_els = [el for el in elements if el.comp_type in ("ic", "opamp", "opamp2", "npn", "pnp", "njf", "pjf", "nmos", "pmos")]
    for tok in tokens:
        t_clean = re.sub(r"[^A-Za-z0-9.+-]", "", (tok.raw_text or tok.text or "").strip())
        if _gnd_els and re.fullmatch(r"7{2,4}", t_clean):
            for gel in _gnd_els:
                gw, gh = gel.bbox[2], gel.bbox[3]
                if _token_element_distance(tok, gel)[0] <= max(48.0, 1.45 * max(gw, gh)):
                    tok.role = "other"
                    tok.comp_hint = None
                    _set_token_extra(tok, {"gnd_hatch_artifact": True})
                    break
        if tok.role == "value" and _get_token_extra(tok).get("dc_voltage_callout"):
            # Decimal voltage callouts are ONLY allowed on a tightly adjacent real zener/voltage
            # symbol strictly closer than any IC/transistor body; otherwise a DC bias callout.
            d_vz = min((_token_element_distance(tok, e)[0] for e in _volt_zener_els), default=1e9)
            d_act = min((_token_element_distance(tok, e)[0] for e in _ic_bjt_els), default=1e9)
            if d_vz > 38.0 or d_act < d_vz:
                tok.role = "other"
                tok.comp_hint = None
                _set_token_extra(tok, {"dc_voltage_note": True})


def _pass1_assign_refdes(ctx: _AnnotateCtx) -> None:
    """Pass 1: single-device RefDes global assignment (with joint (RefDes, Value) pair scoring)."""
    elements, tokens = ctx.elements, ctx.tokens
    # Pre-link tight (RefDes, Value) label pairs (resistors + explicit-unit capacitors)
    ref_to_val_pair, _ = _find_res_refdes_value_pairs(
        tokens,
        allow_assigned_refdes=False,
        search_radius=ctx.search_radius,
        include_caps=True,
        excluded_token_ids=ctx.val_excluded_tok_ids,
    )
    single_ref_toks = [
        t for t in tokens
        if t.role == "refdes" and t.assigned_element_id is None and id(t) not in ctx.ghost_tok_ids
    ]
    ref_matches = _solve_global_assignment(
        elements,
        single_ref_toks,
        search_radius=ctx.search_radius,
        blocked_element_ids=ctx.vec_ghost_ids,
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

        # Preserve orig_refdes whenever canonicalization/repair changed it (e.g. TR1 -> Q1)
        info = classify_text_token(tok.raw_text)
        orig_ref = info.get("orig_refdes")
        if orig_ref and orig_ref.upper() != tok.text.upper():
            el.annotations["orig_refdes"] = orig_ref
        elif tok.raw_text.strip().upper() != tok.text.upper():
            raw_clean = _strip_edge_noise(tok.raw_text)
            if raw_clean and raw_clean.upper() != tok.text.upper():
                el.annotations["orig_refdes"] = raw_clean

        _add_token_role(el, "refdes")
        _refine_comp_type_from_evidence(el, tok.comp_hint, source="refdes")


def _pass1b_recover_refdes(ctx: _AnnotateCtx) -> None:
    """Pass 1b: stage-local clipped resistor RefDes recovery, post-Pass-1 sub-ohm RKM, and confused diode RefDes."""
    _recover_clipped_resistor_refdes(
        ctx.elements,
        ctx.tokens,
        search_radius=ctx.search_radius,
        refdes_anchor=ctx.refdes_anchor,
        assigned_scores=ctx.assigned_scores,
        stage_context=ctx.stage_res_refdes_context,
        blocked_token_ids=ctx.val_excluded_tok_ids,
        blocked_element_ids=ctx.vec_ghost_ids,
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
    """Recover diode/zener RefDes where leading 'D' suffered OCR glyph confusion ('0'/'O' -> 'D'),
    across standard numeric diode RefDes (e.g. '0807' -> 'D807', 'O12' -> 'D12', 'O5' -> 'D5')."""
    elements, tokens = ctx.elements, ctx.tokens
    used_refs_upper = {e.refdes.upper() for e in elements if e.refdes}
    has_zero_padded_refs = any(
        bool(re.fullmatch(r"[A-Z]{1,2}0[1-9][A-Z]?", (e.refdes or "").upper())) for e in elements if e.refdes
    )
    other_els = [e for e in elements if e.comp_type not in _DIODE_TYPES and e.comp_type != "gnd"]
    max_dist = ctx.search_radius * 0.80
    for el in elements:
        if el.id in ctx.vec_ghost_ids or el.comp_type not in _DIODE_TYPES or el.refdes is not None:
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
            # Avoid turning 2-digit dropped-decimal diode voltage drops ('06'/'07') into D6/D7 when leading char is '0'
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
            el.annotations["orig_refdes"] = best_tok.raw_text
            best_tok.assigned_element_id = el.id
            ctx.refdes_anchor[el.id] = best_tok
            ctx.assigned_scores[el.id].append(best_tok.score)
            used_refs_upper.add(best_ref.upper())


def _bind_named_legend_refs(
    ctx: _AnnotateCtx, pn_tok: AnnotatedTextToken, target_refs: List[str]
) -> Tuple[List[DetectedElement], List[str], List[AnnotatedTextToken]]:
    """2a. Bind a shared legend to elements whose already-assigned refdes is in `target_refs`.
    Radius stays tight on multi-board full sheets (where Q1/Q2 repeat per board), while allowing
    stage-wide callout legends (like 'Q10, Q11 TA7136P1 x2') on single-stage schematics."""
    elements, tokens, search_radius = ctx.elements, ctx.tokens, ctx.search_radius
    matched_els: List[DetectedElement] = []
    remaining_refs: List[str] = []
    legend_name_radius = max(search_radius * 8.5, 820.0) if ctx.is_single_stage else max(search_radius * 2.4, 240.0)
    single_pn_all = [
        t for t in tokens
        if t.role == "part_number" and len(t.refdes_list) < 2 and t.assigned_element_id is None
    ]
    for r_name in target_refs:
        best_el: Optional[DetectedElement] = None
        best_d = legend_name_radius
        for el in elements:
            if el.id in ctx.vec_ghost_ids:
                continue
            if el.refdes and el.refdes.upper() == r_name.upper():
                if _compatibility_weight(pn_tok, el) is None:
                    continue
                d_ce, _, _ = _token_element_distance(pn_tok, el)
                if d_ce > best_d:
                    continue
                # Do not steal an element that already has a much closer dedicated single part_number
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
    matched_els: List[DetectedElement],
    remaining_refs: List[str],
    single_pn_all: List[AnnotatedTextToken],
) -> None:
    """2b. Match remaining legend refdes names to the nearest compatible elements (appends to
    `matched_els`), naming them in reading order (left-to-right, top-to-bottom)."""
    search_radius = ctx.search_radius
    legend_radius = max(search_radius * 5.8, 560.0) if ctx.is_single_stage else max(search_radius * 2.2, 210.0)
    cands: List[Tuple[float, DetectedElement]] = []
    already_ids = {m.id for m in matched_els}
    for el in ctx.elements:
        if el.id in already_ids or el.id in ctx.vec_ghost_ids or el.part_number is not None:
            continue
        if el.refdes is not None and el.refdes.upper() not in {r.upper() for r in remaining_refs}:
            continue
        compat = _compatibility_weight(pn_tok, el)
        if compat is None:
            continue
        d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
        if d_ce <= legend_radius:
            # Prefer elements that don't have a much closer different single part_number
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
    """Pass 2: shared multi-device legends ('Q1, Q2 2SK30AW', 'D1, D2 1S2473', ...).

    On large multi-stage sheets these are deferred to `annotate_large_sheet_elements`'s global
    solver so bisected sub-clusters never greedily steal another legend's devices.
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
            # Mark companion multi_refdes token assigned too
            for mt in tokens:
                if mt.role == "multi_refdes" and mt.refdes_list == pn_tok.refdes_list and mt.assigned_element_id is None:
                    mt.assigned_element_id = ids_str
            for el in matched_els:
                _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
                el.annotations["shared_refdes_group"] = list(target_refs)
                ctx.assigned_scores[el.id].append(pn_tok.score)


def _pass2_multiplicity_part_numbers(ctx: _AnnotateCtx) -> None:
    """Multiplicity-tagged part numbers whose companion 'Q10, Q11' line was missed by OCR
    (e.g. 'TA7136p1x2', '2SA726 x2') -> propagate to up to N nearest compatible devices."""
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
        cands: List[Tuple[float, DetectedElement]] = []
        for el in elements:
            if el.id in ctx.vec_ghost_ids or el.part_number is not None:
                continue
            compat = _compatibility_weight(pn_tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
            if d_ce > mult_radius:
                continue
            # Never steal an element that has a noticeably closer different part_number token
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


def _find_callout_target(ctx: _AnnotateCtx, pn_tok: AnnotatedTextToken) -> Optional[DetectedElement]:
    elements = ctx.elements
    r_name = pn_tok.refdes_list[0].upper()
    # 1. Exact refdes match anywhere in the stage (unique or nearest compatible element)
    ref_hits = [
        el for el in elements
        if el.id not in ctx.vec_ghost_ids
        and el.part_number is None
        and el.refdes and el.refdes.upper() == r_name
        and _compatibility_weight(pn_tok, el) is not None
    ]
    target_el: Optional[DetectedElement] = None
    if len(ref_hits) == 1:
        if _token_element_distance(pn_tok, ref_hits[0])[0] <= 580.0:
            target_el = ref_hits[0]
    elif len(ref_hits) > 1:
        ref_hits.sort(key=lambda e: _token_element_distance(pn_tok, e)[0])
        if _token_element_distance(pn_tok, ref_hits[0])[0] <= 260.0:
            target_el = ref_hits[0]
    else:
        # 2. If only ONE compatible unassigned element exists in the entire stage
        #    (e.g. Q1 2SK55 in tile_02), bind this callout legend to it.
        compat_els = [
            el for el in elements
            if el.id not in ctx.vec_ghost_ids
            and el.part_number is None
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
    """Single-device callout legends ('Q1 2SK55', 'Q3 2SC945A', 'D2 1S2473') printed in stage
    whitespace away from the component symbol (single-stage schematics only)."""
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


def _pass2_standalone_multi_refdes(ctx: _AnnotateCtx) -> None:
    """Standalone multi_refdes tokens without a part_number (e.g. 'Q1, Q2' alone)."""
    for mt in ctx.tokens:
        if mt.role != "multi_refdes" or mt.assigned_element_id is not None or len(mt.refdes_list) < 2:
            continue
        legend_radius = max(ctx.search_radius * 2.0, 190.0)
        cands_m: List[Tuple[float, DetectedElement]] = []
        for el in ctx.elements:
            if el.id in ctx.vec_ghost_ids or el.refdes is not None:
                continue
            compat = _compatibility_weight(mt, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(mt, el)
            if d_ce <= legend_radius:
                cands_m.append((geom_d * compat, el))
        cands_m.sort(key=lambda x: x[0])
        chosen_m = [el for _, el in cands_m[: len(mt.refdes_list)]]
        chosen_m.sort(key=lambda e: (int(e.cy // 35), e.cx))
        if chosen_m:
            mt.assigned_element_id = ",".join(e.id for e in chosen_m)
            for el, r_name in zip(chosen_m, mt.refdes_list):
                el.refdes = r_name
                el.annotations["shared_refdes_group"] = list(mt.refdes_list)
                _add_token_role(el, "refdes")
                ctx.assigned_scores[el.id].append(mt.score)


def _pass3_assign_part_numbers(
    ctx: _AnnotateCtx, unassigned_refs: List[AnnotatedTextToken]
) -> List[AnnotatedTextToken]:
    """Pass 3: single-device part-number global assignment. Returns the candidate PN tokens."""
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
    already_has_pn = {el.id for el in elements if el.part_number is not None} | ctx.vec_ghost_ids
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
    return single_pn_toks


def _pass3_margin_bjt_part_numbers(ctx: _AnnotateCtx) -> List[Tuple[float, float]]:
    """Margin-callout BJT/FET part-number fallback (strictly after the Pass-3 solve).

    On high-DPI service manuals draftsmen often place a transistor's part number along a rail
    3.0-4.4x symbol span below the device. Bind any still unassigned BJT/FET part_number
    (skipping 'or <alt>' lines beneath an already-assigned PN) to the closest unassigned
    resolved BJT/FET in the same column. All tolerances scale relative to `med_span` and `search_radius`.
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
    # If schematic contains almost exclusively transistors, avoid self-gating via med_span
    passive_cnt = sum(1 for e in ctx.elements if e.comp_type in ("res", "varres", "cap", "polcap", "varcap", "diode", "zener"))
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
        best_bjt: Optional[DetectedElement] = None
        best_d = 1e9
        for el in ctx.elements:
            if (
                el.id in ctx.vec_ghost_ids
                or el.part_number is not None
                or el.comp_type not in _BJT_FET_TYPES
            ):
                continue
            espan = float(max(el.bbox[2], el.bbox[3]))
            if espan < min_espan:
                continue
            if _compatibility_weight(pn_tok, el) is None:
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


def _pass3_part_number_multiplicity(ctx: _AnnotateCtx, single_pn_toks: List[AnnotatedTextToken]) -> None:
    """Single part_number tokens with explicit multiplicity suffix like '2SA726 x2' (no refdes list)."""
    for tok in single_pn_toks:
        m_mult = re.search(r"(?i)[x×]\s*(\d)\s*$", tok.raw_text.strip())
        if not m_mult:
            continue
        k_mult = int(m_mult.group(1))
        if k_mult < 2:
            continue
        already_assigned_ids = set(tok.assigned_element_id.split(",")) if tok.assigned_element_id else set()
        need = k_mult - len(already_assigned_ids)
        if need <= 0:
            continue
        extra_cands: List[Tuple[float, DetectedElement]] = []
        for el in ctx.elements:
            if el.id in already_assigned_ids or el.part_number is not None:
                continue
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(tok, el)
            if d_ce <= max(ctx.search_radius * 1.8, 175.0):
                extra_cands.append((geom_d * compat, el))
        extra_cands.sort(key=lambda x: x[0])
        for _, el in extra_cands[:need]:
            _apply_part_number_to_element(el, tok, shared_legend=tok.raw_text)
            already_assigned_ids.add(el.id)
            ctx.assigned_scores[el.id].append(tok.score)
        if already_assigned_ids:
            tok.assigned_element_id = ",".join(sorted(already_assigned_ids))


def _refdes_prefix_and_int(rf: Optional[str]) -> Optional[Tuple[str, int]]:
    if not rf:
        return None
    m_ri = re.fullmatch(r"([A-Z]+)(\d+)", rf.strip().upper())
    return (m_ri.group(1), int(m_ri.group(2))) if m_ri else None


def _find_shared_bjt_pn_source(
    ctx: _AnnotateCtx,
    _el_b: DetectedElement,
    _pn_tok_by_el: Dict[str, AnnotatedTextToken],
    _unassigned_bjt_pns: List[AnnotatedTextToken],
) -> Optional[Tuple[float, DetectedElement, Optional[AnnotatedTextToken]]]:
    """Best same-polarity neighbour (rank_d, element, its PN token) sharing a part number with `_el_b`."""
    search_radius = ctx.search_radius
    _rb = _refdes_prefix_and_int(_el_b.refdes)
    _best_src: Optional[Tuple[float, DetectedElement, Optional[AnnotatedTextToken]]] = None
    for _el_a in ctx.elements:
        if (
            _el_a is _el_b
            or _el_a.id in ctx.vec_ghost_ids
            or not _el_a.part_number
            or _el_a.comp_type != _el_b.comp_type
        ):
            continue
        _pn_a = _pn_tok_by_el.get(_el_a.id)
        _el_dist = math.hypot(_el_a.cx - _el_b.cx, _el_a.cy - _el_b.cy)
        _max_pair_d = max(280.0, 3.0 * max(_el_a.bbox[2], _el_a.bbox[3], _el_b.bbox[2], _el_b.bbox[3]))
        if _el_dist > _max_pair_d:
            continue
        # Reject if a closer unassigned different BJT part_number sits right next to `_el_b`
        if any(
            _u_pn.text.upper() != _el_a.part_number.upper()
            and _compatibility_weight(_u_pn, _el_b) is not None
            and _token_element_distance(_u_pn, _el_b)[0] <= 120.0
            for _u_pn in _unassigned_bjt_pns
        ):
            continue
        _is_shared_mid = False
        if _pn_a is not None:
            _da_pn = _token_element_distance(_pn_a, _el_a)[0]
            _db_pn = _token_element_distance(_pn_a, _el_b)[0]
            _between_x = min(_el_a.cx, _el_b.cx) - 45.0 <= _pn_a.cx <= max(_el_a.cx, _el_b.cx) + 45.0
            if _between_x and _db_pn <= max(search_radius * 1.45, 155.0) and _db_pn <= _da_pn + 45.0:
                _is_shared_mid = True
        _ra = _refdes_prefix_and_int(_el_a.refdes)
        _is_consec_pair = (
            _ra is not None
            and _rb is not None
            and _ra[0] == _rb[0]
            and abs(_ra[1] - _rb[1]) == 1
            and abs(_el_a.cy - _el_b.cy) <= max(120.0, 1.4 * max(_el_a.bbox[3], _el_b.bbox[3]))
        )
        if _is_shared_mid or _is_consec_pair:
            _rank_d = _token_element_distance(_pn_a, _el_b)[0] if _pn_a is not None else _el_dist
            if _best_src is None or _rank_d < _best_src[0]:
                _best_src = (_rank_d, _el_a, _pn_a)
    return _best_src


def _pass3b_propagate_shared_bjt_part_numbers(
    ctx: _AnnotateCtx, assigned_pn_locs: List[Tuple[float, float]]
) -> None:
    """Pass 3b: shared BJT/FET stage-pair part-number propagation.

    Adjacent identical transistors frequently share a single centered part-number label (e.g.
    'TR104' & 'TR103' above '2SC1815'). Propagate STRICTLY across the same polarity (never
    NPN <-> PNP, protecting complementary push-pull pairs like Q15/Q16).
    """
    tokens = ctx.tokens
    _pn_tok_by_el: Dict[str, AnnotatedTextToken] = {}
    for _t_pn in tokens:
        if _t_pn.role == "part_number" and _t_pn.assigned_element_id:
            for _eid_p in _t_pn.assigned_element_id.split(","):
                _pn_tok_by_el[_eid_p.strip()] = _t_pn
    _unassigned_bjt_pns = [
        _t_pn for _t_pn in tokens
        if _t_pn.role == "part_number"
        and _t_pn.assigned_element_id is None
        and _t_pn.comp_hint in _BJT_FET_TYPES
        # Exclude alternate-part lines ('or 2SC2320') directly below an already-assigned PN
        and not any(
            abs(_t_pn.cx - ax) <= 75.0 and 0.0 < (_t_pn.cy - ay) <= 75.0
            for ax, ay in assigned_pn_locs
        )
    ]

    for _el_b in ctx.elements:
        if _el_b.id in ctx.vec_ghost_ids or _el_b.part_number is not None or _el_b.comp_type not in _BJT_FET_TYPES:
            continue
        _best_src = _find_shared_bjt_pn_source(ctx, _el_b, _pn_tok_by_el, _unassigned_bjt_pns)
        if _best_src is None:
            continue
        _, _el_a, _pn_a = _best_src
        if _pn_a is not None:
            _apply_part_number_to_element(_el_b, _pn_a, shared_legend=_pn_a.raw_text)
            ctx.assigned_scores[_el_b.id].append(_pn_a.score)
            _pn_a.assigned_element_id = (
                f"{_pn_a.assigned_element_id},{_el_b.id}" if _pn_a.assigned_element_id else _el_b.id
            )
        else:
            _el_b.part_number = _el_a.part_number
            if _el_b.value is None:
                _el_b.value = _el_a.part_number
            if _el_a.annotations.get("spice_model"):
                _el_b.annotations["spice_model"] = _el_a.annotations["spice_model"]
        _el_b.annotations["propagated_part_from"] = _el_a.refdes or _el_a.id


def _apply_value_to_element(el: DetectedElement, tok: AnnotatedTextToken) -> None:
    """Attach a Pass-4 value token to `el` (with polcap µ / crystal Hz / resistor Ω normalization)."""
    val_str = tok.text
    parsed_v = tok.parsed_value

    # Recover OCR-dropped 'µ' on bare numeric value attached to an electrolytic capacitor ('47' -> '47u')
    if el.comp_type == "polcap" and re.fullmatch(r"\d+(?:\.\d+)?", val_str):
        val_num = float(val_str)
        parsed_v = val_num * 1e-6
        val_str = format_si_value(parsed_v)
        el.annotations["recovered_micro_unit"] = True
    elif el.comp_type == "crystal" and tok.comp_hint != "crystal":
        # Format shorthand frequency token ('10.7M'/'455K'/'3.58M'/'19K'/'4.5M') cleanly as Hz
        from ..vintage_library import format_frequency_hz, parse_crystal_frequency_hz

        f_hz = parse_crystal_frequency_hz(tok.raw_text or val_str)
        if f_hz is not None and f_hz > 0:
            parsed_v = f_hz
            val_str = format_frequency_hz(f_hz)
            el.annotations["frequency_hz"] = f_hz
    elif el.comp_type in ("res", "varres") and val_str.endswith("Ω"):
        # Keep crisp SPICE value on resistors while preserving 300Ω on antennas
        val_str = format_si_value(parsed_v) if parsed_v is not None else val_str.replace("Ω", "")

    el.value = val_str
    if parsed_v is not None:
        el.annotations["parsed_value"] = parsed_v

    _add_token_role(el, "value")

    _refine_comp_type_from_evidence(el, tok.comp_hint, source="value")

    # Upgrade cap -> polcap if explicit microfarad value >= 1uF was attached
    if el.comp_type == "cap" and parsed_v is not None and 1e-6 <= parsed_v < 0.1 and "u" in val_str.lower():
        _refine_comp_type_from_evidence(el, "polcap", source="value")


def _pass4_assign_values(
    ctx: _AnnotateCtx, unassigned_refs: List[AnnotatedTextToken]
) -> List[AnnotatedTextToken]:
    """Pass 4: component value global assignment. Returns the candidate value tokens."""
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
        blocked_element_ids=ctx.vec_ghost_ids,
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
    return val_toks


def _pass4_value_multiplicity(ctx: _AnnotateCtx, val_toks: List[AnnotatedTextToken]) -> None:
    """Value tokens with multiplicity suffix like '47/25 x2' (applied to adjacent sibling caps)."""
    for tok in val_toks:
        m_vmult = re.search(r"(?i)[x×]\s*(\d)\s*$", tok.raw_text.strip())
        if not m_vmult:
            continue
        k_mult = int(m_vmult.group(1))
        if k_mult < 2:
            continue
        already_ids = set(tok.assigned_element_id.split(",")) if tok.assigned_element_id else set()
        need = k_mult - len(already_ids)
        if need <= 0:
            continue
        extra_v: List[Tuple[float, DetectedElement]] = []
        for el in ctx.elements:
            if el.id in already_ids or el.value is not None:
                continue
            compat = _compatibility_weight(tok, el)
            if compat is None:
                continue
            d_ce, geom_d, _ = _token_element_distance(tok, el)
            if d_ce <= max(ctx.search_radius * 1.4, 130.0):
                extra_v.append((geom_d * compat, el))
        extra_v.sort(key=lambda x: x[0])
        for _, el in extra_v[:need]:
            el.value = tok.text
            if tok.parsed_value is not None:
                el.annotations["parsed_value"] = tok.parsed_value
            _refine_comp_type_from_evidence(el, tok.comp_hint, source="value")
            already_ids.add(el.id)
            ctx.assigned_scores[el.id].append(tok.score)
        if already_ids:
            tok.assigned_element_id = ",".join(sorted(already_ids))


def _set_value_from_token(el: DetectedElement, tok: AnnotatedTextToken) -> None:
    el.value = tok.text
    if tok.parsed_value is not None:
        el.annotations["parsed_value"] = tok.parsed_value


def _nearest_unassigned_refdes(
    tokens: List[AnnotatedTextToken], el: DetectedElement, comp_hint: str, max_d: float
) -> Optional[Tuple[float, AnnotatedTextToken]]:
    best: Optional[Tuple[float, AnnotatedTextToken]] = None
    for rt in tokens:
        if rt.assigned_element_id is None and rt.role == "refdes" and rt.comp_hint == comp_hint:
            dr, _, _ = _token_element_distance(rt, el)
            if dr <= max_d and (best is None or dr < best[0]):
                best = (dr, rt)
    return best


def _cross_family_polcap_rating(ctx: _AnnotateCtx, el: DetectedElement) -> bool:
    """Misclassified voltage/cap right next to an electrolytic 'uF/V' rating -> polcap."""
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
    # Also grab a nearby unassigned C* refdes if present
    best_cref = _nearest_unassigned_refdes(ctx.tokens, el, "cap", 48.0)
    if best_cref is not None:
        el.refdes = best_cref[1].text
        best_cref[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(best_cref[1].score)
    return True


def _cross_family_zener_evidence(ctx: _AnnotateCtx, el: DetectedElement) -> bool:
    """Misclassified cap/diode/res next to an unambiguous Zener/Diode part_number or ZD* refdes."""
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
    # If we bound a ZD* refdes, also bind a nearby unassigned zener part_number (e.g. WZ-140)
    if ztok.role == "refdes":
        for p2 in ctx.tokens:
            if p2.assigned_element_id is None and p2.role == "part_number" and p2.comp_hint == "zener":
                if _token_element_distance(p2, el)[0] <= 85.0:
                    _apply_part_number_to_element(el, p2)
                    p2.assigned_element_id = el.id
                    ctx.assigned_scores[el.id].append(p2.score)
                    break
    return True


def _cross_family_resistor_evidence(ctx: _AnnotateCtx, el: DetectedElement) -> bool:
    """Misclassified cap/polcap/voltage/ind beside BOTH an unassigned R*/VR* refdes AND an
    unambiguous resistor value (*K/*M), or a single very tight resistor value."""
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
    # A single very tight unambiguous *K/*M value (<= 22px) on a low-conf cap/voltage, but never
    # override a pixel-verified `polcap` from a lone value token without a corroborating RefDes.
    if (
        near_r_val is not None
        and near_r_val[0] <= 22.0
        and el.confidence < 0.88
        and not (el.comp_type == "polcap" and el.annotations.get("pixel_diode_verdict") == "polcap")
    ):
        _refine_comp_type_from_evidence(el, "res", source="cross_family")
        _set_value_from_token(el, near_r_val[1])
        near_r_val[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(near_r_val[1].score)
        return True
    return False


def _cross_family_inductor_evidence(ctx: _AnnotateCtx, el: DetectedElement) -> bool:
    """Misclassified cap/res right beside an unambiguous *uH/*mH value (+ optional L*) -> ind."""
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
    # Also grab a tightly adjacent unassigned L* RefDes (e.g. L6 beside 2.2uH)
    best_lref = _nearest_unassigned_refdes(ctx.tokens, el, "ind", 48.0)
    if best_lref is not None:
        el.refdes = best_lref[1].text
        best_lref[1].assigned_element_id = el.id
        ctx.assigned_scores[el.id].append(best_lref[1].score)
    return True


# First-match-wins cross-family refinement rules (Pass 4b)
_CROSS_FAMILY_RULES = (
    _cross_family_polcap_rating,
    _cross_family_zener_evidence,
    _cross_family_resistor_evidence,
    _cross_family_inductor_evidence,
)


def _pass4b_cross_family_refinement(ctx: _AnnotateCtx) -> None:
    """Pass 4b: high-confidence cross-family semantic type refinement, only on elements that bound
    NO RefDes/Value/PartNumber and have unambiguous tightly-collocated unassigned OCR evidence."""
    for el in ctx.elements:
        if el.id in ctx.vec_ghost_ids or el.comp_type in ("gnd", "ic", "opamp", "opamp2", "transformer", "crystal"):
            continue
        if el.refdes is not None or el.value is not None or el.part_number is not None:
            continue
        for rule in _CROSS_FAMILY_RULES:
            if rule(ctx, el):
                break


def _pass4c_bare_microhenry_values(ctx: _AnnotateCtx) -> None:
    """Pass 4c: bare microhenry integer recovery for labeled inductors ('L05' + '560' -> '560uH')."""
    elements = ctx.elements
    for el in elements:
        if el.id in ctx.vec_ghost_ids or el.comp_type != "ind" or el.value is not None:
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
            # Ensure strictly closer to this inductor than to any other passive element
            has_closer_other = any(
                oe is not el
                and oe.id not in ctx.vec_ghost_ids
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
            el.annotations["parsed_value"] = iv_u
            el.annotations["recovered_micro_unit"] = True
            btok.assigned_element_id = el.id
            ctx.assigned_scores[el.id].append(btok.score)


def _pass5_zener_keyword_hints(elements: List[DetectedElement], tokens: List[AnnotatedTextToken]) -> None:
    """Pass 5: auxiliary keyword hints (e.g. standalone 'zener' word near a diode)."""
    for tok in tokens:
        if tok.role == "other" and tok.comp_hint == "zener":
            best_el = None
            best_d = 65.0
            for el in elements:
                if el.comp_type in ("diode", "zener"):
                    d_ce, _, _ = _token_element_distance(tok, el)
                    if d_ce < best_d:
                        best_d = d_ce
                        best_el = el
            if best_el is not None:
                _refine_comp_type_from_evidence(best_el, "zener", source="value")
                tok.assigned_element_id = best_el.id


def _summarize_ocr_confidence(elements: List[DetectedElement], assigned_scores: Dict[str, List[float]]) -> None:
    for el in elements:
        scs = assigned_scores.get(el.id)
        if scs:
            el.annotations["ocr_confidence"] = round(float(sum(scs) / len(scs)), 3)


def _refdes_claim_rank(
    e: DetectedElement, ref_key: str, refdes_anchor: Dict[str, AnnotatedTextToken]
) -> Tuple[int, float, float]:
    anch = refdes_anchor.get(e.id)
    if anch is not None:
        exact_raw = int((anch.raw_text or "").strip().upper() == ref_key)
        d_ce = _token_element_distance(anch, e)[0]
        return (exact_raw, float(anch.score), -d_ce)
    exact_orig = int(not e.annotations.get("orig_refdes"))
    return (exact_orig, float(e.annotations.get("ocr_confidence", 0.5)), 0.0)


def _release_and_rebind_duplicate_refdes(
    ctx: _AnnotateCtx, el: DetectedElement, all_taken_refs: Set[str]
) -> None:
    """Release a weaker duplicate RefDes claim and try an unused compatible neighbour RefDes."""
    anch = ctx.refdes_anchor.pop(el.id, None)
    if anch is not None and anch.assigned_element_id == el.id:
        anch.assigned_element_id = None
    el.refdes = None
    el.annotations.pop("orig_refdes", None)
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
    """Pass 5b: never stamp duplicate RefDes onto two components in the same schematic region.
    Keep the highest-confidence / unrepaired / closest claim and clear (or re-bind) weaker ones."""
    _ref_groups: Dict[str, List[DetectedElement]] = {}
    for el in ctx.elements:
        if el.comp_type in ("gnd", "ext_port") or not el.refdes or not el.refdes.strip():
            continue
        _ref_groups.setdefault(el.refdes.strip().upper(), []).append(el)
    _all_taken_refs = set(_ref_groups.keys())
    # Duplicates cluster per region: whole tile, or <=1200px on large sheets
    _dedup_dist = 1e9 if not ctx.is_large_sheet_cluster else 1200.0
    for ref_key, group in _ref_groups.items():
        if len(group) < 2:
            continue
        kept_in_group: List[DetectedElement] = []
        ranked = sorted(group, key=lambda e: _refdes_claim_rank(e, ref_key, ctx.refdes_anchor), reverse=True)
        for el in ranked:
            if any(math.hypot(el.cx - k.cx, el.cy - k.cy) <= _dedup_dist for k in kept_in_group):
                _release_and_rebind_duplicate_refdes(ctx, el, _all_taken_refs)
            else:
                kept_in_group.append(el)


def _collect_net_flags(tokens: List[AnnotatedTextToken]) -> List[Dict[str, Any]]:
    """Pass 6: collect remaining unclaimed net / rail / port labels."""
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
    elements: List[DetectedElement],
    tokens: List[AnnotatedTextToken],
    *,
    search_radius: float = 95.0,
    _is_large_sheet_cluster: bool = False,
    _stage_res_refdes_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
) -> Tuple[List[DetectedElement], List[AnnotatedTextToken], List[Dict[str, Any]]]:
    """
    Jointly annotate every DetectedElement with:
      - refdes (Schematic Number, canonicalizing TR1 -> Q1 while storing annotations['orig_refdes'])
      - value (SPICE-normalized value + bare polcap µ recovery)
      - part_number (ICs, Op-Amps, US/European/Japanese Transistors, FETs, Diodes, Zeners,
                     including shared multi-device legends like 'Q1, Q2 2SK30AW')
      - annotations (structured provenance & refinement metadata)
    Returns (elements, tokens, net_flags).
    """
    med_span = _median_element_span(elements)
    search_radius = _auto_scale_search_radius(elements, search_radius, _is_large_sheet_cluster)

    # --- Token pre-conditioning ---
    _suppress_gnd_hatch_and_dc_callouts(elements, tokens)
    # Guard split electrolytic voltage-rating tokens ('16', '25', '/25') adjacent to cap tokens
    _guard_adjacent_cap_voltage_tokens(tokens)
    # Disambiguate contextual European RKM sub-ohm values (e.g. 'R47' -> '0.47' beside 'R721')
    _resolve_contextual_rkm_subohm(
        elements,
        tokens,
        search_radius=search_radius,
        stage_context=_stage_res_refdes_context,
        after_pass1=False,
        med_span=med_span,
    )
    # Ensure stacked multi_refdes + part_number pairs are linked even for manually built tokens
    _link_stacked_multi_refdes(tokens)

    # Association-only ghost guards (never alter extracted tokens or no_text_bin):
    # text-interior tiny `vec_*` false positives, cross-line vertical / aspect-contradictory
    # ghosts, and bare 2-digit IC perimeter pin numbers.
    vec_ghost_ids = _detect_text_interior_vec_ghosts(elements, tokens)
    ghost_tok_ids, ic_pin_tok_ids = _detect_association_ghost_tokens(elements, tokens)
    ctx = _AnnotateCtx(
        elements=elements,
        tokens=tokens,
        search_radius=search_radius,
        med_span=med_span,
        is_large_sheet_cluster=_is_large_sheet_cluster,
        stage_res_refdes_context=_stage_res_refdes_context,
        vec_ghost_ids=vec_ghost_ids,
        ghost_tok_ids=ghost_tok_ids,
        val_excluded_tok_ids=ghost_tok_ids | ic_pin_tok_ids,
        assigned_scores={el.id: [] for el in elements},
    )

    # --- Pass 1: RefDes ---
    _pass1_assign_refdes(ctx)
    _pass1b_recover_refdes(ctx)

    # --- Pass 2: shared multi-device & single-device callout legends ---
    _pass2_shared_multi_device_legends(ctx)
    _pass2_multiplicity_part_numbers(ctx)
    _pass2_single_device_callouts(ctx)
    _pass2_standalone_multi_refdes(ctx)

    # --- Pass 3: part numbers ---
    unassigned_refs = [
        t for t in tokens
        if t.role == "refdes" and t.assigned_element_id is None and id(t) not in ghost_tok_ids
    ]
    single_pn_toks = _pass3_assign_part_numbers(ctx, unassigned_refs)
    assigned_pn_locs = _pass3_margin_bjt_part_numbers(ctx)
    _pass3_part_number_multiplicity(ctx, single_pn_toks)
    _pass3b_propagate_shared_bjt_part_numbers(ctx, assigned_pn_locs)

    # --- Pass 4: values & cross-family refinement ---
    val_toks = _pass4_assign_values(ctx, unassigned_refs)
    _pass4_value_multiplicity(ctx, val_toks)
    _pass4b_cross_family_refinement(ctx)
    _pass4c_bare_microhenry_values(ctx)

    # --- Pass 5: keyword hints, confidence summary, unique RefDes ---
    _pass5_zener_keyword_hints(elements, tokens)
    _summarize_ocr_confidence(elements, ctx.assigned_scores)
    _pass5b_enforce_unique_refdes(ctx)

    return elements, tokens, _collect_net_flags(tokens)
