"""Resistor/capacitor-specific association heuristics (RefDes/value pairing, RKM, clipped RefDes)."""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .common import (
    _CAP_VOLT_RATINGS,
    _E24_BARE_RES_VALS,
    _ELECTROLYTIC_VOLT_GUARD_INTS,
    _SUBOHM_RKM_VALS,
    _extract_clipped_refdes_candidate_int,
    _extract_res_refdes_num,
    _median_element_span,
    _set_token_extra,
    _token_element_distance,
    _tokens_bbox_overlap_ratio,
)


def _res_series_neighborhood_radius(
    elements: Sequence[Element],
    *,
    med_span: Optional[float] = None,
) -> float:
    """Scale-relative stage neighborhood radius for resistor RefDes series consistency (~14.5x symbol span)."""
    span = float(med_span) if (med_span is not None and med_span > 0.0) else _median_element_span(elements)
    return max(360.0, 14.5 * span)


def _build_res_series_bands(
    nums: Sequence[int],
    *,
    max_gap: int = 40,
) -> List[Tuple[int, int, int]]:
    """
    Cluster observed resistor RefDes numbers into contiguous numbering series bands
    `(band_min, band_max, unique_count)` (e.g. Yamaha R201..R250, R701..R735; Pioneer R1..R200).
    """
    uniq = sorted({int(n) for n in nums if 1 <= int(n) <= 999})
    if not uniq:
        return []
    bands: List[Tuple[int, int, int]] = []
    b_min = uniq[0]
    b_max = uniq[0]
    cnt = 1
    for n in uniq[1:]:
        if n - b_max <= max_gap:
            b_max = n
            cnt += 1
        else:
            bands.append((b_min, b_max, cnt))
            b_min = n
            b_max = n
            cnt = 1
    bands.append((b_min, b_max, cnt))
    return bands


def _is_in_res_series(
    n: int,
    bands: Sequence[Tuple[int, int, int]],
    *,
    margin: int = 8,
    min_band_count: int = 2,
) -> bool:
    for b_min, b_max, cnt in bands:
        if cnt >= min_band_count and (b_min - margin) <= n <= (b_max + margin):
            return True
    return False


def _guard_adjacent_cap_voltage_tokens(tokens: List[AnnotatedTextToken]) -> None:
    """
    Demote split electrolytic capacitor voltage ratings (`16`, `25`, `35`, `50`, `63`,
    or raw strings starting with `/`) when immediately adjacent to a capacitor `/` or `uF`
    token so they NEVER leak onto nearby resistors as bogus bare resistance values.
    """
    for tok in tokens:
        if tok.assigned_element_id is not None or tok.role != "value" or tok.comp_hint is not None:
            continue
        raw_s = (tok.raw_text or "").strip()
        txt_s = (tok.text or "").strip()

        # Direct leading-slash fragment like '/25', '/16', '/50'
        m_sl = re.fullmatch(r"/(\d+(?:\.\d+)?)[Vv]?", raw_s.replace(" ", ""))
        if m_sl and m_sl.group(1) in _CAP_VOLT_RATINGS:
            tok.role = "other"
            tok.comp_hint = None
            tok.parsed_value = None
            _set_token_extra(tok, {"cap_voltage_rating_fragment": True, "voltage_rating": f"{m_sl.group(1)}V"})
            continue

        if not txt_s.isdigit():
            continue
        iv = int(txt_s)
        if iv not in _ELECTROLYTIC_VOLT_GUARD_INTS:
            continue

        # Non-E24 voltage ratings (25, 35, 63) are never bare resistor values even if passed directly
        if iv not in _E24_BARE_RES_VALS:
            tok.role = "other"
            tok.comp_hint = None
            tok.parsed_value = None
            _set_token_extra(tok, {"bare_int": iv, "clipped_refdes_candidate": True})
            continue

        # E24-overlapping voltage ratings (16, 50): guard when directly adjacent to a cap '/' or 'uF' token
        tx0, ty0, tw, th = tok.bbox
        tx1, ty1 = tx0 + tw, ty0 + th
        for nb in tokens:
            if nb is tok:
                continue
            nb_raw = (nb.raw_text or nb.text or "").strip()
            nb_low = nb_raw.lower().replace("µ", "u").replace("μ", "u")
            is_cap_ctx = (
                "/" in nb_raw
                or "uf" in nb_low
                or (nb.role == "value" and nb.comp_hint == "polcap")
            )
            if not is_cap_ctx:
                continue
            nx0, ny0, nw, nh = nb.bbox
            nx1, ny1 = nx0 + nw, ny0 + nh
            gap_x = max(tx0 - nx1, nx0 - tx1, 0)
            gap_y = max(ty0 - ny1, ny0 - ty1, 0)
            if (gap_x <= max(32, int(0.8 * max(tw, nw))) and gap_y <= max(28, int(1.2 * max(th, nh)))) and (
                math.hypot(tok.cx - nb.cx, tok.cy - nb.cy) <= max(68.0, 1.5 * max(tw, th, nw, nh))
            ):
                tok.role = "other"
                tok.comp_hint = None
                tok.parsed_value = None
                _set_token_extra(tok, {"cap_voltage_rating_fragment": True, "voltage_rating": f"{iv}V"})
                break


def _find_res_refdes_value_pairs(
    tokens: Sequence[AnnotatedTextToken],
    *,
    allow_assigned_refdes: bool = False,
    search_radius: float = 95.0,
    include_caps: bool = False,
    excluded_token_ids: Optional[Set[int]] = None,
) -> Tuple[Dict[int, AnnotatedTextToken], Dict[int, AnnotatedTextToken]]:
    """
    Identify tight 1-to-1 stacked or side-by-side `(refdes_tok, val_tok)` pairs
    sharing local text-block spacing (horizontal stacked like `R309` / `220`, `VR701` / `10KB`,
    `C423` / `100P`, `C501` / `4.7/35`, vertical side-by-side like `R207` | `100` or `C109` | `10/25`,
    or inline `R309 220`). Automatically scales spacing tolerances for high-DPI schematics.
    Returns `(ref_id_to_val, val_id_to_ref)` keyed by `id(tok)`.
    """
    excl = excluded_token_ids or set()
    dpi_scale = max(1.0, float(search_radius) / 95.0)

    def _pair_group(
        refs: Sequence[AnnotatedTextToken],
        vals: Sequence[AnnotatedTextToken],
        *,
        is_res: bool,
    ) -> List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]]:
        group_cands: List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]] = []
        for rt in refs:
            rx0, ry0, rbw, rbh = rt.bbox
            rx1, ry1 = rx0 + rbw, ry0 + rbh
            r_vert = (rbh > 1.25 * rbw) or (
                getattr(rt, "direction", "H") in ("V", "V_DOWN") and rbh >= 0.92 * rbw
            )
            r_num = _extract_res_refdes_num(rt.text) if is_res else None
            for vt in vals:
                vx0, vy0, vbw, vbh = vt.bbox
                vx1, vy1 = vx0 + vbw, vy0 + vbh
                # Never pair a RefDes with an overlapping bare-int fragment of itself (e.g. R220 + clipped 220)
                if (
                    is_res
                    and vt.comp_hint is None
                    and r_num is not None
                    and (vt.text or "").strip() == str(r_num)
                    and _tokens_bbox_overlap_ratio(rt, vt) >= 0.25
                ):
                    continue

                v_vert = (vbh > 1.25 * vbw) or (
                    getattr(vt, "direction", "H") in ("V", "V_DOWN") and vbh >= 0.92 * vbw
                )
                gap_x = max(rx0 - vx1, vx0 - rx1, 0)
                gap_y = max(ry0 - vy1, vy0 - ry1, 0)
                score_pair: Optional[float] = None

                if r_vert and v_vert:
                    # Side-by-side vertical labels (e.g. R207 beside 100, R227 beside 10K, C109 beside 10/25)
                    dx_c = abs(rt.cx - vt.cx)
                    dy_c = abs(rt.cy - vt.cy)
                    if dy_c <= max(32.0 * dpi_scale, 0.65 * max(rbh, vbh)) and gap_x <= max(28.0 * dpi_scale, 1.45 * max(rbw, vbw)):
                        score_pair = gap_x + 0.45 * dy_c
                    # Inline vertical labels in one column (e.g. Pioneer 90°-CCW 'R16 330', 'C16 0.047')
                    elif dx_c <= max(14.0 * dpi_scale, 0.48 * min(rbw, vbw)) and gap_y <= max(18.0 * dpi_scale, 0.55 * max(rbw, vbw)):
                        order_bias = 0.0 if vt.cy < rt.cy else 4.0 * dpi_scale
                        score_pair = gap_y + 0.50 * dx_c + order_bias
                elif not r_vert and not v_vert:
                    # Horizontally stacked (e.g. R309 above 220, VR701 above 10KB, C423 above 100P)
                    dx_c = abs(rt.cx - vt.cx)
                    dy_c = abs(rt.cy - vt.cy)
                    if dx_c <= max(28.0 * dpi_scale, 0.65 * max(rbw, vbw)) and gap_y <= max(26.0 * dpi_scale, 1.35 * max(rbh, vbh)):
                        order_bias = 0.0 if vt.cy >= rt.cy else 4.0 * dpi_scale
                        score_pair = gap_y + 0.45 * dx_c + order_bias
                    elif dy_c <= max(14.0 * dpi_scale, 0.55 * min(rbh, vbh)) and gap_x <= max(26.0 * dpi_scale, 1.15 * max(rbh, vbh)):
                        score_pair = gap_x + 0.50 * dy_c + 2.0 * dpi_scale

                if score_pair is not None:
                    # Prefer explicit-unit values over neutral bare integers when equally close
                    if is_res and vt.comp_hint not in ("res", "varres"):
                        score_pair += 10.0 * dpi_scale
                    group_cands.append((score_pair, rt, vt))
        return group_cands

    res_refs = [
        t for t in tokens
        if id(t) not in excl
        and t.role == "refdes"
        and t.comp_hint in ("res", "varres")
        and (allow_assigned_refdes or t.assigned_element_id is None)
    ]
    res_vals = [
        t for t in tokens
        if id(t) not in excl
        and t.role == "value"
        and t.comp_hint in ("res", "varres", None)
        and t.assigned_element_id is None
    ]
    cands: List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]] = []
    if res_refs and res_vals:
        cands.extend(_pair_group(res_refs, res_vals, is_res=True))

    if include_caps:
        cap_refs = [
            t for t in tokens
            if id(t) not in excl
            and t.role == "refdes"
            and t.comp_hint in ("cap", "polcap", "varcap")
            and (allow_assigned_refdes or t.assigned_element_id is None)
        ]
        # Only pair explicit-unit cap/polcap values (never bare unhinted integers!)
        cap_vals = [
            t for t in tokens
            if id(t) not in excl
            and t.role == "value"
            and t.comp_hint in ("cap", "polcap", "varcap")
            and t.assigned_element_id is None
        ]
        if cap_refs and cap_vals:
            cands.extend(_pair_group(cap_refs, cap_vals, is_res=False))

    if not cands:
        return {}, {}

    cands.sort(key=lambda item: item[0])
    ref_to_val: Dict[int, AnnotatedTextToken] = {}
    val_to_ref: Dict[int, AnnotatedTextToken] = {}
    for _, rt, vt in cands:
        if id(rt) in ref_to_val or id(vt) in val_to_ref:
            continue
        ref_to_val[id(rt)] = vt
        val_to_ref[id(vt)] = rt
    return ref_to_val, val_to_ref


def _resolve_contextual_rkm_subohm(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float,
    stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
    after_pass1: bool = False,
    med_span: Optional[float] = None,
) -> None:
    """
    Context-aware European RKM sub-ohm resistor disambiguation (`R47` -> `0.47`, `R22` -> `0.22`,
    `R33` -> `0.33`, `R10` -> `0.1`, `R68` -> `0.68`):
    When a resistor ALREADY has a RefDes matching a high local numbering series (e.g. `R721` in `R7xx`
    or `R105` in `R1xx`) and a second adjacent `R\\d{2}` token sits far outside the local series,
    reclassify the `R\\d{2}` token as a sub-ohm resistor value instead of losing the value!
    """
    res_els = [el for el in elements if el.comp_type in ("res", "varres")]
    if not res_els:
        return
    series_radius = _res_series_neighborhood_radius(elements, med_span=med_span)
    pair_radius = max(85.0, 0.90 * search_radius)

    # Collect all local resistor RefDes numbers (excluding candidate 2-digit sub-ohm tokens themselves when checking bands)
    all_res_refs: List[Tuple[float, float, int, AnnotatedTextToken]] = []
    for t in tokens:
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                all_res_refs.append((t.cx, t.cy, rn, t))

    context_nums: List[int] = [rn for _, _, rn, _ in all_res_refs]
    for el in res_els:
        en = _extract_res_refdes_num(el.refdes)
        if en is not None:
            context_nums.append(en)
    if stage_context:
        for _, _, cn, _ in stage_context:
            context_nums.append(cn)

    for tok in tokens:
        if tok.role != "refdes" or tok.comp_hint != "res" or tok.assigned_element_id is not None:
            continue
        m_sub = re.fullmatch(r"R(\d{2})", (tok.text or "").strip())
        if not m_sub:
            continue
        sub_int = int(m_sub.group(1))
        if sub_int not in _SUBOHM_RKM_VALS:
            continue

        # Check whether sub_int is part of any nearby low-numbered R series (e.g. R1..R99)
        other_nums = [
            rn for x, y, rn, t in all_res_refs
            if t is not tok and math.hypot(x - tok.cx, y - tok.cy) <= series_radius
        ]
        if stage_context:
            for cx_s, cy_s, cn, _ in stage_context:
                if cn != sub_int and math.hypot(cx_s - tok.cx, cy_s - tok.cy) <= series_radius:
                    other_nums.append(cn)
        for el in res_els:
            en = _extract_res_refdes_num(el.refdes)
            if en is not None and en != sub_int:
                other_nums.append(en)

        if any(abs(on - sub_int) <= 15 for on in other_nums):
            continue
        bands = _build_res_series_bands(other_nums, max_gap=40)
        if _is_in_res_series(sub_int, bands, margin=15):
            continue

        matched_high_series = False
        if not after_pass1:
            # Pre-Pass-1: tightly paired with a high-series R/VR RefDes (`>= 100`, diff >= 40) beside the same resistor
            for ox, oy, on, ot in all_res_refs:
                if ot is tok or on < 100 or abs(on - sub_int) < 40:
                    continue
                if math.hypot(tok.cx - ox, tok.cy - oy) > pair_radius:
                    continue
                for el in res_els:
                    d_sub, _, _ = _token_element_distance(tok, el)
                    d_oth, _, _ = _token_element_distance(ot, el)
                    if d_sub <= search_radius and d_oth <= search_radius:
                        matched_high_series = True
                        break
                if matched_high_series:
                    break
        else:
            # Post-Pass-1 fallback: sits adjacent to a resistor already holding a high-series RefDes (`>= 100`, diff >= 40)
            for el in res_els:
                if el.value is not None or not el.refdes:
                    continue
                en = _extract_res_refdes_num(el.refdes)
                if en is None or en < 100 or abs(en - sub_int) < 40:
                    continue
                d_sub, _, _ = _token_element_distance(tok, el)
                if d_sub <= search_radius:
                    matched_high_series = True
                    break

        if matched_high_series:
            sub_val = sub_int / 100.0
            tok.role = "value"
            tok.text = f"{sub_val:g}"
            tok.comp_hint = "res"
            tok.parsed_value = sub_val
            _set_token_extra(tok, {"rkm_subohm": True, "explicit_unit": True})


def _recover_clipped_resistor_refdes(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float,
    refdes_anchor: Dict[str, AnnotatedTextToken],
    assigned_scores: Dict[str, List[float]],
    stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
    blocked_token_ids: Optional[Set[int]] = None,
    blocked_element_ids: Optional[Set[str]] = None,
    med_span: Optional[float] = None,
) -> None:
    """
    Stage-Local / Sheet-Wide RefDes Numbering Series Consistency:
    Promote an unassigned bare integer token `N` (`clipped_refdes_candidate` OR E24-colliding
    bare integer like `100`, `120`, `220`, `330`, `470` when an explicit-unit/other value is
    already present nearby) adjacent to an unlabeled resistor into recovered RefDes `R{N}`
    when `N` falls inside the local stage's `[min_R - 8, max_R + 8]` series and is unused!
    """
    blk_els = blocked_element_ids or set()
    blk_toks = blocked_token_ids or set()
    unlabeled_res = [
        el for el in elements
        if el.id not in blk_els and el.comp_type in ("res", "varres") and el.refdes is None
    ]
    if not unlabeled_res:
        return

    # Collect local observed R/VR RefDes numbers & already-used IDs
    local_ref_records: List[Tuple[float, float, int]] = []
    used_res_nums: Set[int] = set()
    for el in elements:
        if el.comp_type in ("res", "varres") and el.refdes:
            rn = _extract_res_refdes_num(el.refdes)
            if rn is not None:
                local_ref_records.append((el.cx, el.cy, rn))
                used_res_nums.add(rn)
    for t in tokens:
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                local_ref_records.append((t.cx, t.cy, rn))
                used_res_nums.add(rn)
    if stage_context:
        for cx_s, cy_s, cn, _ in stage_context:
            local_ref_records.append((cx_s, cy_s, cn))

    if len(local_ref_records) < 2:
        return

    # Lone non-R prefix tokens ('C', 'L', 'Q', 'D') that indicate 'C 707' -> C707, NOT R707
    lone_non_r_prefs = [
        t for t in tokens
        if t.assigned_element_id is None
        and (t.text or "").strip().upper() in ("C", "L", "Q", "D", "T", "U")
    ]
    unlabeled_non_res = [
        el for el in elements
        if el.comp_type not in ("res", "varres", "gnd") and el.refdes is None
    ]

    # Collect candidate promotions: (priority_tier, d_ce, el, tok, n_val)
    cands: List[Tuple[int, float, Element, AnnotatedTextToken, int]] = []
    span = float(med_span) if (med_span is not None and med_span > 0.0) else _median_element_span(elements)
    series_radius = _res_series_neighborhood_radius(elements, med_span=span)
    max_d = min(search_radius, max(95.0, 2.0 * span))

    for tok in tokens:
        if tok.assigned_element_id is not None or id(tok) in blk_toks:
            continue
        n_val = _extract_clipped_refdes_candidate_int(tok)
        if n_val is None or n_val in used_res_nums:
            continue

        # Guard against split non-resistor RefDes like lone 'C' + '707'
        tx0, ty0, tw, th = tok.bbox
        has_left_non_r_pref = any(
            abs(tok.cy - lt.cy) <= max(16.0, 0.7 * th)
            and -6.0 <= (tx0 - (lt.bbox[0] + lt.bbox[2])) <= 20.0
            for lt in lone_non_r_prefs
        )
        if has_left_non_r_pref:
            continue

        # Build local stage bands within scale-relative neighborhood of this token (or all records in single-stage)
        near_nums = [
            rn for rx, ry, rn in local_ref_records
            if (not stage_context) or math.hypot(rx - tok.cx, ry - tok.cy) <= series_radius
        ]
        # Also block reusing any R{n_val} already observed within this stage neighborhood
        if stage_context and any(
            cn == n_val and math.hypot(cx_s - tok.cx, cy_s - tok.cy) <= series_radius
            for cx_s, cy_s, cn, _ in stage_context
        ):
            continue

        bands = _build_res_series_bands(near_nums, max_gap=40)
        if not _is_in_res_series(n_val, bands, margin=8, min_band_count=2):
            continue

        is_non_e24 = (n_val not in _E24_BARE_RES_VALS)

        for el in unlabeled_res:
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce > max_d:
                continue

            # Guard: don't steal a clipped cap/diode/inductor number sitting right on a non-resistor!
            if any(_token_element_distance(tok, nr)[0] < 0.70 * d_ce for nr in unlabeled_non_res):
                continue

            if not is_non_e24:
                # E24-colliding bare integer (e.g. '100', '120', '220', '330', '470'):
                # ONLY promote to RefDes when the resistor already has a clear explicit-unit
                # value ('10K', '4.7K', '10KB', '2P390') OR another non-series bare E24 value nearby!
                has_other_val = False
                for vt in tokens:
                    if vt is tok or vt.assigned_element_id is not None or vt.role != "value":
                        continue
                    vd, _, _ = _token_element_distance(vt, el)
                    if vd > search_radius:
                        continue
                    if vt.comp_hint == "res":
                        has_other_val = True
                        break
                    if vt.comp_hint is None and (vt.text or "").strip().isdigit():
                        v_int = int(vt.text.strip())
                        if v_int in _E24_BARE_RES_VALS and not _is_in_res_series(v_int, bands, margin=8):
                            has_other_val = True
                            break
                if not has_other_val:
                    continue

            cands.append((0 if is_non_e24 else 1, d_ce, el, tok, n_val))

    cands.sort(key=lambda item: (item[0], item[1]))
    claimed_el_ids: Set[str] = set()
    claimed_tok_ids: Set[int] = set()
    for _, _, el, tok, n_val in cands:
        if el.id in claimed_el_ids or id(tok) in claimed_tok_ids or n_val in used_res_nums:
            continue
        claimed_el_ids.add(el.id)
        claimed_tok_ids.add(id(tok))
        used_res_nums.add(n_val)

        rec_ref = f"R{n_val}"
        tok.role = "refdes"
        tok.text = rec_ref
        tok.comp_hint = "res"
        tok.parsed_value = None
        tok.assigned_element_id = el.id
        _set_token_extra(tok, {"recovered_clipped_refdes": True})

        el.refdes = rec_ref
        lbl = el.ensure_labels()
        lbl.recovered_clipped_refdes = True
        refdes_anchor[el.id] = tok
        assigned_scores[el.id].append(tok.score)
        if lbl.token_roles is None:
            lbl.token_roles = []
        if "refdes" not in lbl.token_roles:
            lbl.token_roles.append("refdes")
