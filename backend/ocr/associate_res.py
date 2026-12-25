"""Resistor/capacitor-specific association heuristics for schematic OCR labeling.

Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Series Disambiguation, Bare-Value
Promotion & Adjacent Voltage Guarding). Provides electrolytic capacitor voltage-fragment
demotion, tight RefDes/value block pairing, local resistor numbering-series indexing,
contextual European RKM sub-ohm (`R47` -> `0.47`) promotion, and clipped RefDes recovery.
"""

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
    """Compute the scale-relative neighborhood radius for local resistor RefDes series checks.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Scale).
    Inputs: `elements` (`Element` sequence) and optional precomputed `med_span` in pixels.
    Outputs: Radius float `max(360.0, 14.5 * span)` in image/tile pixel coordinates.
    """
    span = float(med_span) if (med_span is not None and med_span > 0.0) else _median_element_span(elements)
    return max(360.0, 14.5 * span)


def _build_res_series_bands(
    nums: Sequence[int],
    *,
    max_gap: int = 40,
) -> List[Tuple[int, int, int]]:
    """Cluster observed resistor RefDes integers (`1..999`) into contiguous numbering bands.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Banding).
    Inputs: `nums` sequence of RefDes numbers and `max_gap` maximum consecutive step within one band.
    Outputs: Sorted list of `(band_min, band_max, unique_count)` tuples representing local series bands.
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
    """Check whether integer `n` falls within a populated resistor numbering series band.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Membership).
    Inputs: Candidate integer `n`, `bands` (`(band_min, band_max, count)`), `margin`, and `min_band_count`.
    Outputs: `True` if any band with `count >= min_band_count` covers `[n - margin, n + margin]`, else `False`.
    """
    for b_min, b_max, cnt in bands:
        if cnt >= min_band_count and (b_min - margin) <= n <= (b_max + margin):
            return True
    return False


def _guard_adjacent_cap_voltage_tokens(tokens: List[AnnotatedTextToken]) -> None:
    """Demote split electrolytic capacitor voltage fragments so they never bind to resistors.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Adjacent Voltage Guarding).
    Inputs: `tokens` mutable list of `AnnotatedTextToken` in image/tile pixel coordinates.
    Outputs: `None`; mutates matching unassigned bare-value tokens (`/25`, non-E24 voltage ints,
        or E24 ints `16`/`50` adjacent to cap `/` or `uF` tokens) in place to `role='other'`.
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
    """Greedily pair tight stacked, side-by-side, or inline `(refdes, value)` text blocks 1-to-1.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Block Pairing).
    Inputs: `tokens` in image/tile pixel coords, `allow_assigned_refdes`, DPI-scaling `search_radius`,
        `include_caps` (explicit-unit cap values only), and optional `excluded_token_ids`.
    Outputs: `(ref_to_val, val_to_ref)` dicts keyed by `id(tok)` giving unique paired partners.
    """
    excl = excluded_token_ids or set()
    dpi_scale = max(1.0, float(search_radius) / 95.0)

    def _pair_group(
        refs: Sequence[AnnotatedTextToken],
        vals: Sequence[AnnotatedTextToken],
        *,
        is_res: bool,
    ) -> List[Tuple[float, AnnotatedTextToken, AnnotatedTextToken]]:
        """Score tight vertical/horizontal `(refdes, value)` block pairs within one component group.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Block Pairing).
        Inputs: `refs` RefDes tokens, `vals` candidate value tokens, and `is_res` flag enabling
            self-number overlap rejection and bare-integer tie-break penalties.
        Outputs: List of `(pair_score, ref_tok, val_tok)` tuples ready for greedy 1-to-1 matching.
        """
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


class _ResSeriesIndex:
    """Spatial index of local resistor RefDes numbering series across elements, tokens, and stage context.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Series Disambiguation).
    Shared by contextual RKM sub-ohm promotion and clipped-RefDes integer recovery to query
    nearby numbering bands, used numbers, and high-series neighbor RefDeses.
    """

    def __init__(
        self,
        elements: Sequence[Element],
        tokens: Sequence[AnnotatedTextToken],
        *,
        stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
        med_span: Optional[float] = None,
    ) -> None:
        """Index resistor/varres RefDes coordinates and numbers from elements, tokens, and stage context.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Index Init).
        Inputs: `elements`, `tokens` in image/tile pixel coords, optional `stage_context`
            `(cx, cy, num, ref_str)` tuples, and optional `med_span` px.
        Outputs: `None`; populates `series_radius`, `token_refs`, `el_refs`, `stage_refs`, `used_nums`, and `_all_recs`.
        """
        self.series_radius = _res_series_neighborhood_radius(elements, med_span=med_span)
        self.has_stage_ctx = bool(stage_context)
        self.token_refs: List[Tuple[float, float, int, AnnotatedTextToken]] = []
        self.el_refs: List[Tuple[float, float, int]] = []
        self.stage_refs: List[Tuple[float, float, int]] = (
            [(cx_s, cy_s, cn) for cx_s, cy_s, cn, _ in stage_context] if stage_context else []
        )
        self.used_nums: Set[int] = set()

        for el in elements:
            if el.comp_type in ("res", "varres") and el.refdes:
                rn = _extract_res_refdes_num(el.refdes)
                if rn is not None:
                    self.el_refs.append((el.cx, el.cy, rn))
                    self.used_nums.add(rn)
        for t in tokens:
            if t.role == "refdes" and t.comp_hint in ("res", "varres"):
                rn = _extract_res_refdes_num(t.text)
                if rn is not None:
                    self.token_refs.append((t.cx, t.cy, rn, t))
                    self.used_nums.add(rn)
        self._all_recs: List[Tuple[float, float, int]] = [
            *self.el_refs,
            *((x, y, rn) for x, y, rn, _ in self.token_refs),
            *self.stage_refs,
        ]

    @property
    def record_count(self) -> int:
        """Return total indexed resistor RefDes observations across elements, tokens, and stage context.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Index Query).
        Inputs: `self` (`_ResSeriesIndex`).
        Outputs: Integer length of `self._all_recs`.
        """
        return len(self._all_recs)

    def _in_radius(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Test whether two points lie within `self.series_radius` Euclidean distance.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Index Query).
        Inputs: Point coordinates `(x1, y1)` and `(x2, y2)` in image/tile pixel coordinates.
        Outputs: `True` when `hypot(x1 - x2, y1 - y2) <= self.series_radius`, else `False`.
        """
        return math.hypot(x1 - x2, y1 - y2) <= self.series_radius

    def bands_near(self, cx: float, cy: float) -> List[Tuple[int, int, int]]:
        """Build resistor numbering series bands around `(cx, cy)` using local or full observations.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Index Query).
        Inputs: Query point `(cx, cy)` in image/tile pixel coordinates.
        Outputs: List of `(band_min, band_max, unique_count)` tuples (`max_gap=40`), filtered to
            `series_radius` whenever sheet-wide `stage_context` is present.
        """
        near = [
            rn for rx, ry, rn in self._all_recs
            if (not self.has_stage_ctx) or self._in_radius(rx, ry, cx, cy)
        ]
        return _build_res_series_bands(near, max_gap=40)

    def stage_has_num_near(self, n_val: int, cx: float, cy: float) -> bool:
        """Check whether resistor number `n_val` already exists in stage context near `(cx, cy)`.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Series Index Query).
        Inputs: Candidate RefDes integer `n_val` and query point `(cx, cy)` in pixel coordinates.
        Outputs: `True` when `has_stage_ctx` is enabled and `n_val` occurs within `series_radius`, else `False`.
        """
        return self.has_stage_ctx and any(
            cn == n_val and self._in_radius(sx, sy, cx, cy)
            for sx, sy, cn in self.stage_refs
        )

    def other_nums_for_subohm(self, tok: AnnotatedTextToken, sub_int: int) -> List[int]:
        """Collect nearby resistor RefDes numbers excluding `tok` and `sub_int` for RKM checks.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, RKM Sub-Ohm Context).
        Inputs: Candidate `R\\d{2}` token `tok` and its 2-digit integer `sub_int`.
        Outputs: List of surrounding RefDes integers from nearby tokens, stage context, and assigned elements.
        """
        nums = [
            rn for x, y, rn, t in self.token_refs
            if t is not tok and self._in_radius(x, y, tok.cx, tok.cy)
        ]
        nums.extend(
            cn for sx, sy, cn in self.stage_refs
            if cn != sub_int and self._in_radius(sx, sy, tok.cx, tok.cy)
        )
        nums.extend(rn for _, _, rn in self.el_refs if rn != sub_int)
        return nums

    def high_series_token_refs(
        self, tok: AnnotatedTextToken, sub_int: int, pair_radius: float
    ) -> List[AnnotatedTextToken]:
        """Find nearby high-series (`>= 100`, gap `>= 40`) resistor RefDes tokens around `tok`.

        Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, RKM Sub-Ohm Context).
        Inputs: Candidate `R\\d{2}` token `tok`, integer `sub_int`, and search distance `pair_radius` px.
        Outputs: List of qualifying high-series `AnnotatedTextToken` RefDes tokens within `pair_radius`.
        """
        return [
            ot for ox, oy, on, ot in self.token_refs
            if ot is not tok
            and on >= 100
            and abs(on - sub_int) >= 40
            and math.hypot(tok.cx - ox, tok.cy - oy) <= pair_radius
        ]


def _has_high_series_subohm_context(
    tok: AnnotatedTextToken,
    sub_int: int,
    res_els: Sequence[Element],
    idx: _ResSeriesIndex,
    *,
    search_radius: float,
    pair_radius: float,
    after_pass1: bool,
) -> bool:
    r"""Verify whether an `R\d{2}` token sits beside a high-series resistor needing a value.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, RKM Sub-Ohm Context).
    Inputs: Candidate `tok`, 2-digit `sub_int`, resistor elements `res_els`, `idx` (`_ResSeriesIndex`),
        `search_radius`/`pair_radius` px, and `after_pass1` phase flag.
    Outputs: `True` if a nearby resistor has (or co-locates with) a RefDes `>= 100` separated by `>= 40`
        from `sub_int`, else `False`.
    """
    if after_pass1:
        for el in res_els:
            if el.value is not None or not el.refdes:
                continue
            en = _extract_res_refdes_num(el.refdes)
            if en is not None and en >= 100 and abs(en - sub_int) >= 40:
                if _token_element_distance(tok, el)[0] <= search_radius:
                    return True
        return False

    high_refs = idx.high_series_token_refs(tok, sub_int, pair_radius)
    if not high_refs:
        return False
    near_els = [el for el in res_els if _token_element_distance(tok, el)[0] <= search_radius]
    return any(
        _token_element_distance(ot, el)[0] <= search_radius
        for ot in high_refs
        for el in near_els
    )


def _resolve_contextual_rkm_subohm(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: float,
    stage_context: Optional[Sequence[Tuple[float, float, int, str]]] = None,
    after_pass1: bool = False,
    med_span: Optional[float] = None,
) -> None:
    r"""Reclassify out-of-series European RKM `R\d{2}` tokens (`R47` -> `0.47`) into sub-ohm values.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Bare/RKM Value Promotion).
    Inputs: `elements`, `tokens` in image/tile pixel coords, `search_radius` px, optional `stage_context`,
        `after_pass1` phase flag, and optional `med_span` px.
    Outputs: `None`; mutates qualifying unassigned `refdes` tokens in place (`role='value'`,
        `text`, `parsed_value`, and extra `rkm_subohm`/`explicit_unit` flags).
    """
    res_els = [el for el in elements if el.comp_type in ("res", "varres")]
    if not res_els:
        return
    idx = _ResSeriesIndex(elements, tokens, stage_context=stage_context, med_span=med_span)
    pair_radius = max(85.0, 0.90 * search_radius)

    for tok in tokens:
        if tok.role != "refdes" or tok.comp_hint != "res" or tok.assigned_element_id is not None:
            continue
        m_sub = re.fullmatch(r"R(\d{2})", (tok.text or "").strip())
        if not m_sub:
            continue
        sub_int = int(m_sub.group(1))
        if sub_int not in _SUBOHM_RKM_VALS:
            continue

        other_nums = idx.other_nums_for_subohm(tok, sub_int)
        if any(abs(on - sub_int) <= 15 for on in other_nums):
            continue
        if _is_in_res_series(sub_int, _build_res_series_bands(other_nums, max_gap=40), margin=15):
            continue
        if not _has_high_series_subohm_context(
            tok, sub_int, res_els, idx, search_radius=search_radius, pair_radius=pair_radius, after_pass1=after_pass1
        ):
            continue

        sub_val = sub_int / 100.0
        tok.role = "value"
        tok.text = f"{sub_val:g}"
        tok.comp_hint = "res"
        tok.parsed_value = sub_val
        _set_token_extra(tok, {"rkm_subohm": True, "explicit_unit": True})


def _has_supporting_resistor_value(
    el: Element,
    exclude_tok: AnnotatedTextToken,
    unassigned_vals: Sequence[AnnotatedTextToken],
    bands: Sequence[Tuple[int, int, int]],
    search_radius: float,
) -> bool:
    """Check whether `el` has another explicit or non-series bare E24 resistor value in reach.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Clipped RefDes Guard).
    Inputs: Unlabeled resistor `el`, excluded candidate `exclude_tok`, `unassigned_vals`,
        local series `bands`, and `search_radius` px.
    Outputs: `True` when another explicit resistor value or out-of-series bare E24 integer lies
        within `search_radius` of `el`, else `False`.
    """
    for vt in unassigned_vals:
        if vt is exclude_tok or _token_element_distance(vt, el)[0] > search_radius:
            continue
        if vt.comp_hint == "res":
            return True
        if vt.comp_hint is None and (vt.text or "").strip().isdigit():
            v_int = int(vt.text.strip())
            if v_int in _E24_BARE_RES_VALS and not _is_in_res_series(v_int, bands, margin=8):
                return True
    return False


def _apply_recovered_clipped_refdes(
    el: Element,
    tok: AnnotatedTextToken,
    n_val: int,
    refdes_anchor: Dict[str, AnnotatedTextToken],
    assigned_scores: Dict[str, List[float]],
) -> None:
    """Promote bare integer token `tok` to recovered RefDes `R{n_val}` and bind it to `el`.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Clipped RefDes Promotion).
    Inputs: Target resistor `el`, bare-integer `tok`, RefDes integer `n_val`, and mutable
        `refdes_anchor` / `assigned_scores` maps.
    Outputs: `None`; mutates `tok`, `el.refdes`, `el.labels`, `refdes_anchor[el.id]`, and
        `assigned_scores[el.id]` in place.
    """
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
    """Promote unused in-series bare integers adjacent to unlabeled resistors into `R{N}` RefDeses.

    Stage: Stage 7 (Semantic Labeling — Resistor/Capacitor Disambiguation, Clipped RefDes Recovery).
    Inputs: `elements`, `tokens` in image/tile pixel coords, `search_radius` px, mutable
        `refdes_anchor` and `assigned_scores`, plus optional `stage_context`, `blocked_token_ids`,
        `blocked_element_ids`, and `med_span`.
    Outputs: `None`; greedily binds non-E24 (tier 0) then value-backed E24 (tier 1) series-consistent
        bare integers onto unlabeled resistors in place via `_apply_recovered_clipped_refdes`.
    """
    blk_els = blocked_element_ids or set()
    blk_toks = blocked_token_ids or set()
    unlabeled_res = [
        el for el in elements
        if el.id not in blk_els and el.comp_type in ("res", "varres") and el.refdes is None
    ]
    if not unlabeled_res:
        return

    span = float(med_span) if (med_span is not None and med_span > 0.0) else _median_element_span(elements)
    idx = _ResSeriesIndex(elements, tokens, stage_context=stage_context, med_span=span)
    if idx.record_count < 2:
        return

    lone_non_r_prefs = [
        t for t in tokens
        if t.assigned_element_id is None
        and (t.text or "").strip().upper() in ("C", "L", "Q", "D", "T", "U")
    ]
    unlabeled_non_res = [
        el for el in elements
        if el.comp_type not in ("res", "varres", "gnd") and el.refdes is None
    ]
    unassigned_vals = [
        t for t in tokens if t.assigned_element_id is None and t.role == "value"
    ]
    max_d = min(search_radius, max(95.0, 2.0 * span))
    cands: List[Tuple[int, float, Element, AnnotatedTextToken, int]] = []

    for tok in tokens:
        if tok.assigned_element_id is not None or id(tok) in blk_toks:
            continue
        n_val = _extract_clipped_refdes_candidate_int(tok)
        if n_val is None or n_val in idx.used_nums or idx.stage_has_num_near(n_val, tok.cx, tok.cy):
            continue
        tx0, _, _, th = tok.bbox
        if any(
            abs(tok.cy - lt.cy) <= max(16.0, 0.7 * th)
            and -6.0 <= (tx0 - (lt.bbox[0] + lt.bbox[2])) <= 20.0
            for lt in lone_non_r_prefs
        ):
            continue
        bands = idx.bands_near(tok.cx, tok.cy)
        if not _is_in_res_series(n_val, bands, margin=8, min_band_count=2):
            continue

        is_non_e24 = n_val not in _E24_BARE_RES_VALS
        tier = 0 if is_non_e24 else 1
        for el in unlabeled_res:
            d_ce = _token_element_distance(tok, el)[0]
            if d_ce > max_d:
                continue
            if any(_token_element_distance(tok, nr)[0] < 0.70 * d_ce for nr in unlabeled_non_res):
                continue
            if not is_non_e24 and not _has_supporting_resistor_value(el, tok, unassigned_vals, bands, search_radius):
                continue
            cands.append((tier, d_ce, el, tok, n_val))

    cands.sort(key=lambda item: (item[0], item[1]))
    claimed_el_ids: Set[str] = set()
    claimed_tok_ids: Set[int] = set()
    for _, _, el, tok, n_val in cands:
        if el.id in claimed_el_ids or id(tok) in claimed_tok_ids or n_val in idx.used_nums:
            continue
        claimed_el_ids.add(el.id)
        claimed_tok_ids.add(id(tok))
        idx.used_nums.add(n_val)
        _apply_recovered_clipped_refdes(el, tok, n_val, refdes_anchor, assigned_scores)
