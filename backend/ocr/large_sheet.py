"""Partitioned O(N) annotation for large sheets."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .parts import _DUAL_TRANSISTOR_PARTS
from .common import (
    _TRANSISTOR_TYPES,
    _extract_clipped_refdes_candidate_int,
    _extract_res_refdes_num,
    _median_element_span,
    _token_element_distance,
)
from .associate import (
    _apply_part_number_to_element,
    _collect_net_flags,
    _link_stacked_multi_refdes,
    _refine_comp_type_from_evidence,
    annotate_elements_with_ocr,
)
from .associate_cost import _compatibility_weight
from .associate_res import _guard_adjacent_cap_voltage_tokens, _res_series_neighborhood_radius
from .classify import classify_text_token


def _bisect_large_cluster(
    sub_els: List[Element],
    sub_toks: List[AnnotatedTextToken],
    *,
    max_cluster_elements: int = 45,
) -> List[Tuple[List[Element], List[AnnotatedTextToken]]]:
    """
    Recursively bisect an oversized chained cluster (`len(sub_els) > max_cluster_elements`)
    along its widest axis at the largest spatial gap near the median, routing each token
    exclusively to the half containing its nearest compatible element.
    Guarantees O(N) linear runtime and zero cross-stage assignment leakage!
    """
    if len(sub_els) <= max_cluster_elements:
        return [(sub_els, sub_toks)]

    xs = [el.cx for el in sub_els]
    ys = [el.cy for el in sub_els]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    use_x = span_x >= span_y

    ordered = sorted(sub_els, key=(lambda e: e.cx) if use_x else (lambda e: e.cy))
    coords = [e.cx if use_x else e.cy for e in ordered]
    n = len(ordered)
    lo = max(1, int(math.floor(n * 0.28)))
    hi = min(n - 1, int(math.ceil(n * 0.72)))
    if lo >= hi:
        split_idx = n // 2
    else:
        best_gap = -1.0
        split_idx = n // 2
        for k in range(lo, hi):
            gap = coords[k] - coords[k - 1]
            if gap > best_gap:
                best_gap = gap
                split_idx = k

    left_els = ordered[:split_idx]
    right_els = ordered[split_idx:]
    if not left_els or not right_els:
        return [(sub_els, sub_toks)]

    left_toks: List[AnnotatedTextToken] = []
    right_toks: List[AnnotatedTextToken] = []

    def _nearest_dist(tok: AnnotatedTextToken, els: Sequence[Element]) -> float:
        best_compat = float("inf")
        best_any = float("inf")
        for el in els:
            d_ce, _, _ = _token_element_distance(tok, el)
            if d_ce < best_any:
                best_any = d_ce
            if _compatibility_weight(tok, el) is not None and d_ce < best_compat:
                best_compat = d_ce
        return best_compat if best_compat < float("inf") else best_any + 1e4

    for tok in sub_toks:
        dl = _nearest_dist(tok, left_els)
        dr = _nearest_dist(tok, right_els)
        if dl <= dr:
            left_toks.append(tok)
        else:
            right_toks.append(tok)

    return _bisect_large_cluster(
        left_els, left_toks, max_cluster_elements=max_cluster_elements
    ) + _bisect_large_cluster(
        right_els, right_toks, max_cluster_elements=max_cluster_elements
    )


def _unassigned_net_flags(tok_list: Sequence[AnnotatedTextToken]) -> List[Dict[str, Any]]:
    """Net / power-rail / ground flags for every unassigned `net` token."""
    return _collect_net_flags(tok_list)


@dataclass(frozen=True)
class _SheetRadii:
    eff: float
    legend_link: float
    pn_link: float
    med_span: float


def _large_sheet_radii(el_list: Sequence[Element], search_radius: Optional[float]) -> _SheetRadii:
    med_span = _median_element_span(el_list)
    eff_radius = (
        float(search_radius)
        if search_radius is not None
        else max(75.0, 2.6 * med_span)
    )
    legend_link_radius = (
        eff_radius * 2.2
        if search_radius is not None
        else max(eff_radius * 3.0, 9.5 * med_span)
    )
    pn_link_radius = (
        eff_radius * 1.15
        if search_radius is not None
        else max(eff_radius * 1.85, 5.7 * med_span)
    )
    return _SheetRadii(eff_radius, legend_link_radius, pn_link_radius, med_span)


def _binding_token_indices(tok_list: Sequence[AnnotatedTextToken]) -> List[int]:
    """Candidate component-binding tokens (net labels stay out of the proximity graph
    so shared bus-rail text never falsely bridges separate circuit modules)."""
    return [
        idx
        for idx, t in enumerate(tok_list)
        if t.role in ("refdes", "value", "part_number", "multi_refdes")
        or (t.role == "other" and _extract_clipped_refdes_candidate_int(t) is not None)
    ]


class _DisjointSet:
    """Union-find with path halving; `union(a, b)` attaches b's root under a's root."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _union_paired_legend_tokens(
    dsu: _DisjointSet, tok_list: Sequence[AnnotatedTextToken], cand_tok_indices: List[int], n_el: int
) -> None:
    """Keep paired multi_refdes & part_number tokens in the same neighborhood."""
    multi_refs_by_key: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for loc_t, orig_t in enumerate(cand_tok_indices):
        t = tok_list[orig_t]
        if t.refdes_list and t.role in ("multi_refdes", "part_number"):
            multi_refs_by_key[tuple(t.refdes_list)].append(loc_t)
    for group_locs in multi_refs_by_key.values():
        if len(group_locs) >= 2:
            for a_idx in range(len(group_locs)):
                ta = tok_list[cand_tok_indices[group_locs[a_idx]]]
                for b_idx in range(a_idx + 1, len(group_locs)):
                    tb = tok_list[cand_tok_indices[group_locs[b_idx]]]
                    if math.hypot(ta.cx - tb.cx, ta.cy - tb.cy) <= 95.0:
                        dsu.union(n_el + group_locs[a_idx], n_el + group_locs[b_idx])


def _element_token_link_limit(
    tok: AnnotatedTextToken, el: Element, el_base_r: float, radii: _SheetRadii
) -> Optional[float]:
    """Max linking distance for a compatible (token, element) pair, or None to skip the pair."""
    has_mult = bool(
        tok.role == "part_number"
        and re.search(r"(?i)[x×]\s*\d\s*$", tok.raw_text.strip())
    )
    if tok.role in ("multi_refdes", "part_number") and (tok.refdes_list or has_mult):
        return max(el_base_r * 1.15, radii.legend_link)
    if tok.role == "part_number":
        return max(el_base_r * 1.15, radii.pn_link)
    if tok.role == "other" and _extract_clipped_refdes_candidate_int(tok) is not None:
        if el.comp_type != "res":
            return None
        return min(el_base_r, 95.0)
    return el_base_r


def _union_elements_with_tokens(
    dsu: _DisjointSet,
    el_list: Sequence[Element],
    tok_list: Sequence[AnnotatedTextToken],
    cand_tok_indices: List[int],
    tok_tree: cKDTree,
    radii: _SheetRadii,
) -> None:
    """Connect each element to nearby compatible tokens (and tight Pass-4b cross-family tokens)."""
    n_el = len(el_list)
    for i, el in enumerate(el_list):
        if el.comp_type == "gnd":
            continue
        _, _, bw, bh = el.bbox
        half_diag = 0.5 * math.hypot(bw, bh)
        el_base_r = max(radii.eff, min(180.0, 0.9 * max(bw, bh) + 55.0))
        query_r = half_diag + max(el_base_r * 1.15, radii.legend_link)
        nbrs = tok_tree.query_ball_point([el.cx, el.cy], r=query_r)
        for loc_t in nbrs:
            tok = tok_list[cand_tok_indices[loc_t]]
            d_ce, _, _ = _token_element_distance(tok, el)
            compat = _compatibility_weight(tok, el)
            if compat is not None:
                lim = _element_token_link_limit(tok, el, el_base_r, radii)
                if lim is not None and d_ce <= lim:
                    dsu.union(i, n_el + loc_t)
            elif d_ce <= 48.0 and tok.role in ("refdes", "value", "part_number"):
                # Tight Pass-4b cross-family semantic refinement window
                dsu.union(i, n_el + loc_t)


def _partition_large_sheet(
    el_list: List[Element],
    tok_list: List[AnnotatedTextToken],
    radii: _SheetRadii,
) -> Tuple[Dict[int, List[Element]], Dict[int, List[AnnotatedTextToken]]]:
    """Connected components of the element/token proximity graph: `(comp_els, comp_toks)` by root."""
    n_el = len(el_list)
    cand_tok_indices = _binding_token_indices(tok_list)
    n_ctok = len(cand_tok_indices)

    # Disjoint-set union over nodes: [0 .. n_el - 1] = elements, [n_el .. n_el + n_ctok - 1] = cand tokens
    dsu = _DisjointSet(n_el + n_ctok)
    if n_ctok > 0:
        tok_pts = np.array(
            [[tok_list[i].cx, tok_list[i].cy] for i in cand_tok_indices],
            dtype=np.float64,
        )
        tok_tree = cKDTree(tok_pts)
        _union_paired_legend_tokens(dsu, tok_list, cand_tok_indices, n_el)
        _union_elements_with_tokens(dsu, el_list, tok_list, cand_tok_indices, tok_tree, radii)

    comp_els: Dict[int, List[Element]] = defaultdict(list)
    comp_toks: Dict[int, List[AnnotatedTextToken]] = defaultdict(list)
    for i, el in enumerate(el_list):
        comp_els[dsu.find(i)].append(el)
    for loc_t, orig_t in enumerate(cand_tok_indices):
        comp_toks[dsu.find(n_el + loc_t)].append(tok_list[orig_t])
    return comp_els, comp_toks


_ResRef = Tuple[float, float, int, str]


def _sheet_res_refdes_records(tok_list: Sequence[AnnotatedTextToken]) -> Tuple[List[_ResRef], Optional[cKDTree]]:
    """Sheet-wide R/VR RefDes records so bisected sub-clusters still see their full stage series."""
    sheet_res_refs: List[_ResRef] = []
    for t in tok_list:
        if t.role == "refdes" and t.comp_hint in ("res", "varres"):
            rn = _extract_res_refdes_num(t.text)
            if rn is not None:
                sheet_res_refs.append((t.cx, t.cy, rn, t.text.upper()))
    sheet_res_ref_tree = (
        cKDTree(np.array([[r[0], r[1]] for r in sheet_res_refs], dtype=np.float64))
        if sheet_res_refs
        else None
    )
    return sheet_res_refs, sheet_res_ref_tree


def _stage_res_refdes_context(
    sub_e: Sequence[Element],
    sheet_res_refs: List[_ResRef],
    sheet_res_ref_tree: Optional[cKDTree],
    *,
    med_span: Optional[float] = None,
) -> Optional[List[_ResRef]]:
    """Resistor RefDes records within scale-relative reach of a sub-cluster containing resistors."""
    if sheet_res_ref_tree is None or not any(e.comp_type in ("res", "varres") for e in sub_e):
        return None
    min_x = min(e.cx for e in sub_e)
    max_x = max(e.cx for e in sub_e)
    min_y = min(e.cy for e in sub_e)
    max_y = max(e.cy for e in sub_e)
    mid_x = 0.5 * (min_x + max_x)
    mid_y = 0.5 * (min_y + max_y)
    series_r = _res_series_neighborhood_radius(sub_e, med_span=med_span)
    span_r = 0.5 * math.hypot(max_x - min_x, max_y - min_y) + series_r
    idxs = sheet_res_ref_tree.query_ball_point([mid_x, mid_y], r=span_r)
    if idxs:
        return [sheet_res_refs[int(k)] for k in idxs]
    return None


def _annotate_local_clusters(
    comp_els: Dict[int, List[Element]],
    comp_toks: Dict[int, List[AnnotatedTextToken]],
    tok_list: Sequence[AnnotatedTextToken],
    radii: _SheetRadii,
) -> None:
    """Run `annotate_elements_with_ocr` independently per bounded local cluster."""
    sheet_res_refs, sheet_res_ref_tree = _sheet_res_refdes_records(tok_list)
    for root, c_els in comp_els.items():
        c_toks = comp_toks.get(root)
        if not c_toks:
            continue
        sub_clusters = _bisect_large_cluster(c_els, c_toks, max_cluster_elements=45)
        for sub_e, sub_t in sub_clusters:
            if sub_e and sub_t:
                stage_ctx = _stage_res_refdes_context(
                    sub_e, sheet_res_refs, sheet_res_ref_tree, med_span=radii.med_span
                )
                annotate_elements_with_ocr(
                    sub_e,
                    sub_t,
                    search_radius=radii.eff,
                    _is_large_sheet_cluster=True,
                    _stage_res_refdes_context=stage_ctx,
                )


def _pn_target_count(pn_tok: AnnotatedTextToken) -> int:
    m_cnt = re.search(r"(?i)[x×]\s*([2-6])\s*$", (pn_tok.raw_text or "").strip())
    mult_n = int(m_cnt.group(1)) if m_cnt else 1
    return max(1, mult_n, len(pn_tok.refdes_list))


def _propagate_dual_transistor_packages(
    el_list: Sequence[Element],
    *,
    med_span: Optional[float] = None,
) -> None:
    """Propagate dual matched transistor packages (e.g. 2SA798) to their side-by-side twin
    using scale-relative geometry derived from `med_span` and symbol span."""
    span_ref = float(med_span) if (med_span is not None and med_span > 0.0) else _median_element_span(el_list)
    for el in el_list:
        if not el.part_number or el.part_number.upper() not in _DUAL_TRANSISTOR_PARTS:
            continue
        if el.comp_type not in _TRANSISTOR_TYPES:
            continue
        el_span = float(max(el.bbox[2], el.bbox[3]))
        max_dy = max(0.60 * span_ref, 0.28 * el_span)
        min_dx = max(0.95 * span_ref, 0.48 * el_span)
        max_dx = max(3.25 * span_ref, 1.60 * el_span)
        best_twin: Optional[Element] = None
        best_td = max_dx
        for cand in el_list:
            if cand is el or cand.part_number is not None:
                continue
            if cand.comp_type not in _TRANSISTOR_TYPES:
                continue
            dy = abs(cand.cy - el.cy)
            dx = abs(cand.cx - el.cx)
            if dy <= max_dy and min_dx <= dx <= best_td:
                best_td = dx
                best_twin = cand
        if best_twin is not None:
            best_twin.part_number = el.part_number
            _refine_comp_type_from_evidence(best_twin, el.comp_type, source="part_number")
            twin_lbl = best_twin.ensure_labels()
            if el.labels is not None and el.labels.spice_model is not None:
                twin_lbl.spice_model = el.labels.spice_model
            twin_lbl.dual_package_pair = el.id


def _bind_part_number(el: Element, pn_tok: AnnotatedTextToken) -> None:
    """Apply a callout part number to `el` and record the binding on the token."""
    _apply_part_number_to_element(el, pn_tok, shared_legend=pn_tok.raw_text)
    if len(pn_tok.refdes_list) >= 2:
        el.ensure_labels().shared_refdes_group = list(pn_tok.refdes_list)
    prev_ids = [s for s in (pn_tok.assigned_element_id or "").split(",") if s]
    if el.id not in prev_ids:
        prev_ids.append(el.id)
        pn_tok.assigned_element_id = ",".join(prev_ids)


def _best_refdes_callout_element(
    pn_tok: AnnotatedTextToken,
    r_up: str,
    el_list: Sequence[Element],
    all_pn_toks: List[AnnotatedTextToken],
    eff_radius: float,
    med_span: float,
) -> Optional[Element]:
    """Nearest unfilled element named `r_up` for callout `pn_tok` (not closer to another local callout)."""
    best_el: Optional[Element] = None
    best_d = max(eff_radius * 6.5, 21.5 * med_span)
    local_pn_guard_r = max(eff_radius * 1.45, 4.3 * med_span)
    local_pn_margin = 0.80 * med_span
    for el in el_list:
        if el.part_number is not None or not el.refdes:
            continue
        if el.refdes.upper() != r_up:
            continue
        if _compatibility_weight(pn_tok, el) is None:
            continue
        d_ce, _, _ = _token_element_distance(pn_tok, el)
        if d_ce > best_d:
            continue
        # Guard: do not steal from a genuinely LOCAL dedicated part_number token
        # (never let a distant stage header legend block an explicit RefDes header match!)
        has_closer_other = any(
            op is not pn_tok
            and op.text.upper() != pn_tok.text.upper()
            and _compatibility_weight(op, el) is not None
            and (not op.refdes_list or r_up in {r.upper() for r in op.refdes_list})
            and _token_element_distance(op, el)[0] <= local_pn_guard_r
            and _token_element_distance(op, el)[0] + local_pn_margin < d_ce
            for op in all_pn_toks
        )
        if has_closer_other:
            continue
        best_d = d_ce
        best_el = el
    return best_el


def _bind_refdes_matched_callouts(
    el_list: Sequence[Element],
    all_pn_toks: List[AnnotatedTextToken],
    eff_radius: float,
    med_span: float,
) -> None:
    """P1: exact RefDes-matched callout legends (both single & shared RefDes headers)."""
    for pn_tok in all_pn_toks:
        if not pn_tok.refdes_list:
            continue
        for r_name in pn_tok.refdes_list:
            best_el = _best_refdes_callout_element(
                pn_tok, r_name.upper(), el_list, all_pn_toks, eff_radius, med_span
            )
            if best_el is not None:
                _bind_part_number(best_el, pn_tok)


@dataclass(frozen=True)
class _PnRadii:
    multi: float
    stereo_multi: float
    single_ref: float
    single: float
    med_span: float
    stereo_sib_tol: float
    stereo_hdr_tol: float
    sym_align_tol: float
    sym_max_dist: float
    fallback_already: float

    @classmethod
    def from_scale(cls, eff_radius: float, med_span: float) -> "_PnRadii":
        span = max(16.0, float(med_span))
        return cls(
            multi=max(eff_radius * 6.8, 22.5 * span),
            stereo_multi=max(eff_radius * 10.5, 35.5 * span),
            single_ref=max(eff_radius * 3.8, 12.2 * span),
            single=max(eff_radius * 2.8, 9.0 * span),
            med_span=span,
            stereo_sib_tol=1.30 * span,
            stereo_hdr_tol=6.50 * span,
            sym_align_tol=1.05 * span,
            sym_max_dist=27.0 * span,
            fallback_already=10.0 * span,
        )


_PnSlot = Tuple[AnnotatedTextToken, float, List[Element]]


def _pn_slot_specs(
    el_list: Sequence[Element],
    all_pn_toks: List[AnnotatedTextToken],
    el_by_id_all: Dict[str, Element],
    pr: _PnRadii,
    allow_stereo_reach: bool,
) -> List[_PnSlot]:
    """One `(pn_tok, max_r, already_bound_siblings)` slot per still-unfilled callout instance."""
    slot_specs: List[_PnSlot] = []
    for pn_tok in all_pn_toks:
        target_n = _pn_target_count(pn_tok)
        if target_n >= 2:
            max_r = pr.stereo_multi if allow_stereo_reach else pr.multi
        elif pn_tok.refdes_list:
            max_r = pr.single_ref
        else:
            max_r = pr.single
        # Count ONLY elements bound to THIS callout token (not an unrelated board's token
        # that happens to share the same part number like '1S2473'!)
        own_ids = [s for s in (pn_tok.assigned_element_id or "").split(",") if s]
        already = [
            el_by_id_all[eid]
            for eid in own_ids
            if eid in el_by_id_all and el_by_id_all[eid].part_number
        ]
        # Fallback if element received part_number without recording assigned_element_id
        if not already:
            already = [
                el for el in el_list
                if el.part_number
                and el.part_number.upper() == pn_tok.text.upper()
                and _token_element_distance(pn_tok, el)[0] <= min(max_r, pr.fallback_already)
                and not any(
                    op is not pn_tok and el.id in (op.assigned_element_id or "").split(",")
                    for op in all_pn_toks
                )
            ]
        needed = target_n - len(already)
        if needed <= 0:
            continue
        if allow_stereo_reach and target_n < 2:
            continue
        # Allow multi-device legends (`target_n >= 2`) to see column/row-aligned stereo twins
        # up to stereo_multi_radius right inside Pass 1 so the global Hungarian solver never
        # swaps a close local legend (`1S2473` at 212px) with a far stereo header (`STV3H` at 780px)!
        eff_max_r = pr.stereo_multi if target_n >= 2 else max_r
        for _ in range(needed):
            slot_specs.append((pn_tok, eff_max_r, already))
    return slot_specs


def _pn_slot_cost(
    el: Element,
    pn_tok: AnnotatedTextToken,
    max_r: float,
    already_sibs: List[Element],
    pr: _PnRadii,
) -> Optional[float]:
    """Assignment cost of filling a callout slot with `el`, or None when infeasible."""
    compat = _compatibility_weight(pn_tok, el)
    if compat is None:
        return None
    d_ce, geom_d, _ = _token_element_distance(pn_tok, el)
    if d_ce > max_r:
        return None

    # Beyond multi_radius, strictly require column/row stereo alignment either with
    # an already-assigned sibling OR directly below/beside the callout header itself
    # (prevents diagonal cross-board jumps).
    if d_ce > pr.multi:
        aligned_sib = any(
            (abs(el.cx - sib.cx) <= pr.stereo_sib_tol or abs(el.cy - sib.cy) <= pr.stereo_sib_tol)
            for sib in already_sibs
        )
        aligned_hdr = (
            abs(el.cx - pn_tok.cx) <= pr.stereo_hdr_tol or abs(el.cy - pn_tok.cy) <= pr.stereo_hdr_tol
        )
        if not aligned_sib and not aligned_hdr:
            return None

    # Strong preference for exact subtype match (e.g. njf==njf, pnp==pnp, npn==npn, zener==zener)
    type_mult = 0.72 if (pn_tok.comp_hint and pn_tok.comp_hint == el.comp_type) else 1.08

    # Stereo / complementary sibling symmetry bonus when 1 half of a pair is already assigned
    sym_mult = 1.0
    if already_sibs:
        for sib in already_sibs:
            if abs(el.cx - sib.cx) <= pr.sym_align_tol or abs(el.cy - sib.cy) <= pr.sym_align_tol:
                if math.hypot(el.cx - sib.cx, el.cy - sib.cy) <= pr.sym_max_dist:
                    sym_mult = 0.80
                    break

    # RefDes match bonus if el.refdes is listed in pn_tok.refdes_list
    ref_mult = 1.0
    if el.refdes and pn_tok.refdes_list:
        if el.refdes.upper() in {r.upper() for r in pn_tok.refdes_list}:
            ref_mult = 0.50
        else:
            ref_mult = 1.22

    dist_scale = max(10.0, 0.60 * pr.med_span)
    return math.log1p(max(0.0, geom_d) / dist_scale) * 100.0 * compat * type_mult * sym_mult * ref_mult


def _run_global_pn_hungarian(
    el_list: Sequence[Element],
    all_pn_toks: List[AnnotatedTextToken],
    el_by_id_all: Dict[str, Element],
    pr: _PnRadii,
    allow_stereo_reach: bool,
) -> None:
    """P2: global optimal Hungarian assignment across all remaining unfilled part_number slots."""
    slot_specs = _pn_slot_specs(el_list, all_pn_toks, el_by_id_all, pr, allow_stereo_reach)
    unassigned_semi = [
        el for el in el_list
        if el.part_number is None and el.comp_type != "gnd"
    ]
    if not slot_specs or not unassigned_semi:
        return

    n_rows = len(unassigned_semi)
    n_cols = len(slot_specs)
    big_m = 1e6
    # Scale-invariant concave log-distance cost: log1p(35.5 / 0.60)*100 ≈ 409, so unmatch_cost=650
    # prefers matching valid pairs while making close dedicated callouts strongly beat
    # distant multi-device headers (preventing triangle-inequality swaps!).
    unmatch_cost = 650.0
    cost = np.full((n_rows, n_cols + n_rows), big_m, dtype=np.float64)
    for r_i in range(n_rows):
        cost[r_i, n_cols + r_i] = unmatch_cost

    feasible_any = False
    for r_i, el in enumerate(unassigned_semi):
        for c_j, (pn_tok, max_r, already_sibs) in enumerate(slot_specs):
            c_val = _pn_slot_cost(el, pn_tok, max_r, already_sibs, pr)
            if c_val is not None and c_val < unmatch_cost:
                cost[r_i, c_j] = c_val
                feasible_any = True

    if feasible_any:
        row_ind, col_ind = linear_sum_assignment(cost)
        for r_i, c_j in zip(row_ind, col_ind):
            if c_j < n_cols and cost[r_i, c_j] < unmatch_cost:
                el = unassigned_semi[int(r_i)]
                pn_tok, _, _ = slot_specs[int(c_j)]
                _bind_part_number(el, pn_tok)


def _solve_global_part_number_callouts(
    el_list: List[Element],
    tok_list: List[AnnotatedTextToken],
    radii: _SheetRadii,
) -> None:
    """Global post-cluster callout & multi-instance part-number solver.

    Resolves stage-wide single callouts ('Q1 2SK55', 'Q3 2SC461'), shared RefDes headers
    ('Q1, Q2 2SK30AW', 'Q14, Q15 2SA725') and multiplicity legends ('ERC01-02 x4', 'W06A x2')
    globally via Hungarian assignment so distant legends never steal elements belonging to a
    closer local callout.
    """
    all_pn_toks = [t for t in tok_list if t.role == "part_number"]
    med_span = radii.med_span

    # P0: Pair locally-assigned dual matched transistor packages (e.g. Q1/Q2 2SA798) BEFORE
    #     multi-device legends run so distant legends never steal the second half of a dual pair!
    _propagate_dual_transistor_packages(el_list, med_span=med_span)

    _bind_refdes_matched_callouts(el_list, all_pn_toks, radii.eff, med_span)
    # Pair any dual matched packages bound in P1 (e.g. Q1 2SA798 matched via refdes)
    _propagate_dual_transistor_packages(el_list, med_span=med_span)

    pr = _PnRadii.from_scale(radii.eff, med_span)
    el_by_id_all: Dict[str, Element] = {el.id: el for el in el_list}
    # First bind single callouts + tight dual-package parts (so dual packages pair up before multi-device legends!)
    _run_global_pn_hungarian(el_list, all_pn_toks, el_by_id_all, pr, allow_stereo_reach=False)
    _propagate_dual_transistor_packages(el_list, med_span=med_span)
    # Second pass: complete mirror stereo-channel pairs
    _run_global_pn_hungarian(el_list, all_pn_toks, el_by_id_all, pr, allow_stereo_reach=True)
    _propagate_dual_transistor_packages(el_list, med_span=med_span)
    _record_alternate_part_numbers(el_list, all_pn_toks, radii)


def _record_alternate_part_numbers(
    el_list: Sequence[Element],
    all_pn_toks: Sequence[AnnotatedTextToken],
    radii: Optional[_SheetRadii] = None,
) -> None:
    """Attach stacked/adjacent alternate equivalent part numbers (e.g. 'W03B / or 1S1885',
    'W06C / or 1S1886') onto their nearby primary-labeled semiconductor in `labels.alt_part_numbers`."""
    alt_max_d = max(radii.eff * 1.15, 3.0 * radii.med_span) if radii is not None else 125.0
    for tok in all_pn_toks:
        if tok.assigned_element_id is not None:
            continue
        t_up = (tok.text or "").strip().upper()
        if not t_up:
            continue
        best_el: Optional[Element] = None
        best_d = alt_max_d
        for el in el_list:
            if not el.part_number or el.part_number.upper() == t_up:
                continue
            if _compatibility_weight(tok, el) is None:
                continue
            d, _, _ = _token_element_distance(tok, el)
            if d < best_d:
                best_d = d
                best_el = el
        if best_el is not None:
            cur_alts = (best_el.labels.alt_part_numbers if best_el.labels is not None else None) or []
            if t_up not in {a.upper() for a in cur_alts}:
                lbl = best_el.ensure_labels()
                lbl.alt_part_numbers = [*cur_alts, tok.text.strip()]
            tok.assigned_element_id = best_el.id


def annotate_large_sheet_elements(
    elements: Sequence[Element],
    tokens: Sequence[AnnotatedTextToken],
    *,
    search_radius: Optional[float] = None,
) -> Tuple[List[Element], List[AnnotatedTextToken], List[Dict[str, Any]]]:
    """
    Locality-partitioned O(N) OCR annotation for large multi-stage schematics.

    Partitions `(elements, tokens)` into independent local spatial neighborhoods using
    a cKDTree-backed proximity graph (adaptive `search_radius = max(75.0, 2.6 * median_elem_span)`
    with bounded cluster bisection <= 45 elements), then executes the exact
    `annotate_elements_with_ocr` solver independently on each local cluster, followed by a
    global part-number callout solver.
    """
    el_list: List[Element] = list(elements)
    tok_list: List[AnnotatedTextToken] = list(tokens)

    if not tok_list:
        return el_list, tok_list, []

    # Guard split electrolytic voltage-rating tokens adjacent to cap tokens
    _guard_adjacent_cap_voltage_tokens(tok_list)

    # Link locally stacked multi_refdes + part_number pairs before spatial partitioning
    _link_stacked_multi_refdes(tok_list)

    if not el_list:
        return el_list, tok_list, _unassigned_net_flags(tok_list)

    radii = _large_sheet_radii(el_list, search_radius)
    comp_els, comp_toks = _partition_large_sheet(el_list, tok_list, radii)
    _annotate_local_clusters(comp_els, comp_toks, tok_list, radii)
    _solve_global_part_number_callouts(el_list, tok_list, radii)
    return el_list, tok_list, _unassigned_net_flags(tok_list)


def _el_tok_bbox_dist(el: Element, tok: AnnotatedTextToken) -> float:
    ex, ey, ew, eh = el.bbox
    tx, ty, tw, th = tok.bbox
    dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
    dy = max(0.0, ey - (ty + th), ty - (ey + eh))
    return math.hypot(dx, dy)


def _grid_nearby(grid: Dict[Tuple[int, int], List[Any]], x: float, y: float, cell: int) -> List[Any]:
    gx, gy = int(x // cell), int(y // cell)
    res: List[Any] = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            res.extend(grid.get((gx + dx, gy + dy), ()))
    return res


def _build_polcap_diode_grids(
    elements: Sequence[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
    cell: int,
) -> Tuple[
    Dict[Tuple[int, int], List[AnnotatedTextToken]],
    Dict[Tuple[int, int], List[AnnotatedTextToken]],
    Dict[Tuple[int, int], List[int]],
    Dict[Tuple[int, int], List[int]],
]:
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tok in ocr_tokens:
        if tok.score < 0.45:
            continue
        info = classify_text_token(tok.raw_text or tok.text)
        extra = info.get("extra") or {}
        key = (int(tok.cx // cell), int(tok.cy // cell))
        is_polcap_tok = (
            tok.role == "value"
            and (tok.comp_hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit"))
        ) or (tok.role == "refdes" and tok.comp_hint == "cap")
        if is_polcap_tok:
            polcap_grid[key].append(tok)
        elif tok.comp_hint in ("diode", "zener") and tok.role in ("refdes", "part_number"):
            diode_grid[key].append(tok)

    cap_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    dio_el_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, el in enumerate(elements):
        k = (int(el.cx // cell), int(el.cy // cell))
        if el.comp_type in ("cap", "polcap"):
            cap_grid[k].append(idx)
        elif el.comp_type in ("diode", "zener"):
            dio_el_grid[k].append(idx)
    return polcap_grid, diode_grid, cap_grid, dio_el_grid


def _reconcile_diode_as_polcap(
    idx: int,
    el: Element,
    elements: Sequence[Element],
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    cap_grid: Dict[Tuple[int, int], List[int]],
    cell: int,
) -> None:
    if el.polarity is not None and el.polarity.pixel_verified_diode:
        return
    near_d_toks = _grid_nearby(diode_grid, el.cx, el.cy, cell)
    if min((_el_tok_bbox_dist(el, t) for t in near_d_toks), default=1e9) <= 52.0:
        return
    near_p_toks = _grid_nearby(polcap_grid, el.cx, el.cy, cell)
    near_caps = [ci for ci in _grid_nearby(cap_grid, el.cx, el.cy, cell) if ci != idx]
    best_pol = None
    best_d = 64.0
    for t in near_p_toks:
        d = _el_tok_bbox_dist(el, t)
        if d >= best_d:
            continue
        other_cap_d = min((_el_tok_bbox_dist(elements[ci], t) for ci in near_caps), default=1e9)
        if d + 6.0 < other_cap_d:
            best_d = d
            best_pol = t
    if best_pol is not None:
        lbl = el.ensure_labels()
        if lbl.type_refined_from is None:
            lbl.type_refined_from = el.comp_type
        el.comp_type = "polcap"
        cap_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)


def _reconcile_polcap_as_diode(
    idx: int,
    el: Element,
    vis_conf: float,
    elements: Sequence[Element],
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]],
    dio_el_grid: Dict[Tuple[int, int], List[int]],
    cell: int,
) -> None:
    if el.polarity is not None and el.polarity.pixel_diode_verdict == "polcap":
        return
    near_p_toks = _grid_nearby(polcap_grid, el.cx, el.cy, cell)
    if min((_el_tok_bbox_dist(el, t) for t in near_p_toks), default=1e9) <= 48.0:
        return
    near_d_toks = _grid_nearby(diode_grid, el.cx, el.cy, cell)
    near_dios = [di for di in _grid_nearby(dio_el_grid, el.cx, el.cy, cell) if di != idx]
    best_dt = None
    best_d = 95.0 if vis_conf < 0.72 else 88.0
    for t in near_d_toks:
        if t.role != "part_number" and _el_tok_bbox_dist(el, t) >= 72.0:
            continue
        d = _el_tok_bbox_dist(el, t)
        if d >= best_d:
            continue
        other_d_d = min((_el_tok_bbox_dist(elements[di], t) for di in near_dios), default=1e9)
        if d + 6.0 < other_d_d:
            best_d = d
            best_dt = t
    if best_dt is not None:
        lbl = el.ensure_labels()
        if lbl.type_refined_from is None:
            lbl.type_refined_from = el.comp_type
        el.comp_type = "zener" if best_dt.comp_hint == "zener" else "diode"
        dio_el_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)


def reconcile_polcap_diode_spatial(
    elements: List[Element],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> None:
    """
    Spatially indexed O(N) disambiguation between compact hatched polcaps and solid
    diodes using nearby OCR tokens (e.g. electrolytic 'uF/V' vs diode '1S...'/D-RefDes).
    """
    if not elements or not ocr_tokens:
        return
    cell = 128
    polcap_grid, diode_grid, cap_grid, dio_el_grid = _build_polcap_diode_grids(elements, ocr_tokens, cell)
    for idx, el in enumerate(elements):
        vis_conf = float(el.vision_conf if el.vision_conf is not None else el.confidence)
        if vis_conf >= 0.90:
            continue
        if el.comp_type in ("diode", "zener"):
            _reconcile_diode_as_polcap(idx, el, elements, polcap_grid, diode_grid, cap_grid, cell)
        elif el.comp_type == "polcap":
            _reconcile_polcap_as_diode(idx, el, vis_conf, elements, polcap_grid, diode_grid, dio_el_grid, cell)
