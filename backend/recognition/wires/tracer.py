"""Top-level soft-cost 2-layer (H/V + Diag) pin-seeded wire connectivity tracer.

Layer 3 (top) of ``backend.recognition.wires``: orchestrates ``body_masks``,
``hv_graph``, ``analytical_cost``, ``terminal_seeding``, ``voronoi_kruskal``,
and ``net_naming`` with optional on-demand Stage-3 neural ``wire_field.onnx`` fusion.
"""

from __future__ import annotations

from collections import defaultdict
import math
import os
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken, VectorGraph

from .analytical_cost import build_analytical_wire_cost_field
from .body_masks import (
    _build_comp_owner_image,
    _build_component_body_masks,
    _fill_small_pinholes,
    _gnd_anchor_px,
    _is_valid_gnd_element,
)
from .hv_graph import _vg_border_tracks
from .net_naming import (
    _assign_deterministic_net_names,
    _attach_net_flags_and_unify_rails,
    _build_pin_touches_and_nets,
    _coalesce_net_segments,
    _emit_junctions_and_crossings,
    _extract_component_free_segments,
    _path_to_orthogonal_segments,
    _promote_border_exiting_leads,
    _promote_boundary_ports,
    _prune_unanchored_segments,
)
from .profiles import get_component_wire_profile
from .schema import (
    GraphTraceResult,
    TraceSegment,
    WireCostField,
    _IntUnionFind,
    _MaskLike,
    _Terminal,
    px_to_lat,
)
from .terminal_seeding import _seed_all_terminals
from .voronoi_kruskal import _build_two_layer_csr_graphs, _run_voronoi_kruskal_and_rescue


# ---------------------------------------------------------------------------
# Dotted-Track Resolution, Cost-Field Selection & GND Crossing Cleanup
# ---------------------------------------------------------------------------


def _extend_board_tracks_across_terminal_posts(
    r_mask: Optional[np.ndarray],
    resolved_tracks: Sequence[Tuple[str, float, float, float]],
    comp_elements: Sequence[Element],
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> Optional[np.ndarray]:
    """Extend confirmed board-boundary dotted/dash-dot tracks locally across collinear
    ``terminal_post`` elements so unmasked dashes strictly between posts never short ports.
    """
    h, w = solid_bin.shape[:2]
    ext_posts_tr = [
        el
        for el in comp_elements
        if el.comp_type == "ext_port" and str(el.extras.get("port_kind") or "") == "terminal_post"
    ]
    if not (resolved_tracks and ext_posts_tr):
        return r_mask

    align_tol = max(12.0, stroke_w * 4.0)
    hop_max = max(95.0, stroke_w * 28.0)
    band_half = max(4, int(round(stroke_w * 1.8)))
    clr_off = max(5, int(round(stroke_w * 1.9)))
    cross_pad = max(2, int(round(stroke_w * 0.9)))

    for bo, bc, ba, bb in resolved_tracks:
        s_lo, s_hi = (ba, bb) if ba <= bb else (bb, ba)
        if (s_hi - s_lo) < 120.0:
            continue
        col_posts = [
            el
            for el in ext_posts_tr
            if (abs(float(el.cy) - bc) <= align_tol if bo == "H" else abs(float(el.cx) - bc) <= align_tol)
        ]
        if not col_posts:
            continue
        p_coords = sorted(float(el.cx) if bo == "H" else float(el.cy) for el in col_posts)
        cur_lo, cur_hi = s_lo, s_hi
        changed = True
        while changed:
            changed = False
            for pc in p_coords:
                if pc < cur_lo and (cur_lo - pc) <= hop_max:
                    cur_lo = pc
                    changed = True
                elif pc > cur_hi and (pc - cur_hi) <= hop_max:
                    cur_hi = pc
                    changed = True
        if cur_lo >= s_lo and cur_hi <= s_hi:
            continue

        ic = int(round(bc))
        axis_lim = w if bo == "H" else h
        perp_lim = h if bo == "H" else w
        pa0, pa1 = max(0, ic - band_half), min(perp_lim, ic + band_half + 1)
        ea0, ea1 = max(0, ic - clr_off - 1), max(0, ic - clr_off + 1)
        eb0, eb1 = min(perp_lim, ic + clr_off), min(perp_lim, ic + clr_off + 2)
        if pa1 <= pa0:
            continue
        if r_mask is None:
            r_mask = np.zeros((h, w), dtype=np.uint8)
        ext_spans = []
        if cur_lo < s_lo:
            ext_spans.append((max(0, int(math.floor(cur_lo))), min(axis_lim, int(math.ceil(s_lo)) + 2)))
        if cur_hi > s_hi:
            ext_spans.append((max(0, int(math.floor(s_hi)) - 2), min(axis_lim, int(math.ceil(cur_hi)))))
        for ext_lo, ext_hi in ext_spans:
            if ext_hi <= ext_lo:
                continue
            if bo == "H":
                sb_a, sb_b = solid_bin[ea0:ea1, ext_lo:ext_hi], solid_bin[eb0:eb1, ext_lo:ext_hi]
                sb_band = solid_bin[pa0:pa1, ext_lo:ext_hi]
                cb_band = comp_body_mask[pa0:pa1, ext_lo:ext_hi]
                reduce_ax = 0
            else:
                sb_a, sb_b = solid_bin[ext_lo:ext_hi, ea0:ea1], solid_bin[ext_lo:ext_hi, eb0:eb1]
                sb_band = solid_bin[ext_lo:ext_hi, pa0:pa1]
                cb_band = comp_body_mask[ext_lo:ext_hi, pa0:pa1]
                reduce_ax = 1
            span_len = ext_hi - ext_lo
            ca = np.any(sb_a > 0, axis=reduce_ax) if ea1 > ea0 else np.zeros(span_len, dtype=np.bool_)
            cb = np.any(sb_b > 0, axis=reduce_ax) if eb1 > eb0 else np.zeros(span_len, dtype=np.bool_)
            keep = np.zeros(span_len, dtype=np.bool_)
            for ci in np.flatnonzero(ca | cb):
                keep[max(0, int(ci) - cross_pad) : min(span_len, int(ci) + cross_pad + 1)] = True
            keep_2d = (~keep)[np.newaxis, :] if bo == "H" else (~keep)[:, np.newaxis]
            safe = keep_2d & (cb_band == 0) & (sb_band > 0)
            if bo == "H":
                r_mask[pa0:pa1, ext_lo:ext_hi][safe] = 255
            else:
                r_mask[ext_lo:ext_hi, pa0:pa1][safe] = 255
    return r_mask


def _resolve_heuristic_dotted_mask(
    solid_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: Sequence[Element],
    comp_body_mask: np.ndarray,
    stroke_w: float,
    *,
    dotted_mask: Optional[np.ndarray],
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]],
    dotted_counts: Optional[Dict[str, int]],
    detect_dotted_fn: Optional[Callable[..., Any]],
) -> Tuple[Optional[np.ndarray], Dict[str, int]]:
    """Resolve non-neural dotted/dashed outline mask, border tracks, and counts."""
    h, w = solid_bin.shape[:2]
    vg_tracks = _vg_border_tracks(vg)
    resolved_tracks: List[Tuple[str, float, float, float]] = []

    if dotted_tracks is not None:
        r_mask: Optional[np.ndarray] = (
            dotted_mask.copy() if (dotted_mask is not None and dotted_mask.shape[:2] == (h, w)) else None
        )
        resolved_counts = dict(dotted_counts or {})
        resolved_tracks = list(dotted_tracks)
    elif detect_dotted_fn is not None:
        dd_res = detect_dotted_fn(
            solid_bin,
            stroke_w=stroke_w,
            vg=vg,
            exclude_mask=comp_body_mask,
        )
        r_mask = dd_res.mask.copy() if dd_res.mask is not None else None
        if dotted_mask is not None and dotted_mask.shape[:2] == (h, w):
            r_mask = cv2.bitwise_or(r_mask, dotted_mask) if r_mask is not None else dotted_mask.copy()
        resolved_counts = dict(dd_res.counts_by_kind or {})
        resolved_tracks = list(getattr(dd_res, "tracks", ()) or ())
    else:
        r_mask = dotted_mask.copy() if (dotted_mask is not None and dotted_mask.shape[:2] == (h, w)) else None
        resolved_counts = dict(dotted_counts or {})

    if vg_tracks and r_mask is None:
        vg_bm = np.zeros((h, w), dtype=np.uint8)
        for bo, bc, ba, bb in vg_tracks:
            if bo == "H":
                cv2.line(vg_bm, (int(round(ba)), int(round(bc))), (int(round(bb)), int(round(bc))), 255, 3)
            else:
                cv2.line(vg_bm, (int(round(bc)), int(round(ba))), (int(round(bc)), int(round(bb))), 255, 3)
        r_mask = vg_bm
        resolved_tracks.extend(vg_tracks)

    r_mask = _extend_board_tracks_across_terminal_posts(
        r_mask, resolved_tracks, comp_elements, solid_bin, comp_body_mask, stroke_w
    )
    return r_mask, resolved_counts


def _resolve_wire_cost_field(
    cost_field: Optional[WireCostField],
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    comp_elements: Sequence[Element],
    el_masks: Sequence[_MaskLike],
    comp_body_mask: np.ndarray,
    solid_bin: np.ndarray,
    stroke_w: float,
    *,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
    yolo_junctions: Optional[Sequence[Any]],
    yolo_crossings: Optional[Sequence[Any]],
    core_bar_mask: Optional[np.ndarray],
    dotted_mask: Optional[np.ndarray],
    dotted_tracks: Optional[Sequence[Tuple[str, float, float, float]]],
    dotted_counts: Optional[Dict[str, int]],
    detect_dotted_fn: Optional[Callable[..., Any]],
) -> Tuple[WireCostField, Dict[str, int]]:
    """Build or return the active ``WireCostField`` (Stage-3 neural auto-select + Stage-1 fallback)."""
    resolved_dotted_counts: Dict[str, int] = dict(dotted_counts or {})
    if cost_field is not None:
        return cost_field, resolved_dotted_counts

    h, w = no_text_bin.shape[:2]
    resolved_dotted_mask: Optional[np.ndarray] = None
    heuristic_dotted_resolved = False
    cf: Optional[WireCostField] = None
    wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()

    if wf_mode not in ("off", "0", "false", "none") and (bgr is not None or gray is not None):
        try:
            # Intentional on-demand ML hook: keeps `backend.recognition.wires` cycle-free
            # (wire_field imports analytical_cost) and avoids eagerly loading ONNX/vision_model.
            from backend.vision_model.wire_field import (
                build_neural_wire_cost_field,
                is_neural_outlines_enabled,
                is_wire_field_available,
            )

            if is_wire_field_available():
                if not is_neural_outlines_enabled():
                    resolved_dotted_mask, resolved_dotted_counts = _resolve_heuristic_dotted_mask(
                        solid_bin, vg, comp_elements, comp_body_mask, stroke_w,
                        dotted_mask=dotted_mask, dotted_tracks=dotted_tracks,
                        dotted_counts=dotted_counts, detect_dotted_fn=detect_dotted_fn,
                    )
                    heuristic_dotted_resolved = True
                bgr_in = (
                    bgr
                    if (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
                    else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)  # type: ignore[arg-type]
                )
                cf = build_neural_wire_cost_field(
                    bgr=bgr_in, gray=gray, no_text_bin=no_text_bin, elements=comp_elements, el_masks=el_masks,
                    stroke_w=stroke_w, comp_body_mask=comp_body_mask, ocr_tokens=ocr_tokens,
                    yolo_junctions=yolo_junctions, yolo_crossings=yolo_crossings,
                    core_bar_mask=core_bar_mask, dotted_mask=resolved_dotted_mask,
                )
        except Exception:
            if wf_mode in ("on", "1", "true", "force"):
                raise
            cf = None

    if cf is None:
        if not heuristic_dotted_resolved:
            resolved_dotted_mask, resolved_dotted_counts = _resolve_heuristic_dotted_mask(
                solid_bin, vg, comp_elements, comp_body_mask, stroke_w,
                dotted_mask=dotted_mask, dotted_tracks=dotted_tracks,
                dotted_counts=dotted_counts, detect_dotted_fn=detect_dotted_fn,
            )
        cf = build_analytical_wire_cost_field(
            no_text_bin, stroke_w=stroke_w, comp_elements=comp_elements, comp_body_mask=comp_body_mask,
            gray=gray, bgr=bgr, ocr_tokens=ocr_tokens, yolo_junctions=yolo_junctions,
            yolo_crossings=yolo_crossings, core_bar_mask=core_bar_mask,
            dotted_mask=resolved_dotted_mask, solid_bin=solid_bin,
        )
    return cf, resolved_dotted_counts


def _clear_spurious_gnd_crossings(
    cf: WireCostField,
    valid_gnds: Sequence[Element],
    stroke_w: float,
) -> None:
    """Clear spurious ``bare_img`` crossings stamped right on a valid GND symbol anchor."""
    if not (valid_gnds and cf.crossing_priors):
        return
    gnd_r = max(5.5, stroke_w * 2.0)
    gnd_pts = [_gnd_anchor_px(g) for g in valid_gnds]
    lh_cf, lw_cf = cf.shape
    st_cf = cf.stride
    new_cz = []
    new_cp = []
    removed_gnd_cross = False

    for idx_c, (cx_p, cy_p, src_p) in enumerate(cf.crossing_priors):
        cz_item = cf.crossing_zones[idx_c] if idx_c < len(cf.crossing_zones) else None
        if src_p == "bare_img" and any(math.hypot(cx_p - gx, cy_p - gy) <= gnd_r for gx, gy in gnd_pts):
            removed_gnd_cross = True
            rx_z = cz_item[2] if cz_item is not None else max(4, st_cf + 2)
            ry_z = cz_item[3] if cz_item is not None else max(4, st_cf + 2)
            r0, c0 = px_to_lat(int(round(cx_p)) - rx_z, int(round(cy_p)) - ry_z, st_cf, lh_cf, lw_cf)
            r1, c1 = px_to_lat(int(round(cx_p)) + rx_z, int(round(cy_p)) + ry_z, st_cf, lh_cf, lw_cf)
            cf.p_cross[r0 : r1 + 1, c0 : c1 + 1] = 0.0
            continue
        new_cp.append((cx_p, cy_p, src_p))
        if cz_item is not None:
            new_cz.append(cz_item)

    if removed_gnd_cross:
        cf.crossing_priors[:] = new_cp
        cf.crossing_zones[:] = new_cz


# ---------------------------------------------------------------------------
# Post-Trace Segment Assembly, Anchor Roots & Boundary Promotion Helpers
# ---------------------------------------------------------------------------


def _build_component_free_trace_result(
    solid_bin: np.ndarray,
    cf: WireCostField,
    two_pin_is_horiz: Dict[int, bool],
    stroke_w: float,
    resolved_dotted_counts: Dict[str, int],
    prune_unanchored_segments: bool,
) -> GraphTraceResult:
    """Fast-path result when an image has zero components, grounds, and net flags."""
    h, w = solid_bin.shape[:2]
    if not prune_unanchored_segments:
        blk_px = cf.blocked_px if cf.blocked_px is not None else np.zeros((h, w), dtype=np.bool_)
        cf_segs = _extract_component_free_segments(solid_bin, blk_px, stroke_w)
        t_juncs, t_cross = _emit_junctions_and_crossings(cf_segs, cf, stroke_w)
        return GraphTraceResult(
            traced_segments=cf_segs,
            traced_junctions=t_juncs,
            traced_crossings=t_cross,
            valid_gnd_elements=[],
            comp_elements=[],
            crossing_zones=list(cf.crossing_zones),
            two_pin_is_horiz=two_pin_is_horiz,
            repair_stats={"component_free": 1},
            dotted_counts=resolved_dotted_counts,
        )
    return GraphTraceResult(
        crossing_zones=list(cf.crossing_zones),
        two_pin_is_horiz=two_pin_is_horiz,
        dotted_counts=resolved_dotted_counts,
    )


def _coalesce_accepted_paths(
    accepted_paths: Sequence[Tuple[int, int, List[Tuple[int, int, int]]]],
    uf: _IntUnionFind,
    cf: WireCostField,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> Tuple[List[TraceSegment], Dict[int, int]]:
    """Simplify accepted lattice paths into coalesced orthogonal ``TraceSegment``s."""
    net_raw_segs: Dict[int, List[Tuple[str, float, float, float, float]]] = defaultdict(list)
    for ta_id, _, rcl_p in accepted_paths:
        r_net = uf.find(ta_id)
        segs_p = _path_to_orthogonal_segments(rcl_p, cf, comp_body_mask, stroke_w)
        if segs_p:
            net_raw_segs[r_net].extend(segs_p)
    return _coalesce_net_segments(net_raw_segs, comp_body_mask, stroke_w)


def _resolve_active_roots_and_promote_ports(
    *,
    comp_elements: Sequence[Element],
    el_masks: Sequence[_MaskLike],
    valid_gnds: Sequence[Element],
    terminals: Sequence[_Terminal],
    flags_list: Sequence[Dict[str, Any]],
    trace_segs: List[TraceSegment],
    seg_to_root: Dict[int, int],
    flag_to_root: Dict[int, int],
    uf: _IntUnionFind,
    gnd_node_id: int,
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    blocked_px: Optional[np.ndarray],
    stroke_w: float,
    promote_boundary_ports: bool,
    seam_margins_px: Optional[Tuple[int, int, int, int]],
) -> Tuple[Set[int], Set[int], List[Dict[str, Any]]]:
    """Identify component-anchored net roots and promote border-exiting wires to boundary ports."""
    h, w = solid_bin.shape[:2]
    has_non_port_comps = any(not get_component_wire_profile(el.comp_type).is_ext_port for el in comp_elements)

    def _is_anchor_comp(c_idx: int) -> bool:
        if not has_non_port_comps:
            return True
        if c_idx < 0 or c_idx >= len(comp_elements):
            return False
        el = comp_elements[c_idx]
        if not get_component_wire_profile(el.comp_type).is_ext_port:
            return True
        return str(el.extras.get("port_kind") or "") in ("terminal_post", "square_pad")

    root_terms: Dict[int, List[_Terminal]] = defaultdict(list)
    for t in terminals:
        root_terms[uf.find(t.tid)].append(t)

    flag_roots_set = {uf.find(r) for r in flag_to_root.values()}
    gnd_root = uf.find(gnd_node_id)
    active_term_ids: Set[int] = {
        t.tid
        for t in terminals
        if (len(root_terms[uf.find(t.tid)]) >= 2 or uf.find(t.tid) == gnd_root or uf.find(t.tid) in flag_roots_set)
    }
    comp_roots: Set[int] = {
        uf.find(t.tid)
        for t in terminals
        if t.tid in active_term_ids and t.kind in ("pin", "ext_port") and _is_anchor_comp(t.comp_idx)
    }

    promoted_boundary_flags = (
        _promote_boundary_ports(
            trace_segs=trace_segs,
            seg_to_root=seg_to_root,
            terminals=terminals,
            flags_list=flags_list,
            valid_gnds=valid_gnds,
            comp_roots=comp_roots,
            uf=uf,
            flag_to_root=flag_to_root,
            w=w,
            h=h,
            seam_margins_px=seam_margins_px,
        )
        if (promote_boundary_ports and comp_elements and comp_roots)
        else []
    )
    if promote_boundary_ports and comp_elements:
        _promote_border_exiting_leads(
            comp_elements=comp_elements,
            terminals=terminals,
            active_term_ids=active_term_ids,
            trace_segs=trace_segs,
            seg_to_root=seg_to_root,
            flags_list=flags_list,
            promoted_boundary_flags=promoted_boundary_flags,
            valid_gnds=valid_gnds,
            flag_to_root=flag_to_root,
            comp_roots=comp_roots,
            uf=uf,
            solid_bin=solid_bin,
            comp_body_mask=comp_body_mask,
            el_masks=el_masks,
            blocked_px=blocked_px,
            stroke_w=stroke_w,
            seam_margins_px=seam_margins_px,
        )
    return active_term_ids, comp_roots, promoted_boundary_flags


def _finalize_trace_result(
    *,
    h: int,
    w: int,
    comp_elements: List[Element],
    valid_gnds: List[Element],
    terminals: Sequence[_Terminal],
    active_term_ids: Set[int],
    comp_roots: Set[int],
    trace_segs: List[TraceSegment],
    seg_to_root: Dict[int, int],
    flag_to_root: Dict[int, int],
    flags_list: Sequence[Dict[str, Any]],
    promoted_boundary_flags: List[Dict[str, Any]],
    uf: _IntUnionFind,
    gnd_node_id: int,
    cf: WireCostField,
    stroke_w: float,
    two_pin_is_horiz: Dict[int, bool],
    repair_stats: Dict[str, int],
    resolved_dotted_counts: Dict[str, int],
    prune_unanchored_segments: bool,
    seam_margins_px: Optional[Tuple[int, int, int, int]],
) -> GraphTraceResult:
    """Assign deterministic net names, prune unanchored segments, and assemble ``GraphTraceResult``."""
    all_flags_list = list(flags_list) + promoted_boundary_flags
    root_to_name = _assign_deterministic_net_names(
        all_flags_list, flag_to_root, trace_segs, seg_to_root, terminals, active_term_ids, uf, gnd_node_id
    )
    if prune_unanchored_segments and comp_elements and trace_segs:
        trace_segs = _prune_unanchored_segments(trace_segs, comp_roots, root_to_name, uf, h, w, seam_margins_px)

    traced_junctions, traced_crossings = _emit_junctions_and_crossings(trace_segs, cf, stroke_w)
    comp_touches, net_to_comp_indices, element_pin_nets = _build_pin_touches_and_nets(
        comp_elements, terminals, active_term_ids, root_to_name, uf, cf, stroke_w
    )
    flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(r)] for nf_idx, r in flag_to_root.items() if uf.find(r) in root_to_name
    }
    return GraphTraceResult(
        element_pin_nets=element_pin_nets, comp_touches=comp_touches, traced_segments=trace_segs,
        traced_junctions=traced_junctions, traced_crossings=traced_crossings, valid_gnd_elements=valid_gnds,
        comp_elements=comp_elements, flag_to_net=flag_to_net, crossing_zones=list(cf.crossing_zones),
        net_to_comp_indices=net_to_comp_indices, two_pin_is_horiz=two_pin_is_horiz,
        repair_stats=repair_stats, dotted_counts=resolved_dotted_counts,
        promoted_boundary_flags=promoted_boundary_flags,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def trace_pin_connectivity(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    elements: List[Element],
    *,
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
    detect_dotted_fn: Optional[Callable[..., Any]] = None,
) -> GraphTraceResult:
    """Soft-Cost 2-Layer (H/V + Diag) Pin-Seeded Graph Tracer."""
    h, w = no_text_bin.shape[:2]
    stroke_w = max(1.0, float(getattr(vg, "avg_stroke_width", 1.8) or 1.8))

    solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    comp_elements = [el for el in elements if not get_component_wire_profile(el.comp_type).is_ground]
    raw_gnds = [el for el in elements if get_component_wire_profile(el.comp_type).is_ground]
    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_bin, comp_elements)]
    comp_body_mask, el_masks, two_pin_is_horiz = _build_component_body_masks(
        h, w, comp_elements, valid_gnds, vg, solid_bin, stroke_w
    )
    comp_owner = _build_comp_owner_image(h, w, el_masks)

    cf, resolved_dotted_counts = _resolve_wire_cost_field(
        cost_field, no_text_bin, vg, comp_elements, el_masks, comp_body_mask, solid_bin, stroke_w,
        gray=gray, bgr=bgr, ocr_tokens=ocr_tokens, yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings, core_bar_mask=core_bar_mask, dotted_mask=dotted_mask,
        dotted_tracks=dotted_tracks, dotted_counts=dotted_counts, detect_dotted_fn=detect_dotted_fn,
    )
    _clear_spurious_gnd_crossings(cf, valid_gnds, stroke_w)

    flags_list = list(net_flags or [])
    if not comp_elements and not valid_gnds and not flags_list:
        return _build_component_free_trace_result(
            solid_bin, cf, two_pin_is_horiz, stroke_w, resolved_dotted_counts, prune_unanchored_segments
        )

    terminals, direct_bridges = _seed_all_terminals(
        comp_elements=comp_elements, el_masks=el_masks, two_pin_is_horiz=two_pin_is_horiz,
        valid_gnds=valid_gnds, net_flags=flags_list, cf=cf, comp_owner=comp_owner,
        stroke_w=stroke_w, promote_boundary_ports=promote_boundary_ports, seam_margins_px=seam_margins_px,
    )
    lg = _build_two_layer_csr_graphs(cf, terminals)
    uf, accepted_paths, repair_stats = _run_voronoi_kruskal_and_rescue(
        terminals=terminals, direct_bridges=direct_bridges, lg=lg, cf=cf, comp_owner=comp_owner,
        stroke_w=stroke_w, two_pin_comp_ids=set(two_pin_is_horiz.keys()), comp_elements=comp_elements,
    )

    gnd_node_id = len(terminals) + 100000
    uf.add(gnd_node_id)
    for t in terminals:
        if t.kind == "gnd":
            uf.union(gnd_node_id, t.tid)

    trace_segs, seg_to_root = _coalesce_accepted_paths(accepted_paths, uf, cf, comp_body_mask, stroke_w)
    flag_to_root = _attach_net_flags_and_unify_rails(
        terminals, flags_list, trace_segs, seg_to_root, uf, gnd_node_id
    )
    active_term_ids, comp_roots, promoted_boundary_flags = _resolve_active_roots_and_promote_ports(
        comp_elements=comp_elements, el_masks=el_masks, valid_gnds=valid_gnds, terminals=terminals,
        flags_list=flags_list, trace_segs=trace_segs, seg_to_root=seg_to_root, flag_to_root=flag_to_root,
        uf=uf, gnd_node_id=gnd_node_id, solid_bin=solid_bin, comp_body_mask=comp_body_mask,
        blocked_px=cf.blocked_px, stroke_w=stroke_w, promote_boundary_ports=promote_boundary_ports,
        seam_margins_px=seam_margins_px,
    )
    return _finalize_trace_result(
        h=h, w=w, comp_elements=comp_elements, valid_gnds=valid_gnds, terminals=terminals,
        active_term_ids=active_term_ids, comp_roots=comp_roots, trace_segs=trace_segs,
        seg_to_root=seg_to_root, flag_to_root=flag_to_root, flags_list=flags_list,
        promoted_boundary_flags=promoted_boundary_flags, uf=uf, gnd_node_id=gnd_node_id,
        cf=cf, stroke_w=stroke_w, two_pin_is_horiz=two_pin_is_horiz, repair_stats=repair_stats,
        resolved_dotted_counts=resolved_dotted_counts, prune_unanchored_segments=prune_unanchored_segments,
        seam_margins_px=seam_margins_px,
    )


__all__ = [
    "trace_pin_connectivity",
]
