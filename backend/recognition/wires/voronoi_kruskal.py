"""Stage 5 sparse 2-layer CSR graph builder, Voronoi-Kruskal MST solver, and pin rescue.

Builds the ``(H, V)`` plus local-diagonal CSR lattice graphs over ``wire_lattice``, runs
two-pass Voronoi Dijkstra with path-verified Kruskal unions, bridges pixel-connected
component-body pinches (Pass 2b), and rescues degree-0 pins (Passes 3 and 3b). Layer 2 of
``backend.recognition.wires``: depends strictly on ``schema``, ``profiles``, and ``path_verifier``.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .path_verifier import _verify_candidate_path
from .profiles import get_element_wire_profile
from .schema import (
    WireCostField,
    _DIR_VECS,
    _DirectBridge,
    _IntUnionFind,
    _LatticeGraph,
    _OPPOSITE_SIDE,
    _SolveState,
    _Terminal,
    _TraceEnv,
    px_to_lat,
)


# ---------------------------------------------------------------------------
# Sparse 2-Layer (H, V) + Local Diagonal CSR Graph Builder
# ---------------------------------------------------------------------------


def _collect_hv_edges(
    cell_id: np.ndarray,
    n_cells: int,
    cf: WireCostField,
    u_parts: List[np.ndarray],
    v_parts: List[np.ndarray],
    w_parts: List[np.ndarray],
    ink_parts: List[np.ndarray],
) -> None:
    """Append horizontal (H-layer) and vertical (V-layer) grid edges with seam-cost floors.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``cell_id`` (``np.ndarray`` ``(lh, lw)`` int32 active IDs in ``wire_lattice``),
        ``n_cells`` (``int``), ``cf`` (``WireCostField``), ``u_parts``/``v_parts``/``w_parts``/``ink_parts``
        (mutable lists of edge-array chunks).
    Outputs: ``None``; appends H-layer (``0..n_cells-1``) and V-layer (``n_cells..2*n_cells-1``)
        edges with weight ``< 100.0`` and pure-ink flags into the four accumulator lists.
    """
    lh, lw = cf.shape

    if lw >= 2:
        u_h = cell_id[:, :-1]
        v_h = cell_id[:, 1:]
        m_h = (u_h >= 0) & (v_h >= 0)
        if np.any(m_h):
            w_h = 0.5 * (cf.cost_h[:, :-1][m_h] + cf.cost_h[:, 1:][m_h])
            if cf.seam_h_cost is not None and cf.seam_h_cost.shape == (lh, lw - 1):
                w_h = np.maximum(w_h, cf.seam_h_cost[m_h])
            valid_w = w_h < 100.0
            if np.any(valid_w):
                uu = u_h[m_h][valid_w]
                vv = v_h[m_h][valid_w]
                ww = w_h[valid_w].astype(np.float32)
                s_l = cf.ink_support[:, :-1][m_h][valid_w]
                s_r = cf.ink_support[:, 1:][m_h][valid_w]
                is_ink = (s_l >= 0.70) & (s_r >= 0.70) & (ww <= 3.5)
                u_parts.append(uu)
                v_parts.append(vv)
                w_parts.append(ww)
                ink_parts.append(is_ink)

    if lh >= 2:
        u_v = cell_id[:-1, :]
        v_v = cell_id[1:, :]
        m_v = (u_v >= 0) & (v_v >= 0)
        if np.any(m_v):
            w_v = 0.5 * (cf.cost_v[:-1, :][m_v] + cf.cost_v[1:, :][m_v])
            if cf.seam_v_cost is not None and cf.seam_v_cost.shape == (lh - 1, lw):
                w_v = np.maximum(w_v, cf.seam_v_cost[m_v])
            valid_w = w_v < 100.0
            if np.any(valid_w):
                uu = u_v[m_v][valid_w] + n_cells
                vv = v_v[m_v][valid_w] + n_cells
                ww = w_v[valid_w].astype(np.float32)
                s_t = cf.ink_support[:-1, :][m_v][valid_w]
                s_b = cf.ink_support[1:, :][m_v][valid_w]
                is_ink = (s_t >= 0.70) & (s_b >= 0.70) & (ww <= 3.5)
                u_parts.append(uu)
                v_parts.append(vv)
                w_parts.append(ww)
                ink_parts.append(is_ink)


def _collect_layer_switch_edges(
    cell_r: np.ndarray,
    cell_c: np.ndarray,
    n_cells: int,
    no_switch_lat: np.ndarray,
    cf: WireCostField,
    u_parts: List[np.ndarray],
    v_parts: List[np.ndarray],
    w_parts: List[np.ndarray],
    ink_parts: List[np.ndarray],
) -> None:
    """Append ``(H <-> V)`` layer-switch edges at active cells outside bare crossing zones.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``cell_r``/``cell_c`` (``np.ndarray`` ``(n_cells,)`` coords in ``wire_lattice``),
        ``n_cells`` (``int``), ``no_switch_lat`` (``np.ndarray`` ``(lh, lw)`` bool), ``cf``
        (``WireCostField``), ``u_parts``/``v_parts``/``w_parts``/``ink_parts`` (edge accumulators).
    Outputs: ``None``; appends ``(i, i + n_cells)`` edges weighted at ``0.5`` (junction),
        ``3.0`` (standard bend), or ``14.0`` (low ink support) into the accumulator lists.
    """
    sw_ok = ~no_switch_lat[cell_r, cell_c]
    if not np.any(sw_ok):
        return
    sw_ids = np.nonzero(sw_ok)[0].astype(np.int32)
    sr = cell_r[sw_ids]
    sc = cell_c[sw_ids]
    pj = cf.p_junc[sr, sc]
    sup = cf.ink_support[sr, sc]
    in_txt = cf.text_mask_lat[sr, sc]

    c_sw = np.full(sw_ids.size, 3.0, dtype=np.float32)
    c_sw[in_txt & (sup < 0.45)] = 14.0
    c_sw[(~in_txt) & (sup < 0.60)] = 14.0
    c_sw[pj > 0.5] = 0.5

    u_parts.append(sw_ids)
    v_parts.append(sw_ids + n_cells)
    w_parts.append(c_sw)
    ink_parts.append(sup >= 0.70)


def _collect_diagonal_edges(
    cell_id: np.ndarray,
    n_cells: int,
    no_switch_lat: np.ndarray,
    cf: WireCostField,
    u_parts: List[np.ndarray],
    v_parts: List[np.ndarray],
    w_parts: List[np.ndarray],
    ink_parts: List[np.ndarray],
) -> None:
    """Append pixel-verified 45-degree diagonal edges on both H and V layers near diagonal rims.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``cell_id`` (``np.ndarray`` ``(lh, lw)`` int32 in ``wire_lattice``), ``n_cells``
        (``int``), ``no_switch_lat`` (``np.ndarray`` ``(lh, lw)`` bool), ``cf`` (``WireCostField``),
        ``u_parts``/``v_parts``/``w_parts``/``ink_parts`` (edge accumulator lists).
    Outputs: ``None``; appends verified diagonal edges (``cost_d < 4.0``, outside crossings and
        text masks, with ``ink_px >= 0.70`` at cell corners when available) for both layers.
    """
    lh, lw = cf.shape
    if lh < 2 or lw < 2:
        return
    h_img, w_img = cf.origin_hw
    st_px = cf.stride
    ink_px_ref = cf.ink_px

    for is_down_right, (r0_sl, c0_sl, r1_sl, c1_sl) in (
        (True, (slice(None, -1), slice(None, -1), slice(1, None), slice(1, None))),
        (False, (slice(None, -1), slice(1, None), slice(1, None), slice(None, -1))),
    ):
        ud = cell_id[r0_sl, c0_sl]
        vd = cell_id[r1_sl, c1_sl]
        cd0 = cf.cost_d[r0_sl, c0_sl]
        cd1 = cf.cost_d[r1_sl, c1_sl]
        ns0 = no_switch_lat[r0_sl, c0_sl]
        ns1 = no_switch_lat[r1_sl, c1_sl]
        tx0 = cf.text_mask_lat[r0_sl, c0_sl]
        tx1 = cf.text_mask_lat[r1_sl, c1_sl]
        md = (ud >= 0) & (vd >= 0) & (cd0 < 4.0) & (cd1 < 4.0) & (~ns0) & (~ns1) & (~tx0) & (~tx1)
        if not np.any(md):
            continue
        if ink_px_ref is not None:
            if h_img < 2 or w_img < 2:
                continue
            rs_m, cs_m = np.nonzero(md)
            y_bnd = np.minimum(h_img - 1, (rs_m + 1) * st_px)
            x_bnd = np.minimum(w_img - 1, (cs_m + 1) * st_px)
            valid_bnd = (y_bnd > 0) & (x_bnd > 0)
            yb_prev = np.maximum(0, y_bnd - 1)
            xb_prev = np.maximum(0, x_bnd - 1)
            if is_down_right:
                keep_m = (
                    valid_bnd
                    & (ink_px_ref[yb_prev, xb_prev].astype(np.float64) >= 0.70)
                    & (ink_px_ref[y_bnd, x_bnd].astype(np.float64) >= 0.70)
                )
            else:
                keep_m = (
                    valid_bnd
                    & (ink_px_ref[yb_prev, x_bnd].astype(np.float64) >= 0.70)
                    & (ink_px_ref[y_bnd, xb_prev].astype(np.float64) >= 0.70)
                )
            if not np.any(keep_m):
                continue
            rk, ck = rs_m[keep_m], cs_m[keep_m]
            uu = ud[rk, ck]
            vv = vd[rk, ck]
            ww = (1.4142135 * 0.5 * (cd0[rk, ck] + cd1[rk, ck]) + 0.5).astype(np.float32)
            s0 = cf.ink_support[r0_sl, c0_sl][rk, ck]
            s1 = cf.ink_support[r1_sl, c1_sl][rk, ck]
        else:
            uu = ud[md]
            vv = vd[md]
            ww = (1.4142135 * 0.5 * (cd0[md] + cd1[md]) + 0.5).astype(np.float32)
            s0 = cf.ink_support[r0_sl, c0_sl][md]
            s1 = cf.ink_support[r1_sl, c1_sl][md]
        is_ink = (s0 >= 0.70) & (s1 >= 0.70)
        u_parts.extend([uu, uu + n_cells])
        v_parts.extend([vv, vv + n_cells])
        w_parts.extend([ww, ww])
        ink_parts.extend([is_ink, is_ink])


def _build_two_layer_csr_graphs(
    cf: WireCostField,
    terminals: Sequence[_Terminal],
) -> _LatticeGraph:
    """Build sparse 2-layer ``(H, V)`` plus local-diagonal CSR graphs (``g_ink`` and ``g_full``).

    Nodes ``0..N-1`` represent the H-layer and ``N..2N-1`` represent the V-layer; layer-switch
    edges are omitted inside ``cf.no_switch_lat`` so bare 4-way crossings cannot short.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``cf`` (``WireCostField`` in ``wire_lattice``), ``terminals`` (``Sequence[_Terminal]``
        whose valid ``seed_cells`` are force-activated).
    Outputs: ``_LatticeGraph`` containing ``cell_id``, ``cell_r``, ``cell_c``, symmetric CSR
        matrices ``g_ink`` and ``g_full`` of shape ``(2*n_cells, 2*n_cells)``, and ``no_switch_lat``.
    """
    lh, lw = cf.shape
    blocked_lat = cf.blocked_lat if cf.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
    min_cost = np.minimum(np.minimum(cf.cost_h, cf.cost_v), cf.cost_d)
    active = (~cf.comp_body_lat) & (~blocked_lat) & (min_cost < 50.0)

    for t in terminals:
        for r, c in t.seed_cells:
            if 0 <= r < lh and 0 <= c < lw and not cf.comp_body_lat[r, c] and not blocked_lat[r, c]:
                active[r, c] = True

    ys, xs = np.nonzero(active)
    n_cells = int(ys.size)
    cell_id = np.full((lh, lw), -1, dtype=np.int32)
    if n_cells == 0:
        empty = csr_matrix((0, 0), dtype=np.float32)
        return _LatticeGraph(
            0, cell_id, ys.astype(np.int32), xs.astype(np.int32), empty, empty, np.zeros((lh, lw), dtype=np.bool_)
        )

    cell_id[ys, xs] = np.arange(n_cells, dtype=np.int32)
    cell_r = ys.astype(np.int32)
    cell_c = xs.astype(np.int32)
    no_switch_lat = cf.no_switch_lat

    u_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    w_parts: List[np.ndarray] = []
    ink_parts: List[np.ndarray] = []

    _collect_hv_edges(cell_id, n_cells, cf, u_parts, v_parts, w_parts, ink_parts)
    _collect_layer_switch_edges(cell_r, cell_c, n_cells, no_switch_lat, cf, u_parts, v_parts, w_parts, ink_parts)
    _collect_diagonal_edges(cell_id, n_cells, no_switch_lat, cf, u_parts, v_parts, w_parts, ink_parts)

    n_nodes = 2 * n_cells
    if not u_parts:
        empty = csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        return _LatticeGraph(n_cells, cell_id, cell_r, cell_c, empty, empty, no_switch_lat)

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    w_all = np.concatenate(w_parts)
    ink_all = np.concatenate(ink_parts)

    src_f = np.concatenate([u_all, v_all])
    dst_f = np.concatenate([v_all, u_all])
    dat_f = np.concatenate([w_all, w_all])
    g_full = csr_matrix((dat_f, (src_f, dst_f)), shape=(n_nodes, n_nodes), dtype=np.float32)

    if np.any(ink_all):
        ui = u_all[ink_all]
        vi = v_all[ink_all]
        wi = w_all[ink_all]
        src_i = np.concatenate([ui, vi])
        dst_i = np.concatenate([vi, ui])
        dat_i = np.concatenate([wi, wi])
        g_ink = csr_matrix((dat_i, (src_i, dst_i)), shape=(n_nodes, n_nodes), dtype=np.float32)
    else:
        g_ink = csr_matrix((n_nodes, n_nodes), dtype=np.float32)

    return _LatticeGraph(n_cells, cell_id, cell_r, cell_c, g_ink, g_full, no_switch_lat)


# ---------------------------------------------------------------------------
# Voronoi Boundary Extraction & Unified Predecessor Walker
# ---------------------------------------------------------------------------


def _extract_voronoi_boundary_edges(
    g: csr_matrix,
    dist: np.ndarray,
    owner: np.ndarray,
) -> List[Tuple[float, int, int, int, int]]:
    """Extract undirected cross-owner Voronoi boundary edges sorted by ascending total path cost.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``g`` (``csr_matrix`` ``(2*n_cells, 2*n_cells)``), ``dist`` (``np.ndarray``
        ``(2*n_cells,)`` Dijkstra distances), ``owner`` (``np.ndarray`` ``(2*n_cells,)`` int32
        Voronoi owner IDs, ``-1`` if unreached).
    Outputs: Cost-sorted ``List[Tuple[float, int, int, int, int]]`` of
        ``(total_cost, u, v, owner_u, owner_v)`` finite-cost bridge candidates.
    """
    n_nodes = g.shape[0]
    if n_nodes == 0 or g.nnz == 0:
        return []
    row_counts = np.diff(g.indptr)
    rows = np.repeat(np.arange(n_nodes, dtype=np.int32), row_counts)
    cols = g.indices
    weights = g.data

    mask = rows < cols
    if not np.any(mask):
        return []
    u = rows[mask]
    v = cols[mask]
    w = weights[mask]

    ou = owner[u]
    ov = owner[v]
    cross = (ou >= 0) & (ov >= 0) & (ou != ov)
    if not np.any(cross):
        return []

    u = u[cross]
    v = v[cross]
    w = w[cross]
    ou = ou[cross]
    ov = ov[cross]
    tot = dist[u] + w + dist[v]
    finite = np.isfinite(tot)
    if not np.any(finite):
        return []

    u = u[finite]
    v = v[finite]
    ou = ou[finite]
    ov = ov[finite]
    tot = tot[finite]

    order = np.argsort(tot)
    return [(float(tot[k]), int(u[k]), int(v[k]), int(ou[k]), int(ov[k])) for k in order]


def _walk_predecessors(
    start: int,
    pred: np.ndarray,
    *,
    max_hops: int = 20000,
    fail_on_limit: bool = True,
) -> Optional[List[int]]:
    """Follow a Dijkstra predecessor array backwards from a node to its seed with cycle and hop guards.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``start`` (``int`` 2-layer graph node ID), ``pred`` (``np.ndarray`` int predecessor
        array), ``max_hops`` (``int`` step cap), ``fail_on_limit`` (``bool``).
    Outputs: Node chain ``[start, ..., seed]`` (``List[int]``), or ``None`` if ``max_hops`` is
        exceeded while ``fail_on_limit`` is ``True``.
    """
    chain: List[int] = []
    seen: Set[int] = set()
    cur = start
    steps = 0
    while cur >= 0:
        chain.append(cur)
        seen.add(cur)
        nxt = int(pred[cur])
        if nxt < 0 or nxt == cur or nxt in seen:
            break
        cur = nxt
        steps += 1
        if steps > max_hops:
            return None if fail_on_limit else chain
    return chain


def _reconstruct_node_path(
    u: int,
    v: int,
    pred: np.ndarray,
    max_hops: int = 20000,
) -> Optional[List[int]]:
    """Reconstruct the full 2-layer graph node path linking two Voronoi boundary endpoints to their seeds.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``u``/``v`` (``int`` boundary edge node IDs), ``pred`` (``np.ndarray`` Dijkstra
        predecessor array), ``max_hops`` (``int`` per-side hop cap).
    Outputs: Ordered ``List[int]`` ``[seed(u), ..., u, v, ..., seed(v)]``, or ``None`` if either
        predecessor walk exceeds ``max_hops``.
    """
    left = _walk_predecessors(u, pred, max_hops=max_hops, fail_on_limit=True)
    if left is None:
        return None
    right = _walk_predecessors(v, pred, max_hops=max_hops, fail_on_limit=True)
    if right is None:
        return None
    left.reverse()
    return left + right


def _nodes_to_rcl(nodes: Sequence[int], lg: _LatticeGraph) -> List[Tuple[int, int, int]]:
    """Convert flat 2-layer CSR graph node IDs into ``(r, c, layer)`` lattice tuples.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``nodes`` (``Sequence[int]`` graph node IDs in ``0..2*n_cells-1``), ``lg`` (``_LatticeGraph``).
    Outputs: ``List[Tuple[int, int, int]]`` of ``(r, c, layer)`` coords in ``wire_lattice``
        (``layer=0`` for H, ``1`` for V).
    """
    n = lg.n_cells
    cr = lg.cell_r
    cc = lg.cell_c
    out: List[Tuple[int, int, int]] = []
    for nid in nodes:
        if nid < n:
            out.append((int(cr[nid]), int(cc[nid]), 0))
        else:
            cid = nid - n
            out.append((int(cr[cid]), int(cc[cid]), 1))
    return out


# ---------------------------------------------------------------------------
# Pass Helpers (Direct Bridges, Unified Pass 1/2, Pass 2b, Pass 3, Pass 3b)
# ---------------------------------------------------------------------------


def _term_graph_nodes(t: _Terminal, lg: _LatticeGraph) -> List[int]:
    """Map a terminal's active lattice seed cells to 2-layer graph node IDs respecting ``seed_layer``.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``t`` (``_Terminal`` with ``seed_cells`` in ``wire_lattice`` and optional ``seed_layer``),
        ``lg`` (``_LatticeGraph``).
    Outputs: ``List[int]`` of active graph node IDs (H layer, V layer, or both if ``seed_layer is None``).
    """
    out_n: List[int] = []
    n_cells = lg.n_cells
    for r, c in t.seed_cells:
        cid = int(lg.cell_id[r, c])
        if cid < 0:
            continue
        if t.seed_layer is None:
            out_n.append(cid)
            out_n.append(cid + n_cells)
        elif t.seed_layer == 0:
            out_n.append(cid)
        else:
            out_n.append(cid + n_cells)
    return out_n


def _pair_allowed(ta: _Terminal, tb: _Terminal, dup_pin_r: float) -> bool:
    """Check whether two terminals may be united without merging duplicate seeds of the same pin.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``ta``/``tb`` (``_Terminal`` records in ``work_px``), ``dup_pin_r`` (``float`` px).
    Outputs: ``False`` when both terminals share a component within ``dup_pin_r`` without
        distinct ``port_name`` values; otherwise ``True``.
    """
    if ta.comp_idx >= 0 and ta.comp_idx == tb.comp_idx:
        if math.hypot(ta.x - tb.x, ta.y - tb.y) <= dup_pin_r:
            if not (ta.port_name and tb.port_name and ta.port_name != tb.port_name):
                return False
    return True


def _resolve_direct_bridge_target(
    ta_b: _Terminal,
    other_ci: int,
    other_x: float,
    other_y: float,
    d_steps: int,
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
) -> Optional[_Terminal]:
    """Select or synthesize the best target terminal on an abutting component for a direct bridge.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``ta_b`` (source ``_Terminal``), ``other_ci`` (``int`` target component index),
        ``other_x``/``other_y`` (contact point in ``work_px``), ``d_steps`` (``int`` ray steps in
        ``work_px``), ``lg`` (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: Best matching existing or newly registered ``_Terminal`` on ``other_ci`` (appending
        to ``state.terminals`` and ``state.uf`` when synthesized), or ``None`` if ineligible.
    """
    lh, lw = env.shape
    el_b = env.comp_elements[other_ci] if 0 <= other_ci < len(env.comp_elements) else None
    b_is_2pin = other_ci in env.two_pin_is_horiz
    max_snap_d = (
        get_element_wire_profile(el_b).compute_direct_bridge_max_snap(el_b.bbox[2], el_b.bbox[3])
        if el_b is not None
        else 16.0
    )

    cands_b = [cand for cand in state.terminals if cand.comp_idx == other_ci]
    want_side = _OPPOSITE_SIDE.get(str(ta_b.side or "").upper())
    best_tb: Optional[_Terminal] = None
    best_score = 1e9

    for cand in cands_b:
        d_c = math.hypot(cand.x - other_x, cand.y - other_y)
        if d_c > max_snap_d:
            continue
        sc = d_c
        c_side = str(cand.side or "").upper()
        if want_side and c_side == want_side:
            sc -= 10.0
        elif ta_b.side and c_side == str(ta_b.side).upper() and b_is_2pin:
            sc += 12.0
        if cand.from_keypoint:
            sc -= 2.0
        if sc < best_score:
            best_score, best_tb = sc, cand

    if best_tb is not None:
        return best_tb

    if el_b is not None and el_b.pins:
        best_port = None
        best_psc = 1e9
        for p_b in el_b.pins:
            if p_b.x is None or p_b.y is None:
                continue
            d_p = math.hypot(float(p_b.x) - other_x, float(p_b.y) - other_y)
            if d_p > max_snap_d:
                continue
            psc = d_p
            p_side = str(p_b.side or "").upper()
            if want_side and p_side == want_side:
                psc -= 10.0
            elif ta_b.side and p_side == str(ta_b.side).upper() and b_is_2pin:
                psc += 12.0
            if psc < best_psc:
                best_psc, best_port = psc, p_b
        if best_port is not None:
            px_b, py_b = float(best_port.x), float(best_port.y)
            r_b, c_b = px_to_lat(px_b, py_b, env.stride, lh, lw)
            tb_new = _Terminal(
                tid=len(state.terminals), kind="pin", x=px_b, y=py_b,
                seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
                comp_idx=other_ci, port_name=best_port.name, side=best_port.side,
                dist=d_steps, from_keypoint=(best_port.source == "vision"),
            )
            state.terminals.append(tb_new)
            state.uf.add(tb_new.tid)
            return tb_new

    if b_is_2pin and len(cands_b) >= 2:
        return None
    r_b, c_b = px_to_lat(other_x, other_y, env.stride, lh, lw)
    tb_fb = _Terminal(
        tid=len(state.terminals), kind="pin", x=other_x, y=other_y,
        seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
        comp_idx=other_ci, port_name=None, side=None, dist=d_steps, from_keypoint=False,
    )
    state.terminals.append(tb_fb)
    state.uf.add(tb_fb.tid)
    return tb_fb


def _apply_direct_bridge(
    ta_b: _Terminal,
    other_ci: int,
    other_x: float,
    other_y: float,
    d_steps: int,
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
) -> bool:
    """Snap a verified direct inter-component touch onto the nearest compatible terminal and union them.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``ta_b`` (source ``_Terminal``), ``other_ci`` (``int``), ``other_x``/``other_y``
        (hit point in ``work_px``), ``d_steps`` (``int``), ``lg`` (``_LatticeGraph``), ``env``
        (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: ``True`` if a new union was recorded (mutating ``state.uf``, ``state.term_connected``,
        ``state.accepted_paths``, and ``state.stats["direct_bridges"]``); otherwise ``False``.
    """
    best_tb = _resolve_direct_bridge_target(ta_b, other_ci, other_x, other_y, d_steps, lg, env, state)
    if best_tb is None or state.uf.find(ta_b.tid) == state.uf.find(best_tb.tid):
        return False
    lh, lw = env.shape
    state.uf.union(ta_b.tid, best_tb.tid)
    state.term_connected.add(ta_b.tid)
    state.term_connected.add(best_tb.tid)
    r0, c0 = px_to_lat(ta_b.x, ta_b.y, env.stride, lh, lw)
    r1, c1 = px_to_lat(best_tb.x, best_tb.y, env.stride, lh, lw)
    state.accepted_paths.append((ta_b.tid, best_tb.tid, [(r0, c0, 0), (r1, c1, 0)]))
    state.stats["direct_bridges"] += 1
    return True


def _merge_same_cell_seeds(
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
) -> Dict[int, int]:
    """Index terminal graph nodes and union physically close terminals colliding on the same cell.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``lg`` (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: ``Dict[int, int]`` mapping each seeded 2-layer graph node ID to its first ``tid``;
        mutates ``state.pin_seed_nodes``, ``state.pin_seed_side``, ``state.uf``,
        ``state.term_connected``, and ``state.accepted_paths`` in place.
    """
    n_cells = lg.n_cells
    seed_to_tid: Dict[int, int] = {}
    same_cell_pairs: List[Tuple[int, int, int]] = []

    for t in state.terminals:
        is_pin_like = t.kind in ("pin", "ext_port", "gnd")
        for gn in _term_graph_nodes(t, lg):
            if is_pin_like:
                state.pin_seed_nodes.add(gn)
                if gn not in state.pin_seed_side:
                    state.pin_seed_side[gn] = t.side
            if gn not in seed_to_tid:
                seed_to_tid[gn] = t.tid
            else:
                other_tid = seed_to_tid[gn]
                if other_tid != t.tid:
                    same_cell_pairs.append((other_tid, t.tid, gn))

    dup_pin_r = max(10.0, env.stroke_w * 3.5)
    for ta_id, tb_id, gn in same_cell_pairs:
        ta, tb = state.terminals[ta_id], state.terminals[tb_id]
        if state.uf.find(ta_id) != state.uf.find(tb_id) and _pair_allowed(ta, tb, dup_pin_r):
            if math.hypot(ta.x - tb.x, ta.y - tb.y) <= max(24.0, env.stroke_w * 8.0):
                state.uf.union(ta_id, tb_id)
                state.term_connected.add(ta_id)
                state.term_connected.add(tb_id)
                cid = gn if gn < n_cells else gn - n_cells
                lay = 0 if gn < n_cells else 1
                state.accepted_paths.append((ta_id, tb_id, [(int(lg.cell_r[cid]), int(lg.cell_c[cid]), lay)]))

    return seed_to_tid


def _collect_pass2_seed_map(
    lg: _LatticeGraph,
    state: _SolveState,
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, Set[int]]]:
    """Build the Pass-2 seed map assigning terminal seeds and Pass-1 path nodes to current net roots.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``lg`` (``_LatticeGraph``), ``state`` (``_SolveState``).
    Outputs: 3-tuple ``(seed_to_root2, root_to_rep_tid, root_to_comps)`` mapping graph node IDs
        to net roots, net roots to representative ``tid`` values, and net roots to component sets.
    """
    n_cells = lg.n_cells
    seed_to_root2: Dict[int, int] = {}
    root_to_rep_tid: Dict[int, int] = {}
    root_to_comps: Dict[int, Set[int]] = defaultdict(set)

    for t in state.terminals:
        r_t = state.uf.find(t.tid)
        if r_t not in root_to_rep_tid:
            root_to_rep_tid[r_t] = t.tid
        if t.comp_idx >= 0:
            root_to_comps[r_t].add(t.comp_idx)
        for gn in _term_graph_nodes(t, lg):
            if gn not in seed_to_root2:
                seed_to_root2[gn] = r_t

    for ta_id, _, rcl_p in state.accepted_paths:
        r_p = state.uf.find(ta_id)
        for r, c, lay in rcl_p:
            cid = int(lg.cell_id[r, c])
            if cid < 0:
                continue
            gn = cid if lay == 0 else cid + n_cells
            if gn not in seed_to_root2:
                seed_to_root2[gn] = r_p
    return seed_to_root2, root_to_rep_tid, root_to_comps


def _run_voronoi_kruskal_pass(
    graph: csr_matrix,
    seed_to_owner: Dict[int, int],
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
    *,
    cost_limit: float,
    allow_ocr_bridge: bool,
    max_fade_gap: int,
    min_support: float,
    stat_key: str,
    root_to_rep_tid: Optional[Dict[int, int]] = None,
    root_to_comps: Optional[Dict[int, Set[int]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run one multi-source Voronoi Dijkstra expansion and accept path-verified Kruskal MST edges.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``graph`` (``csr_matrix``), ``seed_to_owner`` (``Dict[int, int]``), ``lg``
        (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state`` (``_SolveState``), ``cost_limit``
        (``float``), ``allow_ocr_bridge`` (``bool``), ``max_fade_gap`` (``int`` in ``work_px``),
        ``min_support`` (``float``), ``stat_key`` (``str``), optional ``root_to_rep_tid`` and
        ``root_to_comps`` enabling Pass-2 net-root mode.
    Outputs: Tuple ``(pred, owner)`` (``np.ndarray`` ``(2*n_cells,)`` Dijkstra predecessor and
        owner arrays); mutates ``state`` with accepted unions, paths, and edge counts.
    """
    n_cells = lg.n_cells
    n_nodes = 2 * n_cells
    seed_nodes = np.array(sorted(seed_to_owner.keys()), dtype=np.int32)
    dist, pred, src = dijkstra(
        graph,
        directed=False,
        indices=seed_nodes,
        return_predecessors=True,
        min_only=True,
        limit=cost_limit,
    )
    node_to_owner_lut = np.full(n_nodes, -1, dtype=np.int32)
    for gn, oid in seed_to_owner.items():
        node_to_owner_lut[gn] = oid
    owner = np.where(src >= 0, node_to_owner_lut[np.clip(src, 0, n_nodes - 1)], -1)

    cands = _extract_voronoi_boundary_edges(graph, dist, owner)
    dup_pin_r = max(10.0, env.stroke_w * 3.5)
    rejected: Set[Tuple[int, int, int, int]] = set()
    net_root_mode = root_to_rep_tid is not None

    for _, u, v, oa, ob in cands:
        if state.uf.find(oa) == state.uf.find(ob):
            continue
        if net_root_mode:
            assert root_to_rep_tid is not None and root_to_comps is not None
            ta = state.terminals[root_to_rep_tid.get(oa, oa)]
            tb = state.terminals[root_to_rep_tid.get(ob, ob)]
            ca_set = root_to_comps.get(oa, set())
            cb_set = root_to_comps.get(ob, set())
            if len(ca_set) == 1 and ca_set == cb_set:
                only_c = next(iter(ca_set))
                if only_c in env.two_pin_is_horiz or not _pair_allowed(ta, tb, dup_pin_r):
                    continue
            own_c = set(ca_set) | set(cb_set)
        else:
            ta, tb = state.terminals[oa], state.terminals[ob]
            if not _pair_allowed(ta, tb, dup_pin_r):
                continue
            own_c = {c for c in (ta.comp_idx, tb.comp_idx) if c >= 0}

        cid_u = u if u < n_cells else u - n_cells
        rkey = (min(oa, ob), max(oa, ob), int(lg.cell_r[cid_u]) // 4, int(lg.cell_c[cid_u]) // 4)
        if rkey in rejected:
            continue
        node_path = _reconstruct_node_path(u, v, pred)
        if node_path is None:
            continue
        rcl_path = _nodes_to_rcl(node_path, lg)
        if _verify_candidate_path(
            rcl_path,
            env,
            own_c,
            allow_ocr_bridge=allow_ocr_bridge,
            max_fade_gap=max_fade_gap,
            min_support=min_support,
            endpoint_is_pin=(node_path[0] in state.pin_seed_nodes, node_path[-1] in state.pin_seed_nodes),
            endpoint_sides=(state.pin_seed_side.get(node_path[0]), state.pin_seed_side.get(node_path[-1])),
        ):
            state.uf.union(oa, ob)
            state.term_connected.add(ta.tid)
            state.term_connected.add(tb.tid)
            state.accepted_paths.append((ta.tid, tb.tid, rcl_path))
            state.stats[stat_key] += 1
        else:
            rejected.add(rkey)

    return pred, owner


def _build_pass1_pure_root_grids(
    owner1: np.ndarray,
    lg: _LatticeGraph,
    env: _TraceEnv,
    uf: _IntUnionFind,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project Pass-1 Voronoi ownership onto lattice grids of unambiguous single-net roots and nodes.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``owner1`` (``np.ndarray`` ``(2*n_cells,)`` Pass-1 terminal owner array), ``lg``
        (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``uf`` (``_IntUnionFind``).
    Outputs: Tuple ``(pure_root, pure_node)`` of ``(lh, lw)`` ``int32`` arrays in ``wire_lattice``
        (``-1`` outside inked non-crossing cells or where H and V layers disagree on net root).
    """
    lh, lw = env.shape
    n_cells = lg.n_cells
    pure_root = np.full((lh, lw), -1, dtype=np.int32)
    pure_node = np.full((lh, lw), -1, dtype=np.int32)
    if n_cells == 0:
        return pure_root, pure_node

    t0 = owner1[:n_cells]
    t1 = owner1[n_cells:]
    pos_owners = owner1[owner1 >= 0]
    if pos_owners.size == 0:
        return pure_root, pure_node
    max_tid = int(pos_owners.max())
    root_lut = np.full(max_tid + 1, -1, dtype=np.int32)
    for tid in np.unique(pos_owners).tolist():
        root_lut[tid] = uf.find(tid)

    cr, cc = lg.cell_r, lg.cell_c
    ok = (~lg.no_switch_lat[cr, cc]) & (env.cf.ink_support[cr, cc] >= 0.35)
    r0 = np.where(t0 >= 0, root_lut[np.maximum(0, t0)], -1)
    r1 = np.where(t1 >= 0, root_lut[np.maximum(0, t1)], -1)

    sel0 = ok & (r0 >= 0) & ((r1 < 0) | (r0 == r1))
    sel1 = ok & (r0 < 0) & (r1 >= 0)
    if np.any(sel0):
        idx0 = np.nonzero(sel0)[0].astype(np.int32)
        pure_root[cr[idx0], cc[idx0]] = r0[idx0]
        pure_node[cr[idx0], cc[idx0]] = idx0
    if np.any(sel1):
        idx1 = np.nonzero(sel1)[0].astype(np.int32)
        pure_root[cr[idx1], cc[idx1]] = r1[idx1]
        pure_node[cr[idx1], cc[idx1]] = idx1 + n_cells
    return pure_root, pure_node


def _pinch_cells_connected_in_pixels(
    rb_i: int,
    cb_i: int,
    r1_c: int,
    c1_c: int,
    r2_c: int,
    c2_c: int,
    env: _TraceEnv,
) -> bool:
    """Verify exact pixel-level 8-connectivity outside component bodies across a pinched lattice cell.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``rb_i``/``cb_i`` (pinched body cell in ``wire_lattice``), ``r1_c``/``c1_c`` and
        ``r2_c``/``c2_c`` (two neighboring cells in ``wire_lattice``), ``env`` (``_TraceEnv``).
    Outputs: ``True`` if non-body, non-blocked wire ink (``>= 0.45``) in the two neighbor cells
        shares an 8-connected component within the ``work_px`` patch; otherwise ``False``.
    """
    cf = env.cf
    assert cf.ink_px is not None and cf.blocked_px is not None
    h, w = env.origin_hw
    st_px = env.stride
    y0_p = min(rb_i, r1_c, r2_c) * st_px
    y1_p = min(h, (max(rb_i, r1_c, r2_c) + 1) * st_px)
    x0_p = min(cb_i, c1_c, c2_c) * st_px
    x1_p = min(w, (max(cb_i, c1_c, c2_c) + 1) * st_px)
    pm = (
        (env.comp_owner[y0_p:y1_p, x0_p:x1_p] == -1)
        & (~cf.blocked_px[y0_p:y1_p, x0_p:x1_p])
        & (cf.ink_px[y0_p:y1_p, x0_p:x1_p] >= 0.45)
    )
    if not np.any(pm):
        return False
    _, lbl_pm = cv2.connectedComponents(pm.astype(np.uint8), connectivity=8)
    l1_set = {
        int(v)
        for v in np.unique(
            lbl_pm[r1_c * st_px - y0_p : min(h, (r1_c + 1) * st_px) - y0_p,
                   c1_c * st_px - x0_p : min(w, (c1_c + 1) * st_px) - x0_p]
        )
        if v > 0
    }
    if not l1_set:
        return False
    l2_set = {
        int(v)
        for v in np.unique(
            lbl_pm[r2_c * st_px - y0_p : min(h, (r2_c + 1) * st_px) - y0_p,
                   c2_c * st_px - x0_p : min(w, (c2_c + 1) * st_px) - x0_p]
        )
        if v > 0
    }
    return bool(l1_set & l2_set)


def _run_pass2b_pinch_bridge(
    pred1: np.ndarray,
    owner1: np.ndarray,
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
) -> None:
    """Run Pass 2b to bridge nets separated by a single component-body-grazed lattice cell.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``pred1``/``owner1`` (``np.ndarray`` Pass-1 Dijkstra arrays), ``lg``
        (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: ``None``; unions pixel-verified pinched net pairs and appends reconstructed
        ``wire_lattice`` paths to ``state.accepted_paths`` (incrementing ``state.stats["pass1_edges"]``).
    """
    cf = env.cf
    if not (cf.ink_px is not None and cf.blocked_px is not None and cf.stride >= 2):
        return
    pure_root, pure_node = _build_pass1_pure_root_grids(owner1, lg, env, state.uf)

    body_cand = cf.comp_body_lat & (~env.blocked_lat) & (~lg.no_switch_lat)
    body_cand[0, :] = False
    body_cand[-1, :] = False
    body_cand[:, 0] = False
    body_cand[:, -1] = False
    if body_cand.shape[0] >= 3 and body_cand.shape[1] >= 3:
        n_pos_nb = (
            (pure_root[:-2, 1:-1] >= 0).astype(np.uint8)
            + (pure_root[2:, 1:-1] >= 0).astype(np.uint8)
            + (pure_root[1:-1, :-2] >= 0).astype(np.uint8)
            + (pure_root[1:-1, 2:] >= 0).astype(np.uint8)
        )
        body_cand[1:-1, 1:-1] &= n_pos_nb >= 2

    pinch_pairs = (
        ((-1, 0), (0, 1)), ((-1, 0), (0, -1)), ((1, 0), (0, 1)),
        ((1, 0), (0, -1)), ((-1, 0), (1, 0)), ((0, -1), (0, 1)),
    )
    p2b_root_comps: Dict[int, Set[int]] = defaultdict(set)
    for t_p2b in state.terminals:
        if t_p2b.comp_idx >= 0:
            p2b_root_comps[state.uf.find(t_p2b.tid)].add(t_p2b.comp_idx)

    brs, bcs = np.nonzero(body_cand)
    for rb_i, cb_i in zip(brs.tolist(), bcs.tolist()):
        pos_roots = {
            nr for nr in (
                int(pure_root[rb_i - 1, cb_i]), int(pure_root[rb_i + 1, cb_i]),
                int(pure_root[rb_i, cb_i - 1]), int(pure_root[rb_i, cb_i + 1]),
            ) if nr >= 0
        }
        if len(pos_roots) < 2:
            continue
        for (dr1, dc1), (dr2, dc2) in pinch_pairs:
            r1_c, c1_c, r2_c, c2_c = rb_i + dr1, cb_i + dc1, rb_i + dr2, cb_i + dc2
            raw1, raw2 = int(pure_root[r1_c, c1_c]), int(pure_root[r2_c, c2_c])
            if raw1 < 0 or raw2 < 0:
                continue
            ra_b, rb_b = state.uf.find(raw1), state.uf.find(raw2)
            if ra_b == rb_b:
                continue
            ca_b, cb_b = p2b_root_comps.get(ra_b, set()), p2b_root_comps.get(rb_b, set())
            if len(ca_b) == 1 and ca_b == cb_b and next(iter(ca_b)) in env.two_pin_is_horiz:
                continue
            if not _pinch_cells_connected_in_pixels(rb_i, cb_i, r1_c, c1_c, r2_c, c2_c, env):
                continue
            u1_n, u2_n = int(pure_node[r1_c, c1_c]), int(pure_node[r2_c, c2_c])
            ch_a = _walk_predecessors(u1_n, pred1, fail_on_limit=False)
            ch_b = _walk_predecessors(u2_n, pred1, fail_on_limit=False)
            ta_id_b, tb_id_b = int(owner1[u1_n]), int(owner1[u2_n])
            if ch_a and ch_b and ta_id_b >= 0 and tb_id_b >= 0:
                rcl_full = _nodes_to_rcl(list(reversed(ch_a)), lg) + [(rb_i, cb_i, 0)] + _nodes_to_rcl(ch_b, lg)
                state.uf.union(ta_id_b, tb_id_b)
                p2b_root_comps[state.uf.find(ta_id_b)] = p2b_root_comps[ra_b] | p2b_root_comps[rb_b]
                state.term_connected.add(ta_id_b)
                state.term_connected.add(tb_id_b)
                state.accepted_paths.append((ta_id_b, tb_id_b, rcl_full))
                state.stats["pass1_edges"] += 1


def _build_traced_node_owner(
    lg: _LatticeGraph,
    state: _SolveState,
) -> Dict[int, int]:
    """Map every traced path and terminal graph node to its current union-find net root.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``lg`` (``_LatticeGraph``), ``state`` (``_SolveState``).
    Outputs: ``Dict[int, int]`` mapping 2-layer graph node IDs to current net root IDs.
    """
    n_cells = lg.n_cells
    traced_node_owner: Dict[int, int] = {}
    for ta_id, _, rcl_p in state.accepted_paths:
        r_p = state.uf.find(ta_id)
        for r, c, lay in rcl_p:
            cid = int(lg.cell_id[r, c])
            if cid >= 0:
                traced_node_owner[cid if lay == 0 else cid + n_cells] = r_p
    for t in state.terminals:
        r_t = state.uf.find(t.tid)
        for gn in _term_graph_nodes(t, lg):
            if gn not in traced_node_owner:
                traced_node_owner[gn] = r_t
    return traced_node_owner


def _rescue_single_unconnected_pin(
    t_pin: _Terminal,
    r_pin: int,
    traced_node_owner: Dict[int, int],
    root_members: Dict[int, List[int]],
    root_to_rep_tid: Dict[int, int],
    root_to_comps: Dict[int, Set[int]],
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
    max_gap_p2: int,
) -> None:
    """Run bounded local Dijkstra from one degree-0 pin and accept the best verified bridge.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``t_pin`` (``_Terminal``), ``r_pin`` (``int`` current root), ``traced_node_owner``,
        ``root_members``, ``root_to_rep_tid``, ``root_to_comps``, ``lg`` (``_LatticeGraph``),
        ``env`` (``_TraceEnv``), ``state`` (``_SolveState``), ``max_gap_p2`` (``int`` in ``work_px``).
    Outputs: ``None``; mutates ``state``, ``root_members``, and ``traced_node_owner`` in place
        on the first verified target root (testing up to 8 distinct roots within cost ``260.0``).
    """
    p_nodes = _term_graph_nodes(t_pin, lg)
    if not p_nodes:
        return
    d_r, pred_r, _ = dijkstra(
        lg.g_full, directed=False, indices=p_nodes, return_predecessors=True, min_only=True, limit=260.0
    )
    hit_nodes = np.nonzero(np.isfinite(d_r) & (d_r > 0.0))[0]
    if hit_nodes.size == 0:
        return
    target_cands: List[Tuple[float, int, int]] = []
    for hn in hit_nodes:
        hn_i = int(hn)
        own_r = traced_node_owner.get(hn_i)
        if own_r is None:
            continue
        own_r_cur = state.uf.find(own_r)
        if own_r_cur != r_pin:
            target_cands.append((float(d_r[hn_i]), hn_i, own_r_cur))
    if not target_cands:
        return
    target_cands.sort(key=lambda x: x[0])

    n_cells = lg.n_cells
    tried_roots: Set[int] = set()
    for _, hn_i, tgt_r in target_cands:
        if tgt_r in tried_roots:
            continue
        tried_roots.add(tgt_r)
        if len(tried_roots) > 8:
            break
        path_n = _walk_predecessors(hn_i, pred_r, max_hops=5000, fail_on_limit=False)
        if not path_n or len(path_n) < 2:
            continue
        path_n.reverse()
        rcl_p = _nodes_to_rcl(path_n, lg)
        own_c = set(root_to_comps.get(tgt_r, ()))
        if t_pin.comp_idx >= 0:
            own_c.add(t_pin.comp_idx)
        if _verify_candidate_path(
            rcl_p,
            env,
            own_c,
            allow_ocr_bridge=True,
            max_fade_gap=max_gap_p2,
            min_support=0.55,
            endpoint_is_pin=(True, path_n[-1] in state.pin_seed_nodes),
            endpoint_sides=(t_pin.side, state.pin_seed_side.get(path_n[-1])),
        ):
            rep_b = root_to_rep_tid.get(tgt_r, tgt_r)
            state.uf.union(t_pin.tid, rep_b)
            new_r = state.uf.find(t_pin.tid)
            root_members[new_r].append(t_pin.tid)
            state.accepted_paths.append((t_pin.tid, rep_b, rcl_p))
            for r_c, c_c, lay_c in rcl_p:
                cid_c = int(lg.cell_id[r_c, c_c])
                if cid_c >= 0:
                    traced_node_owner[cid_c if lay_c == 0 else cid_c + n_cells] = new_r
            state.stats["rescue_edges"] += 1
            return


def _run_pass3_pin_rescue(
    unconn_pins: Sequence[_Terminal],
    root_members: Dict[int, List[int]],
    root_to_rep_tid: Dict[int, int],
    root_to_comps: Dict[int, Set[int]],
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
    max_gap_p2: int,
) -> None:
    """Run Pass 3 bounded targeted Dijkstra rescue for up to 48 still-unconnected pins.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``unconn_pins`` (``Sequence[_Terminal]``), ``root_members``, ``root_to_rep_tid``,
        ``root_to_comps``, ``lg`` (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state``
        (``_SolveState``), ``max_gap_p2`` (``int`` in ``work_px``).
    Outputs: ``None``; mutates ``state`` and ``root_members`` in place for each rescued pin.
    """
    traced_node_owner = _build_traced_node_owner(lg, state)
    for t_pin in unconn_pins[:48]:
        r_pin = state.uf.find(t_pin.tid)
        if len(root_members[r_pin]) > 1:
            continue
        _rescue_single_unconnected_pin(
            t_pin, r_pin, traced_node_owner, root_members, root_to_rep_tid, root_to_comps,
            lg, env, state, max_gap_p2,
        )


def _run_pass3b_pocket_bridge(
    unconn_pins: Sequence[_Terminal],
    root_members: Dict[int, List[int]],
    lg: _LatticeGraph,
    env: _TraceEnv,
    state: _SolveState,
) -> None:
    """Run Pass 3b outward ink-ray probing to bridge still-unconnected pins trapped in narrow pockets.

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``unconn_pins`` (``Sequence[_Terminal]``), ``root_members`` (``Dict[int, List[int]]``),
        ``lg`` (``_LatticeGraph``), ``env`` (``_TraceEnv``), ``state`` (``_SolveState``).
    Outputs: ``None``; mutates ``state`` and ``root_members`` via ``_apply_direct_bridge`` when
        a continuous ``work_px`` ink ray hits a neighboring component body.
    """
    cf = env.cf
    ink_px_r = cf.ink_px
    solid_r = cf.solid_bin
    if ink_px_r is None and solid_r is None:
        return
    h, w = env.origin_hw
    max_pocket_steps = max(14, int(round(env.stroke_w * 4.5)))
    for t_pin in unconn_pins[:48]:
        if len(root_members[state.uf.find(t_pin.tid)]) > 1:
            continue
        if t_pin.comp_idx < 0 or t_pin.side not in _DIR_VECS:
            continue
        ox_p, oy_p = _DIR_VECS[t_pin.side]
        ink_steps = 0
        gap_steps = 0
        hit_other: Optional[Tuple[int, float, float, int]] = None
        for st_p in range(1, max_pocket_steps + 1):
            xi_p = int(round(t_pin.x + ox_p * st_p))
            yi_p = int(round(t_pin.y + oy_p * st_p))
            if not (0 <= xi_p < w and 0 <= yi_p < h):
                break
            oc_p = int(env.comp_owner[yi_p, xi_p])
            if oc_p == t_pin.comp_idx:
                continue
            if oc_p >= 0:
                if ink_steps >= 2 and gap_steps <= 2:
                    hit_other = (oc_p, float(xi_p), float(yi_p), st_p)
                break
            has_p_ink = False
            for po in (0, -1, 1):
                px_c = max(0, min(w - 1, int(round(xi_p - oy_p * po))))
                py_c = max(0, min(h - 1, int(round(yi_p + ox_p * po))))
                if (ink_px_r is not None and float(ink_px_r[py_c, px_c]) >= 0.35) or (
                    solid_r is not None and solid_r[py_c, px_c] > 0
                ):
                    has_p_ink = True
                    break
            if has_p_ink:
                ink_steps += 1
                gap_steps = 0
            else:
                gap_steps += 1
                if gap_steps > 2:
                    break
        if hit_other is not None:
            if _apply_direct_bridge(
                t_pin, hit_other[0], hit_other[1], hit_other[2], hit_other[3], lg, env, state
            ):
                new_r = state.uf.find(t_pin.tid)
                root_members[new_r].append(t_pin.tid)


# ---------------------------------------------------------------------------
# Public Orchestrator
# ---------------------------------------------------------------------------


def _run_voronoi_kruskal_and_rescue(
    terminals: List[_Terminal],
    direct_bridges: Sequence[_DirectBridge],
    lg: _LatticeGraph,
    env: _TraceEnv,
) -> _SolveState:
    """Orchestrate multi-pass Voronoi-Kruskal connectivity solving, pinch bridging, and pin rescue.

    Runs direct inter-component bridges, same-cell seed merges, Pass 1 (pure-ink Voronoi),
    Pass 2 (net-seeded soft-bridge Voronoi), Pass 2b (boundary-grazed pinch bridge), and
    Passes 3/3b (targeted degree-0 pin rescue).

    Algorithm stage: Stage 5 (Wire Tracing — Voronoi-Kruskal).
    Inputs: ``terminals`` (``List[_Terminal]``), ``direct_bridges`` (``Sequence[_DirectBridge]``),
        ``lg`` (``_LatticeGraph``), ``env`` (``_TraceEnv``).
    Outputs: Populated ``_SolveState`` containing union-find net groups, accepted
        ``wire_lattice`` paths, connected terminal IDs, and pass statistics.
    """
    n_cells = lg.n_cells
    uf = _IntUnionFind()
    for t in terminals:
        uf.add(t.tid)

    state = _SolveState(
        terminals=terminals,
        uf=uf,
        stats={
            "active_cells": n_cells,
            "terminals": len(terminals),
            "direct_bridges": 0,
            "pass1_edges": 0,
            "pass2_edges": 0,
            "rescue_edges": 0,
        },
    )
    if not terminals or n_cells == 0:
        return state

    for db in direct_bridges:
        _apply_direct_bridge(
            state.terminals[db.tid_a], db.other_comp_idx, db.other_x, db.other_y, db.steps, lg, env, state
        )

    seed_to_tid = _merge_same_cell_seeds(lg, env, state)
    if not seed_to_tid:
        return state

    lh, lw = env.shape
    max_gap_p1 = max(3, int(round(1.5 * env.stroke_w)))
    max_gap_p2 = max(6, int(round(3.5 * env.stroke_w)))

    pred1, owner1 = _run_voronoi_kruskal_pass(
        lg.g_ink,
        seed_to_tid,
        lg,
        env,
        state,
        cost_limit=float(max(lh, lw) * 4.5 + 200.0),
        allow_ocr_bridge=False,
        max_fade_gap=max_gap_p1,
        min_support=0.50,
        stat_key="pass1_edges",
    )

    seed_to_root2, root_to_rep_tid, root_to_comps = _collect_pass2_seed_map(lg, state)
    _run_voronoi_kruskal_pass(
        lg.g_full,
        seed_to_root2,
        lg,
        env,
        state,
        cost_limit=max(480.0, float(max(lh, lw)) * 1.5),
        allow_ocr_bridge=True,
        max_fade_gap=max_gap_p2,
        min_support=0.55,
        stat_key="pass2_edges",
        root_to_rep_tid=root_to_rep_tid,
        root_to_comps=root_to_comps,
    )
    _run_pass2b_pinch_bridge(pred1, owner1, lg, env, state)

    root_members: Dict[int, List[int]] = defaultdict(list)
    for t in state.terminals:
        root_members[state.uf.find(t.tid)].append(t.tid)
    unconn_pins = [
        t for t in state.terminals if t.kind == "pin" and len(root_members[state.uf.find(t.tid)]) == 1 and t.seed_cells
    ]
    _run_pass3_pin_rescue(unconn_pins, root_members, root_to_rep_tid, root_to_comps, lg, env, state, max_gap_p2)
    _run_pass3b_pocket_bridge(unconn_pins, root_members, lg, env, state)
    return state


__all__ = [
    "_build_two_layer_csr_graphs",
    "_extract_voronoi_boundary_edges",
    "_nodes_to_rcl",
    "_reconstruct_node_path",
    "_run_voronoi_kruskal_and_rescue",
    "_run_voronoi_kruskal_pass",
    "_walk_predecessors",
]
