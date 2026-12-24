"""Sparse 2-layer CSR graph builder, two-pass Voronoi Dijkstra, path-verified Kruskal MST,
boundary pinch bridge, and degree-0 pin rescue.

Layer 2 of ``backend.recognition.wires``: depends strictly on ``schema``, ``profiles``, and ``path_verifier``.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from backend.recognition.core.types import Element

from .path_verifier import _verify_candidate_path
from .profiles import get_element_wire_profile
from .schema import (
    WireCostField,
    _DIR_VECS,
    _DirectBridge,
    _IntUnionFind,
    _LatticeGraph,
    _Terminal,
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
    """Append horizontal (H-layer) and vertical (V-layer) grid edges."""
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
    """Append ``(H <-> V)`` layer-switch edges everywhere outside bare 4-way crossing zones."""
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
    """Append local 45-degree diagonal edges near BJT/FET & tilted-diode rims."""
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
            rs_m, cs_m = np.nonzero(md)
            keep_m = np.ones(rs_m.size, dtype=np.bool_)
            for k_m in range(rs_m.size):
                rm = int(rs_m[k_m])
                cm = int(cs_m[k_m])
                y_bnd = min(h_img - 1, (rm + 1) * st_px)
                x_bnd = min(w_img - 1, (cm + 1) * st_px)
                y_p0 = max(0, y_bnd - 1)
                y_p1 = min(h_img, y_bnd + 1)
                x_p0 = max(0, x_bnd - 1)
                x_p1 = min(w_img, x_bnd + 1)
                if is_down_right:
                    ok_c = (
                        float(np.max(ink_px_ref[y_p0:y_bnd, x_p0:x_bnd])) >= 0.70
                        and float(np.max(ink_px_ref[y_bnd:y_p1, x_bnd:x_p1])) >= 0.70
                    ) if (y_bnd > y_p0 and x_bnd > x_p0 and y_p1 > y_bnd and x_p1 > x_bnd) else False
                else:
                    ok_c = (
                        float(np.max(ink_px_ref[y_p0:y_bnd, x_bnd:x_p1])) >= 0.70
                        and float(np.max(ink_px_ref[y_bnd:y_p1, x_p0:x_bnd])) >= 0.70
                    ) if (y_bnd > y_p0 and x_bnd > x_p0 and y_p1 > y_bnd and x_p1 > x_bnd) else False
                if not ok_c:
                    keep_m[k_m] = False
            if not np.any(keep_m):
                continue
            uu = ud[rs_m[keep_m], cs_m[keep_m]]
            vv = vd[rs_m[keep_m], cs_m[keep_m]]
            ww = (
                1.4142135 * 0.5 * (cd0[rs_m[keep_m], cs_m[keep_m]] + cd1[rs_m[keep_m], cs_m[keep_m]]) + 0.5
            ).astype(np.float32)
            s0 = cf.ink_support[r0_sl, c0_sl][rs_m[keep_m], cs_m[keep_m]]
            s1 = cf.ink_support[r1_sl, c1_sl][rs_m[keep_m], cs_m[keep_m]]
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
    """Build sparse 2-layer ``(H, V)`` + local diagonal CSR graphs (``g_ink`` and ``g_full``).

    - Nodes ``0..N-1`` = H-layer; ``N..2N-1`` = V-layer.
    - Layer-switch edges ``(i, N+i)`` are OMITTED inside bare 4-way crossing zones
      (``p_cross > 0.5`` and ``p_junc <= 0.5``) so crossing wires physically cannot short.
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
    no_switch_lat = (cf.p_cross > 0.5) & (cf.p_junc <= 0.5)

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
# Voronoi Boundary Extraction & Path Reconstruction
# ---------------------------------------------------------------------------


def _extract_voronoi_boundary_edges(
    g: csr_matrix,
    dist: np.ndarray,
    owner: np.ndarray,
) -> List[Tuple[float, int, int, int, int]]:
    """Vectorized extraction of cross-owner edges ``(total_cost, u, v, owner_u, owner_v)``."""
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


def _reconstruct_node_path(
    u: int,
    v: int,
    pred: np.ndarray,
    max_hops: int = 20000,
) -> Optional[List[int]]:
    """Reconstruct ``seed(u) -> ... -> u -> v -> ... -> seed(v)`` via ``pred[]``."""
    left: List[int] = []
    cur = u
    steps = 0
    while cur >= 0:
        left.append(cur)
        nxt = int(pred[cur])
        if nxt == cur or nxt < 0:
            break
        cur = nxt
        steps += 1
        if steps > max_hops:
            return None
    left.reverse()

    right: List[int] = []
    cur = v
    steps = 0
    while cur >= 0:
        right.append(cur)
        nxt = int(pred[cur])
        if nxt == cur or nxt < 0:
            break
        cur = nxt
        steps += 1
        if steps > max_hops:
            return None

    return left + right


def _nodes_to_rcl(nodes: Sequence[int], lg: _LatticeGraph) -> List[Tuple[int, int, int]]:
    """Convert graph node IDs to ``(r, c, layer)`` tuples."""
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
# Pass Helpers (Direct Bridges, Pass 1, Pass 2, Pass 2b, Pass 3, Pass 3b)
# ---------------------------------------------------------------------------

_OPP_SIDE = {"L": "R", "R": "L", "T": "B", "B": "T"}


def _term_graph_nodes(t: _Terminal, lg: _LatticeGraph) -> List[int]:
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
    terminals: List[_Terminal],
    lg: _LatticeGraph,
    cf: WireCostField,
    uf: _IntUnionFind,
    two_pin_comp_ids: Optional[Set[int]],
    comp_elements: Optional[Sequence[Element]],
) -> Optional[_Terminal]:
    """Select or synthesize the best target terminal on ``other_ci`` for a direct bridge."""
    lh, lw = cf.shape
    el_b = comp_elements[other_ci] if (comp_elements is not None and 0 <= other_ci < len(comp_elements)) else None
    b_is_2pin = bool(two_pin_comp_ids and other_ci in two_pin_comp_ids)
    max_snap_d = (
        get_element_wire_profile(el_b).compute_direct_bridge_max_snap(el_b.bbox[2], el_b.bbox[3])
        if el_b is not None
        else 16.0
    )

    cands_b = [cand for cand in terminals if cand.comp_idx == other_ci]
    want_side = _OPP_SIDE.get(str(ta_b.side or "").upper())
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
            r_b, c_b = px_to_lat(px_b, py_b, cf.stride, lh, lw)
            tb_new = _Terminal(
                tid=len(terminals), kind="pin", x=px_b, y=py_b,
                seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
                comp_idx=other_ci, port_name=best_port.name, side=best_port.side,
                dist=d_steps, from_keypoint=(best_port.source == "vision"),
            )
            terminals.append(tb_new)
            uf.add(tb_new.tid)
            return tb_new

    if b_is_2pin and len(cands_b) >= 2:
        return None
    r_b, c_b = px_to_lat(other_x, other_y, cf.stride, lh, lw)
    tb_fb = _Terminal(
        tid=len(terminals), kind="pin", x=other_x, y=other_y,
        seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
        comp_idx=other_ci, port_name=None, side=None, dist=d_steps, from_keypoint=False,
    )
    terminals.append(tb_fb)
    uf.add(tb_fb.tid)
    return tb_fb


def _apply_direct_bridge(
    ta_b: _Terminal,
    other_ci: int,
    other_x: float,
    other_y: float,
    d_steps: int,
    terminals: List[_Terminal],
    lg: _LatticeGraph,
    cf: WireCostField,
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
    two_pin_comp_ids: Optional[Set[int]],
    comp_elements: Optional[Sequence[Element]],
) -> bool:
    """Snap a verified direct inter-component touch onto the nearest compatible terminal/port."""
    best_tb = _resolve_direct_bridge_target(
        ta_b, other_ci, other_x, other_y, d_steps, terminals, lg, cf, uf, two_pin_comp_ids, comp_elements
    )
    if best_tb is None or uf.find(ta_b.tid) == uf.find(best_tb.tid):
        return False
    lh, lw = cf.shape
    uf.union(ta_b.tid, best_tb.tid)
    term_connected.add(ta_b.tid)
    term_connected.add(best_tb.tid)
    r0, c0 = px_to_lat(ta_b.x, ta_b.y, cf.stride, lh, lw)
    r1, c1 = px_to_lat(best_tb.x, best_tb.y, cf.stride, lh, lw)
    accepted_paths.append((ta_b.tid, best_tb.tid, [(r0, c0, 0), (r1, c1, 0)]))
    stats["direct_bridges"] += 1
    return True


def _merge_same_cell_seeds(
    terminals: Sequence[_Terminal],
    lg: _LatticeGraph,
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stroke_w: float,
) -> Tuple[Dict[int, int], Set[int], Dict[int, Optional[str]]]:
    """Index terminal graph nodes and union physically close same-cell seed collisions."""
    n_cells = lg.n_cells
    seed_to_tid: Dict[int, int] = {}
    pin_seed_nodes: Set[int] = set()
    pin_seed_side: Dict[int, Optional[str]] = {}
    same_cell_pairs: List[Tuple[int, int, int]] = []

    for t in terminals:
        is_pin_like = t.kind in ("pin", "ext_port", "gnd")
        for gn in _term_graph_nodes(t, lg):
            if is_pin_like:
                pin_seed_nodes.add(gn)
                if gn not in pin_seed_side:
                    pin_seed_side[gn] = t.side
            if gn not in seed_to_tid:
                seed_to_tid[gn] = t.tid
            else:
                other_tid = seed_to_tid[gn]
                if other_tid != t.tid:
                    same_cell_pairs.append((other_tid, t.tid, gn))

    dup_pin_r = max(10.0, stroke_w * 3.5)
    for ta_id, tb_id, gn in same_cell_pairs:
        ta, tb = terminals[ta_id], terminals[tb_id]
        if uf.find(ta_id) != uf.find(tb_id) and _pair_allowed(ta, tb, dup_pin_r):
            if math.hypot(ta.x - tb.x, ta.y - tb.y) <= max(24.0, stroke_w * 8.0):
                uf.union(ta_id, tb_id)
                term_connected.add(ta_id)
                term_connected.add(tb_id)
                cid = gn if gn < n_cells else gn - n_cells
                lay = 0 if gn < n_cells else 1
                accepted_paths.append((ta_id, tb_id, [(int(lg.cell_r[cid]), int(lg.cell_c[cid]), lay)]))

    return seed_to_tid, pin_seed_nodes, pin_seed_side


def _run_pass1_pure_ink(
    terminals: Sequence[_Terminal],
    seed_to_tid: Dict[int, int],
    pin_seed_nodes: Set[int],
    pin_seed_side: Dict[int, Optional[str]],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Pass 1: Pure-ink Voronoi Dijkstra + path-verified Kruskal MST."""
    lh, lw = cf.shape
    n_cells = lg.n_cells
    n_nodes = 2 * n_cells
    seed_nodes_1 = np.array(sorted(seed_to_tid.keys()), dtype=np.int32)
    max_cost_ink = float(max(lh, lw) * 4.5 + 200.0)
    dist1, pred1, src1 = dijkstra(
        lg.g_ink,
        directed=False,
        indices=seed_nodes_1,
        return_predecessors=True,
        min_only=True,
        limit=max_cost_ink,
    )
    node_to_tid_lut = np.full(n_nodes, -1, dtype=np.int32)
    for gn, tid in seed_to_tid.items():
        node_to_tid_lut[gn] = tid
    owner1 = np.where(src1 >= 0, node_to_tid_lut[np.clip(src1, 0, n_nodes - 1)], -1)

    cands1 = _extract_voronoi_boundary_edges(lg.g_ink, dist1, owner1)
    max_gap_p1 = max(3, int(round(1.5 * stroke_w)))
    dup_pin_r = max(10.0, stroke_w * 3.5)
    rejected_p1: Set[Tuple[int, int, int, int]] = set()

    for _, u, v, ta_id, tb_id in cands1:
        if uf.find(ta_id) == uf.find(tb_id):
            continue
        ta, tb = terminals[ta_id], terminals[tb_id]
        if not _pair_allowed(ta, tb, dup_pin_r):
            continue
        cid_u = u if u < n_cells else u - n_cells
        rkey = (min(ta_id, tb_id), max(ta_id, tb_id), int(lg.cell_r[cid_u]) // 4, int(lg.cell_c[cid_u]) // 4)
        if rkey in rejected_p1:
            continue
        node_path = _reconstruct_node_path(u, v, pred1)
        if node_path is None:
            continue
        rcl_path = _nodes_to_rcl(node_path, lg)
        own_c = {c for c in (ta.comp_idx, tb.comp_idx) if c >= 0}
        if _verify_candidate_path(
            rcl_path,
            cf,
            comp_owner,
            own_c,
            stroke_w,
            allow_ocr_bridge=False,
            max_fade_gap=max_gap_p1,
            min_support=0.50,
            endpoint_is_pin=(node_path[0] in pin_seed_nodes, node_path[-1] in pin_seed_nodes),
            endpoint_sides=(pin_seed_side.get(node_path[0]), pin_seed_side.get(node_path[-1])),
        ):
            uf.union(ta_id, tb_id)
            term_connected.add(ta_id)
            term_connected.add(tb_id)
            accepted_paths.append((ta_id, tb_id, rcl_path))
            stats["pass1_edges"] += 1
        else:
            rejected_p1.add(rkey)

    return pred1, owner1


def _collect_pass2_seed_map(
    terminals: Sequence[_Terminal],
    accepted_paths: Sequence[Tuple[int, int, List[Tuple[int, int, int]]]],
    lg: _LatticeGraph,
    uf: _IntUnionFind,
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, Set[int]]]:
    """Collect net-root seed map, representative terminal IDs, and component sets for Pass 2."""
    n_cells = lg.n_cells
    seed_to_root2: Dict[int, int] = {}
    root_to_rep_tid: Dict[int, int] = {}
    root_to_comps: Dict[int, Set[int]] = defaultdict(set)

    for t in terminals:
        r_t = uf.find(t.tid)
        if r_t not in root_to_rep_tid:
            root_to_rep_tid[r_t] = t.tid
        if t.comp_idx >= 0:
            root_to_comps[r_t].add(t.comp_idx)
        for gn in _term_graph_nodes(t, lg):
            if gn not in seed_to_root2:
                seed_to_root2[gn] = r_t

    for ta_id, _, rcl_p in accepted_paths:
        r_p = uf.find(ta_id)
        for r, c, lay in rcl_p:
            cid = int(lg.cell_id[r, c])
            if cid < 0:
                continue
            gn = cid if lay == 0 else cid + n_cells
            if gn not in seed_to_root2:
                seed_to_root2[gn] = r_p
    return seed_to_root2, root_to_rep_tid, root_to_comps


def _run_pass2_soft_bridge(
    terminals: Sequence[_Terminal],
    pin_seed_nodes: Set[int],
    pin_seed_side: Dict[int, Optional[str]],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    two_pin_comp_ids: Optional[Set[int]],
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> Tuple[Dict[int, int], Dict[int, Set[int]]]:
    """Pass 2: Net-seeded soft-bridge Voronoi (OCR bridges + narrow fade halo)."""
    lh, lw = cf.shape
    n_cells = lg.n_cells
    n_nodes = 2 * n_cells
    seed_to_root2, root_to_rep_tid, root_to_comps = _collect_pass2_seed_map(terminals, accepted_paths, lg, uf)

    seed_nodes_2 = np.array(sorted(seed_to_root2.keys()), dtype=np.int32)
    max_cost_soft = max(480.0, float(max(lh, lw)) * 1.5)
    dist2, pred2, src2 = dijkstra(
        lg.g_full, directed=False, indices=seed_nodes_2, return_predecessors=True, min_only=True, limit=max_cost_soft
    )
    node_to_root_lut = np.full(n_nodes, -1, dtype=np.int32)
    for gn, r_id in seed_to_root2.items():
        node_to_root_lut[gn] = r_id
    owner2 = np.where(src2 >= 0, node_to_root_lut[np.clip(src2, 0, n_nodes - 1)], -1)

    cands2 = _extract_voronoi_boundary_edges(lg.g_full, dist2, owner2)
    max_gap_p2 = max(6, int(round(3.5 * stroke_w)))
    dup_pin_r = max(10.0, stroke_w * 3.5)
    rejected_p2: Set[Tuple[int, int, int, int]] = set()

    for _, u, v, ra_id, rb_id in cands2:
        if uf.find(ra_id) == uf.find(rb_id):
            continue
        ta = terminals[root_to_rep_tid.get(ra_id, ra_id)]
        tb = terminals[root_to_rep_tid.get(rb_id, rb_id)]
        ca_set = root_to_comps.get(ra_id, set())
        cb_set = root_to_comps.get(rb_id, set())
        if len(ca_set) == 1 and ca_set == cb_set:
            only_c = next(iter(ca_set))
            if (two_pin_comp_ids and only_c in two_pin_comp_ids) or not _pair_allowed(ta, tb, dup_pin_r):
                continue
        cid_u = u if u < n_cells else u - n_cells
        rkey = (min(ra_id, rb_id), max(ra_id, rb_id), int(lg.cell_r[cid_u]) // 4, int(lg.cell_c[cid_u]) // 4)
        if rkey in rejected_p2:
            continue
        node_path = _reconstruct_node_path(u, v, pred2)
        if node_path is None:
            continue
        rcl_path = _nodes_to_rcl(node_path, lg)
        own_c = set(root_to_comps.get(ra_id, ())) | set(root_to_comps.get(rb_id, ()))
        if _verify_candidate_path(
            rcl_path, cf, comp_owner, own_c, stroke_w, allow_ocr_bridge=True, max_fade_gap=max_gap_p2,
            min_support=0.55,
            endpoint_is_pin=(node_path[0] in pin_seed_nodes, node_path[-1] in pin_seed_nodes),
            endpoint_sides=(pin_seed_side.get(node_path[0]), pin_seed_side.get(node_path[-1])),
        ):
            uf.union(ra_id, rb_id)
            term_connected.add(ta.tid)
            term_connected.add(tb.tid)
            accepted_paths.append((ta.tid, tb.tid, rcl_path))
            stats["pass2_edges"] += 1
        else:
            rejected_p2.add(rkey)

    return root_to_rep_tid, root_to_comps


def _build_pass1_pure_root_grids(
    owner1: np.ndarray,
    lg: _LatticeGraph,
    cf: WireCostField,
    no_sw_b: np.ndarray,
    uf: _IntUnionFind,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map Pass-1 active cells to single-net root IDs and representative graph nodes."""
    lh, lw = cf.shape
    n_cells = lg.n_cells
    pure_root = np.full((lh, lw), -1, dtype=np.int32)
    pure_node = np.full((lh, lw), -1, dtype=np.int32)
    for cid_b in range(n_cells):
        rb_i, cb_i = int(lg.cell_r[cid_b]), int(lg.cell_c[cid_b])
        if no_sw_b[rb_i, cb_i] or cf.ink_support[rb_i, cb_i] < 0.35:
            continue
        t0_b, t1_b = int(owner1[cid_b]), int(owner1[cid_b + n_cells])
        if t0_b >= 0 and t1_b >= 0:
            r0_b, r1_b = uf.find(t0_b), uf.find(t1_b)
            if r0_b == r1_b:
                pure_root[rb_i, cb_i] = r0_b
                pure_node[rb_i, cb_i] = cid_b
        elif t0_b >= 0:
            pure_root[rb_i, cb_i] = uf.find(t0_b)
            pure_node[rb_i, cb_i] = cid_b
        elif t1_b >= 0:
            pure_root[rb_i, cb_i] = uf.find(t1_b)
            pure_node[rb_i, cb_i] = cid_b + n_cells
    return pure_root, pure_node


def _pinch_cells_connected_in_pixels(
    rb_i: int,
    cb_i: int,
    r1_c: int,
    c1_c: int,
    r2_c: int,
    c2_c: int,
    st_px: int,
    h: int,
    w: int,
    comp_owner: np.ndarray,
    blk_px_b: np.ndarray,
    ink_px_b: np.ndarray,
) -> bool:
    """Verify exact pixel-level 8-connectivity strictly outside component bodies across a pinched cell."""
    y0_p = min(rb_i, r1_c, r2_c) * st_px
    y1_p = min(h, (max(rb_i, r1_c, r2_c) + 1) * st_px)
    x0_p = min(cb_i, c1_c, c2_c) * st_px
    x1_p = min(w, (max(cb_i, c1_c, c2_c) + 1) * st_px)
    pm = (
        (comp_owner[y0_p:y1_p, x0_p:x1_p] == -1)
        & (~blk_px_b[y0_p:y1_p, x0_p:x1_p])
        & (ink_px_b[y0_p:y1_p, x0_p:x1_p] >= 0.45)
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


def _chain_predecessors(u_start: int, pred: np.ndarray) -> List[int]:
    ch: List[int] = [u_start]
    cur_n = u_start
    seen_n = {u_start}
    while True:
        p_n = int(pred[cur_n])
        if p_n < 0 or p_n in seen_n:
            break
        ch.append(p_n)
        seen_n.add(p_n)
        cur_n = p_n
    return ch


def _run_pass2b_pinch_bridge(
    terminals: Sequence[_Terminal],
    pred1: np.ndarray,
    owner1: np.ndarray,
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    two_pin_comp_ids: Optional[Set[int]],
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> None:
    """Pass 2b: pixel-verified boundary-grazed ``comp_body_lat`` pinch bridge."""
    if not (cf.ink_px is not None and cf.blocked_px is not None and cf.stride >= 2):
        return
    lh, lw = cf.shape
    h, w = cf.origin_hw
    no_sw_b = (cf.p_cross >= 0.5) & (cf.p_junc < 0.5)
    pure_root, pure_node = _build_pass1_pure_root_grids(owner1, lg, cf, no_sw_b, uf)

    blk_lat = cf.blocked_lat if cf.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
    body_cand = cf.comp_body_lat & (~blk_lat) & (~no_sw_b)
    body_cand[0, :] = False
    body_cand[-1, :] = False
    body_cand[:, 0] = False
    body_cand[:, -1] = False

    pinch_pairs = (
        ((-1, 0), (0, 1)), ((-1, 0), (0, -1)), ((1, 0), (0, 1)),
        ((1, 0), (0, -1)), ((-1, 0), (1, 0)), ((0, -1), (0, 1)),
    )
    p2b_root_comps: Dict[int, Set[int]] = defaultdict(set)
    for t_p2b in terminals:
        if t_p2b.comp_idx >= 0:
            p2b_root_comps[uf.find(t_p2b.tid)].add(t_p2b.comp_idx)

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
            ra_b, rb_b = uf.find(raw1), uf.find(raw2)
            if ra_b == rb_b:
                continue
            ca_b, cb_b = p2b_root_comps.get(ra_b, set()), p2b_root_comps.get(rb_b, set())
            if len(ca_b) == 1 and ca_b == cb_b and two_pin_comp_ids and next(iter(ca_b)) in two_pin_comp_ids:
                continue
            if not _pinch_cells_connected_in_pixels(
                rb_i, cb_i, r1_c, c1_c, r2_c, c2_c, cf.stride, h, w, comp_owner, cf.blocked_px, cf.ink_px
            ):
                continue
            u1_n, u2_n = int(pure_node[r1_c, c1_c]), int(pure_node[r2_c, c2_c])
            ch_a, ch_b = _chain_predecessors(u1_n, pred1), _chain_predecessors(u2_n, pred1)
            ta_id_b, tb_id_b = int(owner1[u1_n]), int(owner1[u2_n])
            if ch_a and ch_b and ta_id_b >= 0 and tb_id_b >= 0:
                rcl_full = _nodes_to_rcl(list(reversed(ch_a)), lg) + [(rb_i, cb_i, 0)] + _nodes_to_rcl(ch_b, lg)
                uf.union(ta_id_b, tb_id_b)
                p2b_root_comps[uf.find(ta_id_b)] = p2b_root_comps[ra_b] | p2b_root_comps[rb_b]
                term_connected.add(ta_id_b)
                term_connected.add(tb_id_b)
                accepted_paths.append((ta_id_b, tb_id_b, rcl_full))
                stats["pass1_edges"] += 1


def _build_traced_node_owner(
    terminals: Sequence[_Terminal],
    accepted_paths: Sequence[Tuple[int, int, List[Tuple[int, int, int]]]],
    lg: _LatticeGraph,
    uf: _IntUnionFind,
) -> Dict[int, int]:
    """Map every traced path and terminal graph node to its current net root."""
    n_cells = lg.n_cells
    traced_node_owner: Dict[int, int] = {}
    for ta_id, _, rcl_p in accepted_paths:
        r_p = uf.find(ta_id)
        for r, c, lay in rcl_p:
            cid = int(lg.cell_id[r, c])
            if cid >= 0:
                traced_node_owner[cid if lay == 0 else cid + n_cells] = r_p
    for t in terminals:
        r_t = uf.find(t.tid)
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
    pin_seed_nodes: Set[int],
    pin_seed_side: Dict[int, Optional[str]],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    max_gap_p2: int,
    uf: _IntUnionFind,
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> None:
    """Run bounded local Dijkstra from one degree-0 pin and accept the best verified bridge."""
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
        own_r_cur = uf.find(own_r)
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
        path_n: List[int] = []
        cur, hops = hn_i, 0
        while cur >= 0 and hops < 5000:
            path_n.append(cur)
            nxt = int(pred_r[cur])
            if nxt == cur or nxt < 0:
                break
            cur, hops = nxt, hops + 1
        path_n.reverse()
        if len(path_n) < 2:
            continue
        rcl_p = _nodes_to_rcl(path_n, lg)
        own_c = set(root_to_comps.get(tgt_r, ()))
        if t_pin.comp_idx >= 0:
            own_c.add(t_pin.comp_idx)
        if _verify_candidate_path(
            rcl_p, cf, comp_owner, own_c, stroke_w, allow_ocr_bridge=True, max_fade_gap=max_gap_p2,
            min_support=0.55, endpoint_is_pin=(True, path_n[-1] in pin_seed_nodes),
            endpoint_sides=(t_pin.side, pin_seed_side.get(path_n[-1])),
        ):
            rep_b = root_to_rep_tid.get(tgt_r, tgt_r)
            uf.union(t_pin.tid, rep_b)
            new_r = uf.find(t_pin.tid)
            root_members[new_r].append(t_pin.tid)
            accepted_paths.append((t_pin.tid, rep_b, rcl_p))
            for r_c, c_c, lay_c in rcl_p:
                cid_c = int(lg.cell_id[r_c, c_c])
                if cid_c >= 0:
                    traced_node_owner[cid_c if lay_c == 0 else cid_c + n_cells] = new_r
            stats["rescue_edges"] += 1
            return


def _run_pass3_pin_rescue(
    terminals: Sequence[_Terminal],
    unconn_pins: Sequence[_Terminal],
    root_members: Dict[int, List[int]],
    root_to_rep_tid: Dict[int, int],
    root_to_comps: Dict[int, Set[int]],
    pin_seed_nodes: Set[int],
    pin_seed_side: Dict[int, Optional[str]],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    max_gap_p2: int,
    uf: _IntUnionFind,
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> None:
    """Pass 3: bounded targeted Dijkstra rescue for still-degree-0 interior pins."""
    traced_node_owner = _build_traced_node_owner(terminals, accepted_paths, lg, uf)
    for t_pin in unconn_pins[:48]:
        r_pin = uf.find(t_pin.tid)
        if len(root_members[r_pin]) > 1:
            continue
        _rescue_single_unconnected_pin(
            t_pin, r_pin, traced_node_owner, root_members, root_to_rep_tid, root_to_comps,
            pin_seed_nodes, pin_seed_side, lg, cf, comp_owner, stroke_w, max_gap_p2, uf, accepted_paths, stats,
        )


def _run_pass3b_pocket_bridge(
    unconn_pins: Sequence[_Terminal],
    root_members: Dict[int, List[int]],
    terminals: List[_Terminal],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    two_pin_comp_ids: Optional[Set[int]],
    comp_elements: Optional[Sequence[Element]],
    uf: _IntUnionFind,
    term_connected: Set[int],
    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]],
    stats: Dict[str, int],
) -> None:
    """Pass 3b: trapped-pocket direct-bridge rescue for still-degree-0 pins."""
    ink_px_r = cf.ink_px
    solid_r = cf.solid_bin
    if ink_px_r is None and solid_r is None:
        return
    h, w = cf.origin_hw
    max_pocket_steps = max(14, int(round(stroke_w * 4.5)))
    for t_pin in unconn_pins[:48]:
        if len(root_members[uf.find(t_pin.tid)]) > 1:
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
            oc_p = int(comp_owner[yi_p, xi_p])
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
                t_pin,
                hit_other[0],
                hit_other[1],
                hit_other[2],
                hit_other[3],
                terminals,
                lg,
                cf,
                uf,
                term_connected,
                accepted_paths,
                stats,
                two_pin_comp_ids,
                comp_elements,
            ):
                new_r = uf.find(t_pin.tid)
                root_members[new_r].append(t_pin.tid)


# ---------------------------------------------------------------------------
# Public Orchestrator
# ---------------------------------------------------------------------------


def _run_voronoi_kruskal_and_rescue(
    terminals: List[_Terminal],
    direct_bridges: Sequence[_DirectBridge],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    two_pin_comp_ids: Optional[Set[int]] = None,
    comp_elements: Optional[Sequence[Element]] = None,
) -> Tuple[_IntUnionFind, List[Tuple[int, int, List[Tuple[int, int, int]]]], Dict[str, int]]:
    """Run Pass 1 (Pure-Ink Voronoi), Pass 2 (Net-Seeded Soft-Bridge Voronoi),
    Pass 2b (boundary-grazed pinch bridge), and Pass 3/3b (Targeted Degree-0 Pin Rescue).
    """
    n_cells = lg.n_cells
    uf = _IntUnionFind()
    for t in terminals:
        uf.add(t.tid)

    accepted_paths: List[Tuple[int, int, List[Tuple[int, int, int]]]] = []
    term_connected: Set[int] = set()
    stats: Dict[str, int] = {
        "active_cells": n_cells,
        "terminals": len(terminals),
        "direct_bridges": 0,
        "pass1_edges": 0,
        "pass2_edges": 0,
        "rescue_edges": 0,
    }
    if not terminals or n_cells == 0:
        return uf, accepted_paths, stats

    for db in direct_bridges:
        _apply_direct_bridge(
            terminals[db.tid_a], db.other_comp_idx, db.other_x, db.other_y, db.steps,
            terminals, lg, cf, uf, term_connected, accepted_paths, stats, two_pin_comp_ids, comp_elements,
        )

    seed_to_tid, pin_seed_nodes, pin_seed_side = _merge_same_cell_seeds(
        terminals, lg, uf, term_connected, accepted_paths, stroke_w
    )
    if not seed_to_tid:
        return uf, accepted_paths, stats

    pred1, owner1 = _run_pass1_pure_ink(
        terminals, seed_to_tid, pin_seed_nodes, pin_seed_side, lg, cf, comp_owner,
        stroke_w, uf, term_connected, accepted_paths, stats,
    )
    root_to_rep_tid, root_to_comps = _run_pass2_soft_bridge(
        terminals, pin_seed_nodes, pin_seed_side, lg, cf, comp_owner, stroke_w,
        two_pin_comp_ids, uf, term_connected, accepted_paths, stats,
    )
    _run_pass2b_pinch_bridge(
        terminals, pred1, owner1, lg, cf, comp_owner, two_pin_comp_ids,
        uf, term_connected, accepted_paths, stats,
    )

    root_members: Dict[int, List[int]] = defaultdict(list)
    for t in terminals:
        root_members[uf.find(t.tid)].append(t.tid)
    unconn_pins = [
        t for t in terminals if t.kind == "pin" and len(root_members[uf.find(t.tid)]) == 1 and t.seed_cells
    ]
    max_gap_p2 = max(6, int(round(3.5 * stroke_w)))
    _run_pass3_pin_rescue(
        terminals, unconn_pins, root_members, root_to_rep_tid, root_to_comps,
        pin_seed_nodes, pin_seed_side, lg, cf, comp_owner, stroke_w, max_gap_p2, uf, accepted_paths, stats,
    )
    _run_pass3b_pocket_bridge(
        unconn_pins, root_members, terminals, lg, cf, comp_owner, stroke_w,
        two_pin_comp_ids, comp_elements, uf, term_connected, accepted_paths, stats,
    )
    return uf, accepted_paths, stats


__all__ = [
    "_build_two_layer_csr_graphs",
    "_extract_voronoi_boundary_edges",
    "_nodes_to_rcl",
    "_reconstruct_node_path",
    "_run_voronoi_kruskal_and_rescue",
]
