"""Terminal seeding on the wire-tracing lattice (component pins, rim fallbacks, ext_ports, grounds, flags, borders).

Layer 2 of ``backend.recognition.wires``: depends strictly on ``schema`` and ``body_masks``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.scale import param as _sp, px as _spx
from backend.recognition.core.types import Element, Pin

from .body_masks import _gnd_anchor_px, _is_tapped_coil
from .schema import (
    WireCostField,
    _DIR_VECS,
    _DirectBridge,
    _MaskLike,
    _TRANSISTOR_TYPES,
    _Terminal,
    lat_to_px,
    px_to_lat,
)

_K5 = np.ones((5, 5), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Pin Direction & Outward Ray Probing Helpers
# ---------------------------------------------------------------------------


def _transistor_control_side(el: Element) -> Optional[str]:
    for pt_c in el.pins:
        if str(pt_c.name or "").upper() in ("B", "G") and pt_c.side in _DIR_VECS:
            return str(pt_c.side)
    return None


def _port_probe_directions(
    el: Element,
    port: Pin,
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
) -> List[Tuple[float, float]]:
    """Deduplicated outward probe directions for one keypoint/port."""
    px_f = float(port.x) if port.x is not None else float(el.cx)
    py_f = float(port.y) if port.y is not None else float(el.cy)
    pname = port.name
    pside = port.side
    exit_dir = port.lead_exit_dir
    dx_o = px_f - el.cx
    dy_o = py_f - el.cy
    dlen = math.hypot(dx_o, dy_o)
    rad_vec = (dx_o / dlen, dy_o / dlen) if dlen >= 2.0 else _DIR_VECS.get(str(pside or ""), (0.0, -1.0))

    cand_dirs: List[Tuple[float, float]] = []
    is_ind_tap = el.comp_type in ("ind", "ind_tapped") and (
        bool(port.is_middle_tap)
        or str(pname or "").strip().lower().startswith("tap")
        or str(pname or "").strip().upper() == "CT"
    )
    if exit_dir in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[exit_dir])
    if is_ind_tap:
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        opp_map_tap = {"L": "R", "R": "L", "T": "B", "B": "T"}
        base_d = str(exit_dir or pside or "").upper()
        if base_d in opp_map_tap:
            cand_dirs.append(_DIR_VECS[opp_map_tap[base_d]])
        elif str(el.rotation or "R0").upper() in ("R90", "R270"):
            cand_dirs.extend([(0.0, -1.0), (0.0, 1.0)])
        else:
            cand_dirs.extend([(-1.0, 0.0), (1.0, 0.0)])
    elif is_transistor:
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append(rad_vec)
        if str(pname or "").upper() in ("C", "E", "D", "S") and tr_ctrl_side in _DIR_VECS:
            opp_map = {"L": "R", "R": "L", "T": "B", "B": "T"}
            if tr_ctrl_side in ("L", "R"):
                cand_dirs.append((0.0, -1.0 if py_f <= el.cy else 1.0))
            else:
                cand_dirs.append((-1.0 if px_f <= el.cx else 1.0, 0.0))
            cand_dirs.append(_DIR_VECS[opp_map[tr_ctrl_side]])
    elif el.comp_type in ("ic", "opamp", "opamp2") and pside in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[pside])
    else:
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append(rad_vec)

    uniq_dirs: List[Tuple[float, float]] = []
    for d_vec in cand_dirs:
        if not any(d_vec[0] * u[0] + d_vec[1] * u[1] > 0.92 for u in uniq_dirs):
            uniq_dirs.append(d_vec)
    return uniq_dirs


def _transistor_max_step_out(
    bbox: Tuple[int, int, int, int],
    px_f: float,
    py_f: float,
    ox: float,
    oy: float,
    base_step_out: int,
    stroke_w: float,
) -> int:
    bx, by, bw, bh = bbox
    dist_to_edge = 0.0
    if abs(ox) > 1e-4:
        tx_edge = ((bx + bw) - px_f) / ox if ox > 0 else (bx - px_f) / ox
        if tx_edge > 0:
            dist_to_edge = tx_edge if dist_to_edge == 0.0 else min(dist_to_edge, tx_edge)
    if abs(oy) > 1e-4:
        ty_edge = ((by + bh) - py_f) / oy if oy > 0 else (by - py_f) / oy
        if ty_edge > 0:
            dist_to_edge = ty_edge if dist_to_edge == 0.0 else min(dist_to_edge, ty_edge)
    return max(
        base_step_out,
        min(
            int(round(max(bw, bh) * 0.72)),
            int(math.ceil(dist_to_edge)) + max(14, int(round(stroke_w * 4.0))),
        ),
    )


def _px_has_wire_ink(
    xx: int,
    yy: int,
    ink_px_ref: Optional[np.ndarray],
    solid_bin_ref: Optional[np.ndarray],
    has_neural_outline: bool,
) -> bool:
    if ink_px_ref is not None:
        if float(ink_px_ref[yy, xx]) >= 0.35:
            return True
        if has_neural_outline:
            return False
    if solid_bin_ref is not None and solid_bin_ref[yy, xx] > 0:
        return True
    return False


def _collect_crossing_exit_cells(
    cx_s: float,
    cy_s: float,
    ox: float,
    oy: float,
    step: int,
    cf: WireCostField,
    comp_owner: np.ndarray,
    blocked_lat: np.ndarray,
    seen_xing: Set[Tuple[int, int]],
    xing_cells: List[Tuple[int, int]],
    first_ink_step: Optional[int],
) -> Optional[int]:
    """Record single-axis crossing seed cells when a pin exits directly into a crossing zone."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    for off in (0, -1, 1, -stride, stride):
        sx_i = int(round(cx_s - oy * off))
        sy_i = int(round(cy_s + ox * off))
        if not (0 <= sx_i < w and 0 <= sy_i < h) or int(comp_owner[sy_i, sx_i]) >= 0:
            continue
        r, c = px_to_lat(sx_i, sy_i, stride, lh, lw)
        min_sup_x = 0.25 if abs(off) <= 1 else 0.75
        if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and cf.ink_support[r, c] >= min_sup_x:
            if (r, c) not in seen_xing:
                seen_xing.add((r, c))
                xing_cells.append((r, c))
                if first_ink_step is None:
                    first_ink_step = max(0, step)
    return first_ink_step


def _probe_port_exit_cells(
    px_f: float,
    py_f: float,
    ox: float,
    oy: float,
    max_step_out: int,
    perp_half: int,
    c_idx: int,
    cf: WireCostField,
    comp_owner: np.ndarray,
    blocked_lat: np.ndarray,
    stroke_w: float = 2.0,
) -> Tuple[List[Tuple[int, int]], Optional[Tuple[int, float, float, int]], int, bool]:
    """Step outward from ``(px_f, py_f)`` along ``(ox, oy)`` to find the first walkable
    lattice cell(s) outside ``c_idx``'s body mask.

    Sweeps perpendicular offsets centerline-first (``0, -1, 1, -2, 2, ...``) so a wide
    transistor corridor never steals an unrelated wire outside a crossing zone when
    real centerline ink is already present.

    Returns ``(seed_cells, direct_hit_or_None, min_hit_step, lock_axis_layer)``.
    """
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    no_sw = (cf.p_cross > 0.5) & (cf.p_junc <= 0.5)
    min_hv = np.minimum(cf.cost_h, cf.cost_v)

    offs_ordered: List[int] = [0]
    for d_o in range(1, perp_half + 1):
        offs_ordered.append(-d_o)
        offs_ordered.append(d_o)
    core_perp = max(2, int(round(stroke_w * 1.1)))

    ink_cells: List[Tuple[int, int]] = []
    soft_cells: List[Tuple[int, int]] = []
    xing_cells: List[Tuple[int, int]] = []
    seen_ink: Set[Tuple[int, int]] = set()
    seen_soft: Set[Tuple[int, int]] = set()
    seen_xing: Set[Tuple[int, int]] = set()
    first_ink_step: Optional[int] = None
    first_soft_step: Optional[int] = None
    direct_hit: Optional[Tuple[int, float, float, int]] = None
    saw_ink_outside_own = False
    saw_ink_on_ray = False
    steps_outside_own = 0
    crossed_xing = False
    ink_px_ref = cf.ink_px
    solid_bin_ref = cf.solid_bin
    has_neural_outline = cf.p_outline is not None
    probe_h_only = has_neural_outline and abs(ox) > 0.90 and abs(oy) < 0.15
    probe_v_only = has_neural_outline and abs(oy) > 0.90 and abs(ox) < 0.15

    for step in range(-2, max_step_out + 1):
        cx_s = px_f + ox * step
        cy_s = py_f + oy * step
        cxi, cyi = int(round(cx_s)), int(round(cy_s))
        if not (0 <= cxi < w and 0 <= cyi < h):
            if step >= 2:
                break
            continue

        oc_c = int(comp_owner[cyi, cxi])
        if step >= 0 and _px_has_wire_ink(cxi, cyi, ink_px_ref, solid_bin_ref, has_neural_outline):
            saw_ink_on_ray = True
        if step >= 0 and oc_c >= 0 and oc_c != c_idx:
            if (
                saw_ink_outside_own
                or (steps_outside_own <= 2 and saw_ink_on_ray)
                or (step <= 6 and saw_ink_on_ray)
            ):
                direct_hit = (oc_c, float(cxi), float(cyi), max(0, step))
            break
        if step >= 0 and oc_c == -1:
            steps_outside_own += 1
            if _px_has_wire_ink(cxi, cyi, ink_px_ref, solid_bin_ref, has_neural_outline):
                saw_ink_outside_own = True

        rc_r, rc_c = px_to_lat(cx_s, cy_s, stride, lh, lw)
        if step >= 1 and no_sw[rc_r, rc_c]:
            if ink_cells:
                break
            crossed_xing = True
            first_ink_step = _collect_crossing_exit_cells(
                cx_s, cy_s, ox, oy, step, cf, comp_owner, blocked_lat, seen_xing, xing_cells, first_ink_step
            )
            continue

        found_core_this_step = False
        for off in offs_ordered:
            if found_core_this_step and abs(off) > core_perp:
                break
            if crossed_xing and abs(off) > 1:
                break
            sx_i = int(round(cx_s - oy * off))
            sy_i = int(round(cy_s + ox * off))
            if not (0 <= sx_i < w and 0 <= sy_i < h):
                continue
            oc = int(comp_owner[sy_i, sx_i])
            if oc >= 0:
                if (
                    oc != c_idx
                    and direct_hit is None
                    and abs(off) <= 2
                    and step >= 0
                    and (
                        saw_ink_outside_own
                        or (steps_outside_own <= 2 and saw_ink_on_ray)
                        or (step <= 6 and saw_ink_on_ray)
                    )
                ):
                    direct_hit = (oc, float(sx_i), float(sy_i), max(0, step))
                continue
            if abs(off) <= 2 and step >= 0 and _px_has_wire_ink(
                sx_i, sy_i, ink_px_ref, solid_bin_ref, has_neural_outline
            ):
                saw_ink_outside_own = True
                saw_ink_on_ray = True
            r, c = px_to_lat(sx_i, sy_i, stride, lh, lw)
            if cf.comp_body_lat[r, c] or blocked_lat[r, c] or no_sw[r, c]:
                continue
            if (probe_h_only and cf.cost_h[r, c] >= 100.0) or (probe_v_only and cf.cost_v[r, c] >= 100.0):
                continue
            if cf.ink_support[r, c] >= 0.25:
                saw_ink_outside_own = True
                if abs(off) <= core_perp:
                    found_core_this_step = True
                if (r, c) not in seen_ink:
                    seen_ink.add((r, c))
                    ink_cells.append((r, c))
                    if first_ink_step is None:
                        first_ink_step = max(0, step)
            elif min_hv[r, c] <= 26.0 and not crossed_xing:
                if (r, c) not in seen_soft:
                    seen_soft.add((r, c))
                    soft_cells.append((r, c))
                    if first_soft_step is None:
                        first_soft_step = max(0, step)

        if first_ink_step is not None and ink_cells and step >= first_ink_step + max(1, stride):
            break

    if ink_cells:
        if crossed_xing and xing_cells:
            comb = list(dict.fromkeys(xing_cells[:4] + ink_cells[:3]))
            return comb, direct_hit, int(first_ink_step or 0), True
        return ink_cells[:5], direct_hit, int(first_ink_step or 0), False
    if xing_cells:
        return xing_cells[:4], direct_hit, int(first_ink_step or 0), True
    if soft_cells:
        return soft_cells[:3], direct_hit, int(first_soft_step or 0), False
    return [], direct_hit, max_step_out, False


# ---------------------------------------------------------------------------
# Per-Kind Terminal Seeders
# ---------------------------------------------------------------------------


def _continuing_wire_len(
    cells_chk: Sequence[Tuple[int, int]],
    d_ox: float,
    d_oy: float,
    cf: WireCostField,
    blocked_lat: np.ndarray,
) -> int:
    """Count outward lattice steps with continuing ink so a 1-cell circle-edge speck
    never preempts a true continuing inline/vertical transistor lead.
    """
    if not cells_chk:
        return 0
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    r_s, c_s = cells_chk[0]
    sx0, sy0 = lat_to_px(r_s, c_s, stride, h, w)
    run_ok = 0
    for k_st in range(1, 7):
        nx_p = sx0 + d_ox * (k_st * stride)
        ny_p = sy0 + d_oy * (k_st * stride)
        if not (0 <= nx_p < w and 0 <= ny_p < h):
            break
        r_n, c_n = px_to_lat(nx_p, ny_p, stride, lh, lw)
        if cf.comp_body_lat[r_n, c_n] or blocked_lat[r_n, c_n]:
            break
        if cf.ink_support[r_n, c_n] >= 0.25:
            run_ok += 1
        else:
            break
    return run_ok


def _seed_ext_port_terminal(
    c_idx: int,
    el: Element,
    ext_port_infos: Sequence[Tuple[int, float, float, float]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    solid_bin: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    stroke_w: float,
) -> Optional[_Terminal]:
    """Seed one ``ext_port`` element while preventing adjacent header posts from stealing seeds."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    _, _, bw, bh = el.bbox
    port0 = el.pins[0] if el.pins else None
    px_f = float(port0.x) if (port0 is not None and port0.x is not None) else float(el.cx)
    py_f = float(port0.y) if (port0 is not None and port0.y is not None) else float(el.cy)
    is_vis = port0 is not None and port0.source in ("vision", "fused")
    rad_ep = max(6.0, float(el.extras.get("radius") or 0.5 * max(bw, bh)))
    step_out = max(12, int(math.ceil(rad_ep)) + max(6, int(round(stroke_w * 2.5))))
    perp_ep = max(3, min(6, int(round(max(stroke_w * 1.4, rad_ep * 0.30)))))
    other_eps = [(ox_e, oy_e, or_e) for ci_e, ox_e, oy_e, or_e in ext_port_infos if ci_e != c_idx]

    def _cell_too_close_to_other_ep(rc: Tuple[int, int]) -> bool:
        cx_l, cy_l = lat_to_px(rc[0], rc[1], stride, h, w)
        d_self = math.hypot(cx_l - el.cx, cy_l - el.cy)
        for ox_e, oy_e, or_e in other_eps:
            d_oth = math.hypot(cx_l - ox_e, cy_l - oy_e)
            if d_oth <= or_e + max(4.0, stroke_w * 1.5) or d_oth < d_self - 2.0:
                return True
        return False

    port_kind_ep = str(el.extras.get("port_kind") or "")
    cxi_ep = max(0, min(w - 1, int(round(el.cx))))
    cyi_ep = max(0, min(h - 1, int(round(el.cy))))
    center_is_hollow = (
        port_kind_ep in ("terminal_post", "square_pad")
        and rad_ep >= 6.0
        and not np.any(
            solid_bin[max(0, cyi_ep - 1) : min(h, cyi_ep + 2), max(0, cxi_ep - 1) : min(w, cxi_ep + 2)] > 0
        )
    )

    ep_cells: List[Tuple[int, int]] = []
    ep_seen: Set[Tuple[int, int]] = set()
    if not center_is_hollow:
        for cx_chk, cy_chk in ((px_f, py_f), (el.cx, el.cy)):
            r0, c0 = px_to_lat(cx_chk, cy_chk, stride, lh, lw)
            if (
                not cf.comp_body_lat[r0, c0]
                and not blocked_lat[r0, c0]
                and not no_sw[r0, c0]
                and cf.ink_support[r0, c0] >= 0.25
                and not _cell_too_close_to_other_ep((r0, c0))
            ):
                if (r0, c0) not in ep_seen:
                    ep_seen.add((r0, c0))
                    ep_cells.append((r0, c0))
    for ox, oy in _DIR_VECS.values():
        eff_step = step_out
        for ox_e, oy_e, or_e in other_eps:
            proj = (ox_e - el.cx) * ox + (oy_e - el.cy) * oy
            perp = abs(-(ox_e - el.cx) * oy + (oy_e - el.cy) * ox)
            if proj > 0.0 and perp <= max(rad_ep, or_e) + 12.0:
                eff_step = min(eff_step, max(4, int(math.floor(proj - or_e - 4.0))))
        if center_is_hollow:
            rim_off = max(0.0, min(rad_ep - max(2.0, stroke_w), float(eff_step - 4)))
        else:
            rim_off = 0.0
        sx_ep = el.cx + ox * rim_off
        sy_ep = el.cy + oy * rim_off
        rem_step = max(4, eff_step - int(math.floor(rim_off)))
        cells_d, _, _, _ = _probe_port_exit_cells(
            sx_ep, sy_ep, ox, oy, rem_step, perp_ep, c_idx, cf, comp_owner, blocked_lat, stroke_w
        )
        if not cells_d and math.hypot(px_f - el.cx, py_f - el.cy) >= 2.0:
            cells_d, _, _, _ = _probe_port_exit_cells(
                px_f, py_f, ox, oy, eff_step, perp_ep, c_idx, cf, comp_owner, blocked_lat, stroke_w
            )
        for rc in cells_d:
            if rc not in ep_seen and not no_sw[rc[0], rc[1]] and not _cell_too_close_to_other_ep(rc):
                ep_seen.add(rc)
                ep_cells.append(rc)
    if not ep_cells:
        return None
    return _Terminal(
        tid=-1,
        kind="ext_port",
        x=px_f,
        y=py_f,
        seed_cells=ep_cells,
        comp_idx=c_idx,
        port_name="1",
        side="C",
        dist=0,
        from_keypoint=is_vis,
    )


def _seed_component_keypoint_ports(
    c_idx: int,
    el: Element,
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
    base_step_out: int,
    perp_half: int,
    cf: WireCostField,
    comp_owner: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    stroke_w: float,
    add_term: Callable[[_Terminal], int],
    direct_bridges: List[_DirectBridge],
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Seed all declared ports/keypoints on a single component."""
    _, _, bw, bh = el.bbox
    kp_seeded_pts: List[Tuple[float, float]] = []
    tr_weak_kps: List[Tuple[float, float]] = []

    for port in el.pins:
        if port.x is None or port.y is None:
            continue
        px_f = float(port.x)
        py_f = float(port.y)
        pname = port.name
        pside = port.side
        is_vis = port.source == "vision"
        uniq_dirs = _port_probe_directions(el, port, is_transistor, tr_ctrl_side)
        is_ind_tap = el.comp_type in ("ind", "ind_tapped") and (
            bool(port.is_middle_tap)
            or str(pname or "").strip().lower().startswith("tap")
            or str(pname or "").strip().upper() == "CT"
        )

        best_cells: List[Tuple[int, int]] = []
        best_hit: Optional[Tuple[int, float, float, int]] = None
        best_step = 999
        best_dir = uniq_dirs[0]
        best_lock_axis = False
        best_dir_score = -1
        best_cont_len = 0

        for ox, oy in uniq_dirs:
            if is_transistor:
                max_step = _transistor_max_step_out(el.bbox, px_f, py_f, ox, oy, base_step_out, stroke_w)
            elif is_ind_tap:
                max_step = max(base_step_out, int(round(0.75 * min(bw, bh))) + 12)
            else:
                max_step = base_step_out
            cells_d, hit_d, step_d, lock_d = _probe_port_exit_cells(
                px_f, py_f, ox, oy, max_step, perp_half, c_idx, cf, comp_owner, blocked_lat, stroke_w
            )
            has_strong = any(cf.ink_support[r, c] >= 0.25 for r, c in cells_d)
            if cells_d and has_strong:
                if not is_transistor:
                    best_cells = cells_d
                    best_hit = hit_d
                    best_step = step_d
                    best_dir = (ox, oy)
                    best_lock_axis = lock_d
                    break
                cont_len = _continuing_wire_len(cells_d, ox, oy, cf, blocked_lat)
                dir_sc = cont_len * 10 + min(4, len(cells_d))
                if cont_len >= 2:
                    best_cells = cells_d
                    best_hit = hit_d
                    best_step = step_d
                    best_dir = (ox, oy)
                    best_lock_axis = lock_d
                    best_dir_score = dir_sc
                    best_cont_len = cont_len
                    break
                if dir_sc > best_dir_score:
                    best_cells = cells_d
                    best_hit = hit_d
                    best_step = step_d
                    best_dir = (ox, oy)
                    best_lock_axis = lock_d
                    best_dir_score = dir_sc
                    best_cont_len = cont_len
            if cells_d and not best_cells:
                best_cells = cells_d
                best_step = step_d
                best_dir = (ox, oy)
                best_lock_axis = lock_d
            if hit_d is not None and best_hit is None:
                best_hit = hit_d

        if best_cells:
            seed_layer: Optional[int] = None
            if best_lock_axis or any(no_sw[r, c] for r, c in best_cells):
                seed_layer = 0 if abs(best_dir[0]) >= abs(best_dir[1]) else 1
            tid = add_term(
                _Terminal(
                    tid=-1,
                    kind="pin",
                    x=px_f,
                    y=py_f,
                    seed_cells=best_cells,
                    seed_layer=seed_layer,
                    comp_idx=c_idx,
                    port_name=pname,
                    side=pside,
                    dist=best_step,
                    from_keypoint=is_vis,
                )
            )
            kp_seeded_pts.append((px_f, py_f))
            if is_transistor and best_cont_len < 2 and best_hit is None:
                tr_weak_kps.append((px_f, py_f))
            if best_hit is not None:
                oc, ox_h, oy_h, d_st = best_hit
                direct_bridges.append(_DirectBridge(tid, oc, ox_h, oy_h, d_st))
        elif best_hit is not None:
            tid = add_term(
                _Terminal(
                    tid=-1,
                    kind="pin",
                    x=px_f,
                    y=py_f,
                    seed_cells=[],
                    comp_idx=c_idx,
                    port_name=pname,
                    side=pside,
                    dist=best_hit[3],
                    from_keypoint=is_vis,
                )
            )
            kp_seeded_pts.append((px_f, py_f))
            oc, ox_h, oy_h, d_st = best_hit
            direct_bridges.append(_DirectBridge(tid, oc, ox_h, oy_h, d_st))

    return kp_seeded_pts, tr_weak_kps


def _find_smeared_rim_exit_cell(
    rim_x: float,
    rim_y: float,
    c_idx: int,
    el: Element,
    cf: WireCostField,
    comp_owner: np.ndarray,
    ink_px: np.ndarray,
    blocked_px: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
) -> Optional[Tuple[int, int]]:
    """Step outward along cardinal bbox-normal directions (then radial fallback) when
    ``comp_body_lat`` smeared a rim contact cell at stride 3..4.
    """
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    bx, by, bw, bh = el.bbox

    out_dirs_rim: List[Tuple[float, float]] = []
    if rim_x <= bx + max(4.0, 0.18 * bw):
        out_dirs_rim.append((-1.0, 0.0))
    elif rim_x >= bx + bw - max(4.0, 0.18 * bw):
        out_dirs_rim.append((1.0, 0.0))
    if rim_y <= by + max(4.0, 0.18 * bh):
        out_dirs_rim.append((0.0, -1.0))
    elif rim_y >= by + bh - max(4.0, 0.18 * bh):
        out_dirs_rim.append((0.0, 1.0))
    dx_r, dy_r = rim_x - el.cx, rim_y - el.cy
    dl = math.hypot(dx_r, dy_r) or 1.0
    out_dirs_rim.append((dx_r / dl, dy_r / dl))

    max_rim_st = stride * 3 + 2
    for ux_r, uy_r in out_dirs_rim:
        saw_path_ink = False
        for st in range(1, max_rim_st + 1):
            sx_r = int(round(rim_x + ux_r * st))
            sy_r = int(round(rim_y + uy_r * st))
            if not (0 <= sx_r < w and 0 <= sy_r < h):
                break
            oc_r = int(comp_owner[sy_r, sx_r])
            if oc_r >= 0 and oc_r != c_idx:
                break
            if oc_r == c_idx:
                continue
            has_st_ink = False
            for p_off in (0, -1, 1):
                px_o = max(0, min(w - 1, int(round(sx_r - uy_r * p_off))))
                py_o = max(0, min(h - 1, int(round(sy_r + ux_r * p_off))))
                if float(ink_px[py_o, px_o]) >= 0.25 and not blocked_px[py_o, px_o]:
                    has_st_ink = True
                    break
            if has_st_ink:
                saw_path_ink = True
            elif st >= 2 and not saw_path_ink:
                break
            r, c = px_to_lat(sx_r, sy_r, stride, lh, lw)
            if (
                not cf.comp_body_lat[r, c]
                and not blocked_lat[r, c]
                and not no_sw[r, c]
                and cf.ink_support[r, c] >= 0.25
                and saw_path_ink
            ):
                return (r, c)
    return None


def _seed_component_rim_fallbacks(
    c_idx: int,
    el: Element,
    el_mask: _MaskLike,
    is_2pin: bool,
    is_coil: bool,
    is_transistor: bool,
    two_pin_is_horiz: Dict[int, bool],
    kp_seeded_pts: Sequence[Tuple[float, float]],
    tr_weak_kps: Sequence[Tuple[float, float]],
    terminals: Sequence[_Terminal],
    cf: WireCostField,
    comp_owner: np.ndarray,
    ink_px: np.ndarray,
    blocked_px: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    stroke_w: float,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed rim contact blobs for multi-pin parts, coils, crystals, varres, or uncovered ports."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    bx, by, bw, bh = el.bbox
    expected_min = 2 if is_2pin else 3
    tr_ring = (el.polarity.body_ring if el.polarity is not None else None) if is_transistor else None
    needs_rim = (
        el.comp_type in ("opamp", "opamp2", "ic", "crystal", "varres")
        or is_coil
        or (is_transistor and (len(kp_seeded_pts) < 3 or bool(tr_weak_kps)))
        or _is_tapped_coil(el)
        or len(kp_seeded_pts) < max(expected_min, len(el.pins))
    )
    if not needs_rim:
        return

    tr_target_kps: List[Tuple[float, float]] = list(tr_weak_kps)
    tr_has_all3_high_conf = False
    if is_transistor and len(el.pins) >= 3:
        hc_ports = [
            p
            for p in el.pins
            if p.x is not None
            and p.y is not None
            and (1.0 if p.conf is None else float(p.conf)) >= 0.70
        ]
        if len(hc_ports) >= 3:
            tr_has_all3_high_conf = True
            for p in hc_ports:
                px_u, py_u = float(p.x), float(p.y)
                if not any(math.hypot(px_u - kx, py_u - ky) <= 3.0 for kx, ky in kp_seeded_pts):
                    tr_target_kps.append((px_u, py_u))

    pad_roi = 18 if el.comp_type == "ic" else (12 if is_transistor else 8)
    rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
    rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
    sub_m = el_mask[ry0:ry1, rx0:rx1]
    walk_sub = (
        (ink_px[ry0:ry1, rx0:rx1] >= 0.30)
        & (~blocked_px[ry0:ry1, rx0:rx1])
        & (comp_owner[ry0:ry1, rx0:rx1] == -1)
    )
    rim_mask = (cv2.dilate(sub_m, _K5) > 0) & (sub_m == 0)
    rim_ink = rim_mask & walk_sub
    if not np.any(rim_ink):
        rim_mask = (cv2.dilate(sub_m, _K9) > 0) & (sub_m == 0)
        rim_ink = rim_mask & walk_sub
    if not np.any(rim_ink):
        return

    dup_r = max(7.0, stroke_w * 2.5)
    el_is_horiz = two_pin_is_horiz.get(c_idx, False)
    kp_seed_px_pts: List[Tuple[float, float]] = list(kp_seeded_pts)
    if is_transistor:
        for t_prev in terminals:
            if t_prev.comp_idx == c_idx and t_prev.seed_cells:
                kp_seed_px_pts.append(lat_to_px(t_prev.seed_cells[0][0], t_prev.seed_cells[0][1], stride, h, w))

    n_b, b_lbls, _, b_cents = cv2.connectedComponentsWithStats(rim_ink.astype(np.uint8), connectivity=8)
    for bi in range(1, n_b):
        ys_b, xs_b = np.nonzero(b_lbls == bi)
        if ys_b.size < 2:
            continue
        rim_x = float(b_cents[bi][0]) + rx0
        rim_y = float(b_cents[bi][1]) + ry0
        rim_side: Optional[str] = None
        if is_transistor and tr_ring is not None and len(tr_ring) >= 4:
            rcx_t, rcy_t, r_rad_t, r_dr_t = (
                float(tr_ring[0]),
                float(tr_ring[1]),
                float(tr_ring[2]),
                float(tr_ring[3]),
            )
            tr_sz_t = float(max(1, min(bw, bh)))
            d_ring_t = math.hypot(rim_x - rcx_t, rim_y - rcy_t)
            if not (0.75 * r_rad_t <= d_ring_t <= max(1.18 * (r_rad_t + r_dr_t), 0.52 * tr_sz_t + 14.0)):
                continue
        if is_transistor and tr_has_all3_high_conf and tr_target_kps:
            max_kp_d = max(24.0, 0.55 * float(max(bw, bh)))
            if not any(math.hypot(rim_x - ux, rim_y - uy) <= max_kp_d for ux, uy in tr_target_kps):
                continue
        if is_2pin and not is_coil:
            if el_is_horiz:
                if abs(rim_y - el.cy) > max(4.0, bh * 0.42):
                    continue
                rim_side = "L" if rim_x < el.cx else "R"
            else:
                if abs(rim_x - el.cx) > max(4.0, bw * 0.42):
                    continue
                rim_side = "T" if rim_y < el.cy else "B"
        elif is_2pin and is_coil:
            if el_is_horiz:
                if (bx + bw * 0.25) < rim_x < (bx + bw * 0.75) and abs(rim_y - el.cy) > max(4.0, bh * 0.42):
                    continue
            else:
                if (by + bh * 0.25) < rim_y < (by + bh * 0.75) and abs(rim_x - el.cx) > max(4.0, bw * 0.42):
                    continue
        if any(math.hypot(rim_x - kx, rim_y - ky) <= dup_r for kx, ky in kp_seed_px_pts):
            continue

        rim_cells: List[Tuple[int, int]] = []
        rim_seen: Set[Tuple[int, int]] = set()
        for yy, xx in zip(ys_b, xs_b):
            r, c = px_to_lat(int(xx + rx0), int(yy + ry0), stride, lh, lw)
            if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and not no_sw[r, c] and (r, c) not in rim_seen:
                rim_seen.add((r, c))
                rim_cells.append((r, c))
        if not rim_cells:
            found_rc = _find_smeared_rim_exit_cell(
                rim_x, rim_y, c_idx, el, cf, comp_owner, ink_px, blocked_px, blocked_lat, no_sw
            )
            if found_rc is not None:
                rim_cells.append(found_rc)
        if rim_cells:
            add_term(
                _Terminal(
                    tid=-1,
                    kind="pin",
                    x=rim_x,
                    y=rim_y,
                    seed_cells=rim_cells[:6],
                    comp_idx=c_idx,
                    port_name=None,
                    side=rim_side,
                    dist=1,
                    from_keypoint=False,
                )
            )


def _seed_ground_terminals(
    valid_gnds: Sequence[Element],
    cf: WireCostField,
    comp_owner: np.ndarray,
    ink_px: np.ndarray,
    blocked_px: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    stroke_w: float,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed valid ground symbols (kept distinct during tracing so ground bus wires are emitted)."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    for g_idx, g in enumerate(valid_gnds):
        tx, ty = _gnd_anchor_px(g)
        r_g = max(6, int(round(stroke_w * 2.5)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        sub_g = (
            (ink_px[y0_g:y1_g, x0_g:x1_g] >= 0.25)
            & (~blocked_px[y0_g:y1_g, x0_g:x1_g])
            & (comp_owner[y0_g:y1_g, x0_g:x1_g] == -1)
        )
        ys_g, xs_g = np.nonzero(sub_g)
        g_cells: List[Tuple[int, int]] = []
        g_seen: Set[Tuple[int, int]] = set()
        for yy, xx in zip(ys_g, xs_g):
            r, c = px_to_lat(int(xx + x0_g), int(yy + y0_g), stride, lh, lw)
            if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and not no_sw[r, c] and (r, c) not in g_seen:
                g_seen.add((r, c))
                g_cells.append((r, c))
        if not g_cells:
            for step in range(1, max(12, int(round(stroke_w * 4.5))) + 1):
                r, c = px_to_lat(tx, max(0, ty - step), stride, lh, lw)
                if (
                    not cf.comp_body_lat[r, c]
                    and not blocked_lat[r, c]
                    and not no_sw[r, c]
                    and cf.ink_support[r, c] >= 0.25
                ):
                    g_cells.append((r, c))
                    break
        if g_cells:
            add_term(
                _Terminal(
                    tid=-1,
                    kind="gnd",
                    x=float(tx),
                    y=float(ty),
                    seed_cells=g_cells[:6],
                    gnd_idx=g_idx,
                )
            )


def _seed_net_flag_terminals(
    net_flags: Sequence[Dict[str, Any]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    solid_bin: np.ndarray,
    text_box_px: np.ndarray,
    blocked_px: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed net flags on the single nearest clear wire-ink cell within <= 24px."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    flag_wire_px = (cf.ink_px >= 0.45) if cf.ink_px is not None else (solid_bin > 0)
    for nf_idx, nf in enumerate(net_flags):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        r_f = 24
        x0_f, x1_f = max(0, int(round(fx)) - r_f), min(w, int(round(fx)) + r_f + 1)
        y0_f, y1_f = max(0, int(round(fy)) - r_f), min(h, int(round(fy)) + r_f + 1)
        base_f = (
            flag_wire_px[y0_f:y1_f, x0_f:x1_f]
            & (~blocked_px[y0_f:y1_f, x0_f:x1_f])
            & (comp_owner[y0_f:y1_f, x0_f:x1_f] == -1)
        )
        sub_f = base_f & (~text_box_px[y0_f:y1_f, x0_f:x1_f])
        if not np.any(sub_f):
            sub_f = base_f
        if not np.any(sub_f):
            continue
        ys_f, xs_f = np.nonzero(sub_f)
        pxs = xs_f.astype(np.float32) + x0_f
        pys = ys_f.astype(np.float32) + y0_f
        d2 = (pxs - fx) ** 2 + (pys - fy) ** 2
        order = np.argsort(d2)
        best_rc: Optional[Tuple[int, int]] = None
        for idx_k in order[:16]:
            bx_f, by_f = float(pxs[idx_k]), float(pys[idx_k])
            r, c = px_to_lat(bx_f, by_f, stride, lh, lw)
            if cf.comp_body_lat[r, c] or blocked_lat[r, c] or no_sw[r, c] or cf.ink_support[r, c] < 0.25:
                continue
            best_rc = (r, c)
            break
        if best_rc is not None:
            add_term(
                _Terminal(
                    tid=-1,
                    kind="flag",
                    x=fx,
                    y=fy,
                    seed_cells=[best_rc],
                    flag_idx=nf_idx,
                )
            )


def _seed_border_and_seam_terminals(
    cf: WireCostField,
    comp_owner: np.ndarray,
    solid_bin: np.ndarray,
    text_box_px: np.ndarray,
    blocked_px: np.ndarray,
    blocked_lat: np.ndarray,
    no_sw: np.ndarray,
    stroke_w: float,
    promote_boundary_ports: bool,
    seam_margins_px: Optional[Tuple[int, int, int, int]],
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed tile-border and tiled-sheet seam wire exits."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    has_seams = any(m > 0 for m in (ml, mt, mr, mb))
    if not (promote_boundary_ports or has_seams):
        return

    edge_b = max(4, min(10, int(round(stroke_w * 2.5))))
    inward_d = max(8, int(round(stroke_w * 3.5)))
    perp_tol = max(3, int(round(stroke_w * 1.5)))
    wire_edge_mask = (solid_bin > 0) & (~blocked_px) & (~text_box_px) & (comp_owner == -1)
    sides_cfg = [
        ("L", ml > 0, (0, min(w, edge_b), 0, h)),
        ("R", mr > 0, (max(0, w - edge_b), w, 0, h)),
        ("T", mt > 0, (0, w, 0, min(h, edge_b))),
        ("B", mb > 0, (0, w, max(0, h - edge_b), h)),
    ]
    for bside, is_seam, (sx0, sx1, sy0, sy1) in sides_cfg:
        if not promote_boundary_ports and not is_seam:
            continue
        strip = wire_edge_mask[sy0:sy1, sx0:sx1]
        if not np.any(strip):
            continue
        n_cc, _, stats, cents = cv2.connectedComponentsWithStats(strip.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            if bside in ("L", "R") and ch > max(24, int(round(stroke_w * 8.0))):
                continue
            if bside in ("T", "B") and cw > max(24, int(round(stroke_w * 8.0))):
                continue
            cx_b = float(cents[cid][0]) + sx0
            cy_b = float(cents[cid][1]) + sy0
            if bside == "L":
                ix_in = min(w - 1, inward_d)
                ok_in = bool(
                    np.any(
                        wire_edge_mask[
                            max(0, int(cy_b) - perp_tol) : min(h, int(cy_b) + perp_tol + 1),
                            max(0, ix_in - 2) : min(w, ix_in + 3),
                        ]
                    )
                )
                ax_b, ay_b = 0.0, cy_b
            elif bside == "R":
                ix_in = max(0, w - 1 - inward_d)
                ok_in = bool(
                    np.any(
                        wire_edge_mask[
                            max(0, int(cy_b) - perp_tol) : min(h, int(cy_b) + perp_tol + 1),
                            max(0, ix_in - 2) : min(w, ix_in + 3),
                        ]
                    )
                )
                ax_b, ay_b = float(w - 1), cy_b
            elif bside == "T":
                iy_in = min(h - 1, inward_d)
                ok_in = bool(
                    np.any(
                        wire_edge_mask[
                            max(0, iy_in - 2) : min(h, iy_in + 3),
                            max(0, int(cx_b) - perp_tol) : min(w, int(cx_b) + perp_tol + 1),
                        ]
                    )
                )
                ax_b, ay_b = cx_b, 0.0
            else:
                iy_in = max(0, h - 1 - inward_d)
                ok_in = bool(
                    np.any(
                        wire_edge_mask[
                            max(0, iy_in - 2) : min(h, iy_in + 3),
                            max(0, int(cx_b) - perp_tol) : min(w, int(cx_b) + perp_tol + 1),
                        ]
                    )
                )
                ax_b, ay_b = cx_b, float(h - 1)
            if not ok_in:
                continue
            r, c = px_to_lat(cx_b, cy_b, stride, lh, lw)
            if cf.comp_body_lat[r, c] or blocked_lat[r, c] or no_sw[r, c]:
                continue
            add_term(
                _Terminal(
                    tid=-1,
                    kind="seam" if is_seam else "border",
                    x=ax_b,
                    y=ay_b,
                    seed_cells=[(r, c)],
                    seed_layer=0 if bside in ("L", "R") else 1,
                    border_side=bside,
                )
            )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def _seed_all_terminals(
    comp_elements: Sequence[Element],
    el_masks: Sequence[_MaskLike],
    two_pin_is_horiz: Dict[int, bool],
    valid_gnds: Sequence[Element],
    net_flags: Sequence[Dict[str, Any]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    *,
    promote_boundary_ports: bool = True,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[List[_Terminal], List[_DirectBridge]]:
    """Create lattice seed terminals for all pins, rim exits, ext_ports, grounds, flags, and borders."""
    h, w = cf.origin_hw
    lh, lw = cf.shape
    blocked_lat = cf.blocked_lat if cf.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
    blocked_px = cf.blocked_px if cf.blocked_px is not None else np.zeros((h, w), dtype=np.bool_)
    if cf.ink_px is not None:
        ink_px = cf.ink_px
    elif cf.solid_bin is not None:
        ink_px = (cf.solid_bin > 0).astype(np.float32)
    else:
        ink_px = cv2.resize(cf.ink_support.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    solid_bin = cf.solid_bin if cf.solid_bin is not None else (ink_px >= 0.5).astype(np.uint8) * 255
    text_box_px = cf.text_box_px if cf.text_box_px is not None else np.zeros((h, w), dtype=np.bool_)
    no_sw = (cf.p_cross > 0.5) & (cf.p_junc <= 0.5)

    terminals: List[_Terminal] = []
    direct_bridges: List[_DirectBridge] = []

    def _add_term(t: _Terminal) -> int:
        t.tid = len(terminals)
        terminals.append(t)
        return t.tid

    ext_port_infos: List[Tuple[int, float, float, float]] = [
        (
            ci_ep,
            float(el_ep.cx),
            float(el_ep.cy),
            max(6.0, float(el_ep.extras.get("radius") or 0.5 * max(el_ep.bbox[2], el_ep.bbox[3]))),
        )
        for ci_ep, el_ep in enumerate(comp_elements)
        if el_ep.comp_type == "ext_port"
    ]

    # 1. Component pins & ext_ports
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type == "ext_port":
            ep_term = _seed_ext_port_terminal(
                c_idx, el, ext_port_infos, cf, comp_owner, solid_bin, blocked_lat, no_sw, stroke_w
            )
            if ep_term is not None:
                _add_term(ep_term)
            continue

        _, _, bw, bh = el.bbox
        is_transistor = el.comp_type in _TRANSISTOR_TYPES
        tr_ctrl_side = _transistor_control_side(el) if is_transistor else None
        base_step_out = max(
            int(_spx("trace_step_out_bjt_floor" if is_transistor else "trace_step_out_floor")),
            int(round(stroke_w * _sp("trace_step_out_bjt_k" if is_transistor else "trace_step_out_k"))),
        )
        perp_half = (
            max(5, min(11, int(round(max(stroke_w * 1.8, 0.12 * max(bw, bh))))))
            if is_transistor
            else max(3, int(round(stroke_w * 1.1)))
        )

        kp_seeded_pts, tr_weak_kps = _seed_component_keypoint_ports(
            c_idx,
            el,
            is_transistor,
            tr_ctrl_side,
            base_step_out,
            perp_half,
            cf,
            comp_owner,
            blocked_lat,
            no_sw,
            stroke_w,
            _add_term,
            direct_bridges,
        )
        _seed_component_rim_fallbacks(
            c_idx,
            el,
            el_masks[c_idx],
            c_idx in two_pin_is_horiz,
            el.comp_type in ("ind", "ind_tapped"),
            is_transistor,
            two_pin_is_horiz,
            kp_seeded_pts,
            tr_weak_kps,
            terminals,
            cf,
            comp_owner,
            ink_px,
            blocked_px,
            blocked_lat,
            no_sw,
            stroke_w,
            _add_term,
        )

    # 2. Valid ground symbols
    _seed_ground_terminals(valid_gnds, cf, comp_owner, ink_px, blocked_px, blocked_lat, no_sw, stroke_w, _add_term)

    # 3. Net flags
    _seed_net_flag_terminals(
        net_flags, cf, comp_owner, solid_bin, text_box_px, blocked_px, blocked_lat, no_sw, _add_term
    )

    # 4. Tile-border / seam wire exits
    _seed_border_and_seam_terminals(
        cf,
        comp_owner,
        solid_bin,
        text_box_px,
        blocked_px,
        blocked_lat,
        no_sw,
        stroke_w,
        promote_boundary_ports,
        seam_margins_px,
        _add_term,
    )

    return terminals, direct_bridges


__all__ = [
    "_port_probe_directions",
    "_probe_port_exit_cells",
    "_seed_all_terminals",
    "_transistor_control_side",
    "_transistor_max_step_out",
]
