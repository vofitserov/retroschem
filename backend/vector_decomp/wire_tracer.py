"""
Wire Tracer: Soft-Cost 2-Layer (H/V + Diag) Pin-Seeded Graph Tracer.

Replaces V1's hard-binary morphological wire extraction (`MORPH_OPEN(min_run)` and
`<42px` OCR-box wire chopping) and multi-pass gap repair with:
  1. Unified lattice `WireCostField` (Stage 1 analytical grayscale + OCR-bridge cost;
     Stage 3 drop-in neural `wire_field.onnx` cost field via `cost_field=...`).
  2. Sparse 2-layer (H-layer, V-layer) + local 45-deg diagonal CSR graph where bare
     4-way crossings omit `(H <-> V)` layer-switch edges (physically crossing-safe!).
  3. Two-pass single-call C-level Voronoi Dijkstra (`scipy.sparse.csgraph.dijkstra`)
     + Path-Verified Kruskal MST enforcing 4 strict anti-false-short invariants
     + bounded targeted rescue for still-unconnected interior pins.
  4. Ink-centerline-snapped orthogonal polyline simplification emitting the exact
     `GraphTraceResult` contract (works identically on single tiles & full sheets).
"""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from ..common.geometry import point_to_segment_dist
from ..common.scale import param as _sp, px as _spx
from .schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .wire_schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    WireCostField,
    _CroppedMask,
    _DIR_VECS,
    _IntUnionFind,
    _MaskLike,
    _TRANSISTOR_TYPES,
    _build_component_body_masks,
    _build_dot_ink_mask,
    _fill_small_pinholes,
    _gnd_anchor_px,
    _is_global_rail_flag_name,
    _is_tapped_coil,
    _is_valid_gnd_element,
    _line_hits_mask,
    _vg_border_tracks,
    build_analytical_wire_cost_field,
    lat_to_px,
    px_to_lat,
)


# ---------------------------------------------------------------------------
# Internal Structures
# ---------------------------------------------------------------------------

_K5 = np.ones((5, 5), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


@dataclass
class _Terminal:
    """Single electrical seed terminal on the tracing lattice."""

    tid: int
    kind: str  # "pin" | "ext_port" | "gnd" | "flag" | "border" | "seam"
    x: float
    y: float
    seed_cells: List[Tuple[int, int]]
    seed_layer: Optional[int] = None  # None = both H(0) & V(1); 0 = H only; 1 = V only
    comp_idx: int = -1
    port_name: Optional[str] = None
    side: Optional[str] = None
    dist: int = 0
    from_keypoint: bool = False
    flag_idx: int = -1
    gnd_idx: int = -1
    border_side: Optional[str] = None


@dataclass
class _DirectBridge:
    """Short verified component-to-component touch where zero lattice cells separate bodies."""

    tid_a: int
    other_comp_idx: int
    other_x: float
    other_y: float
    steps: int


@dataclass
class _LatticeGraph:
    """Sparse 2-layer (H/V) + local diagonal CSR graphs over active lattice cells."""

    n_cells: int
    cell_id: np.ndarray        # (lh, lw) int32, -1 if inactive
    cell_r: np.ndarray         # (n_cells,) int32
    cell_c: np.ndarray         # (n_cells,) int32
    g_ink: csr_matrix          # (2*n_cells, 2*n_cells) pure-ink subgraph
    g_full: csr_matrix         # (2*n_cells, 2*n_cells) full soft-cost graph
    no_switch_lat: np.ndarray  # (lh, lw) bool


# ---------------------------------------------------------------------------
# Component Owner Helpers & Pin Direction Logic
# ---------------------------------------------------------------------------

def _build_comp_owner_image(h: int, w: int, el_masks: Sequence[_MaskLike]) -> np.ndarray:
    comp_owner = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        if isinstance(m, _CroppedMask):
            m.stamp_value(comp_owner, c_idx)
        else:
            comp_owner[m > 0] = c_idx
    return comp_owner


def _transistor_control_side(el: DetectedElement) -> Optional[str]:
    for pt_c in el.ports:
        if str(pt_c.get("name", "")).upper() in ("B", "G") and pt_c.get("side") in _DIR_VECS:
            return str(pt_c["side"])
    return None


def _port_probe_directions(
    el: DetectedElement,
    port: Dict[str, Any],
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
) -> List[Tuple[float, float]]:
    """Deduplicated outward probe directions for one keypoint/port."""
    px_f = float(port["x"])
    py_f = float(port["y"])
    pname = port.get("name")
    pside = port.get("side")
    exit_dir = port.get("lead_exit_dir")
    dx_o = px_f - el.cx
    dy_o = py_f - el.cy
    dlen = math.hypot(dx_o, dy_o)
    rad_vec = (dx_o / dlen, dy_o / dlen) if dlen >= 2.0 else _DIR_VECS.get(str(pside or ""), (0.0, -1.0))

    cand_dirs: List[Tuple[float, float]] = []
    is_ind_tap = el.comp_type in ("ind", "ind_tapped") and (
        bool(port.get("is_middle_tap"))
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
        # Multi-pin IC/opamp leads exit strictly along their declared box/triangle side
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


# ---------------------------------------------------------------------------
# Step 1: Terminal Seeding (Pins, Rim Fallbacks, ExtPorts, GNDs, Flags, Borders)
# ---------------------------------------------------------------------------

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
    """Step outward from `(px_f, py_f)` along `(ox, oy)` to find the first walkable
    lattice cell(s) outside `c_idx`'s body mask.

    Sweeps perpendicular offsets centerline-first (`0, -1, 1, -2, 2, ...`) so a wide
    transistor corridor never steals an unrelated wire outside a crossing zone when
    real centerline ink is already present.

    Returns `(seed_cells, direct_hit_or_None, min_hit_step, lock_axis_layer)`.
    """
    h, w = cf.origin_hw
    lh, lw = cf.shape
    stride = cf.stride
    no_sw = (cf.p_cross > 0.5) & (cf.p_junc <= 0.5)
    min_hv = np.minimum(cf.cost_h, cf.cost_v)

    # Centerline-first offset ordering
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

    def _px_has_ink(xx: int, yy: int) -> bool:
        if ink_px_ref is not None:
            if float(ink_px_ref[yy, xx]) >= 0.35:
                return True
            if has_neural_outline:
                return False
        if solid_bin_ref is not None and solid_bin_ref[yy, xx] > 0:
            return True
        return False

    for step in range(-2, max_step_out + 1):
        cx_s = px_f + ox * step
        cy_s = py_f + oy * step
        cxi, cyi = int(round(cx_s)), int(round(cy_s))
        if not (0 <= cxi < w and 0 <= cyi < h):
            if step >= 2:
                break
            continue

        oc_c = int(comp_owner[cyi, cxi])
        if step >= 0 and _px_has_ink(cxi, cyi):
            saw_ink_on_ray = True
        if step >= 0 and oc_c >= 0 and oc_c != c_idx:
            # Allow direct touch when:
            #  - pixel-level ink was seen in the gap between own body and foreign body, OR
            #  - bodies directly abut/overlap (<= 2px outside own body) with verified ray ink!
            if saw_ink_outside_own or (steps_outside_own <= 2 and saw_ink_on_ray) or (step <= 6 and saw_ink_on_ray):
                direct_hit = (oc_c, float(cxi), float(cyi), max(0, step))
            break
        if step >= 0 and oc_c == -1:
            steps_outside_own += 1
            if _px_has_ink(cxi, cyi):
                saw_ink_outside_own = True

        rc_r, rc_c = px_to_lat(cx_s, cy_s, stride, lh, lw)
        if step >= 1 and no_sw[rc_r, rc_c]:
            if ink_cells:
                break
            # Pin exits directly into a crossing zone: record single-axis crossing seed
            # on centerline (plus ±1 perpendicular cell if it carries solid wire ink so
            # stride-3/4 lattice quantization never traps a wire 1 col/row off its axis!).
            crossed_xing = True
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
                    and (saw_ink_outside_own or (steps_outside_own <= 2 and saw_ink_on_ray) or (step <= 6 and saw_ink_on_ray))
                ):
                    direct_hit = (oc, float(sx_i), float(sy_i), max(0, step))
                continue
            if abs(off) <= 2 and step >= 0 and _px_has_ink(sx_i, sy_i):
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
            # Keep both the crossing-arm seed and the far-side exit cell locked to exit axis
            comb = list(dict.fromkeys(xing_cells[:4] + ink_cells[:3]))
            return comb, direct_hit, int(first_ink_step or 0), True
        return ink_cells[:5], direct_hit, int(first_ink_step or 0), False
    if xing_cells:
        return xing_cells[:4], direct_hit, int(first_ink_step or 0), True
    if soft_cells:
        return soft_cells[:3], direct_hit, int(first_soft_step or 0), False
    return [], direct_hit, max_step_out, False


def _seed_all_terminals(
    comp_elements: Sequence[DetectedElement],
    el_masks: Sequence[_MaskLike],
    two_pin_is_horiz: Dict[int, bool],
    valid_gnds: Sequence[DetectedElement],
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
    stride = cf.stride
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

    # Pre-index all ext_port centers/radii so adjacent header posts never steal each other's seeds
    ext_port_infos: List[Tuple[int, float, float, float]] = []
    for ci_ep, el_ep in enumerate(comp_elements):
        if el_ep.comp_type == "ext_port":
            r_ep = max(6.0, float((el_ep.annotations or {}).get("radius") or 0.5 * max(el_ep.bbox[2], el_ep.bbox[3])))
            ext_port_infos.append((ci_ep, float(el_ep.cx), float(el_ep.cy), r_ep))

    # 1. Component pins & ext_ports
    for c_idx, el in enumerate(comp_elements):
        bx, by, bw, bh = el.bbox
        if el.comp_type == "ext_port":
            port0 = el.ports[0] if el.ports else {"name": "1", "x": el.cx, "y": el.cy, "side": "C"}
            px_f = float(port0.get("x", el.cx))
            py_f = float(port0.get("y", el.cy))
            is_vis = port0.get("source") in ("vision", "fused")
            rad_ep = max(6.0, float((el.annotations or {}).get("radius") or 0.5 * max(bw, bh)))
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

            port_kind_ep = str((el.annotations or {}).get("port_kind") or "")
            cxi_ep = max(0, min(w - 1, int(round(el.cx))))
            cyi_ep = max(0, min(h - 1, int(round(el.cy))))
            center_is_hollow = (
                port_kind_ep in ("terminal_post", "square_pad")
                and rad_ep >= 6.0
                and not np.any(solid_bin[max(0, cyi_ep - 1) : min(h, cyi_ep + 2), max(0, cxi_ep - 1) : min(w, cxi_ep + 2)] > 0)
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
                # Clamp reach so probe never crosses midpoint toward a neighboring ext_port
                eff_step = step_out
                for ox_e, oy_e, or_e in other_eps:
                    proj = (ox_e - el.cx) * ox + (oy_e - el.cy) * oy
                    perp = abs(-(ox_e - el.cx) * oy + (oy_e - el.cy) * ox)
                    if proj > 0.0 and perp <= max(rad_ep, or_e) + 12.0:
                        eff_step = min(eff_step, max(4, int(math.floor(proj - or_e - 4.0))))
                # For hollow terminal posts/square pads, start probing right at the rim
                # so soft neural wire probability bleeding inside the empty white interior
                # (where seam_h/seam_v is closed) cannot trap the seed before the real rim.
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
            if ep_cells:
                _add_term(
                    _Terminal(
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
                )
            continue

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

        kp_seeded_pts: List[Tuple[float, float]] = []
        tr_weak_kps: List[Tuple[float, float]] = []
        for port in el.ports:
            if "x" not in port or "y" not in port:
                continue
            px_f = float(port["x"])
            py_f = float(port["y"])
            pname = port.get("name")
            pside = port.get("side")
            is_vis = port.get("source") == "vision"
            uniq_dirs = _port_probe_directions(el, port, is_transistor, tr_ctrl_side)
            is_ind_tap = el.comp_type in ("ind", "ind_tapped") and (
                bool(port.get("is_middle_tap"))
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

            def _continuing_wire_len(cells_chk: Sequence[Tuple[int, int]], d_ox: float, d_oy: float) -> int:
                """Count outward lattice steps with continuing ink so a 1-cell circle-edge speck
                never preempts a true continuing inline/vertical transistor lead."""
                if not cells_chk:
                    return 0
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
                    cont_len = _continuing_wire_len(cells_d, ox, oy)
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
                # If seeded near/inside a crossing zone, lock strictly to the port's exit axis layer
                seed_layer: Optional[int] = None
                if best_lock_axis or any(no_sw[r, c] for r, c in best_cells):
                    seed_layer = 0 if abs(best_dir[0]) >= abs(best_dir[1]) else 1
                tid = _add_term(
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
                # Zero walkable cells between two directly touching bodies
                tid = _add_term(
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

        # Rim fallback seeding for multi-pin parts, inductors/coils (whose winding leads
        # often exit horizontally from the top/bottom ends of a vertical body), crystals,
        # varres, or uncovered ports. For transistors that already seeded all 3 vision
        # keypoints (B/C/E), skip rim scanning so adjacent passing wires never attach!
        is_2pin = c_idx in two_pin_is_horiz
        is_coil = el.comp_type in ("ind", "ind_tapped")
        expected_min = 2 if is_2pin else 3
        tr_ring = (el.annotations or {}).get("body_ring") if is_transistor else None
        needs_rim = (
            el.comp_type in ("opamp", "opamp2", "ic", "crystal", "varres")
            or is_coil
            or (is_transistor and (len(kp_seeded_pts) < 3 or bool(tr_weak_kps)))
            or _is_tapped_coil(el)
            or len(kp_seeded_pts) < max(expected_min, len(el.ports))
        )
        # Track unseeded/weak high-conf vision ports on transistors so rim walk only rescues
        # genuinely missed lead positions and never latches onto a wire passing the blank back!
        tr_target_kps: List[Tuple[float, float]] = list(tr_weak_kps)
        tr_has_all3_high_conf = False
        if is_transistor and len(el.ports) >= 3:
            hc_ports = [
                p for p in el.ports
                if "x" in p and "y" in p and float(p.get("conf", 1.0)) >= 0.70
            ]
            if len(hc_ports) >= 3:
                tr_has_all3_high_conf = True
                for p in hc_ports:
                    px_u, py_u = float(p["x"]), float(p["y"])
                    if not any(math.hypot(px_u - kx, py_u - ky) <= 3.0 for kx, ky in kp_seeded_pts):
                        tr_target_kps.append((px_u, py_u))
        if needs_rim:
            el_mask = el_masks[c_idx]
            pad_roi = 18 if el.comp_type == "ic" else (12 if is_transistor else 8)
            rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
            rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
            sub_m = el_mask[ry0:ry1, rx0:rx1]
            walk_sub = (ink_px[ry0:ry1, rx0:rx1] >= 0.30) & (~blocked_px[ry0:ry1, rx0:rx1]) & (comp_owner[ry0:ry1, rx0:rx1] == -1)
            rim_mask = (cv2.dilate(sub_m, _K5) > 0) & (sub_m == 0)
            rim_ink = rim_mask & walk_sub
            if not np.any(rim_ink):
                rim_mask = (cv2.dilate(sub_m, _K9) > 0) & (sub_m == 0)
                rim_ink = rim_mask & walk_sub
            if np.any(rim_ink):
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
                        # Coils frequently have end-winding leads exiting perpendicular to
                        # their body axis near the top/bottom (or left/right) 25% ends;
                        # only filter non-tapped mid-body stray touches!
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
                        # Boundary cell smeared by comp_body_lat (stride 3..4): step outward
                        # along cardinal bbox-normal direction(s) FIRST (so corner leads on tall
                        # coils/ICs follow their horizontal/vertical wire instead of stepping
                        # radially into white space!), then radial fallback, verifying ink!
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
                            found_rc: Optional[Tuple[int, int]] = None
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
                                # Check ±1px perpendicular ink continuity along the exit stub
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
                                if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and not no_sw[r, c] and cf.ink_support[r, c] >= 0.25 and saw_path_ink:
                                    found_rc = (r, c)
                                    break
                            if found_rc is not None:
                                rim_cells.append(found_rc)
                                break
                    if rim_cells:
                        _add_term(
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

    # 2. Valid ground symbols (kept distinct during tracing so ground bus wires are emitted!)
    for g_idx, g in enumerate(valid_gnds):
        tx, ty = _gnd_anchor_px(g)
        r_g = max(6, int(round(stroke_w * 2.5)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        sub_g = (ink_px[y0_g:y1_g, x0_g:x1_g] >= 0.25) & (~blocked_px[y0_g:y1_g, x0_g:x1_g]) & (comp_owner[y0_g:y1_g, x0_g:x1_g] == -1)
        ys_g, xs_g = np.nonzero(sub_g)
        g_cells: List[Tuple[int, int]] = []
        g_seen: Set[Tuple[int, int]] = set()
        for yy, xx in zip(ys_g, xs_g):
            r, c = px_to_lat(int(xx + x0_g), int(yy + y0_g), stride, lh, lw)
            if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and not no_sw[r, c] and (r, c) not in g_seen:
                g_seen.add((r, c))
                g_cells.append((r, c))
        if not g_cells:
            # Expand slightly upward along incoming GND lead
            for step in range(1, max(12, int(round(stroke_w * 4.5))) + 1):
                r, c = px_to_lat(tx, max(0, ty - step), stride, lh, lw)
                if not cf.comp_body_lat[r, c] and not blocked_lat[r, c] and not no_sw[r, c] and cf.ink_support[r, c] >= 0.25:
                    g_cells.append((r, c))
                    break
        if g_cells:
            _add_term(
                _Terminal(
                    tid=-1,
                    kind="gnd",
                    x=float(tx),
                    y=float(ty),
                    seed_cells=g_cells[:6],
                    gnd_idx=g_idx,
                )
            )

    # 3. Net flags (seed ONLY single nearest clear wire-ink cell within <= 24px, preferring
    #    wire ink outside text boxes so un-erased flag glyph specks never steal the seed!)
    flag_wire_px = (cf.ink_px >= 0.45) if cf.ink_px is not None else (solid_bin > 0)
    for nf_idx, nf in enumerate(net_flags):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        r_f = 24
        x0_f, x1_f = max(0, int(round(fx)) - r_f), min(w, int(round(fx)) + r_f + 1)
        y0_f, y1_f = max(0, int(round(fy)) - r_f), min(h, int(round(fy)) + r_f + 1)
        base_f = flag_wire_px[y0_f:y1_f, x0_f:x1_f] & (~blocked_px[y0_f:y1_f, x0_f:x1_f]) & (comp_owner[y0_f:y1_f, x0_f:x1_f] == -1)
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
            _add_term(
                _Terminal(
                    tid=-1,
                    kind="flag",
                    x=fx,
                    y=fy,
                    seed_cells=[best_rc],
                    flag_idx=nf_idx,
                )
            )

    # 4. Tile-border / seam wire exits (for EXT_{L,R,T,B}* and tiled-sheet seams)
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    has_seams = any(m > 0 for m in (ml, mt, mr, mb))
    if promote_boundary_ports or has_seams:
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
            n_cc, lbls, stats, cents = cv2.connectedComponentsWithStats(strip.astype(np.uint8), connectivity=8)
            for cid in range(1, n_cc):
                cw = int(stats[cid, cv2.CC_STAT_WIDTH])
                ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
                # Skip long slivers hugging the outer border itself
                if bside in ("L", "R") and ch > max(24, int(round(stroke_w * 8.0))):
                    continue
                if bside in ("T", "B") and cw > max(24, int(round(stroke_w * 8.0))):
                    continue
                cx_b = float(cents[cid][0]) + sx0
                cy_b = float(cents[cid][1]) + sy0
                # Confirm the wire genuinely extends inward perpendicular to the border
                if bside == "L":
                    ix_in = min(w - 1, inward_d)
                    ok_in = bool(np.any(wire_edge_mask[max(0, int(cy_b) - perp_tol) : min(h, int(cy_b) + perp_tol + 1), max(0, ix_in - 2) : min(w, ix_in + 3)]))
                    ax_b, ay_b = 0.0, cy_b
                elif bside == "R":
                    ix_in = max(0, w - 1 - inward_d)
                    ok_in = bool(np.any(wire_edge_mask[max(0, int(cy_b) - perp_tol) : min(h, int(cy_b) + perp_tol + 1), max(0, ix_in - 2) : min(w, ix_in + 3)]))
                    ax_b, ay_b = float(w - 1), cy_b
                elif bside == "T":
                    iy_in = min(h - 1, inward_d)
                    ok_in = bool(np.any(wire_edge_mask[max(0, iy_in - 2) : min(h, iy_in + 3), max(0, int(cx_b) - perp_tol) : min(w, int(cx_b) + perp_tol + 1)]))
                    ax_b, ay_b = cx_b, 0.0
                else:
                    iy_in = max(0, h - 1 - inward_d)
                    ok_in = bool(np.any(wire_edge_mask[max(0, iy_in - 2) : min(h, iy_in + 3), max(0, int(cx_b) - perp_tol) : min(w, int(cx_b) + perp_tol + 1)]))
                    ax_b, ay_b = cx_b, float(h - 1)
                if not ok_in:
                    continue
                r, c = px_to_lat(cx_b, cy_b, stride, lh, lw)
                if cf.comp_body_lat[r, c] or blocked_lat[r, c] or no_sw[r, c]:
                    continue
                _add_term(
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

    return terminals, direct_bridges


# ---------------------------------------------------------------------------
# Step 2: Vectorized Sparse 2-Layer (H, V) + Local Diagonal CSR Graph Builder
# ---------------------------------------------------------------------------

def _build_two_layer_csr_graphs(
    cf: WireCostField,
    terminals: Sequence[_Terminal],
) -> _LatticeGraph:
    """Build sparse 2-layer `(H, V)` + local diagonal CSR graphs (`g_ink` and `g_full`).

    - Nodes `0..N-1` = H-layer; `N..2N-1` = V-layer.
    - Layer-switch edges `(i, N+i)` are OMITTED inside bare 4-way crossing zones
      (`p_cross > 0.5` and `p_junc <= 0.5`) so crossing wires physically cannot short.
    """
    lh, lw = cf.shape
    blocked_lat = cf.blocked_lat if cf.blocked_lat is not None else np.zeros((lh, lw), dtype=np.bool_)
    min_cost = np.minimum(np.minimum(cf.cost_h, cf.cost_v), cf.cost_d)
    active = (~cf.comp_body_lat) & (~blocked_lat) & (min_cost < 50.0)

    # Guarantee every valid terminal seed cell is active
    for t in terminals:
        for r, c in t.seed_cells:
            if 0 <= r < lh and 0 <= c < lw and not cf.comp_body_lat[r, c] and not blocked_lat[r, c]:
                active[r, c] = True

    ys, xs = np.nonzero(active)
    n_cells = int(ys.size)
    cell_id = np.full((lh, lw), -1, dtype=np.int32)
    if n_cells == 0:
        empty = csr_matrix((0, 0), dtype=np.float32)
        return _LatticeGraph(0, cell_id, ys.astype(np.int32), xs.astype(np.int32), empty, empty, np.zeros((lh, lw), dtype=np.bool_))

    cell_id[ys, xs] = np.arange(n_cells, dtype=np.int32)
    cell_r = ys.astype(np.int32)
    cell_c = xs.astype(np.int32)
    no_switch_lat = (cf.p_cross > 0.5) & (cf.p_junc <= 0.5)

    u_parts: List[np.ndarray] = []
    v_parts: List[np.ndarray] = []
    w_parts: List[np.ndarray] = []
    ink_parts: List[np.ndarray] = []

    # 1. Horizontal edges on H-layer: (r, c, H) <-> (r, c+1, H)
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

    # 2. Vertical edges on V-layer: (r, c, V) <-> (r+1, c, V)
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

    # 3. Layer-switch edges: (r, c, H) <-> (r, c, V) — OMITTED where no_switch_lat!
    sw_ok = ~no_switch_lat[cell_r, cell_c]
    if np.any(sw_ok):
        sw_ids = np.nonzero(sw_ok)[0].astype(np.int32)
        sr = cell_r[sw_ids]
        sc = cell_c[sw_ids]
        pj = cf.p_junc[sr, sc]
        sup = cf.ink_support[sr, sc]
        in_txt = cf.text_mask_lat[sr, sc]

        c_sw = np.full(sw_ids.size, 3.0, dtype=np.float32)
        # High turn penalty inside erased text boxes (keeps real solid corners at 3.0!)
        c_sw[in_txt & (sup < 0.45)] = 14.0
        # High turn penalty inside white halo / blurry faint gray scan halo
        c_sw[(~in_txt) & (sup < 0.60)] = 14.0
        # Confirmed junction dot / T-junction boost
        c_sw[pj > 0.5] = 0.5

        u_parts.append(sw_ids)
        v_parts.append(sw_ids + n_cells)
        w_parts.append(c_sw)
        ink_parts.append(sup >= 0.70)

    # 4. Local diagonal edges (near BJT/FET & tilted-diode rims ONLY; forbidden inside
    #    crossing zones and OCR text boxes; requires pixel-level corner ink continuity
    #    so two close parallel H/V rails never jump diagonally across white space!)
    if lh >= 2 and lw >= 2:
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
            if np.any(md):
                # Require pixel-level 8-connected ink at the shared corner between the 2 diagonal cells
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
                    ww = (1.4142135 * 0.5 * (cd0[rs_m[keep_m], cs_m[keep_m]] + cd1[rs_m[keep_m], cs_m[keep_m]]) + 0.5).astype(np.float32)
                    s0 = cf.ink_support[r0_sl, c0_sl][rs_m[keep_m], cs_m[keep_m]]
                    s1 = cf.ink_support[r1_sl, c1_sl][rs_m[keep_m], cs_m[keep_m]]
                else:
                    uu = ud[md]
                    vv = vd[md]
                    ww = (1.4142135 * 0.5 * (cd0[md] + cd1[md]) + 0.5).astype(np.float32)
                    s0 = cf.ink_support[r0_sl, c0_sl][md]
                    s1 = cf.ink_support[r1_sl, c1_sl][md]
                is_ink = (s0 >= 0.70) & (s1 >= 0.70)
                # Add on both H and V layers so diagonal leads stay layer-consistent
                u_parts.extend([uu, uu + n_cells])
                v_parts.extend([vv, vv + n_cells])
                w_parts.extend([ww, ww])
                ink_parts.extend([is_ink, is_ink])

    n_nodes = 2 * n_cells
    if not u_parts:
        empty = csr_matrix((n_nodes, n_nodes), dtype=np.float32)
        return _LatticeGraph(n_cells, cell_id, cell_r, cell_c, empty, empty, no_switch_lat)

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    w_all = np.concatenate(w_parts)
    ink_all = np.concatenate(ink_parts)

    # Full undirected graph
    src_f = np.concatenate([u_all, v_all])
    dst_f = np.concatenate([v_all, u_all])
    dat_f = np.concatenate([w_all, w_all])
    g_full = csr_matrix((dat_f, (src_f, dst_f)), shape=(n_nodes, n_nodes), dtype=np.float32)

    # Pure-ink undirected graph (Pass 1 — zero white-halo / OCR shadowing!)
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
# Step 3: Voronoi Boundary Extraction, Path Reconstruction & 4-Invariant Verifier
# ---------------------------------------------------------------------------

def _extract_voronoi_boundary_edges(
    g: csr_matrix,
    dist: np.ndarray,
    owner: np.ndarray,
) -> List[Tuple[float, int, int, int, int]]:
    """Vectorized extraction of cross-owner edges `(total_cost, u, v, owner_u, owner_v)`."""
    n_nodes = g.shape[0]
    if n_nodes == 0 or g.nnz == 0:
        return []
    row_counts = np.diff(g.indptr)
    rows = np.repeat(np.arange(n_nodes, dtype=np.int32), row_counts)
    cols = g.indices
    weights = g.data

    # Keep only u < v to avoid duplicate undirected pairs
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
    return [
        (float(tot[k]), int(u[k]), int(v[k]), int(ou[k]), int(ov[k]))
        for k in order
    ]


def _reconstruct_node_path(
    u: int,
    v: int,
    pred: np.ndarray,
    max_hops: int = 20000,
) -> Optional[List[int]]:
    """Reconstruct `seed(u) -> ... -> u -> v -> ... -> seed(v)` via `pred[]`."""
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
    """Convert graph node IDs to `(r, c, layer)` tuples."""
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


def _orig_gray_line_continuity(
    raw_dark_px: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    perp_pad: int,
) -> Tuple[float, int]:
    """Measure `(dark_coverage, max_white_run)` along `(x1, y1) -> (x2, y2)` in `orig_gray`.

    A genuine wire crossing underneath an erased OCR text box retains continuous dark
    pixels in the original un-erased scan (`coverage >= 0.72`, `max_white_run <= 2*stroke_w`),
    whereas jumping through text glyphs hits white inter-character paper gaps!
    """
    h, w = raw_dark_px.shape[:2]
    is_h = abs(x2 - x1) >= abs(y2 - y1)
    n_st = max(2, int(round(math.hypot(x2 - x1, y2 - y1))) + 1)
    hits = 0
    cur_w = 0
    max_w = 0
    for k in range(n_st):
        t = k / float(n_st - 1)
        xi = max(0, min(w - 1, int(round(x1 + (x2 - x1) * t))))
        yi = max(0, min(h - 1, int(round(y1 + (y2 - y1) * t))))
        if is_h:
            val = float(np.max(raw_dark_px[max(0, yi - perp_pad) : min(h, yi + perp_pad + 1), xi]))
        else:
            val = float(np.max(raw_dark_px[yi, max(0, xi - perp_pad) : min(w, xi + perp_pad + 1)]))
        if val >= 0.25:
            hits += 1
            cur_w = 0
        else:
            cur_w += 1
            if cur_w > max_w:
                max_w = cur_w
    return hits / float(n_st), max_w


def _has_collinear_wire_support(
    ink_px: Optional[np.ndarray],
    x: int,
    y: int,
    dx: int,
    dy: int,
    span_px: int,
    perp_pad: int,
    h: int,
    w: int,
    min_val: float = 0.25,
) -> bool:
    """Return True if solid/faint wire ink extends along `(dx, dy)` for `span_px` from `(x, y)`."""
    if ink_px is None or span_px <= 0:
        return False
    hits = 0
    total = 0
    for k in range(1, span_px + 1):
        px = x + dx * k
        py = y + dy * k
        if not (0 <= px < w and 0 <= py < h):
            break
        total += 1
        if dy == 0:
            if float(np.max(ink_px[max(0, py - perp_pad) : min(h, py + perp_pad + 1), px])) >= min_val:
                hits += 1
        else:
            if float(np.max(ink_px[py, max(0, px - perp_pad) : min(w, px + perp_pad + 1)])) >= min_val:
                hits += 1
    return total >= max(3, span_px // 2) and (hits / float(max(1, total))) >= 0.62


def _verify_candidate_path(
    rcl_path: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    own_comps: Set[int],
    stroke_w: float,
    *,
    allow_ocr_bridge: bool,
    max_fade_gap: int,
    min_support: float = 0.55,
    endpoint_is_pin: Tuple[bool, bool] = (False, False),
    endpoint_sides: Tuple[Optional[str], Optional[str]] = (None, None),
) -> bool:
    """Enforce the 4 strict anti-false-short invariants on a reconstructed candidate path.

    1. Max consecutive non-ink gap outside OCR boxes `<= max_fade_gap`, strictly straight
       (zero mid-air turns) and collinear-ink anchored (never jumping sideways between
       parallel wires).
    2. Any gap inside an OCR box is bounded (`<= max_ocr_gap`), strictly straight (`0` turns
       inside erased OCR), AND anchored by collinear wire ink (or a pin terminal) on BOTH
       entry and exit along that exact bridge axis — so text glyphs never short adjacent
       parallel wires!
    3. Mean `ink_support` along non-OCR path pixels `>= min_support`.
    4. Zero intrusion into any foreign component's interior body mask, blocked pixels,
       or armpit corner-cutting around a bare 4-way crossing zone.
    """
    if len(rcl_path) < 2:
        return True

    h, w = cf.origin_hw
    stride = cf.stride
    ink_px = cf.ink_px
    text_box_px = cf.text_box_px
    blocked_px = cf.blocked_px

    # Detect perpendicular layer switches at the exact start/end of the path (BEFORE
    # deduplicating identical (r, c) tuples!). In Pass 2, a bridge that immediately turns
    # 90 degrees off the side of one unbroken Pass-1 wire AND turns 90 degrees into the
    # side of another unbroken Pass-1 wire is a classic sideways text/faint-gray short!
    sw_start = (
        len(rcl_path) >= 2
        and rcl_path[0][0] == rcl_path[1][0]
        and rcl_path[0][1] == rcl_path[1][1]
        and rcl_path[0][2] != rcl_path[1][2]
    )
    sw_end = (
        len(rcl_path) >= 2
        and rcl_path[-2][0] == rcl_path[-1][0]
        and rcl_path[-2][1] == rcl_path[-1][1]
        and rcl_path[-2][2] != rcl_path[-1][2]
    )
    if allow_ocr_bridge and sw_start and sw_end and not (endpoint_is_pin[0] or endpoint_is_pin[1]):
        # Two mid-wire Pass-1 seeds connected by stepping 90 deg off BOTH wires:
        # ONLY allow if EVERY lattice cell along the bridge is solid dark binary ink (>= 0.90)
        # and outside OCR boxes (never via erased OCR or faint gray text/shading!).
        if any(cf.ink_support[r, c] < 0.90 or cf.text_mask_lat[r, c] for r, c, _ in rcl_path):
            return False

    # Deduplicate consecutive identical (r, c) (layer switches)
    cells: List[Tuple[int, int, int]] = [rcl_path[0]]
    for pt in rcl_path[1:]:
        if pt[0] != cells[-1][0] or pt[1] != cells[-1][1]:
            cells.append(pt)
        else:
            cells[-1] = pt

    # Invariant 1a: Explicit white-seam guard! When two adjacent dark lattice cells
    # are separated by a >= 1px white gap on the cell seam (`seam_cost >= 20.0`) outside
    # OCR boxes (e.g. closely spaced parallel wires or rotary-switch contacts), NEVER
    # step across the seam unless:
    # (a) collinear wire ink extends along the step axis on BOTH sides (or exits straight
    #     out of a pin on that exact axis), AND
    # (b) when `orig_gray` is available, the seam boundary itself is NOT pure white paper
    #     (`raw_dark_px < 0.15`), so intentional insulating gaps between switch contacts
    #     or parallel rails never short!
    raw_dark_px_seam = cf.raw_dark_px
    if len(cells) >= 2 and (cf.seam_h_cost is not None or cf.seam_v_cost is not None):
        seam_span = max(7, int(round(stroke_w * 2.5)))
        seam_perp = max(1, int(round(stroke_w * 0.50)))
        for k_s in range(len(cells) - 1):
            r0, c0, _ = cells[k_s]
            r1, c1, _ = cells[k_s + 1]
            if cf.text_mask_lat[r0, c0] or cf.text_mask_lat[r1, c1]:
                continue
            sc_val = 0.0
            if r0 == r1 and abs(c1 - c0) == 1 and cf.seam_h_cost is not None:
                sc_val = float(cf.seam_h_cost[r0, min(c0, c1)])
            elif c0 == c1 and abs(r1 - r0) == 1 and cf.seam_v_cost is not None:
                sc_val = float(cf.seam_v_cost[min(r0, r1), c0])
            if sc_val >= 4.0 and cf.ink_support[r0, c0] >= 0.70 and cf.ink_support[r1, c1] >= 0.70:
                if sc_val >= 20.0 and raw_dark_px_seam is not None:
                    # Reject if an intentional >= 2px pure-white gap (max raw_dark < 0.14 across
                    # the entire seam width, e.g. rotary-switch contact gap or parallel wires)
                    # divides the two cells, while allowing 1px anti-alias pinholes with ±1px skew!
                    if r0 == r1:
                        xb_s = min(c0, c1) * stride + stride
                        yb0, yb1 = max(0, r0 * stride - 1), min(h, (r0 + 1) * stride + 1)
                        xs_lo, xs_hi = max(0, xb_s - 2), min(w, xb_s + 2)
                        if xs_hi > xs_lo and yb1 > yb0:
                            col_max = np.max(raw_dark_px_seam[yb0:yb1, xs_lo:xs_hi], axis=0)
                            if int(np.sum(col_max < 0.14)) >= 2:
                                return False
                    else:
                        yb_s = min(r0, r1) * stride + stride
                        xb0, xb1 = max(0, c0 * stride - 1), min(w, (c0 + 1) * stride + 1)
                        ys_lo, ys_hi = max(0, yb_s - 2), min(h, yb_s + 2)
                        if ys_hi > ys_lo and xb1 > xb0:
                            row_max = np.max(raw_dark_px_seam[ys_lo:ys_hi, xb0:xb1], axis=1)
                            if int(np.sum(row_max < 0.14)) >= 2:
                                return False
                x_a, y_a = lat_to_px(r0, c0, stride, h, w)
                x_b, y_b = lat_to_px(r1, c1, stride, h, w)
                dx_s = 1 if c1 > c0 else (-1 if c1 < c0 else 0)
                dy_s = 1 if r1 > r0 else (-1 if r1 < r0 else 0)
                pin0_s = k_s <= 1 and endpoint_is_pin[0] and (
                    (dx_s != 0 and endpoint_sides[0] in ("L", "R"))
                    or (dy_s != 0 and endpoint_sides[0] in ("T", "B"))
                )
                pin1_s = k_s >= len(cells) - 2 and endpoint_is_pin[1] and (
                    (dx_s != 0 and endpoint_sides[1] in ("L", "R"))
                    or (dy_s != 0 and endpoint_sides[1] in ("T", "B"))
                )
                ok_s0 = pin0_s or _has_collinear_wire_support(
                    ink_px, int(round(x_a)), int(round(y_a)), -dx_s, -dy_s, seam_span, seam_perp, h, w, min_val=0.70
                )
                ok_s1 = pin1_s or _has_collinear_wire_support(
                    ink_px, int(round(x_b)), int(round(y_b)), dx_s, dy_s, seam_span, seam_perp, h, w, min_val=0.70
                )
                if not (ok_s0 and ok_s1):
                    # Allow a 1px anti-alias pinch right at a genuine 90-degree L-corner
                    # (never two parallel rails, since one leg MUST run collinearly straight
                    # into the corner AND the other leg turns 90 deg within <= 2 cells along
                    # solid wire ink, with zero >= 2px pure-white gap already enforced above!).
                    corner_ok = False
                    if ok_s1 and (not ok_s0):
                        for off_k in (1, 2):
                            if k_s - off_k < 0:
                                break
                            r_cur_c, c_cur_c, _ = cells[k_s - off_k + 1]
                            rp, cp, _ = cells[k_s - off_k]
                            in_dx = 1 if cp > c_cur_c else (-1 if cp < c_cur_c else 0)
                            in_dy = 1 if rp > r_cur_c else (-1 if rp < r_cur_c else 0)
                            if (in_dx != 0) != (dx_s != 0) and (in_dy != 0) != (dy_s != 0):
                                xc_a, yc_a = lat_to_px(r_cur_c, c_cur_c, stride, h, w)
                                if _has_collinear_wire_support(
                                    ink_px, int(round(xc_a)), int(round(yc_a)), in_dx, in_dy, seam_span, seam_perp, h, w, min_val=0.70
                                ):
                                    corner_ok = True
                                    break
                    elif ok_s0 and (not ok_s1):
                        for off_k in (1, 2):
                            if k_s + 1 + off_k >= len(cells):
                                break
                            r_cur_c, c_cur_c, _ = cells[k_s + off_k]
                            rn, cn, _ = cells[k_s + 1 + off_k]
                            out_dx = 1 if cn > c_cur_c else (-1 if cn < c_cur_c else 0)
                            out_dy = 1 if rn > r_cur_c else (-1 if rn < r_cur_c else 0)
                            if (out_dx != 0) != (dx_s != 0) and (out_dy != 0) != (dy_s != 0):
                                xc_b, yc_b = lat_to_px(r_cur_c, c_cur_c, stride, h, w)
                                if _has_collinear_wire_support(
                                    ink_px, int(round(xc_b)), int(round(yc_b)), out_dx, out_dy, seam_span, seam_perp, h, w, min_val=0.70
                                ):
                                    corner_ok = True
                                    break
                    if not corner_ok:
                        return False

    # Invariant 4c: Prevent bare-crossing-zone armpit corner-cutting.
    # A solid-ink wire that travels STRAIGHT through `no_sw` on one layer and makes a
    # genuine 90-deg L-turn well outside the crossing core is legal; reject ONLY if the
    # turn occurs inside/right against the crossing core OR cuts through non-solid/halo cells!
    if cf.crossing_zones and len(cells) >= 3:
        armpit_r_pad = max(4, int(round(1.8 * stroke_w)))
        for cx_z, cy_z, rx_z, ry_z in cf.crossing_zones:
            hx_lo, hx_hi = cx_z - rx_z - armpit_r_pad, cx_z + rx_z + armpit_r_pad
            hy_lo, hy_hi = cy_z - ry_z - armpit_r_pad, cy_z + ry_z + armpit_r_pad
            in_idxs: List[int] = []
            for idx_p, (r, c, _) in enumerate(cells):
                px_p, py_p = lat_to_px(r, c, stride, h, w)
                if hx_lo <= px_p <= hx_hi and hy_lo <= py_p <= hy_hi:
                    in_idxs.append(idx_p)
            if len(in_idxs) >= 2:
                i0, i1 = in_idxs[0], in_idxs[-1]
                if i0 > 0 and i1 < len(cells) - 1:
                    r_a, c_a, _ = cells[max(0, i0 - 2)]
                    r_b, c_b, _ = cells[i0]
                    r_c, c_c, _ = cells[i1]
                    r_d, c_d, _ = cells[min(len(cells) - 1, i1 + 2)]
                    dr1, dc1 = r_b - r_a, c_b - c_a
                    dr2, dc2 = r_d - r_c, c_d - c_c
                    in_is_h = abs(dc1) > abs(dr1)
                    in_is_v = abs(dr1) > abs(dc1)
                    out_is_h = abs(dc2) > abs(dr2)
                    out_is_v = abs(dr2) > abs(dc2)
                    if (in_is_h and out_is_v) or (in_is_v and out_is_h):
                        # Reject if any cell in the armpit neighborhood is faint/halo (< 0.75)
                        # OR if a bend/corner actually occurs inside the tight crossing core!
                        has_halo_cut = any(cf.ink_support[cells[k][0], cells[k][1]] < 0.75 for k in in_idxs)
                        bend_in_core = False
                        for k in in_idxs:
                            if 0 < k < len(cells) - 1:
                                dr_p = cells[k][0] - cells[k - 1][0]
                                dc_p = cells[k][1] - cells[k - 1][1]
                                dr_n = cells[k + 1][0] - cells[k][0]
                                dc_n = cells[k + 1][1] - cells[k][1]
                                if (dr_p == 0) != (dr_n == 0) or (dc_p == 0) != (dc_n == 0):
                                    px_b, py_b = lat_to_px(cells[k][0], cells[k][1], stride, h, w)
                                    if abs(px_b - cx_z) <= rx_z + stride and abs(py_b - cy_z) <= ry_z + stride:
                                        bend_in_core = True
                                        break
                        if has_halo_cut or bend_in_core:
                            return False

    # Build ~1px-spaced samples along the cell polyline
    samples: List[Tuple[int, int, int]] = []  # (xi, yi, step_axis: 0=H, 1=V, 2=D)
    for k in range(len(cells) - 1):
        r0, c0, _ = cells[k]
        r1, c1, _ = cells[k + 1]
        x0, y0 = lat_to_px(r0, c0, stride, h, w)
        x1, y1 = lat_to_px(r1, c1, stride, h, w)
        dr, dc = r1 - r0, c1 - c0
        s_axis = 0 if dr == 0 else (1 if dc == 0 else 2)
        n_st = max(1, int(round(math.hypot(x1 - x0, y1 - y0))))
        for s_i in range(n_st):
            t_f = s_i / float(n_st)
            xi = max(0, min(w - 1, int(round(x0 + (x1 - x0) * t_f))))
            yi = max(0, min(h - 1, int(round(y0 + (y1 - y0) * t_f))))
            samples.append((xi, yi, s_axis))
    xf, yf = lat_to_px(cells[-1][0], cells[-1][1], stride, h, w)
    samples.append(
        (max(0, min(w - 1, int(round(xf)))), max(0, min(h - 1, int(round(yf)))), samples[-1][2] if samples else 0)
    )

    n_samp = len(samples)
    if n_samp == 0:
        return True

    # Classify every pixel sample: (is_ink, val_ink, in_ocr)
    # Use half-cell radius `max(1, stride // 2)` so a wire running along the edge of
    # a stride-4 lattice cell is always sampled when testing `samp_ink`!
    ink_pad = max(1, stride // 2)
    end_trim = max(2, stride)
    samp_ink = [False] * n_samp
    samp_val = [0.0] * n_samp
    samp_ocr = [False] * n_samp

    for s_idx, (xi, yi, s_axis) in enumerate(samples):
        # Invariant 4a: Zero foreign component body intrusion
        oc = int(comp_owner[yi, xi])
        if oc >= 0 and oc not in own_comps:
            return False
        # Invariant 4b: Never traverse blocked pixels (dotted / core_bar / bezel)
        if blocked_px is not None and blocked_px[yi, xi]:
            if ink_px is None or ink_px[yi, xi] < 0.5:
                return False

        if ink_px is not None:
            if s_axis == 0:
                val_ink = float(np.max(ink_px[max(0, yi - ink_pad) : min(h, yi + ink_pad + 1), xi]))
            elif s_axis == 1:
                val_ink = float(np.max(ink_px[yi, max(0, xi - ink_pad) : min(w, xi + ink_pad + 1)]))
            else:
                val_ink = float(np.max(ink_px[max(0, yi - 1) : min(h, yi + 2), max(0, xi - 1) : min(w, xi + 2)]))
        else:
            r_s, c_s = px_to_lat(xi, yi, stride, cf.shape[0], cf.shape[1])
            val_ink = float(cf.ink_support[r_s, c_s])

        samp_val[s_idx] = min(1.0, val_ink)
        samp_ink[s_idx] = val_ink >= 0.55
        samp_ocr[s_idx] = bool(text_box_px[yi, xi]) if text_box_px is not None else False

    # Analyze contiguous non-ink runs (white fade gaps AND erased OCR gaps)
    max_ocr_gap = max(46, min(115, int(round(stroke_w * 30.0))))
    collinear_span = max(5, int(round(stroke_w * 2.5)))
    perp_pad = max(1, int(round(stroke_w * 0.65)))
    raw_dark_px = cf.raw_dark_px
    total_white_outside_ocr = 0
    non_ocr_supports: List[float] = []

    for s_idx in range(n_samp):
        at_ep = (s_idx < end_trim and endpoint_is_pin[0]) or (s_idx >= n_samp - end_trim and endpoint_is_pin[1])
        if not samp_ocr[s_idx] or samp_ink[s_idx]:
            if not at_ep:
                non_ocr_supports.append(samp_val[s_idx])
        if not samp_ink[s_idx] and not samp_ocr[s_idx] and not at_ep:
            total_white_outside_ocr += 1

    # Walk every contiguous non-ink run [g0 .. g1] (inclusive)
    n_white_gaps = 0
    i = 0
    while i < n_samp:
        if samp_ink[i]:
            i += 1
            continue
        g0 = i
        while i < n_samp and not samp_ink[i]:
            i += 1
        g1 = i - 1
        # Ignore tiny <= stride exit stub at a real pin endpoint
        if g0 == 0 and endpoint_is_pin[0] and (g1 - g0 + 1) <= end_trim + 1:
            continue
        if g1 == n_samp - 1 and endpoint_is_pin[1] and (g1 - g0 + 1) <= end_trim + 1:
            continue

        # Split sub-stats: how many pixels in this non-ink run are in OCR vs pure white
        n_ocr_in_run = sum(1 for k in range(g0, g1 + 1) if samp_ocr[k])
        run_len = g1 - g0 + 1
        touches_ocr = n_ocr_in_run > 0

        # Check pure-white sub-run lengths inside this non-ink gap
        max_w_sub = 0
        cur_w = 0
        for k in range(g0, g1 + 1):
            if not samp_ocr[k]:
                cur_w += 1
                if cur_w > max_w_sub:
                    max_w_sub = cur_w
            else:
                cur_w = 0
        if max_w_sub > max_fade_gap:
            return False

        # Exact zero-turn check inside non-ink run (forbids 2-turn sideways jogs inside OCR/white!)
        run_axes = {samples[k][2] for k in range(g0, g1 + 1)}
        if run_len >= 3 and len(run_axes) >= 2:
            return False
        if 2 in run_axes and run_len >= 2:
            # Never bridge diagonally across non-ink white space or OCR boxes
            return False

        if touches_ocr:
            if not allow_ocr_bridge:
                if run_len > max_fade_gap:
                    return False
                continue
            if n_ocr_in_run > max_ocr_gap:
                return False
            # Reject wide white gap outside the OCR box on either side
            if max_w_sub > max(3, int(round(1.6 * stroke_w))):
                return False

            # Zero perpendicular turn right at the OCR box entry/exit boundary (prevents
            # stepping sideways off a wire into a parallel OCR box like R1's value label!)
            bridge_axis = samples[(g0 + g1) // 2][2]
            if bridge_axis not in (0, 1):
                return False
            chk_margin = max(3, stride * 2)
            # If the gap starts/ends right at the Pass-2 seed, forbid a 90-deg layer switch
            # off an unbroken perpendicular wire!
            if g0 <= chk_margin and sw_start and not endpoint_is_pin[0]:
                return False
            if g1 >= n_samp - 1 - chk_margin and sw_end and not endpoint_is_pin[1]:
                return False
            if g0 > 0:
                pre_axes = {samples[k][2] for k in range(max(0, g0 - chk_margin), g0)}
                if bridge_axis not in pre_axes or len(pre_axes) >= 2:
                    if not (g0 <= end_trim and endpoint_is_pin[0]):
                        return False
            if g1 + 1 < n_samp:
                post_axes = {samples[k][2] for k in range(g1 + 1, min(n_samp, g1 + 1 + chk_margin))}
                if bridge_axis not in post_axes or len(post_axes) >= 2:
                    if not (g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1]):
                        return False

            # Strict OCR bridge check: MUST be straight (0 turns inside erased OCR gap!)
            # and collinearly anchored on BOTH entry and exit along that exact axis!
            x_s, y_s, _ = samples[max(0, g0 - 1)]
            x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
            dx_tot = x_e - x_s
            dy_tot = y_e - y_s
            abs_dx, abs_dy = abs(dx_tot), abs(dy_tot)
            max_drift = max(2, stride)
            if abs_dx >= abs_dy:
                if abs_dy > max_drift or abs_dx < 2:
                    return False
                if any(abs(samples[k][1] - 0.5 * (y_s + y_e)) > max_drift for k in range(g0, g1 + 1)):
                    return False
                dir_x = 1 if dx_tot > 0 else -1
                pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("L", "R")
                pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("L", "R")
                ok_entry = pin0_ok or _has_collinear_wire_support(
                    ink_px, x_s, y_s, -dir_x, 0, collinear_span, perp_pad, h, w
                )
                ok_exit = pin1_ok or _has_collinear_wire_support(
                    ink_px, x_e, y_e, dir_x, 0, collinear_span, perp_pad, h, w
                )
                if not (ok_entry and ok_exit):
                    return False
            else:
                if abs_dx > max_drift or abs_dy < 2:
                    return False
                if any(abs(samples[k][0] - 0.5 * (x_s + x_e)) > max_drift for k in range(g0, g1 + 1)):
                    return False
                dir_y = 1 if dy_tot > 0 else -1
                pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("T", "B")
                pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("T", "B")
                ok_entry = pin0_ok or _has_collinear_wire_support(
                    ink_px, x_s, y_s, 0, -dir_y, collinear_span, perp_pad, h, w
                )
                ok_exit = pin1_ok or _has_collinear_wire_support(
                    ink_px, x_e, y_e, 0, dir_y, collinear_span, perp_pad, h, w
                )
                if not (ok_entry and ok_exit):
                    return False

            # Original un-erased grayscale continuity proof: a true wire running underneath
            # an erased OCR box STILL has continuous dark pixels in orig_gray (zero wide
            # inter-character paper gaps!).
            if raw_dark_px is not None and run_len >= 5:
                orig_cov, orig_max_w = _orig_gray_line_continuity(
                    raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=max(1, int(round(0.45 * stroke_w)))
                )
                if orig_cov < 0.78 or orig_max_w > max(3, int(round(1.35 * stroke_w))):
                    return False
        else:
            # Pure white fade gap outside OCR boxes
            if run_len >= 2:
                n_white_gaps += 1
                max_allowed_gaps = 1 if n_samp < 240 else 2
                if n_white_gaps > max_allowed_gaps:
                    return False
            if run_len > max_fade_gap:
                return False
            if run_len >= 3:
                x_s, y_s, _ = samples[max(0, g0 - 1)]
                x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
                dx_tot = x_e - x_s
                dy_tot = y_e - y_s
                abs_dx, abs_dy = abs(dx_tot), abs(dy_tot)
                drift_lim = max(2, stride)
                if min(abs_dx, abs_dy) > drift_lim:
                    return False
                # Require collinear wire support along the gap direction:
                # - BOTH sides (`ok_a and ok_b`) for mid-wire fade gaps (never shoot across
                #   pure white space from a dead-end tip into an unrelated passing bus!),
                # - OR one side ONLY for tiny sub-stroke T-gaps (`<= max(3, 1.0*stroke_w)`)
                #   where the supported side approaches straight along the gap axis!
                tiny_tee_gap = max(3, int(round(1.0 * stroke_w)))
                gap_axis = samples[(g0 + g1) // 2][2]
                pre_straight = g0 < 2 or all(samples[k][2] == gap_axis for k in range(max(0, g0 - 3), g0))
                post_straight = g1 >= n_samp - 2 or all(samples[k][2] == gap_axis for k in range(g1 + 1, min(n_samp, g1 + 4)))
                if abs_dx >= abs_dy and abs_dx >= 2:
                    dir_x = 1 if dx_tot > 0 else -1
                    pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("L", "R")
                    pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("L", "R")
                    ok_a = pin0_ok or _has_collinear_wire_support(
                        ink_px, x_s, y_s, -dir_x, 0, max(4, collinear_span - 1), perp_pad, h, w
                    )
                    ok_b = pin1_ok or _has_collinear_wire_support(
                        ink_px, x_e, y_e, dir_x, 0, max(4, collinear_span - 1), perp_pad, h, w
                    )
                    if not (ok_a and ok_b):
                        tee_ok = (
                            run_len <= tiny_tee_gap
                            and not (sw_start and sw_end)
                            and ((ok_a and pre_straight) or (ok_b and post_straight))
                        )
                        if not tee_ok:
                            return False
                elif abs_dy > abs_dx and abs_dy >= 2:
                    dir_y = 1 if dy_tot > 0 else -1
                    pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("T", "B")
                    pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("T", "B")
                    ok_a = pin0_ok or _has_collinear_wire_support(
                        ink_px, x_s, y_s, 0, -dir_y, max(4, collinear_span - 1), perp_pad, h, w
                    )
                    ok_b = pin1_ok or _has_collinear_wire_support(
                        ink_px, x_e, y_e, 0, dir_y, max(4, collinear_span - 1), perp_pad, h, w
                    )
                    if not (ok_a and ok_b):
                        tee_ok = (
                            run_len <= tiny_tee_gap
                            and not (sw_start and sw_end)
                            and ((ok_a and pre_straight) or (ok_b and post_straight))
                        )
                        if not tee_ok:
                            return False
                # Pure white paper outside OCR boxes is NEVER a faded wire (switch contact
                # gaps, dashed enclosure gaps, and parallel-wire clearances all have pure
                # white paper in `orig_gray`, whereas real scan-fade dropouts retain faint
                # gray pigment or span <= 3px!). Only apply on Pass 2/3 bridges when the
                # gap actually traverses an empty white-halo lattice cell (`ink_support < 0.25`)
                # so slightly off-center solid Pass-1 wires are never falsely rejected!
                if allow_ocr_bridge and raw_dark_px is not None and run_len >= 4:
                    has_empty_lat = any(
                        cf.ink_support[px_to_lat(samples[k][0], samples[k][1], stride, cf.shape[0], cf.shape[1])] < 0.25
                        for k in range(g0, g1 + 1)
                    )
                    if has_empty_lat:
                        orig_cov, orig_max_w = _orig_gray_line_continuity(
                            raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=1
                        )
                        # Reject >= 5 consecutive pure-white pixels (e.g. open switch contact gap!)
                        # or 4px gaps with almost zero gray pigment
                        if orig_max_w >= 5 or (orig_max_w >= 4 and orig_cov < 0.25):
                            return False
                        if run_len > max(5, int(round(2.0 * stroke_w))) and orig_cov < 0.35:
                            return False

    # Invariant 3: Mean ink_support along non-OCR pixels >= min_support
    if non_ocr_supports:
        mean_sup = float(sum(non_ocr_supports)) / float(len(non_ocr_supports))
        eff_min_sup = min_support if len(non_ocr_supports) >= 12 else min(min_support, 0.45)
        if mean_sup < eff_min_sup:
            return False

    # Cap total white fraction outside OCR boxes so a path cannot chain multiple white gaps
    if n_samp >= 16 and total_white_outside_ocr > max(max_fade_gap + 2, int(round(0.24 * n_samp))):
        return False

    return True


# ---------------------------------------------------------------------------
# Step 4: Two-Pass Voronoi Dijkstra + Path-Verified Kruskal + Degree-0 Rescue
# ---------------------------------------------------------------------------

def _run_voronoi_kruskal_and_rescue(
    terminals: List[_Terminal],
    direct_bridges: Sequence[_DirectBridge],
    lg: _LatticeGraph,
    cf: WireCostField,
    comp_owner: np.ndarray,
    stroke_w: float,
    two_pin_comp_ids: Optional[Set[int]] = None,
    comp_elements: Optional[Sequence[DetectedElement]] = None,
) -> Tuple[_IntUnionFind, List[Tuple[int, int, List[Tuple[int, int, int]]]], Dict[str, int]]:
    """Run Pass 1 (Pure-Ink Voronoi), Pass 2 (Net-Seeded Soft-Bridge Voronoi),
    and Pass 3 (Targeted Degree-0 Pin Rescue).
    """
    lh, lw = cf.shape
    h, w = cf.origin_hw
    n_cells = lg.n_cells
    n_nodes = 2 * n_cells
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

    # Build mapping of terminal seed nodes -> tid
    def _term_graph_nodes(t: _Terminal) -> List[int]:
        out_n: List[int] = []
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

    # Helper to snap a verified direct inter-component touch onto the nearest compatible
    # terminal / port of `other_comp_idx` without ever synthesizing a phantom 3rd pin on a 2-pin part.
    _opp_side = {"L": "R", "R": "L", "T": "B", "B": "T"}

    def _apply_direct_bridge(ta_b: _Terminal, other_ci: int, other_x: float, other_y: float, d_steps: int) -> bool:
        el_b = (
            comp_elements[other_ci]
            if (comp_elements is not None and 0 <= other_ci < len(comp_elements))
            else None
        )
        b_is_2pin = bool(two_pin_comp_ids and other_ci in two_pin_comp_ids)
        b_is_multi = bool(el_b is not None and el_b.comp_type in ("ic", "opamp", "opamp2"))
        if el_b is not None and not b_is_multi:
            max_snap_d = max(24.0, min(34.0, 0.58 * float(max(el_b.bbox[2], el_b.bbox[3]))))
        else:
            max_snap_d = 16.0

        cands_b = [cand for cand in terminals if cand.comp_idx == other_ci]
        want_side = _opp_side.get(str(ta_b.side or "").upper())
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
                best_score = sc
                best_tb = cand

        if best_tb is None and el_b is not None and el_b.ports:
            best_port = None
            best_psc = 1e9
            for p_b in el_b.ports:
                if "x" not in p_b or "y" not in p_b:
                    continue
                d_p = math.hypot(float(p_b["x"]) - other_x, float(p_b["y"]) - other_y)
                if d_p > max_snap_d:
                    continue
                psc = d_p
                p_side = str(p_b.get("side") or "").upper()
                if want_side and p_side == want_side:
                    psc -= 10.0
                elif ta_b.side and p_side == str(ta_b.side).upper() and b_is_2pin:
                    psc += 12.0
                if psc < best_psc:
                    best_psc = psc
                    best_port = p_b
            if best_port is not None:
                px_b, py_b = float(best_port["x"]), float(best_port["y"])
                r_b, c_b = px_to_lat(px_b, py_b, cf.stride, lh, lw)
                best_tb = _Terminal(
                    tid=len(terminals),
                    kind="pin",
                    x=px_b,
                    y=py_b,
                    seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
                    comp_idx=other_ci,
                    port_name=best_port.get("name"),
                    side=best_port.get("side"),
                    dist=d_steps,
                    from_keypoint=(best_port.get("source") == "vision"),
                )
                terminals.append(best_tb)
                uf.add(best_tb.tid)

        if best_tb is None:
            if b_is_2pin and len(cands_b) >= 2:
                return False
            r_b, c_b = px_to_lat(other_x, other_y, cf.stride, lh, lw)
            best_tb = _Terminal(
                tid=len(terminals),
                kind="pin",
                x=other_x,
                y=other_y,
                seed_cells=[(r_b, c_b)] if lg.cell_id[r_b, c_b] >= 0 else [],
                comp_idx=other_ci,
                port_name=None,
                side=None,
                dist=d_steps,
                from_keypoint=False,
            )
            terminals.append(best_tb)
            uf.add(best_tb.tid)

        if uf.find(ta_b.tid) != uf.find(best_tb.tid):
            uf.union(ta_b.tid, best_tb.tid)
            term_connected.add(ta_b.tid)
            term_connected.add(best_tb.tid)
            r0, c0 = px_to_lat(ta_b.x, ta_b.y, cf.stride, lh, lw)
            r1, c1 = px_to_lat(best_tb.x, best_tb.y, cf.stride, lh, lw)
            accepted_paths.append((ta_b.tid, best_tb.tid, [(r0, c0, 0), (r1, c1, 0)]))
            stats["direct_bridges"] += 1
            return True
        return False

    # 0. Direct inter-component bridges (where bodies touch/overlap with <= 1 lattice cell gap)
    for db in direct_bridges:
        _apply_direct_bridge(terminals[db.tid_a], db.other_comp_idx, db.other_x, db.other_y, db.steps)

    # Seed node map for Pass 1 (handle same-cell collisions cleanly)
    seed_to_tid: Dict[int, int] = {}
    pin_seed_nodes: Set[int] = set()
    pin_seed_side: Dict[int, Optional[str]] = {}
    same_cell_pairs: List[Tuple[int, int, int]] = []
    for t in terminals:
        is_pin_like = t.kind in ("pin", "ext_port", "gnd")
        for gn in _term_graph_nodes(t):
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

    def _pair_allowed(ta: _Terminal, tb: _Terminal) -> bool:
        if ta.comp_idx >= 0 and ta.comp_idx == tb.comp_idx:
            # Never connect two rim fragments of the same pin to each other
            if math.hypot(ta.x - tb.x, ta.y - tb.y) <= dup_pin_r:
                if not (ta.port_name and tb.port_name and ta.port_name != tb.port_name):
                    return False
        return True

    for ta_id, tb_id, gn in same_cell_pairs:
        ta, tb = terminals[ta_id], terminals[tb_id]
        if uf.find(ta_id) != uf.find(tb_id) and _pair_allowed(ta, tb):
            # Only merge overlapping seeds if physically close
            if math.hypot(ta.x - tb.x, ta.y - tb.y) <= max(24.0, stroke_w * 8.0):
                uf.union(ta_id, tb_id)
                term_connected.add(ta_id)
                term_connected.add(tb_id)
                cid = gn if gn < n_cells else gn - n_cells
                lay = 0 if gn < n_cells else 1
                accepted_paths.append((ta_id, tb_id, [(int(lg.cell_r[cid]), int(lg.cell_c[cid]), lay)]))

    seed_nodes_1 = np.array(sorted(seed_to_tid.keys()), dtype=np.int32)
    if seed_nodes_1.size == 0:
        return uf, accepted_paths, stats

    # ---- Pass 1: Pure-Ink Voronoi Dijkstra + Path-Verified Kruskal ----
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
    rejected_p1: Set[Tuple[int, int, int, int]] = set()

    for _, u, v, ta_id, tb_id in cands1:
        if uf.find(ta_id) == uf.find(tb_id):
            continue
        ta, tb = terminals[ta_id], terminals[tb_id]
        if not _pair_allowed(ta, tb):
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

    # ---- Pass 2: Net-Seeded Soft-Bridge Voronoi (OCR bridges + narrow fade halo) ----
    # Seed EVERY traced cell from Pass 1 (tagged by its Pass-1 net root) + every terminal seed!
    seed_to_root2: Dict[int, int] = {}
    root_to_rep_tid: Dict[int, int] = {}
    root_to_comps: Dict[int, Set[int]] = defaultdict(set)
    for t in terminals:
        r_t = uf.find(t.tid)
        if r_t not in root_to_rep_tid:
            root_to_rep_tid[r_t] = t.tid
        if t.comp_idx >= 0:
            root_to_comps[r_t].add(t.comp_idx)
        for gn in _term_graph_nodes(t):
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

    seed_nodes_2 = np.array(sorted(seed_to_root2.keys()), dtype=np.int32)
    max_cost_soft = max(480.0, float(max(lh, lw)) * 1.5)
    dist2, pred2, src2 = dijkstra(
        lg.g_full,
        directed=False,
        indices=seed_nodes_2,
        return_predecessors=True,
        min_only=True,
        limit=max_cost_soft,
    )
    node_to_root_lut = np.full(n_nodes, -1, dtype=np.int32)
    for gn, r_id in seed_to_root2.items():
        node_to_root_lut[gn] = r_id
    owner2 = np.where(src2 >= 0, node_to_root_lut[np.clip(src2, 0, n_nodes - 1)], -1)

    cands2 = _extract_voronoi_boundary_edges(lg.g_full, dist2, owner2)
    max_gap_p2 = max(6, int(round(3.5 * stroke_w)))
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
            # Never soft-bridge across a 2-pin component's own body via OCR/white halo!
            if two_pin_comp_ids and only_c in two_pin_comp_ids:
                continue
            if not _pair_allowed(ta, tb):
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
            rcl_path,
            cf,
            comp_owner,
            own_c,
            stroke_w,
            allow_ocr_bridge=True,
            max_fade_gap=max_gap_p2,
            min_support=0.55,
            endpoint_is_pin=(node_path[0] in pin_seed_nodes, node_path[-1] in pin_seed_nodes),
            endpoint_sides=(pin_seed_side.get(node_path[0]), pin_seed_side.get(node_path[-1])),
        ):
            uf.union(ra_id, rb_id)
            term_connected.add(ta.tid)
            term_connected.add(tb.tid)
            # Mark all terminals in both merged roots as connected
            for t_chk in (ta, tb):
                term_connected.add(t_chk.tid)
            accepted_paths.append((ta.tid, tb.tid, rcl_path))
            stats["pass2_edges"] += 1
        else:
            rejected_p2.add(rkey)

    # ---- Pass 2b: Pixel-verified boundary-grazed `comp_body_lat` pinch bridge ----
    # Runs AFTER Pass 1 + Pass 2 so already-connected nets never emit redundant rim
    # stubs, while genuinely pinched solid wires hugging a sloped/curved component rim
    # (e.g. triangular op-amp hypotenuse pinched by stride=3..4 block-max dilation)
    # bridge cleanly using exact full-resolution 8-connectivity in `comp_owner == -1`!
    if cf.ink_px is not None and cf.blocked_px is not None and cf.stride >= 2:
        no_sw_b = (cf.p_cross >= 0.5) & (cf.p_junc < 0.5)
        pure_root = np.full((lh, lw), -1, dtype=np.int32)
        pure_node = np.full((lh, lw), -1, dtype=np.int32)
        for cid_b in range(n_cells):
            rb_i = int(lg.cell_r[cid_b])
            cb_i = int(lg.cell_c[cid_b])
            if no_sw_b[rb_i, cb_i] or cf.ink_support[rb_i, cb_i] < 0.35:
                continue
            t0_b = int(owner1[cid_b])
            t1_b = int(owner1[cid_b + n_cells])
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

        body_cand = cf.comp_body_lat & (~cf.blocked_lat) & (~no_sw_b)
        body_cand[0, :] = False
        body_cand[-1, :] = False
        body_cand[:, 0] = False
        body_cand[:, -1] = False
        _pinch_pairs = (
            ((-1, 0), (0, 1)),
            ((-1, 0), (0, -1)),
            ((1, 0), (0, 1)),
            ((1, 0), (0, -1)),
            ((-1, 0), (1, 0)),
            ((0, -1), (0, 1)),
        )
        p2b_root_comps: Dict[int, Set[int]] = defaultdict(set)
        for t_p2b in terminals:
            if t_p2b.comp_idx >= 0:
                p2b_root_comps[uf.find(t_p2b.tid)].add(t_p2b.comp_idx)

        st_px = cf.stride
        ink_px_b = cf.ink_px
        blk_px_b = cf.blocked_px
        brs, bcs = np.nonzero(body_cand)
        for rb_i, cb_i in zip(brs.tolist(), bcs.tolist()):
            n_roots = (
                int(pure_root[rb_i - 1, cb_i]),
                int(pure_root[rb_i + 1, cb_i]),
                int(pure_root[rb_i, cb_i - 1]),
                int(pure_root[rb_i, cb_i + 1]),
            )
            pos_roots = {nr for nr in n_roots if nr >= 0}
            if len(pos_roots) < 2:
                continue
            for (dr1, dc1), (dr2, dc2) in _pinch_pairs:
                r1_c, c1_c = rb_i + dr1, cb_i + dc1
                r2_c, c2_c = rb_i + dr2, cb_i + dc2
                raw1 = int(pure_root[r1_c, c1_c])
                raw2 = int(pure_root[r2_c, c2_c])
                if raw1 < 0 or raw2 < 0:
                    continue
                ra_b, rb_b = uf.find(raw1), uf.find(raw2)
                if ra_b == rb_b:
                    continue
                ca_b = p2b_root_comps.get(ra_b, set())
                cb_b = p2b_root_comps.get(rb_b, set())
                if len(ca_b) == 1 and ca_b == cb_b:
                    only_cb = next(iter(ca_b))
                    if two_pin_comp_ids and only_cb in two_pin_comp_ids:
                        continue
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
                    continue
                _, lbl_pm = cv2.connectedComponents(pm.astype(np.uint8), connectivity=8)
                ry1a, ry1b = r1_c * st_px - y0_p, min(h, (r1_c + 1) * st_px) - y0_p
                rx1a, rx1b = c1_c * st_px - x0_p, min(w, (c1_c + 1) * st_px) - x0_p
                ry2a, ry2b = r2_c * st_px - y0_p, min(h, (r2_c + 1) * st_px) - y0_p
                rx2a, rx2b = c2_c * st_px - x0_p, min(w, (c2_c + 1) * st_px) - x0_p
                l1_set = set(int(v) for v in np.unique(lbl_pm[ry1a:ry1b, rx1a:rx1b]) if v > 0)
                if not l1_set:
                    continue
                l2_set = set(int(v) for v in np.unique(lbl_pm[ry2a:ry2b, rx2a:rx2b]) if v > 0)
                if not (l1_set & l2_set):
                    continue
                u1_n = int(pure_node[r1_c, c1_c])
                u2_n = int(pure_node[r2_c, c2_c])

                def _chain_to_seed(u_start: int) -> List[int]:
                    ch: List[int] = [u_start]
                    cur_n = u_start
                    seen_n = {u_start}
                    while True:
                        p_n = int(pred1[cur_n])
                        if p_n < 0 or p_n in seen_n:
                            break
                        ch.append(p_n)
                        seen_n.add(p_n)
                        cur_n = p_n
                    return ch

                ch_a = _chain_to_seed(u1_n)
                ch_b = _chain_to_seed(u2_n)
                ta_id_b = int(owner1[u1_n])
                tb_id_b = int(owner1[u2_n])
                if ch_a and ch_b and ta_id_b >= 0 and tb_id_b >= 0:
                    rcl_full = _nodes_to_rcl(list(reversed(ch_a)), lg) + [(rb_i, cb_i, 0)] + _nodes_to_rcl(ch_b, lg)
                    uf.union(ta_id_b, tb_id_b)
                    new_r_b = uf.find(ta_id_b)
                    p2b_root_comps[new_r_b] = p2b_root_comps[ra_b] | p2b_root_comps[rb_b]
                    term_connected.add(ta_id_b)
                    term_connected.add(tb_id_b)
                    accepted_paths.append((ta_id_b, tb_id_b, rcl_full))
                    stats["pass1_edges"] += 1

    # Refresh exact connected-component sizes
    root_members: Dict[int, List[int]] = defaultdict(list)
    for t in terminals:
        root_members[uf.find(t.tid)].append(t.tid)

    # ---- Pass 3: Targeted Rescue Pass for still-unconnected interior pins ----
    # Build lookup of all already-traced nodes -> net root for fast target hits
    traced_node_owner: Dict[int, int] = {}
    for ta_id, _, rcl_p in accepted_paths:
        r_p = uf.find(ta_id)
        for r, c, lay in rcl_p:
            cid = int(lg.cell_id[r, c])
            if cid >= 0:
                traced_node_owner[cid if lay == 0 else cid + n_cells] = r_p
    for t in terminals:
        r_t = uf.find(t.tid)
        for gn in _term_graph_nodes(t):
            if gn not in traced_node_owner:
                traced_node_owner[gn] = r_t

    unconn_pins = [
        t
        for t in terminals
        if t.kind == "pin"
        and len(root_members[uf.find(t.tid)]) == 1
        and t.seed_cells
    ]
    # Bounded rescue: only run for remaining degree-0 pins (cap 48 for worst-case speed)
    rescue_limit = 260.0
    for t_pin in unconn_pins[:48]:
        r_pin = uf.find(t_pin.tid)
        if len(root_members[r_pin]) > 1:
            continue
        p_nodes = _term_graph_nodes(t_pin)
        if not p_nodes:
            continue
        d_r, pred_r, _ = dijkstra(
            lg.g_full,
            directed=False,
            indices=p_nodes,
            return_predecessors=True,
            min_only=True,
            limit=rescue_limit,
        )
        # Find nearest reachable target nodes belonging to a DIFFERENT net root
        hit_nodes = np.nonzero(np.isfinite(d_r) & (d_r > 0.0))[0]
        if hit_nodes.size == 0:
            continue
        target_cands: List[Tuple[float, int, int]] = []
        for hn in hit_nodes:
            hn_i = int(hn)
            own_r = traced_node_owner.get(hn_i)
            if own_r is None:
                continue
            own_r_cur = uf.find(own_r)
            if own_r_cur == r_pin:
                continue
            target_cands.append((float(d_r[hn_i]), hn_i, own_r_cur))
        if not target_cands:
            continue
        target_cands.sort(key=lambda x: x[0])
        tried_roots: Set[int] = set()
        for _, hn_i, tgt_r in target_cands:
            if tgt_r in tried_roots:
                continue
            tried_roots.add(tgt_r)
            if len(tried_roots) > 8:
                break
            # Reconstruct path from pin seed -> hn_i
            path_n: List[int] = []
            cur = hn_i
            hops = 0
            while cur >= 0 and hops < 5000:
                path_n.append(cur)
                nxt = int(pred_r[cur])
                if nxt == cur or nxt < 0:
                    break
                cur = nxt
                hops += 1
            path_n.reverse()
            if len(path_n) < 2:
                continue
            rcl_p = _nodes_to_rcl(path_n, lg)
            own_c = set(root_to_comps.get(tgt_r, ()))
            if t_pin.comp_idx >= 0:
                own_c.add(t_pin.comp_idx)
            if _verify_candidate_path(
                rcl_p,
                cf,
                comp_owner,
                own_c,
                stroke_w,
                allow_ocr_bridge=True,
                max_fade_gap=max_gap_p2,
                min_support=0.55,
                endpoint_is_pin=(True, path_n[-1] in pin_seed_nodes),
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
                break

    # Pass 3b: Trapped-pocket direct-bridge rescue for still-degree-0 pins whose short
    # exiting wire runs directly into a closely adjacent foreign component body (e.g.
    # IC pin exiting straight into a tightly packed capacitor whose dilated mask closed
    # the gap right beyond `first_ink_step + stride`!).
    ink_px_r = cf.ink_px
    solid_r = cf.solid_bin
    if ink_px_r is not None or solid_r is not None:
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
                # Check ±1px perpendicular ink continuity along the trapped wire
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
                if _apply_direct_bridge(t_pin, *hit_other):
                    new_r = uf.find(t_pin.tid)
                    root_members[new_r].append(t_pin.tid)

    return uf, accepted_paths, stats


# ---------------------------------------------------------------------------
# Step 5: Orthogonal Polyline Simplification, Centerline Snapping & Coalescing
# ---------------------------------------------------------------------------

def _snap_run_centerline(
    solid_bin: Optional[np.ndarray],
    orient: str,
    coord_est: float,
    a: float,
    b: float,
    stride: int,
    h: int,
    w: int,
) -> float:
    """Snap an H run's y (or V run's x) onto the true ink centerline within ±(stride+1)."""
    if solid_bin is None or abs(b - a) < 2.0:
        return coord_est
    lo = max(0, int(round(min(a, b))))
    hi = min((w - 1) if orient == "H" else (h - 1), int(round(max(a, b))))
    if hi <= lo:
        return coord_est
    rad = stride + 1
    ci = int(round(coord_est))
    step = max(1, (hi - lo) // 24)
    mids: List[float] = []
    if orient == "H":
        y0, y1 = max(0, ci - rad), min(h, ci + rad + 1)
        if y1 <= y0:
            return coord_est
        for x in range(lo, hi + 1, step):
            ys = np.nonzero(solid_bin[y0:y1, x] > 0)[0]
            if ys.size > 0 and ys.size <= rad * 2:
                mids.append(float(y0) + 0.5 * float(ys[0] + ys[-1]))
    else:
        x0, x1 = max(0, ci - rad), min(w, ci + rad + 1)
        if x1 <= x0:
            return coord_est
        for y in range(lo, hi + 1, step):
            xs = np.nonzero(solid_bin[y, x0:x1] > 0)[0]
            if xs.size > 0 and xs.size <= rad * 2:
                mids.append(float(x0) + 0.5 * float(xs[0] + xs[-1]))
    if len(mids) >= 2:
        return float(np.median(mids))
    return coord_est


def _path_to_orthogonal_segments(
    rcl_path: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> List[Tuple[str, float, float, float, float]]:
    """Convert a lattice `(r, c, layer)` path into clean snapped orthogonal `(orient, x1, y1, x2, y2)` segments."""
    if len(rcl_path) < 2:
        return []
    h, w = cf.origin_hw
    stride = cf.stride
    solid_bin = cf.solid_bin

    # Deduplicate consecutive identical (r, c)
    pts: List[Tuple[int, int]] = [(rcl_path[0][0], rcl_path[0][1])]
    for r, c, _ in rcl_path[1:]:
        if r != pts[-1][0] or c != pts[-1][1]:
            pts.append((r, c))
    if len(pts) < 2:
        return []

    # Group consecutive steps by axis ("H" | "V" | "D")
    runs: List[List[Any]] = []  # [axis, start_pt_idx, end_pt_idx]
    for k in range(len(pts) - 1):
        dr = pts[k + 1][0] - pts[k][0]
        dc = pts[k + 1][1] - pts[k][1]
        ax = "H" if dr == 0 else ("V" if dc == 0 else "D")
        if runs and runs[-1][0] == ax:
            runs[-1][2] = k + 1
        else:
            runs.append([ax, k, k + 1])

    # Absorb 1-cell perpendicular staircase jitters on near-H/V runs (e.g. slight scan skew)
    merged_runs: List[List[Any]] = []
    i = 0
    while i < len(runs):
        if (
            merged_runs
            and i + 1 < len(runs)
            and runs[i][0] in ("H", "V")
            and merged_runs[-1][0] in ("H", "V")
            and runs[i + 1][0] == merged_runs[-1][0]
            and runs[i][0] != merged_runs[-1][0]
            and (runs[i][2] - runs[i][1]) <= 1
        ):
            # Check same longitudinal direction before absorbing jog
            p_prev0, p_prev1 = pts[merged_runs[-1][1]], pts[merged_runs[-1][2]]
            p_next0, p_next1 = pts[runs[i + 1][1]], pts[runs[i + 1][2]]
            if merged_runs[-1][0] == "H":
                same_dir = (p_prev1[1] - p_prev0[1]) * (p_next1[1] - p_next0[1]) > 0
            else:
                same_dir = (p_prev1[0] - p_prev0[0]) * (p_next1[0] - p_next0[0]) > 0
            if same_dir:
                merged_runs[-1][2] = runs[i + 1][2]
                i += 2
                continue
        merged_runs.append(list(runs[i]))
        i += 1

    # Convert runs to pixel segments with centerline snapping
    raw_segs: List[List[Any]] = []  # [orient, x1, y1, x2, y2]
    for ax, i0, i1 in merged_runs:
        x0, y0 = lat_to_px(pts[i0][0], pts[i0][1], stride, h, w)
        x1, y1 = lat_to_px(pts[i1][0], pts[i1][1], stride, h, w)
        if ax == "H":
            ym = _snap_run_centerline(solid_bin, "H", 0.5 * (y0 + y1), x0, x1, stride, h, w)
            if abs(x1 - x0) >= 0.5:
                raw_segs.append(["H", x0, ym, x1, ym])
        elif ax == "V":
            xm = _snap_run_centerline(solid_bin, "V", 0.5 * (x0 + x1), y0, y1, stride, h, w)
            if abs(y1 - y0) >= 0.5:
                raw_segs.append(["V", xm, y0, xm, y1])
        else:
            # 45-deg diagonal lead -> clean 2-segment orthogonal L-step avoiding component bodies
            if abs(x1 - x0) < 0.5 and abs(y1 - y0) < 0.5:
                continue
            if abs(x1 - x0) < 0.5:
                raw_segs.append(["V", x0, y0, x0, y1])
            elif abs(y1 - y0) < 0.5:
                raw_segs.append(["H", x0, y0, x1, y0])
            else:
                hit_hv = _line_hits_mask(comp_body_mask, x0, y0, x1, y0) or _line_hits_mask(comp_body_mask, x1, y0, x1, y1)
                hit_vh = _line_hits_mask(comp_body_mask, x0, y0, x0, y1) or _line_hits_mask(comp_body_mask, x0, y1, x1, y1)
                if hit_hv and not hit_vh:
                    raw_segs.append(["V", x0, y0, x0, y1])
                    raw_segs.append(["H", x0, y1, x1, y1])
                else:
                    raw_segs.append(["H", x0, y0, x1, y0])
                    raw_segs.append(["V", x1, y0, x1, y1])

    # Stitch adjacent perpendicular segments cleanly at exact corner intersections
    for k in range(len(raw_segs) - 1):
        sa, sb = raw_segs[k], raw_segs[k + 1]
        if sa[0] == "H" and sb[0] == "V":
            sa[3] = sb[1]  # sa.x2 = sb.x
            sb[2] = sa[2]  # sb.y1 = sa.y
        elif sa[0] == "V" and sb[0] == "H":
            sa[4] = sb[2]  # sa.y2 = sb.y
            sb[1] = sa[1]  # sb.x1 = sa.x

    out: List[Tuple[str, float, float, float, float]] = []
    for orient, x1, y1, x2, y2 in raw_segs:
        if orient == "H" and abs(x2 - x1) >= 1.0:
            out.append(("H", min(x1, x2), y1, max(x1, x2), y1))
        elif orient == "V" and abs(y2 - y1) >= 1.0:
            out.append(("V", x1, min(y1, y2), x1, max(y1, y2)))
    return out


def _coalesce_net_segments(
    net_raw_segs: Dict[int, List[Tuple[str, float, float, float, float]]],
    comp_body_mask: np.ndarray,
    stroke_w: float,
) -> Tuple[List[TraceSegment], Dict[int, int]]:
    """Merge collinear overlapping/touching segments on the same net root into maximal TraceSegments.

    Returns `(trace_segs, seg_id_to_net_root)`.
    """
    coord_tol = max(2.8, stroke_w * 1.3)
    gap_tol = max(3.5, stroke_w * 1.6)
    hw_default = max(0.5, 0.5 * stroke_w)
    trace_segs: List[TraceSegment] = []
    seg_to_root: Dict[int, int] = {}
    next_sid = 0

    for net_root in sorted(net_raw_segs.keys()):
        segs_r = net_raw_segs[net_root]
        for orient in ("H", "V"):
            items: List[Tuple[float, float, float]] = []  # (coord, lo, hi)
            for o, x1, y1, x2, y2 in segs_r:
                if o != orient:
                    continue
                if orient == "H":
                    items.append((y1, min(x1, x2), max(x1, x2)))
                else:
                    items.append((x1, min(y1, y2), max(y1, y2)))
            if not items:
                continue
            items.sort(key=lambda it: (it[0], it[1]))
            # Cluster by perpendicular coordinate
            clusters: List[List[Tuple[float, float, float]]] = []
            for it in items:
                if clusters and abs(it[0] - clusters[-1][0][0]) <= coord_tol:
                    clusters[-1].append(it)
                else:
                    clusters.append([it])
            for cl in clusters:
                # Length-weighted median / mean perpendicular coordinate
                weights = [max(1.0, b - a) for _, a, b in cl]
                total_w = sum(weights)
                coord_c = sum(c * wt for (c, _, _), wt in zip(cl, weights)) / max(1e-6, total_w)
                intervals = sorted((a, b) for _, a, b in cl)
                merged: List[Tuple[float, float]] = [intervals[0]]
                for a, b in intervals[1:]:
                    pa, pb = merged[-1]
                    if a <= pb + gap_tol:
                        if a > pb + 1.0:
                            # Never merge across a component body
                            pts_g = (pb, coord_c, a, coord_c) if orient == "H" else (coord_c, pb, coord_c, a)
                            if _line_hits_mask(comp_body_mask, *pts_g):
                                merged.append((a, b))
                                continue
                        merged[-1] = (pa, max(pb, b))
                    else:
                        merged.append((a, b))
                for a, b in merged:
                    if b - a < 1.5:
                        continue
                    if orient == "H":
                        ts = TraceSegment(next_sid, "H", round(a, 1), round(coord_c, 1), round(b, 1), round(coord_c, 1), hw_default)
                    else:
                        ts = TraceSegment(next_sid, "V", round(coord_c, 1), round(a, 1), round(coord_c, 1), round(b, 1), hw_default)
                    trace_segs.append(ts)
                    seg_to_root[next_sid] = net_root
                    next_sid += 1

    return trace_segs, seg_to_root


def _extract_component_free_segments(
    solid_bin: np.ndarray,
    blocked_px: np.ndarray,
    stroke_w: float,
) -> List[TraceSegment]:
    """Fallback segment extractor for component-free diagnostic/unit-test calls (`prune=False`)."""
    h, w = solid_bin.shape[:2]
    clean = np.where((solid_bin > 0) & (~blocked_px), 255, 0).astype(np.uint8)
    min_run = max(10, int(round(stroke_w * 4.5)))
    hw_default = max(0.5, 0.5 * stroke_w)
    segs: List[TraceSegment] = []
    sid = 0
    if w >= min_run:
        h_m = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((1, min_run), dtype=np.uint8))
        n_cc, _, st, ce = cv2.connectedComponentsWithStats(h_m, connectivity=8)
        for cid in range(1, n_cc):
            x, y, bw, bh = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
            if bw >= min_run:
                yc = float(ce[cid][1])
                segs.append(TraceSegment(sid, "H", float(x), yc, float(x + bw - 1), yc, hw_default, net_name=f"N{sid + 1:03d}"))
                sid += 1
    if h >= min_run:
        v_m = cv2.morphologyEx(clean, cv2.MORPH_OPEN, np.ones((min_run, 1), dtype=np.uint8))
        n_cc, _, st, ce = cv2.connectedComponentsWithStats(v_m, connectivity=8)
        for cid in range(1, n_cc):
            x, y, bw, bh = int(st[cid, 0]), int(st[cid, 1]), int(st[cid, 2]), int(st[cid, 3])
            if bh >= min_run:
                xc = float(ce[cid][0])
                segs.append(TraceSegment(sid, "V", xc, float(y), xc, float(y + bh - 1), hw_default, net_name=f"N{sid + 1:03d}"))
                sid += 1
    return segs


# ---------------------------------------------------------------------------
# Step 6: Net Naming, Boundary Port Promotion, Junctions & Crossings
# ---------------------------------------------------------------------------

def _nearest_segment(
    trace_segs: Sequence[TraceSegment], px: float, py: float, max_d: float
) -> Optional[TraceSegment]:
    best_s: Optional[TraceSegment] = None
    best_d = max_d
    for s in trace_segs:
        d_s = point_to_segment_dist(px, py, s.x1, s.y1, s.x2, s.y2)
        if d_s < best_d:
            best_d = d_s
            best_s = s
    return best_s


def _promote_boundary_ports(
    trace_segs: Sequence[TraceSegment],
    seg_to_root: Dict[int, int],
    terminals: Sequence[_Terminal],
    flags_list: Sequence[Dict[str, Any]],
    valid_gnds: Sequence[DetectedElement],
    comp_roots: Set[int],
    uf: _IntUnionFind,
    flag_to_root: Dict[int, int],
    w: int,
    h: int,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Promote component-connected wires exiting non-seam tile borders into `EXT_{L,R,T,B}n`."""
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    edge_tol = max(12.0, min(28.0, 0.025 * min(w, h)))
    existing_pts: List[Tuple[float, float]] = [(float(nf["cx"]), float(nf["cy"])) for nf in flags_list]
    existing_pts.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    pin_pts = [(t.x, t.y) for t in terminals if t.kind in ("pin", "ext_port")]
    side_counters: Dict[str, int] = defaultdict(int)
    used_names: Set[str] = {str(nf.get("name", "")).strip().upper() for nf in flags_list}

    cands: List[Tuple[str, float, float, int]] = []
    # Include both border-reaching TraceSegments AND connected border terminals
    for s in trace_segs:
        r_s = uf.find(seg_to_root[s.id])
        if r_s not in comp_roots or math.hypot(s.x2 - s.x1, s.y2 - s.y1) < 14.0:
            continue
        if s.orient == "H":
            x_lo, x_hi = min(s.x1, s.x2), max(s.x1, s.x2)
            sy = 0.5 * (s.y1 + s.y2)
            if ml == 0 and x_lo <= edge_tol:
                cands.append(("L", x_lo, sy, r_s))
            if mr == 0 and x_hi >= (w - 1) - edge_tol:
                cands.append(("R", x_hi, sy, r_s))
        else:
            y_lo, y_hi = min(s.y1, s.y2), max(s.y1, s.y2)
            sx = 0.5 * (s.x1 + s.x2)
            if mt == 0 and y_lo <= edge_tol:
                cands.append(("T", sx, y_lo, r_s))
            if mb == 0 and y_hi >= (h - 1) - edge_tol:
                cands.append(("B", sx, y_hi, r_s))

    for t in terminals:
        if t.kind != "border" or not t.border_side:
            continue
        r_t = uf.find(t.tid)
        if r_t not in comp_roots:
            continue
        if (
            (t.border_side == "L" and ml == 0)
            or (t.border_side == "R" and mr == 0)
            or (t.border_side == "T" and mt == 0)
            or (t.border_side == "B" and mb == 0)
        ):
            cands.append((t.border_side, t.x, t.y, r_t))

    promoted: List[Dict[str, Any]] = []
    root_promoted_pts: Dict[int, List[Tuple[str, float, float]]] = defaultdict(list)
    cands.sort(key=lambda it: (it[0], round(it[2], 1), round(it[1], 1)))
    for eside, ex, ey, s_root in cands:
        if any(math.hypot(ex - fx, ey - fy) <= 36.0 for fx, fy in existing_pts):
            continue
        if any(math.hypot(ex - rx, ey - ry) <= 18.0 for rx, ry in pin_pts):
            continue
        if any(
            (pside == eside and math.hypot(ex - px_p, ey - py_p) <= 140.0)
            or math.hypot(ex - px_p, ey - py_p) <= 96.0
            for pside, px_p, py_p in root_promoted_pts.get(s_root, ())
        ):
            continue
        side_counters[eside] += 1
        pname = f"EXT_{eside}{side_counters[eside]}"
        while pname.upper() in used_names:
            side_counters[eside] += 1
            pname = f"EXT_{eside}{side_counters[eside]}"
        used_names.add(pname.upper())
        nf_dict: Dict[str, Any] = {
            "name": pname,
            "cx": round(float(ex), 1),
            "cy": round(float(ey), 1),
            "is_ground": False,
            "is_external_port": True,
            "edge_side": eside,
            "kind": "boundary_wire",
            "auto_boundary": True,
        }
        flag_to_root[len(flags_list) + len(promoted)] = s_root
        promoted.append(nf_dict)
        existing_pts.append((ex, ey))
        root_promoted_pts[s_root].append((eside, ex, ey))
    return promoted


def _border_edge_for_port(
    el: DetectedElement,
    pside: str,
    px_p: float,
    py_p: float,
    w: int,
    h: int,
    border_reach: float,
) -> Optional[Tuple[str, float, float]]:
    if pside == "B" and (h - 1 - py_p) <= border_reach:
        return ("B", px_p, float(h - 1))
    if pside == "T" and py_p <= border_reach:
        return ("T", px_p, 0.0)
    if pside == "L" and px_p <= border_reach:
        return ("L", 0.0, py_p)
    if pside == "R" and (w - 1 - px_p) <= border_reach:
        return ("R", float(w - 1), py_p)
    if pside not in ("L", "R", "T", "B"):
        dx_o, dy_o = px_p - float(el.cx), py_p - float(el.cy)
        if abs(dy_o) >= abs(dx_o):
            if dy_o > 0 and (h - 1 - py_p) <= border_reach:
                return ("B", px_p, float(h - 1))
            if dy_o < 0 and py_p <= border_reach:
                return ("T", px_p, 0.0)
        else:
            if dx_o > 0 and (w - 1 - px_p) <= border_reach:
                return ("R", float(w - 1), py_p)
            if dx_o < 0 and px_p <= border_reach:
                return ("L", 0.0, py_p)
    return None


def _promote_border_exiting_leads(
    comp_elements: Sequence[DetectedElement],
    terminals: List[_Terminal],
    active_term_ids: Set[int],
    trace_segs: List[TraceSegment],
    seg_to_root: Dict[int, int],
    flags_list: Sequence[Dict[str, Any]],
    promoted_boundary_flags: List[Dict[str, Any]],
    valid_gnds: Sequence[DetectedElement],
    flag_to_root: Dict[int, int],
    comp_roots: Set[int],
    uf: _IntUnionFind,
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    el_masks: Sequence[_MaskLike],
    blocked_px: Optional[np.ndarray],
    stroke_w: float,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """Synthesize border segments & `EXT_{L,R,T,B}n` ports for still-unconnected near-border
    pins whose straight ink lead runs cleanly out to the tile edge."""
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    seam_side = {"L": ml > 0, "T": mt > 0, "R": mr > 0, "B": mb > 0}
    h, w = solid_bin.shape[:2]
    border_reach = max(28.0, min(52.0, 0.045 * float(min(w, h))))
    used_ext_names: Set[str] = {
        str(nf.get("name", "")).strip().upper()
        for nf in (list(flags_list) + list(promoted_boundary_flags))
    }
    ext_pts_existing: List[Tuple[float, float]] = [
        (float(nf["cx"]), float(nf["cy"])) for nf in (list(flags_list) + list(promoted_boundary_flags))
    ]
    ext_pts_existing.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_cnt: Dict[str, int] = defaultdict(int)
    for nf in promoted_boundary_flags:
        es_p = str(nf.get("edge_side") or "")
        if es_p in ("L", "R", "T", "B"):
            side_cnt[es_p] += 1

    solid_u8 = (solid_bin > 0).astype(np.uint8)
    active_by_comp: Dict[int, List[_Terminal]] = defaultdict(list)
    for t in terminals:
        if t.tid in active_term_ids and t.comp_idx >= 0:
            active_by_comp[t.comp_idx].append(t)

    next_sid = (max((s.id for s in trace_segs), default=-1) + 1)
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type in ("ext_port", "gnd") or not el.ports:
            continue
        cur_active = active_by_comp.get(c_idx, [])
        own_mask = el_masks[c_idx]
        for p in el.ports:
            if "x" not in p or "y" not in p:
                continue
            pname = p.get("name")
            px_p, py_p = float(p["x"]), float(p["y"])
            if any(
                (pname is not None and t.port_name == pname) or math.hypot(t.x - px_p, t.y - py_p) <= 14.0
                for t in cur_active
            ):
                continue
            pside = str(p.get("side") or "").upper()
            cand_edge = _border_edge_for_port(el, pside, px_p, py_p, w, h, border_reach)
            if cand_edge is None:
                continue
            eside, ex_b, ey_b = cand_edge
            if any(math.hypot(ex_b - fx, ey_b - fy) <= 24.0 for fx, fy in ext_pts_existing):
                continue
            # Check ray ink coverage strictly outside foreign bodies & blocked lines
            if eside in ("T", "B"):
                ix_c = max(0, min(w - 1, int(round(px_p))))
                ya_r = max(0, int(round(min(py_p, ey_b))))
                yb_r = min(h, int(round(max(py_p, ey_b))) + 1)
                xa_r, xb_r = max(0, ix_c - 3), min(w, ix_c + 4)
                xb0, xb1 = max(0, ix_c - 1), min(w, ix_c + 2)
                if yb_r - ya_r < 2:
                    continue
                sub_body = comp_body_mask[ya_r:yb_r, xb0:xb1] > 0
                if np.any(sub_body) and np.any(sub_body & (own_mask[ya_r:yb_r, xb0:xb1] == 0)):
                    continue
                if blocked_px is not None and float(np.mean(blocked_px[ya_r:yb_r, xa_r:xb_r])) > 0.35:
                    continue
                ray_cov = float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=1).mean())
            else:
                iy_c = max(0, min(h - 1, int(round(py_p))))
                xa_r = max(0, int(round(min(px_p, ex_b))))
                xb_r = min(w, int(round(max(px_p, ex_b))) + 1)
                ya_r, yb_r = max(0, iy_c - 3), min(h, iy_c + 4)
                yb0, yb1 = max(0, iy_c - 1), min(h, iy_c + 2)
                if xb_r - xa_r < 2:
                    continue
                sub_body = comp_body_mask[yb0:yb1, xa_r:xb_r] > 0
                if np.any(sub_body) and np.any(sub_body & (own_mask[yb0:yb1, xa_r:xb_r] == 0)):
                    continue
                if blocked_px is not None and float(np.mean(blocked_px[ya_r:yb_r, xa_r:xb_r])) > 0.35:
                    continue
                ray_cov = float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=0).mean())
            if ray_cov < 0.55:
                continue

            # Create dedicated terminal + border TraceSegment
            new_tid = len(terminals)
            t_new = _Terminal(
                tid=new_tid,
                kind="pin",
                x=px_p,
                y=py_p,
                seed_cells=[],
                comp_idx=c_idx,
                port_name=pname,
                side=eside,
                dist=0,
                from_keypoint=True,
            )
            terminals.append(t_new)
            uf.add(new_tid)
            active_term_ids.add(new_tid)
            active_by_comp[c_idx].append(t_new)
            comp_roots.add(uf.find(new_tid))

            orient_s = "V" if eside in ("T", "B") else "H"
            trace_segs.append(
                TraceSegment(
                    next_sid,
                    orient_s,
                    round(px_p, 1),
                    round(py_p, 1),
                    round(ex_b, 1),
                    round(ey_b, 1),
                    max(1.0, 0.5 * stroke_w),
                )
            )
            seg_to_root[next_sid] = new_tid
            next_sid += 1

            if seam_side.get(eside):
                continue
            side_cnt[eside] += 1
            ename = f"EXT_{eside}{side_cnt[eside]}"
            while ename.upper() in used_ext_names:
                side_cnt[eside] += 1
                ename = f"EXT_{eside}{side_cnt[eside]}"
            used_ext_names.add(ename.upper())
            flag_to_root[len(flags_list) + len(promoted_boundary_flags)] = new_tid
            promoted_boundary_flags.append(
                {
                    "name": ename,
                    "cx": round(float(ex_b), 1),
                    "cy": round(float(ey_b), 1),
                    "is_ground": False,
                    "is_external_port": True,
                    "edge_side": eside,
                    "kind": "boundary_wire",
                    "auto_boundary": True,
                }
            )
            ext_pts_existing.append((ex_b, ey_b))


def _emit_junctions_and_crossings(
    trace_segs: Sequence[TraceSegment],
    cf: WireCostField,
    stroke_w: float,
) -> Tuple[List[TracedJunction], List[TracedCrossing]]:
    """Emit deduplicated `TracedJunction`s and `TracedCrossing`s on surviving nets."""
    tol = max(7.0, stroke_w * 2.8)
    h_segs = [s for s in trace_segs if s.orient == "H"]
    v_segs = [s for s in trace_segs if s.orient == "V"]

    traced_junctions: List[TracedJunction] = []

    def _add_junc(jx: float, jy: float, deg: int, net_nm: str, src: str) -> None:
        if any(math.hypot(jx - tj.x, jy - tj.y) <= 8.0 for tj in traced_junctions):
            return
        traced_junctions.append(TracedJunction(x=round(jx, 1), y=round(jy, 1), degree=deg, net_name=net_nm, source=src))

    # 1. Verified junction priors from the cost field matched to surviving segments
    for jx, jy, deg, src in cf.junction_priors:
        near_h = [s for s in h_segs if point_to_segment_dist(jx, jy, s.x1, s.y1, s.x2, s.y2) <= tol]
        near_v = [s for s in v_segs if point_to_segment_dist(jx, jy, s.x1, s.y1, s.x2, s.y2) <= tol]
        shared_nets = {s.net_name for s in near_h} & {s.net_name for s in near_v}
        if shared_nets:
            _add_junc(jx, jy, deg, sorted(shared_nets)[0], src)

    # 2. Geometric T-junctions & 4-way intersections among same-net surviving segments
    px_tol = max(4.5, stroke_w * 2.0)
    by_net_h: Dict[str, List[TraceSegment]] = defaultdict(list)
    by_net_v: Dict[str, List[TraceSegment]] = defaultdict(list)
    for s in h_segs:
        by_net_h[s.net_name].append(s)
    for s in v_segs:
        by_net_v[s.net_name].append(s)

    for net_nm, hs_list in by_net_h.items():
        vs_list = by_net_v.get(net_nm)
        if not vs_list:
            continue
        for hs in hs_list:
            hx0, hx1 = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            hy = hs.y1
            for vs in vs_list:
                vy0, vy1 = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                vx = vs.x1
                if not (hx0 - px_tol <= vx <= hx1 + px_tol and vy0 - px_tol <= hy <= vy1 + px_tol):
                    continue
                arm_l = vx - hx0 >= px_tol
                arm_r = hx1 - vx >= px_tol
                arm_u = hy - vy0 >= px_tol
                arm_d = vy1 - hy >= px_tol
                deg = int(arm_l) + int(arm_r) + int(arm_u) + int(arm_d)
                if deg >= 3:
                    _add_junc(vx, hy, deg, net_nm, "dot_img" if deg >= 4 else "tee")

    # 3. Insulated 4-way crossings matched to surviving H and V segments
    traced_crossings: List[TracedCrossing] = []
    for cx_p, cy_p, src in cf.crossing_priors:
        best_h = _nearest_segment(h_segs, cx_p, cy_p, tol)
        best_v = _nearest_segment(v_segs, cx_p, cy_p, tol)
        if best_h is None and best_v is None:
            continue
        if any(math.hypot(cx_p - tc.x, cy_p - tc.y) <= 8.0 for tc in traced_crossings):
            continue
        traced_crossings.append(
            TracedCrossing(
                x=round(cx_p, 1),
                y=round(cy_p, 1),
                h_net=best_h.net_name if best_h is not None else "",
                v_net=best_v.net_name if best_v is not None else "",
                source=src,
            )
        )

    return traced_junctions, traced_crossings


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def trace_pin_connectivity(
    no_text_bin: np.ndarray,
    vg: VectorGraph,
    elements: List[DetectedElement],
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
    """Stage 1 Soft-Cost 2-Layer (H/V + Diag) Pin-Seeded Graph Tracer.

    Exact schema & signature parity with `graph_tracer.trace_pin_connectivity`, plus
    optional `cost_field` hook for Stage 3's neural `wire_field.onnx` drop-in.
    """
    h, w = no_text_bin.shape[:2]
    stroke_w = max(1.0, float(getattr(vg, "avg_stroke_width", 1.8) or 1.8))

    # 1. Solid ink, valid grounds, component body masks, dotted outlines
    solid_bin = _fill_small_pinholes(no_text_bin, max_area=10)
    dt = cv2.distanceTransform(solid_bin, cv2.DIST_L2, 5)
    dot_bin, dt_dot = _build_dot_ink_mask(solid_bin, gray, bgr)

    comp_elements = [el for el in elements if el.comp_type != "gnd"]
    raw_gnds = [el for el in elements if el.comp_type == "gnd"]
    valid_gnds = [g for g in raw_gnds if _is_valid_gnd_element(g, solid_bin, comp_elements)]

    comp_body_mask, el_masks, two_pin_is_horiz = _build_component_body_masks(
        h, w, comp_elements, valid_gnds, vg, solid_bin, stroke_w
    )
    comp_owner = _build_comp_owner_image(h, w, el_masks)

    # 2. Build (or use injected) WireCostField — auto-selects Stage 3 neural `wire_field.onnx`
    #    when available (controllable via `RETROSCHEM_WIRE_FIELD=auto|on|off`), falling back
    #    seamlessly to the Stage 1 analytical cost field otherwise.
    #    When `cost_field` is precomputed (e.g. cached 6-ch neural cost field from `layers.py`
    #    or `tiled_layered.py`) OR when 6-ch neural outlines are active on-demand, skip
    #    redundant heuristic `detect_dotted_dashed_outlines(...)` work!
    resolved_dotted_mask: Optional[np.ndarray] = None
    resolved_dotted_counts: Dict[str, int] = dict(dotted_counts or {})
    cf: Optional[WireCostField] = cost_field

    def _resolve_heuristic_dotted_mask() -> Optional[np.ndarray]:
        nonlocal resolved_dotted_counts
        vg_tracks = _vg_border_tracks(vg)
        resolved_tracks: List[Tuple[str, float, float, float]] = []
        if dotted_tracks is not None:
            r_mask: Optional[np.ndarray] = (
                dotted_mask.copy() if (dotted_mask is not None and dotted_mask.shape[:2] == (h, w)) else None
            )
            resolved_dotted_counts = dict(dotted_counts or {})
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
                r_mask = (
                    cv2.bitwise_or(r_mask, dotted_mask)
                    if r_mask is not None
                    else dotted_mask.copy()
                )
            resolved_dotted_counts = dict(dd_res.counts_by_kind or {})
            resolved_tracks = list(getattr(dd_res, "tracks", ()) or ())
        else:
            r_mask = dotted_mask.copy() if (dotted_mask is not None and dotted_mask.shape[:2] == (h, w)) else None
            resolved_dotted_counts = dict(dotted_counts or {})
            resolved_tracks = []
        # Mask any explicit VectorGraph border tracks not crossed by solid perpendicular wires
        if vg_tracks and r_mask is None:
            vg_bm = np.zeros((h, w), dtype=np.uint8)
            for bo, bc, ba, bb in vg_tracks:
                if bo == "H":
                    cv2.line(vg_bm, (int(round(ba)), int(round(bc))), (int(round(bb)), int(round(bc))), 255, 3)
                else:
                    cv2.line(vg_bm, (int(round(bc)), int(round(ba))), (int(round(bc)), int(round(bb))), 255, 3)
            r_mask = vg_bm
            resolved_tracks.extend(vg_tracks)

        # Extend confirmed board-boundary dotted/dash-dot tracks locally across collinear
        # `terminal_post` elements (e.g. PIN_30 / PIN_1 / PIN_8 sitting directly on a dash-dot
        # board divider) so unmasked dashes strictly between posts never short adjacent ports.
        ext_posts_tr = [
            el for el in comp_elements
            if el.comp_type == "ext_port" and str((el.annotations or {}).get("port_kind") or "") == "terminal_post"
        ]
        if resolved_tracks and ext_posts_tr:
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
                    el for el in ext_posts_tr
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
                        ca = np.any(solid_bin[ea0:ea1, ext_lo:ext_hi] > 0, axis=0) if ea1 > ea0 else np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        cb = np.any(solid_bin[eb0:eb1, ext_lo:ext_hi] > 0, axis=0) if eb1 > eb0 else np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        keep = np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        for ci in np.flatnonzero(ca | cb):
                            keep[max(0, int(ci) - cross_pad) : min(ext_hi - ext_lo, int(ci) + cross_pad + 1)] = True
                        safe = (~keep)[np.newaxis, :] & (comp_body_mask[pa0:pa1, ext_lo:ext_hi] == 0) & (solid_bin[pa0:pa1, ext_lo:ext_hi] > 0)
                        r_mask[pa0:pa1, ext_lo:ext_hi][safe] = 255
                    else:
                        ca = np.any(solid_bin[ext_lo:ext_hi, ea0:ea1] > 0, axis=1) if ea1 > ea0 else np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        cb = np.any(solid_bin[ext_lo:ext_hi, eb0:eb1] > 0, axis=1) if eb1 > eb0 else np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        keep = np.zeros(ext_hi - ext_lo, dtype=np.bool_)
                        for ci in np.flatnonzero(ca | cb):
                            keep[max(0, int(ci) - cross_pad) : min(ext_hi - ext_lo, int(ci) + cross_pad + 1)] = True
                        safe = (~keep)[:, np.newaxis] & (comp_body_mask[ext_lo:ext_hi, pa0:pa1] == 0) & (solid_bin[ext_lo:ext_hi, pa0:pa1] > 0)
                        r_mask[ext_lo:ext_hi, pa0:pa1][safe] = 255
        return r_mask

    if cf is None:
        wf_mode = os.environ.get("RETROSCHEM_WIRE_FIELD", "auto").strip().lower()
        neural_attempted = False
        if wf_mode not in ("off", "0", "false", "none") and (bgr is not None or gray is not None):
            try:
                from ..vision_model.wire_field import (
                    build_neural_wire_cost_field,
                    is_neural_outlines_enabled,
                    is_wire_field_available,
                )

                if is_wire_field_available():
                    neural_attempted = True
                    # Only build heuristic `resolved_dotted_mask` when 5-ch legacy model or neural outlines off
                    if not is_neural_outlines_enabled():
                        resolved_dotted_mask = _resolve_heuristic_dotted_mask()
                    bgr_in = (
                        bgr
                        if (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w))
                        else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    )
                    cf = build_neural_wire_cost_field(
                        bgr=bgr_in,
                        gray=gray,
                        no_text_bin=no_text_bin,
                        elements=comp_elements,
                        el_masks=el_masks,
                        stroke_w=stroke_w,
                        comp_body_mask=comp_body_mask,
                        ocr_tokens=ocr_tokens,
                        yolo_junctions=yolo_junctions,
                        yolo_crossings=yolo_crossings,
                        core_bar_mask=core_bar_mask,
                        dotted_mask=resolved_dotted_mask,
                    )
            except Exception:
                if wf_mode in ("on", "1", "true", "force"):
                    raise
                cf = None
        if cf is None:
            if not neural_attempted or resolved_dotted_mask is None:
                resolved_dotted_mask = _resolve_heuristic_dotted_mask()
            cf = build_analytical_wire_cost_field(
                no_text_bin,
                stroke_w=stroke_w,
                comp_elements=comp_elements,
                comp_body_mask=comp_body_mask,
                gray=gray,
                bgr=bgr,
                ocr_tokens=ocr_tokens,
                yolo_junctions=yolo_junctions,
                yolo_crossings=yolo_crossings,
                core_bar_mask=core_bar_mask,
                dotted_mask=resolved_dotted_mask,
                solid_bin=solid_bin,
                dt=dt,
                dot_bin=dot_bin,
                dt_dot=dt_dot,
            )

    # A detected GND symbol's horizontal top bar + hatch ticks can never be a bare 4-way
    # wire crossing; clear any spurious `bare_img` crossing stamped right on a valid GND
    # anchor so the incoming ground lead connects cleanly into the GND terminal.
    if valid_gnds and cf.crossing_priors:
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

    flags_list = list(net_flags or [])

    # Component-free diagnostic / test shortcut (e.g. dotted-line masking unit test with elements=[])
    if not comp_elements and not valid_gnds and not flags_list:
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

    # 3. Seed terminals & build sparse 2-layer CSR graph
    terminals, direct_bridges = _seed_all_terminals(
        comp_elements=comp_elements,
        el_masks=el_masks,
        two_pin_is_horiz=two_pin_is_horiz,
        valid_gnds=valid_gnds,
        net_flags=flags_list,
        cf=cf,
        comp_owner=comp_owner,
        stroke_w=stroke_w,
        promote_boundary_ports=promote_boundary_ports,
        seam_margins_px=seam_margins_px,
    )
    lg = _build_two_layer_csr_graphs(cf, terminals)

    # 4. Two-Pass Voronoi Dijkstra + Path-Verified Kruskal + Degree-0 Pin Rescue
    uf, accepted_paths, repair_stats = _run_voronoi_kruskal_and_rescue(
        terminals=terminals,
        direct_bridges=direct_bridges,
        lg=lg,
        cf=cf,
        comp_owner=comp_owner,
        stroke_w=stroke_w,
        two_pin_comp_ids=set(two_pin_is_horiz.keys()),
        comp_elements=comp_elements,
    )

    # 5. Unify all valid ground symbols into one GND node AFTER tracing physical bus paths
    gnd_node_id = len(terminals) + 100000
    uf.add(gnd_node_id)
    for t in terminals:
        if t.kind == "gnd":
            uf.union(gnd_node_id, t.tid)

    # 6. Simplify accepted paths into coalesced orthogonal TraceSegments
    net_raw_segs: Dict[int, List[Tuple[str, float, float, float, float]]] = defaultdict(list)
    for ta_id, _, rcl_p in accepted_paths:
        r_net = uf.find(ta_id)
        segs_p = _path_to_orthogonal_segments(rcl_p, cf, comp_body_mask, stroke_w)
        if segs_p:
            net_raw_segs[r_net].extend(segs_p)

    trace_segs, seg_to_root = _coalesce_net_segments(net_raw_segs, comp_body_mask, stroke_w)

    # 7. Attach net flags (both seeded & nearest traced segment within 42px) and unify global rails
    flag_to_root: Dict[int, int] = {}
    global_name_to_node: Dict[str, int] = {"0": gnd_node_id}

    # First bind flags that directly connected during Voronoi tracing
    root_member_cnt: Dict[int, int] = defaultdict(int)
    for t in terminals:
        root_member_cnt[uf.find(t.tid)] += 1
    for t in terminals:
        if t.kind == "flag" and t.flag_idx >= 0 and root_member_cnt[uf.find(t.tid)] >= 2:
            flag_to_root[t.flag_idx] = uf.find(t.tid)

    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_global = _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
        if nf_idx not in flag_to_root:
            near_s = _nearest_segment(trace_segs, fx, fy, 42.0)
            if near_s is not None:
                flag_to_root[nf_idx] = uf.find(seg_to_root[near_s.id])
        if nf_idx in flag_to_root and is_global:
            gkey = "0" if fname == "0" else fname.upper()
            r_f = flag_to_root[nf_idx]
            if gkey in global_name_to_node:
                uf.union(global_name_to_node[gkey], r_f)
            else:
                global_name_to_node[gkey] = r_f

    # 8. Component-anchored net roots & boundary port promotion
    has_non_port_comps = any(el.comp_type != "ext_port" for el in comp_elements)

    def _is_anchor_comp(c_idx: int) -> bool:
        if not has_non_port_comps:
            return True
        if c_idx < 0 or c_idx >= len(comp_elements):
            return False
        el = comp_elements[c_idx]
        if el.comp_type != "ext_port":
            return True
        return str((el.annotations or {}).get("port_kind") or "") in ("terminal_post", "square_pad")

    # Refresh counts after GND & global rail unification
    root_terms: Dict[int, List[_Terminal]] = defaultdict(list)
    for t in terminals:
        root_terms[uf.find(t.tid)].append(t)

    # A pin terminal is active/connected if its net has >= 2 terminals, or is GND, or has a flag
    flag_roots_set = {uf.find(r) for r in flag_to_root.values()}
    gnd_root = uf.find(gnd_node_id)
    active_term_ids: Set[int] = set()
    for t in terminals:
        r_t = uf.find(t.tid)
        if len(root_terms[r_t]) >= 2 or r_t == gnd_root or r_t in flag_roots_set:
            active_term_ids.add(t.tid)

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
            blocked_px=cf.blocked_px,
            stroke_w=stroke_w,
            seam_margins_px=seam_margins_px,
        )
    all_flags_list = list(flags_list) + promoted_boundary_flags

    # 9. Deterministic net naming ("0", global rail flags, unique non-global flags, N001..)
    root_to_name: Dict[int, str] = {uf.find(gnd_node_id): "0"}
    used_net_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_global_rail_flag_name(fname, bool(nf.get("is_ground"))):
            if fname not in used_net_names:
                root_to_name[r] = fname
                used_net_names.add(fname)

    non_global_counts: Dict[str, int] = defaultdict(int)
    for nf in all_flags_list:
        fn = str(nf["name"]).strip()
        if not _is_global_rail_flag_name(fn, bool(nf.get("is_ground"))):
            non_global_counts[fn.upper()] += 1
    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = str(nf["name"]).strip()
        if (
            r not in root_to_name
            and not _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
            and non_global_counts[fname.upper()] == 1
            and fname not in used_net_names
            and not re.fullmatch(r"\d+(?:\.\d+)?V", fname.upper())
        ):
            root_to_name[r] = fname
            used_net_names.add(fname)

    all_roots_pos: Dict[int, Tuple[float, float]] = {}
    for s in trace_segs:
        r = uf.find(seg_to_root[s.id])
        pt = (min(s.y1, s.y2), min(s.x1, s.x2))
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt
    for t in terminals:
        if t.tid not in active_term_ids:
            continue
        r = uf.find(t.tid)
        pt = (t.y, t.x)
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt

    auto_n = 1
    for r in sorted(all_roots_pos.keys(), key=lambda k: all_roots_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_net_names:
                auto_n += 1
            name = f"N{auto_n:03d}"
            root_to_name[r] = name
            used_net_names.add(name)

    for s in trace_segs:
        s.net_name = root_to_name[uf.find(seg_to_root[s.id])]

    # 10. Prune unanchored border-to-border segments (preserving multi-seam tile corridors)
    if prune_unanchored_segments and comp_elements and trace_segs:
        keep_nets: Set[str] = {root_to_name[uf.find(r)] for r in comp_roots if uf.find(r) in root_to_name}
        if seam_margins_px is not None and any(m > 0 for m in seam_margins_px):
            ml, mt, mr, mb = seam_margins_px
            edge_tol = 36.0
            by_net_all: Dict[str, List[TraceSegment]] = defaultdict(list)
            for s in trace_segs:
                by_net_all[s.net_name].append(s)
            for net_nm, nsegs in by_net_all.items():
                if net_nm in keep_nets:
                    continue
                sides: Set[str] = set()
                for s in nsegs:
                    for x_p, y_p in ((s.x1, s.y1), (s.x2, s.y2)):
                        if ml > 0 and x_p <= edge_tol:
                            sides.add("L")
                        if mr > 0 and x_p >= w - edge_tol:
                            sides.add("R")
                        if mt > 0 and y_p <= edge_tol:
                            sides.add("T")
                        if mb > 0 and y_p >= h - edge_tol:
                            sides.add("B")
                if len(sides) >= 2:
                    keep_nets.add(net_nm)
        trace_segs = [s for s in trace_segs if s.net_name in keep_nets]

    # 11. Emit junctions, crossings, PinTouches & element_pin_nets
    traced_junctions, traced_crossings = _emit_junctions_and_crossings(trace_segs, cf, stroke_w)

    comp_touches: Dict[int, List[PinTouch]] = {i: [] for i in range(len(comp_elements))}
    net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    element_pin_nets: Dict[str, Dict[str, str]] = {el.id: {} for el in comp_elements}
    dup_touch_r = max(7.0, stroke_w * 2.5)

    # Keypoint touches first, then non-duplicate rim touches
    pin_terms = [t for t in terminals if t.tid in active_term_ids and t.kind in ("pin", "ext_port") and t.comp_idx >= 0]
    pin_terms.sort(key=lambda t: (t.comp_idx, 0 if t.from_keypoint else 1, t.dist))

    # Track per-transistor connected named keypoints so once all 3 B/C/E (or G/D/S)
    # leads are cleanly connected, a grazing 4th-net rim touch never creates a bogus Bucket B!
    tr_kp_ports_by_comp: Dict[int, Set[str]] = defaultdict(set)
    tr_kp_nets_by_comp: Dict[int, Set[str]] = defaultdict(set)
    for t in pin_terms:
        if t.from_keypoint and t.port_name and comp_elements[t.comp_idx].comp_type in _TRANSISTOR_TYPES:
            r_t = uf.find(t.tid)
            if r_t in root_to_name:
                tr_kp_ports_by_comp[t.comp_idx].add(str(t.port_name).upper())
                tr_kp_nets_by_comp[t.comp_idx].add(root_to_name[r_t])

    for t in pin_terms:
        r_t = uf.find(t.tid)
        if r_t not in root_to_name:
            continue
        tnet = root_to_name[r_t]
        tlist = comp_touches[t.comp_idx]
        el_t = comp_elements[t.comp_idx]
        if (
            not t.from_keypoint
            and el_t.comp_type in _TRANSISTOR_TYPES
            and len(tr_kp_ports_by_comp.get(t.comp_idx, ())) >= 3
            and tnet not in tr_kp_nets_by_comp.get(t.comp_idx, ())
        ):
            continue
        if not t.from_keypoint and any(
            pt.net_name == tnet and math.hypot(t.x - pt.x, t.y - pt.y) <= dup_touch_r
            for pt in tlist
        ):
            continue
        tlist.append(
            PinTouch(
                x=t.x,
                y=t.y,
                net_name=tnet,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
        )
        net_to_comp_indices[tnet].add(t.comp_idx)
        if t.port_name:
            element_pin_nets[el_t.id][t.port_name] = tnet

        # For ringed transistors whose YOLO keypoint sits deep inside `0.75 * ring_R`
        # (e.g. partial/border transistors with low keypoint conf < 0.5), also emit an
        # on-circle rim exit touch along the keypoint's seed exit direction so
        # `resolve_transistor_pins` / `detect_inline_transistor_pins` never drop the lead!
        if t.from_keypoint and el_t.comp_type in _TRANSISTOR_TYPES and t.seed_cells:
            ring_t = (el_t.annotations or {}).get("body_ring")
            if ring_t is not None and len(ring_t) >= 3 and float(ring_t[2]) > 4.0:
                rcx_t, rcy_t, r_rad_t = float(ring_t[0]), float(ring_t[1]), float(ring_t[2])
                if math.hypot(t.x - rcx_t, t.y - rcy_t) < 0.78 * r_rad_t:
                    sx_e, sy_e = lat_to_px(t.seed_cells[0][0], t.seed_cells[0][1], cf.stride, h, w)
                    dx_e, dy_e = sx_e - rcx_t, sy_e - rcy_t
                    dl_e = math.hypot(dx_e, dy_e)
                    if dl_e >= 0.78 * r_rad_t:
                        rx_proj = rcx_t + (dx_e / dl_e) * r_rad_t
                        ry_proj = rcy_t + (dy_e / dl_e) * r_rad_t
                        # Only dedup against touches already on/outside the ring (never against the inside-ring kp itself!)
                        if not any(
                            pt.net_name == tnet
                            and math.hypot(pt.x - rcx_t, pt.y - rcy_t) >= 0.78 * r_rad_t
                            and math.hypot(rx_proj - pt.x, ry_proj - pt.y) <= dup_touch_r
                            for pt in tlist
                        ):
                            tlist.append(
                                PinTouch(
                                    x=rx_proj,
                                    y=ry_proj,
                                    net_name=tnet,
                                    port_name=None,
                                    side=t.side,
                                    dist=t.dist,
                                    from_keypoint=False,
                                )
                            )

    flag_to_net: Dict[int, str] = {
        nf_idx: root_to_name[uf.find(r)]
        for nf_idx, r in flag_to_root.items()
        if uf.find(r) in root_to_name
    }

    return GraphTraceResult(
        element_pin_nets=element_pin_nets,
        comp_touches=comp_touches,
        traced_segments=trace_segs,
        traced_junctions=traced_junctions,
        traced_crossings=traced_crossings,
        valid_gnd_elements=valid_gnds,
        comp_elements=comp_elements,
        flag_to_net=flag_to_net,
        crossing_zones=list(cf.crossing_zones),
        net_to_comp_indices=dict(net_to_comp_indices),
        two_pin_is_horiz=two_pin_is_horiz,
        repair_stats=repair_stats,
        dotted_counts=resolved_dotted_counts,
        promoted_boundary_flags=promoted_boundary_flags,
    )


__all__ = [
    "trace_pin_connectivity",
]
