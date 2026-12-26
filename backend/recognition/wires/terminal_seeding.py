"""Stage 5 wire-tracing terminal seeding on the tracing lattice.

Seeds component keypoint ports, rim fallback blobs, external ports, ground symbols,
net flags, and tile border/seam exits by bridging ``work_px`` geometry to ``wire_lattice``
cells. Layer 2 of ``backend.recognition.wires``: depends strictly on ``schema``,
``profiles``, and ``body_masks``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.common.scale import param as _sp, px as _spx
from backend.recognition.core.types import Element, Pin

from .body_masks import _gnd_anchor_px, _is_diagonal_element, _is_tapped_coil
from .profiles import ComponentWireProfile, get_element_wire_profile
from .schema import (
    _DIR_VECS,
    _DirectBridge,
    _OPPOSITE_SIDE,
    _Terminal,
    _TraceEnv,
    lat_to_px,
    px_to_lat,
)

_K5 = np.ones((5, 5), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


@dataclass
class _RayProbeState:
    """Mutable per-ray state accumulated while probing outward from a port along one direction.

    Tracks collected ink, soft-cost, and crossing seed cells in ``wire_lattice``,
    direct foreign-body hits in ``work_px``, and step counters across perpendicular sweeps.
    """

    c_idx: int
    offs_ordered: Sequence[int]
    core_perp: int
    min_hv: np.ndarray
    probe_h_only: bool
    probe_v_only: bool
    has_neural_outline: bool
    crossed_xing: bool = False
    saw_ink_outside_own: bool = False
    saw_ink_on_ray: bool = False
    steps_outside_own: int = 0
    direct_hit: Optional[Tuple[int, float, float, int]] = None
    ink_cells: List[Tuple[int, int]] = field(default_factory=list)
    soft_cells: List[Tuple[int, int]] = field(default_factory=list)
    xing_cells: List[Tuple[int, int]] = field(default_factory=list)
    seen_ink: Set[Tuple[int, int]] = field(default_factory=set)
    seen_soft: Set[Tuple[int, int]] = field(default_factory=set)
    seen_xing: Set[Tuple[int, int]] = field(default_factory=set)
    first_ink_step: Optional[int] = None
    first_soft_step: Optional[int] = None


# ---------------------------------------------------------------------------
# Pin Direction & Outward Ray Probing Helpers
# ---------------------------------------------------------------------------


def _transistor_control_side(el: Element) -> Optional[str]:
    """Find the bounding-box side of a transistor's base (``B``) or gate (``G``) control pin.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``el`` (``Element`` whose ``pins`` carry pin names and cardinal ``side`` tags).
    Outputs: Cardinal side string (``"L"``, ``"R"``, ``"T"``, or ``"B"``) for the first
        ``B``/``G`` pin, or ``None`` if no control pin has a valid cardinal side.
    """
    for pt_c in el.pins:
        if str(pt_c.name or "").upper() in ("B", "G", "G1", "G2") and pt_c.side in _DIR_VECS:
            return str(pt_c.side)
    return None


def _is_ind_tap_port(port: Pin, prof: ComponentWireProfile) -> bool:
    """Determine whether a component pin represents a middle or center tap on a coil element.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``port`` (``Pin`` with ``name`` and ``is_middle_tap``), ``prof`` (``ComponentWireProfile``).
    Outputs: ``True`` if ``prof.is_coil`` is set and ``port`` is marked ``is_middle_tap``,
        named ``"CT"``, or prefixed with ``"tap"``; otherwise ``False``.
    """
    if not prof.is_coil:
        return False
    pname = str(port.name or "").strip()
    return bool(port.is_middle_tap) or pname.lower().startswith("tap") or pname.upper() == "CT"


def _port_probe_directions(
    el: Element,
    port: Pin,
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
    prof: Optional[ComponentWireProfile] = None,
) -> List[Tuple[float, float]]:
    """Build deduplicated outward unit probe vectors for one component port.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``el`` (``Element`` in ``work_px``), ``port`` (``Pin`` in ``work_px``),
        ``is_transistor`` (``bool``), ``tr_ctrl_side`` (``Optional[str]`` control pin side),
        ``prof`` (``Optional[ComponentWireProfile]``).
    Outputs: Ordered ``List[Tuple[float, float]]`` of deduplicated unit ``(ox, oy)``
        directions in ``work_px`` (cosine similarity <= 0.92), ordered by ``lead_exit_dir``,
        coil-tap or transistor rules, cardinal side, and radial outward vector.
    """
    p = prof if prof is not None else get_element_wire_profile(el)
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
    if exit_dir in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[exit_dir])
    if _is_ind_tap_port(port, p):
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        base_d = str(exit_dir or pside or "").upper()
        if base_d in _OPPOSITE_SIDE:
            cand_dirs.append(_DIR_VECS[_OPPOSITE_SIDE[base_d]])
        elif str(el.rotation or "R0").upper() in ("R90", "R270"):
            cand_dirs.extend([(0.0, -1.0), (0.0, 1.0)])
        else:
            cand_dirs.extend([(-1.0, 0.0), (1.0, 0.0)])
    elif is_transistor or p.probe_dir_mode == "transistor":
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append(rad_vec)
        if str(pname or "").upper() in ("C", "E", "D", "S") and tr_ctrl_side in _DIR_VECS:
            if tr_ctrl_side in ("L", "R"):
                cand_dirs.append((0.0, -1.0 if py_f <= el.cy else 1.0))
            else:
                cand_dirs.append((-1.0 if px_f <= el.cx else 1.0, 0.0))
            cand_dirs.append(_DIR_VECS[_OPPOSITE_SIDE[tr_ctrl_side]])
    elif p.probe_dir_mode == "ind":
        # Inductor / IF-coil end pins (p0/p1) may exit either axially along the winding spine
        # OR sideways at 90 degrees out of the top/bottom (or left/right) end loop.
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        _, _, bw_i, bh_i = el.bbox
        is_vert_coil = pside in ("T", "B") or (pside not in ("L", "R") and bh_i >= bw_i)
        if is_vert_coil:
            side_order = [(-1.0, 0.0), (1.0, 0.0)] if px_f <= el.cx else [(1.0, 0.0), (-1.0, 0.0)]
        else:
            side_order = [(0.0, -1.0), (0.0, 1.0)] if py_f <= el.cy else [(0.0, 1.0), (0.0, -1.0)]
        cand_dirs.extend(side_order)
        cand_dirs.append(rad_vec)
    elif p.probe_dir_mode == "cardinal_only" and pside in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[pside])
    elif el.comp_type in ("diode", "zener", "cap", "polcap", "varcap") and _is_diagonal_element(el):
        # Diagonal 45-degree component (e.g., rectifier bridge diode or parallel snubber cap):
        # probe outward along the pin-to-pin axis and canonical 45-degree diagonal first,
        # falling back to the two bracketing cardinals of that quadrant if a keypoint is shifted.
        other_pins = [
            pt for pt in (el.pins or ())
            if pt is not port and pt.x is not None and pt.y is not None
        ]
        qx, qy = rad_vec
        if other_pins:
            op = other_pins[0]
            adx, ady = px_f - float(op.x), py_f - float(op.y)
            alen = math.hypot(adx, ady)
            if alen >= 4.0:
                qx, qy = adx / alen, ady / alen
                cand_dirs.append((qx, qy))
        sx = 1.0 if qx >= 0.0 else -1.0
        sy = 1.0 if qy >= 0.0 else -1.0
        inv_s2 = 0.70710678
        cand_dirs.append((sx * inv_s2, sy * inv_s2))
        cand_dirs.append(rad_vec)
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append((sx, 0.0))
        cand_dirs.append((0.0, sy))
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
    """Compute the outward ray reach needed for a transistor pin to exit its bounding box.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``bbox`` (``(bx, by, bw, bh)`` in ``work_px``), ``px_f``/``py_f`` (pin origin in
        ``work_px``), ``ox``/``oy`` (unit ray vector), ``base_step_out`` (``int`` floor in
        ``work_px``), ``stroke_w`` (``float`` stroke width in ``work_px``).
    Outputs: Maximum ray length in ``work_px`` (``int``), at least ``base_step_out`` and
        capped at ``0.72 * max(bw, bh)`` beyond the bbox exit margin.
    """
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
    """Test whether a single full-resolution pixel contains wire ink.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``xx``/``yy`` (``int`` coordinates in ``work_px``), ``ink_px_ref``
        (``Optional[np.ndarray]`` ``(H, W)`` wire ink strength), ``solid_bin_ref``
        (``Optional[np.ndarray]`` ``(H, W)`` binary ink mask), ``has_neural_outline``
        (``bool`` suppressing ``solid_bin_ref`` fallback when ``ink_px_ref`` is active).
    Outputs: ``True`` if ``ink_px_ref[yy, xx] >= 0.35`` (or ``solid_bin_ref[yy, xx] > 0``
        when permitted), otherwise ``False``.
    """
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
    probe: _RayProbeState,
    env: _TraceEnv,
) -> None:
    """Record single-axis crossing seed cells when an outward pin ray enters a bare crossing zone.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``cx_s``/``cy_s`` (ray sample in ``work_px``), ``ox``/``oy`` (unit ray vector),
        ``step`` (``int`` step index in ``work_px``), ``probe`` (``_RayProbeState``),
        ``env`` (``_TraceEnv``).
    Outputs: ``None``; mutates ``probe.xing_cells``, ``probe.seen_xing``, and
        ``probe.first_ink_step`` in place with qualifying ``wire_lattice`` ``(r, c)`` cells.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    for off in (0, -1, 1, -stride, stride):
        sx_i = int(round(cx_s - oy * off))
        sy_i = int(round(cy_s + ox * off))
        if not (0 <= sx_i < w and 0 <= sy_i < h) or int(env.comp_owner[sy_i, sx_i]) >= 0:
            continue
        r, c = px_to_lat(sx_i, sy_i, stride, lh, lw)
        min_sup_x = 0.25 if abs(off) <= 1 else 0.75
        if not cf.comp_body_lat[r, c] and not env.blocked_lat[r, c] and cf.ink_support[r, c] >= min_sup_x:
            if (r, c) not in probe.seen_xing:
                probe.seen_xing.add((r, c))
                probe.xing_cells.append((r, c))
                if probe.first_ink_step is None:
                    probe.first_ink_step = max(0, step)


def _are_both_coils(c_idx: int, other_ci: int, env: _TraceEnv) -> bool:
    """Return True when both component indices refer to inductor/coil elements.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx``/``other_ci`` (``int`` indices into ``env.comp_elements``), ``env``
        (``_TraceEnv``).
    Outputs: ``True`` if both indices are valid and have ``comp_type`` in
        ``("ind", "ind_tapped")``; otherwise ``False``.
    """
    els = env.comp_elements
    if not (0 <= c_idx < len(els) and 0 <= other_ci < len(els)):
        return False
    return (
        els[c_idx].comp_type in ("ind", "ind_tapped")
        and els[other_ci].comp_type in ("ind", "ind_tapped")
    )


def _direct_hit_allowed(
    c_idx: int,
    other_ci: int,
    step: int,
    probe: _RayProbeState,
    env: _TraceEnv,
) -> bool:
    """Verify whether a ray hitting another component body represents an electrical contact.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx``/``other_ci`` (``int`` component indices), ``step`` (``int`` ray step
        in ``work_px``), ``probe`` (``_RayProbeState``), ``env`` (``_TraceEnv``).
    Outputs: ``True`` if wire ink was observed outside the source body or a tight non-coil
        butt contact occurred with ink on the ray; ``False`` across empty air gaps between
        two coils (e.g. magnetically coupled transformer windings).
    """
    if probe.saw_ink_outside_own:
        return True
    if _are_both_coils(c_idx, other_ci, env):
        return False
    return (
        (probe.steps_outside_own <= 2 and probe.saw_ink_on_ray)
        or (step <= 6 and probe.saw_ink_on_ray)
    )


def _sweep_probe_step_offsets(
    cx_s: float,
    cy_s: float,
    ox: float,
    oy: float,
    step: int,
    probe: _RayProbeState,
    env: _TraceEnv,
) -> None:
    """Sweep centerline-first perpendicular offsets at one ray step to collect seed cells or direct hits.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``cx_s``/``cy_s`` (ray centerline point in ``work_px``), ``ox``/``oy`` (unit ray
        vector), ``step`` (``int`` step in ``work_px``), ``probe`` (``_RayProbeState``),
        ``env`` (``_TraceEnv``).
    Outputs: ``None``; mutates ``probe`` in place with ``wire_lattice`` ``ink_cells`` and
        ``soft_cells``, ink-seen flags, and any ``work_px`` foreign-body ``direct_hit``.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    found_core_this_step = False
    for off in probe.offs_ordered:
        if (found_core_this_step and abs(off) > probe.core_perp) or (probe.crossed_xing and abs(off) > 1):
            break
        sx_i = int(round(cx_s - oy * off))
        sy_i = int(round(cy_s + ox * off))
        if not (0 <= sx_i < w and 0 <= sy_i < h):
            continue
        oc = int(env.comp_owner[sy_i, sx_i])
        if oc >= 0:
            if (
                oc != probe.c_idx
                and probe.direct_hit is None
                and abs(off) <= 2
                and step >= 0
                and _direct_hit_allowed(probe.c_idx, oc, step, probe, env)
            ):
                probe.direct_hit = (oc, float(sx_i), float(sy_i), max(0, step))
            continue
        if abs(off) <= 2 and step >= 0 and _px_has_wire_ink(sx_i, sy_i, cf.ink_px, cf.solid_bin, probe.has_neural_outline):
            probe.saw_ink_outside_own = True
            probe.saw_ink_on_ray = True
        r, c = px_to_lat(sx_i, sy_i, stride, lh, lw)
        if cf.comp_body_lat[r, c] or env.blocked_lat[r, c] or env.no_sw[r, c]:
            continue
        in_diag_wire = (
            cf.diag_zone_lat is not None
            and bool(cf.diag_zone_lat[r, c])
            and float(cf.cost_d[r, c]) < 10.0
        )
        if not in_diag_wire and (
            (probe.probe_h_only and cf.cost_h[r, c] >= 100.0)
            or (probe.probe_v_only and cf.cost_v[r, c] >= 100.0)
        ):
            continue
        if cf.ink_support[r, c] >= 0.25:
            probe.saw_ink_outside_own = True
            if abs(off) <= probe.core_perp:
                found_core_this_step = True
            if (r, c) not in probe.seen_ink:
                probe.seen_ink.add((r, c))
                probe.ink_cells.append((r, c))
                if probe.first_ink_step is None:
                    probe.first_ink_step = max(0, step)
        elif (probe.min_hv[r, c] <= 26.0 or float(cf.cost_d[r, c]) <= 26.0) and not probe.crossed_xing:
            if (r, c) not in probe.seen_soft:
                probe.seen_soft.add((r, c))
                probe.soft_cells.append((r, c))
                if probe.first_soft_step is None:
                    probe.first_soft_step = max(0, step)


def _probe_port_exit_cells(
    px_f: float,
    py_f: float,
    ox: float,
    oy: float,
    max_step_out: int,
    perp_half: int,
    c_idx: int,
    env: _TraceEnv,
    min_hv: Optional[np.ndarray] = None,
    *,
    skip_sweep_inside_own: bool = False,
) -> Tuple[List[Tuple[int, int]], Optional[Tuple[int, float, float, int]], int, bool]:
    """Step outward from a port coordinate to find the first walkable lattice seed cells outside its body.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``px_f``/``py_f`` (port origin in ``work_px``), ``ox``/``oy`` (unit ray vector),
        ``max_step_out``/``perp_half`` (``int`` ray reach and sweep half-width in ``work_px``),
        ``c_idx`` (``int`` component index), ``env`` (``_TraceEnv``), ``min_hv``
        (``Optional[np.ndarray]`` ``(lh, lw)`` minimum H/V cost in ``wire_lattice``),
        ``skip_sweep_inside_own`` (``bool``; when ``True``, defer perpendicular offset sweeps
        until the ray centerline exits ``c_idx``'s own body mask).
    Outputs: 4-tuple ``(seed_cells, direct_hit, first_step, locked_axis)`` containing
        ``wire_lattice`` ``(r, c)`` seeds, optional ``(other_ci, hit_x, hit_y, step)`` in
        ``work_px``, first-hit step distance, and whether a crossing zone locked the axis.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride

    offs_ordered: List[int] = [0]
    for d_o in range(1, perp_half + 1):
        offs_ordered.extend((-d_o, d_o))

    has_neural_outline = cf.p_outline is not None
    probe = _RayProbeState(
        c_idx=c_idx,
        offs_ordered=offs_ordered,
        core_perp=max(2, int(round(env.stroke_w * 1.1))),
        min_hv=min_hv if min_hv is not None else np.minimum(cf.cost_h, cf.cost_v),
        probe_h_only=has_neural_outline and abs(ox) > 0.90 and abs(oy) < 0.15,
        probe_v_only=has_neural_outline and abs(oy) > 0.90 and abs(ox) < 0.15,
        has_neural_outline=has_neural_outline,
    )

    for step in range(-2, max_step_out + 1):
        cx_s, cy_s = px_f + ox * step, py_f + oy * step
        cxi, cyi = int(round(cx_s)), int(round(cy_s))
        if not (0 <= cxi < w and 0 <= cyi < h):
            if step >= 2:
                break
            continue

        oc_c = int(env.comp_owner[cyi, cxi])
        if step >= 0 and _px_has_wire_ink(cxi, cyi, cf.ink_px, cf.solid_bin, has_neural_outline):
            probe.saw_ink_on_ray = True
        if step >= 0 and oc_c >= 0 and oc_c != c_idx:
            if _direct_hit_allowed(c_idx, oc_c, step, probe, env):
                probe.direct_hit = (oc_c, float(cxi), float(cyi), max(0, step))
            break
        if step >= 0 and oc_c == -1:
            probe.steps_outside_own += 1
            if _px_has_wire_ink(cxi, cyi, cf.ink_px, cf.solid_bin, has_neural_outline):
                probe.saw_ink_outside_own = True

        if skip_sweep_inside_own and oc_c == c_idx:
            continue

        rc_r, rc_c = px_to_lat(cx_s, cy_s, stride, lh, lw)
        if step >= 1 and env.no_sw[rc_r, rc_c]:
            if probe.ink_cells:
                break
            probe.crossed_xing = True
            _collect_crossing_exit_cells(cx_s, cy_s, ox, oy, step, probe, env)
            continue

        _sweep_probe_step_offsets(cx_s, cy_s, ox, oy, step, probe, env)
        if probe.first_ink_step is not None and probe.ink_cells and step >= probe.first_ink_step + max(1, stride):
            break

    if probe.ink_cells:
        if probe.crossed_xing and probe.xing_cells:
            return list(dict.fromkeys(probe.xing_cells[:4] + probe.ink_cells[:3])), probe.direct_hit, int(probe.first_ink_step or 0), True
        return probe.ink_cells[:5], probe.direct_hit, int(probe.first_ink_step or 0), False
    if probe.xing_cells:
        return probe.xing_cells[:4], probe.direct_hit, int(probe.first_ink_step or 0), True
    if probe.soft_cells:
        return probe.soft_cells[:3], probe.direct_hit, int(probe.first_soft_step or 0), False
    return [], probe.direct_hit, max_step_out, False


# ---------------------------------------------------------------------------
# Per-Kind Terminal Seeders
# ---------------------------------------------------------------------------


def _continuing_wire_len(
    cells_chk: Sequence[Tuple[int, int]],
    d_ox: float,
    d_oy: float,
    env: _TraceEnv,
) -> int:
    """Count consecutive outward lattice steps with continuing wire ink from a candidate exit cell.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``cells_chk`` (``Sequence[(r, c)]`` seed cells in ``wire_lattice``), ``d_ox``/``d_oy``
        (unit outward direction in ``work_px``), ``env`` (``_TraceEnv``).
    Outputs: Integer run count (``0..6``) of consecutive outward ``wire_lattice`` cells with
        ``ink_support >= 0.25`` outside component bodies and blocked masks.
    """
    if not cells_chk:
        return 0
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    best_run = 0
    for r_s, c_s in cells_chk[:3]:
        sx0, sy0 = lat_to_px(r_s, c_s, stride, h, w)
        run_ok = 0
        for k_st in range(1, 7):
            nx_p = sx0 + d_ox * (k_st * stride)
            ny_p = sy0 + d_oy * (k_st * stride)
            if not (0 <= nx_p < w and 0 <= ny_p < h):
                break
            r_n, c_n = px_to_lat(nx_p, ny_p, stride, lh, lw)
            if cf.comp_body_lat[r_n, c_n] or env.blocked_lat[r_n, c_n]:
                break
            if cf.ink_support[r_n, c_n] >= 0.25:
                run_ok += 1
            else:
                break
        if run_ok > best_run:
            best_run = run_ok
    return best_run


def _seed_ext_port_terminal(
    c_idx: int,
    el: Element,
    ext_port_infos: Sequence[Tuple[int, float, float, float]],
    env: _TraceEnv,
    min_hv: np.ndarray,
) -> Optional[_Terminal]:
    """Seed one external-port element while preventing adjacent header posts from stealing seeds.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx`` (``int`` component index), ``el`` (``Element`` in ``work_px``),
        ``ext_port_infos`` (``Sequence[(comp_idx, cx, cy, radius)]`` in ``work_px``),
        ``env`` (``_TraceEnv``), ``min_hv`` (``np.ndarray`` ``(lh, lw)`` in ``wire_lattice``).
    Outputs: ``_Terminal`` (``kind="ext_port"``) populated with non-crossing ``wire_lattice``
        seed cells, or ``None`` if no walkable seed cell is found.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    stroke_w = env.stroke_w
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
        """Check whether a candidate seed cell encroaches on or lies closer to a neighboring ext_port.

        Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
        Inputs: ``rc`` (``Tuple[int, int]`` ``(r, c)`` cell in ``wire_lattice``).
        Outputs: ``True`` if the cell's ``work_px`` center falls within another port's exclusion
            radius or is closer to another port by more than 2.0 px; otherwise ``False``.
        """
        cx_l, cy_l = lat_to_px(rc[0], rc[1], stride, h, w)
        d_self = math.hypot(cx_l - el.cx, cy_l - el.cy)
        for ox_e, oy_e, or_e in other_eps:
            d_oth = math.hypot(cx_l - ox_e, cy_l - oy_e)
            if d_oth <= or_e + max(4.0, stroke_w * 1.5) or d_oth < d_self - 2.0:
                return True
        return False

    port_kind_ep = str(el.extras.get("port_kind") or "")
    is_switch_pin = port_kind_ep == "switch_pin"
    switch_wire_dir = str(el.extras.get("wire_dir") or "").upper() if is_switch_pin else ""
    cxi_ep = max(0, min(w - 1, int(round(el.cx))))
    cyi_ep = max(0, min(h - 1, int(round(el.cy))))
    center_is_hollow = is_switch_pin or (
        port_kind_ep in ("terminal_post", "square_pad")
        and rad_ep >= 6.0
        and not np.any(
            env.solid_bin[max(0, cyi_ep - 1) : min(h, cyi_ep + 2), max(0, cxi_ep - 1) : min(w, cxi_ep + 2)] > 0
        )
    )

    ep_cells: List[Tuple[int, int]] = []
    ep_seen: Set[Tuple[int, int]] = set()
    if not center_is_hollow:
        for cx_chk, cy_chk in ((px_f, py_f), (el.cx, el.cy)):
            r0, c0 = px_to_lat(cx_chk, cy_chk, stride, lh, lw)
            if (
                not cf.comp_body_lat[r0, c0]
                and not env.blocked_lat[r0, c0]
                and not env.no_sw[r0, c0]
                and cf.ink_support[r0, c0] >= 0.25
                and not _cell_too_close_to_other_ep((r0, c0))
            ):
                if (r0, c0) not in ep_seen:
                    ep_seen.add((r0, c0))
                    ep_cells.append((r0, c0))

    # For switch/socket pins, seed STRICTLY outward along the predicted external wire direction
    # just outside the circular exclusion disk so internal shorting bars / toggle blades never bridge!
    if is_switch_pin and switch_wire_dir in _DIR_VECS:
        probe_dirs = (_DIR_VECS[switch_wire_dir],)
        step_out = max(step_out, int(math.ceil(rad_ep)) + max(14, int(round(stroke_w * 4.5))))
    else:
        probe_dirs = tuple(_DIR_VECS.values())

    for ox, oy in probe_dirs:
        eff_step = step_out
        for ox_e, oy_e, or_e in other_eps:
            proj = (ox_e - el.cx) * ox + (oy_e - el.cy) * oy
            perp = abs(-(ox_e - el.cx) * oy + (oy_e - el.cy) * ox)
            if proj > 0.0 and perp <= max(rad_ep, or_e) + 12.0:
                eff_step = min(eff_step, max(4, int(math.floor(proj - or_e - 4.0))))
        if is_switch_pin:
            rim_off = max(0.0, min(rad_ep + max(2.0, stroke_w * 0.9), float(eff_step - 4)))
        elif center_is_hollow:
            rim_off = max(0.0, min(rad_ep - max(2.0, stroke_w), float(eff_step - 4)))
        else:
            rim_off = 0.0
        sx_ep = el.cx + ox * rim_off
        sy_ep = el.cy + oy * rim_off
        rem_step = max(4, eff_step - int(math.floor(rim_off)))
        cells_d, _, _, _ = _probe_port_exit_cells(sx_ep, sy_ep, ox, oy, rem_step, perp_ep, c_idx, env, min_hv)
        if not cells_d and (not is_switch_pin) and math.hypot(px_f - el.cx, py_f - el.cy) >= 2.0:
            cells_d, _, _, _ = _probe_port_exit_cells(px_f, py_f, ox, oy, eff_step, perp_ep, c_idx, env, min_hv)
        for rc in cells_d:
            if rc not in ep_seen and not env.no_sw[rc[0], rc[1]] and not _cell_too_close_to_other_ep(rc):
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


def _probe_best_port_direction(
    c_idx: int,
    el: Element,
    port: Pin,
    prof: ComponentWireProfile,
    uniq_dirs: Sequence[Tuple[float, float]],
    base_step_out: int,
    perp_half: int,
    env: _TraceEnv,
    min_hv: np.ndarray,
) -> Tuple[List[Tuple[int, int]], Optional[Tuple[int, float, float, int]], int, Tuple[float, float], bool, int]:
    """Probe candidate outward directions for a single port and select the strongest wire exit.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx`` (``int``), ``el`` (``Element``), ``port`` (``Pin`` in ``work_px``),
        ``prof`` (``ComponentWireProfile``), ``uniq_dirs`` (``Sequence[(ox, oy)]``),
        ``base_step_out``/``perp_half`` (``int`` in ``work_px``), ``env`` (``_TraceEnv``),
        ``min_hv`` (``np.ndarray`` ``(lh, lw)`` in ``wire_lattice``).
    Outputs: 6-tuple ``(best_cells, best_hit, best_step, best_dir, best_lock_axis, best_cont_len)``
        giving winning ``wire_lattice`` seeds, optional ``work_px`` direct hit, step distance,
        unit vector, crossing-axis lock flag, and continuing ink run length.
    """
    bx, by, bw, bh = el.bbox
    px_f, py_f = float(port.x), float(port.y)
    is_ind_tap = _is_ind_tap_port(port, prof)
    is_ind_end = prof.is_coil and not is_ind_tap
    is_vert_coil = bh >= bw

    best_cells: List[Tuple[int, int]] = []
    best_hit: Optional[Tuple[int, float, float, int]] = None
    fallback_hit: Optional[Tuple[int, float, float, int]] = None
    best_step = 999
    best_dir = uniq_dirs[0]
    best_lock_axis = False
    best_dir_score = -1
    best_cont_len = 0

    for ox, oy in uniq_dirs:
        perp_cur = perp_half
        is_sideways_coil_end = is_ind_end and (
            (is_vert_coil and abs(ox) > 0.7) or ((not is_vert_coil) and abs(oy) > 0.7)
        )
        if prof.is_transistor:
            max_step = _transistor_max_step_out(el.bbox, px_f, py_f, ox, oy, base_step_out, env.stroke_w)
        elif is_ind_tap:
            max_step = max(base_step_out, int(round(0.75 * min(bw, bh))) + 12)
        elif is_sideways_coil_end:
            # Sideways 90-degree exit from a coil's top/bottom (or left/right) end loop:
            # reach cleanly across the coil width and widen perpendicular sweep to reach the outer end edge.
            max_step = max(base_step_out, int(round(0.75 * min(bw, bh))) + 12)
            edge_dist = (
                min(abs(py_f - by), abs(py_f - (by + bh)))
                if is_vert_coil
                else min(abs(px_f - bx), abs(px_f - (bx + bw)))
            )
            perp_cur = min(14, max(perp_half, int(math.ceil(edge_dist)) + 4))
        else:
            max_step = base_step_out
        cells_d, hit_d, step_d, lock_d = _probe_port_exit_cells(
            px_f,
            py_f,
            ox,
            oy,
            max_step,
            perp_cur,
            c_idx,
            env,
            min_hv,
            skip_sweep_inside_own=is_sideways_coil_end,
        )
        has_strong = any(env.cf.ink_support[r, c] >= 0.25 for r, c in cells_d)
        if cells_d and has_strong:
            if not prof.prefer_continuing_lead:
                return cells_d, hit_d, step_d, (ox, oy), lock_d, 0
            cont_len = _continuing_wire_len(cells_d, ox, oy, env)
            dir_sc = cont_len * 10 + min(4, len(cells_d))
            if cont_len >= 2 and not prof.is_coil:
                return cells_d, hit_d, step_d, (ox, oy), lock_d, cont_len
            if dir_sc > best_dir_score:
                best_cells, best_hit, best_step, best_dir = cells_d, hit_d, step_d, (ox, oy)
                best_lock_axis, best_dir_score, best_cont_len = lock_d, dir_sc, cont_len
        elif cells_d and not best_cells:
            best_cells, best_hit, best_step, best_dir, best_lock_axis = (
                cells_d, hit_d, step_d, (ox, oy), lock_d,
            )
        if hit_d is not None and fallback_hit is None:
            fallback_hit = hit_d

    return (
        best_cells,
        (best_hit if best_cells else fallback_hit),
        best_step,
        best_dir,
        best_lock_axis,
        best_cont_len,
    )


def _seed_component_keypoint_ports(
    c_idx: int,
    el: Element,
    prof: ComponentWireProfile,
    tr_ctrl_side: Optional[str],
    base_step_out: int,
    perp_half: int,
    env: _TraceEnv,
    min_hv: np.ndarray,
    add_term: Callable[[_Terminal], int],
    direct_bridges: List[_DirectBridge],
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    """Seed lattice terminals and direct inter-component bridges for all declared pins on a component.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx`` (``int``), ``el`` (``Element``), ``prof`` (``ComponentWireProfile``),
        ``tr_ctrl_side`` (``Optional[str]``), ``base_step_out``/``perp_half`` (``int`` in
        ``work_px``), ``env`` (``_TraceEnv``), ``min_hv`` (``np.ndarray`` ``(lh, lw)``),
        ``add_term`` (terminal registrar), ``direct_bridges`` (``List[_DirectBridge]``).
    Outputs: Tuple ``(kp_seeded_pts, tr_weak_kps)`` of seeded port coordinates and weak-lead
        transistor keypoints in ``work_px``; registers terminals and appends ``direct_bridges``.
    """
    kp_seeded_pts: List[Tuple[float, float]] = []
    tr_weak_kps: List[Tuple[float, float]] = []

    for port in el.pins:
        if port.x is None or port.y is None:
            continue
        px_f, py_f = float(port.x), float(port.y)
        is_vis = port.source == "vision"
        uniq_dirs = _port_probe_directions(el, port, prof.is_transistor, tr_ctrl_side, prof)
        best_cells, best_hit, best_step, best_dir, best_lock_axis, best_cont_len = _probe_best_port_direction(
            c_idx, el, port, prof, uniq_dirs, base_step_out, perp_half, env, min_hv
        )

        if best_cells:
            seed_layer: Optional[int] = None
            if best_lock_axis or any(env.no_sw[r, c] for r, c in best_cells):
                seed_layer = 0 if abs(best_dir[0]) >= abs(best_dir[1]) else 1
            tid = add_term(
                _Terminal(
                    tid=-1, kind="pin", x=px_f, y=py_f, seed_cells=best_cells, seed_layer=seed_layer,
                    comp_idx=c_idx, port_name=port.name, side=port.side, dist=best_step, from_keypoint=is_vis,
                )
            )
            kp_seeded_pts.append((px_f, py_f))
            if prof.prefer_continuing_lead and best_cont_len < 2 and best_hit is None:
                tr_weak_kps.append((px_f, py_f))
            if best_hit is not None:
                direct_bridges.append(_DirectBridge(tid, best_hit[0], best_hit[1], best_hit[2], best_hit[3]))
        elif best_hit is not None:
            tid = add_term(
                _Terminal(
                    tid=-1, kind="pin", x=px_f, y=py_f, seed_cells=[], comp_idx=c_idx,
                    port_name=port.name, side=port.side, dist=best_hit[3], from_keypoint=is_vis,
                )
            )
            kp_seeded_pts.append((px_f, py_f))
            direct_bridges.append(_DirectBridge(tid, best_hit[0], best_hit[1], best_hit[2], best_hit[3]))

    return kp_seeded_pts, tr_weak_kps


def _find_smeared_rim_exit_cell(
    rim_x: float,
    rim_y: float,
    c_idx: int,
    el: Element,
    env: _TraceEnv,
) -> Optional[Tuple[int, int]]:
    """Recover a walkable lattice exit cell when coarse body-mask downsampling smears a rim contact.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``rim_x``/``rim_y`` (rim blob centroid in ``work_px``), ``c_idx`` (``int``),
        ``el`` (``Element`` in ``work_px``), ``env`` (``_TraceEnv``).
    Outputs: First walkable ``(r, c)`` cell in ``wire_lattice`` found along bbox-normal or
        radial ink rays within ``3 * stride + 2`` px, or ``None`` if unreachable.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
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
    if el.comp_type in ("ind", "ind_tapped"):
        # Side-exiting coil end loops can sit near top/bottom (or left/right) corners:
        # include both sideways escape vectors ordered nearest-wall first.
        extra_dirs = (
            [(-1.0, 0.0), (1.0, 0.0)] if rim_x <= el.cx else [(1.0, 0.0), (-1.0, 0.0)]
            if bh >= bw
            else ([(0.0, -1.0), (0.0, 1.0)] if rim_y <= el.cy else [(0.0, 1.0), (0.0, -1.0)])
        )
        for ed in extra_dirs:
            if ed not in out_dirs_rim:
                out_dirs_rim.append(ed)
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
            oc_r = int(env.comp_owner[sy_r, sx_r])
            if oc_r >= 0 and oc_r != c_idx:
                break
            if oc_r == c_idx:
                continue
            has_st_ink = False
            for p_off in (0, -1, 1):
                px_o = max(0, min(w - 1, int(round(sx_r - uy_r * p_off))))
                py_o = max(0, min(h - 1, int(round(sy_r + ux_r * p_off))))
                if float(env.ink_px[py_o, px_o]) >= 0.25 and not env.blocked_px[py_o, px_o]:
                    has_st_ink = True
                    break
            if has_st_ink:
                saw_path_ink = True
            elif st >= 2 and not saw_path_ink:
                break
            r, c = px_to_lat(sx_r, sy_r, stride, lh, lw)
            if (
                not cf.comp_body_lat[r, c]
                and not env.blocked_lat[r, c]
                and not env.no_sw[r, c]
                and cf.ink_support[r, c] >= 0.25
                and saw_path_ink
            ):
                return (r, c)
    return None


def _rim_blob_passes_filter(
    rim_x: float,
    rim_y: float,
    el: Element,
    prof: ComponentWireProfile,
    is_2pin: bool,
    el_is_horiz: bool,
    tr_ring: Optional[Sequence[float]],
    tr_has_all3_high_conf: bool,
    tr_target_kps: Sequence[Tuple[float, float]],
    kp_seed_px_pts: Sequence[Tuple[float, float]],
    dup_r: float,
) -> Tuple[bool, Optional[str]]:
    """Filter a rim-contact ink blob by transistor ring, 2-pin alignment, and duplicate-seed radius.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``rim_x``/``rim_y`` (blob centroid in ``work_px``), ``el`` (``Element``), ``prof``
        (``ComponentWireProfile``), ``is_2pin``/``el_is_horiz`` (``bool``), ``tr_ring``
        (``Optional[Sequence[float]]``), ``tr_has_all3_high_conf`` (``bool``), ``tr_target_kps``
        and ``kp_seed_px_pts`` (``Sequence[(x, y)]`` in ``work_px``), ``dup_r`` (``float`` px).
    Outputs: Tuple ``(accepted, rim_side)`` where ``accepted`` is ``bool`` and ``rim_side`` is
        ``"L"``/``"R"``/``"T"``/``"B"`` for non-coil 2-pin parts or ``None``.
    """
    bx, by, bw, bh = el.bbox
    rim_side: Optional[str] = None
    if prof.is_transistor and tr_ring is not None and len(tr_ring) >= 4:
        rcx_t, rcy_t, r_rad_t, r_dr_t = (
            float(tr_ring[0]), float(tr_ring[1]), float(tr_ring[2]), float(tr_ring[3])
        )
        tr_sz_t = float(max(1, min(bw, bh)))
        d_ring_t = math.hypot(rim_x - rcx_t, rim_y - rcy_t)
        if not (0.75 * r_rad_t <= d_ring_t <= max(1.18 * (r_rad_t + r_dr_t), 0.52 * tr_sz_t + 14.0)):
            return False, None
    if prof.is_transistor and tr_has_all3_high_conf and tr_target_kps:
        max_kp_d = max(24.0, 0.55 * float(max(bw, bh)))
        if not any(math.hypot(rim_x - ux, rim_y - uy) <= max_kp_d for ux, uy in tr_target_kps):
            return False, None
    if is_2pin and not prof.is_coil:
        if el_is_horiz:
            if abs(rim_y - el.cy) > max(4.0, bh * 0.42):
                return False, None
            rim_side = "L" if rim_x < el.cx else "R"
        else:
            if abs(rim_x - el.cx) > max(4.0, bw * 0.42):
                return False, None
            rim_side = "T" if rim_y < el.cy else "B"
    elif is_2pin and prof.is_coil:
        if el_is_horiz:
            if (bx + bw * 0.25) < rim_x < (bx + bw * 0.75) and abs(rim_y - el.cy) > max(4.0, bh * 0.42):
                return False, None
        else:
            if (by + bh * 0.25) < rim_y < (by + bh * 0.75) and abs(rim_x - el.cx) > max(4.0, bw * 0.42):
                return False, None
    if any(math.hypot(rim_x - kx, rim_y - ky) <= dup_r for kx, ky in kp_seed_px_pts):
        return False, None
    return True, rim_side


def _seed_component_rim_fallbacks(
    c_idx: int,
    el: Element,
    prof: ComponentWireProfile,
    kp_seeded_pts: Sequence[Tuple[float, float]],
    tr_weak_kps: Sequence[Tuple[float, float]],
    terminals: Sequence[_Terminal],
    env: _TraceEnv,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Detect uncovered rim ink blobs around a component body and register fallback pin terminals.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx`` (``int``), ``el`` (``Element``), ``prof`` (``ComponentWireProfile``),
        ``kp_seeded_pts``/``tr_weak_kps`` (``Sequence[(x, y)]`` in ``work_px``), ``terminals``
        (existing ``Sequence[_Terminal]``), ``env`` (``_TraceEnv``), ``add_term`` (registrar).
    Outputs: ``None``; registers filtered fallback ``_Terminal(kind="pin", from_keypoint=False)``
        entries (up to 6 ``wire_lattice`` cells each) via ``add_term``.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    bx, by, bw, bh = el.bbox
    is_2pin = c_idx in env.two_pin_is_horiz
    expected_min = 2 if is_2pin else (4 if el.comp_type == "nmos_dg" else 3)
    tr_ring = (el.polarity.body_ring if el.polarity is not None else None) if prof.is_transistor else None
    needs_rim = (
        prof.rim_fallback_always
        or (prof.is_transistor and (len(kp_seeded_pts) < expected_min or bool(tr_weak_kps)))
        or _is_tapped_coil(el)
        or len(kp_seeded_pts) < max(expected_min, len(el.pins))
    )
    if not needs_rim:
        return

    tr_target_kps: List[Tuple[float, float]] = list(tr_weak_kps)
    tr_has_all3_high_conf = False
    if prof.is_transistor and len(el.pins) >= expected_min:
        hc_ports = [
            p for p in el.pins
            if p.x is not None and p.y is not None and (1.0 if p.conf is None else float(p.conf)) >= 0.70
        ]
        if len(hc_ports) >= expected_min:
            tr_has_all3_high_conf = True
            for p in hc_ports:
                px_u, py_u = float(p.x), float(p.y)
                if not any(math.hypot(px_u - kx, py_u - ky) <= 3.0 for kx, ky in kp_seeded_pts):
                    tr_target_kps.append((px_u, py_u))

    pad_roi = prof.rim_roi_pad
    rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
    rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
    sub_m = env.el_masks[c_idx][ry0:ry1, rx0:rx1]
    walk_sub = (
        (env.ink_px[ry0:ry1, rx0:rx1] >= 0.30)
        & (~env.blocked_px[ry0:ry1, rx0:rx1])
        & (env.comp_owner[ry0:ry1, rx0:rx1] == -1)
    )
    rim_ink = ((cv2.dilate(sub_m, _K5) > 0) & (sub_m == 0)) & walk_sub
    if not np.any(rim_ink):
        rim_ink = ((cv2.dilate(sub_m, _K9) > 0) & (sub_m == 0)) & walk_sub
    if not np.any(rim_ink):
        return

    dup_r = max(7.0, env.stroke_w * 2.5)
    el_is_horiz = env.two_pin_is_horiz.get(c_idx, False)
    kp_seed_px_pts: List[Tuple[float, float]] = list(kp_seeded_pts)
    if prof.is_transistor:
        for t_prev in terminals:
            if t_prev.comp_idx == c_idx and t_prev.seed_cells:
                kp_seed_px_pts.append(lat_to_px(t_prev.seed_cells[0][0], t_prev.seed_cells[0][1], stride, h, w))

    n_b, b_lbls, _, b_cents = cv2.connectedComponentsWithStats(rim_ink.astype(np.uint8), connectivity=8)
    for bi in range(1, n_b):
        ys_b, xs_b = np.nonzero(b_lbls == bi)
        if ys_b.size < 2:
            continue
        rim_x, rim_y = float(b_cents[bi][0]) + rx0, float(b_cents[bi][1]) + ry0
        ok_blob, rim_side = _rim_blob_passes_filter(
            rim_x, rim_y, el, prof, is_2pin, el_is_horiz, tr_ring,
            tr_has_all3_high_conf, tr_target_kps, kp_seed_px_pts, dup_r,
        )
        if not ok_blob:
            continue

        rim_cells: List[Tuple[int, int]] = []
        rim_seen: Set[Tuple[int, int]] = set()
        for yy, xx in zip(ys_b, xs_b):
            r, c = px_to_lat(int(xx + rx0), int(yy + ry0), stride, lh, lw)
            if not cf.comp_body_lat[r, c] and not env.blocked_lat[r, c] and not env.no_sw[r, c] and (r, c) not in rim_seen:
                rim_seen.add((r, c))
                rim_cells.append((r, c))
        if not rim_cells:
            found_rc = _find_smeared_rim_exit_cell(rim_x, rim_y, c_idx, el, env)
            if found_rc is not None:
                rim_cells.append(found_rc)
        if rim_cells:
            add_term(
                _Terminal(
                    tid=-1, kind="pin", x=rim_x, y=rim_y, seed_cells=rim_cells[:6],
                    comp_idx=c_idx, port_name=None, side=rim_side, dist=1, from_keypoint=False,
                )
            )


def _seed_ground_terminals(
    valid_gnds: Sequence[Element],
    env: _TraceEnv,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed each validated ground symbol as a distinct lattice terminal so ground bus wires trace.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``valid_gnds`` (``Sequence[Element]`` in ``work_px``), ``env`` (``_TraceEnv``),
        ``add_term`` (terminal registrar).
    Outputs: ``None``; registers one ``_Terminal(kind="gnd")`` with up to 6 ``wire_lattice``
        seed cells per ground symbol via ``add_term``.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    for g_idx, g in enumerate(valid_gnds):
        tx, ty = _gnd_anchor_px(g)
        r_g = max(6, int(round(env.stroke_w * 2.5)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        sub_g = (
            (env.ink_px[y0_g:y1_g, x0_g:x1_g] >= 0.25)
            & (~env.blocked_px[y0_g:y1_g, x0_g:x1_g])
            & (env.comp_owner[y0_g:y1_g, x0_g:x1_g] == -1)
        )
        ys_g, xs_g = np.nonzero(sub_g)
        g_cells: List[Tuple[int, int]] = []
        g_seen: Set[Tuple[int, int]] = set()
        for yy, xx in zip(ys_g, xs_g):
            r, c = px_to_lat(int(xx + x0_g), int(yy + y0_g), stride, lh, lw)
            if not cf.comp_body_lat[r, c] and not env.blocked_lat[r, c] and not env.no_sw[r, c] and (r, c) not in g_seen:
                g_seen.add((r, c))
                g_cells.append((r, c))
        if not g_cells:
            for step in range(1, max(12, int(round(env.stroke_w * 4.5))) + 1):
                r, c = px_to_lat(tx, max(0, ty - step), stride, lh, lw)
                if (
                    not cf.comp_body_lat[r, c]
                    and not env.blocked_lat[r, c]
                    and not env.no_sw[r, c]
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
    env: _TraceEnv,
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed each net flag on the single nearest clear wire-ink lattice cell within 24 px.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``net_flags`` (``Sequence[Dict[str, Any]]`` carrying ``cx``/``cy`` in ``work_px``),
        ``env`` (``_TraceEnv``), ``add_term`` (terminal registrar).
    Outputs: ``None``; registers one ``_Terminal(kind="flag")`` per matched flag with a single
        non-crossing ``wire_lattice`` seed cell via ``add_term``.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    flag_wire_px = (cf.ink_px >= 0.45) if cf.ink_px is not None else (env.solid_bin > 0)
    for nf_idx, nf in enumerate(net_flags):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        r_f = 24
        x0_f, x1_f = max(0, int(round(fx)) - r_f), min(w, int(round(fx)) + r_f + 1)
        y0_f, y1_f = max(0, int(round(fy)) - r_f), min(h, int(round(fy)) + r_f + 1)
        base_f = (
            flag_wire_px[y0_f:y1_f, x0_f:x1_f]
            & (~env.blocked_px[y0_f:y1_f, x0_f:x1_f])
            & (env.comp_owner[y0_f:y1_f, x0_f:x1_f] == -1)
        )
        sub_f = base_f & (~env.text_box_px[y0_f:y1_f, x0_f:x1_f])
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
            if cf.comp_body_lat[r, c] or env.blocked_lat[r, c] or env.no_sw[r, c] or cf.ink_support[r, c] < 0.25:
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


def _border_inward_anchor(
    bside: str,
    cx_b: float,
    cy_b: float,
    wire_edge_mask: np.ndarray,
    inward_d: int,
    perp_tol: int,
) -> Optional[Tuple[float, float]]:
    """Verify inward wire continuation from a border stub and compute its snapped edge anchor.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``bside`` (``"L"``/``"R"``/``"T"``/``"B"``), ``cx_b``/``cy_b`` (stub centroid in
        ``work_px``), ``wire_edge_mask`` (``np.ndarray`` ``(H, W)`` bool), ``inward_d`` and
        ``perp_tol`` (``int`` inward probe depth and perpendicular tolerance in ``work_px``).
    Outputs: Snapped ``(ax, ay)`` anchor on the image edge in ``work_px`` if inward ink is
        detected, otherwise ``None``.
    """
    h, w = wire_edge_mask.shape[:2]
    if bside in ("L", "R"):
        ix_in = min(w - 1, inward_d) if bside == "L" else max(0, w - 1 - inward_d)
        ok_in = bool(
            np.any(
                wire_edge_mask[
                    max(0, int(cy_b) - perp_tol) : min(h, int(cy_b) + perp_tol + 1),
                    max(0, ix_in - 2) : min(w, ix_in + 3),
                ]
            )
        )
        return (0.0 if bside == "L" else float(w - 1), cy_b) if ok_in else None
    iy_in = min(h - 1, inward_d) if bside == "T" else max(0, h - 1 - inward_d)
    ok_in = bool(
        np.any(
            wire_edge_mask[
                max(0, iy_in - 2) : min(h, iy_in + 3),
                max(0, int(cx_b) - perp_tol) : min(w, int(cx_b) + perp_tol + 1),
            ]
        )
    )
    return (cx_b, 0.0 if bside == "T" else float(h - 1)) if ok_in else None


def _seed_border_and_seam_terminals(
    env: _TraceEnv,
    promote_boundary_ports: bool,
    seam_margins_px: Optional[Tuple[int, int, int, int]],
    add_term: Callable[[_Terminal], int],
) -> None:
    """Seed axis-locked terminals for wire stubs exiting image borders or tiled-sheet seam edges.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``env`` (``_TraceEnv``), ``promote_boundary_ports`` (``bool``), ``seam_margins_px``
        (``Optional[(ml, mt, mr, mb)]`` tile seam flags in ``work_px``), ``add_term`` (registrar).
    Outputs: ``None``; registers ``_Terminal(kind="seam" | "border")`` entries locked to H (0)
        on L/R edges or V (1) on T/B edges via ``add_term``.
    """
    cf = env.cf
    h, w = env.origin_hw
    lh, lw = env.shape
    stride = env.stride
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    if not (promote_boundary_ports or any(m > 0 for m in (ml, mt, mr, mb))):
        return

    edge_b = max(4, min(10, int(round(env.stroke_w * 2.5))))
    inward_d = max(8, int(round(env.stroke_w * 3.5)))
    perp_tol = max(3, int(round(env.stroke_w * 1.5)))
    max_span = max(24, int(round(env.stroke_w * 8.0)))
    wire_edge_mask = (env.solid_bin > 0) & (~env.blocked_px) & (~env.text_box_px) & (env.comp_owner == -1)
    sides_cfg = (
        ("L", ml > 0, (0, min(w, edge_b), 0, h)),
        ("R", mr > 0, (max(0, w - edge_b), w, 0, h)),
        ("T", mt > 0, (0, w, 0, min(h, edge_b))),
        ("B", mb > 0, (0, w, max(0, h - edge_b), h)),
    )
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
            if (bside in ("L", "R") and ch > max_span) or (bside in ("T", "B") and cw > max_span):
                continue
            cx_b, cy_b = float(cents[cid][0]) + sx0, float(cents[cid][1]) + sy0
            anchor = _border_inward_anchor(bside, cx_b, cy_b, wire_edge_mask, inward_d, perp_tol)
            if anchor is None:
                continue
            r, c = px_to_lat(cx_b, cy_b, stride, lh, lw)
            if cf.comp_body_lat[r, c] or env.blocked_lat[r, c] or env.no_sw[r, c]:
                continue
            add_term(
                _Terminal(
                    tid=-1, kind="seam" if is_seam else "border", x=anchor[0], y=anchor[1],
                    seed_cells=[(r, c)], seed_layer=0 if bside in ("L", "R") else 1, border_side=bside,
                )
            )


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def _seed_single_component_terminals(
    c_idx: int,
    el: Element,
    ext_port_infos: Sequence[Tuple[int, float, float, float]],
    terminals: Sequence[_Terminal],
    env: _TraceEnv,
    min_hv: np.ndarray,
    add_term: Callable[[_Terminal], int],
    direct_bridges: List[_DirectBridge],
) -> None:
    """Seed all terminals for one component using its wire profile (ext_port or keypoints + rim).

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``c_idx`` (``int``), ``el`` (``Element`` in ``work_px``), ``ext_port_infos``
        (``Sequence[(comp_idx, cx, cy, radius)]``), ``terminals`` (existing list), ``env``
        (``_TraceEnv``), ``min_hv`` (``np.ndarray`` ``(lh, lw)`` in ``wire_lattice``),
        ``add_term`` (registrar), ``direct_bridges`` (``List[_DirectBridge]``).
    Outputs: ``None``; registers component terminals via ``add_term`` and appends any direct
        inter-component touches to ``direct_bridges``.
    """
    prof = get_element_wire_profile(el)
    if prof.is_ext_port:
        ep_term = _seed_ext_port_terminal(c_idx, el, ext_port_infos, env, min_hv)
        if ep_term is not None:
            add_term(ep_term)
        return

    _, _, bw, bh = el.bbox
    tr_ctrl_side = _transistor_control_side(el) if prof.is_transistor else None
    base_step_out = max(
        int(_spx("trace_step_out_bjt_floor" if prof.use_bjt_step_out else "trace_step_out_floor")),
        int(round(env.stroke_w * _sp("trace_step_out_bjt_k" if prof.use_bjt_step_out else "trace_step_out_k"))),
    )
    perp_half = prof.compute_perp_half(env.stroke_w, bw, bh)

    kp_seeded_pts, tr_weak_kps = _seed_component_keypoint_ports(
        c_idx, el, prof, tr_ctrl_side, base_step_out, perp_half,
        env, min_hv, add_term, direct_bridges,
    )
    _seed_component_rim_fallbacks(
        c_idx, el, prof, kp_seeded_pts, tr_weak_kps, terminals, env, add_term,
    )


def _seed_all_terminals(
    env: _TraceEnv,
    valid_gnds: Sequence[Element],
    net_flags: Sequence[Dict[str, Any]],
    *,
    promote_boundary_ports: bool = True,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[List[_Terminal], List[_DirectBridge]]:
    """Build all lattice seed terminals and direct inter-component bridges for a trace run.

    Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
    Inputs: ``env`` (``_TraceEnv``), ``valid_gnds`` (``Sequence[Element]`` in ``work_px``),
        ``net_flags`` (``Sequence[Dict[str, Any]]`` in ``work_px``), ``promote_boundary_ports``
        (``bool``), ``seam_margins_px`` (``Optional[(ml, mt, mr, mb)]`` in ``work_px``).
    Outputs: Tuple ``(terminals, direct_bridges)`` of sequentially indexed ``_Terminal``
        records (``work_px`` anchors + ``wire_lattice`` seeds) and ``_DirectBridge`` touches.
    """
    min_hv = np.minimum(env.cf.cost_h, env.cf.cost_v)
    terminals: List[_Terminal] = []
    direct_bridges: List[_DirectBridge] = []

    def _add_term(t: _Terminal) -> int:
        """Assign the next sequential terminal ID and append the terminal to the shared list.

        Algorithm stage: Stage 5 (Wire Tracing — Terminal Seeding).
        Inputs: ``t`` (``_Terminal`` to register).
        Outputs: Assigned integer ``tid`` (also written to ``t.tid`` and appended to ``terminals``).
        """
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
        for ci_ep, el_ep in enumerate(env.comp_elements)
        if get_element_wire_profile(el_ep).is_ext_port
    ]

    for c_idx, el in enumerate(env.comp_elements):
        _seed_single_component_terminals(
            c_idx, el, ext_port_infos, terminals, env, min_hv, _add_term, direct_bridges,
        )

    _seed_ground_terminals(valid_gnds, env, _add_term)
    _seed_net_flag_terminals(net_flags, env, _add_term)
    _seed_border_and_seam_terminals(env, promote_boundary_ports, seam_margins_px, _add_term)
    return terminals, direct_bridges


__all__ = [
    "_port_probe_directions",
    "_probe_port_exit_cells",
    "_seed_all_terminals",
    "_transistor_control_side",
    "_transistor_max_step_out",
]
