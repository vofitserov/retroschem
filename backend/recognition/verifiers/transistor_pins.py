"""Stage 6/7 transistor pin identity, 8-way orientation matching, and inline lead helpers.

Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
Pins are handled by ROLE: control (B/G -> "B"), collector/drain ("C"), emitter/source ("E").
The orientation of a placed library symbol is chosen among all 8 LTspice transforms so that the
direction of each named pin from the body center matches the image direction of the lead carrying
that pin's net. Nets are bound to pins by identity (role), never by stock pin position.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.common.geometry import point_to_segment_dist
from backend.recognition.core.types import Pin
from backend.vintage_library import get_world_pins

TRANSISTOR_TYPES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"})
ALL_ROTATIONS: Tuple[str, ...] = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")
ROLES: Tuple[str, ...] = ("B", "C", "E")
DG_ROLES: Tuple[str, ...] = ("D", "G2", "G1", "S")
_MIN_NAMING_CONF = 0.5  # weaker keypoints are unreliable: their roles fall back to lead directions
_ROLE_OF = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
_BJT_NAME = {"B": "B", "C": "C", "E": "E"}
_FET_NAME = {"B": "G", "C": "D", "E": "S"}


def role_of(pin_name: object) -> Optional[str]:
    """Map a BJT or FET pin name (`B`/`G`/`C`/`D`/`E`/`S`) to its canonical transistor role.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `pin_name` pin label object (case-insensitive).
    Outputs: Canonical role string (`'B'`, `'C'`, or `'E'`), or `None` if unrecognized.
    """
    return _ROLE_OF.get(str(pin_name or "").upper())


def pin_name(comp_type: str, role: str) -> str:
    """Translate a canonical transistor role into the device-specific BJT or FET pin name.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type` (`npn`/`pnp` or FET type) and canonical `role` (`'B'`, `'C'`, or `'E'`).
    Outputs: Device pin name string (`'B'`/`'C'`/`'E'` for BJT, `'G'`/`'D'`/`'S'` for FET).
    """
    return (_BJT_NAME if comp_type in ("npn", "pnp") else _FET_NAME)[role]


def stock_role_dirs(comp_type: str, rotation: str) -> Dict[str, Tuple[float, float]]:
    """Compute unit direction vectors from pin-box center to each role's pin for one orientation.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type` transistor library type and LTspice `rotation` code (`R0..M270`).
    Outputs: Dict mapping canonical role (`'B'`/`'C'`/`'E'`) to unit `(dx, dy)` in `schematic_grid` space.
    """
    pins = get_world_pins(comp_type, 0, 0, rotation)
    if len(pins) != 3:
        return {}
    xs = [float(p["x"]) for p in pins]
    ys = [float(p["y"]) for p in pins]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    out: Dict[str, Tuple[float, float]] = {}
    for p in pins:
        r = role_of(p["name"])
        if r:
            dx, dy = float(p["x"]) - cx, float(p["y"]) - cy
            n = math.hypot(dx, dy) or 1.0
            out[r] = (dx / n, dy / n)
    return out


def best_rotation(
    comp_type: str,
    role_dirs: Dict[str, Tuple[float, float]],
    weights: Optional[Dict[str, float]] = None,
    prefer: Iterable[str] = (),
) -> Tuple[str, float]:
    """Select the LTspice orientation among all 8 transforms best matching observed role directions.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type`, `role_dirs` (`role -> (dx, dy)` vector), optional per-role `weights`, and tie-break `prefer` order.
    Outputs: `(best_rot, best_cost)` minimizing weighted squared unit-vector distance.
    """
    order = list(dict.fromkeys(list(prefer) + list(ALL_ROTATIONS)))
    unit: Dict[str, Tuple[float, float]] = {}
    for r, (dx, dy) in role_dirs.items():
        n = math.hypot(dx, dy)
        if n > 1e-6:
            unit[r] = (dx / n, dy / n)
    best_rot, best_cost = order[0], float("inf")
    for rot in order:
        sd = stock_role_dirs(comp_type, rot)
        cost = 0.0
        for r, (ux, uy) in unit.items():
            if r in sd:
                w = (weights or {}).get(r, 1.0)
                cost += w * ((ux - sd[r][0]) ** 2 + (uy - sd[r][1]) ** 2)
        if cost < best_cost - 1e-6:
            best_rot, best_cost = rot, cost
    return best_rot, best_cost


def conventional_rotations(comp_type: str) -> Tuple[str, ...]:
    """Order all 8 LTspice rotations with conventional emitter/source side orientations first.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type` transistor type (`npn`/`njf`/`nmos` prefer E/S below C/D; `pnp`/`pjf`/`pmos` above).
    Outputs: 8-tuple of rotation codes ordered for tie-breaking when unnamed leads fit either chirality.
    """
    want_e_below = comp_type in ("npn", "njf", "nmos", "nmos_dg")

    def penalty(rot: str) -> int:
        """Score whether `rot` places emitter/source on the conventional side of collector/drain.

        Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
        Inputs: `rot` LTspice rotation code.
        Outputs: `0` if `rot` matches the conventional polarity orientation, else `1`.
        """
        if comp_type == "nmos_dg":
            sd = stock_dual_gate_dirs(rot)
            e_below = sd["S"][1] > sd["D"][1] + 1e-6
            return 0 if e_below == want_e_below else 1
        sd = stock_role_dirs(comp_type, rot)
        e_below = sd["E"][1] > sd["C"][1] + 1e-6
        return 0 if e_below == want_e_below else 1

    return tuple(sorted(ALL_ROTATIONS, key=penalty))


def rotation_preserving_roles(old_type: str, old_rot: str, new_type: str) -> str:
    """Find the orientation of `new_type` preserving every role's geometric pin side after a type flip.

    Stage: Stage 3/6/7 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `old_type`, `old_rot` LTspice rotation, and target transistor `new_type`.
    Outputs: LTspice rotation string for `new_type` keeping C/E/B sides invariant.
    """
    old = stock_role_dirs(old_type, old_rot)
    if not old:
        return old_rot
    return best_rotation(new_type, old, prefer=(old_rot,))[0]


def _assign_by_direction(
    roles: Sequence[str],
    nets: Sequence[str],
    net_dir: Dict[str, Tuple[float, float]],
    comp_type: str,
    rot: str,
    net_penalty: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, str], float]:
    """Solve minimum-cost Hungarian assignment of unnamed transistor roles to candidate lead nets.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `roles`, `nets`, `net_dir` vectors in `work_px`, `comp_type`, `rot`, and optional `net_penalty` dict.
    Outputs: `(role_to_net_dict, total_cost)` pairing roles to nets by directional fit.
    """
    sd = stock_role_dirs(comp_type, rot)
    cost = np.zeros((len(nets), len(roles)))
    for i, n in enumerate(nets):
        dx, dy = net_dir[n]
        dl = math.hypot(dx, dy) or 1.0
        for j, r in enumerate(roles):
            cost[i, j] = (dx / dl - sd[r][0]) ** 2 + (dy / dl - sd[r][1]) ** 2 + (net_penalty or {}).get(n, 0.0)
    ri, ci = linear_sum_assignment(cost)
    return {roles[j]: nets[i] for i, j in zip(ri, ci)}, float(cost[ri, ci].sum())


def _touch_on_circle(t: object, cx: float, cy: float, size: float, ring: Optional[Sequence[float]]) -> bool:
    """Check whether a wire touch lies on or near a transistor's fitted circular body envelope.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `t` wire touch (`work_px`), center `(cx, cy)`, symbol `size` in px, and optional `ring` `(cx, cy, R, hw)`.
    Outputs: `True` if uncircled or `t` lies within the fitted body-ring radial band, else `False`.
    """
    if not ring:
        return True
    d = math.hypot(float(t.x) - cx, float(t.y) - cy)
    # rim touches sit just outside the drawn circle / the painted body mask
    return 0.75 * ring[2] <= d <= max(1.15 * (ring[2] + ring[3]), 0.5 * size + 14.0)


def _filter_ring_touches_and_specks(
    touches: Sequence,
    cx: float,
    cy: float,
    size: float,
    ring: Optional[Sequence[float]],
    is_anchored: Callable[[str], bool],
) -> Tuple[List[str], Dict[str, float], Dict[str, Tuple[float, float]], set[str]]:
    """Group wire touches by net, filter body-ring leads and dead-end specks, and compute net vectors.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `touches` (`work_px`), center `(cx, cy)`, `size` in px, optional `ring`, and `is_anchored` predicate.
    Outputs: `(cands, penalty, net_dir, specks)` for candidate lead nets, unanchored penalties, directions, and speck nets.
    """
    by_net: Dict[str, List[Tuple[float, float]]] = {}
    lead_pts: Dict[str, List[Tuple[float, float]]] = {}
    for t in touches:
        pt = (float(t.x), float(t.y))
        by_net.setdefault(t.net_name, []).append(pt)
        if _touch_on_circle(t, cx, cy, size, ring):
            lead_pts.setdefault(t.net_name, []).append(pt)
    anchored = {n for n in by_net if is_anchored(n)}
    # dead-end specks: a keypoint touch on an unanchored fragment right next to an anchored lead
    specks = {
        t.net_name
        for t in touches
        if t.from_keypoint
        and t.net_name not in anchored
        and any(o.net_name in anchored and math.hypot(o.x - t.x, o.y - t.y) < 0.3 * size for o in touches)
    }
    penalty: Dict[str, float] = {}
    if ring and lead_pts:
        # with a fitted body circle every lead crossing it is a candidate; dead ends are less likely
        cands = [n for n in lead_pts if n not in specks]
        penalty = {n: 0.6 for n in cands if n not in anchored}
    else:
        cands = [n for n in by_net if n in anchored] if len(anchored) >= 3 else list(by_net)
    net_dir = {
        n: (sum(p[0] for p in pts) / len(pts) - cx, sum(p[1] for p in pts) / len(pts) - cy)
        for n, pts in {**by_net, **lead_pts}.items()
    }
    return cands, penalty, net_dir, specks


def _bind_named_keypoints(
    touches: Sequence,
    pins: Sequence[Pin],
    cx: float,
    cy: float,
    size: float,
    cands: List[str],
    specks: set[str],
) -> Dict[str, Tuple[str, float, Tuple[float, float]]]:
    """Bind confident vision keypoints to candidate lead nets and drop same-net role collisions.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `touches`, `pins` (`work_px`), center `(cx, cy)`, `size` in px, mutable `cands` list, and `specks` set.
    Outputs: Dict mapping bound role to `(net_name, weight, (x, y))`; may append direct-touch nets to `cands`.
    """
    kp: Dict[str, Tuple[float, float, float]] = {}
    for p in pins:
        r = role_of(p.name)
        conf = 1.0 if p.conf is None else float(p.conf)
        if r and p.x is not None and p.y is not None and conf >= _MIN_NAMING_CONF and r not in kp:
            kp[r] = (float(p.x), float(p.y), conf)

    named: Dict[str, Tuple[str, float, Tuple[float, float]]] = {}
    for t in touches:
        r = role_of(t.port_name) if t.from_keypoint else None
        if not r or r in named or r not in kp or t.net_name in specks:
            continue
        if t.net_name not in cands:
            cands.append(t.net_name)
        named[r] = (t.net_name, kp[r][2], (float(t.x), float(t.y)))

    for r, (kx, ky, kc) in kp.items():
        if r in named:
            continue
        used = {v[0] for v in named.values()}
        near = [(math.hypot(t.x - kx, t.y - ky), t) for t in touches if t.net_name in cands and t.net_name not in used]
        if not near:
            continue
        d, t = min(near, key=lambda it: it[0])
        kdx, kdy, tdx, tdy = kx - cx, ky - cy, float(t.x) - cx, float(t.y) - cy
        cos = (kdx * tdx + kdy * tdy) / ((math.hypot(kdx, kdy) * math.hypot(tdx, tdy)) or 1.0)
        if d <= 0.5 * size and cos >= 0.8:
            named[r] = (t.net_name, 0.8 * kc, (kx, ky))

    # two roles on one net only if their keypoints sit on clearly separate leads
    collide = set()
    for r1 in ROLES:
        for r2 in ROLES:
            if r1 >= r2 or r1 not in named or r2 not in named or named[r1][0] != named[r2][0]:
                continue
            p1, p2 = named[r1][2], named[r2][2]
            if math.hypot(p1[0] - p2[0], p1[1] - p2[1]) < 0.35 * size:
                collide |= {r1, r2}
    for r in collide:
        del named[r]
    return named


def resolve_transistor_pins(
    comp_type: str,
    center: Tuple[float, float],
    size: float,
    touches: Sequence,
    pins: Sequence[Pin],
    is_anchored: Callable[[str], bool],
    cur_rot: str,
    ring: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, str], str]:
    """Bind traced nets to transistor pins by role identity and choose the best-matching LTspice rotation.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type`, `center` and `size` in `work_px`, `touches`, vision `pins`, `is_anchored`, `cur_rot`, and optional `ring`.
    Outputs: `(pin_name_to_net_dict, best_rotation)` matching bound lead directions across all 8 LTspice transforms.
    """
    cx, cy = (float(ring[0]), float(ring[1])) if ring else center
    cands, penalty, net_dir, specks = _filter_ring_touches_and_specks(touches, cx, cy, size, ring, is_anchored)
    named = _bind_named_keypoints(touches, pins, cx, cy, size, cands, specks)
    role_net: Dict[str, str] = {r: v[0] for r, v in named.items()}
    role_dir: Dict[str, Tuple[float, float]] = {r: (v[2][0] - cx, v[2][1] - cy) for r, v in named.items()}

    # Unnamed roles take the remaining lead nets by direction
    rem_roles = [r for r in ROLES if r not in role_net]
    rem_nets = [n for n in cands if n not in role_net.values()]
    ref_rot = best_rotation(comp_type, role_dir, prefer=(cur_rot,))[0] if named else cur_rot
    if rem_roles and rem_nets:
        if named:
            assign, _ = _assign_by_direction(rem_roles, rem_nets, net_dir, comp_type, ref_rot, penalty)
        else:
            best = None
            for rot in dict.fromkeys((cur_rot,) + conventional_rotations(comp_type)):
                a, c = _assign_by_direction(rem_roles, rem_nets, net_dir, comp_type, rot, penalty)
                if best is None or c < best[1] - 1e-6:
                    best = (a, c, rot)
            assign, ref_rot = best[0], best[2]
        for r, n in assign.items():
            role_net[r] = n
            role_dir[r] = net_dir[n]

    # A role left without a lead of its own shares the net of a touch lying in its direction
    sd_ref = stock_role_dirs(comp_type, ref_rot)
    for r in ROLES:
        if r in role_net:
            continue
        best_t = None
        for t in touches:
            if t.net_name not in cands or not _touch_on_circle(t, cx, cy, size, ring):
                continue
            dx, dy = float(t.x) - cx, float(t.y) - cy
            dl = math.hypot(dx, dy)
            if dl < 0.2 * size:
                continue
            cos = (dx * sd_ref[r][0] + dy * sd_ref[r][1]) / dl
            if cos > 0.7 and (best_t is None or cos > best_t[0]):
                best_t = (cos, t.net_name, (dx, dy))
        if best_t is not None:
            role_net[r] = best_t[1]
            role_dir[r] = best_t[2]

    # Orientation best matching every bound lead (named leads weigh more)
    rot = ref_rot
    if role_dir:
        weights = {r: (1.0 if r in named else 0.5) for r in role_dir}
        rot = best_rotation(comp_type, role_dir, weights, prefer=(ref_rot, cur_rot))[0]
    return {pin_name(comp_type, r): n for r, n in role_net.items()}, rot


def stock_dual_gate_dirs(rotation: str) -> Dict[str, Tuple[float, float]]:
    """Compute unit direction vectors from pin-box center to `(D, G2, G1, S)` for one `nmos_dg` rotation.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: LTspice `rotation` code (`R0..M270`).
    Outputs: Dict mapping each pin name in `("D", "G2", "G1", "S")` to unit `(dx, dy)`.
    """
    pins = get_world_pins("nmos_dg", 0, 0, rotation)
    if len(pins) != 4:
        return {}
    xs = [float(p["x"]) for p in pins]
    ys = [float(p["y"]) for p in pins]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    out: Dict[str, Tuple[float, float]] = {}
    for p in pins:
        nm = str(p["name"]).upper()
        if nm in DG_ROLES:
            dx, dy = float(p["x"]) - cx, float(p["y"]) - cy
            n = math.hypot(dx, dy) or 1.0
            out[nm] = (dx / n, dy / n)
    return out


def _best_dual_gate_rotation(
    role_dirs: Dict[str, Tuple[float, float]],
    weights: Optional[Dict[str, float]] = None,
    prefer: Iterable[str] = (),
) -> Tuple[str, float]:
    """Select the LTspice rotation of `nmos_dg` minimizing directional mismatch to observed pins.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `role_dirs` (`pin_name -> (dx, dy)`), optional `weights`, and tie-break `prefer` order.
    Outputs: `(best_rot, best_cost)` across all 8 LTspice rotations.
    """
    order = list(dict.fromkeys(list(prefer) + list(ALL_ROTATIONS)))
    unit: Dict[str, Tuple[float, float]] = {}
    for r, (dx, dy) in role_dirs.items():
        n = math.hypot(dx, dy)
        if n > 1e-6:
            unit[r] = (dx / n, dy / n)
    best_rot, best_cost = order[0], float("inf")
    for rot in order:
        sd = stock_dual_gate_dirs(rot)
        cost = 0.0
        for r, (ux, uy) in unit.items():
            if r in sd:
                w = (weights or {}).get(r, 1.0)
                cost += w * ((ux - sd[r][0]) ** 2 + (uy - sd[r][1]) ** 2)
        if cost < best_cost - 1e-6:
            best_rot, best_cost = rot, cost
    return best_rot, best_cost


def resolve_dual_gate_mosfet_pins(
    center: Tuple[float, float],
    size: float,
    touches: Sequence,
    pins: Sequence[Pin],
    is_anchored: Callable[[str], bool],
    cur_rot: str,
    ring: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, str], str]:
    """Bind traced nets to 4-pin dual-gate MOSFET terminals `(D, G2, G1, S)` and pick 8-way rotation.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `center` and `size` in `work_px`, Stage 5 `touches`, Stage 3 `pins`, `is_anchored`
        predicate, `cur_rot`, and optional fitted `ring` `(cx, cy, R, hw)`.
    Outputs: `(pin_name_to_net_dict, best_rotation)` matching all bound leads across `R0..M270`.
    """
    cx, cy = (float(ring[0]), float(ring[1])) if ring else center
    cands, penalty, net_dir, specks = _filter_ring_touches_and_specks(touches, cx, cy, size, ring, is_anchored)

    kp: Dict[str, Tuple[float, float, float]] = {}
    for p in pins:
        nm = str(p.name or "").upper()
        conf = 1.0 if p.conf is None else float(p.conf)
        if nm in DG_ROLES and p.x is not None and p.y is not None and conf >= _MIN_NAMING_CONF and nm not in kp:
            kp[nm] = (float(p.x), float(p.y), conf)

    named: Dict[str, Tuple[str, float, Tuple[float, float]]] = {}
    for t in touches:
        nm = str(t.port_name or "").upper() if t.from_keypoint else ""
        if nm not in DG_ROLES or nm in named or nm not in kp or t.net_name in specks:
            continue
        if t.net_name not in cands:
            cands.append(t.net_name)
        named[nm] = (t.net_name, kp[nm][2], (float(t.x), float(t.y)))

    for nm, (kx, ky, kc) in kp.items():
        if nm in named:
            continue
        used = {v[0] for v in named.values()}
        near = [(math.hypot(t.x - kx, t.y - ky), t) for t in touches if t.net_name in cands and t.net_name not in used]
        if not near:
            continue
        d, t = min(near, key=lambda it: it[0])
        kdx, kdy, tdx, tdy = kx - cx, ky - cy, float(t.x) - cx, float(t.y) - cy
        cos = (kdx * tdx + kdy * tdy) / ((math.hypot(kdx, kdy) * math.hypot(tdx, tdy)) or 1.0)
        if d <= 0.45 * size and cos >= 0.85:
            named[nm] = (t.net_name, 0.8 * kc, (kx, ky))

    role_net: Dict[str, str] = {r: v[0] for r, v in named.items()}
    role_dir: Dict[str, Tuple[float, float]] = {r: (v[2][0] - cx, v[2][1] - cy) for r, v in named.items()}
    ref_rot = _best_dual_gate_rotation(role_dir, prefer=(cur_rot,))[0] if named else cur_rot

    rem_roles = [r for r in DG_ROLES if r not in role_net]
    rem_nets = [n for n in cands if n not in role_net.values()]
    if rem_roles and rem_nets:
        sd = stock_dual_gate_dirs(ref_rot)
        cost = np.zeros((len(rem_nets), len(rem_roles)))
        for i, n in enumerate(rem_nets):
            dx, dy = net_dir[n]
            dl = math.hypot(dx, dy) or 1.0
            for j, r in enumerate(rem_roles):
                cost[i, j] = (dx / dl - sd[r][0]) ** 2 + (dy / dl - sd[r][1]) ** 2 + penalty.get(n, 0.0)
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] <= 1.25:
                r, n = rem_roles[j], rem_nets[i]
                role_net[r] = n
                role_dir[r] = net_dir[n]

    # Fallback: an unassigned role may share a net ONLY with a touch strictly in its own quadrant
    sd_ref = stock_dual_gate_dirs(ref_rot)
    for r in DG_ROLES:
        if r in role_net:
            continue
        best_t = None
        sx, sy = sd_ref[r]
        for t in touches:
            if t.net_name not in cands or not _touch_on_circle(t, cx, cy, size, ring):
                continue
            dx, dy = float(t.x) - cx, float(t.y) - cy
            dl = math.hypot(dx, dy)
            if dl < 0.2 * size:
                continue
            # Must lie strictly in the same quadrant (never steal D's net onto S or G2's onto G1)
            if (dx * sx <= 0.0) or (dy * sy <= 0.0):
                continue
            cos = (dx * sx + dy * sy) / dl
            if cos > 0.90 and (best_t is None or cos > best_t[0]):
                best_t = (cos, t.net_name, (dx, dy))
        if best_t is not None:
            role_net[r] = best_t[1]
            role_dir[r] = best_t[2]

    rot = ref_rot
    if role_dir:
        weights = {r: (1.0 if r in named else 0.5) for r in role_dir}
        rot = _best_dual_gate_rotation(role_dir, weights, prefer=(ref_rot, cur_rot))[0]
    return role_net, rot


def _cardinal_vec(dx: float, dy: float) -> Tuple[float, float]:
    """Quantize a 2D vector onto its dominant unit cardinal direction.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: Vector components `dx` and `dy`.
    Outputs: Unit cardinal tuple `(±1.0, 0.0)` or `(0.0, ±1.0)`.
    """
    if abs(dx) >= abs(dy):
        return (1.0, 0.0) if dx >= 0.0 else (-1.0, 0.0)
    return (0.0, 1.0) if dy >= 0.0 else (0.0, -1.0)


def _seg_exit_kind(
    seg: object,
    tx: float,
    ty: float,
    tv: float,
    can_vec: Tuple[float, float],
    inl_vec: Tuple[float, float],
    can_orient: str,
    inl_orient: str,
    cx: float,
    cy: float,
    rr: float,
    size: float,
    min_near_u: float,
) -> Optional[str]:
    """Classify whether one traced segment near a touch exits canonically or inline opposite Base/Gate.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `seg` traced segment (`work_px`), touch `(tx, ty)`, normalized `tv`, cardinal axes/orients, ring `(cx, cy, rr)`, `size`, and `min_near_u`.
    Outputs: `'can'` (perpendicular exit), `'inl'` (inline `-B` exit), or `None` if unrelated.
    """
    d = point_to_segment_dist(tx, ty, seg.x1, seg.y1, seg.x2, seg.y2)
    if seg.orient == can_orient and d <= max(16.0, 0.22 * size):
        ext_can = max(
            (seg.x1 - tx) * can_vec[0] + (seg.y1 - ty) * can_vec[1],
            (seg.x2 - tx) * can_vec[0] + (seg.y2 - ty) * can_vec[1],
        )
        return "can" if ext_can >= max(6.0, 0.05 * size) else None
    if seg.orient != inl_orient or d > max(10.0, 0.16 * size):
        return None
    ext_inl = max(
        (seg.x1 - tx) * inl_vec[0] + (seg.y1 - ty) * inl_vec[1],
        (seg.x2 - tx) * inl_vec[0] + (seg.y2 - ty) * inl_vec[1],
    )
    near_u = min(
        (seg.x1 - cx) * inl_vec[0] + (seg.y1 - cy) * inl_vec[1],
        (seg.x2 - cx) * inl_vec[0] + (seg.y2 - cy) * inl_vec[1],
    ) / rr
    seg_v = (
        (0.5 * (seg.x1 + seg.x2) - cx) * can_vec[0]
        + (0.5 * (seg.y1 + seg.y2) - cy) * can_vec[1]
    ) / rr
    in_side_band = (-0.15 <= seg_v <= 0.95) and (tv <= 1.00)
    diag_rim_exit = (near_u >= 0.95) and (0.50 <= seg_v <= 1.40) and (tv <= 1.00)
    if ext_inl >= max(10.0, 0.20 * size) and near_u >= min_near_u and (in_side_band or diag_rim_exit):
        return "inl"
    return None


def _eval_inline_role(
    net: Optional[str],
    other_net: Optional[str],
    b_net: Optional[str],
    can_vec: Tuple[float, float],
    can_sign: float,
    inl_vec: Tuple[float, float],
    inl_orient: str,
    can_orient: str,
    cx: float,
    cy: float,
    rr: float,
    size: float,
    has_ring: bool,
    proj_touches: Sequence[Tuple[str, float, float, float, float]],
    segs_by_net: Dict[str, List],
) -> bool:
    """Determine whether one C/E transistor role exits inline along `-B` from projected ring touches and segments.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: Role `net`/`other_net`/`b_net`, axis vectors/orients, ring `(cx, cy, rr)`, `size`, `has_ring`, `proj_touches`, and `segs_by_net` (`work_px`).
    Outputs: `True` if traced segments or direct ring abutment confirm an inline `-B` exit without a canonical exit, else `False`.
    """
    if not net:
        return False
    shared_net = (net == b_net) or (net == other_net)
    min_half_v = (0.10 * size) / rr
    role_touches = [
        (tx, ty, tu, can_sign * tv_c)
        for tn, tx, ty, tu, tv_c in proj_touches
        if tn == net and (not shared_net or (can_sign * tv_c) >= min_half_v)
    ]
    if not role_touches:
        return False

    min_near_u = 0.45 if has_ring else 0.0
    segs = segs_by_net.get(net) or []
    has_inl = False
    for tx, ty, _tu, tv in role_touches:
        for seg in segs:
            kind = _seg_exit_kind(
                seg, tx, ty, tv, can_vec, inl_vec, can_orient, inl_orient, cx, cy, rr, size, min_near_u
            )
            if kind == "can":
                return False
            if kind == "inl":
                has_inl = True
    if has_inl:
        return True

    # Direct component abutment fallback (no traced intermediate wire segment)
    if has_ring and not segs:
        has_outer_can = any(tv >= 1.00 and tv > tu for _, _, tu, tv in role_touches)
        has_outer_inl = any(tu >= 1.00 and 0.10 <= tv <= 0.85 and tu >= tv + 0.25 for _, _, tu, tv in role_touches)
        return has_outer_inl and not has_outer_can
    return False


def detect_inline_transistor_pins(
    comp_type: str,
    rot: str,
    center: Tuple[float, float],
    size: float,
    pin_nets: Dict[str, str],
    touches: Sequence,
    traced_segments: Sequence,
    ring: Optional[Sequence[float]] = None,
) -> Tuple[bool, bool]:
    """Detect whether a bound BJT/JFET's collector/drain and/or emitter/source lead exits inline opposite Base/Gate.

    Stage: Stage 6 (Verifiers — Transistor Pin Binding & Orientation).
    Inputs: `comp_type`, `rot`, `center` and `size` in `work_px`, `pin_nets`, `touches`, `traced_segments`, and optional `ring`.
    Outputs: `(inline_c, inline_e)` tuple of booleans for custom inline pin rendering/routing.
    """
    ct = (comp_type or "").lower()
    if ct not in ("npn", "pnp", "njf", "pjf") or not touches or not traced_segments:
        return False, False

    sd = stock_role_dirs(ct, rot)
    if not sd or "B" not in sd or "C" not in sd or "E" not in sd:
        return False, False

    c_net = pin_nets.get(pin_name(ct, "C"))
    e_net = pin_nets.get(pin_name(ct, "E"))
    target_nets = {n for n in (c_net, e_net) if n}
    if not target_nets:
        return False, False

    cx, cy = (float(ring[0]), float(ring[1])) if ring else center
    rr = float(ring[2]) if (ring and len(ring) >= 3 and float(ring[2]) > 4.0) else (0.45 * size)
    b_vec = _cardinal_vec(sd["B"][0], sd["B"][1])
    inl_vec = (-b_vec[0], -b_vec[1])
    can_c = _cardinal_vec(sd["C"][0], sd["C"][1])
    can_e = _cardinal_vec(sd["E"][0], sd["E"][1])
    inl_orient = "H" if abs(inl_vec[0]) > 0.5 else "V"
    can_orient = "V" if inl_orient == "H" else "H"
    b_net = pin_nets.get(pin_name(ct, "B"))

    # Project touches once into normalized (u along -B, v along C) ring coordinates
    proj_touches = [
        (
            t.net_name,
            float(t.x),
            float(t.y),
            ((float(t.x) - cx) * inl_vec[0] + (float(t.y) - cy) * inl_vec[1]) / rr,
            ((float(t.x) - cx) * can_c[0] + (float(t.y) - cy) * can_c[1]) / rr,
        )
        for t in touches
    ]
    segs_by_net: Dict[str, List] = {}
    for seg in traced_segments:
        sn = getattr(seg, "net_name", None)
        if sn in target_nets:
            segs_by_net.setdefault(sn, []).append(seg)

    e_sign = 1.0 if (can_e[0] * can_c[0] + can_e[1] * can_c[1]) > 0.0 else -1.0
    inl_c = _eval_inline_role(
        c_net, e_net, b_net, can_c, 1.0, inl_vec, inl_orient, can_orient, cx, cy, rr, size, ring is not None, proj_touches, segs_by_net
    )
    inl_e = _eval_inline_role(
        e_net, c_net, b_net, can_e, e_sign, inl_vec, inl_orient, can_orient, cx, cy, rr, size, ring is not None, proj_touches, segs_by_net
    )
    return inl_c, inl_e
