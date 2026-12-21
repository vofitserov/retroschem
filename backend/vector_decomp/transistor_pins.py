"""Transistor pin identity and orientation helpers (BJT B/C/E, FET G/D/S).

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

from ..vintage_library import get_world_pins

TRANSISTOR_TYPES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos"})
ALL_ROTATIONS: Tuple[str, ...] = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")
ROLES: Tuple[str, ...] = ("B", "C", "E")
_MIN_NAMING_CONF = 0.5  # weaker keypoints are unreliable: their roles fall back to lead directions
_ROLE_OF = {"B": "B", "G": "B", "C": "C", "D": "C", "E": "E", "S": "E"}
_BJT_NAME = {"B": "B", "C": "C", "E": "E"}
_FET_NAME = {"B": "G", "C": "D", "E": "S"}


def role_of(pin_name: object) -> Optional[str]:
    return _ROLE_OF.get(str(pin_name or "").upper())


def pin_name(comp_type: str, role: str) -> str:
    return (_BJT_NAME if comp_type in ("npn", "pnp") else _FET_NAME)[role]


def stock_role_dirs(comp_type: str, rotation: str) -> Dict[str, Tuple[float, float]]:
    """Unit vectors from the symbol's pin-box center to each role's pin for one orientation."""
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
    """Orientation (of all 8) whose pin directions best match `role_dirs` (role -> image direction
    from the body center). Returns (rotation, cost); ties keep the first of `prefer`, then R0.."""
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
    """All 8 orientations, those drawing the emitter/source on the conventional side first (below
    the collector for npn / n-channel, above it for pnp / p-channel). Only breaks exact ties, e.g.
    two unnamed leads that fit C/E either way."""
    want_e_below = comp_type in ("npn", "njf", "nmos")

    def penalty(rot: str) -> int:
        sd = stock_role_dirs(comp_type, rot)
        e_below = sd["E"][1] > sd["C"][1] + 1e-6
        return 0 if e_below == want_e_below else 1

    return tuple(sorted(ALL_ROTATIONS, key=penalty))


def rotation_preserving_roles(old_type: str, old_rot: str, new_type: str) -> str:
    """Orientation of `new_type` that keeps every role's pin on the side it had in (old_type, old_rot),
    e.g. npn R0 (C top) -> pnp M180 (C still top): a polarity change never swaps C and E nets."""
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
    """Optimal role -> net assignment by lead direction for one orientation, with its cost."""
    sd = stock_role_dirs(comp_type, rot)
    cost = np.zeros((len(nets), len(roles)))
    for i, n in enumerate(nets):
        dx, dy = net_dir[n]
        dl = math.hypot(dx, dy) or 1.0
        for j, r in enumerate(roles):
            cost[i, j] = (dx / dl - sd[r][0]) ** 2 + (dy / dl - sd[r][1]) ** 2 + (net_penalty or {}).get(n, 0.0)
    ri, ci = linear_sum_assignment(cost)
    return {roles[j]: nets[i] for i, j in zip(ri, ci)}, float(cost[ri, ci].sum())


def resolve_transistor_pins(
    comp_type: str,
    center: Tuple[float, float],
    size: float,
    touches: Sequence,
    ports: Sequence[dict],
    is_anchored: Callable[[str], bool],
    cur_rot: str,
    ring: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, str], str]:
    """Bind traced nets to transistor pins by identity and pick the matching orientation.

    `touches` carry (x, y, net_name, port_name, from_keypoint); `ports` are the vision keypoints
    (name, x, y, conf). A role is NAMED by its keypoint touch, else by the lead touch nearest to its
    keypoint. Unnamed roles take the remaining lead nets by direction relative to the orientation
    implied by the named roles (with nothing named: the orientation + assignment fitting the leads
    best, ties keeping `cur_rot`). With a fitted body circle `ring` (cx, cy, R, ...), unnamed leads
    must cross that circle: touches away from it (wires grazing the bbox corners) are ignored.
    Returns ({pin name: net}, orientation of all 8 best matching the bound leads' directions).
    """
    cx, cy = (float(ring[0]), float(ring[1])) if ring else center

    def on_circle(t) -> bool:
        d = math.hypot(float(t.x) - cx, float(t.y) - cy)
        # rim touches sit just outside the drawn circle / the painted body mask
        return not ring or 0.75 * ring[2] <= d <= max(1.15 * (ring[2] + ring[3]), 0.5 * size + 14.0)

    by_net: Dict[str, List[Tuple[float, float]]] = {}
    lead_pts: Dict[str, List[Tuple[float, float]]] = {}
    for t in touches:
        by_net.setdefault(t.net_name, []).append((float(t.x), float(t.y)))
        if on_circle(t):
            lead_pts.setdefault(t.net_name, []).append((float(t.x), float(t.y)))
    anchored = {n for n in by_net if is_anchored(n)}
    penalty: Dict[str, float] = {}
    # dead-end specks: a keypoint touch on an unanchored fragment right next to an anchored lead
    specks = {
        t.net_name
        for t in touches
        if t.from_keypoint and t.net_name not in anchored
        and any(o.net_name in anchored and math.hypot(o.x - t.x, o.y - t.y) < 0.3 * size for o in touches)
    }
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
    kp = {}
    for p in ports:
        r = role_of(p.get("name"))
        if r and "x" in p and "y" in p and float(p.get("conf", 1.0)) >= _MIN_NAMING_CONF and r not in kp:
            kp[r] = (float(p["x"]), float(p["y"]), float(p.get("conf", 1.0)))

    # 1. Named roles: keypoint touches first (a dead-end lead counts unless it is a speck next to an
    #    anchored lead), then the lead touch nearest to a keypoint whose own probe missed
    named: Dict[str, Tuple[str, float, Tuple[float, float]]] = {}
    for t in touches:
        r = role_of(t.port_name) if t.from_keypoint else None
        if not r or r in named or r not in kp:
            continue
        if t.net_name in specks:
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
        # the lead touch must lie near the keypoint AND on the same side of the body
        kdx, kdy, tdx, tdy = kx - cx, ky - cy, float(t.x) - cx, float(t.y) - cy
        cos = (kdx * tdx + kdy * tdy) / ((math.hypot(kdx, kdy) * math.hypot(tdx, tdy)) or 1.0)
        if d <= 0.5 * size and cos >= 0.8:
            named[r] = (t.net_name, 0.8 * kc, (kx, ky))
    # two roles on one net only if their keypoints sit on clearly separate leads (colliding keypoints
    # on one lead are unreliable: both roles fall back to lead directions)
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
    role_net: Dict[str, str] = {r: v[0] for r, v in named.items()}
    role_dir: Dict[str, Tuple[float, float]] = {r: (v[2][0] - cx, v[2][1] - cy) for r, v in named.items()}

    # 2. Unnamed roles take the remaining lead nets by direction
    rem_roles = [r for r in ROLES if r not in role_net]
    rem_nets = [n for n in cands if n not in role_net.values()]
    ref_rot = cur_rot
    if named:
        ref_rot = best_rotation(comp_type, role_dir, prefer=(cur_rot,))[0]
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
    # a role left without a lead of its own shares the net of a touch lying in its direction
    # (leads merged by the trace, e.g. a collector-emitter short)
    sd_ref = stock_role_dirs(comp_type, ref_rot)
    for r in ROLES:
        if r in role_net:
            continue
        best_t = None
        for t in touches:
            if t.net_name not in cands or not on_circle(t):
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

    # 3. Orientation best matching every bound lead (named leads weigh more)
    rot = ref_rot
    if role_dir:
        weights = {r: (1.0 if r in named else 0.5) for r in role_dir}
        rot = best_rotation(comp_type, role_dir, weights, prefer=(ref_rot, cur_rot))[0]
    return {pin_name(comp_type, r): n for r, n in role_net.items()}, rot
