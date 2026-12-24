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

from backend.recognition.core.types import Pin
from backend.vintage_library import get_world_pins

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
    pins: Sequence[Pin],
    is_anchored: Callable[[str], bool],
    cur_rot: str,
    ring: Optional[Sequence[float]] = None,
) -> Tuple[Dict[str, str], str]:
    """Bind traced nets to transistor pins by identity and pick the matching orientation.

    `touches` carry (x, y, net_name, port_name, from_keypoint); `pins` are the vision keypoints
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
    for p in pins:
        r = role_of(p.name)
        conf = 1.0 if p.conf is None else float(p.conf)
        if r and p.x is not None and p.y is not None and conf >= _MIN_NAMING_CONF and r not in kp:
            kp[r] = (float(p.x), float(p.y), conf)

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


def _cardinal_vec(dx: float, dy: float) -> Tuple[float, float]:
    if abs(dx) >= abs(dy):
        return (1.0, 0.0) if dx >= 0.0 else (-1.0, 0.0)
    return (0.0, 1.0) if dy >= 0.0 else (0.0, -1.0)


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    t = 0.0 if l2 <= 1e-6 else max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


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
    """
    Detect whether a bound BJT/JFET's collector/drain (`C`) and/or emitter/source (`E`)
    exits inline (opposite to the Base/Gate direction, e.g. Toshiba/Pioneer/Yamaha `BL CR ED`,
    `BL CU ER`, `BL CR ER`, `BR CL ED`, `BL CD ER`) rather than along the stock perpendicular axis.

    A role `r in ("C", "E")` is marked inline iff:
      1. A traced segment of `r`'s bound net leaves its rim touch along the `-B` (inline) axis
         starting right at the transistor rim (`d <= max(10, 0.16*size)`, outward run >= `max(10, 0.20*size)`),
      2. That segment does NOT cross over the transistor center onto the Base side (ruling out
         overhead supply buses grazing a canonical transistor), AND
      3. NO traced segment of `r`'s bound net leaves the rim touch along the canonical `C`/`E` axis
         (`d <= max(16, 0.22*size)`, outward run >= `max(6, 0.12*size)`).
    """
    ct = (comp_type or "").lower()
    if ct not in ("npn", "pnp", "njf", "pjf") or not touches or not traced_segments:
        return False, False

    sd = stock_role_dirs(ct, rot)
    if not sd or "B" not in sd or "C" not in sd or "E" not in sd:
        return False, False

    cx, cy = (float(ring[0]), float(ring[1])) if ring else center
    rr = float(ring[2]) if (ring and len(ring) >= 3 and float(ring[2]) > 4.0) else (0.45 * size)
    b_vec = _cardinal_vec(sd["B"][0], sd["B"][1])
    inl_vec = (-b_vec[0], -b_vec[1])
    inl_orient = "H" if abs(inl_vec[0]) > 0.5 else "V"
    can_orient = "V" if inl_orient == "H" else "H"

    b_net = pin_nets.get(pin_name(ct, "B"))
    d_max_inl = max(10.0, 0.16 * size)
    d_max_can = max(16.0, 0.22 * size)
    min_ext_inl = max(10.0, 0.20 * size)
    min_ext_can = max(6.0, 0.05 * size)

    # Index segments by net_name once for fast lookup
    target_nets = {
        pin_nets.get(pin_name(ct, "C")),
        pin_nets.get(pin_name(ct, "E")),
    }
    target_nets.discard(None)
    if not target_nets:
        return False, False
    segs_by_net: Dict[str, List] = {}
    for seg in traced_segments:
        sn = getattr(seg, "net_name", None)
        if sn in target_nets:
            segs_by_net.setdefault(sn, []).append(seg)

    def _is_role_inline(role: str) -> bool:
        net = pin_nets.get(pin_name(ct, role))
        if not net:
            return False
        can_vec = _cardinal_vec(sd[role][0], sd[role][1])
        # Select touches for this role (if shorted to B or the other C/E pin, restrict to this role's half)
        other_role = "E" if role == "C" else "C"
        other_net = pin_nets.get(pin_name(ct, other_role))
        role_touches = []
        for t in touches:
            if t.net_name != net:
                continue
            tx, ty = float(t.x), float(t.y)
            if net == b_net or net == other_net:
                # Must lie on this role's canonical half relative to body center
                if (tx - cx) * can_vec[0] + (ty - cy) * can_vec[1] < 0.10 * size:
                    continue
            role_touches.append((tx, ty))
        if not role_touches:
            return False

        segs = segs_by_net.get(net) or []
        has_can = False
        has_inl = False
        for tx, ty in role_touches:
            t_can_proj = (tx - cx) * can_vec[0] + (ty - cy) * can_vec[1]
            for seg in segs:
                d = _point_to_seg_dist(tx, ty, seg.x1, seg.y1, seg.x2, seg.y2)
                if seg.orient == can_orient and d <= d_max_can:
                    ext_can = max(
                        (seg.x1 - tx) * can_vec[0] + (seg.y1 - ty) * can_vec[1],
                        (seg.x2 - tx) * can_vec[0] + (seg.y2 - ty) * can_vec[1],
                    )
                    if ext_can >= min_ext_can:
                        has_can = True
                elif seg.orient == inl_orient and d <= d_max_inl:
                    ext_inl = max(
                        (seg.x1 - tx) * inl_vec[0] + (seg.y1 - ty) * inl_vec[1],
                        (seg.x2 - tx) * inl_vec[0] + (seg.y2 - ty) * inl_vec[1],
                    )
                    # Reject overhead/underneath rails crossing onto the Base side AND
                    # junction dots sitting near the canonical top/bottom pole (x < 0.45r).
                    near_proj_from_c = min(
                        (seg.x1 - cx) * inl_vec[0] + (seg.y1 - cy) * inl_vec[1],
                        (seg.x2 - cx) * inl_vec[0] + (seg.y2 - cy) * inl_vec[1],
                    )
                    # Lateral offset of the inline segment along the canonical axis:
                    # A true inline lead leaves through the side of the body circle (<= 1.05r),
                    # whereas a canonical lead turning 90 deg outside the circle has a bend
                    # beyond the circle pole (> 1.05r) while still within the circle width (< 0.95r).
                    seg_can_proj = (
                        (0.5 * (seg.x1 + seg.x2) - cx) * can_vec[0]
                        + (0.5 * (seg.y1 + seg.y2) - cy) * can_vec[1]
                    )
                    min_near_inl = 0.45 * rr if ring is not None else 0.0
                    in_side_band = (-0.15 * rr <= seg_can_proj <= 0.95 * rr) and (t_can_proj <= 1.00 * rr)
                    diag_rim_exit = (
                        near_proj_from_c >= 0.95 * rr
                        and 0.50 * rr <= seg_can_proj <= 1.40 * rr
                        and t_can_proj <= 1.00 * rr
                    )
                    if (
                        ext_inl >= min_ext_inl
                        and near_proj_from_c >= min_near_inl
                        and (in_side_band or diag_rim_exit)
                    ):
                        has_inl = True

        if has_can:
            return False
        if has_inl:
            return True

        # Fallback for inline leads that abut an adjacent component directly (no traced
        # intermediate wire segment, e.g. collector directly into a horizontal resistor):
        # require a circle-ring outer touch clearly on the -B side (t_inl >= 1.00r and
        # strictly more inline than canonical by >= 0.25r) with no pole touch on can_vec.
        if ring is not None and not segs:
            has_outer_inl_touch = False
            has_outer_can_touch = False
            for tx, ty in role_touches:
                t_inl = (tx - cx) * inl_vec[0] + (ty - cy) * inl_vec[1]
                t_can = (tx - cx) * can_vec[0] + (ty - cy) * can_vec[1]
                if t_can >= 1.00 * rr and t_can > t_inl:
                    has_outer_can_touch = True
                if t_inl >= 1.00 * rr and 0.10 * rr <= t_can <= 0.85 * rr and t_inl >= t_can + 0.25 * rr:
                    has_outer_inl_touch = True
            if has_outer_inl_touch and not has_outer_can_touch:
                return True

        return False

    return _is_role_inline("C"), _is_role_inline("E")
