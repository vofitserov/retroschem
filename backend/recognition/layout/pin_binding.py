"""Component orientation reconciliation and pin-to-traced-net binding strategies.

Layer 0 (leaf) of ``backend.recognition.layout``:
  - 2-pin axis alignment and unverified polcap polarity flipping
    (``_align_two_pin_orientation``)
  - Identity-based 8-way transistor chirality and inline-pin geometry binding
    (``_bind_transistor_pins``)
  - Exact touch-to-world-pin net binding for multi-pin ICs / hybrid op-amps,
    3-pin ceramic crystals, axial + perpendicular side-pin passives
    (``varres`` / tapped coils), 2-pin passives, and 3+ pin components
    (``_assign_touches_to_world_pins``, ``_assign_component_pin_nets``)
  - Border-clipped partial component reconciliation
    (``_reconcile_partial_border_components``)
"""

from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.common.geometry import point_to_segment_dist
from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.wires.schema import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _VISION_PIN_TO_LTSPICE,
)
from backend.recognition.verifiers.transistor_pins import (
    TRANSISTOR_TYPES,
    best_rotation,
    detect_inline_transistor_pins,
    pin_name as tr_pin_name,
    resolve_transistor_pins,
    role_of,
)
from backend.vintage_library import (
    build_inline_transistor_custom_pins,
    get_world_pins,
    snap_to_grid,
)


def _get_ic_pins(el: Element, comp: ComponentModel) -> List[Pin]:
    """Return typed `Pin` list for an IC / multi-pin op-amp from `el.ic` or `comp.annotations`."""
    if el.ic is not None and el.ic.ic_pins:
        return [p if isinstance(p, Pin) else Pin.from_dict(p) for p in el.ic.ic_pins]
    raw = (comp.annotations or {}).get("ic_pins") or ()
    return [p if isinstance(p, Pin) else Pin.from_dict(p) for p in raw]


def _set_rotation_preserving_pin_midpoint(
    comp: ComponentModel,
    el: Element,
    new_rot: str,
) -> None:
    """Update `comp.rotation` (and sync `el.rotation`) while preserving the schematic pin midpoint."""
    new_rot_u = (new_rot or "R0").upper()
    if (comp.rotation or "R0").upper() == new_rot_u:
        el.rotation = new_rot_u
        return
    old_pins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    new_pins = get_world_pins(comp.type, comp.x, comp.y, new_rot_u, custom_pins=comp.custom_pins)
    if old_pins and new_pins:
        old_mx = 0.5 * (min(p["x"] for p in old_pins) + max(p["x"] for p in old_pins))
        old_my = 0.5 * (min(p["y"] for p in old_pins) + max(p["y"] for p in old_pins))
        new_mx = 0.5 * (min(p["x"] for p in new_pins) + max(p["x"] for p in new_pins))
        new_my = 0.5 * (min(p["y"] for p in new_pins) + max(p["y"] for p in new_pins))
        comp.x = int(comp.x + snap_to_grid(old_mx - new_mx))
        comp.y = int(comp.y + snap_to_grid(old_my - new_my))
    comp.rotation = new_rot_u
    el.rotation = new_rot_u


def _is_anchored_net(net_name: str, c_idx: int, net_to_comp_set: Dict[str, Set[int]]) -> bool:
    """Return True if `net_name` connects to GND, another component, or a named rail/external port."""
    if not net_name:
        return False
    if net_name == "0":
        return True
    if len(net_to_comp_set.get(net_name, set()) - {c_idx}) > 0:
        return True
    return not bool(re.fullmatch(r"N\d{3,}", net_name))


_FLIP_180: Dict[str, str] = {
    "R0": "R180",
    "R180": "R0",
    "R90": "R270",
    "R270": "R90",
    "M0": "M180",
    "M180": "M0",
    "M90": "M270",
    "M270": "M90",
}


def _align_two_pin_orientation(
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    touches: Sequence[PinTouch],
    wpins: List[Dict[str, Any]],
    trace: GraphTraceResult,
) -> None:
    """
    Snap a 2-pin part's axis to decisive physical wire entry, and flip an unverified
    polcap 180 degrees when its traced `+`/`-` keypoints oppose the placed polarity.
    """
    phys_h = trace.two_pin_is_horiz.get(c_idx)
    ann = comp.annotations or {}
    el_pol = el.polarity
    has_verified_pol = bool(
        ann.get("plus_mark")
        or (el_pol is not None and el_pol.plus_mark)
        or ann.get("diode_verified")
        or (el_pol is not None and el_pol.diode_verified)
        or comp.type in ("diode", "zener")
        or (
            comp.type == "ind"
            and sum(
                1
                for p in (el.pins or ())
                if p.source == "vision" and str(p.name or "").lower() in ("p0", "p1")
            )
            >= 2
        )
    )
    p0, p1 = wpins[0], wpins[1]
    wdx = float(p1["x"] - p0["x"])
    wdy = float(p1["y"] - p0["y"])
    rot_is_horiz = abs(wdx) > abs(wdy)

    if phys_h is not None and rot_is_horiz != phys_h and not has_verified_pol:
        xs = [t.x for t in touches]
        ys = [t.y for t in touches]
        spread_x = max(xs) - min(xs)
        spread_y = max(ys) - min(ys)
        if (phys_h and spread_x > max(8.0, spread_y * 1.25)) or (
            (not phys_h) and spread_y > max(8.0, spread_x * 1.25)
        ):
            pos_t = next(
                (t for t in touches if str(t.port_name or "").lower() in ("pos", "+")),
                None,
            )
            if phys_h:
                new_rot = "R90" if (pos_t is not None and pos_t.x > el.cx) else "R270"
            else:
                new_rot = "R180" if (pos_t is not None and pos_t.y > el.cy) else "R0"
            _set_rotation_preserving_pin_midpoint(comp, el, new_rot)
            wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
            p0, p1 = wpins[0], wpins[1]
            wdx = float(p1["x"] - p0["x"])
            wdy = float(p1["y"] - p0["y"])

    if comp.type == "polcap" and not (ann.get("plus_mark") or (el_pol is not None and el_pol.plus_mark)):
        wlen = math.hypot(wdx, wdy) or 1.0
        wux, wuy = wdx / wlen, wdy / wlen
        pos_t = next(
            (t for t in touches if t.from_keypoint and str(t.port_name or "").lower() in ("pos", "+")),
            None,
        )
        neg_t = next(
            (t for t in touches if t.from_keypoint and str(t.port_name or "").lower() in ("neg", "-")),
            None,
        )
        if pos_t is not None and neg_t is not None and pos_t.net_name != neg_t.net_name:
            dot = (neg_t.x - pos_t.x) * wux + (neg_t.y - pos_t.y) * wuy
            if dot < -4.0:
                _set_rotation_preserving_pin_midpoint(
                    comp, el, _FLIP_180.get((comp.rotation or "R0").upper(), "R180")
                )


def _bind_transistor_pins(
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    touches: Sequence[PinTouch],
    trace: GraphTraceResult,
) -> Dict[str, str]:
    """Identity-based traced net per transistor pin + chirality-matched orientation (all 8 transforms)
    plus inline-collector / inline-emitter custom pin geometry when traced leads exit opposite Base."""
    tr_size = float(max(1, min(el.bbox[2], el.bbox[3])))
    ring = el.polarity.body_ring if el.polarity is not None else None
    pin_nets, rot = resolve_transistor_pins(
        comp.type,
        (float(el.cx), float(el.cy)),
        tr_size,
        touches,
        el.pins or (),
        lambda n: _is_anchored_net(n, c_idx, trace.net_to_comp_indices),
        (comp.rotation or "R0").upper(),
        ring=ring,
    )
    _set_rotation_preserving_pin_midpoint(comp, el, rot)

    inline_c, inline_e = detect_inline_transistor_pins(
        comp.type,
        comp.rotation,
        (float(el.cx), float(el.cy)),
        tr_size,
        pin_nets,
        touches,
        trace.traced_segments,
        ring=ring,
    )
    if inline_c or inline_e:
        cpins, cbbox = build_inline_transistor_custom_pins(comp.type, inline_c=inline_c, inline_e=inline_e)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        if comp.annotations is None:
            comp.annotations = {}
        comp.annotations["bjt_inline_c"] = bool(inline_c)
        comp.annotations["bjt_inline_e"] = bool(inline_e)
        pol = el.ensure_polarity()
        pol.bjt_inline_c = bool(inline_c)
        pol.bjt_inline_e = bool(inline_e)
    return pin_nets


def _align_component_orientations_to_trace(
    trace: GraphTraceResult,
    comp_elements: List[Element],
    components: List[ComponentModel],
    *,
    bind_transistor_fn: Optional[Callable[..., Dict[str, str]]] = None,
) -> Dict[int, Dict[str, str]]:
    """
    Reconcile placed schematic orientations against traced image-space wire entries BEFORE
    pin assignment so:
      1. 2-pin components whose rotation axis contradicts decisive physical wire entry
         (`phys_is_horiz`) snap to the physical axis (never 90 degrees off their wires).
      2. Unverified `polcap` components whose traced `+` side opposes placed `rotation`
         flip 180 degrees so symbol polarity and wire sides agree without crossing.
      3. 3-pin transistors bind traced nets to pins by identity (named keypoints, then lead
         direction) and select the matching LTspice orientation across all 8 transforms.
    Returns the transistor pin bindings {c_idx: {pin name: traced net}}.
    """
    _bind_fn = bind_transistor_fn if bind_transistor_fn is not None else _bind_transistor_pins
    tr_pins: Dict[int, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if getattr(comp, "custom_pins", None):
            continue
        touches = trace.comp_touches.get(c_idx, [])
        if not touches:
            continue
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
        if len(wpins) == 2 and comp.type in (_SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES):
            _align_two_pin_orientation(c_idx, el, comp, touches, wpins, trace)
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3:
            tr_pins[c_idx] = _bind_fn(c_idx, el, comp, touches, trace)
    return tr_pins


def _assign_2pin_along_world_axis(
    el: Element,
    p0: Dict[str, Any],
    p1: Dict[str, Any],
    touches: List[PinTouch],
    name_map: Dict[str, str],
    *,
    is_polarized: bool = False,
) -> Dict[str, str]:
    """
    Assign image-space `touches` onto 2 world pins (`p0`, `p1`) strictly along the
    EXACT SIGNED world-pin vector `(p1 - p0)`. Guarantees left-to-left, right-to-right,
    top-to-top, and bottom-to-bottom binding across ALL rotations (`R0`, `R90`, `R180`, `R270`).
    """
    wdx = float(p1["x"] - p0["x"])
    wdy = float(p1["y"] - p0["y"])
    wlen = math.hypot(wdx, wdy) or 1.0
    ux, uy = wdx / wlen, wdy / wlen

    kp_ts = [t for t in touches if t.from_keypoint]
    if len(kp_ts) >= 2:
        kp_projs = [(t.x - el.cx) * ux + (t.y - el.cy) * uy for t in kp_ts]
        if (max(kp_projs) - min(kp_projs)) >= max(8.0, 0.30 * min(el.bbox[2], el.bbox[3])):
            ref_cx = 0.5 * (min(t.x for t in kp_ts) + max(t.x for t in kp_ts))
            ref_cy = 0.5 * (min(t.y for t in kp_ts) + max(t.y for t in kp_ts))
        else:
            ref_cx, ref_cy = float(el.cx), float(el.cy)
    else:
        ref_cx, ref_cy = float(el.cx), float(el.cy)

    p0_name, p1_name = str(p0["name"]), str(p1["name"])
    neg_side: List[Tuple[int, float, int, float, str]] = []
    pos_side: List[Tuple[int, float, int, float, str]] = []
    for t in touches:
        proj = (t.x - ref_cx) * ux + (t.y - ref_cy) * uy
        perp = abs(-(t.x - ref_cx) * uy + (t.y - ref_cy) * ux)
        mapped_pn = name_map.get(str(t.port_name or ""), str(t.port_name or ""))
        if proj <= 0.0:
            prio = 0 if (is_polarized and mapped_pn == p0_name) else (1 if t.from_keypoint else 2)
            neg_side.append((prio, perp, t.dist, -abs(proj), t.net_name))
        else:
            prio = 0 if (is_polarized and mapped_pn == p1_name) else (1 if t.from_keypoint else 2)
            pos_side.append((prio, perp, t.dist, -abs(proj), t.net_name))

    net0 = min(neg_side)[4] if neg_side else None
    net1 = min(pos_side)[4] if pos_side else None

    distinct_nets: List[str] = []
    for t in sorted(touches, key=lambda it: (it.x - ref_cx) * ux + (it.y - ref_cy) * uy):
        if t.net_name not in distinct_nets:
            distinct_nets.append(t.net_name)

    if net0 is None and net1 is None and len(distinct_nets) >= 1:
        net0 = distinct_nets[0]
    elif net0 is None and len(distinct_nets) >= 2:
        net0 = next((n for n in distinct_nets if n != net1), None)
    if net1 is None and len(distinct_nets) >= 2:
        net1 = next((n for n in reversed(distinct_nets) if n != net0), None)
    if net0 is not None and net0 == net1 and len(distinct_nets) >= 2:
        other = next(n for n in distinct_nets if n != net0)
        if pos_side and any(it[4] == other for it in pos_side):
            net1 = other
        elif neg_side and any(it[4] == other for it in neg_side):
            net0 = other

    # When both assigned nets came from fallback on the same side of ref_c (one side was empty),
    # align their order along the signed world-pin axis (ux, uy) so dot(img_vec, world_vec) >= 0!
    if net0 is not None and net1 is not None and net0 != net1 and (not neg_side or not pos_side):
        p0_ts = [(t.x - ref_cx) * ux + (t.y - ref_cy) * uy for t in touches if t.net_name == net0]
        p1_ts = [(t.x - ref_cx) * ux + (t.y - ref_cy) * uy for t in touches if t.net_name == net1]
        if p0_ts and p1_ts and (sum(p0_ts) / len(p0_ts)) > (sum(p1_ts) / len(p1_ts)):
            net0, net1 = net1, net0

    out: Dict[str, str] = {}
    if net0 is not None:
        out[p0_name] = net0
    if net1 is not None:
        out[p1_name] = net1
    return out


def _assign_axial_plus_side_pins(
    el: Element,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    side_pin_names: Sequence[str],
    name_map: Dict[str, str],
) -> Dict[str, str]:
    """
    Unified pin matcher for 3+-pin axial + perpendicular side-pin components:
      - Variable resistors (`varres`: pins `1`, `2`, `W`)
      - Middle-tapped coils (`ind` with `custom_pins` / `ind_tapped`: pins `1`, `2`, `TAP`/`TAP1`/`TAP2`)
    Matches side pin(s) directly by port name or port proximity, then assigns axial pins
    `1` and `2` strictly along the SIGNED world-pin axis `p1 - p0`.
    """
    pin_assign: Dict[str, str] = {}
    wpin_by_name = {str(wp["name"]): wp for wp in wpins}
    side_set = {s.upper() for s in side_pin_names}

    for sp_name in side_pin_names:
        if sp_name not in wpin_by_name:
            continue
        sp_up = sp_name.upper()
        named_hits = [
            t
            for t in touches
            if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() == sp_up
            or (sp_up == "TAP" and str(t.port_name or "").lower().startswith("tap"))
        ]
        if named_hits:
            best_s = min(named_hits, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
            pin_assign[sp_name] = best_s.net_name
            continue
        sp_ports = [
            p
            for p in (el.pins or ())
            if p.x is not None
            and p.y is not None
            and (
                name_map.get(str(p.name or ""), str(p.name or "")).upper() == sp_up
                or (sp_up == "TAP" and bool(p.is_middle_tap))
            )
        ]
        if sp_ports:
            wx_p, wy_p = float(sp_ports[0].x), float(sp_ports[0].y)
            cand_s = [
                t for t in touches if not (t.from_keypoint and str(t.port_name or "") in ("p0", "p1", "1", "2"))
            ] or touches
            best_s = min(cand_s, key=lambda t: math.hypot(t.x - wx_p, t.y - wy_p))
            if math.hypot(best_s.x - wx_p, best_s.y - wy_p) <= max(24.0, 0.48 * float(max(el.bbox[2], el.bbox[3]))):
                pin_assign[sp_name] = best_s.net_name

    p0, p1 = wpin_by_name.get("1"), wpin_by_name.get("2")
    if p0 is not None and p1 is not None:
        is_ind_like = el.comp_type in ("ind", "ind_tapped")
        tap_used_nets = {pin_assign[s] for s in side_pin_names if s in pin_assign}
        distinct_touch_nets = {t.net_name for t in touches if t.net_name}

        def _is_side_touch(t: PinTouch) -> bool:
            raw_pn = str(t.port_name or "").strip()
            mapped_up = name_map.get(raw_pn, raw_pn).upper()
            if mapped_up in side_set:
                return True
            if is_ind_like and (raw_pn.lower().startswith("tap") or raw_pn.upper() == "CT"):
                return True
            return False

        axial_touches = [t for t in touches if not _is_side_touch(t)]
        if is_ind_like and tap_used_nets and len(distinct_touch_nets - tap_used_nets) >= 2:
            # Prefer non-tap nets for end pins when at least 2 distinct end nets exist
            non_tap_ax = [
                t for t in axial_touches
                if (t.net_name not in tap_used_nets)
                or (t.from_keypoint and str(t.port_name or "").lower() in ("p0", "p1", "1", "2"))
            ]
            if non_tap_ax:
                axial_touches = non_tap_ax
        if not axial_touches:
            axial_touches = list(touches)
        pin_assign.update(_assign_2pin_along_world_axis(el, p0, p1, axial_touches, name_map, is_polarized=False))

    # For 2-terminal rheostat/preset variable resistors (`varres` like VR101/VR701 where YOLO has
    # only 2 end keypoints and no 3rd perpendicular wiper wire exists), connect wiper 'W' cleanly:
    # first check for a 3rd perpendicular touch net, else tie 'W' to end pin '2' (rheostat tie).
    if el.comp_type == "varres" and "W" in wpin_by_name and "W" not in pin_assign:
        used_end_nets = {pin_assign.get("1"), pin_assign.get("2")} - {None}
        third_hits = [
            t for t in touches
            if t.net_name and t.net_name not in used_end_nets
            and math.hypot(t.x - el.cx, t.y - el.cy) <= max(28.0, 0.55 * float(max(el.bbox[2], el.bbox[3])))
        ]
        if third_hits:
            best_w = min(third_hits, key=lambda t: math.hypot(t.x - el.cx, t.y - el.cy))
            pin_assign["W"] = best_w.net_name
        else:
            has_explicit_w_kp = any(
                name_map.get(str(p.name or ""), str(p.name or "")).upper() == "W"
                for p in (el.pins or ())
            )
            if (not has_explicit_w_kp) and pin_assign.get("2"):
                pin_assign["W"] = pin_assign["2"]
            elif (not has_explicit_w_kp) and pin_assign.get("1"):
                pin_assign["W"] = pin_assign["1"]

    return pin_assign


def _assign_3pin_crystal_pins(
    el: Element,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    name_map: Dict[str, str],
) -> Dict[str, str]:
    """
    Exact pin assignment for 3-pin ceramic crystal filters (`Z101 10.7MM` style:
    split-side pins `"1"`, `"2"` + opposite center `"GND"` across all 4 rotations):
      1. Matches `"GND"` by explicit `gnd` keypoint / port proximity / projection along
         the vector `mid(1, 2) -> GND`.
      2. Matches `"1"` and `"2"` strictly along the signed split-side vector `(p2 - p1)`.
    """
    pin_assign: Dict[str, str] = {}
    wpin_by_name = {str(wp["name"]): wp for wp in wpins}
    p1 = wpin_by_name.get("1")
    p2 = wpin_by_name.get("2")
    pg = wpin_by_name.get("GND") or wpin_by_name.get("3")
    if pg is None or p1 is None or p2 is None:
        return {}

    g_name = str(pg["name"])
    # 1. Assign GND pin first (explicit keypoint -> port proximity -> directional projection)
    gnd_named = [
        t
        for t in touches
        if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() in ("GND", "3")
    ]
    used_gnd_touch: Optional[PinTouch] = None
    if gnd_named:
        used_gnd_touch = min(gnd_named, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
        pin_assign[g_name] = used_gnd_touch.net_name
    else:
        g_ports = [
            p
            for p in (el.pins or ())
            if p.x is not None
            and p.y is not None
            and name_map.get(str(p.name or ""), str(p.name or "")).upper() in ("GND", "3")
        ]
        if g_ports:
            gx, gy = float(g_ports[0].x), float(g_ports[0].y)
            cand_g = [
                t for t in touches if not (t.from_keypoint and str(t.port_name or "") in ("p0", "p1", "1", "2"))
            ] or touches
            best_g = min(cand_g, key=lambda t: math.hypot(t.x - gx, t.y - gy))
            if math.hypot(best_g.x - gx, best_g.y - gy) <= max(26.0, 0.55 * float(max(el.bbox[2], el.bbox[3]))):
                used_gnd_touch = best_g
                pin_assign[g_name] = best_g.net_name
        if g_name not in pin_assign and touches:
            # Project touches along the world vector mid(1, 2) -> GND
            mx = 0.5 * (float(p1["x"]) + float(p2["x"]))
            my = 0.5 * (float(p1["y"]) + float(p2["y"]))
            gdx, gdy = float(pg["x"]) - mx, float(pg["y"]) - my
            glen = math.hypot(gdx, gdy) or 1.0
            gux, guy = gdx / glen, gdy / glen
            pos_g = [
                t for t in touches if ((t.x - el.cx) * gux + (t.y - el.cy) * guy) > 0.0
            ]
            if pos_g:
                used_gnd_touch = max(
                    pos_g,
                    key=lambda t: ((t.x - el.cx) * gux + (t.y - el.cy) * guy) - 0.35 * abs(-(t.x - el.cx) * guy + (t.y - el.cy) * gux),
                )
                pin_assign[g_name] = used_gnd_touch.net_name

    # 2. Assign split-side pins `"1"` and `"2"` along signed vector `(p2 - p1)`.
    #    Strictly exclude ALL touches sitting on the GND half of the 3-pin crystal
    #    (not just `used_gnd_touch` itself — a 3-pin filter often has BOTH a keypoint touch
    #    and a perimeter rim touch on the bottom GND lead; leaving the rim touch in
    #    `split_touches` caused Z101.1 & CF101.1 to snap to GND net '0'!).
    mx_s = 0.5 * (float(p1["x"]) + float(p2["x"]))
    my_s = 0.5 * (float(p1["y"]) + float(p2["y"]))
    gdx_s, gdy_s = float(pg["x"]) - mx_s, float(pg["y"]) - my_s
    glen_s = math.hypot(gdx_s, gdy_s) or 1.0
    gux_s, guy_s = gdx_s / glen_s, gdy_s / glen_s
    gnd_ref_x = used_gnd_touch.x if used_gnd_touch is not None else None
    gnd_ref_y = used_gnd_touch.y if used_gnd_touch is not None else None
    gnd_span = float(max(el.bbox[2], el.bbox[3]))

    def _is_gnd_side_touch(t: PinTouch) -> bool:
        if used_gnd_touch is not None and t is used_gnd_touch:
            return True
        if name_map.get(str(t.port_name or ""), str(t.port_name or "")).upper() in ("GND", "3"):
            return True
        if t.from_keypoint and name_map.get(str(t.port_name or ""), str(t.port_name or "")) in ("1", "2"):
            return False
        # Exclude rim touches closely adjacent to the matched GND lead
        if gnd_ref_x is not None and gnd_ref_y is not None:
            if math.hypot(t.x - gnd_ref_x, t.y - gnd_ref_y) <= max(28.0, 0.32 * gnd_span):
                return True
        # Exclude touches lying strongly on the GND half past the crystal center along (mid -> GND)
        proj_g = (t.x - el.cx) * gux_s + (t.y - el.cy) * guy_s
        if proj_g > max(12.0, 0.16 * gnd_span):
            return True
        return False

    split_touches = [t for t in touches if not _is_gnd_side_touch(t)]
    if split_touches:
        pin_assign.update(
            _assign_2pin_along_world_axis(el, p1, p2, split_touches, name_map, is_polarized=False)
        )
    return pin_assign


def _pt_to_segment_dist(px_f: float, py_f: float, seg: TraceSegment) -> float:
    return point_to_segment_dist(px_f, py_f, seg.x1, seg.y1, seg.x2, seg.y2)


def _assign_custom_ic_pins(
    el: Element,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    ic_pins_meta: Sequence[Any],
    traced_segments: Optional[Sequence[TraceSegment]],
) -> Dict[str, str]:
    """Multi-pin IC / hybrid op-amp: named touches, else nearest touch / wire to the ic_pin port."""
    pin_assign_ic: Dict[str, str] = {}
    pins_norm = [ip if isinstance(ip, Pin) else Pin.from_dict(ip) for ip in ic_pins_meta]
    ic_pin_by_name: Dict[str, Pin] = {
        str("" if ip.pin is None else ip.pin).strip(): ip
        for ip in pins_norm
        if str("" if ip.pin is None else ip.pin).strip()
    }
    by_port_name: Dict[str, List[PinTouch]] = defaultdict(list)
    for t in touches:
        if t.port_name:
            raw_pn = str(t.port_name).strip()
            norm_pn = raw_pn[3:] if raw_pn.lower().startswith("pin") else raw_pn
            by_port_name[norm_pn].append(t)
            by_port_name[raw_pn].append(t)

    for wp in wpins:
        if wp.get("connected") is False:
            continue
        pname = str(wp["name"])
        named_hits = by_port_name.get(pname)
        if named_hits:
            best_t = min(named_hits, key=lambda t: (t.dist, 0 if t.from_keypoint else 1))
            pin_assign_ic[pname] = best_t.net_name
            continue
        ip = ic_pin_by_name.get(pname)
        if ip is not None:
            ix = float(ip.port_x if ip.port_x is not None else (ip.x if ip.x is not None else el.cx))
            iy = float(ip.port_y if ip.port_y is not None else (ip.y if ip.y is not None else el.cy))
            if touches:
                best_t = min(touches, key=lambda t: math.hypot(t.x - ix, t.y - iy))
                if math.hypot(best_t.x - ix, best_t.y - iy) <= 28.0:
                    pin_assign_ic[pname] = best_t.net_name
                    continue
            if traced_segments:
                best_s = None
                best_d = 22.0
                for seg in traced_segments:
                    if not seg.net_name:
                        continue
                    d = _pt_to_segment_dist(ix, iy, seg)
                    if d < best_d:
                        best_d = d
                        best_s = seg
                if best_s is not None:
                    pin_assign_ic[pname] = best_s.net_name
                    continue
        elif touches:
            wx_p, wy_p = float(wp["x"]), float(wp["y"])
            best_t = min(touches, key=lambda t: math.hypot(t.x - wx_p, t.y - wy_p))
            if math.hypot(best_t.x - wx_p, best_t.y - wy_p) <= 32.0:
                pin_assign_ic[pname] = best_t.net_name
    return pin_assign_ic


def _assign_named_keypoint_touches(
    el: Element,
    comp: ComponentModel,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    name_map: Dict[str, str],
    connected_touch_nets: Set[str],
) -> Dict[str, str]:
    """Bind named vision keypoint touches, rejecting dead-end specks."""
    pin_assign: Dict[str, str] = {}
    valid_pin_names = {wp["name"] for wp in wpins}
    near_real_rad = max(32.0, 0.42 * float(max(el.bbox[2], el.bbox[3])))
    used_kp_nets: Set[str] = set()
    for t in touches:
        if t.from_keypoint and t.port_name:
            lt_name = name_map.get(t.port_name, t.port_name)
            if lt_name in valid_pin_names and lt_name not in pin_assign:
                if comp.type in ("opamp", "opamp2", "ic") and t.net_name in used_kp_nets:
                    continue
                if t.net_name not in connected_touch_nets:
                    # Reject dead-end fragments whenever real connected nets are available
                    if len(connected_touch_nets) >= len(wpins):
                        continue
                    has_nearby_real = any(
                        (ot.net_name in connected_touch_nets)
                        and (ot.net_name not in used_kp_nets)
                        and math.hypot(ot.x - t.x, ot.y - t.y) <= near_real_rad
                        for ot in touches
                    )
                    if has_nearby_real:
                        continue
                # Transistors never reach here (identity binding in `_bind_transistor_pins`)
                pin_assign[lt_name] = t.net_name
                used_kp_nets.add(t.net_name)
    return pin_assign


def _assign_remaining_pins_by_geometry(
    c_idx: int,
    el: Element,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    net_to_comp_set: Dict[str, Set[int]],
    wpin_dir: Dict[str, Tuple[float, float]],
    pin_assign: Dict[str, str],
) -> None:
    """Hungarian assignment of unassigned pins to unused touch-net centroids (in place)."""
    el_rx = max(1.0, 0.5 * el.bbox[2])
    el_ry = max(1.0, 0.5 * el.bbox[3])
    remaining_wpins = [wp for wp in wpins if wp["name"] not in pin_assign]
    already_used_nets = set(pin_assign.values())

    by_net: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for t in touches:
        if t.net_name not in already_used_nets:
            by_net[t.net_name].append((t.x, t.y))

    net_items: List[Tuple[str, float, float]] = [
        (tnet, sum(p[0] for p in pts_n) / float(len(pts_n)), sum(p[1] for p in pts_n) / float(len(pts_n)))
        for tnet, pts_n in by_net.items()
    ]
    if not net_items or not remaining_wpins:
        return

    if len(net_items) > len(remaining_wpins):
        # Keep the most informative nets: anchored, new neighbours, most neighbours, ground
        chosen: List[Tuple[str, float, float]] = []
        covered_neighbors: Set[int] = set()
        for un in already_used_nets:
            covered_neighbors |= (net_to_comp_set.get(un, set()) - {c_idx})
        rem = list(net_items)
        while len(chosen) < len(remaining_wpins) and rem:
            rem.sort(
                key=lambda it: (
                    1 if _is_anchored_net(it[0], c_idx, net_to_comp_set) else 0,
                    len((net_to_comp_set.get(it[0], set()) - {c_idx}) - covered_neighbors),
                    len(net_to_comp_set.get(it[0], set()) - {c_idx}),
                    1 if it[0] == "0" else 0,
                ),
                reverse=True,
            )
            pick = rem.pop(0)
            chosen.append(pick)
            covered_neighbors |= (net_to_comp_set.get(pick[0], set()) - {c_idx})
        net_items = chosen

    cost = np.zeros((len(net_items), len(remaining_wpins)), dtype=np.float64)
    for ni, (_, mx, my) in enumerate(net_items):
        nx = (mx - el.cx) / el_rx
        ny = (my - el.cy) / el_ry
        nlen = math.hypot(nx, ny) or 1.0
        nux, nuy = nx / nlen, ny / nlen
        for pi, wp in enumerate(remaining_wpins):
            wx_n, wy_n = wpin_dir[wp["name"]]
            wlen_n = math.hypot(wx_n, wy_n) or 1.0
            pos_d = math.hypot(nx - wx_n, ny - wy_n)
            ang_d = 1.0 - (nux * (wx_n / wlen_n) + nuy * (wy_n / wlen_n))
            cost[ni, pi] = pos_d + 0.5 * ang_d
    r_ind, c_ind = linear_sum_assignment(cost)
    for ri, ci in zip(r_ind, c_ind):
        pin_assign[remaining_wpins[ci]["name"]] = net_items[ri][0]


def _assign_touches_to_world_pins(
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    net_to_comp_set: Dict[str, Set[int]],
    traced_segments: Optional[Sequence[TraceSegment]] = None,
) -> Dict[str, str]:
    """
    Map traced image touches for component ``el`` onto exact LTspice world pins:
      - Multi-pin IC / hybrid op-amp (`custom_pins` on `ic`/`opamp*` or `ic_pins` metadata)
      - Axial + side-pin components (`varres` with `W`; tapped `ind`/`ind_tapped` with `TAP*`)
      - 2-pin components: the SIGNED world-pin vector `(p1 - p0)` binds left wires to the
        left pin, right to right, top to top, bottom to bottom across all rotations.
      - 3+ pin components (transistors, 3-pin op-amps): named vision keypoints
        (filtering dead-end noise specks) + unit-normalized Hungarian geometric assignment.
    """
    if not wpins:
        return {}

    name_map = _VISION_PIN_TO_LTSPICE.get(comp.type, {})
    ic_pins_meta = _get_ic_pins(el, comp)

    # Tapped coils with custom pins skip this and use the axial+side matcher below
    if getattr(comp, "custom_pins", None) and (
        comp.type in ("ic", "opamp", "opamp2") or bool(ic_pins_meta)
    ):
        return _assign_custom_ic_pins(el, wpins, touches, ic_pins_meta, traced_segments)

    if not touches:
        return {}

    if comp.type == "crystal" and len(wpins) >= 3:
        return _assign_3pin_crystal_pins(el, wpins, touches, name_map)
    if comp.type == "varres":
        return _assign_axial_plus_side_pins(el, wpins, touches, ("W",), name_map)
    if comp.type == "ind_tapped" or (comp.type == "ind" and len(wpins) >= 3):
        side_names = tuple(
            str(wp["name"]) for wp in wpins if str(wp["name"]) not in ("1", "2")
        ) or ("TAP",)
        return _assign_axial_plus_side_pins(el, wpins, touches, side_names, name_map)

    if len(wpins) == 1:
        ordered = sorted(touches, key=lambda t: (-len(net_to_comp_set.get(t.net_name, set())), t.dist))
        return {wpins[0]["name"]: ordered[0].net_name}

    if len(wpins) == 2:
        return _assign_2pin_along_world_axis(
            el,
            wpins[0],
            wpins[1],
            touches,
            name_map,
            is_polarized=(comp.type in _POLARIZED_2PIN_TYPES),
        )

    # 3+ pin components
    connected_touch_nets: Set[str] = {
        t.net_name for t in touches if _is_anchored_net(t.net_name, c_idx, net_to_comp_set)
    }
    px_mean = sum(p["x"] for p in wpins) / float(len(wpins))
    py_mean = sum(p["y"] for p in wpins) / float(len(wpins))
    p_rad = max(1.0, max(math.hypot(p["x"] - px_mean, p["y"] - py_mean) for p in wpins))
    wpin_dir: Dict[str, Tuple[float, float]] = {
        wp["name"]: ((wp["x"] - px_mean) / p_rad, (wp["y"] - py_mean) / p_rad) for wp in wpins
    }
    pin_assign = _assign_named_keypoint_touches(
        el, comp, wpins, touches, name_map, connected_touch_nets
    )
    if len(pin_assign) == len(wpins):
        return pin_assign
    _assign_remaining_pins_by_geometry(c_idx, el, wpins, touches, net_to_comp_set, wpin_dir, pin_assign)
    return pin_assign


def _assign_component_pin_nets(
    trace: GraphTraceResult,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    tr_pins: Optional[Dict[int, Dict[str, str]]] = None,
) -> Dict[str, Dict[str, str]]:
    """Traced net per LTspice / custom pin name for every component (transistors: identity binding)."""
    comp_pin_tnet: Dict[str, Dict[str, str]] = {}
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if tr_pins is not None and c_idx in tr_pins:
            comp_pin_tnet[comp.id] = dict(tr_pins[c_idx])
            continue
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        comp_pin_tnet[comp.id] = _assign_touches_to_world_pins(
            c_idx,
            el,
            comp,
            wpins,
            trace.comp_touches.get(c_idx, []),
            trace.net_to_comp_indices,
            traced_segments=trace.traced_segments,
        )
    return comp_pin_tnet


def _reconcile_partial_border_components(
    trace: GraphTraceResult,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """Cleanly reconcile pin binding / mirror chirality on border-clipped components:
    1. Single-port 2-pin crystals (`len(pin_map) == 1`, `len(el.pins) == 1`): bind the
       single traced net to whichever of the two world pins (`1`/`2`) lies closer in
       schematic space to that single detected port (avoids arbitrary axis-midpoint flips).
    2. Partial 2-lead transistors (`B` + one of `C`/`E`, missing the other): if a vision
       keypoint for the unassigned role (`C`/`E`) sits right on the assigned lead's side
       and mirroring across the base axis places that role on that exact side (matching
       both the vision keypoint and conventional chirality), flip to that mirror rotation.
    """
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        pin_map = comp_pin_tnet.get(comp.id)
        if not pin_map or comp.custom_pins:
            continue

        # 1. Single-port 2-pin crystal (e.g. border-clipped crystal with 1 visible lead)
        if comp.type == "crystal" and len(pin_map) == 1 and len(el.pins) == 1:
            p0 = el.pins[0]
            if p0.x is not None and p0.y is not None:
                wps = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
                if len(wps) == 2:
                    sx, sy = px_to_sch(float(p0.x), float(p0.y))
                    best_wp = min(wps, key=lambda wp: (float(wp["x"]) - sx) ** 2 + (float(wp["y"]) - sy) ** 2)
                    cur_pn, cur_net = next(iter(pin_map.items()))
                    tgt_pn = str(best_wp["name"])
                    if tgt_pn != cur_pn:
                        pin_map.clear()
                        pin_map[tgt_pn] = cur_net
            continue

        # 2. Partial 2-lead transistor whose unassigned role keypoint sits on the assigned C/E side
        if comp.type in TRANSISTOR_TYPES and len(pin_map) == 2:
            roles_map: Dict[str, Tuple[str, str]] = {}
            for pn, net in pin_map.items():
                r = role_of(pn)
                if r:
                    roles_map[r] = (pn, net)
            if "B" not in roles_map:
                continue
            has_c, has_e = ("C" in roles_map), ("E" in roles_map)
            if has_c == has_e:
                continue
            assigned_role = "C" if has_c else "E"
            missing_role = "E" if has_c else "C"
            kp_missing = [p for p in el.pins if role_of(p.name) == missing_role and p.x is not None and p.y is not None]
            kp_assigned = [p for p in el.pins if role_of(p.name) == assigned_role and p.x is not None and p.y is not None]
            if not kp_missing or kp_assigned:
                continue
            kp_b = [p for p in el.pins if role_of(p.name) == "B" and p.x is not None and p.y is not None]
            if not kp_b:
                continue
            ring = el.polarity.body_ring if el.polarity is not None else None
            cx, cy = (float(ring[0]), float(ring[1])) if (ring and len(ring) >= 2) else (float(el.cx), float(el.cy))
            _, assigned_net = roles_map[assigned_role]
            touches = [t for t in trace.comp_touches.get(c_idx, []) if t.net_name == assigned_net]
            if not touches:
                continue
            mx, my = float(kp_missing[0].x) - cx, float(kp_missing[0].y) - cy
            mn = math.hypot(mx, my)
            if mn < 1.0:
                continue
            tx_avg = sum(float(t.x) for t in touches) / len(touches) - cx
            ty_avg = sum(float(t.y) for t in touches) / len(touches) - cy
            tn = math.hypot(tx_avg, ty_avg)
            if tn < 1.0 or (mx * tx_avg + my * ty_avg) / (mn * tn) < 0.70:
                continue
            bx_d, by_d = float(kp_b[0].x) - cx, float(kp_b[0].y) - cy
            new_rot, _ = best_rotation(
                comp.type,
                {"B": (bx_d, by_d), missing_role: (tx_avg, ty_avg)},
            )
            if new_rot != comp.rotation:
                comp.rotation = new_rot
                old_pn, _ = roles_map[assigned_role]
                new_pn = tr_pin_name(comp.type, missing_role)
                del pin_map[old_pn]
                pin_map[new_pn] = assigned_net


__all__ = [
    "_FLIP_180",
    "_align_component_orientations_to_trace",
    "_align_two_pin_orientation",
    "_assign_2pin_along_world_axis",
    "_assign_3pin_crystal_pins",
    "_assign_axial_plus_side_pins",
    "_assign_component_pin_nets",
    "_assign_custom_ic_pins",
    "_assign_named_keypoint_touches",
    "_assign_remaining_pins_by_geometry",
    "_assign_touches_to_world_pins",
    "_bind_transistor_pins",
    "_get_ic_pins",
    "_is_anchored_net",
    "_pt_to_segment_dist",
    "_reconcile_partial_border_components",
    "_set_rotation_preserving_pin_midpoint",
]
