"""
Schematic grid projection, component orientation & pin-to-touch binding,
O(1) spatial wire conflict index (`_GridWireIndex`), stub trimming, wire-track
alignment, micro-elbow straightening (`_ElbowStraightener`), and net labeling.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field
import heapq
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..common.geometry import UnionFind, point_to_segment_dist
from ..models import ComponentModel, JunctionModel, NetLabelModel, WireModel
from ..netlist import extract_point_to_net
from ..vintage_library import (
    build_inline_transistor_custom_pins,
    get_world_pins,
    is_inline_transistor,
    snap_to_grid,
    transform_point,
)
from .ic_geometry import (
    IcObstacle,
    _build_grid_aligned_ic_geometry,
    _clip_seg_outside_2pin_bodies,
    _clip_seg_outside_ic_boxes,
    _get_ic_world_boxes,
    _pt_in_ic_interior,
    _seg_hits_ic_interior,
)
from .schema import AnnotatedTextToken, DetectedElement
from .transistor_pins import detect_inline_transistor_pins, resolve_transistor_pins
from .wire_mask import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _VISION_PIN_TO_LTSPICE,
    _is_global_rail_flag_name,
)


def _set_rotation_preserving_pin_midpoint(
    comp: ComponentModel,
    el: DetectedElement,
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
    el: DetectedElement,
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
    el_ann = el.annotations or {}
    has_verified_pol = bool(
        ann.get("plus_mark")
        or el_ann.get("plus_mark")
        or ann.get("diode_verified")
        or el_ann.get("diode_verified")
        or comp.type in ("diode", "zener")
        or (
            comp.type == "ind"
            and sum(
                1
                for p in (el.ports or ())
                if p.get("source") == "vision" and str(p.get("name", "")).lower() in ("p0", "p1")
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

    if comp.type == "polcap" and not (ann.get("plus_mark") or el_ann.get("plus_mark")):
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
    el: DetectedElement,
    comp: ComponentModel,
    touches: Sequence[PinTouch],
    trace: GraphTraceResult,
) -> Dict[str, str]:
    """Identity-based traced net per transistor pin + chirality-matched orientation (all 8 transforms)
    plus inline-collector / inline-emitter custom pin geometry when traced leads exit opposite Base."""
    tr_size = float(max(1, min(el.bbox[2], el.bbox[3])))
    ring = (el.annotations or {}).get("body_ring")
    pin_nets, rot = resolve_transistor_pins(
        comp.type,
        (float(el.cx), float(el.cy)),
        tr_size,
        touches,
        el.ports or (),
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
        el.annotations["bjt_inline_c"] = bool(inline_c)
        el.annotations["bjt_inline_e"] = bool(inline_e)
    return pin_nets


def _align_component_orientations_to_trace(
    trace: GraphTraceResult,
    comp_elements: List[DetectedElement],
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
    el: DetectedElement,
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
    el: DetectedElement,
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
            for p in (el.ports or ())
            if "x" in p
            and "y" in p
            and (
                name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() == sp_up
                or (sp_up == "TAP" and bool(p.get("is_middle_tap")))
            )
        ]
        if sp_ports:
            wx_p, wy_p = float(sp_ports[0]["x"]), float(sp_ports[0]["y"])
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
                name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() == "W"
                for p in (el.ports or ())
            )
            if (not has_explicit_w_kp) and pin_assign.get("2"):
                pin_assign["W"] = pin_assign["2"]
            elif (not has_explicit_w_kp) and pin_assign.get("1"):
                pin_assign["W"] = pin_assign["1"]

    return pin_assign


def _assign_3pin_crystal_pins(
    el: DetectedElement,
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
            for p in (el.ports or ())
            if "x" in p
            and "y" in p
            and name_map.get(str(p.get("name") or ""), str(p.get("name") or "")).upper() in ("GND", "3")
        ]
        if g_ports:
            gx, gy = float(g_ports[0]["x"]), float(g_ports[0]["y"])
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
    el: DetectedElement,
    wpins: List[Dict[str, Any]],
    touches: List[PinTouch],
    ic_pins_meta: Sequence[Dict[str, Any]],
    traced_segments: Optional[Sequence[TraceSegment]],
) -> Dict[str, str]:
    """Multi-pin IC / hybrid op-amp: named touches, else nearest touch / wire to the ic_pin port."""
    pin_assign_ic: Dict[str, str] = {}
    ic_pin_by_name: Dict[str, Dict[str, Any]] = {
        str(ip.get("pin", "")).strip(): ip for ip in ic_pins_meta if str(ip.get("pin", "")).strip()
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
            ix = float(ip.get("port_x", ip.get("x", el.cx)))
            iy = float(ip.get("port_y", ip.get("y", el.cy)))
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
    el: DetectedElement,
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
    el: DetectedElement,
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
    el: DetectedElement,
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
    ic_pins_meta = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []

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


# ---------------------------------------------------------------------------
# Shared Orthogonal Planarization, Merging & Spatial Wire-Index Helpers
# ---------------------------------------------------------------------------

def _merge_1d_intervals(ivals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge sorted/unsorted overlapping or touching closed 1D intervals `[a, b]`."""
    if not ivals:
        return []
    ivals.sort()
    out: List[Tuple[int, int]] = []
    c0, c1 = ivals[0]
    for n0, n1 in ivals[1:]:
        if n0 <= c1:
            if n1 > c1:
                c1 = n1
        else:
            out.append((c0, c1))
            c0, c1 = n0, n1
    out.append((c0, c1))
    return out


def _planarize_net_segments(
    segs: Sequence[Tuple[int, int, int, int]],
    anchor_by_y: Dict[int, List[int]],
    anchor_by_x: Dict[int, List[int]],
    *,
    anchor_tol: int = 0,
) -> Tuple[Dict[Tuple[int, int], Set[Tuple[int, int]]], Set[Tuple[int, int]]]:
    """
    Merge collinear orthogonal segments of one net, split at every same-net HxV
    intersection and every anchor point (within `anchor_tol`), and return
    `(adjacency_graph, snapped_anchors_on_net)`. Runs in O(W log W).
    """
    h_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_raw: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2 in segs:
        if y1 == y2:
            h_raw[y1].append((x1, x2) if x1 <= x2 else (x2, x1))
        elif x1 == x2:
            v_raw[x1].append((y1, y2) if y1 <= y2 else (y2, y1))

    merged_h: List[Tuple[int, int, int]] = []
    for y, ivals in sorted(h_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            merged_h.append((c0, c1, y))

    merged_v: List[Tuple[int, int, int]] = []
    v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for x, ivals in sorted(v_raw.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            vi = len(merged_v)
            merged_v.append((x, c0, c1))
            v_by_x[x].append((c0, c1, vi))

    h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in merged_h]
    v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in merged_v]
    net_anchors: Set[Tuple[int, int]] = set()
    sorted_vx = sorted(v_by_x.keys())
    tol_offsets = range(-anchor_tol, anchor_tol + 1)

    for hi, (x0, x1, y) in enumerate(merged_h):
        for vx in sorted_vx[bisect_left(sorted_vx, x0) : bisect_right(sorted_vx, x1)]:
            for vy0, vy1, vi in v_by_x[vx]:
                if vy0 <= y <= vy1:
                    h_splits[hi].add(vx)
                    v_splits[vi].add(y)
        for dy in tol_offsets:
            for px in anchor_by_y.get(y + dy, ()):
                if x0 - anchor_tol <= px <= x1 + anchor_tol:
                    cx = min(max(px, x0), x1)
                    h_splits[hi].add(cx)
                    net_anchors.add((cx, y))

    for vi, (x, y0, y1) in enumerate(merged_v):
        for dx in tol_offsets:
            for py in anchor_by_x.get(x + dx, ()):
                if y0 - anchor_tol <= py <= y1 + anchor_tol:
                    cy = min(max(py, y0), y1)
                    v_splits[vi].add(cy)
                    net_anchors.add((x, cy))

    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
    for hi, (_, _, y) in enumerate(merged_h):
        xs = sorted(h_splits[hi])
        for xa, xb in zip(xs, xs[1:]):
            if xa != xb:
                a, b = (xa, y), (xb, y)
                adj[a].add(b)
                adj[b].add(a)
    for vi, (x, _, _) in enumerate(merged_v):
        ys = sorted(v_splits[vi])
        for ya, yb in zip(ys, ys[1:]):
            if ya != yb:
                a, b = (x, ya), (x, yb)
                adj[a].add(b)
                adj[b].add(a)

    return adj, net_anchors


def _reconstruct_maximal_wires(
    adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
    net_name: str,
    surviving_nodes: Optional[Set[Tuple[int, int]]] = None,
) -> List[Tuple[int, int, int, int, str]]:
    """Collapse planar orthogonal adjacency edges back into maximal collinear wire segments."""
    h_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    v_edges: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    nodes = surviving_nodes if surviving_nodes is not None else adj.keys()
    for u in nodes:
        for v in adj.get(u, ()):
            if (surviving_nodes is None or v in surviving_nodes) and u < v:
                if u[1] == v[1]:
                    h_edges[u[1]].append((u[0], v[0]))
                elif u[0] == v[0]:
                    v_edges[u[0]].append((u[1], v[1]))

    out: List[Tuple[int, int, int, int, str]] = []
    for y, ivals in sorted(h_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((c0, y, c1, y, net_name))
    for x, ivals in sorted(v_edges.items()):
        for c0, c1 in _merge_1d_intervals(ivals):
            out.append((x, c0, x, c1, net_name))
    return out


class _GridWireIndex:
    """
    O(1) spatial index for grid-aligned orthogonal wires, enforcing zero cross-net
    shorts, zero IC-interior crossings, and zero 2-pin component body crossings.
    Supports incremental edge addition/removal (`index_existing`, `unindex`) and
    pin movement (`add_pin`, `remove_pin`) so post-projection straighteners and
    seam-jog smoothers share one unified index with zero O(W) full rebuilds.
    """

    def __init__(
        self,
        *,
        pins_by_y: Optional[Dict[int, List[Tuple[int, str]]]] = None,
        pins_by_x: Optional[Dict[int, List[Tuple[int, str]]]] = None,
        ic_world_boxes: Sequence[Tuple[Any, ...]] = (),
        h_bodies_by_y: Optional[Dict[int, List[Tuple[int, int]]]] = None,
        v_bodies_by_x: Optional[Dict[int, List[Tuple[int, int]]]] = None,
        track_accepted: bool = True,
    ) -> None:
        self.pins_by_y: Dict[int, List[Tuple[int, str]]] = (
            pins_by_y if pins_by_y is not None else defaultdict(list)
        )
        self.pins_by_x: Dict[int, List[Tuple[int, str]]] = (
            pins_by_x if pins_by_x is not None else defaultdict(list)
        )
        self.ic_world_boxes = ic_world_boxes
        self.h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = (
            h_bodies_by_y if h_bodies_by_y is not None else defaultdict(list)
        )
        self.v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = (
            v_bodies_by_x if v_bodies_by_x is not None else defaultdict(list)
        )
        self._track_accepted = track_accepted

        self.h_wires_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.v_wires_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
        self.h_endpoints_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.v_endpoints_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        self.accepted_wires: List[Tuple[int, int, int, int, str]] = []
        self.wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        self.seen_wire_keys: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    @staticmethod
    def _remove_one(bucket: List[Any], item: Any) -> None:
        try:
            bucket.remove(item)
        except ValueError:
            pass

    def add_pin(self, pt: Tuple[int, int], net_name: str) -> None:
        """Register one pin/label point incrementally."""
        px, py = int(pt[0]), int(pt[1])
        self.pins_by_y[py].append((px, net_name))
        self.pins_by_x[px].append((py, net_name))

    def remove_pin(self, pt: Tuple[int, int], net_name: str) -> None:
        """Remove one pin/label point incrementally."""
        px, py = int(pt[0]), int(pt[1])
        by_y = self.pins_by_y.get(py)
        if by_y is not None:
            self._remove_one(by_y, (px, net_name))
        by_x = self.pins_by_x.get(px)
        if by_x is not None:
            self._remove_one(by_x, (py, net_name))

    def conflicts(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        net_name: str,
        *,
        allowed_nets: Optional[Set[str]] = None,
        allow_end: Optional[Tuple[int, int]] = None,
    ) -> bool:
        if x1 == x2 and y1 == y2:
            return True
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return True
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            for yy in (y1 - 2, y1 - 1, y1, y1 + 1, y1 + 2):
                for px, pnet in self.pins_by_y.get(yy, ()):
                    if (pnet != net_name if allowed_nets is None else pnet not in allowed_nets) and lo - 2 <= px <= hi + 2:
                        if allow_end is not None and (px, yy) == allow_end:
                            continue
                        return True
                for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and min(hi, fx_hi) + 2 >= max(lo, fx_lo):
                        if (
                            allow_end is not None
                            and yy == allow_end[1]
                            and ((fx_hi == lo == allow_end[0]) or (fx_lo == hi == allow_end[0]))
                        ):
                            continue
                        return True
                for fx, fnet in self.v_endpoints_by_y.get(yy, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and lo - 2 <= fx <= hi + 2:
                        if allow_end is not None and (fx, yy) == allow_end:
                            continue
                        return True
            # Strictly forbid collinear intrusion across any 2-pin component body span (blo, bhi)
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_x in (lo, hi):
                if allow_end is not None and (end_x, y1) == allow_end:
                    continue
                for xx in (end_x - 2, end_x - 1, end_x, end_x + 1, end_x + 2):
                    for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                        if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and fy_lo - 2 <= y1 <= fy_hi + 2:
                            return True
            return False
        if x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            for xx in (x1 - 2, x1 - 1, x1, x1 + 1, x1 + 2):
                for py, pnet in self.pins_by_x.get(xx, ()):
                    if (pnet != net_name if allowed_nets is None else pnet not in allowed_nets) and lo - 2 <= py <= hi + 2:
                        if allow_end is not None and (xx, py) == allow_end:
                            continue
                        return True
                for fy_lo, fy_hi, fnet in self.v_wires_by_x.get(xx, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and min(hi, fy_hi) + 2 >= max(lo, fy_lo):
                        if (
                            allow_end is not None
                            and xx == allow_end[0]
                            and ((fy_hi == lo == allow_end[1]) or (fy_lo == hi == allow_end[1]))
                        ):
                            continue
                        return True
                for fy, fnet in self.h_endpoints_by_x.get(xx, ()):
                    if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and lo - 2 <= fy <= hi + 2:
                        if allow_end is not None and (xx, fy) == allow_end:
                            continue
                        return True
            for blo, bhi in self.v_bodies_by_x.get(x1, ()):
                if lo < bhi and hi > blo:
                    return True
            for end_y in (lo, hi):
                if allow_end is not None and (x1, end_y) == allow_end:
                    continue
                for yy in (end_y - 2, end_y - 1, end_y, end_y + 1, end_y + 2):
                    for fx_lo, fx_hi, fnet in self.h_wires_by_y.get(yy, ()):
                        if (fnet != net_name if allowed_nets is None else fnet not in allowed_nets) and fx_lo - 2 <= x1 <= fx_hi + 2:
                            return True
            return False
        return True

    def index_existing(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Register an existing orthogonal wire segment unconditionally into the spatial index."""
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return
        key = (a, b) if a <= b else (b, a)
        self.seen_wire_keys.add(key)
        if self._track_accepted:
            self.accepted_wires.append((a[0], a[1], b[0], b[1], net_name))
            self.wires_by_net[net_name].append((a[0], a[1], b[0], b[1]))
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            self.h_wires_by_y[a[1]].append((lo, hi, net_name))
            self.h_endpoints_by_x[lo].append((a[1], net_name))
            self.h_endpoints_by_x[hi].append((a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            self.v_wires_by_x[a[0]].append((lo, hi, net_name))
            self.v_endpoints_by_y[lo].append((a[0], net_name))
            self.v_endpoints_by_y[hi].append((a[0], net_name))

    def unindex(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> None:
        """Remove one orthogonal wire segment from the spatial index in O(1) bucket time."""
        a, b = (int(x1), int(y1)), (int(x2), int(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return
        key = (a, b) if a <= b else (b, a)
        self.seen_wire_keys.discard(key)
        if a[1] == b[1]:
            lo, hi = (a[0], b[0]) if a[0] <= b[0] else (b[0], a[0])
            by_y = self.h_wires_by_y.get(a[1])
            if by_y is not None:
                self._remove_one(by_y, (lo, hi, net_name))
            ep_lo = self.h_endpoints_by_x.get(lo)
            if ep_lo is not None:
                self._remove_one(ep_lo, (a[1], net_name))
            ep_hi = self.h_endpoints_by_x.get(hi)
            if ep_hi is not None:
                self._remove_one(ep_hi, (a[1], net_name))
        else:
            lo, hi = (a[1], b[1]) if a[1] <= b[1] else (b[1], a[1])
            by_x = self.v_wires_by_x.get(a[0])
            if by_x is not None:
                self._remove_one(by_x, (lo, hi, net_name))
            ep_lo = self.v_endpoints_by_y.get(lo)
            if ep_lo is not None:
                self._remove_one(ep_lo, (a[0], net_name))
            ep_hi = self.v_endpoints_by_y.get(hi)
            if ep_hi is not None:
                self._remove_one(ep_hi, (a[0], net_name))

    def try_add(self, x1: int, y1: int, x2: int, y2: int, net_name: str) -> bool:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            return False
        key = (a, b) if a <= b else (b, a)
        if key in self.seen_wire_keys:
            return False
        if self.conflicts(a[0], a[1], b[0], b[1], net_name):
            return False
        self.index_existing(a[0], a[1], b[0], b[1], net_name)
        return True

    def point_has_foreign(self, pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in self.h_wires_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in self.v_wires_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    def point_on_wire(self, pt: Tuple[int, int], net_name: Optional[str] = None) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, wnet in self.h_wires_by_y.get(yy, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, wnet in self.v_wires_by_x.get(xx, ()):
                if (net_name is None or wnet == net_name) and lo - 2 <= py <= hi + 2:
                    return True
        return False


# ---------------------------------------------------------------------------
# Junction Overshoot Stub Trimmer & Clean Same-Net Junction Emitter
# ---------------------------------------------------------------------------

class _NetStubTrimmer:
    """Priority-ordered dead-end pruning on one net's planar wire graph."""

    def __init__(
        self,
        net_name: str,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_protected: Set[Tuple[int, int]],
        touches_foreign: Callable[[Tuple[int, int], str], bool],
        is_body_intrusion: Callable[[Tuple[int, int], Tuple[int, int]], bool],
        pin_set: Set[Tuple[int, int]],
        max_overshoot_len: int,
        max_whisker_len: int,
        max_crossbar_arm_len: int,
        max_pin_overshoot_len: int,
    ) -> None:
        self.net_name = net_name
        self.adj = adj
        self.net_protected = net_protected
        self.touches_foreign = touches_foreign
        self.is_body_intrusion = is_body_intrusion
        self.pin_set = pin_set
        self.max_overshoot_len = max_overshoot_len
        self.max_whisker_len = max_whisker_len
        self.max_crossbar_arm_len = max_crossbar_arm_len
        self.max_pin_overshoot_len = max_pin_overshoot_len
        # Axes ("H"/"V") that had a collinear overshoot trimmed at each vertex
        self.trimmed_axes: Dict[Tuple[int, int], Set[str]] = defaultdict(set)

    def maybe_contract(self, node: Tuple[int, int]) -> None:
        """Merge an unprotected collinear degree-2 vertex into a single edge."""
        adj = self.adj
        if node in self.net_protected or len(adj.get(node, ())) != 2:
            return
        a, b = tuple(adj[node])
        if (a[0] == node[0] == b[0]) or (a[1] == node[1] == b[1]):
            adj[a].discard(node)
            adj[b].discard(node)
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
            del adj[node]
            self.trimmed_axes.pop(node, None)

    def walk_unprotected_chain(
        self, prev_pt: Tuple[int, int], cur_pt: Tuple[int, int], init_len: int
    ) -> Tuple[Tuple[int, int], Tuple[int, int], int]:
        """Walk through unprotected degree-2 vertices while total length <= max_overshoot_len."""
        adj = self.adj
        total = init_len
        while cur_pt not in self.net_protected and len(adj.get(cur_pt, ())) == 2 and total <= self.max_overshoot_len:
            n_a, n_b = tuple(adj[cur_pt])
            nxt_pt = n_b if n_a == prev_pt else n_a
            total += abs(nxt_pt[0] - cur_pt[0]) + abs(nxt_pt[1] - cur_pt[1])
            prev_pt, cur_pt = cur_pt, nxt_pt
        return prev_pt, cur_pt, total

    def classify_leaf(
        self,
        u: Tuple[int, int],
    ) -> Optional[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]]:
        """
        Heap item (length, category, leaf, anchor, category) if leaf `u` is a trimmable stub:
        0 body intrusion, 1 collinear overshoot past a junction, 2 crossbar hat arm,
        3 short whisker on a straight run, 4 overshoot past a pin, 5 dead-end L-hook chain.
        """
        adj = self.adj
        net_protected = self.net_protected
        max_overshoot_len = self.max_overshoot_len
        nbrs = adj.get(u)
        if not nbrs or len(nbrs) != 1 or u in net_protected:
            return None
        v = next(iter(nbrs))
        vnbrs = adj.get(v)
        if not vnbrs or len(vnbrs) < 2:
            return None
        seg_len = abs(u[0] - v[0]) + abs(u[1] - v[1])
        if seg_len <= 0:
            return None

        axis = "H" if u[1] == v[1] else "V"
        dx, dy = u[0] - v[0], u[1] - v[1]
        has_opposite = any((o[0] - v[0]) * dx + (o[1] - v[1]) * dy < 0 for o in vnbrs if o != u)

        if not self.touches_foreign(v, self.net_name):
            if seg_len <= max_overshoot_len and self.is_body_intrusion(v, u):
                return (seg_len, 0, u, v, 0)
            if len(vnbrs) >= 3 and has_opposite and seg_len <= max_overshoot_len:
                return (seg_len, 1, u, v, 1)
            if axis in self.trimmed_axes.get(v, ()) and (not has_opposite) and seg_len <= self.max_crossbar_arm_len:
                return (seg_len, 2, u, v, 2)
            if len(vnbrs) >= 3 and (not has_opposite) and seg_len <= self.max_whisker_len:
                others = [o for o in vnbrs if o != u]
                if any(
                    (a[0] == v[0] == b[0] and (a[1] - v[1]) * (b[1] - v[1]) < 0)
                    or (a[1] == v[1] == b[1] and (a[0] - v[0]) * (b[0] - v[0]) < 0)
                    for i_o, a in enumerate(others)
                    for b in others[i_o + 1 :]
                ):
                    return (seg_len, 3, u, v, 3)
            if v in self.pin_set and len(vnbrs) == 2 and has_opposite and seg_len <= self.max_pin_overshoot_len:
                return (seg_len, 4, u, v, 4)

        if len(vnbrs) == 2 and v not in net_protected and seg_len < max_overshoot_len:
            prev_pt, cur_pt, total_len = self.walk_unprotected_chain(u, v, seg_len)
            if total_len <= max_overshoot_len:
                bnbrs = adj.get(cur_pt, ())
                if len(bnbrs) >= 3 and not self.touches_foreign(cur_pt, self.net_name):
                    bdx, bdy = prev_pt[0] - cur_pt[0], prev_pt[1] - cur_pt[1]
                    if any((o[0] - cur_pt[0]) * bdx + (o[1] - cur_pt[1]) * bdy < 0 for o in bnbrs if o != prev_pt):
                        return (total_len, 5, u, cur_pt, 5)
        return None

    def collect_reachable_leaves(self, start: Tuple[int, int]) -> List[Tuple[int, int]]:
        adj = self.adj
        if start not in adj:
            return []
        out: List[Tuple[int, int]] = [start]
        for nb in list(adj.get(start, ())):
            out.append(nb)
            if nb not in self.net_protected and len(adj.get(nb, ())) == 2:
                _, end_pt, _ = self.walk_unprotected_chain(start, nb, abs(nb[0] - start[0]) + abs(nb[1] - start[1]))
                if end_pt in adj and len(adj[end_pt]) == 1:
                    out.append(end_pt)
        return out

    def _remove_stub(self, u: Tuple[int, int], v: Tuple[int, int], cat: int) -> None:
        adj = self.adj
        trimmed_axes = self.trimmed_axes
        if cat == 5:
            # Prune the entire unprotected dead-end L-hook chain from u back to branch v
            prev_pt = u
            cur_pt = next(iter(adj[u]))
            del adj[u]
            trimmed_axes.pop(u, None)
            while cur_pt != v:
                n_a, n_b = tuple(adj[cur_pt])
                nxt_pt = n_b if n_a == prev_pt else n_a
                del adj[cur_pt]
                trimmed_axes.pop(cur_pt, None)
                prev_pt, cur_pt = cur_pt, nxt_pt
            axis = "H" if prev_pt[1] == v[1] else "V"
            adj[v].discard(prev_pt)
            trimmed_axes[v].add(axis)
        else:
            axis = "H" if u[1] == v[1] else "V"
            adj[v].discard(u)
            del adj[u]
            trimmed_axes.pop(u, None)
            if cat == 1:
                trimmed_axes[v].add(axis)

    def prune(self) -> None:
        """Iteratively trim stubs, shortest first (deterministic), re-classifying neighbours."""
        adj = self.adj
        heap: List[Tuple[int, int, Tuple[int, int], Tuple[int, int], int]] = []
        for node in list(adj.keys()):
            item = self.classify_leaf(node)
            if item is not None:
                heapq.heappush(heap, item)

        while heap:
            item = heapq.heappop(heap)
            _, _, u, v, cat = item
            cur = self.classify_leaf(u)
            if cur != item:
                continue
            self._remove_stub(u, v, cat)

            recheck_seeds = list(adj.get(v, ()))
            recheck_seeds.append(v)
            self.maybe_contract(v)

            seen_cands: Set[Tuple[int, int]] = set()
            for seed in recheck_seeds:
                for cand in self.collect_reachable_leaves(seed):
                    if cand not in seen_cands and cand in adj:
                        seen_cands.add(cand)
                        nxt = self.classify_leaf(cand)
                        if nxt is not None:
                            heapq.heappush(heap, nxt)


def _trim_junction_overshoot_stubs(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    protected_points: Set[Tuple[int, int]],
    *,
    two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]] = (),
    pin_points: Optional[Set[Tuple[int, int]]] = None,
    max_overshoot_len: int = 64,
    max_whisker_len: int = 32,
    max_crossbar_arm_len: int = 64,
    max_pin_overshoot_len: int = 16,
) -> List[Tuple[int, int, int, int, str]]:
    """
    Deterministically trim dead-end overshoot stubs protruding past same-net
    3-wire T-junctions, 2-wire L-corners, and 2-pin component bodies without
    ever breaking electrical topology or creating cross-net shorts.

    Guarantees:
    - Every point in `protected_points` (component pins + net/ground labels)
      stays strictly covered by its net's wires (never orphaned).
    - Every true 4-wire connected junction keeps all 4 arms intact.
    - Dead-end collinear overshoots (<= `max_overshoot_len`) past intersections,
      dead-end crossbar hats, short perpendicular whiskers (<= `max_whisker_len`),
      and dead-end 2-pin body intrusions are trimmed back to the junction or pin,
      and collinear same-net edges are merged into maximal segments.
    - O(W log W) via per-net bisect spatial indexing + priority heap.
    """
    if not accepted_wires:
        return []

    # Global foreign-wire index (trimming never exposes an endpoint on a foreign-net wire)
    all_h_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    all_v_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = {}
    passthrough_diag: List[Tuple[int, int, int, int, str]] = []

    for x1, y1, x2, y2, net_name in accepted_wires:
        if x1 == x2 and y1 == y2:
            continue
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            all_h_by_y[y1].append((lo, hi, net_name))
            wires_by_net.setdefault(net_name, []).append((lo, y1, hi, y1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            all_v_by_x[x1].append((lo, hi, net_name))
            wires_by_net.setdefault(net_name, []).append((x1, lo, x1, hi))
        else:
            passthrough_diag.append((x1, y1, x2, y2, net_name))

    def _touches_foreign(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in all_h_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in all_v_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    prot_by_y: Dict[int, List[int]] = defaultdict(list)
    prot_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in protected_points:
        prot_by_y[py].append(px)
        prot_by_x[px].append(py)

    pin_set: Set[Tuple[int, int]] = set(pin_points) if pin_points is not None else set()
    body_intrusions_by_pin: Dict[Tuple[int, int], List[Tuple[str, int, int]]] = defaultdict(list)
    for (px1, py1), (px2, py2) in two_pin_bodies:
        if py1 == py2 and px1 != px2:
            lo, hi = (px1, px2) if px1 < px2 else (px2, px1)
            body_intrusions_by_pin[(px1, py1)].append(("H", lo, hi))
            body_intrusions_by_pin[(px2, py2)].append(("H", lo, hi))
        elif px1 == px2 and py1 != py2:
            lo, hi = (py1, py2) if py1 < py2 else (py2, py1)
            body_intrusions_by_pin[(px1, py1)].append(("V", lo, hi))
            body_intrusions_by_pin[(px2, py2)].append(("V", lo, hi))

    def _is_body_intrusion(v: Tuple[int, int], u: Tuple[int, int]) -> bool:
        for axis, lo, hi in body_intrusions_by_pin.get(v, ()):
            if axis == "H" and u[1] == v[1] and lo < u[0] < hi:
                return True
            if axis == "V" and u[0] == v[0] and lo < u[1] < hi:
                return True
        return False

    trimmed_output: List[Tuple[int, int, int, int, str]] = []
    for net_name, segs in wires_by_net.items():
        adj, net_protected = _planarize_net_segments(segs, prot_by_y, prot_by_x, anchor_tol=2)
        _NetStubTrimmer(
            net_name, adj, net_protected, _touches_foreign, _is_body_intrusion, pin_set,
            max_overshoot_len, max_whisker_len, max_crossbar_arm_len, max_pin_overshoot_len,
        ).prune()
        trimmed_output.extend(_reconstruct_maximal_wires(adj, net_name))

    trimmed_output.extend(passthrough_diag)
    return trimmed_output


def _project_pt_to_orth_seg(px: int, py: int, x1: int, y1: int, x2: int, y2: int) -> Tuple[int, int]:
    """Return the grid-snapped closest point on orthogonal segment (x1,y1)-(x2,y2) to (px,py)."""
    if y1 == y2:
        return (snap_to_grid(min(max(px, min(x1, x2)), max(x1, x2))), y1)
    return (x1, snap_to_grid(min(max(py, min(y1, y2)), max(y1, y2))))


def _pt_on_same_wires(pt: Tuple[int, int], segs: Sequence[Tuple[int, int, int, int]]) -> bool:
    px, py = pt
    return any(
        (y1 == y2 == py and min(x1, x2) - 2 <= px <= max(x1, x2) + 2)
        or (x1 == x2 == px and min(y1, y2) - 2 <= py <= max(y1, y2) + 2)
        for x1, y1, x2, y2 in segs
    )


class _GridPairRouter:
    """Conflict-checked same-net routing between two grid points (straight, L, dogleg, detour)."""

    def __init__(
        self,
        conflicts_fn: Callable[[int, int, int, int, str], bool],
        try_add_fn: Callable[[int, int, int, int, str], bool],
    ) -> None:
        self.conflicts_fn = conflicts_fn
        self.try_add_fn = try_add_fn

    def try_add_legs(self, legs: Sequence[Tuple[int, int, int, int]], tnet: str, min_legs: int = 1) -> bool:
        nz = [lg for lg in legs if (lg[0], lg[1]) != (lg[2], lg[3])]
        if len(nz) < min_legs or any(self.conflicts_fn(*lg, tnet) for lg in nz):
            return False
        added = False
        for lg in nz:
            added = self.try_add_fn(*lg, tnet) or added
        return added or len(nz) >= 2

    def route(
        self,
        ax: int,
        ay: int,
        bx: int,
        by: int,
        tnet: str,
        *,
        pside: Optional[str] = None,
        is_ic_pin: bool = False,
        allow_detour: bool = True,
    ) -> bool:
        conflicts_fn = self.conflicts_fn
        try_add_fn = self.try_add_fn
        if (ax, ay) == (bx, by):
            return True
        # 1. Straight segment (+ +-16u/+-32u U-detour around a blocking pin/body)
        if ax == bx or ay == by:
            if try_add_fn(ax, ay, bx, by, tnet):
                return True
            if allow_detour and abs(ax - bx) + abs(ay - by) <= 80:
                for off in (16, -16, 32, -32):
                    legs = (
                        [(ax, ay, ax, ay + off), (ax, ay + off, bx, ay + off), (bx, ay + off, bx, by)]
                        if ay == by
                        else [(ax, ay, ax + off, ay), (ax + off, ay, ax + off, by), (ax + off, by, bx, by)]
                    )
                    if self.try_add_legs(legs, tnet):
                        return True
            return False

        # 2. Both 2-segment L-bends (outward-first for side pins)
        elbows = ((ax, by), (bx, ay)) if pside in ("T", "B") else ((bx, ay), (ax, by))
        for ex, ey in elbows:
            if (not conflicts_fn(ax, ay, ex, ey, tnet)) and (not conflicts_fn(ex, ey, bx, by, tnet)):
                try_add_fn(ax, ay, ex, ey, tnet)
                try_add_fn(ex, ey, bx, by, tnet)
                return True

        # 3. 3-segment outward step-out dogleg, then mid-point Z detours
        if pside in ("T", "B", "L", "R") and (is_ic_pin or allow_detour):
            for step in (16, 32):
                p1, p2 = {
                    "T": ((ax, ay - step), (bx, ay - step)),
                    "B": ((ax, ay + step), (bx, ay + step)),
                    "L": ((ax - step, ay), (ax - step, by)),
                    "R": ((ax + step, ay), (ax + step, by)),
                }[pside]
                if self.try_add_legs([(ax, ay, p1[0], p1[1]), (p1[0], p1[1], p2[0], p2[1]), (p2[0], p2[1], bx, by)], tnet):
                    return True
        if allow_detour and abs(ax - bx) + abs(ay - by) <= 80:
            mid_x, mid_y = snap_to_grid(0.5 * (ax + bx)), snap_to_grid(0.5 * (ay + by))
            for legs in (
                [(ax, ay, mid_x, ay), (mid_x, ay, mid_x, by), (mid_x, by, bx, by)],
                [(ax, ay, ax, mid_y), (ax, mid_y, bx, mid_y), (bx, mid_y, bx, by)],
            ):
                if self.try_add_legs(legs, tnet, min_legs=2):
                    return True
        return False


def _route_pins_to_net_wires(
    router: _GridPairRouter,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    pin_coord_to_side: Dict[Tuple[int, int], str],
    custom_connected_pin_coords: Dict[Tuple[int, int], str],
    outward_set: Set[Tuple[int, int]],
) -> None:
    """Pass 1: route each off-wire pin to one of its 6 best same-net wire targets."""
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = wires_by_net.get(tnet)
        if not same_wires:
            continue
        for px, py in pcoords:
            if _pt_on_same_wires((px, py), same_wires):
                continue
            pside = pin_coord_to_side.get((px, py))
            is_ic_pin = (px, py) in custom_connected_pin_coords
            is_outward_pin = is_ic_pin or ((px, py) in outward_set)
            max_search_d = 208.0 if is_ic_pin else (144.0 if is_outward_pin else 112.0)
            cands: List[Tuple[float, int, int]] = []
            for x1, y1, x2, y2 in same_wires:
                tx, ty = _project_pt_to_orth_seg(px, py, x1, y1, x2, y2)
                d = math.hypot(px - tx, py - ty)
                if d >= max_search_d:
                    continue
                score = d
                if is_outward_pin and pside:
                    outward = (
                        (pside == "T" and ty <= py)
                        or (pside == "B" and ty >= py)
                        or (pside == "L" and tx <= px)
                        or (pside == "R" and tx >= px)
                    )
                    if not outward:
                        score += 48.0 if is_ic_pin else 24.0
                    if (pside in ("T", "B") and tx == px) or (pside in ("L", "R") and ty == py):
                        score -= 8.0
                cands.append((score, tx, ty))
            cands.sort(key=lambda it: it[0])
            tried_targets: Set[Tuple[int, int]] = set()
            for _, tx, ty in cands:
                if (tx, ty) in tried_targets:
                    continue
                tried_targets.add((tx, ty))
                if router.route(px, py, tx, ty, tnet, pside=pside, is_ic_pin=is_ic_pin, allow_detour=True):
                    break
                if len(tried_targets) >= 6:
                    break


def _net_wire_clusters(
    same_wires: Sequence[Tuple[int, int, int, int]],
    pin_list: Sequence[Tuple[int, int]],
) -> Tuple[UnionFind[int], Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int, int, int]]], Dict[int, bool]]:
    """
    Connected clusters of one net's wires and pins (wire i -> node i, pin j -> node n_w + j).
    Returns (union-find, cluster points, cluster segments, cluster has-pin).
    """
    n_w, n_p = len(same_wires), len(pin_list)
    uf: UnionFind[int] = UnionFind(prefer_min=True)
    for k in range(n_w + n_p):
        uf.add(k)

    h_list: List[Tuple[int, int, int, int]] = []
    v_by_x_c: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    h_by_y_c: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
    for idx, (x1, y1, x2, y2) in enumerate(same_wires):
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            h_list.append((lo, hi, y1, idx))
            h_by_y_c[y1].append((lo, hi, idx))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            v_by_x_c[x1].append((lo, hi, idx))

    for axis_map in (h_by_y_c, v_by_x_c):
        for ivals in axis_map.values():
            if len(ivals) < 2:
                continue
            ivals.sort()
            prev_hi, prev_idx = ivals[0][1], ivals[0][2]
            for lo, hi, idx in ivals[1:]:
                if lo <= prev_hi + 2:
                    uf.union(prev_idx, idx)
                if hi > prev_hi:
                    prev_hi, prev_idx = hi, idx

    sorted_vx_c = sorted(v_by_x_c.keys())
    for hx0, hx1, hy, hidx in h_list:
        for vx in sorted_vx_c[bisect_left(sorted_vx_c, hx0 - 2) : bisect_right(sorted_vx_c, hx1 + 2)]:
            for vy0, vy1, vidx in v_by_x_c[vx]:
                if vy0 - 2 <= hy <= vy1 + 2:
                    uf.union(hidx, vidx)

    for p_i, (px, py) in enumerate(pin_list):
        p_node = n_w + p_i
        for lo, hi, hidx in h_by_y_c.get(py, ()):
            if lo - 2 <= px <= hi + 2:
                uf.union(p_node, hidx)
        for lo, hi, vidx in v_by_x_c.get(px, ()):
            if lo - 2 <= py <= hi + 2:
                uf.union(p_node, vidx)

    cluster_pts: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    cluster_segs: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    cluster_has_pin: Dict[int, bool] = defaultdict(bool)
    for idx, seg in enumerate(same_wires):
        r = uf.find(idx)
        cluster_segs[r].append(seg)
        cluster_pts[r].extend(((seg[0], seg[1]), (seg[2], seg[3])))
    for p_i, pt in enumerate(pin_list):
        r = uf.find(n_w + p_i)
        cluster_pts[r].append(pt)
        cluster_has_pin[r] = True
    return uf, cluster_pts, cluster_segs, cluster_has_pin


def _cluster_bridge_candidates(
    roots: Sequence[int],
    cluster_pts: Dict[int, List[Tuple[int, int]]],
    cluster_segs: Dict[int, List[Tuple[int, int, int, int]]],
    cluster_has_pin: Dict[int, bool],
) -> List[Tuple[int, int, int, Tuple[int, int], Tuple[int, int]]]:
    """Shortest Manhattan bridge (point-point or point-segment) per cluster pair, sorted by length."""
    bridge_cands: List[Tuple[int, int, int, Tuple[int, int], Tuple[int, int]]] = []
    for i, ra in enumerate(roots):
        pts_a, segs_a = cluster_pts[ra], cluster_segs.get(ra, ())
        for rb in roots[i + 1 :]:
            pts_b, segs_b = cluster_pts[rb], cluster_segs.get(rb, ())
            max_d = 128 if (cluster_has_pin[ra] and cluster_has_pin[rb]) else 96
            best_pair: Optional[Tuple[int, Tuple[int, int], Tuple[int, int]]] = None
            for pa in pts_a:
                for pb in pts_b:
                    md = abs(pa[0] - pb[0]) + abs(pa[1] - pb[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, pa, pb)
                for seg in segs_b[:24]:
                    tp = _project_pt_to_orth_seg(pa[0], pa[1], *seg)
                    md = abs(pa[0] - tp[0]) + abs(pa[1] - tp[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, pa, tp)
            for pb in pts_b:
                for seg in segs_a[:24]:
                    tp = _project_pt_to_orth_seg(pb[0], pb[1], *seg)
                    md = abs(pb[0] - tp[0]) + abs(pb[1] - tp[1])
                    if md <= max_d and (best_pair is None or md < best_pair[0]):
                        best_pair = (md, tp, pb)
            if best_pair is not None:
                bridge_cands.append((best_pair[0], ra, rb, best_pair[1], best_pair[2]))
    bridge_cands.sort(key=lambda it: it[0])
    return bridge_cands


def _close_net_cluster_gaps(
    router: _GridPairRouter,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
) -> None:
    """
    Pass 2: heal 16..128u grid quantization splits between same-net clusters; nets with
    no wires get direct short (<= 96u) pin-to-pin bridges.
    """
    for tnet, pcoords in tnet_to_pin_coords.items():
        same_wires = wires_by_net.get(tnet, [])
        pin_list = list(dict.fromkeys(pcoords))
        n_w, n_p = len(same_wires), len(pin_list)
        if n_w == 0 and n_p < 2:
            continue
        if n_w == 0 and 2 <= n_p <= 6:
            for i in range(n_p):
                for j in range(i + 1, n_p):
                    ax, ay = pin_list[i]
                    bx, by = pin_list[j]
                    if abs(ax - bx) + abs(ay - by) <= 96:
                        router.route(ax, ay, bx, by, tnet, allow_detour=True)
            continue

        uf, cluster_pts, cluster_segs, cluster_has_pin = _net_wire_clusters(same_wires, pin_list)
        roots = list(cluster_pts.keys())
        if len(roots) < 2:
            continue
        # Cap per-cluster candidate points (pins first, then a stride sample)
        for r in roots:
            pts_u = list(dict.fromkeys(cluster_pts[r]))
            if len(pts_u) > 28:
                p_in = [pt for i_p, pt in enumerate(pin_list) if uf.find(n_w + i_p) == r]
                pts_u = list(dict.fromkeys(p_in + pts_u[:: max(1, len(pts_u) // 24)]))[:32]
            cluster_pts[r] = pts_u

        bridge_cands = _cluster_bridge_candidates(roots, cluster_pts, cluster_segs, cluster_has_pin)
        c_uf: UnionFind[int] = UnionFind(prefer_min=True)
        for r in roots:
            c_uf.add(r)
        merges_done = 0
        max_merges = min(len(roots) - 1, 14)
        for md, ra, rb, pa, pb in bridge_cands:
            if merges_done >= max_merges:
                break
            if c_uf.find(ra) == c_uf.find(rb):
                continue
            if router.route(pa[0], pa[1], pb[0], pb[1], tnet, allow_detour=(md <= 80)):
                c_uf.union(ra, rb)
                merges_done += 1


def _reconnect_projected_net_wires(
    *,
    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    pin_coord_to_side: Dict[Tuple[int, int], str],
    custom_connected_pin_coords: Dict[Tuple[int, int], str],
    conflicts_fn: Callable[[int, int, int, int, str], bool],
    try_add_fn: Callable[[int, int, int, int, str], bool],
    outward_pin_coords: Optional[Set[Tuple[int, int]]] = None,
) -> None:
    """
    Layout-following grid-space reconnection pass (runs BEFORE dead-end pruning):
      1. Multi-candidate pin-to-wire routing (straight, 2-seg L-bend, 3-seg outward/detour
         dogleg across the top-6 nearest same-net wire targets) for shifted grid pins.
      2. Same-net grid cluster gap closing (heals 16..128u quantization breaks via conflict-free
         straight bridges, L-bends, or +-16u/+-32u detours).
      3. Direct short same-net pin-to-pin bridge (<=96u) when a traced net has no projected wires.
    """
    router = _GridPairRouter(conflicts_fn, try_add_fn)
    _route_pins_to_net_wires(
        router, wires_by_net, tnet_to_pin_coords, pin_coord_to_side, custom_connected_pin_coords,
        outward_pin_coords or set(),
    )
    _close_net_cluster_gaps(router, wires_by_net, tnet_to_pin_coords)


def enforce_strictly_connected_wires(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    *,
    comp_pin_points: Set[Tuple[int, int]],
    labels: Sequence[NetLabelModel],
    require_component_anchor: bool = True,
    extra_anchors: Optional[Set[Tuple[int, int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """
    Enforce the strict zero-dangling / component-anchored schematic wire invariant in
    O(W log W) time via exact per-net planarization:

      1. Iterative unbounded degree-1 dead-end peeling: removes EVERY wire tip of planar
         degree 1 that is NOT anchored on a component pin or external/rail/ground label.
         (No dangling lines or dead branches of ANY length can survive.)
      2. Component-anchored connected-component survival: every surviving wire tree MUST
         contain at least 1 component pin (`require_component_anchor=True`) AND connect at
         least 2 distinct anchor points (e.g. >=2 component pins, or >=1 component pin and
         >=1 external edge connection / GND / power rail flag). Eliminates 100% of 0-pin
         floating wire fragments, stray boxes/rectangles, and 1-pin dead self-loops!
      3. Maximal collinear interval re-merging for crisp schematic wire segments.
      4. Orphan label cleanup: drops any floating NetLabelModel that lies on neither a
         component pin nor any surviving connected wire.
    """
    if not accepted_wires:
        if require_component_anchor and comp_pin_points:
            kept_lbls = [l for l in labels if (int(l.x), int(l.y)) in comp_pin_points]
            return [], kept_lbls
        return [], list(labels)

    label_points: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    extra_set: Set[Tuple[int, int]] = set(extra_anchors) if extra_anchors else set()
    all_anchors: Set[Tuple[int, int]] = set(comp_pin_points) | label_points | extra_set

    wires_by_net: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for x1, y1, x2, y2, net_name in accepted_wires:
        if x1 == x2 and y1 == y2:
            continue
        if y1 == y2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            wires_by_net.setdefault(net_name, []).append((lo, y1, hi, y1))
        elif x1 == x2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            wires_by_net.setdefault(net_name, []).append((x1, lo, x1, hi))

    anc_by_y: Dict[int, List[int]] = defaultdict(list)
    anc_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in all_anchors:
        anc_by_y[py].append(px)
        anc_by_x[px].append(py)

    clean_output: List[Tuple[int, int, int, int, str]] = []

    for net_name, segs in wires_by_net.items():
        adj, _ = _planarize_net_segments(segs, anc_by_y, anc_by_x, anchor_tol=0)

        # 3. Phase 1: Unbounded iterative degree-1 dead-end peeling of ALL unanchored tips
        peel_q: deque[Tuple[int, int]] = deque(
            pt for pt, nbrs in adj.items() if len(nbrs) == 1 and pt not in all_anchors
        )
        while peel_q:
            u = peel_q.popleft()
            nbrs = adj.get(u)
            if not nbrs or len(nbrs) != 1 or u in all_anchors:
                continue
            v = next(iter(nbrs))
            adj[v].discard(u)
            del adj[u]
            if not adj[v]:
                del adj[v]
            elif len(adj[v]) == 1 and v not in all_anchors:
                peel_q.append(v)

        if not adj:
            continue

        # 4. Phase 2: Component-anchored connected-component survival filter
        visited: Set[Tuple[int, int]] = set()
        surviving_nodes: Set[Tuple[int, int]] = set()
        for start in list(adj.keys()):
            if start in visited or not adj.get(start):
                continue
            cc: List[Tuple[int, int]] = []
            bfs_q: deque[Tuple[int, int]] = deque([start])
            visited.add(start)
            while bfs_q:
                cur = bfs_q.popleft()
                cc.append(cur)
                for nb in adj.get(cur, ()):
                    if nb not in visited:
                        visited.add(nb)
                        bfs_q.append(nb)

            cc_comp_pins = [p for p in cc if p in comp_pin_points]
            cc_anchors = [p for p in cc if p in all_anchors]
            if require_component_anchor:
                ok_cc = len(cc_comp_pins) >= 1 and len(cc_anchors) >= 2
                if not ok_cc and extra_set:
                    cc_extra = [p for p in cc if p in extra_set]
                    if len(cc_extra) >= 2:
                        xs_cc = [p[0] for p in cc_extra]
                        ys_cc = [p[1] for p in cc_extra]
                        if (max(xs_cc) - min(xs_cc) >= 64) or (max(ys_cc) - min(ys_cc) >= 64):
                            ok_cc = True
                if not ok_cc:
                    continue
            else:
                if len(cc_anchors) < 2:
                    continue
            surviving_nodes.update(cc)

        if not surviving_nodes:
            continue

        # 5. Phase 3: Reconstruct maximal clean orthogonal wires from surviving nodes
        clean_output.extend(_reconstruct_maximal_wires(adj, net_name, surviving_nodes))

    # 6. Phase 4: Prune orphan NetLabelModels sitting on neither any component pin nor any surviving wire
    out_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    out_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, _ in clean_output:
        if y1 == y2:
            out_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            out_v_by_x[x1].append((min(y1, y2), max(y1, y2)))

    def _on_surviving_wire(pt: Tuple[int, int]) -> bool:
        px, py = pt
        for lo, hi in out_h_by_y.get(py, ()):
            if lo - 2 <= px <= hi + 2:
                return True
        for lo, hi in out_v_by_x.get(px, ()):
            if lo - 2 <= py <= hi + 2:
                return True
        return False

    kept_labels: List[NetLabelModel] = []
    for lbl in labels:
        lpt = (int(lbl.x), int(lbl.y))
        if lpt in comp_pin_points or _on_surviving_wire(lpt):
            kept_labels.append(lbl)
        elif not require_component_anchor:
            kept_labels.append(lbl)

    return clean_output, kept_labels


def _emit_clean_same_net_junctions(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    pin_coord_to_tnet: Dict[Tuple[int, int], str],
) -> List[JunctionModel]:
    """
    Emit `JunctionModel` dots ONLY at true same-net degree >= 3 intersections
    (3-wire T-junctions and 4-wire connected crosses), NEVER at smooth 2-wire
    L-corners and NEVER touching foreign wires or pins. Runs in O(W log W).
    """
    all_h_by_y: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    all_v_by_x: Dict[int, List[Tuple[int, int, str]]] = defaultdict(list)
    h_by_net: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)
    v_by_net: Dict[str, Dict[int, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))

    for x1, y1, x2, y2, net_name in accepted_wires:
        if y1 == y2 and x1 != x2:
            lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
            all_h_by_y[y1].append((lo, hi, net_name))
            h_by_net[net_name].append((lo, hi, y1))
        elif x1 == x2 and y1 != y2:
            lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
            all_v_by_x[x1].append((lo, hi, net_name))
            v_by_net[net_name][x1].append((lo, hi))

    def _point_has_foreign_wire(pt: Tuple[int, int], net_name: str) -> bool:
        px, py = pt
        for yy in (py - 2, py - 1, py, py + 1, py + 2):
            for lo, hi, fnet in all_h_by_y.get(yy, ()):
                if fnet != net_name and lo - 2 <= px <= hi + 2:
                    return True
        for xx in (px - 2, px - 1, px, px + 1, px + 2):
            for lo, hi, fnet in all_v_by_x.get(xx, ()):
                if fnet != net_name and lo - 2 <= py <= hi + 2:
                    return True
        return False

    sch_junctions: List[JunctionModel] = []
    seen_junc_pts: Set[Tuple[int, int]] = set()
    for net_name, net_h in h_by_net.items():
        net_v_map = v_by_net.get(net_name)
        if not net_v_map:
            continue
        sorted_vx = sorted(net_v_map.keys())
        for hx0, hx1, hy in net_h:
            lo_idx = bisect_left(sorted_vx, hx0)
            hi_idx = bisect_right(sorted_vx, hx1)
            for vx in sorted_vx[lo_idx:hi_idx]:
                for vy0, vy1 in net_v_map[vx]:
                    if vy0 <= hy <= vy1:
                        h_int = hx0 < vx < hx1
                        v_int = vy0 < hy < vy1
                        if not (h_int or v_int):
                            continue
                        pt = (vx, hy)
                        if pt in seen_junc_pts:
                            continue
                        if pin_coord_to_tnet.get(pt, net_name) != net_name:
                            continue
                        if not _point_has_foreign_wire(pt, net_name):
                            seen_junc_pts.add(pt)
                            sch_junctions.append(JunctionModel(x=vx, y=hy))
    return sch_junctions



def _fast_indexed_point_to_net(
    components: List[ComponentModel],
    wires: List[WireModel],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel],
) -> Dict[Tuple[int, int], str]:
    """Spatially-indexed O(W + P) point-to-net map delegating cleanly to `backend.netlist.extract_point_to_net`."""
    return extract_point_to_net(components, wires, junctions, labels, include_nc_pins=False)


def _resolve_grid_pin_collisions(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> None:
    """
    Nudge discrete components minimally on the 16-unit grid if two distinct-net pins
    landed on the exact same `(x, y)` coordinate (keeping custom multi-pin ICs anchored).
    """
    occupied_pin_net: Dict[Tuple[int, int], str] = {}
    collision_order = sorted(
        components,
        key=lambda c: (0 if (c.custom_pins or (c.annotations or {}).get("magnetic_group_id")) else 1),
    )
    for comp in collision_order:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)

        def _collides(dx_off: int, dy_off: int) -> bool:
            for wp in wpins:
                pt = (int(wp["x"]) + dx_off, int(wp["y"]) + dy_off)
                my_net = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                if pt in occupied_pin_net and occupied_pin_net[pt] != my_net:
                    return True
            return False

        if _collides(0, 0):
            for step in (16, 32, 48):
                moved = False
                for dx_o, dy_o in (
                    (step, 0), (-step, 0), (0, step), (0, -step),
                    (step, step), (-step, step), (step, -step), (-step, -step),
                ):
                    if not _collides(dx_o, dy_o):
                        comp.x += dx_o
                        comp.y += dy_o
                        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
                        moved = True
                        break
                if moved:
                    break

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            occupied_pin_net[pt] = pin_assign.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")


def _build_snapped_wire_tracks(
    traced_segments: Sequence[TraceSegment],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    collinear_px_tol: float = 7.5,
) -> Dict[int, Tuple[int, int, int, int]]:
    """
    Cluster nearly-collinear same-net pixel segments onto unified 16-unit schematic
    grid tracks (weighted by physical wire length so long bus rails win) BEFORE
    component alignment & wire projection.

    Prevents a single physical wire with +/-3..7px scan wobble from splitting across
    two adjacent 16u tracks (e.g. y=144 on the left, y=160 on the right), and snaps
    same-net corner endpoints cleanly onto their intersecting unified tracks.
    """
    seg_grid: Dict[int, Tuple[int, int, int, int]] = {}
    if not traced_segments:
        return seg_grid

    by_net_h: Dict[str, List[TraceSegment]] = defaultdict(list)
    by_net_v: Dict[str, List[TraceSegment]] = defaultdict(list)

    for s in traced_segments:
        gx1, gy1 = px_to_sch(s.x1, s.y1)
        gx2, gy2 = px_to_sch(s.x2, s.y2)
        seg_grid[s.id] = (gx1, gy1, gx2, gy2)
        if not s.net_name:
            continue
        if s.orient == "H" or (gy1 == gy2 and gx1 != gx2):
            by_net_h[s.net_name].append(s)
        elif s.orient == "V" or (gx1 == gx2 and gy1 != gy2):
            by_net_v[s.net_name].append(s)

    def _cluster_axis(segs: List[TraceSegment], is_h: bool) -> None:
        if len(segs) < 2:
            return
        items = []
        for s in segs:
            coord = 0.5 * (s.y1 + s.y2) if is_h else 0.5 * (s.x1 + s.x2)
            span = max(1.0, abs(s.x2 - s.x1) if is_h else abs(s.y2 - s.y1))
            g = seg_grid[s.id]
            g_coord = g[1] if is_h else g[0]
            items.append((coord, span, g_coord, s))
        items.sort(key=lambda it: it[0])

        clusters: List[List[Tuple[float, float, int, TraceSegment]]] = [[items[0]]]
        for it in items[1:]:
            prev_c = clusters[-1]
            # Merge into cluster if raw pixel coordinate is within collinear_px_tol of the
            # previous segment AND total cluster pixel spread stays bounded (<= 11px).
            if (it[0] - prev_c[-1][0]) <= collinear_px_tol and (it[0] - prev_c[0][0]) <= 11.0:
                prev_c.append(it)
            else:
                clusters.append([it])

        for cl in clusters:
            if len(cl) < 2:
                continue
            # Pick length-weighted dominant 16u grid coordinate (tie-break to length-weighted mean)
            w_by_g: Dict[int, float] = defaultdict(float)
            tot_w = 0.0
            w_sum = 0.0
            for coord, span, gc, _ in cl:
                w_by_g[gc] += span
                tot_w += span
                w_sum += span * gc
            mean_g = snap_to_grid(w_sum / max(1.0, tot_w))
            best_g = max(w_by_g.keys(), key=lambda g_val: (w_by_g[g_val], -abs(g_val - mean_g)))
            for _, _, _, s in cl:
                gx1, gy1, gx2, gy2 = seg_grid[s.id]
                if is_h:
                    seg_grid[s.id] = (gx1, best_g, gx2, best_g)
                else:
                    seg_grid[s.id] = (best_g, gy1, best_g, gy2)

    all_nets = set(by_net_h.keys()) | set(by_net_v.keys())
    for net_nm in all_nets:
        h_segs = by_net_h.get(net_nm, [])
        v_segs = by_net_v.get(net_nm, [])
        _cluster_axis(h_segs, True)
        _cluster_axis(v_segs, False)

        # Snap H/V corner endpoints within <= 16u onto intersecting same-net orthogonal tracks
        if h_segs and v_segs:
            v_tracks = []
            for vs in v_segs:
                vx1, vy1, vx2, vy2 = seg_grid[vs.id]
                if vx1 == vx2:
                    v_tracks.append((vx1, min(vy1, vy2), max(vy1, vy2)))
            h_tracks = []
            for hs in h_segs:
                hx1, hy1, hx2, hy2 = seg_grid[hs.id]
                if hy1 == hy2:
                    h_tracks.append((hy1, min(hx1, hx2), max(hx1, hx2)))

            for hs in h_segs:
                hx1, hy1, hx2, hy2 = seg_grid[hs.id]
                if hy1 != hy2:
                    continue
                lo_x, hi_x = (hx1, hx2) if hx1 <= hx2 else (hx2, hx1)
                new_lo, new_hi = lo_x, hi_x
                for vx, vlo, vhi in v_tracks:
                    if vlo - 16 <= hy1 <= vhi + 16:
                        if 0 < abs(vx - lo_x) <= 16 and vx < hi_x:
                            new_lo = vx
                        if 0 < abs(vx - hi_x) <= 16 and vx > new_lo:
                            new_hi = vx
                if new_lo != lo_x or new_hi != hi_x:
                    seg_grid[hs.id] = (new_lo, hy1, new_hi, hy1)

            for vs in v_segs:
                vx1, vy1, vx2, vy2 = seg_grid[vs.id]
                if vx1 != vx2:
                    continue
                lo_y, hi_y = (vy1, vy2) if vy1 <= vy2 else (vy2, vy1)
                new_lo, new_hi = lo_y, hi_y
                for hy, hlo, hhi in h_tracks:
                    if hlo - 16 <= vx1 <= hhi + 16:
                        if 0 < abs(hy - lo_y) <= 16 and hy < hi_y:
                            new_lo = hy
                        if 0 < abs(hy - hi_y) <= 16 and hy > new_lo:
                            new_hi = hy
                if new_lo != lo_y or new_hi != hi_y:
                    seg_grid[vs.id] = (vx1, new_lo, vx1, new_hi)

    return seg_grid


class _WireTrackAligner:
    """Shared state for wire-track-first component placement (track index + pin locks)."""

    def __init__(
        self,
        trace: GraphTraceResult,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    ) -> None:
        self.trace = trace
        self.comp_pin_tnet = comp_pin_tnet
        # Traced segments by net, with both image-space and unified grid coordinates
        self.net_h_segs: Dict[str, List[Tuple[TraceSegment, Tuple[int, int, int, int]]]] = defaultdict(list)
        self.net_v_segs: Dict[str, List[Tuple[TraceSegment, Tuple[int, int, int, int]]]] = defaultdict(list)
        for s in trace.traced_segments:
            if not s.net_name:
                continue
            g = seg_grid_map.get(s.id)
            if g is None:
                continue
            gx1, gy1, gx2, gy2 = g
            if gy1 == gy2 and gx1 != gx2:
                self.net_h_segs[s.net_name].append((s, (min(gx1, gx2), gy1, max(gx1, gx2), gy1)))
            elif gx1 == gx2 and gy1 != gy2:
                self.net_v_segs[s.net_name].append((s, (gx1, min(gy1, gy2), gx1, max(gy1, gy2))))
        self.ic_world_boxes: List[IcObstacle] = []
        self.locked_pin_net: Dict[Tuple[int, int], str] = {}
        self.locked_ext_port_pts: Set[Tuple[int, int]] = set()

    @staticmethod
    def _pt_to_img_seg_dist(px: float, py: float, s: TraceSegment) -> float:
        return point_to_segment_dist(px, py, s.x1, s.y1, s.x2, s.y2)

    def best_track_for_pin(
        self,
        net_nm: str,
        img_x: float,
        img_y: float,
        cur_g_coord: int,
        *,
        want_v: bool,
        max_img_d: float = 48.0,
        max_grid_shift: int = 48,
        max_perp: Optional[float] = None,
    ) -> Optional[Tuple[int, float]]:
        """Best unified grid track (`gx` if want_v else `gy`) for a pin touch, with its score.
        `max_perp` bounds the image offset between the touch and the wire's axis coordinate."""
        pool = self.net_v_segs.get(net_nm, ()) if want_v else self.net_h_segs.get(net_nm, ())
        if not pool:
            return None
        best_g: Optional[int] = None
        best_score = 1e9
        for s, (g0, g1, g2, g3) in pool:
            if max_perp is not None:
                coord = 0.5 * (s.x1 + s.x2) if want_v else 0.5 * (s.y1 + s.y2)
                if abs(coord - (img_x if want_v else img_y)) > max_perp:
                    continue
            track = g0 if want_v else g1
            g_shift = abs(track - cur_g_coord)
            if g_shift > max_grid_shift:
                continue
            d_img = self._pt_to_img_seg_dist(img_x, img_y, s)
            if d_img > max_img_d:
                continue
            # Prefer close in image space, small grid shift, and longer wires
            seg_len = float((g3 - g1) if want_v else (g2 - g0))
            score = d_img + 0.35 * g_shift - min(10.0, 0.04 * seg_len)
            if score < best_score:
                best_score = score
                best_g = track
        if best_g is None:
            return None
        return best_g, best_score

    def start_locking(self, components: Sequence[ComponentModel]) -> None:
        """Snapshot IC obstacles and lock pins of all fixed multi-pin components (leaving
        coupled magnetic-group windings unlocked until `align_magnetic_groups_on_grid` runs)."""
        self.ic_world_boxes = _get_ic_world_boxes(components, include_magnetic_cores=False)
        for comp in components:
            if comp.type in ("ind", "ind_tapped") and (comp.annotations or {}).get("magnetic_group_id"):
                continue
            if (comp.custom_pins and not is_inline_transistor(comp)) or comp.type in (
                "ic", "opamp", "opamp2", "ind_tapped"
            ):
                self.lock_comp_pins(comp)

    def lock_comp_pins(self, comp: ComponentModel) -> None:
        pa = self.comp_pin_tnet.get(comp.id, {})
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            pt = (int(wp["x"]), int(wp["y"]))
            self.locked_pin_net[pt] = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            if comp.type == "ext_port":
                self.locked_ext_port_pts.add(pt)

    def is_safe_shift(self, comp: ComponentModel, dx: int, dy: int, pa: Dict[str, str]) -> bool:
        if dx == 0 and dy == 0:
            return True
        locked_pin_net = self.locked_pin_net
        wpins = get_world_pins(comp.type, comp.x + dx, comp.y + dy, comp.rotation, custom_pins=comp.custom_pins)
        if not wpins:
            return False
        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            if _pt_in_ic_interior(pt[0], pt[1], self.ic_world_boxes):
                return False
            if comp.type == "ext_port" and pt in self.locked_ext_port_pts:
                return False
            my_net = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
            if pt in locked_pin_net and locked_pin_net[pt] != my_net:
                return False
        # 2-pin components: the shifted body span must not swallow an already-locked foreign pin
        if len(wpins) == 2:
            p0 = (int(wpins[0]["x"]), int(wpins[0]["y"]))
            p1 = (int(wpins[1]["x"]), int(wpins[1]["y"]))
            if p0[1] == p1[1]:
                lo_x, hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
                for (lx, ly) in locked_pin_net:
                    if ly == p0[1] and lo_x < lx < hi_x:
                        return False
            elif p0[0] == p1[0]:
                lo_y, hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
                for (lx, ly) in locked_pin_net:
                    if lx == p0[0] and lo_y < ly < hi_y:
                        return False
        return True

    def pin_img_pos(
        self,
        c_idx: int,
        el: DetectedElement,
        comp: ComponentModel,
        pname: str,
        tnet: Optional[str],
    ) -> Tuple[float, float]:
        """Image-space position of a pin: mean of its traced touches, else its port, else center."""
        name_map = _VISION_PIN_TO_LTSPICE.get(comp.type, {})
        touches = self.trace.comp_touches.get(c_idx, [])
        if tnet:
            matched = [t for t in touches if t.net_name == tnet]
            named = [t for t in matched if name_map.get(str(t.port_name or ""), str(t.port_name or "")) == pname]
            use = named or matched
            if use:
                return (
                    sum(t.x for t in use) / float(len(use)),
                    sum(t.y for t in use) / float(len(use)),
                )
        for p in (el.ports or ()):
            if "x" in p and "y" in p and name_map.get(str(p.get("name") or ""), str(p.get("name") or "")) == pname:
                return float(p["x"]), float(p["y"])
        return el.cx, el.cy

    def apply_best_shift(self, comp: ComponentModel, dx: int, dy: int, pa: Dict[str, str]) -> None:
        """Apply the grid-snapped (dx, dy) shift, else its single-axis parts, if conflict-free."""
        dx, dy = snap_to_grid(dx), snap_to_grid(dy)
        for cdx, cdy in ((dx, dy), (dx, 0), (0, dy)):
            if (cdx != 0 or cdy != 0) and self.is_safe_shift(comp, cdx, cdy, pa):
                comp.x = int(comp.x + cdx)
                comp.y = int(comp.y + cdy)
                return

    def best_vote(
        self,
        c_idx: int,
        el: DetectedElement,
        comp: ComponentModel,
        pa: Dict[str, str],
        pin_names: Sequence[str],
        cur_coord: int,
        *,
        want_v: bool,
        max_img_d: float,
        max_grid_shift: int,
        max_perp: Optional[float] = None,
    ) -> Optional[int]:
        """Lowest-score track among the named pins' tracks (all compared against `cur_coord`)."""
        votes: List[Tuple[float, int]] = []
        for pnm in pin_names:
            tn = pa.get(pnm)
            if tn:
                ix, iy = self.pin_img_pos(c_idx, el, comp, pnm, tn)
                hit = self.best_track_for_pin(
                    tn, ix, iy, cur_coord, want_v=want_v, max_img_d=max_img_d, max_grid_shift=max_grid_shift,
                    max_perp=max_perp,
                )
                if hit is not None:
                    votes.append((hit[1], hit[0]))
        if not votes:
            return None
        votes.sort(key=lambda it: it[0])
        return votes[0][1]


def _anchor_ic_pins_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """Anchor each connected IC / op-amp pin's `custom_pins` coordinate onto its wire's track."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if not comp.custom_pins or comp.type not in ("ic", "opamp", "opamp2"):
            continue
        ic_pins_meta = (el.annotations or {}).get("ic_pins") or (comp.annotations or {}).get("ic_pins") or []
        if not ic_pins_meta:
            continue
        pin_assign = al.comp_pin_tnet.get(comp.id, {})
        touches = al.trace.comp_touches.get(c_idx, [])
        bx, by, bw, bh = el.bbox
        pin_targets: Dict[Tuple[str, str], int] = {}

        for idx_p, ip in enumerate(ic_pins_meta, start=1):
            if ip.get("connected") is False:
                continue
            pname = str(ip.get("pin", "")).strip() or str(idx_p)
            ix = float(ip.get("port_x", ip.get("x", el.cx)))
            iy = float(ip.get("port_y", ip.get("y", el.cy)))
            side = str(ip.get("side") or "").upper()
            if side not in ("T", "B", "L", "R"):
                dists = {"T": abs(iy - by), "B": abs(iy - (by + bh)), "L": abs(ix - bx), "R": abs(ix - (bx + bw))}
                side = min(dists, key=dists.get)  # type: ignore[arg-type]
            tnet = pin_assign.get(pname)
            if not tnet and touches:
                near_t = min(touches, key=lambda t: math.hypot(t.x - ix, t.y - iy))
                if math.hypot(near_t.x - ix, near_t.y - iy) <= 28.0:
                    tnet = near_t.net_name
            if not tnet:
                continue
            raw_gx, raw_gy = px_to_sch(float(ip.get("x", ix)), float(ip.get("y", iy)))
            want_v = side in ("T", "B")
            hit = al.best_track_for_pin(
                tnet,
                ix,
                iy,
                raw_gx if want_v else raw_gy,
                want_v=want_v,
                max_img_d=42.0,
                max_grid_shift=48,
            )
            if hit is not None:
                pin_targets[(side, pname)] = hit[0]

        if pin_targets:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch, pin_track_targets=pin_targets)


def _transistor_track_shift(
    al: _WireTrackAligner,
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    pa: Dict[str, str],
    ctrl_nm: str,
    pair_nms: Tuple[str, str],
    p_ctrl: Tuple[int, int],
    p_a: Tuple[int, int],
    p_b: Tuple[int, int],
    lock_ax: int,
) -> Tuple[int, int]:
    """
    Decoupled transistor shift. `lock_ax` is the coordinate C/E (D/S) share (0 = x for a
    vertical pair). Returns (shift along lock_ax from the C/E wires, shift along the other
    axis from the B/G wire, falling back to a C/E rail within +-32u).
    """
    ctrl_ax = 1 - lock_ax
    d_lock = 0
    d_ctrl = 0
    # A wire the symbol snaps to must continue straight out of the lead touch: a lead that leaves
    # the body sideways (e.g. collector exiting right from the top-right) must not drag the body along.
    max_perp = max(8.0, 0.12 * max(el.bbox[2], el.bbox[3]))
    g_lock = al.best_vote(
        c_idx, el, comp, pa, pair_nms, p_a[lock_ax], want_v=(lock_ax == 0), max_img_d=52.0, max_grid_shift=48,
        max_perp=max_perp,
    )
    if g_lock is not None:
        d_lock = g_lock - p_a[lock_ax]

    b_tn = pa.get(ctrl_nm)
    b_hit = None
    if b_tn:
        ix, iy = al.pin_img_pos(c_idx, el, comp, ctrl_nm, b_tn)
        b_hit = al.best_track_for_pin(
            b_tn, ix, iy, p_ctrl[ctrl_ax], want_v=(ctrl_ax == 0), max_img_d=52.0, max_grid_shift=48,
            max_perp=max_perp,
        )
    if b_hit is not None:
        d_ctrl = b_hit[0] - p_ctrl[ctrl_ax]
    else:
        rail_votes: List[Tuple[float, int]] = []
        for pnm, ppt in ((pair_nms[0], p_a), (pair_nms[1], p_b)):
            tn = pa.get(pnm)
            if tn:
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                rh = al.best_track_for_pin(
                    tn, ix, iy, ppt[ctrl_ax], want_v=(ctrl_ax == 0), max_img_d=40.0, max_grid_shift=32
                )
                if rh is not None:
                    rail_votes.append((rh[1], rh[0] - ppt[ctrl_ax]))
        if rail_votes:
            rail_votes.sort(key=lambda it: it[0])
            d_ctrl = rail_votes[0][1]
    return d_lock, d_ctrl


def _align_transistors_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
) -> None:
    """3-pin transistors: lock C/E (D/S) onto their wire track and B (G) onto its orthogonal track
    (including inline-collector / inline-emitter custom-pin BJTs/JFETs)."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type not in _TRANSISTOR_TYPES:
            continue
        is_inl = is_inline_transistor(comp)
        if comp.custom_pins and not is_inl:
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) != 3 or not pa:
            al.lock_comp_pins(comp)
            continue
        if is_inl:
            # Inline-pin transistor: each pin's transformed `side` directly gives its wire track axis!
            dx, dy = 0, 0
            best_dx_score = -1.0
            best_dy_score = -1.0
            for wp in wpins:
                pnm = str(wp["name"])
                tn = pa.get(pnm)
                if not tn:
                    continue
                sd = str(wp.get("side") or "").upper()
                px, py = int(wp["x"]), int(wp["y"])
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                if sd in ("T", "B"):
                    hit = al.best_track_for_pin(tn, ix, iy, px, want_v=True, max_img_d=46.0, max_grid_shift=32)
                    if hit is not None and hit[1] > best_dx_score:
                        dx, best_dx_score = hit[0] - px, hit[1]
                elif sd in ("L", "R"):
                    hit = al.best_track_for_pin(tn, ix, iy, py, want_v=False, max_img_d=46.0, max_grid_shift=32)
                    if hit is not None and hit[1] > best_dy_score:
                        dy, best_dy_score = hit[0] - py, hit[1]
            al.apply_best_shift(comp, dx, dy, pa)
            al.lock_comp_pins(comp)
            continue
        wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
        ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
        pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
        if ctrl_nm not in wmap or pair_nms[0] not in wmap or pair_nms[1] not in wmap:
            al.lock_comp_pins(comp)
            continue

        p_ctrl = wmap[ctrl_nm]
        p_a = wmap[pair_nms[0]]
        p_b = wmap[pair_nms[1]]
        dx, dy = 0, 0
        if p_a[0] == p_b[0]:
            # Vertical C-E: X from vertical C/E wires, Y from horizontal B wire
            dx, dy = _transistor_track_shift(al, c_idx, el, comp, pa, ctrl_nm, pair_nms, p_ctrl, p_a, p_b, 0)
        elif p_a[1] == p_b[1]:
            # Horizontal C-E: Y from horizontal C/E wires, X from vertical B wire
            dy, dx = _transistor_track_shift(al, c_idx, el, comp, pa, ctrl_nm, pair_nms, p_ctrl, p_a, p_b, 1)
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _two_pin_track_shift(
    al: _WireTrackAligner,
    c_idx: int,
    el: DetectedElement,
    comp: ComponentModel,
    pa: Dict[str, str],
    wpins: Sequence[Dict[str, Any]],
    lock_ax: int,
) -> Tuple[int, int]:
    """
    2-pin / varres shift. `lock_ax` is the coordinate both pins share (0 = x for a vertical
    part). Returns (transverse lock from axial wires, gentle along-axis shift from the
    wiper wire or a +-16u perpendicular rail).
    """
    cross_ax = 1 - lock_ax
    p0, p1 = wpins[0], wpins[1]
    p0_pt = (int(p0["x"]), int(p0["y"]))
    p1_pt = (int(p1["x"]), int(p1["y"]))
    p0_nm, p1_nm = str(p0["name"]), str(p1["name"])
    d_lock = 0
    d_cross = 0
    g_lock = al.best_vote(
        c_idx, el, comp, pa, (p0_nm, p1_nm), p0_pt[lock_ax], want_v=(lock_ax == 0), max_img_d=44.0, max_grid_shift=32
    )
    if g_lock is not None:
        d_lock = g_lock - p0_pt[lock_ax]

    if comp.type == "varres" and len(wpins) >= 3 and "W" in pa:
        w_pt = (int(wpins[2]["x"]), int(wpins[2]["y"]))
        ix, iy = al.pin_img_pos(c_idx, el, comp, "W", pa["W"])
        wh = al.best_track_for_pin(
            pa["W"], ix, iy, w_pt[cross_ax], want_v=(cross_ax == 0), max_img_d=44.0, max_grid_shift=32
        )
        if wh is not None:
            d_cross = wh[0] - w_pt[cross_ax]
    else:
        # Shift +-16u along the body if that puts a pin onto a perpendicular rail without
        # pulling the other pin off an already-aligned rail.
        shifts: List[Optional[int]] = []
        for pnm, ppt in ((p0_nm, p0_pt), (p1_nm, p1_pt)):
            tn = pa.get(pnm)
            if tn:
                ix, iy = al.pin_img_pos(c_idx, el, comp, pnm, tn)
                rh = al.best_track_for_pin(
                    tn, ix, iy, ppt[cross_ax], want_v=(cross_ax == 0), max_img_d=34.0, max_grid_shift=16
                )
                shifts.append((rh[0] - ppt[cross_ax]) if rh is not None else None)
            else:
                shifts.append(None)
        if shifts[0] is not None and shifts[1] is not None:
            if shifts[0] == shifts[1]:
                d_cross = shifts[0]
        elif shifts[0] is not None and shifts[0] != 0:
            d_cross = shifts[0]
        elif shifts[1] is not None and shifts[1] != 0:
            d_cross = shifts[1]
    return d_lock, d_cross


def _align_two_pins_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    locked_indices: Optional[Set[int]] = None,
) -> None:
    """2-pin passives & varres: lock the transverse axis onto their traced axial wires."""
    two_pin_or_var = _SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES | {"varres"}
    skip_idxs = locked_indices or set()
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if c_idx in skip_idxs or comp.custom_pins or comp.type not in two_pin_or_var:
            continue
        if (comp.annotations or {}).get("magnetic_group_id"):
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
        if len(wpins) < 2 or not pa:
            al.lock_comp_pins(comp)
            continue
        p0_pt = (int(wpins[0]["x"]), int(wpins[0]["y"]))
        p1_pt = (int(wpins[1]["x"]), int(wpins[1]["y"]))
        dx, dy = 0, 0
        if p0_pt[0] == p1_pt[0]:
            dx, dy = _two_pin_track_shift(al, c_idx, el, comp, pa, wpins, 0)
        elif p0_pt[1] == p1_pt[1]:
            dy, dx = _two_pin_track_shift(al, c_idx, el, comp, pa, wpins, 1)
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _align_ext_ports_to_tracks(
    al: _WireTrackAligner,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
) -> None:
    """1-pin ext_ports: snap pin "1" onto the line or corner of its incoming wire(s)."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type != "ext_port":
            continue
        pa = al.comp_pin_tnet.get(comp.id, {})
        tn = pa.get("1")
        if not tn:
            al.lock_comp_pins(comp)
            continue
        cx_g, cy_g = int(comp.x), int(comp.y)
        h_hit = al.best_track_for_pin(tn, el.cx, el.cy, cy_g, want_v=False, max_img_d=54.0, max_grid_shift=48)
        v_hit = al.best_track_for_pin(tn, el.cx, el.cy, cx_g, want_v=True, max_img_d=54.0, max_grid_shift=48)
        dx, dy = 0, 0
        if h_hit is not None and v_hit is not None:
            # Both tracks: use the corner unless it is far, then the closer single track
            dx = v_hit[0] - cx_g
            dy = h_hit[0] - cy_g
            if abs(dx) + abs(dy) > 64:
                if h_hit[1] <= v_hit[1]:
                    dx, dy = 0, h_hit[0] - cy_g
                else:
                    dx, dy = v_hit[0] - cx_g, 0
        elif h_hit is not None:
            dy = h_hit[0] - cy_g
        elif v_hit is not None:
            dx = v_hit[0] - cx_g
        al.apply_best_shift(comp, dx, dy, pa)
        al.lock_comp_pins(comp)


def _align_components_to_wire_tracks(
    trace: GraphTraceResult,
    comp_elements: Sequence[DetectedElement],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """
    Wire-track-first component placement: snap ICs/op-amps, transistors, 2-pin
    passives/varres and 1-pin ext_ports onto the unified 16u tracks of their attached
    traced wires before wire projection, using only conflict-free discrete shifts.
    """
    if not components:
        return
    from .magnetic_grouping import align_magnetic_groups_on_grid

    al = _WireTrackAligner(trace, comp_pin_tnet, seg_grid_map)
    if trace.traced_segments:
        _anchor_ic_pins_to_tracks(al, comp_elements, components, px_to_sch)
    al.start_locking(components)
    mag_locked = align_magnetic_groups_on_grid(al, comp_elements, components, comp_pin_tnet)
    if trace.traced_segments:
        _align_transistors_to_tracks(al, comp_elements, components)
        _align_two_pins_to_tracks(al, comp_elements, components, locked_indices=mag_locked)
        _align_ext_ports_to_tracks(al, comp_elements, components)


def _index_pin_outward_axes(
    components: Sequence[ComponentModel],
) -> Tuple[
    Dict[Tuple[int, int], List[ComponentModel]],
    Dict[Tuple[int, int], str],
    Set[Tuple[int, int]],
    List[ComponentModel],
]:
    """Return (components by pin point, expected outward pin axis, all pin points, ext_port comps)."""
    comp_by_pin: Dict[Tuple[int, int], List[ComponentModel]] = defaultdict(list)
    pin_out_axis: Dict[Tuple[int, int], str] = {}
    all_pin_pts: Set[Tuple[int, int]] = set()
    ext_port_comps: List[ComponentModel] = []
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if comp.type == "ext_port":
            ext_port_comps.append(comp)
        if len(wpins) == 2:
            ax2 = "H" if int(wpins[0]["y"]) == int(wpins[1]["y"]) else "V"
            for wp in wpins:
                pin_out_axis[(int(wp["x"]), int(wp["y"]))] = ax2
        elif comp.custom_pins:
            for wp in wpins:
                sd = str(wp.get("side") or "").upper()
                if sd in ("T", "B"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "V"
                elif sd in ("L", "R"):
                    pin_out_axis[(int(wp["x"]), int(wp["y"]))] = "H"
        elif comp.type in _TRANSISTOR_TYPES and len(wpins) == 3:
            wmap = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wpins}
            ctrl_nm = "B" if comp.type in ("npn", "pnp") else "G"
            pair_nms = ("C", "E") if comp.type in ("npn", "pnp") else ("D", "S")
            if ctrl_nm in wmap and pair_nms[0] in wmap and pair_nms[1] in wmap:
                pa_pt, pb_pt, pc_pt = wmap[pair_nms[0]], wmap[pair_nms[1]], wmap[ctrl_nm]
                if pa_pt[0] == pb_pt[0]:
                    pin_out_axis[pa_pt] = "V"
                    pin_out_axis[pb_pt] = "V"
                    pin_out_axis[pc_pt] = "H"
                elif pa_pt[1] == pb_pt[1]:
                    pin_out_axis[pa_pt] = "H"
                    pin_out_axis[pb_pt] = "H"
                    pin_out_axis[pc_pt] = "V"
        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            all_pin_pts.add(pt)
            comp_by_pin[pt].append(comp)
    return comp_by_pin, pin_out_axis, all_pin_pts, ext_port_comps


def _pt_on_same_net_adj(pt: Tuple[int, int], adj: Dict[Tuple[int, int], Set[Tuple[int, int]]]) -> bool:
    """True if `pt` is a node of, or lies on an edge of, the planar net graph `adj`."""
    if pt in adj:
        return True
    px, py = pt
    for u, nbrs in adj.items():
        for v in nbrs:
            if u < v:
                if u[1] == v[1] == py and min(u[0], v[0]) <= px <= max(u[0], v[0]):
                    return True
                if u[0] == v[0] == px and min(u[1], v[1]) <= py <= max(u[1], v[1]):
                    return True
    return False


def _axis_of(a: Tuple[int, int], b: Tuple[int, int]) -> str:
    return "H" if a[1] == b[1] else "V"


class _ElbowStraightener:
    """Per-net planar wire graphs plus a foreign-wire/pin index for conflict-free edits."""

    def __init__(
        self,
        accepted_wires: List[Tuple[int, int, int, int, str]],
        components: Sequence[ComponentModel],
        labels: List[NetLabelModel],
        ic_world_boxes: Sequence[Tuple[int, int, int, int]],
        two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
        pin_coord_to_tnet: Dict[Tuple[int, int], str],
    ) -> None:
        self.ic_world_boxes = ic_world_boxes
        self.pin_coord_to_tnet = pin_coord_to_tnet
        self.components = components
        self.labels = labels
        self.two_pin_bodies = two_pin_bodies
        (
            self.comp_by_pin,
            self.pin_out_axis,
            self.all_pin_pts,
            self.ext_port_comps,
        ) = _index_pin_outward_axes(components)

        self.h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        self.v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
        for (x1, y1), (x2, y2) in two_pin_bodies:
            if y1 == y2:
                self.h_bodies_by_y[y1].append((min(x1, x2), max(x1, x2)))
            elif x1 == x2:
                self.v_bodies_by_x[x1].append((min(y1, y2), max(y1, y2)))

        segs_by_net: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for x1, y1, x2, y2, wn in accepted_wires:
            if (x1, y1) != (x2, y2):
                segs_by_net[wn].append((x1, y1, x2, y2))

        self.label_pts: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
        self.special_by_y: Dict[int, List[int]] = defaultdict(list)
        self.special_by_x: Dict[int, List[int]] = defaultdict(list)
        for pt in (self.all_pin_pts | self.label_pts):
            self.special_by_y[pt[1]].append(pt[0])
            self.special_by_x[pt[0]].append(pt[1])

        self.net_adjs: Dict[str, Dict[Tuple[int, int], Set[Tuple[int, int]]]] = {}
        for net_nm, nsegs in segs_by_net.items():
            adj, _ = _planarize_net_segments(nsegs, self.special_by_y, self.special_by_x, anchor_tol=0)
            self.net_adjs[net_nm] = adj

        pins_by_y: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        pins_by_x: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for pt, tn in self.pin_coord_to_tnet.items():
            pins_by_y[pt[1]].append((pt[0], tn))
            pins_by_x[pt[0]].append((pt[1], tn))
        self.wire_idx = _GridWireIndex(
            pins_by_y=pins_by_y,
            pins_by_x=pins_by_x,
            ic_world_boxes=self.ic_world_boxes,
            h_bodies_by_y=self.h_bodies_by_y,
            v_bodies_by_x=self.v_bodies_by_x,
            track_accepted=False,
        )
        for nm, adj in self.net_adjs.items():
            for u, nbrs in adj.items():
                for v in nbrs:
                    if u < v:
                        self.wire_idx.index_existing(u[0], u[1], v[0], v[1], nm)

    def seg_conflicts_strict(self, a: Tuple[int, int], b: Tuple[int, int], net_nm: str) -> bool:
        """True if a new wire a->b would touch a foreign pin/wire/endpoint, an IC interior, or a 2-pin body."""
        return self.wire_idx.conflicts(a[0], a[1], b[0], b[1], net_nm)

    def point_has_foreign_wire(self, pt: Tuple[int, int], net_nm: str) -> bool:
        return self.wire_idx.point_has_foreign(pt, net_nm)

    def add_edge(
        self, adj: Dict[Tuple[int, int], Set[Tuple[int, int]]], u: Tuple[int, int], v: Tuple[int, int], net_nm: str
    ) -> None:
        if u == v:
            return
        adj[u].add(v)
        adj[v].add(u)
        self.wire_idx.index_existing(u[0], u[1], v[0], v[1], net_nm)

    def remove_edge(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        u: Tuple[int, int],
        v: Tuple[int, int],
        net_nm: Optional[str] = None,
    ) -> None:
        if u in adj:
            adj[u].discard(v)
            if not adj[u]:
                del adj[u]
        if v in adj:
            adj[v].discard(u)
            if not adj[v]:
                del adj[v]
        if net_nm is not None:
            self.wire_idx.unindex(u[0], u[1], v[0], v[1], net_nm)

    def snap_ext_ports_to_corners(
        self,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
        labels: List[NetLabelModel],
    ) -> bool:
        """Pass 1: move an ext_port sitting on a <=32u stub onto the stub's wire corner K."""
        changed = False
        comp_by_pin = self.comp_by_pin
        pin_coord_to_tnet = self.pin_coord_to_tnet
        for ep in self.ext_port_comps:
            old_pt = (int(ep.x), int(ep.y))
            if len(comp_by_pin.get(old_pt, ())) > 1:
                continue
            tnet = comp_pin_tnet.get(ep.id, {}).get("1")
            if not tnet or tnet not in self.net_adjs:
                continue
            adj = self.net_adjs[tnet]
            nbrs = adj.get(old_pt)
            if not nbrs or len(nbrs) != 1:
                continue
            k_pt = next(iter(nbrs))
            stub_len = abs(k_pt[0] - old_pt[0]) + abs(k_pt[1] - old_pt[1])
            if stub_len > 32:
                continue
            if (
                k_pt in self.all_pin_pts
                or _pt_in_ic_interior(k_pt[0], k_pt[1], self.ic_world_boxes)
                or self.point_has_foreign_wire(k_pt, tnet)
            ):
                continue
            k_nbrs = adj.get(k_pt, set())
            if len(k_nbrs) < 2:
                continue
            # Only snap if K actually turns perpendicular (a real stub elbow)
            stub_ax = _axis_of(k_pt, old_pt)
            has_perp = any(_axis_of(nb, k_pt) != stub_ax for nb in k_nbrs if nb != old_pt)
            if not has_perp:
                continue

            ep.x, ep.y = int(k_pt[0]), int(k_pt[1])
            self.remove_edge(adj, old_pt, k_pt, tnet)
            self.all_pin_pts.discard(old_pt)
            self.all_pin_pts.add(k_pt)
            comp_by_pin[old_pt] = [c for c in comp_by_pin[old_pt] if c is not ep]
            comp_by_pin[k_pt].append(ep)
            if pin_coord_to_tnet.get(old_pt) == tnet and not comp_by_pin[old_pt]:
                del pin_coord_to_tnet[old_pt]
                self.wire_idx.remove_pin(old_pt, tnet)
            prev_k = pin_coord_to_tnet.get(k_pt)
            if prev_k != tnet:
                if prev_k is not None:
                    self.wire_idx.remove_pin(k_pt, prev_k)
                self.wire_idx.add_pin(k_pt, tnet)
            pin_coord_to_tnet[k_pt] = tnet
            if tnet in tnet_to_pin_coords:
                tnet_to_pin_coords[tnet] = [k_pt if p == old_pt else p for p in tnet_to_pin_coords[tnet]]
            for lbl in labels:
                if (int(lbl.x), int(lbl.y)) == old_pt:
                    lbl.x, lbl.y = int(k_pt[0]), int(k_pt[1])
                    self.label_pts.discard(old_pt)
                    self.label_pts.add(k_pt)
            changed = True
        return changed

    def _try_collapse_l_elbow(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """
        Pattern A: short off-axis L-elbow P -> K (<=32u) -> Q, where P->K leaves P
        perpendicular to its natural outward axis and Q meets a perpendicular wire.
        Rewires as P -> Q' (+ Q -> Q'). Valid on-axis leads are never collapsed.
        """
        out_ax = self.pin_out_axis.get(p_pt)
        is_ext_pin = any(c.type == "ext_port" for c in self.comp_by_pin.get(p_pt, ()))
        is_off_axis = is_ext_pin or ((out_ax is not None) and (ax_pk != out_ax))
        if not (is_off_axis and len_pk <= 32 and len_kq >= 16):
            return False
        q_nbrs = adj.get(q_pt, set())
        q_has_perp = any(_axis_of(nb, q_pt) == ax_pk for nb in q_nbrs if nb != k_pt)
        if not q_has_perp:
            # Pattern A2: Q is a pure degree-1 NetLabelModel (e.g. GND '0' or 'EXT_*') with
            # no component pin — slide Q onto P's natural outward axis (e.g. R103 -> GND!)
            if (
                len(q_nbrs) == 1
                and q_pt in self.label_pts
                and q_pt not in self.all_pin_pts
            ):
                q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
                if (
                    q_prime != p_pt
                    and q_prime != q_pt
                    and q_prime not in self.all_pin_pts
                    and q_prime not in self.label_pts
                    and not _pt_in_ic_interior(q_prime[0], q_prime[1], self.ic_world_boxes)
                    and not _pt_on_same_net_adj(q_prime, adj)
                    and not self.seg_conflicts_strict(p_pt, q_prime, net_nm)
                ):
                    self.remove_edge(adj, p_pt, k_pt, net_nm)
                    self.remove_edge(adj, k_pt, q_pt, net_nm)
                    self.add_edge(adj, p_pt, q_prime, net_nm)
                    for lbl in self.labels:
                        if (int(lbl.x), int(lbl.y)) == q_pt:
                            lbl.x, lbl.y = int(q_prime[0]), int(q_prime[1])
                    self.label_pts.discard(q_pt)
                    self.label_pts.add(q_prime)
                    self.special_by_y[q_prime[1]].append(q_prime[0])
                    self.special_by_x[q_prime[0]].append(q_prime[1])
                    return True
            return False
        q_prime = (q_pt[0], p_pt[1]) if ax_kq == "H" else (p_pt[0], q_pt[1])
        if q_prime == p_pt or q_prime == q_pt or self.seg_conflicts_strict(p_pt, q_prime, net_nm):
            return False
        q_to_qp_on_net = _pt_on_same_net_adj(q_prime, adj)
        q_to_qp_ok = q_to_qp_on_net or (not self.seg_conflicts_strict(q_pt, q_prime, net_nm))
        if not q_to_qp_ok:
            return False
        self.remove_edge(adj, p_pt, k_pt, net_nm)
        self.remove_edge(adj, k_pt, q_pt, net_nm)
        self.add_edge(adj, p_pt, q_prime, net_nm)
        if not q_to_qp_on_net:
            self.add_edge(adj, q_pt, q_prime, net_nm)
        return True

    def _try_collapse_z_dogleg(
        self,
        adj: Dict[Tuple[int, int], Set[Tuple[int, int]]],
        net_nm: str,
        p_pt: Tuple[int, int],
        k_pt: Tuple[int, int],
        q_pt: Tuple[int, int],
        ax_pk: str,
        ax_kq: str,
        len_pk: int,
        len_kq: int,
    ) -> bool:
        """Pattern B: Z-dogleg P -> K1 (<=48u) -> K2 (<=32u sideways) -> F (parallel to P->K1)."""
        if not (len_pk <= 48 and len_kq <= 32 and q_pt not in self.all_pin_pts and q_pt not in self.label_pts):
            return False
        q_nbrs = adj.get(q_pt, set())
        if len(q_nbrs) != 2:
            return False
        far_pt = next(o for o in q_nbrs if o != k_pt)
        if _axis_of(far_pt, q_pt) != ax_pk:
            return False
        far_nbrs = adj.get(far_pt, set())
        far_has_perp = any(_axis_of(nb, far_pt) == ax_kq for nb in far_nbrs if nb != q_pt)
        if not far_has_perp:
            return False
        f_prime = (far_pt[0], p_pt[1]) if ax_pk == "H" else (p_pt[0], far_pt[1])
        if f_prime == p_pt or f_prime == far_pt or self.seg_conflicts_strict(p_pt, f_prime, net_nm):
            return False
        f_on_net = _pt_on_same_net_adj(f_prime, adj)
        if not (f_on_net or not self.seg_conflicts_strict(far_pt, f_prime, net_nm)):
            return False
        self.remove_edge(adj, p_pt, k_pt, net_nm)
        self.remove_edge(adj, k_pt, q_pt, net_nm)
        self.remove_edge(adj, q_pt, far_pt, net_nm)
        self.add_edge(adj, p_pt, f_prime, net_nm)
        if not f_on_net:
            self.add_edge(adj, far_pt, f_prime, net_nm)
        return True

    def collapse_pin_elbows(self) -> bool:
        """Pass 2: collapse pin-attached micro L-elbows & Z-doglegs (up to 2 sweeps per net)."""
        changed = False
        for net_nm, adj in self.net_adjs.items():
            for _iter in range(2):
                iter_changed = False
                net_pins = [p for p in self.all_pin_pts if p in adj and self.pin_coord_to_tnet.get(p) == net_nm]
                for p_pt in net_pins:
                    if p_pt not in adj:
                        continue
                    for k_pt in list(adj.get(p_pt, ())):
                        if k_pt not in adj or k_pt in self.all_pin_pts or k_pt in self.label_pts:
                            continue
                        k_nbrs = adj.get(k_pt, set())
                        if len(k_nbrs) != 2:
                            continue
                        len_pk = abs(k_pt[0] - p_pt[0]) + abs(k_pt[1] - p_pt[1])
                        ax_pk = _axis_of(k_pt, p_pt)
                        q_pt = next(o for o in k_nbrs if o != p_pt)
                        ax_kq = _axis_of(q_pt, k_pt)
                        if ax_kq == ax_pk:
                            continue
                        len_kq = abs(q_pt[0] - k_pt[0]) + abs(q_pt[1] - k_pt[1])
                        args = (adj, net_nm, p_pt, k_pt, q_pt, ax_pk, ax_kq, len_pk, len_kq)
                        if self._try_collapse_l_elbow(*args) or self._try_collapse_z_dogleg(*args):
                            iter_changed = True
                            changed = True
                            break
                if not iter_changed:
                    break
        return changed

    def _two_pin_body_span_clear(
        self,
        p0_new: Tuple[int, int],
        p1_new: Tuple[int, int],
        p0_old: Tuple[int, int],
        p1_old: Tuple[int, int],
    ) -> bool:
        """True if shifting a 2-pin body to (p0_new..p1_new) avoids ICs, other bodies, pins, labels, and wires."""
        x1, y1 = p0_new
        x2, y2 = p1_new
        if _seg_hits_ic_interior(x1, y1, x2, y2, self.ic_world_boxes):
            return False
        old_lo_x, old_hi_x = min(p0_old[0], p1_old[0]), max(p0_old[0], p1_old[0])
        old_lo_y, old_hi_y = min(p0_old[1], p1_old[1]), max(p0_old[1], p1_old[1])
        if y1 == y2:
            lo, hi = min(x1, x2), max(x1, x2)
            for blo, bhi in self.h_bodies_by_y.get(y1, ()):
                if y1 == p0_old[1] and blo == old_lo_x and bhi == old_hi_x:
                    continue
                if lo <= bhi and hi >= blo:
                    return False
            for px in self.special_by_y.get(y1, ()):
                if lo < px < hi:
                    return False
            for flo, fhi, _fnet in self.wire_idx.h_wires_by_y.get(y1, ()):
                if lo < fhi and hi > flo:
                    return False
            return True
        if x1 == x2:
            lo, hi = min(y1, y2), max(y1, y2)
            for blo, bhi in self.v_bodies_by_x.get(x1, ()):
                if x1 == p0_old[0] and blo == old_lo_y and bhi == old_hi_y:
                    continue
                if lo <= bhi and hi >= blo:
                    return False
            for py in self.special_by_x.get(x1, ()):
                if lo < py < hi:
                    return False
            for flo, fhi, _fnet in self.wire_idx.v_wires_by_x.get(x1, ()):
                if lo < fhi and hi > flo:
                    return False
            return True
        return False

    def shift_two_pin_off_axis_bodies(
        self,
        comp_pin_tnet: Dict[str, Dict[str, str]],
        tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    ) -> bool:
        """
        Pass 3: Shift a 2-pin passive transversely by +-16u when one pin leaves via a
        1-step (16u) off-axis micro-elbow and the other pin either has a matching +-16u
        elbow, slides cleanly along a perpendicular rail, or is unconnected — strictly
        conflict-free and zero-dangling!
        """
        two_pin_types = _SYMMETRIC_2PIN_TYPES | _POLARIZED_2PIN_TYPES
        changed = False
        for comp in self.components:
            if comp.custom_pins or comp.type not in two_pin_types:
                continue
            if (comp.annotations or {}).get("magnetic_group_id"):
                continue
            wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation)
            if len(wpins) != 2:
                continue
            pa = comp_pin_tnet.get(comp.id, {})
            pts = [(int(wpins[0]["x"]), int(wpins[0]["y"])), (int(wpins[1]["x"]), int(wpins[1]["y"]))]
            pnms = [str(wpins[0]["name"]), str(wpins[1]["name"])]
            if pts[0][0] == pts[1][0]:
                ax = "V"
            elif pts[0][1] == pts[1][1]:
                ax = "H"
            else:
                continue

            applied = False
            for i_lead in (0, 1):
                i_other = 1 - i_lead
                p0, p1 = pts[i_lead], pts[i_other]
                nm0, nm1 = pnms[i_lead], pnms[i_other]
                net0 = pa.get(nm0)
                if not net0 or net0 not in self.net_adjs:
                    continue
                if len(self.comp_by_pin.get(p0, ())) != 1 or p0 in self.label_pts:
                    continue
                if len(self.comp_by_pin.get(p1, ())) != 1 or p1 in self.label_pts:
                    continue
                adj0 = self.net_adjs[net0]
                nbrs0 = adj0.get(p0)
                if not nbrs0 or len(nbrs0) != 1:
                    continue
                k0 = next(iter(nbrs0))
                if _axis_of(k0, p0) == ax:
                    continue
                dx, dy = k0[0] - p0[0], k0[1] - p0[1]
                if abs(dx) + abs(dy) != 16:
                    continue
                # K0 must continue axially (genuinely a 1-step micro-elbow onto an axial wire)
                k0_nbrs = adj0.get(k0, set())
                if not any(_axis_of(nb, k0) == ax for nb in k0_nbrs if nb != p0):
                    continue
                if (
                    k0 in self.all_pin_pts
                    or k0 in self.label_pts
                    or _pt_in_ic_interior(k0[0], k0[1], self.ic_world_boxes)
                    or self.point_has_foreign_wire(k0, net0)
                ):
                    continue

                p1_new = (p1[0] + dx, p1[1] + dy)
                if (
                    p1_new in self.all_pin_pts
                    or p1_new in self.label_pts
                    or _pt_in_ic_interior(p1_new[0], p1_new[1], self.ic_world_boxes)
                ):
                    continue
                if not self._two_pin_body_span_clear(k0, p1_new, p0, p1):
                    continue

                net1 = pa.get(nm1)
                adj1 = self.net_adjs.get(net1) if net1 else None
                p1_mode = None
                p1_edge_nb: Optional[Tuple[int, int]] = None
                if not net1 or adj1 is None or p1 not in adj1:
                    if not self.point_has_foreign_wire(p1_new, net1 or f"__NC_{comp.id}_{nm1}"):
                        p1_mode = "unconnected"
                else:
                    if self.point_has_foreign_wire(p1_new, net1):
                        continue
                    nbrs1 = adj1.get(p1, set())
                    if len(nbrs1) == 1 and p1_new in nbrs1:
                        # Double micro-elbow: P1 also steps by the exact same (dx, dy) onto P1_new!
                        if len(adj1.get(p1_new, set())) >= 2:
                            p1_mode = "double_elbow"
                    elif nbrs1 and all(_axis_of(nb, p1) != ax for nb in nbrs1):
                        # P1 sits purely on a perpendicular rail; check if P1_new lies on an incident rail edge
                        for nb in nbrs1:
                            if ax == "V":
                                if nb[1] == p1[1] and min(p1[0], nb[0]) <= p1_new[0] <= max(p1[0], nb[0]) and p1_new != p1:
                                    p1_edge_nb = nb
                                    break
                            else:
                                if nb[0] == p1[0] and min(p1[1], nb[1]) <= p1_new[1] <= max(p1[1], nb[1]) and p1_new != p1:
                                    p1_edge_nb = nb
                                    break
                        if p1_edge_nb is not None:
                            if len(nbrs1) == 1:
                                p1_mode = "rail_trim"
                            elif len(nbrs1) == 2:
                                p1_mode = "rail_slide"

                if p1_mode is None:
                    continue

                # Commit the conflict-free +-16u transverse shift!
                self.remove_edge(adj0, p0, k0, net0)
                if p1_mode == "double_elbow" and adj1 is not None:
                    self.remove_edge(adj1, p1, p1_new, net1)
                elif p1_mode == "rail_trim" and adj1 is not None and p1_edge_nb is not None:
                    self.remove_edge(adj1, p1, p1_edge_nb, net1)
                    if p1_new != p1_edge_nb:
                        self.add_edge(adj1, p1_new, p1_edge_nb, net1)  # type: ignore[arg-type]
                elif p1_mode == "rail_slide" and adj1 is not None and p1_edge_nb is not None:
                    if p1_new != p1_edge_nb:
                        self.remove_edge(adj1, p1, p1_edge_nb, net1)
                        self.add_edge(adj1, p1, p1_new, net1)  # type: ignore[arg-type]
                        self.add_edge(adj1, p1_new, p1_edge_nb, net1)  # type: ignore[arg-type]

                # Update component position, pin maps, and body span index
                old_lo_x, old_hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
                old_lo_y, old_hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
                if ax == "H":
                    self.h_bodies_by_y[p0[1]] = [
                        b for b in self.h_bodies_by_y.get(p0[1], []) if b != (old_lo_x, old_hi_x)
                    ]
                    self.h_bodies_by_y[k0[1]].append((min(k0[0], p1_new[0]), max(k0[0], p1_new[0])))
                else:
                    self.v_bodies_by_x[p0[0]] = [
                        b for b in self.v_bodies_by_x.get(p0[0], []) if b != (old_lo_y, old_hi_y)
                    ]
                    self.v_bodies_by_x[k0[0]].append((min(k0[1], p1_new[1]), max(k0[1], p1_new[1])))
                if isinstance(self.two_pin_bodies, list):
                    for bi, (ba, bb) in enumerate(self.two_pin_bodies):
                        if (ba == p0 and bb == p1) or (ba == p1 and bb == p0):
                            self.two_pin_bodies[bi] = (k0, p1_new)
                            break

                comp.x = int(comp.x + dx)
                comp.y = int(comp.y + dy)
                for old_p, new_p, tn in ((p0, k0, net0), (p1, p1_new, net1)):
                    self.all_pin_pts.discard(old_p)
                    self.all_pin_pts.add(new_p)
                    self.comp_by_pin[old_p] = [c for c in self.comp_by_pin.get(old_p, []) if c is not comp]
                    self.comp_by_pin[new_p].append(comp)
                    if old_p in self.pin_out_axis:
                        self.pin_out_axis[new_p] = self.pin_out_axis.pop(old_p)
                    if old_p in self.pin_coord_to_tnet and not self.comp_by_pin[old_p]:
                        old_tn = self.pin_coord_to_tnet.pop(old_p)
                        self.wire_idx.remove_pin(old_p, old_tn)
                    if tn:
                        prev_tn = self.pin_coord_to_tnet.get(new_p)
                        if prev_tn != tn:
                            if prev_tn is not None:
                                self.wire_idx.remove_pin(new_p, prev_tn)
                            self.wire_idx.add_pin(new_p, tn)
                        self.pin_coord_to_tnet[new_p] = tn
                        if tn in tnet_to_pin_coords:
                            tnet_to_pin_coords[tn] = [new_p if p == old_p else p for p in tnet_to_pin_coords[tn]]
                    self.special_by_y[new_p[1]].append(new_p[0])
                    self.special_by_x[new_p[0]].append(new_p[1])

                changed = True
                applied = True
                break
            if applied:
                continue
        return changed

    def rebuild_wires(self) -> List[Tuple[int, int, int, int, str]]:
        """Maximal collinear wires per net, re-planarized at any newly created T-intersections."""
        rebuilt: List[Tuple[int, int, int, int, str]] = []
        for net_nm, adj in self.net_adjs.items():
            raw_segs = _reconstruct_maximal_wires(adj, net_nm)
            clean_adj, _ = _planarize_net_segments(
                [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in raw_segs],
                self.special_by_y,
                self.special_by_x,
                anchor_tol=0,
            )
            rebuilt.extend(_reconstruct_maximal_wires(clean_adj, net_nm))
        return rebuilt


def _straighten_pin_micro_elbows(
    accepted_wires: List[Tuple[int, int, int, int, str]],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    labels: List[NetLabelModel],
    ic_world_boxes: Sequence[Tuple[int, int, int, int]],
    two_pin_bodies: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]],
    pin_coord_to_tnet: Dict[Tuple[int, int], str],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
) -> List[Tuple[int, int, int, int, str]]:
    """
    Post-projection topology-preserving micro-elbow straightener:
      1. ext_port corner-snap: an ext_port on a 16u/32u stub ending at a wire corner K
         moves onto K (with its net label), removing the stub.
      2. Pin-attached <=32u L-elbows and Z-doglegs meeting a perpendicular same-net wire
         collapse into a single straight wire when strictly conflict-free.
    Mutates `components`, `labels`, `pin_coord_to_tnet` and `tnet_to_pin_coords` in place.
    """
    if not accepted_wires or not components:
        return accepted_wires
    st = _ElbowStraightener(
        accepted_wires, components, labels, ic_world_boxes, two_pin_bodies, pin_coord_to_tnet
    )
    changed = st.snap_ext_ports_to_corners(comp_pin_tnet, tnet_to_pin_coords, labels)
    changed = st.collapse_pin_elbows() or changed
    if st.shift_two_pin_off_axis_bodies(comp_pin_tnet, tnet_to_pin_coords):
        changed = True
        st.collapse_pin_elbows()
    if not changed:
        return accepted_wires
    return st.rebuild_wires()


@dataclass
class _ProjectedPinIndex:
    """Grid-space pin lookups built once components are placed."""
    pin_coord_to_tnet: Dict[Tuple[int, int], str] = field(default_factory=dict)
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    pins_by_y: Dict[int, List[Tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))
    pins_by_x: Dict[int, List[Tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))
    pin_coord_to_side: Dict[Tuple[int, int], str] = field(default_factory=dict)
    custom_connected_pin_coords: Dict[Tuple[int, int], str] = field(default_factory=dict)
    outward_pin_coords: Set[Tuple[int, int]] = field(default_factory=set)
    pin_coord_counts: Dict[Tuple[int, int], int] = field(default_factory=lambda: defaultdict(int))
    two_pin_bodies: List[Tuple[Tuple[int, int], Tuple[int, int]]] = field(default_factory=list)
    h_bodies_by_y: Dict[int, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))
    v_bodies_by_x: Dict[int, List[Tuple[int, int]]] = field(default_factory=lambda: defaultdict(list))


def _index_projected_pins(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> _ProjectedPinIndex:
    """Index world pins by coordinate / traced net / side and collect 2-pin body spans."""
    ix = _ProjectedPinIndex()
    for comp in components:
        pin_assign = comp_pin_tnet.get(comp.id, {})
        has_custom = bool(comp.custom_pins)
        is_tr = comp.type in _TRANSISTOR_TYPES
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        if len(wpins) == 2 or (comp.type in ("ind", "ind_tapped") and len(wpins) >= 2):
            p1_w = next((p for p in wpins if str(p.get("name")) == "1"), wpins[0])
            p2_w = next((p for p in wpins if str(p.get("name")) == "2"), wpins[1])
            px1, py1 = int(p1_w["x"]), int(p1_w["y"])
            px2, py2 = int(p2_w["x"]), int(p2_w["y"])
            ix.two_pin_bodies.append(((px1, py1), (px2, py2)))
            if py1 == py2:
                ix.h_bodies_by_y[py1].append((min(px1, px2), max(px1, px2)))
            elif px1 == px2:
                ix.v_bodies_by_x[px1].append((min(py1, py2), max(py1, py2)))

        tr_mx = sum(int(p["x"]) for p in wpins) / float(len(wpins)) if (is_tr and wpins) else 0.0
        tr_my = sum(int(p["y"]) for p in wpins) / float(len(wpins)) if (is_tr and wpins) else 0.0

        for wp in wpins:
            pt = (int(wp["x"]), int(wp["y"]))
            pname = wp["name"]
            if wp.get("connected", True) is not False:
                ix.pin_coord_counts[pt] += 1
            if wp.get("side") in ("T", "B", "L", "R"):
                ix.pin_coord_to_side[pt] = str(wp["side"])
                if is_tr:
                    ix.outward_pin_coords.add(pt)
            elif is_tr:
                dx_p, dy_p = pt[0] - tr_mx, pt[1] - tr_my
                tr_side = ("R" if dx_p >= 0 else "L") if abs(dx_p) >= abs(dy_p) else ("B" if dy_p >= 0 else "T")
                ix.pin_coord_to_side.setdefault(pt, tr_side)
                ix.outward_pin_coords.add(pt)
            if pname in pin_assign:
                tn = pin_assign[pname]
                ix.pin_coord_to_tnet[pt] = tn
                ix.tnet_to_pin_coords[tn].append(pt)
                if has_custom and wp.get("connected", True) is not False:
                    ix.custom_connected_pin_coords[pt] = tn
            else:
                tn = ix.pin_coord_to_tnet.setdefault(pt, f"__NC_{comp.id}_{pname}")
            ix.pins_by_y[pt[1]].append((pt[0], tn))
            ix.pins_by_x[pt[0]].append((pt[1], tn))
    return ix


def _assign_component_pin_nets(
    trace: GraphTraceResult,
    comp_elements: Sequence[DetectedElement],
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


def _project_segments_onto_grid(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pins: _ProjectedPinIndex,
    ic_world_boxes: List[IcObstacle],
    valid_proj_nets: Set[str],
) -> _GridWireIndex:
    """Project traced segments (longest first) onto the grid, clipped around IC boxes and 2-pin bodies."""
    wire_idx = _GridWireIndex(
        pins_by_y=pins.pins_by_y,
        pins_by_x=pins.pins_by_x,
        ic_world_boxes=ic_world_boxes,
        h_bodies_by_y=pins.h_bodies_by_y,
        v_bodies_by_x=pins.v_bodies_by_x,
    )
    for s in sorted(trace.traced_segments, key=lambda seg: -math.hypot(seg.x2 - seg.x1, seg.y2 - seg.y1)):
        net_name = s.net_name
        if components and net_name not in valid_proj_nets:
            continue
        gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
        if gx1 == gx2 and gy1 == gy2:
            continue
        for icx1, icy1, icx2, icy2 in _clip_seg_outside_ic_boxes(gx1, gy1, gx2, gy2, ic_world_boxes):
            for cx1, cy1, cx2, cy2 in _clip_seg_outside_2pin_bodies(
                icx1, icy1, icx2, icy2, pins.h_bodies_by_y, pins.v_bodies_by_x
            ):
                if wire_idx.try_add(cx1, cy1, cx2, cy2, net_name):
                    continue
                # Retry with one or both ends pulled in by one grid step
                is_h = cy1 == cy2
                if is_h or cx1 == cx2:
                    lo, hi = (min(cx1, cx2), max(cx1, cx2)) if is_h else (min(cy1, cy2), max(cy1, cy2))
                    for d_lo, d_hi in ((16, 0), (0, 16), (16, 16)):
                        if hi - d_hi > lo + d_lo:
                            seg = (lo + d_lo, cy1, hi - d_hi, cy1) if is_h else (cx1, lo + d_lo, cx1, hi - d_hi)
                            if wire_idx.try_add(*seg, net_name):
                                break
    return wire_idx


class _LabelEmitter:
    """Deduplicating NetLabelModel factory (one label per (name, grid point))."""

    def __init__(self) -> None:
        self.labels: List[NetLabelModel] = []
        self.placed_keys: Set[Tuple[str, int, int]] = set()
        self.next_id = 1

    def add(self, name: str, x: int, y: int) -> Optional[str]:
        gx, gy = snap_to_grid(x), snap_to_grid(y)
        key = (name, gx, gy)
        if key in self.placed_keys:
            return None
        lid = f"lbl{self.next_id}"
        self.next_id += 1
        self.labels.append(NetLabelModel(id=lid, name=name, x=gx, y=gy))
        self.placed_keys.add(key)
        return lid

    def reset(self, labels: List[NetLabelModel]) -> None:
        """Adopt a new label list (ids keep counting up)."""
        self.labels = labels
        self.placed_keys = {(l.name, int(l.x), int(l.y)) for l in labels}


def _emit_ground_labels(
    trace: GraphTraceResult,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """GND "0" label per valid ground symbol, snapped onto a nearby ground wire end or pin."""
    gnd_wires = wire_idx.wires_by_net.get("0", [])
    for g in trace.valid_gnd_elements:
        port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
        if port is None and g.ports:
            port = g.ports[0]
        gx, gy = (
            px_to_sch(float(port["x"]), float(port["y"]))
            if port and "x" in port and "y" in port
            else px_to_sch(g.cx, float(g.bbox[1]))
        )
        best_pt = (gx, gy)
        if not wire_idx.point_on_wire(best_pt, "0"):
            best_d = 64.0
            for x1, y1, x2, y2 in gnd_wires:
                for pt in ((x1, y1), (x2, y2)):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
            if not wire_idx.point_on_wire(best_pt, "0"):
                for pt in pins.tnet_to_pin_coords.get("0", []):
                    d = math.hypot(pt[0] - gx, pt[1] - gy)
                    if d < best_d:
                        best_d = d
                        best_pt = pt
        if pins.pin_coord_to_tnet.get(best_pt, "0") == "0" and not wire_idx.point_has_foreign(best_pt, "0"):
            emitter.add("0", best_pt[0], best_pt[1])
        elif wire_idx.point_on_wire((gx, gy + 16), "0"):
            emitter.add("0", gx, gy + 16)


def _snap_flag_label_point(
    lx: int,
    ly: int,
    target_tnet: Optional[str],
    is_ext: bool,
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
) -> Tuple[int, int]:
    """Snap a flag label onto its net's nearest wire end (dangling ends preferred for ext ports) or pin."""
    cand_wires = wire_idx.wires_by_net.get(target_tnet, []) if target_tnet is not None else []
    best_pt = (lx, ly)
    if wire_idx.point_on_wire(best_pt, target_tnet):
        return best_pt
    ep_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    for x1, y1, x2, y2 in cand_wires:
        ep_counts[(x1, y1)] += 1
        ep_counts[(x2, y2)] += 1
    max_snap = 96.0 if (is_ext or target_tnet in valid_proj_nets) else 64.0
    best_score = max_snap
    for x1, y1, x2, y2 in cand_wires:
        for pt in ((x1, y1), (x2, y2)):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d >= max_snap:
                continue
            sc = d - (14.0 if (is_ext and ep_counts[pt] == 1) else 0.0)
            if sc < best_score:
                best_score = sc
                best_pt = pt
    if best_pt == (lx, ly) and target_tnet is not None:
        for pt in pins.tnet_to_pin_coords.get(target_tnet, ()):
            d = math.hypot(pt[0] - lx, pt[1] - ly)
            if d < best_score:
                best_score = d
                best_pt = pt
    # External ports: extend the wire straight out to the flag position when possible
    if is_ext and best_pt != (lx, ly) and target_tnet is not None and not wire_idx.point_on_wire((lx, ly), target_tnet):
        if (lx == best_pt[0] or ly == best_pt[1]) and abs(lx - best_pt[0]) + abs(ly - best_pt[1]) <= 48:
            if wire_idx.try_add(best_pt[0], best_pt[1], lx, ly, target_tnet):
                best_pt = (lx, ly)
    return best_pt


def _emit_net_flag_labels(
    trace: GraphTraceResult,
    components: Sequence[ComponentModel],
    all_net_flags: Sequence[Dict[str, Any]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    ocr_tokens: List[AnnotatedTextToken],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    valid_proj_nets: Set[str],
    wire_idx: _GridWireIndex,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """
    Labels for OCR net flags and external edge ports on component-anchored nets.
    External-port labels anchor onto matching wired `ext_port` pins.
    """
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    ext_port_pin_locs: List[Tuple[int, int, str]] = [
        (int(c.x), int(c.y), comp_pin_tnet.get(c.id, {}).get("1", ""))
        for c in components
        if c.type == "ext_port"
    ]
    used_non_global_flag_names: Set[str] = set()
    for nf_idx, nf in enumerate(all_net_flags):
        lx, ly = px_to_sch(float(nf["cx"]), float(nf["cy"]))
        lname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_glob = _is_global_rail_flag_name(lname, bool(nf.get("is_ground")))
        is_ext = bool(nf.get("is_external_port"))
        target_tnet = trace.flag_to_net.get(nf_idx)

        if is_ext and ext_port_pin_locs:
            near_eps = [
                (math.hypot(ex - lx, ey - ly), ex, ey, enet)
                for ex, ey, enet in ext_port_pin_locs
                if (target_tnet is None or not enet or enet == target_tnet)
                and math.hypot(ex - lx, ey - ly) <= 64.0
            ]
            if near_eps:
                near_eps.sort(key=lambda it: it[0])
                lx, ly = near_eps[0][1], near_eps[0][2]
                if target_tnet is None and near_eps[0][3]:
                    target_tnet = near_eps[0][3]

        if components and (target_tnet is None or target_tnet not in valid_proj_nets):
            if (lx, ly) not in pin_coord_to_tnet or pin_coord_to_tnet[(lx, ly)].startswith("__NC_"):
                continue

        if not is_glob:
            if lname.upper() in used_non_global_flag_names:
                continue
            used_non_global_flag_names.add(lname.upper())

        best_pt = _snap_flag_label_point(lx, ly, target_tnet, is_ext, valid_proj_nets, wire_idx, pins)

        collides_foreign = (
            target_tnet is not None
            and (
                (best_pt in pin_coord_to_tnet and pin_coord_to_tnet[best_pt] != target_tnet)
                or wire_idx.point_has_foreign(best_pt, target_tnet)
            )
        )
        if collides_foreign:
            best_pt = (lx, ly)
            if wire_idx.point_on_wire(best_pt, None) or best_pt in pin_coord_to_tnet:
                continue

        lid = emitter.add(lname, best_pt[0], best_pt[1])
        if lid is not None:
            for tok in ocr_tokens:
                if (
                    tok.role == "net"
                    and tok.assigned_element_id is None
                    and abs(tok.cx - float(nf["cx"])) <= 1.5
                    and abs(tok.cy - float(nf["cy"])) <= 1.5
                ):
                    tok.assigned_element_id = lid
                    break


def _seam_anchor_points(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]],
) -> Set[Tuple[int, int]]:
    if seam_sch_bounds is None:
        return set()
    sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
    out: Set[Tuple[int, int]] = set()
    for x1, y1, x2, y2, _ in accepted_wires:
        for px, py in ((x1, y1), (x2, y2)):
            if (
                (sx_lo is not None and px <= sx_lo)
                or (sx_hi is not None and px >= sx_hi)
                or (sy_lo is not None and py <= sy_lo)
                or (sy_hi is not None and py >= sy_hi)
            ):
                out.add((px, py))
    return out


def _trim_and_enforce_connected(
    accepted_wires: List[Tuple[int, int, int, int, str]],
    labels: List[NetLabelModel],
    components: Sequence[ComponentModel],
    pins: _ProjectedPinIndex,
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[NetLabelModel]]:
    """Trim overshoot stubs past junctions/corners, then enforce the component-anchored wire invariant."""
    pin_coord_to_tnet = pins.pin_coord_to_tnet
    real_comp_pins: Set[Tuple[int, int]] = {
        pt for pt, tn in pin_coord_to_tnet.items() if not tn.startswith("__NC_")
    }
    seam_anchors = _seam_anchor_points(accepted_wires, seam_sch_bounds)
    protected_points: Set[Tuple[int, int]] = set(pin_coord_to_tnet.keys()) | {
        (int(lbl.x), int(lbl.y)) for lbl in labels
    } | seam_anchors
    accepted_wires = _trim_junction_overshoot_stubs(
        accepted_wires,
        protected_points,
        two_pin_bodies=pins.two_pin_bodies,
        pin_points=set(pin_coord_to_tnet.keys()),
    )
    seam_anchors = _seam_anchor_points(accepted_wires, seam_sch_bounds)
    return enforce_strictly_connected_wires(
        accepted_wires,
        comp_pin_points=real_comp_pins if components else set(),
        labels=labels,
        require_component_anchor=bool(components),
        extra_anchors=seam_anchors or None,
    )


def _drop_net_merging_labels(
    components: Sequence[ComponentModel],
    sch_wires: List[WireModel],
    sch_junctions: List[JunctionModel],
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> Dict[Tuple[int, int], str]:
    """
    Remove labels that short distinct traced nets together in the schematic topology.
    Returns the (possibly recomputed) point -> topology net map.
    """
    labels = emitter.labels
    point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, labels)
    topo_net_to_tnets: Dict[str, Set[str]] = defaultdict(set)
    for pt, tn in pins.pin_coord_to_tnet.items():
        if not tn.startswith("__NC_"):
            t_net = point_to_net.get(pt)
            if t_net is not None:
                topo_net_to_tnets[t_net].add(tn)

    merged_topo_nets = {k for k, v in topo_net_to_tnets.items() if len(v) > 1}
    if merged_topo_nets:
        bad_lbl_ids = {
            l.id
            for l in labels
            if point_to_net.get((int(l.x), int(l.y))) in merged_topo_nets
            and pins.pin_coord_to_tnet.get((int(l.x), int(l.y))) not in (None, l.name)
        }
        if bad_lbl_ids:
            emitter.reset([l for l in labels if l.id not in bad_lbl_ids])
            point_to_net = _fast_indexed_point_to_net(components, sch_wires, sch_junctions, emitter.labels)
    return point_to_net


def _choose_emit_net_names(
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    labels: Sequence[NetLabelModel],
    point_to_net: Dict[Tuple[int, int], str],
) -> Tuple[Dict[str, str], int]:
    """
    Label name per traced net that needs one; auto/conflicting names become NETnnn.
    Returns (traced net -> emitted name, next NETnnn index).
    """
    existing_label_names = {l.name for l in labels}
    tnet_to_emit_name: Dict[str, str] = {}
    safe_idx = 1
    for tnet, pcoords in sorted(tnet_to_pin_coords.items()):
        if tnet == "0":
            tnet_to_emit_name[tnet] = "0"
            continue
        if len(set(pcoords)) < 2 and tnet not in existing_label_names:
            continue
        cand_name = tnet
        conflict_lbl = bool(re.fullmatch(r"N\d{3,}", cand_name))
        if not conflict_lbl:
            my_topo_nets = {point_to_net.get(pt) for pt in pcoords}
            for l in labels:
                if l.name == cand_name and point_to_net.get((int(l.x), int(l.y))) not in my_topo_nets:
                    conflict_lbl = True
                    break
        if conflict_lbl:
            while (
                f"NET{safe_idx:03d}" in existing_label_names
                or f"NET{safe_idx:03d}" in tnet_to_emit_name.values()
            ):
                safe_idx += 1
            cand_name = f"NET{safe_idx:03d}"
        tnet_to_emit_name[tnet] = cand_name
    return tnet_to_emit_name, safe_idx


def _label_split_net_clusters(
    tnet_to_emit_name: Dict[str, str],
    tnet_to_pin_coords: Dict[str, List[Tuple[int, int]]],
    point_to_net: Dict[Tuple[int, int], str],
    emitter: _LabelEmitter,
) -> None:
    """Rejoin traced nets split across several topology clusters (and ground) with labels."""
    for tnet, emit_name in tnet_to_emit_name.items():
        pcoords = sorted(set(tnet_to_pin_coords[tnet]))
        if not pcoords:
            continue
        by_topo_cluster: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for pt in pcoords:
            by_topo_cluster[point_to_net.get(pt, f"__solo_{pt}")].append(pt)
        if emit_name == "0" or len(by_topo_cluster) > 1:
            for cluster_net, pts_in_c in by_topo_cluster.items():
                if emit_name == "0" and cluster_net == "0":
                    continue
                if cluster_net == emit_name and len(by_topo_cluster) == 1:
                    continue
                emitter.add(emit_name, pts_in_c[0][0], pts_in_c[0][1])


def _label_floating_custom_pins(
    accepted_wires: Sequence[Tuple[int, int, int, int, str]],
    tnet_to_emit_name: Dict[str, str],
    safe_idx: int,
    pins: _ProjectedPinIndex,
    emitter: _LabelEmitter,
) -> None:
    """Guarantee no connected custom IC / tapped-coil pin is left floating (labels pin + nearest wire end)."""
    final_h_by_y: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    final_v_by_x: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    final_wires_by_net: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for x1, y1, x2, y2, wn in accepted_wires:
        if y1 == y2:
            final_h_by_y[y1].append((min(x1, x2), max(x1, x2)))
        elif x1 == x2:
            final_v_by_x[x1].append((min(y1, y2), max(y1, y2)))
        final_wires_by_net[wn].append((x1, y1))
        final_wires_by_net[wn].append((x2, y2))

    def _pt_on_final_wire(pt_c: Tuple[int, int]) -> bool:
        px_c, py_c = pt_c
        return any(lo - 2 <= px_c <= hi + 2 for lo, hi in final_h_by_y.get(py_c, ())) or any(
            lo - 2 <= py_c <= hi + 2 for lo, hi in final_v_by_x.get(px_c, ())
        )

    labels = emitter.labels
    lbl_pts_now: Set[Tuple[int, int]] = {(int(l.x), int(l.y)) for l in labels}
    used_lbl_names_now: Set[str] = {l.name for l in labels} | set(tnet_to_emit_name.values())
    for pt, tnet in sorted(pins.custom_connected_pin_coords.items()):
        if _pt_on_final_wire(pt) or (pt in lbl_pts_now) or (pins.pin_coord_counts.get(pt, 0) > 1):
            continue
        emit_name = tnet_to_emit_name.get(tnet)
        if not emit_name:
            if tnet == "0":
                emit_name = "0"
            elif (not re.fullmatch(r"N\d{3,}", tnet)) and (tnet not in used_lbl_names_now):
                emit_name = tnet
            else:
                while f"NET{safe_idx:03d}" in used_lbl_names_now:
                    safe_idx += 1
                emit_name = f"NET{safe_idx:03d}"
            tnet_to_emit_name[tnet] = emit_name
            used_lbl_names_now.add(emit_name)
        if emitter.add(emit_name, pt[0], pt[1]) is not None:
            lbl_pts_now.add(pt)
        net_wire_pts = final_wires_by_net.get(tnet)
        if net_wire_pts:
            near_wpt = min(net_wire_pts, key=lambda q: math.hypot(q[0] - pt[0], q[1] - pt[1]))
            if pins.pin_coord_to_tnet.get(near_wpt, tnet) == tnet:
                if emitter.add(emit_name, near_wpt[0], near_wpt[1]) is not None:
                    lbl_pts_now.add(near_wpt)

