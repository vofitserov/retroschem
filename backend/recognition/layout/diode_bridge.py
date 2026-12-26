"""Canonical planar 2x2 CAD layout for detected full-wave diode bridges and parallel snubber caps.

Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Bridge Rectifier Placement).
Layer 1 helper used by ``backend.recognition.layout.placement``:
  - Detects 4-diode full-wave bridges by exact electrical topology
    (``dc_pos`` on 2 cathodes, ``dc_neg`` on 2 anodes, ``ac1`` & ``ac2`` each on 1 anode + 1 cathode)
    paired with spatial proximity so unrelated diodes on large sheets never combine.
  - Pairs optional parallel snubber capacitors (``cap`` sharing the exact 2 nets of a bridge diode).
  - Determines whether the scanned diamond has horizontal DC / vertical AC ports or vice versa,
    preserving the exact 4 cardinal exit sides (Top, Bottom, Left, Right) of the original scan.
  - Places all 4 diodes with uniform LTspice-native orthogonal orientation (``R90``/``R270`` or
    ``R0``/``R180``) in a compact, zero-crossing 2x2 planar grid, placing any parallel snubber
    capacitors directly alongside their paired diodes and pruning staircased internal diagonal
    guide segments inside the bridge envelope so Stage 6 A* routes razor-sharp straight rails.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.models import ComponentModel
from backend.recognition.core.types import Element
from backend.recognition.wires.body_masks import _is_diagonal_element
from backend.recognition.wires.schema import GraphTraceResult
from backend.vintage_library import GRID_SIZE, get_world_pins, snap_to_grid


SchPt = Tuple[int, int]


@dataclass
class DiodeBridgeGroup:
    """Detected 4-diode full-wave rectifier bridge and optional parallel snubber capacitors."""

    bridge_id: str
    dc_pos_net: str
    dc_neg_net: str
    ac1_net: str
    ac2_net: str
    # Component indices in `components` / `comp_elements` for the 4 canonical slots:
    #   d_p1: ac1 -> dc_pos,  d_p2: ac2 -> dc_pos
    #   d_n1: dc_neg -> ac1,  d_n2: dc_neg -> ac2
    d_p1: int
    d_p2: int
    d_n1: int
    d_n2: int
    # Optional parallel snubber capacitor index for each of the 4 diode indices above
    snubber_by_diode: Dict[int, int] = field(default_factory=dict)

    @property
    def diode_indices(self) -> Tuple[int, int, int, int]:
        return (self.d_p1, self.d_p2, self.d_n1, self.d_n2)

    @property
    def all_indices(self) -> Set[int]:
        return set(self.diode_indices) | set(self.snubber_by_diode.values())


def _is_orthogonal_clean_bridge(
    group: DiodeBridgeGroup,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
) -> bool:
    """Return True if a bridge is already drawn cleanly orthogonally with uniform axis and no overlaps."""
    d_idxs = group.diode_indices
    if any(_is_diagonal_element(comp_elements[i]) for i in d_idxs):
        return False

    # Check if all 4 diodes share the same axis (all H or all V) and consistent polarity direction
    rots = {(components[i].rotation or "R0").upper() for i in d_idxs}
    h_rots = {"R90", "R270", "M90", "M270"}
    v_rots = {"R0", "R180", "M0", "M180"}
    if not (rots <= h_rots or rots <= v_rots):
        return False

    # Check for any overlapping body bboxes among bridge members in schematic_grid
    all_idxs = list(group.all_indices)
    boxes: List[Tuple[int, int, int, int]] = []
    for idx in all_idxs:
        c = components[idx]
        wps = get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins)
        if len(wps) != 2:
            return False
        x0 = min(int(wps[0]["x"]), int(wps[1]["x"]))
        x1 = max(int(wps[0]["x"]), int(wps[1]["x"]))
        y0 = min(int(wps[0]["y"]), int(wps[1]["y"]))
        y1 = max(int(wps[0]["y"]), int(wps[1]["y"]))
        if x0 == x1:
            boxes.append((x0 - 12, y0 + 4, x1 + 12, y1 - 4))
        else:
            boxes.append((x0 + 4, y0 - 12, x1 - 4, y1 + 12))
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1:
                return False
    return True


def find_diode_bridges(
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> List[DiodeBridgeGroup]:
    """Identify spatially clustered 4-diode full-wave rectifier bridges and paired snubber capacitors.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Bridge Rectifier Placement).
    Inputs: ``comp_elements`` (``work_px``), ``components`` (``schematic_grid`` 16u), and
        ``comp_pin_tnet`` mapping ``comp.id -> {pin_name: net_name}``.
    Outputs: Disjoint list of ``DiodeBridgeGroup`` instances requiring canonical planar layout.
    """
    diode_nets: Dict[int, Tuple[str, str]] = {}  # idx -> (net_a, net_k)
    by_k: Dict[str, List[int]] = defaultdict(list)
    by_a: Dict[str, List[int]] = defaultdict(list)

    for idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type not in ("diode", "zener") or comp.custom_pins:
            continue
        if (comp.annotations or {}).get("magnetic_group_id"):
            continue
        pa = comp_pin_tnet.get(comp.id, {})
        na = pa.get("A")
        nk = pa.get("K")
        if not na or not nk or na == nk:
            continue
        diode_nets[idx] = (na, nk)
        by_k[nk].append(idx)
        by_a[na].append(idx)

    if len(diode_nets) < 4:
        return []

    # Enumerate candidate 4-diode full-wave bridges ordered by tightest spatial diameter
    candidates: List[Tuple[float, str, str, str, str, int, int, int, int]] = []
    for dc_pos, k_diodes in by_k.items():
        if len(k_diodes) < 2:
            continue
        for i in range(len(k_diodes)):
            d_p1 = k_diodes[i]
            ac1 = diode_nets[d_p1][0]
            if ac1 == dc_pos:
                continue
            for j in range(i + 1, len(k_diodes)):
                d_p2 = k_diodes[j]
                ac2 = diode_nets[d_p2][0]
                if ac2 == dc_pos or ac2 == ac1:
                    continue
                # Find diodes with cathode on ac1 and ac2 sharing the same anode (dc_neg)
                cand_n1 = [d for d in by_k.get(ac1, ()) if d not in (d_p1, d_p2)]
                cand_n2 = [d for d in by_k.get(ac2, ()) if d not in (d_p1, d_p2)]
                for d_n1 in cand_n1:
                    dc_neg = diode_nets[d_n1][0]
                    if dc_neg in (dc_pos, ac1, ac2):
                        continue
                    for d_n2 in cand_n2:
                        if d_n2 == d_n1 or diode_nets[d_n2][0] != dc_neg:
                            continue
                        quad = (d_p1, d_p2, d_n1, d_n2)
                        dims = sorted(
                            float(max(comp_elements[q].bbox[2], comp_elements[q].bbox[3]))
                            for q in quad
                        )
                        med_dim = max(18.0, dims[1])
                        max_pair_d = max(
                            math.hypot(
                                comp_elements[qa].cx - comp_elements[qb].cx,
                                comp_elements[qa].cy - comp_elements[qb].cy,
                            )
                            for qa in quad
                            for qb in quad
                        )
                        if max_pair_d <= 7.0 * med_dim:
                            candidates.append(
                                (max_pair_d, dc_pos, dc_neg, ac1, ac2, d_p1, d_p2, d_n1, d_n2)
                            )

    if not candidates:
        return []

    candidates.sort(key=lambda item: item[0])
    used_diodes: Set[int] = set()
    used_caps: Set[int] = set()
    groups: List[DiodeBridgeGroup] = []

    for max_pair_d, dc_pos, dc_neg, ac1, ac2, d_p1, d_p2, d_n1, d_n2 in candidates:
        quad = (d_p1, d_p2, d_n1, d_n2)
        if any(q in used_diodes for q in quad):
            continue
        cx_b = sum(comp_elements[q].cx for q in quad) / 4.0
        cy_b = sum(comp_elements[q].cy for q in quad) / 4.0
        med_dim = sorted(float(max(comp_elements[q].bbox[2], comp_elements[q].bbox[3])) for q in quad)[1]
        cap_search_r = max(1.0 * max_pair_d + 2.0 * med_dim, 3.0 * med_dim)

        snubber_by_diode: Dict[int, int] = {}
        for d_idx in quad:
            target_pair = frozenset(diode_nets[d_idx])
            best_cap: Optional[Tuple[float, int]] = None
            for c_idx, (cel, ccomp) in enumerate(zip(comp_elements, components)):
                if c_idx in used_caps or ccomp.type != "cap" or ccomp.custom_pins:
                    continue
                if (ccomp.annotations or {}).get("magnetic_group_id"):
                    continue
                cpa = comp_pin_tnet.get(ccomp.id, {})
                cn1, cn2 = cpa.get("1"), cpa.get("2")
                if not cn1 or not cn2 or frozenset((cn1, cn2)) != target_pair:
                    continue
                if math.hypot(cel.cx - cx_b, cel.cy - cy_b) > cap_search_r:
                    continue
                d_to_diode = math.hypot(cel.cx - comp_elements[d_idx].cx, cel.cy - comp_elements[d_idx].cy)
                if best_cap is None or d_to_diode < best_cap[0]:
                    best_cap = (d_to_diode, c_idx)
            if best_cap is not None:
                snubber_by_diode[d_idx] = best_cap[1]

        group = DiodeBridgeGroup(
            bridge_id=f"bridge_{len(groups) + 1}",
            dc_pos_net=dc_pos,
            dc_neg_net=dc_neg,
            ac1_net=ac1,
            ac2_net=ac2,
            d_p1=d_p1,
            d_p2=d_p2,
            d_n1=d_n1,
            d_n2=d_n2,
            snubber_by_diode=snubber_by_diode,
        )
        if _is_orthogonal_clean_bridge(group, comp_elements, components):
            continue

        used_diodes.update(quad)
        used_caps.update(snubber_by_diode.values())
        groups.append(group)

    return groups


def _net_vertex_pos_px(
    net_name: str,
    diode_indices: Sequence[int],
    trace: GraphTraceResult,
    comp_elements: Sequence[Element],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    components: Sequence[ComponentModel],
) -> Tuple[float, float]:
    """Estimate a bridge terminal node's position in ``work_px`` from its attached diode pins."""
    pts: List[Tuple[float, float]] = []
    for d_idx in diode_indices:
        el = comp_elements[d_idx]
        comp = components[d_idx]
        pa = comp_pin_tnet.get(comp.id, {})
        # Prefer actual keypoint pin position matching this net's A/K role
        role = "anode" if pa.get("A") == net_name else ("cathode" if pa.get("K") == net_name else None)
        found = False
        if role is not None:
            for p in (el.pins or ()):
                if str(p.name or "").lower() == role and p.x is not None and p.y is not None:
                    pts.append((float(p.x), float(p.y)))
                    found = True
                    break
        if not found:
            for t in trace.comp_touches.get(d_idx, ()):
                if t.net_name == net_name:
                    pts.append((float(t.x), float(t.y)))
                    found = True
                    break
        if not found:
            pts.append((float(el.cx), float(el.cy)))
    return (
        sum(p[0] for p in pts) / max(1, len(pts)),
        sum(p[1] for p in pts) / max(1, len(pts)),
    )


def _place_2pin_exact(
    comp: ComponentModel,
    el: Element,
    rotation: str,
    pin0_target: SchPt,
) -> None:
    """Position a standard 2-pin symbol with ``rotation`` so its first world pin lands on ``pin0_target``."""
    rot_u = rotation.upper()
    ref_pins = get_world_pins(comp.type, 0, 0, rot_u, custom_pins=comp.custom_pins)
    tx0, ty0 = int(ref_pins[0]["x"]), int(ref_pins[0]["y"])
    comp.x = int(pin0_target[0] - tx0)
    comp.y = int(pin0_target[1] - ty0)
    comp.rotation = rot_u
    el.rotation = rot_u


def _external_rail_coord(
    net_name: str,
    want_horiz: bool,
    bridge_box_sch: Tuple[int, int, int, int],
    trace: GraphTraceResult,
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
) -> Optional[int]:
    """Find the dominant external H or V wire track coordinate for a bridge terminal net."""
    bx0, by0, bx1, by1 = bridge_box_sch
    votes: Dict[int, float] = defaultdict(float)
    for s in trace.traced_segments:
        if s.net_name != net_name:
            continue
        seg = seg_grid_map.get(s.id)
        if seg is None:
            continue
        gx1, gy1, gx2, gy2 = seg
        # Ignore tiny segments strictly inside the bridge interior
        in1 = (bx0 < gx1 < bx1) and (by0 < gy1 < by1)
        in2 = (bx0 < gx2 < bx1) and (by0 < gy2 < by1)
        if in1 and in2:
            continue
        if want_horiz and gy1 == gy2 and gx1 != gx2:
            votes[gy1] += abs(gx2 - gx1)
        elif (not want_horiz) and gx1 == gx2 and gy1 != gy2:
            votes[gx1] += abs(gy2 - gy1)
    if not votes:
        return None
    return max(votes.keys(), key=lambda c: votes[c])


def _prune_internal_bridge_tracks(
    bridge_nets: Set[str],
    env_box: Tuple[int, int, int, int],
    trace: GraphTraceResult,
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
) -> None:
    """Neutralize staircased diagonal guide segments strictly inside a canonicalized bridge box."""
    x0, y0, x1, y1 = env_box
    for s in trace.traced_segments:
        if s.net_name not in bridge_nets:
            continue
        seg = seg_grid_map.get(s.id)
        if seg is None:
            continue
        gx1, gy1, gx2, gy2 = seg
        if x0 <= gx1 <= x1 and y0 <= gy1 <= y1 and x0 <= gx2 <= x1 and y0 <= gy2 <= y1:
            # Degenerate segment is skipped cleanly by `_collect_corridors_and_seam_anchors`
            seg_grid_map[s.id] = (gx1, gy1, gx1, gy1)


def _place_horizontal_dc_bridge(
    group: DiodeBridgeGroup,
    xc: int,
    yc: int,
    dc_pos_on_left: bool,
    ac_top_net: str,
    ac_bot_net: str,
    d_tl: int,
    d_tr: int,
    d_bl: int,
    d_br: int,
    cap_off: int,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Tuple[int, int, int, int]:
    """Place a horizontal-DC (2x2 horizontal diodes + parallel caps above/below) bridge around ``(xc, yc)``."""
    left_dc = group.dc_pos_net if dc_pos_on_left else group.dc_neg_net
    right_dc = group.dc_neg_net if dc_pos_on_left else group.dc_pos_net
    diode_rot = "R90" if dc_pos_on_left else "R270"

    # Top and bottom diode rows: 80u separation when snubber caps are present (giving room for
    # inner diode labels without crowding), else 64u.
    has_top_cap = (d_tl in group.snubber_by_diode) or (d_tr in group.snubber_by_diode)
    has_bot_cap = (d_bl in group.snubber_by_diode) or (d_br in group.snubber_by_diode)
    has_caps = has_top_cap or has_bot_cap
    y_d_top = yc - 32
    y_d_bot = yc + (48 if has_caps else 32)
    y_c_top = y_d_top - cap_off
    y_c_bot = y_d_bot + cap_off

    # Diode pin 0 is Anode ("A"):
    #   R90  (pointing Left):  A on right (x_left + 64), K on left (x_left)
    #   R270 (pointing Right): A on left (x_left),       K on right (x_left + 64)
    def _diode_a_x(x_left: int) -> int:
        return x_left + 64 if diode_rot == "R90" else x_left

    def _set_label_side(idx: int, side: str) -> None:
        c = components[idx]
        if c.annotations is None:
            c.annotations = {}
        c.annotations["label_side"] = side
        comp_elements[idx].extras["label_side"] = side

    placements = (
        (d_tl, xc - 64, y_d_top, left_dc, ac_top_net, y_c_top, True),
        (d_tr, xc,      y_d_top, ac_top_net, right_dc, y_c_top, True),
        (d_bl, xc - 64, y_d_bot, left_dc, ac_bot_net, y_c_bot, False),
        (d_br, xc,      y_d_bot, ac_bot_net, right_dc, y_c_bot, False),
    )
    for d_idx, x_left, y_row, net_l, net_r, y_cap, is_top in placements:
        _place_2pin_exact(components[d_idx], comp_elements[d_idx], diode_rot, (_diode_a_x(x_left), y_row))
        cap_idx = group.snubber_by_diode.get(d_idx)
        if cap_idx is not None:
            # Horizontal cap R270: pin "1" on left (x_left), pin "2" on right (x_left + 64)
            _place_2pin_exact(components[cap_idx], comp_elements[cap_idx], "R270", (x_left, y_cap))
            comp_pin_tnet[components[cap_idx].id] = {"1": net_l, "2": net_r}
            if is_top:
                _set_label_side(cap_idx, "top")
                _set_label_side(d_idx, "bottom")
            else:
                _set_label_side(d_idx, "top")
                _set_label_side(cap_idx, "bottom")

    top_y = (y_c_top - 16) if has_top_cap else (y_d_top - 16)
    bot_y = (y_c_bot + 16) if has_bot_cap else (y_d_bot + 16)
    return (xc - 64, top_y, xc + 64, bot_y)


def _place_vertical_dc_bridge(
    group: DiodeBridgeGroup,
    xc: int,
    yc: int,
    dc_pos_on_top: bool,
    ac_left_net: str,
    ac_right_net: str,
    d_tl: int,
    d_bl: int,
    d_tr: int,
    d_br: int,
    cap_off: int,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Tuple[int, int, int, int]:
    """Place a vertical-DC (2x2 vertical diodes + parallel caps left/right) bridge around ``(xc, yc)``."""
    top_dc = group.dc_pos_net if dc_pos_on_top else group.dc_neg_net
    bot_dc = group.dc_neg_net if dc_pos_on_top else group.dc_pos_net
    diode_rot = "R180" if dc_pos_on_top else "R0"

    has_left_cap = (d_tl in group.snubber_by_diode) or (d_bl in group.snubber_by_diode)
    has_right_cap = (d_tr in group.snubber_by_diode) or (d_br in group.snubber_by_diode)
    has_caps = has_left_cap or has_right_cap
    x_d_left = xc - 32
    x_d_right = xc + (48 if has_caps else 32)
    x_c_left = x_d_left - cap_off
    x_c_right = x_d_right + cap_off

    # Diode pin 0 is Anode ("A"):
    #   R180 (pointing Up):   A on bottom (y_top + 64), K on top (y_top)
    #   R0   (pointing Down): A on top (y_top),         K on bottom (y_top + 64)
    def _diode_a_y(y_top: int) -> int:
        return y_top + 64 if diode_rot == "R180" else y_top

    def _set_label_side(idx: int, side: str) -> None:
        c = components[idx]
        if c.annotations is None:
            c.annotations = {}
        c.annotations["label_side"] = side
        comp_elements[idx].extras["label_side"] = side

    placements = (
        (d_tl, x_d_left,  yc - 64, top_dc, ac_left_net, x_c_left, True),
        (d_bl, x_d_left,  yc,      ac_left_net, bot_dc, x_c_left, True),
        (d_tr, x_d_right, yc - 64, top_dc, ac_right_net, x_c_right, False),
        (d_br, x_d_right, yc,      ac_right_net, bot_dc, x_c_right, False),
    )
    for d_idx, x_col, y_top, net_t, net_b, x_cap, is_left in placements:
        _place_2pin_exact(components[d_idx], comp_elements[d_idx], diode_rot, (x_col, _diode_a_y(y_top)))
        cap_idx = group.snubber_by_diode.get(d_idx)
        if cap_idx is not None:
            # Vertical cap R0: pin "1" on top (y_top), pin "2" on bottom (y_top + 64)
            _place_2pin_exact(components[cap_idx], comp_elements[cap_idx], "R0", (x_cap, y_top))
            comp_pin_tnet[components[cap_idx].id] = {"1": net_t, "2": net_b}
            if is_left:
                _set_label_side(cap_idx, "left")
                _set_label_side(d_idx, "right")
            else:
                _set_label_side(d_idx, "left")
                _set_label_side(cap_idx, "right")

    left_x = (x_c_left - 16) if has_left_cap else (x_d_left - 16)
    right_x = (x_c_right + 16) if has_right_cap else (x_d_right + 16)
    return (left_x, yc - 64, right_x, yc + 64)


def _nudge_bridge_clear_of_obstacles(
    group: DiodeBridgeGroup,
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Tuple[int, int]:
    """Shift an entire bridge group minimally on the 16u grid if any pin collides with a foreign component."""
    member_idxs = group.all_indices
    foreign_pts: Dict[SchPt, str] = {}
    for idx, c in enumerate(components):
        if idx in member_idxs:
            continue
        pa = comp_pin_tnet.get(c.id, {})
        for wp in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins):
            pt = (int(wp["x"]), int(wp["y"]))
            foreign_pts[pt] = pa.get(wp["name"], f"__NC_{c.id}_{wp['name']}")

    def _conflicts(dx: int, dy: int) -> bool:
        for idx in member_idxs:
            c = components[idx]
            pa = comp_pin_tnet.get(c.id, {})
            for wp in get_world_pins(c.type, c.x + dx, c.y + dy, c.rotation, custom_pins=c.custom_pins):
                pt = (int(wp["x"]), int(wp["y"]))
                my_net = pa.get(wp["name"], f"__NC_{c.id}_{wp['name']}")
                if pt in foreign_pts and foreign_pts[pt] != my_net:
                    return True
        return False

    if not _conflicts(0, 0):
        return (0, 0)
    for step in (16, 32, 48, 64):
        for dx, dy in (
            (-step, 0), (step, 0), (0, -step), (0, step),
            (-step, -step), (step, -step), (-step, step), (step, step),
        ):
            if not _conflicts(dx, dy):
                for idx in member_idxs:
                    components[idx].x += dx
                    components[idx].y += dy
                return (dx, dy)
    return (0, 0)


def layout_diode_bridges(
    trace: GraphTraceResult,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    seg_grid_map: Dict[int, Tuple[int, int, int, int]],
    px_to_sch: Callable[[float, float], SchPt],
) -> Set[int]:
    """Detect and lay out full-wave diode bridges on the 16u schematic grid, returning locked indices.

    Algorithm stage: Stage 6 (Schematic Grid Layout & A* Routing — Bridge Rectifier Placement).
    Inputs: ``trace`` (``GraphTraceResult``), ``comp_elements`` (``work_px``), ``components``
        (``schematic_grid`` 16u), ``comp_pin_tnet``, ``seg_grid_map``, and ``px_to_sch``.
    Outputs: ``Set[int]`` of component indices laid out and locked inside canonical bridge groups;
        mutates bridge component ``x``, ``y``, ``rotation``, ``annotations["diode_bridge_id"]``,
        snubber cap ``comp_pin_tnet`` pin order, and internal ``seg_grid_map`` entries in place.
    """
    groups = find_diode_bridges(comp_elements, components, comp_pin_tnet)
    if not groups:
        return set()

    locked: Set[int] = set()
    for group in groups:
        d_idxs = group.diode_indices
        p_dc_pos = _net_vertex_pos_px(
            group.dc_pos_net, (group.d_p1, group.d_p2), trace, comp_elements, comp_pin_tnet, components
        )
        p_dc_neg = _net_vertex_pos_px(
            group.dc_neg_net, (group.d_n1, group.d_n2), trace, comp_elements, comp_pin_tnet, components
        )
        p_ac1 = _net_vertex_pos_px(
            group.ac1_net, (group.d_p1, group.d_n1), trace, comp_elements, comp_pin_tnet, components
        )
        p_ac2 = _net_vertex_pos_px(
            group.ac2_net, (group.d_p2, group.d_n2), trace, comp_elements, comp_pin_tnet, components
        )

        # Center of the scanned diamond projected to 16u schematic grid
        mean_x = 0.25 * (p_dc_pos[0] + p_dc_neg[0] + p_ac1[0] + p_ac2[0])
        mean_y = 0.25 * (p_dc_pos[1] + p_dc_neg[1] + p_ac1[1] + p_ac2[1])
        xc, yc = px_to_sch(mean_x, mean_y)
        xc, yc = int(snap_to_grid(xc)), int(snap_to_grid(yc))

        raw_sch_pts = [px_to_sch(comp_elements[i].cx, comp_elements[i].cy) for i in group.all_indices]
        approx_box = (
            min(p[0] for p in raw_sch_pts) - 32,
            min(p[1] for p in raw_sch_pts) - 32,
            max(p[0] for p in raw_sch_pts) + 32,
            max(p[1] for p in raw_sch_pts) + 32,
        )

        dc_dx = abs(p_dc_pos[0] - p_dc_neg[0])
        dc_dy = abs(p_dc_pos[1] - p_dc_neg[1])
        ac_dx = abs(p_ac1[0] - p_ac2[0])
        ac_dy = abs(p_ac1[1] - p_ac2[1])
        horiz_dc = (dc_dx - dc_dy) >= (ac_dx - ac_dy)

        if horiz_dc:
            dc_pos_on_left = p_dc_pos[0] <= p_dc_neg[0]
            if p_ac1[1] <= p_ac2[1]:
                ac_top_net, ac_bot_net = group.ac1_net, group.ac2_net
                d_p_top, d_p_bot = group.d_p1, group.d_p2
                d_n_top, d_n_bot = group.d_n1, group.d_n2
            else:
                ac_top_net, ac_bot_net = group.ac2_net, group.ac1_net
                d_p_top, d_p_bot = group.d_p2, group.d_p1
                d_n_top, d_n_bot = group.d_n2, group.d_n1

            d_tl, d_tr = (d_p_top, d_n_top) if dc_pos_on_left else (d_n_top, d_p_top)
            d_bl, d_br = (d_p_bot, d_n_bot) if dc_pos_on_left else (d_n_bot, d_p_bot)

            # Fit cleanly between top and bottom external AC rails when present
            y_ac_top = _external_rail_coord(ac_top_net, True, approx_box, trace, seg_grid_map)
            y_ac_bot = _external_rail_coord(ac_bot_net, True, approx_box, trace, seg_grid_map)
            cap_off = 32
            if y_ac_top is not None and y_ac_bot is not None and y_ac_bot > y_ac_top + 96:
                span_y = y_ac_bot - y_ac_top
                yc = int(snap_to_grid(0.5 * (y_ac_top + y_ac_bot)))
                cap_off = 48 if span_y >= 224 else 32
            elif not group.snubber_by_diode:
                cap_off = 32

            env_box = _place_horizontal_dc_bridge(
                group, xc, yc, dc_pos_on_left, ac_top_net, ac_bot_net,
                d_tl, d_tr, d_bl, d_br, cap_off,
                comp_elements, components, comp_pin_tnet,
            )
        else:
            dc_pos_on_top = p_dc_pos[1] <= p_dc_neg[1]
            if p_ac1[0] <= p_ac2[0]:
                ac_left_net, ac_right_net = group.ac1_net, group.ac2_net
                d_p_left, d_p_right = group.d_p1, group.d_p2
                d_n_left, d_n_right = group.d_n1, group.d_n2
            else:
                ac_left_net, ac_right_net = group.ac2_net, group.ac1_net
                d_p_left, d_p_right = group.d_p2, group.d_p1
                d_n_left, d_n_right = group.d_n2, group.d_n1

            d_tl, d_bl = (d_p_left, d_n_left) if dc_pos_on_top else (d_n_left, d_p_left)
            d_tr, d_br = (d_p_right, d_n_right) if dc_pos_on_top else (d_n_right, d_p_right)

            x_ac_left = _external_rail_coord(ac_left_net, False, approx_box, trace, seg_grid_map)
            x_ac_right = _external_rail_coord(ac_right_net, False, approx_box, trace, seg_grid_map)
            cap_off = 32
            if x_ac_left is not None and x_ac_right is not None and x_ac_right > x_ac_left + 96:
                span_x = x_ac_right - x_ac_left
                xc = int(snap_to_grid(0.5 * (x_ac_left + x_ac_right)))
                cap_off = 48 if span_x >= 224 else 32

            env_box = _place_vertical_dc_bridge(
                group, xc, yc, dc_pos_on_top, ac_left_net, ac_right_net,
                d_tl, d_bl, d_tr, d_br, cap_off,
                comp_elements, components, comp_pin_tnet,
            )

        dx_n, dy_n = _nudge_bridge_clear_of_obstacles(group, components, comp_pin_tnet)
        env_box = (
            min(env_box[0] + dx_n, approx_box[0]),
            min(env_box[1] + dy_n, approx_box[1]),
            max(env_box[2] + dx_n, approx_box[2]),
            max(env_box[3] + dy_n, approx_box[3]),
        )
        _prune_internal_bridge_tracks(
            {group.dc_pos_net, group.dc_neg_net, group.ac1_net, group.ac2_net},
            env_box,
            trace,
            seg_grid_map,
        )

        for idx in group.all_indices:
            comp = components[idx]
            if comp.annotations is None:
                comp.annotations = {}
            comp.annotations["diode_bridge_id"] = group.bridge_id
            comp_elements[idx].extras["diode_bridge_id"] = group.bridge_id
            locked.add(idx)

    return locked


__all__ = [
    "DiodeBridgeGroup",
    "find_diode_bridges",
    "layout_diode_bridges",
]
