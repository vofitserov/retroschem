"""
Grid-Space Magnetic Alignment, Outward Tap Clearance, Core Obstacles & Spine Tap Fallback.

Companion module to ``backend.vector_decomp.magnetic_grouping`` owning all schematic-grid
layout and tap-attachment stages for coupled & multi-tapped inductors:
  1. Winding orientation helper (``_ind_axis_and_bulge``) and pixel-space outward tap
     clearance (``_ensure_outward_tap_clearance_px``).
  2. Shared-axis snapping & canonical lateral spacing (``align_magnetic_groups_on_grid``)
     with traced-wire outward tap verification and rigid whole-group collision checking.
  3. Core-corridor wire obstacles (``get_magnetic_core_obstacles``) preventing wires from
     crossing magnetic cores.
  4. Rare 5+-pin perpendicular spine-wire fallback (``attach_extra_ind_spine_taps``).
"""

from __future__ import annotations

from collections import defaultdict
import copy
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.wires.schema import PinTouch
from backend.vintage_library import (
    build_tapped_ind_custom_pins,
    get_world_pins,
    snap_to_grid,
    transform_point,
    transform_side,
)


# ---------------------------------------------------------------------------
# Winding Orientation & Pixel-Space Outward Tap Clearance
# ---------------------------------------------------------------------------


def _ind_axis_and_bulge(el: Element) -> Tuple[str, int]:
    """
    Return `(axis, bulge_sign)` for an `ind` element:
      - `"V"` (`R0`/`R180`): `bulge_sign = +1` (`R0`, +x right), `-1` (`R180`, -x left)
      - `"H"` (`R90`/`R270`): `bulge_sign = +1` (`R90`, +y down), `-1` (`R270`, -y up)
    """
    rot = str(el.rotation or "R0").upper()
    if rot in ("R90", "M90"):
        return "H", 1
    if rot in ("R270", "M270"):
        return "H", -1
    if rot in ("R180", "M180"):
        return "V", -1
    if rot in ("R0", "M0"):
        return "V", 1
    ann_ax = str((el.coil.winding_axis if el.coil is not None else None) or "").upper()
    if ann_ax == "H":
        return "H", 1
    if ann_ax == "V":
        return "V", 1
    return ("H", 1) if el.bbox[2] > el.bbox[3] * 1.15 else ("V", 1)


def _ensure_outward_tap_clearance_px(
    elements: Sequence[Element],
    members: Sequence[int],
    info: Dict[int, Dict[str, Any]],
    axis: str,
) -> None:
    """
    If a grouped winding carries a middle tap whose NN keypoint was ambiguous (right on
    the spine, `|lat_px| <= 3.5`) AND defaulted onto the side facing INTO the core gap
    between adjacent coupled columns, flip its local exit side outward away from the core.
    """
    lat_mids = [info[i]["lat_mid"] for i in members]
    if max(lat_mids) - min(lat_mids) < 8.0:
        return

    for idx in members:
        el = elements[idx]
        taps = el.coil.coil_taps if el.coil is not None else None
        if not taps:
            continue
        rot = str(el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        my_lat = info[idx]["lat_mid"]
        lat_thresh = max(12.0, 0.50 * info[idx]["lat_w"])
        has_pos_nbr = any((info[o]["lat_mid"] - my_lat) > lat_thresh for o in members if o != idx)
        has_neg_nbr = any((my_lat - info[o]["lat_mid"]) > lat_thresh for o in members if o != idx)
        if has_pos_nbr == has_neg_nbr:
            # Middle column (both sides have neighbors) or single column -> leave tap side intact
            continue
        if axis == "V":
            out_world = "L" if has_pos_nbr else "R"
        else:
            out_world = "T" if has_pos_nbr else "B"

        changed = False
        for tap in taps:
            if abs(float(tap.get("lat_px", 99.0))) > 3.5:
                continue
            cur_local = str(tap.get("side", "R")).upper()
            cur_world = transform_side(cur_local, rot)
            if cur_world != out_world:
                new_local = "L" if cur_local == "R" else "R"
                if transform_side(new_local, rot) == out_world:
                    tap["side"] = new_local
                    tap["world_side"] = out_world
                    changed = True
                    tname = str(tap.get("name", ""))
                    for p in el.pins:
                        if p.is_middle_tap and str(p.name or "") == tname:
                            p.side = out_world
                            p.lead_exit_dir = out_world
                            p.local_side = new_local
        if changed and el.vector_evidence is not None:
            el.vector_evidence["coil_taps"] = [dict(t) for t in taps]


# ---------------------------------------------------------------------------
# Shared-Axis Grid Alignment & Traced Outward Tap Verification
# ---------------------------------------------------------------------------


def _ind_end_pins_world(comp: ComponentModel) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Return `((p1_x, p1_y), (p2_x, p2_y))` for pins '1' and '2' of an `ind` component."""
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    p1 = next((p for p in wpins if str(p.get("name")) == "1"), wpins[0] if wpins else {"x": comp.x, "y": comp.y})
    p2 = next((p for p in wpins if str(p.get("name")) == "2"), wpins[1] if len(wpins) > 1 else p1)
    return (int(p1["x"]), int(p1["y"])), (int(p2["x"]), int(p2["y"]))


def _origin_for_ind_coords(
    comp: ComponentModel,
    axis: str,
    target_spine: int,
    target_ax0: int,
) -> Tuple[int, int]:
    """
    Compute grid-snapped `(comp.x, comp.y)` so an `ind` component's spine lies on
    `target_spine` (`x` for V, `y` for H) and its axial minimum pin (`min(p1, p2)`)
    lies at `target_ax0` (`y` for V, `x` for H).
    """
    p1, p2 = _ind_end_pins_world(comp)
    if axis == "V":
        cur_spine = p1[0]
        cur_ax0 = min(p1[1], p2[1])
        return int(comp.x + (target_spine - cur_spine)), int(comp.y + (target_ax0 - cur_ax0))
    cur_spine = p1[1]
    cur_ax0 = min(p1[0], p2[0])
    return int(comp.x + (target_ax0 - cur_ax0)), int(comp.y + (target_spine - cur_spine))


def _ind_has_tap_on_world_side(comp: ComponentModel, world_side: str) -> bool:
    """Return True if `comp` has any middle tap pin exiting on `world_side` (`L|R|T|B`)."""
    wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    for wp in wpins:
        nm = str(wp.get("name", "")).upper()
        if nm.startswith("TAP") or nm == "CT":
            if str(wp.get("side", "")).upper() == world_side:
                return True
    return False


def _trace_segment_tap_direction(
    al: Any,
    el: Element,
    axis: str,
    tnet: str,
    tap_x: float,
    tap_y: float,
    outward_world_side: str,
) -> Tuple[bool, bool]:
    """Check perpendicular traced segments on `tnet` near a tap to return `(goes_outward, goes_inward)`."""
    goes_outward = False
    goes_inward = False
    is_v = axis == "V"
    perp_segs = al.net_h_segs.get(tnet, ()) if is_v else al.net_v_segs.get(tnet, ())
    bx, by, bw, bh = el.bbox
    ax_tol = max(18.0, 0.25 * (bh if is_v else bw))
    tap_ax = tap_y if is_v else tap_x
    lat0, lat1 = (bx, bx + bw) if is_v else (by, by + bh)
    neg_side, pos_side = ("L", "R") if is_v else ("T", "B")

    for seg, _ in perp_segs:
        seg_ax = 0.5 * ((seg.y1 + seg.y2) if is_v else (seg.x1 + seg.x2))
        if abs(seg_ax - tap_ax) > ax_tol:
            continue
        p0, p1 = (seg.x1, seg.x2) if is_v else (seg.y1, seg.y2)
        lo, hi = (p0, p1) if p0 <= p1 else (p1, p0)
        if lo < lat0 - 4.0 and hi <= lat1 + 8.0:
            if outward_world_side == neg_side:
                goes_outward = True
            else:
                goes_inward = True
        elif hi > lat1 + 4.0 and lo >= lat0 - 8.0:
            if outward_world_side == pos_side:
                goes_outward = True
            else:
                goes_inward = True
    return goes_outward, goes_inward


def _rim_touch_tap_direction(
    touches: Sequence[Any],
    el: Element,
    axis: str,
    tnet: str,
    outward_world_side: str,
) -> bool:
    """Fallback rim-touch check indicating whether `tnet` exits on `outward_world_side`."""
    goes_outward = False
    for t in touches:
        if t.net_name != tnet:
            continue
        if axis == "V":
            if t.x < el.cx - 3.0:
                goes_outward |= outward_world_side == "L"
            elif t.x > el.cx + 3.0:
                goes_outward |= outward_world_side == "R"
        else:
            if t.y < el.cy - 3.0:
                goes_outward |= outward_world_side == "T"
            elif t.y > el.cy + 3.0:
                goes_outward |= outward_world_side == "B"
    return goes_outward


def _check_outward_tap_against_trace(
    al: Any,
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    pa: Dict[str, str],
    inward_world_side: str,
    outward_world_side: str,
) -> None:
    """
    Verify whether a middle tap facing INTO the core gap actually has its traced wire
    exiting outward; if so, flip its local exit side outward and rebuild `custom_pins`
    so the tap wire never crosses through the core bar!
    """
    taps = (comp.annotations or {}).get("coil_taps") or (
        el.coil.coil_taps if el.coil is not None else None
    )
    if not taps:
        return
    rot = str(comp.rotation or el.rotation or "R0").upper()
    if rot not in ("R0", "R90", "R180", "R270"):
        return

    axis = "H" if rot in ("R90", "R270") else "V"
    touches = al.trace.comp_touches.get(c_idx, [])
    updated = False

    for idx_t, tap in enumerate(taps):
        cur_local = str(tap.get("side", "R")).upper()
        if transform_side(cur_local, rot) != inward_world_side:
            continue

        pin_nm = "TAP" if len(taps) == 1 else f"TAP{idx_t + 1}"
        tnet = pa.get(pin_nm)
        tap_x = float(tap.get("x", el.cx))
        tap_y = float(tap.get("y", el.cy))
        goes_outward, goes_inward = (
            _trace_segment_tap_direction(al, el, axis, tnet, tap_x, tap_y, outward_world_side)
            if tnet
            else (False, False)
        )
        if (not goes_outward) and (not goes_inward) and tnet:
            goes_outward = _rim_touch_tap_direction(touches, el, axis, tnet, outward_world_side)

        if goes_outward and not goes_inward:
            new_local = "L" if cur_local == "R" else "R"
            if transform_side(new_local, rot) == outward_world_side:
                tap["side"] = new_local
                tap["world_side"] = outward_world_side
                updated = True

    if updated:
        cpins, cbbox = build_tapped_ind_custom_pins(taps)
        comp.custom_pins = cpins
        comp.custom_bbox = cbbox
        if comp.annotations is not None:
            comp.annotations["coil_taps"] = [dict(t) for t in taps]
        el.ensure_coil().coil_taps = [dict(t) for t in taps]


def _collect_grid_magnetic_groups(
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
) -> Dict[str, List[int]]:
    """Group inductor indices by their annotated `magnetic_group_id`."""
    groups: Dict[str, List[int]] = defaultdict(list)
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if comp.type not in ("ind", "ind_tapped"):
            continue
        el_gid = el.coil.magnetic_group_id if el.coil is not None else None
        gid = str((comp.annotations or {}).get("magnetic_group_id") or el_gid or "").strip()
        if gid:
            groups[gid].append(c_idx)
    return groups


def _resolve_grid_group_axis(
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    member_idxs: Sequence[int],
) -> str:
    """Resolve the shared primary axis (`'V'` or `'H'`) for a magnetic group."""
    for idx in member_idxs:
        el_i = comp_elements[idx]
        el_ax = el_i.coil.magnetic_axis if el_i.coil is not None else None
        ax = str((components[idx].annotations or {}).get("magnetic_axis") or el_ax or "").upper()
        if ax in ("V", "H"):
            return ax
    axis, _ = _ind_axis_and_bulge(comp_elements[member_idxs[0]])
    return axis


def _partition_group_into_columns(
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    member_idxs: Sequence[int],
    axis: str,
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Partition magnetic group members into laterally sorted, axially ordered coaxial columns."""
    mean_lat_w = float(
        np.mean([
            comp_elements[i].bbox[2] if axis == "V" else comp_elements[i].bbox[3]
            for i in member_idxs
        ])
    )
    member_items: List[Dict[str, Any]] = []
    for idx in member_idxs:
        el = comp_elements[idx]
        comp = components[idx]
        _, bulge = _ind_axis_and_bulge(el)
        p1, p2 = _ind_end_pins_world(comp)
        cur_spine = p1[0] if axis == "V" else p1[1]
        cur_ax0 = min(p1[1], p2[1]) if axis == "V" else min(p1[0], p2[0])
        member_items.append({
            "idx": idx,
            "el": el,
            "comp": comp,
            "bulge": bulge,
            "img_lat": float(el.cx if axis == "V" else el.cy),
            "img_ax0": float(el.bbox[1] if axis == "V" else el.bbox[0]),
            "img_ax1": float((el.bbox[1] + el.bbox[3]) if axis == "V" else (el.bbox[0] + el.bbox[2])),
            "cur_spine": cur_spine,
            "cur_ax0": cur_ax0,
        })

    member_items.sort(key=lambda it: it["img_lat"])
    col_tol = max(16.0, 0.60 * mean_lat_w)
    columns: List[List[Dict[str, Any]]] = []
    for it in member_items:
        if columns and abs(it["img_lat"] - float(np.mean([m["img_lat"] for m in columns[-1]]))) <= col_tol:
            columns[-1].append(it)
        else:
            columns.append([it])

    for col in columns:
        col.sort(key=lambda it: it["img_ax0"])
    return member_items, columns


def _apply_column_outward_tap_clearance(
    al: Any,
    columns: Sequence[Sequence[Dict[str, Any]]],
    axis: str,
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> None:
    """Flip outer-column taps facing into a core gap when their traced wire exits outward."""
    if len(columns) < 2:
        return
    for ci, col in enumerate(columns):
        has_pos = ci < len(columns) - 1
        has_neg = ci > 0
        if has_pos == has_neg:
            continue
        if axis == "V":
            in_side = "R" if has_pos else "L"
            out_side = "L" if has_pos else "R"
        else:
            in_side = "B" if has_pos else "T"
            out_side = "T" if has_pos else "B"
        for it in col:
            pa = comp_pin_tnet.get(it["comp"].id, {})
            _check_outward_tap_against_trace(al, it["idx"], it["el"], it["comp"], pa, in_side, out_side)


def _compute_column_target_ax0(columns: Sequence[Sequence[Dict[str, Any]]]) -> None:
    """Assign `target_ax0` on each column item (shared axis or non-overlapping stacked layout)."""
    if max(len(col) for col in columns) == 1:
        shared_ax0 = snap_to_grid(float(np.median([col[0]["cur_ax0"] for col in columns])))
        for col in columns:
            col[0]["target_ax0"] = shared_ax0
        return

    stacked_spans: List[Tuple[int, int, float, float]] = []
    for col in columns:
        if len(col) >= 2:
            base_ax0 = snap_to_grid(col[0]["cur_ax0"])
            col[0]["target_ax0"] = base_ax0
            prev_ax0 = base_ax0
            for k in range(1, len(col)):
                nat_step = snap_to_grid(col[k]["cur_ax0"] - col[k - 1]["cur_ax0"])
                step = max(96, min(112, nat_step))
                col[k]["target_ax0"] = prev_ax0 + step
                prev_ax0 = col[k]["target_ax0"]
            stacked_spans.append((
                col[0]["target_ax0"],
                col[-1]["target_ax0"] + 80,
                col[0]["img_ax0"],
                col[-1]["img_ax1"],
            ))

    ref_top, ref_bot, ref_img0, ref_img1 = stacked_spans[0]
    ref_img_span = max(1.0, ref_img1 - ref_img0)
    for col in columns:
        if len(col) == 1:
            it = col[0]
            it_img_mid = 0.5 * (it["img_ax0"] + it["img_ax1"])
            rel_frac = (it_img_mid - ref_img0) / ref_img_span
            if 0.38 <= rel_frac <= 0.62:
                sym_ax0 = snap_to_grid(0.5 * (ref_top + ref_bot) - 40.0)
            elif rel_frac < 0.38:
                sym_ax0 = ref_top
            else:
                sym_ax0 = ref_bot - 80
            it["target_ax0"] = max(ref_top, min(ref_bot - 80, sym_ax0))


def _compute_column_target_spines(
    columns: Sequence[Sequence[Dict[str, Any]]],
    axis: str,
) -> List[int]:
    """Compute canonical grid-aligned lateral spine coordinates (`48u`/`64u`/`80u`) per column."""
    col_nat_spines = [snap_to_grid(float(np.median([it["cur_spine"] for it in col]))) for col in columns]
    col_target_spines: List[int] = [col_nat_spines[0]]
    in_a_side = "R" if axis == "V" else "B"
    in_b_side = "L" if axis == "V" else "T"

    for ci in range(len(columns) - 1):
        nat_sep = col_nat_spines[ci + 1] - col_nat_spines[ci]
        has_inward_tap = any(_ind_has_tap_on_world_side(it["comp"], in_a_side) for it in columns[ci]) or any(
            _ind_has_tap_on_world_side(it["comp"], in_b_side) for it in columns[ci + 1]
        )
        if has_inward_tap:
            sep = 80 if nat_sep >= 72 else 64
        else:
            sep = 48 if nat_sep <= 56 else 64
        col_target_spines.append(col_target_spines[-1] + sep)

    nat_mid = 0.5 * (col_nat_spines[0] + col_nat_spines[-1])
    tgt_mid = 0.5 * (col_target_spines[0] + col_target_spines[-1])
    lat_shift = snap_to_grid(nat_mid - tgt_mid)
    return [s + lat_shift for s in col_target_spines]


def _find_safe_rigid_group_shift(
    al: Any,
    member_items: Sequence[Dict[str, Any]],
    base_shifts: Dict[int, Tuple[int, int]],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Optional[Tuple[int, int]]:
    """Find the smallest collision-free rigid `(dx, dy)` offset for a whole magnetic group."""
    candidates = (
        (0, 0),
        (16, 0), (-16, 0), (0, 16), (0, -16),
        (32, 0), (-32, 0), (0, 32), (0, -32),
        (16, 16), (-16, 16), (16, -16), (-16, -16),
    )
    for g_dx, g_dy in candidates:
        seen_group_pts: Dict[Tuple[int, int], str] = {}
        safe = True
        for it in member_items:
            idx = it["idx"]
            comp = it["comp"]
            pa = comp_pin_tnet.get(comp.id, {})
            bdx, bdy = base_shifts[idx]
            cdx, cdy = bdx + g_dx, bdy + g_dy
            if not al.is_safe_shift(comp, cdx, cdy, pa):
                safe = False
                break
            wpins = get_world_pins(comp.type, comp.x + cdx, comp.y + cdy, comp.rotation, custom_pins=comp.custom_pins)
            for wp in wpins:
                pt = (int(wp["x"]), int(wp["y"]))
                my_net = pa.get(wp["name"], f"__NC_{comp.id}_{wp['name']}")
                if pt in seen_group_pts and seen_group_pts[pt] != my_net:
                    safe = False
                    break
                seen_group_pts[pt] = my_net
            if not safe:
                break
        if safe:
            return (g_dx, g_dy)
    return None


def align_magnetic_groups_on_grid(
    al: Any,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
) -> Set[int]:
    """
    Snap every coupled magnetic group (`magnetic_group_id`) onto a
    shared H or V axis with canonical lateral spacing (`48u` or `64u`) BEFORE wire
    projection, while respecting locked IC obstacles and foreign pins.

    Returns the set of component indices aligned & locked as magnetic group members.
    """
    groups = _collect_grid_magnetic_groups(comp_elements, components)
    locked_indices: Set[int] = set()

    for member_idxs in groups.values():
        if len(member_idxs) < 2:
            continue
        axis = _resolve_grid_group_axis(comp_elements, components, member_idxs)
        member_items, columns = _partition_group_into_columns(comp_elements, components, member_idxs, axis)

        _apply_column_outward_tap_clearance(al, columns, axis, comp_pin_tnet)
        _compute_column_target_ax0(columns)
        col_target_spines = _compute_column_target_spines(columns, axis)

        base_shifts: Dict[int, Tuple[int, int]] = {}
        for col, sp in zip(columns, col_target_spines):
            for it in col:
                comp = it["comp"]
                nx, ny = _origin_for_ind_coords(comp, axis, sp, int(it["target_ax0"]))
                base_shifts[it["idx"]] = (nx - int(comp.x), ny - int(comp.y))

        chosen_rigid = _find_safe_rigid_group_shift(al, member_items, base_shifts, comp_pin_tnet)
        if chosen_rigid is not None:
            gdx, gdy = chosen_rigid
            for it in member_items:
                comp = it["comp"]
                bdx, bdy = base_shifts[it["idx"]]
                comp.x = int(comp.x + bdx + gdx)
                comp.y = int(comp.y + bdy + gdy)

        for it in member_items:
            al.lock_comp_pins(it["comp"])
            locked_indices.add(it["idx"])

    return locked_indices


# ---------------------------------------------------------------------------
# Core-Corridor Wire Obstacles (Zero Core Wire Crossings!)
# ---------------------------------------------------------------------------


def get_magnetic_core_obstacles(
    components: Sequence[ComponentModel],
) -> List[Tuple[int, int, int, int, Optional[str], Optional[int]]]:
    """
    Build rectangular obstacle boxes strictly inside the magnetic core gap between
    coupled `ind` columns so orthogonal wire projection & reconnection route around
    iron/ferrite/tuning_slug/air transformer cores with ZERO core wire crossings.

    Skips any gap rectangle that strictly contains a component pin (e.g. a rare
    inward-facing tap pin) so no genuine pin is ever blocked.
    """
    groups: Dict[str, List[ComponentModel]] = defaultdict(list)
    all_pin_pts: Set[Tuple[int, int]] = set()
    for comp in components:
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins):
            all_pin_pts.add((int(wp["x"]), int(wp["y"])))
        if comp.type not in ("ind", "ind_tapped"):
            continue
        gid = str((comp.annotations or {}).get("magnetic_group_id") or "").strip()
        if gid:
            groups[gid].append(comp)

    obstacles: List[Tuple[int, int, int, int, Optional[str], Optional[int]]] = []
    for members in groups.values():
        if len(members) < 2:
            continue
        axis = ""
        for c in members:
            ax = str((c.annotations or {}).get("magnetic_axis") or "").upper()
            if ax in ("V", "H"):
                axis = ax
                break
        if not axis:
            h_cnt = sum(1 for c in members if str(c.rotation or "R0").upper() in ("R90", "R270", "M90", "M270"))
            axis = "H" if h_cnt * 2 > len(members) else "V"

        items: List[Dict[str, float]] = []
        for c in members:
            corners = [
                transform_point(16, 24, c.rotation),
                transform_point(26, 24, c.rotation),
                transform_point(16, 88, c.rotation),
                transform_point(26, 88, c.rotation),
            ]
            xs = [float(c.x) + pt[0] for pt in corners]
            ys = [float(c.y) + pt[1] for pt in corners]
            wx0, wx1, wy0, wy1 = min(xs), max(xs), min(ys), max(ys)
            if axis == "V":
                items.append({"perp0": wx0, "perp1": wx1, "perp_mid": 0.5 * (wx0 + wx1), "ax0": wy0, "ax1": wy1})
            else:
                items.append({"perp0": wy0, "perp1": wy1, "perp_mid": 0.5 * (wy0 + wy1), "ax0": wx0, "ax1": wx1})
        items.sort(key=lambda it: it["perp_mid"])

        cols: List[Dict[str, float]] = []
        for it in items:
            if cols and abs(it["perp_mid"] - cols[-1]["perp_mid"]) <= 12.0:
                last = cols[-1]
                last["perp0"] = min(last["perp0"], it["perp0"])
                last["perp1"] = max(last["perp1"], it["perp1"])
                last["perp_mid"] = 0.5 * (last["perp0"] + last["perp1"])
                last["ax0"] = min(last["ax0"], it["ax0"])
                last["ax1"] = max(last["ax1"], it["ax1"])
            else:
                cols.append(dict(it))

        for i in range(len(cols) - 1):
            ca, cb = cols[i], cols[i + 1]
            ov0 = int(math.ceil(max(ca["ax0"], cb["ax0"])))
            ov1 = int(math.floor(min(ca["ax1"], cb["ax1"])))
            p0 = int(math.ceil(ca["perp1"]))
            p1 = int(math.floor(cb["perp0"]))
            if ov1 - ov0 < 8 or p1 - p0 < 6:
                continue
            ix0, iy0, ix1, iy1 = (p0, ov0, p1, ov1) if axis == "V" else (ov0, p0, ov1, p1)
            if any(ix0 < px < ix1 and iy0 < py < iy1 for px, py in all_pin_pts):
                continue
            obstacles.append((ix0, iy0, ix1, iy1, None, None))

    return obstacles


# ---------------------------------------------------------------------------
# Rare 5+-Pin Perpendicular Spine Wire Fallback (`TAP3+`)
# ---------------------------------------------------------------------------


def _resolve_coil_spine_endpoints(
    el: Element,
    rot: str,
    coil_len: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float, float, float, float]]:
    """Return `(p0, p1, span, ux, uy, bx_n, by_n)` for a coil spine, or None if span < 12px."""
    p0_pin = next(
        (p for p in el.pins if str(p.name or "").lower() in ("p0", "1") and p.x is not None and p.y is not None),
        None,
    )
    p1_pin = next(
        (p for p in el.pins if str(p.name or "").lower() in ("p1", "2") and p.x is not None and p.y is not None),
        None,
    )
    if p0_pin is not None and p1_pin is not None:
        p0 = (float(p0_pin.x), float(p0_pin.y))
        p1 = (float(p1_pin.x), float(p1_pin.y))
    else:
        ux_r, uy_r = transform_point(0, 1, rot)
        p0 = (el.cx - 0.5 * coil_len * ux_r, el.cy - 0.5 * coil_len * uy_r)
        p1 = (el.cx + 0.5 * coil_len * ux_r, el.cy + 0.5 * coil_len * uy_r)

    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    span = math.hypot(dx, dy)
    if span < 12.0:
        return None
    ux, uy = dx / span, dy / span
    return p0, p1, span, ux, uy, uy, -ux


def _match_perpendicular_segment_to_coil_wall(
    seg: Any,
    perp_orient: str,
    bbox: Tuple[int, int, int, int],
    min_seg_len: float,
    wall_tol: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float, float]]:
    """Match a perpendicular traced segment terminating on one side wall of `bbox`."""
    bx, by, bw, bh = bbox
    is_h = perp_orient == "H"
    seg_len = abs(seg.x2 - seg.x1) if is_h else abs(seg.y2 - seg.y1)
    if seg_len < min_seg_len:
        return None
    cross = 0.5 * ((seg.y1 + seg.y2) if is_h else (seg.x1 + seg.x2))
    c0, c1 = (by, by + bh) if is_h else (bx, bx + bw)
    if cross < c0 or cross > c1:
        return None
    p0, p1 = (seg.x1, seg.x2) if is_h else (seg.y1, seg.y2)
    lo, hi = (p0, p1) if p0 <= p1 else (p1, p0)
    w0, span_w = (bx, bw) if is_h else (by, bh)
    if lo < w0 - 4.0 and hi > w0 + span_w + 4.0:
        return None
    if lo < w0 - 4.0 and (w0 - wall_tol) <= hi <= (w0 + 0.70 * span_w):
        near_pt = (hi, cross) if is_h else (cross, hi)
        far_pt = (lo, cross) if is_h else (cross, lo)
        return near_pt, far_pt, max(0.0, w0 - hi), seg_len
    if hi > w0 + span_w + 4.0 and (w0 + 0.30 * span_w) <= lo <= (w0 + span_w + wall_tol):
        near_pt = (lo, cross) if is_h else (cross, lo)
        far_pt = (hi, cross) if is_h else (cross, hi)
        return near_pt, far_pt, max(0.0, lo - (w0 + span_w)), seg_len
    return None


def _collect_coil_spine_approaches(
    traced_segments: Sequence[Any],
    bbox: Tuple[int, int, int, int],
    rot: str,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    span: float,
    ux: float,
    uy: float,
    bx_n: float,
    by_n: float,
    coil_thick: float,
) -> List[Dict[str, Any]]:
    """Gather perpendicular traced wire segments terminating cleanly on the interior spine."""
    perp_orient = "V" if rot in ("R90", "R270") else "H"
    wall_tol = max(12.0, 0.42 * coil_thick)
    min_seg_len = max(10.0, 0.30 * coil_thick)
    min_end_clear = max(8.0, 0.10 * span)

    approaches: List[Dict[str, Any]] = []
    for seg in traced_segments:
        if seg.orient != perp_orient or not seg.net_name:
            continue
        matched = _match_perpendicular_segment_to_coil_wall(seg, perp_orient, bbox, min_seg_len, wall_tol)
        if matched is None:
            continue
        near_pt, far_pt, wall_gap, seg_len = matched
        t_raw = ((near_pt[0] - p0[0]) * ux + (near_pt[1] - p0[1]) * uy) / span
        if not (0.12 <= t_raw <= 0.88):
            continue
        if (
            math.hypot(near_pt[0] - p0[0], near_pt[1] - p0[1]) < min_end_clear
            or math.hypot(near_pt[0] - p1[0], near_pt[1] - p1[1]) < min_end_clear
        ):
            continue
        out_x, out_y = far_pt[0] - near_pt[0], far_pt[1] - near_pt[1]
        local_side = "R" if (out_x * bx_n + out_y * by_n) > 0.0 else "L"
        approaches.append({
            "seg": seg,
            "net_name": seg.net_name,
            "near_pt": near_pt,
            "t_raw": t_raw,
            "t": max(0.10, min(0.90, t_raw)),
            "local_side": local_side,
            "world_side": transform_side(local_side, rot),
            "wall_gap": wall_gap,
            "seg_len": seg_len,
        })
    return approaches


def _select_valid_extra_spine_taps(
    approaches: Sequence[Dict[str, Any]],
    existing_taps: Sequence[Dict[str, Any]],
    claimed_nets: Set[str],
    ex_tap_info: List[Tuple[float, str, float, float]],
    min_end_clear: float,
) -> List[Dict[str, Any]]:
    """Filter out pass-through crossings and near-existing hits, keeping up to 4 total taps."""
    new_cands: List[Dict[str, Any]] = []
    seen_nets: Set[str] = set(claimed_nets)
    for cand in sorted(approaches, key=lambda a: (a["wall_gap"], -a["seg_len"])):
        net_nm = cand["net_name"]
        if net_nm in seen_nets:
            continue
        is_pass_through = any(
            other is not cand
            and other["net_name"] == net_nm
            and other["local_side"] != cand["local_side"]
            and abs(other["t_raw"] - cand["t_raw"]) <= 0.07
            for other in approaches
        )
        if is_pass_through:
            continue
        nx, ny = cand["near_pt"]
        too_close = False
        for et_t, et_side, et_x, et_y in ex_tap_info:
            if et_side == cand["local_side"] and abs(cand["t_raw"] - et_t) < 0.08:
                too_close = True
                break
            if math.hypot(nx - et_x, ny - et_y) < min_end_clear:
                too_close = True
                break
        if too_close:
            continue
        seen_nets.add(net_nm)
        ex_tap_info.append((cand["t_raw"], cand["local_side"], nx, ny))
        new_cands.append(cand)
        if len(existing_taps) + len(new_cands) >= 4:
            break
    return new_cands


def _merge_and_rename_coil_taps(
    existing_taps: Sequence[Dict[str, Any]],
    new_cands: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str]]:
    """Merge existing and newly discovered spine taps monotonically along `p0 -> p1`."""
    combined: List[Dict[str, Any]] = []
    for idx_e, et in enumerate(existing_taps):
        entry = dict(et)
        entry["_orig_name"] = str(et.get("name") or f"tap{idx_e + 1}")
        entry["_is_new"] = False
        combined.append(entry)
    for cand in new_cands:
        nx, ny = cand["near_pt"]
        combined.append({
            "name": "",
            "t": round(float(cand["t"]), 3),
            "side": cand["local_side"],
            "world_side": cand["world_side"],
            "x": round(float(nx), 1),
            "y": round(float(ny), 1),
            "conf": 0.85,
            "source": "spine_wire_fallback",
            "_orig_name": None,
            "_is_new": True,
            "_net_name": cand["net_name"],
        })

    combined.sort(key=lambda item: float(item.get("t", 0.5)))

    rename_map: Dict[str, str] = {}
    final_taps: List[Dict[str, Any]] = []
    for idx_f, item in enumerate(combined):
        new_name = f"tap{idx_f + 1}"
        orig_nm = item.get("_orig_name")
        if orig_nm and orig_nm != new_name:
            rename_map[orig_nm] = new_name
        item["name"] = new_name
        final_taps.append({k: v for k, v in item.items() if not k.startswith("_")})
    return combined, final_taps, rename_map


def _commit_extra_spine_taps(
    trace: Any,
    c_idx: int,
    el: Element,
    comp: ComponentModel,
    touches: List[Any],
    combined: Sequence[Dict[str, Any]],
    final_taps: Sequence[Dict[str, Any]],
    rename_map: Dict[str, str],
) -> None:
    """Commit merged 5+-pin coil taps onto `el.pins`, `trace`, `comp.custom_pins`, and annotations."""
    new_pins: List[Pin] = []
    for p in el.pins:
        p_copy = copy.deepcopy(p)
        pn = str(p_copy.name or "")
        if pn in rename_map:
            p_copy.name = rename_map[pn]
        new_pins.append(p_copy)
    for item in combined:
        if item.get("_is_new"):
            new_pins.append(
                Pin(
                    name=item["name"],
                    x=float(item["x"]),
                    y=float(item["y"]),
                    conf=float(item["conf"]),
                    side=item["world_side"],
                    lead_exit_dir=item["world_side"],
                    local_side=item["side"],
                    tap_fraction=float(item["t"]),
                    is_middle_tap=True,
                    source="spine_wire_fallback",
                )
            )
    el.pins = new_pins

    if rename_map:
        for t_obj in touches:
            if t_obj.port_name in rename_map:
                t_obj.port_name = rename_map[t_obj.port_name]
    for item in combined:
        if item.get("_is_new"):
            net_nm = str(item["_net_name"])
            touches.append(
                PinTouch(
                    x=float(item["x"]),
                    y=float(item["y"]),
                    net_name=net_nm,
                    port_name=str(item["name"]),
                    side=str(item["world_side"]),
                    dist=0,
                    from_keypoint=True,
                )
            )
            trace.net_to_comp_indices.setdefault(net_nm, set()).add(c_idx)
    trace.comp_touches[c_idx] = touches

    cpins, cbbox = build_tapped_ind_custom_pins(final_taps)
    comp.custom_pins = cpins
    comp.custom_bbox = cbbox
    coil = el.ensure_coil()
    coil.is_tapped_coil = True
    coil.has_center_tap = True
    coil.coil_taps = [dict(t) for t in final_taps]
    if comp.annotations is None:
        comp.annotations = {}
    for tgt_ann in (comp.annotations, el.vector_evidence):
        if tgt_ann is not None:
            tgt_ann["is_tapped_coil"] = True
            tgt_ann["has_center_tap"] = True
            tgt_ann["coil_taps"] = [dict(t) for t in final_taps]


def _attach_extra_ind_spine_taps(
    trace: Any,
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
) -> int:
    """
    Rare 5+ pin coil fallback (3+ middle taps beyond NN's 4-keypoint `(p0, p1, tap1, tap2)`
    capacity): when a 4-pin `ind` (already carrying `tap1` & `tap2`) has an additional traced
    wire terminating perpendicularly on its interior spine between `p0` and `p1` away from
    existing taps, attach it as `TAP3+` (with computed fractional `t` and local `"L"`/`"R"` side),
    rebuild `custom_pins`/`custom_bbox`, and bind its `PinTouch` before schematic projection.
    """
    if not trace.traced_segments or not comp_elements:
        return 0

    attached_total = 0
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if el.comp_type != "ind" or comp.type != "ind":
            continue
        existing_taps = list((el.coil.coil_taps if el.coil is not None else None) or [])
        if len(existing_taps) < 2:
            continue

        rot = str(comp.rotation or el.rotation or "R0").upper()
        if rot not in ("R0", "R90", "R180", "R270"):
            continue
        is_horiz = rot in ("R90", "R270")
        _, _, bw, bh = el.bbox
        coil_thick = float(max(6, bh if is_horiz else bw))
        coil_len = float(max(12, bw if is_horiz else bh))

        spine_geom = _resolve_coil_spine_endpoints(el, rot, coil_len)
        if spine_geom is None:
            continue
        p0, p1, span, ux, uy, bx_n, by_n = spine_geom
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]

        touches = trace.comp_touches.get(c_idx, [])
        claimed_nets: Set[str] = {t.net_name for t in touches if t.from_keypoint and t.net_name}
        ex_tap_info: List[Tuple[float, str, float, float]] = [
            (
                float(et.get("t", et.get("tap_fraction", 0.5))),
                str(et.get("side", "R")).upper(),
                float(et.get("x", p0[0] + float(et.get("t", et.get("tap_fraction", 0.5))) * dx)),
                float(et.get("y", p0[1] + float(et.get("t", et.get("tap_fraction", 0.5))) * dy)),
            )
            for et in existing_taps
        ]

        approaches = _collect_coil_spine_approaches(
            trace.traced_segments, el.bbox, rot, p0, p1, span, ux, uy, bx_n, by_n, coil_thick
        )
        if not approaches:
            continue

        min_end_clear = max(8.0, 0.10 * span)
        new_cands = _select_valid_extra_spine_taps(
            approaches, existing_taps, claimed_nets, ex_tap_info, min_end_clear
        )
        if not new_cands:
            continue

        combined, final_taps, rename_map = _merge_and_rename_coil_taps(existing_taps, new_cands)
        _commit_extra_spine_taps(trace, c_idx, el, comp, touches, combined, final_taps, rename_map)
        attached_total += len(new_cands)

    return attached_total


attach_extra_ind_spine_taps = _attach_extra_ind_spine_taps

__all__ = [
    "_attach_extra_ind_spine_taps",
    "_check_outward_tap_against_trace",
    "_ensure_outward_tap_clearance_px",
    "_ind_axis_and_bulge",
    "_ind_end_pins_world",
    "_ind_has_tap_on_world_side",
    "_origin_for_ind_coords",
    "align_magnetic_groups_on_grid",
    "attach_extra_ind_spine_taps",
    "get_magnetic_core_obstacles",
]
