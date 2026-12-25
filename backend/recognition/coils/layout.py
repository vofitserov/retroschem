"""
Grid-Space Magnetic Alignment, Outward Tap Clearance & Core Obstacles.

Companion module to ``backend.recognition.coils.grouping`` owning schematic-grid
layout stages for coupled & multi-tapped inductors:
  1. Shared-axis snapping & canonical lateral spacing (``align_magnetic_groups_on_grid``)
     with traced-wire outward tap verification and rigid whole-group collision checking.
  2. Core-corridor wire obstacles (``get_magnetic_core_obstacles``) preventing wires from
     crossing magnetic cores.
  3. Re-exports ``attach_extra_ind_spine_taps`` from ``backend.recognition.coils.extra_taps``.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.models import ComponentModel
from backend.recognition.core.types import Element
from backend.vintage_library import (
    build_tapped_ind_custom_pins,
    get_world_pins,
    snap_to_grid,
    transform_point,
    transform_side,
)

from .extra_taps import _attach_extra_ind_spine_taps, attach_extra_ind_spine_taps
from .grouping import _ind_axis_and_bulge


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


def _resolve_magnetic_group_axis(
    components: Sequence[ComponentModel],
    comp_elements: Optional[Sequence[Element]],
    member_idxs: Sequence[int],
) -> str:
    """Resolve the shared primary axis (`'V'` or `'H'`) for a magnetic group."""
    for idx in member_idxs:
        el_i = comp_elements[idx] if comp_elements is not None else None
        el_ax = el_i.coil.magnetic_axis if (el_i is not None and el_i.coil is not None) else None
        ax = str((components[idx].annotations or {}).get("magnetic_axis") or el_ax or "").upper()
        if ax in ("V", "H"):
            return ax
    if comp_elements is not None:
        return _ind_axis_and_bulge(comp_elements[member_idxs[0]])[0]
    h_cnt = sum(
        1
        for idx in member_idxs
        if str(components[idx].rotation or "R0").upper() in ("R90", "R270", "M90", "M270")
    )
    return "H" if h_cnt * 2 > len(member_idxs) else "V"


def _build_img_magnetic_columns(
    components: Sequence[ComponentModel],
    comp_elements: Sequence[Element],
    member_idxs: Sequence[int],
    axis: str,
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Build image-space member items and laterally clustered coaxial columns."""
    mean_lat_w = float(
        np.mean([
            comp_elements[i].bbox[2] if axis == "V" else comp_elements[i].bbox[3]
            for i in member_idxs
        ])
    )
    items: List[Dict[str, Any]] = []
    for idx in member_idxs:
        el, comp = comp_elements[idx], components[idx]
        _, bulge = _ind_axis_and_bulge(el)
        p1, p2 = _ind_end_pins_world(comp)
        items.append({
            "idx": idx,
            "el": el,
            "comp": comp,
            "bulge": bulge,
            "img_lat": float(el.cx if axis == "V" else el.cy),
            "img_ax0": float(el.bbox[1] if axis == "V" else el.bbox[0]),
            "img_ax1": float((el.bbox[1] + el.bbox[3]) if axis == "V" else (el.bbox[0] + el.bbox[2])),
            "cur_spine": p1[0] if axis == "V" else p1[1],
            "cur_ax0": min(p1[1], p2[1]) if axis == "V" else min(p1[0], p2[0]),
        })
    items.sort(key=lambda it: it["img_lat"])
    col_tol = max(16.0, 0.60 * mean_lat_w)
    columns: List[List[Dict[str, Any]]] = []
    for it in items:
        if columns and abs(it["img_lat"] - float(np.mean([m["img_lat"] for m in columns[-1]]))) <= col_tol:
            columns[-1].append(it)
        else:
            columns.append([it])
    for col in columns:
        col.sort(key=lambda it: it["img_ax0"])
    return items, columns


def _build_world_magnetic_columns(
    components: Sequence[ComponentModel],
    member_idxs: Sequence[int],
    axis: str,
) -> Tuple[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
    """Build world-space winding bounds and laterally clustered columns for core obstacles."""
    items: List[Dict[str, Any]] = []
    for idx in member_idxs:
        c = components[idx]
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
    columns: List[List[Dict[str, Any]]] = []
    for it in items:
        if columns:
            c_mid = 0.5 * (min(m["perp0"] for m in columns[-1]) + max(m["perp1"] for m in columns[-1]))
            if abs(it["perp_mid"] - c_mid) <= 12.0:
                columns[-1].append(it)
                continue
        columns.append([it])
    return items, columns


def _group_magnetic_columns(
    components: Sequence[ComponentModel],
    comp_elements: Optional[Sequence[Element]] = None,
) -> List[Tuple[str, str, List[Dict[str, Any]], List[List[Dict[str, Any]]]]]:
    """
    Group coupled inductors by `magnetic_group_id`, resolve each group's shared axis
    (`'V'` or `'H'`), and partition members into laterally sorted coaxial columns.
    """
    groups: Dict[str, List[int]] = defaultdict(list)
    for c_idx, comp in enumerate(components):
        if comp.type not in ("ind", "ind_tapped"):
            continue
        el = comp_elements[c_idx] if comp_elements is not None else None
        el_gid = el.coil.magnetic_group_id if (el is not None and el.coil is not None) else None
        gid = str((comp.annotations or {}).get("magnetic_group_id") or el_gid or "").strip()
        if gid:
            groups[gid].append(c_idx)

    grouped_out: List[Tuple[str, str, List[Dict[str, Any]], List[List[Dict[str, Any]]]]] = []
    for gid, member_idxs in groups.items():
        if len(member_idxs) < 2:
            continue
        axis = _resolve_magnetic_group_axis(components, comp_elements, member_idxs)
        if comp_elements is not None:
            member_items, columns = _build_img_magnetic_columns(components, comp_elements, member_idxs, axis)
        else:
            member_items, columns = _build_world_magnetic_columns(components, member_idxs, axis)
        grouped_out.append((gid, axis, member_items, columns))
    return grouped_out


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
    locked_indices: Set[int] = set()

    for _, axis, member_items, columns in _group_magnetic_columns(components, comp_elements):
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
    all_pin_pts: Set[Tuple[int, int]] = {
        (int(wp["x"]), int(wp["y"]))
        for comp in components
        for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
    }
    obstacles: List[Tuple[int, int, int, int, Optional[str], Optional[int]]] = []
    for _, axis, _, columns in _group_magnetic_columns(components):
        col_bounds = [
            (
                min(m["perp0"] for m in col),
                max(m["perp1"] for m in col),
                min(m["ax0"] for m in col),
                max(m["ax1"] for m in col),
            )
            for col in columns
        ]
        for (ca_p0, ca_p1, ca_a0, ca_a1), (cb_p0, cb_p1, cb_a0, cb_a1) in zip(col_bounds, col_bounds[1:]):
            _ = (ca_p0, cb_p1)
            ov0 = int(math.ceil(max(ca_a0, cb_a0)))
            ov1 = int(math.floor(min(ca_a1, cb_a1)))
            p0 = int(math.ceil(ca_p1))
            p1 = int(math.floor(cb_p0))
            if ov1 - ov0 < 8 or p1 - p0 < 6:
                continue
            ix0, iy0, ix1, iy1 = (p0, ov0, p1, ov1) if axis == "V" else (ov0, p0, ov1, p1)
            if any(ix0 < px < ix1 and iy0 < py < iy1 for px, py in all_pin_pts):
                continue
            obstacles.append((ix0, iy0, ix1, iy1, None, None))

    return obstacles


__all__ = [
    "_attach_extra_ind_spine_taps",
    "_check_outward_tap_against_trace",
    "_ind_end_pins_world",
    "_ind_has_tap_on_world_side",
    "_origin_for_ind_coords",
    "align_magnetic_groups_on_grid",
    "attach_extra_ind_spine_taps",
    "get_magnetic_core_obstacles",
]
