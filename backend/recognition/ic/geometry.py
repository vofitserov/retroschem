"""
Grid-aligned multi-pin IC / triangular op-amp synthesis (`build_grid_aligned_ic_geometry`)
and orthogonal wire obstacle clipping against IC boxes, triangular op-amp walls,
magnetic cores, and 2-pin component bodies.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from backend.common.geometry import subtract_open_intervals as _subtract_open_intervals
from backend.models import ComponentModel
from backend.recognition.coils.layout import get_magnetic_core_obstacles
from backend.recognition.core.types import Element, Pin
from backend.vintage_library import snap_to_grid, transform_point


def _spread_edge_coords_on_grid(
    targets: Sequence[int],
    lo: int,
    hi: int,
    *,
    min_step: int = 16,
    margin: int = 16,
) -> Tuple[List[int], int, int]:
    """
    Project sorted 1D target coordinates onto the 16-unit schematic grid within
    `[lo + margin, hi - margin]` guaranteeing adjacent separation `>= min_step`
    with minimum displacement (Pool Adjacent Violators isotonic projection).
    Gently expands `[lo, hi]` on the 16-unit grid ONLY if needed to fit all pins.
    """
    n = len(targets)
    if n == 0:
        return [], lo, hi

    req_span = (n - 1) * min_step + 2 * margin
    if (hi - lo) < req_span:
        deficit = req_span - (hi - lo)
        left_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
        right_add = int(math.ceil(max(0, deficit - left_add) / 16.0)) * 16
        if left_add + right_add < deficit:
            right_add += 16
        lo -= left_add
        hi += right_add

    slot_lo = lo + margin
    slot_hi = hi - margin

    # PAV isotonic projection on u[i] = targets[i] - i * min_step
    blocks: List[List[float]] = []  # [start_idx, end_idx, sum_u, count]
    for i, t in enumerate(targets):
        u = float(t - i * min_step)
        blocks.append([float(i), float(i), u, 1.0])
        while len(blocks) >= 2 and (blocks[-2][2] / blocks[-2][3]) > (blocks[-1][2] / blocks[-1][3]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[1] = b2[1]
            b1[2] += b2[2]
            b1[3] += b2[3]

    pos: List[int] = [0] * n
    for b in blocks:
        mean_u = b[2] / b[3]
        for idx in range(int(b[0]), int(b[1]) + 1):
            val = snap_to_grid(mean_u + idx * min_step)
            pos[idx] = max(slot_lo, min(slot_hi, val))

    # Strict feasibility guarantee on exact 16-unit grid
    pos[0] = max(slot_lo, min(slot_hi, pos[0]))
    for i in range(1, n):
        if pos[i] < pos[i - 1] + min_step:
            pos[i] = pos[i - 1] + min_step
    if pos[-1] > slot_hi:
        pos[-1] = slot_hi
        for i in range(n - 2, -1, -1):
            if pos[i] > pos[i + 1] - min_step:
                pos[i] = pos[i + 1] - min_step
    return pos, lo, hi


def _ic_pins_by_side(
    el: Element,
    ic_pins: Sequence[Pin],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    pin_track_targets: Optional[Dict[Tuple[str, str], int]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Project IC pins to the grid and group them by package side (snapping onto known wire tracks)."""
    bx, by, bw, bh = el.bbox
    by_side: Dict[str, List[Dict[str, Any]]] = {"T": [], "B": [], "L": [], "R": []}
    for idx, ip in enumerate(ic_pins, start=1):
        px_img = float(ip.x) if ip.x is not None else float(el.cx)
        py_img = float(ip.y) if ip.y is not None else float(el.cy)
        rx, ry = px_to_sch(px_img, py_img)
        side = str(ip.side or "").upper()
        if side not in ("T", "B", "L", "R"):
            dists = {
                "T": abs(py_img - by),
                "B": abs(py_img - (by + bh)),
                "L": abs(px_img - bx),
                "R": abs(px_img - (bx + bw)),
            }
            side = min(dists, key=dists.get)  # type: ignore[arg-type]
        raw_pin = ("" if ip.pin is None else str(ip.pin)).strip()
        if not raw_pin:
            raw_pin = str(idx)
        order = int(raw_pin) if raw_pin.isdigit() else (1000 + idx)
        has_wire_target = False
        if pin_track_targets:
            t_coord = pin_track_targets.get((side, raw_pin))
            if t_coord is not None:
                if side in ("T", "B") and abs(t_coord - rx) <= 48:
                    rx = snap_to_grid(t_coord)
                    has_wire_target = True
                elif side in ("L", "R") and abs(t_coord - ry) <= 48:
                    ry = snap_to_grid(t_coord)
                    has_wire_target = True
        by_side[side].append({
            "name": raw_pin,
            "order": order,
            "raw_x": rx,
            "raw_y": ry,
            "side": side,
            "connected": True if ip.connected is None else bool(ip.connected),
            "has_wire_target": has_wire_target,
        })
    return by_side


def _triangle_apex_dir(
    el: Element, comp: ComponentModel, by_side: Dict[str, List[Dict[str, Any]]]
) -> str:
    """Apex direction (R/L/U/D) from IC metadata, else the single-pin side, else rotation."""
    el_apex = el.ic.apex_dir if el.ic is not None else None
    ann_c_pre = comp.annotations if isinstance(comp.annotations, dict) else {}
    tri_apex_dir = str(el_apex or ann_c_pre.get("apex_dir") or "").upper()
    if tri_apex_dir in ("R", "L", "U", "D"):
        return tri_apex_dir
    n_l, n_r = len(by_side["L"]), len(by_side["R"])
    n_t, n_b = len(by_side["T"]), len(by_side["B"])
    if n_r == 1 and n_l >= 1:
        return "R"
    if n_l == 1 and n_r >= 1:
        return "L"
    if n_b == 1 and n_t >= 1:
        return "D"
    if n_t == 1 and n_b >= 1:
        return "U"
    rot_u = (el.rotation or "R0").upper()
    return {"M0": "L", "R180": "L", "R90": "D", "R270": "U"}.get(rot_u, "R")


_Box = Tuple[int, int, int, int]  # (wx0, wy0, wx1, wy1)


def _fit_triangle_box(
    el: Element,
    by_side: Dict[str, List[Dict[str, Any]]],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    box: _Box,
) -> _Box:
    """Triangle box from fitted vertices when known, else shrunk to the outermost pins."""
    wx0, wy0, wx1, wy1 = box
    tri_verts_img = el.ic.tri_vertices if el.ic is not None else None
    if isinstance(tri_verts_img, (list, tuple)) and len(tri_verts_img) == 3:
        sch_vs = [px_to_sch(float(v[0]), float(v[1])) for v in tri_verts_img]
        return (
            min(v[0] for v in sch_vs),
            min(v[1] for v in sch_vs),
            max(v[0] for v in sch_vs),
            max(v[1] for v in sch_vs),
        )
    if by_side["T"]:
        wy0 = max(wy0, min(p["raw_y"] for p in by_side["T"]))
    if by_side["B"]:
        wy1 = min(wy1, max(p["raw_y"] for p in by_side["B"]))
    if by_side["L"]:
        wx0 = max(wx0, min(p["raw_x"] for p in by_side["L"]))
    if by_side["R"]:
        wx1 = min(wx1, max(p["raw_x"] for p in by_side["R"]))
    if wx1 < wx0:
        wx0, wx1 = wx1, wx0
    if wy1 < wy0:
        wy0, wy1 = wy1, wy0
    return wx0, wy0, wx1, wy1


def _choose_edge_step(side_a: List[Dict[str, Any]], side_b: List[Dict[str, Any]], axis_key: str, span: int) -> int:
    """Pin pitch (16 or 32) for a pair of opposite package edges."""
    max_n = max(len(side_a), len(side_b))
    if max_n < 2:
        return 16
    if span < (max_n - 1) * 32 + 32:
        return 16
    raw_gaps: List[int] = []
    has_anchored = False
    for grp in (side_a, side_b):
        if any(p.get("has_wire_target") for p in grp):
            has_anchored = True
        if len(grp) >= 2:
            vals = sorted(p[axis_key] for p in grp)
            raw_gaps.extend(vals[i + 1] - vals[i] for i in range(len(vals) - 1))
    if has_anchored and raw_gaps:
        # With known wire tracks, keep 16u if any two real pins sit < 32u apart
        nz_gaps = [g for g in raw_gaps if g > 0]
        if nz_gaps and min(nz_gaps) < 32:
            return 16
    if raw_gaps and float(np.median(raw_gaps)) >= 28.0:
        return 32
    return 16


def _grow_ic_box(
    by_side: Dict[str, List[Dict[str, Any]]],
    box: _Box,
    anchored: bool,
) -> Tuple[_Box, int, int]:
    """
    Enforce a 64u minimum, widen up to 32u for anchored tracks at the margin, choose edge
    pitches, and pre-widen so opposite sides share bounds. Returns (box, step_h, step_v).
    """
    wx0, wy0, wx1, wy1 = box
    if (wx1 - wx0) < 64:
        pad = snap_to_grid((64 - (wx1 - wx0)) * 0.5)
        wx0 -= pad
        wx1 = wx0 + max(64, (wx1 - wx0) + pad)
    if (wy1 - wy0) < 64:
        pad = snap_to_grid((64 - (wy1 - wy0)) * 0.5)
        wy0 -= pad
        wy1 = wy0 + max(64, (wy1 - wy0) + pad)

    if anchored:
        tb_targets = [p["raw_x"] for s in ("T", "B") for p in by_side[s] if p.get("has_wire_target")]
        if tb_targets:
            min_tx, max_tx = min(tb_targets), max(tb_targets)
            if min_tx < wx0 + 16 and (wx0 + 16 - min_tx) <= 32:
                wx0 = snap_to_grid(min_tx - 16)
            if max_tx > wx1 - 16 and (max_tx - (wx1 - 16)) <= 32:
                wx1 = snap_to_grid(max_tx + 16)
        lr_targets = [p["raw_y"] for s in ("L", "R") for p in by_side[s] if p.get("has_wire_target")]
        if lr_targets:
            min_ty, max_ty = min(lr_targets), max(lr_targets)
            if min_ty < wy0 + 16 and (wy0 + 16 - min_ty) <= 32:
                wy0 = snap_to_grid(min_ty - 16)
            if max_ty > wy1 - 16 and (max_ty - (wy1 - 16)) <= 32:
                wy1 = snap_to_grid(max_ty + 16)

    step_h = _choose_edge_step(by_side["T"], by_side["B"], "raw_x", wx1 - wx0)
    step_v = _choose_edge_step(by_side["L"], by_side["R"], "raw_y", wy1 - wy0)

    max_n_h = max(len(by_side["T"]), len(by_side["B"]), 0)
    if max_n_h >= 1:
        req_w = max(64, (max_n_h - 1) * step_h + 32)
        if (wx1 - wx0) < req_w:
            deficit = req_w - (wx1 - wx0)
            left_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
            right_add = int(math.ceil(max(0, deficit - left_add) / 16.0)) * 16
            wx0 -= left_add
            wx1 += right_add

    max_n_v = max(len(by_side["L"]), len(by_side["R"]), 0)
    if max_n_v >= 1:
        req_h = max(64, (max_n_v - 1) * step_v + 32)
        if (wy1 - wy0) < req_h:
            deficit = req_h - (wy1 - wy0)
            top_add = int(math.ceil((deficit * 0.5) / 16.0)) * 16
            bot_add = int(math.ceil(max(0, deficit - top_add) / 16.0)) * 16
            wy0 -= top_add
            wy1 += bot_add
    return (wx0, wy0, wx1, wy1), step_h, step_v


def _place_ic_pins_on_edges(
    by_side: Dict[str, List[Dict[str, Any]]],
    box: _Box,
    step_h: int,
    step_v: int,
) -> Tuple[List[Dict[str, Any]], _Box]:
    """Spread each side's pins on the grid along its edge (may grow the box)."""
    wx0, wy0, wx1, wy1 = box
    placed_world: List[Dict[str, Any]] = []
    for side in ("T", "B"):
        grp = sorted(by_side[side], key=lambda p: (p["raw_x"], p["order"], p["name"]))
        if not grp:
            continue
        xs_placed, wx0, wx1 = _spread_edge_coords_on_grid(
            [p["raw_x"] for p in grp], wx0, wx1, min_step=step_h, margin=16
        )
        ey = wy0 if side == "T" else wy1
        for p, gx in zip(grp, xs_placed):
            placed_world.append({**p, "wx": gx, "wy": ey})

    for side in ("L", "R"):
        grp = sorted(by_side[side], key=lambda p: (p["raw_y"], p["order"], p["name"]))
        if not grp:
            continue
        ys_placed, wy0, wy1 = _spread_edge_coords_on_grid(
            [p["raw_y"] for p in grp], wy0, wy1, min_step=step_v, margin=16
        )
        ex = wx0 if side == "L" else wx1
        for p, gy in zip(grp, ys_placed):
            placed_world.append({**p, "wx": ex, "wy": gy})
    return placed_world, (wx0, wy0, wx1, wy1)


def _snap_pins_to_triangle_walls(placed_world: List[Dict[str, Any]], box: _Box, tri_apex_dir: str) -> None:
    """
    Triangular op-amps: base & apex pins on their straight/apex edges, sloped-edge pins
    on/outside the diagonal wall (16u-snapped) so they never project into neighbours.
    """
    wx0, wy0, wx1, wy1 = box
    if tri_apex_dir in ("R", "L"):
        apex_side = "R" if tri_apex_dir == "R" else "L"
        apex_pins = [p for p in placed_world if p["side"] == apex_side]
        apex_y = int(apex_pins[0]["wy"]) if len(apex_pins) == 1 else snap_to_grid(0.5 * (wy0 + wy1))
        apex_y = max(wy0 + 16, min(wy1 - 16, apex_y))
        base_x_tri = wx0 if tri_apex_dir == "R" else wx1
        apex_x_tri = wx1 if tri_apex_dir == "R" else wx0
        denom_x = float(apex_x_tri - base_x_tri) if apex_x_tri != base_x_tri else 1.0
        for p in placed_world:
            sd = p["side"]
            if sd == "L":
                p["wx"] = wx0
                if apex_side == "L" and len(apex_pins) == 1:
                    p["wy"] = apex_y
            elif sd == "R":
                p["wx"] = wx1
                if apex_side == "R" and len(apex_pins) == 1:
                    p["wy"] = apex_y
            elif sd == "T":
                t = max(0.05, min(0.92, (float(p["wx"]) - base_x_tri) / denom_x))
                y_wall = wy0 + t * (apex_y - wy0)
                p["wy"] = max(wy0, min(apex_y - 16, int(math.floor(y_wall / 16.0)) * 16))
            elif sd == "B":
                t = max(0.05, min(0.92, (float(p["wx"]) - base_x_tri) / denom_x))
                y_wall = wy1 + t * (apex_y - wy1)
                p["wy"] = min(wy1, max(apex_y + 16, int(math.ceil(y_wall / 16.0)) * 16))
    else:
        apex_side = "D" if tri_apex_dir == "D" else "U"
        apex_pins = [p for p in placed_world if p["side"] == ("B" if apex_side == "D" else "T")]
        apex_x = int(apex_pins[0]["wx"]) if len(apex_pins) == 1 else snap_to_grid(0.5 * (wx0 + wx1))
        apex_x = max(wx0 + 16, min(wx1 - 16, apex_x))
        base_y_tri = wy0 if tri_apex_dir == "D" else wy1
        apex_y_tri = wy1 if tri_apex_dir == "D" else wy0
        denom_y = float(apex_y_tri - base_y_tri) if apex_y_tri != base_y_tri else 1.0
        for p in placed_world:
            sd = p["side"]
            if sd == "T":
                p["wy"] = wy0
                if apex_side == "U" and len(apex_pins) == 1:
                    p["wx"] = apex_x
            elif sd == "B":
                p["wy"] = wy1
                if apex_side == "D" and len(apex_pins) == 1:
                    p["wx"] = apex_x
            elif sd == "L":
                t = max(0.05, min(0.92, (float(p["wy"]) - base_y_tri) / denom_y))
                x_wall = wx0 + t * (apex_x - wx0)
                p["wx"] = max(wx0, min(apex_x - 16, int(math.floor(x_wall / 16.0)) * 16))
            elif sd == "R":
                t = max(0.05, min(0.92, (float(p["wy"]) - base_y_tri) / denom_y))
                x_wall = wx1 + t * (apex_x - wx1)
                p["wx"] = min(wx1, max(apex_x + 16, int(math.ceil(x_wall / 16.0)) * 16))


def _snap_pins_to_box_edges(placed_world: List[Dict[str, Any]], box: _Box) -> None:
    wx0, wy0, wx1, wy1 = box
    for p in placed_world:
        if p["side"] == "T":
            p["wy"] = wy0
        elif p["side"] == "B":
            p["wy"] = wy1
        elif p["side"] == "L":
            p["wx"] = wx0
        elif p["side"] == "R":
            p["wx"] = wx1


def _custom_pins_from_placed(
    placed_world: List[Dict[str, Any]], cx_sch: int, cy_sch: int
) -> List[Dict[str, Any]]:
    """`custom_pins` relative to the package center, sorted by pin order with unique names."""
    placed_world.sort(key=lambda p: (int(p["order"]), str(p["name"])))
    seen_names: Set[str] = set()
    custom_pins: List[Dict[str, Any]] = []
    for seq_idx, p in enumerate(placed_world, start=1):
        nm = str(p["name"])
        if nm in seen_names:
            suffix = 2
            while f"{nm}_{suffix}" in seen_names:
                suffix += 1
            nm = f"{nm}_{suffix}"
        seen_names.add(nm)
        order_val = int(p["order"]) if int(p["order"]) < 1000 else seq_idx
        custom_pins.append({
            "name": nm,
            "dx": int(p["wx"] - cx_sch),
            "dy": int(p["wy"] - cy_sch),
            "order": order_val,
            "side": str(p["side"]),
            "connected": bool(p["connected"]),
        })
    return custom_pins


def _build_grid_aligned_ic_geometry(
    el: Element,
    comp: ComponentModel,
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    pin_track_targets: Optional[Dict[Tuple[str, str], int]] = None,
) -> bool:
    """
    Build exact 16-unit schematic-grid `custom_bbox` and `custom_pins` on `comp`
    for every multi-pin `ic` (and multi-pin `opamp`/`opamp2` with `>= 4` extracted
    `ic_pins`).

    Projects `el.bbox` and every extracted `ic_pin` through `px_to_sch`,
    enforces collision-free minimum edge spacing (`>= 16` or `32` units) while
    keeping pins aligned with their real incoming wires, centers `(comp.x, comp.y)`
    on the 16-unit grid with `comp.rotation = "R0"`, and returns True if populated.
    """
    raw_ic_pins: Sequence[Any] = (
        (el.ic.ic_pins if el.ic is not None and el.ic.ic_pins else None)
        or (comp.annotations or {}).get("ic_pins")
        or ()
    )
    ic_pins: List[Pin] = [
        ip if isinstance(ip, Pin) else Pin.from_dict(ip)
        for ip in raw_ic_pins
    ]
    if comp.type == "ic":
        if not ic_pins:
            return False
    elif comp.type in ("opamp", "opamp2"):
        if len(ic_pins) < 4:
            return False
    else:
        return False

    bx, by, bw, bh = el.bbox
    wx0, wy0 = px_to_sch(float(bx), float(by))
    wx1, wy1 = px_to_sch(float(bx + bw), float(by + bh))
    if wx1 < wx0:
        wx0, wx1 = wx1, wx0
    if wy1 < wy0:
        wy0, wy1 = wy1, wy0
    box: _Box = (wx0, wy0, wx1, wy1)
    by_side = _ic_pins_by_side(el, ic_pins, px_to_sch, pin_track_targets)

    el_ic_shape = el.ic.ic_shape if el.ic is not None else None
    is_tri_opamp = (
        comp.type in ("opamp", "opamp2")
        or str(el_ic_shape or "").lower() == "triangle"
        or str((comp.annotations or {}).get("ic_shape") or "").lower() == "triangle"
    )
    tri_apex_dir = ""
    if is_tri_opamp:
        # Resolve apex early so sloped-edge pins sit on the diagonal walls, not the bbox corners
        tri_apex_dir = _triangle_apex_dir(el, comp, by_side)
        box = _fit_triangle_box(el, by_side, px_to_sch, box)

    box, step_h, step_v = _grow_ic_box(by_side, box, bool(pin_track_targets))
    placed_world, box = _place_ic_pins_on_edges(by_side, box, step_h, step_v)
    if not placed_world:
        return False
    if is_tri_opamp and tri_apex_dir in ("R", "L", "U", "D"):
        _snap_pins_to_triangle_walls(placed_world, box, tri_apex_dir)
    else:
        _snap_pins_to_box_edges(placed_world, box)

    wx0, wy0, wx1, wy1 = box
    cx_sch = snap_to_grid(0.5 * (wx0 + wx1))
    cy_sch = snap_to_grid(0.5 * (wy0 + wy1))
    comp.x = int(cx_sch)
    comp.y = int(cy_sch)
    comp.rotation = "R0"
    comp.custom_bbox = [int(wx0 - cx_sch), int(wy0 - cy_sch), int(wx1 - cx_sch), int(wy1 - cy_sch)]
    comp.custom_pins = _custom_pins_from_placed(placed_world, cx_sch, cy_sch)
    if is_tri_opamp:
        ann_c = comp.annotations if isinstance(comp.annotations, dict) else {}
        ann_c["ic_shape"] = "triangle"
        ann_c["apex_dir"] = tri_apex_dir
        if (
            el.ic is not None
            and el.ic.invert_polarity_flipped is not None
            and "invert_polarity_flipped" not in ann_c
        ):
            ann_c["invert_polarity_flipped"] = el.ic.invert_polarity_flipped
        comp.annotations = ann_c
    return True


IcObstacle = Tuple[int, int, int, int, Optional[str], Optional[int]]


def _get_ic_world_boxes(
    components: Sequence[ComponentModel],
    *,
    include_magnetic_cores: bool = True,
) -> List[IcObstacle]:
    """
    Return world IC/op-amp obstacle descriptors `(ix0, iy0, ix1, iy1, tri_apex_dir, tri_apex_coord)`.
    For rectangular DIP ICs, `tri_apex_dir` is `None`. For triangular op-amps, `tri_apex_dir`
    is `'R'|'L'|'U'|'D'` and `tri_apex_coord` is `apex_y` (for R/L) or `apex_x` (for U/D),
    so empty corners outside the sloped triangle edges NEVER clip neighboring wires!
    Tapped inductors (`ind`/`ind_tapped`) are excluded here (their axial body span is indexed
    in `two_pin_bodies` instead of a giant 64x80 IC wall), and coupled magnetic core corridors
    are appended cleanly when `include_magnetic_cores=True`.
    """
    boxes: List[IcObstacle] = []
    for comp in components:
        if comp.type in ("ind", "ind_tapped"):
            continue
        cb = getattr(comp, "custom_bbox", None)
        if not cb or len(cb) != 4:
            continue
        bx0, by0, bx1, by1 = int(cb[0]), int(cb[1]), int(cb[2]), int(cb[3])
        corners = [
            transform_point(bx0, by0, comp.rotation),
            transform_point(bx1, by0, comp.rotation),
            transform_point(bx0, by1, comp.rotation),
            transform_point(bx1, by1, comp.rotation),
        ]
        xs = [int(comp.x) + c[0] for c in corners]
        ys = [int(comp.y) + c[1] for c in corners]
        ix0, ix1 = min(xs), max(xs)
        iy0, iy1 = min(ys), max(ys)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        ann = comp.annotations or {}
        is_tri = (
            comp.type in ("opamp", "opamp2")
            or str(ann.get("ic_shape") or "").lower() == "triangle"
        )
        if is_tri:
            apex_dir = str(ann.get("apex_dir") or "R").upper()
            if apex_dir not in ("R", "L", "U", "D"):
                apex_dir = "R"
            apex_coord: int
            if apex_dir in ("R", "L"):
                ap_side = "R" if apex_dir == "R" else "L"
                ap_pins = [p for p in (comp.custom_pins or ()) if str(p.get("side", "")).upper() == ap_side]
                if len(ap_pins) == 1:
                    _, pdy = transform_point(int(ap_pins[0]["dx"]), int(ap_pins[0]["dy"]), comp.rotation)
                    apex_coord = int(comp.y) + pdy
                else:
                    apex_coord = int(round(0.5 * (iy0 + iy1)))
            else:
                ap_side = "B" if apex_dir == "D" else "T"
                ap_pins = [p for p in (comp.custom_pins or ()) if str(p.get("side", "")).upper() == ap_side]
                if len(ap_pins) == 1:
                    pdx, _ = transform_point(int(ap_pins[0]["dx"]), int(ap_pins[0]["dy"]), comp.rotation)
                    apex_coord = int(comp.x) + pdx
                else:
                    apex_coord = int(round(0.5 * (ix0 + ix1)))
            boxes.append((ix0, iy0, ix1, iy1, apex_dir, apex_coord))
        else:
            boxes.append((ix0, iy0, ix1, iy1, None, None))
    if include_magnetic_cores:
        boxes.extend(get_magnetic_core_obstacles(components))
    return boxes


def _ic_obstacle_horiz_span(box: Tuple[Any, ...], y: int) -> Optional[Tuple[int, int]]:
    """Return strict-interior X span `(x_lo, x_hi)` of `box` at row `y`, or `None` if outside."""
    ix0, iy0, ix1, iy1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if not (iy0 < y < iy1):
        return None
    tri_dir = box[4] if len(box) >= 6 else None
    if not tri_dir:
        return (ix0, ix1)
    apex_c = int(box[5]) if box[5] is not None else int(round(0.5 * (iy0 + iy1) if tri_dir in ("R", "L") else 0.5 * (ix0 + ix1)))
    if tri_dir == "R":
        frac = (y - iy0) / max(1.0, float(apex_c - iy0)) if y <= apex_c else (iy1 - y) / max(1.0, float(iy1 - apex_c))
        x_hi = int(math.floor(ix0 + max(0.0, min(1.0, frac)) * (ix1 - ix0)))
        return (ix0, x_hi) if x_hi > ix0 else None
    if tri_dir == "L":
        frac = (y - iy0) / max(1.0, float(apex_c - iy0)) if y <= apex_c else (iy1 - y) / max(1.0, float(iy1 - apex_c))
        x_lo = int(math.ceil(ix1 - max(0.0, min(1.0, frac)) * (ix1 - ix0)))
        return (x_lo, ix1) if ix1 > x_lo else None
    if tri_dir == "D":
        t = (y - iy0) / max(1.0, float(iy1 - iy0))
        x_lo = int(math.ceil(ix0 + t * (apex_c - ix0)))
        x_hi = int(math.floor(ix1 + t * (apex_c - ix1)))
        return (x_lo, x_hi) if x_hi > x_lo else None
    # "U"
    t = (iy1 - y) / max(1.0, float(iy1 - iy0))
    x_lo = int(math.ceil(ix0 + t * (apex_c - ix0)))
    x_hi = int(math.floor(ix1 + t * (apex_c - ix1)))
    return (x_lo, x_hi) if x_hi > x_lo else None


def _ic_obstacle_vert_span(box: Tuple[Any, ...], x: int) -> Optional[Tuple[int, int]]:
    """Return strict-interior Y span `(y_lo, y_hi)` of `box` at col `x`, or `None` if outside."""
    ix0, iy0, ix1, iy1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    if not (ix0 < x < ix1):
        return None
    tri_dir = box[4] if len(box) >= 6 else None
    if not tri_dir:
        return (iy0, iy1)
    apex_c = int(box[5]) if box[5] is not None else int(round(0.5 * (iy0 + iy1) if tri_dir in ("R", "L") else 0.5 * (ix0 + ix1)))
    if tri_dir == "R":
        t = (x - ix0) / max(1.0, float(ix1 - ix0))
        y_lo = int(math.ceil(iy0 + t * (apex_c - iy0)))
        y_hi = int(math.floor(iy1 + t * (apex_c - iy1)))
        return (y_lo, y_hi) if y_hi > y_lo else None
    if tri_dir == "L":
        t = (ix1 - x) / max(1.0, float(ix1 - ix0))
        y_lo = int(math.ceil(iy0 + t * (apex_c - iy0)))
        y_hi = int(math.floor(iy1 + t * (apex_c - iy1)))
        return (y_lo, y_hi) if y_hi > y_lo else None
    if tri_dir == "D":
        frac = (x - ix0) / max(1.0, float(apex_c - ix0)) if x <= apex_c else (ix1 - x) / max(1.0, float(ix1 - apex_c))
        y_hi = int(math.floor(iy0 + max(0.0, min(1.0, frac)) * (iy1 - iy0)))
        return (iy0, y_hi) if y_hi > iy0 else None
    # "U"
    frac = (x - ix0) / max(1.0, float(apex_c - ix0)) if x <= apex_c else (ix1 - x) / max(1.0, float(ix1 - apex_c))
    y_lo = int(math.ceil(iy1 - max(0.0, min(1.0, frac)) * (iy1 - iy0)))
    return (y_lo, iy1) if iy1 > y_lo else None


def _pt_in_ic_interior(px: int, py: int, ic_boxes: Sequence[Tuple[Any, ...]]) -> bool:
    for box in ic_boxes:
        sp = _ic_obstacle_horiz_span(box, py)
        if sp is not None and sp[0] < px < sp[1]:
            return True
    return False


def _seg_hits_ic_interior(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[Any, ...]],
) -> bool:
    """Return True if an orthogonal wire segment enters the strict interior of any IC/op-amp body."""
    if not ic_boxes:
        return False
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        for box in ic_boxes:
            sp = _ic_obstacle_horiz_span(box, y1)
            if sp is not None and lo < sp[1] and hi > sp[0]:
                return True
    elif x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        for box in ic_boxes:
            sp = _ic_obstacle_vert_span(box, x1)
            if sp is not None and lo < sp[1] and hi > sp[0]:
                return True
    return False



def _clip_seg_outside_ic_boxes(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    ic_boxes: Sequence[Tuple[Any, ...]],
) -> List[Tuple[int, int, int, int]]:
    """
    Clip an orthogonal wire segment against the strict interiors of all `ic_boxes`
    (respecting exact triangle slopes on triangular op-amps!) so wires terminate cleanly
    ON the IC/op-amp perimeter and NEVER cross through the body interior.
    """
    if not ic_boxes:
        return [(x1, y1, x2, y2)]
    if y1 == y2:
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        blockers = [sp for box in ic_boxes if (sp := _ic_obstacle_horiz_span(box, y1)) is not None]
        return [(a, y1, b, y1) for a, b in _subtract_open_intervals(lo, hi, blockers)] if blockers else [(x1, y1, x2, y2)]
    if x1 == x2:
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        blockers = [sp for box in ic_boxes if (sp := _ic_obstacle_vert_span(box, x1)) is not None]
        return [(x1, a, x1, b) for a, b in _subtract_open_intervals(lo, hi, blockers)] if blockers else [(x1, y1, x2, y2)]
    return [(x1, y1, x2, y2)]


def _clip_seg_outside_2pin_bodies(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    h_bodies_by_y: Dict[int, List[Tuple[int, int]]],
    v_bodies_by_x: Dict[int, List[Tuple[int, int]]],
) -> List[Tuple[int, int, int, int]]:
    """
    Clip an orthogonal wire segment against collinear 2-pin component body spans `(blo, bhi)`
    so long dense-sheet wires whose endpoints intrude past a scaled 64-80u LTspice symbol
    terminate cleanly ON the pin coordinate instead of being dropped whole.
    """
    if y1 == y2:
        blockers = h_bodies_by_y.get(y1)
        if not blockers:
            return [(x1, y1, x2, y2)]
        lo, hi = (x1, x2) if x1 <= x2 else (x2, x1)
        return [(a, y1, b, y1) for a, b in _subtract_open_intervals(lo, hi, blockers)]
    if x1 == x2:
        blockers = v_bodies_by_x.get(x1)
        if not blockers:
            return [(x1, y1, x2, y2)]
        lo, hi = (y1, y2) if y1 <= y2 else (y2, y1)
        return [(x1, a, x1, b) for a, b in _subtract_open_intervals(lo, hi, blockers)]
    return [(x1, y1, x2, y2)]



build_grid_aligned_ic_geometry = _build_grid_aligned_ic_geometry
