"""
CAD Schematic Grid Placement, Wire-Track Alignment & Pre-Routing Separation.

Layer 1 of ``backend.recognition.layout`` (depends ONLY on ``pin_binding``):
  - Orientation reconciliation & pin-to-traced-net binding delegated to and re-exported
    from ``pin_binding.py`` (``_align_component_orientations_to_trace``,
    ``_bind_transistor_pins``, ``_assign_component_pin_nets``,
    ``_reconcile_partial_border_components``, etc.)
  - Length-weighted unified 16-unit wire-track clustering (``_build_snapped_wire_tracks``)
  - Wire-track-first component alignment locking coupled magnetic groups
    (``_WireTrackAligner``, ``_align_components_to_wire_tracks``)
  - Pre-routing grid pin collision resolution (``_resolve_grid_pin_collisions``) and
    collinear overlapping 2-pin body separation (``_separate_overlapping_2pin_bodies``)
  - Placed pin & obstacle indexing (``_ProjectedPinIndex``, ``_index_projected_pins``)
  - Clean top-level placement orchestrator (``place_components_on_grid``) strictly separated
    from pure A* net routing (``backend.recognition.layout.router``).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from backend.common.geometry import point_to_segment_dist
from backend.models import ComponentModel
from backend.recognition.core.types import Element
from backend.recognition.wires.schema import (
    GraphTraceResult,
    TraceSegment,
    _POLARIZED_2PIN_TYPES,
    _SYMMETRIC_2PIN_TYPES,
    _TRANSISTOR_TYPES,
    _VISION_PIN_TO_LTSPICE,
)
from backend.vector_decomp.ic_geometry import (
    IcObstacle,
    _build_grid_aligned_ic_geometry,
    _get_ic_world_boxes,
    _pt_in_ic_interior,
)
from backend.vector_decomp.magnetic_grouping import (
    align_magnetic_groups_on_grid,
    attach_extra_ind_spine_taps,
)
from backend.vintage_library import (
    GRID_SIZE,
    get_world_pins,
    is_inline_transistor,
    snap_to_grid,
)

from .pin_binding import (
    _FLIP_180,
    _align_component_orientations_to_trace,
    _align_two_pin_orientation,
    _assign_2pin_along_world_axis,
    _assign_3pin_crystal_pins,
    _assign_axial_plus_side_pins,
    _assign_component_pin_nets,
    _assign_custom_ic_pins,
    _assign_named_keypoint_touches,
    _assign_remaining_pins_by_geometry,
    _assign_touches_to_world_pins,
    _bind_transistor_pins,
    _get_ic_pins,
    _is_anchored_net,
    _pt_to_segment_dist,
    _reconcile_partial_border_components,
    _set_rotation_preserving_pin_midpoint,
)


SchPt = Tuple[int, int]  # Schematic grid coordinates (x, y) in multiples of GRID_SIZE (16)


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
        el: Element,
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
        for p in (el.pins or ()):
            if p.x is not None and p.y is not None and name_map.get(str(p.name or ""), str(p.name or "")) == pname:
                return float(p.x), float(p.y)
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
        el: Element,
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
    comp_elements: Sequence[Element],
    components: Sequence[ComponentModel],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
) -> None:
    """Anchor each connected IC / op-amp pin's `custom_pins` coordinate onto its wire's track."""
    for c_idx, (el, comp) in enumerate(zip(comp_elements, components)):
        if not comp.custom_pins or comp.type not in ("ic", "opamp", "opamp2"):
            continue
        ic_pins_meta = _get_ic_pins(el, comp)
        if not ic_pins_meta:
            continue
        pin_assign = al.comp_pin_tnet.get(comp.id, {})
        touches = al.trace.comp_touches.get(c_idx, [])
        bx, by, bw, bh = el.bbox
        pin_targets: Dict[Tuple[str, str], int] = {}

        for idx_p, ip in enumerate(ic_pins_meta, start=1):
            if ip.connected is False:
                continue
            pname = str("" if ip.pin is None else ip.pin).strip() or str(idx_p)
            ix = float(ip.port_x if ip.port_x is not None else (ip.x if ip.x is not None else el.cx))
            iy = float(ip.port_y if ip.port_y is not None else (ip.y if ip.y is not None else el.cy))
            side = str(ip.side or "").upper()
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
            raw_gx, raw_gy = px_to_sch(
                float(ip.x if ip.x is not None else ix),
                float(ip.y if ip.y is not None else iy),
            )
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
    el: Element,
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
    comp_elements: Sequence[Element],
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
    el: Element,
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
    comp_elements: Sequence[Element],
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
    comp_elements: Sequence[Element],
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
    comp_elements: Sequence[Element],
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
    al = _WireTrackAligner(trace, comp_pin_tnet, seg_grid_map)
    if trace.traced_segments:
        _anchor_ic_pins_to_tracks(al, comp_elements, components, px_to_sch)
    al.start_locking(components)
    mag_locked = align_magnetic_groups_on_grid(al, comp_elements, components, comp_pin_tnet)
    if trace.traced_segments:
        _align_transistors_to_tracks(al, comp_elements, components)
        _align_two_pins_to_tracks(al, comp_elements, components, locked_indices=mag_locked)
        _align_ext_ports_to_tracks(al, comp_elements, components)


def _separate_overlapping_2pin_bodies(
    components: Sequence[ComponentModel],
    comp_pin_tnet: Dict[str, Dict[str, str]],
    *,
    step: int = GRID_SIZE,
) -> None:
    """Minimally nudge collinear 2-pin components whose grid bodies strictly overlap
    (e.g. stacked series diodes snapped 32u apart on a 64u body) so neither pin is trapped
    inside the other component's hard body span."""
    # Index all pin coordinates for collision checking
    def _all_pin_nets(exclude_ids: Set[str]) -> Dict[SchPt, str]:
        occ_p: Dict[SchPt, str] = {}
        for c in components:
            if c.id in exclude_ids:
                continue
            pa = comp_pin_tnet.get(c.id, {})
            for wp in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins):
                pt = (int(wp["x"]), int(wp["y"]))
                occ_p[pt] = pa.get(wp["name"], f"__NC_{c.id}_{wp['name']}")
        return occ_p

    two_pins: List[Tuple[ComponentModel, str, int, int, int]] = []  # (comp, orient, fixed, lo, hi)
    for c in components:
        if c.custom_pins or (c.annotations or {}).get("magnetic_group_id"):
            continue
        wps = get_world_pins(c.type, c.x, c.y, c.rotation)
        if len(wps) != 2:
            continue
        p0 = (int(wps[0]["x"]), int(wps[0]["y"]))
        p1 = (int(wps[1]["x"]), int(wps[1]["y"]))
        if p0[0] == p1[0] and p0[1] != p1[1]:
            two_pins.append((c, "V", p0[0], min(p0[1], p1[1]), max(p0[1], p1[1])))
        elif p0[1] == p1[1] and p0[0] != p1[0]:
            two_pins.append((c, "H", p0[1], min(p0[0], p1[0]), max(p0[0], p1[0])))

    by_track: Dict[Tuple[str, int], List[Tuple[ComponentModel, int, int]]] = defaultdict(list)
    for c, ori, fix, lo, hi in two_pins:
        by_track[(ori, fix)].append((c, lo, hi))

    for (ori, _fix), items in by_track.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda it: (it[1], it[2]))
        for idx in range(len(items) - 1):
            ca, loa, hia = items[idx]
            cb, lob, hib = items[idx + 1]
            if lob >= hia:
                continue
            overlap = hia - lob
            if overlap <= 0 or overlap > 4 * step:
                continue
            occ_other = _all_pin_nets({ca.id, cb.id})

            def _pair_ok(da: int, db: int) -> bool:
                dax, day = (da, 0) if ori == "H" else (0, da)
                dbx, dby = (db, 0) if ori == "H" else (0, db)
                pts_a: Dict[SchPt, str] = {}
                pa = comp_pin_tnet.get(ca.id, {})
                for wp in get_world_pins(ca.type, ca.x + dax, ca.y + day, ca.rotation):
                    pt = (int(wp["x"]), int(wp["y"]))
                    nm = pa.get(wp["name"], f"__NC_{ca.id}_{wp['name']}")
                    if pt in occ_other and occ_other[pt] != nm:
                        return False
                    pts_a[pt] = nm
                pb = comp_pin_tnet.get(cb.id, {})
                for wp in get_world_pins(cb.type, cb.x + dbx, cb.y + dby, cb.rotation):
                    pt = (int(wp["x"]), int(wp["y"]))
                    nm = pb.get(wp["name"], f"__NC_{cb.id}_{wp['name']}")
                    if pt in occ_other and occ_other[pt] != nm:
                        return False
                    if pt in pts_a and pts_a[pt] != nm:
                        return False
                return True

            # Try balanced split first (minimum displacement for each), then single-side push
            half_a = -((overlap // (2 * step)) * step)
            half_b = overlap + half_a
            # Also prefer leaving a 16u wire gap if possible, else 0u abutment (touching same-net pins)
            candidates = [
                (half_a, half_b),
                (0, overlap),
                (-overlap, 0),
                (half_a - step, half_b),
                (half_a, half_b + step),
            ]
            for da, db in candidates:
                if (loa + da) + (hia - loa) <= (lob + db) and _pair_ok(da, db):
                    if ori == "H":
                        ca.x += da
                        cb.x += db
                    else:
                        ca.y += da
                        cb.y += db
                    items[idx] = (ca, loa + da, hia + da)
                    items[idx + 1] = (cb, lob + db, hib + db)
                    break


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


@dataclass
class GridPlacementResult:
    """Output of the pre-routing CAD component placement phase (`place_components_on_grid`)."""

    comp_pin_tnet: Dict[str, Dict[str, str]]
    seg_grid_map: Dict[int, Tuple[int, int, int, int]]
    pins: _ProjectedPinIndex
    ic_world_boxes: List[IcObstacle]
    valid_proj_nets: Set[str]
    tr_pins: Dict[int, Dict[str, str]] = field(default_factory=dict)


def place_components_on_grid(
    trace: GraphTraceResult,
    comp_elements: List[Element],
    components: List[ComponentModel],
    px_to_sch: Callable[[float, float], Tuple[int, int]],
    *,
    seam_sch_bounds: Optional[Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]] = None,
    bind_transistor_fn: Optional[Callable[..., Any]] = None,
) -> GridPlacementResult:
    """
    Run the complete CAD component placement phase strictly before A* wire routing:
      1. Grid-aligned multi-pin IC/op-amp geometry synthesis (for any unbuilt custom pins).
      2. Rare 5+ pin coil spine tap attachment (`attach_extra_ind_spine_taps`).
      3. 2-pin axis + unverified polcap polarity + 8-way transistor chirality alignment.
      4. Component pin-to-traced-net assignment across all component families.
      5. Unified 16-unit wire track clustering (`seg_grid_map`).
      6. Wire-track-first component alignment (IC pins, coupled magnetic groups,
         transistors, 2-pin passives/varres, external ports).
      7. Partial border-clipped component reconciliation.
      8. Grid pin collision resolution & overlapping collinear 2-pin body separation.
      9. Placed pin & obstacle indexing (`_ProjectedPinIndex`, `ic_world_boxes`, `valid_proj_nets`).
    """
    for el, comp in zip(comp_elements, components):
        if not comp.custom_pins:
            _build_grid_aligned_ic_geometry(el, comp, px_to_sch)
    attach_extra_ind_spine_taps(trace, comp_elements, components)
    tr_pins = _align_component_orientations_to_trace(
        trace,
        comp_elements,
        components,
        bind_transistor_fn=bind_transistor_fn if bind_transistor_fn is not None else _bind_transistor_pins,
    )

    comp_pin_tnet = _assign_component_pin_nets(trace, comp_elements, components, tr_pins)
    seg_grid_map = _build_snapped_wire_tracks(trace.traced_segments, px_to_sch)

    if not components:
        return GridPlacementResult(
            comp_pin_tnet=comp_pin_tnet,
            seg_grid_map=seg_grid_map,
            pins=_ProjectedPinIndex(),
            ic_world_boxes=[],
            valid_proj_nets=set(),
            tr_pins=tr_pins,
        )

    _align_components_to_wire_tracks(trace, comp_elements, components, comp_pin_tnet, seg_grid_map, px_to_sch)
    _reconcile_partial_border_components(trace, comp_elements, components, comp_pin_tnet, px_to_sch)
    _resolve_grid_pin_collisions(components, comp_pin_tnet)
    _separate_overlapping_2pin_bodies(components, comp_pin_tnet)
    pins = _index_projected_pins(components, comp_pin_tnet)
    ic_world_boxes = _get_ic_world_boxes(components)

    valid_proj_nets: Set[str] = set(pins.tnet_to_pin_coords.keys())
    if seam_sch_bounds is not None:
        sx_lo, sy_lo, sx_hi, sy_hi = seam_sch_bounds
        net_sides: Dict[str, Set[str]] = defaultdict(set)
        for s in trace.traced_segments:
            if s.net_name in valid_proj_nets:
                continue
            gx1, gy1, gx2, gy2 = seg_grid_map.get(s.id) or (*px_to_sch(s.x1, s.y1), *px_to_sch(s.x2, s.y2))
            for px, py in ((gx1, gy1), (gx2, gy2)):
                if sx_lo is not None and px <= sx_lo:
                    net_sides[s.net_name].add("L")
                if sx_hi is not None and px >= sx_hi:
                    net_sides[s.net_name].add("R")
                if sy_lo is not None and py <= sy_lo:
                    net_sides[s.net_name].add("T")
                if sy_hi is not None and py >= sy_hi:
                    net_sides[s.net_name].add("B")
        for net_nm, sides in net_sides.items():
            if len(sides) >= 2:
                valid_proj_nets.add(net_nm)

    return GridPlacementResult(
        comp_pin_tnet=comp_pin_tnet,
        seg_grid_map=seg_grid_map,
        pins=pins,
        ic_world_boxes=ic_world_boxes,
        valid_proj_nets=valid_proj_nets,
        tr_pins=tr_pins,
    )


__all__ = [
    "GridPlacementResult",
    "SchPt",
    "_FLIP_180",
    "_ProjectedPinIndex",
    "_WireTrackAligner",
    "_align_component_orientations_to_trace",
    "_align_components_to_wire_tracks",
    "_align_ext_ports_to_tracks",
    "_align_transistors_to_tracks",
    "_align_two_pin_orientation",
    "_align_two_pins_to_tracks",
    "_anchor_ic_pins_to_tracks",
    "_assign_2pin_along_world_axis",
    "_assign_3pin_crystal_pins",
    "_assign_axial_plus_side_pins",
    "_assign_component_pin_nets",
    "_assign_custom_ic_pins",
    "_assign_named_keypoint_touches",
    "_assign_remaining_pins_by_geometry",
    "_assign_touches_to_world_pins",
    "_bind_transistor_pins",
    "_build_snapped_wire_tracks",
    "_get_ic_pins",
    "_index_projected_pins",
    "_is_anchored_net",
    "_pt_to_segment_dist",
    "_reconcile_partial_border_components",
    "_resolve_grid_pin_collisions",
    "_separate_overlapping_2pin_bodies",
    "_set_rotation_preserving_pin_midpoint",
    "_transistor_track_shift",
    "_two_pin_track_shift",
    "place_components_on_grid",
]
