"""
Pin probing, component rim walking, Union-Find net tracing, wire repair hooks,
border-exit port promotion, and unanchored pixel-segment pruning.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..common.geometry import UnionFind, point_to_segment_dist
from ..common.scale import param as _sp, px as _spx
from .schema import AnnotatedTextToken, DetectedElement
from .wire_mask import (
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    _CroppedMask,
    _DIR_VECS,
    _IntUnionFind,
    _MaskLike,
    _TRANSISTOR_TYPES,
    _gnd_anchor_px,
    _is_global_rail_flag_name,
    _is_tapped_coil,
    _line_ink_fraction,
)
from .wire_repair import repair_disconnected_wires_and_pins


_RawTouch = Tuple[float, float, int, Optional[str], Optional[str], int, bool]
# (c_idx, x, y, port_name, side, is_vis, other_c_idx, other_x, other_y, steps)
_DirectBridge = Tuple[int, float, float, Optional[str], Optional[str], bool, int, float, float, int]


def _recover_transistor_rim_tees(
    comp_elements: Sequence[DetectedElement],
    h_segs: Sequence[TraceSegment],
    v_segs: Sequence[TraceSegment],
    rim_ink_bin: np.ndarray,
    uf: _IntUnionFind,
    raw_junctions: List[Tuple[float, float, int, int, str]],
) -> None:
    """
    Re-unify orthogonal H + V wire endpoints converging on a verified ink dot inside the
    outer rim band (0.72r..1.18r) of a large circled transistor, where the transistor body
    mask would otherwise sever the T-junction.
    """
    h, w = rim_ink_bin.shape[:2]
    for el_tr in comp_elements:
        if el_tr.comp_type not in _TRANSISTOR_TYPES:
            continue
        tbx, tby, tbw, tbh = el_tr.bbox
        tr_r = 0.5 * max(float(tbw), float(tbh))
        if tr_r < 22.0:
            continue
        rim_tol = max(16.0, min(32.0, 0.16 * max(float(tbw), float(tbh))))
        near_h = [
            hs for hs in h_segs
            if (tby - rim_tol <= hs.y1 <= tby + tbh + rim_tol)
            and (
                (tbx - rim_tol <= hs.x1 <= tbx + tbw + rim_tol)
                or (tbx - rim_tol <= hs.x2 <= tbx + tbw + rim_tol)
            )
        ]
        near_v = [
            vs for vs in v_segs
            if (tbx - rim_tol <= vs.x1 <= tbx + tbw + rim_tol)
            and (
                (tby - rim_tol <= vs.y1 <= tby + tbh + rim_tol)
                or (tby - rim_tol <= vs.y2 <= tby + tbh + rim_tol)
            )
        ]
        for hs in near_h:
            hx_lo, hx_hi = min(hs.x1, hs.x2), max(hs.x1, hs.x2)
            for vs in near_v:
                vy_lo, vy_hi = min(vs.y1, vs.y2), max(vs.y1, vs.y2)
                ix, iy = int(round(vs.x1)), int(round(hs.y1))
                if not (0 <= ix < w and 0 <= iy < h):
                    continue
                dh = 0.0 if (hx_lo <= ix <= hx_hi) else min(abs(ix - hx_lo), abs(ix - hx_hi))
                dv = 0.0 if (vy_lo <= iy <= vy_hi) else min(abs(iy - vy_lo), abs(iy - vy_hi))
                if dh > rim_tol or dv > rim_tol or (dh == 0.0 and dv == 0.0):
                    continue
                d_center = math.hypot(float(ix) - el_tr.cx, float(iy) - el_tr.cy)
                if not (0.72 * tr_r <= d_center <= 1.18 * tr_r):
                    continue
                # Verify real ink at the rim junction and along both short gaps
                patch_r = rim_ink_bin[max(0, iy - 3) : min(h, iy + 4), max(0, ix - 3) : min(w, ix + 4)]
                if patch_r.size == 0 or float(np.mean(patch_r > 0)) < 0.45:
                    continue
                hx_end = hx_lo if abs(ix - hx_lo) <= abs(ix - hx_hi) else hx_hi
                vy_end = vy_lo if abs(iy - vy_lo) <= abs(iy - vy_hi) else vy_hi
                if dh > 2.0 and _line_ink_fraction(rim_ink_bin, float(ix), float(iy), hx_end, hs.y1, pad=2) < 0.55:
                    continue
                if dv > 2.0 and _line_ink_fraction(rim_ink_bin, float(ix), float(iy), vs.x1, vy_end, pad=2) < 0.55:
                    continue
                uf.union(hs.id, vs.id)
                raw_junctions.append((float(ix), float(iy), 3, hs.id, "tr_rim_tee"))


def _build_seg_owner_image(
    h: int,
    w: int,
    trace_segs: Sequence[TraceSegment],
    crossing_zones: Sequence[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Per-pixel owning segment id (-1 none, -2 insulated crossing patch)."""
    seg_owner_img = np.full((h, w), -1, dtype=np.int32)
    for s in trace_segs:
        thick = max(2, int(round(s.hw * 2.0)) + 1)
        cv2.line(
            seg_owner_img,
            (int(round(s.x1)), int(round(s.y1))),
            (int(round(s.x2)), int(round(s.y2))),
            s.id,
            thick,
        )
    for cx_z, cy_z, rx_z, ry_z in crossing_zones:
        seg_owner_img[
            max(0, cy_z - ry_z) : min(h, cy_z + ry_z + 1),
            max(0, cx_z - rx_z) : min(w, cx_z + rx_z + 1),
        ] = -2
    return seg_owner_img


def _build_comp_owner_image(h: int, w: int, el_masks: Sequence[_MaskLike]) -> np.ndarray:
    comp_owner_img = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        if isinstance(m, _CroppedMask):
            m.stamp_value(comp_owner_img, c_idx)
        else:
            comp_owner_img[m > 0] = c_idx
    return comp_owner_img


def _build_border_px_mask(
    h: int,
    w: int,
    border_tracks: Sequence[Tuple[str, float, float, float]],
    dotted_mask: Optional[np.ndarray],
    seg_owner_img: np.ndarray,
) -> np.ndarray:
    """Pixels of dashed/dotted borders that are not part of a Tier-1 wire segment."""
    border_px_mask = np.zeros((h, w), dtype=np.uint8)
    for bo, bc, ba, bb in border_tracks:
        if bo == "H":
            cv2.line(border_px_mask, (int(round(ba)), int(round(bc))), (int(round(bb)), int(round(bc))), 255, 5)
        else:
            cv2.line(border_px_mask, (int(round(bc)), int(round(ba))), (int(round(bc)), int(round(bb))), 255, 5)
    if dotted_mask is not None and dotted_mask.shape == border_px_mask.shape:
        border_px_mask = cv2.bitwise_or(border_px_mask, dotted_mask)
    border_px_mask[seg_owner_img >= 0] = 0
    return border_px_mask


_NBRS8: Tuple[Tuple[int, int], ...] = ((-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1))


class _PinProber:
    """Pixel-level probing primitives over the segment/component owner images."""

    def __init__(
        self,
        seg_owner_img: np.ndarray,
        comp_owner_img: np.ndarray,
        walkable_bin: np.ndarray,
        gnd_seed_mask: np.ndarray,
    ) -> None:
        self.h, self.w = seg_owner_img.shape[:2]
        self.seg_owner_img = seg_owner_img
        self.comp_owner_img = comp_owner_img
        self.walkable_bin = walkable_bin
        self.gnd_seed_mask = gnd_seed_mask

    def gap_path_is_clear(self, vx: int, vy: int, nx: int, ny: int, src_comp_idx: int) -> bool:
        """Straight pixel bridge (vx, vy) -> (nx, ny) crosses no foreign component or crossing (-2)."""
        comp_owner_img = self.comp_owner_img
        seg_owner_img = self.seg_owner_img
        n_st = max(2, int(round(math.hypot(nx - vx, ny - vy))))
        for k in range(1, n_st):
            t_f = k / float(n_st)
            mx = int(round(vx + (nx - vx) * t_f))
            my = int(round(vy + (ny - vy) * t_f))
            oc = int(comp_owner_img[my, mx])
            if oc >= 0 and oc != src_comp_idx:
                return False
            if int(seg_owner_img[my, mx]) == -2:
                return False
        return True

    def bounded_stub_walk(
        self,
        seed_pixels: List[Tuple[int, int]],
        src_comp_idx: int,
        max_steps: int = 32,
        max_euclid: float = 30.0,
        gap_r: int = 3,
    ) -> Tuple[Optional[int], List[Tuple[int, int, int, int]], bool]:
        """
        BFS from seed pixels along walkable ink, stopping at the first Tier-1 wire segment
        (never crossing it or entering a crossing zone) or an adjacent component body.
        Returns (segment id, direct component hits, touched ground seed).
        """
        if not seed_pixels:
            return None, [], False
        h, w = self.h, self.w
        seg_owner_img = self.seg_owner_img
        comp_owner_img = self.comp_owner_img
        walkable_bin = self.walkable_bin
        gnd_seed_mask = self.gnd_seed_mask
        sx0 = sum(p[0] for p in seed_pixels) / float(len(seed_pixels))
        sy0 = sum(p[1] for p in seed_pixels) / float(len(seed_pixels))
        q: deque = deque()
        visited: Set[Tuple[int, int]] = set()
        for px_s, py_s in seed_pixels:
            if 0 <= px_s < w and 0 <= py_s < h and (px_s, py_s) not in visited:
                visited.add((px_s, py_s))
                q.append((px_s, py_s, 0))

        best_seg: Optional[int] = None
        best_seg_dist = 999
        direct_hits: List[Tuple[int, int, int, int]] = []
        hit_gnd = False

        while q:
            x, y, d = q.popleft()
            if best_seg is not None and d > best_seg_dist + 2:
                continue
            if gnd_seed_mask[y, x] > 0:
                hit_gnd = True
            s_id = int(seg_owner_img[y, x])
            if s_id >= 0:
                if d < best_seg_dist:
                    best_seg_dist = d
                    best_seg = s_id
                continue
            if s_id == -2:
                continue
            if d >= max_steps:
                continue

            for dx, dy in _NBRS8:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h or (nx, ny) in visited:
                    continue
                oc = int(comp_owner_img[ny, nx])
                if oc >= 0 and oc != src_comp_idx:
                    if d <= 24:
                        eu = math.hypot(nx - sx0, ny - sy0)
                        if d <= 1.85 * eu + 5.0:
                            direct_hits.append((oc, nx, ny, d))
                    continue
                if not walkable_bin[ny, nx]:
                    continue
                if math.hypot(nx - sx0, ny - sy0) > max_euclid:
                    continue
                visited.add((nx, ny))
                q.append((nx, ny, d + 1))

        # Scan-gap fallback: bridge up to `gap_r` px from the walked stub to a nearby Tier-1
        # wire, strictly outside foreign bodies and crossing zones.
        if best_seg is None and visited and gap_r > 0:
            best_gap_d2 = gap_r * gap_r + 1
            for vx, vy in visited:
                for dy in range(-gap_r, gap_r + 1):
                    ny = vy + dy
                    if ny < 0 or ny >= h:
                        continue
                    for dx in range(-gap_r, gap_r + 1):
                        nx = vx + dx
                        if nx < 0 or nx >= w:
                            continue
                        d2 = dx * dx + dy * dy
                        if d2 == 0 or d2 >= best_gap_d2:
                            continue
                        s_id = int(seg_owner_img[ny, nx])
                        if s_id >= 0 and self.gap_path_is_clear(vx, vy, nx, ny, src_comp_idx):
                            best_gap_d2 = d2
                            best_seg = s_id

        return best_seg, direct_hits, hit_gnd

    def probe_corridor_seeds(
        self,
        px_f: float,
        py_f: float,
        ox: float,
        oy: float,
        max_step_out: int,
        perp_half: int,
        c_idx: int,
    ) -> List[Tuple[int, int]]:
        """Step outward along (ox, oy) within +-perp_half, stopping before foreign bodies or crossings (-2)."""
        h, w = self.h, self.w
        seg_owner_img = self.seg_owner_img
        comp_owner_img = self.comp_owner_img
        walkable_bin = self.walkable_bin
        seeds: List[Tuple[int, int]] = []
        seen_s: Set[Tuple[int, int]] = set()
        for step in range(-2, max_step_out + 1):
            cx_s = px_f + ox * step
            cy_s = py_f + oy * step
            cxi, cyi = int(round(cx_s)), int(round(cy_s))
            if step >= 2 and 0 <= cxi < w and 0 <= cyi < h:
                oc_c = int(comp_owner_img[cyi, cxi])
                if (oc_c >= 0 and oc_c != c_idx) or int(seg_owner_img[cyi, cxi]) == -2:
                    break
            hit_tier1 = False
            for off in range(-perp_half, perp_half + 1):
                sx_i = int(round(cx_s - oy * off))
                sy_i = int(round(cy_s + ox * off))
                if 0 <= sx_i < w and 0 <= sy_i < h and (sx_i, sy_i) not in seen_s:
                    if int(seg_owner_img[sy_i, sx_i]) == -2:
                        continue
                    oc = int(comp_owner_img[sy_i, sx_i])
                    if oc >= 0 and oc != c_idx:
                        continue
                    if walkable_bin[sy_i, sx_i] and oc != c_idx:
                        seen_s.add((sx_i, sy_i))
                        seeds.append((sx_i, sy_i))
                        if int(seg_owner_img[sy_i, sx_i]) >= 0:
                            hit_tier1 = True
            if (hit_tier1 or len(seeds) >= 4) and step >= 2:
                break
        return seeds


@dataclass
class _TraceState:
    """Mutable connectivity state shared by the probing / repair / naming stages."""
    uf: _IntUnionFind
    next_node_id: int
    gnd_node_id: int
    raw_touches: Dict[int, List[_RawTouch]] = field(default_factory=lambda: defaultdict(list))
    direct_bridge_records: List[_DirectBridge] = field(default_factory=list)

    def new_node(self) -> int:
        nid = self.next_node_id
        self.next_node_id += 1
        self.uf.add(nid)
        return nid


def _nearest_segment_id(
    trace_segs: Sequence[TraceSegment], px: float, py: float, max_d: float
) -> Optional[int]:
    """Id of the segment strictly closer than `max_d` to (px, py) (first wins on ties)."""
    best_sid: Optional[int] = None
    best_d = max_d
    for s in trace_segs:
        d_s = point_to_segment_dist(px, py, s.x1, s.y1, s.x2, s.y2)
        if d_s < best_d:
            best_d = d_s
            best_sid = s.id
    return best_sid


def _unify_ground_symbols(
    valid_gnds: Sequence[DetectedElement],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Union every wire reached from a valid ground symbol onto the GND node."""
    h, w = prober.h, prober.w
    for g in valid_gnds:
        tx, ty = _gnd_anchor_px(g)
        r_g = max(5, int(round(stroke_w * 2.2)))
        y0_g, y1_g = max(0, ty - r_g), min(h, ty + r_g // 2 + 1)
        x0_g, x1_g = max(0, tx - r_g), min(w, tx + r_g + 1)
        ys_g, xs_g = np.nonzero(prober.walkable_bin[y0_g:y1_g, x0_g:x1_g])
        seeds = [(int(x + x0_g), int(y + y0_g)) for y, x in zip(ys_g, xs_g)]
        seg_id, _, _ = prober.bounded_stub_walk(seeds, -1, max_steps=24, max_euclid=24.0)
        if seg_id is not None:
            state.uf.union(state.gnd_node_id, seg_id)


def _probe_ext_port(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    trace_segs: Sequence[TraceSegment],
    stroke_w: float,
    state: _TraceState,
) -> None:
    """
    1-pin external port: wires may arrive/depart on any of the 4 sides of the terminal
    post. Probe all sides, unify every wire touching the post (pass-through stays
    continuous) and record a pin "1" touch.
    """
    uf = state.uf
    bx, by, bw, bh = el.bbox
    port0 = el.ports[0] if el.ports else {"name": "1", "x": el.cx, "y": el.cy, "side": "C"}
    px_f = float(port0.get("x", el.cx))
    py_f = float(port0.get("y", el.cy))
    is_vis = port0.get("source") in ("vision", "fused")
    rad_ep = max(6.0, float((el.annotations or {}).get("radius") or 0.5 * max(bw, bh)))
    step_out = max(16, int(math.ceil(rad_ep)) + max(12, int(round(stroke_w * 4.0))))
    perp_ep = max(4, min(10, int(round(max(stroke_w * 1.6, rad_ep * 0.45)))))
    attached_sids: List[int] = []
    hit_any_gnd = False
    for cx_chk, cy_chk in ((px_f, py_f), (el.cx, el.cy)):
        cxi, cyi = int(round(cx_chk)), int(round(cy_chk))
        if 0 <= cxi < prober.w and 0 <= cyi < prober.h:
            sid0 = int(prober.seg_owner_img[cyi, cxi])
            if sid0 >= 0 and sid0 not in attached_sids:
                attached_sids.append(sid0)
    for dname, (ox, oy) in _DIR_VECS.items():
        seeds_ep = prober.probe_corridor_seeds(el.cx, el.cy, ox, oy, step_out, perp_ep, c_idx)
        if not seeds_ep and math.hypot(px_f - el.cx, py_f - el.cy) >= 2.0:
            seeds_ep = prober.probe_corridor_seeds(px_f, py_f, ox, oy, step_out, perp_ep, c_idx)
        if not seeds_ep:
            continue
        seg_id, _, hit_gnd = prober.bounded_stub_walk(
            seeds_ep,
            c_idx,
            max_steps=32,
            max_euclid=max(32.0, rad_ep + 24.0),
            gap_r=4,
        )
        if hit_gnd:
            hit_any_gnd = True
        if seg_id is not None and seg_id not in attached_sids:
            attached_sids.append(seg_id)
    if not attached_sids:
        # Nearest Tier-1 wire fallback within terminal radius + tolerance
        best_sid = _nearest_segment_id(trace_segs, px_f, py_f, max(20.0, rad_ep + 14.0))
        if best_sid is not None:
            attached_sids.append(best_sid)
    if attached_sids:
        for other_sid in attached_sids[1:]:
            uf.union(attached_sids[0], other_sid)
        if hit_any_gnd:
            uf.union(state.gnd_node_id, attached_sids[0])
        state.raw_touches[c_idx].append((px_f, py_f, attached_sids[0], "1", "C", 0, is_vis))
    elif hit_any_gnd:
        state.raw_touches[c_idx].append((px_f, py_f, state.gnd_node_id, "1", "C", 0, is_vis))


def _transistor_control_side(el: DetectedElement) -> Optional[str]:
    """Side of the B/G control pin of a transistor, if declared."""
    for pt_c in el.ports:
        if str(pt_c.get("name", "")).upper() in ("B", "G") and pt_c.get("side") in _DIR_VECS:
            return str(pt_c["side"])
    return None


def _port_probe_directions(
    el: DetectedElement,
    port: Dict[str, Any],
    is_transistor: bool,
    tr_ctrl_side: Optional[str],
) -> List[Tuple[float, float]]:
    """Deduplicated outward probe directions for one keypoint/port."""
    px_f = float(port["x"])
    py_f = float(port["y"])
    pname = port.get("name")
    pside = port.get("side")
    exit_dir = port.get("lead_exit_dir")
    dx_o = px_f - el.cx
    dy_o = py_f - el.cy
    dlen = math.hypot(dx_o, dy_o)
    rad_vec = (dx_o / dlen, dy_o / dlen) if dlen >= 2.0 else _DIR_VECS.get(str(pside or ""), (0.0, -1.0))

    cand_dirs: List[Tuple[float, float]] = []
    is_ind_tap = (
        el.comp_type in ("ind", "ind_tapped")
        and (
            bool(port.get("is_middle_tap"))
            or str(pname or "").strip().lower().startswith("tap")
            or str(pname or "").strip().upper() == "CT"
        )
    )
    if exit_dir in _DIR_VECS:
        cand_dirs.append(_DIR_VECS[exit_dir])
    if is_ind_tap:
        # Middle taps exit perpendicularly from the coil spine; try declared exit side
        # first, then opposite perpendicular side (never radial toward p0/p1 loops!).
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        opp_map_tap = {"L": "R", "R": "L", "T": "B", "B": "T"}
        base_d = str(exit_dir or pside or "").upper()
        if base_d in opp_map_tap:
            cand_dirs.append(_DIR_VECS[opp_map_tap[base_d]])
        elif str(el.rotation or "R0").upper() in ("R90", "R270"):
            cand_dirs.extend([(0.0, -1.0), (0.0, 1.0)])
        else:
            cand_dirs.extend([(-1.0, 0.0), (1.0, 0.0)])
    elif is_transistor:
        # Transistor wires exit the circle orthogonally: cardinal side first, then radial,
        # then the axis perpendicular to / opposite the control pin.
        if pside in _DIR_VECS:
            cand_dirs.append(_DIR_VECS[pside])
        cand_dirs.append(rad_vec)
        if str(pname or "").upper() in ("C", "E", "D", "S") and tr_ctrl_side in _DIR_VECS:
            opp_map = {"L": "R", "R": "L", "T": "B", "B": "T"}
            if tr_ctrl_side in ("L", "R"):
                cand_dirs.append((0.0, -1.0 if py_f <= el.cy else 1.0))
            else:
                cand_dirs.append((-1.0 if px_f <= el.cx else 1.0, 0.0))
            cand_dirs.append(_DIR_VECS[opp_map[tr_ctrl_side]])
    else:
        cand_dirs.append(rad_vec)

    uniq_dirs: List[Tuple[float, float]] = []
    for d_vec in cand_dirs:
        if not any(d_vec[0] * u[0] + d_vec[1] * u[1] > 0.92 for u in uniq_dirs):
            uniq_dirs.append(d_vec)
    return uniq_dirs


def _transistor_max_step_out(
    bbox: Tuple[int, int, int, int],
    px_f: float,
    py_f: float,
    ox: float,
    oy: float,
    base_step_out: int,
    stroke_w: float,
) -> int:
    """Probe reach for a transistor lead: up to the bbox edge plus a lead allowance."""
    bx, by, bw, bh = bbox
    dist_to_edge = 0.0
    if abs(ox) > 1e-4:
        tx_edge = ((bx + bw) - px_f) / ox if ox > 0 else (bx - px_f) / ox
        if tx_edge > 0:
            dist_to_edge = tx_edge if dist_to_edge == 0.0 else min(dist_to_edge, tx_edge)
    if abs(oy) > 1e-4:
        ty_edge = ((by + bh) - py_f) / oy if oy > 0 else (by - py_f) / oy
        if ty_edge > 0:
            dist_to_edge = ty_edge if dist_to_edge == 0.0 else min(dist_to_edge, ty_edge)
    return max(
        base_step_out,
        min(
            int(round(max(bw, bh) * 0.72)),
            int(math.ceil(dist_to_edge)) + max(14, int(round(stroke_w * 4.0))),
        ),
    )


def _snap_transistor_lead_to_wire(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    px_f: float,
    py_f: float,
    direction: Tuple[float, float],
    perp_half: int,
) -> Tuple[Optional[int], float]:
    """Direct Tier-1 wire snap within the outward lead corridor (bridges tiny ink gaps)."""
    h, w = prober.h, prober.w
    bx, by, bw, bh = el.bbox
    ox, oy = direction
    snap_r = max(14, min(28, int(round(0.32 * max(bw, bh)))))
    best_snap_seg: Optional[int] = None
    best_snap_d = 1e9
    for step in range(1, snap_r + 1):
        cx_s = px_f + ox * step
        cy_s = py_f + oy * step
        cxi, cyi = int(round(cx_s)), int(round(cy_s))
        if not (0 <= cxi < w and 0 <= cyi < h):
            break
        oc_c = int(prober.comp_owner_img[cyi, cxi])
        if (oc_c >= 0 and oc_c != c_idx) or int(prober.seg_owner_img[cyi, cxi]) == -2:
            break
        for off in range(-perp_half, perp_half + 1):
            sx_i = int(round(cx_s - oy * off))
            sy_i = int(round(cy_s + ox * off))
            if 0 <= sx_i < w and 0 <= sy_i < h:
                sid_s = int(prober.seg_owner_img[sy_i, sx_i])
                if sid_s >= 0:
                    d_s = math.hypot(sx_i - px_f, sy_i - py_f)
                    if d_s < best_snap_d and prober.gap_path_is_clear(
                        max(0, min(w - 1, int(round(px_f)))),
                        max(0, min(h - 1, int(round(py_f)))),
                        sx_i,
                        sy_i,
                        c_idx,
                    ):
                        best_snap_d = d_s
                        best_snap_seg = sid_s
        if best_snap_seg is not None:
            break
    return best_snap_seg, best_snap_d


def _probe_keypoint_ports(
    c_idx: int,
    el: DetectedElement,
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> List[Tuple[float, float, int]]:
    """Pass 1: directed probes from each explicit port / keypoint. Returns keypoint hits."""
    uf = state.uf
    raw_touches = state.raw_touches
    bx, by, bw, bh = el.bbox
    is_transistor = el.comp_type in _TRANSISTOR_TYPES
    stub_gap_r = 6 if is_transistor else 3
    tr_ctrl_side = _transistor_control_side(el) if is_transistor else None

    kp_hit_pts: List[Tuple[float, float, int]] = []
    for port in el.ports:
        if "x" not in port or "y" not in port:
            continue
        px_f = float(port["x"])
        py_f = float(port["y"])
        pname = port.get("name")
        pside = port.get("side")
        is_vis = port.get("source") == "vision"
        uniq_dirs = _port_probe_directions(el, port, is_transistor, tr_ctrl_side)

        base_step_out = max(
            int(_spx("trace_step_out_bjt_floor" if is_transistor else "trace_step_out_floor")),
            int(round(stroke_w * _sp("trace_step_out_bjt_k" if is_transistor else "trace_step_out_k"))),
        )
        perp_half = (
            max(5, min(11, int(round(max(stroke_w * 1.8, 0.12 * max(bw, bh))))))
            if is_transistor
            else max(3, int(round(stroke_w * 1.1)))
        )

        is_ind_tap = (
            el.comp_type in ("ind", "ind_tapped")
            and (
                bool(port.get("is_middle_tap"))
                or str(pname or "").strip().lower().startswith("tap")
                or str(pname or "").strip().upper() == "CT"
            )
        )
        matched_dir = False
        for ox, oy in uniq_dirs:
            if is_transistor:
                max_step_out = _transistor_max_step_out(el.bbox, px_f, py_f, ox, oy, base_step_out, stroke_w)
            elif is_ind_tap:
                # Allow spine-centered tap keypoints to clear the coil body mask out to the exiting wire
                max_step_out = max(base_step_out, int(round(0.75 * min(bw, bh))) + 12)
            else:
                max_step_out = base_step_out

            seeds = prober.probe_corridor_seeds(px_f, py_f, ox, oy, max_step_out, perp_half, c_idx)
            if not seeds:
                continue
            seg_id, direct_hits, hit_gnd = prober.bounded_stub_walk(
                seeds,
                c_idx,
                max_steps=38 if is_transistor else 32,
                max_euclid=36.0 if is_transistor else 30.0,
                gap_r=stub_gap_r,
            )
            if seg_id is not None:
                if hit_gnd:
                    uf.union(state.gnd_node_id, seg_id)
                raw_touches[c_idx].append((px_f, py_f, seg_id, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f, seg_id))
                matched_dir = True
                break
            elif hit_gnd:
                raw_touches[c_idx].append((px_f, py_f, state.gnd_node_id, pname, pside, 0, is_vis))
                kp_hit_pts.append((px_f, py_f, state.gnd_node_id))
                matched_dir = True
                break
            elif direct_hits:
                direct_hits.sort(key=lambda t: t[3])
                oc, ox_h, oy_h, d_st = direct_hits[0]
                state.direct_bridge_records.append(
                    (c_idx, px_f, py_f, pname, pside, is_vis, oc, float(ox_h), float(oy_h), d_st)
                )
                kp_hit_pts.append((px_f, py_f, -1))
                matched_dir = True
                break
        if not matched_dir and is_transistor:
            best_snap_seg, best_snap_d = _snap_transistor_lead_to_wire(
                c_idx, el, prober, px_f, py_f, uniq_dirs[0], perp_half
            )
            if best_snap_seg is not None:
                raw_touches[c_idx].append(
                    (px_f, py_f, best_snap_seg, pname, pside, int(round(best_snap_d)), is_vis)
                )
                kp_hit_pts.append((px_f, py_f, best_snap_seg))
    return kp_hit_pts


def _needs_rim_walk(
    c_idx: int,
    el: DetectedElement,
    is_2pin: bool,
    kp_hit_pts: Sequence[Tuple[float, float, int]],
    state: _TraceState,
) -> bool:
    """Rim walk always for multi-pin parts, else whenever keypoints left pins uncovered."""
    kp_distinct_roots = {state.uf.find(t[2]) for t in state.raw_touches.get(c_idx, [])}
    expected_min_pins = 2 if is_2pin else 3
    return (
        el.comp_type in ("opamp", "opamp2", "ic")
        or el.comp_type in _TRANSISTOR_TYPES
        or _is_tapped_coil(el)
        or len(kp_hit_pts) < max(expected_min_pins, len(el.ports))
        or len(kp_distinct_roots) < expected_min_pins
    )


_K5 = np.ones((5, 5), dtype=np.uint8)
_K9 = np.ones((9, 9), dtype=np.uint8)


def _walk_component_rim(
    c_idx: int,
    el: DetectedElement,
    el_mask: _MaskLike,
    two_pin_is_horiz: Dict[int, bool],
    kp_hit_pts: Sequence[Tuple[float, float, int]],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Pass 2: walk outward from every ink cluster on the body perimeter rim."""
    uf = state.uf
    raw_touches = state.raw_touches
    h, w = prober.h, prober.w
    walkable_bin = prober.walkable_bin
    bx, by, bw, bh = el.bbox
    is_2pin = c_idx in two_pin_is_horiz
    el_is_horiz = two_pin_is_horiz.get(c_idx, False)
    is_transistor = el.comp_type in _TRANSISTOR_TYPES
    stub_gap_r = 6 if is_transistor else 3

    pad_roi = 18 if el.comp_type == "ic" else (12 if is_transistor else 8)
    rx0, ry0 = max(0, bx - pad_roi), max(0, by - pad_roi)
    rx1, ry1 = min(w, bx + bw + pad_roi), min(h, by + bh + pad_roi)
    sub_m = el_mask[ry0:ry1, rx0:rx1]
    rim_mask = (cv2.dilate(sub_m, _K5) > 0) & (sub_m == 0)
    rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
    if not np.any(rim_ink):
        rim_mask = (cv2.dilate(sub_m, _K9) > 0) & (sub_m == 0)
        rim_ink = rim_mask & walkable_bin[ry0:ry1, rx0:rx1]
    if not np.any(rim_ink):
        return

    dup_r = max(7.0, stroke_w * 2.5)
    n_b, b_lbls, _, b_cents = cv2.connectedComponentsWithStats(
        rim_ink.astype(np.uint8), connectivity=8
    )
    for bi in range(1, n_b):
        ys_b, xs_b = np.nonzero(b_lbls == bi)
        if ys_b.size == 0:
            continue
        rim_x = float(b_cents[bi][0]) + rx0
        rim_y = float(b_cents[bi][1]) + ry0

        # 2-pin parts: ignore side grazing in the middle of the body (away from axial ends)
        if is_2pin:
            if el_is_horiz:
                in_middle_x = (bx + bw * 0.22) < rim_x < (bx + bw * 0.78)
                far_y = abs(rim_y - el.cy) > max(4.0, bh * 0.42)
                if in_middle_x and far_y:
                    continue
            else:
                in_middle_y = (by + bh * 0.22) < rim_y < (by + bh * 0.78)
                far_x = abs(rim_x - el.cx) > max(4.0, bw * 0.42)
                if in_middle_y and far_x:
                    continue

        seeds = [(int(x + rx0), int(y + ry0)) for y, x in zip(ys_b, xs_b)]
        seg_id, direct_hits, hit_gnd = prober.bounded_stub_walk(seeds, c_idx, gap_r=stub_gap_r)
        if seg_id is not None:
            if hit_gnd:
                uf.union(state.gnd_node_id, seg_id)
            # Skip a duplicate rim cluster only if a keypoint already traced the same net nearby
            if any(
                (knid >= 0 and uf.find(knid) == uf.find(seg_id))
                and math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, knid in kp_hit_pts
            ):
                continue
            raw_touches[c_idx].append((rim_x, rim_y, seg_id, None, None, 1, False))
        elif hit_gnd:
            if any(
                knid == state.gnd_node_id
                and math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, knid in kp_hit_pts
            ):
                continue
            raw_touches[c_idx].append((rim_x, rim_y, state.gnd_node_id, None, None, 1, False))
        elif direct_hits:
            if any(
                math.hypot(rim_x - kx, rim_y - ky) <= dup_r
                for kx, ky, _ in kp_hit_pts
            ):
                continue
            direct_hits.sort(key=lambda t: t[3])
            oc, ox_h, oy_h, d_st = direct_hits[0]
            state.direct_bridge_records.append(
                (c_idx, rim_x, rim_y, None, None, False, oc, float(ox_h), float(oy_h), d_st)
            )


def _probe_all_component_pins(
    comp_elements: Sequence[DetectedElement],
    el_masks: Sequence[_MaskLike],
    two_pin_is_horiz: Dict[int, bool],
    trace_segs: Sequence[TraceSegment],
    prober: _PinProber,
    stroke_w: float,
    state: _TraceState,
) -> None:
    """Directed keypoint probes + perimeter rim walks for every component."""
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type == "ext_port":
            _probe_ext_port(c_idx, el, prober, trace_segs, stroke_w, state)
            continue
        kp_hit_pts = _probe_keypoint_ports(c_idx, el, prober, stroke_w, state)
        if not _needs_rim_walk(c_idx, el, c_idx in two_pin_is_horiz, kp_hit_pts, state):
            continue
        _walk_component_rim(
            c_idx, el, el_masks[c_idx], two_pin_is_horiz, kp_hit_pts, prober, stroke_w, state
        )


def _materialize_direct_bridges(state: _TraceState) -> None:
    """Turn direct component-to-component short bridges into shared Union-Find nodes."""
    raw_touches = state.raw_touches
    for c_a, ax, ay, pname_a, pside_a, is_vis_a, c_b, bx_p, by_p, d_st in state.direct_bridge_records:
        existing_node: Optional[int] = None
        for tx, ty, nid, _, _, _, _ in raw_touches[c_a]:
            if math.hypot(tx - ax, ty - ay) <= 12.0:
                existing_node = nid
                break
        if existing_node is None:
            for tx, ty, nid, _, _, _, _ in raw_touches[c_b]:
                if math.hypot(tx - bx_p, ty - by_p) <= 12.0:
                    existing_node = nid
                    break
        if existing_node is None:
            existing_node = state.new_node()
        raw_touches[c_a].append((ax, ay, existing_node, pname_a, pside_a, d_st, is_vis_a))
        raw_touches[c_b].append((bx_p, by_p, existing_node, None, None, d_st, False))


def _apply_wire_repair(
    trace_segs: List[TraceSegment],
    comp_elements: Sequence[DetectedElement],
    *,
    gray: Optional[np.ndarray],
    solid_bin: np.ndarray,
    dotted_mask: Optional[np.ndarray],
    comp_body_mask: np.ndarray,
    el_masks: Sequence[_MaskLike],
    ocr_tokens: Optional[List[AnnotatedTextToken]],
    external_ports: Optional[Sequence[Any]],
    stroke_w: float,
    state: _TraceState,
) -> Tuple[Dict[str, int], List[Tuple[int, int]]]:
    """Targeted disconnected-wire & unconnected-pin repair. Returns (stats, repaired unions)."""
    uf = state.uf
    raw_touches = state.raw_touches
    repair_stats: Dict[str, int] = {}
    repaired_seg_unions: List[Tuple[int, int]] = []
    if not (trace_segs or comp_elements):
        return repair_stats, repaired_seg_unions
    repair_res = repair_disconnected_wires_and_pins(
        trace_segs,
        comp_elements,
        raw_touches,
        gray=gray,
        binary=solid_bin,
        dotted_mask=dotted_mask,
        comp_body_mask=comp_body_mask,
        el_masks=el_masks,
        ocr_tokens=ocr_tokens,
        external_ports=external_ports,
        seg_net_map={s.id: uf.find(s.id) for s in trace_segs},
        stroke_w=stroke_w,
    )
    repair_stats = dict(repair_res.stats or {})
    repaired_idx_to_sid: Dict[int, int] = {}
    for r_idx, rseg in enumerate(repair_res.added_segments):
        new_sid = state.new_node()
        trace_segs.append(
            TraceSegment(
                id=new_sid,
                orient=rseg.orient,
                x1=float(rseg.x1),
                y1=float(rseg.y1),
                x2=float(rseg.x2),
                y2=float(rseg.y2),
                hw=max(0.5, float(rseg.hw)),
            )
        )
        repaired_idx_to_sid[r_idx] = new_sid
        for conn_sid in rseg.connects_seg_ids:
            if conn_sid in uf.parent:
                uf.union(new_sid, conn_sid)
                repaired_seg_unions.append((new_sid, conn_sid))
    for sid_a, sid_b in repair_res.segment_unions:
        if sid_a in uf.parent and sid_b in uf.parent:
            uf.union(sid_a, sid_b)
            repaired_seg_unions.append((sid_a, sid_b))
    for link in repair_res.reconnected_pin_links:
        target_nid: Optional[int] = None
        if link.seg_id is not None and link.seg_id in uf.parent:
            target_nid = int(link.seg_id)
        elif link.repaired_seg_idx is not None and link.repaired_seg_idx in repaired_idx_to_sid:
            target_nid = repaired_idx_to_sid[link.repaired_seg_idx]
        if target_nid is not None:
            raw_touches[link.comp_idx].append(
                (
                    float(link.x),
                    float(link.y),
                    target_nid,
                    link.port_name,
                    link.side,
                    int(link.dist),
                    bool(link.from_keypoint),
                )
            )
    return repair_stats, repaired_seg_unions


def _attach_net_flags(
    flags_list: Sequence[Dict[str, Any]],
    trace_segs: Sequence[TraceSegment],
    state: _TraceState,
) -> Dict[int, int]:
    """Bind OCR net flags to their nearest segment; union only global power/ground rail names."""
    uf = state.uf
    flag_to_root: Dict[int, int] = {}
    global_name_to_node: Dict[str, int] = {"0": state.gnd_node_id}
    for nf_idx, nf in enumerate(flags_list):
        fx, fy = float(nf["cx"]), float(nf["cy"])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        is_global = _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
        best_sid = _nearest_segment_id(trace_segs, fx, fy, 42.0)
        if best_sid is not None:
            if is_global:
                gkey = "0" if fname == "0" else fname.upper()
                if gkey in global_name_to_node:
                    uf.union(global_name_to_node[gkey], best_sid)
                else:
                    global_name_to_node[gkey] = best_sid
            flag_to_root[nf_idx] = best_sid
    return flag_to_root


def _component_net_roots(comp_elements: Sequence[DetectedElement], state: _TraceState) -> Set[int]:
    """Roots of nets touched by a real circuit component OR a confirmed terminal-post ext_port."""
    has_non_port_comps = any(el.comp_type != "ext_port" for el in comp_elements)

    def _is_anchor_comp(c_idx: int) -> bool:
        if not has_non_port_comps:
            return True
        if c_idx >= len(comp_elements):
            return False
        el = comp_elements[c_idx]
        if el.comp_type != "ext_port":
            return True
        return str((el.annotations or {}).get("port_kind") or "") in ("terminal_post", "square_pad")

    return {
        state.uf.find(nid)
        for c_idx, tlist in state.raw_touches.items()
        if _is_anchor_comp(c_idx)
        for _, _, nid, *_ in tlist
    }


def _border_edge_for_port(
    el: DetectedElement,
    pside: str,
    px_p: float,
    py_p: float,
    w: int,
    h: int,
    border_reach: float,
) -> Optional[Tuple[str, float, float]]:
    """Tile border (side, x, y) a port lead would exit through, if the port is near that border."""
    cand_edge: Optional[Tuple[str, float, float]] = None
    if pside == "B" and (h - 1 - py_p) <= border_reach:
        cand_edge = ("B", px_p, float(h - 1))
    elif pside == "T" and py_p <= border_reach:
        cand_edge = ("T", px_p, 0.0)
    elif pside == "L" and px_p <= border_reach:
        cand_edge = ("L", 0.0, py_p)
    elif pside == "R" and (w - 1 - px_p) <= border_reach:
        cand_edge = ("R", float(w - 1), py_p)
    elif pside not in ("L", "R", "T", "B"):
        # Infer outward border direction from component center
        dx_o, dy_o = px_p - float(el.cx), py_p - float(el.cy)
        if abs(dy_o) >= abs(dx_o):
            if dy_o > 0 and (h - 1 - py_p) <= border_reach:
                cand_edge = ("B", px_p, float(h - 1))
            elif dy_o < 0 and py_p <= border_reach:
                cand_edge = ("T", px_p, 0.0)
        else:
            if dx_o > 0 and (w - 1 - px_p) <= border_reach:
                cand_edge = ("R", float(w - 1), py_p)
            elif dx_o < 0 and px_p <= border_reach:
                cand_edge = ("L", 0.0, py_p)
    return cand_edge


def _border_ray_ink_coverage(
    eside: str,
    px_p: float,
    py_p: float,
    ex_b: float,
    ey_b: float,
    solid_u8: np.ndarray,
    comp_body_mask: np.ndarray,
    own_mask: Optional[_MaskLike],
    dotted_mask: Optional[np.ndarray],
) -> Optional[float]:
    """Ink coverage of the straight ray port -> border; None if blocked by a foreign body or dashed line."""
    h, w = solid_u8.shape[:2]
    if eside in ("T", "B"):
        ix_c = max(0, min(w - 1, int(round(px_p))))
        ya_r = max(0, int(round(min(py_p, ey_b))))
        yb_r = min(h, int(round(max(py_p, ey_b))) + 1)
        xa_r, xb_r = max(0, ix_c - 3), min(w, ix_c + 4)
        xb0, xb1 = max(0, ix_c - 1), min(w, ix_c + 2)
        if yb_r - ya_r < 2:
            return None
        sub_body = comp_body_mask[ya_r:yb_r, xb0:xb1] > 0
        if np.any(sub_body) and (own_mask is None or np.any(sub_body & (own_mask[ya_r:yb_r, xb0:xb1] == 0))):
            return None
        if dotted_mask is not None and float(np.mean(dotted_mask[ya_r:yb_r, xa_r:xb_r] > 0)) > 0.35:
            return None
        return float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=1).mean())
    iy_c = max(0, min(h - 1, int(round(py_p))))
    xa_r = max(0, int(round(min(px_p, ex_b))))
    xb_r = min(w, int(round(max(px_p, ex_b))) + 1)
    ya_r, yb_r = max(0, iy_c - 3), min(h, iy_c + 4)
    yb0, yb1 = max(0, iy_c - 1), min(h, iy_c + 2)
    if xb_r - xa_r < 2:
        return None
    sub_body = comp_body_mask[yb0:yb1, xa_r:xb_r] > 0
    if np.any(sub_body) and (own_mask is None or np.any(sub_body & (own_mask[yb0:yb1, xa_r:xb_r] == 0))):
        return None
    if dotted_mask is not None and float(np.mean(dotted_mask[ya_r:yb_r, xa_r:xb_r] > 0)) > 0.35:
        return None
    return float(np.any(solid_u8[ya_r:yb_r, xa_r:xb_r] > 0, axis=0).mean())


def _promote_border_exiting_leads(
    comp_elements: Sequence[DetectedElement],
    trace_segs: List[TraceSegment],
    flags_list: Sequence[Dict[str, Any]],
    promoted_boundary_flags: List[Dict[str, Any]],
    valid_gnds: Sequence[DetectedElement],
    flag_to_root: Dict[int, int],
    solid_bin: np.ndarray,
    comp_body_mask: np.ndarray,
    el_masks: Sequence[_MaskLike],
    dotted_mask: Optional[np.ndarray],
    stroke_w: float,
    state: _TraceState,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> None:
    """
    For still-unconnected ports near a tile border whose lead ink runs straight out to the
    border, synthesize a short border TraceSegment and promote an `EXT_{L,R,T,B}n` port.
    Appends to `trace_segs`, `promoted_boundary_flags` and `flag_to_root` in place.
    """
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    seam_side = {"L": ml > 0, "T": mt > 0, "R": mr > 0, "B": mb > 0}
    h, w = solid_bin.shape[:2]
    raw_touches = state.raw_touches
    border_reach = max(28.0, min(52.0, 0.045 * float(min(w, h))))
    used_ext_names: Set[str] = {
        str(nf.get("name", "")).strip().upper()
        for nf in (list(flags_list) + list(promoted_boundary_flags))
    }
    ext_pts_existing: List[Tuple[float, float]] = [
        (float(nf["cx"]), float(nf["cy"])) for nf in (list(flags_list) + list(promoted_boundary_flags))
    ]
    ext_pts_existing.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_cnt_extra: Dict[str, int] = defaultdict(int)
    for nf in promoted_boundary_flags:
        es_p = str(nf.get("edge_side") or "")
        if es_p in ("L", "R", "T", "B"):
            side_cnt_extra[es_p] += 1
    solid_u8 = (solid_bin > 0).astype(np.uint8)
    for c_idx, el in enumerate(comp_elements):
        if el.comp_type in ("ext_port", "gnd") or not el.ports:
            continue
        cur_touches = raw_touches.get(c_idx, [])
        own_mask = el_masks[c_idx]
        for p in el.ports:
            pname = p.get("name")
            px_p, py_p = float(p["x"]), float(p["y"])
            if any(
                (pname is not None and tp == pname) or math.hypot(tx - px_p, ty - py_p) <= 14.0
                for tx, ty, _, tp, *_ in cur_touches
            ):
                continue
            pside = str(p.get("side") or "").upper()
            cand_edge = _border_edge_for_port(el, pside, px_p, py_p, w, h, border_reach)
            if cand_edge is None:
                continue
            eside, ex_b, ey_b = cand_edge
            if any(math.hypot(ex_b - fx, ey_b - fy) <= 24.0 for fx, fy in ext_pts_existing):
                continue
            ray_cov = _border_ray_ink_coverage(
                eside, px_p, py_p, ex_b, ey_b, solid_u8, comp_body_mask, own_mask, dotted_mask
            )
            if ray_cov is None or ray_cov < 0.55:
                continue
            new_sid = state.new_node()
            orient_s = "V" if eside in ("T", "B") else "H"
            trace_segs.append(
                TraceSegment(
                    new_sid,
                    orient_s,
                    round(px_p, 1),
                    round(py_p, 1),
                    round(ex_b, 1),
                    round(ey_b, 1),
                    max(1.0, 0.5 * stroke_w),
                )
            )
            raw_touches[c_idx].append((px_p, py_p, new_sid, pname, eside, 0, True))
            if seam_side.get(eside):
                continue
            side_cnt_extra[eside] += 1
            ename = f"EXT_{eside}{side_cnt_extra[eside]}"
            while ename.upper() in used_ext_names:
                side_cnt_extra[eside] += 1
                ename = f"EXT_{eside}{side_cnt_extra[eside]}"
            used_ext_names.add(ename.upper())
            flag_to_root[len(flags_list) + len(promoted_boundary_flags)] = new_sid
            promoted_boundary_flags.append(
                {
                    "name": ename,
                    "cx": round(float(ex_b), 1),
                    "cy": round(float(ey_b), 1),
                    "is_ground": False,
                    "is_external_port": True,
                    "edge_side": eside,
                    "kind": "boundary_wire",
                    "auto_boundary": True,
                }
            )
            ext_pts_existing.append((ex_b, ey_b))


def _assign_net_names(
    all_flags_list: Sequence[Dict[str, Any]],
    flag_to_root: Dict[int, int],
    trace_segs: Sequence[TraceSegment],
    state: _TraceState,
) -> Dict[int, str]:
    """
    Deterministic net names per Union-Find root: "0" for ground, global rail flag names,
    unique non-global flag names, then N001.. ordered by top-left-most member position.
    """
    uf = state.uf
    gnd_root = uf.find(state.gnd_node_id)
    root_to_name: Dict[int, str] = {gnd_root: "0"}
    used_net_names: Set[str] = {"0"}

    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = "0" if nf.get("is_ground") else str(nf["name"]).strip()
        if r not in root_to_name and _is_global_rail_flag_name(fname, bool(nf.get("is_ground"))):
            if fname not in used_net_names:
                root_to_name[r] = fname
                used_net_names.add(fname)

    non_global_counts: Dict[str, int] = defaultdict(int)
    for nf in all_flags_list:
        fn = str(nf["name"]).strip()
        if not _is_global_rail_flag_name(fn, bool(nf.get("is_ground"))):
            non_global_counts[fn.upper()] += 1
    for nf_idx, nf in enumerate(all_flags_list):
        if nf_idx not in flag_to_root:
            continue
        r = uf.find(flag_to_root[nf_idx])
        fname = str(nf["name"]).strip()
        if (
            r not in root_to_name
            and not _is_global_rail_flag_name(fname, bool(nf.get("is_ground")))
            and non_global_counts[fname.upper()] == 1
            and fname not in used_net_names
            and not re.fullmatch(r"\d+(?:\.\d+)?V", fname.upper())
        ):
            root_to_name[r] = fname
            used_net_names.add(fname)

    all_roots_pos: Dict[int, Tuple[float, float]] = {}
    for s in trace_segs:
        r = uf.find(s.id)
        pt = (min(s.y1, s.y2), min(s.x1, s.x2))
        if r not in all_roots_pos or pt < all_roots_pos[r]:
            all_roots_pos[r] = pt
    for c_idx, tlist in state.raw_touches.items():
        for rx, ry, nid, _, _, _, _ in tlist:
            r = uf.find(nid)
            pt = (ry, rx)
            if r not in all_roots_pos or pt < all_roots_pos[r]:
                all_roots_pos[r] = pt

    auto_n = 1
    for r in sorted(all_roots_pos.keys(), key=lambda k: all_roots_pos[k]):
        if r not in root_to_name:
            while f"N{auto_n:03d}" in used_net_names:
                auto_n += 1
            name = f"N{auto_n:03d}"
            root_to_name[r] = name
            used_net_names.add(name)
    return root_to_name


def _annotate_junctions_and_crossings(
    raw_junctions: Sequence[Tuple[float, float, int, int, str]],
    raw_crossings: Sequence[Tuple[float, float, int, int, str]],
    root_to_name: Dict[int, str],
    surviving_px_nets: Set[str],
    uf: _IntUnionFind,
) -> Tuple[List[TracedJunction], List[TracedCrossing]]:
    """Deduplicate (8px) and name junctions/crossings on surviving electrical nets."""
    traced_junctions: List[TracedJunction] = []
    for jx, jy, deg, sid, src in raw_junctions:
        jnet = root_to_name[uf.find(sid)]
        if jnet not in surviving_px_nets:
            continue
        if any(math.hypot(jx - tj.x, jy - tj.y) <= 8.0 for tj in traced_junctions):
            continue
        traced_junctions.append(
            TracedJunction(x=jx, y=jy, degree=deg, net_name=jnet, source=src)
        )

    traced_crossings: List[TracedCrossing] = []
    for cx_p, cy_p, hsid, vsid, src in raw_crossings:
        hnet = root_to_name[uf.find(hsid)]
        vnet = root_to_name[uf.find(vsid)]
        if hnet not in surviving_px_nets and vnet not in surviving_px_nets:
            continue
        if any(math.hypot(cx_p - tc.x, cy_p - tc.y) <= 8.0 for tc in traced_crossings):
            continue
        traced_crossings.append(
            TracedCrossing(
                x=cx_p,
                y=cy_p,
                h_net=hnet,
                v_net=vnet,
                source=src,
            )
        )
    return traced_junctions, traced_crossings


def _collect_pin_touches(
    comp_elements: Sequence[DetectedElement],
    root_to_name: Dict[int, str],
    state: _TraceState,
) -> Tuple[Dict[int, List[PinTouch]], Dict[str, Set[int]], Dict[str, Dict[str, str]]]:
    """Resolve raw touches into named PinTouch lists, net->components and per-element pin nets."""
    uf = state.uf
    comp_touches: Dict[int, List[PinTouch]] = {}
    net_to_comp_indices: Dict[str, Set[int]] = defaultdict(set)
    element_pin_nets: Dict[str, Dict[str, str]] = {}
    for c_idx, el in enumerate(comp_elements):
        tlist: List[PinTouch] = []
        pdict: Dict[str, str] = {}
        for rx, ry, nid, pname, pside, dist, from_kp in state.raw_touches.get(c_idx, []):
            tnet = root_to_name[uf.find(nid)]
            tlist.append(
                PinTouch(
                    x=rx,
                    y=ry,
                    net_name=tnet,
                    port_name=pname,
                    side=pside,
                    dist=dist,
                    from_keypoint=from_kp,
                )
            )
            net_to_comp_indices[tnet].add(c_idx)
            if pname:
                pdict[pname] = tnet
        comp_touches[c_idx] = tlist
        element_pin_nets[el.id] = pdict
    return comp_touches, net_to_comp_indices, element_pin_nets


def _promote_boundary_edge_ports(
    trace_segs: List[TraceSegment],
    raw_touches: Dict[int, List[Tuple[float, float, int, Optional[str], Optional[str], int, bool]]],
    flags_list: List[Dict[str, Any]],
    valid_gnds: List[DetectedElement],
    comp_roots: Set[int],
    uf: _IntUnionFind,
    flag_to_root: Dict[int, int],
    w: int,
    h: int,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Step 3g: Promote unlabeled component-connected wires exiting the image border into `EXT_{L,R,T,B}*` ports."""
    ml, mt, mr, mb = seam_margins_px or (0, 0, 0, 0)
    edge_tol = max(12.0, min(28.0, 0.025 * min(w, h)))
    existing_pts: List[Tuple[float, float]] = [(float(nf["cx"]), float(nf["cy"])) for nf in flags_list]
    existing_pts.extend((float(g.cx), float(g.cy)) for g in valid_gnds)
    side_counters: Dict[str, int] = defaultdict(int)
    used_names: Set[str] = {str(nf.get("name", "")).strip().upper() for nf in flags_list}

    cands: List[Tuple[str, float, float, int]] = []
    for s in trace_segs:
        if uf.find(s.id) not in comp_roots or math.hypot(s.x2 - s.x1, s.y2 - s.y1) < 14.0:
            continue
        if s.orient == "H":
            x_lo, x_hi = min(s.x1, s.x2), max(s.x1, s.x2)
            sy = 0.5 * (s.y1 + s.y2)
            if ml == 0 and x_lo <= edge_tol:
                cands.append(("L", x_lo, sy, s.id))
            if mr == 0 and x_hi >= (w - 1) - edge_tol:
                cands.append(("R", x_hi, sy, s.id))
        else:
            y_lo, y_hi = min(s.y1, s.y2), max(s.y1, s.y2)
            sx = 0.5 * (s.x1 + s.x2)
            if mt == 0 and y_lo <= edge_tol:
                cands.append(("T", sx, y_lo, s.id))
            if mb == 0 and y_hi >= (h - 1) - edge_tol:
                cands.append(("B", sx, y_hi, s.id))

    promoted: List[Dict[str, Any]] = []
    all_touch_pts = [(rx, ry) for tl in raw_touches.values() for rx, ry, *_ in tl]
    # Track promoted border ports per electrical net root so collinear stacked stubs on the
    # same border edge/corner (e.g. T103 EXT_T3/R1/R2/R3/R4) collapse to ONE clean border port!
    root_promoted_pts: Dict[int, List[Tuple[str, float, float]]] = defaultdict(list)
    cands.sort(key=lambda it: (it[0], round(it[2], 1), round(it[1], 1)))
    for eside, ex, ey, sid in cands:
        if any(math.hypot(ex - fx, ey - fy) <= 36.0 for fx, fy in existing_pts):
            continue
        if any(math.hypot(ex - rx, ey - ry) <= 18.0 for rx, ry in all_touch_pts):
            continue
        s_root = uf.find(sid)
        if any(
            (pside == eside and math.hypot(ex - px_p, ey - py_p) <= 140.0)
            or math.hypot(ex - px_p, ey - py_p) <= 96.0
            for pside, px_p, py_p in root_promoted_pts.get(s_root, ())
        ):
            continue
        side_counters[eside] += 1
        pname = f"EXT_{eside}{side_counters[eside]}"
        while pname.upper() in used_names:
            side_counters[eside] += 1
            pname = f"EXT_{eside}{side_counters[eside]}"
        used_names.add(pname.upper())
        nf_dict: Dict[str, Any] = {
            "name": pname,
            "cx": round(float(ex), 1),
            "cy": round(float(ey), 1),
            "is_ground": False,
            "is_external_port": True,
            "edge_side": eside,
            "kind": "boundary_wire",
            "auto_boundary": True,
        }
        flag_to_root[len(flags_list) + len(promoted)] = sid
        promoted.append(nf_dict)
        existing_pts.append((ex, ey))
        root_promoted_pts[s_root].append((eside, ex, ey))
    return promoted


def _prune_unanchored_pixel_segments(
    trace_segs: List[TraceSegment],
    raw_touches: Dict[int, List[Tuple[float, float, int, Optional[str], Optional[str], int, bool]]],
    flag_to_root: Dict[int, int],
    valid_gnds: List[DetectedElement],
    repaired_seg_unions: Sequence[Tuple[int, int]],
    comp_roots: Set[int],
    root_to_name: Dict[int, str],
    stroke_w: float,
    *,
    seam_margins_px: Optional[Tuple[int, int, int, int]] = None,
    img_wh: Optional[Tuple[int, int]] = None,
) -> Tuple[List[TraceSegment], Set[str]]:
    """Step 4b: Drop 0-component floating lines and iteratively peel unanchored dead-end leaf segments."""
    comp_net_names: Set[str] = {root_to_name[r] for r in comp_roots if r in root_to_name}
    seam_sids: Set[int] = set()
    keep_net_names: Set[str] = set(comp_net_names)
    if seam_margins_px is not None and img_wh is not None and any(m > 0 for m in seam_margins_px):
        ml, mt, mr, mb = seam_margins_px
        iw, ih = img_wh

        def _in_seam(x: float, y: float) -> bool:
            return (
                (ml > 0 and x <= ml)
                or (mr > 0 and x >= iw - mr)
                or (mt > 0 and y <= mt)
                or (mb > 0 and y >= ih - mb)
            )

        by_net_all: Dict[str, List[TraceSegment]] = defaultdict(list)
        for s in trace_segs:
            by_net_all[s.net_name].append(s)
            if _in_seam(s.x1, s.y1) or _in_seam(s.x2, s.y2):
                seam_sids.add(s.id)
        # Only keep a 0-component corridor net if it genuinely traverses from one non-sheet
        # tile border to a DIFFERENT non-sheet tile border (avoids projecting floating boxes/text).
        edge_tol = 36.0
        for net_nm, nsegs in by_net_all.items():
            if net_nm in keep_net_names:
                continue
            sides: Set[str] = set()
            for s in nsegs:
                for x, y in ((s.x1, s.y1), (s.x2, s.y2)):
                    if ml > 0 and x <= edge_tol:
                        sides.add("L")
                    if mr > 0 and x >= iw - edge_tol:
                        sides.add("R")
                    if mt > 0 and y <= edge_tol:
                        sides.add("T")
                    if mb > 0 and y >= ih - edge_tol:
                        sides.add("B")
            if len(sides) >= 2:
                keep_net_names.add(net_nm)

    anchored_segs = [s for s in trace_segs if s.net_name in keep_net_names]

    anchored_sids: Set[int] = {nid for tl in raw_touches.values() for _, _, nid, *_ in tl}
    anchored_sids.update(flag_to_root.values())
    anchored_sids.update(seam_sids)
    for sa, sb in repaired_seg_unions:
        anchored_sids.add(sa)
        anchored_sids.add(sb)
    for g_el in valid_gnds:
        gp = (
            (float(g_el.ports[0]["x"]), float(g_el.ports[0]["y"]))
            if g_el.ports and "x" in g_el.ports[0] and "y" in g_el.ports[0]
            else (g_el.cx, g_el.cy)
        )
        for s in anchored_segs:
            if s.net_name != "0":
                continue
            d = point_to_segment_dist(gp[0], gp[1], s.x1, s.y1, s.x2, s.y2)
            if d <= 26.0:
                anchored_sids.add(s.id)

    seg_by_net: Dict[str, List[TraceSegment]] = defaultdict(list)
    for s in anchored_segs:
        seg_by_net[s.net_name].append(s)

    kept: List[TraceSegment] = []
    px_tol = max(6.0, stroke_w * 2.5)
    for nsegs in seg_by_net.values():
        if len(nsegs) == 1:
            if nsegs[0].id in anchored_sids:
                kept.append(nsegs[0])
            continue
        adj_s: Dict[int, Set[int]] = {s.id: set() for s in nsegs}
        hs_n = [s for s in nsegs if s.orient == "H"]
        vs_n = [s for s in nsegs if s.orient == "V"]
        for h_s in hs_n:
            hx0, hx1 = min(h_s.x1, h_s.x2), max(h_s.x1, h_s.x2)
            for v_s in vs_n:
                vy0, vy1 = min(v_s.y1, v_s.y2), max(v_s.y1, v_s.y2)
                if hx0 - px_tol <= v_s.x1 <= hx1 + px_tol and vy0 - px_tol <= h_s.y1 <= vy1 + px_tol:
                    adj_s[h_s.id].add(v_s.id)
                    adj_s[v_s.id].add(h_s.id)
        for group, is_h in ((hs_n, True), (vs_n, False)):
            for i in range(len(group)):
                si = group[i]
                ci = si.y1 if is_h else si.x1
                i0, i1 = (min(si.x1, si.x2), max(si.x1, si.x2)) if is_h else (min(si.y1, si.y2), max(si.y1, si.y2))
                for j in range(i + 1, len(group)):
                    sj = group[j]
                    cj = sj.y1 if is_h else sj.x1
                    j0, j1 = (min(sj.x1, sj.x2), max(sj.x1, sj.x2)) if is_h else (min(sj.y1, sj.y2), max(sj.y1, sj.y2))
                    if abs(ci - cj) <= px_tol and max(i0, j0) <= min(i1, j1) + px_tol:
                        adj_s[si.id].add(sj.id)
                        adj_s[sj.id].add(si.id)
        for sa, sb in repaired_seg_unions:
            if sa in adj_s and sb in adj_s:
                adj_s[sa].add(sb)
                adj_s[sb].add(sa)

        peel_q: deque[int] = deque(sid for sid, nbrs in adj_s.items() if sid not in anchored_sids and len(nbrs) <= 1)
        dead_sids: Set[int] = set()
        while peel_q:
            sid = peel_q.popleft()
            if sid in dead_sids or sid in anchored_sids or len(adj_s[sid]) > 1:
                continue
            dead_sids.add(sid)
            for nb in list(adj_s[sid]):
                adj_s[nb].discard(sid)
                if nb not in dead_sids and nb not in anchored_sids and len(adj_s[nb]) <= 1:
                    peel_q.append(nb)
            adj_s[sid].clear()
        kept.extend(s for s in nsegs if s.id not in dead_sids)

    return kept, {s.net_name for s in kept} | comp_net_names

