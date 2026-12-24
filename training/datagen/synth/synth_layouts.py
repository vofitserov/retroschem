"""Synthetic circuit topology & specialist scene generators (Manhattan analog/RF/audio
circuits, coil/multi-winding transformer specialists, and hard-wire specialist tiles),
plus exact geometric wire intersection resolution.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.vision_model.schema import (
    CLASS_PIN_COUNT,
    CLASS_TO_ID,
    CROSSING_CLASS_ID,
    JUNCTION_CLASS_ID,
    KPT_VIS_UNUSED,
    KPT_VIS_VISIBLE,
    NUM_KEYPOINTS,
)
from training.datagen.synth.synth_augment import (
    _HYPHENATED_VINTAGE_LABELS,
    _WIRE_SPEC_LABELS,
    _apply_wire_fade_dropout,
    _find_clear_coord,
    _line_collides_parallel_wires,
    apply_scan_augmentations,
    build_wire_field_masks,
    draw_callout_box,
    draw_dashdot_board_divider,
    draw_dashdot_line,
    draw_enclosure_box,
    draw_halftone_stipple_bands,
    draw_heavy_divider_bar,
    draw_mechanical_ganging_line,
    draw_pcb_border_and_distractors,
    draw_rf_shield_box_around_box,
    draw_text_pil_or_cv,
    random_component_label,
)
from training.datagen.synth.synth_primitives import (
    Annotation,
    PlacedSymbol,
    WireSeg,
    resolve_synth_hook,
)
from training.datagen.synth.synth_symbols import (
    render_antenna,
    render_bjt,
    render_cap,
    render_crystal,
    render_diode_or_zener,
    render_gnd,
    render_ic,
    render_ind,
    render_jfet,
    render_mosfet,
    render_opamp,
    render_polcap,
    render_res,
    render_transformer_assembly,
    render_voltage,
)


# ---------------------------------------------------------------------------
# Realistic Connected Manhattan Circuit Scene Generator
# ---------------------------------------------------------------------------

def _boxes_overlap(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float], pad: float = 10.0) -> bool:
    return not (a[2] + pad < b[0] or a[0] - pad > b[2] or a[3] + pad < b[1] or a[1] - pad > b[3])


def _segment_hits_box(x1: float, y1: float, x2: float, y2: float, box: Tuple[float, float, float, float], margin: float = -2.0) -> bool:
    bx1, by1, bx2, by2 = box[0] - margin, box[1] - margin, box[2] + margin, box[3] + margin
    sx1, sx2 = min(x1, x2), max(x1, x2)
    sy1, sy2 = min(y1, y2), max(y1, y2)
    return not (sx2 < bx1 or sx1 > bx2 or sy2 < by1 or sy1 > by2)


# ---------------------------------------------------------------------------
# Explicit Hard-Negative Circuit Motifs (`non_wire_outline == 0`, wires intact!)
# ---------------------------------------------------------------------------

def _extend_border_bjt_leads(
    img: np.ndarray,
    sym: PlacedSymbol,
    orient_ce: str,
    wires: List[WireSeg],
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    draw_wires_immediately: bool,
) -> List[WireSeg]:
    """Extend Collector/Emitter leads to tile borders and Base lead inward for a border BJT."""
    H, W = img.shape[:2]
    ce_wires: List[WireSeg] = []
    for pin_pt, pin_dir in ((sym.pins[1], sym.pin_dirs[1]), (sym.pins[2], sym.pin_dirs[2])):
        px, py = pin_pt
        dx, dy = pin_dir
        if orient_ce == "V":
            sgn = 1.0 if dy >= 0.0 else -1.0
            end_y = float(H - 1) if sgn > 0 else 0.0
            for b in occupied_boxes[:-1]:
                if b[0] - 4.0 <= px <= b[2] + 4.0:
                    if sgn > 0 and b[1] > py:
                        end_y = min(end_y, b[1] - 6.0)
                    elif sgn < 0 and b[3] < py:
                        end_y = max(end_y, b[3] + 6.0)
            if (end_y - py) * sgn >= 12.0:
                seg = WireSeg(px, py, px, end_y, base_stroke, ink)
                wires.append(seg)
                ce_wires.append(seg)
                if draw_wires_immediately:
                    cv2.line(img, (int(round(px)), int(round(py))), (int(round(px)), int(round(end_y))), ink, base_stroke, cv2.LINE_AA)
        else:
            sgn = 1.0 if dx >= 0.0 else -1.0
            end_x = float(W - 1) if sgn > 0 else 0.0
            for b in occupied_boxes[:-1]:
                if b[1] - 4.0 <= py <= b[3] + 4.0:
                    if sgn > 0 and b[0] > px:
                        end_x = min(end_x, b[0] - 6.0)
                    elif sgn < 0 and b[2] < px:
                        end_x = max(end_x, b[2] + 6.0)
            if (end_x - px) * sgn >= 12.0:
                seg = WireSeg(px, py, end_x, py, base_stroke, ink)
                wires.append(seg)
                ce_wires.append(seg)
                if draw_wires_immediately:
                    cv2.line(img, (int(round(px)), int(round(py))), (int(round(end_x)), int(round(py))), ink, base_stroke, cv2.LINE_AA)

    pB, dB = sym.pins[0], sym.pin_dirs[0]
    b_len = rng.uniform(32.0, 68.0)
    bx_e = max(6.0, min(float(W - 6), pB[0] + dB[0] * b_len))
    by_e = max(6.0, min(float(H - 6), pB[1] + dB[1] * b_len))
    for b in occupied_boxes[:-1]:
        if _segment_hits_box(pB[0], pB[1], bx_e, by_e, b, margin=2.0):
            if abs(dB[0]) >= abs(dB[1]):
                bx_e = (b[0] - 8.0) if dB[0] > 0 else (b[2] + 8.0)
            else:
                by_e = (b[1] - 8.0) if dB[1] > 0 else (b[3] + 8.0)
    if math.hypot(bx_e - pB[0], by_e - pB[1]) >= 10.0:
        wires.append(WireSeg(pB[0], pB[1], bx_e, by_e, base_stroke, ink))
        if draw_wires_immediately:
            cv2.line(img, (int(round(pB[0])), int(round(pB[1]))), (int(round(bx_e)), int(round(by_e))), ink, base_stroke, cv2.LINE_AA)
    return ce_wires


def place_near_border_transistor(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    edge: Optional[str] = None,
    center_override: Optional[Tuple[float, float]] = None,
    draw_wires_immediately: bool = False,
) -> Optional[Dict[str, object]]:
    """Place a vertical or horizontal BJT near a tile border whose Collector and/or Emitter
    leads extend straight to the tile edge (`Q13` on `pioneer_sx626_tr_049` hard-negative pattern).
    """
    H, W = img.shape[:2]
    chosen_edge = edge if edge in ("left", "right", "top", "bottom") else rng.choice(["left", "right", "top", "bottom"])
    is_pnp = rng.random() < 0.45
    rot_map = {"left": (180, "V"), "right": (0, "V"), "top": (270, "H"), "bottom": (90, "H")}
    rot_d, orient_ce = rot_map[chosen_edge]

    def _spot_free(cx_t: float, cy_t: float, half: float = 46.0) -> bool:
        if cx_t - half < 6 or cy_t - half < 6 or cx_t + half > W - 6 or cy_t + half > H - 6:
            return False
        return not any(not (cx_t + half + 8 < b[0] or cx_t - half - 8 > b[2] or cy_t + half + 8 < b[1] or cy_t - half - 8 > b[3]) for b in occupied_boxes)

    cx_f, cy_f = -1.0, -1.0
    if center_override is not None:
        if _spot_free(center_override[0], center_override[1], half=38.0):
            cx_f, cy_f = float(center_override[0]), float(center_override[1])
    else:
        for _ in range(14):
            if chosen_edge == "left":
                tx, ty = rng.uniform(48.0, min(86.0, W * 0.14)), rng.uniform(max(78.0, H * 0.22), min(H - 78.0, H * 0.78))
            elif chosen_edge == "right":
                tx, ty = W - rng.uniform(48.0, min(86.0, W * 0.14)), rng.uniform(max(78.0, H * 0.22), min(H - 78.0, H * 0.78))
            elif chosen_edge == "top":
                tx, ty = rng.uniform(max(86.0, W * 0.22), min(W - 86.0, W * 0.78)), rng.uniform(48.0, min(84.0, H * 0.14))
            else:
                tx, ty = rng.uniform(max(86.0, W * 0.22), min(W - 86.0, W * 0.78)), H - rng.uniform(48.0, min(84.0, H * 0.14))
            if _spot_free(tx, ty, half=42.0):
                cx_f, cy_f = tx, ty
                break
    if cx_f < 0.0:
        return None

    bjt_style = "classic_gif" if style == "classic_gif" else style
    sym = render_bjt(img, cx_f, cy_f, is_pnp, bjt_style, base_stroke, ink, rng, rot_deg=rot_d, flip_y=(rng.random() < 0.5))
    symbols.append(sym)
    occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
    ce_wires = _extend_border_bjt_leads(img, sym, orient_ce, wires, occupied_boxes, base_stroke, ink, rng, draw_wires_immediately)

    q_lbl = rng.choice(["Q13", "Q14", "Q11", "TR13", "Q102"])
    lx = int(round(sym.x2 + 18)) if chosen_edge == "left" else (int(round(sym.x1 - 18)) if chosen_edge == "right" else int(round(cx_f)))
    ly = int(round(cy_f - 18)) if chosen_edge in ("left", "right") else (int(round(sym.y2 + 16)) if chosen_edge == "top" else int(round(sym.y1 - 16)))
    draw_text_pil_or_cv(img, q_lbl, max(18, min(W - 18, lx)), max(14, min(H - 14, ly)), size=15, bold=False, ink=ink, rng=rng, center=True)

    return {
        "edge": chosen_edge,
        "orient": orient_ce,
        "bbox": (sym.x1, sym.y1, sym.x2, sym.y2),
        "ce_wires": [(w.x1, w.y1, w.x2, w.y2) for w in ce_wires],
    }


def place_aligned_gnd_row(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    y_rail: float,
    x_lo: float,
    x_hi: float,
    count: Optional[int] = None,
    drop_len: Optional[float] = None,
    preset_junctions: Optional[List[Tuple[float, float, int, bool]]] = None,
    draw_wires_immediately: bool = False,
) -> List[PlacedSymbol]:
    """Place a horizontal row of 3–6 horizontally aligned `gnd` symbols (same bar `y`, reproducing
    `toshiba_sa500_val_001_opamp`!). Their bars MUST stay `non_wire_outline == 0` and `comp_body_mask == 0`.
    """
    H, W = img.shape[:2]
    n_want = int(count) if count is not None else rng.randint(3, 6)
    drop = float(drop_len) if drop_len is not None else rng.uniform(22.0, 30.0)
    gy = float(y_rail) + drop
    if gy + 20.0 >= H - 4.0 or x_hi - x_lo < 110.0:
        return []

    max_fit = max(3, min(n_want, int((x_hi - x_lo) // 46.0) + 1))
    xs_gnd = np.linspace(x_lo, x_hi, max_fit)
    placed: List[PlacedSymbol] = []
    for gx_f in xs_gnd:
        gx = float(gx_f)
        if gx < 28.0 or gx > W - 28.0:
            continue
        box_try = (gx - 22.0, gy - 16.0, gx + 22.0, gy + 20.0)
        if any(_boxes_overlap(box_try, b, pad=6.0) for b in occupied_boxes):
            continue
        gsym = render_gnd(img, gx, gy, style, base_stroke, ink, rng, rot_deg=0)
        symbols.append(gsym)
        occupied_boxes.append((gsym.x1, gsym.y1, gsym.x2, gsym.y2))
        px, py = gsym.pins[0]
        seg = WireSeg(px, float(y_rail), px, py, base_stroke, ink)
        wires.append(seg)
        if draw_wires_immediately:
            cv2.line(img, (int(round(px)), int(round(y_rail))), (int(round(px)), int(round(py))), ink, base_stroke, cv2.LINE_AA)
        if preset_junctions is not None:
            preset_junctions.append((px, float(y_rail), base_stroke, True))
        placed.append(gsym)
    return placed


# ---------------------------------------------------------------------------
# Exact Geometric Wire Intersection Sweep (100% Recall Junctions & Crossings!)
# ---------------------------------------------------------------------------

def _merge_collinear_wires(wires: List[WireSeg]) -> Tuple[List[WireSeg], List[WireSeg]]:
    """Separate orthogonal segments into merged horizontal and vertical lists."""
    h_groups: Dict[int, List[Tuple[float, float, int, Tuple[int, int, int]]]] = {}
    v_groups: Dict[int, List[Tuple[float, float, int, Tuple[int, int, int]]]] = {}

    for w in wires:
        if w.length < 2.0:
            continue
        if w.is_h:
            yk = int(round(w.y1))
            a, b = min(w.x1, w.x2), max(w.x1, w.x2)
            h_groups.setdefault(yk, []).append((a, b, w.thickness, w.color))
        elif w.is_v:
            xk = int(round(w.x1))
            a, b = min(w.y1, w.y2), max(w.y1, w.y2)
            v_groups.setdefault(xk, []).append((a, b, w.thickness, w.color))

    def _merge(groups, horiz: bool) -> List[WireSeg]:
        out: List[WireSeg] = []
        for coord, spans in groups.items():
            spans.sort(key=lambda s: s[0])
            ca, cb, ct, cc = spans[0]
            for a, b, t, c in spans[1:]:
                if a <= cb + 2.5:
                    cb = max(cb, b)
                    ct = max(ct, t)
                else:
                    if horiz:
                        out.append(WireSeg(ca, float(coord), cb, float(coord), ct, cc))
                    else:
                        out.append(WireSeg(float(coord), ca, float(coord), cb, ct, cc))
                    ca, cb, ct, cc = a, b, t, c
            if horiz:
                out.append(WireSeg(ca, float(coord), cb, float(coord), ct, cc))
            else:
                out.append(WireSeg(float(coord), ca, float(coord), cb, ct, cc))
        return out

    return _merge(h_groups, True), _merge(v_groups, False)


def _segment_intersection_2d(
    ax1: float,
    ay1: float,
    ax2: float,
    ay2: float,
    bx1: float,
    by1: float,
    bx2: float,
    by2: float,
    tol: float = 2.5,
    min_arm: float = 7.0,
) -> Optional[Tuple[float, float, int]]:
    """Compute exact 2D intersection `(ix, iy, arms)` between two non-collinear segments."""
    dax, day = ax2 - ax1, ay2 - ay1
    dbx, dby = bx2 - bx1, by2 - by1
    len_a = math.hypot(dax, day)
    len_b = math.hypot(dbx, dby)
    if len_a < 2.0 or len_b < 2.0:
        return None
    denom = dax * dby - day * dbx
    if abs(denom) < 1e-4 * len_a * len_b:
        return None
    rx, ry = bx1 - ax1, by1 - ay1
    ta = (rx * dby - ry * dbx) / denom
    tb = (rx * day - ry * dax) / denom
    ta_tol = tol / len_a
    tb_tol = tol / len_b
    if not (-ta_tol <= ta <= 1.0 + ta_tol and -tb_tol <= tb <= 1.0 + tb_tol):
        return None
    ix = ax1 + ta * dax
    iy = ay1 + ta * day
    a_lo = ta * len_a
    a_hi = (1.0 - ta) * len_a
    b_lo = tb * len_b
    b_hi = (1.0 - tb) * len_b
    arms = int(a_lo >= min_arm) + int(a_hi >= min_arm) + int(b_lo >= min_arm) + int(b_hi >= min_arm)
    if arms < 3:
        return None
    return (ix, iy, arms)


def _emit_preset_intersections(
    img: np.ndarray,
    preset_junctions: Optional[Sequence[Tuple[float, float, int, bool]]],
    preset_crossings: Optional[Sequence[Tuple[float, float, int]]],
    ink: Tuple[int, int, int],
) -> Tuple[List[Annotation], List[Tuple[float, float]]]:
    """Draw & annotate preset junctions and crossings, returning `(anns, preset_pts)`."""
    H, W = img.shape[:2]
    anns: List[Annotation] = []
    preset_pts: List[Tuple[float, float]] = []
    if preset_junctions:
        for jx, jy, mt, draw_dot in preset_junctions:
            if jx < 6 or jx > W - 6 or jy < 6 or jy > H - 6:
                continue
            if any(math.hypot(jx - px, jy - py) < 1.5 for px, py in preset_pts):
                continue
            preset_pts.append((float(jx), float(jy)))
            if draw_dot:
                dot_r = int(round(max(3.5, min(9.5, mt * 1.15 + 2.5))))
                cv2.circle(img, (int(round(jx)), int(round(jy))), dot_r, ink, -1, cv2.LINE_AA)
                box_s = max(22.0, dot_r * 3.4)
            else:
                box_s = max(22.0, 18.0 + mt * 1.4)
            hs = box_s * 0.5
            kps = [(float(jx), float(jy), KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(JUNCTION_CLASS_ID, jx - hs, jy - hs, jx + hs, jy + hs, kps))

    if preset_crossings:
        for cx_p, cy_p, mt in preset_crossings:
            if cx_p < 6 or cx_p > W - 6 or cy_p < 6 or cy_p > H - 6:
                continue
            if any(math.hypot(cx_p - px, cy_p - py) < 1.5 for px, py in preset_pts):
                continue
            preset_pts.append((float(cx_p), float(cy_p)))
            hs = max(24.0, 20.0 + mt * 1.4) * 0.5
            kps = [(float(cx_p), float(cy_p), KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(CROSSING_CLASS_ID, cx_p - hs, cy_p - hs, cx_p + hs, cy_p + hs, kps))
    return anns, preset_pts


def _collect_wire_intersection_candidates(
    wires: Sequence[WireSeg],
    h_segs: Sequence[WireSeg],
    v_segs: Sequence[WireSeg],
    symbols: Sequence[PlacedSymbol],
    exclusion_discs: Sequence[Tuple[float, float, float]],
    W: int,
    H: int,
    include_diagonal: bool,
) -> List[Tuple[float, float, int, int]]:
    """Sweep orthogonal (and optionally diagonal) wire pairs for 3-/4-way intersections."""
    def _blocked(x: float, y: float) -> bool:
        for sym in symbols:
            if (sym.x1 - 2.0) <= x <= (sym.x2 + 2.0) and (sym.y1 - 2.0) <= y <= (sym.y2 + 2.0):
                return True
        return any(math.hypot(x - ex, y - ey) <= er for ex, ey, er in exclusion_discs)

    candidates: List[Tuple[float, float, int, int]] = []
    tol, min_arm = 2.5, 7.0
    for h in h_segs:
        hy = h.y1
        hx1, hx2 = min(h.x1, h.x2), max(h.x1, h.x2)
        for v in v_segs:
            vx = v.x1
            vy1, vy2 = min(v.y1, v.y2), max(v.y1, v.y2)
            if (hx1 - tol) <= vx <= (hx2 + tol) and (vy1 - tol) <= hy <= (vy2 + tol):
                if vx < 12 or vx > W - 12 or hy < 12 or hy > H - 12 or _blocked(vx, hy):
                    continue
                arms = int(vx - hx1 >= min_arm) + int(hx2 - vx >= min_arm) + int(hy - vy1 >= min_arm) + int(vy2 - hy >= min_arm)
                if arms >= 3:
                    candidates.append((vx, hy, arms, max(h.thickness, v.thickness)))

    if include_diagonal:
        diag_segs = [w for w in wires if w.wire_channel == 2 and w.length >= 2.0]
        ortho_segs = list(h_segs) + list(v_segs)
        for i_d, d1 in enumerate(diag_segs):
            for other in diag_segs[i_d + 1 :] + ortho_segs:
                hit = _segment_intersection_2d(d1.x1, d1.y1, d1.x2, d1.y2, other.x1, other.y1, other.x2, other.y2, tol=tol, min_arm=min_arm)
                if hit is not None:
                    ix, iy, arms = hit
                    if 12 <= ix <= W - 12 and 12 <= iy <= H - 12 and not _blocked(ix, iy):
                        candidates.append((ix, iy, arms, max(d1.thickness, other.thickness)))
    return candidates


def resolve_intersections(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    exclusion_discs: List[Tuple[float, float, float]],
    style: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
    forced_crossing_prob: float = 0.62,
    *,
    dedup_dist: float = 11.0,
    preset_junctions: Optional[Sequence[Tuple[float, float, int, bool]]] = None,
    preset_crossings: Optional[Sequence[Tuple[float, float, int]]] = None,
    include_diagonal: bool = False,
) -> List[Annotation]:
    """Analytically find EVERY wire T-junction & 4-way crossing outside component bodies,
    draw solid junction dots (or clean dotless crossings), and emit pixel-exact annotations!
    """
    h_segs, v_segs = _merge_collinear_wires(wires)
    H, W = img.shape[:2]
    anns, preset_pts = _emit_preset_intersections(img, preset_junctions, preset_crossings, ink)
    candidates = _collect_wire_intersection_candidates(wires, h_segs, v_segs, symbols, exclusion_discs, W, H, include_diagonal)

    preset_skip = max(3.5, min(8.0, float(dedup_dist)))
    candidates.sort(key=lambda c: -c[2])
    kept: List[Tuple[float, float, int, int]] = []
    for ix, iy, deg, mt in candidates:
        if any(math.hypot(ix - px, iy - py) < preset_skip for px, py in preset_pts):
            continue
        if any(math.hypot(ix - kx, iy - ky) < dedup_dist for kx, ky, _, _ in kept):
            continue
        kept.append((ix, iy, deg, mt))

    for ix, iy, deg, mt in kept:
        if deg == 4:
            if rng.random() < forced_crossing_prob:
                if style == "classic_gif" and rng.random() < 0.05:
                    hr = 6
                    cv2.line(img, (int(round(ix - hr)), int(round(iy))), (int(round(ix + hr)), int(round(iy))), (255, 255, 255), mt + 2)
                    cv2.ellipse(img, (int(round(ix)), int(round(iy))), (hr, hr), 0, 180, 360, ink, max(2, mt), cv2.LINE_AA)
                hs = max(26.0, 22.0 + mt * 1.4) * 0.5
                kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
                anns.append(Annotation(CROSSING_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))
            else:
                dot_r = int(round(max(4.5, min(8.5, mt * 1.15 + rng.uniform(2.5, 4.2)))))
                cv2.circle(img, (int(round(ix)), int(round(iy))), dot_r, ink, -1, cv2.LINE_AA)
                hs = max(22.0, dot_r * 3.4) * 0.5
                kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
                anns.append(Annotation(JUNCTION_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))
        else:
            dot_prob = 0.86 if style == "pioneer" else 0.72
            if rng.random() < dot_prob:
                dot_r = int(round(max(4.0, min(8.0, mt * 1.10 + rng.uniform(2.2, 3.8)))))
                cv2.circle(img, (int(round(ix)), int(round(iy))), dot_r, ink, -1, cv2.LINE_AA)
                hs = max(22.0, dot_r * 3.4) * 0.5
            else:
                hs = max(22.0, 18.0 + mt * 1.4) * 0.5
            kps = [(ix, iy, KPT_VIS_VISIBLE)] + [(0.0, 0.0, KPT_VIS_UNUSED)] * (NUM_KEYPOINTS - 1)
            anns.append(Annotation(JUNCTION_CLASS_ID, ix - hs, iy - hs, ix + hs, iy + hs, kps))
    return anns


def _symbols_to_pose_annotations(
    symbols: Sequence[PlacedSymbol],
    jc_anns: Sequence[Annotation],
) -> List[Annotation]:
    """Convert placed symbols + `ic_pin` annotations + junction/crossing annotations to YOLO-pose list."""
    anns: List[Annotation] = []
    for sym in symbols:
        cid = CLASS_TO_ID[sym.comp_type]
        n_expected = 4 if sym.comp_type == "ind" else CLASS_PIN_COUNT[sym.comp_type]
        kps: List[Tuple[float, float, int]] = [
            (float(sym.pins[k][0]), float(sym.pins[k][1]), KPT_VIS_VISIBLE)
            if (k < n_expected and k < len(sym.pins))
            else (0.0, 0.0, KPT_VIS_UNUSED)
            for k in range(NUM_KEYPOINTS)
        ]
        anns.append(Annotation(cid, sym.x1, sym.y1, sym.x2, sym.y2, kps))
        if sym.ic_pin_anns:
            anns.extend(sym.ic_pin_anns)
    anns.extend(jc_anns)
    return anns


def _route_pin_to_grid_track(
    px: float,
    py: float,
    dx: float,
    dy: float,
    xs: Sequence[float],
    ys: Sequence[float],
    W: int,
    H: int,
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    wires: List[WireSeg],
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    border_margin: float = 4.0,
    clamp_margin: float = 20.0,
    fallback_range: Tuple[float, float] = (28.0, 65.0),
    box_backoff: float = 12.0,
    h_turn_prob: float = 0.72,
) -> None:
    """Route a component pin outward to the nearest clear Manhattan grid track."""
    if px < border_margin or px > W - border_margin or py < border_margin or py > H - border_margin:
        return
    if abs(dx) >= abs(dy):
        cands = [x for x in xs if (x - px) * dx >= 14.0]
        tx = min(cands, key=lambda x: abs(x - px)) if cands else max(clamp_margin, min(W - clamp_margin, px + dx * rng.uniform(*fallback_range)))
        for b in occupied_boxes:
            if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4.0):
                continue
            if _segment_hits_box(px, py, tx, py, b, margin=2.0):
                tx = (b[0] - box_backoff) if dx > 0 else (b[2] + box_backoff)
        if (tx - px) * dx >= 6.0:
            if math.hypot(tx - px, 0.0) >= 1.5:
                wires.append(WireSeg(float(px), float(py), float(tx), float(py), int(base_stroke), ink))
            if rng.random() < h_turn_prob:
                ty = min(ys, key=lambda y: abs(y - py))
                if abs(ty - py) >= 12.0 and not any(_segment_hits_box(tx, py, tx, ty, b, margin=1.0) for b in occupied_boxes):
                    wires.append(WireSeg(float(tx), float(py), float(tx), float(ty), int(base_stroke), ink))
    else:
        cands = [y for y in ys if (y - py) * dy >= 14.0]
        ty = min(cands, key=lambda y: abs(y - py)) if cands else max(clamp_margin, min(H - clamp_margin, py + dy * rng.uniform(*fallback_range)))
        for b in occupied_boxes:
            if _boxes_overlap((px - 1, py - 1, px + 1, py + 1), b, pad=4.0):
                continue
            if _segment_hits_box(px, py, px, ty, b, margin=2.0):
                ty = (b[1] - box_backoff) if dy > 0 else (b[3] + box_backoff)
        if (ty - py) * dy >= 6.0:
            if math.hypot(0.0, ty - py) >= 1.5:
                wires.append(WireSeg(float(px), float(py), float(px), float(ty), int(base_stroke), ink))
            if rng.random() < 0.65:
                tx = min(xs, key=lambda x: abs(x - px))
                if abs(tx - px) >= 12.0 and not any(_segment_hits_box(px, ty, tx, ty, b, margin=1.0) for b in occupied_boxes):
                    wires.append(WireSeg(float(px), float(ty), float(tx), float(ty), int(base_stroke), ink))


def _scene_box_can_place(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    W: int,
    H: int,
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    wires: Sequence[WireSeg],
    *,
    pad: float = 14.0,
    allow_edge_clip: bool = False,
    check_wires: bool = False,
) -> bool:
    if not allow_edge_clip:
        if x1 < 26 or y1 < 26 or x2 > W - 26 or y2 > H - 36:
            return False
    elif y1 < 26 or y2 > H - 36:
        return False
    if any(_boxes_overlap((x1, y1, x2, y2), b, pad=pad) for b in occupied_boxes):
        return False
    if check_wires and any(_segment_hits_box(w.x1, w.y1, w.x2, w.y2, (x1, y1, x2, y2), margin=2.0) for w in wires):
        return False
    return True


def _setup_scene_canvas_and_grid(
    archetype: str,
    return_wire_masks: bool,
    rng: random.Random,
) -> Tuple[np.ndarray, Tuple[int, int, int], int, int, bool, Optional[np.ndarray], List[float], List[float]]:
    """Sample scene canvas dimensions, strokes, paper tint, halftone bands, and Manhattan tracks."""
    if archetype == "yamaha":
        W, H = rng.choice([896, 960, 1024, 1088]), rng.choice([832, 896, 960, 1024])
        base_stroke, bus_stroke = rng.choices([2, 3], weights=[0.65, 0.35])[0], rng.choice([3, 4, 5])
        bg_val, ink_val = rng.randint(248, 255), rng.randint(0, 18)
    elif archetype == "partial_board":
        W, H = rng.choice([768, 832, 896, 960, 1024]), rng.choice([640, 704, 768, 832, 896])
        base_stroke, bus_stroke = rng.choices([2, 3], weights=[0.55, 0.45])[0], rng.choice([4, 5, 6])
        bg_val, ink_val = rng.randint(245, 255), rng.randint(0, 18)
    elif archetype == "pioneer":
        W, H = rng.choice([704, 768, 832, 896, 960]), rng.choice([576, 640, 704, 768, 832, 896])
        base_stroke, bus_stroke = rng.choices([2, 3], weights=[0.55, 0.45])[0], rng.choice([5, 6, 7, 8])
        bg_val, ink_val = rng.randint(245, 255), rng.randint(0, 18)
    elif archetype == "classic_gif":
        W, H = rng.choice([576, 640, 704, 768]), rng.choice([416, 448, 512, 576])
        base_stroke, bus_stroke = rng.choices([1, 2], weights=[0.45, 0.55])[0], rng.choice([2, 3])
        bg_val, ink_val = rng.randint(250, 255), rng.randint(0, 14)
    else:
        W, H = rng.choice([640, 768, 832, 896, 960]), rng.choice([640, 704, 768, 832, 928])
        base_stroke, bus_stroke = rng.choices([2, 3], weights=[0.60, 0.40])[0], rng.choice([4, 5, 6, 7])
        bg_val, ink_val = rng.randint(244, 255), rng.randint(0, 20)

    has_outlines = rng.random() < 0.56
    outline_mask: Optional[np.ndarray] = np.zeros((H, W), dtype=np.uint8) if return_wire_masks else None

    if archetype == "yamaha" and rng.random() < 0.72:
        img = np.full((H, W, 3), (bg_val - rng.randint(6, 14), bg_val - rng.randint(1, 5), bg_val), dtype=np.uint8)
    elif rng.random() < 0.25:
        img = np.full((H, W, 3), (bg_val - 6, bg_val - 2, bg_val), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), bg_val, dtype=np.uint8)
    ink = (ink_val, ink_val, ink_val)

    if (archetype == "pioneer" and rng.random() < 0.85) or (archetype == "mixed_dense" and rng.random() < 0.65):
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    margin_l, margin_r = rng.randint(62, 92), rng.randint(58, 86)
    margin_t, margin_b = rng.randint(54, 82), rng.randint(76, 106)
    n_cols = rng.randint(6, 8 if W >= 832 else 7)
    n_rows = rng.randint(5, 7 if H >= 704 else 6)
    xs = [margin_l + (W - margin_l - margin_r) * i / (n_cols - 1) + rng.uniform(-10, 10) for i in range(n_cols)]
    ys = [margin_t + (H - margin_t - margin_b) * j / (n_rows - 1) + rng.uniform(-8, 8) for j in range(n_rows)]
    xs[0], xs[-1] = max(50.0, xs[0]), min(W - 50.0, xs[-1])
    ys[0], ys[-1] = max(48.0, ys[0]), min(H - 68.0, ys[-1])
    return img, ink, base_stroke, bus_stroke, has_outlines, outline_mask, sorted(xs), sorted(ys)


def _place_scene_anchors(
    img: np.ndarray,
    xs: Sequence[float],
    ys: Sequence[float],
    archetype: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    has_outlines: bool,
    outline_mask: Optional[np.ndarray],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Place active/large multi-pin anchors (ICs, op-amps, transistors, transformers, crystals) and route pins."""
    H, W = img.shape[:2]
    n_cols, n_rows = len(xs), len(ys)
    if archetype == "yamaha":
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights, n_anchors = [0.16, 0.25, 0.05, 0.03, 0.03, 0.03, 0.14, 0.16, 0.09, 0.06], rng.randint(4, 6)
    elif archetype == "mixed_dense":
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "voltage", "crystal"]
        anchor_weights, n_anchors = [0.08, 0.08, 0.09, 0.10, 0.10, 0.10, 0.11, 0.17, 0.07, 0.04, 0.06], rng.randint(4, 5)
    elif archetype == "partial_board":
        anchor_pool = ["npn", "pnp", "njf", "nmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights, n_anchors = [0.20, 0.18, 0.09, 0.08, 0.14, 0.14, 0.11, 0.06], rng.randint(2, 4)
    elif archetype == "pioneer":
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "crystal"]
        anchor_weights, n_anchors = [0.15, 0.13, 0.09, 0.08, 0.07, 0.07, 0.10, 0.19, 0.06, 0.06], rng.randint(3, 5)
    else:
        anchor_pool = ["npn", "pnp", "njf", "pjf", "nmos", "pmos", "opamp", "ic", "transformer", "voltage", "crystal"]
        anchor_weights, n_anchors = [0.11, 0.09, 0.09, 0.08, 0.08, 0.08, 0.12, 0.17, 0.07, 0.05, 0.06], rng.randint(3, 4)

    chosen_anchors = rng.choices(anchor_pool, weights=anchor_weights, k=n_anchors)
    chosen_anchors.sort(key=lambda a: 0 if a == "ic" else (1 if a == "opamp" else 2))
    seen_big = False
    filtered_anchors: List[str] = []
    for a in chosen_anchors:
        if a in ("ic", "opamp"):
            if seen_big:
                if a == "opamp" and rng.random() < 0.25:
                    filtered_anchors.append(a)
                    continue
                a = rng.choice(["npn", "pnp", "njf", "nmos", "transformer"])
            else:
                seen_big = True
        filtered_anchors.append(a)

    interior_spots = [(xs[i], ys[j]) for i in range(1, n_cols - 1) for j in range(1, n_rows - 1)]
    rng.shuffle(interior_spots)
    for anchor_type in filtered_anchors:
        placed = False
        if anchor_type == "ic":
            acx, acy = W * rng.uniform(0.42, 0.58), H * rng.uniform(0.36, 0.64)
            if _scene_box_can_place(acx - 240, acy - 78, acx + 240, acy + 78, W, H, occupied_boxes, wires, pad=12.0):
                sym = render_ic(img, acx, acy, archetype, base_stroke, ink, rng)
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                placed = True
        if placed:
            continue
        for (acx, acy) in interior_spots:
            fw, fh = (125, 76) if anchor_type == "ic" else ((100, 82) if anchor_type == "opamp" else ((96, 92) if anchor_type == "transformer" else (48, 48)))
            if not _scene_box_can_place(acx - fw, acy - fh, acx + fw, acy + fh, W, H, occupied_boxes, wires, pad=18.0):
                continue
            if anchor_type == "transformer":
                x_syms, x_wires, asm_box = render_transformer_assembly(
                    img, acx, acy, rng.choice(["V", "H"]), archetype, base_stroke, ink, rng,
                    shield_box=(None if has_outlines else False), outline_mask=outline_mask,
                )
                symbols.extend(x_syms)
                wires.extend(x_wires)
                occupied_boxes.append(asm_box)
                for xs_ in x_syms:
                    occupied_boxes.append((xs_.x1, xs_.y1, xs_.x2, xs_.y2))
                break
            sym = _render_scene_anchor_symbol(anchor_type, img, acx, acy, archetype, base_stroke, ink, rng)
            if sym is not None:
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                break

    for sym in symbols:
        for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
            _route_pin_to_grid_track(px, py, dx, dy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng)
        for (px, py, (dx, dy)) in sym.extra_pins:
            _route_pin_to_grid_track(px, py, dx, dy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng)


def _render_scene_anchor_symbol(
    anchor_type: str,
    img: np.ndarray,
    acx: float,
    acy: float,
    archetype: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> Optional[PlacedSymbol]:
    if anchor_type == "npn":
        return render_bjt(img, acx, acy, False, archetype, base_stroke, ink, rng)
    if anchor_type == "pnp":
        return render_bjt(img, acx, acy, True, archetype, base_stroke, ink, rng)
    if anchor_type == "njf":
        return render_jfet(img, acx, acy, False, archetype, base_stroke, ink, rng)
    if anchor_type == "pjf":
        return render_jfet(img, acx, acy, True, archetype, base_stroke, ink, rng)
    if anchor_type == "nmos":
        return render_mosfet(img, acx, acy, False, archetype, base_stroke, ink, rng)
    if anchor_type == "pmos":
        return render_mosfet(img, acx, acy, True, archetype, base_stroke, ink, rng)
    if anchor_type == "opamp":
        return render_opamp(img, acx, acy, archetype, base_stroke, ink, rng)
    if anchor_type == "ic":
        return render_ic(img, acx, acy, archetype, base_stroke, ink, rng)
    if anchor_type == "voltage":
        return render_voltage(img, acx, acy, rng.choice(["V", "H"]), archetype, base_stroke, ink, rng)
    if anchor_type == "crystal":
        return render_crystal(img, acx, acy, archetype, base_stroke, ink, rng, terminals=3 if rng.random() < 0.65 else 2)
    return None


def _wire_inline_series_pair(
    s1: PlacedSymbol,
    s2: PlacedSymbol,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    mx: float,
    my: float,
    orient: str,
    base_stroke: int,
    c_ink: Tuple[int, int, int],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
) -> None:
    """Register two inline series symbols (series caps or stacked bias diodes) and connect wires."""
    symbols.extend([s1, s2])
    occupied_boxes.append((s1.x1, s1.y1, s1.x2, s1.y2))
    occupied_boxes.append((s2.x1, s2.y1, s2.x2, s2.y2))
    idx = 0 if orient == "H" else 1
    s1_lo, s1_hi = (s1.pins[0], s1.pins[1]) if s1.pins[0][idx] <= s1.pins[1][idx] else (s1.pins[1], s1.pins[0])
    s2_lo, s2_hi = (s2.pins[0], s2.pins[1]) if s2.pins[0][idx] <= s2.pins[1][idx] else (s2.pins[1], s2.pins[0])
    segs = (
        [(min(x1, x2), my, s1_lo[0], s1_lo[1]), (s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1]), (s2_hi[0], s2_hi[1], max(x1, x2), my)]
        if orient == "H"
        else [(mx, min(y1, y2), s1_lo[0], s1_lo[1]), (s1_hi[0], s1_hi[1], s2_lo[0], s2_lo[1]), (s2_hi[0], s2_hi[1], mx, max(y1, y2))]
    )
    for ax, ay, bx, by in segs:
        if math.hypot(bx - ax, by - ay) >= 1.5:
            wires.append(WireSeg(float(ax), float(ay), float(bx), float(by), int(base_stroke), c_ink))


def _place_scene_twopin_edge(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    orient: str,
    img: np.ndarray,
    xs: Sequence[float],
    ys: Sequence[float],
    archetype: str,
    twopin_pool: Sequence[str],
    twopin_weights: Sequence[float],
    base_stroke: int,
    ink: Tuple[int, int, int],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> None:
    """Populate one Manhattan grid edge with either an inline 2-pin symbol (or series pair) or plain wire."""
    H, W = img.shape[:2]
    span = math.hypot(x2 - x1, y2 - y1)
    if span < 56.0:
        if not any(_segment_hits_box(x1, y1, x2, y2, b, margin=1.0) for b in occupied_boxes) and span >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(base_stroke), ink))
        return
    mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    if any(_segment_hits_box(x1, y1, x2, y2, b, margin=3.0) for b in occupied_boxes):
        return

    if rng.random() < 0.68:
        ctype = rng.choices(twopin_pool, weights=twopin_weights)[0]
        if ctype == "ind" and span < (52.0 if archetype == "classic_gif" else 74.0):
            ctype = rng.choice(["res", "cap", "polcap", "diode", "zener"])
        if ctype == "voltage" and span < 74.0:
            ctype = rng.choice(["res", "cap", "zener"])

        fw, fh = (36, 20) if orient == "H" else (20, 36)
        if ctype == "ind":
            fw, fh = ((32, 16) if orient == "H" else (16, 32)) if archetype == "classic_gif" else ((44, 24) if orient == "H" else (24, 44))
        elif ctype == "voltage":
            fw, fh = (34, 30) if orient == "H" else (30, 34)

        if _scene_box_can_place(mx - fw, my - fh, mx + fw, my + fh, W, H, occupied_boxes, wires, pad=8.0, check_wires=True):
            c_ink = (0, 0, 220) if (archetype == "classic_gif" and rng.random() < 0.06) else ink
            if ctype == "cap" and span >= 104.0 and rng.random() < 0.28:
                off = rng.uniform(22.0, 28.0)
                c1, c2 = ((mx - off, my), (mx + off, my)) if orient == "H" else ((mx, my - off), (mx, my + off))
                if _scene_box_can_place(min(c1[0], c2[0]) - 22, min(c1[1], c2[1]) - 22, max(c1[0], c2[0]) + 22, max(c1[1], c2[1]) + 22, W, H, occupied_boxes, wires, pad=6.0, check_wires=True):
                    s1 = render_cap(img, c1[0], c1[1], orient, archetype, base_stroke, c_ink, rng, variant="thick")
                    s2 = render_cap(img, c2[0], c2[1], orient, archetype, base_stroke, c_ink, rng, variant="thick")
                    _wire_inline_series_pair(s1, s2, x1, y1, x2, y2, mx, my, orient, base_stroke, c_ink, wires, symbols, occupied_boxes)
                    return
            if ctype == "diode" and span >= 108.0 and rng.random() < 0.22:
                off = rng.uniform(21.0, 27.0)
                c1, c2 = ((mx - off, my), (mx + off, my)) if orient == "H" else ((mx, my - off), (mx, my + off))
                if _scene_box_can_place(min(c1[0], c2[0]) - 22, min(c1[1], c2[1]) - 22, max(c1[0], c2[0]) + 22, max(c1[1], c2[1]) + 22, W, H, occupied_boxes, wires, pad=6.0, check_wires=True):
                    s1 = render_diode_or_zener(img, c1[0], c1[1], orient, False, archetype, base_stroke, c_ink, rng)
                    s2 = render_diode_or_zener(img, c2[0], c2[1], orient, False, archetype, base_stroke, c_ink, rng)
                    _wire_inline_series_pair(s1, s2, x1, y1, x2, y2, mx, my, orient, base_stroke, c_ink, wires, symbols, occupied_boxes)
                    return

            if ctype == "res":
                sym = render_res(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
            elif ctype == "cap":
                sym = render_cap(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
            elif ctype == "polcap":
                sym = render_polcap(img, mx, my, orient, archetype, base_stroke, c_ink, rng)
            elif ctype == "ind":
                sym = render_ind(img, mx, my, orient, archetype, base_stroke, c_ink, rng, lead_style="axial", max_span=max(40.0, span - 22.0))
            elif ctype == "diode":
                sym = render_diode_or_zener(img, mx, my, orient, False, archetype, base_stroke, c_ink, rng)
            elif ctype == "zener":
                sym = render_diode_or_zener(img, mx, my, orient, True, archetype, base_stroke, c_ink, rng)
            elif ctype == "crystal":
                rot_c = rng.choice([90, 270]) if orient == "H" else rng.choice([0, 180])
                sym = render_crystal(img, mx, my, archetype, base_stroke, c_ink, rng, terminals=2, rot_deg=rot_c)
            else:
                sym = render_voltage(img, mx, my, orient, archetype, base_stroke, c_ink, rng)

            symbols.append(sym)
            occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
            p0, p1 = sym.pins[0], sym.pins[1]
            if orient == "H":
                p_lo, p_hi = (p0, p1) if p0[0] <= p1[0] else (p1, p0)
                for ax, ay, bx, by in ((min(x1, x2), my, p_lo[0], p_lo[1]), (p_hi[0], p_hi[1], max(x1, x2), my)):
                    if math.hypot(bx - ax, by - ay) >= 1.5:
                        wires.append(WireSeg(float(ax), float(ay), float(bx), float(by), int(base_stroke), c_ink))
            else:
                p_lo, p_hi = (p0, p1) if p0[1] <= p1[1] else (p1, p0)
                for ax, ay, bx, by in ((mx, min(y1, y2), p_lo[0], p_lo[1]), (p_hi[0], p_hi[1], mx, max(y1, y2))):
                    if math.hypot(bx - ax, by - ay) >= 1.5:
                        wires.append(WireSeg(float(ax), float(ay), float(bx), float(by), int(base_stroke), c_ink))
            for (epx, epy, (edx, edy)) in sym.extra_pins:
                _route_pin_to_grid_track(epx, epy, edx, edy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng)
            if sym.comp_type == "ind" and len(sym.pins) > 2:
                for (tpx, tpy), (tdx, tdy) in zip(sym.pins[2:], sym.pin_dirs[2:]):
                    _route_pin_to_grid_track(tpx, tpy, tdx, tdy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng)
            return

    if span >= 1.5:
        wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(base_stroke), ink))


def _place_scene_gnds_antennas_and_buses(
    img: np.ndarray,
    xs: Sequence[float],
    ys: Sequence[float],
    archetype: str,
    has_bot_bus: bool,
    base_stroke: int,
    bus_stroke: int,
    ink: Tuple[int, int, int],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> List[Tuple[float, float, float, float]]:
    """Place aligned GND rows, near-border BJT hard negative, antennas, and long cross-bus wires."""
    H, W = img.shape[:2]
    n_cols, n_rows = len(xs), len(ys)
    placed_gnd_row: List[PlacedSymbol] = []
    if rng.random() < 0.82:
        gnd_rail_y = ys[-1]
        if not has_bot_bus and math.hypot(xs[-1] - xs[0], 0.0) >= 1.5:
            wires.append(WireSeg(float(xs[0]), float(gnd_rail_y), float(xs[-1]), float(gnd_rail_y), int(base_stroke), ink))
        placed_gnd_row = place_aligned_gnd_row(
            img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng,
            y_rail=gnd_rail_y, x_lo=xs[0] + 18.0, x_hi=xs[-1] - 18.0, count=rng.randint(3, 6),
        )
    if len(placed_gnd_row) < 3:
        n_gnds = rng.randint(3, 6) if archetype == "yamaha" else rng.randint(2, 4)
        gnd_cols = list(range(n_cols))
        rng.shuffle(gnd_cols)
        placed_gnds = len(placed_gnd_row)
        for ci in gnd_cols:
            if placed_gnds >= n_gnds:
                break
            gx = xs[ci] + rng.uniform(-14, 14)
            gy_rail = ys[-1] if (has_bot_bus and rng.random() < 0.72) else ys[rng.randint(1, n_rows - 1)]
            gy = gy_rail + rng.uniform(22, 32)
            if _scene_box_can_place(gx - 22, gy - 15, gx + 22, gy + 19, W, H, occupied_boxes, wires, pad=8.0, check_wires=True):
                sym = render_gnd(img, gx, gy, archetype, base_stroke, ink, rng)
                symbols.append(sym)
                occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                if math.hypot(0.0, sym.pins[0][1] - gy_rail) >= 1.5:
                    wires.append(WireSeg(float(sym.pins[0][0]), float(gy_rail), float(sym.pins[0][0]), float(sym.pins[0][1]), int(base_stroke), ink))
                placed_gnds += 1

    bt_protected_boxes: List[Tuple[float, float, float, float]] = []
    if rng.random() < 0.85:
        bt_meta = place_near_border_transistor(img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng)
        if bt_meta is not None:
            for (wx1, wy1, wx2, wy2) in bt_meta["ce_wires"]:
                bt_protected_boxes.append((min(wx1, wx2) - 6.0, min(wy1, wy2) - 6.0, max(wx1, wx2) + 6.0, max(wy1, wy2) + 6.0))

    ant_prob = 0.12 if archetype == "yamaha" else (0.72 if archetype == "mixed_dense" else 0.48)
    if rng.random() < ant_prob:
        placed_ant = False
        cand_rails = list(range(len(ys) - 1))
        rng.shuffle(cand_rails)
        for rj in cand_rails:
            ay_rail = ys[rj]
            ay = ay_rail - rng.uniform(28, 38)
            if ay < 36:
                continue
            cand_xs = list(xs)
            rng.shuffle(cand_xs)
            for ax_base in cand_xs:
                ax = ax_base + rng.uniform(-18, 18)
                if _scene_box_can_place(ax - 24, ay - 26, ax + 24, ay + 22, W, H, occupied_boxes, wires, pad=8.0, check_wires=True):
                    sym = render_antenna(img, ax, ay, "V", archetype, base_stroke, ink, rng)
                    symbols.append(sym)
                    occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
                    p0x, p0y = sym.pins[0]
                    dx, dy = sym.pin_dirs[0]
                    if abs(dy) >= abs(dx):
                        if abs(ay_rail - p0y) >= 1.5:
                            wires.append(WireSeg(float(p0x), float(p0y), float(p0x), float(ay_rail), int(base_stroke), ink))
                    else:
                        tx = min(xs, key=lambda x: abs(x - p0x))
                        if abs(tx - p0x) >= 1.5:
                            wires.append(WireSeg(float(p0x), float(p0y), float(tx), float(p0y), int(base_stroke), ink))
                    placed_ant = True
                    break
            if placed_ant:
                break

    n_long = rng.randint(6, 11) if archetype != "classic_gif" else rng.randint(4, 7)
    for _ in range(n_long):
        if rng.random() < 0.55:
            ly = rng.uniform(ys[0] + 16, ys[-1] - 16)
            c0 = rng.randint(0, max(0, n_cols - 3))
            c1 = rng.randint(c0 + 2, n_cols - 1)
            lx1 = 0.0 if (c0 == 0 and rng.random() < 0.35) else xs[c0]
            lx2 = float(W) if (c1 == n_cols - 1 and rng.random() < 0.35) else xs[c1]
            if not any(_segment_hits_box(lx1, ly, lx2, ly, b, margin=5.0) for b in occupied_boxes):
                wt = bus_stroke if (archetype != "classic_gif" and rng.random() < 0.28) else base_stroke
                if abs(lx2 - lx1) >= 1.5:
                    wires.append(WireSeg(float(lx1), float(ly), float(lx2), float(ly), int(wt), ink))
        else:
            lx = rng.uniform(xs[0] + 16, xs[-1] - 16)
            r0 = rng.randint(0, max(0, n_rows - 3))
            r1 = rng.randint(r0 + 2, n_rows - 1)
            ly1 = 0.0 if (r0 == 0 and rng.random() < 0.35) else ys[r0]
            ly2 = float(H) if (r1 == n_rows - 1 and rng.random() < 0.35) else ys[r1]
            if not any(_segment_hits_box(lx, ly1, lx, ly2, b, margin=5.0) for b in occupied_boxes):
                wt = bus_stroke if (archetype != "classic_gif" and rng.random() < 0.28) else base_stroke
                if abs(ly2 - ly1) >= 1.5:
                    wires.append(WireSeg(float(lx), float(ly1), float(lx), float(ly2), int(wt), ink))
    return bt_protected_boxes


def _draw_yamaha_signal_overlays(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    has_outlines: bool,
    outline_mask: Optional[np.ndarray],
    base_stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> List[Tuple[float, float, int]]:
    """Draw Yamaha-style translucent colored signal stripes, stage edge rule, and X-crossover."""
    H, W = img.shape[:2]
    extra_crossings: List[Tuple[float, float, int]] = []
    rail_palette = [(75, 75, 235), (150, 130, 240), (225, 140, 60), (90, 185, 85), (195, 95, 180), (60, 165, 240)]
    overlay = img.copy()
    drew_overlay = False
    chosen_rail_col = rng.choice(rail_palette)
    for w in wires:
        if math.hypot(w.x2 - w.x1, w.y2 - w.y1) >= 70.0 and rng.random() < 0.36:
            rcol = chosen_rail_col if rng.random() < 0.65 else rng.choice(rail_palette)
            cv2.line(overlay, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), rcol, rng.randint(7, 13), cv2.LINE_AA)
            drew_overlay = True
    if drew_overlay:
        alpha = rng.uniform(0.32, 0.50)
        cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0.0, dst=img)

    if has_outlines and rng.random() < 0.55:
        fcol = rng.choice([(45, 50, 210), (185, 65, 170), (200, 95, 40), (60, 160, 60)])
        ft = rng.choice([3, 4])
        edge = rng.choice(["left", "right", "top", "bottom"])
        if edge in ("left", "right"):
            pref_x = rng.randint(14, 42) if edge == "left" else (W - rng.randint(14, 42))
            fx = _find_clear_coord(pref_x, 8, W - 8, True, 0.0, float(H - 1), wires, [], float(ft), margin=10.0, check_boxes=False)
            if fx is not None:
                cv2.line(img, (fx, 0), (fx, H - 1), fcol, ft, cv2.LINE_AA)
                if outline_mask is not None:
                    cv2.line(outline_mask, (fx, 0), (fx, H - 1), 255, ft, cv2.LINE_8)
        else:
            pref_y = rng.randint(14, 38) if edge == "top" else (H - rng.randint(14, 38))
            fy = _find_clear_coord(pref_y, 8, H - 8, False, 0.0, float(W - 1), wires, [], float(ft), margin=10.0, check_boxes=False)
            if fy is not None:
                cv2.line(img, (0, fy), (W - 1, fy), fcol, ft, cv2.LINE_AA)
                if outline_mask is not None:
                    cv2.line(outline_mask, (0, fy), (W - 1, fy), 255, ft, cv2.LINE_8)

    if rng.random() < 0.25:
        for _ in range(8):
            xx, yy = rng.randint(120, max(121, W - 260)), rng.randint(120, max(121, H - 240))
            xw, xh = rng.randint(100, 170), rng.randint(90, 150)
            if _scene_box_can_place(xx, yy, xx + xw, yy + xh, W, H, occupied_boxes, wires, pad=6.0):
                wires.append(WireSeg(float(xx), float(yy), float(xx + xw), float(yy + xh), int(base_stroke), ink))
                wires.append(WireSeg(float(xx + xw), float(yy), float(xx), float(yy + xh), int(base_stroke), ink))
                extra_crossings.append((xx + 0.5 * xw, yy + 0.5 * xh, base_stroke))
                occupied_boxes.append((float(xx), float(yy), float(xx + xw), float(yy + xh)))
                break
    return extra_crossings


def _place_scene_text_labels(
    img: np.ndarray,
    symbols: Sequence[PlacedSymbol],
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    archetype: str,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> None:
    """Stamp component RefDes/values, bold voltage callouts, and hyphenated vintage labels."""
    H, W = img.shape[:2]
    text_boxes: List[Tuple[float, float, float, float]] = list(occupied_boxes)
    for idx, sym in enumerate(symbols):
        if rng.random() >= 0.90 or sym.comp_type == "gnd" or sym.label_hint == "xfmr_secondary":
            continue
        ref, val = random_component_label("transformer" if sym.label_hint == "xfmr_primary" else sym.comp_type, idx, archetype, rng)
        if not ref and not val:
            continue
        if sym.comp_type == "ic":
            for (px, py) in sym.pins[:2]:
                if rng.random() < 0.55:
                    draw_text_pil_or_cv(img, rng.choice(["5.6V", "5.4V", "12.8V", "4.2V", "11.4V", "0V"]), int(px + 18), int(py - 8), size=14, bold=True, ink=ink, rng=rng, center=True)
            continue
        cx, cy = 0.5 * (sym.x1 + sym.x2), 0.5 * (sym.y1 + sym.y2)
        if sym.label_hint == "varcap":
            draw_text_pil_or_cv(img, f"{rng.choice(['VC', 'TC'])}{rng.randint(1, 6)}", int(cx), max(14, int(sym.y1 - 14)), size=rng.randint(16, 20), bold=False, vertical=False, ink=ink, rng=rng, center=True)
            continue
        if sym.comp_type == "crystal":
            fsize_c = rng.randint(14, 19)
            if val and rng.random() < 0.65:
                y_l1 = max(14, int(sym.y1 - 28)) if sym.y1 > 44 else min(H - 28, int(sym.y2 + 12))
                draw_text_pil_or_cv(img, ref, int(cx), y_l1, size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, int(cx), y_l1 + fsize_c + 2, size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
            else:
                draw_text_pil_or_cv(img, ref, int(cx), max(14, int(sym.y1 - 14)), size=fsize_c, bold=False, ink=ink, rng=rng, center=True)
            continue

        is_vert_sym = sym.orient == "V" and sym.comp_type in ("res", "cap", "polcap", "ind", "diode", "zener")
        vert_text = is_vert_sym and (rng.random() < (0.72 if archetype == "pioneer" else 0.25))
        fsize = rng.randint(14, 19) if archetype == "pioneer" else rng.randint(12, 16)
        if sym.comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
            dy_off = (sym.y2 - cy) + 14 if rng.random() < 0.65 else -(cy - sym.y1) - 18
            draw_text_pil_or_cv(img, ref, int(cx), int(cy + dy_off), size=fsize, bold=False, ink=ink, rng=rng, center=True)
            if val and rng.random() < 0.72:
                draw_text_pil_or_cv(img, val, int(cx), int(cy + dy_off + (18 if dy_off > 0 else -18)), size=fsize + 3, bold=True, ink=ink, rng=rng, center=True)
            continue
        if vert_text:
            lx_l, lx_r = max(14, int(sym.x1 - 12)), min(W - 14, int(sym.x2 + 12))
            if rng.random() < 0.55 and val:
                draw_text_pil_or_cv(img, ref, lx_l, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, lx_r, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
            else:
                draw_text_pil_or_cv(img, f"{ref} {val}".strip(), lx_l if rng.random() < 0.5 else lx_r, int(cy), size=fsize, bold=False, vertical=True, ink=ink, rng=rng, center=True)
        else:
            ly_t, ly_b = max(14, int(sym.y1 - 12)), min(H - 14, int(sym.y2 + 12))
            if val and rng.random() < 0.55:
                draw_text_pil_or_cv(img, ref, int(cx), ly_t, size=fsize, bold=False, ink=ink, rng=rng, center=True)
                draw_text_pil_or_cv(img, val, int(cx), ly_b, size=fsize, bold=False, ink=ink, rng=rng, center=True)
            else:
                draw_text_pil_or_cv(img, f"{ref} {val}".strip(), int(cx), ly_t if rng.random() < 0.5 else ly_b, size=fsize, bold=False, ink=ink, rng=rng, center=True)

    if archetype in ("pioneer", "mixed_dense", "yamaha"):
        for _ in range(rng.randint(4, 8) if archetype == "yamaha" else rng.randint(2, 4)):
            vx, vy = rng.randint(55, W - 55), rng.randint(45, H - 45)
            if not any(_boxes_overlap((vx - 26, vy - 12, vx + 26, vy + 12), b, pad=2) for b in text_boxes):
                if archetype == "yamaha":
                    vtxt = rng.choice(["0.1", "9.6", "10.7", "10.3", "38.7", "-38.5", "-2.9", "41.2", "3.0", "0", "0.6", "-0.5", "2.8", "13.2"])
                    v_ink = (40, 45, 215) if rng.random() < 0.85 else ink
                else:
                    vtxt = rng.choice(["12V", "1V", "11.4V", "-19.2V", "8.4V", "-18.5V", "5.6V", "-32V", "-48V", "14V", "21V", "2V"])
                    v_ink = ink
                draw_text_pil_or_cv(img, vtxt, vx, vy, size=rng.randint(15, 20), bold=True, ink=v_ink, rng=rng, center=True)
                if archetype != "yamaha" and rng.random() < 0.40:
                    cv2.line(img, (vx, vy + 4), (vx + rng.choice([-24, 24]), vy + rng.choice([-10, 10])), ink, 2, cv2.LINE_AA)
                text_boxes.append((vx - 26, vy - 12, vx + 26, vy + 12))

    for _ in range(rng.randint(2, 3)):
        hx, hy = rng.randint(55, max(56, W - 55)), rng.randint(40, max(41, H - 40))
        if not any(_boxes_overlap((hx - 34, hy - 12, hx + 34, hy + 12), b, pad=2) for b in text_boxes):
            draw_text_pil_or_cv(img, rng.choice(_HYPHENATED_VINTAGE_LABELS), hx, hy, size=rng.randint(13, 17), bold=(rng.random() < 0.35), ink=ink, rng=rng, center=True)
            text_boxes.append((hx - 34, hy - 12, hx + 34, hy + 12))


def generate_scene(
    seed: int,
    archetype: Optional[str] = None,
    *,
    return_wire_masks: bool = False,
):
    """Generate one complete synthetic schematic tile + exact YOLO-pose annotations
    (and optionally aligned 6-channel wire-field masks + `comp_body_mask`).
    """
    rng = random.Random(seed)
    if archetype is None:
        archetype = rng.choices(["pioneer", "classic_gif", "mixed_dense"], weights=[0.55, 0.25, 0.20])[0]

    img, ink, base_stroke, bus_stroke, has_outlines, outline_mask, xs, ys = _setup_scene_canvas_and_grid(
        archetype, return_wire_masks, rng,
    )
    H, W = img.shape[:2]
    n_cols, n_rows = len(xs), len(ys)
    hollow_post_discs: List[Tuple[float, float, float]] = []
    wires: List[WireSeg] = []
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []

    has_top_bus = rng.random() < 0.78
    has_bot_bus = rng.random() < 0.88
    has_left_bus = (archetype != "classic_gif") and rng.random() < 0.45
    top_thick = bus_stroke if (has_top_bus and rng.random() < 0.48) else base_stroke
    bot_thick = bus_stroke if has_bot_bus else base_stroke
    if has_top_bus:
        tx0, tx1 = (0.0 if rng.random() < 0.35 else xs[0]), (float(W) if rng.random() < 0.35 else xs[-1])
        wires.append(WireSeg(float(tx0), float(ys[0]), float(tx1), float(ys[0]), int(top_thick), ink))
    if has_bot_bus:
        bx0, bx1 = (0.0 if rng.random() < 0.40 else xs[0]), (float(W) if rng.random() < 0.40 else xs[-1])
        wires.append(WireSeg(float(bx0), float(ys[-1]), float(bx1), float(ys[-1]), int(bot_thick), ink))
    if has_left_bus:
        ly0, ly1 = (0.0 if rng.random() < 0.35 else ys[0]), (float(H) if rng.random() < 0.35 else ys[-1])
        wires.append(WireSeg(float(xs[0]), float(ly0), float(xs[0]), float(ly1), int(bus_stroke), ink))

    used_h_edges = {(i, 0) for i in range(n_cols - 1) if has_top_bus} | {(i, n_rows - 1) for i in range(n_cols - 1) if has_bot_bus}
    used_v_edges = {(0, j) for j in range(n_rows - 1) if has_left_bus}

    _place_scene_anchors(img, xs, ys, archetype, base_stroke, ink, has_outlines, outline_mask, wires, symbols, occupied_boxes, rng)

    twopin_pool = ["res", "cap", "polcap", "ind", "diode", "zener", "voltage", "crystal"]
    twopin_weights_map = {
        "yamaha": [0.29, 0.20, 0.15, 0.08, 0.08, 0.15, 0.02, 0.03],
        "pioneer": [0.32, 0.23, 0.15, 0.09, 0.08, 0.07, 0.03, 0.03],
        "classic_gif": [0.23, 0.16, 0.10, 0.29, 0.08, 0.06, 0.05, 0.03],
    }
    twopin_weights = twopin_weights_map.get(archetype, [0.20, 0.17, 0.14, 0.13, 0.12, 0.12, 0.08, 0.04])
    h_edges = [(i, j) for i in range(n_cols - 1) for j in range(n_rows) if (i, j) not in used_h_edges]
    v_edges = [(i, j) for i in range(n_cols) for j in range(n_rows - 1) if (i, j) not in used_v_edges]
    rng.shuffle(h_edges)
    rng.shuffle(v_edges)
    for (i, j) in h_edges[: int(len(h_edges) * rng.uniform(0.58, 0.82))]:
        _place_scene_twopin_edge(xs[i], ys[j], xs[i + 1], ys[j], "H", img, xs, ys, archetype, twopin_pool, twopin_weights, base_stroke, ink, wires, symbols, occupied_boxes, rng)
    for (i, j) in v_edges[: int(len(v_edges) * rng.uniform(0.62, 0.86))]:
        _place_scene_twopin_edge(xs[i], ys[j], xs[i], ys[j + 1], "V", img, xs, ys, archetype, twopin_pool, twopin_weights, base_stroke, ink, wires, symbols, occupied_boxes, rng)

    bt_protected_boxes = _place_scene_gnds_antennas_and_buses(
        img, xs, ys, archetype, has_bot_bus, base_stroke, bus_stroke, ink, wires, symbols, occupied_boxes, rng,
    )
    extra_crossings = (
        _draw_yamaha_signal_overlays(img, wires, occupied_boxes, has_outlines, outline_mask, base_stroke, ink, rng)
        if archetype == "yamaha"
        else []
    )
    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    exclusion_discs = resolve_synth_hook("draw_pcb_border_and_distractors", draw_pcb_border_and_distractors)(
        img, wires, occupied_boxes, archetype, ink, rng,
        outline_mask=outline_mask, allow_outlines=has_outlines, hollow_post_discs=hollow_post_discs,
        base_stroke=base_stroke, symbols=symbols, protected_boxes=bt_protected_boxes,
    )
    if has_outlines:
        scene_gnd_guards = [(s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0) for s in symbols if s.comp_type == "gnd"] + bt_protected_boxes
        shield_cands = [s for s in symbols if s.comp_type == "crystal"]
        if shield_cands and rng.random() < 0.55:
            csym = rng.choice(shield_cands)
            draw_rf_shield_box_around_box(
                img, (csym.x1, csym.y1, csym.x2, csym.y2), wires, ink, rng,
                pad=rng.uniform(10.0, 16.0), kind=rng.choice(["dashed", "dotted"]),
                open_box=(rng.random() < 0.25), outline_mask=outline_mask, strict_guard_boxes=scene_gnd_guards,
            )

    jc_anns = resolve_intersections(
        img, wires, symbols, exclusion_discs, archetype, ink, rng,
        forced_crossing_prob=0.72 if archetype == "mixed_dense" else 0.68,
        preset_crossings=extra_crossings or None,
    )
    _place_scene_text_labels(img, symbols, occupied_boxes, archetype, ink, rng)
    anns = _symbols_to_pose_annotations(symbols, jc_anns)

    if return_wire_masks:
        wire_masks = build_wire_field_masks(
            H, W, wires, symbols, jc_anns, base_stroke,
            non_wire_outline=outline_mask, hollow_post_discs=hollow_post_discs,
        )
        img, anns, wire_masks = apply_scan_augmentations(img, anns, archetype, rng, wire_masks=wire_masks)
        return img, anns, wire_masks
    img, anns = apply_scan_augmentations(img, anns, archetype, rng)
    return img, anns


# ---------------------------------------------------------------------------
# Dedicated Coil & Multi-Winding Transformer Specialist Tile Generator (Wave 2)
# ---------------------------------------------------------------------------

def _place_coil_specialist_components(
    img: np.ndarray,
    archetype: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    has_outlines: bool,
    outline_mask: Optional[np.ndarray],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    rng: random.Random,
) -> bool:
    """Place transformers, 4-rotation standalone coils, and contrast components for coil-specialist tiles."""
    H, W = img.shape[:2]

    def _can_place(x1: float, y1: float, x2: float, y2: float, pad: float = 14.0) -> bool:
        if x1 < 30 or y1 < 30 or x2 > W - 30 or y2 > H - 40:
            return False
        return not any(_boxes_overlap((x1, y1, x2, y2), b, pad=pad) for b in occupied_boxes)

    n_xfmrs = rng.choices([1, 2], weights=[0.30, 0.70])[0]
    quad_pairs = [
        [(W * rng.uniform(0.24, 0.30), H * rng.uniform(0.27, 0.36)), (W * rng.uniform(0.70, 0.77), H * rng.uniform(0.60, 0.70))],
        [(W * rng.uniform(0.24, 0.30), H * rng.uniform(0.60, 0.70)), (W * rng.uniform(0.70, 0.77), H * rng.uniform(0.27, 0.36))],
    ]
    xfmr_centers = rng.choice(quad_pairs)
    rng.shuffle(xfmr_centers)
    placed_xfmrs, drew_xfmr_shield = 0, False
    for (xcx, xcy) in xfmr_centers:
        if placed_xfmrs >= n_xfmrs:
            break
        if not _can_place(xcx - 110, xcy - 100, xcx + 110, xcy + 100, pad=18.0):
            continue
        x_orient = "V" if placed_xfmrs == 0 else "H"
        if rng.random() < 0.5:
            x_orient = "H" if x_orient == "V" else "V"
        want_shield = (True if (placed_xfmrs == 0 and rng.random() < 0.78) else (rng.random() < 0.45)) if has_outlines else False
        x_syms, x_wires, asm_box = render_transformer_assembly(
            img, xcx, xcy, x_orient, archetype, base_stroke, ink, rng,
            shield_box=want_shield, outline_mask=outline_mask,
        )
        if want_shield:
            drew_xfmr_shield = True
        symbols.extend(x_syms)
        wires.extend(x_wires)
        occupied_boxes.append(asm_box)
        for s_ in x_syms:
            occupied_boxes.append((s_.x1, s_.y1, s_.x2, s_.y2))
        placed_xfmrs += 1

    candidate_spots = [
        (float(gx) + rng.uniform(-14.0, 14.0), float(gy) + rng.uniform(-12.0, 12.0))
        for gx in np.linspace(115.0, W - 115.0, 5)
        for gy in np.linspace(115.0, H - 120.0, 4)
    ]
    rng.shuffle(candidate_spots)

    rots_cycle = [0, 90, 180, 270]
    rng.shuffle(rots_cycle)
    styles_cycle = ["semicircular", "tight_scalloped", "cursive", "elongated_if"]
    rng.shuffle(styles_cycle)
    target_standalone, placed_standalone = rng.randint(4, 5), 0
    for (scx, scy) in candidate_spots:
        if placed_standalone >= target_standalone:
            break
        rot_d = rots_cycle[placed_standalone % 4]
        fw, fh = (42.0, 62.0) if rot_d in (0, 180) else (62.0, 42.0)
        if not _can_place(scx - fw, scy - fh, scx + fw, scy + fh, pad=18.0):
            continue
        sym = render_ind(
            img, scx, scy, "V" if rot_d in (0, 180) else "H", archetype, base_stroke, ink, rng,
            rot_deg=rot_d, coil_style=styles_cycle[placed_standalone % 4],
            lead_style=rng.choices(["axial", "side_exit"], weights=[0.74, 0.26])[0], max_span=96.0,
        )
        symbols.append(sym)
        occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
        placed_standalone += 1

    contrast_pool = ["res", "cap", "diode", "zener", "npn", "pnp", "njf"]
    target_contrast, placed_contrast = rng.randint(3, 5), 0
    for (ccx, ccy) in candidate_spots:
        if placed_contrast >= target_contrast:
            break
        ctype = rng.choice(contrast_pool)
        fw, fh = (46.0, 46.0) if ctype in ("npn", "pnp", "njf") else (38.0, 32.0)
        if not _can_place(ccx - fw, ccy - fh, ccx + fw, ccy + fh, pad=18.0):
            continue
        orient_c = rng.choice(["H", "V"])
        if ctype == "res":
            sym = render_res(img, ccx, ccy, orient_c, archetype, base_stroke, ink, rng)
        elif ctype == "cap":
            sym = render_cap(img, ccx, ccy, orient_c, archetype, base_stroke, ink, rng)
        elif ctype == "diode":
            sym = render_diode_or_zener(img, ccx, ccy, orient_c, False, archetype, base_stroke, ink, rng)
        elif ctype == "zener":
            sym = render_diode_or_zener(img, ccx, ccy, orient_c, True, archetype, base_stroke, ink, rng)
        elif ctype == "npn":
            sym = render_bjt(img, ccx, ccy, False, archetype, base_stroke, ink, rng)
        elif ctype == "pnp":
            sym = render_bjt(img, ccx, ccy, True, archetype, base_stroke, ink, rng)
        else:
            sym = render_jfet(img, ccx, ccy, False, archetype, base_stroke, ink, rng)
        symbols.append(sym)
        occupied_boxes.append((sym.x1, sym.y1, sym.x2, sym.y2))
        placed_contrast += 1
    return drew_xfmr_shield


def _draw_coil_specialist_outlines_and_labels(
    img: np.ndarray,
    wires: List[WireSeg],
    symbols: Sequence[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    coil_guard_boxes: Sequence[Tuple[float, float, float, float]],
    archetype: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    has_outlines: bool,
    drew_xfmr_shield: bool,
    outline_mask: Optional[np.ndarray],
    rng: random.Random,
) -> None:
    """Draw coil-safe non-wire outlines and RF/IF component + hyphenated vintage labels."""
    H, W = img.shape[:2]
    if has_outlines:
        drew_extra_outline = drew_xfmr_shield
        standalone_inds = [s for s in symbols if s.comp_type == "ind" and s.label_hint not in ("xfmr_primary", "xfmr_secondary")]
        if standalone_inds and (not drew_extra_outline or rng.random() < 0.38):
            target_ind = rng.choice(standalone_inds)
            if draw_rf_shield_box_around_box(
                img, (target_ind.x1, target_ind.y1, target_ind.x2, target_ind.y2), wires, ink, rng,
                pad=rng.uniform(10.0, 15.0), kind=rng.choice(["dashed", "dotted"]),
                open_box=(rng.random() < 0.30), outline_mask=outline_mask, strict_guard_boxes=coil_guard_boxes,
            ) is not None:
                drew_extra_outline = True
        if rng.random() < 0.28:
            coil_block = list(occupied_boxes) + list(coil_guard_boxes)
            if rng.random() < 0.72:
                if draw_dashdot_board_divider(
                    img, wires, occupied_boxes, ink, rng, base_stroke=base_stroke,
                    with_terminal_posts=False, ensure_perp_crossings=1, outline_mask=outline_mask,
                    strict_guard_boxes=coil_guard_boxes,
                ) is not None:
                    drew_extra_outline = True
            else:
                hbar_t = rng.randint(8, 10)
                by = _find_clear_coord(rng.choice([22, H - 22]), 10, H - 10, False, 0.0, float(W - 1), wires, coil_block, float(hbar_t), margin=10.0, check_boxes=True)
                if by is not None:
                    draw_heavy_divider_bar(img, 0, by, W - 1, by, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                    drew_extra_outline = True
        if not drew_extra_outline:
            cx_fb = _find_clear_coord(W // 2, 24, W - 24, True, 0.0, float(H - 1), wires, coil_guard_boxes, 3.0, margin=8.0, check_boxes=True)
            if cx_fb is not None:
                draw_dashdot_line(img, cx_fb, 0, cx_fb, H - 1, 3, ink, outline_mask=outline_mask)
            else:
                cy_fb = _find_clear_coord(24, 12, H - 12, False, 0.0, float(W - 1), wires, coil_guard_boxes, 3.0, margin=8.0, check_boxes=True)
                if cy_fb is not None:
                    draw_dashdot_line(img, 0, cy_fb, W - 1, cy_fb, 3, ink, outline_mask=outline_mask)
        if rng.random() < 0.28:
            vx, vy = rng.randint(60, max(61, W - 60)), rng.randint(40, max(41, H - 40))
            if not any(_boxes_overlap((vx - 36, vy - 18, vx + 36, vy + 18), b, pad=4.0) for b in list(occupied_boxes) + list(coil_guard_boxes)):
                draw_callout_box(img, vx, vy, rng.choice(["10.7MHz", "455KHz", "IF CAN", "3V", "0.7V"]), ink, rng, thickness=2, outline_mask=outline_mask)

    placed_text_boxes: List[Tuple[float, float, float, float]] = list(occupied_boxes)
    for idx, sym in enumerate(symbols):
        if sym.comp_type == "gnd" or sym.label_hint == "xfmr_secondary":
            continue
        ref, val = random_component_label("transformer" if sym.label_hint == "xfmr_primary" else sym.comp_type, idx, archetype, rng)
        txt = f"{ref} {val}".strip() if (val and rng.random() < 0.60) else ref
        if not txt:
            continue
        cx_l, cy_l = 0.5 * (sym.x1 + sym.x2), 0.5 * (sym.y1 + sym.y2)
        tw_est = max(24.0, len(txt) * 8.0)
        for lx_c, ly_c in ((cx_l, sym.y1 - 15.0), (cx_l, sym.y2 + 16.0), (sym.x2 + tw_est * 0.5 + 8.0, cy_l), (sym.x1 - tw_est * 0.5 - 8.0, cy_l)):
            tb = (lx_c - tw_est * 0.5, ly_c - 9.0, lx_c + tw_est * 0.5, ly_c + 9.0)
            if tb[0] < 10 or tb[1] < 10 or tb[2] > W - 10 or tb[3] > H - 10:
                continue
            if not any(_boxes_overlap(tb, ob, pad=2.0) for ob in placed_text_boxes):
                draw_text_pil_or_cv(img, txt, int(round(lx_c)), int(round(ly_c)), size=rng.randint(13, 17), bold=False, ink=ink, rng=rng, center=True)
                placed_text_boxes.append(tb)
                break

    for _ in range(rng.randint(1, 2)):
        hx, hy = rng.randint(55, max(56, W - 55)), rng.randint(40, max(41, H - 40))
        tb_h = (hx - 32.0, hy - 11.0, hx + 32.0, hy + 11.0)
        if not any(_boxes_overlap(tb_h, ob, pad=2.0) for ob in placed_text_boxes):
            draw_text_pil_or_cv(img, rng.choice(_HYPHENATED_VINTAGE_LABELS), hx, hy, size=14, bold=False, ink=ink, rng=rng, center=True)
            placed_text_boxes.append(tb_h)


def generate_coil_specialist_sample(
    seed: int,
    archetype: Optional[str] = None,
    *,
    apply_augmentations: bool = True,
    return_wire_masks: bool = False,
):
    """Generate a clean, zero-poisoning, coil-dense synthetic schematic tile for Wave 2
    `training/datagen/build_symbol_pose.py` and `--coil-specialist` CLI training.
    """
    rng = random.Random(seed)
    if archetype is None:
        archetype = rng.choices(["pioneer", "yamaha", "classic_gif", "mixed_dense"], weights=[0.42, 0.22, 0.16, 0.20])[0]

    W, H = rng.choice([832, 896, 960]), rng.choice([768, 832, 896])
    base_stroke = rng.choices([2, 3], weights=[0.65, 0.35])[0] if archetype != "classic_gif" else rng.choices([1, 2], weights=[0.35, 0.65])[0]
    bus_stroke = max(base_stroke + 1, rng.choice([3, 4, 5]))
    bg_val, ink_val = rng.randint(246, 255), rng.randint(0, 18)
    has_outlines = rng.random() < 0.54
    outline_mask: Optional[np.ndarray] = np.zeros((H, W), dtype=np.uint8) if return_wire_masks else None

    if archetype == "yamaha" and rng.random() < 0.65:
        img = np.full((H, W, 3), (bg_val - rng.randint(5, 12), bg_val - rng.randint(1, 4), bg_val), dtype=np.uint8)
    elif rng.random() < 0.25:
        img = np.full((H, W, 3), (bg_val - 5, bg_val - 2, bg_val), dtype=np.uint8)
    else:
        img = np.full((H, W, 3), bg_val, dtype=np.uint8)
    ink = (ink_val, ink_val, ink_val)

    if (archetype == "pioneer" and rng.random() < 0.72) or (archetype == "mixed_dense" and rng.random() < 0.45):
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    n_cols, n_rows = 6, 5
    xs = sorted([68.0 + (W - 136.0) * i / (n_cols - 1) + rng.uniform(-8.0, 8.0) for i in range(n_cols)])
    ys = sorted([64.0 + (H - 136.0) * j / (n_rows - 1) + rng.uniform(-8.0, 8.0) for j in range(n_rows)])

    wires: List[WireSeg] = [
        WireSeg(float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[0]), int(bus_stroke if rng.random() < 0.55 else base_stroke), ink),
        WireSeg(float(xs[0]), float(ys[-1]), float(xs[-1]), float(ys[-1]), int(bus_stroke), ink),
    ]
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []

    drew_xfmr_shield = _place_coil_specialist_components(
        img, archetype, base_stroke, ink, has_outlines, outline_mask, wires, symbols, occupied_boxes, rng,
    )

    placed_gnd_row = place_aligned_gnd_row(
        img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng,
        y_rail=ys[-1], x_lo=xs[0] + 20.0, x_hi=xs[-1] - 20.0, count=rng.randint(3, 4),
    )
    if len(placed_gnd_row) < 2:
        for ci in rng.sample(range(n_cols), k=min(2, n_cols)):
            gx, gy = xs[ci] + rng.uniform(-12.0, 12.0), ys[-1] + rng.uniform(22.0, 30.0)
            if gx - 22.0 >= 30 and gy - 16.0 >= 30 and gx + 22.0 <= W - 30 and gy + 20.0 <= H - 40 and not any(_boxes_overlap((gx - 22.0, gy - 16.0, gx + 22.0, gy + 20.0), b, pad=8.0) for b in occupied_boxes):
                gsym = render_gnd(img, gx, gy, archetype, base_stroke, ink, rng)
                symbols.append(gsym)
                occupied_boxes.append((gsym.x1, gsym.y1, gsym.x2, gsym.y2))
                wires.append(WireSeg(float(gsym.pins[0][0]), float(ys[-1]), float(gsym.pins[0][0]), float(gsym.pins[0][1]), int(base_stroke), ink))

    coil_guard_boxes = [(s.x1 - 6.0, s.y1 - 6.0, s.x2 + 6.0, s.y2 + 6.0) for s in symbols if s.comp_type == "gnd"]
    if rng.random() < 0.65:
        bt_c = place_near_border_transistor(img, wires, symbols, occupied_boxes, archetype, base_stroke, ink, rng)
        if bt_c is not None:
            for (wx1, wy1, wx2, wy2) in bt_c["ce_wires"]:
                coil_guard_boxes.append((min(wx1, wx2) - 6.0, min(wy1, wy2) - 6.0, max(wx1, wx2) + 6.0, max(wy1, wy2) + 6.0))

    for ci in rng.sample(range(n_cols), k=min(3, n_cols)):
        vx = xs[ci]
        if not any(_segment_hits_box(vx, ys[0], vx, ys[-1], b, margin=5.0) for b in occupied_boxes):
            wires.append(WireSeg(float(vx), float(ys[0]), float(vx), float(ys[-1]), int(base_stroke), ink))
    for ri in range(1, n_rows - 1):
        hy = ys[ri]
        if not any(_segment_hits_box(xs[0], hy, xs[-1], hy, b, margin=5.0) for b in occupied_boxes):
            wires.append(WireSeg(float(xs[0]), float(hy), float(xs[-1]), float(hy), int(base_stroke), ink))

    for sym in symbols:
        for (px, py), (dx, dy) in zip(sym.pins, sym.pin_dirs):
            _route_pin_to_grid_track(px, py, dx, dy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng, border_margin=6.0, clamp_margin=22.0, fallback_range=(24.0, 56.0), box_backoff=10.0, h_turn_prob=0.70)
        for (px, py, (dx, dy)) in sym.extra_pins:
            _route_pin_to_grid_track(px, py, dx, dy, xs, ys, W, H, occupied_boxes, wires, base_stroke, ink, rng, border_margin=6.0, clamp_margin=22.0, fallback_range=(24.0, 56.0), box_backoff=10.0, h_turn_prob=0.70)

    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    jc_anns = resolve_intersections(img, wires, symbols, [], archetype, ink, rng, forced_crossing_prob=0.65)
    _draw_coil_specialist_outlines_and_labels(
        img, wires, symbols, occupied_boxes, coil_guard_boxes, archetype, base_stroke, ink,
        has_outlines, drew_xfmr_shield, outline_mask, rng,
    )
    anns = _symbols_to_pose_annotations(symbols, jc_anns)

    if return_wire_masks:
        wire_masks = build_wire_field_masks(H, W, wires, symbols, jc_anns, base_stroke, non_wire_outline=outline_mask)
        if apply_augmentations:
            img, anns, wire_masks = apply_scan_augmentations(img, anns, archetype, rng, wire_masks=wire_masks)
        return img, anns, wire_masks
    if apply_augmentations:
        img, anns = apply_scan_augmentations(img, anns, archetype, rng)
    return img, anns


def _setup_wire_specialist_canvas(
    stroke_w: Optional[int],
    include_outlines: Optional[bool],
    rng: random.Random,
):
    """Sample stroke width, canvas size, domain tint, border BJT strip, and 4 shuffled quadrants."""
    base_stroke = rng.choices([1, 2, 3, 4, 5], weights=[0.18, 0.28, 0.24, 0.16, 0.14])[0] if stroke_w is None else max(1, min(5, int(stroke_w)))
    bus_stroke = min(6, base_stroke + rng.choice([0, 1, 1, 2]))
    if base_stroke <= 2:
        W, H = rng.choice([832, 896, 960]), rng.choice([704, 768, 832])
    elif base_stroke == 3:
        W, H = rng.choice([896, 960, 1024]), rng.choice([768, 832, 896])
    else:
        W, H = rng.choice([960, 1024, 1088]), rng.choice([832, 896, 960])

    has_outlines = (rng.random() < 0.55) if include_outlines is None else bool(include_outlines)
    domain = rng.choices(["web_gif", "pioneer_cream", "toshiba_cool", "xerox_lowcontrast"], weights=[0.22, 0.34, 0.24, 0.20])[0]
    if domain == "web_gif":
        bg_bgr, ink_v, style = (255, 255, 255), rng.randint(0, 12), "classic_gif"
    elif domain == "pioneer_cream":
        b0 = rng.randint(245, 254)
        bg_bgr, ink_v, style = (b0 - rng.randint(6, 14), b0 - rng.randint(1, 5), b0), rng.randint(8, 28), "pioneer"
    elif domain == "toshiba_cool":
        b0 = rng.randint(242, 252)
        bg_bgr, ink_v, style = (b0, b0 - rng.randint(1, 5), b0 - rng.randint(4, 10)), rng.randint(12, 34), "yamaha"
    else:
        b0 = rng.randint(228, 242)
        bg_bgr, ink_v, style = (b0 - rng.randint(0, 4), b0, b0 + rng.randint(0, 4)), rng.randint(36, 72), "mixed_dense"

    img = np.full((H, W, 3), bg_bgr, dtype=np.uint8)
    ink = (ink_v, ink_v, ink_v)
    outline_mask = np.zeros((H, W), dtype=np.uint8)
    if rng.random() < 0.52:
        draw_halftone_stipple_bands(img, rng, outline_mask=outline_mask, allow_border_lines=False)

    bt_edge = rng.choice(["left", "right", "top", "bottom"])
    if bt_edge == "left":
        x_left, x_right = float(rng.randint(106, 114)), float(W - rng.randint(68, 76))
        y_top, y_bot = float(rng.randint(30, 38)), float(H - rng.randint(32, 40))
        bt_center, div_orient, div_range, div_pref = (50.0, H * rng.uniform(0.32, 0.68)), "V", (int(x_right + 16), W - 18), int(x_right + 34)
    elif bt_edge == "right":
        x_left, x_right = float(rng.randint(68, 76)), float(W - rng.randint(106, 114))
        y_top, y_bot = float(rng.randint(30, 38)), float(H - rng.randint(32, 40))
        bt_center, div_orient, div_range, div_pref = (W - 50.0, H * rng.uniform(0.32, 0.68)), "V", (18, int(x_left - 16)), int(x_left - 34)
    elif bt_edge == "top":
        x_left, x_right = float(rng.randint(30, 38)), float(W - rng.randint(30, 38))
        y_top, y_bot = float(rng.randint(98, 106)), float(H - rng.randint(68, 76))
        bt_center, div_orient, div_range, div_pref = (W * rng.uniform(0.32, 0.68), 46.0), "H", (int(y_bot + 16), H - 18), int(y_bot + 34)
    else:
        x_left, x_right = float(rng.randint(30, 38)), float(W - rng.randint(30, 38))
        y_top, y_bot = float(rng.randint(68, 76)), float(H - rng.randint(98, 106))
        bt_center, div_orient, div_range, div_pref = (W * rng.uniform(0.32, 0.68), H - 46.0), "H", (18, int(y_top - 16)), int(y_top - 34)

    mid_x = float(int(round(0.5 * (x_left + x_right) + rng.uniform(-10.0, 10.0))))
    mid_y = float(int(round(0.5 * (y_top + y_bot) + rng.uniform(-10.0, 10.0))))
    return {
        "img": img, "ink": ink, "bg_bgr": bg_bgr, "style": style, "domain": domain,
        "base_stroke": base_stroke, "bus_stroke": bus_stroke, "has_outlines": has_outlines,
        "outline_mask": outline_mask, "bt_edge": bt_edge, "bt_center": bt_center,
        "div_orient": div_orient, "div_range": div_range, "div_pref": div_pref,
        "bounds": (x_left, x_right, y_top, y_bot, mid_x, mid_y),
    }


def _build_wire_zone_bus_and_grid(
    q_bus: Tuple[float, float, float, float],
    bounds: Tuple[float, float, float, float, float, float],
    bt_edge: str,
    bt_center: Tuple[float, float],
    H: int,
    base_stroke: int,
    disc_r: int,
    ink: Tuple[int, int, int],
    wires: List[WireSeg],
    preset_junctions: List[Tuple[float, float, int, bool]],
    preset_crossings: List[Tuple[float, float, int]],
    l_corners: List[Tuple[float, float]],
    rng: random.Random,
) -> Tuple[int, int]:
    """Build Zone A: dense parallel bus crossing matrix + spaced mixed junc/crossing grid + rail T-stubs."""
    def _w(x1: float, y1: float, x2: float, y2: float) -> None:
        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(base_stroke), ink))

    x_left, x_right, y_top, y_bot, mid_x, _ = bounds
    zx0, zy0, zx1, zy1 = q_bus
    zw, zh = zx1 - zx0, zy1 - zy0
    split_x = zx0 + zw * 0.49
    n_h_bus, n_v_bus = rng.randint(3, 5), rng.randint(3, 5)
    p_lo, p_hi = (4, 7) if base_stroke == 1 else ((6, 8) if base_stroke == 2 else (base_stroke * 2 + 2, base_stroke * 2 + 4))
    bus_pitch_h, bus_pitch_v = rng.randint(p_lo, p_hi), rng.randint(p_lo, p_hi)

    bcx, bcy = zx0 + (split_x - zx0) * 0.50, zy0 + zh * 0.50
    bus_hys = [bcy - 0.5 * (n_h_bus - 1) * bus_pitch_h + i * bus_pitch_h for i in range(n_h_bus)]
    bus_vxs = [bcx - 0.5 * (n_v_bus - 1) * bus_pitch_v + j * bus_pitch_v for j in range(n_v_bus)]
    xh0, xh1, yv0, yv1 = zx0 + 10.0, split_x - max(14.0, float(disc_r) + 6.0), zy0 + 18.0, zy1 - 18.0
    for hy in bus_hys:
        _w(xh0, hy, xh1, hy)
    for vx in bus_vxs:
        _w(vx, yv0, vx, yv1)
    for hy in bus_hys:
        for vx in bus_vxs:
            preset_crossings.append((vx, hy, base_stroke))

    _w(xh0, bus_hys[0], xh0, max(zy0 + 6.0, bus_hys[0] - rng.uniform(24.0, 42.0)))
    _w(xh0, bus_hys[-1], xh0, min(zy1 - 6.0, bus_hys[-1] + rng.uniform(24.0, 42.0)))
    _w(bus_vxs[0], yv0, max(zx0 + 6.0, bus_vxs[0] - 26.0), yv0)
    _w(bus_vxs[-1], yv1, min(xh1, bus_vxs[-1] + 26.0), yv1)
    l_corners.extend([(xh0, bus_hys[0]), (xh0, bus_hys[-1]), (bus_vxs[0], yv0), (bus_vxs[-1], yv1)])

    min_sep = float(2 * disc_r + 10)
    mx_left = split_x + max(18.0, float(disc_r) + 8.0)
    avail_mx, avail_my = max(40.0, (zx1 - 16.0) - mx_left), max(60.0, zh - 56.0)
    n_mcols = 3 if avail_mx >= 2.0 * min_sep + 36.0 else 2
    n_mrows = 3 if avail_my >= 2.0 * min_sep + 40.0 else 2
    step_mx = max(min_sep, min(44.0, (avail_mx - 32.0) / max(1, n_mcols - 1)))
    step_my = max(min_sep, min(46.0, (avail_my - 36.0) / max(1, n_mrows - 1)))
    mcx, mcy = 0.5 * (mx_left + zx1 - 10.0), zy0 + zh * 0.50
    mv_xs = [mcx + (i - 0.5 * (n_mcols - 1)) * step_mx for i in range(n_mcols)]
    mh_ys = [mcy + (j - 0.5 * (n_mrows - 1)) * step_my for j in range(n_mrows)]
    mh_x0, mh_x1 = max(mx_left, mv_xs[0] - 20.0), min(zx1 - 6.0, mv_xs[-1] + 20.0)
    mv_y0, mv_y1 = max(zy0 + 16.0, mh_ys[0] - 24.0), min(zy1 - 16.0, mh_ys[-1] + 24.0)
    for hy in mh_ys:
        _w(mh_x0, hy, mh_x1, hy)
    for vx in mv_xs:
        _w(vx, mv_y0, vx, mv_y1)

    grid_nodes = [(vx, hy) for hy in mh_ys for vx in mv_xs]
    rng.shuffle(grid_nodes)
    n_junc_grid = max(2, len(grid_nodes) // 2)
    for idx_n, (nx, ny) in enumerate(grid_nodes):
        if idx_n < n_junc_grid:
            preset_junctions.append((nx, ny, base_stroke, True))
        else:
            preset_crossings.append((nx, ny, base_stroke))

    t_top_x = max(x_left + 44.0, min(mid_x - 44.0, x_left + (mid_x - x_left) * 0.28))
    t_bot_x = max(mid_x + 44.0, min(x_right - 44.0, mid_x + (x_right - mid_x) * 0.72))
    if bt_edge == "top" and abs(t_top_x - bt_center[0]) < 72.0:
        t_top_x = max(mid_x + 44.0, min(x_right - 44.0, mid_x + (x_right - mid_x) * 0.72))
    if bt_edge == "bottom" and abs(t_bot_x - bt_center[0]) < 72.0:
        t_bot_x = max(x_left + 44.0, min(mid_x - 44.0, x_left + (mid_x - x_left) * 0.28))
    _w(t_top_x, y_top, t_top_x, max(6.0, y_top - (16.0 if bt_edge == "bottom" else 22.0)))
    preset_junctions.append((t_top_x, y_top, base_stroke, True))
    _w(t_bot_x, y_bot, t_bot_x, min(float(H - 6), y_bot + (16.0 if bt_edge == "top" else 22.0)))
    preset_junctions.append((t_bot_x, y_bot, base_stroke, False))
    return bus_pitch_h, bus_pitch_v


def _build_wire_zone_bridge_and_bjt(
    img: np.ndarray,
    q_bridge: Tuple[float, float, float, float],
    q_bjt: Tuple[float, float, float, float],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    preset_junctions: List[Tuple[float, float, int, bool]],
    preset_crossings: List[Tuple[float, float, int]],
    l_corners: List[Tuple[float, float]],
    rng: random.Random,
) -> None:
    """Build Zone B (45° diamond diode bridge) and Zone C (slanted BJT diff-pair + X-crossover)."""
    def _w(x1: float, y1: float, x2: float, y2: float) -> None:
        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(base_stroke), ink))

    bx0, by0, bx1, by1 = q_bridge
    bcx_d, bcy_d = 0.5 * (bx0 + bx1) + rng.uniform(-8.0, 8.0), 0.5 * (by0 + by1) + rng.uniform(-6.0, 6.0)
    r_bridge = max(62.0, min(0.35 * (bx1 - bx0), 0.36 * (by1 - by0), rng.uniform(76.0, 92.0)))
    p_top, p_bot = (bcx_d, bcy_d - r_bridge), (bcx_d, bcy_d + r_bridge)
    p_lft, p_rgt = (bcx_d - r_bridge, bcy_d), (bcx_d + r_bridge, bcy_d)
    bridge_edges = (
        [(p_lft, p_top), (p_top, p_rgt), (p_lft, p_bot), (p_bot, p_rgt)]
        if rng.random() < 0.5
        else [(p_bot, p_lft), (p_lft, p_top), (p_bot, p_rgt), (p_rgt, p_top)]
    )
    for pa, pb in bridge_edges:
        ang_e = int(round(math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0])))) % 360
        dsym = render_diode_or_zener(img, 0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), "H", False, style, base_stroke, ink, rng, rot_deg=ang_e)
        symbols.append(dsym)
        occupied_boxes.append((dsym.x1, dsym.y1, dsym.x2, dsym.y2))
        dp0, dp1 = dsym.pins[0], dsym.pins[1]
        pin_a, pin_b = (dp0, dp1) if math.hypot(dp0[0] - pa[0], dp0[1] - pa[1]) <= math.hypot(dp1[0] - pa[0], dp1[1] - pa[1]) else (dp1, dp0)
        _w(pa[0], pa[1], pin_a[0], pin_a[1])
        _w(pin_b[0], pin_b[1], pb[0], pb[1])

    y_bt_out, y_bb_out = max(by0 + 6.0, p_top[1] - 22.0), min(by1 - 6.0, p_bot[1] + 22.0)
    x_bl_out, x_br_out = max(bx0 + 10.0, p_lft[0] - 28.0), min(bx1 - 10.0, p_rgt[0] + 28.0)
    _w(p_top[0], p_top[1], p_top[0], y_bt_out)
    _w(p_top[0], y_bt_out, min(bx1 - 10.0, p_top[0] + 55.0), y_bt_out)
    _w(p_bot[0], p_bot[1], p_bot[0], y_bb_out)
    _w(p_bot[0], y_bb_out, max(bx0 + 10.0, p_bot[0] - 55.0), y_bb_out)
    _w(p_lft[0], p_lft[1], x_bl_out, p_lft[1])
    _w(x_bl_out, p_lft[1], x_bl_out, min(by1 - 8.0, p_lft[1] + 38.0))
    _w(p_rgt[0], p_rgt[1], x_br_out, p_rgt[1])
    _w(x_br_out, p_rgt[1], x_br_out, max(by0 + 8.0, p_rgt[1] - 38.0))
    l_corners.extend([(p_top[0], y_bt_out), (p_bot[0], y_bb_out), (x_bl_out, p_lft[1]), (x_br_out, p_rgt[1])])
    for corner_pt in (p_top, p_bot, p_lft, p_rgt):
        preset_junctions.append((corner_pt[0], corner_pt[1], base_stroke, True))

    cx0, cy0, cx1, cy1 = q_bjt
    cw_z = cx1 - cx0
    ccx, ccy = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    q_dx, is_pnp_pair = min(84.0, cw_z * 0.27), rng.random() < 0.45
    bjt_style = "classic_gif" if cw_z < 340.0 else style
    q1 = render_bjt(img, ccx - q_dx, ccy, is_pnp_pair, bjt_style, base_stroke, ink, rng, rot_deg=0, flip_y=False)
    q2 = render_bjt(img, ccx + q_dx, ccy, is_pnp_pair, bjt_style, base_stroke, ink, rng, rot_deg=180, flip_y=True)
    symbols.extend([q1, q2])
    occupied_boxes.extend([(q1.x1, q1.y1, q1.x2, q1.y2), (q2.x1, q2.y1, q2.x2, q2.y2)])

    pB1, pC1, pE1 = q1.pins[0], q1.pins[1], q1.pins[2]
    pB2, pC2, pE2 = q2.pins[0], q2.pins[1], q2.pins[2]
    diag_s = min(30.0, max(18.0, (pC1[1] - cy0) * 0.52))
    c1_el = (max(cx0 + 14.0, pC1[0] - diag_s), max(cy0 + 12.0, pC1[1] - diag_s))
    c2_el = (min(cx1 - 14.0, pC2[0] + diag_s), max(cy0 + 12.0, pC2[1] - diag_s))
    _w(pC1[0], pC1[1], c1_el[0], c1_el[1])
    _w(c1_el[0], c1_el[1], max(cx0 + 8.0, c1_el[0] - 28.0), c1_el[1])
    _w(pC2[0], pC2[1], c2_el[0], c2_el[1])
    _w(c2_el[0], c2_el[1], min(cx1 - 8.0, c2_el[0] + 28.0), c2_el[1])

    e_base_y = max(pE1[1], pE2[1], q1.y2 + 4.0, q2.y2 + 4.0)
    tail_y = min(cy1 - 28.0, e_base_y + min(42.0, max(20.0, abs(ccx - pE1[0]) * 0.65)))
    _w(pE1[0], pE1[1], ccx, tail_y)
    _w(pE2[0], pE2[1], ccx, tail_y)
    _w(ccx, tail_y, ccx, cy1 - 6.0)
    preset_junctions.append((ccx, tail_y, base_stroke, True))

    bx1_out, bx2_out = max(cx0 + 8.0, pB1[0] - 28.0), min(cx1 - 8.0, pB2[0] + 28.0)
    _w(pB1[0], pB1[1], bx1_out, pB1[1])
    _w(bx1_out, pB1[1], bx1_out, min(cy1 - 10.0, pB1[1] + 38.0))
    _w(pB2[0], pB2[1], bx2_out, pB2[1])
    _w(bx2_out, pB2[1], bx2_out, min(cy1 - 10.0, pB2[1] + 38.0))
    l_corners.extend([(bx1_out, pB1[1]), (bx2_out, pB2[1])])

    gap_x0, gap_x1 = max(q1.x2 + 8.0, ccx - 30.0), min(q2.x1 - 8.0, ccx + 30.0)
    if gap_x1 - gap_x0 >= 32.0:
        half_s = 0.5 * min(gap_x1 - gap_x0, 56.0)
        _w(ccx - half_s, ccy - half_s, ccx + half_s, ccy + half_s)
        _w(ccx - half_s, ccy + half_s, ccx + half_s, ccy - half_s)
        preset_crossings.append((ccx, ccy, base_stroke))


def _build_wire_zone_passive_ladder(
    img: np.ndarray,
    q_analog: Tuple[float, float, float, float],
    style: str,
    base_stroke: int,
    ink: Tuple[int, int, int],
    wires: List[WireSeg],
    symbols: List[PlacedSymbol],
    occupied_boxes: List[Tuple[float, float, float, float]],
    preset_junctions: List[Tuple[float, float, int, bool]],
    l_corners: List[Tuple[float, float]],
    rng: random.Random,
) -> Tuple[PlacedSymbol, PlacedSymbol, float, float, List[Tuple[float, float, float, float]]]:
    """Build Zone D: analog passive ladder + aligned GND row hard negative."""
    def _w(x1: float, y1: float, x2: float, y2: float) -> None:
        if math.hypot(x2 - x1, y2 - y1) >= 1.5:
            wires.append(WireSeg(float(x1), float(y1), float(x2), float(y2), int(base_stroke), ink))

    ax0, ay0, ax1, ay1 = q_analog
    dy_top, dy_bot = ay0 + 26.0, ay1 - 46.0
    dx0, dx1, dx2 = ax0 + 24.0, ax0 + (ax1 - ax0) * 0.50, ax1 - 24.0
    r_top = render_res(img, 0.5 * (dx0 + dx1), dy_top, "H", style, base_stroke, ink, rng)
    c_top = render_polcap(img, 0.5 * (dx1 + dx2), dy_top, "H", style, base_stroke, ink, rng) if rng.random() < 0.5 else render_cap(img, 0.5 * (dx1 + dx2), dy_top, "H", style, base_stroke, ink, rng)
    symbols.extend([r_top, c_top])
    occupied_boxes.extend([(r_top.x1, r_top.y1, r_top.x2, r_top.y2), (c_top.x1, c_top.y1, c_top.x2, c_top.y2)])

    rp_lo, rp_hi = (r_top.pins[0], r_top.pins[1]) if r_top.pins[0][0] <= r_top.pins[1][0] else (r_top.pins[1], r_top.pins[0])
    cp_lo, cp_hi = (c_top.pins[0], c_top.pins[1]) if c_top.pins[0][0] <= c_top.pins[1][0] else (c_top.pins[1], c_top.pins[0])
    _w(dx0, dy_top, rp_lo[0], rp_lo[1])
    _w(rp_hi[0], rp_hi[1], cp_lo[0], cp_lo[1])
    _w(cp_hi[0], cp_hi[1], dx2, dy_top)

    vy_mid, v_span = 0.5 * (dy_top + dy_bot), dy_bot - dy_top
    v_left = render_res(img, dx0, vy_mid, "V", style, base_stroke, ink, rng)
    v_mid = render_ind(img, dx1, vy_mid, "V", style, base_stroke, ink, rng, n_taps=0, lead_style="axial", max_span=max(36.0, min(68.0, v_span - 44.0)))
    v_right = render_diode_or_zener(img, dx2, vy_mid, "V", True, style, base_stroke, ink, rng) if rng.random() < 0.5 else render_cap(img, dx2, vy_mid, "V", style, base_stroke, ink, rng)
    for vsym, vx_col in ((v_left, dx0), (v_mid, dx1), (v_right, dx2)):
        symbols.append(vsym)
        occupied_boxes.append((vsym.x1, vsym.y1, vsym.x2, vsym.y2))
        vp_lo, vp_hi = (vsym.pins[0], vsym.pins[1]) if vsym.pins[0][1] <= vsym.pins[1][1] else (vsym.pins[1], vsym.pins[0])
        _w(vx_col, dy_top, vp_lo[0], vp_lo[1])
        _w(vp_hi[0], vp_hi[1], vx_col, dy_bot)

    _w(dx0, dy_bot, dx2, dy_bot)
    l_corners.extend([(dx0, dy_top), (dx2, dy_top), (dx0, dy_bot), (dx2, dy_bot)])
    preset_junctions.extend([(dx1, dy_top, base_stroke, True), (dx1, dy_bot, base_stroke, True)])
    gnd_row_syms = place_aligned_gnd_row(
        img, wires, symbols, occupied_boxes, style, base_stroke, ink, rng,
        y_rail=dy_bot, x_lo=dx0 + 14.0, x_hi=dx2 - 14.0, count=rng.randint(3, 5), drop_len=24.0,
        preset_junctions=preset_junctions, draw_wires_immediately=False,
    )
    return v_left, v_mid, vy_mid, dy_bot, [(g.x1, g.y1, g.x2, g.y2) for g in gnd_row_syms]


def _draw_wire_specialist_outlines(
    img: np.ndarray,
    wires: List[WireSeg],
    occupied_boxes: List[Tuple[float, float, float, float]],
    gnd_row_boxes: Sequence[Tuple[float, float, float, float]],
    border_transistor_meta: Optional[Dict[str, object]],
    bounds: Tuple[float, float, float, float, float, float],
    q_bridge: Tuple[float, float, float, float],
    q_analog: Tuple[float, float, float, float],
    v_left: PlacedSymbol,
    v_mid: PlacedSymbol,
    vy_mid: float,
    dy_bot: float,
    div_orient: str,
    div_pref: int,
    div_range: Tuple[int, int],
    base_stroke: int,
    ink: Tuple[int, int, int],
    outline_mask: np.ndarray,
    exclusion_discs: List[Tuple[float, float, float]],
    hollow_post_discs: List[Tuple[float, float, float]],
    rng: random.Random,
) -> Dict[str, Any]:
    """Draw all Ch-5 non-wire outlines (dividers, enclosures, RF shield, ganging, heavy bars, callouts)."""
    H, W = img.shape[:2]
    x_left, x_right, y_top, y_bot, mid_x, mid_y = bounds
    dividers_meta: List[Dict[str, object]] = []
    enclosure_boxes: List[Tuple[int, int, int, int, str]] = []
    rf_shield_boxes: List[Tuple[int, int, int, int]] = []
    ganging_lines_meta: List[Tuple[int, int, int, int]] = []
    heavy_dividers_meta: List[Dict[str, object]] = []
    callout_boxes_meta: List[Tuple[int, int, int, int]] = []

    ws_guard_boxes: List[Tuple[float, float, float, float]] = [(gx1 - 4.0, gy1 - 4.0, gx2 + 4.0, gy2 + 4.0) for (gx1, gy1, gx2, gy2) in gnd_row_boxes]
    if border_transistor_meta is not None:
        bx1_t, by1_t, bx2_t, by2_t = border_transistor_meta["bbox"]
        ws_guard_boxes.append((bx1_t - 6.0, by1_t - 6.0, bx2_t + 6.0, by2_t + 6.0))
        for (wx1, wy1, wx2, wy2) in border_transistor_meta["ce_wires"]:
            ws_guard_boxes.append((min(wx1, wx2) - 8.0, min(wy1, wy2) - 8.0, max(wx1, wx2) + 8.0, max(wy1, wy2) + 8.0))

    t_div_ws = rng.choices([2, 3, 4, 5, 6, 7, 8, 9], weights=[0.28, 0.26, 0.18, 0.10, 0.06, 0.05, 0.04, 0.03])[0]
    div_res = draw_dashdot_board_divider(
        img, wires, occupied_boxes, ink, rng,
        orient=div_orient, preferred_coord=div_pref, coord_range=div_range, thickness=t_div_ws,
        base_stroke=base_stroke, with_terminal_posts=True, ensure_perp_crossings=2,
        outline_mask=outline_mask, exclusion_discs=exclusion_discs, hollow_post_discs=hollow_post_discs,
        strict_guard_boxes=ws_guard_boxes,
    )
    if div_res is not None:
        dividers_meta.append(div_res)

    encl_kinds = ["dotted", "dashed", "dashdot"]
    rng.shuffle(encl_kinds)
    cand_encl = [
        (int(round(mid_x - 68)), int(round(mid_y - 58)), int(round(mid_x + 68)), int(round(mid_y + 58))),
        (int(round(q_bridge[0] + 10)), int(round(q_bridge[1] + 10)), int(round(q_bridge[2] - 10)), int(round(q_bridge[3] - 10))),
        (int(round(q_analog[0] + 10)), int(round(q_analog[1] + 8)), int(round(q_analog[2] - 10)), int(round(dy_bot - 8))),
    ]
    for idx_e in range(3 if rng.random() < 0.20 else 2):
        rx0, ry0, rx1, ry1 = cand_encl[idx_e]
        ekind = encl_kinds[idx_e % len(encl_kinds)]
        ethick = rng.uniform(1.5, 3.5) if ekind == "dashed" else float(max(1, min(3, base_stroke)))
        ex0 = _find_clear_coord(max(12, rx0), max(10, rx0 - 18), min(rx0 + 18, rx1 - 40), True, float(ry0), float(ry1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
        ex1 = _find_clear_coord(min(W - 12, rx1), max((ex0 or rx0) + 40, rx1 - 18), min(W - 10, rx1 + 18), True, float(ry0), float(ry1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
        ey0 = _find_clear_coord(max(12, ry0), max(10, ry0 - 18), min(ry0 + 18, ry1 - 40), False, float(ex0 or rx0), float(ex1 or rx1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
        ey1 = _find_clear_coord(min(H - 12, ry1), max((ey0 or ry0) + 40, ry1 - 18), min(H - 10, ry1 + 18), False, float(ex0 or rx0), float(ex1 or rx1), wires, ws_guard_boxes, ethick, margin=8.0, check_boxes=True)
        if ex0 is None or ex1 is None or ey0 is None or ey1 is None or (ex1 - ex0) < 40 or (ey1 - ey0) < 40:
            continue
        sides_arg = tuple(rng.sample(["top", "bottom", "left", "right"], k=rng.choice([2, 3]))) if idx_e == 2 else None
        draw_enclosure_box(img, ex0, ey0, ex1, ey1, ekind, ethick, ink, rng, sides=sides_arg, outline_mask=outline_mask)
        if sides_arg is None:
            enclosure_boxes.append((ex0, ey0, ex1, ey1, ekind))
        if rng.random() < 0.65:
            draw_text_pil_or_cv(img, rng.choice(["SHIELD", "RF BLOCK", "RECTIFIER", "IF CAN", "MAIN PCB"]), (ex0 + ex1) // 2, max(12, ey0 - 10), size=14, bold=True, ink=ink, rng=rng, center=True)

    if rng.random() < 0.55:
        sb = draw_rf_shield_box_around_box(
            img, (v_mid.x1, v_mid.y1, v_mid.x2, v_mid.y2), wires, ink, rng,
            pad=9.0, kind="dashed", thickness=rng.uniform(1.5, 3.0),
            open_box=(rng.random() < 0.25), outline_mask=outline_mask, strict_guard_boxes=ws_guard_boxes,
        )
        if sb is not None:
            rf_shield_boxes.append(sb)

    if rng.random() < 0.60 and (v_mid.x1 - v_left.x2) >= 28.0:
        gp1, gp2 = (v_left.x2 + 5.0, vy_mid), (v_mid.x1 - 5.0, vy_mid)
        if not _line_collides_parallel_wires(vy_mid, False, gp1[0], gp2[0], wires, 2.0, margin=8.0):
            ganging_lines_meta.extend(draw_mechanical_ganging_line(img, gp1, gp2, max(1, min(3, base_stroke)), ink, rng, double=(rng.random() < 0.25), jog=False, outline_mask=outline_mask))

    if rng.random() < 0.16:
        hbar_t = rng.randint(8, 12)
        if div_orient == "V":
            bx_lo, bx_hi = int(round(x_left)), int(round(x_right))
            hb_y = _find_clear_coord(rng.choice([14, H - 14]), 8, H - 8, False, float(bx_lo), float(bx_hi), wires, list(occupied_boxes) + ws_guard_boxes, float(hbar_t), margin=8.0, check_boxes=True)
            if hb_y is not None:
                draw_heavy_divider_bar(img, bx_lo, hb_y, bx_hi, hb_y, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                heavy_dividers_meta.append({"orient": "H", "coord": hb_y, "thickness": hbar_t})
        else:
            by_lo, by_hi = int(round(y_top)), int(round(y_bot))
            hb_x = _find_clear_coord(rng.choice([14, W - 14]), 8, W - 8, True, float(by_lo), float(by_hi), wires, list(occupied_boxes) + ws_guard_boxes, float(hbar_t), margin=8.0, check_boxes=True)
            if hb_x is not None:
                draw_heavy_divider_bar(img, hb_x, by_lo, hb_x, by_hi, hbar_t, ink, double_rule=False, outline_mask=outline_mask)
                heavy_dividers_meta.append({"orient": "V", "coord": hb_x, "thickness": hbar_t})

    annot_colors = [(38, 38, 225), (145, 75, 235), (220, 105, 40), ink]
    rng.shuffle(annot_colors)
    annot_targets = [
        (int(round(x_left + (mid_x - x_left) * 0.45)), int(round(mid_y)), 68, 32),
        (int(round(mid_x)), int(round(y_top + (mid_y - y_top) * 0.45)), 46, 58),
    ]
    for idx_a, (acx, acy, aw_a, ah_a) in enumerate(annot_targets):
        acol = annot_colors[idx_a % len(annot_colors)]
        rx0, ry0, rx1, ry1 = max(8, acx - aw_a // 2), max(8, acy - ah_a // 2), min(W - 8, acx + aw_a // 2), min(H - 8, acy + ah_a // 2)
        sx0 = _find_clear_coord(rx0, max(6, rx0 - 10), rx0 + 10, True, float(ry0), float(ry1), wires, ws_guard_boxes, 2.0, margin=6.0, check_boxes=True)
        sx1 = _find_clear_coord(rx1, rx1 - 10, min(W - 6, rx1 + 10), True, float(ry0), float(ry1), wires, ws_guard_boxes, 2.0, margin=6.0, check_boxes=True)
        sy0 = _find_clear_coord(ry0, max(6, ry0 - 10), ry0 + 10, False, float(rx0), float(rx1), wires, ws_guard_boxes, 2.0, margin=6.0, check_boxes=True)
        sy1 = _find_clear_coord(ry1, ry1 - 10, min(H - 6, ry1 + 10), False, float(rx0), float(rx1), wires, ws_guard_boxes, 2.0, margin=6.0, check_boxes=True)
        if sx0 is None or sx1 is None or sy0 is None or sy1 is None or sx1 - sx0 < 24 or sy1 - sy0 < 18:
            continue
        cv2.rectangle(img, (sx0, sy0), (sx1, sy1), acol, 2, cv2.LINE_AA)
        cv2.rectangle(outline_mask, (sx0, sy0), (sx1, sy1), 255, 2, cv2.LINE_8)
        draw_text_pil_or_cv(img, rng.choice(["3V", "0.7V", "5.4V", "12.8V", "-19.2V", "0.6V", "24V", "+B", "TP1"]), sx0 + 22, max(12, sy0 - 8), size=14, bold=True, ink=acol, rng=rng, center=True)
        callout_boxes_meta.append((sx0, sy0, sx1, sy1))

    return {
        "dividers": dividers_meta, "enclosure_boxes": enclosure_boxes, "rf_shield_boxes": rf_shield_boxes,
        "ganging_lines": ganging_lines_meta, "heavy_dividers": heavy_dividers_meta, "callout_boxes": callout_boxes_meta,
    }


def _stamp_wire_specialist_text_and_fades(
    img: np.ndarray,
    wires: Sequence[WireSeg],
    occupied_boxes: Sequence[Tuple[float, float, float, float]],
    hollow_post_discs: Sequence[Tuple[float, float, float]],
    jc_anns: Sequence[Annotation],
    l_corners: List[Tuple[float, float]],
    outline_mask: np.ndarray,
    bg_bgr: Tuple[int, int, int],
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> Tuple[List[Tuple[int, int, int, int, str]], List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int, int]]]:
    """Stamp L-corner grazing text, wire-crossing labels, hyphenated labels, and photocopy fade dropouts."""
    H, W = img.shape[:2]
    jc_pts = [(float(a.keypoints[0][0]), float(a.keypoints[0][1])) for a in jc_anns if a.keypoints and a.keypoints[0][2] == KPT_VIS_VISIBLE]
    text_over_wire_boxes: List[Tuple[int, int, int, int, str]] = []

    def _clear_of_symbols(px: float, py: float, pad: float = 10.0) -> bool:
        if any((b[0] - pad) <= px <= (b[2] + pad) and (b[1] - pad) <= py <= (b[3] + pad) for b in occupied_boxes):
            return False
        return not any(math.hypot(px - hx, py - hy) <= (hr + pad + 14.0) for hx, hy, hr in hollow_post_discs)

    rng.shuffle(l_corners)
    placed_lc = 0
    for lx, ly in l_corners:
        if placed_lc >= 5:
            break
        if lx < 28 or lx > W - 28 or ly < 28 or ly > H - 28 or not _clear_of_symbols(lx, ly, pad=6.0):
            continue
        txt = rng.choice(_WIRE_SPEC_LABELS)
        vert = rng.random() < 0.50
        ox, oy = rng.randint(-4, 4), rng.randint(-4, 4)
        fsize = rng.randint(13, 18)
        tb = draw_text_pil_or_cv(img, txt, int(round(lx + ox)), int(round(ly + oy)), size=fsize, bold=(rng.random() < 0.35), vertical=vert, ink=ink, rng=rng, center=True)
        text_over_wire_boxes.append((*tb, "L_corner"))
        placed_lc += 1

    long_h_wires = [w for w in wires if w.wire_channel == 0 and w.length >= 65.0]
    long_v_wires = [w for w in wires if w.wire_channel == 1 and w.length >= 65.0]
    rng.shuffle(long_h_wires)
    rng.shuffle(long_v_wires)

    for wire_list, target_cnt, vertical_text, tag in ((long_h_wires, 5, True, "H_wire"), (long_v_wires, 4, False, "V_wire")):
        placed = 0
        for w in wire_list:
            if placed >= target_cnt:
                break
            for frac in (rng.uniform(0.22, 0.42), rng.uniform(0.58, 0.78)):
                if placed >= target_cnt:
                    break
                tx, ty = w.x1 + (w.x2 - w.x1) * frac, w.y1 + (w.y2 - w.y1) * frac
                if tx < 26 or tx > W - 26 or ty < 26 or ty > H - 26 or not _clear_of_symbols(tx, ty, pad=12.0):
                    continue
                if any(math.hypot(tx - jx, ty - jy) < 16.0 for jx, jy in jc_pts):
                    continue
                if any(tb[0] - 6 <= tx <= tb[2] + 6 and tb[1] - 6 <= ty <= tb[3] + 6 for tb in text_over_wire_boxes):
                    continue
                txt, fsize = rng.choice(_WIRE_SPEC_LABELS), rng.randint(13, 19)
                tb = draw_text_pil_or_cv(img, txt, int(round(tx)), int(round(ty)), size=fsize, bold=(rng.random() < 0.30), vertical=vertical_text, ink=ink, rng=rng, center=True)
                text_over_wire_boxes.append((*tb, tag))
                placed += 1

    hyphenated_label_boxes: List[Tuple[int, int, int, int]] = []
    for _ in range(3):
        for _try in range(12):
            hx, hy = rng.randint(50, max(51, W - 50)), rng.randint(40, max(41, H - 40))
            if not _clear_of_symbols(float(hx), float(hy), pad=14.0):
                continue
            if int(outline_mask[max(0, hy - 14) : min(H, hy + 14), max(0, hx - 36) : min(W, hx + 36)].sum()) > 0:
                continue
            hb = draw_text_pil_or_cv(img, rng.choice(_HYPHENATED_VINTAGE_LABELS), hx, hy, size=rng.randint(13, 17), bold=False, ink=ink, rng=rng, center=True)
            hyphenated_label_boxes.append(hb)
            break

    fade_boxes: List[Tuple[int, int, int, int, int]] = []
    fade_cands = [w for w in wires if w.length >= 44.0]
    rng.shuffle(fade_cands)
    target_fades = rng.randint(7, 11)
    for w in fade_cands:
        if len(fade_boxes) >= target_fades:
            break
        seg_len = w.length
        ux, uy = (w.x2 - w.x1) / seg_len, (w.y2 - w.y1) / seg_len
        drop_len = rng.uniform(5.0, min(20.0, seg_len * 0.35))
        margin_end = max(14.0, 0.5 * drop_len + 6.0)
        if seg_len <= 2.0 * margin_end:
            continue
        t_center = rng.uniform(margin_end, seg_len - margin_end)
        fx, fy = w.x1 + ux * t_center, w.y1 + uy * t_center
        if not _clear_of_symbols(fx, fy, pad=10.0) or any(math.hypot(fx - jx, fy - jy) < max(14.0, 0.5 * drop_len + 6.0) for jx, jy in jc_pts):
            continue
        if any(fb[0] - 8 <= fx <= fb[2] + 8 and fb[1] - 8 <= fy <= fb[3] + 8 for fb in fade_boxes):
            continue
        pad_om = int(math.ceil(0.5 * drop_len)) + 6
        if int(outline_mask[max(0, int(fy) - pad_om) : min(H, int(fy) + pad_om), max(0, int(fx) - pad_om) : min(W, int(fx) + pad_om)].sum()) > 0:
            continue
        hw_f = max(2.0, w.thickness * 0.75 + rng.uniform(1.0, 2.0))
        fb = _apply_wire_fade_dropout(img, fx - ux * 0.5 * drop_len, fy - uy * 0.5 * drop_len, fx + ux * 0.5 * drop_len, fy + uy * 0.5 * drop_len, hw_f, bg_bgr, rng)
        fade_boxes.append((*fb, w.wire_channel))
    return text_over_wire_boxes, hyphenated_label_boxes, fade_boxes


def generate_wire_specialist_sample(
    seed: int,
    *,
    stroke_w: Optional[int] = None,
    apply_augmentations: bool = True,
    return_meta: bool = False,
    include_outlines: Optional[bool] = None,
):
    """Generate a dedicated hard-wire specialist schematic tile `(img, anns, wire_masks)`
    with pixel-exact 6-channel masks `(wire_H, wire_V, wire_diag, junction, crossing,
    non_wire_outline)` + `comp_body_mask`.
    """
    rng = random.Random(seed)
    cfg = _setup_wire_specialist_canvas(stroke_w, include_outlines, rng)
    img, ink, bg_bgr, style = cfg["img"], cfg["ink"], cfg["bg_bgr"], cfg["style"]
    base_stroke, bus_stroke, has_outlines = cfg["base_stroke"], cfg["bus_stroke"], cfg["has_outlines"]
    outline_mask, bt_edge, bt_center = cfg["outline_mask"], cfg["bt_edge"], cfg["bt_center"]
    x_left, x_right, y_top, y_bot, mid_x, mid_y = cfg["bounds"]
    H, W = img.shape[:2]
    disc_r = max(4, int(round(2.5 * float(base_stroke))))

    exclusion_discs: List[Tuple[float, float, float]] = []
    hollow_post_discs: List[Tuple[float, float, float]] = []
    hx_rail_lo = 6.0 if bt_edge == "right" else x_left
    hx_rail_hi = float(W - 6) if bt_edge == "left" else x_right
    vy_rail_lo = 6.0 if bt_edge == "bottom" else y_top
    vy_rail_hi = float(H - 6) if bt_edge == "top" else y_bot
    wires: List[WireSeg] = [
        WireSeg(hx_rail_lo, y_top, hx_rail_hi, y_top, bus_stroke, ink),
        WireSeg(hx_rail_lo, y_bot, hx_rail_hi, y_bot, bus_stroke, ink),
        WireSeg(hx_rail_lo, mid_y, hx_rail_hi, mid_y, base_stroke, ink),
        WireSeg(mid_x, vy_rail_lo, mid_x, vy_rail_hi, base_stroke, ink),
    ]
    symbols: List[PlacedSymbol] = []
    occupied_boxes: List[Tuple[float, float, float, float]] = []
    preset_junctions: List[Tuple[float, float, int, bool]] = []
    preset_crossings: List[Tuple[float, float, int]] = []
    l_corners: List[Tuple[float, float]] = []

    border_transistor_meta = place_near_border_transistor(
        img, wires, symbols, occupied_boxes, style, base_stroke, ink, rng,
        edge=bt_edge, center_override=bt_center, draw_wires_immediately=False,
    )
    pad_q = 12.0
    quads = [
        (x_left + pad_q, y_top + pad_q, mid_x - pad_q, mid_y - pad_q),
        (mid_x + pad_q, y_top + pad_q, x_right - pad_q, mid_y - pad_q),
        (x_left + pad_q, mid_y + pad_q, mid_x - pad_q, y_bot - pad_q),
        (mid_x + pad_q, mid_y + pad_q, x_right - pad_q, y_bot - pad_q),
    ]
    rng.shuffle(quads)
    q_bus, q_bridge, q_bjt, q_analog = quads

    bus_pitch_h, bus_pitch_v = _build_wire_zone_bus_and_grid(
        q_bus, cfg["bounds"], bt_edge, bt_center, H, base_stroke, disc_r, ink,
        wires, preset_junctions, preset_crossings, l_corners, rng,
    )
    _build_wire_zone_bridge_and_bjt(
        img, q_bridge, q_bjt, style, base_stroke, ink,
        wires, symbols, occupied_boxes, preset_junctions, preset_crossings, l_corners, rng,
    )
    v_left, v_mid, vy_mid, dy_bot, gnd_row_boxes = _build_wire_zone_passive_ladder(
        img, q_analog, style, base_stroke, ink,
        wires, symbols, occupied_boxes, preset_junctions, l_corners, rng,
    )

    for w in wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)

    outline_meta = (
        _draw_wire_specialist_outlines(
            img, wires, occupied_boxes, gnd_row_boxes, border_transistor_meta, cfg["bounds"],
            q_bridge, q_analog, v_left, v_mid, vy_mid, dy_bot, cfg["div_orient"], cfg["div_pref"],
            cfg["div_range"], base_stroke, ink, outline_mask, exclusion_discs, hollow_post_discs, rng,
        )
        if has_outlines
        else {"dividers": [], "enclosure_boxes": [], "rf_shield_boxes": [], "ganging_lines": [], "heavy_dividers": [], "callout_boxes": []}
    )

    if rng.random() < 0.45:
        ov = img.copy()
        hcol = rng.choice([(38, 38, 225), (145, 75, 235), (220, 105, 40)])
        cv2.line(ov, (int(round(x_left)), int(round(mid_y))), (int(round(x_right)), int(round(mid_y))), hcol, max(8, base_stroke * 3), cv2.LINE_AA)
        cv2.addWeighted(ov, 0.34, img, 0.66, 0.0, dst=img)

    dedup_d = min(10.0, max(3.5, float(min(bus_pitch_h, bus_pitch_v)) - 0.5))
    jc_anns = resolve_intersections(
        img, wires, symbols, exclusion_discs, style, ink, rng,
        forced_crossing_prob=0.58, dedup_dist=dedup_d,
        preset_junctions=preset_junctions, preset_crossings=preset_crossings, include_diagonal=True,
    )
    wire_masks = build_wire_field_masks(
        H, W, wires, symbols, jc_anns, base_stroke,
        non_wire_outline=outline_mask, hollow_post_discs=hollow_post_discs,
    )
    text_over_wire_boxes, hyphenated_label_boxes, fade_boxes = _stamp_wire_specialist_text_and_fades(
        img, wires, occupied_boxes, hollow_post_discs, jc_anns, l_corners, outline_mask, bg_bgr, ink, rng,
    )
    anns = _symbols_to_pose_annotations(symbols, jc_anns)
    if apply_augmentations:
        img, anns, wire_masks = apply_scan_augmentations(img, anns, style, rng, wire_masks=wire_masks)

    if return_meta:
        return img, anns, wire_masks, {
            "base_stroke": base_stroke, "domain": cfg["domain"], "has_outlines": has_outlines,
            **outline_meta, "border_transistor": border_transistor_meta, "gnd_row_boxes": gnd_row_boxes,
            "hyphenated_label_boxes": hyphenated_label_boxes, "text_over_wire_boxes": text_over_wire_boxes,
            "fade_boxes": fade_boxes, "l_corners": l_corners,
        }
    return img, anns, wire_masks

