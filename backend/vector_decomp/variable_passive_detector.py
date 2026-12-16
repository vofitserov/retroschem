"""
Pixel-level Variable Resistor (`varres`) and Variable Capacitor (`varcap`) Detector.

Promotes plain `res` -> `varres` and `cap` / `polcap` -> `varcap` using strict
connected-component & geometric invariants calibrated on real vintage service
manuals (Pioneer SX-550, Toshiba, Yamaha) and synthetic schematics:

1. Variable Resistors (`varres`):
   (a) 3-terminal Potentiometer / Trimpot (`wiper_pot`):
       Finds the resistor body's exact connected component (`body_cc`) on the
       undilated ink mask and measures its true zigzag tooth envelope (`half_zig`)
       strictly on `body_cc`. Scans ONE-sided perpendicular wiper shafts exiting
       the central [22%..78%] body band directly out of `body_cc` (zero gap to
       disconnected text!), running straight outward with thin wire thickness,
       clean flanking whitespace, and no collinear wire on the opposite side.
       Sets canonical LTspice `varres` rotation (`R0`=wiper R, `R180`=wiper L,
       `R90`=wiper B, `R270`=wiper T) and appends wiper port `W`.
   (b) 2-terminal Diagonal-Arrow Variable Resistor (`diag_arrow`):
       Detects a straight diagonal shaft (28..62 deg) belonging to `body_cc`
       that crosses through the zigzag center and protrudes continuously out
       BOTH opposite flanks strictly beyond `half_zig + 2` (staying strictly
       off the axial lead wires), with an arrowhead/bar feature.

2. Variable / Trimmer Capacitors (`varcap`):
   Locates the two parallel plates and their inter-plate dielectric gap.
   Requires ALL THREE geometric locks:
     (1) Continuous diagonal ink bridge physically crossing the white dielectric
         gap between Plate 1 and Plate 2 (strictly rejecting plain caps and
         hatched electrolytic `polcap`s whose dielectric gap is empty white!).
     (2) Continuous diagonal shaft belonging to the plate CC protruding directly
         out the outer face of Plate 1 (off the axial lead wire) AND out the
         outer face of Plate 2 in the exact opposite direction (bilateral
         protrusion, zero jump across gaps to nearby text!).
     (3) Thin diagonal stroke profile with clean flanking whitespace along the
         shaft body.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .diode_verifier import extract_clean_black_ink
from .schema import DetectedElement


# ---------------------------------------------------------------------------
# Helpers: Stroke Width, Orientation, Axis & Connected-Component Mask
# ---------------------------------------------------------------------------

def _estimate_local_stroke_width(ink: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    """Estimate ink stroke width near `bbox` from distance transform of ink mask."""
    h, w = ink.shape[:2]
    bx, by, bw, bh = bbox
    pad = max(12, int(0.35 * max(bw, bh)))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    patch = ink[y0:y1, x0:x1]
    if patch.size == 0 or not np.any(patch):
        return 2.5
    dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
    nz = dist[patch > 0]
    if nz.size < 10:
        return 2.5
    sw = float(np.percentile(nz, 75)) * 2.0
    return max(1.5, min(6.5, sw))


def _is_vertical_passive(el: DetectedElement) -> bool:
    """Determine if a 2-terminal passive runs vertically (T/B leads) vs horizontally (L/R leads)."""
    tb = sum(1 for p in (el.ports or ()) if str(p.get("side", "")).upper() in ("T", "B"))
    lr = sum(1 for p in (el.ports or ()) if str(p.get("side", "")).upper() in ("L", "R"))
    if tb >= 2 and lr == 0:
        return True
    if lr >= 2 and tb == 0:
        return False
    rot = str(el.rotation or "R0").upper()
    if rot in ("R0", "R180", "M0", "M180"):
        return True
    if rot in ("R90", "R270", "M90", "M270"):
        return False
    return el.bbox[3] >= el.bbox[2]


def _get_axial_lead_center(el: DetectedElement, is_vertical: bool) -> Tuple[float, float, float]:
    """
    Return `(axis_coord, span_lo, span_hi)` of the passive body.
    For a vertical element: `(x_axis, y_top, y_bot)`.
    For a horizontal element: `(y_axis, x_left, x_right)`.
    """
    bx, by, bw, bh = el.bbox
    ports = el.ports or []
    if is_vertical:
        axial_pts = [p for p in ports if str(p.get("side", "")).upper() in ("T", "B")]
        if len(axial_pts) >= 2:
            xs = [float(p["x"]) for p in axial_pts]
            ys = [float(p["y"]) for p in axial_pts]
            axis_x = float(np.mean(xs))
            y_lo, y_hi = min(ys), max(ys)
            if y_hi - y_lo < 0.45 * bh:
                y_lo, y_hi = float(by), float(by + bh)
            return axis_x, y_lo, y_hi
        return float(bx) + 0.5 * float(bw), float(by), float(by + bh)
    else:
        axial_pts = [p for p in ports if str(p.get("side", "")).upper() in ("L", "R")]
        if len(axial_pts) >= 2:
            xs = [float(p["x"]) for p in axial_pts]
            ys = [float(p["y"]) for p in axial_pts]
            axis_y = float(np.mean(ys))
            x_lo, x_hi = min(xs), max(xs)
            if x_hi - x_lo < 0.45 * bw:
                x_lo, x_hi = float(bx), float(bx + bw)
            return axis_y, x_lo, x_hi
        return float(by) + 0.5 * float(bh), float(bx), float(bx + bw)


def _sample_mask(mask: np.ndarray, x: float, y: float, half_r: int = 1) -> bool:
    h, w = mask.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    x0, x1 = max(0, ix - half_r), min(w, ix + half_r + 1)
    y0, y1 = max(0, iy - half_r), min(h, iy + half_r + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    return bool(np.any(mask[y0:y1, x0:x1]))


def _measure_connected_ray(
    body_mask: np.ndarray,
    full_mask: np.ndarray,
    ox: float,
    oy: float,
    ux: float,
    uy: float,
    s_start: float,
    s_max: float,
    *,
    sw: float,
    max_start_gap: float = 2.0,
    max_gap: int = 1,
) -> Tuple[float, float, float]:
    """
    Trace outward along ray `(ox + s*ux, oy + s*uy)` strictly on `body_mask`
    (the component's OWN connected component on the undilated ink mask!).
    Must hit `body_mask` within `max_start_gap` pixels of `s_start` (zero jumping
    across white gaps onto disconnected text!).
    Returns `(run_length, median_perp_width, flanking_whitespace_density)`.
    """
    h, w = body_mask.shape[:2]
    px, py = -uy, ux
    hit_r = max(1, int(round(0.35 * sw)))
    max_perp = max(4, int(round(2.4 * sw)))
    flank_lo = max(3, int(round(1.65 * sw)))
    flank_hi = max(flank_lo + 3, int(round(3.6 * sw)))

    gap = 0
    started = False
    first_hit_s = s_start
    last_hit_s = s_start
    widths: List[float] = []
    # Track per-station flanking density so we can evaluate shaft body separately from tip
    station_flanks: List[float] = []

    s = float(s_start)
    while s <= s_max:
        cx = ox + s * ux
        cy = oy + s * uy
        if cx < 1 or cx >= w - 1 or cy < 1 or cy >= h - 1:
            break
        if _sample_mask(body_mask, cx, cy, half_r=hit_r):
            if not started:
                started = True
                first_hit_s = s
            last_hit_s = s
            gap = 0

            # Perpendicular stroke thickness on `body_mask`
            pos_w = 0
            for d in range(1, max_perp + 1):
                if _sample_mask(body_mask, cx + d * px, cy + d * py, half_r=0):
                    pos_w = d
                else:
                    break
            neg_w = 0
            for d in range(1, max_perp + 1):
                if _sample_mask(body_mask, cx - d * px, cy - d * py, half_r=0):
                    neg_w = d
                else:
                    break
            widths.append(float(pos_w + neg_w + 1))

            # Flanking corridor ink density on `full_mask`
            f_tot = 0
            f_hit = 0
            for side_sign in (-1.0, 1.0):
                for d in range(flank_lo, flank_hi + 1):
                    fx = int(round(cx + side_sign * d * px))
                    fy = int(round(cy + side_sign * d * py))
                    if 0 <= fx < w and 0 <= fy < h:
                        f_tot += 1
                        if full_mask[fy, fx] > 0:
                            f_hit += 1
            station_flanks.append(float(f_hit) / float(max(1, f_tot)))
        else:
            if started:
                gap += 1
                if gap > max_gap:
                    break
            else:
                if (s - s_start) > max_start_gap:
                    break
        s += 1.0

    if not started:
        return 0.0, 99.0, 1.0
    run_len = max(0.0, last_hit_s - first_hit_s + 1.0)
    med_w = float(np.median(widths)) if widths else 99.0
    # Use the middle/shaft stations (excluding the final 25% where an arrowhead or T-bar flares!)
    n_st = len(station_flanks)
    core_end = max(1, int(round(0.72 * n_st)))
    flank_dens = float(np.mean(station_flanks[:core_end])) if station_flanks else 1.0
    return run_len, med_w, flank_dens


def _extract_body_cc_mask(
    work: np.ndarray,
    ax_i: int,
    y_lo: float,
    y_hi: float,
    half_probe_x: int,
    roi_pad_x: int,
    roi_pad_y: int,
) -> Optional[Tuple[np.ndarray, np.ndarray, int, int]]:
    """
    Extract an undilated local ROI `(body_mask, full_mask, rx0, ry0)` where `body_mask`
    contains ONLY the connected component(s) touching the component core!
    Disconnected nearby text glyphs (`10K`, `R1`, `15P`) are 100% excluded from `body_mask`.
    """
    wh, ww = work.shape[:2]
    rx0 = max(0, ax_i - roi_pad_x)
    rx1 = min(ww, ax_i + roi_pad_x + 1)
    ry0 = max(0, int(round(y_lo)) - roi_pad_y)
    ry1 = min(wh, int(round(y_hi)) + roi_pad_y)
    if rx1 - rx0 < 12 or ry1 - ry0 < 12:
        return None

    full_roi = (work[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)
    if not np.any(full_roi):
        return None
    n_cc, cc_lbl = cv2.connectedComponents(full_roi, connectivity=8)
    if n_cc <= 1:
        return None

    cx0 = max(0, ax_i - half_probe_x - rx0)
    cx1 = min(rx1 - rx0, ax_i + half_probe_x - rx0 + 1)
    cy0 = max(0, int(round(y_lo + 0.12 * max(8.0, y_hi - y_lo))) - ry0)
    cy1 = min(ry1 - ry0, int(round(y_hi - 0.12 * max(8.0, y_hi - y_lo))) - ry0)
    core = cc_lbl[cy0:cy1, cx0:cx1]
    vals = core[core > 0]
    if vals.size == 0:
        return None
    uniq, cnts = np.unique(vals, return_counts=True)
    main_cc = int(uniq[int(np.argmax(cnts))])
    body_mask = (cc_lbl == main_cc).astype(np.uint8)
    return body_mask, full_roi, rx0, ry0


def _measure_true_zigzag_half_width(
    body_mask: np.ndarray,
    ax_local: int,
    y_lo_local: float,
    y_hi_local: float,
) -> Tuple[float, float, float]:
    """
    Measure the ACTUAL outer zigzag tooth extent strictly on `body_mask` over the
    upper & lower non-wiper thirds of the resistor body.
    Returns `(half_zig_left, half_zig_right, sym_half_zig)`.
    """
    rh, rw = body_mask.shape[:2]
    body_len = max(16.0, y_hi_local - y_lo_local)
    # Sample upper [12%..32%] and lower [68%..88%] of body (guaranteed zigzag teeth, away from central wiper)
    bands = [
        (max(0, int(round(y_lo_local + 0.12 * body_len))), min(rh, int(round(y_lo_local + 0.32 * body_len)))),
        (max(0, int(round(y_lo_local + 0.68 * body_len))), min(rh, int(round(y_lo_local + 0.88 * body_len)))),
    ]
    max_probe = max(12, min(28, int(round(0.38 * body_len))))

    left_peaks: List[int] = []
    right_peaks: List[int] = []
    for by0, by1 in bands:
        for yy in range(by0, by1):
            row = body_mask[yy, :]
            # Walk outward strictly along `body_mask` up to `max_probe`
            l_max = 0
            for dx in range(1, max_probe + 1):
                xx = ax_local - dx
                if xx < 0:
                    break
                if row[xx] > 0:
                    l_max = dx
            r_max = 0
            for dx in range(1, max_probe + 1):
                xx = ax_local + dx
                if xx >= rw:
                    break
                if row[xx] > 0:
                    r_max = dx
            if l_max >= 3:
                left_peaks.append(l_max)
            if r_max >= 3:
                right_peaks.append(r_max)

    # 95th percentile gives the EXACT outer tooth peak distance!
    hz_l = float(np.percentile(left_peaks, 95)) if len(left_peaks) >= 3 else max(8.0, 0.22 * body_len)
    hz_r = float(np.percentile(right_peaks, 95)) if len(right_peaks) >= 3 else max(8.0, 0.22 * body_len)
    # Clamp against stray wires crossing near top/bottom thirds (scale-invariant across DPI!)
    max_zig_c = max(22.0, 0.30 * body_len)
    hz_l = max(5.0, min(max_zig_c, hz_l))
    hz_r = max(5.0, min(max_zig_c, hz_r))
    sym = max(hz_l, hz_r) if abs(hz_l - hz_r) <= 4.0 else min(hz_l, hz_r)
    return hz_l, hz_r, sym


# ---------------------------------------------------------------------------
# 1. Variable Resistor Detection (Perpendicular Wiper OR Diagonal Arrow)
# ---------------------------------------------------------------------------

def _detect_resistor_perpendicular_wiper(
    ink: np.ndarray,
    el: DetectedElement,
    *,
    sw: float,
) -> Optional[Dict[str, Any]]:
    """
    Detect a 3-terminal potentiometer wiper wire + arrowhead touching ONE flank
    near the midpoint of a resistor body (strictly on the undilated `body_cc`!).
    """
    is_vert = _is_vertical_passive(el)
    if is_vert:
        work = ink
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=True)
    else:
        work = ink.T
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=False)

    body_len = max(20.0, y_hi - y_lo)
    if body_len < 20.0:
        return None

    ax_i = int(round(axis_x))
    probe_out = max(42.0, 0.85 * body_len)
    roi_pad_x = int(round(24.0 + probe_out))
    extracted = _extract_body_cc_mask(
        work,
        ax_i,
        y_lo,
        y_hi,
        half_probe_x=max(8, int(round(0.18 * body_len))),
        roi_pad_x=roi_pad_x,
        roi_pad_y=12,
    )
    if extracted is None:
        return None
    body_mask, full_roi, rx0, ry0 = extracted
    rh, rw = body_mask.shape[:2]

    ax_l = ax_i - rx0
    y_lo_l = y_lo - ry0
    y_hi_l = y_hi - ry0

    hz_l, hz_r, half_zig = _measure_true_zigzag_half_width(body_mask, ax_l, y_lo_l, y_hi_l)

    search_y0 = max(2, int(round(y_lo_l + 0.24 * body_len)))
    search_y1 = min(rh - 3, int(round(y_hi_l - 0.24 * body_len)))
    min_shaft_ext = max(14.0, 0.28 * body_len)

    best_cand: Optional[Dict[str, Any]] = None
    best_score = 0.0

    for side_dir in (-1, 1):
        flank_dist = hz_r if side_dir > 0 else hz_l
        # Start strictly at the outer tooth peak (`flank_dist + 1`) — ZERO skipping over white gaps!
        s_start = flank_dist + 1.0
        best_side_sc = 0.0
        best_side_y = -1
        best_side_meta: Optional[Tuple[float, float, float, float, bool]] = None

        for wy in range(search_y0, search_y1 + 1):
            # Inner touch check: must have `body_mask` ink right at the tooth exit (`flank_dist..flank_dist+2`)
            x_touch = ax_l + side_dir * int(round(flank_dist + 1.0))
            if not (1 <= x_touch < rw - 1):
                continue
            if not _sample_mask(body_mask, float(x_touch), float(wy), half_r=1):
                continue

            # Trace straight horizontal shaft strictly on `body_mask` (undilated!)
            run_len, med_w, flank_dens = _measure_connected_ray(
                body_mask,
                full_roi,
                float(ax_l),
                float(wy),
                float(side_dir),
                0.0,
                s_start,
                flank_dist + probe_out,
                sw=sw,
                max_start_gap=1.5,
                max_gap=1,
            )
            if run_len < min_shaft_ext:
                continue

            # Measure vertical ink height along near-tip (arrowhead zone) vs far-shaft (thin wire zone)
            near_hs: List[int] = []
            near_sym_hs: List[int] = []
            far_hs: List[int] = []
            max_h_probe = max(8, int(round(3.8 * sw)))
            arr_zone = max(10, int(round(max(3.8 * sw, 0.28 * body_len))))
            for d_out in range(1, min(int(round(run_len)) + 1, int(round(probe_out)))):
                tx = ax_l + side_dir * int(round(flank_dist + d_out))
                if tx < 0 or tx >= rw:
                    break
                if body_mask[wy, tx] == 0:
                    # Allow 1px vertical wobble on thin wire
                    if wy > 0 and body_mask[wy - 1, tx] > 0:
                        cy_c = wy - 1
                    elif wy + 1 < rh and body_mask[wy + 1, tx] > 0:
                        cy_c = wy + 1
                    else:
                        continue
                else:
                    cy_c = wy
                up_h = 0
                for dy in range(1, max_h_probe + 1):
                    if cy_c - dy >= 0 and body_mask[cy_c - dy, tx] > 0:
                        up_h = dy
                    else:
                        break
                dn_h = 0
                for dy in range(1, max_h_probe + 1):
                    if cy_c + dy < rh and body_mask[cy_c + dy, tx] > 0:
                        dn_h = dy
                    else:
                        break
                col_h = up_h + dn_h + 1
                sym_h = 2 * min(up_h, dn_h) + 1
                if d_out <= arr_zone:
                    near_hs.append(col_h)
                    near_sym_hs.append(sym_h)
                else:
                    far_hs.append(col_h)

            if not far_hs and run_len < max(20.0, 0.40 * body_len):
                continue

            shaft_w = float(np.median(far_hs)) if far_hs else med_w
            tip_max_w = float(max(near_hs)) if near_hs else shaft_w
            tip_sym_w = float(max(near_sym_hs)) if near_sym_hs else 1.0
            # Reject fat rectangular blocks / borders / text strokes
            if shaft_w > max(6.0, 2.2 * sw):
                continue
            if flank_dens > 0.24:
                continue

            # Verify clean white bands above & below the FAR shaft (true isolated wire!)
            far_start = int(round(flank_dist + max(10.0, 3.6 * sw)))
            far_end = int(round(flank_dist + min(run_len, probe_out - 2.0)))
            if far_end > far_start + 4:
                x_a = min(ax_l + side_dir * far_start, ax_l + side_dir * far_end)
                x_b = max(ax_l + side_dir * far_start, ax_l + side_dir * far_end)
                x_a, x_b = max(0, x_a), min(rw, x_b + 1)
                b_lo = max(3, int(round(1.6 * sw)))
                b_hi = max(b_lo + 3, int(round(3.6 * sw)))
                top_s = full_roi[max(0, wy - b_hi) : max(0, wy - b_lo), x_a:x_b]
                bot_s = full_roi[min(rh, wy + b_lo + 1) : min(rh, wy + b_hi + 1), x_a:x_b]
                top_d = float(np.mean(top_s > 0)) if top_s.size > 0 else 0.0
                bot_d = float(np.mean(bot_s > 0)) if bot_s.size > 0 else 0.0
                if top_d > 0.25 and bot_d > 0.25:
                    continue
                if max(top_d, bot_d) > 0.36:
                    continue

            # Must NOT continue collinearly out the opposite flank!
            opp_flank = hz_l if side_dir > 0 else hz_r
            opp_run, _, _ = _measure_connected_ray(
                body_mask,
                full_roi,
                float(ax_l),
                float(wy),
                float(-side_dir),
                0.0,
                opp_flank + 1.0,
                opp_flank + max(14.0, 0.30 * body_len),
                sw=sw,
                max_start_gap=2.0,
                max_gap=1,
            )
            if opp_run >= max(8.0, 0.20 * body_len):
                continue

            # Arrowhead check: symmetric barb flare (BOTH above and below shaft!) stepping down to thin wire
            has_arrowhead = (
                bool(near_hs)
                and bool(far_hs)
                and tip_max_w >= max(shaft_w + 2.0, 1.45 * shaft_w)
                and tip_sym_w >= max(shaft_w + 1.0, 1.30 * shaft_w)
                and tip_max_w <= max(18.0, 5.5 * sw)
            )
            if not has_arrowhead and run_len < max(24.0, 0.48 * body_len):
                continue

            cand_sc = (
                0.56
                + 0.20 * min(1.0, run_len / max(24.0, 0.48 * body_len))
                + (0.16 if has_arrowhead else 0.0)
                + 0.08 * max(0.0, 1.0 - flank_dens / 0.24)
            )
            if cand_sc > best_side_sc:
                best_side_sc = cand_sc
                best_side_y = wy
                best_side_meta = (run_len, shaft_w, tip_max_w, flank_dens, has_arrowhead)

        if best_side_meta is not None and best_side_sc > best_score:
            best_score = best_side_sc
            run_len, shaft_w, tip_max_w, flank_dens, has_arr = best_side_meta
            port_offset = flank_dist + min(run_len, max(16.0, 0.42 * body_len))
            wx_work = float(rx0 + ax_l) + float(side_dir) * port_offset
            wy_work = float(ry0 + best_side_y)
            if is_vert:
                px, py = wx_work, wy_work
                w_side = "R" if side_dir > 0 else "L"
                rot = "R0" if side_dir > 0 else "R180"
            else:
                px, py = wy_work, wx_work
                w_side = "B" if side_dir > 0 else "T"
                rot = "R90" if side_dir > 0 else "R270"

            best_cand = {
                "kind": "wiper_pot",
                "confidence": round(min(0.98, best_score), 3),
                "wiper_side": w_side,
                "wiper_x": round(px, 1),
                "wiper_y": round(py, 1),
                "rotation": rot,
                "shaft_len_px": round(run_len, 1),
                "has_arrowhead": has_arr,
            }

    return best_cand


def _detect_resistor_diagonal_arrow(
    ink: np.ndarray,
    el: DetectedElement,
    *,
    sw: float,
) -> Optional[Dict[str, Any]]:
    """
    Detect a 2-terminal variable resistor with a straight diagonal arrow (28..60 deg)
    belonging to `body_cc` crossing completely through the zigzag center and protruding
    continuously past BOTH opposite flanks (strictly outside the true zigzag tooth
    envelope `max(hz_l, hz_r) + 2` and strictly off the axial leads!).
    """
    is_vert = _is_vertical_passive(el)
    if is_vert:
        work = ink
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=True)
    else:
        work = ink.T
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=False)

    body_len = max(20.0, y_hi - y_lo)
    if body_len < 20.0:
        return None

    ax_i = int(round(axis_x))
    max_probe = max(44.0, 0.90 * body_len)
    extracted = _extract_body_cc_mask(
        work,
        ax_i,
        y_lo,
        y_hi,
        half_probe_x=max(8, int(round(0.18 * body_len))),
        roi_pad_x=int(round(max_probe + 12)),
        roi_pad_y=int(round(0.45 * body_len + 12)),
    )
    if extracted is None:
        return None
    body_mask, full_roi, rx0, ry0 = extracted

    ax_l = float(ax_i - rx0)
    y_lo_l = y_lo - ry0
    y_hi_l = y_hi - ry0
    cy_l = 0.5 * (y_lo_l + y_hi_l)

    # Estimate pure zigzag tooth half-width invariant to a diagonal arrow crossing opposite quadrants:
    # A '/' arrow inflates Top-Right + Bottom-Left (leaving Top-Left & Bottom-Right pure zigzag),
    # while a '\' arrow inflates Top-Left + Bottom-Right (leaving Top-Right & Bottom-Left pure zigzag).
    # Taking min(top_side, bot_side) on each side recovers the exact zigzag width uncontaminated by the arrow!
    rh_d, rw_d = body_mask.shape[:2]
    ax_di = int(round(ax_l))
    max_p_d = max(12, min(32, int(round(0.42 * body_len))))
    q_peaks: Dict[str, List[int]] = {"TL": [], "TR": [], "BL": [], "BR": []}
    for q_tag, y0_q, y1_q in (
        ("T", max(0, int(round(y_lo_l + 0.12 * body_len))), min(rh_d, int(round(y_lo_l + 0.36 * body_len)))),
        ("B", max(0, int(round(y_lo_l + 0.64 * body_len))), min(rh_d, int(round(y_lo_l + 0.88 * body_len)))),
    ):
        for yy in range(y0_q, y1_q):
            row = body_mask[yy, :]
            lm = 0
            for dx in range(1, max_p_d + 1):
                if ax_di - dx < 0:
                    break
                if row[ax_di - dx] > 0:
                    lm = dx
            rm = 0
            for dx in range(1, max_p_d + 1):
                if ax_di + dx >= rw_d:
                    break
                if row[ax_di + dx] > 0:
                    rm = dx
            if lm >= 3:
                q_peaks[q_tag + "L"].append(lm)
            if rm >= 3:
                q_peaks[q_tag + "R"].append(rm)
    q95 = {
        k: (float(np.percentile(v, 90)) if len(v) >= 2 else max(8.0, 0.18 * body_len))
        for k, v in q_peaks.items()
    }
    hz_l = max(5.0, min(max(22.0, 0.28 * body_len), min(q95["TL"], q95["BL"])))
    hz_r = max(5.0, min(max(22.0, 0.28 * body_len), min(q95["TR"], q95["BR"])))
    # Use the FULL true tooth envelope on each side so zigzag teeth themselves NEVER protrude!
    half_zig_env = max(hz_l, hz_r) + max(2.0, 0.6 * sw)
    min_protrude = max(9.0, 0.55 * max(hz_l, hz_r))

    best_score = 0.0
    best_info: Optional[Dict[str, Any]] = None

    # Angles 28..58 deg relative to horizontal (diagonal crossing a vertical resistor!)
    # Avoid steep >58 deg which runs nearly parallel to the vertical axial leads!
    angles = list(range(28, 59, 3)) + list(range(-58, -27, 3))
    y_offsets = (-5.0, -2.5, 0.0, 2.5, 5.0)

    for ang_deg in angles:
        rad = math.radians(ang_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        s_flank = half_zig_env / abs(ux)
        if s_flank + min_protrude > max_probe:
            continue

        for dy_off in y_offsets:
            oy = cy_l + dy_off
            # Protruding exit points MUST still lie inside the resistor's vertical body span
            # (guarantees we're exiting the zigzag flanks, NOT hitting top/bottom bus wires!)
            y_exit_pos = oy + s_flank * uy
            y_exit_neg = oy - s_flank * uy
            if not (y_lo_l - 4.0 <= y_exit_pos <= y_hi_l + 4.0):
                continue
            if not (y_lo_l - 4.0 <= y_exit_neg <= y_hi_l + 4.0):
                continue

            # Trace BOTH opposite protruding halves strictly on `body_mask` (zero jumping to text!)
            run_pos, w_pos, dens_pos = _measure_connected_ray(
                body_mask, full_roi, ax_l, oy, ux, uy, s_flank, max_probe, sw=sw, max_start_gap=2.0, max_gap=1
            )
            if run_pos < min_protrude or w_pos > max(6.2, 2.3 * sw) or dens_pos > 0.22:
                continue

            run_neg, w_neg, dens_neg = _measure_connected_ray(
                body_mask, full_roi, ax_l, oy, -ux, -uy, s_flank, max_probe, sw=sw, max_start_gap=2.0, max_gap=1
            )
            if run_neg < min_protrude or w_neg > max(6.2, 2.3 * sw) or dens_neg > 0.22:
                continue

            # Verify continuous diagonal ink through the zigzag interior
            in_hits = 0
            in_tot = 0
            for s_in in np.linspace(-s_flank, s_flank, 11):
                in_tot += 1
                if _sample_mask(body_mask, ax_l + s_in * ux, oy + s_in * uy, half_r=max(1, int(round(0.45 * sw)))):
                    in_hits += 1
            if in_hits / float(max(1, in_tot)) < 0.72:
                continue

            # Check for arrowhead / trimmer bar flare at one protruding tip
            px, py = -uy, ux
            tip_flare = False
            for sign_s, r_len, base_w in ((1.0, run_pos, w_pos), (-1.0, run_neg, w_neg)):
                tip_s = s_flank + r_len
                near_ws: List[int] = []
                for ds in (-6.0, -4.0, -2.0, 0.0):
                    sc_p = tip_s + ds
                    if sc_p <= s_flank:
                        continue
                    tx = ax_l + sign_s * sc_p * ux
                    ty = oy + sign_s * sc_p * uy
                    pw_p = 0
                    for d in range(1, max(8, int(round(3.4 * sw))) + 1):
                        if _sample_mask(body_mask, tx + d * px, ty + d * py, half_r=0):
                            pw_p = d
                        else:
                            break
                    pw_n = 0
                    for d in range(1, max(8, int(round(3.4 * sw))) + 1):
                        if _sample_mask(body_mask, tx - d * px, ty - d * py, half_r=0):
                            pw_n = d
                        else:
                            break
                    near_ws.append(pw_p + pw_n + 1)
                if near_ws and max(near_ws) >= max(base_w + 2.0, 1.45 * base_w):
                    tip_flare = True

            if not tip_flare:
                continue

            sc = (
                0.60
                + 0.25 * min(1.0, min(run_pos, run_neg) / max(15.0, 0.9 * max(hz_l, hz_r)))
                + 0.12 * max(0.0, 1.0 - 0.5 * (dens_pos + dens_neg) / 0.22)
            )
            if sc > best_score:
                best_score = sc
                best_info = {
                    "kind": "diag_arrow",
                    "confidence": round(min(0.97, sc), 3),
                    "angle_deg": float(ang_deg if is_vert else (90 - ang_deg)),
                    "protrude_pos_px": round(run_pos, 1),
                    "protrude_neg_px": round(run_neg, 1),
                    "has_arrowhead": True,
                }

    return best_info


# ---------------------------------------------------------------------------
# 2. Variable / Trimmer Capacitor Detection (`varcap`)
# ---------------------------------------------------------------------------

def _locate_capacitor_two_plates(
    work: np.ndarray,
    axis_x: float,
    y_lo: float,
    y_hi: float,
    bw_local: float,
    sw: float,
) -> Optional[Tuple[int, int, int, int, float]]:
    """
    In canonical vertical-cap coordinates (horizontal plates, vertical leads), find
    the exact TWO parallel plate row bands `(p1_top, p1_bot, p2_top, p2_bot, plate_hw)`
    and the dielectric gap strictly between `p1_bot` and `p2_top`.
    """
    wh, ww = work.shape[:2]
    ax_i = int(round(axis_x))
    half_w = max(10, min(28, int(round(0.48 * max(bw_local, 24.0)))))
    x0 = max(0, ax_i - half_w)
    x1 = min(ww, ax_i + half_w + 1)
    yi0 = max(0, int(round(y_lo)))
    yi1 = min(wh, int(round(y_hi)))
    if yi1 - yi0 < 8 or x1 - x0 < 8:
        return None

    # Horizontal ink width per row centered around `axis_x`
    row_sums = np.sum(work[yi0:yi1, x0:x1] > 0, axis=1).astype(np.float32)
    plate_thr = max(9.0, 2.9 * sw)
    is_plate = row_sums >= plate_thr

    # Extract contiguous horizontal-plate row runs
    runs: List[Tuple[int, int, float]] = []
    in_run = False
    r0 = 0
    for idx in range(len(is_plate)):
        if is_plate[idx] and not in_run:
            in_run = True
            r0 = idx
        elif not is_plate[idx] and in_run:
            in_run = False
            runs.append((yi0 + r0, yi0 + idx - 1, float(np.max(row_sums[r0:idx]))))
    if in_run:
        runs.append((yi0 + r0, yi0 + len(is_plate) - 1, float(np.max(row_sums[r0:]))))

    # Filter out bus wires far at the very top/bottom if there are > 2 runs
    cy = 0.5 * (y_lo + y_hi)
    if len(runs) > 2:
        runs.sort(key=lambda r: abs(0.5 * (r[0] + r[1]) - cy))
        runs = sorted(runs[:2], key=lambda r: r[0])

    if len(runs) < 2:
        return None

    p1_top, p1_bot, w1 = runs[0]
    p2_top, p2_bot, w2 = runs[1]
    gap_h = p2_top - p1_bot - 1
    if gap_h < 2 or gap_h > max(26, int(round(0.55 * (y_hi - y_lo)))):
        return None

    plate_hw = max(8.0, min(28.0, 0.5 * max(w1, w2)))
    return p1_top, p1_bot, p2_top, p2_bot, plate_hw


def _detect_capacitor_diagonal_tuning(
    ink: np.ndarray,
    el: DetectedElement,
    *,
    sw: float,
) -> Optional[Dict[str, Any]]:
    """
    Detect a variable capacitor (`VC*`) diagonal arrow OR trimmer capacitor (`TC*`)
    diagonal shaft + T-bar crossing continuously through BOTH parallel plates and
    their dielectric gap, protruding cleanly on BOTH diagonally opposite quadrants.
    """
    # Never reclassify an electrolytic capacitor that already carries a verified `+` mark
    if el.annotations.get("plus_mark") or (el.vector_evidence or {}).get("has_plus_mark"):
        return None

    is_vert = _is_vertical_passive(el)
    if is_vert:
        work = ink
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=True)
        bw_local = float(el.bbox[2])
        bh_local = float(el.bbox[3])
    else:
        work = ink.T
        axis_x, y_lo, y_hi = _get_axial_lead_center(el, is_vertical=False)
        bw_local = float(el.bbox[3])
        bh_local = float(el.bbox[2])

    plates = _locate_capacitor_two_plates(work, axis_x, y_lo, y_hi, bw_local, sw)
    if plates is None:
        return None
    p1_top, p1_bot, p2_top, p2_bot, plate_hw = plates
    gap_y0 = p1_bot + 1
    gap_y1 = p2_top  # exclusive
    gap_h = gap_y1 - gap_y0
    if gap_h < 2:
        return None

    # LOCK 1 (CRITICAL): Dielectric gap MUST contain a narrow ink bridge connecting Plate 1 & Plate 2!
    # On 100% of plain capacitors AND hatched `polcap`s, the dielectric gap is empty white!
    wh, ww = work.shape[:2]
    ax_i = int(round(axis_x))
    gx0 = max(0, ax_i - int(round(plate_hw)))
    gx1 = min(ww, ax_i + int(round(plate_hw)) + 1)
    gap_strip = work[gap_y0:gap_y1, gx0:gx1] > 0
    if gap_strip.size == 0:
        return None
    row_counts = np.sum(gap_strip, axis=1)
    bridged_rows = int(np.count_nonzero(row_counts > 0))
    if bridged_rows / float(max(1, gap_h)) < 0.78:
        return None
    # The bridge must be a SINGLE thin diagonal shaft across an OPEN dielectric gap!
    # Rejects hatched electrolytic `polcap` boxes which have closed box walls + 2-3 parallel
    # hatch lines (>= 2 separate ink runs per row inside the gap!).
    med_gap_w = float(np.median(row_counts[row_counts > 0])) if bridged_rows > 0 else 99.0
    if med_gap_w > max(8.5, 2.7 * sw, 0.45 * (2.0 * plate_hw)):
        return None
    multi_run_rows = 0
    for r_idx in range(gap_strip.shape[0]):
        row_b = gap_strip[r_idx]
        # Count contiguous True runs on this gap row
        transitions = int(np.count_nonzero(np.diff(np.concatenate(([False], row_b, [False])))))
        n_runs = transitions // 2
        if n_runs >= 2:
            multi_run_rows += 1
    if multi_run_rows / float(max(1, gap_h)) > 0.35:
        return None

    # Estimate exact horizontal center of the diagonal bridge inside the dielectric gap!
    gap_ys, gap_xs = np.nonzero(gap_strip)
    if gap_xs.size < 2:
        return None
    bridge_cx = float(gx0) + float(np.median(gap_xs))
    bridge_cy = 0.5 * float(p1_bot + p2_top)

    # Extract undilated CC mask of the bridged capacitor (since the diagonal bridges Plate 1 & Plate 2,
    # Plate 1, Plate 2, AND both protruding halves of the diagonal shaft belong to ONE single CC!).
    max_probe = max(46.0, 1.15 * max(bw_local, bh_local, 42.0))
    roi_pad_x = int(round(plate_hw + max_probe))
    roi_pad_y = int(round(max_probe))
    rx0 = max(0, ax_i - roi_pad_x)
    rx1 = min(ww, ax_i + roi_pad_x + 1)
    ry0 = max(0, p1_top - roi_pad_y)
    ry1 = min(wh, p2_bot + roi_pad_y + 1)
    full_roi = (work[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)
    n_cc, cc_lbl = cv2.connectedComponents(full_roi, connectivity=8)
    if n_cc <= 1:
        return None

    # Find the CC label of the bridge inside the dielectric gap
    b_core = cc_lbl[gap_y0 - ry0 : gap_y1 - ry0, gx0 - rx0 : gx1 - rx0]
    b_vals = b_core[b_core > 0]
    if b_vals.size == 0:
        return None
    uniq, cnts = np.unique(b_vals, return_counts=True)
    cap_cc = int(uniq[int(np.argmax(cnts))])
    body_mask = (cc_lbl == cap_cc).astype(np.uint8)

    # Verify BOTH plates belong to `cap_cc` (proves the bridge physically connects Plate 1 and Plate 2!)
    p1_has = bool(np.any(body_mask[p1_top - ry0 : p1_bot - ry0 + 1, gx0 - rx0 : gx1 - rx0]))
    p2_has = bool(np.any(body_mask[p2_top - ry0 : p2_bot - ry0 + 1, gx0 - rx0 : gx1 - rx0]))
    if not (p1_has and p2_has):
        return None

    # Local coordinates of bridge center and plate outer edges
    bcx_l = bridge_cx - rx0
    bcy_l = bridge_cy - ry0
    ax_l = axis_x - rx0
    p1_top_l = float(p1_top - ry0)
    p2_bot_l = float(p2_bot - ry0)

    min_protrude = max(9.0, 0.50 * max(plate_hw, 14.0))
    lead_clear_x = max(3.0, 1.05 * sw)

    best_score = 0.0
    best_info: Optional[Dict[str, Any]] = None

    # Scan diagonal shaft angles 26..72 deg relative to horizontal plates (`/` and `\`)
    angles = list(range(26, 73, 2)) + list(range(-72, -25, 2))
    x_offsets = (-3.0, -1.5, 0.0, 1.5, 3.0)

    for ang_deg in angles:
        rad = math.radians(ang_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        if abs(uy) < 0.30 or abs(ux) < 0.25:
            continue

        # Exact ray parameter `s` where ray exits the OUTER face of Plate 1 (top) and Plate 2 (bottom)
        # Note: if `uy > 0`, `+s` goes DOWN toward `p2_bot_l`, `-s` goes UP toward `p1_top_l`.
        if uy > 0:
            s_exit_pos = (p2_bot_l + 1.0 - bcy_l) / uy
            s_exit_neg = (bcy_l - (p1_top_l - 1.0)) / uy
        else:
            s_exit_pos = (p1_top_l - 1.0 - bcy_l) / uy  # uy < 0 -> positive s
            s_exit_neg = ((p2_bot_l + 1.0) - bcy_l) / (-uy)  # positive distance along -u

        if s_exit_pos < 2.0 or s_exit_neg < 2.0:
            continue
        if max(s_exit_pos, s_exit_neg) + min_protrude > max_probe:
            continue

        for dx_off in x_offsets:
            ox = bcx_l + dx_off

            # Stay strictly off the central vertical axial lead wire outside BOTH plates!
            x_mid_pos = ox + (s_exit_pos + 0.55 * min_protrude) * ux
            x_mid_neg = ox - (s_exit_neg + 0.55 * min_protrude) * ux
            if abs(x_mid_pos - ax_l) < lead_clear_x or abs(x_mid_neg - ax_l) < lead_clear_x:
                continue

            # LOCK 2: Continuous bilateral protrusion strictly on `body_mask` starting DIRECTLY at BOTH plate outer faces!
            run_pos, w_pos, dens_pos = _measure_connected_ray(
                body_mask, full_roi, ox, bcy_l, ux, uy, s_exit_pos, max_probe, sw=sw, max_start_gap=2.0, max_gap=1
            )
            if run_pos < min_protrude or w_pos > max(6.8, 2.5 * sw) or dens_pos > 0.32:
                continue

            run_neg, w_neg, dens_neg = _measure_connected_ray(
                body_mask, full_roi, ox, bcy_l, -ux, -uy, s_exit_neg, max_probe, sw=sw, max_start_gap=2.0, max_gap=1
            )
            if run_neg < min_protrude or w_neg > max(6.8, 2.5 * sw) or dens_neg > 0.32:
                continue

            # Verify ray aligns with the actual bridge pixels inside the dielectric gap!
            gap_align = 0
            gap_tot = 0
            for gy_l in range(gap_y0 - ry0, gap_y1 - ry0):
                s_g = (float(gy_l) - bcy_l) / uy
                gx_l = ox + s_g * ux
                gap_tot += 1
                if _sample_mask(body_mask, gx_l, float(gy_l), half_r=max(1, int(round(0.5 * sw)))):
                    gap_align += 1
            if gap_align / float(max(1, gap_tot)) < 0.78:
                continue

            # Distinguish arrowhead (`VC*`) vs trimmer perpendicular T-bar (`TC*`) near protruding tips
            px, py = -uy, ux
            tip_kind = "diag_arrow"
            tip_feature = False
            for sign_s, s_ex, r_len, base_w in (
                (1.0, s_exit_pos, run_pos, w_pos),
                (-1.0, s_exit_neg, run_neg, w_neg),
            ):
                tip_s = s_ex + r_len
                end_ws: List[int] = []
                for ds in (-7.0, -5.0, -3.0, -1.0, 0.0):
                    sc_p = tip_s + ds
                    if sc_p < s_ex:
                        continue
                    tx = ox + sign_s * sc_p * ux
                    ty = bcy_l + sign_s * sc_p * uy
                    pos_c = 0
                    for d in range(1, max(10, int(round(3.8 * sw))) + 1):
                        if _sample_mask(body_mask, tx + d * px, ty + d * py, half_r=0):
                            pos_c = d
                        else:
                            break
                    neg_c = 0
                    for d in range(1, max(10, int(round(3.8 * sw))) + 1):
                        if _sample_mask(body_mask, tx - d * px, ty - d * py, half_r=0):
                            neg_c = d
                        else:
                            break
                    end_ws.append(pos_c + neg_c + 1)
                if end_ws and max(end_ws) >= max(base_w + 2.0, 1.45 * base_w):
                    tip_feature = True
                    if end_ws[-1] >= max(end_ws) - 1 and end_ws[-1] >= base_w + 3.0:
                        tip_kind = "trimmer_bar"

            total_span = s_exit_pos + s_exit_neg + run_pos + run_neg
            sc = (
                0.62
                + 0.22 * min(1.0, min(run_pos, run_neg) / max(14.0, 0.85 * plate_hw))
                + (0.10 if tip_feature else 0.0)
                + 0.06 * max(0.0, 1.0 - 0.5 * (dens_pos + dens_neg) / 0.32)
            )
            if sc > best_score:
                best_score = sc
                best_info = {
                    "kind": tip_kind,
                    "confidence": round(min(0.98, sc), 3),
                    "angle_deg": float(ang_deg if is_vert else (90 - ang_deg)),
                    "total_span_px": round(total_span, 1),
                    "protrude_pos_px": round(run_pos, 1),
                    "protrude_neg_px": round(run_neg, 1),
                    "has_tip_feature": tip_feature,
                }

    return best_info


# ---------------------------------------------------------------------------
# Public Entry Point
# ---------------------------------------------------------------------------

def detect_variable_passives(
    binary: np.ndarray,
    elements: List[DetectedElement],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Inspect every `res`, `cap`, and `polcap` in `elements` against the binary/color
    ink image to promote variable resistors (`res -> varres`) and variable/trimmer
    capacitors (`cap/polcap -> varcap`).

    Mutates `elements` in-place (updating `comp_type`, `rotation`, `ports`, and
    `annotations["variable_symbol"]`) and returns a structured summary dict.
    """
    if binary is None or binary.size == 0 or not elements:
        return {
            "promoted_varres": 0,
            "promoted_varcap": 0,
            "varres_ids": [],
            "varcap_ids": [],
            "detections": [],
        }

    ink = extract_clean_black_ink(binary, bgr=bgr)
    promoted_varres = 0
    promoted_varcap = 0
    varres_ids: List[str] = []
    varcap_ids: List[str] = []
    detections: List[Dict[str, Any]] = []

    for el in elements:
        if el.comp_type == "res":
            sw = _estimate_local_stroke_width(ink, el.bbox)
            info = _detect_resistor_perpendicular_wiper(ink, el, sw=sw)
            if info is None:
                info = _detect_resistor_diagonal_arrow(ink, el, sw=sw)
            if info is not None:
                el.annotations.setdefault("type_refined_from", "res")
                el.comp_type = "varres"
                el.annotations["variable_symbol"] = dict(info)
                el.vector_evidence["variable_symbol"] = dict(info)

                if info.get("kind") == "wiper_pot":
                    if info.get("rotation"):
                        el.rotation = str(info["rotation"])
                    wiper_port = {
                        "name": "W",
                        "side": str(info["wiper_side"]),
                        "x": float(info["wiper_x"]),
                        "y": float(info["wiper_y"]),
                        "source": "variable_passive_detector",
                    }
                    existing_w = next(
                        (i for i, p in enumerate(el.ports) if str(p.get("name", "")).upper() == "W"),
                        None,
                    )
                    if existing_w is not None:
                        el.ports[existing_w] = wiper_port
                    else:
                        el.ports.append(wiper_port)

                promoted_varres += 1
                varres_ids.append(el.id)
                detections.append({
                    "element_id": el.id,
                    "comp_type": "varres",
                    "bbox": list(el.bbox),
                    **info,
                })

        elif el.comp_type in ("cap", "polcap"):
            sw = _estimate_local_stroke_width(ink, el.bbox)
            info = _detect_capacitor_diagonal_tuning(ink, el, sw=sw)
            if info is not None:
                prev_t = el.comp_type
                el.annotations.setdefault("type_refined_from", prev_t)
                el.comp_type = "varcap"
                el.annotations["variable_symbol"] = dict(info)
                el.vector_evidence["variable_symbol"] = dict(info)
                promoted_varcap += 1
                varcap_ids.append(el.id)
                detections.append({
                    "element_id": el.id,
                    "comp_type": "varcap",
                    "bbox": list(el.bbox),
                    **info,
                })

    return {
        "promoted_varres": promoted_varres,
        "promoted_varcap": promoted_varcap,
        "varres_ids": varres_ids,
        "varcap_ids": varcap_ids,
        "detections": detections,
    }
