"""Candidate wire-path verifier enforcing the 4 anti-false-short invariants.

Layer 1a/2 of ``backend.recognition.wires``: depends strictly on ``schema`` + numpy/math.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from .schema import WireCostField, lat_to_px, px_to_lat


# ---------------------------------------------------------------------------
# Grayscale & Collinear Wire Support Probes
# ---------------------------------------------------------------------------


def _orig_gray_line_continuity(
    raw_dark_px: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    perp_pad: int,
) -> Tuple[float, int]:
    """Measure ``(dark_coverage, max_white_run)`` along ``(x1, y1) -> (x2, y2)`` in ``orig_gray``.

    A genuine wire crossing underneath an erased OCR text box retains continuous dark
    pixels in the original un-erased scan (``coverage >= 0.72``, ``max_white_run <= 2*stroke_w``),
    whereas jumping through text glyphs hits white inter-character paper gaps.
    """
    h, w = raw_dark_px.shape[:2]
    is_h = abs(x2 - x1) >= abs(y2 - y1)
    n_st = max(2, int(round(math.hypot(x2 - x1, y2 - y1))) + 1)
    hits = 0
    cur_w = 0
    max_w = 0
    for k in range(n_st):
        t = k / float(n_st - 1)
        xi = max(0, min(w - 1, int(round(x1 + (x2 - x1) * t))))
        yi = max(0, min(h - 1, int(round(y1 + (y2 - y1) * t))))
        if is_h:
            val = float(np.max(raw_dark_px[max(0, yi - perp_pad) : min(h, yi + perp_pad + 1), xi]))
        else:
            val = float(np.max(raw_dark_px[yi, max(0, xi - perp_pad) : min(w, xi + perp_pad + 1)]))
        if val >= 0.25:
            hits += 1
            cur_w = 0
        else:
            cur_w += 1
            if cur_w > max_w:
                max_w = cur_w
    return hits / float(n_st), max_w


def _has_collinear_wire_support(
    ink_px: Optional[np.ndarray],
    x: int,
    y: int,
    dx: int,
    dy: int,
    span_px: int,
    perp_pad: int,
    h: int,
    w: int,
    min_val: float = 0.25,
) -> bool:
    """Return True if solid/faint wire ink extends along ``(dx, dy)`` for ``span_px`` from ``(x, y)``."""
    if ink_px is None or span_px <= 0:
        return False
    hits = 0
    total = 0
    for k in range(1, span_px + 1):
        px = x + dx * k
        py = y + dy * k
        if not (0 <= px < w and 0 <= py < h):
            break
        total += 1
        if dy == 0:
            if float(np.max(ink_px[max(0, py - perp_pad) : min(h, py + perp_pad + 1), px])) >= min_val:
                hits += 1
        else:
            if float(np.max(ink_px[py, max(0, px - perp_pad) : min(w, px + perp_pad + 1)])) >= min_val:
                hits += 1
    return total >= max(3, span_px // 2) and (hits / float(max(1, total))) >= 0.62


# ---------------------------------------------------------------------------
# Individual Anti-False-Short Invariant Checks
# ---------------------------------------------------------------------------


def _check_seam_continuity(
    cells: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    stroke_w: float,
    endpoint_is_pin: Tuple[bool, bool],
    endpoint_sides: Tuple[Optional[str], Optional[str]],
) -> bool:
    """Invariant 1a: block stepping across >=1px white lattice seams unless collinearly
    anchored (or a 1px anti-alias pinch at a genuine 90-degree L-corner).
    """
    if len(cells) < 2 or (cf.seam_h_cost is None and cf.seam_v_cost is None):
        return True
    h, w = cf.origin_hw
    stride = cf.stride
    ink_px = cf.ink_px
    raw_dark_px_seam = cf.raw_dark_px
    seam_span = max(7, int(round(stroke_w * 2.5)))
    seam_perp = max(1, int(round(stroke_w * 0.50)))

    for k_s in range(len(cells) - 1):
        r0, c0, _ = cells[k_s]
        r1, c1, _ = cells[k_s + 1]
        if cf.text_mask_lat[r0, c0] or cf.text_mask_lat[r1, c1]:
            continue
        sc_val = 0.0
        if r0 == r1 and abs(c1 - c0) == 1 and cf.seam_h_cost is not None:
            sc_val = float(cf.seam_h_cost[r0, min(c0, c1)])
        elif c0 == c1 and abs(r1 - r0) == 1 and cf.seam_v_cost is not None:
            sc_val = float(cf.seam_v_cost[min(r0, r1), c0])
        if not (sc_val >= 4.0 and cf.ink_support[r0, c0] >= 0.70 and cf.ink_support[r1, c1] >= 0.70):
            continue

        if sc_val >= 20.0 and raw_dark_px_seam is not None:
            if r0 == r1:
                xb_s = min(c0, c1) * stride + stride
                yb0, yb1 = max(0, r0 * stride - 1), min(h, (r0 + 1) * stride + 1)
                xs_lo, xs_hi = max(0, xb_s - 2), min(w, xb_s + 2)
                if xs_hi > xs_lo and yb1 > yb0:
                    col_max = np.max(raw_dark_px_seam[yb0:yb1, xs_lo:xs_hi], axis=0)
                    if int(np.sum(col_max < 0.14)) >= 2:
                        return False
            else:
                yb_s = min(r0, r1) * stride + stride
                xb0, xb1 = max(0, c0 * stride - 1), min(w, (c0 + 1) * stride + 1)
                ys_lo, ys_hi = max(0, yb_s - 2), min(h, yb_s + 2)
                if ys_hi > ys_lo and xb1 > xb0:
                    row_max = np.max(raw_dark_px_seam[ys_lo:ys_hi, xb0:xb1], axis=1)
                    if int(np.sum(row_max < 0.14)) >= 2:
                        return False

        x_a, y_a = lat_to_px(r0, c0, stride, h, w)
        x_b, y_b = lat_to_px(r1, c1, stride, h, w)
        dx_s = 1 if c1 > c0 else (-1 if c1 < c0 else 0)
        dy_s = 1 if r1 > r0 else (-1 if r1 < r0 else 0)
        pin0_s = k_s <= 1 and endpoint_is_pin[0] and (
            (dx_s != 0 and endpoint_sides[0] in ("L", "R"))
            or (dy_s != 0 and endpoint_sides[0] in ("T", "B"))
        )
        pin1_s = k_s >= len(cells) - 2 and endpoint_is_pin[1] and (
            (dx_s != 0 and endpoint_sides[1] in ("L", "R"))
            or (dy_s != 0 and endpoint_sides[1] in ("T", "B"))
        )
        ok_s0 = pin0_s or _has_collinear_wire_support(
            ink_px, int(round(x_a)), int(round(y_a)), -dx_s, -dy_s, seam_span, seam_perp, h, w, min_val=0.70
        )
        ok_s1 = pin1_s or _has_collinear_wire_support(
            ink_px, int(round(x_b)), int(round(y_b)), dx_s, dy_s, seam_span, seam_perp, h, w, min_val=0.70
        )
        if not (ok_s0 and ok_s1):
            corner_ok = False
            if ok_s1 and (not ok_s0):
                for off_k in (1, 2):
                    if k_s - off_k < 0:
                        break
                    r_cur_c, c_cur_c, _ = cells[k_s - off_k + 1]
                    rp, cp, _ = cells[k_s - off_k]
                    in_dx = 1 if cp > c_cur_c else (-1 if cp < c_cur_c else 0)
                    in_dy = 1 if rp > r_cur_c else (-1 if rp < r_cur_c else 0)
                    if (in_dx != 0) != (dx_s != 0) and (in_dy != 0) != (dy_s != 0):
                        xc_a, yc_a = lat_to_px(r_cur_c, c_cur_c, stride, h, w)
                        if _has_collinear_wire_support(
                            ink_px,
                            int(round(xc_a)),
                            int(round(yc_a)),
                            in_dx,
                            in_dy,
                            seam_span,
                            seam_perp,
                            h,
                            w,
                            min_val=0.70,
                        ):
                            corner_ok = True
                            break
            elif ok_s0 and (not ok_s1):
                for off_k in (1, 2):
                    if k_s + 1 + off_k >= len(cells):
                        break
                    r_cur_c, c_cur_c, _ = cells[k_s + off_k]
                    rn, cn, _ = cells[k_s + 1 + off_k]
                    out_dx = 1 if cn > c_cur_c else (-1 if cn < c_cur_c else 0)
                    out_dy = 1 if rn > r_cur_c else (-1 if rn < r_cur_c else 0)
                    if (out_dx != 0) != (dx_s != 0) and (out_dy != 0) != (dy_s != 0):
                        xc_b, yc_b = lat_to_px(r_cur_c, c_cur_c, stride, h, w)
                        if _has_collinear_wire_support(
                            ink_px,
                            int(round(xc_b)),
                            int(round(yc_b)),
                            out_dx,
                            out_dy,
                            seam_span,
                            seam_perp,
                            h,
                            w,
                            min_val=0.70,
                        ):
                            corner_ok = True
                            break
            if not corner_ok:
                return False
    return True


def _check_crossing_armpit_guard(
    cells: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    stroke_w: float,
) -> bool:
    """Invariant 4c: prevent bare-crossing-zone armpit corner-cutting."""
    if not cf.crossing_zones or len(cells) < 3:
        return True
    h, w = cf.origin_hw
    stride = cf.stride
    armpit_r_pad = max(4, int(round(1.8 * stroke_w)))
    for cx_z, cy_z, rx_z, ry_z in cf.crossing_zones:
        hx_lo, hx_hi = cx_z - rx_z - armpit_r_pad, cx_z + rx_z + armpit_r_pad
        hy_lo, hy_hi = cy_z - ry_z - armpit_r_pad, cy_z + ry_z + armpit_r_pad
        in_idxs: List[int] = []
        for idx_p, (r, c, _) in enumerate(cells):
            px_p, py_p = lat_to_px(r, c, stride, h, w)
            if hx_lo <= px_p <= hx_hi and hy_lo <= py_p <= hy_hi:
                in_idxs.append(idx_p)
        if len(in_idxs) >= 2:
            i0, i1 = in_idxs[0], in_idxs[-1]
            if i0 > 0 and i1 < len(cells) - 1:
                r_a, c_a, _ = cells[max(0, i0 - 2)]
                r_b, c_b, _ = cells[i0]
                r_c, c_c, _ = cells[i1]
                r_d, c_d, _ = cells[min(len(cells) - 1, i1 + 2)]
                dr1, dc1 = r_b - r_a, c_b - c_a
                dr2, dc2 = r_d - r_c, c_d - c_c
                in_is_h = abs(dc1) > abs(dr1)
                in_is_v = abs(dr1) > abs(dc1)
                out_is_h = abs(dc2) > abs(dr2)
                out_is_v = abs(dr2) > abs(dc2)
                if (in_is_h and out_is_v) or (in_is_v and out_is_h):
                    has_halo_cut = any(cf.ink_support[cells[k][0], cells[k][1]] < 0.75 for k in in_idxs)
                    bend_in_core = False
                    for k in in_idxs:
                        if 0 < k < len(cells) - 1:
                            dr_p = cells[k][0] - cells[k - 1][0]
                            dc_p = cells[k][1] - cells[k - 1][1]
                            dr_n = cells[k + 1][0] - cells[k][0]
                            dc_n = cells[k + 1][1] - cells[k][1]
                            if (dr_p == 0) != (dr_n == 0) or (dc_p == 0) != (dc_n == 0):
                                px_b, py_b = lat_to_px(cells[k][0], cells[k][1], stride, h, w)
                                if abs(px_b - cx_z) <= rx_z + stride and abs(py_b - cy_z) <= ry_z + stride:
                                    bend_in_core = True
                                    break
                    if has_halo_cut or bend_in_core:
                        return False
    return True


def _sample_path_pixels(
    cells: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    own_comps: Set[int],
) -> Optional[Tuple[List[Tuple[int, int, int]], List[bool], List[float], List[bool]]]:
    """Sample the polyline at ~1px spacing while enforcing Invariants 4a (foreign body) and 4b (blocked)."""
    h, w = cf.origin_hw
    stride = cf.stride
    ink_px = cf.ink_px
    text_box_px = cf.text_box_px
    blocked_px = cf.blocked_px

    samples: List[Tuple[int, int, int]] = []
    for k in range(len(cells) - 1):
        r0, c0, _ = cells[k]
        r1, c1, _ = cells[k + 1]
        x0, y0 = lat_to_px(r0, c0, stride, h, w)
        x1, y1 = lat_to_px(r1, c1, stride, h, w)
        dr, dc = r1 - r0, c1 - c0
        s_axis = 0 if dr == 0 else (1 if dc == 0 else 2)
        n_st = max(1, int(round(math.hypot(x1 - x0, y1 - y0))))
        for s_i in range(n_st):
            t_f = s_i / float(n_st)
            xi = max(0, min(w - 1, int(round(x0 + (x1 - x0) * t_f))))
            yi = max(0, min(h - 1, int(round(y0 + (y1 - y0) * t_f))))
            samples.append((xi, yi, s_axis))
    xf, yf = lat_to_px(cells[-1][0], cells[-1][1], stride, h, w)
    samples.append(
        (
            max(0, min(w - 1, int(round(xf)))),
            max(0, min(h - 1, int(round(yf)))),
            samples[-1][2] if samples else 0,
        )
    )

    n_samp = len(samples)
    ink_pad = max(1, stride // 2)
    samp_ink = [False] * n_samp
    samp_val = [0.0] * n_samp
    samp_ocr = [False] * n_samp

    for s_idx, (xi, yi, s_axis) in enumerate(samples):
        oc = int(comp_owner[yi, xi])
        if oc >= 0 and oc not in own_comps:
            return None
        if blocked_px is not None and blocked_px[yi, xi]:
            if ink_px is None or ink_px[yi, xi] < 0.5:
                return None

        if ink_px is not None:
            if s_axis == 0:
                val_ink = float(np.max(ink_px[max(0, yi - ink_pad) : min(h, yi + ink_pad + 1), xi]))
            elif s_axis == 1:
                val_ink = float(np.max(ink_px[yi, max(0, xi - ink_pad) : min(w, xi + ink_pad + 1)]))
            else:
                val_ink = float(np.max(ink_px[max(0, yi - 1) : min(h, yi + 2), max(0, xi - 1) : min(w, xi + 2)]))
        else:
            r_s, c_s = px_to_lat(xi, yi, stride, cf.shape[0], cf.shape[1])
            val_ink = float(cf.ink_support[r_s, c_s])

        samp_val[s_idx] = min(1.0, val_ink)
        samp_ink[s_idx] = val_ink >= 0.55
        samp_ocr[s_idx] = bool(text_box_px[yi, xi]) if text_box_px is not None else False

    return samples, samp_ink, samp_val, samp_ocr


def _verify_ocr_gap_run(
    g0: int,
    g1: int,
    n_ocr_in_run: int,
    max_w_sub: int,
    samples: Sequence[Tuple[int, int, int]],
    n_samp: int,
    cf: WireCostField,
    stroke_w: float,
    sw_start: bool,
    sw_end: bool,
    endpoint_is_pin: Tuple[bool, bool],
    endpoint_sides: Tuple[Optional[str], Optional[str]],
    end_trim: int,
    max_ocr_gap: int,
    collinear_span: int,
    perp_pad: int,
) -> bool:
    """Invariant 2: straight, bounded, collinear-anchored OCR text-box bridge with orig_gray proof."""
    h, w = cf.origin_hw
    stride = cf.stride
    ink_px = cf.ink_px
    raw_dark_px = cf.raw_dark_px
    run_len = g1 - g0 + 1

    if n_ocr_in_run > max_ocr_gap:
        return False
    if max_w_sub > max(3, int(round(1.6 * stroke_w))):
        return False

    bridge_axis = samples[(g0 + g1) // 2][2]
    if bridge_axis not in (0, 1):
        return False
    chk_margin = max(3, stride * 2)
    if g0 <= chk_margin and sw_start and not endpoint_is_pin[0]:
        return False
    if g1 >= n_samp - 1 - chk_margin and sw_end and not endpoint_is_pin[1]:
        return False
    if g0 > 0:
        pre_axes = {samples[k][2] for k in range(max(0, g0 - chk_margin), g0)}
        if bridge_axis not in pre_axes or len(pre_axes) >= 2:
            if not (g0 <= end_trim and endpoint_is_pin[0]):
                return False
    if g1 + 1 < n_samp:
        post_axes = {samples[k][2] for k in range(g1 + 1, min(n_samp, g1 + 1 + chk_margin))}
        if bridge_axis not in post_axes or len(post_axes) >= 2:
            if not (g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1]):
                return False

    x_s, y_s, _ = samples[max(0, g0 - 1)]
    x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
    dx_tot = x_e - x_s
    dy_tot = y_e - y_s
    abs_dx, abs_dy = abs(dx_tot), abs(dy_tot)
    max_drift = max(2, stride)
    if abs_dx >= abs_dy:
        if abs_dy > max_drift or abs_dx < 2:
            return False
        if any(abs(samples[k][1] - 0.5 * (y_s + y_e)) > max_drift for k in range(g0, g1 + 1)):
            return False
        dir_x = 1 if dx_tot > 0 else -1
        pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("L", "R")
        pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("L", "R")
        ok_entry = pin0_ok or _has_collinear_wire_support(
            ink_px, x_s, y_s, -dir_x, 0, collinear_span, perp_pad, h, w
        )
        ok_exit = pin1_ok or _has_collinear_wire_support(
            ink_px, x_e, y_e, dir_x, 0, collinear_span, perp_pad, h, w
        )
        if not (ok_entry and ok_exit):
            return False
    else:
        if abs_dx > max_drift or abs_dy < 2:
            return False
        if any(abs(samples[k][0] - 0.5 * (x_s + x_e)) > max_drift for k in range(g0, g1 + 1)):
            return False
        dir_y = 1 if dy_tot > 0 else -1
        pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("T", "B")
        pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("T", "B")
        ok_entry = pin0_ok or _has_collinear_wire_support(
            ink_px, x_s, y_s, 0, -dir_y, collinear_span, perp_pad, h, w
        )
        ok_exit = pin1_ok or _has_collinear_wire_support(
            ink_px, x_e, y_e, 0, dir_y, collinear_span, perp_pad, h, w
        )
        if not (ok_entry and ok_exit):
            return False

    if raw_dark_px is not None and run_len >= 5:
        orig_cov, orig_max_w = _orig_gray_line_continuity(
            raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=max(1, int(round(0.45 * stroke_w)))
        )
        if orig_cov < 0.78 or orig_max_w > max(3, int(round(1.35 * stroke_w))):
            return False
    return True


def _verify_white_fade_run(
    g0: int,
    g1: int,
    samples: Sequence[Tuple[int, int, int]],
    n_samp: int,
    cf: WireCostField,
    stroke_w: float,
    sw_start: bool,
    sw_end: bool,
    allow_ocr_bridge: bool,
    max_fade_gap: int,
    endpoint_is_pin: Tuple[bool, bool],
    endpoint_sides: Tuple[Optional[str], Optional[str]],
    end_trim: int,
    collinear_span: int,
    perp_pad: int,
) -> bool:
    """Invariant 1b: bounded straight white fade gap outside OCR boxes."""
    h, w = cf.origin_hw
    stride = cf.stride
    ink_px = cf.ink_px
    raw_dark_px = cf.raw_dark_px
    run_len = g1 - g0 + 1

    if run_len > max_fade_gap:
        return False
    if run_len < 3:
        return True

    x_s, y_s, _ = samples[max(0, g0 - 1)]
    x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
    dx_tot = x_e - x_s
    dy_tot = y_e - y_s
    abs_dx, abs_dy = abs(dx_tot), abs(dy_tot)
    drift_lim = max(2, stride)
    if min(abs_dx, abs_dy) > drift_lim:
        return False

    tiny_tee_gap = max(3, int(round(1.0 * stroke_w)))
    gap_axis = samples[(g0 + g1) // 2][2]
    pre_straight = g0 < 2 or all(samples[k][2] == gap_axis for k in range(max(0, g0 - 3), g0))
    post_straight = g1 >= n_samp - 2 or all(
        samples[k][2] == gap_axis for k in range(g1 + 1, min(n_samp, g1 + 4))
    )
    if abs_dx >= abs_dy and abs_dx >= 2:
        dir_x = 1 if dx_tot > 0 else -1
        pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("L", "R")
        pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("L", "R")
        ok_a = pin0_ok or _has_collinear_wire_support(
            ink_px, x_s, y_s, -dir_x, 0, max(4, collinear_span - 1), perp_pad, h, w
        )
        ok_b = pin1_ok or _has_collinear_wire_support(
            ink_px, x_e, y_e, dir_x, 0, max(4, collinear_span - 1), perp_pad, h, w
        )
        if not (ok_a and ok_b):
            tee_ok = (
                run_len <= tiny_tee_gap
                and not (sw_start and sw_end)
                and ((ok_a and pre_straight) or (ok_b and post_straight))
            )
            if not tee_ok:
                return False
    elif abs_dy > abs_dx and abs_dy >= 2:
        dir_y = 1 if dy_tot > 0 else -1
        pin0_ok = g0 <= end_trim and endpoint_is_pin[0] and endpoint_sides[0] in ("T", "B")
        pin1_ok = g1 >= n_samp - 1 - end_trim and endpoint_is_pin[1] and endpoint_sides[1] in ("T", "B")
        ok_a = pin0_ok or _has_collinear_wire_support(
            ink_px, x_s, y_s, 0, -dir_y, max(4, collinear_span - 1), perp_pad, h, w
        )
        ok_b = pin1_ok or _has_collinear_wire_support(
            ink_px, x_e, y_e, 0, dir_y, max(4, collinear_span - 1), perp_pad, h, w
        )
        if not (ok_a and ok_b):
            tee_ok = (
                run_len <= tiny_tee_gap
                and not (sw_start and sw_end)
                and ((ok_a and pre_straight) or (ok_b and post_straight))
            )
            if not tee_ok:
                return False

    if allow_ocr_bridge and raw_dark_px is not None and run_len >= 4:
        has_empty_lat = any(
            cf.ink_support[px_to_lat(samples[k][0], samples[k][1], stride, cf.shape[0], cf.shape[1])] < 0.25
            for k in range(g0, g1 + 1)
        )
        if has_empty_lat:
            orig_cov, orig_max_w = _orig_gray_line_continuity(raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=1)
            if orig_max_w >= 5 or (orig_max_w >= 4 and orig_cov < 0.25):
                return False
            if run_len > max(5, int(round(2.0 * stroke_w))) and orig_cov < 0.35:
                return False
    return True


# ---------------------------------------------------------------------------
# Public Candidate Path Verifier
# ---------------------------------------------------------------------------


def _verify_candidate_path(
    rcl_path: Sequence[Tuple[int, int, int]],
    cf: WireCostField,
    comp_owner: np.ndarray,
    own_comps: Set[int],
    stroke_w: float,
    *,
    allow_ocr_bridge: bool,
    max_fade_gap: int,
    min_support: float = 0.55,
    endpoint_is_pin: Tuple[bool, bool] = (False, False),
    endpoint_sides: Tuple[Optional[str], Optional[str]] = (None, None),
) -> bool:
    """Enforce the 4 strict anti-false-short invariants on a reconstructed candidate path.

    1. Max consecutive non-ink gap outside OCR boxes ``<= max_fade_gap``, strictly straight
       (zero mid-air turns) and collinear-ink anchored (never jumping sideways between
       parallel wires).
    2. Any gap inside an OCR box is bounded (``<= max_ocr_gap``), strictly straight (``0`` turns
       inside erased OCR), AND anchored by collinear wire ink (or a pin terminal) on BOTH
       entry and exit along that exact bridge axis.
    3. Mean ``ink_support`` along non-OCR path pixels ``>= min_support``.
    4. Zero intrusion into any foreign component's interior body mask, blocked pixels,
       or armpit corner-cutting around a bare 4-way crossing zone.
    """
    if len(rcl_path) < 2:
        return True

    stride = cf.stride
    sw_start = (
        len(rcl_path) >= 2
        and rcl_path[0][0] == rcl_path[1][0]
        and rcl_path[0][1] == rcl_path[1][1]
        and rcl_path[0][2] != rcl_path[1][2]
    )
    sw_end = (
        len(rcl_path) >= 2
        and rcl_path[-2][0] == rcl_path[-1][0]
        and rcl_path[-2][1] == rcl_path[-1][1]
        and rcl_path[-2][2] != rcl_path[-1][2]
    )
    if allow_ocr_bridge and sw_start and sw_end and not (endpoint_is_pin[0] or endpoint_is_pin[1]):
        if any(cf.ink_support[r, c] < 0.90 or cf.text_mask_lat[r, c] for r, c, _ in rcl_path):
            return False

    cells: List[Tuple[int, int, int]] = [rcl_path[0]]
    for pt in rcl_path[1:]:
        if pt[0] != cells[-1][0] or pt[1] != cells[-1][1]:
            cells.append(pt)
        else:
            cells[-1] = pt

    if not _check_seam_continuity(cells, cf, stroke_w, endpoint_is_pin, endpoint_sides):
        return False
    if not _check_crossing_armpit_guard(cells, cf, stroke_w):
        return False

    sampled = _sample_path_pixels(cells, cf, comp_owner, own_comps)
    if sampled is None:
        return False
    samples, samp_ink, samp_val, samp_ocr = sampled
    n_samp = len(samples)
    if n_samp == 0:
        return True

    end_trim = max(2, stride)
    max_ocr_gap = max(46, min(115, int(round(stroke_w * 30.0))))
    collinear_span = max(5, int(round(stroke_w * 2.5)))
    perp_pad = max(1, int(round(stroke_w * 0.65)))
    total_white_outside_ocr = 0
    non_ocr_supports: List[float] = []

    for s_idx in range(n_samp):
        at_ep = (s_idx < end_trim and endpoint_is_pin[0]) or (s_idx >= n_samp - end_trim and endpoint_is_pin[1])
        if not samp_ocr[s_idx] or samp_ink[s_idx]:
            if not at_ep:
                non_ocr_supports.append(samp_val[s_idx])
        if not samp_ink[s_idx] and not samp_ocr[s_idx] and not at_ep:
            total_white_outside_ocr += 1

    n_white_gaps = 0
    i = 0
    while i < n_samp:
        if samp_ink[i]:
            i += 1
            continue
        g0 = i
        while i < n_samp and not samp_ink[i]:
            i += 1
        g1 = i - 1
        if g0 == 0 and endpoint_is_pin[0] and (g1 - g0 + 1) <= end_trim + 1:
            continue
        if g1 == n_samp - 1 and endpoint_is_pin[1] and (g1 - g0 + 1) <= end_trim + 1:
            continue

        n_ocr_in_run = sum(1 for k in range(g0, g1 + 1) if samp_ocr[k])
        run_len = g1 - g0 + 1
        touches_ocr = n_ocr_in_run > 0

        max_w_sub = 0
        cur_w = 0
        for k in range(g0, g1 + 1):
            if not samp_ocr[k]:
                cur_w += 1
                if cur_w > max_w_sub:
                    max_w_sub = cur_w
            else:
                cur_w = 0
        if max_w_sub > max_fade_gap:
            return False

        run_axes = {samples[k][2] for k in range(g0, g1 + 1)}
        if run_len >= 3 and len(run_axes) >= 2:
            return False
        if 2 in run_axes and run_len >= 2:
            return False

        if touches_ocr:
            if not allow_ocr_bridge:
                if run_len > max_fade_gap:
                    return False
                continue
            if not _verify_ocr_gap_run(
                g0,
                g1,
                n_ocr_in_run,
                max_w_sub,
                samples,
                n_samp,
                cf,
                stroke_w,
                sw_start,
                sw_end,
                endpoint_is_pin,
                endpoint_sides,
                end_trim,
                max_ocr_gap,
                collinear_span,
                perp_pad,
            ):
                return False
        else:
            if run_len >= 2:
                n_white_gaps += 1
                max_allowed_gaps = 1 if n_samp < 240 else 2
                if n_white_gaps > max_allowed_gaps:
                    return False
            if not _verify_white_fade_run(
                g0,
                g1,
                samples,
                n_samp,
                cf,
                stroke_w,
                sw_start,
                sw_end,
                allow_ocr_bridge,
                max_fade_gap,
                endpoint_is_pin,
                endpoint_sides,
                end_trim,
                collinear_span,
                perp_pad,
            ):
                return False

    if non_ocr_supports:
        mean_sup = float(sum(non_ocr_supports)) / float(len(non_ocr_supports))
        eff_min_sup = min_support if len(non_ocr_supports) >= 12 else min(min_support, 0.45)
        if mean_sup < eff_min_sup:
            return False

    if n_samp >= 16 and total_white_outside_ocr > max(max_fade_gap + 2, int(round(0.24 * n_samp))):
        return False

    return True


__all__ = [
    "_has_collinear_wire_support",
    "_orig_gray_line_continuity",
    "_verify_candidate_path",
]
