"""Stage 5 candidate wire-path verifier enforcing the four anti-false-short invariants.

Checks seam continuity (1a), bounded white fade gaps (1b), collinear raw-gray-backed OCR
bridges (2), foreign-body/blocked exclusions (4a/4b), and bare-crossing armpit guards (4c)
across ``wire_lattice`` paths sampled in ``work_px``. Layer 1a/2 of
``backend.recognition.wires``: depends strictly on ``schema`` + numpy/math.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from .schema import WireCostField, _TraceEnv, lat_to_px, px_to_lat


@dataclass(frozen=True)
class _VerifyCtx:
    """Immutable per-path verification parameters and scale-derived tolerances in ``work_px``."""

    cf: WireCostField
    comp_owner: np.ndarray
    stroke_w: float
    sw_start: bool
    sw_end: bool
    allow_ocr_bridge: bool
    max_fade_gap: int
    endpoint_is_pin: Tuple[bool, bool]
    endpoint_sides: Tuple[Optional[str], Optional[str]]
    end_trim: int
    max_ocr_gap: int
    collinear_span: int
    perp_pad: int

    @property
    def origin_hw(self) -> Tuple[int, int]:
        """Return the full-resolution working image dimensions ``(H, W)``.

        Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
        Inputs: ``self`` (``_VerifyCtx``).
        Outputs: ``Tuple[int, int]`` ``(height, width)`` in ``work_px`` from ``self.cf.origin_hw``.
        """
        return self.cf.origin_hw

    @property
    def stride(self) -> int:
        """Return the pixel-to-lattice downsampling stride.

        Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
        Inputs: ``self`` (``_VerifyCtx``).
        Outputs: ``int`` stride in ``work_px`` per ``wire_lattice`` cell from ``self.cf.stride``.
        """
        return self.cf.stride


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
    """Measure dark-pixel coverage and longest white gap along a line segment in raw grayscale.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``raw_dark_px`` (``np.ndarray`` ``(H, W)`` normalized darkness in ``work_px``),
        ``x1``/``y1``/``x2``/``y2`` (``int`` endpoints in ``work_px``), ``perp_pad`` (``int``
        transverse max-pool half-width in ``work_px``).
    Outputs: Tuple ``(dark_coverage, max_white_run)`` giving the fraction of samples with
        darkness ``>= 0.25`` and the maximum consecutive count of samples below ``0.25``.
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
    """Check whether wire ink extends collinearly along a cardinal ray from a gap endpoint.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``ink_px`` (``Optional[np.ndarray]`` ``(H, W)`` ink map in ``work_px``), ``x``/``y``
        (``int`` start point in ``work_px``), ``dx``/``dy`` (``int`` cardinal step), ``span_px``
        and ``perp_pad`` (``int`` ray span and transverse pad in ``work_px``), ``h``/``w``
        (``int`` image bounds), ``min_val`` (``float`` ink threshold).
    Outputs: ``True`` if at least ``max(3, span_px // 2)`` in-bounds steps are sampled and
        ``>= 62%`` reach ``min_val``; otherwise ``False``.
    """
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


def _seam_has_blank_raw_gap(
    raw_dark_px: np.ndarray, r0: int, c0: int, r1: int, c1: int, stride: int, h: int, w: int
) -> bool:
    """Test whether a lattice cell boundary crosses at least two blank white pixel columns or rows.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``raw_dark_px`` (``np.ndarray`` ``(H, W)`` normalized darkness in ``work_px``),
        ``r0``/``c0``/``r1``/``c1`` (``int`` adjacent cells in ``wire_lattice``), ``stride``,
        ``h``, ``w`` (``int`` in ``work_px``).
    Outputs: ``True`` if at least 2 transverse pixel lines across the seam have maximum
        darkness ``< 0.14``; otherwise ``False``.
    """
    if r0 == r1:
        xb_s = min(c0, c1) * stride + stride
        yb0, yb1 = max(0, r0 * stride - 1), min(h, (r0 + 1) * stride + 1)
        xs_lo, xs_hi = max(0, xb_s - 2), min(w, xb_s + 2)
        if xs_hi > xs_lo and yb1 > yb0:
            return int(np.sum(np.max(raw_dark_px[yb0:yb1, xs_lo:xs_hi], axis=0) < 0.14)) >= 2
        return False
    yb_s = min(r0, r1) * stride + stride
    xb0, xb1 = max(0, c0 * stride - 1), min(w, (c0 + 1) * stride + 1)
    ys_lo, ys_hi = max(0, yb_s - 2), min(h, yb_s + 2)
    if ys_hi > ys_lo and xb1 > xb0:
        return int(np.sum(np.max(raw_dark_px[ys_lo:ys_hi, xb0:xb1], axis=1) < 0.14)) >= 2
    return False


def _seam_has_corner_support(
    cells: Sequence[Tuple[int, int, int]],
    cell_px: Sequence[Tuple[float, float]],
    k_s: int,
    dx_s: int,
    dy_s: int,
    ok_s0: bool,
    ok_s1: bool,
    ctx: _VerifyCtx,
    seam_span: int,
    seam_perp: int,
) -> bool:
    """Check whether a one-sided lattice seam pinch sits on a genuine 90-degree L-corner.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``cells`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``cell_px``
        (``Sequence[(x, y)]`` in ``work_px``), ``k_s`` (``int`` seam step index), ``dx_s``/``dy_s``
        (``int`` seam direction), ``ok_s0``/``ok_s1`` (``bool`` collinear anchor flags), ``ctx``
        (``_VerifyCtx``), ``seam_span``/``seam_perp`` (``int`` in ``work_px``).
    Outputs: ``True`` if an orthogonal leg within 2 cells of the unanchored side has collinear
        wire support (``>= 0.70``); otherwise ``False``.
    """
    h, w = ctx.origin_hw
    ink_px = ctx.cf.ink_px
    if ok_s1 and not ok_s0:
        for off_k in (1, 2):
            if k_s - off_k < 0:
                break
            idx_cur = k_s - off_k + 1
            r_cur, c_cur, _ = cells[idx_cur]
            rp, cp, _ = cells[k_s - off_k]
            in_dx = 1 if cp > c_cur else (-1 if cp < c_cur else 0)
            in_dy = 1 if rp > r_cur else (-1 if rp < r_cur else 0)
            if (in_dx != 0) != (dx_s != 0) and (in_dy != 0) != (dy_s != 0):
                xc_a, yc_a = cell_px[idx_cur]
                if _has_collinear_wire_support(
                    ink_px, int(round(xc_a)), int(round(yc_a)), in_dx, in_dy,
                    seam_span, seam_perp, h, w, min_val=0.70,
                ):
                    return True
    elif ok_s0 and not ok_s1:
        for off_k in (1, 2):
            if k_s + 1 + off_k >= len(cells):
                break
            idx_cur = k_s + off_k
            r_cur, c_cur, _ = cells[idx_cur]
            rn, cn, _ = cells[k_s + 1 + off_k]
            out_dx = 1 if cn > c_cur else (-1 if cn < c_cur else 0)
            out_dy = 1 if rn > r_cur else (-1 if rn < r_cur else 0)
            if (out_dx != 0) != (dx_s != 0) and (out_dy != 0) != (dy_s != 0):
                xc_b, yc_b = cell_px[idx_cur]
                if _has_collinear_wire_support(
                    ink_px, int(round(xc_b)), int(round(yc_b)), out_dx, out_dy,
                    seam_span, seam_perp, h, w, min_val=0.70,
                ):
                    return True
    return False


def _check_seam_continuity(
    cells: Sequence[Tuple[int, int, int]],
    cell_px: Sequence[Tuple[float, float]],
    ctx: _VerifyCtx,
) -> bool:
    """Enforce Invariant 1a by blocking high-cost white lattice seams lacking collinear or corner support.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``cells`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``cell_px``
        (``Sequence[(x, y)]`` centers in ``work_px``), ``ctx`` (``_VerifyCtx``).
    Outputs: ``True`` if all non-text penalized seam transitions pass raw-gap and
        collinear/L-corner anchor verification; otherwise ``False``.
    """
    cf = ctx.cf
    if len(cells) < 2 or (cf.seam_h_cost is None and cf.seam_v_cost is None):
        return True
    h, w = ctx.origin_hw
    stride = ctx.stride
    ink_px = cf.ink_px
    raw_dark_px_seam = cf.raw_dark_px
    seam_span = max(7, int(round(ctx.stroke_w * 2.5)))
    seam_perp = max(1, int(round(ctx.stroke_w * 0.50)))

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
            if _seam_has_blank_raw_gap(raw_dark_px_seam, r0, c0, r1, c1, stride, h, w):
                return False

        x_a, y_a = cell_px[k_s]
        x_b, y_b = cell_px[k_s + 1]
        dx_s = 1 if c1 > c0 else (-1 if c1 < c0 else 0)
        dy_s = 1 if r1 > r0 else (-1 if r1 < r0 else 0)
        pin0_s = k_s <= 1 and ctx.endpoint_is_pin[0] and (
            (dx_s != 0 and ctx.endpoint_sides[0] in ("L", "R"))
            or (dy_s != 0 and ctx.endpoint_sides[0] in ("T", "B"))
        )
        pin1_s = k_s >= len(cells) - 2 and ctx.endpoint_is_pin[1] and (
            (dx_s != 0 and ctx.endpoint_sides[1] in ("L", "R"))
            or (dy_s != 0 and ctx.endpoint_sides[1] in ("T", "B"))
        )
        ok_s0 = pin0_s or _has_collinear_wire_support(
            ink_px, int(round(x_a)), int(round(y_a)), -dx_s, -dy_s, seam_span, seam_perp, h, w, min_val=0.70
        )
        ok_s1 = pin1_s or _has_collinear_wire_support(
            ink_px, int(round(x_b)), int(round(y_b)), dx_s, dy_s, seam_span, seam_perp, h, w, min_val=0.70
        )
        if not (ok_s0 and ok_s1):
            if not _seam_has_corner_support(
                cells, cell_px, k_s, dx_s, dy_s, ok_s0, ok_s1, ctx, seam_span, seam_perp
            ):
                return False
    return True


def _check_crossing_armpit_guard(
    cells: Sequence[Tuple[int, int, int]],
    cell_px: Sequence[Tuple[float, float]],
    ctx: _VerifyCtx,
) -> bool:
    """Enforce Invariant 4c by rejecting paths that corner-cut through a bare crossing zone.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``cells`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``cell_px``
        (``Sequence[(x, y)]`` centers in ``work_px``), ``ctx`` (``_VerifyCtx``).
    Outputs: ``True`` if no crossing zone exhibits an H/V axis change accompanied by halo
        cutting (``ink_support < 0.75``) or an in-core bend; otherwise ``False``.
    """
    cf = ctx.cf
    if not cf.crossing_zones or len(cells) < 3:
        return True
    stride = ctx.stride
    armpit_r_pad = max(4, int(round(1.8 * ctx.stroke_w)))
    for cx_z, cy_z, rx_z, ry_z in cf.crossing_zones:
        hx_lo, hx_hi = cx_z - rx_z - armpit_r_pad, cx_z + rx_z + armpit_r_pad
        hy_lo, hy_hi = cy_z - ry_z - armpit_r_pad, cy_z + ry_z + armpit_r_pad
        in_idxs = [
            idx_p for idx_p, (px_p, py_p) in enumerate(cell_px)
            if hx_lo <= px_p <= hx_hi and hy_lo <= py_p <= hy_hi
        ]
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
                                px_b, py_b = cell_px[k]
                                if abs(px_b - cx_z) <= rx_z + stride and abs(py_b - cy_z) <= ry_z + stride:
                                    bend_in_core = True
                                    break
                    if has_halo_cut or bend_in_core:
                        return False
    return True


def _sample_path_pixels(
    cells: Sequence[Tuple[int, int, int]],
    cell_px: Sequence[Tuple[float, float]],
    ctx: _VerifyCtx,
    own_comps: Set[int],
) -> Optional[Tuple[List[Tuple[int, int, int]], List[bool], List[float], List[bool]]]:
    """Sample a lattice polyline at ~1 px resolution while enforcing foreign-body and blocked-pixel exclusions.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``cells`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``cell_px``
        (``Sequence[(x, y)]`` centers in ``work_px``), ``ctx`` (``_VerifyCtx``), ``own_comps``
        (``Set[int]`` component indices permitted at endpoints).
    Outputs: Tuple ``(samples, samp_ink, samp_val, samp_ocr)`` with ``work_px`` ``(x, y, axis)``
        samples and per-sample ink/OCR flags, or ``None`` if Invariant 4a or 4b fails.
    """
    cf = ctx.cf
    h, w = ctx.origin_hw
    stride = ctx.stride
    ink_px = cf.ink_px
    text_box_px = cf.text_box_px
    blocked_px = cf.blocked_px
    comp_owner = ctx.comp_owner

    samples: List[Tuple[int, int, int]] = []
    for k in range(len(cells) - 1):
        r0, c0, _ = cells[k]
        r1, c1, _ = cells[k + 1]
        x0, y0 = cell_px[k]
        x1, y1 = cell_px[k + 1]
        dr, dc = r1 - r0, c1 - c0
        s_axis = 0 if dr == 0 else (1 if dc == 0 else 2)
        n_st = max(1, int(round(math.hypot(x1 - x0, y1 - y0))))
        for s_i in range(n_st):
            t_f = s_i / float(n_st)
            xi = max(0, min(w - 1, int(round(x0 + (x1 - x0) * t_f))))
            yi = max(0, min(h - 1, int(round(y0 + (y1 - y0) * t_f))))
            samples.append((xi, yi, s_axis))
    xf, yf = cell_px[-1]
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


def _has_both_collinear_anchors(
    ctx: _VerifyCtx,
    x_s: int,
    y_s: int,
    x_e: int,
    y_e: int,
    g0: int,
    g1: int,
    n_samp: int,
    is_horiz: bool,
    span_px: int,
) -> bool:
    """Verify that both entry and exit ends of a straight gap have collinear wire or aligned-pin support.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``ctx`` (``_VerifyCtx``), ``x_s``/``y_s``/``x_e``/``y_e`` (``int`` bracket coords in
        ``work_px``), ``g0``/``g1``/``n_samp`` (``int`` sample indices/total), ``is_horiz``
        (``bool``), ``span_px`` (``int`` collinear probe span in ``work_px``).
    Outputs: ``True`` if both entry and exit anchors pass collinear ink or pin-side checks;
        otherwise ``False``.
    """
    h, w = ctx.origin_hw
    if is_horiz:
        dx = 1 if (x_e - x_s) > 0 else -1
        dy = 0
        valid_sides = ("L", "R")
    else:
        dx = 0
        dy = 1 if (y_e - y_s) > 0 else -1
        valid_sides = ("T", "B")
    pin0_ok = g0 <= ctx.end_trim and ctx.endpoint_is_pin[0] and ctx.endpoint_sides[0] in valid_sides
    pin1_ok = g1 >= n_samp - 1 - ctx.end_trim and ctx.endpoint_is_pin[1] and ctx.endpoint_sides[1] in valid_sides
    ok_entry = pin0_ok or _has_collinear_wire_support(ctx.cf.ink_px, x_s, y_s, -dx, -dy, span_px, ctx.perp_pad, h, w)
    ok_exit = pin1_ok or _has_collinear_wire_support(ctx.cf.ink_px, x_e, y_e, dx, dy, span_px, ctx.perp_pad, h, w)
    return ok_entry and ok_exit


def _verify_ocr_gap_run(
    ctx: _VerifyCtx,
    g0: int,
    g1: int,
    n_ocr_in_run: int,
    max_w_sub: int,
    samples: Sequence[Tuple[int, int, int]],
) -> bool:
    """Enforce Invariant 2 on an OCR text-box gap run using straightness, anchors, and raw-gray proof.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``ctx`` (``_VerifyCtx``), ``g0``/``g1`` (``int`` inclusive sample indices),
        ``n_ocr_in_run`` (``int`` OCR-masked sample count), ``max_w_sub`` (``int`` longest
        non-OCR white sub-run), ``samples`` (``Sequence[(x, y, axis)]`` in ``work_px``).
    Outputs: ``True`` if the OCR bridge satisfies length, axis consistency, lateral drift,
        collinear anchor, and ``raw_dark_px`` continuity criteria; otherwise ``False``.
    """
    n_samp = len(samples)
    stride = ctx.stride
    raw_dark_px = ctx.cf.raw_dark_px
    run_len = g1 - g0 + 1

    if n_ocr_in_run > ctx.max_ocr_gap or max_w_sub > max(3, int(round(1.6 * ctx.stroke_w))):
        return False

    bridge_axis = samples[(g0 + g1) // 2][2]
    if bridge_axis not in (0, 1):
        return False
    chk_margin = max(3, stride * 2)
    if (g0 <= chk_margin and ctx.sw_start and not ctx.endpoint_is_pin[0]) or (
        g1 >= n_samp - 1 - chk_margin and ctx.sw_end and not ctx.endpoint_is_pin[1]
    ):
        return False
    if g0 > 0:
        pre_axes = {samples[k][2] for k in range(max(0, g0 - chk_margin), g0)}
        if (bridge_axis not in pre_axes or len(pre_axes) >= 2) and not (g0 <= ctx.end_trim and ctx.endpoint_is_pin[0]):
            return False
    if g1 + 1 < n_samp:
        post_axes = {samples[k][2] for k in range(g1 + 1, min(n_samp, g1 + 1 + chk_margin))}
        if (bridge_axis not in post_axes or len(post_axes) >= 2) and not (
            g1 >= n_samp - 1 - ctx.end_trim and ctx.endpoint_is_pin[1]
        ):
            return False

    x_s, y_s, _ = samples[max(0, g0 - 1)]
    x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
    abs_dx, abs_dy = abs(x_e - x_s), abs(y_e - y_s)
    max_drift = max(2, stride)
    is_horiz = abs_dx >= abs_dy
    if (abs_dy if is_horiz else abs_dx) > max_drift or (abs_dx if is_horiz else abs_dy) < 2:
        return False
    perp_idx = 1 if is_horiz else 0
    perp_mid = 0.5 * ((y_s + y_e) if is_horiz else (x_s + x_e))
    if any(abs(samples[k][perp_idx] - perp_mid) > max_drift for k in range(g0, g1 + 1)):
        return False
    if not _has_both_collinear_anchors(
        ctx, x_s, y_s, x_e, y_e, g0, g1, n_samp, is_horiz, ctx.collinear_span
    ):
        return False

    if raw_dark_px is not None and run_len >= 5:
        orig_cov, orig_max_w = _orig_gray_line_continuity(
            raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=max(1, int(round(0.45 * ctx.stroke_w)))
        )
        if orig_cov < 0.78 or orig_max_w > max(3, int(round(1.35 * ctx.stroke_w))):
            return False
    return True


def _verify_white_fade_run(
    ctx: _VerifyCtx,
    g0: int,
    g1: int,
    samples: Sequence[Tuple[int, int, int]],
) -> bool:
    """Enforce Invariant 1b on a non-OCR white fade gap using length, straightness, and raw darkness.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``ctx`` (``_VerifyCtx``), ``g0``/``g1`` (``int`` inclusive sample indices),
        ``samples`` (``Sequence[(x, y, axis)]`` in ``work_px``).
    Outputs: ``True`` if the fade gap stays within ``ctx.max_fade_gap``, passes collinear anchor
        checks when ``>= 3`` px, and passes ``raw_dark_px`` checks when lattice cells are empty;
        otherwise ``False``.
    """
    cf = ctx.cf
    n_samp = len(samples)
    stride = ctx.stride
    raw_dark_px = cf.raw_dark_px
    run_len = g1 - g0 + 1

    if run_len > ctx.max_fade_gap:
        return False
    if run_len < 3:
        return True

    x_s, y_s, _ = samples[max(0, g0 - 1)]
    x_e, y_e, _ = samples[min(n_samp - 1, g1 + 1)]
    abs_dx, abs_dy = abs(x_e - x_s), abs(y_e - y_s)
    if min(abs_dx, abs_dy) > max(2, stride):
        return False

    if max(abs_dx, abs_dy) >= 2:
        if not _has_both_collinear_anchors(
            ctx, x_s, y_s, x_e, y_e, g0, g1, n_samp, abs_dx >= abs_dy, max(4, ctx.collinear_span - 1)
        ):
            return False

    if ctx.allow_ocr_bridge and raw_dark_px is not None and run_len >= 4:
        has_empty_lat = any(
            cf.ink_support[px_to_lat(samples[k][0], samples[k][1], stride, cf.shape[0], cf.shape[1])] < 0.25
            for k in range(g0, g1 + 1)
        )
        if has_empty_lat:
            orig_cov, orig_max_w = _orig_gray_line_continuity(raw_dark_px, x_s, y_s, x_e, y_e, perp_pad=1)
            if orig_max_w >= 5 or (orig_max_w >= 4 and orig_cov < 0.25):
                return False
            if run_len > max(5, int(round(2.0 * ctx.stroke_w))) and orig_cov < 0.35:
                return False
    return True


def _verify_all_gap_runs(
    ctx: _VerifyCtx,
    samples: Sequence[Tuple[int, int, int]],
    samp_ink: Sequence[bool],
    samp_ocr: Sequence[bool],
) -> bool:
    """Walk every contiguous non-ink run along sampled path pixels and enforce Invariants 1b and 2.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``ctx`` (``_VerifyCtx``), ``samples`` (``Sequence[(x, y, axis)]`` in ``work_px``),
        ``samp_ink`` and ``samp_ocr`` (``Sequence[bool]`` per-sample ink and OCR masks).
    Outputs: ``True`` if all non-endpoint non-ink runs satisfy sub-gap, single-axis linearity,
        gap-count, OCR-bridge, and white-fade checks; otherwise ``False``.
    """
    n_samp = len(samples)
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
        run_len = g1 - g0 + 1
        if g0 == 0 and ctx.endpoint_is_pin[0] and run_len <= ctx.end_trim + 1:
            continue
        if g1 == n_samp - 1 and ctx.endpoint_is_pin[1] and run_len <= ctx.end_trim + 1:
            continue

        n_ocr_in_run = sum(1 for k in range(g0, g1 + 1) if samp_ocr[k])
        max_w_sub = 0
        cur_w = 0
        for k in range(g0, g1 + 1):
            if not samp_ocr[k]:
                cur_w += 1
                if cur_w > max_w_sub:
                    max_w_sub = cur_w
            else:
                cur_w = 0
        if max_w_sub > ctx.max_fade_gap:
            return False

        run_axes = {samples[k][2] for k in range(g0, g1 + 1)}
        if (run_len >= 3 and len(run_axes) >= 2) or (2 in run_axes and run_len >= 2):
            return False

        if n_ocr_in_run > 0:
            if not ctx.allow_ocr_bridge:
                if run_len > ctx.max_fade_gap:
                    return False
                continue
            if not _verify_ocr_gap_run(ctx, g0, g1, n_ocr_in_run, max_w_sub, samples):
                return False
        else:
            if run_len >= 2:
                n_white_gaps += 1
                if n_white_gaps > (1 if n_samp < 240 else 2):
                    return False
            if not _verify_white_fade_run(ctx, g0, g1, samples):
                return False
    return True


# ---------------------------------------------------------------------------
# Public Candidate Path Verifier
# ---------------------------------------------------------------------------


def _verify_candidate_path(
    rcl_path: Sequence[Tuple[int, int, int]],
    env: _TraceEnv,
    own_comps: Set[int],
    *,
    allow_ocr_bridge: bool,
    max_fade_gap: int,
    min_support: float = 0.55,
    endpoint_is_pin: Tuple[bool, bool] = (False, False),
    endpoint_sides: Tuple[Optional[str], Optional[str]] = (None, None),
) -> bool:
    """Validate a candidate lattice wire path against all four anti-false-short invariants.

    Algorithm stage: Stage 5 (Wire Tracing — Path Verifier).
    Inputs: ``rcl_path`` (``Sequence[(r, c, layer)]`` in ``wire_lattice``), ``env`` (``_TraceEnv``),
        ``own_comps`` (``Set[int]`` endpoint component indices), ``allow_ocr_bridge`` (``bool``),
        ``max_fade_gap`` (``int`` in ``work_px``), ``min_support`` (``float`` mean ink floor),
        ``endpoint_is_pin`` (``Tuple[bool, bool]``), ``endpoint_sides`` (``Tuple[Optional[str], Optional[str]]``).
    Outputs: ``True`` if the path passes endpoint-switch, seam, crossing-armpit, foreign-body/blocked,
        gap-run, mean-support, and total white-gap checks; otherwise ``False``.
    """
    if len(rcl_path) < 2:
        return True

    cf = env.cf
    h, w = env.origin_hw
    stride = env.stride
    stroke_w = env.stroke_w

    sw_start = (
        rcl_path[0][0] == rcl_path[1][0]
        and rcl_path[0][1] == rcl_path[1][1]
        and rcl_path[0][2] != rcl_path[1][2]
    )
    sw_end = (
        rcl_path[-2][0] == rcl_path[-1][0]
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

    # Precompute full-resolution pixel centers ONCE for all invariant checks & sampling
    cell_px: List[Tuple[float, float]] = [lat_to_px(r, c, stride, h, w) for r, c, _ in cells]
    ctx = _VerifyCtx(
        cf=cf,
        comp_owner=env.comp_owner,
        stroke_w=stroke_w,
        sw_start=sw_start,
        sw_end=sw_end,
        allow_ocr_bridge=allow_ocr_bridge,
        max_fade_gap=max_fade_gap,
        endpoint_is_pin=endpoint_is_pin,
        endpoint_sides=endpoint_sides,
        end_trim=max(2, stride),
        max_ocr_gap=max(46, min(115, int(round(stroke_w * 30.0)))),
        collinear_span=max(5, int(round(stroke_w * 2.5))),
        perp_pad=max(1, int(round(stroke_w * 0.65))),
    )

    if not _check_seam_continuity(cells, cell_px, ctx):
        return False
    if not _check_crossing_armpit_guard(cells, cell_px, ctx):
        return False

    sampled = _sample_path_pixels(cells, cell_px, ctx, own_comps)
    if sampled is None:
        return False
    samples, samp_ink, samp_val, samp_ocr = sampled
    n_samp = len(samples)
    if n_samp == 0:
        return True

    if not _verify_all_gap_runs(ctx, samples, samp_ink, samp_ocr):
        return False

    total_white_outside_ocr = 0
    non_ocr_supports: List[float] = []
    for s_idx in range(n_samp):
        at_ep = (s_idx < ctx.end_trim and endpoint_is_pin[0]) or (s_idx >= n_samp - ctx.end_trim and endpoint_is_pin[1])
        if (not samp_ocr[s_idx] or samp_ink[s_idx]) and not at_ep:
            non_ocr_supports.append(samp_val[s_idx])
        if not samp_ink[s_idx] and not samp_ocr[s_idx] and not at_ep:
            total_white_outside_ocr += 1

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
