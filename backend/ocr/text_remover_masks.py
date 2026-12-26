"""Structural symbol, polarity-cross, and box-local external wire protection masks
for schematic text removal (`backend/ocr/text_remover.py`).

Stage: Stage 2 (Offline OCR & Text Removal — Symbol, Polarity-Cross & External Wire Protection Masks).
Zero `rapidocr` dependencies and zero deferred imports.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ..common.scale import area as _sarea
from ..vision_model import detector as _vision_detector


# ---------------------------------------------------------------------------
# Electrolytic '+' Polarity Cross Detection
# ---------------------------------------------------------------------------


def _quadrant_densities(
    patch_01: np.ndarray, y_top: int, y_bot: int, x_lft: int, x_rgt: int
) -> Tuple[float, float]:
    """Compute ink densities in the four corner quadrants outside a cross center box.

    Stage: Stage 2 (Offline OCR & Text Removal — Polarity Cross Protection).
    Inputs: `patch_01` (`uint8` 0/1 local CC mask); integer center-arm bounds `y_top`, `y_bot`, `x_lft`, `x_rgt` in patch pixels.
    Outputs: `(max_dens, mean_dens)` floats across the four corner quadrants (empty quadrants default to `1.0`).
    """
    quads = (
        patch_01[:y_top, :x_lft],
        patch_01[:y_top, x_rgt:],
        patch_01[y_bot:, :x_lft],
        patch_01[y_bot:, x_rgt:],
    )
    dens = [float(np.mean(q)) if q.size > 0 else 1.0 for q in quads]
    return max(dens), float(np.mean(dens))


def is_plus_cross_cc(patch_bool: np.ndarray) -> bool:
    """Classify whether a compact binary CC patch is an electrolytic capacitor `+` polarity cross.

    Matches both crisp thin `+` glyphs and slightly bold vintage `+` marks via dual profile checks.
    Stage: Stage 2 (Offline OCR & Text Removal — Polarity Cross Protection).
    Inputs: `patch_bool` (2D boolean or `uint8` local CC mask of shape `(ch, cw)` in `work_px`).
    Outputs: `True` if size, aspect, fill, arm coverage, and empty-corner constraints match a `+` cross; else `False`.
    """
    if patch_bool is None or patch_bool.size == 0:
        return False
    ch, cw = patch_bool.shape[:2]
    if cw < 6 or ch < 6 or cw > 38 or ch > 38:
        return False
    aspect = float(cw) / float(max(1, ch))
    if not (0.58 <= aspect <= 1.72):
        return False

    patch_01 = (patch_bool > 0).astype(np.uint8)
    fill = float(np.count_nonzero(patch_01)) / float(max(1, cw * ch))
    if not (0.16 <= fill <= 0.68):
        return False

    row_sums = np.sum(patch_01, axis=1)
    col_sums = np.sum(patch_01, axis=0)
    h_rows = np.nonzero(row_sums >= 0.55 * cw)[0]
    v_cols = np.nonzero(col_sums >= 0.55 * ch)[0]

    def _check_profile(
        win_frac: float, min_asp: float, max_asp: float, max_fill: float, *, bold: bool
    ) -> bool:
        """Evaluate one thin or bold `+` cross geometric profile on the enclosing CC patch.

        Stage: Stage 2 (Offline OCR & Text Removal — Polarity Cross Protection).
        Inputs: `win_frac` (central peak search margin fraction), `min_asp`/`max_asp` (aspect bounds), `max_fill` (fill ceiling), `bold` (toggle thick-arm profile).
        Outputs: `True` if central bar spans, arm lengths, thickness, and corner quadrant densities satisfy the profile.
        """
        if not (min_asp <= aspect <= max_asp) or fill > max_fill:
            return False
        r_lo, r_hi = max(1, int(round(win_frac * ch))), min(ch - 1, int(round((1.0 - win_frac) * ch)))
        c_lo, c_hi = max(1, int(round(win_frac * cw))), min(cw - 1, int(round((1.0 - win_frac) * cw)))
        if r_hi <= r_lo or c_hi <= c_lo:
            return False
        best_r = r_lo + int(np.argmax(row_sums[r_lo:r_hi]))
        best_c = c_lo + int(np.argmax(col_sums[c_lo:c_hi]))
        h_band = patch_01[max(0, best_r - 1) : min(ch, best_r + 2), :]
        v_band = patch_01[:, max(0, best_c - 1) : min(cw, best_c + 2)]
        if (
            float(np.count_nonzero(np.any(h_band, axis=0))) / float(cw) < 0.78
            or float(np.count_nonzero(np.any(v_band, axis=1))) / float(ch) < 0.78
        ):
            return False
        if not bold:
            if not np.any(patch_01[max(0, best_r - 1) : min(ch, best_r + 2), max(0, best_c - 1) : min(cw, best_c + 2)]):
                return False
            h_thick, v_thick = int(h_rows.size), int(v_cols.size)
            if h_thick > max(2, int(round(0.46 * ch))) or v_thick > max(2, int(round(0.46 * cw))):
                return False
            hr_h, vc_h = max(1, (h_thick + 1) // 2), max(1, (v_thick + 1) // 2)
            yt, yb = max(1, best_r - hr_h), min(ch - 1, best_r + hr_h + 1)
            xl, xr = max(1, best_c - vc_h), min(cw - 1, best_c + vc_h + 1)
            if yt < 1 or yb >= ch or xl < 1 or xr >= cw:
                return False
            q_max, q_mean = _quadrant_densities(patch_01, yt, yb, xl, xr)
            if q_max > 0.16 or q_mean > 0.08:
                return False
            min_arm = max(2, int(round(0.20 * min(cw, ch))))
            return min(
                int(np.count_nonzero(np.any(v_band[: max(1, best_r), :], axis=1))),
                int(np.count_nonzero(np.any(v_band[min(ch - 1, best_r + 1) :, :], axis=1))),
                int(np.count_nonzero(np.any(h_band[:, : max(1, best_c)], axis=0))),
                int(np.count_nonzero(np.any(h_band[:, min(cw - 1, best_c + 1) :], axis=0))),
            ) >= min_arm
        if h_rows.size == 0 or v_cols.size == 0:
            return False
        h_top, h_bot, v_lft, v_rgt = int(h_rows[0]), int(h_rows[-1]), int(v_cols[0]), int(v_cols[-1])
        if (h_bot - h_top + 1) > max(2, int(round(0.52 * ch))) or (v_rgt - v_lft + 1) > max(2, int(round(0.52 * cw))):
            return False
        if min(h_top, ch - 1 - h_bot, v_lft, cw - 1 - v_rgt) < max(2, int(round(0.18 * min(cw, ch)))):
            return False
        q_max, q_mean = _quadrant_densities(patch_01, h_top, h_bot + 1, v_lft, v_rgt + 1)
        return q_max <= 0.14 and q_mean <= 0.06

    return _check_profile(0.22, 0.62, 1.62, 0.65, bold=False) or _check_profile(
        0.20, 0.58, 1.72, 0.68, bold=True
    )


# ---------------------------------------------------------------------------
# Fast Coarse YOLOv11n-Pose Symbol Protection
# ---------------------------------------------------------------------------

_ROUND_SYMBOL_TYPES = frozenset({"npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg", "voltage", "current"})


def _extract_ic_or_opamp_frame_wall(
    sub_b: np.ndarray, comp_type: str, bw_c: int, bh_c: int, wall_w: int
) -> np.ndarray:
    """Extract only the outer perimeter frame ink of an IC or op-amp crop so interior text stays erasable.

    Stage: Stage 2 (Offline OCR & Text Removal — Coarse Symbol & Frame Protection).
    Inputs: `sub_b` (`uint8` 0/255 binary crop of shape `(bh_c, bw_c)`), `comp_type` (`"ic"`, `"opamp"`, `"opamp2"`), `bw_c`/`bh_c` (crop size in `work_px`), `wall_w` (fallback ring thickness in px).
    Outputs: `uint8` 0/255 binary mask of perimeter frame wall ink aligned to `sub_b`.
    """
    if comp_type == "ic" and bw_c > 24 and bh_c > 24:
        by_band = max(10, min(28, int(round(0.20 * bh_c))))
        bx_band = max(10, min(28, int(round(0.20 * bw_c))))
        hk = max(16, min(32, bw_c // 6))
        vk = max(16, min(32, bh_c // 5))
        h_op = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, np.ones((1, hk), dtype=np.uint8))
        v_op = cv2.morphologyEx(sub_b, cv2.MORPH_OPEN, np.ones((vk, 1), dtype=np.uint8))
        h_band = np.zeros_like(sub_b)
        h_band[:by_band, :] = h_op[:by_band, :]
        h_band[bh_c - by_band :, :] = h_op[bh_c - by_band :, :]
        v_band = np.zeros_like(sub_b)
        v_band[:, :bx_band] = v_op[:, :bx_band]
        v_band[:, bw_c - bx_band :] = v_op[:, bw_c - bx_band :]
        wall = np.zeros_like(sub_b)
        nh, hl, hs, _ = cv2.connectedComponentsWithStats(h_band, connectivity=8)
        min_hw = int(0.40 * bw_c)
        for cid in range(1, nh):
            if int(hs[cid, cv2.CC_STAT_WIDTH]) >= min_hw:
                wall[hl == cid] = 255
        nv, vl, vs, _ = cv2.connectedComponentsWithStats(v_band, connectivity=8)
        min_vh = int(0.40 * bh_c)
        for cid in range(1, nv):
            if int(vs[cid, cv2.CC_STAT_HEIGHT]) >= min_vh:
                wall[vl == cid] = 255
        return cv2.bitwise_and(cv2.dilate(wall, np.ones((3, 3), dtype=np.uint8)), sub_b)

    ins = min(wall_w, max(1, min(bw_c, bh_c) // 4))
    ring = np.full((bh_c, bw_c), 255, dtype=np.uint8)
    if bw_c > 2 * ins + 2 and bh_c > 2 * ins + 2:
        ring[ins : bh_c - ins, ins : bw_c - ins] = 0
    return cv2.bitwise_and(ring, sub_b)


def _protect_discrete_symbol_core(
    cc_lbl: np.ndarray,
    sym_protect: np.ndarray,
    comp_type: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
) -> None:
    """Mark connected components touching the interior core of a discrete symbol bbox as protected ink.

    Round transistor and source symbols are additionally clipped to an inscribed ellipse to avoid shielding adjacent labels.
    Stage: Stage 2 (Offline OCR & Text Removal — Coarse Symbol & Frame Protection).
    Inputs: `cc_lbl` (full-image 8-connected label map), `sym_protect` (`uint8` 0/255 mask mutated in place), `comp_type` (YOLO class), `x0`/`y0`/`x1`/`y1` (clipped bbox in `work_px`).
    Outputs: None; sets protected symbol pixels to `255` in `sym_protect` in place.
    """
    bw_c, bh_c = x1 - x0, y1 - y0
    ix = min(max(1, int(round(0.15 * bw_c))), max(1, bw_c // 3))
    iy = min(max(1, int(round(0.15 * bh_c))), max(1, bh_c // 3))
    sub_lbl = cc_lbl[y0:y1, x0:x1]
    core_lbl = sub_lbl[iy : max(iy + 1, bh_c - iy), ix : max(ix + 1, bw_c - ix)]
    core_ids = np.unique(core_lbl)
    core_ids = core_ids[core_ids > 0]
    if core_ids.size == 0:
        return
    keep = np.isin(sub_lbl, core_ids)
    if comp_type in _ROUND_SYMBOL_TYPES:
        ell = np.zeros((bh_c, bw_c), dtype=np.uint8)
        cv2.ellipse(
            ell,
            (bw_c // 2, bh_c // 2),
            (max(2, int(round(0.52 * bw_c))), max(2, int(round(0.52 * bh_c)))),
            0,
            0,
            360,
            255,
            -1,
        )
        keep = keep & (ell > 0)
    sym_protect[y0:y1, x0:x1][keep] = 255


def _build_coarse_yolo_symbol_protection(
    gray: Optional[np.ndarray],
    bin_u8: np.ndarray,
    stroke_w: float,
    *,
    force_tiling: Optional[bool] = False,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int, int, int]]]:
    """Build coarse YOLOv11n-pose symbol, junction, and IC/op-amp frame wall protection masks.

    Stage: Stage 2 (Offline OCR & Text Removal — Coarse Symbol & Frame Protection).
    Inputs: `gray` (optional grayscale `work_px` image), `bin_u8` (`uint8` 0/255 foreground binary mask), `stroke_w` (estimated stroke width in px), `force_tiling` (YOLO tiling override).
    Outputs: `(sym_protect, frame_walls, symbol_boxes)` with `uint8` 0/255 protection masks matching `bin_u8` and non-IC symbol bboxes `(x0, y0, x1, y1)` in `work_px`.
    """
    h, w = bin_u8.shape[:2]
    sym_protect = np.zeros((h, w), dtype=np.uint8)
    frame_walls = np.zeros((h, w), dtype=np.uint8)
    symbol_boxes: List[Tuple[int, int, int, int]] = []
    if gray is None or gray.shape[:2] != (h, w) or not np.any(bin_u8):
        return sym_protect, frame_walls, symbol_boxes

    det = _vision_detector.get_detector()
    if det is None or not det.is_available:
        return sym_protect, frame_walls, symbol_boxes
    vres = det.detect(gray, conf_threshold=0.32, force_tiling=force_tiling, auto_scale_tiling=False)
    if vres is None:
        return sym_protect, frame_walls, symbol_boxes

    _, cc_lbl = cv2.connectedComponents(bin_u8, connectivity=8)
    min_box_area = _sarea("text_rm_min_box_area")
    wall_w = max(4, min(10, int(round(stroke_w * 2.4))))
    all_dets = list(getattr(vres, "detections", None) or ()) + list(getattr(vres, "ext_ports", None) or ())
    for d in all_dets:
        bx, by, bw, bh = [int(v) for v in d.bbox]
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(w, bx + bw), min(h, by + bh)
        bw_c, bh_c = x1 - x0, y1 - y0
        if bw_c <= 2 or bh_c <= 2 or (bw_c * bh_c) < min_box_area:
            continue
        if d.comp_type in ("ic", "opamp", "opamp2"):
            wall = _extract_ic_or_opamp_frame_wall(bin_u8[y0:y1, x0:x1], d.comp_type, bw_c, bh_c, wall_w)
            frame_walls[y0:y1, x0:x1] = cv2.bitwise_or(frame_walls[y0:y1, x0:x1], wall)
            continue
        symbol_boxes.append((x0, y0, x1, y1))
        _protect_discrete_symbol_core(cc_lbl, sym_protect, d.comp_type, x0, y0, x1, y1)

    rad_pt = max(3, int(round(stroke_w * 1.6)))
    for pt in getattr(vres, "junctions", None) or ():
        cv2.circle(sym_protect, (int(round(float(pt.x))), int(round(float(pt.y)))), rad_pt, 255, -1)
    sym_protect = cv2.bitwise_and(sym_protect, bin_u8)
    return sym_protect, frame_walls, symbol_boxes


# ---------------------------------------------------------------------------
# Box-Local External Wire Detection (H, V, Inter-Wire Connectors, 45° Diag)
# ---------------------------------------------------------------------------


def _make_diag_kernel(k: int, anti: bool = False) -> np.ndarray:
    """Create a 1-pixel-thick 45-degree or 135-degree diagonal morphological structuring kernel.

    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `k` (requested square kernel length in px, floored to `9`), `anti` (`False` for main 45-degree diagonal, `True` for anti-diagonal).
    Outputs: `uint8` 0/1 square array of shape `(sz, sz)` with ones along the chosen diagonal.
    """
    sz = max(9, int(k))
    kern = np.zeros((sz, sz), dtype=np.uint8)
    for i in range(sz):
        kern[i, (sz - 1 - i) if anti else i] = 1
    return kern


def _extract_axis_external_runs(
    axis_open: np.ndarray,
    box_lo: int,
    box_hi: int,
    *,
    ext_min: int,
    char_h: float,
    span_protect: int,
    horizontal: bool,
) -> np.ndarray:
    """Select H or V morphologically opened line CCs that extend outside or span across the text box.

    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `axis_open` (`uint8` 0/255 opened mask in local window coords), `box_lo`/`box_hi` (box bounds along the active axis), `ext_min` (minimum exterior protrusion px), `char_h` (char height px), `span_protect` (unconditional length px), `horizontal` (axis flag).
    Outputs: `uint8` 0/255 mask of external/spanning wire CCs matching `axis_open`.
    """
    out = np.zeros_like(axis_open)
    if not np.any(axis_open):
        return out
    pos_stat = cv2.CC_STAT_LEFT if horizontal else cv2.CC_STAT_TOP
    len_stat = cv2.CC_STAT_WIDTH if horizontal else cv2.CC_STAT_HEIGHT
    min_span = max(16, int(round(1.25 * char_h)))
    n_c, lbl, st, _ = cv2.connectedComponentsWithStats(axis_open, connectivity=8)
    for cid in range(1, n_c):
        p0 = int(st[cid, pos_stat])
        span = int(st[cid, len_stat])
        p1 = p0 + span
        extends_out = (p0 <= box_lo - ext_min) or (p1 >= box_hi + ext_min)
        spans_both = (p0 <= box_lo + 1) and (p1 >= box_hi - 1) and (span >= min_span)
        if extends_out or spans_both or span >= span_protect:
            out[lbl == cid] = 255
    return out


def _suppress_cross_axis_bus_leak(
    raw_axis_ext: np.ndarray,
    cross_raw_ext: np.ndarray,
    box_lo: int,
    box_hi: int,
    *,
    ext_min: int,
    char_h: float,
    span_protect: int,
    horizontal: bool,
) -> np.ndarray:
    """Filter candidate external H/V wire runs so short glyphs cannot borrow protrusion from an orthogonal bus wire.

    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `raw_axis_ext` and `cross_raw_ext` (`uint8` 0/255 local masks), `box_lo`/`box_hi` (box span along active axis), `ext_min`, `char_h`, `span_protect`, `horizontal`.
    Outputs: `uint8` 0/255 filtered external wire mask keeping only runs with genuine non-cross-axis protrusion or `span >= span_protect`.
    """
    out = np.zeros_like(raw_axis_ext)
    if not np.any(raw_axis_ext):
        return out
    min_span = max(16, int(round(1.25 * char_h)))
    n_c, lbl, st, _ = cv2.connectedComponentsWithStats(raw_axis_ext, connectivity=8)
    for cid in range(1, n_c):
        x = int(st[cid, cv2.CC_STAT_LEFT])
        y = int(st[cid, cv2.CC_STAT_TOP])
        cw = int(st[cid, cv2.CC_STAT_WIDTH])
        ch = int(st[cid, cv2.CC_STAT_HEIGHT])
        span = cw if horizontal else ch
        if span >= span_protect:
            out[lbl == cid] = 255
            continue
        cm = lbl[y : y + ch, x : x + cw] == cid
        non_cross = cm & (cross_raw_ext[y : y + ch, x : x + cw] == 0)
        idxs = np.nonzero(np.any(non_cross, axis=0 if horizontal else 1))[0]
        if idxs.size == 0:
            continue
        base = x if horizontal else y
        nv_lo = base + int(idxs[0])
        nv_hi = base + int(idxs[-1]) + 1
        real_ext = max(max(0, box_lo - nv_lo), max(0, nv_hi - box_hi))
        spans_both = (nv_lo <= box_lo + 1) and (nv_hi >= box_hi - 1) and ((nv_hi - nv_lo) >= min_span)
        if real_ext >= ext_min or spans_both:
            out[lbl == cid] = 255
    return out


def _protect_interwire_connectors(
    axis_open: np.ndarray,
    cross_ext: np.ndarray,
    out_ext: np.ndarray,
    *,
    k_local: int,
    max_conn_thick: int,
    horizontal: bool,
) -> None:
    """Protect thin H or V bridge segments connecting two distinct orthogonal external wires.

    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `axis_open` (`uint8` 0/255 opened bars), `cross_ext` (`uint8` 0/255 orthogonal external wires), `out_ext` (target `uint8` mask mutated in place), `k_local` (min span px), `max_conn_thick` (max bar thickness px), `horizontal` (axis flag).
    Outputs: None; writes `255` into `out_ext` in place for qualifying inter-wire connectors.
    """
    if not (np.any(axis_open) and np.any(cross_ext)):
        return
    wh, ww = axis_open.shape[:2]
    n_ce, ce_lbl = cv2.connectedComponents(cross_ext, connectivity=8)
    if n_ce < 3:
        return
    n_ax, ax_lbl, ax_st, _ = cv2.connectedComponentsWithStats(axis_open, connectivity=8)
    for cid in range(1, n_ax):
        ax = int(ax_st[cid, cv2.CC_STAT_LEFT])
        ay = int(ax_st[cid, cv2.CC_STAT_TOP])
        aw = int(ax_st[cid, cv2.CC_STAT_WIDTH])
        ah = int(ax_st[cid, cv2.CC_STAT_HEIGHT])
        span, thick = (aw, ah) if horizontal else (ah, aw)
        if span < k_local or thick > max_conn_thick:
            continue
        if horizontal:
            y0_p, y1_p = max(0, ay - 2), min(wh, ay + ah + 2)
            p1 = ce_lbl[y0_p:y1_p, max(0, ax - 3) : min(ww, ax + 4)]
            p2 = ce_lbl[y0_p:y1_p, max(0, ax + aw - 4) : min(ww, ax + aw + 3)]
        else:
            x0_p, x1_p = max(0, ax - 2), min(ww, ax + aw + 2)
            p1 = ce_lbl[max(0, ay - 3) : min(wh, ay + 4), x0_p:x1_p]
            p2 = ce_lbl[max(0, ay + ah - 4) : min(wh, ay + ah + 3), x0_p:x1_p]
        ids1 = {int(v) for v in np.unique(p1) if int(v) > 0}
        ids2 = {int(v) for v in np.unique(p2) if int(v) > 0}
        if ids1 and ids2 and (ids1 != ids2 or len(ids1 | ids2) >= 2):
            out_ext[ax_lbl == cid] = 255


def _extract_external_diag_wires(
    sub_bin: np.ndarray,
    lbx0: int,
    lby0: int,
    lbx1: int,
    lby1: int,
    *,
    char_h: float,
    stroke_w: float,
    is_tiny_overview: bool,
) -> np.ndarray:
    """Detect 45-degree and 135-degree diagonal wire runs extending clearly outside the local text box.

    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `sub_bin` (`uint8` 0/255 window binary mask), `lbx0`/`lby0`/`lbx1`/`lby1` (text box in window px), `char_h`/`stroke_w` (scale estimates in px), `is_tiny_overview` (small-text overview flag).
    Outputs: `uint8` 0/255 mask of externally protruding diagonal wire pixels intersected with `sub_bin`.
    """
    wh, ww = sub_bin.shape[:2]
    ext_d = np.zeros((wh, ww), dtype=np.uint8)
    min_diag_floor = 7 if is_tiny_overview else 11
    k_diag = max(min_diag_floor, min(25, int(round(max(float(min_diag_floor), 0.52 * char_h)))))
    if wh < k_diag or ww < k_diag:
        return ext_d
    d_ext_req = max(4 if is_tiny_overview else 7, int(round(max(2.4 * stroke_w, 0.28 * char_h))))
    for anti in (False, True):
        d_open = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, _make_diag_kernel(k_diag, anti=anti))
        if not np.any(d_open):
            continue
        nd, dlbl, dst, _ = cv2.connectedComponentsWithStats(d_open, connectivity=8)
        for cid in range(1, nd):
            dx = int(dst[cid, cv2.CC_STAT_LEFT])
            dy = int(dst[cid, cv2.CC_STAT_TOP])
            dx1 = dx + int(dst[cid, cv2.CC_STAT_WIDTH])
            dy1 = dy + int(dst[cid, cv2.CC_STAT_HEIGHT])
            if max(lbx0 - dx, dx1 - lbx1, lby0 - dy, dy1 - lby1) >= d_ext_req:
                ext_d[dlbl == cid] = 255
    if np.any(ext_d):
        ext_d = cv2.bitwise_and(cv2.dilate(ext_d, np.ones((3, 3), dtype=np.uint8), iterations=1), sub_bin)
    return ext_d


def _build_local_external_wire_masks(
    sub_bin: np.ndarray,
    lbx0: int,
    lby0: int,
    lbx1: int,
    lby1: int,
    *,
    char_h: float,
    stroke_w: float,
    is_vertical: bool,
    min_wire_length: int,
    is_tiny_overview: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build box-local horizontal, vertical, and diagonal external wire protection masks around one text box.

    Applies cross-axis bus-leak suppression, short inter-wire connector protection, and 45/135-degree diagonal detection.
    Stage: Stage 2 (Offline OCR & Text Removal — Box-Local Wire Protection).
    Inputs: `sub_bin` (`uint8` 0/255 local binary window), `lbx0`/`lby0`/`lbx1`/`lby1` (box bounds in window px), `char_h`/`stroke_w`, `is_vertical`, `min_wire_length` (px), `is_tiny_overview`.
    Outputs: `(ext_h, ext_v, ext_d)` tuple of `uint8` 0/255 wire protection masks matching `sub_bin`.
    """
    wh, ww = sub_bin.shape[:2]
    min_k_floor = 7 if is_tiny_overview else 14
    min_ext_floor = 3 if is_tiny_overview else 6
    k_local = max(min_k_floor, min(int(min_wire_length), int(round(max(float(min_k_floor), 0.72 * char_h)))))
    ext_min = max(min_ext_floor, int(round(max(2.2 * stroke_w, 0.25 * char_h))))
    span_protect_h = max(24 if is_tiny_overview else 44, int(round((1.95 if not is_vertical else 2.10) * char_h)))
    span_protect_v = max(24 if is_tiny_overview else 44, int(round((2.10 if not is_vertical else 1.95) * char_h)))

    h_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_local, 1)))
        if ww >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )
    v_open = (
        cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_local)))
        if wh >= k_local
        else np.zeros((wh, ww), dtype=np.uint8)
    )

    raw_h_ext = _extract_axis_external_runs(
        h_open, lbx0, lbx1, ext_min=ext_min, char_h=char_h, span_protect=span_protect_h, horizontal=True
    )
    raw_v_ext = _extract_axis_external_runs(
        v_open, lby0, lby1, ext_min=ext_min, char_h=char_h, span_protect=span_protect_v, horizontal=False
    )
    ext_h = _suppress_cross_axis_bus_leak(
        raw_h_ext, raw_v_ext, lbx0, lbx1, ext_min=ext_min, char_h=char_h, span_protect=span_protect_h, horizontal=True
    )
    ext_v = _suppress_cross_axis_bus_leak(
        raw_v_ext, raw_h_ext, lby0, lby1, ext_min=ext_min, char_h=char_h, span_protect=span_protect_v, horizontal=False
    )

    max_conn_thick = max(7, int(round(stroke_w * 2.5)))
    _protect_interwire_connectors(
        h_open, ext_v, ext_h, k_local=k_local, max_conn_thick=max_conn_thick, horizontal=True
    )
    _protect_interwire_connectors(
        v_open, ext_h, ext_v, k_local=k_local, max_conn_thick=max_conn_thick, horizontal=False
    )
    ext_d = _extract_external_diag_wires(
        sub_bin, lbx0, lby0, lbx1, lby1, char_h=char_h, stroke_w=stroke_w, is_tiny_overview=is_tiny_overview
    )
    return ext_h, ext_v, ext_d
