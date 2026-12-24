"""Ablation-proven legacy IC / op-amp geometry fallbacks and hybrid completion helpers.

Rank-2 module in ``backend.recognition.ic`` (depends only on ``.frame_snap`` and
``.pin_ocr``). Every heuristic retained here is either:
  1. Proven essential by individual ablation on commit ``54a45ab`` against Golden Eval,
     ``eval20``, and ``wire_audit`` (measured deltas documented per function), OR
  2. Directly exercised by active unowned unit tests while exhibiting 0-delta overhead
     in NN-primary mode (explicitly noted).

Legacy paths DELETED after passing every ablation gate + active IC test suite (-510 LOC):
  - ``_extract_legacy_rect_ic_leads`` (zero-NN DIP fallback; 0.0 Δ Golden/eval20/WA)
  - ``_discover_dip_interior_digit_pins`` + ``_fuse_rect_leads_and_interior_digits``
    (-244 LOC; Golden 0.0 Δ, eval20 ic_num_r 0.9756 >= 0.975, ic_pos_r 0.8862 >= 0.885,
    ic_net_acc 0.7347 0.0 Δ, WA 96.86% 0.0 Δ)
  - ``_reverify_dip_unconnected_leads`` (-32 LOC; 0.0 Δ)
  - ``_reverify_low_conf_nn_wall_pins`` (-21 LOC; 0.0 Δ)
  - ``_infer_single_missing_opamp_pin`` (-11 LOC; 0.0 Δ)
  - ``_rescan_nn_badges_at_median_radius`` (-63 LOC; 0.0 Δ incl. Toshiba Q401/Q103/Q201)
  - ``_enforce_rect_badge_outward_sides`` (-39 LOC; 0.0 Δ incl. Toshiba Q103/Q201)
  - ``_align_tri_base_badges`` (-28 LOC; 0.0 Δ incl. Toshiba Q401)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np

from backend.common.scale import px as _spx
from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .frame_snap import (
    _SnapCache,
    _TriInfo,
    _canonical_opamp_triangle_for_bbox,
    _fit_opamp_triangle_geom,
    _is_isosceles_opamp_triangle,
    _median_pin_pitch,
    _round_tri_vertices,
    _side_min_separations,
    _snap_ic_frame_cached,
    measure_ic_frame_walls,
)
from .pin_ocr import _recognize_isolated_pin_crops

_OPAMP_TRANSPOSE_SIDE = {"L": "T", "R": "B", "T": "L", "B": "R"}
_OPAMP_TRANSPOSE_APEX = {"D": "R", "U": "L"}


# ---------------------------------------------------------------------------
# 1. Hybrid DIP rectangular perimeter-lead completion
#    Ablation (`_nn_dip_needs_hybrid_completion` -> False):
#      eval20 ic_num_r 0.9837 -> 0.9431 (-0.0406), ic_pos_r 0.8943 -> 0.8211 (-0.0732),
#      ic_net_acc 0.7347 -> 0.6735 (-0.0612), n_f1 0.7972 -> 0.7922 (-0.0050),
#      wire_audit TOTAL 96.86% -> 96.76% (-0.10%).  ESSENTIAL — KEEP.
# ---------------------------------------------------------------------------


def _mask_exterior_alpha_text_for_ic(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    tokens: Sequence[AnnotatedTextToken],
) -> np.ndarray:
    """
    Mask exterior alpha-containing OCR text tokens (e.g. '35k', '1.9V', '5.6V', 'R28')
    near an IC perimeter before probing perimeter leads, while preserving long (>=34px) wires.

    Pairwise ablation: required once `_discover_dip_interior_digit_pins` is deleted
    (disabling both together fails HA1137 16-pin DIP tests).
    """
    if not tokens:
        return clean_bin
    ih, iw = clean_bin.shape[:2]
    fx_m, fy_m, fw_m, fh_m = frame
    ext_alpha_toks = []
    for tok in tokens:
        if not any(ch.isalpha() for ch in (tok.text or "")):
            continue
        tx_t, ty_t, tw_t, th_t = tok.bbox
        if (
            tx_t + tw_t < fx_m - 36
            or tx_t > fx_m + fw_m + 36
            or ty_t + th_t < fy_m - 36
            or ty_t > fy_m + fh_m + 36
        ):
            continue
        if fx_m + 4 <= tok.cx <= fx_m + fw_m - 4 and fy_m + 4 <= tok.cy <= fy_m + fh_m - 4:
            continue
        ext_alpha_toks.append((tx_t, ty_t, tw_t, th_t))
    if not ext_alpha_toks:
        return clean_bin
    lead_bin = clean_bin.copy()
    rx0_m = max(0, fx_m - 44)
    ry0_m = max(0, fy_m - 44)
    rx1_m = min(iw, fx_m + fw_m + 44)
    ry1_m = min(ih, fy_m + fh_m + 44)
    roi_m = (clean_bin[ry0_m:ry1_m, rx0_m:rx1_m] > 0).astype(np.uint8) * 255
    h_prot = cv2.morphologyEx(roi_m, cv2.MORPH_OPEN, np.ones((1, 34), np.uint8))
    v_prot = cv2.morphologyEx(roi_m, cv2.MORPH_OPEN, np.ones((34, 1), np.uint8))
    prot_w = cv2.bitwise_or(h_prot, v_prot)
    for tx_t, ty_t, tw_t, th_t in ext_alpha_toks:
        mx0 = max(rx0_m, int(tx_t) - 1)
        my0 = max(ry0_m, int(ty_t) - 1)
        mx1 = min(rx1_m, int(tx_t + tw_t) + 1)
        my1 = min(ih, min(ry1_m, int(ty_t + th_t) + 1))
        if mx1 > mx0 and my1 > my0:
            sub_prot = prot_w[my0 - ry0_m : my1 - ry0_m, mx0 - rx0_m : mx1 - rx0_m]
            patch = lead_bin[my0:my1, mx0:mx1]
            patch[sub_prot == 0] = 0
    return lead_bin


def _cluster_rect_wire_peaks(
    ratios: np.ndarray,
    near_ok: np.ndarray,
    min_ratio: float = 0.78,
    min_gap: int = 8,
) -> List[float]:
    """Cluster 1-D perimeter wire continuity peaks, rejecting wide non-wire smudges."""
    hit = np.where((ratios >= min_ratio) & near_ok)[0]
    if hit.size == 0:
        return []
    groups: List[List[int]] = [[int(hit[0])]]
    for idx in hit[1:]:
        if int(idx) - groups[-1][-1] <= min_gap:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
    out: List[float] = []
    n_r = len(ratios)
    for g in groups:
        if (g[-1] - g[0] + 1) <= 14:
            c_cand = 0.5 * (g[0] + g[-1])
        else:
            g_arr = np.array(g, dtype=np.int32)
            peak = float(ratios[g_arr].max())
            best_cols = g_arr[ratios[g_arr] >= max(min_ratio, peak - 0.05)]
            if best_cols.size > 0 and (best_cols[-1] - best_cols[0] + 1) <= 14:
                c_cand = 0.5 * (float(best_cols[0]) + float(best_cols[-1]))
            else:
                continue
        if (g[-1] - g[0]) <= 2:
            ci = max(0, min(n_r - 1, int(round(c_cand))))
            lo_b = ci
            while lo_b > 0 and ratios[lo_b - 1] >= 0.70:
                lo_b -= 1
            hi_b = ci
            while hi_b + 1 < n_r and ratios[hi_b + 1] >= 0.70:
                hi_b += 1
            if (hi_b - lo_b + 1) >= 8:
                continue
        out.append(c_cand)
    return out


def _probe_rect_tb_leads(
    ink: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    probe_start: int,
    probe_end: int,
) -> List[Dict[str, Any]]:
    """Probe top and bottom walls of a rectangular IC frame for exiting wire leads."""
    ih, iw = ink.shape[:2]
    x1, y1 = x0 + bw, y0 + bh
    inset_x = max(6, min(10, int(bw * 0.08)))
    x_lo, x_hi = max(0, x0 + inset_x), min(iw, x1 - inset_x)
    if x_hi <= x_lo + 4:
        return []
    leads: List[Dict[str, Any]] = []
    for side, ya, yb, border_y in (
        ("T", max(0, y0 - probe_end), max(0, y0 - probe_start), y0),
        ("B", min(ih, y1 + probe_start), min(ih, y1 + probe_end), y1),
    ):
        if yb - ya < 6:
            continue
        strip = ink[ya:yb, x_lo:x_hi]
        raw_ratio = strip.mean(axis=0)
        s_left = np.pad(strip[:, 1:], ((0, 0), (0, 1)))
        s_right = np.pad(strip[:, :-1], ((0, 0), (1, 0)))
        col_ratio = 0.65 * raw_ratio + 0.35 * np.maximum(strip, np.maximum(s_left, s_right)).mean(axis=0)
        near_a = max(0, border_y - 5) if side == "T" else min(ih, border_y + 2)
        near_b = max(0, border_y - 1) if side == "T" else min(ih, border_y + 6)
        near_ok = ink[near_a:near_b, x_lo:x_hi].mean(axis=0) >= 0.75 if near_b > near_a else np.ones(x_hi - x_lo, dtype=bool)
        for cx_rel in _cluster_rect_wire_peaks(col_ratio, near_ok, min_ratio=0.78, min_gap=max(9, int(bw * 0.022))):
            gx = x_lo + cx_rel
            leads.append({
                "side": side,
                "x": round(float(gx), 1),
                "y": round(float(border_y), 1),
                "rel_pos": round(float((gx - x0) / max(1.0, float(bw))), 4),
                "connected": True,
            })
    return leads


def _probe_rect_lr_leads(
    ink: np.ndarray,
    x0: int,
    y0: int,
    bw: int,
    bh: int,
    probe_start: int,
    probe_end: int,
) -> List[Dict[str, Any]]:
    """Probe left and right walls of a rectangular IC frame for exiting wire leads."""
    ih, iw = ink.shape[:2]
    x1, y1 = x0 + bw, y0 + bh
    inset_y = max(6, min(10, int(bh * 0.08)))
    y_lo, y_hi = max(0, y0 + inset_y), min(ih, y1 - inset_y)
    if y_hi <= y_lo + 4:
        return []
    leads: List[Dict[str, Any]] = []
    for side, xa, xb, border_x in (
        ("L", max(0, x0 - probe_end), max(0, x0 - probe_start), x0),
        ("R", min(iw, x1 + probe_start), min(iw, x1 + probe_end), x1),
    ):
        if xb - xa < 6:
            continue
        strip = ink[y_lo:y_hi, xa:xb]
        raw_ratio = strip.mean(axis=1)
        s_up = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_dn = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        row_ratio = 0.65 * raw_ratio + 0.35 * np.maximum(strip, np.maximum(s_up, s_dn)).mean(axis=1)
        near_a = max(0, border_x - 5) if side == "L" else min(iw, border_x + 2)
        near_b = max(0, border_x - 1) if side == "L" else min(iw, border_x + 6)
        near_ok = ink[y_lo:y_hi, near_a:near_b].mean(axis=1) >= 0.75 if near_b > near_a else np.ones(y_hi - y_lo, dtype=bool)
        for cy_rel in _cluster_rect_wire_peaks(row_ratio, near_ok, min_ratio=0.78, min_gap=max(9, int(bh * 0.022))):
            gy = y_lo + cy_rel
            leads.append({
                "side": side,
                "x": round(float(border_x), 1),
                "y": round(float(gy), 1),
                "rel_pos": round(float((gy - y0) / max(1.0, float(bh))), 4),
                "connected": True,
            })
    return leads


def _detect_rect_perimeter_leads(
    binary: np.ndarray,
    frame: Tuple[int, int, int, int],
) -> List[Dict[str, Any]]:
    """
    Detect continuous wire leads exiting the 4 sides (T, B, L, R) of a snapped
    DIP IC rectangle frame using strict raw perpendicular ink continuity.
    """
    x0, y0, bw, bh = frame
    ink = (binary > 0).astype(np.uint8)
    probe_start, probe_end = 4, 26
    leads = _probe_rect_tb_leads(ink, x0, y0, bw, bh, probe_start, probe_end)
    leads.extend(_probe_rect_lr_leads(ink, x0, y0, bw, bh, probe_start, probe_end))
    return leads


def _nn_dip_needs_hybrid_completion(
    leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> bool:
    """
    Determine whether a plain (non-badge) DIP IC's NN pin set is clearly incomplete or
    asymmetric and needs verified perimeter wire-lead completion.
    """
    fx, fy, fw, fh = frame
    t_lds = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: float(d["x"]))
    b_lds = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: float(d["x"]))
    l_lds = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: float(d["y"]))
    r_lds = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: float(d["y"]))

    aspect = float(max(fw, fh)) / float(max(1, min(fw, fh)))
    if aspect >= 1.8:
        pair, ax_k, edge_lo, edge_hi = (
            ((t_lds, b_lds), "x", float(fx), float(fx + fw))
            if fw >= fh
            else ((l_lds, r_lds), "y", float(fy), float(fy + fh))
        )
        if len(pair[0]) != len(pair[1]) or min(len(pair[0]), len(pair[1])) < 4:
            return True
        for row in pair:
            coords = [float(d[ax_k]) for d in row]
            med_p = _median_pin_pitch(coords, min_diff=6.0, default=0.0, already_sorted=True)
            if med_p > 0.0:
                if max(coords[i + 1] - coords[i] for i in range(len(coords) - 1)) > 1.65 * med_p:
                    return True
                if (coords[0] - edge_lo) > 1.55 * med_p or (edge_hi - coords[-1]) > 1.55 * med_p:
                    return True
        return False
    return len(leads) < 8


def _merge_hybrid_rect_leads(
    leads: List[Dict[str, Any]],
    leg_leads: Sequence[Dict[str, Any]],
    frame: Tuple[int, int, int, int],
) -> None:
    """Add legacy perimeter leads that the NN missed onto `leads` in-place."""
    ffx_h, ffy_h, ffw_h, ffh_h = frame
    is_compact_sq = float(max(ffw_h, ffh_h)) / float(max(1, min(ffw_h, ffh_h))) < 1.8
    corner_margin = max(14.0, 0.12 * float(min(ffw_h, ffh_h))) if is_compact_sq else 0.0
    side_min_sep = _side_min_separations(leg_leads, 14.0, 28.0)
    for lld in leg_leads:
        sd_l = lld["side"]
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        if not lld.get("connected") and lld.get("ocr_pin") is None:
            continue
        if is_compact_sq:
            if sd_l in ("L", "R") and (
                (ly_l - float(ffy_h)) < corner_margin or (float(ffy_h + ffh_h) - ly_l) < corner_margin
            ):
                continue
            if sd_l in ("T", "B") and lld.get("ocr_pin") is None and (
                (lx_l - float(ffx_h)) < max(16.0, 0.16 * float(ffw_h))
                or (float(ffx_h + ffw_h) - lx_l) < max(16.0, 0.16 * float(ffw_h))
            ):
                continue
        sep_req = side_min_sep.get(sd_l, 18.0)
        near_existing = False
        for nld in leads:
            if nld["side"] == sd_l:
                d_along = abs((float(nld["x"]) - lx_l) if sd_l in ("T", "B") else (float(nld["y"]) - ly_l))
                if d_along <= sep_req:
                    near_existing = True
                    if nld.get("ocr_pin") is None and lld.get("ocr_pin") is not None:
                        nld["ocr_pin"] = int(lld["ocr_pin"])
                        nld["pin"] = str(int(lld["ocr_pin"]))
                        nld["source"] = "ocr"
                    break
            elif math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= (24.0 if is_compact_sq else 16.0):
                near_existing = True
                break
        if not near_existing:
            new_ld = dict(lld)
            if sd_l in ("T", "B"):
                new_ld["rel_pos"] = round(max(0.0, min(1.0, (lx_l - ffx_h) / max(1.0, float(ffw_h)))), 4)
            else:
                new_ld["rel_pos"] = round(max(0.0, min(1.0, (ly_l - ffy_h) / max(1.0, float(ffh_h)))), 4)
            leads.append(new_ld)


def _complete_nn_rect_ic_leads(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tokens: Sequence[AnnotatedTextToken],
) -> None:
    """Fill clearly missed wired perimeter slots on a plain rectangular DIP IC in-place."""
    _ = gray
    if not _nn_dip_needs_hybrid_completion(leads, frame):
        return
    lead_bin_ic = _mask_exterior_alpha_text_for_ic(clean_bin, frame, tokens)
    leg_leads = _detect_rect_perimeter_leads(lead_bin_ic, frame)
    if leg_leads:
        _merge_hybrid_rect_leads(leads, leg_leads, frame)
    # On wide DIPs with >= 5 leads on a side, drop un-OCR'd corner-grazing hybrid strays
    # (pairwise ablation with deleted interior digits: removing drops ic_pos_r to 0.8780 < 0.885).
    fx_t, fy_t, fw_t, fh_t = frame
    horiz_t = fw_t >= fh_t
    if float(max(fw_t, fh_t)) / float(max(1, min(fw_t, fh_t))) >= 2.0:
        dom_sides = ("T", "B") if horiz_t else ("L", "R")
        dom_k = "x" if horiz_t else "y"
        lo_w = float(fx_t if horiz_t else fy_t)
        hi_w = float((fx_t + fw_t) if horiz_t else (fy_t + fh_t))
        drop_corner: Set[int] = set()
        for sd_c in dom_sides:
            s_lds = sorted([ld for ld in leads if ld["side"] == sd_c], key=lambda d: float(d[dom_k]))
            if len(s_lds) < 5:
                continue
            ds_c = [float(s_lds[i + 1][dom_k]) - float(s_lds[i][dom_k]) for i in range(len(s_lds) - 1)]
            pos_c = [d for d in ds_c if d > 14.0]
            if not pos_c:
                continue
            med_c = float(np.median(pos_c))
            for end_ld in (s_lds[0], s_lds[-1]):
                if end_ld.get("ocr_pin") is not None or end_ld.get("source") == "nn":
                    continue
                c_val = float(end_ld[dom_k])
                d_wall = min(abs(c_val - lo_w), abs(hi_w - c_val))
                if d_wall < max(20.0, 0.35 * med_c):
                    drop_corner.add(id(end_ld))
        if drop_corner:
            leads[:] = [ld for ld in leads if id(ld) not in drop_corner]


# ---------------------------------------------------------------------------
# 2. Triangular op-amp / IC perimeter-lead detection & hybrid completion
#    Ablation (`_complete_nn_opamp_leads` perimeter completion off):
#      Golden conn_f1 0.9877 -> 0.9827 (-0.0050), eval20 ic_num_r 0.9837 -> 0.8455 (-0.1382),
#      ic_pos_r 0.8943 -> 0.7642 (-0.1301), ic_net_acc 0.7347 -> 0.6224 (-0.1123). ESSENTIAL.
# ---------------------------------------------------------------------------


def _cluster_lead_indices(hit: np.ndarray, min_gap: int = 8) -> List[float]:
    """Group sorted hit indices with gaps <= `min_gap`; return centers of groups <= 16px wide."""
    if hit.size == 0:
        return []
    groups: List[List[int]] = [[int(hit[0])]]
    for idx in hit[1:]:
        if int(idx) - groups[-1][-1] <= min_gap:
            groups[-1].append(int(idx))
        else:
            groups.append([int(idx)])
    return [0.5 * (g[0] + g[-1]) for g in groups if (g[-1] - g[0] + 1) <= 16]


def _probe_opamp_base_and_apex_leads(
    ink: np.ndarray,
    v_apex: Tuple[float, float],
    points_right: bool,
    base_x: float,
    y_top_base: float,
    y_bot_base: float,
    tri_h: float,
    tri_w: float,
) -> List[Dict[str, Any]]:
    """Probe the vertical flat base and apex output of a left/right-pointing op-amp triangle."""
    ih, iw = ink.shape[:2]
    leads: List[Dict[str, Any]] = []

    probe_b = max(9, min(17, int(round(tri_w * 0.24))))
    y_lo = max(0, int(round(y_top_base)) + max(3, int(round(tri_h * 0.05))))
    y_hi = min(ih, int(round(y_bot_base)) - max(3, int(round(tri_h * 0.05))))
    if points_right:
        xa, xb, base_side = max(0, int(round(base_x)) - probe_b), max(0, int(round(base_x)) - 2), "L"
    else:
        xa, xb, base_side = min(iw, int(round(base_x)) + 2), min(iw, int(round(base_x)) + probe_b), "R"
    if y_hi > y_lo + 4 and xb - xa >= 5:
        strip = ink[y_lo:y_hi, xa:xb]
        s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        row_blend = 0.65 * strip.mean(axis=1) + 0.35 * np.maximum(strip, np.maximum(s_u, s_d)).mean(axis=1)
        thr_b = 0.70 if min(tri_w, tri_h) < 68.0 else 0.78
        for cy_rel in _cluster_lead_indices(np.where(row_blend >= thr_b)[0], min_gap=max(6, min(10, int(tri_h * 0.14)))):
            gy = y_lo + cy_rel
            leads.append({
                "side": base_side,
                "x": round(float(base_x), 1),
                "y": round(float(gy), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gy - y_top_base) / tri_h))), 4),
                "connected": True,
            })

    ax, ay = v_apex
    probe_a = max(10, min(19, int(round(tri_w * 0.26))))
    ay_lo, ay_hi = max(0, int(round(ay)) - 12), min(ih, int(round(ay)) + 13)
    if points_right:
        axa, axb, apex_side = min(iw, int(round(ax)) + 2), min(iw, int(round(ax)) + probe_a), "R"
    else:
        axa, axb, apex_side = max(0, int(round(ax)) - probe_a), max(0, int(round(ax)) - 2), "L"
    if ay_hi > ay_lo + 2 and axb - axa >= 5:
        strip = ink[ay_lo:ay_hi, axa:axb]
        s_u = np.pad(strip[1:, :], ((0, 1), (0, 0)))
        s_d = np.pad(strip[:-1, :], ((1, 0), (0, 0)))
        row_ab = 0.65 * strip.mean(axis=1) + 0.35 * np.maximum(strip, np.maximum(s_u, s_d)).mean(axis=1)
        thr_a = 0.65 if min(tri_w, tri_h) < 68.0 else 0.72
        hit = np.where(row_ab >= thr_a)[0]
        if hit.size > 0:
            gy = ay_lo + float(np.mean(hit))
            leads.append({
                "side": apex_side,
                "x": round(float(ax), 1),
                "y": round(float(gy), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (gy - y_top_base) / tri_h))), 4),
                "connected": True,
            })
    return leads


def _probe_opamp_slanted_edge_leads(
    ink: np.ndarray,
    v_top: Tuple[float, float],
    v_bot: Tuple[float, float],
    v_apex: Tuple[float, float],
    base_x: float,
    tri_w: float,
) -> List[Dict[str, Any]]:
    """Probe top and bottom slanted edges of a left/right-pointing op-amp triangle."""
    ih, iw = ink.shape[:2]
    ax, ay = v_apex
    x_min_s = int(round(min(base_x, ax) + max(8.0, tri_w * 0.08)))
    x_max_s = int(round(max(base_x, ax) - max(8.0, tri_w * 0.05)))
    if x_max_s <= x_min_s + 4:
        return []

    leads: List[Dict[str, Any]] = []
    for side, v_start, direction in (("T", v_top, -1), ("B", v_bot, +1)):
        xs_hits: List[int] = []
        xs_ring_hits: List[int] = []
        denom_x = ax - v_start[0]
        for x in range(max(0, x_min_s), min(iw, x_max_s + 1)):
            t = (x - v_start[0]) / denom_x if abs(denom_x) > 1e-6 else 0.0
            if t < 0.04 or t > 0.95:
                continue
            y_edge = v_start[1] + t * (ay - v_start[1])
            ye_i = int(round(y_edge))
            if direction < 0:
                ya, yb = max(0, ye_i - 26), max(0, ye_i - 3)
                gap_a, gap_b = max(0, ye_i - 8), max(0, ye_i - 2)
                out_a, out_b = max(0, ye_i - 30), max(0, ye_i - 10)
                rim_a, rim_b = max(0, ye_i - 14), min(ih, ye_i + 2)
            else:
                ya, yb = min(ih, ye_i + 3), min(ih, ye_i + 26)
                gap_a, gap_b = min(ih, ye_i + 2), min(ih, ye_i + 8)
                out_a, out_b = min(ih, ye_i + 10), min(ih, ye_i + 30)
                rim_a, rim_b = max(0, ye_i - 2), min(ih, ye_i + 14)
            if yb - ya < 12 or gap_b - gap_a < 4:
                continue
            col_raw = float(ink[ya:yb, x].mean())
            col_3 = float(ink[ya:yb, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
            gap_touch = float(ink[gap_a:gap_b, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
            if 0.65 * col_raw + 0.35 * col_3 >= 0.82 and gap_touch >= 0.85:
                xs_hits.append(x)
            elif (out_b - out_a) >= 14 and (rim_b - rim_a) >= 6 and ye_i - 38 >= 0 and ye_i + 38 < ih:
                long_a, long_b = (ye_i - 38, ye_i - 10) if direction < 0 else (ye_i + 10, ye_i + 38)
                out_raw = float(ink[long_a:long_b, x].mean())
                out_3 = float(ink[long_a:long_b, max(0, x - 1) : min(iw, x + 2)].max(axis=1).mean())
                rim_ink = float(ink[rim_a:rim_b, max(0, x - 2) : min(iw, x + 3)].max(axis=1).mean())
                ry_c = max(2, min(ih - 3, int(round(y_edge + direction * 4))))
                flank_l = float(ink[ry_c - 2 : ry_c + 3, max(0, x - 13) : max(0, x - 4)].max()) if x >= 13 else 0.0
                flank_r = float(ink[ry_c - 2 : ry_c + 3, min(iw, x + 5) : min(iw, x + 14)].max()) if x + 14 <= iw else 0.0
                if 0.65 * out_raw + 0.35 * out_3 >= 0.90 and 0.15 <= rim_ink <= 0.80 and flank_l > 0 and flank_r > 0:
                    xs_ring_hits.append(x)

        ring_cs = _cluster_lead_indices(np.array(xs_ring_hits, dtype=np.int32), min_gap=3)
        direct_cs = _cluster_lead_indices(np.array(xs_hits, dtype=np.int32), min_gap=3)
        merged_cs = sorted(list(ring_cs) + [dc for dc in direct_cs if not any(abs(dc - rc) <= 18.0 for rc in ring_cs)])
        for cx in merged_cs:
            t = (cx - v_start[0]) / denom_x if abs(denom_x) > 1e-6 else 0.0
            y_edge = v_start[1] + t * (ay - v_start[1])
            leads.append({
                "side": side,
                "x": round(float(cx), 1),
                "y": round(float(y_edge), 1),
                "rel_pos": round(float(max(0.0, min(1.0, (cx - min(base_x, ax)) / tri_w))), 4),
                "connected": True,
            })
    return leads


def _opamp_leads_horizontal(
    ink: np.ndarray,
    v_a: Tuple[float, float],
    v_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
) -> List[Dict[str, Any]]:
    """Leads of a left/right-pointing op-amp triangle: vertical base, apex, top/bottom slanted edges."""
    v_top, v_bot = (v_a, v_b) if v_a[1] <= v_b[1] else (v_b, v_a)
    base_x = 0.5 * (v_top[0] + v_bot[0])
    y_top_base = min(v_top[1], v_bot[1])
    y_bot_base = max(v_top[1], v_bot[1])
    tri_h = max(1.0, y_bot_base - y_top_base)
    tri_w = max(1.0, abs(v_apex[0] - base_x))
    leads = _probe_opamp_base_and_apex_leads(
        ink, v_apex, apex_dir == "R", base_x, y_top_base, y_bot_base, tri_h, tri_w
    )
    leads.extend(_probe_opamp_slanted_edge_leads(ink, v_top, v_bot, v_apex, base_x, tri_w))
    return leads


def _opamp_leads_vertical(
    ink: np.ndarray,
    v_a: Tuple[float, float],
    v_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
) -> List[Dict[str, Any]]:
    """Leads of an up/down-pointing op-amp triangle via exact (x, y) transpose of horizontal logic."""
    t_leads = _opamp_leads_horizontal(
        ink.T,
        (v_a[1], v_a[0]),
        (v_b[1], v_b[0]),
        (v_apex[1], v_apex[0]),
        _OPAMP_TRANSPOSE_APEX.get(apex_dir, "R"),
    )
    return [
        {
            **ld,
            "side": _OPAMP_TRANSPOSE_SIDE[ld["side"]],
            "x": ld["y"],
            "y": ld["x"],
        }
        for ld in t_leads
    ]


def _detect_opamp_perimeter_leads(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
    *,
    forced_apex_dir: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], _TriInfo]:
    """Detect all physical wires entering a triangular op-amp along its 3 edges across all 4 orientations."""
    _, _, bw, bh = [int(v) for v in bbox]
    v_a, v_b, v_apex, apex_dir, fill_r, _, fitted_ok = _fit_opamp_triangle_geom(binary, bbox)
    if (
        forced_apex_dir in ("R", "L", "U", "D")
        and ((not fitted_ok) or fill_r < 0.40)
        and apex_dir != forced_apex_dir
    ):
        v_a, v_b, v_apex, apex_dir = _canonical_opamp_triangle_for_bbox(bbox, apex_dir=forced_apex_dir)
    if bw < 24 or bh < 24:
        return [], (v_a, v_b, v_apex, apex_dir)

    ink = (binary > 0).astype(np.uint8)
    if apex_dir in ("R", "L"):
        leads = _opamp_leads_horizontal(ink, v_a, v_b, v_apex, apex_dir)
    else:
        leads = _opamp_leads_vertical(ink, v_a, v_b, v_apex, apex_dir)

    dedup: List[Dict[str, Any]] = []
    for ld in sorted(leads, key=lambda d: (d["side"], d["x"], d["y"])):
        if any(math.hypot(ld["x"] - d["x"], ld["y"] - d["y"]) < 12.0 for d in dedup):
            continue
        dedup.append(ld)
    return dedup, (v_a, v_b, v_apex, apex_dir)


def _complete_nn_opamp_leads(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: Optional[_TriInfo],
) -> List[Dict[str, Any]]:
    """Prune un-wired phantom NC pins on plain op-amps and add wired perimeter leads the NN missed."""
    wired_nn = [ld for ld in leads if ld.get("connected")]
    if len(wired_nn) >= 2:
        leads = [
            ld
            for ld in leads
            if ld.get("connected")
            or (ld.get("ocr_pin") is not None and float(ld.get("nn_conf", 0.0)) >= 0.70)
        ]
    if tri_info is None:
        return leads
    apex_d_o = str(tri_info[3])
    leg_op_leads, _ = _detect_opamp_perimeter_leads(clean_bin, frame, forced_apex_dir=apex_d_o)
    _, _, ffw_o, ffh_o = frame
    min_op_sep = max(18.0, min(32.0, 0.14 * float(min(ffw_o, ffh_o))))
    base_sd_o = {"R": "L", "L": "R", "D": "T", "U": "B"}.get(apex_d_o, "L")
    for lld in leg_op_leads:
        if not lld.get("connected"):
            continue
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        sd_l = lld["side"]
        eff_sep = 16.0 if sd_l == base_sd_o else min_op_sep
        if any(math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= eff_sep for nld in leads):
            continue
        if sd_l == apex_d_o and any(nld["side"] == apex_d_o for nld in leads):
            continue
        new_ld = dict(lld)
        new_ld.setdefault("pin", "")
        new_ld.setdefault("ocr_pin", None)
        new_ld["source"] = "hybrid_perimeter"
        leads.append(new_ld)
    return leads


def _complete_nn_triangle_ic_leads(
    clean_bin: np.ndarray,
    frame: Tuple[int, int, int, int],
    leads: List[Dict[str, Any]],
    tri_info: _TriInfo,
) -> List[Dict[str, Any]]:
    """
    Fill missed wired pins along the sloped edges of a triangular multi-pin IC; prune phantoms.

    Ablation: 0.0 Δ on Golden/eval20/wire_audit; retained for active synthetic regression test
    `tests/test_iter3_algo_fixes.py::test_triangular_multi_pin_ic_promotion_and_rect_dip_preservation`.
    """
    apex_d_ti = str(tri_info[3])
    leg_ti_leads, _ = _detect_opamp_perimeter_leads(clean_bin, frame, forced_apex_dir=apex_d_ti)
    side_min_sep_t = _side_min_separations(leg_ti_leads, 16.0, 30.0)
    for lld in leg_ti_leads:
        if not lld.get("connected"):
            continue
        sd_l = lld["side"]
        lx_l, ly_l = float(lld["x"]), float(lld["y"])
        sep_req = side_min_sep_t.get(sd_l, 18.0)
        if any(
            (nld["side"] == sd_l and abs((float(nld["x"]) - lx_l) if sd_l in ("T", "B") else (float(nld["y"]) - ly_l)) <= sep_req)
            or math.hypot(float(nld["x"]) - lx_l, float(nld["y"]) - ly_l) <= 18.0
            for nld in leads
        ):
            continue
        new_ld = dict(lld)
        new_ld.setdefault("pin", "")
        new_ld.setdefault("ocr_pin", None)
        new_ld["source"] = "hybrid_perimeter"
        leads.append(new_ld)
    wired_ti = [ld for ld in leads if ld.get("connected")]
    if len(wired_ti) >= 4:
        leads = [ld for ld in leads if ld.get("connected") or ld.get("ocr_pin") is not None]
    return leads


def _extract_legacy_opamp_leads(
    clean_bin: np.ndarray,
    element: Element,
    bbox: Tuple[int, int, int, int],
) -> Tuple[Tuple[int, int, int, int], List[Dict[str, Any]], _TriInfo]:
    """
    Deterministic op-amp pins (fallback when < 2 NN pins): triangle-perimeter leads.

    Ablation: 0 calls / 0.0 Δ on Golden/eval20/wire_audit (26-class NN covers all op-amps);
    retained for 3 active no-vision unit tests (`test_crystal_and_nn_ic_pins`,
    `test_iter1_algo_fixes`, `test_connected_wires_and_opamps`).
    """
    element.ensure_ic().ic_pin_source = "legacy"
    leads, tri_info = _detect_opamp_perimeter_leads(clean_bin, bbox)
    _annotate_opamp_triangle(element, clean_bin, tri_info, leads)
    return bbox, leads, tri_info


# ---------------------------------------------------------------------------
# 3. Op-amp exterior pin-digit glyph discovery
#    Ablation (`_discover_opamp_exterior_digit_cands` -> []):
#      eval20 ic_num_r 0.9837 -> 0.9675 (-0.0162), ic_pos_r 0.8943 -> 0.8618 (-0.0325),
#      ic_net_acc 0.7347 -> 0.7143 (-0.0204).  ESSENTIAL — KEEP.
# ---------------------------------------------------------------------------


def _extract_opamp_exterior_glyph_blobs(
    binary: np.ndarray,
    tri_info: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Any],
    leads: Sequence[Dict[str, Any]],
) -> List[Tuple[float, float, int, int, int, int]]:
    """Erase long wires & triangle body around an op-amp and return isolated exterior digit blobs."""
    ih, iw = binary.shape[:2]
    v_top, v_bot, v_apex, _ = tri_info
    xs_t = [v_top[0], v_bot[0], v_apex[0]]
    ys_t = [v_top[1], v_bot[1], v_apex[1]]
    pad = 44
    rx0, ry0 = max(0, int(min(xs_t)) - pad), max(0, int(min(ys_t)) - pad)
    rx1, ry1 = min(iw, int(max(xs_t)) + pad), min(ih, int(max(ys_t)) + pad)
    if rx1 - rx0 < 20 or ry1 - ry0 < 20:
        return []

    sub_bin = (binary[ry0:ry1, rx0:rx1] > 0).astype(np.uint8) * 255
    h_wires = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, np.ones((1, 34), np.uint8))
    v_wires = cv2.morphologyEx(sub_bin, cv2.MORPH_OPEN, np.ones((34, 1), np.uint8))
    wires = cv2.dilate(cv2.bitwise_or(h_wires, v_wires), np.ones((3, 3), np.uint8))

    tri_mask = np.zeros_like(sub_bin)
    pts = np.array(
        [[int(round(p[0] - rx0)), int(round(p[1] - ry0))] for p in (v_top, v_bot, v_apex)],
        dtype=np.int32,
    )
    cv2.fillPoly(tri_mask, [pts], 255)
    tri_mask = cv2.dilate(tri_mask, np.ones((7, 7), np.uint8))

    glyph_mask = cv2.bitwise_and(sub_bin, cv2.bitwise_not(cv2.bitwise_or(wires, tri_mask)))
    n_lbl, _, stats, cents = cv2.connectedComponentsWithStats(glyph_mask, connectivity=8)

    blob_list: List[Tuple[float, float, int, int, int, int]] = []
    all_cands_raw: List[Tuple[float, float, int, int]] = []
    g_min_h, g_max_h = _spx("ic_glyph_min_h"), _spx("ic_glyph_max_h")
    g_min_w, g_max_w = _spx("ic_glyph_min_w"), _spx("ic_glyph_max_w")
    g_min_area = _spx("ic_glyph_min_area")

    for lid in range(1, n_lbl):
        cw = int(stats[lid, cv2.CC_STAT_WIDTH])
        ch = int(stats[lid, cv2.CC_STAT_HEIGHT])
        area = int(stats[lid, cv2.CC_STAT_AREA])
        gx, gy = rx0 + float(cents[lid][0]), ry0 + float(cents[lid][1])
        if g_min_h <= ch <= g_max_h and g_min_w <= cw <= g_max_w and area >= g_min_area:
            all_cands_raw.append((gx, gy, cw, ch))
        if 12 <= ch <= 32 and 3 <= cw <= 24 and area >= 22:
            if min(math.hypot(gx - ld["x"], gy - ld["y"]) for ld in leads) <= 42.0:
                blob_list.append((gx, gy, rx0 + int(stats[lid, cv2.CC_STAT_LEFT]), ry0 + int(stats[lid, cv2.CC_STAT_TOP]), cw, ch))

    if not blob_list:
        return []

    kept_single: List[Tuple[float, float, int, int, int, int]] = []
    for gx, gy, lx, ly, cw, ch in blob_list:
        h_nbrs = sum(
            1 for ox, oy, _, _ in all_cands_raw
            if (ox != gx or oy != gy) and abs(oy - gy) <= 8.0 and abs(ox - gx) <= 22.0
        )
        v_nbrs = sum(
            1 for ox, oy, _, _ in all_cands_raw
            if (ox != gx or oy != gy) and abs(ox - gx) <= 8.0 and abs(oy - gy) <= 22.0
        )
        if h_nbrs < 2 and v_nbrs < 2:
            kept_single.append((gx, gy, lx, ly, cw, ch))
    return kept_single


def _pair_and_crop_opamp_digit_blobs(
    gray: np.ndarray,
    kept_single: List[Tuple[float, float, int, int, int, int]],
) -> List[Tuple[float, float, np.ndarray, bool]]:
    """Pair horizontally adjacent 2-digit blobs and extract padded gray crops for CRNN."""
    ih, iw = gray.shape[:2]
    kept_single.sort(key=lambda b: (b[2], b[3]))
    used_b: Set[int] = set()
    filtered_blobs: List[Tuple[float, float, np.ndarray, bool]] = []
    for bi, (gx1, gy1, lx1, ly1, cw1, ch1) in enumerate(kept_single):
        if bi in used_b:
            continue
        pair_j: Optional[int] = None
        best_gap = 1e9
        for bj in range(bi + 1, len(kept_single)):
            if bj in used_b:
                continue
            gx2, gy2, lx2, ly2, cw2, ch2 = kept_single[bj]
            max_ch = float(max(ch1, ch2))
            if abs(gy1 - gy2) > max(6.0, 0.35 * max_ch) or min(ch1, ch2) < 0.55 * max_ch:
                continue
            gap_x = lx2 - (lx1 + cw1)
            if -2 <= gap_x <= max(8.0, 0.65 * max_ch):
                if ((lx2 + cw2) - lx1) <= max(36.0, 2.2 * max_ch) and gap_x < best_gap:
                    best_gap = gap_x
                    pair_j = bj
        used_b.add(bi)
        if pair_j is not None:
            used_b.add(pair_j)
            _, _, lx2, ly2, cw2, ch2 = kept_single[pair_j]
            ux0, uy0 = min(lx1, lx2), min(ly1, ly2)
            ux1, uy1 = max(lx1 + cw1, lx2 + cw2), max(ly1 + ch1, ly2 + ch2)
            crop = gray[max(0, uy0 - 3) : min(ih, uy1 + 3), max(0, ux0 - 3) : min(iw, ux1 + 3)]
            if crop.size > 0:
                crop = cv2.copyMakeBorder(crop, 4, 4, 6, 6, cv2.BORDER_CONSTANT, value=int(np.percentile(crop, 88)))
            filtered_blobs.append((0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1), crop, True))
        else:
            crop = gray[max(0, ly1 - 3) : min(ih, ly1 + ch1 + 3), max(0, lx1 - 3) : min(iw, lx1 + cw1 + 3)]
            filtered_blobs.append((gx1, gy1, crop, False))
    return filtered_blobs


def _discover_opamp_exterior_digit_cands(
    gray: np.ndarray,
    binary: np.ndarray,
    tri_info: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], Any],
    leads: Sequence[Dict[str, Any]],
    *,
    max_pin: int = 14,
) -> List[Tuple[int, float, float]]:
    """
    Erase long wires and the op-amp triangle body inside a local ROI so isolated
    exterior pin-number glyphs (`1`..`14`) pop out cleanly as connected components,
    then batch-recognize them with CRNN.
    """
    if not leads:
        return []
    kept_single = _extract_opamp_exterior_glyph_blobs(binary, tri_info, leads)
    if not kept_single:
        return []
    filtered_blobs = _pair_and_crop_opamp_digit_blobs(gray, kept_single)
    if not filtered_blobs:
        return []

    single_idxs = [i for i, b in enumerate(filtered_blobs) if not b[3]]
    pair_idxs = [i for i, b in enumerate(filtered_blobs) if b[3]]
    rec_pins: List[Optional[int]] = [None] * len(filtered_blobs)
    if single_idxs:
        for i, pv in zip(single_idxs, _recognize_isolated_pin_crops([filtered_blobs[i][2] for i in single_idxs], max_pin=max_pin)):
            rec_pins[i] = pv
    if pair_idxs:
        for i, pv in zip(
            pair_idxs,
            _recognize_isolated_pin_crops([filtered_blobs[i][2] for i in pair_idxs], max_pin=max_pin, strip_borders=False),
        ):
            rec_pins[i] = pv
    return [(int(pval), gx, gy) for (gx, gy, _, _), pval in zip(filtered_blobs, rec_pins) if pval is not None]


# ---------------------------------------------------------------------------
# 4. Boxed op-amp -> rectangular IC reclassification
#    Ablation (`_maybe_reclassify_boxed_opamp_as_ic` -> noop):
#      eval20 n_f1 0.7972 -> 0.7850 (-0.0122), ic_pos_r 0.8943 -> 0.8699 (-0.0244),
#      ic_net_acc 0.7347 -> 0.7041 (-0.0306).  ESSENTIAL — KEEP.
# ---------------------------------------------------------------------------


def _maybe_reclassify_boxed_opamp_as_ic(
    gray: np.ndarray,
    clean_bin: np.ndarray,
    el: Element,
    snap_cache: Optional[_SnapCache] = None,
) -> None:
    """
    Reclassify an `opamp` that is really a boxed 4-walled rectangular IC with an internal
    amplifier triangle (e.g. TA7061AP, HA1201) back to `ic`.
    """
    _ = gray
    _, _, _, _, _, _, tri_fit_ok = _fit_opamp_triangle_geom(clean_bin, el.bbox)
    snapped_sq, valid_sq = _snap_ic_frame_cached(clean_bin, el.bbox, snap_cache)
    sq_walls_min = min(measure_ic_frame_walls(clean_bin, snapped_sq))
    tight_box_match = (
        snapped_sq[2] <= int(el.bbox[2] * 1.25) + 12
        and snapped_sq[3] <= int(el.bbox[3] * 1.25) + 12
        and snapped_sq[2] >= int(el.bbox[2] * 0.65)
        and snapped_sq[3] >= int(el.bbox[3] * 0.65)
    )
    is_boxed_rect_ic = valid_sq and (
        (not tri_fit_ok and sq_walls_min >= 0.90)
        or (tri_fit_ok and tight_box_match and sq_walls_min >= 0.94)
    )
    if not is_boxed_rect_ic:
        return
    el.comp_type = "ic"
    el.bbox = snapped_sq
    el.cx = snapped_sq[0] + 0.5 * snapped_sq[2]
    el.cy = snapped_sq[1] + 0.5 * snapped_sq[3]
    el.rotation = "R0" if snapped_sq[2] >= snapped_sq[3] else "R90"
    if el.ic is not None:
        el.ic.ic_shape = None
        el.ic.apex_dir = None


# ---------------------------------------------------------------------------
# 5. Legacy triangle promotion, +/- input polarity glyph detection & sloped-edge
#    extrapolation (0.0 Δ on Golden/eval20/wire_audit; retained for active unowned
#    unit tests in test_connected_wires_and_opamps, test_iter3_algo_fixes, and
#    test_ic_pins_and_routing).
# ---------------------------------------------------------------------------


def _classify_opamp_polarity_patch(sub: np.ndarray) -> Tuple[str, float]:
    """Classify a local interior patch next to an op-amp base input as ``'+'``, ``'-'``, or ``'?'``."""
    n_l, _, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    best_kind, best_conf = "?", 0.0
    sh, sw = sub.shape[:2]
    for lid in range(1, n_l):
        bx_c = int(st[lid, cv2.CC_STAT_LEFT])
        by_c = int(st[lid, cv2.CC_STAT_TOP])
        bw_c = int(st[lid, cv2.CC_STAT_WIDTH])
        bh_c = int(st[lid, cv2.CC_STAT_HEIGHT])
        area_c = int(st[lid, cv2.CC_STAT_AREA])
        if area_c < 4 or max(bw_c, bh_c) < 4 or bw_c >= sw - 1 or bh_c >= sh - 1:
            continue
        aspect = bw_c / float(max(1, bh_c))
        fill = area_c / float(max(1, bw_c * bh_c))
        if aspect >= 1.85 and bh_c <= max(5, int(round(bw_c * 0.55))) and fill >= 0.45:
            conf = min(1.0, aspect * 0.35)
            if conf > best_conf:
                best_kind, best_conf = "-", conf
        elif 0.62 <= aspect <= 1.60 and bw_c >= 5 and bh_c >= 5 and 0.18 <= fill <= 0.72:
            sub_cc = sub[by_c : by_c + bh_c, bx_c : bx_c + bw_c]
            mid_r, mid_c = bh_c // 2, bw_c // 2
            h_cov = float((sub_cc[max(0, mid_r - 1) : min(bh_c, mid_r + 2), :] > 0).any(axis=0).mean())
            v_cov = float((sub_cc[:, max(0, mid_c - 1) : min(bw_c, mid_c + 2)] > 0).any(axis=1).mean())
            if h_cov >= 0.75 and v_cov >= 0.75:
                conf = 0.5 * (h_cov + v_cov)
                if conf > best_conf:
                    best_kind, best_conf = "+", conf
    return best_kind, best_conf


def _detect_opamp_input_polarities(
    binary: np.ndarray,
    v_base_a: Tuple[float, float],
    v_base_b: Tuple[float, float],
    v_apex: Tuple[float, float],
    apex_dir: str,
    leads: List[Dict[str, Any]],
) -> Optional[bool]:
    """
    Inspect the interior of the op-amp triangle immediately inward of the two flat-base
    input leads to detect `+` and `-` polarity glyphs.

    Ablation: 0.0 Δ on Golden/eval20/wire_audit; retained for active unit test
    `tests/test_connected_wires_and_opamps.py::test_triangular_opamp_polarity_flip_and_ic_misclassification_rescue`.
    """
    base_side = {"R": "L", "L": "R", "U": "B", "D": "T"}[apex_dir]
    base_leads = [ld for ld in leads if ld.get("side") == base_side]
    if len(base_leads) != 2:
        return None
    base_leads.sort(key=lambda d: float(d["y"]) if apex_dir in ("R", "L") else float(d["x"]))

    ih, iw = binary.shape[:2]
    ink = (binary > 0).astype(np.uint8)
    tri_span = max(
        20.0,
        abs(v_apex[0] - 0.5 * (v_base_a[0] + v_base_b[0]))
        if apex_dir in ("R", "L")
        else abs(v_apex[1] - 0.5 * (v_base_a[1] + v_base_b[1])),
    )
    depth_min = max(4, int(round(tri_span * 0.05)))
    depth_max = max(16, min(32, int(round(tri_span * 0.30))))
    half_lat = max(7, min(15, int(round(tri_span * 0.14))))

    scores: List[Tuple[str, float]] = []
    for ld in base_leads:
        lx, ly = int(round(float(ld["x"]))), int(round(float(ld["y"])))
        if apex_dir == "R":
            x0, x1, y0, y1 = min(iw, lx + depth_min), min(iw, lx + depth_max), max(0, ly - half_lat), min(ih, ly + half_lat + 1)
        elif apex_dir == "L":
            x0, x1, y0, y1 = max(0, lx - depth_max), max(0, lx - depth_min), max(0, ly - half_lat), min(ih, ly + half_lat + 1)
        elif apex_dir == "D":
            x0, x1, y0, y1 = max(0, lx - half_lat), min(iw, lx + half_lat + 1), min(ih, ly + depth_min), min(ih, ly + depth_max)
        else:
            x0, x1, y0, y1 = max(0, lx - half_lat), min(iw, lx + half_lat + 1), max(0, ly - depth_max), max(0, ly - depth_min)
        scores.append(_classify_opamp_polarity_patch(ink[y0:y1, x0:x1] * 255) if (x1 - x0 >= 5 and y1 - y0 >= 5) else ("?", 0.0))

    k0, k1 = scores[0][0], scores[1][0]
    if (k0, k1) in (("-", "+"), ("-", "?"), ("?", "+")):
        base_leads[0]["input_polarity"], base_leads[1]["input_polarity"] = "-", "+"
        return False
    if (k0, k1) in (("+", "-"), ("+", "?"), ("?", "-")):
        base_leads[0]["input_polarity"], base_leads[1]["input_polarity"] = "+", "-"
        return True
    return None


def _annotate_opamp_triangle(
    element: Element,
    clean_bin: np.ndarray,
    tri_info: _TriInfo,
    leads: List[Dict[str, Any]],
) -> None:
    """Detect input polarities on `leads` and record triangle geometry on `element`."""
    va_t, vb_t, vapex_t, apex_dir_t = tri_info
    pol_flipped = _detect_opamp_input_polarities(clean_bin, va_t, vb_t, vapex_t, apex_dir_t, leads)
    ic = element.ensure_ic()
    ic.ic_shape = "triangle"
    ic.apex_dir = apex_dir_t
    ic.tri_vertices = _round_tri_vertices(va_t, vb_t, vapex_t)
    element.vector_evidence["ic_shape"] = "triangle"
    element.vector_evidence["apex_dir"] = apex_dir_t
    if pol_flipped is not None:
        ic.invert_polarity_flipped = bool(pol_flipped)


def _promote_triangular_multi_pin_ic(
    clean_bin: np.ndarray,
    el: Element,
    bw: Any,
    bh: Any,
    has_nn_ic_pins: Union[bool, Callable[[], bool]],
) -> bool:
    """
    Promote a YOLO `ic` box that is really a strongly drawn triangle to
    `ic_shape = "triangle"` (or `opamp` when small & zero-NN).

    Ablation: 0.0 Δ on Golden/eval20/wire_audit; retained for active unit tests
    (`test_connected_wires_and_opamps`, `test_iter3_algo_fixes`).
    """
    va_c, vb_c, vapex_c, tri_dir_c, tri_fill_c, tri_wc_c, tri_ok_c = _fit_opamp_triangle_geom(clean_bin, el.bbox)
    if not (
        tri_ok_c
        and tri_fill_c >= 0.72
        and min(tri_wc_c) >= 0.55
        and _is_isosceles_opamp_triangle(va_c, vb_c, vapex_c, tri_dir_c)
    ):
        return False
    txs_c = [va_c[0], vb_c[0], vapex_c[0]]
    tys_c = [va_c[1], vb_c[1], vapex_c[1]]
    tw_c = max(txs_c) - min(txs_c)
    th_c = max(tys_c) - min(tys_c)
    rect_wc_c = measure_ic_frame_walls(clean_bin, el.bbox)
    perp_rect_ok = (
        (max(rect_wc_c[0], rect_wc_c[1]) < 0.60)
        if tri_dir_c in ("L", "R")
        else (max(rect_wc_c[2], rect_wc_c[3]) < 0.60)
    )
    if not (
        tw_c >= 0.65 * bw
        and th_c >= 0.65 * bh
        and sum(1 for c in rect_wc_c if c >= 0.55) < 3
        and perp_rect_ok
    ):
        return False
    ih_c, iw_c = clean_bin.shape[:2]
    tx0_c = max(0, int(round(min(txs_c))))
    ty0_c = max(0, int(round(min(tys_c))))
    tx1_c = min(iw_c - 1, int(round(max(txs_c))))
    ty1_c = min(ih_c - 1, int(round(max(tys_c))))
    el.bbox = (tx0_c, ty0_c, max(1, tx1_c - tx0_c), max(1, ty1_c - ty0_c))
    el.cx = tx0_c + 0.5 * (tx1_c - tx0_c)
    el.cy = ty0_c + 0.5 * (ty1_c - ty0_c)
    el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir_c]
    ic = el.ensure_ic()
    ic.ic_shape = "triangle"
    ic.apex_dir = tri_dir_c
    ic.tri_vertices = _round_tri_vertices(va_c, vb_c, vapex_c)
    el.vector_evidence["ic_shape"] = "triangle"
    el.vector_evidence["apex_dir"] = tri_dir_c
    if max(tw_c, th_c) < 240:
        has_nn = has_nn_ic_pins() if callable(has_nn_ic_pins) else bool(has_nn_ic_pins)
        if not has_nn:
            el.comp_type = "opamp"
    return True


def _extrapolate_tri_edge_sequence(leads: List[Dict[str, Any]]) -> None:
    """
    On multi-pin triangular ICs, fill unlabeled leads along a sloped side when >= 3
    OCR-confirmed pins already form an exact step +/-1 arithmetic progression.

    Ablation: 0.0 Δ on Golden/eval20/wire_audit; retained for direct unit test
    `tests/test_ic_pins_and_routing.py::test_pitch_gapped_dip_sequence_and_tri_edge_extrapolation`.
    """
    used_nums = {int(ld["pin"]) for ld in leads if ld.get("pin") and str(ld["pin"]).isdigit()}
    for sd in ("T", "B", "L", "R"):
        ax_k = "x" if sd in ("T", "B") else "y"
        s_lds = sorted([ld for ld in leads if ld["side"] == sd], key=lambda d: float(d[ax_k]))
        if len(s_lds) < 4:
            continue
        obs = [(i, int(ld["ocr_pin"]), float(ld[ax_k])) for i, ld in enumerate(s_lds) if ld.get("ocr_pin") is not None]
        if len(obs) < 3 or len(obs) == len(s_lds):
            continue
        med_p = _median_pin_pitch(
            [float(ld[ax_k]) for ld in s_lds], min_diff=10.0, default=0.0, already_sorted=True
        )
        if med_p <= 0.0:
            continue
        x0 = float(s_lds[0][ax_k])
        slots = [int(round((float(ld[ax_k]) - x0) / med_p)) for ld in s_lds]
        best_step: Optional[int] = None
        best_start: Optional[int] = None
        for step in (1, -1):
            starts = [val - step * slots[idx] for idx, val, _ in obs]
            if len(set(starts)) == 1:
                best_step = step
                best_start = starts[0]
                break
        if best_step is None or best_start is None:
            continue
        for idx, ld in enumerate(s_lds):
            if ld.get("pin"):
                continue
            cand_p = best_start + best_step * slots[idx]
            if 1 <= cand_p <= 40 and cand_p not in used_nums:
                ld["pin"] = str(cand_p)
                ld["source"] = "tri_seq"
                used_nums.add(cand_p)


__all__ = [
    "_annotate_opamp_triangle",
    "_cluster_lead_indices",
    "_complete_nn_opamp_leads",
    "_complete_nn_rect_ic_leads",
    "_complete_nn_triangle_ic_leads",
    "_detect_opamp_input_polarities",
    "_detect_opamp_perimeter_leads",
    "_detect_rect_perimeter_leads",
    "_discover_opamp_exterior_digit_cands",
    "_extract_legacy_opamp_leads",
    "_extrapolate_tri_edge_sequence",
    "_mask_exterior_alpha_text_for_ic",
    "_maybe_reclassify_boxed_opamp_as_ic",
    "_merge_hybrid_rect_leads",
    "_nn_dip_needs_hybrid_completion",
    "_opamp_leads_horizontal",
    "_opamp_leads_vertical",
    "_promote_triangular_multi_pin_ic",
]
