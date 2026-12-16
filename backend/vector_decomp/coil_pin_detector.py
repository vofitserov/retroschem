"""
Pixel-Verified Coil / Inductor Edge-Pin Alignment & Middle-Tap Detector.

Operates on the clean black-ink binary mask (with Yamaha/Toshiba red/pink highlight
stripping) for every single-winding inductor (`comp_type == "ind"` / `"ind_tapped"`)
produced by YOLOv11n-pose or `magnetic_detector`:

1. **Exact Winding Axis & Body Isolation**:
   - Determines true winding orientation (`"V"` vs `"H"`) from aspect ratio,
     winding metadata, and exiting lead geometry — fixing mis-rotated YOLO boxes.
   - Isolates the true scalloped/helical winding connected component (`winding_mask`)
     from disconnected parallel ferrite/iron core bars, vertical/horizontal tuning
     slug arrows (`↑`), dashed RF shield cans, and adjacent text glyphs.

2. **Exact Outer-Edge End Pins (`p0`, `p1`)**:
   - Works uniformly across BOTH open-semicircle coils AND closed-loop helical coils:
     * **Axial-exit coils** (e.g. `L1..L5`, `L101..L104`, `L301`, `L701/L702`):
       probes the straight axial wire just outside each outer bbox edge and walks
       inward along the wire centerline until ink branches transversely into the
       first/last coil loop — snapping `p0`/`p1` to the exact outer loop edge!
     * **Side-exit / corner-lead coils** (e.g. RF/IF coils `T2`, `T3`, `T101`,
       Toshiba `L01/L03/L102`, Pioneer `L1/L4`): locates the outermost coil loop
       rows (`wy0`, `wy1`) and snaps `p0`/`p1` squarely onto the perpendicular
       end-lead exit points, eliminating YOLO's interior-body keypoints!
     * **Mixed-exit coils** (e.g. Toshiba `SA-400 L102`: top exits left, bottom
       exits down): resolves each end independently!
   - Orders end ports canonically top→bottom (`side="T"`, `"B"`) for vertical coils
     and left→right (`side="L"`, `"R"`) for horizontal coils, storing exact
     `"lead_exit_dir"` (`"T"|"B"|"L"|"R"`) for downstream line tracing.

3. **Strict Pixel-Verified Middle-Tap Detection (`tap`, `tap1`, `tap2`)**:
   - Probes BOTH sides perpendicular to the coil axis strictly across the interior
     `18%..82%` body span (strictly excluded from the end leads `p0` and `p1`).
   - Requires ALL 7 geometric + ink locks (including BOTH-sided clean flanking
     whitespace `max(flank_pos, flank_neg) <= 0.28`) so genuine middle taps
     (center taps and RF impedance-matching taps at ~20%..80%) are detected with
     ZERO false taps on ferrite/iron core bars, tuning slug arrows, 45° diagonal
     arrows, dashed shield cans, crossing pass-through wires, or touching text!
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .diode_verifier import extract_clean_black_ink
from .schema import DetectedElement, VectorGraph

# Canonical LTspice rotation for 3-pin tapped inductors matching `varres` 1-for-1:
#   R0   -> Vertical (1=T, 2=B), TAP on RIGHT
#   R180 -> Vertical (1=B, 2=T), TAP on LEFT
#   R90  -> Horizontal (1=R, 2=L), TAP on BOTTOM
#   R270 -> Horizontal (1=L, 2=R), TAP on TOP
TAP_SIDE_TO_ROT: Dict[str, str] = {
    "R": "R0",
    "L": "R180",
    "B": "R90",
    "T": "R270",
}


# ---------------------------------------------------------------------------
# Helpers: Stroke Width, Axis Detection & Mask Extraction
# ---------------------------------------------------------------------------

def _estimate_local_stroke_width(ink: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    """Estimate local wire/coil ink stroke width via distance transform."""
    h, w = ink.shape[:2]
    bx, by, bw, bh = bbox
    pad = max(12, int(round(0.35 * max(bw, bh))))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    patch = ink[y0:y1, x0:x1]
    if patch.size == 0 or not np.any(patch):
        return 2.4
    dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
    nz = dist[patch > 0]
    if nz.size < 10:
        return 2.4
    sw = float(np.percentile(nz, 75)) * 2.0
    return max(1.5, min(6.5, sw))


def _sample_mask(mask: np.ndarray, x: float, y: float, half_r: int = 1) -> bool:
    h, w = mask.shape[:2]
    ix, iy = int(round(x)), int(round(y))
    x0, x1 = max(0, ix - half_r), min(w, ix + half_r + 1)
    y0, y1 = max(0, iy - half_r), min(h, iy + half_r + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    return bool(np.any(mask[y0:y1, x0:x1]))


def _probe_edge_lead_strength(
    ink: np.ndarray, bx: int, by: int, bw: int, bh: int, side: str
) -> float:
    """Measure strongest outward straight wire signal exiting one side of bbox."""
    h, w = ink.shape[:2]
    reach = max(10, min(28, int(round(0.45 * max(bw, bh)))))
    if side == "T":
        y0, y1 = max(0, by - reach), max(0, by)
        x0, x1 = max(0, bx + 1), min(w, bx + bw - 1)
        strip = ink[y0:y1, x0:x1]
        if strip.size == 0 or (y1 - y0) < 5:
            return 0.0
        return float(np.max(strip.mean(axis=0)))
    if side == "B":
        y0, y1 = min(h, by + bh), min(h, by + bh + reach)
        x0, x1 = max(0, bx + 1), min(w, bx + bw - 1)
        strip = ink[y0:y1, x0:x1]
        if strip.size == 0 or (y1 - y0) < 5:
            return 0.0
        return float(np.max(strip.mean(axis=0)))
    if side == "L":
        x0, x1 = max(0, bx - reach), max(0, bx)
        y0, y1 = max(0, by + 1), min(h, by + bh - 1)
        strip = ink[y0:y1, x0:x1]
        if strip.size == 0 or (x1 - x0) < 5:
            return 0.0
        return float(np.max(strip.mean(axis=1)))
    x0, x1 = min(w, bx + bw), min(w, bx + bw + reach)
    y0, y1 = max(0, by + 1), min(h, by + bh - 1)
    strip = ink[y0:y1, x0:x1]
    if strip.size == 0 or (x1 - x0) < 5:
        return 0.0
    return float(np.max(strip.mean(axis=1)))


def _determine_coil_axis(el: DetectedElement, ink: np.ndarray) -> str:
    """
    Determine exact coil winding axis ('V' = loops stacked along Y, 'H' = along X),
    correcting mis-rotated YOLO boxes (e.g. tall vertical RF coils predicted as R270).
    """
    bx, by, bw, bh = el.bbox
    bw_f, bh_f = float(max(1, bw)), float(max(1, bh))

    if bh_f >= 1.32 * bw_f:
        return "V"
    if bw_f >= 1.32 * bh_f:
        return "H"

    ann_axis = str(
        (el.annotations or {}).get("winding_axis")
        or (el.vector_evidence or {}).get("winding_axis")
        or ""
    ).upper()
    if ann_axis in ("V", "H"):
        return ann_axis

    tb_score = _probe_edge_lead_strength(ink, bx, by, bw, bh, "T") + _probe_edge_lead_strength(
        ink, bx, by, bw, bh, "B"
    )
    lr_score = _probe_edge_lead_strength(ink, bx, by, bw, bh, "L") + _probe_edge_lead_strength(
        ink, bx, by, bw, bh, "R"
    )
    if tb_score >= lr_score + 0.35:
        return "V"
    if lr_score >= tb_score + 0.35:
        return "H"

    rot = str(el.rotation or "R0").upper()
    if rot in ("R0", "R180", "M0", "M180"):
        return "V"
    if rot in ("R90", "R270", "M90", "M270"):
        return "H"
    return "V" if bh >= bw else "H"


def _row_x_stats(mask_box: np.ndarray) -> Tuple[float, float, int, float]:
    """
    For a binary patch in canonical vertical orientation, compute:
      (med_row_xspan, p85_row_xspan, y_span, multi_run_frac)
    """
    ys = np.flatnonzero(np.any(mask_box > 0, axis=1))
    if ys.size == 0:
        return 0.0, 0.0, 0, 0.0
    spans: List[int] = []
    multi = 0
    for y in ys:
        xs = np.flatnonzero(mask_box[y] > 0)
        if xs.size == 0:
            continue
        spans.append(int(xs[-1] - xs[0] + 1))
        if xs.size >= 2 and int(np.sum(np.diff(xs) > 1)) >= 1:
            multi += 1
    if not spans:
        return 0.0, 0.0, 0, 0.0
    arr = np.array(spans, dtype=np.float32)
    return (
        float(np.median(arr)),
        float(np.percentile(arr, 85)),
        int(ys[-1] - ys[0] + 1),
        float(multi) / float(len(spans)),
    )


def _extract_winding_and_core_masks(
    work_ink: np.ndarray,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    sw: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]:
    """
    In canonical vertical coordinates (`work_ink` already transposed for horizontal coils),
    extract a padded local ROI `(winding_mask, core_bars_mask, full_roi, rx0, ry0)`.
    """
    ih, iw = work_ink.shape[:2]
    pad_x = max(52, int(round(max(2.0 * bw, 0.90 * bh))))
    pad_y = max(36, int(round(0.65 * bh)))
    rx0 = max(0, bx - pad_x)
    rx1 = min(iw, bx + bw + pad_x)
    ry0 = max(0, by - pad_y)
    ry1 = min(ih, by + bh + pad_y)
    if rx1 - rx0 < 10 or ry1 - ry0 < 10:
        return None

    full_roi = (work_ink[ry0:ry1, rx0:rx1] > 0).astype(np.uint8)
    if not np.any(full_roi):
        return None

    n_cc, cc_lbl = cv2.connectedComponents(full_roi, connectivity=8)
    if n_cc <= 1:
        return None

    lx0 = max(0, bx - rx0)
    ly0 = max(0, by - ry0)
    lx1 = min(rx1 - rx0, bx + bw - rx0)
    ly1 = min(ry1 - ry0, by + bh - ry0)
    if lx1 <= lx0 or ly1 <= ly0:
        return None

    box_lbl = cc_lbl[ly0:ly1, lx0:lx1]
    cids = [int(v) for v in np.unique(box_lbl) if v > 0]
    if not cids:
        return None

    cand_info: List[Dict[str, Any]] = []
    thin_bar_thresh = max(4.6, 1.95 * sw)

    for cid in cids:
        in_box = (box_lbl == cid).astype(np.uint8)
        px_in = int(np.count_nonzero(in_box))
        if px_in < 6:
            continue
        med_xs, p85_xs, y_span, multi_frac = _row_x_stats(in_box)
        xs_all = np.flatnonzero(np.any(in_box > 0, axis=0))
        x_min_c = int(xs_all[0])
        x_max_c = int(xs_all[-1])
        x_span = x_max_c - x_min_c + 1
        y_frac = float(y_span) / float(max(1, ly1 - ly0))

        # Straight parallel ferrite/iron core bar or vertical tuning slug arrow (`↑`)
        is_core_bar = (
            med_xs <= thin_bar_thresh
            and p85_xs <= max(7.5, 2.8 * sw)
            and multi_frac <= 0.16
            and y_frac >= 0.34
            and x_span <= max(12, int(round(3.6 * sw)))
        )

        # Winding score strongly prefers wide scalloped/looped bodies over straight core bars
        score = float(px_in) * (0.4 + y_frac)
        if not is_core_bar:
            score *= 1.0 + 1.8 * min(1.0, x_span / max(8.0, 0.45 * bw)) + 2.2 * multi_frac
        else:
            score *= 0.08

        cand_info.append({
            "cid": cid,
            "px_in": px_in,
            "med_xs": med_xs,
            "p85_xs": p85_xs,
            "x_min": x_min_c,
            "x_max": x_max_c,
            "x_span": x_span,
            "y_span": y_span,
            "y_frac": y_frac,
            "multi_frac": multi_frac,
            "is_core_bar": is_core_bar,
            "score": score,
        })

    if not cand_info:
        return None

    cand_info.sort(key=lambda d: d["score"], reverse=True)
    main = cand_info[0]
    winding_cids = {main["cid"]}

    m_x0, m_x1 = main["x_min"], main["x_max"]
    m_w = max(1, m_x1 - m_x0 + 1)
    core_cids = set()
    for info in cand_info[1:]:
        if info["is_core_bar"]:
            ov = max(0, min(info["x_max"], m_x1) - max(info["x_min"], m_x0) + 1)
            if ov < 0.45 * info["x_span"]:
                core_cids.add(info["cid"])
                continue
        ov = max(0, min(info["x_max"], m_x1 + 2) - max(info["x_min"], m_x0 - 2) + 1)
        if ov >= 0.55 * max(1, info["x_span"]) and (not info["is_core_bar"]) and info["px_in"] >= 12:
            if info["x_span"] >= 0.45 * m_w or info["multi_frac"] >= 0.15:
                winding_cids.add(info["cid"])

    ext_pad = max(14, int(round(0.45 * bw)))
    ex0 = max(0, lx0 - ext_pad)
    ex1 = min(rx1 - rx0, lx1 + ext_pad)
    ext_lbl = cc_lbl[ly0:ly1, ex0:ex1]
    for cid_v in np.unique(ext_lbl):
        cid = int(cid_v)
        if cid <= 0 or cid in winding_cids or cid in core_cids:
            continue
        sub = (ext_lbl == cid).astype(np.uint8)
        if int(np.count_nonzero(sub)) < 10:
            continue
        med_xs, p85_xs, y_span, multi_frac = _row_x_stats(sub)
        if (
            med_xs <= thin_bar_thresh
            and p85_xs <= max(8.0, 2.8 * sw)
            and multi_frac <= 0.16
            and float(y_span) >= 0.38 * float(max(1, ly1 - ly0))
        ):
            full_ys = np.flatnonzero(np.any(cc_lbl == cid, axis=1))
            if full_ys.size > 0 and (int(full_ys[-1] - full_ys[0]) <= max(bh * 1.9, bh + 45)):
                core_cids.add(cid)

    winding_mask = np.isin(cc_lbl, list(winding_cids)).astype(np.uint8)
    core_bars_mask = np.isin(cc_lbl, list(core_cids)).astype(np.uint8) if core_cids else np.zeros_like(full_roi)
    return winding_mask, core_bars_mask, full_roi, rx0, ry0


# ---------------------------------------------------------------------------
# Straight Wire Ray Tracer (with Separate Left/Right Flanking Whitespace!)
# ---------------------------------------------------------------------------

def _trace_straight_wire_ray(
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
    max_start_gap: float = 3.0,
    max_gap: int = 1,
    allow_drift: bool = True,
) -> Dict[str, float]:
    """
    Trace an orthogonal straight wire ray on `body_mask` starting at `(ox, oy)` along `(ux, uy)`.
    Measures BOTH sides of the flanking corridor separately (`flank_pos`, `flank_neg`) so
    one-sided text glyphs (e.g. `µ`, `5P`) touching a coil are cleanly rejected!
    """
    h, w = body_mask.shape[:2]
    px, py = -uy, ux
    hit_r = max(1, int(round(0.35 * sw)))
    max_perp = max(5, int(round(2.8 * sw)))
    flank_lo = max(3, int(round(1.65 * sw)))
    flank_hi = max(flank_lo + 3, int(round(3.6 * sw)))

    cx = ox
    cy = oy
    gap = 0
    started = False
    first_s = s_start
    last_s = s_start
    thicks: List[float] = []
    flanks_pos: List[float] = []
    flanks_neg: List[float] = []
    perp_coords: List[float] = []

    s = float(s_start)
    while s <= s_max:
        qx = cx + s * ux
        qy = cy + s * uy
        if qx < 1 or qx >= w - 1 or qy < 1 or qy >= h - 1:
            break

        hit = _sample_mask(body_mask, qx, qy, half_r=hit_r)
        if (not hit) and started and allow_drift:
            for d_shift in (-1.0, 1.0):
                tx = qx + d_shift * px
                ty = qy + d_shift * py
                if 1 <= tx < w - 1 and 1 <= ty < h - 1 and _sample_mask(body_mask, tx, ty, half_r=0):
                    cx += 0.5 * d_shift * px
                    cy += 0.5 * d_shift * py
                    qx = cx + s * ux
                    qy = cy + s * uy
                    hit = True
                    break

        if hit:
            if not started:
                started = True
                first_s = s
            last_s = s
            gap = 0

            pos_w = 0
            for d in range(1, max_perp + 1):
                if _sample_mask(body_mask, qx + d * px, qy + d * py, half_r=0):
                    pos_w = d
                else:
                    break
            neg_w = 0
            for d in range(1, max_perp + 1):
                if _sample_mask(body_mask, qx - d * px, qy - d * py, half_r=0):
                    neg_w = d
                else:
                    break
            thick = float(pos_w + neg_w + 1)
            if thick <= max(6.0, 2.5 * sw):
                center_shift = 0.5 * (pos_w - neg_w)
                if allow_drift and abs(center_shift) <= 1.5:
                    cx += 0.4 * center_shift * px
                    cy += 0.4 * center_shift * py
                perp_val = (qx + center_shift * px) * abs(px) + (qy + center_shift * py) * abs(py)
                perp_coords.append(perp_val)
            thicks.append(thick)

            # Track +perp and -perp flanking ink densities separately on `full_mask`!
            for sgn, flist in ((1.0, flanks_pos), (-1.0, flanks_neg)):
                f_tot = 0
                f_hit = 0
                for d in range(flank_lo, flank_hi + 1):
                    fx = int(round(qx + sgn * d * px))
                    fy = int(round(qy + sgn * d * py))
                    if 0 <= fx < w and 0 <= fy < h:
                        f_tot += 1
                        if full_mask[fy, fx] > 0:
                            f_hit += 1
                flist.append(float(f_hit) / float(max(1, f_tot)))
        else:
            if started:
                gap += 1
                if gap > max_gap:
                    break
            else:
                if (s - s_start) > max_start_gap:
                    break
        s += 1.0

    default_perp = oy if abs(ux) > 0.5 else ox
    if not started:
        return {
            "run_len": 0.0,
            "med_thick": 99.0,
            "max_thick": 99.0,
            "flank_mean": 1.0,
            "flank_max": 1.0,
            "perp_coord": default_perp,
            "end_s": s_start,
        }

    run_len = max(0.0, last_s - first_s + 1.0)
    n_st = len(thicks)
    core_n = max(1, int(round(0.75 * n_st)))
    med_t = float(np.median(thicks[:core_n])) if thicks else 99.0
    max_t = float(np.percentile(thicks[:core_n], 90)) if thicks else 99.0
    fp = float(np.mean(flanks_pos[:core_n])) if flanks_pos else 1.0
    fn = float(np.mean(flanks_neg[:core_n])) if flanks_neg else 1.0
    avg_perp = float(np.median(perp_coords[:core_n])) if perp_coords else default_perp
    return {
        "run_len": run_len,
        "med_thick": med_t,
        "max_thick": max_t,
        "flank_mean": 0.5 * (fp + fn),
        "flank_max": max(fp, fn),
        "perp_coord": avg_perp,
        "end_s": last_s,
    }


# ---------------------------------------------------------------------------
# Winding Wall Bounds + Exact Outer-Edge End Pin Detection (Axial & Side-Exit!)
# ---------------------------------------------------------------------------

def _measure_winding_x_walls(
    winding_mask: np.ndarray,
    lx0: int,
    ly0: int,
    bw: int,
    bh: int,
) -> Optional[Tuple[float, float]]:
    """
    Compute tight left/right walls `(wx0, wx1)` of the coil loops inside `el.bbox`
    using percentiles over interior rows so protruding side wires cannot pull walls outward.
    """
    rh, rw = winding_mask.shape[:2]
    bx0 = max(0, lx0 - 2)
    bx1 = min(rw, lx0 + bw + 2)
    by0 = max(0, ly0)
    by1 = min(rh, ly0 + bh)

    box = winding_mask[by0:by1, bx0:bx1]
    if box.size == 0 or not np.any(box):
        return None

    ys_in = np.flatnonzero(np.any(box > 0, axis=1))
    if ys_in.size < 4:
        return None

    y_first = int(ys_in[0])
    y_last = int(ys_in[-1])
    span = max(1, y_last - y_first)
    lo_r = y_first + int(round(0.08 * span))
    hi_r = y_last - int(round(0.08 * span))
    if hi_r <= lo_r + 2:
        lo_r, hi_r = y_first, y_last

    xmins: List[float] = []
    xmaxs: List[float] = []
    for y in range(lo_r, hi_r + 1):
        xs = np.flatnonzero(box[y] > 0)
        if xs.size == 0:
            continue
        xmins.append(float(xs[0] + bx0))
        xmaxs.append(float(xs[-1] + bx0))
    if not xmins:
        return None

    # Use 8th / 92nd percentile so open-semicircle loops (where one side is open on half the rows!)
    # STILL capture the full left wall and full right wall of the coil body cleanly!
    wx0 = float(np.percentile(xmins, 8))
    wx1 = float(np.percentile(xmaxs, 92))
    if wx1 - wx0 < 4.0:
        wx0, wx1 = float(min(xmins)), float(max(xmaxs))
    return wx0, wx1


def _probe_axial_end_pin(
    winding_mask: np.ndarray,
    full_roi: np.ndarray,
    end_kind: str,
    wx0: float,
    wx1: float,
    ly0: int,
    bh: int,
    sw: float,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Probe for a straight axial wire exiting straight UP (`end_kind == "T"`) or DOWN (`"B"`)
    just outside the bbox edge, then walk INWARD along the wire centerline until the coil
    loop branches transversely away from the wire corridor!

    Works identically on open-semicircle coils AND closed-loop helical coils (never stops
    1 loop early on an open semicircle apex!).

    Returns `(x_wire, y_branch_edge, score, run_len)` or `None`.
    """
    rh, rw = winding_mask.shape[:2]
    coil_w = max(6.0, wx1 - wx0)
    y_box_edge = float(ly0) if end_kind == "T" else float(ly0 + bh)
    out_uy = -1.0 if end_kind == "T" else 1.0
    in_step = 1 if end_kind == "T" else -1

    # Probe starting lines just outside / right on the bbox outer edge
    probe_offsets = (-2.0, 0.0, 3.0) if end_kind == "T" else (2.0, 0.0, -3.0)
    x_lo = max(1, int(math.floor(wx0)) - 2)
    x_hi = min(rw - 2, int(math.ceil(wx1)) + 2)
    s_max = float(max(24, min(60, int(round(0.85 * bh)))))

    hits: List[Tuple[float, float, float, float]] = []  # (score, x_c, run_len, y_probe)
    for dy_p in probe_offsets:
        yp = max(1.0, min(float(rh - 2), y_box_edge + dy_p))
        for xi in range(x_lo, x_hi + 1):
            if not _sample_mask(winding_mask, float(xi), yp, half_r=1):
                continue
            tr = _trace_straight_wire_ray(
                winding_mask, full_roi, float(xi), yp, 0.0, out_uy,
                s_start=1.0, s_max=s_max, sw=sw, max_start_gap=2.0, max_gap=1,
            )
            run_l = tr["run_len"]
            # Check if wire runs straight to image edge OR meets a perpendicular bus stub
            near_border = (end_kind == "T" and yp - run_l <= 3.0) or (end_kind == "B" and yp + run_l >= rh - 4.0)
            min_ax = 3.0 if near_border else max(5.0, 1.9 * sw)
            if run_l >= min_ax and tr["med_thick"] <= max(6.5, 2.6 * sw) and tr["flank_mean"] <= 0.48:
                # Prefer strong outward straight wire closer to bbox edge
                sc = run_l * (1.25 - 0.5 * tr["flank_mean"]) - 0.20 * abs(dy_p)
                hits.append((sc, tr["perp_coord"], run_l, yp))
        if hits:
            break  # Found crisp axial wire at outermost probe!

    if not hits:
        return None

    hits.sort(key=lambda t: t[0], reverse=True)
    best_x = hits[0][1]
    cluster_x = [h[1] for h in hits if abs(h[1] - best_x) <= max(3.0, sw)]
    x_wire = float(np.median(cluster_x))
    best_score = hits[0][0]
    best_run = hits[0][2]
    y_start = int(round(hits[0][3]))

    # Walk INWARD from the straight axial wire until coil-column ink branches transversely
    # outside the straight wire corridor `[x_wire - wire_half .. x_wire + wire_half]`!
    wire_half = max(3.2, 1.45 * sw)
    col0 = max(0, int(math.floor(wx0)) - 2)
    col1 = min(rw, int(math.ceil(wx1)) + 3)

    # Allow walking slightly outward first if YOLO's box was slightly tight on the outer loop!
    max_out = max(4, min(10, int(round(0.14 * bh))))
    y_walk_start = y_start
    for step_o in range(1, max_out + 1):
        yy = y_start - in_step * step_o
        if yy < 1 or yy >= rh - 1:
            break
        xs = np.flatnonzero(winding_mask[yy, col0:col1] > 0)
        if xs.size == 0:
            break
        gx0 = float(col0 + xs[0])
        gx1 = float(col0 + xs[-1])
        # If even outside y_start we are STILL inside wide loop ink, back up to find the straight wire!
        if (x_wire - gx0) > wire_half or (gx1 - x_wire) > wire_half:
            y_walk_start = yy
        else:
            y_walk_start = yy
            break

    # Now walk INWARD from y_walk_start up to 38% of bbox height to find exact loop start row
    max_in = max(8, int(round(0.38 * bh)))
    y_branch: Optional[float] = None
    for step_i in range(0, max_in + 1):
        yy = y_walk_start + in_step * step_i
        if yy < 0 or yy >= rh:
            break
        xs = np.flatnonzero(winding_mask[yy, col0:col1] > 0)
        if xs.size == 0:
            continue
        gx0 = float(col0 + xs[0])
        gx1 = float(col0 + xs[-1])
        # Branch detected as soon as coil curve steps > wire_half beyond the straight wire corridor!
        if (x_wire - gx0) > wire_half or (gx1 - x_wire) > wire_half:
            # Verify next row also stays off-wire (ignore 1px antialiasing fuzz!)
            yy_nxt = yy + in_step
            if 0 <= yy_nxt < rh:
                xs_n = np.flatnonzero(winding_mask[yy_nxt, col0:col1] > 0)
                if xs_n.size > 0:
                    nx0 = float(col0 + xs_n[0])
                    nx1 = float(col0 + xs_n[-1])
                    if (x_wire - nx0) > wire_half or (nx1 - x_wire) > wire_half:
                        y_branch = float(yy)
                        break
            else:
                y_branch = float(yy)
                break

    if y_branch is None:
        y_branch = y_box_edge

    # Guard: never drift more than 0.26*bh inward past y_box_edge (keeps pin strictly on outer edge!)
    max_drift_in = max(6.0, 0.26 * float(bh))
    if end_kind == "T":
        y_branch = max(float(ly0) - 6.0, min(float(ly0) + max_drift_in, y_branch))
    else:
        y_branch = min(float(ly0 + bh) + 6.0, max(float(ly0 + bh) - max_drift_in, y_branch))

    return x_wire, y_branch, best_score, best_run


def _find_non_axial_outer_y(
    winding_mask: np.ndarray,
    end_kind: str,
    wx0: float,
    wx1: float,
    ly0: int,
    bh: int,
) -> float:
    """
    For a side-exit coil end (no straight axial wire sticking out), find the exact
    outermost ink row of `winding_mask` in the coil column near `ly0` / `ly0 + bh`.
    """
    rh, rw = winding_mask.shape[:2]
    col0 = max(0, int(math.floor(wx0)) - 2)
    col1 = min(rw, int(math.ceil(wx1)) + 3)
    pad = max(4, min(10, int(round(0.10 * bh))))
    y0 = max(0, ly0 - pad)
    y1 = min(rh, ly0 + bh + pad)
    sub = winding_mask[y0:y1, col0:col1]
    ys = np.flatnonzero(np.any(sub > 0, axis=1))
    if ys.size == 0:
        return float(ly0) if end_kind == "T" else float(ly0 + bh)
    if end_kind == "T":
        return float(y0 + int(ys[0]))
    return float(y0 + int(ys[-1]))


def _probe_side_end_pin(
    winding_mask: np.ndarray,
    full_roi: np.ndarray,
    end_kind: str,
    wx0: float,
    wx1: float,
    y_outer: float,
    coil_h: float,
    sw: float,
) -> Optional[Tuple[float, str, float, float, float]]:
    """
    Probe for a perpendicular side-exit lead (`L` or `R`) within the tight outer-edge
    band of the top (`end_kind == "T"`) or bottom (`end_kind == "B"`) coil end.
    Returns `(score, side_dir, x_exit, y_exit, run_len)` or `None`.
    """
    rh, rw = winding_mask.shape[:2]
    coil_w = max(6.0, wx1 - wx0)
    end_band = max(6, min(16, int(round(0.15 * coil_h))))
    if end_kind == "T":
        yb0 = max(1, int(math.floor(y_outer)) - 2)
        yb1 = min(rh - 2, int(math.ceil(y_outer)) + end_band)
    else:
        yb0 = max(1, int(math.floor(y_outer)) - end_band)
        yb1 = min(rh - 2, int(math.ceil(y_outer)) + 2)

    side_s_max = float(max(26, min(64, int(round(1.5 * coil_w)))))
    best_side: Optional[Tuple[float, str, float, float, float]] = None

    for s_name, s_ux, x_edge in (("L", -1.0, wx0), ("R", 1.0, wx1)):
        s_hits: List[Tuple[float, float, float]] = []
        for yi in range(yb0, yb1 + 1):
            if not _sample_mask(winding_mask, x_edge, float(yi), half_r=max(2, int(round(sw)))):
                continue
            tr = _trace_straight_wire_ray(
                winding_mask, full_roi, x_edge, float(yi), s_ux, 0.0,
                s_start=1.0, s_max=side_s_max, sw=sw, max_start_gap=3.0, max_gap=1,
            )
            run_l = tr["run_len"]
            near_border = (s_name == "L" and x_edge - run_l <= 3.0) or (s_name == "R" and x_edge + run_l >= rw - 4.0)
            min_s = 4.0 if near_border else max(8.0, 0.30 * coil_w, 2.5 * sw)
            if run_l >= min_s and tr["med_thick"] <= max(6.2, 2.5 * sw) and tr["flank_mean"] <= 0.42:
                y_c = tr["perp_coord"]
                edge_dist = abs(y_c - y_outer)
                sc = run_l * (1.2 - 0.5 * tr["flank_mean"]) - 0.65 * edge_dist
                s_hits.append((sc, y_c, run_l))
        if s_hits:
            s_hits.sort(key=lambda t: t[0], reverse=True)
            by_c = s_hits[0][1]
            cluster_y = [h[1] for h in s_hits if abs(h[1] - by_c) <= max(3.0, sw)]
            cand = (s_hits[0][0], s_name, x_edge, float(np.median(cluster_y)), s_hits[0][2])
            if best_side is None or cand[0] > best_side[0]:
                best_side = cand

    return best_side


def _resolve_end_pin(
    winding_mask: np.ndarray,
    full_roi: np.ndarray,
    end_kind: str,
    wx0: float,
    wx1: float,
    ly0: int,
    bh: int,
    sw: float,
) -> Tuple[float, float, float, str, float]:
    """
    Resolve one outer end (`"T"` or `"B"`) of a canonical vertical coil.
    Returns `(px, py, outer_y_bound, lead_exit_dir, conf)`.
    """
    rh, rw = winding_mask.shape[:2]
    ax_res = _probe_axial_end_pin(winding_mask, full_roi, end_kind, wx0, wx1, ly0, bh, sw)
    y_non_ax = _find_non_axial_outer_y(winding_mask, end_kind, wx0, wx1, ly0, bh)
    side_res = _probe_side_end_pin(winding_mask, full_roi, end_kind, wx0, wx1, y_non_ax, float(max(12, bh)), sw)

    if ax_res is not None and side_res is not None:
        x_ax, y_ax, ax_sc, ax_run = ax_res
        side_sc, side_dir, x_sd, y_sd, side_run = side_res
        # Prefer axial lead when axial wire is crisp & substantial (prevents a nearby
        # horizontal T-bus or touching text from pulling an axial coil's pin sideways!)
        if ax_run >= max(7.0, 0.55 * side_run) and ax_sc >= 0.65 * side_sc:
            return x_ax, y_ax, y_ax, end_kind, 0.95
        return x_sd, y_sd, y_non_ax, side_dir, 0.93

    if ax_res is not None:
        x_ax, y_ax, _, _ = ax_res
        return x_ax, y_ax, y_ax, end_kind, 0.95

    if side_res is not None:
        _, side_dir, x_sd, y_sd, _ = side_res
        return x_sd, y_sd, y_non_ax, side_dir, 0.93

    # Graceful fallback (e.g. clipped coil on tile edge or isolated synthetic coil)
    y_i = max(0, min(rh - 1, int(round(y_non_ax))))
    c0 = max(0, int(math.floor(wx0)))
    c1 = min(rw, int(math.ceil(wx1)) + 1)
    sub = winding_mask[max(0, y_i - 2) : min(rh, y_i + 3), c0:c1]
    xs = np.flatnonzero(np.any(sub > 0, axis=0))
    px_fb = float(c0 + np.mean(xs)) if xs.size > 0 else 0.5 * (wx0 + wx1)
    return px_fb, y_non_ax, y_non_ax, end_kind, 0.78


# ---------------------------------------------------------------------------
# Strict Pixel-Verified Middle-Tap Detector
# ---------------------------------------------------------------------------

def _is_diagonal_crossing_at(
    full_roi: np.ndarray, x: float, y: float, sw: float
) -> bool:
    """
    Return True if a continuous 45° (±35°..±55°) diagonal shaft (such as a variable-
    inductor tuning arrow) passes bilaterally through `(x, y)`.
    """
    h, w = full_roi.shape[:2]
    reach = max(11, int(round(4.5 * sw)))
    for ang_deg in (45.0, -45.0, 35.0, -35.0, 55.0, -55.0):
        rad = math.radians(ang_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        pos_hits = 0
        neg_hits = 0
        for s in range(2, reach + 1):
            qx, qy = int(round(x + s * ux)), int(round(y + s * uy))
            if 0 <= qx < w and 0 <= qy < h and _sample_mask(full_roi, float(qx), float(qy), half_r=1):
                pos_hits += 1
            nx, ny = int(round(x - s * ux)), int(round(y - s * uy))
            if 0 <= nx < w and 0 <= ny < h and _sample_mask(full_roi, float(nx), float(ny), half_r=1):
                neg_hits += 1
        req = max(6, int(round(0.68 * (reach - 1))))
        if pos_hits >= req and neg_hits >= req:
            return True
    return False


def _detect_middle_taps(
    winding_mask: np.ndarray,
    core_bars_mask: np.ndarray,
    full_roi: np.ndarray,
    wx0: float,
    wx1: float,
    wy0: float,
    wy1: float,
    p0_y: float,
    p1_y: float,
    sw: float,
) -> List[Dict[str, Any]]:
    """
    Detect verified perpendicular middle tap(s) exiting the interior `[18%..82%]` span
    of a canonical vertical coil winding.

    Enforces all 7 geometric & ink locks, including BOTH-sided clean flanking whitespace
    (`flank_max <= 0.28`), rejecting parallel core bars, vertical/diagonal tuning arrows,
    dashed shield cans, pass-through crossing wires, and touching text glyphs (`µ`, `5P`).
    """
    rh, rw = winding_mask.shape[:2]
    coil_w = max(6.0, wx1 - wx0)
    coil_h = max(1.0, wy1 - wy0)
    if coil_h < 24.0:
        return []

    margin_end = max(0.18 * coil_h, 2.5 * sw)
    y_scan_lo = max(2, int(round(wy0 + margin_end)))
    y_scan_hi = min(rh - 3, int(round(wy1 - margin_end)))
    if y_scan_hi <= y_scan_lo:
        return []

    end_excl = max(10.0, 0.14 * coil_h)
    min_tap_len = max(13.0, 0.40 * coil_w)
    s_max = float(max(36, min(80, int(round(2.4 * coil_w)))))
    max_wire_thick = max(5.6, 2.35 * sw)
    bridge_r = max(2, min(3, int(round(sw))))

    raw_by_side: Dict[str, List[Dict[str, Any]]] = {"L": [], "R": []}

    for side_name, side_ux, x_edge in (("L", -1.0, wx0), ("R", 1.0, wx1)):
        for yi in range(y_scan_lo, y_scan_hi + 1):
            yf = float(yi)
            if abs(yf - p0_y) < end_excl or abs(yf - p1_y) < end_excl:
                continue

            # Lock 1: direct physical ink bridge (`<= 3px`) at outer edge + connected inward into coil body
            if not _sample_mask(winding_mask, x_edge + side_ux * 1.0, yf, half_r=bridge_r):
                continue
            inward_hits = 0
            for d_in in range(0, min(8, max(4, int(round(0.45 * coil_w)))) + 1):
                if _sample_mask(winding_mask, x_edge - side_ux * float(d_in), yf, half_r=max(2, int(round(sw)))):
                    inward_hits += 1
            if inward_hits < 3:
                continue

            # Lock 2 & 3: continuous straight outward horizontal wire with thin stroke AND
            # BOTH sides of the flanking corridor clean white (`flank_max <= 0.28`)!
            tr = _trace_straight_wire_ray(
                winding_mask, full_roi, x_edge, yf, side_ux, 0.0,
                s_start=1.0, s_max=s_max, sw=sw, max_start_gap=3.0, max_gap=1,
            )
            run_l = tr["run_len"]
            if run_l < min_tap_len:
                continue
            if tr["med_thick"] > max_wire_thick or tr["max_thick"] > max(7.5, 3.2 * sw):
                continue
            if tr["flank_max"] > 0.28 or tr["flank_mean"] > 0.22:
                continue

            y_c = tr["perp_coord"]
            # Straightness check along centerline
            probe_pts = [min(run_l - 1.0, d) for d in (3.0, 6.0, 9.0, 12.0) if d <= run_l]
            if not all(
                _sample_mask(winding_mask, x_edge + side_ux * d, y_c, half_r=max(1, int(round(0.5 * sw))))
                for d in probe_pts
            ):
                continue

            # Lock 5: reject horizontal artifact blocked by a parallel vertical core bar
            if np.any(core_bars_mask):
                cb_x0 = max(0, int(round(min(x_edge + side_ux * 1.0, x_edge + side_ux * min(run_l, 14.0)))))
                cb_x1 = min(rw, int(round(max(x_edge + side_ux * 1.0, x_edge + side_ux * min(run_l, 14.0)))) + 1)
                cb_y0 = max(0, int(round(y_c)) - 4)
                cb_y1 = min(rh, int(round(y_c)) + 5)
                if cb_x1 > cb_x0 and cb_y1 > cb_y0 and np.any(core_bars_mask[cb_y0:cb_y1, cb_x0:cb_x1]):
                    if run_l < min_tap_len + 10.0:
                        continue

            # Lock 6: reject 45° diagonal crossing arrow shafts
            if _is_diagonal_crossing_at(full_roi, x_edge + side_ux * 3.0, y_c, sw):
                continue

            raw_by_side[side_name].append({
                "y": yf,
                "y_c": y_c,
                "x_edge": x_edge,
                "run_len": run_l,
                "med_t": tr["med_thick"],
                "flank_d": tr["flank_max"],
            })

    clustered: List[Dict[str, Any]] = []
    cluster_gap = max(4.0, 1.8 * sw)
    for side_name, hits in raw_by_side.items():
        if not hits:
            continue
        hits.sort(key=lambda h: h["y"])
        groups: List[List[Dict[str, Any]]] = [[hits[0]]]
        for h in hits[1:]:
            if h["y"] - groups[-1][-1]["y"] <= cluster_gap:
                groups[-1].append(h)
            else:
                groups.append([h])

        for grp in groups:
            best = max(grp, key=lambda h: h["run_len"] * (1.2 - h["flank_d"]))
            y_tap = float(np.median([h["y_c"] for h in grp]))
            t_frac = (y_tap - wy0) / coil_h
            if not (0.18 <= t_frac <= 0.82):
                continue
            if abs(y_tap - p0_y) < end_excl or abs(y_tap - p1_y) < end_excl:
                continue

            # Re-verify cleanly right on the clustered centerline `y_tap` (catches touching
            # text glyphs like `µ` whose adjacent edge row dipped slightly under the flank cap!)
            s_ux = -1.0 if side_name == "L" else 1.0
            ctr_tr = _trace_straight_wire_ray(
                winding_mask, full_roi, best["x_edge"], y_tap, s_ux, 0.0,
                s_start=1.0, s_max=s_max, sw=sw, max_start_gap=3.0, max_gap=1,
            )
            if ctr_tr["run_len"] < min_tap_len:
                continue
            if ctr_tr["flank_max"] > 0.28 or ctr_tr["flank_mean"] > 0.22:
                continue

            # Reject short dead-end floating text stubs (e.g. touching `µ` / `5` glyph sticking out
            # 13-22px into empty air): a short tap stub MUST either continue straight >= max(22, 0.70*coil_w),
            # reach the image border, OR turn 90° into a real vertical circuit wire!
            end_x_tap = best["x_edge"] + ctr_tr["end_s"] * s_ux
            end_y_tap = ctr_tr["perp_coord"]
            reaches_border = (end_x_tap <= 3.0) or (end_x_tap >= rw - 4.0)
            if (not reaches_border) and ctr_tr["run_len"] < max(22.0, 0.70 * coil_w):
                v_up = _trace_straight_wire_ray(
                    winding_mask, full_roi, end_x_tap, end_y_tap, 0.0, -1.0,
                    s_start=1.0, s_max=32.0, sw=sw, max_start_gap=3.0, max_gap=1,
                )["run_len"]
                v_dn = _trace_straight_wire_ray(
                    winding_mask, full_roi, end_x_tap, end_y_tap, 0.0, 1.0,
                    s_start=1.0, s_max=32.0, sw=sw, max_start_gap=3.0, max_gap=1,
                )["run_len"]
                if max(v_up, v_dn) < max(8.0, 3.0 * sw):
                    continue

            # Lock 4: reject collinear straight pass-through crossing wire on the OPPOSITE side!
            opp_ux = 1.0 if side_name == "L" else -1.0
            opp_x_edge = wx1 if side_name == "L" else wx0
            opp_tr = _trace_straight_wire_ray(
                full_roi, full_roi, opp_x_edge, y_tap, opp_ux, 0.0,
                s_start=1.0, s_max=s_max, sw=sw, max_start_gap=3.0, max_gap=1,
            )
            if opp_tr["run_len"] >= min_tap_len and opp_tr["med_thick"] <= max_wire_thick * 1.15 and opp_tr["flank_mean"] <= 0.35:
                continue

            conf = min(
                0.96,
                0.78 + 0.08 * min(1.0, (ctr_tr["run_len"] - min_tap_len) / 14.0) + 0.10 * (1.0 - ctr_tr["flank_max"]),
            )
            clustered.append({
                "side": side_name,
                "x": best["x_edge"],
                "y": y_tap,
                "t": round(float(t_frac), 3),
                "run_len": round(float(ctr_tr["run_len"]), 1),
                "flank_density": round(float(ctr_tr["flank_max"]), 3),
                "conf": round(float(conf), 3),
            })

    min_tap_sep = max(10.0, 0.14 * coil_h)
    clustered.sort(key=lambda d: (-d["conf"], -d["run_len"]))
    kept: List[Dict[str, Any]] = []
    for cand in clustered:
        if any(
            k["side"] == cand["side"] and abs(k["y"] - cand["y"]) < min_tap_sep
            for k in kept
        ):
            continue
        kept.append(cand)

    kept.sort(key=lambda d: d["t"])
    return kept


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------

def refine_coil_ports_and_taps(
    binary: np.ndarray,
    elements: Sequence[DetectedElement],
    *,
    vg: Optional[VectorGraph] = None,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Pixel-verify and refine outer-edge connection points (`p0`, `p1`), winding axis /
    canonical rotation, and optional perpendicular middle tap(s) (`tap`, `tap1`, `tap2`)
    for every `ind` / `ind_tapped` element in `elements` (in-place).
    """
    stats: Dict[str, Any] = {
        "coils_processed": 0,
        "coils_refined": 0,
        "rotations_corrected": 0,
        "tapped_coils": 0,
        "taps_detected": 0,
        "tapped_ids": [],
    }
    if binary is None or binary.size == 0 or not elements:
        return stats

    clean_ink = extract_clean_black_ink(binary, bgr=bgr)
    if clean_ink.size == 0 or not np.any(clean_ink):
        return stats

    clean_ink_T: Optional[np.ndarray] = None

    for el in elements:
        if el.comp_type not in ("ind", "ind_tapped"):
            continue
        stats["coils_processed"] += 1

        bx, by, bw, bh = el.bbox
        if bw < 6 or bh < 6:
            continue

        sw = _estimate_local_stroke_width(clean_ink, el.bbox)
        axis = _determine_coil_axis(el, clean_ink)
        is_horiz = (axis == "H")

        if is_horiz:
            if clean_ink_T is None:
                clean_ink_T = clean_ink.T.copy()
            work_ink = clean_ink_T
            cbx, cby, cbw, cbh = by, bx, bh, bw
        else:
            work_ink = clean_ink
            cbx, cby, cbw, cbh = bx, by, bw, bh

        extracted = _extract_winding_and_core_masks(work_ink, cbx, cby, cbw, cbh, sw)
        if extracted is None:
            continue
        winding_mask, core_bars_mask, full_roi, rx0, ry0 = extracted

        lx0 = cbx - rx0
        ly0 = cby - ry0
        xw = _measure_winding_x_walls(winding_mask, lx0, ly0, cbw, cbh)
        if xw is None:
            continue
        wx0, wx1 = xw

        # 1. Resolve exact outer-edge end pins (`p0` TOP, `p1` BOTTOM in canonical vertical frame)
        p0_x_l, p0_y_l, wy0, p0_dir_c, p0_conf = _resolve_end_pin(
            winding_mask, full_roi, "T", wx0, wx1, ly0, cbh, sw
        )
        p1_x_l, p1_y_l, wy1, p1_dir_c, p1_conf = _resolve_end_pin(
            winding_mask, full_roi, "B", wx0, wx1, ly0, cbh, sw
        )

        # Ensure wy0 < wy1 and p0/p1 sit strictly at the outer ends
        if wy1 <= wy0 + 6.0:
            wy0, wy1 = float(ly0), float(ly0 + cbh)
        if (p1_y_l - p0_y_l) < max(8.0, 0.50 * (wy1 - wy0)):
            p0_y_l = wy0
            p1_y_l = wy1

        # 2. Strict pixel-verified middle tap(s)
        taps_c = _detect_middle_taps(
            winding_mask, core_bars_mask, full_roi,
            wx0, wx1, wy0, wy1, p0_y_l, p1_y_l, sw,
        )

        # 3. Map canonical vertical ROI coordinates back to global image coordinates
        _T_SIDE = {"T": "L", "B": "R", "L": "T", "R": "B"}

        def _to_global_pt(xl: float, yl: float) -> Tuple[float, float]:
            gx_c = xl + float(rx0)
            gy_c = yl + float(ry0)
            if is_horiz:
                return round(gy_c, 1), round(gx_c, 1)
            return round(gx_c, 1), round(gy_c, 1)

        def _to_global_side(sc: str) -> str:
            return _T_SIDE[sc] if is_horiz else sc

        p0_gx, p0_gy = _to_global_pt(p0_x_l, p0_y_l)
        p1_gx, p1_gy = _to_global_pt(p1_x_l, p1_y_l)

        new_ports: List[Dict[str, Any]] = [
            {
                "name": "p0",
                "x": p0_gx,
                "y": p0_gy,
                "side": "L" if is_horiz else "T",
                "conf": round(float(p0_conf), 3),
                "source": "coil_pin_detector",
                "lead_exit_dir": _to_global_side(p0_dir_c),
            },
            {
                "name": "p1",
                "x": p1_gx,
                "y": p1_gy,
                "side": "R" if is_horiz else "B",
                "conf": round(float(p1_conf), 3),
                "source": "coil_pin_detector",
                "lead_exit_dir": _to_global_side(p1_dir_c),
            },
        ]

        coil_taps_meta: List[Dict[str, Any]] = []
        for idx_t, tap in enumerate(taps_c):
            tx_g, ty_g = _to_global_pt(tap["x"], tap["y"])
            t_side_g = _to_global_side(tap["side"])
            t_name = "tap" if len(taps_c) == 1 else f"tap{idx_t + 1}"
            new_ports.append({
                "name": t_name,
                "x": tx_g,
                "y": ty_g,
                "side": t_side_g,
                "conf": tap["conf"],
                "source": "coil_tap_detector",
                "is_middle_tap": True,
                "tap_fraction": tap["t"],
                "lead_exit_dir": t_side_g,
            })
            coil_taps_meta.append({
                "name": t_name,
                "side": t_side_g,
                "x": tx_g,
                "y": ty_g,
                "t": tap["t"],
                "conf": tap["conf"],
            })

        # 4. Update element ports, canonical rotation, and structured annotations
        old_rot = str(el.rotation or "R0").upper()
        if coil_taps_meta:
            primary_tap_side = coil_taps_meta[0]["side"]
            new_rot = TAP_SIDE_TO_ROT.get(primary_tap_side, "R90" if is_horiz else "R0")
        else:
            if is_horiz:
                new_rot = old_rot if old_rot in ("R90", "R270") else "R90"
            else:
                new_rot = old_rot if old_rot in ("R0", "R180") else "R0"

        if new_rot != old_rot:
            el.rotation = new_rot
            stats["rotations_corrected"] += 1

        el.ports = new_ports
        el.annotations["winding_axis"] = axis
        el.annotations["coil_pins_refined"] = True
        el.vector_evidence["winding_axis"] = axis
        el.vector_evidence["coil_pins_refined"] = True

        wx0_g, wy0_g = _to_global_pt(wx0, wy0)
        wx1_g, wy1_g = _to_global_pt(wx1, wy1)
        el.annotations["winding_bbox"] = [
            int(round(min(wx0_g, wx1_g))),
            int(round(min(wy0_g, wy1_g))),
            max(1, int(round(abs(wx1_g - wx0_g)))),
            max(1, int(round(abs(wy1_g - wy0_g)))),
        ]

        if coil_taps_meta:
            el.annotations["is_tapped_coil"] = True
            el.annotations["has_center_tap"] = True
            el.annotations["coil_taps"] = coil_taps_meta
            el.vector_evidence["is_tapped_coil"] = True
            el.vector_evidence["has_center_tap"] = True
            el.vector_evidence["coil_taps"] = coil_taps_meta
            stats["tapped_coils"] += 1
            stats["taps_detected"] += len(coil_taps_meta)
            stats["tapped_ids"].append(el.id or f"ind_{stats['coils_processed']}")
        else:
            el.annotations["is_tapped_coil"] = False
            el.annotations["has_center_tap"] = False
            el.annotations.pop("coil_taps", None)
            el.vector_evidence["is_tapped_coil"] = False
            el.vector_evidence["has_center_tap"] = False
            el.vector_evidence.pop("coil_taps", None)

        stats["coils_refined"] += 1

    return stats
