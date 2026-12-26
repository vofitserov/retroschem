"""Stage 3 visual dual-gate MOSFET detection and 4-pin rim snapping (`nmos_dg`).

Stage: Stage 3 (Verifiers — Dual-Gate MOSFET Detector & 4-Pin Rim Localizer).
Vintage RF/FM front-ends extensively use 4-terminal dual-gate N-channel depletion MOSFETs
(3SK35, 3SK40, 3SK45, 3SK59, 3SK73, 40673, BF981, etc.) drawn inside a circle with TWO
separated insulated gate leads entering one side (`G2` adjacent to Drain, `G1` adjacent to
Source) and Drain (`D`) + Source (`S`) exiting the opposite side. Because YOLOv11-pose
emits class `nmos` with 3 keypoints `(G, D, S)`, this verifier scans dark wire crossings
around the fitted circular body envelope to:
  1. Confirm whether an `nmos`/`pmos` symbol has two separated parallel gate leads (or
     already carries a dual-gate part number promotion to `nmos_dg`).
  2. Promote `el.comp_type` to `"nmos_dg"` with 4 rim-snapped pins `(D, G2, G1, S)` and
     exact outward `lead_exit_dir` vectors before Stage 5 wire tracing runs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element, Pin
from backend.vintage_library import get_world_pins

_VEC_TO_SIDE: Dict[Tuple[int, int], str] = {
    (-1, 0): "L",
    (1, 0): "R",
    (0, -1): "T",
    (0, 1): "B",
}
_ALL_ROTATIONS: Tuple[str, ...] = ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270")


@dataclass(frozen=True)
class _LeadPeak:
    """Single detected wire crossing along one side of a circular MOSFET body ring."""

    t_offset: float     # signed offset along drain-axis u_d (px from ring center)
    x_rim: float        # work_px x coordinate just on the outer circle rim
    y_rim: float        # work_px y coordinate just on the outer circle rim
    cov_out: float      # dark-pixel coverage along the exterior lead segment [0..1]
    cov_in: float       # dark-pixel coverage along the interior stem segment [0..1]


def _quantize_cardinal(dx: float, dy: float) -> Tuple[int, int]:
    """Quantize a non-zero 2D vector to its nearest cardinal integer unit vector.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Vector components `dx` and `dy`.
    Outputs: Integer unit tuple `(±1, 0)` or `(0, ±1)`.
    """
    if abs(dx) >= abs(dy):
        return (1, 0) if dx >= 0.0 else (-1, 0)
    return (0, 1) if dy >= 0.0 else (0, -1)


def _rotation_for_axes(u_g: Tuple[int, int], u_d: Tuple[int, int]) -> str:
    """Select the exact LTspice rotation of `nmos_dg` matching gate-side `u_g` and drain-side `u_d`.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Cardinal unit vectors `u_g` (center -> gates) and `u_d` (center -> drain half).
    Outputs: LTspice rotation string (`R0..M270`) whose world pins match `(u_g, u_d)`.
    """
    for rot in _ALL_ROTATIONS:
        wps = {p["name"]: (float(p["x"]), float(p["y"])) for p in get_world_pins("nmos_dg", 0, 0, rot)}
        if len(wps) != 4:
            continue
        cx = 0.25 * sum(pt[0] for pt in wps.values())
        cy = 0.25 * sum(pt[1] for pt in wps.values())
        gx = 0.5 * (wps["G1"][0] + wps["G2"][0]) - cx
        gy = 0.5 * (wps["G1"][1] + wps["G2"][1]) - cy
        dx = wps["D"][0] - wps["S"][0]
        dy = wps["D"][1] - wps["S"][1]
        if _quantize_cardinal(gx, gy) == u_g and _quantize_cardinal(dx, dy) == u_d:
            return rot
    return "R0"


def _infer_gate_and_drain_axes(
    el: Element,
    cx: float,
    cy: float,
) -> Tuple[Tuple[int, int], Tuple[int, int], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """Infer cardinal gate-side (`u_g`) and drain-side (`u_d`) axes from vision keypoints.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: `el` (`Element` in `work_px`) and circle center `(cx, cy)`.
    Outputs: `(u_g, u_d, d_kp, s_kp)` where `u_g`/`u_d` are orthogonal integer cardinal unit
        vectors and `d_kp`/`s_kp` are optional `(x, y)` vision keypoints for Drain and Source.
    """
    g_pts: List[Tuple[float, float]] = []
    d_kp: Optional[Tuple[float, float]] = None
    s_kp: Optional[Tuple[float, float]] = None
    for p in (el.pins or ()):
        if p.x is None or p.y is None:
            continue
        conf = 1.0 if p.conf is None else float(p.conf)
        if conf < 0.25:
            continue
        nm = str(p.name or "").upper()
        if nm in ("G", "G1", "G2", "B"):
            g_pts.append((float(p.x), float(p.y)))
        elif nm in ("D", "C") and d_kp is None:
            d_kp = (float(p.x), float(p.y))
        elif nm in ("S", "E") and s_kp is None:
            s_kp = (float(p.x), float(p.y))

    if d_kp is not None and s_kp is not None:
        ds_mx = 0.5 * (d_kp[0] + s_kp[0]) - cx
        ds_my = 0.5 * (d_kp[1] + s_kp[1]) - cy
        if g_pts:
            gmx = sum(pt[0] for pt in g_pts) / len(g_pts) - cx
            gmy = sum(pt[1] for pt in g_pts) / len(g_pts) - cy
            u_g = _quantize_cardinal(gmx - ds_mx, gmy - ds_my)
        else:
            u_g = _quantize_cardinal(-ds_mx, -ds_my)
        if u_g[0] != 0:
            u_d = (0, -1) if d_kp[1] <= s_kp[1] else (0, 1)
        else:
            u_d = (1, 0) if d_kp[0] >= s_kp[0] else (-1, 0)
        return u_g, u_d, d_kp, s_kp

    if g_pts:
        gmx = sum(pt[0] for pt in g_pts) / len(g_pts) - cx
        gmy = sum(pt[1] for pt in g_pts) / len(g_pts) - cy
        u_g = _quantize_cardinal(gmx, gmy)
    else:
        u_g = (-1, 0)
    u_d = (0, -1) if u_g[0] != 0 else (1, 0)
    return u_g, u_d, d_kp, s_kp


def _binarize_ring_crop(
    gray: np.ndarray,
    cx: float,
    cy: float,
    rr: float,
    pad: int,
) -> Tuple[Optional[np.ndarray], int, int]:
    """Extract and Otsu-binarize a local dark-ink crop centered around a MOSFET ring.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Full `gray` `work_px` image, ring `(cx, cy, rr)`, and `pad` margin in px.
    Outputs: `(ink_bool, x0, y0)` crop boolean mask and top-left `work_px` origin, or `(None, 0, 0)`.
    """
    h, w = gray.shape[:2]
    rad = int(math.ceil(rr)) + pad
    x0 = max(0, int(math.floor(cx)) - rad)
    y0 = max(0, int(math.floor(cy)) - rad)
    x1 = min(w, int(math.ceil(cx)) + rad + 1)
    y1 = min(h, int(math.ceil(cy)) + rad + 1)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None, 0, 0
    sub = gray[y0:y1, x0:x1]
    if int(sub.max()) - int(sub.min()) < 25:
        return None, 0, 0
    otsu, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(215, int(otsu) + 12)
    return (sub < thr), x0, y0


def _sample_segment_coverage(
    ink: np.ndarray,
    x0: int,
    y0: int,
    px_base: float,
    py_base: float,
    ux: float,
    uy: float,
    s_lo: float,
    s_hi: float,
    perp_x: float,
    perp_y: float,
    perp_tol: int = 1,
) -> float:
    """Measure dark-pixel coverage along a 1D probe segment with small transverse tolerance.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Crop `ink` mask at origin `(x0, y0)`, segment origin `(px_base, py_base)` in `work_px`,
        unit axis `(ux, uy)`, `[s_lo, s_hi]` step bounds, transverse unit `(perp_x, perp_y)`,
        and integer `perp_tol` half-width in px.
    Outputs: Fraction `[0.0, 1.0]` of integer steps along `[s_lo, s_hi]` hitting dark ink.
    """
    ch, cw = ink.shape[:2]
    n_steps = max(1, int(math.floor(s_hi - s_lo)) + 1)
    hits = 0
    valid = 0
    for k in range(n_steps):
        s = s_lo + float(k)
        bx = px_base + ux * s - x0
        by = py_base + uy * s - y0
        any_in = False
        any_hit = False
        for d in range(-perp_tol, perp_tol + 1):
            xi = int(round(bx + perp_x * d))
            yi = int(round(by + perp_y * d))
            if 0 <= xi < cw and 0 <= yi < ch:
                any_in = True
                if ink[yi, xi]:
                    any_hit = True
                    break
        if any_in:
            valid += 1
            if any_hit:
                hits += 1
    if valid == 0:
        return 0.0
    return float(hits) / float(valid)


def _scan_side_leads(
    ink: np.ndarray,
    x0: int,
    y0: int,
    cx: float,
    cy: float,
    rr: float,
    rhw: float,
    side_u: Tuple[int, int],
    u_d: Tuple[int, int],
    *,
    max_t_frac: float = 0.86,
    min_cov_out: float = 0.45,
    min_cov_in: float = 0.30,
) -> Tuple[List[_LeadPeak], np.ndarray, np.ndarray, np.ndarray]:
    """Scan parallel wire crossings across one cardinal side of a circular MOSFET envelope.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Crop `ink` mask at `(x0, y0)`, ring `(cx, cy, rr, rhw)`, outward cardinal axis `side_u`,
        transverse drain axis `u_d`, transverse scan fraction `max_t_frac`, and coverage floors.
    Outputs: `(peaks, ts, cov_outs, cov_ins)` listing merged `_LeadPeak` crossings plus the raw
        1D profiles indexed along `u_d` for valley/separation validation.
    """
    su_x, su_y = float(side_u[0]), float(side_u[1])
    ud_x, ud_y = float(u_d[0]), float(u_d[1])
    t_lim = max(6, int(math.floor(max_t_frac * rr)))
    ts = np.arange(-t_lim, t_lim + 1, 1, dtype=np.float32)
    cov_outs = np.zeros(ts.size, dtype=np.float32)
    cov_ins = np.zeros(ts.size, dtype=np.float32)

    out_len = max(8.0, min(16.0, 0.24 * rr))
    out_gap = max(2.0, min(5.0, 0.55 * rhw + 1.5))
    in_gap = max(2.0, min(6.0, 0.65 * rhw + 1.5))

    for i, t in enumerate(ts):
        tf = float(t)
        s_rim = math.sqrt(max(0.0, rr * rr - tf * tf))
        px_b = cx + ud_x * tf
        py_b = cy + ud_y * tf
        cov_outs[i] = _sample_segment_coverage(
            ink, x0, y0, px_b, py_b, su_x, su_y,
            s_rim + out_gap, s_rim + out_gap + out_len,
            ud_x, ud_y, perp_tol=1,
        )
        in_hi = s_rim - in_gap
        in_lo = max(0.18 * rr, in_hi - max(8.0, 0.52 * rr))
        if in_hi - in_lo >= 4.0:
            cov_ins[i] = _sample_segment_coverage(
                ink, x0, y0, px_b, py_b, su_x, su_y,
                in_lo, in_hi,
                ud_x, ud_y, perp_tol=1,
            )

    active = (cov_outs >= min_cov_out) & (cov_ins >= min_cov_in)
    # Close tiny 1-2 px interior gaps inside a thick stroke
    if active.size >= 3:
        closed = active.copy()
        for i in range(1, active.size - 1):
            if active[i - 1] and active[i + 1]:
                closed[i] = True
        active = closed

    peaks: List[_LeadPeak] = []
    i = 0
    n = active.size
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        scores = cov_outs[i:j] + 0.7 * cov_ins[i:j]
        wsum = float(np.sum(scores))
        t_c = float(np.sum(ts[i:j] * scores) / wsum) if wsum > 1e-6 else float(np.mean(ts[i:j]))
        s_rim = math.sqrt(max(0.0, rr * rr - t_c * t_c))
        rim_s = s_rim + 2.0
        peaks.append(
            _LeadPeak(
                t_offset=t_c,
                x_rim=cx + su_x * rim_s + ud_x * t_c,
                y_rim=cy + su_y * rim_s + ud_y * t_c,
                cov_out=float(np.max(cov_outs[i:j])),
                cov_in=float(np.max(cov_ins[i:j])),
            )
        )
        i = j

    return peaks, ts, cov_outs, cov_ins


def _select_gate_pair(
    peaks: Sequence[_LeadPeak],
    ts: np.ndarray,
    cov_outs: np.ndarray,
    cov_ins: np.ndarray,
    rr: float,
) -> Optional[Tuple[_LeadPeak, _LeadPeak]]:
    """Select the strongest pair of separated parallel gate leads `(g_hi_G2, g_lo_G1)`.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Detected gate-side `_LeadPeak`s, 1D scan arrays `(ts, cov_outs, cov_ins)`, and ring radius `rr`.
    Outputs: Tuple `(g2_peak, g1_peak)` with `g2_peak.t_offset > g1_peak.t_offset` if two clearly
        separated parallel gate leads with a white interior/exterior valley exist; else `None`.
    """
    if len(peaks) < 2:
        return None
    min_sep = max(9.0, 0.24 * rr)
    max_sep = max(24.0, 1.45 * rr)
    best_pair: Optional[Tuple[float, _LeadPeak, _LeadPeak]] = None
    for a_idx in range(len(peaks)):
        for b_idx in range(a_idx + 1, len(peaks)):
            pa, pb = peaks[a_idx], peaks[b_idx]
            lo_p, hi_p = (pa, pb) if pa.t_offset < pb.t_offset else (pb, pa)
            sep = hi_p.t_offset - lo_p.t_offset
            if not (min_sep <= sep <= max_sep):
                continue
            # Require a real white valley between the two gate leads (either outside or inside)
            mid_mask = (ts >= lo_p.t_offset + 2.0) & (ts <= hi_p.t_offset - 2.0)
            if not np.any(mid_mask):
                continue
            min_out_val = float(np.min(cov_outs[mid_mask]))
            min_in_val = float(np.min(cov_ins[mid_mask]))
            if min_out_val > 0.25 and min_in_val > 0.25:
                continue
            # Prefer symmetric, strong, cleanly separated gate pairs near ±0.35*R
            sym_pen = 0.25 * abs(hi_p.t_offset + lo_p.t_offset) / max(1.0, rr)
            score = (hi_p.cov_out + hi_p.cov_in + lo_p.cov_out + lo_p.cov_in) - sym_pen
            if best_pair is None or score > best_pair[0]:
                best_pair = (score, hi_p, lo_p)
    if best_pair is None:
        return None
    return best_pair[1], best_pair[2]


def _snap_channel_pin(
    target_kp: Optional[Tuple[float, float]],
    want_positive_t: bool,
    peaks: Sequence[_LeadPeak],
    cx: float,
    cy: float,
    rr: float,
    u_ch: Tuple[int, int],
    u_d: Tuple[int, int],
    img_hw: Tuple[int, int],
) -> Optional[Tuple[float, float, str, str]]:
    """Snap a Drain (`D`) or Source (`S`) pin onto its verified outer-rim crossing point.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Optional vision keypoint `target_kp`, polarity half `want_positive_t` (`True` for `D`,
        `False` for `S`), channel-side `peaks`, ring `(cx, cy, rr)`, axes `u_ch`/`u_d`, and `img_hw`.
    Outputs: `(x, y, side, lead_exit_dir)` in `work_px`, or `None` if clipped off-image.
    """
    h, w = img_hw
    ch_side = _VEC_TO_SIDE[u_ch]
    ud_x, ud_y = float(u_d[0]), float(u_d[1])
    uch_x, uch_y = float(u_ch[0]), float(u_ch[1])

    # Check if the channel side is border-clipped off the tile edge
    edge_x = cx + uch_x * (rr * 0.90)
    edge_y = cy + uch_y * (rr * 0.90)
    if target_kp is None and not (2.0 <= edge_x <= w - 3.0 and 2.0 <= edge_y <= h - 3.0):
        return None

    t_kp: Optional[float] = None
    if target_kp is not None:
        t_kp = (target_kp[0] - cx) * ud_x + (target_kp[1] - cy) * ud_y

    # Filter peaks lying on the intended D/S half (or close to target_kp)
    sign = 1.0 if want_positive_t else -1.0
    half_peaks = [p for p in peaks if sign * p.t_offset >= 0.05 * rr]
    chosen: Optional[_LeadPeak] = None
    if half_peaks:
        if t_kp is not None:
            near = [p for p in half_peaks if abs(p.t_offset - t_kp) <= max(18.0, 0.55 * rr)]
            if near:
                # Pick the peak closest to the vision keypoint (avoids center substrate tie at t~0)
                chosen = min(near, key=lambda p: abs(p.t_offset - t_kp))
        if chosen is None:
            # Outermost peak on that half avoids an intermediate substrate tie near t~0
            chosen = max(half_peaks, key=lambda p: sign * p.t_offset)

    if chosen is not None:
        rx = max(0.0, min(float(w - 1), chosen.x_rim))
        ry = max(0.0, min(float(h - 1), chosen.y_rim))
        return rx, ry, ch_side, ch_side

    if target_kp is not None:
        # Check if keypoint sits toward the perpendicular arc (e.g. downward-exiting S lead)
        kp_dx, kp_dy = target_kp[0] - cx, target_kp[1] - cy
        kp_side = _VEC_TO_SIDE[_quantize_cardinal(kp_dx, kp_dy)]
        return float(target_kp[0]), float(target_kp[1]), kp_side, kp_side

    # Synthesize symmetric fallback on the circle rim when unclipped
    t_fb = sign * 0.42 * rr
    s_fb = math.sqrt(max(0.0, rr * rr - t_fb * t_fb)) + 2.0
    rx = max(0.0, min(float(w - 1), cx + uch_x * s_fb + ud_x * t_fb))
    ry = max(0.0, min(float(h - 1), cy + uch_y * s_fb + ud_y * t_fb))
    return rx, ry, ch_side, ch_side


def verify_dual_gate_mosfet(el: Element, gray: np.ndarray) -> bool:
    """Inspect a candidate MOSFET element and promote/snap it to 4-pin `nmos_dg` when verified.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: Mutable `el` (`Element` with `comp_type` in `("nmos", "pmos", "nmos_dg")`) and
        text-free `gray` `work_px` image.
    Outputs: `True` if `el` is confirmed and populated as a 4-pin `nmos_dg` element; else `False`.
    """
    if el.comp_type not in ("nmos", "pmos", "nmos_dg"):
        return False

    h, w = gray.shape[:2]
    bx, by, bw, bh = el.bbox
    ring = el.polarity.body_ring if el.polarity is not None else None
    if ring is not None and len(ring) >= 4 and float(ring[2]) >= 10.0:
        cx, cy, rr, rhw = float(ring[0]), float(ring[1]), float(ring[2]), float(ring[3])
    else:
        cx, cy = float(el.cx), float(el.cy)
        rr = 0.45 * float(max(12, min(bw, bh)))
        rhw = 3.0

    u_g, u_d, d_kp, s_kp = _infer_gate_and_drain_axes(el, cx, cy)
    u_ch = (-u_g[0], -u_g[1])
    g_side = _VEC_TO_SIDE[u_g]

    ink, x0, y0 = _binarize_ring_crop(gray, cx, cy, rr, pad=max(24, int(round(0.45 * rr))))
    if ink is None:
        return False

    gate_peaks, ts_g, cout_g, cin_g = _scan_side_leads(
        ink, x0, y0, cx, cy, rr, rhw, u_g, u_d,
        max_t_frac=0.86, min_cov_out=0.45, min_cov_in=0.30,
    )
    gate_pair = _select_gate_pair(gate_peaks, ts_g, cout_g, cin_g, rr)

    # If already promoted to nmos_dg via a 3SK*/40673/BF9xx part number, allow a softer outer-only scan
    if gate_pair is None and el.comp_type == "nmos_dg":
        soft_peaks, ts_s, cout_s, cin_s = _scan_side_leads(
            ink, x0, y0, cx, cy, rr, rhw, u_g, u_d,
            max_t_frac=0.88, min_cov_out=0.35, min_cov_in=0.0,
        )
        gate_pair = _select_gate_pair(soft_peaks, ts_s, cout_s, cin_s, rr)

    if gate_pair is None and el.comp_type != "nmos_dg":
        return False

    # Build verified gate coordinates (or symmetric fallback if part-number forced on faint ink)
    ug_x, ug_y = float(u_g[0]), float(u_g[1])
    ud_x, ud_y = float(u_d[0]), float(u_d[1])
    if gate_pair is not None:
        g2_pk, g1_pk = gate_pair
        g2_xy = (max(0.0, min(float(w - 1), g2_pk.x_rim)), max(0.0, min(float(h - 1), g2_pk.y_rim)))
        g1_xy = (max(0.0, min(float(w - 1), g1_pk.x_rim)), max(0.0, min(float(h - 1), g1_pk.y_rim)))
    else:
        t_fb = 0.38 * rr
        s_fb = math.sqrt(max(0.0, rr * rr - t_fb * t_fb)) + 2.0
        g2_xy = (
            max(0.0, min(float(w - 1), cx + ug_x * s_fb + ud_x * t_fb)),
            max(0.0, min(float(h - 1), cy + ug_y * s_fb + ud_y * t_fb)),
        )
        g1_xy = (
            max(0.0, min(float(w - 1), cx + ug_x * s_fb - ud_x * t_fb)),
            max(0.0, min(float(h - 1), cy + ug_y * s_fb - ud_y * t_fb)),
        )

    # Scan channel side: prefer peaks with both exterior wire and interior channel stem ink
    # (prevents nearby parallel capacitor plates such as C25 on Pioneer SX-626 from fooling D/S),
    # falling back to outer-only scan if a half has a curved/vertical interior stem.
    ch_peaks_strict, _, _, _ = _scan_side_leads(
        ink, x0, y0, cx, cy, rr, rhw, u_ch, u_d,
        max_t_frac=0.90, min_cov_out=0.40, min_cov_in=0.25,
    )
    ch_peaks_loose, _, _, _ = _scan_side_leads(
        ink, x0, y0, cx, cy, rr, rhw, u_ch, u_d,
        max_t_frac=0.90, min_cov_out=0.40, min_cov_in=0.0,
    )
    d_peaks = [p for p in ch_peaks_strict if p.t_offset >= 0.05 * rr] or ch_peaks_loose
    s_peaks = [p for p in ch_peaks_strict if p.t_offset <= -0.05 * rr] or ch_peaks_loose
    d_snapped = _snap_channel_pin(d_kp, True, d_peaks, cx, cy, rr, u_ch, u_d, (h, w))
    s_snapped = _snap_channel_pin(s_kp, False, s_peaks, cx, cy, rr, u_ch, u_d, (h, w))

    new_pins: List[Pin] = []
    if d_snapped is not None:
        new_pins.append(
            Pin(name="D", x=round(d_snapped[0], 1), y=round(d_snapped[1], 1),
                side=d_snapped[2], lead_exit_dir=d_snapped[3], source="vision", conf=0.98)
        )
    new_pins.append(
        Pin(name="G2", x=round(g2_xy[0], 1), y=round(g2_xy[1], 1),
            side=g_side, lead_exit_dir=g_side, source="vision", conf=0.98)
    )
    new_pins.append(
        Pin(name="G1", x=round(g1_xy[0], 1), y=round(g1_xy[1], 1),
            side=g_side, lead_exit_dir=g_side, source="vision", conf=0.98)
    )
    if s_snapped is not None:
        new_pins.append(
            Pin(name="S", x=round(s_snapped[0], 1), y=round(s_snapped[1], 1),
                side=s_snapped[2], lead_exit_dir=s_snapped[3], source="vision", conf=0.98)
        )

    el.comp_type = "nmos_dg"
    el.pins = new_pins
    el.rotation = _rotation_for_axes(u_g, u_d)
    if el.vector_evidence is None:
        el.vector_evidence = {}
    el.vector_evidence["dual_gate_verified"] = True
    el.vector_evidence["circled"] = True
    return True


def annotate_dual_gate_mosfets(elements: Sequence[Element], gray: Optional[np.ndarray]) -> int:
    """Promote and 4-pin-localize all dual-gate MOSFET elements in place on a Stage 3 scan.

    Stage: Stage 3 (Verifiers — Dual-Gate MOSFET).
    Inputs: `elements` sequence of `Element`s and optional text-free `gray` `work_px` image.
    Outputs: Integer count of elements verified/promoted to `nmos_dg`.
    """
    if gray is None:
        return 0
    promoted = 0
    for el in elements:
        if el.comp_type in ("nmos", "pmos", "nmos_dg"):
            if verify_dual_gate_mosfet(el, gray):
                promoted += 1
    return promoted


__all__ = [
    "annotate_dual_gate_mosfets",
    "verify_dual_gate_mosfet",
]
