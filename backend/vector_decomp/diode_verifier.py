"""
Pixel-level Diode, Zener Diode, and Polarized Capacitor Geometry Verifier.

Resolves the primary failure modes of vintage analog schematic diode recognition
across Japanese service manuals (Pioneer, Yamaha, Toshiba) and US/EU schematics:
1. Solid-triangle diodes & Zeners misclassified as hatched-box `polcap` by YOLO
   (e.g. Pioneer 1S2473, WZ-140, BZ-320, D12, D4, D17).
2. Exact anode -> cathode polarity verification (`U`, `D`, `L`, `R`) using
   symmetric transverse width profiles `W_sym(s) = 2 * min(L_ext, R_ext)` that
   are mathematically invariant to one-sided Zener wings and touching text.
3. Opposing-wing Zener cathode bar detection without false positives on thick
   plain-diode cathode bars.
4. Canonical LTspice `diode` <-> `zener` 180-degree rotation synchronization
   (LTspice `diode` R0 points DOWN; `zener` R0 points UP).
5. Red/pink color-highlight stripping for Yamaha & Toshiba service manuals.
6. 45-degree diagonal diamond bridge rectifier diode detection (e.g. Toshiba
   D901 M4C-41) by rotating the clean black-ink mask +45° and applying the same
   calibrated axial diode verifier.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .schema import AnnotatedTextToken, DetectedElement

BBox = Tuple[int, int, int, int]

# ---------------------------------------------------------------------------
# Canonical LTspice Diode / Zener Orientation Maps (Single Source of Truth)
# ---------------------------------------------------------------------------
# backend/vintage_library.py & frontend/js/symbols.js:
# - diode R0: Anode (16, 0) TOP -> Cathode (16, 64) BOTTOM  => points DOWN ("D")
#   R90 => LEFT ("L"), R180 => UP ("U"), R270 => RIGHT ("R")
# - zener R0: Anode (16, 64) BOTTOM -> Cathode (16, 0) TOP  => points UP ("U")
#   R90 => RIGHT ("R"), R180 => DOWN ("D"), R270 => LEFT ("L")

DIODE_DIR_TO_ROT: Dict[str, str] = {"D": "R0", "L": "R90", "U": "R180", "R": "R270"}
ZENER_DIR_TO_ROT: Dict[str, str] = {"U": "R0", "R": "R90", "D": "R180", "L": "R270"}
DIODE_ROT_TO_DIR: Dict[str, str] = {v: k for k, v in DIODE_DIR_TO_ROT.items()}
ZENER_ROT_TO_DIR: Dict[str, str] = {v: k for k, v in ZENER_DIR_TO_ROT.items()}

_FLIP_180_MAP: Dict[str, str] = {
    "R0": "R180",
    "R180": "R0",
    "R90": "R270",
    "R270": "R90",
    "M0": "M180",
    "M180": "M0",
    "M90": "M270",
    "M270": "M90",
}

_OPP_DIR: Dict[str, str] = {"U": "D", "D": "U", "L": "R", "R": "L"}
_DIR_TO_SIDE: Dict[str, str] = {"U": "T", "D": "B", "L": "L", "R": "R"}


def flip_rotation_180(rotation: str) -> str:
    """Return the exact 180-degree rotated LTspice orientation code."""
    return _FLIP_180_MAP.get(str(rotation or "R0").upper(), "R180")


def cathode_dir_to_rotation(comp_type: str, cathode_dir: str) -> str:
    """Map physical cathode pointing direction ('U','D','L','R') to LTspice rotation."""
    d = str(cathode_dir or "D").upper()
    if comp_type == "zener":
        return ZENER_DIR_TO_ROT.get(d, "R0")
    return DIODE_DIR_TO_ROT.get(d, "R0")


def rotation_to_cathode_dir(comp_type: str, rotation: str) -> Optional[str]:
    """Map LTspice rotation of a diode/zener back to physical cathode direction."""
    r = str(rotation or "R0").upper()
    if r.startswith("M"):
        r = "R" + r[1:]
    if comp_type == "zener":
        return ZENER_ROT_TO_DIR.get(r)
    if comp_type == "diode":
        return DIODE_ROT_TO_DIR.get(r)
    return None


def sync_diode_zener_rotation(el: DetectedElement, new_type: str) -> None:
    """
    Safely switch `el.comp_type` between 'diode' and 'zener' while keeping the
    physical anode -> cathode direction invariant (180-degree LTspice rotation flip).
    """
    old_type = el.comp_type
    if old_type == new_type:
        return
    if old_type in ("diode", "zener") and new_type in ("diode", "zener"):
        el.rotation = flip_rotation_180(el.rotation)
    el.comp_type = new_type


def build_diode_ports(
    bbox: BBox,
    cathode_dir: str,
    *,
    wire_center_coord: Optional[float] = None,
    source: str = "pixel_diode_verifier",
) -> List[Dict[str, Any]]:
    """Build clean 2-pin `[anode, cathode]` port descriptors on bbox edges."""
    bx, by, bw, bh = bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    d = cathode_dir.upper()
    if d in ("U", "D"):
        wx = float(wire_center_coord) if wire_center_coord is not None else cx
        wx = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, wx))
        top_pt = (round(wx, 1), round(float(by), 1))
        bot_pt = (round(wx, 1), round(float(by + bh), 1))
        if d == "U":
            an_pt, an_side = bot_pt, "B"
            ca_pt, ca_side = top_pt, "T"
        else:
            an_pt, an_side = top_pt, "T"
            ca_pt, ca_side = bot_pt, "B"
    else:
        wy = float(wire_center_coord) if wire_center_coord is not None else cy
        wy = max(float(by) + 2.0, min(float(by + bh) - 2.0, wy))
        left_pt = (round(float(bx), 1), round(wy, 1))
        right_pt = (round(float(bx + bw), 1), round(wy, 1))
        if d == "L":
            an_pt, an_side = right_pt, "R"
            ca_pt, ca_side = left_pt, "L"
        else:
            an_pt, an_side = left_pt, "L"
            ca_pt, ca_side = right_pt, "R"
    return [
        {"name": "anode", "side": an_side, "x": an_pt[0], "y": an_pt[1], "source": source},
        {"name": "cathode", "side": ca_side, "x": ca_pt[0], "y": ca_pt[1], "source": source},
    ]


# ---------------------------------------------------------------------------
# Color-Aware Black Ink Extraction (Yamaha / Toshiba Red Highlight Removal)
# ---------------------------------------------------------------------------

def extract_clean_black_ink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Return a clean `{0, 1}` uint8 ink mask. When `bgr` is supplied (color scan
    such as Yamaha red signal-path highlights or Toshiba pink/red shading),
    strips red/pink/colored highlight ink while preserving crisp black strokes.
    """
    mask = (binary > 0).astype(np.uint8)
    if bgr is None or bgr.ndim != 3 or bgr.shape[:2] != binary.shape[:2]:
        return mask
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    # Red/pink highlighter has noticeably higher R than G/B AND is not pure black
    is_red_highlight = ((r - g) >= 18) & (r >= 95)
    is_pink_tint = ((r - b) >= 22) & (r >= 135) & (g >= 85)
    # Check if region actually contains red/pink markup before mutating mask
    if np.any(is_red_highlight) or np.any(is_pink_tint):
        mask = mask.copy()
        mask[is_red_highlight | is_pink_tint] = 0
        # Also re-admit genuinely dark black strokes (`r < 120` & `g < 120` & `b < 120`)
        # inside red bands where adaptive thresholding may have dipped slightly
        dark_black = (r < 115) & (g < 115) & (b < 115)
        mask[dark_black] = 1
    return mask


# ---------------------------------------------------------------------------
# Pixel Profile Diode vs. Polcap Classifier & Polarity Verifier
# ---------------------------------------------------------------------------

@dataclass
class DiodeAnalysis:
    verdict: str  # "diode", "zener", "polcap", "non_diode", "ambiguous"
    axis: str  # "V" or "H"
    cathode_dir: Optional[str]  # "U", "D", "L", "R", or None
    score: float = -1.0
    asymmetry: float = 0.0
    mae: float = 1.0
    corr: float = 0.0
    pinch_sym: float = 1.0
    pinch_tot: float = 1.0
    bar_frac: float = 0.0
    mid_excess: float = 0.0
    tri_fill: float = 0.0
    has_zero_gap: bool = False
    is_hollow_triangle: bool = False
    has_zener_wings: bool = False
    zener_wing_score: float = 0.0
    lead_score: float = 0.0
    wire_center_global: Optional[float] = None
    body_length: int = 0
    w_max: float = 0.0


def _strip_wire_peaks(strip: np.ndarray, axis: int) -> List[Tuple[float, float, int]]:
    """Find thin continuous wire peaks entering a bbox edge strip."""
    if strip.size == 0:
        return []
    prof = strip.mean(axis=axis)
    hits = np.flatnonzero(prof >= 0.42)
    if hits.size == 0:
        return []
    splits = np.where(np.diff(hits) > 1)[0] + 1
    max_wire_w = max(9, int(round(0.36 * len(prof))))
    out: List[Tuple[float, float, int]] = []
    for g in np.split(hits, splits):
        if 1 <= len(g) <= max_wire_w:
            out.append((float(g.mean()), float(prof[g].max()), int(len(g))))
    return out


def _best_lead_pair(
    p1: Sequence[Tuple[float, float, int]],
    p2: Sequence[Tuple[float, float, int]],
    center: float,
    span: float,
) -> Tuple[float, float, float]:
    """Return `(lead_score, wire_center_local, wire_width)` for a pair of opposing strips."""
    best = (0.0, center, 2.5)
    tol = max(4.5, 0.26 * span)
    for c1, s1, w1 in p1:
        for c2, s2, w2 in p2:
            if abs(c1 - c2) <= tol:
                sc = (s1 + s2) - 0.04 * abs(c1 - c2) - 0.01 * abs(0.5 * (c1 + c2) - center)
                if sc > best[0]:
                    best = (sc, 0.5 * (c1 + c2), 0.5 * (w1 + w2))
    if best[0] <= 0.0:
        for c1, s1, w1 in list(p1) + list(p2):
            sc = 0.45 * s1 - 0.01 * abs(c1 - center)
            if sc > best[0]:
                best = (sc, c1, float(w1))
    return best


def _score_single_axis(
    work: np.ndarray,
    c_wire: float,
    w_wire: float,
    lead_score: float,
    s_lo_box: int,
    s_hi_box: int,
    t_span_box: int,
    axis_name: str,
    origin_transverse_global: int,
) -> Optional[DiodeAnalysis]:
    """Evaluate diode/zener/polcap geometry along one canonical vertical work axis."""
    wh, ww = work.shape
    if wh < 8 or ww < 8:
        return None

    # Keep only connected components that overlap the inner core around `c_wire`.
    # This cleanly strips off-axis '+' marks and nearby RefDes/value letters while
    # preserving BOTH plates of a two-piece capacitor/polcap (both straddle `c_wire`).
    _, lbl, _, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    sym = np.zeros_like(work)
    core_half = max(5.0, 0.28 * t_span_box)
    core_t0 = max(0, int(round(c_wire - core_half)))
    core_t1 = min(ww, int(round(c_wire + core_half)) + 1)
    core_s0 = max(0, s_lo_box + 1)
    core_s1 = min(wh, s_hi_box - 1)
    if core_s1 <= core_s0:
        core_s0, core_s1 = max(0, s_lo_box), min(wh, s_hi_box)
    keep_ids = set(int(v) for v in np.unique(lbl[core_s0:core_s1, core_t0:core_t1])) - {0}
    if not keep_ids:
        return None
    for cid in keep_ids:
        sym[lbl == cid] = 1

    t_half = max(10, int(round(0.68 * t_span_box)))
    t0 = max(0, int(round(c_wire - t_half)))
    t1 = min(ww, int(round(c_wire + t_half)) + 1)
    s_search0 = max(0, s_lo_box - 3)
    s_search1 = min(wh, s_hi_box + 3)

    # Refine wire centerline from median body midpoint inside box
    max_row_w = max(t_span_box * 1.28, t_half * 1.85)
    mids: List[float] = []
    for s in range(max(0, s_lo_box), min(wh, s_hi_box)):
        cols = np.flatnonzero(sym[s, t0:t1] > 0)
        if cols.size >= 4:
            lc, rc = float(cols[0] + t0), float(cols[-1] + t0)
            if (rc - lc + 1.0) <= max_row_w:
                mids.append(0.5 * (lc + rc))
    if mids:
        med_c = float(np.median(mids))
        if abs(med_c - c_wire) <= max(6.0, 0.24 * t_span_box):
            c_wire = 0.5 * c_wire + 0.5 * med_c

    w_sym = np.zeros(wh, dtype=np.float32)
    w_tot = np.zeros(wh, dtype=np.float32)
    fills = np.zeros(wh, dtype=np.float32)
    center_empty = np.zeros(wh, dtype=np.bool_)

    for s in range(s_search0, s_search1):
        cols = np.flatnonzero(sym[s, t0:t1] > 0)
        if cols.size == 0:
            continue
        # Reject full-corridor perpendicular bus lines touching the very top/bottom edge of bbox
        if s <= s_lo_box + 2 or s >= s_hi_box - 3:
            if float(cols.size) >= max(0.88 * float(t1 - t0), 1.15 * float(t_span_box)):
                continue
        lc, rc = float(cols[0] + t0), float(cols[-1] + t0)
        ws = rc - lc + 1.0
        if ws > max_row_w:
            continue
        le = max(0.0, c_wire - lc)
        re = max(0.0, rc - c_wire)
        w_tot[s] = ws
        m_half = min(le, re)
        w_sym[s] = 2.0 * m_half + 1.0
        a_c = max(t0, int(round(c_wire - m_half)))
        b_c = min(t1, int(round(c_wire + m_half)) + 1)
        if b_c > a_c:
            fills[s] = float(sym[s, a_c:b_c].sum()) / float(b_c - a_c)
            if (b_c - a_c) >= 7:
                inner_pad = max(2, int(round(0.28 * (b_c - a_c))))
                ic0, ic1 = a_c + inner_pad, b_c - inner_pad
                if ic1 > ic0:
                    center_empty[s] = (float(sym[s, ic0:ic1].mean()) <= 0.12)

    sub_w = w_sym[s_search0:s_search1]
    if sub_w.size == 0 or float(sub_w.max()) < 7.0:
        return None

    w_max = float(sub_w.max())
    w_tot_max = max(w_max, float(w_tot[s_search0:s_search1].max()))
    wire_thresh = max(w_wire + 2.2, 0.30 * w_max)
    body_rows = np.flatnonzero(w_sym[s_search0:s_search1] > wire_thresh) + s_search0
    if body_rows.size < 4:
        return None

    # Trim isolated outer stray wire slivers separated from the main body by a gap
    # (e.g. a perpendicular wire grazing the edge of the YOLO bbox like yamaha_01 D102).
    if body_rows.size >= 4:
        gaps = np.where(np.diff(body_rows) >= 3)[0]
        if gaps.size > 0:
            chunks = np.split(body_rows, gaps + 1)
            # Drop tiny outer edge slivers (<= 2 rows) separated from the main body
            while len(chunks) > 1 and len(chunks[0]) <= 2 and chunks[0][-1] <= s_lo_box + 4:
                chunks.pop(0)
            while len(chunks) > 1 and len(chunks[-1]) <= 2 and chunks[-1][0] >= s_hi_box - 5:
                chunks.pop()
            body_rows = np.concatenate(chunks)

    s0_b, s1_b = int(body_rows[0]), int(body_rows[-1])
    L = s1_b - s0_b + 1
    if L < 6:
        return None

    u_sym = w_sym[s0_b : s1_b + 1] / w_max
    u_tot = w_tot[s0_b : s1_b + 1] / max(1.0, w_tot_max)
    f_arr = fills[s0_b : s1_b + 1]
    ce_arr = center_empty[s0_b : s1_b + 1]

    def _fit_one_direction(
        u_s: np.ndarray,
        u_t: np.ndarray,
        f_a: np.ndarray,
        ce_a: np.ndarray,
    ) -> Optional[Dict[str, Any]]:
        n = len(u_s)
        best_cand: Optional[Dict[str, Any]] = None
        for k_pinch in range(max(3, int(0.42 * n)), n - 1):
            p_sym = float(u_s[k_pinch])
            # Total width pinch around k_pinch (allow ±1px tolerance)
            p0 = max(0, k_pinch - 1)
            p1 = min(n, k_pinch + 2)
            p_tot = float(u_t[p0:p1].min())

            after = u_s[k_pinch + 1 :]
            bar_w = float(after.max())
            if bar_w < 0.50:
                continue
            bar_rows_n = int(np.sum(after >= 0.48))
            bar_frac = float(bar_rows_n) / float(n)
            if bar_frac > 0.42:
                continue

            pre = u_s[: k_pinch + 1]
            base_zone = max(1, int(math.ceil(0.45 * len(pre))))
            k_base = int(np.argmax(pre[:base_zone]))
            base_w = float(pre[k_base])
            if base_w < 0.65:
                continue

            ramp = pre[k_base:]
            if len(ramp) < 3:
                continue
            drop = base_w - p_sym
            if drop < 0.25:
                continue

            ideal = np.linspace(base_w, p_sym, len(ramp))
            mae = float(np.mean(np.abs(ramp - ideal)))
            if float(np.std(ramp)) < 1e-4 or float(np.std(ideal)) < 1e-4:
                corr = 0.0
            else:
                corr = float(np.corrcoef(ramp, ideal)[0, 1])

            mid_idx = len(ramp) // 2
            mid_excess = float(ramp[mid_idx] - ideal[mid_idx])
            tri_slice = slice(k_base, max(k_base + 1, k_pinch))
            tri_fill = float(np.mean(f_a[tri_slice]))
            has_zero_gap = bool(np.any(u_s[k_base : k_pinch + 1] <= 0.04))
            # Hollow triangle check: interior of middle rows is white while borders converge linearly
            inner_ce = ce_a[k_base + 1 : max(k_base + 2, k_pinch - 1)]
            hollow_center_frac = float(np.mean(inner_ce)) if inner_ce.size > 0 else 0.0
            is_hollow = (
                (not has_zero_gap)
                and 0.12 <= tri_fill <= 0.62
                and hollow_center_frac >= 0.50
                and p_sym <= 0.46
                and p_tot <= 0.54
                and corr >= 0.91
                and mae <= 0.085
                and mid_excess <= 0.16
            )

            sc = (
                2.5 * corr
                + 2.0 * drop
                - 6.0 * mae
                - 2.0 * max(0.0, mid_excess - 0.12)
                - 1.8 * max(0.0, bar_frac - 0.28)
                - 1.2 * max(0.0, p_sym - 0.56)
            )
            cand = {
                "sc": sc,
                "mae": mae,
                "corr": corr,
                "pinch_sym": p_sym,
                "pinch_tot": p_tot,
                "bar_w": bar_w,
                "bar_frac": bar_frac,
                "drop": drop,
                "mid_excess": mid_excess,
                "tri_fill": tri_fill,
                "has_zero_gap": has_zero_gap,
                "is_hollow": is_hollow,
                "k_pinch": k_pinch,
                "k_base": k_base,
            }
            if best_cand is None or cand["sc"] > best_cand["sc"]:
                best_cand = cand
        return best_cand

    res_pos = _fit_one_direction(u_sym, u_tot, f_arr, ce_arr)
    res_neg = _fit_one_direction(u_sym[::-1], u_tot[::-1], f_arr[::-1], ce_arr[::-1])
    sc_pos = float(res_pos["sc"]) if res_pos is not None else -9.0
    sc_neg = float(res_neg["sc"]) if res_neg is not None else -9.0

    if res_pos is None and res_neg is None:
        return DiodeAnalysis(
            verdict="non_diode",
            axis=axis_name,
            cathode_dir=None,
            lead_score=lead_score,
            wire_center_global=origin_transverse_global + c_wire,
            body_length=L,
            w_max=w_max,
        )

    if sc_pos >= sc_neg and res_pos is not None:
        best = res_pos
        cdir = "D" if axis_name == "V" else "R"
        asym = sc_pos - sc_neg
        # Cathode bar is near s1_b; outward (away from triangle) is +s
        k_bar_rel = best["k_pinch"] + 1 + int(np.argmax(u_sym[best["k_pinch"] + 1 :]))
        k_bar_mid = s0_b + k_bar_rel
        k_pinch_abs = s0_b + best["k_pinch"]
        out_step = +1
    else:
        assert res_neg is not None
        best = res_neg
        cdir = "U" if axis_name == "V" else "L"
        asym = sc_neg - sc_pos
        # Cathode bar is near s0_b; outward (away from triangle) is -s
        u_rev = u_sym[::-1]
        k_bar_rel = best["k_pinch"] + 1 + int(np.argmax(u_rev[best["k_pinch"] + 1 :]))
        k_bar_mid = s1_b - k_bar_rel
        k_pinch_abs = s1_b - best["k_pinch"]
        out_step = -1

    # --- Opposing Zener Cathode Wing Detector ---
    # Check outer cathode bar tips ([0.42..0.76] * w_max on each side of c_wire):
    # On a plain diode, NEITHER tip projects away from the triangle (`out_l ≈ out_r ≈ 0..1px`).
    # On a Zener diode, ONE tip projects cleanly AWAY from the triangle (`out_tip >= 3px`)
    # while the OPPOSITE tip does NOT project away and instead bends TOWARD the triangle!
    wing_pad = max(5, int(round(0.36 * w_max)))
    lt0 = max(t0, int(round(c_wire - 0.78 * w_max)))
    lt1 = max(lt0 + 1, int(round(c_wire - 0.42 * w_max)))
    rt0 = min(t1 - 1, int(round(c_wire + 0.42 * w_max)))
    rt1 = min(t1, int(round(c_wire + 0.78 * w_max)))

    # Baseline bar half-thickness just off the wire (away from apex & away from wing tips)
    mid_lt0 = max(t0, int(round(c_wire - 0.34 * w_max)))
    mid_lt1 = max(mid_lt0 + 1, int(round(c_wire - 0.20 * w_max)))
    mid_rt0 = min(t1 - 1, int(round(c_wire + 0.20 * w_max)))
    mid_rt1 = min(t1, int(round(c_wire + 0.34 * w_max)))

    def _run_extent(tc0: int, tc1: int, step_dir: int, limit: int) -> int:
        ext = 0
        for ds in range(1, limit + 1):
            s_cur = k_bar_mid + step_dir * ds
            if not (0 <= s_cur < wh):
                break
            if np.any(sym[s_cur, tc0:tc1] > 0):
                ext = ds
            else:
                break
        return ext

    in_limit = max(2, min(wing_pad, abs(k_bar_mid - k_pinch_abs) + 2))
    out_l = _run_extent(lt0, lt1, out_step, wing_pad)
    out_r = _run_extent(rt0, rt1, out_step, wing_pad)
    in_l = _run_extent(lt0, lt1, -out_step, in_limit)
    in_r = _run_extent(rt0, rt1, -out_step, in_limit)
    base_out = max(
        _run_extent(mid_lt0, mid_lt1, out_step, wing_pad),
        _run_extent(mid_rt0, mid_rt1, out_step, wing_pad),
    )

    # Net outward wing protrusion beyond cathode bar thickness on each side
    net_out_l = max(0, out_l - base_out)
    net_out_r = max(0, out_r - base_out)
    min_wing_px = max(3.0, 0.10 * w_max)
    has_zener_wings = False
    zener_wing_score = 0.0

    if net_out_l >= min_wing_px and net_out_r <= max(1.0, 0.35 * net_out_l):
        # Left tip projects outward; right tip should bend inward (or stay recessed)
        if in_r >= max(2.0, 0.07 * w_max) and (in_r - in_l) >= 1 or net_out_l >= max(4.5, 0.16 * w_max):
            zener_wing_score = float(net_out_l) / max(1.0, min_wing_px)
            has_zener_wings = zener_wing_score >= 1.0
    elif net_out_r >= min_wing_px and net_out_l <= max(1.0, 0.35 * net_out_r):
        if in_l >= max(2.0, 0.07 * w_max) and (in_l - in_r) >= 1 or net_out_r >= max(4.5, 0.16 * w_max):
            zener_wing_score = float(net_out_r) / max(1.0, min_wing_px)
            has_zener_wings = zener_wing_score >= 1.0

    # --- Final Verdict Classification ---
    is_solid_diode = (
        (not best["has_zero_gap"])
        and best["pinch_sym"] <= 0.54
        and best["pinch_tot"] <= 0.56
        and best["tri_fill"] >= 0.91
        and best["corr"] >= 0.935
        and best["mae"] <= 0.068
        and best["sc"] >= 2.78
        and asym >= 0.45
    )
    # Winged Zener diode: inward-bent wing sits next to apex pinch (`pinch_tot` up to 0.78),
    # while symmetric profile `W_sym` stays razor-sharp (`pinch_sym <= 0.46, corr >= 0.95`).
    is_winged_zener = (
        has_zener_wings
        and (not best["has_zero_gap"])
        and best["pinch_sym"] <= 0.46
        and best["pinch_tot"] <= 0.78
        and best["tri_fill"] >= 0.93
        and best["corr"] >= 0.95
        and best["mae"] <= 0.05
        and best["sc"] >= 3.00
        and asym >= 0.50
    )
    # Ultra-crisp solid triangle where a one-sided tiny Zener wing or touching text letter
    # widens `pinch_tot` while `W_sym` is near-ideal (`corr >= 0.990, mae <= 0.028`).
    is_ultracrisp_solid_diode = (
        (not best["has_zero_gap"])
        and best["pinch_sym"] <= 0.32
        and best["tri_fill"] >= 0.96
        and best["corr"] >= 0.990
        and best["mae"] <= 0.028
        and best["sc"] >= 3.55
        and asym >= 1.50
    )
    is_hollow_diode = bool(best["is_hollow"]) and best["sc"] >= 2.75 and asym >= 0.55

    if is_solid_diode or is_winged_zener or is_ultracrisp_solid_diode or is_hollow_diode:
        verdict = "zener" if has_zener_wings else "diode"
    elif (
        (best["has_zero_gap"] and best["mid_excess"] >= 0.25 and best["mae"] >= 0.18)
        or (best["pinch_tot"] >= 0.60 and best["sc"] <= 2.68)
    ):
        verdict = "polcap"
    elif best["sc"] < 1.85:
        verdict = "non_diode"
    else:
        verdict = "ambiguous"

    return DiodeAnalysis(
        verdict=verdict,
        axis=axis_name,
        cathode_dir=cdir,
        score=float(best["sc"]),
        asymmetry=float(asym),
        mae=float(best["mae"]),
        corr=float(best["corr"]),
        pinch_sym=float(best["pinch_sym"]),
        pinch_tot=float(best["pinch_tot"]),
        bar_frac=float(best["bar_frac"]),
        mid_excess=float(best["mid_excess"]),
        tri_fill=float(best["tri_fill"]),
        has_zero_gap=bool(best["has_zero_gap"]),
        is_hollow_triangle=bool(best["is_hollow"]),
        has_zener_wings=bool(has_zener_wings),
        zener_wing_score=float(zener_wing_score),
        lead_score=float(lead_score),
        wire_center_global=float(origin_transverse_global + c_wire),
        body_length=L,
        w_max=w_max,
    )


def classify_diode_or_polcap(
    binary: np.ndarray,
    bbox: BBox,
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> DiodeAnalysis:
    """
    Analyze the local pixel geometry of a candidate `(diode, zener, polcap)` bbox.
    Returns a `DiodeAnalysis` with verdict, verified axis, exact cathode direction,
    and Zener wing metrics.
    """
    H, W = binary.shape[:2]
    bx, by, bw, bh = [int(round(v)) for v in bbox]
    if bw < 6 or bh < 6:
        return DiodeAnalysis(verdict="non_diode", axis="V", cathode_dir=None)

    pad = max(12, int(round(0.38 * max(bw, bh))))
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
    roi_bin = binary[y0:y1, x0:x1]
    roi_bgr = bgr[y0:y1, x0:x1] if (bgr is not None and bgr.shape[:2] == binary.shape[:2]) else None
    roi = extract_clean_black_ink(roi_bin, roi_bgr)

    rh, rw = roi.shape
    lbx, lby = bx - x0, by - y0
    lbx1, lby1 = min(rw, lbx + bw), min(rh, lby + bh)

    lead_ext = max(6, min(14, pad - 1))
    mx = max(2, int(0.15 * bw))
    my = max(2, int(0.15 * bh))
    t_x0, t_x1 = lbx + mx, max(lbx + mx + 1, lbx1 - mx)
    l_y0, l_y1 = lby + my, max(lby + my + 1, lby1 - my)

    tp = [(p[0] + t_x0, p[1], p[2]) for p in _strip_wire_peaks(roi[max(0, lby - lead_ext) : lby, t_x0:t_x1], 0)]
    bp = [(p[0] + t_x0, p[1], p[2]) for p in _strip_wire_peaks(roi[lby1 : min(rh, lby1 + lead_ext), t_x0:t_x1], 0)]
    lp = [(p[0] + l_y0, p[1], p[2]) for p in _strip_wire_peaks(roi[l_y0:l_y1, max(0, lbx - lead_ext) : lbx], 1)]
    rp = [(p[0] + l_y0, p[1], p[2]) for p in _strip_wire_peaks(roi[l_y0:l_y1, lbx1 : min(rw, lbx1 + lead_ext)], 1)]

    v_sc, v_c, v_w = _best_lead_pair(tp, bp, lbx + 0.5 * bw, float(bw))
    h_sc, h_c, h_w = _best_lead_pair(lp, rp, lby + 0.5 * bh, float(bh))

    # Evaluate BOTH axes whenever either has entering lead ink (or fallback to both when clipped)
    eval_v = v_sc >= 0.15 or h_sc < 0.25
    eval_h = h_sc >= 0.15 or v_sc < 0.25

    res_v = _score_single_axis(roi, v_c, v_w, v_sc, lby, lby1, bw, "V", x0) if eval_v else None
    res_h = _score_single_axis(roi.T.copy(), h_c, h_w, h_sc, lbx, lbx1, bh, "H", y0) if eval_h else None

    cands: List[Tuple[float, DiodeAnalysis]] = []
    for res, lsc in ((res_v, v_sc), (res_h, h_sc)):
        if res is None:
            continue
        verdict_bonus = 1.5 if res.verdict in ("diode", "zener") else 0.0
        rank_sc = verdict_bonus + max(-2.0, res.score) + 0.85 * lsc
        cands.append((rank_sc, res))

    if not cands:
        pref_axis = "V" if v_sc >= h_sc else "H"
        return DiodeAnalysis(verdict="non_diode", axis=pref_axis, cathode_dir=None, lead_score=max(v_sc, h_sc))

    cands.sort(key=lambda item: item[0], reverse=True)
    return cands[0][1]


# ---------------------------------------------------------------------------
# 45-Degree Diagonal Bridge Rectifier Diode Detector
# ---------------------------------------------------------------------------

def detect_diagonal_bridge_diodes(
    binary: np.ndarray,
    existing_elements: Sequence[DetectedElement],
    *,
    bgr: Optional[np.ndarray] = None,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    min_dim: int = 16,
    max_dim: int = 120,
) -> List[DetectedElement]:
    """
    Detect 45-degree diagonal solid-triangle diodes arranged on diamond bridge
    rectifiers (e.g. Toshiba D901 M4C-41) that axis-aligned YOLO & vector
    detectors miss.

    Rotates the clean black-ink mask by +45 degrees so all four diamond arms
    become strictly horizontal/vertical, isolates compact symbol blobs sitting
    on rotated wires, verifies each with `classify_diode_or_polcap`, and maps
    confirmed diodes back to exact original coordinates.
    """
    H, W = binary.shape[:2]
    if H < 64 or W < 64:
        return []

    clean = extract_clean_black_ink(binary, bgr) * 255
    # Rotate +45 deg CCW around image center with full bounding canvas
    cx_img, cy_img = 0.5 * W, 0.5 * H
    M = cv2.getRotationMatrix2D((cx_img, cy_img), 45.0, 1.0)
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    new_w = int(math.ceil(H * sin_a + W * cos_a))
    new_h = int(math.ceil(H * cos_a + W * sin_a))
    M[0, 2] += (0.5 * new_w) - cx_img
    M[1, 2] += (0.5 * new_h) - cy_img

    rot_bin = cv2.warpAffine(clean, M, (new_w, new_h), flags=cv2.INTER_NEAREST, borderValue=0)
    M_inv = cv2.invertAffineTransform(M)

    # Extract long rotated H & V wires (which are +-45 deg diagonal wires in original image!)
    wire_k = max(21, min(65, int(round(0.025 * min(H, W))) | 1))
    h_wires = cv2.morphologyEx(
        rot_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wire_k, 1))
    )
    v_wires = cv2.morphologyEx(
        rot_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_k))
    )
    diag_wires = cv2.bitwise_or(h_wires, v_wires)
    if int(np.count_nonzero(diag_wires)) < wire_k * 2:
        return []

    # Estimate typical wire half-thickness from the rotated diagonal wires so distance
    # transform cleanly separates solid diode triangle interiors from wire leads & junction dots!
    dist_map = cv2.distanceTransform(rot_bin, cv2.DIST_L2, 5)
    wire_d_vals = dist_map[diag_wires > 0]
    wire_half_w = float(np.median(wire_d_vals)) if wire_d_vals.size > 20 else 2.5
    blob_dist_thresh = max(4.5, min(14.0, 1.45 * wire_half_w + 1.0))
    thick_blobs = (dist_map >= blob_dist_thresh).astype(np.uint8) * 255
    # Keep only blobs that overlap the dilated diagonal wire network!
    wire_near = cv2.dilate(diag_wires, np.ones((9, 9), np.uint8))
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(thick_blobs, connectivity=8)

    # Pre-collect existing non-ground bboxes for fast overlap check (a 1-port ground FP
    # sitting on a triangle corner must never shadow a confirmed 2-lead 45° bridge diode!)
    exist_boxes = [el.bbox for el in existing_elements if el.comp_type != "gnd"]
    excl_boxes = list(exclude_rects or ())

    found: List[DetectedElement] = []

    for cid in range(1, n_lbl):
        rx = int(stats[cid, cv2.CC_STAT_LEFT])
        ry = int(stats[cid, cv2.CC_STAT_TOP])
        rw = int(stats[cid, cv2.CC_STAT_WIDTH])
        rh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 35 or max(rw, rh) < max(8, int(min_dim * 0.40)) or max(rw, rh) > max_dim:
            continue
        if min(rw, rh) < 4:
            continue
        aspect = max(rw, rh) / max(1.0, float(min(rw, rh)))
        if aspect > 2.6:
            continue

        # Must sit directly on a detected diagonal wire arm
        sub_wire = wire_near[ry : ry + rh, rx : rx + rw]
        sub_blob = (labels[ry : ry + rh, rx : rx + rw] == cid)
        if not np.any(sub_wire[sub_blob] > 0):
            continue

        # Expand around the triangle core blob (which sits at the triangle incenter, ~2/3
        # of the height away from the cathode bar!) enough to include the cathode bar
        # without swallowing neighboring bridge junction dots.
        half_span = max(int(round(max(rw, rh) * 0.85 + 8)), int(round(min_dim * 1.35)))
        half_span = min(half_span, int(round(max_dim * 0.72)))
        rcx_b = rx + 0.5 * rw
        rcy_b = ry + 0.5 * rh
        cand_rx0 = max(0, int(round(rcx_b - half_span)))
        cand_ry0 = max(0, int(round(rcy_b - half_span)))
        cand_rx1 = min(new_w, int(round(rcx_b + half_span)))
        cand_ry1 = min(new_h, int(round(rcy_b + half_span)))
        cand_box = (cand_rx0, cand_ry0, cand_rx1 - cand_rx0, cand_ry1 - cand_ry0)

        analysis = classify_diode_or_polcap(rot_bin, cand_box)
        if analysis.verdict not in ("diode", "zener"):
            continue
        # Strict high-precision gate for newly synthesized 45° bridge diodes
        # (requiring `lead_score >= 1.25` guarantees genuine +-45° entering bridge wires!)
        if not (
            analysis.score >= 3.35
            and analysis.corr >= 0.965
            and analysis.mae <= 0.045
            and analysis.pinch_sym <= 0.35
            and analysis.tri_fill >= 0.94
            and analysis.lead_score >= 1.25
            and analysis.cathode_dir is not None
        ):
            continue

        # Map center & lead port endpoints back to original image coordinates
        rcx = rcx_b
        rcy = rcy_b
        orig_cx = float(M_inv[0, 0] * rcx + M_inv[0, 1] * rcy + M_inv[0, 2])
        orig_cy = float(M_inv[1, 0] * rcx + M_inv[1, 1] * rcy + M_inv[1, 2])
        if not (4.0 <= orig_cx < W - 4.0 and 4.0 <= orig_cy < H - 4.0):
            continue

        # Approximate original square bbox around the diagonal diode body
        span_orig = int(round(max(analysis.body_length, analysis.w_max, max(rw, rh) * 1.6) * 1.15))
        obx = max(0, int(round(orig_cx - 0.5 * span_orig)))
        oby = max(0, int(round(orig_cy - 0.5 * span_orig)))
        obw = min(W - obx, span_orig)
        obh = min(H - oby, span_orig)
        obbox = (obx, oby, obw, obh)

        # Skip excluded legend/title regions and already-detected elements
        if any(ex0 <= orig_cx <= ex1 and ey0 <= orig_cy <= ey1 for ex0, ey0, ex1, ey1 in excl_boxes):
            continue
        overlaps_existing = False
        for ex, ey, ew, eh in exist_boxes + [f.bbox for f in found]:
            ix0, iy0 = max(obx, ex), max(oby, ey)
            ix1, iy1 = min(obx + obw, ex + ew), min(oby + obh, ey + eh)
            if ix1 > ix0 and iy1 > iy0:
                inter = float((ix1 - ix0) * (iy1 - iy0))
                if inter / max(1.0, float(min(obw * obh, ew * eh))) >= 0.25:
                    overlaps_existing = True
                    break
        if overlaps_existing:
            continue

        # Compute exact pixel anode & cathode port points along the rotated wire axis
        half_lead = 0.52 * max(analysis.body_length, max(rw, rh)) + 4.0
        cd = analysis.cathode_dir
        wc = analysis.wire_center_global
        if cd == "R":
            wy_r = wc if wc is not None else rcy
            p_an_r, p_ca_r = (rcx - half_lead, wy_r), (rcx + half_lead, wy_r)
        elif cd == "L":
            wy_r = wc if wc is not None else rcy
            p_an_r, p_ca_r = (rcx + half_lead, wy_r), (rcx - half_lead, wy_r)
        elif cd == "D":
            wx_r = wc if wc is not None else rcx
            p_an_r, p_ca_r = (wx_r, rcy - half_lead), (wx_r, rcy + half_lead)
        else:
            wx_r = wc if wc is not None else rcx
            p_an_r, p_ca_r = (wx_r, rcy + half_lead), (wx_r, rcy - half_lead)

        def _inv_pt(pt: Tuple[float, float]) -> Tuple[float, float]:
            ox = float(M_inv[0, 0] * pt[0] + M_inv[0, 1] * pt[1] + M_inv[0, 2])
            oy = float(M_inv[1, 0] * pt[0] + M_inv[1, 1] * pt[1] + M_inv[1, 2])
            return (round(max(0.0, min(W - 1.0, ox)), 1), round(max(0.0, min(H - 1.0, oy)), 1))

        an_xy = _inv_pt(p_an_r)
        ca_xy = _inv_pt(p_ca_r)
        # Derive canonical orthogonal display orientation directly from exact original vector (an -> ca)
        dvx = ca_xy[0] - an_xy[0]
        dvy = ca_xy[1] - an_xy[1]
        if abs(dvx) >= abs(dvy):
            canon_dir = "R" if dvx >= 0 else "L"
        else:
            canon_dir = "D" if dvy >= 0 else "U"
        an_side = _DIR_TO_SIDE[_OPP_DIR[canon_dir]]
        ca_side = _DIR_TO_SIDE[canon_dir]
        # 45-degree diamond bridge rectifier arms are always silicon rectifier diodes
        ctype = "diode"
        rot_str = cathode_dir_to_rotation(ctype, canon_dir)

        el = DetectedElement(
            id="",
            comp_type=ctype,
            bbox=obbox,
            cx=round(orig_cx, 1),
            cy=round(orig_cy, 1),
            rotation=rot_str,
            confidence=min(0.94, round(0.76 + 0.045 * max(0.0, analysis.score - 2.5), 2)),
            ports=[
                {"name": "anode", "side": an_side, "x": an_xy[0], "y": an_xy[1], "source": "diagonal_bridge_detector"},
                {"name": "cathode", "side": ca_side, "x": ca_xy[0], "y": ca_xy[1], "source": "diagonal_bridge_detector"},
            ],
            annotations={
                "source": "diagonal_bridge_detector",
                "diagonal_bridge_diode": True,
                "diagonal_rot_dir": cd,
                "pixel_diode_score": round(analysis.score, 2),
            },
            vector_evidence={
                "source": "diagonal_bridge_detector",
                "diagonal_bridge_diode": True,
                "cathode_dir": canon_dir,
                "pixel_diode_score": round(analysis.score, 2),
                "pixel_diode_corr": round(analysis.corr, 3),
            },
        )
        found.append(el)

    return found


# ---------------------------------------------------------------------------
# Whole-Element List Pixel Reconciliation (Both Standard & Large-Sheet Pipelines)
# ---------------------------------------------------------------------------

def _el_tok_dist(el: DetectedElement, tok: AnnotatedTextToken) -> float:
    ex, ey, ew, eh = el.bbox
    tx, ty, tw, th = tok.bbox
    dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
    dy = max(0.0, ey - (ty + th), ty - (ey + eh))
    return math.hypot(dx, dy)


def reconcile_diodes_and_polcaps_pixel(
    binary: np.ndarray,
    elements: List[DetectedElement],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]] = None,
) -> Dict[str, int]:
    """
    Verify and repair every `polcap`, `diode`, and `zener` in `elements` using
    pixel-level silhouette & Zener-wing analysis:
      - Flips misclassified `polcap` -> `diode`/`zener` when pixel geometry
        unambiguously confirms a solid or hollow diode triangle + cathode bar,
        updating `rotation` and `[anode, cathode]` ports immediately.
      - Corrects anode -> cathode polarity (`rotation` & ports) on existing
        `diode`/`zener` elements whenever pixel analysis gives a clear direction.
      - Upgrades `diode` -> `zener` on verified opposing cathode wings (when
        uncontradicted by plain-diode OCR part numbers) while flipping rotation 180°.
      - Removes false-positive `vector_fallback` diodes/zeners that fail pixel verification.

    Mutates `elements` in place and returns summary stats.
    """
    stats = {
        "polcap_to_diode": 0,
        "polcap_to_zener": 0,
        "diode_to_zener": 0,
        "zener_to_diode": 0,
        "diode_to_polcap": 0,
        "polarity_fixed": 0,
        "vector_fp_dropped": 0,
    }
    if not elements:
        return stats

    # Pre-index explicit OCR diode/zener and electrolytic tokens when supplied
    diode_toks: List[AnnotatedTextToken] = []
    zener_toks: List[AnnotatedTextToken] = []
    polcap_toks: List[AnnotatedTextToken] = []
    if ocr_tokens:
        from .ocr_annotator import classify_text_token

        for tok in ocr_tokens:
            if tok.score < 0.45:
                continue
            info = classify_text_token(tok.raw_text or tok.text)
            extra = info.get("extra") or {}
            hint = tok.comp_hint or info.get("comp_hint")
            if hint == "zener" and tok.role in ("refdes", "part_number"):
                zener_toks.append(tok)
                diode_toks.append(tok)
            elif hint == "diode" and tok.role in ("refdes", "part_number"):
                diode_toks.append(tok)
            elif (
                tok.role == "value"
                and (hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit"))
            ) or (tok.role == "refdes" and hint == "cap"):
                polcap_toks.append(tok)

    drop_indices: List[int] = []

    for idx, el in enumerate(elements):
        if el.comp_type not in ("polcap", "diode", "zener"):
            continue
        if el.annotations.get("diagonal_bridge_diode"):
            continue

        analysis = classify_diode_or_polcap(binary, el.bbox, gray=gray, bgr=bgr)
        el.annotations["pixel_diode_verdict"] = analysis.verdict
        el.annotations["pixel_diode_score"] = round(analysis.score, 2)

        src = str(el.annotations.get("source") or (el.vector_evidence or {}).get("source") or "")
        vis_conf = float(el.annotations.get("vision_conf", el.confidence))

        # Nearby OCR context (strictly optional tie-breaker)
        d_zener_tok = min((_el_tok_dist(el, t) for t in zener_toks), default=1e9)
        d_diode_tok = min((_el_tok_dist(el, t) for t in diode_toks), default=1e9)
        d_pol_tok = min((_el_tok_dist(el, t) for t in polcap_toks), default=1e9)

        # --- Case A: Misclassified `polcap` that is unmistakably a solid/hollow diode or Zener ---
        if el.comp_type == "polcap":
            if analysis.verdict in ("diode", "zener") and analysis.cathode_dir is not None:
                # Extra guard if a strong electrolytic token sits right on top of this element
                # while no diode token is nearby
                strong_pixel_diode = (
                    (analysis.is_hollow_triangle and analysis.score >= 2.95)
                    or (
                        (not analysis.has_zero_gap)
                        and analysis.score >= 2.85
                        and analysis.corr >= 0.945
                        and analysis.mae <= 0.06
                        and analysis.pinch_tot <= 0.54
                        and analysis.tri_fill >= 0.93
                        and analysis.asymmetry >= 0.55
                    )
                    or (
                        analysis.has_zener_wings
                        and (not analysis.has_zero_gap)
                        and analysis.score >= 3.00
                        and analysis.corr >= 0.95
                        and analysis.mae <= 0.05
                        and analysis.pinch_sym <= 0.46
                        and analysis.tri_fill >= 0.93
                    )
                    or (
                        (not analysis.has_zero_gap)
                        and analysis.pinch_sym <= 0.32
                        and analysis.tri_fill >= 0.96
                        and analysis.corr >= 0.990
                        and analysis.mae <= 0.028
                        and analysis.score >= 3.55
                    )
                )
                allow_flip = strong_pixel_diode or (d_diode_tok <= 85.0 and d_diode_tok < d_pol_tok)
                if allow_flip and not (d_pol_tok <= 28.0 and d_diode_tok > 85.0 and analysis.score < 3.15):
                    new_type = analysis.verdict
                    if new_type == "diode" and d_zener_tok <= 85.0 and d_zener_tok <= d_diode_tok + 4.0:
                        new_type = "zener"
                    el.annotations.setdefault("type_refined_from", "polcap")
                    el.annotations["pixel_verified_diode"] = True
                    el.comp_type = new_type
                    el.rotation = cathode_dir_to_rotation(new_type, analysis.cathode_dir)
                    el.ports = build_diode_ports(
                        el.bbox,
                        analysis.cathode_dir,
                        wire_center_coord=analysis.wire_center_global,
                    )
                    el.annotations["ports"] = [dict(p) for p in el.ports]
                    if new_type == "zener":
                        stats["polcap_to_zener"] += 1
                    else:
                        stats["polcap_to_diode"] += 1
            continue

        # --- Case B: False-positive `vector_fallback` diode/zener failing pixel verification ---
        if src == "vector_fallback" and analysis.verdict in ("non_diode", "polcap"):
            if d_diode_tok > 52.0:
                drop_indices.append(idx)
                stats["vector_fp_dropped"] += 1
                continue

        # --- Case C: Existing `diode` / `zener` polarity & subtype verification ---
        if analysis.verdict in ("diode", "zener") and analysis.cathode_dir is not None:
            # Verify whether a vector-only or low-conf 'zener' is actually a plain diode,
            # or a 'diode' has crisp opposing Zener wings!
            target_type = el.comp_type
            has_plain_diode_pn = False
            if el.part_number:
                from .ocr_annotator import classify_text_token

                pn_hint = classify_text_token(el.part_number).get("comp_hint")
                if pn_hint == "diode":
                    has_plain_diode_pn = True
                elif pn_hint == "zener":
                    target_type = "zener"

            if (
                target_type == "diode"
                and analysis.has_zener_wings
                and analysis.zener_wing_score >= 1.15
                and not has_plain_diode_pn
            ):
                el.annotations.setdefault("type_refined_from", "diode")
                target_type = "zener"
                stats["diode_to_zener"] += 1
            elif (
                target_type == "zener"
                and src == "vector_fallback"
                and not analysis.has_zener_wings
                and d_zener_tok > 75.0
            ):
                el.annotations.setdefault("type_refined_from", "zener")
                target_type = "diode"
                stats["zener_to_diode"] += 1

            el.comp_type = target_type
            new_rot = cathode_dir_to_rotation(target_type, analysis.cathode_dir)
            if new_rot != el.rotation:
                el.annotations["rotation_corrected_from"] = el.rotation
                el.rotation = new_rot
                stats["polarity_fixed"] += 1
            el.ports = build_diode_ports(
                el.bbox,
                analysis.cathode_dir,
                wire_center_coord=analysis.wire_center_global,
            )
            el.annotations["ports"] = [dict(p) for p in el.ports]
            el.annotations["pixel_verified_diode"] = True

        # --- Case D: Low-conf vision `diode`/`zener` that is unmistakably a parallel-plate polcap ---
        elif (
            analysis.verdict == "polcap"
            and vis_conf < 0.65
            and d_diode_tok > 64.0
            and (analysis.has_zero_gap or d_pol_tok <= 64.0)
        ):
            el.annotations.setdefault("type_refined_from", el.comp_type)
            el.comp_type = "polcap"
            stats["diode_to_polcap"] += 1

    for idx in reversed(drop_indices):
        elements.pop(idx)

    return stats
