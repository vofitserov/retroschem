"""Stage 3 pixel-level diode, Zener diode, and polarized capacitor geometry verifier.

Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
Provides calibrated axial pixel silhouette analysis for vintage analog schematics:
1. Exact anode -> cathode polarity verification (`U`, `D`, `L`, `R`) using
   symmetric transverse width profiles `W_sym(s) = 2 * min(L_ext, R_ext)` that
   are invariant to one-sided Zener wings and touching text.
2. Canonical LTspice `diode` <-> `zener` 180-degree rotation synchronization
   (LTspice `diode` R0 points DOWN; `zener` R0 points UP).
3. Generic non-neutral color-highlight stripping via `backend.common.color`.
4. Non-destructive pixel diode/polcap verdict annotation for downstream OCR guards.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.color import extract_clean_black_ink as _extract_clean_black_ink
from backend.recognition.core.types import Element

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


def flip_rotation_180(rotation: str) -> str:
    """Return the exact 180-degree rotated LTspice orientation code.

    Stage: Stage 3/7 (Verifiers — Diode & Polcap Geometry).
    Inputs: `rotation` LTspice orientation string (`R0..R270` or `M0..M270`).
    Outputs: 180-degree opposite LTspice rotation string (defaults to `'R180'`).
    """
    return _FLIP_180_MAP.get(str(rotation or "R0").upper(), "R180")


def cathode_dir_to_rotation(comp_type: str, cathode_dir: str) -> str:
    """Map physical cathode pointing direction to the canonical LTspice rotation code.

    Stage: Stage 3/7 (Verifiers — Diode & Polcap Geometry).
    Inputs: `comp_type` (`'diode'` or `'zener'`) and `cathode_dir` (`'U'`, `'D'`, `'L'`, or `'R'`).
    Outputs: Canonical LTspice rotation string (`'R0'`, `'R90'`, `'R180'`, or `'R270'`).
    """
    d = str(cathode_dir or "D").upper()
    if comp_type == "zener":
        return ZENER_DIR_TO_ROT.get(d, "R0")
    return DIODE_DIR_TO_ROT.get(d, "R0")


def rotation_to_cathode_dir(comp_type: str, rotation: str) -> Optional[str]:
    """Map a diode or Zener LTspice rotation code back to its physical cathode direction.

    Stage: Stage 3/7 (Verifiers — Diode & Polcap Geometry).
    Inputs: `comp_type` (`'diode'` or `'zener'`) and `rotation` LTspice rotation code (`R*`/`M*`).
    Outputs: Physical cathode direction (`'U'`, `'D'`, `'L'`, or `'R'`), or `None` for other types.
    """
    r = str(rotation or "R0").upper()
    if r.startswith("M"):
        r = "R" + r[1:]
    if comp_type == "zener":
        return ZENER_ROT_TO_DIR.get(r)
    if comp_type == "diode":
        return DIODE_ROT_TO_DIR.get(r)
    return None


def sync_diode_zener_rotation(el: Element, new_type: str) -> None:
    """Switch an element between `'diode'` and `'zener'` while preserving physical polarity direction.

    Stage: Stage 3/7 (Verifiers — Diode & Polcap Geometry).
    Inputs: `el` `Element` to mutate and target `new_type` string.
    Outputs: None; updates `el.comp_type` and flips `el.rotation` by 180 degrees when toggling diode/zener.
    """
    old_type = el.comp_type
    if old_type == new_type:
        return
    if old_type in ("diode", "zener") and new_type in ("diode", "zener"):
        el.rotation = flip_rotation_180(el.rotation)
    el.comp_type = new_type


# ---------------------------------------------------------------------------
# Color-Aware Black Ink Extraction (Generic Non-Neutral Highlight Removal)
# ---------------------------------------------------------------------------

def extract_clean_black_ink(
    binary: np.ndarray,
    bgr: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Extract a clean `{0, 1}` uint8 black-ink mask stripping colored highlight annotations.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `binary` foreground mask and optional `bgr` color image in `work_px`.
    Outputs: `{0, 1}` uint8 black-ink array in `work_px` via loose chromatic highlight filtering.
    """
    return _extract_clean_black_ink(binary, bgr, sensitivity="loose")


# ---------------------------------------------------------------------------
# Pixel Profile Diode vs. Polcap Classifier & Polarity Verifier
# ---------------------------------------------------------------------------

@dataclass
class DiodeAnalysis:
    """Pixel-profile silhouette verdict and polarity fit metrics for a diode/polcap candidate."""

    verdict: str  # "diode", "polcap", "non_diode", "ambiguous"
    axis: str  # "V" or "H"
    cathode_dir: Optional[str]  # "U", "D", "L", "R", or None
    score: float = -1.0
    corr: float = 0.0
    is_hollow_triangle: bool = False


def _strip_wire_peaks(strip: np.ndarray, axis: int) -> List[Tuple[float, float, int]]:
    """Find thin continuous wire peaks entering a bounding-box edge strip.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `strip` `{0, 1}` ink strip in `work_px` crop coords and projection `axis` (`0` or `1`).
    Outputs: List of `(center_px, peak_occupancy, width_px)` tuples for valid wire-width peaks.
    """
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
    """Select the best aligned entering-lead pair across opposing bbox edges.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `p1`/`p2` opposing edge peak lists, bbox transverse `center`, and transverse `span` in px.
    Outputs: `(lead_score, wire_center_local, wire_width)` in crop px.
    """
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


def _isolate_axis_core_ink(
    work: np.ndarray,
    c_wire: float,
    s_lo_box: int,
    s_hi_box: int,
    t_span_box: int,
) -> Optional[Tuple[np.ndarray, float, int, int, int, int, float]]:
    """Isolate connected components overlapping the inner axial wire core and refine the wire centerline.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `work` `{0, 1}` canonical vertical crop, initial `c_wire`, axial bbox bounds `s_lo_box`/`s_hi_box`, and `t_span_box` in px.
    Outputs: `(sym, c_wire, t0, t1, s_search0, s_search1, max_row_w)` in crop coords, or `None` if core is empty.
    """
    wh, ww = work.shape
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

    return sym, c_wire, t0, t1, s_search0, s_search1, max_row_w


def _extract_axis_width_profiles(
    sym: np.ndarray,
    c_wire: float,
    w_wire: float,
    s_lo_box: int,
    s_hi_box: int,
    t_span_box: int,
    t0: int,
    t1: int,
    s_search0: int,
    s_search1: int,
    max_row_w: float,
) -> Optional[Tuple[int, int, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute normalized symmetric/total transverse width profiles, fill ratios, and hollow-center flags.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `sym` isolated ink crop, `c_wire`/`w_wire`, bbox bounds, search window `(t0, t1, s_search0, s_search1)`, and `max_row_w` in px.
    Outputs: `(s0_b, s1_b, w_max, u_sym, u_tot, f_arr, ce_arr)` over trimmed body rows, or `None` if body is too small.
    """
    wh = sym.shape[0]
    w_sym = np.zeros(wh, dtype=np.float32)
    w_tot = np.zeros(wh, dtype=np.float32)
    fills = np.zeros(wh, dtype=np.float32)
    center_empty = np.zeros(wh, dtype=np.bool_)

    for s in range(s_search0, s_search1):
        cols = np.flatnonzero(sym[s, t0:t1] > 0)
        if cols.size == 0:
            continue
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
                    center_empty[s] = float(sym[s, ic0:ic1].mean()) <= 0.12

    sub_w = w_sym[s_search0:s_search1]
    if sub_w.size == 0 or float(sub_w.max()) < 7.0:
        return None

    w_max = float(sub_w.max())
    w_tot_max = max(w_max, float(w_tot[s_search0:s_search1].max()))
    wire_thresh = max(w_wire + 2.2, 0.30 * w_max)
    body_rows = np.flatnonzero(w_sym[s_search0:s_search1] > wire_thresh) + s_search0
    if body_rows.size < 4:
        return None

    gaps = np.where(np.diff(body_rows) >= 3)[0]
    if gaps.size > 0:
        chunks = np.split(body_rows, gaps + 1)
        while len(chunks) > 1 and len(chunks[0]) <= 2 and chunks[0][-1] <= s_lo_box + 4:
            chunks.pop(0)
        while len(chunks) > 1 and len(chunks[-1]) <= 2 and chunks[-1][0] >= s_hi_box - 5:
            chunks.pop()
        body_rows = np.concatenate(chunks)

    s0_b, s1_b = int(body_rows[0]), int(body_rows[-1])
    if (s1_b - s0_b + 1) < 6:
        return None

    u_sym = w_sym[s0_b : s1_b + 1] / w_max
    u_tot = w_tot[s0_b : s1_b + 1] / max(1.0, w_tot_max)
    f_arr = fills[s0_b : s1_b + 1]
    ce_arr = center_empty[s0_b : s1_b + 1]
    return s0_b, s1_b, w_max, u_sym, u_tot, f_arr, ce_arr


def _fit_triangle_ramp_one_direction(
    u_s: np.ndarray,
    u_t: np.ndarray,
    f_a: np.ndarray,
    ce_a: np.ndarray,
) -> Optional[Dict[str, Any]]:
    """Fit a linear diode triangle taper followed by a cathode bar along one axial direction.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: Normalized 1D body profiles `u_s` (symmetric width), `u_t` (total width), `f_a` (fill), and `ce_a` (hollow-center mask).
    Outputs: Best ramp fit metrics dict (`sc`, `corr`, `mae`, pinch/bar/hollow stats), or `None` if no valid pinch exists.
    """
    n = len(u_s)
    best_cand: Optional[Dict[str, Any]] = None
    for k_pinch in range(max(3, int(0.42 * n)), n - 1):
        p_sym = float(u_s[k_pinch])
        p0 = max(0, k_pinch - 1)
        p1 = min(n, k_pinch + 2)
        p_tot = float(u_t[p0:p1].min())

        after = u_s[k_pinch + 1 :]
        bar_w = float(after.max())
        if bar_w < 0.50:
            continue
        bar_frac = float(int(np.sum(after >= 0.48))) / float(n)
        if bar_frac > 0.42:
            continue

        pre = u_s[: k_pinch + 1]
        base_zone = max(1, int(math.ceil(0.45 * len(pre))))
        k_base = int(np.argmax(pre[:base_zone]))
        base_w = float(pre[k_base])
        if base_w < 0.65:
            continue

        ramp = pre[k_base:]
        drop = base_w - p_sym
        if len(ramp) < 3 or drop < 0.25:
            continue

        ideal = np.linspace(base_w, p_sym, len(ramp))
        mae = float(np.mean(np.abs(ramp - ideal)))
        corr = (
            0.0
            if (float(np.std(ramp)) < 1e-4 or float(np.std(ideal)) < 1e-4)
            else float(np.corrcoef(ramp, ideal)[0, 1])
        )
        mid_idx = len(ramp) // 2
        mid_excess = float(ramp[mid_idx] - ideal[mid_idx])
        tri_fill = float(np.mean(f_a[slice(k_base, max(k_base + 1, k_pinch))]))
        has_zero_gap = bool(np.any(u_s[k_base : k_pinch + 1] <= 0.04))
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


def _classify_axis_verdict(best: Dict[str, Any], asym: float) -> str:
    """Classify the best axial triangle-ramp fit into a diode, polcap, non-diode, or ambiguous verdict.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `best` ramp fit metrics dict and `asym` forward-vs-reverse score margin.
    Outputs: Verdict string (`'diode'`, `'polcap'`, `'non_diode'`, or `'ambiguous'`).
    """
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

    if is_solid_diode or is_ultracrisp_solid_diode or is_hollow_diode:
        return "diode"
    if (
        (best["has_zero_gap"] and best["mid_excess"] >= 0.25 and best["mae"] >= 0.18)
        or (best["pinch_tot"] >= 0.60 and best["sc"] <= 2.68)
    ):
        return "polcap"
    if best["sc"] < 1.85:
        return "non_diode"
    return "ambiguous"


def _select_best_ramp_direction(
    res_pos: Optional[Dict[str, Any]],
    res_neg: Optional[Dict[str, Any]],
    axis_name: str,
) -> Tuple[Dict[str, Any], str, float]:
    """Select the higher-scoring axial ramp direction and compute its physical cathode direction.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `res_pos` and `res_neg` directional fit dicts (at least one non-None) and `axis_name` (`'V'` or `'H'`).
    Outputs: `(best_fit_dict, cathode_dir, score_asymmetry)` with `cathode_dir` in `('U', 'D', 'L', 'R')`.
    """
    sc_pos = float(res_pos["sc"]) if res_pos is not None else -9.0
    sc_neg = float(res_neg["sc"]) if res_neg is not None else -9.0
    if sc_pos >= sc_neg and res_pos is not None:
        return res_pos, ("D" if axis_name == "V" else "R"), sc_pos - sc_neg
    assert res_neg is not None
    return res_neg, ("U" if axis_name == "V" else "L"), sc_neg - sc_pos


def _score_single_axis(
    work: np.ndarray,
    c_wire: float,
    w_wire: float,
    s_lo_box: int,
    s_hi_box: int,
    t_span_box: int,
    axis_name: str,
) -> Optional[DiodeAnalysis]:
    """Evaluate diode, Zener, and polcap silhouette geometry along one canonical vertical work axis.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `work` `{0, 1}` vertical crop, `c_wire`/`w_wire`, bbox bounds `s_lo_box`/`s_hi_box`/`t_span_box` in px, and `axis_name` (`'V'`/`'H'`).
    Outputs: `DiodeAnalysis` for `axis_name`, or `None` if crop/body is too small or empty.
    """
    wh, ww = work.shape
    if wh < 8 or ww < 8:
        return None

    core = _isolate_axis_core_ink(work, c_wire, s_lo_box, s_hi_box, t_span_box)
    if core is None:
        return None
    sym, c_wire, t0, t1, s_search0, s_search1, max_row_w = core

    prof = _extract_axis_width_profiles(
        sym, c_wire, w_wire, s_lo_box, s_hi_box, t_span_box, t0, t1, s_search0, s_search1, max_row_w
    )
    if prof is None:
        return None
    _, _, _, u_sym, u_tot, f_arr, ce_arr = prof

    res_pos = _fit_triangle_ramp_one_direction(u_sym, u_tot, f_arr, ce_arr)
    res_neg = _fit_triangle_ramp_one_direction(u_sym[::-1], u_tot[::-1], f_arr[::-1], ce_arr[::-1])
    if res_pos is None and res_neg is None:
        return DiodeAnalysis(verdict="non_diode", axis=axis_name, cathode_dir=None)

    best, cdir, asym = _select_best_ramp_direction(res_pos, res_neg, axis_name)
    verdict = _classify_axis_verdict(best, asym)

    return DiodeAnalysis(
        verdict=verdict,
        axis=axis_name,
        cathode_dir=cdir,
        score=float(best["sc"]),
        corr=float(best["corr"]),
        is_hollow_triangle=bool(best["is_hollow"]),
    )


def classify_diode_or_polcap(
    binary: np.ndarray,
    bbox: BBox,
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> DiodeAnalysis:
    """Analyze local pixel silhouette geometry of a candidate diode, Zener, or polarized capacitor bbox.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `binary` `work_px` mask, `bbox` `(x, y, w, h)` in `work_px`, and optional `gray`/`bgr` images.
    Outputs: Top-ranked `DiodeAnalysis` across vertical and horizontal axes with verdict and cathode direction.
    """
    _ = gray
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

    res_v = _score_single_axis(roi, v_c, v_w, lby, lby1, bw, "V") if eval_v else None
    res_h = _score_single_axis(roi.T.copy(), h_c, h_w, lbx, lbx1, bh, "H") if eval_h else None

    cands: List[Tuple[float, DiodeAnalysis]] = []
    for res, lsc in ((res_v, v_sc), (res_h, h_sc)):
        if res is None:
            continue
        verdict_bonus = 1.5 if res.verdict == "diode" else 0.0
        rank_sc = verdict_bonus + max(-2.0, res.score) + 0.85 * lsc
        cands.append((rank_sc, res))

    if not cands:
        pref_axis = "V" if v_sc >= h_sc else "H"
        return DiodeAnalysis(verdict="non_diode", axis=pref_axis, cathode_dir=None)

    cands.sort(key=lambda item: item[0], reverse=True)
    return cands[0][1]


# ---------------------------------------------------------------------------
# Whole-Element List Pixel Verdict Annotation (Downstream OCR Guard Support)
# ---------------------------------------------------------------------------


def _is_diagonal_diode_element(el: Element) -> bool:
    """Return True if a diode/zener element's first two vision pins span diagonally (~45 degrees)."""
    if el.comp_type not in ("diode", "zener"):
        return False
    pts = [
        (float(p.x), float(p.y))
        for p in (el.pins or ())[:2]
        if p.x is not None and p.y is not None
    ]
    if len(pts) < 2:
        return False
    dx = abs(pts[1][0] - pts[0][0])
    dy = abs(pts[1][1] - pts[0][1])
    return max(dx, dy) >= 10.0 and min(dx, dy) >= 0.35 * max(dx, dy)


def reconcile_diodes_and_polcaps_pixel(
    binary: np.ndarray,
    elements: List[Element],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> None:
    """Annotate pixel-level diode and polcap verification guards onto recognized elements in place.

    Stage: Stage 3 (Verifiers — Diode & Polcap Geometry).
    Inputs: `binary` `work_px` mask, `elements` list of `Element`s, and optional `gray`/`bgr` images.
    Outputs: None; sets `el.polarity.pixel_diode_verdict` (`'polcap'`), `pixel_verified_diode` (`True`),
        or `diagonal_bridge_diode` (`True`) in place.
    """
    if not elements:
        return

    for el in elements:
        if el.comp_type not in ("polcap", "diode", "zener"):
            continue

        if _is_diagonal_diode_element(el):
            el.ensure_polarity().diagonal_bridge_diode = True
            continue

        analysis = classify_diode_or_polcap(binary, el.bbox, gray=gray, bgr=bgr)
        if analysis.verdict == "polcap":
            el.ensure_polarity().pixel_diode_verdict = "polcap"
        elif (
            el.comp_type in ("diode", "zener")
            and analysis.verdict == "diode"
            and analysis.cathode_dir is not None
        ):
            el.ensure_polarity().pixel_verified_diode = True
