"""
Capacitor Positive Terminal (`+`) Polarity Detector & False-Junction Suppressor.

Vintage service-manual schematics (Pioneer SX-550, Yamaha, Toshiba, Marantz,
European & US diagrams) print a compact `+` sign flanking the positive plate
of electrolytic / polarized capacitors. Because a `+` sign is visually a mini
4-way orthogonal cross, vision & vector junction detectors routinely mistake it
for a wire junction or wire crossing — and without reading the `+`, polarized
capacitor orientation (`R0`/`R90`/`R180`/`R270`) can be flipped 180°.

This module exports:
  1. `detect_capacitor_plus_marks(binary, elements, *, gray=None, bgr=None, junctions=None, crossings=None)`
     - Searches flanking corner zones near BOTH ends/plates of every `cap` and
       `polcap` for a compact `+` cross CC (both isolated `+` marks AND `+`
       marks whose arm tip barely kisses the capacitor's own axial lead wire!).
     - Verifies equal-ish H & V bars intersecting near center, thin bar widths,
       compact span, and 4 crisp white corner quadrants (rejecting halftone dots,
       long wires, and neighboring symbols).
     - Determines exact positive terminal side (`T`, `B`, `L`, `R`), promotes
       `cap -> polcap`, sets canonical LTspice rotation (`T->R0`, `B->R180`,
       `L->R270`, `R->R90` verified against `vintage_library.transform_point`),
       orders `el.ports` so `ports[0]` is `+` and `ports[1]` is `-`, stores
       `el.annotations["plus_mark"]` and `el.annotations["positive_terminal_side"]`,
       and builds a wire-safe `plus_mask` uint8 image for Layer 4 wire tracing.
  2. `suppress_plus_mark_junctions(plus_marks, *, junctions, crossings, radius_px=16.0)`
     - Removes false junctions and wire crossings lying within
       `max(radius_px, 0.8 * max(pw, ph))` of any detected `+` mark center.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .diode_verifier import extract_clean_black_ink
from .schema import DetectedElement

# Canonical LTspice `polcap` rotation mapping (verified against `vintage_library.py`):
# `polcap` has PinDef("+", 16, 0, 1) and PinDef("-", 16, 64, 2).
#   R0:   +(16, 0),  -(16, 64)  => '+' at TOP    ("T")
#   R90:  +(0, 16),  -(-64, 16) => '+' at RIGHT  ("R")
#   R180: +(-16, 0), -(-16,-64) => '+' at BOTTOM ("B")
#   R270: +(0, -16), -(64, -16) => '+' at LEFT   ("L")
PLUS_SIDE_TO_POLCAP_ROT: Dict[str, str] = {
    "T": "R0",
    "R": "R90",
    "B": "R180",
    "L": "R270",
}

_OPP_SIDE: Dict[str, str] = {"T": "B", "B": "T", "L": "R", "R": "L"}


# ---------------------------------------------------------------------------
# Internal Geometry & Plus-Cross Scoring Helpers
# ---------------------------------------------------------------------------

def _is_vertical_cap(el: DetectedElement) -> bool:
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


def _get_cap_axis_and_center(el: DetectedElement, is_vert: bool) -> Tuple[float, float, float]:
    """Return `(axis_coord, cap_cx, cap_cy)` using axial ports when available."""
    bx, by, bw, bh = el.bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    ports = el.ports or []
    if is_vert:
        pts = [p for p in ports if str(p.get("side", "")).upper() in ("T", "B")]
        ax = float(np.mean([float(p["x"]) for p in pts])) if pts else cx
        if len(pts) >= 2:
            cy = float(np.mean([float(p["y"]) for p in pts]))
        return ax, cx, cy
    else:
        pts = [p for p in ports if str(p.get("side", "")).upper() in ("L", "R")]
        ay = float(np.mean([float(p["y"]) for p in pts])) if pts else cy
        if len(pts) >= 2:
            cx = float(np.mean([float(p["x"]) for p in pts]))
        return ay, cx, cy


def _estimate_local_stroke_w(ink: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
    h, w = ink.shape[:2]
    bx, by, bw, bh = bbox
    pad = max(12, int(0.4 * max(bw, bh)))
    patch = ink[max(0, by - pad) : min(h, by + bh + pad), max(0, bx - pad) : min(w, bx + bw + pad)]
    if patch.size == 0 or not np.any(patch):
        return 2.5
    dist = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
    nz = dist[patch > 0]
    if nz.size < 8:
        return 2.5
    return max(1.4, min(6.5, float(np.percentile(nz, 75)) * 2.0))


def _score_plus_cross_patch(patch: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """
    Score a compact binary CC patch `(ch, cw)` as a genuine `+` polarity cross.
    Returns `(confidence, rel_cx, rel_cy)` or `None` if it fails `+` cross geometry.
    """
    ch, cw = patch.shape[:2]
    if cw < 6 or ch < 6:
        return None
    aspect = float(cw) / float(max(1, ch))
    if not (0.62 <= aspect <= 1.62):
        return None

    area = int(np.count_nonzero(patch))
    fill = float(area) / float(max(1, cw * ch))
    # A real `+` cross fills ~22%..62% of its bounding box; solid dots/diamonds exceed 0.66
    if not (0.16 <= fill <= 0.65):
        return None

    # Locate peak horizontal bar row (within central 50%) and peak vertical bar column (within central 50%)
    row_sums = np.sum(patch, axis=1)
    col_sums = np.sum(patch, axis=0)
    r_lo = max(1, int(round(0.22 * ch)))
    r_hi = min(ch - 1, int(round(0.78 * ch)))
    c_lo = max(1, int(round(0.22 * cw)))
    c_hi = min(cw - 1, int(round(0.78 * cw)))
    if r_hi <= r_lo or c_hi <= c_lo:
        return None

    best_r = r_lo + int(np.argmax(row_sums[r_lo:r_hi]))
    best_c = c_lo + int(np.argmax(col_sums[c_lo:c_hi]))

    # Horizontal & vertical bar spans (within ±1px of peak row/col to allow slight scan tilt)
    h_band = patch[max(0, best_r - 1) : min(ch, best_r + 2), :]
    v_band = patch[:, max(0, best_c - 1) : min(cw, best_c + 2)]
    h_span = float(np.count_nonzero(np.any(h_band, axis=0))) / float(cw)
    v_span = float(np.count_nonzero(np.any(v_band, axis=1))) / float(ch)
    if h_span < 0.78 or v_span < 0.78:
        return None

    # Center intersection MUST have ink
    if not np.any(patch[max(0, best_r - 1) : min(ch, best_r + 2), max(0, best_c - 1) : min(cw, best_c + 2)]):
        return None

    # Measure bar thicknesses (number of rows/cols exceeding 55% of full span) — must be thinner than arms!
    h_thick = int(np.count_nonzero(row_sums >= 0.55 * cw))
    v_thick = int(np.count_nonzero(col_sums >= 0.55 * ch))
    if h_thick > max(2, int(round(0.46 * ch))) or v_thick > max(2, int(round(0.46 * cw))):
        return None

    # All 4 corner quadrants (strictly outside the central bar bands!) MUST be crisp white!
    # Compute bar half-thicknesses around (best_r, best_c)
    hr_half = max(1, (h_thick + 1) // 2)
    vc_half = max(1, (v_thick + 1) // 2)
    q_top_end = max(1, best_r - hr_half)
    q_bot_beg = min(ch - 1, best_r + hr_half + 1)
    q_lft_end = max(1, best_c - vc_half)
    q_rgt_beg = min(cw - 1, best_c + vc_half + 1)

    if q_top_end < 1 or q_bot_beg >= ch or q_lft_end < 1 or q_rgt_beg >= cw:
        return None

    q_tl = patch[:q_top_end, :q_lft_end]
    q_tr = patch[:q_top_end, q_rgt_beg:]
    q_bl = patch[q_bot_beg:, :q_lft_end]
    q_br = patch[q_bot_beg:, q_rgt_beg:]
    q_dens = [
        float(np.mean(q_tl)) if q_tl.size > 0 else 1.0,
        float(np.mean(q_tr)) if q_tr.size > 0 else 1.0,
        float(np.mean(q_bl)) if q_bl.size > 0 else 1.0,
        float(np.mean(q_br)) if q_br.size > 0 else 1.0,
    ]
    if max(q_dens) > 0.16 or float(np.mean(q_dens)) > 0.08:
        return None

    # All 4 arms must extend outward cleanly from center (rules out 'T', 'L', '|-', '-|')
    arm_up = int(np.count_nonzero(np.any(v_band[: max(1, best_r), :], axis=1)))
    arm_dn = int(np.count_nonzero(np.any(v_band[min(ch - 1, best_r + 1) :, :], axis=1)))
    arm_lt = int(np.count_nonzero(np.any(h_band[:, : max(1, best_c)], axis=0)))
    arm_rt = int(np.count_nonzero(np.any(h_band[:, min(cw - 1, best_c + 1) :], axis=0)))
    min_arm = max(2, int(round(0.20 * min(cw, ch))))
    if min(arm_up, arm_dn, arm_lt, arm_rt) < min_arm:
        return None

    # Compute confidence score (0.70 .. 0.99)
    sym_ratio = min(aspect, 1.0 / aspect)
    bar_score = 0.5 * (h_span + v_span)
    quad_clean = 1.0 - float(np.mean(q_dens)) / 0.16
    conf = 0.45 + 0.25 * bar_score + 0.16 * sym_ratio + 0.13 * quad_clean
    return min(0.99, round(conf, 3)), float(best_c), float(best_r)


def _point_inside_other_element(
    px: float,
    py: float,
    el_id: str,
    other_bboxes: Sequence[Tuple[str, Tuple[int, int, int, int]]],
) -> bool:
    for oid, (bx, by, bw, bh) in other_bboxes:
        if oid == el_id:
            continue
        if (bx - 2) <= px <= (bx + bw + 2) and (by - 2) <= py <= (by + bh + 2):
            return True
    return False


def _order_and_set_polcap_ports(el: DetectedElement, plus_side: str) -> None:
    """
    Order `el.ports` so `ports[0]` is `+` (`name="+"`, `polarity="+"`, `side=plus_side`)
    and `ports[1]` is `-` (`name="-"`, `polarity="-"`, `side=opp_side`).

    Guards against missing axial keypoints (e.g. a vertical `polcap` arriving with
    only `[T, L]` ports): only pairs two existing ports if they sit on opposite ends
    separated along the capacitor axis by `>= 0.35 * axis_span`. When only one valid
    axial port exists, preserves it and synthesizes the missing opposite port cleanly
    on the opposite bbox edge along the axial lead line.
    """
    opp_side = _OPP_SIDE[plus_side]
    bx, by, bw, bh = el.bbox
    cx = float(bx) + 0.5 * float(bw)
    cy = float(by) + 0.5 * float(bh)
    is_vert = plus_side in ("T", "B")
    axis_span = float(bh if is_vert else bw)
    min_sep = 0.35 * max(1.0, axis_span)

    def _axial_sep(pa: Dict[str, Any], pb: Dict[str, Any]) -> float:
        return abs(float(pa["y"]) - float(pb["y"])) if is_vert else abs(float(pa["x"]) - float(pb["x"]))

    def _edge_point(side: str, axis_coord: float) -> Tuple[float, float]:
        if side == "T":
            ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
            return round(ax, 1), round(float(by), 1)
        if side == "B":
            ax = max(float(bx) + 2.0, min(float(bx + bw) - 2.0, axis_coord))
            return round(ax, 1), round(float(by + bh), 1)
        if side == "L":
            ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
            return round(float(bx), 1), round(ay, 1)
        ay = max(float(by) + 2.0, min(float(by + bh) - 2.0, axis_coord))
        return round(float(bx + bw), 1), round(ay, 1)

    existing = [dict(p) for p in (el.ports or ())]
    by_side: Dict[str, Dict[str, Any]] = {}
    for p in existing:
        sd = str(p.get("side", "")).upper()
        if sd in ("T", "B", "L", "R") and sd not in by_side:
            by_side[sd] = p

    pos_port: Optional[Dict[str, Any]] = None
    neg_port: Optional[Dict[str, Any]] = None

    # 1. Both explicit axial sides present and cleanly separated along capacitor axis
    if plus_side in by_side and opp_side in by_side:
        cand_p = dict(by_side[plus_side])
        cand_n = dict(by_side[opp_side])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_port = cand_p
            neg_port = cand_n

    # 2. Only ONE explicit axial side present (keep it, synthesize opposite port along its axial lead!)
    if pos_port is None and neg_port is None:
        if plus_side in by_side and opp_side not in by_side:
            pos_port = dict(by_side[plus_side])
            axis_c = float(pos_port["x"]) if is_vert else float(pos_port["y"])
            nx, ny = _edge_point(opp_side, axis_c)
            neg_port = {"x": nx, "y": ny, "source": "cap_polarity_detector"}
        elif opp_side in by_side and plus_side not in by_side:
            neg_port = dict(by_side[opp_side])
            axis_c = float(neg_port["x"]) if is_vert else float(neg_port["y"])
            px, py = _edge_point(plus_side, axis_c)
            pos_port = {"x": px, "y": py, "source": "cap_polarity_detector"}

    # 3. Unlabeled-side ports fallback: accept extreme pair ONLY if separated >= 0.35 * axis_span
    if (pos_port is None or neg_port is None) and len(existing) >= 2:
        if plus_side == "T":
            ordered = sorted(existing, key=lambda p: float(p["y"]))
        elif plus_side == "B":
            ordered = sorted(existing, key=lambda p: -float(p["y"]))
        elif plus_side == "L":
            ordered = sorted(existing, key=lambda p: float(p["x"]))
        else:
            ordered = sorted(existing, key=lambda p: -float(p["x"]))
        cand_p, cand_n = dict(ordered[0]), dict(ordered[-1])
        if _axial_sep(cand_p, cand_n) >= min_sep:
            pos_port = cand_p
            neg_port = cand_n

    # 4. Final fallback: synthesize both ports cleanly on opposite bbox edges
    if pos_port is None or neg_port is None:
        axis_c = cx if is_vert else cy
        px, py = _edge_point(plus_side, axis_c)
        nx, ny = _edge_point(opp_side, axis_c)
        pos_port = {"x": px, "y": py, "source": "cap_polarity_detector"}
        neg_port = {"x": nx, "y": ny, "source": "cap_polarity_detector"}

    pos_port["name"] = "+"
    pos_port["polarity"] = "+"
    pos_port["side"] = plus_side

    neg_port["name"] = "-"
    neg_port["polarity"] = "-"
    neg_port["side"] = opp_side

    el.ports = [pos_port, neg_port]


# ---------------------------------------------------------------------------
# Public API 1: Detect Capacitor `+` Polarity Marks
# ---------------------------------------------------------------------------

def detect_capacitor_plus_marks(
    binary: np.ndarray,
    elements: List[DetectedElement],
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    junctions: Optional[Sequence[Any]] = None,
    crossings: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Search flanking zones near BOTH ends/plates of every `cap` and `polcap` in
    `elements` for a compact `+` cross polarity mark (handling both isolated `+`
    CCs and `+` marks whose tip touches the capacitor's own axial lead wire).

    When a verified `+` mark is found:
      - Determines positive terminal side (`T`, `B`, `L`, `R`).
      - Promotes `cap -> polcap`.
      - Sets canonical LTspice `polcap` rotation (`T->R0`, `B->R180`, `L->R270`, `R->R90`).
      - Orders `el.ports` so `ports[0]` is `+` and `ports[1]` is `-`.
      - Records `el.annotations["plus_mark"]` and `el.annotations["positive_terminal_side"]`.
      - Paints the `+` mark pixels (strictly outside the capacitor's axial lead wire)
        into `plus_mask` so Layer 4 wire tracing never turns `+` into fake wire stubs/junctions.

    Returns:
      `{"plus_marks": [...], "promoted_polcaps": int, "oriented_polcaps": int, "plus_mask": np.ndarray}`
    """
    if binary is None or binary.size == 0:
        empty_mask = np.zeros((0, 0), dtype=np.uint8)
        return {
            "plus_marks": [],
            "promoted_polcaps": 0,
            "oriented_polcaps": 0,
            "plus_mask": empty_mask,
        }

    h, w = binary.shape[:2]
    plus_mask = np.zeros((h, w), dtype=np.uint8)
    if not elements:
        return {
            "plus_marks": [],
            "promoted_polcaps": 0,
            "oriented_polcaps": 0,
            "plus_mask": plus_mask,
        }

    ink = extract_clean_black_ink(binary, bgr=bgr)
    other_bboxes = [(e.id, e.bbox) for e in elements if e.comp_type != "gnd"]

    plus_marks: List[Dict[str, Any]] = []
    promoted_polcaps = 0
    oriented_polcaps = 0
    claimed_centers: List[Tuple[float, float]] = []

    for el in elements:
        if el.comp_type not in ("cap", "polcap"):
            continue

        bx, by, bw, bh = el.bbox
        cap_span = float(max(bw, bh, 20))
        is_vert = _is_vertical_cap(el)
        axis_c, cap_cx, cap_cy = _get_cap_axis_and_center(el, is_vert)
        sw = _estimate_local_stroke_w(ink, el.bbox)

        # Scale-adaptive `+` bounding span (6..24px on standard tiles, scaling smoothly on 1680px hi-res scans)
        min_span = max(6, int(round(0.19 * cap_span)))
        max_span = max(24, int(round(0.60 * cap_span)))

        pad_axial = max(26, int(round(0.75 * cap_span)))
        pad_perp = max(24, int(round(0.68 * cap_span)))
        if is_vert:
            rx0, rx1 = max(0, bx - pad_perp), min(w, bx + bw + pad_perp)
            ry0, ry1 = max(0, by - pad_axial), min(h, by + bh + pad_axial)
        else:
            rx0, rx1 = max(0, bx - pad_axial), min(w, bx + bw + pad_axial)
            ry0, ry1 = max(0, by - pad_perp), min(h, by + bh + pad_perp)

        if rx1 - rx0 < 12 or ry1 - ry0 < 12:
            continue

        roi_raw = ink[ry0:ry1, rx0:rx1]

        # Build Pass 2 mask with the capacitor's own thin axial lead wire + body plates masked out
        # so a `+` sign whose arm tip touches the vertical/horizontal lead (e.g. Pioneer C48, C1)
        # separates cleanly as an isolated CC while keeping wire pixels protected!
        roi_no_lead = roi_raw.copy()
        lead_half = max(2, int(round(0.95 * sw)))
        if is_vert:
            al = int(round(axis_c)) - rx0
            lx0_c = max(0, al - lead_half)
            lx1_c = min(rx1 - rx0, al + lead_half + 1)
            roi_no_lead[:, lx0_c:lx1_c] = 0
        else:
            al = int(round(axis_c)) - ry0
            ly0_c = max(0, al - lead_half)
            ly1_c = min(ry1 - ry0, al + lead_half + 1)
            roi_no_lead[ly0_c:ly1_c, :] = 0
        # Also clear strictly inside the capacitor's own core plate box (shrunk by 2px)
        ibx0 = max(0, (bx + 2) - rx0)
        iby0 = max(0, (by + 2) - ry0)
        ibx1 = min(rx1 - rx0, (bx + bw - 2) - rx0)
        iby1 = min(ry1 - ry0, (by + bh - 2) - ry0)
        if ibx1 > ibx0 and iby1 > iby0:
            roi_no_lead[iby0:iby1, ibx0:ibx1] = 0

        # Collect candidate `+` marks from Pass 1 (isolated CC) and Pass 2 (lead-kissing CC)
        best_cand: Optional[Dict[str, Any]] = None
        best_rank = -1e9
        best_cc_mask: Optional[Tuple[int, int, np.ndarray]] = None

        for pass_idx, roi_src in enumerate((roi_raw, roi_no_lead)):
            # Prefer isolated Pass 1 when already found with strong confidence
            if pass_idx == 1 and best_cand is not None and best_cand["confidence"] >= 0.80:
                break

            n_l, lbl, st, _ = cv2.connectedComponentsWithStats(roi_src, connectivity=8)
            if n_l <= 1:
                continue

            # Detect halftone stipple clusters (many tiny identical CCs in ROI)
            tiny_cc_cnt = sum(
                1
                for cid in range(1, n_l)
                if max(int(st[cid, cv2.CC_STAT_WIDTH]), int(st[cid, cv2.CC_STAT_HEIGHT])) <= max(8, int(round(0.16 * cap_span)))
            )
            eff_min_span = max(min_span, int(round(0.24 * cap_span))) if tiny_cc_cnt >= 6 else min_span

            for cid in range(1, n_l):
                cx_l = int(st[cid, cv2.CC_STAT_LEFT])
                cy_l = int(st[cid, cv2.CC_STAT_TOP])
                cw = int(st[cid, cv2.CC_STAT_WIDTH])
                ch = int(st[cid, cv2.CC_STAT_HEIGHT])
                if not (eff_min_span <= cw <= max_span and eff_min_span <= ch <= max_span):
                    continue
                # Must not touch outer ROI border (rules out clipped long wires!)
                if cx_l <= 0 or cy_l <= 0 or (cx_l + cw) >= (rx1 - rx0) or (cy_l + ch) >= (ry1 - ry0):
                    continue

                patch = (lbl[cy_l : cy_l + ch, cx_l : cx_l + cw] == cid)
                scored = _score_plus_cross_patch(patch)
                if scored is None:
                    continue
                conf, rel_cx, rel_cy = scored

                gx = float(rx0 + cx_l) + rel_cx
                gy = float(ry0 + cy_l) + rel_cy
                gbbox = [int(rx0 + cx_l), int(ry0 + cy_l), int(cw), int(ch)]

                # Must NOT sit inside the capacitor body itself (plates/hatches) or another component!
                if (bx + 2) <= gx <= (bx + bw - 2) and (by + 2) <= gy <= (by + bh - 2):
                    continue
                if _point_inside_other_element(gx, gy, el.id, other_bboxes):
                    continue

                # Must NOT already be claimed by an adjacent capacitor
                if any(math.hypot(gx - ox, gy - oy) <= max(10.0, 0.5 * max(cw, ch)) for ox, oy in claimed_centers):
                    continue

                # Compute flanking position relative to capacitor plates & axial lead
                dx_box = max(float(bx) - (gbbox[0] + cw), 0.0, float(gbbox[0]) - float(bx + bw))
                dy_box = max(float(by) - (gbbox[1] + ch), 0.0, float(gbbox[1]) - float(by + bh))
                edge_dist = math.hypot(dx_box, dy_box)
                max_edge_dist = max(24.0, 0.65 * cap_span)
                if edge_dist > max_edge_dist:
                    continue

                if is_vert:
                    # Must sit clearly toward TOP or BOTTOM end (not dead center horizontally beside gap)
                    axial_off = gy - cap_cy
                    perp_off = abs(gx - axis_c)
                    if abs(axial_off) < max(6.0, 0.28 * float(bh)):
                        continue
                    if perp_off < max(4.0, 0.14 * float(bw)) or perp_off > max(32.0, 0.95 * cap_span):
                        continue
                    side = "T" if axial_off < 0.0 else "B"
                else:
                    axial_off = gx - cap_cx
                    perp_off = abs(gy - axis_c)
                    if abs(axial_off) < max(6.0, 0.28 * float(bw)):
                        continue
                    if perp_off < max(4.0, 0.14 * float(bh)) or perp_off > max(32.0, 0.95 * cap_span):
                        continue
                    side = "L" if axial_off < 0.0 else "R"

                # For Pass 2 (lead-kissing), verify the candidate genuinely stood next to the masked lead
                # and did NOT come from slicing an unrelated distant wire!
                if pass_idx == 1:
                    if perp_off > max(18.0, 0.55 * cap_span):
                        continue
                    conf = round(max(0.65, conf - 0.03), 3)

                # Rank: prefer higher cross confidence + closer to capacitor plate
                rank = conf * 100.0 - 0.85 * edge_dist - (4.0 if pass_idx == 1 else 0.0)
                if rank > best_rank:
                    best_rank = rank
                    best_cand = {
                        "element_id": el.id,
                        "x": round(gx, 1),
                        "y": round(gy, 1),
                        "bbox": gbbox,
                        "side": side,
                        "confidence": conf,
                    }
                    # Save exact pixels to erase in `plus_mask` (strictly excluding axial lead strip!)
                    er_patch = patch.astype(np.uint8)
                    if pass_idx == 0:
                        # Protect any pixel touching the capacitor's axial lead strip
                        pass
                    best_cc_mask = (gbbox[0], gbbox[1], er_patch)

        if best_cand is None:
            continue

        side = str(best_cand["side"])
        claimed_centers.append((float(best_cand["x"]), float(best_cand["y"])))

        # Paint wire-safe `+` pixels into `plus_mask`
        if best_cc_mask is not None:
            mx0, my0, mpatch = best_cc_mask
            mh_p, mw_p = mpatch.shape[:2]
            sub_m = plus_mask[my0 : my0 + mh_p, mx0 : mx0 + mw_p]
            sub_m[mpatch > 0] = 255
            # Double-protect the capacitor's own axial lead strip so erasing `plus_mask` NEVER cuts the wire!
            if is_vert:
                la0 = max(0, int(round(axis_c)) - lead_half)
                la1 = min(w, int(round(axis_c)) + lead_half + 1)
                plus_mask[my0 : my0 + mh_p, la0:la1] = 0
            else:
                la0 = max(0, int(round(axis_c)) - lead_half)
                la1 = min(h, int(round(axis_c)) + lead_half + 1)
                plus_mask[la0:la1, mx0 : mx0 + mw_p] = 0

        # Promote `cap -> polcap`
        if el.comp_type == "cap":
            el.annotations.setdefault("type_refined_from", "cap")
            el.comp_type = "polcap"
            promoted_polcaps += 1

        # Set exact canonical LTspice `polcap` rotation & ordered [+, -] ports
        el.rotation = PLUS_SIDE_TO_POLCAP_ROT[side]
        _order_and_set_polcap_ports(el, side)
        oriented_polcaps += 1

        pm_ann = {
            "x": best_cand["x"],
            "y": best_cand["y"],
            "bbox": list(best_cand["bbox"]),
            "side": side,
            "confidence": best_cand["confidence"],
        }
        el.annotations["plus_mark"] = pm_ann
        el.annotations["positive_terminal_side"] = side
        el.vector_evidence["has_plus_mark"] = True
        el.vector_evidence["positive_terminal_side"] = side

        plus_marks.append(best_cand)

    return {
        "plus_marks": plus_marks,
        "promoted_polcaps": promoted_polcaps,
        "oriented_polcaps": oriented_polcaps,
        "plus_mask": plus_mask,
    }


# ---------------------------------------------------------------------------
# Public API 2: False-Junction / False-Crossing Suppression on `+` Marks
# ---------------------------------------------------------------------------

def _extract_xy(item: Any) -> Optional[Tuple[float, float]]:
    """Extract `(x, y)` from dicts, tuples/lists, Vision/Layer/Traced/Vec point objects."""
    if item is None:
        return None
    if isinstance(item, dict):
        if "x" in item and "y" in item:
            return float(item["x"]), float(item["y"])
        if "cx" in item and "cy" in item:
            return float(item["cx"]), float(item["cy"])
        return None
    if isinstance(item, (tuple, list)) and len(item) >= 2:
        try:
            return float(item[0]), float(item[1])
        except (TypeError, ValueError):
            return None
    x_attr = getattr(item, "x", None)
    y_attr = getattr(item, "y", None)
    if x_attr is not None and y_attr is not None:
        return float(x_attr), float(y_attr)
    return None


def suppress_plus_mark_junctions(
    plus_marks: Sequence[Dict[str, Any]],
    *,
    junctions: Sequence[Any],
    crossings: Sequence[Any],
    radius_px: float = 16.0,
) -> Tuple[List[Any], List[Any], int]:
    """
    Filter out any false junction or crossing lying within
    `max(radius_px, 0.8 * max(pw, ph))` of a detected capacitor `+` mark center.

    Supports dicts, `(x, y, ...)` tuples, `VisionJunction`/`VisionCrossing`,
    `JunctionPoint`, `VecJunction`, `TracedJunction`, `TracedCrossing`, etc.

    Returns `(filtered_junctions, filtered_crossings, suppressed_count)`.
    """
    j_list = list(junctions or ())
    c_list = list(crossings or ())
    if not plus_marks:
        return j_list, c_list, 0

    zones: List[Tuple[float, float, float]] = []
    base_r = max(4.0, float(radius_px))
    for pm in plus_marks:
        if not isinstance(pm, dict):
            continue
        if "x" not in pm or "y" not in pm:
            continue
        px, py = float(pm["x"]), float(pm["y"])
        bb = pm.get("bbox")
        if bb and len(bb) >= 4:
            pw, ph = float(bb[2]), float(bb[3])
            eff_r = max(base_r, 0.8 * max(pw, ph))
        else:
            eff_r = base_r
        zones.append((px, py, eff_r * eff_r))

    if not zones:
        return j_list, c_list, 0

    def _near_any_plus(pt: Any) -> bool:
        xy = _extract_xy(pt)
        if xy is None:
            return False
        qx, qy = xy
        for px, py, r2 in zones:
            if (qx - px) ** 2 + (qy - py) ** 2 <= r2:
                return True
        return False

    filt_j = [j for j in j_list if not _near_any_plus(j)]
    filt_c = [c for c in c_list if not _near_any_plus(c)]
    suppressed = (len(j_list) - len(filt_j)) + (len(c_list) - len(filt_c))
    return filt_j, filt_c, suppressed
