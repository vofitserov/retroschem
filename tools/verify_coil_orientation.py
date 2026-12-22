#!/usr/bin/env python3
"""
Automated Pixel Bulge-Side Orientation Verifier for Independent Coil Windings (`ind`).

Enforces the Locked Architecture Contract (matching `frontend/js/symbols.js`):
  Canonical 4-way orientation via directed end-lead vector `p0 -> p1` in screen
  coordinates (`+x` right, `+y` down):
    - R0   : p0 top    -> p1 bottom, loops bulge RIGHT (+x), side='R'
    - R90  : p0 right  -> p1 left,   loops bulge DOWN  (+y), side='B'
    - R180 : p0 bottom -> p1 top,    loops bulge LEFT  (-x), side='L'
    - R270 : p0 left   -> p1 right,  loops bulge UP    (-y), side='T'

  Mathematical invariant in screen coordinates `(x right, y down)`:
    Let forward unit vector d = (p1 - p0) / ||p1 - p0|| = (d_x, d_y).
    The canonical bulge unit normal is ALWAYS:
        b = (d_y, -d_x)
    satisfying the screen-space cross product:
        d_x * b_y - d_y * b_x = -1.

  Tap ordering invariant:
    - `tap1` is ALWAYS the middle tap closest to `p0` along `p0 -> p1`.
    - `tap2` is ALWAYS the second middle tap closer to `p1`.
    Whenever `(p0, p1)` are swapped, middle taps are automatically re-sorted along
    the new `p0 -> p1` direction so `(tap1, tap2)` stay strictly ordered.

Usage:
  # Audit + auto-fix orientation across all real datasets and render contact sheet:
  ./.venv/bin/python tools/verify_coil_orientation.py --fix

  # Read-only audit + contact sheet only:
  ./.venv/bin/python tools/verify_coil_orientation.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(2**32))

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MAIN_CHECKOUT = Path("/Users/vofitserov/CircutConverter")
IND_CLASS_ID = 3
TRANSFORMER_CLASS_ID = 4
IND_PIN_NAMES = ("p0", "p1", "tap1", "tap2")

BULGE_SIDE_VEC: Dict[str, Tuple[float, float]] = {
    "R": (1.0, 0.0),
    "B": (0.0, 1.0),
    "L": (-1.0, 0.0),
    "T": (0.0, -1.0),
}
ROT_TO_BULGE_SIDE: Dict[str, str] = {
    "R0": "R",
    "R90": "B",
    "R180": "L",
    "R270": "T",
}
BULGE_SIDE_TO_ROT: Dict[str, str] = {v: k for k, v in ROT_TO_BULGE_SIDE.items()}
OPPOSITE_BULGE_SIDE: Dict[str, str] = {"L": "R", "R": "L", "T": "B", "B": "T"}


# ---------------------------------------------------------------------------
# Pure geometry helpers (screen coordinates: +x right, +y down)
# ---------------------------------------------------------------------------

def canonical_bulge_normal(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> Tuple[float, float]:
    """
    Return the canonical screen-space unit normal `b = (d_y, -d_x)` pointing toward
    the expected coil loop bulge side for directed chord `p0 -> p1`.

    Satisfies `d_x * b_y - d_y * b_x == -1.0` for all non-degenerate `(p0, p1)`.
    """
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return (1.0, 0.0)
    ux, uy = dx / norm, dy / norm
    return (uy, -ux)


def rotation_from_p0_p1(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> str:
    """Decode canonical 4-way rotation (`R0`, `R90`, `R180`, `R270`) from `p0 -> p1`."""
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    if abs(dy) >= abs(dx):
        return "R0" if dy >= 0.0 else "R180"
    return "R270" if dx >= 0.0 else "R90"


def bulge_side_from_p0_p1(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
) -> str:
    """Return canonical bulge side (`'R'`, `'B'`, `'L'`, `'T'`) implied by `p0 -> p1`."""
    return ROT_TO_BULGE_SIDE[rotation_from_p0_p1(p0, p1)]


def order_taps_along_coil(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    taps: Sequence[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    """
    Sort middle tap points by scalar projection along `p0 -> p1` so `tap1` is
    always closest to `p0` and `tap2` is closer to `p1`.
    """
    if len(taps) <= 1:
        return [(float(t[0]), float(t[1])) for t in taps]
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    denom = dx * dx + dy * dy
    if denom < 1e-12:
        return [(float(t[0]), float(t[1])) for t in taps]

    def _proj(pt: Tuple[float, float]) -> float:
        return ((float(pt[0]) - float(p0[0])) * dx + (float(pt[1]) - float(p0[1])) * dy) / denom

    return [(float(t[0]), float(t[1])) for t in sorted(taps, key=_proj)]


def canonicalize_from_bulge_side(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    bulge_side: Optional[str],
    taps: Sequence[Tuple[float, float]] = (),
) -> Tuple[Tuple[float, float], Tuple[float, float], List[Tuple[float, float]], bool]:
    """
    Ensure `(p0, p1)` matches an explicit `bulge_side` (`'L'|'R'|'T'|'B'`) under
    the screen-space right-hand rule `b = (d_y, -d_x)`, swapping `(p0, p1)` if
    needed, and re-sorting `taps` along the final `p0 -> p1` vector.
    """
    p0f = (float(p0[0]), float(p0[1]))
    p1f = (float(p1[0]), float(p1[1]))
    swapped = False
    side = (bulge_side or "").strip().upper()
    if side in BULGE_SIDE_VEC:
        bx, by = canonical_bulge_normal(p0f, p1f)
        wx, wy = BULGE_SIDE_VEC[side]
        dot = bx * wx + by * wy
        if dot < -0.15:
            p0f, p1f = p1f, p0f
            swapped = True
    ordered_taps = order_taps_along_coil(p0f, p1f, taps)
    return p0f, p1f, ordered_taps, swapped


# ---------------------------------------------------------------------------
# Pixel bulge-side measurement
# ---------------------------------------------------------------------------

@dataclass
class BulgeMeasurement:
    status: str  # "ok" | "swap" | "low_margin"
    score: float
    chord_score: float
    arch_score: float
    chord_mass_ratio: float
    com_perp_px: float
    perp_span_px: float
    pos_mass: int
    neg_mass: int
    ink_pixels: int
    label_rotation: str
    label_bulge_side: str
    inferred_bulge_side: str
    reason: str = ""


def _binarize_crop(gray: np.ndarray) -> np.ndarray:
    """Return binary foreground mask (1 = dark ink, 0 = paper background)."""
    if gray.size == 0:
        return np.zeros_like(gray, dtype=np.uint8)
    g = gray.astype(np.uint8)
    # Vintage scans can be light gray or faded sepia; combine Otsu with local adaptive threshold.
    g_min, g_max = int(g.min()), int(g.max())
    if g_max - g_min < 15:
        return np.zeros_like(g, dtype=np.uint8)

    otsu_val, otsu_mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Guard against Otsu splitting near-white noise on very clean crops
    thr = min(int(otsu_val), int(g_max - 0.25 * (g_max - g_min)))
    global_mask = (g <= thr).astype(np.uint8)

    block = max(11, (min(g.shape[:2]) // 3) | 1)
    if block > 31:
        block = 31
    adap = cv2.adaptiveThreshold(
        g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 10
    )
    adap_mask = (adap > 0).astype(np.uint8)
    # Require pixels to be dark globally OR strongly dark locally (prevents speck amplification)
    strict_local = (g <= min(215, int(g_max - 0.18 * (g_max - g_min)))).astype(np.uint8)
    mask = ((global_mask > 0) | ((adap_mask > 0) & (strict_local > 0))).astype(np.uint8)
    return mask


def _filter_coil_components(
    mask: np.ndarray,
    t_grid: np.ndarray,
    s_grid: np.ndarray,
    chord_len: float,
    perp_limit: float,
) -> np.ndarray:
    """
    Keep connected components that belong to the coil body near the spine/loops
    and discard detached border clutter, RefDes corners, or stray specks.
    """
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels <= 1:
        return mask

    # Axial interior of the coil body
    body_band = (t_grid >= 0.08) & (t_grid <= 0.92) & (np.abs(s_grid) <= perp_limit)
    kept = np.zeros_like(mask, dtype=np.uint8)
    comp_infos: List[Tuple[int, int, float]] = []  # (label_id, body_area, min_dist_to_chord)

    for cid in range(1, n_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 3:
            continue
        cmask = (labels == cid) & body_band
        b_area = int(cmask.sum())
        if b_area < 3:
            continue
        min_s = float(np.abs(s_grid[cmask]).min())
        comp_infos.append((cid, b_area, min_s))

    if not comp_infos:
        return mask

    # Keep the dominant component(s) that reach close to the coil chord or span significant body area
    max_b_area = max(x[1] for x in comp_infos)
    near_thresh = max(3.5, 0.35 * perp_limit)
    for cid, b_area, min_s in comp_infos:
        if b_area >= 0.20 * max_b_area or min_s <= near_thresh:
            kept[labels == cid] = 1
    return kept if int(kept.sum()) >= 5 else mask


def measure_coil_bulge(
    image: np.ndarray,
    bbox_xyxy_px: Sequence[float],
    p0_px: Tuple[float, float],
    p1_px: Tuple[float, float],
    taps_px: Sequence[Tuple[float, float]] = (),
    *,
    swap_threshold: float = 0.22,
    low_margin_threshold: float = 0.22,
    min_ink_pixels: int = 12,
) -> BulgeMeasurement:
    """
    Measure foreground ink asymmetry across the directed `p0 -> p1` chord inside
    the coil bounding box and compare against the canonical right-hand rule.

    Positive `score` means the coil loops bulge on the canonical right-hand-rule side `b = (d_y, -d_x)`.
    Negative `score` means the coil loops bulge on the opposite side (`-b`), so `(p0, p1)` should be swapped.
    """
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy_px]
    p0x, p0y = float(p0_px[0]), float(p0_px[1])
    p1x, p1y = float(p1_px[0]), float(p1_px[1])

    label_rot = rotation_from_p0_p1((p0x, p0y), (p1x, p1y))
    label_side = ROT_TO_BULGE_SIDE[label_rot]

    vx, vy = p1x - p0x, p1y - p0y
    chord_len = math.hypot(vx, vy)
    if chord_len < 4.0:
        return BulgeMeasurement(
            status="low_margin",
            score=0.0,
            chord_score=0.0,
            arch_score=0.0,
            chord_mass_ratio=0.0,
            com_perp_px=0.0,
            perp_span_px=0.0,
            pos_mass=0,
            neg_mass=0,
            ink_pixels=0,
            label_rotation=label_rot,
            label_bulge_side=label_side,
            inferred_bulge_side=label_side,
            reason="degenerate_short_chord",
        )

    dx, dy = vx / chord_len, vy / chord_len
    bx, by = dy, -dx  # Canonical screen-space right-hand-rule bulge normal

    # Detect hooked/diagonal end leads (where p0 and p1 sit on opposite lateral edges of the box).
    # For a diagonal chord, the tilted p0->p1 line cuts straight across the coil loops, so we must
    # evaluate bulge asymmetry along the pure axis-aligned normal instead of the tilted diagonal chord.
    box_w = max(1.0, x1 - x0)
    box_h = max(1.0, y1 - y0)
    is_vert = abs(vy) >= abs(vx)
    diag_frac = (abs(vx) / box_w) if is_vert else (abs(vy) / box_h)
    is_diagonal_chord = diag_frac > 0.38
    if is_diagonal_chord:
        # Pure axis-aligned forward & canonical bulge normal matching label_rot
        if is_vert:
            dx, dy = (0.0, 1.0) if vy >= 0.0 else (0.0, -1.0)
        else:
            dx, dy = (1.0, 0.0) if vx >= 0.0 else (-1.0, 0.0)
        bx, by = dy, -dx
        anchor_x, anchor_y = 0.5 * (p0x + p1x), 0.5 * (p0y + p1y)
        axis_len = max(4.0, abs(vy) if is_vert else abs(vx))
        p0_proj_x = anchor_x - 0.5 * axis_len * dx
        p0_proj_y = anchor_y - 0.5 * axis_len * dy
    else:
        axis_len = chord_len
        p0_proj_x, p0_proj_y = p0x, p0y

    # Crop tight bbox (include p0/p1 slightly padded by 2px so spine ink right on edge isn't clipped)
    cx0 = max(0, int(math.floor(min(x0, p0x, p1x))) - 2)
    cy0 = max(0, int(math.floor(min(y0, p0y, p1y))) - 2)
    cx1 = min(w, int(math.ceil(max(x1, p0x, p1x))) + 2)
    cy1 = min(h, int(math.ceil(max(y1, p0y, p1y))) + 2)
    if cx1 - cx0 < 3 or cy1 - cy0 < 3:
        return BulgeMeasurement(
            status="low_margin",
            score=0.0,
            chord_score=0.0,
            arch_score=0.0,
            chord_mass_ratio=0.0,
            com_perp_px=0.0,
            perp_span_px=0.0,
            pos_mass=0,
            neg_mass=0,
            ink_pixels=0,
            label_rotation=label_rot,
            label_bulge_side=label_side,
            inferred_bulge_side=label_side,
            reason="tiny_crop",
        )

    crop = gray[cy0:cy1, cx0:cx1]
    raw_mask = _binarize_crop(crop)

    # Local coordinates relative to p0 (or axis-aligned start for diagonal-chord coils) inside crop
    ys, xs = np.mgrid[cy0:cy1, cx0:cx1].astype(np.float32)
    rx = xs - p0_proj_x
    ry = ys - p0_proj_y
    t_grid = (rx * dx + ry * dy) / float(axis_len)  # 0 at p0, 1 at p1
    s_grid = rx * bx + ry * by  # >0 on canonical bulge side, <0 on opposite side

    # Bounding-box perpendicular extent relative to spine reference
    box_corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    corner_s = [(cx - p0_proj_x) * bx + (cy - p0_proj_y) * by for cx, cy in box_corners]
    s_box_min, s_box_max = min(corner_s), max(corner_s)
    box_perp_span = max(4.0, s_box_max - s_box_min)

    # Restrict strictly to the labeled bbox (tiny 1px slack) so adjacent transformer windings/cores stay out
    in_bbox = (
        (xs >= x0 - 1.0) & (xs <= x1 + 1.0) &
        (ys >= y0 - 1.0) & (ys <= y1 + 1.0)
    )
    mask = raw_mask * in_bbox.astype(np.uint8)

    # Mask out outgoing middle-tap lead stubs so a tap wire exiting the spine side does not bias ink COM
    for tx, ty in taps_px:
        t_tap = ((float(tx) - p0_proj_x) * dx + (float(ty) - p0_proj_y) * dy) / float(axis_len)
        s_tap = (float(tx) - p0_proj_x) * bx + (float(ty) - p0_proj_y) * by
        # Mask a narrow band right at the tap exit wire stub near (tx, ty)
        tap_dist2 = (xs - float(tx)) ** 2 + (ys - float(ty)) ** 2
        tap_r = max(3.5, 0.14 * box_perp_span)
        mask[tap_dist2 <= tap_r * tap_r] = 0
        # If the tap extends noticeably beyond the spine on one side, mask that thin orthogonal wire strip
        if abs(s_tap) > 0.25 * box_perp_span:
            t_band = np.abs(t_grid - t_tap) <= max(0.04, 2.5 / float(axis_len))
            s_beyond = (s_grid * math.copysign(1.0, s_tap)) >= 0.45 * abs(s_tap)
            mask[t_band & s_beyond] = 0

    # Filter detached clutter components
    perp_limit = max(box_perp_span, 6.0)
    filt_mask = _filter_coil_components(mask, t_grid, s_grid, chord_len, perp_limit)

    # Sample strictly inside the axial body `[0.10, 0.90]` to mask out end-lead stubs at p0/p1
    body_sel = (filt_mask > 0) & (t_grid >= 0.10) & (t_grid <= 0.90)
    if int(body_sel.sum()) < min_ink_pixels:
        # Relax axial margin slightly for very short 2-loop partial coils
        body_sel = (filt_mask > 0) & (t_grid >= 0.04) & (t_grid <= 0.96)

    s_vals = s_grid[body_sel]
    ink_pixels = int(s_vals.size)
    if ink_pixels < min_ink_pixels:
        return BulgeMeasurement(
            status="low_margin",
            score=0.0,
            chord_score=0.0,
            arch_score=0.0,
            chord_mass_ratio=0.0,
            com_perp_px=0.0,
            perp_span_px=float(box_perp_span),
            pos_mass=0,
            neg_mass=0,
            ink_pixels=ink_pixels,
            label_rotation=label_rot,
            label_bulge_side=label_side,
            inferred_bulge_side=label_side,
            reason=f"too_few_ink_pixels({ink_pixels})",
        )

    s_p05, s_p95 = float(np.percentile(s_vals, 5)), float(np.percentile(s_vals, 95))
    ink_span = max(3.0, s_p95 - s_p05)
    s_mid = 0.5 * (s_p05 + s_p95)
    com_perp = float(np.mean(s_vals))

    # Signal 1: Chord-referenced ink mass & COM (ignores ink sitting right on the p0->p1 line)
    deadband = max(1.0, 0.06 * ink_span)
    pos_mass = int(np.sum(s_vals > deadband))
    neg_mass = int(np.sum(s_vals < -deadband))
    total_sided = pos_mass + neg_mass
    chord_mass_ratio = (pos_mass - neg_mass) / float(max(1, total_sided))
    com_norm = max(-1.0, min(1.0, com_perp / max(2.0, 0.35 * ink_span)))
    chord_score = 0.55 * chord_mass_ratio + 0.45 * com_norm

    # Signal 2: Arch-vs-cusp density profile relative to the ink's own midpoint `s_mid`
    # For semicircle arcs x = R*sin(theta), mean(x) - mid = +0.137*R and outer-35% mass ratio ~ +0.41
    half_span = max(1.5, 0.5 * ink_span)
    s_rel = (s_vals - s_mid) / half_span  # roughly in [-1, +1]
    arch_com = max(-1.0, min(1.0, float(np.mean(s_rel)) / 0.22))
    outer_pos = int(np.sum(s_rel > 0.30))
    outer_neg = int(np.sum(s_rel < -0.30))
    outer_ratio = (outer_pos - outer_neg) / float(max(1, outer_pos + outer_neg))
    arch_score = 0.5 * arch_com + 0.5 * outer_ratio

    # Decide how strongly chord_score vs arch_score should contribute:
    # - When end leads form a diagonal chord (hooked opposite-corner leads or partial border cut),
    #   rely strictly on the axis-aligned arch-vs-cusp profile and require a stricter swap threshold!
    # - When the labeled chord sits on the spine, |s_mid| / half_span is ~1.0 -> chord_score is authoritative!
    # - When the labeled chord cuts down the middle (|s_mid| / half_span < 0.35), blend in arch_score.
    effective_swap_thr = swap_threshold
    if is_diagonal_chord:
        score = arch_score
        reason = f"diag_chord_arch(df={diag_frac:.2f})"
        effective_swap_thr = max(swap_threshold, 0.32)
    else:
        chord_off_center = min(1.0, abs(s_mid) / half_span)
        if chord_off_center >= 0.35:
            score = chord_score
            reason = "chord_ink"
        else:
            w_chord = chord_off_center / 0.35
            score = w_chord * chord_score + (1.0 - w_chord) * (0.65 * arch_score + 0.35 * chord_score)
            reason = "mid_chord_arch_blend"

    if score <= -effective_swap_thr:
        status = "swap"
        inferred_side = OPPOSITE_BULGE_SIDE[label_side]
    elif score >= low_margin_threshold:
        status = "ok"
        inferred_side = label_side
    else:
        status = "low_margin"
        inferred_side = label_side if score >= 0.0 else OPPOSITE_BULGE_SIDE[label_side]
        reason = f"low_margin({reason},s={score:+.2f})"

    return BulgeMeasurement(
        status=status,
        score=round(float(score), 4),
        chord_score=round(float(chord_score), 4),
        arch_score=round(float(arch_score), 4),
        chord_mass_ratio=round(float(chord_mass_ratio), 4),
        com_perp_px=round(float(com_perp), 2),
        perp_span_px=round(float(ink_span), 2),
        pos_mass=pos_mass,
        neg_mass=neg_mass,
        ink_pixels=ink_pixels,
        label_rotation=label_rot,
        label_bulge_side=label_side,
        inferred_bulge_side=inferred_side,
        reason=reason,
    )


def verify_and_fix_coil(
    image: np.ndarray,
    bbox_norm: Sequence[float],
    p0_norm: Tuple[float, float],
    p1_norm: Tuple[float, float],
    taps_norm: Sequence[Tuple[float, float]] = (),
    *,
    swap_threshold: float = 0.22,
    low_margin_threshold: float = 0.22,
    auto_swap: bool = True,
) -> Dict[str, Any]:
    """
    Verify one normalized `ind` winding against the image and (when `auto_swap=True`)
    swap `(p0, p1)` and re-sort `(tap1, tap2)` whenever pixel ink clearly contradicts
    the current label ordering.
    """
    h, w = image.shape[:2]
    bbox_px = [
        float(bbox_norm[0]) * w,
        float(bbox_norm[1]) * h,
        float(bbox_norm[2]) * w,
        float(bbox_norm[3]) * h,
    ]
    p0_px = (float(p0_norm[0]) * w, float(p0_norm[1]) * h)
    p1_px = (float(p1_norm[0]) * w, float(p1_norm[1]) * h)
    taps_px = [(float(tx) * w, float(ty) * h) for tx, ty in taps_norm]

    meas = measure_coil_bulge(
        image,
        bbox_px,
        p0_px,
        p1_px,
        taps_px,
        swap_threshold=swap_threshold,
        low_margin_threshold=low_margin_threshold,
    )

    out_p0 = (float(p0_norm[0]), float(p0_norm[1]))
    out_p1 = (float(p1_norm[0]), float(p1_norm[1]))
    swapped = False
    if auto_swap and meas.status == "swap":
        out_p0, out_p1 = out_p1, out_p0
        swapped = True

    out_taps = order_taps_along_coil(out_p0, out_p1, taps_norm)
    final_rot = rotation_from_p0_p1(out_p0, out_p1)
    final_side = ROT_TO_BULGE_SIDE[final_rot]

    return {
        "p0_norm": out_p0,
        "p1_norm": out_p1,
        "taps_norm": out_taps,
        "rotation": final_rot,
        "loop_bulge_side": final_side,
        "swapped": swapped,
        "measurement": meas,
    }


# ---------------------------------------------------------------------------
# Visual contact sheet renderer
# ---------------------------------------------------------------------------

def render_coil_crop_card(
    image: np.ndarray,
    bbox_norm: Sequence[float],
    p0_norm: Tuple[float, float],
    p1_norm: Tuple[float, float],
    taps_norm: Sequence[Tuple[float, float]],
    *,
    status: str = "ok",
    swapped: bool = False,
    cell: int = 240,
) -> np.ndarray:
    """Render a zoomed crop of one coil with bbox, pins, p0->p1 vector, and bulge normal."""
    h, w = image.shape[:2]
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
    x0, y0, x1, y1 = (
        bbox_norm[0] * w,
        bbox_norm[1] * h,
        bbox_norm[2] * w,
        bbox_norm[3] * h,
    )
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = max(28.0, 0.65 * max(bw, bh))
    cx0 = max(0, int(math.floor(x0 - pad)))
    cy0 = max(0, int(math.floor(y0 - pad)))
    cx1 = min(w, int(math.ceil(x1 + pad)))
    cy1 = min(h, int(math.ceil(y1 + pad)))
    crop = bgr[cy0:cy1, cx0:cx1].copy()
    ch, cw = crop.shape[:2]
    scale = (cell - 8) / float(max(1, cw, ch))
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    resized = cv2.resize(
        crop,
        (nw, nh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
    )

    def _pt(nx: float, ny: float) -> Tuple[int, int]:
        return (
            int(round((nx * w - cx0) * scale)),
            int(round((ny * h - cy0) * scale)),
        )

    # Box color: green=ok, cyan=swapped, orange/red=low_margin
    if swapped:
        box_col = (220, 170, 0)
    elif status == "low_margin":
        box_col = (0, 80, 240)
    else:
        box_col = (40, 175, 40)

    bx0, by0 = _pt(bbox_norm[0], bbox_norm[1])
    bx1, by1 = _pt(bbox_norm[2], bbox_norm[3])
    cv2.rectangle(resized, (bx0, by0), (bx1, by1), box_col, 2)

    q0 = _pt(p0_norm[0], p0_norm[1])
    q1 = _pt(p1_norm[0], p1_norm[1])
    # Directed arrow p0 -> p1
    cv2.arrowedLine(resized, q0, q1, (220, 60, 20), 2, tipLength=0.22)
    # Canonical bulge normal arrow from chord midpoint
    mx, my = 0.5 * (q0[0] + q1[0]), 0.5 * (q0[1] + q1[1])
    bx, by = canonical_bulge_normal(q0, q1)
    arrow_len = max(14.0, min(28.0, 0.28 * math.hypot(q1[0] - q0[0], q1[1] - q0[1])))
    b_end = (int(round(mx + bx * arrow_len)), int(round(my + by * arrow_len)))
    cv2.arrowedLine(
        resized,
        (int(round(mx)), int(round(my))),
        b_end,
        (0, 140, 255),
        2,
        tipLength=0.35,
    )

    # Keypoints: p0 (green), p1 (blue), tap1/tap2 (magenta)
    cv2.circle(resized, q0, 5, (0, 190, 0), -1)
    cv2.circle(resized, q0, 6, (0, 0, 0), 1)
    cv2.putText(resized, "p0", (q0[0] + 5, q0[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 130, 0), 1, cv2.LINE_AA)

    cv2.circle(resized, q1, 5, (230, 60, 0), -1)
    cv2.circle(resized, q1, 6, (0, 0, 0), 1)
    cv2.putText(resized, "p1", (q1[0] + 5, q1[1] + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 40, 0), 1, cv2.LINE_AA)

    for idx, tap in enumerate(taps_norm[:2]):
        qt = _pt(tap[0], tap[1])
        cv2.drawMarker(resized, qt, (210, 0, 210), cv2.MARKER_DIAMOND, 10, 2)
        cv2.putText(
            resized,
            f"t{idx + 1}",
            (qt[0] + 6, qt[1] + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 0, 180),
            1,
            cv2.LINE_AA,
        )

    return resized


def render_orientation_mosaic(
    cards: Sequence[Tuple[str, np.ndarray, str]],
    out_path: Path,
    *,
    cell: int = 240,
    cols: int = 8,
) -> None:
    """
    Assemble `(header_text, crop_bgr, tag_kind)` cards into a PNG contact sheet.
    `tag_kind` in `("ok", "swapped", "low_margin")` controls header bar tint.
    """
    if not cards:
        return
    rows = math.ceil(len(cards) / cols)
    header_h = 24
    canvas = np.full((rows * (cell + header_h), cols * cell, 3), 245, dtype=np.uint8)
    hdr_colors = {
        "ok": (35, 85, 45),
        "swapped": (135, 95, 15),
        "low_margin": (35, 45, 175),
    }
    for i, (label, img, kind) in enumerate(cards):
        r, c = divmod(i, cols)
        y_off = r * (cell + header_h)
        x_off = c * cell
        ih, iw = img.shape[:2]
        scale = min((cell - 6) / max(1, iw), (cell - 6) / max(1, ih))
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        if nw != iw or nh != ih:
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        px = x_off + (cell - nw) // 2
        py = y_off + header_h + (cell - nh) // 2
        canvas[py:py + nh, px:px + nw] = img
        cv2.rectangle(canvas, (x_off, y_off), (x_off + cell - 1, y_off + cell + header_h - 1), (185, 185, 185), 1)
        cv2.rectangle(canvas, (x_off, y_off), (x_off + cell - 1, y_off + header_h), hdr_colors.get(kind, (45, 45, 55)), -1)
        cv2.putText(
            canvas,
            label[:34],
            (x_off + 4, y_off + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


# ---------------------------------------------------------------------------
# Dataset-level audit & auto-fix CLI
# ---------------------------------------------------------------------------

def _data_roots() -> List[Path]:
    roots = [REPO]
    env = os.environ.get("RETROSCHEM_DATA_ROOT")
    if env:
        p = Path(env)
        if p.exists() and p.resolve() != REPO.resolve():
            roots.append(p)
    if MAIN_CHECKOUT.exists() and MAIN_CHECKOUT.resolve() != REPO.resolve():
        roots.append(MAIN_CHECKOUT)
    return roots


def resolve_image_path(rel_path: str, dataset_subdir: str = "") -> Optional[Path]:
    p = Path(rel_path)
    if p.is_absolute() and p.is_file():
        return p
    for root in _data_roots():
        if dataset_subdir:
            cand = root / dataset_subdir / rel_path
            if cand.is_file():
                return cand
        cand2 = root / rel_path
        if cand2.is_file():
            return cand2
    return None


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _format_ind_yolo_line(
    bbox_norm: Sequence[float],
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    taps: Sequence[Tuple[float, float]],
) -> str:
    b = [_clamp01(v) for v in bbox_norm]
    kpts: List[Optional[Tuple[float, float]]] = [p0, p1]
    for t in taps[:2]:
        kpts.append(t)
    while len(kpts) < 4:
        kpts.append(None)
    for k in kpts:
        if k is not None:
            b = [min(b[0], _clamp01(k[0])), min(b[1], _clamp01(k[1])), max(b[2], _clamp01(k[0])), max(b[3], _clamp01(k[1]))]
    cx = 0.5 * (b[0] + b[2])
    cy = 0.5 * (b[1] + b[3])
    bw = max(0.002, b[2] - b[0])
    bh = max(0.002, b[3] - b[1])
    vals: List[Any] = [IND_CLASS_ID, cx, cy, bw, bh]
    for k in kpts:
        if k is None:
            vals.extend([0.0, 0.0, 0])
        else:
            vals.extend([_clamp01(k[0]), _clamp01(k[1]), 2])
    return " ".join(str(v) if isinstance(v, int) else f"{v:.6f}" for v in vals)


def _audit_tiles1000(fix: bool, swap_threshold: float, low_margin_threshold: float) -> Tuple[List[Dict[str, Any]], List[Tuple[str, np.ndarray, str]]]:
    from tools.label_tiles import to_oracle, yolo_lines

    root = REPO / "training/tiles_1000_gt"
    man_p = root / "manifest.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else None
    man_by_id = {t["tile_id"]: t for t in (man.get("tiles", []) if man else [])}

    records: List[Dict[str, Any]] = []
    cards: List[Tuple[str, np.ndarray, str]] = []
    man_dirty = False

    for lp in sorted((root / "labels").glob("*.json")):
        data = json.loads(lp.read_text())
        inds = [c for c in data.get("components", []) if c.get("type") == "ind"]
        if not inds:
            continue
        img_p = resolve_image_path(data["image_path"])
        if img_p is None:
            continue
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        tile_changed = False
        tid = data["tile_id"]
        for c in inds:
            pins = {p["name"]: (float(p["x_norm"]), float(p["y_norm"])) for p in c.get("pins", [])}
            if "p0" not in pins or "p1" not in pins:
                continue
            taps = [pins[n] for n in ("tap1", "tap2") if n in pins]
            res = verify_and_fix_coil(
                img,
                c["bbox_norm"],
                pins["p0"],
                pins["p1"],
                taps,
                swap_threshold=swap_threshold,
                low_margin_threshold=low_margin_threshold,
                auto_swap=fix,
            )
            meas: BulgeMeasurement = res["measurement"]
            if fix and res["swapped"]:
                tile_changed = True
                old_p0, old_p1 = pins["p0"], pins["p1"]
                new_pins = [
                    {"name": "p0", "x_norm": round(res["p0_norm"][0], 4), "y_norm": round(res["p0_norm"][1], 4)},
                    {"name": "p1", "x_norm": round(res["p1_norm"][0], 4), "y_norm": round(res["p1_norm"][1], 4)},
                ]
                for idx, tpt in enumerate(res["taps_norm"][:2]):
                    new_pins.append({"name": f"tap{idx + 1}", "x_norm": round(tpt[0], 4), "y_norm": round(tpt[1], 4)})
                c["pins"] = new_pins
                c["loop_bulge_side"] = res["loop_bulge_side"]
                # Remap any net pin refs on this swapped ind component (p0 <-> p1, tap1 <-> tap2)
                cid = c["id"]
                swap_map = {f"{cid}.p0": f"{cid}.p1", f"{cid}.p1": f"{cid}.p0"}
                if len(taps) == 2:
                    swap_map[f"{cid}.tap1"] = f"{cid}.tap2"
                    swap_map[f"{cid}.tap2"] = f"{cid}.tap1"
                for net in data.get("nets", []):
                    net["members"] = sorted({swap_map.get(m, m) for m in net.get("members", [])})
            elif fix:
                # Ensure taps are canonically sorted and loop_bulge_side is recorded
                new_pins = [
                    {"name": "p0", "x_norm": round(res["p0_norm"][0], 4), "y_norm": round(res["p0_norm"][1], 4)},
                    {"name": "p1", "x_norm": round(res["p1_norm"][0], 4), "y_norm": round(res["p1_norm"][1], 4)},
                ]
                for idx, tpt in enumerate(res["taps_norm"][:2]):
                    new_pins.append({"name": f"tap{idx + 1}", "x_norm": round(tpt[0], 4), "y_norm": round(tpt[1], 4)})
                if c.get("pins") != new_pins or c.get("loop_bulge_side") != res["loop_bulge_side"]:
                    c["pins"] = new_pins
                    c["loop_bulge_side"] = res["loop_bulge_side"]
                    tile_changed = True

            rec = {
                "dataset": "tiles_1000_gt",
                "tile_id": tid,
                "comp_id": c["id"],
                "refdes": c.get("refdes"),
                "n_pins": 2 + len(res["taps_norm"][:2]),
                "rotation": res["rotation"],
                "loop_bulge_side": res["loop_bulge_side"],
                "swapped": res["swapped"],
                "is_partial": bool(c.get("is_partial_on_border")),
                **asdict(meas),
            }
            records.append(rec)
            kind = "swapped" if res["swapped"] else ("low_margin" if meas.status == "low_margin" else "ok")
            hdr = f"t1k:{tid[:12]} {res['rotation']} {rec['n_pins']}P s={meas.score:+.2f}" + (" SWP" if res["swapped"] else (" LOW" if meas.status == "low_margin" else ""))
            cards.append((hdr, render_coil_crop_card(img, c["bbox_norm"], res["p0_norm"], res["p1_norm"], res["taps_norm"], status=meas.status, swapped=res["swapped"]), kind))

        if fix and tile_changed:
            lp.write_text(json.dumps(data, indent=1, ensure_ascii=False))
            split = data.get("split", "train")
            yp = root / "yolo" / split / "labels" / f"{tid}.txt"
            if yp.parent.exists():
                yp.write_text("\n".join(yolo_lines(data)) + "\n")
            op = root / "oracle" / f"{tid}.json"
            if op.parent.exists():
                op.write_text(json.dumps(to_oracle(data), indent=1, ensure_ascii=False))
                if tid in man_by_id:
                    man_by_id[tid]["annotation_sha256"] = hashlib.sha256(op.read_bytes()).hexdigest()
                    man_dirty = True

    if fix and man_dirty and man is not None:
        man_p.write_text(json.dumps(man, indent=1))
    return records, cards


def _frozen_golden_annotation_paths() -> set[Path]:
    mp = REPO / "training/golden_eval/manifest.json"
    out: set[Path] = set()
    if not mp.is_file():
        return out
    try:
        for t in json.loads(mp.read_text(encoding="utf-8")).get("tiles", []):
            if t.get("annotation_path"):
                out.add((REPO / t["annotation_path"]).resolve())
    except Exception:
        pass
    return out


FROZEN_GOLDEN_ANNS = _frozen_golden_annotation_paths()


def _audit_distilled_dataset(
    name: str,
    yolo_subdirs: Sequence[str],
    fix: bool,
    swap_threshold: float,
    low_margin_threshold: float,
) -> Tuple[List[Dict[str, Any]], List[Tuple[str, np.ndarray, str]]]:
    root = REPO / "training" / name
    man = json.loads((root / "manifest.json").read_text())
    by_id = {t["tile_id"]: t for t in man.get("tiles", [])}
    records: List[Dict[str, Any]] = []
    cards: List[Tuple[str, np.ndarray, str]] = []

    for sub in yolo_subdirs:
        yd = root / sub
        if not yd.exists():
            continue
        for tp in sorted(yd.glob("*.txt")):
            lines = [ln.strip() for ln in tp.read_text().splitlines() if ln.strip()]
            has_ind = any(int(ln.split()[0]) == IND_CLASS_ID for ln in lines)
            if not has_ind:
                continue
            tid = tp.stem
            tinfo = by_id.get(tid, {})
            ip = tinfo.get("image_path")
            img_p = resolve_image_path(ip, f"training/{name}") if ip else None
            if img_p is None:
                for cand in (f"images/{tid}.png", f"images/train/{tid}.png", f"images/val/{tid}.png"):
                    img_p = resolve_image_path(cand, f"training/{name}")
                    if img_p is not None:
                        break
            if img_p is None:
                continue
            img = cv2.imread(str(img_p))
            if img is None:
                continue

            new_lines: List[str] = []
            changed = False
            ind_idx = 0
            # Also sync corresponding annotations/<tid>.json if it stores pins
            ann_p = root / "annotations" / f"{tid}.json"
            ann_data = json.loads(ann_p.read_text()) if ann_p.is_file() else None
            ann_inds = [o for o in (ann_data.get("objects", []) if ann_data else []) if o.get("cls") == "ind"]

            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                if cid != IND_CLASS_ID or len(parts) < 17:
                    new_lines.append(ln)
                    continue
                cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                bbox_norm = [cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh]
                kpts = []
                for k in range(4):
                    kx, ky, kv = float(parts[5 + 3 * k]), float(parts[6 + 3 * k]), int(float(parts[7 + 3 * k]))
                    kpts.append((kx, ky, kv))
                if kpts[0][2] <= 0 or kpts[1][2] <= 0:
                    new_lines.append(ln)
                    ind_idx += 1
                    continue
                p0 = (kpts[0][0], kpts[0][1])
                p1 = (kpts[1][0], kpts[1][1])
                taps = [(kpts[k][0], kpts[k][1]) for k in (2, 3) if kpts[k][2] > 0]
                res = verify_and_fix_coil(
                    img,
                    bbox_norm,
                    p0,
                    p1,
                    taps,
                    swap_threshold=swap_threshold,
                    low_margin_threshold=low_margin_threshold,
                    auto_swap=fix,
                )
                meas: BulgeMeasurement = res["measurement"]
                if fix and res["swapped"]:
                    changed = True
                    new_lines.append(_format_ind_yolo_line(bbox_norm, res["p0_norm"], res["p1_norm"], res["taps_norm"]))
                    if ind_idx < len(ann_inds):
                        ao = ann_inds[ind_idx]
                        ao["loop_bulge_side"] = res["loop_bulge_side"]
                        ao["rotation"] = res["rotation"]
                        ao["p0"] = [round(res["p0_norm"][0], 4), round(res["p0_norm"][1], 4)]
                        ao["p1"] = [round(res["p1_norm"][0], 4), round(res["p1_norm"][1], 4)]
                        ao["taps"] = [[round(tx, 4), round(ty, 4)] for tx, ty in res["taps_norm"][:2]]
                else:
                    new_lines.append(ln)

                rec = {
                    "dataset": name,
                    "tile_id": tid,
                    "comp_id": f"ind_{ind_idx}",
                    "refdes": ann_inds[ind_idx].get("refdes") if ind_idx < len(ann_inds) else None,
                    "n_pins": 2 + len(res["taps_norm"][:2]),
                    "rotation": res["rotation"],
                    "loop_bulge_side": res["loop_bulge_side"],
                    "swapped": res["swapped"],
                    "is_partial": False,
                    **asdict(meas),
                }
                records.append(rec)
                kind = "swapped" if res["swapped"] else ("low_margin" if meas.status == "low_margin" else "ok")
                short_ds = {"new_brand_tiles": "nb", "multi_brand_tiles": "mb", "yamaha_tiles": "ym"}[name]
                hdr = f"{short_ds}:{tid[:12]} {res['rotation']} {rec['n_pins']}P s={meas.score:+.2f}" + (" SWP" if res["swapped"] else (" LOW" if meas.status == "low_margin" else ""))
                cards.append((hdr, render_coil_crop_card(img, bbox_norm, res["p0_norm"], res["p1_norm"], res["taps_norm"], status=meas.status, swapped=res["swapped"]), kind))
                ind_idx += 1

            if fix and changed:
                tp.write_text("\n".join(new_lines) + "\n")
                if ann_data is not None and ann_p.resolve() not in FROZEN_GOLDEN_ANNS:
                    ann_p.write_text(json.dumps(ann_data, indent=2, ensure_ascii=False))

    return records, cards


def run_orientation_audit(
    *,
    fix: bool = False,
    swap_threshold: float = 0.22,
    low_margin_threshold: float = 0.22,
    out_dir: Optional[Path] = None,
    max_mosaic_cards: int = 80,
) -> Dict[str, Any]:
    out = out_dir or (REPO / "training/coil_audit")
    out.mkdir(parents=True, exist_ok=True)

    all_records: List[Dict[str, Any]] = []
    all_cards: List[Tuple[str, np.ndarray, str]] = []

    for fn in (
        lambda: _audit_tiles1000(fix, swap_threshold, low_margin_threshold),
        lambda: _audit_distilled_dataset("new_brand_tiles", ["labels/train", "labels/val"], fix, swap_threshold, low_margin_threshold),
        lambda: _audit_distilled_dataset("multi_brand_tiles", ["labels_distilled"], fix, swap_threshold, low_margin_threshold),
        lambda: _audit_distilled_dataset("yamaha_tiles", ["labels_distilled"], fix, swap_threshold, low_margin_threshold),
    ):
        recs, cds = fn()
        all_records.extend(recs)
        all_cards.extend(cds)

    # Summarize
    by_ds = Counter(r["dataset"] for r in all_records)
    by_rot = Counter(r["rotation"] for r in all_records)
    by_pins = Counter(r["n_pins"] for r in all_records)
    by_status = Counter(r["status"] for r in all_records)
    swapped_n = sum(1 for r in all_records if r["swapped"])
    low_n = sum(1 for r in all_records if r["status"] == "low_margin")

    # Prioritize mosaic: ALL low_margin (up to 40) + swapped (up to 24) + stratified OK across rotations & 3P/4P
    low_cards = [c for c in all_cards if c[2] == "low_margin"]
    swap_cards = [c for c in all_cards if c[2] == "swapped"]
    ok_cards = [c for c in all_cards if c[2] == "ok"]

    # Pick diverse OK cards (tapped first, then spread evenly across all OKs)
    ok_tapped = [c for c in ok_cards if (" 3P " in c[0] or " 4P " in c[0])]
    ok_2p = [c for c in ok_cards if " 2P " in c[0]]
    chosen: List[Tuple[str, np.ndarray, str]] = []
    chosen.extend(low_cards[:32])
    chosen.extend(swap_cards[:20])
    chosen.extend(ok_tapped[:16])
    rem = max(0, max_mosaic_cards - len(chosen))
    if rem > 0 and ok_2p:
        step = max(1, len(ok_2p) // rem)
        chosen.extend(ok_2p[::step][:rem])

    mosaic_path = out / "orientation_audit_mosaic.png"
    render_orientation_mosaic(chosen, mosaic_path, cell=230, cols=8)
    if low_cards:
        render_orientation_mosaic(low_cards[:64], out / "low_margin_mosaic.png", cell=230, cols=8)
    if swap_cards:
        render_orientation_mosaic(swap_cards[:80], out / "swapped_mosaic.png", cell=230, cols=8)

    summary = {
        "mode": "fix" if fix else "check",
        "total_windings": len(all_records),
        "swapped_count": swapped_n,
        "low_margin_count": low_n,
        "ok_count": by_status.get("ok", 0),
        "by_dataset": dict(by_ds),
        "by_rotation": dict(sorted(by_rot.items())),
        "by_pin_count": {str(k): v for k, v in sorted(by_pins.items())},
        "by_status_before_fix": dict(by_status),
        "mosaic_path": str(mosaic_path.relative_to(REPO)) if mosaic_path.is_relative_to(REPO) else str(mosaic_path),
        "low_margin_examples": [
            {k: r[k] for k in ("dataset", "tile_id", "comp_id", "refdes", "rotation", "n_pins", "score", "reason", "is_partial")}
            for r in all_records
            if r["status"] == "low_margin"
        ],
    }
    (out / "orientation_audit_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Automated pixel bulge-side orientation verifier for real coil windings.")
    ap.add_argument("--fix", action="store_true", help="Auto-swap contradicted (p0, p1) + (tap1, tap2) in-place.")
    ap.add_argument("--check", action="store_true", help="Read-only audit (default if --fix not passed).")
    ap.add_argument("--swap-threshold", type=float, default=0.22)
    ap.add_argument("--low-margin-threshold", type=float, default=0.22)
    ap.add_argument("--max-cards", type=int, default=80)
    args = ap.parse_args()

    summary = run_orientation_audit(
        fix=bool(args.fix),
        swap_threshold=args.swap_threshold,
        low_margin_threshold=args.low_margin_threshold,
        max_mosaic_cards=args.max_cards,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "low_margin_examples"}, indent=2))
    print(f"Low-margin examples: {len(summary['low_margin_examples'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
