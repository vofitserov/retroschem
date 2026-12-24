"""Individual multi-style vintage schematic component symbol renderers & pin coordinate
generators (`res`, `cap`, `polcap`, `ind`, `transformer`, `antenna`, `diode`, `zener`,
`npn`/`pnp`, `njf`/`pjf`, `nmos`/`pmos`, `opamp`, `ic`, `crystal`, `voltage`, `gnd`).
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training.datagen.synth.synth_augment import (
    _draw_local_halftone_band,
    draw_text_pil_or_cv,
)
from training.datagen.synth.synth_primitives import (
    Annotation,
    LocalDraw,
    PlacedSymbol,
    WireSeg,
    _make_ic_pin_annotation,
    resolve_synth_hook,
)


# ---------------------------------------------------------------------------
# 18 Multi-Style Symbol Renderers (all draw via LocalDraw, exact pins & bbox!)
# ---------------------------------------------------------------------------

def render_res(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    variant: Optional[str] = None,
) -> PlacedSymbol:
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    if variant is None:
        if style == "pioneer":
            variant = rng.choices(["pioneer_zig", "us_zig", "pot"], weights=[0.74, 0.12, 0.14])[0]
        elif style == "classic_gif":
            variant = rng.choices(["iec_rect", "us_zig", "pot"], weights=[0.52, 0.38, 0.10])[0]
        else:
            variant = rng.choices(["pioneer_zig", "us_zig", "iec_rect", "pot"], weights=[0.42, 0.22, 0.20, 0.16])[0]

    extra_pins = []
    if variant == "iec_rect":
        L = rng.uniform(36, 56)
        H = rng.uniform(13, 19)
        hl = L * 0.5
        hh = H * 0.5
        bg_fill = (255, 255, 255)
        ld.rect(-hl, -hh, hl, hh, thickness=stroke, fill=bg_fill)
        # Lead stubs inside bbox edge
        stub = 4.0
        ld.line(-hl - stub, 0, -hl, 0, thickness=stroke)
        ld.line(hl, 0, hl + stub, 0, thickness=stroke)
        # Optional internal value text like te_BlockingOscillator.gif
        if orient == "H" and L >= 42 and rng.random() < 0.25:
            val_txt = rng.choice(["2k7", "10k", "4k7", "1k", "47k", "100k"])
            draw_text_pil_or_cv(img, val_txt, int(cx), int(cy), size=max(10, int(H - 3)), bold=False, ink=ink, rng=rng, center=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - 3, hl + stub + 2, hh + 3)
        p0, p1 = ld.pt(-hl - stub, 0), ld.pt(hl + stub, 0)
        d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
        return PlacedSymbol("res", bx1, by1, bx2, by2, [p0, p1], [d0, d1], orient=orient)

    # Zigzag (Pioneer steep 6-peak, US zigzag, or Potentiometer)
    if variant == "pioneer_zig":
        n_peaks = rng.choice([5, 6, 6, 6, 7])
        L = rng.uniform(44, 66)
        amp = rng.uniform(8.0, 12.5)
        t = max(2, stroke + rng.choice([0, 1]))
    elif variant == "pot":
        n_peaks = rng.choice([6, 7])
        L = rng.uniform(54, 78)
        amp = rng.uniform(8.5, 13.0)
        t = max(2, stroke + rng.choice([0, 1]))
    else:
        n_peaks = rng.choice([4, 5, 6])
        L = rng.uniform(36, 56)
        amp = rng.uniform(7.5, 11.5)
        t = max(2, stroke)

    hl = L * 0.5
    stub = 4.0
    pts = [(-hl - stub, 0.0), (-hl, 0.0)]
    step = L / (n_peaks * 2.0)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    for i in range(n_peaks):
        px = -hl + step * (2 * i + 1)
        pts.append((px, sign * amp))
        sign = -sign
    pts.append((hl, 0.0))
    pts.append((hl + stub, 0.0))
    ld.polyline(pts, thickness=t)

    by_lo = -amp - 4
    by_hi = amp + 4
    if variant == "pot":
        # Wiper arrow from one side pointing to center of zigzag (like VR1a/VR2a in tile_10)
        side = rng.choice([-1.0, 1.0])
        wy_tip = side * (amp + 2.0)
        wy_out = side * (amp + rng.uniform(16.0, 24.0))
        ld.line(0.0, wy_out, 0.0, wy_tip, thickness=max(2, stroke))
        ld.arrow_head(0.0, wy_tip, 0.0, wy_out, length=9.0, width=7.0)
        if side < 0:
            by_lo = wy_out - 2
        else:
            by_hi = wy_out + 2
        extra_pins.append((*ld.pt(0.0, wy_out), ld.vec(0.0, side)))

    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, by_lo, hl + stub + 2, by_hi)
    p0, p1 = ld.pt(-hl - stub, 0.0), ld.pt(hl + stub, 0.0)
    d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
    lhint = "pot" if variant == "pot" else ""
    return PlacedSymbol("res", bx1, by1, bx2, by2, [p0, p1], [d0, d1], extra_pins=extra_pins, label_hint=lhint, orient=orient)


def render_cap(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    variant: Optional[str] = None,
) -> PlacedSymbol:
    rot = 0 if orient == "H" else 90
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    if variant is None:
        if style == "pioneer":
            variant = rng.choices(["thick", "thin", "var_arrow", "var_tbar"], weights=[0.66, 0.14, 0.10, 0.10])[0]
        elif style == "classic_gif":
            variant = rng.choices(["thick", "thin", "var_arrow"], weights=[0.42, 0.50, 0.08])[0]
        else:
            variant = rng.choices(["thick", "thin", "var_arrow", "var_tbar"], weights=[0.45, 0.25, 0.15, 0.15])[0]

    plate_h = rng.uniform(22, 36)
    hh = plate_h * 0.5
    gap = rng.uniform(7.5, 13.5)
    hg = gap * 0.5
    if variant in ("thick", "var_arrow", "var_tbar"):
        bar_w = rng.uniform(4.5, 8.5)
    else:
        bar_w = rng.uniform(2.0, 3.8)

    # Left & right plates
    ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
    ld.rect(hg, -hh, hg + bar_w, hh, thickness=0, fill=ink)
    stub = 4.5
    ld.line(-hg - bar_w - stub, 0, -hg - bar_w, 0, thickness=stroke)
    ld.line(hg + bar_w, 0, hg + bar_w + stub, 0, thickness=stroke)

    extra_x = 0.0
    extra_y = 0.0
    if variant in ("var_arrow", "var_tbar"):
        # Diagonal tuning shaft across capacitor plates (matches VC1 / TC1 in tile_02!)
        s = rng.choice([-1.0, 1.0])
        ax1, ay1 = -hg - bar_w - 8.0, s * (hh + 8.0)
        ax2, ay2 = hg + bar_w + 10.0, -s * (hh + 10.0)
        ld.line(ax1, ay1, ax2, ay2, thickness=max(2, stroke))
        if variant == "var_arrow":
            ld.arrow_head(ax2, ay2, ax1, ay1, length=10.0, width=7.5)
        else:
            # Flat perpendicular T-bar tip (TC1 trimmer cap style)
            dx, dy = ax2 - ax1, ay2 - ay1
            d = math.hypot(dx, dy) or 1.0
            px, py = -dy / d * 6.5, dx / d * 6.5
            ld.line(ax2 - px, ay2 - py, ax2 + px, ay2 + py, thickness=max(2, stroke))
        extra_x = 10.0
        extra_y = 10.0

    bx1, by1, bx2, by2 = ld.box_from_local(
        -hg - bar_w - stub - 2 - extra_x * 0.4,
        -hh - 4 - extra_y,
        hg + bar_w + stub + 2 + extra_x * 0.4,
        hh + 4 + extra_y,
    )
    p0, p1 = ld.pt(-hg - bar_w - stub, 0.0), ld.pt(hg + bar_w + stub, 0.0)
    d0, d1 = ld.vec(-1, 0), ld.vec(1, 0)
    lhint = "varcap" if variant in ("var_arrow", "var_tbar") else ""
    return PlacedSymbol("cap", bx1, by1, bx2, by2, [p0, p1], [d0, d1], label_hint=lhint, orient=orient)


def render_polcap(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    # Polarity can face either way along the axis! kp0 = pos, kp1 = neg.
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    if style == "pioneer":
        variant = rng.choices(
            ["pioneer_compact", "pioneer_hatch", "hollow_solid", "curved"],
            weights=[0.52, 0.30, 0.10, 0.08],
        )[0]
    elif style == "classic_gif":
        variant = rng.choices(
            ["curved", "hollow_solid", "pioneer_compact", "pioneer_hatch"],
            weights=[0.46, 0.32, 0.12, 0.10],
        )[0]
    else:
        variant = rng.choices(
            ["pioneer_compact", "pioneer_hatch", "hollow_solid", "curved"],
            weights=[0.44, 0.24, 0.16, 0.16],
        )[0]

    stub = 5.0

    # Positive plate on -x side, negative plate on +x side in local coords
    if variant == "pioneer_compact":
        # Authentic compact Pioneer electrolytic (C4, C11, C17, C19, C23, C48, C63!):
        # Tight 3-5.5px gap, bold 7-10px hatched box (+ side), thick 5-7px solid black bar (- side), tucked '+'
        plate_h = rng.uniform(22, 32)
        hh = plate_h * 0.5
        gap = rng.uniform(3.0, 5.5)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.8)
        neg_w = rng.uniform(4.8, 7.2)
        t_box = max(2, stroke)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=t_box, fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 3])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1.0, ty - 3.5, -hg - 1.0, ty + 3.5, thickness=max(2, stroke))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - pos_w - rng.uniform(5.0, 8.0), plus_side * (hh * rng.uniform(0.60, 0.85)), arm=rng.uniform(4.0, 5.5), thickness=max(2, stroke))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    elif variant == "pioneer_hatch":
        # Slightly wider Pioneer hatched electrolytic
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(6.0, 10.5)
        hg = gap * 0.5
        pos_w = rng.uniform(6.5, 9.5)
        neg_w = rng.uniform(5.0, 7.5)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        n_stripes = rng.choice([2, 3, 4])
        for k in range(n_stripes):
            ty = -hh + (k + 0.5) * (plate_h / n_stripes)
            ld.line(-hg - pos_w + 1, ty - 3.5, -hg - 1, ty + 3.5, thickness=max(2, stroke - 1))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - pos_w - 6.0, plus_side * (hh * 0.72), arm=4.5, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    elif variant == "hollow_solid":
        # TE PhaseShiftOsc style: hollow white rectangle (+ side) + solid black bar (- side)
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(6.5, 11.5)
        hg = gap * 0.5
        pos_w = rng.uniform(5.5, 8.5)
        neg_w = rng.uniform(5.0, 8.0)
        ld.rect(-hg - pos_w, -hh, -hg, hh, thickness=max(2, stroke), fill=(255, 255, 255))
        ld.rect(hg, -hh, hg + neg_w, hh, thickness=0, fill=ink)
        ld.line(-hg - pos_w - stub, 0, -hg - pos_w, 0, thickness=stroke)
        ld.line(hg + neg_w, 0, hg + neg_w + stub, 0, thickness=stroke)
        if rng.random() < 0.75:
            plus_side = rng.choice([-1.0, 1.0])
            ld.plus_sign(-hg - pos_w - 6.0, plus_side * (hh * 0.72), arm=4.0, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - pos_w - stub - 3, hg + neg_w + stub + 3
        p_pos = ld.pt(-hg - pos_w - stub, 0.0)
        p_neg = ld.pt(hg + neg_w + stub, 0.0)
    else:
        # Classic curved-plate electrolytic
        plate_h = rng.uniform(24, 36)
        hh = plate_h * 0.5
        gap = rng.uniform(7.0, 11.5)
        hg = gap * 0.5
        bar_w = rng.uniform(2.5, 5.0)
        ld.rect(-hg - bar_w, -hh, -hg, hh, thickness=0, fill=ink)
        arc_pts = []
        for k in range(13):
            u = -1.0 + 2.0 * k / 12.0
            ay = u * hh
            ax = hg + 5.5 * (u * u)
            arc_pts.append((ax, ay))
        ld.polyline(arc_pts, thickness=max(2, stroke + 1))
        ld.line(-hg - bar_w - stub, 0, -hg - bar_w, 0, thickness=stroke)
        ld.line(hg, 0, hg + 5.5 + stub, 0, thickness=stroke)
        plus_side = rng.choice([-1.0, 1.0])
        ld.plus_sign(-hg - bar_w - 6.0, plus_side * (hh * 0.7), arm=4.5, thickness=max(2, stroke - 1))
        lx_min, lx_max = -hg - bar_w - stub - 3, hg + 5.5 + stub + 3
        p_pos = ld.pt(-hg - bar_w - stub, 0.0)
        p_neg = ld.pt(hg + 5.5 + stub, 0.0)

    bx1, by1, bx2, by2 = ld.box_from_local(lx_min, -hh - 6, lx_max, hh + 6)
    d_pos, d_neg = ld.vec(-1, 0), ld.vec(1, 0)
    return PlacedSymbol("polcap", bx1, by1, bx2, by2, [p_pos, p_neg], [d_pos, d_neg], orient=orient)


def _draw_coil_winding_r0(
    ld: LocalDraw,
    x_spine: float,
    y0: float,
    y1: float,
    n_loops: int,
    amp: float,
    coil_style: str,
    stroke: int,
) -> None:
    """Draw a single coil winding in canonical `R0` local coordinates:
    spine at `lx = x_spine`, `ly` running from `y0` (top / p0 end) to `y1` (bottom / p1 end),
    and all loops bulging strictly RIGHT (`+lx` from `x_spine` to `x_spine + amp`).
    """
    span = y1 - y0
    n_loops = max(1, int(n_loops))
    step = span / float(n_loops)

    if coil_style == "cursive":
        # Authentic Pioneer prolate-cycloid open-loop coil (crossing eyelets at spine)
        pts: List[Tuple[float, float]] = [(x_spine, y0)]
        samples_per_loop = 28
        total = n_loops * samples_per_loop
        retro = step * 0.26
        for i in range(total + 1):
            t = i / float(samples_per_loop)
            theta = 2.0 * math.pi * t
            edge_taper = min(1.0, t / 0.18, (n_loops - t) / 0.18) if n_loops >= 2 else 1.0
            py = y0 + t * step - retro * edge_taper * math.sin(theta)
            px = x_spine + amp * 0.5 * (1.0 - math.cos(theta))
            pts.append((px, py))
        pts.append((x_spine, y1))
        ld.polyline(pts, thickness=stroke)
        return

    if coil_style == "tight_scalloped":
        # Full, tightly pinched scalloped loops (Japanese/European IF & audio chokes)
        pts = []
        samples = 16
        for k in range(n_loops):
            yc = y0 + (k + 0.5) * step
            for j in range(samples + 1):
                u = -1.0 + 2.0 * j / float(samples)  # -1 -> +1
                theta = 0.5 * math.pi * u
                c = max(0.0, math.cos(theta))
                px = x_spine + amp * (c ** 0.72)
                py = yc + (step * 0.5) * (u + 0.14 * math.sin(math.pi * u))
                pts.append((px, py))
        ld.polyline(pts, thickness=stroke)
        return

    if coil_style == "elongated_if":
        # Slender elongated IF/RF transformer loops (high amp/step ratio, crisp loops)
        pts = [(x_spine, y0)]
        samples = 22
        for k in range(n_loops):
            yc = y0 + (k + 0.5) * step
            for j in range(samples + 1):
                u = -1.0 + 2.0 * j / float(samples)
                theta = 0.5 * math.pi * u
                c = max(0.0, math.cos(theta))
                px = x_spine + amp * (c ** 0.85)
                py = yc + (step * 0.5) * (u + 0.08 * math.sin(math.pi * u))
                pts.append((px, py))
        pts.append((x_spine, y1))
        ld.polyline(pts, thickness=stroke)
        return

    # Default `"semicircular"`: classic semicircular / elliptical vintage humps
    pts = []
    samples = 14
    for k in range(n_loops):
        yc = y0 + (k + 0.5) * step
        ry = step * 0.5
        for j in range(samples + 1):
            ang = -0.5 * math.pi + math.pi * (j / float(samples))  # -pi/2 -> +pi/2
            px = x_spine + amp * math.cos(ang)
            py = yc + ry * math.sin(ang)
            pts.append((px, py))
    ld.polyline(pts, thickness=stroke)


def _draw_dashed_local_line(
    ld: LocalDraw,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    thickness: int,
    dash_len: float = 10.0,
    gap_len: float = 6.5,
    *,
    outline_mask: Optional[np.ndarray] = None,
) -> None:
    dist = math.hypot(x1 - x0, y1 - y0)
    if dist < 2.0:
        return
    ux, uy = (x1 - x0) / dist, (y1 - y0) / dist
    t_int = max(1, int(round(thickness)))
    pos = 0.0
    while pos < dist:
        e = min(dist, pos + dash_len)
        ld.line(x0 + ux * pos, y0 + uy * pos, x0 + ux * e, y0 + uy * e, thickness=t_int)
        if outline_mask is not None:
            cv2.line(
                outline_mask,
                ld.ipt(x0 + ux * pos, y0 + uy * pos),
                ld.ipt(x0 + ux * e, y0 + uy * e),
                255,
                t_int,
                cv2.LINE_8,
            )
        pos = e + gap_len


def _choose_tap_cusps(
    n_loops: int,
    n_taps: int,
    rng: random.Random,
    *,
    prefer_center: bool = True,
) -> List[int]:
    """Select sorted internal cusp indices `1 <= k <= n_loops - 1` for 1 or 2 taps."""
    if n_taps <= 0 or n_loops < 2:
        return []
    if n_taps == 1:
        if n_loops == 2:
            return [1]
        center_cands = [n_loops // 2] if (n_loops % 2 == 0) else [n_loops // 2, n_loops // 2 + 1]
        off_cands = [k for k in range(1, n_loops) if k not in center_cands]
        if prefer_center and rng.random() < 0.56:
            return [rng.choice(center_cands)]
        if off_cands:
            return [rng.choice(off_cands)]
        return [rng.choice(center_cands)]

    # 2 taps (4-pin winding): pick two well-separated cusps k1 < k2
    if n_loops == 3:
        return [1, 2]
    pairs: List[Tuple[int, int]] = []
    min_gap = 2 if n_loops >= 4 else 1
    for k1 in range(1, n_loops - 1):
        for k2 in range(k1 + min_gap, n_loops):
            pairs.append((k1, k2))
    if not pairs:
        pairs = [(1, max(2, n_loops - 1))]
    k1, k2 = rng.choice(pairs)
    return [k1, k2]


def _render_winding_taps_on_ld(
    ld: LocalDraw,
    x_spine: float,
    y0: float,
    L: float,
    n_loops: int,
    amp: float,
    coil_style: str,
    lead_style: str,
    n_taps: int,
    tap_sides: Sequence[float],
    p0_l: Tuple[float, float],
    side_stub: float,
    coil_t: int,
    lx_min: float,
    lx_max: float,
    rng: random.Random,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]], bool, float, float]:
    """Draw 1 or 2 middle taps on an R0 winding and return pins, dirs, bulge flag & updated x-bounds."""
    pins_extra: List[Tuple[float, float]] = []
    dirs_extra: List[Tuple[float, float]] = []
    has_bulge_tap = False
    cusps = resolve_synth_hook("_choose_tap_cusps", _choose_tap_cusps)(n_loops, n_taps, rng)
    step = L / float(n_loops)
    tap_records: List[Tuple[float, float, float, float]] = []
    for ti, k_cusp in enumerate(cusps):
        y_tap = y0 + k_cusp * step
        t_side = float(tap_sides[ti]) if ti < len(tap_sides) else -1.0
        if t_side >= 0.0:
            has_bulge_tap = True
            tap_ext = rng.uniform(7.0, 12.0)
            tap_records.append((y_tap, +1.0, x_spine + amp + tap_ext, +1.0))
        else:
            tap_len = side_stub if lead_style == "side_exit" else rng.uniform(9.0, 14.5)
            tap_records.append((y_tap, -1.0, x_spine - tap_len, -1.0))

    if len(tap_records) == 2:
        d1_sq = (tap_records[0][2] - p0_l[0]) ** 2 + (tap_records[0][0] - p0_l[1]) ** 2
        d2_sq = (tap_records[1][2] - p0_l[0]) ** 2 + (tap_records[1][0] - p0_l[1]) ** 2
        if d1_sq >= d2_sq - 9.0:
            tap_len = side_stub if lead_style == "side_exit" else rng.uniform(9.0, 14.0)
            tap_records[0] = (tap_records[0][0], -1.0, x_spine - tap_len, -1.0)
            has_bulge_tap = any(tr[1] > 0.0 for tr in tap_records)

    dot_r = max(2.0, min(3.4, coil_t * 1.05))
    for y_tap, t_side, tap_x, dx_out in tap_records:
        if t_side < 0.0:
            ld.line(tap_x, y_tap, x_spine, y_tap, thickness=coil_t)
            if rng.random() < 0.78:
                ld.circle(x_spine, y_tap, dot_r, thickness=-1)
            lx_min = min(lx_min, tap_x - 2.0)
        else:
            ld.line(x_spine, y_tap, tap_x, y_tap, thickness=coil_t)
            if rng.random() < 0.80:
                attach_x = x_spine + (0.0 if coil_style != "cursive" else amp * 0.12)
                ld.circle(attach_x, y_tap, dot_r, thickness=-1)
            lx_max = max(lx_max, tap_x + 2.0)
        pins_extra.append((tap_x, y_tap))
        dirs_extra.append((dx_out, 0.0))
    return pins_extra, dirs_extra, has_bulge_tap, lx_min, lx_max


def _render_winding_core_on_ld(
    ld: LocalDraw,
    x_spine: float,
    y0: float,
    y1: float,
    L: float,
    amp: float,
    core_kind: str,
    coil_t: int,
    lx_max: float,
    ly_min: float,
    ly_max: float,
    rng: random.Random,
) -> Tuple[float, float, float]:
    """Draw standalone magnetic core bar(s) or tuning arrow on the bulge side of an R0 winding."""
    gap1 = rng.uniform(3.0, 5.5)
    gap2 = rng.uniform(3.0, 5.0)
    bar_t = max(2, coil_t)
    cx1 = x_spine + amp + gap1
    if core_kind == "double_bar":
        cx2 = cx1 + gap2
        ld.line(cx1, y0 + 1.0, cx1, y1 - 1.0, thickness=bar_t)
        ld.line(cx2, y0 + 1.0, cx2, y1 - 1.0, thickness=bar_t)
        lx_max = max(lx_max, cx2 + 3.0)
    elif core_kind == "single_bar":
        ld.line(cx1, y0 + 1.5, cx1, y1 - 1.5, thickness=bar_t)
        lx_max = max(lx_max, cx1 + 3.0)
    elif core_kind == "dashed":
        _draw_dashed_local_line(ld, cx1, y0, cx1, y1, bar_t, dash_len=max(6.0, L / 7.0), gap_len=max(4.0, L / 11.0))
        lx_max = max(lx_max, cx1 + 3.0)
    elif core_kind == "tuning_arrow":
        ext = rng.uniform(8.0, 14.0)
        if rng.random() < 0.5:
            ld.line(cx1, y1 + 2.0, cx1, y0 - ext, thickness=bar_t)
            ld.arrow_head(cx1, y0 - ext - 2.0, cx1, y1, length=9.5, width=6.5)
            ly_min = min(ly_min, y0 - ext - 3.0)
        else:
            ld.line(cx1, y0 - 2.0, cx1, y1 + ext, thickness=bar_t)
            ld.arrow_head(cx1, y1 + ext + 2.0, cx1, y0, length=9.5, width=6.5)
            ly_max = max(ly_max, y1 + ext + 3.0)
        lx_max = max(lx_max, cx1 + 4.0)
    return lx_max, ly_min, ly_max


def _render_single_winding_on_ld(
    ld: LocalDraw,
    x_spine: float,
    y_center: float,
    L: float,
    n_loops: int,
    amp: float,
    coil_style: str,
    lead_style: str,
    n_taps: int,
    tap_sides: Sequence[float],
    stroke: int,
    rng: random.Random,
    *,
    stub: float = 5.0,
    side_stub: float = 8.0,
    core_kind: str = "none",
    label_hint: str = "",
) -> PlacedSymbol:
    """Render one canonical `R0` winding on an existing `LocalDraw` transform and return
    a `PlacedSymbol("ind", ...)` with exact ordered keypoints `(p0, p1[, tap1[, tap2]])`
    satisfying the screen-space right-hand rule `b = (d_y, -d_x)` for ALL 4 rotations.
    """
    hl = 0.5 * L
    y0, y1 = y_center - hl, y_center + hl
    coil_t = max(1, int(round(stroke)))

    _draw_coil_winding_r0(ld, x_spine, y0, y1, n_loops, amp, coil_style, coil_t)

    if lead_style == "side_exit":
        p0_l, p1_l = (x_spine - side_stub, y0), (x_spine - side_stub, y1)
        ld.line(p0_l[0], p0_l[1], x_spine, y0, thickness=coil_t)
        ld.line(p1_l[0], p1_l[1], x_spine, y1, thickness=coil_t)
        d0_l, d1_l = (-1.0, 0.0), (-1.0, 0.0)
        lx_min, ly_min, ly_max = x_spine - side_stub - 2.0, y0 - 3.5, y1 + 3.5
    else:
        p0_l, p1_l = (x_spine, y0 - stub), (x_spine, y1 + stub)
        ld.line(p0_l[0], p0_l[1], x_spine, y0, thickness=coil_t)
        ld.line(x_spine, y1, p1_l[0], p1_l[1], thickness=coil_t)
        d0_l, d1_l = (0.0, -1.0), (0.0, 1.0)
        lx_min, ly_min, ly_max = x_spine - 3.5, y0 - stub - 2.0, y1 + stub + 2.0

    lx_max = x_spine + amp + 3.5
    pins_local: List[Tuple[float, float]] = [p0_l, p1_l]
    dirs_local: List[Tuple[float, float]] = [d0_l, d1_l]
    has_bulge_tap = False

    if n_taps > 0:
        t_pins, t_dirs, has_bulge_tap, lx_min, lx_max = _render_winding_taps_on_ld(
            ld, x_spine, y0, L, n_loops, amp, coil_style, lead_style, n_taps, tap_sides,
            p0_l, side_stub, coil_t, lx_min, lx_max, rng,
        )
        pins_local.extend(t_pins)
        dirs_local.extend(t_dirs)

    if core_kind != "none" and not has_bulge_tap:
        lx_max, ly_min, ly_max = _render_winding_core_on_ld(
            ld, x_spine, y0, y1, L, amp, core_kind, coil_t, lx_max, ly_min, ly_max, rng,
        )

    bx1, by1, bx2, by2 = ld.box_from_local(lx_min, ly_min, lx_max, ly_max)
    pins_world = [ld.pt(px, py) for px, py in pins_local]
    dirs_world = [ld.vec(dx, dy) for dx, dy in dirs_local]
    for px, py in pins_world:
        bx1, by1 = min(bx1, px - 1.5), min(by1, py - 1.5)
        bx2, by2 = max(bx2, px + 1.5), max(by2, py + 1.5)

    return PlacedSymbol(
        "ind", bx1, by1, bx2, by2, pins_world, dirs_world,
        label_hint=label_hint, orient="V" if ld.rot_deg in (0, 180) else "H",
    )


def _sample_ind_geometry(
    style: str,
    stroke: int,
    coil_style: Optional[str],
    n_taps: Optional[int],
    n_loops: Optional[int],
    max_span: Optional[float],
    rng: random.Random,
) -> Tuple[str, int, int, float, float, int, bool]:
    """Sample style, tap count, loop count, span `L`, bulge `amp`, and stroke for `render_ind`."""
    if coil_style is None:
        if style == "pioneer":
            coil_style = rng.choices(["cursive", "semicircular", "tight_scalloped", "elongated_if"], weights=[0.46, 0.22, 0.16, 0.16])[0]
        elif style == "classic_gif":
            coil_style = rng.choices(["semicircular", "tight_scalloped", "cursive", "elongated_if"], weights=[0.50, 0.26, 0.14, 0.10])[0]
        else:
            coil_style = rng.choices(["semicircular", "tight_scalloped", "cursive", "elongated_if"], weights=[0.32, 0.24, 0.26, 0.18])[0]

    if n_taps is None:
        n_taps = rng.choices([0, 1, 2], weights=[0.58, 0.27, 0.15])[0]
    n_taps = max(0, min(2, int(n_taps)))

    if n_loops is None:
        if coil_style == "elongated_if":
            pool_loops = [5, 6, 7]
        elif n_taps == 2:
            pool_loops = [4, 5, 6, 7]
        else:
            pool_loops = [3, 4, 5, 6, 7]
        n_loops = rng.choice(pool_loops)
    n_loops = max(3, min(7, int(n_loops)))

    is_thin_gif_choke = (style == "classic_gif" and coil_style == "semicircular" and n_taps == 0 and rng.random() < 0.65)
    if is_thin_gif_choke:
        pitch = rng.uniform(9.5, 13.5)
        L, amp, coil_t = max(34.0, min(72.0, n_loops * pitch)), rng.uniform(7.5, 12.5), rng.choice([1, 2, 2])
    elif coil_style == "elongated_if":
        pitch = rng.uniform(11.5, 15.0)
        L, amp, coil_t = max(56.0, min(104.0, n_loops * pitch)), rng.uniform(15.5, 22.0), max(2, stroke)
    elif coil_style == "tight_scalloped":
        pitch = rng.uniform(11.5, 15.5)
        L, amp, coil_t = max(40.0, min(92.0, n_loops * pitch)), rng.uniform(12.0, 18.5), max(2, stroke)
    elif coil_style == "cursive":
        pitch = rng.uniform(13.0, 17.5)
        L, amp, coil_t = max(44.0, min(106.0, n_loops * pitch)), rng.uniform(14.5, 22.0), max(2, stroke)
    else:
        pitch = rng.uniform(12.0, 17.0)
        L, amp, coil_t = max(40.0, min(98.0, n_loops * pitch)), rng.uniform(11.5, 18.0), max(2, stroke)

    if max_span is not None and L > max_span:
        scale_f = max(0.55, float(max_span) / max(1.0, L))
        L = max(34.0, float(max_span))
        amp = max(8.5, amp * min(1.0, scale_f + 0.18))
    return coil_style, n_taps, n_loops, L, amp, coil_t, is_thin_gif_choke


def render_ind(
    img,
    cx,
    cy,
    orient,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
    n_taps: Optional[int] = None,
    coil_style: Optional[str] = None,
    n_loops: Optional[int] = None,
    lead_style: Optional[str] = None,
    tap_sides: Optional[Sequence[float]] = None,
    allow_core: bool = True,
    core_kind: Optional[str] = None,
    max_span: Optional[float] = None,
    label_hint: str = "",
) -> PlacedSymbol:
    """Render an independent standalone 2-pin, 3-pin, or 4-pin coil in any of the 4
    canonical right-hand-rule rotations (`R0=0`, `R90=90`, `R180=180`, `R270=270`).
    """
    if rot_deg is None:
        rot = rng.choice([0, 180]) if orient == "V" else rng.choice([90, 270])
    else:
        rot = int(rot_deg) % 360
        if rot not in (0, 90, 180, 270):
            rot = (round(rot / 90.0) * 90) % 360

    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    coil_style, n_taps, n_loops, L, amp, coil_t, is_thin_gif_choke = _sample_ind_geometry(
        style, stroke, coil_style, n_taps, n_loops, max_span, rng,
    )
    if lead_style is None:
        lead_style = "axial"

    chosen_tap_sides: List[float] = []
    if n_taps > 0:
        if tap_sides is not None:
            chosen_tap_sides = [float(s) for s in tap_sides]
        elif n_taps == 1:
            chosen_tap_sides = [rng.choices([-1.0, +1.0], weights=[0.55, 0.45])[0]]
        else:
            mode = rng.choices(["both_spine", "both_bulge", "mixed"], weights=[0.46, 0.34, 0.20])[0]
            if mode == "both_spine":
                chosen_tap_sides = [-1.0, -1.0]
            elif mode == "both_bulge":
                chosen_tap_sides = [+1.0, +1.0]
            else:
                chosen_tap_sides = [-1.0, +1.0] if rng.random() < 0.70 else [+1.0, -1.0]

    has_bulge_tap = any(s > 0.0 for s in chosen_tap_sides)
    resolved_core = "none"
    if core_kind is not None:
        resolved_core = "none" if has_bulge_tap else str(core_kind)
    elif allow_core and not has_bulge_tap:
        core_prob = 0.80 if is_thin_gif_choke else (0.45 if style in ("classic_gif", "yamaha") else 0.36)
        if rng.random() < core_prob:
            resolved_core = rng.choices(
                ["double_bar", "single_bar", "dashed", "tuning_arrow"],
                weights=[0.42, 0.16, 0.24, 0.18],
            )[0]

    return _render_single_winding_on_ld(
        ld, x_spine=0.0, y_center=0.0, L=L, n_loops=n_loops, amp=amp,
        coil_style=coil_style, lead_style=lead_style, n_taps=n_taps, tap_sides=chosen_tap_sides,
        stroke=coil_t, rng=rng, stub=4.5, side_stub=rng.uniform(7.0, 11.0),
        core_kind=resolved_core, label_hint=label_hint,
    )


def _plan_transformer_windings(
    n_windings: int,
    c_style: str,
    half_gap: float,
    amp: float,
    triple_parallel_mode: Optional[bool],
    force_tap_counts: Optional[Sequence[int]],
    rng: random.Random,
) -> Tuple[List[Tuple[int, float, float, float, int, float, int]], float, float, List[float], bool]:
    """Plan coupled winding geometries, core bounds, and core-center x positions."""
    winding_specs: List[Tuple[int, float, float, float, int, float, int]] = []

    def _pick_taps(max_taps: int = 2) -> int:
        if max_taps == 0:
            return 0
        if max_taps == 1:
            return rng.choices([0, 1], weights=[0.66, 0.34])[0]
        return rng.choices([0, 1, 2], weights=[0.60, 0.27, 0.13])[0]

    triple_parallel = False
    if n_windings == 2:
        n1 = rng.choice([4, 5, 6, 7])
        asym = rng.random() < 0.38
        n2 = rng.choice([3, 4]) if asym else rng.choice([4, 5, 6, 7])
        pitch = rng.uniform(12.5, 16.5) if c_style != "elongated_if" else rng.uniform(11.5, 14.5)
        L1 = max(52.0, min(116.0, n1 * pitch))
        L2 = max(38.0, min(L1, n2 * pitch)) if asym else max(48.0, min(116.0, n2 * pitch))
        y2_off = rng.uniform(-(L1 - L2) * 0.42, (L1 - L2) * 0.42) if L1 > L2 + 6.0 else 0.0
        t1, t2 = _pick_taps(2 if n1 >= 4 else 1), _pick_taps(2 if n2 >= 4 else 1)
        winding_specs.append((-1, -(half_gap + amp), 0.0, L1, n1, amp, t1))
        winding_specs.append((+1, +(half_gap + amp), y2_off, L2, n2, amp, t2))
        core_y_lo, core_y_hi, x_core_centers = min(-0.5 * L1, y2_off - 0.5 * L2), max(+0.5 * L1, y2_off + 0.5 * L2), [0.0]
    else:
        triple_parallel = (rng.random() < 0.32) if triple_parallel_mode is None else bool(triple_parallel_mode)
        if not triple_parallel:
            n_pri, n_s1, n_s2 = rng.choice([5, 6, 7]), rng.choice([3, 4]), rng.choice([3, 4])
            pitch = rng.uniform(12.0, 15.0)
            L_s1, L_s2 = max(36.0, min(56.0, n_s1 * pitch)), max(36.0, min(56.0, n_s2 * pitch))
            stack_gap = rng.uniform(20.0, 28.0)
            L_pri = min(136.0, max((L_s1 + L_s2 + stack_gap) * rng.uniform(0.84, 1.02), n_pri * pitch))
            y_s1, y_s2 = -0.5 * (L_s2 + stack_gap), +0.5 * (L_s1 + stack_gap)
            t_pri, t_s1, t_s2 = _pick_taps(2 if n_pri >= 4 else 1), _pick_taps(1), _pick_taps(1)
            winding_specs.append((-1, -(half_gap + amp), 0.0, L_pri, n_pri, amp, t_pri))
            winding_specs.append((+1, +(half_gap + amp), y_s1, L_s1, n_s1, amp * 0.94, t_s1))
            winding_specs.append((+1, +(half_gap + amp), y_s2, L_s2, n_s2, amp * 0.94, t_s2))
            core_y_lo, core_y_hi, x_core_centers = min(-0.5 * L_pri, y_s1 - 0.5 * L_s1), max(+0.5 * L_pri, y_s2 + 0.5 * L_s2), [0.0]
        else:
            amp_p, gap_p = rng.uniform(12.0, 16.0), rng.uniform(18.0, 24.0)
            n_a, n_b, n_c = rng.choice([4, 5, 6]), rng.choice([4, 5]), rng.choice([3, 4, 5])
            pitch = rng.uniform(12.0, 15.5)
            L_a, L_b, L_c = max(48.0, min(94.0, n_a * pitch)), max(44.0, min(90.0, n_b * pitch)), max(42.0, min(90.0, n_c * pitch))
            x_core_l, x_core_r = -(0.5 * amp_p + 0.5 * gap_p), +(0.5 * amp_p + 0.5 * gap_p)
            t_a, t_b, t_c = _pick_taps(2 if n_a >= 4 else 1), 0, _pick_taps(2 if n_c >= 4 else 1)
            winding_specs.append((-1, x_core_l - 0.5 * gap_p - amp_p, 0.0, L_a, n_a, amp_p, t_a))
            winding_specs.append((+1, +0.5 * amp_p, 0.0, L_b, n_b, amp_p, t_b))
            winding_specs.append((+1, x_core_r + 0.5 * gap_p + amp_p, 0.0, L_c, n_c, amp_p, t_c))
            core_y_lo, core_y_hi = -0.5 * max(L_a, L_b, L_c), +0.5 * max(L_a, L_b, L_c)
            x_core_centers = [x_core_l, x_core_r]

    if force_tap_counts is not None:
        winding_specs = [
            (sp[0], sp[1], sp[2], sp[3], sp[4], sp[5], max(0, min(2, int(force_tap_counts[idx_w]) if idx_w < len(force_tap_counts) else sp[6])))
            for idx_w, sp in enumerate(winding_specs)
        ]
    return winding_specs, core_y_lo, core_y_hi, x_core_centers, triple_parallel


def _draw_transformer_cores(
    ld_asm: LocalDraw,
    x_core_centers: Sequence[float],
    core_style: str,
    core_y_lo: float,
    core_y_hi: float,
    half_gap: float,
    amp: float,
    stroke: int,
    rng: random.Random,
) -> Tuple[float, float]:
    """Draw transformer iron/ferrite/slug core geometry and return `(arrow_ext_top, arrow_ext_bot)`."""
    arrow_ext_top, arrow_ext_bot = 0.0, 0.0
    bar_t = max(2, stroke)
    for x_core in x_core_centers:
        if core_style == "iron_double":
            sep = rng.uniform(2.8, 4.2)
            ld_asm.line(x_core - sep, core_y_lo + 1.0, x_core - sep, core_y_hi - 1.0, thickness=bar_t)
            ld_asm.line(x_core + sep, core_y_lo + 1.0, x_core + sep, core_y_hi - 1.0, thickness=bar_t)
            if rng.random() < 0.45 and len(x_core_centers) == 1:
                dot_y = core_y_lo + 5.0
                ld_asm.circle(x_core - half_gap - amp - 3.5, dot_y, 2.3, thickness=-1)
                ld_asm.circle(x_core + half_gap + amp + 3.5, dot_y, 2.3, thickness=-1)
        elif core_style == "ferrite_dashed":
            n_bars = rng.choice([1, 2])
            offsets = [0.0] if n_bars == 1 else [-3.2, +3.2]
            dash_l = max(7.0, (core_y_hi - core_y_lo) / 8.5)
            gap_l = max(4.5, dash_l * 0.65)
            for off in offsets:
                _draw_dashed_local_line(ld_asm, x_core + off, core_y_lo, x_core + off, core_y_hi, bar_t, dash_len=dash_l, gap_len=gap_l)
        elif core_style == "tuning_slug":
            slug_variant = rng.choices(["pioneer_arrow", "double_arrow", "diag_slug"], weights=[0.46, 0.22, 0.32])[0]
            if slug_variant == "pioneer_arrow":
                ext = rng.uniform(12.0, 22.0)
                if rng.random() < 0.5:
                    ld_asm.line(x_core, core_y_hi + 4.0, x_core, core_y_lo - ext, thickness=bar_t)
                    ld_asm.arrow_head(x_core, core_y_lo - ext - 2.0, x_core, core_y_hi, length=10.5, width=7.0)
                    arrow_ext_top = max(arrow_ext_top, ext + 4.0)
                else:
                    ld_asm.line(x_core, core_y_lo - 4.0, x_core, core_y_hi + ext, thickness=bar_t)
                    ld_asm.arrow_head(x_core, core_y_hi + ext + 2.0, x_core, core_y_lo, length=10.5, width=7.0)
                    arrow_ext_bot = max(arrow_ext_bot, ext + 4.0)
            elif slug_variant == "double_arrow":
                ld_asm.line(x_core - 3.0, core_y_hi + 3.0, x_core - 3.0, core_y_lo - 10.0, thickness=bar_t)
                ld_asm.arrow_head(x_core - 3.0, core_y_lo - 12.0, x_core - 3.0, core_y_hi, length=8.5, width=5.5)
                ld_asm.line(x_core + 3.0, core_y_lo - 3.0, x_core + 3.0, core_y_hi + 10.0, thickness=bar_t)
                ld_asm.arrow_head(x_core + 3.0, core_y_hi + 12.0, x_core + 3.0, core_y_lo, length=8.5, width=5.5)
                arrow_ext_top, arrow_ext_bot = max(arrow_ext_top, 14.0), max(arrow_ext_bot, 14.0)
            else:
                _draw_dashed_local_line(ld_asm, x_core, core_y_lo, x_core, core_y_hi, bar_t, dash_len=9.0, gap_len=5.5)
                dx_a, dy_a = rng.uniform(10.0, 14.0), min(22.0, (core_y_hi - core_y_lo) * 0.34)
                ld_asm.line(x_core - dx_a, +dy_a, x_core + dx_a, -dy_a, thickness=bar_t)
                ld_asm.arrow_head(x_core + dx_a + 1.5, -dy_a - 1.5, x_core - dx_a, +dy_a, length=9.0, width=6.0)
    return arrow_ext_top, arrow_ext_bot


def _attach_transformer_tuning_cap(
    img: np.ndarray,
    ld_asm: LocalDraw,
    base_rot: int,
    winding_spec: Tuple[int, float, float, float, int, float, int],
    target_sym: PlacedSymbol,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    asm_lx_min: float,
    asm_lx_max: float,
) -> Tuple[PlacedSymbol, List[WireSeg], float, float]:
    """Render and wire a parallel fixed tuning capacitor across one transformer winding."""
    side_s, x_sp_t, y_c_t, L_t, _, _, _ = winding_spec
    cap_x_asm = x_sp_t + side_s * rng.uniform(38.0, 48.0)
    cap_cx, cap_cy = ld_asm.pt(cap_x_asm, y_c_t)
    ld_c = LocalDraw(img, cap_cx, cap_cy, rot_deg=(base_rot + 90) % 360, ink=ink)
    hh_c = 0.5 * rng.uniform(20.0, 28.0)
    hg_c = 0.5 * rng.uniform(6.5, 10.5)
    bar_w, stub_c = rng.uniform(3.5, 6.0), 4.5
    ld_c.rect(-hg_c - bar_w, -hh_c, -hg_c, hh_c, thickness=0, fill=ink)
    ld_c.rect(hg_c, -hh_c, hg_c + bar_w, hh_c, thickness=0, fill=ink)
    ld_c.line(-hg_c - bar_w - stub_c, 0.0, -hg_c - bar_w, 0.0, thickness=stroke)
    ld_c.line(hg_c + bar_w, 0.0, hg_c + bar_w + stub_c, 0.0, thickness=stroke)
    cbx1, cby1, cbx2, cby2 = ld_c.box_from_local(
        -hg_c - bar_w - stub_c - 2.0, -hh_c - 3.5, hg_c + bar_w + stub_c + 2.0, hh_c + 3.5,
    )
    cap_sym = PlacedSymbol(
        "cap", cbx1, cby1, cbx2, cby2,
        [ld_c.pt(-hg_c - bar_w - stub_c, 0.0), ld_c.pt(hg_c + bar_w + stub_c, 0.0)],
        [ld_c.vec(-1.0, 0.0), ld_c.vec(1.0, 0.0)],
        orient="V" if base_rot in (0, 180) else "H",
    )

    p_w0, p_w1 = target_sym.pins[0], target_sym.pins[1]
    c_p0, c_p1 = cap_sym.pins[0], cap_sym.pins[1]
    if math.hypot(p_w0[0] - c_p0[0], p_w0[1] - c_p0[1]) + math.hypot(p_w1[0] - c_p1[0], p_w1[1] - c_p1[1]) > (
        math.hypot(p_w0[0] - c_p1[0], p_w0[1] - c_p1[1]) + math.hypot(p_w1[0] - c_p0[0], p_w1[1] - c_p0[1])
    ):
        c_p0, c_p1 = c_p1, c_p0
    corner0 = ld_asm.pt(cap_x_asm, y_c_t - 0.5 * L_t if side_s < 0 else y_c_t + 0.5 * L_t)
    corner1 = ld_asm.pt(cap_x_asm, y_c_t + 0.5 * L_t if side_s < 0 else y_c_t - 0.5 * L_t)
    extra_wires = [
        WireSeg(p_w0[0], p_w0[1], corner0[0], corner0[1], stroke, ink),
        WireSeg(corner0[0], corner0[1], c_p0[0], c_p0[1], stroke, ink),
        WireSeg(p_w1[0], p_w1[1], corner1[0], corner1[1], stroke, ink),
        WireSeg(corner1[0], corner1[1], c_p1[0], c_p1[1], stroke, ink),
    ]
    if side_s < 0:
        asm_lx_min = min(asm_lx_min, cap_x_asm - hh_c - 6.0)
    else:
        asm_lx_max = max(asm_lx_max, cap_x_asm + hh_c + 6.0)
    return cap_sym, extra_wires, asm_lx_min, asm_lx_max


def render_transformer_assembly(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    n_windings: Optional[int] = None,
    core_style: Optional[str] = None,
    shield_box: Optional[bool] = None,
    add_tuning_cap: Optional[bool] = None,
    base_rot_deg: Optional[int] = None,
    force_tap_counts: Optional[Sequence[int]] = None,
    triple_parallel_mode: Optional[bool] = None,
    outline_mask: Optional[np.ndarray] = None,
) -> Tuple[List[PlacedSymbol], List[WireSeg], Tuple[float, float, float, float]]:
    """Render a realistic 2-winding or 3-winding transformer / IF can emitting ONLY
    independent `ind` (`class 3`) winding symbols (ZERO class 4 `transformer` boxes!)
    plus an optional parallel tuning `cap` symbol and connecting wire segments.
    """
    base_rot = (rng.choice([0, 180]) if orient == "V" else rng.choice([90, 270])) if base_rot_deg is None else (int(base_rot_deg) % 360)
    ld_asm = LocalDraw(img, cx, cy, rot_deg=base_rot, ink=ink)

    if n_windings is None:
        n_windings = rng.choices([2, 3], weights=[0.64, 0.36])[0]
    n_windings = 3 if n_windings >= 3 else 2

    if core_style is None:
        if style == "pioneer":
            core_style = rng.choices(["tuning_slug", "ferrite_dashed", "iron_double", "air"], weights=[0.42, 0.24, 0.20, 0.14])[0]
        elif style == "classic_gif":
            core_style = rng.choices(["iron_double", "ferrite_dashed", "air", "tuning_slug"], weights=[0.48, 0.24, 0.16, 0.12])[0]
        else:
            core_style = rng.choices(["iron_double", "ferrite_dashed", "tuning_slug", "air"], weights=[0.30, 0.26, 0.28, 0.16])[0]

    if style == "pioneer":
        c_style = rng.choices(["cursive", "elongated_if", "semicircular", "tight_scalloped"], weights=[0.48, 0.24, 0.16, 0.12])[0]
    elif style == "classic_gif":
        c_style = rng.choices(["semicircular", "tight_scalloped", "cursive", "elongated_if"], weights=[0.48, 0.26, 0.16, 0.10])[0]
    else:
        c_style = rng.choices(["semicircular", "cursive", "elongated_if", "tight_scalloped"], weights=[0.30, 0.30, 0.22, 0.18])[0]

    coil_t = max(2, stroke)
    amp = rng.uniform(13.5, 19.5)
    core_gap = rng.uniform(18.0, 28.0) if core_style != "air" else rng.uniform(15.0, 22.0)
    half_gap = 0.5 * core_gap
    side_stub = rng.uniform(7.0, 10.5)

    winding_specs, core_y_lo, core_y_hi, x_core_centers, triple_parallel = _plan_transformer_windings(
        n_windings, c_style, half_gap, amp, triple_parallel_mode, force_tap_counts, rng,
    )

    if shield_box is None:
        shield_box = rng.random() < (0.48 if core_style in ("tuning_slug", "ferrite_dashed") else 0.24)
    if add_tuning_cap is None:
        add_tuning_cap = (not triple_parallel) and (rng.random() < 0.34)
    if triple_parallel:
        add_tuning_cap = False

    cap_target_idx = -1
    if add_tuning_cap:
        untapped_tall = [i for i, sp in enumerate(winding_specs) if sp[6] == 0 and sp[3] >= 50.0]
        if untapped_tall:
            cap_target_idx = untapped_tall[0]
        else:
            untapped_any = [i for i, sp in enumerate(winding_specs) if sp[6] == 0]
            if untapped_any:
                cap_target_idx = untapped_any[0]
                sp_c = winding_specs[cap_target_idx]
                if sp_c[3] < 52.0:
                    winding_specs[cap_target_idx] = (sp_c[0], sp_c[1], sp_c[2], 54.0, sp_c[4], sp_c[5], 0)
            else:
                sp0 = winding_specs[0]
                winding_specs[0] = (sp0[0], sp0[1], sp0[2], max(54.0, sp0[3]), sp0[4], sp0[5], 0)
                cap_target_idx = 0

    symbols: List[PlacedSymbol] = []
    extra_wires: List[WireSeg] = []
    asm_lx_min, asm_ly_min, asm_lx_max, asm_ly_max = 1e9, core_y_lo - 10.0, -1e9, core_y_hi + 10.0

    for w_idx, (side_sign, x_sp_asm, y_c_asm, L_w, n_l, amp_w, n_t) in enumerate(winding_specs):
        is_mid_triple = triple_parallel and (w_idx == 1)
        w_lead_style = "axial" if is_mid_triple else rng.choices(["side_exit", "axial"], weights=[0.78, 0.22])[0]
        if w_idx == cap_target_idx:
            w_lead_style = "side_exit"
        wx_world, wy_world = ld_asm.pt(x_sp_asm, y_c_asm)
        ld_w = LocalDraw(img, wx_world, wy_world, rot_deg=base_rot if side_sign < 0 else (base_rot + 180) % 360, ink=ink)
        sym = _render_single_winding_on_ld(
            ld_w, x_spine=0.0, y_center=0.0, L=L_w, n_loops=n_l, amp=amp_w, coil_style=c_style,
            lead_style=w_lead_style, n_taps=n_t, tap_sides=[-1.0] * n_t, stroke=coil_t, rng=rng,
            stub=5.0, side_stub=side_stub, core_kind="none", label_hint="xfmr_primary" if w_idx == 0 else "xfmr_secondary",
        )
        symbols.append(sym)
        if side_sign < 0:
            asm_lx_min = min(asm_lx_min, x_sp_asm - (side_stub + 4.0 if w_lead_style == "side_exit" else (14.0 if n_t > 0 else 4.0)))
            asm_lx_max = max(asm_lx_max, x_sp_asm + amp_w + 4.0)
        else:
            asm_lx_min = min(asm_lx_min, x_sp_asm - amp_w - 4.0)
            asm_lx_max = max(asm_lx_max, x_sp_asm + (side_stub + 4.0 if w_lead_style == "side_exit" else (14.0 if n_t > 0 else 4.0)))
        asm_ly_min = min(asm_ly_min, y_c_asm - 0.5 * L_w - 8.0)
        asm_ly_max = max(asm_ly_max, y_c_asm + 0.5 * L_w + 8.0)

    arrow_ext_top, arrow_ext_bot = _draw_transformer_cores(
        ld_asm, x_core_centers, core_style, core_y_lo, core_y_hi, half_gap, amp, stroke, rng,
    )
    asm_ly_min = min(asm_ly_min, core_y_lo - arrow_ext_top - 4.0)
    asm_ly_max = max(asm_ly_max, core_y_hi + arrow_ext_bot + 4.0)

    if cap_target_idx >= 0:
        cap_sym, cap_wires, asm_lx_min, asm_lx_max = _attach_transformer_tuning_cap(
            img, ld_asm, base_rot, winding_specs[cap_target_idx], symbols[cap_target_idx],
            stroke, ink, rng, asm_lx_min, asm_lx_max,
        )
        symbols.append(cap_sym)
        extra_wires.extend(cap_wires)

    if shield_box:
        sx1, sy1, sx2, sy2 = asm_lx_min - 8.0, asm_ly_min - 8.0, asm_lx_max + 8.0, asm_ly_max + 8.0
        dash_l, gap_l = rng.uniform(8.5, 22.0), rng.uniform(4.5, 13.0)
        st = max(1, min(5, stroke + rng.choice([0, 0, 1])))
        for a, b in (((sx1, sy1), (sx2, sy1)), ((sx2, sy1), (sx2, sy2)), ((sx2, sy2), (sx1, sy2)), ((sx1, sy2), (sx1, sy1))):
            _draw_dashed_local_line(ld_asm, a[0], a[1], b[0], b[1], st, dash_len=dash_l, gap_len=gap_l, outline_mask=outline_mask)
        asm_lx_min, asm_ly_min, asm_lx_max, asm_ly_max = sx1 - 3.0, sy1 - 3.0, sx2 + 3.0, sy2 + 3.0

    return symbols, extra_wires, ld_asm.box_from_local(asm_lx_min, asm_ly_min, asm_lx_max, asm_ly_max)


def render_transformer(
    img: np.ndarray,
    cx: float,
    cy: float,
    orient: str,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> List[PlacedSymbol]:
    """Backwards-compatible entry point returning independent `ind` winding symbols
    (plus any internal tuning `cap`), emitting ZERO class 4 `transformer` boxes.
    """
    syms, extra_wires, _ = render_transformer_assembly(img, cx, cy, orient, style, stroke, ink, rng)
    for w in extra_wires:
        cv2.line(img, (int(round(w.x1)), int(round(w.y1))), (int(round(w.x2)), int(round(w.y2))), w.color, w.thickness, cv2.LINE_AA)
    return syms


def render_antenna(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Strictly open-ended 1-pin antenna (kp0 = feed terminal at bottom)."""
    rot = rng.choices([0, 270, 90], weights=[0.78, 0.14, 0.08])[0]
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    variant = rng.choices(["whip_y", "inv_tri", "dipole_t", "ferrite_rod"], weights=[0.42, 0.25, 0.18, 0.15])[0]
    t = max(2, stroke)

    if variant == "whip_y":
        h = rng.uniform(30, 46)
        w = rng.uniform(22, 34)
        # Stem from bottom (+h/2) up to top (-h/2)
        ld.line(0, h * 0.5, 0, -h * 0.5, thickness=t)
        # Left & right angled prongs meeting middle of stem
        ld.line(0, h * 0.05, -w * 0.5, -h * 0.5, thickness=t)
        ld.line(0, h * 0.05, w * 0.5, -h * 0.5, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    elif variant == "inv_tri":
        h = rng.uniform(32, 46)
        w = rng.uniform(22, 34)
        ld.line(0, h * 0.5, 0, -h * 0.5, thickness=t)
        ld.polyline([(-w * 0.5, -h * 0.5), (w * 0.5, -h * 0.5), (0, h * 0.08)], thickness=t, closed=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    elif variant == "dipole_t":
        h = rng.uniform(28, 42)
        w = rng.uniform(32, 48)
        ld.line(0, h * 0.5, 0, -h * 0.35, thickness=t)
        ld.line(-w * 0.5, -h * 0.35, w * 0.5, -h * 0.35, thickness=t)
        # Small angled rabbit-ear tips
        ld.line(-w * 0.5, -h * 0.35, -w * 0.5, -h * 0.5, thickness=t)
        ld.line(w * 0.5, -h * 0.35, w * 0.5, -h * 0.5, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 4, -h * 0.5 - 4, w * 0.5 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)
    else:
        # Ferrite bar loop antenna with single feed tap
        h = rng.uniform(36, 52)
        w = rng.uniform(22, 30)
        # Solid ferrite rod bar
        ld.rect(-w * 0.48, -h * 0.45, -w * 0.16, h * 0.25, thickness=t, fill=ink)
        # Vertical coil bumps alongside rod, top end open/floating, bottom end exits down
        pts = [(0.0, -h * 0.35)]
        for k in range(4):
            y0 = -h * 0.35 + k * (h * 0.55 / 4.0)
            y1 = -h * 0.35 + (k + 1) * (h * 0.55 / 4.0)
            ym = 0.5 * (y0 + y1)
            for j in range(9):
                ang = -math.pi * 0.5 + math.pi * j / 8.0
                pts.append((w * 0.05 + w * 0.38 * math.cos(ang), ym + (y1 - y0) * 0.5 * math.sin(ang)))
        pts.append((0.0, h * 0.5))
        ld.polyline(pts, thickness=t)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.52 - 3, -h * 0.48 - 3, w * 0.48 + 4, h * 0.5 + 3)
        p0 = ld.pt(0, h * 0.5)

    return PlacedSymbol("antenna", bx1, by1, bx2, by2, [p0], [ld.vec(0, 1)], orient="V")


def render_diode_or_zener(
    img,
    cx,
    cy,
    orient,
    is_zener: bool,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    if rot_deg is None:
        base_rot = 0 if orient == "H" else 90
        rot = (base_rot + rng.choice([0, 180])) % 360
    else:
        rot = int(rot_deg) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)

    solid = True if (style in ("pioneer", "yamaha") and rng.random() < 0.88) else (rng.random() < 0.60)
    tri_l = rng.uniform(18, 28)
    tri_h = rng.uniform(20, 30)
    hl = tri_l * 0.5
    hh = tri_h * 0.5
    bar_t = rng.uniform(4.0, 5.5) if (solid or style == "yamaha") else max(2.0, stroke + 0.5)
    stub = 5.0

    # Anode at -x, Cathode at +x
    tri_pts = [(-hl, -hh), (-hl, hh), (hl, 0.0)]
    if solid:
        ld.fill_poly(tri_pts)
    else:
        ld.fill_poly(tri_pts, color=(255, 255, 255))
        ld.polyline(tri_pts, thickness=max(2, stroke), closed=True)

    # Cathode bar (slightly wider on Yamaha zeners like D103/D807/D809)
    bar_hh = hh * (1.15 if (is_zener and style == "yamaha") else 1.0)
    ld.line(hl, -bar_hh, hl, bar_hh, thickness=int(round(bar_t)))

    extra_x = 0.0
    extra_y = 0.0
    if is_zener:
        # Bent angled Z-wings at ends of cathode bar (matches Pioneer ZD15 & bold 45° Yamaha HZ6B/HZ6C/HZ12C!)
        if style == "yamaha":
            wing_l = rng.uniform(10.0, 15.0)
            wing_a = rng.uniform(8.0, 13.0)
            s = rng.choice([-1.0, 1.0])
            wt = max(3, int(round(bar_t * 0.90)))
            ld.line(hl, -bar_hh, hl + s * wing_a, -bar_hh - wing_l * 0.65, thickness=wt)
            ld.line(hl, bar_hh, hl - s * wing_a, bar_hh + wing_l * 0.65, thickness=wt)
        else:
            wing_l = rng.uniform(6.0, 9.5)
            wing_a = rng.uniform(4.5, 7.5)
            if rng.random() < 0.78:
                # S-wing (standard Pioneer Zener style: one wing forward, one back)
                s = rng.choice([-1.0, 1.0])
                ld.line(hl, -bar_hh, hl + s * wing_a, -bar_hh - wing_l * 0.55, thickness=max(2, int(round(bar_t * 0.85))))
                ld.line(hl, bar_hh, hl - s * wing_a, bar_hh + wing_l * 0.55, thickness=max(2, int(round(bar_t * 0.85))))
            else:
                # Symmetric wings bent back toward anode
                ld.line(hl, -bar_hh, hl - wing_a, -bar_hh - wing_l * 0.45, thickness=max(2, int(round(bar_t * 0.85))))
                ld.line(hl, bar_hh, hl - wing_a, bar_hh + wing_l * 0.45, thickness=max(2, int(round(bar_t * 0.85))))
        extra_x = wing_a * 0.85
        extra_y = wing_l * 0.75 + (bar_hh - hh)
    elif rng.random() < 0.12:
        # Occasional LED emission arrows (like te_BlockingOscillator.gif)
        ld.line(2, -hh - 4, 10, -hh - 12, thickness=max(1, stroke - 1))
        ld.arrow_head(11, -hh - 13, 2, -hh - 4, length=6, width=4.5)
        ld.line(8, -hh + 1, 16, -hh - 7, thickness=max(1, stroke - 1))
        ld.arrow_head(17, -hh - 8, 8, -hh + 1, length=6, width=4.5)
        extra_y = 10.0

    # Lead stubs
    ld.line(-hl - stub, 0, -hl, 0, thickness=stroke)
    ld.line(hl, 0, hl + stub, 0, thickness=stroke)

    bx1, by1, bx2, by2 = ld.box_from_local(
        -hl - stub - 2,
        -hh - 4 - extra_y,
        hl + stub + 2 + extra_x,
        hh + 4 + extra_y,
    )
    p_anode = ld.pt(-hl - stub, 0.0)
    p_cathode = ld.pt(hl + stub, 0.0)
    d_a, d_c = ld.vec(-1, 0), ld.vec(1, 0)
    body_poly = [
        ld.pt(-hl - 1.0, -hh - 1.5),
        ld.pt(hl + 2.0, -hh - 1.5),
        ld.pt(hl + 2.0, hh + 1.5),
        ld.pt(-hl - 1.0, hh + 1.5),
    ]
    return PlacedSymbol(
        "zener" if is_zener else "diode",
        bx1,
        by1,
        bx2,
        by2,
        [p_anode, p_cathode],
        [d_a, d_c],
        orient=orient,
        body_poly=body_poly,
    )


def render_bjt(
    img,
    cx,
    cy,
    is_pnp: bool,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
    flip_y: Optional[bool] = None,
    circled: Optional[bool] = None,
) -> PlacedSymbol:
    """Render NPN or PNP BJT with exact B, C, E keypoints in all 4 rotations + mirrors!"""
    rot = rng.choice([0, 90, 180, 270]) if rot_deg is None else (int(rot_deg) % 360)
    flip_y_flag = (rng.random() < 0.5) if flip_y is None else bool(flip_y)
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y_flag, ink=ink)

    circled_flag = (
        (rng.random() < (0.96 if style == "yamaha" else (0.88 if style == "pioneer" else 0.72)))
        if circled is None
        else bool(circled)
    )
    r = rng.uniform(35.0, 46.0) if style == "yamaha" else (rng.uniform(28.0, 43.0) if style == "pioneer" else rng.uniform(22.0, 36.0))
    t_ring = rng.choice([4, 5, 6]) if style == "yamaha" else max(2, stroke + (1 if style == "pioneer" else 0))

    if circled_flag:
        ld.circle(0, 0, r, thickness=t_ring, fill=(255, 255, 255))

    # Local canonical orientation: B enters from left (-x), C exits top-right (+y=-r), E exits bottom-right (+y=+r)
    bar_x = -r * (0.34 if style == "yamaha" else 0.28)
    bar_h = r * (0.96 if style == "yamaha" else 0.92)
    bar_t = max(5, int(round(r * 0.14))) if style == "yamaha" else max(4, int(round(r * 0.17)))
    # Thick solid base bar
    ld.rect(bar_x - bar_t * 0.5, -bar_h * 0.5, bar_x + bar_t * 0.5, bar_h * 0.5, thickness=0, fill=ink)

    # Base stem from left rim to base bar
    bx_pin = -r - 3.0
    ld.line(bx_pin, 0.0, bar_x, 0.0, thickness=max(2, stroke))

    if style == "yamaha" and rng.random() < 0.88:
        # Authentic Yamaha JIS circled BJT: straight diagonal C/E legs all the way to the thick circle rim!
        leg_x = r * rng.uniform(0.54, 0.68)
        leg_y_exit = math.sqrt(max(16.0, r * r - leg_x * leg_x))
        c_start = (bar_x + bar_t * 0.3, -bar_h * 0.16)
        c_mid = (leg_x, -leg_y_exit)
        c_pin = (leg_x, -r - 3.0)
        ld.line(c_start[0], c_start[1], c_mid[0], c_mid[1], thickness=max(2, stroke))
        ld.line(c_mid[0], c_mid[1], c_pin[0], c_pin[1], thickness=max(2, stroke))

        e_start = (bar_x + bar_t * 0.3, bar_h * 0.16)
        e_mid = (leg_x, leg_y_exit)
        e_pin = (leg_x, r + 3.0)
        ld.line(e_start[0], e_start[1], e_mid[0], e_mid[1], thickness=max(2, stroke))
        ld.line(e_mid[0], e_mid[1], e_pin[0], e_pin[1], thickness=max(2, stroke))

        # Crisp filled Yamaha/JIS arrow sitting cleanly along the straight emitter leg
        arrow_len = max(7.5, r * rng.uniform(0.22, 0.34))
        arrow_w = max(6.5, r * rng.uniform(0.18, 0.27))
        if not is_pnp:
            t_pos = rng.uniform(0.62, 0.82)
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_start[0], e_start[1], length=arrow_len, width=arrow_w)
        else:
            t_pos = rng.uniform(0.14, 0.42)
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_mid[0], e_mid[1], length=arrow_len, width=arrow_w)
    else:
        # Collector leg (top, exits straight up at x = +r*0.38 or diagonally out rim then turns vertical)
        leg_x = r * 0.38
        leg_y_exit = math.sqrt(max(16.0, r * r - leg_x * leg_x))
        c_start = (bar_x + bar_t * 0.3, -bar_h * 0.22)
        c_mid = (leg_x, -leg_y_exit * 0.88)
        c_pin = (leg_x, -r - 3.0)
        ld.line(c_start[0], c_start[1], c_mid[0], c_mid[1], thickness=max(2, stroke))
        ld.line(c_mid[0], c_mid[1], c_pin[0], c_pin[1], thickness=max(2, stroke))

        # Emitter leg (bottom, with unmistakable filled arrow!)
        e_start = (bar_x + bar_t * 0.3, bar_h * 0.22)
        e_mid = (leg_x, leg_y_exit * 0.88)
        e_pin = (leg_x, r + 3.0)
        ld.line(e_start[0], e_start[1], e_mid[0], e_mid[1], thickness=max(2, stroke))
        ld.line(e_mid[0], e_mid[1], e_pin[0], e_pin[1], thickness=max(2, stroke))

        # Crisp arrow on Emitter leg
        arrow_len = max(9.5, r * 0.34)
        arrow_w = max(7.5, r * 0.26)
        if not is_pnp:
            # NPN: arrow points OUTWARD (from base bar toward e_mid)
            t_pos = 0.82
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_start[0], e_start[1], length=arrow_len, width=arrow_w)
        else:
            # PNP: arrow points INWARD (from e_mid toward base bar)
            t_pos = 0.26
            tx = e_start[0] + (e_mid[0] - e_start[0]) * t_pos
            ty = e_start[1] + (e_mid[1] - e_start[1]) * t_pos
            ld.arrow_head(tx, ty, e_mid[0], e_mid[1], length=arrow_len, width=arrow_w)

    pad = 4.0 if circled_flag else 5.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pB = ld.pt(bx_pin, 0.0)
    pC = ld.pt(c_pin[0], c_pin[1])
    pE = ld.pt(e_pin[0], e_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pnp" if is_pnp else "npn",
        bx1,
        by1,
        bx2,
        by2,
        [pB, pC, pE],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def render_jfet(img, cx, cy, is_pjf: bool, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render N-JFET or P-JFET matching Pioneer 2SK55 / 2SK30AW (tile_02, tile_08)!
    Keypoints: G, D, S.
    """
    rot = rng.choice([0, 90, 180, 270])
    flip_y = rng.random() < 0.5
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)

    circled = rng.random() < (0.88 if style == "pioneer" else 0.72)
    r = rng.uniform(28.0, 42.0) if style == "pioneer" else rng.uniform(22.0, 35.0)
    t_ring = max(2, stroke + (1 if style == "pioneer" else 0))

    if circled:
        ld.circle(0, 0, r, thickness=t_ring, fill=(255, 255, 255))

    # Channel bar vertical inside circle
    bar_x = -r * 0.12
    bar_h = r * 0.92
    bar_t = max(4, int(round(r * 0.16)))
    ld.rect(bar_x - bar_t * 0.5, -bar_h * 0.5, bar_x + bar_t * 0.5, bar_h * 0.5, thickness=0, fill=ink)

    # Right-angle Drain (top) and Source (bottom) legs (rectangular U-bracket!)
    leg_x = r * 0.42
    d_y = -bar_h * 0.38
    s_y = +bar_h * 0.38
    d_pin = (leg_x, -r - 3.0)
    s_pin = (leg_x, r + 3.0)
    ld.polyline([(bar_x, d_y), (leg_x, d_y), d_pin], thickness=max(2, stroke))
    ld.polyline([(bar_x, s_y), (leg_x, s_y), s_pin], thickness=max(2, stroke))

    # Gate stem perpendicular from left rim to channel bar (centered or slightly offset toward S)
    g_y = rng.choice([0.0, 0.0, s_y * 0.65])
    g_pin = (-r - 3.0, g_y)
    ld.line(g_pin[0], g_y, bar_x - bar_t * 0.4, g_y, thickness=max(2, stroke))

    arrow_len = max(9.5, r * 0.34)
    arrow_w = max(7.5, r * 0.26)
    if not is_pjf:
        # NJF: gate arrow points INWARD toward channel bar
        ld.arrow_head(bar_x - bar_t * 0.5, g_y, g_pin[0], g_y, length=arrow_len, width=arrow_w)
    else:
        # PJF: gate arrow points OUTWARD away from channel bar
        ld.arrow_head(g_pin[0] + r * 0.28, g_y, bar_x, g_y, length=arrow_len, width=arrow_w)

    # Pioneer often puts a tiny 'S' beside source outside circle
    if style == "pioneer" and rng.random() < 0.45:
        sx, sy = ld.pt(leg_x + 12, r * 0.72)
        draw_text_pil_or_cv(img, "S", int(sx), int(sy), size=14, bold=False, ink=ink, rng=rng, center=True)

    pad = 4.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pG = ld.pt(g_pin[0], g_pin[1])
    pD = ld.pt(d_pin[0], d_pin[1])
    pS = ld.pt(s_pin[0], s_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pjf" if is_pjf else "njf",
        bx1,
        by1,
        bx2,
        by2,
        [pG, pD, pS],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def render_mosfet(img, cx, cy, is_pmos: bool, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render N-MOSFET or P-MOSFET with insulated gate bar + 3-segment channel + body arrow.
    Keypoints: G, D, S.
    """
    rot = rng.choice([0, 90, 180, 270])
    flip_y = rng.random() < 0.5
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)

    circled = rng.random() < 0.70
    r = rng.uniform(26.0, 40.0)
    t = max(2, stroke)
    if circled:
        ld.circle(0, 0, r, thickness=t, fill=(255, 255, 255))

    gate_x = -r * 0.42
    chan_x = -r * 0.18
    bar_h = r * 0.92
    # Insulated gate plate + lead
    ld.line(gate_x, -bar_h * 0.46, gate_x, bar_h * 0.46, thickness=max(3, t + 1))
    g_y = bar_h * 0.36
    g_pin = (-r - 3.0, g_y)
    ld.line(g_pin[0], g_y, gate_x, g_y, thickness=t)

    # 3-segment broken channel bar (enhancement MOSFET)
    seg_h = bar_h * 0.24
    for cy_seg in (-bar_h * 0.36, 0.0, bar_h * 0.36):
        ld.line(chan_x, cy_seg - seg_h * 0.5, chan_x, cy_seg + seg_h * 0.5, thickness=max(3, t + 1))

    # Drain, Source, and wide unmistakable substrate arrow span
    leg_x = r * 0.48
    d_y = -bar_h * 0.36
    s_y = bar_h * 0.36
    d_pin = (leg_x, -r - 3.0)
    s_pin = (leg_x, r + 3.0)
    ld.polyline([(chan_x, d_y), (leg_x, d_y), d_pin], thickness=t)
    ld.polyline([(chan_x, s_y), (leg_x, s_y), s_pin], thickness=t)
    ld.polyline([(chan_x, 0.0), (leg_x, 0.0), (leg_x, s_y)], thickness=t)

    arrow_len = max(9.0, r * 0.31)
    arrow_w = max(7.0, r * 0.24)
    if not is_pmos:
        # NMOS: unmistakable arrow pointing INWARD toward channel bar
        ld.arrow_head(chan_x + 2.0, 0.0, leg_x, 0.0, length=arrow_len, width=arrow_w)
    else:
        # PMOS: unmistakable arrow pointing OUTWARD away from channel bar toward leg_x
        ld.arrow_head(leg_x - 1.5, 0.0, chan_x, 0.0, length=arrow_len, width=arrow_w)

    pad = 4.0
    bx1, by1, bx2, by2 = ld.box_from_local(-r - pad, -r - pad, r + pad, r + pad)
    pG = ld.pt(g_pin[0], g_pin[1])
    pD = ld.pt(d_pin[0], d_pin[1])
    pS = ld.pt(s_pin[0], s_pin[1])
    dirs = [ld.vec(-1, 0), ld.vec(0, -1), ld.vec(0, 1)]
    return PlacedSymbol(
        "pmos" if is_pmos else "nmos",
        bx1,
        by1,
        bx2,
        by2,
        [pG, pD, pS],
        dirs,
        orient="H",
        body_circle=(float(cx), float(cy), float(max(4.0, r - 1.0))),
    )


def _render_circled_badge_opamp(
    img: np.ndarray,
    ld: LocalDraw,
    tri_pts: Sequence[Tuple[float, float]],
    L: float,
    H: float,
    in_off: float,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> PlacedSymbol:
    """Render Toshiba-style circled-badge (`①..⑧`) triangular op-amp."""
    hl, hh = L * 0.5, H * 0.5
    badge_r = rng.uniform(11.0, 15.5)
    stub = badge_r + 6.0
    pin_font_sz = max(11, int(round(badge_r * 1.15)))
    ic_pin_anns: List[Annotation] = []
    extra_pins: List[Tuple[float, float, Tuple[float, float]]] = []

    def _draw_tri_badge(lx_b: float, ly_b: float, out_dx: float, out_dy: float, pnum_str: str) -> Tuple[float, float]:
        ex_l, ey_l = lx_b + out_dx * (badge_r + 6.0), ly_b + out_dy * (badge_r + 6.0)
        ld.line(lx_b + out_dx * badge_r, ly_b + out_dy * badge_r, ex_l, ey_l, thickness=stroke)
        ld.circle(lx_b, ly_b, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
        gx_b, gy_b = ld.pt(lx_b, ly_b)
        gx_e, gy_e = ld.pt(ex_l, ey_l)
        draw_text_pil_or_cv(img, pnum_str, int(round(gx_b)), int(round(gy_b)), size=pin_font_sz, bold=False, ink=ink, rng=rng, center=True)
        ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
        return (gx_e, gy_e)

    p_pos = _draw_tri_badge(-hl, -in_off, -1.0, 0.0, "3")
    p_neg = _draw_tri_badge(-hl, +in_off, -1.0, 0.0, "2")
    p_out = _draw_tri_badge(hl, 0.0, 1.0, 0.0, "1")

    pm_arm = max(4.0, H * 0.055)
    ld.plus_sign(-hl + badge_r + L * 0.11, -in_off, arm=pm_arm, thickness=max(2, stroke - 1))
    ld.minus_sign(-hl + badge_r + L * 0.11, +in_off, arm=pm_arm, thickness=max(2, stroke - 1))
    tx, ty = ld.pt(-hl * 0.15, 0.0)
    draw_text_pil_or_cv(img, rng.choice(["Q401", "Q301", "IC401", "RC4558"]), int(tx), int(ty), size=max(14, int(H * 0.15)), bold=False, ink=ink, rng=rng, center=True)

    for sx_frac, top_sign, pnum in [(-0.14, -1.0, "8"), (-0.14, +1.0, "4")]:
        if rng.random() < 0.85:
            sx = sx_frac * L
            edge_y = top_sign * hh * (1.0 - (sx + hl) / L)
            ep_pt = _draw_tri_badge(sx, edge_y, 0.0, top_sign, pnum)
            extra_pins.append((*ep_pt, ld.vec(0.0, top_sign)))

    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - badge_r - 4, hl + stub + 2, hh + badge_r + 4)
    return PlacedSymbol(
        "opamp", bx1, by1, bx2, by2, [p_pos, p_neg, p_out], [ld.vec(-1, 0), ld.vec(-1, 0), ld.vec(1, 0)],
        extra_pins=extra_pins, ic_pin_anns=ic_pin_anns, orient="H", body_poly=[ld.pt(x, y) for x, y in tri_pts],
    )


def _draw_plain_opamp_sloped_pins(
    img: np.ndarray,
    ld: LocalDraw,
    L: float,
    H: float,
    in_off: float,
    stub: float,
    plain_pin_hw: float,
    is_yamaha_driver: bool,
    is_pioneer_large: bool,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    extra_pins: List[Tuple[float, float, Tuple[float, float]]],
    ic_pin_anns: List[Annotation],
) -> None:
    """Draw optional pin numbers and supply/compensation pins along sloped op-amp walls."""
    hl, hh = L * 0.5, H * 0.5
    if is_yamaha_driver:
        for sx_frac, top_sign, pnum in [
            (-0.36, -1.0, "15"), (-0.12, -1.0, "7"), (0.14, -1.0, "8"),
            (-0.32, +1.0, "9"), (-0.06, +1.0, "12"), (0.18, +1.0, "11"),
        ]:
            if rng.random() < 0.78:
                sx = sx_frac * L
                edge_y = top_sign * hh * (1.0 - (sx + hl) / L)
                out_y = top_sign * (hh + 5.0)
                ld.line(sx, edge_y, sx, out_y, thickness=stroke)
                extra_pins.append((*ld.pt(sx, out_y), ld.vec(0.0, top_sign)))
                ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(sx, edge_y), ld.pt(sx, edge_y + top_sign * (stub + 2.0)), plain_pin_hw, plain_pin_hw))
                nx, ny = ld.pt(sx + 10, edge_y + top_sign * 10)
                draw_text_pil_or_cv(img, pnum, int(nx), int(ny), size=14, bold=False, ink=ink, rng=rng, center=True)
    elif rng.random() < 0.72:
        for lx, ly, num in [
            (-hl - 10, -in_off - 10, "1" if is_pioneer_large else "3"),
            (-hl - 10, +in_off + 10, "2"),
            (hl + 8, -12, "6" if is_pioneer_large else "1"),
        ]:
            px, py = ld.pt(lx, ly)
            draw_text_pil_or_cv(img, num, int(px), int(py), size=max(11, int(H * 0.14)), bold=False, ink=ink, rng=rng, center=True)
        for sx_frac, top_sign, pnum in [(-0.18, -1.0, "7" if is_pioneer_large else "8"), (-0.18, +1.0, "4")]:
            if rng.random() < 0.75:
                sx = sx_frac * L
                edge_y = top_sign * hh * (1.0 - (sx + hl) / L)
                out_y = top_sign * (hh + 4.0)
                ld.line(sx, edge_y, sx, out_y, thickness=stroke)
                extra_pins.append((*ld.pt(sx, out_y), ld.vec(0.0, top_sign)))
                ic_pin_anns.append(_make_ic_pin_annotation(ld.pt(sx, edge_y), ld.pt(sx, edge_y + top_sign * (stub + 2.0)), plain_pin_hw, plain_pin_hw))
                nx, ny = ld.pt(sx + 10, edge_y + top_sign * 10)
                draw_text_pil_or_cv(img, pnum, int(nx), int(ny), size=max(11, int(H * 0.13)), bold=False, ink=ink, rng=rng, center=True)


def render_opamp(img, cx, cy, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render large Pioneer TA7136P-style, Yamaha driver, Toshiba circled-badge RC4558/STK,
    OR medium NE5532-style op-amp.
    Keypoints: in_pos, in_neg, out. Emits class-24 `ic_pin` annotations for every perimeter pin.
    """
    rot = rng.choices([0, 180, 90, 270], weights=[0.58, 0.32, 0.05, 0.05])[0]
    flip_y = rng.random() < 0.5

    is_yamaha_driver = (style == "yamaha" and rng.random() < 0.58)
    is_circled_badge = (not is_yamaha_driver) and (rng.random() < 0.28)
    is_pioneer_large = (not is_yamaha_driver) and (not is_circled_badge) and (
        (style == "pioneer" and rng.random() < 0.65)
        or (style == "mixed_dense" and rng.random() < 0.45)
        or (style == "yamaha")
    )
    if is_yamaha_driver:
        L, H, t = rng.uniform(195, 275), rng.uniform(155, 215), max(3, stroke)
    elif is_circled_badge:
        L, H, t = rng.uniform(135, 195), rng.uniform(110, 155), max(3, stroke)
    elif is_pioneer_large:
        L, H, t = rng.uniform(125, 185), rng.uniform(100, 150), max(3, stroke + 1)
    else:
        L, H, t = rng.uniform(62, 112), rng.uniform(54, 98), max(2, stroke)

    hl, hh = L * 0.5, H * 0.5
    img_h, img_w = img.shape[:2]
    half_x = (hh if rot in (90, 270) else hl) + (24.0 if is_circled_badge else 8.0)
    half_y = (hl if rot in (90, 270) else hh) + (24.0 if is_circled_badge else 8.0)
    cx = max(half_x + 36.0, min(float(img_w) - half_x - 36.0, float(cx)))
    cy = max(half_y + 36.0, min(float(img_h) - half_y - 36.0, float(cy)))
    ld = LocalDraw(img, cx, cy, rot_deg=rot, flip_y=flip_y, ink=ink)
    tri_pts = [(-hl, -hh), (-hl, hh), (hl, 0.0)]
    tri_fill = (242, 232, 248) if (is_circled_badge and rng.random() < 0.65) else (255, 255, 255)
    ld.fill_poly(tri_pts, color=tri_fill)
    ld.polyline(tri_pts, thickness=t, closed=True)

    in_off = hh * rng.uniform(0.46, 0.68)
    if is_circled_badge:
        return _render_circled_badge_opamp(img, ld, tri_pts, L, H, in_off, stroke, ink, rng)

    stub = 6.0
    ld.line(-hl - stub, -in_off, -hl, -in_off, thickness=stroke)
    ld.line(-hl - stub, +in_off, -hl, +in_off, thickness=stroke)
    ld.line(hl, 0.0, hl + stub, 0.0, thickness=stroke)

    if (not is_pioneer_large) or (rng.random() < 0.55):
        pm_arm = max(4.0, H * 0.055)
        ld.plus_sign(-hl + L * 0.14, -in_off, arm=pm_arm, thickness=max(2, stroke - 1))
        ld.minus_sign(-hl + L * 0.14, +in_off, arm=pm_arm, thickness=max(2, stroke - 1))

    if is_yamaha_driver:
        tx, ty = ld.pt(-hl * 0.25, -hh * 0.14)
        tx2, ty2 = ld.pt(-hl * 0.22, +hh * 0.16)
        draw_text_pil_or_cv(img, rng.choice(["IC701", "IC702", "IC703", "IC704"]), int(tx), int(ty), size=max(16, int(H * 0.14)), bold=False, ink=ink, rng=rng, center=True)
        draw_text_pil_or_cv(img, rng.choice(["IG02950", "IG02980"]), int(tx2), int(ty2), size=max(16, int(H * 0.13)), bold=False, ink=ink, rng=rng, center=True)
    elif is_pioneer_large and rng.random() < 0.78:
        tx, ty = ld.pt(-hl * 0.22, 0.0)
        draw_text_pil_or_cv(img, rng.choice(["Q10", "Q9", "IC1", "IC2", "U1"]), int(tx), int(ty), size=int(H * 0.22), bold=False, ink=ink, rng=rng, center=True)

    plain_pin_hw = max(10.0, min(16.0, H * 0.11))
    ic_pin_anns = [
        _make_ic_pin_annotation(ld.pt(-hl, -in_off), ld.pt(-hl - stub, -in_off), plain_pin_hw, plain_pin_hw),
        _make_ic_pin_annotation(ld.pt(-hl, +in_off), ld.pt(-hl - stub, +in_off), plain_pin_hw, plain_pin_hw),
        _make_ic_pin_annotation(ld.pt(hl, 0.0), ld.pt(hl + stub, 0.0), plain_pin_hw, plain_pin_hw),
    ]
    extra_pins: List[Tuple[float, float, Tuple[float, float]]] = []
    _draw_plain_opamp_sloped_pins(
        img, ld, L, H, in_off, stub, plain_pin_hw, is_yamaha_driver, is_pioneer_large,
        stroke, ink, rng, extra_pins, ic_pin_anns,
    )

    bx1, by1, bx2, by2 = ld.box_from_local(-hl - stub - 2, -hh - 4, hl + stub + 2, hh + 4)
    return PlacedSymbol(
        "opamp", bx1, by1, bx2, by2,
        [ld.pt(-hl - stub, -in_off), ld.pt(-hl - stub, +in_off), ld.pt(hl + stub, 0.0)],
        [ld.vec(-1, 0), ld.vec(-1, 0), ld.vec(1, 0)],
        extra_pins=extra_pins, ic_pin_anns=ic_pin_anns, orient="H",
        body_poly=[ld.pt(x, y) for x, y in tri_pts],
    )


def _render_ic_pins_and_bbox(
    img: np.ndarray,
    ld: LocalDraw,
    cx: float,
    cy: float,
    W: float,
    H: float,
    variant: str,
    n_side: int,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
) -> Tuple[List[Tuple[Tuple[float, float], Tuple[float, float]]], List[Annotation], List[int], Tuple[float, float, float, float]]:
    """Render IC pins, pin numbers, circled badges & DC bias voltages for one IC variant."""
    hw, hh = W * 0.5, H * 0.5
    stub = 6.0
    all_pins: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    ic_pin_anns: List[Annotation] = []
    pnum_size = max(12, min(22, int(min(W, H) * 0.18)))
    inverted_dip = rng.random() < 0.48
    draw_voltages = (variant in ("wide_dip_h", "med_dip_h", "circled_dip_h")) and (rng.random() < 0.65)
    volt_pool = ["1.9V", "2.3V", "2.6V", "3.2V", "4.2V", "4.7V", "5.4V", "5.6V", "8.2V", "10.6V", "11.2V", "12.8V"]
    v_size = max(11, int(pnum_size * 0.92))
    plain_pin_hw = max(10.0, min(16.0, pnum_size * 0.80))

    if variant == "circled_dip_h":
        badge_r = max(10.0, min(16.0, (W / max(1, n_side + 1)) * 0.30))
        badge_font = max(10, int(round(badge_r * 1.15)))
        xs = np.linspace(-hw * 0.82, hw * 0.82, n_side)
        top_nums = list(range(2 * n_side, n_side, -1)) if inverted_dip else list(range(1, n_side + 1))
        bot_nums = list(range(1, n_side + 1)) if inverted_dip else list(range(2 * n_side, n_side, -1))
        for px, pnum in zip(xs, top_nums):
            ex_y = -hh - badge_r - stub
            ld.line(px, -hh - badge_r, px, ex_y, thickness=stroke)
            ld.circle(px, -hh, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
            gx_b, gy_b = ld.pt(px, -hh)
            gx_e, gy_e = ld.pt(px, ex_y)
            draw_text_pil_or_cv(img, str(pnum), int(round(gx_b)), int(round(gy_b)), size=badge_font, bold=False, ink=ink, rng=rng, center=True)
            all_pins.append(((gx_e, gy_e), (0.0, -1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
        for px, pnum in zip(xs, bot_nums):
            ex_y = hh + badge_r + stub
            if rng.random() > 0.06:
                ld.line(px, hh + badge_r, px, ex_y, thickness=stroke)
            ld.circle(px, hh, badge_r, thickness=max(2, stroke), fill=(255, 255, 255))
            gx_b, gy_b = ld.pt(px, hh)
            gx_e, gy_e = ld.pt(px, ex_y)
            draw_text_pil_or_cv(img, str(pnum), int(round(gx_b)), int(round(gy_b)), size=badge_font, bold=False, ink=ink, rng=rng, center=True)
            all_pins.append(((gx_e, gy_e), (0.0, 1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation((gx_b, gy_b), (gx_e, gy_e), badge_r + 3.0, badge_r + 3.0))
        return all_pins, ic_pin_anns, [0, n_side - 1, 2 * n_side - 1, n_side], ld.box_from_local(-hw - 3, -hh - badge_r - stub - 2, hw + 3, hh + badge_r + stub + 2)

    if variant == "sip_h":
        xs = np.linspace(-hw * 0.84, hw * 0.84, n_side)
        bottom_side = rng.random() < 0.78
        sy, dy_out = (hh, 1.0) if bottom_side else (-hh, -1.0)
        for i, px in enumerate(xs):
            ld.line(px, sy, px, sy + dy_out * stub, thickness=stroke)
            pin_pt, exit_pt = ld.pt(px, sy), ld.pt(px, sy + dy_out * stub)
            all_pins.append((exit_pt, (0.0, dy_out)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(img, str(i + 1), int(cx + px), int(cy + sy - dy_out * pnum_size * 0.85), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
        return all_pins, ic_pin_anns, [0, max(1, n_side // 3), max(2, (2 * n_side) // 3), n_side - 1], ld.box_from_local(-hw - 3, -hh - stub - 2, hw + 3, hh + stub + 2)

    if variant != "vert_dip":
        xs = np.linspace(-hw * 0.84, hw * 0.84, n_side)
        top_nums = list(range(2 * n_side, n_side, -1)) if inverted_dip else list(range(1, n_side + 1))
        bot_nums = list(range(1, n_side + 1)) if inverted_dip else list(range(2 * n_side, n_side, -1))
        for px, pnum in zip(xs, top_nums):
            ld.line(px, -hh, px, -hh - stub, thickness=stroke)
            pin_pt, exit_pt = ld.pt(px, -hh), ld.pt(px, -hh - stub)
            all_pins.append((exit_pt, (0.0, -1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(img, str(pnum), int(cx + px), int(cy - hh + pnum_size * 0.90), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
            if draw_voltages and rng.random() < 0.72:
                draw_text_pil_or_cv(img, rng.choice(volt_pool), int(cx + px + 18), int(cy - hh - v_size * 0.95), size=v_size, bold=True, ink=ink, rng=rng, center=True)
        for px, pnum in zip(xs, bot_nums):
            if rng.random() > 0.06:
                ld.line(px, hh, px, hh + stub, thickness=stroke)
            pin_pt, exit_pt = ld.pt(px, hh), ld.pt(px, hh + stub)
            all_pins.append((exit_pt, (0.0, 1.0)))
            ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
            draw_text_pil_or_cv(img, str(pnum), int(cx + px), int(cy + hh - pnum_size * 0.90), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
            if draw_voltages and rng.random() < 0.65:
                draw_text_pil_or_cv(img, rng.choice(volt_pool), int(cx + px + 18), int(cy + hh + v_size * 0.95), size=v_size, bold=True, ink=ink, rng=rng, center=True)
        return all_pins, ic_pin_anns, [0, n_side - 1, 2 * n_side - 1, n_side], ld.box_from_local(-hw - 3, -hh - stub - 2, hw + 3, hh + stub + 2)

    ys = np.linspace(-hh * 0.80, hh * 0.80, n_side)
    outside_nums = rng.random() < 0.45
    for i, py in enumerate(ys):
        ld.line(-hw, py, -hw - stub, py, thickness=stroke)
        pin_pt, exit_pt = ld.pt(-hw, py), ld.pt(-hw - stub, py)
        all_pins.append((exit_pt, (-1.0, 0.0)))
        ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
        nx = int(cx - hw - pnum_size * 0.95) if outside_nums else int(cx - hw + pnum_size * 0.88)
        draw_text_pil_or_cv(img, str(i + 1), nx, int(cy + py), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
    for i, py in enumerate(reversed(ys)):
        ld.line(hw, py, hw + stub, py, thickness=stroke)
        pin_pt, exit_pt = ld.pt(hw, py), ld.pt(hw + stub, py)
        all_pins.append((exit_pt, (1.0, 0.0)))
        ic_pin_anns.append(_make_ic_pin_annotation(pin_pt, exit_pt, plain_pin_hw, plain_pin_hw))
        nx = int(cx + hw + pnum_size * 0.95) if outside_nums else int(cx + hw - pnum_size * 0.88)
        draw_text_pil_or_cv(img, str(n_side + i + 1), nx, int(cy + py), size=pnum_size, bold=False, ink=ink, rng=rng, center=True)
    return all_pins, ic_pin_anns, [0, n_side - 1, n_side, 2 * n_side - 1], ld.box_from_local(-hw - stub - 2, -hh - 3, hw + stub + 2, hh + 3)


def render_ic(img, cx, cy, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Render multi-pin vintage DIP/SIP IC boxes across authentic aspect ratios.
    Emits 4 representative corner pin keypoints + class-24 `ic_pin` annotations for ALL pins.
    """
    if style == "yamaha":
        variant = rng.choices(["wide_dip_h", "med_dip_h", "sip_h", "vert_dip", "circled_dip_h"], weights=[0.36, 0.14, 0.28, 0.07, 0.15])[0]
    else:
        variant = rng.choices(["wide_dip_h", "med_dip_h", "sip_h", "vert_dip", "circled_dip_h"], weights=[0.38, 0.16, 0.10, 0.12, 0.24])[0]
    horiz = variant != "vert_dip"
    is_circled_ic = variant == "circled_dip_h"

    if variant == "wide_dip_h":
        n_side = rng.choice([7, 8, 8, 9, 10])
        W = min(640.0, max(310.0, rng.uniform(44.0, 74.0) * (n_side + 0.45)))
        H = rng.uniform(76.0, 148.0) if style == "yamaha" else rng.uniform(96.0, 152.0)
    elif variant == "circled_dip_h":
        n_side = rng.choice([6, 7, 8, 9])
        W = min(620.0, max(290.0, rng.uniform(46.0, 68.0) * (n_side + 0.6)))
        H = rng.uniform(118.0, 170.0)
    elif variant == "med_dip_h":
        n_side, W, H = rng.randint(4, 7), rng.uniform(155.0, 290.0), rng.uniform(82.0, 134.0)
    elif variant == "sip_h":
        if style == "yamaha" and rng.random() < 0.78:
            n_side, W, H = rng.choice([6, 7, 7, 8]), rng.uniform(240.0, 355.0), rng.uniform(42.0, 74.0)
        else:
            n_side, W, H = rng.choice([8, 9, 10, 12]), rng.uniform(280.0, 520.0), rng.uniform(92.0, 142.0)
    else:
        n_side, W, H = rng.choice([4, 7, 8]), rng.uniform(86.0, 148.0), rng.uniform(150.0, 320.0)

    img_h, img_w = img.shape[:2]
    W, H = min(W, max(96.0, float(img_w) - 96.0)), min(H, max(64.0, float(img_h) - 96.0))
    hw, hh = W * 0.5, H * 0.5
    cx = max(hw + 44.0, min(float(img_w) - hw - 44.0, float(cx)))
    cy = max(hh + 44.0, min(float(img_h) - hh - 44.0, float(cy)))
    t = max(3, stroke + (1 if style == "pioneer" else 0))
    if is_circled_ic:
        fill = (242, 232, 248) if rng.random() < 0.70 else (238, 238, 238)
    elif style == "classic_gif" and rng.random() < 0.30:
        fill = (224, 224, 210)
    else:
        fill = (255, 255, 255)
    ld = LocalDraw(img, cx, cy, rot_deg=0, ink=ink)
    ld.rect(-hw, -hh, hw, hh, thickness=t, fill=fill)

    part_choices = [
        "Q4 HA1137", "Q9 HA1138", "Q5 HA1156W-P", "Q103 HA11211", "Q201 uPC1161",
        "IC1 LA1235", "IC2 LA3350", "IC3 NE645B", "IC4 TC9122P", "IC2 LA4440",
        "PA3001", "TA7317P", "uPC577H", "MC1310P", "CA3089", "LM324", "NE555",
        "AN7112", "uPD1703C", "IC301 LA1240", "IC201 IG02920", "IC101 uPC577H",
    ]
    font_sz = max(16, min(32, int(min(W * 0.14, H * 0.26))))
    draw_text_pil_or_cv(img, rng.choice(part_choices), int(cx), int(cy), size=font_sz, bold=True, ink=ink, rng=rng, center=True)

    all_pins, ic_pin_anns, key_indices, (bx1, by1, bx2, by2) = _render_ic_pins_and_bbox(
        img, ld, cx, cy, W, H, variant, n_side, stroke, ink, rng,
    )
    k_pins = [all_pins[i][0] for i in key_indices]
    k_dirs = [all_pins[i][1] for i in key_indices]
    extra_pins = [(*all_pins[i][0], all_pins[i][1]) for i in range(len(all_pins)) if i not in key_indices]
    body_poly = [ld.pt(-hw, -hh), ld.pt(hw, -hh), ld.pt(hw, hh), ld.pt(-hw, hh)]
    return PlacedSymbol(
        "ic", bx1, by1, bx2, by2, k_pins, k_dirs,
        extra_pins=extra_pins, ic_pin_anns=ic_pin_anns, orient="H" if horiz else "V", body_poly=body_poly,
    )


def render_crystal(
    img: np.ndarray,
    cx: float,
    cy: float,
    style: str,
    stroke: int,
    ink: Tuple[int, int, int],
    rng: random.Random,
    *,
    terminals: Optional[int] = None,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    """
    Render authentic vintage schematic piezo crystal oscillators & ceramic filters
    across all 4 rotations (`R0/R90/R180/R270`):
      - 2-pin quartz crystal (`T103` style): 2 parallel electrode bars flanking a
        hollow piezo rectangle + 2 axial leads -> emits 2 visible keypoints `(p0, p1)`.
      - 3-pin ceramic crystal filter / resonator (`Z101 10.7MM` style): 2 split
        electrode bars on one side + wide hollow piezo rectangle + 1 center T electrode
        bar on the opposite side -> emits 3 visible keypoints `(p0, p1, gnd)`.
    """
    n_terms = terminals if terminals in (2, 3) else rng.choice([2, 3])
    rot = int(rot_deg) % 360 if rot_deg is not None else rng.choice([0, 90, 180, 270])
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    t_bar = max(2, stroke + (1 if rng.random() < 0.45 else 0))
    t_rect = max(2, stroke)

    if n_terms == 2:
        # Canonical R0 is vertical (p0 top, p1 bottom); R90/R270 is horizontal (`T103` style!)
        slab_w = rng.uniform(22.0, 34.0)
        slab_h = rng.uniform(12.0, 20.0)
        gap = rng.uniform(4.5, 7.5)
        bar_len = slab_w + rng.uniform(4.0, 10.0)
        stub = rng.uniform(6.0, 11.0)
        y_bar = slab_h * 0.5 + gap
        y_pin = y_bar + stub

        # Optional authentic vintage halftone stipple band passing across crystal body (like `T103`!)
        if rng.random() < 0.42:
            hb_x1, hb_y1, hb_x2, hb_y2 = ld.box_from_local(-bar_len * 0.45, -y_pin - 6, bar_len * 0.45, y_pin + 6)
            _draw_local_halftone_band(img, hb_x1, hb_y1, hb_x2, hb_y2, rng, red_tint=(rng.random() < 0.35))

        # Hollow piezo rectangle (filled white or showing halftone behind)
        if rng.random() < 0.55:
            ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=(255, 255, 255))
        else:
            ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=None)

        # Parallel electrode plates + axial lead stubs
        ld.line(-bar_len * 0.5, -y_bar, bar_len * 0.5, -y_bar, thickness=t_bar)
        ld.line(-bar_len * 0.5, +y_bar, bar_len * 0.5, +y_bar, thickness=t_bar)
        ld.line(0.0, -y_pin, 0.0, -y_bar, thickness=stroke)
        ld.line(0.0, +y_bar, 0.0, +y_pin, thickness=stroke)

        bx1, by1, bx2, by2 = ld.box_from_local(-bar_len * 0.5 - 3.0, -y_pin - 2.0, bar_len * 0.5 + 3.0, y_pin + 2.0)
        p0 = ld.pt(0.0, -y_pin)
        p1 = ld.pt(0.0, +y_pin)
        dirs = [ld.vec(0.0, -1.0), ld.vec(0.0, 1.0)]
        orient = "V" if rot in (0, 180) else "H"
        return PlacedSymbol("crystal", bx1, by1, bx2, by2, [p0, p1], dirs, label_hint="crystal_2pin", orient=orient)

    # 3-pin ceramic crystal filter / resonator (`Z101 10.7MM` style!)
    # Canonical R0: 2 split bars on TOP (p0 left, p1 right), wide hollow rect in middle, 1 center T bar on BOTTOM (gnd)
    slab_w = rng.uniform(44.0, 68.0)
    slab_h = rng.uniform(14.0, 22.0)
    gap = rng.uniform(4.5, 8.0)
    stub_top = rng.uniform(7.0, 13.0)
    stub_bot = rng.uniform(10.0, 16.0)
    y_bar_top = -(slab_h * 0.5 + gap)
    y_bar_bot = +(slab_h * 0.5 + gap)
    y_pin_top = y_bar_top - stub_top
    y_pin_bot = y_bar_bot + stub_bot
    x_p0 = -slab_w * 0.33
    x_p1 = +slab_w * 0.33

    # Optional red/black halftone signal-path stipple band along the split top leads (just like `Z101 10.7MM`!)
    if rng.random() < 0.48:
        hb1 = ld.box_from_local(-slab_w * 0.78, y_pin_top - 4.0, -slab_w * 0.24, y_bar_top - 1.0)
        hb2 = ld.box_from_local(+slab_w * 0.24, y_pin_top - 4.0, +slab_w * 0.78, y_bar_top - 1.0)
        is_red = rng.random() < 0.55
        _draw_local_halftone_band(img, *hb1, rng, red_tint=is_red)
        _draw_local_halftone_band(img, *hb2, rng, red_tint=is_red)

    # Hollow piezo slab
    ld.rect(-slab_w * 0.5, -slab_h * 0.5, slab_w * 0.5, slab_h * 0.5, thickness=t_rect, fill=(255, 255, 255))

    # Split top electrode bars + top leads
    ld.line(-slab_w * 0.52, y_bar_top, -slab_w * 0.14, y_bar_top, thickness=t_bar)
    ld.line(+slab_w * 0.14, y_bar_top, +slab_w * 0.52, y_bar_top, thickness=t_bar)
    ld.line(x_p0, y_pin_top, x_p0, y_bar_top, thickness=stroke)
    ld.line(x_p1, y_pin_top, x_p1, y_bar_top, thickness=stroke)

    # Bottom center electrode bar + ground stem ('T')
    ld.line(-slab_w * 0.28, y_bar_bot, +slab_w * 0.28, y_bar_bot, thickness=t_bar)
    ld.line(0.0, y_bar_bot, 0.0, y_pin_bot, thickness=stroke)

    bx1, by1, bx2, by2 = ld.box_from_local(-slab_w * 0.55 - 3.0, y_pin_top - 2.0, slab_w * 0.55 + 3.0, y_pin_bot + 2.0)
    p0 = ld.pt(x_p0, y_pin_top)
    p1 = ld.pt(x_p1, y_pin_top)
    p_gnd = ld.pt(0.0, y_pin_bot)
    dirs = [ld.vec(0.0, -1.0), ld.vec(0.0, -1.0), ld.vec(0.0, 1.0)]
    orient = "H" if rot in (0, 180) else "V"
    return PlacedSymbol("crystal", bx1, by1, bx2, by2, [p0, p1, p_gnd], dirs, label_hint="crystal_3pin", orient=orient)


def render_voltage(img, cx, cy, orient, style, stroke, ink, rng: random.Random) -> PlacedSymbol:
    """Voltage source: circle with +/- or AC '~', OR multi-plate DC battery (kp0=pos, kp1=neg)."""
    base_rot = 0 if orient == "H" else 90
    rot = (base_rot + rng.choice([0, 180])) % 360
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=ink)
    variant = rng.choices(["circle_dc", "battery", "circle_ac"], weights=[0.42, 0.43, 0.15])[0]
    t = max(2, stroke)
    stub = 5.0

    body_poly = None
    body_circle = None
    if variant in ("circle_dc", "circle_ac"):
        r = rng.uniform(19.0, 29.0)
        ld.circle(0, 0, r, thickness=t, fill=(255, 255, 255))
        ld.line(-r - stub, 0, -r, 0, thickness=t)
        ld.line(r, 0, r + stub, 0, thickness=t)
        if variant == "circle_dc":
            ld.plus_sign(-r * 0.45, 0, arm=max(4.0, r * 0.22), thickness=max(2, t - 1))
            ld.minus_sign(+r * 0.45, 0, arm=max(4.0, r * 0.22), thickness=max(2, t - 1))
        else:
            # Crisp sine wave '~' inside circle
            spts = []
            for k in range(17):
                u = -1.0 + 2.0 * k / 16.0
                spts.append((u * r * 0.55, math.sin(u * math.pi) * r * 0.32))
            ld.polyline(spts, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-r - stub - 2, -r - 3, r + stub + 2, r + 3)
        p_pos = ld.pt(-r - stub, 0)
        p_neg = ld.pt(r + stub, 0)
        body_circle = (float(cx), float(cy), float(max(4.0, r - 1.0)))
    else:
        # Multi-plate DC battery (1 or 2 cell pairs: long thin '+' plate, short thick '-' plate)
        n_cells = rng.choice([1, 2])
        long_h = rng.uniform(28, 38)
        short_h = long_h * rng.uniform(0.45, 0.56)
        pitch = rng.uniform(7.5, 11.0)
        total_w = pitch * (2 * n_cells - 1)
        x_start = -total_w * 0.5
        for c_idx in range(n_cells):
            xp = x_start + c_idx * 2 * pitch
            xn = xp + pitch
            # Long thin positive plate
            ld.line(xp, -long_h * 0.5, xp, long_h * 0.5, thickness=max(2, t))
            # Short thick negative plate
            ld.line(xn, -short_h * 0.5, xn, short_h * 0.5, thickness=max(4, t + 2))
        ld.line(x_start - stub, 0, x_start, 0, thickness=t)
        ld.line(x_start + total_w, 0, x_start + total_w + stub, 0, thickness=t)
        ld.plus_sign(x_start - 7, -long_h * 0.36, arm=4.5, thickness=max(2, t - 1))
        bx1, by1, bx2, by2 = ld.box_from_local(x_start - stub - 5, -long_h * 0.5 - 4, x_start + total_w + stub + 3, long_h * 0.5 + 4)
        p_pos = ld.pt(x_start - stub, 0)
        p_neg = ld.pt(x_start + total_w + stub, 0)
        body_poly = [
            ld.pt(x_start - 1.5, -long_h * 0.5),
            ld.pt(x_start + total_w + 1.5, -long_h * 0.5),
            ld.pt(x_start + total_w + 1.5, long_h * 0.5),
            ld.pt(x_start - 1.5, long_h * 0.5),
        ]

    return PlacedSymbol(
        "voltage",
        bx1,
        by1,
        bx2,
        by2,
        [p_pos, p_neg],
        [ld.vec(-1, 0), ld.vec(1, 0)],
        orient=orient,
        body_poly=body_poly,
        body_circle=body_circle,
    )


def render_gnd(
    img,
    cx,
    cy,
    style,
    stroke,
    ink,
    rng: random.Random,
    *,
    rot_deg: Optional[int] = None,
) -> PlacedSymbol:
    """Render ground symbol: Pioneer chassis-rake (////), classic 3-bar earth, or triangle ground.
    kp0 = gnd terminal at top of stem.
    """
    rot = rng.choices([0, 90, 270], weights=[0.90, 0.05, 0.05])[0] if rot_deg is None else (int(rot_deg) % 360)
    gnd_ink = (205, 85, 30) if (style == "yamaha" and rng.random() < 0.25) else ink
    ld = LocalDraw(img, cx, cy, rot_deg=rot, ink=gnd_ink)

    if style == "yamaha":
        variant = rng.choices(["yamaha_comb", "pioneer_rake", "earth_3bar"], weights=[0.80, 0.14, 0.06])[0]
    elif style == "pioneer":
        variant = rng.choices(["pioneer_rake", "earth_3bar", "triangle"], weights=[0.78, 0.16, 0.06])[0]
    elif style == "classic_gif":
        variant = rng.choices(["earth_3bar", "triangle", "pioneer_rake"], weights=[0.62, 0.23, 0.15])[0]
    else:
        variant = rng.choices(["pioneer_rake", "earth_3bar", "triangle"], weights=[0.50, 0.35, 0.15])[0]

    t = max(2, stroke)
    stem_top = -rng.uniform(12.0, 20.0) if variant == "yamaha_comb" else -14.0
    bar_y = 0.0
    ld.line(0, stem_top, 0, bar_y, thickness=t)

    if variant == "yamaha_comb":
        # Compact Yamaha 4-5 tooth chassis ground comb (thick bar + tight short slanted //// teeth)
        w = rng.uniform(18, 28)
        hw = w * 0.5
        ld.line(-hw, bar_y, hw, bar_y, thickness=max(3, t + 1))
        n_teeth = rng.choice([4, 4, 5])
        tooth_h = rng.uniform(6.5, 10.5)
        slant = rng.uniform(3.5, 5.5)
        for tx in np.linspace(-hw + 1.0, hw - 1.0, n_teeth):
            ld.line(tx, bar_y, tx - slant, bar_y + tooth_h, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - slant - 2, stem_top - 2, hw + 3, bar_y + tooth_h + 3)
    elif variant == "pioneer_rake":
        # Authentic Pioneer chassis-rake: thick horizontal bar + 3-4 slanted /// teeth!
        w = rng.uniform(22, 34)
        hw = w * 0.5
        ld.line(-hw, bar_y, hw, bar_y, thickness=max(3, t + 1))
        n_teeth = rng.choice([3, 4])
        tooth_h = rng.uniform(8.5, 13.0)
        slant = rng.uniform(4.5, 7.5)
        for tx in np.linspace(-hw + 2.0, hw - 2.0, n_teeth):
            ld.line(tx, bar_y, tx - slant, bar_y + tooth_h, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-hw - slant - 2, stem_top - 2, hw + 3, bar_y + tooth_h + 3)
    elif variant == "earth_3bar":
        w = rng.uniform(22, 34)
        sp = rng.uniform(4.5, 6.5)
        ld.line(-w * 0.5, bar_y, w * 0.5, bar_y, thickness=max(2, t))
        ld.line(-w * 0.32, bar_y + sp, w * 0.32, bar_y + sp, thickness=max(2, t))
        ld.line(-w * 0.14, bar_y + 2 * sp, w * 0.14, bar_y + 2 * sp, thickness=max(2, t))
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 3, stem_top - 2, w * 0.5 + 3, bar_y + 2 * sp + 4)
    else:
        w = rng.uniform(18, 28)
        th = rng.uniform(13, 19)
        pts = [(-w * 0.5, bar_y), (w * 0.5, bar_y), (0, bar_y + th)]
        if rng.random() < 0.3:
            ld.fill_poly(pts)
        else:
            ld.polyline(pts, thickness=t, closed=True)
        bx1, by1, bx2, by2 = ld.box_from_local(-w * 0.5 - 3, stem_top - 2, w * 0.5 + 3, bar_y + th + 3)

    p0 = ld.pt(0.0, stem_top)
    return PlacedSymbol("gnd", bx1, by1, bx2, by2, [p0], [ld.vec(0, -1)], orient="V")

