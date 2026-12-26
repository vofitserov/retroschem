"""Stage 3 pixel verification of BJT emitter arrowheads and transistor body circles.

Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
For a detected npn/pnp symbol with collector/emitter anchor points (vision keypoints), each
lead is located as the straightest ink ray from its anchor into the body (rays inside the
fitted body circle only, so the circle itself never wins). Along each lead the ink width is
profiled; the arrowhead shows as a widening whose BARBS are the steep edge and whose tip tapers:
  - steep drop going inward  -> barbs on the inner side, tip toward the exit   -> pointing OUT (npn)
  - steep rise going inward  -> barbs on the exit side,  tip toward the base bar -> pointing IN  (pnp)
The lead with the larger arrow mass is the emitter.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element, Pin

Pt = Tuple[float, float]


@dataclass
class ArrowVerdict:
    """Pixel-level BJT emitter arrowhead classification result in stroke-width units."""

    polarity: Optional[str]  # "npn" | "pnp" | None (undecided)
    emitter: Optional[str]   # "C" | "E": which anchor carries the arrow (None if undecided)
    margin: float            # |drop - rise| of the arrow lead, in stroke widths
    masses: Tuple[float, float]  # arrow excess mass on (C anchor, E anchor), in stroke widths


def _fit_ring(ink: np.ndarray, cx: float, cy: float, r: float) -> Optional[Tuple[float, float, float, float]]:
    """Fit a circular transistor body envelope maximizing perimeter ink coverage on a crop.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `ink` boolean crop mask (`work_px` crop coords), initial center `(cx, cy)`, and nominal radius `r` in px.
    Outputs: `(bx, by, br, half_width)` in crop px, or `None` if maximum coverage is below `0.6`.
    """
    h, w = ink.shape
    ang = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    best = None
    for dx in np.linspace(-0.15 * r, 0.15 * r, 7):
        for dy in np.linspace(-0.15 * r, 0.15 * r, 7):
            for rr in np.linspace(0.75 * r, 1.25 * r, 21):
                xs = np.clip(np.round(cx + dx + rr * ca).astype(int), 0, w - 1)
                ys = np.clip(np.round(cy + dy + rr * sa).astype(int), 0, h - 1)
                cov = float(ink[ys, xs].mean())
                if best is None or cov > best[0]:
                    best = (cov, cx + dx, cy + dy, rr)
    if best is None or best[0] < 0.6:
        return None
    _, bx, by, br = best
    hw = 1.0
    for k in np.arange(1.0, 0.25 * r, 1.0):
        on = 0
        for rr in (br - k, br + k):
            xs = np.clip(np.round(bx + rr * ca).astype(int), 0, w - 1)
            ys = np.clip(np.round(by + rr * sa).astype(int), 0, h - 1)
            on += float(ink[ys, xs].mean()) > 0.5
        if on == 0:
            break
        hw = float(k)
    return bx, by, br, hw + 1.0


def _lead_direction(ink: np.ndarray, X: Pt, center: Pt, r: float, ring) -> Pt:
    """Find the unit direction of the straightest interior ink ray from a lead anchor into the body.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `ink` boolean crop mask, anchor `X`, fallback `center`, radius `r` in px, and optional fitted `ring`.
    Outputs: Unit direction vector `(ux, uy)` pointing from `X` inward into the transistor body.
    """
    h, w = ink.shape
    cx, cy = (ring[0], ring[1]) if ring else center
    base = math.atan2(cy - X[1], cx - X[0])
    ss = np.arange(1.0, r, 1.0)
    best = None
    for da in np.linspace(-1.0, 1.0, 51):
        a = base + da
        ux, uy = math.cos(a), math.sin(a)
        px, py = X[0] + ux * ss, X[1] + uy * ss
        if ring:
            idx = np.nonzero(np.hypot(px - ring[0], py - ring[1]) < ring[2] - ring[3] - 1)[0]
            if idx.size < 0.25 * r:
                continue
            idx = idx[: int(0.5 * r)]
        else:
            idx = np.nonzero((ss >= 0.1 * r) & (ss <= 0.6 * r))[0]
        xs = np.clip(np.round(px[idx]).astype(int), 0, w - 1)
        ys = np.clip(np.round(py[idx]).astype(int), 0, h - 1)
        cov = float(ink[ys, xs].mean())
        if best is None or cov > best[0]:
            best = (cov, ux, uy)
    if best is None:
        n = math.hypot(cx - X[0], cy - X[1]) or 1.0
        return (cx - X[0]) / n, (cy - X[1]) / n
    return best[1], best[2]


def _width_profile(ink: np.ndarray, X: Pt, u: Pt, length: float, maxw: int) -> np.ndarray:
    """Sample perpendicular ink stroke widths along a ray marching inward from a lead anchor.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `ink` boolean crop mask, start point `X`, unit vector `u`, march `length` in px, and transverse half-limit `maxw`.
    Outputs: 1D float `np.ndarray` of perpendicular ink widths in px for `s = 0..int(length)`.
    """
    h, w = ink.shape
    ux, uy = u
    nx, ny = -uy, ux

    def on(x: float, y: float) -> bool:
        """Test whether rounded crop pixel `(x, y)` lies in bounds and contains foreground ink.

        Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
        Inputs: Floating-point crop coordinates `x` and `y` in px.
        Outputs: `True` if `(round(x), round(y))` is inside `ink` and foreground, else `False`.
        """
        xi, yi = int(round(x)), int(round(y))
        return 0 <= xi < w and 0 <= yi < h and bool(ink[yi, xi])

    prof = []
    for s in range(int(length) + 1):
        px, py = X[0] + ux * s, X[1] + uy * s
        off = next((o for o in (0, 1, -1, 2, -2) if on(px + nx * o, py + ny * o)), None)
        if off is None:
            prof.append(0)
            continue
        cnt = 1
        for sg in (1, -1):
            k = 1
            while k <= maxw and on(px + nx * (off + sg * k), py + ny * (off + sg * k)):
                cnt += 1
                k += 1
        prof.append(cnt)
    return np.asarray(prof, dtype=float)


def _arrow_on_profile(p: np.ndarray, r: float, s_in: int, stroke: float) -> Tuple[int, float, float]:
    """Classify arrowhead presence, excess mass, and barb-asymmetry direction on one lead width profile.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `p` 1D width profile (exit -> inward), radius `r` in px, interior start index `s_in`, and baseline `stroke` width in px.
    Outputs: `(direction, mass, margin)` with `direction` in `(+1 OUT, -1 IN, 0 none)` and `mass`/`margin` in stroke widths.
    """
    n = len(p)
    thick = p > 2.2 * stroke
    lim = max(3, int(0.22 * r))
    a = s_in
    while s_in == 0 and a < min(lim, n) and (thick[a] or p[a] == 0):
        a += 1
    while a < n and p[a] == 0:
        a += 1
    # the lead ends where the ray loses the ink, or where it runs into the (thick) base bar
    b = next((i for i in range(a + 1, n) if p[i] == 0), n)
    end = b
    while b > max(a, end - lim) and thick[b - 1]:
        b -= 1
    if b < end:
        b = max(a, b - 2)
    core = p[a:b]
    if core.size < 5:
        return 0, 0.0, 0.0
    exc = np.clip(core - 1.5 * stroke, 0, None)
    mass = float(exc.sum()) / stroke
    if mass < 1.0:
        return 0, mass, 0.0
    d = np.diff(np.convolve(core, np.ones(2) / 2.0, mode="valid"))
    rise, drop = float(d.max()), float(-d.min())
    margin = abs(drop - rise) / stroke
    if margin < 0.25:
        return 0, mass, margin
    return (1 if drop > rise else -1), mass, margin


def _crop_ink(gray: np.ndarray, bbox: Tuple[int, int, int, int]):
    """Extract a locally Otsu-binarized dark-ink crop padded around a transistor bounding box.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `gray` grayscale/BGR image in `work_px` and `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: `(ink_mask_or_None, x0, y0)` where `ink_mask` is a boolean crop array and `(x0, y0)` is its `work_px` origin.
    """
    bx, by, bw, bh = bbox
    pad = int(0.5 * max(bw, bh)) + 4
    H, W = gray.shape[:2]
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(W, bx + bw + pad), min(H, by + bh + pad)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 8:
        return None, x0, y0
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, binv = cv2.threshold(crop.astype(np.uint8), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binv > 0, x0, y0


def _crop_and_ring(gray: np.ndarray, bbox: Tuple[int, int, int, int]):
    """Binarize a padded transistor crop and fit its circular body ring in crop coordinates.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `gray` image in `work_px` and `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: `(ink_or_None, x0, y0, ring_local_or_None)` in crop coords with crop origin `(x0, y0)`.
    """
    ink, x0, y0 = _crop_ink(gray, bbox)
    if ink is None:
        return None, x0, y0, None
    bx, by, bw, bh = bbox
    ring = _fit_ring(ink, bx - x0 + 0.5 * bw, by - y0 + 0.5 * bh, 0.5 * float(max(8, min(bw, bh))))
    return ink, x0, y0, ring


def body_ring(gray: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Tuple[float, float, float, float]]:
    """Fit a transistor's circular body envelope and return it in global `work_px` coordinates.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `gray` image in `work_px` and `bbox` `(x, y, w, h)` in `work_px`.
    Outputs: `(cx, cy, R, half_width)` in `work_px`, or `None` if uncircled.
    """
    _, x0, y0, ring = _crop_and_ring(gray, bbox)
    return None if ring is None else (ring[0] + x0, ring[1] + y0, ring[2], ring[3])


def bjt_arrow_verdict(
    gray: np.ndarray,
    bbox: Tuple[int, int, int, int],
    c_pt: Pt,
    e_pt: Pt,
    *,
    _crop_ring: Optional[Tuple[Optional[np.ndarray], int, int, Optional[Tuple[float, float, float, float]]]] = None,
) -> ArrowVerdict:
    """Verify BJT emitter identity and npn/pnp arrowhead polarity from collector and emitter anchors.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `gray` `work_px` image, `bbox`, `c_pt`/`e_pt` `work_px` anchor coords, and optional cached `_crop_ring`.
    Outputs: `ArrowVerdict` containing `polarity`, `emitter`, `margin`, and `(c_mass, e_mass)`.
    """
    ink, x0, y0, ring = _crop_and_ring(gray, bbox) if _crop_ring is None else _crop_ring
    if ink is None:
        return ArrowVerdict(None, None, 0.0, (0.0, 0.0))
    bx, by, bw, bh = bbox
    bx, by = bx - x0, by - y0
    c_pt = (c_pt[0] - x0, c_pt[1] - y0)
    e_pt = (e_pt[0] - x0, e_pt[1] - y0)
    r = ring[2] if ring else 0.5 * float(max(8, min(bw, bh)))
    center = (bx + 0.5 * bw, by + 0.5 * bh)
    profs = []
    for X in (c_pt, e_pt):
        u = _lead_direction(ink, X, center, r, ring)
        p = _width_profile(ink, X, u, 0.95 * r, int(0.4 * r))
        s_in = 0
        if ring:
            for s in range(len(p)):
                if math.hypot(X[0] + u[0] * s - ring[0], X[1] + u[1] * s - ring[1]) < ring[2] - ring[3] - 1:
                    s_in = s
                    break
        profs.append((p, s_in))
    vals = [p[s:][p[s:] > 0] for p, s in profs]
    allnz = np.concatenate(vals) if sum(v.size for v in vals) else np.array([1.0])
    stroke = max(1.0, float(np.percentile(allnz, 20)))
    (dc, mc, gc), (de, me, ge) = (_arrow_on_profile(p, r, s, stroke) for p, s in profs)
    if max(mc, me) < 1.0:
        return ArrowVerdict(None, None, 0.0, (mc, me))
    emitter = "E" if me >= mc else "C"
    d, g = (de, ge) if emitter == "E" else (dc, gc)
    pol = None if d == 0 else ("npn" if d > 0 else "pnp")
    return ArrowVerdict(pol, emitter, g, (mc, me))


def anchor_points(pins: Sequence[Pin], min_conf: float = 0.25) -> Tuple[Optional[Pt], Optional[Pt]]:
    """Extract collector/drain and emitter/source anchor coordinates from vision keypoints.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `pins` `Pin` sequence in `work_px` and minimum keypoint confidence threshold `min_conf`.
    Outputs: `(c_pt_or_None, e_pt_or_None)` in `work_px` matched from `C`/`D` and `E`/`S` pin names.
    """
    c = e = None
    for p in pins:
        if p.x is None or p.y is None:
            continue
        conf = 1.0 if p.conf is None else float(p.conf)
        if conf < min_conf:
            continue
        nm = str(p.name or "").upper()
        if nm in ("C", "D") and c is None:
            c = (float(p.x), float(p.y))
        elif nm in ("E", "S") and e is None:
            e = (float(p.x), float(p.y))
    return c, e


def annotate_transistor_pixels(elements: Sequence[Element], gray: Optional[np.ndarray]) -> None:
    """Annotate fitted body circles and BJT emitter arrowhead verdicts onto transistor elements in place.

    Stage: Stage 3 (Verifiers — BJT Arrowhead & Body Ring).
    Inputs: `elements` sequence of `Element`s and optional `gray` `work_px` image.
    Outputs: None; populates `el.polarity.body_ring` on all transistors and arrow evidence/`vision_type` on `npn`/`pnp`.
    """
    if gray is None:
        return
    for el in elements:
        if el.comp_type not in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "nmos_dg"):
            continue
        bbox = tuple(int(v) for v in el.bbox)
        crop_ring = _crop_and_ring(gray, bbox)
        _, x0, y0, ring_local = crop_ring
        if ring_local is not None:
            el.ensure_polarity().body_ring = [
                round(v, 1) for v in (ring_local[0] + x0, ring_local[1] + y0, ring_local[2], ring_local[3])
            ]
        if el.comp_type not in ("npn", "pnp"):
            continue
        c_pt, e_pt = anchor_points(el.pins)
        if c_pt is None or e_pt is None:
            continue
        v = bjt_arrow_verdict(gray, bbox, c_pt, e_pt, _crop_ring=crop_ring)
        pol = el.ensure_polarity()
        pol.arrow_polarity = v.polarity
        pol.arrow_emitter = v.emitter
        pol.arrow_margin = round(v.margin, 2)
        el.vision_type = el.comp_type
        pol.arrow_anchors = [list(el.bbox), list(c_pt), list(e_pt), [gray.shape[1], gray.shape[0]]]
