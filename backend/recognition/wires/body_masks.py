"""Component body masks, pin exclusion masks, GND validation, and text/bezel blocking masks.

Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
Layer 1a of ``backend.recognition.wires``: constructs compact ``_CroppedMask`` body
exclusion masks, ground validations, 2-pin orientation priors, bezel/OCR masks, and
diagonal rim routing zones across ``work_px`` and ``wire_lattice`` coordinate frames.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken

from .profiles import ComponentWireProfile, get_component_wire_profile, get_element_wire_profile
from .schema import _MaskLike, px_to_lat


# ---------------------------------------------------------------------------
# Element Classification & Mask Geometry Helpers
# ---------------------------------------------------------------------------


def _is_tapped_coil(el: Element) -> bool:
    """Check whether a component element represents a middle-tapped or multi-tap inductor.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element`` with ``comp_type``, optional ``coil`` metadata, and ``pins``).
    Outputs: ``True`` if `el` is ``ind_tapped`` or a coil carrying tap metadata/middle-tap pins.
    """
    if el.comp_type == "ind_tapped":
        return True
    if not get_component_wire_profile(el.comp_type).is_coil:
        return False
    if el.coil is not None and (el.coil.is_tapped_coil or el.coil.coil_taps):
        return True
    return any(
        bool(p.is_middle_tap)
        or str(p.name or "").strip().lower().startswith("tap")
        or str(p.name or "").strip().upper() == "CT"
        for p in (el.pins or ())
    )


def _is_3pin_crystal(el: Element) -> bool:
    """Check whether a crystal element has three terminals (two signal pins plus ground case).

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 crystal ``Element`` with ``crystal_terminals`` and ``pins``).
    Outputs: ``True`` if ``crystal_terminals == 3`` or any pin is named ``"gnd"`` or ``"3"``.
    """
    return (
        int(el.crystal_terminals or 0) == 3
        or any(str(p.name or "").strip().lower() in ("gnd", "3") for p in (el.pins or ()))
    )


_DIAG_TWO_PIN_TYPES = frozenset({"diode", "zener", "cap", "polcap", "varcap"})


def _is_diagonal_element(el: Element) -> bool:
    """Check whether a diode, zener, or capacitor is oriented diagonally (~45 degrees, e.g., rectifier bridge arm).

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element`` with optional ``polarity`` metadata and ``pins`` in ``work_px``).
    Outputs: ``True`` if flagged ``diagonal_bridge_diode`` or its first two pins span diagonally.
    """
    if el.polarity is not None and el.polarity.diagonal_bridge_diode:
        return True
    pts = [(float(p.x), float(p.y)) for p in (el.pins or ()) if p.x is not None and p.y is not None]
    if len(pts) >= 2:
        dx = abs(pts[1][0] - pts[0][0])
        dy = abs(pts[1][1] - pts[0][1])
        if max(dx, dy) >= 10.0 and min(dx, dy) >= 0.35 * max(dx, dy):
            return True
    return False


def _diagonal_lead_axis(
    el: Element,
    solid_bin: Optional[np.ndarray] = None,
    *,
    near_diag_neighbor: bool = False,
) -> Optional[Tuple[float, float]]:
    """Return unit lead-axis vector ``(ux, uy)`` for a ~45-degree diode/capacitor, or ``None``.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element`` in ``work_px``), optional `solid_bin` (2D ``uint8`` ink mask),
        and `near_diag_neighbor` (``True`` when another keypoint-diagonal bridge component lies nearby,
        allowing structure-tensor fallback when one keypoint is slightly noisy).
    Outputs: Unit ``(ux, uy)`` lead direction in ``work_px``, or ``None`` if element is orthogonal.
    """
    if el.comp_type not in _DIAG_TWO_PIN_TYPES:
        return None
    pts = [(float(p.x), float(p.y)) for p in (el.pins or ())[:2] if p.x is not None and p.y is not None]
    if len(pts) >= 2:
        dx = pts[1][0] - pts[0][0]
        dy = pts[1][1] - pts[0][1]
        adx, ady = abs(dx), abs(dy)
        if max(adx, ady) >= 10.0 and min(adx, ady) >= 0.35 * max(adx, ady):
            d = math.hypot(dx, dy)
            return (dx / d, dy / d)

    if near_diag_neighbor and solid_bin is not None:
        bx, by, bw, bh = el.bbox
        if bw >= 16 and bh >= 16 and 0.68 <= (bw / float(bh)) <= 1.48:
            h, w = solid_bin.shape[:2]
            pad = min(4, bw // 6, bh // 6)
            x0, y0 = max(0, bx + pad), max(0, by + pad)
            x1, y1 = min(w, bx + bw - pad), min(h, by + bh - pad)
            if x1 - x0 >= 10 and y1 - y0 >= 10:
                sub = solid_bin[y0:y1, x0:x1].astype(np.float32)
                gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
                energy = float(np.sum(gx * gx + gy * gy))
                if energy > 1e-3:
                    c2 = float(np.sum(gx * gx - gy * gy))
                    s2 = float(np.sum(2.0 * gx * gy))
                    coherence = math.hypot(c2, s2) / energy
                    ang = 0.5 * math.atan2(s2, c2)
                    ang_deg = abs(math.degrees(ang))
                    if 22.0 <= ang_deg <= 68.0 and coherence >= 0.08:
                        return (math.cos(ang), math.sin(ang))
    return None


def _paint_diagonal_two_pin_body(
    el: Element,
    solid_bin: np.ndarray,
    axis_u: Tuple[float, float],
    stroke_w: float,
    pad_stroke: int,
    prof: ComponentWireProfile,
) -> _CroppedMask:
    """Rasterize a tight 45-degree rotated rectangle body mask for a diagonal diode or capacitor.

    Avoids the oversized axis-aligned bbox corners that otherwise swallow inner bridge junctions,
    diagonal leads, and adjacent parallel snubber capacitors.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element``), `solid_bin` (2D ``uint8`` ink mask in ``work_px``),
        `axis_u` (unit lead vector ``(ux, uy)``), `stroke_w`, `pad_stroke`, and `prof`.
    Outputs: Rotated ``_CroppedMask`` tightly covering only the symbol plates/body in ``work_px``.
    """
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    ux, uy = axis_u
    nx, ny = -uy, ux

    vis_pts = _vision_pin_points(el, prof)
    if len(vis_pts) == 2:
        kp_dist = math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1])
        mx = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
        my = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
        # Keep midpoint within the central bbox region if a keypoint was noisy
        if not (bx + 0.2 * bw <= mx <= bx + 0.8 * bw and by + 0.2 * bh <= my <= by + 0.8 * bh):
            mx, my = float(el.cx), float(el.cy)
    else:
        kp_dist = 0.0
        mx, my = float(el.cx), float(el.cy)

    min_dim = float(min(bw, bh))
    max_dim = float(max(bw, bh))
    is_cap = prof.body_shape == "capacitor"
    if is_cap:
        # Cover both parallel plates tightly while keeping the diagonal leads and inner bridge dots open
        base_u = max(6.5, 0.22 * max_dim)
        half_u = min(base_u, 0.40 * kp_dist) if kp_dist >= 14.0 else base_u
        half_u = max(6.0, half_u + max(1.0, 0.35 * stroke_w))
        half_n = max(8.0, min(0.38 * min_dim + 1.5, 0.44 * max_dim))
    else:
        # Cover diode triangle + cathode bar tightly while leaving empty bbox corners free
        base_u = max(8.0, 0.32 * math.hypot(bw, bh))
        half_u = min(base_u, 0.46 * kp_dist) if kp_dist >= 14.0 else base_u
        half_u = max(7.5, half_u + max(1.0, 0.30 * stroke_w))
        half_n = max(8.0, min(0.32 * min_dim + pad_stroke, 0.42 * max_dim))

    corners = np.array(
        [
            [mx - half_u * ux - half_n * nx, my - half_u * uy - half_n * ny],
            [mx + half_u * ux - half_n * nx, my + half_u * uy - half_n * ny],
            [mx + half_u * ux + half_n * nx, my + half_u * uy + half_n * ny],
            [mx - half_u * ux + half_n * nx, my - half_u * uy + half_n * ny],
        ],
        dtype=np.float32,
    )
    x0 = max(0, int(math.floor(float(np.min(corners[:, 0])))))
    y0 = max(0, int(math.floor(float(np.min(corners[:, 1])))))
    x1 = min(w, int(math.ceil(float(np.max(corners[:, 0])))) + 1)
    y1 = min(h, int(math.ceil(float(np.max(corners[:, 1])))) + 1)
    if x1 <= x0 or y1 <= y0:
        return _CroppedMask.empty(h, w)
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    poly = np.round(corners - np.array([[x0, y0]], dtype=np.float32)).astype(np.int32)
    cv2.fillConvexPoly(crop, poly, 255)
    return _CroppedMask(h, w, x0, y0, crop)


def _fill_small_pinholes(binary: np.ndarray, max_area: int = 10) -> np.ndarray:
    """Fill tiny 4-connected white scan pinholes trapped inside dark strokes and junction dots.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Analytical Cost).
    Inputs: `binary` (2D ``uint8`` binary foreground mask in ``work_px``), `max_area` (maximum
        enclosed hole pixel area, also capped at 5x5 ``work_px`` bbox).
    Outputs: Copy of `binary` (``uint8`` in ``work_px``) with qualifying small holes set to 255.
    """
    inv = cv2.bitwise_not(binary)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_lbl <= 2:
        return binary.copy()
    small_ids = [
        i
        for i in range(1, n_lbl)
        if int(stats[i, cv2.CC_STAT_AREA]) <= max_area
        and int(stats[i, cv2.CC_STAT_WIDTH]) <= 5
        and int(stats[i, cv2.CC_STAT_HEIGHT]) <= 5
    ]
    if not small_ids:
        return binary.copy()
    out = binary.copy()
    lut = np.zeros(n_lbl, dtype=np.bool_)
    lut[small_ids] = True
    out[lut[labels]] = 255
    return out


def _line_hits_mask(
    mask: np.ndarray, x1: float, y1: float, x2: float, y2: float, pad: int = 0
) -> bool:
    """Test whether a sampled line segment intersects any non-zero pixel in a 2D mask.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `mask` (2D numeric mask in ``work_px``), `x1`, `y1`, `x2`, `y2` (segment endpoints
        in ``work_px``), `pad` (optional half-width box radius in ``work_px`` around each sample).
    Outputs: ``True`` if any linearly sampled point (up to 64 samples) hits non-zero `mask`.
    """
    h, w = mask.shape
    length = math.hypot(x2 - x1, y2 - y1)
    n = max(3, min(64, int(round(length)) + 1))
    xs = np.linspace(x1, x2, n)
    ys = np.linspace(y1, y2, n)
    for xf, yf in zip(xs, ys):
        xi, yi = int(round(xf)), int(round(yf))
        if xi < 0 or xi >= w or yi < 0 or yi >= h:
            continue
        if pad <= 0:
            if mask[yi, xi] > 0:
                return True
        else:
            if np.any(
                mask[max(0, yi - pad) : min(h, yi + pad + 1), max(0, xi - pad) : min(w, xi + pad + 1)] > 0
            ):
                return True
    return False


# ---------------------------------------------------------------------------
# Ground Validation & 2-Pin Orientation Inference
# ---------------------------------------------------------------------------


def _gnd_anchor_px(g: Element) -> Tuple[int, int]:
    """Compute the pixel anchor where a ground symbol attaches to its incoming wire.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Terminal Seeding).
    Inputs: `g` (Stage 3 ground ``Element`` in ``work_px``).
    Outputs: Integer ``(tx, ty)`` anchor in ``work_px`` from its ``"gnd"``/top pin, else bbox top center.
    """
    pin = next((p for p in g.pins if p.name == "gnd" or p.side == "T"), None)
    if pin is None and g.pins:
        pin = g.pins[0]
    tx = int(round(float(pin.x))) if (pin is not None and pin.x is not None) else int(round(g.cx))
    ty = int(round(float(pin.y))) if (pin is not None and pin.y is not None) else g.bbox[1]
    return tx, ty


def _is_valid_gnd_element(
    el: Element,
    solid_bin: np.ndarray,
    non_gnd_elements: List[Element],
) -> bool:
    """Validate a candidate ground symbol by rejecting overlapping or wire-less false positives.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (candidate ground ``Element`` in ``work_px``), `solid_bin` (2D ``uint8`` ink mask
        in ``work_px``), `non_gnd_elements` (other Stage 3 component elements in ``work_px``).
    Outputs: ``True`` if `el` has < 35% bbox overlap with other components and sufficient incoming lead ink.
    """
    bx, by, bw, bh = el.bbox
    ev = el.vector_evidence or {}
    is_vision = ev.get("source") == "vision" or any(p.source == "vision" for p in el.pins)

    el_area = max(1, bw * bh)
    for other in non_gnd_elements:
        ox, oy, ow, oh = other.bbox
        ix0, iy0 = max(bx, ox), max(by, oy)
        ix1, iy1 = min(bx + bw, ox + ow), min(by + bh, oy + oh)
        if ix1 > ix0 and iy1 > iy0:
            inter = (ix1 - ix0) * (iy1 - iy0)
            if inter / float(el_area) >= 0.35:
                return False

    h, w = solid_bin.shape
    pin = next((p for p in el.pins if p.name == "gnd" or p.side == "T"), None)
    if pin is None and el.pins:
        pin = el.pins[0]
    tx = int(round(float(pin.x))) if (pin is not None and pin.x is not None) else int(round(el.cx))
    ty = int(round(float(pin.y))) if (pin is not None and pin.y is not None) else by
    side = (pin.side if pin is not None else "T") or "T"

    def _lead_cov(dx0: int, dx1: int, dy0: int, dy1: int, axis: int) -> float:
        """Compute directional ink coverage in a rectangular probe window relative to ``(tx, ty)``.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `dx0`, `dx1`, `dy0`, `dy1` (pixel offsets from `(tx, ty)` in ``work_px``),
            `axis` (reduction axis 0 for H probe, 1 for V probe).
        Outputs: Fraction in ``[0.0, 1.0]`` of probe slices containing ink in `solid_bin`.
        """
        xa, xb = max(0, min(w, tx + dx0)), max(0, min(w, tx + dx1))
        ya, yb = max(0, min(h, ty + dy0)), max(0, min(h, ty + dy1))
        if xb <= xa or yb <= ya:
            return 0.0
        band = solid_bin[ya:yb, xa:xb] > 0
        return float(np.mean(np.any(band, axis=axis))) if band.size > 0 else 0.0

    if side == "B":
        cov = _lead_cov(-4, 5, 1, 15, 1)
    elif side == "L":
        cov = _lead_cov(-15, -1, -4, 5, 0)
    elif side == "R":
        cov = _lead_cov(1, 15, -4, 5, 0)
    else:
        cov = _lead_cov(-5, 6, -15, -1, 1)

    if cov >= (0.45 if is_vision else 0.60):
        return True

    if is_vision and el.confidence >= 0.45:
        y0, y1 = max(0, by - 14), max(0, by)
        x0, x1 = max(0, bx + max(0, bw // 4)), min(w, bx + bw - max(0, bw // 4))
        if y1 > y0 and x1 > x0:
            band = solid_bin[y0:y1, x0:x1] > 0
            if band.size > 0 and float(np.mean(np.any(band, axis=1))) >= 0.45:
                return True
    return False


def _infer_2pin_is_horiz(el: Element, solid_bin: np.ndarray) -> bool:
    """Infer whether a 2-terminal component's leads exit horizontally (L/R) or vertically (T/B).

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 2-pin ``Element`` in ``work_px``), `solid_bin` (2D ``uint8`` ink mask
        in ``work_px``).
    Outputs: ``True`` for horizontal (L/R) lead axis, ``False`` for vertical (T/B), fusing
        keypoint separation, external ink probes, port sides, and rotation fallback.
    """
    h, w = solid_bin.shape
    bx, by, bw, bh = el.bbox
    cx, cy = int(round(el.cx)), int(round(el.cy))
    win = max(3, min(7, min(bw, bh) // 3))

    def _probe(x0: int, x1: int, y0: int, y1: int, axis: int) -> float:
        """Compute directional ink coverage inside a clamped ``work_px`` probe rectangle.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `x0`, `x1`, `y0`, `y1` (probe rectangle bounds in ``work_px``),
            `axis` (0 to measure horizontal coverage, 1 for vertical coverage).
        Outputs: Float ink coverage fraction in ``[0.0, 1.0]``.
        """
        xa, xb = max(0, min(w, x0)), max(0, min(w, x1))
        ya, yb = max(0, min(h, y0)), max(0, min(h, y1))
        if xb <= xa or yb <= ya:
            return 0.0
        sub = solid_bin[ya:yb, xa:xb] > 0
        return float(np.mean(np.any(sub, axis=axis))) if sub.size > 0 else 0.0

    lr_score = _probe(bx - 10, bx - 2, cy - win, cy + win + 1, 0) + _probe(
        bx + bw + 2, bx + bw + 10, cy - win, cy + win + 1, 0
    )
    tb_score = _probe(cx - win, cx + win + 1, by - 10, by - 2, 1) + _probe(
        cx - win, cx + win + 1, by + bh + 2, by + bh + 10, 1
    )

    prof = get_component_wire_profile(el.comp_type)
    if prof.use_end_pins_for_orientation:
        end_pts = [
            (float(p.x), float(p.y))
            for p in (el.pins or ())
            if str(p.name or "").lower() in ("p0", "p1", "1", "2") and p.x is not None and p.y is not None
        ]
        if len(end_pts) == 2:
            dx = abs(end_pts[1][0] - end_pts[0][0])
            dy = abs(end_pts[1][1] - end_pts[0][1])
            min_sep = max(prof.kp_orient_min_sep_px, prof.kp_orient_min_sep_frac * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy
    vis_pins = [p for p in el.pins if p.source == "vision" and p.x is not None and p.y is not None]
    cand_pins = vis_pins if len(vis_pins) == 2 else (el.pins if len(el.pins) == 2 else [])
    if len(cand_pins) == 2:
        pts = [(float(p.x), float(p.y)) for p in cand_pins if p.x is not None and p.y is not None]
        if len(pts) == 2:
            dx = abs(pts[1][0] - pts[0][0])
            dy = abs(pts[1][1] - pts[0][1])
            min_sep = max(12.0, 0.42 * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy

    if abs(lr_score - tb_score) >= 0.35:
        return lr_score > tb_score

    port_sides = {p.side for p in el.pins if p.side in ("L", "R", "T", "B")}
    has_lr_pair = ("L" in port_sides) and ("R" in port_sides)
    has_tb_pair = ("T" in port_sides) and ("B" in port_sides)
    if has_lr_pair and not has_tb_pair:
        return True
    if has_tb_pair and not has_lr_pair:
        return False
    lr_cnt = sum(1 for p in el.pins if p.side in ("L", "R"))
    tb_cnt = sum(1 for p in el.pins if p.side in ("T", "B"))
    if lr_cnt > 0 and tb_cnt == 0:
        return True
    if tb_cnt > 0 and lr_cnt == 0:
        return False

    return (el.rotation or "R0").upper() in ("R90", "R270")


# ---------------------------------------------------------------------------
# Compact Cropped Mask & Component Body Painters
# ---------------------------------------------------------------------------


class _CroppedMask:
    """Compact bbox-cropped ``uint8`` mask emulating a full ``(H, W)`` ``work_px`` NumPy array.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Terminal Seeding).
    Stores only the active ``(y1 - y0, x1 - x0)`` sub-crop to keep per-component mask
    memory ``O(sum(bbox_area))`` while supporting full-image slicing, indexing, and reductions.
    """

    __slots__ = ("h", "w", "x0", "y0", "x1", "y1", "crop")

    def __init__(self, h: int, w: int, x0: int, y0: int, crop: np.ndarray) -> None:
        """Initialize a cropped mask embedded inside a full ``(h, w)`` ``work_px`` canvas.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `h`, `w` (canvas dimensions in ``work_px``), `x0`, `y0` (crop top-left in ``work_px``),
            `crop` (2D mask array converted to ``uint8`` if non-empty).
        Outputs: Initializes bounding coordinates and ``uint8`` crop storage in-place.
        """
        self.h = int(h)
        self.w = int(w)
        if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
            self.x0 = 0
            self.y0 = 0
            self.x1 = 0
            self.y1 = 0
            self.crop = np.empty((0, 0), dtype=np.uint8)
        else:
            ch, cw = crop.shape[:2]
            self.x0 = int(x0)
            self.y0 = int(y0)
            self.x1 = int(x0) + int(cw)
            self.y1 = int(y0) + int(ch)
            self.crop = crop if crop.dtype == np.uint8 else crop.astype(np.uint8, copy=False)

    @classmethod
    def empty(cls, h: int, w: int) -> "_CroppedMask":
        """Construct an all-zero cropped mask with virtual canvas dimensions ``(h, w)``.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `h`, `w` (virtual canvas size in ``work_px``).
        Outputs: Empty ``_CroppedMask`` with a ``(0, 0)`` backing buffer.
        """
        return cls(h, w, 0, 0, np.empty((0, 0), dtype=np.uint8))

    @classmethod
    def from_rect(cls, h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> "_CroppedMask":
        """Construct a solid filled rectangular ``_CroppedMask`` clipped to ``(h, w)``.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `h`, `w` (canvas size in ``work_px``), `x0`, `y0`, `x1`, `y1` (rectangle bounds in ``work_px``).
        Outputs: ``_CroppedMask`` filled with 255 inside the clipped rectangle, or empty if degenerate.
        """
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(int(w), int(x1)), min(int(h), int(y1))
        if cx1 <= cx0 or cy1 <= cy0:
            return cls.empty(h, w)
        return cls(h, w, cx0, cy0, np.full((cy1 - cy0, cx1 - cx0), 255, dtype=np.uint8))

    @property
    def shape(self) -> Tuple[int, int]:
        """Return virtual full-image shape ``(h, w)`` in ``work_px``.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: ``Tuple[int, int]`` ``(self.h, self.w)``.
        """
        return (self.h, self.w)

    @property
    def ndim(self) -> int:
        """Return array dimensionality (always 2).

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: Integer ``2``.
        """
        return 2

    @property
    def dtype(self) -> np.dtype:
        """Return NumPy data type of mask pixels (``uint8``).

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: ``np.dtype(np.uint8)``.
        """
        return np.dtype(np.uint8)

    @property
    def size(self) -> int:
        """Return virtual full-image element count ``h * w``.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: Integer pixel count ``self.h * self.w``.
        """
        return self.h * self.w

    @property
    def nbytes(self) -> int:
        """Return actual backing byte footprint of the cropped storage array.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: Integer byte size ``int(self.crop.nbytes)``.
        """
        return int(self.crop.nbytes)

    def stamp_or(self, dst: np.ndarray) -> None:
        """Bitwise-OR this cropped mask into a full-image ``uint8`` destination buffer.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `dst` (2D ``(h, w)`` ``uint8`` array in ``work_px``).
        Outputs: None; mutates `dst` in-place within ``[y0:y1, x0:x1]``.
        """
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1] = cv2.bitwise_or(
                dst[self.y0 : self.y1, self.x0 : self.x1], self.crop
            )

    def stamp_value(self, dst: np.ndarray, value: int) -> None:
        """Write a scalar label value into a full-image array wherever this mask is non-zero.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `dst` (2D ``(h, w)`` integer array in ``work_px``), `value` (scalar label to write).
        Outputs: None; mutates `dst` in-place on foreground pixels of the crop.
        """
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1][self.crop > 0] = value

    def to_dense(self) -> np.ndarray:
        """Materialize a full-resolution ``(h, w)`` dense ``uint8`` array from the crop.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: None.
        Outputs: Dense 2D ``(h, w)`` ``uint8`` array in ``work_px``.
        """
        out = np.zeros((self.h, self.w), dtype=np.uint8)
        if self.crop.size:
            out[self.y0 : self.y1, self.x0 : self.x1] = self.crop
        return out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        """Implement the NumPy array protocol by materializing a dense ``(h, w)`` array.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `dtype` (optional target NumPy dtype), `copy` (unused NumPy protocol arg).
        Outputs: Dense 2D NumPy array in ``work_px`` cast to `dtype` if provided.
        """
        arr = self.to_dense()
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        """Fast-path ``np.count_nonzero`` and ``np.any`` directly on the crop without densifying.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `func` (NumPy callable), `types`, `args`, `kwargs` (NumPy dispatch arguments).
        Outputs: Exact scalar count/bool for global reductions, or ``NotImplemented`` to fall back.
        """
        if func is np.count_nonzero and len(args) >= 1 and args[0] is self:
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            keepdims = args[2] if len(args) > 2 else kwargs.get("keepdims", False)
            if axis is None and not keepdims:
                return int(np.count_nonzero(self.crop))
        if func is np.any and len(args) >= 1 and args[0] is self:
            axis = args[1] if len(args) > 1 else kwargs.get("axis", None)
            out = kwargs.get("out", None)
            keepdims = kwargs.get("keepdims", False)
            where = kwargs.get("where", True)
            if axis is None and out is None and not keepdims and where is True:
                return bool(np.any(self.crop))
        return NotImplemented

    def __getitem__(self, key: Any) -> Any:
        """Support ``work_px`` scalar ``[y, x]`` and unit-step ``[y0:y1, x0:x1]`` slicing without full densification.

        Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
        Inputs: `key` (2D integer pair, 2D slice pair, or general NumPy index expression).
        Outputs: ``np.uint8`` pixel value or cropped/dense ``np.ndarray`` slice (raises ``IndexError`` out of bounds).
        """
        if isinstance(key, tuple) and len(key) == 2:
            ky, kx = key
            if isinstance(ky, (int, np.integer)) and isinstance(kx, (int, np.integer)):
                yi = int(ky) + self.h if int(ky) < 0 else int(ky)
                xi = int(kx) + self.w if int(kx) < 0 else int(kx)
                if not (0 <= yi < self.h and 0 <= xi < self.w):
                    raise IndexError(f"index ({ky}, {kx}) out of bounds for shape {(self.h, self.w)}")
                if self.y0 <= yi < self.y1 and self.x0 <= xi < self.x1:
                    return self.crop[yi - self.y0, xi - self.x0]
                return np.uint8(0)
            if isinstance(ky, slice) and isinstance(kx, slice):
                ry0, ry1, sy = ky.indices(self.h)
                rx0, rx1, sx = kx.indices(self.w)
                if sy == 1 and sx == 1:
                    oh = max(0, ry1 - ry0)
                    ow = max(0, rx1 - rx0)
                    out = np.zeros((oh, ow), dtype=np.uint8)
                    if self.crop.size and oh > 0 and ow > 0:
                        iy0 = max(ry0, self.y0)
                        iy1 = min(ry1, self.y1)
                        ix0 = max(rx0, self.x0)
                        ix1 = min(rx1, self.x1)
                        if iy1 > iy0 and ix1 > ix0:
                            out[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = self.crop[
                                iy0 - self.y0 : iy1 - self.y0, ix0 - self.x0 : ix1 - self.x0
                            ]
                    return out
        return self.to_dense()[key]


def _find_plate_thin_neck_edge(
    solid_bin: np.ndarray,
    is_horiz: bool,
    mid: int,
    limit: int,
    step: int,
    perp_a: int,
    perp_b: int,
    perp_thr: int,
    neck_thr: int,
) -> Optional[int]:
    """Locate the outermost plate row/column before a thin single-wire lead neck.

    Prevents capacitor body masks and `_expand_plate_edges` from jumping past a thin
    exiting lead and swallowing an adjacent junction dot or perpendicular T-wire.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `solid_bin` (``uint8`` in ``work_px``), `is_horiz`, axial walk bounds `mid` -> `limit`
        by `step` (`-1` or `+1`), transverse slice `[perp_a, perp_b)`, plate width `perp_thr`,
        and thin-lead ceiling `neck_thr`.
    Outputs: Outermost plate coordinate `int` if a wide plate cleanly narrows to a thin lead neck
        before `limit`, otherwise ``None``.
    """
    if neck_thr >= perp_thr or step == 0:
        return None
    saw_plate = False
    last_plate = mid
    for pos in range(mid, limit, step):
        strip = solid_bin[perp_a:perp_b, pos] if is_horiz else solid_bin[pos, perp_a:perp_b]
        idxs = np.nonzero(strip > 0)[0]
        cnt = int(idxs.size)
        span = int(idxs[-1] - idxs[0] + 1) if cnt > 0 else 0
        if cnt >= perp_thr and span >= perp_thr:
            saw_plate = True
            last_plate = pos
        elif saw_plate and 0 < cnt <= neck_thr and span <= neck_thr:
            return last_plate
    return None


def _expand_plate_edges(
    solid_bin: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    bx: int,
    by: int,
    bw: int,
    bh: int,
    is_horiz: bool,
    max_ext: int,
    *,
    stroke_w: float = 0.0,
    pad_stroke: int = 2,
    trim_at_thin_neck: bool = False,
) -> Tuple[int, int, int, int]:
    """Expand an axial body rectangle outward to absorb thick capacitor or diode plate bars.

    When `trim_at_thin_neck` is True (non-variable capacitors), any side where an interior
    plate has already narrowed to a thin single-wire lead neck is clamped right outside the
    plate instead of expanding onward into adjacent junction dots or T-wires.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `solid_bin` (2D ``uint8`` ink mask in ``work_px``), initial rectangle ``(x0, x1, y0, y1)``
        and bbox ``(bx, by, bw, bh)`` in ``work_px``, `is_horiz` (lead axis), `max_ext` (max outward pixels),
        optional `stroke_w`, `pad_stroke`, and `trim_at_thin_neck`.
    Outputs: Updated ``(x0, x1, y0, y1)`` rectangle bounds in ``work_px``.
    """
    h, w = solid_bin.shape
    expand_lo = True
    expand_hi = True
    if is_horiz:
        perp_thr = max(9, int(round(bh * 0.42)))
        ya_p, yb_p = max(0, by - 2), min(h, by + bh + 2)
        if trim_at_thin_neck and bw >= 12 and stroke_w > 0.0:
            neck_thr = min(perp_thr - 1, max(8, int(round(stroke_w * 2.2))))
            mid_x = max(0, min(w - 1, bx + bw // 2))
            pad_cap = min(2, max(1, pad_stroke))
            neg_edge = _find_plate_thin_neck_edge(
                solid_bin, True, mid_x, max(0, x0) - 1, -1, ya_p, yb_p, perp_thr, neck_thr
            )
            if neg_edge is not None:
                x0 = max(x0, neg_edge - pad_cap)
                expand_lo = False
            pos_edge = _find_plate_thin_neck_edge(
                solid_bin, True, mid_x, min(w, x1), 1, ya_p, yb_p, perp_thr, neck_thr
            )
            if pos_edge is not None:
                x1 = min(x1, pos_edge + 1 + pad_cap)
                expand_hi = False
        if expand_lo:
            for _ in range(max_ext):
                if 0 <= x0 - 1 < w:
                    ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x0 - 1] > 0)[0]
                    if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                        x0 -= 1
                        continue
                break
        if expand_hi:
            for _ in range(max_ext):
                if 0 <= x1 < w:
                    ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x1] > 0)[0]
                    if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                        x1 += 1
                        continue
                break
    else:
        perp_thr = max(9, int(round(bw * 0.42)))
        xa_p, xb_p = max(0, bx - 2), min(w, bx + bw + 2)
        if trim_at_thin_neck and bh >= 12 and stroke_w > 0.0:
            neck_thr = min(perp_thr - 1, max(8, int(round(stroke_w * 2.2))))
            mid_y = max(0, min(h - 1, by + bh // 2))
            pad_cap = min(2, max(1, pad_stroke))
            neg_edge = _find_plate_thin_neck_edge(
                solid_bin, False, mid_y, max(0, y0) - 1, -1, xa_p, xb_p, perp_thr, neck_thr
            )
            if neg_edge is not None:
                y0 = max(y0, neg_edge - pad_cap)
                expand_lo = False
            pos_edge = _find_plate_thin_neck_edge(
                solid_bin, False, mid_y, min(h, y1), 1, xa_p, xb_p, perp_thr, neck_thr
            )
            if pos_edge is not None:
                y1 = min(y1, pos_edge + 1 + pad_cap)
                expand_hi = False
        if expand_lo:
            for _ in range(max_ext):
                if 0 <= y0 - 1 < h:
                    xs_ink = np.nonzero(solid_bin[y0 - 1, xa_p:xb_p] > 0)[0]
                    if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                        y0 -= 1
                        continue
                break
        if expand_hi:
            for _ in range(max_ext):
                if 0 <= y1 < h:
                    xs_ink = np.nonzero(solid_bin[y1, xa_p:xb_p] > 0)[0]
                    if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                        y1 += 1
                        continue
                break
    return x0, x1, y0, y1


def _ic_pin_badges_bounds(el: Element, h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    """Compute the clipped bounding rectangle enclosing all circled IC pin badges on an element.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 IC/opamp ``Element`` with optional ``ic.ic_pins``), `h`, `w` (image size in ``work_px``).
    Outputs: Clipped ``(x0, y0, x1, y1)`` bounds in ``work_px``, or ``None`` if no badges exist.
    """
    bx0, by0, bx1, by1 = w, h, 0, 0
    found = False
    for pin_p in ((el.ic.ic_pins if el.ic is not None else None) or ()):
        br = float(pin_p.badge_radius or 0.0)
        if br > 0.0 and pin_p.x is not None and pin_p.y is not None:
            cx_b = int(round(float(pin_p.x)))
            cy_b = int(round(float(pin_p.y)))
            rad_b = int(round(br + 2.0))
            bx0 = min(bx0, max(0, cx_b - rad_b - 1))
            by0 = min(by0, max(0, cy_b - rad_b - 1))
            bx1 = max(bx1, min(w, cx_b + rad_b + 2))
            by1 = max(by1, min(h, cy_b + rad_b + 2))
            found = True
    if not found or bx1 <= bx0 or by1 <= by0:
        return None
    return (bx0, by0, bx1, by1)


def _paint_ic_pin_badges(m: np.ndarray, el: Element, *, x_off: int = 0, y_off: int = 0) -> None:
    """Draw filled circles over an IC element's circled pin badges so badge rings never short pins.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `m` (2D ``uint8`` target mask crop in ``work_px``), `el` (Stage 3 ``Element``),
        `x_off`, `y_off` (crop top-left offset in ``work_px``).
    Outputs: None; paints filled 255 circles into `m` in-place.
    """
    for pin_p in ((el.ic.ic_pins if el.ic is not None else None) or ()):
        br = float(pin_p.badge_radius or 0.0)
        if br > 0.0 and pin_p.x is not None and pin_p.y is not None:
            cv2.circle(
                m,
                (int(round(float(pin_p.x))) - x_off, int(round(float(pin_p.y))) - y_off),
                int(round(br + 2.0)),
                255,
                -1,
            )


def _triangle_body_polygon(el: Element) -> np.ndarray:
    """Construct the 3-vertex polygon for a triangular op-amp or triangular IC body.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 triangular ``Element`` with ``bbox``, ``rotation``, and optional ``ic.tri_vertices`` in ``work_px``).
    Outputs: ``(3, 2)`` ``int32`` vertex array in ``work_px`` (using annotated vertices if present, else bbox/rotation fallback).
    """
    bx, by, bw, bh = el.bbox
    tri_verts_ann = el.ic.tri_vertices if el.ic is not None else None
    if isinstance(tri_verts_ann, (list, tuple)) and len(tri_verts_ann) == 3:
        return np.round(np.asarray(tri_verts_ann, dtype=np.float32)).astype(np.int32)
    rot = (el.rotation or "R0").upper()
    if rot == "R180":
        return np.array([[bx + bw, by], [bx + bw, by + bh], [bx, int(round(el.cy))]], dtype=np.int32)
    if rot == "R90":
        return np.array([[bx, by], [bx + bw, by], [int(round(el.cx)), by + bh]], dtype=np.int32)
    if rot == "R270":
        return np.array([[bx, by + bh], [bx + bw, by + bh], [int(round(el.cx)), by]], dtype=np.int32)
    return np.array([[bx, by], [bx, by + bh], [bx + bw, int(round(el.cy))]], dtype=np.int32)


def _paint_triangle_body(h: int, w: int, el: Element, stroke_w: float) -> _CroppedMask:
    """Rasterize a stroke-dilated triangular body mask plus any circled IC pin badges.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `h`, `w` (image size in ``work_px``), `el` (Stage 3 opamp/triangle-IC ``Element``),
        `stroke_w` (wire stroke width in ``work_px``).
    Outputs: ``_CroppedMask`` covering the dilated triangle interior and pin badges in ``work_px``.
    """
    pts = _triangle_body_polygon(el)
    dk = max(7, int(math.ceil(stroke_w * 3.2)) | 1)
    dk = min(13, dk | 1)
    dil_pad = dk // 2 + 1
    x0 = max(0, int(np.min(pts[:, 0])) - dil_pad)
    y0 = max(0, int(np.min(pts[:, 1])) - dil_pad)
    x1 = min(w, int(np.max(pts[:, 0])) + dil_pad + 1)
    y1 = min(h, int(np.max(pts[:, 1])) + dil_pad + 1)
    badge_bb = _ic_pin_badges_bounds(el, h, w)
    if badge_bb is not None:
        x0 = min(x0, badge_bb[0])
        y0 = min(y0, badge_bb[1])
        x1 = max(x1, badge_bb[2])
        y1 = max(y1, badge_bb[3])
    if x1 <= x0 or y1 <= y0:
        return _CroppedMask.empty(h, w)
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillConvexPoly(crop, pts - np.array([[x0, y0]], dtype=np.int32), 255)
    crop = cv2.dilate(crop, np.ones((dk, dk), dtype=np.uint8))
    _paint_ic_pin_badges(crop, el, x_off=x0, y_off=y0)
    return _CroppedMask(h, w, x0, y0, crop)


def _paint_round_body(
    h: int, w: int, el: Element, pad_stroke: int, prof: Optional[ComponentWireProfile] = None
) -> _CroppedMask:
    """Rasterize a body exclusion mask for transistors and circular voltage/current sources.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `h`, `w` (image size in ``work_px``), `el` (Stage 3 ``Element``), `pad_stroke`
        (stroke padding in ``work_px``), optional `prof` (``ComponentWireProfile``).
    Outputs: ``_CroppedMask`` using an inscribed ellipse, circle, or clipped bbox rectangle in ``work_px``.
    """
    bx, by, bw, bh = el.bbox
    p = prof if prof is not None else get_component_wire_profile(el.comp_type)
    circled = bool((el.vector_evidence or {}).get("circled", False))
    is_tr = p.is_transistor
    edge_clipped = (
        is_tr
        and (bx <= 2 or by <= 2 or (bx + bw) >= (w - 2) or (by + bh) >= (h - 2))
    )
    if edge_clipped:
        return _CroppedMask.from_rect(h, w, bx, by, bx + max(2, bw) + 1, by + max(2, bh) + 1)
    if is_tr and (circled or (min(bw, bh) >= 24 and abs(bw - bh) <= max(16, int(0.35 * max(bw, bh))))):
        cx_i, cy_i = int(round(el.cx)), int(round(el.cy))
        rx = max(2, int(round(0.5 * bw)) + 2)
        ry = max(2, int(round(0.5 * bh)) + 2)
        x0, y0 = max(0, cx_i - rx - 1), max(0, cy_i - ry - 1)
        x1, y1 = min(w, cx_i + rx + 2), min(h, cy_i + ry + 2)
        if x1 <= x0 or y1 <= y0:
            return _CroppedMask.empty(h, w)
        crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.ellipse(crop, (cx_i - x0, cy_i - y0), (rx, ry), 0, 0, 360, 255, -1)
        return _CroppedMask(h, w, x0, y0, crop)
    if circled and min(bw, bh) >= 20:
        cx_i, cy_i = int(round(el.cx)), int(round(el.cy))
        rad = int(math.ceil(0.5 * min(bw, bh))) + pad_stroke + 1
        x0, y0 = max(0, cx_i - rad - 1), max(0, cy_i - rad - 1)
        x1, y1 = min(w, cx_i + rad + 2), min(h, cy_i + rad + 2)
        if x1 <= x0 or y1 <= y0:
            return _CroppedMask.empty(h, w)
        crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.circle(crop, (cx_i - x0, cy_i - y0), rad, 255, -1)
        return _CroppedMask(h, w, x0, y0, crop)
    return _CroppedMask.from_rect(h, w, bx, by, bx + max(2, bw), by + max(2, bh))


def _vision_pin_points(el: Element, prof: Optional[ComponentWireProfile] = None) -> List[Tuple[float, float]]:
    """Extract up to two vision-detected end-pin coordinates from a component element.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element`` in ``work_px``), optional `prof` (``ComponentWireProfile``).
    Outputs: List of ``(x, y)`` float pin coordinates in ``work_px`` (preferring ``p0``/``p1``/``1``/``2`` for coils).
    """
    p = prof if prof is not None else get_component_wire_profile(el.comp_type)
    if p.use_end_pins_for_orientation:
        end_vis = [
            (float(pin.x), float(pin.y))
            for pin in (el.pins or ())
            if pin.source == "vision"
            and str(pin.name or "").lower() in ("p0", "p1", "1", "2")
            and pin.x is not None
            and pin.y is not None
        ]
        if len(end_vis) == 2:
            return end_vis
    return [
        (float(pin.x), float(pin.y))
        for pin in el.pins[:2]
        if pin.source == "vision" and pin.x is not None and pin.y is not None
    ]


def _paint_two_pin_body(
    el: Element,
    solid_bin: np.ndarray,
    is_horiz: bool,
    stroke_w: float,
    pad_stroke: int,
    prof: Optional[ComponentWireProfile] = None,
) -> _CroppedMask:
    """Rasterize a rectangular body mask for 2-pin capacitors, resistors, inductors, or diodes.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 ``Element``), `solid_bin` (2D ``uint8`` ink mask in ``work_px``),
        `is_horiz` (lead axis), `stroke_w` and `pad_stroke` (``work_px``), optional `prof`.
    Outputs: ``_CroppedMask`` with profile-driven stroke padding, transverse keypoint clamping,
        and outward plate-edge expansion in ``work_px``.
    """
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    p = prof if prof is not None else get_component_wire_profile(el.comp_type)
    axial_pad = pad_stroke if p.axial_pad_uses_stroke else 0
    perp_pad = pad_stroke

    if is_horiz:
        x0, x1 = max(0, bx - axial_pad), min(w, bx + bw + axial_pad)
        y0, y1 = max(0, by - perp_pad), min(h, by + bh + perp_pad)
    else:
        x0, x1 = max(0, bx - perp_pad), min(w, bx + bw + perp_pad)
        y0, y1 = max(0, by - axial_pad), min(h, by + bh + axial_pad)

    vis_pts = _vision_pin_points(el, p)
    if len(vis_pts) == 2:
        dx = vis_pts[1][0] - vis_pts[0][0]
        dy = vis_pts[1][1] - vis_pts[0][1]
        kp_dist = math.hypot(dx, dy)
        is_cap = p.body_shape == "capacitor"
        min_sep = (
            max(p.kp_orient_min_sep_px, p.kp_orient_min_sep_frac * min(bw, bh))
            if is_cap
            else 14.0
        )
        if kp_dist >= min_sep:
            kp_span = kp_dist if is_cap else (abs(dx) if is_horiz else abs(dy))
            max_half = p.compute_kp_transverse_max_half(kp_span)
            if max_half is not None:
                if is_horiz and bh > max_half * 2 + 8:
                    my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
                    y0 = max(y0, int(round(my_k)) - max_half)
                    y1 = min(y1, int(round(my_k)) + max_half)
                elif (not is_horiz) and bw > max_half * 2 + 8:
                    mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
                    x0 = max(x0, int(round(mx_k)) - max_half)
                    x1 = min(x1, int(round(mx_k)) + max_half)

    max_ext = p.compute_plate_expand_max_ext(stroke_w)
    if max_ext > 0:
        x0, x1, y0, y1 = _expand_plate_edges(
            solid_bin,
            x0,
            x1,
            y0,
            y1,
            bx,
            by,
            bw,
            bh,
            is_horiz,
            max_ext,
            stroke_w=stroke_w,
            pad_stroke=pad_stroke,
            trim_at_thin_neck=(el.comp_type in ("cap", "polcap")),
        )
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_crystal_body(
    h: int,
    w: int,
    el: Element,
    is_horiz: Optional[bool],
    pad_stroke: int,
    prof: Optional[ComponentWireProfile] = None,
) -> _CroppedMask:
    """Rasterize a crystal resonator body mask while keeping lead tips exposed for tracing.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `h`, `w` (image size in ``work_px``), `el` (Stage 3 crystal ``Element``),
        `is_horiz` (``True``/``False`` for 2-pin crystals, ``None`` for 3-pin crystals),
        `pad_stroke` (``work_px``), optional `prof`.
    Outputs: Inset rectangular ``_CroppedMask`` covering the piezo slab and electrodes in ``work_px``.
    """
    bx, by, bw, bh = el.bbox
    p = prof if prof is not None else get_component_wire_profile(el.comp_type)
    if is_horiz is not None:
        inset_2p = p.crystal_2pin_axial_inset
        if is_horiz:
            x0 = max(0, bx + inset_2p)
            x1 = min(w, bx + max(inset_2p + 1, bw - inset_2p))
            y0 = max(0, by - pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
        else:
            x0 = max(0, bx - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y0 = max(0, by + inset_2p)
            y1 = min(h, by + max(inset_2p + 1, bh - inset_2p))
    else:
        lo_i, hi_i = p.crystal_3pin_inset_bounds
        inset = max(lo_i, min(hi_i, int(round(min(bw, bh) * p.crystal_3pin_inset_frac))))
        x0 = max(0, bx + inset)
        x1 = min(w, bx + max(inset + 2, bw - inset))
        y0 = max(0, by + inset)
        y1 = min(h, by + max(inset + 2, bh - inset))
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_ic_box_body(
    el: Element, solid_bin: np.ndarray, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
    """Rasterize a rectangular IC package body mask grown past thick frame walls plus circled pin badges.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `el` (Stage 3 box IC ``Element``), `solid_bin` (2D ``uint8`` ink mask in ``work_px``),
        `stroke_w` and `pad_stroke` (``work_px``).
    Outputs: ``_CroppedMask`` covering the expanded IC frame (+1 px clearance) and pin badges in ``work_px``.
    """
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    x0 = max(0, bx - pad_stroke)
    y0 = max(0, by - pad_stroke)
    x1 = min(w, bx + bw + pad_stroke)
    y1 = min(h, by + bh + pad_stroke)
    max_wall_ext = max(6, int(math.ceil(stroke_w * 3.0)) + 2)
    hx0, hx1 = max(0, bx + max(2, int(bw * 0.08))), min(w, bx + bw - max(2, int(bw * 0.08)))
    vy0, vy1 = max(0, by + max(2, int(bh * 0.08))), min(h, by + bh - max(2, int(bh * 0.08)))
    if hx1 > hx0 + 6:
        for _ in range(max_wall_ext):
            if y0 > 0 and float(np.mean(solid_bin[y0 - 1, hx0:hx1] > 0)) >= 0.30:
                y0 -= 1
            else:
                break
        for _ in range(max_wall_ext):
            if y1 < h and float(np.mean(solid_bin[y1, hx0:hx1] > 0)) >= 0.30:
                y1 += 1
            else:
                break
    if vy1 > vy0 + 6:
        for _ in range(max_wall_ext):
            if x0 > 0 and float(np.mean(solid_bin[vy0:vy1, x0 - 1] > 0)) >= 0.30:
                x0 -= 1
            else:
                break
        for _ in range(max_wall_ext):
            if x1 < w and float(np.mean(solid_bin[vy0:vy1, x1] > 0)) >= 0.30:
                x1 += 1
            else:
                break
    y0 = max(0, y0 - 1)
    y1 = min(h, y1 + 1)
    x0 = max(0, x0 - 1)
    x1 = min(w, x1 + 1)
    badge_bb = _ic_pin_badges_bounds(el, h, w)
    if badge_bb is None:
        return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)
    cx0 = min(x0, badge_bb[0])
    cy0 = min(y0, badge_bb[1])
    cx1 = max(x1, badge_bb[2])
    cy1 = max(y1, badge_bb[3])
    if cx1 <= cx0 or cy1 <= cy0:
        return _CroppedMask.empty(h, w)
    crop = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        crop[y0 - cy0 : y1 - cy0, x0 - cx0 : x1 - cx0] = 255
    _paint_ic_pin_badges(crop, el, x_off=cx0, y_off=cy0)
    return _CroppedMask(h, w, cx0, cy0, crop)


def _build_component_body_masks(
    h: int,
    w: int,
    comp_elements: Sequence[Element],
    valid_gnds: Sequence[Element],
    solid_bin: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, List[_CroppedMask], Dict[int, bool]]:
    """Build the union component-body exclusion mask, per-element cropped masks, and 2-pin orientations.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `h`, `w` (image dimensions in ``work_px``), `comp_elements` and `valid_gnds`
        (Stage 3 ``Element`` sequences in ``work_px``), `solid_bin` (2D ``uint8`` ink mask in ``work_px``),
        `stroke_w` (wire stroke width in ``work_px``).
    Outputs: ``(comp_body_mask, el_masks, two_pin_is_horiz)`` where `comp_body_mask` is ``(h, w)``
        ``uint8``, `el_masks` has one ``_CroppedMask`` per component (empty for ``ext_port``), and
        `two_pin_is_horiz` maps 2-pin component indices to horizontal-lead booleans.
    """
    comp_body_mask = np.zeros((h, w), dtype=np.uint8)
    el_masks: List[_CroppedMask] = []
    two_pin_is_horiz: Dict[int, bool] = {}
    pad_stroke = max(2, int(round(stroke_w * 0.65)))

    # Precompute keypoint-confirmed diagonal diodes/caps so nearby 45-degree snubber caps
    # with one slightly noisy keypoint also receive tight rotated masks.
    diag_seed_centers: List[Tuple[int, float, float, float]] = [
        (i, float(e.cx), float(e.cy), float(max(e.bbox[2], e.bbox[3])))
        for i, e in enumerate(comp_elements)
        if e.comp_type in _DIAG_TWO_PIN_TYPES and _is_diagonal_element(e)
    ]

    for idx, el in enumerate(comp_elements):
        bx, by, bw, bh = el.bbox
        prof = get_element_wire_profile(el)
        shape = prof.body_shape
        if shape == "triangle":
            m = _paint_triangle_body(h, w, el, stroke_w)
        elif shape == "round":
            m = _paint_round_body(h, w, el, pad_stroke, prof)
        elif shape in ("capacitor", "axial"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            if shape == "capacitor" or (prof.register_two_pin_orientation and not _is_tapped_coil(el)):
                two_pin_is_horiz[idx] = is_horiz
            near_diag = any(
                oi != idx and math.hypot(el.cx - ocx, el.cy - ocy) <= 2.8 * max(float(max(bw, bh)), odim)
                for oi, ocx, ocy, odim in diag_seed_centers
            )
            diag_axis = _diagonal_lead_axis(el, solid_bin, near_diag_neighbor=near_diag)
            if diag_axis is not None:
                m = _paint_diagonal_two_pin_body(el, solid_bin, diag_axis, stroke_w, pad_stroke, prof)
            else:
                m = _paint_two_pin_body(el, solid_bin, is_horiz, stroke_w, pad_stroke, prof)
        elif shape == "crystal":
            crystal_horiz: Optional[bool] = None
            if not _is_3pin_crystal(el):
                crystal_horiz = _infer_2pin_is_horiz(el, solid_bin)
                two_pin_is_horiz[idx] = crystal_horiz
            m = _paint_crystal_body(h, w, el, crystal_horiz, pad_stroke, prof)
        elif shape == "antenna":
            m = _CroppedMask.from_rect(
                h, w, bx - 1, by - 1, bx + bw + 1, by + max(1, bh - prof.antenna_bottom_inset)
            )
        elif shape == "ic_box":
            m = _paint_ic_box_body(el, solid_bin, stroke_w, pad_stroke)
        elif prof.is_ext_port and str(el.extras.get("port_kind") or "") == "switch_pin":
            # Mask switch/socket contact circles so wires stop cleanly at each pin without
            # shorting across drawn slide-switch shorting bars, toggle blades, or DIN shells.
            rad_sw = max(6.0, float(el.extras.get("radius") or 0.5 * max(bw, bh)))
            r_mask = max(7, int(round(rad_sw + max(2.0, stroke_w * 0.9))))
            cxi, cyi = int(round(el.cx)), int(round(el.cy))
            x0 = max(0, cxi - r_mask)
            y0 = max(0, cyi - r_mask)
            x1 = min(w, cxi + r_mask + 1)
            y1 = min(h, cyi + r_mask + 1)
            if x1 > x0 and y1 > y0:
                crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.circle(crop, (cxi - x0, cyi - y0), r_mask, 255, -1)
                m = _CroppedMask(h, w, x0, y0, crop)
            else:
                m = _CroppedMask.empty(h, w)
        else:
            m = _CroppedMask.empty(h, w)
        el_masks.append(m)
        m.stamp_or(comp_body_mask)

    gnd_inset_frac = get_component_wire_profile("gnd").gnd_top_inset_frac
    for g in valid_gnds:
        gx, gy, gw, gh = g.bbox
        y0 = max(0, gy + max(1, int(round(gh * gnd_inset_frac))))
        y1 = min(h, gy + gh + pad_stroke)
        x0 = max(0, gx - pad_stroke)
        x1 = min(w, gx + gw + pad_stroke)
        comp_body_mask[y0:y1, x0:x1] = 255

    return comp_body_mask, el_masks, two_pin_is_horiz


def _build_comp_owner_image(h: int, w: int, el_masks: Sequence[_MaskLike]) -> np.ndarray:
    """Stamp per-component body masks into a full-image integer ownership map.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `h`, `w` (image dimensions in ``work_px``), `el_masks` (sequence of ``_CroppedMask`` or dense masks).
    Outputs: ``(h, w)`` ``int32`` array in ``work_px`` with component index ``0..N-1`` inside bodies and ``-1`` outside.
    """
    comp_owner = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        if isinstance(m, _CroppedMask):
            m.stamp_value(comp_owner, c_idx)
        else:
            comp_owner[m > 0] = c_idx
    return comp_owner


# ---------------------------------------------------------------------------
# Text, Bezel & Diagonal Rim Blocking/Zone Masks
# ---------------------------------------------------------------------------


def _strip_bezel_frames(wire_only_bin: np.ndarray, stroke_w: float) -> None:
    """Erase heavy mechanical enclosure/bezel bars in-place while preserving thinner wires and round dots.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks).
    Inputs: `wire_only_bin` (2D ``uint8`` non-body ink mask in ``work_px``), `stroke_w` (wire stroke
        width in ``work_px``; bezel threshold is ``>= 3.55 * stroke_w``).
    Outputs: None; zeroes pixels belonging to confirmed long/short orthogonal bezel bars in `wire_only_bin`.
    """
    h, w = wire_only_bin.shape[:2]
    thick_k = max(16, int(round(stroke_w * 3.55)))
    min_bar_len = max(44, thick_k * 4)
    if not (h > min_bar_len + 8 and w > min_bar_len + 8):
        return
    h_bezel = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((thick_k, min_bar_len), dtype=np.uint8)
    )
    v_bezel = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((min_bar_len, thick_k), dtype=np.uint8)
    )
    if not (np.any(h_bezel) and np.any(v_bezel)):
        return
    long_bezel = cv2.bitwise_or(h_bezel, v_bezel)
    near_long = cv2.dilate(long_bezel, np.ones((81, 81), dtype=np.uint8))
    short_k = max(12, thick_k - 2)
    short_bar_len = max(24, short_k * 2)
    h_bezel_s_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((short_k, short_bar_len), dtype=np.uint8)
    )
    v_bezel_s_raw = cv2.morphologyEx(
        wire_only_bin, cv2.MORPH_OPEN, np.ones((short_bar_len, short_k), dtype=np.uint8)
    )
    h_bezel_s = np.zeros_like(h_bezel_s_raw)
    v_bezel_s = np.zeros_like(v_bezel_s_raw)
    for raw_m, dst_m in ((h_bezel_s_raw, h_bezel_s), (v_bezel_s_raw, v_bezel_s)):
        if not np.any(raw_m):
            continue
        n_cc, cc_lbl, cc_st, _ = cv2.connectedComponentsWithStats(raw_m, connectivity=8)
        for cid in range(1, n_cc):
            cw = int(cc_st[cid, cv2.CC_STAT_WIDTH])
            ch = int(cc_st[cid, cv2.CC_STAT_HEIGHT])
            if max(cw, ch) / float(max(1, min(cw, ch))) < 1.55:
                continue
            cx0 = int(cc_st[cid, cv2.CC_STAT_LEFT])
            cy0 = int(cc_st[cid, cv2.CC_STAT_TOP])
            sub_m = cc_lbl[cy0 : cy0 + ch, cx0 : cx0 + cw] == cid
            if np.any(near_long[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_m]):
                dst_m[cy0 : cy0 + ch, cx0 : cx0 + cw][sub_m] = 255
    h_bez_d = cv2.dilate(cv2.bitwise_or(h_bezel, h_bezel_s), np.ones((5, 3), dtype=np.uint8))
    v_bez_d = cv2.dilate(cv2.bitwise_or(v_bezel, v_bezel_s), np.ones((3, 5), dtype=np.uint8))
    bezel_mask = cv2.bitwise_or(h_bez_d, v_bez_d)
    wire_only_bin[bezel_mask > 0] = 0


def _compute_bezel_mask(solid_bin: np.ndarray, comp_body_mask: np.ndarray, stroke_w: float) -> np.ndarray:
    """Detect heavy mechanical bezel frame pixels non-destructively outside component bodies.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Analytical Cost).
    Inputs: `solid_bin` (2D ``uint8`` ink mask in ``work_px``), `comp_body_mask` (2D ``uint8``
        component body mask in ``work_px``), `stroke_w` (wire stroke width in ``work_px``).
    Outputs: 2D bool mask in ``work_px`` true only on ink pixels removed by ``_strip_bezel_frames``.
    """
    probe = solid_bin.copy()
    probe[comp_body_mask > 0] = 0
    before = probe > 0
    _strip_bezel_frames(probe, stroke_w)
    return before & (probe == 0)


def _build_text_box_mask(
    h: int,
    w: int,
    ocr_tokens: Optional[Sequence[AnnotatedTextToken]],
) -> np.ndarray:
    """Rasterize relevant Stage 2 OCR token bounding boxes into a boolean ``work_px`` mask.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Analytical Cost).
    Inputs: `h`, `w` (image dimensions in ``work_px``), `ocr_tokens` (optional sequence of
        ``AnnotatedTextToken`` with roles and ``work_px`` bboxes).
    Outputs: 2D ``(h, w)`` bool mask in ``work_px`` covering size-filtered text boxes (``refdes``,
        ``value``, ``part_number``, ``other``, ``net``).
    """
    mask = np.zeros((h, w), dtype=np.bool_)
    if not ocr_tokens:
        return mask
    for tok in ocr_tokens:
        if tok.role not in ("refdes", "value", "part_number", "other", "net"):
            continue
        tx, ty, tw, th = (int(v) for v in tok.bbox)
        if tw < 6 or th < 6 or tw > 260 or th > 160:
            continue
        x0 = max(0, tx)
        y0 = max(0, ty)
        x1 = min(w, tx + tw)
        y1 = min(h, ty + th)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    return mask


def _build_diag_zone_mask(
    h: int,
    w: int,
    comp_elements: Sequence[Element],
    stride: int,
    lh: int,
    lw: int,
) -> np.ndarray:
    """Build a lattice mask tightly bounding transistor rims and diagonal bridge clusters where 45-degree steps are allowed.

    Algorithm stage: Stage 5 (Wire Tracing — Body Masks / Analytical Cost).
    Inputs: `h`, `w` (image size in ``work_px``), `comp_elements` (Stage 3 elements in ``work_px``),
        `stride` (px per cell), `lh`, `lw` (dimensions of ``wire_lattice``).
    Outputs: 2D ``(lh, lw)`` bool mask in ``wire_lattice`` restricting diagonal edges away from orthogonal rails.
    """
    zone = np.zeros((lh, lw), dtype=np.bool_)
    diag_els: List[Element] = []
    for el in comp_elements:
        prof = get_component_wire_profile(el.comp_type)
        if prof.diag_zone_mode == "never":
            continue
        is_diag = _is_diagonal_element(el) if prof.diag_zone_mode == "when_diagonal" else False
        if is_diag and el.comp_type in _DIAG_TWO_PIN_TYPES:
            diag_els.append(el)
        bx, by, bw, bh = el.bbox
        pad = prof.compute_diag_zone_pad(bw, bh, is_diagonal=is_diag)
        if pad is None:
            continue
        r0, c0 = px_to_lat(bx - pad, by - pad, stride, lh, lw)
        r1, c1 = px_to_lat(bx + bw + pad, by + bh + pad, stride, lh, lw)
        zone[r0 : r1 + 1, c0 : c1 + 1] = True

    # For clusters of >=2 nearby diagonal diodes/caps (e.g., diamond rectifier bridges and their
    # parallel snubber capacitors), open 45-degree stepping across the full diamond envelope so
    # long diagonal bridge arms reach all four outer vertices cleanly.
    n_d = len(diag_els)
    if n_d >= 2:
        visited = [False] * n_d
        for i in range(n_d):
            if visited[i]:
                continue
            cluster = [i]
            visited[i] = True
            q = [i]
            while q:
                cur = q.pop()
                ea = diag_els[cur]
                da = float(max(ea.bbox[2], ea.bbox[3]))
                for j in range(n_d):
                    if visited[j]:
                        continue
                    eb = diag_els[j]
                    db = float(max(eb.bbox[2], eb.bbox[3]))
                    if math.hypot(ea.cx - eb.cx, ea.cy - eb.cy) <= 4.2 * max(da, db):
                        visited[j] = True
                        cluster.append(j)
                        q.append(j)
            if len(cluster) >= 2:
                x0 = min(diag_els[k].bbox[0] for k in cluster)
                y0 = min(diag_els[k].bbox[1] for k in cluster)
                x1 = max(diag_els[k].bbox[0] + diag_els[k].bbox[2] for k in cluster)
                y1 = max(diag_els[k].bbox[1] + diag_els[k].bbox[3] for k in cluster)
                avg_dim = sum(max(diag_els[k].bbox[2], diag_els[k].bbox[3]) for k in cluster) / len(cluster)
                pad_c = max(24, int(round(0.65 * avg_dim)))
                r0, c0 = px_to_lat(x0 - pad_c, y0 - pad_c, stride, lh, lw)
                r1, c1 = px_to_lat(x1 + pad_c, y1 + pad_c, stride, lh, lw)
                zone[r0 : r1 + 1, c0 : c1 + 1] = True
    return zone


__all__ = [
    "_CroppedMask",
    "_build_comp_owner_image",
    "_build_component_body_masks",
    "_build_diag_zone_mask",
    "_build_text_box_mask",
    "_compute_bezel_mask",
    "_expand_plate_edges",
    "_fill_small_pinholes",
    "_gnd_anchor_px",
    "_ic_pin_badges_bounds",
    "_infer_2pin_is_horiz",
    "_is_3pin_crystal",
    "_is_diagonal_element",
    "_is_tapped_coil",
    "_is_valid_gnd_element",
    "_line_hits_mask",
    "_paint_crystal_body",
    "_paint_ic_box_body",
    "_paint_ic_pin_badges",
    "_paint_round_body",
    "_paint_triangle_body",
    "_paint_two_pin_body",
    "_strip_bezel_frames",
    "_triangle_body_polygon",
    "_vision_pin_points",
]
