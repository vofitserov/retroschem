"""Component body masks, pin exclusion masks, GND validation, and text/symbol blocking masks.

Layer 1a of ``backend.recognition.wires``: depends strictly on ``schema`` + common/cv2/numpy.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.common.color import chromatic_mask
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph

from .schema import _MaskLike, _TRANSISTOR_TYPES, px_to_lat


# ---------------------------------------------------------------------------
# Element Classification & Mask Geometry Helpers
# ---------------------------------------------------------------------------


def _is_tapped_coil(el: DetectedElement) -> bool:
    """Return True if ``el`` is a middle-tapped / 3+-pin inductor."""
    if el.comp_type == "ind_tapped":
        return True
    if el.comp_type != "ind":
        return False
    ann = el.annotations or {}
    if ann.get("is_tapped_coil") or ann.get("coil_taps"):
        return True
    return any(
        bool(p.get("is_middle_tap"))
        or str(p.get("name", "")).strip().lower().startswith("tap")
        or str(p.get("name", "")).strip().upper() == "CT"
        for p in (el.ports or ())
    )


def _is_3pin_crystal(el: DetectedElement) -> bool:
    return (
        int((el.annotations or {}).get("crystal_terminals", 0) or 0) == 3
        or any(str(p.get("name", "")).strip().lower() in ("gnd", "3") for p in (el.ports or ()))
    )


def _is_diagonal_element(el: DetectedElement) -> bool:
    """Return True if a diode/zener is oriented diagonally (~45 deg bridge arm)."""
    if (el.annotations or {}).get("diagonal_bridge_diode"):
        return True
    pts = [(float(p["x"]), float(p["y"])) for p in (el.ports or ()) if "x" in p and "y" in p]
    if len(pts) >= 2:
        dx = abs(pts[1][0] - pts[0][0])
        dy = abs(pts[1][1] - pts[0][1])
        if max(dx, dy) >= 10.0 and min(dx, dy) >= 0.35 * max(dx, dy):
            return True
    return False


def _fill_small_pinholes(binary: np.ndarray, max_area: int = 10) -> np.ndarray:
    """Fill tiny 1-10px scan pinholes trapped inside strokes & junction dots."""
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
    """Return True if any sample along ``(x1, y1) -> (x2, y2)`` hits non-zero ``mask``."""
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


def _gnd_anchor_px(g: DetectedElement) -> Tuple[int, int]:
    """Pixel anchor of a ground symbol's connection point (its ``gnd``/top port, else bbox top)."""
    port = next((p for p in g.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
    if port is None and g.ports:
        port = g.ports[0]
    tx = int(round(float(port["x"]))) if port else int(round(g.cx))
    ty = int(round(float(port["y"]))) if port else g.bbox[1]
    return tx, ty


def _is_valid_gnd_element(
    el: DetectedElement,
    solid_bin: np.ndarray,
    non_gnd_elements: List[DetectedElement],
) -> bool:
    """Filter out false-positive ground detections (floating bar fragments with no
    incoming wire, 2-bar cap plates, or symbols overlapping another component)
    while cleanly accepting both vector earth/triangle grounds and YOLO chassis-rake grounds.
    """
    bx, by, bw, bh = el.bbox
    ev = el.vector_evidence or {}
    is_vision = ev.get("source") == "vision" or any(p.get("source") == "vision" for p in el.ports)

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
    port = next((p for p in el.ports if p.get("name") == "gnd" or p.get("side") == "T"), None)
    if port is None and el.ports:
        port = el.ports[0]
    tx = int(round(float(port["x"]))) if port else int(round(el.cx))
    ty = int(round(float(port["y"]))) if port else by
    side = (port.get("side") if port else "T") or "T"

    def _lead_cov(dx0: int, dx1: int, dy0: int, dy1: int, axis: int) -> float:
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


def _infer_2pin_is_horiz(el: DetectedElement, solid_bin: np.ndarray) -> bool:
    """Determine whether a 2-terminal element's electrical leads exit horizontally (L/R)
    or vertically (T/B). Checks physical incoming wire probes AND well-separated
    keypoints so noisy YOLO keypoints never flip a vertical cap/polcap into horizontal.
    """
    h, w = solid_bin.shape
    bx, by, bw, bh = el.bbox
    cx, cy = int(round(el.cx)), int(round(el.cy))
    win = max(3, min(7, min(bw, bh) // 3))

    def _probe(x0: int, x1: int, y0: int, y1: int, axis: int) -> float:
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

    if el.comp_type in ("ind", "ind_tapped"):
        end_pts = [
            (float(p["x"]), float(p["y"]))
            for p in (el.ports or ())
            if str(p.get("name", "")).lower() in ("p0", "p1", "1", "2") and "x" in p and "y" in p
        ]
        if len(end_pts) == 2:
            dx = abs(end_pts[1][0] - end_pts[0][0])
            dy = abs(end_pts[1][1] - end_pts[0][1])
            min_sep = max(10.0, 0.38 * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy
    vis_ports = [p for p in el.ports if p.get("source") == "vision" and "x" in p and "y" in p]
    cand_ports = vis_ports if len(vis_ports) == 2 else (el.ports if len(el.ports) == 2 else [])
    if len(cand_ports) == 2:
        pts = [(float(p["x"]), float(p["y"])) for p in cand_ports if "x" in p and "y" in p]
        if len(pts) == 2:
            dx = abs(pts[1][0] - pts[0][0])
            dy = abs(pts[1][1] - pts[0][1])
            min_sep = max(12.0, 0.42 * min(bw, bh))
            if max(dx, dy) >= min_sep and abs(dx - dy) >= 3.0:
                return dx > dy

    if abs(lr_score - tb_score) >= 0.35:
        return lr_score > tb_score

    port_sides = {p.get("side") for p in el.ports if p.get("side") in ("L", "R", "T", "B")}
    has_lr_pair = ("L" in port_sides) and ("R" in port_sides)
    has_tb_pair = ("T" in port_sides) and ("B" in port_sides)
    if has_lr_pair and not has_tb_pair:
        return True
    if has_tb_pair and not has_lr_pair:
        return False
    lr_cnt = sum(1 for p in el.ports if p.get("side") in ("L", "R"))
    tb_cnt = sum(1 for p in el.ports if p.get("side") in ("T", "B"))
    if lr_cnt > 0 and tb_cnt == 0:
        return True
    if tb_cnt > 0 and lr_cnt == 0:
        return False

    return (el.rotation or "R0").upper() in ("R90", "R270")


# ---------------------------------------------------------------------------
# Compact Cropped Mask & Component Body Painters
# ---------------------------------------------------------------------------


class _CroppedMask:
    """Compact bbox-cropped uint8 mask supporting full-image ``(H, W)`` slicing & numpy ops.

    Stores only the ``(y1 - y0, x1 - x0)`` crop instead of a full ``(H, W)`` image,
    slashing ``el_masks`` peak RAM from ``O(N * H * W)`` to ``O(sum(bbox_area))``
    while keeping pixel-exact ``.shape``, slicing ``m[y0:y1, x0:x1]``, pixel lookup
    ``m[y, x]``, ``np.count_nonzero(m)``, and ``np.any(m)``.
    """

    __slots__ = ("h", "w", "x0", "y0", "x1", "y1", "crop")

    def __init__(self, h: int, w: int, x0: int, y0: int, crop: np.ndarray) -> None:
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
        return cls(h, w, 0, 0, np.empty((0, 0), dtype=np.uint8))

    @classmethod
    def from_rect(cls, h: int, w: int, x0: int, y0: int, x1: int, y1: int) -> "_CroppedMask":
        cx0, cy0 = max(0, int(x0)), max(0, int(y0))
        cx1, cy1 = min(int(w), int(x1)), min(int(h), int(y1))
        if cx1 <= cx0 or cy1 <= cy0:
            return cls.empty(h, w)
        return cls(h, w, cx0, cy0, np.full((cy1 - cy0, cx1 - cx0), 255, dtype=np.uint8))

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.h, self.w)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(np.uint8)

    @property
    def size(self) -> int:
        return self.h * self.w

    @property
    def nbytes(self) -> int:
        return int(self.crop.nbytes)

    def stamp_or(self, dst: np.ndarray) -> None:
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1] = cv2.bitwise_or(
                dst[self.y0 : self.y1, self.x0 : self.x1], self.crop
            )

    def stamp_value(self, dst: np.ndarray, value: int) -> None:
        if self.crop.size:
            dst[self.y0 : self.y1, self.x0 : self.x1][self.crop > 0] = value

    def to_dense(self) -> np.ndarray:
        out = np.zeros((self.h, self.w), dtype=np.uint8)
        if self.crop.size:
            out[self.y0 : self.y1, self.x0 : self.x1] = self.crop
        return out

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        arr = self.to_dense()
        return arr.astype(dtype, copy=False) if dtype is not None else arr

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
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
) -> Tuple[int, int, int, int]:
    """Absorb thick capacitor/diode plate bars sticking slightly outside bbox."""
    h, w = solid_bin.shape
    if is_horiz:
        perp_thr = max(9, int(round(bh * 0.42)))
        ya_p, yb_p = max(0, by - 2), min(h, by + bh + 2)
        for _ in range(max_ext):
            if 0 <= x0 - 1 < w:
                ys_ink = np.nonzero(solid_bin[ya_p:yb_p, x0 - 1] > 0)[0]
                if ys_ink.size >= perp_thr and int(ys_ink[-1] - ys_ink[0] + 1) >= perp_thr:
                    x0 -= 1
                    continue
            break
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
        for _ in range(max_ext):
            if 0 <= y0 - 1 < h:
                xs_ink = np.nonzero(solid_bin[y0 - 1, xa_p:xb_p] > 0)[0]
                if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                    y0 -= 1
                    continue
            break
        for _ in range(max_ext):
            if 0 <= y1 < h:
                xs_ink = np.nonzero(solid_bin[y1, xa_p:xb_p] > 0)[0]
                if xs_ink.size >= perp_thr and int(xs_ink[-1] - xs_ink[0] + 1) >= perp_thr:
                    y1 += 1
                    continue
            break
    return x0, x1, y0, y1


def _ic_pin_badges_bounds(el: DetectedElement, h: int, w: int) -> Optional[Tuple[int, int, int, int]]:
    """Return clipped ``(x0, y0, x1, y1)`` covering all circled IC pin badges, or ``None``."""
    bx0, by0, bx1, by1 = w, h, 0, 0
    found = False
    for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
        br = float(pin_d.get("badge_radius", 0.0) or 0.0)
        if br > 0.0 and "x" in pin_d and "y" in pin_d:
            cx_b = int(round(float(pin_d["x"])))
            cy_b = int(round(float(pin_d["y"])))
            rad_b = int(round(br + 2.0))
            bx0 = min(bx0, max(0, cx_b - rad_b - 1))
            by0 = min(by0, max(0, cy_b - rad_b - 1))
            bx1 = max(bx1, min(w, cx_b + rad_b + 2))
            by1 = max(by1, min(h, cy_b + rad_b + 2))
            found = True
    if not found or bx1 <= bx0 or by1 <= by0:
        return None
    return (bx0, by0, bx1, by1)


def _paint_ic_pin_badges(m: np.ndarray, el: DetectedElement, *, x_off: int = 0, y_off: int = 0) -> None:
    """Mask circled pin badges ``(x, y, badge_radius)`` so touching badge outlines never short pins."""
    for pin_d in ((el.annotations or {}).get("ic_pins") or ()):
        br = float(pin_d.get("badge_radius", 0.0) or 0.0)
        if br > 0.0 and "x" in pin_d and "y" in pin_d:
            cv2.circle(
                m,
                (int(round(float(pin_d["x"]))) - x_off, int(round(float(pin_d["y"]))) - y_off),
                int(round(br + 2.0)),
                255,
                -1,
            )


def _triangle_body_polygon(el: DetectedElement) -> np.ndarray:
    """Op-amp triangle: annotated vertices, else bbox triangle by rotation."""
    bx, by, bw, bh = el.bbox
    tri_verts_ann = (el.annotations or {}).get("tri_vertices")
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


def _paint_triangle_body(h: int, w: int, el: DetectedElement, stroke_w: float) -> _CroppedMask:
    """Filled op-amp triangle, dilated past thick borders, plus circled pin badges."""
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
    h: int, w: int, el: DetectedElement, pad_stroke: int
) -> _CroppedMask:
    """Transistors and voltage/current sources: inscribed ellipse, circle, or bbox."""
    bx, by, bw, bh = el.bbox
    ctype = el.comp_type
    circled = bool((el.vector_evidence or {}).get("circled", False))
    is_tr = ctype in _TRANSISTOR_TYPES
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


def _vision_pin_points(el: DetectedElement) -> List[Tuple[float, float]]:
    if el.comp_type in ("ind", "ind_tapped"):
        end_vis = [
            (float(p["x"]), float(p["y"]))
            for p in (el.ports or ())
            if p.get("source") == "vision"
            and str(p.get("name", "")).lower() in ("p0", "p1", "1", "2")
            and "x" in p
            and "y" in p
        ]
        if len(end_vis) == 2:
            return end_vis
    return [
        (float(p["x"]), float(p["y"]))
        for p in el.ports[:2]
        if p.get("source") == "vision" and "x" in p and "y" in p
    ]


def _paint_capacitor_body(
    el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
    """Capacitor plates fully covered (never inset along plate faces), keypoint-limited transversely."""
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    x0, x1 = max(0, bx - pad_stroke), min(w, bx + bw + pad_stroke)
    y0, y1 = max(0, by - pad_stroke), min(h, by + bh + pad_stroke)
    vis_pts = _vision_pin_points(el)
    if len(vis_pts) == 2:
        kp_span = math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1])
        if kp_span >= max(12.0, 0.42 * min(bw, bh)):
            mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
            my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
            max_half = max(22, int(round(kp_span * 0.72)))
            if is_horiz and bh > max_half * 2 + 8:
                y0 = max(y0, int(round(my_k)) - max_half)
                y1 = min(y1, int(round(my_k)) + max_half)
            elif (not is_horiz) and bw > max_half * 2 + 8:
                x0 = max(x0, int(round(mx_k)) - max_half)
                x1 = min(x1, int(round(mx_k)) + max_half)
    x0, x1, y0, y1 = _expand_plate_edges(
        solid_bin, x0, x1, y0, y1, bx, by, bw, bh, is_horiz, max(6, int(math.ceil(stroke_w * 2.5)))
    )
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_axial_body(
    el: DetectedElement, solid_bin: np.ndarray, is_horiz: bool, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
    """Resistors, inductors and diodes: bbox (keypoint-limited transversely); diodes expand to plates."""
    h, w = solid_bin.shape[:2]
    bx, by, bw, bh = el.bbox
    ctype = el.comp_type
    axial_pad = pad_stroke if ctype in ("diode", "zener") else 0
    perp_pad = pad_stroke
    vis_pts = _vision_pin_points(el)
    has_kp_pair = (
        len(vis_pts) == 2
        and math.hypot(vis_pts[1][0] - vis_pts[0][0], vis_pts[1][1] - vis_pts[0][1]) >= 14.0
    )
    if is_horiz:
        x0, x1 = max(0, bx - axial_pad), min(w, bx + bw + axial_pad)
        y0, y1 = max(0, by - perp_pad), min(h, by + bh + perp_pad)
        if has_kp_pair:
            my_k = 0.5 * (vis_pts[0][1] + vis_pts[1][1])
            kp_span = abs(vis_pts[1][0] - vis_pts[0][0])
            max_half = (
                max(16, min(24, int(round(kp_span * 0.34))))
                if ctype == "res"
                else max(18, int(round(kp_span * 0.50)))
            )
            if bh > max_half * 2 + 8:
                y0 = max(y0, int(round(my_k)) - max_half)
                y1 = min(y1, int(round(my_k)) + max_half)
    else:
        x0, x1 = max(0, bx - perp_pad), min(w, bx + bw + perp_pad)
        y0, y1 = max(0, by - axial_pad), min(h, by + bh + axial_pad)
        if has_kp_pair:
            mx_k = 0.5 * (vis_pts[0][0] + vis_pts[1][0])
            kp_span = abs(vis_pts[1][1] - vis_pts[0][1])
            max_half = (
                max(16, min(24, int(round(kp_span * 0.34))))
                if ctype == "res"
                else max(18, int(round(kp_span * 0.50)))
            )
            if bw > max_half * 2 + 8:
                x0 = max(x0, int(round(mx_k)) - max_half)
                x1 = min(x1, int(round(mx_k)) + max_half)
    if ctype in ("diode", "zener"):
        x0, x1, y0, y1 = _expand_plate_edges(
            solid_bin, x0, x1, y0, y1, bx, by, bw, bh, is_horiz, max(5, int(math.ceil(stroke_w * 2.0)))
        )
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_crystal_body(
    h: int, w: int, el: DetectedElement, is_horiz: Optional[bool], pad_stroke: int
) -> _CroppedMask:
    """Mask the piezo slab + electrode bars, leaving every lead tip exposed (``is_horiz`` None = 3-pin)."""
    bx, by, bw, bh = el.bbox
    if is_horiz is not None:
        if is_horiz:
            x0 = max(0, bx + 2)
            x1 = min(w, bx + max(3, bw - 2))
            y0 = max(0, by - pad_stroke)
            y1 = min(h, by + bh + pad_stroke)
        else:
            x0 = max(0, bx - pad_stroke)
            x1 = min(w, bx + bw + pad_stroke)
            y0 = max(0, by + 2)
            y1 = min(h, by + max(3, bh - 2))
    else:
        inset = max(2, min(5, int(round(min(bw, bh) * 0.08))))
        x0 = max(0, bx + inset)
        x1 = min(w, bx + max(inset + 2, bw - inset))
        y0 = max(0, by + inset)
        y1 = min(h, by + max(inset + 2, bh - inset))
    return _CroppedMask.from_rect(h, w, x0, y0, x1, y1)


def _paint_ic_box_body(
    el: DetectedElement, solid_bin: np.ndarray, stroke_w: float, pad_stroke: int
) -> _CroppedMask:
    """IC box grown past thick frame walls (ink coverage >= 0.30) + 1px clearance, plus pin badges."""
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
    comp_elements: List[DetectedElement],
    valid_gnds: List[DetectedElement],
    vg: VectorGraph,
    solid_bin: np.ndarray,
    stroke_w: float,
) -> Tuple[np.ndarray, List[_CroppedMask], Dict[int, bool]]:
    """Build the union component-body exclusion mask ``comp_body_mask``, compact per-component
    cropped masks ``el_masks``, and 2-terminal lead orientation map ``two_pin_is_horiz``.

    - Capacitor / electrolytic plates are fully covered so plates never become fake wires.
    - Op-amp triangles use a stroke-aware dilation so thick edges never bridge pins.
    - DIP IC outlines are fully covered so box frames never short pins.
    - ext_port bodies stay empty so wires through the terminal post are never severed.
    """
    comp_body_mask = np.zeros((h, w), dtype=np.uint8)
    el_masks: List[_CroppedMask] = []
    two_pin_is_horiz: Dict[int, bool] = {}
    pad_stroke = max(2, int(round(stroke_w * 0.65)))

    for idx, el in enumerate(comp_elements):
        bx, by, bw, bh = el.bbox
        ctype = el.comp_type
        if ctype in ("opamp", "opamp2") or (
            ctype == "ic" and str((el.annotations or {}).get("ic_shape") or "").lower() == "triangle"
        ):
            m = _paint_triangle_body(h, w, el, stroke_w)
        elif ctype in ("npn", "pnp", "njf", "pjf", "nmos", "pmos", "voltage", "current"):
            m = _paint_round_body(h, w, el, pad_stroke)
        elif ctype in ("cap", "varcap", "polcap"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            two_pin_is_horiz[idx] = is_horiz
            m = _paint_capacitor_body(el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype in ("res", "varres", "ind", "ind_tapped", "diode", "zener"):
            is_horiz = _infer_2pin_is_horiz(el, solid_bin)
            if ctype != "varres" and not _is_tapped_coil(el):
                two_pin_is_horiz[idx] = is_horiz
            m = _paint_axial_body(el, solid_bin, is_horiz, stroke_w, pad_stroke)
        elif ctype == "crystal":
            crystal_horiz: Optional[bool] = None
            if not _is_3pin_crystal(el):
                crystal_horiz = _infer_2pin_is_horiz(el, solid_bin)
                two_pin_is_horiz[idx] = crystal_horiz
            m = _paint_crystal_body(h, w, el, crystal_horiz, pad_stroke)
        elif ctype == "antenna":
            m = _CroppedMask.from_rect(h, w, bx - 1, by - 1, bx + bw + 1, by + max(1, bh - 4))
        elif ctype == "ic":
            m = _paint_ic_box_body(el, solid_bin, stroke_w, pad_stroke)
        else:
            m = _CroppedMask.empty(h, w)
        el_masks.append(m)
        m.stamp_or(comp_body_mask)

    for g in valid_gnds:
        gx, gy, gw, gh = g.bbox
        y0 = max(0, gy + max(1, int(round(gh * 0.15))))
        y1 = min(h, gy + gh + pad_stroke)
        x0 = max(0, gx - pad_stroke)
        x1 = min(w, gx + gw + pad_stroke)
        comp_body_mask[y0:y1, x0:x1] = 255

    return comp_body_mask, el_masks, two_pin_is_horiz


def _build_comp_owner_image(h: int, w: int, el_masks: Sequence[_MaskLike]) -> np.ndarray:
    """Build full-resolution int32 component-owner map (``-1`` outside component bodies)."""
    comp_owner = np.full((h, w), -1, dtype=np.int32)
    for c_idx, m in enumerate(el_masks):
        if isinstance(m, _CroppedMask):
            m.stamp_value(comp_owner, c_idx)
        else:
            comp_owner[m > 0] = c_idx
    return comp_owner


# ---------------------------------------------------------------------------
# Text, Bezel, Dot-Ink & Diagonal Rim Blocking/Zone Masks
# ---------------------------------------------------------------------------


def _build_dot_ink_mask(
    solid_bin: np.ndarray,
    gray: Optional[np.ndarray],
    bgr: Optional[np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Black-ink mask with chromatic red/pink highlight shading removed (for dot vs. crossing checks)."""
    h, w = solid_bin.shape[:2]
    if not (bgr is not None and bgr.ndim == 3 and bgr.shape[:2] == (h, w)):
        return None, None
    g_ref = gray if (gray is not None and gray.shape[:2] == (h, w)) else cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chromatic_red = chromatic_mask(bgr, "dot_chromatic", gray=g_ref)
    if not np.any(chromatic_red):
        return None, None
    dot_bin = np.where((solid_bin > 0) & (~chromatic_red), 255, 0).astype(np.uint8)
    dt_dot = cv2.distanceTransform(dot_bin, cv2.DIST_L2, 5)
    return dot_bin, dt_dot


def _strip_bezel_frames(wire_only_bin: np.ndarray, stroke_w: float) -> None:
    """In place: erase heavy mechanical bezel/enclosure frames (stroke >= 3.55 * wire stroke)
    when both horizontal and vertical ultra-thick bars are present. Shorter elongated thick
    bars near the confirmed frame are erased too; round junction dots are kept (aspect test).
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
    """Detect heavy mechanical bezel frames without mutating ``solid_bin``."""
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
    """Boolean pixel mask of OCR text boxes (``refdes``/``value``/``part_number``/``other``/``net``)."""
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
    comp_elements: Sequence[DetectedElement],
    stride: int,
    lh: int,
    lw: int,
) -> np.ndarray:
    """Lattice boolean mask tight around BJT/FET rims and 45-deg tilted diodes.

    Strictly avoids orthogonal H/V diodes, rotary switches, terminal posts, and
    distant neighboring wires/resistors so diagonal edges never short parallel
    orthogonal rails or bypass crossing armpits.
    """
    zone = np.zeros((lh, lw), dtype=np.bool_)
    for el in comp_elements:
        ct = el.comp_type
        if ct in _TRANSISTOR_TYPES:
            pad = max(6, min(14, int(round(0.14 * max(el.bbox[2], el.bbox[3])))))
        elif ct in ("diode", "zener") and _is_diagonal_element(el):
            pad = max(12, min(22, int(round(0.38 * max(el.bbox[2], el.bbox[3])))))
        else:
            continue
        bx, by, bw, bh = el.bbox
        r0, c0 = px_to_lat(bx - pad, by - pad, stride, lh, lw)
        r1, c1 = px_to_lat(bx + bw + pad, by + bh + pad, stride, lh, lw)
        zone[r0 : r1 + 1, c0 : c1 + 1] = True
    return zone


__all__ = [
    "_CroppedMask",
    "_build_comp_owner_image",
    "_build_component_body_masks",
    "_build_diag_zone_mask",
    "_build_dot_ink_mask",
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
    "_paint_axial_body",
    "_paint_capacitor_body",
    "_paint_crystal_body",
    "_paint_ic_box_body",
    "_paint_ic_pin_badges",
    "_paint_round_body",
    "_paint_triangle_body",
    "_strip_bezel_frames",
    "_triangle_body_polygon",
    "_vision_pin_points",
]
