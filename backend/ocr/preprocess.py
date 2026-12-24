"""Image preprocessing helpers for OCR (stipple cleanup, color resolution, red-ink detection)."""

from __future__ import annotations

import math
import re
from typing import List, Optional

import cv2
import numpy as np

from ..common.color import chromatic_mask
from ..common.scale import param as _sp
from backend.recognition.core.vector_graph import AnnotatedTextToken
from .common import _is_numeric_or_voltage_like, _set_token_extra


def _clean_stipple_for_ocr(rgb: np.ndarray, binary: np.ndarray) -> np.ndarray:
    """
    Whiten isolated halftone stipple dot fields in a temporary OCR-only RGB copy so
    RapidOCR cleanly reads labels sitting inside/beside vintage shading bands without
    touching crisp GIFs or modifying `binary`.
    """
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_lbl < 45:
        return rgb
    dot_ids: List[int] = []
    for i in range(1, n_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw_c = int(stats[i, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[i, cv2.CC_STAT_HEIGHT])
        if area <= 14 and bw_c <= 5 and bh_c <= 5:
            dot_ids.append(i)
    if len(dot_ids) < 40:
        return rgb
    lut = np.zeros(n_lbl, dtype=np.uint8)
    lut[dot_ids] = 255
    stipple_mask = lut[labels]
    dil = cv2.dilate(stipple_mask, np.ones((3, 3), np.uint8), iterations=1)
    clean_rgb = rgb.copy()
    clean_rgb[dil > 0] = 255
    return clean_rgb


def _resolve_color_bgr(
    gray: np.ndarray,
    bgr: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Return a 3-channel color BGR image when available (preferring explicit `bgr`)."""
    if bgr is not None and isinstance(bgr, np.ndarray) and bgr.ndim == 3 and bgr.shape[2] >= 3 and bgr.size > 0:
        return bgr
    if gray is not None and isinstance(gray, np.ndarray) and gray.ndim == 3 and gray.shape[2] >= 3 and gray.size > 0:
        return gray
    return None


def _is_red_ink_bbox(
    color_bgr: Optional[np.ndarray],
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    *,
    src_w: int,
    src_h: int,
) -> bool:
    """
    Detect red-ink DC bias voltage callouts on color service-manual schematics
    (Yamaha CR-620, Toshiba SA-725, etc.): samples foreground ink (`gray < 215`)
    and checks whether a clear majority of ink pixels are red-dominant
    (`R - max(G, B) >= 35` and `R >= 110`). Always returns False on grayscale scans.
    """
    if color_bgr is None or src_w <= 0 or src_h <= 0:
        return False
    ch, cw = color_bgr.shape[:2]
    if ch <= 0 or cw <= 0:
        return False
    if (cw, ch) != (src_w, src_h):
        sx = cw / float(src_w)
        sy = ch / float(src_h)
        x0 = max(0, min(cw - 1, int(math.floor(bx0 * sx))))
        y0 = max(0, min(ch - 1, int(math.floor(by0 * sy))))
        x1 = max(x0 + 1, min(cw, int(math.ceil(bx1 * sx))))
        y1 = max(y0 + 1, min(ch, int(math.ceil(by1 * sy))))
    else:
        x0 = max(0, min(cw - 1, int(bx0)))
        y0 = max(0, min(ch - 1, int(by0)))
        x1 = max(x0 + 1, min(cw, int(bx1)))
        y1 = max(y0 + 1, min(ch, int(by1)))

    patch = color_bgr[y0:y1, x0:x1, :3]
    if patch.size == 0:
        return False
    # Fast reject pure grayscale patches stored as 3-channel BGR
    if np.array_equal(patch[:, :, 0], patch[:, :, 2]):
        return False
    gray_p = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    fg = patch[gray_p < 215]
    if fg.shape[0] < 8:
        return False
    # R - max(G, B) >= 35 & R >= 110
    red_mask = chromatic_mask(fg, "red_ink_dc_voltage")
    return float(np.mean(red_mask)) >= _sp("color_dcv_majority_frac")


def _apply_red_ink_dc_voltage_filter(
    tok: AnnotatedTextToken,
    color_bgr: Optional[np.ndarray],
    *,
    src_w: int,
    src_h: int,
) -> bool:
    """
    If `tok` is a numeric/voltage-like string rendered in red ink on a color scan,
    re-tag it in place as `role='other'`, `extra={'dc_voltage_note': True, 'is_red_ink': True}`
    while preserving its clean text and bbox (so `ic_pin_extractor` can still read pin voltages).
    """
    if color_bgr is None:
        return False
    raw_s = (tok.raw_text or tok.text or "").strip()
    if not (_is_numeric_or_voltage_like(raw_s) or _is_numeric_or_voltage_like(tok.text or "")):
        return False
    tx, ty, tw, th = tok.bbox
    if not _is_red_ink_bbox(color_bgr, tx, ty, tx + tw, ty + th, src_w=src_w, src_h=src_h):
        return False
    clean_v = re.sub(r"^[\[\(\s,:;]+|[\]\)\s,:;]+$", "", raw_s)
    if clean_v:
        tok.text = clean_v
    tok.role = "other"
    tok.comp_hint = None
    tok.parsed_value = None
    _set_token_extra(tok, {"dc_voltage_note": True, "is_red_ink": True})
    return True
