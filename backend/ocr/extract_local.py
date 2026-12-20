"""Large-sheet local OCR: tile planning, per-crop OCR passes and token dedup."""

from __future__ import annotations

import logging
import math
import queue
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..common.scale import propagate
from ..vector_decomp.ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from ..vector_decomp.schema import AnnotatedTextToken, DetectedElement
from .engine import _get_ocr_worker_engines
from .common import (
    _extract_any_refdes_num_str,
    _has_ascii_alnum,
    _is_coil_loop_gibberish,
    _median_element_span,
    _point_in_any_rect,
    _set_token_extra,
    _strip_edge_noise,
)
from .repair import _repair_noisy_refdes_pair
from .classify import (
    _match_part_number,
    classify_text_token,
    classify_token_category,
    parse_shared_legend,
)
from .raw_box import (
    _dedup_raw_ocr_boxes,
    _extract_tokens_from_raw_box,
    _should_accept_raw_box_text,
    _should_keep_bare_value_token,
    _split_merged_raw_boxes_with_eocr,
)
from .preprocess import _apply_red_ink_dc_voltage_filter, _resolve_color_bgr
from .extract import (
    _extract_cc_residual_raw_items,
    _rescue_single_letter_subscript_probes,
    _run_native_schematic_ocr_pass,
)
from .rescue import _rescue_unlabeled_component_side_refdes
from .associate import _link_stacked_multi_refdes

_log = logging.getLogger("backend.vector_decomp.ocr_annotator")


# ---------------------------------------------------------------------------
# Public API 3 & 4: Detect-First Component-Guided Local OCR &
#                   Locality-Partitioned Large-Sheet Annotation (Strategy 2)
# ---------------------------------------------------------------------------

def _normalize_exclude_rects(
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]],
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """
    Normalize exclusion rectangles to clipped `(x0, y0, x1, y1)` full-image boxes.
    Accepts `(x0, y0, x1, y1)` primarily, and defensively converts `(x, y, w, h)` when
    `x1 <= x0` or `y1 <= y0` with positive extents.
    """
    out: List[Tuple[int, int, int, int]] = []
    if not exclude_rects:
        return out
    for rect in exclude_rects:
        if rect is None or len(rect) < 4:
            continue
        a, b, c, d = int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3])
        if c <= a or d <= b:
            if c > 0 and d > 0:
                x0, y0, x1, y1 = a, b, a + c, b + d
            else:
                continue
        else:
            x0, y0, x1, y1 = a, b, c, d
        x0 = max(0, min(img_w, x0))
        y0 = max(0, min(img_h, y0))
        x1 = max(0, min(img_w, x1))
        y1 = max(0, min(img_h, y1))
        if x1 > x0 and y1 > y0:
            out.append((x0, y0, x1, y1))
    return out


def _rect_excluded_fraction(
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    excl_rects: Sequence[Tuple[int, int, int, int]],
) -> float:
    """Upper-bound fraction of `(x0, y0, x1, y1)` covered by `excl_rects`."""
    area = float(max(1, (x1 - x0) * (y1 - y0)))
    inter_sum = 0.0
    for ex0, ey0, ex1, ey1 in excl_rects:
        iw = max(0, min(x1, ex1) - max(x0, ex0))
        ih = max(0, min(y1, ey1) - max(y0, ey0))
        if iw > 0 and ih > 0:
            inter_sum += float(iw * ih)
    return min(1.0, inter_sum / area)


def _extract_window_bounds(
    tw: Any, img_w: int, img_h: int
) -> Optional[Tuple[int, int, int, int, bool]]:
    """Duck-type a TileWindow dataclass, dict, or 4-tuple into `(x0, y0, x1, y1, active)`."""
    active = True
    if hasattr(tw, "x0") and hasattr(tw, "y0") and hasattr(tw, "x1") and hasattr(tw, "y1"):
        x0, y0, x1, y1 = int(tw.x0), int(tw.y0), int(tw.x1), int(tw.y1)
        active = bool(getattr(tw, "active", True))
    elif isinstance(tw, dict) and all(k in tw for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = int(tw["x0"]), int(tw["y0"]), int(tw["x1"]), int(tw["y1"])
        active = bool(tw.get("active", True))
    elif isinstance(tw, (tuple, list)) and len(tw) >= 4:
        a, b, c, d = int(tw[0]), int(tw[1]), int(tw[2]), int(tw[3])
        if c <= a or d <= b:
            if c > 0 and d > 0:
                x0, y0, x1, y1 = a, b, a + c, b + d
            else:
                return None
        else:
            x0, y0, x1, y1 = a, b, c, d
    else:
        return None
    x0 = max(0, min(img_w, x0))
    y0 = max(0, min(img_h, y0))
    x1 = max(0, min(img_w, x1))
    y1 = max(0, min(img_h, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1, active)


_CropSpec = Tuple[int, int, int, int, List[DetectedElement]]


def _axis_tile_starts(lo: int, hi: int, tile_sz: int, step: int) -> List[int]:
    """Start offsets of `tile_sz` windows covering `[lo, hi]` at `step`, last one flush with `hi`."""
    starts: List[int] = []
    v = lo
    while True:
        v_end = min(hi, v + tile_sz)
        v_st = max(lo, v_end - tile_sz) if (hi - lo) >= tile_sz else lo
        if not starts or v_st > starts[-1]:
            starts.append(v_st)
        if v_end >= hi:
            break
        v += step
    return starts


def _tighten_box_to_elements(
    xs: int,
    ys: int,
    xe: int,
    ye: int,
    sub_els: Sequence[DetectedElement],
    pad: int,
    full_frac: float,
) -> Tuple[int, int, int, int]:
    """Shrink a tile around its elements + `pad`; keep the full tile if the tight box covers >= `full_frac`."""
    ex0 = min(el.bbox[0] for el in sub_els)
    ey0 = min(el.bbox[1] for el in sub_els)
    ex1 = max(el.bbox[0] + el.bbox[2] for el in sub_els)
    ey1 = max(el.bbox[1] + el.bbox[3] for el in sub_els)
    tx0 = max(xs, ex0 - pad)
    ty0 = max(ys, ey0 - pad)
    tx1 = min(xe, ex1 + pad)
    ty1 = min(ye, ey1 + pad)
    if (tx1 - tx0) * (ty1 - ty0) >= full_frac * max(1, (xe - xs) * (ye - ys)):
        return xs, ys, xe, ye
    return tx0, ty0, tx1, ty1


def _subdivide_large_crop(
    rx0: int,
    ry0: int,
    rx1: int,
    ry1: int,
    local_els: Sequence[DetectedElement],
    *,
    target_tile_px: int,
    pad: int,
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int, List[DetectedElement]]]:
    """
    Tile an oversized active circuit box `(rx0, ry0, rx1, ry1)` into overlapping
    `~target_tile_px` windows, keeping ONLY sub-windows containing >= 1 element.
    """
    rw = rx1 - rx0
    rh = ry1 - ry0
    max_single = int(round(target_tile_px * 1.38))
    if rw <= max_single and rh <= max_single:
        return [(rx0, ry0, rx1, ry1, list(local_els))]

    tile_sz = max(320, int(target_tile_px))
    ov = max(140, min(tile_sz // 3, int(round(tile_sz * 0.24))))
    step = max(160, tile_sz - ov)
    xs_starts = _axis_tile_starts(rx0, rx1, tile_sz, step)
    ys_starts = _axis_tile_starts(ry0, ry1, tile_sz, step)

    out: List[Tuple[int, int, int, int, List[DetectedElement]]] = []
    for ys in ys_starts:
        ye = min(img_h, min(ry1, ys + tile_sz))
        for xs in xs_starts:
            xe = min(img_w, min(rx1, xs + tile_sz))
            sub_els = [
                el
                for el in local_els
                if (xs <= el.cx <= xe and ys <= el.cy <= ye)
                or (
                    el.bbox[0] < xe
                    and (el.bbox[0] + el.bbox[2]) > xs
                    and el.bbox[1] < ye
                    and (el.bbox[1] + el.bbox[3]) > ys
                )
            ]
            if not sub_els:
                continue
            # Tighten sparse corner tiles around their elements + generous label pad
            tx0, ty0, tx1, ty1 = _tighten_box_to_elements(xs, ys, xe, ye, sub_els, pad, 0.65)
            if tx1 > tx0 + 16 and ty1 > ty0 + 16:
                out.append((tx0, ty0, tx1, ty1, sub_els))
    return out


def _element_extent_arrays(els: Sequence[DetectedElement]) -> Tuple[np.ndarray, ...]:
    """`(cx, cy, x0, y0, x1, y1)` float64 arrays for vectorised window membership tests."""
    return (
        np.array([el.cx for el in els], dtype=np.float64),
        np.array([el.cy for el in els], dtype=np.float64),
        np.array([el.bbox[0] for el in els], dtype=np.float64),
        np.array([el.bbox[1] for el in els], dtype=np.float64),
        np.array([el.bbox[0] + el.bbox[2] for el in els], dtype=np.float64),
        np.array([el.bbox[1] + el.bbox[3] for el in els], dtype=np.float64),
    )


def _element_indices_in_box(
    extents: Tuple[np.ndarray, ...], x0: int, y0: int, x1: int, y1: int
) -> np.ndarray:
    """Indices of elements whose center lies in, or whose bbox overlaps, `(x0, y0, x1, y1)`."""
    e_cx, e_cy, e_x0, e_y0, e_x1, e_y1 = extents
    in_mask = (
        ((e_cx >= x0) & (e_cx <= x1) & (e_cy >= y0) & (e_cy <= y1))
        | ((e_x0 < x1) & (e_x1 > x0) & (e_y0 < y1) & (e_y1 > y0))
    )
    return np.nonzero(in_mask)[0]


def _collect_active_tile_windows(
    tile_windows: Sequence[Any],
    active_els: List[DetectedElement],
    *,
    img_w: int,
    img_h: int,
    excl_rects: Sequence[Tuple[int, int, int, int]],
) -> List[_CropSpec]:
    """Active, mostly non-excluded tile windows paired with the elements they contain."""
    extents = _element_extent_arrays(active_els)
    valid_wins: List[_CropSpec] = []
    for tw in tile_windows:
        bounds = _extract_window_bounds(tw, img_w, img_h)
        if bounds is None:
            continue
        wx0, wy0, wx1, wy1, is_active = bounds
        if not is_active:
            continue
        if excl_rects and _rect_excluded_fraction(wx0, wy0, wx1, wy1, excl_rects) >= 0.72:
            continue
        idxs = _element_indices_in_box(extents, wx0, wy0, wx1, wy1)
        if idxs.size == 0:
            continue
        valid_wins.append((wx0, wy0, wx1, wy1, [active_els[int(i)] for i in idxs]))
    return valid_wins


def _repack_dense_tile_windows(
    valid_wins: List[_CropSpec],
    *,
    img_w: int,
    img_h: int,
    excl_rects: Sequence[Tuple[int, int, int, int]],
    target_tile_px: int,
    pad: int,
) -> List[_CropSpec]:
    """
    On massive multi-tile sheets, re-pack the union of ONLY active element-bearing windows at a
    wider OCR stride (~1216px, ~160px seam overlap) so the same overlap band is not OCRed 2-4x
    and wide part numbers like 'HA1156W-P' / '2SA816' are not sliced across seams.
    """
    covered_ids: Set[str] = set()
    covered_els: List[DetectedElement] = []
    for _, _, _, _, wels in valid_wins:
        for el in wels:
            if el.id not in covered_ids:
                covered_ids.add(el.id)
                covered_els.append(el)

    # Exact multiple-of-32 tiles so DBNet runs at native 1.000x scale with zero rounding downscale.
    ocr_tile_sz = ((max(int(target_tile_px), 1216) + 31) // 32) * 32
    ocr_ov = max(160, min(224, int(round(ocr_tile_sz * 0.14))))
    ocr_step = max(320, ocr_tile_sz - ocr_ov)

    ux0 = max(0, min(w[0] for w in valid_wins))
    uy0 = max(0, min(w[1] for w in valid_wins))
    ux1 = min(img_w, max(w[2] for w in valid_wins))
    uy1 = min(img_h, max(w[3] for w in valid_wins))
    xs_starts = _axis_tile_starts(ux0, ux1, ocr_tile_sz, ocr_step)
    ys_starts = _axis_tile_starts(uy0, uy1, ocr_tile_sz, ocr_step)
    extents = _element_extent_arrays(covered_els)

    crops: List[_CropSpec] = []
    seen_crop_boxes: Set[Tuple[int, int, int, int]] = set()
    for ys in ys_starts:
        ye = min(img_h, min(uy1, ys + ocr_tile_sz))
        for xs in xs_starts:
            xe = min(img_w, min(ux1, xs + ocr_tile_sz))
            if excl_rects and _rect_excluded_fraction(xs, ys, xe, ye, excl_rects) >= 0.72:
                continue
            idxs = _element_indices_in_box(extents, xs, ys, xe, ye)
            if idxs.size == 0:
                continue
            sub_els = [covered_els[int(i)] for i in idxs]
            tx0, ty0, tx1, ty1 = _tighten_box_to_elements(xs, ys, xe, ye, sub_els, pad, 0.62)
            box_key = (tx0, ty0, tx1, ty1)
            if tx1 > tx0 + 16 and ty1 > ty0 + 16 and box_key not in seen_crop_boxes:
                seen_crop_boxes.add(box_key)
                crops.append((tx0, ty0, tx1, ty1, sub_els))
    return crops


def _crops_from_tile_windows(
    valid_wins: List[_CropSpec],
    *,
    img_w: int,
    img_h: int,
    target_tile_px: int,
    pad: int,
) -> List[_CropSpec]:
    """Small/moderate tile list: use each active window directly, tightened around its elements."""
    crops: List[_CropSpec] = []
    for wx0, wy0, wx1, wy1, win_els in valid_wins:
        ex0 = min(el.bbox[0] for el in win_els)
        ey0 = min(el.bbox[1] for el in win_els)
        ex1 = max(el.bbox[0] + el.bbox[2] for el in win_els)
        ey1 = max(el.bbox[1] + el.bbox[3] for el in win_els)

        border_slack = min(72, pad // 2)
        cx0 = max(max(0, wx0 - border_slack), ex0 - pad)
        cy0 = max(max(0, wy0 - border_slack), ey0 - pad)
        cx1 = min(min(img_w, wx1 + border_slack), ex1 + pad)
        cy1 = min(min(img_h, wy1 + border_slack), ey1 + pad)
        if (cx1 - cx0) * (cy1 - cy0) >= 0.65 * max(1, (wx1 - wx0) * (wy1 - wy0)):
            cx0, cy0, cx1, cy1 = wx0, wy0, wx1, wy1

        if (cx1 - cx0) > int(target_tile_px * 1.42) or (cy1 - cy0) > int(target_tile_px * 1.42):
            crops.extend(
                _subdivide_large_crop(
                    cx0, cy0, cx1, cy1, win_els,
                    target_tile_px=target_tile_px, pad=pad, img_w=img_w, img_h=img_h,
                )
            )
        elif cx1 > cx0 + 16 and cy1 > cy0 + 16:
            crops.append((cx0, cy0, cx1, cy1, win_els))
    return crops


def _cluster_elements_by_proximity(
    active_els: List[DetectedElement], med_span: float
) -> List[List[DetectedElement]]:
    """Union-find groups of elements whose centers lie within an adaptive cluster distance."""
    n_el = len(active_els)
    pts = np.array([[el.cx, el.cy] for el in active_els], dtype=np.float64)
    parent = list(range(n_el))

    def _find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    cluster_dist = max(240.0, min(520.0, 5.2 * med_span))
    if n_el > 1:
        tree = cKDTree(pts)
        for i, j in tree.query_pairs(r=cluster_dist):
            _union(int(i), int(j))

    groups: Dict[int, List[DetectedElement]] = defaultdict(list)
    for i, el in enumerate(active_els):
        groups[_find(i)].append(el)
    return list(groups.values())


def _crops_from_element_clusters(
    active_els: List[DetectedElement],
    *,
    img_w: int,
    img_h: int,
    target_tile_px: int,
    pad: int,
    med_span: float,
) -> List[_CropSpec]:
    """Adaptive element-guided spatial clustering when no tile windows are supplied."""
    crops: List[_CropSpec] = []
    for grp in _cluster_elements_by_proximity(active_els, med_span):
        gx0 = max(0, min(el.bbox[0] for el in grp) - pad)
        gy0 = max(0, min(el.bbox[1] for el in grp) - pad)
        gx1 = min(img_w, max(el.bbox[0] + el.bbox[2] for el in grp) + pad)
        gy1 = min(img_h, max(el.bbox[1] + el.bbox[3] for el in grp) + pad)
        if gx1 <= gx0 + 16 or gy1 <= gy0 + 16:
            continue
        crops.extend(
            _subdivide_large_crop(
                gx0, gy0, gx1, gy1, grp,
                target_tile_px=target_tile_px, pad=pad, img_w=img_w, img_h=img_h,
            )
        )
    return crops


def _plan_local_ocr_crops(
    img_w: int,
    img_h: int,
    elements: Sequence[DetectedElement],
    *,
    excl_rects: Sequence[Tuple[int, int, int, int]],
    tile_windows: Optional[Sequence[Any]],
    target_tile_px: int,
    med_span: float,
) -> List[Tuple[int, int, int, int, List[DetectedElement]]]:
    """
    Build tight active circuit OCR crops around detected `elements`, skipping
    blank regions, empty tiles, and `excl_rects`.
    """
    active_els = [
        el for el in elements if not _point_in_any_rect(el.cx, el.cy, excl_rects)
    ]
    if not active_els:
        return []
    pad = max(120, min(260, int(round(2.8 * med_span))))

    if not tile_windows:
        return _crops_from_element_clusters(
            active_els, img_w=img_w, img_h=img_h,
            target_tile_px=target_tile_px, pad=pad, med_span=med_span,
        )

    valid_wins = _collect_active_tile_windows(
        tile_windows, active_els, img_w=img_w, img_h=img_h, excl_rects=excl_rects
    )
    if not valid_wins:
        return []
    # > 14 active vision tiles (with ~28% vision overlap): re-pack at a wider OCR stride.
    if len(valid_wins) > 14:
        return _repack_dense_tile_windows(
            valid_wins, img_w=img_w, img_h=img_h, excl_rects=excl_rects,
            target_tile_px=target_tile_px, pad=pad,
        )
    return _crops_from_tile_windows(
        valid_wins, img_w=img_w, img_h=img_h, target_tile_px=target_tile_px, pad=pad
    )


def _prepare_local_ocr_crop(
    crop_bgr: np.ndarray,
    crop_bin: Optional[np.ndarray],
    crop_x0: int,
    crop_y0: int,
    local_els: Sequence[DetectedElement],
    excl_rects: Sequence[Tuple[int, int, int, int]],
    *,
    med_span: float,
) -> Tuple[np.ndarray, bool]:
    """
    Prepare a clean OCR-only BGR image for an active circuit crop:
      1. Whiten any slice intersecting `excl_rects`.
      2. Whiten 2D clustered halftone stipple dots (protecting isolated decimal points!).
      3. CC-safe shrunken component-core masking: whiten ONLY continuous/solid graphic
         symbol cores inside high-confidence non-container symbols so coil loops ('0000')
         and zigzag clutter disappear while adjacent labels, internal IEC values, DIP IC
         labels (`HA1137`, `HA1156W`), and medium-conf text-ghosts (`2SA733`) stay 100% intact!
    Returns `(clean_bgr, has_vertical_symbol_hint)`.
    """
    h, w = crop_bgr.shape[:2]
    clean = crop_bgr.copy()

    # 1. Mask out any excluded-rect intersection inside this crop
    for ex0, ey0, ex1, ey1 in excl_rects:
        lx0 = max(0, ex0 - crop_x0)
        ly0 = max(0, ey0 - crop_y0)
        lx1 = min(w, ex1 - crop_x0)
        ly1 = min(h, ey1 - crop_y0)
        if lx1 > lx0 and ly1 > ly0:
            clean[ly0:ly1, lx0:lx1] = 255

    # Local foreground mask for stipple + CC-safe symbol-core masking
    if crop_bin is not None and crop_bin.shape[:2] == (h, w):
        ink = (crop_bin > 0).astype(np.uint8) * 255
    else:
        gray_c = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        ink = (gray_c < 178).astype(np.uint8) * 255

    # Single connected-components pass reused for both stipple cleaning and symbol masking
    n_cc, cc_lbl, cc_stats, cc_cent = cv2.connectedComponentsWithStats(ink, connectivity=8)

    # 2. Optional 2D-clustered halftone stipple cleaning (skip on low-DPI tiny fonts where glyphs are <=14px)
    if med_span >= 34.0 and n_cc >= 55:
        areas = cc_stats[1:, cv2.CC_STAT_AREA]
        cws = cc_stats[1:, cv2.CC_STAT_WIDTH]
        chs = cc_stats[1:, cv2.CC_STAT_HEIGHT]
        is_dot = (areas >= 1) & (areas <= 16) & (cws <= 5) & (chs <= 5) & ~(
            (np.maximum(cws, chs) >= 4) & (np.minimum(cws, chs) == 1)
        )
        dot_indices = np.nonzero(is_dot)[0] + 1
        if dot_indices.size >= 45:
            # Verify 2D periodic neighborhood via O(HW) box filter so decimal points in '0.01' / '3.3K' stay safe!
            dot_pts = np.zeros((h, w), dtype=np.float32)
            xs_d = np.clip(np.round(cc_cent[dot_indices, 0]).astype(np.int32), 0, w - 1)
            ys_d = np.clip(np.round(cc_cent[dot_indices, 1]).astype(np.int32), 0, h - 1)
            dot_pts[ys_d, xs_d] = 1.0
            density = cv2.boxFilter(dot_pts, cv2.CV_32F, (35, 35), normalize=False)
            clustered = dot_indices[density[ys_d, xs_d] >= 5.0]
            if clustered.size >= 30:
                lut = np.zeros(n_cc, dtype=np.uint8)
                lut[clustered] = 255
                stipple_mask = lut[cc_lbl]
                k3 = np.ones((3, 3), np.uint8)
                stipple_dil = cv2.dilate(stipple_mask, k3, iterations=1)
                # Guard real text/symbol strokes AND their 1px anti-aliased halos so '7'/'8' never erode!
                real_ink = cv2.bitwise_and(ink, cv2.bitwise_not(stipple_mask))
                stroke_guard = cv2.dilate(real_ink, k3, iterations=1)
                clean[stipple_mask > 0] = 255
                clean[(stipple_dil > 0) & (stroke_guard == 0)] = 255

    # 3. CC-safe shrunken component-core masking
    mask = np.zeros((h, w), dtype=np.uint8)
    has_vertical_symbol_hint = False
    _MASKABLE_TYPES = {
        "ind",
        "res",
        "diode",
        "zener",
        "npn",
        "pnp",
        "njf",
        "pjf",
        "nmos",
        "pmos",
        "gnd",
    }
    for el in local_els:
        ct = el.comp_type
        ex, ey, bw, bh = el.bbox
        if bh > 1.15 * bw or (
            ct in ("res", "varres", "cap", "polcap", "varcap", "ind", "diode", "zener", "transformer")
            and bh >= 0.90 * bw
        ):
            has_vertical_symbol_hint = True

        # Never mask ICs, op-amps, sources, transformers, antennas, caps, or medium-conf detections
        # (prevents erasing internal IC names like HA1137/HA1156W or YOLO text-ghosts over 2SA733!)
        if ct not in _MASKABLE_TYPES or float(el.confidence) < 0.75:
            continue
        if bw < 22 or bh < 22 or (max(bw, bh) > 160 and ct != "ind"):
            continue

        lx = ex - crop_x0
        ly = ey - crop_y0
        if lx + bw <= 0 or ly + bh <= 0 or lx >= w or ly >= h:
            continue

        # Protect European IEC hollow rectangular resistors that carry internal value text
        if ct == "res":
            if el.vector_evidence.get("iec_rect"):
                continue
            if min(bw, bh) >= 26:
                ry0 = max(0, ly + 6)
                ry1 = min(h, ly + bh - 6)
                rx0 = max(0, lx + 6)
                rx1 = min(w, lx + bw - 6)
                if ry1 > ry0 and rx1 > rx0:
                    if float(np.mean(ink[ry0:ry1, rx0:rx1] > 0)) < 0.10:
                        continue

        ix = max(6, int(round(bw * 0.28)))
        iy = max(6, int(round(bh * 0.28)))
        x0 = max(0, lx + ix)
        y0 = max(0, ly + iy)
        x1 = min(w, lx + bw - ix)
        y1 = min(h, ly + bh - iy)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        sub_lbl = cc_lbl[y0:y1, x0:x1]
        uniq = np.unique(sub_lbl)
        if uniq.size <= 1:
            continue
        major = max(bw, bh)
        min_span = max(42, int(round(0.65 * major)))
        sub_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for cid_np in uniq:
            cid = int(cid_np)
            if cid == 0:
                continue
            cw_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
            ch_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
            area_c = int(cc_stats[cid, cv2.CC_STAT_AREA])
            # Only mask continuous wire-attached symbol bodies / solid thick cores, NEVER isolated text glyphs
            if max(cw_c, ch_c) >= min_span or area_c >= 320:
                sub_mask[sub_lbl == cid] = 255
        if np.any(sub_mask):
            # Light 1px halo dilation clipped strictly inside the shrunken interior core
            sub_dil = cv2.dilate(sub_mask, np.ones((3, 3), np.uint8), iterations=1)
            mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], sub_dil)

    if np.any(mask):
        clean[mask > 0] = 255
    return clean, has_vertical_symbol_hint


def _has_vertical_text_candidates(
    crop_bgr: np.ndarray,
    raw_0deg: Sequence[Tuple[Any, ...]],
    has_vertical_symbol_hint: bool,
) -> bool:
    """
    Decide cheaply whether a crop needs a selective 90° CW vertical OCR pass:
      - True if any local symbol is vertically oriented, OR
      - True if the 0° pass spotted any tall non-gibberish vertical text box, OR
      - True if small text-sized CCs form vertical stacks outside already-read horizontal boxes.
    """
    if has_vertical_symbol_hint:
        return True
    for item in raw_0deg:
        box, txt, sc = item[0], item[1], item[2]
        if sc < 0.30 or _is_coil_loop_gibberish(txt):
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        bw = max(xs) - min(xs)
        bh = max(ys) - min(ys)
        if bh > 1.15 * max(1.0, bw):
            return True

    # Cheap fallback check: stacked text-sized CCs outside 0° horizontal boxes
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    ink = (gray < 178).astype(np.uint8) * 255
    for item in raw_0deg:
        box, sc = item[0], item[2]
        if sc < 0.35:
            continue
        xs = [int(pt[0]) for pt in box]
        ys = [int(pt[1]) for pt in box]
        bx0, bx1 = max(0, min(xs) - 2), min(w, max(xs) + 2)
        by0, by1 = max(0, min(ys) - 2), min(h, max(ys) + 2)
        if (bx1 - bx0) > 1.15 * max(1, by1 - by0):
            ink[by0:by1, bx0:bx1] = 0

    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if n_cc <= 3:
        return False
    glyph_pts: List[Tuple[float, float]] = []
    for cid in range(1, n_cc):
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if 4 <= cw <= 42 and 4 <= ch <= 42 and 12 <= area <= 650:
            glyph_pts.append((float(cents[cid, 0]), float(cents[cid, 1])))
    if len(glyph_pts) < 3:
        return False
    # Look for >=3 vertically aligned glyphs (narrow dx, consecutive dy)
    glyph_pts.sort(key=lambda p: (int(p[0] // 14), p[1]))
    for i in range(len(glyph_pts) - 2):
        x0, y0 = glyph_pts[i]
        run = 1
        prev_y = y0
        for j in range(i + 1, min(len(glyph_pts), i + 10)):
            xj, yj = glyph_pts[j]
            if abs(xj - x0) <= 16.0 and 5.0 <= (yj - prev_y) <= 38.0:
                run += 1
                prev_y = yj
                if run >= 3:
                    return True
    return False


def _run_selective_90cw_ocr(
    eng: Any,
    crop_bgr: np.ndarray,
    raw_0deg: Sequence[Tuple[Any, ...]],
    *,
    recall_config: Optional[OCRRecallConfig] = None,
    return_meta: bool = False,
) -> List[Tuple[Any, ...]]:
    """
    Compatibility wrapper: with native 5-class `SchematicOCREngine`, vertical labels
    (`text_V` / `text_sub_V`) are already detected and recognized in the primary
    `_run_native_schematic_ocr_pass` without destructive H-pass whitening. Returns
    vertical-only native items if invoked directly.
    """
    cfg = get_ocr_recall_config(recall_config)
    rich = [
        item
        for item in _run_native_schematic_ocr_pass(eng, crop_bgr, cfg)
        if item[3] in ("V", "V_DOWN")
    ]
    if return_meta:
        return rich
    return [(b, t, s, d) for b, t, s, d, _ in rich]


def _merge_part_number_meta(winner: AnnotatedTextToken, loser: AnnotatedTextToken) -> None:
    """Carry a merged-away duplicate's longer RefDes list and trailing 'xN' multiplier onto a part number."""
    if winner.role != "part_number":
        return
    if len(loser.refdes_list) > len(winner.refdes_list):
        winner.refdes_list = list(loser.refdes_list)
    m_lm = re.search(r"(?i)[x×]\s*([2-6])\s*$", (loser.raw_text or "").strip())
    if m_lm and not re.search(r"(?i)[x×]\s*[2-6]\s*$", (winner.raw_text or "").strip()):
        winner.raw_text = f"{(winner.raw_text or winner.text).strip()} x{m_lm.group(1)}"


def _dedup_local_tokens(
    tokens: Sequence[AnnotatedTextToken],
) -> List[AnnotatedTextToken]:
    """
    O(M) spatial-hashed seam deduplication for `AnnotatedTextToken`s across overlapping
    circuit tiles:
      - Merges same-role duplicates when `IoU >= 0.45`, OR `center_dist <= 16px` with
        same normalized text, OR clipped seam substrings (`contain >= 0.78`), keeping
        highest score (and preferring unclipped full strings over edge-clipped fragments).
      - Suppresses `'other'` tokens overlapping a valid domain token (`IoU >= 0.45`).
      - NEVER merges two distinct domain roles (preserves glued `R60` + `3.6k` pairs and
        shared `multi_refdes` + `part_number` pairs!).
    """
    if len(tokens) <= 1:
        return list(tokens)

    role_rank = {
        "part_number": 5,
        "multi_refdes": 5,
        "refdes": 4,
        "value": 3,
        "net": 3,
        "other": 0,
    }

    def _norm_txt(t: AnnotatedTextToken) -> str:
        return re.sub(r"\s+", "", t.text.strip().upper())

    def _sort_key(t: AnnotatedTextToken) -> Tuple[int, float, int]:
        # Domain roles first; within same role sort strictly by score (with tiny tie-break on text length)
        is_domain = 1 if role_rank.get(t.role, 0) > 0 else 0
        hint_bonus = 0.04 if (t.role == "value" and t.comp_hint is not None) else 0.0
        return (is_domain, round(float(t.score) + hint_bonus, 6), len(_norm_txt(t)))

    ordered = sorted(tokens, key=_sort_key, reverse=True)
    cell = 64.0
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept: List[AnnotatedTextToken] = []
    kept_norms: List[str] = []

    for tok in ordered:
        x0, y0, bw, bh = tok.bbox
        x1, y1 = x0 + bw, y0 + bh
        area = float(max(1, bw * bh))
        tnorm = _norm_txt(tok)

        gx0, gy0 = int(math.floor((x0 - 20.0) / cell)), int(math.floor((y0 - 20.0) / cell))
        gx1, gy1 = int(math.floor((x1 + 20.0) / cell)), int(math.floor((y1 + 20.0) / cell))

        cand_idxs: Set[int] = set()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                for idx in grid.get((gx, gy), ()):
                    cand_idxs.add(idx)

        suppressed = False
        replace_idx: Optional[int] = None

        for idx in cand_idxs:
            kt = kept[idx]
            kx0, ky0, kbw, kbh = kt.bbox
            kx1, ky1 = kx0 + kbw, ky0 + kbh
            karea = float(max(1, kbw * kbh))
            knorm = kept_norms[idx]

            iw = max(0, min(x1, kx1) - max(x0, kx0))
            ih = max(0, min(y1, ky1) - max(y0, ky0))
            inter = float(iw * ih)
            iou = inter / max(1.0, area + karea - inter)
            contain_min = inter / max(1.0, min(area, karea))
            cdist = math.hypot(tok.cx - kt.cx, tok.cy - kt.cy)

            if tok.role == kt.role:
                same_txt = (tnorm == knorm and tnorm != "")
                is_sub = (
                    tnorm != knorm
                    and len(tnorm) >= 2
                    and len(knorm) >= 2
                    and (tnorm in knorm or knorm in tnorm)
                )
                if (
                    iou >= 0.45
                    or (same_txt and cdist <= 16.0)
                    or (same_txt and iou >= 0.25)
                    or (is_sub and contain_min >= 0.78)
                ):
                    # If the incoming token is strictly longer (unclipped seam read) and within 0.22 score, prefer it!
                    if is_sub and len(tnorm) > len(knorm) and (tok.score + 0.22 >= kt.score):
                        _merge_part_number_meta(tok, kt)
                        replace_idx = idx
                        break
                    _merge_part_number_meta(kt, tok)
                    suppressed = True
                    break
            elif tok.role == "other" and kt.role != "other":
                if iou >= 0.45 or contain_min >= 0.78:
                    suppressed = True
                    break
            elif kt.role == "refdes" and tok.role == "value" and tok.comp_hint is None:
                # Suppress seam-clipped bare-int duplicate contained inside a covering RefDes
                # (e.g. '220' inside 'R220', '309' inside 'R309', '100' inside 'R100')!
                k_ref_num = _extract_any_refdes_num_str(kt.text)
                if k_ref_num is not None and tnorm == k_ref_num and (contain_min >= 0.45 or iou >= 0.35):
                    suppressed = True
                    break
            elif tok.role == "refdes" and kt.role in ("value", "other") and kt.comp_hint is None:
                t_ref_num = _extract_any_refdes_num_str(tok.text)
                if t_ref_num is not None and knorm == t_ref_num and (contain_min >= 0.45 or iou >= 0.35):
                    replace_idx = idx
                    break
            # Distinct non-'other' domain roles are NEVER merged!

        if suppressed:
            continue

        if replace_idx is not None:
            kept[replace_idx] = tok
            kept_norms[replace_idx] = tnorm
            slot = replace_idx
        else:
            slot = len(kept)
            kept.append(tok)
            kept_norms.append(tnorm)
        for gy in range(int(math.floor(y0 / cell)), int(math.floor(y1 / cell)) + 1):
            for gx in range(int(math.floor(x0 / cell)), int(math.floor(x1 / cell)) + 1):
                grid[(gx, gy)].append(slot)

    return kept


_RawItem = Tuple[List[List[float]], str, float, str, Dict[str, Any]]

# Component types whose solid symbol cores are masked before the CC residual text pass.
_LOCAL_CC_MASKABLE_TYPES = {
    "ind", "res", "diode", "zener", "npn", "pnp", "njf", "pjf", "nmos", "pmos", "gnd",
}
# Garbled near-part-number fragments that still deserve a high-resolution callout polish.
_CALLOUT_NEAR_PN_RE = re.compile(
    r"(?i)(?:2[S5][ABCDKJ]\d|1[S5]\d{3}|ERC[0-9OQIL]{2}|W[O0]6[A-C]|STV\d|"
    r"[WB]Z-?\d{2,3}|TA7\d{3}|HA1\d{3}|S[ABCDKJ]\d{3})"
)


@dataclass
class _LocalOcrContext:
    """Sheet-wide state shared by every local OCR crop / callout worker."""

    gray: np.ndarray
    binary: Optional[np.ndarray]
    is_color: bool
    color_bgr: Optional[np.ndarray]
    h: int
    w: int
    excl_rects: List[Tuple[int, int, int, int]]
    med_span: float
    cfg: OCRRecallConfig
    target_tile_px: int
    base_scale: float
    min_emit_score: float
    engines: List[Any]
    eng_queue: "queue.Queue[Any]"


def _local_base_scale(med_span: float) -> float:
    """
    Font sweet-spot scale from the median component span: NEVER downscale (< 1.0x destroys thin
    strokes, subscripts and fine part numbers); small low-DPI fonts are upscaled up to 2.0x.
    """
    if med_span < 32.0:
        return min(2.0, 48.0 / max(12.0, med_span))
    return 1.0


def _map_over_engines(fn: Any, items: Sequence[Any], n_engines: int) -> List[AnnotatedTextToken]:
    """Run `fn` over `items` (serially or on an engine-sized thread pool), concatenating results in order."""
    out: List[AnnotatedTextToken] = []
    if n_engines <= 1 or len(items) <= 1:
        for item in items:
            out.extend(fn(item))
    else:
        with ThreadPoolExecutor(max_workers=n_engines) as pool:
            for res in pool.map(propagate(fn), items):
                out.extend(res)
    return out


def _slice_crop_images(
    ctx: _LocalOcrContext, cx0: int, cy0: int, cx1: int, cy1: int
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """`(crop_bgr, crop_color_bgr, crop_bin)` views of the sheet for one crop."""
    if ctx.is_color:
        crop_bgr = ctx.gray[cy0:cy1, cx0:cx1]
    else:
        crop_bgr = cv2.cvtColor(ctx.gray[cy0:cy1, cx0:cx1], cv2.COLOR_GRAY2BGR)
    crop_color_bgr = (
        ctx.color_bgr[cy0:cy1, cx0:cx1]
        if (ctx.color_bgr is not None and ctx.color_bgr.shape[:2] == (ctx.h, ctx.w))
        else None
    )
    crop_bin = (
        ctx.binary[cy0:cy1, cx0:cx1]
        if (ctx.binary is not None and ctx.binary.shape[:2] == (ctx.h, ctx.w))
        else None
    )
    return crop_bgr, crop_color_bgr, crop_bin


def _scale_crop_for_ocr(
    ctx: _LocalOcrContext, clean_bgr: np.ndarray, cw_orig: int, ch_orig: int
) -> Tuple[float, np.ndarray]:
    """Effective crop scale (ALWAYS >= 1.0x, capped by a max side) and the resized work image."""
    scale = max(1.0, ctx.base_scale)
    max_dim_limit = int(round(max(ctx.target_tile_px, 1216) * 1.45))
    if scale > 1.0 and max(cw_orig, ch_orig) * scale > max_dim_limit:
        scale = max(1.0, max_dim_limit / float(max(cw_orig, ch_orig)))
    if scale > 1.05:
        work_bgr = cv2.resize(
            clean_bgr,
            (max(1, int(round(cw_orig * scale))), max(1, int(round(ch_orig * scale)))),
            interpolation=cv2.INTER_CUBIC,
        )
        return scale, work_bgr
    return 1.0, clean_bgr


def _run_crop_ocr_passes(
    ctx: _LocalOcrContext,
    work_bgr: np.ndarray,
    clean_bgr: np.ndarray,
    crop_bin: Optional[np.ndarray],
    crop_color_bgr: Optional[np.ndarray],
    scale: float,
    cx0: int,
    cy0: int,
    local_els: Sequence[DetectedElement],
) -> List[_RawItem]:
    """Native H+V pass plus optional CC residual pass, in work-image (scaled) coordinates; [] on failure."""
    cfg = ctx.cfg
    raw_scaled_all: List[_RawItem] = []
    eng = ctx.eng_queue.get()
    try:
        raw_scaled_all.extend(_run_native_schematic_ocr_pass(eng, work_bgr, cfg))

        # Optional wire-erased CC residual text proposal pass on clean unpadded crop
        if cfg.enable_cc_residual_pass and cfg.cc_enable_local_crops:
            inv_sc_cc = 1.0 / scale
            existing_crop_space = [
                ([[pt[0] * inv_sc_cc, pt[1] * inv_sc_cc] for pt in it[0]], it[1], it[2], it[3])
                for it in raw_scaled_all
            ]
            local_mask_boxes = [
                (el.bbox[0] - cx0, el.bbox[1] - cy0, el.bbox[2], el.bbox[3])
                for el in local_els
                if el.comp_type in _LOCAL_CC_MASKABLE_TYPES
                and float(el.confidence) >= 0.75
                and not (el.comp_type == "res" and el.vector_evidence.get("iec_rect"))
            ]
            cc_items = _extract_cc_residual_raw_items(
                clean_bgr,
                crop_bin,
                existing_crop_space,
                cfg,
                color_bgr=crop_color_bgr,
                eng=eng,
                component_bboxes=local_mask_boxes,
            )
            for box, txt, sc, tdir, meta in cc_items:
                sc_pts = [[float(pt[0]) * scale, float(pt[1]) * scale] for pt in box]
                raw_scaled_all.append((sc_pts, txt, sc, tdir, meta))
    except Exception:
        return []
    finally:
        ctx.eng_queue.put(eng)
    return raw_scaled_all


def _dedup_crop_raw_items(
    ctx: _LocalOcrContext,
    raw_scaled_all: List[_RawItem],
    scale: float,
    clean_bgr: np.ndarray,
    cx0: int,
    cy0: int,
) -> List[_RawItem]:
    """
    Map raw boxes back to crop-local coordinates, dedup, optionally split merged RefDes+Value boxes
    at clean whitespace valleys, then shift into full-sheet coordinates.
    """
    inv_s = 1.0 / scale
    raw_local: List[_RawItem] = []
    for box, txt, sc, tdir, meta in raw_scaled_all:
        lpts = [[pt[0] * inv_s, pt[1] * inv_s] for pt in box]
        raw_local.append((lpts, txt, sc, tdir, meta))

    deduped_local = _dedup_raw_ocr_boxes(raw_local, return_meta=True)
    if ctx.cfg.enable_merged_box_split:
        deduped_local = _split_merged_raw_boxes_with_eocr(clean_bgr, deduped_local, ctx.cfg)

    return [
        ([[pt[0] + cx0, pt[1] + cy0] for pt in box], txt, sc, tdir, meta)
        for box, txt, sc, tdir, meta in deduped_local
    ]


def _raw_item_to_crop_tokens(
    ctx: _LocalOcrContext,
    item: _RawItem,
    cw_orig: int,
    ch_orig: int,
) -> List[AnnotatedTextToken]:
    """Filter one full-sheet raw OCR box and turn it into classified tokens ([] when rejected)."""
    box, raw_txt, score, tdir, meta = item
    cfg, w, h, excl_rects = ctx.cfg, ctx.w, ctx.h, ctx.excl_rects
    if meta.get("is_prose") or meta.get("class_name") == "text_prose":
        has_legend_or_pn = bool(
            raw_txt.strip()
            and (
                parse_shared_legend(raw_txt) is not None
                or _match_part_number(_strip_edge_noise(raw_txt.replace(" ", ""))) is not None
            )
        )
        if not has_legend_or_pn:
            return []
    if (score < ctx.min_emit_score and not meta.get("eocr_verified")) or not raw_txt.strip():
        return []
    if not _has_ascii_alnum(raw_txt) or _is_coil_loop_gibberish(raw_txt):
        return []

    xs = [int(round(pt[0])) for pt in box]
    ys = [int(round(pt[1])) for pt in box]
    bx0, bx1 = max(0, min(xs)), min(w, max(xs))
    by0, by1 = max(0, min(ys)), min(h, max(ys))
    bw_b, bh_b = bx1 - bx0, by1 - by0
    if bw_b <= 1 or bh_b <= 1:
        return []

    # Exclude tokens whose center lies inside any exclude_rect
    if excl_rects and _point_in_any_rect(bx0 + 0.5 * bw_b, by0 + 0.5 * bh_b, excl_rects):
        return []

    is_vert_lbl = (tdir in ("V", "V_DOWN")) or (bh_b > bw_b * 1.35 and bw_b <= max(85, int(cw_orig * 0.16)))
    # Skip giant non-legend prose banners relative to crop scale
    has_inline_pn = any(
        _match_part_number(re.sub(r"(?i)[x×]\d+$", "", _strip_edge_noise(wp.split(",")[-1]).rstrip(".,;:"))) is not None
        for wp in re.split(r"[\s=]+", raw_txt.strip())
        if wp
    )
    if (
        (bw_b > max(460, int(cw_orig * 0.58)) or (bh_b > max(180, int(ch_orig * 0.28)) and not is_vert_lbl))
        and parse_shared_legend(raw_txt) is None
        and not has_inline_pn
    ):
        return []

    stripped_alnum = re.sub(r"[^A-Za-z0-9]", "", raw_txt)
    is_subscript_probe_only = False
    if not _should_accept_raw_box_text(raw_txt, score, meta, cfg):
        if (
            len(stripped_alnum) == 1
            and stripped_alnum.upper() in ("R", "C", "L", "Q", "D")
            and bw_b >= 28
            and bh_b >= 28
            and score >= 0.34
        ):
            is_subscript_probe_only = True
        else:
            return []

    new_toks = _extract_tokens_from_raw_box(raw_txt, bx0, by0, bx1, by1, score)
    eff_dir = tdir if tdir in ("V", "V_DOWN") else ("V" if bh_b > bw_b * 1.45 else "H")
    eff_angle = 90.0 if eff_dir == "V" else (270.0 if eff_dir == "V_DOWN" else 0.0)
    out: List[AnnotatedTextToken] = []
    for t in new_toks:
        t.direction = eff_dir
        t.angle_deg = eff_angle
        if meta.get("source"):
            _set_token_extra(t, {"source": meta["source"]})
        if is_subscript_probe_only:
            _set_token_extra(t, {"_subscript_probe_only": True})
        if ctx.color_bgr is not None:
            _apply_red_ink_dc_voltage_filter(t, ctx.color_bgr, src_w=w, src_h=h)
        if not _should_keep_bare_value_token(t, meta, cfg):
            continue
        if excl_rects and _point_in_any_rect(t.cx, t.cy, excl_rects):
            continue
        t.category = classify_token_category(t)
        out.append(t)
    return out


def _process_local_crop(ctx: _LocalOcrContext, crop_spec: _CropSpec) -> List[AnnotatedTextToken]:
    """Preprocess, OCR, dedup and tokenize one planned crop."""
    cx0, cy0, cx1, cy1, local_els = crop_spec
    cw_orig, ch_orig = cx1 - cx0, cy1 - cy0
    if cw_orig <= 4 or ch_orig <= 4:
        return []

    crop_bgr, crop_color_bgr, crop_bin = _slice_crop_images(ctx, cx0, cy0, cx1, cy1)
    clean_bgr, _has_vert_hint = _prepare_local_ocr_crop(
        crop_bgr, crop_bin, cx0, cy0, local_els, ctx.excl_rects, med_span=ctx.med_span,
    )
    scale, work_bgr = _scale_crop_for_ocr(ctx, clean_bgr, cw_orig, ch_orig)
    raw_scaled_all = _run_crop_ocr_passes(
        ctx, work_bgr, clean_bgr, crop_bin, crop_color_bgr, scale, cx0, cy0, local_els
    )
    if not raw_scaled_all:
        return []

    crop_tokens: List[AnnotatedTextToken] = []
    for item in _dedup_crop_raw_items(ctx, raw_scaled_all, scale, clean_bgr, cx0, cy0):
        crop_tokens.extend(_raw_item_to_crop_tokens(ctx, item, cw_orig, ch_orig))
    return crop_tokens


def _collect_callout_boxes(
    ctx: _LocalOcrContext, tokens: Sequence[AnnotatedTextToken]
) -> List[Tuple[int, int, int, int]]:
    """Padded sheet boxes around part-number (or near-part-number) callout tokens."""
    w, h, excl_rects = ctx.w, ctx.h, ctx.excl_rects
    raw_callout_boxes: List[Tuple[int, int, int, int]] = []
    for t in tokens:
        if t.role == "part_number" or (
            t.role == "other" and _CALLOUT_NEAR_PN_RE.search(t.raw_text or t.text)
        ):
            tx0, ty0, tbw, tbh = t.bbox
            rx0 = max(0, tx0 - 150)
            ry0 = max(0, ty0 - 80)
            rx1 = min(w, tx0 + tbw + 140)
            ry1 = min(h, ty0 + tbh + 45)
            if excl_rects and _rect_excluded_fraction(rx0, ry0, rx1, ry1, excl_rects) >= 0.72:
                continue
            if rx1 > rx0 + 16 and ry1 > ry0 + 16:
                raw_callout_boxes.append((rx0, ry0, rx1, ry1))
    return raw_callout_boxes


def _merge_callout_boxes(
    raw_callout_boxes: List[Tuple[int, int, int, int]]
) -> List[Tuple[int, int, int, int]]:
    """Merge overlapping/adjacent callout boxes (capped at ~680x460 so each stays tight)."""
    merged_callouts: List[Tuple[int, int, int, int]] = []
    for box in sorted(raw_callout_boxes):
        bx0, by0, bx1, by1 = box
        placed = False
        for idx_m, (mx0, my0, mx1, my1) in enumerate(merged_callouts):
            if bx0 <= mx1 + 28 and bx1 >= mx0 - 28 and by0 <= my1 + 28 and by1 >= my0 - 28:
                nx0, ny0 = min(mx0, bx0), min(my0, by0)
                nx1, ny1 = max(mx1, bx1), max(my1, by1)
                if (nx1 - nx0) <= 680 and (ny1 - ny0) <= 460:
                    merged_callouts[idx_m] = (nx0, ny0, nx1, ny1)
                    placed = True
                    break
        if not placed:
            merged_callouts.append(box)
    return merged_callouts


def _callout_crop_image(
    ctx: _LocalOcrContext, box: Tuple[int, int, int, int], margin: int
) -> np.ndarray:
    """Callout crop with excluded regions whitened and a white `margin` border."""
    rx0, ry0, rx1, ry1 = box
    if ctx.is_color:
        cbgr = ctx.gray[ry0:ry1, rx0:rx1].copy()
    else:
        cbgr = cv2.cvtColor(ctx.gray[ry0:ry1, rx0:rx1], cv2.COLOR_GRAY2BGR)
    for ex0, ey0, ex1, ey1 in ctx.excl_rects:
        lx0, ly0 = max(0, ex0 - rx0), max(0, ey0 - ry0)
        lx1, ly1 = min(cbgr.shape[1], ex1 - rx0), min(cbgr.shape[0], ey1 - ry0)
        if lx1 > lx0 and ly1 > ly0:
            cbgr[ly0:ly1, lx0:lx1] = 255
    return cv2.copyMakeBorder(
        cbgr, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )


def _callout_read_to_tokens(
    ctx: _LocalOcrContext,
    pts_b: Any,
    raw_txt: Any,
    sc: Any,
    box: Tuple[int, int, int, int],
    margin: int,
) -> List[AnnotatedTextToken]:
    """
    Turn one callout OCR read into tokens: clean domain tokens, plus detached 'x2'/'x4' markers and
    noisy RefDes pair headers so `_link_stacked_multi_refdes` can bind them to adjacent part numbers.
    """
    rx0, ry0 = box[0], box[1]
    w, h, excl_rects = ctx.w, ctx.h, ctx.excl_rects
    sc_f = float(sc)
    raw_s = str(raw_txt)
    if sc_f < 0.30 or not raw_s.strip() or not _has_ascii_alnum(raw_s) or _is_coil_loop_gibberish(raw_s):
        return []
    xs = [int(round(float(pt[0]) - margin + rx0)) for pt in pts_b]
    ys = [int(round(float(pt[1]) - margin + ry0)) for pt in pts_b]
    tx0, tx1 = max(0, min(xs)), min(w, max(xs))
    ty0, ty1 = max(0, min(ys)), min(h, max(ys))
    if tx1 <= tx0 + 1 or ty1 <= ty0 + 1:
        return []
    if excl_rects and _point_in_any_rect(0.5 * (tx0 + tx1), 0.5 * (ty0 + ty1), excl_rects):
        return []
    m_det_mult = re.fullmatch(r"(?i)[x×]\s*([2-6])", raw_s.strip())
    if m_det_mult:
        return [
            AnnotatedTextToken(
                text=raw_s.strip(),
                raw_text=raw_s.strip(),
                cx=0.5 * (tx0 + tx1),
                cy=0.5 * (ty0 + ty1),
                bbox=(tx0, ty0, tx1 - tx0, ty1 - ty0),
                score=sc_f,
                role="other",
                comp_hint=None,
            )
        ]
    rep_refs, rep_hint = _repair_noisy_refdes_pair(raw_s)
    if len(rep_refs) >= 2:
        return [
            AnnotatedTextToken(
                text=", ".join(rep_refs),
                raw_text=raw_s.strip(),
                cx=0.5 * (tx0 + tx1),
                cy=0.5 * (ty0 + ty1),
                bbox=(tx0, ty0, tx1 - tx0, ty1 - ty0),
                score=sc_f,
                role="multi_refdes",
                comp_hint=rep_hint,
                refdes_list=rep_refs,
            )
        ]
    out: List[AnnotatedTextToken] = []
    for nt in _extract_tokens_from_raw_box(raw_s, tx0, ty0, tx1, ty1, sc_f):
        if nt.role in ("part_number", "multi_refdes", "refdes"):
            if excl_rects and _point_in_any_rect(nt.cx, nt.cy, excl_rects):
                continue
            nt.direction = "V" if (ty1 - ty0) > (tx1 - tx0) * 1.45 else "H"
            nt.angle_deg = 90.0 if nt.direction == "V" else 0.0
            nt.category = classify_token_category(nt)
            out.append(nt)
    return out


def _polish_one_callout(
    ctx: _LocalOcrContext, box: Tuple[int, int, int, int]
) -> List[AnnotatedTextToken]:
    """High-resolution OCR of one merged callout box."""
    margin = 16
    bordered = _callout_crop_image(ctx, box, margin)
    eng = ctx.eng_queue.get()
    try:
        rich_c = _run_native_schematic_ocr_pass(eng, bordered, ctx.cfg, conf_thresh=0.22)
        res_c = [(b, t, s) for b, t, s, _, m in rich_c if not m.get("is_prose")]
    except Exception:
        return []
    finally:
        ctx.eng_queue.put(eng)
    out_toks: List[AnnotatedTextToken] = []
    for pts_b, raw_txt, sc in res_c:
        out_toks.extend(_callout_read_to_tokens(ctx, pts_b, raw_txt, sc, box, margin))
    return out_toks


def _polish_part_number_callouts(
    ctx: _LocalOcrContext,
    deduped_tokens: List[AnnotatedTextToken],
) -> List[AnnotatedTextToken]:
    """
    Targeted high-resolution callout-legend polish: tight padded crops around part-number callouts
    let DBNet read fine subscript RefDes pairs ('Q14, Q15', 'D7~D10'), detached 'x2'/'x4' markers
    and closely-spaced part numbers at ~2x-3x native magnification.
    """
    merged_callouts = _merge_callout_boxes(_collect_callout_boxes(ctx, deduped_tokens))
    if not merged_callouts:
        return deduped_tokens
    polish_toks = _map_over_engines(
        lambda mb: _polish_one_callout(ctx, mb), merged_callouts, len(ctx.engines)
    )
    if polish_toks:
        return _dedup_local_tokens(list(deduped_tokens) + polish_toks)
    return deduped_tokens


def _run_batched_subscript_refdes_rescue(
    ctx: _LocalOcrContext, tokens: List[AnnotatedTextToken]
) -> None:
    """
    Optional in-place vintage lowered-subscript RefDes rescue on garbled 'other' & suspicious RefDes
    tokens (e.g. Pioneer 'RsT'->'R57', 'Cns'->'C75', 'Rs1'->'R61', 'R12!'->'R121').
    """
    try:
        from ..vector_decomp.subscript_refdes import rescue_subscript_refdes_tokens

        src_gray_sub = cv2.cvtColor(ctx.gray, cv2.COLOR_BGR2GRAY) if ctx.is_color else ctx.gray
        rescue_subscript_refdes_tokens(
            src_gray_sub,
            tokens,
            bgr=ctx.color_bgr,
            eng=ctx.engines[0],
            classify_fn=classify_text_token,
            classify_cat_fn=classify_token_category,
        )
    except Exception:
        _log.warning("ocr_annotator.extract_local_ocr_for_elements: optional step failed", exc_info=True)


def extract_local_ocr_for_elements(
    gray: np.ndarray,
    binary: Optional[np.ndarray],
    elements: Sequence[DetectedElement],
    *,
    exclude_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    tile_windows: Optional[Sequence[Any]] = None,
    target_tile_px: int = 960,
    max_workers: int = 4,
    bgr: Optional[np.ndarray] = None,
    recall_config: Optional[OCRRecallConfig] = None,
) -> List[AnnotatedTextToken]:
    """
    Strategy 2: Detect-First, Component-Guided Local OCR for large full-page schematics.

    Instead of running RapidOCR blindly across a giant 9527x6806 sheet (or wasting time
    on blank margins, switch tables, and title blocks):
      1. Groups detected `elements` into tight active circuit crops (using `tile_windows`
         when supplied — ONLY active tiles with >= 1 element outside `exclude_rects` — or
         adaptive spatial clustering around elements).
      2. Masks excluded regions, clustered 2D halftone stipple dots, and CC-safe shrunken
         solid symbol cores so coil loops ('0000') are suppressed without clipping nearby
         labels or internal IC/IEC markings.
      3. Keeps text in RapidOCR's ~26-38px sweet spot (native >= 1.0x on 600 DPI sheets;
         auto-upscales tiny low-DPI fonts with ZERO downscaling).
      4. Runs tunable horizontal (0°) + vertical (90° CW) DBNet passes with `electronics_ocr`
         rescue and optional wire-erased CC residual text proposals.
      5. Maps coordinates back to full-sheet space, classifies electronics roles,
         deduplicates seam overlaps in O(M), and links local stacked shared legends.
    """
    if gray is None or gray.size == 0 or not elements:
        return []

    cfg = get_ocr_recall_config(recall_config)
    h, w = gray.shape[:2]
    is_color = gray.ndim == 3
    color_bgr = _resolve_color_bgr(gray, bgr)
    excl_rects = _normalize_exclude_rects(exclude_rects, w, h)
    med_span = _median_element_span(elements)

    crops = _plan_local_ocr_crops(
        w,
        h,
        elements,
        excl_rects=excl_rects,
        tile_windows=tile_windows,
        target_tile_px=max(320, int(target_tile_px)),
        med_span=med_span,
    )
    if not crops:
        return []

    n_workers = max(1, min(int(max_workers), len(crops), 3))
    engines = _get_ocr_worker_engines(n_workers)
    eng_queue: "queue.Queue[Any]" = queue.Queue()
    for eng in engines:
        eng_queue.put(eng)
    ctx = _LocalOcrContext(
        gray=gray,
        binary=binary,
        is_color=is_color,
        color_bgr=color_bgr,
        h=h,
        w=w,
        excl_rects=excl_rects,
        med_span=med_span,
        cfg=cfg,
        target_tile_px=target_tile_px,
        base_scale=_local_base_scale(med_span),
        min_emit_score=min(cfg.det_text_score, cfg.vert_text_score),
        engines=engines,
        eng_queue=eng_queue,
    )

    all_tokens = _map_over_engines(lambda spec: _process_local_crop(ctx, spec), crops, len(engines))
    if not all_tokens:
        return []

    deduped_tokens = _dedup_local_tokens(all_tokens)
    if len(crops) > 4 and deduped_tokens:
        deduped_tokens = _polish_part_number_callouts(ctx, deduped_tokens)

    _run_batched_subscript_refdes_rescue(ctx, deduped_tokens)
    src_gray_prb = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if is_color else gray
    deduped_tokens = _rescue_single_letter_subscript_probes(src_gray_prb, deduped_tokens)
    deduped_tokens = _rescue_unlabeled_component_side_refdes(
        src_gray_prb,
        elements,
        deduped_tokens,
        excl_rects=excl_rects,
        recall_config=cfg,
        color_bgr=color_bgr,
    )

    _link_stacked_multi_refdes(deduped_tokens)
    return deduped_tokens
