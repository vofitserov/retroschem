"""
Tile geometry, box/IoU/containment math, image orientation/binarization, and the
fixed-point full-IC-safe / zero-Golden-leakage window solver for `extract_tiles`.
"""

from __future__ import annotations

import os

# MUST be set BEFORE importing cv2 for 1200ppi scans (up to 758 MP)
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(2**32)

import gc
import math
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models import CVOptions
from backend.recognition.ic.frame_snap import _fit_opamp_triangle_geom
from backend.recognition.stages.s1_scan import (
    _preprocess_vintage_image,
    detect_page_orientation_90,
    rotate_image_ccw,
)
from backend.vision_model.tiler import (
    LargeSheetTilePlan,
    TileWindow,
    _build_lowres_activity_maps,
    _rect_mean_from_integral,
)

# Re-disable PIL decompression bomb cap AFTER importing backend scan helpers
Image.MAX_IMAGE_PIXELS = None

if TYPE_CHECKING:
    from training.datagen.extract_tiles_io import ScanSpec

TARGET_OVERLAP = 0.33
IC_EXCL_PAD_PX = 16
GOLDEN_SAFETY_PAD_PX = 12


# ---------------------------------------------------------------------------
# Image Binarization, Op-Amp Geometry & Upright Loading
# ---------------------------------------------------------------------------


def _binarize_tile_fast(tile_gray: np.ndarray, opts: CVOptions) -> np.ndarray:
    """Binarize a grayscale crop at native scale via the unified `_preprocess_vintage_image` helper."""
    bgr = cv2.cvtColor(tile_gray, cv2.COLOR_GRAY2BGR) if tile_gray.ndim == 2 else tile_gray
    _, binary, _, _, _ = _preprocess_vintage_image(bgr, opts, scale_override=1.0)
    if binary.shape[:2] != tile_gray.shape[:2]:
        binary = cv2.resize(
            binary,
            (tile_gray.shape[1], tile_gray.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return binary


def has_valid_opamp_triangle(
    binary: np.ndarray,
    bbox: Tuple[int, int, int, int],
) -> Tuple[bool, str, Tuple[int, int, int, int]]:
    """Wrap `ic_pin_extractor._fit_opamp_triangle_geom` to verify & bound a triangular op-amp body."""
    va, vb, vapex, apex_dir, _, _, fitted_ok = _fit_opamp_triangle_geom(binary, bbox)
    if not fitted_ok:
        return False, apex_dir, bbox
    xs = [va[0], vb[0], vapex[0]]
    ys = [va[1], vb[1], vapex[1]]
    x0, y0 = int(math.floor(min(xs))), int(math.floor(min(ys)))
    x1, y1 = int(math.ceil(max(xs))), int(math.ceil(max(ys)))
    return True, apex_dir, (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _load_upright_and_work_image(
    spec: ScanSpec,
) -> Tuple[np.ndarray, int, int, int]:
    """
    Load schematic, verify/apply 90° CCW orientation via `detect_page_orientation_90`
    and `rotate_image_ccw`, and return `(work_bgr, native_w, native_h, rotate_ccw)`.
    """
    full_path = REPO_ROOT / spec.rel_path
    bgr = cv2.imread(str(full_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read schematic image: {full_path}")

    raw_h, raw_w = bgr.shape[:2]
    preview_scale = min(1.0, 2000.0 / float(max(raw_w, raw_h)))
    preview = cv2.resize(
        bgr,
        (
            max(64, int(round(raw_w * preview_scale))),
            max(64, int(round(raw_h * preview_scale))),
        ),
        interpolation=cv2.INTER_AREA,
    )
    det_rot = int(detect_page_orientation_90(preview))
    del preview
    rot_ccw = det_rot if det_rot in (0, 90, 180, 270) else spec.expected_rotate_ccw
    if rot_ccw != spec.expected_rotate_ccw:
        print(
            f"  [orient] {spec.schematic_id}: detected={det_rot}°, expected={spec.expected_rotate_ccw}° "
            f"-> using expected={spec.expected_rotate_ccw}°",
            flush=True,
        )
        rot_ccw = spec.expected_rotate_ccw

    if rot_ccw != 0:
        bgr = rotate_image_ccw(bgr, rot_ccw)

    native_h, native_w = bgr.shape[:2]
    if abs(spec.work_scale - 1.0) < 1e-6:
        work_bgr = bgr
    else:
        ww = max(64, int(round(native_w * spec.work_scale)))
        wh = max(64, int(round(native_h * spec.work_scale)))
        work_bgr = cv2.resize(bgr, (ww, wh), interpolation=cv2.INTER_AREA)
        del bgr
        gc.collect()

    return work_bgr, native_w, native_h, rot_ccw


# ---------------------------------------------------------------------------
# Box, IoU, Containment & IC Margin Geometry
# ---------------------------------------------------------------------------


def _rect_intersects(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _rect_inter_area(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih


def _rect_area(r: Tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _rect_iou(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    inter = _rect_inter_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = _rect_area(a) + _rect_area(b) - inter
    return inter / union if union > 1e-6 else 0.0


def _required_ic_margin(ic_w: int, ic_h: int) -> int:
    return max(120, int(math.ceil(0.22 * float(max(ic_w, ic_h)))))


def _required_ic_box(
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    ix0, iy0, ix1, iy1 = ic_xyxy
    m = _required_ic_margin(ix1 - ix0, iy1 - iy0)
    return (
        max(0, ix0 - m),
        max(0, iy0 - m),
        min(img_w, ix1 + m),
        min(img_h, iy1 + m),
    )


def _ic_excl_box(
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    pad: int = IC_EXCL_PAD_PX,
) -> Tuple[int, int, int, int]:
    ix0, iy0, ix1, iy1 = ic_xyxy
    return (
        max(0, ix0 - pad),
        max(0, iy0 - pad),
        min(img_w, ix1 + pad),
        min(img_h, iy1 + pad),
    )


def _rect_contains(
    outer: Tuple[int, int, int, int],
    inner: Tuple[int, int, int, int],
) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def _work_to_native_xyxy(
    work_xyxy: Tuple[int, int, int, int],
    work_scale: float,
    native_w: int,
    native_h: int,
) -> Tuple[int, int, int, int]:
    if abs(work_scale - 1.0) < 1e-6:
        return (
            max(0, min(native_w, int(work_xyxy[0]))),
            max(0, min(native_h, int(work_xyxy[1]))),
            max(0, min(native_w, int(work_xyxy[2]))),
            max(0, min(native_h, int(work_xyxy[3]))),
        )
    inv = 1.0 / work_scale
    x0 = max(0, min(native_w, int(math.floor(work_xyxy[0] * inv))))
    y0 = max(0, min(native_h, int(math.floor(work_xyxy[1] * inv))))
    x1 = max(x0 + 1, min(native_w, int(math.ceil(work_xyxy[2] * inv))))
    y1 = max(y0 + 1, min(native_h, int(math.ceil(work_xyxy[3] * inv))))
    return (x0, y0, x1, y1)


def _build_golden_rects(
    raw_golden_xywh: Sequence[Tuple[int, int, int, int]],
    work_scale: float,
    work_w: int,
    work_h: int,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]]]:
    """Convert raw native (x, y, w, h) golden exclusion rects into native & padded work xyxy rects."""
    golden_native_rects = [
        (int(x), int(y), int(x + w), int(y + h)) for x, y, w, h in raw_golden_xywh
    ]
    golden_work_rects = [
        (
            max(0, int(math.floor(gx0 * work_scale)) - GOLDEN_SAFETY_PAD_PX),
            max(0, int(math.floor(gy0 * work_scale)) - GOLDEN_SAFETY_PAD_PX),
            min(work_w, int(math.ceil(gx1 * work_scale)) + GOLDEN_SAFETY_PAD_PX),
            min(work_h, int(math.ceil(gy1 * work_scale)) + GOLDEN_SAFETY_PAD_PX),
        )
        for gx0, gy0, gx1, gy1 in golden_native_rects
    ]
    return golden_native_rects, golden_work_rects


# ---------------------------------------------------------------------------
# Overlapping Tile Grid Planning
# ---------------------------------------------------------------------------


def _compute_overlapping_grid_axes(
    img_w: int,
    img_h: int,
    tile_size: int,
    overlap: float,
) -> Tuple[List[int], List[int], int, int, float]:
    """Return deduplicated `(xs, ys, tw, th, eff_overlap)` origins for an overlapping tile grid."""
    eff_overlap = float(np.clip(overlap, 0.05, 0.49))
    tw = min(int(tile_size), img_w)
    th = min(int(tile_size), img_h)
    stride_x = max(64, int(round(tw * (1.0 - eff_overlap))))
    stride_y = max(64, int(round(th * (1.0 - eff_overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    return list(dict.fromkeys(xs)), list(dict.fromkeys(ys)), tw, th, eff_overlap


def _build_grid_plan(
    image: np.ndarray,
    tile_size: int,
    overlap: float,
    *,
    skip_empty: bool = True,
) -> LargeSheetTilePlan:
    """Build an ink-gated overlapping tile plan with exact tile_size and overlap."""
    img_h, img_w = image.shape[:2]
    xs, ys, tw, th, eff_overlap = _compute_overlapping_grid_axes(img_w, img_h, tile_size, overlap)
    rows, cols = len(ys), len(xs)

    scale, _, _, ink_ii, edge_ii, _ = _build_lowres_activity_maps(image, max_dim=1000)
    inset_x = int(round(tw * eff_overlap * 0.45))
    inset_y = int(round(th * eff_overlap * 0.45))

    raw_entries = []
    core_inks: List[float] = []
    core_edges: List[float] = []

    for r, y0 in enumerate(ys):
        y1 = min(img_h, y0 + th)
        cy0 = 0 if r == 0 else min(y1 - 1, y0 + inset_y)
        cy1 = img_h if r == rows - 1 else max(cy0 + 1, y1 - inset_y)
        sy0 = int(round(cy0 * scale))
        sy1 = max(sy0 + 1, int(round(cy1 * scale)))
        for c, x0 in enumerate(xs):
            x1 = min(img_w, x0 + tw)
            cx0 = 0 if c == 0 else min(x1 - 1, x0 + inset_x)
            cx1 = img_w if c == cols - 1 else max(cx0 + 1, x1 - inset_x)
            sx0 = int(round(cx0 * scale))
            sx1 = max(sx0 + 1, int(round(cx1 * scale)))
            ink_d = _rect_mean_from_integral(ink_ii, sx0, sy0, sx1, sy1)
            edge_d = _rect_mean_from_integral(edge_ii, sx0, sy0, sx1, sy1)
            core_inks.append(ink_d)
            core_edges.append(edge_d)
            raw_entries.append((r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d))

    p90_ink = float(np.percentile(core_inks, 90)) if core_inks else 0.0
    p90_edge = float(np.percentile(core_edges, 90)) if core_edges else 0.0
    ink_gate = max(0.0025, min(0.030, 0.09 * p90_ink))
    edge_gate = max(0.0035, min(0.032, 0.10 * p90_edge))

    windows: List[TileWindow] = []
    active_count = 0
    skipped_count = 0
    for r, c, x0, y0, x1, y1, cx0, cy0, cx1, cy1, ink_d, edge_d in raw_entries:
        is_active = True if not skip_empty else bool(ink_d >= ink_gate and edge_d >= edge_gate)
        if is_active:
            active_count += 1
        else:
            skipped_count += 1
        windows.append(
            TileWindow(
                tile_id=f"r{r:02d}_c{c:02d}",
                row=r,
                col=c,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                core_x0=cx0,
                core_y0=cy0,
                core_x1=cx1,
                core_y1=cy1,
                ink_density=round(float(ink_d), 6),
                edge_density=round(float(edge_d), 6),
                active=is_active,
            )
        )

    return LargeSheetTilePlan(
        img_width=img_w,
        img_height=img_h,
        estimated_symbol_px=round(tile_size / 18.0, 2),
        tile_size=int(tile_size),
        overlap=eff_overlap,
        rows=rows,
        cols=cols,
        windows=windows,
        active_count=active_count,
        skipped_count=skipped_count,
    )


# ---------------------------------------------------------------------------
# Fixed-Point Full-IC-Safe, Zero-Golden-Leakage Tile Window Solver
# ---------------------------------------------------------------------------


def _trim_away_from_rect(
    r: Tuple[int, int, int, int],
    avoid: Tuple[int, int, int, int],
    min_w: int,
    min_h: int,
    must_keep: Sequence[Tuple[int, int, int, int]] = (),
) -> Optional[Tuple[int, int, int, int]]:
    """
    Shrink rectangle `r` along the single edge with smallest area loss so it becomes
    strictly disjoint from `avoid` while remaining >= (min_w, min_h) and keeping
    every rectangle in `must_keep` fully enclosed.
    """
    x0, y0, x1, y1 = r
    ax0, ay0, ax1, ay1 = avoid
    if not _rect_intersects(r, avoid):
        return r

    candidates: List[Tuple[float, Tuple[int, int, int, int]]] = []
    # Cut right side to ax0
    if ax0 > x0 and (ax0 - x0) >= min_w:
        cand = (x0, y0, ax0, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(x1 - ax0) * (y1 - y0), cand))
    # Cut left side to ax1
    if ax1 < x1 and (x1 - ax1) >= min_w:
        cand = (ax1, y0, x1, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(ax1 - x0) * (y1 - y0), cand))
    # Cut bottom side to ay0
    if ay0 > y0 and (ay0 - y0) >= min_h:
        cand = (x0, y0, x1, ay0)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(y1 - ay0) * (x1 - x0), cand))
    # Cut top side to ay1
    if ay1 < y1 and (y1 - ay1) >= min_h:
        cand = (x0, ay1, x1, y1)
        if all(_rect_contains(cand, mk) for mk in must_keep):
            candidates.append((float(ay1 - y0) * (x1 - x0), cand))

    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


def _shift_interval_to_cover(
    a0: int,
    a1: int,
    u0: int,
    u1: int,
    limit: int,
) -> Tuple[int, int]:
    """Shift `[a0, a1]` within `[0, limit]` to enclose `[u0, u1]` with minimal expansion."""
    span = a1 - a0
    if (u1 - u0) <= span:
        n0, n1 = a0, a1
        if u0 < n0:
            shift = n0 - u0
            n0 -= shift
            n1 -= shift
        elif u1 > n1:
            shift = u1 - n1
            n0 += shift
            n1 += shift
        if n0 < 0:
            n1 = min(limit, n1 - n0)
            n0 = 0
        if n1 > limit:
            n0 = max(0, n0 - (n1 - limit))
            n1 = limit
        n0 = min(n0, u0)
        n1 = max(n1, u1)
        return n0, n1
    return min(a0, u0), max(a1, u1)


def _include_req_minimal(
    r: Tuple[int, int, int, int],
    req: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    must_keep: Sequence[Tuple[int, int, int, int]],
) -> Tuple[int, int, int, int]:
    """
    Shift `r` first (preserving dimensions as much as possible without dropping
    any box in `must_keep`), then expand only as much as needed to enclose `req`.
    """
    x0, y0, x1, y1 = r
    ux0, uy0, ux1, uy1 = req
    for mk in must_keep:
        ux0 = min(ux0, mk[0])
        uy0 = min(uy0, mk[1])
        ux1 = max(ux1, mk[2])
        uy1 = max(uy1, mk[3])

    nx0, nx1 = _shift_interval_to_cover(x0, x1, ux0, ux1, img_w)
    ny0, ny1 = _shift_interval_to_cover(y0, y1, uy0, uy1, img_h)
    return (max(0, int(nx0)), max(0, int(ny0)), min(img_w, int(nx1)), min(img_h, int(ny1)))


def _resolve_single_ic_violation(
    cur: Tuple[int, int, int, int],
    ov_frac: float,
    is_forced: bool,
    req: Tuple[int, int, int, int],
    excl: Tuple[int, int, int, int],
    satisfied_reqs: Sequence[Tuple[int, int, int, int]],
    golden_work_rects: Sequence[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    min_dim: int,
    max_tile_size: int,
) -> Optional[Tuple[Tuple[int, int, int, int], Optional[Tuple[int, int, int, int]]]]:
    """Resolve one violating IC by cleanly including `req` or trimming away `excl`."""
    eff_max = max(max_tile_size, (req[2] - req[0]) + 64, (req[3] - req[1]) + 64)
    cand_inc = _include_req_minimal(cur, req, img_w, img_h, satisfied_reqs)
    inc_hits_golden = any(_rect_intersects(cand_inc, gr) for gr in golden_work_rects)
    inc_size_ok = (cand_inc[2] - cand_inc[0]) <= eff_max and (cand_inc[3] - cand_inc[1]) <= eff_max

    prefer_include = is_forced or (ov_frac >= 0.25)

    if prefer_include and inc_size_ok and not inc_hits_golden:
        return cand_inc, req
    if not prefer_include:
        trimmed = _trim_away_from_rect(cur, excl, min_dim, min_dim, must_keep=satisfied_reqs)
        if trimmed is not None:
            return trimmed, None
        if inc_size_ok and not inc_hits_golden:
            return cand_inc, req
        return None
    if is_forced:
        return None
    trimmed = _trim_away_from_rect(cur, excl, min_dim, min_dim, must_keep=satisfied_reqs)
    if trimmed is not None:
        return trimmed, None
    return None


def resolve_ic_and_golden_safe_window(
    init_rect: Tuple[int, int, int, int],
    ics: Sequence[Dict[str, Any]],
    golden_work_rects: Sequence[Tuple[int, int, int, int]],
    golden_native_rects: Sequence[Tuple[int, int, int, int]],
    img_w: int,
    img_h: int,
    native_w: int,
    native_h: int,
    work_scale: float,
    base_tile_size: int,
    max_tile_size: int,
    *,
    force_include_ic_ids: Optional[set] = None,
) -> Optional[Tuple[Tuple[int, int, int, int], List[str]]]:
    """
    Fixed-point solver transforming candidate window `init_rect` into a provably
    ZERO-SPLIT-IC, ZERO-GOLDEN-LEAKAGE tile window, or None if impossible.

    Returns `(final_work_xyxy, included_ic_ids)` or `None`.
    """
    min_dim = max(680, int(round(base_tile_size * 0.65)))
    ic_data = []
    for ic in ics:
        xyxy = tuple(int(v) for v in ic["work_xyxy"])
        req = _required_ic_box(xyxy, img_w, img_h)
        excl = _ic_excl_box(xyxy, img_w, img_h, IC_EXCL_PAD_PX)
        ic_data.append((ic["ic_id"], xyxy, req, excl))

    force_ids = force_include_ic_ids or set()
    cur = (
        max(0, int(init_rect[0])),
        max(0, int(init_rect[1])),
        min(img_w, int(init_rect[2])),
        min(img_h, int(init_rect[3])),
    )
    locked_reqs: List[Tuple[int, int, int, int]] = [
        req for ic_id, _, req, _ in ic_data if ic_id in force_ids
    ]

    for _ in range(18):
        for gr in golden_work_rects:
            if _rect_intersects(cur, gr):
                trimmed = _trim_away_from_rect(cur, gr, min_dim, min_dim, must_keep=locked_reqs)
                if trimmed is None:
                    return None
                cur = trimmed

        satisfied_reqs: List[Tuple[int, int, int, int]] = list(locked_reqs)
        violators = []
        for ic_id, xyxy, req, excl in ic_data:
            if _rect_contains(cur, req):
                satisfied_reqs.append(req)
            elif _rect_intersects(cur, excl) or ic_id in force_ids:
                ov_frac = _rect_inter_area(cur, xyxy) / max(1.0, _rect_area(xyxy))
                violators.append((ov_frac, ic_id, xyxy, req, excl))

        if not violators:
            break

        violators.sort(key=lambda t: (t[1] in force_ids, t[0]), reverse=True)
        ov_frac, ic_id, _, req, excl = violators[0]
        step = _resolve_single_ic_violation(
            cur,
            ov_frac,
            ic_id in force_ids,
            req,
            excl,
            satisfied_reqs,
            golden_work_rects,
            img_w,
            img_h,
            min_dim,
            max_tile_size,
        )
        if step is None:
            return None
        cur, newly_locked = step
        if newly_locked is not None:
            locked_reqs.append(newly_locked)
    else:
        return None

    # Final hard invariant checks (zero split ICs, zero golden overlap in work & native coords)
    if (cur[2] - cur[0]) < min_dim or (cur[3] - cur[1]) < min_dim:
        return None
    if any(_rect_intersects(cur, gr) for gr in golden_work_rects):
        return None

    nat_xyxy = _work_to_native_xyxy(cur, work_scale, native_w, native_h)
    if any(_rect_intersects(nat_xyxy, gnr) for gnr in golden_native_rects):
        return None

    included_ids: List[str] = []
    for ic_id, _, req, excl in ic_data:
        if _rect_contains(cur, req):
            included_ids.append(ic_id)
        elif _rect_intersects(cur, excl):
            return None

    return cur, included_ids


def _ic_min_margin_in_tile(
    tile_xyxy: Tuple[int, int, int, int],
    ic_xyxy: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[int, bool]:
    """
    Return `(min_effective_margin_px, meets_requirement)` for an included IC inside a tile.
    Sides where the IC is within `req_margin` of the physical scan edge `0/W/H` are
    considered satisfied when the tile reaches the scan edge.
    """
    tx0, ty0, tx1, ty1 = tile_xyxy
    ix0, iy0, ix1, iy1 = ic_xyxy
    req_m = _required_ic_margin(ix1 - ix0, iy1 - iy0)

    margins = []
    ok = True
    # Left
    ml = ix0 - tx0
    if ix0 < req_m:
        ok = ok and (tx0 == 0)
    else:
        margins.append(ml)
        ok = ok and (ml >= req_m)
    # Right
    mr = tx1 - ix1
    if (img_w - ix1) < req_m:
        ok = ok and (tx1 == img_w)
    else:
        margins.append(mr)
        ok = ok and (mr >= req_m)
    # Top
    mt = iy0 - ty0
    if iy0 < req_m:
        ok = ok and (ty0 == 0)
    else:
        margins.append(mt)
        ok = ok and (mt >= req_m)
    # Bottom
    mb = ty1 - iy1
    if (img_h - iy1) < req_m:
        ok = ok and (ty1 == img_h)
    else:
        margins.append(mb)
        ok = ok and (mb >= req_m)

    min_m = min(margins) if margins else min(ml, mr, mt, mb)
    return int(min_m), bool(ok)


def _compute_neighbor_overlap_stats(
    tiles_by_sheet: Dict[str, List[Dict[str, Any]]],
    total_tiles: int,
) -> Dict[str, Any]:
    """Measure cardinal 1D overlap fractions across adjacent overlapping tile pairs."""
    tiles_with_overlap_nbr = 0
    axis_overlap_fracs: List[float] = []
    for stiles in tiles_by_sheet.values():
        rects = [tuple(int(v) for v in t["work_xyxy"]) for t in stiles]
        for i, r1 in enumerate(rects):
            has_nbr = False
            w1, h1 = r1[2] - r1[0], r1[3] - r1[1]
            for j, r2 in enumerate(rects):
                if i == j or not _rect_intersects(r1, r2):
                    continue
                has_nbr = True
                if j > i:
                    w2, h2 = r2[2] - r2[0], r2[3] - r2[1]
                    iw = max(0, min(r1[2], r2[2]) - max(r1[0], r2[0]))
                    ih = max(0, min(r1[3], r2[3]) - max(r1[1], r2[1]))
                    fx = iw / float(max(1, min(w1, w2)))
                    fy = ih / float(max(1, min(h1, h2)))
                    if fx >= 0.65 and 0.05 < fy < 0.85:
                        axis_overlap_fracs.append(fy)
                    elif fy >= 0.65 and 0.05 < fx < 0.85:
                        axis_overlap_fracs.append(fx)
            if has_nbr:
                tiles_with_overlap_nbr += 1

    return {
        "target_overlap": TARGET_OVERLAP,
        "tiles_with_overlapping_neighbor": tiles_with_overlap_nbr,
        "tiles_with_overlapping_neighbor_pct": round(100.0 * tiles_with_overlap_nbr / max(1, total_tiles), 1),
        "cardinal_neighbor_pairs": len(axis_overlap_fracs),
        "median_neighbor_overlap": round(float(np.median(axis_overlap_fracs)), 4) if axis_overlap_fracs else 0.0,
        "mean_neighbor_overlap": round(float(np.mean(axis_overlap_fracs)), 4) if axis_overlap_fracs else 0.0,
    }
