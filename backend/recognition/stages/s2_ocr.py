"""Stage 2 — Per-Tile OCR Token Extraction and Wire-Safe Text Masking.

Stage: Stage 2 (OCR & Text Removal).
Imports directly from ``backend.ocr.*``. Also owns solid wire-intersection healing
(`heal_wire_intersections_across_mask`) and grayscale/BGR erasure painting shared
with outlines and chromatic annotation stripping.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from backend.ocr import classify as _ocr_classify
from backend.ocr import extract as _ocr_extract
from backend.ocr import ocr_recall_config as _ocr_recall_cfg
from backend.ocr import text_remover as _ocr_text_remover
from backend.recognition.core import StageContext
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.recognition.wires.repair import estimate_wire_stroke_width

_log = logging.getLogger(__name__)


@dataclass
class TextLayer:
    """Step 2: OCR tokens (coordinates, direction, category) + text-masked canvas (dotted lines intact)."""

    tokens: List[AnnotatedTextToken]
    text_mask: np.ndarray
    no_text_binary: np.ndarray
    no_text_gray: np.ndarray
    no_text_bgr: Optional[np.ndarray]
    healed_intersections: int = 0
    counts_by_category: Dict[str, int] = field(default_factory=dict)
    counts_by_direction: Dict[str, int] = field(default_factory=dict)
    pass1_boxes_erased: int = 0
    pass2_residual_detected: int = 0
    pass2_boxes_cleaned: int = 0
    pass2_pixels_cleaned: int = 0

    def to_summary_dict(self) -> Dict[str, Any]:
        """Summarize OCR token counts, erased pixels, healed intersections, and Pass-2 telemetry.

        Stage: Stage 8 (Reporting — Stage 2 Summary).
        Inputs: `self` `TextLayer`.
        Outputs: JSON-serializable telemetry dict for stage reports.
        """
        return {
            "token_count": len(self.tokens),
            "text_pixels_masked": int(np.count_nonzero(self.text_mask)),
            "healed_intersections": int(self.healed_intersections),
            "counts_by_category": dict(self.counts_by_category),
            "counts_by_direction": dict(self.counts_by_direction),
            "pass1_boxes_erased": int(self.pass1_boxes_erased),
            "pass2_residual_detected": int(self.pass2_residual_detected),
            "pass2_boxes_cleaned": int(self.pass2_boxes_cleaned),
            "pass2_pixels_cleaned": int(self.pass2_pixels_cleaned),
        }


# ---------------------------------------------------------------------------
# Solid Wire Intersection Healing & Grayscale Painting Helpers
# ---------------------------------------------------------------------------


def _build_thin_masks(bin_arr: np.ndarray, max_half_thick: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute per-pixel H/V stroke-thinness boolean masks using prefix sums.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: Inverted binary ink array `bin_arr` `(H, W)` in `work_px` and half-thickness bound `max_half_thick`.
    Outputs: Tuple `(h_thin, v_thin)` of `(H, W)` bool arrays indicating clear background within `max_half_thick` orthogonally.
    """
    h, w = bin_arr.shape[:2]
    k = max(1, int(max_half_thick))
    zero = (bin_arr == 0).astype(np.int32)

    cs_v = np.cumsum(zero, axis=0)
    top_clear = np.ones((h, w), dtype=np.bool_)
    if h > 1:
        up_cnt = cs_v[:-1].copy()
        if h - 1 > k:
            up_cnt[k:] -= cs_v[: h - 1 - k]
        top_clear[1:] = up_cnt > 0
    bot_clear = np.ones((h, w), dtype=np.bool_)
    if h > 1:
        idx_dn = np.minimum(h - 1, np.arange(h - 1) + k)
        bot_clear[:-1] = (cs_v[idx_dn] - cs_v[:-1]) > 0
    h_thin = top_clear & bot_clear

    cs_h = np.cumsum(zero, axis=1)
    lt_clear = np.ones((h, w), dtype=np.bool_)
    if w > 1:
        lt_cnt = cs_h[:, :-1].copy()
        if w - 1 > k:
            lt_cnt[:, k:] -= cs_h[:, : w - 1 - k]
        lt_clear[:, 1:] = lt_cnt > 0
    rt_clear = np.ones((h, w), dtype=np.bool_)
    if w > 1:
        idx_rt = np.minimum(w - 1, np.arange(w - 1) + k)
        rt_clear[:, :-1] = (cs_h[:, idx_rt] - cs_h[:, :-1]) > 0
    v_thin = lt_clear & rt_clear
    return h_thin, v_thin


def _refresh_thin_masks_patch(
    bin_arr: np.ndarray,
    h_thin: np.ndarray,
    v_thin: np.ndarray,
    max_half_thick: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> None:
    """Recompute `h_thin` and `v_thin` locally around a healed patch in `bin_arr`.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: Updated `bin_arr`, thinness masks `(h_thin, v_thin)`, `max_half_thick`, and mutated box `(y0, y1, x0, x1)` in `work_px`.
    Outputs: None; updates `h_thin` and `v_thin` in place over the affected halo.
    """
    h, w = bin_arr.shape[:2]
    k = max(1, int(max_half_thick))
    py0, py1 = max(0, y0 - 2 * k), min(h, y1 + 2 * k)
    px0, px1 = max(0, x0 - 2 * k), min(w, x1 + 2 * k)
    sub_h, sub_v = _build_thin_masks(bin_arr[py0:py1, px0:px1], k)
    ay0, ay1 = max(0, y0 - k), min(h, y1 + k)
    ax0, ax1 = max(0, x0 - k), min(w, x1 + k)
    h_thin[ay0:ay1, x0:x1] = sub_h[ay0 - py0 : ay1 - py0, x0 - px0 : x1 - px0]
    v_thin[y0:y1, ax0:ax1] = sub_v[y0 - py0 : y1 - py0, ax0 - px0 : ax1 - px0]


def _measure_h_arm(
    bin_arr: np.ndarray,
    y: int,
    x_start: int,
    step: int,
    max_len: int,
    max_half_thick: int = 4,
    h_thin: Optional[np.ndarray] = None,
) -> int:
    """Measure the length of a thin solid horizontal wire arm extending from `(x_start, y)`.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: `bin_arr` `(H, W)` in `work_px`, seed `(y, x_start)`, `step` (`-1` or `+1`), `max_len`, `max_half_thick`, and optional `h_thin`.
    Outputs: Tracked horizontal run length in px (`0` if fewer than 60% of stepped pixels are vertically thin).
    """
    h, w = bin_arr.shape[:2]
    run = 0
    thin_steps = 0
    x = x_start
    cy = y
    for _ in range(max_len):
        if x < 0 or x >= w:
            break
        if bin_arr[cy, x] > 0:
            pass
        elif cy > 0 and bin_arr[cy - 1, x] > 0:
            cy -= 1
        elif cy + 1 < h and bin_arr[cy + 1, x] > 0:
            cy += 1
        else:
            break
        run += 1
        if h_thin is not None:
            if h_thin[cy, x]:
                thin_steps += 1
        else:
            y_up = max(0, cy - max_half_thick)
            y_dn = min(h, cy + max_half_thick + 1)
            has_top_clear = (cy == 0) or bool(np.any(bin_arr[y_up:cy, x] == 0))
            has_bot_clear = (cy + 1 >= h) or bool(np.any(bin_arr[cy + 1 : y_dn, x] == 0))
            if has_top_clear and has_bot_clear:
                thin_steps += 1
        x += step
    if run > 0 and (thin_steps / float(run)) < 0.60:
        return 0
    return run


def _measure_v_arm(
    bin_arr: np.ndarray,
    x: int,
    y_start: int,
    step: int,
    max_len: int,
    max_half_thick: int = 4,
    v_thin: Optional[np.ndarray] = None,
) -> int:
    """Measure the length of a thin solid vertical wire arm extending from `(x, y_start)`.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: `bin_arr` `(H, W)` in `work_px`, seed `(x, y_start)`, `step` (`-1` or `+1`), `max_len`, `max_half_thick`, and optional `v_thin`.
    Outputs: Tracked vertical run length in px (`0` if fewer than 60% of stepped pixels are horizontally thin).
    """
    h, w = bin_arr.shape[:2]
    run = 0
    thin_steps = 0
    y = y_start
    cx = x
    for _ in range(max_len):
        if y < 0 or y >= h:
            break
        if bin_arr[y, cx] > 0:
            pass
        elif cx > 0 and bin_arr[y, cx - 1] > 0:
            cx -= 1
        elif cx + 1 < w and bin_arr[y, cx + 1] > 0:
            cx += 1
        else:
            break
        run += 1
        if v_thin is not None:
            if v_thin[y, cx]:
                thin_steps += 1
        else:
            x_lt = max(0, cx - max_half_thick)
            x_rt = min(w, cx + max_half_thick + 1)
            has_lt_clear = (cx == 0) or bool(np.any(bin_arr[y, x_lt:cx] == 0))
            has_rt_clear = (cx + 1 >= w) or bool(np.any(bin_arr[y, cx + 1 : x_rt] == 0))
            if has_lt_clear and has_rt_clear:
                thin_steps += 1
        y += step
    if run > 0 and (thin_steps / float(run)) < 0.60:
        return 0
    return run


def _paint_erased_pixels_on_gray_and_bgr(
    orig_bin: np.ndarray,
    clean_bin: np.ndarray,
    orig_gray: np.ndarray,
    orig_bgr: Optional[np.ndarray],
    *,
    extra_erase_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Paint erased ink pixels and a safe 1px anti-aliased halo to paper white on gray and BGR images.

    Stage: Stage 2 (OCR & Text Removal — Grayscale/BGR Painting).
    Inputs: Original `orig_bin`, post-erasure `clean_bin`, `orig_gray`, optional `orig_bgr`, and optional `extra_erase_mask` in `work_px`.
    Outputs: Tuple `(clean_gray, clean_bgr)` with erased glyph regions and non-surviving halos painted to background paper luminance.
    """
    erased = (orig_bin > 0) & (clean_bin == 0)
    has_extra = (
        extra_erase_mask is not None
        and extra_erase_mask.shape[:2] == orig_bin.shape[:2]
        and bool(np.any(extra_erase_mask > 0))
    )
    if not np.any(erased) and not has_extra:
        return orig_gray.copy(), (orig_bgr.copy() if orig_bgr is not None else None)

    k3 = np.ones((3, 3), dtype=np.uint8)
    surv_u8 = (clean_bin > 0).astype(np.uint8) * 255
    surv_dil = cv2.dilate(surv_u8, k3) > 0

    if has_extra and extra_erase_mask is not None:
        extra_safe = (extra_erase_mask > 0) & (~surv_dil)
        erased_all = erased | extra_safe
    else:
        erased_all = erased

    if not np.any(erased_all):
        return orig_gray.copy(), (orig_bgr.copy() if orig_bgr is not None else None)

    erased_u8 = erased_all.astype(np.uint8) * 255
    halo_safe = (cv2.dilate(erased_u8, k3) > 0) & (~surv_dil)
    clear_mask = erased_all | halo_safe

    bg_pixels = orig_gray[orig_bin == 0]
    if bg_pixels.size >= 64:
        step = max(1, bg_pixels.size // 4096)
        paper_g = int(np.clip(round(float(np.percentile(bg_pixels[::step], 85))), 242, 255))
    else:
        paper_g = 255

    clean_gray = orig_gray.copy()
    clean_gray[clear_mask] = paper_g

    clean_bgr: Optional[np.ndarray] = None
    if orig_bgr is not None and orig_bgr.shape[:2] == orig_gray.shape[:2]:
        clean_bgr = orig_bgr.copy()
        clean_bgr[clear_mask] = (paper_g, paper_g, paper_g)

    return clean_gray, clean_bgr


def _heal_cc_horizontal_wires(
    healed: np.ndarray,
    orig_ink: np.ndarray,
    h_thin: np.ndarray,
    v_thin: np.ndarray,
    cc_mask: np.ndarray,
    ex: int,
    ey: int,
    eh: int,
    *,
    gap_cap: int,
    arm_req: int,
    arm_check: int,
    max_half_t: int,
) -> int:
    """Bridge broken horizontal wire rows spanning one erased connected component when original ink confirms continuity.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: Mutable `healed` binary canvas, `orig_ink` bool mask, thinness masks, local `cc_mask`, origin `(ex, ey, eh)` in `work_px`, and arm/gap thresholds.
    Outputs: Count of distinct healed horizontal wire tracks; mutates `healed`, `h_thin`, and `v_thin` in place.
    """
    h, w = healed.shape[:2]
    bridged_rows: List[int] = []
    for ry in range(eh):
        cols = np.nonzero(cc_mask[ry])[0]
        if cols.size == 0:
            continue
        y = ey + ry
        xl = ex + int(cols[0])
        xr = ex + int(cols[-1])
        gap_w = xr - xl + 1
        if gap_w > gap_cap * 2:
            continue

        lx = xl - 1
        while lx >= max(0, xl - 2) and healed[y, lx] == 0:
            lx -= 1
        rx = xr + 1
        while rx <= min(w - 1, xr + 2) and healed[y, rx] == 0:
            rx += 1
        if lx < max(0, xl - 2) or rx > min(w - 1, xr + 2):
            continue
        if healed[y, lx] == 0 or healed[y, rx] == 0:
            continue

        l_arm = _measure_h_arm(healed, y, lx, -1, arm_check, max_half_thick=max_half_t, h_thin=h_thin)
        r_arm = _measure_h_arm(healed, y, rx, +1, arm_check, max_half_thick=max_half_t, h_thin=h_thin)
        if l_arm < arm_req or r_arm < arm_req:
            continue

        orig_span = np.any(orig_ink[max(0, y - 1) : min(h, y + 2), lx : rx + 1], axis=0)
        orig_cov = float(np.mean(orig_span)) if orig_span.size > 0 else 0.0
        if (gap_w <= gap_cap and orig_cov >= 0.72) or (gap_w <= gap_cap * 2 and orig_cov >= 0.92):
            healed[y, lx : rx + 1] = 255
            _refresh_thin_masks_patch(healed, h_thin, v_thin, max_half_t, y, y + 1, lx, rx + 1)
            bridged_rows.append(y)

    if not bridged_rows:
        return 0
    return 1 + sum(1 for i in range(1, len(bridged_rows)) if bridged_rows[i] - bridged_rows[i - 1] > 2)


def _heal_cc_vertical_wires(
    healed: np.ndarray,
    orig_ink: np.ndarray,
    h_thin: np.ndarray,
    v_thin: np.ndarray,
    cc_mask: np.ndarray,
    ex: int,
    ey: int,
    ew: int,
    *,
    gap_cap: int,
    arm_req: int,
    arm_check: int,
    max_half_t: int,
) -> int:
    """Bridge broken vertical wire columns spanning one erased connected component when original ink confirms continuity.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: Mutable `healed` binary canvas, `orig_ink` bool mask, thinness masks, local `cc_mask`, origin `(ex, ey, ew)` in `work_px`, and arm/gap thresholds.
    Outputs: Count of distinct healed vertical wire tracks; mutates `healed`, `h_thin`, and `v_thin` in place.
    """
    h, w = healed.shape[:2]
    bridged_cols: List[int] = []
    for rx_c in range(ew):
        rows = np.nonzero(cc_mask[:, rx_c])[0]
        if rows.size == 0:
            continue
        x = ex + rx_c
        yt = ey + int(rows[0])
        yb = ey + int(rows[-1])
        gap_h = yb - yt + 1
        if gap_h > gap_cap * 2:
            continue

        ty = yt - 1
        while ty >= max(0, yt - 2) and healed[ty, x] == 0:
            ty -= 1
        by_p = yb + 1
        while by_p <= min(h - 1, yb + 2) and healed[by_p, x] == 0:
            by_p += 1
        if ty < max(0, yt - 2) or by_p > min(h - 1, yb + 2):
            continue
        if healed[ty, x] == 0 or healed[by_p, x] == 0:
            continue

        t_arm = _measure_v_arm(healed, x, ty, -1, arm_check, max_half_thick=max_half_t, v_thin=v_thin)
        b_arm = _measure_v_arm(healed, x, by_p, +1, arm_check, max_half_thick=max_half_t, v_thin=v_thin)
        if t_arm < arm_req or b_arm < arm_req:
            continue

        orig_span = np.any(orig_ink[ty : by_p + 1, max(0, x - 1) : min(w, x + 2)], axis=1)
        orig_cov = float(np.mean(orig_span)) if orig_span.size > 0 else 0.0
        if (gap_h <= gap_cap and orig_cov >= 0.72) or (gap_h <= gap_cap * 2 and orig_cov >= 0.92):
            healed[ty : by_p + 1, x] = 255
            _refresh_thin_masks_patch(healed, h_thin, v_thin, max_half_t, ty, by_p + 1, x, x + 1)
            bridged_cols.append(x)

    if not bridged_cols:
        return 0
    return 1 + sum(1 for i in range(1, len(bridged_cols)) if bridged_cols[i] - bridged_cols[i - 1] > 2)


def _heal_cc_corner_join(
    healed: np.ndarray,
    orig_ink: np.ndarray,
    h_thin: np.ndarray,
    v_thin: np.ndarray,
    ex: int,
    ey: int,
    ew: int,
    eh: int,
    *,
    sw: float,
    gap_cap: int,
    arm_req: int,
    arm_check: int,
    max_half_t: int,
) -> int:
    """Restore an erased T-junction or L-corner when aligned horizontal and vertical arms meet inside `(ex, ey, ew, eh)`.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing).
    Inputs: Mutable `healed` canvas, `orig_ink`, thinness masks, erased bbox `(ex, ey, ew, eh)` in `work_px`, stroke width `sw`, and arm/gap limits.
    Outputs: `1` if a corner/tee was restored else `0`; mutates `healed`, `h_thin`, and `v_thin` in place.
    """
    if ew > gap_cap or eh > gap_cap:
        return 0
    h, w = healed.shape[:2]

    v_cols: List[int] = []
    for x in range(max(0, ex - 1), min(w, ex + ew + 1)):
        t_ok = (
            ey > 0
            and healed[ey - 1, x] > 0
            and _measure_v_arm(healed, x, ey - 1, -1, arm_check, max_half_thick=max_half_t, v_thin=v_thin) >= arm_req
        )
        b_ok = (
            (ey + eh) < h
            and healed[ey + eh, x] > 0
            and _measure_v_arm(healed, x, ey + eh, +1, arm_check, max_half_thick=max_half_t, v_thin=v_thin) >= arm_req
        )
        if t_ok or b_ok:
            v_cols.append(x)

    h_rows: List[int] = []
    for y in range(max(0, ey - 1), min(h, ey + eh + 1)):
        l_ok = (
            ex > 0
            and healed[y, ex - 1] > 0
            and _measure_h_arm(healed, y, ex - 1, -1, arm_check, max_half_thick=max_half_t, h_thin=h_thin) >= arm_req
        )
        r_ok = (
            (ex + ew) < w
            and healed[y, ex + ew] > 0
            and _measure_h_arm(healed, y, ex + ew, +1, arm_check, max_half_thick=max_half_t, h_thin=h_thin) >= arm_req
        )
        if l_ok or r_ok:
            h_rows.append(y)

    if not v_cols or not h_rows:
        return 0

    vx = int(round(float(np.median(v_cols))))
    hy = int(round(float(np.median(h_rows))))
    ty_c = max(0, ey - 1) if (ey > 0 and healed[ey - 1, vx] > 0) else min(h - 1, ey + eh)
    by_c = min(h - 1, ey + eh) if ((ey + eh) < h and healed[ey + eh, vx] > 0) else max(0, ey - 1)
    lx_c = max(0, ex - 1) if (ex > 0 and healed[hy, ex - 1] > 0) else min(w - 1, ex + ew)
    rx_c = min(w - 1, ex + ew) if ((ex + ew) < w and healed[hy, ex + ew] > 0) else max(0, ex - 1)

    v_y0, v_y1 = min(hy, ty_c), max(hy, by_c)
    h_x0, h_x1 = min(vx, lx_c), max(vx, rx_c)
    v_orig = np.any(orig_ink[v_y0 : v_y1 + 1, max(0, vx - 1) : min(w, vx + 2)], axis=1)
    h_orig = np.any(orig_ink[max(0, hy - 1) : min(h, hy + 2), h_x0 : h_x1 + 1], axis=0)
    if not (v_orig.size > 0 and h_orig.size > 0 and float(np.mean(v_orig)) >= 0.85 and float(np.mean(h_orig)) >= 0.85):
        return 0

    rad = max(0, int(round(0.5 * sw - 0.5)))
    t_draw = max(1, 2 * rad + 1)
    cv2.line(healed, (vx, v_y0), (vx, v_y1), 255, thickness=t_draw)
    cv2.line(healed, (h_x0, hy), (h_x1, hy), 255, thickness=t_draw)
    _refresh_thin_masks_patch(
        healed,
        h_thin,
        v_thin,
        max_half_t,
        max(0, min(v_y0, hy - rad)),
        min(h, max(v_y1, hy + rad) + 1),
        max(0, min(h_x0, vx - rad)),
        min(w, max(h_x1, vx + rad) + 1),
    )
    return 1


def heal_wire_intersections_across_mask(
    orig_bin: np.ndarray,
    erased_mask: np.ndarray,
    clean_bin: np.ndarray,
    *,
    stroke_w: float = 2.0,
    max_bridge_gap: int = 24,
    min_arm: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """Verify and heal solid horizontal, vertical, and corner wire breaks across an erased mask.

    Stage: Stage 2 (OCR & Text Removal — Wire Intersection Healing; also reused in Stage 4 Outlines).
    Inputs: Original `orig_bin`, `erased_mask`, post-erasure `clean_bin` `(H, W)` in `work_px`, `stroke_w`, `max_bridge_gap`, and optional `min_arm`.
    Outputs: Tuple `(healed_bin, healed_count)` of restored uint8 binary image and healed intersection count.
    """
    healed = np.where(clean_bin > 0, 255, 0).astype(np.uint8)
    actual_erased = ((orig_bin > 0) & (healed == 0)).astype(np.uint8) * 255
    if erased_mask is not None and erased_mask.shape[:2] == orig_bin.shape[:2]:
        actual_erased = cv2.bitwise_and(
            actual_erased,
            cv2.dilate(np.where(erased_mask > 0, 255, 0).astype(np.uint8), np.ones((3, 3), np.uint8)),
        )
    if not np.any(actual_erased):
        return healed, 0

    sw = max(1.2, float(stroke_w))
    arm_req = int(min_arm) if min_arm is not None else max(9, int(round(sw * 4.2)))
    arm_check = max(arm_req + 4, 20)
    max_half_t = max(3, int(round(sw * 1.65)))
    gap_cap = max(int(max_bridge_gap), int(round(sw * 9.0)))
    orig_ink = orig_bin > 0

    dil_surv = cv2.dilate(healed, np.ones((5, 5), dtype=np.uint8)) > 0
    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(actual_erased, connectivity=8)
    if n_cc <= 1:
        return healed, 0

    h_thin, v_thin = _build_thin_masks(healed, max_half_t)
    healed_count = 0

    for cid in range(1, n_cc):
        ex = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        ey = int(cc_stats[cid, cv2.CC_STAT_TOP])
        ew = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        eh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        if ew <= 0 or eh <= 0 or not np.any(dil_surv[ey : ey + eh, ex : ex + ew]):
            continue

        cc_mask = cc_lbl[ey : ey + eh, ex : ex + ew] == cid
        healed_count += _heal_cc_horizontal_wires(
            healed, orig_ink, h_thin, v_thin, cc_mask, ex, ey, eh,
            gap_cap=gap_cap, arm_req=arm_req, arm_check=arm_check, max_half_t=max_half_t,
        )
        healed_count += _heal_cc_vertical_wires(
            healed, orig_ink, h_thin, v_thin, cc_mask, ex, ey, ew,
            gap_cap=gap_cap, arm_req=arm_req, arm_check=arm_check, max_half_t=max_half_t,
        )
        healed_count += _heal_cc_corner_join(
            healed, orig_ink, h_thin, v_thin, ex, ey, ew, eh,
            sw=sw, gap_cap=gap_cap, arm_req=arm_req, arm_check=arm_check, max_half_t=max_half_t,
        )

    return healed, healed_count


# ---------------------------------------------------------------------------
# Stage 2: Text & OCR Extraction + Wire-Safe Masking
# ---------------------------------------------------------------------------


def extract_text_layer(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
    enable_ocr: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 24,
    ctx: Optional[StageContext] = None,
    extract_ocr_tokens_fn: Optional[Callable[..., Any]] = None,
    heal_wire_fn: Optional[Callable[..., Tuple[np.ndarray, int]]] = None,
) -> TextLayer:
    """Run multi-orientation OCR, classify tokens, and erase text glyphs while healing broken wires.

    Stage: Stage 2 (OCR & Text Removal — Stage Entrypoint).
    Inputs:
        gray, binary: Preprocessed `(H, W)` uint8 images in `work_px` (with optional `bgr`).
        stroke_w, enable_ocr, is_dense_sheet, min_wire_length: Scan conditioning and OCR controls.
        ctx, extract_ocr_tokens_fn, heal_wire_fn: Optional `StageContext` and injectable OCR/healing hooks.
    Outputs:
        `TextLayer` containing classified `tokens`, `text_mask`, wire-healed `no_text_binary`/`no_text_gray`/`no_text_bgr`, and Pass-1/Pass-2 stats.
    """
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    h, w = bin_u8.shape[:2]
    if not enable_ocr:
        return TextLayer(
            tokens=[],
            text_mask=np.zeros((h, w), dtype=np.uint8),
            no_text_binary=bin_u8.copy(),
            no_text_gray=gray.copy(),
            no_text_bgr=(bgr.copy() if bgr is not None else None),
            healed_intersections=0,
            counts_by_category={},
            counts_by_direction={},
        )

    sw = float(stroke_w) if (stroke_w is not None and stroke_w > 0.0) else estimate_wire_stroke_width(bin_u8)
    _extract_fn = extract_ocr_tokens_fn if extract_ocr_tokens_fn is not None else _ocr_extract.extract_ocr_tokens
    _heal_fn = heal_wire_fn if heal_wire_fn is not None else heal_wire_intersections_across_mask

    erasure_info: Dict[str, Any] = {}
    ocr_tokens, orig_no_text_bin = _extract_fn(
        gray,
        bin_u8,
        is_dense_sheet=is_dense_sheet,
        min_wire_length=min_wire_length,
        bgr=bgr,
        erasure_out=erasure_info,
        stroke_w=sw,
    )

    cat_counts: Counter[str] = Counter()
    dir_counts: Counter[str] = Counter()
    for t in ocr_tokens:
        if t.direction not in ("H", "V", "V_DOWN"):
            _, _, tw_t, th_t = t.bbox
            t.direction = "V" if th_t > tw_t * 1.45 else "H"
        if t.direction == "V":
            t.angle_deg = 90.0
        elif t.direction == "V_DOWN":
            t.angle_deg = 270.0
        else:
            t.angle_deg = 0.0
        if not t.category:
            t.category = _ocr_classify.classify_token_category(t)
        cat_counts[t.category] += 1
        dir_counts[t.direction] += 1

    raw_text_mask = ((bin_u8 > 0) & (orig_no_text_bin == 0)).astype(np.uint8) * 255
    gray_erase_mask: Optional[np.ndarray] = erasure_info.get("gray_erase_mask")
    max_gap_txt = max(22, int(round(sw * 9.0)))

    # 1. Pass-1 text erasure + single wire-intersection heal (clipped back to original ink)
    raw_bin = bin_u8.copy()
    raw_bin[raw_text_mask > 0] = 0
    no_text_binary, healed_p1 = _heal_fn(
        bin_u8,
        raw_text_mask,
        raw_bin,
        stroke_w=sw,
        max_bridge_gap=max_gap_txt,
    )
    no_text_binary = cv2.bitwise_and(no_text_binary, bin_u8)
    healed_cnt = int(healed_p1)

    no_text_gray, no_text_bgr = _paint_erased_pixels_on_gray_and_bgr(
        bin_u8,
        no_text_binary,
        gray,
        bgr,
        extra_erase_mask=gray_erase_mask,
    )

    # 2. Optional lightweight closed-loop Pass-2 verify-and-clean on `no_text_gray`
    p1_erased_cnt = len(erasure_info.get("erased_boxes") or ())
    p2_detected = 0
    p2_cleaned = 0
    p2_pixels_cleaned = 0
    try:
        active_cfg = _ocr_recall_cfg.get_ocr_recall_config()
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s2_ocr", "failed to load OCR recall config", exc=exc)
        else:
            _log.warning("s2_ocr.extract_text_layer: failed to load OCR recall config", exc_info=True)
        active_cfg = None

    if active_cfg is not None and getattr(active_cfg, "text_remover_enable_pass2_cleanup", False):
        try:
            p2_res, p2_telem = _ocr_text_remover.verify_and_clean_residual_text_pass2(
                no_text_gray,
                no_text_binary,
                no_text_bgr=no_text_bgr,
                pass1_boxes=erasure_info.get("pass1_boxes") or (),
                min_wire_length=min_wire_length,
                stroke_w=sw,
                cfg=active_cfg,
            )
            p2_detected = int(p2_telem.get("pass2_detected", 0))
            p2_cleaned = int(p2_telem.get("pass2_cleaned", 0))
            p2_pixels_cleaned = int(p2_telem.get("pass2_pixels_cleaned", 0))

            p2_bin_mask = p2_res.bin_erase_mask
            p2_gray_mask = p2_res.gray_erase_mask
            if np.any(p2_bin_mask > 0) or np.any(p2_gray_mask > 0):
                if np.any(p2_bin_mask > 0):
                    raw_p2 = no_text_binary.copy()
                    raw_p2[p2_bin_mask > 0] = 0
                    no_text_binary, healed_p2 = _heal_fn(
                        no_text_binary,
                        p2_bin_mask,
                        raw_p2,
                        stroke_w=sw,
                        max_bridge_gap=max_gap_txt,
                    )
                    healed_cnt += int(healed_p2)

                combined_gray_mask = p2_gray_mask
                if gray_erase_mask is not None and gray_erase_mask.shape[:2] == p2_gray_mask.shape[:2]:
                    combined_gray_mask = cv2.bitwise_or(gray_erase_mask, p2_gray_mask)
                no_text_gray, no_text_bgr = _paint_erased_pixels_on_gray_and_bgr(
                    bin_u8,
                    no_text_binary,
                    gray,
                    bgr,
                    extra_erase_mask=combined_gray_mask,
                )
        except Exception as exc:
            if ctx is not None:
                ctx.degrade("s2_ocr", "pass-2 residual text cleanup failed", exc=exc)
            else:
                _log.warning("s2_ocr.extract_text_layer: pass-2 cleanup failed", exc_info=True)

    final_text_mask = ((bin_u8 > 0) & (no_text_binary == 0)).astype(np.uint8) * 255

    return TextLayer(
        tokens=ocr_tokens,
        text_mask=final_text_mask,
        no_text_binary=no_text_binary,
        no_text_gray=no_text_gray,
        no_text_bgr=no_text_bgr,
        healed_intersections=healed_cnt,
        counts_by_category=dict(cat_counts),
        counts_by_direction=dict(dir_counts),
        pass1_boxes_erased=p1_erased_cnt,
        pass2_residual_detected=p2_detected,
        pass2_boxes_cleaned=p2_cleaned,
        pass2_pixels_cleaned=p2_pixels_cleaned,
    )


__all__ = [
    "TextLayer",
    "_build_thin_masks",
    "_measure_h_arm",
    "_measure_v_arm",
    "_paint_erased_pixels_on_gray_and_bgr",
    "_refresh_thin_masks_patch",
    "extract_text_layer",
    "heal_wire_intersections_across_mask",
]
