"""Wire-erased connected-component residual text proposal pass for schematic OCR."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from . import electronics_ocr as _electronics_ocr
from .classify import classify_text_token
from .common import (
    _RE_SHORT_NUM_OR_VOLT,
    _VALID_SINGLE_SCHEMATIC_LETTERS,
    _has_ascii_alnum,
    _is_coil_loop_gibberish,
)
from .ocr_recall_config import OCRRecallConfig
from .primitives import erase_long_wires, strip_colored_highlights_for_ocr

# (x0, y0, x1, y1, cw, ch, area, cx, cy, wire_touch_frac)
_CCGlyph = Tuple[int, int, int, int, int, int, int, float, float, float]
_CCRect = Tuple[int, int, int, int]


@dataclass
class _CCScale:
    """Font-height adaptive glyph size limits for the CC residual pass."""

    med_txt_h: float
    eff_min_h: int
    eff_max_h: int
    eff_max_w: int
    eff_max_area: int
    dash_max_thick: int


def _cc_strip_pale_highlighter(
    ocr_rgb: np.ndarray, color_bgr: Optional[np.ndarray], h: int, w: int
) -> np.ndarray:
    """Strip ONLY pale/wide red/pink highlighter ribbons (keep crisp dark/red voltage ink)."""
    del h, w
    return strip_colored_highlights_for_ocr(
        ocr_rgb,
        color_bgr,
        preset="pale_highlighter",
        preserve_dark_ink=False,
        copy_if_unchanged=True,
    )


def _cc_existing_rects_and_scale(
    existing_raw_items: Sequence[Tuple[Any, ...]],
    cfg: OCRRecallConfig,
    h: int,
    w: int,
) -> Tuple[List[_CCRect], _CCScale]:
    """Gather existing detector boxes & median text font height so CC scale adapts to scan DPI."""
    existing_rects: List[_CCRect] = []
    text_heights: List[float] = []
    for item in existing_raw_items:
        box, sc = item[0], float(item[2])
        if sc < min(cfg.det_text_score, 0.30):
            continue
        xs = [int(round(pt[0])) for pt in box]
        ys = [int(round(pt[1])) for pt in box]
        bx0, bx1 = max(0, min(xs)), min(w, max(xs))
        by0, by1 = max(0, min(ys)), min(h, max(ys))
        if bx1 <= bx0 + 1 or by1 <= by0 + 1:
            continue
        existing_rects.append((bx0, by0, bx1, by1))
        bw_e, bh_e = bx1 - bx0, by1 - by0
        short_side = min(bw_e, bh_e)
        if 8 <= short_side <= 96:
            text_heights.append(float(short_side))

    med_txt_h = float(np.median(text_heights)) if text_heights else 22.0
    scale = _CCScale(
        med_txt_h=med_txt_h,
        eff_min_h=max(int(cfg.cc_min_glyph_h), int(round(med_txt_h * 0.42))),
        eff_max_h=max(int(cfg.cc_max_glyph_h), int(round(med_txt_h * 1.65))),
        eff_max_w=max(int(cfg.cc_max_glyph_w), int(round(med_txt_h * 1.65))),
        eff_max_area=max(int(cfg.cc_max_glyph_area), int(round(med_txt_h * med_txt_h * 1.15))),
        dash_max_thick=max(5, int(round(0.20 * med_txt_h))),
    )
    return existing_rects, scale


def _cc_erase_long_wires(
    ink: np.ndarray, gray_w: np.ndarray, med_txt_h: float, cfg: OCRRecallConfig, h: int, w: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Morphologically erase long orthogonal wires (scaled to font height).

    Returns (clean_gray, resid, h_wires_dil, v_wires_dil).
    """
    wk_target = max(int(cfg.cc_min_wire_len), int(round(med_txt_h * 1.55)))
    wk = max(24, min(wk_target, max(24, min(h, w) // 5)))
    resid, long_wires, h_wires, v_wires = erase_long_wires(ink, h_len=wk, return_hv=True)
    k3 = np.ones((3, 3), np.uint8)
    h_wires_dil = cv2.dilate(h_wires, k3, iterations=1)
    v_wires_dil = cv2.dilate(v_wires, k3, iterations=1)

    # Wire-whitened grayscale canvas for clean cropping (preserves anti-aliased glyph strokes)
    clean_gray = gray_w.copy()
    clean_gray[long_wires > 0] = 255
    return clean_gray, resid, h_wires_dil, v_wires_dil


def _cc_mask_known_regions(
    resid: np.ndarray,
    existing_rects: List[_CCRect],
    component_bboxes: Optional[Sequence[Tuple[int, int, int, int]]],
    h: int,
    w: int,
) -> None:
    """Mask already-detected boxes and shrunk small-component interiors in `resid` (in place)."""
    for bx0, by0, bx1, by1 in existing_rects:
        # Inset 1px so grazed neighboring missed glyphs stay visible
        ex0 = min(bx1, bx0 + 1)
        ey0 = min(by1, by0 + 1)
        ex1 = max(ex0, bx1 - 1)
        ey1 = max(ey0, by1 - 1)
        if ex1 > ex0 and ey1 > ey0:
            resid[ey0:ey1, ex0:ex1] = 0

    # NEVER mask ICs/opamps/IEC rects (large components)
    if component_bboxes:
        for bx, by, bw_c, bh_c in component_bboxes:
            if bw_c < 18 or bh_c < 18 or max(bw_c, bh_c) > 150:
                continue
            ix = max(5, int(round(bw_c * 0.25)))
            iy = max(5, int(round(bh_c * 0.25)))
            rx0, ry0 = max(0, int(bx) + ix), max(0, int(by) + iy)
            rx1, ry1 = min(w, int(bx + bw_c) - ix), min(h, int(by + bh_c) - iy)
            if rx1 > rx0 + 2 and ry1 > ry0 + 2:
                resid[ry0:ry1, rx0:rx1] = 0


def _cc_extract_glyphs(
    resid: np.ndarray,
    h_wires_dil: np.ndarray,
    v_wires_dil: np.ndarray,
    scale: _CCScale,
    cfg: OCRRecallConfig,
) -> Tuple[List[_CCGlyph], List[_CCRect]]:
    """Extract glyph-sized non-bridging, non-wire-corner connected components.

    Returns (glyphs, sign_helpers); sign helpers are compact minus/dot strokes that may be
    attached to nearby horizontal clusters.
    """
    glyphs: List[_CCGlyph] = []
    sign_helpers: List[_CCRect] = []
    n_cc, lbl, stats, cents = cv2.connectedComponentsWithStats(resid, connectivity=8)
    if n_cc <= 1:
        return glyphs, sign_helpers

    med_txt_h = scale.med_txt_h
    dash_max_thick = scale.dash_max_thick
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])

        # Capture standalone minus signs / decimal dots as helpers (never standalone proposals)
        if 3 <= cw <= max(14, int(round(0.65 * med_txt_h))) and 1 <= ch <= dash_max_thick and area >= 4 and cw >= 2 * ch:
            sign_helpers.append((x, y, x + cw, y + ch))
            continue

        if area < cfg.cc_min_glyph_area or area > scale.eff_max_area:
            continue
        if cw < cfg.cc_min_glyph_w or cw > scale.eff_max_w or ch < scale.eff_min_h or ch > scale.eff_max_h:
            continue

        fill_ratio = float(area) / float(max(1, cw * ch))
        sub_mask = (lbl[y : y + ch, x : x + cw] == cid)
        sub_hw = (h_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        sub_vw = (v_wires_dil[y : y + ch, x : x + cw] > 0) & sub_mask
        touches_h = bool(np.any(sub_hw))
        touches_v = bool(np.any(sub_vw))

        # A CC touching BOTH a horizontal and a vertical long wire is a wire elbow ('L'),
        # T-junction ('T'), or crossing ('+'), never real text.
        if touches_h and touches_v:
            continue

        sub_w = sub_hw | sub_vw
        w_touch_px = int(np.count_nonzero(sub_w))
        w_touch_frac = float(w_touch_px) / float(max(1, area))

        # Reject filled junction dots touching a wire
        if fill_ratio >= 0.70 and cw <= max(11, int(round(0.45 * med_txt_h))) and ch <= max(11, int(round(0.45 * med_txt_h))) and w_touch_px > 0:
            continue
        # Reject ultra-thin wire slivers / dashed border strokes
        if min(cw, ch) <= dash_max_thick and max(cw, ch) >= 3.8 * max(1, min(cw, ch)) and (w_touch_px > 0 or min(cw, ch) <= 3):
            continue
        # Reject wire-bridging circuit symbols (diodes, resistor zigzags, cap plates, coil arcs)
        if w_touch_px > 0 and max(cw, ch) >= 12:
            ys_w, xs_w = np.nonzero(sub_w)
            if (cw >= 12 and (int(xs_w.max()) - int(xs_w.min())) >= max(10, int(0.58 * cw))) or (
                ch >= 12 and (int(ys_w.max()) - int(ys_w.min())) >= max(10, int(0.58 * ch))
            ):
                continue

        glyphs.append((x, y, x + cw, y + ch, cw, ch, area, float(cents[cid, 0]), float(cents[cid, 1]), w_touch_frac))
    return glyphs, sign_helpers


def _cc_cluster_glyphs(glyphs: List[_CCGlyph], cfg: OCRRecallConfig, *, axis: str) -> List[List[int]]:
    """Cluster residual glyphs along ``axis='H'`` (left-to-right, allowing lowered subscripts)
    or ``axis='V'`` (top-to-bottom, multi-glyph clusters only)."""
    is_v = axis == "V"
    r0, r1, c0, c1, cspan_idx = (1, 3, 0, 2, 4) if is_v else (0, 2, 1, 3, 5)
    order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][r0], glyphs[i][c0]))
    used: Set[int] = set()
    clusters: List[List[int]] = []
    for idx in order:
        if idx in used:
            continue
        cluster = [idx]
        used.add(idx)
        bx0, by0, bx1, by1 = glyphs[idx][:4]
        ref_span = float(glyphs[idx][cspan_idx])
        changed = True
        while changed and len(cluster) < cfg.cc_max_cluster_chars:
            changed = False
            r_lo, r_hi, c_lo, c_hi = (by0, by1, bx0, bx1) if is_v else (bx0, bx1, by0, by1)
            max_gap = max(8.0, 0.72 * max(ref_span, float(c_hi - c_lo)))
            best_j: Optional[int] = None
            best_d = 1e9
            for j in order:
                if j in used:
                    continue
                g = glyphs[j]
                d = float(g[r0] - r_hi)
                if d < -3.0 or d > max_gap or (g[r1] - r_lo) > 220:
                    continue
                g_cspan = g[cspan_idx]
                if g_cspan < 0.38 * ref_span or g_cspan > 2.3 * ref_span:
                    continue
                c_ov = min(c_hi, g[c1]) - max(c_lo, g[c0])
                min_c_pair = float(min(c_hi - c_lo, g_cspan))
                aligned = (c_ov >= 0.30 * min_c_pair) or (
                    not is_v
                    and c_ov >= -0.15 * ref_span
                    and g[c0] >= c_lo + 0.15 * ref_span
                    and g[c1] <= c_hi + 0.55 * ref_span
                )
                if aligned and d < best_d:
                    best_d = d
                    best_j = j
            if best_j is not None:
                cluster.append(best_j)
                used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                bx0, by0, bx1, by1 = min(bx0, gx0), min(by0, gy0), max(bx1, gx1), max(by1, gy1)
                ref_span = max(ref_span, float(glyphs[best_j][cspan_idx]))
                changed = True
        if not is_v or len(cluster) >= 2:
            clusters.append(cluster)
    return clusters


def _cc_is_covered_by_existing(existing_rects: List[_CCRect], x0: int, y0: int, x1: int, y1: int) -> bool:
    ba = float(max(1, (x1 - x0) * (y1 - y0)))
    for ex0, ey0, ex1, ey1 in existing_rects:
        iw = max(0, min(x1, ex1) - max(x0, ex0))
        ih = max(0, min(y1, ey1) - max(y0, ey0))
        if iw > 0 and ih > 0 and float(iw * ih) / ba >= 0.55:
            return True
    return False


def _cc_is_dashed_cluster(glyphs: List[_CCGlyph], cl: List[int], dash_max_thick: int) -> bool:
    """True when most member CCs of a cluster are flat thin dashes."""
    n_dash = sum(
        1 for i in cl
        if min(glyphs[i][4], glyphs[i][5]) <= dash_max_thick
        and max(glyphs[i][4], glyphs[i][5]) >= 2.6 * max(1, min(glyphs[i][4], glyphs[i][5]))
    )
    return n_dash >= max(2, int(math.ceil(0.60 * len(cl))))


def _cc_cluster_bounds(glyphs: List[_CCGlyph], cl: List[int]) -> Tuple[int, int, int, int]:
    return (
        min(glyphs[i][0] for i in cl),
        min(glyphs[i][1] for i in cl),
        max(glyphs[i][2] for i in cl),
        max(glyphs[i][3] for i in cl),
    )


def _cc_h_cluster_priority(
    glyphs: List[_CCGlyph],
    cl: List[int],
    bw_c: int,
    bh_c: int,
    in_multi_v: Set[int],
    scale: _CCScale,
) -> Optional[float]:
    """Proposal priority of a horizontal cluster, or None when it is rejected."""
    med_txt_h = scale.med_txt_h
    if len(cl) == 1:
        g = glyphs[cl[0]]
        if cl[0] in in_multi_v or g[9] > 0.12:
            return None
        asp = float(bw_c) / float(max(1, bh_c))
        if asp < 0.16 or asp > 1.45:
            return None
        if bh_c < max(9, scale.eff_min_h) or bh_c > min(scale.eff_max_h, max(48, int(round(med_txt_h * 1.45)))):
            return None
        return 1.0 - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))
    if _cc_is_dashed_cluster(glyphs, cl, scale.dash_max_thick):
        return None
    if bw_c < int(0.85 * bh_c) or bh_c > scale.eff_max_h * 1.4 or bh_c < scale.eff_min_h:
        return None
    return 2.0 + 0.15 * len(cl) - min(0.8, abs(bh_c - med_txt_h) / max(12.0, med_txt_h))


def _cc_collect_proposals(
    glyphs: List[_CCGlyph],
    h_clusters: List[List[int]],
    v_clusters: List[List[int]],
    sign_helpers: List[_CCRect],
    existing_rects: List[_CCRect],
    scale: _CCScale,
    h: int,
    w: int,
) -> List[Tuple[float, int, int, int, int, str, int]]:
    """Prioritized candidate proposal boxes: (priority, x0, y0, x1, y1, orient_hint, n_chars)."""
    med_txt_h = scale.med_txt_h
    raw_props: List[Tuple[float, int, int, int, int, str, int]] = []
    in_multi_v: Set[int] = {i for cl in v_clusters for i in cl}

    for cl in h_clusters:
        x0, y0, x1, y1 = _cc_cluster_bounds(glyphs, cl)
        for sx0, sy0, sx1, sy1 in sign_helpers:
            if 0 <= (x0 - sx1) <= 10 and sy0 >= y0 - 2 and sy1 <= y1 + 2:
                x0 = min(x0, sx0)
                break
        bw_c, bh_c = x1 - x0, y1 - y0
        prio = _cc_h_cluster_priority(glyphs, cl, bw_c, bh_c, in_multi_v, scale)
        if prio is None:
            continue
        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _cc_is_covered_by_existing(existing_rects, px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "H", len(cl)))

    for cl in v_clusters:
        x0, y0, x1, y1 = _cc_cluster_bounds(glyphs, cl)
        bw_c, bh_c = x1 - x0, y1 - y0
        if _cc_is_dashed_cluster(glyphs, cl, scale.dash_max_thick):
            continue
        if bh_c < int(1.10 * bw_c) or bw_c > scale.eff_max_w * 1.4 or bw_c < scale.eff_min_h:
            continue
        prio = 1.9 + 0.15 * len(cl) - min(0.8, abs(bw_c - med_txt_h) / max(12.0, med_txt_h))
        px0, py0 = max(0, x0 - 3), max(0, y0 - 3)
        px1, py1 = min(w, x1 + 3), min(h, y1 + 3)
        if not _cc_is_covered_by_existing(existing_rects, px0, py0, px1, py1):
            raw_props.append((prio, px0, py0, px1, py1, "V", len(cl)))
    return raw_props


def _cc_nms_proposals(
    raw_props: List[Tuple[float, int, int, int, int, str, int]], cfg: OCRRecallConfig
) -> List[Tuple[int, int, int, int, str, int]]:
    """NMS & cap proposals per tile (sorts `raw_props` in place by priority)."""
    raw_props.sort(key=lambda p: p[0], reverse=True)
    kept_props: List[Tuple[int, int, int, int, str, int]] = []
    for _, x0, y0, x1, y1, orient, n_ch in raw_props:
        ba = float(max(1, (x1 - x0) * (y1 - y0)))
        dup = False
        for kx0, ky0, kx1, ky1, kor, _ in kept_props:
            iw = max(0, min(x1, kx1) - max(x0, kx0))
            ih = max(0, min(y1, ky1) - max(y0, ky0))
            if iw > 0 and ih > 0:
                inter = float(iw * ih)
                ka = float(max(1, (kx1 - kx0) * (ky1 - ky0)))
                iou = inter / max(1.0, ba + ka - inter)
                if iou >= 0.45 or (kor == orient and inter / min(ba, ka) >= 0.72):
                    dup = True
                    break
        if not dup:
            kept_props.append((x0, y0, x1, y1, orient, n_ch))
            if len(kept_props) >= cfg.cc_max_proposals_per_tile:
                break
    return kept_props


def _cc_recognize_proposals(
    kept_props: List[Tuple[int, int, int, int, str, int]],
    clean_gray: np.ndarray,
    recognize_general_ocr_crops: Any,
    recognize_general_dual_orientation: Any,
) -> List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]]:
    """Batched ONNX recognition with electronics_ocr (H crops, then V crops in dual orientation)."""
    h_props = [p for p in kept_props if p[4] == "H"]
    v_props = [p for p in kept_props if p[4] == "V"]

    recognized: List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]] = []
    if h_props:
        h_crops = [clean_gray[y0:y1, x0:x1] for x0, y0, x1, y1, _, _ in h_props]
        h_res = recognize_general_ocr_crops(h_crops, strip_borders=True)
        for (x0, y0, x1, y1, _, n_ch), crop_g, (txt, sc) in zip(h_props, h_crops, h_res):
            recognized.append((x0, y0, x1, y1, txt, float(sc), "H", n_ch, crop_g))

    if v_props:
        v_crops_90 = [
            cv2.rotate(clean_gray[y0:y1, x0:x1], cv2.ROTATE_90_CLOCKWISE)
            for x0, y0, x1, y1, _, _ in v_props
        ]
        v_res = recognize_general_dual_orientation(v_crops_90, strip_borders=True)
        for (x0, y0, x1, y1, _, n_ch), crop_90, (txt, sc, vdir) in zip(v_props, v_crops_90, v_res):
            crop_up = cv2.rotate(crop_90, cv2.ROTATE_180) if vdir == "V_DOWN" else crop_90
            recognized.append((x0, y0, x1, y1, txt, float(sc), vdir, n_ch, crop_up))
    return recognized


def _cc_single_char_passes(
    alnum: str, sc: float, bw_p: int, bh_p: int, cfg: OCRRecallConfig, max_single_span: int
) -> bool:
    ch_u = alnum.upper()
    if ch_u.isdigit():
        if not cfg.allow_single_digit_tokens or sc < cfg.cc_min_score_single:
            return False
    elif ch_u in _VALID_SINGLE_SCHEMATIC_LETTERS:
        if not cfg.allow_single_letter_tokens:
            return False
        extra_guard = 0.05 if ch_u in ("L", "T") else 0.02
        if sc < min(0.96, cfg.cc_min_score_single + extra_guard):
            return False
    else:
        return False
    return max(bw_p, bh_p) <= max_single_span


def _cc_multi_char_passes(t_clean: str, alnum: str, sc: float, cfg: OCRRecallConfig) -> bool:
    info = classify_text_token(t_clean)
    role = info.get("role", "other")
    hint = info.get("comp_hint")
    is_known_short = bool(_RE_SHORT_NUM_OR_VOLT.fullmatch(t_clean.replace(" ", "")))
    if role in ("refdes", "part_number", "multi_refdes") or (role == "value" and hint is not None):
        req = max(0.62, cfg.cc_min_score - 0.04)
    elif role in ("value", "net") or is_known_short:
        req = cfg.cc_min_score
    else:
        if len(alnum) <= 2:
            return False
        req = min(0.93, cfg.cc_min_score + 0.09)
    return sc >= req


def _cc_precision_gate(
    recognized: List[Tuple[int, int, int, int, str, float, str, int, np.ndarray]],
    cfg: OCRRecallConfig,
    med_txt_h: float,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """Strict precision gate on CC residual detections."""
    out_items: List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]] = []
    max_single_span = max(54, int(round(med_txt_h * 1.65)))
    for x0, y0, x1, y1, txt, sc, tdir, _n_ch, _ in recognized:
        t_clean = (txt or "").strip()
        if not t_clean or not _has_ascii_alnum(t_clean) or _is_coil_loop_gibberish(t_clean):
            continue
        if "--" in t_clean or t_clean.count("-") >= 2 or re.fullmatch(r"[A-Za-z0-9][.,:;]+", t_clean):
            continue
        alnum = re.sub(r"[^A-Za-z0-9]", "", t_clean)
        if not alnum:
            continue

        bw_p = x1 - x0
        bh_p = y1 - y0
        if len(alnum) == 1:
            if not _cc_single_char_passes(alnum, sc, bw_p, bh_p, cfg, max_single_span):
                continue
        elif not _cc_multi_char_passes(t_clean, alnum, sc, cfg):
            continue

        pts = [[float(x0), float(y0)], [float(x1), float(y0)], [float(x1), float(y1)], [float(x0), float(y1)]]
        out_items.append(
            (pts, t_clean, float(sc), tdir, {"source": "cc_residual", "eocr_verified": True})
        )
    return out_items


def _extract_cc_residual_raw_items(
    ocr_rgb: np.ndarray,
    binary: Optional[np.ndarray],
    existing_raw_items: Sequence[Tuple[Any, ...]],
    cfg: OCRRecallConfig,
    *,
    color_bgr: Optional[np.ndarray] = None,
    component_bboxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> List[Tuple[List[List[float]], str, float, str, Dict[str, Any]]]:
    """
    Wire-Erased Connected-Component Residual Text Proposal Pass:
    Finds compact 1-6 character text clusters (horizontal AND vertical — pin numbers
    `1..24`, bare numbers `47`/`100`, single letters `B`/`E`/`C`/`L`/`R`, tiny
    subscripts `R2`/`C4`/`Q9`) left behind by the detector, batch-recognizes them with
    `electronics_ocr`, and emits strictly verified alphanumeric detections.
    """
    if not cfg.enable_cc_residual_pass or ocr_rgb is None or ocr_rgb.size == 0:
        return []
    if not _electronics_ocr.is_electronics_ocr_available():
        return []

    h, w = ocr_rgb.shape[:2]
    if h < 24 or w < 24:
        return []

    work_bgr = _cc_strip_pale_highlighter(ocr_rgb, color_bgr, h, w)
    gray_w = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY) if work_bgr.ndim == 3 else work_bgr
    if binary is not None and binary.shape[:2] == (h, w):
        ink = cv2.bitwise_or((binary > 0).astype(np.uint8) * 255, (gray_w < 172).astype(np.uint8) * 255)
    else:
        ink = (gray_w < 175).astype(np.uint8) * 255

    existing_rects, scale = _cc_existing_rects_and_scale(existing_raw_items, cfg, h, w)
    clean_gray, resid, h_wires_dil, v_wires_dil = _cc_erase_long_wires(ink, gray_w, scale.med_txt_h, cfg, h, w)
    _cc_mask_known_regions(resid, existing_rects, component_bboxes, h, w)

    glyphs, sign_helpers = _cc_extract_glyphs(resid, h_wires_dil, v_wires_dil, scale, cfg)
    if not glyphs:
        return []

    h_clusters = _cc_cluster_glyphs(glyphs, cfg, axis="H")
    v_clusters = _cc_cluster_glyphs(glyphs, cfg, axis="V") if cfg.cc_enable_vertical else []
    raw_props = _cc_collect_proposals(glyphs, h_clusters, v_clusters, sign_helpers, existing_rects, scale, h, w)
    if not raw_props:
        return []
    kept_props = _cc_nms_proposals(raw_props, cfg)

    recognized = _cc_recognize_proposals(
        kept_props,
        clean_gray,
        _electronics_ocr.recognize_general_ocr_crops,
        _electronics_ocr.recognize_general_dual_orientation,
    )
    return _cc_precision_gate(recognized, cfg, scale.med_txt_h)
