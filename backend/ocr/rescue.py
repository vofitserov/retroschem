"""Large-sheet rescue of unlabeled components' side RefDes text."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from ..vector_decomp.ocr_recall_config import OCRRecallConfig, get_ocr_recall_config
from ..vector_decomp.schema import AnnotatedTextToken, DetectedElement
from .common import (
    _E24_BARE_RES_VALS,
    _has_ascii_alnum,
    _hints_same_family,
    _is_coil_loop_gibberish,
    _point_in_any_rect,
    _set_token_extra,
    _token_element_distance,
)
from .classify import classify_text_token, classify_token_category
from .associate import _compatibility_weight

_log = logging.getLogger("backend.vector_decomp.ocr_annotator")


def _extract_flank_text_clusters_local(
    patch_gray: np.ndarray,
    *,
    mask_rects: Sequence[Tuple[int, int, int, int]],
    min_wire_len: int,
    max_clusters: int = 8,
) -> Tuple[List[Tuple[int, int, int, int]], List[Tuple[int, int, int, int]], np.ndarray]:
    """
    Wire-erased connected-component cluster extractor on a compact local neighborhood
    around an unlabeled component. Returns `(h_boxes, v_boxes, clean_gray)` in patch-local
    `(x0, y0, x1, y1)` coordinates, completely free of long orthogonal wires,
    neighboring component bodies, and already-covered strong OCR tokens.
    """
    ph, pw = patch_gray.shape[:2]
    if ph < 16 or pw < 16:
        return [], [], patch_gray

    bg = float(np.percentile(patch_gray, 90))
    thr = min(182, max(122, int(round(bg - 42.0))))
    ink = (patch_gray < thr).astype(np.uint8) * 255

    wk = max(24, min(int(min_wire_len), max(24, min(ph, pw) // 2)))
    h_w = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk, 1)))
    v_w = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk)))
    wires = cv2.bitwise_or(h_w, v_w)
    k3 = np.ones((3, 3), np.uint8)
    h_w_dil = cv2.dilate(h_w, k3, iterations=1)
    v_w_dil = cv2.dilate(v_w, k3, iterations=1)

    # Wire-whitened grayscale canvas so grazed orthogonal wires never masquerade as leading '1's!
    clean_gray = patch_gray.copy()
    clean_gray[wires > 0] = 255

    resid = cv2.bitwise_and(ink, cv2.bitwise_not(wires))
    for mx0, my0, mx1, my1 in mask_rects:
        rx0, ry0 = max(0, mx0), max(0, my0)
        rx1, ry1 = min(pw, mx1), min(ph, my1)
        if rx1 > rx0 and ry1 > ry0:
            resid[ry0:ry1, rx0:rx1] = 0

    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(resid, connectivity=8)
    if n_cc <= 1:
        return [], [], clean_gray

    glyphs: List[Tuple[int, int, int, int, int, int]] = []
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 10 or area > 850 or cw < 2 or ch < 6 or cw > 48 or ch > 48:
            continue
        sub = (lbl[y : y + ch, x : x + cw] == cid)
        th_w = bool(np.any((h_w_dil[y : y + ch, x : x + cw] > 0) & sub))
        tv_w = bool(np.any((v_w_dil[y : y + ch, x : x + cw] > 0) & sub))
        if th_w and tv_w:
            continue
        if min(cw, ch) <= 3 and max(cw, ch) >= 4.0 * max(1, min(cw, ch)):
            continue
        glyphs.append((x, y, x + cw, y + ch, cw, ch))

    if len(glyphs) < 2:
        return [], [], clean_gray

    # Horizontal clustering (allows lowered subscript y-offset)
    h_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][0], glyphs[i][1]))
    h_used: Set[int] = set()
    h_boxes: List[Tuple[int, int, int, int]] = []
    for i in h_order:
        if i in h_used:
            continue
        cl = [i]
        h_used.add(i)
        cx0, cy0, cx1, cy1 = glyphs[i][:4]
        ch_ref = float(glyphs[i][5])
        changed = True
        while changed and len(cl) < 7:
            changed = False
            max_gap = max(8.0, 0.75 * max(ch_ref, float(cy1 - cy0)))
            best_j: Optional[int] = None
            best_dx = 1e9
            for j in h_order:
                if j in h_used:
                    continue
                gx0, gy0, gx1, gy1, _, gch = glyphs[j]
                dx = float(gx0 - cx1)
                if dx < -3.0 or dx > max_gap or (gx1 - cx0) > 190:
                    continue
                if gch < 0.38 * ch_ref or gch > 2.3 * ch_ref:
                    continue
                y_ov = min(cy1, gy1) - max(cy0, gy0)
                min_h_pair = float(min(cy1 - cy0, gch))
                is_aligned = (y_ov >= 0.28 * min_h_pair) or (
                    y_ov >= -0.15 * ch_ref and gy0 >= cy0 + 0.15 * ch_ref and gy1 <= cy1 + 0.55 * ch_ref
                )
                if not is_aligned:
                    continue
                if dx < best_dx:
                    best_dx = dx
                    best_j = j
            if best_j is not None:
                cl.append(best_j)
                h_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                ch_ref = max(ch_ref, float(glyphs[best_j][5]))
                changed = True
        if len(cl) >= 2:
            bw_c, bh_c = cx1 - cx0, cy1 - cy0
            if bw_c >= int(0.85 * bh_c) and 10 <= bh_c <= 60 and bw_c <= 200:
                h_boxes.append((max(0, cx0 - 3), max(0, cy0 - 3), min(pw, cx1 + 3), min(ph, cy1 + 3)))

    # Vertical clustering
    v_order = sorted(range(len(glyphs)), key=lambda i: (glyphs[i][1], glyphs[i][0]))
    v_used: Set[int] = set()
    v_boxes: List[Tuple[int, int, int, int]] = []
    for i in v_order:
        if i in v_used:
            continue
        cl = [i]
        v_used.add(i)
        cx0, cy0, cx1, cy1 = glyphs[i][:4]
        cw_ref = float(glyphs[i][4])
        changed = True
        while changed and len(cl) < 7:
            changed = False
            max_gap = max(8.0, 0.75 * max(cw_ref, float(cx1 - cx0)))
            best_j = None
            best_dy = 1e9
            for j in v_order:
                if j in v_used:
                    continue
                gx0, gy0, gx1, gy1, gcw, _ = glyphs[j]
                dy = float(gy0 - cy1)
                if dy < -3.0 or dy > max_gap or (gy1 - cy0) > 190:
                    continue
                if gcw < 0.38 * cw_ref or gcw > 2.3 * cw_ref:
                    continue
                x_ov = min(cx1, gx1) - max(cx0, gx0)
                min_w_pair = float(min(cx1 - cx0, gcw))
                if x_ov < 0.28 * min_w_pair:
                    continue
                if dy < best_dy:
                    best_dy = dy
                    best_j = j
            if best_j is not None:
                cl.append(best_j)
                v_used.add(best_j)
                gx0, gy0, gx1, gy1 = glyphs[best_j][:4]
                cx0, cy0 = min(cx0, gx0), min(cy0, gy0)
                cx1, cy1 = max(cx1, gx1), max(cy1, gy1)
                cw_ref = max(cw_ref, float(glyphs[best_j][4]))
                changed = True
        if len(cl) >= 2:
            bw_c, bh_c = cx1 - cx0, cy1 - cy0
            if bh_c >= int(1.10 * bw_c) and 10 <= bw_c <= 60 and bh_c <= 200:
                v_boxes.append((max(0, cx0 - 3), max(0, cy0 - 3), min(pw, cx1 + 3), min(ph, cy1 + 3)))

    return h_boxes[:max_clusters], v_boxes[:max_clusters], clean_gray


def _rescue_unlabeled_component_side_refdes(
    src_gray: np.ndarray,
    elements: Sequence[DetectedElement],
    tokens: List[AnnotatedTextToken],
    *,
    excl_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    recall_config: Optional[OCRRecallConfig] = None,
    color_bgr: Optional[np.ndarray] = None,
) -> List[AnnotatedTextToken]:
    """
    Component-Guided Active OCR Re-Scan for unlabeled component flanks (missing
    RefDes, missing nominal Values, and missing Semiconductor/IC Part Numbers).

    Combines two ultra-high-precision batched `electronics_ocr` passes with ZERO
    hallucinations and ZERO auto-numbering:
      1. **Seeded RefDes flank expansion**: expands weak/clipped boxes near
         unlabeled components (e.g. vertical `'5n'` -> `'R57'`, `'D5'`), requiring
         unconstrained `electronics_ocr` confidence >= 0.90 + exact family prefix.
      2. **Wire-erased ink-CC active flank re-scan** (when `cfg.enable_component_active_rescan`):
         for any component still missing a nearby compatible RefDes, nominal Value,
         or Part Number, extracts wire-erased residual ink glyph clusters from its
         unclaimed flanks and runs batched `electronics_ocr` (H + dual-orientation V
         + pixel decimal-dot recovery) gated by strict component-class conditioning
         and high confidence thresholds (`>= 0.86` RefDes/PN, `>= 0.88` Value).
    """
    if src_gray is None or src_gray.size == 0 or not elements:
        return tokens
    try:
        from ..vector_decomp.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
        from ..vector_decomp.vertical_ocr import recover_missing_decimal_dot

        if not is_electronics_ocr_available():
            return tokens
    except Exception:
        return tokens

    cfg = get_ocr_recall_config(recall_config)

    _PROBE_PREFIXES: Dict[str, Tuple[str, ...]] = {
        "res": ("R",),
        "varres": ("VR", "RV", "R"),
        "cap": ("C",),
        "polcap": ("C",),
        "varcap": ("VC", "TC", "C"),
        "diode": ("D", "CR"),
        "zener": ("D", "ZD"),
        "npn": ("Q", "TR"),
        "pnp": ("Q", "TR"),
        "njf": ("Q", "TR"),
        "pjf": ("Q", "TR"),
        "nmos": ("Q", "TR"),
        "pmos": ("Q", "TR"),
        "ind": ("L",),
        "ic": ("IC", "U"),
        "opamp": ("IC", "U"),
        "opamp2": ("IC", "U"),
    }
    _VALUE_ELIGIBLE_TYPES: Set[str] = {"res", "varres", "cap", "polcap", "varcap", "ind", "zener"}
    _PN_ELIGIBLE_TYPES: Set[str] = {
        "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic",
    }

    h_g, w_g = src_gray.shape[:2]
    ref_tokens = [t for t in tokens if t.role == "refdes"]
    val_tokens = [t for t in tokens if t.role == "value"]
    pn_tokens = [t for t in tokens if t.role == "part_number"]
    strong_tokens = [
        t for t in tokens
        if t.score >= 0.60 and t.role in ("refdes", "value", "part_number", "net", "multi_refdes")
    ]
    weak_seed_tokens = [
        t for t in tokens
        if t.role != "refdes"
        and (
            t.score < 0.60
            or t.role == "other"
            or (t.role == "value" and t.score < 0.65 and len((t.raw_text or t.text or "").strip()) <= 3)
        )
    ]

    # Pre-index existing refdes locations for fast duplicate prevention
    existing_ref_locs: Dict[str, List[Tuple[float, float]]] = {}
    for rt in ref_tokens:
        existing_ref_locs.setdefault((rt.text or "").upper(), []).append((rt.cx, rt.cy))

    def _box_overlap_frac(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        ix = max(0, min(ax1, bx1) - max(ax0, bx0))
        iy = max(0, min(ay1, by1) - max(ay0, by0))
        if ix <= 0 or iy <= 0:
            return 0.0
        inter = float(ix * iy)
        area_a = float(max(1, (ax1 - ax0) * (ay1 - ay0)))
        area_b = float(max(1, (bx1 - bx0) * (by1 - by0)))
        return inter / min(area_a, area_b)

    def _has_near_role(el: DetectedElement, role_toks: Sequence[AnnotatedTextToken], near_r: float) -> bool:
        for rt in role_toks:
            if _compatibility_weight(rt, el) is None:
                continue
            d_rt_el = _token_element_distance(rt, el)[0]
            if d_rt_el > near_r:
                continue
            owned_by_other = any(
                other is not el
                and _compatibility_weight(rt, other) is not None
                and _token_element_distance(rt, other)[0] + 6.0 < d_rt_el
                for other in elements
            )
            if not owned_by_other:
                return True
        return False

    # -----------------------------------------------------------------------
    # Pass 1: Seeded RefDes flank expansion (preserves exact high-precision behavior)
    # -----------------------------------------------------------------------
    probe_jobs: List[Tuple[DetectedElement, Tuple[int, int, int, int], str, np.ndarray]] = []
    if weak_seed_tokens:
        for el in elements:
            allowed_prefs = _PROBE_PREFIXES.get(el.comp_type)
            if not allowed_prefs or el.comp_type in ("ic", "opamp", "opamp2"):
                continue
            ex, ey, ew, eh = el.bbox
            if ew < 14 or eh < 14 or max(ew, eh) > 180:
                continue
            near_r = max(72.0, 1.35 * max(ew, eh))
            if _has_near_role(el, ref_tokens, near_r):
                continue

            is_vert_el = eh > ew * 1.15
            flanks: List[Tuple[Tuple[int, int, int, int], bool]] = []
            if is_vert_el:
                fw = max(44, int(round(0.72 * eh)))
                py = max(8, int(round(0.16 * eh)))
                flanks.append(((ex - fw, ey - py, ex + 2, ey + eh + py), True))
                flanks.append(((ex + ew - 2, ey - py, ex + ew + fw, ey + eh + py), True))
            else:
                fw = max(52, int(round(1.25 * max(ew, eh))))
                py = max(14, int(round(0.45 * eh)))
                flanks.append(((ex - fw, ey - py, ex + 2, ey + eh + py), False))
                fh = max(44, int(round(1.05 * max(ew, eh))))
                px = max(12, int(round(0.35 * ew)))
                flanks.append(((ex - px, ey - fh, ex + ew + px, ey + 2), False))

            for (fx0, fy0, fx1, fy1), try_rot90 in flanks:
                fx0 = max(0, fx0)
                fy0 = max(0, fy0)
                fx1 = min(w_g, fx1)
                fy1 = min(h_g, fy1)
                if fx1 - fx0 < 18 or fy1 - fy0 < 18:
                    continue

                # Trim flank edges away from any strong existing token that only grazes the border
                for st in strong_tokens:
                    sx0, sy0, sw, sh = st.bbox
                    sx1, sy1 = sx0 + sw, sy0 + sh
                    if sx1 <= fx0 or sx0 >= fx1 or sy1 <= fy0 or sy0 >= fy1:
                        continue
                    if sy1 > fy0 and sy1 < fy0 + (fy1 - fy0) * 0.45 and sy0 < fy0:
                        fy0 = sy1
                    elif sy0 < fy1 and sy0 > fy1 - (fy1 - fy0) * 0.45 and sy1 > fy1:
                        fy1 = sy0
                if fx1 - fx0 < 18 or fy1 - fy0 < 18:
                    continue

                fcx = 0.5 * (fx0 + fx1)
                fcy = 0.5 * (fy0 + fy1)
                if excl_rects and _point_in_any_rect(fcx, fcy, excl_rects):
                    continue

                d_self = math.hypot(el.cx - fcx, el.cy - fcy)
                if any(
                    other is not el
                    and other.comp_type != "gnd"
                    and (
                        math.hypot(other.cx - fcx, other.cy - fcy) + 6.0 < d_self
                        or _box_overlap_frac((fx0, fy0, fx1, fy1), (other.bbox[0], other.bbox[1], other.bbox[0] + other.bbox[2], other.bbox[1] + other.bbox[3])) >= 0.35
                    )
                    for other in elements
                ):
                    continue

                if any(
                    _box_overlap_frac((fx0, fy0, fx1, fy1), (st.bbox[0], st.bbox[1], st.bbox[0] + st.bbox[2], st.bbox[1] + st.bbox[3])) >= 0.45
                    for st in strong_tokens
                ):
                    continue

                if not any(
                    _box_overlap_frac((fx0, fy0, fx1, fy1), (wt.bbox[0], wt.bbox[1], wt.bbox[0] + wt.bbox[2], wt.bbox[1] + wt.bbox[3])) >= 0.40
                    for wt in weak_seed_tokens
                ):
                    continue

                patch = src_gray[fy0:fy1, fx0:fx1]
                dark_frac = float(np.mean(patch < 150))
                if dark_frac < 0.015 or dark_frac > 0.55:
                    continue

                if try_rot90:
                    probe_jobs.append((el, (fx0, fy0, fx1, fy1), "V", cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)))
                probe_jobs.append((el, (fx0, fy0, fx1, fy1), "H", patch))

    added_tokens: List[AnnotatedTextToken] = []
    rescued_boxes: List[Tuple[int, int, int, int]] = []
    rescued_ref_els: Set[str] = set()

    if probe_jobs:
        try:
            preds = recognize_general_ocr_crops([job[3] for job in probe_jobs], strip_borders=True)
        except Exception:
            preds = []
        best_per_el: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        for (el, fbox, fdir, _), (pred_txt, pred_sc) in zip(probe_jobs, preds):
            sc = float(pred_sc)
            if not pred_txt or sc < 0.90:
                continue
            info = classify_text_token(pred_txt)
            if info.get("role") != "refdes":
                continue
            ref_txt = str(info.get("text") or "").upper()
            m_pref = re.match(r"^([A-Z]+)\d+[A-Z]?$", ref_txt)
            if not m_pref or m_pref.group(1) not in _PROBE_PREFIXES.get(el.comp_type, ()):
                continue
            fcx = 0.5 * (fbox[0] + fbox[2])
            fcy = 0.5 * (fbox[1] + fbox[3])
            if any(math.hypot(rx - fcx, ry - fcy) <= 900.0 for rx, ry in existing_ref_locs.get(ref_txt, [])):
                continue
            prev = best_per_el.get(el.id)
            if prev is None or sc > prev[0]:
                best_per_el[el.id] = (sc, fbox, fdir, info, pred_txt)

        ordered_rescues = sorted(best_per_el.items(), key=lambda x: x[1][0], reverse=True)
        for el_id, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in ordered_rescues:
            ref_txt = str(info["text"]).upper()
            fcx = 0.5 * (fx0 + fx1)
            fcy = 0.5 * (fy0 + fy1)
            if any(math.hypot(rx - fcx, ry - fcy) <= 900.0 for rx, ry in existing_ref_locs.get(ref_txt, [])):
                continue
            existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
            nt = AnnotatedTextToken(
                text=info["text"],
                raw_text=raw_pred,
                cx=fcx,
                cy=fcy,
                bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                score=sc,
                role="refdes",
                comp_hint=info.get("comp_hint"),
                direction=fdir,
                angle_deg=90.0 if fdir == "V" else 0.0,
            )
            _set_token_extra(nt, {"source": "eocr_side_probe"})
            nt.category = classify_token_category(nt)
            added_tokens.append(nt)
            rescued_boxes.append((fx0, fy0, fx1, fy1))
            rescued_ref_els.add(el_id)

    # -----------------------------------------------------------------------
    # Pass 2: Wire-erased ink-CC active flank re-scan (missing RefDes, Value, PN)
    # -----------------------------------------------------------------------
    if cfg.enable_component_active_rescan:
        all_strong_now = list(strong_tokens) + added_tokens
        active_h_jobs: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], np.ndarray]] = []
        active_v_jobs: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], np.ndarray]] = []
        seen_active_boxes: List[Tuple[int, int, int, int]] = []

        for el in elements:
            allowed_prefs = _PROBE_PREFIXES.get(el.comp_type)
            if not allowed_prefs:
                continue
            ex, ey, ew, eh = el.bbox
            if ew < 12 or eh < 12 or max(ew, eh) > 220:
                continue
            near_r = max(72.0, 1.35 * max(ew, eh))
            needs_ref = (el.id not in rescued_ref_els) and (not _has_near_role(el, ref_tokens, near_r))
            needs_val = (el.comp_type in _VALUE_ELIGIBLE_TYPES) and (not _has_near_role(el, val_tokens, near_r))
            needs_pn = (el.comp_type in _PN_ELIGIBLE_TYPES) and (not _has_near_role(el, pn_tokens, near_r))
            if not (needs_ref or needs_val or needs_pn):
                continue

            pad = max(56, min(115, int(round(1.45 * max(ew, eh)))))
            nx0 = max(0, ex - pad)
            ny0 = max(0, ey - pad)
            nx1 = min(w_g, ex + ew + pad)
            ny1 = min(h_g, ey + eh + pad)
            if (nx1 - nx0) < 28 or (ny1 - ny0) < 28:
                continue

            # Build local mask rectangles: all component bodies (inset 1px) + strong existing tokens
            mask_rects: List[Tuple[int, int, int, int]] = []
            for other in elements:
                ox, oy, ow, oh = other.bbox
                if ox + ow <= nx0 or ox >= nx1 or oy + oh <= ny0 or oy >= ny1:
                    continue
                if other.comp_type == "res" and other.vector_evidence.get("iec_rect"):
                    continue
                if other.comp_type in ("ic", "opamp", "opamp2"):
                    continue
                mask_rects.append((ox - nx0 + 1, oy - ny0 + 1, ox + ow - nx0 - 1, oy + oh - ny0 - 1))
            for st in all_strong_now:
                sx, sy, sw, sh = st.bbox
                if sx + sw <= nx0 or sx >= nx1 or sy + sh <= ny0 or sy >= ny1:
                    continue
                mask_rects.append((sx - nx0 + 1, sy - ny0 + 1, sx + sw - nx0 - 1, sy + sh - ny0 - 1))

            local_gray = src_gray[ny0:ny1, nx0:nx1]
            h_cl, v_cl, local_clean_gray = _extract_flank_text_clusters_local(
                local_gray,
                mask_rects=mask_rects,
                min_wire_len=max(28, int(round(0.95 * max(ew, eh)))),
                max_clusters=6,
            )

            for orient, cl_list in (("H", h_cl), ("V", v_cl)):
                for lx0, ly0, lx1, ly1 in cl_list:
                    gx0, gy0 = nx0 + lx0, ny0 + ly0
                    gx1, gy1 = nx0 + lx1, ny0 + ly1
                    fcx, fcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
                    if excl_rects and _point_in_any_rect(fcx, fcy, excl_rects):
                        continue
                    # Must sit within local flank reach of `el` and not belong to a closer component
                    dx_e = max(0.0, ex - gx1, gx0 - (ex + ew))
                    dy_e = max(0.0, ey - gy1, gy0 - (ey + eh))
                    d_self = math.hypot(dx_e, dy_e)
                    if d_self > near_r * 0.92:
                        continue
                    closer_other = False
                    for other in elements:
                        if other is el or other.comp_type == "gnd":
                            continue
                        ox, oy, ow, oh = other.bbox
                        if _box_overlap_frac((gx0, gy0, gx1, gy1), (ox, oy, ox + ow, oy + oh)) >= 0.35:
                            closer_other = True
                            break
                        odx = max(0.0, ox - gx1, gx0 - (ox + ow))
                        ody = max(0.0, oy - gy1, gy0 - (oy + oh))
                        if math.hypot(odx, ody) + 8.0 < d_self:
                            closer_other = True
                            break
                    if closer_other:
                        continue
                    if any(
                        _box_overlap_frac((gx0, gy0, gx1, gy1), (st.bbox[0], st.bbox[1], st.bbox[0] + st.bbox[2], st.bbox[1] + st.bbox[3])) >= 0.45
                        for st in all_strong_now
                    ):
                        continue
                    if any(_box_overlap_frac((gx0, gy0, gx1, gy1), sb) >= 0.65 for sb in seen_active_boxes):
                        continue
                    crop_p = local_clean_gray[ly0:ly1, lx0:lx1]
                    if crop_p.size == 0:
                        continue
                    seen_active_boxes.append((gx0, gy0, gx1, gy1))
                    if orient == "H":
                        active_h_jobs.append((el, needs_ref, needs_val, needs_pn, (gx0, gy0, gx1, gy1), crop_p))
                    else:
                        active_v_jobs.append((el, needs_ref, needs_val, needs_pn, (gx0, gy0, gx1, gy1), crop_p))
            if (len(active_h_jobs) + len(active_v_jobs)) >= 140:
                break

        active_preds: List[Tuple[DetectedElement, bool, bool, bool, Tuple[int, int, int, int], str, float, str]] = []
        if active_h_jobs:
            try:
                res_ah = recognize_general_ocr_crops([j[5] for j in active_h_jobs], strip_borders=True)
                for (el, nr, nv, npn, gbox, crop_p), (txt_r, sc_r) in zip(active_h_jobs, res_ah):
                    txt_c = recover_missing_decimal_dot(str(txt_r or ""), crop_p)
                    active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), "H"))
            except Exception:
                _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)
        if active_v_jobs:
            try:
                v_rot = [cv2.rotate(j[5], cv2.ROTATE_90_CLOCKWISE) for j in active_v_jobs]
                res_av = recognize_general_dual_orientation(v_rot, strip_borders=True)
                for (el, nr, nv, npn, gbox, _), crop_90, (txt_r, sc_r, vdir) in zip(active_v_jobs, v_rot, res_av):
                    crop_up = cv2.rotate(crop_90, cv2.ROTATE_180) if vdir == "V_DOWN" else crop_90
                    txt_c = recover_missing_decimal_dot(str(txt_r or ""), crop_up)
                    active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), vdir))
            except Exception:
                _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)

        best_active_ref: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        best_active_val: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}
        best_active_pn: Dict[str, Tuple[float, Tuple[int, int, int, int], str, Dict[str, Any], str]] = {}

        ref_min_sc = float(cfg.component_active_rescan_refdes_min_score)
        val_min_sc = float(cfg.component_active_rescan_value_min_score)

        for el, needs_ref, needs_val, needs_pn, gbox, pred_txt, sc, fdir in active_preds:
            s_pred = (pred_txt or "").strip()
            if not s_pred or not _has_ascii_alnum(s_pred) or _is_coil_loop_gibberish(s_pred):
                continue
            info = classify_text_token(s_pred)
            role = info.get("role", "other")
            hint = info.get("comp_hint")
            fcx = 0.5 * (gbox[0] + gbox[2])
            fcy = 0.5 * (gbox[1] + gbox[3])

            if needs_ref and role == "refdes":
                ref_txt = str(info.get("text") or "").upper()
                req_r = max(ref_min_sc, 0.90 if len(ref_txt) <= 2 else ref_min_sc)
                m_pref = re.match(r"^([A-Z]+)\d+[A-Z]?$", ref_txt)
                # For unseeded CC active rescan, strictly require sheet-wide uniqueness
                if sc >= req_r and m_pref and m_pref.group(1) in _PROBE_PREFIXES.get(el.comp_type, ()):
                    if ref_txt not in existing_ref_locs:
                        prev = best_active_ref.get(el.id)
                        if prev is None or sc > prev[0]:
                            best_active_ref[el.id] = (sc, gbox, fdir, info, s_pred)

            elif needs_val and role == "value":
                val_ok = False
                req_v = val_min_sc
                if el.comp_type in ("res", "varres"):
                    v_txt = str(info.get("text") or "").strip()
                    if hint in ("res", "varres"):
                        # Guard against grazed-wire artifacts like '10.5(2W)' -> '10.5' (non-E24 bare float >= 10)
                        if re.fullmatch(r"\d+(?:\.\d+)?", v_txt):
                            fv = float(v_txt)
                            iv = int(round(fv))
                            if abs(fv - iv) > 1e-6:
                                val_ok = fv < 10.0
                            else:
                                val_ok = (iv < 10) or (iv in _E24_BARE_RES_VALS)
                        else:
                            val_ok = True
                    elif hint is None and re.fullmatch(r"\d{2,3}", s_pred) and int(s_pred) in _E24_BARE_RES_VALS:
                        val_ok = True
                        req_v = max(val_min_sc, 0.94)
                elif el.comp_type in ("cap", "polcap", "varcap"):
                    val_ok = hint in ("cap", "polcap", "varcap")
                elif el.comp_type == "ind":
                    val_ok = hint == "ind"
                elif el.comp_type == "zener":
                    val_ok = hint == "zener"
                if val_ok and sc >= req_v:
                    prev = best_active_val.get(el.id)
                    if prev is None or sc > prev[0]:
                        best_active_val[el.id] = (sc, gbox, fdir, info, s_pred)

            elif needs_pn and role == "part_number":
                if sc >= ref_min_sc and _hints_same_family(hint, el.comp_type):
                    prev = best_active_pn.get(el.id)
                    if prev is None or sc > prev[0]:
                        best_active_pn[el.id] = (sc, gbox, fdir, info, s_pred)

        # Emit unique rescued RefDes tokens (highest score first, sheet-wide unique for unseeded scan)
        for _, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in sorted(
            best_active_ref.items(), key=lambda kv: kv[1][0], reverse=True
        ):
            ref_txt = str(info["text"]).upper()
            fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
            if ref_txt in existing_ref_locs:
                continue
            existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
            nt = AnnotatedTextToken(
                text=info["text"],
                raw_text=raw_pred,
                cx=fcx,
                cy=fcy,
                bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                score=sc,
                role="refdes",
                comp_hint=info.get("comp_hint"),
                direction=fdir,
                angle_deg=270.0 if fdir == "V_DOWN" else (90.0 if fdir == "V" else 0.0),
            )
            _set_token_extra(nt, {"source": "active_component_rescan"})
            nt.category = classify_token_category(nt)
            added_tokens.append(nt)
            rescued_boxes.append((fx0, fy0, fx1, fy1))

        # Emit rescued Value & PartNumber tokens (spatially deduped against newly rescued boxes)
        for role_name, best_map in (("value", best_active_val), ("part_number", best_active_pn)):
            for _, (sc, (fx0, fy0, fx1, fy1), fdir, info, raw_pred) in sorted(
                best_map.items(), key=lambda kv: kv[1][0], reverse=True
            ):
                if any(_box_overlap_frac((fx0, fy0, fx1, fy1), rb) >= 0.55 for rb in rescued_boxes):
                    continue
                fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                nt = AnnotatedTextToken(
                    text=info["text"],
                    raw_text=raw_pred,
                    cx=fcx,
                    cy=fcy,
                    bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                    score=sc,
                    role=role_name,
                    comp_hint=info.get("comp_hint"),
                    parsed_value=info.get("parsed_value") if role_name == "value" else None,
                    direction=fdir,
                    angle_deg=270.0 if fdir == "V_DOWN" else (90.0 if fdir == "V" else 0.0),
                )
                _set_token_extra(nt, {"source": "active_component_rescan"})
                nt.category = classify_token_category(nt)
                added_tokens.append(nt)
                rescued_boxes.append((fx0, fy0, fx1, fy1))

        # -------------------------------------------------------------------
        # Pass 3: Active IC / Op-amp interior Part-Number re-scan
        # Recovers large-font or stipple-shaded interior IC part numbers
        # (e.g. 'μPC1161', 'HA11211', 'STK-463', 'RC4558P-L') when primary
        # tiled detection fragments giant text inside an IC/op-amp body.
        # -------------------------------------------------------------------
        ic_pn_jobs: List[Tuple[DetectedElement, Tuple[int, int, int, int], np.ndarray]] = []
        has_color_bg = (
            color_bgr is not None
            and color_bgr.ndim == 3
            and color_bgr.shape[:2] == (h_g, w_g)
        )
        for el in elements:
            if el.comp_type not in ("ic", "opamp", "opamp2"):
                continue
            ex, ey, ew, eh = el.bbox
            if min(ew, eh) < 90 or max(ew, eh) > 3200:
                continue
            if excl_rects and _point_in_any_rect(el.cx, el.cy, excl_rects):
                continue
            near_ic_r = max(90.0, 0.35 * max(ew, eh))
            if _has_near_role(el, pn_tokens, near_ic_r):
                continue
            ix0 = max(0, ex + int(round(0.08 * ew)))
            iy0 = max(0, ey + int(round(0.10 * eh)))
            ix1 = min(w_g, ex + ew - int(round(0.08 * ew)))
            iy1 = min(h_g, ey + eh - int(round(0.10 * eh)))
            rw, rh = ix1 - ix0, iy1 - iy0
            if rw < 60 or rh < 40:
                continue
            roi_g = src_gray[iy0:iy1, ix0:ix1]
            if has_color_bg:
                roi_c = color_bgr[iy0:iy1, ix0:ix1]
                rb = roi_c[:, :, 0].astype(np.int16)
                rr = roi_c[:, :, 2].astype(np.int16)
                ink_ic = ((roi_g < 158) & ((rr - rb) < 35)).astype(np.uint8) * 255
                clean_ic_g = roi_g.copy()
                clean_ic_g[(rr - rb) >= 28] = 255
            else:
                bg_p = int(np.percentile(roi_g, 75))
                thr_ic = min(162, max(85, bg_p - 26))
                ink_ic = (roi_g < thr_ic).astype(np.uint8) * 255
                clean_ic_g = roi_g
            wk_ic = max(32, min(min(rw, rh) - 2, int(round(0.24 * min(ew, eh)))))
            if wk_ic >= 24:
                hw_ic = cv2.morphologyEx(ink_ic, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (wk_ic, 1)))
                vw_ic = cv2.morphologyEx(ink_ic, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, wk_ic)))
                ink_ic = cv2.bitwise_and(ink_ic, cv2.bitwise_not(cv2.bitwise_or(hw_ic, vw_ic)))
            n_ic, _, st_ic, _ = cv2.connectedComponentsWithStats(ink_ic, connectivity=8)
            if n_ic <= 2:
                continue
            min_gh = max(12, int(round(0.03 * eh)))
            max_gh = int(round(0.45 * eh))
            max_gw = int(round(0.35 * ew))
            ic_glyphs: List[Tuple[int, int, int, int, int, int]] = []
            for cid in range(1, n_ic):
                gx = int(st_ic[cid, cv2.CC_STAT_LEFT])
                gy = int(st_ic[cid, cv2.CC_STAT_TOP])
                gcw = int(st_ic[cid, cv2.CC_STAT_WIDTH])
                gch = int(st_ic[cid, cv2.CC_STAT_HEIGHT])
                ga = int(st_ic[cid, cv2.CC_STAT_AREA])
                if ga < 20 or gch < min_gh or gch > max_gh or gcw > max_gw:
                    continue
                ic_glyphs.append((gx, gy, gx + gcw, gy + gch, gcw, gch))
            if len(ic_glyphs) < 3:
                continue
            ic_glyphs.sort(key=lambda g: (g[0], g[1]))
            g_used: Set[int] = set()
            ic_words: List[Tuple[int, int, int, int, int]] = []
            for gi, g in enumerate(ic_glyphs):
                if gi in g_used:
                    continue
                g_used.add(gi)
                wx0, wy0, wx1, wy1 = g[0], g[1], g[2], g[3]
                mh = g[5]
                cnt_g = 1
                changed = True
                while changed and cnt_g < 16:
                    changed = False
                    for gj, g2 in enumerate(ic_glyphs):
                        if gj in g_used:
                            continue
                        dx = g2[0] - wx1
                        ov_y = max(0, min(wy1, g2[3]) - max(wy0, g2[1]))
                        if (
                            -8 <= dx <= max(10, int(round(0.42 * max(mh, g2[5]))))
                            and ov_y >= int(round(0.45 * min(wy1 - wy0, g2[5])))
                            and 0.45 * mh <= g2[5] <= 2.1 * mh
                        ):
                            g_used.add(gj)
                            wx0 = min(wx0, g2[0])
                            wy0 = min(wy0, g2[1])
                            wx1 = max(wx1, g2[2])
                            wy1 = max(wy1, g2[3])
                            mh = max(mh, g2[5])
                            cnt_g += 1
                            changed = True
                if cnt_g >= 2:
                    ic_words.append((wx0, wy0, wx1, wy1, cnt_g))
            if not ic_words:
                continue
            # Build candidate boxes: single words (>=3 glyphs) + adjacent same-baseline 2-word pairs
            ic_cands: List[Tuple[int, int, int, int]] = []
            for wx0, wy0, wx1, wy1, cnt_g in ic_words:
                if cnt_g >= 3:
                    ic_cands.append((wx0, wy0, wx1, wy1))
            ic_words.sort(key=lambda r: (r[0], r[1]))
            for wi in range(len(ic_words)):
                ax0, ay0, ax1, ay1, ac = ic_words[wi]
                ah = ay1 - ay0
                for wj in range(wi + 1, len(ic_words)):
                    bx0, by0, bx1, by1, bc = ic_words[wj]
                    if ac + bc < 4:
                        continue
                    bh_w = by1 - by0
                    gap_w = bx0 - ax1
                    if gap_w < -6 or gap_w > max(14, int(round(0.75 * max(ah, bh_w)))):
                        continue
                    ov_y = max(0, min(ay1, by1) - max(ay0, by0))
                    if ov_y < int(round(0.45 * min(ah, bh_w))):
                        continue
                    if bh_w < 0.52 * ah or bh_w > 1.90 * ah:
                        continue
                    ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
                    if (ux1 - ux0) <= int(round(0.88 * rw)):
                        ic_cands.append((ux0, uy0, ux1, uy1))
                        break
            for cx0_l, cy0_l, cx1_l, cy1_l in ic_cands[:12]:
                pad_c = max(4, int(round(0.10 * (cy1_l - cy0_l))))
                px0 = max(0, cx0_l - pad_c)
                py0 = max(0, cy0_l - pad_c)
                px1 = min(rw, cx1_l + pad_c)
                py1 = min(rh, cy1_l + pad_c)
                crop_ic = clean_ic_g[py0:py1, px0:px1]
                if crop_ic.size > 0:
                    ic_pn_jobs.append((el, (ix0 + px0, iy0 + py0, ix0 + px1, iy0 + py1), crop_ic))
            if len(ic_pn_jobs) >= 60:
                break

        rescued_ic_pn_boxes: List[Tuple[Tuple[int, int, int, int], str]] = []
        if ic_pn_jobs:
            try:
                ic_preds = recognize_general_ocr_crops([j[2] for j in ic_pn_jobs], strip_borders=True)
            except Exception:
                ic_preds = []
            best_ic_pn: Dict[str, Tuple[float, Tuple[int, int, int, int], Dict[str, Any], str]] = {}
            for (el, gbox, _), (pred_txt, pred_sc) in zip(ic_pn_jobs, ic_preds):
                sc = float(pred_sc)
                s_pred = (pred_txt or "").strip()
                if not s_pred or sc < 0.85:
                    continue
                info = classify_text_token(s_pred)
                if info.get("role") != "part_number":
                    continue
                hint = info.get("comp_hint")
                if not _hints_same_family(hint, el.comp_type):
                    continue
                prev = best_ic_pn.get(el.id)
                if prev is None or sc > prev[0] or (abs(sc - prev[0]) < 0.03 and len(str(info["text"])) > len(str(prev[2]["text"]))):
                    best_ic_pn[el.id] = (sc, gbox, info, s_pred)
            for _, (sc, (fx0, fy0, fx1, fy1), info, raw_pred) in sorted(
                best_ic_pn.items(), key=lambda kv: kv[1][0], reverse=True
            ):
                fcx, fcy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                nt = AnnotatedTextToken(
                    text=info["text"],
                    raw_text=raw_pred,
                    cx=fcx,
                    cy=fcy,
                    bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
                    score=sc,
                    role="part_number",
                    comp_hint=info.get("comp_hint"),
                    direction="H",
                    angle_deg=0.0,
                )
                _set_token_extra(nt, {"source": "active_ic_interior_rescan"})
                nt.category = classify_token_category(nt)
                added_tokens.append(nt)
                rescued_boxes.append((fx0, fy0, fx1, fy1))
                rescued_ic_pn_boxes.append(((fx0, fy0, fx1, fy1), str(info["text"]).upper()))

    if not added_tokens:
        return tokens

    # Drop weak (< 0.45) clipped non-RefDes fragments buried inside newly rescued boxes (e.g. '5n' inside 'R57'),
    # plus clipped substring fragments buried inside newly rescued IC part numbers (e.g. 'C116' inside 'UPC1161').
    cleaned: List[AnnotatedTextToken] = []
    for t in tokens:
        tb = (t.bbox[0], t.bbox[1], t.bbox[0] + t.bbox[2], t.bbox[1] + t.bbox[3])
        if t.score < 0.45 and t.role != "refdes":
            if any(_box_overlap_frac(tb, rb) >= 0.50 for rb in rescued_boxes):
                continue
        if cfg.enable_component_active_rescan and rescued_ic_pn_boxes and t.role != "part_number":
            tn = (t.text or "").upper()
            if any(
                _box_overlap_frac(tb, pbox) >= 0.65 and (not tn or tn in ptxt or t.role == "other")
                for pbox, ptxt in rescued_ic_pn_boxes
            ):
                continue
        cleaned.append(t)
    cleaned.extend(added_tokens)
    return cleaned
