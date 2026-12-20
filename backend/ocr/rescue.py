"""Large-sheet rescue of unlabeled components' side RefDes text."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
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


_Box = Tuple[int, int, int, int]
_BestPred = Tuple[float, _Box, str, Dict[str, Any], str]

# Allowed RefDes prefixes per component type for rescued side labels.
_SIDE_PROBE_PREFIXES: Dict[str, Tuple[str, ...]] = {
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
_SIDE_VALUE_ELIGIBLE_TYPES: Set[str] = {"res", "varres", "cap", "polcap", "varcap", "ind", "zener"}
_SIDE_PN_ELIGIBLE_TYPES: Set[str] = {
    "npn", "pnp", "njf", "pjf", "nmos", "pmos", "diode", "zener", "opamp", "opamp2", "ic",
}
_SIDE_IC_TYPES = ("ic", "opamp", "opamp2")
_SIDE_REFDES_PREFIX_RE = r"^([A-Z]+)\d+[A-Z]?$"


@dataclass
class _SideRescueContext:
    """Inputs, token partitions and accumulated rescue output shared by the rescue passes."""

    src_gray: np.ndarray
    elements: Sequence[DetectedElement]
    excl_rects: Optional[Sequence[Tuple[int, int, int, int]]]
    cfg: OCRRecallConfig
    color_bgr: Optional[np.ndarray]
    recognize_crops: Any
    recognize_dual: Any
    recover_decimal_dot: Any
    h_g: int
    w_g: int
    ref_tokens: List[AnnotatedTextToken]
    val_tokens: List[AnnotatedTextToken]
    pn_tokens: List[AnnotatedTextToken]
    strong_tokens: List[AnnotatedTextToken]
    weak_seed_tokens: List[AnnotatedTextToken]
    existing_ref_locs: Dict[str, List[Tuple[float, float]]]
    added_tokens: List[AnnotatedTextToken] = field(default_factory=list)
    rescued_boxes: List[_Box] = field(default_factory=list)
    rescued_ref_els: Set[str] = field(default_factory=set)
    rescued_ic_pn_boxes: List[Tuple[_Box, str]] = field(default_factory=list)


def _side_xyxy(bbox: Sequence[int]) -> _Box:
    """`(x, y, w, h)` -> `(x0, y0, x1, y1)`."""
    return (bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3])


def _side_box_overlap_frac(a: _Box, b: _Box) -> float:
    """Intersection over the smaller of two `(x0, y0, x1, y1)` boxes."""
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


def _side_has_near_role(
    el: DetectedElement,
    role_toks: Sequence[AnnotatedTextToken],
    near_r: float,
    elements: Sequence[DetectedElement],
) -> bool:
    """True if a compatible token lies within `near_r` of `el` and is not clearly owned by another element."""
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


def _load_side_rescue_ocr() -> Optional[Tuple[Any, Any, Any]]:
    """`(recognize_general_ocr_crops, recognize_general_dual_orientation, recover_missing_decimal_dot)` or None."""
    try:
        from ..vector_decomp.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_dual_orientation,
            recognize_general_ocr_crops,
        )
        from ..vector_decomp.vertical_ocr import recover_missing_decimal_dot

        if not is_electronics_ocr_available():
            return None
    except Exception:
        return None
    return recognize_general_ocr_crops, recognize_general_dual_orientation, recover_missing_decimal_dot


def _build_side_rescue_context(
    src_gray: np.ndarray,
    elements: Sequence[DetectedElement],
    tokens: List[AnnotatedTextToken],
    excl_rects: Optional[Sequence[Tuple[int, int, int, int]]],
    cfg: OCRRecallConfig,
    color_bgr: Optional[np.ndarray],
    ocr_fns: Tuple[Any, Any, Any],
) -> _SideRescueContext:
    """Partition `tokens` by role/strength and pre-index existing RefDes locations."""
    h_g, w_g = src_gray.shape[:2]
    ref_tokens = [t for t in tokens if t.role == "refdes"]
    existing_ref_locs: Dict[str, List[Tuple[float, float]]] = {}
    for rt in ref_tokens:
        existing_ref_locs.setdefault((rt.text or "").upper(), []).append((rt.cx, rt.cy))
    return _SideRescueContext(
        src_gray=src_gray,
        elements=elements,
        excl_rects=excl_rects,
        cfg=cfg,
        color_bgr=color_bgr,
        recognize_crops=ocr_fns[0],
        recognize_dual=ocr_fns[1],
        recover_decimal_dot=ocr_fns[2],
        h_g=h_g,
        w_g=w_g,
        ref_tokens=ref_tokens,
        val_tokens=[t for t in tokens if t.role == "value"],
        pn_tokens=[t for t in tokens if t.role == "part_number"],
        strong_tokens=[
            t for t in tokens
            if t.score >= 0.60 and t.role in ("refdes", "value", "part_number", "net", "multi_refdes")
        ],
        weak_seed_tokens=[
            t for t in tokens
            if t.role != "refdes"
            and (
                t.score < 0.60
                or t.role == "other"
                or (t.role == "value" and t.score < 0.65 and len((t.raw_text or t.text or "").strip()) <= 3)
            )
        ],
        existing_ref_locs=existing_ref_locs,
    )


def _ref_seen_within(ctx: _SideRescueContext, ref_txt: str, fcx: float, fcy: float, radius: float) -> bool:
    """True if `ref_txt` already exists within `radius` px of `(fcx, fcy)`."""
    return any(math.hypot(rx - fcx, ry - fcy) <= radius for rx, ry in ctx.existing_ref_locs.get(ref_txt, []))


def _emit_rescued_token(
    ctx: _SideRescueContext,
    *,
    box: _Box,
    info: Dict[str, Any],
    raw_pred: str,
    score: float,
    role: str,
    direction: str,
    angle_deg: float,
    source: str,
    parsed_value: Any = None,
) -> AnnotatedTextToken:
    """Create a rescued token, append it to `added_tokens` and record its box in `rescued_boxes`."""
    fx0, fy0, fx1, fy1 = box
    nt = AnnotatedTextToken(
        text=info["text"],
        raw_text=raw_pred,
        cx=0.5 * (fx0 + fx1),
        cy=0.5 * (fy0 + fy1),
        bbox=(fx0, fy0, fx1 - fx0, fy1 - fy0),
        score=score,
        role=role,
        comp_hint=info.get("comp_hint"),
        parsed_value=parsed_value,
        direction=direction,
        angle_deg=angle_deg,
    )
    _set_token_extra(nt, {"source": source})
    nt.category = classify_token_category(nt)
    ctx.added_tokens.append(nt)
    ctx.rescued_boxes.append(box)
    return nt


# ---------------------------------------------------------------------------
# Pass 1: seeded RefDes flank expansion
# ---------------------------------------------------------------------------

def _seed_flank_boxes(el: DetectedElement) -> List[Tuple[_Box, bool]]:
    """Candidate label flanks `(box, try_rot90)` beside a component (left/right if vertical, left/top otherwise)."""
    ex, ey, ew, eh = el.bbox
    flanks: List[Tuple[_Box, bool]] = []
    if eh > ew * 1.15:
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
    return flanks


def _accept_seed_flank(
    ctx: _SideRescueContext, el: DetectedElement, flank: _Box
) -> Optional[Tuple[_Box, np.ndarray]]:
    """Clamp/trim a seed flank and apply ownership, overlap, weak-seed and ink-density gates."""
    fx0, fy0, fx1, fy1 = flank
    fx0 = max(0, fx0)
    fy0 = max(0, fy0)
    fx1 = min(ctx.w_g, fx1)
    fy1 = min(ctx.h_g, fy1)
    if fx1 - fx0 < 18 or fy1 - fy0 < 18:
        return None

    # Trim flank edges away from any strong existing token that only grazes the border
    for st in ctx.strong_tokens:
        sx0, sy0, sw, sh = st.bbox
        sx1, sy1 = sx0 + sw, sy0 + sh
        if sx1 <= fx0 or sx0 >= fx1 or sy1 <= fy0 or sy0 >= fy1:
            continue
        if sy1 > fy0 and sy1 < fy0 + (fy1 - fy0) * 0.45 and sy0 < fy0:
            fy0 = sy1
        elif sy0 < fy1 and sy0 > fy1 - (fy1 - fy0) * 0.45 and sy1 > fy1:
            fy1 = sy0
    if fx1 - fx0 < 18 or fy1 - fy0 < 18:
        return None

    fcx = 0.5 * (fx0 + fx1)
    fcy = 0.5 * (fy0 + fy1)
    if ctx.excl_rects and _point_in_any_rect(fcx, fcy, ctx.excl_rects):
        return None

    fbox = (fx0, fy0, fx1, fy1)
    d_self = math.hypot(el.cx - fcx, el.cy - fcy)
    if any(
        other is not el
        and other.comp_type != "gnd"
        and (
            math.hypot(other.cx - fcx, other.cy - fcy) + 6.0 < d_self
            or _side_box_overlap_frac(fbox, _side_xyxy(other.bbox)) >= 0.35
        )
        for other in ctx.elements
    ):
        return None
    if any(_side_box_overlap_frac(fbox, _side_xyxy(st.bbox)) >= 0.45 for st in ctx.strong_tokens):
        return None
    if not any(_side_box_overlap_frac(fbox, _side_xyxy(wt.bbox)) >= 0.40 for wt in ctx.weak_seed_tokens):
        return None

    patch = ctx.src_gray[fy0:fy1, fx0:fx1]
    dark_frac = float(np.mean(patch < 150))
    if dark_frac < 0.015 or dark_frac > 0.55:
        return None
    return fbox, patch


def _collect_seed_probe_jobs(
    ctx: _SideRescueContext,
) -> List[Tuple[DetectedElement, _Box, str, np.ndarray]]:
    """OCR probe crops on weak-seeded flanks of components lacking a nearby RefDes."""
    probe_jobs: List[Tuple[DetectedElement, _Box, str, np.ndarray]] = []
    for el in ctx.elements:
        allowed_prefs = _SIDE_PROBE_PREFIXES.get(el.comp_type)
        if not allowed_prefs or el.comp_type in _SIDE_IC_TYPES:
            continue
        ex, ey, ew, eh = el.bbox
        if ew < 14 or eh < 14 or max(ew, eh) > 180:
            continue
        near_r = max(72.0, 1.35 * max(ew, eh))
        if _side_has_near_role(el, ctx.ref_tokens, near_r, ctx.elements):
            continue
        for flank, try_rot90 in _seed_flank_boxes(el):
            accepted = _accept_seed_flank(ctx, el, flank)
            if accepted is None:
                continue
            fbox, patch = accepted
            if try_rot90:
                probe_jobs.append((el, fbox, "V", cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)))
            probe_jobs.append((el, fbox, "H", patch))
    return probe_jobs


def _best_seed_probe_per_element(
    ctx: _SideRescueContext,
    probe_jobs: List[Tuple[DetectedElement, _Box, str, np.ndarray]],
    preds: Sequence[Tuple[Any, Any]],
) -> Dict[str, _BestPred]:
    """Highest-confidence (>= 0.90) family-prefixed, locally-unique RefDes read per element."""
    best_per_el: Dict[str, _BestPred] = {}
    for (el, fbox, fdir, _), (pred_txt, pred_sc) in zip(probe_jobs, preds):
        sc = float(pred_sc)
        if not pred_txt or sc < 0.90:
            continue
        info = classify_text_token(pred_txt)
        if info.get("role") != "refdes":
            continue
        ref_txt = str(info.get("text") or "").upper()
        m_pref = re.match(_SIDE_REFDES_PREFIX_RE, ref_txt)
        if not m_pref or m_pref.group(1) not in _SIDE_PROBE_PREFIXES.get(el.comp_type, ()):
            continue
        fcx = 0.5 * (fbox[0] + fbox[2])
        fcy = 0.5 * (fbox[1] + fbox[3])
        if _ref_seen_within(ctx, ref_txt, fcx, fcy, 900.0):
            continue
        prev = best_per_el.get(el.id)
        if prev is None or sc > prev[0]:
            best_per_el[el.id] = (sc, fbox, fdir, info, pred_txt)
    return best_per_el


def _emit_seed_probe_rescues(ctx: _SideRescueContext, best_per_el: Dict[str, _BestPred]) -> None:
    """Emit seeded RefDes rescues, highest score first, still locally unique."""
    ordered_rescues = sorted(best_per_el.items(), key=lambda x: x[1][0], reverse=True)
    for el_id, (sc, fbox, fdir, info, raw_pred) in ordered_rescues:
        ref_txt = str(info["text"]).upper()
        fcx = 0.5 * (fbox[0] + fbox[2])
        fcy = 0.5 * (fbox[1] + fbox[3])
        if _ref_seen_within(ctx, ref_txt, fcx, fcy, 900.0):
            continue
        ctx.existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
        _emit_rescued_token(
            ctx, box=fbox, info=info, raw_pred=raw_pred, score=sc, role="refdes",
            direction=fdir, angle_deg=90.0 if fdir == "V" else 0.0, source="eocr_side_probe",
        )
        ctx.rescued_ref_els.add(el_id)


def _run_seeded_refdes_probe_pass(ctx: _SideRescueContext) -> None:
    """Pass 1: expand weak/clipped seeds near unlabeled components into full RefDes reads."""
    probe_jobs = _collect_seed_probe_jobs(ctx) if ctx.weak_seed_tokens else []
    if not probe_jobs:
        return
    try:
        preds = ctx.recognize_crops([job[3] for job in probe_jobs], strip_borders=True)
    except Exception:
        preds = []
    _emit_seed_probe_rescues(ctx, _best_seed_probe_per_element(ctx, probe_jobs, preds))


# ---------------------------------------------------------------------------
# Pass 2: wire-erased ink-CC active flank re-scan (missing RefDes, Value, PN)
# ---------------------------------------------------------------------------

_ActiveJob = Tuple[DetectedElement, bool, bool, bool, _Box, np.ndarray]
_ActivePred = Tuple[DetectedElement, bool, bool, bool, _Box, str, float, str]


def _active_rescan_mask_rects(
    ctx: _SideRescueContext,
    nbox: _Box,
    all_strong_now: Sequence[AnnotatedTextToken],
) -> List[_Box]:
    """Neighborhood-local mask rects: component bodies (inset 1px) + strong existing tokens."""
    nx0, ny0, nx1, ny1 = nbox
    mask_rects: List[_Box] = []
    for other in ctx.elements:
        ox, oy, ow, oh = other.bbox
        if ox + ow <= nx0 or ox >= nx1 or oy + oh <= ny0 or oy >= ny1:
            continue
        if other.comp_type == "res" and other.vector_evidence.get("iec_rect"):
            continue
        if other.comp_type in _SIDE_IC_TYPES:
            continue
        mask_rects.append((ox - nx0 + 1, oy - ny0 + 1, ox + ow - nx0 - 1, oy + oh - ny0 - 1))
    for st in all_strong_now:
        sx, sy, sw, sh = st.bbox
        if sx + sw <= nx0 or sx >= nx1 or sy + sh <= ny0 or sy >= ny1:
            continue
        mask_rects.append((sx - nx0 + 1, sy - ny0 + 1, sx + sw - nx0 - 1, sy + sh - ny0 - 1))
    return mask_rects


def _accept_active_cluster(
    ctx: _SideRescueContext,
    el: DetectedElement,
    gbox: _Box,
    near_r: float,
    all_strong_now: Sequence[AnnotatedTextToken],
    seen_active_boxes: Sequence[_Box],
) -> bool:
    """Cluster must sit within `el`'s flank reach, not belong to a closer component, and be unclaimed."""
    gx0, gy0, gx1, gy1 = gbox
    ex, ey, ew, eh = el.bbox
    fcx, fcy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    if ctx.excl_rects and _point_in_any_rect(fcx, fcy, ctx.excl_rects):
        return False
    dx_e = max(0.0, ex - gx1, gx0 - (ex + ew))
    dy_e = max(0.0, ey - gy1, gy0 - (ey + eh))
    d_self = math.hypot(dx_e, dy_e)
    if d_self > near_r * 0.92:
        return False
    for other in ctx.elements:
        if other is el or other.comp_type == "gnd":
            continue
        ox, oy, ow, oh = other.bbox
        if _side_box_overlap_frac(gbox, (ox, oy, ox + ow, oy + oh)) >= 0.35:
            return False
        odx = max(0.0, ox - gx1, gx0 - (ox + ow))
        ody = max(0.0, oy - gy1, gy0 - (oy + oh))
        if math.hypot(odx, ody) + 8.0 < d_self:
            return False
    if any(_side_box_overlap_frac(gbox, _side_xyxy(st.bbox)) >= 0.45 for st in all_strong_now):
        return False
    if any(_side_box_overlap_frac(gbox, sb) >= 0.65 for sb in seen_active_boxes):
        return False
    return True


def _collect_active_rescan_jobs(
    ctx: _SideRescueContext, all_strong_now: Sequence[AnnotatedTextToken]
) -> Tuple[List[_ActiveJob], List[_ActiveJob]]:
    """Wire-erased H / V glyph-cluster crops around components still missing RefDes / Value / PN."""
    active_h_jobs: List[_ActiveJob] = []
    active_v_jobs: List[_ActiveJob] = []
    seen_active_boxes: List[_Box] = []

    for el in ctx.elements:
        allowed_prefs = _SIDE_PROBE_PREFIXES.get(el.comp_type)
        if not allowed_prefs:
            continue
        ex, ey, ew, eh = el.bbox
        if ew < 12 or eh < 12 or max(ew, eh) > 220:
            continue
        near_r = max(72.0, 1.35 * max(ew, eh))
        needs_ref = (el.id not in ctx.rescued_ref_els) and (
            not _side_has_near_role(el, ctx.ref_tokens, near_r, ctx.elements)
        )
        needs_val = (el.comp_type in _SIDE_VALUE_ELIGIBLE_TYPES) and (
            not _side_has_near_role(el, ctx.val_tokens, near_r, ctx.elements)
        )
        needs_pn = (el.comp_type in _SIDE_PN_ELIGIBLE_TYPES) and (
            not _side_has_near_role(el, ctx.pn_tokens, near_r, ctx.elements)
        )
        if not (needs_ref or needs_val or needs_pn):
            continue

        pad = max(56, min(115, int(round(1.45 * max(ew, eh)))))
        nx0 = max(0, ex - pad)
        ny0 = max(0, ey - pad)
        nx1 = min(ctx.w_g, ex + ew + pad)
        ny1 = min(ctx.h_g, ey + eh + pad)
        if (nx1 - nx0) < 28 or (ny1 - ny0) < 28:
            continue

        mask_rects = _active_rescan_mask_rects(ctx, (nx0, ny0, nx1, ny1), all_strong_now)
        local_gray = ctx.src_gray[ny0:ny1, nx0:nx1]
        h_cl, v_cl, local_clean_gray = _extract_flank_text_clusters_local(
            local_gray,
            mask_rects=mask_rects,
            min_wire_len=max(28, int(round(0.95 * max(ew, eh)))),
            max_clusters=6,
        )

        for orient, cl_list in (("H", h_cl), ("V", v_cl)):
            for lx0, ly0, lx1, ly1 in cl_list:
                gbox = (nx0 + lx0, ny0 + ly0, nx0 + lx1, ny0 + ly1)
                if not _accept_active_cluster(ctx, el, gbox, near_r, all_strong_now, seen_active_boxes):
                    continue
                crop_p = local_clean_gray[ly0:ly1, lx0:lx1]
                if crop_p.size == 0:
                    continue
                seen_active_boxes.append(gbox)
                job = (el, needs_ref, needs_val, needs_pn, gbox, crop_p)
                if orient == "H":
                    active_h_jobs.append(job)
                else:
                    active_v_jobs.append(job)
        if (len(active_h_jobs) + len(active_v_jobs)) >= 140:
            break
    return active_h_jobs, active_v_jobs


def _recognize_active_jobs(
    ctx: _SideRescueContext,
    active_h_jobs: List[_ActiveJob],
    active_v_jobs: List[_ActiveJob],
) -> List[_ActivePred]:
    """Batched H reads + dual-orientation V reads, each with pixel decimal-dot recovery."""
    active_preds: List[_ActivePred] = []
    if active_h_jobs:
        try:
            res_ah = ctx.recognize_crops([j[5] for j in active_h_jobs], strip_borders=True)
            for (el, nr, nv, npn, gbox, crop_p), (txt_r, sc_r) in zip(active_h_jobs, res_ah):
                txt_c = ctx.recover_decimal_dot(str(txt_r or ""), crop_p)
                active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), "H"))
        except Exception:
            _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)
    if active_v_jobs:
        try:
            v_rot = [cv2.rotate(j[5], cv2.ROTATE_90_CLOCKWISE) for j in active_v_jobs]
            res_av = ctx.recognize_dual(v_rot, strip_borders=True)
            for (el, nr, nv, npn, gbox, _), crop_90, (txt_r, sc_r, vdir) in zip(active_v_jobs, v_rot, res_av):
                crop_up = cv2.rotate(crop_90, cv2.ROTATE_180) if vdir == "V_DOWN" else crop_90
                txt_c = ctx.recover_decimal_dot(str(txt_r or ""), crop_up)
                active_preds.append((el, nr, nv, npn, gbox, txt_c, float(sc_r), vdir))
        except Exception:
            _log.warning("ocr_annotator._rescue_unlabeled_component_side_refdes: optional step failed", exc_info=True)
    return active_preds


def _active_value_acceptance(
    el: DetectedElement, info: Dict[str, Any], hint: Any, s_pred: str, val_min_sc: float
) -> Tuple[bool, float]:
    """`(val_ok, required_score)` for a rescued Value read, conditioned on the component class."""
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
    return val_ok, req_v


def _select_best_active_predictions(
    ctx: _SideRescueContext, active_preds: List[_ActivePred]
) -> Tuple[Dict[str, _BestPred], Dict[str, _BestPred], Dict[str, _BestPred]]:
    """Best RefDes / Value / PartNumber read per element under strict class + confidence gates."""
    best_active_ref: Dict[str, _BestPred] = {}
    best_active_val: Dict[str, _BestPred] = {}
    best_active_pn: Dict[str, _BestPred] = {}
    ref_min_sc = float(ctx.cfg.component_active_rescan_refdes_min_score)
    val_min_sc = float(ctx.cfg.component_active_rescan_value_min_score)

    for el, needs_ref, needs_val, needs_pn, gbox, pred_txt, sc, fdir in active_preds:
        s_pred = (pred_txt or "").strip()
        if not s_pred or not _has_ascii_alnum(s_pred) or _is_coil_loop_gibberish(s_pred):
            continue
        info = classify_text_token(s_pred)
        role = info.get("role", "other")
        hint = info.get("comp_hint")

        if needs_ref and role == "refdes":
            ref_txt = str(info.get("text") or "").upper()
            req_r = max(ref_min_sc, 0.90 if len(ref_txt) <= 2 else ref_min_sc)
            m_pref = re.match(_SIDE_REFDES_PREFIX_RE, ref_txt)
            # For unseeded CC active rescan, strictly require sheet-wide uniqueness
            if sc >= req_r and m_pref and m_pref.group(1) in _SIDE_PROBE_PREFIXES.get(el.comp_type, ()):
                if ref_txt not in ctx.existing_ref_locs:
                    prev = best_active_ref.get(el.id)
                    if prev is None or sc > prev[0]:
                        best_active_ref[el.id] = (sc, gbox, fdir, info, s_pred)

        elif needs_val and role == "value":
            val_ok, req_v = _active_value_acceptance(el, info, hint, s_pred, val_min_sc)
            if val_ok and sc >= req_v:
                prev = best_active_val.get(el.id)
                if prev is None or sc > prev[0]:
                    best_active_val[el.id] = (sc, gbox, fdir, info, s_pred)

        elif needs_pn and role == "part_number":
            if sc >= ref_min_sc and _hints_same_family(hint, el.comp_type):
                prev = best_active_pn.get(el.id)
                if prev is None or sc > prev[0]:
                    best_active_pn[el.id] = (sc, gbox, fdir, info, s_pred)
    return best_active_ref, best_active_val, best_active_pn


def _active_angle(fdir: str) -> float:
    return 270.0 if fdir == "V_DOWN" else (90.0 if fdir == "V" else 0.0)


def _emit_active_rescues(
    ctx: _SideRescueContext,
    best_active_ref: Dict[str, _BestPred],
    best_active_val: Dict[str, _BestPred],
    best_active_pn: Dict[str, _BestPred],
) -> None:
    """Emit sheet-unique RefDes rescues, then Value / PN rescues deduped against rescued boxes."""
    for _, (sc, fbox, fdir, info, raw_pred) in sorted(
        best_active_ref.items(), key=lambda kv: kv[1][0], reverse=True
    ):
        ref_txt = str(info["text"]).upper()
        fcx, fcy = 0.5 * (fbox[0] + fbox[2]), 0.5 * (fbox[1] + fbox[3])
        if ref_txt in ctx.existing_ref_locs:
            continue
        ctx.existing_ref_locs.setdefault(ref_txt, []).append((fcx, fcy))
        _emit_rescued_token(
            ctx, box=fbox, info=info, raw_pred=raw_pred, score=sc, role="refdes",
            direction=fdir, angle_deg=_active_angle(fdir), source="active_component_rescan",
        )

    for role_name, best_map in (("value", best_active_val), ("part_number", best_active_pn)):
        for _, (sc, fbox, fdir, info, raw_pred) in sorted(
            best_map.items(), key=lambda kv: kv[1][0], reverse=True
        ):
            if any(_side_box_overlap_frac(fbox, rb) >= 0.55 for rb in ctx.rescued_boxes):
                continue
            _emit_rescued_token(
                ctx, box=fbox, info=info, raw_pred=raw_pred, score=sc, role=role_name,
                direction=fdir, angle_deg=_active_angle(fdir), source="active_component_rescan",
                parsed_value=info.get("parsed_value") if role_name == "value" else None,
            )


def _run_active_flank_rescan_pass(ctx: _SideRescueContext) -> None:
    """Pass 2: wire-erased ink-CC re-scan of unclaimed component flanks."""
    all_strong_now = list(ctx.strong_tokens) + ctx.added_tokens
    active_h_jobs, active_v_jobs = _collect_active_rescan_jobs(ctx, all_strong_now)
    active_preds = _recognize_active_jobs(ctx, active_h_jobs, active_v_jobs)
    _emit_active_rescues(ctx, *_select_best_active_predictions(ctx, active_preds))


# ---------------------------------------------------------------------------
# Pass 3: active IC / op-amp interior Part-Number re-scan. Recovers large-font or stipple-shaded
# interior part numbers (e.g. 'μPC1161', 'HA11211', 'STK-463') that primary tiled detection fragments.
# ---------------------------------------------------------------------------

def _ic_interior_ink(
    ctx: _SideRescueContext,
    roi_g: np.ndarray,
    roi_box: _Box,
    has_color_bg: bool,
    el: DetectedElement,
) -> Tuple[np.ndarray, np.ndarray]:
    """`(ink, clean_gray)` for an IC interior ROI: red-ink suppressed (color) or adaptive threshold, wires removed."""
    ix0, iy0, ix1, iy1 = roi_box
    rw, rh = ix1 - ix0, iy1 - iy0
    ew, eh = el.bbox[2], el.bbox[3]
    if has_color_bg:
        roi_c = ctx.color_bgr[iy0:iy1, ix0:ix1]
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
    return ink_ic, clean_ic_g


def _ic_interior_glyphs(ink_ic: np.ndarray, ew: int, eh: int) -> List[Tuple[int, int, int, int, int, int]]:
    """Size-gated connected-component glyph boxes `(x0, y0, x1, y1, w, h)`; [] if too few components."""
    n_ic, _, st_ic, _ = cv2.connectedComponentsWithStats(ink_ic, connectivity=8)
    if n_ic <= 2:
        return []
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
    return ic_glyphs


def _group_ic_words(
    ic_glyphs: List[Tuple[int, int, int, int, int, int]]
) -> List[Tuple[int, int, int, int, int]]:
    """Greedy same-baseline glyph chaining into words `(x0, y0, x1, y1, n_glyphs)` (>= 2 glyphs)."""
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
    return ic_words


def _ic_candidate_boxes(ic_words: List[Tuple[int, int, int, int, int]], rw: int) -> List[_Box]:
    """Candidate boxes: single words (>= 3 glyphs) + adjacent same-baseline 2-word pairs."""
    ic_cands: List[_Box] = []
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
    return ic_cands


def _ic_interior_jobs_for_element(
    ctx: _SideRescueContext, el: DetectedElement, has_color_bg: bool
) -> List[Tuple[DetectedElement, _Box, np.ndarray]]:
    """Padded interior word crops for one IC / op-amp lacking a nearby part number."""
    ex, ey, ew, eh = el.bbox
    if min(ew, eh) < 90 or max(ew, eh) > 3200:
        return []
    if ctx.excl_rects and _point_in_any_rect(el.cx, el.cy, ctx.excl_rects):
        return []
    near_ic_r = max(90.0, 0.35 * max(ew, eh))
    if _side_has_near_role(el, ctx.pn_tokens, near_ic_r, ctx.elements):
        return []
    ix0 = max(0, ex + int(round(0.08 * ew)))
    iy0 = max(0, ey + int(round(0.10 * eh)))
    ix1 = min(ctx.w_g, ex + ew - int(round(0.08 * ew)))
    iy1 = min(ctx.h_g, ey + eh - int(round(0.10 * eh)))
    rw, rh = ix1 - ix0, iy1 - iy0
    if rw < 60 or rh < 40:
        return []
    roi_g = ctx.src_gray[iy0:iy1, ix0:ix1]
    ink_ic, clean_ic_g = _ic_interior_ink(ctx, roi_g, (ix0, iy0, ix1, iy1), has_color_bg, el)
    ic_glyphs = _ic_interior_glyphs(ink_ic, ew, eh)
    if len(ic_glyphs) < 3:
        return []
    ic_words = _group_ic_words(ic_glyphs)
    if not ic_words:
        return []
    jobs: List[Tuple[DetectedElement, _Box, np.ndarray]] = []
    for cx0_l, cy0_l, cx1_l, cy1_l in _ic_candidate_boxes(ic_words, rw)[:12]:
        pad_c = max(4, int(round(0.10 * (cy1_l - cy0_l))))
        px0 = max(0, cx0_l - pad_c)
        py0 = max(0, cy0_l - pad_c)
        px1 = min(rw, cx1_l + pad_c)
        py1 = min(rh, cy1_l + pad_c)
        crop_ic = clean_ic_g[py0:py1, px0:px1]
        if crop_ic.size > 0:
            jobs.append((el, (ix0 + px0, iy0 + py0, ix0 + px1, iy0 + py1), crop_ic))
    return jobs


def _emit_ic_interior_rescues(
    ctx: _SideRescueContext, ic_pn_jobs: List[Tuple[DetectedElement, _Box, np.ndarray]]
) -> None:
    """OCR IC interior crops and emit the best same-family part number per IC."""
    try:
        ic_preds = ctx.recognize_crops([j[2] for j in ic_pn_jobs], strip_borders=True)
    except Exception:
        ic_preds = []
    best_ic_pn: Dict[str, Tuple[float, _Box, Dict[str, Any], str]] = {}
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
    for _, (sc, fbox, info, raw_pred) in sorted(
        best_ic_pn.items(), key=lambda kv: kv[1][0], reverse=True
    ):
        _emit_rescued_token(
            ctx, box=fbox, info=info, raw_pred=raw_pred, score=sc, role="part_number",
            direction="H", angle_deg=0.0, source="active_ic_interior_rescan",
        )
        ctx.rescued_ic_pn_boxes.append((fbox, str(info["text"]).upper()))


def _run_ic_interior_pn_pass(ctx: _SideRescueContext) -> None:
    """Pass 3: re-scan IC / op-amp interiors for missing part numbers."""
    ic_pn_jobs: List[Tuple[DetectedElement, _Box, np.ndarray]] = []
    has_color_bg = (
        ctx.color_bgr is not None
        and ctx.color_bgr.ndim == 3
        and ctx.color_bgr.shape[:2] == (ctx.h_g, ctx.w_g)
    )
    for el in ctx.elements:
        if el.comp_type not in _SIDE_IC_TYPES:
            continue
        ic_pn_jobs.extend(_ic_interior_jobs_for_element(ctx, el, has_color_bg))
        if len(ic_pn_jobs) >= 60:
            break
    if ic_pn_jobs:
        _emit_ic_interior_rescues(ctx, ic_pn_jobs)


def _merge_rescued_tokens(
    ctx: _SideRescueContext, tokens: List[AnnotatedTextToken]
) -> List[AnnotatedTextToken]:
    """
    Drop weak (< 0.45) non-RefDes fragments buried inside rescued boxes (e.g. '5n' inside 'R57') and
    substring fragments inside rescued IC part numbers (e.g. 'C116' inside 'UPC1161'), then append rescues.
    """
    cleaned: List[AnnotatedTextToken] = []
    for t in tokens:
        tb = _side_xyxy(t.bbox)
        if t.score < 0.45 and t.role != "refdes":
            if any(_side_box_overlap_frac(tb, rb) >= 0.50 for rb in ctx.rescued_boxes):
                continue
        if ctx.cfg.enable_component_active_rescan and ctx.rescued_ic_pn_boxes and t.role != "part_number":
            tn = (t.text or "").upper()
            if any(
                _side_box_overlap_frac(tb, pbox) >= 0.65 and (not tn or tn in ptxt or t.role == "other")
                for pbox, ptxt in ctx.rescued_ic_pn_boxes
            ):
                continue
        cleaned.append(t)
    cleaned.extend(ctx.added_tokens)
    return cleaned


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

    Combines high-precision batched `electronics_ocr` passes with ZERO auto-numbering:
      1. **Seeded RefDes flank expansion**: expands weak/clipped boxes near
         unlabeled components (e.g. vertical `'5n'` -> `'R57'`, `'D5'`), requiring
         unconstrained `electronics_ocr` confidence >= 0.90 + exact family prefix.
      2. **Wire-erased ink-CC active flank re-scan** (when `cfg.enable_component_active_rescan`):
         for any component still missing a nearby compatible RefDes, nominal Value,
         or Part Number, extracts wire-erased residual ink glyph clusters from its
         unclaimed flanks and runs batched `electronics_ocr` (H + dual-orientation V
         + pixel decimal-dot recovery) gated by strict component-class conditioning
         and high confidence thresholds (`>= 0.86` RefDes/PN, `>= 0.88` Value).
      3. **IC / op-amp interior part-number re-scan** (same flag).
    """
    if src_gray is None or src_gray.size == 0 or not elements:
        return tokens
    ocr_fns = _load_side_rescue_ocr()
    if ocr_fns is None:
        return tokens
    cfg = get_ocr_recall_config(recall_config)
    ctx = _build_side_rescue_context(src_gray, elements, tokens, excl_rects, cfg, color_bgr, ocr_fns)

    _run_seeded_refdes_probe_pass(ctx)
    if cfg.enable_component_active_rescan:
        _run_active_flank_rescan_pass(ctx)
        _run_ic_interior_pn_pass(ctx)

    if not ctx.added_tokens:
        return tokens
    return _merge_rescued_tokens(ctx, tokens)
