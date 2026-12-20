"""Step B: detect-first local OCR, OCR rescues and spatially partitioned annotation."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from ..schema import AnnotatedTextToken, DetectedElement
from .context import LargeSheetContext
from .detections import _filter_ocr_text_ghosts_spatial, _reconcile_polcap_diode_spatial

_log = logging.getLogger(__name__)
_OPTIONAL_STEP_FAILED = "large_sheet_pipeline.extract_large_schematic: optional step failed"

_Box = Tuple[int, int, int, int]
_GridKey = Tuple[int, int]


def annotate_with_ocr(ctx: LargeSheetContext) -> None:
    """Run tiled local OCR, rescue missing vertical labels / RefDes, then annotate elements."""
    if not (ctx.opts.enable_ocr and ctx.elements):
        return
    from ...vision_model.fusion import _reconcile_borderline_classes_with_ocr
    from ..ocr_annotator import annotate_large_sheet_elements, extract_local_ocr_for_elements

    tile_plan = ctx.tile_plan
    ctx.ocr_tokens = extract_local_ocr_for_elements(
        ctx.gray,
        None,
        ctx.elements,
        exclude_rects=ctx.non_circuit_blocks,
        tile_windows=tile_plan.windows,
        target_tile_px=max(800, min(1152, int(tile_plan.tile_size))),
        max_workers=ctx.max_workers,
        bgr=ctx.bgr_work,
    )
    ctx.elements, _ = _filter_ocr_text_ghosts_spatial(ctx.elements, ctx.ocr_tokens)

    try:
        _rescue_vertical_two_terminal_labels(ctx)
    except Exception:
        _log.warning(_OPTIONAL_STEP_FAILED, exc_info=True)
    try:
        _rescue_missing_refdes(ctx)
    except Exception:
        _log.warning(_OPTIONAL_STEP_FAILED, exc_info=True)

    _reconcile_polcap_diode_spatial(ctx.elements, ctx.ocr_tokens)
    ctx.elements, ctx.ocr_tokens, ctx.net_flags = annotate_large_sheet_elements(ctx.elements, ctx.ocr_tokens)
    _reconcile_borderline_classes_with_ocr(ctx.elements)


# ---------------------------------------------------------------------------
# Vertical flanking-strip OCR rescue for vertical 2-terminal components
# ---------------------------------------------------------------------------

def _nearby_from_grid(grid: Dict[_GridKey, List[Any]], gx: int, gy: int) -> List[Any]:
    return [
        t
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        for t in grid.get((gx + dx, gy + dy), ())
    ]


def _has_nearby_refdes_and_value(el: DetectedElement, near_toks: Sequence[AnnotatedTextToken]) -> bool:
    ex, ey, ew, eh = el.bbox
    rad = max(72.0, 1.4 * max(ew, eh))
    has_r = False
    has_v = False
    for tk in near_toks:
        if tk.score < 0.42:
            continue
        tx, ty, tw, th = tk.bbox
        d = math.hypot(max(0.0, ex - (tx + tw), tx - (ex + ew)), max(0.0, ey - (ty + th), ty - (ey + eh)))
        if d <= rad:
            if tk.role == "refdes":
                has_r = True
            elif tk.role in ("value", "part_number"):
                has_v = True
    return has_r and has_v


def _column_already_covered(box: _Box, near_toks: Sequence[AnnotatedTextToken]) -> bool:
    gx0, gy0, gx1, gy1 = box
    ba = float(max(1, (gx1 - gx0) * (gy1 - gy0)))
    return any(
        tk.role != "other"
        and tk.score >= 0.68
        and (max(0, min(gx1, tk.bbox[0] + tk.bbox[2]) - max(gx0, tk.bbox[0]))
             * max(0, min(gy1, tk.bbox[1] + tk.bbox[3]) - max(gy0, tk.bbox[1])))
        / max(1.0, min(ba, float(max(1, tk.bbox[2] * tk.bbox[3]))))
        >= 0.72
        for tk in near_toks
    )


def _collect_vertical_label_crops(
    ctx: LargeSheetContext,
    el: DetectedElement,
    near_toks: Sequence[AnnotatedTextToken],
    el_grid: Dict[_GridKey, List[_Box]],
    tcell: int,
    cand_boxes: List[_Box],
    cand_crops: List[np.ndarray],
) -> None:
    """Find uncovered vertical text columns in the strips flanking `el`; append rotated crops."""
    from ..vertical_ocr import _extract_vertical_text_columns, clean_image_for_vertical_ocr

    gray, bgr_work = ctx.gray, ctx.bgr_work
    ex, ey, ew, eh = el.bbox
    gx, gy = int(el.cx // tcell), int(el.cy // tcell)
    sw = max(56, min(104, int(round(1.55 * max(ew, eh)))))
    py = max(36, min(80, int(round(0.65 * max(ew, eh)))))
    rx0, ry0 = max(0, ex - sw), max(0, ey - py)
    rx1, ry1 = min(ctx.orig_w, ex + ew + sw), min(ctx.orig_h, ey + eh + py)
    if rx1 - rx0 < 24 or ry1 - ry0 < 24:
        return
    roi_bgr = (
        bgr_work[ry0:ry1, rx0:rx1]
        if bgr_work is not None
        else cv2.cvtColor(gray[ry0:ry1, rx0:rx1], cv2.COLOR_GRAY2BGR)
    )
    near_boxes = [
        (bx - rx0, by - ry0, bw, bh)
        for dy in (-1, 0, 1)
        for dx in (-1, 0, 1)
        for (bx, by, bw, bh) in el_grid.get((gx + dx, gy + dy), ())
        if (bx + bw) >= rx0 and bx <= rx1 and (by + bh) >= ry0 and by <= ry1
    ]
    clean_roi = clean_image_for_vertical_ocr(
        roi_bgr,
        None,
        bgr=roi_bgr if bgr_work is not None else None,
        component_bboxes=near_boxes,
        min_wire_len=48,
    )
    lx0, lx1 = ex - rx0, (ex + ew) - rx0
    for sx0, sx1 in ((0, max(0, lx0 + 2)), (max(0, lx1 - 2), rx1 - rx0)):
        if sx1 - sx0 < 14:
            continue
        for cx0, cy0, cx1, cy1 in _extract_vertical_text_columns(clean_roi[:, sx0:sx1]):
            box = (rx0 + sx0 + cx0, ry0 + cy0, rx0 + sx0 + cx1, ry0 + cy1)
            if not _column_already_covered(box, near_toks):
                cand_boxes.append(box)
                cand_crops.append(
                    cv2.rotate(
                        clean_roi[cy0:cy1, sx0 + cx0 : sx0 + cx1],
                        cv2.ROTATE_90_CLOCKWISE,
                    )
                )


def _recognize_vertical_label_crops(
    ctx: LargeSheetContext, ocr_eng: Any, cand_boxes: Sequence[_Box], cand_crops: List[np.ndarray]
) -> None:
    from ..ocr_annotator import _extract_tokens_from_raw_box, classify_text_token, classify_token_category
    from ..vertical_ocr import recognize_vertical_crops_dual_orientation

    recs = recognize_vertical_crops_dual_orientation(
        ocr_eng, cand_crops, classify_text_token, return_orientations=True
    )
    for (gx0, gy0, gx1, gy1), rec_item in zip(cand_boxes, recs):
        txt, sc = rec_item[0], rec_item[1]
        vdir = str(rec_item[2]) if len(rec_item) >= 3 else "V"
        if sc < 0.36 or not txt.strip():
            continue
        for st in _extract_tokens_from_raw_box(txt, gx0, gy0, gx1, gy1, sc):
            if st.role in ("refdes", "value", "part_number", "multi_refdes"):
                st.direction = vdir
                st.angle_deg = 270.0 if vdir == "V_DOWN" else 90.0
                st.category = classify_token_category(st)
                ctx.ocr_tokens.append(st)


def _rescue_vertical_two_terminal_labels(ctx: LargeSheetContext) -> None:
    """Batched vertical OCR of flanking strips for vertical 2-terminal parts lacking RefDes/Value."""
    from ..ocr_annotator import _get_ocr_engine
    from ..vertical_ocr import _is_vertical_two_terminal

    ocr_eng = _get_ocr_engine()
    if ocr_eng is None or not hasattr(ocr_eng, "text_recognizer") or not ctx.ocr_tokens:
        return
    tcell = 160
    tok_grid: Dict[_GridKey, List[AnnotatedTextToken]] = defaultdict(list)
    for tk in ctx.ocr_tokens:
        tok_grid[(int(tk.cx // tcell), int(tk.cy // tcell))].append(tk)
    el_grid: Dict[_GridKey, List[_Box]] = defaultdict(list)
    for e in ctx.elements:
        if e.comp_type != "gnd":
            el_grid[(int(e.cx // tcell), int(e.cy // tcell))].append(e.bbox)

    cand_boxes: List[_Box] = []
    cand_crops: List[np.ndarray] = []
    for el in ctx.elements:
        if not _is_vertical_two_terminal(el):
            continue
        near_toks = _nearby_from_grid(tok_grid, int(el.cx // tcell), int(el.cy // tcell))
        if _has_nearby_refdes_and_value(el, near_toks):
            continue
        _collect_vertical_label_crops(ctx, el, near_toks, el_grid, tcell, cand_boxes, cand_crops)

    if cand_crops:
        _recognize_vertical_label_crops(ctx, ocr_eng, cand_boxes, cand_crops)


def _rescue_missing_refdes(ctx: LargeSheetContext) -> None:
    """Subscript & constrained-CTC RefDes rescue for components still lacking a RefDes."""
    from ..ocr_annotator import _get_ocr_engine
    from ..subscript_refdes import rescue_missing_component_refdes

    ref_eng = _get_ocr_engine()
    if ref_eng is not None and hasattr(ref_eng, "text_recognizer"):
        rescued_refs = rescue_missing_component_refdes(
            ctx.gray,
            None,
            ctx.elements,
            ctx.ocr_tokens,
            bgr=ctx.bgr_work,
            eng=ref_eng,
            exclude_rects=ctx.non_circuit_blocks,
        )
        if rescued_refs:
            ctx.ocr_tokens.extend(rescued_refs)
