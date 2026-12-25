"""Vertical schematic text OCR, dual-orientation scoring, and component-anchored rescue.

Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery; also
invoked as a Stage 7 fallback and shared image-conditioning helper for subscript rescue).
Addresses vintage analog schematic vertical-label failure modes: wire, highlight, and
component-body erasure; border-clipped resistor-tooth cleanup; domain-scored 0° vs 180°
dual-orientation CRNN decoding; pixel-level decimal-dot recovery; and component-anchored
flanking-strip extraction for vertical 2-terminal elements.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element
from backend.recognition.core.vector_graph import AnnotatedTextToken
from . import electronics_ocr as _electronics_ocr
from .classify import classify_text_token, electronics_domain_bonus
from .primitives import (
    _E24_DECIMAL_PAIRS,
    _RE_ELEC_TWO_DIGIT,
    _RE_GLUED_REF_TWO_DIGIT_SI,
    _RE_SPACE_DECIMAL_SI,
    _RE_TWO_DIGIT_SI,
    _has_pixel_decimal_between_pair,
    clean_vertical_text_crop,
    direction_to_angle,
    erase_long_wires,
    extract_cc_text_boxes,
    is_vertical_element,
    recognize_dual_orientation_batch,
    recover_missing_decimal_dot,
    strip_colored_highlights_for_ocr,
)
from .raw_box import _extract_tokens_from_raw_box

BBox = Tuple[int, int, int, int]

_TWO_TERMINAL_TYPES: Set[str] = {"res", "cap", "polcap", "ind", "diode", "zener"}


# ---------------------------------------------------------------------------
# 1. Clean Image Preparation (Red-Highlight, Long-Wire & Symbol Body Erasure)
# ---------------------------------------------------------------------------

def mask_component_bodies(
    img: np.ndarray,
    component_bboxes: Optional[Sequence[BBox]],
    *,
    inplace: bool = False,
) -> np.ndarray:
    """White-out detected component body interiors (inset 2 px) to isolate adjacent flanking text.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Image Cleaning).
    Inputs: `img` grayscale `(H, W)` or color `(H, W, 3)` image, optional `component_bboxes`
        `(x, y, w, h)` in image pixel coords (boxes `< 10` px skipped), and `inplace` flag.
    Outputs: Masked image `np.ndarray` (mutates `img` in place when `inplace=True`, else returns a copy).
    """
    out = img if inplace else img.copy()
    if not component_bboxes:
        return out
    h, w = out.shape[:2]
    fill: Any = (255, 255, 255) if out.ndim == 3 else 255
    for bx, by, bw, bh in component_bboxes:
        if bw < 10 or bh < 10:
            continue
        ix0 = max(0, int(bx) + 2)
        iy0 = max(0, int(by) + 2)
        ix1 = min(w, int(bx + bw) - 2)
        iy1 = min(h, int(by + bh) - 2)
        if ix1 > ix0 and iy1 > iy0:
            out[iy0:iy1, ix0:ix1] = fill
    return out


def clean_image_for_vertical_ocr(
    ocr_rgb: np.ndarray,
    binary: Optional[np.ndarray] = None,
    *,
    bgr: Optional[np.ndarray] = None,
    component_bboxes: Optional[Sequence[BBox]] = None,
    min_wire_len: int = 48,
) -> np.ndarray:
    """Build a white-background image stripped of highlights, long wires, and component interiors.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Image Cleaning).
    Inputs: `ocr_rgb` image `(H, W, 3)`, optional `binary` foreground mask `(H, W)`, optional original
        `bgr` for highlight removal, optional `component_bboxes` (`(x, y, w, h)`), and `min_wire_len` px.
    Outputs: Cleaned copy `np.ndarray` with colored ribbons, orthogonal wires (`>= wk`), and
        2 px-inset component interiors whitened to `(255, 255, 255)`.
    """
    out = strip_colored_highlights_for_ocr(ocr_rgb, bgr)
    if out is ocr_rgb:
        out = ocr_rgb.copy()
    h, w = out.shape[:2]

    # Build clean black-ink binary for wire morphology
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY) if out.ndim == 3 else out
    if binary is not None and binary.shape[:2] == (h, w) and bgr is None:
        ink = (binary > 0).astype(np.uint8) * 255
    else:
        ink = (gray < 175).astype(np.uint8) * 255

    wk = max(32, min(int(min_wire_len), max(32, min(h, w) // 4)))
    _, wire_mask = erase_long_wires(ink, h_len=wk)

    # Erase only long wire pixels (preserving crossing non-wire glyph strokes cleanly)
    out[wire_mask > 0] = (255, 255, 255)

    # Mask known component interiors (inset slightly so nearby flanking text stays untouched)
    return mask_component_bodies(out, component_bboxes, inplace=True)


# ---------------------------------------------------------------------------
# 2. Domain-Scored Dual-Orientation Vertical Recognition (0° vs 180°)
# ---------------------------------------------------------------------------

def recognize_vertical_crops_dual_orientation(
    raw_crops_bgr: Sequence[np.ndarray],
    classify_fn: Callable[[str], Dict[str, Any]],
    *,
    prefer_0deg_prior: float = 0.06,
    return_orientations: bool = False,
) -> List[Any]:
    """Recognize 90° CW vertical crops across 0° and 180° views with domain scoring and dot repair.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery; also Stage 7 fallback).
    Inputs: `raw_crops_bgr` sequence of 90° CW rotated crop arrays, `classify_fn` token classifier for
        domain bonuses, `prefer_0deg_prior` bias toward `"V"`, and `return_orientations` flag.
    Outputs: List of `(text, score)` or `(text, score, direction)` tuples after border cleanup,
        batched dual-orientation CRNN recognition, and pixel-verified decimal-dot recovery.
    """
    n = len(raw_crops_bgr)
    if n == 0:
        return []

    try:
        eocr_ok = _electronics_ocr.is_electronics_ocr_available()
    except Exception:
        eocr_ok = False
    if not eocr_ok:
        return [("", 0.0, "V") if return_orientations else ("", 0.0) for _ in range(n)]

    rec_fn = _electronics_ocr.recognize_general_ocr_crops
    tight_0_imgs: List[np.ndarray] = [
        clean_vertical_text_crop(crop, return_tight_unpadded=True)[1]
        for crop in raw_crops_bgr
    ]

    bonus_fn = lambda t: electronics_domain_bonus(t, classify_fn=classify_fn)

    # Single batched ONNX inference across BOTH 0° ("V") and 180° ("V_DOWN") views!
    pass1 = recognize_dual_orientation_batch(
        tight_0_imgs,
        rec_fn,
        bonus_fn=bonus_fn,
        prefer_0deg_prior=prefer_0deg_prior,
        flip_margin=0.02,
        protect_strong_0deg=True,
        return_bonuses=True,
        strip_borders=True,
    )
    out: List[Any] = []
    for i, (txt, sc, vdir, _bonus) in enumerate(pass1):
        tight_oriented = cv2.rotate(tight_0_imgs[i], cv2.ROTATE_180) if vdir == "V_DOWN" else tight_0_imgs[i]
        repaired_txt = recover_missing_decimal_dot(txt, tight_oriented)
        out.append((repaired_txt, sc, vdir) if return_orientations else (repaired_txt, sc))
    return out


# ---------------------------------------------------------------------------
# 6. Component-Anchored Flanking-Strip Vertical OCR Rescue
# ---------------------------------------------------------------------------

def _is_vertical_two_terminal(el: Element) -> bool:
    """Check whether `el` is a vertically oriented 2-terminal passive or diode component.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Target Filter).
    Inputs: `el` (`Element` with `comp_type`, `bbox`, and `rotation`).
    Outputs: `True` if `el.comp_type` is in `_TWO_TERMINAL_TYPES` and `is_vertical_element(el)` holds.
    """
    return el.comp_type in _TWO_TERMINAL_TYPES and is_vertical_element(el)


def _extract_vertical_text_columns(
    strip_bgr: np.ndarray,
) -> List[Tuple[int, int, int, int]]:
    """Segment a cleaned flanking strip into vertical connected-component text-column boxes.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Column Segmentation).
    Inputs: `strip_bgr` cleaned flanking strip image in strip-local pixel coordinates.
    Outputs: List of `(x0, y0, x1, y1)` vertical text-column boxes in strip-local coordinates
        with at least 2 glyphs and vertical aspect ratio `>= 1.10`.
    """
    return extract_cc_text_boxes(
        strip_bgr,
        axis="V",
        ink_thresh=170,
        min_strip_h=16,
        min_strip_w=10,
        min_glyph_area=4,
        min_glyph_span=3,
        max_glyph_w=48,
        max_glyph_h=48,
        min_total_glyphs=2,
        lane_pad=4,
        max_lane_span=46,
        max_word_gap=34,
        min_run_glyphs=2,
        box_pad=3,
        min_run_len=22,
        max_run_len=None,
        min_run_cross=10,
        max_run_cross=50,
        min_len_to_cross_ratio=1.10,
    )


def _needs_vertical_rescue(
    el: Element,
    existing_tokens: Sequence[AnnotatedTextToken],
) -> bool:
    """Return True when a vertical 2-terminal element lacks a nearby RefDes or Value/PartNumber.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Target Filter).
    Inputs: `el` (`Element` in image pixel coords) and `existing_tokens` (`AnnotatedTextToken` sequence).
    Outputs: `True` if `el` is vertical 2-terminal and missing either a `refdes` or `value`/`part_number`
        token (`score >= 0.42`) within `max(68.0, 1.35 * max(ew, eh))` px, else `False`.
    """
    if not _is_vertical_two_terminal(el):
        return False
    ex, ey, ew, eh = el.bbox
    rad = max(68.0, 1.35 * max(ew, eh))
    has_ref = False
    has_val_or_pn = False
    for tok in existing_tokens:
        if tok.score < 0.42:
            continue
        tx, ty, tw, th = tok.bbox
        dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
        dy = max(0.0, ey - (ty + th), ty - (ey + eh))
        if math.hypot(dx, dy) > rad:
            continue
        if tok.role == "refdes":
            has_ref = True
        elif tok.role in ("value", "part_number"):
            has_val_or_pn = True
        if has_ref and has_val_or_pn:
            return False
    return not (has_ref and has_val_or_pn)


def _flanking_strip_x_limits(
    el_bbox: BBox,
    all_comp_bboxes: Sequence[BBox],
    img_w: int,
    strip_w: int,
) -> Tuple[int, int]:
    """Clip left and right flanking-strip X bounds so strips stop at neighboring component bodies.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Strip Geometry).
    Inputs: `el_bbox` (`(x, y, w, h)`), `all_comp_bboxes` (all non-ground `(x, y, w, h)` boxes),
        image width `img_w`, and nominal `strip_w` in pixels.
    Outputs: `(left_lim, right_lim)` clipped X coordinates in `[0, img_w]`.
    """
    ex, ey, ew, eh = el_bbox
    left_lim = max(0, ex - strip_w)
    right_lim = min(img_w, ex + ew + strip_w)
    for ox, oy, ow, oh in all_comp_bboxes:
        if (ox, oy, ow, oh) == (ex, ey, ew, eh):
            continue
        if (oy + oh) <= ey or oy >= (ey + eh):
            continue
        if (ox + ow) <= ex + 2 and (ox + ow) > left_lim:
            left_lim = ox + ow
        if ox >= (ex + ew - 2) and ox < right_lim:
            right_lim = ox
    return left_lim, right_lim


def _column_swallows_component(
    gx0: int,
    gy0: int,
    gx1: int,
    gy1: int,
    all_comp_bboxes: Sequence[BBox],
) -> bool:
    """Check whether a candidate vertical text column covers >=55% of a small/medium component body.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Candidate Guard).
    Inputs: Candidate box `(gx0, gy0, gx1, gy1)` in image pixel coords and `all_comp_bboxes` (`(x, y, w, h)`).
    Outputs: `True` if any component body (`10 <= w, h`, `max(w, h) <= 120`) is `>= 55%` overlapped.
    """
    for ox, oy, ow, oh in all_comp_bboxes:
        if ow < 10 or oh < 10 or max(ow, oh) > 120:
            continue
        ix0, iy0 = max(gx0, ox), max(gy0, oy)
        ix1, iy1 = min(gx1, ox + ow), min(gy1, oy + oh)
        if ix1 > ix0 and iy1 > iy0:
            if float((ix1 - ix0) * (iy1 - iy0)) / float(max(1, ow * oh)) >= 0.55:
                return True
    return False


def _is_vertical_column_covered_or_upgrade(
    bx0: int,
    by0: int,
    bx1: int,
    by1: int,
    existing_tokens: Sequence[AnnotatedTextToken],
    cand_boxes_global: List[BBox],
    cand_crops_90: List[np.ndarray],
    clean_img: np.ndarray,
) -> bool:
    """Deduplicate a vertical column against existing tokens and prior candidates, upgrading stubs in place.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Deduplication).
    Inputs: Candidate box `(bx0, by0, bx1, by1)` in image coords, `existing_tokens`, mutable
        `cand_boxes_global`/`cand_crops_90`, and cleaned image `clean_img`.
    Outputs: `True` if already covered (`>= 72%` of existing high-score token or `IoU >= 0.55` /
        `>= 75%` of prior candidate) or upgraded in place when `> 1.25x` larger; `False` otherwise.
    """
    area_b = float(max(1, (bx1 - bx0) * (by1 - by0)))
    for tok in existing_tokens:
        if tok.role == "other" or tok.score < 0.68:
            continue
        tx, ty, tw, th = tok.bbox
        ix0, iy0 = max(bx0, tx), max(by0, ty)
        ix1, iy1 = min(bx1, tx + tw), min(by1, ty + th)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / min(area_b, float(max(1, tw * th))) >= 0.72:
                return True
    for idx_p, (px0, py0, px1, py1) in enumerate(cand_boxes_global):
        ix0, iy0 = max(bx0, px0), max(by0, py0)
        ix1, iy1 = min(bx1, px1), min(by1, py1)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            area_p = float(max(1, (px1 - px0) * (py1 - py0)))
            iou = inter / max(1.0, area_b + area_p - inter)
            if iou >= 0.55 or (inter / area_b >= 0.75):
                return True
            if inter / area_p >= 0.80 and area_b > area_p * 1.25:
                cand_boxes_global[idx_p] = (bx0, by0, bx1, by1)
                cand_crops_90[idx_p] = cv2.rotate(clean_img[by0:by1, bx0:bx1], cv2.ROTATE_90_CLOCKWISE)
                return True
    return False


def _collect_flanking_vertical_columns(
    target_els: Sequence[Element],
    all_comp_bboxes: Sequence[BBox],
    existing_tokens: Sequence[AnnotatedTextToken],
    clean_img: np.ndarray,
) -> Tuple[List[BBox], List[np.ndarray]]:
    """Extract deduplicated 90° CW vertical text-column crops flanking each target element.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Candidate Extraction).
    Inputs: `target_els` needing rescue, `all_comp_bboxes` non-ground `(x, y, w, h)` boxes,
        `existing_tokens`, and wire/component-cleaned `clean_img` `(H, W, 3)`.
    Outputs: `(cand_boxes_global, cand_crops_90)` with `(gx0, gy0, gx1, gy1)` image-frame boxes
        and matching 90° CW rotated image crops.
    """
    img_h, img_w = clean_img.shape[:2]
    cand_boxes_global: List[BBox] = []
    cand_crops_90: List[np.ndarray] = []

    for el in target_els:
        ex, ey, ew, eh = el.bbox
        strip_w = max(54, min(96, int(round(1.55 * max(ew, eh)))))
        pad_y = max(32, min(72, int(round(0.65 * max(ew, eh)))))
        sy0, sy1 = max(0, ey - pad_y), min(img_h, ey + eh + pad_y)
        left_lim, right_lim = _flanking_strip_x_limits(el.bbox, all_comp_bboxes, img_w, strip_w)

        for side_x0, side_x1 in ((left_lim, max(0, ex + 2)), (min(img_w, ex + ew - 2), right_lim)):
            if side_x1 - side_x0 < 14 or sy1 - sy0 < 24:
                continue
            for cx0, cy0, cx1, cy1 in _extract_vertical_text_columns(clean_img[sy0:sy1, side_x0:side_x1]):
                gx0, gy0, gx1, gy1 = side_x0 + cx0, sy0 + cy0, side_x0 + cx1, sy0 + cy1
                if _column_swallows_component(gx0, gy0, gx1, gy1, all_comp_bboxes):
                    continue
                if _is_vertical_column_covered_or_upgrade(
                    gx0, gy0, gx1, gy1, existing_tokens, cand_boxes_global, cand_crops_90, clean_img
                ):
                    continue
                cand_boxes_global.append((gx0, gy0, gx1, gy1))
                cand_crops_90.append(cv2.rotate(clean_img[gy0:gy1, gx0:gx1], cv2.ROTATE_90_CLOCKWISE))

    return cand_boxes_global, cand_crops_90


def _filter_rescued_vertical_tokens(
    cand_boxes_global: Sequence[BBox],
    rec_results: Sequence[Tuple[str, float, str]],
    extract_box_fn: Callable[[str, int, int, int, int, float], List[AnnotatedTextToken]],
) -> List[AnnotatedTextToken]:
    """Convert dual-orientation crop readings into domain-filtered vertical `AnnotatedTextToken`s.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Post-Filtering).
    Inputs: `cand_boxes_global` (`(gx0, gy0, gx1, gy1)`), `rec_results` (`(text, score, vdir)`),
        and raw-box tokenizer `extract_box_fn`.
    Outputs: List of rescued `AnnotatedTextToken`s (`score >= 0.36`, `role` in
        `{"refdes", "value", "part_number", "multi_refdes"}`, rejecting weak short tall `refdes` stubs)
        with `direction` and `angle_deg` set from `vdir`.
    """
    new_tokens: List[AnnotatedTextToken] = []
    for (gx0, gy0, gx1, gy1), (txt, sc, vdir) in zip(cand_boxes_global, rec_results):
        if sc < 0.36 or not txt.strip():
            continue
        bw_c, bh_c = max(1, gx1 - gx0), max(1, gy1 - gy0)
        for st in extract_box_fn(txt, gx0, gy0, gx1, gy1, sc):
            if st.role == "refdes" and len(st.text or "") <= 2 and sc < 0.72 and bh_c >= 2.4 * bw_c:
                continue
            st.direction = vdir
            st.angle_deg = direction_to_angle(vdir)
            if st.role in ("refdes", "value", "part_number", "multi_refdes"):
                new_tokens.append(st)
    return new_tokens


def _collect_vertical_rescue_crops(
    ocr_rgb: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    clean_img: Optional[np.ndarray] = None,
) -> Tuple[List[BBox], List[np.ndarray]]:
    """Find rescue-eligible vertical 2-terminal elements and gather their flanking column crops.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Crop Collection).
    Inputs: `ocr_rgb` image, `binary` ink mask, detected `elements`, `existing_tokens`,
        optional `bgr` source, and optional pre-cleaned `clean_img`.
    Outputs: `(cand_boxes_global, cand_crops_90)` in image pixel coords (empty lists when no
        vertical 2-terminal element needs rescue).
    """
    if not elements or ocr_rgb is None or ocr_rgb.size == 0:
        return [], []
    target_els = [el for el in elements if _needs_vertical_rescue(el, existing_tokens)]
    if not target_els:
        return [], []
    all_comp_bboxes = [el.bbox for el in elements if el.comp_type != "gnd"]
    eff_clean = (
        clean_img
        if clean_img is not None
        else clean_image_for_vertical_ocr(
            ocr_rgb, binary, bgr=bgr, component_bboxes=all_comp_bboxes, min_wire_len=48
        )
    )
    return _collect_flanking_vertical_columns(target_els, all_comp_bboxes, existing_tokens, eff_clean)


def prepare_component_anchored_vertical_candidates(
    ocr_rgb: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    clean_img: Optional[np.ndarray] = None,
) -> Tuple[List[BBox], List[np.ndarray], List[np.ndarray]]:
    """Prepare flanking vertical candidate boxes, tight 0° crops, and pre-stripped 0°+180° CRNN inputs.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Batched Prep).
    Inputs: `ocr_rgb`, `binary`, `elements`, `existing_tokens`, and optional `bgr` / `clean_img`.
    Outputs: `(cand_boxes_global, tight_0_imgs, prepped_dual)` where `prepped_dual` packs `0°` then
        `180°` ONNX-sized grayscale crops for shared batch inference (or three empty lists if none/unavailable).
    """
    cand_boxes_global, cand_crops_90 = _collect_vertical_rescue_crops(
        ocr_rgb, binary, elements, existing_tokens, bgr=bgr, clean_img=clean_img
    )
    if not cand_crops_90:
        return [], [], []
    loaded = _electronics_ocr._get_or_create_session()
    if loaded is None:
        return [], [], []
    _, meta = loaded
    target_h, min_w, max_w = int(meta["input_height"]), int(meta["min_width"]), int(meta["max_width"])

    tight_0_imgs = [clean_vertical_text_crop(crop, return_tight_unpadded=True)[1] for crop in cand_crops_90]
    dual_raw = tight_0_imgs + [
        c if (c is None or not isinstance(c, np.ndarray) or c.size == 0) else cv2.rotate(c, cv2.ROTATE_180)
        for c in tight_0_imgs
    ]
    empty_crop = np.empty((0, 0), dtype=np.uint8)
    prepped_dual = [
        im if (im := _electronics_ocr._to_tight_grayscale_crop(
            c, target_h=target_h, min_w=min_w, max_w=max_w, strip_borders=True
        )) is not None else empty_crop
        for c in dual_raw
    ]
    return cand_boxes_global, tight_0_imgs, prepped_dual


def decode_component_anchored_vertical_candidates(
    cand_boxes_global: Sequence[BBox],
    tight_0_imgs: Sequence[np.ndarray],
    dual_probs: Sequence[Optional[np.ndarray]],
    vocab: Sequence[str],
    blank_idx: int = 0,
    *,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    extract_box_fn: Optional[Callable[[str, int, int, int, int, float], List[AnnotatedTextToken]]] = None,
) -> List[AnnotatedTextToken]:
    """Decode pre-batched 0°+180° CTC probability arrays into rescued vertical `AnnotatedTextToken`s.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery, Batched Decode).
    Inputs: `cand_boxes_global` (`(gx0, gy0, gx1, gy1)`), `tight_0_imgs` tight 0° crops,
        `dual_probs` (`0°` followed by `180°` CTC logits/probs), `vocab`, `blank_idx`, and optional
        `classify_fn` / `extract_box_fn` overrides.
    Outputs: List of domain-scored, decimal-repaired, filtered vertical `AnnotatedTextToken`s.
    """
    if not cand_boxes_global or not tight_0_imgs:
        return []
    eff_classify = classify_fn or classify_text_token
    eff_extract = extract_box_fn or _extract_tokens_from_raw_box
    dual_texts = [
        _electronics_ocr._greedy_ctc_decode_probs(p, vocab, blank_idx=blank_idx) if p is not None else ("", 0.0)
        for p in dual_probs
    ]
    pass1 = recognize_dual_orientation_batch(
        tight_0_imgs,
        lambda _imgs, **_kw: dual_texts,
        bonus_fn=lambda t: electronics_domain_bonus(t, classify_fn=eff_classify),
        prefer_0deg_prior=0.06,
        flip_margin=0.02,
        protect_strong_0deg=True,
        return_bonuses=True,
    )
    rec_results = [
        (
            recover_missing_decimal_dot(
                txt, cv2.rotate(tight_0_imgs[i], cv2.ROTATE_180) if vdir == "V_DOWN" else tight_0_imgs[i]
            ),
            sc,
            vdir,
        )
        for i, (txt, sc, vdir, _bonus) in enumerate(pass1)
    ]
    return _filter_rescued_vertical_tokens(cand_boxes_global, rec_results, eff_extract)


def extract_component_anchored_vertical_tokens(
    ocr_rgb: np.ndarray,
    binary: np.ndarray,
    elements: Sequence[Element],
    existing_tokens: Sequence[AnnotatedTextToken],
    *,
    bgr: Optional[np.ndarray] = None,
    clean_img: Optional[np.ndarray] = None,
    classify_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    extract_box_fn: Optional[Callable[[str, int, int, int, int, float], List[AnnotatedTextToken]]] = None,
) -> List[AnnotatedTextToken]:
    """Run standalone component-anchored flanking-strip vertical OCR rescue for vertical 2-terminal parts.

    Stage: Stage 3 (Component-Anchored OCR Rescue — Vertical/Rotated Token Recovery; also Stage 7 fallback).
    Inputs: `ocr_rgb`, `binary`, detected `elements`, `existing_tokens`, and optional `bgr`,
        `clean_img`, `classify_fn`, and `extract_box_fn`.
    Outputs: List of domain-filtered rescued vertical `AnnotatedTextToken`s in image pixel coords
        (empty list when `electronics_ocr` is unavailable or no rescue crops are extracted).
    """
    try:
        if not _electronics_ocr.is_electronics_ocr_available():
            return []
    except Exception:
        return []
    cand_boxes_global, cand_crops_90 = _collect_vertical_rescue_crops(
        ocr_rgb, binary, elements, existing_tokens, bgr=bgr, clean_img=clean_img
    )
    if not cand_crops_90:
        return []
    rec_results = recognize_vertical_crops_dual_orientation(
        cand_crops_90,
        classify_fn or classify_text_token,
        prefer_0deg_prior=0.06,
        return_orientations=True,
    )
    return _filter_rescued_vertical_tokens(
        cand_boxes_global, rec_results, extract_box_fn or _extract_tokens_from_raw_box
    )
