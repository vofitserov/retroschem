"""Step B2: IC frame snapping/unification and local-ROI IC & op-amp pin-number extraction."""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from ...common.color import chromatic_mask
from ...common.scale import param as _sp
from ..schema import AnnotatedTextToken, DetectedElement
from .context import LargeSheetContext
from .tile_trace import _binarize_tile_fast

_log = logging.getLogger(__name__)
_OPTIONAL_STEP_FAILED = "large_sheet_pipeline.extract_large_schematic: optional step failed"


def _count_enclosed(elements: Sequence[DetectedElement], idx: int, x: int, y: int, w: int, h: int) -> int:
    """Number of discrete (non-IC, non-ground) parts centered inside the box (6px inset)."""
    return sum(
        1
        for j, other in enumerate(elements)
        if j != idx
        and other.comp_type not in ("ic", "gnd")
        and (x + 6) <= other.cx <= (x + w - 6)
        and (y + 6) <= other.cy <= (y + h - 6)
    )


def _inner_pink_fraction(ctx: LargeSheetContext, x: int, y: int, w: int, h: int, inset: int) -> Optional[float]:
    """Fraction of pink/red halftone pixels inside the inset box (None if the crop is empty)."""
    in_bgr = ctx.bgr_work[
        max(0, y + inset) : min(ctx.orig_h, y + h - inset),
        max(0, x + inset) : min(ctx.orig_w, x + w - inset),
    ]
    if in_bgr.size == 0:
        return None
    # R - G >= 12
    return float(np.mean(chromatic_mask(in_bgr, "ic_pink_halftone")))


def _refine_ic_frame(ctx: LargeSheetContext, idx: int, el: DetectedElement) -> bool:
    """Snap one `ic` box to its ink frame (or re-type it as an op-amp). Returns False to drop it."""
    from ..ic_pin_extractor import has_valid_ic_frame, has_valid_opamp_triangle, snap_ic_bbox_to_frame

    elements, opts, bgr_work = ctx.elements, ctx.opts, ctx.bgr_work
    bx, by, bw, bh = el.bbox
    if _count_enclosed(elements, idx, bx, by, bw, bh) >= 2 and not el.part_number:
        return False
    pad_x = max(72, int(bw * 0.50)) if bw >= bh else 72
    pad_y = max(72, int(bh * 0.50)) if bh > bw else 72
    rx0, ry0 = max(0, bx - pad_x), max(0, by - pad_y)
    rx1, ry1 = min(ctx.orig_w, bx + bw + pad_x), min(ctx.orig_h, by + bh + pad_y)
    if rx1 - rx0 < 32 or ry1 - ry0 < 28:
        return False
    roi_bin = _binarize_tile_fast(ctx.gray[ry0:ry1, rx0:rx1], opts)
    snapped_local = snap_ic_bbox_to_frame(roi_bin, (bx - rx0, by - ry0, bw, bh))
    sx, sy, sw, sh = snapped_local
    gx, gy = sx + rx0, sy + ry0
    enclosed_after = _count_enclosed(elements, idx, gx, gy, sw, sh)
    if enclosed_after >= 2 and not el.part_number:
        return False
    if not has_valid_ic_frame(roi_bin, snapped_local):
        # Keep high-confidence shaded/badged vintage DIP ICs (e.g. Toshiba pink-halftone
        # packages whose circled pin badges break frame coverage) enclosing no discrete parts.
        inner_pink_frac = 0.0
        if bgr_work is not None and sw >= 48 and sh >= 48:
            frac = _inner_pink_fraction(ctx, gx, gy, sw, sh, 12)
            if frac is not None:
                inner_pink_frac = frac
        is_shaded_badged_ic = (
            el.confidence >= 0.80
            and enclosed_after == 0
            and min(sw, sh) >= 60
            and (max(sw, sh) / max(1.0, float(min(sw, sh)))) <= 6.5
            and (inner_pink_frac >= _sp("color_ic_pink_frac_min") or (el.confidence >= 0.85 and min(sw, sh) >= 120))
        )
        if not is_shaded_badged_ic:
            # A non-rectangular 'ic' box may actually be a triangular op-amp
            tri_check_bin = roi_bin
            if bgr_work is not None and inner_pink_frac >= _sp("color_ic_pink_frac_min"):
                tri_check_bin = _binarize_tile_fast(bgr_work[ry0:ry1, rx0:rx1, 2], opts)
            is_tri, tri_dir, tri_local = has_valid_opamp_triangle(tri_check_bin, (bx - rx0, by - ry0, bw, bh))
            if is_tri and enclosed_after < 2:
                el.comp_type = "opamp"
                el.bbox = (tri_local[0] + rx0, tri_local[1] + ry0, tri_local[2], tri_local[3])
                el.cx = el.bbox[0] + 0.5 * el.bbox[2]
                el.cy = el.bbox[1] + 0.5 * el.bbox[3]
                el.rotation = {"R": "R0", "L": "M0", "D": "R90", "U": "R270"}[tri_dir]
                el.annotations["ic_shape"] = "triangle"
                el.annotations["apex_dir"] = tri_dir
                return True
            if not el.part_number or min(sw, sh) < 16 or max(sw, sh) / max(1.0, float(min(sw, sh))) > 9.5:
                return False
    el.bbox = (gx, gy, sw, sh)
    el.cx = gx + 0.5 * sw
    el.cy = gy + 0.5 * sh
    return True


def refine_ic_frames(ctx: LargeSheetContext) -> None:
    """Snap every `ic` box to its ink frame; drop boxes that are really module outlines."""
    drop_ic_idxs: List[int] = []
    for idx, el in enumerate(ctx.elements):
        if el.comp_type != "ic":
            continue
        if not _refine_ic_frame(ctx, idx, el):
            drop_ic_idxs.append(idx)
    for idx in reversed(drop_ic_idxs):
        ctx.elements.pop(idx)


def _try_merge_ic_pair(a: DetectedElement, b: DetectedElement) -> bool:
    """Merge `b` into `a` if they share top/bottom (or left/right) rails; True when merged."""
    ax0, ay0, aw, ah = a.bbox
    bx0, by0, bw, bh = b.bbox
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    same_h = abs(ay0 - by0) <= 14 and abs(ay1 - by1) <= 14 and (max(ax0, bx0) - min(ax1, bx1) <= 28)
    same_v = abs(ax0 - bx0) <= 14 and abs(ax1 - bx1) <= 14 and (max(ay0, by0) - min(ay1, by1) <= 28)
    if not (same_h or same_v):
        return False
    ux0, uy0 = min(ax0, bx0), min(ay0, by0)
    ux1, uy1 = max(ax1, bx1), max(ay1, by1)
    a.bbox = (ux0, uy0, ux1 - ux0, uy1 - uy0)
    a.cx, a.cy = 0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1)
    a.confidence = max(a.confidence, b.confidence)
    a.rotation = "R0" if (ux1 - ux0) >= (uy1 - uy0) else "R90"
    if not a.part_number and b.part_number:
        a.part_number = b.part_number
    if not a.refdes and b.refdes:
        a.refdes = b.refdes
    if not a.value and b.value:
        a.value = b.value
    return True


def merge_colinear_ic_fragments(elements: List[DetectedElement]) -> None:
    """Repeatedly unify IC fragments sharing the same frame rails into one IC."""
    merged_changed = True
    while merged_changed:
        merged_changed = False
        ic_idxs = [idx for idx, e in enumerate(elements) if e.comp_type == "ic"]
        for ii in range(len(ic_idxs)):
            for jj in range(ii + 1, len(ic_idxs)):
                ia, ib = ic_idxs[ii], ic_idxs[jj]
                if _try_merge_ic_pair(elements[ia], elements[ib]):
                    elements.pop(ib)
                    merged_changed = True
                    break
            if merged_changed:
                break


# ---------------------------------------------------------------------------
# Pin-number extraction
# ---------------------------------------------------------------------------

def _ocr_oversized_ic_label(ctx: LargeSheetContext, el: DetectedElement) -> None:
    """Downscaled interior OCR for huge shaded ICs whose display part numbers exceed DBNet scale."""
    from ..ocr_annotator import _extract_tokens_from_raw_box, _get_ocr_worker_engines

    bx, by, bw, bh = el.bbox
    inner_ch = (
        ctx.bgr_work[by : by + bh, bx : bx + bw, 2]
        if ctx.bgr_work is not None
        else ctx.gray[by : by + bh, bx : bx + bw]
    )
    if inner_ch.size == 0:
        return
    sc_ic = min(0.50, 480.0 / float(max(bw, bh)))
    sm_ch = cv2.resize(inner_ch, (0, 0), fx=sc_ic, fy=sc_ic, interpolation=cv2.INTER_AREA)
    eng_list = _get_ocr_worker_engines(1)
    if not eng_list:
        return
    raw_res, _ = eng_list[0](cv2.cvtColor(sm_ch, cv2.COLOR_GRAY2BGR))
    for item in raw_res or []:
        if len(item) < 3:
            continue
        poly_i, txt_i, sc_raw = item[0], str(item[1] or ""), float(item[2] or 0.0)
        if not txt_i.strip() or sc_raw < 0.40:
            continue
        xs_p = [float(pt[0]) / sc_ic for pt in poly_i]
        ys_p = [float(pt[1]) / sc_ic for pt in poly_i]
        tx0 = int(round(bx + min(xs_p)))
        ty0 = int(round(by + min(ys_p)))
        tw_i = max(4, int(round(max(xs_p) - min(xs_p))))
        th_i = max(4, int(round(max(ys_p) - min(ys_p))))
        for sub_t in _extract_tokens_from_raw_box(txt_i, tx0, ty0, tw_i, th_i, sc_raw):
            if (
                sub_t.role == "part_number"
                and not el.part_number
                and sub_t.comp_hint in ("ic", "opamp", "opamp2", None)
            ):
                el.part_number = sub_t.text
                el.value = sub_t.text
                el.annotations["ocr_confidence"] = max(
                    float(el.annotations.get("ocr_confidence", 0.0)),
                    round(sub_t.score, 3),
                )
            elif sub_t.role == "refdes" and not el.refdes:
                el.refdes = sub_t.text


def _localize_tokens(tokens: Sequence[AnnotatedTextToken], rx0: int, ry0: int, rx1: int, ry1: int) -> List[AnnotatedTextToken]:
    local_toks: List[AnnotatedTextToken] = []
    for tok in tokens:
        if rx0 <= tok.cx <= rx1 and ry0 <= tok.cy <= ry1:
            lt = copy.deepcopy(tok)
            tx, ty, tw_t, th_t = lt.bbox
            lt.bbox = (tx - rx0, ty - ry0, tw_t, th_t)
            lt.cx -= rx0
            lt.cy -= ry0
            local_toks.append(lt)
    return local_toks


def _localize_vision_ic_pins(vision_res: Any, rx0: int, ry0: int, rx1: int, ry1: int) -> Optional[List[Any]]:
    global_vis_ic_pins = list(getattr(vision_res, "ic_pins", None) or ()) if vision_res is not None else []
    if not global_vis_ic_pins:
        return None
    from ...vision_model.schema import VisionDetection, VisionKeypoint

    local_vis_ic_pins: List[Any] = []
    for ip in global_vis_ic_pins:
        if rx0 <= ip.cx <= rx1 and ry0 <= ip.cy <= ry1:
            ipx, ipy, ipw, iph = ip.bbox
            local_vis_ic_pins.append(
                VisionDetection(
                    class_id=ip.class_id,
                    comp_type=ip.comp_type,
                    bbox=(ipx - rx0, ipy - ry0, ipw, iph),
                    cx=ip.cx - rx0,
                    cy=ip.cy - ry0,
                    confidence=ip.confidence,
                    rotation=ip.rotation,
                    keypoints=[
                        VisionKeypoint(kp.name, kp.x - rx0, kp.y - ry0, kp.conf)
                        for kp in ip.keypoints
                    ],
                )
            )
    return local_vis_ic_pins


def _pin_ports(ctx: LargeSheetContext, el: DetectedElement, global_pins: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Connected IC pins as element ports, clamped to the image (pushed 8px outward for `ic`)."""
    orig_w, orig_h = ctx.orig_w, ctx.orig_h
    out_off = 8.0 if el.comp_type == "ic" else 0.0
    port_src = "nn_ic_pin" if el.annotations.get("ic_pin_source") == "nn" else "ic_pin_extractor"
    pin_ports = []
    for gp in global_pins:
        if not gp.get("connected", True):
            continue
        sd = gp["side"]
        if "port_x" in gp and "port_y" in gp:
            px_p = max(0.0, min(float(orig_w - 1), float(gp["port_x"])))
            py_p = max(0.0, min(float(orig_h - 1), float(gp["port_y"])))
        else:
            px_p = max(0.0, min(float(orig_w - 1), float(gp["x"]) + (-out_off if sd == "L" else (out_off if sd == "R" else 0.0))))
            py_p = max(0.0, min(float(orig_h - 1), float(gp["y"]) + (-out_off if sd == "T" else (out_off if sd == "B" else 0.0))))
        pin_ports.append({
            "name": f"pin{gp['pin']}",
            "pin": str(gp["pin"]),
            "side": sd,
            "x": px_p,
            "y": py_p,
            "source": port_src,
        })
    return pin_ports


def _apply_ic_pins(
    ctx: LargeSheetContext,
    el: DetectedElement,
    local_el: DetectedElement,
    l_frame: Any,
    l_pins: Sequence[Dict[str, Any]],
    rx0: int,
    ry0: int,
) -> None:
    if el.comp_type == "ic" or local_el.annotations.get("ic_pin_source") == "nn":
        fx, fy, fw, fh = l_frame
        el.bbox = (fx + rx0, fy + ry0, fw, fh)
        el.cx = el.bbox[0] + 0.5 * fw
        el.cy = el.bbox[1] + 0.5 * fh

    global_pins: List[Dict[str, Any]] = []
    for p in l_pins:
        gp = dict(p)
        gp["x"] = round(float(p["x"]) + rx0, 1)
        gp["y"] = round(float(p["y"]) + ry0, 1)
        if "port_x" in p and "port_y" in p:
            gp["port_x"] = round(float(p["port_x"]) + rx0, 1)
            gp["port_y"] = round(float(p["port_y"]) + ry0, 1)
        global_pins.append(gp)

    el.annotations["ic_pins"] = global_pins
    el.annotations["pin_count"] = len(global_pins)
    el.vector_evidence["pin_count"] = len(global_pins)
    for t_key in ("ic_shape", "apex_dir", "invert_polarity_flipped", "ic_pin_source", "has_circled_badges"):
        if t_key in local_el.annotations:
            el.annotations[t_key] = local_el.annotations[t_key]
        if t_key in local_el.vector_evidence:
            el.vector_evidence[t_key] = local_el.vector_evidence[t_key]
    if el.comp_type == "ic" or len(global_pins) >= 4 or el.annotations.get("ic_pin_source") == "nn":
        pin_ports = _pin_ports(ctx, el, global_pins)
        if pin_ports:
            el.ports = pin_ports
            el.annotations["ports"] = [dict(pp) for pp in pin_ports]


def _extract_pins_for_ic(ctx: LargeSheetContext, el: DetectedElement) -> None:
    from ..ic_pin_extractor import extract_ic_pins_and_numbers

    bx, by, bw, bh = el.bbox
    pad = 72
    rx0, ry0 = max(0, bx - pad), max(0, by - pad)
    rx1, ry1 = min(ctx.orig_w, bx + bw + pad), min(ctx.orig_h, by + bh + pad)
    if rx1 - rx0 < 32 or ry1 - ry0 < 28:
        return
    roi_gray = ctx.gray[ry0:ry1, rx0:rx1]
    # On pink/red halftone-shaded IC packages the red channel strips the shading
    # while keeping black pin leads & text crisp.
    if ctx.bgr_work is not None and bw >= 48 and bh >= 48:
        pink_ic_frac = _inner_pink_fraction(ctx, bx, by, bw, bh, 10)
        if pink_ic_frac is not None and pink_ic_frac >= _sp("color_ic_pink_frac_min"):
            roi_gray = ctx.bgr_work[ry0:ry1, rx0:rx1, 2]

    if ctx.opts.enable_ocr and el.comp_type == "ic" and not el.part_number and max(bw, bh) >= 520 and min(bw, bh) >= 100:
        try:
            _ocr_oversized_ic_label(ctx, el)
        except Exception:
            _log.warning(_OPTIONAL_STEP_FAILED, exc_info=True)

    roi_bin = _binarize_tile_fast(roi_gray, ctx.opts)

    local_el = copy.deepcopy(el)
    local_el.bbox = (bx - rx0, by - ry0, bw, bh)
    local_el.cx = el.cx - rx0
    local_el.cy = el.cy - ry0
    local_toks = _localize_tokens(ctx.ocr_tokens, rx0, ry0, rx1, ry1)
    local_vis_ic_pins = _localize_vision_ic_pins(ctx.vision_res, rx0, ry0, rx1, ry1)

    l_frame, l_pins = extract_ic_pins_and_numbers(
        roi_gray,
        roi_bin,
        local_el,
        ocr_tokens=local_toks,
        snap_bbox=(el.comp_type == "ic"),
        vision_ic_pins=local_vis_ic_pins or None,
    )
    if not l_pins:
        return
    _apply_ic_pins(ctx, el, local_el, l_frame, l_pins, rx0, ry0)


def extract_ic_pins(ctx: LargeSheetContext) -> None:
    """Extract numbered pins for every IC / op-amp before wire tracing so pins resolve to nets."""
    for el in ctx.elements:
        if el.comp_type not in ("ic", "opamp", "opamp2"):
            continue
        _extract_pins_for_ic(ctx, el)
