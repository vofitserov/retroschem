"""Step A: tiled vision detection plus local-ROI geometric/pixel refinements (before OCR)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ...common.scale import propagate
from ..schema import DetectedElement
from .common import _shift_element_local
from .context import LargeSheetContext, plus_mark_junction_suppressor
from .detections import _vision_result_to_global_elements
from .tile_trace import _binarize_tile_fast


# ---------------------------------------------------------------------------
# Step A: auto-scaled tiled vision at full native resolution
# ---------------------------------------------------------------------------

def run_tiled_vision(ctx: LargeSheetContext, detector: Any) -> None:
    from ...vision_model.tiler import detect_large_schematic_tiled, detect_non_circuit_blocks

    ctx.vision_res, ctx.tile_plan = detect_large_schematic_tiled(ctx.bgr_work, detector)
    ctx.non_circuit_blocks = detect_non_circuit_blocks(ctx.tile_plan, ctx.vision_res)
    ctx.elements, ctx.yolo_junctions, ctx.yolo_crossings = _vision_result_to_global_elements(ctx.vision_res)


# ---------------------------------------------------------------------------
# Step A2: geometric sweep for op-amp triangles & diagonal bridge diodes missed by YOLO
# ---------------------------------------------------------------------------

def _shift_interior_detection_to_global(el: DetectedElement, tx0: int, ty0: int, tx1: int, ty1: int) -> bool:
    """Shift a tile-local detection to global coords; False if it touches the tile border."""
    bx, by, bw, bh = el.bbox
    if bx <= 6 or by <= 6 or (bx + bw) >= (tx1 - tx0 - 6) or (by + bh) >= (ty1 - ty0 - 6):
        return False
    el.bbox = (bx + tx0, by + ty0, bw, bh)
    el.cx += tx0
    el.cy += ty0
    for p in el.ports:
        p["x"] = float(p["x"]) + tx0
        p["y"] = float(p["y"]) + ty0
    return True


def _scan_tile_for_opamps_and_bridges(
    ctx: LargeSheetContext,
    tw: Any,
    dims: Tuple[int, int, int, int],
) -> List[DetectedElement]:
    from ..diode_verifier import detect_diagonal_bridge_diodes
    from ..ic_pin_extractor import detect_triangular_opamps

    tri_min_dim, tri_max_dim, bridge_min_dim, bridge_max_dim = dims
    elements = ctx.elements
    tx0, ty0, tx1, ty1 = int(tw.x0), int(tw.y0), int(tw.x1), int(tw.y1)
    local_exist = [
        DetectedElement(
            id=e.id,
            comp_type=e.comp_type,
            bbox=(e.bbox[0] - tx0, e.bbox[1] - ty0, e.bbox[2], e.bbox[3]),
            cx=e.cx - tx0,
            cy=e.cy - ty0,
            confidence=e.confidence,
        )
        for e in elements
        if (e.bbox[0] + e.bbox[2]) >= tx0 and e.bbox[0] <= tx1
        and (e.bbox[1] + e.bbox[3]) >= ty0 and e.bbox[1] <= ty1
    ]
    local_excl = [
        (max(0, bx0 - tx0), max(0, by0 - ty0), min(tx1 - tx0, bx1 - tx0), min(ty1 - ty0, by1 - ty0))
        for bx0, by0, bx1, by1 in ctx.non_circuit_blocks
        if bx1 > tx0 and bx0 < tx1 and by1 > ty0 and by0 < ty1
    ]
    tile_bin = _binarize_tile_fast(ctx.gray[ty0:ty1, tx0:tx1], ctx.opts)
    tile_bgr = ctx.bgr_work[ty0:ty1, tx0:tx1] if ctx.bgr_work is not None else None
    local_found = detect_triangular_opamps(
        tile_bin,
        existing_elements=local_exist,
        bgr=tile_bgr,
        exclude_rects=local_excl,
        min_dim=tri_min_dim,
        max_dim=tri_max_dim,
    )
    shifted: List[DetectedElement] = []
    for op in local_found:
        if not _shift_interior_detection_to_global(op, tx0, ty0, tx1, ty1):
            continue
        op.comp_type = "opamp"
        shifted.append(op)

    local_bridge = detect_diagonal_bridge_diodes(
        tile_bin,
        existing_elements=local_exist + local_found,
        bgr=tile_bgr,
        exclude_rects=local_excl,
        min_dim=bridge_min_dim,
        max_dim=bridge_max_dim,
    )
    for bd in local_bridge:
        if _shift_interior_detection_to_global(bd, tx0, ty0, tx1, ty1):
            shifted.append(bd)
    return shifted


def _overlaps_existing(op: DetectedElement, elements: Sequence[DetectedElement]) -> bool:
    ox0, oy0, ow, oh = op.bbox
    ox1, oy1 = ox0 + ow, oy0 + oh
    oa = float(max(1, ow * oh))
    for ex in elements:
        ex0, ey0, ew, eh = ex.bbox
        ix0, iy0 = max(ox0, ex0), max(oy0, ey0)
        ix1, iy1 = min(ox1, ex0 + ew), min(oy1, ey0 + eh)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / min(oa, float(max(1, ew * eh))) >= 0.30:
                return True
    return False


def detect_missed_opamps_and_bridges(ctx: LargeSheetContext) -> None:
    """Scan active (non-legend) tiles for op-amp triangles and 45-degree bridge diodes."""
    tile_plan = ctx.tile_plan
    est_sym_px = float(getattr(tile_plan, "estimated_symbol_px", 80.0) or 80.0)
    dims = (
        max(36, int(round(est_sym_px * 0.50))),
        max(480, int(round(est_sym_px * 6.5))),
        max(16, int(round(est_sym_px * 0.25))),
        max(110, int(round(est_sym_px * 1.65))),
    )
    active_tri_windows = [
        tw
        for tw in getattr(tile_plan, "active_windows", tile_plan.windows)
        if not any(
            tw.x0 >= bx0 - 16 and tw.y0 >= by0 - 16 and tw.x1 <= bx1 + 16 and tw.y1 <= by1 + 16
            for bx0, by0, bx1, by1 in ctx.non_circuit_blocks
        )
    ]
    if not active_tri_windows:
        return

    def _scan(tw: Any) -> List[DetectedElement]:
        return _scan_tile_for_opamps_and_bridges(ctx, tw, dims)

    extra_opamps: List[DetectedElement] = []
    if ctx.max_workers > 1 and len(active_tri_windows) > 1:
        with ThreadPoolExecutor(max_workers=ctx.max_workers) as pool:
            for batch in pool.map(propagate(_scan), active_tri_windows):
                extra_opamps.extend(batch)
    else:
        for tw in active_tri_windows:
            extra_opamps.extend(_scan(tw))

    # Deduplicate across overlapping tiles against existing elements & each other
    elements = ctx.elements
    for op in sorted(extra_opamps, key=lambda e: -e.confidence):
        if not _overlaps_existing(op, elements):
            op.id = f"vis_tri_{len(elements) + 1}"
            elements.append(op)


# ---------------------------------------------------------------------------
# Step A3: local-ROI pixel verification of polcap/diode/zener (fix type & polarity before OCR)
# ---------------------------------------------------------------------------

def _is_strong_pixel_diode(an: Any) -> bool:
    """Pixel evidence strong enough to flip a vision `polcap` into a diode/zener."""
    return (
        (an.is_hollow_triangle and an.score >= 2.95)
        or (
            (not an.has_zero_gap)
            and an.score >= 2.85
            and an.corr >= 0.945
            and an.mae <= 0.06
            and an.pinch_tot <= 0.54
            and an.tri_fill >= 0.93
            and an.asymmetry >= 0.55
        )
        or (
            an.has_zener_wings
            and (not an.has_zero_gap)
            and an.score >= 3.00
            and an.corr >= 0.95
            and an.mae <= 0.05
            and an.pinch_sym <= 0.46
            and an.tri_fill >= 0.93
        )
    )


def _verify_one_diode(ctx: LargeSheetContext, el: DetectedElement) -> None:
    from ..diode_verifier import build_diode_ports, cathode_dir_to_rotation, classify_diode_or_polcap

    bx, by, bw, bh = el.bbox
    pad_d = max(18, int(round(0.55 * max(bw, bh))))
    rx0, ry0 = max(0, bx - pad_d), max(0, by - pad_d)
    rx1, ry1 = min(ctx.orig_w, bx + bw + pad_d), min(ctx.orig_h, by + bh + pad_d)
    if rx1 - rx0 < 16 or ry1 - ry0 < 16:
        return
    roi_bin_d = _binarize_tile_fast(ctx.gray[ry0:ry1, rx0:rx1], ctx.opts)
    roi_bgr_d = ctx.bgr_work[ry0:ry1, rx0:rx1] if ctx.bgr_work is not None else None
    local_box_d = (bx - rx0, by - ry0, bw, bh)
    an = classify_diode_or_polcap(roi_bin_d, local_box_d, bgr=roi_bgr_d)
    el.annotations["pixel_diode_verdict"] = an.verdict
    el.annotations["pixel_diode_score"] = round(an.score, 2)
    if an.verdict not in ("diode", "zener") or an.cathode_dir is None:
        return
    wc_global = (
        (an.wire_center_global + (rx0 if an.axis == "V" else ry0))
        if an.wire_center_global is not None
        else None
    )
    if el.comp_type == "polcap":
        if _is_strong_pixel_diode(an):
            el.annotations.setdefault("type_refined_from", "polcap")
            el.annotations["pixel_verified_diode"] = True
            el.comp_type = an.verdict
            el.rotation = cathode_dir_to_rotation(an.verdict, an.cathode_dir)
            el.ports = build_diode_ports(el.bbox, an.cathode_dir, wire_center_coord=wc_global)
            el.annotations["ports"] = [dict(p) for p in el.ports]
    else:
        target_t = el.comp_type
        if target_t == "diode" and an.has_zener_wings and an.zener_wing_score >= 1.15:
            el.annotations.setdefault("type_refined_from", "diode")
            target_t = "zener"
        el.comp_type = target_t
        el.rotation = cathode_dir_to_rotation(target_t, an.cathode_dir)
        el.ports = build_diode_ports(el.bbox, an.cathode_dir, wire_center_coord=wc_global)
        el.annotations["ports"] = [dict(p) for p in el.ports]
        el.annotations["pixel_verified_diode"] = True


def verify_diode_polarity(ctx: LargeSheetContext) -> None:
    for el in ctx.elements:
        if el.comp_type not in ("polcap", "diode", "zener"):
            continue
        if el.annotations.get("diagonal_bridge_diode"):
            continue
        _verify_one_diode(ctx, el)


# ---------------------------------------------------------------------------
# Step A3b: variable passives (res->varres, cap->varcap) and capacitor '+' marks
# ---------------------------------------------------------------------------

def _shift_ports_to_global(ports: Sequence[Dict[str, Any]], rx0: int, ry0: int) -> List[Dict[str, Any]]:
    shifted: List[Dict[str, Any]] = []
    for lp in ports:
        gp = dict(lp)
        if "x" in gp and "y" in gp:
            gp["x"] = round(float(gp["x"]) + rx0, 2)
            gp["y"] = round(float(gp["y"]) + ry0, 2)
        shifted.append(gp)
    return shifted


def _shift_bbox_list_to_global(bb: Sequence[Any], rx0: int, ry0: int) -> List[int]:
    return [
        int(round(float(bb[0]) + rx0)),
        int(round(float(bb[1]) + ry0)),
        int(round(float(bb[2]))),
        int(round(float(bb[3]))),
    ]


def _globalize_variable_symbol(vs: Dict[str, Any], rx0: int, ry0: int) -> Dict[str, Any]:
    vs_g = dict(vs)
    if "x" in vs_g and "y" in vs_g:
        vs_g["x"] = round(float(vs_g["x"]) + rx0, 2)
        vs_g["y"] = round(float(vs_g["y"]) + ry0, 2)
    if "wiper_x" in vs_g and "wiper_y" in vs_g:
        vs_g["wiper_x"] = round(float(vs_g["wiper_x"]) + rx0, 2)
        vs_g["wiper_y"] = round(float(vs_g["wiper_y"]) + ry0, 2)
    if isinstance(vs_g.get("bbox"), (list, tuple)) and len(vs_g["bbox"]) == 4:
        vs_g["bbox"] = _shift_bbox_list_to_global(vs_g["bbox"], rx0, ry0)
    return vs_g


def _globalize_plus_mark(pm: Dict[str, Any], rx0: int, ry0: int, element_id: str) -> Dict[str, Any]:
    g_pm = dict(pm)
    g_pm["x"] = round(float(pm["x"]) + rx0, 2)
    g_pm["y"] = round(float(pm["y"]) + ry0, 2)
    if isinstance(pm.get("bbox"), (list, tuple)) and len(pm["bbox"]) == 4:
        g_pm["bbox"] = _shift_bbox_list_to_global(pm["bbox"], rx0, ry0)
    g_pm["element_id"] = element_id
    return g_pm


def _copy_type_and_ports_from_local(el: DetectedElement, local_el: DetectedElement, rx0: int, ry0: int) -> None:
    el.comp_type = local_el.comp_type
    el.rotation = local_el.rotation
    shifted = _shift_ports_to_global(local_el.ports, rx0, ry0)
    if shifted:
        el.ports = shifted
        el.annotations["ports"] = [dict(gp) for gp in shifted]


def _apply_variable_passive(
    detect_var_passives: Any,
    el: DetectedElement,
    local_el: DetectedElement,
    roi: Tuple[Any, Any, Any],
    rx0: int,
    ry0: int,
) -> None:
    roi_bin_p, roi_gray_p, roi_bgr_p = roi
    prev_ct = local_el.comp_type
    detect_var_passives(roi_bin_p, [local_el], gray=roi_gray_p, bgr=roi_bgr_p)
    if not (local_el.comp_type != prev_ct or local_el.annotations.get("variable_symbol")):
        return
    _copy_type_and_ports_from_local(el, local_el, rx0, ry0)
    if "variable_symbol" in local_el.annotations:
        vs = local_el.annotations["variable_symbol"]
        if isinstance(vs, dict):
            vs_g = _globalize_variable_symbol(vs, rx0, ry0)
            el.annotations["variable_symbol"] = vs_g
            el.vector_evidence["variable_symbol"] = vs_g
        else:
            el.annotations["variable_symbol"] = vs


def _apply_cap_plus_marks(
    ctx: LargeSheetContext,
    detect_cap_plus: Any,
    el: DetectedElement,
    local_el: DetectedElement,
    roi: Tuple[Any, Any, Any],
    roi_rect: Tuple[int, int, int, int],
) -> None:
    roi_bin_p, roi_gray_p, roi_bgr_p = roi
    rx0, ry0, rx1, ry1 = roi_rect
    roi_w, roi_h = rx1 - rx0, ry1 - ry0
    # Include nearby non-capacitor elements so `+` marks never collide with neighbor bodies
    roi_plus_els: List[DetectedElement] = [local_el]
    for other_el in ctx.elements:
        if other_el.id == el.id or other_el.comp_type in ("cap", "polcap"):
            continue
        obx, oby, obw, obh = other_el.bbox
        if (obx + obw) >= rx0 and obx <= rx1 and (oby + obh) >= ry0 and oby <= ry1:
            l_oth = _shift_element_local(other_el, rx0, ry0, roi_w, roi_h)
            if l_oth is not None:
                roi_plus_els.append(l_oth)
    cap_res = detect_cap_plus(roi_bin_p, roi_plus_els, gray=roi_gray_p, bgr=roi_bgr_p) or {}
    l_pms = list(cap_res.get("plus_marks") or [])
    if not (l_pms or local_el.annotations.get("plus_mark")):
        return
    _copy_type_and_ports_from_local(el, local_el, rx0, ry0)
    if "positive_terminal_side" in local_el.annotations:
        el.annotations["positive_terminal_side"] = local_el.annotations["positive_terminal_side"]
        el.vector_evidence["positive_terminal_side"] = local_el.annotations["positive_terminal_side"]
        el.vector_evidence["has_plus_mark"] = True
    l_pm_ann = local_el.annotations.get("plus_mark")
    if isinstance(l_pm_ann, dict) and "x" in l_pm_ann and "y" in l_pm_ann:
        g_pm = _globalize_plus_mark(l_pm_ann, rx0, ry0, el.id)
        el.annotations["plus_mark"] = g_pm
        ctx.plus_marks.append(g_pm)
    else:
        for pm_item in l_pms:
            if not isinstance(pm_item, dict) or "x" not in pm_item or "y" not in pm_item:
                continue
            g_pm = _globalize_plus_mark(pm_item, rx0, ry0, el.id)
            el.annotations.setdefault("plus_mark", g_pm)
            ctx.plus_marks.append(g_pm)


def _refine_passive(
    ctx: LargeSheetContext, el: DetectedElement, detect_var_passives: Any, detect_cap_plus: Any
) -> None:
    bx, by, bw, bh = el.bbox
    pad_p = max(24, int(round(0.75 * max(bw, bh))))
    rx0, ry0 = max(0, bx - pad_p), max(0, by - pad_p)
    rx1, ry1 = min(ctx.orig_w, bx + bw + pad_p), min(ctx.orig_h, by + bh + pad_p)
    roi_w, roi_h = rx1 - rx0, ry1 - ry0
    if roi_w < 16 or roi_h < 16:
        return
    local_el = _shift_element_local(el, rx0, ry0, roi_w, roi_h)
    if local_el is None:
        return
    roi_gray_p = ctx.gray[ry0:ry1, rx0:rx1]
    roi_bin_p = _binarize_tile_fast(roi_gray_p, ctx.opts)
    roi_bgr_p = ctx.bgr_work[ry0:ry1, rx0:rx1] if ctx.bgr_work is not None else None
    roi = (roi_bin_p, roi_gray_p, roi_bgr_p)

    if detect_var_passives is not None and local_el.comp_type in ("res", "cap", "polcap"):
        _apply_variable_passive(detect_var_passives, el, local_el, roi, rx0, ry0)
    if detect_cap_plus is not None and local_el.comp_type in ("cap", "polcap"):
        _apply_cap_plus_marks(ctx, detect_cap_plus, el, local_el, roi, (rx0, ry0, rx1, ry1))


def detect_variable_passives_and_plus_marks(ctx: LargeSheetContext) -> None:
    """Refine res/cap/polcap ROIs, collect '+' marks and drop YOLO junctions sitting on them."""
    detect_var_passives: Optional[Any] = None
    detect_cap_plus: Optional[Any] = None
    try:
        from ..variable_passive_detector import detect_variable_passives as detect_var_passives
    except ImportError:
        pass
    try:
        from ..cap_polarity_detector import detect_capacitor_plus_marks as detect_cap_plus
    except ImportError:
        pass

    if detect_var_passives is not None or detect_cap_plus is not None:
        for el in ctx.elements:
            if el.comp_type not in ("res", "cap", "polcap"):
                continue
            _refine_passive(ctx, el, detect_var_passives, detect_cap_plus)

    suppress = plus_mark_junction_suppressor()
    if ctx.plus_marks and suppress is not None:
        ctx.yolo_junctions, ctx.yolo_crossings, sup_yolo = suppress(
            ctx.plus_marks,
            junctions=ctx.yolo_junctions,
            crossings=ctx.yolo_crossings,
        )
        ctx.plus_junctions_suppressed += int(sup_yolo)
