"""Step A: tiled vision detection plus local-ROI geometric/pixel refinements (before OCR)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Sequence, Tuple

from ...common.scale import propagate
from ..schema import DetectedElement
from .context import LargeSheetContext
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
# Step A2: geometric sweep for diagonal bridge diodes missed by YOLO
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


def _scan_tile_for_bridges(
    ctx: LargeSheetContext,
    tw: Any,
    dims: Tuple[int, int],
) -> List[DetectedElement]:
    from ..diode_verifier import detect_diagonal_bridge_diodes

    bridge_min_dim, bridge_max_dim = dims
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
    shifted: List[DetectedElement] = []
    local_bridge = detect_diagonal_bridge_diodes(
        tile_bin,
        existing_elements=local_exist,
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


def detect_missed_bridge_diodes(ctx: LargeSheetContext) -> None:
    """Scan active (non-legend) tiles for 45-degree bridge diodes."""
    tile_plan = ctx.tile_plan
    est_sym_px = float(getattr(tile_plan, "estimated_symbol_px", 80.0) or 80.0)
    dims = (
        max(16, int(round(est_sym_px * 0.25))),
        max(110, int(round(est_sym_px * 1.65))),
    )
    active_windows = [
        tw
        for tw in getattr(tile_plan, "active_windows", tile_plan.windows)
        if not any(
            tw.x0 >= bx0 - 16 and tw.y0 >= by0 - 16 and tw.x1 <= bx1 + 16 and tw.y1 <= by1 + 16
            for bx0, by0, bx1, by1 in ctx.non_circuit_blocks
        )
    ]
    if not active_windows:
        return

    def _scan(tw: Any) -> List[DetectedElement]:
        return _scan_tile_for_bridges(ctx, tw, dims)

    extra_bridges: List[DetectedElement] = []
    if ctx.max_workers > 1 and len(active_windows) > 1:
        with ThreadPoolExecutor(max_workers=ctx.max_workers) as pool:
            for batch in pool.map(propagate(_scan), active_windows):
                extra_bridges.extend(batch)
    else:
        for tw in active_windows:
            extra_bridges.extend(_scan(tw))

    # Deduplicate across overlapping tiles against existing elements & each other
    elements = ctx.elements
    for op in sorted(extra_bridges, key=lambda e: -e.confidence):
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
