"""Step C1: tile-local binarization, text/'+' masking, crossing-aware tracing and boundary portals."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ...common.geometry import stroke_width
from ...models import CVOptions
from ..external_ports import ExternalPort, detect_external_edge_ports
from ..graph_tracer import (
    GraphTraceResult,
    PinTouch,
    TraceSegment,
    TracedCrossing,
    TracedJunction,
    trace_pin_connectivity,
)
from ..schema import AnnotatedTextToken, DetectedElement, VecCircle, VecTriangle, VectorGraph
from .common import BoundaryPortal, TileTraceOutput, _shift_element_local, _shift_token_local


def _remove_halftone_stipple_tile(
    gray_norm: np.ndarray, binary: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Strip periodic 2D halftone stipple shading bands cleanly on a local tile."""
    cand_bin = ((binary > 0) | (gray_norm < 222)).astype(np.uint8) * 255
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    if n_lbl <= 35:
        return gray_norm, binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    bws = stats[1:, cv2.CC_STAT_WIDTH]
    bhs = stats[1:, cv2.CC_STAT_HEIGHT]
    max_d = np.maximum(bws, bhs)
    min_d = np.minimum(bws, bhs)
    mask_cand = (areas >= 1) & (areas <= 14) & (max_d <= 5) & ~((max_d >= 4) & (min_d == 1))
    cand_indices = np.nonzero(mask_cand)[0] + 1
    if cand_indices.size < 35:
        return gray_norm, binary

    pts = centroids[cand_indices].astype(np.float32)
    tree = cKDTree(pts)
    nbr_lists = tree.query_ball_point(pts, r=20.0)

    stipple_ids: List[int] = []
    for idx, js in enumerate(nbr_lists):
        if len(js) < 6:
            continue
        sub = pts[js]
        if (float(sub[:, 0].max() - sub[:, 0].min()) >= 8.0) and (
            float(sub[:, 1].max() - sub[:, 1].min()) >= 8.0
        ):
            stipple_ids.append(int(cand_indices[idx]))

    if len(stipple_ids) < 25:
        return gray_norm, binary

    lut = np.zeros(n_lbl, dtype=np.bool_)
    lut[stipple_ids] = True
    stipple_mask = lut[labels]

    binary_clean = binary.copy()
    binary_clean[stipple_mask] = 0
    gray_clean = gray_norm.copy()
    gray_clean[stipple_mask] = 255
    return gray_clean, binary_clean


def _binarize_tile_fast(tile_gray: np.ndarray, opts: CVOptions) -> np.ndarray:
    """Fast local normalization, binarization, stipple removal, and vectorized despeckle."""
    gray = tile_gray
    bright = gray[gray > 160]
    bg_std = float(np.std(bright)) if bright.size > 50 else 30.0
    if bg_std >= 12.0:
        bg_k = max(21, int(min(gray.shape[:2]) * 0.04) | 1)
        bg = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        )
        gray_norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    else:
        gray_norm = gray

    bright_norm = gray_norm[gray_norm > 175]
    norm_std = float(np.std(bright_norm)) if bright_norm.size > 50 else 30.0
    if norm_std < 13.0:
        thresh_val = max(100, min(235, 218 - opts.threshold_offset * 3))
        _, binary = cv2.threshold(gray_norm, thresh_val, 255, cv2.THRESH_BINARY_INV)
    else:
        c_val = max(10, opts.threshold_offset + 2)
        binary = cv2.adaptiveThreshold(
            gray_norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, c_val
        )
        binary[gray_norm > 218] = 0

    _, binary = _remove_halftone_stipple_tile(gray_norm, binary)

    if opts.denoise_strength > 0:
        max_speck_area = opts.denoise_strength * 2
        max_speck_dim = opts.denoise_strength + 2
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n_lbl > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            dims = np.maximum(stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT])
            bad = np.nonzero((areas <= max_speck_area) & (dims <= max_speck_dim))[0] + 1
            if bad.size > 0:
                lut = np.zeros(n_lbl, dtype=np.bool_)
                lut[bad] = True
                binary[lut[labels]] = 0

    return binary


def _mask_local_ocr_boxes(
    binary: np.ndarray,
    local_ocr_tokens: Sequence[AnnotatedTextToken],
    local_elements: Sequence[DetectedElement],
    min_wire_length: int = 22,
    *,
    gray: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
    stroke_w: Optional[float] = None,
) -> np.ndarray:
    """
    Safely erase detected local OCR text boxes from a tile binary mask using the
    shared wire-safe & symbol-safe `text_remover` engine (external-extending wire
    protection, `+` polarity protection, and discrete component body protection).
    """
    if not local_ocr_tokens:
        return binary.copy()
    from ..text_remover import mask_tile_ocr_tokens_safe

    return mask_tile_ocr_tokens_safe(
        binary,
        local_ocr_tokens,
        local_elements,
        gray=gray,
        bgr=bgr,
        min_wire_length=min_wire_length,
        stroke_w=stroke_w,
    )


def _build_fast_tile_vg(
    no_text_bin: np.ndarray,
    stroke_w: float,
    local_elements: Sequence[DetectedElement],
) -> VectorGraph:
    """
    Construct a lightweight tile VectorGraph (~5-10ms) carrying accurate stroke width,
    hollow circles (for circled BJT masking + PCB terminal ring unification), and
    op-amp triangles when op-amps exist in the tile — avoiding redundant Stage-1
    full skeletonization/LSD on every tile.
    """
    h, w = no_text_bin.shape[:2]
    circles: List[VecCircle] = []
    triangles: List[VecTriangle] = []

    contours, _ = cv2.findContours(no_text_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cid = 1
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 65.0 or area > 8500.0:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim < 28.0:
            continue
        circ = 4.0 * math.pi * area / (perim * perim)
        if circ < 0.72:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if min(bw, bh) < 10 or max(bw, bh) > 105:
            continue
        if max(bw, bh) / float(max(1, min(bw, bh))) > 1.32:
            continue
        (cx, cy), rad = cv2.minEnclosingCircle(cnt)
        if not (5.0 <= rad <= 48.0):
            continue
        # Check interior fill (must be hollow ring/envelope, not solid filled blob)
        r_in = max(2, int(round(rad - max(2.0, stroke_w * 1.1))))
        iy0, iy1 = max(0, int(round(cy)) - r_in), min(h, int(round(cy)) + r_in + 1)
        ix0, ix1 = max(0, int(round(cx)) - r_in), min(w, int(round(cx)) + r_in + 1)
        if iy1 <= iy0 or ix1 <= ix0:
            continue
        patch = no_text_bin[iy0:iy1, ix0:ix1]
        fill_r = float(np.mean(patch > 0))
        if fill_r < 0.45:
            if not any(math.hypot(cx - c.cx, cy - c.cy) <= max(6.0, 0.35 * rad) for c in circles):
                circles.append(VecCircle(id=cid, cx=float(cx), cy=float(cy), radius=float(rad), fill_ratio=fill_r, is_filled_dot=False))
                cid += 1

    # Extract op-amp triangle vertices only inside detected op-amp bboxes
    opamps = [el for el in local_elements if el.comp_type in ("opamp", "opamp2")]
    tid = 1
    for op in opamps:
        bx, by, bw, bh = op.bbox
        x0, y0 = max(0, bx - 4), max(0, by - 4)
        x1, y1 = min(w, bx + bw + 4), min(h, by + bh + 4)
        if x1 - x0 < 12 or y1 - y0 < 12:
            continue
        sub = no_text_bin[y0:y1, x0:x1]
        sub_cnts, _ = cv2.findContours(sub, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sub_cnts:
            area = cv2.contourArea(cnt)
            if area < 0.15 * bw * bh:
                continue
            perim = cv2.arcLength(cnt, True)
            if perim < 30.0:
                continue
            for eps in (0.045, 0.065, 0.085):
                approx = cv2.approxPolyDP(cnt, eps * perim, True)
                if len(approx) == 3:
                    pts = [(float(p[0][0] + x0), float(p[0][1] + y0)) for p in approx]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    tb = (int(min(xs)), int(min(ys)), max(1, int(max(xs) - min(xs))), max(1, int(max(ys) - min(ys))))
                    triangles.append(
                        VecTriangle(
                            id=tid,
                            vertices=pts,
                            cx=float(np.mean(xs)),
                            cy=float(np.mean(ys)),
                            area=float(area),
                            apex_dir="R",
                            bbox=tb,
                            is_filled=False,
                        )
                    )
                    tid += 1
                    break

    return VectorGraph(
        width=w,
        height=h,
        circles=circles,
        triangles=triangles,
        avg_stroke_width=stroke_w,
        is_dense_sheet=False,
    )


def extract_boundary_portals(
    trace: GraphTraceResult,
    tile_x0: int,
    tile_y0: int,
    tile_w: int,
    tile_h: int,
    tile_id: str,
    *,
    core_box: Optional[Tuple[int, int, int, int]] = None,
    edge_margin: float = 14.0,
) -> List[BoundaryPortal]:
    """
    Extract global-coordinate boundary portals wherever a traced wire segment reaches
    a tile's 4 outer edges (`L`, `R`, `T`, `B`) or crosses its interior Keep-Core seam
    (`CL`, `CR`, `CT`, `CB`), tagged with orientation (`H` or `V`) so global stitching
    connects continuing wires across seams without ever shorting perpendicular crossings.
    """
    portals: List[BoundaryPortal] = []
    cx0, cy0, cx1, cy1 = core_box if core_box is not None else (tile_x0, tile_y0, tile_x0 + tile_w, tile_y0 + tile_h)
    lx_core0, ly_core0 = cx0 - tile_x0, cy0 - tile_y0
    lx_core1, ly_core1 = cx1 - tile_x0, cy1 - tile_y0

    for seg in trace.traced_segments:
        if not seg.net_name:
            continue
        if seg.orient == "H":
            x_lo, x_hi = min(seg.x1, seg.x2), max(seg.x1, seg.x2)
            gy = float(tile_y0) + float(seg.y1)
            if x_lo <= edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="L", x=float(tile_x0) + x_lo, y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if x_hi >= (tile_w - 1) - edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="R", x=float(tile_x0) + x_hi, y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if lx_core0 > edge_margin and x_lo <= lx_core0 <= x_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CL", x=float(cx0), y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
            if lx_core1 < (tile_w - 1) - edge_margin and x_lo <= lx_core1 <= x_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CR", x=float(cx1), y=gy, local_net=seg.net_name, orient="H", hw=seg.hw)
                )
        elif seg.orient == "V":
            y_lo, y_hi = min(seg.y1, seg.y2), max(seg.y1, seg.y2)
            gx = float(tile_x0) + float(seg.x1)
            if y_lo <= edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="T", x=gx, y=float(tile_y0) + y_lo, local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if y_hi >= (tile_h - 1) - edge_margin:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="B", x=gx, y=float(tile_y0) + y_hi, local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if ly_core0 > edge_margin and y_lo <= ly_core0 <= y_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CT", x=gx, y=float(cy0), local_net=seg.net_name, orient="V", hw=seg.hw)
                )
            if ly_core1 < (tile_h - 1) - edge_margin and y_lo <= ly_core1 <= y_hi:
                portals.append(
                    BoundaryPortal(tile_id=tile_id, edge="CB", x=gx, y=float(cy1), local_net=seg.net_name, orient="V", hw=seg.hw)
                )

    return portals



def _globalize_tile_trace(trace: GraphTraceResult, x0: int, y0: int) -> GraphTraceResult:
    """Shift a tile-local GraphTraceResult's coordinates into full native sheet space."""
    segs = [
        TraceSegment(
            id=s.id,
            orient=s.orient,
            x1=s.x1 + x0,
            y1=s.y1 + y0,
            x2=s.x2 + x0,
            y2=s.y2 + y0,
            hw=s.hw,
            net_name=s.net_name,
        )
        for s in trace.traced_segments
    ]
    juncs = [
        TracedJunction(x=j.x + x0, y=j.y + y0, degree=j.degree, net_name=j.net_name, source=j.source)
        for j in trace.traced_junctions
    ]
    crosses = [
        TracedCrossing(x=c.x + x0, y=c.y + y0, h_net=c.h_net, v_net=c.v_net, source=c.source)
        for c in trace.traced_crossings
    ]
    touches: Dict[int, List[PinTouch]] = {}
    for c_idx, tlist in trace.comp_touches.items():
        touches[c_idx] = [
            PinTouch(
                x=t.x + x0,
                y=t.y + y0,
                net_name=t.net_name,
                port_name=t.port_name,
                side=t.side,
                dist=t.dist,
                from_keypoint=t.from_keypoint,
            )
            for t in tlist
        ]
    return GraphTraceResult(
        element_pin_nets=dict(trace.element_pin_nets),
        comp_touches=touches,
        traced_segments=segs,
        traced_junctions=juncs,
        traced_crossings=crosses,
        valid_gnd_elements=list(trace.valid_gnd_elements),
        comp_elements=list(trace.comp_elements),
        flag_to_net=dict(trace.flag_to_net),
        crossing_zones=[(zx + x0, zy + y0, rx, ry) for zx, zy, rx, ry in trace.crossing_zones],
        net_to_comp_indices={k: set(v) for k, v in trace.net_to_comp_indices.items()},
        two_pin_is_horiz=dict(trace.two_pin_is_horiz),
        repair_stats=dict(getattr(trace, "repair_stats", {}) or {}),
        dotted_counts=dict(getattr(trace, "dotted_counts", {}) or {}),
    )


def _localize_plus_marks(
    global_plus_marks: Sequence[Dict[str, Any]], x0: int, y0: int, tw: int, th: int
) -> List[Dict[str, Any]]:
    """Shift capacitor '+' marks near this tile into tile-local coordinates."""
    local_plus_marks: List[Dict[str, Any]] = []
    for pm in global_plus_marks:
        if not isinstance(pm, dict) or "x" not in pm or "y" not in pm:
            continue
        lx_p = float(pm["x"]) - x0
        ly_p = float(pm["y"]) - y0
        if -16.0 <= lx_p <= tw + 16.0 and -16.0 <= ly_p <= th + 16.0:
            lpm = dict(pm)
            lpm["x"] = lx_p
            lpm["y"] = ly_p
            bb_p = pm.get("bbox")
            if isinstance(bb_p, (list, tuple)) and len(bb_p) == 4:
                lpm["bbox"] = [
                    int(round(float(bb_p[0]) - x0)),
                    int(round(float(bb_p[1]) - y0)),
                    int(round(float(bb_p[2]))),
                    int(round(float(bb_p[3]))),
                ]
            local_plus_marks.append(lpm)
    return local_plus_marks


def _mask_tile_text(
    bg_tile: Any,
    local_toks: Sequence[AnnotatedTextToken],
    local_els: Sequence[DetectedElement],
    opts: CVOptions,
    stroke_w: float,
) -> Tuple[np.ndarray, int, int]:
    """Layer 2: erase OCR text while re-healing wires crossing the erased boxes.

    Returns (no_text_bin, healed_intersections, text_pixels_masked).
    """
    from ..layers import heal_wire_intersections_across_mask

    raw_no_text_bin = _mask_local_ocr_boxes(
        bg_tile.clean_binary,
        local_toks,
        local_els,
        min_wire_length=opts.min_wire_length,
        gray=bg_tile.clean_gray,
        stroke_w=stroke_w,
    )
    tile_text_mask = ((bg_tile.clean_binary > 0) & (raw_no_text_bin == 0)).astype(np.uint8) * 255
    no_text_bin, text_healed_cnt = heal_wire_intersections_across_mask(
        bg_tile.clean_binary,
        tile_text_mask,
        raw_no_text_bin,
        stroke_w=stroke_w,
        max_bridge_gap=max(20, int(round(stroke_w * 8.5))),
    )
    final_tile_text_px = int(np.count_nonzero((bg_tile.clean_binary > 0) & (no_text_bin == 0)))
    return no_text_bin, text_healed_cnt, final_tile_text_px


def _plus_mark_pixel_mask(local_plus_marks: Sequence[Dict[str, Any]], tw: int, th: int) -> np.ndarray:
    tile_plus_mask = np.zeros((th, tw), dtype=np.uint8)
    for lpm in local_plus_marks:
        bb_p = lpm.get("bbox")
        if isinstance(bb_p, (list, tuple)) and len(bb_p) == 4:
            px0 = max(0, int(bb_p[0]))
            py0 = max(0, int(bb_p[1]))
            px1 = min(tw, int(bb_p[0] + bb_p[2]))
            py1 = min(th, int(bb_p[1] + bb_p[3]))
        else:
            cx_i, cy_i = int(round(float(lpm["x"]))), int(round(float(lpm["y"])))
            rad_p = 7
            px0, py0 = max(0, cx_i - rad_p), max(0, cy_i - rad_p)
            px1, py1 = min(tw, cx_i + rad_p + 1), min(th, cy_i + rad_p + 1)
        if px1 > px0 and py1 > py0:
            tile_plus_mask[py0:py1, px0:px1] = 255
    return tile_plus_mask


def _mask_plus_marks(
    no_text_bin: np.ndarray,
    local_plus_marks: Sequence[Dict[str, Any]],
    local_juncs: List[Tuple[float, float, float]],
    local_cross: List[Tuple[float, float, float]],
    stroke_w: float,
    tw: int,
    th: int,
) -> Tuple[np.ndarray, List[Tuple[float, float, float]], List[Tuple[float, float, float]], int]:
    """Erase '+' mark pixels (healing grazing wires) and drop junctions/crossings on them."""
    from ..layers import heal_wire_intersections_across_mask

    suppressed = 0
    tile_plus_mask = _plus_mark_pixel_mask(local_plus_marks, tw, th)
    if np.any((no_text_bin > 0) & (tile_plus_mask > 0)):
        before_pm = no_text_bin.copy()
        erased_pm = before_pm.copy()
        erased_pm[tile_plus_mask > 0] = 0
        no_text_bin, _ = heal_wire_intersections_across_mask(
            before_pm,
            tile_plus_mask,
            erased_pm,
            stroke_w=stroke_w,
            max_bridge_gap=max(16, int(round(stroke_w * 7.0))),
        )
    try:
        from ..cap_polarity_detector import suppress_plus_mark_junctions

        local_juncs, local_cross, sup_loc = suppress_plus_mark_junctions(
            local_plus_marks,
            junctions=local_juncs,
            crossings=local_cross,
        )
        suppressed += int(sup_loc)
    except ImportError:
        pass
    return no_text_bin, local_juncs, local_cross, suppressed


def _localize_vision_ext_ports(
    global_vision_ext_ports: Sequence[Any], x0: int, y0: int, x1: int, y1: int
) -> List[Any]:
    """Shift YOLO ext_port detections inside this tile into tile-local VisionDetections."""
    local_vis_ports: List[Any] = []
    if not global_vision_ext_ports:
        return local_vis_ports
    from ...vision_model.schema import VisionDetection, VisionKeypoint

    for vd in global_vision_ext_ports:
        vx = float(getattr(vd, "cx", 0.0))
        vy = float(getattr(vd, "cy", 0.0))
        if not (x0 <= vx <= x1 and y0 <= vy <= y1):
            continue
        vbx, vby, vbw, vbh = getattr(vd, "bbox", (0, 0, 0, 0))
        vkpts = [
            VisionKeypoint(
                name=kp.name,
                x=float(kp.x) - x0,
                y=float(kp.y) - y0,
                conf=float(kp.conf),
            )
            for kp in (getattr(vd, "keypoints", None) or [])
        ]
        local_vis_ports.append(
            VisionDetection(
                class_id=int(getattr(vd, "class_id", 23)),
                comp_type="ext_port",
                bbox=(int(vbx - x0), int(vby - y0), int(vbw), int(vbh)),
                cx=vx - x0,
                cy=vy - y0,
                confidence=float(getattr(vd, "confidence", 0.0)),
                rotation="R0",
                keypoints=vkpts,
            )
        )
    return local_vis_ports


def _detect_tile_ext_ports(
    tile_gray: np.ndarray,
    binary: np.ndarray,
    bg_tile: Any,
    vg_local: VectorGraph,
    local_els: Sequence[DetectedElement],
    local_toks: Sequence[AnnotatedTextToken],
    local_flags: List[Dict[str, Any]],
    global_vision_ext_ports: Sequence[Any],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    core: Tuple[int, int, int, int],
) -> List[ExternalPort]:
    """Detect board-edge terminal posts in the tile's Keep-Core; appends their net flags to `local_flags`."""
    core_x0, core_y0, core_x1, core_y1 = core
    local_ext_ports: List[ExternalPort] = []
    local_vis_ports = _localize_vision_ext_ports(global_vision_ext_ports, x0, y0, x1, y1)
    raw_tile_ports = detect_external_edge_ports(
        tile_gray,
        binary,
        local_els,
        local_toks,
        vg=vg_local,
        dotted_mask=bg_tile.dotted_mask,
        border_tracks=bg_tile.dotted_tracks,
        vision_ext_ports=local_vis_ports,
        enable_local_ocr=False,
    )
    for p in raw_tile_ports:
        gx_p = float(p.x) + x0
        gy_p = float(p.y) + y0
        if not (core_x0 <= gx_p <= core_x1 and core_y0 <= gy_p <= core_y1):
            continue
        if p.kind == "boundary_wire":
            continue
        local_ext_ports.append(p)
        local_flags.append(p.to_net_flag_dict())
    return local_ext_ports


def _suppress_traced_plus_junctions(local_trace: GraphTraceResult, local_plus_marks: Sequence[Dict[str, Any]]) -> int:
    try:
        from ..cap_polarity_detector import suppress_plus_mark_junctions

        lt_j, lt_c, sup_post = suppress_plus_mark_junctions(
            local_plus_marks,
            junctions=local_trace.traced_junctions,
            crossings=local_trace.traced_crossings,
        )
        local_trace.traced_junctions = lt_j
        local_trace.traced_crossings = lt_c
        return int(sup_post)
    except ImportError:
        return 0


def _prune_corridor_segments(local_trace: GraphTraceResult, tw: int, th: int) -> None:
    """In component-free corridor tiles keep only long bus runs and edge-touching wires."""
    edge_m = 18.0
    kept_segs = []
    for s in local_trace.traced_segments:
        slen = math.hypot(s.x2 - s.x1, s.y2 - s.y1)
        touches_edge = (
            min(s.x1, s.x2) <= edge_m
            or max(s.x1, s.x2) >= tw - 1 - edge_m
            or min(s.y1, s.y2) <= edge_m
            or max(s.y1, s.y2) >= th - 1 - edge_m
        )
        if slen >= 36.0 or (touches_edge and slen >= 16.0):
            kept_segs.append(s)
    local_trace.traced_segments = kept_segs


def _globalize_ext_ports(local_ext_ports: Sequence[ExternalPort], x0: int, y0: int) -> List[ExternalPort]:
    return [
        ExternalPort(
            x=round(float(p.x) + x0, 1),
            y=round(float(p.y) + y0, 1),
            pin_number=p.pin_number,
            label_name=p.label_name,
            edge_side=p.edge_side,
            wire_dir=p.wire_dir,
            confidence=p.confidence,
            kind=p.kind,
            raw_text=p.raw_text,
            center_x=round(float(p.center_x) + x0, 1),
            center_y=round(float(p.center_y) + y0, 1),
            radius=p.radius,
        )
        for p in local_ext_ports
    ]


def _globalize_dotted_tracks(
    dotted_tracks: Sequence[Tuple[str, float, float, float]],
    x0: int,
    y0: int,
    core: Tuple[int, int, int, int],
) -> List[Tuple[str, float, float, float]]:
    """Shift dotted-outline tracks to global coords, keeping those touching the Keep-Core."""
    core_x0, core_y0, core_x1, core_y1 = core
    global_dotted_tracks: List[Tuple[str, float, float, float]] = []
    for orient_t, coord_t, s0_t, s1_t in dotted_tracks:
        if orient_t == "H":
            gy_t = float(coord_t) + y0
            gx0_t, gx1_t = float(s0_t) + x0, float(s1_t) + x0
            if core_y0 <= gy_t <= core_y1 and max(gx0_t, gx1_t) >= core_x0 and min(gx0_t, gx1_t) <= core_x1:
                global_dotted_tracks.append(("H", round(gy_t, 1), round(gx0_t, 1), round(gx1_t, 1)))
        elif orient_t == "V":
            gx_t = float(coord_t) + x0
            gy0_t, gy1_t = float(s0_t) + y0, float(s1_t) + y0
            if core_x0 <= gx_t <= core_x1 and max(gy0_t, gy1_t) >= core_y0 and min(gy0_t, gy1_t) <= core_y1:
                global_dotted_tracks.append(("V", round(gx_t, 1), round(gy0_t, 1), round(gy1_t, 1)))
    return global_dotted_tracks


def trace_tile_local(
    tile_gray: np.ndarray,
    *,
    tile_id: str,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    core_x0: int,
    core_y0: int,
    core_x1: int,
    core_y1: int,
    global_elements: Sequence[DetectedElement],
    global_junctions: Sequence[Tuple[float, float, float]],
    global_crossings: Sequence[Tuple[float, float, float]],
    global_ocr_tokens: Sequence[AnnotatedTextToken],
    global_net_flags: Sequence[Dict[str, Any]],
    opts: CVOptions,
    corridor_only: bool = False,
    precomputed_binary: Optional[np.ndarray] = None,
    global_plus_marks: Sequence[Dict[str, Any]] = (),
    global_vision_ext_ports: Sequence[Any] = (),
) -> TileTraceOutput:
    """
    Run local binarization, safe OCR text masking, capacitor '+' mark masking, and
    crossing-aware wire tracing on a single tile window, returning globalized trace
    segments, pin touches, and boundary portals.
    """
    from ..layers import extract_background_layer

    th, tw = tile_gray.shape[:2]
    core = (core_x0, core_y0, core_x1, core_y1)
    binary = precomputed_binary if precomputed_binary is not None else _binarize_tile_fast(tile_gray, opts)
    stroke_w = stroke_width(binary, hi=5.5)

    # Shift global inputs into tile-local coordinates
    local_els = [
        sel for el in global_elements
        if (sel := _shift_element_local(el, x0, y0, tw, th)) is not None
    ]
    local_toks = [_shift_token_local(tok, x0, y0) for tok in global_ocr_tokens]
    local_juncs = [(jx - x0, jy - y0, jc) for jx, jy, jc in global_junctions]
    local_cross = [(cx - x0, cy - y0, cc) for cx, cy, cc in global_crossings]
    local_flags = [
        {**nf, "cx": float(nf["cx"]) - x0, "cy": float(nf["cy"]) - y0}
        for nf in global_net_flags
    ]
    local_plus_marks = _localize_plus_marks(global_plus_marks, x0, y0, tw, th)

    # Layer 1 (background: dotted outlines) and Layer 2 (OCR text) masking
    bg_tile = extract_background_layer(tile_gray, binary, stroke_w=stroke_w)
    no_text_bin, text_healed_cnt, final_tile_text_px = _mask_tile_text(bg_tile, local_toks, local_els, opts, stroke_w)

    tile_plus_suppressed = 0
    if local_plus_marks:
        no_text_bin, local_juncs, local_cross, sup_pre = _mask_plus_marks(
            no_text_bin, local_plus_marks, local_juncs, local_cross, stroke_w, tw, th
        )
        tile_plus_suppressed += sup_pre

    vg_local = _build_fast_tile_vg(no_text_bin, stroke_w, local_els)

    local_ext_ports: List[ExternalPort] = []
    if not corridor_only:
        local_ext_ports = _detect_tile_ext_ports(
            tile_gray, binary, bg_tile, vg_local, local_els, local_toks, local_flags,
            global_vision_ext_ports, x0, y0, x1, y1, core,
        )

    local_trace = trace_pin_connectivity(
        no_text_bin=no_text_bin,
        vg=vg_local,
        elements=local_els,
        yolo_junctions=local_juncs,
        yolo_crossings=local_cross,
        net_flags=local_flags,
        ocr_tokens=local_toks,
        gray=bg_tile.clean_gray,
        external_ports=local_ext_ports,
        promote_boundary_ports=False,
        prune_unanchored_segments=False,
    )
    # Merge Layer 1 dotted-outline counts into trace metadata
    merged_tile_dd: Dict[str, int] = dict(bg_tile.counts_by_kind)
    for k_d, v_d in (getattr(local_trace, "dotted_counts", None) or {}).items():
        merged_tile_dd[k_d] = max(int(merged_tile_dd.get(k_d, 0)), int(v_d))
    local_trace.dotted_counts = merged_tile_dd

    if local_plus_marks:
        tile_plus_suppressed += _suppress_traced_plus_junctions(local_trace, local_plus_marks)

    if corridor_only and local_trace.traced_segments:
        _prune_corridor_segments(local_trace, tw, th)

    portals = extract_boundary_portals(
        local_trace,
        tile_x0=x0,
        tile_y0=y0,
        tile_w=tw,
        tile_h=th,
        tile_id=tile_id,
        core_box=core,
        edge_margin=14.0,
    )

    el_id_by_local_idx = [el.id for el in local_trace.comp_elements]
    return TileTraceOutput(
        tile_id=tile_id,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        core_x0=core_x0,
        core_y0=core_y0,
        core_x1=core_x1,
        core_y1=core_y1,
        trace=_globalize_tile_trace(local_trace, x0, y0),
        element_id_by_local_idx=el_id_by_local_idx,
        portals=portals,
        corridor_only=corridor_only,
        external_ports=_globalize_ext_ports(local_ext_ports, x0, y0),
        bg_healed_intersections=int(bg_tile.healed_intersections),
        text_healed_intersections=int(text_healed_cnt),
        dotted_pixels_masked=int(np.count_nonzero(bg_tile.dotted_mask)),
        text_pixels_masked=final_tile_text_px,
        dotted_tracks=_globalize_dotted_tracks(bg_tile.dotted_tracks, x0, y0, core),
        plus_junctions_suppressed=tile_plus_suppressed,
    )
