"""Keep-Core cross-tile detection stitching, weighted box/keypoint fusion, and
non-circuit legend/title-block detection.

Dependencies: Python stdlib + numpy + ``backend.common.geometry`` +
``backend.vision_model.{schema, tile_geometry, tile_planner}``.
Never imports ``detector.py`` or ``tiler.py``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from backend.common.geometry import iou_xyxy
from backend.vision_model.schema import (
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from backend.vision_model.tile_geometry import (
    DetectorLike,
    LargeSheetTilePlan,
    TileWindow,
    infer_rotation_from_keypoints,
    is_unclipped_in_tile as _is_unclipped_in_tile,
    merge_adjacent_rects as _merge_adjacent_rects,
    merge_collinear_ic_detections,
    tile_centeredness as _tile_centeredness,
)
from backend.vision_model.tile_planner import _call_detector_crops

# 2-pin symmetric classes whose keypoints (p0, p1) may flip order between adjacent tiles.
# NOTE: `ind` is intentionally EXCLUDED because directed `p0 -> p1` encodes 4-way loop-bulge
# orientation (R0/R90/R180/R270) via the right-hand rule and also carries tap1/tap2 keypoints.
_SYMMETRIC_TWO_PIN_CLASSES = frozenset({"res", "cap"})

CRYSTAL_SUPPRESSED_TYPES: FrozenSet[str] = frozenset(
    {"cap", "polcap", "opamp", "opamp2", "ind"}
)


def _compute_iou_and_contain_matrices(
    boxes_xyxy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise `(iou_mat, contain_mat, areas)` for (N, 4) xyxy boxes."""
    n = len(boxes_xyxy)
    if n == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(boxes_xyxy[:, None, 0], boxes_xyxy[None, :, 0])
    y1 = np.maximum(boxes_xyxy[:, None, 1], boxes_xyxy[None, :, 1])
    x2 = np.minimum(boxes_xyxy[:, None, 2], boxes_xyxy[None, :, 2])
    y2 = np.minimum(boxes_xyxy[:, None, 3], boxes_xyxy[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    areas = np.maximum(
        1e-6,
        np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
        * np.maximum(0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]),
    )
    union = areas[:, None] + areas[None, :] - inter
    iou_mat = np.where(union > 1e-6, inter / union, 0.0)
    contain_mat = inter / np.minimum(areas[:, None], areas[None, :])
    return iou_mat, contain_mat, areas


def compute_crystal_cross_class_suppressed(
    comp_types: Sequence[str],
    scores: Sequence[float],
    boxes_xyxy: np.ndarray,
    *,
    iou_mat: Optional[np.ndarray] = None,
    contain_mat: Optional[np.ndarray] = None,
    areas: Optional[np.ndarray] = None,
) -> List[bool]:
    """
    Shared cross-class crystal conflict resolution used by `VisionDetector._postprocess_raw`,
    `tile_stitcher._stitch_component_candidates`, and raw-list fusion callers.

    Returns a boolean suppression mask aligned with `(comp_types, scores, boxes_xyxy)`:
      1. Confident `ic` (>= 0.35) suppresses overlapping lower-conf `crystal`
         (`contain >= 0.45` or `iou >= 0.25`).
      2. Higher-conf `cap`/`polcap` suppresses same-size lower-conf `crystal`
         (`area_cap > 0.55 * area_xtal` and (`iou >= 0.45` or `contain >= 0.68`)).
      3. Surviving confident `crystal` (>= 0.28) that strictly encloses a much smaller
         sub-box in `CRYSTAL_SUPPRESSED_TYPES` (`area_sub <= 0.55 * area_xtal`,
         `contain >= 0.65`, `score_xtal >= score_sub - 0.35`) suppresses that sub-box.
      4. Surviving confident `crystal` (>= 0.28) suppresses overlapping lower- or
         equal-conf detections in `CRYSTAL_SUPPRESSED_TYPES`
         (`iou >= 0.22` or `contain >= 0.55`).
    """
    n = len(comp_types)
    suppressed = [False] * n
    if n <= 1 or "crystal" not in comp_types:
        return suppressed

    if iou_mat is None or contain_mat is None or areas is None:
        iou_mat, contain_mat, areas = _compute_iou_and_contain_matrices(boxes_xyxy)

    for a in range(n):
        if comp_types[a] != "ic" or float(scores[a]) < 0.35:
            continue
        score_a = float(scores[a])
        for b in range(n):
            if a == b or suppressed[b] or comp_types[b] != "crystal":
                continue
            if float(scores[b]) < score_a and (
                contain_mat[a, b] >= 0.45 or iou_mat[a, b] >= 0.25
            ):
                suppressed[b] = True

    for a in range(n):
        if suppressed[a] or comp_types[a] not in ("cap", "polcap"):
            continue
        score_a = float(scores[a])
        for b in range(n):
            if a == b or suppressed[b] or comp_types[b] != "crystal":
                continue
            score_b = float(scores[b])
            if (
                (score_a > score_b or (score_a == score_b and score_b < 0.28))
                and areas[a] > 0.55 * areas[b]
                and (iou_mat[a, b] >= 0.45 or contain_mat[a, b] >= 0.68)
            ):
                suppressed[b] = True

    for x in range(n):
        if suppressed[x] or comp_types[x] != "crystal":
            continue
        score_x = float(scores[x])
        if score_x < 0.28:
            continue
        for p in range(n):
            if p == x or suppressed[p] or comp_types[p] not in CRYSTAL_SUPPRESSED_TYPES:
                continue
            score_p = float(scores[p])
            if (
                areas[p] <= 0.55 * areas[x]
                and contain_mat[x, p] >= 0.65
                and score_x >= score_p - 0.35
            ):
                suppressed[p] = True
                continue
            if score_x >= score_p and (
                iou_mat[x, p] >= 0.22 or contain_mat[x, p] >= 0.55
            ):
                suppressed[p] = True

    return suppressed


def suppress_crystal_cross_class_conflicts(
    detections: Sequence[VisionDetection],
) -> List[VisionDetection]:
    """Filter `VisionDetection` list using the shared crystal cross-class conflict rules."""
    if len(detections) <= 1 or not any(d.comp_type == "crystal" for d in detections):
        return list(detections)
    boxes_xyxy = np.array(
        [
            [
                float(d.bbox[0]),
                float(d.bbox[1]),
                float(d.bbox[0] + d.bbox[2]),
                float(d.bbox[1] + d.bbox[3]),
            ]
            for d in detections
        ],
        dtype=np.float32,
    )
    suppressed = compute_crystal_cross_class_suppressed(
        [d.comp_type for d in detections],
        [float(d.confidence) for d in detections],
        boxes_xyxy,
    )
    return [d for d, sup in zip(detections, suppressed) if not sup]


# ---------------------------------------------------------------------------
# Internal Candidate & Cluster Containers
# ---------------------------------------------------------------------------


@dataclass
class _TileDetectionCandidate:
    det: VisionDetection
    tile_id: str
    centeredness: float
    weight: float


@dataclass
class _TilePointCandidate:
    kind: str  # "junction", "crossing", or "cap_plus"
    x: float
    y: float
    confidence: float
    bbox: Tuple[int, int, int, int]
    tile_id: str
    centeredness: float


@dataclass
class _PointCluster:
    kind: str
    x_sum: float
    y_sum: float
    w_sum: float
    best_conf: float
    bbox: Tuple[int, int, int, int]
    tile_ids: set[str]


# ---------------------------------------------------------------------------
# Spatial Grid & Weighted Box / Keypoint Fusion Helpers
# ---------------------------------------------------------------------------


def _det_xyxy(det: VisionDetection) -> Tuple[float, float, float, float]:
    bx, by, bw, bh = det.bbox
    return (float(bx), float(by), float(bx + bw), float(by + bh))


def _grid_insert(
    grid: Dict[Tuple[int, int], List[int]],
    box: Tuple[float, float, float, float],
    idx: int,
    cell: float,
) -> None:
    for gy in range(int(box[1] // cell), int(box[3] // cell) + 1):
        for gx in range(int(box[0] // cell), int(box[2] // cell) + 1):
            grid[(gx, gy)].append(idx)


def _grid_neighbors(
    grid: Dict[Tuple[int, int], List[int]],
    box: Tuple[float, float, float, float],
    cell: float,
    pad: int = 0,
) -> set[int]:
    return {
        idx
        for gy in range(int(box[1] // cell) - pad, int(box[3] // cell) + pad + 1)
        for gx in range(int(box[0] // cell) - pad, int(box[2] // cell) + pad + 1)
        for idx in grid[(gx, gy)]
    }


def _align_keypoints_to_anchor(
    comp_type: str,
    anchor_kpts: Sequence[VisionKeypoint],
    cand_kpts: Sequence[VisionKeypoint],
) -> Dict[str, VisionKeypoint]:
    """Align a candidate detection's keypoints to the anchor's pin names (handling swapped
    p0/p1 on symmetric res/cap while keeping directed ``ind`` windings in exact named order)."""
    if comp_type in _SYMMETRIC_TWO_PIN_CLASSES and len(anchor_kpts) == 2 and len(cand_kpts) == 2:
        a0, a1 = anchor_kpts[0], anchor_kpts[1]
        c0, c1 = cand_kpts[0], cand_kpts[1]
        d_same = math.hypot(a0.x - c0.x, a0.y - c0.y) + math.hypot(a1.x - c1.x, a1.y - c1.y)
        d_swap = math.hypot(a0.x - c1.x, a0.y - c1.y) + math.hypot(a1.x - c0.x, a1.y - c0.y)
        return {a0.name: c1, a1.name: c0} if d_swap < d_same else {a0.name: c0, a1.name: c1}
    return {kp.name: kp for kp in cand_kpts}


def _fuse_detection_cluster(
    cluster: Sequence[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    *,
    coarse_only: bool = False,
) -> VisionDetection:
    """Merge overlapping same-class detections from adjacent tiles using
    confidence * centeredness weighted box (& optional keypoint) fusion."""
    anchor = cluster[0]
    if len(cluster) == 1:
        return anchor.det

    w_sum = sum(c.weight for c in cluster)
    if w_sum <= 1e-9:
        return anchor.det

    fx1 = float(np.clip(sum(c.weight * c.det.bbox[0] for c in cluster) / w_sum, 0.0, float(img_w)))
    fy1 = float(np.clip(sum(c.weight * c.det.bbox[1] for c in cluster) / w_sum, 0.0, float(img_h)))
    fx2 = float(
        np.clip(sum(c.weight * (c.det.bbox[0] + c.det.bbox[2]) for c in cluster) / w_sum, fx1 + 1.0, float(max(img_w, 1)))
    )
    fy2 = float(
        np.clip(sum(c.weight * (c.det.bbox[1] + c.det.bbox[3]) for c in cluster) / w_sum, fy1 + 1.0, float(max(img_h, 1)))
    )

    bx, by = int(round(fx1)), int(round(fy1))
    bw, bh = max(1, int(round(fx2 - fx1))), max(1, int(round(fy2 - fy1)))
    fused_bbox = (bx, by, bw, bh)
    cx, cy = 0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)
    best_conf = float(max(c.det.confidence for c in cluster))
    comp_type = anchor.det.comp_type
    best_alt_cls = ""
    best_alt_conf = 0.0
    for c in cluster:
        if c.det.alt_class and float(c.det.alt_conf) > best_alt_conf:
            best_alt_cls = c.det.alt_class
            best_alt_conf = float(c.det.alt_conf)

    if coarse_only:
        return VisionDetection(
            class_id=anchor.det.class_id,
            comp_type=comp_type,
            bbox=fused_bbox,
            cx=cx,
            cy=cy,
            confidence=best_conf,
            rotation="R0",
            keypoints=[],
            alt_class=best_alt_cls,
            alt_conf=best_alt_conf,
        )

    anchor_kpts = anchor.det.keypoints
    max_kp_dist = max(18.0, 0.40 * float(max(bw, bh)))
    aligned_members = [
        (c.weight, _align_keypoints_to_anchor(comp_type, anchor_kpts, c.det.keypoints)) for c in cluster
    ]

    fused_kpts: List[VisionKeypoint] = []
    for akp in anchor_kpts:
        kp_w_sum = kp_x_sum = kp_y_sum = 0.0
        kp_max_conf = akp.conf
        for member_w, kp_map in aligned_members:
            mkp = kp_map.get(akp.name)
            if mkp is None or mkp.conf < 0.25:
                continue
            if akp.conf >= 0.25 and math.hypot(mkp.x - akp.x, mkp.y - akp.y) > max_kp_dist:
                continue
            wt = member_w * mkp.conf
            kp_w_sum += wt
            kp_x_sum += wt * mkp.x
            kp_y_sum += wt * mkp.y
            kp_max_conf = max(kp_max_conf, mkp.conf)

        if kp_w_sum > 1e-9:
            fused_kpts.append(
                VisionKeypoint(
                    name=akp.name,
                    x=float(np.clip(kp_x_sum / kp_w_sum, 0.0, float(img_w))),
                    y=float(np.clip(kp_y_sum / kp_w_sum, 0.0, float(img_h))),
                    conf=float(kp_max_conf),
                )
            )
        else:
            fused_kpts.append(VisionKeypoint(name=akp.name, x=akp.x, y=akp.y, conf=akp.conf))

    return VisionDetection(
        class_id=anchor.det.class_id,
        comp_type=comp_type,
        bbox=fused_bbox,
        cx=cx,
        cy=cy,
        confidence=best_conf,
        rotation=infer_rotation_from_keypoints(comp_type, fused_kpts, fused_bbox),
        keypoints=fused_kpts,
        alt_class=best_alt_cls,
        alt_conf=best_alt_conf,
    )


def _fuse_same_class_candidates(
    candidates: List[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    same_class_iou: float,
    *,
    cell: float = 128.0,
    coarse_only: bool = False,
) -> List[Tuple[float, VisionDetection]]:
    """Pass 1: O(N) spatial-grid same-class cross-tile weighted box/keypoint fusion."""
    candidates.sort(key=lambda c: c.weight, reverse=True)
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    boxes_xyxy = [_det_xyxy(c.det) for c in candidates]
    for idx, box in enumerate(boxes_xyxy):
        _grid_insert(grid, box, idx, cell)

    consumed = [False] * len(candidates)
    fused_with_weight: List[Tuple[float, VisionDetection]] = []
    for i, anchor in enumerate(candidates):
        if consumed[i]:
            continue
        consumed[i] = True
        cluster: List[_TileDetectionCandidate] = [anchor]
        used_tiles = {anchor.tile_id}

        ax1, ay1, ax2, ay2 = boxes_xyxy[i]
        a_span = max(1.0, max(ax2 - ax1, ay2 - ay1))
        for j in sorted(_grid_neighbors(grid, boxes_xyxy[i], cell)):
            if j <= i or consumed[j]:
                continue
            other = candidates[j]
            if other.det.class_id != anchor.det.class_id or other.tile_id in used_tiles:
                continue
            iou = iou_xyxy(boxes_xyxy[i], boxes_xyxy[j])
            match = iou >= same_class_iou
            if not match and iou >= 0.18:
                ox1, oy1, ox2, oy2 = boxes_xyxy[j]
                o_span = max(1.0, max(ox2 - ox1, oy2 - oy1))
                match = math.hypot(anchor.det.cx - other.det.cx, anchor.det.cy - other.det.cy) <= 0.35 * min(a_span, o_span)
            if match:
                consumed[j] = True
                used_tiles.add(other.tile_id)
                cluster.append(other)

        fused_with_weight.append((anchor.weight, _fuse_detection_cluster(cluster, img_w, img_h, coarse_only=coarse_only)))
    return fused_with_weight


def _dedup_cross_class_detections(
    fused_with_weight: List[Tuple[float, VisionDetection]],
    cross_class_iou: float,
    cell: float = 128.0,
) -> Tuple[List[VisionDetection], List[Tuple[float, float, float, float]], Dict[Tuple[int, int], List[int]]]:
    """Pass 2: High-overlap cross-class deduplication keeping ext_port independent and recording runner-up alt_class."""
    fused_with_weight.sort(key=lambda pair: pair[0], reverse=True)
    final_dets: List[VisionDetection] = []
    final_boxes: List[Tuple[float, float, float, float]] = []
    final_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for _, det in fused_with_weight:
        box = _det_xyxy(det)
        is_ep = det.comp_type == "ext_port"
        suppressor: Optional[VisionDetection] = None
        for prev_idx in _grid_neighbors(final_grid, box, cell):
            prev_det = final_dets[prev_idx]
            if (prev_det.comp_type == "ext_port") != is_ep:
                continue
            if iou_xyxy(box, final_boxes[prev_idx]) >= cross_class_iou:
                suppressor = prev_det
                break
        if suppressor is not None:
            if (
                not is_ep
                and det.comp_type != suppressor.comp_type
                and float(det.confidence) > float(suppressor.alt_conf)
            ):
                suppressor.alt_class = det.comp_type
                suppressor.alt_conf = float(det.confidence)
            continue
        _grid_insert(final_grid, box, len(final_dets), cell)
        final_dets.append(det)
        final_boxes.append(box)
    return final_dets, final_boxes, final_grid


def _filter_uncovered_fallbacks(
    fallback_candidates: Sequence[_TileDetectionCandidate],
    final_dets: Sequence[VisionDetection],
    final_boxes: Sequence[Tuple[float, float, float, float]],
    final_grid: Dict[Tuple[int, int], List[int]],
    fallback_cover_iou: float,
    fallback_cover_dist_ratio: float,
    cell: float = 128.0,
) -> List[_TileDetectionCandidate]:
    """Pass 3: Select unclipped margin-zone detections not already covered by a primary."""
    uncovered: List[_TileDetectionCandidate] = []
    for fb in fallback_candidates:
        fb_box = _det_xyxy(fb.det)
        fb_span = max(1.0, float(max(fb.det.bbox[2], fb.det.bbox[3])))
        is_ep = fb.det.comp_type == "ext_port"
        covered = False
        for prev_idx in _grid_neighbors(final_grid, fb_box, cell, pad=1):
            prev_det = final_dets[prev_idx]
            if (prev_det.comp_type == "ext_port") != is_ep:
                continue
            if iou_xyxy(fb_box, final_boxes[prev_idx]) >= fallback_cover_iou:
                covered = True
                break
            prev_span = max(1.0, float(max(prev_det.bbox[2], prev_det.bbox[3])))
            if math.hypot(fb.det.cx - prev_det.cx, fb.det.cy - prev_det.cy) <= fallback_cover_dist_ratio * max(fb_span, prev_span):
                covered = True
                break
        if not covered:
            uncovered.append(fb)
    return uncovered


def _stitch_component_candidates(
    candidates: List[_TileDetectionCandidate],
    img_w: int,
    img_h: int,
    *,
    same_class_iou: float = 0.35,
    cross_class_iou: float = 0.72,
    fallback_candidates: Optional[List[_TileDetectionCandidate]] = None,
    fallback_cover_iou: float = 0.20,
    fallback_cover_dist_ratio: float = 0.40,
    coarse_only: bool = False,
    _run_collinear_ic_merge: bool = True,
    merge_ics_fn: Callable[..., List[VisionDetection]] = merge_collinear_ic_detections,
) -> List[VisionDetection]:
    """Deduplicate & fuse Keep-Core component detections across overlapping tiles
    in O(N) time using a spatial grid hash, rescuing uncovered margin detections
    and unifying co-linear split DIP IC fragments."""
    cell = 128.0
    final_dets: List[VisionDetection] = []
    final_boxes: List[Tuple[float, float, float, float]] = []
    final_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    if candidates:
        fused_with_weight = _fuse_same_class_candidates(
            candidates, img_w, img_h, same_class_iou, cell=cell, coarse_only=coarse_only
        )
        if len(fused_with_weight) > 1 and any(d.comp_type == "crystal" for _, d in fused_with_weight):
            f_boxes = np.array([_det_xyxy(d) for _, d in fused_with_weight], dtype=np.float32)
            sup_mask = compute_crystal_cross_class_suppressed(
                [d.comp_type for _, d in fused_with_weight],
                [float(d.confidence) for _, d in fused_with_weight],
                f_boxes,
            )
            fused_with_weight = [pair for pair, sup in zip(fused_with_weight, sup_mask) if not sup]
        final_dets, final_boxes, final_grid = _dedup_cross_class_detections(fused_with_weight, cross_class_iou, cell=cell)

    if fallback_candidates:
        uncovered = _filter_uncovered_fallbacks(
            fallback_candidates, final_dets, final_boxes, final_grid, fallback_cover_iou, fallback_cover_dist_ratio, cell=cell
        )
        if uncovered:
            final_dets.extend(
                _stitch_component_candidates(
                    uncovered,
                    img_w,
                    img_h,
                    same_class_iou=same_class_iou,
                    cross_class_iou=cross_class_iou,
                    fallback_candidates=None,
                    coarse_only=coarse_only,
                    _run_collinear_ic_merge=False,
                    merge_ics_fn=merge_ics_fn,
                )
            )
            final_dets = suppress_crystal_cross_class_conflicts(final_dets)

    return merge_ics_fn(final_dets, img_w, img_h) if _run_collinear_ic_merge else final_dets


# ---------------------------------------------------------------------------
# Auxiliary Point & IC-Pin Deduplication
# ---------------------------------------------------------------------------


def _cluster_tile_point_candidates(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> List[Tuple[str, float, float, float, Tuple[int, int, int, int]]]:
    """Deduplicate tile point candidates within ``radius_px`` using an O(N) spatial hash,
    performing weighted coordinate refinement for same-kind cross-tile duplicates."""
    if not candidates:
        return []

    candidates.sort(key=lambda c: (c.confidence, c.centeredness), reverse=True)
    r = max(1.0, float(radius_px))
    r2 = r * r

    accepted: List[_PointCluster] = []
    grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)

    for cand in candidates:
        gx, gy = int(math.floor(cand.x / r)), int(math.floor(cand.y / r))
        matched_idx: Optional[int] = None
        best_d2 = r2 + 1.0
        for ny in range(gy - 1, gy + 2):
            for nx in range(gx - 1, gx + 2):
                for idx in grid[(nx, ny)]:
                    entry = accepted[idx]
                    d2 = (cand.x - entry.x_sum / entry.w_sum) ** 2 + (cand.y - entry.y_sum / entry.w_sum) ** 2
                    if d2 <= r2 and d2 < best_d2:
                        best_d2, matched_idx = d2, idx

        if matched_idx is not None:
            entry = accepted[matched_idx]
            if entry.kind == cand.kind and cand.tile_id not in entry.tile_ids:
                wt = cand.confidence * (0.5 + 0.5 * cand.centeredness)
                entry.x_sum += wt * cand.x
                entry.y_sum += wt * cand.y
                entry.w_sum += wt
                entry.tile_ids.add(cand.tile_id)
            continue

        wt0 = max(1e-4, cand.confidence * (0.5 + 0.5 * cand.centeredness))
        grid[(gx, gy)].append(len(accepted))
        accepted.append(_PointCluster(cand.kind, wt0 * cand.x, wt0 * cand.y, wt0, cand.confidence, cand.bbox, {cand.tile_id}))

    return [(e.kind, e.x_sum / e.w_sum, e.y_sum / e.w_sum, e.best_conf, e.bbox) for e in accepted]


def _deduplicate_junctions_and_crossings(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> Tuple[List[VisionJunction], List[VisionCrossing]]:
    """Deduplicate junctions and crossings across overlapping tiles with mutual exclusivity."""
    junctions: List[VisionJunction] = []
    crossings: List[VisionCrossing] = []
    for kind, px, py, conf, bbox in _cluster_tile_point_candidates(candidates, radius_px=radius_px):
        if kind == "junction":
            junctions.append(VisionJunction(x=px, y=py, confidence=conf, bbox=bbox))
        else:
            crossings.append(VisionCrossing(x=px, y=py, confidence=conf, bbox=bbox))
    return junctions, crossings


def _deduplicate_cap_plus_marks(
    candidates: List[_TilePointCandidate],
    *,
    radius_px: float = 14.0,
) -> List[VisionCapPlus]:
    """Deduplicate capacitor '+' polarity marks independently of junctions/crossings."""
    return [
        VisionCapPlus(x=px, y=py, confidence=conf, bbox=bbox)
        for _, px, py, conf, bbox in _cluster_tile_point_candidates(candidates, radius_px=radius_px)
    ]


def _deduplicate_ic_pin_candidates(
    ic_pin_candidates: List[_TileDetectionCandidate],
    detector: DetectorLike,
) -> List[VisionDetection]:
    """Deduplicate global IC perimeter pin detections by pin-center distance and IoU."""
    if not ic_pin_candidates:
        return []
    ic_pin_candidates.sort(key=lambda c: c.weight, reverse=True)
    accepted_pts: List[Tuple[float, float]] = []
    ip_min_d2 = float(getattr(detector, "ic_pin_min_dist_px", 6.0)) ** 2
    ip_iou_thr = float(getattr(detector, "ic_pin_iou_threshold", 0.35))
    stitched: List[VisionDetection] = []
    for cand in ic_pin_candidates:
        d = cand.det
        pin_kp = next((kp for kp in d.keypoints if kp.name == "pin" and kp.conf >= 0.25), None)
        px_r, py_r = (pin_kp.x, pin_kp.y) if pin_kp is not None else (d.cx, d.cy)
        if any((px_r - ax) ** 2 + (py_r - ay) ** 2 < ip_min_d2 for ax, ay in accepted_pts):
            continue
        if any(iou_xyxy(d.bbox_xyxy, prev.bbox_xyxy) > ip_iou_thr for prev in stitched):
            continue
        accepted_pts.append((px_r, py_r))
        stitched.append(d)
    return stitched


# ---------------------------------------------------------------------------
# Per-Tile Inference Dispatch & Keep-Core Collection Helpers
# ---------------------------------------------------------------------------


def _empty_tiled_result(model_name: str, elapsed_ms: float, img_w: int, img_h: int) -> VisionResult:
    return VisionResult(
        detections=[],
        junctions=[],
        crossings=[],
        cap_plus_marks=[],
        ic_pins=[],
        model_name=model_name,
        inference_ms=elapsed_ms,
        image_width=img_w,
        image_height=img_h,
        tiled=True,
        postprocessed=True,
    )


def _run_detector_on_tiles(
    image: np.ndarray,
    detector: DetectorLike,
    active_windows: Sequence[TileWindow],
    *,
    batch_size: int,
    conf_threshold: Optional[float],
    junction_conf_threshold: Optional[float],
    crossing_conf_threshold: Optional[float],
    cap_plus_conf_threshold: Optional[float],
    ic_pin_conf_threshold: Optional[float] = None,
    iou_threshold: Optional[float] = None,
    jc_iou_threshold: Optional[float] = None,
) -> Optional[List[Optional[VisionResult]]]:
    """Slice active tile crops and run batched or per-tile detector inference."""
    crops = [image[w.y0 : w.y1, w.x0 : w.x1] for w in active_windows]
    kwargs: Dict[str, Any] = {
        "conf_threshold": conf_threshold,
        "junction_conf_threshold": junction_conf_threshold,
        "crossing_conf_threshold": crossing_conf_threshold,
        "iou_threshold": iou_threshold,
        "jc_iou_threshold": jc_iou_threshold,
    }
    if cap_plus_conf_threshold is not None:
        kwargs["cap_plus_conf_threshold"] = cap_plus_conf_threshold
    if ic_pin_conf_threshold is not None:
        kwargs["ic_pin_conf_threshold"] = ic_pin_conf_threshold
    return _call_detector_crops(detector, crops, batch_size=batch_size, **kwargs)


def _translate_detection(
    det: VisionDetection,
    ox: int,
    oy: int,
    img_w: int,
    img_h: int,
    *,
    include_keypoints: bool = True,
) -> VisionDetection:
    """Shift a tile-local ``VisionDetection`` into global native sheet coordinates."""
    bx, by, bw, bh = det.bbox
    global_kpts = (
        [
            VisionKeypoint(
                name=kp.name,
                x=float(np.clip(kp.x + ox, 0.0, float(img_w))),
                y=float(np.clip(kp.y + oy, 0.0, float(img_h))),
                conf=kp.conf,
            )
            for kp in det.keypoints
        ]
        if include_keypoints
        else []
    )
    return VisionDetection(
        class_id=det.class_id,
        comp_type=det.comp_type,
        bbox=(bx + ox, by + oy, bw, bh),
        cx=det.cx + ox,
        cy=det.cy + oy,
        confidence=det.confidence,
        rotation=det.rotation if include_keypoints else "R0",
        keypoints=global_kpts,
        alt_class=det.alt_class,
        alt_conf=det.alt_conf,
    )


def _collect_tile_component_candidates(
    win: TileWindow,
    res: VisionResult,
    active_windows: Sequence[TileWindow],
    img_w: int,
    img_h: int,
    comp_candidates: List[_TileDetectionCandidate],
    margin_fallback_candidates: List[_TileDetectionCandidate],
    *,
    margin_rescue_min_conf: float = 0.40,
    margin_edge_clearance: float = 12.0,
    coarse_only: bool = False,
) -> None:
    """Translate tile component detections to global coords and bucket into Keep-Core vs margin rescue."""
    ox, oy = win.x0, win.y0
    for det in res.detections:
        gcx, gcy = det.cx + ox, det.cy + oy
        in_core = win.contains_core(gcx, gcy)
        if not in_core:
            if det.confidence < margin_rescue_min_conf:
                continue
            bx, by, bw, bh = det.bbox
            gx0, gy0 = float(bx + ox), float(by + oy)
            if not _is_unclipped_in_tile(
                gx0, gy0, gx0 + float(bw), gy0 + float(bh), win, img_w, img_h, edge_clearance=margin_edge_clearance
            ):
                continue
            if not any(aw.contains_core(gcx, gcy) for aw in active_windows):
                continue

        global_det = _translate_detection(det, ox, oy, img_w, img_h, include_keypoints=not coarse_only)
        centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
        cand = _TileDetectionCandidate(global_det, win.tile_id, centered, det.confidence * (0.5 + 0.5 * centered))
        (comp_candidates if in_core else margin_fallback_candidates).append(cand)


def _collect_tile_aux_candidates(
    win: TileWindow,
    res: VisionResult,
    img_w: int,
    img_h: int,
    ic_pin_candidates: List[_TileDetectionCandidate],
    point_candidates: List[_TilePointCandidate],
    cap_plus_candidates: List[_TilePointCandidate],
) -> None:
    """Keep-Core filter & translate tile junctions, crossings, cap_plus marks, and IC pins."""
    ox, oy = win.x0, win.y0

    def _append_points(items: Sequence[Any], kind: str, target: List[_TilePointCandidate]) -> None:
        for pt in items:
            gx, gy = float(pt.x) + ox, float(pt.y) + oy
            if not win.contains_core(gx, gy):
                continue
            bx, by, bw, bh = pt.bbox
            conf = float(getattr(pt, "confidence", getattr(pt, "conf", 0.0)))
            target.append(
                _TilePointCandidate(kind, gx, gy, conf, (bx + ox, by + oy, bw, bh), win.tile_id, _tile_centeredness(gx, gy, win, img_w, img_h))
            )

    _append_points(res.junctions, "junction", point_candidates)
    _append_points(res.crossings, "crossing", point_candidates)
    _append_points(getattr(res, "cap_plus_marks", None) or (), "cap_plus", cap_plus_candidates)

    for ip_det in getattr(res, "ic_pins", None) or ():
        gcx, gcy = ip_det.cx + ox, ip_det.cy + oy
        if not win.contains_core(gcx, gcy):
            continue
        global_ip = _translate_detection(ip_det, ox, oy, img_w, img_h, include_keypoints=True)
        centered = _tile_centeredness(gcx, gcy, win, img_w, img_h)
        ic_pin_candidates.append(_TileDetectionCandidate(global_ip, win.tile_id, centered, ip_det.confidence * (0.5 + 0.5 * centered)))


def _stitch_tile_results(
    active_windows: Sequence[TileWindow],
    tile_results: Sequence[Optional[VisionResult]],
    detector: DetectorLike,
    img_w: int,
    img_h: int,
    model_name: str,
    elapsed_ms: float,
    *,
    jc_dedup_radius: float = 14.0,
    cap_plus_dedup_radius: Optional[float] = None,
    coarse_only: bool = False,
    merge_ics_fn: Callable[..., List[VisionDetection]] = merge_collinear_ic_detections,
) -> VisionResult:
    """Collect Keep-Core detections & auxiliary points across tile results and stitch into one ``VisionResult``."""
    comp_candidates: List[_TileDetectionCandidate] = []
    margin_fallback_candidates: List[_TileDetectionCandidate] = []
    ic_pin_candidates: List[_TileDetectionCandidate] = []
    point_candidates: List[_TilePointCandidate] = []
    cap_plus_candidates: List[_TilePointCandidate] = []

    for win, res in zip(active_windows, tile_results):
        if res is None:
            continue
        if not model_name and res.model_name:
            model_name = res.model_name
        _collect_tile_component_candidates(
            win, res, active_windows, img_w, img_h, comp_candidates, margin_fallback_candidates, coarse_only=coarse_only
        )
        if not coarse_only:
            _collect_tile_aux_candidates(
                win, res, img_w, img_h, ic_pin_candidates, point_candidates, cap_plus_candidates
            )

    stitched_detections = _stitch_component_candidates(
        comp_candidates,
        img_w,
        img_h,
        same_class_iou=0.35,
        cross_class_iou=float(getattr(detector, "cross_class_iou_threshold", 0.72)),
        fallback_candidates=margin_fallback_candidates,
        coarse_only=coarse_only,
        merge_ics_fn=merge_ics_fn,
    )

    if coarse_only:
        stitched_junctions: List[VisionJunction] = []
        stitched_crossings: List[VisionCrossing] = []
        stitched_cap_plus: List[VisionCapPlus] = []
        stitched_ic_pins: List[VisionDetection] = []
    else:
        stitched_junctions, stitched_crossings = _deduplicate_junctions_and_crossings(
            point_candidates, radius_px=jc_dedup_radius
        )
        cp_radius = float(jc_dedup_radius if cap_plus_dedup_radius is None else cap_plus_dedup_radius)
        stitched_cap_plus = _deduplicate_cap_plus_marks(cap_plus_candidates, radius_px=cp_radius)
        stitched_ic_pins = _deduplicate_ic_pin_candidates(ic_pin_candidates, detector)

    return VisionResult(
        detections=stitched_detections,
        junctions=stitched_junctions,
        crossings=stitched_crossings,
        cap_plus_marks=stitched_cap_plus,
        ic_pins=stitched_ic_pins,
        model_name=model_name,
        inference_ms=elapsed_ms,
        image_width=img_w,
        image_height=img_h,
        tiled=True,
        postprocessed=True,
    )


# ---------------------------------------------------------------------------
# Non-circuit block detection (title blocks, switch/legend tables)
# ---------------------------------------------------------------------------


def detect_non_circuit_blocks(
    plan: LargeSheetTilePlan,
    vision_res: VisionResult,
    *,
    min_ink_density: Optional[float] = None,
    component_pad_px: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """Identify high-ink active tiles/regions containing 0 detected components
    (e.g. title blocks, switch legend tables, resistor notes blocks) so local OCR
    skips them and never floods schematic annotation with legend text."""
    active_wins = plan.active_windows
    if not active_wins:
        return []

    if min_ink_density is None:
        med_ink = float(np.median([w.ink_density for w in active_wins]))
        ink_thr = max(0.03, min(0.055, 0.20 * med_ink))
    else:
        ink_thr = float(min_ink_density)

    pad = (
        max(24, int(round(max(40.0, plan.estimated_symbol_px) * 0.55)))
        if component_pad_px is None
        else max(0, int(component_pad_px))
    )

    det_boxes = [
        (float(d.bbox[0]), float(d.bbox[1]), float(d.bbox[0] + d.bbox[2]), float(d.bbox[1] + d.bbox[3]), d.cx, d.cy)
        for d in vision_res.detections
    ]

    raw_blocks: List[Tuple[int, int, int, int]] = []
    for win in active_wins:
        if win.ink_density < ink_thr:
            continue

        cx0, cy0, cx1, cy1 = win.core_x0, win.core_y0, win.core_x1, win.core_y1
        if any(
            (cx0 <= dcx <= cx1 and cy0 <= dcy <= cy1) or (dx0 < cx1 and dx1 > cx0 and dy0 < cy1 and dy1 > cy0)
            for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes
        ):
            continue

        # Trim block edges slightly away from any component lying right outside the core
        # so nearby component RefDes/value labels are never masked out.
        rx0, ry0, rx1, ry1 = cx0, cy0, cx1, cy1
        if pad > 0:
            for dx0, dy0, dx1, dy1, dcx, dcy in det_boxes:
                ex0, ey0, ex1, ey1 = dx0 - pad, dy0 - pad, dx1 + pad, dy1 + pad
                if ex0 >= rx1 or ex1 <= rx0 or ey0 >= ry1 or ey1 <= ry0:
                    continue
                if dcx < rx0:
                    rx0 = max(rx0, int(math.ceil(ex1)))
                elif dcx > rx1:
                    rx1 = min(rx1, int(math.floor(ex0)))
                elif dcy < ry0:
                    ry0 = max(ry0, int(math.ceil(ey1)))
                elif dcy > ry1:
                    ry1 = min(ry1, int(math.floor(ey0)))

        if (rx1 - rx0) >= 64 and (ry1 - ry0) >= 64:
            raw_blocks.append((rx0, ry0, rx1, ry1))

    return _merge_adjacent_rects(raw_blocks, gap_px=32)


__all__ = [
    "CRYSTAL_SUPPRESSED_TYPES",
    "_PointCluster",
    "_SYMMETRIC_TWO_PIN_CLASSES",
    "_TileDetectionCandidate",
    "_TilePointCandidate",
    "_align_keypoints_to_anchor",
    "_cluster_tile_point_candidates",
    "_collect_tile_aux_candidates",
    "_collect_tile_component_candidates",
    "_compute_iou_and_contain_matrices",
    "_dedup_cross_class_detections",
    "_deduplicate_cap_plus_marks",
    "_deduplicate_ic_pin_candidates",
    "_deduplicate_junctions_and_crossings",
    "_empty_tiled_result",
    "compute_crystal_cross_class_suppressed",
    "suppress_crystal_cross_class_conflicts",
    "_filter_uncovered_fallbacks",
    "_fuse_detection_cluster",
    "_fuse_same_class_candidates",
    "_run_detector_on_tiles",
    "_stitch_component_candidates",
    "_stitch_tile_results",
    "_translate_detection",
    "detect_non_circuit_blocks",
]
