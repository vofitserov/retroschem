"""Step A/B helpers: vision results to global elements, OCR ghost filtering, polcap/diode OCR reconciliation."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..schema import AnnotatedTextToken, DetectedElement
from .common import _bbox_metrics


def _vision_result_to_global_elements(
    vision_res: Any,
    *,
    vision_conf_thresh: float = 0.28,
) -> Tuple[List[DetectedElement], List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    """
    Convert global stitched VisionResult into cross-class-NMS'd DetectedElements
    plus spatially deduplicated (x, y, conf) junctions and crossings in O(N) time.
    """
    from ...vision_model.fusion import TYPE_FAMILY
    from ...vision_model.tiler import merge_collinear_ic_detections

    raw_dets = list(getattr(vision_res, "detections", []) or [])
    filtered = []
    for det in raw_dets:
        # Class-23 external ports are fused with deterministic terminal posts + OCR per tile
        if det.comp_type == "ext_port":
            continue
        thr = vision_conf_thresh
        if det.comp_type in ("gnd", "antenna"):
            thr = max(vision_conf_thresh + 0.08, 0.36)
        elif det.comp_type == "ic":
            thr = max(vision_conf_thresh + 0.17, 0.45)
        if det.confidence >= thr:
            filtered.append(det)

    filtered = merge_collinear_ic_detections(filtered, 0, 0)

    # Prioritize unified transformers & ICs over fragments, then descending confidence
    filtered.sort(
        key=lambda d: (1 if d.comp_type in ("transformer", "ic") and d.confidence >= 0.35 else 0, d.confidence),
        reverse=True,
    )

    cell = 128
    kept_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    kept_dets: List[Any] = []
    alt_classes: List[Optional[Tuple[str, float]]] = []

    for det in filtered:
        dfam = TYPE_FAMILY.get(det.comp_type, det.comp_type)
        bx, by, bw, bh = det.bbox
        gx0, gx1 = int(bx // cell) - 1, int((bx + bw) // cell) + 1
        gy0, gy1 = int(by // cell) - 1, int((by + bh) // cell) + 1
        cand_idxs: Set[int] = set()
        for gy in range(gy0, gy1 + 1):
            for gx in range(gx0, gx1 + 1):
                cand_idxs.update(kept_grid.get((gx, gy), ()))

        suppressed = False
        for idx in cand_idxs:
            prev = kept_dets[idx]
            iou, contain, cdist = _bbox_metrics(det.bbox, prev.bbox)
            pfam = TYPE_FAMILY.get(prev.comp_type, prev.comp_type)
            max_dim = float(max(bw, bh, prev.bbox[2], prev.bbox[3], 1))

            if prev.comp_type == "transformer" and det.comp_type == "ind" and (contain >= 0.42 or iou >= 0.25):
                suppressed = True
                break

            if dfam == pfam and (iou >= 0.45 or contain >= 0.68 or cdist <= 0.32 * max_dim):
                if det.comp_type != prev.comp_type and alt_classes[idx] is None:
                    alt_classes[idx] = (det.comp_type, float(det.confidence))
                suppressed = True
                break

            if dfam != pfam:
                if det.confidence >= 0.58:
                    dup_cross = iou >= 0.80 and cdist <= 0.18 * max_dim
                else:
                    dup_cross = iou >= 0.58 or (contain >= 0.78 and cdist <= 0.30 * max_dim)
                if dup_cross:
                    if alt_classes[idx] is None:
                        alt_classes[idx] = (det.comp_type, float(det.confidence))
                    suppressed = True
                    break

        if not suppressed:
            new_idx = len(kept_dets)
            kept_dets.append(det)
            alt_classes.append(None)
            for gy in range(int(by // cell), int((by + bh) // cell) + 1):
                for gx in range(int(bx // cell), int((bx + bw) // cell) + 1):
                    kept_grid[(gx, gy)].append(new_idx)

    elements: List[DetectedElement] = []
    for i, (det, alt) in enumerate(zip(kept_dets, alt_classes), start=1):
        ports = det.to_ports(min_conf=0.20)
        ev: Dict[str, Any] = {
            "source": "vision",
            "vision_class": det.comp_type,
            "vision_conf": round(float(det.confidence), 4),
            "keypoint_count": len(getattr(det, "keypoints", []) or []),
            "vision_port_count": len(ports),
        }
        ann: Dict[str, Any] = {
            "source": "vision",
            "vision_conf": round(float(det.confidence), 4),
            "ports": [dict(p) for p in ports],
        }
        if alt is not None:
            ann["vision_alt_class"] = alt[0]
            ann["vision_alt_conf"] = round(float(alt[1]), 4)
        elements.append(
            DetectedElement(
                id=f"vis_{i}",
                comp_type=det.comp_type,
                bbox=tuple(int(v) for v in det.bbox),  # type: ignore[arg-type]
                cx=float(det.cx),
                cy=float(det.cy),
                rotation=det.rotation or "R0",
                confidence=float(det.confidence),
                ports=ports,
                vector_evidence=ev,
                annotations=ann,
            )
        )

    def _dedup_points(raw_pts: Sequence[Any], min_conf: float, r_merge: float = 12.0) -> List[Tuple[float, float, float]]:
        pts = sorted(
            [
                (float(p.x), float(p.y), float(getattr(p, "confidence", 1.0)))
                for p in (raw_pts or [])
                if float(getattr(p, "confidence", 1.0)) >= min_conf
            ],
            key=lambda t: t[2],
            reverse=True,
        )
        grid: Dict[Tuple[int, int], List[Tuple[float, float, float]]] = defaultdict(list)
        out: List[Tuple[float, float, float]] = []
        r2 = r_merge * r_merge
        csize = max(12.0, r_merge)
        for px, py, conf in pts:
            gx, gy = int(px // csize), int(py // csize)
            dup = False
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    for ox, oy, _ in grid.get((gx + dx, gy + dy), ()):
                        if (px - ox) ** 2 + (py - oy) ** 2 <= r2:
                            dup = True
                            break
                    if dup:
                        break
                if dup:
                    break
            if not dup:
                out.append((round(px, 2), round(py, 2), round(conf, 4)))
                grid[(gx, gy)].append((px, py, conf))
        return out

    juncs = _dedup_points(getattr(vision_res, "junctions", []) or [], min_conf=0.28, r_merge=12.0)
    crosses = _dedup_points(getattr(vision_res, "crossings", []) or [], min_conf=0.28, r_merge=12.0)
    return elements, juncs, crosses


# ---------------------------------------------------------------------------
# Step B Helpers: Spatial OCR Ghost Filtering & Diode/Polcap Disambiguation
# ---------------------------------------------------------------------------

def _filter_ocr_text_ghosts_spatial(
    elements: List[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> Tuple[List[DetectedElement], int]:
    """
    O(N) suppression of vision-only `ind`/`antenna` false positives sitting directly
    on bold OCR part numbers / values (mirrors fusion._is_ocr_text_ghost_vision_fp).
    """
    if not elements or not ocr_tokens:
        return elements, 0

    cell = 128
    tok_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    for tok in ocr_tokens:
        if tok.score < 0.42:
            continue
        tx, ty, tw, th = tok.bbox
        for gy in range(int(ty // cell), int((ty + th) // cell) + 1):
            for gx in range(int(tx // cell), int((tx + tw) // cell) + 1):
                tok_grid[(gx, gy)].append(tok)

    kept: List[DetectedElement] = []
    suppressed = 0
    for el in elements:
        if el.comp_type not in ("ind", "antenna"):
            kept.append(el)
            continue
        ex, ey, ew, eh = el.bbox
        el_area = float(max(1, ew * eh))
        is_ghost = False
        seen_toks: Set[int] = set()
        for gy in range(int(ey // cell), int((ey + eh) // cell) + 1):
            for gx in range(int(ex // cell), int((ex + ew) // cell) + 1):
                for tok in tok_grid.get((gx, gy), ()):
                    tid = id(tok)
                    if tid in seen_toks:
                        continue
                    seen_toks.add(tid)
                    tx, ty, tw, th = tok.bbox
                    ix0, iy0 = max(ex, tx), max(ey, ty)
                    ix1, iy1 = min(ex + ew, tx + tw), min(ey + eh, ty + th)
                    if ix1 <= ix0 or iy1 <= iy0:
                        continue
                    inter = float((ix1 - ix0) * (iy1 - iy0))
                    tok_area = float(max(1, tw * th))
                    det_cov = inter / el_area
                    min_cov = inter / min(el_area, tok_area)
                    tok_in = (ex - 4) <= tok.cx <= (ex + ew + 4) and (ey - 4) <= tok.cy <= (ey + eh + 4)
                    if el.comp_type == "ind":
                        if (det_cov >= 0.65 and tok.score >= 0.45) or (
                            el.confidence < 0.68 and tok.score >= 0.50 and ((min_cov >= 0.55 and det_cov >= 0.45) or (tok_in and min_cov >= 0.50 and det_cov >= 0.38))
                        ):
                            is_ghost = True
                            break
                    else:
                        if el.confidence < 0.75 and tok.score >= 0.50 and ((min_cov >= 0.55 and det_cov >= 0.35) or (tok_in and min_cov >= 0.48)):
                            is_ghost = True
                            break
                if is_ghost:
                    break
            if is_ghost:
                break
        if is_ghost:
            suppressed += 1
        else:
            kept.append(el)

    return kept, suppressed


def _reconcile_polcap_diode_spatial(
    elements: List[DetectedElement],
    ocr_tokens: Sequence[AnnotatedTextToken],
) -> None:
    """
    Spatially indexed O(N) version of fusion._reconcile_polcap_diode_with_ocr_before_assign
    to break ambiguity between compact hatched polcaps and solid diodes using nearby OCR.
    """
    if not elements or not ocr_tokens:
        return
    from ..ocr_annotator import classify_text_token

    def _el_tok_dist(el: DetectedElement, tok: AnnotatedTextToken) -> float:
        ex, ey, ew, eh = el.bbox
        tx, ty, tw, th = tok.bbox
        dx = max(0.0, ex - (tx + tw), tx - (ex + ew))
        dy = max(0.0, ey - (ty + th), ty - (ey + eh))
        return math.hypot(dx, dy)

    cell = 128
    polcap_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)
    diode_grid: Dict[Tuple[int, int], List[AnnotatedTextToken]] = defaultdict(list)

    for tok in ocr_tokens:
        if tok.score < 0.45:
            continue
        info = classify_text_token(tok.raw_text or tok.text)
        extra = info.get("extra") or {}
        key = (int(tok.cx // cell), int(tok.cy // cell))
        if (tok.role == "value" and (tok.comp_hint == "polcap" or extra.get("voltage_rating") or extra.get("recovered_micro_unit"))) or (
            tok.role == "refdes" and tok.comp_hint == "cap"
        ):
            polcap_grid[key].append(tok)
        elif tok.comp_hint in ("diode", "zener") and tok.role in ("refdes", "part_number"):
            diode_grid[key].append(tok)

    cap_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    dio_el_grid: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, el in enumerate(elements):
        k = (int(el.cx // cell), int(el.cy // cell))
        if el.comp_type in ("cap", "polcap"):
            cap_grid[k].append(idx)
        elif el.comp_type in ("diode", "zener"):
            dio_el_grid[k].append(idx)

    def _nearby(grid: Dict[Tuple[int, int], List[Any]], x: float, y: float) -> List[Any]:
        gx, gy = int(x // cell), int(y // cell)
        res = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                res.extend(grid.get((gx + dx, gy + dy), ()))
        return res

    for idx, el in enumerate(elements):
        vis_conf = float(el.annotations.get("vision_conf", el.confidence))
        if vis_conf >= 0.90:
            continue
        if el.comp_type in ("diode", "zener"):
            if el.annotations.get("pixel_verified_diode"):
                continue
            near_d_toks = _nearby(diode_grid, el.cx, el.cy)
            if min((_el_tok_dist(el, t) for t in near_d_toks), default=1e9) <= 52.0:
                continue
            near_p_toks = _nearby(polcap_grid, el.cx, el.cy)
            near_caps = [ci for ci in _nearby(cap_grid, el.cx, el.cy) if ci != idx]
            best_pol = None
            best_d = 64.0
            for t in near_p_toks:
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                other_cap_d = min((_el_tok_dist(elements[ci], t) for ci in near_caps), default=1e9)
                if d + 6.0 < other_cap_d:
                    best_d = d
                    best_pol = t
            if best_pol is not None:
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "polcap"
                cap_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)
        elif el.comp_type == "polcap":
            if el.annotations.get("pixel_diode_verdict") == "polcap":
                continue
            near_p_toks = _nearby(polcap_grid, el.cx, el.cy)
            if min((_el_tok_dist(el, t) for t in near_p_toks), default=1e9) <= 48.0:
                continue
            near_d_toks = _nearby(diode_grid, el.cx, el.cy)
            near_dios = [di for di in _nearby(dio_el_grid, el.cx, el.cy) if di != idx]
            best_dt = None
            best_d = 95.0 if vis_conf < 0.72 else 88.0
            for t in near_d_toks:
                if t.role != "part_number" and _el_tok_dist(el, t) >= 72.0:
                    continue
                d = _el_tok_dist(el, t)
                if d >= best_d:
                    continue
                other_d_d = min((_el_tok_dist(elements[di], t) for di in near_dios), default=1e9)
                if d + 6.0 < other_d_d:
                    best_d = d
                    best_dt = t
            if best_dt is not None:
                el.annotations.setdefault("type_refined_from", el.comp_type)
                el.comp_type = "zener" if best_dt.comp_hint == "zener" else "diode"
                dio_el_grid[(int(el.cx // cell), int(el.cy // cell))].append(idx)

