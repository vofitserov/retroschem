"""
Zero-HITL Autonomous Failure & Anomaly Miner for RetroSchem Self-Improvement.

Inspects any extraction result (`cv_res` + optional `erc_report` + optional
grayscale/BGR image) and detects & scores 6 concrete physics and cross-layer
failure / high-value replay signals without human-in-the-loop labeling:

  1. ERC Topology & Physics Violations:
     `UNCONNECTED_PIN`, `SHORTED_COMPONENT`, `DANGLING_WIRE` (plus
     `SHORTED_TRANSISTOR` / `FLOATING_NET` / Layer-4 dangling wire tips).
  2. Unlabeled Component Next to Unassigned OCR Token:
     `comp.refdes == ""` (`refdes_source == "none"`) with an unassigned
     domain or `other` OCR token within `85px` (high-value OCR/RefDes crop).
  3. Low-Confidence or Ambiguous Vision Detections:
     `0.25 <= confidence <= 0.60`, or `vision_alt_class` present
     (`polcap` vs `diode`, `res` vs `varres`, etc.).
  4. Capacitor `+` / Junction Collision Hard Negatives:
     Verified `plus_mark` where raw junctions/crossings had to be suppressed
     (`plus_junctions_suppressed > 0`).
  5. Rare-Class Discovery:
     Verified `varres`, `varcap`, `zener`, `opamp`/`opamp2`, `ic`, `transformer`
     detections valuable for balanced rare-class replay.
  6. Layer 2 <-> Layer 3 Count / Pairing Mismatch:
     Unusually high ratio of unused domain OCR tokens (`refdes`, `value`,
     `part_number`, `multi_refdes`).

Exports:
  - `analyze_extraction_anomalies(...)`
  - `extract_hard_crop_images(...)`
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Constants & Domain Sets
# ---------------------------------------------------------------------------

RARE_COMPONENT_CLASSES = frozenset({
    "varres",
    "varcap",
    "zener",
    "opamp",
    "opamp2",
    "ic",
    "transformer",
})

DOMAIN_OCR_ROLES = frozenset({
    "refdes",
    "value",
    "part_number",
    "multi_refdes",
})

DOMAIN_OCR_CATEGORIES = frozenset({
    "refdes",
    "nominal_value",
    "part_number",
    "transistor_code",
    "ic_code",
})

CRITICAL_ERC_CODES = frozenset({
    "UNCONNECTED_PIN",
    "SHORTED_COMPONENT",
    "DANGLING_WIRE",
    "SHORTED_TRANSISTOR",
})

UNLABELED_OCR_PROXIMITY_PX: float = 85.0
LOW_CONF_MIN: float = 0.25
LOW_CONF_MAX: float = 0.60
DEFAULT_TEACHER_THRESHOLD: float = 0.35
CRITICAL_CROP_SEVERITY: float = 0.72


# ---------------------------------------------------------------------------
# Internal Helpers (Duck-typed for Pydantic models & plain dicts)
# ---------------------------------------------------------------------------

def _get_attr(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _norm_comp_type(ctype: Optional[str]) -> str:
    raw = str(ctype or "").strip().lower()
    if raw == "opamp2":
        return "opamp"
    return raw


def _valid_bbox(bbox: Any) -> Optional[List[int]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x, y, w, h = [int(round(float(v))) for v in bbox]
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return [x, y, w, h]


def _bbox_edge_distance(b1: Sequence[float], b2: Sequence[float]) -> float:
    """Minimum Euclidean distance between two [x, y, w, h] axis-aligned boxes."""
    x1a, y1a, w1, h1 = float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3])
    x1b, y1b = x1a + w1, y1a + h1
    x2a, y2a, w2, h2 = float(b2[0]), float(b2[1]), float(b2[2]), float(b2[3])
    x2b, y2b = x2a + w2, y2a + h2
    dx = max(0.0, max(x2a - x1b, x1a - x2b))
    dy = max(0.0, max(y2a - y1b, y1a - y2b))
    return math.hypot(dx, dy)


def _union_bbox(b1: Sequence[int], b2: Sequence[int]) -> List[int]:
    x0 = min(int(b1[0]), int(b2[0]))
    y0 = min(int(b1[1]), int(b2[1]))
    x1 = max(int(b1[0]) + int(b1[2]), int(b2[0]) + int(b2[2]))
    y1 = max(int(b1[1]) + int(b1[3]), int(b2[1]) + int(b2[3]))
    return [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]


def _sanitize_id(value: str, fallback: str = "crop") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._-")
    return (cleaned or fallback)[:96]


def _extract_components(cv_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize components from SchematicModel, dict, or layers catalog."""
    sch = cv_res.get("schematic")
    raw_comps = _get_attr(sch, "components", None)
    if raw_comps is None and isinstance(cv_res.get("components"), list):
        raw_comps = cv_res.get("components")

    out: List[Dict[str, Any]] = []
    if raw_comps:
        for idx, comp in enumerate(raw_comps, start=1):
            cid = str(_get_attr(comp, "id", f"c{idx}"))
            ctype = str(_get_attr(comp, "type", "") or "").strip()
            refdes = str(_get_attr(comp, "refdes", "") or "").strip()
            value = str(_get_attr(comp, "value", "") or "").strip()
            part_number = str(_get_attr(comp, "part_number", "") or "").strip()
            conf = float(_get_attr(comp, "confidence", 1.0) or 0.0)
            ann = _get_attr(comp, "annotations", None)
            ann_dict = dict(ann) if isinstance(ann, dict) else {}
            bbox = _valid_bbox(_get_attr(comp, "source_bbox", None)) or _valid_bbox(ann_dict.get("bbox"))
            if bbox is None:
                # Fallback to schematic coords if source_bbox absent (synthetic unit test)
                sx = _get_attr(comp, "x", None)
                sy = _get_attr(comp, "y", None)
                if sx is not None and sy is not None:
                    bbox = [max(0, int(sx) - 20), max(0, int(sy) - 20), 40, 40]
            ref_src = str(ann_dict.get("refdes_source") or ("ocr" if refdes else "none")).strip().lower()
            out.append({
                "id": cid,
                "type": ctype,
                "norm_type": _norm_comp_type(ctype),
                "refdes": refdes,
                "refdes_source": ref_src,
                "value": value,
                "part_number": part_number,
                "confidence": conf,
                "bbox": bbox,
                "annotations": ann_dict,
                "x": _get_attr(comp, "x", None),
                "y": _get_attr(comp, "y", None),
            })
        return out

    # Fallback: read from meta.layers.catalog stage 3 if schematic omitted
    layers = (cv_res.get("meta") or {}).get("layers") or {}
    for stage in layers.get("catalog") or ():
        if isinstance(stage, dict) and stage.get("id") == "layer_components":
            raw_items = stage.get("items")
            comp_items = raw_items.get("components") if isinstance(raw_items, dict) else raw_items
            for idx, item in enumerate(comp_items or (), start=1):
                if not isinstance(item, dict):
                    continue
                refdes = str(item.get("refdes") or "").strip()
                out.append({
                    "id": str(item.get("id") or f"c{idx}"),
                    "type": str(item.get("type") or ""),
                    "norm_type": _norm_comp_type(item.get("type")),
                    "refdes": refdes,
                    "refdes_source": str(item.get("refdes_source") or ("ocr" if refdes else "none")).lower(),
                    "value": str(item.get("value") or "").strip(),
                    "part_number": str(item.get("part_number") or "").strip(),
                    "confidence": float(item.get("confidence", 1.0) or 0.0),
                    "bbox": _valid_bbox(item.get("bbox")),
                    "annotations": {},
                    "x": None,
                    "y": None,
                })
    return out


def _extract_ocr_tokens(cv_res: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Normalize Layer-2 OCR tokens from cv_res['ocr_tokens'] or layers catalog."""
    raw_top = cv_res.get("ocr_tokens")
    raw_cat = None
    layers = (cv_res.get("meta") or {}).get("layers") or {}
    for stage in layers.get("catalog") or ():
        if isinstance(stage, dict) and stage.get("id") == "layer_text":
            raw_cat = stage.get("items") or []
            break

    # Prefer rich layer_text catalog items (which preserve assigned_element_id & raw_text)
    # when top-level ocr_tokens is absent or matches the same token count without assigned_element_id.
    if raw_cat and (
        not raw_top
        or (
            len(raw_cat) == len(raw_top)
            and isinstance(raw_cat[0], dict)
            and "assigned_element_id" in raw_cat[0]
            and not (isinstance(raw_top[0], dict) and "assigned_element_id" in raw_top[0])
        )
    ):
        raw = raw_cat
    else:
        raw = raw_top or raw_cat or []

    tokens: List[Dict[str, Any]] = []
    for idx, tok in enumerate(raw or ()):
        text = str(_get_attr(tok, "text", "") or "").strip()
        raw_text = str(_get_attr(tok, "raw_text", None) or text).strip()
        role = str(_get_attr(tok, "kind", None) or _get_attr(tok, "role", "other") or "other").strip().lower()
        cat = str(_get_attr(tok, "category", "") or "").strip().lower()
        used_flag = _get_attr(tok, "used", None)
        assigned_id = _get_attr(tok, "assigned_element_id", None)
        used = bool(used_flag) if used_flag is not None else bool(assigned_id)
        bbox = _valid_bbox(_get_attr(tok, "bbox", None))
        score = float(_get_attr(tok, "score", 0.0) or 0.0)
        comp_hint = _get_attr(tok, "comp_hint", None)
        direction = str(_get_attr(tok, "direction", "H") or "H").strip().upper()
        tokens.append({
            "idx": idx,
            "text": text,
            "raw_text": raw_text,
            "role": role,
            "category": cat,
            "direction": direction,
            "used": used,
            "assigned_element_id": assigned_id,
            "bbox": bbox,
            "score": score,
            "comp_hint": str(comp_hint).lower() if comp_hint else None,
            "is_domain": (role in DOMAIN_OCR_ROLES) or (cat in DOMAIN_OCR_CATEGORIES),
        })
    return tokens


def _extract_erc_issues(cv_res: Dict[str, Any], erc_report: Optional[Any]) -> List[Dict[str, Any]]:
    """Normalize ERC issues from explicit `erc_report` or `cv_res['erc']`."""
    rep = erc_report if erc_report is not None else cv_res.get("erc")
    if rep is None:
        return []
    raw_issues = _get_attr(rep, "issues", None)
    if raw_issues is None and isinstance(rep, list):
        raw_issues = rep
    out: List[Dict[str, Any]] = []
    for iss in raw_issues or ():
        out.append({
            "id": str(_get_attr(iss, "id", "") or ""),
            "severity": str(_get_attr(iss, "severity", "warning") or "warning").lower(),
            "code": str(_get_attr(iss, "code", "") or "").upper(),
            "message": str(_get_attr(iss, "message", "") or ""),
            "component_id": _get_attr(iss, "component_id", None),
            "net_name": _get_attr(iss, "net_name", None),
            "x": _get_attr(iss, "x", None),
            "y": _get_attr(iss, "y", None),
        })
    return out


def _sch_point_to_img_bbox(
    sx: Optional[float],
    sy: Optional[float],
    image_transform: Optional[Dict[str, Any]],
    img_w: int,
    img_h: int,
    half_size: int = 36,
) -> Optional[List[int]]:
    """Project schematic-grid (x, y) back to source image pixel bbox when possible."""
    if sx is None or sy is None:
        return None
    if isinstance(image_transform, dict) and float(image_transform.get("scale", 0.0) or 0.0) > 0.0:
        scale = float(image_transform["scale"])
        ox = float(image_transform.get("offset_x", 0.0) or 0.0)
        oy = float(image_transform.get("offset_y", 0.0) or 0.0)
        px = int(round((float(sx) - ox) / scale))
        py = int(round((float(sy) - oy) / scale))
    else:
        px = int(round(float(sx)))
        py = int(round(float(sy)))
    x0 = max(0, min(max(0, img_w - 1), px - half_size)) if img_w > 0 else max(0, px - half_size)
    y0 = max(0, min(max(0, img_h - 1), py - half_size)) if img_h > 0 else max(0, py - half_size)
    bw = min(half_size * 2, max(16, img_w - x0)) if img_w > 0 else half_size * 2
    bh = min(half_size * 2, max(16, img_h - y0)) if img_h > 0 else half_size * 2
    return [x0, y0, int(bw), int(bh)]


def _extract_plus_marks(
    cv_res: Dict[str, Any],
    comps: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Gather all verified capacitor `+` marks and suppressed-junction count."""
    meta = cv_res.get("meta") or {}
    layers = meta.get("layers") or {}
    comp_layer_meta = layers.get("components") or {}
    suppressed = int(
        comp_layer_meta.get("plus_junctions_suppressed")
        or meta.get("plus_junctions_suppressed")
        or 0
    )

    marks: List[Dict[str, Any]] = []
    seen_keys: set = set()

    # Source 1: component annotations["plus_mark"]
    for c in comps:
        pm = (c.get("annotations") or {}).get("plus_mark")
        if not isinstance(pm, dict):
            continue
        bb = _valid_bbox(pm.get("bbox"))
        if bb is None and "x" in pm and "y" in pm:
            px, py = int(round(float(pm["x"]))), int(round(float(pm["y"])))
            bb = [max(0, px - 12), max(0, py - 12), 24, 24]
        if bb is None:
            continue
        key = (c["id"], bb[0] // 8, bb[1] // 8)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        marks.append({
            "component_id": c["id"],
            "comp_type": c["norm_type"] or "polcap",
            "refdes": c["refdes"],
            "value": c["value"],
            "comp_bbox": c["bbox"],
            "plus_bbox": bb,
            "x": float(pm.get("x", bb[0] + bb[2] * 0.5)),
            "y": float(pm.get("y", bb[1] + bb[3] * 0.5)),
            "side": str(pm.get("side") or (c.get("annotations") or {}).get("positive_terminal_side") or ""),
            "confidence": float(pm.get("confidence", 0.9) or 0.9),
        })

    # Source 2: meta.layers.catalog stage 3 plus_marks (if not already present)
    for stage in layers.get("catalog") or ():
        if isinstance(stage, dict) and stage.get("id") == "layer_components":
            raw_items = stage.get("items")
            pm_list = (
                raw_items.get("plus_marks")
                if isinstance(raw_items, dict) and raw_items.get("plus_marks")
                else stage.get("plus_marks")
            )
            for pm in pm_list or ():
                if not isinstance(pm, dict):
                    continue
                bb = _valid_bbox(pm.get("bbox"))
                if bb is None and "x" in pm and "y" in pm:
                    px, py = int(round(float(pm["x"]))), int(round(float(pm["y"])))
                    bb = [max(0, px - 12), max(0, py - 12), 24, 24]
                if bb is None:
                    continue
                cid = str(pm.get("comp_id") or pm.get("element_id") or "")
                key = (cid, bb[0] // 8, bb[1] // 8)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                marks.append({
                    "component_id": cid or None,
                    "comp_type": "polcap",
                    "refdes": str(pm.get("refdes") or "").strip(),
                    "value": "",
                    "comp_bbox": None,
                    "plus_bbox": bb,
                    "x": float(pm.get("x", bb[0] + bb[2] * 0.5)),
                    "y": float(pm.get("y", bb[1] + bb[3] * 0.5)),
                    "side": str(pm.get("side") or ""),
                    "confidence": float(pm.get("confidence", 0.9) or 0.9),
                })

    return marks, suppressed


# ---------------------------------------------------------------------------
# Public API 1: Analyze Extraction Anomalies
# ---------------------------------------------------------------------------

def analyze_extraction_anomalies(
    cv_res: Dict[str, Any],
    erc_report: Optional[Any] = None,
    *,
    source_id: str = "",
    tile_bbox: Optional[Tuple[int, int, int, int]] = None,
    image_gray: Optional[np.ndarray] = None,
    image_bgr: Optional[np.ndarray] = None,
    teacher_threshold: float = DEFAULT_TEACHER_THRESHOLD,
) -> Dict[str, Any]:
    """
    Zero-HITL automatic anomaly & failure mining on ANY extraction result.

    Detects and scores 6 concrete physics/cross-layer signals:
      1. ERC unconnected pins, shorted components, and dangling wires.
      2. Unlabeled components (`refdes == ""`, `refdes_source == "none"`)
         adjacent (<= 85px) to an unassigned OCR token.
      3. Low-confidence (`0.25 <= conf <= 0.60`) or ambiguous (`vision_alt_class`)
         Vision detections.
      4. Capacitor `+` / junction collision hard negatives (`plus_junctions_suppressed > 0`).
      5. Rare-class discoveries (`varres`, `varcap`, `zener`, `opamp`, `ic`, `transformer`).
      6. Layer 2 <-> Layer 3 unused domain OCR token mismatch.

    Returns a structured JSON-serializable report dict with `anomaly_score`,
    `needs_teacher`, `counts`, and ranked `hard_crops`.
    """
    meta = cv_res.get("meta") or {}
    sch = cv_res.get("schematic")
    image_transform = _get_attr(sch, "image_transform", None)

    img_w = int(meta.get("work_width") or meta.get("orig_width") or 0)
    img_h = int(meta.get("work_height") or meta.get("orig_height") or 0)
    if (img_w <= 0 or img_h <= 0) and image_gray is not None:
        img_h, img_w = image_gray.shape[:2]
    elif (img_w <= 0 or img_h <= 0) and image_bgr is not None:
        img_h, img_w = image_bgr.shape[:2]

    comps = _extract_components(cv_res)
    comp_by_id: Dict[str, Dict[str, Any]] = {c["id"]: c for c in comps}
    ocr_tokens = _extract_ocr_tokens(cv_res)
    erc_issues = _extract_erc_issues(cv_res, erc_report)
    plus_marks, plus_junc_suppressed = _extract_plus_marks(cv_res, comps)

    src_prefix = _sanitize_id(source_id or "tile", fallback="tile")
    hard_crops: List[Dict[str, Any]] = []
    seen_crop_keys: set = set()
    crop_seq = 0

    def _add_crop(
        *,
        kind: str,
        bbox: Optional[Sequence[int]],
        severity: float,
        component_id: Optional[str],
        comp_type: Optional[str],
        predicted_refdes: str,
        predicted_value: str,
        reason: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        nonlocal crop_seq
        bb = _valid_bbox(bbox)
        if bb is None:
            return
        dedup_key = (kind, component_id or "", bb[0] // 12, bb[1] // 12, bb[2] // 16, bb[3] // 16)
        if dedup_key in seen_crop_keys:
            return
        seen_crop_keys.add(dedup_key)
        crop_seq += 1
        entry: Dict[str, Any] = {
            "crop_id": f"{src_prefix}_{kind}_{crop_seq:03d}",
            "kind": kind,
            "bbox": bb,
            "severity": round(max(0.0, min(1.0, float(severity))), 3),
            "component_id": component_id,
            "comp_type": comp_type,
            "predicted_refdes": str(predicted_refdes or ""),
            "predicted_value": str(predicted_value or ""),
            "reason": str(reason),
        }
        if extra:
            entry.update(extra)
        hard_crops.append(entry)

    # ------------------------------------------------------------------
    # Signal 1: ERC unconnected pins, shorted components & dangling wires
    # ------------------------------------------------------------------
    unconnected_pin_count = 0
    shorted_comp_count = 0
    dangling_wire_count = 0
    floating_net_count = 0
    erc_error_count = 0

    for iss in erc_issues:
        code = iss["code"]
        if iss["severity"] == "error":
            erc_error_count += 1
        cid = iss.get("component_id")
        comp = comp_by_id.get(str(cid)) if cid else None
        if code == "UNCONNECTED_PIN":
            unconnected_pin_count += 1
            bbox = (
                comp["bbox"]
                if comp and comp.get("bbox")
                else _sch_point_to_img_bbox(iss.get("x"), iss.get("y"), image_transform, img_w, img_h)
            )
            _add_crop(
                kind="unconnected_pin",
                bbox=bbox,
                severity=0.88,
                component_id=comp["id"] if comp else (str(cid) if cid else None),
                comp_type=comp["norm_type"] if comp else None,
                predicted_refdes=comp["refdes"] if comp else "",
                predicted_value=comp["value"] if comp else "",
                reason=f"ERC UNCONNECTED_PIN: {iss['message'] or 'floating component pin'}",
            )
        elif code in ("SHORTED_COMPONENT", "SHORTED_TRANSISTOR"):
            shorted_comp_count += 1
            bbox = (
                comp["bbox"]
                if comp and comp.get("bbox")
                else _sch_point_to_img_bbox(iss.get("x"), iss.get("y"), image_transform, img_w, img_h)
            )
            _add_crop(
                kind="unconnected_pin",
                bbox=bbox,
                severity=0.90 if code == "SHORTED_TRANSISTOR" else 0.84,
                component_id=comp["id"] if comp else (str(cid) if cid else None),
                comp_type=comp["norm_type"] if comp else None,
                predicted_refdes=comp["refdes"] if comp else "",
                predicted_value=comp["value"] if comp else "",
                reason=f"ERC {code}: {iss['message'] or 'component terminals shorted to same net'}",
            )
        elif code == "DANGLING_WIRE":
            dangling_wire_count += 1
            bbox = _sch_point_to_img_bbox(iss.get("x"), iss.get("y"), image_transform, img_w, img_h)
            _add_crop(
                kind="unconnected_pin",
                bbox=bbox,
                severity=0.74,
                component_id=str(cid) if cid else None,
                comp_type=comp["norm_type"] if comp else None,
                predicted_refdes=comp["refdes"] if comp else "",
                predicted_value=comp["value"] if comp else "",
                reason=f"ERC DANGLING_WIRE: {iss['message'] or 'dangling wire endpoint'}",
            )
        elif code == "FLOATING_NET":
            floating_net_count += 1

    # Also incorporate Layer-4 dangling wire tips if reported
    lines_meta = ((meta.get("layers") or {}).get("lines") or {})
    dangling_tips_l4 = int(lines_meta.get("dangling_tips_remaining") or 0)
    dangling_wire_total = dangling_wire_count + dangling_tips_l4

    # ------------------------------------------------------------------
    # Signal 2: Unlabeled component next to unassigned OCR token (<=85px)
    # ------------------------------------------------------------------
    unassigned_ocr_candidates = [
        t for t in ocr_tokens
        if not t["used"]
        and t["bbox"] is not None
        and t["text"]
        and (t["is_domain"] or t["role"] == "other")
    ]
    unlabeled_near_ocr_count = 0
    unlabeled_total = 0
    covered_ocr_indices: set = set()

    for comp in comps:
        if comp["norm_type"] == "gnd":
            continue
        is_unlabeled = (not comp["refdes"]) and (comp["refdes_source"] in ("none", ""))
        if not is_unlabeled:
            continue
        unlabeled_total += 1
        cbb = comp["bbox"]
        if cbb is None:
            continue

        best_tok: Optional[Dict[str, Any]] = None
        best_dist = UNLABELED_OCR_PROXIMITY_PX + 1.0
        for tok in unassigned_ocr_candidates:
            d = _bbox_edge_distance(cbb, tok["bbox"])
            if d <= UNLABELED_OCR_PROXIMITY_PX:
                # Prefer domain tokens slightly over generic 'other' at equal distance
                rank_d = d - (12.0 if tok["is_domain"] else 0.0)
                best_rank = best_dist - (12.0 if (best_tok and best_tok["is_domain"]) else 0.0)
                if best_tok is None or rank_d < best_rank:
                    best_tok = tok
                    best_dist = d

        if best_tok is not None:
            unlabeled_near_ocr_count += 1
            covered_ocr_indices.add(best_tok["idx"])
            crop_bb = _union_bbox(cbb, best_tok["bbox"])
            sev = 0.84 if best_tok["is_domain"] else 0.74
            _add_crop(
                kind="ocr_refdes",
                bbox=crop_bb,
                severity=sev,
                component_id=comp["id"],
                comp_type=comp["norm_type"],
                predicted_refdes="",
                predicted_value=comp["value"],
                reason=(
                    f"Unlabeled {comp['norm_type']} (refdes_source=none) within "
                    f"{best_dist:.1f}px of unassigned OCR token '{best_tok['text']}' "
                    f"(role={best_tok['role']}, score={best_tok['score']:.2f})"
                ),
                extra={
                    "nearby_ocr_text": best_tok["text"],
                    "nearby_ocr_role": best_tok["role"],
                    "nearby_ocr_category": best_tok.get("category", ""),
                    "nearby_ocr_direction": best_tok.get("direction", "H"),
                    "nearby_ocr_score": round(float(best_tok.get("score", 0.0)), 4),
                    "nearby_ocr_bbox": best_tok["bbox"],
                    "nearby_ocr_distance_px": round(best_dist, 1),
                },
            )

    # Also harvest low-confidence assigned OCR tokens (high-recall OCR v2 edge cases:
    # degraded subscripts, vertical labels, low-contrast RefDes/values) for selective Teacher verification.
    low_conf_ocr_count = 0
    for tok in ocr_tokens:
        if not tok["used"] or not tok["is_domain"] or tok["bbox"] is None or not tok["text"]:
            continue
        t_score = float(tok.get("score", 1.0) or 0.0)
        if not (0.12 <= t_score < 0.65):
            continue
        low_conf_ocr_count += 1
        assigned_comp = comp_by_id.get(str(tok.get("assigned_element_id") or ""))
        crop_bb = (
            _union_bbox(assigned_comp["bbox"], tok["bbox"])
            if assigned_comp and assigned_comp.get("bbox")
            else tok["bbox"]
        )
        _add_crop(
            kind="ocr_refdes",
            bbox=crop_bb,
            severity=0.70 if tok["role"] == "refdes" else 0.62,
            component_id=assigned_comp["id"] if assigned_comp else tok.get("assigned_element_id"),
            comp_type=assigned_comp["norm_type"] if assigned_comp else tok.get("comp_hint"),
            predicted_refdes=assigned_comp["refdes"] if assigned_comp else (tok["text"] if tok["role"] == "refdes" else ""),
            predicted_value=assigned_comp["value"] if assigned_comp else (tok["text"] if tok["role"] == "value" else ""),
            reason=(
                f"Low-confidence assigned {tok['role']} OCR '{tok['text']}' "
                f"(score={t_score:.2f}, dir={tok.get('direction', 'H')})"
            ),
            extra={
                "nearby_ocr_text": tok["text"],
                "nearby_ocr_role": tok["role"],
                "nearby_ocr_category": tok.get("category", ""),
                "nearby_ocr_direction": tok.get("direction", "H"),
                "nearby_ocr_score": round(t_score, 4),
                "nearby_ocr_bbox": tok["bbox"],
            },
        )

    # ------------------------------------------------------------------
    # Signal 3: Low-confidence or ambiguous Vision detections
    # ------------------------------------------------------------------
    low_conf_count = 0
    ambiguous_class_count = 0

    for comp in comps:
        ann = comp.get("annotations") or {}
        conf = float(comp["confidence"])
        vconf = ann.get("vision_conf")
        effective_conf = min(conf, float(vconf)) if isinstance(vconf, (int, float)) else conf
        alt_cls = ann.get("vision_alt_class")
        alt_conf = ann.get("vision_alt_conf")
        diode_verdict = str(ann.get("pixel_diode_verdict") or "").lower()

        is_low_conf = LOW_CONF_MIN <= effective_conf <= LOW_CONF_MAX
        has_alt = bool(alt_cls)
        is_diode_ambig = (
            comp["norm_type"] in ("diode", "zener", "polcap")
            and diode_verdict == "ambiguous"
            and effective_conf <= 0.72
        )

        if is_low_conf:
            low_conf_count += 1
        if has_alt:
            ambiguous_class_count += 1

        if is_low_conf or has_alt or is_diode_ambig:
            reasons: List[str] = []
            sev = 0.65
            if has_alt:
                ac_str = f" ({float(alt_conf):.2f})" if isinstance(alt_conf, (int, float)) else ""
                reasons.append(f"vision_alt_class={alt_cls}{ac_str} vs {comp['norm_type']}")
                sev = max(sev, 0.82)
            if is_low_conf:
                reasons.append(f"low vision confidence={effective_conf:.2f} in [{LOW_CONF_MIN:.2f}, {LOW_CONF_MAX:.2f}]")
                # Lower confidence inside the band => higher severity
                sev = max(sev, 0.72 + 0.16 * max(0.0, (LOW_CONF_MAX - effective_conf) / (LOW_CONF_MAX - LOW_CONF_MIN)))
            if is_diode_ambig:
                reasons.append(f"pixel_diode_verdict=ambiguous on {comp['norm_type']} (conf={effective_conf:.2f})")
                sev = max(sev, 0.75)

            _add_crop(
                kind="symbol_ambiguous",
                bbox=comp["bbox"],
                severity=sev,
                component_id=comp["id"],
                comp_type=comp["norm_type"],
                predicted_refdes=comp["refdes"],
                predicted_value=comp["value"],
                reason="; ".join(reasons),
                extra={
                    "confidence": round(effective_conf, 4),
                    "vision_alt_class": str(alt_cls) if alt_cls else None,
                },
            )

    # ------------------------------------------------------------------
    # Signal 4: Capacitor `+` / Junction collision hard negatives
    # ------------------------------------------------------------------
    cap_plus_neg_count = 0
    if plus_junc_suppressed > 0:
        if plus_marks:
            for pm in plus_marks:
                cap_plus_neg_count += 1
                bb = (
                    _union_bbox(pm["comp_bbox"], pm["plus_bbox"])
                    if pm.get("comp_bbox") is not None
                    else pm["plus_bbox"]
                )
                _add_crop(
                    kind="cap_plus_neg",
                    bbox=bb,
                    severity=0.76,
                    component_id=pm.get("component_id"),
                    comp_type="cap_plus",
                    predicted_refdes=pm.get("refdes") or "",
                    predicted_value=pm.get("value") or "",
                    reason=(
                        f"Capacitor '+' mark (side={pm.get('side') or '?'}) collided with "
                        f"raw junction/crossing (plus_junctions_suppressed={plus_junc_suppressed})"
                    ),
                    extra={
                        "plus_bbox": pm["plus_bbox"],
                        "plus_side": pm.get("side") or "",
                        "plus_junctions_suppressed": plus_junc_suppressed,
                    },
                )
        else:
            # Suppression occurred even if per-mark coordinates weren't serialized
            cap_plus_neg_count = plus_junc_suppressed

    # ------------------------------------------------------------------
    # Signal 5: Rare-class discovery (valuable for rare-class replay)
    # ------------------------------------------------------------------
    rare_class_count = 0
    rare_by_class: Dict[str, int] = {}

    for comp in comps:
        if comp["type"].lower() in RARE_COMPONENT_CLASSES or comp["norm_type"] in RARE_COMPONENT_CLASSES:
            norm_t = comp["norm_type"]
            rare_class_count += 1
            rare_by_class[norm_t] = rare_by_class.get(norm_t, 0) + 1
            # Moderate severity: mined for replay, doesn't unilaterally trigger teacher unless ambiguous/high score
            _add_crop(
                kind="rare_class",
                bbox=comp["bbox"],
                severity=0.45,
                component_id=comp["id"],
                comp_type=norm_t,
                predicted_refdes=comp["refdes"],
                predicted_value=comp["value"],
                reason=(
                    f"Rare-class discovery: {norm_t} "
                    f"(refdes='{comp['refdes']}', value='{comp['value']}', conf={comp['confidence']:.2f})"
                ),
            )

    # ------------------------------------------------------------------
    # Signal 6: Layer 2 <-> Layer 3 count/pairing mismatch
    # ------------------------------------------------------------------
    domain_tokens = [t for t in ocr_tokens if t["is_domain"]]
    unused_domain_tokens = [t for t in domain_tokens if not t["used"]]
    total_domain_ocr = len(domain_tokens)
    unused_domain_ocr = len(unused_domain_tokens)
    unused_domain_ratio = (
        float(unused_domain_ocr) / float(total_domain_ocr)
        if total_domain_ocr > 0
        else 0.0
    )
    l2_l3_mismatch = (total_domain_ocr >= 3 and unused_domain_ratio >= 0.35)

    if l2_l3_mismatch:
        # Emit top unassigned domain OCR tokens not already covered by Signal 2
        extra_ocr_toks = sorted(
            [t for t in unused_domain_tokens if t["idx"] not in covered_ocr_indices and t["bbox"] is not None],
            key=lambda t: (-t["score"], t["role"] != "refdes"),
        )
        for tok in extra_ocr_toks[:6]:
            _add_crop(
                kind="ocr_refdes",
                bbox=tok["bbox"],
                severity=0.68 if tok["role"] in ("refdes", "part_number") else 0.58,
                component_id=None,
                comp_type=tok.get("comp_hint"),
                predicted_refdes=tok["text"] if tok["role"] == "refdes" else "",
                predicted_value=tok["text"] if tok["role"] == "value" else "",
                reason=(
                    f"Layer2<->Layer3 mismatch ({unused_domain_ocr}/{total_domain_ocr} = "
                    f"{unused_domain_ratio:.0%} unused domain OCR): unassigned {tok['role']} '{tok['text']}'"
                ),
                extra={
                    "nearby_ocr_text": tok["text"],
                    "nearby_ocr_role": tok["role"],
                    "nearby_ocr_bbox": tok["bbox"],
                },
            )

    # ------------------------------------------------------------------
    # Aggregate calibrated anomaly score in [0.0, 1.0]
    # ------------------------------------------------------------------
    n_comps = max(1, len(comps))

    # Weighted saturating components (0..1)
    s_erc = min(
        1.0,
        (
            0.30 * unconnected_pin_count
            + 0.32 * shorted_comp_count
            + 0.14 * dangling_wire_total
            + 0.05 * floating_net_count
        ) / max(1.0, math.sqrt(n_comps / 6.0)),
    )
    s_unlabeled_ocr = min(1.0, 0.28 * unlabeled_near_ocr_count)
    s_ambiguous = min(1.0, 0.22 * low_conf_count + 0.30 * ambiguous_class_count)
    s_cap_plus = min(1.0, 0.24 * plus_junc_suppressed)
    s_rare = min(1.0, 0.08 * rare_class_count)
    s_l2_l3 = (
        min(1.0, max(0.0, (unused_domain_ratio - 0.25) / 0.55))
        if total_domain_ocr >= 3
        else 0.0
    )

    # Combine smoothly using probabilistic union (noisy-OR) over failure channels
    # plus a modest rare-class discovery boost so failures dominate cleanly.
    failure_channels = [
        0.85 * s_erc,
        0.78 * s_unlabeled_ocr,
        0.75 * s_ambiguous,
        0.55 * s_cap_plus,
        0.50 * s_l2_l3,
    ]
    no_fail_prob = 1.0
    for ch in failure_channels:
        no_fail_prob *= (1.0 - max(0.0, min(0.99, ch)))
    raw_score = (1.0 - no_fail_prob) + 0.12 * s_rare
    anomaly_score = round(max(0.0, min(1.0, raw_score)), 4)

    # Sort hard crops descending by severity, then deterministic crop_id
    hard_crops.sort(key=lambda c: (-float(c["severity"]), str(c["crop_id"])))

    has_critical_crop = any(
        float(c["severity"]) >= CRITICAL_CROP_SEVERITY and c["kind"] != "rare_class"
        for c in hard_crops
    )
    needs_teacher = bool(anomaly_score >= float(teacher_threshold) or has_critical_crop)

    counts: Dict[str, Any] = {
        "components_total": len(comps),
        "erc_errors": erc_error_count,
        "unconnected_pins": unconnected_pin_count,
        "shorted_components": shorted_comp_count,
        "dangling_wires": dangling_wire_total,
        "floating_nets": floating_net_count,
        "unlabeled_components": unlabeled_total,
        "unlabeled_near_ocr": unlabeled_near_ocr_count,
        "low_conf_assigned_ocr": low_conf_ocr_count,
        "low_conf_detections": low_conf_count,
        "ambiguous_vision_detections": ambiguous_class_count,
        "cap_plus_marks": len(plus_marks),
        "plus_junctions_suppressed": plus_junc_suppressed,
        "cap_plus_hard_negatives": cap_plus_neg_count,
        "rare_class_count": rare_class_count,
        "rare_by_class": rare_by_class,
        "total_domain_ocr_tokens": total_domain_ocr,
        "unused_domain_ocr_tokens": unused_domain_ocr,
        "unused_domain_ocr_ratio": round(unused_domain_ratio, 4),
        "l2_l3_mismatch": l2_l3_mismatch,
        "hard_crops_total": len(hard_crops),
    }

    return {
        "source_id": str(source_id),
        "tile_bbox": list(tile_bbox) if tile_bbox is not None else None,
        "anomaly_score": anomaly_score,
        "needs_teacher": needs_teacher,
        "counts": counts,
        "hard_crops": hard_crops,
    }


# ---------------------------------------------------------------------------
# Public API 2: Extract Zoomed Hard-Crop Images + JSON Metadata
# ---------------------------------------------------------------------------

def extract_hard_crop_images(
    image: np.ndarray,
    hard_crops: Sequence[Dict[str, Any]],
    out_dir: Path,
    *,
    pad_px: int = 48,
    min_crop_size: int = 160,
) -> List[Dict[str, Any]]:
    """
    Save clean zoomed crops (PNG) + structured JSON metadata for every entry in
    `hard_crops`, suitable for selective Gemini Teacher verification or OCR
    dataset harvesting.

    Supports grayscale `(H, W)` and BGR `(H, W, 3)` numpy images.
    """
    if image is None or image.size == 0 or not hard_crops:
        return []

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ih, iw = image.shape[:2]
    pad = max(0, int(pad_px))
    min_sz = max(16, int(min_crop_size))

    saved: List[Dict[str, Any]] = []
    for idx, crop in enumerate(hard_crops, start=1):
        bb = _valid_bbox(crop.get("bbox"))
        if bb is None:
            continue
        bx, by, bw, bh = bb

        # Pad around target bbox, ensuring at least `min_crop_size` context when image allows
        cx = bx + 0.5 * bw
        cy = by + 0.5 * bh
        half_w = max(0.5 * bw + pad, 0.5 * min_sz)
        half_h = max(0.5 * bh + pad, 0.5 * min_sz)

        x0 = max(0, int(math.floor(cx - half_w)))
        y0 = max(0, int(math.floor(cy - half_h)))
        x1 = min(iw, int(math.ceil(cx + half_w)))
        y1 = min(ih, int(math.ceil(cy + half_h)))

        # Shift window back inside image if clipped near an edge so context stays full
        if (x1 - x0) < min_sz and iw >= min_sz:
            if x0 == 0:
                x1 = min(iw, min_sz)
            elif x1 == iw:
                x0 = max(0, iw - min_sz)
        if (y1 - y0) < min_sz and ih >= min_sz:
            if y0 == 0:
                y1 = min(ih, min_sz)
            elif y1 == ih:
                y0 = max(0, ih - min_sz)

        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        patch = image[y0:y1, x0:x1]
        if patch.size == 0:
            continue

        crop_id = _sanitize_id(crop.get("crop_id") or f"crop_{idx:03d}", fallback=f"crop_{idx:03d}")
        img_file = out_path / f"{crop_id}.png"
        meta_file = out_path / f"{crop_id}.json"

        ok = cv2.imwrite(str(img_file), patch)
        if not ok:
            continue

        local_bbox = [
            max(0, bx - x0),
            max(0, by - y0),
            min(x1 - x0 - max(0, bx - x0), bw),
            min(y1 - y0 - max(0, by - y0), bh),
        ]
        record: Dict[str, Any] = {
            **crop,
            "crop_id": crop_id,
            "crop_path": str(img_file),
            "meta_path": str(meta_file),
            "padded_bbox": [int(x0), int(y0), int(x1 - x0), int(y1 - y0)],
            "local_target_bbox": [int(v) for v in local_bbox],
            "crop_width": int(x1 - x0),
            "crop_height": int(y1 - y0),
            "source_image_size": [int(iw), int(ih)],
        }
        meta_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
        saved.append(record)

    return saved
