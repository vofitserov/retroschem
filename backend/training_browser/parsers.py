"""Standalone per-tile annotation parsers for the Training Data Browser.

Parses all five on-disk ground-truth schemas into uniform browser payloads:
  1. ``parse_yolo_pose_txt``: 26-class / 4-keypoint YOLO-pose ``.txt`` labels
  2. ``parse_gemini_annotation``: Gemini JSON annotations across ``multi_brand_tiles``
     (``0..1000``), ``gemini_ic_tiles`` (``0..1``), and ``tiles_1000_gt`` (``components``)
  3. ``parse_ocr_tokens_from_annotation``: OCR text boxes from ``tiles_1000_gt`` and
     ``gemini_ocr_dataset`` JSON annotations
  4. ``parse_yolo_text_txt``: 5-class YOLO-Text ``.txt`` labels
  5. ``parse_external_ports``: board-edge / terminal-post external port ground truth

Design invariant:
- Pure Python stdlib plus ``backend.common.dataset_registry`` and ``.editor._clamp01``
  ONLY — zero heavy ML/CV imports and zero filesystem I/O.

Algorithm stage: Training Data Browser (Annotation Parsers).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common.dataset_registry import TEXT_CLASS_ID_TO_NAME, clean_str
from .editor import _clamp01


def parse_yolo_pose_txt(
    raw_txt: str,
    width: int,
    height: int,
    id_to_class: Dict[int, str],
    class_pin_names: Dict[str, Tuple[str, ...]],
) -> List[Dict[str, Any]]:
    """Parse YOLO-pose `.txt` label lines into normalized and pixel box/keypoint dicts.

    Algorithm stage: Training Data Browser (Annotation Parsers).
    Inputs: raw_txt (str) whitespace-delimited YOLO-pose lines; width, height (int) tile
        dimensions in pixels; id_to_class (dict[int, str]) class ID map; class_pin_names
        (dict[str, tuple[str, ...]]) ordered pin names per class.
    Outputs: List of label dicts containing class_id, cls, normalized [0..1] bbox/center,
        px_bbox, and visible (vis > 0) normalized and pixel keypoints.
    """
    labels: List[Dict[str, Any]] = []
    if not raw_txt:
        return labels

    wf = float(max(0, width))
    hf = float(max(0, height))

    for line in raw_txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx = float(parts[1])
            cy = float(parts[2])
            bw = max(0.0, float(parts[3]))
            bh = max(0.0, float(parts[4]))
        except ValueError:
            continue

        cls_name = id_to_class.get(class_id, f"class_{class_id}")
        nx = _clamp01(cx - 0.5 * bw)
        ny = _clamp01(cy - 0.5 * bh)
        nw = min(1.0 - nx, bw)
        nh = min(1.0 - ny, bh)

        px_bbox = [
            round(nx * wf, 2),
            round(ny * hf, 2),
            round(nw * wf, 2),
            round(nh * hf, 2),
        ]

        pin_names = class_pin_names.get(cls_name, ())
        keypoints: List[Dict[str, Any]] = []
        px_keypoints: List[Dict[str, Any]] = []

        kpt_tokens = parts[5:]
        num_kpts = len(kpt_tokens) // 3
        for k_idx in range(num_kpts):
            try:
                kx = float(kpt_tokens[k_idx * 3])
                ky = float(kpt_tokens[k_idx * 3 + 1])
                kvis = int(round(float(kpt_tokens[k_idx * 3 + 2])))
            except ValueError:
                continue
            if kvis <= 0:
                continue
            kname = pin_names[k_idx] if k_idx < len(pin_names) else f"k{k_idx}"
            keypoints.append({
                "name": kname,
                "x": round(kx, 6),
                "y": round(ky, 6),
                "vis": kvis,
            })
            px_keypoints.append({
                "name": kname,
                "x": round(kx * wf, 2),
                "y": round(ky * hf, 2),
                "vis": kvis,
            })

        labels.append({
            "index": len(labels),
            "class_id": class_id,
            "cls": cls_name,
            "x": round(nx, 6),
            "y": round(ny, 6),
            "w": round(nw, 6),
            "h": round(nh, 6),
            "cx": round(cx, 6),
            "cy": round(cy, 6),
            "px_bbox": px_bbox,
            "keypoints": keypoints,
            "px_keypoints": px_keypoints,
        })

    return labels


def parse_gemini_annotation(
    data: Dict[str, Any],
    width: int,
    height: int,
) -> Tuple[List[Dict[str, Any]], str, Optional[Dict[str, int]]]:
    """Parse Gemini JSON annotation schemas into uniform component boxes and audit metadata.

    Algorithm stage: Training Data Browser (Annotation Parsers).
    Inputs: data (dict) parsed JSON from multi_brand_tiles (0..1000 xmin/ymin/xmax/ymax),
        gemini_ic_tiles (0..1 x0/y0/x1/y1), or tiles_1000_gt (components/bbox_norm);
        width, height (int) tile dimensions in pixels.
    Outputs: Tuple (gemini_objects, audit_summary, audit_stats) with normalized/pixel bboxes,
        refdes/value/part_number/pins, audit text, and optional pass-2 diff counts.
    """
    wf = float(max(0, width))
    hf = float(max(0, height))

    audit_summary = str(
        data.get("audit_summary")
        or data.get("summary")
        or data.get("tile_summary")
        or ""
    ).strip()
    if not audit_summary and isinstance(data.get("audit"), dict):
        audit_summary = str(
            data["audit"].get("audit_summary")
            or data["audit"].get("summary")
            or ""
        ).strip()

    audit_stats: Optional[Dict[str, int]] = None
    if any(k in data for k in ("added_count", "removed_count", "reclassified_count", "adjusted_count")):
        audit_stats = {
            "added_count": int(data.get("added_count") or 0),
            "removed_count": int(data.get("removed_count") or 0),
            "reclassified_count": int(data.get("reclassified_count") or 0),
            "adjusted_count": int(data.get("adjusted_count") or 0),
        }
    elif any(k in data for k in ("pass2_added", "pass2_removed", "pass2_updated")):
        audit_stats = {
            "added_count": int(data.get("pass2_added") or 0),
            "removed_count": int(data.get("pass2_removed") or 0),
            "reclassified_count": 0,
            "adjusted_count": int(data.get("pass2_updated") or 0),
        }

    objects_out: List[Dict[str, Any]] = []
    raw_objects = data.get("objects")
    if not isinstance(raw_objects, list):
        raw_objects = data.get("components")
    if not isinstance(raw_objects, list):
        return objects_out, audit_summary, audit_stats

    for obj in raw_objects:
        if not isinstance(obj, dict):
            continue
        nx0 = ny0 = nx1 = ny1 = None
        if all(k in obj for k in ("xmin", "ymin", "xmax", "ymax")):
            try:
                nx0 = float(obj["xmin"]) / 1000.0
                ny0 = float(obj["ymin"]) / 1000.0
                nx1 = float(obj["xmax"]) / 1000.0
                ny1 = float(obj["ymax"]) / 1000.0
            except (TypeError, ValueError):
                continue
        elif all(k in obj for k in ("x0", "y0", "x1", "y1")):
            try:
                nx0 = float(obj["x0"])
                ny0 = float(obj["y0"])
                nx1 = float(obj["x1"])
                ny1 = float(obj["y1"])
            except (TypeError, ValueError):
                continue
        elif isinstance(obj.get("bbox_norm"), list) and len(obj["bbox_norm"]) == 4:
            try:
                nx0 = float(obj["bbox_norm"][0])
                ny0 = float(obj["bbox_norm"][1])
                nx1 = float(obj["bbox_norm"][2])
                ny1 = float(obj["bbox_norm"][3])
            except (TypeError, ValueError):
                continue
        else:
            continue

        if nx1 < nx0:
            nx0, nx1 = nx1, nx0
        if ny1 < ny0:
            ny0, ny1 = ny1, ny0

        nx0 = _clamp01(nx0)
        ny0 = _clamp01(ny0)
        nx1 = _clamp01(nx1)
        ny1 = _clamp01(ny1)
        nw = max(0.0, nx1 - nx0)
        nh = max(0.0, ny1 - ny0)

        norm_bbox = [round(nx0, 6), round(ny0, 6), round(nw, 6), round(nh, 6)]
        px_bbox = [
            round(nx0 * wf, 2),
            round(ny0 * hf, 2),
            round(nw * wf, 2),
            round(nh * hf, 2),
        ]

        raw_pins = obj.get("pins") if "pins" in obj else obj.get("ports")
        pins: List[Any] = []
        if isinstance(raw_pins, list):
            for p in raw_pins:
                if isinstance(p, dict) and "x_norm" in p and "y_norm" in p and "x" not in p:
                    norm_p = dict(p)
                    norm_p["x"] = p["x_norm"]
                    norm_p["y"] = p["y_norm"]
                    pins.append(norm_p)
                else:
                    pins.append(p)

        refdes = clean_str(obj.get("refdes"))
        val = clean_str(obj.get("value"))
        if val is None and obj.get("label"):
            val = clean_str(obj.get("label"))

        objects_out.append({
            "index": len(objects_out),
            "cls": str(obj.get("cls") or obj.get("type") or "unknown").strip().lower(),
            "norm_bbox": norm_bbox,
            "px_bbox": px_bbox,
            "refdes": refdes,
            "value": val,
            "part_number": clean_str(obj.get("part_number")),
            "notes": clean_str(obj.get("notes")),
            "pins": pins,
        })

    return objects_out, audit_summary, audit_stats


def parse_ocr_tokens_from_annotation(
    data: Dict[str, Any],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Extract normalized and pixel OCR text tokens from JSON tile annotations.

    Algorithm stage: Training Data Browser (Annotation Parsers).
    Inputs: data (dict) JSON payload holding 'texts' (bbox_norm) or 'boxes' (pixel bbox or
        bbox_xyxy); width, height (int) tile dimensions in pixels.
    Outputs: List of OCR token dicts with text, category, orientation, subscript flag,
        owner_component_id, norm_bbox, and px_bbox.
    """
    wf = float(width) if width > 0 else 1.0
    hf = float(height) if height > 0 else 1.0
    out: List[Dict[str, Any]] = []

    raw_texts = data.get("texts")
    if not isinstance(raw_texts, list):
        raw_texts = data.get("boxes")
    if not isinstance(raw_texts, list):
        return out

    for t in raw_texts:
        if not isinstance(t, dict):
            continue
        nx = ny = nw = nh = None
        if isinstance(t.get("bbox_norm"), list) and len(t["bbox_norm"]) == 4:
            try:
                x0, y0, x1, y1 = (float(v) for v in t["bbox_norm"])
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                nx, ny = _clamp01(x0), _clamp01(y0)
                nw = max(0.0, _clamp01(x1) - nx)
                nh = max(0.0, _clamp01(y1) - ny)
            except (TypeError, ValueError):
                continue
        elif isinstance(t.get("bbox"), list) and len(t["bbox"]) == 4:
            try:
                px0, py0, pbw, pbh = (float(v) for v in t["bbox"])
                nx = _clamp01(px0 / wf)
                ny = _clamp01(py0 / hf)
                nw = min(1.0 - nx, max(0.0, pbw / wf))
                nh = min(1.0 - ny, max(0.0, pbh / hf))
            except (TypeError, ValueError):
                continue
        elif isinstance(t.get("bbox_xyxy"), list) and len(t["bbox_xyxy"]) == 4:
            try:
                px0, py0, px1, py1 = (float(v) for v in t["bbox_xyxy"])
                nx = _clamp01(px0 / wf)
                ny = _clamp01(py0 / hf)
                nw = max(0.0, _clamp01(px1 / wf) - nx)
                nh = max(0.0, _clamp01(py1 / hf) - ny)
            except (TypeError, ValueError):
                continue
        else:
            continue

        px_bbox = [
            round(nx * float(max(0, width)), 2),
            round(ny * float(max(0, height)), 2),
            round(nw * float(max(0, width)), 2),
            round(nh * float(max(0, height)), 2),
        ]
        norm_bbox = [round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)]
        text_str = str(t.get("text") or "").strip()
        orientation = str(t.get("orientation") or "H").strip().upper()
        category = str(t.get("category") or "other").strip().lower()
        out.append({
            "index": len(out),
            "text": text_str,
            "category": category,
            "orientation": orientation,
            "has_subscript": bool(t.get("has_subscript", False)),
            "owner_component_id": clean_str(t.get("owner_component_id")),
            "norm_bbox": norm_bbox,
            "px_bbox": px_bbox,
        })
    return out


def parse_yolo_text_txt(
    raw_txt: str,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Parse 5-class YOLO-Text `.txt` label lines into uniform OCR token records.

    Algorithm stage: Training Data Browser (Annotation Parsers).
    Inputs: raw_txt (str) whitespace-delimited `cls cx cy bw bh` lines; width, height (int)
        tile dimensions in pixels.
    Outputs: List of OCR token dicts with class-derived category, H/V orientation,
        has_subscript flag, norm_bbox, and px_bbox.
    """
    out: List[Dict[str, Any]] = []
    if not raw_txt:
        return out
    wf = float(max(0, width))
    hf = float(max(0, height))
    for line in raw_txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
            cx = float(parts[1])
            cy = float(parts[2])
            bw = max(0.0, float(parts[3]))
            bh = max(0.0, float(parts[4]))
        except ValueError:
            continue
        cname = TEXT_CLASS_ID_TO_NAME.get(cid, f"text_{cid}")
        nx = _clamp01(cx - 0.5 * bw)
        ny = _clamp01(cy - 0.5 * bh)
        nw = min(1.0 - nx, bw)
        nh = min(1.0 - ny, bh)
        out.append({
            "index": len(out),
            "text": cname,
            "category": cname,
            "orientation": "V" if cname.endswith("_V") else "H",
            "has_subscript": "_sub_" in cname,
            "owner_component_id": None,
            "norm_bbox": [round(nx, 6), round(ny, 6), round(nw, 6), round(nh, 6)],
            "px_bbox": [
                round(nx * wf, 2),
                round(ny * hf, 2),
                round(nw * wf, 2),
                round(nh * hf, 2),
            ],
        })
    return out


def parse_external_ports(
    ports_raw: Sequence[Any],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Parse raw external terminal port entries into uniform pixel and normalized dicts.

    Algorithm stage: Training Data Browser (Annotation Parsers).
    Inputs: ports_raw (Sequence) raw port dicts containing pixel (x, y) and optional label,
        pin_number, edge_side, kind, and radius; width, height (int) tile dimensions in px.
    Outputs: List of indexed port dicts with rounded pixel and [0..1] normalized coordinates.
    """
    wf = float(width) if width > 0 else 1.0
    hf = float(height) if height > 0 else 1.0
    out: List[Dict[str, Any]] = []
    for pt in ports_raw:
        if not isinstance(pt, dict):
            continue
        try:
            px = float(pt["x"])
            py = float(pt["y"])
        except (KeyError, TypeError, ValueError):
            continue
        label_name = str(pt.get("label_name") or pt.get("label") or "").strip()
        pin_number = clean_str(pt.get("pin_number"))
        edge_side = str(pt.get("edge_side") or "").strip()
        kind = str(pt.get("kind") or "terminal_post").strip()
        entry: Dict[str, Any] = {
            "index": len(out),
            "x": round(px, 2),
            "y": round(py, 2),
            "norm_x": round(_clamp01(px / wf), 6),
            "norm_y": round(_clamp01(py / hf), 6),
            "pin_number": pin_number,
            "label_name": label_name,
            "edge_side": edge_side,
            "kind": kind,
        }
        if "radius" in pt and pt["radius"] is not None:
            try:
                entry["radius"] = round(float(pt["radius"]), 2)
            except (TypeError, ValueError):
                pass
        out.append(entry)
    return out


# Backwards-compatible private aliases
_parse_yolo_pose_txt = parse_yolo_pose_txt
_parse_gemini_annotation = parse_gemini_annotation
_parse_ocr_tokens_from_annotation = parse_ocr_tokens_from_annotation
_parse_yolo_text_txt = parse_yolo_text_txt
_parse_external_ports = parse_external_ports

__all__ = [
    "_parse_external_ports",
    "_parse_gemini_annotation",
    "_parse_ocr_tokens_from_annotation",
    "_parse_yolo_pose_txt",
    "_parse_yolo_text_txt",
    "parse_external_ports",
    "parse_gemini_annotation",
    "parse_ocr_tokens_from_annotation",
    "parse_yolo_pose_txt",
    "parse_yolo_text_txt",
]
