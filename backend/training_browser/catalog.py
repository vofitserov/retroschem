"""
Lazy-loaded Unified Training Data Browser catalog: dataset/brand/split discovery,
on-demand per-tile hydration, summary aggregation, filtering, pagination, and
item detail assembly.

Design invariants:
- Pure Python stdlib at module import time (plus lightweight `.errors`, `.editor`,
  and `.images`). NEVER scans disk, reads manifests/images, or imports
  `training.*` / `cv2` / `numpy` / `backend.vision_model` at import or startup.
- Lazily loads `training/catalog.json` on the first request under a thread-safe
  double-checked lock (~50ms cold for 5,300+ tiles), hydrating full per-tile
  boxes/keypoints/OCR tokens on demand.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

from .editor import (
    _backup_path_for,
    _clamp01,
    _clean_str,
    persist_item_labels,
    restore_item_backups,
    validate_save_payload,
)
from .errors import (
    InvalidItemIdError,
    InvalidLabelDataError,
    TrainingItemNotFoundError,
)
from .images import (
    _DEFAULT_WEIGHTS_DIR,
    TileImageCache,
    _read_image_dimensions_header,
    normalize_image_variant,
    resolve_variant_image_path,
)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_TRAINING_ROOT = _BACKEND_DIR.parent / "training"

_DATASET_META: Dict[str, Dict[str, Any]] = {
    # --- Real-schematic datasets (origin="real") ---
    "tiles_1000_gt": {
        "name": "1,000-Tile Audited GT",
        "origin": "real",
        "task": "pose",
        "rel_dir": "sources/tile_labels",
        "editable": True,
        "description": (
            "1,000 overlapping IC-safe tiles across all 14 vintage Pioneer, Yamaha, and Toshiba "
            "schematics with 2-pass Gemini audits, zoom verification, 26-class YOLO-pose labels, "
            "OCR text tokens, and net connectivity (900 train / 80 val / 20 held-out eval)."
        ),
    },
    "multi_brand_tiles": {
        "name": "Multi-Brand Real Tiles",
        "origin": "real",
        "task": "pose",
        "editable": True,
        "description": (
            "Real vintage receiver schematic tiles across Pioneer SX-550, Yamaha CR-620, "
            "and Toshiba SA-725 with two-pass Gemini audits & distilled YOLO-pose labels."
        ),
    },
    "gemini_ocr_dataset": {
        "name": "Gemini OCR Ground Truth",
        "origin": "real",
        "task": "ocr",
        "rel_dir": "sources/ocr_labels",
        "editable": False,
        "description": (
            "Exhaustive two-pass Gemini OCR token boxes, horizontal/vertical orientations, "
            "subscripts, and transcriptions across Pioneer, Yamaha & Toshiba tiles (plus 2 Gemini IC tiles)."
        ),
    },
    "external_port_examples": {
        "name": "External Port Examples",
        "origin": "real",
        "task": "external_ports",
        "rel_dir": "benchmarks/external_ports",
        "editable": True,
        "description": (
            "Curated real-schematic board-edge & dash-dot module terminal post ground truth "
            "across Pioneer, Toshiba, and Yamaha."
        ),
    },
    "self_improve_staging": {
        "name": "Self-Improve Harvested Real",
        "origin": "real",
        "task": "pose",
        "rel_dir": "staging",
        "editable": True,
        "description": (
            "Teacher-verified real tiles and mined sheet-margin/connector hard negatives "
            "staged by the autonomous self-improvement loop."
        ),
    },
    # --- Synthetically generated datasets (origin="synthetic") ---
    "gemini_ic_tiles": {
        "name": "Gemini Synthetic IC Tiles",
        "origin": "synthetic",
        "task": "pose",
        "rel_dir": "sources/synth_ic_tiles",
        "editable": True,
        "description": (
            "Gemini AI-generated DIP/SIP multi-pin IC schematic tiles with Gemini JSON object "
            "annotations and distilled YOLO-pose labels."
        ),
    },
    "synth_pose_circuits": {
        "name": "Synthetic 26-Class Circuits",
        "origin": "synthetic",
        "task": "pose",
        "editable": False,
        "description": (
            "Programmatically synthesized 26-class schematic scenes and specialist tiles "
            "(crystals, 45° bridge diodes, external ports, variable passives, hard negatives)."
        ),
    },
    "synth_text_tiles": {
        "name": "Synthetic 5-Class Text Tiles",
        "origin": "synthetic",
        "task": "text_det",
        "editable": False,
        "description": (
            "Synthetically rendered vintage schematic text tiles with 5-class YOLO-Text "
            "boxes (text_H, text_V, text_sub_H, text_sub_V, text_prose)."
        ),
    },
}

_DATASET_ORDER: Tuple[str, ...] = (
    "tiles_1000_gt",
    "multi_brand_tiles",
    "gemini_ocr_dataset",
    "external_port_examples",
    "self_improve_staging",
    "gemini_ic_tiles",
    "synth_pose_circuits",
    "synth_text_tiles",
)

_CANONICAL_BRAND_NAMES: Dict[str, str] = {
    "pioneer": "Pioneer",
    "yamaha": "Yamaha",
    "toshiba": "Toshiba",
    "gemini_ic": "Gemini Synthetic",
    "synthetic": "Procedural Synthetic",
}

_BRAND_ORIGINS: Dict[str, str] = {
    "pioneer": "real",
    "yamaha": "real",
    "toshiba": "real",
    "gemini_ic": "synthetic",
    "synthetic": "synthetic",
}

_BRAND_ORDER: Tuple[str, ...] = ("pioneer", "yamaha", "toshiba", "gemini_ic", "synthetic")
_SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "eval")
_KIND_ORDER: Tuple[str, ...] = (
    "circuit",
    "hard_negative",
    "external_ports",
    "ocr_text",
    "synth_circuit",
    "synth_text",
)

_TEXT_CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "text_H",
    1: "text_V",
    2: "text_sub_H",
    3: "text_sub_V",
    4: "text_prose",
}

_SAFE_DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SAFE_TILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _get_vision_schema() -> Tuple[Tuple[str, ...], Dict[int, str], Dict[str, Tuple[str, ...]]]:
    """Lazily import canonical YOLO-pose schema on first catalog access."""
    from ..vision_model.schema import CLASS_NAMES, CLASS_PIN_NAMES, ID_TO_CLASS

    return CLASS_NAMES, ID_TO_CLASS, CLASS_PIN_NAMES


def _dedupe_preserve(items: Sequence[Optional[str]]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = _clean_str(raw)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# Per-tile annotation parsers (YOLO-pose, Gemini JSON, OCR, YOLO-text, ports)
# ---------------------------------------------------------------------------

def _parse_yolo_pose_txt(
    raw_txt: str,
    width: int,
    height: int,
    id_to_class: Dict[int, str],
    class_pin_names: Dict[str, Tuple[str, ...]],
) -> List[Dict[str, Any]]:
    """
    Parse YOLO-pose `.txt` lines:
      cls cx cy bw bh k0x k0y k0v k1x k1y k1v k2x k2y k2v k3x k3y k3v
    into normalized `[0..1]` (`x, y, w, h`, `cx, cy`, `keypoints`) and pixel
    coordinates (`px_bbox: [x0, y0, bw, bh]`, `px_keypoints`).
    Only keypoints with `vis > 0` are retained.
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


def _parse_gemini_annotation(
    data: Dict[str, Any],
    width: int,
    height: int,
) -> Tuple[List[Dict[str, Any]], str, Optional[Dict[str, int]]]:
    """
    Uniformly parse Gemini JSON annotations across all RetroSchem schemas:
      - `multi_brand_tiles`: `objects` with `ymin, xmin, ymax, xmax` in `[0..1000]`
      - `gemini_ic_tiles`: `objects` with `x0, y0, x1, y1` in `[0..1]`
      - `tiles_1000_gt`: `components` with `bbox_norm: [x0, y0, x1, y1]` in `[0..1]` and `pins` (`x_norm`, `y_norm`)
    Returns `(gemini_objects, audit_summary, audit_stats)`.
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

        refdes = _clean_str(obj.get("refdes"))
        val = _clean_str(obj.get("value"))
        if val is None and obj.get("label"):
            val = _clean_str(obj.get("label"))

        objects_out.append({
            "index": len(objects_out),
            "cls": str(obj.get("cls") or obj.get("type") or "unknown").strip().lower(),
            "norm_bbox": norm_bbox,
            "px_bbox": px_bbox,
            "refdes": refdes,
            "value": val,
            "part_number": _clean_str(obj.get("part_number")),
            "notes": _clean_str(obj.get("notes")),
            "pins": pins,
        })

    return objects_out, audit_summary, audit_stats


def _parse_ocr_tokens_from_annotation(
    data: Dict[str, Any],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """
    Parse OCR text annotations uniformly from:
      - `tiles_1000_gt/labels/*.json`: `texts` with `bbox_norm: [x0, y0, x1, y1]`
      - `gemini_ocr_dataset/tiles/*.json`: `boxes` with `bbox: [x, y, w, h]` (px) or `bbox_xyxy`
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
            "owner_component_id": _clean_str(t.get("owner_component_id")),
            "norm_bbox": norm_bbox,
            "px_bbox": px_bbox,
        })
    return out


def _parse_yolo_text_txt(
    raw_txt: str,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Parse 5-class YOLO-Text `.txt` (`cls cx cy bw bh`) into uniform `ocr_tokens`."""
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
        cname = _TEXT_CLASS_ID_TO_NAME.get(cid, f"text_{cid}")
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


def _parse_external_ports(
    ports_raw: Sequence[Any],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    """Parse external port ground truth into uniform pixel + normalized port dicts."""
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
        pin_number = _clean_str(pt.get("pin_number"))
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


# ---------------------------------------------------------------------------
# Tile record & TrainingDataCatalog
# ---------------------------------------------------------------------------

@dataclass
class _TileRecord:
    item_id: str
    tile_id: str
    dataset: str
    dataset_name: str
    origin: str
    task: str
    brand: str
    brand_name: str
    schematic_id: str
    model_name: str
    split: str
    kind: str
    source_schematic: str
    width: int
    height: int
    crop_xywh: Optional[List[int]]
    raw_image_path: Path
    pass1_overlay_path: Optional[Path]
    pass2_overlay_path: Optional[Path]
    yolo_labels: List[Dict[str, Any]]
    gemini_objects: List[Dict[str, Any]]
    external_ports: List[Dict[str, Any]]
    ocr_tokens: List[Dict[str, Any]]
    raw_yolo_txt: str
    yolo_label_count: int
    gemini_object_count: int
    external_port_count: int
    ocr_text_count: int
    class_counts: Dict[str, int]
    gemini_classes: Set[str]
    part_numbers: List[str]
    refdes_list: List[str]
    audit_summary: str
    audit_stats: Optional[Dict[str, int]]
    notes: str
    search_blob: str
    held_out_reason: Optional[str] = None
    editable: bool = True
    details_loaded: bool = False
    dataset_dir: Optional[Path] = None
    label_path: Optional[Path] = None
    annotation_path: Optional[Path] = None
    ground_truth_path: Optional[Path] = None
    has_backup: bool = False
    editable_layers: List[str] = field(default_factory=list)
    summary_dict: Dict[str, Any] = field(default_factory=dict)

    def build_summary_dict(self) -> Dict[str, Any]:
        enc_id = quote(self.item_id, safe=":")
        yolo_count = self.yolo_label_count
        gemini_count = self.gemini_object_count
        ext_count = self.external_port_count
        ocr_count = self.ocr_text_count
        if yolo_count > 0:
            label_count = yolo_count
        elif ext_count > 0:
            label_count = ext_count
        elif gemini_count > 0:
            label_count = gemini_count
        else:
            label_count = ocr_count

        return {
            "item_id": self.item_id,
            "tile_id": self.tile_id,
            "dataset": self.dataset,
            "dataset_name": self.dataset_name,
            "origin": self.origin,
            "task": self.task,
            "editable": self.editable,
            "brand": self.brand,
            "brand_name": self.brand_name,
            "schematic_id": self.schematic_id,
            "model_name": self.model_name,
            "split": self.split,
            "kind": self.kind,
            "held_out_reason": self.held_out_reason,
            "source_schematic": self.source_schematic,
            "width": self.width,
            "height": self.height,
            "crop_xywh": self.crop_xywh,
            "label_count": label_count,
            "yolo_label_count": yolo_count,
            "gemini_object_count": gemini_count,
            "external_port_count": ext_count,
            "ocr_text_count": ocr_count,
            "class_counts": self.class_counts,
            "part_numbers": self.part_numbers,
            "refdes_list": self.refdes_list,
            "audit_summary": self.audit_summary,
            "notes": self.notes,
            "image_url": f"/api/training-data/items/{enc_id}/image?variant=raw",
            "thumb_url": f"/api/training-data/items/{enc_id}/image?variant=raw&thumb=420",
            "has_pass1_overlay": self.pass1_overlay_path is not None,
            "has_pass2_overlay": self.pass2_overlay_path is not None,
            "has_backup": self.has_backup,
        }

    def build_detail_dict(self) -> Dict[str, Any]:
        enc_id = quote(self.item_id, safe=":")
        overlay_urls: Dict[str, str] = {
            "raw": f"/api/training-data/items/{enc_id}/image?variant=raw",
        }
        if self.pass1_overlay_path is not None:
            overlay_urls["pass1"] = f"/api/training-data/items/{enc_id}/image?variant=pass1"
        if self.pass2_overlay_path is not None:
            overlay_urls["pass2"] = f"/api/training-data/items/{enc_id}/image?variant=pass2"

        detail = dict(self.summary_dict)
        detail.update({
            "yolo_labels": self.yolo_labels,
            "gemini_objects": self.gemini_objects,
            "external_ports": self.external_ports,
            "ocr_tokens": self.ocr_tokens,
            "raw_yolo_txt": self.raw_yolo_txt,
            "audit_stats": self.audit_stats,
            "overlay_urls": overlay_urls,
            "editable": self.editable,
            "has_backup": self.has_backup,
            "editable_layers": list(self.editable_layers),
        })
        return detail


class TrainingDataCatalog:
    """Thread-safe, lazily-initialized unified catalog of real & synthetic training datasets."""

    def __init__(
        self,
        training_root: Optional[Path] = None,
        *,
        max_thumb_cache: int = 256,
        max_layer_cache: int = 16,
        weights_dir: Optional[Path] = None,
    ) -> None:
        # Pure in-memory init — zero filesystem I/O until first request!
        self._training_root_raw = Path(training_root) if training_root is not None else _DEFAULT_TRAINING_ROOT
        self._training_root: Optional[Path] = None
        self._max_thumb_cache = max(16, int(max_thumb_cache))
        self._max_layer_cache = max(1, int(max_layer_cache))
        self._weights_dir = Path(weights_dir) if weights_dir is not None else _DEFAULT_WEIGHTS_DIR

        self._load_lock = threading.Lock()
        self._loaded = False

        self._items: List[_TileRecord] = []
        self._items_by_id: Dict[str, _TileRecord] = {}
        self._summary_caches: Dict[str, Dict[str, Any]] = {}
        self._catalog_generated_at: Optional[str] = None
        self._catalog_source: str = "unloaded"
        self._class_names: Tuple[str, ...] = ()
        self._id_to_class: Dict[int, str] = {}
        self._class_pin_names: Dict[str, Tuple[str, ...]] = {}

        self._image_cache = TileImageCache(
            max_thumb_cache=self._max_thumb_cache,
            max_layer_cache=self._max_layer_cache,
            weights_dir=self._weights_dir,
        )
        # Preserve direct cache/lock attributes referenced by existing callers & tests
        self._thumb_lock = self._image_cache.thumb_lock
        self._thumb_cache = self._image_cache.thumb_cache
        self._layer_cache_lock = self._image_cache.layer_cache_lock
        self._layer_cache = self._image_cache.layer_cache
        self._layer_item_locks_guard = self._image_cache.layer_item_locks_guard
        self._layer_item_locks = self._image_cache.layer_item_locks

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def reset(self) -> None:
        """Clear cached catalog, thumbnail cache, and layer cache (primarily for tests)."""
        with self._load_lock:
            self._loaded = False
            self._items = []
            self._items_by_id = {}
            self._summary_caches = {}
            self._catalog_generated_at = None
            self._catalog_source = "unloaded"
            self._training_root = None
        self._image_cache.clear()

    # ------------------------------------------------------------------
    # Path safety helpers
    # ------------------------------------------------------------------

    def _safe_join_rel_fast(self, rel_path: Optional[str]) -> Optional[Path]:
        """Fast pure-string path join inside `self._training_root` (no syscalls during catalog load)."""
        if not rel_path or self._training_root is None:
            return None
        norm = str(rel_path).strip().replace("\\", "/")
        if not norm or "\x00" in norm or norm.startswith("/"):
            return None
        if ".." in norm.split("/"):
            return None
        return self._training_root / norm

    def _validate_item_id(self, item_id: str) -> Tuple[str, str]:
        """Strictly validate `<dataset>:<tile_id>` and reject any traversal or invalid syntax."""
        if not item_id or "\x00" in item_id:
            raise InvalidItemIdError("Invalid item_id")
        if ".." in item_id or "/" in item_id or "\\" in item_id:
            raise InvalidItemIdError(f"Path traversal rejected in item_id: {item_id!r}")
        if ":" not in item_id:
            raise InvalidItemIdError(f"Expected item_id format '<dataset>:<tile_id>', got {item_id!r}")
        dataset, tile_id = item_id.split(":", 1)
        if not dataset or not tile_id or ":" in tile_id:
            raise InvalidItemIdError(f"Malformed item_id: {item_id!r}")
        if not _SAFE_DATASET_RE.match(dataset) or not _SAFE_TILE_RE.match(tile_id):
            raise InvalidItemIdError(f"Invalid characters in item_id: {item_id!r}")
        if dataset not in _DATASET_META:
            raise TrainingItemNotFoundError(f"Unknown dataset: {dataset}")
        return dataset, tile_id

    # ------------------------------------------------------------------
    # Lazy indexing & on-demand per-tile hydration
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_editable_layers(
        *,
        dataset: str,
        editable: bool,
        label_path: Optional[Path],
        annotation_path: Optional[Path],
        ground_truth_path: Optional[Path],
        has_ports: bool,
    ) -> List[str]:
        if not editable:
            return []
        layers: List[str] = []
        if label_path is not None:
            layers.append("yolo")
        # tiles_1000_gt stores multi-field components/texts/nets JSON; edit via YOLO layer cleanly
        if annotation_path is not None and dataset != "tiles_1000_gt":
            layers.append("gemini")
        if ground_truth_path is not None or has_ports:
            layers.append("ports")
        return layers

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._load_unlocked()
            self._loaded = True

    def _record_from_catalog_entry(self, entry: Dict[str, Any]) -> Optional[_TileRecord]:
        assert self._training_root is not None
        ds = str(entry.get("dataset") or "").strip()
        tile_id = str(entry.get("tile_id") or "").strip()
        if ds not in _DATASET_META or not tile_id:
            return None
        raw_img = self._safe_join_rel_fast(entry.get("raw_image_rel"))
        if raw_img is None:
            return None

        meta = _DATASET_META[ds]
        origin = str(entry.get("origin") or meta["origin"]).strip().lower()
        task = str(entry.get("task") or meta["task"]).strip().lower()
        editable = bool(entry.get("editable", meta.get("editable", False)))

        brand = str(entry.get("brand") or "unknown").strip().lower()
        brand_name = str(entry.get("brand_name") or _CANONICAL_BRAND_NAMES.get(brand) or brand.title())
        schematic_id = str(entry.get("schematic_id") or brand).strip().lower()
        model_name = str(entry.get("model_name") or brand_name).strip()
        split = str(entry.get("split") or "train").strip().lower()
        kind = str(entry.get("kind") or "circuit").strip().lower()
        source_schematic = str(entry.get("source_schematic") or "")
        held_out_reason = _clean_str(entry.get("held_out_reason"))

        pass1 = self._safe_join_rel_fast(entry.get("pass1_overlay_rel"))
        pass2 = self._safe_join_rel_fast(entry.get("pass2_overlay_rel"))
        label_path = self._safe_join_rel_fast(entry.get("label_rel"))
        annotation_path = self._safe_join_rel_fast(entry.get("annotation_rel"))
        ground_truth_path = self._safe_join_rel_fast(entry.get("ground_truth_rel"))

        raw_yolo_count = int(entry.get("yolo_label_count") or 0)
        yolo_count = 0 if task == "text_det" else raw_yolo_count
        gemini_count = int(entry.get("gemini_object_count") or 0)
        ext_count = int(entry.get("external_port_count") or 0)
        ocr_count = int(entry.get("ocr_text_count") or 0)
        if task == "text_det":
            ocr_count = max(ocr_count, raw_yolo_count)

        class_counts = dict(entry.get("class_counts") or {})
        gemini_classes = set(entry.get("gemini_classes") or ())
        part_numbers = list(entry.get("part_numbers") or ())
        refdes_list = list(entry.get("refdes_list") or ())
        search_tokens = list(entry.get("search_tokens") or ())
        audit_summary = str(entry.get("audit_summary") or "")
        notes = str(entry.get("notes") or "")
        item_id = f"{ds}:{tile_id}"
        ds_name = str(entry.get("dataset_name") or meta["name"])

        search_parts = [
            item_id,
            tile_id,
            ds,
            ds_name,
            origin,
            brand,
            brand_name,
            schematic_id,
            model_name,
            source_schematic,
            audit_summary,
            notes,
            *refdes_list,
            *part_numbers,
            *search_tokens,
        ]
        search_blob = "\n".join(p for p in search_parts if p).lower()

        editable_layers = self._compute_editable_layers(
            dataset=ds,
            editable=editable,
            label_path=label_path,
            annotation_path=annotation_path,
            ground_truth_path=ground_truth_path,
            has_ports=ext_count > 0,
        )

        rec = _TileRecord(
            item_id=item_id,
            tile_id=tile_id,
            dataset=ds,
            dataset_name=ds_name,
            origin=origin,
            task=task,
            brand=brand,
            brand_name=brand_name,
            schematic_id=schematic_id,
            model_name=model_name,
            split=split,
            kind=kind,
            source_schematic=source_schematic,
            width=int(entry.get("width") or 0),
            height=int(entry.get("height") or 0),
            crop_xywh=entry.get("crop_xywh"),
            raw_image_path=raw_img,
            pass1_overlay_path=pass1,
            pass2_overlay_path=pass2,
            yolo_labels=[],
            gemini_objects=[],
            external_ports=[],
            ocr_tokens=[],
            raw_yolo_txt="",
            yolo_label_count=yolo_count,
            gemini_object_count=gemini_count,
            external_port_count=ext_count,
            ocr_text_count=ocr_count,
            class_counts=class_counts,
            gemini_classes=gemini_classes,
            part_numbers=part_numbers,
            refdes_list=refdes_list,
            audit_summary=audit_summary,
            audit_stats=None,
            notes=notes,
            search_blob=search_blob,
            held_out_reason=held_out_reason,
            editable=editable,
            details_loaded=False,
            dataset_dir=self._training_root / str(_DATASET_META.get(ds, {}).get("rel_dir") or ds),
            label_path=label_path,
            annotation_path=annotation_path,
            ground_truth_path=ground_truth_path,
            has_backup=bool(entry.get("has_backup", False)),
            editable_layers=editable_layers,
        )
        rec.summary_dict = rec.build_summary_dict()
        return rec

    def _populate_from_payload_unlocked(self, payload: Dict[str, Any], source: str) -> None:
        items: List[_TileRecord] = []
        for entry in payload.get("items") or ():
            if not isinstance(entry, dict):
                continue
            rec = self._record_from_catalog_entry(entry)
            if rec is not None:
                items.append(rec)
        self._items = items
        self._items_by_id = {rec.item_id: rec for rec in items}
        self._catalog_generated_at = _clean_str(payload.get("generated_at"))
        self._catalog_source = source
        self._summary_caches = {}

    def _load_unlocked(self) -> None:
        self._training_root = self._training_root_raw.resolve()
        self._class_names, self._id_to_class, self._class_pin_names = _get_vision_schema()

        catalog_path = self._training_root / "catalog.json"
        payload: Optional[Dict[str, Any]] = None
        source = "live_scan"
        if catalog_path.is_file():
            try:
                loaded = json.loads(catalog_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == "2.0" and isinstance(loaded.get("items"), list):
                    payload = loaded
                    source = "catalog_json"
            except (OSError, ValueError):
                payload = None

        if payload is None:
            # Isolated tmp_path test fixtures or missing catalog.json -> live scan via unified indexer
            from training.pipeline.catalog import build_unified_catalog

            payload = build_unified_catalog(
                self._training_root,
                include_synthetic=True,
                write_path=None,
            )
            source = "live_scan"

        self._populate_from_payload_unlocked(payload, source)

    def refresh_catalog(self) -> Dict[str, Any]:
        """Rebuild `catalog.json` on disk from current `training/` contents and reload in memory."""
        with self._load_lock:
            self._training_root = self._training_root_raw.resolve()
            self._class_names, self._id_to_class, self._class_pin_names = _get_vision_schema()
            from training.pipeline.catalog import build_unified_catalog

            write_target = self._training_root / "catalog.json"
            payload = build_unified_catalog(
                self._training_root,
                include_synthetic=True,
                write_path=write_target,
            )
            self._populate_from_payload_unlocked(payload, "catalog_json")
            self._loaded = True
            return self._get_or_build_summary_unlocked("all")

    def _read_tile_disk_annotations_unlocked(
        self,
        rec: _TileRecord,
    ) -> Tuple[
        str,
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        str,
        Optional[Dict[str, int]],
        str,
    ]:
        """Read and parse YOLO/Gemini/OCR/Port annotation files for `rec` strictly within training_root."""
        assert self._training_root is not None

        if rec.width <= 0 or rec.height <= 0:
            resolved_img = rec.raw_image_path.resolve()
            if resolved_img.is_relative_to(self._training_root) and resolved_img.is_file():
                rec.width, rec.height = _read_image_dimensions_header(resolved_img)

        raw_yolo_txt = ""
        if rec.label_path is not None:
            resolved_lbl = rec.label_path.resolve()
            if resolved_lbl.is_relative_to(self._training_root) and resolved_lbl.is_file():
                try:
                    raw_yolo_txt = resolved_lbl.read_text(encoding="utf-8")
                except OSError:
                    raw_yolo_txt = ""

        if rec.task == "text_det":
            yolo_labels: List[Dict[str, Any]] = []
            ocr_tokens = _parse_yolo_text_txt(raw_yolo_txt, rec.width, rec.height)
        else:
            yolo_labels = _parse_yolo_pose_txt(
                raw_yolo_txt,
                rec.width,
                rec.height,
                self._id_to_class,
                self._class_pin_names,
            )
            ocr_tokens = []

        gemini_objects: List[Dict[str, Any]] = []
        audit_summary = rec.audit_summary
        audit_stats: Optional[Dict[str, int]] = None
        ann_external_ports_raw: Optional[Sequence[Any]] = None

        if rec.annotation_path is not None:
            resolved_ann = rec.annotation_path.resolve()
            if resolved_ann.is_relative_to(self._training_root) and resolved_ann.is_file():
                try:
                    ann_data = json.loads(resolved_ann.read_text(encoding="utf-8"))
                    if isinstance(ann_data, dict):
                        gemini_objects, parsed_summary, audit_stats = _parse_gemini_annotation(
                            ann_data, rec.width, rec.height
                        )
                        if parsed_summary:
                            audit_summary = parsed_summary
                        if isinstance(ann_data.get("external_ports"), list):
                            ann_external_ports_raw = ann_data["external_ports"]
                        parsed_ocr = _parse_ocr_tokens_from_annotation(ann_data, rec.width, rec.height)
                        if parsed_ocr:
                            ocr_tokens = parsed_ocr
                except (OSError, ValueError):
                    pass

        gt_ports_raw: Optional[Sequence[Any]] = None
        notes = rec.notes
        if rec.ground_truth_path is not None:
            resolved_gt = rec.ground_truth_path.resolve()
            if resolved_gt.is_relative_to(self._training_root) and resolved_gt.is_file():
                try:
                    gt_data = json.loads(resolved_gt.read_text(encoding="utf-8"))
                    if isinstance(gt_data, dict):
                        if isinstance(gt_data.get("ports"), list):
                            gt_ports_raw = gt_data["ports"]
                        if "notes" in gt_data:
                            notes = str(gt_data.get("notes") or "").strip()
                except (OSError, ValueError):
                    pass

        eff_ports_raw = gt_ports_raw if gt_ports_raw is not None else ann_external_ports_raw
        external_ports = (
            _parse_external_ports(eff_ports_raw, rec.width, rec.height)
            if eff_ports_raw
            else []
        )
        return (
            raw_yolo_txt,
            yolo_labels,
            gemini_objects,
            external_ports,
            ocr_tokens,
            audit_summary,
            audit_stats,
            notes,
        )

    def _ensure_hydrated_unlocked(self, rec: _TileRecord, *, force: bool = False) -> None:
        """Load full per-tile YOLO/Gemini/OCR/Port details from disk on demand."""
        if rec.details_loaded and not force:
            return
        (
            raw_yolo_txt,
            yolo_labels,
            gemini_objects,
            external_ports,
            ocr_tokens,
            audit_summary,
            audit_stats,
            notes,
        ) = self._read_tile_disk_annotations_unlocked(rec)

        # Recompute counts & searchable metadata cleanly from hydrated disk state
        raw_counts: Dict[str, int] = {}
        if rec.task == "text_det":
            for tok in ocr_tokens:
                cname = tok["category"]
                raw_counts[cname] = raw_counts.get(cname, 0) + 1
        else:
            for lbl in yolo_labels:
                cname = lbl["cls"]
                raw_counts[cname] = raw_counts.get(cname, 0) + 1
            if not raw_counts and gemini_objects:
                for obj in gemini_objects:
                    cname = obj["cls"]
                    raw_counts[cname] = raw_counts.get(cname, 0) + 1
        class_counts = dict(sorted(raw_counts.items(), key=lambda kv: (-kv[1], kv[0])))
        gemini_classes: Set[str] = {obj["cls"] for obj in gemini_objects if obj.get("cls")}

        part_numbers = _dedupe_preserve(
            [obj.get("part_number") for obj in gemini_objects]
            + [tok.get("text") for tok in ocr_tokens if tok.get("category") == "part_number"]
        )
        refdes_list = _dedupe_preserve(
            [obj.get("refdes") for obj in gemini_objects]
            + [tok.get("text") for tok in ocr_tokens if tok.get("category") == "refdes"]
        )
        port_tokens = [
            f"{p.get('label_name', '')} {p.get('pin_number') or ''}".strip()
            for p in external_ports
        ]
        ocr_sample = [tok.get("text") or "" for tok in ocr_tokens[:40]]

        has_backup = any(
            p is not None and _backup_path_for(p).is_file()
            for p in (rec.label_path, rec.annotation_path, rec.ground_truth_path)
        )

        rec.raw_yolo_txt = raw_yolo_txt
        rec.yolo_labels = yolo_labels
        rec.gemini_objects = gemini_objects
        rec.external_ports = external_ports
        rec.ocr_tokens = ocr_tokens
        rec.yolo_label_count = len(yolo_labels)
        rec.gemini_object_count = len(gemini_objects)
        rec.external_port_count = len(external_ports)
        rec.ocr_text_count = len(ocr_tokens)
        rec.class_counts = class_counts
        rec.gemini_classes = gemini_classes
        rec.part_numbers = part_numbers
        rec.refdes_list = refdes_list
        rec.audit_summary = audit_summary
        rec.audit_stats = audit_stats
        rec.notes = notes
        rec.has_backup = has_backup
        rec.editable_layers = self._compute_editable_layers(
            dataset=rec.dataset,
            editable=rec.editable,
            label_path=rec.label_path,
            annotation_path=rec.annotation_path,
            ground_truth_path=rec.ground_truth_path,
            has_ports=len(external_ports) > 0,
        )
        search_parts = [
            rec.item_id,
            rec.tile_id,
            rec.dataset,
            rec.dataset_name,
            rec.origin,
            rec.brand,
            rec.brand_name,
            rec.schematic_id,
            rec.model_name,
            rec.source_schematic,
            audit_summary,
            notes,
            *refdes_list,
            *part_numbers,
            *port_tokens,
            *ocr_sample,
        ]
        rec.search_blob = "\n".join(p for p in search_parts if p).lower()
        rec.summary_dict = rec.build_summary_dict()
        rec.details_loaded = True

    @staticmethod
    def _normalize_origin(origin: Optional[str]) -> str:
        raw = str(origin or "all").strip().lower()
        if raw in ("real", "synthetic", "all"):
            return raw
        return "all"

    def _build_summary(
        self,
        all_items: Sequence[_TileRecord],
        *,
        origin: str = "all",
    ) -> Dict[str, Any]:
        norm_origin = self._normalize_origin(origin)
        real_total = sum(1 for r in all_items if r.origin == "real")
        synth_total = sum(1 for r in all_items if r.origin == "synthetic")
        origins_totals = {
            "real": real_total,
            "synthetic": synth_total,
            "all": len(all_items),
        }

        scoped = (
            all_items
            if norm_origin == "all"
            else [r for r in all_items if r.origin == norm_origin]
        )

        total_tiles = len(scoped)
        total_yolo = 0
        total_gemini = 0
        total_ports = 0
        total_ocr = 0

        class_to_id = {name: idx for idx, name in enumerate(self._class_names)}
        ds_counts: Dict[str, Dict[str, int]] = {}
        brand_counts: Dict[str, int] = {}
        brand_names: Dict[str, str] = {}
        brand_models: Dict[str, Dict[str, Dict[str, Any]]] = {}
        split_counts: Dict[str, int] = {}
        kind_counts: Dict[str, int] = {}
        class_counts: Dict[int, int] = {idx: 0 for idx in range(len(self._class_names))}

        for rec in scoped:
            total_gemini += rec.gemini_object_count
            total_ports += rec.external_port_count
            total_ocr += rec.ocr_text_count

            if rec.task != "text_det" and rec.yolo_label_count > 0:
                matched_cls_sum = 0
                for cname, cnt in rec.class_counts.items():
                    cid = class_to_id.get(cname)
                    if cid is not None:
                        class_counts[cid] += int(cnt)
                        matched_cls_sum += int(cnt)
                total_yolo += matched_cls_sum

            ds_entry = ds_counts.setdefault(rec.dataset, {"count": 0, "train": 0, "val": 0, "eval": 0})
            ds_entry["count"] += 1
            if rec.split in ("train", "val", "eval"):
                ds_entry[rec.split] += 1

            brand_counts[rec.brand] = brand_counts.get(rec.brand, 0) + 1
            brand_names.setdefault(rec.brand, rec.brand_name)
            m_map = brand_models.setdefault(rec.brand, {})
            m_entry = m_map.setdefault(
                rec.schematic_id,
                {
                    "id": rec.schematic_id,
                    "name": rec.model_name,
                    "brand": rec.brand,
                    "brand_name": rec.brand_name,
                    "origin": rec.origin,
                    "count": 0,
                },
            )
            m_entry["count"] += 1

            split_counts[rec.split] = split_counts.get(rec.split, 0) + 1
            kind_counts[rec.kind] = kind_counts.get(rec.kind, 0) + 1

        datasets_out = []
        for ds in _DATASET_ORDER:
            counts = ds_counts.get(ds)
            if not counts or counts["count"] <= 0:
                continue
            meta = _DATASET_META[ds]
            datasets_out.append({
                "id": ds,
                "name": meta["name"],
                "origin": meta["origin"],
                "task": meta["task"],
                "editable": bool(meta.get("editable", False)),
                "description": meta["description"],
                "count": counts["count"],
                "train": counts["train"],
                "val": counts["val"],
                "eval": counts["eval"],
            })

        ordered_brands = [b for b in _BRAND_ORDER if brand_counts.get(b, 0) > 0]
        ordered_brands.extend(sorted(b for b in brand_counts if b not in ordered_brands))
        brands_out = []
        models_out = []
        for b in ordered_brands:
            m_list = sorted(
                brand_models.get(b, {}).values(),
                key=lambda m: (-m["count"], m["name"]),
            )
            brands_out.append({
                "id": b,
                "name": brand_names[b],
                "origin": _BRAND_ORIGINS.get(b, "real"),
                "count": brand_counts[b],
                "models": [
                    {"id": m["id"], "name": m["name"], "count": m["count"]}
                    for m in m_list
                ],
            })
            models_out.extend(m_list)

        ordered_splits = [s for s in _SPLIT_ORDER if split_counts.get(s, 0) > 0]
        ordered_splits.extend(sorted(s for s in split_counts if s not in ordered_splits))
        splits_out = [{"id": s, "count": split_counts[s]} for s in ordered_splits]

        ordered_kinds = [k for k in _KIND_ORDER if kind_counts.get(k, 0) > 0]
        ordered_kinds.extend(sorted(k for k in kind_counts if k not in ordered_kinds))
        kinds_out = [{"id": k, "count": kind_counts[k]} for k in ordered_kinds]

        classes_out = [
            {
                "id": idx,
                "name": cname,
                "count": class_counts.get(idx, 0),
                "pin_names": list(self._class_pin_names.get(cname, ())),
            }
            for idx, cname in enumerate(self._class_names)
        ]

        return {
            "origin": norm_origin,
            "origins": origins_totals,
            "total_tiles": total_tiles,
            "total_yolo_labels": total_yolo,
            "total_gemini_objects": total_gemini,
            "total_external_ports": total_ports,
            "total_ocr_texts": total_ocr,
            "datasets": datasets_out,
            "brands": brands_out,
            "models": models_out,
            "splits": splits_out,
            "kinds": kinds_out,
            "classes": classes_out,
            "catalog_generated_at": self._catalog_generated_at,
            "catalog_source": self._catalog_source,
        }

    def _get_or_build_summary_unlocked(self, origin: Optional[str] = None) -> Dict[str, Any]:
        norm = self._normalize_origin(origin)
        cached = self._summary_caches.get(norm)
        if cached is None:
            cached = self._build_summary(self._items, origin=norm)
            self._summary_caches[norm] = cached
        return cached

    # ------------------------------------------------------------------
    # Public catalog query API
    # ------------------------------------------------------------------

    def get_summary(self, *, origin: Optional[str] = None) -> Dict[str, Any]:
        self._ensure_loaded()
        norm = self._normalize_origin(origin)
        cached = self._summary_caches.get(norm)
        if cached is not None:
            return cached
        with self._load_lock:
            return self._get_or_build_summary_unlocked(norm)

    def list_items(
        self,
        *,
        origin: Optional[str] = None,
        dataset: Optional[str] = None,
        brand: Optional[str] = None,
        model: Optional[str] = None,
        split: Optional[str] = None,
        kind: Optional[str] = None,
        cls: Optional[str] = None,
        q: Optional[str] = None,
        page: int = 1,
        page_size: int = 24,
    ) -> Dict[str, Any]:
        self._ensure_loaded()

        origin_f = self._normalize_origin(origin) if origin and origin.strip() else "all"
        ds_f = dataset.strip().lower() if dataset and dataset.strip() else None
        brand_f = brand.strip().lower() if brand and brand.strip() else None
        model_f = model.strip().lower() if model and model.strip() else None
        split_f = split.strip().lower() if split and split.strip() else None
        kind_f = kind.strip().lower() if kind and kind.strip() else None

        cls_f: Optional[str] = None
        if cls is not None and str(cls).strip():
            raw_cls = str(cls).strip().lower()
            if raw_cls.isdigit():
                cls_f = self._id_to_class.get(int(raw_cls), raw_cls)
            else:
                cls_f = raw_cls

        q_tokens = q.strip().lower().split() if q and q.strip() else []

        matched: List[_TileRecord] = []
        for rec in self._items:
            if origin_f != "all" and rec.origin != origin_f:
                continue
            if ds_f and rec.dataset != ds_f:
                continue
            if brand_f and rec.brand != brand_f:
                continue
            if model_f and rec.schematic_id != model_f:
                continue
            if split_f and rec.split != split_f:
                continue
            if kind_f and rec.kind != kind_f:
                continue
            if cls_f and (cls_f not in rec.class_counts and cls_f not in rec.gemini_classes):
                continue
            if q_tokens and not all(tok in rec.search_blob for tok in q_tokens):
                continue
            matched.append(rec)

        safe_page = max(1, int(page))
        safe_page_size = max(1, min(100, int(page_size)))
        total = len(matched)
        pages = (total + safe_page_size - 1) // safe_page_size if total > 0 else 0

        start = (safe_page - 1) * safe_page_size
        end = start + safe_page_size
        page_items = [rec.summary_dict for rec in matched[start:end]]

        return {
            "total": total,
            "page": safe_page,
            "page_size": safe_page_size,
            "pages": pages,
            "items": page_items,
        }

    def get_item(self, item_id: str) -> Dict[str, Any]:
        self._validate_item_id(item_id)
        self._ensure_loaded()
        rec = self._items_by_id.get(item_id)
        if rec is None:
            raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")
        if not rec.details_loaded:
            with self._load_lock:
                self._ensure_hydrated_unlocked(rec)
        return rec.build_detail_dict()

    def get_item_detail(self, item_id: str) -> Dict[str, Any]:
        """Alias for `get_item(item_id)` returning complete editable tile metadata."""
        return self.get_item(item_id)

    # ------------------------------------------------------------------
    # Label editing, one-time backup, atomic persistence & revert
    # ------------------------------------------------------------------

    def _reindex_record_unlocked(self, rec: _TileRecord) -> _TileRecord:
        """Re-read ONLY `rec`'s label/annotation files from disk and invalidate summary caches."""
        self._ensure_hydrated_unlocked(rec, force=True)
        self._summary_caches = {}
        return rec

    def save_item_labels(self, item_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate, back up once (`.bak`), and atomically persist edited labels for `item_id`.
        Supports updating `yolo_boxes`, `gemini_objects`, and/or `external_ports`.
        Re-indexes ONLY the modified tile and refreshes summary totals under lock.
        """
        self._validate_item_id(item_id)
        has_yolo, has_gemini, has_ports = validate_save_payload(payload)

        self._ensure_loaded()
        assert self._training_root is not None

        with self._load_lock:
            rec = self._items_by_id.get(item_id)
            if rec is None:
                raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")
            if not rec.editable:
                raise InvalidLabelDataError(
                    f"Dataset {rec.dataset!r} is read-only and cannot be edited via the UI"
                )
            self._ensure_hydrated_unlocked(rec)

            persist_item_labels(
                rec,
                payload,
                has_yolo=has_yolo,
                has_gemini=has_gemini,
                has_ports=has_ports,
                training_root=self._training_root,
                class_names=self._class_names,
                id_to_class=self._id_to_class,
                class_pin_names=self._class_pin_names,
            )

            updated = self._reindex_record_unlocked(rec)
            return updated.build_detail_dict()

    def revert_item_labels(self, item_id: str) -> Dict[str, Any]:
        """Restore `.bak` backup file(s) for `item_id`, remove `.bak`, re-index item, and return detail."""
        self._validate_item_id(item_id)
        self._ensure_loaded()
        assert self._training_root is not None

        with self._load_lock:
            rec = self._items_by_id.get(item_id)
            if rec is None:
                raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")

            restore_item_backups(rec, training_root=self._training_root)
            updated = self._reindex_record_unlocked(rec)
            return updated.build_detail_dict()

    # ------------------------------------------------------------------
    # Image loading, overlays, thumbnails & live 5-stage layer views
    # ------------------------------------------------------------------

    def _resolve_item_and_path(
        self,
        item_id: str,
        *,
        variant: str = "raw",
    ) -> Tuple[_TileRecord, Path]:
        """Validate `item_id` & `variant` and return `(record, resolved_path)` inside `training_root`."""
        self._validate_item_id(item_id)
        var = normalize_image_variant(variant)

        self._ensure_loaded()
        assert self._training_root is not None
        rec = self._items_by_id.get(item_id)
        if rec is None:
            raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")

        _, resolved = resolve_variant_image_path(rec, self._training_root, variant=var)
        return rec, resolved

    def get_item_layers(
        self,
        item_id: str,
        *,
        refresh: bool = False,
    ) -> Dict[str, Any]:
        """
        Lazily run (or retrieve from bounded LRU cache) the 5-Stage Layered Conversion
        pipeline on a training tile, returning the exact Storefront Conversion Viewer payload shape.
        """
        rec, entry, was_cached, elapsed_ms = self._image_cache.get_or_compute_layer_entry(
            item_id,
            lambda iid: self._resolve_item_and_path(iid, variant="raw"),
            refresh=refresh,
        )
        current_rec = self._items_by_id.get(rec.item_id, rec)
        resp = dict(entry["payload"])
        resp["ground_truth_summary"] = {
            "yolo_count": current_rec.yolo_label_count,
            "gemini_count": current_rec.gemini_object_count,
            "port_count": current_rec.external_port_count,
            "edited": bool(current_rec.has_backup),
        }
        resp["cached"] = was_cached
        resp["elapsed_ms"] = elapsed_ms
        return resp

    def get_item_layer_image(
        self,
        item_id: str,
        layer_name: str,
    ) -> Tuple[bytes, str, int, int]:
        """
        Return `(png_bytes, "image/png", width, height)` for one of the 9 native-resolution
        conversion layers of `item_id`, lazily populating the bounded LRU layer cache if cold.
        """
        self._validate_item_id(item_id)
        return self._image_cache.get_item_layer_image(
            item_id,
            layer_name,
            lambda iid: self._resolve_item_and_path(iid, variant="raw"),
        )

    def get_item_image(
        self,
        item_id: str,
        *,
        variant: str = "raw",
        thumb: int = 0,
    ) -> Tuple[bytes, str, int, int]:
        """
        Return `(image_bytes, media_type, width, height)` for a tile image or overlay.
        - `thumb == 0`: exact original PNG/JPG bytes with zero re-encoding.
        - `thumb > 0`: proportionally resized JPEG (quality=85, `cv2.INTER_AREA`,
          max dimension clamped to `64..1200`), cached in a bounded 256-entry LRU cache.
        """
        var = (variant or "raw").strip().lower()
        rec, resolved = self._resolve_item_and_path(item_id, variant=var)
        return self._image_cache.get_item_image(
            item_id,
            rec,
            resolved,
            variant=var,
            thumb=thumb,
        )


__all__ = [
    "TrainingDataCatalog",
    "_BRAND_ORDER",
    "_BRAND_ORIGINS",
    "_CANONICAL_BRAND_NAMES",
    "_DATASET_META",
    "_DATASET_ORDER",
    "_DEFAULT_TRAINING_ROOT",
    "_KIND_ORDER",
    "_SPLIT_ORDER",
    "_TileRecord",
    "_parse_external_ports",
    "_parse_gemini_annotation",
    "_parse_ocr_tokens_from_annotation",
    "_parse_yolo_pose_txt",
    "_parse_yolo_text_txt",
]
