"""
Lazy-loaded Real-Schematic Training Data Browser catalog & image server.

Indexes RetroSchem's real-schematic labeled datasets under `training/`:
  1. `multi_brand_tiles`      — 172 Pioneer SX-550, Yamaha CR-620, Toshiba SA-725 tiles
  2. `yamaha_tiles`           — 44 Yamaha CR-620 tiles
  3. `external_port_examples` — 8 board-edge & module terminal post ground-truth crops
  4. `gemini_ic_tiles`        — 12 DIP/SIP multi-pin IC tiles

Design invariants:
- Pure Python stdlib at module import time (plus header-only parsers from
  `backend.fullres_previews`). NEVER scans disk, reads manifests/images, or
  imports `cv2` / `numpy` / `backend.vision_model` at import or FastAPI startup.
- Lazily indexes all datasets on the first `/api/training-data/*` request under
  a thread-safe double-checked lock (~35-60ms cold).
- Strict path traversal protection: rejects `..`, `/`, `\\`, and verifies every
  resolved path satisfies `resolved.is_relative_to(training_root)`.
- Bounded LRU memory cache (256 entries) for fast JPEG thumbnails (`thumb=64..1200`),
  and exact pass-through original bytes when `thumb=0`.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

from .fullres_previews import VALID_LAYERS, parse_jpeg_dimensions, parse_png_dimensions

SUPPORTED_FULLRES_LAYERS: Tuple[str, ...] = VALID_LAYERS


class InvalidItemIdError(ValueError):
    """Raised when an item_id is malformed or contains path traversal characters."""


class InvalidVariantError(ValueError):
    """Raised when an image variant query parameter is unsupported."""


class InvalidLayerError(ValueError):
    """Raised when a full-resolution conversion layer name is unsupported."""


class TrainingItemNotFoundError(KeyError):
    """Raised when a dataset or tile item_id does not exist in the catalog."""


class OverlayNotFoundError(FileNotFoundError):
    """Raised when an optional overlay image (pass1/pass2) is unavailable for a tile."""


class InvalidLabelDataError(ValueError):
    """Raised when a label save payload fails schema, class, or coordinate validation."""


class BackupNotFoundError(FileNotFoundError):
    """Raised when revert is requested for a tile that has no .bak backup file."""


_DEFAULT_TRAINING_ROOT = Path(__file__).resolve().parent.parent / "training"
_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "vision_model" / "weights"
_MODEL_SIG_FILES: Tuple[str, ...] = (
    "registry.json",
    "yolov11n_pose_circuit.onnx",
    "yolov11n_text_circuit.onnx",
    "electronics_ocr.onnx",
    "electronics_ocr.json",
)

_DATASET_META: Dict[str, Dict[str, str]] = {
    "multi_brand_tiles": {
        "name": "Multi-Brand Real Tiles",
        "description": (
            "Real vintage receiver schematic tiles across Pioneer SX-550, Yamaha CR-620, "
            "and Toshiba SA-725 with two-pass Gemini audits & distilled YOLO-pose labels."
        ),
    },
    "yamaha_tiles": {
        "name": "Yamaha CR-620",
        "description": (
            "Yamaha CR-620 real schematic tiles (train/val + hard negatives) with "
            "Pass 1 / Pass 2 Gemini audits and distilled YOLO-pose keypoints."
        ),
    },
    "external_port_examples": {
        "name": "External Port Examples",
        "description": (
            "Curated real-schematic board-edge & dash-dot module terminal post ground truth "
            "across Pioneer, Toshiba, and Yamaha."
        ),
    },
    "gemini_ic_tiles": {
        "name": "Gemini IC Tiles",
        "description": (
            "DIP/SIP multi-pin IC schematic tiles with Gemini JSON object annotations "
            "and distilled YOLO-pose labels."
        ),
    },
}

_DATASET_ORDER: Tuple[str, ...] = (
    "multi_brand_tiles",
    "yamaha_tiles",
    "external_port_examples",
    "gemini_ic_tiles",
)

_CANONICAL_BRAND_NAMES: Dict[str, str] = {
    "pioneer": "Pioneer SX-550",
    "yamaha": "Yamaha CR-620",
    "toshiba": "Toshiba SA-725",
    "gemini_ic": "Gemini IC",
}

_BRAND_ORDER: Tuple[str, ...] = ("pioneer", "yamaha", "toshiba", "gemini_ic")
_SPLIT_ORDER: Tuple[str, ...] = ("train", "val")
_KIND_ORDER: Tuple[str, ...] = ("circuit", "hard_negative", "external_ports")

_VALID_VARIANTS: Tuple[str, ...] = ("raw", "pass1", "pass2")

_SAFE_DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SAFE_TILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_PORT_KIND_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

_EXTENDED_GEMINI_CLASSES: Tuple[str, ...] = (
    "varres",
    "varcap",
    "potentiometer",
    "trimmer",
    "switch",
    "relay",
    "fuse",
    "crystal",
    "filter",
    "ceramic_filter",
    "led",
    "lamp",
    "connector",
    "jack",
    "speaker",
    "meter",
    "tube",
    "triac",
    "scr",
    "varactor",
    "thermistor",
    "photoresistor",
    "optocoupler",
    "testpoint",
    "battery",
    "unknown",
)

_VALID_EDGE_SIDES: Set[str] = {
    "",
    "PORT",
    "L",
    "R",
    "T",
    "B",
    "LEFT",
    "RIGHT",
    "TOP",
    "BOTTOM",
    "BOARD",
}

_EXT_TO_MIME: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _get_vision_schema() -> Tuple[Tuple[str, ...], Dict[int, str], Dict[str, Tuple[str, ...]]]:
    """Lazily import canonical YOLO-pose schema on first catalog access."""
    from .vision_model.schema import CLASS_NAMES, CLASS_PIN_NAMES, ID_TO_CLASS

    return CLASS_NAMES, ID_TO_CLASS, CLASS_PIN_NAMES


def _get_cv2():
    import cv2

    return cv2


def _get_np():
    import numpy as np

    return np


def _compute_model_signature(weights_dir: Optional[Path] = None) -> str:
    """Stat-only signature of active ONNX weights & registry.json for cache auto-invalidation."""
    wdir = weights_dir if weights_dir is not None else _DEFAULT_WEIGHTS_DIR
    parts: List[str] = []
    for fname in _MODEL_SIG_FILES:
        fpath = wdir / fname
        try:
            st = os.stat(fpath)
            parts.append(f"{fname}:{st.st_mtime_ns}:{st.st_size}")
        except OSError:
            parts.append(f"{fname}:missing")
    for env_key in ("YOLO_TEXT_WEIGHTS", "ELECTRONICS_OCR_WEIGHTS"):
        env_val = os.environ.get(env_key, "").strip()
        if env_val:
            try:
                st = os.stat(env_val)
                parts.append(f"{env_key}={env_val}:{st.st_mtime_ns}:{st.st_size}")
            except OSError:
                parts.append(f"{env_key}={env_val}:missing")
    return "|".join(parts)


def _read_image_dimensions_header(path: Path) -> Tuple[int, int]:
    """Read (width, height) from PNG IHDR or JPEG SOF header without decoding pixels."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(65536)
    except OSError:
        return (0, 0)

    dims = parse_png_dimensions(head)
    if dims is not None:
        return dims

    dims = parse_jpeg_dimensions(head)
    if dims is not None:
        return dims

    # Rare fallback: JPEG with large EXIF/APP segment exceeding 64 KB
    if head[:2] == b"\xff\xd8":
        try:
            dims = parse_jpeg_dimensions(path.read_bytes())
            if dims is not None:
                return dims
        except OSError:
            pass
    return (0, 0)


def _detect_mime(path: Path, raw_bytes: bytes) -> str:
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw_bytes[:2] == b"\xff\xd8":
        return "image/jpeg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return _EXT_TO_MIME.get(path.suffix.lower(), "application/octet-stream")


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "null":
        return None
    return s


def _dedupe_preserve(items: Sequence[Optional[str]]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = _clean_str(raw)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _clamp01(val: float) -> float:
    if val < 0.0:
        return 0.0
    if val > 1.0:
        return 1.0
    return val


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _backup_path_for(path: Path) -> Path:
    return path.with_name(f"{path.name}.bak")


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
    Uniformly parse Gemini JSON annotations across both schemas:
      - `multi_brand_tiles` & `yamaha_tiles`: `ymin, xmin, ymax, xmax` in `[0..1000]`
      - `gemini_ic_tiles`: `x0, y0, x1, y1` in `[0..1]`
    Returns `(gemini_objects, audit_summary, audit_stats)`.
    """
    wf = float(max(0, width))
    hf = float(max(0, height))

    audit_summary = str(data.get("audit_summary") or data.get("summary") or "").strip()

    audit_stats: Optional[Dict[str, int]] = None
    if any(k in data for k in ("added_count", "removed_count", "reclassified_count", "adjusted_count")):
        audit_stats = {
            "added_count": int(data.get("added_count") or 0),
            "removed_count": int(data.get("removed_count") or 0),
            "reclassified_count": int(data.get("reclassified_count") or 0),
            "adjusted_count": int(data.get("adjusted_count") or 0),
        }

    objects_out: List[Dict[str, Any]] = []
    raw_objects = data.get("objects")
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
        pins = raw_pins if isinstance(raw_pins, list) else []

        objects_out.append({
            "index": len(objects_out),
            "cls": str(obj.get("cls") or obj.get("type") or "unknown").strip().lower(),
            "norm_bbox": norm_bbox,
            "px_bbox": px_bbox,
            "refdes": _clean_str(obj.get("refdes")),
            "value": _clean_str(obj.get("value")),
            "part_number": _clean_str(obj.get("part_number")),
            "notes": _clean_str(obj.get("notes")),
            "pins": pins,
        })

    return objects_out, audit_summary, audit_stats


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


@dataclass
class _TileRecord:
    item_id: str
    tile_id: str
    dataset: str
    dataset_name: str
    brand: str
    brand_name: str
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
    raw_yolo_txt: str
    class_counts: Dict[str, int]
    gemini_classes: Set[str]
    part_numbers: List[str]
    refdes_list: List[str]
    audit_summary: str
    audit_stats: Optional[Dict[str, int]]
    notes: str
    search_blob: str
    dataset_dir: Optional[Path] = None
    label_path: Optional[Path] = None
    annotation_path: Optional[Path] = None
    ground_truth_path: Optional[Path] = None
    has_backup: bool = False
    editable_layers: List[str] = field(default_factory=list)
    summary_dict: Dict[str, Any] = field(default_factory=dict)

    def build_summary_dict(self) -> Dict[str, Any]:
        enc_id = quote(self.item_id, safe=":")
        yolo_count = len(self.yolo_labels)
        gemini_count = len(self.gemini_objects)
        ext_count = len(self.external_ports)
        if yolo_count > 0:
            label_count = yolo_count
        elif ext_count > 0:
            label_count = ext_count
        else:
            label_count = gemini_count

        return {
            "item_id": self.item_id,
            "tile_id": self.tile_id,
            "dataset": self.dataset,
            "dataset_name": self.dataset_name,
            "brand": self.brand,
            "brand_name": self.brand_name,
            "split": self.split,
            "kind": self.kind,
            "source_schematic": self.source_schematic,
            "width": self.width,
            "height": self.height,
            "crop_xywh": self.crop_xywh,
            "label_count": label_count,
            "yolo_label_count": yolo_count,
            "gemini_object_count": gemini_count,
            "external_port_count": ext_count,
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
            "raw_yolo_txt": self.raw_yolo_txt,
            "audit_stats": self.audit_stats,
            "overlay_urls": overlay_urls,
            "editable": True,
            "has_backup": self.has_backup,
            "editable_layers": list(self.editable_layers),
        })
        return detail


class TrainingDataCatalog:
    """Thread-safe, lazily-initialized catalog of real-schematic training datasets."""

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
        self._summary_cache: Optional[Dict[str, Any]] = None
        self._class_names: Tuple[str, ...] = ()
        self._id_to_class: Dict[int, str] = {}
        self._class_pin_names: Dict[str, Tuple[str, ...]] = {}

        self._thumb_lock = threading.Lock()
        self._thumb_cache: "OrderedDict[Tuple[str, str, int], Tuple[bytes, int, int]]" = OrderedDict()

        self._layer_cache_lock = threading.Lock()
        self._layer_cache: "OrderedDict[Tuple[str, int, str], Dict[str, Any]]" = OrderedDict()
        self._layer_item_locks_guard = threading.Lock()
        self._layer_item_locks: Dict[str, threading.Lock] = {}

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def reset(self) -> None:
        """Clear cached catalog, thumbnail cache, and layer cache (primarily for tests)."""
        with self._load_lock:
            self._loaded = False
            self._items = []
            self._items_by_id = {}
            self._summary_cache = None
            self._training_root = None
        with self._thumb_lock:
            self._thumb_cache.clear()
        with self._layer_cache_lock:
            self._layer_cache.clear()
        with self._layer_item_locks_guard:
            self._layer_item_locks.clear()

    # ------------------------------------------------------------------
    # Path safety helpers
    # ------------------------------------------------------------------

    def _safe_resolve(self, dataset_dir: Path, raw_path: Optional[str]) -> Optional[Path]:
        """Resolve a manifest-relative path strictly inside `self._training_root`."""
        if not raw_path or self._training_root is None:
            return None
        norm = str(raw_path).strip().replace("\\", "/")
        if not norm or "\x00" in norm or norm.startswith("/"):
            return None
        parts = Path(norm).parts
        if ".." in parts:
            return None

        if norm.startswith("training/"):
            candidate = (self._training_root / norm[len("training/"):]).resolve()
        else:
            candidate = (dataset_dir / norm).resolve()

        if not candidate.is_relative_to(self._training_root):
            return None
        return candidate

    def _find_overlay(
        self,
        dataset_dir: Path,
        subdir: str,
        stem: str,
        fallback_dataset_dir: Optional[Path] = None,
        fallback_stem: Optional[str] = None,
    ) -> Optional[Path]:
        if not stem or not _SAFE_TILE_RE.match(stem) or ".." in stem:
            return None
        for ext in (".png", ".jpg", ".jpeg"):
            cand = self._safe_resolve(dataset_dir, f"{subdir}/{stem}{ext}")
            if cand is not None and cand.is_file():
                return cand
        if fallback_dataset_dir is not None and fallback_stem:
            if _SAFE_TILE_RE.match(fallback_stem) and ".." not in fallback_stem:
                for ext in (".png", ".jpg", ".jpeg"):
                    cand = self._safe_resolve(fallback_dataset_dir, f"{subdir}/{fallback_stem}{ext}")
                    if cand is not None and cand.is_file():
                        return cand
        return None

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
    # Lazy indexing
    # ------------------------------------------------------------------

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._load_unlocked()
            self._loaded = True

    def _load_unlocked(self) -> None:
        self._training_root = self._training_root_raw.resolve()
        self._class_names, self._id_to_class, self._class_pin_names = _get_vision_schema()

        items: List[_TileRecord] = []
        items.extend(self._index_multi_brand_tiles())
        items.extend(self._index_yamaha_tiles())
        items.extend(self._index_external_port_examples())
        items.extend(self._index_gemini_ic_tiles())

        self._items = items
        self._items_by_id = {rec.item_id: rec for rec in items}
        self._summary_cache = self._build_summary(items)

    def _make_record(
        self,
        *,
        dataset: str,
        tile_id: str,
        brand: str,
        brand_name: str,
        split: str,
        kind: str,
        source_schematic: str,
        width: int,
        height: int,
        crop_xywh: Optional[List[int]],
        raw_image_path: Path,
        pass1_overlay_path: Optional[Path],
        pass2_overlay_path: Optional[Path],
        label_path: Optional[Path],
        annotation_path: Optional[Path],
        dataset_dir: Optional[Path] = None,
        ground_truth_path: Optional[Path] = None,
        external_ports_raw: Optional[Sequence[Any]] = None,
        notes: str = "",
    ) -> _TileRecord:
        if width <= 0 or height <= 0:
            width, height = _read_image_dimensions_header(raw_image_path)

        raw_yolo_txt = ""
        if label_path is not None and label_path.is_file():
            try:
                raw_yolo_txt = label_path.read_text(encoding="utf-8")
            except OSError:
                raw_yolo_txt = ""

        yolo_labels = _parse_yolo_pose_txt(
            raw_yolo_txt,
            width,
            height,
            self._id_to_class,
            self._class_pin_names,
        )

        gemini_objects: List[Dict[str, Any]] = []
        audit_summary = ""
        audit_stats: Optional[Dict[str, int]] = None
        ann_external_ports_raw: Optional[Sequence[Any]] = None
        if annotation_path is not None and annotation_path.is_file():
            try:
                ann_data = json.loads(annotation_path.read_text(encoding="utf-8"))
                if isinstance(ann_data, dict):
                    gemini_objects, audit_summary, audit_stats = _parse_gemini_annotation(
                        ann_data, width, height
                    )
                    if isinstance(ann_data.get("external_ports"), list):
                        ann_external_ports_raw = ann_data["external_ports"]
            except (OSError, ValueError):
                pass

        eff_ports_raw = external_ports_raw if external_ports_raw is not None else ann_external_ports_raw
        external_ports = (
            _parse_external_ports(eff_ports_raw, width, height)
            if eff_ports_raw
            else []
        )

        # Compute sorted class_counts from YOLO labels (or Gemini objects if no YOLO labels)
        raw_counts: Dict[str, int] = {}
        for lbl in yolo_labels:
            cname = lbl["cls"]
            raw_counts[cname] = raw_counts.get(cname, 0) + 1
        gemini_classes: Set[str] = {obj["cls"] for obj in gemini_objects if obj.get("cls")}
        if not raw_counts and gemini_objects:
            for obj in gemini_objects:
                cname = obj["cls"]
                raw_counts[cname] = raw_counts.get(cname, 0) + 1
        class_counts = dict(sorted(raw_counts.items(), key=lambda kv: (-kv[1], kv[0])))

        part_numbers = _dedupe_preserve([obj.get("part_number") for obj in gemini_objects])
        refdes_list = _dedupe_preserve([obj.get("refdes") for obj in gemini_objects])
        port_tokens = [
            f"{p.get('label_name', '')} {p.get('pin_number') or ''}".strip()
            for p in external_ports
        ]

        dataset_name = _DATASET_META[dataset]["name"]
        item_id = f"{dataset}:{tile_id}"

        search_parts = [
            item_id,
            tile_id,
            dataset,
            dataset_name,
            brand,
            brand_name,
            source_schematic,
            audit_summary,
            notes,
            *refdes_list,
            *part_numbers,
            *port_tokens,
        ]
        search_blob = "\n".join(p for p in search_parts if p).lower()

        has_backup = any(
            p is not None and _backup_path_for(p).is_file()
            for p in (label_path, annotation_path, ground_truth_path)
        )
        editable_layers: List[str] = []
        if label_path is not None:
            editable_layers.append("yolo")
        if annotation_path is not None:
            editable_layers.append("gemini")
        if ground_truth_path is not None or external_ports:
            editable_layers.append("ports")

        rec = _TileRecord(
            item_id=item_id,
            tile_id=tile_id,
            dataset=dataset,
            dataset_name=dataset_name,
            brand=brand,
            brand_name=brand_name,
            split=split,
            kind=kind,
            source_schematic=source_schematic,
            width=int(width),
            height=int(height),
            crop_xywh=crop_xywh,
            raw_image_path=raw_image_path,
            pass1_overlay_path=pass1_overlay_path,
            pass2_overlay_path=pass2_overlay_path,
            yolo_labels=yolo_labels,
            gemini_objects=gemini_objects,
            external_ports=external_ports,
            raw_yolo_txt=raw_yolo_txt,
            class_counts=class_counts,
            gemini_classes=gemini_classes,
            part_numbers=part_numbers,
            refdes_list=refdes_list,
            audit_summary=audit_summary,
            audit_stats=audit_stats,
            notes=notes,
            search_blob=search_blob,
            dataset_dir=dataset_dir,
            label_path=label_path,
            annotation_path=annotation_path,
            ground_truth_path=ground_truth_path,
            has_backup=has_backup,
            editable_layers=editable_layers,
        )
        rec.summary_dict = rec.build_summary_dict()
        return rec

    def _index_multi_brand_tiles(self) -> List[_TileRecord]:
        assert self._training_root is not None
        ds = "multi_brand_tiles"
        ds_dir = (self._training_root / ds).resolve()
        manifest_path = ds_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(manifest, dict):
            return []

        brands_meta = manifest.get("brands") if isinstance(manifest.get("brands"), dict) else {}
        yamaha_dir = (self._training_root / "yamaha_tiles").resolve()
        out: List[_TileRecord] = []

        for entry in manifest.get("tiles") or []:
            if not isinstance(entry, dict):
                continue
            tile_id = str(entry.get("tile_id") or "").strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or ".." in tile_id:
                continue

            img_path = self._safe_resolve(ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue

            brand = str(entry.get("brand") or "unknown").strip().lower()
            binfo = brands_meta.get(brand) if isinstance(brands_meta.get(brand), dict) else {}
            brand_name = str(binfo.get("name") or _CANONICAL_BRAND_NAMES.get(brand) or brand.title())
            source_schematic = str(binfo.get("source_schematic") or "")

            split = str(entry.get("split") or "train").strip().lower()
            is_hn = bool(entry.get("hard_negative", False))
            kind = "hard_negative" if is_hn else "circuit"

            width = int(entry.get("w") or 0)
            height = int(entry.get("h") or 0)
            crop_xywh: Optional[List[int]] = None
            if all(entry.get(k) is not None for k in ("x", "y", "w", "h")):
                crop_xywh = [int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])]

            raw_lbl_entry = entry.get("label_path")
            if raw_lbl_entry:
                lbl_path = self._safe_resolve(ds_dir, raw_lbl_entry)
            else:
                lbl_path = self._safe_resolve(ds_dir, f"labels_distilled/{tile_id}.txt")
            ann_path = self._safe_resolve(ds_dir, entry.get("annotation_path"))

            reuse_id = _clean_str(entry.get("reuse_yamaha_id"))
            pass1 = self._find_overlay(
                ds_dir,
                "pass1_overlays",
                tile_id,
                fallback_dataset_dir=yamaha_dir if reuse_id else None,
                fallback_stem=reuse_id,
            )
            pass2 = self._find_overlay(
                ds_dir,
                "pass2_overlays",
                tile_id,
                fallback_dataset_dir=yamaha_dir if reuse_id else None,
                fallback_stem=reuse_id,
            )

            out.append(
                self._make_record(
                    dataset=ds,
                    tile_id=tile_id,
                    brand=brand,
                    brand_name=brand_name,
                    split=split,
                    kind=kind,
                    source_schematic=source_schematic,
                    width=width,
                    height=height,
                    crop_xywh=crop_xywh,
                    raw_image_path=img_path,
                    pass1_overlay_path=pass1,
                    pass2_overlay_path=pass2,
                    label_path=lbl_path,
                    annotation_path=ann_path,
                    dataset_dir=ds_dir,
                    notes=str(entry.get("notes") or "").strip(),
                )
            )
        return out

    def _index_yamaha_tiles(self) -> List[_TileRecord]:
        assert self._training_root is not None
        ds = "yamaha_tiles"
        ds_dir = (self._training_root / ds).resolve()
        manifest_path = ds_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(manifest, dict):
            return []

        source_schematic = str(manifest.get("source_schematic") or "")
        out: List[_TileRecord] = []

        for entry in manifest.get("tiles") or []:
            if not isinstance(entry, dict):
                continue
            tile_id = str(entry.get("tile_id") or "").strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or ".." in tile_id:
                continue

            img_path = self._safe_resolve(ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue

            split = str(entry.get("split") or "train").strip().lower()
            is_hn = bool(entry.get("hard_negative", False))
            kind = "hard_negative" if is_hn else "circuit"

            width = int(entry.get("w") or 0)
            height = int(entry.get("h") or 0)
            crop_xywh: Optional[List[int]] = None
            if all(entry.get(k) is not None for k in ("x", "y", "w", "h")):
                crop_xywh = [int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])]

            raw_lbl_entry = entry.get("label_path")
            if raw_lbl_entry:
                lbl_path = self._safe_resolve(ds_dir, raw_lbl_entry)
            else:
                lbl_path = self._safe_resolve(ds_dir, f"labels_distilled/{tile_id}.txt")
            ann_path = self._safe_resolve(ds_dir, entry.get("annotation_path"))
            pass1 = self._find_overlay(ds_dir, "pass1_overlays", tile_id)
            pass2 = self._find_overlay(ds_dir, "pass2_overlays", tile_id)

            out.append(
                self._make_record(
                    dataset=ds,
                    tile_id=tile_id,
                    brand="yamaha",
                    brand_name=_CANONICAL_BRAND_NAMES["yamaha"],
                    split=split,
                    kind=kind,
                    source_schematic=source_schematic,
                    width=width,
                    height=height,
                    crop_xywh=crop_xywh,
                    raw_image_path=img_path,
                    pass1_overlay_path=pass1,
                    pass2_overlay_path=pass2,
                    label_path=lbl_path,
                    annotation_path=ann_path,
                    dataset_dir=ds_dir,
                    notes=str(entry.get("notes") or "").strip(),
                )
            )
        return out

    def _index_gemini_ic_tiles(self) -> List[_TileRecord]:
        assert self._training_root is not None
        ds = "gemini_ic_tiles"
        ds_dir = (self._training_root / ds).resolve()
        manifest_path = ds_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        entries = manifest if isinstance(manifest, list) else (manifest.get("tiles") or [])

        out: List[_TileRecord] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            tile_id = str(entry.get("tile_id") or "").strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or ".." in tile_id:
                continue

            img_path = self._safe_resolve(ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                img_path = self._safe_resolve(ds_dir, f"images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue

            width = height = 0
            size = entry.get("size")
            if isinstance(size, list) and len(size) == 2:
                try:
                    width, height = int(size[0]), int(size[1])
                except (TypeError, ValueError):
                    width = height = 0

            # Prefer richer distilled YOLO-pose labels; fallback to raw labels/
            distilled_lbl = self._safe_resolve(ds_dir, f"labels_distilled/{tile_id}.txt")
            if distilled_lbl is not None and distilled_lbl.is_file():
                lbl_path = distilled_lbl
            elif entry.get("label_path"):
                lbl_path = self._safe_resolve(ds_dir, entry.get("label_path"))
            else:
                lbl_path = self._safe_resolve(
                    ds_dir,
                    f"labels_distilled/{tile_id}.txt"
                    if (ds_dir / "labels_distilled").is_dir()
                    else f"labels/{tile_id}.txt",
                )

            ann_cand = self._safe_resolve(ds_dir, f"annotations/{tile_id}.json")
            ann_path = ann_cand if (ann_cand is not None and ann_cand.is_file()) else None

            out.append(
                self._make_record(
                    dataset=ds,
                    tile_id=tile_id,
                    brand="gemini_ic",
                    brand_name=_CANONICAL_BRAND_NAMES["gemini_ic"],
                    split="train",
                    kind="circuit",
                    source_schematic="Gemini DIP/SIP IC Tile Set",
                    width=width,
                    height=height,
                    crop_xywh=None,
                    raw_image_path=img_path,
                    pass1_overlay_path=None,
                    pass2_overlay_path=None,
                    label_path=lbl_path,
                    annotation_path=ann_path,
                    dataset_dir=ds_dir,
                    notes="",
                )
            )
        return out

    def _index_external_port_examples(self) -> List[_TileRecord]:
        assert self._training_root is not None
        ds = "external_port_examples"
        ds_dir = (self._training_root / ds).resolve()
        manifest_path = ds_dir / "manifest.json"
        if not manifest_path.is_file():
            return []
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        if not isinstance(manifest, dict):
            return []

        out: List[_TileRecord] = []
        for entry in manifest.get("examples") or []:
            if not isinstance(entry, dict):
                continue
            tile_id = str(entry.get("id") or entry.get("tile_id") or "").strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or ".." in tile_id:
                continue

            img_path = self._safe_resolve(ds_dir, entry.get("image") or f"images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue

            gt_data: Dict[str, Any] = dict(entry)
            gt_path = self._safe_resolve(ds_dir, entry.get("ground_truth") or f"ground_truth/{tile_id}.json")
            if gt_path is not None and gt_path.is_file():
                try:
                    loaded_gt = json.loads(gt_path.read_text(encoding="utf-8"))
                    if isinstance(loaded_gt, dict):
                        gt_data = loaded_gt
                except (OSError, ValueError):
                    pass

            brand = str(gt_data.get("brand") or entry.get("brand") or "unknown").strip().lower()
            brand_name = _CANONICAL_BRAND_NAMES.get(brand, brand.title())
            source_schematic = str(gt_data.get("source_schematic") or entry.get("source_schematic") or "")
            width = int(gt_data.get("width") or entry.get("width") or 0)
            height = int(gt_data.get("height") or entry.get("height") or 0)

            crop_raw = gt_data.get("source_crop_xywh") or entry.get("source_crop_xywh")
            crop_xywh: Optional[List[int]] = None
            if isinstance(crop_raw, list) and len(crop_raw) == 4:
                try:
                    crop_xywh = [int(v) for v in crop_raw]
                except (TypeError, ValueError):
                    crop_xywh = None

            ports_raw = gt_data.get("ports") if isinstance(gt_data.get("ports"), list) else (entry.get("ports") or [])
            notes = str(gt_data.get("notes") or entry.get("notes") or "").strip()

            out.append(
                self._make_record(
                    dataset=ds,
                    tile_id=tile_id,
                    brand=brand,
                    brand_name=brand_name,
                    split="val",
                    kind="external_ports",
                    source_schematic=source_schematic,
                    width=width,
                    height=height,
                    crop_xywh=crop_xywh,
                    raw_image_path=img_path,
                    pass1_overlay_path=None,
                    pass2_overlay_path=None,
                    label_path=None,
                    annotation_path=None,
                    dataset_dir=ds_dir,
                    ground_truth_path=gt_path,
                    external_ports_raw=ports_raw,
                    notes=notes,
                )
            )
        return out

    def _build_summary(self, items: Sequence[_TileRecord]) -> Dict[str, Any]:
        total_tiles = len(items)
        total_yolo = 0
        total_gemini = 0
        total_ports = 0

        ds_counts: Dict[str, Dict[str, int]] = {
            ds: {"count": 0, "train": 0, "val": 0} for ds in _DATASET_ORDER
        }
        brand_counts: Dict[str, int] = {}
        brand_names: Dict[str, str] = {}
        split_counts: Dict[str, int] = {}
        kind_counts: Dict[str, int] = {}
        class_counts: Dict[int, int] = {idx: 0 for idx in range(len(self._class_names))}

        for rec in items:
            total_yolo += len(rec.yolo_labels)
            total_gemini += len(rec.gemini_objects)
            total_ports += len(rec.external_ports)

            ds_entry = ds_counts.setdefault(rec.dataset, {"count": 0, "train": 0, "val": 0})
            ds_entry["count"] += 1
            if rec.split == "train":
                ds_entry["train"] += 1
            elif rec.split == "val":
                ds_entry["val"] += 1

            brand_counts[rec.brand] = brand_counts.get(rec.brand, 0) + 1
            brand_names.setdefault(rec.brand, rec.brand_name)
            split_counts[rec.split] = split_counts.get(rec.split, 0) + 1
            kind_counts[rec.kind] = kind_counts.get(rec.kind, 0) + 1

            for lbl in rec.yolo_labels:
                cid = int(lbl["class_id"])
                if cid in class_counts:
                    class_counts[cid] += 1

        datasets_out = [
            {
                "id": ds,
                "name": _DATASET_META[ds]["name"],
                "description": _DATASET_META[ds]["description"],
                "count": ds_counts[ds]["count"],
                "train": ds_counts[ds]["train"],
                "val": ds_counts[ds]["val"],
            }
            for ds in _DATASET_ORDER
        ]

        ordered_brands = [b for b in _BRAND_ORDER if brand_counts.get(b, 0) > 0]
        ordered_brands.extend(sorted(b for b in brand_counts if b not in ordered_brands))
        brands_out = [
            {"id": b, "name": brand_names[b], "count": brand_counts[b]}
            for b in ordered_brands
        ]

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
            "total_tiles": total_tiles,
            "total_yolo_labels": total_yolo,
            "total_gemini_objects": total_gemini,
            "total_external_ports": total_ports,
            "datasets": datasets_out,
            "brands": brands_out,
            "splits": splits_out,
            "kinds": kinds_out,
            "classes": classes_out,
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_summary(self) -> Dict[str, Any]:
        self._ensure_loaded()
        assert self._summary_cache is not None
        return self._summary_cache

    def list_items(
        self,
        *,
        dataset: Optional[str] = None,
        brand: Optional[str] = None,
        split: Optional[str] = None,
        kind: Optional[str] = None,
        cls: Optional[str] = None,
        q: Optional[str] = None,
        page: int = 1,
        page_size: int = 24,
    ) -> Dict[str, Any]:
        self._ensure_loaded()

        ds_f = dataset.strip().lower() if dataset and dataset.strip() else None
        brand_f = brand.strip().lower() if brand and brand.strip() else None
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
            if ds_f and rec.dataset != ds_f:
                continue
            if brand_f and rec.brand != brand_f:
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
        return rec.build_detail_dict()

    def get_item_detail(self, item_id: str) -> Dict[str, Any]:
        """Alias for `get_item(item_id)` returning complete editable tile metadata."""
        return self.get_item(item_id)

    # ------------------------------------------------------------------
    # Label editing, one-time backup, atomic persistence & revert
    # ------------------------------------------------------------------

    def _verify_within_root(self, path: Path) -> Path:
        assert self._training_root is not None
        if ".." in path.parts:
            raise InvalidItemIdError(f"Path traversal rejected: {path}")
        parent_resolved = path.parent.resolve()
        if not parent_resolved.is_relative_to(self._training_root):
            raise InvalidItemIdError("Target directory escapes training root")
        if path.exists() or path.is_symlink():
            if not path.resolve().is_relative_to(self._training_root):
                raise InvalidItemIdError("Target path escapes training root")
        resolved = path.resolve()
        if not resolved.is_relative_to(self._training_root):
            raise InvalidItemIdError("Resolved path escapes training root")
        return resolved

    def _atomic_write_bytes(self, target: Path, data: bytes) -> None:
        self._verify_within_root(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify after mkdir in case parent was created or traversed
        self._verify_within_root(target)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(target.parent),
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(str(tmp_path), str(target))
            tmp_path = None
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def _ensure_backup_once(self, target: Path, fallback_original: bytes = b"") -> None:
        """Create a one-time `.bak` sibling backup before the first edit to `target`."""
        self._verify_within_root(target)
        bak_path = _backup_path_for(target)
        self._verify_within_root(bak_path)
        if bak_path.exists():
            return
        original_bytes = target.read_bytes() if target.is_file() else fallback_original
        self._atomic_write_bytes(bak_path, original_bytes)

    def _serialize_yolo_boxes(
        self,
        raw_boxes: Any,
        width: int,
        height: int,
    ) -> str:
        if not isinstance(raw_boxes, list):
            raise InvalidLabelDataError("'yolo_boxes' must be a list")

        class_to_id = {name: idx for idx, name in enumerate(self._class_names)}
        wf = float(width) if width > 0 else 0.0
        hf = float(height) if height > 0 else 0.0
        lines: List[str] = []

        for idx, box in enumerate(raw_boxes):
            if not isinstance(box, dict):
                raise InvalidLabelDataError(f"yolo_boxes[{idx}] must be an object")

            # 1. Validate class name / class_id against canonical 0..19 schema
            raw_cls = box.get("cls")
            raw_cid = box.get("class_id")
            if raw_cls is not None:
                if not isinstance(raw_cls, str) or not raw_cls.strip():
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid class name {raw_cls!r}")
                cname = raw_cls.strip().lower()
                if cname not in class_to_id:
                    raise InvalidLabelDataError(
                        f"yolo_boxes[{idx}]: unknown YOLO class {raw_cls!r}; expected one of {self._class_names}"
                    )
                cid = class_to_id[cname]
                if raw_cid is not None:
                    if isinstance(raw_cid, bool) or not isinstance(raw_cid, int):
                        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid class_id {raw_cid!r}")
                    if raw_cid != cid:
                        raise InvalidLabelDataError(
                            f"yolo_boxes[{idx}]: class_id {raw_cid} mismatches cls {cname!r} ({cid})"
                        )
            elif raw_cid is not None:
                if isinstance(raw_cid, bool) or not isinstance(raw_cid, int) or raw_cid not in self._id_to_class:
                    raise InvalidLabelDataError(
                        f"yolo_boxes[{idx}]: class_id {raw_cid!r} out of range 0..{len(self._class_names) - 1}"
                    )
                cid = raw_cid
                cname = self._id_to_class[cid]
            else:
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: missing 'cls' or 'class_id'")

            # 2. Validate and clamp normalized bbox (cx, cy, w, h) to [0, 1]
            cx = cy = bw = bh = None
            if all(k in box and box[k] is not None for k in ("cx", "cy", "w", "h")):
                vals = [box["cx"], box["cy"], box["w"], box["h"]]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite bbox coordinates")
                cx_in, cy_in, bw_in, bh_in = (float(v) for v in vals)
                if not (0.0 <= cx_in <= 1.0 and 0.0 <= cy_in <= 1.0 and 0.0 < bw_in <= 1.0 and 0.0 < bh_in <= 1.0):
                    raise InvalidLabelDataError(
                        f"yolo_boxes[{idx}]: normalized bbox (cx,cy,w,h)=({cx_in},{cy_in},{bw_in},{bh_in}) out of range"
                    )
                if "x" in box and box["x"] is not None:
                    if not _is_finite_number(box["x"]) or not (0.0 <= float(box["x"]) <= 1.0):
                        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: x coordinate out of [0, 1]")
                if "y" in box and box["y"] is not None:
                    if not _is_finite_number(box["y"]) or not (0.0 <= float(box["y"]) <= 1.0):
                        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: y coordinate out of [0, 1]")
                x0 = _clamp01(cx_in - 0.5 * bw_in)
                x1 = _clamp01(cx_in + 0.5 * bw_in)
                y0 = _clamp01(cy_in - 0.5 * bh_in)
                y1 = _clamp01(cy_in + 0.5 * bh_in)
                bw = x1 - x0
                bh = y1 - y0
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            elif all(k in box and box[k] is not None for k in ("x", "y", "w", "h")):
                vals = [box["x"], box["y"], box["w"], box["h"]]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite x/y/w/h coordinates")
                nx_in, ny_in, nw_in, nh_in = (float(v) for v in vals)
                if not (0.0 <= nx_in <= 1.0 and 0.0 <= ny_in <= 1.0 and 0.0 < nw_in <= 1.0 and 0.0 < nh_in <= 1.0):
                    raise InvalidLabelDataError(
                        f"yolo_boxes[{idx}]: normalized bbox (x,y,w,h)=({nx_in},{ny_in},{nw_in},{nh_in}) out of range"
                    )
                x0 = _clamp01(nx_in)
                y0 = _clamp01(ny_in)
                x1 = _clamp01(nx_in + nw_in)
                y1 = _clamp01(ny_in + nh_in)
                bw = x1 - x0
                bh = y1 - y0
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            elif isinstance(box.get("norm_bbox"), list) and len(box["norm_bbox"]) == 4:
                vals = box["norm_bbox"]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite norm_bbox")
                nx_in, ny_in, nw_in, nh_in = (float(v) for v in vals)
                if not (0.0 <= nx_in <= 1.0 and 0.0 <= ny_in <= 1.0 and 0.0 < nw_in <= 1.0 and 0.0 < nh_in <= 1.0):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: norm_bbox out of [0, 1]")
                x0 = _clamp01(nx_in)
                y0 = _clamp01(ny_in)
                x1 = _clamp01(nx_in + nw_in)
                y1 = _clamp01(ny_in + nh_in)
                bw = x1 - x0
                bh = y1 - y0
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            elif isinstance(box.get("bbox"), list) and len(box["bbox"]) == 4:
                vals = box["bbox"]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite bbox")
                cx_in, cy_in, bw_in, bh_in = (float(v) for v in vals)
                if not (0.0 <= cx_in <= 1.0 and 0.0 <= cy_in <= 1.0 and 0.0 < bw_in <= 1.0 and 0.0 < bh_in <= 1.0):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: bbox out of [0, 1]")
                x0 = _clamp01(cx_in - 0.5 * bw_in)
                x1 = _clamp01(cx_in + 0.5 * bw_in)
                y0 = _clamp01(cy_in - 0.5 * bh_in)
                y1 = _clamp01(cy_in + 0.5 * bh_in)
                bw = x1 - x0
                bh = y1 - y0
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            elif isinstance(box.get("px_bbox"), list) and len(box["px_bbox"]) == 4 and wf > 0 and hf > 0:
                vals = box["px_bbox"]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite px_bbox")
                px0, py0, pbw, pbh = (float(v) for v in vals)
                if not (0.0 <= px0 <= wf and 0.0 <= py0 <= hf and 0.0 < pbw <= wf and 0.0 < pbh <= hf):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: px_bbox out of image bounds")
                x0 = _clamp01(px0 / wf)
                y0 = _clamp01(py0 / hf)
                x1 = _clamp01((px0 + pbw) / wf)
                y1 = _clamp01((py0 + pbh) / hf)
                bw = x1 - x0
                bh = y1 - y0
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
            else:
                raise InvalidLabelDataError(
                    f"yolo_boxes[{idx}]: missing valid bbox ((cx,cy,w,h), (x,y,w,h), norm_bbox, bbox, or px_bbox)"
                )

            if bw <= 0.0 or bh <= 0.0:
                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: clamped bounding box has zero area")

            cx = _clamp01(cx)
            cy = _clamp01(cy)
            bw = _clamp01(bw)
            bh = _clamp01(bh)

            # 3. Validate up to 4 keypoints (x, y, vis in {0, 1, 2})
            slots: List[Tuple[float, float, int]] = [(0.0, 0.0, 0)] * 4
            raw_kps = box.get("keypoints")
            if raw_kps is not None:
                if not isinstance(raw_kps, list):
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: keypoints must be a list")
                if len(raw_kps) > 4:
                    raise InvalidLabelDataError(f"yolo_boxes[{idx}]: at most 4 keypoints allowed, got {len(raw_kps)}")

                pin_names = self._class_pin_names.get(cname, ())
                used_slots: Set[int] = set()
                for seq_i, kp in enumerate(raw_kps):
                    if isinstance(kp, (list, tuple)) and len(kp) == 3:
                        kx_raw, ky_raw, kvis_raw = kp
                        slot = seq_i
                    elif isinstance(kp, dict):
                        kx_raw = kp.get("x", 0.0)
                        ky_raw = kp.get("y", 0.0)
                        kvis_raw = kp.get("vis", 2)
                        raw_slot = kp.get("slot")
                        if raw_slot is not None:
                            if isinstance(raw_slot, bool) or not isinstance(raw_slot, int):
                                raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid keypoint slot {raw_slot!r}")
                            slot = raw_slot
                        else:
                            kname = _clean_str(kp.get("name"))
                            if kname and kname in pin_names:
                                slot = pin_names.index(kname)
                            else:
                                slot = seq_i
                                while slot in used_slots and slot < 4:
                                    slot += 1
                    else:
                        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid keypoint entry at {seq_i}")

                    if slot < 0 or slot >= 4 or slot in used_slots:
                        raise InvalidLabelDataError(f"yolo_boxes[{idx}]: invalid or duplicate keypoint slot {slot}")

                    if isinstance(kvis_raw, bool) or not isinstance(kvis_raw, int) or kvis_raw not in (0, 1, 2):
                        raise InvalidLabelDataError(
                            f"yolo_boxes[{idx}]: keypoint visibility must be 0, 1, or 2; got {kvis_raw!r}"
                        )
                    kvis = int(kvis_raw)
                    if kvis == 0:
                        if kx_raw is not None and not _is_finite_number(kx_raw):
                            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint x")
                        if ky_raw is not None and not _is_finite_number(ky_raw):
                            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint y")
                        slots[slot] = (0.0, 0.0, 0)
                    else:
                        if not _is_finite_number(kx_raw) or not _is_finite_number(ky_raw):
                            raise InvalidLabelDataError(f"yolo_boxes[{idx}]: non-finite keypoint coords")
                        kx = float(kx_raw)
                        ky = float(ky_raw)
                        if not (0.0 <= kx <= 1.0 and 0.0 <= ky <= 1.0):
                            raise InvalidLabelDataError(
                                f"yolo_boxes[{idx}]: keypoint ({kx}, {ky}) out of [0, 1] range"
                            )
                        slots[slot] = (_clamp01(kx), _clamp01(ky), kvis)
                    used_slots.add(slot)

            kpt_str = " ".join(f"{kx:.6f} {ky:.6f} {kv}" for kx, ky, kv in slots)
            lines.append(f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {kpt_str}")

        return ("\n".join(lines) + "\n") if lines else ""

    def _serialize_gemini_objects(
        self,
        raw_objects: Any,
        existing_data: Dict[str, Any],
        dataset: str,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        if not isinstance(raw_objects, list):
            raise InvalidLabelDataError("'gemini_objects' must be a list")

        valid_classes = set(self._class_names) | set(_EXTENDED_GEMINI_CLASSES)
        wf = float(width) if width > 0 else 0.0
        hf = float(height) if height > 0 else 0.0

        # Preserve existing schema convention (0..1 x0/y0/x1/y1 vs 0..1000 xmin/ymin/xmax/ymax)
        existing_objs = existing_data.get("objects")
        use_unit_xyxy: Optional[bool] = None
        if isinstance(existing_objs, list):
            for ex in existing_objs:
                if isinstance(ex, dict):
                    if all(k in ex for k in ("x0", "y0", "x1", "y1")):
                        use_unit_xyxy = True
                        break
                    if all(k in ex for k in ("xmin", "ymin", "xmax", "ymax")):
                        use_unit_xyxy = False
                        break
        if use_unit_xyxy is None:
            use_unit_xyxy = dataset == "gemini_ic_tiles"

        out_objs: List[Dict[str, Any]] = []
        for idx, obj in enumerate(raw_objects):
            if not isinstance(obj, dict):
                raise InvalidLabelDataError(f"gemini_objects[{idx}] must be an object")

            raw_cls = obj.get("cls")
            raw_type = obj.get("type")
            cls_str = _clean_str(raw_cls)
            type_str = _clean_str(raw_type)
            if cls_str and type_str and cls_str.lower() != type_str.lower():
                raise InvalidLabelDataError(
                    f"gemini_objects[{idx}]: conflicting 'cls' ({cls_str!r}) and 'type' ({type_str!r})"
                )
            cname = (cls_str or type_str or "").lower()
            if not cname or cname not in valid_classes:
                raise InvalidLabelDataError(f"gemini_objects[{idx}]: invalid class/type {cname!r}")

            # Parse bbox from norm_bbox, bbox, x0/y0/x1/y1, xmin/ymin/xmax/ymax, or px_bbox
            nx0 = ny0 = nx1 = ny1 = None
            bbox_val = obj.get("bbox")
            if isinstance(obj.get("norm_bbox"), list) and len(obj["norm_bbox"]) == 4:
                vals = obj["norm_bbox"]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite norm_bbox")
                bx, by, bw, bh = (float(v) for v in vals)
                if not (0.0 <= bx <= 1.0 and 0.0 <= by <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: norm_bbox out of [0, 1]")
                nx0, ny0 = _clamp01(bx), _clamp01(by)
                nx1, ny1 = _clamp01(bx + bw), _clamp01(by + bh)
            elif isinstance(bbox_val, list) and len(bbox_val) == 4:
                if not all(_is_finite_number(v) for v in bbox_val):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite bbox")
                bx, by, bw, bh = (float(v) for v in bbox_val)
                if not (0.0 <= bx <= 1.0 and 0.0 <= by <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: bbox out of [0, 1]")
                nx0, ny0 = _clamp01(bx), _clamp01(by)
                nx1, ny1 = _clamp01(bx + bw), _clamp01(by + bh)
            elif isinstance(bbox_val, dict):
                if all(k in bbox_val for k in ("x", "y", "w", "h")):
                    vals = [bbox_val["x"], bbox_val["y"], bbox_val["w"], bbox_val["h"]]
                    if not all(_is_finite_number(v) for v in vals):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite bbox")
                    bx, by, bw, bh = (float(v) for v in vals)
                    if not (0.0 <= bx <= 1.0 and 0.0 <= by <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: bbox out of [0, 1]")
                    nx0, ny0 = _clamp01(bx), _clamp01(by)
                    nx1, ny1 = _clamp01(bx + bw), _clamp01(by + bh)
                elif all(k in bbox_val for k in ("x0", "y0", "x1", "y1")):
                    vals = [bbox_val["x0"], bbox_val["y0"], bbox_val["x1"], bbox_val["y1"]]
                    if not all(_is_finite_number(v) for v in vals):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite bbox")
                    nx0, ny0, nx1, ny1 = (float(v) for v in vals)
                    if not (0.0 <= nx0 <= 1.0 and 0.0 <= ny0 <= 1.0 and 0.0 <= nx1 <= 1.0 and 0.0 <= ny1 <= 1.0):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: bbox x0/y0/x1/y1 out of [0, 1]")
                elif all(k in bbox_val for k in ("xmin", "ymin", "xmax", "ymax")):
                    vals = [bbox_val["xmin"], bbox_val["ymin"], bbox_val["xmax"], bbox_val["ymax"]]
                    if not all(_is_finite_number(v) for v in vals):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite bbox")
                    x0m, y0m, x1m, y1m = (float(v) for v in vals)
                    if not (0.0 <= x0m <= 1000.0 and 0.0 <= y0m <= 1000.0 and 0.0 <= x1m <= 1000.0 and 0.0 <= y1m <= 1000.0):
                        raise InvalidLabelDataError(f"gemini_objects[{idx}]: bbox xmin/ymin/xmax/ymax out of [0, 1000]")
                    nx0, ny0, nx1, ny1 = x0m / 1000.0, y0m / 1000.0, x1m / 1000.0, y1m / 1000.0
                else:
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: invalid bbox dict")
            elif all(k in obj and obj[k] is not None for k in ("x0", "y0", "x1", "y1")):
                vals = [obj["x0"], obj["y0"], obj["x1"], obj["y1"]]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite x0/y0/x1/y1")
                nx0, ny0, nx1, ny1 = (float(v) for v in vals)
                if not (0.0 <= nx0 <= 1.0 and 0.0 <= ny0 <= 1.0 and 0.0 <= nx1 <= 1.0 and 0.0 <= ny1 <= 1.0):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: x0/y0/x1/y1 out of [0, 1]")
            elif all(k in obj and obj[k] is not None for k in ("xmin", "ymin", "xmax", "ymax")):
                vals = [obj["xmin"], obj["ymin"], obj["xmax"], obj["ymax"]]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite xmin/ymin/xmax/ymax")
                x0m, y0m, x1m, y1m = (float(v) for v in vals)
                if not (0.0 <= x0m <= 1000.0 and 0.0 <= y0m <= 1000.0 and 0.0 <= x1m <= 1000.0 and 0.0 <= y1m <= 1000.0):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: xmin/ymin/xmax/ymax out of [0, 1000]")
                nx0, ny0, nx1, ny1 = x0m / 1000.0, y0m / 1000.0, x1m / 1000.0, y1m / 1000.0
            elif isinstance(obj.get("px_bbox"), list) and len(obj["px_bbox"]) == 4 and wf > 0 and hf > 0:
                vals = obj["px_bbox"]
                if not all(_is_finite_number(v) for v in vals):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: non-finite px_bbox")
                px0, py0, pbw, pbh = (float(v) for v in vals)
                if not (0.0 <= px0 <= wf and 0.0 <= py0 <= hf and 0.0 < pbw <= wf and 0.0 < pbh <= hf):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: px_bbox out of image bounds")
                nx0, ny0 = _clamp01(px0 / wf), _clamp01(py0 / hf)
                nx1, ny1 = _clamp01((px0 + pbw) / wf), _clamp01((py0 + pbh) / hf)
            else:
                raise InvalidLabelDataError(f"gemini_objects[{idx}]: missing valid bbox")

            if nx1 <= nx0 or ny1 <= ny0:
                raise InvalidLabelDataError(f"gemini_objects[{idx}]: bounding box must have positive width and height")

            refdes = _clean_str(obj.get("refdes"))
            value = _clean_str(obj.get("value"))
            part_number = _clean_str(obj.get("part_number"))
            notes = _clean_str(obj.get("notes"))

            raw_pins = obj.get("pins") if "pins" in obj else obj.get("ports")
            pins_out: List[Any] = []
            if raw_pins is not None:
                if not isinstance(raw_pins, list):
                    raise InvalidLabelDataError(f"gemini_objects[{idx}]: pins/ports must be a list")
                pins_out = list(raw_pins)

            if use_unit_xyxy:
                entry: Dict[str, Any] = {
                    "cls": cname,
                    "x0": round(_clamp01(nx0), 6),
                    "y0": round(_clamp01(ny0), 6),
                    "x1": round(_clamp01(nx1), 6),
                    "y1": round(_clamp01(ny1), 6),
                    "refdes": refdes,
                    "part_number": part_number,
                    "pins": pins_out,
                }
            else:
                xmin_i = max(0, min(1000, int(round(nx0 * 1000.0))))
                ymin_i = max(0, min(1000, int(round(ny0 * 1000.0))))
                xmax_i = max(0, min(1000, int(round(nx1 * 1000.0))))
                ymax_i = max(0, min(1000, int(round(ny1 * 1000.0))))
                if xmax_i <= xmin_i:
                    if xmin_i < 1000:
                        xmax_i = xmin_i + 1
                    else:
                        xmin_i = 999
                        xmax_i = 1000
                if ymax_i <= ymin_i:
                    if ymin_i < 1000:
                        ymax_i = ymin_i + 1
                    else:
                        ymin_i = 999
                        ymax_i = 1000
                entry = {
                    "cls": cname,
                    "ymin": ymin_i,
                    "xmin": xmin_i,
                    "ymax": ymax_i,
                    "xmax": xmax_i,
                    "refdes": refdes,
                    "part_number": part_number,
                }
                if pins_out:
                    entry["pins"] = pins_out

            if value is not None:
                entry["value"] = value
            if notes is not None:
                entry["notes"] = notes

            out_objs.append(entry)

        return out_objs

    def _serialize_external_ports(
        self,
        raw_ports: Any,
        width: int,
        height: int,
    ) -> List[Dict[str, Any]]:
        if not isinstance(raw_ports, list):
            raise InvalidLabelDataError("'external_ports' must be a list")

        wf = float(width) if width > 0 else 0.0
        hf = float(height) if height > 0 else 0.0
        out_ports: List[Dict[str, Any]] = []

        for idx, pt in enumerate(raw_ports):
            if not isinstance(pt, dict):
                raise InvalidLabelDataError(f"external_ports[{idx}] must be an object")

            if "x" in pt and "y" in pt and pt["x"] is not None and pt["y"] is not None:
                if not _is_finite_number(pt["x"]) or not _is_finite_number(pt["y"]):
                    raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite (x, y)")
                px = float(pt["x"])
                py = float(pt["y"])
                if px < 0.0 or py < 0.0 or (wf > 0 and px > wf) or (hf > 0 and py > hf):
                    raise InvalidLabelDataError(
                        f"external_ports[{idx}]: coordinates ({px}, {py}) out of image bounds ({wf}, {hf})"
                    )
            elif "norm_x" in pt and "norm_y" in pt and pt["norm_x"] is not None and pt["norm_y"] is not None:
                if not _is_finite_number(pt["norm_x"]) or not _is_finite_number(pt["norm_y"]):
                    raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite (norm_x, norm_y)")
                nx = float(pt["norm_x"])
                ny = float(pt["norm_y"])
                if not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0):
                    raise InvalidLabelDataError(f"external_ports[{idx}]: norm coordinates out of [0, 1]")
                px = nx * (wf if wf > 0 else 1.0)
                py = ny * (hf if hf > 0 else 1.0)
            else:
                raise InvalidLabelDataError(f"external_ports[{idx}]: missing (x, y) or (norm_x, norm_y)")

            raw_label = pt.get("label_name") if pt.get("label_name") is not None else pt.get("label")
            label_str = str(raw_label or "").strip()
            pin_number = _clean_str(pt.get("pin_number"))
            edge_side = str(pt.get("edge_side") or "").strip().upper()
            if edge_side not in _VALID_EDGE_SIDES:
                raise InvalidLabelDataError(
                    f"external_ports[{idx}]: invalid edge_side {edge_side!r}; expected one of {sorted(_VALID_EDGE_SIDES)}"
                )
            kind = str(pt.get("kind") or "terminal_post").strip().lower()
            if not _SAFE_PORT_KIND_RE.match(kind):
                raise InvalidLabelDataError(f"external_ports[{idx}]: invalid port kind {kind!r}")

            entry: Dict[str, Any] = {
                "x": round(px, 2),
                "y": round(py, 2),
                "pin_number": pin_number,
                "label": label_str,
                "edge_side": edge_side,
                "kind": kind,
            }
            if pt.get("radius") is not None:
                if not _is_finite_number(pt["radius"]):
                    raise InvalidLabelDataError(f"external_ports[{idx}]: non-finite radius")
                rad = float(pt["radius"])
                max_rad = max(wf, hf, 1000.0)
                if rad <= 0.0 or rad > max_rad:
                    raise InvalidLabelDataError(f"external_ports[{idx}]: radius {rad} out of valid range")
                entry["radius"] = round(rad, 2)
            out_ports.append(entry)

        return out_ports

    def _reindex_record_unlocked(self, rec: _TileRecord) -> _TileRecord:
        """Re-read ONLY `rec`'s label/annotation files from disk and update catalog caches."""
        ports_raw: Optional[Sequence[Any]] = None
        notes = rec.notes
        if rec.ground_truth_path is not None and rec.ground_truth_path.is_file():
            try:
                gt_data = json.loads(rec.ground_truth_path.read_text(encoding="utf-8"))
                if isinstance(gt_data, dict):
                    if isinstance(gt_data.get("ports"), list):
                        ports_raw = gt_data["ports"]
                    if "notes" in gt_data:
                        notes = str(gt_data.get("notes") or "").strip()
            except (OSError, ValueError):
                pass

        updated = self._make_record(
            dataset=rec.dataset,
            tile_id=rec.tile_id,
            brand=rec.brand,
            brand_name=rec.brand_name,
            split=rec.split,
            kind=rec.kind,
            source_schematic=rec.source_schematic,
            width=rec.width,
            height=rec.height,
            crop_xywh=rec.crop_xywh,
            raw_image_path=rec.raw_image_path,
            pass1_overlay_path=rec.pass1_overlay_path,
            pass2_overlay_path=rec.pass2_overlay_path,
            label_path=rec.label_path,
            annotation_path=rec.annotation_path,
            dataset_dir=rec.dataset_dir,
            ground_truth_path=rec.ground_truth_path,
            external_ports_raw=ports_raw,
            notes=notes,
        )

        new_items = list(self._items)
        replaced = False
        for i, existing in enumerate(new_items):
            if existing.item_id == updated.item_id:
                new_items[i] = updated
                replaced = True
                break
        if not replaced:
            new_items.append(updated)

        self._items = new_items
        self._items_by_id[updated.item_id] = updated
        self._summary_cache = self._build_summary(new_items)
        return updated

    def save_item_labels(self, item_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate, back up once (`.bak`), and atomically persist edited labels for `item_id`.
        Supports updating `yolo_boxes`, `gemini_objects`, and/or `external_ports`.
        Re-indexes ONLY the modified tile and refreshes summary totals under lock.
        """
        self._validate_item_id(item_id)
        if not isinstance(payload, dict):
            raise InvalidLabelDataError("Request body must be a JSON object")

        has_yolo = ("yolo_boxes" in payload and payload["yolo_boxes"] is not None) or (
            "yolo_labels" in payload and payload["yolo_labels"] is not None
        )
        has_gemini = "gemini_objects" in payload and payload["gemini_objects"] is not None
        has_ports = "external_ports" in payload and payload["external_ports"] is not None
        if not (has_yolo or has_gemini or has_ports):
            raise InvalidLabelDataError(
                "Payload must provide at least one of 'yolo_boxes', 'gemini_objects', or 'external_ports'"
            )

        self._ensure_loaded()
        assert self._training_root is not None

        with self._load_lock:
            rec = self._items_by_id.get(item_id)
            if rec is None:
                raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")

            # Phase 1: Validate & serialize ALL requested layers before any disk mutation
            writes: List[Tuple[Path, bytes, bytes]] = []

            if has_yolo:
                if rec.label_path is None:
                    raise InvalidLabelDataError(
                        f"Tile {item_id} belongs to dataset {rec.dataset!r} which does not use YOLO-pose .txt labels"
                    )
                self._verify_within_root(rec.label_path)
                raw_yolo = payload["yolo_boxes"] if "yolo_boxes" in payload and payload["yolo_boxes"] is not None else payload["yolo_labels"]
                yolo_txt = self._serialize_yolo_boxes(raw_yolo, rec.width, rec.height)
                writes.append((rec.label_path, yolo_txt.encode("utf-8"), b""))

            ann_data_cache: Optional[Dict[str, Any]] = None
            ann_dirty = False

            if has_gemini:
                if rec.annotation_path is None:
                    raise InvalidLabelDataError(f"Tile {item_id} does not have a Gemini annotation JSON file")
                self._verify_within_root(rec.annotation_path)
                if rec.annotation_path.is_file():
                    try:
                        loaded = json.loads(rec.annotation_path.read_text(encoding="utf-8"))
                        ann_data_cache = loaded if isinstance(loaded, dict) else {}
                    except (OSError, ValueError) as exc:
                        raise InvalidLabelDataError(f"Existing Gemini JSON is unreadable: {exc}") from exc
                else:
                    ann_data_cache = {}
                serialized_gemini = self._serialize_gemini_objects(
                    payload["gemini_objects"],
                    ann_data_cache,
                    rec.dataset,
                    rec.width,
                    rec.height,
                )
                ann_data_cache["objects"] = serialized_gemini
                ann_dirty = True

            if has_ports:
                serialized_ports = self._serialize_external_ports(
                    payload["external_ports"],
                    rec.width,
                    rec.height,
                )
                if rec.ground_truth_path is not None:
                    self._verify_within_root(rec.ground_truth_path)
                    fallback_gt_bytes = b""
                    if rec.ground_truth_path.is_file():
                        try:
                            loaded_gt = json.loads(rec.ground_truth_path.read_text(encoding="utf-8"))
                            gt_data = loaded_gt if isinstance(loaded_gt, dict) else {}
                        except (OSError, ValueError) as exc:
                            raise InvalidLabelDataError(f"Existing external ports JSON is unreadable: {exc}") from exc
                    else:
                        gt_data = {
                            "id": rec.tile_id,
                            "brand": rec.brand,
                            "source_schematic": rec.source_schematic,
                            "width": rec.width,
                            "height": rec.height,
                            "notes": rec.notes,
                            "ports": [
                                {
                                    "x": p["x"],
                                    "y": p["y"],
                                    "pin_number": p.get("pin_number"),
                                    "label": p.get("label_name", ""),
                                    "edge_side": p.get("edge_side", ""),
                                    "kind": p.get("kind", "terminal_post"),
                                    **({"radius": p["radius"]} if "radius" in p else {}),
                                }
                                for p in rec.external_ports
                            ],
                        }
                        fallback_gt_bytes = (json.dumps(gt_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                    gt_data["ports"] = serialized_ports
                    if isinstance(payload.get("notes"), str):
                        gt_data["notes"] = payload["notes"].strip()
                    gt_bytes = (json.dumps(gt_data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                    writes.append((rec.ground_truth_path, gt_bytes, fallback_gt_bytes))
                elif rec.annotation_path is not None:
                    self._verify_within_root(rec.annotation_path)
                    if ann_data_cache is None:
                        if rec.annotation_path.is_file():
                            try:
                                loaded = json.loads(rec.annotation_path.read_text(encoding="utf-8"))
                                ann_data_cache = loaded if isinstance(loaded, dict) else {}
                            except (OSError, ValueError) as exc:
                                raise InvalidLabelDataError(f"Existing Gemini JSON is unreadable: {exc}") from exc
                        else:
                            ann_data_cache = {}
                    ann_data_cache["external_ports"] = serialized_ports
                    ann_dirty = True
                else:
                    raise InvalidLabelDataError(f"Tile {item_id} does not support external_ports persistence")

            if ann_dirty and rec.annotation_path is not None and ann_data_cache is not None:
                ann_bytes = (json.dumps(ann_data_cache, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                writes.append((rec.annotation_path, ann_bytes, b"{}\n"))

            # Phase 2: One-time backups & atomic writes
            for target_path, raw_bytes, fallback_orig in writes:
                self._ensure_backup_once(target_path, fallback_original=fallback_orig)
                self._atomic_write_bytes(target_path, raw_bytes)

            # Phase 3: Re-index ONLY the modified item and refresh summary totals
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

            restore_pairs: List[Tuple[Path, Path]] = []
            for target in (rec.label_path, rec.annotation_path, rec.ground_truth_path):
                if target is None:
                    continue
                bak = _backup_path_for(target)
                if bak.is_file():
                    self._verify_within_root(target)
                    self._verify_within_root(bak)
                    restore_pairs.append((target, bak))

            if not restore_pairs:
                raise BackupNotFoundError(f"No .bak backup found for training tile: {item_id}")

            for target, bak in restore_pairs:
                bak_bytes = bak.read_bytes()
                self._atomic_write_bytes(target, bak_bytes)
                bak.unlink()

            updated = self._reindex_record_unlocked(rec)
            return updated.build_detail_dict()

    def _resolve_item_and_path(
        self,
        item_id: str,
        *,
        variant: str = "raw",
    ) -> Tuple[_TileRecord, Path]:
        """Validate `item_id` & `variant` and return `(record, resolved_path)` inside `training_root`."""
        self._validate_item_id(item_id)
        var = (variant or "raw").strip().lower()
        if var not in _VALID_VARIANTS:
            raise InvalidVariantError(
                f"Invalid image variant {variant!r}; expected one of {_VALID_VARIANTS}"
            )

        self._ensure_loaded()
        assert self._training_root is not None
        rec = self._items_by_id.get(item_id)
        if rec is None:
            raise TrainingItemNotFoundError(f"Training tile not found: {item_id}")

        if var == "raw":
            img_path = rec.raw_image_path
        elif var == "pass1":
            if rec.pass1_overlay_path is None:
                raise OverlayNotFoundError(f"No pass1 overlay available for {item_id}")
            img_path = rec.pass1_overlay_path
        else:
            if rec.pass2_overlay_path is None:
                raise OverlayNotFoundError(f"No pass2 overlay available for {item_id}")
            img_path = rec.pass2_overlay_path

        resolved = img_path.resolve()
        if not resolved.is_relative_to(self._training_root) or not resolved.is_file():
            raise TrainingItemNotFoundError(f"Image file missing or outside training root for {item_id}")
        return rec, resolved

    def _get_item_layer_lock(self, item_id: str) -> threading.Lock:
        with self._layer_item_locks_guard:
            lock = self._layer_item_locks.get(item_id)
            if lock is None:
                lock = threading.Lock()
                self._layer_item_locks[item_id] = lock
            return lock

    @staticmethod
    def _build_fullres_layer_images(
        *,
        raw_bytes: bytes,
        filename: str,
        content_type: str,
        schematic: Dict[str, Any],
        meta: Dict[str, Any],
        vector_svg: str,
        previews: Dict[str, str],
        ocr_tokens: Sequence[Dict[str, Any]],
    ) -> Dict[str, Tuple[bytes, str, int, int]]:
        """Lazily build all 9 native-resolution PNG layer images using `render_fullres_layer`."""
        from .fullres_previews import render_fullres_layer

        layer_images: Dict[str, Tuple[bytes, str, int, int]] = {}
        for layer_name in SUPPORTED_FULLRES_LAYERS:
            img_bytes, media_type, w, h = render_fullres_layer(
                layer_name,
                raw_bytes=raw_bytes,
                filename=filename,
                content_type=content_type,
                schematic=schematic,
                meta=meta,
                vector_svg=vector_svg,
                previews=previews,
                ocr_tokens=ocr_tokens,
            )
            if media_type != "image/png":
                from .fullres_previews import _encode_bgr_png, decode_native_bgr

                bgr_orig = decode_native_bgr(
                    raw_bytes,
                    page_rotation_deg=int(meta.get("page_rotation_deg") or 0) % 360,
                )
                oh, ow = bgr_orig.shape[:2]
                img_bytes = _encode_bgr_png(bgr_orig, compress_level=1)
                media_type = "image/png"
                w, h = int(ow), int(oh)
            layer_images[layer_name] = (img_bytes, media_type, int(w), int(h))
        return layer_images

    def _get_or_compute_layer_entry(
        self,
        item_id: str,
        *,
        refresh: bool = False,
    ) -> Tuple[_TileRecord, Dict[str, Any], bool, float]:
        """Thread-safe bounded LRU lookup/compute with per-item lock to deduplicate concurrent CV runs."""
        t0 = time.perf_counter()
        rec, resolved = self._resolve_item_and_path(item_id, variant="raw")
        try:
            image_mtime_ns = int(resolved.stat().st_mtime_ns)
        except OSError as exc:
            raise TrainingItemNotFoundError(f"Image file missing for {item_id}") from exc

        model_sig = _compute_model_signature(self._weights_dir)
        cache_key = (item_id, image_mtime_ns, model_sig)

        if not refresh:
            with self._layer_cache_lock:
                cached_entry = self._layer_cache.get(cache_key)
                if cached_entry is not None:
                    self._layer_cache.move_to_end(cache_key)
                    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    return rec, cached_entry, True, elapsed_ms

        item_lock = self._get_item_layer_lock(item_id)
        with item_lock:
            try:
                image_mtime_ns = int(resolved.stat().st_mtime_ns)
            except OSError as exc:
                raise TrainingItemNotFoundError(f"Image file missing for {item_id}") from exc
            model_sig = _compute_model_signature(self._weights_dir)
            cache_key = (item_id, image_mtime_ns, model_sig)

            if not refresh:
                with self._layer_cache_lock:
                    cached_entry = self._layer_cache.get(cache_key)
                    if cached_entry is not None:
                        self._layer_cache.move_to_end(cache_key)
                        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        return rec, cached_entry, True, elapsed_ms

            raw_bytes = resolved.read_bytes()
            orig_mime = _detect_mime(resolved, raw_bytes)

            # Strictly lazy imports — NEVER loaded at module import or FastAPI cold startup
            from .cv_pipeline import extract_schematic_from_gif
            from .erc_validator import run_erc
            from .models import CVOptions
            from .netlist import extract_topology

            opts = CVOptions(
                use_vision_model=True,
                enable_ocr=True,
                auto_deskew=True,
            )
            cv_res = extract_schematic_from_gif(
                raw_bytes,
                filename=resolved.name,
                options=opts,
            )

            sch = cv_res["schematic"]
            sch_dict = sch.model_dump() if hasattr(sch, "model_dump") else dict(sch)
            topo = extract_topology(sch)
            erc = run_erc(sch, topo)
            erc_dict = erc.model_dump() if hasattr(erc, "model_dump") else dict(erc)

            meta = dict(cv_res.get("meta") or {})
            previews = dict(cv_res.get("previews") or {})
            ocr_tokens = list(cv_res.get("ocr_tokens") or [])
            vector_summary = dict(cv_res.get("vector_summary") or {})
            vector_svg = str(cv_res.get("vector_svg") or "")

            layer_images = self._build_fullres_layer_images(
                raw_bytes=raw_bytes,
                filename=resolved.name,
                content_type=orig_mime,
                schematic=sch_dict,
                meta=meta,
                vector_svg=vector_svg,
                previews=previews,
                ocr_tokens=ocr_tokens,
            )

            if (
                meta.get("cropped")
                or meta.get("large_sheet_tiled")
                or int(meta.get("page_rotation_deg") or 0) % 360 != 0
            ):
                underlay_image = previews.get("original") or (
                    "data:image/png;base64,"
                    + base64.b64encode(layer_images["original"][0]).decode("ascii")
                )
            else:
                underlay_image = (
                    f"data:{orig_mime};base64,"
                    + base64.b64encode(raw_bytes).decode("ascii")
                )

            enc_id = quote(rec.item_id, safe="")
            preview_urls = {
                layer_name: f"/api/training-data/items/{enc_id}/layers/image/{layer_name}"
                for layer_name in SUPPORTED_FULLRES_LAYERS
            }

            compute_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base_payload: Dict[str, Any] = {
                "item_id": rec.item_id,
                "job_id": f"training:{rec.item_id}",
                "filename": resolved.name,
                "title": sch_dict.get("title") or rec.tile_id,
                "dataset": rec.dataset,
                "dataset_name": rec.dataset_name,
                "brand": rec.brand,
                "brand_name": rec.brand_name,
                "split": rec.split,
                "kind": rec.kind,
                "schematic": sch_dict,
                "erc": erc_dict,
                "meta": meta,
                "ocr_tokens": ocr_tokens,
                "vector_summary": vector_summary,
                "preview_urls": preview_urls,
                "previews": previews,
                "underlay_image": underlay_image,
                "gif_b64": underlay_image,
                "compute_ms": compute_ms,
            }

            entry: Dict[str, Any] = {
                "payload": base_payload,
                "layer_images": layer_images,
            }

            with self._layer_cache_lock:
                stale_keys = [k for k in self._layer_cache if k[0] == item_id and k != cache_key]
                for sk in stale_keys:
                    self._layer_cache.pop(sk, None)
                self._layer_cache[cache_key] = entry
                self._layer_cache.move_to_end(cache_key)
                while len(self._layer_cache) > self._max_layer_cache:
                    self._layer_cache.popitem(last=False)

            return rec, entry, False, compute_ms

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
        rec, entry, was_cached, elapsed_ms = self._get_or_compute_layer_entry(
            item_id,
            refresh=refresh,
        )
        current_rec = self._items_by_id.get(rec.item_id, rec)
        resp = dict(entry["payload"])
        resp["ground_truth_summary"] = {
            "yolo_count": len(current_rec.yolo_labels),
            "gemini_count": len(current_rec.gemini_objects),
            "port_count": len(current_rec.external_ports),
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
        layer_clean = (layer_name or "").strip().lower()
        if layer_clean not in SUPPORTED_FULLRES_LAYERS:
            raise InvalidLayerError(
                f"Unsupported visualization layer {layer_name!r}; expected one of {SUPPORTED_FULLRES_LAYERS}"
            )

        _, entry, _, _ = self._get_or_compute_layer_entry(item_id, refresh=False)
        layer_images = entry.get("layer_images") or {}
        if layer_clean not in layer_images:
            raise InvalidLayerError(f"Visualization layer unavailable: {layer_clean!r}")
        return layer_images[layer_clean]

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

        thumb_i = int(thumb or 0)
        if thumb_i <= 0:
            raw_bytes = resolved.read_bytes()
            media_type = _detect_mime(resolved, raw_bytes)
            dims = parse_png_dimensions(raw_bytes) or parse_jpeg_dimensions(raw_bytes)
            if dims is not None:
                w, h = dims
            else:
                w, h = rec.width, rec.height
            return raw_bytes, media_type, int(w), int(h)

        max_dim = max(64, min(1200, thumb_i))
        cache_key = (item_id, var, max_dim)
        with self._thumb_lock:
            cached = self._thumb_cache.get(cache_key)
            if cached is not None:
                self._thumb_cache.move_to_end(cache_key)
                jpeg_bytes, cw, ch = cached
                return jpeg_bytes, "image/jpeg", cw, ch

        raw_bytes = resolved.read_bytes()
        cv2 = _get_cv2()
        np = _get_np()
        arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if arr is None:
            raise RuntimeError(f"Failed to decode image for thumbnail: {item_id}")

        oh, ow = arr.shape[:2]
        longest = max(ow, oh)
        if longest > max_dim and longest > 0:
            scale = float(max_dim) / float(longest)
            tw = max(1, int(round(ow * scale)))
            th = max(1, int(round(oh * scale)))
            resized = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            tw, th = int(ow), int(oh)
            resized = arr

        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise RuntimeError(f"Failed to encode JPEG thumbnail: {item_id}")
        jpeg_bytes = buf.tobytes()

        with self._thumb_lock:
            self._thumb_cache[cache_key] = (jpeg_bytes, tw, th)
            self._thumb_cache.move_to_end(cache_key)
            while len(self._thumb_cache) > self._max_thumb_cache:
                self._thumb_cache.popitem(last=False)

        return jpeg_bytes, "image/jpeg", tw, th
