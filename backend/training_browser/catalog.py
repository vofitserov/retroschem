"""
Lazy-loaded Unified Training Data Browser catalog: dataset/brand/split discovery,
on-demand per-tile hydration, summary aggregation, filtering, pagination, and
item detail assembly.

Design invariants:
- Pure Python stdlib at module import time (plus lightweight `backend.common`
  registries, `.errors`, `.editor`, `.images`, and `.parsers`). NEVER scans disk,
  reads manifests/images, or imports `training.*` / `cv2` / `numpy` /
  `backend.vision_model` at import or startup.
- Lazily loads `training/catalog.json` on the first request under a thread-safe
  double-checked lock (~50ms cold for 5,300+ tiles), hydrating full per-tile
  boxes/keypoints/OCR tokens on demand.

Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

from ..common.dataset_registry import (
    BRAND_ORDER as _BRAND_ORDER,
    BRAND_ORIGINS as _BRAND_ORIGINS,
    CANONICAL_BRAND_NAMES as _CANONICAL_BRAND_NAMES,
    DATASET_META as _DATASET_META,
    DATASET_ORDER as _DATASET_ORDER,
    clean_str as _clean_str,
    dedupe_preserve as _dedupe_preserve,
)
from ..common.image_headers import read_image_dimensions_header
from .editor import (
    _backup_path_for,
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
    normalize_image_variant,
    resolve_variant_image_path,
)
from .parsers import (
    parse_external_ports,
    parse_gemini_annotation,
    parse_ocr_tokens_from_annotation,
    parse_yolo_pose_txt,
    parse_yolo_text_txt,
)

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_TRAINING_ROOT = _BACKEND_DIR.parent / "training"

_SPLIT_ORDER: Tuple[str, ...] = ("train", "val", "eval")
_KIND_ORDER: Tuple[str, ...] = (
    "circuit",
    "hard_negative",
    "external_ports",
    "ocr_text",
    "synth_circuit",
    "synth_text",
)

_SAFE_DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_SAFE_TILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _get_vision_schema() -> Tuple[Tuple[str, ...], Dict[int, str], Dict[str, Tuple[str, ...]]]:
    """Lazily import canonical YOLO-pose class names, ID map, and pin names on first catalog load.

    Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
    Inputs: None.
    Outputs: Tuple (CLASS_NAMES, ID_TO_CLASS, CLASS_PIN_NAMES) from backend.vision_model.schema.
    """
    from ..vision_model.schema import CLASS_NAMES, CLASS_PIN_NAMES, ID_TO_CLASS

    return CLASS_NAMES, ID_TO_CLASS, CLASS_PIN_NAMES


# ---------------------------------------------------------------------------
# Tile record & TrainingDataCatalog
# ---------------------------------------------------------------------------

@dataclass
class _TileRecord:
    """In-memory catalog entry representing one real or synthetic training tile and its annotations.

    Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
    """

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
        """Serialize compact tile metadata, counts, and image URLs for paginated list responses.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None (uses fields on self).
        Outputs: Summary dict with item/dataset/brand/split fields, label counts, URLs, and flags.
        """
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
        """Serialize full hydrated tile detail including boxes, ports, OCR tokens, and overlay URLs.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None (uses self.summary_dict and hydrated annotation lists).
        Outputs: Detail dict merging summary metadata with full editable annotations and overlay URLs.
        """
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
    """Thread-safe, lazily-initialized unified catalog of real & synthetic training datasets.

    Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
    """

    def __init__(
        self,
        training_root: Optional[Path] = None,
        *,
        max_thumb_cache: int = 256,
        max_layer_cache: int = 16,
        weights_dir: Optional[Path] = None,
    ) -> None:
        """Initialize an unloaded catalog facade and bounded image/layer caches with zero disk I/O.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: training_root (Optional[Path]) root training dir; max_thumb_cache (int);
            max_layer_cache (int); weights_dir (Optional[Path]) ONNX weights dir for cache signatures.
        Outputs: None (sets up locks, empty index structures, and TileImageCache).
        """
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
        """Return whether the catalog index has been lazily loaded into memory.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None.
        Outputs: Boolean True once catalog loading has completed, else False.
        """
        return self._loaded

    @property
    def training_root(self) -> Path:
        """Return the resolved training root directory without triggering catalog load."""
        return self._training_root if self._training_root is not None else self._training_root_raw.resolve()

    def reset(self) -> None:
        """Clear in-memory catalog records, summary caches, and image/layer LRU caches.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None.
        Outputs: None (resets catalog to unloaded state under lock and clears TileImageCache).
        """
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
        """Join a catalog-relative path under training_root with pure-string traversal rejection.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: rel_path (Optional[str]) relative path string from catalog.json.
        Outputs: Joined Path under self._training_root, or None if empty, absolute, or containing '..' / null bytes.
        """
        if not rel_path or self._training_root is None:
            return None
        norm = str(rel_path).strip().replace("\\", "/")
        if not norm or "\x00" in norm or norm.startswith("/"):
            return None
        if ".." in norm.split("/"):
            return None
        return self._training_root / norm

    def _validate_item_id(self, item_id: str) -> Tuple[str, str]:
        """Validate `<dataset>:<tile_id>` syntax, reject path traversal, and verify dataset membership.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) requested composite training item identifier.
        Outputs: Tuple (dataset, tile_id); raises InvalidItemIdError or TrainingItemNotFoundError.
        """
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
        """Determine which annotation layers ('yolo', 'gemini', 'ports') a tile allows editing.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: dataset (str), editable (bool), optional label/annotation/ground_truth paths,
            and has_ports (bool).
        Outputs: Ordered list of editable layer names (empty when editable is False).
        """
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
        """Lazily load the catalog once using a thread-safe double-checked lock.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None.
        Outputs: None (populates self._items and lookup tables on first invocation).
        """
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            self._load_unlocked()
            self._loaded = True

    def _record_from_catalog_entry(self, entry: Dict[str, Any]) -> Optional[_TileRecord]:
        """Convert a single catalog.json or live-scan item dict into an unhydrated _TileRecord.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: entry (dict) raw catalog item entry with dataset, tile_id, relative paths, and counts.
        Outputs: Initialized _TileRecord with prebuilt summary_dict and search_blob, or None if invalid.
        """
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
        """Replace in-memory tile lists and lookup maps from a catalog payload dict (caller holds lock).

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: payload (dict) catalog JSON/live-scan payload; source (str) 'catalog_json' or 'live_scan'.
        Outputs: None (repopulates self._items, self._items_by_id, metadata, and clears summary caches).
        """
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
        """Load the training catalog from catalog.json or fall back to live directory scanning.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None (caller holds self._load_lock).
        Outputs: None (resolves training_root, loads vision schema, and populates in-memory items).
        """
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
        self._overlay_ingested_sheets_unlocked()

    def _overlay_ingested_sheets_unlocked(self) -> None:
        """Merge any `sources/ingested/*/sheet_manifest.json` tiles missing from catalog.json."""
        assert self._training_root is not None
        from .ingester import sheet_manifest_to_catalog_entries

        ing_dir = self._training_root / "sources" / "ingested"
        if not ing_dir.is_dir():
            return
        added = False
        for manifest_p in sorted(ing_dir.glob("*/sheet_manifest.json")):
            try:
                manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(manifest, dict) or not manifest.get("sheet_id"):
                continue
            for entry in sheet_manifest_to_catalog_entries(manifest, self._training_root):
                item_id = entry.get("item_id")
                if not item_id or item_id in self._items_by_id:
                    continue
                rec = self._record_from_catalog_entry(entry)
                if rec is not None:
                    self._items.append(rec)
                    self._items_by_id[rec.item_id] = rec
                    added = True
        if added:
            self._summary_caches = {}

    def register_ingested_sheet(self, manifest: Dict[str, Any]) -> int:
        """Incrementally add tiles from a newly ingested sheet into the in-memory catalog."""
        self._ensure_loaded()
        from .ingester import sheet_manifest_to_catalog_entries

        with self._load_lock:
            assert self._training_root is not None
            count = 0
            for entry in sheet_manifest_to_catalog_entries(manifest, self._training_root):
                rec = self._record_from_catalog_entry(entry)
                if rec is None:
                    continue
                if rec.item_id in self._items_by_id:
                    self._items = [r for r in self._items if r.item_id != rec.item_id]
                self._items.append(rec)
                self._items_by_id[rec.item_id] = rec
                count += 1
            if count:
                self._summary_caches = {}
            return count

    def resolve_item_image_path(self, item_id: str) -> Optional[Path]:
        """Resolve the raw image file path on disk for a catalog item (for issue cropping)."""
        self._ensure_loaded()
        self._validate_item_id(item_id)
        rec = self._items_by_id.get(item_id)
        if rec is None:
            return None
        resolved = rec.raw_image_path.resolve()
        if self._training_root is not None and resolved.is_relative_to(self._training_root) and resolved.is_file():
            return resolved
        return None

    def refresh_catalog(self) -> Dict[str, Any]:
        """Rebuild `training/catalog.json` from disk, reload the in-memory index, and return the summary.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: None.
        Outputs: Rebuilt 'all'-origin summary dict after atomically refreshing catalog.json and memory.
        """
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
        """Read and parse YOLO, Gemini, OCR, and external-port files for a tile within training_root.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: rec (_TileRecord) whose paths and dimensions are inspected under self._load_lock.
        Outputs: 8-tuple (raw_yolo_txt, yolo_labels, gemini_objects, external_ports, ocr_tokens,
            audit_summary, audit_stats, notes); lazily populates rec.width/height if unset.
        """
        assert self._training_root is not None

        if rec.width <= 0 or rec.height <= 0:
            resolved_img = rec.raw_image_path.resolve()
            if resolved_img.is_relative_to(self._training_root) and resolved_img.is_file():
                rec.width, rec.height = read_image_dimensions_header(resolved_img)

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
            ocr_tokens = parse_yolo_text_txt(raw_yolo_txt, rec.width, rec.height)
        else:
            yolo_labels = parse_yolo_pose_txt(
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
                        gemini_objects, parsed_summary, audit_stats = parse_gemini_annotation(
                            ann_data, rec.width, rec.height
                        )
                        if parsed_summary:
                            audit_summary = parsed_summary
                        if isinstance(ann_data.get("external_ports"), list):
                            ann_external_ports_raw = ann_data["external_ports"]
                        parsed_ocr = parse_ocr_tokens_from_annotation(ann_data, rec.width, rec.height)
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
            parse_external_ports(eff_ports_raw, rec.width, rec.height)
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
        """Hydrate full per-tile annotations from disk and recompute counts, backup flag, and search blob.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: rec (_TileRecord) target tile; force (bool) re-reading disk even if already hydrated.
        Outputs: None (mutates rec in place with parsed labels, class_counts, summary_dict, and details_loaded=True).
        """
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
        """Normalize an origin filter query string to 'real', 'synthetic', or 'all'.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: origin (Optional[str]) user-supplied origin filter.
        Outputs: Canonical origin string in {'real', 'synthetic', 'all'}.
        """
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
        """Aggregate facet counts for datasets, brands, models, splits, kinds, and YOLO classes.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: all_items (Sequence[_TileRecord]) full catalog items; origin (str) scope filter.
        Outputs: Summary payload dict with origin totals, label totals, and ordered facet lists.
        """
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
        """Return a cached origin-scoped summary or build and cache it (caller holds lock).

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: origin (Optional[str]) origin scope ('real', 'synthetic', or 'all').
        Outputs: Cached or newly built summary dict for the normalized origin.
        """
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
        """Return the cached training catalog summary for the requested origin scope.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: origin (Optional[str]) filter ('real', 'synthetic', 'all', or None).
        Outputs: Summary dict with tile/label totals and dataset/brand/model/split/kind/class facets.
        """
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
        """Filter training tiles by facet and free-text tokens and return a paginated summary page.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: Optional origin, dataset, brand, model, split, kind, cls (name or numeric ID),
            whitespace-tokenized q search string, page (1-indexed), and page_size (clamped 1..100).
        Outputs: Pagination dict containing total, page, page_size, pages, and summary items list.
        """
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
        """Validate item_id, hydrate its annotations on demand, and return the full detail payload.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) composite `<dataset>:<tile_id>` identifier.
        Outputs: Hydrated detail dict; raises InvalidItemIdError or TrainingItemNotFoundError.
        """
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
        """Return full editable tile metadata by delegating to `get_item(item_id)`.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) composite `<dataset>:<tile_id>` identifier.
        Outputs: Hydrated detail dict matching `get_item`.
        """
        return self.get_item(item_id)

    # ------------------------------------------------------------------
    # Label editing, one-time backup, atomic persistence & revert
    # ------------------------------------------------------------------

    def _reindex_record_unlocked(self, rec: _TileRecord) -> _TileRecord:
        """Force-rehydrate a single tile from disk and invalidate cached summaries (caller holds lock).

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: rec (_TileRecord) modified tile record.
        Outputs: Updated _TileRecord with refreshed counts, backup flag, and summary_dict.
        """
        self._ensure_hydrated_unlocked(rec, force=True)
        self._summary_caches = {}
        return rec

    def save_item_labels(self, item_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Validate, back up once, atomically save edited labels for a tile, and re-index it.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) editable tile ID; payload (dict) containing one or more of
            'yolo_boxes'/'yolo_labels', 'gemini_objects', or 'external_ports'.
        Outputs: Re-indexed tile detail dict; raises InvalidItemIdError, TrainingItemNotFoundError,
            or InvalidLabelDataError (including for read-only datasets).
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
        """Restore `.bak` backups for a tile, delete the backup files, and return re-indexed detail.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) composite `<dataset>:<tile_id>` identifier.
        Outputs: Re-indexed tile detail dict; raises InvalidItemIdError, TrainingItemNotFoundError,
            or BackupNotFoundError if no backup exists.
        """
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
        """Validate item_id and variant, look up the tile record, and resolve its safe image path.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) composite tile identifier; variant (str) in {'raw', 'pass1', 'pass2'}.
        Outputs: Tuple (record, resolved_path) inside training_root; raises InvalidItemIdError,
            InvalidVariantError, OverlayNotFoundError, or TrainingItemNotFoundError.
        """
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
        """Run or fetch cached 5-stage conversion results for a training tile with ground-truth counts.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) tile identifier; refresh (bool) forcing cache bypass when True.
        Outputs: Storefront-compatible conversion viewer payload augmented with ground_truth_summary,
            cached flag, and elapsed_ms timing.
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
        """Return native-resolution PNG bytes for a named 5-stage conversion layer of a tile.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str) tile identifier; layer_name (str) supported conversion layer name.
        Outputs: Tuple (png_bytes, 'image/png', width, height); raises InvalidItemIdError,
            TrainingItemNotFoundError, or InvalidLayerError.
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
        """Return pass-through raw/overlay image bytes or a cached JPEG thumbnail for a tile.

        Algorithm stage: Training Data Browser (Lazy Catalog & Query Engine).
        Inputs: item_id (str); variant (str) in {'raw', 'pass1', 'pass2'}; thumb (int) max
            dimension in pixels (0 returns original bytes, >0 resizes clamped to 64..1200).
        Outputs: Tuple (image_bytes, media_type, width, height).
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
]
