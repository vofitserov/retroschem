"""Full-schematic ingestion and adaptive tiling for R&D Studio.

Slices uploaded schematic images (or stored Storefront uploads) into overlapping
~1024px training tiles under ``training/sources/ingested/<sheet_id>/`` with a
``sheet_manifest.json`` that powers the interactive Sheet Tile Map and registers
directly into ``TrainingDataCatalog`` under dataset ``ingested_sheets``.

Design invariant: pure Python stdlib at module import time; ``cv2``, ``numpy``,
``PIL``, and the adaptive tile planner are imported lazily inside functions.

Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
"""

from __future__ import annotations

import io
import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

_SAFE_SHEET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,95}$")
_SAFE_IMG_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slugify(text: str, fallback: str = "sheet", max_len: int = 44) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned or fallback)[:max_len]


def _safe_ext(filename: str) -> str:
    ext = Path(filename or "").suffix.lower()
    return ext if ext in _SAFE_IMG_EXTS else ".png"


def _decode_image_bgr(raw_bytes: bytes) -> Any:
    """Decode PNG/JPG/GIF/BMP/WebP bytes into a BGR uint8 numpy array (lazy imports)."""
    import cv2
    import numpy as np

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is not None and bgr.size > 0:
        return bgr

    # Fallback to Pillow (handles animated/indexed GIFs and WebP cleanly)
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = im.convert("RGB")
        rgb_np = np.asarray(rgb, dtype=np.uint8)
        return cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)


def _ingested_root(training_root: Path) -> Path:
    return Path(training_root).resolve() / "sources" / "ingested"


def _validate_sheet_id(sheet_id: str) -> str:
    sid = str(sheet_id or "").strip()
    if not sid or not _SAFE_SHEET_ID_RE.match(sid) or ".." in sid:
        raise ValueError(f"Invalid sheet_id: {sheet_id!r}")
    return sid


def _decorate_manifest_urls(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Attach convenience API URLs to a sheet manifest dict (non-destructive copy)."""
    out = dict(manifest)
    sid = out.get("sheet_id", "")
    enc_sid = quote(str(sid), safe="")
    out["image_url"] = f"/api/training-data/sheets/{enc_sid}/image"
    out["preview_url"] = f"/api/training-data/sheets/{enc_sid}/image?max_dim=1800"
    tiles_out: List[Dict[str, Any]] = []
    for t in out.get("tiles") or ():
        td = dict(t)
        item_id = td.get("item_id") or f"ingested_sheets:{td.get('tile_id', '')}"
        enc_item = quote(str(item_id), safe=":")
        td["item_id"] = item_id
        td["image_url"] = f"/api/training-data/items/{enc_item}/image?variant=raw"
        td["thumb_url"] = f"/api/training-data/items/{enc_item}/image?variant=raw&thumb=420"
        tiles_out.append(td)
    out["tiles"] = tiles_out
    return out


def ingest_schematic_sheet(
    raw_bytes: bytes,
    filename: str,
    *,
    training_root: Path,
    brand: str = "",
    model: str = "",
    sheet_name: str = "",
    source_job_id: Optional[str] = None,
    overlap: float = 0.22,
    min_tile_px: int = 640,
    max_tile_px: int = 1280,
) -> Dict[str, Any]:
    """Save a full schematic image, slice it into overlapping training tiles, and write manifest.

    Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
    Inputs: Raw image bytes, original `filename`, `training_root`, optional `brand`, `model`,
        `sheet_name`, optional `source_job_id`, and tiling overlap/size bounds.
    Outputs: Sheet manifest dict with `sheet_id`, dimensions, tiling stats, and `tiles` list.
    """
    if not raw_bytes:
        raise ValueError("Uploaded schematic image is empty")

    import cv2
    from backend.vision_model.tile_planner import estimate_symbol_scale_and_plan_tiles

    bgr = _decode_image_bgr(raw_bytes)
    if bgr is None or bgr.size == 0:
        raise ValueError("Could not decode schematic image (supported: PNG, JPG, GIF, BMP, WebP)")

    img_h, img_w = int(bgr.shape[0]), int(bgr.shape[1])
    if img_w < 16 or img_h < 16:
        raise ValueError(f"Schematic image too small ({img_w}x{img_h}px)")

    stem = Path(filename or "schematic.png").stem
    clean_brand = _slugify(brand, fallback="", max_len=24) if brand.strip() else ""
    clean_model = model.strip()
    clean_sheet = sheet_name.strip() or clean_model or stem

    slug_parts = [p for p in (clean_brand, _slugify(clean_model or stem, fallback="sheet", max_len=32)) if p]
    base_slug = "_".join(slug_parts) or "sheet"
    sheet_id = f"{base_slug}_{secrets.token_hex(3)}"

    troot = Path(training_root).resolve()
    sheet_dir = _ingested_root(troot) / sheet_id
    tiles_dir = sheet_dir / "tiles"
    labels_dir = sheet_dir / "labels"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    ext = _safe_ext(filename)
    source_path = sheet_dir / f"source{ext}"
    source_path.write_bytes(raw_bytes)

    # Decide single-tile vs adaptive multi-tile slicing
    if max(img_w, img_h) <= max_tile_px + 80:
        tile_windows = [
            {
                "sub_id": "tile_r00_c00",
                "x0": 0,
                "y0": 0,
                "x1": img_w,
                "y1": img_h,
                "row": 0,
                "col": 0,
                "ink_density": 0.0,
                "edge_density": 0.0,
                "active": True,
            }
        ]
        tile_size = max(img_w, img_h)
        rows, cols = 1, 1
        total_tiles = 1
        skipped_tiles = 0
        est_sym_px = 64.0
        used_overlap = 0.0
    else:
        plan = estimate_symbol_scale_and_plan_tiles(
            bgr,
            detector=None,
            overlap=float(overlap),
            min_tile_px=int(min_tile_px),
            max_tile_px=int(max_tile_px),
            skip_empty=True,
        )
        active_wins = [w for w in plan.windows if w.active]
        if not active_wins and plan.windows:
            active_wins = list(plan.windows)
        tile_windows = [
            {
                "sub_id": w.tile_id,
                "x0": int(w.x0),
                "y0": int(w.y0),
                "x1": int(w.x1),
                "y1": int(w.y1),
                "row": int(w.row),
                "col": int(w.col),
                "ink_density": round(float(w.ink_density), 5),
                "edge_density": round(float(w.edge_density), 5),
                "active": True,
            }
            for w in active_wins
        ]
        tile_size = int(plan.tile_size)
        rows = int(plan.rows)
        cols = int(plan.cols)
        total_tiles = int(plan.total_tiles)
        skipped_tiles = max(0, total_tiles - len(tile_windows))
        est_sym_px = round(float(plan.estimated_symbol_px), 2)
        used_overlap = round(float(plan.overlap), 3)

    tiles_manifest: List[Dict[str, Any]] = []
    for win in tile_windows:
        x0, y0, x1, y1 = win["x0"], win["y0"], win["x1"], win["y1"]
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        tile_id = f"{sheet_id}_{win['sub_id']}"
        tile_fname = f"{tile_id}.png"
        tile_path = tiles_dir / tile_fname
        ok, encoded = cv2.imencode(".png", crop)
        if not ok:
            raise RuntimeError(f"Failed to encode tile PNG: {tile_id}")
        tile_path.write_bytes(encoded.tobytes())

        label_path = labels_dir / f"{tile_id}.txt"
        if not label_path.exists():
            label_path.write_text("", encoding="utf-8")

        tw, th = int(x1 - x0), int(y1 - y0)
        tiles_manifest.append(
            {
                "tile_id": tile_id,
                "item_id": f"ingested_sheets:{tile_id}",
                "sub_id": win["sub_id"],
                "filename": tile_fname,
                "image_rel": tile_path.relative_to(troot).as_posix(),
                "label_rel": label_path.relative_to(troot).as_posix(),
                "rect_px": [x0, y0, x1, y1],
                "crop_xywh": [x0, y0, tw, th],
                "width": tw,
                "height": th,
                "row": win["row"],
                "col": win["col"],
                "ink_density": win["ink_density"],
                "edge_density": win["edge_density"],
            }
        )

    brand_id = clean_brand or "custom"
    brand_display = brand.strip() or (brand_id.title() if brand_id != "custom" else "Custom")
    model_display = clean_model or clean_sheet

    manifest: Dict[str, Any] = {
        "version": "1.0",
        "sheet_id": sheet_id,
        "created_at": _utc_now_iso(),
        "source_filename": Path(filename or "schematic.png").name,
        "source_image_rel": source_path.relative_to(troot).as_posix(),
        "width": img_w,
        "height": img_h,
        "brand": brand_id,
        "brand_name": brand_display,
        "model_name": model_display,
        "sheet_name": clean_sheet,
        "source_job_id": source_job_id,
        "tile_size": tile_size,
        "overlap": used_overlap,
        "estimated_symbol_px": est_sym_px,
        "rows": rows,
        "cols": cols,
        "total_tiles": total_tiles,
        "active_tiles": len(tiles_manifest),
        "skipped_tiles": skipped_tiles,
        "tiles": tiles_manifest,
    }

    manifest_path = sheet_dir / "sheet_manifest.json"
    tmp_path = sheet_dir / "sheet_manifest.json.tmp"
    tmp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)

    return _decorate_manifest_urls(manifest)


def sheet_manifest_to_catalog_entries(
    manifest: Dict[str, Any],
    training_root: Path,
) -> List[Dict[str, Any]]:
    """Convert one ``sheet_manifest.json`` dict into ``TrainingDataCatalog`` item entries.

    Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
    Inputs: Loaded `manifest` dict and resolved `training_root`.
    Outputs: List of catalog item entry dicts ready for `TrainingDataCatalog._record_from_catalog_entry`.
    """
    troot = Path(training_root).resolve()
    sheet_id = str(manifest.get("sheet_id") or "").strip()
    brand = str(manifest.get("brand") or "custom").strip().lower()
    brand_name = str(manifest.get("brand_name") or brand.title())
    model_name = str(manifest.get("model_name") or manifest.get("sheet_name") or sheet_id)
    source_schematic = str(manifest.get("source_filename") or sheet_id)
    sheet_note = str(manifest.get("sheet_name") or "").strip()

    entries: List[Dict[str, Any]] = []
    for t in manifest.get("tiles") or ():
        if not isinstance(t, dict):
            continue
        tile_id = str(t.get("tile_id") or "").strip()
        image_rel = str(t.get("image_rel") or "").strip()
        label_rel = str(t.get("label_rel") or "").strip() or None
        if not tile_id or not image_rel:
            continue

        label_count = 0
        class_counts: Dict[str, int] = {}
        has_backup = False
        if label_rel:
            lbl_path = (troot / label_rel).resolve()
            if lbl_path.is_relative_to(troot) and lbl_path.is_file():
                has_backup = lbl_path.with_name(f"{lbl_path.name}.bak").is_file()
                try:
                    raw_txt = lbl_path.read_text(encoding="utf-8")
                    lines = [ln.strip() for ln in raw_txt.splitlines() if len(ln.strip().split()) >= 5]
                    label_count = len(lines)
                except OSError:
                    label_count = 0

        entries.append(
            {
                "item_id": f"ingested_sheets:{tile_id}",
                "tile_id": tile_id,
                "dataset": "ingested_sheets",
                "dataset_name": "Studio Ingested Sheets",
                "origin": "real",
                "task": "pose",
                "editable": True,
                "brand": brand,
                "brand_name": brand_name,
                "schematic_id": sheet_id,
                "model_name": model_name,
                "split": "train",
                "kind": "circuit",
                "source_schematic": source_schematic,
                "width": int(t.get("width") or 0),
                "height": int(t.get("height") or 0),
                "crop_xywh": t.get("crop_xywh"),
                "raw_image_rel": image_rel,
                "label_rel": label_rel,
                "yolo_label_count": label_count,
                "gemini_object_count": 0,
                "external_port_count": 0,
                "ocr_text_count": 0,
                "class_counts": class_counts,
                "gemini_classes": [],
                "part_numbers": [],
                "refdes_list": [],
                "search_tokens": [sheet_id, sheet_note, source_schematic, brand_name, model_name],
                "audit_summary": f"Ingested sheet tile ({t.get('sub_id', '')})",
                "notes": sheet_note,
                "has_backup": has_backup,
            }
        )
    return entries


def list_ingested_sheets(training_root: Path) -> List[Dict[str, Any]]:
    """List all ingested schematic sheets under ``training/sources/ingested/``, newest first.

    Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
    Inputs: `training_root` path.
    Outputs: List of decorated sheet manifest dicts sorted descending by `created_at`.
    """
    root = _ingested_root(training_root)
    if not root.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for manifest_path in root.glob("*/sheet_manifest.json"):
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("sheet_id"):
                out.append(_decorate_manifest_urls(data))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda d: str(d.get("created_at") or ""), reverse=True)
    return out


def get_ingested_sheet(training_root: Path, sheet_id: str) -> Dict[str, Any]:
    """Load one ingested sheet manifest by ``sheet_id``.

    Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
    Inputs: `training_root` path and `sheet_id`.
    Outputs: Decorated sheet manifest dict; raises ValueError on invalid ID or FileNotFoundError if absent.
    """
    sid = _validate_sheet_id(sheet_id)
    root = _ingested_root(training_root)
    manifest_path = (root / sid / "sheet_manifest.json").resolve()
    if not manifest_path.is_relative_to(root) or not manifest_path.is_file():
        raise FileNotFoundError(f"Ingested sheet not found: {sid}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return _decorate_manifest_urls(data)


def get_ingested_sheet_image(
    training_root: Path,
    sheet_id: str,
    *,
    max_dim: int = 0,
) -> Tuple[bytes, str, int, int]:
    """Serve the full source image (or resized preview when ``max_dim > 0``) for an ingested sheet.

    Algorithm stage: Training Data Browser (R&D Studio Sheet Ingestion & Auto-Tiling).
    Inputs: `training_root`, `sheet_id`, optional `max_dim` resize bound in px.
    Outputs: Tuple `(image_bytes, media_type, width, height)`.
    """
    manifest = get_ingested_sheet(training_root, sheet_id)
    troot = Path(training_root).resolve()
    rel = str(manifest.get("source_image_rel") or "").strip()
    img_path = (troot / rel).resolve()
    if not img_path.is_relative_to(troot) or not img_path.is_file():
        raise FileNotFoundError(f"Sheet source image missing for {sheet_id}")

    w = int(manifest.get("width") or 0)
    h = int(manifest.get("height") or 0)
    if max_dim <= 0 or (w > 0 and h > 0 and max(w, h) <= max_dim):
        ext = img_path.suffix.lower()
        media_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }
        return img_path.read_bytes(), media_map.get(ext, "image/png"), w, h

    # Downsample cleanly for fast interactive Sheet Tile Map rendering
    from PIL import Image

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        rgb.thumbnail((int(max_dim), int(max_dim)), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=86, optimize=True)
        return buf.getvalue(), "image/jpeg", rgb.width, rgb.height


__all__ = [
    "get_ingested_sheet",
    "get_ingested_sheet_image",
    "ingest_schematic_sheet",
    "list_ingested_sheets",
    "sheet_manifest_to_catalog_entries",
]
