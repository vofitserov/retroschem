"""
Unified Training Data Catalog Indexer (`training/catalog.json`).

Indexes EVERY labeled dataset under `training/` into one unified, fast-loading catalog
that strictly separates:
  - `origin == "real"`      (scanned vintage schematics: Pioneer, Yamaha, Toshiba across 14 models)
  - `origin == "synthetic"` (Gemini AI-generated IC tiles + procedural 26-class pose & 5-class text tiles)

Design invariants:
  - Pure stdlib + header-only PNG/JPEG parsers (zero `cv2` / `numpy` imports).
  - Never duplicates or copies image files on disk; stores safe `training/`-relative paths.
  - Emits compact per-tile summary records so the Web UI loads 5,000+ tiles in < 80ms,
    while detailed boxes/keypoints/OCR tokens are hydrated live from disk when a tile is opened.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from backend.fullres_previews import parse_jpeg_dimensions, parse_png_dimensions
from backend.vision_model.schema import CLASS_NAMES, ID_TO_CLASS

from .config import (
    BRAND_ORDER,
    BRAND_REGISTRY,
    CATALOG_PATH,
    DATASET_ORDER,
    DATASET_REGISTRY,
    TRAINING_ROOT,
    infer_brand_and_model,
)

TEXT_CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "text_H",
    1: "text_V",
    2: "text_sub_H",
    3: "text_sub_V",
    4: "text_prose",
}

_SAFE_TILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SYNTH_POSE_PREFIXES: Tuple[str, ...] = ("syn7_", "spec_", "synth_")


def _clean_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "null":
        return None
    return s


def _dedupe(items: Sequence[Optional[str]], limit: int = 80) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = _clean_str(raw)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _read_dims_header(path: Path) -> Tuple[int, int]:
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
    if head[:2] == b"\xff\xd8":
        try:
            dims = parse_jpeg_dimensions(path.read_bytes())
            if dims is not None:
                return dims
        except OSError:
            pass
    return (0, 0)


def _safe_rel(path: Optional[Path], training_root: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        resolved = path.resolve()
        if not resolved.is_relative_to(training_root):
            return None
        return resolved.relative_to(training_root).as_posix()
    except OSError:
        return None


def _safe_resolve(training_root: Path, dataset_dir: Path, raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    norm = str(raw_path).strip().replace("\\", "/")
    if not norm or "\x00" in norm or norm.startswith("/"):
        return None
    if ".." in Path(norm).parts:
        return None
    if norm.startswith("training/"):
        cand = (training_root / norm[len("training/"):]).resolve()
    else:
        cand = (dataset_dir / norm).resolve()
    if not cand.is_relative_to(training_root):
        return None
    return cand


def _find_overlay(
    training_root: Path,
    dataset_dir: Path,
    subdir: str,
    stem: str,
    *,
    fallback_dir: Optional[Path] = None,
    fallback_stem: Optional[str] = None,
) -> Optional[Path]:
    if not stem or not _SAFE_TILE_RE.match(stem) or ".." in stem:
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        c = _safe_resolve(training_root, dataset_dir, f"{subdir}/{stem}{ext}")
        if c is not None and c.is_file():
            return c
    if fallback_dir is not None and fallback_stem and _SAFE_TILE_RE.match(fallback_stem) and ".." not in fallback_stem:
        for ext in (".png", ".jpg", ".jpeg"):
            c = _safe_resolve(training_root, fallback_dir, f"{subdir}/{fallback_stem}{ext}")
            if c is not None and c.is_file():
                return c
    return None


def _count_yolo_txt(path: Optional[Path], id_map: Dict[int, str]) -> Tuple[int, Dict[str, int]]:
    if path is None or not path.is_file():
        return 0, {}
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return 0, {}
    counts: Dict[str, int] = {}
    total = 0
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cid = int(float(parts[0]))
        except ValueError:
            continue
        cname = id_map.get(cid, f"class_{cid}")
        counts[cname] = counts.get(cname, 0) + 1
        total += 1
    ordered = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return total, ordered


def _summarize_annotation_json(
    path: Optional[Path],
) -> Tuple[int, int, int, Set[str], List[str], List[str], str, List[str]]:
    """
    Fast summary extraction from any RetroSchem annotation JSON:
      - `multi_brand_tiles` / `yamaha_tiles` / `new_brand_tiles` / `gemini_ic_tiles`: `objects`
      - `tiles_1000_gt/labels/*.json`: `components` + `texts`
      - `gemini_ocr_dataset/tiles/*.json`: `boxes`
    Returns:
      (gemini_obj_count, text_count, ext_port_count, gemini_classes, part_numbers, refdes_list, audit_summary, text_tokens_sample)
    """
    if path is None or not path.is_file():
        return 0, 0, 0, set(), [], [], "", []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, 0, 0, set(), [], [], "", []
    if not isinstance(data, dict):
        return 0, 0, 0, set(), [], [], "", []

    audit_summary = str(data.get("audit_summary") or data.get("summary") or data.get("tile_summary") or "").strip()
    gemini_classes: Set[str] = set()
    pns: List[Optional[str]] = []
    refs: List[Optional[str]] = []
    txt_samples: List[Optional[str]] = []

    raw_objs = data.get("objects")
    raw_comps = data.get("components")
    items = raw_objs if isinstance(raw_objs, list) else (raw_comps if isinstance(raw_comps, list) else [])
    obj_count = 0
    ext_count = 0
    for obj in items:
        if not isinstance(obj, dict):
            continue
        obj_count += 1
        cls_name = str(obj.get("cls") or obj.get("type") or "unknown").strip().lower()
        if cls_name:
            gemini_classes.add(cls_name)
        if cls_name == "ext_port":
            ext_count += 1
        pns.append(obj.get("part_number"))
        refs.append(obj.get("refdes"))
        if obj.get("label"):
            txt_samples.append(obj.get("label"))

    if isinstance(data.get("external_ports"), list):
        ext_count = max(ext_count, len(data["external_ports"]))

    raw_texts = data.get("texts") if isinstance(data.get("texts"), list) else (
        data.get("boxes") if isinstance(data.get("boxes"), list) else []
    )
    text_count = 0
    for t in raw_texts:
        if not isinstance(t, dict):
            continue
        txt = _clean_str(t.get("text"))
        if not txt:
            continue
        text_count += 1
        cat = str(t.get("category") or "").strip().lower()
        if cat == "part_number":
            pns.append(txt)
        elif cat == "refdes":
            refs.append(txt)
        txt_samples.append(txt)

    return (
        obj_count,
        text_count,
        ext_count,
        gemini_classes,
        _dedupe(pns),
        _dedupe(refs),
        audit_summary,
        _dedupe(txt_samples, limit=40),
    )


def _make_entry(
    *,
    training_root: Path,
    dataset: str,
    tile_id: str,
    brand: Optional[str],
    schematic_id: Optional[str],
    model_name: Optional[str],
    split: str,
    kind: str,
    source_schematic: str,
    width: int,
    height: int,
    crop_xywh: Optional[List[int]],
    raw_image_path: Path,
    pass1_overlay_path: Optional[Path] = None,
    pass2_overlay_path: Optional[Path] = None,
    label_path: Optional[Path] = None,
    annotation_path: Optional[Path] = None,
    ground_truth_path: Optional[Path] = None,
    external_port_count_override: Optional[int] = None,
    external_port_tokens: Optional[List[str]] = None,
    notes: str = "",
    held_out_reason: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    meta = DATASET_REGISTRY[dataset]
    origin = str(meta["origin"])
    task = str(meta["task"])

    rel_img = _safe_rel(raw_image_path, training_root)
    if rel_img is None:
        return None
    if width <= 0 or height <= 0:
        width, height = _read_dims_header(raw_image_path)

    b_id, b_name, sid, m_name = infer_brand_and_model(
        brand=brand,
        schematic_id=schematic_id,
        model_name=model_name,
        source_schematic=source_schematic,
        tile_id=tile_id,
        origin=origin,
    )
    # Keep Gemini AI-generated tiles strictly in `origin="synthetic"` even inside mixed OCR sets
    if b_id in ("gemini_ic", "synthetic"):
        origin = "synthetic"

    id_map = TEXT_CLASS_ID_TO_NAME if task == "text_det" else ID_TO_CLASS
    yolo_count, class_counts = _count_yolo_txt(label_path, id_map)

    (
        gemini_count,
        ocr_text_count,
        ann_ext_count,
        gemini_classes,
        part_numbers,
        refdes_list,
        audit_summary,
        text_tokens,
    ) = _summarize_annotation_json(annotation_path)

    if not class_counts and gemini_classes and gemini_count > 0:
        # Summarize classes from annotation JSON when no YOLO .txt exists
        class_counts = {c: 1 for c in sorted(gemini_classes)}

    ext_count = external_port_count_override if external_port_count_override is not None else ann_ext_count
    if task == "text_det":
        ocr_text_count = max(ocr_text_count, yolo_count)

    # Check if any editable file has an existing .bak backup
    has_backup = any(
        p is not None and p.with_name(f"{p.name}.bak").is_file()
        for p in (label_path, annotation_path, ground_truth_path)
    )

    extra_tokens = list(external_port_tokens or [])
    if text_tokens:
        extra_tokens.extend(text_tokens[:30])

    return {
        "item_id": f"{dataset}:{tile_id}",
        "tile_id": tile_id,
        "dataset": dataset,
        "dataset_name": meta["name"],
        "origin": origin,
        "task": task,
        "editable": bool(meta.get("editable", False)),
        "brand": b_id,
        "brand_name": b_name,
        "schematic_id": sid,
        "model_name": m_name,
        "split": split,
        "kind": kind,
        "held_out_reason": held_out_reason,
        "source_schematic": source_schematic,
        "width": int(width),
        "height": int(height),
        "crop_xywh": crop_xywh,
        "raw_image_rel": rel_img,
        "pass1_overlay_rel": _safe_rel(pass1_overlay_path, training_root),
        "pass2_overlay_rel": _safe_rel(pass2_overlay_path, training_root),
        "label_rel": _safe_rel(label_path, training_root),
        "annotation_rel": _safe_rel(annotation_path, training_root),
        "ground_truth_rel": _safe_rel(ground_truth_path, training_root),
        "yolo_label_count": int(yolo_count),
        "gemini_object_count": int(gemini_count),
        "external_port_count": int(ext_count),
        "ocr_text_count": int(ocr_text_count),
        "class_counts": class_counts,
        "gemini_classes": sorted(gemini_classes),
        "part_numbers": part_numbers,
        "refdes_list": refdes_list,
        "search_tokens": _dedupe(extra_tokens, limit=40),
        "audit_summary": audit_summary,
        "notes": notes,
        "has_backup": has_backup,
    }


# ---------------------------------------------------------------------------
# Per-Dataset Scanners
# ---------------------------------------------------------------------------

def _scan_tiles_1000_gt(training_root: Path) -> List[Dict[str, Any]]:
    ds = "tiles_1000_gt"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("tiles") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path"))
        if img_path is None or not img_path.is_file():
            continue
        split = str(entry.get("split") or "train").strip().lower()
        kind = "hard_negative" if bool(entry.get("hard_negative", False)) else "circuit"
        sz = entry.get("image_size")
        w = int(sz[0]) if isinstance(sz, list) and len(sz) == 2 else 0
        h = int(sz[1]) if isinstance(sz, list) and len(sz) == 2 else 0
        crop_xywh: Optional[List[int]] = None
        xyxy = entry.get("native_xyxy")
        if isinstance(xyxy, list) and len(xyxy) == 4:
            x0, y0, x1, y1 = (int(v) for v in xyxy)
            crop_xywh = [x0, y0, max(1, x1 - x0), max(1, y1 - y0)]
        # YOLO-pose .txt label in yolo/{split}/labels/{tile_id}.txt
        yolo_lbl = _safe_resolve(training_root, ds_dir, f"yolo/{split}/labels/{tile_id}.txt")
        if yolo_lbl is None or not yolo_lbl.is_file():
            for sp_alt in ("train", "val", "eval"):
                cand = _safe_resolve(training_root, ds_dir, f"yolo/{sp_alt}/labels/{tile_id}.txt")
                if cand is not None and cand.is_file():
                    yolo_lbl = cand
                    break
        # Rich Gemini audited JSON (components + pins + texts + nets) in labels/{tile_id}.json
        ann_path = _safe_resolve(training_root, ds_dir, entry.get("label_path") or f"labels/{tile_id}.json")
        overlay = _find_overlay(training_root, ds_dir, "overlays", tile_id)
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand=entry.get("brand"),
            schematic_id=entry.get("schematic_id"),
            model_name=entry.get("model_name"),
            split=split,
            kind=kind,
            source_schematic=str(entry.get("source_schematic") or ""),
            width=w,
            height=h,
            crop_xywh=crop_xywh,
            raw_image_path=img_path,
            pass2_overlay_path=overlay,
            label_path=yolo_lbl,
            annotation_path=ann_path,
            notes=str(entry.get("notes") or "").strip(),
            held_out_reason=_clean_str(entry.get("held_out_reason")),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_multi_brand_tiles(training_root: Path) -> List[Dict[str, Any]]:
    ds = "multi_brand_tiles"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return []
    brands_meta = manifest.get("brands") if isinstance(manifest.get("brands"), dict) else {}
    yamaha_dir = (training_root / "yamaha_tiles").resolve()
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("tiles") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            continue
        brand = str(entry.get("brand") or "unknown").strip().lower()
        binfo = brands_meta.get(brand) if isinstance(brands_meta.get(brand), dict) else {}
        source_schematic = str(binfo.get("source_schematic") or "")
        model_name = str(binfo.get("name") or "")
        split = str(entry.get("split") or "train").strip().lower()
        kind = "hard_negative" if bool(entry.get("hard_negative", False)) else "circuit"
        w = int(entry.get("w") or 0)
        h = int(entry.get("h") or 0)
        crop_xywh = (
            [int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])]
            if all(entry.get(k) is not None for k in ("x", "y", "w", "h"))
            else None
        )
        raw_lbl = entry.get("label_path")
        lbl_path = _safe_resolve(training_root, ds_dir, raw_lbl if raw_lbl else f"labels_distilled/{tile_id}.txt")
        ann_path = _safe_resolve(training_root, ds_dir, entry.get("annotation_path"))
        reuse_id = _clean_str(entry.get("reuse_yamaha_id"))
        pass1 = _find_overlay(
            training_root, ds_dir, "pass1_overlays", tile_id,
            fallback_dir=yamaha_dir if reuse_id else None,
            fallback_stem=reuse_id,
        )
        pass2 = _find_overlay(
            training_root, ds_dir, "pass2_overlays", tile_id,
            fallback_dir=yamaha_dir if reuse_id else None,
            fallback_stem=reuse_id,
        )
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand=brand,
            schematic_id=None,
            model_name=model_name,
            split=split,
            kind=kind,
            source_schematic=source_schematic,
            width=w,
            height=h,
            crop_xywh=crop_xywh,
            raw_image_path=img_path,
            pass1_overlay_path=pass1,
            pass2_overlay_path=pass2,
            label_path=lbl_path,
            annotation_path=ann_path,
            notes=str(entry.get("notes") or "").strip(),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_new_brand_tiles(training_root: Path) -> List[Dict[str, Any]]:
    ds = "new_brand_tiles"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return []
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("tiles") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        split = str(entry.get("split") or "train").strip().lower()
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path") or f"images/{split}/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            continue
        kind = "hard_negative" if bool(entry.get("hard_negative", False)) else "circuit"
        ts = entry.get("tile_size")
        w = int(ts[0]) if isinstance(ts, list) and len(ts) == 2 else 0
        h = int(ts[1]) if isinstance(ts, list) and len(ts) == 2 else 0
        cb = entry.get("source_crop_bbox")
        crop_xywh = [int(v) for v in cb] if isinstance(cb, list) and len(cb) == 4 else None
        lbl_path = _safe_resolve(training_root, ds_dir, entry.get("label_path") or f"labels/{split}/{tile_id}.txt")
        ann_path = _safe_resolve(training_root, ds_dir, entry.get("annotation_path") or f"annotations/{tile_id}.json")
        overlay = _safe_resolve(training_root, ds_dir, entry.get("overlay_path")) or _find_overlay(training_root, ds_dir, "overlays", tile_id)
        if overlay is not None and not overlay.is_file():
            overlay = None
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand=entry.get("brand"),
            schematic_id=entry.get("schematic_id"),
            model_name=entry.get("model_name"),
            split=split,
            kind=kind,
            source_schematic=str(entry.get("source_schematic") or ""),
            width=w,
            height=h,
            crop_xywh=crop_xywh,
            raw_image_path=img_path,
            pass2_overlay_path=overlay,
            label_path=lbl_path,
            annotation_path=ann_path,
            notes=str(entry.get("notes") or "").strip(),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_yamaha_tiles(training_root: Path) -> List[Dict[str, Any]]:
    ds = "yamaha_tiles"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return []
    source_schematic = str(manifest.get("source_schematic") or "")
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("tiles") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            continue
        split = str(entry.get("split") or "train").strip().lower()
        kind = "hard_negative" if bool(entry.get("hard_negative", False)) else "circuit"
        w = int(entry.get("w") or 0)
        h = int(entry.get("h") or 0)
        crop_xywh = (
            [int(entry["x"]), int(entry["y"]), int(entry["w"]), int(entry["h"])]
            if all(entry.get(k) is not None for k in ("x", "y", "w", "h"))
            else None
        )
        raw_lbl = entry.get("label_path")
        lbl_path = _safe_resolve(training_root, ds_dir, raw_lbl if raw_lbl else f"labels_distilled/{tile_id}.txt")
        ann_path = _safe_resolve(training_root, ds_dir, entry.get("annotation_path"))
        pass1 = _find_overlay(training_root, ds_dir, "pass1_overlays", tile_id)
        pass2 = _find_overlay(training_root, ds_dir, "pass2_overlays", tile_id)
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand="yamaha",
            schematic_id="yamaha_cr620",
            model_name="Yamaha CR-620",
            split=split,
            kind=kind,
            source_schematic=source_schematic,
            width=w,
            height=h,
            crop_xywh=crop_xywh,
            raw_image_path=img_path,
            pass1_overlay_path=pass1,
            pass2_overlay_path=pass2,
            label_path=lbl_path,
            annotation_path=ann_path,
            notes=str(entry.get("notes") or "").strip(),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_gemini_ocr_dataset(training_root: Path) -> List[Dict[str, Any]]:
    ds = "gemini_ocr_dataset"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return []
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("tiles") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path"))
        if img_path is None or not img_path.is_file():
            continue
        split = str(entry.get("split") or "train").strip().lower()
        ann_path = _safe_resolve(training_root, ds_dir, entry.get("annotation_path") or f"tiles/{tile_id}.json")
        overlay = _safe_resolve(training_root, ds_dir, entry.get("overlay_path"))
        if overlay is not None and not overlay.is_file():
            overlay = None
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand=entry.get("brand"),
            schematic_id=entry.get("schematic_id"),
            model_name=None,
            split=split,
            kind="ocr_text",
            source_schematic=str(entry.get("stage") or ""),
            width=int(entry.get("img_w") or 0),
            height=int(entry.get("img_h") or 0),
            crop_xywh=None,
            raw_image_path=img_path,
            pass2_overlay_path=overlay,
            label_path=None,
            annotation_path=ann_path,
            notes=str(entry.get("notes") or "").strip(),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_external_port_examples(training_root: Path) -> List[Dict[str, Any]]:
    ds = "external_port_examples"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        return []
    out: List[Dict[str, Any]] = []
    for entry in manifest.get("examples") or ():
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("id") or entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image") or f"images/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            continue
        gt_data = dict(entry)
        gt_path = _safe_resolve(training_root, ds_dir, entry.get("ground_truth") or f"ground_truth/{tile_id}.json")
        if gt_path is not None and gt_path.is_file():
            try:
                loaded = json.loads(gt_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    gt_data = loaded
            except (OSError, ValueError):
                pass
        ports_raw = gt_data.get("ports") if isinstance(gt_data.get("ports"), list) else (entry.get("ports") or [])
        port_tokens = [
            f"{p.get('label_name') or p.get('label') or ''} {p.get('pin_number') or ''}".strip()
            for p in ports_raw
            if isinstance(p, dict)
        ]
        cb = gt_data.get("source_crop_xywh") or entry.get("source_crop_xywh")
        crop_xywh = [int(v) for v in cb] if isinstance(cb, list) and len(cb) == 4 else None
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand=gt_data.get("brand") or entry.get("brand"),
            schematic_id=None,
            model_name=None,
            split="val",
            kind="external_ports",
            source_schematic=str(gt_data.get("source_schematic") or entry.get("source_schematic") or ""),
            width=int(gt_data.get("width") or entry.get("width") or 0),
            height=int(gt_data.get("height") or entry.get("height") or 0),
            crop_xywh=crop_xywh,
            raw_image_path=img_path,
            ground_truth_path=gt_path,
            external_port_count_override=len(ports_raw),
            external_port_tokens=port_tokens,
            notes=str(gt_data.get("notes") or entry.get("notes") or "").strip(),
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_self_improve_staging(training_root: Path) -> List[Dict[str, Any]]:
    ds = "self_improve_staging"
    ds_dir = (training_root / ds).resolve()
    if not ds_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    # 1. Accepted teacher-verified tiles
    acc_meta = ds_dir / "accepted" / "meta"
    if acc_meta.is_dir():
        for mp in sorted(acc_meta.glob("*.json")):
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(m, dict):
                continue
            tile_id = str(m.get("tile_id") or mp.stem).strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or tile_id in seen_ids:
                continue
            img_path = _safe_resolve(training_root, ds_dir, f"accepted/images/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue
            lbl_path = _safe_resolve(training_root, ds_dir, f"accepted/labels/{tile_id}.txt")
            sz = m.get("image_size")
            w = int(sz[0]) if isinstance(sz, list) and len(sz) == 2 else 0
            h = int(sz[1]) if isinstance(sz, list) and len(sz) == 2 else 0
            pb = m.get("pixel_bbox")
            crop_xywh = [int(v) for v in pb] if isinstance(pb, list) and len(pb) == 4 else None
            seen_ids.add(tile_id)
            rec = _make_entry(
                training_root=training_root,
                dataset=ds,
                tile_id=tile_id,
                brand=m.get("brand"),
                schematic_id=None,
                model_name=None,
                split="train",
                kind="circuit",
                source_schematic=str(m.get("source_schematic") or m.get("source_filename") or ""),
                width=w,
                height=h,
                crop_xywh=crop_xywh,
                raw_image_path=img_path,
                label_path=lbl_path,
                notes=str(m.get("consensus_mode") or "teacher_verified"),
            )
            if rec is not None:
                out.append(rec)

    # 2. Mined sheet hard negatives
    hn_dir = ds_dir / "hard_negatives"
    if hn_dir.is_dir():
        for mp in sorted(hn_dir.glob("*.json")):
            if mp.name == "manifest.json":
                continue
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(m, dict):
                continue
            tile_id = str(m.get("tile_id") or mp.stem).strip()
            if not tile_id or not _SAFE_TILE_RE.match(tile_id) or tile_id in seen_ids:
                continue
            img_path = _safe_resolve(training_root, ds_dir, f"hard_negatives/{tile_id}.png")
            if img_path is None or not img_path.is_file():
                continue
            lbl_path = _safe_resolve(training_root, ds_dir, f"hard_negatives/{tile_id}.txt")
            sz = m.get("image_size")
            w = int(sz[0]) if isinstance(sz, list) and len(sz) == 2 else 0
            h = int(sz[1]) if isinstance(sz, list) and len(sz) == 2 else 0
            pb = m.get("pixel_bbox")
            crop_xywh = [int(v) for v in pb] if isinstance(pb, list) and len(pb) == 4 else None
            seen_ids.add(tile_id)
            rec = _make_entry(
                training_root=training_root,
                dataset=ds,
                tile_id=tile_id,
                brand=m.get("brand"),
                schematic_id=None,
                model_name=None,
                split="train",
                kind="hard_negative",
                source_schematic=str(m.get("source_schematic") or ""),
                width=w,
                height=h,
                crop_xywh=crop_xywh,
                raw_image_path=img_path,
                label_path=lbl_path,
                notes=str(m.get("region_type") or m.get("teacher_reason") or "hard_negative"),
            )
            if rec is not None:
                out.append(rec)

    return out


def _scan_gemini_ic_tiles(training_root: Path) -> List[Dict[str, Any]]:
    ds = "gemini_ic_tiles"
    ds_dir = (training_root / ds).resolve()
    mp = ds_dir / "manifest.json"
    if not mp.is_file():
        return []
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    entries = manifest if isinstance(manifest, list) else (manifest.get("tiles") or [])
    out: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        tile_id = str(entry.get("tile_id") or "").strip()
        if not tile_id or not _SAFE_TILE_RE.match(tile_id):
            continue
        img_path = _safe_resolve(training_root, ds_dir, entry.get("image_path") or f"images/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            img_path = _safe_resolve(training_root, ds_dir, f"images/{tile_id}.png")
        if img_path is None or not img_path.is_file():
            continue
        sz = entry.get("size")
        w = int(sz[0]) if isinstance(sz, list) and len(sz) == 2 else 0
        h = int(sz[1]) if isinstance(sz, list) and len(sz) == 2 else 0
        dist_lbl = _safe_resolve(training_root, ds_dir, f"labels_distilled/{tile_id}.txt")
        if dist_lbl is not None and dist_lbl.is_file():
            lbl_path = dist_lbl
        elif entry.get("label_path"):
            lbl_path = _safe_resolve(training_root, ds_dir, entry.get("label_path"))
        else:
            lbl_path = _safe_resolve(
                training_root,
                ds_dir,
                f"labels_distilled/{tile_id}.txt" if (ds_dir / "labels_distilled").is_dir() else f"labels/{tile_id}.txt",
            )
        ann_cand = _safe_resolve(training_root, ds_dir, f"annotations/{tile_id}.json")
        ann_path = ann_cand if (ann_cand is not None and ann_cand.is_file()) else None
        rec = _make_entry(
            training_root=training_root,
            dataset=ds,
            tile_id=tile_id,
            brand="gemini_ic",
            schematic_id="gemini_ic",
            model_name="Gemini IC Synthetic",
            split="train",
            kind="synth_circuit",
            source_schematic="Gemini AI-Generated DIP/SIP IC Tile",
            width=w,
            height=h,
            crop_xywh=None,
            raw_image_path=img_path,
            label_path=lbl_path,
            annotation_path=ann_path,
        )
        if rec is not None:
            out.append(rec)
    return out


def _scan_synth_pose_circuits(training_root: Path) -> List[Dict[str, Any]]:
    ds = "synth_pose_circuits"
    ds_dir = (training_root / "dataset_v7").resolve()
    if not ds_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for split in ("train", "val"):
        img_dir = ds_dir / "images" / split
        lbl_dir = ds_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            stem = img_p.stem
            if not stem.startswith(_SYNTH_POSE_PREFIXES) or not _SAFE_TILE_RE.match(stem):
                continue
            lbl_p = lbl_dir / f"{stem}.txt"
            low = stem.lower()
            if "_hn_" in low or low.startswith("spec_hn"):
                kind = "hard_negative"
                synth_sid = "synth_hard_neg"
                model_lbl = "Synthetic Hard Negatives"
            elif low.startswith("spec_xt") or "xtal" in low or "crystal" in low:
                kind = "synth_circuit"
                synth_sid = "synth_crystal"
                model_lbl = "Synthetic Crystal Specialist"
            elif low.startswith("spec_tric"):
                kind = "synth_circuit"
                synth_sid = "synth_tri_ic"
                model_lbl = "Synthetic Triangular IC Specialist"
            elif "bridge" in low or "diode" in low:
                kind = "synth_circuit"
                synth_sid = "synth_bridge"
                model_lbl = "Synthetic Diode Bridge"
            elif "port" in low or "ext" in low:
                kind = "synth_circuit"
                synth_sid = "synth_ports"
                model_lbl = "Synthetic External Ports"
            elif stem.startswith("spec_"):
                kind = "synth_circuit"
                synth_sid = "synth_specialist"
                model_lbl = "Synthetic Specialist Scene"
            else:
                kind = "synth_circuit"
                synth_sid = "synth_26cls"
                model_lbl = "Synthetic 26-Class Circuits"
            rec = _make_entry(
                training_root=training_root,
                dataset=ds,
                tile_id=stem,
                brand="synthetic",
                schematic_id=synth_sid,
                model_name=model_lbl,
                split=split,
                kind=kind,
                source_schematic="training/synth_dataset.py",
                width=0,
                height=0,
                crop_xywh=None,
                raw_image_path=img_p,
                label_path=lbl_p if lbl_p.is_file() else None,
            )
            if rec is not None:
                out.append(rec)
    return out


def _scan_synth_text_tiles(training_root: Path) -> List[Dict[str, Any]]:
    ds = "synth_text_tiles"
    ds_dir = (training_root / "dataset_text").resolve()
    if not ds_dir.is_dir():
        return []
    out: List[Dict[str, Any]] = []
    for split in ("train", "val"):
        img_dir = ds_dir / "images" / split
        lbl_dir = ds_dir / "labels" / split
        if not img_dir.is_dir():
            continue
        for img_p in sorted(img_dir.iterdir()):
            if not img_p.is_file() or img_p.suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            stem = img_p.stem
            if not stem.startswith("synth_") or not _SAFE_TILE_RE.match(stem):
                continue
            lbl_p = lbl_dir / f"{stem}.txt"
            rec = _make_entry(
                training_root=training_root,
                dataset=ds,
                tile_id=stem,
                brand="synthetic",
                schematic_id="synth_text",
                model_name="Synthetic 5-Class Text Tile",
                split=split,
                kind="synth_text",
                source_schematic="training/build_text_det_dataset.py",
                width=0,
                height=0,
                crop_xywh=None,
                raw_image_path=img_p,
                label_path=lbl_p if lbl_p.is_file() else None,
            )
            if rec is not None:
                out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Public Catalog Builder & Loader
# ---------------------------------------------------------------------------

def build_unified_catalog(
    training_root: Optional[Path] = None,
    *,
    include_synthetic: bool = True,
    write_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Scan all real and synthetic datasets under `training_root` and build the unified
    catalog dict (optionally writing atomically to `write_path`, e.g. `training/catalog.json`).
    """
    troot = (Path(training_root) if training_root is not None else TRAINING_ROOT).resolve()

    items: List[Dict[str, Any]] = []
    # 1. Real-schematic datasets
    items.extend(_scan_tiles_1000_gt(troot))
    items.extend(_scan_multi_brand_tiles(troot))
    items.extend(_scan_new_brand_tiles(troot))
    items.extend(_scan_yamaha_tiles(troot))
    items.extend(_scan_gemini_ocr_dataset(troot))
    items.extend(_scan_external_port_examples(troot))
    items.extend(_scan_self_improve_staging(troot))
    # 2. Synthetically generated datasets (strictly tagged origin="synthetic")
    if include_synthetic:
        items.extend(_scan_gemini_ic_tiles(troot))
        items.extend(_scan_synth_pose_circuits(troot))
        items.extend(_scan_synth_text_tiles(troot))

    # Aggregate statistics cleanly separated by origin, dataset, and brand
    by_origin: Dict[str, int] = {"real": 0, "synthetic": 0}
    by_dataset: Dict[str, Dict[str, Any]] = {}
    by_brand: Dict[str, Dict[str, Any]] = {}

    for it in items:
        orig = it["origin"]
        by_origin[orig] = by_origin.get(orig, 0) + 1

        ds = it["dataset"]
        ds_row = by_dataset.setdefault(ds, {
            "id": ds,
            "name": it["dataset_name"],
            "origin": DATASET_REGISTRY[ds]["origin"],
            "task": it["task"],
            "count": 0,
            "real_count": 0,
            "synthetic_count": 0,
            "train": 0,
            "val": 0,
            "eval": 0,
        })
        ds_row["count"] += 1
        if orig == "real":
            ds_row["real_count"] += 1
        else:
            ds_row["synthetic_count"] += 1
        sp = it["split"]
        if sp in ("train", "val", "eval"):
            ds_row[sp] += 1

        br = it["brand"]
        br_row = by_brand.setdefault(br, {
            "id": br,
            "name": it["brand_name"],
            "origin": BRAND_REGISTRY.get(br, {}).get("origin", orig),
            "count": 0,
            "real_count": 0,
            "synthetic_count": 0,
            "models": {},
        })
        br_row["count"] += 1
        if orig == "real":
            br_row["real_count"] += 1
        else:
            br_row["synthetic_count"] += 1
        sid = it["schematic_id"]
        if sid:
            m_row = br_row["models"].setdefault(sid, {"id": sid, "name": it["model_name"], "count": 0})
            m_row["count"] += 1

    brands_summary = []
    ordered_brands = [b for b in BRAND_ORDER if b in by_brand] + sorted(b for b in by_brand if b not in BRAND_ORDER)
    for b in ordered_brands:
        row = by_brand[b]
        models_list = sorted(row["models"].values(), key=lambda m: (-m["count"], m["name"]))
        brands_summary.append({
            "id": row["id"],
            "name": row["name"],
            "origin": row["origin"],
            "count": row["count"],
            "real_count": row["real_count"],
            "synthetic_count": row["synthetic_count"],
            "models": models_list,
        })

    datasets_summary = [by_dataset[ds] for ds in DATASET_ORDER if ds in by_dataset]

    payload: Dict[str, Any] = {
        "version": "2.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_tiles": len(items),
        "by_origin": by_origin,
        "datasets": datasets_summary,
        "brands": brands_summary,
        "items": items,
    }

    if write_path is not None:
        out_p = Path(write_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp_p.replace(out_p)

    return payload


def load_unified_catalog(catalog_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    p = Path(catalog_path) if catalog_path is not None else CATALOG_PATH
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("version") == "2.0" and isinstance(data.get("items"), list):
            return data
    except (OSError, ValueError):
        return None
    return None
