"""
Unified zero-leakage exclusion loaders for all RetroSchem training datasets.

Consolidates the 6 previously separate exclusion loaders across `training/` behind
composable source flags while providing backward-compatible wrappers preserving
every caller's exact return schema:
  - `load_exclusions(...)`               — composable master loader
  - `load_all_exclusions(training_root)` — `pipeline/config.py` compat (golden + eval20 + ocr_val + coils)
  - `load_golden_exclusions(manifest)`   — `pipeline/golden_eval.py` compat
  - `load_golden_and_sx550_exclusions()` — `ocr_synth.py` 2-arg compat
  - `load_gemini_val_exclusions()`       — `ocr_synth.py` `_load_gemini_val_exclusions` compat
  - `load_5way_exclusions()`             — `build_ocr_crops.py` & `build_text_boxes.py` compat
  - `load_wire_field_exclusions()`       — `build_wire_masks.py` compat
  - `load_zero_leakage_exclusions()`     — `text_det_synth.py` compat
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
TRAINING_ROOT: Path = REPO_ROOT / "training"
DEFAULT_GOLDEN_MANIFEST_PATH: Path = TRAINING_ROOT / "benchmarks" / "golden" / "manifest.json"
DEFAULT_SX550_MANIFEST_PATH: Path = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires" / "manifest.json"
DEFAULT_MULTI_BRAND_MANIFEST_PATH: Path = TRAINING_ROOT / "multi_brand_tiles" / "manifest.json"

SHIFT_TILE_FILES: Tuple[str, ...] = (
    "pioneer_tr_h01_ha1137_left.png",
    "pioneer_tr_h02_ha1137_center.png",
    "pioneer_tr_h03_ha1137_right.png",
    "pioneer_tr_ov_01.png",
)

RectXYWH = Tuple[int, int, int, int]
RectXYXY = Tuple[int, int, int, int]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _data_roots(data_root: Optional[Path] = None) -> List[Path]:
    roots: List[Path] = []
    seen: Set[Path] = set()
    candidates: List[Path] = []
    if data_root is not None:
        candidates.append(Path(data_root))
    candidates.append(REPO_ROOT)
    env_root = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            roots.append(p)
            seen.add(rp)
    return roots


def _resolve_repo_path(rel: str | Path, *, data_root: Optional[Path] = None) -> Path:
    p = Path(rel)
    if p.is_absolute():
        return p
    roots = _data_roots(data_root=data_root)
    for root in roots:
        cand = root / p
        if cand.exists():
            return cand
    return roots[0] / p


def _resolve_existing_path(rel: str | Path, *, data_root: Optional[Path] = None) -> Optional[Path]:
    p = _resolve_repo_path(rel, data_root=data_root)
    return p if p.exists() else None


def _brand_to_base_sid(brand: str) -> str:
    b = (brand or "").strip().lower()
    return {"pioneer": "pioneer_sx550", "yamaha": "yamaha_cr620", "toshiba": "toshiba_sa725"}.get(b, b)


def _infer_schematic_id_from_str(s: str) -> str:
    low = Path(str(s).replace("\\", "/")).name.lower()
    if "360edf" in low or "pioneer_sx550" in low or "pioneer_tr_" in low:
        return "pioneer_sx550"
    for cand in (
        "pioneer_sx626", "pioneer_sx727", "pioneer_sx750", "pioneer_sx780", "pioneer_sx3700",
        "yamaha_cr600", "yamaha_cr620", "yamaha_cr800", "yamaha_cr1020",
        "toshiba_sa304", "toshiba_sa400", "toshiba_sa500", "toshiba_sa725",
    ):
        if cand in low:
            return cand
    return ""


def _add_rect(bucket: Dict[str, List[RectXYWH]], key: str, rect: RectXYWH, *, dedupe: bool = True) -> None:
    if not key:
        return
    lst = bucket.setdefault(key, [])
    if not dedupe or rect not in lst:
        lst.append(rect)


def _xyxy_to_xywh(xyxy: Sequence[Any]) -> RectXYWH:
    x0, y0, x1, y1 = (int(v) for v in xyxy)
    return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))


def _iter_sha_values(raw: Any) -> Iterable[str]:
    if isinstance(raw, dict):
        for s in raw.keys():
            if str(s).strip():
                yield str(s).strip()
    elif isinstance(raw, (list, tuple, set)):
        for s in raw:
            if str(s).strip():
                yield str(s).strip()


def _parse_rect_entry(item: Any, *, allow_dict: bool = True) -> Optional[RectXYWH]:
    if allow_dict and isinstance(item, dict) and isinstance(item.get("pixel_bbox"), (list, tuple)) and len(item["pixel_bbox"]) == 4:
        pb = item["pixel_bbox"]
        return (int(pb[0]), int(pb[1]), int(pb[2]), int(pb[3]))
    if isinstance(item, (list, tuple)) and len(item) == 4:
        return (int(item[0]), int(item[1]), int(item[2]), int(item[3]))
    return None


def _resolve_crop_path(img_ref: str, base_dir: Path) -> Optional[Path]:
    p = Path(img_ref)
    for cand in (p, base_dir / p, REPO_ROOT / p):
        if cand.is_file():
            return cand
    return None


def _load_multi_brand_rects(manifest_path: Path) -> Dict[str, Tuple[str, RectXYWH]]:
    mb_rects: Dict[str, Tuple[str, RectXYWH]] = {}
    if not manifest_path.is_file():
        return mb_rects
    try:
        mb = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return mb_rects
    for t in mb.get("tiles") or ():
        tid = str(t.get("tile_id") or "")
        if tid and all(k in t for k in ("x", "y", "w", "h")):
            w, h = int(t["w"]), int(t["h"])
            if w > 0 and h > 0:
                mb_rects[tid] = (str(t.get("brand") or "").lower(), (int(t["x"]), int(t["y"]), w, h))
    return mb_rects


# ---------------------------------------------------------------------------
# Composable Per-Source Collectors
# ---------------------------------------------------------------------------

def _collect_golden(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    rects_by_brand: Dict[str, List[RectXYWH]],
    val_blocked_ids: Optional[Set[str]] = None,
    val_blocked_shas: Optional[Set[str]] = None,
    data_root: Optional[Path] = None,
    hash_tile_images: bool = False,
    include_tile_entries: bool = False,
    allow_dict_schematic_rects: bool = True,
    dedupe_rects: bool = True,
) -> int:
    if not manifest_path.is_file():
        return 0
    g = json.loads(manifest_path.read_text(encoding="utf-8"))
    excl = g.get("exclusions") or {}
    for key in ("all_excluded_tile_ids", "golden_tile_ids"):
        for tid in excl.get(key) or ():
            s = str(tid).strip()
            if s:
                tile_ids.add(s)
                if val_blocked_ids is not None:
                    val_blocked_ids.add(s)
    for sha in _iter_sha_values(excl.get("excluded_image_sha256s")):
        sha256s.add(sha)
        if val_blocked_shas is not None:
            val_blocked_shas.add(sha)
    for sid, rects in (excl.get("exclusion_rects_by_schematic") or {}).items():
        for r in rects or ():
            rect = _parse_rect_entry(r, allow_dict=allow_dict_schematic_rects)
            if rect is not None:
                _add_rect(rects_by_schematic, str(sid), rect, dedupe=dedupe_rects)
    for brand, rects in (excl.get("exclusion_rects_by_brand") or {}).items():
        for r in rects or ():
            rect = _parse_rect_entry(r, allow_dict=True)
            if rect is not None:
                _add_rect(rects_by_brand, str(brand).lower(), rect, dedupe=dedupe_rects)

    tile_count = 0
    if include_tile_entries or hash_tile_images:
        for t in g.get("tiles") or ():
            tile_count += 1
            tid = str(t.get("tile_id") or "").strip()
            if tid:
                tile_ids.add(tid)
                if val_blocked_ids is not None:
                    val_blocked_ids.add(tid)
            sha = str(t.get("image_sha256") or "").strip()
            if sha:
                sha256s.add(sha)
                if val_blocked_shas is not None:
                    val_blocked_shas.add(sha)
            if hash_tile_images and t.get("image_path"):
                rp = _resolve_repo_path(t["image_path"], data_root=data_root)
                if rp.is_file():
                    s = _sha256_file(rp)
                    sha256s.add(s)
                    if val_blocked_shas is not None:
                        val_blocked_shas.add(s)
            if include_tile_entries and t.get("pixel_bbox") and t.get("brand"):
                rect = _parse_rect_entry(t["pixel_bbox"], allow_dict=False)
                if rect is not None:
                    _add_rect(rects_by_brand, str(t["brand"]).lower(), rect, dedupe=dedupe_rects)
    return tile_count


def _collect_sx550_hires(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_brand: Dict[str, List[RectXYWH]],
) -> None:
    if not manifest_path.is_file():
        return
    tb = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = tb.get("tiles", tb) if isinstance(tb, dict) else tb
    for item in entries:
        tid = item.get("tile_id")
        if tid:
            tile_ids.add(str(tid))
        rect = _parse_rect_entry(item.get("pixel_bbox"), allow_dict=False)
        if rect is not None:
            _add_rect(rects_by_brand, "pioneer", rect, dedupe=True)
        img_rel = item.get("image_path")
        if img_rel:
            ip = REPO_ROOT / img_rel
            if ip.is_file():
                sha256s.add(_sha256_file(ip))


def _collect_tile_labels(
    manifest_path: Path,
    *,
    splits: Set[str],
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    val_blocked_splits: Set[str] = frozenset(),
    val_blocked_ids: Optional[Set[str]] = None,
    val_blocked_shas: Optional[Set[str]] = None,
    tile_meta_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    dedupe_rects: bool = True,
) -> Dict[str, int]:
    split_counts: Dict[str, int] = defaultdict(int)
    if not manifest_path.is_file():
        return split_counts
    tm = json.loads(manifest_path.read_text(encoding="utf-8"))
    for t in tm.get("tiles") or ():
        tid = str(t.get("tile_id") or "").strip()
        if tile_meta_by_id is not None and tid:
            tile_meta_by_id[tid] = t
        sp = str(t.get("split") or "").strip().lower()
        if sp not in splits:
            continue
        split_counts[sp] += 1
        if tid:
            tile_ids.add(tid)
            if val_blocked_ids is not None and sp in val_blocked_splits:
                val_blocked_ids.add(tid)
        sha = str(t.get("image_sha256") or "").strip()
        if sha:
            sha256s.add(sha)
            if val_blocked_shas is not None and sp in val_blocked_splits:
                val_blocked_shas.add(sha)
        xyxy = t.get("native_xyxy")
        sid = str(t.get("schematic_id") or "").strip()
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            _add_rect(rects_by_schematic, sid, _xyxy_to_xywh(xyxy), dedupe=dedupe_rects)
    return split_counts


def _collect_ocr_labels_val(
    ocr_dir: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_brand: Dict[str, List[RectXYWH]],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    mb_rects: Optional[Dict[str, Tuple[str, RectXYWH]]] = None,
    include_crops_jsonl: bool = False,
    include_manifest: bool = True,
    hash_manifest_images: bool = False,
    include_manifest_parent_bbox: bool = False,
    dedupe_rects: bool = True,
) -> Set[str]:
    val_tids: Set[str] = set()
    val_tids_order: List[str] = []
    if include_crops_jsonl:
        val_jsonl = ocr_dir / "crops_val.jsonl"
        if val_jsonl.is_file():
            for line in val_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                tid = str(rec.get("tile_id") or "").strip()
                if tid:
                    if tid not in val_tids:
                        val_tids_order.append(tid)
                    val_tids.add(tid)
                    tile_ids.add(tid)
                img_ref = str(rec.get("image_path") or rec.get("crop_path") or rec.get("png_path") or "").strip()
                if img_ref:
                    ip = _resolve_crop_path(img_ref, ocr_dir)
                    if ip is not None:
                        sha256s.add(_sha256_file(ip))

    op = ocr_dir / "manifest.json"
    if include_manifest and op.is_file():
        om = json.loads(op.read_text(encoding="utf-8"))
        for t in om.get("tiles") or ():
            if str(t.get("split") or "").lower() != "val":
                continue
            tid = str(t.get("tile_id") or "").strip()
            if tid:
                if tid not in val_tids:
                    val_tids_order.append(tid)
                val_tids.add(tid)
                tile_ids.add(tid)
            sha = str(t.get("image_sha256") or "").strip()
            if sha:
                sha256s.add(sha)
            if hash_manifest_images:
                ip = REPO_ROOT / str(t.get("image_path") or "")
                if ip.is_file():
                    sha256s.add(_sha256_file(ip))
            if include_manifest_parent_bbox:
                pb = _parse_rect_entry(t.get("parent_bbox"), allow_dict=False)
                if pb is not None:
                    sid = _brand_to_base_sid(str(t.get("brand") or ""))
                    _add_rect(rects_by_schematic, sid, pb, dedupe=dedupe_rects)

    if val_tids_order and mb_rects:
        for tid in val_tids_order:
            if tid in mb_rects:
                br, rect = mb_rects[tid]
                if br:
                    _add_rect(rects_by_brand, br, rect, dedupe=dedupe_rects)
    return val_tids


def _collect_coils(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    val_blocked_ids: Optional[Set[str]] = None,
    val_blocked_shas: Optional[Set[str]] = None,
    data_root: Optional[Path] = None,
    hash_tile_images: bool = False,
) -> int:
    if not manifest_path.is_file():
        return 0
    cm = json.loads(manifest_path.read_text(encoding="utf-8"))
    excl = cm.get("exclusions") or {}
    for tid in excl.get("all_excluded_tile_ids") or ():
        s = str(tid).strip()
        if s:
            tile_ids.add(s)
            if val_blocked_ids is not None:
                val_blocked_ids.add(s)
    for sha in _iter_sha_values(excl.get("excluded_image_sha256s")):
        sha256s.add(sha)
        if val_blocked_shas is not None:
            val_blocked_shas.add(sha)
    for sid, rects in (excl.get("exclusion_rects_by_schematic") or {}).items():
        for r in rects or ():
            rect = _parse_rect_entry(r, allow_dict=False)
            if rect is not None:
                _add_rect(rects_by_schematic, str(sid), rect, dedupe=True)

    count = 0
    for t in cm.get("tiles") or ():
        count += 1
        for k in ("tile_id", "source_tile_id"):
            tid = str(t.get(k) or "").strip()
            if tid:
                tile_ids.add(tid)
                if val_blocked_ids is not None:
                    val_blocked_ids.add(tid)
        sha = str(t.get("image_sha256") or "").strip()
        if sha:
            sha256s.add(sha)
            if val_blocked_shas is not None:
                val_blocked_shas.add(sha)
        if hash_tile_images and t.get("image_path"):
            rp = _resolve_repo_path(t["image_path"], data_root=data_root)
            if rp.is_file():
                s = _sha256_file(rp)
                sha256s.add(s)
                if val_blocked_shas is not None:
                    val_blocked_shas.add(s)
        xyxy = t.get("native_xyxy")
        sid = str(t.get("schematic_id") or "").strip()
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            _add_rect(rects_by_schematic, sid, _xyxy_to_xywh(xyxy), dedupe=True)
    return count


def _collect_check_set(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    dedupe_rects: bool = True,
) -> None:
    if not manifest_path.is_file():
        return
    cm = json.loads(manifest_path.read_text(encoding="utf-8"))
    for t in cm.get("tiles") or ():
        if t.get("tile_id"):
            tile_ids.add(str(t["tile_id"]))
        if t.get("image_sha256"):
            sha256s.add(str(t["image_sha256"]))
        xyxy = t.get("native_xyxy")
        sid = str(t.get("schematic_id") or "").strip()
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            _add_rect(rects_by_schematic, sid, _xyxy_to_xywh(xyxy), dedupe=dedupe_rects)


def _collect_external_ports(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
) -> int:
    if not manifest_path.is_file():
        return 0
    em = json.loads(manifest_path.read_text(encoding="utf-8"))
    count = 0
    for ex in em.get("examples") or ():
        count += 1
        ex_id = str(ex.get("id") or "").strip()
        if ex_id:
            tile_ids.add(ex_id)
        img_rel = ex.get("image")
        if img_rel:
            rp = manifest_path.parent / img_rel
            if rp.is_file():
                sha256s.add(_sha256_file(rp))
        crop = ex.get("source_crop_xywh")
        sid = _infer_schematic_id_from_str(str(ex.get("source_schematic") or ex.get("id") or ""))
        if sid and isinstance(crop, list) and len(crop) == 4:
            _add_rect(rects_by_schematic, sid, tuple(int(v) for v in crop), dedupe=True)  # type: ignore[arg-type]
    return count


def _collect_transistors(
    manifest_path: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
    rects_by_schematic: Dict[str, List[RectXYWH]],
    data_root: Optional[Path] = None,
) -> int:
    if not manifest_path.is_file():
        return 0
    tbm = json.loads(manifest_path.read_text(encoding="utf-8"))
    count = 0
    for t in tbm.get("tiles") or ():
        count += 1
        tid = str(t.get("tile_id") or "").strip()
        if tid:
            tile_ids.add(tid)
        sha = str(t.get("image_sha256") or "").strip()
        if sha:
            sha256s.add(sha)
        ip = t.get("image_path")
        if ip:
            rp = _resolve_repo_path(ip, data_root=data_root)
            if rp.is_file():
                sha256s.add(_sha256_file(rp))
        sid = str(t.get("schematic_id") or "").strip()
        xyxy = t.get("native_xyxy")
        if sid and isinstance(xyxy, list) and len(xyxy) == 4:
            _add_rect(rects_by_schematic, sid, _xyxy_to_xywh(xyxy), dedupe=True)
    return count


def _collect_shift_tiles(
    shift_dir: Path,
    *,
    tile_ids: Set[str],
    sha256s: Set[str],
) -> int:
    count = 0
    for fname in SHIFT_TILE_FILES:
        tile_ids.add(Path(fname).stem)
        tile_ids.add(fname)
        count += 1
        sp_img = shift_dir / fname
        if sp_img.is_file():
            sha256s.add(_sha256_file(sp_img))
    return count


# ---------------------------------------------------------------------------
# Composable Master Entrypoint
# ---------------------------------------------------------------------------

def load_exclusions(
    *,
    training_root: Optional[Path] = None,
    data_root: Optional[Path] = None,
    include_golden: bool = True,
    include_sx550_hires: bool = False,
    include_eval20: bool = False,
    include_val80: bool = False,
    include_ocr_val: bool = False,
    include_coils: bool = False,
    include_check_set: bool = False,
    include_external_ports: bool = False,
    include_transistors: bool = False,
    include_shift: bool = False,
    hash_files: bool = False,
    golden_manifest_path: Optional[Path] = None,
    sx550_manifest_path: Optional[Path] = None,
    gemini_ocr_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Composable zero-leakage exclusion loader aggregating any subset of held-out benchmarks."""
    troot = (
        Path(training_root)
        if training_root is not None
        else (_resolve_repo_path("training", data_root=data_root) if data_root is not None else TRAINING_ROOT)
    )
    tile_ids: Set[str] = set()
    sha256s: Set[str] = set()
    rects_by_schematic: Dict[str, List[RectXYWH]] = {}
    rects_by_brand: Dict[str, List[RectXYWH]] = {}

    if include_golden:
        gp = golden_manifest_path or (troot / "benchmarks" / "golden" / "manifest.json")
        _collect_golden(
            gp,
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
            rects_by_brand=rects_by_brand,
            data_root=data_root,
            hash_tile_images=hash_files,
            allow_dict_schematic_rects=False,
        )
    if include_sx550_hires:
        sp = sx550_manifest_path or _resolve_repo_path("tests/tile_benchmark/tiles_sx550_hires/manifest.json", data_root=data_root)
        _collect_sx550_hires(sp, tile_ids=tile_ids, sha256s=sha256s, rects_by_brand=rects_by_brand)
    splits: Set[str] = set()
    if include_eval20:
        splits.add("eval")
    if include_val80:
        splits.add("val")
    if splits:
        _collect_tile_labels(
            troot / "sources" / "tile_labels" / "manifest.json",
            splits=splits,
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
        )
    if include_ocr_val:
        odir = gemini_ocr_dir or (troot / "sources" / "ocr_labels")
        mb_rects = _load_multi_brand_rects(troot / "multi_brand_tiles" / "manifest.json")
        _collect_ocr_labels_val(
            odir,
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_brand=rects_by_brand,
            rects_by_schematic=rects_by_schematic,
            mb_rects=mb_rects,
            include_crops_jsonl=hash_files,
            hash_manifest_images=hash_files,
        )
    if include_coils:
        _collect_coils(
            troot / "benchmarks" / "coils" / "manifest.json",
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
            data_root=data_root,
            hash_tile_images=hash_files,
        )
    if include_check_set:
        _collect_check_set(
            troot / "benchmarks" / "regression" / "manifest.json",
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
        )
    if include_external_ports:
        _collect_external_ports(
            troot / "benchmarks" / "external_ports" / "manifest.json",
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
        )
    if include_transistors:
        _collect_transistors(
            troot / "benchmarks" / "transistors" / "manifest.json",
            tile_ids=tile_ids,
            sha256s=sha256s,
            rects_by_schematic=rects_by_schematic,
            data_root=data_root,
        )
    if include_shift:
        _collect_shift_tiles(troot / "multi_brand_tiles" / "images", tile_ids=tile_ids, sha256s=sha256s)

    return {
        "excluded_tile_ids": tile_ids,
        "excluded_sha256s": sha256s,
        "exclusion_rects_by_schematic": rects_by_schematic,
        "exclusion_rects_by_brand": rects_by_brand,
    }


# ---------------------------------------------------------------------------
# Backward-Compatible Preset Loaders (preserving exact legacy return schemas)
# ---------------------------------------------------------------------------

def load_all_exclusions(training_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Aggregate held-out tile IDs, image SHA-256s, and parent-sheet exclusion rectangles across:
      1. `training/benchmarks/golden/manifest.json`
      2. `training/sources/tile_labels/manifest.json` (`split == 'eval'`)
      3. `training/sources/ocr_labels/manifest.json` (`split == 'val'`)
      4. `training/benchmarks/coils/manifest.json`
    """
    res = load_exclusions(
        training_root=training_root,
        include_golden=True,
        include_eval20=True,
        include_ocr_val=True,
        include_coils=True,
    )
    return {
        "excluded_tile_ids": res["excluded_tile_ids"],
        "excluded_sha256s": res["excluded_sha256s"],
        "exclusion_rects_by_schematic": res["exclusion_rects_by_schematic"],
    }


def load_golden_exclusions(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return structured zero-leakage exclusion tables from `training/benchmarks/golden/manifest.json`."""
    p = Path(manifest_path) if manifest_path is not None else DEFAULT_GOLDEN_MANIFEST_PATH
    if not p.is_file():
        raise FileNotFoundError(f"Frozen golden eval manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    excl = data.get("exclusions", {})
    by_brand = {
        b: [tuple(int(v) for v in it["pixel_bbox"]) for it in items]
        for b, items in (excl.get("exclusion_rects_by_brand") or {}).items()
    }
    by_schem = {
        s: [tuple(int(v) for v in it["pixel_bbox"]) for it in items]
        for s, items in (excl.get("exclusion_rects_by_schematic") or {}).items()
    }
    return {
        "all_excluded_tile_ids": set(excl.get("all_excluded_tile_ids") or []),
        "exclusion_rects_by_brand": by_brand,
        "exclusion_rects_by_schematic": by_schem,
        "excluded_image_sha256s": set((excl.get("excluded_image_sha256s") or {}).keys()),
        "parent_schematics": data.get("parent_schematics") or {},
    }


def load_golden_and_sx550_exclusions(
    golden_manifest_path: Path,
    sx550_manifest_path: Path,
) -> Dict[str, Any]:
    """Compat loader for `ocr_synth.load_golden_exclusions(golden_manifest_path, sx550_manifest_path)`."""
    tile_ids: Set[str] = set()
    sha256s: Set[str] = set()
    golden_rects_by_brand: Dict[str, List[RectXYWH]] = {}
    _collect_golden(
        golden_manifest_path,
        tile_ids=tile_ids,
        sha256s=sha256s,
        rects_by_schematic={},
        rects_by_brand=golden_rects_by_brand,
        dedupe_rects=False,
    )
    excluded_rects_by_brand: Dict[str, List[RectXYWH]] = {b: list(rs) for b, rs in golden_rects_by_brand.items()}
    _collect_sx550_hires(sx550_manifest_path, tile_ids=tile_ids, sha256s=sha256s, rects_by_brand=excluded_rects_by_brand)
    return {
        "excluded_tile_ids": tile_ids,
        "excluded_sha256s": sha256s,
        "excluded_rects_by_brand": excluded_rects_by_brand,
        "golden_rects_by_brand": golden_rects_by_brand,
    }


def load_gemini_val_exclusions(
    gemini_dir: Path,
) -> Tuple[Set[str], Set[str], Dict[str, List[RectXYWH]]]:
    """Compat loader for `ocr_synth._load_gemini_val_exclusions(gemini_dir)`."""
    val_tids: Set[str] = set()
    val_shas: Set[str] = set()
    val_rects_by_brand: Dict[str, List[RectXYWH]] = {}
    mb_rects = _load_multi_brand_rects(DEFAULT_MULTI_BRAND_MANIFEST_PATH)
    _collect_ocr_labels_val(
        gemini_dir,
        tile_ids=val_tids,
        sha256s=val_shas,
        rects_by_brand=val_rects_by_brand,
        rects_by_schematic={},
        mb_rects=mb_rects,
        include_crops_jsonl=True,
        include_manifest=False,
        dedupe_rects=False,
    )
    return val_tids, val_shas, val_rects_by_brand


def load_5way_exclusions(data_root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Build unified 5-way zero-leakage exclusion index keyed by `schematic_id`
    covering golden_eval, sx550_hires, gemini_ocr val, tiles_1000_gt val/eval, and check_set_v1.
    """
    golden_p = _resolve_existing_path("training/benchmarks/golden/manifest.json", data_root=data_root)
    sx550_p = _resolve_existing_path("tests/tile_benchmark/tiles_sx550_hires/manifest.json", data_root=data_root)
    gem_dir = _resolve_existing_path("training/sources/ocr_labels", data_root=data_root)
    t1000_gt_p = _resolve_existing_path("training/sources/tile_labels/manifest.json", data_root=data_root)
    check_p = _resolve_existing_path("training/benchmarks/regression/manifest.json", data_root=data_root)

    excl_ids: Set[str] = set()
    excl_shas: Set[str] = set()
    rects_xywh: Dict[str, List[RectXYWH]] = {}
    rects_brand: Dict[str, List[RectXYWH]] = {}

    if golden_p and sx550_p:
        g_ex = load_golden_and_sx550_exclusions(golden_p, sx550_p)
        excl_ids |= g_ex["excluded_tile_ids"]
        excl_shas |= g_ex["excluded_sha256s"]
        for b, rects in g_ex["excluded_rects_by_brand"].items():
            sid = _brand_to_base_sid(b)
            rects_xywh.setdefault(sid, []).extend(rects)

    if gem_dir:
        mb_rects = _load_multi_brand_rects(DEFAULT_MULTI_BRAND_MANIFEST_PATH)
        _collect_ocr_labels_val(
            gem_dir,
            tile_ids=excl_ids,
            sha256s=excl_shas,
            rects_by_brand=rects_brand,
            rects_by_schematic=rects_xywh,
            mb_rects=mb_rects,
            include_crops_jsonl=True,
            include_manifest_parent_bbox=True,
            dedupe_rects=False,
        )
        for b, rects in rects_brand.items():
            sid = _brand_to_base_sid(b)
            rects_xywh.setdefault(sid, []).extend(rects)

    tile_meta_by_id: Dict[str, Dict[str, Any]] = {}
    if t1000_gt_p:
        _collect_tile_labels(
            t1000_gt_p,
            splits={"val", "eval"},
            tile_ids=excl_ids,
            sha256s=excl_shas,
            rects_by_schematic=rects_xywh,
            tile_meta_by_id=tile_meta_by_id,
            dedupe_rects=False,
        )
    if check_p:
        _collect_check_set(
            check_p, tile_ids=excl_ids, sha256s=excl_shas, rects_by_schematic=rects_xywh, dedupe_rects=False
        )

    excl_xyxy_by_sid: Dict[str, List[RectXYXY]] = {
        sid: [(x, y, x + w, y + h) for x, y, w, h in rs] for sid, rs in rects_xywh.items()
    }
    return {
        "excl_ids": excl_ids,
        "excl_shas": excl_shas,
        "excl_xyxy_by_sid": excl_xyxy_by_sid,
        "tile_meta_by_id": tile_meta_by_id,
    }


def load_wire_field_exclusions(data_root: Optional[Path] = None) -> Dict[str, Any]:
    """Load complete zero-leakage exclusion sets across EVERY held-out benchmark for wire_field."""
    troot = _resolve_repo_path("training", data_root=data_root)
    base_excl = load_all_exclusions(training_root=troot)

    train_tile_ids: Set[str] = set(base_excl["excluded_tile_ids"])
    train_sha256s: Set[str] = set(base_excl["excluded_sha256s"])
    train_rects: Dict[str, List[RectXYWH]] = {
        str(k): [tuple(int(v) for v in r) for r in vlist]
        for k, vlist in base_excl["exclusion_rects_by_schematic"].items()
    }
    val_blocked_ids: Set[str] = set(train_tile_ids)
    val_blocked_shas: Set[str] = set(train_sha256s)

    counts: Dict[str, int] = {
        "load_all_exclusions_ids": len(train_tile_ids),
        "load_all_exclusions_shas": len(train_sha256s),
    }
    counts["golden_eval_tiles"] = _collect_golden(
        _resolve_repo_path("training/benchmarks/golden/manifest.json", data_root=data_root),
        tile_ids=train_tile_ids, sha256s=train_sha256s, rects_by_schematic=train_rects, rects_by_brand={},
        val_blocked_ids=val_blocked_ids, val_blocked_shas=val_blocked_shas,
        data_root=data_root, hash_tile_images=True, allow_dict_schematic_rects=False,
    )
    tl_counts = _collect_tile_labels(
        _resolve_repo_path("training/sources/tile_labels/manifest.json", data_root=data_root),
        splits={"eval", "val"}, tile_ids=train_tile_ids, sha256s=train_sha256s, rects_by_schematic=train_rects,
        val_blocked_splits={"eval"}, val_blocked_ids=val_blocked_ids, val_blocked_shas=val_blocked_shas,
    )
    counts["eval20_tiles"] = tl_counts.get("eval", 0)
    counts["val80_tiles"] = tl_counts.get("val", 0)
    counts["coil_bench_tiles"] = _collect_coils(
        _resolve_repo_path("training/benchmarks/coils/manifest.json", data_root=data_root),
        tile_ids=train_tile_ids, sha256s=train_sha256s, rects_by_schematic=train_rects,
        val_blocked_ids=val_blocked_ids, val_blocked_shas=val_blocked_shas,
        data_root=data_root, hash_tile_images=True,
    )
    counts["port_bench_examples"] = _collect_external_ports(
        _resolve_repo_path("training/benchmarks/external_ports/manifest.json", data_root=data_root),
        tile_ids=train_tile_ids, sha256s=train_sha256s, rects_by_schematic=train_rects,
    )
    counts["transistor_bench_tiles"] = _collect_transistors(
        _resolve_repo_path("training/benchmarks/transistors/manifest.json", data_root=data_root),
        tile_ids=train_tile_ids, sha256s=train_sha256s, rects_by_schematic=train_rects, data_root=data_root,
    )
    counts["shift_tiles"] = _collect_shift_tiles(
        _resolve_repo_path("training/multi_brand_tiles/images", data_root=data_root),
        tile_ids=train_tile_ids, sha256s=train_sha256s,
    )
    counts["total_excluded_tile_ids"] = len(train_tile_ids)
    counts["total_excluded_sha256s"] = len(train_sha256s)
    counts["total_excluded_rects"] = sum(len(v) for v in train_rects.values())

    return {
        "excluded_tile_ids": train_tile_ids,
        "excluded_sha256s": train_sha256s,
        "exclusion_rects_by_schematic": train_rects,
        "val_blocked_tile_ids": val_blocked_ids,
        "val_blocked_sha256s": val_blocked_shas,
        "counts": counts,
    }


def load_zero_leakage_exclusions(gemini_dir: Path) -> Dict[str, Any]:
    """Compat loader for `text_det_synth.load_zero_leakage_exclusions(gemini_dir)`."""
    excl_ids: Set[str] = set()
    excl_shas: Set[str] = set()
    excl_rects_by_brand: Dict[str, List[RectXYWH]] = {}
    _collect_golden(
        DEFAULT_GOLDEN_MANIFEST_PATH,
        tile_ids=excl_ids,
        sha256s=excl_shas,
        rects_by_schematic={},
        rects_by_brand=excl_rects_by_brand,
        include_tile_entries=True,
        dedupe_rects=False,
    )
    mb_rects = _load_multi_brand_rects(DEFAULT_MULTI_BRAND_MANIFEST_PATH)
    val_tile_ids = _collect_ocr_labels_val(
        gemini_dir,
        tile_ids=excl_ids,
        sha256s=excl_shas,
        rects_by_brand=excl_rects_by_brand,
        rects_by_schematic={},
        mb_rects=mb_rects,
        hash_manifest_images=True,
        dedupe_rects=False,
    )
    return {
        "excl_ids": excl_ids,
        "excl_shas": excl_shas,
        "excl_rects_by_brand": excl_rects_by_brand,
        "mb_rects": mb_rects,
        "val_tile_ids": val_tile_ids,
    }


__all__ = [
    "DEFAULT_GOLDEN_MANIFEST_PATH",
    "DEFAULT_MULTI_BRAND_MANIFEST_PATH",
    "DEFAULT_SX550_MANIFEST_PATH",
    "SHIFT_TILE_FILES",
    "load_5way_exclusions",
    "load_all_exclusions",
    "load_exclusions",
    "load_gemini_val_exclusions",
    "load_golden_and_sx550_exclusions",
    "load_golden_exclusions",
    "load_wire_field_exclusions",
    "load_zero_leakage_exclusions",
]
