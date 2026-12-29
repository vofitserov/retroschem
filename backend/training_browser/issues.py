"""Structured recognition issue flagger & feedback queue for R&D Studio.

Persists region-tagged recognition issues under ``training/issues/issues.json``
along with cropped PNG visual snapshots under ``training/issues/crops/<id>.png``
so issues flagged while inspecting tiles can be fed directly back into algorithm
debugging and verification runs.

Design invariant: pure Python stdlib at module import time; Pillow is imported
lazily only when generating region crops.

Algorithm stage: Training Data Browser (R&D Studio Recognition Issue Queue).
"""

from __future__ import annotations

import io
import json
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote

VALID_ISSUE_CATEGORIES: Tuple[str, ...] = (
    "symbol",
    "pins",
    "ocr",
    "wiring",
    "gnd",
    "layout",
    "other",
)

VALID_ISSUE_STATUSES: Tuple[str, ...] = (
    "open",
    "in_progress",
    "fixed",
    "verified",
)

_SAFE_ISSUE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,64}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_issue_id(issue_id: str) -> str:
    iid = str(issue_id or "").strip()
    if not iid or not _SAFE_ISSUE_ID_RE.match(iid) or ".." in iid:
        raise ValueError(f"Invalid issue_id: {issue_id!r}")
    return iid


def _normalize_bbox(bbox: Sequence[Any]) -> List[int]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must be a 4-element [x, y, w, h] sequence in pixels")
    vals = [int(round(float(v))) for v in bbox]
    x, y, w, h = vals
    if w < 2 or h < 2:
        raise ValueError("bbox width and height must be at least 2 pixels")
    return [max(0, x), max(0, y), w, h]


def _save_region_crop(
    source_image_path: Path,
    bbox: Sequence[int],
    dest_path: Path,
    *,
    pad_px: int = 36,
) -> bool:
    """Crop ``bbox`` with surrounding context padding and draw a crisp highlight box."""
    if not source_image_path or not source_image_path.is_file():
        return False
    try:
        from PIL import Image, ImageDraw

        with Image.open(source_image_path) as im:
            rgb = im.convert("RGB")
            iw, ih = rgb.size
            x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            bx0 = max(0, min(iw - 1, x))
            by0 = max(0, min(ih - 1, y))
            bx1 = max(bx0 + 1, min(iw, x + w))
            by1 = max(by0 + 1, min(ih, y + h))

            cx0 = max(0, bx0 - pad_px)
            cy0 = max(0, by0 - pad_px)
            cx1 = min(iw, bx1 + pad_px)
            cy1 = min(ih, by1 + pad_px)

            cropped = rgb.crop((cx0, cy0, cx1, cy1))
            draw = ImageDraw.Draw(cropped)
            rx0, ry0 = bx0 - cx0, by0 - cy0
            rx1, ry1 = bx1 - cx0, by1 - cy0
            draw.rectangle([rx0, ry0, rx1, ry1], outline=(248, 113, 113), width=2)

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            cropped.save(dest_path, format="PNG", optimize=True)
            return True
    except Exception:
        return False


class IssueStore:
    """Thread-safe JSON + crop-PNG store for recognition issues under ``training/issues/``.

    Algorithm stage: Training Data Browser (R&D Studio Recognition Issue Queue).
    """

    def __init__(self, training_root: Path) -> None:
        self._training_root = Path(training_root).resolve()
        self._issues_dir = self._training_root / "issues"
        self._crops_dir = self._issues_dir / "crops"
        self._json_path = self._issues_dir / "issues.json"
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> List[Dict[str, Any]]:
        if not self._json_path.is_file():
            return []
        try:
            raw = json.loads(self._json_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("issues"), list):
                return [x for x in raw["issues"] if isinstance(x, dict)]
            if isinstance(raw, list):
                return [x for x in raw if isinstance(x, dict)]
        except (OSError, ValueError):
            return []
        return []

    def _write_all_unlocked(self, issues: List[Dict[str, Any]]) -> None:
        self._issues_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "updated_at": _utc_now_iso(),
            "count": len(issues),
            "issues": issues,
        }
        tmp = self._json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._json_path)

    def _decorate(self, item: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(item)
        iid = str(out.get("id") or "")
        enc = quote(iid, safe="")
        has_crop = bool(out.get("crop_rel_path")) and (self._training_root / str(out["crop_rel_path"])).is_file()
        out["has_crop"] = has_crop
        out["crop_url"] = f"/api/training-data/issues/{enc}/crop" if has_crop else None
        out["brief_url"] = f"/api/training-data/issues/{enc}/brief"
        return out

    def list_issues(
        self,
        *,
        status: Optional[str] = None,
        category: Optional[str] = None,
        item_id: Optional[str] = None,
        sheet_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """List stored issues with optional filtering and per-status / per-category counts."""
        with self._lock:
            all_issues = self._read_all_unlocked()

        status_counts: Dict[str, int] = {s: 0 for s in VALID_ISSUE_STATUSES}
        category_counts: Dict[str, int] = {c: 0 for c in VALID_ISSUE_CATEGORIES}
        for it in all_issues:
            st = str(it.get("status") or "open")
            cat = str(it.get("category") or "other")
            if st in status_counts:
                status_counts[st] += 1
            if cat in category_counts:
                category_counts[cat] += 1

        filtered = all_issues
        if status and status != "all":
            filtered = [x for x in filtered if x.get("status") == status]
        if category and category != "all":
            filtered = [x for x in filtered if x.get("category") == category]
        if item_id:
            filtered = [x for x in filtered if x.get("item_id") == item_id]
        if sheet_id:
            filtered = [x for x in filtered if x.get("sheet_id") == sheet_id]

        filtered_sorted = sorted(
            filtered,
            key=lambda x: str(x.get("created_at") or ""),
            reverse=True,
        )
        return {
            "total": len(all_issues),
            "filtered_total": len(filtered_sorted),
            "open_count": status_counts["open"] + status_counts["in_progress"],
            "status_counts": status_counts,
            "category_counts": category_counts,
            "categories": list(VALID_ISSUE_CATEGORIES),
            "statuses": list(VALID_ISSUE_STATUSES),
            "issues": [self._decorate(x) for x in filtered_sorted],
        }

    def get_issue(self, issue_id: str) -> Dict[str, Any]:
        iid = _validate_issue_id(issue_id)
        with self._lock:
            for it in self._read_all_unlocked():
                if it.get("id") == iid:
                    return self._decorate(it)
        raise KeyError(f"Issue not found: {iid}")

    def create_issue(
        self,
        *,
        item_id: str,
        bbox: Sequence[Any],
        category: str,
        note: str,
        active_layer: str = "schematic",
        tile_id: str = "",
        dataset: str = "",
        sheet_id: Optional[str] = None,
        job_id: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        source_image_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Create and persist a new recognition issue along with an auto-cropped region PNG."""
        clean_item = str(item_id or "").strip()
        if not clean_item:
            raise ValueError("item_id is required")
        clean_cat = str(category or "other").strip().lower()
        if clean_cat not in VALID_ISSUE_CATEGORIES:
            raise ValueError(f"Invalid category {clean_cat!r}; expected one of {VALID_ISSUE_CATEGORIES}")
        clean_note = str(note or "").strip()
        if not clean_note:
            raise ValueError("note is required")
        norm_bbox = _normalize_bbox(bbox)

        ts = _utc_now_iso()
        day_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
        issue_id = f"iss_{day_tag}_{secrets.token_hex(3)}"

        crop_rel_path: Optional[str] = None
        if source_image_path is not None:
            crop_dest = self._crops_dir / f"{issue_id}.png"
            if _save_region_crop(source_image_path, norm_bbox, crop_dest):
                crop_rel_path = crop_dest.relative_to(self._training_root).as_posix()

        src_rel: Optional[str] = None
        if source_image_path is not None:
            try:
                res = source_image_path.resolve()
                if res.is_relative_to(self._training_root):
                    src_rel = res.relative_to(self._training_root).as_posix()
                else:
                    src_rel = str(res)
            except OSError:
                src_rel = str(source_image_path)

        record: Dict[str, Any] = {
            "id": issue_id,
            "created_at": ts,
            "updated_at": ts,
            "item_id": clean_item,
            "tile_id": str(tile_id or (clean_item.split(":", 1)[1] if ":" in clean_item else clean_item)),
            "dataset": str(dataset or (clean_item.split(":", 1)[0] if ":" in clean_item else "")),
            "sheet_id": sheet_id or None,
            "job_id": job_id or None,
            "bbox": norm_bbox,
            "category": clean_cat,
            "note": clean_note,
            "active_layer": str(active_layer or "schematic").strip(),
            "status": "open",
            "context": dict(context or {}),
            "source_image_rel": src_rel,
            "crop_rel_path": crop_rel_path,
        }

        with self._lock:
            issues = self._read_all_unlocked()
            issues.append(record)
            self._write_all_unlocked(issues)

        return self._decorate(record)

    def update_issue(
        self,
        issue_id: str,
        *,
        status: Optional[str] = None,
        category: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        iid = _validate_issue_id(issue_id)
        if status is not None and status not in VALID_ISSUE_STATUSES:
            raise ValueError(f"Invalid status {status!r}; expected one of {VALID_ISSUE_STATUSES}")
        if category is not None and category not in VALID_ISSUE_CATEGORIES:
            raise ValueError(f"Invalid category {category!r}; expected one of {VALID_ISSUE_CATEGORIES}")

        with self._lock:
            issues = self._read_all_unlocked()
            target: Optional[Dict[str, Any]] = None
            for it in issues:
                if it.get("id") == iid:
                    target = it
                    break
            if target is None:
                raise KeyError(f"Issue not found: {iid}")
            if status is not None:
                target["status"] = status
            if category is not None:
                target["category"] = category
            if note is not None and str(note).strip():
                target["note"] = str(note).strip()
            target["updated_at"] = _utc_now_iso()
            self._write_all_unlocked(issues)
            return self._decorate(target)

    def delete_issue(self, issue_id: str) -> Dict[str, Any]:
        iid = _validate_issue_id(issue_id)
        with self._lock:
            issues = self._read_all_unlocked()
            kept: List[Dict[str, Any]] = []
            removed: Optional[Dict[str, Any]] = None
            for it in issues:
                if it.get("id") == iid:
                    removed = it
                else:
                    kept.append(it)
            if removed is None:
                raise KeyError(f"Issue not found: {iid}")
            self._write_all_unlocked(kept)

        crop_rel = removed.get("crop_rel_path")
        if crop_rel:
            crop_p = (self._training_root / str(crop_rel)).resolve()
            if crop_p.is_relative_to(self._issues_dir) and crop_p.is_file():
                try:
                    crop_p.unlink()
                except OSError:
                    pass
        return {"deleted": True, "id": iid}

    def get_crop_bytes(self, issue_id: str) -> Tuple[bytes, str]:
        issue = self.get_issue(issue_id)
        crop_rel = issue.get("crop_rel_path")
        if not crop_rel:
            raise FileNotFoundError(f"No crop snapshot saved for issue {issue_id}")
        crop_p = (self._training_root / str(crop_rel)).resolve()
        if not crop_p.is_relative_to(self._issues_dir) or not crop_p.is_file():
            raise FileNotFoundError(f"Crop snapshot missing on disk for issue {issue_id}")
        return crop_p.read_bytes(), "image/png"

    def render_brief_markdown(self, issue_id: str) -> Dict[str, Any]:
        """Render a structured Markdown brief ready to paste into an algorithm debugging session."""
        issue = self.get_issue(issue_id)
        bx, by, bw, bh = issue["bbox"]
        lines = [
            f"### Recognition Issue `{issue['id']}` [{issue['category'].upper()}] ({issue['status']})",
            f"- **Item / Tile:** `{issue['item_id']}`",
            f"- **Region (px):** `[x={bx}, y={by}, w={bw}, h={bh}]`",
            f"- **Observed on Layer:** `{issue['active_layer']}`",
        ]
        if issue.get("sheet_id"):
            lines.append(f"- **Ingested Sheet:** `{issue['sheet_id']}`")
        if issue.get("job_id"):
            lines.append(f"- **Storefront Job:** `{issue['job_id']}`")
        if issue.get("source_image_rel"):
            lines.append(f"- **Source Image:** `training/{issue['source_image_rel']}`" if not str(issue["source_image_rel"]).startswith("/") else f"- **Source Image:** `{issue['source_image_rel']}`")
        if issue.get("crop_rel_path"):
            lines.append(f"- **Region Crop Snapshot:** `training/{issue['crop_rel_path']}`")
        lines.append(f"- **Observation:** {issue['note']}")
        ctx = issue.get("context") or {}
        if ctx:
            nearby = ctx.get("nearby_components")
            if isinstance(nearby, list) and nearby:
                lines.append(f"- **Nearby Detected Components:** {', '.join(str(x) for x in nearby[:12])}")
            if ctx.get("erc_summary"):
                lines.append(f"- **ERC Summary:** {ctx['erc_summary']}")
        markdown = "\n".join(lines) + "\n"
        return {"id": issue["id"], "markdown": markdown, "issue": issue}


__all__ = [
    "IssueStore",
    "VALID_ISSUE_CATEGORIES",
    "VALID_ISSUE_STATUSES",
]
