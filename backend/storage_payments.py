"""
Persistent Training Dataset Archive & $1.00 Payment Gate for RetroSchem Storefront.

Responsibilities:
1. Store every uploaded schematic image + cropped training input + auto-generated
   YOLOv11n-pose 20-class/4-keypoint pseudo-labels + extracted SchematicModel JSON
   + downloadable LTspice/SPICE/SVG artifacts under `data/training_store/<job_id>/`
   and index them in SQLite (`data/store.db`) for future model training.
2. Enforce a server-side $1.00 (100 cents USD) payment gate before releasing any
   downloadable schematic representation (.asc, .cir, .json, .svg, .zip):
   - Live Stripe Checkout when `STRIPE_SECRET_KEY` is configured (with HMAC-SHA256
     webhook verification via `STRIPE_WEBHOOK_SECRET` + session polling on return).
   - Built-in local Test Checkout mode when `STRIPE_SECRET_KEY` is absent so the
     full upload -> store -> render -> $1 checkout -> download flow works locally
     with zero external keys.

Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import secrets
import sqlite3
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common.image_headers import decode_data_url_bytes
from .fullres_previews import (
    build_job_preview_urls,
    get_job_fullres_layer,
    render_fullres_layer,
)
import logging

_log = logging.getLogger(__name__)

PRICE_CENTS = 100  # $1.00 USD
PRICE_CURRENCY = "usd"
PRICE_DISPLAY = "$1.00"

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = _REPO_ROOT / "data"


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as an ISO-8601 Z string.

    Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
    Inputs: None.
    Outputs: Timestamp string in '%Y-%m-%dT%H:%M:%SZ' format.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_stem(filename: str) -> str:
    """Sanitize a filename stem to alphanumeric, hyphen, and underscore characters (max 64 chars).

    Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
    Inputs: filename (str) original upload name or schematic title.
    Outputs: Filesystem-safe non-empty stem string, defaulting to 'schematic'.
    """
    stem = Path(filename or "schematic").stem
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in stem).strip("_")
    return (cleaned or "schematic")[:64]


def _safe_ext(filename: str) -> str:
    """Extract a whitelisted lowercase image extension from a filename, defaulting to '.png'.

    Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
    Inputs: filename (str) uploaded filename.
    Outputs: Lowercase extension in {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'}.
    """
    ext = Path(filename or "").suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}:
        return ext
    return ".png"


def _build_yolo_pose_labels(recognition: Any) -> Tuple[str, int]:
    """Export recognized schematic components into YOLOv11n-pose pseudo-label text lines.

    Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
    Inputs: recognition (RecognitionResult-like) exposing .meta (orig_width/orig_height) and
        .schematic components with source_bbox and optional annotation port coordinates.
    Outputs: Tuple (yolo_txt, label_count) with normalized box and 4-keypoint pose lines.
    """
    from .vision_model.schema import CLASS_TO_ID, NUM_KEYPOINTS

    meta = recognition.meta or {}
    img_w = float(max(1, int(meta.get("orig_width") or 1)))
    img_h = float(max(1, int(meta.get("orig_height") or 1)))
    sch = recognition.schematic
    if sch is None:
        return "", 0

    lines: List[str] = []
    comps = sch.components if hasattr(sch, "components") else sch.get("components", [])
    for comp in comps:
        ctype = comp.type if hasattr(comp, "type") else comp.get("type", "")
        if ctype == "opamp2":
            ctype = "opamp"
        cls_id = CLASS_TO_ID.get(ctype)
        bbox = comp.source_bbox if hasattr(comp, "source_bbox") else comp.get("source_bbox")
        if cls_id is None or not bbox or len(bbox) != 4:
            continue
        bx, by, bw, bh = [float(v) for v in bbox]
        if bw <= 1.0 or bh <= 1.0:
            continue
        cx = max(0.0, min(1.0, (bx + bw * 0.5) / img_w))
        cy = max(0.0, min(1.0, (by + bh * 0.5) / img_h))
        nw = max(0.001, min(1.0, bw / img_w))
        nh = max(0.001, min(1.0, bh / img_h))

        # Recover keypoints if stored in annotations, otherwise use bbox edge centers
        ann = (comp.annotations if hasattr(comp, "annotations") else comp.get("annotations")) or {}
        ports = ann.get("ports") or []
        kpts: List[Tuple[float, float, int]] = []
        for p in ports[:NUM_KEYPOINTS]:
            if isinstance(p, dict) and "x" in p and "y" in p:
                kx = max(0.0, min(1.0, float(p["x"]) / img_w))
                ky = max(0.0, min(1.0, float(p["y"]) / img_h))
                kpts.append((kx, ky, 2))
        while len(kpts) < NUM_KEYPOINTS:
            kpts.append((0.0, 0.0, 0))

        kp_str = " ".join(f"{kx:.6f} {ky:.6f} {vis}" for kx, ky, vis in kpts)
        lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f} {kp_str}")

    return "\n".join(lines) + ("\n" if lines else ""), len(lines)


class SchematicStore:
    """SQLite + filesystem store for uploaded training schematics and $1 payment orders.

    Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
    """

    def __init__(self, data_dir: Optional[Path] = None) -> None:
        """Initialize archive directories and ensure the SQLite schema exists.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: data_dir (Optional[Path]) root data directory; defaults to DEFAULT_DATA_DIR.
        Outputs: None (creates data/training_store directories and initializes store.db).
        """
        self.data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
        self.training_dir = self.data_dir / "training_store"
        self.db_path = self.data_dir / "store.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.training_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a SQLite connection to store.db with sqlite3.Row dict-like row access.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: None (uses self.db_path).
        Outputs: Configured sqlite3.Connection instance.
        """
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Create the jobs and payment_orders SQLite tables and indexes if absent.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: None.
        Outputs: None (executes idempotent DDL script against store.db).
        """
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    title TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    orig_width INTEGER NOT NULL,
                    orig_height INTEGER NOT NULL,
                    cropped INTEGER NOT NULL DEFAULT 0,
                    store_for_training INTEGER NOT NULL DEFAULT 1,
                    training_dir TEXT NOT NULL,
                    yolo_label_count INTEGER NOT NULL DEFAULT 0,
                    components_count INTEGER NOT NULL DEFAULT 0,
                    nets_count INTEGER NOT NULL DEFAULT 0,
                    junctions_count INTEGER NOT NULL DEFAULT 0,
                    crossings_count INTEGER NOT NULL DEFAULT 0,
                    erc_valid INTEGER NOT NULL DEFAULT 0,
                    vision_model_active INTEGER NOT NULL DEFAULT 0,
                    vision_model_name TEXT,
                    price_cents INTEGER NOT NULL DEFAULT 100,
                    paid INTEGER NOT NULL DEFAULT 0,
                    paid_at TEXT,
                    payment_provider TEXT,
                    payment_ref TEXT,
                    buyer_email TEXT,
                    download_token TEXT
                );

                CREATE TABLE IF NOT EXISTS payment_orders (
                    order_id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    provider_session_id TEXT,
                    amount_cents INTEGER NOT NULL,
                    currency TEXT NOT NULL,
                    status TEXT NOT NULL,
                    buyer_email TEXT,
                    completed_at TEXT,
                    FOREIGN KEY (job_id) REFERENCES jobs(job_id)
                );

                CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_orders_job ON payment_orders(job_id);
                """
            )

    @property
    def stripe_secret_key(self) -> Optional[str]:
        """Read the trimmed STRIPE_SECRET_KEY environment variable when configured.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: None (reads os.environ['STRIPE_SECRET_KEY']).
        Outputs: Non-empty Stripe API secret key string, or None when unset.
        """
        key = os.environ.get("STRIPE_SECRET_KEY", "").strip()
        return key or None

    @property
    def stripe_webhook_secret(self) -> Optional[str]:
        """Read the trimmed STRIPE_WEBHOOK_SECRET environment variable when configured.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: None (reads os.environ['STRIPE_WEBHOOK_SECRET']).
        Outputs: Non-empty Stripe webhook signing secret string, or None when unset.
        """
        sec = os.environ.get("STRIPE_WEBHOOK_SECRET", "").strip()
        return sec or None

    @property
    def payment_mode(self) -> str:
        """Return the active billing mode ('free', 'demo', or 'stripe').

        Controlled by ``RETROSCHEM_BILLING_MODE`` (default ``'free'``; falls back to
        ``'stripe'`` automatically when ``STRIPE_SECRET_KEY`` is configured and the
        mode is not explicitly forced to ``'free'``).

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: None.
        Outputs: Mode string ``'free'``, ``'demo'``, or ``'stripe'``.
        """
        explicit = os.environ.get("RETROSCHEM_BILLING_MODE", "").strip().lower()
        if explicit in ("free", "demo", "stripe"):
            if explicit == "stripe" and not self.stripe_secret_key:
                return "demo"
            return explicit
        if self.stripe_secret_key:
            return "stripe"
        return "free"

    def save_conversion_job(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        recognition: Any,
        erc_dict: Dict[str, Any],
        asc_text: str,
        cir_text: str,
        underlay_b64: str,
        store_for_training: bool = True,
        crop_box: Optional[Tuple[float, float, float, float]] = None,
        asy_files: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Persist uploaded image, training archive artifacts, gated exports, and SQLite job row.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: raw_bytes (bytes), filename (str), recognition result, erc_dict (dict),
            asc_text/cir_text/underlay_b64 (str), store_for_training (bool), optional
            normalized crop_box tuple, and optional custom .asy symbol files mapping.
        Outputs: Storefront job response dict built by build_job_response (writes artifacts under
            data/training_store/<job_id>/ and inserts an unpaid row in jobs).
        """
        job_id = secrets.token_hex(8)
        created_at = _utc_now_iso()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        ext = _safe_ext(filename)
        sch = recognition.schematic
        sch_dict = sch.model_dump() if hasattr(sch, "model_dump") else dict(sch)
        meta = recognition.meta or {}
        previews = recognition.previews or {}
        ocr_tokens = recognition.ocr_tokens or []
        vector_summary = recognition.vector_summary or {}
        vector_svg = recognition.vector_svg or ""

        job_dir = self.training_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        # 1. Save raw uploaded schematic image for future training
        orig_path = job_dir / f"original{ext}"
        orig_path.write_bytes(raw_bytes)

        # 2. Save full native-resolution training input PNG (exact native ROI if cropped, never 2400px-capped!)
        if (not meta.get("cropped")) and ext == ".png":
            (job_dir / "training_input.png").write_bytes(raw_bytes)
        elif meta.get("large_sheet_tiled") or crop_box is not None:
            full_orig_bytes, _, _, _ = render_fullres_layer(
                "original",
                raw_bytes=raw_bytes,
                filename=filename,
                schematic=sch_dict,
                meta=meta,
                previews=previews,
                crop_box=crop_box,
            )
            (job_dir / "training_input.png").write_bytes(full_orig_bytes)
        else:
            norm_bytes = decode_data_url_bytes(previews.get("original", ""))
            if norm_bytes:
                (job_dir / "training_input.png").write_bytes(norm_bytes)
            else:
                (job_dir / "training_input.png").write_bytes(raw_bytes)

        # 3. Save auto-generated YOLOv11n-pose pseudo-labels for future training
        yolo_txt, yolo_count = _build_yolo_pose_labels(recognition)
        (job_dir / "yolo_pose_labels.txt").write_text(yolo_txt, encoding="utf-8")

        # 4. Save gated downloadable schematic artifacts on disk (NOT sent to browser until paid!)
        (job_dir / "schematic.asc").write_text(asc_text, encoding="utf-8")
        (job_dir / "schematic.cir").write_text(cir_text, encoding="utf-8")
        (job_dir / "vector.svg").write_text(vector_svg, encoding="utf-8")
        (job_dir / "schematic.json").write_text(json.dumps(sch_dict, indent=2), encoding="utf-8")

        # 4b. Persist any auto-generated LTspice custom multi-pin IC `.asy` symbol files
        resolved_asy: Dict[str, str] = dict(asy_files) if asy_files else {}
        if not resolved_asy and hasattr(sch, "components"):
            from .ltspice_asc import export_ltspice_asy_files

            resolved_asy = export_ltspice_asy_files(sch)
        saved_asy_names: List[str] = []
        if resolved_asy:
            sym_dir = job_dir / "symbols"
            sym_dir.mkdir(parents=True, exist_ok=True)
            for fname, asy_content in sorted(resolved_asy.items()):
                safe_fname = Path(fname).name
                if safe_fname.endswith(".asy"):
                    (sym_dir / safe_fname).write_text(asy_content, encoding="utf-8")
                    saved_asy_names.append(safe_fname)

        # 5. Save lightweight view metadata (zero base64 blobs) + preview cache for backwards compat
        view_meta_payload = {
            "meta": meta,
            "erc": erc_dict,
            "ocr_tokens": ocr_tokens,
            "vector_summary": vector_summary,
            "crop_box": list(crop_box) if crop_box else None,
        }
        (job_dir / "job_view.json").write_text(json.dumps(view_meta_payload), encoding="utf-8")

        preview_payload = {
            "schematic": sch_dict,
            "meta": meta,
            "erc": erc_dict,
            "ocr_tokens": ocr_tokens,
            "previews": previews,
            "vector_summary": vector_summary,
            "gif_b64": underlay_b64,
            "crop_box": list(crop_box) if crop_box else None,
        }
        (job_dir / "preview_cache.json").write_text(json.dumps(preview_payload), encoding="utf-8")

        # 6. Save structured training metadata manifest
        manifest = {
            "job_id": job_id,
            "created_at": created_at,
            "filename": filename,
            "sha256": sha256,
            "store_for_training": bool(store_for_training),
            "orig_width": int(meta.get("orig_width") or 0),
            "orig_height": int(meta.get("orig_height") or 0),
            "page_rotation_deg": int(meta.get("page_rotation_deg") or 0),
            "cropped": bool(meta.get("cropped")),
            "crop_box": list(crop_box) if crop_box else None,
            "components_count": len(sch_dict.get("components", [])),
            "nets_count": int(erc_dict.get("node_count") or 0),
            "junctions_count": int(meta.get("vision_junctions") or meta.get("junctions_detected") or 0),
            "crossings_count": int(meta.get("vision_crossings") or 0),
            "yolo_label_count": yolo_count,
            "vision_model_active": bool(meta.get("vision_model_active")),
            "vision_model_name": meta.get("vision_model_name"),
            "files": {
                "original": orig_path.name,
                "training_input": "training_input.png",
                "yolo_pose_labels": "yolo_pose_labels.txt",
                "schematic_json": "schematic.json",
                "ltspice_asc": "schematic.asc",
                "ltspice_asy": saved_asy_names,
                "spice_cir": "schematic.cir",
                "vector_svg": "vector.svg",
            },
        }
        (job_dir / "metadata.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        is_free = self.payment_mode == "free"
        init_paid = 1 if is_free else 0
        init_paid_at = created_at if is_free else None
        init_provider = "free" if is_free else None
        init_price = 0 if is_free else PRICE_CENTS
        init_token = secrets.token_urlsafe(24) if is_free else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, created_at, filename, title, sha256, file_size_bytes,
                    orig_width, orig_height, cropped, store_for_training, training_dir,
                    yolo_label_count, components_count, nets_count, junctions_count,
                    crossings_count, erc_valid, vision_model_active, vision_model_name,
                    price_cents, paid, paid_at, payment_provider, download_token
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    created_at,
                    filename,
                    sch_dict.get("title") or _safe_stem(filename),
                    sha256,
                    len(raw_bytes),
                    int(meta.get("orig_width") or 0),
                    int(meta.get("orig_height") or 0),
                    1 if meta.get("cropped") else 0,
                    1 if store_for_training else 0,
                    str(job_dir),
                    yolo_count,
                    len(sch_dict.get("components", [])),
                    int(erc_dict.get("node_count") or 0),
                    int(meta.get("vision_junctions") or meta.get("junctions_detected") or 0),
                    int(meta.get("vision_crossings") or 0),
                    1 if erc_dict.get("valid") else 0,
                    1 if meta.get("vision_model_active") else 0,
                    meta.get("vision_model_name"),
                    init_price,
                    init_paid,
                    init_paid_at,
                    init_provider,
                    init_token,
                ),
            )

        return self.build_job_response(
            job_id,
            preview_payload=preview_payload,
            include_download_token=is_free,
            include_inline_previews=True,
        )

    def get_job_row(self, job_id: str) -> Optional[sqlite3.Row]:
        """Fetch a single job metadata row from SQLite by job_id.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str) unique hex job identifier.
        Outputs: sqlite3.Row for the matching job, or None if not found.
        """
        with self._connect() as conn:
            return conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()

    def build_job_response(
        self,
        job_id: str,
        *,
        preview_payload: Optional[Dict[str, Any]] = None,
        include_download_token: bool = False,
        include_inline_previews: Optional[bool] = None,
        include_training_archive: bool = False,
    ) -> Dict[str, Any]:
        """Assemble the storefront API payload for a stored conversion job and its payment status.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str); optional in-memory preview_payload dict; include_download_token (bool)
            gating token/URL exposure when paid; include_inline_previews (Optional[bool]);
            include_training_archive (bool, default False so internal archive paths stay hidden on public storefront).
        Outputs: Response dict with payment metadata, download_options, schematic/ERC/meta/OCR data,
            and full-res preview URLs; raises KeyError if missing.
        """
        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")

        if include_inline_previews is None:
            include_inline_previews = preview_payload is not None

        job_dir = Path(row["training_dir"])
        if preview_payload is None:
            view_file = job_dir / "job_view.json"
            sch_file = job_dir / "schematic.json"
            if (not include_inline_previews) and view_file.exists() and sch_file.exists():
                preview_payload = json.loads(view_file.read_text(encoding="utf-8"))
                preview_payload["schematic"] = json.loads(sch_file.read_text(encoding="utf-8"))
            else:
                cache_file = job_dir / "preview_cache.json"
                if cache_file.exists():
                    preview_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                else:
                    preview_payload = {}

        is_free = self.payment_mode == "free"
        paid = bool(row["paid"]) or is_free
        token = row["download_token"] if (paid and (include_download_token or is_free)) else None

        download_formats = [
            {
                "format": "asc",
                "label": "LTspice Schematic (.asc)",
                "ext": ".asc",
                "description": "Authentic LTspice IV/XVII/24 Version 4 grid schematic with vintage .model cards",
            },
            {
                "format": "cir",
                "label": "SPICE Netlist (.cir)",
                "ext": ".cir",
                "description": "Standard runnable SPICE netlist for LTspice, ngspice, and KiCad",
            },
            {
                "format": "json",
                "label": "Schematic JSON (.json)",
                "ext": ".json",
                "description": "Structured components, pin-to-net topology, bboxes, and metadata",
            },
            {
                "format": "svg",
                "label": "Vector Drawing (.svg)",
                "ext": ".svg",
                "description": "Clean scalable SVG vector primitives extracted from the diagram",
            },
            {
                "format": "zip",
                "label": "Complete Bundle (.zip)",
                "ext": ".zip",
                "description": "All 4 formats (.asc, .cir, .json, .svg) packaged in one archive",
            },
        ]
        for item in download_formats:
            item["unlocked"] = paid
            if paid:
                tok_q = f"?token={token}" if token else ""
                item["url"] = f"/api/jobs/{job_id}/download/{item['format']}{tok_q}"

        resp: Dict[str, Any] = {
            "job_id": job_id,
            "created_at": row["created_at"],
            "filename": row["filename"],
            "title": row["title"],
            "paid": paid,
            "paid_at": row["paid_at"],
            "payment_provider": "free" if is_free else row["payment_provider"],
            "payment_mode": self.payment_mode,
            "price_cents": 0 if is_free else int(row["price_cents"]),
            "price_display": "Free" if is_free else PRICE_DISPLAY,
            "download_token": token,
            "download_options": download_formats,
            "schematic": preview_payload.get("schematic"),
            "meta": preview_payload.get("meta"),
            "erc": preview_payload.get("erc"),
            "ocr_tokens": preview_payload.get("ocr_tokens", []),
            "previews": preview_payload.get("previews", {}) if include_inline_previews else {},
            "preview_urls": build_job_preview_urls(job_id),
            "vector_summary": preview_payload.get("vector_summary", {}),
            "gif_b64": preview_payload.get("gif_b64") if include_inline_previews else None,
        }
        if include_training_archive:
            resp["training_archive"] = {
                "stored": bool(row["store_for_training"]),
                "archive_id": job_id,
                "sha256_short": row["sha256"][:12],
                "yolo_label_count": int(row["yolo_label_count"]),
                "storage_path": f"data/training_store/{job_id}",
            }
        return resp

    def get_job_image_layer(self, job_id: str, layer: str) -> Tuple[bytes, str, int, int]:
        """Return full native-resolution image bytes for a diagnostic layer of a stored job.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str) stored job identifier; layer (str) full-res layer name.
        Outputs: Tuple (image_bytes, media_type, width, height); raises KeyError if job is absent.
        """
        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        return get_job_fullres_layer(Path(row["training_dir"]), str(row["filename"]), layer)

    def create_checkout(
        self,
        job_id: str,
        *,
        base_url: str,
        buyer_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create a $1.00 payment checkout order via live Stripe Checkout or local demo mode.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str); base_url (str) origin for Stripe success/cancel redirects;
            buyer_email (Optional[str]) prefilled customer email.
        Outputs: Checkout status dict with already_paid flag, mode, order_id, optional session_id
            and checkout_url, and price metadata; inserts a pending payment_orders row.
        """
        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")

        if row["paid"]:
            return {
                "already_paid": True,
                "mode": row["payment_provider"] or self.payment_mode,
                "job_id": job_id,
                "download_token": row["download_token"],
                "price_cents": int(row["price_cents"]),
                "price_display": PRICE_DISPLAY,
            }

        order_id = f"ord_{secrets.token_hex(8)}"
        created_at = _utc_now_iso()
        base_clean = base_url.rstrip("/")

        if self.stripe_secret_key:
            # Official Stripe Checkout Session API ($1.00 one-time payment)
            form_data = {
                "mode": "payment",
                "success_url": f"{base_clean}/?job_id={job_id}&session_id={{CHECKOUT_SESSION_ID}}",
                "cancel_url": f"{base_clean}/?job_id={job_id}&payment=cancelled",
                "line_items[0][price_data][currency]": PRICE_CURRENCY,
                "line_items[0][price_data][unit_amount]": str(int(row["price_cents"])),
                "line_items[0][price_data][product_data][name]": f"Schematic Download: {row['title']}",
                "line_items[0][price_data][product_data][description]": (
                    "Unlock LTspice (.asc), SPICE (.cir), JSON topology, Vector SVG, and ZIP bundle"
                ),
                "line_items[0][quantity]": "1",
                "metadata[job_id]": job_id,
                "metadata[order_id]": order_id,
            }
            if buyer_email:
                form_data["customer_email"] = buyer_email

            import httpx

            r = httpx.post(
                "https://api.stripe.com/v1/checkout/sessions",
                data=form_data,
                auth=(self.stripe_secret_key, ""),
                timeout=20.0,
            )
            if r.status_code >= 400:
                raise RuntimeError(f"Stripe Checkout creation failed ({r.status_code}): {r.text[:240]}")
            sess = r.json()
            sess_id = sess["id"]
            checkout_url = sess["url"]

            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO payment_orders (
                        order_id, job_id, created_at, provider, provider_session_id,
                        amount_cents, currency, status, buyer_email
                    ) VALUES (?, ?, ?, 'stripe', ?, ?, ?, 'pending', ?)
                    """,
                    (order_id, job_id, created_at, sess_id, int(row["price_cents"]), PRICE_CURRENCY, buyer_email),
                )

            return {
                "already_paid": False,
                "mode": "stripe",
                "order_id": order_id,
                "session_id": sess_id,
                "checkout_url": checkout_url,
                "price_cents": int(row["price_cents"]),
                "price_display": PRICE_DISPLAY,
            }

        # Built-in Local Test Checkout mode (zero external secrets needed)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO payment_orders (
                    order_id, job_id, created_at, provider, provider_session_id,
                    amount_cents, currency, status, buyer_email
                ) VALUES (?, ?, ?, 'demo', ?, ?, ?, 'pending', ?)
                """,
                (order_id, job_id, created_at, order_id, int(row["price_cents"]), PRICE_CURRENCY, buyer_email),
            )

        return {
            "already_paid": False,
            "mode": "demo",
            "order_id": order_id,
            "checkout_url": None,
            "price_cents": int(row["price_cents"]),
            "price_display": PRICE_DISPLAY,
        }

    def _mark_job_paid(
        self,
        job_id: str,
        *,
        provider: str,
        payment_ref: str,
        buyer_email: Optional[str] = None,
        order_id: Optional[str] = None,
    ) -> str:
        """Mark a job and optional order as paid in SQLite and issue a download token.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str), provider ('stripe' or 'demo'), payment_ref (str), optional
            buyer_email (str), and optional order_id (str) to update in payment_orders.
        Outputs: URL-safe download token string (idempotent if already paid); raises KeyError if missing.
        """
        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")
        if row["paid"] and row["download_token"]:
            return str(row["download_token"])

        token = secrets.token_urlsafe(32)
        paid_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET paid = 1, paid_at = ?, payment_provider = ?, payment_ref = ?,
                    buyer_email = COALESCE(?, buyer_email), download_token = ?
                WHERE job_id = ?
                """,
                (paid_at, provider, payment_ref, buyer_email, token, job_id),
            )
            if order_id:
                conn.execute(
                    """
                    UPDATE payment_orders
                    SET status = 'paid', buyer_email = COALESCE(?, buyer_email), completed_at = ?
                    WHERE order_id = ?
                    """,
                    (buyer_email, paid_at, order_id),
                )
        return token

    def confirm_demo_checkout(
        self,
        job_id: str,
        *,
        order_id: Optional[str] = None,
        buyer_email: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Confirm a local $1.00 test-mode order and unlock downloads when Stripe is unconfigured.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str); optional order_id (str) and buyer_email (str).
        Outputs: Unlocked job response dict with download_token; raises PermissionError in live Stripe
            mode or KeyError if job_id is unknown.
        """
        if self.stripe_secret_key:
            raise PermissionError("Demo payment confirmation is disabled when live STRIPE_SECRET_KEY is configured.")

        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")

        with self._connect() as conn:
            if order_id:
                ord_row = conn.execute(
                    "SELECT * FROM payment_orders WHERE order_id = ? AND job_id = ?",
                    (order_id, job_id),
                ).fetchone()
            else:
                ord_row = conn.execute(
                    "SELECT * FROM payment_orders WHERE job_id = ? ORDER BY created_at DESC LIMIT 1",
                    (job_id,),
                ).fetchone()

        if ord_row is None:
            # Create an implicit order so single-step confirmation is seamless
            created = self.create_checkout(job_id, base_url="", buyer_email=buyer_email)
            order_id = created.get("order_id")
        else:
            order_id = str(ord_row["order_id"])

        self._mark_job_paid(
            job_id,
            provider="demo",
            payment_ref=f"demo_100c_{order_id}",
            buyer_email=buyer_email,
            order_id=order_id,
        )
        return self.build_job_response(job_id, include_download_token=True)

    def verify_stripe_session(self, job_id: str, session_id: str) -> Dict[str, Any]:
        """Verify a returning Stripe Checkout session server-side and unlock the job if paid.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str) target job identifier; session_id (str) Stripe Checkout session ID.
        Outputs: Job response dict (including download_token when payment_status == 'paid');
            raises PermissionError or RuntimeError on config, mismatch, or API errors.
        """
        if not self.stripe_secret_key:
            raise PermissionError("STRIPE_SECRET_KEY is not configured.")

        import httpx

        r = httpx.get(
            f"https://api.stripe.com/v1/checkout/sessions/{session_id}",
            auth=(self.stripe_secret_key, ""),
            timeout=20.0,
        )
        if r.status_code >= 400:
            raise RuntimeError(f"Could not verify Stripe session ({r.status_code})")
        sess = r.json()
        meta_job = (sess.get("metadata") or {}).get("job_id")
        if meta_job and meta_job != job_id:
            raise PermissionError("Stripe session does not match this schematic job.")

        if sess.get("payment_status") == "paid":
            email = (sess.get("customer_details") or {}).get("email") or sess.get("customer_email")
            order_id = (sess.get("metadata") or {}).get("order_id")
            self._mark_job_paid(
                job_id,
                provider="stripe",
                payment_ref=str(sess.get("payment_intent") or session_id),
                buyer_email=email,
                order_id=order_id,
            )
            return self.build_job_response(job_id, include_download_token=True)

        return self.build_job_response(job_id, include_download_token=False)

    def handle_stripe_webhook(self, payload: bytes, sig_header: Optional[str]) -> Dict[str, Any]:
        """Verify Stripe-Signature HMAC-SHA256 header and fulfill checkout.session.completed events.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: payload (bytes) raw webhook HTTP body; sig_header (Optional[str]) Stripe-Signature header.
        Outputs: Acknowledgement dict with 'received': True and unlocked_job_id or event_type;
            raises PermissionError if signature or timestamp validation fails.
        """
        secret = self.stripe_webhook_secret
        if secret:
            if not sig_header:
                raise PermissionError("Missing Stripe-Signature header")
            parts: Dict[str, List[str]] = {}
            for item in sig_header.split(","):
                if "=" in item:
                    k, v = item.strip().split("=", 1)
                    parts.setdefault(k, []).append(v)
            timestamps = parts.get("t", [])
            sigs = parts.get("v1", [])
            if not timestamps or not sigs:
                raise PermissionError("Malformed Stripe-Signature header")
            ts = timestamps[0]
            if abs(time.time() - float(ts)) > 300:
                raise PermissionError("Stripe webhook timestamp outside tolerance")
            signed_payload = f"{ts}.".encode("utf-8") + payload
            expected = hmac.new(secret.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
            if not any(hmac.compare_digest(expected, s) for s in sigs):
                raise PermissionError("Invalid Stripe webhook signature")

        event = json.loads(payload.decode("utf-8"))
        etype = event.get("type", "")
        if etype == "checkout.session.completed":
            obj = (event.get("data") or {}).get("object") or {}
            job_id = (obj.get("metadata") or {}).get("job_id")
            order_id = (obj.get("metadata") or {}).get("order_id")
            if job_id and obj.get("payment_status") == "paid":
                email = (obj.get("customer_details") or {}).get("email") or obj.get("customer_email")
                self._mark_job_paid(
                    job_id,
                    provider="stripe",
                    payment_ref=str(obj.get("payment_intent") or obj.get("id") or "webhook"),
                    buyer_email=email,
                    order_id=order_id,
                )
                return {"received": True, "unlocked_job_id": job_id}
        return {"received": True, "event_type": etype}

    def get_paid_download(
        self,
        job_id: str,
        fmt: str,
        token: Optional[str],
        *,
        override_schematic: Optional[Any] = None,
    ) -> Tuple[bytes, str, str]:
        """Enforce payment verification (when billing is active) and return schematic download bytes.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: job_id (str), fmt (str) in {'asc', 'cir', 'json', 'svg', 'zip'},
            token (Optional[str]) matching the job's stored download_token, and optional
            `override_schematic` (`SchematicModel`) containing user edits to export directly.
        Outputs: Tuple (content_bytes, media_type, download_filename); raises KeyError (404),
            PermissionError (402 unpaid/bad token), or ValueError (400 unsupported format).
        """
        row = self.get_job_row(job_id)
        if row is None:
            raise KeyError(f"Job not found: {job_id}")

        if self.payment_mode != "free":
            stored_token = row["download_token"] or ""
            if (not row["paid"]) or (not token) or (not stored_token) or (not hmac.compare_digest(str(token), str(stored_token))):
                raise PermissionError("Payment of $1.00 is required before downloading this schematic.")

        job_dir = Path(row["training_dir"])
        stem = _safe_stem(
            (getattr(override_schematic, "title", None) if override_schematic is not None else None)
            or row["title"]
            or row["filename"]
        )
        fmt_low = fmt.lower().strip()

        if override_schematic is not None:
            from .ltspice_asc import export_ltspice_asc, export_ltspice_asy_files
            from .netlist import generate_spice_netlist

            sch_dict = (
                override_schematic.model_dump()
                if hasattr(override_schematic, "model_dump")
                else dict(override_schematic)
            )
            # Persist user-edited schematic alongside original extraction for R&D review
            try:
                (job_dir / "edited_schematic.json").write_text(
                    json.dumps(sch_dict, indent=2), encoding="utf-8"
                )
            except Exception:
                _log.warning("storage_payments: could not persist edited_schematic.json", exc_info=True)
            asc_bytes = export_ltspice_asc(override_schematic).encode("utf-8")
            cir_bytes = generate_spice_netlist(override_schematic).encode("utf-8")
            json_bytes = json.dumps(sch_dict, indent=2).encode("utf-8")
            asy_entries = [
                (Path(fname).name, content.encode("utf-8"))
                for fname, content in sorted(export_ltspice_asy_files(override_schematic).items())
            ]
            svg_path = job_dir / "vector.svg"
            svg_bytes = svg_path.read_bytes() if svg_path.exists() else b""
        else:
            asc_bytes = (job_dir / "schematic.asc").read_bytes()
            cir_bytes = (job_dir / "schematic.cir").read_bytes()
            json_bytes = (job_dir / "schematic.json").read_bytes()
            svg_bytes = (job_dir / "vector.svg").read_bytes()
            asy_entries = []
            sym_dir = job_dir / "symbols"
            if sym_dir.is_dir():
                for p_asy in sorted(sym_dir.glob("*.asy")):
                    asy_entries.append((p_asy.name, p_asy.read_bytes()))
            else:
                sch_json_path = job_dir / "schematic.json"
                if sch_json_path.exists():
                    try:
                        from .ltspice_asc import export_ltspice_asy_files
                        from .models import SchematicModel

                        sch_obj = SchematicModel.model_validate(json.loads(sch_json_path.read_text(encoding="utf-8")))
                        for fname, content in sorted(export_ltspice_asy_files(sch_obj).items()):
                            asy_entries.append((Path(fname).name, content.encode("utf-8")))
                    except Exception:
                        _log.warning("storage_payments.get_paid_download: optional step failed", exc_info=True)

        if fmt_low == "asc":
            return asc_bytes, "text/plain; charset=utf-8", f"{stem}.asc"
        if fmt_low == "cir":
            return cir_bytes, "text/plain; charset=utf-8", f"{stem}.cir"
        if fmt_low == "json":
            return json_bytes, "application/json; charset=utf-8", f"{stem}_schematic.json"
        if fmt_low == "svg":
            return svg_bytes, "image/svg+xml; charset=utf-8", f"{stem}.svg"
        if fmt_low == "zip":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr(f"{stem}.asc", asc_bytes)
                for asy_name, asy_bytes in asy_entries:
                    zf.writestr(asy_name, asy_bytes)
                zf.writestr(f"{stem}.cir", cir_bytes)
                zf.writestr(f"{stem}_schematic.json", json_bytes)
                if svg_bytes:
                    zf.writestr(f"{stem}.svg", svg_bytes)
                asy_readme = "".join(
                    f"  - {asy_name} (LTspice custom symbol — keep alongside {stem}.asc)\n"
                    for asy_name, _ in asy_entries
                )
                zf.writestr(
                    "README.txt",
                    (
                        f"RetroSchem Converted Schematic Bundle\n"
                        f"Title: {stem}\n"
                        f"Job ID: {job_id}\n"
                        f"Files included:\n"
                        f"  - {stem}.asc (LTspice IV/XVII/24 Version 4 schematic)\n"
                        f"{asy_readme}"
                        f"  - {stem}.cir (SPICE netlist)\n"
                        f"  - {stem}_schematic.json (Structured components & pin-net graph)\n"
                        f"  - {stem}.svg (Clean vector primitives)\n"
                    ),
                )
            return buf.getvalue(), "application/zip", f"{stem}_bundle.zip"

        raise ValueError(f"Unsupported download format: {fmt}")

    def list_training_archive(self, limit: int = 30) -> Dict[str, Any]:
        """Summarize archive totals and list recent uploaded conversion jobs from SQLite.

        Algorithm stage: Web API Layer / Storefront & Workbench (Training Archive & Payment Store).
        Inputs: limit (int) maximum number of recent job rows to return (clamped to 1..100).
        Outputs: Dict containing payment_mode, pricing, aggregate counters, and recent job items.
        """
        with self._connect() as conn:
            totals = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_uploads,
                    SUM(CASE WHEN store_for_training = 1 THEN 1 ELSE 0 END) AS training_samples,
                    SUM(CASE WHEN paid = 1 THEN 1 ELSE 0 END) AS paid_downloads,
                    COALESCE(SUM(yolo_label_count), 0) AS total_labeled_symbols
                FROM jobs
                """
            ).fetchone()
            rows = conn.execute(
                """
                SELECT job_id, created_at, filename, title, orig_width, orig_height,
                       store_for_training, yolo_label_count, components_count, nets_count,
                       junctions_count, crossings_count, erc_valid, paid, payment_provider
                FROM jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, min(100, int(limit))),),
            ).fetchall()

        return {
            "payment_mode": self.payment_mode,
            "price_cents": PRICE_CENTS,
            "price_display": PRICE_DISPLAY,
            "total_uploads": int(totals["total_uploads"] or 0),
            "training_samples": int(totals["training_samples"] or 0),
            "paid_downloads": int(totals["paid_downloads"] or 0),
            "total_labeled_symbols": int(totals["total_labeled_symbols"] or 0),
            "items": [
                {
                    "job_id": r["job_id"],
                    "created_at": r["created_at"],
                    "filename": r["filename"],
                    "title": r["title"],
                    "dimensions": f"{r['orig_width']}x{r['orig_height']}",
                    "stored_for_training": bool(r["store_for_training"]),
                    "yolo_label_count": int(r["yolo_label_count"]),
                    "components_count": int(r["components_count"]),
                    "nets_count": int(r["nets_count"]),
                    "junctions_count": int(r["junctions_count"]),
                    "crossings_count": int(r["crossings_count"]),
                    "erc_valid": bool(r["erc_valid"]),
                    "paid": bool(r["paid"]),
                    "payment_provider": r["payment_provider"],
                }
                for r in rows
            ],
        }
