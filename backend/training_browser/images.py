"""
Image loading, proportional JPEG thumbnails, overlay path resolution, and
lazy full-resolution 5-stage conversion layer computation with bounded LRU caches.

Design invariant:
- Strictly cold-start safe: imports ONLY Python stdlib plus header-only PNG/JPEG
  dimension parsers from `backend.common.image_headers` and `VALID_LAYERS` from
  `backend.fullres_previews`.
- All heavy CV/ML/API modules (`cv2`, `numpy`, `backend.api.service`,
  `backend.models`, full-res layer renderer) are imported lazily inside methods.

Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
"""

from __future__ import annotations

import base64
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
from urllib.parse import quote

from ..common.image_headers import (
    parse_jpeg_dimensions,
    parse_png_dimensions,
    read_image_dimensions_header,
)
from ..fullres_previews import VALID_LAYERS
from .errors import (
    InvalidLayerError,
    InvalidVariantError,
    OverlayNotFoundError,
    TrainingItemNotFoundError,
)

SUPPORTED_FULLRES_LAYERS: Tuple[str, ...] = VALID_LAYERS

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_WEIGHTS_DIR = _BACKEND_DIR / "vision_model" / "weights"

_MODEL_SIG_FILES: Tuple[str, ...] = (
    "registry.json",
    "yolov11n_pose_circuit.onnx",
    "yolov11n_text_circuit.onnx",
    "electronics_ocr.onnx",
    "electronics_ocr.json",
)

_VALID_VARIANTS: Tuple[str, ...] = ("raw", "pass1", "pass2")

_EXT_TO_MIME: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def _get_cv2():
    """Lazily import and return the OpenCV (`cv2`) module on first image processing call.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: None.
    Outputs: Imported `cv2` module object.
    """
    import cv2

    return cv2


def _get_np():
    """Lazily import and return the NumPy (`numpy`) module on first image processing call.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: None.
    Outputs: Imported `numpy` module object.
    """
    import numpy as np

    return np


def _compute_model_signature(weights_dir: Optional[Path] = None) -> str:
    """Compute a stat-only signature over active ONNX weights, registry, and env overrides.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: weights_dir (Optional[Path]) directory holding ONNX weight files; defaults to
        _DEFAULT_WEIGHTS_DIR, plus optional YOLO_TEXT_WEIGHTS / ELECTRONICS_OCR_WEIGHTS env vars.
    Outputs: Pipe-delimited mtime_ns/size signature string for automatic cache invalidation.
    """
    wdir = weights_dir if weights_dir is not None else _DEFAULT_WEIGHTS_DIR
    parts: list[str] = []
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


def _detect_mime(path: Path, raw_bytes: bytes) -> str:
    """Sniff image MIME type from magic header bytes with file-extension fallback.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: path (Path) image file path for extension fallback; raw_bytes (bytes) image bytes.
    Outputs: MIME media type string (e.g., 'image/png', 'image/jpeg', 'image/webp').
    """
    if raw_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if raw_bytes[:2] == b"\xff\xd8":
        return "image/jpeg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return _EXT_TO_MIME.get(path.suffix.lower(), "application/octet-stream")


def normalize_image_variant(variant: Optional[str]) -> str:
    """Validate and normalize a tile image variant query string to lowercase.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: variant (Optional[str]) requested variant ('raw', 'pass1', 'pass2', or None).
    Outputs: Normalized variant string in _VALID_VARIANTS; raises InvalidVariantError if unsupported.
    """
    var = (variant or "raw").strip().lower()
    if var not in _VALID_VARIANTS:
        raise InvalidVariantError(
            f"Invalid image variant {variant!r}; expected one of {_VALID_VARIANTS}"
        )
    return var


def resolve_variant_image_path(
    rec: Any,
    training_root: Path,
    *,
    variant: str = "raw",
) -> Tuple[str, Path]:
    """Resolve and containment-check a tile's raw or overlay image path within training_root.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: rec (_TileRecord-like) holding raw/pass1/pass2 paths; training_root (Path)
        resolved root directory; variant (str) image variant name.
    Outputs: Tuple (normalized_variant, resolved_path); raises InvalidVariantError,
        OverlayNotFoundError, or TrainingItemNotFoundError on missing or escaped paths.
    """
    var = normalize_image_variant(variant)
    if var == "raw":
        img_path = rec.raw_image_path
    elif var == "pass1":
        if rec.pass1_overlay_path is None:
            raise OverlayNotFoundError(f"No pass1 overlay available for {rec.item_id}")
        img_path = rec.pass1_overlay_path
    else:
        if rec.pass2_overlay_path is None:
            raise OverlayNotFoundError(f"No pass2 overlay available for {rec.item_id}")
        img_path = rec.pass2_overlay_path

    resolved = img_path.resolve()
    if not resolved.is_relative_to(training_root) or not resolved.is_file():
        raise TrainingItemNotFoundError(
            f"Image file missing or outside training root for {rec.item_id}"
        )
    return var, resolved


def build_fullres_layer_images(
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
    """Render all supported native-resolution diagnostic layer PNGs for a converted tile.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: raw_bytes (bytes), filename (str), content_type (str), schematic (dict), meta (dict),
        vector_svg (str), previews (dict[str, str]), and ocr_tokens (Sequence[dict]).
    Outputs: Dict mapping each layer name in SUPPORTED_FULLRES_LAYERS to
        (png_bytes, 'image/png', width, height).
    """
    from ..fullres_previews import render_fullres_layer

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
            from ..fullres_previews import _encode_bgr_png, decode_native_bgr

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


def _compute_tile_layers_entry(
    rec: Any,
    resolved: Path,
    t0: float,
) -> Tuple[Dict[str, Any], float]:
    """Run the lazy 5-stage conversion pipeline on a training tile and build its cache entry.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: rec (_TileRecord-like) tile metadata; resolved (Path) verified raw image path;
        t0 (float) perf_counter start timestamp for elapsed compute timing.
    Outputs: Tuple (cache_entry, compute_ms) containing the storefront-compatible payload dict
        and rendered native-resolution layer_images map.
    """
    raw_bytes = resolved.read_bytes()
    orig_mime = _detect_mime(resolved, raw_bytes)

    # Strictly lazy imports — NEVER loaded at module import or FastAPI cold startup
    from ..api.convert import convert_image
    from ..models import CVOptions

    opts = CVOptions(
        use_vision_model=True,
        enable_ocr=True,
        auto_deskew=True,
    )
    bundle = convert_image(
        raw_bytes,
        filename=resolved.name,
        options=opts,
        include_exports=False,
    )

    sch = bundle.schematic
    sch_dict = sch.model_dump() if hasattr(sch, "model_dump") else dict(sch)
    erc = bundle.erc
    erc_dict = erc.model_dump() if hasattr(erc, "model_dump") else dict(erc)

    meta = bundle.meta
    previews = bundle.previews
    ocr_tokens = bundle.ocr_tokens
    vector_summary = bundle.vector_summary
    vector_svg = bundle.vector_svg

    layer_images = build_fullres_layer_images(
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
    return entry, compute_ms


def _encode_jpeg_thumbnail(
    raw_bytes: bytes,
    max_dim: int,
    item_id: str,
) -> Tuple[bytes, int, int]:
    """Decode raw image bytes and encode a proportionally resized quality-85 JPEG thumbnail.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    Inputs: raw_bytes (bytes) source image bytes; max_dim (int) maximum output pixel dimension;
        item_id (str) tile identifier for error messages.
    Outputs: Tuple (jpeg_bytes, width, height); raises RuntimeError if decoding or encoding fails.
    """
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
    return buf.tobytes(), tw, th


class TileImageCache:
    """Thread-safe bounded LRU caches for tile thumbnails and full-res 5-stage CV layers.

    Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
    """

    def __init__(
        self,
        *,
        max_thumb_cache: int = 256,
        max_layer_cache: int = 16,
        weights_dir: Optional[Path] = None,
    ) -> None:
        """Initialize empty bounded thumbnail and layer LRU caches with synchronization locks.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: max_thumb_cache (int, min 16), max_layer_cache (int, min 1), and optional
            weights_dir (Path) for ONNX weight signature tracking.
        Outputs: None (initializes in-memory OrderedDict caches and threading locks).
        """
        self.max_thumb_cache = max(16, int(max_thumb_cache))
        self.max_layer_cache = max(1, int(max_layer_cache))
        self.weights_dir = Path(weights_dir) if weights_dir is not None else _DEFAULT_WEIGHTS_DIR

        self.thumb_lock = threading.Lock()
        self.thumb_cache: "OrderedDict[Tuple[str, str, int], Tuple[bytes, int, int]]" = OrderedDict()

        self.layer_cache_lock = threading.Lock()
        self.layer_cache: "OrderedDict[Tuple[str, int, str], Dict[str, Any]]" = OrderedDict()
        self.layer_item_locks_guard = threading.Lock()
        self.layer_item_locks: Dict[str, threading.Lock] = {}

    def clear(self) -> None:
        """Evict all cached thumbnails, computed layer entries, and per-item locks.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: None.
        Outputs: None (clears thumb_cache, layer_cache, and layer_item_locks under lock).
        """
        with self.thumb_lock:
            self.thumb_cache.clear()
        with self.layer_cache_lock:
            self.layer_cache.clear()
        with self.layer_item_locks_guard:
            self.layer_item_locks.clear()

    def get_item_layer_lock(self, item_id: str) -> threading.Lock:
        """Return or create the per-item lock serializing concurrent CV runs for a tile.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: item_id (str) canonical `<dataset>:<tile_id>` identifier.
        Outputs: threading.Lock instance dedicated to item_id.
        """
        with self.layer_item_locks_guard:
            lock = self.layer_item_locks.get(item_id)
            if lock is None:
                lock = threading.Lock()
                self.layer_item_locks[item_id] = lock
            return lock

    def _lookup_layer_cache(
        self,
        cache_key: Tuple[str, int, str],
        t0: float,
    ) -> Optional[Tuple[Dict[str, Any], float]]:
        """Look up a layer cache entry under lock, promoting it to MRU on hit.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: cache_key (tuple[str, int, str]) of (item_id, mtime_ns, model_sig);
            t0 (float) perf_counter start timestamp.
        Outputs: Tuple (cached_entry, elapsed_ms) on hit, or None on cache miss.
        """
        with self.layer_cache_lock:
            cached_entry = self.layer_cache.get(cache_key)
            if cached_entry is not None:
                self.layer_cache.move_to_end(cache_key)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return cached_entry, elapsed_ms
        return None

    def get_or_compute_layer_entry(
        self,
        item_id: str,
        resolve_fn: Callable[[str], Tuple[Any, Path]],
        *,
        refresh: bool = False,
    ) -> Tuple[Any, Dict[str, Any], bool, float]:
        """Fetch or lazily compute a tile's 5-stage conversion layer cache entry under per-item lock.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: item_id (str); resolve_fn returning (record, resolved_image_path);
            refresh (bool) forcing recomputation when True.
        Outputs: Tuple (record, cache_entry, was_cached, elapsed_ms); updates bounded LRU cache
            keyed by (item_id, image_mtime_ns, model_sig).
        """
        t0 = time.perf_counter()
        rec, resolved = resolve_fn(item_id)
        try:
            image_mtime_ns = int(resolved.stat().st_mtime_ns)
        except OSError as exc:
            raise TrainingItemNotFoundError(f"Image file missing for {item_id}") from exc

        model_sig = _compute_model_signature(self.weights_dir)
        cache_key = (item_id, image_mtime_ns, model_sig)

        if not refresh:
            hit = self._lookup_layer_cache(cache_key, t0)
            if hit is not None:
                return rec, hit[0], True, hit[1]

        item_lock = self.get_item_layer_lock(item_id)
        with item_lock:
            try:
                image_mtime_ns = int(resolved.stat().st_mtime_ns)
            except OSError as exc:
                raise TrainingItemNotFoundError(f"Image file missing for {item_id}") from exc
            model_sig = _compute_model_signature(self.weights_dir)
            cache_key = (item_id, image_mtime_ns, model_sig)

            if not refresh:
                hit = self._lookup_layer_cache(cache_key, t0)
                if hit is not None:
                    return rec, hit[0], True, hit[1]

            entry, compute_ms = _compute_tile_layers_entry(rec, resolved, t0)

            with self.layer_cache_lock:
                stale_keys = [k for k in self.layer_cache if k[0] == item_id and k != cache_key]
                for sk in stale_keys:
                    self.layer_cache.pop(sk, None)
                self.layer_cache[cache_key] = entry
                self.layer_cache.move_to_end(cache_key)
                while len(self.layer_cache) > self.max_layer_cache:
                    self.layer_cache.popitem(last=False)

            return rec, entry, False, compute_ms

    def get_item_layer_image(
        self,
        item_id: str,
        layer_name: str,
        resolve_fn: Callable[[str], Tuple[Any, Path]],
    ) -> Tuple[bytes, str, int, int]:
        """Return native-resolution PNG bytes for a named conversion visualization layer.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: item_id (str); layer_name (str) in SUPPORTED_FULLRES_LAYERS; resolve_fn
            resolving item_id to (record, image_path).
        Outputs: Tuple (png_bytes, 'image/png', width, height); raises InvalidLayerError if unsupported.
        """
        layer_clean = (layer_name or "").strip().lower()
        if layer_clean not in SUPPORTED_FULLRES_LAYERS:
            raise InvalidLayerError(
                f"Unsupported visualization layer {layer_name!r}; expected one of {SUPPORTED_FULLRES_LAYERS}"
            )

        _, entry, _, _ = self.get_or_compute_layer_entry(item_id, resolve_fn, refresh=False)
        layer_images = entry.get("layer_images") or {}
        if layer_clean not in layer_images:
            raise InvalidLayerError(f"Visualization layer unavailable: {layer_clean!r}")
        return layer_images[layer_clean]

    def get_item_image(
        self,
        item_id: str,
        rec: Any,
        resolved: Path,
        *,
        variant: str = "raw",
        thumb: int = 0,
    ) -> Tuple[bytes, str, int, int]:
        """Return pass-through raw image bytes or a cached resized JPEG thumbnail for a tile.

        Algorithm stage: Training Data Browser (Image Loading & Layer Cache).
        Inputs: item_id (str), rec (_TileRecord-like), resolved (Path) verified image path,
            variant (str) image variant name, and thumb (int) max dimension (0 = original bytes).
        Outputs: Tuple (image_bytes, media_type, width, height); populates bounded LRU thumb_cache
            when thumb > 0 (clamped to 64..1200).
        """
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
        cache_key = (item_id, variant, max_dim)
        with self.thumb_lock:
            cached = self.thumb_cache.get(cache_key)
            if cached is not None:
                self.thumb_cache.move_to_end(cache_key)
                jpeg_bytes, cw, ch = cached
                return jpeg_bytes, "image/jpeg", cw, ch

        raw_bytes = resolved.read_bytes()
        jpeg_bytes, tw, th = _encode_jpeg_thumbnail(raw_bytes, max_dim, item_id)

        with self.thumb_lock:
            self.thumb_cache[cache_key] = (jpeg_bytes, tw, th)
            self.thumb_cache.move_to_end(cache_key)
            while len(self.thumb_cache) > self.max_thumb_cache:
                self.thumb_cache.popitem(last=False)

        return jpeg_bytes, "image/jpeg", tw, th


__all__ = [
    "SUPPORTED_FULLRES_LAYERS",
    "TileImageCache",
    "_DEFAULT_WEIGHTS_DIR",
    "_VALID_VARIANTS",
    "_compute_model_signature",
    "_detect_mime",
    "_get_cv2",
    "_get_np",
    "build_fullres_layer_images",
    "normalize_image_variant",
    "read_image_dimensions_header",
    "resolve_variant_image_path",
]
