"""
Full-Native-Resolution Preview & Diagnostic Layer Engine for RetroSchem.

Serves 100% native-resolution schematic images and diagnostic inspection layers
(`original`, `preprocessed`, `vectors`, `wires`, `detections`, `layer_background`,
`layer_text`, `layer_components`, `layer_lines`) with ZERO 2400px
downscaling across Storefront (`/api/jobs/{job_id}/image/{layer}`) and Workbench
(`/api/assets/{asset_id}/{layer}`) views.

Key design properties:
- `original` serves bit-exact native bytes directly (zero re-encoding for uncropped
  PNG/JPEG/WebP, exact native lossless PNG crop for cropped ROIs or multi-frame GIFs).
- For small/medium schematics where `cv_pipeline` already generated previews at
  >= 1.0x native resolution, those exact crisp PNG bytes are served directly.
- For large schematics (e.g. 9527x6806 Pioneer SX-550) where base64 JSON thumbnails
  are capped at 2400px, every diagnostic layer is lazily rendered on-demand at exact
  1:1 native resolution (9527x6806), encoded as compact lossless PNG (indexed palette
  PNG for `preprocessed`/`vectors`/`wires`, full-color PNG for `detections`), and
  cached on disk (for persistent jobs) or in a bounded temporary LRU cache (for
  Workbench `/api/extract` sessions).
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import secrets
import shutil
import struct
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
import logging

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np


def _get_cv2():
    import cv2

    return cv2


def _get_np():
    import numpy as np

    return np


def _get_pil_image():
    from PIL import Image

    # Support ultra-high-resolution vintage service-manual scans (e.g. 10200x13200 = 134.6 MP)
    # without triggering Pillow DecompressionBombWarning.
    if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS < 300_000_000:
        Image.MAX_IMAGE_PIXELS = 300_000_000
    return Image

VALID_LAYERS: Tuple[str, ...] = (
    "original",
    "preprocessed",
    "vectors",
    "wires",
    "detections",
    "layer_background",
    "layer_text",
    "layer_text_removed",
    "layer_components",
    "layer_lines",
)

_EXT_TO_MIME: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}

_FORMAT_TO_MIME: Dict[str, str] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "GIF": "image/gif",
    "BMP": "image/bmp",
}

_SVG_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_SVG_TAG_RE = re.compile(r"<(line|rect|circle|polyline|polygon)\s+([^>]+)/?>")
_SVG_ATTR_RE = re.compile(r'([a-zA-Z0-9_-]+)="([^"]*)"')


def build_job_preview_urls(job_id: str) -> Dict[str, str]:
    """Return canonical full-resolution HTTP image URLs for all 9 Storefront job layers."""
    return {layer: f"/api/jobs/{job_id}/image/{layer}" for layer in VALID_LAYERS}


def build_asset_preview_urls(asset_id: str) -> Dict[str, str]:
    """Return canonical full-resolution HTTP image URLs for all 9 Workbench asset layers."""
    return {layer: f"/api/assets/{asset_id}/{layer}" for layer in VALID_LAYERS}


def parse_png_dimensions(png_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Fast O(1) IHDR PNG header dimension reader without decoding pixel buffers."""
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    if png_bytes[12:16] != b"IHDR":
        return None
    w, h = struct.unpack(">II", png_bytes[16:24])
    return int(w), int(h)


def parse_jpeg_dimensions(jpeg_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Fast pure-Python JPEG SOF marker dimension reader without importing PIL or decoding pixels."""
    n = len(jpeg_bytes)
    if n < 4 or jpeg_bytes[:2] != b"\xff\xd8":
        return None
    i = 2
    while i + 3 < n:
        if jpeg_bytes[i] != 0xFF:
            i += 1
            continue
        while i < n and jpeg_bytes[i] == 0xFF:
            i += 1
        if i >= n:
            break
        marker = jpeg_bytes[i]
        i += 1
        if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7) or marker == 0x01:
            continue
        if marker == 0xDA:  # Start of Scan — no SOF beyond this
            break
        if i + 2 > n:
            break
        seg_len = struct.unpack(">H", jpeg_bytes[i : i + 2])[0]
        if seg_len < 2 or i + seg_len > n:
            break
        # SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 7 <= n:
                h, w = struct.unpack(">HH", jpeg_bytes[i + 3 : i + 7])
                return int(w), int(h)
            break
        i += seg_len
    return None


def decode_data_url_bytes(data_url: Optional[str]) -> Optional[bytes]:
    if not data_url or "," not in data_url:
        return None
    try:
        return base64.b64decode(data_url.split(",", 1)[1])
    except Exception:
        return None


def _normalize_crop_box(
    crop_box: Optional[Sequence[Any]],
) -> Optional[Tuple[float, float, float, float]]:
    if not crop_box or len(crop_box) != 4:
        return None
    try:
        cx, cy, cw, ch = (float(crop_box[0]), float(crop_box[1]), float(crop_box[2]), float(crop_box[3]))
    except (TypeError, ValueError):
        return None
    if cw <= 0.02 or ch <= 0.02:
        return None
    return (cx, cy, cw, ch)


def _apply_crop_bgr(
    bgr: np.ndarray,
    crop_box: Optional[Tuple[float, float, float, float]],
) -> np.ndarray:
    if crop_box is None:
        return bgr
    cx, cy, cw, ch = crop_box
    ih, iw = bgr.shape[:2]
    cx0 = max(0, min(iw - 2, int(round(cx * iw))))
    cy0 = max(0, min(ih - 2, int(round(cy * ih))))
    cx1 = max(cx0 + 2, min(iw, int(round((cx + cw) * iw))))
    cy1 = max(cy0 + 2, min(ih, int(round((cy + ch) * ih))))
    return bgr[cy0:cy1, cx0:cx1].copy()


def _apply_page_rotation_bgr(bgr: np.ndarray, page_rotation_deg: int) -> np.ndarray:
    """Apply CCW 90°/180°/270° page orientation correction matching cv_pipeline."""
    d = int(page_rotation_deg or 0) % 360
    if d == 0:
        return bgr
    cv2 = _get_cv2()
    if d == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if d == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    return bgr


def decode_native_bgr(
    raw_bytes: bytes,
    crop_box: Optional[Tuple[float, float, float, float]] = None,
    page_rotation_deg: int = 0,
) -> np.ndarray:
    """
    Decode raw uploaded bytes at 100% native resolution into an OpenCV BGR array
    (flattening any alpha transparency onto white), applying optional normalized ROI crop.
    """
    cv2 = _get_cv2()
    np = _get_np()
    # Fast OpenCV path for standard non-GIF rasters (avoids PIL overhead on 65MP scans)
    is_gif = raw_bytes[:6] in (b"GIF87a", b"GIF89a")
    bgr: Optional[np.ndarray] = None
    if not is_gif:
        arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            if arr.ndim == 2:
                bgr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.ndim == 3 and arr.shape[2] == 3:
                bgr = arr
            elif arr.ndim == 3 and arr.shape[2] == 4:
                alpha = arr[:, :, 3]
                if int(alpha.min()) == 255:
                    bgr = np.ascontiguousarray(arr[:, :, :3])
                else:
                    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
                    fg = arr[:, :, :3].astype(np.float32)
                    comp = fg * a + 255.0 * (1.0 - a)
                    bgr = np.clip(comp, 0, 255).astype(np.uint8)

    if bgr is None:
        Image = _get_pil_image()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            n_frames = getattr(im, "n_frames", 1)
            best_rgb = None
            for idx in range(min(n_frames, 5)):
                im.seek(idx)
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                comp = Image.alpha_composite(bg, rgba).convert("RGB")
                rgb_arr = np.array(comp)
                if best_rgb is None or float(np.std(rgb_arr)) > float(np.std(best_rgb)):
                    best_rgb = rgb_arr
                    if float(np.std(rgb_arr)) > 15.0:
                        break
            assert best_rgb is not None
            bgr = cv2.cvtColor(best_rgb, cv2.COLOR_RGB2BGR)

    bgr = _apply_crop_bgr(bgr, crop_box)
    return _apply_page_rotation_bgr(bgr, page_rotation_deg)


def _native_gray_from_bgr(bgr: np.ndarray) -> np.ndarray:
    cv2 = _get_cv2()
    np = _get_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray[::4, ::4])) < 115.0:
        gray = 255 - gray
    return gray


def _encode_bgr_jpeg(bgr: np.ndarray, quality: int = 94) -> bytes:
    cv2 = _get_cv2()
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode full-resolution JPEG image")
    return buf.tobytes()


def _parse_image_dimensions(img_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Read image (width, height) from PNG IHDR, JPEG SOF, or PIL header without pixel decoding."""
    pdims = parse_png_dimensions(img_bytes)
    if pdims is not None:
        return pdims
    jdims = parse_jpeg_dimensions(img_bytes)
    if jdims is not None:
        return jdims
    try:
        Image = _get_pil_image()
        with Image.open(io.BytesIO(img_bytes)) as im:
            w, h = im.size
            return int(w), int(h)
    except Exception:
        return None


def _encode_bgr_png(bgr: np.ndarray, compress_level: int = 1) -> bytes:
    cv2 = _get_cv2()
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, compress_level])
    if not ok:
        raise RuntimeError("Failed to encode full-resolution PNG image")
    return buf.tobytes()


def _encode_palette_png(index_map: np.ndarray, rgb_palette: Sequence[Tuple[int, int, int]]) -> bytes:
    """
    Encode a single-channel uint8 palette index image into an ultra-fast, compact
    lossless indexed PNG via PIL (encodes 9527x6806 in ~60-80ms at ~1-3 MB!).
    """
    Image = _get_pil_image()
    flat: List[int] = []
    for r, g, b in rgb_palette:
        flat.extend((int(r), int(g), int(b)))
    if len(flat) < 768:
        flat.extend([0] * (768 - len(flat)))
    im = Image.fromarray(index_map, mode="P")
    im.putpalette(flat[:768])
    bio = io.BytesIO()
    im.save(bio, format="PNG", compress_level=1)
    return bio.getvalue()


def _inspect_raw_passthrough(
    raw_bytes: bytes,
    filename: str,
    content_type: Optional[str],
) -> Optional[Tuple[bytes, str, int, int]]:
    """
    If `raw_bytes` is already a browser-safe single-frame image (PNG/JPEG/WebP or
    opaque single-frame GIF), return `(raw_bytes, media_type, width, height)` with
    ZERO pixel decoding or re-encoding overhead.
    """
    png_dims = parse_png_dimensions(raw_bytes)
    if png_dims is not None:
        return raw_bytes, "image/png", png_dims[0], png_dims[1]

    jpeg_dims = parse_jpeg_dimensions(raw_bytes)
    if jpeg_dims is not None:
        return raw_bytes, "image/jpeg", jpeg_dims[0], jpeg_dims[1]

    try:
        Image = _get_pil_image()
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            w, h = im.size
            if fmt in ("PNG", "JPEG", "WEBP"):
                return raw_bytes, _FORMAT_TO_MIME[fmt], int(w), int(h)
            if fmt == "GIF" and getattr(im, "n_frames", 1) == 1 and "transparency" not in im.info:
                return raw_bytes, "image/gif", int(w), int(h)
    except Exception:
        _log.warning("fullres_previews._inspect_raw_passthrough: optional step failed", exc_info=True)

    ext = Path(filename or "").suffix.lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp") and content_type:
        # Fallback if PIL failed to identify header
        return None
    return None


@dataclass
class _ParsedSvgPrimitives:
    wire_lines: List[Tuple[float, float, float, float]] = field(default_factory=list)
    symbol_lines: List[Tuple[float, float, float, float]] = field(default_factory=list)
    rects: List[Tuple[float, float, float, float, str]] = field(default_factory=list)
    junctions: List[Tuple[float, float]] = field(default_factory=list)
    circles: List[Tuple[float, float, float, bool]] = field(default_factory=list)
    polylines: List[List[Tuple[float, float]]] = field(default_factory=list)
    polygons: List[List[Tuple[float, float]]] = field(default_factory=list)


def _parse_svg_points(pts_str: str, sx: float, sy: float) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for pair in pts_str.strip().split():
        if "," not in pair:
            continue
        xs, ys = pair.split(",", 1)
        try:
            out.append((float(xs) * sx, float(ys) * sy))
        except ValueError:
            continue
    return out


def _parse_vector_svg(vector_svg: str, target_w: int, target_h: int) -> _ParsedSvgPrimitives:
    """Parse RetroSchem vector_svg primitives scaled cleanly to `(target_w, target_h)`."""
    prims = _ParsedSvgPrimitives()
    if not vector_svg:
        return prims

    sx = 1.0
    sy = 1.0
    vb_m = _SVG_VIEWBOX_RE.search(vector_svg)
    if vb_m:
        parts = vb_m.group(1).replace(",", " ").split()
        if len(parts) == 4:
            try:
                vw = float(parts[2])
                vh = float(parts[3])
                if vw > 1.0 and vh > 1.0 and target_w > 0 and target_h > 0:
                    sx = float(target_w) / vw
                    sy = float(target_h) / vh
            except ValueError:
                pass

    for m in _SVG_TAG_RE.finditer(vector_svg):
        tag = m.group(1)
        attrs = dict(_SVG_ATTR_RE.findall(m.group(2)))
        try:
            if tag == "line":
                x1 = float(attrs["x1"]) * sx
                y1 = float(attrs["y1"]) * sy
                x2 = float(attrs["x2"]) * sx
                y2 = float(attrs["y2"]) * sy
                stroke = attrs.get("stroke", "").lower()
                if stroke == "#fbbf24":
                    prims.symbol_lines.append((x1, y1, x2, y2))
                else:
                    prims.wire_lines.append((x1, y1, x2, y2))
            elif tag == "rect":
                x = float(attrs["x"]) * sx
                y = float(attrs["y"]) * sy
                w = float(attrs["width"]) * sx
                h = float(attrs["height"]) * sy
                prims.rects.append((x, y, w, h, attrs.get("stroke", "#fbbf24").lower()))
            elif tag == "circle":
                cx = float(attrs["cx"]) * sx
                cy = float(attrs["cy"]) * sy
                r = float(attrs.get("r", "4")) * 0.5 * (sx + sy)
                fill = attrs.get("fill", "none").lower()
                if fill == "#22c55e":
                    prims.junctions.append((cx, cy))
                else:
                    prims.circles.append((cx, cy, r, fill not in ("none", "")))
            elif tag == "polyline":
                pts = _parse_svg_points(attrs.get("points", ""), sx, sy)
                if len(pts) >= 2:
                    prims.polylines.append(pts)
            elif tag == "polygon":
                pts = _parse_svg_points(attrs.get("points", ""), sx, sy)
                if len(pts) >= 3:
                    prims.polygons.append(pts)
        except (KeyError, ValueError):
            continue

    return prims


def _derive_insulated_crossings(
    wire_lines: Sequence[Tuple[float, float, float, float]],
    junctions: Sequence[Tuple[float, float]],
    comp_bboxes: Sequence[Tuple[int, int, int, int]],
) -> List[Tuple[int, int]]:
    """
    Fast vectorized derivation of orthogonal insulated wire crossings from native-scale
    traced wire segments: interior H×V intersections away from junction dots & component bodies.
    """
    h_segs: List[Tuple[float, float, float]] = []  # (x0, x1, y)
    v_segs: List[Tuple[float, float, float]] = []  # (x, y0, y1)
    for x1, y1, x2, y2 in wire_lines:
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dy <= 2.5 and dx >= 14.0:
            h_segs.append((min(x1, x2), max(x1, x2), 0.5 * (y1 + y2)))
        elif dx <= 2.5 and dy >= 14.0:
            v_segs.append((0.5 * (x1 + x2), min(y1, y2), max(y1, y2)))

    if not h_segs or not v_segs:
        return []

    # Spatial grid for O(1) junction lookup
    j_cell = 20.0
    j_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for jx, jy in junctions:
        key = (int(jx // j_cell), int(jy // j_cell))
        j_grid.setdefault(key, []).append((jx, jy))

    # Spatial grid for O(1) component body exclusion
    c_cell = 128.0
    c_grid: Dict[Tuple[int, int], List[Tuple[int, int, int, int]]] = {}
    for bx, by, bw, bh in comp_bboxes:
        for gy in range(int(by // c_cell), int((by + bh) // c_cell) + 1):
            for gx in range(int(bx // c_cell), int((bx + bw) // c_cell) + 1):
                c_grid.setdefault((gx, gy), []).append((bx, by, bx + bw, by + bh))

    # Vectorized intersection detection via numpy (chunked to keep memory tiny)
    np = _get_np()
    h_arr = np.asarray(h_segs, dtype=np.float32)  # (Nh, 3): x0, x1, y
    v_arr = np.asarray(v_segs, dtype=np.float32)  # (Nv, 3): x, y0, y1
    margin = 5.0

    raw_pts: List[Tuple[float, float]] = []
    chunk = 512
    for start in range(0, len(h_arr), chunk):
        hc = h_arr[start : start + chunk]
        hx0 = hc[:, 0:1]
        hx1 = hc[:, 1:2]
        hy = hc[:, 2:3]
        vx = v_arr[:, 0][None, :]
        vy0 = v_arr[:, 1][None, :]
        vy1 = v_arr[:, 2][None, :]
        hit = (vx > hx0 + margin) & (vx < hx1 - margin) & (hy > vy0 + margin) & (hy < vy1 - margin)
        hi, vi = np.nonzero(hit)
        for h_idx, v_idx in zip(hi.tolist(), vi.tolist()):
            raw_pts.append((float(v_arr[v_idx, 0]), float(hc[h_idx, 2])))

    if not raw_pts:
        return []

    # Filter out points near junctions or inside component bodies, then deduplicate within 12px
    out: List[Tuple[int, int]] = []
    seen_grid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
    for px, py in raw_pts:
        jgx, jgy = int(px // j_cell), int(py // j_cell)
        near_junc = False
        for dy_i in (-1, 0, 1):
            for dx_i in (-1, 0, 1):
                for jx, jy in j_grid.get((jgx + dx_i, jgy + dy_i), ()):
                    if (px - jx) ** 2 + (py - jy) ** 2 <= 18.0 ** 2:
                        near_junc = True
                        break
                if near_junc:
                    break
            if near_junc:
                break
        if near_junc:
            continue

        in_comp = False
        for bx0, by0, bx1, by1 in c_grid.get((int(px // c_cell), int(py // c_cell)), ()):
            if (bx0 + 3) <= px <= (bx1 - 3) and (by0 + 3) <= py <= (by1 - 3):
                in_comp = True
                break
        if in_comp:
            continue

        sgx, sgy = int(px // 14.0), int(py // 14.0)
        dup = False
        for dy_i in (-1, 0, 1):
            for dx_i in (-1, 0, 1):
                for sx_p, sy_p in seen_grid.get((sgx + dx_i, sgy + dy_i), ()):
                    if (px - sx_p) ** 2 + (py - sy_p) ** 2 <= 12.0 ** 2:
                        dup = True
                        break
                if dup:
                    break
            if dup:
                break
        if not dup:
            seen_grid.setdefault((sgx, sgy), []).append((px, py))
            out.append((int(round(px)), int(round(py))))

    return out


def _render_preprocessed_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
) -> bytes:
    """Render full-native-resolution blueprint phosphor binarized view as compact palette PNG."""
    cv2 = _get_cv2()
    np = _get_np()
    h, w = gray.shape[:2]
    _, bin_full = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    idx = (bin_full > 0).astype(np.uint8)

    s = max(1.0, float(max(w, h)) / 2400.0)
    thick = max(2, min(5, int(round(1.2 * s))))
    for blk in meta.get("non_circuit_blocks") or []:
        if isinstance(blk, (list, tuple)) and len(blk) == 4:
            bx0, by0, bx1, by1 = [int(round(float(v))) for v in blk]
            cv2.rectangle(idx, (bx0, by0), (bx1, by1), 2, thick, cv2.LINE_8)

    # RGB equivalents of BGR (20,26,33), (145,240,200), (75,85,110)
    palette = [
        (33, 26, 20),
        (200, 240, 145),
        (110, 85, 75),
    ]
    return _encode_palette_png(idx, palette)


def _render_vectors_fullres(
    orig_w: int,
    orig_h: int,
    prims: _ParsedSvgPrimitives,
    components: Sequence[Dict[str, Any]],
) -> bytes:
    """Render full-native-resolution vector decomposition primitives as compact palette PNG."""
    cv2 = _get_cv2()
    np = _get_np()
    idx = np.zeros((orig_h, orig_w), dtype=np.uint8)
    s = max(1.0, float(max(orig_w, orig_h)) / 2400.0)
    wire_t = max(2, min(4, int(round(1.0 * s))))
    rect_t = max(2, min(4, int(round(1.0 * s))))
    junc_r = max(4, min(10, int(round(2.5 * s))))

    for x1, y1, x2, y2 in prims.wire_lines:
        cv2.line(idx, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, wire_t, cv2.LINE_8)

    for x1, y1, x2, y2 in prims.symbol_lines:
        cv2.line(idx, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 2, wire_t, cv2.LINE_8)

    for pts in prims.polylines:
        arr = np.asarray([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)
        cv2.polylines(idx, [arr], False, 4, wire_t, cv2.LINE_8)

    for cx, cy, rad, filled in prims.circles:
        cv2.circle(
            idx,
            (int(round(cx)), int(round(cy))),
            max(2, int(round(rad))),
            5,
            -1 if filled else max(1, wire_t - 1),
            cv2.LINE_8,
        )

    for pts in prims.polygons:
        arr = np.asarray([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)
        cv2.polylines(idx, [arr], True, 6, wire_t, cv2.LINE_8)

    if prims.rects:
        for rx, ry, rw, rh, stroke in prims.rects:
            c_idx = 7 if stroke == "#a78bfa" else 2
            cv2.rectangle(
                idx,
                (int(round(rx)), int(round(ry))),
                (int(round(rx + rw)), int(round(ry + rh))),
                c_idx,
                rect_t,
                cv2.LINE_8,
            )
    else:
        for comp in components:
            bbox = comp.get("source_bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                bx, by, bw, bh = [int(round(float(v))) for v in bbox]
                cv2.rectangle(idx, (bx, by), (bx + bw, by + bh), 2, rect_t, cv2.LINE_8)

    for jx, jy in prims.junctions:
        cv2.circle(idx, (int(round(jx)), int(round(jy))), junc_r, 3, -1, cv2.LINE_8)

    palette = [
        (13, 19, 26),     # 0: deep navy background
        (56, 189, 248),   # 1: cyan wire segments (#38bdf8)
        (251, 191, 36),   # 2: amber component boxes / symbol lines (#fbbf24)
        (34, 197, 94),    # 3: emerald junctions (#22c55e)
        (244, 114, 182),  # 4: magenta arcs (#f472b6)
        (52, 211, 153),   # 5: mint circles (#34d399)
        (163, 230, 53),   # 6: lime triangles (#a3e635)
        (167, 139, 250),  # 7: violet rects (#a78bfa)
    ]
    return _encode_palette_png(idx, palette)


def _render_wires_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
) -> bytes:
    """Render full-native-resolution Wire Graph (wires, green junctions, red crossings) as palette PNG."""
    cv2 = _get_cv2()
    np = _get_np()
    h, w = gray.shape[:2]
    _, bin_full = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    idx = (bin_full > 0).astype(np.uint8)

    s = max(1.0, float(max(w, h)) / 2400.0)
    wire_t = max(2, min(5, int(round(1.15 * s))))
    junc_r = max(5, min(12, int(round(2.8 * s))))
    cross_sz = max(10, min(28, int(round(6.5 * s))))
    cross_t = max(2, min(5, int(round(1.1 * s))))

    for x1, y1, x2, y2 in prims.wire_lines:
        cv2.line(idx, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 2, wire_t, cv2.LINE_8)

    for jx, jy in prims.junctions:
        cv2.circle(idx, (int(round(jx)), int(round(jy))), junc_r, 3, -1, cv2.LINE_8)

    for cx, cy in crossings:
        cv2.drawMarker(idx, (cx, cy), 4, cv2.MARKER_TILTED_CROSS, cross_sz, cross_t, cv2.LINE_8)

    # RGB equivalents matching _build_large_sheet_previews BGR palette:
    # bg BGR(18,22,28) -> RGB(28,22,18), ink BGR(62,74,86) -> RGB(86,74,62),
    # wires BGR(80,220,255) -> RGB(255,220,80), junctions BGR(80,255,130) -> RGB(130,255,80),
    # crossings BGR(70,70,255) -> RGB(255,70,70)
    palette = [
        (28, 22, 18),
        (86, 74, 62),
        (255, 220, 80),
        (130, 255, 80),
        (255, 70, 70),
    ]
    return _encode_palette_png(idx, palette)


def _render_detections_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    components: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> bytes:
    """
    Render full-native-resolution AI Detections & Pins overlay directly on crisp
    native-resolution grayscale schematic pixels (e.g. 9527x6806) with properly
    scaled boxes, pin keypoints, numbered IC pins, junctions, crossings, and modules.
    """
    cv2 = _get_cv2()
    h, w = gray.shape[:2]
    det_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = max(1.0, float(max(w, h)) / 2400.0)
    wire_t = max(2, min(4, int(round(0.75 * s))))
    junc_r = max(4, min(10, int(round(2.1 * s))))
    cross_r = max(5, min(12, int(round(2.6 * s))))
    cross_sz = max(9, min(22, int(round(4.8 * s))))
    cross_t = max(2, min(4, int(round(0.8 * s))))
    box_t = max(2, min(5, int(round(1.1 * s))))
    pin_r = max(3, min(7, int(round(1.5 * s))))
    lbl_scale = min(0.82, max(0.42, 0.20 * s))
    lbl_t = max(1, min(2, int(round(0.55 * s))))
    pin_lbl_scale = min(0.68, max(0.36, 0.16 * s))
    mod_t = max(2, min(4, int(round(0.85 * s))))
    mod_scale = min(1.2, max(0.45, 0.28 * s))
    mod_lbl_t = max(1, min(3, int(round(0.65 * s))))

    # 1. Traced wires
    for x1, y1, x2, y2 in prims.wire_lines:
        cv2.line(
            det_vis,
            (int(round(x1)), int(round(y1))),
            (int(round(x2)), int(round(y2))),
            (210, 140, 30),
            wire_t,
            cv2.LINE_AA,
        )

    # 2. Junctions (green dots) & Insulated crossings (red circle + X)
    for jx, jy in prims.junctions:
        cv2.circle(det_vis, (int(round(jx)), int(round(jy))), junc_r, (30, 200, 90), -1)
    for cx, cy in crossings:
        cv2.circle(det_vis, (cx, cy), cross_r, (40, 40, 235), max(1, cross_t - 1))
        cv2.drawMarker(det_vis, (cx, cy), (40, 40, 235), cv2.MARKER_TILTED_CROSS, cross_sz, cross_t)

    # Coordinate scale for annotations (`ports` / `ic_pins`) in case `work_width != orig_width`
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    ann_sx = float(w) / work_w if work_w > 1.0 else 1.0
    ann_sy = float(h) / work_h if work_h > 1.0 else 1.0

    # 3. Detected components, bounding boxes, pin keypoints, IC pin numbers & labels
    for comp in components:
        bbox = comp.get("source_bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        bx, by, bw_b, bh_b = [int(round(float(v))) for v in bbox]
        if bw_b <= 1 or bh_b <= 1:
            continue
        ctype = str(comp.get("type") or "")
        conf = float(comp.get("confidence") or 0.0)
        ann = comp.get("annotations") or {}
        vec_ev = ann.get("vector_evidence") or {}
        ports = ann.get("ports") or []
        is_vision = vec_ev.get("source") == "vision" or any(
            isinstance(p, dict) and p.get("source") == "vision" for p in ports
        )

        if ctype == "transformer":
            col = (210, 80, 235)
        elif ctype == "antenna":
            col = (40, 200, 235)
        elif ctype == "ic":
            col = (240, 120, 175)
        elif ctype == "varres":
            col = (55, 205, 195)   # Teal-gold for variable resistor
        elif ctype == "varcap":
            col = (180, 225, 55)   # Cyan-green for variable capacitor
        elif ctype == "polcap":
            col = (35, 165, 245)   # Warm amber-orange for polarized capacitor
        elif is_vision:
            col = (235, 130, 30)
        elif conf >= 0.78:
            col = (40, 195, 110)
        else:
            col = (30, 170, 240)

        cv2.rectangle(det_vis, (bx, by), (bx + bw_b, by + bh_b), col, box_t)

        # Draw capacitor (+) polarity badge when present
        pm = ann.get("plus_mark")
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            pmx = int(round(float(pm["x"]) * ann_sx))
            pmy = int(round(float(pm["y"]) * ann_sy))
            pr_plus = max(6, min(14, int(round(3.0 * s))))
            cv2.circle(det_vis, (pmx, pmy), pr_plus, (25, 195, 255), -1, cv2.LINE_AA)
            cv2.circle(det_vis, (pmx, pmy), pr_plus + 1, (20, 20, 20), max(1, box_t // 2), cv2.LINE_AA)
            arm = max(3, pr_plus - 2)
            cv2.line(det_vis, (pmx - arm, pmy), (pmx + arm, pmy), (15, 15, 15), max(1, lbl_t), cv2.LINE_AA)
            cv2.line(det_vis, (pmx, pmy - arm), (pmx, pmy + arm), (15, 15, 15), max(1, lbl_t), cv2.LINE_AA)

        ic_pins = ann.get("ic_pins") or []
        if ic_pins:
            for ip in ic_pins:
                if not isinstance(ip, dict) or "x" not in ip or "y" not in ip:
                    continue
                px_i = int(round(float(ip["x"]) * ann_sx))
                py_i = int(round(float(ip["y"]) * ann_sy))
                pcol = (20, 220, 255) if ip.get("connected", True) else (150, 150, 150)
                cv2.circle(det_vis, (px_i, py_i), pin_r, pcol, -1)
                cv2.circle(det_vis, (px_i, py_i), pin_r + 1, (20, 20, 20), 1)
                pnum = str(ip.get("pin", ""))
                sd = str(ip.get("side", "T"))
                off_s = max(6, int(round(4.5 * s)))
                tx = px_i - off_s if sd in ("T", "B") else (px_i - int(off_s * 2.5) if sd == "L" else px_i + off_s)
                ty = py_i + int(off_s * 1.8) if sd == "T" else (py_i - off_s if sd == "B" else py_i + int(off_s * 0.6))
                cv2.putText(
                    det_vis,
                    pnum,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    pin_lbl_scale,
                    (210, 40, 195),
                    lbl_t,
                    cv2.LINE_AA,
                )
        else:
            for p in ports:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    px_i = int(round(float(p["x"]) * ann_sx))
                    py_i = int(round(float(p["y"]) * ann_sy))
                    pin_col = (0, 215, 255) if p.get("source") == "vision" else (255, 200, 40)
                    cv2.circle(det_vis, (px_i, py_i), pin_r, pin_col, -1)
                    cv2.circle(det_vis, (px_i, py_i), pin_r + 1, (20, 20, 20), 1)

        refdes = comp.get("refdes") or ctype.upper()
        part_num = comp.get("part_number")
        val = comp.get("value")
        lbl_parts = [str(refdes)]
        if part_num:
            lbl_parts.append(str(part_num))
        elif val:
            lbl_parts.append(str(val))
        tag = " ".join(lbl_parts)
        text_y = max(int(round(18 * lbl_scale)) + 4, by - max(5, int(round(2.5 * s))))
        # Subtle white halo for crystal-clear readability on dense schematics at 1:1
        cv2.putText(det_vis, tag, (bx, text_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (255, 255, 255), lbl_t + 2, cv2.LINE_AA)
        cv2.putText(det_vis, tag, (bx, text_y), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, col, lbl_t, cv2.LINE_AA)

    # 4. Detected subcircuit module frames
    for mod in meta.get("detected_modules") or []:
        bn = mod.get("bbox_norm")
        if not isinstance(bn, (list, tuple)) or len(bn) != 4:
            continue
        nx, ny, nw, nh = [float(v) for v in bn]
        mp0 = (int(round(nx * w)), int(round(ny * h)))
        mp1 = (int(round((nx + nw) * w)), int(round((ny + nh) * h)))
        cv2.rectangle(det_vis, mp0, mp1, (190, 165, 50), mod_t)
        mod_lbl = f"{mod.get('name', 'Module')} ({mod.get('component_count', 0)})"
        mty = max(int(round(24 * mod_scale)) + 4, mp0[1] + int(round(26 * mod_scale)))
        cv2.putText(det_vis, mod_lbl, (mp0[0] + 8, mty), cv2.FONT_HERSHEY_SIMPLEX, mod_scale, (255, 255, 255), mod_lbl_t + 2, cv2.LINE_AA)
        cv2.putText(det_vis, mod_lbl, (mp0[0] + 8, mty), cv2.FONT_HERSHEY_SIMPLEX, mod_scale, (180, 130, 20), mod_lbl_t, cv2.LINE_AA)

    return _encode_bgr_png(det_vis, compress_level=1)


def _find_catalog_entry(meta: Dict[str, Any], layer_id: str) -> Optional[Dict[str, Any]]:
    layers_meta = meta.get("layers")
    if not isinstance(layers_meta, dict):
        return None
    catalog = layers_meta.get("catalog")
    if not isinstance(catalog, list):
        return None
    for entry in catalog:
        if isinstance(entry, dict) and entry.get("id") == layer_id:
            return entry
    return None


def _render_layer_background_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
) -> bytes:
    """
    Render full-native-resolution Layer 1 (Background & Dotted Outlines) as compact
    indexed palette PNG: clean ink in mint-white, dotted/dashed tracks in amber-orange,
    and excluded non-circuit blocks in slate-crimson outline + subtle hatch.
    """
    cv2 = _get_cv2()
    np = _get_np()
    h, w = gray.shape[:2]
    _, bin_full = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    idx = (bin_full > 0).astype(np.uint8)

    s = max(1.0, float(max(w, h)) / 2400.0)
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = float(w) / work_w if work_w > 1.0 else 1.0
    sy = float(h) / work_h if work_h > 1.0 else 1.0
    thick = max(2, min(6, int(round(1.5 * s))))
    dash_t = max(2, min(5, int(round(1.3 * s))))

    # Draw excluded non-circuit blocks (title/legend tables) clearly
    blocks: List[Tuple[int, int, int, int]] = []
    for blk in meta.get("non_circuit_blocks") or []:
        if isinstance(blk, (list, tuple)) and len(blk) == 4:
            bx0, by0, bx1, by1 = [int(round(float(v))) for v in blk]
            blocks.append((bx0, by0, bx1, by1))

    cat_bg = _find_catalog_entry(meta, "layer_background")
    if cat_bg is not None:
        for item in cat_bg.get("items") or []:
            if not isinstance(item, dict):
                continue
            bb = item.get("bbox")
            if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
                continue
            ix, iy, iw_i, ih_i = [float(v) for v in bb]
            x0 = max(0, min(w - 1, int(round(ix * sx))))
            y0 = max(0, min(h - 1, int(round(iy * sy))))
            x1 = max(x0 + 1, min(w, int(round((ix + iw_i) * sx))))
            y1 = max(y0 + 1, min(h, int(round((iy + ih_i) * sy))))
            if item.get("kind") == "excluded_block":
                blocks.append((x0, y0, x1, y1))
            else:
                # Dotted / dashed border track highlight in amber-orange
                if (x1 - x0) >= (y1 - y0):
                    ym = (y0 + y1) // 2
                    cv2.line(idx, (x0, ym), (x1, ym), 2, dash_t, cv2.LINE_8)
                else:
                    xm = (x0 + x1) // 2
                    cv2.line(idx, (xm, y0), (xm, y1), 2, dash_t, cv2.LINE_8)

    for bx0, by0, bx1, by1 in blocks:
        x0 = max(0, min(w - 1, bx0))
        y0 = max(0, min(h - 1, by0))
        x1 = max(x0 + 1, min(w - 1, bx1))
        y1 = max(y0 + 1, min(h - 1, by1))
        # Tint ink inside excluded block to muted slate-red, draw bold crimson border + sparse hatch
        sub = idx[y0:y1, x0:x1]
        sub[sub == 1] = 3
        cv2.rectangle(idx, (x0, y0), (x1, y1), 4, thick, cv2.LINE_8)
        step = max(48, int(round(36 * s)))
        bw_b = x1 - x0
        bh_b = y1 - y0
        for d in range(-bh_b, bw_b, step):
            px0 = x0 + max(0, d)
            py0 = y0 + max(0, -d)
            px1 = x0 + min(bw_b, d + bh_b)
            py1 = y0 + min(bh_b, bw_b - d)
            if px1 > px0 and py1 > py0:
                cv2.line(idx, (px0, py0), (px1, py1), 3, max(1, thick // 2), cv2.LINE_8)

    palette = [
        (30, 24, 20),     # 0: deep charcoal background (matches layers.py BGR (20,24,30))
        (210, 235, 175),  # 1: crisp clean circuit ink (matches BGR (175,235,210))
        (255, 145, 45),   # 2: amber-orange masked dotted/dashed outlines
        (130, 82, 92),    # 3: muted crimson-slate ink inside excluded non-circuit blocks
        (245, 105, 85),   # 4: bold coral-red non-circuit block borders
    ]
    return _encode_palette_png(idx, palette)


def _render_layer_text_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """
    Render full-native-resolution Layer 2 (Text & OCR Labels) directly on crisp
    grayscale schematic pixels with category-colored bounding boxes and H/V badges.
    """
    cv2 = _get_cv2()
    h, w = gray.shape[:2]
    vis_txt = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = max(1.0, float(max(w, h)) / 2400.0)
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = float(w) / work_w if work_w > 1.0 else 1.0
    sy = float(h) / work_h if work_h > 1.0 else 1.0
    box_t = max(2, min(4, int(round(0.95 * s))))
    lbl_scale = min(0.76, max(0.38, 0.18 * s))
    lbl_t = max(1, min(2, int(round(0.5 * s))))

    cat_colors = {
        "refdes": (235, 130, 30),
        "nominal_value": (40, 185, 95),
        "transistor_code": (190, 60, 235),
        "ic_code": (220, 90, 170),
        "part_number": (180, 75, 235),
        "voltage_point": (30, 150, 245),
        "external_connection": (30, 200, 235),
        "net_label": (210, 180, 40),
        "label": (140, 140, 150),
    }

    tokens: List[Dict[str, Any]] = []
    if ocr_tokens:
        tokens = [t for t in ocr_tokens if isinstance(t, dict)]
    if not tokens:
        cat_txt = _find_catalog_entry(meta, "layer_text")
        if cat_txt is not None:
            tokens = [t for t in (cat_txt.get("items") or []) if isinstance(t, dict)]

    draw_labels = len(tokens) <= 2500
    for tok in tokens:
        bb = tok.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        tx = int(round(float(bb[0]) * sx))
        ty = int(round(float(bb[1]) * sy))
        tw_b = max(2, int(round(float(bb[2]) * sx)))
        th_b = max(2, int(round(float(bb[3]) * sy)))
        cat = str(tok.get("category") or tok.get("role") or tok.get("kind") or "label")
        col = cat_colors.get(cat, (160, 100, 230))
        cv2.rectangle(vis_txt, (tx, ty), (tx + tw_b, ty + th_b), col, box_t)
        if draw_labels:
            tdir = str(tok.get("direction") or "H")
            dbadge = "V↓" if tdir == "V_DOWN" else ("V" if tdir == "V" else "H")
            txt_s = str(tok.get("text") or "")
            if txt_s:
                ty_lbl = max(int(round(16 * lbl_scale)) + 3, ty - max(4, int(round(2.0 * s))))
                tag = f"[{dbadge}] {txt_s}"
                cv2.putText(vis_txt, tag, (tx, ty_lbl), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (255, 255, 255), lbl_t + 2, cv2.LINE_AA)
                cv2.putText(vis_txt, tag, (tx, ty_lbl), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, col, lbl_t, cv2.LINE_AA)

    return _encode_bgr_png(vis_txt, compress_level=1)


def _render_layer_text_removed_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """
    Render full-native-resolution clean text-masked grayscale schematic — the text-free,
    dotted-lines-intact image fed into YOLOv11n-pose component recognition (zero overlay boxes).
    """
    cv2 = _get_cv2()
    h, w = gray.shape[:2]
    vis_clean = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = float(w) / work_w if work_w > 1.0 else 1.0
    sy = float(h) / work_h if work_h > 1.0 else 1.0

    tokens: List[Dict[str, Any]] = [t for t in (ocr_tokens or []) if isinstance(t, dict)]
    if not tokens:
        cat_txt = _find_catalog_entry(meta, "layer_text")
        if cat_txt is not None:
            tokens = [t for t in (cat_txt.get("items") or []) if isinstance(t, dict)]
    for tok in tokens:
        bb = tok.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        x0 = max(0, min(w - 1, int(round(float(bb[0]) * sx))))
        y0 = max(0, min(h - 1, int(round(float(bb[1]) * sy))))
        x1 = max(x0 + 1, min(w, int(round((float(bb[0]) + float(bb[2])) * sx))))
        y1 = max(y0 + 1, min(h, int(round((float(bb[1]) + float(bb[3])) * sy))))
        vis_clean[y0:y1, x0:x1] = (248, 248, 248)

    return _encode_bgr_png(vis_clean, compress_level=1)


def _render_layer_components_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    components: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """
    Render full-native-resolution Layer 3 (Components, Polarity & Topology) on text-masked
    grayscale pixels with component boxes (`varres`/`varcap`/`polcap` distinct colors),
    pin keypoints, capacitor (+) polarity badges, dot/T junctions, crossings & external ports.
    """
    cv2 = _get_cv2()
    h, w = gray.shape[:2]
    vis_comp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = max(1.0, float(max(w, h)) / 2400.0)
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = float(w) / work_w if work_w > 1.0 else 1.0
    sy = float(h) / work_h if work_h > 1.0 else 1.0

    box_t = max(2, min(5, int(round(1.1 * s))))
    pin_r = max(3, min(7, int(round(1.5 * s))))
    junc_r = max(5, min(11, int(round(2.4 * s))))
    cross_sz = max(10, min(24, int(round(5.2 * s))))
    cross_t = max(2, min(4, int(round(0.95 * s))))
    lbl_scale = min(0.78, max(0.40, 0.19 * s))
    lbl_t = max(1, min(2, int(round(0.55 * s))))
    pr_plus = max(7, min(15, int(round(3.2 * s))))

    # Softly mask OCR text regions so Layer 3 focuses cleanly on circuit geometry
    tokens: List[Dict[str, Any]] = [t for t in (ocr_tokens or []) if isinstance(t, dict)]
    if not tokens:
        cat_txt = _find_catalog_entry(meta, "layer_text")
        if cat_txt is not None:
            tokens = [t for t in (cat_txt.get("items") or []) if isinstance(t, dict)]
    for tok in tokens:
        bb = tok.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        x0 = max(0, min(w - 1, int(round(float(bb[0]) * sx))))
        y0 = max(0, min(h - 1, int(round(float(bb[1]) * sy))))
        x1 = max(x0 + 1, min(w, int(round((float(bb[0]) + float(bb[2])) * sx))))
        y1 = max(y0 + 1, min(h, int(round((float(bb[1]) + float(bb[3])) * sy))))
        vis_comp[y0:y1, x0:x1] = (248, 248, 248)

    # Gather plus marks from both component annotations and Stage 3 catalog
    plus_pts: List[Tuple[int, int, str]] = []
    seen_plus: List[Tuple[int, int]] = []

    def _add_plus(px_f: float, py_f: float, side: str) -> None:
        px_i = int(round(px_f * sx))
        py_i = int(round(py_f * sy))
        if not any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= 100 for ox, oy in seen_plus):
            seen_plus.append((px_i, py_i))
            plus_pts.append((px_i, py_i, side))

    for comp in components:
        bbox = comp.get("source_bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            continue
        bx, by, bw_b, bh_b = [int(round(float(v))) for v in bbox]
        if bw_b <= 1 or bh_b <= 1:
            continue
        ctype = str(comp.get("type") or "")
        ann = comp.get("annotations") or {}

        if ctype == "varres":
            col = (55, 205, 195)   # Teal-gold
        elif ctype == "varcap":
            col = (180, 225, 55)   # Cyan-green
        elif ctype == "polcap":
            col = (35, 165, 245)   # Warm amber-orange
        elif ctype in ("ic", "opamp", "opamp2"):
            col = (225, 95, 180)
        elif ctype in ("transformer", "ind"):
            col = (200, 75, 230)
        elif ctype in ("diode", "zener"):
            col = (40, 175, 240)
        elif ctype == "antenna":
            col = (40, 200, 235)
        elif ctype == "gnd":
            col = (90, 195, 90)
        else:
            col = (235, 130, 30)

        cv2.rectangle(vis_comp, (bx, by), (bx + bw_b, by + bh_b), col, box_t)
        for p in ann.get("ports") or []:
            if isinstance(p, dict) and "x" in p and "y" in p:
                px_i = int(round(float(p["x"]) * sx))
                py_i = int(round(float(p["y"]) * sy))
                cv2.circle(vis_comp, (px_i, py_i), pin_r, (0, 215, 255), -1)
                cv2.circle(vis_comp, (px_i, py_i), pin_r + 1, (20, 20, 20), 1)

        pm = ann.get("plus_mark")
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _add_plus(float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

        refdes = str(comp.get("refdes") or "").strip()
        tag = refdes if refdes else ctype.upper()
        ty_lbl = max(int(round(16 * lbl_scale)) + 4, by - max(5, int(round(2.5 * s))))
        cv2.putText(vis_comp, tag, (bx, ty_lbl), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (255, 255, 255), lbl_t + 2, cv2.LINE_AA)
        cv2.putText(vis_comp, tag, (bx, ty_lbl), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, col, lbl_t, cv2.LINE_AA)

    cat_comp = _find_catalog_entry(meta, "layer_components")
    cat_items = (cat_comp.get("items") or {}) if isinstance(cat_comp, dict) else {}
    if isinstance(cat_items, dict):
        for pm in cat_items.get("plus_marks") or []:
            if isinstance(pm, dict) and "x" in pm and "y" in pm:
                _add_plus(float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

    # Draw capacitor (+) polarity badges
    for pmx, pmy, side in plus_pts:
        cv2.circle(vis_comp, (pmx, pmy), pr_plus, (25, 195, 255), -1, cv2.LINE_AA)
        cv2.circle(vis_comp, (pmx, pmy), pr_plus + 1, (20, 20, 20), max(1, box_t // 2), cv2.LINE_AA)
        arm = max(4, pr_plus - 3)
        cv2.line(vis_comp, (pmx - arm, pmy), (pmx + arm, pmy), (15, 15, 15), max(2, lbl_t), cv2.LINE_AA)
        cv2.line(vis_comp, (pmx, pmy - arm), (pmx, pmy + arm), (15, 15, 15), max(2, lbl_t), cv2.LINE_AA)
        plbl = f"+{side}" if side else "+"
        cv2.putText(vis_comp, plbl, (pmx + pr_plus + 3, pmy + 4), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale * 0.85, (255, 255, 255), lbl_t + 2, cv2.LINE_AA)
        cv2.putText(vis_comp, plbl, (pmx + pr_plus + 3, pmy + 4), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale * 0.85, (10, 125, 220), lbl_t, cv2.LINE_AA)

    # Draw junctions (prefer Stage 3 catalog dot/tee separation when present)
    cat_juncs = cat_items.get("junctions") if isinstance(cat_items, dict) else None
    if isinstance(cat_juncs, list) and cat_juncs:
        for jp in cat_juncs:
            if not isinstance(jp, dict) or "x" not in jp or "y" not in jp:
                continue
            jx = int(round(float(jp["x"]) * sx))
            jy = int(round(float(jp["y"]) * sy))
            if jp.get("kind") == "tee":
                cv2.drawMarker(vis_comp, (jx, jy), (235, 210, 40), cv2.MARKER_DIAMOND, max(10, junc_r * 2), max(2, cross_t))
            else:
                cv2.circle(vis_comp, (jx, jy), junc_r, (40, 220, 80), -1)
    else:
        for jx, jy in prims.junctions:
            cv2.circle(vis_comp, (int(round(jx)), int(round(jy))), junc_r, (40, 220, 80), -1)

    # Draw insulated crossings
    cat_cross = cat_items.get("crossings") if isinstance(cat_items, dict) else None
    if isinstance(cat_cross, list) and cat_cross:
        for cp in cat_cross:
            if isinstance(cp, dict) and "x" in cp and "y" in cp:
                cx_i = int(round(float(cp["x"]) * sx))
                cy_i = int(round(float(cp["y"]) * sy))
                cv2.drawMarker(vis_comp, (cx_i, cy_i), (45, 45, 240), cv2.MARKER_TILTED_CROSS, cross_sz, cross_t)
    else:
        for cx_i, cy_i in crossings:
            cv2.drawMarker(vis_comp, (cx_i, cy_i), (45, 45, 240), cv2.MARKER_TILTED_CROSS, cross_sz, cross_t)

    # Draw external ports clearly
    ext_ports = (cat_items.get("external_ports") if isinstance(cat_items, dict) else None) or meta.get("external_ports") or []
    sq_sz = max(12, min(26, int(round(6.0 * s))))
    for ep in ext_ports:
        if not isinstance(ep, dict) or "x" not in ep or "y" not in ep:
            continue
        ex_i = int(round(float(ep["x"]) * sx))
        ey_i = int(round(float(ep["y"]) * sy))
        cv2.drawMarker(vis_comp, (ex_i, ey_i), (235, 65, 235), cv2.MARKER_SQUARE, sq_sz, max(2, cross_t))
        ename = str(ep.get("name") or ep.get("label_name") or "")
        if ename:
            cv2.putText(vis_comp, ename, (ex_i + sq_sz // 2 + 4, max(16, ey_i - 4)), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale * 0.9, (255, 255, 255), lbl_t + 2, cv2.LINE_AA)
            cv2.putText(vis_comp, ename, (ex_i + sq_sz // 2 + 4, max(16, ey_i - 4)), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale * 0.9, (210, 40, 210), lbl_t, cv2.LINE_AA)

    return _encode_bgr_png(vis_comp, compress_level=1)


def _render_layer_lines_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    meta: Dict[str, Any],
) -> bytes:
    """
    Render full-native-resolution Layer 4 (Connected Wire Lines & Nets) as a fast
    indexed palette PNG with wires, green junctions, red crossings & magenta external ports.
    """
    cv2 = _get_cv2()
    np = _get_np()
    h, w = gray.shape[:2]
    _, bin_full = cv2.threshold(gray, 215, 255, cv2.THRESH_BINARY_INV)
    idx = (bin_full > 0).astype(np.uint8)

    s = max(1.0, float(max(w, h)) / 2400.0)
    work_w = float(meta.get("work_width") or w)
    work_h = float(meta.get("work_height") or h)
    sx = float(w) / work_w if work_w > 1.0 else 1.0
    sy = float(h) / work_h if work_h > 1.0 else 1.0
    wire_t = max(2, min(5, int(round(1.15 * s))))
    junc_r = max(5, min(12, int(round(2.8 * s))))
    cross_sz = max(10, min(28, int(round(6.5 * s))))
    cross_t = max(2, min(5, int(round(1.1 * s))))
    sq_sz = max(12, min(28, int(round(6.0 * s))))

    for x1, y1, x2, y2 in prims.wire_lines:
        cv2.line(idx, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 2, wire_t, cv2.LINE_8)

    for jx, jy in prims.junctions:
        cv2.circle(idx, (int(round(jx)), int(round(jy))), junc_r, 3, -1, cv2.LINE_8)

    for cx, cy in crossings:
        cv2.drawMarker(idx, (cx, cy), 4, cv2.MARKER_TILTED_CROSS, cross_sz, cross_t, cv2.LINE_8)

    for ep in meta.get("external_ports") or []:
        if isinstance(ep, dict) and "x" in ep and "y" in ep:
            ex_i = int(round(float(ep["x"]) * sx))
            ey_i = int(round(float(ep["y"]) * sy))
            cv2.drawMarker(idx, (ex_i, ey_i), 5, cv2.MARKER_SQUARE, sq_sz, cross_t, cv2.LINE_8)

    palette = [
        (28, 22, 18),     # 0: deep dark background
        (78, 65, 55),     # 1: subtle schematic ink underlay
        (255, 220, 80),   # 2: luminous gold-cyan traced wire segments
        (120, 255, 70),   # 3: bright emerald junctions
        (255, 70, 70),    # 4: crimson insulated crossings
        (245, 95, 240),   # 5: bright magenta external port markers
    ]
    return _encode_palette_png(idx, palette)


def render_fullres_layer(
    layer: str,
    *,
    raw_bytes: bytes,
    filename: str = "schematic.png",
    content_type: Optional[str] = None,
    schematic: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None,
    vector_svg: str = "",
    previews: Optional[Dict[str, str]] = None,
    crop_box: Optional[Sequence[Any]] = None,
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[bytes, str, int, int]:
    """
    Produce a 100% full-native-resolution image for `layer` (zero 2400px downscaling).
    Returns `(image_bytes, media_type, width, height)`.
    """
    layer_clean = layer.strip().lower()
    if layer_clean not in VALID_LAYERS:
        raise ValueError(f"Unsupported visualization layer: {layer!r}. Valid: {', '.join(VALID_LAYERS)}")

    meta = meta or {}
    schematic = schematic or {}
    previews = previews or {}
    norm_crop = _normalize_crop_box(crop_box)
    is_cropped = bool(norm_crop is not None or meta.get("cropped"))
    page_rotation_deg = int(meta.get("page_rotation_deg") or 0) % 360

    target_w = int(meta.get("orig_width") or 0)
    target_h = int(meta.get("orig_height") or 0)

    # ---- Layer: original (100% native pixels!) ----
    if layer_clean == "original":
        if not is_cropped and page_rotation_deg == 0:
            pt = _inspect_raw_passthrough(raw_bytes, filename, content_type)
            if pt is not None:
                return pt
        elif is_cropped and page_rotation_deg == 0:
            # If existing preview['original'] already matches exact native cropped dimensions, reuse directly!
            prev_bytes = decode_data_url_bytes(previews.get("original"))
            if prev_bytes:
                pdims = parse_png_dimensions(prev_bytes)
                if pdims is not None and target_w > 0 and target_h > 0 and pdims == (target_w, target_h):
                    return prev_bytes, "image/png", pdims[0], pdims[1]

        bgr = decode_native_bgr(raw_bytes, crop_box=norm_crop, page_rotation_deg=page_rotation_deg)
        h, w = bgr.shape[:2]
        # Keep JPEG uploads fast & compact (~12 MB instead of 60 MB PNG) when auto-rotated at native 100+ MP scale
        if raw_bytes[:3] == b"\xff\xd8\xff" and (w * h) > 25_000_000:
            return _encode_bgr_jpeg(bgr, quality=95), "image/jpeg", w, h
        return _encode_bgr_png(bgr, compress_level=1), "image/png", w, h

    # ---- Diagnostic layers: preprocessed, vectors, wires, detections ----
    # If the precomputed preview is ALREADY at >= full native resolution (small/medium
    # images where cv_pipeline never downscaled), serve those exact crisp PNG bytes directly!
    if not meta.get("large_sheet_tiled"):
        prev_bytes = decode_data_url_bytes(previews.get(layer_clean))
        if prev_bytes:
            pdims = parse_png_dimensions(prev_bytes)
            if pdims is not None and (
                (target_w <= 0 or pdims[0] >= target_w)
                and (target_h <= 0 or pdims[1] >= target_h)
            ):
                return prev_bytes, "image/png", pdims[0], pdims[1]

    # Render lazily at 100% FULL NATIVE RESOLUTION (e.g. 9527x6806 or 13200x10200)!
    bgr = decode_native_bgr(raw_bytes, crop_box=norm_crop, page_rotation_deg=page_rotation_deg)
    orig_h, orig_w = bgr.shape[:2]
    components = list(schematic.get("components") or [])

    if layer_clean == "preprocessed":
        gray = _native_gray_from_bgr(bgr)
        return _render_preprocessed_fullres(gray, meta), "image/png", orig_w, orig_h

    if layer_clean == "layer_background":
        gray = _native_gray_from_bgr(bgr)
        return _render_layer_background_fullres(gray, meta), "image/png", orig_w, orig_h

    if layer_clean == "layer_text":
        gray = _native_gray_from_bgr(bgr)
        return _render_layer_text_fullres(gray, meta, ocr_tokens=ocr_tokens), "image/png", orig_w, orig_h

    if layer_clean == "layer_text_removed":
        gray = _native_gray_from_bgr(bgr)
        return _render_layer_text_removed_fullres(gray, meta, ocr_tokens=ocr_tokens), "image/png", orig_w, orig_h

    prims = _parse_vector_svg(vector_svg, orig_w, orig_h)
    if layer_clean == "vectors":
        return _render_vectors_fullres(orig_w, orig_h, prims, components), "image/png", orig_w, orig_h

    comp_bboxes: List[Tuple[int, int, int, int]] = []
    for comp in components:
        bb = comp.get("source_bbox")
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            comp_bboxes.append(tuple(int(round(float(v))) for v in bb))  # type: ignore[arg-type]

    crossings = _derive_insulated_crossings(prims.wire_lines, prims.junctions, comp_bboxes)
    gray = _native_gray_from_bgr(bgr)

    if layer_clean == "wires":
        return _render_wires_fullres(gray, prims, crossings), "image/png", orig_w, orig_h

    if layer_clean == "layer_lines":
        return _render_layer_lines_fullres(gray, prims, crossings, meta), "image/png", orig_w, orig_h

    if layer_clean == "layer_components":
        return (
            _render_layer_components_fullres(gray, prims, crossings, components, meta, ocr_tokens=ocr_tokens),
            "image/png",
            orig_w,
            orig_h,
        )

    return _render_detections_fullres(gray, prims, crossings, components, meta), "image/png", orig_w, orig_h


# ---------------------------------------------------------------------------
# Persistent Job Full-Resolution Resolver (Storefront `/api/jobs/{id}/image/{layer}`)
# ---------------------------------------------------------------------------

def _find_job_original_path(job_dir: Path, filename: str, manifest: Dict[str, Any]) -> Path:
    orig_name = (manifest.get("files") or {}).get("original")
    if orig_name:
        cand = job_dir / orig_name
        if cand.exists():
            return cand
    ext = Path(filename or "").suffix.lower()
    if ext:
        cand = job_dir / f"original{ext}"
        if cand.exists():
            return cand
    for cand in sorted(job_dir.glob("original.*")):
        if cand.is_file():
            return cand
    fallback = job_dir / "training_input.png"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Original schematic image missing in {job_dir}")


def get_job_fullres_layer(
    job_dir: Path,
    filename: str,
    layer: str,
) -> Tuple[bytes, str, int, int]:
    """
    Resolve and cache a 100% native-resolution layer for a stored Storefront job.
    Rendered diagnostic layers are cached under `job_dir/fullres_cache/{layer}.png`.
    """
    layer_clean = layer.strip().lower()
    if layer_clean not in VALID_LAYERS:
        raise ValueError(f"Unsupported visualization layer: {layer!r}")

    manifest_path = job_dir / "metadata.json"
    manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    crop_box = _normalize_crop_box(manifest.get("crop_box"))
    is_cropped = bool(crop_box is not None or manifest.get("cropped"))
    page_rotation_deg = int(manifest.get("page_rotation_deg") or 0) % 360

    # Fast zero-copy path for uncropped, unrotated `original`
    orig_path = _find_job_original_path(job_dir, filename, manifest)
    if layer_clean == "original" and not is_cropped and page_rotation_deg == 0:
        raw_bytes = orig_path.read_bytes()
        pt = _inspect_raw_passthrough(raw_bytes, orig_path.name, _EXT_TO_MIME.get(orig_path.suffix.lower()))
        if pt is not None:
            return pt

    # Disk cache check for rendered layers (or cropped/rotated/converted original)
    cache_dir = job_dir / "fullres_cache"
    for ext, mime in ((".png", "image/png"), (".jpg", "image/jpeg")):
        cache_file = cache_dir / f"{layer_clean}{ext}"
        if cache_file.exists():
            cached_bytes = cache_file.read_bytes()
            dims = _parse_image_dimensions(cached_bytes)
            if dims is not None:
                return cached_bytes, mime, dims[0], dims[1]

    # Load persisted job artifacts and lazily generate at 100% native scale
    raw_bytes = orig_path.read_bytes()
    preview_cache_path = job_dir / "preview_cache.json"
    view_cache_path = job_dir / "job_view.json"
    if preview_cache_path.exists():
        preview_payload: Dict[str, Any] = json.loads(preview_cache_path.read_text(encoding="utf-8"))
    elif view_cache_path.exists():
        preview_payload = json.loads(view_cache_path.read_text(encoding="utf-8"))
    else:
        preview_payload = {}
    sch_path = job_dir / "schematic.json"
    schematic = preview_payload.get("schematic") or (
        json.loads(sch_path.read_text(encoding="utf-8")) if sch_path.exists() else {}
    )
    meta = preview_payload.get("meta") or {
        "orig_width": manifest.get("orig_width", 0),
        "orig_height": manifest.get("orig_height", 0),
        "cropped": bool(manifest.get("cropped")),
        "page_rotation_deg": page_rotation_deg,
    }
    if "page_rotation_deg" not in meta:
        meta["page_rotation_deg"] = page_rotation_deg
    svg_path = job_dir / "vector.svg"
    vector_svg = svg_path.read_text(encoding="utf-8") if svg_path.exists() else ""
    previews = preview_payload.get("previews") or {}
    ocr_tokens = preview_payload.get("ocr_tokens") or None
    if crop_box is None:
        crop_box = _normalize_crop_box(preview_payload.get("crop_box"))

    img_bytes, media_type, w, h = render_fullres_layer(
        layer_clean,
        raw_bytes=raw_bytes,
        filename=filename,
        content_type=_EXT_TO_MIME.get(orig_path.suffix.lower()),
        schematic=schematic,
        meta=meta,
        vector_svg=vector_svg,
        previews=previews,
        crop_box=crop_box,
        ocr_tokens=ocr_tokens,
    )

    if media_type in ("image/png", "image/jpeg"):
        out_ext = ".jpg" if media_type == "image/jpeg" else ".png"
        cache_file = cache_dir / f"{layer_clean}{out_ext}"
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_dir / f".{layer_clean}.{secrets.token_hex(4)}.tmp"
            tmp_file.write_bytes(img_bytes)
            tmp_file.replace(cache_file)
        except OSError:
            pass

    return img_bytes, media_type, w, h


# ---------------------------------------------------------------------------
# Bounded Temp-Disk LRU Asset Cache (Workbench `/api/assets/{asset_id}/{layer}`)
# ---------------------------------------------------------------------------

@dataclass
class _AssetSession:
    asset_id: str
    session_dir: Path
    original_path: Path
    filename: str
    content_type: Optional[str]
    schematic: Dict[str, Any]
    meta: Dict[str, Any]
    vector_svg: str
    previews: Dict[str, str]
    crop_box: Optional[Tuple[float, float, float, float]] = None
    rendered_layers: Dict[str, Tuple[Path, str, int, int]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


class FullResAssetCache:
    """
    Thread-safe bounded LRU cache backing `/api/assets/{asset_id}/{layer}` for
    Workbench `/api/extract` and `/api/samples/{id}/load` sessions.

    Stores original bytes and lazily rendered full-scale PNGs in a dedicated temp
    directory so Python heap stays small even with multiple 65MP schematics.
    """

    def __init__(self, max_sessions: int = 16, base_dir: Optional[Path] = None) -> None:
        self.max_sessions = max(2, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _AssetSession]" = OrderedDict()
        if base_dir is not None:
            self._base_dir: Optional[Path] = Path(base_dir)
            self._base_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Lazily allocate temp dir on first session registration so server cold start
            # performs zero filesystem mutations.
            self._base_dir = None

    @property
    def base_dir(self) -> Path:
        if self._base_dir is None:
            with self._lock:
                if self._base_dir is None:
                    self._base_dir = Path(tempfile.mkdtemp(prefix="retroschem_fullres_"))
        return self._base_dir

    def register_session(
        self,
        *,
        raw_bytes: bytes,
        filename: str,
        content_type: Optional[str],
        schematic: Dict[str, Any],
        meta: Dict[str, Any],
        vector_svg: str = "",
        previews: Optional[Dict[str, str]] = None,
        crop_box: Optional[Sequence[Any]] = None,
    ) -> str:
        asset_id = secrets.token_hex(8)
        sess_dir = self.base_dir / asset_id
        sess_dir.mkdir(parents=True, exist_ok=True)
        ext = Path(filename or "").suffix.lower()
        if ext not in _EXT_TO_MIME:
            ext = ".png"
        orig_path = sess_dir / f"original{ext}"
        orig_path.write_bytes(raw_bytes)

        session = _AssetSession(
            asset_id=asset_id,
            session_dir=sess_dir,
            original_path=orig_path,
            filename=filename or f"schematic{ext}",
            content_type=content_type,
            schematic=schematic,
            meta=dict(meta or {}),
            vector_svg=vector_svg or "",
            previews=dict(previews or {}),
            crop_box=_normalize_crop_box(crop_box),
        )

        evicted: List[_AssetSession] = []
        with self._lock:
            self._sessions[asset_id] = session
            self._sessions.move_to_end(asset_id)
            while len(self._sessions) > self.max_sessions:
                _, old = self._sessions.popitem(last=False)
                evicted.append(old)

        for old in evicted:
            shutil.rmtree(old.session_dir, ignore_errors=True)

        return asset_id

    @staticmethod
    def build_preview_urls(asset_id: str) -> Dict[str, str]:
        return build_asset_preview_urls(asset_id)

    def get_layer(self, asset_id: str, layer: str) -> Tuple[bytes, str, int, int]:
        layer_clean = layer.strip().lower()
        if layer_clean not in VALID_LAYERS:
            raise ValueError(f"Unsupported visualization layer: {layer!r}")

        with self._lock:
            session = self._sessions.get(asset_id)
            if session is None:
                raise KeyError(f"Asset session not found: {asset_id}")
            self._sessions.move_to_end(asset_id)

        with session.lock:
            cached = session.rendered_layers.get(layer_clean)
            if cached is not None:
                path, media_type, w, h = cached
                if path.exists():
                    return path.read_bytes(), media_type, w, h

            raw_bytes = session.original_path.read_bytes()
            is_cropped = bool(session.crop_box is not None or session.meta.get("cropped"))
            page_rotation_deg = int(session.meta.get("page_rotation_deg") or 0) % 360

            if layer_clean == "original" and not is_cropped and page_rotation_deg == 0:
                pt = _inspect_raw_passthrough(raw_bytes, session.filename, session.content_type)
                if pt is not None:
                    data, media_type, w, h = pt
                    session.rendered_layers[layer_clean] = (session.original_path, media_type, w, h)
                    return data, media_type, w, h

            img_bytes, media_type, w, h = render_fullres_layer(
                layer_clean,
                raw_bytes=raw_bytes,
                filename=session.filename,
                content_type=session.content_type,
                schematic=session.schematic,
                meta=session.meta,
                vector_svg=session.vector_svg,
                previews=session.previews,
                crop_box=session.crop_box,
            )

            out_ext = ".jpg" if media_type == "image/jpeg" else ".png"
            out_path = session.session_dir / f"layer_{layer_clean}{out_ext}"
            out_path.write_bytes(img_bytes)
            session.rendered_layers[layer_clean] = (out_path, media_type, w, h)
            return img_bytes, media_type, w, h
