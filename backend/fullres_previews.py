"""
Full-Native-Resolution Preview & Diagnostic Layer Engine for RetroSchem.

Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews & Diagnostic Layers.

Serves 100% native-resolution schematic images and diagnostic inspection layers
(`original`, `preprocessed`, `vectors`, `wires`, `detections`, `layer_background`,
`layer_text`, `layer_text_removed`, `layer_components`, `layer_lines`) with ZERO
2400px downscaling across Storefront (`/api/jobs/{job_id}/image/{layer}`) and
Workbench (`/api/assets/{asset_id}/{layer}`) views.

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

import io
import json
import re
import secrets
import shutil
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple
import logging

from .common.image_headers import (
    decode_data_url_bytes,
    parse_jpeg_dimensions,
    parse_png_dimensions,
    read_image_dimensions_header,
)

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    import numpy as np


def _get_cv2():
    """Lazily import OpenCV (`cv2`) to keep module cold-start lightweight.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: None.
    Outputs: Imported `cv2` module object.
    """
    import cv2

    return cv2


def _get_np():
    """Lazily import NumPy (`numpy`) to defer heavy numerical imports until rendering.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: None.
    Outputs: Imported `numpy` module object.
    """
    import numpy as np

    return np


def _get_pil_image():
    """Lazily import Pillow's `Image` module and raise its pixel limit for large scans.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: None.
    Outputs: Imported `PIL.Image` module with `MAX_IMAGE_PIXELS` raised to at least 300M.
    """
    from PIL import Image

    # Support ultra-high-resolution vintage service-manual scans (e.g. 10200x13200 = 134.6 MP)
    # without triggering Pillow DecompressionBombWarning.
    if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS < 300_000_000:
        Image.MAX_IMAGE_PIXELS = 300_000_000
    return Image


def _get_overlay_draw():
    """Lazily import shared OpenCV overlay drawing primitives for diagnostic rendering.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: None.
    Outputs: Imported `backend.recognition.report.overlay_draw` module object.
    """
    from backend.recognition.report import overlay_draw

    return overlay_draw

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
    """Build canonical full-resolution HTTP URLs for every Storefront job layer.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `job_id` (str) persistent Storefront job identifier.
    Outputs: Dict mapping each layer name in `VALID_LAYERS` to `/api/jobs/{job_id}/image/{layer}`.
    """
    return {layer: f"/api/jobs/{job_id}/image/{layer}" for layer in VALID_LAYERS}


def build_asset_preview_urls(asset_id: str) -> Dict[str, str]:
    """Build canonical full-resolution HTTP URLs for every Workbench asset layer.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `asset_id` (str) ephemeral Workbench asset cache session identifier.
    Outputs: Dict mapping each layer name in `VALID_LAYERS` to `/api/assets/{asset_id}/{layer}`.
    """
    return {layer: f"/api/assets/{asset_id}/{layer}" for layer in VALID_LAYERS}


def _normalize_crop_box(
    crop_box: Optional[Sequence[Any]],
) -> Optional[Tuple[float, float, float, float]]:
    """Validate and convert a raw 4-element normalized ROI crop box to floats.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `crop_box` optional sequence `(cx, cy, cw, ch)` in normalized `[0, 1]` coordinates.
    Outputs: Validated `(cx, cy, cw, ch)` float tuple when `cw > 0.02` and `ch > 0.02`, else `None`.
    """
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
    """Slice a native-resolution BGR image to the requested normalized ROI crop box.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `bgr` `(H, W, 3)` uint8 BGR image; `crop_box` optional `(cx, cy, cw, ch)` in `[0, 1]`.
    Outputs: Cropped contiguous `(H', W', 3)` uint8 BGR copy, or the original array if `crop_box` is `None`.
    """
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
    """Rotate a native-resolution BGR image CCW by 0, 90, 180, or 270 degrees.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `bgr` `(H, W, 3)` uint8 BGR image; `page_rotation_deg` (int) CCW rotation angle in degrees.
    Outputs: Rotated uint8 BGR image matching the recognition pipeline page orientation.
    """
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
    """Decode raw schematic image bytes at native resolution into an opaque OpenCV BGR array.

    Uses OpenCV decoding for non-GIF rasters and falls back to Pillow (picking the highest-contrast
    frame up to 5 frames for animated GIFs), compositing alpha channels over white before applying
    optional ROI cropping and CCW page rotation.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `raw_bytes` (bytes) encoded image; optional `crop_box` `(cx, cy, cw, ch)`; `page_rotation_deg` (int).
    Outputs: Decoded `(H, W, 3)` uint8 BGR NumPy array at full native resolution.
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
    """Convert a native-resolution BGR schematic to bright-background grayscale.

    Inverts dark-background blueprints automatically when the subsampled median intensity is below 115.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `bgr` `(H, W, 3)` uint8 BGR image array.
    Outputs: `(H, W)` uint8 grayscale image normalized to dark ink on light paper.
    """
    cv2 = _get_cv2()
    np = _get_np()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.median(gray[::4, ::4])) < 115.0:
        gray = 255 - gray
    return gray


def _encode_bgr_jpeg(bgr: np.ndarray, quality: int = 94) -> bytes:
    """Encode a BGR NumPy array into JPEG bytes at the requested quality level.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `bgr` `(H, W, 3)` uint8 BGR image; `quality` (int) JPEG quality factor (default 94).
    Outputs: Encoded JPEG `bytes`; raises `RuntimeError` if OpenCV encoding fails.
    """
    cv2 = _get_cv2()
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode full-resolution JPEG image")
    return buf.tobytes()


def _parse_image_dimensions(img_bytes: bytes) -> Optional[Tuple[int, int]]:
    """Extract `(width, height)` from image header bytes without decoding full pixel buffers.

    Checks fast PNG IHDR and JPEG SOF parsers first, falling back to Pillow header inspection.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `img_bytes` (bytes) raw encoded image payload.
    Outputs: `(width, height)` integer tuple, or `None` if unrecognized or corrupt.
    """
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
    """Encode a full-color BGR NumPy array into lossless PNG bytes via OpenCV.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `bgr` `(H, W, 3)` uint8 BGR image; `compress_level` (int) zlib compression level 0..9.
    Outputs: Encoded PNG `bytes`; raises `RuntimeError` if OpenCV encoding fails.
    """
    cv2 = _get_cv2()
    ok, buf = cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, compress_level])
    if not ok:
        raise RuntimeError("Failed to encode full-resolution PNG image")
    return buf.tobytes()


def _encode_palette_png(index_map: np.ndarray, rgb_palette: Sequence[Tuple[int, int, int]]) -> bytes:
    """Encode a uint8 palette-index image into a compact lossless 8-bit indexed PNG via Pillow.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `index_map` `(H, W)` uint8 index array; `rgb_palette` sequence of `(r, g, b)` tuples.
    Outputs: Encoded lossless palette PNG `bytes`.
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
    """Check whether raw image bytes can be served verbatim without decoding or re-encoding.

    Accepts PNG, JPEG, WebP, or single-frame opaque GIF files after inspecting header dimensions.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `raw_bytes` (bytes) uploaded image; `filename` (str); `content_type` optional MIME type.
    Outputs: `(raw_bytes, media_type, width, height)` if safe for direct passthrough, else `None`.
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
    """Container of vector primitives parsed from RetroSchem `vector_svg` scaled to native pixels.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    """

    wire_lines: List[Tuple[float, float, float, float]] = field(default_factory=list)
    symbol_lines: List[Tuple[float, float, float, float]] = field(default_factory=list)
    rects: List[Tuple[float, float, float, float, str]] = field(default_factory=list)
    junctions: List[Tuple[float, float]] = field(default_factory=list)
    circles: List[Tuple[float, float, float, bool]] = field(default_factory=list)
    polylines: List[List[Tuple[float, float]]] = field(default_factory=list)
    polygons: List[List[Tuple[float, float]]] = field(default_factory=list)


def _parse_svg_points(pts_str: str, sx: float, sy: float) -> List[Tuple[float, float]]:
    """Parse an SVG `points` attribute string into scaled `(x, y)` coordinate tuples.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `pts_str` (str) whitespace-separated `x,y` pairs; `sx`, `sy` (float) axis scale factors.
    Outputs: List of scaled `(x, y)` float tuples, silently skipping malformed tokens.
    """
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
    """Parse RetroSchem `vector_svg` geometry tags and scale them to native pixel dimensions.

    Classifies lines into wire vs. symbol strokes, extracts rectangles, junctions, circles,
    polylines, and polygons using the SVG `viewBox` scale ratio.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `vector_svg` (str) SVG markup; `target_w`, `target_h` (int) native image dimensions.
    Outputs: Populated `_ParsedSvgPrimitives` dataclass in native pixel coordinates.
    """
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
    """Derive orthogonal non-connecting wire crossing points via chunked NumPy intersection tests.

    Finds interior horizontal-by-vertical intersections among traced wire segments, then filters
    out hits near junction dots or inside component bounding boxes and deduplicates within 12 px.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `wire_lines` `(x1, y1, x2, y2)` segments; `junctions` `(x, y)` dots; `comp_bboxes` `(x, y, w, h)` boxes.
    Outputs: Deduplicated list of `(x, y)` integer crossing coordinates in native pixel space.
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


def _find_catalog_entry(meta: Dict[str, Any], layer_id: str) -> Optional[Dict[str, Any]]:
    """Look up a layer catalog entry by `layer_id` inside recognition metadata.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `meta` (dict) recognition metadata containing optional `layers.catalog`; `layer_id` (str).
    Outputs: Matching layer catalog entry dict, or `None` if absent.
    """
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


def _resolve_ocr_tokens(
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Resolve valid OCR token dicts from explicit tokens or fallback `layer_text` catalog metadata.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `meta` (dict) recognition metadata; `ocr_tokens` optional sequence of OCR token dicts.
    Outputs: Filtered list of OCR token dicts ready for text overlay or masking.
    """
    tokens = [t for t in (ocr_tokens or ()) if isinstance(t, dict)]
    if not tokens:
        cat_txt = _find_catalog_entry(meta, "layer_text")
        if cat_txt is not None:
            tokens = [t for t in (cat_txt.get("items") or ()) if isinstance(t, dict)]
    return tokens


def _render_preprocessed_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
) -> bytes:
    """Render the full-resolution blueprint-phosphor binarized view with excluded-block outlines.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 grayscale schematic; `meta` (dict) with optional `non_circuit_blocks`.
    Outputs: Indexed palette PNG `bytes` at native `(W, H)` resolution.
    """
    cv2 = _get_cv2()
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    idx = od.binarize_to_index(gray)
    s = od.compute_fullres_scale(w, h)
    thick = max(2, min(5, int(round(1.2 * s))))
    for blk in meta.get("non_circuit_blocks") or []:
        if isinstance(blk, (list, tuple)) and len(blk) == 4:
            bx0, by0, bx1, by1 = (int(round(float(v))) for v in blk)
            cv2.rectangle(idx, (bx0, by0), (bx1, by1), 2, thick, cv2.LINE_8)
    return _encode_palette_png(idx, od.PALETTE_PREPROCESSED)


def _render_vectors_fullres(
    orig_w: int,
    orig_h: int,
    prims: _ParsedSvgPrimitives,
    components: Sequence[Dict[str, Any]],
) -> bytes:
    """Render full-resolution vector decomposition primitives onto a blank palette canvas.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `orig_w`, `orig_h` (int) native dimensions; `prims` (`_ParsedSvgPrimitives`); `components` dicts.
    Outputs: Indexed palette PNG `bytes` depicting wires, symbols, polygons, rects, and junctions.
    """
    np = _get_np()
    od = _get_overlay_draw()
    idx = np.zeros((orig_h, orig_w), dtype=np.uint8)
    s = od.compute_fullres_scale(orig_w, orig_h)
    od.draw_vector_primitives_index(
        idx,
        wire_lines=prims.wire_lines,
        symbol_lines=prims.symbol_lines,
        polylines=prims.polylines,
        circles=prims.circles,
        polygons=prims.polygons,
        rects=prims.rects,
        components=components,
        junctions=prims.junctions,
        wire_t=max(2, min(4, int(round(1.0 * s)))),
        rect_t=max(2, min(4, int(round(1.0 * s)))),
        junc_r=max(4, min(10, int(round(2.5 * s)))),
    )
    return _encode_palette_png(idx, od.PALETTE_VECTORS)


def _render_wires_or_lines_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    *,
    meta: Optional[Dict[str, Any]] = None,
    include_external_ports: bool = False,
) -> bytes:
    """Render either the Wire Graph (`wires`) or Layer 4 (`layer_lines`) palette PNG at native scale.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `prims` (`_ParsedSvgPrimitives`); `crossings` `(x, y)` list; optional `meta` and `include_external_ports` flag.
    Outputs: Indexed palette PNG `bytes` with traced wires, junctions, crossings, and optional ports.
    """
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    idx = od.binarize_to_index(gray)
    s = od.compute_fullres_scale(w, h)
    sx, sy = od.compute_coord_scale(meta, w, h) if (include_external_ports and meta is not None) else (1.0, 1.0)
    od.draw_wires_and_topology_index(
        idx,
        prims.wire_lines,
        prims.junctions,
        crossings,
        wire_t=max(2, min(5, int(round(1.15 * s)))),
        junc_r=max(5, min(12, int(round(2.8 * s)))),
        cross_sz=max(10, min(28, int(round(6.5 * s)))),
        cross_t=max(2, min(5, int(round(1.1 * s)))),
        external_ports=(meta.get("external_ports") if (include_external_ports and meta is not None) else None),
        port_sx=sx,
        port_sy=sy,
        port_sq_sz=max(12, min(28, int(round(6.0 * s)))),
    )
    return _encode_palette_png(idx, od.PALETTE_LINES if include_external_ports else od.PALETTE_WIRES)


def _render_wires_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
) -> bytes:
    """Render the full-resolution Wire Graph overlay without external-port squares.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `prims` (`_ParsedSvgPrimitives`); `crossings` `(x, y)` list.
    Outputs: Indexed palette PNG `bytes` showing wires, green junctions, and red crossings.
    """
    return _render_wires_or_lines_fullres(gray, prims, crossings, include_external_ports=False)


def _render_detections_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    components: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
) -> bytes:
    """Render the full-resolution AI Detections & Pins overlay onto native grayscale pixels.

    Draws wire segments, junction dots, crossing markers, component bounding boxes, pin keypoints,
    numbered IC pins, polarity plus-marks, and detected module frames scaled to native resolution.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `prims`; `crossings`; `components` dicts; `meta` dict.
    Outputs: Full-color lossless PNG `bytes` at native `(W, H)` resolution.
    """
    cv2 = _get_cv2()
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    det_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = od.compute_fullres_scale(w, h)
    ann_sx, ann_sy = od.compute_coord_scale(meta, w, h)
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
    pr_plus = max(6, min(14, int(round(3.0 * s))))

    od.draw_wire_segments(det_vis, prims.wire_lines, color_bgr=od.DET_WIRE_BGR, thickness=wire_t, line_type=cv2.LINE_AA)
    od.draw_junctions(det_vis, prims.junctions, kind="dot", radius=junc_r, dot_bgr=od.JUNC_DET_BGR)
    od.draw_crossings(
        det_vis,
        crossings,
        color_bgr=od.CROSSING_DET_BGR,
        marker_size=cross_sz,
        thickness=cross_t,
        circle_radius=cross_r,
        circle_thickness=max(1, cross_t - 1),
    )
    od.draw_detection_elements(
        det_vis,
        components,
        ann_sx=ann_sx,
        ann_sy=ann_sy,
        box_thickness=box_t,
        pin_radius=pin_r,
        ic_pin_radius=pin_r,
        font_scale=lbl_scale,
        label_thickness=lbl_t,
        halo=True,
        show_confidence=False,
        ic_font_scale=pin_lbl_scale,
        ic_offset_scale=s,
        ic_label_bgr=(210, 40, 195),
        label_pad_y=max(5, int(round(2.5 * s))),
        plus_kwargs={
            "radius": pr_plus,
            "border_thickness": max(1, box_t // 2),
            "cross_thickness": max(1, lbl_t),
            "show_label": False,
        },
    )
    od.draw_module_frames(
        det_vis,
        meta.get("detected_modules") or (),
        thickness=max(2, min(4, int(round(0.85 * s)))),
        font_scale=min(1.2, max(0.45, 0.28 * s)),
        label_thickness=max(1, min(3, int(round(0.65 * s)))),
    )
    return _encode_bgr_png(det_vis, compress_level=1)


def _render_layer_background_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
) -> bytes:
    """Render full-resolution Layer 1 (Background & Dotted Outlines) as an indexed palette PNG.

    Draws clean ink, dashed/dotted outline tracks from the background catalog, and hatched
    excluded non-circuit blocks scaled to native image resolution.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `meta` (dict) with `non_circuit_blocks` and layer catalog.
    Outputs: Indexed palette PNG `bytes` at native `(W, H)` resolution.
    """
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    idx = od.binarize_to_index(gray)

    s = od.compute_fullres_scale(w, h)
    sx, sy = od.compute_coord_scale(meta, w, h)
    thick = max(2, min(6, int(round(1.5 * s))))
    dash_t = max(2, min(5, int(round(1.3 * s))))

    blocks: List[Tuple[int, int, int, int]] = []
    for blk in meta.get("non_circuit_blocks") or []:
        if isinstance(blk, (list, tuple)) and len(blk) == 4:
            bx0, by0, bx1, by1 = (int(round(float(v))) for v in blk)
            blocks.append((bx0, by0, bx1, by1))

    cat_bg = _find_catalog_entry(meta, "layer_background")
    if cat_bg is not None:
        blocks.extend(
            od.draw_dashed_outline_tracks_index(
                idx,
                cat_bg.get("items") or (),
                sx=sx,
                sy=sy,
                track_index=2,
                thickness=dash_t,
            )
        )

    od.draw_excluded_blocks_index(idx, blocks, thickness=thick, hatch_step=max(48, int(round(36 * s))))
    return _encode_palette_png(idx, od.PALETTE_BACKGROUND)


def _render_layer_text_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """Render full-resolution Layer 2 (Text & OCR Labels) onto native grayscale pixels.

    Draws category-colored OCR token bounding boxes and labels (capped when over 2,500 tokens).

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `meta` (dict); optional `ocr_tokens` sequence of dicts.
    Outputs: Full-color lossless PNG `bytes` at native `(W, H)` resolution.
    """
    cv2 = _get_cv2()
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    vis_txt = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = od.compute_fullres_scale(w, h)
    sx, sy = od.compute_coord_scale(meta, w, h)
    tokens = _resolve_ocr_tokens(meta, ocr_tokens)
    od.draw_ocr_token_overlay(
        vis_txt,
        tokens,
        sx=sx,
        sy=sy,
        box_thickness=max(2, min(4, int(round(0.95 * s)))),
        draw_labels=(len(tokens) <= 2500),
        font_scale=min(0.76, max(0.38, 0.18 * s)),
        label_thickness=max(1, min(2, int(round(0.5 * s)))),
        halo=True,
        default_color=(160, 100, 230),
        label_pad_y=max(4, int(round(2.0 * s))),
        min_box_px=2,
    )
    return _encode_bgr_png(vis_txt, compress_level=1)


def _render_layer_text_removed_fullres(
    gray: np.ndarray,
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """Render the full-resolution clean text-masked schematic with OCR boxes erased to white.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `meta` (dict); optional `ocr_tokens` sequence of dicts.
    Outputs: Lossless PNG `bytes` showing the text-free grayscale canvas used by symbol detection.
    """
    cv2 = _get_cv2()
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    vis_clean = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    sx, sy = od.compute_coord_scale(meta, w, h)
    od.mask_text_boxes(vis_clean, _resolve_ocr_tokens(meta, ocr_tokens), sx=sx, sy=sy)
    return _encode_bgr_png(vis_clean, compress_level=1)


def _render_layer_components_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    components: Sequence[Dict[str, Any]],
    meta: Dict[str, Any],
    ocr_tokens: Optional[Sequence[Dict[str, Any]]] = None,
) -> bytes:
    """Render full-resolution Layer 3 (Components, Polarity & Topology) on text-masked pixels.

    Masks OCR text regions, then overlays component bounding boxes, pin keypoints, deduplicated
    capacitor polarity `+` marks, dot/T junctions, crossings, and external ports.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `prims`; `crossings`; `components`; `meta`; optional `ocr_tokens`.
    Outputs: Full-color lossless PNG `bytes` at native `(W, H)` resolution.
    """
    cv2 = _get_cv2()
    od = _get_overlay_draw()
    h, w = gray.shape[:2]
    vis_comp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    s = od.compute_fullres_scale(w, h)
    sx, sy = od.compute_coord_scale(meta, w, h)
    box_t = max(2, min(5, int(round(1.1 * s))))
    pin_r = max(3, min(7, int(round(1.5 * s))))
    junc_r = max(5, min(11, int(round(2.4 * s))))
    cross_sz = max(10, min(24, int(round(5.2 * s))))
    cross_t = max(2, min(4, int(round(0.95 * s))))
    lbl_scale = min(0.78, max(0.40, 0.19 * s))
    lbl_t = max(1, min(2, int(round(0.55 * s))))
    pr_plus = max(7, min(15, int(round(3.2 * s))))

    od.mask_text_boxes(vis_comp, _resolve_ocr_tokens(meta, ocr_tokens), sx=sx, sy=sy)

    seen_plus, deferred_plus = od.draw_component_layer_elements(
        vis_comp,
        components,
        ann_sx=sx,
        ann_sy=sy,
        box_thickness=box_t,
        pin_radius=pin_r,
        font_scale=lbl_scale,
        label_thickness=lbl_t,
        halo=True,
        label_pad_y=max(5, int(round(2.5 * s))),
        draw_plus_inline=False,
    )

    cat_comp = _find_catalog_entry(meta, "layer_components")
    cat_items = (cat_comp.get("items") or {}) if isinstance(cat_comp, dict) else {}
    cat_plus = (cat_items.get("plus_marks") or []) if isinstance(cat_items, dict) else []
    od.draw_plus_marks(
        vis_comp,
        [*deferred_plus, *cat_plus],
        drawn_plus=seen_plus,
        sx=sx,
        sy=sy,
        radius=pr_plus,
        border_thickness=max(1, box_t // 2),
        cross_thickness=max(2, lbl_t),
        font_scale=lbl_scale * 0.85,
        label_thickness=lbl_t,
        dedup_radius_px=10,
    )

    cat_juncs = cat_items.get("junctions") if isinstance(cat_items, dict) else None
    if isinstance(cat_juncs, list) and cat_juncs:
        od.draw_junctions(
            vis_comp,
            cat_juncs,
            sx=sx,
            sy=sy,
            kind="auto",
            radius=junc_r,
            marker_size=max(10, junc_r * 2),
            marker_thickness=max(2, cross_t),
        )
    else:
        od.draw_junctions(vis_comp, prims.junctions, kind="dot", radius=junc_r)

    cat_cross = cat_items.get("crossings") if isinstance(cat_items, dict) else None
    if isinstance(cat_cross, list) and cat_cross:
        od.draw_crossings(vis_comp, cat_cross, sx=sx, sy=sy, marker_size=cross_sz, thickness=cross_t)
    else:
        od.draw_crossings(vis_comp, crossings, marker_size=cross_sz, thickness=cross_t)

    ext_ports = (cat_items.get("external_ports") if isinstance(cat_items, dict) else None) or meta.get("external_ports") or []
    od.draw_external_ports(
        vis_comp,
        ext_ports,
        sx=sx,
        sy=sy,
        style="square",
        square_size=max(12, min(26, int(round(6.0 * s)))),
        thickness=max(2, cross_t),
        draw_labels=True,
        font_scale=lbl_scale * 0.9,
        label_thickness=lbl_t,
        halo=True,
    )
    return _encode_bgr_png(vis_comp, compress_level=1)


def _render_layer_lines_fullres(
    gray: np.ndarray,
    prims: _ParsedSvgPrimitives,
    crossings: Sequence[Tuple[int, int]],
    meta: Dict[str, Any],
) -> bytes:
    """Render full-resolution Layer 4 (Connected Wire Lines & Nets) including external ports.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `gray` `(H, W)` uint8 schematic; `prims` (`_ParsedSvgPrimitives`); `crossings`; `meta` dict.
    Outputs: Indexed palette PNG `bytes` with wires, junctions, crossings, and external port markers.
    """
    return _render_wires_or_lines_fullres(gray, prims, crossings, meta=meta, include_external_ports=True)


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
    """Produce a 100% native-resolution image payload for any requested diagnostic layer.

    Uses zero-copy raw passthrough for uncropped/unrotated `original` uploads, reuses existing
    native-scale previews for small/medium sheets, and lazily renders full-scale PNG/JPEG layers
    for large tiled schematics.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `layer` name in `VALID_LAYERS`; `raw_bytes`; `filename`; optional `content_type`, `schematic`, `meta`, `vector_svg`, `previews`, `crop_box`, `ocr_tokens`.
    Outputs: Tuple `(image_bytes, media_type, width, height)`; raises `ValueError` for unknown layers.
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
    """Locate the stored original schematic image file inside a persistent Storefront job directory.

    Checks manifest `files.original`, extension-matched `original.<ext>`, globbed `original.*`,
    and `training_input.png` fallback in priority order.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `job_dir` (`Path`); `filename` (str) uploaded filename; `manifest` (dict) job metadata.
    Outputs: Existing `Path` to the original image; raises `FileNotFoundError` if none exists.
    """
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
    """Resolve, render on demand, and atomically disk-cache a native-resolution Storefront job layer.

    Uses zero-copy passthrough for uncropped/unrotated `original`, serves cached PNG/JPEG files
    from `job_dir/fullres_cache/`, or reconstructs the layer from persisted job artifacts.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    Inputs: `job_dir` (`Path`) job directory; `filename` (str); `layer` (str) in `VALID_LAYERS`.
    Outputs: `(image_bytes, media_type, width, height)` tuple; writes disk cache atomically on miss.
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
    """In-memory descriptor for one ephemeral Workbench full-resolution asset cache session.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
    """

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
    """Thread-safe bounded temp-disk LRU cache backing Workbench `/api/assets/{asset_id}/{layer}` routes.

    Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.

    Stores original bytes and lazily rendered full-scale PNG/JPEG files in a dedicated temp
    directory so Python heap stays small even with multiple high-megapixel schematics.
    """

    def __init__(self, max_sessions: int = 16, base_dir: Optional[Path] = None) -> None:
        """Initialize the bounded LRU asset cache with optional explicit backing directory.

        Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
        Inputs: `max_sessions` (int, clamped >= 2) LRU capacity; optional `base_dir` (`Path`).
        Outputs: Initializes cache state; creates `base_dir` eagerly only when explicitly supplied.
        """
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
        """Return the cache root directory, lazily creating a temporary directory on first access.

        Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
        Inputs: None.
        Outputs: `Path` to the existing cache root directory on disk.
        """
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
        """Persist a new Workbench upload into the temp-disk LRU cache and evict oldest overflow.

        Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
        Inputs: `raw_bytes`, `filename`, `content_type`, `schematic`, `meta`, and optional `vector_svg`, `previews`, `crop_box`.
        Outputs: Newly generated 16-hex-char `asset_id` string; writes original bytes to disk and removes evicted dirs.
        """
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
        """Delegate to `build_asset_preview_urls` to build full-resolution URLs for a cached asset.

        Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
        Inputs: `asset_id` (str) cache session identifier.
        Outputs: Dict mapping each layer name in `VALID_LAYERS` to its Workbench HTTP endpoint.
        """
        return build_asset_preview_urls(asset_id)

    def get_layer(self, asset_id: str, layer: str) -> Tuple[bytes, str, int, int]:
        """Fetch or lazily render and cache a native-resolution layer for an active asset session.

        Algorithm stage: Stage 8: Circuit Domain / Full-Resolution Debug Previews.
        Inputs: `asset_id` (str) registered session ID; `layer` (str) layer name in `VALID_LAYERS`.
        Outputs: `(image_bytes, media_type, width, height)` tuple; raises `ValueError` or `KeyError` on invalid layer/ID.
        """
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
