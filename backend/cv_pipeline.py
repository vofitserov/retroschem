"""
100% Local Offline Hybrid Vision + Vector Circuit Decomposition, Graph Wire Tracer & OCR Pipeline.

Stages:
  Preprocess : GIF/PNG/JPG decoding (palette-indexed, transparent, multi-frame),
               optional normalized ROI crop, crease-normalized binarization,
               halftone stipple-band suppression, stroke-preserving despeckle,
               and Hough auto-deskew.
  Stage 4a   : Local offline pure-ONNX schematic OCR token extraction (`extract_ocr_tokens`)
               and safe symbol/wire-preserving text masking (`no_text_bin`).
  Stage 1    : Raster-to-vector decomposition (`vectorize_schematic`) producing
               a complete `VectorGraph` (orthogonal wires, LSD+skeleton symbol
               segments, traced polylines, circular arcs, circles, rects,
               triangles, border segments, and electrical junctions).
  Stage 2+3  : Optional local ONNX YOLOv11n-pose symbol + pin-keypoint + junction +
               crossing detection (`VisionDetector`) fused cleanly with deterministic
               magnetic/RF (`detect_magnetic_and_antenna_elements`) and pure vector
               (`classify_vector_elements`) detectors via `fuse_vision_and_vector`.
  Stage 4b   : Joint weighted global OCR annotation (`annotate_elements_with_ocr`)
               assigning schematic RefDes, SPICE values, and semiconductor/IC
               part numbers (including shared multi-device legends).
  Stage 5    : Deterministic crossing-aware planar wire graph connectivity tracer
               (`graph_tracer.trace_and_project_schematic_topology`) and
               topology-preserving LTspice 16-unit grid projection.
"""

from __future__ import annotations

import base64
import io
import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

# Support ultra-high-resolution vintage service-manual scans (e.g. 10200x13200 = 134.6 MP)
# without triggering Pillow DecompressionBombWarning.
if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS < 300_000_000:
    Image.MAX_IMAGE_PIXELS = 300_000_000

from .models import (
    CVOptions,
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    TextNoteModel,
    WireModel,
)
from .vector_decomp.element_classifier import classify_vector_elements
from .vector_decomp.external_ports import detect_external_edge_ports
from .vector_decomp.graph_tracer import (
    GraphTraceResult,
    build_grid_aligned_ic_geometry,
    trace_and_project_schematic_topology,
)
from .vector_decomp.ic_pin_extractor import (
    bind_traced_nets_to_ic_pins,
    enrich_ic_elements_with_pins,
)
from .vector_decomp.layers import render_layer_previews, run_layered_decomposition
from .vector_decomp.magnetic_detector import detect_magnetic_and_antenna_elements
from .vector_decomp.ocr_annotator import annotate_elements_with_ocr, extract_ocr_tokens
from .vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph
from .vector_decomp.vectorizer import render_vector_preview, vectorize_schematic
from .vintage_library import (
    SYMBOL_LIBRARY,
    VINTAGE_MODELS,
    get_world_pins,
    normalize_vintage_value,
    snap_to_grid,
    transform_point,
)

try:
    from .vision_model.detector import get_detector as _get_vision_detector
    from .vision_model.schema import VisionResult
except Exception:  # pragma: no cover - optional vision model package
    _get_vision_detector = None  # type: ignore[assignment]
    VisionResult = Any  # type: ignore[misc, assignment]


def _encode_png_b64(img: np.ndarray) -> str:
    """Encode an OpenCV BGR or grayscale image into a base64 PNG data URL."""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _sniff_image_format(image_bytes: bytes) -> str:
    """Fast O(1) magic-byte image format detector."""
    if image_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    if image_bytes[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if image_bytes[:6] in (b"GIF87a", b"GIF89a"):
        return "GIF"
    if image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "WEBP"
    if image_bytes[:2] == b"BM":
        return "BMP"
    return "UNKNOWN"


def decode_gif_bytes(image_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Decode GIF (including palette-indexed, transparent, or multi-frame GIFs)
    or PNG/JPG/BMP/WEBP fallback into an OpenCV BGR array flattened onto white.

    Uses a fast native OpenCV path for single-frame PNG/JPEG/WEBP/BMP scans so
    100+ MP service manual JPEGs decode in <0.5s with minimal RAM (avoiding
    3+ GB RGBA alpha-composite buffers), while preserving full multi-frame
    transparency flattening via PIL for GIFs and exotic formats.
    """
    sniffed = _sniff_image_format(image_bytes)
    if sniffed in ("JPEG", "PNG", "WEBP", "BMP"):
        arr = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is not None:
            bgr: Optional[np.ndarray] = None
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
                    bgr = np.clip(fg * a + 255.0 * (1.0 - a), 0, 255).astype(np.uint8)
            if bgr is not None:
                orig_h, orig_w = bgr.shape[:2]
                return bgr, {
                    "format": sniffed,
                    "frames": 1,
                    "selected_frame": 0,
                    "orig_width": int(orig_w),
                    "orig_height": int(orig_h),
                }

    with Image.open(io.BytesIO(image_bytes)) as im:
        fmt = im.format or sniffed
        n_frames = getattr(im, "n_frames", 1)
        orig_w, orig_h = im.size
        # Select first frame with actual non-blank visual content
        chosen_frame = 0
        best_rgb = None
        best_std = -1.0
        for idx in range(min(n_frames, 5)):
            im.seek(idx)
            if n_frames == 1 and im.mode in ("RGB", "L"):
                arr = np.asarray(im.convert("RGB"))
                best_rgb = arr
                chosen_frame = 0
                break
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            comp = Image.alpha_composite(bg, rgba).convert("RGB")
            arr = np.asarray(comp)
            # Strided std avoids allocating a full float64 copy on huge sheets
            step = max(1, max(arr.shape[0], arr.shape[1]) // 1024)
            cur_std = float(np.std(arr[::step, ::step]))
            if best_rgb is None or cur_std > best_std:
                best_rgb = arr
                best_std = cur_std
                chosen_frame = idx
                if cur_std > 15.0:
                    break
        assert best_rgb is not None
        bgr = cv2.cvtColor(best_rgb, cv2.COLOR_RGB2BGR)
        meta = {
            "format": fmt,
            "frames": n_frames,
            "selected_frame": chosen_frame,
            "orig_width": int(orig_w),
            "orig_height": int(orig_h),
        }
        return bgr, meta


def rotate_image_ccw(img: np.ndarray, deg: int) -> np.ndarray:
    """Rotate an image counter-clockwise by a multiple of 90 degrees (0, 90, 180, 270)."""
    d = int(deg) % 360
    if d == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if d == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def detect_page_orientation_90(bgr: np.ndarray) -> int:
    """
    Fast (<250ms), high-confidence 90°/180°/270° page orientation detector for large
    scanned schematics (e.g. sideways service-manual foldouts scanned in portrait).

    Uses the native ONNX schematic text detector (`SchematicOCREngine.detect_boxes`)
    on a compact whole-page overview to measure the dominant text axis (horizontal vs
    vertical), then evaluates native full-resolution text-line crops at 0° vs 180°
    in ONE batched `electronics_ocr` call (zero RapidOCR `text_cls`).
    Returns CCW degrees needed to make the page upright (0, 90, 180, or 270).
    Conservatively returns 0 whenever evidence is not overwhelming.
    """
    try:
        from .vector_decomp.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_ocr_crops,
        )
        from .vector_decomp.ocr_annotator import (
            _get_ocr_engine,
            _quick_domain_bonus,
        )

        ocr = _get_ocr_engine()
        if ocr is None or not hasattr(ocr, "detect_boxes") or not is_electronics_ocr_available():
            return 0
    except Exception:
        return 0

    h, w = bgr.shape[:2]
    max_s = max(h, w)
    if max_s < 400:
        return 0

    scale = 1600.0 / float(max_s) if max_s > 1600 else 1.0
    if scale < 1.0:
        small = cv2.resize(
            bgr,
            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = bgr

    sh, sw = small.shape[:2]
    h_weight = 0.0
    v_weight = 0.0
    h_boxes: List[Tuple[float, int, int, int, int, int]] = []
    v_boxes: List[Tuple[float, int, int, int, int, int]] = []

    try:
        dets = ocr.detect_boxes(
            small,
            conf_thresh=0.22,
            include_prose=True,
            snap_boxes=False,
        )
    except Exception:
        return 0
    if not dets:
        return 0
    for d in dets:
        x0, y0, bw, bh = d.bbox
        x0 = max(0, int(x0))
        y0 = max(0, int(y0))
        x1 = min(sw, x0 + int(bw))
        y1 = min(sh, y0 + int(bh))
        bw_i, bh_i = x1 - x0, y1 - y0
        if bw_i < 4 or bh_i < 4:
            continue
        if d.orientation == "H" or bw_i >= 2.0 * bh_i:
            asp = float(bw_i) / float(bh_i)
            if asp >= 1.6:
                w_val = float(bw_i) * min(6.0, asp) * (1.25 if d.is_prose else 1.0)
                h_weight += w_val
                if asp <= 10.0:
                    h_boxes.append((w_val, x0, y0, x1, y1, bh_i))
        elif d.orientation == "V" or bh_i >= 2.0 * bw_i:
            asp = float(bh_i) / float(bw_i)
            if asp >= 1.6:
                w_val = float(bh_i) * min(6.0, asp) * (1.25 if d.is_prose else 1.0)
                v_weight += w_val
                if asp <= 10.0:
                    v_boxes.append((w_val, x0, y0, x1, y1, bw_i))

    # Only rotate 90°/270° when long vertical lines clearly dominate (>= 1.6x horizontal)
    need_90 = (v_weight >= 1.6 * max(1.0, h_weight)) and (len(v_boxes) >= 6)
    pool = v_boxes if need_90 else h_boxes
    if pool:
        med_line_h = float(np.median([p[5] for p in pool]))
        pool = [p for p in pool if p[5] <= max(med_line_h * 1.85, 22.0)]
    chosen = sorted(pool, key=lambda t: t[0], reverse=True)[:32]
    if len(chosen) < 4:
        return 0

    # Extract crisp native-resolution crops for 0° vs 180° electronics_ocr orientation voting
    inv_s = 1.0 / scale
    crops: List[np.ndarray] = []
    for _, x0, y0, x1, y1, _ in chosen:
        nx0 = max(0, int(round(x0 * inv_s)) - 4)
        ny0 = max(0, int(round(y0 * inv_s)) - 4)
        nx1 = min(w, int(round(x1 * inv_s)) + 4)
        ny1 = min(h, int(round(y1 * inv_s)) + 4)
        crop = bgr[ny0:ny1, nx0:nx1]
        if crop.size == 0:
            continue
        if need_90:
            crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
        crops.append(crop)

    n = len(crops)
    if n < 4:
        return 0

    try:
        crops_180 = [cv2.rotate(c, cv2.ROTATE_180) for c in crops]
        preds = recognize_general_ocr_crops(crops + crops_180, strip_borders=True)
    except Exception:
        return 0

    if len(preds) < 2 * n:
        return 0

    _schem_words = re.compile(
        r"(?:SCHEM(?:ATIC)?|DIAGRAM|TRANSIS(?:TOR)?|DIODE|RESISTOR|CAPACITOR|POWER|SUPPLY|TUNER|AMPLIF(?:IER)?|AMP|"
        r"DRIVER|SWITCH|SELECTOR|VOLTAGE|POINT|MODEL|SERIAL|NOTE|CAUTION|SECTION|CIRCUIT|BOARD|CANAD(?:A|IAN)|"
        r"BLOCK|STEREO|MONO|PHONO|TAPE|AUX|SPEAKER|PRE|MAIN|TONE|CONTROL|VOLUME|BALANCE|FILTER|GENERAL|"
        r"MUTING|PROTECT|RELAY|METER|LAMP|FUSE|GROUND|GND|INPUT|OUTPUT|CHASSIS|FRONT|REAR|RECEIVER|"
        r"CONNECTION|CONNECT|TERMINAL|PART|VALUE|TYPE|UNIT|WATT|OHM|VOLT|FREQ|YAMAHA|PIONEER|TOSHIBA)"
    )
    _schem_subtok = re.compile(
        r"(?:^|[^A-Z0-9])(?:2S[ABCDKJ]\d{2,4}|1S\d{4}|1N\d{3,4}|[HWB]Z-?\d{1,3}[A-Z]?|W0[36][A-Z]|"
        r"(?:TR|IC|VR|VC|ZD|CR)[1-9]\d{0,3}|[RCLQD][1-9]\d{1,3}|\d+(?:\.\d+)?(?:KHZ|MHZ|[KMP]F|[KMG]|UH|MH|MV|V))(?=$|[^A-Z0-9])"
    )

    def _upright_read_score(txt: str, conf: float) -> float:
        s = (txt or "").strip().upper()
        alnum = re.sub(r"[^A-Z0-9]", "", s)
        if len(alnum) < 2 or all(ch in "018HINOXSZ" for ch in alnum):
            return 0.0
        bonus = min(0.35, _quick_domain_bonus(s))
        is_word_hit = bool(_schem_words.search(s))
        if is_word_hit:
            bonus = max(bonus, 0.50)
        n_sub = len(_schem_subtok.findall(s))
        if n_sub:
            bonus = max(bonus, min(0.45, 0.25 * n_sub))
        # Upside-down text produces alternating digit/letter gibberish like '8L17LJ7S', '9LLS1K1', 'WA3HOSE'
        if not is_word_hit and n_sub == 0 and len(alnum) >= 5:
            transitions = sum(
                1 for k in range(len(alnum) - 1) if alnum[k].isdigit() != alnum[k + 1].isdigit()
            )
            if transitions >= 3:
                bonus -= 0.30
            elif transitions == 2 and any(ch.isdigit() for ch in alnum) and any(ch.isalpha() for ch in alnum):
                bonus -= 0.15
        lf = min(1.0, len(alnum) / 4.0)
        return max(0.0, (float(conf) + bonus) * (0.65 + 0.35 * lf))

    v0 = 0.0
    v180 = 0.0
    c0 = 0
    c180 = 0
    for i in range(n):
        s0 = _upright_read_score(preds[i][0], preds[i][1])
        s180 = _upright_read_score(preds[n + i][0], preds[n + i][1])
        if s0 >= 0.65 and s0 >= s180 + 0.05:
            v0 += 0.50 + min(0.40, s0 - s180)
            c0 += 1
        elif s180 >= 0.65 and s180 >= s0 + 0.05:
            v180 += 0.50 + min(0.40, s180 - s0)
            c180 += 1

    if need_90:
        if v180 > v0 * 1.35 and c180 >= 4:
            return 270
        if v0 >= v180 * 1.35 and c0 >= 4:
            return 90
        return 0
    if v180 > v0 * 1.8 and c180 >= 5:
        return 180
    return 0


def _remove_halftone_stipple_bands(
    gray_norm: np.ndarray, binary: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect and strip periodic 2D halftone stipple shading bands (common in vintage
    service manuals like Pioneer SX-550) from both ``binary`` and ``gray_norm``
    without damaging crisp 1px lines, isolated decimal points, transformer polarity
    dots, or 1D dashed lines.
    """
    cand_bin = ((binary > 0) | (gray_norm < 222)).astype(np.uint8) * 255
    n_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    if n_lbl <= 35:
        return gray_norm, binary

    cand_ids: List[int] = []
    cand_pts: List[Tuple[float, float]] = []
    for lbl_id in range(1, n_lbl):
        area = int(stats[lbl_id, cv2.CC_STAT_AREA])
        bw = int(stats[lbl_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl_id, cv2.CC_STAT_HEIGHT])
        if area < 1 or area > 14 or max(bw, bh) > 5:
            continue
        # Protect 1px-thin dashed-line segments (e.g. 4x1, 1x4) on crisp GIFs
        if max(bw, bh) >= 4 and min(bw, bh) == 1:
            continue
        cand_ids.append(lbl_id)
        cand_pts.append((float(centroids[lbl_id][0]), float(centroids[lbl_id][1])))

    if len(cand_ids) < 35:
        return gray_norm, binary

    pts = np.asarray(cand_pts, dtype=np.float32)
    tree = cKDTree(pts)
    nbr_lists = tree.query_ball_point(pts, r=20.0)

    stipple_ids: List[int] = []
    for idx, js in enumerate(nbr_lists):
        if len(js) < 6:
            continue
        sub = pts[js]
        if (float(sub[:, 0].max() - sub[:, 0].min()) >= 8.0) and (
            float(sub[:, 1].max() - sub[:, 1].min()) >= 8.0
        ):
            stipple_ids.append(cand_ids[idx])

    if len(stipple_ids) < 25:
        return gray_norm, binary

    lut = np.zeros(n_lbl, dtype=np.bool_)
    lut[stipple_ids] = True
    stipple_mask = lut[labels]

    binary_clean = binary.copy()
    binary_clean[stipple_mask] = 0

    gray_clean = gray_norm.copy()
    gray_clean[stipple_mask] = 255
    # Whiten 1px anti-aliased gray halos around removed stipple dots without touching any real stroke
    k3 = np.ones((3, 3), dtype=np.uint8)
    stipple_dil = cv2.dilate(stipple_mask.astype(np.uint8), k3) > 0
    stroke_guard = cv2.dilate(binary_clean, k3) > 0
    gray_clean[stipple_dil & (~stroke_guard)] = 255
    return gray_clean, binary_clean


def _preprocess_vintage_image(
    bgr: np.ndarray, opts: CVOptions
) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
    """
    Resize to optimal working resolution (up to 3.5x on small subcircuit crops),
    normalize uneven scan creases/folds, invert dark blueprints, binarize cleanly,
    despeckle, and deskew.
    Returns: (work_gray, binary_inv, resize_scale, skew_deg, is_dense_sheet)
    """
    h, w = bgr.shape[:2]

    # Measure ink edge complexity & focus sharpness at native resolution:
    # Distinguish sharp dense full-chassis service manuals (e.g. Pioneer SX-550 1024x644,
    # lap_var ~ 5900, p50=255) from blurry low-contrast gray-paper scans (e.g. Yamaha CR-800
    # 1024x1024, lap_var ~ 560, p50=219) where paper grain trips Canny edge density and
    # 1.8x upscaling + small-block adaptive thresholding shatters blurry wires into specks!
    raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(raw_gray, 60, 160)
    edge_density = float(np.mean(edges > 0))
    lap_var = float(cv2.Laplacian(raw_gray, cv2.CV_64F).var())
    raw_p50 = float(np.percentile(raw_gray, 50))
    is_blurry_low_contrast = (lap_var < 1200.0) and (raw_p50 < 240.0) and (max(h, w) >= 600)
    is_dense_sheet = edge_density > 0.105 and max(h, w) >= 700 and (not is_blurry_low_contrast)

    scale = 1.0
    is_tiny_crop = max(h, w) < 280
    if is_tiny_crop:
        # Subcircuit crops from large sheets: upscale crisply up to 3.5x for OCR + symbol separation
        scale = min(3.5, 760.0 / max(1, max(h, w)))
    elif max(h, w) < 520:
        scale = min(2.0, 720.0 / max(1, max(h, w)))
    elif is_dense_sheet and max(h, w) < 1500:
        # Dense service manual foldout (e.g. 1024x644 Pioneer SX-550): upscale 1.8x so tiny symbols separate
        scale = min(1.85, 1850.0 / max(h, w))
    # Never downscale large schematics (< 1.0x destroys thin wires, pin numbers, and fine part labels).

    if abs(scale - 1.0) > 0.02:
        work = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
    else:
        work = bgr.copy()

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    # Mild unsharp mask only on tiny low-DPI crops or dense JPEG scans (preserve crisp native GIFs)
    if is_tiny_crop or is_dense_sheet:
        blur = cv2.GaussianBlur(gray, (0, 0), 1.1)
        gray = cv2.addWeighted(gray, 1.45, blur, -0.45, 0)

    # Auto-detect inverted vintage blueprint / oscilloscope GIFs
    if float(np.median(gray)) < 115.0:
        gray = 255 - gray

    # Suppress paper fold creases & uneven yellowed scan lighting via large morphological background division
    bright_pixels = gray[gray > 160]
    bg_std = float(np.std(bright_pixels)) if bright_pixels.size > 50 else 30.0
    if bg_std >= 7.0 or is_dense_sheet:
        bg_k = max(21, int(min(gray.shape[:2]) * 0.04) | 1)
        bg = cv2.morphologyEx(
            gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
        )
        gray_norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    else:
        gray_norm = gray

    # Contrast stretch slightly if scan is faded gray-on-cream
    p5, p98 = np.percentile(gray_norm, [2, 98])
    if p98 - p5 > 20 and (p98 < 235 or p5 > 30):
        gray_norm = np.clip((gray_norm.astype(np.float32) - p5) * (255.0 / (p98 - p5)), 0, 255).astype(np.uint8)

    # Binarization: crisp threshold for clean GIFs / normalized scans, Otsu-hybrid for
    # blurry low-contrast gray scans (prevents small-window adaptive threshold from hollowing
    # blurred wires into fragmented specks), and adaptive for uneven paper.
    bright_norm = gray_norm[gray_norm > 175]
    norm_std = float(np.std(bright_norm)) if bright_norm.size > 50 else 30.0
    if is_blurry_low_contrast:
        otsu_t, _ = cv2.threshold(gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Keep blurred wires connected WITHOUT fattening gray blur halos into 6-8px blobs
        # that bridge closely spaced IC/op-amp pins into GND (e.g. Yamaha CR-800 IC101/IC102!).
        c_val = max(12, opts.threshold_offset + 12)
        bin_ada = cv2.adaptiveThreshold(
            gray_norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            c_val,
        )
        dark_floor = min(118, max(82, int(otsu_t) - 48))
        binary = cv2.bitwise_or(bin_ada, (gray_norm < dark_floor).astype(np.uint8) * 255)
        binary[gray_norm > 218] = 0
    elif norm_std < 13.0 and not is_dense_sheet:
        thresh_val = max(100, min(235, 218 - opts.threshold_offset * 3))
        _, binary = cv2.threshold(gray_norm, thresh_val, 255, cv2.THRESH_BINARY_INV)
    else:
        # On dense/uneven scans use stricter C so faint gray fold creases never turn into false black lines
        c_val = max(10, opts.threshold_offset + (8 if is_dense_sheet else 2))
        binary = cv2.adaptiveThreshold(
            gray_norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            c_val,
        )
        # Drop any pixel that was still very bright (> 218) in the crease-normalized grayscale
        binary[gray_norm > 218] = 0

    # Strip periodic 2D halftone stipple shading bands from both binary & gray_norm
    gray_norm, binary = _remove_halftone_stipple_bands(gray_norm, binary)

    # Stroke-preserving despeckle: remove isolated tiny noise specks without breaking 1px lines
    if opts.denoise_strength > 0:
        max_speck_area = opts.denoise_strength * 2
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for lbl_id in range(1, n_lbl):
            area = int(stats[lbl_id, cv2.CC_STAT_AREA])
            bw = int(stats[lbl_id, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl_id, cv2.CC_STAT_HEIGHT])
            if area <= max_speck_area and max(bw, bh) <= opts.denoise_strength + 2:
                binary[labels == lbl_id] = 0

    # Auto-deskew via Hough lines near 0° / 90°
    skew_deg = 0.0
    if opts.auto_deskew:
        lines = cv2.HoughLinesP(binary, 1, np.pi / 180.0, threshold=60, minLineLength=45, maxLineGap=6)
        if lines is not None and len(lines) >= 4:
            angles: List[float] = []
            for ln in np.asarray(lines).reshape(-1, 4):
                dx = float(ln[2] - ln[0])
                dy = float(ln[3] - ln[1])
                ang = math.degrees(math.atan2(dy, dx))
                while ang > 45:
                    ang -= 90
                while ang < -45:
                    ang += 90
                if abs(ang) < 8.0:
                    angles.append(ang)
            if len(angles) >= 4:
                med = float(np.median(angles))
                if 0.35 < abs(med) < 6.0:
                    skew_deg = med
                    gh, gw = gray_norm.shape
                    M = cv2.getRotationMatrix2D((gw / 2.0, gh / 2.0), med, 1.0)
                    gray_norm = cv2.warpAffine(gray_norm, M, (gw, gh), flags=cv2.INTER_CUBIC, borderValue=255)
                    binary = cv2.warpAffine(binary, M, (gw, gh), flags=cv2.INTER_NEAREST, borderValue=0)

    return gray_norm, binary, scale, skew_deg, is_dense_sheet


def _place_component_for_center(comp_type: str, rotation: str, cx: float, cy: float) -> Tuple[int, int]:
    """Compute grid-snapped LTspice (x, y) origin so the component's pins center on (cx, cy)."""
    pins = get_world_pins(comp_type, 0, 0, rotation)
    if not pins:
        return snap_to_grid(cx), snap_to_grid(cy)
    xs = [p["x"] for p in pins]
    ys = [p["y"] for p in pins]
    mid_x = (min(xs) + max(xs)) / 2.0
    mid_y = (min(ys) + max(ys)) / 2.0
    return snap_to_grid(cx - mid_x), snap_to_grid(cy - mid_y)


def _snap_wires_to_components(
    wires: List[WireModel],
    components: List[ComponentModel],
    snap_tol: int = 44,
) -> List[WireModel]:
    """
    Cleanly connect wire endpoints to nearby component pins and trim any wire
    segment that passes straight through a 2-terminal component's body.
    """
    all_pins: List[Tuple[int, int]] = []
    two_pin_bodies: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    for comp in components:
        wpins = get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        for p in wpins:
            all_pins.append((p["x"], p["y"]))
        if len(wpins) == 2:
            two_pin_bodies.append(((wpins[0]["x"], wpins[0]["y"]), (wpins[1]["x"], wpins[1]["y"])))

    split_wires: List[Tuple[int, int, int, int]] = []
    for w in wires:
        segs = [(w.x1, w.y1, w.x2, w.y2)]
        for (px1, py1), (px2, py2) in two_pin_bodies:
            next_segs = []
            for x1, y1, x2, y2 in segs:
                if y1 == y2 and py1 == py2 and abs(y1 - py1) <= 16:
                    lo, hi = min(px1, px2), max(px1, px2)
                    wx0, wx1 = min(x1, x2), max(x1, x2)
                    if wx0 < lo and wx1 > hi:
                        next_segs.append((wx0, py1, lo, py1))
                        next_segs.append((hi, py1, wx1, py1))
                        continue
                elif x1 == x2 and px1 == px2 and abs(x1 - px1) <= 16:
                    lo, hi = min(py1, py2), max(py1, py2)
                    wy0, wy1 = min(y1, y2), max(y1, y2)
                    if wy0 < lo and wy1 > hi:
                        next_segs.append((px1, wy0, px1, lo))
                        next_segs.append((px1, hi, px1, wy1))
                        continue
                next_segs.append((x1, y1, x2, y2))
            segs = next_segs
        split_wires.extend(segs)

    final_segs: List[Tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in split_wires:
        if x1 == x2 and y1 == y2:
            continue
        is_horiz = y1 == y2
        p1_snapped = (x1, y1)
        p2_snapped = (x2, y2)
        extra_stubs: List[Tuple[int, int, int, int]] = []

        for end_idx, (ex, ey) in enumerate([(x1, y1), (x2, y2)]):
            best_pin = None
            best_d = float(snap_tol)
            for px, py in all_pins:
                d = math.hypot(px - ex, py - ey)
                if d < best_d:
                    best_d = d
                    best_pin = (px, py)
            if best_pin is not None and best_d > 0:
                px, py = best_pin
                if is_horiz:
                    if abs(py - ey) <= 16:
                        if end_idx == 0:
                            p1_snapped = (px, ey)
                        else:
                            p2_snapped = (px, ey)
                        if py != ey:
                            extra_stubs.append((px, ey, px, py))
                    else:
                        extra_stubs.append((ex, ey, px, ey))
                        extra_stubs.append((px, ey, px, py))
                else:
                    if abs(px - ex) <= 16:
                        if end_idx == 0:
                            p1_snapped = (ex, py)
                        else:
                            p2_snapped = (ex, py)
                        if px != ex:
                            extra_stubs.append((ex, py, px, py))
                    else:
                        extra_stubs.append((ex, ey, ex, py))
                        extra_stubs.append((ex, py, px, py))

        if p1_snapped != p2_snapped:
            final_segs.append((p1_snapped[0], p1_snapped[1], p2_snapped[0], p2_snapped[1]))
        for sx1, sy1, sx2, sy2 in extra_stubs:
            if not (sx1 == sx2 and sy1 == sy2):
                final_segs.append((sx1, sy1, sx2, sy2))

    seen = set()
    result: List[WireModel] = []
    idx = 1
    for x1, y1, x2, y2 in final_segs:
        a, b = (snap_to_grid(x1), snap_to_grid(y1)), (snap_to_grid(x2), snap_to_grid(y2))
        if a == b:
            continue
        key = (a, b) if a <= b else (b, a)
        if key not in seen:
            seen.add(key)
            result.append(WireModel(id=f"w{idx}", x1=a[0], y1=a[1], x2=b[0], y2=b[1]))
            idx += 1
    return result


def _merge_element_annotations(el: DetectedElement) -> Dict[str, Any]:
    """Build clean component annotations combining OCR metadata and key vector_evidence fields."""
    ann: Dict[str, Any] = dict(el.annotations or {})
    ev = dict(el.vector_evidence or {})
    for key in (
        "winding_count",
        "core_type",
        "core_bar_count",
        "has_center_tap",
        "has_shield_can",
        "pin_count",
        "ic_shape",
        "apex_dir",
        "invert_polarity_flipped",
        "antenna_type",
        "loop_count",
        "circled",
        "source",
        "plus_mark",
        "positive_terminal_side",
        "variable_symbol",
    ):
        if key in ev and key not in ann:
            ann[key] = ev[key]
    if ev:
        ann["vector_evidence"] = ev
    return ann


def _run_optional_vision_and_fusion(
    gray: np.ndarray,
    vg: VectorGraph,
    mag_elements: List[DetectedElement],
    vec_elements: List[DetectedElement],
    ocr_tokens: List[AnnotatedTextToken],
    use_vision_model: bool,
    *,
    binary: Optional[np.ndarray] = None,
    bgr: Optional[np.ndarray] = None,
) -> Tuple[
    List[DetectedElement],
    List[AnnotatedTextToken],
    List[Dict[str, Any]],
    List[Tuple[float, float, float]],
    List[Tuple[float, float, float]],
    Optional[Any],
]:
    """
    Run local ONNX YOLOv11n-pose detection + hybrid fusion with deterministic vector
    elements when enabled and ONNX weights exist, cleanly falling back to pure vector
    decomposition + OCR annotation otherwise.
    """
    vision_res: Optional[Any] = None
    if use_vision_model and _get_vision_detector is not None:
        try:
            detector = _get_vision_detector()
            if detector is not None and detector.is_available:
                vision_res = detector.detect(gray)
        except Exception:
            vision_res = None

    yolo_junctions: List[Tuple[float, float, float]] = []
    yolo_crossings: List[Tuple[float, float, float]] = []

    if vision_res is not None:
        yolo_junctions = [
            (float(j.x), float(j.y), float(j.confidence))
            for j in getattr(vision_res, "junctions", []) or []
        ]
        yolo_crossings = [
            (float(c.x), float(c.y), float(c.confidence))
            for c in getattr(vision_res, "crossings", []) or []
        ]

        # Attempt hybrid fusion via backend.vision_model.fusion if available
        try:
            from .vision_model.fusion import fuse_vision_and_vector

            fused = fuse_vision_and_vector(
                vision_res=vision_res,
                vg=vg,
                mag_elements=mag_elements,
                vec_elements=vec_elements,
                ocr_tokens=ocr_tokens,
                binary=binary,
                gray=gray,
                bgr=bgr,
            )
            # Support either a structured FusionResult object or a tuple return
            if hasattr(fused, "elements"):
                ann_els = list(fused.elements)
                toks = list(getattr(fused, "ocr_tokens", ocr_tokens))
                nflags = list(getattr(fused, "net_flags", []))
                if hasattr(fused, "junctions") and fused.junctions is not None:
                    yolo_junctions = [
                        (float(j[0]), float(j[1]), float(j[2]))
                        if isinstance(j, (tuple, list))
                        else (float(j.x), float(j.y), float(getattr(j, "confidence", 1.0)))
                        for j in fused.junctions
                    ]
                if hasattr(fused, "crossings") and fused.crossings is not None:
                    yolo_crossings = [
                        (float(c[0]), float(c[1]), float(c[2]))
                        if isinstance(c, (tuple, list))
                        else (float(c.x), float(c.y), float(getattr(c, "confidence", 1.0)))
                        for c in fused.crossings
                    ]
                return ann_els, toks, nflags, yolo_junctions, yolo_crossings, vision_res
            elif isinstance(fused, tuple):
                if len(fused) == 5:
                    ann_els, toks, nflags, fj, fc = fused
                    return ann_els, toks, nflags, fj, fc, vision_res
                elif len(fused) == 3:
                    ann_els, toks, nflags = fused
                    return ann_els, toks, nflags, yolo_junctions, yolo_crossings, vision_res
        except ImportError:
            pass

    raw_els = list(mag_elements) + list(vec_elements)
    if binary is not None:
        from .vector_decomp.diode_verifier import reconcile_diodes_and_polcaps_pixel

        reconcile_diodes_and_polcaps_pixel(
            binary, raw_els, gray=gray, bgr=bgr, ocr_tokens=ocr_tokens
        )
    annotated_elements, ocr_tokens, net_flags = annotate_elements_with_ocr(
        raw_els,
        ocr_tokens,
    )
    return annotated_elements, ocr_tokens, net_flags, yolo_junctions, yolo_crossings, vision_res


def _build_diagnostic_previews(
    bgr: np.ndarray,
    gray: np.ndarray,
    binary: np.ndarray,
    vg: VectorGraph,
    elements: List[DetectedElement],
    ocr_tokens: List[AnnotatedTextToken],
    *,
    trace_result: Optional[GraphTraceResult] = None,
    yolo_junctions: Optional[Sequence[Tuple[float, float, float]]] = None,
    yolo_crossings: Optional[Sequence[Tuple[float, float, float]]] = None,
    plus_marks: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, str]:
    """Generate diagnostic inspection overlays (original, preprocessed, vectors, wires, detections)."""
    h, w = binary.shape

    # 1. Preprocessed binary (vintage blueprint phosphor style)
    prep_vis = np.full((h, w, 3), (20, 26, 33), dtype=np.uint8)
    prep_vis[binary > 0] = (145, 240, 200)

    # 2. Vector primitives preview
    vec_vis = render_vector_preview(vg)

    # 3. Wires, Junctions (green) & Insulated Crossings (red X) overlay
    wires_vis = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
    wires_vis[binary > 0] = (70, 82, 95)
    if trace_result is not None and trace_result.traced_segments:
        for ts in trace_result.traced_segments:
            cv2.line(
                wires_vis,
                (int(round(ts.x1)), int(round(ts.y1))),
                (int(round(ts.x2)), int(round(ts.y2))),
                (80, 220, 255),
                2,
            )
    else:
        for ws in vg.wire_segments:
            cv2.line(
                wires_vis,
                (int(round(ws.x1)), int(round(ws.y1))),
                (int(round(ws.x2)), int(round(ws.y2))),
                (80, 220, 255),
                2,
            )

    junc_pts: List[Tuple[int, int]] = []
    if trace_result is not None and trace_result.traced_junctions:
        junc_pts = [(int(round(j.x)), int(round(j.y))) for j in trace_result.traced_junctions]
    else:
        junc_pts = [(int(round(j.x)), int(round(j.y))) for j in vg.junctions]
    if yolo_junctions:
        for jx, jy, _ in yolo_junctions:
            junc_pts.append((int(round(jx)), int(round(jy))))

    cross_pts: List[Tuple[int, int]] = []
    if trace_result is not None and trace_result.traced_crossings:
        cross_pts = [(int(round(c.x)), int(round(c.y))) for c in trace_result.traced_crossings]
    if yolo_crossings:
        for cx_p, cy_p, _ in yolo_crossings:
            cross_pts.append((int(round(cx_p)), int(round(cy_p))))

    for jx, jy in junc_pts:
        cv2.circle(wires_vis, (jx, jy), 6, (80, 255, 130), -1)
    for cx_p, cy_p in cross_pts:
        cv2.drawMarker(wires_vis, (cx_p, cy_p), (70, 70, 255), cv2.MARKER_TILTED_CROSS, 12, 2)

    # 4. Component + Pin Keypoints + Junctions + Crossings + OCR detections overlay
    det_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for ws in vg.wire_segments:
        cv2.line(
            det_vis,
            (int(round(ws.x1)), int(round(ws.y1))),
            (int(round(ws.x2)), int(round(ws.y2))),
            (210, 140, 30),
            2,
        )
    # Green filled circles for junctions, red X markers for insulated crossings
    for jx, jy in junc_pts:
        cv2.circle(det_vis, (jx, jy), 5, (30, 200, 90), -1)
    for cx_p, cy_p in cross_pts:
        cv2.circle(det_vis, (cx_p, cy_p), 6, (40, 40, 235), 1)
        cv2.drawMarker(det_vis, (cx_p, cy_p), (40, 40, 235), cv2.MARKER_TILTED_CROSS, 10, 2)

    drawn_plus: List[Tuple[int, int]] = []

    def _draw_det_plus_badge(pm_x: float, pm_y: float, side: str) -> None:
        px_i, py_i = int(round(pm_x)), int(round(pm_y))
        if any((px_i - ox) ** 2 + (py_i - oy) ** 2 <= 64 for ox, oy in drawn_plus):
            return
        drawn_plus.append((px_i, py_i))
        cv2.circle(det_vis, (px_i, py_i), 7, (25, 195, 255), -1, cv2.LINE_AA)
        cv2.circle(det_vis, (px_i, py_i), 8, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.line(det_vis, (px_i - 4, py_i), (px_i + 4, py_i), (15, 15, 15), 2, cv2.LINE_AA)
        cv2.line(det_vis, (px_i, py_i - 4), (px_i, py_i + 4), (15, 15, 15), 2, cv2.LINE_AA)
        plbl = f"+{side}" if side else "+"
        cv2.putText(det_vis, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(det_vis, plbl, (px_i + 10, py_i + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (10, 125, 220), 1, cv2.LINE_AA)

    for el in elements:
        bx, by, bw_b, bh_b = el.bbox
        is_vision = (el.vector_evidence or {}).get("source") == "vision" or any(
            p.get("source") == "vision" for p in el.ports
        )
        if el.comp_type == "transformer":
            col = (210, 80, 235)
        elif el.comp_type == "antenna":
            col = (40, 200, 235)
        elif el.comp_type == "ic":
            col = (240, 120, 175)
        elif el.comp_type == "varres":
            col = (55, 205, 195)   # Teal-gold for variable resistor
        elif el.comp_type == "varcap":
            col = (180, 225, 55)   # Cyan-green for variable capacitor
        elif el.comp_type == "crystal":
            col = (120, 225, 85)   # Crisp emerald for 2-pin/3-pin crystal & ceramic filter
        elif el.comp_type == "polcap":
            col = (35, 165, 245)   # Warm amber-orange for polarized cap
        elif is_vision:
            col = (235, 130, 30)  # Distinct vivid blue-teal highlight for YOLO-detected boxes
        elif el.confidence >= 0.78:
            col = (40, 195, 110)
        else:
            col = (30, 170, 240)
        cv2.rectangle(det_vis, (bx, by), (bx + bw_b, by + bh_b), col, 2)

        # Render pin keypoint dots (magenta/cyan rings for exact pin keypoints)
        ic_pins = (el.annotations or {}).get("ic_pins") or []
        if ic_pins:
            for ip in ic_pins:
                px_i, py_i = int(round(float(ip["x"]))), int(round(float(ip["y"])))
                pcol = (20, 220, 255) if ip.get("connected", True) else (150, 150, 150)
                cv2.circle(det_vis, (px_i, py_i), 4, pcol, -1)
                cv2.circle(det_vis, (px_i, py_i), 5, (20, 20, 20), 1)
                pnum = str(ip.get("pin", ""))
                sd = ip.get("side", "T")
                tx = px_i - 6 if sd in ("T", "B") else (px_i - 18 if sd == "L" else px_i + 7)
                ty = py_i + 15 if sd == "T" else (py_i - 7 if sd == "B" else py_i + 4)
                cv2.putText(det_vis, pnum, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 30, 180), 1, cv2.LINE_AA)
        else:
            for p in el.ports:
                if "x" in p and "y" in p:
                    px_i, py_i = int(round(float(p["x"]))), int(round(float(p["y"])))
                    pin_col = (0, 215, 255) if p.get("source") == "vision" else (255, 200, 40)
                    cv2.circle(det_vis, (px_i, py_i), 3, pin_col, -1)
                    cv2.circle(det_vis, (px_i, py_i), 4, (20, 20, 20), 1)

        pm_el = (el.annotations or {}).get("plus_mark")
        if isinstance(pm_el, dict) and "x" in pm_el and "y" in pm_el:
            _draw_det_plus_badge(float(pm_el["x"]), float(pm_el["y"]), str(pm_el.get("side") or ""))

        ref_clean = (el.refdes or "").strip()
        lbl_parts = [ref_clean or el.comp_type.upper()]
        if el.part_number:
            lbl_parts.append(el.part_number)
        elif el.value:
            lbl_parts.append(el.value)
        elif ref_clean:
            lbl_parts.append(el.comp_type.upper())
        tag = f"{' '.join(lbl_parts)} {int(round(el.confidence * 100))}%"
        cv2.putText(det_vis, tag, (bx, max(14, by - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    for pm in plus_marks or ():
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            _draw_det_plus_badge(float(pm["x"]), float(pm["y"]), str(pm.get("side") or ""))

    for tok in ocr_tokens:
        tx, ty, tw, th = tok.bbox
        cv2.rectangle(det_vis, (tx, ty), (tx + tw, ty + th), (180, 95, 230), 1)

    return {
        "original": _encode_png_b64(bgr),
        "preprocessed": _encode_png_b64(prep_vis),
        "vectors": _encode_png_b64(vec_vis),
        "wires": _encode_png_b64(wires_vis),
        "detections": _encode_png_b64(det_vis),
    }


# Images larger than this (max side, px) use the tiled large-sheet pipeline.
LARGE_SHEET_MIN_PX = 2200


def extract_schematic_from_gif(
    image_bytes: bytes,
    filename: str = "vintage_circuit.gif",
    options: Optional[CVOptions] = None,
) -> Dict[str, Any]:
    """
    Main entrypoint: convert raw GIF (or PNG/JPG) bytes into a structured SchematicModel
    via the hybrid YOLOv11n-pose + deterministic 4-stage vector circuit decomposition &
    crossing-aware wire graph tracing engine.
    """
    opts = options or CVOptions()
    bgr, img_meta = decode_gif_bytes(image_bytes)

    # Optional normalized ROI subcircuit crop (ideal for multi-module service manual schematics)
    cropped = False
    if (
        opts.crop_x is not None
        and opts.crop_y is not None
        and opts.crop_w is not None
        and opts.crop_h is not None
        and opts.crop_w > 0.02
        and opts.crop_h > 0.02
    ):
        ih, iw = bgr.shape[:2]
        cx0 = max(0, min(iw - 2, int(round(opts.crop_x * iw))))
        cy0 = max(0, min(ih - 2, int(round(opts.crop_y * ih))))
        cx1 = max(cx0 + 2, min(iw, int(round((opts.crop_x + opts.crop_w) * iw))))
        cy1 = max(cy0 + 2, min(ih, int(round((opts.crop_y + opts.crop_h) * ih))))
        bgr = bgr[cy0:cy1, cx0:cx1].copy()
        img_meta["orig_width"] = cx1 - cx0
        img_meta["orig_height"] = cy1 - cy0
        img_meta["cropped"] = True
        cropped = True

    # Seamless Native-Resolution Large-Schematic Routing (Strategies 1-4):
    # For huge full-page schematics (max(h, w) > 2200), first auto-correct 90°/180°/270°
    # sideways service-manual page orientation (when uncropped and auto_deskew is enabled),
    # then run at FULL native resolution via tiled YOLOv11n-pose + detect-first local OCR +
    # tile-local wire tracing & boundary-portal global net stitching — NEVER crushing to 2000px!
    # For all normal/small/medium images (<= 2200px), keep the exact proven path untouched.
    ih_cur, iw_cur = bgr.shape[:2]
    page_rotation_deg = 0
    if max(ih_cur, iw_cur) > LARGE_SHEET_MIN_PX and opts.auto_deskew and opts.enable_ocr and not cropped:
        page_rotation_deg = detect_page_orientation_90(bgr)
        if page_rotation_deg != 0:
            img_meta["raw_width"] = int(iw_cur)
            img_meta["raw_height"] = int(ih_cur)
            bgr = rotate_image_ccw(bgr, page_rotation_deg)
            ih_cur, iw_cur = bgr.shape[:2]
            img_meta["orig_width"] = int(iw_cur)
            img_meta["orig_height"] = int(ih_cur)
    img_meta["page_rotation_deg"] = int(page_rotation_deg)

    if max(ih_cur, iw_cur) > LARGE_SHEET_MIN_PX and opts.use_vision_model and _get_vision_detector is not None:
        try:
            detector = _get_vision_detector()
        except Exception:
            detector = None
        if detector is not None and detector.is_available:
            from .vector_decomp.large_sheet_pipeline import extract_large_schematic

            return extract_large_schematic(
                bgr=bgr,
                img_meta=img_meta,
                filename=filename,
                opts=opts,
                detector=detector,
            )

    gray, binary, resize_scale, skew_deg, is_dense_sheet = _preprocess_vintage_image(bgr, opts)
    h, w = binary.shape

    # Align BGR color image with working `binary` grid when unskewed (for Yamaha/Toshiba red highlight stripping)
    bgr_work: Optional[np.ndarray] = None
    if abs(skew_deg) < 0.05:
        if bgr.shape[:2] == binary.shape[:2]:
            bgr_work = bgr
        else:
            interp_b = cv2.INTER_CUBIC if resize_scale > 1.0 else cv2.INTER_AREA
            bgr_work = cv2.resize(bgr, (w, h), interpolation=interp_b)

    # Execute strictly ordered 5-stage Layered Decomposition:
    #   Layer 1: BackgroundLayer (dotted/dashed outline masking + solid intersection healing)
    #   Layer 2: TextLayer (OCR with coords/direction/category + intersection-safe text masking)
    #   Layer 3: ComponentsLayer (components, ports, dot/T junctions, crossings & external ports on text-free canvas)
    #   Layer 4: LineLayer (strictly connected wire graph between ports, junctions, crossings & external ports)
    #   Stage 5: Horizontal & vertical proximity labeling (after all 4 layers are built)
    decomp = run_layered_decomposition(
        gray,
        binary,
        bgr=bgr_work,
        enable_ocr=bool(opts.enable_ocr),
        use_vision_model=bool(opts.use_vision_model),
        is_dense_sheet=is_dense_sheet,
        min_wire_length=opts.min_wire_length,
        gap_bridge=opts.gap_bridge,
        resize_scale=resize_scale,
        grid_scale_mult=float(opts.grid_scale),
    )

    bg_layer = decomp.background
    text_layer = decomp.text
    comp_layer = decomp.components
    line_layer = decomp.lines

    vg = comp_layer.vector_graph
    ocr_tokens = text_layer.tokens
    annotated_elements = comp_layer.all_elements
    external_ports = comp_layer.external_ports
    yolo_junctions = comp_layer.junction_tuples
    yolo_crossings = comp_layer.crossing_tuples
    vision_res = comp_layer.vision_res

    components = decomp.labeled_components
    sch_wires = line_layer.wires
    sch_junctions = line_layer.junctions
    labels = decomp.labels
    unmatched_notes = decomp.notes
    trace_result = line_layer.trace_result
    grid_scale = line_layer.grid_scale
    offset_x = line_layer.offset_x
    offset_y = line_layer.offset_y

    sheet_w = max(880, snap_to_grid(w * grid_scale + offset_x * 2 + 80))
    sheet_h = max(680, snap_to_grid(h * grid_scale + offset_y * 2 + 80))
    clean_title = re.sub(r"\.[^.]+$", "", filename).replace("_", " ").replace("-", " ").strip().title()

    schematic = SchematicModel(
        title=clean_title or "Vintage Circuit Diagram",
        sheet_width=sheet_w,
        sheet_height=sheet_h,
        components=components,
        wires=sch_wires,
        junctions=sch_junctions,
        labels=labels,
        notes=unmatched_notes,
        image_transform={
            "scale": round(grid_scale * resize_scale, 4),
            "offset_x": offset_x,
            "offset_y": offset_y,
            "img_width": img_meta["orig_width"],
            "img_height": img_meta["orig_height"],
        },
    )

    previews = _build_diagnostic_previews(
        bgr,
        gray,
        binary,
        vg,
        annotated_elements,
        ocr_tokens,
        trace_result=trace_result,
        yolo_junctions=yolo_junctions,
        yolo_crossings=yolo_crossings,
        plus_marks=comp_layer.plus_marks,
    )
    previews.update(render_layer_previews(decomp))
    vector_summary = vg.to_summary_dict()
    vector_svg = vg.to_svg()

    quality_warning = None
    if is_dense_sheet and not cropped:
        quality_warning = (
            f"Dense multi-stage service manual detected ({img_meta['orig_width']}x{img_meta['orig_height']}). "
            "Small resistor values (<6px tall) are below OCR resolution — use 'Crop Subcircuit' to isolate an individual stage "
            "(e.g. Phono EQ, Power Amp, or Muting circuit) or upload a higher-DPI (2400px+) scan."
        )
    elif cropped and max(img_meta["orig_width"], img_meta["orig_height"]) < 260:
        quality_warning = (
            f"Cropped subcircuit is low-DPI ({img_meta['orig_width']}x{img_meta['orig_height']}px, upscaled {resize_scale:.1f}x). "
            "Verify small RefDes/values against the Ghost GIF underlay."
        )

    vision_active = vision_res is not None
    vision_model_name = getattr(vision_res, "model_name", None) if vision_active else None
    vision_det_count = len(getattr(vision_res, "detections", []) or []) if vision_active else 0
    vision_junc_count = len(getattr(vision_res, "junctions", []) or []) if vision_active else 0
    vision_cross_count = len(getattr(vision_res, "crossings", []) or []) if vision_active else 0

    return {
        "schematic": schematic,
        "meta": {
            **img_meta,
            "work_width": w,
            "work_height": h,
            "skew_corrected_deg": round(skew_deg, 2),
            "dense_sheet_mode": is_dense_sheet,
            "wire_segments_detected": len(vg.wire_segments),
            "junctions_detected": len(vg.junctions),
            "components_detected": len(components),
            "ocr_tokens_detected": len(ocr_tokens),
            "vector_primitives_detected": (
                len(vg.segments)
                + len(vg.arcs)
                + len(vg.circles)
                + len(vg.rects)
                + len(vg.triangles)
            ),
            "vision_model_active": vision_active,
            "vision_model_name": vision_model_name,
            "vision_detections": vision_det_count,
            "vision_junctions": vision_junc_count,
            "vision_crossings": vision_cross_count,
            "traced_junctions": len(trace_result.traced_junctions),
            "traced_crossings": len(trace_result.traced_crossings),
            "external_ports_detected": len(external_ports),
            "external_ports": [
                {
                    "name": p.label_name,
                    "pin_number": p.pin_number,
                    "edge_side": p.edge_side,
                    "kind": p.kind,
                    "x": p.x,
                    "y": p.y,
                    "confidence": p.confidence,
                }
                for p in external_ports
            ],
            "wire_repair_stats": dict(trace_result.repair_stats),
            "dotted_outlines_suppressed": dict(trace_result.dotted_counts),
            "layers": decomp.to_meta_dict(),
            "quality_warning": quality_warning,
        },
        "ocr_tokens": [
            {
                "text": t.text,
                "kind": t.role,
                "category": t.category,
                "direction": t.direction,
                "angle_deg": t.angle_deg,
                "bbox": list(t.bbox),
                "score": round(t.score, 2),
                "used": bool(t.assigned_element_id),
                "comp_hint": t.comp_hint,
            }
            for t in ocr_tokens
        ],
        "previews": previews,
        "vector_summary": vector_summary,
        "vector_svg": vector_svg,
    }
