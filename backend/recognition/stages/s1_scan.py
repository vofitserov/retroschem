"""Stage 1 — Scan Decode, ROI Crop, 90-deg Page Orientation, Symbol Norm, and Preprocessing.

Stage: Stage 1 (Scan Conditioning & Orientation).
Canonical home for image decoding (`decode_gif_bytes`), normalized ROI cropping,
90/180/270 page orientation detection (`detect_page_orientation_90`, `rotate_image_ccw`),
optional symbol-size normalization, and vintage scan binarization / deskew
(`preprocess_vintage_image`).
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
import math
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from backend.common.scale import param as _sp
from backend.models import CVOptions
from backend.recognition.core import PipelineConfig, StageContext

# Support ultra-high-resolution vintage service-manual scans (e.g. 10200x13200 = 134.6 MP)
# without triggering Pillow DecompressionBombWarning.
if Image.MAX_IMAGE_PIXELS is None or Image.MAX_IMAGE_PIXELS < 300_000_000:
    Image.MAX_IMAGE_PIXELS = 300_000_000

_log = logging.getLogger(__name__)


@dataclass
class ScanPrepResult:
    """Output of full-sheet scan preparation (decode + optional ROI crop + 90-deg orientation)."""

    bgr: np.ndarray
    img_meta: Dict[str, Any]
    cropped: bool
    page_rotation_deg: int


def _sniff_image_format(image_bytes: bytes) -> str:
    """Identify raster image container format from leading magic bytes in O(1) time.

    Stage: Stage 1 (Scan Conditioning — Image Decoding).
    Inputs: `image_bytes` raw encoded file payload.
    Outputs: Format string (`"PNG"`, `"JPEG"`, `"GIF"`, `"WEBP"`, `"BMP"`, or `"UNKNOWN"`).
    """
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
    """Decode GIF/PNG/JPEG/BMP/WEBP bytes into a white-flattened OpenCV BGR array and metadata.

    Stage: Stage 1 (Scan Conditioning — Image Decoding).
    Inputs: `image_bytes` raw encoded schematic scan bytes.
    Outputs: Tuple `(bgr, meta)` where `bgr` is `(H, W, 3)` uint8 in `orig_px` and `meta` holds format, frame selection, and native dimensions.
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
    """Rotate an image counter-clockwise by a right-angle multiple (0, 90, 180, or 270 deg).

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: `img` 2D or 3D raster array and integer `deg` angle in degrees.
    Outputs: Rotated image array (or original `img` when `deg % 360 == 0`).
    """
    d = int(deg) % 360
    if d == 90:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if d == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if d == 270:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


_ORIENT_SCHEM_WORDS_RE = re.compile(
    r"(?:SCHEM(?:ATIC)?|DIAGRAM|TRANSIS(?:TOR)?|DIODE|RESISTOR|CAPACITOR|INDUCTOR|POWER|SUPPLY|"
    r"TUNER|AMPLIF(?:IER)?|AMP|DRIVER|SWITCH|SELECTOR|VOLTAGE|CURRENT|POINT|MODEL|SERIAL|NOTE|"
    r"CAUTION|SECTION|CIRCUIT|BOARD|BLOCK|STEREO|MONO|PHONO|TAPE|AUX|SPEAKER|PRE|MAIN|TONE|"
    r"CONTROL|VOLUME|BALANCE|FILTER|GENERAL|MUTING|PROTECT|RELAY|METER|LAMP|FUSE|GROUND|"
    r"INPUT|OUTPUT|CHASSIS|FRONT|REAR|RECEIVER|CONNECTION|CONNECT|TERMINAL|PART|VALUE|TYPE|"
    r"UNIT|WATT|OHM|VOLT|FREQ|SIGNAL|STAGE|BIAS|REGULAT|OSCILLAT)"
)
_ORIENT_SCHEM_SUBTOK_RE = re.compile(
    r"(?:^|[^A-Z0-9])(?:"
    r"(?:XTAL|ANT|VR|RV|VC|TC|TR|ZD|CR|IC|CF|SW|TP)[1-9]\d{0,3}[A-Z]?"
    r"|[RCLQDU][1-9]\d{0,3}[A-Z]?"
    r"|[TJXYZ][1-9]\d{1,3}[A-Z]?"
    r"|\d+(?:\.\d+)?(?:GHZ|MHZ|KHZ|HZ|[UNPM]F|PF|NF|UF|UH|MH|MV|KV|MA|UA|OHM|MEG|[KMGV])"
    r"|GND|VCC|VDD|VEE|VSS|VIN|VOUT|OUT|IN|AC|DC"
    r")(?=$|[^A-Z0-9])"
)

_OrientBox = Tuple[float, int, int, int, int, int]


def _collect_orientation_axis_boxes(
    small: np.ndarray,
    ocr: Any,
    *,
    ctx: Optional[StageContext] = None,
) -> Tuple[float, float, List[_OrientBox], List[_OrientBox]]:
    """Detect text boxes on a downscaled page overview and accumulate horizontal vs vertical weights.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Downscaled `small` BGR array, `ocr` detector with `detect_boxes`, and optional `ctx` (`StageContext`).
    Outputs: 4-tuple `(h_weight, v_weight, h_boxes, v_boxes)` of weighted line boxes in overview pixel coords.
    """
    sh, sw = small.shape[:2]
    h_weight = 0.0
    v_weight = 0.0
    h_boxes: List[_OrientBox] = []
    v_boxes: List[_OrientBox] = []
    try:
        dets = ocr.detect_boxes(
            small,
            conf_thresh=0.22,
            include_prose=True,
        )
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s1_scan", "page orientation box detection failed", exc=exc)
        return 0.0, 0.0, [], []
    if not dets:
        return 0.0, 0.0, [], []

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
    return h_weight, v_weight, h_boxes, v_boxes


def _extract_orientation_crops(
    bgr: np.ndarray,
    chosen: Sequence[_OrientBox],
    *,
    scale: float,
    need_90: bool,
) -> List[np.ndarray]:
    """Crop padded native-resolution text lines for upright-vs-inverted OCR voting.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Native `bgr` `(H, W, 3)` in `orig_px`, `chosen` overview boxes, overview `scale`, and `need_90` flag rotating crops 90 deg CCW.
    Outputs: List of padded BGR crop arrays ready for batched CRNN recognition.
    """
    h, w = bgr.shape[:2]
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
    return crops


def _score_upright_text(
    txt: str,
    conf: float,
    quick_domain_bonus_fn: Callable[[str], float],
) -> float:
    """Score OCR readability of one candidate line to distinguish upright vs 180-deg inverted text.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Decoded `txt` string, CRNN `conf` score, and `quick_domain_bonus_fn` domain scorer.
    Outputs: Non-negative float readability score rewarding schematic words/refdes and penalizing gibberish transitions.
    """
    s = (
        (txt or "")
        .strip()
        .replace("\u00b5", "U")
        .replace("\u03bc", "U")
        .replace("\u2126", "OHM")
        .replace("\u03a9", "OHM")
        .upper()
    )
    alnum = re.sub(r"[^A-Z0-9]", "", s)
    if len(alnum) < 2 or all(ch in "018HINOXSZ" for ch in alnum):
        return 0.0
    bonus = min(0.35, quick_domain_bonus_fn(s))
    is_word_hit = bool(_ORIENT_SCHEM_WORDS_RE.search(s))
    if is_word_hit:
        bonus = max(bonus, 0.50)
    n_sub = len(_ORIENT_SCHEM_SUBTOK_RE.findall(s))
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


def _tally_orientation_votes(
    preds: Sequence[Tuple[str, float]],
    n: int,
    *,
    need_90: bool,
    quick_domain_bonus_fn: Callable[[str], float],
) -> int:
    """Tally 0-deg vs 180-deg crop readability votes into a conservative CCW page rotation.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Concatenated `preds` (`n` upright + `n` rotated-180 `(text, conf)` pairs), `n`, `need_90` axis flag, and `quick_domain_bonus_fn`.
    Outputs: Conservative CCW rotation angle in `{0, 90, 180, 270}` (returns `0` unless vote margin is decisive).
    """
    v0 = 0.0
    v180 = 0.0
    c0 = 0
    c180 = 0
    for i in range(n):
        s0 = _score_upright_text(preds[i][0], preds[i][1], quick_domain_bonus_fn)
        s180 = _score_upright_text(preds[n + i][0], preds[n + i][1], quick_domain_bonus_fn)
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


def _load_orientation_ocr_deps(
    ctx: Optional[StageContext],
) -> Optional[Tuple[Any, Callable[..., Any], Callable[[str], float]]]:
    """Lazily resolve the OCR box detector, crop recognizer, and domain-bonus helper.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Optional `ctx` (`StageContext`) used to record degradation if OCR imports/models fail.
    Outputs: Tuple `(ocr, recognize_general_ocr_crops, electronics_domain_bonus)`, or `None` when unavailable.
    """
    try:
        from backend.ocr.classify import electronics_domain_bonus
        from backend.ocr.electronics_ocr import (
            is_electronics_ocr_available,
            recognize_general_ocr_crops,
        )
        from backend.ocr.engine import _get_ocr_engine

        ocr = _get_ocr_engine()
        if ocr is None or not hasattr(ocr, "detect_boxes") or not is_electronics_ocr_available():
            return None
        return ocr, recognize_general_ocr_crops, electronics_domain_bonus
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s1_scan", "page orientation OCR unavailable", exc=exc)
        return None


def _select_orientation_boxes(
    h_weight: float,
    v_weight: float,
    h_boxes: List[_OrientBox],
    v_boxes: List[_OrientBox],
) -> Tuple[bool, List[_OrientBox]]:
    """Select dominant text axis and top 32 median-height-filtered line boxes for orientation voting.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Accumulated `h_weight`/`v_weight` and candidate `h_boxes`/`v_boxes` in overview px.
    Outputs: Tuple `(need_90, top_boxes)` where `need_90` is `True` if vertical text dominates by >=1.15x.
    """
    # Rotate 90°/270° when vertical text clearly outweighs horizontal (>= 1.15x;
    # upright schematics sit at 0.02-0.20x, while sideways pages sit >= 1.4x) and
    # the upright OCR readability vote confirms 90° vs 270°.
    need_90 = (v_weight >= 1.15 * max(1.0, h_weight)) and (len(v_boxes) >= 6)
    pool = v_boxes if need_90 else h_boxes
    if pool:
        med_line_h = float(np.median([p[5] for p in pool]))
        pool = [p for p in pool if p[5] <= max(med_line_h * 1.85, 22.0)]
    return need_90, sorted(pool, key=lambda t: t[0], reverse=True)[:32]


def detect_page_orientation_90(
    bgr: np.ndarray,
    *,
    ctx: Optional[StageContext] = None,
) -> int:
    """Detect whether a scanned sheet needs 90/180/270 deg CCW rotation via batched OCR readability voting.

    Stage: Stage 1 (Scan Conditioning — Page Orientation).
    Inputs: Native `bgr` `(H, W, 3)` uint8 scan in `orig_px` and optional `ctx` (`StageContext`).
    Outputs: CCW rotation angle in `{0, 90, 180, 270}` (conservatively `0` when evidence is weak or OCR is unavailable).
    """
    deps = _load_orientation_ocr_deps(ctx)
    if deps is None:
        return 0
    ocr, recognize_crops_fn, quick_domain_bonus_fn = deps

    h, w = bgr.shape[:2]
    max_s = max(h, w)
    if max_s < 400:
        return 0

    scale = 1600.0 / float(max_s) if max_s > 1600 else 1.0
    small = (
        cv2.resize(
            bgr,
            (max(64, int(round(w * scale))), max(64, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else bgr
    )

    h_weight, v_weight, h_boxes, v_boxes = _collect_orientation_axis_boxes(small, ocr, ctx=ctx)
    if not h_boxes and not v_boxes:
        return 0

    need_90, chosen = _select_orientation_boxes(h_weight, v_weight, h_boxes, v_boxes)
    if len(chosen) < 4:
        return 0

    crops = _extract_orientation_crops(bgr, chosen, scale=scale, need_90=need_90)
    n = len(crops)
    if n < 4:
        return 0

    try:
        crops_180 = [cv2.rotate(c, cv2.ROTATE_180) for c in crops]
        preds = recognize_crops_fn(crops + crops_180, strip_borders=True)
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s1_scan", "page orientation crop OCR failed", exc=exc)
        return 0

    if len(preds) < 2 * n:
        return 0
    return _tally_orientation_votes(preds, n, need_90=need_90, quick_domain_bonus_fn=quick_domain_bonus_fn)


def remove_halftone_stipple_bands(
    gray_norm: np.ndarray, binary: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect and strip periodic 2D halftone stipple shading dots while preserving thin strokes and dashes.

    Stage: Stage 1 (Scan Conditioning — Halftone Cleanup).
    Inputs: Normalized `gray_norm` and inverted `binary` `(H, W)` uint8 arrays in `work_px`.
    Outputs: Tuple `(gray_clean, binary_clean)` with 2D stipple dot clusters and safe halos whitened.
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

    from backend.recognition.wires.repair import find_2d_stipple_dot_ids

    stipple_ids = list(
        find_2d_stipple_dot_ids(
            cand_ids, cand_pts, radius=20.0, min_neighbors=6, min_span=8.0, min_total=35
        )
    )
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


_remove_halftone_stipple_bands = remove_halftone_stipple_bands


def probe_symbol_span_from_image(
    bgr: np.ndarray,
    *,
    get_detector_fn: Optional[Callable[[], Any]] = None,
    ctx: Optional[StageContext] = None,
) -> Optional[float]:
    """Estimate median 2-pin symbol span in pixels via one untiled ONNX detector pass.

    Stage: Stage 1 (Scan Conditioning — Symbol Scale Normalization).
    Inputs: `bgr` `(H, W, 3)` uint8 image in `orig_px`, optional `get_detector_fn`, and optional `ctx`.
    Outputs: Median symbol span float in `orig_px`, or `None` if detector is unavailable or fails.
    """
    try:
        if get_detector_fn is not None:
            detector = get_detector_fn()
        else:
            import backend.vision_model.detector as _det_mod

            detector = _det_mod.get_detector()
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s1_scan", "symbol span probe detector load failed", exc=exc)
        return None
    if detector is None or not detector.is_available:
        return None
    from backend.vision_model.scale_norm import probe_symbol_span

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    try:
        res = detector.detect(gray, force_tiling=False, auto_scale_tiling=False)
    except Exception as exc:
        if ctx is not None:
            ctx.degrade("s1_scan", "symbol span probe detect failed", exc=exc)
        return None
    return probe_symbol_span(res)


def compute_symbol_normalization(
    bgr: np.ndarray,
    opts: Union[CVOptions, PipelineConfig],
    *,
    get_detector_fn: Optional[Callable[[], Any]] = None,
    ctx: Optional[StageContext] = None,
) -> Optional[Dict[str, Any]]:
    """Compute a symbol-size-driven working rescale factor when symbol normalization is enabled.

    Stage: Stage 1 (Scan Conditioning — Symbol Scale Normalization).
    Inputs: `bgr` `(H, W, 3)` in `orig_px`, `opts` (`CVOptions` or `PipelineConfig`), optional `get_detector_fn`, and `ctx`.
    Outputs: Dict `{probe_span_px, factor, applied}` replacing the default resize policy when outside deadband, or `None` if disabled.
    """
    enabled = opts.normalize_symbol_scale
    if enabled is None:
        enabled = bool(_sp("symbol_norm_enabled"))
    if not enabled or not opts.use_vision_model:
        return None
    span = probe_symbol_span_from_image(bgr, get_detector_fn=get_detector_fn, ctx=ctx)
    info: Dict[str, Any] = {
        "probe_span_px": None if span is None else round(span, 2),
        "factor": 1.0,
        "applied": False,
    }
    if span is None or span <= 0:
        return info
    f = float(_sp("symbol_norm_target_px")) / span
    f = float(min(float(_sp("symbol_norm_max_factor")), max(float(_sp("symbol_norm_min_factor")), f)))
    info["factor"] = round(f, 4)
    info["applied"] = abs(f - 1.0) > float(_sp("symbol_norm_deadband"))
    return info


def preprocess_vintage_image(
    bgr: np.ndarray,
    opts: Union[CVOptions, PipelineConfig],
    *,
    scale_override: Optional[float] = None,
    info_out: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Rescale, illumination-normalize, invert blueprints, binarize, despeckle, and Hough-deskew a scan.

    Stage: Stage 1 (Scan Conditioning — Binarization & Deskew).
    Inputs:
        bgr: Input `(H, W, 3)` uint8 scan or tile crop in `orig_px`.
        opts: `CVOptions` or `PipelineConfig` controlling threshold, denoise, and `auto_deskew`.
        scale_override: Optional explicit working scale overriding the size/density policy.
        info_out: Optional dict populated in place with `policy_scale`.
    Outputs:
        5-tuple `(gray_norm, binary, scale, skew_deg, is_dense_sheet)` in `work_px`.
    """
    h, w = bgr.shape[:2]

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
        scale = min(3.5, 760.0 / max(1, max(h, w)))
    elif max(h, w) < 520:
        scale = min(2.0, 720.0 / max(1, max(h, w)))
    elif is_dense_sheet and max(h, w) < 1500:
        scale = min(1.85, 1850.0 / max(h, w))
    if info_out is not None:
        info_out["policy_scale"] = float(scale)
    if scale_override is not None:
        scale = float(scale_override)

    if abs(scale - 1.0) > 0.02:
        interp_w = cv2.INTER_CUBIC if scale >= 1.0 else cv2.INTER_AREA
        work = cv2.resize(bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=interp_w)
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

    bright_norm = gray_norm[gray_norm > 175]
    norm_std = float(np.std(bright_norm)) if bright_norm.size > 50 else 30.0
    if is_blurry_low_contrast:
        otsu_t, _ = cv2.threshold(gray_norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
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
        c_val = max(10, opts.threshold_offset + (8 if is_dense_sheet else 2))
        binary = cv2.adaptiveThreshold(
            gray_norm,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            c_val,
        )
        binary[gray_norm > 218] = 0

    # Strip periodic 2D halftone stipple shading bands from both binary & gray_norm
    gray_norm, binary = remove_halftone_stipple_bands(gray_norm, binary)

    # Stroke-preserving despeckle: remove isolated tiny noise specks without breaking 1px lines
    if opts.denoise_strength > 0:
        max_speck_area = opts.denoise_strength * 2
        max_speck_dim = opts.denoise_strength + 2
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if n_lbl > 1:
            drop_lut = np.zeros(n_lbl, dtype=np.bool_)
            drop_lut[1:] = (
                (stats[1:, cv2.CC_STAT_AREA] <= max_speck_area)
                & (stats[1:, cv2.CC_STAT_WIDTH] <= max_speck_dim)
                & (stats[1:, cv2.CC_STAT_HEIGHT] <= max_speck_dim)
            )
            if np.any(drop_lut):
                binary[drop_lut[labels]] = 0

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


_preprocess_vintage_image = preprocess_vintage_image


def align_bgr_work(
    bgr: np.ndarray,
    target_hw: Tuple[int, int],
    resize_scale: float,
    skew_deg: float,
) -> Optional[np.ndarray]:
    """Resize BGR image onto the working binary grid when scan skew is negligible (<0.05 deg).

    Stage: Stage 1 (Scan Conditioning — Chromatic Alignment).
    Inputs: `bgr` in `orig_px`, working `target_hw` `(h, w)`, `resize_scale`, and `skew_deg`.
    Outputs: Aligned `(h, w, 3)` uint8 BGR image in `work_px`, or `None` when deskew rotated the canvas.
    """
    if abs(skew_deg) >= 0.05:
        return None
    h, w = int(target_hw[0]), int(target_hw[1])
    if bgr.shape[:2] == (h, w):
        return bgr
    interp_b = cv2.INTER_CUBIC if resize_scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(bgr, (w, h), interpolation=interp_b)


def prepare_scan(
    image_bytes: bytes,
    config: PipelineConfig,
    *,
    ctx: Optional[StageContext] = None,
) -> ScanPrepResult:
    """Decode raw image bytes, apply optional normalized ROI crop, and correct 90-deg page orientation.

    Stage: Stage 1 (Scan Conditioning — Full-Sheet Entrypoint).
    Inputs: Raw `image_bytes`, frozen `config` (`PipelineConfig`), and optional `ctx` (`StageContext`).
    Outputs: `ScanPrepResult` holding upright `(H, W, 3)` `bgr` in `orig_px`, updated `img_meta`, `cropped`, and `page_rotation_deg`.
    """
    bgr, img_meta = decode_gif_bytes(image_bytes)

    cropped = False
    if config.has_crop:
        assert config.crop_x is not None and config.crop_y is not None
        assert config.crop_w is not None and config.crop_h is not None
        ih, iw = bgr.shape[:2]
        cx0 = max(0, min(iw - 2, int(round(config.crop_x * iw))))
        cy0 = max(0, min(ih - 2, int(round(config.crop_y * ih))))
        cx1 = max(cx0 + 2, min(iw, int(round((config.crop_x + config.crop_w) * iw))))
        cy1 = max(cy0 + 2, min(ih, int(round((config.crop_y + config.crop_h) * ih))))
        bgr = bgr[cy0:cy1, cx0:cx1].copy()
        img_meta["orig_width"] = cx1 - cx0
        img_meta["orig_height"] = cy1 - cy0
        img_meta["cropped"] = True
        cropped = True

    ih_cur, iw_cur = bgr.shape[:2]
    page_rotation_deg = 0
    if max(ih_cur, iw_cur) > config.large_sheet_min_px and config.auto_deskew and config.enable_ocr and not cropped:
        page_rotation_deg = detect_page_orientation_90(bgr, ctx=ctx)
        if page_rotation_deg != 0:
            img_meta["raw_width"] = int(iw_cur)
            img_meta["raw_height"] = int(ih_cur)
            bgr = rotate_image_ccw(bgr, page_rotation_deg)
            ih_cur, iw_cur = bgr.shape[:2]
            img_meta["orig_width"] = int(iw_cur)
            img_meta["orig_height"] = int(ih_cur)
    img_meta["page_rotation_deg"] = int(page_rotation_deg)

    return ScanPrepResult(
        bgr=bgr,
        img_meta=img_meta,
        cropped=cropped,
        page_rotation_deg=page_rotation_deg,
    )


__all__ = [
    "ScanPrepResult",
    "_preprocess_vintage_image",
    "_remove_halftone_stipple_bands",
    "_sniff_image_format",
    "align_bgr_work",
    "compute_symbol_normalization",
    "decode_gif_bytes",
    "detect_page_orientation_90",
    "prepare_scan",
    "preprocess_vintage_image",
    "probe_symbol_span_from_image",
    "remove_halftone_stipple_bands",
    "rotate_image_ccw",
]
