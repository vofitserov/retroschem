"""
Zero-RapidOCR, Pure-ONNX Native Schematic Text Detector & OCR Engine.

Replaces RapidOCR's generic Chinese street-sign DBNet (`ch_PP-OCRv3_det`) and
PP-OCRv3 CRNN with a dedicated, ultra-fast, native-scale 5-class `YOLOv11n-Text`
ONNX detector (~5 MB FP16) paired with our vintage electronics-only CRNN
(`electronics_ocr.onnx`).

ZERO `rapidocr_onnxruntime` imports anywhere.
Dependencies: Python stdlib + numpy + cv2 + onnxruntime +
              `backend.vector_decomp.electronics_ocr`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime .venv always includes onnxruntime
    ort = None  # type: ignore[assignment]

from .electronics_ocr import (
    _electronics_token_grammar_bonus,
    is_electronics_ocr_available,
    recognize_general_dual_orientation,
    recognize_general_ocr_crops,
)

# ---------------------------------------------------------------------------
# Single Source of Truth: 5 Schematic Text Detection Classes
# ---------------------------------------------------------------------------

TEXT_CLASS_NAMES: Tuple[str, ...] = (
    "text_H",      # 0: horizontal electronics/alphanumeric label
    "text_V",      # 1: vertical electronics/alphanumeric label (90° rotated)
    "text_sub_H",  # 2: horizontal lowered-subscript RefDes (R57, Q13, C108)
    "text_sub_V",  # 3: vertical lowered-subscript RefDes (C1, C3, R4, C64, R9)
    "text_prose",  # 4: non-electronics title banners, notes, tables, legends
)
TEXT_CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(TEXT_CLASS_NAMES)}
TEXT_ID_TO_CLASS: Dict[int, str] = {i: name for i, name in enumerate(TEXT_CLASS_NAMES)}
NUM_TEXT_CLASSES: int = len(TEXT_CLASS_NAMES)

TEXT_H_CLASS_ID: int = 0
TEXT_V_CLASS_ID: int = 1
TEXT_SUB_H_CLASS_ID: int = 2
TEXT_SUB_V_CLASS_ID: int = 3
TEXT_PROSE_CLASS_ID: int = 4

HORIZONTAL_CLASS_IDS = frozenset({TEXT_H_CLASS_ID, TEXT_SUB_H_CLASS_ID, TEXT_PROSE_CLASS_ID})
VERTICAL_CLASS_IDS = frozenset({TEXT_V_CLASS_ID, TEXT_SUB_V_CLASS_ID})
SUBSCRIPT_CLASS_IDS = frozenset({TEXT_SUB_H_CLASS_ID, TEXT_SUB_V_CLASS_ID})

DEFAULT_YOLO_TEXT_WEIGHTS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "vision_model" / "weights" / "yolov11n_text_circuit.onnx"
)
DEFAULT_IMGSZ: int = 640
DEFAULT_TILE_SIZE: int = 640
DEFAULT_TILE_OVERLAP: int = 192
DEFAULT_CONF_THRESH: float = 0.25
DEFAULT_IOU_THRESH: float = 0.45
DEFAULT_COARSE_MIN_IMAGE_RATIO: float = 2.0
DEFAULT_COARSE_MAX_IMAGE_RATIO: float = 5.0
DEFAULT_COARSE_MIN_BOX_RATIO: float = 0.21
DEFAULT_COARSE_MIN_DIM_RATIO: float = 0.0375

_RE_CLEAN_REFDES = re.compile(
    r"^(?:VR|RV|TC|VC|IC|ZD|TR|CR|[RCQLDTUJXZS])[1-9]\d{0,3}[A-DLR]?$",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Thread-safe ONNX Session Cache & Weights Override (for Gate Eval / Promotion)
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.RLock()
_SESSION_CACHE: Dict[Tuple[str, int], Tuple[Any, Dict[str, Any]]] = {}
_WEIGHTS_OVERRIDE: Optional[Path] = None
_DEFAULT_ENGINE_SINGLETON: Optional["SchematicOCREngine"] = None
_WORKER_ENGINE_POOL: List["SchematicOCREngine"] = []


def set_yolo_text_weights_override(weights_path: Optional[Union[str, Path]]) -> None:
    """Temporarily override default `yolov11n_text_circuit.onnx` path (e.g. during gate eval)."""
    global _WEIGHTS_OVERRIDE
    with _CACHE_LOCK:
        _WEIGHTS_OVERRIDE = Path(weights_path) if weights_path is not None else None


def clear_yolo_text_cache() -> None:
    """Clear all cached YOLO-Text ONNX sessions & engine singletons (atomic promotion / rollback)."""
    global _DEFAULT_ENGINE_SINGLETON
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()
        _DEFAULT_ENGINE_SINGLETON = None
        _WORKER_ENGINE_POOL.clear()


def get_active_yolo_text_weights_path(
    weights_path: Optional[Union[str, Path]] = None,
) -> Path:
    if weights_path is not None:
        return Path(weights_path)
    with _CACHE_LOCK:
        if _WEIGHTS_OVERRIDE is not None:
            return _WEIGHTS_OVERRIDE
    env_p = os.environ.get("YOLO_TEXT_WEIGHTS", "").strip()
    if env_p:
        return Path(env_p)
    return DEFAULT_YOLO_TEXT_WEIGHTS_PATH


def is_yolo_text_available(
    weights_path: Optional[Union[str, Path]] = None,
) -> bool:
    """Return True iff onnxruntime is importable and the YOLO-Text ONNX model exists."""
    if ort is None:
        return False
    return get_active_yolo_text_weights_path(weights_path).is_file()


def _get_or_create_yolo_text_session(
    weights_path: Optional[Union[str, Path]] = None,
    *,
    intra_threads: int = 4,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    if ort is None:
        return None
    p = get_active_yolo_text_weights_path(weights_path)
    if not p.is_file():
        return None
    resolved = p.resolve()
    threads = max(1, int(intra_threads))
    key = (str(resolved), threads)
    with _CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 4
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(resolved),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        inp = session.get_inputs()[0]
        out = session.get_outputs()[0]
        in_shape = inp.shape
        out_shape = out.shape
        input_type = inp.type or "tensor(float)"
        input_dtype = np.float16 if "float16" in input_type else np.float32

        imgsz_h = DEFAULT_IMGSZ
        imgsz_w = DEFAULT_IMGSZ
        supports_dynamic_batch = False
        if len(in_shape) == 4:
            batch_dim = in_shape[0]
            supports_dynamic_batch = (
                batch_dim is None
                or isinstance(batch_dim, str)
                or (isinstance(batch_dim, int) and batch_dim <= 0)
            )
            if isinstance(in_shape[2], int) and in_shape[2] > 0:
                imgsz_h = int(in_shape[2])
            if isinstance(in_shape[3], int) and in_shape[3] > 0:
                imgsz_w = int(in_shape[3])

        meta = {
            "input_name": inp.name,
            "output_name": out.name,
            "input_dtype": input_dtype,
            "imgsz_h": imgsz_h,
            "imgsz_w": imgsz_w,
            "supports_dynamic_batch": supports_dynamic_batch,
            "output_shape": out_shape,
            "weights_path": str(resolved),
        }
        _SESSION_CACHE[key] = (session, meta)
        return session, meta


# ---------------------------------------------------------------------------
# Public Dataclass: TextBoxDet
# ---------------------------------------------------------------------------

@dataclass
class TextBoxDet:
    """Single detected schematic text box from `YOLOv11n-Text`."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in native image pixels
    class_id: int                    # 0..4 (see TEXT_CLASS_NAMES)
    class_name: str                  # "text_H" | "text_V" | "text_sub_H" | "text_sub_V" | "text_prose"
    orientation: str                 # "H" | "V"
    is_subscript: bool               # True for text_sub_H / text_sub_V
    is_prose: bool                   # True for text_prose
    confidence: float                # Detector confidence in [0.0, 1.0]

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)

    @property
    def quad(self) -> List[List[float]]:
        x, y, w, h = self.bbox
        x0, y0 = float(x), float(y)
        x1, y1 = float(x + w), float(y + h)
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    @property
    def cx(self) -> float:
        return self.bbox[0] + 0.5 * self.bbox[2]

    @property
    def cy(self) -> float:
        return self.bbox[1] + 0.5 * self.bbox[3]

    @property
    def area(self) -> int:
        return max(0, self.bbox[2]) * max(0, self.bbox[3])


def _make_text_box_det(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    class_id: int,
    confidence: float,
    img_w: int,
    img_h: int,
) -> Optional[TextBoxDet]:
    ix0 = max(0, min(img_w - 1, int(math.floor(x0))))
    iy0 = max(0, min(img_h - 1, int(math.floor(y0))))
    ix1 = max(ix0 + 1, min(img_w, int(math.ceil(x1))))
    iy1 = max(iy0 + 1, min(img_h, int(math.ceil(y1))))
    bw = ix1 - ix0
    bh = iy1 - iy0
    if bw < 3 or bh < 3:
        return None
    cid = int(class_id)
    if cid < 0 or cid >= NUM_TEXT_CLASSES:
        cid = TEXT_H_CLASS_ID
    cname = TEXT_ID_TO_CLASS[cid]
    orient = "V" if cid in VERTICAL_CLASS_IDS else "H"
    return TextBoxDet(
        bbox=(ix0, iy0, bw, bh),
        class_id=cid,
        class_name=cname,
        orientation=orient,
        is_subscript=(cid in SUBSCRIPT_CLASS_IDS),
        is_prose=(cid == TEXT_PROSE_CLASS_ID),
        confidence=float(confidence),
    )


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------

def _to_rgb_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 4:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    elif img.ndim == 3 and img.shape[2] == 1:
        rgb = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _to_gray_uint8(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        gray = img
    elif img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif img.ndim == 3 and img.shape[2] == 1:
        gray = img[:, :, 0]
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def _pad_tile_to_square(
    rgb: np.ndarray,
    target_h: int,
    target_w: int,
    pad_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Right/bottom-pad a native-scale tile to exact `(target_h, target_w)` with zero scaling."""
    h, w = rgb.shape[:2]
    if h == target_h and w == target_w:
        return rgb
    pad_b = max(0, target_h - h)
    pad_r = max(0, target_w - w)
    padded = cv2.copyMakeBorder(
        rgb,
        0,
        pad_b,
        0,
        pad_r,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = padded[:target_h, :target_w]
    return padded


def _letterbox_rgb(
    rgb: np.ndarray,
    target_h: int,
    target_w: int,
    pad_color: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[np.ndarray, float, float, int, int]:
    """Aspect-preserving letterbox resize for coarse high-DPI large-text overview pass."""
    h0, w0 = rgb.shape[:2]
    r = min(target_h / float(max(1, h0)), target_w / float(max(1, w0)))
    new_w = max(1, int(round(w0 * r)))
    new_h = max(1, int(round(h0 * r)))
    if (new_w, new_h) != (w0, h0):
        interp = cv2.INTER_AREA if r < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)
    else:
        resized = rgb
    dw = (target_w - new_w) / 2.0
    dh = (target_h - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    bottom += target_h - (new_h + top + bottom)
    right += target_w - (new_w + left + right)
    padded = cv2.copyMakeBorder(
        resized,
        max(0, top),
        max(0, bottom),
        max(0, left),
        max(0, right),
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )
    if padded.shape[0] != target_h or padded.shape[1] != target_w:
        padded = padded[:target_h, :target_w]
    return padded, new_w / float(max(1, w0)), new_h / float(max(1, h0)), left, top


# ---------------------------------------------------------------------------
# Ink-Guided Clipped-Glyph Box Snapping (`snap_and_expand_text_box`)
# ---------------------------------------------------------------------------

def _extract_wire_erased_roi_mask(
    roi_gray: np.ndarray,
    char_h: float,
) -> np.ndarray:
    """
    Build a binary uint8 mask (1 = candidate text ink, 0 = paper/wires) for a
    local grayscale ROI around a detected text box. Removes long straight H/V
    schematic wires while preserving thin glyph strokes and minus signs.
    """
    rh, rw = roi_gray.shape[:2]
    if rh < 4 or rw < 4:
        return np.zeros((rh, rw), dtype=np.uint8)

    bg = float(np.percentile(roi_gray, 90))
    thr = min(215, max(120, int(round(bg - 32.0))))
    bw = (roi_gray < thr).astype(np.uint8)
    if int(bw.sum()) < 4:
        return bw

    # Morphologically identify straight H/V wire runs strictly longer than any single glyph
    wire_len = max(24, int(round(1.65 * max(10.0, char_h))))
    wire_mask = np.zeros_like(bw)
    if rw >= wire_len:
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (wire_len, 1))
        wire_mask |= cv2.morphologyEx(bw, cv2.MORPH_OPEN, kh)
    if rh >= wire_len:
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, wire_len))
        wire_mask |= cv2.morphologyEx(bw, cv2.MORPH_OPEN, kv)

    if int(wire_mask.sum()) > 0:
        # Remove only pure wire pixels (1px core), preserving crossing/adjacent glyph ink
        bw = np.where(wire_mask > 0, np.uint8(0), bw)

    # Also prune thin border-touching wire stubs spanning most of the ROI
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if n_lbl <= 1:
        return bw
    cleaned = bw.copy()
    for cid in range(1, n_lbl):
        cx = int(stats[cid, cv2.CC_STAT_LEFT])
        cy = int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        touch_h = (cx <= 0) or (cx + cw >= rw)
        touch_v = (cy <= 0) or (cy + ch >= rh)
        # Long thin horizontal wire stub touching ROI side
        if touch_h and cw >= max(16, int(0.75 * rw)) and ch <= max(4, int(0.20 * char_h)):
            cleaned[labels == cid] = 0
        # Long thin vertical wire stub touching ROI top/bottom
        elif touch_v and ch >= max(16, int(0.75 * rh)) and cw <= max(4, int(0.20 * char_h)):
            cleaned[labels == cid] = 0
        # Giant non-text schematic symbol component touching outer ROI boundary
        elif (touch_h or touch_v) and (cw > max(32, int(1.6 * char_h)) or ch > max(32, int(1.6 * char_h))):
            # Keep only if it overlaps heavily with interior — handled below; giant border-touching blob is symbol
            if cw * ch > int(2.6 * max(16.0, char_h) * max(16.0, char_h)):
                cleaned[labels == cid] = 0
    return cleaned


def _bbox_intersects_any(
    cand_xyxy: Tuple[int, int, int, int],
    other_boxes: Sequence[Tuple[int, int, int, int]],
    min_overlap_frac: float = 0.20,
) -> bool:
    cx0, cy0, cx1, cy1 = cand_xyxy
    c_area = float(max(1, (cx1 - cx0) * (cy1 - cy0)))
    for ox0, oy0, ox1, oy1 in other_boxes:
        ix0 = max(cx0, ox0)
        iy0 = max(cy0, oy0)
        ix1 = min(cx1, ox1)
        iy1 = min(cy1, oy1)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / c_area >= min_overlap_frac:
                return True
    return False


def snap_and_expand_text_box(
    gray: np.ndarray,
    det: TextBoxDet,
    *,
    other_boxes_xyxy: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    max_expand_char_ratio: float = 0.85,
) -> TextBoxDet:
    """
    Ink-guided clipped-glyph box snapping along a detected text box's reading axis.

    Inspects wire-erased ink connected components immediately touching or within
    tight kerning distance along the reading axis (left/right for H/sub_H,
    up/down for V/sub_V) up to `~0.85x` character width to recover:
      - slightly clipped leading prefix letters (`R/C/Q/D/-`)
      - lowered subscript digits (`R57`, `C108`, `C1`, `R9`)
      - clipped trailing unit letters (`P/K/M/V`)

    Strictly guards against:
      - expanding into long wires or schematic symbols
      - merging into adjacent separate detected tokens (`other_boxes_xyxy`)
    """
    if gray is None or gray.size == 0:
        return det
    img_h, img_w = gray.shape[:2]
    x, y, w, h = det.bbox
    if w < 3 or h < 3:
        return det

    # For prose boxes, only perform ultra-conservative stroke-clip check (no word merging)
    is_vert = det.orientation == "V"
    char_h = float(w if is_vert else h)
    # Lowered-subscript RefDes boxes are ~1.25x taller than a single uppercase glyph
    est_char_w = char_h * (0.62 if det.is_subscript else 0.72)
    max_expand_along = (
        min(6, max(2, int(round(0.18 * char_h))))
        if det.is_prose
        else max(8, min(48, int(round(max_expand_char_ratio * est_char_w))))
    )
    max_expand_perp = (
        min(4, max(2, int(round(0.12 * char_h))))
        if det.is_prose
        else max(4, min(22, int(round((0.34 if det.is_subscript else 0.24) * char_h))))
    )

    roi_extra = max(6, int(round(0.35 * est_char_w)))
    if is_vert:
        pad_x = max_expand_perp + 4
        pad_y = max_expand_along + roi_extra
    else:
        pad_x = max_expand_along + roi_extra
        pad_y = max_expand_perp + 4

    rx0 = max(0, x - pad_x)
    ry0 = max(0, y - pad_y)
    rx1 = min(img_w, x + w + pad_x)
    ry1 = min(img_h, y + h + pad_y)
    roi = gray[ry0:ry1, rx0:rx1]
    if roi.size == 0:
        return det

    mask = _extract_wire_erased_roi_mask(roi, char_h)
    n_lbl, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_lbl <= 1:
        return det

    # Work in canonical horizontal reading coordinates (u = reading axis, v = cross axis)
    bx0, by0, bx1, by1 = x, y, x + w, y + h
    bu0, bv0, bu1, bv1 = (by0, bx0, by1, bx1) if is_vert else (bx0, by0, bx1, by1)
    ru0, rv0, ru1, rv1 = (ry0, rx0, ry1, rx1) if is_vert else (rx0, ry0, rx1, ry1)
    span_v = float(max(1, bv1 - bv0))

    # Maximum tight kerning gap for detached leading minus-sign recovery ONLY
    max_minus_gap = 0 if det.is_prose else max(3, int(round(0.30 * est_char_w)))
    max_straddle_expand = max(6, int(round(0.55 * est_char_w)))
    max_cc_u = max(8, int(round(0.95 * est_char_w)))
    max_cc_v = max(10, int(round(1.20 * span_v)))
    others = other_boxes_xyxy or ()

    # Collect valid candidate CCs first so Pass 1 (straddling clipped glyphs) updates
    # bounds before Pass 2 (tightly kerned leading minus sign '-').
    candidates: List[Tuple[int, int, int, int, int, int, int, int, int]] = []
    for cid in range(1, n_lbl):
        cx = rx0 + int(stats[cid, cv2.CC_STAT_LEFT])
        cy = ry0 + int(stats[cid, cv2.CC_STAT_TOP])
        cw = int(stats[cid, cv2.CC_STAT_WIDTH])
        ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 4:
            continue

        cu0, cv0, cu1, cv1 = (cy, cx, cy + ch, cx + cw) if is_vert else (cx, cy, cx + cw, cy + ch)
        cc_u = cu1 - cu0
        cc_v = cv1 - cv0

        # Reject huge components (wires, component bodies, multi-char blobs outside box)
        if cc_u > max_cc_u or cc_v > max_cc_v:
            continue
        # Reject components clipped by the outer ROI boundary along reading axis (external symbol/word)
        if (cu0 <= ru0 + 1 and cu0 < bu0 - 2) or (cu1 >= ru1 - 1 and cu1 > bu1 + 2):
            continue
        # Already completely inside original box
        if cu0 >= bu0 and cu1 <= bu1 and cv0 >= bv0 and cv1 <= bv1:
            continue
        # Must lie within max expansion envelope around original box
        if cu0 < bu0 - max_expand_along or cu1 > bu1 + max_expand_along:
            continue
        if cv0 < bv0 - max_expand_perp or cv1 > bv1 + max_expand_perp:
            continue

        v_inter = max(0, min(cv1, bv1) - max(cv0, bv0))
        v_overlap_ratio = v_inter / float(max(1, cc_v))
        if v_overlap_ratio < 0.65:
            continue

        # Never steal ink already belonging to another detected text box!
        cand_xyxy = (cx, cy, cx + cw, cy + ch)
        if others and _bbox_intersects_any(cand_xyxy, others, min_overlap_frac=0.20):
            continue

        candidates.append((cu0, cv0, cu1, cv1, cc_u, cc_v, area, cx, cy))

    new_u0, new_v0, new_u1, new_v1 = bu0, bv0, bu1, bv1

    # Pass 1: Strictly straddling clipped glyph crossing the reading-axis boundary
    # (must already have >= 25% of its reading-axis width INSIDE the YOLO box so adjacent
    # capacitor plates / IC borders / resistor teeth grazing the outside are NEVER pulled in!)
    remaining: List[Tuple[int, int, int, int, int, int, int, int, int]] = []
    for item in candidates:
        cu0, cv0, cu1, cv1, cc_u, cc_v, area, _cx, _cy = item
        u_inter = max(0, min(cu1, bu1) - max(cu0, bu0))
        inside_u_frac = u_inter / float(max(1, cc_u))
        straddles_u = ((cu0 < bu0 < cu1) or (cu0 < bu1 < cu1)) and inside_u_frac >= 0.25
        if straddles_u:
            if (bu0 - cu0) > max_straddle_expand or (cu1 - bu1) > max_straddle_expand:
                continue
            if cc_v < max(5, int(round(0.32 * span_v))):
                continue
            new_u0 = min(new_u0, cu0)
            new_u1 = max(new_u1, cu1)
            new_v0 = min(new_v0, cv0)
            new_v1 = max(new_v1, cv1)
        else:
            remaining.append(item)

    # Pass 2: Detached leading minus sign (`-`) strictly centered vertically next to box
    if max_minus_gap > 0 and remaining:
        cur_u0, cur_u1 = new_u0, new_u1
        for cu0, cv0, cu1, cv1, cc_u, cc_v, area, _cx, _cy in remaining:
            gap_left = cur_u0 - cu1
            gap_right = cu0 - cur_u1
            is_adjacent_left = 0 <= gap_left <= max_minus_gap
            is_adjacent_right = 0 <= gap_right <= max_minus_gap
            if not (is_adjacent_left or (is_vert and is_adjacent_right)):
                continue

            is_minus_sign = (
                max(3, int(round(0.18 * span_v))) <= cc_u <= int(round(0.65 * span_v))
                and 1 <= cc_v <= max(4, int(round(0.22 * span_v)))
                and cc_u >= int(round(1.7 * cc_v))
                and (bv0 + 0.30 * span_v) <= 0.5 * (cv0 + cv1) <= (bv1 - 0.30 * span_v)
            )
            if not is_minus_sign:
                continue

            new_u0 = min(new_u0, cu0)
            new_u1 = max(new_u1, cu1)

    # Convert back to (x, y, w, h) with tiny 1px breathing margin on any expanded side
    if is_vert:
        nx0 = max(0, new_v0 - (1 if new_v0 < bv0 else 0))
        ny0 = max(0, new_u0 - (1 if new_u0 < bu0 else 0))
        nx1 = min(img_w, new_v1 + (1 if new_v1 > bv1 else 0))
        ny1 = min(img_h, new_u1 + (1 if new_u1 > bu1 else 0))
    else:
        nx0 = max(0, new_u0 - (1 if new_u0 < bu0 else 0))
        ny0 = max(0, new_v0 - (1 if new_v0 < bv0 else 0))
        nx1 = min(img_w, new_u1 + (1 if new_u1 > bu1 else 0))
        ny1 = min(img_h, new_v1 + (1 if new_v1 > bv1 else 0))

    if (nx0, ny0, nx1 - nx0, ny1 - ny0) == det.bbox:
        return det
    return TextBoxDet(
        bbox=(nx0, ny0, max(1, nx1 - nx0), max(1, ny1 - ny0)),
        class_id=det.class_id,
        class_name=det.class_name,
        orientation=det.orientation,
        is_subscript=det.is_subscript,
        is_prose=det.is_prose,
        confidence=det.confidence,
    )


def snap_and_expand_text_boxes(
    gray: np.ndarray,
    dets: Sequence[TextBoxDet],
    *,
    max_expand_char_ratio: float = 0.85,
) -> List[TextBoxDet]:
    """Apply `snap_and_expand_text_box` to all detections with sibling-box collision guards."""
    if not dets:
        return []
    all_xyxy = [d.xyxy for d in dets]
    snapped: List[TextBoxDet] = []
    for i, d in enumerate(dets):
        x0, y0, x1, y1 = all_xyxy[i]
        pad = max(48, max(d.bbox[2], d.bbox[3]))
        nearby = [
            all_xyxy[j]
            for j in range(len(dets))
            if j != i
            and all_xyxy[j][2] >= x0 - pad
            and all_xyxy[j][0] <= x1 + pad
            and all_xyxy[j][3] >= y0 - pad
            and all_xyxy[j][1] <= y1 + pad
        ]
        snapped.append(
            snap_and_expand_text_box(
                gray,
                d,
                other_boxes_xyxy=nearby,
                max_expand_char_ratio=max_expand_char_ratio,
            )
        )
    return snapped


# ---------------------------------------------------------------------------
# YOLOv11n-Text Native-Scale Tiled ONNX Detector
# ---------------------------------------------------------------------------

def _generate_tile_starts(total_len: int, tile_size: int, overlap: int) -> List[int]:
    """Generate evenly spaced tile start offsets covering `[0, total_len]` with >= `overlap`."""
    if total_len <= tile_size:
        return [0]
    step = max(64, tile_size - overlap)
    n_tiles = max(2, int(math.ceil((total_len - tile_size) / float(step))) + 1)
    if n_tiles == 2:
        return [0, total_len - tile_size]
    starts = [int(round(i * (total_len - tile_size) / float(n_tiles - 1))) for i in range(n_tiles)]
    starts[0] = 0
    starts[-1] = total_len - tile_size
    return starts


def _decode_yolo_detect_output(
    raw_pred: np.ndarray,
    conf_thresh: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Decode raw YOLOv11 Detect output tensor `(C, N)` or `(N, C)` where `C = 4 + NUM_TEXT_CLASSES`
    into `(boxes_xyxy, scores, class_ids)` in input tensor coordinates.
    """
    arr = np.asarray(raw_pred, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )
    # Ultralytics Detect export is (4 + nc, num_anchors), e.g. (9, 8400)
    if arr.shape[0] <= 64 and arr.shape[1] > arr.shape[0]:
        arr = arr.T  # -> (N, 4 + nc)

    if arr.shape[1] < 5:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    cls_scores = arr[:, 4 : 4 + NUM_TEXT_CLASSES]
    class_ids = np.argmax(cls_scores, axis=1).astype(np.int32)
    scores = cls_scores[np.arange(arr.shape[0]), class_ids]
    keep = scores >= float(conf_thresh)
    if not np.any(keep):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )

    xywh = arr[keep, :4]
    scores = scores[keep]
    class_ids = class_ids[keep]

    # Pre-cap raw candidates before NMS for extreme speed
    if scores.size > 1200:
        top_idx = np.argpartition(-scores, 1200)[:1200]
        xywh = xywh[top_idx]
        scores = scores[top_idx]
        class_ids = class_ids[top_idx]

    half_w = 0.5 * xywh[:, 2]
    half_h = 0.5 * xywh[:, 3]
    boxes_xyxy = np.stack(
        [
            xywh[:, 0] - half_w,
            xywh[:, 1] - half_h,
            xywh[:, 0] + half_w,
            xywh[:, 1] + half_h,
        ],
        axis=1,
    )
    return boxes_xyxy, scores, class_ids


def _nms_and_dedup_tiled_boxes(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    edge_clipped: np.ndarray,
    *,
    iou_thresh: float = DEFAULT_IOU_THRESH,
) -> List[int]:
    """
    Cross-tile NMS + edge-clip-aware duplicate suppression.

    - Penalizes tile-edge-clipped fragments during sorting so complete interior
      detections from overlapping tiles always win.
    - Suppresses standard overlapping boxes (`IoU >= iou_thresh`) across compatible
      orientation classes (and across all classes if `IoU >= 0.65`).
    - Suppresses edge-clipped fragments heavily contained (`>= 0.68`) inside a
      complete unclipped box of compatible orientation.
    """
    n = int(len(scores))
    if n == 0:
        return []

    # Sort by effective priority: unclipped boxes beat edge-clipped boxes of similar confidence
    eff_scores = scores - np.where(edge_clipped, 0.22, 0.0)
    order = np.argsort(-eff_scores)

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    bw = np.maximum(1.0, x2 - x1)
    bh = np.maximum(1.0, y2 - y1)
    areas = bw * bh
    is_vert = np.isin(class_ids, [TEXT_V_CLASS_ID, TEXT_SUB_V_CLASS_ID])

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        iw = np.maximum(0.0, xx2 - xx1)
        ih = np.maximum(0.0, yy2 - yy1)
        inter = iw * ih
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)

        same_orient = is_vert[rest] == is_vert[i]
        # Containment of `rest` inside kept box `i`
        contain_rest_in_i = inter / np.maximum(1.0, areas[rest])
        # Containment of kept box `i` inside `rest`
        contain_i_in_rest = inter / np.maximum(1.0, areas[i])

        # Standard NMS (tighter across opposite orientations so perpendicular labels crossing near each other survive)
        suppress = np.where(same_orient, iou >= iou_thresh, iou >= max(0.65, iou_thresh + 0.15))

        # Suppress edge-clipped fragment contained inside a complete unclipped detection
        if not bool(edge_clipped[i]):
            suppress |= edge_clipped[rest] & same_orient & (contain_rest_in_i >= 0.65)
            suppress |= edge_clipped[rest] & (contain_rest_in_i >= 0.82)

        # Suppress minor cross-tile jitter sub-box of the exact same token (same perpendicular height)
        perp_ratio = np.where(
            is_vert[i],
            np.minimum(bw[i], bw[rest]) / np.maximum(bw[i], bw[rest]),
            np.minimum(bh[i], bh[rest]) / np.maximum(bh[i], bh[rest]),
        )
        area_ratio = np.maximum(areas[i], areas[rest]) / np.maximum(1.0, np.minimum(areas[i], areas[rest]))
        suppress |= same_orient & (contain_rest_in_i >= 0.85) & (perp_ratio >= 0.72) & (area_ratio <= 1.45)
        suppress |= same_orient & (contain_i_in_rest >= 0.88) & (perp_ratio >= 0.78) & (area_ratio <= 1.35)

        order = rest[~suppress]

    return keep


class YoloTextDetector:
    """
    Pure-ONNX 5-class `YOLOv11n-Text` native-scale tiled detector.

    Runs native `1.0x` pixel-scale overlapping tiles (`tile_size=640`, `overlap=192`)
    with zero downscaling on all standard crops & schematic tiles, plus an optional
    1-tile coarse large-text rescue pass on large/high-DPI tiles (`max(w, h) >= 2.0 * tile_sz`)
    to capture oversized unclipped headers/part-numbers spanning a large fraction of a tile.
    """

    def __init__(
        self,
        weights_path: Optional[Union[str, Path]] = None,
        *,
        tile_size: int = DEFAULT_TILE_SIZE,
        overlap: int = DEFAULT_TILE_OVERLAP,
        conf_thresh: float = DEFAULT_CONF_THRESH,
        iou_thresh: float = DEFAULT_IOU_THRESH,
        enable_coarse_large_text_pass: bool = True,
        coarse_min_image_ratio: float = DEFAULT_COARSE_MIN_IMAGE_RATIO,
        coarse_max_image_ratio: float = DEFAULT_COARSE_MAX_IMAGE_RATIO,
        coarse_min_box_ratio: float = DEFAULT_COARSE_MIN_BOX_RATIO,
        coarse_min_image_dim: Optional[int] = None,
        coarse_min_box_span: Optional[int] = None,
        batch_size: int = 8,
        intra_threads: int = 4,
    ) -> None:
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.enable_coarse_large_text_pass = bool(enable_coarse_large_text_pass)
        self.coarse_min_image_ratio = float(coarse_min_image_ratio)
        self.coarse_max_image_ratio = float(coarse_max_image_ratio)
        self.coarse_min_box_ratio = float(coarse_min_box_ratio)
        self.coarse_min_image_dim = int(coarse_min_image_dim) if coarse_min_image_dim is not None else None
        self.coarse_min_box_span = int(coarse_min_box_span) if coarse_min_box_span is not None else None
        self.batch_size = max(1, int(batch_size))
        self.intra_threads = max(1, int(intra_threads))
        self.no_downscale = True

    def is_available(self) -> bool:
        return is_yolo_text_available(self.weights_path)

    def _run_batch(
        self,
        session: Any,
        meta: Dict[str, Any],
        tiles_rgb: List[np.ndarray],
    ) -> List[np.ndarray]:
        if not tiles_rgb:
            return []
        inp_name = str(meta["input_name"])
        out_name = str(meta["output_name"])
        inp_dtype = meta["input_dtype"]
        dyn_batch = bool(meta["supports_dynamic_batch"])

        outputs: List[np.ndarray] = []
        step = self.batch_size if dyn_batch else 1
        for start in range(0, len(tiles_rgb), step):
            chunk = tiles_rgb[start : start + step]
            # (B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1]
            arr = np.stack(chunk, axis=0)
            blob = np.ascontiguousarray(arr.transpose(0, 3, 1, 2), dtype=np.float32) * (1.0 / 255.0)
            if inp_dtype == np.float16:
                blob = blob.astype(np.float16)
            pred = session.run([out_name], {inp_name: blob})[0]
            for bi in range(len(chunk)):
                outputs.append(pred[bi])
        return outputs

    def detect(
        self,
        image: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
        snap_boxes: bool = True,
    ) -> List[TextBoxDet]:
        """Run native-scale tiled YOLO-Text detection and optional ink-guided snapping."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []
        loaded = _get_or_create_yolo_text_session(
            self.weights_path,
            intra_threads=self.intra_threads,
        )
        if loaded is None:
            return []
        session, meta = loaded

        rgb = _to_rgb_uint8(image)
        img_h, img_w = rgb.shape[:2]
        if img_h < 6 or img_w < 6:
            return []

        conf = float(self.conf_thresh if conf_thresh is None else conf_thresh)
        iou = float(self.iou_thresh if iou_thresh is None else iou_thresh)
        imgsz_h = int(meta["imgsz_h"])
        imgsz_w = int(meta["imgsz_w"])
        tile_sz = min(self.tile_size, imgsz_h, imgsz_w)
        if tile_sz <= 0:
            tile_sz = DEFAULT_IMGSZ

        # Estimate paper background color from border/90th percentile for clean padding
        gray = _to_gray_uint8(image)
        paper_val = int(np.clip(round(float(np.percentile(gray[::4, ::4], 90))), 220, 255))
        pad_color = (paper_val, paper_val, paper_val)

        # Build native-scale tile jobs: (tile_rgb, x0, y0, valid_w, valid_h, scale_x, scale_y, pad_l, pad_t, is_coarse)
        jobs: List[Tuple[np.ndarray, int, int, int, int, float, float, int, int, bool]] = []

        # Auto-select slightly wider tile window ONLY on huge multi-thousand-px raw pages
        # when median stroke scale is giant; keep exact 1.0x native scale for <=2400px inputs!
        eff_tile_w = tile_sz
        eff_tile_h = tile_sz
        if max(img_h, img_w) > 2400:
            # Estimate coarse ink density & scale so raw huge sheets never explode tile count
            # while still running at native 1.0x unless page exceeds 4000px
            eff_tile_w = tile_sz
            eff_tile_h = tile_sz

        xs = _generate_tile_starts(img_w, eff_tile_w, self.overlap)
        ys = _generate_tile_starts(img_h, eff_tile_h, self.overlap)
        multi_tile = (len(xs) * len(ys)) > 1

        for y0 in ys:
            y1 = min(img_h, y0 + eff_tile_h)
            for x0 in xs:
                x1 = min(img_w, x0 + eff_tile_w)
                # Fast blank-tile skip on multi-tile sheets
                if multi_tile:
                    sub_g = gray[y0:y1:4, x0:x1:4]
                    if sub_g.size > 0 and int(np.count_nonzero(sub_g < 215)) < 4:
                        continue
                crop_rgb = rgb[y0:y1, x0:x1]
                padded = _pad_tile_to_square(crop_rgb, imgsz_h, imgsz_w, pad_color=pad_color)
                jobs.append((padded, x0, y0, x1 - x0, y1 - y0, 1.0, 1.0, 0, 0, False))

        # Optional 1-tile coarse overview for large/high-DPI tiles where oversized
        # headers/part-numbers span a substantial fraction of a single native tile.
        coarse_min_dim = (
            self.coarse_min_image_dim
            if self.coarse_min_image_dim is not None
            else int(round(self.coarse_min_image_ratio * tile_sz))
        )
        coarse_max_dim = int(round(self.coarse_max_image_ratio * tile_sz))
        coarse_min_span = (
            float(self.coarse_min_box_span)
            if self.coarse_min_box_span is not None
            else float(round(self.coarse_min_box_ratio * tile_sz))
        )
        coarse_min_short = max(12.0, DEFAULT_COARSE_MIN_DIM_RATIO * tile_sz)
        if (
            self.enable_coarse_large_text_pass
            and max(img_h, img_w) >= coarse_min_dim
            and max(img_h, img_w) <= coarse_max_dim
        ):
            lb_rgb, sx, sy, pl, pt = _letterbox_rgb(rgb, imgsz_h, imgsz_w, pad_color=pad_color)
            jobs.append((lb_rgb, 0, 0, img_w, img_h, sx, sy, pl, pt, True))

        if not jobs:
            return []

        raw_preds = self._run_batch(session, meta, [j[0] for j in jobs])

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_cids: List[np.ndarray] = []
        all_clipped: List[np.ndarray] = []

        for pred, (_im, tx0, ty0, vw, vh, sx, sy, pl, pt, is_coarse) in zip(raw_preds, jobs):
            b_xyxy, sc, cids = _decode_yolo_detect_output(pred, conf)
            if b_xyxy.shape[0] == 0:
                continue

            if is_coarse:
                gx0 = (b_xyxy[:, 0] - pl) / sx
                gy0 = (b_xyxy[:, 1] - pt) / sy
                gx1 = (b_xyxy[:, 2] - pl) / sx
                gy1 = (b_xyxy[:, 3] - pt) / sy
                # Keep only genuinely large text labels from coarse pass (native tiles handle normal/small text!)
                spans = np.maximum(gx1 - gx0, gy1 - gy0)
                min_dims = np.minimum(gx1 - gx0, gy1 - gy0)
                keep_large = (spans >= coarse_min_span) & (min_dims >= coarse_min_short)
                if not np.any(keep_large):
                    continue
                gx0, gy0, gx1, gy1 = gx0[keep_large], gy0[keep_large], gx1[keep_large], gy1[keep_large]
                sc = sc[keep_large]
                cids = cids[keep_large]
                clipped = np.zeros(sc.shape[0], dtype=np.bool_)
            else:
                # Clip to valid (unpadded) tile region first
                bx0 = np.clip(b_xyxy[:, 0], 0.0, float(vw))
                by0 = np.clip(b_xyxy[:, 1], 0.0, float(vh))
                bx1 = np.clip(b_xyxy[:, 2], 0.0, float(vw))
                by1 = np.clip(b_xyxy[:, 3], 0.0, float(vh))
                valid = ((bx1 - bx0) >= 3.0) & ((by1 - by0) >= 3.0)
                if not np.any(valid):
                    continue
                bx0, by0, bx1, by1 = bx0[valid], by0[valid], bx1[valid], by1[valid]
                sc = sc[valid]
                cids = cids[valid]

                # Mark boxes touching an INTERIOR tile seam (so overlapping tiles' unclipped boxes beat them!)
                clipped = (
                    ((tx0 > 0) & (bx0 <= 4.0))
                    | ((ty0 > 0) & (by0 <= 4.0))
                    | ((tx0 + vw < img_w) & (bx1 >= float(vw) - 4.0))
                    | ((ty0 + vh < img_h) & (by1 >= float(vh) - 4.0))
                )
                gx0 = bx0 + float(tx0)
                gy0 = by0 + float(ty0)
                gx1 = bx1 + float(tx0)
                gy1 = by1 + float(ty0)

            gx0 = np.clip(gx0, 0.0, float(img_w))
            gy0 = np.clip(gy0, 0.0, float(img_h))
            gx1 = np.clip(gx1, 0.0, float(img_w))
            gy1 = np.clip(gy1, 0.0, float(img_h))

            all_boxes.append(np.stack([gx0, gy0, gx1, gy1], axis=1))
            all_scores.append(sc)
            all_cids.append(cids)
            all_clipped.append(clipped)

        if not all_boxes:
            return []

        cat_boxes = np.concatenate(all_boxes, axis=0)
        cat_scores = np.concatenate(all_scores, axis=0)
        cat_cids = np.concatenate(all_cids, axis=0)
        cat_clipped = np.concatenate(all_clipped, axis=0)

        keep_idx = _nms_and_dedup_tiled_boxes(
            cat_boxes,
            cat_scores,
            cat_cids,
            cat_clipped,
            iou_thresh=iou,
        )

        dets: List[TextBoxDet] = []
        for idx in keep_idx:
            cid = int(cat_cids[idx])
            if not include_prose and cid == TEXT_PROSE_CLASS_ID:
                continue
            det = _make_text_box_det(
                float(cat_boxes[idx, 0]),
                float(cat_boxes[idx, 1]),
                float(cat_boxes[idx, 2]),
                float(cat_boxes[idx, 3]),
                cid,
                float(cat_scores[idx]),
                img_w,
                img_h,
            )
            if det is not None:
                dets.append(det)

        # Deterministic reading-order sort (top-to-bottom bands, then left-to-right)
        dets.sort(key=lambda d: (d.bbox[1] // 16, d.bbox[0], d.bbox[1]))

        if snap_boxes and dets:
            dets = snap_and_expand_text_boxes(gray, dets)

        return dets


# ---------------------------------------------------------------------------
# Pure-ONNX Drop-In SchematicOCREngine (Zero RapidOCR!)
# ---------------------------------------------------------------------------

def _pick_best_sub_view(
    t_strip: str,
    c_strip: float,
    t_raw: str,
    c_raw: float,
) -> Tuple[str, float]:
    """Select the cleaner recognition between border-stripped and raw views for subscript boxes."""
    if not t_strip and not t_raw:
        return "", 0.0
    if not t_strip:
        return t_raw, c_raw
    if not t_raw:
        return t_strip, c_strip
    if t_strip == t_raw:
        return t_strip, max(c_strip, c_raw)

    s_strip = c_strip + _electronics_token_grammar_bonus(t_strip)
    s_raw = c_raw + _electronics_token_grammar_bonus(t_raw)
    if _RE_CLEAN_REFDES.fullmatch(re.sub(r"\s+", "", t_strip)):
        s_strip += 0.06
    if _RE_CLEAN_REFDES.fullmatch(re.sub(r"\s+", "", t_raw)):
        s_raw += 0.06
    # Slight preference for stripped view when tied (removes intruding wire slivers)
    if s_raw > s_strip + 0.03:
        return t_raw, c_raw
    return t_strip, c_strip


class SchematicOCREngine:
    """
    100% RapidOCR-free schematic OCR engine combining:
      1. `YoloTextDetector` (`yolov11n_text_circuit.onnx`, 5 native schematic text classes)
      2. Ink-guided clipped-glyph snapping (`snap_and_expand_text_boxes`)
      3. `electronics_ocr.onnx` batched horizontal + dual-orientation vertical CRNN

    Drop-in compatible with:
      - `detect_boxes(...)` & `recognize_boxes(...)` & `detect_and_recognize(...)`
      - `text_recognizer(crops) -> (List[Tuple[str, float]], elapsed_sec)`
      - `__call__(img, use_det=True, use_cls=False, use_rec=True) -> ([[quad, text, score], ...], [det_ms, 0.0, rec_ms])`
    """

    no_downscale: bool = True
    engine_name: str = "schematic_onnx_ocr"

    def __init__(
        self,
        *,
        yolo_weights_path: Optional[Union[str, Path]] = None,
        ocr_weights_path: Optional[Union[str, Path]] = None,
        tile_size: int = DEFAULT_TILE_SIZE,
        overlap: int = DEFAULT_TILE_OVERLAP,
        conf_thresh: float = DEFAULT_CONF_THRESH,
        iou_thresh: float = DEFAULT_IOU_THRESH,
        enable_coarse_large_text_pass: bool = True,
        intra_threads: int = 4,
        batch_size: int = 32,
    ) -> None:
        self.detector = YoloTextDetector(
            weights_path=yolo_weights_path,
            tile_size=tile_size,
            overlap=overlap,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            enable_coarse_large_text_pass=enable_coarse_large_text_pass,
            intra_threads=intra_threads,
        )
        self.ocr_weights_path = Path(ocr_weights_path) if ocr_weights_path is not None else None
        self.batch_size = max(1, int(batch_size))
        self.use_text_det = True
        self.use_angle_cls = False
        self.min_height = 8

    def is_available(self) -> bool:
        return self.detector.is_available() and is_electronics_ocr_available(self.ocr_weights_path)

    def detect_boxes(
        self,
        img_bgr_or_gray: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
        snap_boxes: bool = True,
    ) -> List[TextBoxDet]:
        """Detect schematic text boxes at native pixel resolution (zero downscaling)."""
        return self.detector.detect(
            img_bgr_or_gray,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            include_prose=include_prose,
            snap_boxes=snap_boxes,
        )

    def recognize_boxes(
        self,
        gray_or_bgr: np.ndarray,
        boxes: Sequence[TextBoxDet],
        *,
        strip_borders: bool = True,
        batch_size: Optional[int] = None,
    ) -> List[Tuple[TextBoxDet, str, float, str]]:
        """
        Recognize all detected boxes in batched ONNX forward passes:
          - Single batched `recognize_general_ocr_crops` for `text_H` / `text_sub_H` / `text_prose`
          - Single batched `recognize_general_dual_orientation` (`V` vs `V_DOWN`) for `text_V` / `text_sub_V`
          - Smart dual-view (stripped + raw) comparison on `text_sub_H` / `text_sub_V` and empty/low-conf reads

        Returns a list aligned 1-to-1 with `boxes` of `(det, text, score, direction)`
        where `direction` is `"H"`, `"V"`, or `"V_DOWN"`.
        """
        n = len(boxes)
        if n == 0 or gray_or_bgr is None or gray_or_bgr.size == 0:
            return []

        gray = _to_gray_uint8(gray_or_bgr)
        img_h, img_w = gray.shape[:2]
        bs = int(batch_size or self.batch_size)

        h_indices: List[int] = []
        h_crops: List[np.ndarray] = []
        v_indices: List[int] = []
        v_crops_90cw: List[np.ndarray] = []

        for i, det in enumerate(boxes):
            x, y, w, h = det.bbox
            # Small 2px context margin preserves anti-aliased stroke edges without adding wires
            pad = 2
            x0 = max(0, x - pad)
            y0 = max(0, y - pad)
            x1 = min(img_w, x + w + pad)
            y1 = min(img_h, y + h + pad)
            crop = gray[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            if det.orientation == "V":
                v_indices.append(i)
                v_crops_90cw.append(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
            else:
                h_indices.append(i)
                h_crops.append(crop)

        out_texts: List[str] = [""] * n
        out_scores: List[float] = [0.0] * n
        out_dirs: List[str] = [d.orientation for d in boxes]

        # 1. Batched Horizontal recognition
        if h_crops:
            h_res = recognize_general_ocr_crops(
                h_crops,
                strip_borders=strip_borders,
                weights_path=self.ocr_weights_path,
                batch_size=bs,
            )
            raw_retry_pos: List[int] = []
            raw_retry_crops: List[np.ndarray] = []
            for local_idx, (orig_idx, (txt, sc)) in enumerate(zip(h_indices, h_res)):
                out_texts[orig_idx] = txt
                out_scores[orig_idx] = float(sc)
                out_dirs[orig_idx] = "H"
                # Multi-view raw check on subscripts or low-conf/empty stripped reads
                if strip_borders and (
                    boxes[orig_idx].is_subscript
                    or not txt
                    or float(sc) < 0.78
                ):
                    raw_retry_pos.append(orig_idx)
                    raw_retry_crops.append(h_crops[local_idx])

            if raw_retry_crops:
                raw_res = recognize_general_ocr_crops(
                    raw_retry_crops,
                    strip_borders=False,
                    weights_path=self.ocr_weights_path,
                    batch_size=bs,
                )
                for orig_idx, (t_raw, c_raw) in zip(raw_retry_pos, raw_res):
                    best_t, best_c = _pick_best_sub_view(
                        out_texts[orig_idx],
                        out_scores[orig_idx],
                        t_raw,
                        float(c_raw),
                    )
                    out_texts[orig_idx] = best_t
                    out_scores[orig_idx] = best_c

        # 2. Batched Vertical dual-orientation (`V` bottom-to-top vs `V_DOWN` top-to-bottom)
        if v_crops_90cw:
            v_res = recognize_general_dual_orientation(
                v_crops_90cw,
                strip_borders=strip_borders,
                weights_path=self.ocr_weights_path,
                batch_size=bs,
            )
            v_retry_pos: List[int] = []
            v_retry_crops: List[np.ndarray] = []
            for local_idx, (orig_idx, (txt, sc, vdir)) in enumerate(zip(v_indices, v_res)):
                out_texts[orig_idx] = txt
                out_scores[orig_idx] = float(sc)
                out_dirs[orig_idx] = vdir
                if strip_borders and (
                    boxes[orig_idx].is_subscript
                    or not txt
                    or float(sc) < 0.78
                ):
                    v_retry_pos.append(orig_idx)
                    v_retry_crops.append(v_crops_90cw[local_idx])

            if v_retry_crops:
                v_raw_res = recognize_general_dual_orientation(
                    v_retry_crops,
                    strip_borders=False,
                    weights_path=self.ocr_weights_path,
                    batch_size=bs,
                )
                for orig_idx, (t_raw, c_raw, dir_raw) in zip(v_retry_pos, v_raw_res):
                    best_t, best_c = _pick_best_sub_view(
                        out_texts[orig_idx],
                        out_scores[orig_idx],
                        t_raw,
                        float(c_raw),
                    )
                    if best_t == t_raw and (best_t != out_texts[orig_idx] or best_c > out_scores[orig_idx]):
                        out_dirs[orig_idx] = dir_raw
                    out_texts[orig_idx] = best_t
                    out_scores[orig_idx] = best_c

        return [
            (boxes[i], out_texts[i], out_scores[i], out_dirs[i])
            for i in range(n)
        ]

    def detect_and_recognize(
        self,
        img_bgr_or_gray: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
        snap_boxes: bool = True,
        strip_borders: bool = True,
    ) -> Tuple[List[Tuple[TextBoxDet, str, float, str]], Dict[str, float]]:
        """Run full detection + snapping + batched recognition and return rich results + timings."""
        t0 = time.perf_counter()
        boxes = self.detect_boxes(
            img_bgr_or_gray,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            include_prose=include_prose,
            snap_boxes=snap_boxes,
        )
        t1 = time.perf_counter()
        recognized = self.recognize_boxes(
            img_bgr_or_gray,
            boxes,
            strip_borders=strip_borders,
        )
        t2 = time.perf_counter()
        timings = {
            "det_ms": (t1 - t0) * 1000.0,
            "rec_ms": (t2 - t1) * 1000.0,
            "total_ms": (t2 - t0) * 1000.0,
        }
        return recognized, timings

    def text_recognizer(
        self,
        crops: Sequence[np.ndarray],
        *,
        strip_borders: bool = False,
    ) -> Tuple[List[Tuple[str, float]], float]:
        """
        100% pure `electronics_ocr` drop-in replacement for RapidOCR's `text_recognizer(crops)`.

        Returns `(results, elapsed_sec)` where `results` is a list of `(text, score)` tuples
        aligned 1-to-1 with `crops`.
        """
        t0 = time.perf_counter()
        if not crops:
            return [], 0.0
        res = recognize_general_ocr_crops(
            crops,
            strip_borders=strip_borders,
            weights_path=self.ocr_weights_path,
            batch_size=self.batch_size,
        )
        # If raw mode produced empty/weak reads on border-noisy crops, rescue with border-stripping
        if not strip_borders:
            retry_idx = [i for i, (txt, sc) in enumerate(res) if not txt or float(sc) < 0.55]
            if retry_idx:
                retry_res = recognize_general_ocr_crops(
                    [crops[i] for i in retry_idx],
                    strip_borders=True,
                    weights_path=self.ocr_weights_path,
                    batch_size=self.batch_size,
                )
                for i, (t_s, c_s) in zip(retry_idx, retry_res):
                    best_t, best_c = _pick_best_sub_view(t_s, float(c_s), res[i][0], float(res[i][1]))
                    res[i] = (best_t, best_c)
        elapsed_s = time.perf_counter() - t0
        return res, elapsed_s

    def __call__(
        self,
        img: np.ndarray,
        use_det: bool = True,
        use_cls: bool = False,
        use_rec: bool = True,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
        snap_boxes: bool = True,
        strip_borders: bool = True,
        box_thresh: Optional[float] = None,
        text_score: Optional[float] = None,
        **_kwargs: Any,
    ) -> Tuple[Optional[List[List[Any]]], List[float]]:
        """
        Drop-in callable API returning `([[quad, text, score], ...], [det_ms, 0.0, rec_ms])`.
        """
        if img is None or not isinstance(img, np.ndarray) or img.size == 0:
            return None, [0.0, 0.0, 0.0]

        eff_conf = conf_thresh if conf_thresh is not None else box_thresh
        min_text_score = float(text_score) if text_score is not None else 0.0

        if not use_det and use_rec:
            t0 = time.perf_counter()
            rec_list, _ = self.text_recognizer([img], strip_borders=strip_borders)
            rec_ms = (time.perf_counter() - t0) * 1000.0
            txt, sc = rec_list[0] if rec_list else ("", 0.0)
            if not txt or sc < min_text_score:
                return None, [0.0, 0.0, rec_ms]
            h, w = img.shape[:2]
            quad = [[0.0, 0.0], [float(w), 0.0], [float(w), float(h)], [0.0, float(h)]]
            return [[quad, txt, float(sc)]], [0.0, 0.0, rec_ms]

        t0 = time.perf_counter()
        boxes = self.detect_boxes(
            img,
            conf_thresh=eff_conf,
            iou_thresh=iou_thresh,
            include_prose=include_prose,
            snap_boxes=snap_boxes,
        )
        t1 = time.perf_counter()
        det_ms = (t1 - t0) * 1000.0

        if not boxes:
            return None, [det_ms, 0.0, 0.0]

        if not use_rec:
            out_det = [[b.quad, "", float(b.confidence)] for b in boxes]
            return out_det, [det_ms, 0.0, 0.0]

        recognized = self.recognize_boxes(img, boxes, strip_borders=strip_borders)
        rec_ms = (time.perf_counter() - t1) * 1000.0

        out: List[List[Any]] = []
        for det, txt, sc, _direction in recognized:
            if not txt or float(sc) < min_text_score:
                continue
            out.append([det.quad, txt, float(sc)])

        return (out if out else None), [det_ms, 0.0, rec_ms]


# ---------------------------------------------------------------------------
# Process-Wide Singleton & Thread-Safe Worker Pool Helpers
# ---------------------------------------------------------------------------

def get_schematic_ocr_engine(
    *,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    iou_thresh: float = DEFAULT_IOU_THRESH,
) -> SchematicOCREngine:
    """Return process-wide cached `SchematicOCREngine` singleton."""
    global _DEFAULT_ENGINE_SINGLETON
    with _CACHE_LOCK:
        if _DEFAULT_ENGINE_SINGLETON is None:
            _DEFAULT_ENGINE_SINGLETON = SchematicOCREngine(
                conf_thresh=conf_thresh,
                iou_thresh=iou_thresh,
                intra_threads=4,
            )
        return _DEFAULT_ENGINE_SINGLETON


def get_schematic_ocr_worker_engines(n_workers: int) -> List[SchematicOCREngine]:
    """Return `n_workers` bounded-thread `SchematicOCREngine` instances for parallel tiling."""
    n_req = max(1, min(int(n_workers), 4))
    if n_req == 1:
        return [get_schematic_ocr_engine()]
    with _CACHE_LOCK:
        while len(_WORKER_ENGINE_POOL) < n_req:
            _WORKER_ENGINE_POOL.append(SchematicOCREngine(intra_threads=2))
        return list(_WORKER_ENGINE_POOL[:n_req])
