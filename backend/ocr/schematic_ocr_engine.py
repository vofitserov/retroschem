"""Pure-ONNX native-scale schematic text detector and OCR engine (`YOLOv11n-Text` + `electronics_ocr`).

Stage: Stage 2 (Offline OCR & Text Removal — Native-Scale Tiled Text Detection & Batched
CRNN Recognition); shared with Stage 1 (orientation detection) and Stage 3 (IC/port OCR).

Provides `YoloTextDetector` (5-class tiled ONNX detector with cross-tile NMS and optional
coarse large-text pass), `SchematicOCREngine`, and process-wide singleton/worker-pool accessors.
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

from . import electronics_ocr as _electronics_ocr
from .classify import electronics_domain_bonus
from .primitives import (
    RE_CLEAN_REFDES as _RE_CLEAN_REFDES,
    to_gray_uint8 as _to_gray_uint8,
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

# ---------------------------------------------------------------------------
# Thread-safe ONNX Session Cache & Weights Override (for Gate Eval / Promotion)
# ---------------------------------------------------------------------------

_CACHE_LOCK = threading.RLock()
_SESSION_CACHE: Dict[Tuple[str, int], Tuple[Any, Dict[str, Any]]] = {}
_WEIGHTS_OVERRIDE: Optional[Path] = None
_DEFAULT_ENGINE_SINGLETON: Optional["SchematicOCREngine"] = None
_WORKER_ENGINE_POOL: List["SchematicOCREngine"] = []


def set_yolo_text_weights_override(weights_path: Optional[Union[str, Path]]) -> None:
    """Set or clear the process-wide override path for `yolov11n_text_circuit.onnx`.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Weights Configuration).
    Inputs: `weights_path` (`Optional[Union[str, Path]]`; `None` clears the override).
    Outputs: None; updates `_WEIGHTS_OVERRIDE` under `_CACHE_LOCK`.
    """
    global _WEIGHTS_OVERRIDE
    with _CACHE_LOCK:
        _WEIGHTS_OVERRIDE = Path(weights_path) if weights_path is not None else None


def clear_yolo_text_cache() -> None:
    """Clear cached YOLO-Text ONNX sessions, engine singleton, and worker pool.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Cache Management).
    Inputs: None.
    Outputs: None; empties `_SESSION_CACHE`, `_WORKER_ENGINE_POOL`, and resets `_DEFAULT_ENGINE_SINGLETON` under `_CACHE_LOCK`.
    """
    global _DEFAULT_ENGINE_SINGLETON
    with _CACHE_LOCK:
        _SESSION_CACHE.clear()
        _DEFAULT_ENGINE_SINGLETON = None
        _WORKER_ENGINE_POOL.clear()


def get_active_yolo_text_weights_path(
    weights_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the active `yolov11n_text_circuit.onnx` weights path by precedence.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Weights Resolution).
    Inputs: `weights_path` (`Optional[Union[str, Path]]` explicit override).
    Outputs: Resolved `Path` (explicit > `_WEIGHTS_OVERRIDE` > `YOLO_TEXT_WEIGHTS` env > `DEFAULT_YOLO_TEXT_WEIGHTS_PATH`).
    """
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
    """Check whether ONNX Runtime is importable and the target YOLO-Text model exists on disk.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Availability Guard).
    Inputs: `weights_path` (`Optional[Union[str, Path]]` optional model path).
    Outputs: `True` iff `onnxruntime` is available and the resolved `.onnx` file exists.
    """
    if ort is None:
        return False
    return get_active_yolo_text_weights_path(weights_path).is_file()


def _get_or_create_yolo_text_session(
    weights_path: Optional[Union[str, Path]] = None,
    *,
    intra_threads: int = 4,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Retrieve or lazily initialize a cached CPU ONNX Runtime session for `YOLOv11n-Text`.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Session Provisioning).
    Inputs: `weights_path` (`Optional[Union[str, Path]]`), `intra_threads` (`int`, clamped >=1).
    Outputs: `(session, meta)` tuple (cached by `(resolved_path, threads)`), or `None` if unavailable.
    """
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
    """Single detected schematic text box emitted by `YOLOv11n-Text`.

    Stage: Stage 2 (Offline OCR & Text Removal — Text Detection Schema).
    """

    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in native image pixels
    class_id: int                    # 0..4 (see TEXT_CLASS_NAMES)
    class_name: str                  # "text_H" | "text_V" | "text_sub_H" | "text_sub_V" | "text_prose"
    orientation: str                 # "H" | "V"
    is_subscript: bool               # True for text_sub_H / text_sub_V
    is_prose: bool                   # True for text_prose
    confidence: float                # Detector confidence in [0.0, 1.0]

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        """Return the bounding box in `(x0, y0, x1, y1)` pixel coordinates.

        Stage: Stage 2 (Offline OCR & Text Removal — Detection Geometry Accessor).
        Inputs: `self` (`TextBoxDet` with `bbox` in native image `work_px`).
        Outputs: `Tuple[int, int, int, int]` `(x, y, x + w, y + h)`.
        """
        x, y, w, h = self.bbox
        return (x, y, x + w, y + h)

    @property
    def quad(self) -> List[List[float]]:
        """Return the axis-aligned bounding box as a 4-corner polygon quad.

        Stage: Stage 2 (Offline OCR & Text Removal — Detection Geometry Accessor).
        Inputs: `self` (`TextBoxDet` with `bbox` in native image `work_px`).
        Outputs: `List[List[float]]` of 4 `[x, y]` corners ordered clockwise from top-left.
        """
        x, y, w, h = self.bbox
        x0, y0 = float(x), float(y)
        x1, y1 = float(x + w), float(y + h)
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    @property
    def cx(self) -> float:
        """Return the horizontal center coordinate of `self.bbox` in pixels.

        Stage: Stage 2 (Offline OCR & Text Removal — Detection Geometry Accessor).
        Inputs: `self` (`TextBoxDet`).
        Outputs: `float` horizontal center `x + 0.5 * w`.
        """
        return self.bbox[0] + 0.5 * self.bbox[2]

    @property
    def cy(self) -> float:
        """Return the vertical center coordinate of `self.bbox` in pixels.

        Stage: Stage 2 (Offline OCR & Text Removal — Detection Geometry Accessor).
        Inputs: `self` (`TextBoxDet`).
        Outputs: `float` vertical center `y + 0.5 * h`.
        """
        return self.bbox[1] + 0.5 * self.bbox[3]

    @property
    def area(self) -> int:
        """Return the clamped non-negative pixel area of `self.bbox`.

        Stage: Stage 2 (Offline OCR & Text Removal — Detection Geometry Accessor).
        Inputs: `self` (`TextBoxDet`).
        Outputs: `int` pixel area `max(0, w) * max(0, h)`.
        """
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
    """Clamp float xyxy coordinates to image bounds and construct a validated `TextBoxDet`.

    Stage: Stage 2 (Offline OCR & Text Removal — Detection Postprocessing).
    Inputs: `x0, y0, x1, y1` (`float` px), `class_id` (`int`), `confidence` (`float`), `img_w, img_h` (`int`).
    Outputs: `TextBoxDet` with derived orientation/subscript/prose flags, or `None` if width or height < 3 px.
    """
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
    """Convert a 2D grayscale, 1-ch, BGR, or BGRA image array to `uint8` RGB.

    Stage: Stage 2 (Offline OCR & Text Removal — Detector Input Normalization).
    Inputs: `img` (`np.ndarray`, shape `(H, W)` or `(H, W, 1|3|4)`).
    Outputs: 3-channel `uint8` RGB `np.ndarray` of shape `(H, W, 3)`.
    """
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


def _pad_tile_to_square(
    rgb: np.ndarray,
    target_h: int,
    target_w: int,
    pad_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Right- and bottom-pad a native-scale RGB tile to `(target_h, target_w)` without scaling.

    Stage: Stage 2 (Offline OCR & Text Removal — Native-Scale Tile Preparation).
    Inputs: `rgb` (`(H, W, 3)` uint8 RGB), `target_h`/`target_w` (`int`), `pad_color` (`Tuple[int, int, int]`).
    Outputs: `(target_h, target_w, 3)` uint8 RGB `np.ndarray` preserving exact `(0, 0)` pixel coordinates.
    """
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
    """Resize and center-pad an RGB image while preserving aspect ratio for the coarse text pass.

    Stage: Stage 2 (Offline OCR & Text Removal — Coarse Large-Text Overview Preparation).
    Inputs: `rgb` (`(H, W, 3)` uint8 RGB), `target_h`/`target_w` (`int`), `pad_color` (`Tuple[int, int, int]`).
    Outputs: `(padded_rgb, sx, sy, pad_left, pad_top)` mapping source pixels to letterboxed tensor coordinates.
    """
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
# YOLOv11n-Text Native-Scale Tiled ONNX Detector
# ---------------------------------------------------------------------------

_TileJob = Tuple[np.ndarray, int, int, int, int, float, float, int, int, bool]


def _decode_tiled_job_predictions(
    raw_preds: Sequence[np.ndarray],
    jobs: Sequence[_TileJob],
    conf: float,
    img_w: int,
    img_h: int,
    coarse_min_span: float,
    coarse_min_short: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Decode batched per-tile YOLO outputs into global image coordinates with seam-clip flags.

    Stage: Stage 2 (Offline OCR & Text Removal — Tiled Detection Coordinate Merging).
    Inputs: `raw_preds` (`Sequence[np.ndarray]`), `jobs` (`Sequence[_TileJob]`), `conf` (`float`), `img_w`/`img_h` (`int`), `coarse_min_span`/`coarse_min_short` (`float`).
    Outputs: Concatenated `(boxes_xyxy, scores, class_ids, edge_clipped)` arrays in global `work_px`, or `None` if no boxes survive.
    """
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
            spans = np.maximum(gx1 - gx0, gy1 - gy0)
            min_dims = np.minimum(gx1 - gx0, gy1 - gy0)
            keep_large = (spans >= coarse_min_span) & (min_dims >= coarse_min_short)
            if not np.any(keep_large):
                continue
            gx0, gy0, gx1, gy1 = gx0[keep_large], gy0[keep_large], gx1[keep_large], gy1[keep_large]
            sc, cids = sc[keep_large], cids[keep_large]
            clipped = np.zeros(sc.shape[0], dtype=np.bool_)
        else:
            bx0 = np.clip(b_xyxy[:, 0], 0.0, float(vw))
            by0 = np.clip(b_xyxy[:, 1], 0.0, float(vh))
            bx1 = np.clip(b_xyxy[:, 2], 0.0, float(vw))
            by1 = np.clip(b_xyxy[:, 3], 0.0, float(vh))
            valid = ((bx1 - bx0) >= 3.0) & ((by1 - by0) >= 3.0)
            if not np.any(valid):
                continue
            bx0, by0, bx1, by1 = bx0[valid], by0[valid], bx1[valid], by1[valid]
            sc, cids = sc[valid], cids[valid]
            clipped = (
                ((tx0 > 0) & (bx0 <= 4.0))
                | ((ty0 > 0) & (by0 <= 4.0))
                | ((tx0 + vw < img_w) & (bx1 >= float(vw) - 4.0))
                | ((ty0 + vh < img_h) & (by1 >= float(vh) - 4.0))
            )
            gx0, gy0 = bx0 + float(tx0), by0 + float(ty0)
            gx1, gy1 = bx1 + float(tx0), by1 + float(ty0)

        gx0 = np.clip(gx0, 0.0, float(img_w))
        gy0 = np.clip(gy0, 0.0, float(img_h))
        gx1 = np.clip(gx1, 0.0, float(img_w))
        gy1 = np.clip(gy1, 0.0, float(img_h))

        all_boxes.append(np.stack([gx0, gy0, gx1, gy1], axis=1))
        all_scores.append(sc)
        all_cids.append(cids)
        all_clipped.append(clipped)

    if not all_boxes:
        return None
    return (
        np.concatenate(all_boxes, axis=0),
        np.concatenate(all_scores, axis=0),
        np.concatenate(all_cids, axis=0),
        np.concatenate(all_clipped, axis=0),
    )

def _generate_tile_starts(total_len: int, tile_size: int, overlap: int) -> List[int]:
    """Compute evenly spaced 1D tile start offsets covering `[0, total_len]` with at least `overlap`.

    Stage: Stage 2 (Offline OCR & Text Removal — Native-Scale Tile Grid Planning).
    Inputs: `total_len` (`int` image span in px), `tile_size` (`int`), `overlap` (`int` min overlap in px).
    Outputs: `List[int]` of start coordinates starting at `0` and ending at `total_len - tile_size` (or `[0]`).
    """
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
    """Decode a raw `YOLOv11n-Text` output tensor into thresholded `(boxes_xyxy, scores, class_ids)`.

    Stage: Stage 2 (Offline OCR & Text Removal — Single-Tile Detection Decoding).
    Inputs: `raw_pred` (`np.ndarray`, shape `(C, N)` or `(N, C)` or `(1, C, N)`), `conf_thresh` (`float`).
    Outputs: `(boxes_xyxy, scores, class_ids)` in input tensor pixel coordinates, capped to top 1200 candidates.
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
    """Run cross-tile NMS and edge-clip-aware duplicate suppression across merged text boxes.

    Stage: Stage 2 (Offline OCR & Text Removal — Cross-Tile Detection Deduplication).
    Inputs: `boxes_xyxy` (`(N, 4)` float px), `scores` (`(N,)`), `class_ids` (`(N,)`), `edge_clipped` (`(N,)` bool), `iou_thresh` (`float`).
    Outputs: `List[int]` indices of kept detections prioritizing unclipped interior boxes over tile-edge fragments.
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
    """Pure-ONNX 5-class `YOLOv11n-Text` native-scale tiled schematic text detector.

    Stage: Stage 2 (Offline OCR & Text Removal — Tiled Neural Text Detection); shared with
    Stage 1 orientation detection and Stage 3 IC/port OCR.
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
        """Configure tiled detection geometry, score thresholds, coarse overview pass, and threading.

        Stage: Stage 2 (Offline OCR & Text Removal — Detector Construction).
        Inputs: Optional `weights_path`, `tile_size`/`overlap` (`int` px), `conf_thresh`/`iou_thresh` (`float`), coarse-pass ratios/overrides, `batch_size`, `intra_threads`.
        Outputs: Initializes `self` configuration attributes (ONNX session is loaded lazily on `detect`).
        """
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
        """Check whether this detector's YOLO-Text ONNX model and runtime are available.

        Stage: Stage 2 (Offline OCR & Text Removal — Detector Readiness Check).
        Inputs: `self` (`YoloTextDetector`).
        Outputs: `bool` delegated to `is_yolo_text_available(self.weights_path)`.
        """
        return is_yolo_text_available(self.weights_path)

    def _run_batch(
        self,
        session: Any,
        meta: Dict[str, Any],
        tiles_rgb: List[np.ndarray],
    ) -> List[np.ndarray]:
        """Run chunked ONNX Runtime inference on padded RGB tiles normalized to `[0, 1]`.

        Stage: Stage 2 (Offline OCR & Text Removal — Detector Batched Inference).
        Inputs: `session` (ORT session), `meta` (`Dict[str, Any]` tensor metadata), `tiles_rgb` (`List[np.ndarray]` of `(H, W, 3)` uint8 tiles).
        Outputs: `List[np.ndarray]` of raw per-tile detector output tensors aligned 1-to-1 with `tiles_rgb`.
        """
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

    def _build_detection_jobs(
        self,
        rgb: np.ndarray,
        gray: np.ndarray,
        imgsz_h: int,
        imgsz_w: int,
        tile_sz: int,
    ) -> Tuple[List[_TileJob], float, float]:
        """Build native-scale ink-bearing tile jobs plus an optional coarse overview job.

        Stage: Stage 2 (Offline OCR & Text Removal — Detector Tile Job Construction).
        Inputs: `rgb` (`(H, W, 3)` uint8), `gray` (`(H, W)` uint8), `imgsz_h`/`imgsz_w`/`tile_sz` (`int` px).
        Outputs: `(jobs, coarse_min_span, coarse_min_short)` skipping blank tiles on multi-tile grids.
        """
        img_h, img_w = rgb.shape[:2]
        paper_val = int(np.clip(round(float(np.percentile(gray[::4, ::4], 90))), 220, 255))
        pad_color = (paper_val, paper_val, paper_val)

        xs = _generate_tile_starts(img_w, tile_sz, self.overlap)
        ys = _generate_tile_starts(img_h, tile_sz, self.overlap)
        multi_tile = (len(xs) * len(ys)) > 1

        jobs: List[_TileJob] = []
        for y0 in ys:
            y1 = min(img_h, y0 + tile_sz)
            for x0 in xs:
                x1 = min(img_w, x0 + tile_sz)
                if multi_tile:
                    sub_g = gray[y0:y1:4, x0:x1:4]
                    if sub_g.size > 0 and int(np.count_nonzero(sub_g < 215)) < 4:
                        continue
                padded = _pad_tile_to_square(rgb[y0:y1, x0:x1], imgsz_h, imgsz_w, pad_color=pad_color)
                jobs.append((padded, x0, y0, x1 - x0, y1 - y0, 1.0, 1.0, 0, 0, False))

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
            and coarse_min_dim <= max(img_h, img_w) <= coarse_max_dim
        ):
            lb_rgb, sx, sy, pl, pt = _letterbox_rgb(rgb, imgsz_h, imgsz_w, pad_color=pad_color)
            jobs.append((lb_rgb, 0, 0, img_w, img_h, sx, sy, pl, pt, True))

        return jobs, coarse_min_span, coarse_min_short

    def detect(
        self,
        image: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
    ) -> List[TextBoxDet]:
        """Detect schematic text boxes at native pixel resolution with cross-tile NMS.

        Stage: Stage 2 (Offline OCR & Text Removal — Full Tiled Detection Entrypoint; shared with Stages 1 & 3).
        Inputs: `image` (`np.ndarray`, 2D gray or 3/4-ch BGR/BGRA in `work_px`), optional `conf_thresh`/`iou_thresh` (`float`), `include_prose` (`bool`).
        Outputs: Reading-order sorted `List[TextBoxDet]` in native image pixel coordinates.
        """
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
        imgsz_h, imgsz_w = int(meta["imgsz_h"]), int(meta["imgsz_w"])
        tile_sz = min(self.tile_size, imgsz_h, imgsz_w)
        if tile_sz <= 0:
            tile_sz = DEFAULT_IMGSZ

        gray = _to_gray_uint8(image)
        jobs, coarse_min_span, coarse_min_short = self._build_detection_jobs(
            rgb, gray, imgsz_h, imgsz_w, tile_sz
        )
        if not jobs:
            return []

        raw_preds = self._run_batch(session, meta, [j[0] for j in jobs])
        decoded = _decode_tiled_job_predictions(
            raw_preds, jobs, conf, img_w, img_h, coarse_min_span, coarse_min_short
        )
        if decoded is None:
            return []
        cat_boxes, cat_scores, cat_cids, cat_clipped = decoded

        keep_idx = _nms_and_dedup_tiled_boxes(
            cat_boxes, cat_scores, cat_cids, cat_clipped, iou_thresh=iou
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

        dets.sort(key=lambda d: (d.bbox[1] // 16, d.bbox[0], d.bbox[1]))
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
    """Choose the higher-scoring read between border-stripped and raw crop views.

    Stage: Stage 2 (Offline OCR & Text Removal — Dual-View Subscript/Low-Conf Selection).
    Inputs: `t_strip`/`c_strip` (`str`, `float` from stripped view), `t_raw`/`c_raw` (`str`, `float` from raw view).
    Outputs: Winning `(text, confidence)` tuple scored by confidence + domain bonus + clean-RefDes prior.
    """
    if not t_strip and not t_raw:
        return "", 0.0
    if not t_strip:
        return t_raw, c_raw
    if not t_raw:
        return t_strip, c_strip
    if t_strip == t_raw:
        return t_strip, max(c_strip, c_raw)

    s_strip = c_strip + electronics_domain_bonus(t_strip, compact=True)
    s_raw = c_raw + electronics_domain_bonus(t_raw, compact=True)
    if _RE_CLEAN_REFDES.fullmatch(re.sub(r"\s+", "", t_strip)):
        s_strip += 0.06
    if _RE_CLEAN_REFDES.fullmatch(re.sub(r"\s+", "", t_raw)):
        s_raw += 0.06
    # Slight preference for stripped view when tied (removes intruding wire slivers)
    if s_raw > s_strip + 0.03:
        return t_raw, c_raw
    return t_strip, c_strip


class SchematicOCREngine:
    """Pure-ONNX schematic OCR engine pairing `YoloTextDetector` with `electronics_ocr`.

    Stage: Stage 2 (Offline OCR & Text Removal — Primary Detect+Recognize Engine); shared with
    Stage 1 (orientation detection) and Stage 3 (IC-pin, port, and oversized-IC OCR).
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
        """Initialize the coupled `YoloTextDetector` and CRNN recognizer settings.

        Stage: Stage 2 (Offline OCR & Text Removal — Engine Initialization).
        Inputs: Optional `yolo_weights_path`/`ocr_weights_path`, tiling & NMS thresholds, `enable_coarse_large_text_pass`, `intra_threads`, `batch_size`.
        Outputs: Initializes `self.detector` and recognizer parameters for lazy ONNX execution.
        """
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
        """Return True iff both `YoloTextDetector` and `electronics_ocr` ONNX models are available.

        Stage: Stage 2 (Offline OCR & Text Removal — Engine Readiness Check).
        Inputs: `self` (`SchematicOCREngine`).
        Outputs: `bool` indicating full pure-ONNX detector + recognizer readiness.
        """
        return self.detector.is_available() and _electronics_ocr.is_electronics_ocr_available(self.ocr_weights_path)

    def detect_boxes(
        self,
        img_bgr_or_gray: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
    ) -> List[TextBoxDet]:
        """Detect schematic text boxes at native pixel resolution without downscaling.

        Stage: Stage 1, Stage 2 & Stage 3 (Text Box Detection Entrypoint).
        Inputs: `img_bgr_or_gray` (`np.ndarray`, 2D/3D image in `work_px`), optional `conf_thresh`/`iou_thresh`, `include_prose` (`bool`).
        Outputs: `List[TextBoxDet]` delegated to `self.detector.detect`.
        """
        return self.detector.detect(
            img_bgr_or_gray,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            include_prose=include_prose,
        )

    def _extract_oriented_crops(
        self,
        gray: np.ndarray,
        boxes: Sequence[TextBoxDet],
    ) -> Tuple[List[int], List[np.ndarray], List[int], List[np.ndarray]]:
        """Slice 2 px-padded horizontal crops and 90° CW-rotated vertical crops for CRNN batching.

        Stage: Stage 2 (Offline OCR & Text Removal — Crop Extraction by Orientation).
        Inputs: `gray` (`(H, W)` uint8 grayscale in `work_px`), `boxes` (`Sequence[TextBoxDet]`).
        Outputs: `(h_indices, h_crops, v_indices, v_crops_90cw)` partitioned by `det.orientation`.
        """
        img_h, img_w = gray.shape[:2]
        h_indices: List[int] = []
        h_crops: List[np.ndarray] = []
        v_indices: List[int] = []
        v_crops_90cw: List[np.ndarray] = []
        for i, det in enumerate(boxes):
            x, y, w, h = det.bbox
            crop = gray[max(0, y - 2) : min(img_h, y + h + 2), max(0, x - 2) : min(img_w, x + w + 2)]
            if crop.size == 0:
                continue
            if det.orientation == "V":
                v_indices.append(i)
                v_crops_90cw.append(cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE))
            else:
                h_indices.append(i)
                h_crops.append(crop)
        return h_indices, h_crops, v_indices, v_crops_90cw

    def _run_oriented_rec_pass(
        self,
        boxes: Sequence[TextBoxDet],
        indices: Sequence[int],
        crops: Sequence[np.ndarray],
        out_texts: List[str],
        out_scores: List[float],
        out_dirs: List[str],
        *,
        dual_orient: bool,
        strip_borders: bool,
        batch_size: int,
    ) -> None:
        """Run one batched H or dual-orientation V CRNN pass with raw-view retry on subscripts/weak reads.

        Stage: Stage 2 (Offline OCR & Text Removal — Oriented Batched Recognition).
        Inputs: `boxes`, `indices`/`crops` for one orientation, preallocated output lists, `dual_orient`/`strip_borders` (`bool`), `batch_size` (`int`).
        Outputs: None; populates `out_texts`, `out_scores`, and `out_dirs` in place at `indices`.
        """
        if not crops:
            return
        fn = (
            _electronics_ocr.recognize_general_dual_orientation
            if dual_orient
            else _electronics_ocr.recognize_general_ocr_crops
        )
        first_res = fn(crops, strip_borders=strip_borders, weights_path=self.ocr_weights_path, batch_size=batch_size)
        retry_pos: List[int] = []
        retry_crops: List[np.ndarray] = []
        for local_idx, (orig_idx, item) in enumerate(zip(indices, first_res)):
            txt, sc = item[0], float(item[1])
            out_texts[orig_idx] = txt
            out_scores[orig_idx] = sc
            out_dirs[orig_idx] = item[2] if dual_orient else "H"
            if strip_borders and (boxes[orig_idx].is_subscript or not txt or sc < 0.78):
                retry_pos.append(orig_idx)
                retry_crops.append(crops[local_idx])

        if retry_crops:
            raw_res = fn(retry_crops, strip_borders=False, weights_path=self.ocr_weights_path, batch_size=batch_size)
            for orig_idx, item in zip(retry_pos, raw_res):
                t_raw, c_raw = item[0], float(item[1])
                best_t, best_c = _pick_best_sub_view(out_texts[orig_idx], out_scores[orig_idx], t_raw, c_raw)
                if dual_orient and best_t == t_raw and (best_t != out_texts[orig_idx] or best_c > out_scores[orig_idx]):
                    out_dirs[orig_idx] = item[2]
                out_texts[orig_idx] = best_t
                out_scores[orig_idx] = best_c

    def recognize_boxes(
        self,
        gray_or_bgr: np.ndarray,
        boxes: Sequence[TextBoxDet],
        *,
        strip_borders: bool = True,
        batch_size: Optional[int] = None,
    ) -> List[Tuple[TextBoxDet, str, float, str]]:
        """Recognize detected horizontal and vertical text boxes via batched CRNN passes.

        Stage: Stage 2 (Offline OCR & Text Removal — Batched Box Recognition).
        Inputs: `gray_or_bgr` (`np.ndarray` in `work_px`), `boxes` (`Sequence[TextBoxDet]`), `strip_borders` (`bool`), optional `batch_size` (`int`).
        Outputs: `List[Tuple[TextBoxDet, str, float, str]]` of `(det, text, score, direction)` aligned 1-to-1 with `boxes`.
        """
        n = len(boxes)
        if n == 0 or gray_or_bgr is None or gray_or_bgr.size == 0:
            return []

        gray = _to_gray_uint8(gray_or_bgr)
        bs = int(batch_size or self.batch_size)
        h_indices, h_crops, v_indices, v_crops_90cw = self._extract_oriented_crops(gray, boxes)

        out_texts: List[str] = [""] * n
        out_scores: List[float] = [0.0] * n
        out_dirs: List[str] = [d.orientation for d in boxes]

        self._run_oriented_rec_pass(
            boxes, h_indices, h_crops, out_texts, out_scores, out_dirs,
            dual_orient=False, strip_borders=strip_borders, batch_size=bs,
        )
        self._run_oriented_rec_pass(
            boxes, v_indices, v_crops_90cw, out_texts, out_scores, out_dirs,
            dual_orient=True, strip_borders=strip_borders, batch_size=bs,
        )
        return [(boxes[i], out_texts[i], out_scores[i], out_dirs[i]) for i in range(n)]

    def detect_and_recognize(
        self,
        img_bgr_or_gray: np.ndarray,
        *,
        conf_thresh: Optional[float] = None,
        iou_thresh: Optional[float] = None,
        include_prose: bool = True,
        strip_borders: bool = True,
    ) -> Tuple[List[Tuple[TextBoxDet, str, float, str]], Dict[str, float]]:
        """Run end-to-end native-scale box detection and batched CRNN recognition with timings.

        Stage: Stage 2 (Offline OCR & Text Removal — Primary Detect+Recognize API).
        Inputs: `img_bgr_or_gray` (`np.ndarray` in `work_px`), optional `conf_thresh`/`iou_thresh`, `include_prose`/`strip_borders` (`bool`).
        Outputs: `(recognized_list, timings_dict)` with `(det, text, score, direction)` entries and `det_ms`/`rec_ms`/`total_ms`.
        """
        t0 = time.perf_counter()
        boxes = self.detect_boxes(
            img_bgr_or_gray,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
            include_prose=include_prose,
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
        """Recognize pre-cropped text patches using `electronics_ocr` with border-stripped fallback on weak reads.

        Stage: Stage 2 & Stage 3 (Direct Crop Recognizer Interface).
        Inputs: `crops` (`Sequence[np.ndarray]` text crops), `strip_borders` (`bool`).
        Outputs: `(results, elapsed_sec)` where `results` is a 1-to-1 `List[Tuple[str, float]]` of `(text, score)`.
        """
        t0 = time.perf_counter()
        if not crops:
            return [], 0.0
        res = _electronics_ocr.recognize_general_ocr_crops(
            crops,
            strip_borders=strip_borders,
            weights_path=self.ocr_weights_path,
            batch_size=self.batch_size,
        )
        # If raw mode produced empty/weak reads on border-noisy crops, rescue with border-stripping
        if not strip_borders:
            retry_idx = [i for i, (txt, sc) in enumerate(res) if not txt or float(sc) < 0.55]
            if retry_idx:
                retry_res = _electronics_ocr.recognize_general_ocr_crops(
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
        strip_borders: bool = True,
        box_thresh: Optional[float] = None,
        text_score: Optional[float] = None,
        **_kwargs: Any,
    ) -> Tuple[Optional[List[List[Any]]], List[float]]:
        """Execute legacy-compatible callable OCR supporting detect-only, rec-only, or full modes.

        Stage: Stage 2 & Stage 3 (Drop-In Callable OCR Interface).
        Inputs: `img` (`np.ndarray`), `use_det`/`use_cls`/`use_rec` (`bool`), optional detection/score thresholds (`conf_thresh`, `box_thresh`, `text_score`).
        Outputs: `(results_or_None, [det_ms, 0.0, rec_ms])` with `[quad, text, score]` rows in `img` pixel coordinates.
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
    """Return the process-wide lazily initialized `SchematicOCREngine` singleton.

    Stage: Stage 2 (Offline OCR & Text Removal — Engine Singleton Factory).
    Inputs: `conf_thresh`, `iou_thresh` (`float` defaults applied on first initialization).
    Outputs: Cached `SchematicOCREngine` instance stored in `_DEFAULT_ENGINE_SINGLETON`.
    """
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
    """Return a pool of up to 4 bounded-thread `SchematicOCREngine` instances for parallel tiling.

    Stage: Stage 2 (Offline OCR & Text Removal — Parallel Tile Worker Provisioning).
    Inputs: `n_workers` (`int` requested worker count, clamped to `[1, 4]`).
    Outputs: `List[SchematicOCREngine]` (singleton for 1 worker, or lazily expanded `_WORKER_ENGINE_POOL[:n_req]`).
    """
    n_req = max(1, min(int(n_workers), 4))
    if n_req == 1:
        return [get_schematic_ocr_engine()]
    with _CACHE_LOCK:
        while len(_WORKER_ENGINE_POOL) < n_req:
            _WORKER_ENGINE_POOL.append(SchematicOCREngine(intra_threads=2))
        return list(_WORKER_ENGINE_POOL[:n_req])
