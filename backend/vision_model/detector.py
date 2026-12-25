"""
Zero-PyTorch ONNX Runtime inference module for the YOLOv11n-pose vintage circuit
symbol + pin-keypoint + junction + crossing detector.

Stage: Stage 3 (Pure ONNX Symbol Detector — YOLOv11n-pose).
Dependencies: Python stdlib + numpy + cv2 + onnxruntime + backend.vision_model.schema.
Safe to import and run inside the lean runtime `.venv` (no torch/ultralytics required).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model.onnx_runtime import (
    SESSION_LOCK as _SESSION_LOCK,
    clear_session_cache as _clear_shared_session_cache,
    get_or_create_session as _get_shared_session,
    input_supports_dynamic_batch as _input_supports_dynamic_batch,
    is_onnxruntime_available as _is_onnxruntime_available,
    parse_input_dtype as _parse_input_dtype,
    to_rgb as _to_rgb,
)
from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_PIN_COUNT,
    CLASS_PIN_NAMES,
    COMPONENT_CLASS_IDS,
    CROSSING_CLASS_ID,
    CRYSTAL_CLASS_ID,
    EXT_PORT_CLASS_ID,
    IC_PIN_CLASS_ID,
    ID_TO_CLASS,
    JUNCTION_CLASS_ID,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
    SWITCH_PIN_CLASS_ID,
    TRANSFORMER_CLASS_ID,
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)
from backend.vision_model.tile_geometry import (
    compute_tile_windows,
    infer_rotation_from_keypoints,
    merge_collinear_ic_detections,
)
from backend.vision_model.tile_stitcher import (
    CRYSTAL_SUPPRESSED_TYPES,
    _compute_iou_and_contain_matrices,
    compute_crystal_cross_class_suppressed,
    suppress_crystal_cross_class_conflicts,
)

DEFAULT_WEIGHTS_PATH: Path = (
    Path(__file__).resolve().parent / "weights" / "yolov11n_pose_circuit.onnx"
)
DEFAULT_IMGSZ: int = 640
_DETECTOR_CACHE_NS: str = "detector"


def _build_detector_meta(session: Any, resolved: Path) -> Dict[str, Any]:
    """Inspect a YOLOv11n-pose ONNX session and extract normalized runtime metadata.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Session Metadata).
    Inputs: ``session`` ``onnxruntime.InferenceSession`` and ``resolved`` weights ``Path``.
    Outputs: Metadata dict with input/output tensor names, ``input_dtype``, ``imgsz_h``/``imgsz_w``,
        ``supports_dynamic_batch``, ``model_name``, ``output_shape``, and inferred ``model_num_classes``.
    """
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    in_shape = inp.shape
    imgsz_h = DEFAULT_IMGSZ
    imgsz_w = DEFAULT_IMGSZ
    if len(in_shape) == 4:
        if isinstance(in_shape[2], int) and in_shape[2] > 0:
            imgsz_h = int(in_shape[2])
        if isinstance(in_shape[3], int) and in_shape[3] > 0:
            imgsz_w = int(in_shape[3])

    out_shape = out.shape
    model_num_classes: Optional[int] = None
    kpt_channels = NUM_KEYPOINTS * KPT_DIMS
    if len(out_shape) == 3:
        d1, d2 = out_shape[1], out_shape[2]
        if isinstance(d1, int) and d1 > 4 + kpt_channels and (not isinstance(d2, int) or d1 < d2):
            model_num_classes = int(d1) - 4 - kpt_channels
        elif isinstance(d2, int) and d2 > 4 + kpt_channels:
            model_num_classes = int(d2) - 4 - kpt_channels
    elif len(out_shape) == 2:
        d0, d1 = out_shape[0], out_shape[1]
        if isinstance(d0, int) and d0 > 4 + kpt_channels and (not isinstance(d1, int) or d0 < d1):
            model_num_classes = int(d0) - 4 - kpt_channels
        elif isinstance(d1, int) and d1 > 4 + kpt_channels:
            model_num_classes = int(d1) - 4 - kpt_channels

    return {
        "input_name": inp.name,
        "output_name": out.name,
        "input_dtype": _parse_input_dtype(inp),
        "imgsz_h": imgsz_h,
        "imgsz_w": imgsz_w,
        "supports_dynamic_batch": _input_supports_dynamic_batch(inp),
        "model_name": resolved.name,
        "output_shape": out_shape,
        "model_num_classes": model_num_classes,
    }


def _get_or_create_session(weights_path: Path) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Thread-safely load and cache a detector ``onnxruntime.InferenceSession``.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Session Management).
    Inputs: ``weights_path`` path to ``yolov11n_pose_circuit.onnx``.
    Outputs: ``(session, meta)`` tuple from shared ORT cache under ``_DETECTOR_CACHE_NS``, or ``None``.
    """
    return _get_shared_session(
        weights_path,
        namespace=_DETECTOR_CACHE_NS,
        build_meta=_build_detector_meta,
    )


def clear_session_cache() -> None:
    """Thread-safely evict all cached detector ONNX Runtime sessions.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Session Management).
    Inputs: None.
    Outputs: ``None``; clears the ``_DETECTOR_CACHE_NS`` namespace in shared session cache.
    """
    _clear_shared_session_cache(_DETECTOR_CACHE_NS)


def _letterbox(
    rgb: np.ndarray,
    target_h: int,
    target_w: int,
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, float, int, int]:
    """Ultralytics-compatible aspect-preserving letterbox resize to ``(target_h, target_w)``.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Input Preprocessing).
    Inputs: ``rgb`` ``(H, W, 3)`` ``uint8`` RGB crop in ``tile_px``/``work_px``, target
        network size ``(target_h, target_w)`` (typically ``640x640``), and RGB ``pad_color``.
    Outputs: ``(padded_rgb, scale_x, scale_y, pad_left, pad_top)`` so letterbox coordinates
        invert via ``((x_lb - pad_left) / scale_x, (y_lb - pad_top) / scale_y)``.
    """
    h0, w0 = rgb.shape[:2]
    r = min(target_h / float(h0), target_w / float(w0))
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

    # Guarantee exact (target_h, target_w) even on odd rounding edge cases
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

    scale_x = new_w / float(w0)
    scale_y = new_h / float(h0)
    return padded, scale_x, scale_y, left, top


def _nms_single(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    """Run greedy single-class NMS on xyxy boxes sorted by descending score.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: ``boxes_xyxy`` ``(N, 4)`` float array, ``scores`` ``(N,)`` float array, and
        ``iou_threshold`` suppression cutoff.
    Outputs: List of kept integer indices ordered by descending confidence score.
    """
    if len(scores) == 0:
        return []
    order = np.argsort(-scores)
    keep: List[int] = []
    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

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
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 1e-6, inter / union, 0.0)
        order = rest[iou <= iou_threshold]
    return keep


def _compute_tile_windows(
    img_w: int,
    img_h: int,
    tile_size: int,
    overlap: float,
) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping ``(x0, y0, x1, y1)`` tile windows covering an image.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Uniform Tiling Helper).
    Inputs: Sheet dimensions ``(img_w, img_h)``, ``tile_size`` in px, and ``overlap`` fraction.
    Outputs: List of ``(x0, y0, x1, y1)`` integer tile rectangles in sheet px.
    """
    _, _, windows = compute_tile_windows(img_w, img_h, tile_size, overlap)
    return [w.rect for w in windows]


@dataclass(frozen=True)
class _DetectThresholds:
    """Resolved per-call detection confidence and NMS thresholds."""

    comp_thr: float
    junc_thr: float
    cross_thr: float
    cp_thr: float
    ip_thr: float
    sp_thr: float
    comp_iou: float
    jc_iou: float
    ip_iou: float
    sp_iou: float

    @property
    def min_any_conf(self) -> float:
        """Return the minimum confidence threshold across all detection heads for pre-filtering.

        Stage: Stage 3 (Pure ONNX Symbol Detector — Threshold Resolution).
        Inputs: ``self`` resolved per-class confidence thresholds.
        Outputs: Minimum float threshold across component, junction, crossing, cap_plus, ic_pin, and switch_pin.
        """
        return min(self.comp_thr, self.junc_thr, self.cross_thr, self.cp_thr, self.ip_thr, self.sp_thr)


def _extract_point_box_and_center(
    box: np.ndarray,
    kpt0: np.ndarray,
    pad: float = 4.0,
) -> Tuple[Tuple[int, int, int, int], float, float]:
    """Decode an integer ``(x, y, w, h)`` bbox and keypoint-0-refined center for point classes.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Auxiliary Point Decoding).
    Inputs: ``box`` ``(4,)`` xyxy float array in image px, ``kpt0`` ``(3,)`` ``(x, y, conf)``
        center keypoint, and ``pad`` bbox containment tolerance in px.
    Outputs: ``(bbox_xywh, px, py)`` using ``kpt0`` when ``kconf >= 0.30`` inside padded box,
        otherwise falling back to the geometric box center.
    """
    x1, y1, x2, y2 = box
    bx = int(round(float(x1)))
    by = int(round(float(y1)))
    bw = max(1, int(round(float(x2 - x1))))
    bh = max(1, int(round(float(y2 - y1))))
    bbox = (bx, by, bw, bh)

    kx, ky, kconf = float(kpt0[0]), float(kpt0[1]), float(kpt0[2])
    if (
        kconf >= 0.30
        and (x1 - pad) <= kx <= (x2 + pad)
        and (y1 - pad) <= ky <= (y2 + pad)
    ):
        return bbox, kx, ky
    return bbox, 0.5 * float(x1 + x2), 0.5 * float(y1 + y2)


class VisionDetector:
    """
    ONNX Runtime inference wrapper for YOLOv11n-pose circuit symbol, pin-keypoint,
    junction, and wire-crossing detection.

    Gracefully degrades (returns None) when weights are absent or onnxruntime is
    unavailable so callers can fall back to deterministic vector detection.
    """

    def __init__(
        self,
        weights_path: Optional[Path | str] = None,
        *,
        conf_threshold: float = 0.25,
        junction_conf_threshold: float = 0.25,
        crossing_conf_threshold: float = 0.25,
        cap_plus_conf_threshold: float = 0.25,
        ic_pin_conf_threshold: float = 0.25,
        switch_pin_conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        jc_iou_threshold: float = 0.30,
        ic_pin_iou_threshold: float = 0.35,
        switch_pin_iou_threshold: float = 0.35,
        cross_class_iou_threshold: float = 0.72,
        jc_min_dist_px: float = 12.0,
        ic_pin_min_dist_px: float = 6.0,
        switch_pin_min_dist_px: float = 10.0,
        tile_trigger_px: int = 1100,
        tile_size: int = 896,
        tile_overlap: float = 0.28,
    ) -> None:
        """Configure YOLOv11n-pose ONNX weights path, per-head thresholds, and tiling defaults.

        Stage: Stage 3 (Pure ONNX Symbol Detector — Initialization).
        Inputs: Optional ``weights_path`` (defaults to ``DEFAULT_WEIGHTS_PATH``), per-head
            confidence/IoU thresholds, point/pin dedup distances in px, and tiling defaults.
        Outputs: ``None``; stores configuration attributes lazily without loading ORT yet.
        """
        self.weights_path: Path = (
            Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        )
        self.conf_threshold = float(conf_threshold)
        self.junction_conf_threshold = float(junction_conf_threshold)
        self.crossing_conf_threshold = float(crossing_conf_threshold)
        self.cap_plus_conf_threshold = float(cap_plus_conf_threshold)
        self.ic_pin_conf_threshold = float(ic_pin_conf_threshold)
        self.switch_pin_conf_threshold = float(switch_pin_conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.jc_iou_threshold = float(jc_iou_threshold)
        self.ic_pin_iou_threshold = float(ic_pin_iou_threshold)
        self.switch_pin_iou_threshold = float(switch_pin_iou_threshold)
        self.cross_class_iou_threshold = float(cross_class_iou_threshold)
        self.jc_min_dist_px = float(jc_min_dist_px)
        self.ic_pin_min_dist_px = float(ic_pin_min_dist_px)
        self.switch_pin_min_dist_px = float(switch_pin_min_dist_px)
        self.tile_trigger_px = int(tile_trigger_px)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)

    @property
    def is_available(self) -> bool:
        """Check whether ``onnxruntime`` is importable and the ONNX weights file exists.

        Stage: Stage 3 (Pure ONNX Symbol Detector — Availability).
        Inputs: ``self.weights_path``.
        Outputs: ``True`` iff ORT is available and ``self.weights_path`` resolves to a file.
        """
        return _is_onnxruntime_available() and self.weights_path.resolve().is_file()

    @property
    def supports_dynamic_batch(self) -> bool:
        """Check whether the loaded ONNX model accepts dynamic batch sizes (``N > 1``).

        Stage: Stage 3 (Pure ONNX Symbol Detector — Availability).
        Inputs: ``self`` (triggers lazy session creation via ``_ensure_session``).
        Outputs: ``True`` if session metadata declares dynamic batching, else ``False``.
        """
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return False
        return bool(sess_bundle[1].get("supports_dynamic_batch", False))

    def _ensure_session(self) -> Optional[Tuple[Any, Dict[str, Any]]]:
        """Lazily load or retrieve the cached ONNX Runtime session for ``self.weights_path``.

        Stage: Stage 3 (Pure ONNX Symbol Detector — Session Management).
        Inputs: ``self.weights_path``.
        Outputs: ``(session, meta)`` tuple, or ``None`` if ORT or weights are missing.
        """
        return _get_or_create_session(self.weights_path)

    @staticmethod
    def _prepare_crop_tensor(
        meta: Dict[str, Any],
        rgb_crop: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, int, int]:
        """Letterbox an RGB crop and convert to a normalized NCHW tensor ``(1, 3, H, W)``.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Input Preprocessing).
    Inputs: ``meta`` dict providing ``imgsz_h``, ``imgsz_w`` (e.g. ``640x640``), and
        ``input_dtype``, plus ``rgb_crop`` ``(H, W, 3)`` ``uint8`` RGB array in ``tile_px``.
    Outputs: ``(tensor, scale_x, scale_y, pad_left, pad_top)`` with ``[0, 1]`` normalized
        NCHW tensor and letterbox inverse transform parameters.
    """
        imgsz_h = int(meta["imgsz_h"])
        imgsz_w = int(meta["imgsz_w"])
        input_dtype = meta["input_dtype"]

        padded, scale_x, scale_y, pad_left, pad_top = _letterbox(
            rgb_crop, imgsz_h, imgsz_w
        )
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1))[None, ...]
        if input_dtype == np.float16:
            tensor = (blob.astype(np.float32) * (1.0 / 255.0)).astype(np.float16)
        else:
            tensor = blob.astype(np.float32) * (1.0 / 255.0)
        return tensor, scale_x, scale_y, pad_left, pad_top

    @staticmethod
    def _orient_raw_predictions(
        raw: np.ndarray,
        model_num_classes: Optional[int],
    ) -> Tuple[np.ndarray, int]:
        """Normalize a raw YOLOv11-pose output tensor to ``(num_preds, C)`` and infer class count.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Raw Output Decoding).
    Inputs: ``raw`` ONNX output array of shape ``(1, C, N)``, ``(C, N)``, or ``(N, C)`` and
        optional ``model_num_classes`` from session metadata.
    Outputs: ``(preds, nc)`` where ``preds`` is ``float32`` ``(num_preds, C)`` and ``nc`` is
        the inferred class count (supports 23-, 24-, and 26-class exports).
    """
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        kpt_channels = NUM_KEYPOINTS * KPT_DIMS
        if model_num_classes is not None and model_num_classes > 0:
            expected_c = 4 + int(model_num_classes) + kpt_channels
            if arr.shape[0] == expected_c and arr.shape[1] != expected_c:
                preds = arr.T
            elif arr.shape[1] == expected_c:
                preds = arr
            elif arr.shape[0] < arr.shape[1]:
                preds = arr.T
            else:
                preds = arr
        else:
            known_cs = {
                4 + NUM_CLASSES + kpt_channels,
                4 + 26 + kpt_channels,
                4 + 24 + kpt_channels,
                4 + 23 + kpt_channels,
            }
            if arr.shape[0] in known_cs and arr.shape[1] not in known_cs:
                preds = arr.T
            elif arr.shape[1] in known_cs and arr.shape[0] not in known_cs:
                preds = arr
            elif arr.shape[0] < arr.shape[1]:
                preds = arr.T
            else:
                preds = arr

        inferred_nc = int(preds.shape[1]) - 4 - kpt_channels
        if model_num_classes is not None and model_num_classes > 0 and preds.shape[1] >= 4 + int(model_num_classes):
            nc = int(model_num_classes)
        elif inferred_nc > 0:
            nc = inferred_nc
        else:
            nc = min(NUM_CLASSES, max(0, int(preds.shape[1]) - 4))
        return preds, nc

    @staticmethod
    def _select_raw_anchors(
        preds: np.ndarray,
        nc: int,
        min_any_conf: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Select above-threshold anchors with non-interfering ``core``, ``ext_port``, and ``ic_pin`` towers.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Raw Output Decoding).
    Inputs: Oriented ``preds`` ``(num_preds, C)``, class count ``nc``, and ``min_any_conf``
        pre-filter cutoff (masks retired ``TRANSFORMER_CLASS_ID`` and gates ``ext_port``
        against strong core hits ``>= 0.45``).
    Outputs: ``(sel_preds, sel_scores, sel_cids)`` concatenated arrays of surviving anchors.
    """
        cls_scores = preds[:, 4 : 4 + nc]
        if nc > EXT_PORT_CLASS_ID:
            base_core = [c for c in range(EXT_PORT_CLASS_ID) if c != TRANSFORMER_CLASS_ID]
            if nc > CRYSTAL_CLASS_ID:
                core_cols = np.array(base_core + [CRYSTAL_CLASS_ID], dtype=np.int64)
            else:
                core_cols = np.array(base_core, dtype=np.int64)
            core_scores = cls_scores[:, core_cols]
            core_local = np.argmax(core_scores, axis=1)
            core_cids = core_cols[core_local]
            core_best = core_scores[np.arange(len(preds)), core_local]
            core_mask = core_best >= min_any_conf

            port_scores = cls_scores[:, EXT_PORT_CLASS_ID]
            port_mask = (port_scores >= min_any_conf) & (core_best < 0.45)

            has_ic_pin = nc > IC_PIN_CLASS_ID
            ic_pin_scores = cls_scores[:, IC_PIN_CLASS_ID] if has_ic_pin else None
            ic_pin_mask = (ic_pin_scores >= min_any_conf) if ic_pin_scores is not None else None

            has_switch_pin = nc > SWITCH_PIN_CLASS_ID
            switch_pin_scores = cls_scores[:, SWITCH_PIN_CLASS_ID] if has_switch_pin else None
            switch_pin_mask = (
                (switch_pin_scores >= min_any_conf) & (core_best < 0.45)
                if switch_pin_scores is not None
                else None
            )

            sel_preds_list = []
            sel_scores_list = []
            sel_cids_list = []
            if np.any(core_mask):
                sel_preds_list.append(preds[core_mask])
                sel_scores_list.append(core_best[core_mask])
                sel_cids_list.append(core_cids[core_mask])
            if np.any(port_mask):
                sel_preds_list.append(preds[port_mask])
                sel_scores_list.append(port_scores[port_mask])
                sel_cids_list.append(
                    np.full(int(np.sum(port_mask)), EXT_PORT_CLASS_ID, dtype=np.int64)
                )
            if ic_pin_mask is not None and ic_pin_scores is not None and np.any(ic_pin_mask):
                sel_preds_list.append(preds[ic_pin_mask])
                sel_scores_list.append(ic_pin_scores[ic_pin_mask])
                sel_cids_list.append(
                    np.full(int(np.sum(ic_pin_mask)), IC_PIN_CLASS_ID, dtype=np.int64)
                )
            if switch_pin_mask is not None and switch_pin_scores is not None and np.any(switch_pin_mask):
                sel_preds_list.append(preds[switch_pin_mask])
                sel_scores_list.append(switch_pin_scores[switch_pin_mask])
                sel_cids_list.append(
                    np.full(int(np.sum(switch_pin_mask)), SWITCH_PIN_CLASS_ID, dtype=np.int64)
                )
            if not sel_preds_list:
                return (
                    np.zeros((0, preds.shape[1]), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                )
            return (
                np.concatenate(sel_preds_list, axis=0),
                np.concatenate(sel_scores_list, axis=0),
                np.concatenate(sel_cids_list, axis=0),
            )

        if nc > TRANSFORMER_CLASS_ID:
            cls_scores = cls_scores.copy()
            cls_scores[:, TRANSFORMER_CLASS_ID] = -1.0
        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), class_ids]
        mask = scores >= min_any_conf
        if not np.any(mask):
            return (
                np.zeros((0, preds.shape[1]), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        return preds[mask], scores[mask], class_ids[mask]

    @staticmethod
    def _decode_raw_output(
        raw: np.ndarray,
        scale_x: float,
        scale_y: float,
        pad_left: int,
        pad_top: int,
        offset_x: float,
        offset_y: float,
        min_any_conf: float,
        model_num_classes: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode one raw ONNX output tensor into full-image boxes, scores, class IDs, and keypoints.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Raw Output Decoding).
    Inputs: ``raw`` ONNX output array in letterbox coords (e.g. ``640x640``), inverse
        letterbox factors ``(scale_x, scale_y, pad_left, pad_top)``, crop offset
        ``(offset_x, offset_y)``, ``min_any_conf``, and optional ``model_num_classes``.
    Outputs: ``(boxes_xyxy, scores, class_ids, kpts)`` with shapes ``(N, 4)``, ``(N,)``,
        ``(N,)``, and ``(N, 4, 3)`` mapped into full-image/crop pixel coordinates.
    """
        kpt_channels = NUM_KEYPOINTS * KPT_DIMS
        preds, nc = VisionDetector._orient_raw_predictions(raw, model_num_classes)
        empty = (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, NUM_KEYPOINTS, KPT_DIMS), dtype=np.float32),
        )
        if preds.shape[0] == 0 or nc <= 0 or preds.shape[1] < 4 + nc:
            return empty

        preds, scores, class_ids = VisionDetector._select_raw_anchors(preds, nc, min_any_conf)
        if len(scores) == 0:
            return empty

        cx = preds[:, 0]
        cy = preds[:, 1]
        bw = preds[:, 2]
        bh = preds[:, 3]
        x1 = (cx - 0.5 * bw - pad_left) / scale_x + offset_x
        y1 = (cy - 0.5 * bh - pad_top) / scale_y + offset_y
        x2 = (cx + 0.5 * bw - pad_left) / scale_x + offset_x
        y2 = (cy + 0.5 * bh - pad_top) / scale_y + offset_y
        boxes = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)

        kpt_start = 4 + nc
        kpt_end = kpt_start + kpt_channels
        if preds.shape[1] >= kpt_end:
            kpts = preds[:, kpt_start:kpt_end].reshape(-1, NUM_KEYPOINTS, KPT_DIMS).copy()
            kpts[:, :, 0] = (kpts[:, :, 0] - pad_left) / scale_x + offset_x
            kpts[:, :, 1] = (kpts[:, :, 1] - pad_top) / scale_y + offset_y
            kpts[:, :, 2] = np.clip(kpts[:, :, 2], 0.0, 1.0)
        else:
            kpts = np.zeros((len(preds), NUM_KEYPOINTS, KPT_DIMS), dtype=np.float32)

        return boxes, scores, class_ids, kpts

    def _run_raw_crop(
        self,
        session: Any,
        meta: Dict[str, Any],
        rgb_crop: np.ndarray,
        offset_x: float,
        offset_y: float,
        min_any_conf: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Execute one ONNX forward pass on an RGB crop and decode candidates to image coordinates.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Single-Crop Inference).
    Inputs: ``session``, ``meta``, ``rgb_crop`` ``(H, W, 3)`` ``uint8`` RGB array in ``tile_px``,
        global origin ``(offset_x, offset_y)``, and ``min_any_conf`` pre-filter cutoff.
    Outputs: Decoded ``(boxes_xyxy, scores, class_ids, kpts)`` mapped to full-image px.
    """
        tensor, scale_x, scale_y, pad_left, pad_top = self._prepare_crop_tensor(
            meta, rgb_crop
        )
        outputs = session.run([meta["output_name"]], {meta["input_name"]: tensor})
        return self._decode_raw_output(
            outputs[0],
            scale_x,
            scale_y,
            pad_left,
            pad_top,
            offset_x,
            offset_y,
            min_any_conf,
            model_num_classes=meta.get("model_num_classes"),
        )

    @staticmethod
    def _build_component_detections(
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        indices: Sequence[int],
        alt_by_idx: Optional[Dict[int, Tuple[str, float]]] = None,
    ) -> List[VisionDetection]:
        """Materialize ``VisionDetection`` objects with named pin keypoints and inferred rotation.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes`` ``(M, 4)``, ``scores`` ``(M,)``, ``cids`` ``(M,)``, ``kpts``
        ``(M, 4, 3)`` in image px, kept ``indices``, and optional ``alt_by_idx`` runner-up map.
    Outputs: List of ``VisionDetection`` instances in image/crop pixel coordinates.
    """
        detections: List[VisionDetection] = []
        for idx in indices:
            cid = int(cids[idx])
            comp_type = ID_TO_CLASS.get(cid)
            if comp_type is None:
                continue
            x1, y1, x2, y2 = boxes[idx]
            bbox = (
                int(round(float(x1))),
                int(round(float(y1))),
                max(1, int(round(float(x2 - x1)))),
                max(1, int(round(float(y2 - y1)))),
            )
            pin_names = CLASS_PIN_NAMES.get(comp_type, ())
            n_pins = CLASS_PIN_COUNT.get(comp_type, 0)
            det_kpts = [
                VisionKeypoint(
                    name=pin_names[p_idx],
                    x=float(kpts[idx, p_idx, 0]),
                    y=float(kpts[idx, p_idx, 1]),
                    conf=float(kpts[idx, p_idx, 2]),
                )
                for p_idx in range(min(n_pins, NUM_KEYPOINTS))
            ]
            alt = alt_by_idx.get(idx) if alt_by_idx else None
            detections.append(
                VisionDetection(
                    class_id=cid,
                    comp_type=comp_type,
                    bbox=bbox,
                    cx=0.5 * float(x1 + x2),
                    cy=0.5 * float(y1 + y2),
                    confidence=float(scores[idx]),
                    rotation=infer_rotation_from_keypoints(comp_type, det_kpts, bbox),
                    keypoints=det_kpts,
                    alt_class=alt[0] if alt is not None else "",
                    alt_conf=alt[1] if alt is not None else 0.0,
                )
            )
        return detections

    def _postprocess_components(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        comp_thr: float,
        comp_iou: float,
    ) -> List[VisionDetection]:
        """Run class-aware NMS, crystal/cross-class conflict suppression, and component decoding.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, component score
        cutoff ``comp_thr`` (raised to >= 0.40 for ``ic``/``opamp``), and ``comp_iou``.
    Outputs: Filtered list of ``VisionDetection`` objects with runner-up ``alt_class``/``alt_conf``.
    """
        comp_indices_kept: List[int] = []
        for cid in COMPONENT_CLASS_IDS:
            if cid == TRANSFORMER_CLASS_ID:
                continue
            cid_thr = max(comp_thr, 0.40) if ID_TO_CLASS.get(cid) in ("ic", "opamp") else comp_thr
            idx_pool = np.flatnonzero((cids == cid) & (scores >= cid_thr))
            if idx_pool.size == 0:
                continue
            kept_local = _nms_single(boxes[idx_pool], scores[idx_pool], comp_iou)
            comp_indices_kept.extend(int(idx_pool[k]) for k in kept_local)

        # Sort purely by descending confidence so a lower-conf false-positive `crystal`
        # NEVER overrides a higher-conf same-size `polcap`/`cap` or overlapping `ic`!
        comp_indices_kept.sort(key=lambda i: float(scores[i]), reverse=True)
        final_comp_indices: List[int] = []
        alt_by_idx: Dict[int, Tuple[str, float]] = {}
        if comp_indices_kept:
            cand_boxes = boxes[comp_indices_kept]
            iou_mat, contain_mat, areas_c = _compute_iou_and_contain_matrices(cand_boxes)
            cand_cnames = [ID_TO_CLASS.get(int(cids[i]), "") for i in comp_indices_kept]
            cand_scores = [float(scores[i]) for i in comp_indices_kept]
            suppressed = compute_crystal_cross_class_suppressed(
                cand_cnames,
                cand_scores,
                cand_boxes,
                iou_mat=iou_mat,
                contain_mat=contain_mat,
                areas=areas_c,
            )

            for a in range(len(comp_indices_kept)):
                if suppressed[a]:
                    continue
                idx_a = comp_indices_kept[a]
                cid_a = int(cids[idx_a])
                cname_a = cand_cnames[a]
                final_comp_indices.append(idx_a)
                for b in range(a + 1, len(comp_indices_kept)):
                    if suppressed[b]:
                        continue
                    idx_b = comp_indices_kept[b]
                    cid_b = int(cids[idx_b])
                    cname_b = cand_cnames[b]
                    if cid_a == EXT_PORT_CLASS_ID and cid_b != EXT_PORT_CLASS_ID:
                        continue
                    hit_cap_pair = (
                        cname_a in ("cap", "polcap")
                        and cname_b in ("cap", "polcap")
                        and (iou_mat[a, b] >= 0.35 or contain_mat[a, b] >= 0.62)
                    )
                    if hit_cap_pair or iou_mat[a, b] >= self.cross_class_iou_threshold:
                        suppressed[b] = True
                        if (
                            idx_a not in alt_by_idx
                            and cname_b != cname_a
                            and cid_a != EXT_PORT_CLASS_ID
                            and cid_b != EXT_PORT_CLASS_ID
                        ):
                            alt_by_idx[idx_a] = (cname_b, float(scores[idx_b]))

        return self._build_component_detections(
            boxes, scores, cids, kpts, final_comp_indices, alt_by_idx=alt_by_idx
        )

    def _postprocess_junctions_and_crossings(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        junc_thr: float,
        cross_thr: float,
        jc_iou: float,
    ) -> Tuple[List[VisionJunction], List[VisionCrossing]]:
        """Run tight NMS and mutually exclusive spatial distance dedup for junctions and crossings.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, ``junc_thr``,
        ``cross_thr``, and ``jc_iou`` (uses ``self.jc_min_dist_px`` mutual spacing).
    Outputs: ``(junctions, crossings)`` tuple of ``VisionJunction`` and ``VisionCrossing`` lists.
    """
        jc_candidates: List[Tuple[int, float, int]] = []
        for cid, thr in (
            (JUNCTION_CLASS_ID, junc_thr),
            (CROSSING_CLASS_ID, cross_thr),
        ):
            idx_pool = np.flatnonzero((cids == cid) & (scores >= thr))
            if idx_pool.size == 0:
                continue
            kept_local = _nms_single(boxes[idx_pool], scores[idx_pool], jc_iou)
            for k in kept_local:
                gi = int(idx_pool[k])
                jc_candidates.append((gi, float(scores[gi]), cid))

        jc_candidates.sort(key=lambda item: item[1], reverse=True)
        junctions: List[VisionJunction] = []
        crossings: List[VisionCrossing] = []
        accepted_pts: List[Tuple[float, float]] = []
        min_d2 = self.jc_min_dist_px * self.jc_min_dist_px

        for gi, sc, cid in jc_candidates:
            bbox, px, py = _extract_point_box_and_center(boxes[gi], kpts[gi, 0])
            if any((px - ax) ** 2 + (py - ay) ** 2 < min_d2 for ax, ay in accepted_pts):
                continue
            accepted_pts.append((px, py))
            if cid == JUNCTION_CLASS_ID:
                junctions.append(VisionJunction(x=px, y=py, confidence=sc, bbox=bbox))
            else:
                crossings.append(VisionCrossing(x=px, y=py, confidence=sc, bbox=bbox))
        return junctions, crossings

    def _postprocess_cap_plus(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        cp_thr: float,
        jc_iou: float,
    ) -> List[VisionCapPlus]:
        """Run NMS and spatial distance dedup for capacitor ``'+'`` polarity marks (class 22).

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, ``cp_thr``,
        and ``jc_iou`` (deduplicated within ``self.jc_min_dist_px``).
    Outputs: List of ``VisionCapPlus`` detections in image pixel coordinates.
    """
        cp_pool = np.flatnonzero((cids == CAP_PLUS_CLASS_ID) & (scores >= cp_thr))
        if cp_pool.size == 0:
            return []
        kept_cp = _nms_single(boxes[cp_pool], scores[cp_pool], jc_iou)
        cp_cands = [(int(cp_pool[k]), float(scores[cp_pool[k]])) for k in kept_cp]
        cp_cands.sort(key=lambda item: item[1], reverse=True)
        min_d2 = self.jc_min_dist_px * self.jc_min_dist_px
        accepted_pts: List[Tuple[float, float]] = []
        cap_plus_marks: List[VisionCapPlus] = []
        for gi, sc in cp_cands:
            bbox, px, py = _extract_point_box_and_center(boxes[gi], kpts[gi, 0])
            if any((px - ax) ** 2 + (py - ay) ** 2 < min_d2 for ax, ay in accepted_pts):
                continue
            accepted_pts.append((px, py))
            cap_plus_marks.append(VisionCapPlus(x=px, y=py, confidence=sc, bbox=bbox))
        return cap_plus_marks

    def _postprocess_pin_tower(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        *,
        class_id: int,
        comp_type: str,
        thr: float,
        iou_thr: float,
        min_dist_px: float,
    ) -> List[VisionDetection]:
        """Run tight NMS and pin-keypoint distance dedup for 2-keypoint pin towers (`ic_pin` / `switch_pin`).

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, target ``class_id``
        and ``comp_type``, ``thr``, ``iou_thr``, and ``min_dist_px`` pin-center spacing floor.
    Outputs: List of ``VisionDetection`` objects with ``pin`` and ``exit`` keypoints.
    """
        pool = np.flatnonzero((cids == class_id) & (scores >= thr))
        if pool.size == 0:
            return []
        kept = _nms_single(boxes[pool], scores[pool], iou_thr)
        cands = [(int(pool[k]), float(scores[pool[k]])) for k in kept]
        cands.sort(key=lambda item: item[1], reverse=True)
        accepted_pts: List[Tuple[float, float]] = []
        min_d2 = min_dist_px * min_dist_px
        pin_names = CLASS_PIN_NAMES.get(comp_type, ("pin", "exit"))
        out: List[VisionDetection] = []
        for gi, sc in cands:
            x1, y1, x2, y2 = boxes[gi]
            bbox = (
                int(round(float(x1))),
                int(round(float(y1))),
                max(1, int(round(float(x2 - x1)))),
                max(1, int(round(float(y2 - y1)))),
            )
            cx = 0.5 * float(x1 + x2)
            cy = 0.5 * float(y1 + y2)
            det_kpts = [
                VisionKeypoint(
                    name=pin_names[p_idx],
                    x=float(kpts[gi, p_idx, 0]),
                    y=float(kpts[gi, p_idx, 1]),
                    conf=float(kpts[gi, p_idx, 2]),
                )
                for p_idx in range(min(len(pin_names), NUM_KEYPOINTS))
            ]
            pin_kp = det_kpts[0] if det_kpts else None
            px_ref = pin_kp.x if (pin_kp is not None and pin_kp.conf >= 0.25) else cx
            py_ref = pin_kp.y if (pin_kp is not None and pin_kp.conf >= 0.25) else cy
            if any((px_ref - ax) ** 2 + (py_ref - ay) ** 2 < min_d2 for ax, ay in accepted_pts):
                continue
            accepted_pts.append((px_ref, py_ref))
            out.append(
                VisionDetection(
                    class_id=class_id,
                    comp_type=comp_type,
                    bbox=bbox,
                    cx=cx,
                    cy=cy,
                    confidence=sc,
                    rotation=infer_rotation_from_keypoints(comp_type, det_kpts, bbox),
                    keypoints=det_kpts,
                )
            )
        return out

    def _postprocess_ic_pins(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        ip_thr: float,
        ip_iou: float,
    ) -> List[VisionDetection]:
        """Run tight NMS and pin-keypoint distance dedup for IC perimeter pins (class 24).

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, ``ip_thr``,
        and ``ip_iou`` (deduplicated within ``self.ic_pin_min_dist_px``).
    Outputs: List of ``ic_pin`` ``VisionDetection`` objects with ``pin``/``exit`` keypoints.
    """
        return self._postprocess_pin_tower(
            boxes, scores, cids, kpts,
            class_id=IC_PIN_CLASS_ID,
            comp_type="ic_pin",
            thr=ip_thr,
            iou_thr=ip_iou,
            min_dist_px=self.ic_pin_min_dist_px,
        )

    def _postprocess_switch_pins(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        sp_thr: float,
        sp_iou: float,
    ) -> List[VisionDetection]:
        """Run tight NMS and pin-keypoint distance dedup for switch/socket terminal pins (class 26).

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Clipped ``boxes``, ``scores``, ``cids``, ``kpts`` in image px, ``sp_thr``,
        and ``sp_iou`` (deduplicated within ``self.switch_pin_min_dist_px``).
    Outputs: List of ``switch_pin`` ``VisionDetection`` objects with ``pin``/``exit`` keypoints.
    """
        return self._postprocess_pin_tower(
            boxes, scores, cids, kpts,
            class_id=SWITCH_PIN_CLASS_ID,
            comp_type="switch_pin",
            thr=sp_thr,
            iou_thr=sp_iou,
            min_dist_px=self.switch_pin_min_dist_px,
        )

    def _postprocess_raw(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        cids: np.ndarray,
        kpts: np.ndarray,
        *,
        img_w: int,
        img_h: int,
        comp_thr: float,
        junc_thr: float,
        cross_thr: float,
        comp_iou: float,
        jc_iou: float,
        model_name: str,
        elapsed_ms: float,
        tiled: bool,
        cap_plus_thr: Optional[float] = None,
        ic_pin_thr: Optional[float] = None,
        ic_pin_iou: Optional[float] = None,
        switch_pin_thr: Optional[float] = None,
        switch_pin_iou: Optional[float] = None,
    ) -> VisionResult:
        """Clip raw decoded arrays and assemble a complete postprocessed ``VisionResult``.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Postprocessing).
    Inputs: Decoded ``(boxes, scores, cids, kpts)`` in image px, image dims ``(img_w, img_h)``,
        per-head confidence/IoU thresholds, ``model_name``, ``elapsed_ms``, and ``tiled`` flag.
    Outputs: Postprocessed ``VisionResult`` with collinear-merged components, junctions,
        crossings, ``cap_plus_marks``, ``ic_pins``, and ``switch_pins``.
    """
        cp_thr = self.cap_plus_conf_threshold if cap_plus_thr is None else float(cap_plus_thr)
        ip_thr = self.ic_pin_conf_threshold if ic_pin_thr is None else float(ic_pin_thr)
        ip_iou = self.ic_pin_iou_threshold if ic_pin_iou is None else float(ic_pin_iou)
        sp_thr = self.switch_pin_conf_threshold if switch_pin_thr is None else float(switch_pin_thr)
        sp_iou = self.switch_pin_iou_threshold if switch_pin_iou is None else float(switch_pin_iou)
        if len(scores) == 0:
            return VisionResult(
                detections=[],
                junctions=[],
                crossings=[],
                cap_plus_marks=[],
                ic_pins=[],
                switch_pins=[],
                model_name=model_name,
                inference_ms=elapsed_ms,
                image_width=img_w,
                image_height=img_h,
                tiled=tiled,
                postprocessed=True,
            )

        boxes = boxes.copy()
        kpts = kpts.copy()
        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(img_w))
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(img_h))
        boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(img_w))
        boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(img_h))
        kpts[:, :, 0] = np.clip(kpts[:, :, 0], 0.0, float(img_w))
        kpts[:, :, 1] = np.clip(kpts[:, :, 1], 0.0, float(img_h))

        detections = self._postprocess_components(boxes, scores, cids, kpts, comp_thr, comp_iou)
        detections = merge_collinear_ic_detections(detections, img_w, img_h)
        junctions, crossings = self._postprocess_junctions_and_crossings(
            boxes, scores, cids, kpts, junc_thr, cross_thr, jc_iou
        )
        cap_plus_marks = self._postprocess_cap_plus(boxes, scores, cids, kpts, cp_thr, jc_iou)
        ic_pins = self._postprocess_ic_pins(boxes, scores, cids, kpts, ip_thr, ip_iou)
        switch_pins = self._postprocess_switch_pins(boxes, scores, cids, kpts, sp_thr, sp_iou)

        return VisionResult(
            detections=detections,
            junctions=junctions,
            crossings=crossings,
            cap_plus_marks=cap_plus_marks,
            ic_pins=ic_pins,
            switch_pins=switch_pins,
            model_name=model_name,
            inference_ms=elapsed_ms,
            image_width=img_w,
            image_height=img_h,
            tiled=tiled,
            postprocessed=True,
        )

    def _resolve_thresholds(
        self,
        *,
        conf_threshold: Optional[float],
        junction_conf_threshold: Optional[float],
        crossing_conf_threshold: Optional[float],
        cap_plus_conf_threshold: Optional[float],
        ic_pin_conf_threshold: Optional[float],
        switch_pin_conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float],
        jc_iou_threshold: Optional[float],
        ic_pin_iou_threshold: Optional[float],
        switch_pin_iou_threshold: Optional[float] = None,
    ) -> _DetectThresholds:
        """Resolve optional per-call threshold overrides against instance defaults.

        Stage: Stage 3 (Pure ONNX Symbol Detector — Threshold Resolution).
        Inputs: Optional per-head confidence and NMS IoU float overrides.
        Outputs: Frozen ``_DetectThresholds`` bundle with all thresholds materialized.
        """
        return _DetectThresholds(
            comp_thr=self.conf_threshold if conf_threshold is None else float(conf_threshold),
            junc_thr=(
                self.junction_conf_threshold
                if junction_conf_threshold is None
                else float(junction_conf_threshold)
            ),
            cross_thr=(
                self.crossing_conf_threshold
                if crossing_conf_threshold is None
                else float(crossing_conf_threshold)
            ),
            cp_thr=(
                self.cap_plus_conf_threshold
                if cap_plus_conf_threshold is None
                else float(cap_plus_conf_threshold)
            ),
            ip_thr=(
                self.ic_pin_conf_threshold
                if ic_pin_conf_threshold is None
                else float(ic_pin_conf_threshold)
            ),
            sp_thr=(
                self.switch_pin_conf_threshold
                if switch_pin_conf_threshold is None
                else float(switch_pin_conf_threshold)
            ),
            comp_iou=self.iou_threshold if iou_threshold is None else float(iou_threshold),
            jc_iou=self.jc_iou_threshold if jc_iou_threshold is None else float(jc_iou_threshold),
            ip_iou=(
                self.ic_pin_iou_threshold
                if ic_pin_iou_threshold is None
                else float(ic_pin_iou_threshold)
            ),
            sp_iou=(
                self.switch_pin_iou_threshold
                if switch_pin_iou_threshold is None
                else float(switch_pin_iou_threshold)
            ),
        )

    def _detect_batch_dynamic(
        self,
        session: Any,
        meta: Dict[str, Any],
        crops: Sequence[np.ndarray],
        eff_batch: int,
        thr: _DetectThresholds,
        model_name: str,
    ) -> List[VisionResult]:
        """Execute true batched ``(B, 3, H, W)`` ONNX forward passes for dynamic-batch models.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Batched Inference).
    Inputs: ``session``, ``meta``, ``crops`` sequence in ``tile_px``, ``eff_batch`` chunk size,
        resolved ``thr`` (``_DetectThresholds``), and ``model_name``.
    Outputs: List of crop-local ``VisionResult`` instances aligned 1:1 with ``crops``.
    """
        n_crops = len(crops)
        results: List[VisionResult] = [VisionResult(model_name=model_name) for _ in range(n_crops)]
        for start in range(0, n_crops, eff_batch):
            chunk_indices: List[int] = []
            chunk_tensors: List[np.ndarray] = []
            chunk_geom: List[Tuple[int, int, float, float, int, int]] = []
            t_chunk = time.perf_counter()
            for idx in range(start, min(n_crops, start + eff_batch)):
                crop = crops[idx]
                if crop is None or crop.size == 0:
                    continue
                rgb = _to_rgb(crop)
                ch, cw = rgb.shape[:2]
                tensor, sx, sy, pl, pt = self._prepare_crop_tensor(meta, rgb)
                chunk_indices.append(idx)
                chunk_tensors.append(tensor)
                chunk_geom.append((cw, ch, sx, sy, pl, pt))

            if not chunk_tensors:
                continue
            batched_in = np.concatenate(chunk_tensors, axis=0)
            outputs = session.run([meta["output_name"]], {meta["input_name"]: batched_in})
            raw_batch = np.asarray(outputs[0], dtype=np.float32)
            per_item_ms = ((time.perf_counter() - t_chunk) * 1000.0) / len(chunk_indices)

            for b_i, orig_idx in enumerate(chunk_indices):
                cw, ch, sx, sy, pl, pt = chunk_geom[b_i]
                boxes, scores, cids, kpts = self._decode_raw_output(
                    raw_batch[b_i],
                    sx,
                    sy,
                    pl,
                    pt,
                    0.0,
                    0.0,
                    thr.min_any_conf,
                    model_num_classes=meta.get("model_num_classes"),
                )
                results[orig_idx] = self._postprocess_raw(
                    boxes,
                    scores,
                    cids,
                    kpts,
                    img_w=cw,
                    img_h=ch,
                    comp_thr=thr.comp_thr,
                    junc_thr=thr.junc_thr,
                    cross_thr=thr.cross_thr,
                    comp_iou=thr.comp_iou,
                    jc_iou=thr.jc_iou,
                    model_name=model_name,
                    elapsed_ms=per_item_ms,
                    tiled=False,
                    cap_plus_thr=thr.cp_thr,
                    ic_pin_thr=thr.ip_thr,
                    ic_pin_iou=thr.ip_iou,
                    switch_pin_thr=thr.sp_thr,
                    switch_pin_iou=thr.sp_iou,
                )
        return results

    def detect_batch(
        self,
        crops: Sequence[np.ndarray],
        *,
        batch_size: int = 4,
        conf_threshold: Optional[float] = None,
        junction_conf_threshold: Optional[float] = None,
        crossing_conf_threshold: Optional[float] = None,
        cap_plus_conf_threshold: Optional[float] = None,
        ic_pin_conf_threshold: Optional[float] = None,
        switch_pin_conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        jc_iou_threshold: Optional[float] = None,
        ic_pin_iou_threshold: Optional[float] = None,
        switch_pin_iou_threshold: Optional[float] = None,
    ) -> Optional[List[VisionResult]]:
        """Run ONNX inference over a sequence of schematic crops (batched or thread-pooled).

    Stage: Stage 3 (Pure ONNX Symbol Detector — Batched Inference).
    Inputs: ``crops`` sequence of BGR/grayscale ``tile_px`` ndarrays, ``batch_size``, and
        optional per-head confidence/IoU threshold overrides.
    Outputs: List of crop-local ``VisionResult`` aligned with ``crops``, or ``None`` if
        ONNX weights or ``onnxruntime`` are unavailable.
    """
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return None
        session, meta = sess_bundle

        n_crops = len(crops)
        if n_crops == 0:
            return []

        thr = self._resolve_thresholds(
            conf_threshold=conf_threshold,
            junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold,
            cap_plus_conf_threshold=cap_plus_conf_threshold,
            ic_pin_conf_threshold=ic_pin_conf_threshold,
            switch_pin_conf_threshold=switch_pin_conf_threshold,
            iou_threshold=iou_threshold,
            jc_iou_threshold=jc_iou_threshold,
            ic_pin_iou_threshold=ic_pin_iou_threshold,
            switch_pin_iou_threshold=switch_pin_iou_threshold,
        )
        eff_batch = max(1, int(batch_size))
        model_name = str(meta["model_name"])

        if meta.get("supports_dynamic_batch", False) and eff_batch > 1 and n_crops > 1:
            return self._detect_batch_dynamic(session, meta, crops, eff_batch, thr, model_name)

        def _infer_one(crop: np.ndarray) -> VisionResult:
            """Run single-crop ONNX inference and postprocessing for static-batch models.

            Stage: Stage 3 (Pure ONNX Symbol Detector — Batched Inference).
            Inputs: ``crop`` BGR/grayscale ndarray in ``tile_px`` (captures session/meta/thr).
            Outputs: Crop-local postprocessed ``VisionResult`` (empty if ``crop`` is empty).
            """
            if crop is None or crop.size == 0:
                return VisionResult(model_name=model_name)
            t_start = time.perf_counter()
            rgb = _to_rgb(crop)
            ch, cw = rgb.shape[:2]
            boxes, scores, cids, kpts = self._run_raw_crop(
                session, meta, rgb, 0.0, 0.0, thr.min_any_conf
            )
            return self._postprocess_raw(
                boxes,
                scores,
                cids,
                kpts,
                img_w=cw,
                img_h=ch,
                comp_thr=thr.comp_thr,
                junc_thr=thr.junc_thr,
                cross_thr=thr.cross_thr,
                comp_iou=thr.comp_iou,
                jc_iou=thr.jc_iou,
                model_name=model_name,
                elapsed_ms=(time.perf_counter() - t_start) * 1000.0,
                tiled=False,
                cap_plus_thr=thr.cp_thr,
                ic_pin_thr=thr.ip_thr,
                ic_pin_iou=thr.ip_iou,
                switch_pin_thr=thr.sp_thr,
                switch_pin_iou=thr.sp_iou,
            )

        if n_crops == 1 or eff_batch == 1:
            return [_infer_one(crop) for crop in crops]

        max_workers = min(eff_batch, n_crops, 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(_infer_one, crops))

    def _detect_medium_sheet(
        self,
        image: np.ndarray,
        img_w_in: int,
        img_h_in: int,
        t_overlap_eff: float,
        *,
        conf_threshold: Optional[float],
        junction_conf_threshold: Optional[float],
        crossing_conf_threshold: Optional[float],
        cap_plus_conf_threshold: Optional[float],
        iou_threshold: Optional[float],
        jc_iou_threshold: Optional[float],
    ) -> Optional[VisionResult]:
        """Probe a medium schematic (1100..2200 px) and split into Keep-Core tiles if dense or oversized.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Medium-Sheet Tiling Dispatch).
    Inputs: ``image`` ndarray in ``work_px``, dimensions ``(img_w_in, img_h_in)``,
        ``t_overlap_eff``, and optional per-head confidence/IoU thresholds.
    Outputs: Single-pass probe ``VisionResult`` or Keep-Core stitched tiled ``VisionResult``
        in ``image`` coordinates (``None`` if probe fails).
    """
        probe_res = self.detect(
            image,
            conf_threshold=conf_threshold,
            junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold,
            cap_plus_conf_threshold=cap_plus_conf_threshold,
            iou_threshold=iou_threshold,
            jc_iou_threshold=jc_iou_threshold,
            force_tiling=False,
            auto_scale_tiling=False,
        )
        if probe_res is None:
            return None

        from backend.vision_model.scale_norm import probe_symbol_span
        from backend.vision_model.tiler import (
            _estimate_symbol_span_fallback,
            build_medium_tile_plan,
            detect_large_schematic_tiled,
        )

        est_sym = probe_symbol_span(probe_res)
        if est_sym is None:
            est_sym = _estimate_symbol_span_fallback(image, [(img_w_in // 2, img_h_in // 2)])

        max_dim = max(img_h_in, img_w_in)
        med_floor = 832 if max_dim > 1400 else 768
        cal_tile_size = int(min(1360, max(med_floor, int(round(18.0 * est_sym)))))
        n_probe_dets = sum(1 for d in probe_res.detections if d.comp_type != "ext_port")
        needs_split = (max_dim > int(round(cal_tile_size * 1.18))) or (n_probe_dets >= 38)
        if not needs_split:
            return probe_res

        eff_tile_size = cal_tile_size
        if n_probe_dets >= 38 and eff_tile_size >= int(round(max_dim * 0.85)):
            eff_tile_size = max(med_floor, min(1360, int(round(max_dim * 0.68))))
        med_plan = build_medium_tile_plan(
            img_w_in,
            img_h_in,
            est_sym,
            tile_size_override=eff_tile_size,
            overlap=max(0.28, min(0.32, t_overlap_eff)),
            min_tile_px=med_floor,
            max_tile_px=1360,
        )
        if med_plan.total_tiles <= 1:
            return probe_res
        vision_res, _ = detect_large_schematic_tiled(
            image,
            self,
            plan=med_plan,
            conf_threshold=conf_threshold,
            junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold,
            cap_plus_conf_threshold=cap_plus_conf_threshold,
            iou_threshold=iou_threshold,
            jc_iou_threshold=jc_iou_threshold,
        )
        return vision_res

    def _try_auto_scale_tiled(
        self,
        image: np.ndarray,
        img_w_in: int,
        img_h_in: int,
        t_trigger: int,
        t_overlap: float,
        *,
        auto_scale_tiling: bool,
        force_tiling: Optional[bool],
        tile_size: Optional[int],
        conf_threshold: Optional[float],
        junction_conf_threshold: Optional[float],
        crossing_conf_threshold: Optional[float],
        cap_plus_conf_threshold: Optional[float],
        iou_threshold: Optional[float],
        jc_iou_threshold: Optional[float],
    ) -> Optional[VisionResult]:
        """Route large (``>2200 px``) and medium (``t_trigger..2200 px``) sheets to Keep-Core tiling.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Auto-Scale Tiling Dispatch).
    Inputs: ``image`` ndarray in ``orig_px``/``work_px``, dims ``(img_w_in, img_h_in)``,
        ``t_trigger``, ``t_overlap``, tiling control flags (``auto_scale_tiling``,
        ``force_tiling``, ``tile_size``), and optional per-head thresholds.
    Outputs: Stitched ``VisionResult`` if auto-scale tiled path handled the image, else ``None``.
    """
        if not auto_scale_tiling or tile_size is not None:
            return None
        max_dim = max(img_h_in, img_w_in)
        if force_tiling is not False and max_dim > 2200:
            from backend.vision_model.tiler import detect_large_schematic_tiled

            vision_res, _ = detect_large_schematic_tiled(
                image,
                self,
                conf_threshold=conf_threshold,
                junction_conf_threshold=junction_conf_threshold,
                crossing_conf_threshold=crossing_conf_threshold,
                cap_plus_conf_threshold=cap_plus_conf_threshold,
                iou_threshold=iou_threshold,
                jc_iou_threshold=jc_iou_threshold,
            )
            return vision_res

        if force_tiling is None and t_trigger < max_dim <= 2200:
            return self._detect_medium_sheet(
                image,
                img_w_in,
                img_h_in,
                t_overlap,
                conf_threshold=conf_threshold,
                junction_conf_threshold=junction_conf_threshold,
                crossing_conf_threshold=crossing_conf_threshold,
                cap_plus_conf_threshold=cap_plus_conf_threshold,
                iou_threshold=iou_threshold,
                jc_iou_threshold=jc_iou_threshold,
            )
        return None

    def detect(
        self,
        image: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        junction_conf_threshold: Optional[float] = None,
        crossing_conf_threshold: Optional[float] = None,
        cap_plus_conf_threshold: Optional[float] = None,
        ic_pin_conf_threshold: Optional[float] = None,
        switch_pin_conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        jc_iou_threshold: Optional[float] = None,
        ic_pin_iou_threshold: Optional[float] = None,
        switch_pin_iou_threshold: Optional[float] = None,
        tile_trigger_px: Optional[int] = None,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[float] = None,
        force_tiling: Optional[bool] = None,
        auto_scale_tiling: bool = True,
    ) -> Optional[VisionResult]:
        """Run YOLOv11n-pose ONNX inference on a schematic image with automatic tiling dispatch.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Main Inference Entry Point).
    Inputs: ``image`` BGR/grayscale ndarray in ``orig_px``/``work_px``, optional per-head
        confidence/IoU thresholds, and tiling controls (``tile_trigger_px``, ``tile_size``,
        ``tile_overlap``, ``force_tiling``, ``auto_scale_tiling``).
    Outputs: Global ``VisionResult`` in ``image`` coordinates, or ``None`` if ONNX weights
        or ``onnxruntime`` are unavailable.
    """
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return None
        session, meta = sess_bundle
        if image is None or image.size == 0:
            return VisionResult(model_name=meta["model_name"])

        img_h_in, img_w_in = image.shape[:2]
        t_trigger = self.tile_trigger_px if tile_trigger_px is None else int(tile_trigger_px)
        t_overlap = self.tile_overlap if tile_overlap is None else float(tile_overlap)

        auto_res = self._try_auto_scale_tiled(
            image, img_w_in, img_h_in, t_trigger, t_overlap,
            auto_scale_tiling=auto_scale_tiling, force_tiling=force_tiling, tile_size=tile_size,
            conf_threshold=conf_threshold, junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold, cap_plus_conf_threshold=cap_plus_conf_threshold,
            iou_threshold=iou_threshold, jc_iou_threshold=jc_iou_threshold,
        )
        if auto_res is not None:
            return auto_res

        t_size = self.tile_size if tile_size is None else int(tile_size)
        use_tiling = force_tiling if force_tiling is not None else (max(img_h_in, img_w_in) > t_trigger)
        if (
            not use_tiling and force_tiling is None and auto_scale_tiling and tile_size is None
            and min(img_h_in, img_w_in) <= 360 and max(img_h_in, img_w_in) >= int(1.8 * min(img_h_in, img_w_in))
            and max(img_h_in, img_w_in) <= 800
        ):
            use_tiling = True
            t_size = max(320, min(400, min(img_h_in, img_w_in) + 60))

        if use_tiling:
            from backend.vision_model.tiler import (
                build_medium_tile_plan,
                detect_large_schematic_tiled,
            )

            uniform_plan = build_medium_tile_plan(
                img_w_in,
                img_h_in,
                estimated_symbol_px=max(16.0, float(t_size) / 18.0),
                tile_size_override=t_size,
                overlap=t_overlap,
                min_tile_px=64,
                max_tile_px=max(1360, t_size),
            )
            vision_res, _ = detect_large_schematic_tiled(
                image,
                self,
                plan=uniform_plan,
                conf_threshold=conf_threshold,
                junction_conf_threshold=junction_conf_threshold,
                crossing_conf_threshold=crossing_conf_threshold,
                cap_plus_conf_threshold=cap_plus_conf_threshold,
                ic_pin_conf_threshold=ic_pin_conf_threshold,
                switch_pin_conf_threshold=switch_pin_conf_threshold,
                iou_threshold=iou_threshold,
                jc_iou_threshold=jc_iou_threshold,
            )
            return vision_res

        t0 = time.perf_counter()
        rgb = _to_rgb(image)
        img_h, img_w = rgb.shape[:2]
        thr = self._resolve_thresholds(
            conf_threshold=conf_threshold,
            junction_conf_threshold=junction_conf_threshold,
            crossing_conf_threshold=crossing_conf_threshold,
            cap_plus_conf_threshold=cap_plus_conf_threshold,
            ic_pin_conf_threshold=ic_pin_conf_threshold,
            switch_pin_conf_threshold=switch_pin_conf_threshold,
            iou_threshold=iou_threshold,
            jc_iou_threshold=jc_iou_threshold,
            ic_pin_iou_threshold=ic_pin_iou_threshold,
            switch_pin_iou_threshold=switch_pin_iou_threshold,
        )
        boxes, scores, cids, kpts = self._run_raw_crop(session, meta, rgb, 0.0, 0.0, thr.min_any_conf)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(scores) == 0:
            return VisionResult(
                detections=[], junctions=[], crossings=[], cap_plus_marks=[], ic_pins=[], switch_pins=[],
                model_name=meta["model_name"], inference_ms=elapsed_ms,
                image_width=img_w, image_height=img_h, tiled=False, postprocessed=True,
            )

        return self._postprocess_raw(
            boxes, scores, cids, kpts,
            img_w=img_w, img_h=img_h, comp_thr=thr.comp_thr, junc_thr=thr.junc_thr,
            cross_thr=thr.cross_thr, comp_iou=thr.comp_iou, jc_iou=thr.jc_iou,
            model_name=meta["model_name"], elapsed_ms=elapsed_ms, tiled=False,
            cap_plus_thr=thr.cp_thr, ic_pin_thr=thr.ip_thr, ic_pin_iou=thr.ip_iou,
            switch_pin_thr=thr.sp_thr, switch_pin_iou=thr.sp_iou,
        )


_DEFAULT_DETECTOR: Optional[VisionDetector] = None


def get_detector(weights_path: Optional[Path | str] = None) -> VisionDetector:
    """Return the thread-safe default ``VisionDetector`` singleton or a custom-weights instance.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Public Entry Point).
    Inputs: Optional ``weights_path`` override (``None`` returns process-wide singleton).
    Outputs: Configured ``VisionDetector`` instance.
    """
    global _DEFAULT_DETECTOR
    if weights_path is not None:
        return VisionDetector(weights_path=weights_path)
    with _SESSION_LOCK:
        if _DEFAULT_DETECTOR is None:
            _DEFAULT_DETECTOR = VisionDetector()
        return _DEFAULT_DETECTOR


def detect_schematic(
    image: np.ndarray,
    *,
    weights_path: Optional[Path | str] = None,
    **kwargs: Any,
) -> Optional[VisionResult]:
    """Run symbol detection on a schematic image via ``get_detector(weights_path).detect``.

    Stage: Stage 3 (Pure ONNX Symbol Detector — Public Entry Point).
    Inputs: ``image`` BGR/grayscale ndarray in ``orig_px``/``work_px``, optional
        ``weights_path``, and keyword arguments forwarded to ``VisionDetector.detect``.
    Outputs: ``VisionResult`` in ``image`` coordinates, or ``None`` if weights are unavailable.
    """
    return get_detector(weights_path).detect(image, **kwargs)
