"""
Zero-PyTorch ONNX Runtime inference module for the YOLOv11n-pose vintage circuit
symbol + pin-keypoint + junction + crossing detector.

Dependencies: Python stdlib + numpy + cv2 + onnxruntime + backend.vision_model.schema.
Safe to import and run inside the lean runtime `.venv` (no torch/ultralytics required).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import time
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.vision_model.schema import (
    CAP_PLUS_CLASS_ID,
    CLASS_NAMES,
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
    TRANSFORMER_CLASS_ID,
    VisionCapPlus,
    VisionCrossing,
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime .venv always includes onnxruntime
    ort = None  # type: ignore[assignment]


DEFAULT_WEIGHTS_PATH: Path = (
    Path(__file__).resolve().parent / "weights" / "yolov11n_pose_circuit.onnx"
)
DEFAULT_IMGSZ: int = 640

# Process-wide lazy cache keyed by resolved ONNX path string
_SESSION_CACHE: Dict[str, Tuple[Any, Dict[str, Any]]] = {}


def _get_or_create_session(weights_path: Path) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Lazily load and cache an onnxruntime.InferenceSession on CPUExecutionProvider."""
    if ort is None:
        return None
    resolved = weights_path.resolve()
    if not resolved.is_file():
        return None
    key = str(resolved)
    cached = _SESSION_CACHE.get(key)
    if cached is not None:
        return cached

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Keep thread count reasonable for fast low-latency CPU execution on Apple Silicon / x86
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        key,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]

    input_name = inp.name
    output_name = out.name
    input_type = inp.type or "tensor(float)"
    input_dtype = np.float16 if "float16" in input_type else np.float32

    # Parse static input spatial size and batch dynamism if present
    in_shape = inp.shape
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

    meta = {
        "input_name": input_name,
        "output_name": output_name,
        "input_dtype": input_dtype,
        "imgsz_h": imgsz_h,
        "imgsz_w": imgsz_w,
        "supports_dynamic_batch": supports_dynamic_batch,
        "model_name": resolved.name,
        "output_shape": out_shape,
        "model_num_classes": model_num_classes,
    }
    _SESSION_CACHE[key] = (session, meta)
    return session, meta


def clear_session_cache() -> None:
    """Clear cached ONNX Runtime sessions (useful after re-exporting weights)."""
    _SESSION_CACHE.clear()


def _to_rgb(image: np.ndarray) -> np.ndarray:
    """Normalize input OpenCV image (BGR, BGRA, or Grayscale) to 3-channel uint8 RGB."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.ndim == 3 and image.shape[2] == 4:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    elif image.ndim == 3 and image.shape[2] == 1:
        rgb = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb


def _letterbox(
    rgb: np.ndarray,
    target_h: int,
    target_w: int,
    pad_color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, float, int, int]:
    """
    Ultralytics-compatible letterbox resize preserving aspect ratio.

    Returns:
        (padded_rgb, scale_x, scale_y, pad_left, pad_top)
        such that original coords = ((x_lb - pad_left) / scale_x, (y_lb - pad_top) / scale_y).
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


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-6, inter / union, 0.0)


def _compute_iou_and_contain_matrices(
    boxes_xyxy: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise `(iou_mat, contain_mat, areas)` for (N, 4) xyxy boxes."""
    n = len(boxes_xyxy)
    if n == 0:
        empty = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(boxes_xyxy[:, None, 0], boxes_xyxy[None, :, 0])
    y1 = np.maximum(boxes_xyxy[:, None, 1], boxes_xyxy[None, :, 1])
    x2 = np.minimum(boxes_xyxy[:, None, 2], boxes_xyxy[None, :, 2])
    y2 = np.minimum(boxes_xyxy[:, None, 3], boxes_xyxy[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    areas = np.maximum(
        1e-6,
        np.maximum(0.0, boxes_xyxy[:, 2] - boxes_xyxy[:, 0])
        * np.maximum(0.0, boxes_xyxy[:, 3] - boxes_xyxy[:, 1]),
    )
    union = areas[:, None] + areas[None, :] - inter
    iou_mat = np.where(union > 1e-6, inter / union, 0.0)
    contain_mat = inter / np.minimum(areas[:, None], areas[None, :])
    return iou_mat, contain_mat, areas


CRYSTAL_SUPPRESSED_TYPES: FrozenSet[str] = frozenset(
    {"cap", "polcap", "opamp", "opamp2", "ind"}
)


def compute_crystal_cross_class_suppressed(
    comp_types: Sequence[str],
    scores: Sequence[float],
    boxes_xyxy: np.ndarray,
    *,
    iou_mat: Optional[np.ndarray] = None,
    contain_mat: Optional[np.ndarray] = None,
    areas: Optional[np.ndarray] = None,
) -> List[bool]:
    """
    Shared cross-class crystal conflict resolution used by both
    `VisionDetector._postprocess_raw` and `fusion._filter_and_dedup_vision_detections`.

    Returns a boolean suppression mask aligned with `(comp_types, scores, boxes_xyxy)`:
      1. Confident `ic` (>= 0.35) suppresses overlapping lower-conf `crystal`
         (`contain >= 0.45` or `iou >= 0.25`).
      2. Higher-conf `cap`/`polcap` suppresses same-size lower-conf `crystal`
         (`area_cap > 0.55 * area_xtal` and (`iou >= 0.45` or `contain >= 0.68`)).
      3. Surviving confident `crystal` (>= 0.28) that strictly encloses a much smaller
         sub-box in `CRYSTAL_SUPPRESSED_TYPES` (`area_sub <= 0.55 * area_xtal`,
         `contain >= 0.65`, `score_xtal >= score_sub - 0.35`) suppresses that sub-box.
      4. Surviving confident `crystal` (>= 0.28) suppresses overlapping lower- or
         equal-conf detections in `CRYSTAL_SUPPRESSED_TYPES`
         (`iou >= 0.22` or `contain >= 0.55`).
    """
    n = len(comp_types)
    suppressed = [False] * n
    if n <= 1 or "crystal" not in comp_types:
        return suppressed

    if iou_mat is None or contain_mat is None or areas is None:
        iou_mat, contain_mat, areas = _compute_iou_and_contain_matrices(boxes_xyxy)

    # Pass 1: Confident IC absorbs overlapping lower-conf false crystal
    for a in range(n):
        if comp_types[a] != "ic" or float(scores[a]) < 0.35:
            continue
        score_a = float(scores[a])
        for b in range(n):
            if a == b or suppressed[b] or comp_types[b] != "crystal":
                continue
            if float(scores[b]) < score_a and (
                contain_mat[a, b] >= 0.45 or iou_mat[a, b] >= 0.25
            ):
                suppressed[b] = True

    # Pass 2: Higher-conf cap/polcap suppresses same-size lower-conf false crystal
    for a in range(n):
        if suppressed[a] or comp_types[a] not in ("cap", "polcap"):
            continue
        score_a = float(scores[a])
        for b in range(n):
            if a == b or suppressed[b] or comp_types[b] != "crystal":
                continue
            score_b = float(scores[b])
            if (
                (score_a > score_b or (score_a == score_b and score_b < 0.28))
                and areas[a] > 0.55 * areas[b]
                and (iou_mat[a, b] >= 0.45 or contain_mat[a, b] >= 0.68)
            ):
                suppressed[b] = True

    # Pass 3: Surviving confident crystal (>= 0.28) evicts enclosed sub-box OR overlapping sub-type
    for x in range(n):
        if suppressed[x] or comp_types[x] != "crystal":
            continue
        score_x = float(scores[x])
        if score_x < 0.28:
            continue
        for p in range(n):
            if p == x or suppressed[p] or comp_types[p] not in CRYSTAL_SUPPRESSED_TYPES:
                continue
            score_p = float(scores[p])
            if (
                areas[p] <= 0.55 * areas[x]
                and contain_mat[x, p] >= 0.65
                and score_x >= score_p - 0.35
            ):
                suppressed[p] = True
                continue
            if score_x >= score_p and (
                iou_mat[x, p] >= 0.22 or contain_mat[x, p] >= 0.55
            ):
                suppressed[p] = True

    return suppressed


def suppress_crystal_cross_class_conflicts(
    detections: Sequence[VisionDetection],
) -> List[VisionDetection]:
    """Filter `VisionDetection` list using the shared crystal cross-class conflict rules."""
    if len(detections) <= 1 or not any(d.comp_type == "crystal" for d in detections):
        return list(detections)
    boxes_xyxy = np.array(
        [
            [
                float(d.bbox[0]),
                float(d.bbox[1]),
                float(d.bbox[0] + d.bbox[2]),
                float(d.bbox[1] + d.bbox[3]),
            ]
            for d in detections
        ],
        dtype=np.float32,
    )
    suppressed = compute_crystal_cross_class_suppressed(
        [d.comp_type for d in detections],
        [float(d.confidence) for d in detections],
        boxes_xyxy,
    )
    return [d for d, sup in zip(detections, suppressed) if not sup]


def _nms_single(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float,
) -> List[int]:
    """Greedy NMS on (N, 4) xyxy boxes returning kept indices sorted by score desc."""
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


def _vector_to_rot_from_down(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (0, +1) (down).
    Matches backend.vintage_library.transform_point(0, 1, rot):
      R0 -> (0, +1), R90 -> (-1, 0), R180 -> (0, -1), R270 -> (+1, 0).
    """
    if abs(dx) >= abs(dy):
        return "R270" if dx >= 0.0 else "R90"
    return "R0" if dy >= 0.0 else "R180"


def _vector_to_rot_from_up(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (0, -1) (up).
    Matches backend.vintage_library.transform_point(0, -1, rot) (used by zener A -> K):
      R0 -> (0, -1), R90 -> (+1, 0), R180 -> (0, +1), R270 -> (-1, 0).
    """
    if abs(dx) >= abs(dy):
        return "R90" if dx >= 0.0 else "R270"
    return "R0" if dy <= 0.0 else "R180"


def _vector_to_rot_from_right(dx: float, dy: float) -> str:
    """
    Map a 2D vector (dx, dy) to LTspice rotation when canonical R0 vector is (+1, 0) (right).
    Matches backend.vintage_library.transform_point(1, 0, rot) (used by B->C/E, in->out, pri->sec):
      R0 -> (+1, 0), R90 -> (0, +1), R180 -> (-1, 0), R270 -> (0, -1).
    """
    if abs(dx) >= abs(dy):
        return "R0" if dx >= 0.0 else "R180"
    return "R90" if dy >= 0.0 else "R270"


def infer_rotation_from_keypoints(
    comp_type: str,
    keypoints: Sequence[VisionKeypoint],
    bbox: Tuple[int, int, int, int],
    min_kp_conf: float = 0.25,
) -> str:
    """
    Infer LTspice component rotation ('R0', 'R90', 'R180', 'R270') directly from
    predicted keypoint geometry, falling back to bbox aspect ratio when keypoints
    are low-confidence.
    """
    x, y, w, h = bbox
    kp_map = {kp.name: kp for kp in keypoints if kp.conf >= min_kp_conf}

    # 2-pin components & 2-to-4-pin `ind` windings: directed vector from kp0 -> kp1
    # For `ind`, `p0 -> p1` encodes full 4-way loop-bulge orientation via right-hand rule:
    #   R0 (0,+1, bulge R), R90 (-1,0, bulge B), R180 (0,-1, bulge L), R270 (+1,0, bulge T).
    if comp_type in ("res", "cap", "varcap", "polcap", "ind", "diode", "zener", "voltage"):
        pin_names = CLASS_PIN_NAMES[comp_type]
        k0 = kp_map.get(pin_names[0])
        k1 = kp_map.get(pin_names[1])
        if k0 is not None and k1 is not None:
            dx = k1.x - k0.x
            dy = k1.y - k0.y
            if math.hypot(dx, dy) >= 2.0:
                if comp_type == "zener":
                    return _vector_to_rot_from_up(dx, dy)
                return _vector_to_rot_from_down(dx, dy)
        # Fallback: aspect ratio (R0 vertical vs R90 horizontal)
        return "R90" if w > h * 1.15 else "R0"

    # 3-pin variable resistor / potentiometer: canonical R0 has wiper W to the right (+1, 0)
    if comp_type == "varres":
        k0 = kp_map.get("p0")
        k1 = kp_map.get("p1")
        kw = kp_map.get("W")
        if kw is not None:
            if k0 is not None and k1 is not None:
                mx = 0.5 * (k0.x + k1.x)
                my = 0.5 * (k0.y + k1.y)
            else:
                mx = x + 0.5 * w
                my = y + 0.5 * h
            dx = kw.x - mx
            dy = kw.y - my
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        if k0 is not None and k1 is not None:
            dx = k1.x - k0.x
            dy = k1.y - k0.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R90" if w > h * 1.15 else "R0"

    # 3-pin transistors (BJT: B -> mid(C, E); FET: G -> mid(D, S))
    if comp_type in ("npn", "pnp", "njf", "pjf", "nmos", "pmos"):
        ctrl_name, p1_name, p2_name = CLASS_PIN_NAMES[comp_type]
        k_ctrl = kp_map.get(ctrl_name)
        k_p1 = kp_map.get(p1_name)
        k_p2 = kp_map.get(p2_name)
        if k_ctrl is not None and (k_p1 is not None or k_p2 is not None):
            if k_p1 is not None and k_p2 is not None:
                mx = 0.5 * (k_p1.x + k_p2.x)
                my = 0.5 * (k_p1.y + k_p2.y)
            else:
                other = k_p1 if k_p1 is not None else k_p2
                assert other is not None
                mx, my = other.x, other.y
            dx = mx - k_ctrl.x
            dy = my - k_ctrl.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        elif k_ctrl is not None:
            # Compare control pin against bbox center
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            dx = cx - k_ctrl.x
            dy = cy - k_ctrl.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        return "R0"

    # Op-amp: mid(in_pos, in_neg) -> out
    if comp_type == "opamp":
        k_in_p = kp_map.get("in_pos")
        k_in_n = kp_map.get("in_neg")
        k_out = kp_map.get("out")
        if k_out is not None and (k_in_p is not None or k_in_n is not None):
            if k_in_p is not None and k_in_n is not None:
                ix = 0.5 * (k_in_p.x + k_in_n.x)
                iy = 0.5 * (k_in_p.y + k_in_n.y)
            else:
                k_in = k_in_p if k_in_p is not None else k_in_n
                assert k_in is not None
                ix, iy = k_in.x, k_in.y
            dx = k_out.x - ix
            dy = k_out.y - iy
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        elif k_out is not None:
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            dx = k_out.x - cx
            dy = k_out.y - cy
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        return "R0"

    # 1-pin ground: terminal keypoint -> bbox center points down in R0
    if comp_type == "gnd":
        k_gnd = kp_map.get("gnd")
        if k_gnd is not None:
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            dx = cx - k_gnd.x
            dy = cy - k_gnd.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R0"

    # 1-pin antenna: bbox center -> terminal keypoint points down in R0
    if comp_type == "antenna":
        k_p0 = kp_map.get("p0")
        if k_p0 is not None:
            cx = x + 0.5 * w
            cy = y + 0.5 * h
            dx = k_p0.x - cx
            dy = k_p0.y - cy
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R0"

    # 2-pin quartz crystal (`p0`, `p1`) or 3-pin ceramic crystal filter (`p0`, `p1`, `gnd`)
    if comp_type == "crystal":
        k0 = kp_map.get("p0")
        k1 = kp_map.get("p1")
        kg = kp_map.get("gnd")
        if kg is not None:
            if k0 is not None and k1 is not None:
                mx = 0.5 * (k0.x + k1.x)
                my = 0.5 * (k0.y + k1.y)
            elif k0 is not None or k1 is not None:
                other = k0 if k0 is not None else k1
                assert other is not None
                mx, my = other.x, other.y
            else:
                mx = x + 0.5 * w
                my = y + 0.5 * h
            dx = kg.x - mx
            dy = kg.y - my
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        if k0 is not None and k1 is not None:
            dx = k1.x - k0.x
            dy = k1.y - k0.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_down(dx, dy)
        return "R90" if w > h * 1.15 else "R0"

    # IC perimeter pin (`pin` -> `exit` points outward from IC wall)
    if comp_type == "ic_pin":
        k_pin = kp_map.get("pin")
        k_exit = kp_map.get("exit")
        if k_pin is not None and k_exit is not None:
            dx = k_exit.x - k_pin.x
            dy = k_exit.y - k_pin.y
            if math.hypot(dx, dy) >= 2.0:
                return _vector_to_rot_from_right(dx, dy)
        return "R0"

    # 1-pin external port: symmetric hollow terminal post centered on its single pin
    if comp_type == "ext_port":
        return "R0"

    return "R0"


def _compute_tile_windows(
    img_w: int,
    img_h: int,
    tile_size: int,
    overlap: float,
) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping (x0, y0, x1, y1) windows covering the entire image."""
    tw = min(tile_size, img_w)
    th = min(tile_size, img_h)
    stride_x = max(64, int(round(tw * (1.0 - overlap))))
    stride_y = max(64, int(round(th * (1.0 - overlap))))

    xs: List[int] = []
    x = 0
    while True:
        if x + tw >= img_w:
            xs.append(max(0, img_w - tw))
            break
        xs.append(x)
        x += stride_x

    ys: List[int] = []
    y = 0
    while True:
        if y + th >= img_h:
            ys.append(max(0, img_h - th))
            break
        ys.append(y)
        y += stride_y

    # Deduplicate while preserving order
    xs = list(dict.fromkeys(xs))
    ys = list(dict.fromkeys(ys))
    return [(x0, y0, min(img_w, x0 + tw), min(img_h, y0 + th)) for y0 in ys for x0 in xs]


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
        iou_threshold: float = 0.45,
        jc_iou_threshold: float = 0.30,
        ic_pin_iou_threshold: float = 0.35,
        cross_class_iou_threshold: float = 0.72,
        jc_min_dist_px: float = 12.0,
        ic_pin_min_dist_px: float = 6.0,
        tile_trigger_px: int = 1100,
        tile_size: int = 896,
        tile_overlap: float = 0.28,
        suppress_retired_transformer: bool = True,
    ) -> None:
        self.weights_path: Path = (
            Path(weights_path) if weights_path is not None else DEFAULT_WEIGHTS_PATH
        )
        self.conf_threshold = float(conf_threshold)
        self.junction_conf_threshold = float(junction_conf_threshold)
        self.crossing_conf_threshold = float(crossing_conf_threshold)
        self.cap_plus_conf_threshold = float(cap_plus_conf_threshold)
        self.ic_pin_conf_threshold = float(ic_pin_conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.jc_iou_threshold = float(jc_iou_threshold)
        self.ic_pin_iou_threshold = float(ic_pin_iou_threshold)
        self.cross_class_iou_threshold = float(cross_class_iou_threshold)
        self.jc_min_dist_px = float(jc_min_dist_px)
        self.ic_pin_min_dist_px = float(ic_pin_min_dist_px)
        self.tile_trigger_px = int(tile_trigger_px)
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.suppress_retired_transformer = bool(suppress_retired_transformer)

    @property
    def is_available(self) -> bool:
        """Return True if onnxruntime is installed and the ONNX weights file exists."""
        return ort is not None and self.weights_path.resolve().is_file()

    @property
    def supports_dynamic_batch(self) -> bool:
        """Return True if the loaded ONNX model accepts dynamic batch dimensions (N > 1)."""
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return False
        return bool(sess_bundle[1].get("supports_dynamic_batch", False))

    def _ensure_session(self) -> Optional[Tuple[Any, Dict[str, Any]]]:
        return _get_or_create_session(self.weights_path)

    @staticmethod
    def _prepare_crop_tensor(
        meta: Dict[str, Any],
        rgb_crop: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, int, int]:
        """Letterbox an RGB crop and convert to a single NCHW tensor of shape (1, 3, H, W)."""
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
        suppress_retired_transformer: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Decode one model output array into full-image (boxes, scores, class_ids, kpts).

        Supports 23-class (`C=39`), 24-class (`C=40`, adding `23: ext_port`), and
        26-class (`C=42`, adding `24: ic_pin` and `25: crystal`) ONNX weights
        seamlessly by auto-detecting `model_num_classes = C - 4 - NUM_KEYPOINTS * KPT_DIMS`.
        """
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        kpt_channels = NUM_KEYPOINTS * KPT_DIMS
        if model_num_classes is not None and model_num_classes > 0:
            expected_c = 4 + int(model_num_classes) + kpt_channels
            if arr.shape[0] == expected_c and arr.shape[1] != expected_c:
                preds = arr.T  # (num_preds, expected_c)
            elif arr.shape[1] == expected_c:
                preds = arr
            elif arr.shape[0] < arr.shape[1]:
                preds = arr.T
            else:
                preds = arr
        else:
            known_cs = {
                4 + NUM_CLASSES + kpt_channels,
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

        if preds.shape[0] == 0 or nc <= 0 or preds.shape[1] < 4 + nc:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0, NUM_KEYPOINTS, KPT_DIMS), dtype=np.float32),
            )

        cls_scores = preds[:, 4 : 4 + nc]
        if nc > EXT_PORT_CLASS_ID:
            # Dual-tower non-interference:
            #  - Core classes: 0..22 plus 25 (`crystal`) when present compete cleanly via argmax
            #    (excluding retired slot 4 `transformer` when `suppress_retired_transformer=True`
            #    so stray class-4 logits never steal anchors from independent `ind` windings).
            #  - Class 23 (`ext_port`) decodes independently on anchors not owned by a confident
            #    core symbol (>= 0.45) so zero core anchors are stolen.
            #  - Class 24 (`ic_pin`, when nc >= 25) decodes independently so perimeter pins never
            #    steal anchors from or get blocked by overlapping `ic`/`opamp` anchors.
            base_core = [
                c for c in range(EXT_PORT_CLASS_ID)
                if not (suppress_retired_transformer and c == TRANSFORMER_CLASS_ID)
            ]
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

            if (
                not np.any(core_mask)
                and not np.any(port_mask)
                and (ic_pin_mask is None or not np.any(ic_pin_mask))
            ):
                return (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0, NUM_KEYPOINTS, KPT_DIMS), dtype=np.float32),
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
            preds = np.concatenate(sel_preds_list, axis=0)
            scores = np.concatenate(sel_scores_list, axis=0)
            class_ids = np.concatenate(sel_cids_list, axis=0)
        else:
            if suppress_retired_transformer and nc > TRANSFORMER_CLASS_ID:
                cls_scores = cls_scores.copy()
                cls_scores[:, TRANSFORMER_CLASS_ID] = -1.0
            class_ids = np.argmax(cls_scores, axis=1)
            scores = cls_scores[np.arange(len(preds)), class_ids]

            mask = scores >= min_any_conf
            if not np.any(mask):
                return (
                    np.zeros((0, 4), dtype=np.float32),
                    np.zeros((0,), dtype=np.float32),
                    np.zeros((0,), dtype=np.int64),
                    np.zeros((0, NUM_KEYPOINTS, KPT_DIMS), dtype=np.float32),
                )

            preds = preds[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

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
        """
        Run a single ONNX forward pass on an RGB crop and decode raw candidate
        boxes (N, 4 xyxy), scores (N,), class_ids (N,), and keypoints (N, 4, 3)
        mapped back to full-image coordinates.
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
            suppress_retired_transformer=self.suppress_retired_transformer,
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
    ) -> VisionResult:
        """Apply class-aware NMS, cross-class dedup, keypoint decoding, and J/C/cap_plus/ic_pin dedup."""
        cp_thr = self.cap_plus_conf_threshold if cap_plus_thr is None else float(cap_plus_thr)
        ip_thr = self.ic_pin_conf_threshold if ic_pin_thr is None else float(ic_pin_thr)
        ip_iou = self.ic_pin_iou_threshold if ic_pin_iou is None else float(ic_pin_iou)
        if len(scores) == 0:
            return VisionResult(
                detections=[],
                junctions=[],
                crossings=[],
                cap_plus_marks=[],
                ic_pins=[],
                model_name=model_name,
                inference_ms=elapsed_ms,
                image_width=img_w,
                image_height=img_h,
                tiled=tiled,
            )

        boxes = boxes.copy()
        kpts = kpts.copy()
        boxes[:, 0] = np.clip(boxes[:, 0], 0.0, float(img_w))
        boxes[:, 1] = np.clip(boxes[:, 1], 0.0, float(img_h))
        boxes[:, 2] = np.clip(boxes[:, 2], 0.0, float(img_w))
        boxes[:, 3] = np.clip(boxes[:, 3], 0.0, float(img_h))
        kpts[:, :, 0] = np.clip(kpts[:, :, 0], 0.0, float(img_w))
        kpts[:, :, 1] = np.clip(kpts[:, :, 1], 0.0, float(img_h))

        # --- 1. Component detections (class-aware NMS + high-IoU cross-class dedup) ---
        comp_indices_kept: List[int] = []
        for cid in COMPONENT_CLASS_IDS:
            if self.suppress_retired_transformer and cid == TRANSFORMER_CLASS_ID:
                continue
            cid_thr = max(comp_thr, 0.40) if ID_TO_CLASS.get(cid) in ("ic", "opamp") else comp_thr
            cls_mask = (cids == cid) & (scores >= cid_thr)
            idx_pool = np.flatnonzero(cls_mask)
            if idx_pool.size == 0:
                continue
            kept_local = _nms_single(boxes[idx_pool], scores[idx_pool], comp_iou)
            comp_indices_kept.extend(int(idx_pool[k]) for k in kept_local)

        # Sort purely by descending confidence so a lower-conf false-positive `crystal`
        # NEVER overrides a higher-conf same-size `polcap`/`cap` or overlapping `ic`!
        comp_indices_kept.sort(key=lambda i: float(scores[i]), reverse=True)
        final_comp_indices: List[int] = []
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
                    # Never let an ext_port detection suppress a core circuit symbol (0..21)
                    if cid_a == EXT_PORT_CLASS_ID and cid_b != EXT_PORT_CLASS_ID:
                        continue
                    # Deduplicate stacked identical cap/polcap detections on blurry scans
                    if (
                        cname_a in ("cap", "polcap")
                        and cname_b in ("cap", "polcap")
                        and (iou_mat[a, b] >= 0.35 or contain_mat[a, b] >= 0.62)
                    ):
                        suppressed[b] = True
                        continue
                    if iou_mat[a, b] >= self.cross_class_iou_threshold:
                        suppressed[b] = True

        detections: List[VisionDetection] = []
        for idx in final_comp_indices:
            cid = int(cids[idx])
            comp_type = ID_TO_CLASS.get(cid)
            if comp_type is None:
                continue
            x1, y1, x2, y2 = boxes[idx]
            bx = int(round(float(x1)))
            by = int(round(float(y1)))
            bw = max(1, int(round(float(x2 - x1))))
            bh = max(1, int(round(float(y2 - y1))))
            bbox = (bx, by, bw, bh)
            cx = 0.5 * float(x1 + x2)
            cy = 0.5 * float(y1 + y2)

            pin_names = CLASS_PIN_NAMES.get(comp_type, ())
            n_pins = CLASS_PIN_COUNT.get(comp_type, 0)
            det_kpts: List[VisionKeypoint] = []
            for p_idx in range(min(n_pins, NUM_KEYPOINTS)):
                kx = float(kpts[idx, p_idx, 0])
                ky = float(kpts[idx, p_idx, 1])
                kconf = float(kpts[idx, p_idx, 2])
                det_kpts.append(
                    VisionKeypoint(name=pin_names[p_idx], x=kx, y=ky, conf=kconf)
                )

            rotation = infer_rotation_from_keypoints(comp_type, det_kpts, bbox)
            detections.append(
                VisionDetection(
                    class_id=cid,
                    comp_type=comp_type,
                    bbox=bbox,
                    cx=cx,
                    cy=cy,
                    confidence=float(scores[idx]),
                    rotation=rotation,
                    keypoints=det_kpts,
                )
            )

        # --- 2. Junction & Crossing detections (tighter NMS + mutual distance dedup) ---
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
        accepted_jc_pts: List[Tuple[float, float]] = []
        min_d2 = self.jc_min_dist_px * self.jc_min_dist_px

        for gi, sc, cid in jc_candidates:
            x1, y1, x2, y2 = boxes[gi]
            bx = int(round(float(x1)))
            by = int(round(float(y1)))
            bw = max(1, int(round(float(x2 - x1))))
            bh = max(1, int(round(float(y2 - y1))))
            bbox = (bx, by, bw, bh)

            kx, ky, kconf = float(kpts[gi, 0, 0]), float(kpts[gi, 0, 1]), float(kpts[gi, 0, 2])
            pad = 4.0
            if (
                kconf >= 0.30
                and (x1 - pad) <= kx <= (x2 + pad)
                and (y1 - pad) <= ky <= (y2 + pad)
            ):
                px, py = kx, ky
            else:
                px, py = 0.5 * float(x1 + x2), 0.5 * float(y1 + y2)

            too_close = False
            for ax, ay in accepted_jc_pts:
                dx = px - ax
                dy = py - ay
                if dx * dx + dy * dy < min_d2:
                    too_close = True
                    break
            if too_close:
                continue

            accepted_jc_pts.append((px, py))
            if cid == JUNCTION_CLASS_ID:
                junctions.append(VisionJunction(x=px, y=py, confidence=sc, bbox=bbox))
            else:
                crossings.append(VisionCrossing(x=px, y=py, confidence=sc, bbox=bbox))

        # --- 3. Capacitor '+' polarity marks (class 22: NMS + distance dedup across tiles) ---
        cap_plus_marks: List[VisionCapPlus] = []
        cp_pool = np.flatnonzero((cids == CAP_PLUS_CLASS_ID) & (scores >= cp_thr))
        if cp_pool.size > 0:
            kept_cp = _nms_single(boxes[cp_pool], scores[cp_pool], jc_iou)
            cp_cands = [(int(cp_pool[k]), float(scores[cp_pool[k]])) for k in kept_cp]
            cp_cands.sort(key=lambda item: item[1], reverse=True)
            accepted_cp_pts: List[Tuple[float, float]] = []
            for gi, sc in cp_cands:
                x1, y1, x2, y2 = boxes[gi]
                bx = int(round(float(x1)))
                by = int(round(float(y1)))
                bw = max(1, int(round(float(x2 - x1))))
                bh = max(1, int(round(float(y2 - y1))))
                bbox = (bx, by, bw, bh)

                kx, ky, kconf = float(kpts[gi, 0, 0]), float(kpts[gi, 0, 1]), float(kpts[gi, 0, 2])
                pad = 4.0
                if (
                    kconf >= 0.30
                    and (x1 - pad) <= kx <= (x2 + pad)
                    and (y1 - pad) <= ky <= (y2 + pad)
                ):
                    px, py = kx, ky
                else:
                    px, py = 0.5 * float(x1 + x2), 0.5 * float(y1 + y2)

                if any((px - ax) ** 2 + (py - ay) ** 2 < min_d2 for ax, ay in accepted_cp_pts):
                    continue
                accepted_cp_pts.append((px, py))
                cap_plus_marks.append(VisionCapPlus(x=px, y=py, confidence=sc, bbox=bbox))

        # --- 4. IC perimeter pin detections (class 24: tight NMS + pin-center dedup) ---
        ic_pins: List[VisionDetection] = []
        ip_pool = np.flatnonzero((cids == IC_PIN_CLASS_ID) & (scores >= ip_thr))
        if ip_pool.size > 0:
            kept_ip = _nms_single(boxes[ip_pool], scores[ip_pool], ip_iou)
            ip_cands = [(int(ip_pool[k]), float(scores[ip_pool[k]])) for k in kept_ip]
            ip_cands.sort(key=lambda item: item[1], reverse=True)
            accepted_ip_pts: List[Tuple[float, float]] = []
            ip_min_d2 = self.ic_pin_min_dist_px * self.ic_pin_min_dist_px
            ip_pin_names = CLASS_PIN_NAMES.get("ic_pin", ("pin", "exit"))
            for gi, sc in ip_cands:
                x1, y1, x2, y2 = boxes[gi]
                bx = int(round(float(x1)))
                by = int(round(float(y1)))
                bw = max(1, int(round(float(x2 - x1))))
                bh = max(1, int(round(float(y2 - y1))))
                bbox = (bx, by, bw, bh)
                cx = 0.5 * float(x1 + x2)
                cy = 0.5 * float(y1 + y2)

                det_kpts: List[VisionKeypoint] = []
                for p_idx in range(min(len(ip_pin_names), NUM_KEYPOINTS)):
                    det_kpts.append(
                        VisionKeypoint(
                            name=ip_pin_names[p_idx],
                            x=float(kpts[gi, p_idx, 0]),
                            y=float(kpts[gi, p_idx, 1]),
                            conf=float(kpts[gi, p_idx, 2]),
                        )
                    )
                pin_kp = det_kpts[0] if det_kpts else None
                px_ref = pin_kp.x if (pin_kp is not None and pin_kp.conf >= 0.25) else cx
                py_ref = pin_kp.y if (pin_kp is not None and pin_kp.conf >= 0.25) else cy
                if any((px_ref - ax) ** 2 + (py_ref - ay) ** 2 < ip_min_d2 for ax, ay in accepted_ip_pts):
                    continue
                accepted_ip_pts.append((px_ref, py_ref))
                rot_ip = infer_rotation_from_keypoints("ic_pin", det_kpts, bbox)
                ic_pins.append(
                    VisionDetection(
                        class_id=IC_PIN_CLASS_ID,
                        comp_type="ic_pin",
                        bbox=bbox,
                        cx=cx,
                        cy=cy,
                        confidence=sc,
                        rotation=rot_ip,
                        keypoints=det_kpts,
                    )
                )

        return VisionResult(
            detections=detections,
            junctions=junctions,
            crossings=crossings,
            cap_plus_marks=cap_plus_marks,
            ic_pins=ic_pins,
            model_name=model_name,
            inference_ms=elapsed_ms,
            image_width=img_w,
            image_height=img_h,
            tiled=tiled,
        )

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
        iou_threshold: Optional[float] = None,
        jc_iou_threshold: Optional[float] = None,
        ic_pin_iou_threshold: Optional[float] = None,
    ) -> Optional[List[VisionResult]]:
        """
        Run ONNX inference across a sequence of schematic crops (BGR or grayscale).

        Automatically inspects the ONNX input shape:
          - Dynamic batch models execute true batched ``(B, 3, H, W)`` forward passes.
          - Static ``batch=1`` models (such as ``yolov11n_pose_circuit.onnx``) execute
            concurrently via a bounded ``ThreadPoolExecutor`` over the thread-safe
            cached ``InferenceSession`` with zero shape-mismatch overhead.

        Returns:
            List of ``VisionResult`` aligned 1:1 with ``crops``, or ``None`` if ONNX
            weights / ``onnxruntime`` are unavailable.
        """
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return None
        session, meta = sess_bundle

        n_crops = len(crops)
        if n_crops == 0:
            return []

        comp_thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        junc_thr = (
            self.junction_conf_threshold
            if junction_conf_threshold is None
            else float(junction_conf_threshold)
        )
        cross_thr = (
            self.crossing_conf_threshold
            if crossing_conf_threshold is None
            else float(crossing_conf_threshold)
        )
        cp_thr = (
            self.cap_plus_conf_threshold
            if cap_plus_conf_threshold is None
            else float(cap_plus_conf_threshold)
        )
        ip_thr = (
            self.ic_pin_conf_threshold
            if ic_pin_conf_threshold is None
            else float(ic_pin_conf_threshold)
        )
        comp_iou = self.iou_threshold if iou_threshold is None else float(iou_threshold)
        jc_iou = self.jc_iou_threshold if jc_iou_threshold is None else float(jc_iou_threshold)
        ip_iou = self.ic_pin_iou_threshold if ic_pin_iou_threshold is None else float(ic_pin_iou_threshold)
        min_any_conf = min(comp_thr, junc_thr, cross_thr, cp_thr, ip_thr)
        eff_batch = max(1, int(batch_size))
        model_name = str(meta["model_name"])

        def _infer_one(crop: np.ndarray) -> VisionResult:
            if crop is None or crop.size == 0:
                return VisionResult(model_name=model_name)
            t_start = time.perf_counter()
            rgb = _to_rgb(crop)
            ch, cw = rgb.shape[:2]
            boxes, scores, cids, kpts = self._run_raw_crop(
                session, meta, rgb, 0.0, 0.0, min_any_conf
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            return self._postprocess_raw(
                boxes,
                scores,
                cids,
                kpts,
                img_w=cw,
                img_h=ch,
                comp_thr=comp_thr,
                junc_thr=junc_thr,
                cross_thr=cross_thr,
                comp_iou=comp_iou,
                jc_iou=jc_iou,
                model_name=model_name,
                elapsed_ms=elapsed_ms,
                tiled=False,
                cap_plus_thr=cp_thr,
                ic_pin_thr=ip_thr,
                ic_pin_iou=ip_iou,
            )

        # Path A: True dynamic-batch ONNX forward pass
        if meta.get("supports_dynamic_batch", False) and eff_batch > 1 and n_crops > 1:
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
                        min_any_conf,
                        model_num_classes=meta.get("model_num_classes"),
                        suppress_retired_transformer=self.suppress_retired_transformer,
                    )
                    results[orig_idx] = self._postprocess_raw(
                        boxes,
                        scores,
                        cids,
                        kpts,
                        img_w=cw,
                        img_h=ch,
                        comp_thr=comp_thr,
                        junc_thr=junc_thr,
                        cross_thr=cross_thr,
                        comp_iou=comp_iou,
                        jc_iou=jc_iou,
                        model_name=model_name,
                        elapsed_ms=per_item_ms,
                        tiled=False,
                        cap_plus_thr=cp_thr,
                        ic_pin_thr=ip_thr,
                        ic_pin_iou=ip_iou,
                    )
            return results

        # Path B: Static batch=1 model (thread-safe concurrent execution via ThreadPoolExecutor)
        if n_crops == 1 or eff_batch == 1:
            return [_infer_one(crop) for crop in crops]

        max_workers = min(eff_batch, n_crops, 8)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return list(executor.map(_infer_one, crops))

    def detect(
        self,
        image: np.ndarray,
        *,
        conf_threshold: Optional[float] = None,
        junction_conf_threshold: Optional[float] = None,
        crossing_conf_threshold: Optional[float] = None,
        cap_plus_conf_threshold: Optional[float] = None,
        ic_pin_conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        jc_iou_threshold: Optional[float] = None,
        ic_pin_iou_threshold: Optional[float] = None,
        tile_trigger_px: Optional[int] = None,
        tile_size: Optional[int] = None,
        tile_overlap: Optional[float] = None,
        force_tiling: Optional[bool] = None,
        auto_scale_tiling: bool = True,
    ) -> Optional[VisionResult]:
        """
        Run YOLOv11n-pose ONNX inference on a schematic image (BGR or grayscale ndarray).

        For all small/medium images (``max(h, w) <= 2200``), runs the exact legacy
        single-pass / uniform-tile path for 100% backward compatibility.
        For huge full-sheet schematics (``max(h, w) > 2200``) when
        ``auto_scale_tiling=True`` and ``force_tiling is not False``, routes through
        ``tiler.detect_large_schematic_tiled`` (auto-scale calibration + ink-gated
        overlapping tiles + Keep-Core weighted stitching).

        Returns:
            VisionResult with detections, junctions, crossings, timing, and metadata,
            or None cleanly if ONNX weights are missing or onnxruntime is unavailable.
        """
        sess_bundle = self._ensure_session()
        if sess_bundle is None:
            return None
        session, meta = sess_bundle

        if image is None or image.size == 0:
            return VisionResult(model_name=meta["model_name"])

        img_h_in, img_w_in = image.shape[:2]
        t_trigger_eff = self.tile_trigger_px if tile_trigger_px is None else int(tile_trigger_px)
        t_overlap_eff = self.tile_overlap if tile_overlap is None else float(tile_overlap)

        if (
            auto_scale_tiling
            and force_tiling is not False
            and tile_size is None
            and max(img_h_in, img_w_in) > 2200
        ):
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

        # Medium-dense schematics (1100..2200px): run one fast scale/density probe and,
        # whenever the sheet exceeds ~1.18x symbol-calibrated training tile scale OR holds
        # >=38 dense components, split into symbol-scale-matched overlapping tiles (overlap
        # ~0.28..0.30, tile_size in [640..1360]) with Keep-Core stitching so the detector
        # always sees small circuits with ~10-25 elements per tile instead of cramming 50+
        # elements into one 640x640 forward pass (and without naive seam-clipping FPs!).
        if (
            auto_scale_tiling
            and force_tiling is not True
            and force_tiling is not False
            and tile_size is None
            and t_trigger_eff < max(img_h_in, img_w_in) <= 2200
        ):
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
            if probe_res is not None:
                from backend.vision_model.tiler import (
                    _SCALE_PROBE_CLASSES,
                    _estimate_symbol_span_fallback,
                    build_medium_tile_plan,
                    detect_large_schematic_tiled,
                )

                strict_spans = [
                    float(max(d.bbox[2], d.bbox[3]))
                    for d in probe_res.detections
                    if d.comp_type in _SCALE_PROBE_CLASSES
                    and d.confidence >= 0.30
                    and max(d.bbox[2], d.bbox[3]) >= 8
                ]
                if len(strict_spans) >= 3:
                    est_sym = float(np.median(strict_spans))
                else:
                    relaxed_spans = [
                        float(max(d.bbox[2], d.bbox[3]))
                        for d in probe_res.detections
                        if d.comp_type not in ("ic", "opamp", "ext_port")
                        and max(d.bbox[2], d.bbox[3]) >= 8
                    ]
                    if len(relaxed_spans) >= 3:
                        est_sym = float(np.median(relaxed_spans))
                    else:
                        est_sym = _estimate_symbol_span_fallback(
                            image, [(img_w_in // 2, img_h_in // 2)]
                        )

                # Floor medium tile scale at 832px on larger medium scans (>1400px) so
                # upscaled low-res full-page overviews (tiny 15-22px symbols) do not
                # over-zoom into 640px JPEG-artifact tiles, while dense 1100..1400px
                # crops still tighten cleanly to ~768..832px overlapping windows.
                max_dim = max(img_h_in, img_w_in)
                med_floor = 832 if max_dim > 1400 else 768
                cal_tile_size = int(min(1360, max(med_floor, int(round(18.0 * est_sym)))))
                n_probe_dets = sum(1 for d in probe_res.detections if d.comp_type != "ext_port")
                needs_split = (max_dim > int(round(cal_tile_size * 1.18))) or (n_probe_dets >= 38)
                if not needs_split:
                    return probe_res

                # If dense (>=38 comps) yet cal_tile_size was near max_dim, tighten tile_size so it splits cleanly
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

        t0 = time.perf_counter()
        rgb = _to_rgb(image)
        img_h, img_w = rgb.shape[:2]

        comp_thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        junc_thr = (
            self.junction_conf_threshold
            if junction_conf_threshold is None
            else float(junction_conf_threshold)
        )
        cross_thr = (
            self.crossing_conf_threshold
            if crossing_conf_threshold is None
            else float(crossing_conf_threshold)
        )
        cp_thr = (
            self.cap_plus_conf_threshold
            if cap_plus_conf_threshold is None
            else float(cap_plus_conf_threshold)
        )
        ip_thr = (
            self.ic_pin_conf_threshold
            if ic_pin_conf_threshold is None
            else float(ic_pin_conf_threshold)
        )
        comp_iou = self.iou_threshold if iou_threshold is None else float(iou_threshold)
        jc_iou = self.jc_iou_threshold if jc_iou_threshold is None else float(jc_iou_threshold)
        ip_iou = self.ic_pin_iou_threshold if ic_pin_iou_threshold is None else float(ic_pin_iou_threshold)
        t_trigger = self.tile_trigger_px if tile_trigger_px is None else int(tile_trigger_px)
        t_size = self.tile_size if tile_size is None else int(tile_size)
        t_overlap = self.tile_overlap if tile_overlap is None else float(tile_overlap)

        min_any_conf = min(comp_thr, junc_thr, cross_thr, cp_thr, ip_thr)
        use_tiling = (
            force_tiling
            if force_tiling is not None
            else (max(img_h, img_w) > t_trigger)
        )
        # Compact wide/short crisp schematics (e.g. 700x300 GIFs with ~40px symbols):
        # split into overlapping ~360px tiles so YOLO sees symbols at ~1.8x native training scale.
        if (
            not use_tiling
            and force_tiling is None
            and auto_scale_tiling
            and tile_size is None
            and min(img_h, img_w) <= 360
            and max(img_h, img_w) >= int(1.8 * min(img_h, img_w))
            and max(img_h, img_w) <= 800
        ):
            use_tiling = True
            t_size = max(320, min(400, min(img_h, img_w) + 60))

        all_boxes: List[np.ndarray] = []
        all_scores: List[np.ndarray] = []
        all_cids: List[np.ndarray] = []
        all_kpts: List[np.ndarray] = []

        if use_tiling:
            windows = _compute_tile_windows(img_w, img_h, t_size, t_overlap)
            edge_margin = 6.0
            for x0, y0, x1, y1 in windows:
                crop = rgb[y0:y1, x0:x1]
                boxes, scores, cids, kpts = self._run_raw_crop(
                    session, meta, crop, float(x0), float(y0), min_any_conf
                )
                if len(scores) == 0:
                    continue
                # Suppress boxes heavily clipped against an internal tile edge when
                # another overlapping tile covers that symbol cleanly.
                keep_tile = np.ones(len(scores), dtype=bool)
                for idx in range(len(scores)):
                    bx1, by1, bx2, by2 = boxes[idx]
                    bcx = 0.5 * (bx1 + bx2)
                    bcy = 0.5 * (by1 + by2)
                    clipped_left = x0 > 0 and bx1 <= x0 + edge_margin and bcx < x0 + 0.12 * (x1 - x0)
                    clipped_right = x1 < img_w and bx2 >= x1 - edge_margin and bcx > x1 - 0.12 * (x1 - x0)
                    clipped_top = y0 > 0 and by1 <= y0 + edge_margin and bcy < y0 + 0.12 * (y1 - y0)
                    clipped_bot = y1 < img_h and by2 >= y1 - edge_margin and bcy > y1 - 0.12 * (y1 - y0)
                    if clipped_left or clipped_right or clipped_top or clipped_bot:
                        # Down-weight instead of hard-dropping so nothing at seam is lost
                        scores[idx] *= 0.65
                        if scores[idx] < min_any_conf:
                            keep_tile[idx] = False
                if np.any(keep_tile):
                    all_boxes.append(boxes[keep_tile])
                    all_scores.append(scores[keep_tile])
                    all_cids.append(cids[keep_tile])
                    all_kpts.append(kpts[keep_tile])
        else:
            boxes, scores, cids, kpts = self._run_raw_crop(
                session, meta, rgb, 0.0, 0.0, min_any_conf
            )
            if len(scores) > 0:
                all_boxes.append(boxes)
                all_scores.append(scores)
                all_cids.append(cids)
                all_kpts.append(kpts)

        if not all_boxes:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return VisionResult(
                detections=[],
                junctions=[],
                crossings=[],
                cap_plus_marks=[],
                model_name=meta["model_name"],
                inference_ms=elapsed_ms,
                image_width=img_w,
                image_height=img_h,
                tiled=use_tiling,
            )

        boxes = np.concatenate(all_boxes, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        cids = np.concatenate(all_cids, axis=0)
        kpts = np.concatenate(all_kpts, axis=0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._postprocess_raw(
            boxes,
            scores,
            cids,
            kpts,
            img_w=img_w,
            img_h=img_h,
            comp_thr=comp_thr,
            junc_thr=junc_thr,
            cross_thr=cross_thr,
            comp_iou=comp_iou,
            jc_iou=jc_iou,
            model_name=meta["model_name"],
            elapsed_ms=elapsed_ms,
            tiled=use_tiling,
            cap_plus_thr=cp_thr,
            ic_pin_thr=ip_thr,
            ic_pin_iou=ip_iou,
        )


_DEFAULT_DETECTOR: Optional[VisionDetector] = None


def get_detector(weights_path: Optional[Path | str] = None) -> VisionDetector:
    """Return a shared VisionDetector instance (singleton for default weights)."""
    global _DEFAULT_DETECTOR
    if weights_path is not None:
        return VisionDetector(weights_path=weights_path)
    if _DEFAULT_DETECTOR is None:
        _DEFAULT_DETECTOR = VisionDetector()
    return _DEFAULT_DETECTOR


def detect_schematic(
    image: np.ndarray,
    *,
    weights_path: Optional[Path | str] = None,
    **kwargs: Any,
) -> Optional[VisionResult]:
    """Convenience entry point returning VisionResult or None if weights unavailable."""
    return get_detector(weights_path).detect(image, **kwargs)
