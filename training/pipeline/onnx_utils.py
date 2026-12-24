"""Shared PyTorch device selection, ONNX FP16 weight packing, verification, and PoseMetrics helpers."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np

from backend.vision_model.schema import (
    CLASS_NAMES,
    KPT_DIMS,
    NUM_CLASSES,
    NUM_KEYPOINTS,
)


def select_device(requested: str) -> str:
    """Resolve ``'auto'`` to the best available PyTorch accelerator (MPS, CUDA, or CPU)."""
    if requested != "auto":
        return requested
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "0"
    return "cpu"


def compress_onnx_weights_fp16(
    fp32_onnx_path: Path,
    out_onnx_path: Path,
    min_elements: int = 128,
) -> Dict[str, Any]:
    """
    Convert learned Conv / Gemm / MatMul FP32 weight initializers (>= min_elements)
    to FP16 storage with leading Cast -> FP32 nodes.

    Keeps anchor grids, strides, biases, DFL projections, and model I/O in exact FP32
    so strict `onnx.checker.check_model` passes and CPUExecutionProvider runs at
    full FP32 NEON speed after constant folding.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(fp32_onnx_path))

    weight_consumers: Set[str] = set()
    for node in model.graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul"):
            if node.op_type in ("Conv", "Gemm") and len(node.input) >= 2:
                weight_consumers.add(node.input[1])
            elif node.op_type == "MatMul":
                for inp_name in node.input:
                    weight_consumers.add(inp_name)

    new_initializers = []
    cast_nodes = []
    converted_tensors = 0
    converted_params = 0
    total_params = 0

    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            total_params += int(arr.size)
            if (
                init.name in weight_consumers
                and arr.ndim >= 2
                and arr.size >= min_elements
            ):
                arr_fp16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                fp16_name = f"{init.name}__fp16"
                new_initializers.append(numpy_helper.from_array(arr_fp16, name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        to=TensorProto.FLOAT,
                        name=f"Cast_{init.name}_to_fp32",
                    )
                )
                converted_tensors += 1
                converted_params += int(arr.size)
                continue
        new_initializers.append(init)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)
    for cnode in reversed(cast_nodes):
        model.graph.node.insert(0, cnode)

    # Sanitize ONNX metadata so no local filesystem paths leak into exported weights
    clean_desc = "RetroSchem YOLOv11n-pose circuit symbol, pin-keypoint, junction & crossing detector v5"
    found_desc = False
    for prop in model.metadata_props:
        if prop.key == "description":
            prop.value = clean_desc
            found_desc = True
        elif "/Users/" in prop.value or "/home/" in prop.value or "C:\\" in prop.value:
            prop.value = "sanitized"
    if not found_desc:
        entry = model.metadata_props.add()
        entry.key = "description"
        entry.value = clean_desc
    if "/Users/" in (model.doc_string or "") or "/home/" in (model.doc_string or ""):
        model.doc_string = ""

    onnx.checker.check_model(model)
    out_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_onnx_path))

    fp32_mb = fp32_onnx_path.stat().st_size / (1024 * 1024)
    out_mb = out_onnx_path.stat().st_size / (1024 * 1024)
    return {
        "fp32_mb": round(fp32_mb, 3),
        "exported_mb": round(out_mb, 3),
        "converted_tensors": converted_tensors,
        "converted_params": converted_params,
        "total_float_params": total_params,
    }


def verify_onnx_export(
    fp32_path: Path,
    exported_path: Path,
    imgsz: int = 640,
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare FP32 ONNX vs exported ONNX on accuracy and benchmark CPU latency."""
    import cv2
    import onnxruntime as ort

    def make_sess(path: Path) -> ort.InferenceSession:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(path), sess_options=so, providers=["CPUExecutionProvider"]
        )

    if sample_image is not None and sample_image.is_file():
        bgr = cv2.imread(str(sample_image))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
        x = (rgb.transpose(2, 0, 1)[None, ...].astype(np.float32)) / 255.0
    else:
        rng = np.random.default_rng(42)
        x = rng.random((1, 3, imgsz, imgsz), dtype=np.float32)

    s_fp32 = make_sess(fp32_path)
    y_fp32 = s_fp32.run(
        [s_fp32.get_outputs()[0].name], {s_fp32.get_inputs()[0].name: x}
    )[0].astype(np.float32)

    s_exp = make_sess(exported_path)
    inp = s_exp.get_inputs()[0]
    out_name = s_exp.get_outputs()[0].name
    x_in = x.astype(np.float16) if "float16" in (inp.type or "") else x

    # Warmup
    y_exp = s_exp.run([out_name], {inp.name: x_in})[0].astype(np.float32)

    times_ms: List[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        y_exp = s_exp.run([out_name], {inp.name: x_in})[0].astype(np.float32)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    expected_channels = 4 + NUM_CLASSES + NUM_KEYPOINTS * KPT_DIMS
    diff = np.abs(y_fp32 - y_exp)

    arr_diff = diff[0]
    if arr_diff.shape[0] != expected_channels and arr_diff.shape[1] == expected_channels:
        arr_diff = arr_diff.T

    box_max_diff = float(np.max(arr_diff[:4]))
    box_mean_diff = float(np.mean(arr_diff[:4]))
    cls_max_diff = float(np.max(arr_diff[4 : 4 + NUM_CLASSES]))
    cls_mean_diff = float(np.mean(arr_diff[4 : 4 + NUM_CLASSES]))
    kpt_max_diff = (
        float(np.max(arr_diff[4 + NUM_CLASSES :]))
        if arr_diff.shape[0] > 4 + NUM_CLASSES
        else 0.0
    )
    kpt_mean_diff = (
        float(np.mean(arr_diff[4 + NUM_CLASSES :]))
        if arr_diff.shape[0] > 4 + NUM_CLASSES
        else 0.0
    )

    return {
        "output_shape": list(y_exp.shape),
        "expected_channels": expected_channels,
        "exported_size_mb": round(exported_path.stat().st_size / (1024 * 1024), 3),
        "median_latency_ms": round(float(np.median(times_ms)), 2),
        "p90_latency_ms": round(float(np.percentile(times_ms, 90)), 2),
        "box_max_abs_diff_px": round(box_max_diff, 5),
        "box_mean_abs_diff_px": round(box_mean_diff, 5),
        "cls_max_abs_diff": round(cls_max_diff, 6),
        "cls_mean_abs_diff": round(cls_mean_diff, 6),
        "kpt_max_abs_diff": round(kpt_max_diff, 5),
        "kpt_mean_abs_diff": round(kpt_mean_diff, 5),
    }


def extract_metrics(val_results: Any) -> Dict[str, Any]:
    """Extract clean summary metrics from an Ultralytics PoseMetrics result."""
    metrics: Dict[str, Any] = {}
    if val_results is None:
        return metrics
    box = getattr(val_results, "box", None)
    pose = getattr(val_results, "pose", None)
    if box is not None:
        metrics["box_precision"] = round(float(getattr(box, "mp", 0.0)), 4)
        metrics["box_recall"] = round(float(getattr(box, "mr", 0.0)), 4)
        metrics["box_mAP50"] = round(float(getattr(box, "map50", 0.0)), 4)
        metrics["box_mAP50_95"] = round(float(getattr(box, "map", 0.0)), 4)
        ap50_per_cls = getattr(box, "ap50", None)
        if ap50_per_cls is not None and len(ap50_per_cls) == NUM_CLASSES:
            metrics["per_class_box_mAP50"] = {
                CLASS_NAMES[i]: round(float(ap50_per_cls[i]), 4)
                for i in range(NUM_CLASSES)
            }
    if pose is not None:
        metrics["pose_precision"] = round(float(getattr(pose, "mp", 0.0)), 4)
        metrics["pose_recall"] = round(float(getattr(pose, "mr", 0.0)), 4)
        metrics["pose_mAP50"] = round(float(getattr(pose, "map50", 0.0)), 4)
        metrics["pose_mAP50_95"] = round(float(getattr(pose, "map", 0.0)), 4)
    return metrics


__all__ = [
    "compress_onnx_weights_fp16",
    "extract_metrics",
    "select_device",
    "verify_onnx_export",
]
