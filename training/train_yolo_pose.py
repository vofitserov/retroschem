#!/usr/bin/env python3
"""
Train YOLOv11n-pose on the synthetic vintage schematic dataset (Apple M4 Pro MPS)
and export a lightweight (~5.7-6.0 MB) ONNX model to
`backend/vision_model/weights/yolov11n_pose_circuit.onnx`.

Run inside `.venv-train`:
    ./.venv-train/bin/python training/train_yolo_pose.py

For Round 2 fine-tuning from a prior checkpoint:
    ./.venv-train/bin/python training/train_yolo_pose.py \
        --weights training/runs/pose/yolov11n_circuit_v1/weights/best.pt \
        --epochs 25 --lr0 0.001 --name yolov11n_circuit_v2
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure MPS op fallback is enabled cleanly on Apple Silicon
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib.util
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from ultralytics import YOLO


def _load_vision_schema():
    schema_path = REPO_ROOT / "backend" / "vision_model" / "schema.py"
    spec = importlib.util.spec_from_file_location("vision_model_schema", schema_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["vision_model_schema"] = mod
    spec.loader.exec_module(mod)
    return mod


_SCHEMA = _load_vision_schema()
CLASS_NAMES = _SCHEMA.CLASS_NAMES
KPT_DIMS = _SCHEMA.KPT_DIMS
NUM_CLASSES = _SCHEMA.NUM_CLASSES
NUM_KEYPOINTS = _SCHEMA.NUM_KEYPOINTS

DEFAULT_DATA_YAML = REPO_ROOT / "training" / "scratch" / "synth_scenes" / "data.yaml"
DEFAULT_BASE_WEIGHTS = REPO_ROOT / "training" / "yolo11n-pose.pt"
DEFAULT_PROJECT_DIR = REPO_ROOT / "training" / "runs" / "symbol_pose"
DEFAULT_ONNX_OUT = (
    REPO_ROOT / "backend" / "vision_model" / "weights" / "yolov11n_pose_circuit.onnx"
)


def select_device(requested: str) -> str:
    if requested != "auto":
        return requested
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

    Why this over full-graph FP16 conversion:
      - Passes strict `onnx.checker.check_model` (avoids Resize float32-scales errors).
      - Keeps anchor grids, strides, biases, DFL projections, and model I/O in exact FP32.
      - Shrinks `yolo11n-pose` ONNX from ~11.3 MB down to ~5.7-6.0 MB.
      - ONNX Runtime constant-folds the Cast nodes at session init, so CPUExecutionProvider
        runs at full ~14-15 ms FP32 NEON speed with virtually zero accuracy loss (<0.0005 mAP).
    """
    model = onnx.load(str(fp32_onnx_path))

    # Collect initializer names directly consumed as weight inputs of Conv/Gemm/MatMul
    weight_consumers: Set[str] = set()
    for node in model.graph.node:
        if node.op_type in ("Conv", "Gemm", "MatMul"):
            # For Conv/Gemm, input[1] is the weight tensor; for MatMul check both inputs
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

    # Sanitize ONNX metadata so no local filesystem paths (e.g. /Users/.../data.yaml) leak into exported weights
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

    # Split diff by head slice: [0:4]=boxes, [4:4+nc]=cls_probs, [4+nc:]=keypoints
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


def export_model(
    best_pt: Path,
    onnx_out: Path,
    imgsz: int = 640,
    precision: str = "fp16_weights",
    sample_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export trained PyTorch checkpoint to simplified ONNX (+ optional FP16 weight packing)."""
    print(f"\n[Export] Loading checkpoint: {best_pt}")
    model = YOLO(str(best_pt))

    fp32_exported_str = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=17,
        simplify=True,
        dynamic=False,
        device="cpu",
    )
    fp32_exported = Path(fp32_exported_str)
    onnx_out.parent.mkdir(parents=True, exist_ok=True)

    compress_info: Dict[str, Any]
    if precision == "fp16_weights":
        compress_info = compress_onnx_weights_fp16(fp32_exported, onnx_out)
    elif precision == "fp32":
        shutil.copy2(fp32_exported, onnx_out)
        sz = onnx_out.stat().st_size / (1024 * 1024)
        compress_info = {"fp32_mb": round(sz, 3), "exported_mb": round(sz, 3)}
    else:
        raise ValueError(f"Unsupported precision mode: {precision}")

    verify_info = verify_onnx_export(
        fp32_exported, onnx_out, imgsz=imgsz, sample_image=sample_image
    )
    report = {
        "best_pt": str(best_pt),
        "onnx_out": str(onnx_out),
        "precision": precision,
        "compression": compress_info,
        "verification": verify_info,
    }
    print("[Export] Summary:")
    print(json.dumps(report, indent=2))
    return report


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train YOLOv11n-pose circuit detector on Apple MPS and export ONNX."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_YAML,
        help="Path to YOLO pose dataset data.yaml",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_BASE_WEIGHTS,
        help="Initial weights (.pt) — default yolo11n-pose.pt or previous best.pt for fine-tuning",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=DEFAULT_PROJECT_DIR,
        help="Ultralytics training output directory",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="yolov11n_circuit_v1",
        help="Run name under --project",
    )
    parser.add_argument(
        "--onnx-out",
        type=Path,
        default=DEFAULT_ONNX_OUT,
        help="Destination path for exported ONNX weights",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--nbs", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--lr0", type=float, default=0.002)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--optimizer", type=str, default="AdamW")
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=6)
    parser.add_argument("--cls-gain", type=float, default=0.8)
    parser.add_argument("--pose-gain", type=float, default=12.0)
    parser.add_argument("--warmup-epochs", type=float, default=2.0)
    parser.add_argument("--hsv-h", type=float, default=0.0)
    parser.add_argument("--hsv-s", type=float, default=0.10)
    parser.add_argument("--hsv-v", type=float, default=0.25)
    parser.add_argument(
        "--cache",
        type=str,
        default="ram",
        help="Dataset caching mode ('ram', 'disk', or 'false')",
    )
    parser.add_argument(
        "--amp",
        action="store_true",
        help="Enable mixed-precision AMP (disabled by default on MPS for numeric stability)",
    )
    parser.add_argument(
        "--precision",
        choices=("fp16_weights", "fp32"),
        default="fp16_weights",
        help="ONNX export weight packing precision (default: fp16_weights ~5.8 MB)",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Skip training and only export --weights to --onnx-out",
    )
    parser.add_argument(
        "--skip-val",
        action="store_true",
        help="Skip standalone post-training validation run",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    print(f"[Train] Device: {device} | PyTorch: {torch.__version__} | MPS: {torch.backends.mps.is_available()}")

    sample_tile = (
        REPO_ROOT
        / "tests"
        / "tile_benchmark"
        / "tiles_sx550_hires"
        / "tile_01_mic_preamp.png"
    )
    sample_img = sample_tile if sample_tile.is_file() else None

    if args.export_only:
        if not args.weights.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.weights}")
        export_model(
            args.weights,
            args.onnx_out,
            imgsz=args.imgsz,
            precision=args.precision,
            sample_image=sample_img,
        )
        return

    if not args.data.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {args.data}. Wait for @ml-data to generate training/dataset/."
        )

    weights_ref = str(args.weights) if args.weights.is_file() else "yolo11n-pose.pt"
    model = YOLO(weights_ref)

    cache_val: Any = False if args.cache.lower() in ("false", "none", "0", "") else args.cache

    train_kwargs: Dict[str, Any] = dict(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=args.nbs,
        cache=cache_val,
        device=device,
        workers=args.workers,
        project=str(args.project.resolve()),
        name=args.name,
        exist_ok=True,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        lrf=args.lrf,
        cos_lr=True,
        warmup_epochs=args.warmup_epochs,
        weight_decay=0.0005,
        # Schematic-safe augmentations:
        # NEVER flip horizontally/vertically (preserves opamp, diode, zener, polcap+, B/C/E!)
        fliplr=0.0,
        flipud=0.0,
        degrees=3.0,
        translate=0.10,
        scale=0.35,
        shear=0.5,
        perspective=0.0,
        mosaic=args.mosaic,
        close_mosaic=min(args.close_mosaic, max(1, args.epochs // 4)),
        mixup=0.0,
        copy_paste=0.0,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        erasing=0.0,
        # Balanced loss gains for crisp boxes, fine-grained symbol classes, and pin keypoints
        box=7.5,
        cls=args.cls_gain,
        pose=args.pose_gain,
        kobj=1.5,
        amp=args.amp,
        seed=args.seed,
        deterministic=False,
        plots=True,
        save=True,
        verbose=True,
    )

    print("[Train] Starting YOLOv11n-pose training with config:")
    print(json.dumps({k: v for k, v in train_kwargs.items() if k != "data"}, indent=2))
    t0 = time.perf_counter()
    results = model.train(**train_kwargs)
    train_mins = (time.perf_counter() - t0) / 60.0
    print(f"\n[Train] Completed in {train_mins:.2f} min.")

    save_dir = Path(getattr(model.trainer, "save_dir", args.project / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = save_dir / "weights" / "last.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"No trained checkpoint found under {save_dir / 'weights'}")

    val_metrics: Dict[str, Any] = {}
    if not args.skip_val:
        print(f"\n[Val] Evaluating {best_pt} on validation split...")
        best_model = YOLO(str(best_pt))
        val_res = best_model.val(
            data=str(args.data.resolve()),
            imgsz=args.imgsz,
            batch=max(1, min(args.batch, 16)),
            device=device,
            workers=args.workers,
            plots=False,
            verbose=True,
        )
        val_metrics = extract_metrics(val_res)
        print("[Val] Metrics:")
        print(json.dumps(val_metrics, indent=2))

    export_report = export_model(
        best_pt,
        args.onnx_out,
        imgsz=args.imgsz,
        precision=args.precision,
        sample_image=sample_img,
    )

    # Save structured summary JSON alongside the run
    summary_path = save_dir / "train_export_summary.json"
    summary_payload = {
        "run_name": args.name,
        "train_minutes": round(train_mins, 2),
        "val_metrics": val_metrics,
        "export": export_report,
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    print(f"\n[Done] Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
