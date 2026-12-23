"""
Unified model training, ONNX candidate export, evaluation benchmarking, and
atomic registry promotion for RetroSchem's four neural models:
  - `pose`       — 26-class YOLOv11n-Pose (`train_yolo_v8_tiles1000.py`)
  - `text`       — 5-class YOLOv11n-Text (`train_yolo_text.py`)
  - `ocr`        — 47-char ElectronicsCRNN (`train_electronics_ocr.py`)
  - `wire_field` — 5-channel MobileNetV3-Small FPN Wire Field (`train_wire_field.py`)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .config import REPO_ROOT, WEIGHTS_DIR
from .datasets import resolve_python

MODEL_TRAINERS: Dict[str, Dict[str, Any]] = {
    "pose": {
        "script": "training/train_yolo_v8_tiles1000.py",
        "registry_kind": "yolo_pose",
        "default_data_yaml": "training/self_improve_staging/dataset_v8/data.yaml",
        "default_candidate": "training/self_improve_staging/candidates/yolov11n_pose_v8_iter1.onnx",
        "production_weights": "backend/vision_model/weights/yolov11n_pose_circuit.onnx",
        "description": "26-class YOLOv11n-Pose symbol + keypoint + ic_pin + ext_port + crystal detector (~5.7 MB FP16 ONNX).",
    },
    "text": {
        "script": "training/train_yolo_text.py",
        "registry_kind": "yolo_text",
        "default_data_yaml": "training/dataset_text_v3/data.yaml",
        "default_candidate": "training/self_improve_staging/candidates/yolov11n_text_candidate.onnx",
        "production_weights": "backend/vision_model/weights/yolov11n_text_circuit.onnx",
        "description": "5-class YOLOv11n-Text native H/V/subscript/prose detector (~5.5 MB FP16 ONNX).",
    },
    "ocr": {
        "script": "training/train_electronics_ocr.py",
        "registry_kind": "electronics_ocr",
        "default_data_dir": "training/ocr_dataset_v5",
        "default_candidate": "training/self_improve_staging/candidates/electronics_ocr_candidate.onnx",
        "production_weights": "backend/vision_model/weights/electronics_ocr.onnx",
        "description": "47-token Vintage Electronics OCR CRNN (~3.5 MB dynamic-width ONNX).",
    },
    "wire_field": {
        "script": "training/train_wire_field.py",
        "registry_kind": "wire_field",
        "default_data_dir": "training/wire_field_dataset",
        "default_candidate": "training/self_improve_staging/candidates/wire_field_candidate.onnx",
        "production_weights": "backend/vision_model/weights/wire_field.onnx",
        "description": "5-ch MobileNetV3-Small FPN Wire/Junction/Crossing field (~3.7 MB FP16 ONNX).",
    },
}

EVAL_SUITES: Dict[str, Dict[str, Any]] = {
    "golden": {
        "cmd": ["-c", "import json; from training.pipeline.golden_eval import evaluate_pipeline_on_golden_set; r = evaluate_pipeline_on_golden_set(); a = r.get('aggregate', r); print(json.dumps({k: a.get(k) for k in ('composite_score','component_f1','rare_class_f1','value_accuracy','hard_negative_fps')}, indent=2))"],
        "description": "Frozen 15-tile Golden Eval composite benchmark (never trained on).",
    },
    "eval20": {
        "cmd": ["tools/eval_tiles1000.py", "--split", "eval", "--workers", "4"],
        "description": "20 held-out multi-brand tiles from tiles_1000_gt (components, nets, IC pins, ports, OCR).",
    },
    "val80": {
        "cmd": ["tools/eval_tiles1000.py", "--split", "val", "--workers", "4"],
        "description": "80 validation tiles from tiles_1000_gt.",
    },
    "ports": {
        "cmd": ["tools/port_bench.py"],
        "description": "External port detection recall/precision benchmark (50 GT ports across 3 brands).",
    },
    "transistors": {
        "cmd": ["tools/transistor_bench.py", "--full"],
        "description": "Full-sheet 84-GT transistor recall, polarity, orientation & 3-pin net benchmark.",
    },
    "coils": {
        "cmd": ["tools/coil_bench.py"],
        "description": "Frozen held-out real coil-winding benchmark (winding F1, 4-way orientation, 2/3/4-pin accuracy, pin error).",
    },
    "wires": {
        "cmd": ["tools/wire_audit.py", "--suite", "all"],
        "description": "Wire tracing & routing audit across eval20, hires, and shifted HA1137 crops (open-pin buckets A/B/C, NET0xx labels, shift consistency).",
    },
}


def _run_cmd(args: Sequence[str], *, prefer_train_venv: bool = False, dry_run: bool = False) -> int:
    py = resolve_python(prefer_train_venv=prefer_train_venv)
    cmd = [py, *args]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    print(f"[pipeline] $ {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    return int(subprocess.run(cmd, cwd=str(REPO_ROOT), env=env).returncode)


def train_model(
    model: str,
    extra_args: Sequence[str] = (),
    *,
    eval_only: bool = False,
    dry_run: bool = False,
) -> int:
    """Train (or `--eval-only` benchmark) `pose`, `text`, `ocr`, `wire_field`, or `all`."""
    targets = ["pose", "text", "ocr", "wire_field"] if model == "all" else [model]
    for tgt in targets:
        if tgt not in MODEL_TRAINERS:
            raise ValueError(f"Unknown model {tgt!r}; expected one of {sorted(MODEL_TRAINERS)} or 'all'")
        spec = MODEL_TRAINERS[tgt]
        args = [str(REPO_ROOT / spec["script"])]
        if eval_only and "--eval-only" not in extra_args:
            args.append("--eval-only")
        args.extend(extra_args)
        rc = _run_cmd(args, prefer_train_venv=(not eval_only), dry_run=dry_run)
        if rc != 0:
            return rc
    return 0


def run_eval(suite: str, extra_args: Sequence[str] = (), *, dry_run: bool = False) -> int:
    """Run one or all frozen evaluation suites (`golden`, `eval20`, `val80`, `ports`, `transistors`, `coils`, `wires`, `all`)."""
    targets = ["golden", "eval20", "ports", "transistors", "coils", "wires"] if suite == "all" else [suite]
    for tgt in targets:
        if tgt not in EVAL_SUITES:
            raise ValueError(f"Unknown eval suite {tgt!r}; expected one of {sorted(EVAL_SUITES)} or 'all'")
        cmd = list(EVAL_SUITES[tgt]["cmd"])
        if extra_args and tgt != "golden":
            cmd.extend(extra_args)
        rc = _run_cmd(cmd, prefer_train_venv=False, dry_run=dry_run)
        if rc != 0:
            return rc
    return 0


def get_active_models_status() -> Dict[str, Any]:
    """Read active promoted model versions & metrics from `backend/vision_model/weights/registry.json`."""
    reg_path = WEIGHTS_DIR / "registry.json"
    if not reg_path.is_file():
        return {"registry_present": False, "models": {}}
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    out: Dict[str, Any] = {"registry_present": True, "models": {}}
    models_map = reg.get("models") if isinstance(reg.get("models"), dict) else {}
    for kind, info in models_map.items():
        if not isinstance(info, dict):
            continue
        active_ver = info.get("active_version")
        versions = info.get("versions") or {}
        if isinstance(versions, dict):
            active_rec = versions.get(active_ver) if active_ver else None
            num_ver = len(versions)
        else:
            active_rec = next((v for v in versions if isinstance(v, dict) and v.get("version") == active_ver), None)
            num_ver = len(versions)
        out["models"][kind] = {
            "active_version": active_ver,
            "snapshot": active_rec.get("snapshot_relpath") if isinstance(active_rec, dict) else None,
            "sha256": (active_rec.get("sha256") or "")[:12] if isinstance(active_rec, dict) else None,
            "size_mb": round((active_rec.get("size_bytes") or 0) / (1024 * 1024), 2) if isinstance(active_rec, dict) else None,
            "created_at": active_rec.get("created_at") if isinstance(active_rec, dict) else None,
            "num_versions": num_ver,
        }
    return out
