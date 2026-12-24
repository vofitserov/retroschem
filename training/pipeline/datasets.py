"""
Unified dataset-building and tile-labeling dispatchers for all four RetroSchem models:
  - `pose`       — 26-class YOLOv11n-Pose (`training/datagen/build_symbol_pose.py`)
  - `text`       — 5-class YOLOv11n-Text (`training/datagen/build_text_boxes.py`)
  - `ocr`        — 47-token ElectronicsCRNN (`training/datagen/build_ocr_crops.py`)
  - `wire_field` — 6-ch Wire/Junction/Crossing/Outline Field (`training/datagen/build_wire_masks.py`)

Also wraps tile extraction (`training/datagen/extract_tiles.py`) and Gemini ground-truth
labeling/QA (`training/datagen/labeling/`) behind one consistent Python + CLI interface.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .config import REPO_ROOT, TRAINING_ROOT

DATASET_BUILDERS: Dict[str, Dict[str, str]] = {
    "pose": {
        "script": "training/datagen/build_symbol_pose.py",
        "output_dir": "training/scratch/symbol_pose",
        "description": "26-class YOLOv11n-Pose leak-free dataset from tiles_1000_gt + specialist synthetics.",
    },
    "text": {
        "script": "training/datagen/build_text_boxes.py",
        "output_dir": "training/scratch/text_boxes",
        "description": "5-class YOLOv11n-Text leak-free dataset (tiles_1000_gt + gemini_ocr + synthetic text).",
    },
    "ocr": {
        "script": "training/datagen/build_ocr_crops.py",
        "output_dir": "training/scratch/ocr_crops",
        "description": "47-token (46 chars + blank) ElectronicsCRNN packed crop dataset (tiles_1000_gt + gemini_ocr + vintage synth).",
    },
    "wire_field": {
        "script": "training/datagen/build_wire_masks.py",
        "output_dir": "training/scratch/wire_masks",
        "description": "Zero-leakage 6-ch wire/junction/crossing/outline dataset (hard-wire synth + GT-constrained real distillation).",
    },
}

LABELING_TARGETS: Dict[str, Dict[str, str]] = {
    "tiles": {
        "script": "training/datagen/labeling/label_tiles.py",
        "description": "2-pass Gemini + adjudication + zoom ground-truth labeling for schematic tiles.",
    },
    "transistors": {
        "script": "training/datagen/labeling/build_transistor_gt.py",
        "description": "Transistor orientation & pin-exit-side GT + native-res zoom verification.",
    },
    "checkset": {
        "script": "training/datagen/labeling/build_check_set.py",
        "description": "3-way adjudicated component + connectivity GT for held-out check_set_v1.",
    },
    "qa": {
        "script": "training/datagen/labeling/qa_tiles.py",
        "description": "Audit tiles_1000_gt label quality, pin counts, and zero-leakage invariants.",
    },
    "relabel_coils": {
        "script": "training/datagen/labeling/relabel_coils.py",
        "description": "Targeted Gemini per-winding coil & transformer relabeling across real datasets.",
    },
    "verify_coils": {
        "script": "training/datagen/labeling/verify_coil_orientation.py",
        "description": "Automated pixel bulge-side orientation verifier/fixer for real coil windings.",
    },
}

TILE_EXTRACTOR_SCRIPT = "training/datagen/extract_tiles.py"


def resolve_python(prefer_train_venv: bool = False) -> str:
    """Return the appropriate venv Python interpreter (`.venv` for data/eval, `.venv-train` for MPS)."""
    candidates: List[Path] = []
    if prefer_train_venv:
        candidates.append(REPO_ROOT / ".venv-train" / "bin" / "python")
    candidates.append(REPO_ROOT / ".venv" / "bin" / "python")
    for p in candidates:
        if p.is_file():
            return str(p)
    return sys.executable


def _run_script(
    script_rel: str,
    extra_args: Sequence[str] = (),
    *,
    prefer_train_venv: bool = False,
    dry_run: bool = False,
) -> int:
    script_path = REPO_ROOT / script_rel
    if not script_path.is_file():
        raise FileNotFoundError(f"Pipeline script not found: {script_path}")
    cmd = [resolve_python(prefer_train_venv=prefer_train_venv), str(script_path), *extra_args]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    print(f"[pipeline] $ {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env)
    return int(proc.returncode)


def build_dataset(
    model: str,
    extra_args: Sequence[str] = (),
    *,
    dry_run: bool = False,
) -> int:
    """Build the leak-free training dataset for `pose`, `text`, `ocr`, `wire_field`, or `all`."""
    targets = ["pose", "text", "ocr", "wire_field"] if model == "all" else [model]
    for tgt in targets:
        if tgt not in DATASET_BUILDERS:
            raise ValueError(f"Unknown dataset model {tgt!r}; expected one of {sorted(DATASET_BUILDERS)} or 'all'")
        rc = _run_script(DATASET_BUILDERS[tgt]["script"], extra_args=extra_args, dry_run=dry_run)
        if rc != 0:
            return rc
    return 0


def extract_tiles(extra_args: Sequence[str] = (), *, dry_run: bool = False) -> int:
    """Generate overlapping IC-safe real schematic tiles from `schematics/`."""
    return _run_script(TILE_EXTRACTOR_SCRIPT, extra_args=extra_args, dry_run=dry_run)


def run_labeling(
    target: str,
    extra_args: Sequence[str] = (),
    *,
    dry_run: bool = False,
) -> int:
    """Run Gemini ground-truth labeling, relabeling, or QA (`tiles`, `transistors`, `checkset`, `qa`, `relabel_coils`, `verify_coils`)."""
    if target not in LABELING_TARGETS:
        raise ValueError(f"Unknown labeling target {target!r}; expected one of {sorted(LABELING_TARGETS)}")
    return _run_script(LABELING_TARGETS[target]["script"], extra_args=extra_args, dry_run=dry_run)
