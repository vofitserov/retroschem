"""
RetroSchem Unified Training, Labeling, Catalog & Evaluation Pipeline.

Single organized package unifying:
  - `config`         — canonical paths, brands, schematic registry, dataset metadata & exclusions
  - `gemini_client`  — shared Vertex AI / API-key Gemini client & structured-JSON caller
  - `prompts`        — versioned prompt registry for labeling, OCR, transistors & layout QA
  - `catalog`        — unified Real vs. Synthetic training data catalog indexer (`training/catalog.json`)
  - `datasets`       — unified dataset builders for YOLOv11n-Pose, YOLOv11n-Text, ElectronicsOCR & WireField
  - `trainers`       — unified trainers, FP16 ONNX exporters & benchmark-gated weight promoters
  - `golden_eval`    — frozen zero-leakage Golden Eval benchmark & routing quality auditor
  - `model_registry` — versioned ONNX weight snapshotting, gated promotion & atomic rollback
  - `gemini_layout_evaluator` — side-by-side Gemini schematic layout renderer & structured QA evaluator
"""

from __future__ import annotations

from .config import (
    BRAND_ORDER,
    BRAND_REGISTRY,
    CATALOG_PATH,
    DATASET_ORDER,
    DATASET_REGISTRY,
    REPO_ROOT,
    SCHEMATICS_DIR,
    STAGING_DIR,
    TRAINING_ROOT,
    WEIGHTS_DIR,
    infer_brand_and_model,
    load_all_exclusions,
    resolve_data_path,
)
from .exclusions import load_exclusions

__all__ = [
    "BRAND_ORDER",
    "BRAND_REGISTRY",
    "CATALOG_PATH",
    "DATASET_ORDER",
    "DATASET_REGISTRY",
    "REPO_ROOT",
    "SCHEMATICS_DIR",
    "STAGING_DIR",
    "TRAINING_ROOT",
    "WEIGHTS_DIR",
    "infer_brand_and_model",
    "load_all_exclusions",
    "load_exclusions",
    "resolve_data_path",
]
