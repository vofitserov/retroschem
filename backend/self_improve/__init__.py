"""
Zero-HITL Autonomous Self-Improvement Package for RetroSchem.

Public exports (mining, harvesting, selective Teacher distillation & consensus
gating) plus lazy accessors for `golden_eval` and `model_registry` so startup
remains lightweight and decoupled.
"""

from __future__ import annotations

from typing import Any

from .anomaly_miner import (
    analyze_extraction_anomalies,
    extract_hard_crop_images,
)
from .teacher_distiller import (
    TeacherDistiller,
    apply_consensus_gate,
    run_pixel_verifiers_on_tile,
)
from .upload_harvester import (
    DEFAULT_GOLDEN_MANIFEST,
    DEFAULT_STAGING_ROOT,
    harvest_archive_uploads,
    harvest_self_labeled_ocr_crops,
    load_golden_exclusions,
)

__all__ = [
    "DEFAULT_GOLDEN_MANIFEST",
    "DEFAULT_STAGING_ROOT",
    "TeacherDistiller",
    "analyze_extraction_anomalies",
    "apply_consensus_gate",
    "extract_hard_crop_images",
    "harvest_archive_uploads",
    "harvest_self_labeled_ocr_crops",
    "load_golden_exclusions",
    "run_pixel_verifiers_on_tile",
]

_LAZY_SUBMODULE_EXPORTS = {
    "evaluate_pipeline_on_golden_set": ".golden_eval",
    "evaluate_ocr_model_on_golden_crops": ".golden_eval",
    "DEFAULT_PROMOTION_GATES": ".model_registry",
    "evaluate_and_promote": ".model_registry",
    "rollback_model": ".model_registry",
}


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_SUBMODULE_EXPORTS.get(name)
    if mod_rel is not None:
        import importlib

        mod = importlib.import_module(mod_rel, __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
