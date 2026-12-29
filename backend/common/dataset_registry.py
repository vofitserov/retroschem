"""Canonical training dataset & brand metadata registry (pure Python stdlib).

Algorithm stage: Shared Common Infrastructure (training dataset and brand registry).

Single source of truth shared across `backend.training_browser` and training
catalog tooling with zero heavy ML/CV imports and zero filesystem I/O at import.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

DATASET_META: Dict[str, Dict[str, Any]] = {
    # --- Real-schematic datasets (origin="real") ---
    "tiles_1000_gt": {
        "name": "1,000-Tile Audited GT",
        "origin": "real",
        "task": "pose",
        "rel_dir": "sources/tile_labels",
        "editable": True,
        "description": (
            "1,000 overlapping IC-safe tiles across all 14 vintage Pioneer, Yamaha, and Toshiba "
            "schematics with 2-pass Gemini audits, zoom verification, 26-class YOLO-pose labels, "
            "OCR text tokens, and net connectivity (900 train / 80 val / 20 held-out eval)."
        ),
    },
    "multi_brand_tiles": {
        "name": "Multi-Brand Real Tiles",
        "origin": "real",
        "task": "pose",
        "rel_dir": "multi_brand_tiles",
        "editable": True,
        "description": (
            "Real vintage receiver schematic tiles across Pioneer SX-550, Yamaha CR-620, "
            "and Toshiba SA-725 with two-pass Gemini audits & distilled YOLO-pose labels."
        ),
    },
    "gemini_ocr_dataset": {
        "name": "Gemini OCR Ground Truth",
        "origin": "real",
        "task": "ocr",
        "rel_dir": "sources/ocr_labels",
        "editable": False,
        "description": (
            "Exhaustive two-pass Gemini OCR token boxes, horizontal/vertical orientations, "
            "subscripts, and transcriptions across Pioneer, Yamaha & Toshiba tiles (plus 2 Gemini IC tiles)."
        ),
    },
    "external_port_examples": {
        "name": "External Port Examples",
        "origin": "real",
        "task": "external_ports",
        "rel_dir": "benchmarks/external_ports",
        "editable": True,
        "description": (
            "Curated real-schematic board-edge & dash-dot module terminal post ground truth "
            "across Pioneer, Toshiba, and Yamaha."
        ),
    },
    "self_improve_staging": {
        "name": "Self-Improve Harvested Real",
        "origin": "real",
        "task": "pose",
        "rel_dir": "staging",
        "editable": True,
        "description": (
            "Teacher-verified real tiles and mined sheet-margin/connector hard negatives "
            "staged by the autonomous self-improvement loop."
        ),
    },
    "ingested_sheets": {
        "name": "Studio Ingested Sheets",
        "origin": "real",
        "task": "pose",
        "rel_dir": "sources/ingested",
        "editable": True,
        "description": (
            "Full vintage schematics uploaded in R&D Studio or sliced from Storefront "
            "uploads into overlapping ~1024px training tiles for inspection and labeling."
        ),
    },
    # --- Synthetically generated datasets (origin="synthetic") ---
    "gemini_ic_tiles": {
        "name": "Gemini Synthetic IC Tiles",
        "origin": "synthetic",
        "task": "pose",
        "rel_dir": "sources/synth_ic_tiles",
        "editable": True,
        "description": (
            "Gemini AI-generated DIP/SIP multi-pin IC schematic tiles with Gemini JSON object "
            "annotations and distilled YOLO-pose labels."
        ),
    },
    "synth_pose_circuits": {
        "name": "Synthetic 26-Class Circuits",
        "origin": "synthetic",
        "task": "pose",
        "rel_dir": "dataset_v7",
        "editable": False,
        "description": (
            "Programmatically synthesized 26-class schematic scenes and specialist tiles "
            "(crystals, 45° bridge diodes, external ports, variable passives, hard negatives)."
        ),
    },
    "synth_text_tiles": {
        "name": "Synthetic 5-Class Text Tiles",
        "origin": "synthetic",
        "task": "text_det",
        "rel_dir": "dataset_text",
        "editable": False,
        "description": (
            "Synthetically rendered vintage schematic text tiles with 5-class YOLO-Text "
            "boxes (text_H, text_V, text_sub_H, text_sub_V, text_prose)."
        ),
    },
}

DATASET_ORDER: Tuple[str, ...] = (
    "tiles_1000_gt",
    "multi_brand_tiles",
    "gemini_ocr_dataset",
    "external_port_examples",
    "self_improve_staging",
    "ingested_sheets",
    "gemini_ic_tiles",
    "synth_pose_circuits",
    "synth_text_tiles",
)

REAL_DATASETS: Tuple[str, ...] = tuple(
    ds for ds in DATASET_ORDER if DATASET_META[ds]["origin"] == "real"
)

SYNTHETIC_DATASETS: Tuple[str, ...] = tuple(
    ds for ds in DATASET_ORDER if DATASET_META[ds]["origin"] == "synthetic"
)

CANONICAL_BRAND_NAMES: Dict[str, str] = {
    "pioneer": "Pioneer",
    "yamaha": "Yamaha",
    "toshiba": "Toshiba",
    "gemini_ic": "Gemini Synthetic",
    "synthetic": "Procedural Synthetic",
}

BRAND_ORIGINS: Dict[str, str] = {
    "pioneer": "real",
    "yamaha": "real",
    "toshiba": "real",
    "gemini_ic": "synthetic",
    "synthetic": "synthetic",
}

BRAND_ORDER: Tuple[str, ...] = ("pioneer", "yamaha", "toshiba", "gemini_ic", "synthetic")

TEXT_CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "text_H",
    1: "text_V",
    2: "text_sub_H",
    3: "text_sub_V",
    4: "text_prose",
}


def clean_str(val: Any) -> Optional[str]:
    """Normalize an optional metadata value to a stripped string or `None`.

    Algorithm stage: Shared Common Infrastructure (training dataset and brand registry).
    Inputs: Arbitrary `val` (string, `None`, or stringifiable scalar).
    Outputs: Stripped non-empty string, or `None` for `None`, blank strings, or literal `"null"`.
    """
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() == "null":
        return None
    return s


def dedupe_preserve(
    items: Sequence[Optional[str]],
    *,
    limit: Optional[int] = None,
) -> List[str]:
    """Clean and deduplicate string values while preserving first-seen order.

    Algorithm stage: Shared Common Infrastructure (training dataset and brand registry).
    Inputs: `items` sequence of optional strings and optional `limit` max output length.
    Outputs: List of unique normalized non-empty strings in original encounter order.
    """
    seen: Set[str] = set()
    out: List[str] = []
    for raw in items:
        s = clean_str(raw)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if limit is not None and len(out) >= limit:
                break
    return out


__all__ = [
    "BRAND_ORDER",
    "BRAND_ORIGINS",
    "CANONICAL_BRAND_NAMES",
    "DATASET_META",
    "DATASET_ORDER",
    "REAL_DATASETS",
    "SYNTHETIC_DATASETS",
    "TEXT_CLASS_ID_TO_NAME",
    "clean_str",
    "dedupe_preserve",
]
