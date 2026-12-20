"""Shared mutable state threaded through the large-sheet extraction stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ...models import CVOptions
from ..schema import AnnotatedTextToken, DetectedElement


@dataclass
class LargeSheetContext:
    """Working images plus the detections/annotations accumulated by Steps A-C."""

    bgr_work: np.ndarray
    gray: np.ndarray
    orig_w: int
    orig_h: int
    opts: CVOptions
    max_workers: int
    vision_res: Any = None
    tile_plan: Any = None
    non_circuit_blocks: Any = field(default_factory=list)
    elements: List[DetectedElement] = field(default_factory=list)
    yolo_junctions: List[Tuple[float, float, float]] = field(default_factory=list)
    yolo_crossings: List[Tuple[float, float, float]] = field(default_factory=list)
    plus_marks: List[Dict[str, Any]] = field(default_factory=list)
    plus_junctions_suppressed: int = 0
    ocr_tokens: List[AnnotatedTextToken] = field(default_factory=list)
    net_flags: List[Dict[str, Any]] = field(default_factory=list)


def plus_mark_junction_suppressor() -> Optional[Callable[..., Any]]:
    """`cap_polarity_detector.suppress_plus_mark_junctions`, or None if unavailable."""
    try:
        from ..cap_polarity_detector import suppress_plus_mark_junctions
    except ImportError:
        return None
    return suppress_plus_mark_junctions


def renumber_elements(ctx: LargeSheetContext) -> None:
    """Assign stable sequential ids and re-sync '+' marks to the surviving element ids."""
    for i, el in enumerate(ctx.elements, start=1):
        el.id = f"vis_{i}"
    synced_plus_marks: List[Dict[str, Any]] = []
    for el in ctx.elements:
        pm = (el.annotations or {}).get("plus_mark")
        if isinstance(pm, dict) and "x" in pm and "y" in pm:
            pm["element_id"] = el.id
            synced_plus_marks.append(pm)
    ctx.plus_marks = synced_plus_marks
