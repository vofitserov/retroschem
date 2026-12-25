"""BJT polarity (npn / pnp) re-read with test-time augmentation.

The detector reads the emitter-arrow direction most reliably when a transistor spans roughly
48-64 px of its 640 px input; on whole tiles or sheets symbols are often larger or smaller. Each
detected BJT is therefore re-detected on crops (symbol + 1.5 symbol sizes of context) rescaled to
those symbol sizes, plain and mirrored (a mirror never changes polarity). Crops are packed into
shared 640 px canvases so a sheet costs a handful of forward passes. The class with the largest
summed confidence over all views, the original detection and the arrowhead pixel check
(`transistor_arrow`, one vote) included, wins.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from backend.recognition.core.types import Element, PolarityInfo

_BJT = ("npn", "pnp")
_CANVAS = 640
_SCALES = (48, 64)
_CONTEXT = 1.5
_PART_NUMBER_VOTE = 4.0  # a polarity-bearing part number (2SA/2SB vs 2SC/2SD) ~ four detector views


def part_number_overrides_polarity(
    polarity: Optional[PolarityInfo], old: str, hint: str
) -> bool:
    """Decide whether an OCR part-number polarity hint may override a BJT's pixel-read polarity.

    Stage: Stage 3 & Stage 7 (Verifiers / Semantic Labeling — BJT Polarity Guard).
    Inputs: Optional `polarity` (`PolarityInfo`) holding `polarity_votes` and `arrow_polarity`,
        current BJT type `old` (`'npn'`/`'pnp'`), and part-number `hint` (`'npn'`/`'pnp'`).
    Outputs: `True` if the part-number vote outweighs multi-view TTA votes (or if no votes
        exist and the arrowhead check does not confirm `old`), else `False`.
    """
    if polarity is None:
        return True
    votes = polarity.polarity_votes
    if votes:
        return float(votes.get(hint, 0.0)) + _PART_NUMBER_VOTE > float(votes.get(old, 0.0))
    return polarity.arrow_polarity != old


def _views(image: np.ndarray, el: Element, size: int) -> List[Tuple[np.ndarray, Tuple[float, float]]]:
    """Generate plain and horizontally mirrored context crops for one BJT at a target symbol scale.

    Stage: Stage 3 (Verifiers — Verifier Step `bjt_polarity_tta`).
    Inputs: BGR `image` (`work_px`), BJT `el` (`Element`), and target symbol span `size` in px.
    Outputs: List of `(crop_bgr, (cx_in_crop, cy_in_crop))` pairs (empty if crop is empty).
    """
    bx, by, bw, bh = (int(v) for v in el.bbox)
    span = float(max(bw, bh, 4))
    m = int(_CONTEXT * span)
    H, W = image.shape[:2]
    x0, y0, x1, y1 = max(0, bx - m), max(0, by - m), min(W, bx + bw + m), min(H, by + bh + m)
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    sc = size / span
    crop = cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
    cx, cy = (bx + bw / 2.0 - x0) * sc, (by + bh / 2.0 - y0) * sc
    return [(crop, (cx, cy)), (cv2.flip(crop, 1), (crop.shape[1] - cx, cy))]


def refine_bjt_polarity(image: np.ndarray, elements: Sequence[Element], detector: Any) -> None:
    """Re-read `npn`/`pnp` polarity for every BJT via multi-scale mirrored crop TTA.

    Stage: Stage 3 (Verifiers — Verifier Step `bjt_polarity_tta`).
    Inputs: Grayscale or BGR `image` (`work_px`), `elements` sequence, and an available
        ONNX `detector` exposing `.detect(canvas)`.
    Outputs: None (mutates BJT elements in place: records `el.polarity.polarity_votes`,
        updates `el.comp_type`, and records `el.labels.type_refined_from` when flipped).
    """
    bjts = [el for el in elements if el.comp_type in _BJT]
    if not bjts or detector is None or not getattr(detector, "is_available", False):
        return
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    votes: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for size in _SCALES:
        cell = int(size * (1 + 2 * _CONTEXT)) + 8
        per_row = max(1, _CANVAS // cell)
        items = [(i, v) for i, el in enumerate(bjts) for v in _views(image, el, size)]
        for start in range(0, len(items), per_row * per_row):
            canvas = np.full((_CANVAS, _CANVAS, 3), 255, np.uint8)
            placed = []
            for k, (i, (crop, (cx, cy))) in enumerate(items[start:start + per_row * per_row]):
                ox, oy = (k % per_row) * cell, (k // per_row) * cell
                h, w = min(cell - 8, crop.shape[0]), min(cell - 8, crop.shape[1])
                canvas[oy:oy + h, ox:ox + w] = crop[:h, :w]
                placed.append((i, ox + cx, oy + cy))
            res = detector.detect(canvas)
            if res is None:
                return
            for i, px, py in placed:
                best = None
                for d in res.detections:
                    if d.comp_type in _BJT:
                        dd = math.hypot(d.cx - px, d.cy - py)
                        if dd < 0.5 * size and (best is None or dd < best[0]):
                            best = (dd, d)
                if best is not None:
                    votes[i][best[1].comp_type] += float(best[1].confidence)
    for i, el in enumerate(bjts):
        v = votes.get(i)
        if not v:
            continue
        v[el.comp_type] += float(el.confidence)
        pol = el.ensure_polarity()
        arrow = pol.arrow_polarity
        if arrow in _BJT:
            v[arrow] += 1.0  # the emitter-arrowhead pixel check counts as one more view
        pol.polarity_votes = {k: round(x, 3) for k, x in v.items()}
        best_type = max(v, key=v.get)
        if best_type != el.comp_type:
            lbl = el.ensure_labels()
            if lbl.type_refined_from is None:
                lbl.type_refined_from = el.comp_type
            el.comp_type = best_type


__all__ = [
    "part_number_overrides_polarity",
    "refine_bjt_polarity",
]
