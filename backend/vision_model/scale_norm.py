"""Detector-input scale normalization (NN only).

The component detector letterboxes its input to the network size (640), so what it
"sees" is the symbol span *relative to the image/tile size*, not the working-image
pixel size. Instead of resizing the whole working image (which also moves OCR,
text removal and wire tracing away from the resolution their pixel thresholds were
tuned at), `detect_scale_normalized` resizes ONLY the detector input so the median
2-pin symbol span hits a target, runs the normal detector entry point on the
resized copy (which picks single-pass / symbol-calibrated tiling as usual), and maps
every box / keypoint / point back to working-image coordinates.

The probe is the ordinary first detection pass, so a tile whose symbols already sit
near the target costs nothing extra and is bit-identical to the plain call.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import cv2
import numpy as np

from ..common.scale import param as _sp
from .schema import VisionDetection, VisionKeypoint, VisionResult

_PROBE_CLASSES = frozenset({"res", "cap", "polcap", "diode"})


def probe_symbol_span(res: Optional[VisionResult]) -> Optional[float]:
    """Compute the median 2-pin symbol bbox span from a detector probe result.

    Stage: Stage 1/3 (Scale Normalization — Symbol Span Probe).
    Inputs: ``res`` optional ``VisionResult`` whose detection bboxes are in ``work_px``
        or detector-input px; uses strict ``res/cap/polcap/diode`` (conf >= 0.30, span >= 8)
        with relaxed non-IC/transformer/opamp/ext_port fallback (min 3 detections).
    Outputs: Median ``max(w, h)`` span in pixels as ``float``, or ``None`` if too few symbols.
    """
    if res is None:
        return None
    dets = list(getattr(res, "detections", None) or [])
    strict = [
        float(max(d.bbox[2], d.bbox[3]))
        for d in dets
        if d.comp_type in _PROBE_CLASSES and d.confidence >= 0.30 and max(d.bbox[2], d.bbox[3]) >= 8
    ]
    if len(strict) >= 3:
        return float(np.median(strict))
    relaxed = [
        float(max(d.bbox[2], d.bbox[3]))
        for d in dets
        if d.comp_type not in ("ic", "transformer", "opamp", "ext_port") and max(d.bbox[2], d.bbox[3]) >= 8
    ]
    return float(np.median(relaxed)) if len(relaxed) >= 3 else None


def nn_norm_factor(span: Optional[float]) -> Tuple[float, bool]:
    """Compute the clamped detector-input rescale factor and deadband decision for a span.

    Stage: Stage 1/3 (Scale Normalization — Scale Factor Calculation).
    Inputs: ``span`` probed median symbol span in detector-input px (or ``None``);
        reads ``nn_norm_target_px``, ``nn_norm_min_factor``, ``nn_norm_max_factor``,
        and ``nn_norm_deadband`` scale params.
    Outputs: ``(factor, applied)`` tuple; ``applied`` is ``True`` iff ``|factor - 1.0|``
        exceeds ``nn_norm_deadband``.
    """
    if span is None or span <= 0:
        return 1.0, False
    f = float(_sp("nn_norm_target_px")) / float(span)
    f = float(min(float(_sp("nn_norm_max_factor")), max(float(_sp("nn_norm_min_factor")), f)))
    return f, abs(f - 1.0) > float(_sp("nn_norm_deadband"))


def _scale_box(b: Tuple[int, int, int, int], inv: float, w: int, h: int) -> Tuple[int, int, int, int]:
    """Back-project an ``(x, y, bw, bh)`` bounding box by ``inv`` and clamp to ``(w, h)``.

    Stage: Stage 1/3 (Scale Normalization — Coordinate Back-Projection).
    Inputs: ``b`` ``(x, y, bw, bh)`` box in resized detector-input px, ``inv`` scale ratio
        back to ``work_px``, and target image dimensions ``(w, h)``.
    Outputs: Clamped ``(x0, y0, bw_out, bh_out)`` bbox in ``work_px`` with width/height >= 1.
    """
    x, y, bw, bh = b
    x0 = int(round(x * inv))
    y0 = int(round(y * inv))
    x1 = int(round((x + bw) * inv))
    y1 = int(round((y + bh) * inv))
    x0, y0 = max(0, min(w - 1, x0)), max(0, min(h - 1, y0))
    x1, y1 = max(x0 + 1, min(w, x1)), max(y0 + 1, min(h, y1))
    return (x0, y0, x1 - x0, y1 - y0)


def _scale_det(d: VisionDetection, inv: float, w: int, h: int) -> VisionDetection:
    """Back-project one ``VisionDetection`` (bbox, center, keypoints) into ``work_px``.

    Stage: Stage 1/3 (Scale Normalization — Coordinate Back-Projection).
    Inputs: ``d`` ``VisionDetection`` in resized detector-input px, ``inv`` coordinate
        multiplier, and target ``work_px`` bounds ``(w, h)``.
    Outputs: New ``VisionDetection`` with bbox, ``cx``/``cy``, and keypoints scaled to ``work_px``.
    """
    return replace(
        d,
        bbox=_scale_box(d.bbox, inv, w, h),
        cx=float(d.cx) * inv,
        cy=float(d.cy) * inv,
        keypoints=[VisionKeypoint(name=k.name, x=float(k.x) * inv, y=float(k.y) * inv, conf=k.conf) for k in d.keypoints],
    )


def rescale_result(res: VisionResult, inv: float, w: int, h: int) -> VisionResult:
    """Map an entire ``VisionResult`` from resized detector-input coords back to ``(w, h)``.

    Stage: Stage 1/3 (Scale Normalization — Coordinate Back-Projection).
    Inputs: ``res`` ``VisionResult`` produced on an image scaled by ``1 / inv``, ``inv``
        ratio ``work_w / resized_w``, and target ``work_px`` dimensions ``(w, h)``.
    Outputs: New ``VisionResult`` with detections, ``ic_pins``, ``junctions``,
        ``crossings``, ``cap_plus_marks``, and image size mapped into ``work_px``.
    """
    pts = lambda items: [replace(p, x=float(p.x) * inv, y=float(p.y) * inv, bbox=_scale_box(p.bbox, inv, w, h)) for p in items]  # noqa: E731
    return replace(
        res,
        detections=[_scale_det(d, inv, w, h) for d in res.detections],
        ic_pins=[_scale_det(d, inv, w, h) for d in res.ic_pins],
        junctions=pts(res.junctions),
        crossings=pts(res.crossings),
        cap_plus_marks=pts(res.cap_plus_marks),
        image_width=w,
        image_height=h,
    )


def nn_norm_enabled() -> bool:
    """Check whether NN-only detector input scale normalization is enabled.

    Stage: Stage 1/3 (Scale Normalization — Feature Flag).
    Inputs: None (reads ``backend.common.scale.param("nn_norm_enabled")``).
    Outputs: ``True`` if adaptive detector-input rescaling is enabled, else ``False``.
    """
    return bool(_sp("nn_norm_enabled"))


# Detector-input scale relative to the working image, set by the caller that resized the
# working image (cv_pipeline symbol normalization with symbol_norm_nn_native: 1/factor, so
# the detector keeps seeing the native-resolution image while pixel stages see the resized one).
_BASE_RESCALE: contextvars.ContextVar[float] = contextvars.ContextVar("nn_base_rescale", default=1.0)


@contextmanager
def detector_input_rescale(g: float) -> Iterator[None]:
    """Context manager setting the base detector-input rescale factor relative to ``work_px``.

    Stage: Stage 1/3 (Scale Normalization — Base Scale Context).
    Inputs: ``g`` scale factor applied to ``work_px`` before running the neural detector
        (e.g., ``1 / symbol_norm_factor`` to keep the NN at native ``orig_px``).
    Outputs: Context-manager iterator; sets and resets ``_BASE_RESCALE`` ``ContextVar``.
    """
    tok = _BASE_RESCALE.set(float(g))
    try:
        yield
    finally:
        _BASE_RESCALE.reset(tok)


def _run_at(image: np.ndarray, run: Callable[[np.ndarray], Optional[VisionResult]], g: float) -> Optional[VisionResult]:
    """Run ``run`` on ``image`` scaled by ``g`` and back-project the result to ``work_px``.

    Stage: Stage 1/3 (Scale Normalization — Resized Inference Runner).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``work_px``, detector callable ``run``,
        and scale factor ``g`` (no-op fast path when ``|g - 1.0| <= 0.02``).
    Outputs: ``VisionResult`` in ``image`` (``work_px``) coordinates, or ``None``.
    """
    if abs(g - 1.0) <= 0.02:
        return run(image)
    h, w = image.shape[:2]
    nw, nh = max(1, int(round(w * g))), max(1, int(round(h * g)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC if g > 1.0 else cv2.INTER_AREA)
    res = run(resized)
    return None if res is None else rescale_result(res, float(w) / float(nw), w, h)


def detect_scale_normalized(
    image: np.ndarray,
    run: Callable[[np.ndarray], Optional[VisionResult]],
    *,
    info: Optional[Dict[str, Any]] = None,
) -> Optional[VisionResult]:
    """Run detector inference at base scale and optionally re-run at symbol-normalized scale.

    Stage: Stage 1/3 (Scale Normalization — Adaptive Detector Entry Point).
    Inputs: ``image`` ``(H, W[, C])`` ndarray in ``work_px``, detector callable ``run``,
        and optional mutable ``info`` dict populated with ``probe_span_px``, ``factor``,
        and ``applied``.
    Outputs: ``VisionResult`` always expressed in ``image`` (``work_px``) coordinates
        (or ``None`` if unavailable); updates ``info`` in place when provided.
    """
    g = float(_BASE_RESCALE.get())
    res = _run_at(image, run, g)
    if not nn_norm_enabled() or res is None:
        return res
    span = probe_symbol_span(res)
    span_in = None if span is None else span * g  # span in the image the detector saw
    f, applied = nn_norm_factor(span_in)
    if info is not None:
        info.update({"probe_span_px": None if span_in is None else round(span_in, 2), "factor": round(f, 4), "applied": applied})
    if not applied:
        return res
    res2 = _run_at(image, run, g * f)
    return res if res2 is None else res2
