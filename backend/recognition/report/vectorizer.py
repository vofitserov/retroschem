"""Diagnostic preview renderer for `VectorGraph`.

Recognition is NN-first (`backend.recognition.stages` + `backend.recognition.stages.fusion` +
`backend.recognition.wires.tracer`); the legacy symbol-shape and orthogonal-wire
vectorizers were removed after measurement showed skipping them improves connection &
pin-net F1 while cutting per-tile runtime. This module retains:
  - `render_vector_preview`: dark-slate BGR OpenCV preview of a `VectorGraph`.
"""

from __future__ import annotations

import cv2
import numpy as np

from backend.recognition.core.vector_graph import VectorGraph


def render_vector_preview(vg: VectorGraph) -> np.ndarray:
    """Render a dark-slate BGR OpenCV diagnostic preview of a `VectorGraph`.

    Stage: Stage 8 (Reporting & Diagnostic Previews — Vector Preview Renderer).
    Inputs: `vg` (`VectorGraph` containing wire segments, rectangles, and junctions in `work_px`).
    Outputs: uint8 BGR image `(H, W, 3)` drawing wire segments, rects, and junctions over dark slate.
    """
    w = max(1, int(vg.width))
    h = max(1, int(vg.height))
    canvas = np.full((h, w, 3), (26, 19, 13), dtype=np.uint8)

    c_wire = (248, 189, 56)
    c_rect = (250, 139, 167)
    c_junc = (94, 197, 34)

    for s in vg.wire_segments:
        t = max(1, min(3, int(round(s.width * 0.75))))
        cv2.line(canvas, (int(round(s.x1)), int(round(s.y1))), (int(round(s.x2)), int(round(s.y2))), c_wire, t, cv2.LINE_AA)
    for r in vg.rects:
        cv2.rectangle(canvas, (r.x, r.y), (r.x + r.w, r.y + r.h), c_rect, 1, cv2.LINE_AA)
    for j in vg.junctions:
        pt = (int(round(j.x)), int(round(j.y)))
        cv2.circle(canvas, pt, 4, (15, 25, 15), -1, cv2.LINE_AA)
        cv2.circle(canvas, pt, 3, c_junc, -1, cv2.LINE_AA)

    return canvas
