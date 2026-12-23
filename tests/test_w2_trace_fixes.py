"""Focused unit tests for Wave 2 tracing performance, memory, logging, and seam safety fixes."""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.models import ComponentModel, SchematicModel, WireModel
from backend.netlist import extract_topology
from backend.vector_decomp import graph_tracer, layers
from backend.vector_decomp.graph_tracer import (
    _CroppedMask,
    _build_comp_owner_image,
    _build_component_body_masks,
    trace_pin_connectivity,
)
from backend.vector_decomp.schema import DetectedElement, VectorGraph
from backend.vector_decomp.wire_schema import _line_hits_mask
from training.outline_teacher import detect_dotted_dashed_outlines


def _draw_dashed_h(img: np.ndarray, y: int, x0: int, x1: int, dash: int = 16, gap: int = 10) -> None:
    x = x0
    while x <= x1:
        cv2.line(img, (x, y), (min(x1, x + dash - 1), y), 0, 2)
        x += dash + gap


# ---------------------------------------------------------------------------
# 1. Eliminate double dotted/dashed detection per tile
# ---------------------------------------------------------------------------


def test_layer4_reuses_layer1_dotted_detection_without_rerunning(monkeypatch):
    """When Layer 1 dotted_mask/dotted_tracks are passed to trace_pin_connectivity,
    detect_dotted_dashed_outlines must NOT run a second time in Layer 4, while the
    dotted track stays excluded from traced wires."""
    gray = np.full((320, 480), 255, dtype=np.uint8)
    _draw_dashed_h(gray, 80, 40, 440)
    # Real solid horizontal wire + crossing vertical wire
    cv2.line(gray, (60, 180), (420, 180), 0, 2)
    cv2.line(gray, (240, 40), (240, 260), 0, 2)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    bg = layers.extract_background_layer(gray, binary, detect_fn=detect_dotted_dashed_outlines)
    assert len(bg.dotted_tracks) >= 1
    assert np.count_nonzero(bg.dotted_mask) > 0

    calls = {"count": 0}

    def spy_detect(*args, **kwargs):
        calls["count"] += 1
        return detect_dotted_dashed_outlines(*args, **kwargs)

    vg = VectorGraph(
        width=480,
        height=320,
        avg_stroke_width=bg.stroke_width,
        border_segments=list(bg.border_segments),
    )
    res = trace_pin_connectivity(
        bg.clean_binary,
        vg,
        [],
        dotted_mask=bg.dotted_mask,
        dotted_tracks=bg.dotted_tracks,
        dotted_counts=bg.counts_by_kind,
        detect_dotted_fn=spy_detect,
        prune_unanchored_segments=False,
    )
    assert calls["count"] == 0, f"Expected 0 redundant dotted detections in Layer 4, got {calls['count']}"
    assert res.dotted_counts == bg.counts_by_kind
    # Dashed track at y=80 must not leak into traced H segments
    for seg in res.traced_segments:
        if seg.orient == "H":
            assert abs(0.5 * (seg.y1 + seg.y2) - 80.0) > 6.0

    # Fallback: direct caller without dotted_tracks runs injected detector cleanly
    res_fallback = trace_pin_connectivity(
        binary,
        VectorGraph(width=480, height=320, avg_stroke_width=2.0),
        [],
        detect_dotted_fn=spy_detect,
        prune_unanchored_segments=False,
    )
    assert calls["count"] == 1
    assert any(res_fallback.dotted_counts.values())
    for seg in res_fallback.traced_segments:
        if seg.orient == "H":
            assert abs(0.5 * (seg.y1 + seg.y2) - 80.0) > 6.0


# ---------------------------------------------------------------------------
# 2. Reduce redundant heal_wire_intersections_across_mask calls
# ---------------------------------------------------------------------------


def test_heal_wire_intersections_not_repeated_redundantly(monkeypatch):
    """Layer 1 heals once (reusing healed outline subset for symbol_clean_binary) and
    Layer 2 heals once on clean_binary==symbol_clean_binary (skipping duplicate passes)."""
    gray = np.full((320, 480), 255, dtype=np.uint8)
    # Long dashed block outline crossed by solid vertical wire
    _draw_dashed_h(gray, 100, 30, 450)
    cv2.line(gray, (240, 30), (240, 290), 0, 2)
    # Solid horizontal wire with synthetic text erasure patch on top of it
    cv2.line(gray, (40, 220), (440, 220), 0, 2)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    heal_calls = {"count": 0}
    real_heal = layers.heal_wire_intersections_across_mask

    def spy_heal(*args, **kwargs):
        heal_calls["count"] += 1
        return real_heal(*args, **kwargs)

    monkeypatch.setattr(layers, "heal_wire_intersections_across_mask", spy_heal)

    # Layer 1: must call heal_wire_intersections_across_mask exactly once
    bg = layers.extract_background_layer(gray, binary, detect_fn=detect_dotted_dashed_outlines)
    assert heal_calls["count"] == 1, f"Expected 1 heal call in Layer 1, got {heal_calls['count']}"
    # Vertical crossing wire must remain continuous through y=100 in both canvases
    assert np.any(bg.clean_binary[98:103, 238:243] > 0)
    assert np.any(bg.symbol_clean_binary[98:103, 238:243] > 0)

    # Layer 2 with mocked OCR erasing a small patch over the horizontal wire at y=220
    def fake_extract_ocr_tokens(orig_gray, orig_binary, **kwargs):
        no_txt = orig_binary.copy()
        no_txt[216:225, 195:205] = 0  # breaks horizontal wire at x=195..204
        erasure_out = kwargs.get("erasure_out")
        if isinstance(erasure_out, dict):
            erasure_out["erased_boxes"] = [(195, 216, 205, 225)]
            erasure_out["pass1_boxes"] = [(195, 216, 205, 225)]
        return [], no_txt

    monkeypatch.setattr(layers, "extract_ocr_tokens", fake_extract_ocr_tokens)
    # Disable pass2 for deterministic pass-1 count check
    monkeypatch.setattr(
        "backend.vector_decomp.ocr_recall_config.get_ocr_recall_config",
        lambda: SimpleNamespace(text_remover_enable_pass2_cleanup=False),
    )

    heal_calls["count"] = 0
    tl = layers.extract_text_layer(bg, enable_ocr=True)
    # When clean_binary == symbol_clean_binary, Layer 2 heals ONCE (instead of 3x!)
    assert np.array_equal(bg.clean_binary, bg.symbol_clean_binary)
    assert heal_calls["count"] == 1, f"Expected 1 heal call in Layer 2, got {heal_calls['count']}"
    # Horizontal wire at y=220 must be healed continuously across x=195..204 in BOTH canvases
    assert np.all(tl.no_text_binary[220, 194:206] > 0)
    assert np.all(tl.symbol_no_text_binary[220, 194:206] > 0)


# ---------------------------------------------------------------------------
# 3. Compact cropped el_masks RAM & pixel-exact correctness
# ---------------------------------------------------------------------------


def test_cropped_el_masks_memory_and_pixel_exact_behavior():
    """_build_component_body_masks must store compact _CroppedMask objects whose total RAM
    scales with component bbox area rather than N*H*W, while preserving pixel-exact masks."""
    h, w = 2000, 2000
    solid = np.zeros((h, w), dtype=np.uint8)
    vg = VectorGraph(width=w, height=h)

    elements: List[DetectedElement] = []
    # Mix of all painted body shapes across a large 2000x2000 sheet (40 components total)
    for i in range(4):
        ox = 120 + i * 440
        oy = 120 + i * 420
        elements.extend(
            [
                DetectedElement(
                    id=f"u_{i}",
                    comp_type="opamp",
                    bbox=(ox, oy, 70, 64),
                    cx=ox + 35.0,
                    cy=oy + 32.0,
                    rotation="R0",
                    annotations={
                        "ic_pins": [{"x": ox - 4, "y": oy + 16, "badge_radius": 6.0}],
                    },
                ),
                DetectedElement(
                    id=f"q_{i}",
                    comp_type="npn",
                    bbox=(ox + 120, oy, 48, 48),
                    cx=ox + 144.0,
                    cy=oy + 24.0,
                    rotation="R0",
                    vector_evidence={"circled": True},
                ),
                DetectedElement(
                    id=f"q_edge_{i}",
                    comp_type="pnp",
                    bbox=(0, oy + 80, 32, 44),
                    cx=16.0,
                    cy=oy + 102.0,
                    rotation="R0",
                ),
                DetectedElement(
                    id=f"c_{i}",
                    comp_type="cap",
                    bbox=(ox + 200, oy, 24, 42),
                    cx=ox + 212.0,
                    cy=oy + 21.0,
                    rotation="R90",
                ),
                DetectedElement(
                    id=f"r_{i}",
                    comp_type="res",
                    bbox=(ox + 260, oy, 60, 20),
                    cx=ox + 290.0,
                    cy=oy + 10.0,
                    rotation="R90",
                ),
                DetectedElement(
                    id=f"d_{i}",
                    comp_type="diode",
                    bbox=(ox + 340, oy, 36, 22),
                    cx=ox + 358.0,
                    cy=oy + 11.0,
                    rotation="R90",
                ),
                DetectedElement(
                    id=f"y_{i}",
                    comp_type="crystal",
                    bbox=(ox + 120, oy + 90, 44, 30),
                    cx=ox + 142.0,
                    cy=oy + 105.0,
                    rotation="R90",
                ),
                DetectedElement(
                    id=f"a_{i}",
                    comp_type="antenna",
                    bbox=(ox + 200, oy + 90, 26, 36),
                    cx=ox + 213.0,
                    cy=oy + 108.0,
                    rotation="R0",
                ),
                DetectedElement(
                    id=f"ic_{i}",
                    comp_type="ic",
                    bbox=(ox + 260, oy + 90, 96, 120),
                    cx=ox + 308.0,
                    cy=oy + 150.0,
                    rotation="R0",
                    annotations={
                        "ic_pins": [{"x": ox + 256, "y": oy + 110, "badge_radius": 7.0}],
                    },
                ),
                DetectedElement(
                    id=f"ep_{i}",
                    comp_type="ext_port",
                    bbox=(ox + 380, oy + 90, 14, 14),
                    cx=ox + 387.0,
                    cy=oy + 97.0,
                    rotation="R0",
                ),
            ]
        )

    comp_body_mask, el_masks, two_pin = _build_component_body_masks(
        h, w, elements, [], vg, solid, stroke_w=2.0
    )

    assert len(el_masks) == len(elements) == 40
    assert all(isinstance(m, _CroppedMask) for m in el_masks)
    assert all(m.shape == (h, w) for m in el_masks)

    dense_ram_bytes = len(el_masks) * h * w  # 160 MB if stored dense
    cropped_ram_bytes = sum(m.nbytes for m in el_masks)
    assert cropped_ram_bytes < dense_ram_bytes * 0.01, (
        f"Expected >100x RAM savings: cropped={cropped_ram_bytes} vs dense={dense_ram_bytes}"
    )

    # Verify union, slicing, pixel lookup, np.count_nonzero, np.any, owner image, and _line_hits_mask
    rebuilt_union = np.zeros((h, w), dtype=np.uint8)
    for idx, m in enumerate(el_masks):
        dense = m.to_dense()
        rebuilt_union = cv2.bitwise_or(rebuilt_union, dense)
        assert np.count_nonzero(m) == int(np.count_nonzero(dense))
        assert bool(np.any(m)) == bool(np.any(dense))
        el = elements[idx]
        bx, by, bw, bh = el.bbox
        rx0, ry0 = max(0, bx - 16), max(0, by - 16)
        rx1, ry1 = min(w, bx + bw + 16), min(h, by + bh + 16)
        assert np.array_equal(m[ry0:ry1, rx0:rx1], dense[ry0:ry1, rx0:rx1])
        cy_i, cx_i = min(h - 1, int(round(el.cy))), min(w - 1, int(round(el.cx)))
        assert int(m[cy_i, cx_i]) == int(dense[cy_i, cx_i])
        # Check wire_schema._line_hits_mask compatibility
        if el.comp_type != "ext_port":
            assert _line_hits_mask(m, bx - 10, el.cy, bx + bw + 10, el.cy) is True
            assert _line_hits_mask(m, 0, h - 2, 40, h - 2) is False
        else:
            assert np.count_nonzero(m) == 0
            assert m.nbytes == 0

    assert np.array_equal(comp_body_mask, rebuilt_union)

    owner_cropped = _build_comp_owner_image(h, w, el_masks)
    owner_dense = _build_comp_owner_image(h, w, [m.to_dense() for m in el_masks])
    assert np.array_equal(owner_cropped, owner_dense)


# ---------------------------------------------------------------------------
# 4. Log silent exception swallowing & remove unused params
# ---------------------------------------------------------------------------


def test_extract_components_layer_params_and_exception_logging(monkeypatch, caplog):
    """Unused min_wire_length/gap_bridge params are removed from extract_components_layer
    signature, unknown kwargs raise TypeError, and swallowed exceptions log warnings."""
    params = inspect.signature(layers.extract_components_layer).parameters
    assert "min_wire_length" not in params
    assert "gap_bridge" not in params

    gray = np.full((120, 160), 255, dtype=np.uint8)
    binary = np.zeros((120, 160), dtype=np.uint8)
    bg = layers.extract_background_layer(gray, binary)
    tl = layers.extract_text_layer(bg, enable_ocr=False)

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        layers.extract_components_layer(bg, tl, use_vision_model=False, bogus_flag=True)

    # Vision detector exception must be logged with exc_info instead of silently swallowed
    def exploding_detector():
        raise RuntimeError("boom detector")

    monkeypatch.setattr(layers, "_get_vision_detector", exploding_detector)
    with caplog.at_level(logging.WARNING, logger="backend.vector_decomp.layers"):
        comp_layer = layers.extract_components_layer(bg, tl, use_vision_model=True, enable_local_ocr=False)
    assert comp_layer.vision_res is None
    assert any("vision detector failed" in r.getMessage() and r.exc_info for r in caplog.records)
