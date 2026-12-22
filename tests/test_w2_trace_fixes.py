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
from backend.vector_decomp import graph_tracer, layers, tiled_layered
from backend.vector_decomp.graph_tracer import (
    _CroppedMask,
    _build_comp_owner_image,
    _build_component_body_masks,
    trace_pin_connectivity,
)
from backend.vector_decomp.schema import DetectedElement, VectorGraph
from backend.vector_decomp.wire_repair import _bridge_hits_mask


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

    bg = layers.extract_background_layer(gray, binary)
    assert len(bg.dotted_tracks) >= 1
    assert np.count_nonzero(bg.dotted_mask) > 0

    calls = {"count": 0}
    real_detect = graph_tracer.detect_dotted_dashed_outlines

    def spy_detect(*args, **kwargs):
        calls["count"] += 1
        return real_detect(*args, **kwargs)

    monkeypatch.setattr(graph_tracer, "detect_dotted_dashed_outlines", spy_detect)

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
        prune_unanchored_segments=False,
    )
    assert calls["count"] == 0, f"Expected 0 redundant dotted detections in Layer 4, got {calls['count']}"
    assert res.dotted_counts == bg.counts_by_kind
    # Dashed track at y=80 must not leak into traced H segments
    for seg in res.traced_segments:
        if seg.orient == "H":
            assert abs(0.5 * (seg.y1 + seg.y2) - 80.0) > 6.0

    # Fallback: direct caller without dotted_tracks still runs detection cleanly
    res_fallback = trace_pin_connectivity(
        binary,
        VectorGraph(width=480, height=320, avg_stroke_width=2.0),
        [],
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
    bg = layers.extract_background_layer(gray, binary)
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

    # Verify union, slicing, pixel lookup, np.count_nonzero, np.any, owner image, and _bridge_hits_mask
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
        # Check wire_repair._bridge_hits_mask compatibility
        if el.comp_type != "ext_port":
            assert _bridge_hits_mask(m, "H", el.cy, bx - 10, bx + bw + 10) is True
            assert _bridge_hits_mask(m, "H", h - 2, 0, 40) is False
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

    # tiled_layered._pin_points exception must be logged instead of silently swallowed
    caplog.clear()
    bad_comp = SimpleNamespace(id="bad_c1")
    with caplog.at_level(logging.WARNING, logger="backend.vector_decomp.tiled_layered"):
        pts = tiled_layered._pin_points([bad_comp])  # type: ignore[list-item]
    assert pts == []
    assert any("_pin_points" in r.getMessage() and r.exc_info for r in caplog.records)


# ---------------------------------------------------------------------------
# 5. Guard seam wire stitching against cross-net shorts & IC obstacles
# ---------------------------------------------------------------------------


def _nets_from_wires(
    wires: List[Tuple[int, int, int, int]],
    comps: List[ComponentModel] | None = None,
) -> dict:
    sch = SchematicModel(
        components=list(comps or []),
        wires=[WireModel(id=f"w{i}", x1=a, y1=b, x2=c, y2=d) for i, (a, b, c, d) in enumerate(wires)],
        junctions=[],
        labels=[],
    )
    return extract_topology(sch).point_to_net


def test_join_unmatched_cut_ends_never_shorts_foreign_wire_between_cut_ends():
    """A foreign wire crossing/blocking between two cut ends must NOT be shorted onto them."""
    # Cut end P=(96, 96) from tile 0, cut end Q=(144, 96) from tile 1 (distance 48 <= NEAR_TOL=64).
    # Foreign wire F from tile 0 runs vertically down and terminates at (128, 96) right between P & Q:
    # blindly bridging (96, 96)->(144, 96) would form a T-junction at (128, 96) and short Net F!
    wires: List[Tuple[int, int, int, int]] = [
        (32, 96, 96, 96),     # tile 0 cut wire ending at P=(96, 96)
        (144, 96, 208, 96),   # tile 1 cut wire starting at Q=(144, 96)
        (128, 16, 128, 96),   # tile 0 foreign wire ending at (128, 96)
    ]
    wire_tile = [0, 1, 0]
    unmatched = [("x", 96, 96, 0, 1, None)]

    added = tiled_layered._join_unmatched_cut_ends(unmatched, wires, wire_tile, [])
    assert added == 0, "Expected blocked direct bridge across foreign wire endpoint to be skipped"

    pt_net = _nets_from_wires(wires)
    assert pt_net[(32, 96)] != pt_net[(128, 16)], "Foreign wire was shorted to cut end P!"
    assert pt_net[(208, 96)] != pt_net[(128, 16)], "Foreign wire was shorted to cut end Q!"


def test_join_unmatched_cut_ends_falls_back_to_clean_elbow_around_foreign_wire():
    """When H->V elbow lands on a foreign wire, _join_unmatched_cut_ends must try V->H instead
    and connect the two cut ends cleanly without shorting the foreign wire."""
    # P=(96, 96) from tile 0, Q=(128, 128) from tile 1 (hypot=45.3 <= 64).
    # Foreign wire F runs vertically at x=128 from y=16..112 (passing straight through H->V elbow (128, 96)!).
    # Clean V->H elbow (96, 96)->(96, 128)->(128, 128) avoids F completely.
    wires: List[Tuple[int, int, int, int]] = [
        (32, 96, 96, 96),      # tile 0 -> P=(96, 96)
        (128, 128, 192, 128),  # tile 1 -> Q=(128, 128)
        (128, 16, 128, 112),   # tile 0 foreign wire blocking H->V elbow (128, 96)
    ]
    wire_tile = [0, 1, 0]
    unmatched = [("x", 96, 96, 0, 1, None)]

    added = tiled_layered._join_unmatched_cut_ends(unmatched, wires, wire_tile, [])
    assert added == 1

    pt_net = _nets_from_wires(wires)
    assert pt_net[(32, 96)] == pt_net[(192, 128)], "Cut ends P and Q should be connected via clean V->H elbow"
    assert pt_net[(32, 96)] != pt_net[(128, 16)], "Foreign wire MUST NOT be shorted!"
    # Confirm V->H segments were used, not H->V
    assert (96, 96, 96, 128) in wires and (96, 128, 128, 128) in wires


def test_join_unmatched_cut_ends_skips_when_both_elbows_blocked():
    """When both H->V and V->H elbows conflict with foreign wires, skip the bridge completely."""
    wires: List[Tuple[int, int, int, int]] = [
        (32, 96, 96, 96),      # tile 0 -> P=(96, 96)
        (128, 128, 192, 128),  # tile 1 -> Q=(128, 128)
        (128, 16, 128, 112),   # tile 0 foreign wire blocking H->V elbow (128, 96)
        (32, 128, 112, 128),   # tile 0 foreign wire blocking V->H elbow (96, 128)
    ]
    wire_tile = [0, 1, 0, 0]
    unmatched = [("x", 96, 96, 0, 1, None)]

    added = tiled_layered._join_unmatched_cut_ends(unmatched, wires, wire_tile, [])
    assert added == 0

    pt_net = _nets_from_wires(wires)
    assert pt_net[(32, 96)] != pt_net[(128, 16)]
    assert pt_net[(32, 96)] != pt_net[(32, 128)]


def test_heal_dangling_tips_guards_foreign_wires_and_ic_boxes():
    """_heal_dangling_tips must avoid foreign wires and IC interiors by trying both elbows
    and skipping bridges that would short a foreign net or enter an IC interior."""
    # Place an IC whose body spans x=[112, 176], y=[80, 144] with an external pin on top-left corner (112, 96).
    ic = ComponentModel(
        id="u1",
        refdes="IC1",
        type="ic",
        x=112,
        y=80,
        rotation="R0",
        custom_bbox=[0, 0, 64, 64],
        custom_pins=[
            {"name": "1", "dx": 0, "dy": 16, "side": "L"},   # world (112, 96)
            {"name": "2", "dx": 32, "dy": 0, "side": "T"},   # world (144, 80)
        ],
    )
    # Dangling tip P=(128, 64) near seam x=128 wants to heal to pin 2 at Q=(144, 80) (Manhattan dist=32).
    # Block H->V elbow (144, 64) with a foreign L-wire turning at (144, 64) (anchored, not dangling)
    # so only V->H (128, 64)->(128, 80)->(144, 80) is clean.
    # V->H runs along the top IC edge y=80 (NOT strict interior), so it heals cleanly with zero short!
    wires: List[Tuple[int, int, int, int]] = [
        (96, 64, 128, 64),   # dangling tip P=(128, 64)
        (144, 16, 144, 64),  # foreign L-wire corner at H->V elbow (144, 64)
        (144, 64, 224, 64),
    ]
    healed = tiled_layered._heal_dangling_tips(
        wires, [ic], junctions=[], labels=[], bounds_x=[128], bounds_y=[], band=32.0
    )
    assert healed == 1
    pt_net = _nets_from_wires(wires, [ic])
    assert pt_net[(96, 64)] == pt_net[(144, 80)], "Tip should connect to IC pin 2 via clean V->H elbow"
    assert pt_net[(96, 64)] != pt_net[(144, 16)], "Foreign wire must NOT be shorted!"

    # Test strict IC interior blocking: cut end above IC P=(144, 64) trying to bridge straight
    # through IC interior [112, 176] x [80, 144] to wire end Q=(144, 128) (dist=64 <= NEAR_TOL)
    # must be rejected because the path passes through the strict IC interior!
    ic_blocker = ComponentModel(
        id="u2",
        refdes="IC2",
        type="ic",
        x=112,
        y=80,
        rotation="R0",
        custom_bbox=[0, 0, 64, 64],
        custom_pins=[{"name": "1", "dx": 0, "dy": 64, "side": "B"}],  # far away at (112, 144)
    )
    ic_block_wires: List[Tuple[int, int, int, int]] = [
        (144, 16, 144, 64),    # tile 0 cut end above IC at (144, 64)
        (144, 128, 144, 192),  # tile 1 wire end across IC at (144, 128)
    ]
    ic_added = tiled_layered._join_unmatched_cut_ends(
        [("y", 64, 144, 0, 1, None)], ic_block_wires, [0, 1], [ic_blocker]
    )
    assert ic_added == 0, "Bridge cutting straight through IC interior must be rejected!"

    # Now test tip P=(96, 112) trying to reach pin 1 at Q=(112, 96) while foreign L-wires block
    # BOTH H->V elbow (112, 112) AND V->H elbow (96, 96): must skip cleanly with 0 shorts!
    wires_blocked: List[Tuple[int, int, int, int]] = [
        (64, 112, 96, 112),    # dangling tip P=(96, 112)
        (112, 112, 112, 160),  # foreign wire blocking H->V elbow (112, 112)
        (112, 112, 176, 112),  # anchor corner at (112, 112)
        (64, 96, 96, 96),      # foreign wire blocking V->H elbow (96, 96)
        (96, 96, 96, 48),      # anchor corner at (96, 96)
    ]
    healed_blocked = tiled_layered._heal_dangling_tips(
        wires_blocked, [ic], junctions=[], labels=[], bounds_x=[96], bounds_y=[], band=32.0
    )
    assert healed_blocked == 0
    pt_net_b = _nets_from_wires(wires_blocked, [ic])
    assert pt_net_b[(64, 112)] != pt_net_b[(112, 160)]
    assert pt_net_b[(64, 112)] != pt_net_b[(64, 96)]
