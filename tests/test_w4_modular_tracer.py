"""Focused regression & architecture tests for Wave 4b modular graph_tracer split,
unified `_GridWireIndex`, shared `common/geometry.py` helpers, and `layers.py` /
`tiled_layered.py` deduplication.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from backend.common.geometry import (
    UnionFind,
    auto_grid_scale,
    encode_png_b64,
    point_to_segment_dist,
    subtract_open_intervals,
)
from backend.models import ComponentModel, JunctionModel, NetLabelModel, SchematicModel, WireModel
from backend.netlist import extract_point_to_net, extract_topology
from backend.vector_decomp import (
    graph_tracer,
    grid_placement,
    grid_router,
    ic_geometry,
    layers,
    magnetic_grouping,
    tiled_layered,
    wire_schema,
    wire_tracer,
)
from backend.vector_decomp.schema import DetectedElement, VectorGraph


# ---------------------------------------------------------------------------
# 1. Modular split & backwards-compatible re-export facade
# ---------------------------------------------------------------------------


def test_graph_tracer_is_slim_facade_and_reexports_all_submodules():
    repo_root = Path(__file__).resolve().parent.parent
    gt_lines = (repo_root / "backend/vector_decomp/graph_tracer.py").read_text().splitlines()
    assert 120 <= len(gt_lines) <= 260, f"graph_tracer.py should be a slim facade, got {len(gt_lines)} LOC"

    # Canonical home checks (identity equality, not duplicated copies)
    assert graph_tracer.TraceSegment is wire_schema.TraceSegment
    assert graph_tracer.GraphTraceResult is wire_schema.GraphTraceResult
    assert graph_tracer._CroppedMask is wire_schema._CroppedMask
    assert graph_tracer._build_component_body_masks is wire_schema._build_component_body_masks
    assert graph_tracer.WireCostField is wire_schema.WireCostField
    assert graph_tracer._trace_pin_connectivity is wire_tracer.trace_pin_connectivity
    assert graph_tracer._project_trace_to_schematic_grid is grid_router.project_trace_to_schematic_grid
    assert graph_tracer.build_grid_aligned_ic_geometry is ic_geometry.build_grid_aligned_ic_geometry
    assert graph_tracer._get_ic_world_boxes is ic_geometry._get_ic_world_boxes
    assert graph_tracer._GridWireIndex is grid_placement._GridWireIndex
    assert graph_tracer._ElbowStraightener is grid_placement._ElbowStraightener
    assert graph_tracer.enforce_strictly_connected_wires is grid_placement.enforce_strictly_connected_wires
    assert graph_tracer._attach_extra_ind_spine_taps is magnetic_grouping._attach_extra_ind_spine_taps
    assert graph_tracer.attach_extra_ind_spine_taps is magnetic_grouping.attach_extra_ind_spine_taps
    assert layers._encode_png_b64 is encode_png_b64
    assert tiled_layered._encode_png_b64 is encode_png_b64


def test_graph_tracer_monkeypatch_hooks_survive_split(monkeypatch):
    """Explicit `detect_dotted_fn` injection and monkeypatching `_bind_transistor_pins`
    must continue to intercept calls through graph_tracer entrypoints, while the
    retired 1D heuristic `detect_dotted_dashed_outlines` is no longer exposed on it."""
    from backend.vector_decomp.wire_repair import empty_dotted_dashed_result

    assert not hasattr(graph_tracer, "detect_dotted_dashed_outlines")

    # 1. Explicit detect_dotted_fn hook
    called_dd = {"n": 0}

    def spy_dd(binary, *args, **kwargs):
        called_dd["n"] += 1
        return empty_dotted_dashed_result(binary.shape)

    blank = np.zeros((120, 160), dtype=np.uint8)
    graph_tracer.trace_pin_connectivity(
        blank, VectorGraph(width=160, height=120, avg_stroke_width=2.0), [], detect_dotted_fn=spy_dd
    )
    assert called_dd["n"] == 1

    # 2. _bind_transistor_pins
    called_tx = {"n": 0}
    real_bind = graph_tracer._bind_transistor_pins

    def spy_bind(*args, **kwargs):
        called_tx["n"] += 1
        return real_bind(*args, **kwargs)

    monkeypatch.setattr(graph_tracer, "_bind_transistor_pins", spy_bind)
    el = DetectedElement(id="q1", comp_type="npn", bbox=(40, 40, 40, 40), cx=60.0, cy=60.0)
    comp = ComponentModel(id="q1", type="npn", refdes="Q1", x=160, y=160, rotation="R0")
    trace = graph_tracer.GraphTraceResult(
        comp_elements=[el],
        comp_touches={0: [graph_tracer.PinTouch(x=40.0, y=60.0, net_name="NB", port_name="B", from_keypoint=True)]},
    )
    graph_tracer.project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=[el],
        components=[comp],
        net_flags=[],
        ocr_tokens=[],
        px_to_sch=lambda x, y: (int(round(x / 16.0) * 16), int(round(y / 16.0) * 16)),
    )
    assert called_tx["n"] == 1


# ---------------------------------------------------------------------------
# 2. Unified _GridWireIndex & _ElbowStraightener endpoint-conflict fix
# ---------------------------------------------------------------------------


def test_grid_wire_index_incremental_unindex_pins_and_allow_end():
    idx = grid_placement._GridWireIndex(track_accepted=False)
    idx.index_existing(160, 160, 320, 160, "NET_A")
    assert idx.conflicts(200, 160, 280, 160, "NET_B")
    # Perpendicular wire whose endpoint lands on NET_A conflicts unless exempt via allow_end
    assert idx.conflicts(240, 160, 240, 240, "NET_B")
    assert not idx.conflicts(240, 160, 240, 240, "NET_B", allow_end=(240, 160))
    # Collinear wire continuing from endpoint is allowed iff touching ONLY at allow_end
    assert idx.conflicts(320, 160, 400, 160, "NET_B")
    assert not idx.conflicts(320, 160, 400, 160, "NET_B", allow_end=(320, 160))
    # Positive collinear overlap still conflicts even with allow_end
    assert idx.conflicts(304, 160, 400, 160, "NET_B", allow_end=(320, 160))

    # Incremental unindex removes both segment and endpoint entries in O(1)
    idx.unindex(160, 160, 320, 160, "NET_A")
    assert not idx.conflicts(200, 160, 280, 160, "NET_B")
    assert not idx.conflicts(160, 80, 160, 240, "NET_B")

    # Incremental pin add / remove
    idx.add_pin((240, 160), "NET_A")
    assert idx.conflicts(160, 160, 320, 160, "NET_B")
    idx.remove_pin((240, 160), "NET_A")
    assert not idx.conflicts(160, 160, 320, 160, "NET_B")


def test_elbow_straightener_uses_grid_wire_index_and_blocks_foreign_perp_endpoint():
    """`_ElbowStraightener` now delegates to `_GridWireIndex` and catches the previously
    missed conflict where a straightened horizontal segment passes through the endpoint
    of a foreign vertical wire."""
    wires = [
        # NET_A wire
        (160, 160, 320, 160, "NET_A"),
        # Foreign NET_B vertical wire whose top endpoint sits at (240, 176)
        (240, 176, 240, 256, "NET_B"),
    ]
    st = grid_placement._ElbowStraightener(
        accepted_wires=wires,
        components=[],
        labels=[],
        ic_world_boxes=[],
        two_pin_bodies=[],
        pin_coord_to_tnet={},
    )
    assert isinstance(st.wire_idx, grid_placement._GridWireIndex)
    assert not hasattr(st, "_build_foreign_index")
    # Passing horizontally through NET_B's vertical endpoint (240, 176) MUST conflict!
    assert st.seg_conflicts_strict((160, 176), (320, 176), "NET_A")
    # Passing strictly through the interior of NET_B (an insulated '+' crossing at y=208) is allowed!
    assert not st.seg_conflicts_strict((160, 208), (320, 208), "NET_A")
    # Removing NET_B edge incrementally clears the conflict without a full rebuild
    st.remove_edge(st.net_adjs["NET_B"], (240, 176), (240, 256), "NET_B")
    assert not st.seg_conflicts_strict((160, 176), (320, 176), "NET_A")


# ---------------------------------------------------------------------------
# 3. Lightweight extract_point_to_net parity with full extract_topology
# ---------------------------------------------------------------------------


def test_extract_point_to_net_matches_extract_topology():
    """`extract_point_to_net` and `graph_tracer._fast_indexed_point_to_net` agree bit-for-bit
    with full `extract_topology().point_to_net`."""
    import backend.netlist as nl

    r1 = ComponentModel(id="c1", type="res", refdes="R1", x=80, y=160, rotation="R0")
    r2 = ComponentModel(id="c2", type="res", refdes="R2", x=240, y=160, rotation="R0")
    r3 = ComponentModel(id="c3", type="res", refdes="R3", x=160, y=240, rotation="R0")
    wire_models = [
        WireModel(id="w1", x1=96, y1=176, x2=256, y2=176),
        WireModel(id="w2", x1=176, y1=176, x2=176, y2=256),
    ]
    juncs = [JunctionModel(x=176, y=176)]
    sch = SchematicModel(components=[r1, r2, r3], wires=wire_models, junctions=juncs, labels=[])
    topo = nl.extract_topology(sch)
    assert extract_point_to_net(sch.components, sch.wires, sch.junctions, sch.labels, include_nc_pins=True) == topo.point_to_net
    assert graph_tracer._fast_indexed_point_to_net(sch.components, sch.wires, sch.junctions, sch.labels) == topo.point_to_net


# ---------------------------------------------------------------------------
# 4. Shared common/geometry helpers, _clip_wire_excluding & layers.py cleanups
# ---------------------------------------------------------------------------


def test_shared_geometry_helpers_unionfind_dist_intervals_scale_png():
    # UnionFind deterministic prefer_min
    uf = UnionFind[int](prefer_min=True)
    uf.union(5, 2)
    uf.union(9, 5)
    assert uf.find(9) == 2 and uf.find(5) == 2 and uf.find(2) == 2

    # point_to_segment_dist
    assert point_to_segment_dist(5.0, 3.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(3.0)
    assert point_to_segment_dist(-3.0, 4.0, 0.0, 0.0, 10.0, 0.0) == pytest.approx(5.0)
    assert point_to_segment_dist(2.0, 2.0, 2.0, 2.0, 2.0, 2.0) == pytest.approx(0.0)

    # subtract_open_intervals
    assert subtract_open_intervals(0, 100, [(20, 40), (30, 50), (80, 120)]) == [(0, 20), (50, 80)]
    assert subtract_open_intervals(0, 100, [(0, 100)]) == []

    # auto_grid_scale parity with tiled_layered._auto_grid_scale
    els = [SimpleNamespace(comp_type="res", bbox=(0, 0, 50, 20)), SimpleNamespace(comp_type="npn", bbox=(0, 0, 60, 60))]
    expected = auto_grid_scale(els, 1000)
    assert tiled_layered._auto_grid_scale(SimpleNamespace(elements=els), 1000) == pytest.approx(expected)
    assert expected == pytest.approx(80.0 / 55.0)

    # encode_png_b64
    img = np.zeros((8, 8, 3), dtype=np.uint8)
    uri = encode_png_b64(img)
    assert uri.startswith("data:image/png;base64,") and len(uri) > 40


def test_strip_red_annotation_ink_uses_generic_non_neutral_mask():
    """`_strip_red_annotation_ink` strips single-hue chromatic annotations while keeping
    crossing black wires healed, and leaves B&W + multi-colour images untouched."""
    h, w = 640, 640
    # 1. Single-hue red annotation bar + crossing black wire -> red stripped, black wire kept!
    bgr_red = np.full((h, w, 3), 255, dtype=np.uint8)
    cv2.rectangle(bgr_red, (50, 50), (220, 120), (40, 40, 220), -1)  # >0.4% red annotation patch
    cv2.line(bgr_red, (100, 200), (500, 200), (15, 15, 15), 3)     # black wire
    cv2.line(bgr_red, (300, 194), (300, 206), (40, 40, 220), 3)    # red annotation touching wire
    no_txt = np.where(cv2.cvtColor(bgr_red, cv2.COLOR_BGR2GRAY) < 200, 255, 0).astype(np.uint8)
    bg_red = SimpleNamespace(orig_bgr=bgr_red, stroke_width=2.5)
    cleaned = layers._strip_red_annotation_ink(no_txt, bg_red)
    assert cleaned[80, 100] == 0, "Red annotation ink should be stripped"
    assert cleaned[200, 200] > 0, "Black wire ink must survive"

    # 2. Multi-colour schematic (red + green + blue ink >= 0.4% each) -> returned unchanged!
    bgr_multi = bgr_red.copy()
    cv2.rectangle(bgr_multi, (300, 300), (460, 380), (40, 220, 40), -1)  # green patch
    no_txt_m = np.where(cv2.cvtColor(bgr_multi, cv2.COLOR_BGR2GRAY) < 200, 255, 0).astype(np.uint8)
    bg_multi = SimpleNamespace(orig_bgr=bgr_multi, stroke_width=2.5)
    untouched = layers._strip_red_annotation_ink(no_txt_m, bg_multi)
    assert untouched is no_txt_m
