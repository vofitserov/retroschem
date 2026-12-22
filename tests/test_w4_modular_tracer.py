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
    grid_layout,
    ic_geometry,
    layers,
    magnetic_grouping,
    pin_tracer,
    tiled_layered,
    wire_mask,
)
from backend.vector_decomp.schema import DetectedElement, VectorGraph


# ---------------------------------------------------------------------------
# 1. Modular split & backwards-compatible re-export facade
# ---------------------------------------------------------------------------


def test_graph_tracer_is_slim_facade_and_reexports_all_submodules():
    repo_root = Path(__file__).resolve().parent.parent
    gt_lines = (repo_root / "backend/vector_decomp/graph_tracer.py").read_text().splitlines()
    assert 250 <= len(gt_lines) <= 650, f"graph_tracer.py should be a slim orchestrator, got {len(gt_lines)} LOC"

    # Canonical home checks (identity equality, not duplicated copies)
    assert graph_tracer.TraceSegment is wire_mask.TraceSegment
    assert graph_tracer.GraphTraceResult is wire_mask.GraphTraceResult
    assert graph_tracer._CroppedMask is wire_mask._CroppedMask
    assert graph_tracer._build_component_body_masks is wire_mask._build_component_body_masks
    assert graph_tracer._PinProber is pin_tracer._PinProber
    assert graph_tracer._promote_boundary_edge_ports is pin_tracer._promote_boundary_edge_ports
    assert graph_tracer.build_grid_aligned_ic_geometry is ic_geometry.build_grid_aligned_ic_geometry
    assert graph_tracer._get_ic_world_boxes is ic_geometry._get_ic_world_boxes
    assert graph_tracer._GridWireIndex is grid_layout._GridWireIndex
    assert graph_tracer._ElbowStraightener is grid_layout._ElbowStraightener
    assert graph_tracer.enforce_strictly_connected_wires is grid_layout.enforce_strictly_connected_wires
    assert graph_tracer._attach_extra_ind_spine_taps is magnetic_grouping._attach_extra_ind_spine_taps
    assert graph_tracer.attach_extra_ind_spine_taps is magnetic_grouping.attach_extra_ind_spine_taps
    assert layers._encode_png_b64 is encode_png_b64
    assert tiled_layered._encode_png_b64 is encode_png_b64


def test_graph_tracer_monkeypatch_hooks_survive_split(monkeypatch):
    """Monkeypatching graph_tracer.detect_dotted_dashed_outlines and _bind_transistor_pins
    must continue to intercept calls through graph_tracer entrypoints."""
    # 1. detect_dotted_dashed_outlines
    called_dd = {"n": 0}
    real_dd = graph_tracer.detect_dotted_dashed_outlines

    def spy_dd(*args, **kwargs):
        called_dd["n"] += 1
        return real_dd(*args, **kwargs)

    monkeypatch.setattr(graph_tracer, "detect_dotted_dashed_outlines", spy_dd)
    blank = np.zeros((120, 160), dtype=np.uint8)
    graph_tracer.trace_pin_connectivity(blank, VectorGraph(width=160, height=120, avg_stroke_width=2.0), [])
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
    idx = grid_layout._GridWireIndex(track_accepted=False)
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
    st = grid_layout._ElbowStraightener(
        accepted_wires=wires,
        components=[],
        labels=[],
        ic_world_boxes=[],
        two_pin_bodies=[],
        pin_coord_to_tnet={},
    )
    assert isinstance(st.wire_idx, grid_layout._GridWireIndex)
    assert not hasattr(st, "_build_foreign_index")
    # Passing horizontally through NET_B's vertical endpoint (240, 176) MUST conflict!
    assert st.seg_conflicts_strict((160, 176), (320, 176), "NET_A")
    # Passing strictly through the interior of NET_B (an insulated '+' crossing at y=208) is allowed!
    assert not st.seg_conflicts_strict((160, 208), (320, 208), "NET_A")
    # Removing NET_B edge incrementally clears the conflict without a full rebuild
    st.remove_edge(st.net_adjs["NET_B"], (240, 176), (240, 256), "NET_B")
    assert not st.seg_conflicts_strict((160, 176), (320, 176), "NET_A")


def test_straighten_seam_jogs_uses_grid_wire_index_and_triangle_ic_boxes():
    """`_straighten_seam_jogs` uses `_GridWireIndex` + `_get_ic_world_boxes`:
    - blocks straightening a seam jog through a triangular op-amp interior or foreign endpoint;
    - allows straightening when clear (including outside the triangle's sloped corner)."""
    # Triangular right-pointing op-amp with world bbox [160..288, 160..288], apex at (288, 224)
    tri_opamp = ComponentModel(
        id="u1",
        type="opamp",
        refdes="U1",
        x=160,
        y=160,
        rotation="R0",
        custom_bbox=[0, 0, 128, 128],
        annotations={"ic_shape": "triangle", "apex_dir": "R"},
    )
    # Case 1: seam jog at x=128 (y=208->224); shifting y=208 -> y=224 across x=128..304 hits tri interior!
    lbl_blocked = NetLabelModel(id="l1", name="0", x=304, y=208)
    wires_blocked = [
        (64, 224, 128, 224),
        (128, 208, 128, 224),  # seam jog
        (128, 208, 304, 208),  # crosses into tri at y=224 if shifted!
    ]
    out_b, n_b = tiled_layered._straighten_seam_jogs(
        wires_blocked, [("x", 128, 208, 224)], [tri_opamp], [], [lbl_blocked]
    )
    assert n_b == 0
    assert len(out_b) == 3

    # Case 2: clear seam jog outside the triangle's sloped upper-right corner (y=176, x=240..304 is outside!)
    lbl_ok = NetLabelModel(id="l2", name="0", x=304, y=160)
    wires_ok = [
        (304, 176, 368, 176),  # other side on y=176
        (240, 160, 240, 176),  # seam jog at x=240
        (240, 160, 304, 160),  # shifts to (240,176)-(304,176)? wait make seam at x=304 -> far at x=256!
    ]
    # Put seam at x=320, left segment (256, 160)-(320, 160), jog (320,160)-(320,176), right seg (320,176)-(384,176).
    # At y=176, tri R-apex span is x_hi = 160 + (16/64)*128 = 192, so x=256..320 is completely outside!
    lbl_clear = NetLabelModel(id="l3", name="0", x=256, y=160)
    wires_clear = [
        (320, 176, 384, 176),
        (320, 160, 320, 176),
        (256, 160, 320, 160),
    ]
    out_c, n_c = tiled_layered._straighten_seam_jogs(
        wires_clear, [("x", 320, 160, 176)], [tri_opamp], [], [lbl_clear]
    )
    assert n_c == 1
    assert len(out_c) == 2
    assert (lbl_clear.x, lbl_clear.y) == (256, 176)


# ---------------------------------------------------------------------------
# 3. Eliminated redundant extract_topology calls in tiled_layered
# ---------------------------------------------------------------------------


def test_tiled_enforce_and_rebuild_junctions_skip_redundant_extract_topology(monkeypatch):
    """`_enforce_connected_with_nets` + `_rebuild_clean_junctions(..., precomputed_point_to_net=...)`
    reuses the lightweight point-to-net map with ZERO calls to full `extract_topology`."""
    import backend.netlist as nl

    full_calls = {"n": 0}
    real_et = nl.extract_topology

    def spy_et(*args, **kwargs):
        full_calls["n"] += 1
        return real_et(*args, **kwargs)

    monkeypatch.setattr(nl, "extract_topology", spy_et)

    r1 = ComponentModel(id="c1", type="res", refdes="R1", x=80, y=160, rotation="R0")
    r2 = ComponentModel(id="c2", type="res", refdes="R2", x=240, y=160, rotation="R0")
    r3 = ComponentModel(id="c3", type="res", refdes="R3", x=160, y=240, rotation="R0")
    # Pin 1 of res at R0 is (x+16, y+16): (96,176), (256,176), (176,256)
    wires = [
        (96, 176, 256, 176),   # top bus connecting R1.1 and R2.1
        (176, 176, 176, 256),  # T-branch down to R3.1 -> T-junction at (176, 176)
        (400, 400, 480, 400),  # floating dead wire -> should be pruned!
    ]
    kept_w5, kept_lbls, p2n = tiled_layered._enforce_connected_with_nets(wires, [r1, r2, r3], [], [])
    assert len(kept_w5) == 2
    wire_models = [
        WireModel(id=f"w{i}", x1=a, y1=b, x2=c, y2=d)
        for i, (a, b, c, d, _) in enumerate(kept_w5, start=1)
    ]
    juncs, _ = tiled_layered._rebuild_clean_junctions(
        wire_models,
        [r1, r2, r3],
        kept_lbls,
        precomputed_point_to_net=p2n,
        wire_nets=kept_w5,
    )
    assert full_calls["n"] == 0, "Expected 0 full extract_topology calls during enforce + junction rebuild"
    assert [(j.x, j.y) for j in juncs] == [(176, 176)]

    # Verify extract_point_to_net agrees bit-for-bit with extract_topology().point_to_net
    sch = SchematicModel(components=[r1, r2, r3], wires=wire_models, junctions=juncs, labels=kept_lbls)
    topo = real_et(sch)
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


def test_clip_wire_excluding_hv_holes_and_cuts():
    # Horizontal wire clipped by two overlapping IC exclusion rectangles + right tile boundary
    pieces_h = tiled_layered._clip_wire_excluding(
        (0, 100, 500, 100),
        (0, 0, 400, 300),
        False,
        True,
        [(100, 50, 200, 150), (160, 50, 260, 150)],
        800,
        300,
    )
    assert pieces_h == [
        ((0, 100, 100, 100), [("x", 100, 100, 1)]),
        ((260, 100, 400, 100), [("x", 260, 100, 0), ("x", 400, 100, 1)]),
    ]

    # Vertical wire clipped symmetrically by an exclusion rectangle covering the top end
    pieces_v = tiled_layered._clip_wire_excluding(
        (120, 0, 120, 400),
        (0, 0, 300, 400),
        True,
        True,
        [(50, 0, 200, 120), (50, 240, 200, 300)],
        300,
        400,
    )
    assert pieces_v == [
        ((120, 120, 120, 240), [("y", 120, 120, 0), ("y", 240, 120, 1)]),
        ((120, 300, 120, 400), [("y", 300, 120, 0)]),
    ]


@pytest.mark.parametrize("edge", ["top", "bottom", "left", "right"])
def test_trim_cap_junction_overhang_all_four_directions(edge: str):
    """Folded axis-parameterized `_trim_cap_junction_overhang` trims junction overhang on all 4 sides."""
    sym_bin = np.zeros((160, 160), dtype=np.uint8)
    bx, by, bw, bh = 50, 50, 40, 40
    if edge in ("top", "bottom"):
        # Horizontal plates inside cap + thin vertical wire lead at the overhanging edge
        if edge == "top":
            sym_bin[50:55, 69:71] = 255  # 2px pinch lead at top rows 50..54
            sym_bin[56:60, 52:88] = 255  # wide capacitor plate below pinch
            jv = SimpleNamespace(x=70.0, y=44.0)
            kps = [SimpleNamespace(x=70.0, y=50.5), SimpleNamespace(x=70.0, y=89.0)]
        else:
            sym_bin[85:90, 69:71] = 255  # 2px pinch lead at bottom rows 85..89
            sym_bin[80:84, 52:88] = 255  # wide plate above pinch
            jv = SimpleNamespace(x=70.0, y=96.0)
            kps = [SimpleNamespace(x=70.0, y=51.0), SimpleNamespace(x=70.0, y=89.5)]
    else:
        if edge == "left":
            sym_bin[69:71, 50:55] = 255  # 2px pinch lead at left cols 50..54
            sym_bin[52:88, 56:60] = 255  # tall vertical capacitor plate right of pinch
            jv = SimpleNamespace(x=44.0, y=70.0)
            kps = [SimpleNamespace(x=50.5, y=70.0), SimpleNamespace(x=89.0, y=70.0)]
        else:
            sym_bin[69:71, 85:90] = 255  # 2px pinch lead at right cols 85..89
            sym_bin[52:88, 80:84] = 255  # tall vertical plate left of pinch
            jv = SimpleNamespace(x=96.0, y=70.0)
            kps = [SimpleNamespace(x=51.0, y=70.0), SimpleNamespace(x=89.5, y=70.0)]

    det = SimpleNamespace(bbox=(bx, by, bw, bh), keypoints=kps)
    layers._trim_cap_junction_overhang(det, sym_bin, [jv])

    nbx, nby, nbw, nbh = det.bbox
    if edge == "top":
        assert nby > by and nbh < bh and kps[0].y == pytest.approx(nby + 2.0)
    elif edge == "bottom":
        assert nby == by and nbh < bh and kps[1].y == pytest.approx(nby + nbh - 2.0)
    elif edge == "left":
        assert nbx > bx and nbw < bw and kps[0].x == pytest.approx(nbx + 2.0)
    else:
        assert nbx == bx and nbw < bw and kps[1].x == pytest.approx(nbx + nbw - 2.0)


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
