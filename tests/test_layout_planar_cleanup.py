"""Focused unit tests for Wave 7 layout bug fix, axis unification, astar split & dedup.

Covers:
  1. Benchmark-gated inline-transistor score minimization bug fix in
     `placement._align_transistors_to_tracks` (negative scores on long wires & min-score tie-break).
  2. Axis-unified `_GridWireIndex.conflicts` (H & V symmetry, `allow_end`, removal of dead
     `allowed_nets`), `from_wires`, `point_on_wire`, and `point_has_foreign`.
  3. Decomposed `planar.py` helpers (`_peel_unanchored_tips`, `_filter_anchored_components`,
     `_prune_orphan_labels`) and deterministic sorted maximal output.
  4. Extracted `grid_index.py` axis-unified `_RouterOccupancy` and `astar.py` frozen
     `_AStarConfig` / `_HistoryPenalties`.
  5. Single-pass pin outward-side/axis indexing in `placement._index_projected_pins` reused
     by `router` and `cleanup._ElbowStraightener`, plus shared `ext_port` flag matching,
     H/V snapped wire track dedup, and `pin_binding` side-pin matching.
"""

from __future__ import annotations

import inspect
import pytest

from backend.models import ComponentModel, NetLabelModel
from backend.recognition.core import Element, Pin
from backend.recognition.layout.astar import (
    _AStarConfig,
    _HistoryPenalties,
)
from backend.recognition.layout.cleanup import _ElbowStraightener
from backend.recognition.layout.grid_index import (
    _AXIS_H,
    _AXIS_V,
    _RouterOccupancy,
)
from backend.recognition.layout.labels import (
    _collect_ext_port_pin_locs,
    _match_flag_to_ext_port,
)
from backend.recognition.layout.pin_binding import (
    _assign_3pin_crystal_pins,
    _assign_axial_plus_side_pins,
)
from backend.recognition.layout.placement import (
    _WireTrackAligner,
    _align_transistors_to_tracks,
    _build_snapped_wire_tracks,
    _index_projected_pins,
)
from backend.recognition.layout.planar import (
    _GridWireIndex,
    _filter_anchored_components,
    _peel_unanchored_tips,
    _planarize_net_segments,
    _prune_orphan_labels,
    _reconstruct_maximal_wires,
    enforce_strictly_connected_wires,
)
from backend.recognition.layout.router import (
    _cleanup_and_coalesce_routed_wires,
    _collect_pin_outward_sides_and_soft_interiors,
)
from backend.recognition.wires.schema import GraphTraceResult, PinTouch, TraceSegment
from backend.vintage_library import (
    build_inline_transistor_custom_pins,
    get_world_pins,
    snap_to_grid,
)


# ---------------------------------------------------------------------------
# 1. Inline-transistor score minimization bug fix (`placement.py`)
# ---------------------------------------------------------------------------


def test_inline_transistor_alignment_minimizes_score_including_negative_long_wires():
    """`_align_transistors_to_tracks` (`is_inl` branch) must accept negative scores from long
    wires and pick the lowest-score track when two pins share an axis."""
    cpins, cbbox = build_inline_transistor_custom_pins("npn", inline_c=True, inline_e=False)
    # Place Q1 at (320, 320), R0 -> B=(320, 368, L), C=(416, 336, R), E=(384, 416, B)
    q1 = ComponentModel(
        id="q1",
        refdes="Q1",
        type="npn",
        x=320,
        y=320,
        rotation="R0",
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations={"bjt_inline_c": True, "bjt_inline_e": False},
    )
    el = Element(id="e1", comp_type="npn", bbox=(320, 320, 96, 96), cx=368.0, cy=368.0, rotation="R0")

    # Long horizontal wire on C at y=320 (16u above pin C at y=336, length=480u -> score = 0 + 0.35*16 - 10.0 = -4.4 < -1.0!)
    # Worse horizontal wire on B at y=384 (16u below pin B at y=368, d_img=20px, short len=32u -> score = +24.3)
    # Long vertical wire on E at x=400 (16u right of pin E at x=384, length=480u -> score = 0 + 0.35*16 - 10.0 = -4.4 < -1.0!)
    segs = [
        TraceSegment(id=1, orient="H", x1=416.0, y1=320.0, x2=896.0, y2=320.0, hw=2.0, net_name="NET_C"),
        TraceSegment(id=2, orient="H", x1=288.0, y1=384.0, x2=320.0, y2=384.0, hw=2.0, net_name="NET_B"),
        TraceSegment(id=3, orient="V", x1=400.0, y1=416.0, x2=400.0, y2=896.0, hw=2.0, net_name="NET_E"),
    ]
    trace = GraphTraceResult(
        traced_segments=segs,
        comp_elements=[el],
        comp_touches={
            0: [
                PinTouch(416.0, 320.0, "NET_C", "C", "R", 0, True),
                PinTouch(320.0, 364.0, "NET_B", "B", "L", 0, True),
                PinTouch(400.0, 416.0, "NET_E", "E", "B", 0, True),
            ]
        },
    )
    comp_pin_tnet = {"q1": {"C": "NET_C", "B": "NET_B", "E": "NET_E"}}
    seg_grid_map = {1: (416, 320, 896, 320), 2: (288, 384, 320, 384), 3: (400, 416, 400, 896)}
    al = _WireTrackAligner(trace, comp_pin_tnet, seg_grid_map)
    al.start_locking([])

    _align_transistors_to_tracks(al, [el], [q1])
    # Must shift dx=+16 (onto E's long wire x=400 despite negative score -4.4) and dy=-16 (onto C's
    # long wire y=320 with score -4.4, beating B's worse +24.3 score!)
    assert (q1.x, q1.y) == (336, 304)


# ---------------------------------------------------------------------------
# 2. Axis-unified `_GridWireIndex` (`planar.py`)
# ---------------------------------------------------------------------------


def test_grid_wire_index_axis_symmetric_conflicts_and_point_queries():
    """`_GridWireIndex.conflicts` handles H & V identically, drops dead `allowed_nets`, and
    exposes unified `from_wires`, `point_on_wire`, and `point_has_foreign`."""
    sig = inspect.signature(_GridWireIndex.conflicts)
    assert "allowed_nets" not in sig.parameters
    assert "allow_end" in sig.parameters

    idx = _GridWireIndex(
        h_bodies_by_y={320: [(160, 224)]},
        v_bodies_by_x={320: [(160, 224)]},
        track_accepted=False,
    )
    # 2-pin body intrusion blocked on both axes
    assert idx.conflicts(144, 320, 240, 320, "NET_A")
    assert idx.conflicts(320, 144, 320, 240, "NET_A")

    # Vertical wire + perpendicular H conflict + allow_end symmetry
    idx.index_existing(160, 160, 160, 320, "NET_A")
    assert idx.conflicts(160, 200, 160, 280, "NET_B")
    assert idx.conflicts(80, 240, 160, 240, "NET_B")
    assert not idx.conflicts(80, 240, 160, 240, "NET_B", allow_end=(160, 240))
    # Collinear continuation from V endpoint allowed iff touching ONLY at allow_end
    assert idx.conflicts(160, 320, 160, 400, "NET_B")
    assert not idx.conflicts(160, 320, 160, 400, "NET_B", allow_end=(160, 320))
    assert idx.conflicts(160, 304, 160, 400, "NET_B", allow_end=(160, 320))

    # Insulated '+' crossing strictly in interior is conflict-free
    assert not idx.conflicts(80, 240, 240, 240, "NET_B")

    # `from_wires`, `point_on_wire`, and `point_has_foreign`
    widx = _GridWireIndex.from_wires([(64, 128, 192, 128, "N1"), (128, 64, 128, 192, "N2")])
    assert widx.point_on_wire((128, 128), "N1")
    assert widx.point_on_wire((128, 128), "N2")
    assert widx.point_on_wire((64, 128), None)
    assert not widx.point_on_wire((64, 128), "N2")
    assert widx.point_has_foreign((128, 128), "N1")
    assert not widx.point_has_foreign((64, 128), "N1")


# ---------------------------------------------------------------------------
# 3. Decomposed `enforce_strictly_connected_wires` helpers (`planar.py`)
# ---------------------------------------------------------------------------


def test_planar_connectivity_helpers_peel_filter_and_prune_orphans():
    segs = [
        (64, 128, 192, 128),   # main anchored bus
        (128, 128, 128, 160),  # dead-end branch hop 1
        (128, 160, 160, 160),  # dead-end branch hop 2
        (320, 320, 384, 320),  # 0-pin floating bar
    ]
    comp_pins = {(64, 128), (192, 128)}
    anc_y = {128: [64, 192]}
    anc_x = {64: [128], 192: [128]}
    adj, _ = _planarize_net_segments(segs, anc_y, anc_x, anchor_tol=0)

    _peel_unanchored_tips(adj, comp_pins)
    assert (128, 160) not in adj and (160, 160) not in adj
    assert (64, 128) in adj and (192, 128) in adj

    surviving = _filter_anchored_components(adj, comp_pins, comp_pins, set(), True)
    assert surviving == {(64, 128), (128, 128), (192, 128)}
    assert (320, 320) not in surviving

    clean = _reconstruct_maximal_wires(adj, "N1", surviving)
    assert clean == [(64, 128, 192, 128, "N1")]

    lbls = [
        NetLabelModel(id="l1", name="N1", x=128, y=128),   # on surviving wire -> keep
        NetLabelModel(id="l2", name="N1", x=320, y=320),   # orphan -> drop
        NetLabelModel(id="l3", name="N2", x=64, y=128),    # on comp pin -> keep
    ]
    kept = _prune_orphan_labels(clean, lbls, comp_pins, True)
    assert [l.id for l in kept] == ["l1", "l3"]


# ---------------------------------------------------------------------------
# 4. Axis-unified `_RouterOccupancy` (`grid_index.py`) & `_AStarConfig` (`astar.py`)
# ---------------------------------------------------------------------------


def test_router_occupancy_axis_unified_crossings_ripup_and_restore():
    occ = _RouterOccupancy({(0, 2): "N_H", (4, 2): "N_H", (2, 0): "N_V", (2, 4): "N_V"})
    occ.commit_path(0, "N_H", [(0, 2), (1, 2), (2, 2), (3, 2), (4, 2)])
    occ.commit_path(1, "N_V", [(2, 0), (2, 1), (2, 2), (2, 3), (2, 4)])

    # Pure perpendicular crossing at (2, 2) for a 3rd net? No, both H and V exist now.
    assert not occ.is_pure_foreign_crossing((2, 2), "N_X", _AXIS_H)
    assert not occ.is_pure_foreign_crossing((2, 2), "N_X", _AXIS_V)
    # Pure H pass-through at (1, 2) can be crossed vertically by foreign net, NOT horizontally
    assert occ.is_pure_foreign_crossing((1, 2), "N_V", _AXIS_V)
    assert not occ.is_pure_foreign_crossing((1, 2), "N_V", _AXIS_H)
    # Pure V pass-through at (2, 1) can be crossed horizontally by foreign net, NOT vertically
    assert occ.is_pure_foreign_crossing((2, 1), "N_H", _AXIS_H)
    assert not occ.is_pure_foreign_crossing((2, 1), "N_H", _AXIS_V)
    # Terminal at (0, 2) is never a pure crossing
    assert not occ.is_pure_foreign_crossing((0, 2), "N_V", _AXIS_V)

    # Rip-up & restore round-trip leaves occupancy and coalesced wires identical
    before_wires = occ.export_coalesced_wires(16)
    old_h, old_v = occ.rip_up_route(1)
    assert old_h == set() and len(old_v) == 4
    assert not occ.has_foreign_wire((2, 1), "N_H")
    occ.restore_route(1, "N_V", old_h, old_v)
    assert occ.export_coalesced_wires(16) == before_wires

    # Frozen `_AStarConfig` & `_HistoryPenalties.bump`
    cfg = _AStarConfig()
    with pytest.raises(Exception):
        cfg.bend_penalty = 9.0  # type: ignore[misc]
    hist = _HistoryPenalties()
    hist.bump([(_AXIS_H, (1, 2)), (_AXIS_V, (2, 1))], [(2, 2)], 12.0)
    assert hist.edges[_AXIS_H][(1, 2)] == 12.0
    assert hist.edges[_AXIS_V][(2, 1)] == 12.0
    assert hist.pts[(2, 2)] == 12.0


# ---------------------------------------------------------------------------
# 5. Precomputed outward sides/axes, ext_port matching, H/V tracks, pin_binding & cleanup parity
# ---------------------------------------------------------------------------


def test_precomputed_pin_outward_sides_and_cleanup_coalescing_parity():
    r1 = ComponentModel(id="r1", refdes="R1", type="res", x=144, y=160, rotation="R270")
    q1 = ComponentModel(id="q1", refdes="Q1", type="npn", x=320, y=160, rotation="R0")
    vr = ComponentModel(id="vr1", refdes="VR1", type="varres", x=480, y=160, rotation="R0")
    ep = ComponentModel(id="ep1", refdes="IN", type="ext_port", x=64, y=160, rotation="R0")
    comps = [r1, q1, vr, ep]
    comp_pin_tnet = {
        "r1": {"1": "N1", "2": "N2"},
        "q1": {"C": "N3", "B": "N2", "E": "0"},
        "vr1": {"1": "N3", "2": "0", "W": "N4"},
        "ep1": {"1": "N1"},
    }
    pins = _index_projected_pins(comps, comp_pin_tnet)
    sides, ic_pts, soft = _collect_pin_outward_sides_and_soft_interiors(comps, pins)

    # Check horizontal resistor, vertical C/E transistor + soft interior, and varres wiper side
    r1_pins = {p["name"]: (int(p["x"]), int(p["y"])) for p in get_world_pins("res", r1.x, r1.y, r1.rotation)}
    assert sides[r1_pins["1"]] in ("L", "R") and sides[r1_pins["2"]] in ("L", "R")
    assert pins.pin_out_axis[r1_pins["1"]] == "H"
    q1_pins = {p["name"]: (int(p["x"]), int(p["y"])) for p in get_world_pins("npn", q1.x, q1.y, q1.rotation)}
    assert sides[q1_pins["C"]] == "T" and sides[q1_pins["E"]] == "B" and sides[q1_pins["B"]] == "L"
    assert pins.pin_out_axis[q1_pins["C"]] == "V" and pins.pin_out_axis[q1_pins["B"]] == "H"
    assert len(soft) > 0 and all(pt not in pins.pin_coord_to_tnet for pt in soft)
    assert ic_pts == set()

    # `_ElbowStraightener` reuses precomputed `pins.pin_out_axis` directly when `pins` is passed
    st = _ElbowStraightener(
        [(64, 160, r1_pins["1"][0], 160, "N1")],
        comps,
        [],
        [],
        pins.two_pin_bodies,
        dict(pins.pin_coord_to_tnet),
        pins=pins,
    )
    assert st.pin_out_axis is pins.pin_out_axis
    assert st.ext_port_comps is pins.ext_port_comps

    # Shared ext_port flag matching
    locs = _collect_ext_port_pin_locs(comps, comp_pin_tnet)
    assert _match_flag_to_ext_port(80, 160, "N1", locs) == (64, 160, "N1", True)
    assert _match_flag_to_ext_port(80, 160, "OTHER", locs) == (80, 160, "OTHER", False)
    assert _match_flag_to_ext_port(80, 160, None, locs) == (64, 160, "N1", True)

    # H/V corner endpoint snapping in `_build_snapped_wire_tracks`
    segs = [
        TraceSegment(id=1, orient="H", x1=64.0, y1=160.0, x2=176.0, y2=160.0, hw=2.0, net_name="N1"),
        TraceSegment(id=2, orient="V", x1=192.0, y1=176.0, x2=192.0, y2=320.0, hw=2.0, net_name="N1"),
    ]
    gmap = _build_snapped_wire_tracks(segs, lambda x, y: (snap_to_grid(x), snap_to_grid(y)))
    assert gmap[1] == (64, 160, 192, 160)
    assert gmap[2] == (192, 160, 192, 320)

    # `_cleanup_and_coalesce_routed_wires` produces already-coalesced sorted wires without a 5th pass
    raw_wires = [
        (64, 160, 112, 160, "N1"),
        (112, 160, r1_pins["1"][0], 160, "N1"),
        (r1_pins["2"][0], r1_pins["2"][1], q1_pins["B"][0], r1_pins["2"][1], "N2"),
        (q1_pins["B"][0], r1_pins["2"][1], q1_pins["B"][0], q1_pins["B"][1], "N2"),
    ]
    cleaned, _ = _cleanup_and_coalesce_routed_wires(
        raw_wires, [], comps, comp_pin_tnet, pins, [], set()
    )
    # Verify exact idempotence under re-planarization (proving no 5th pass is needed)
    rep_wires, _ = enforce_strictly_connected_wires(
        cleaned, comp_pin_points=set(pins.pin_coord_to_tnet.keys()), labels=[], require_component_anchor=True
    )
    assert cleaned == rep_wires


def test_pin_binding_shared_side_touch_helper_varres_and_crystal():
    # Varres: named W touch + axial 1/2
    el_vr = Element(id="vr", comp_type="varres", bbox=(100, 100, 40, 80), cx=120.0, cy=140.0, rotation="R0")
    wp_vr = get_world_pins("varres", 160, 160, "R0")
    t_vr = [
        PinTouch(120.0, 100.0, "N_TOP", "p0", "T", 0, True),
        PinTouch(120.0, 180.0, "N_BOT", "p1", "B", 0, True),
        PinTouch(140.0, 140.0, "N_WIP", "W", "R", 0, True),
    ]
    res_vr = _assign_axial_plus_side_pins(el_vr, wp_vr, t_vr, ("W",), {"p0": "1", "p1": "2", "W": "W"})
    assert res_vr == {"W": "N_WIP", "1": "N_TOP", "2": "N_BOT"}

    # 3-pin crystal: port-proximity GND + split-side 1/2
    el_xt = Element(
        id="xt",
        comp_type="crystal",
        bbox=(100, 100, 80, 60),
        cx=140.0,
        cy=130.0,
        rotation="R0",
        pins=[Pin(name="gnd", x=140.0, y=160.0, side="B")],
    )
    wp_xt = [
        {"name": "1", "x": 112, "y": 112},
        {"name": "2", "x": 176, "y": 112},
        {"name": "GND", "x": 144, "y": 160},
    ]
    t_xt = [
        PinTouch(108.0, 112.0, "N_IN", "1", "T", 0, True),
        PinTouch(172.0, 112.0, "N_OUT", "2", "T", 0, True),
        PinTouch(142.0, 158.0, "0", None, "B", 1, False),
    ]
    res_xt = _assign_3pin_crystal_pins(el_xt, wp_xt, t_xt, {"gnd": "GND"})
    assert res_xt == {"GND": "0", "1": "N_IN", "2": "N_OUT"}
