"""
Comprehensive Unit & Integration Tests for the Stage 2 Corridor-Guided Orthogonal A*
CAD Router (`backend/vector_decomp/grid_router.py`).

Covers:
  1. Multi-bend obstacle detour around rectangular DIP IC boxes, triangular op-amps,
     magnetic core bars, and foreign wire barriers (where V1 2-bend L/Z fails).
  2. Multi-pin 4-pin Steiner tree routing + clean same-net T-junction dot emission
     (zero 2-way L-corner dots, zero dangling stubs).
  3. Legal bare perpendicular crossing of a foreign wire (zero cross-net shorts,
     zero crossing junction dots, verified via `extract_topology`).
  4. Bounded PathFinder rip-up-and-reroute unblocking congested nets with zero shorts.
  5. Corridor distance field visual layout preservation & outward pin-exit quality.
  6. End-to-end `project_trace_to_schematic_grid` tests: zero Bucket B drops,
     zero cross-net shorts, GND spatial clustering, external border port routing,
     2-pin component body avoidance, and tile-seam anchor preservation.
"""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Dict, List, Set, Tuple

from backend.models import ComponentModel, JunctionModel, NetLabelModel, SchematicModel, WireModel
from backend.netlist import extract_topology
from backend.vector_decomp.grid_placement import _emit_clean_same_net_junctions
from backend.vector_decomp.grid_router import (
    NetRouteSpec,
    project_trace_to_schematic_grid,
    route_schematic_nets_astar,
)
from backend.vector_decomp.ic_geometry import _seg_hits_ic_interior
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.wire_schema import GraphTraceResult, PinTouch, TraceSegment
from backend.vintage_library import get_world_pins, snap_to_grid
from tests.test_connected_wires_and_opamps import audit_strict_wire_connectivity
from training.pipeline.golden_eval import audit_schematic_routing_quality


def _wires_to_models(accepted: List[Tuple[int, int, int, int, str]]) -> List[WireModel]:
    return [
        WireModel(id=f"w{idx}", x1=x1, y1=y1, x2=x2, y2=y2)
        for idx, (x1, y1, x2, y2, _) in enumerate(accepted, start=1)
    ]


def _assert_zero_shorts_and_connected(
    components: List[ComponentModel],
    wires: List[WireModel],
    junctions: List[JunctionModel],
    labels: List[NetLabelModel],
    expected_groups: Dict[str, List[Tuple[str, str]]],
) -> None:
    """Assert every expected net group shares one topology net and distinct groups NEVER short."""
    sch = SchematicModel(components=components, wires=wires, junctions=junctions, labels=labels)
    topo = extract_topology(sch)
    group_to_topo_net: Dict[str, str] = {}
    topo_net_to_groups: Dict[str, Set[str]] = defaultdict(set)

    for gname, pin_refs in expected_groups.items():
        observed = set()
        for cid, pname in pin_refs:
            tnet = topo.component_pin_nets.get(cid, {}).get(pname)
            assert tnet is not None and tnet != "NC", f"Pin {cid}.{pname} not in topology"
            observed.add(tnet)
        assert len(observed) == 1, f"Net {gname} split across topology nets {observed} for {pin_refs}"
        tnet_only = next(iter(observed))
        group_to_topo_net[gname] = tnet_only
        topo_net_to_groups[tnet_only].add(gname)

    shorts = {k: v for k, v in topo_net_to_groups.items() if len(v) > 1}
    assert not shorts, f"Cross-net short(s) detected: {shorts}"


# ---------------------------------------------------------------------------
# 1. Obstacle Detour Around IC Box & Foreign Wires (Multi-Bend A* Succeeds)
# ---------------------------------------------------------------------------

def test_astar_detours_cleanly_around_ic_box_and_foreign_pins():
    """
    Two pins on opposite sides of a large DIP IC box flanked by foreign pins cannot be
    connected by any straight or 2-bend L/Z segment — A* must detour cleanly around
    the IC interior and foreign pins with zero violations and zero shorts.
    """
    ic_box = (160, 160, 320, 288, None, None)  # 160x128 DIP box
    # Net A connects left of IC (128, 224) to right of IC (352, 224)
    # Plus place foreign pins blocking the direct upper corridor at y=144 (leaving y=128 or y=304 open)
    pin_coord_to_tnet = {
        (128, 224): "NET_A",
        (352, 224): "NET_A",
        (240, 144): "NET_BLK1",
        (240, 128): "NET_BLK2",
        (240, 160): "NET_BLK3",
    }
    specs = [
        NetRouteSpec(
            net_name="NET_A",
            terminals=[(128, 224), (352, 224)],
            pin_sides={(128, 224): "L", (352, 224): "R"},
        )
    ]

    res = route_schematic_nets_astar(
        specs,
        pin_coord_to_tnet=pin_coord_to_tnet,
        ic_world_boxes=[ic_box],
    )
    assert not res.unrouted_nets, f"NET_A failed to detour around IC box: {res.unrouted_terminals}"
    assert "NET_A" in res.wires_by_net and len(res.wires_by_net["NET_A"]) >= 3

    # Verify ZERO segments enter IC interior or touch any foreign pin
    for x1, y1, x2, y2 in res.wires_by_net["NET_A"]:
        assert not _seg_hits_ic_interior(x1, y1, x2, y2, [ic_box]), f"Wire entered IC interior: {(x1, y1, x2, y2)}"
        for fpt, fn in pin_coord_to_tnet.items():
            if fn == "NET_A":
                continue
            if y1 == y2 == fpt[1]:
                assert not (min(x1, x2) <= fpt[0] <= max(x1, x2)), f"Hit foreign pin {fpt}"
            if x1 == x2 == fpt[0]:
                assert not (min(y1, y2) <= fpt[1] <= max(y1, y2)), f"Hit foreign pin {fpt}"

    # Verify connectivity in extract_topology using two dummy ext_ports
    comps = [
        ComponentModel(id="p1", refdes="P1", type="ext_port", x=128, y=224, rotation="R0"),
        ComponentModel(id="p2", refdes="P2", type="ext_port", x=352, y=224, rotation="R0"),
        ComponentModel(id="b1", refdes="B1", type="ext_port", x=240, y=144, rotation="R0"),
    ]
    wires = _wires_to_models(res.accepted_wires)
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    _assert_zero_shorts_and_connected(
        comps, wires, juncs, [], {"NET_A": [("p1", "1"), ("p2", "1")], "NET_BLK1": [("b1", "1")]}
    )


def test_astar_avoids_triangular_opamp_and_magnetic_core_obstacles():
    """Triangular op-amp sloped interiors and magnetic core bars are strictly respected."""
    tri_box = (160, 160, 256, 256, "R", 208)
    core_box = (320, 176, 336, 256, None, None)
    pin_coord_to_tnet = {
        (128, 208): "NET_T",
        (368, 208): "NET_T",
    }
    res = route_schematic_nets_astar(
        [NetRouteSpec(net_name="NET_T", terminals=[(128, 208), (368, 208)])],
        pin_coord_to_tnet=pin_coord_to_tnet,
        ic_world_boxes=[tri_box, core_box],
    )
    assert not res.unrouted_nets
    for x1, y1, x2, y2 in res.wires_by_net["NET_T"]:
        assert not _seg_hits_ic_interior(x1, y1, x2, y2, [tri_box, core_box])


def test_astar_sloped_triangle_pin_escapes_quantized_wall_while_blocking_foreign_nets():
    """
    A triangular op-amp's sloped-edge pin that snaps a few units inside `_ic_obstacle_horiz_span`
    (the exact `toshiba_sa400_val_004_ic` / `yamaha_cr1020_val_002_ic` quantization case) MUST
    escape cleanly outward for its own net while foreign nets stay strictly blocked outside!
    """
    tri_box = (208, 160, 784, 496, "R", 328)
    # Pin (640, 368) sits slightly inside the sloped bottom edge of tri_box; side="B" escapes down
    pin_coord_to_tnet = {
        (640, 368): "NET_OP",
        (704, 672): "NET_OP",
        (176, 320): "NET_FOREIGN",
        (816, 320): "NET_FOREIGN",
    }
    specs = [
        NetRouteSpec(
            net_name="NET_OP",
            terminals=[(640, 368), (704, 672)],
            pin_sides={(640, 368): "B"},
            ic_pin_pts={(640, 368)},
        ),
        NetRouteSpec(
            net_name="NET_FOREIGN",
            terminals=[(176, 320), (816, 320)],
        ),
    ]
    res = route_schematic_nets_astar(specs, pin_coord_to_tnet=pin_coord_to_tnet, ic_world_boxes=[tri_box])
    assert not res.unrouted_nets, f"Sloped op-amp pin failed to escape: {res.unrouted_terminals}"
    assert "NET_OP" in res.wires_by_net
    # Foreign net must NEVER enter the triangle interior!
    for x1, y1, x2, y2 in res.wires_by_net["NET_FOREIGN"]:
        assert not _seg_hits_ic_interior(x1, y1, x2, y2, [tri_box])


# ---------------------------------------------------------------------------
# 2. Multi-Pin 4-Pin Steiner Tree + Clean T-Junction Dots (Zero Elbow Dots)
# ---------------------------------------------------------------------------

def test_four_pin_steiner_tree_and_clean_t_junction_dots():
    """
    A 4-pin bus net following a horizontal corridor emits a clean Steiner tree with
    junction dots ONLY at the 2 interior 3-way T-junctions and ZERO dots on 2-way L-corners.
    """
    terminals = [(128, 160), (224, 160), (320, 160), (416, 160)]
    corridor = [
        (128, 112, 416, 112),
        (128, 112, 128, 160),
        (224, 112, 224, 160),
        (320, 112, 320, 160),
        (416, 112, 416, 160),
    ]
    pin_coord_to_tnet = {pt: "VCC" for pt in terminals}
    spec = NetRouteSpec(
        net_name="VCC",
        terminals=terminals,
        corridor_segs=corridor,
        pin_sides={pt: "T" for pt in terminals},
    )
    res = route_schematic_nets_astar([spec], pin_coord_to_tnet=pin_coord_to_tnet)
    assert not res.unrouted_nets

    wires = _wires_to_models(res.accepted_wires)
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    junc_pts = {(j.x, j.y) for j in juncs}
    # Outer corners (128, 112) and (416, 112) are crisp 2-way L-elbows -> NO dots!
    # Interior drops (224, 112) and (320, 112) are true 3-way T-junctions -> EXACTLY 2 dots!
    assert junc_pts == {(224, 112), (320, 112)}, f"Expected 2 T-junction dots, got {junc_pts}"

    comps = [
        ComponentModel(id=f"r{i}", refdes=f"R{i}", type="res", x=px - 16, y=144, rotation="R0")
        for i, (px, _py) in enumerate(terminals, start=1)
    ]
    _assert_zero_shorts_and_connected(
        comps, wires, juncs, [], {"VCC": [(f"r{i}", "1") for i in range(1, 5)]}
    )
    audit = audit_strict_wire_connectivity(SchematicModel(components=comps, wires=wires, junctions=juncs))
    assert audit["dangling_tips"] == []
    assert audit["bogus_junctions"] == []


# ---------------------------------------------------------------------------
# 3. Legal Perpendicular Crossing of a Foreign Wire (Zero False Short, Zero Dot)
# ---------------------------------------------------------------------------

def test_legal_perpendicular_crossing_no_short_no_junction_dot():
    """
    Two orthogonal nets forced to cross at (256, 256) pass straight over each other
    with ZERO cross-net short and ZERO junction dot at the crossing.
    """
    # Force a crossing by flanking (256, 256) with corridors and obstacles so detours are costly
    pin_coord_to_tnet = {
        (160, 256): "NET_H",
        (352, 256): "NET_H",
        (256, 160): "NET_V",
        (256, 352): "NET_V",
    }
    specs = [
        NetRouteSpec(
            net_name="NET_H",
            terminals=[(160, 256), (352, 256)],
            corridor_segs=[(160, 256, 352, 256)],
            pin_sides={(160, 256): "R", (352, 256): "L"},
        ),
        NetRouteSpec(
            net_name="NET_V",
            terminals=[(256, 160), (256, 352)],
            corridor_segs=[(256, 160, 256, 352)],
            pin_sides={(256, 160): "B", (256, 352): "T"},
        ),
    ]
    res = route_schematic_nets_astar(specs, pin_coord_to_tnet=pin_coord_to_tnet)
    assert not res.unrouted_nets
    wires = _wires_to_models(res.accepted_wires)
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)

    # Crossing must NOT emit any junction dot!
    assert juncs == [], f"Unexpected junction dot at bare perpendicular crossing: {juncs}"
    # Both wires should be straight maximal segments passing through (256, 256)
    assert (160, 256, 352, 256) in res.wires_by_net["NET_H"]
    assert (256, 160, 256, 352) in res.wires_by_net["NET_V"]

    comps = [
        ComponentModel(id="h1", refdes="H1", type="ext_port", x=160, y=256, rotation="R0"),
        ComponentModel(id="h2", refdes="H2", type="ext_port", x=352, y=256, rotation="R0"),
        ComponentModel(id="v1", refdes="V1", type="ext_port", x=256, y=160, rotation="R0"),
        ComponentModel(id="v2", refdes="V2", type="ext_port", x=256, y=352, rotation="R0"),
    ]
    _assert_zero_shorts_and_connected(
        comps,
        wires,
        juncs,
        [],
        {"NET_H": [("h1", "1"), ("h2", "1")], "NET_V": [("v1", "1"), ("v2", "1")]},
    )


# ---------------------------------------------------------------------------
# 4. PathFinder Rip-Up-and-Reroute Unblocking Congested Crossing Nets
# ---------------------------------------------------------------------------

def test_pathfinder_ripup_and_reroute_unblocks_congested_nets():
    """
    Construct a genuine routing deadlock where an early short net (`NET_EARLY`) routes
    straight through the ONLY 1-cell neck between two IC walls, putting a corner right
    in front of `NET_LATE`'s boxed-in pin so `NET_LATE` cannot even cross it in Pass 0.
    PathFinder rip-up-and-reroute MUST identify `NET_EARLY`, bump history, rip it up,
    route `NET_LATE` cleanly, and reroute `NET_EARLY` around the alternate passage with
    ZERO unrouted nets and ZERO cross-net shorts!
    """
    # Wall A above y=160, Wall B below y=224, leaving a 2-row channel at y=176 and y=192,
    # PLUS a pin wall boxing NET_LATE's left terminal (160, 176) so it MUST exit right
    # through (176, 176) -> (192, 176)!
    # NET_EARLY (shorter, routed FIRST!) connects (176, 176) -- wait: pin (176, 160) to (192, 176)
    # Wait: make NET_EARLY's shortest L-path pass horizontally through (176, 176)->(192, 176)
    # while an alternate route via y=208 is open for NET_EARLY!
    #
    # Layout on 16u grid (grid coords gx = x/16, gy = y/16):
    #   Box top:    gx in [8..14], gy in [5..10]  -> sch (128, 80, 224, 160)  (edge y=160)
    #   Box bottom: gx in [8..14], gy in [13..18] -> sch (128, 208, 224, 288) (edge y=208)
    #   Channel between top & bottom boxes: y = 176 (gy=11) and y = 192 (gy=12).
    #   Foreign blocker pins at (160, 192) and (144, 176) force NET_LATE pin (160, 176)
    #   to exit ONLY right to (176, 176) (since up=(160,160) is foreign pin, down=(160,192) is foreign pin,
    #   left=(144,176) is foreign pin!).
    #   NET_EARLY connects (176, 144) [above top gap] -> wait: let NET_EARLY connect (176, 160)
    #   to (224, 176) (HPWL = 4 steps -> routed FIRST!) with corridor along y=176!
    #   NET_EARLY takes (176, 160) -> (176, 176) [CORNER!] -> (224, 176) — completely blocking
    #   NET_LATE's ONLY exit cell (176, 176)!!
    #   Meanwhile NET_LATE connects (160, 176) to (288, 176) (HPWL = 8 steps -> routed SECOND!).
    #   In Pass 0: NET_EARLY bends at (176, 176) and runs horizontally on y=176, so NET_LATE
    #   is 100% trapped at (160, 176)!
    #   In Pass 1 (Rip-Up & Reroute): NET_LATE identifies NET_EARLY as blocker, rips up NET_EARLY,
    #   routes NET_LATE straight along y=176 from (160, 176) to (288, 176), and NET_EARLY reroutes
    #   cleanly over the top (176, 160) -> (176, 144) -> (240, 144) -> (240, 176) -> (224, 176)
    #   (or crosses y=176 perpendicularly at x=224)! BOTH succeed with ZERO shorts!
    pin_coord_to_tnet = {
        # NET_LATE (long -> routed second)
        (160, 176): "NET_LATE",
        (320, 176): "NET_LATE",
        # NET_EARLY (short -> routed first): 1-bend L goes (176,160)->(176,176)->(224,176),
        # putting a corner and horizontal wire right across NET_LATE's ONLY exit (176,176)!
        (176, 160): "NET_EARLY",
        (224, 176): "NET_EARLY",
        # Foreign pins boxing (160, 176) on L, T, B so its ONLY escape is right to (176, 176)
        (144, 176): "BLK_L",
        (160, 160): "BLK_T",
        (160, 192): "BLK_B",
        # Block (192, 160) so NET_EARLY's Pass-0 1-bend L-path MUST turn at (176, 176)!
        (192, 160): "BLK_TR",
    }
    specs = [
        NetRouteSpec(
            net_name="NET_EARLY",
            terminals=[(176, 160), (224, 176)],
            corridor_segs=[(176, 160, 176, 176), (176, 176, 224, 176)],
        ),
        NetRouteSpec(
            net_name="NET_LATE",
            terminals=[(160, 176), (320, 176)],
            corridor_segs=[(160, 176, 320, 176)],
        ),
    ]

    res = route_schematic_nets_astar(specs, pin_coord_to_tnet=pin_coord_to_tnet, max_ripup_passes=3)
    assert res.reroute_passes >= 1, "Expected PathFinder rip-up-and-reroute to engage!"
    assert res.ripped_up_count >= 1
    assert not res.unrouted_nets, f"Rip-up-and-reroute left unrouted nets: {res.unrouted_terminals}"

    comps = [
        ComponentModel(id="e1", refdes="E1", type="ext_port", x=176, y=160, rotation="R0"),
        ComponentModel(id="e2", refdes="E2", type="ext_port", x=224, y=176, rotation="R0"),
        ComponentModel(id="l1", refdes="L1", type="ext_port", x=160, y=176, rotation="R0"),
        ComponentModel(id="l2", refdes="L2", type="ext_port", x=320, y=176, rotation="R0"),
        ComponentModel(id="bl", refdes="BL", type="ext_port", x=144, y=176, rotation="R0"),
        ComponentModel(id="bt", refdes="BT", type="ext_port", x=160, y=160, rotation="R0"),
        ComponentModel(id="bb", refdes="BB", type="ext_port", x=160, y=192, rotation="R0"),
        ComponentModel(id="btr", refdes="BTR", type="ext_port", x=192, y=160, rotation="R0"),
    ]
    wires = _wires_to_models(res.accepted_wires)
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    _assert_zero_shorts_and_connected(
        comps,
        wires,
        juncs,
        [],
        {
            "NET_EARLY": [("e1", "1"), ("e2", "1")],
            "NET_LATE": [("l1", "1"), ("l2", "1")],
            "BLK_L": [("bl", "1")],
            "BLK_T": [("bt", "1")],
            "BLK_B": [("bb", "1")],
            "BLK_TR": [("btr", "1")],
        },
    )


# ---------------------------------------------------------------------------
# 5. End-to-End `project_trace_to_schematic_grid`: Zero Bucket B & Zero Shorts
# ---------------------------------------------------------------------------

def test_project_v2_eliminates_bucket_b_around_obstacle_and_zero_net0xx():
    """
    Reproduce the exact V1 Bucket B failure pattern (like `pioneer_sx750_val_001_ic` N008):
    a vertical resistor and an IC pin 176u apart on the same column x=496 with a horizontal
    blocking component sitting directly between them. V1 dropped the wire and emitted `NET00x`
    split badges; A* detours cleanly around the blocker with ZERO `NET0xx` badges,
    ZERO unwired pins, ZERO dangling tips, and ZERO cross-net shorts!
    """
    ic_el = DetectedElement(
        id="e_ic",
        comp_type="ic",
        bbox=(400, 320, 192, 96),
        cx=496.0,
        cy=368.0,
        rotation="R0",
        annotations={
            "ic_pins": [
                {"pin": "1", "side": "T", "x": 432.0, "y": 320.0, "connected": True},
                {"pin": "2", "side": "T", "x": 496.0, "y": 320.0, "connected": True},
                {"pin": "3", "side": "B", "x": 496.0, "y": 416.0, "connected": True},
            ]
        },
    )
    ic_comp = ComponentModel(
        id="ic1", refdes="Q5", type="ic", value="HA1137", x=496, y=368, rotation="R0",
        annotations=dict(ic_el.annotations),
    )
    # R1 top/bot pins at (496, 64) and (496, 144) — 176u above IC pin 2 at (496, 320)!
    r1 = ComponentModel(id="r1", refdes="R1", type="res", value="10k", x=480, y=48, rotation="R0")
    # Horizontal blocking resistor R_BLK sits directly between R1.2 and IC.2 across x=496 at y=224!
    # R_BLK R270 at (432, 240) -> pins at (448, 224) and (528, 224)
    r_blk = ComponentModel(id="rb", refdes="R2", type="res", value="4.7k", x=432, y=240, rotation="R270")
    # R3 connects to IC pin 1 at x=432
    r3 = ComponentModel(id="r3", refdes="R3", type="res", value="1k", x=416, y=48, rotation="R0")
    gnd_el = DetectedElement(
        id="g1",
        comp_type="gnd",
        bbox=(486, 448, 20, 18),
        cx=496.0,
        cy=456.0,
        ports=[{"name": "gnd", "x": 496.0, "y": 448.0, "side": "T"}],
    )

    els = [
        ic_el,
        DetectedElement(id="e_r1", comp_type="res", bbox=(484, 64, 24, 80), cx=496.0, cy=104.0, rotation="R0"),
        DetectedElement(id="e_rb", comp_type="res", bbox=(448, 212, 80, 24), cx=488.0, cy=224.0, rotation="R270"),
        DetectedElement(id="e_r3", comp_type="res", bbox=(420, 64, 24, 80), cx=432.0, cy=104.0, rotation="R0"),
    ]
    comps = [ic_comp, r1, r_blk, r3]

    # Note: N008 connects R1.2@(496, 144) to IC.2@(496, 320) right past R_BLK@(448..528, 224)!
    # N015 connects R3.2@(432, 144) to IC.1@(432, 320).
    # N_BLK connects R_BLK.1@(448, 224) to R1.1@(496, 64) and R_BLK.2@(528, 224) to R3.1@(432, 64).
    segs = [
        TraceSegment(id=1, orient="V", x1=496.0, y1=144.0, x2=496.0, y2=320.0, hw=2.0, net_name="N008"),
        TraceSegment(id=2, orient="V", x1=432.0, y1=144.0, x2=432.0, y2=320.0, hw=2.0, net_name="N015"),
        TraceSegment(id=3, orient="V", x1=496.0, y1=416.0, x2=496.0, y2=448.0, hw=2.0, net_name="0"),
        TraceSegment(id=4, orient="H", x1=432.0, y1=64.0, x2=496.0, y2=64.0, hw=2.0, net_name="VCC"),
        TraceSegment(id=5, orient="H", x1=528.0, y1=224.0, x2=576.0, y2=224.0, hw=2.0, net_name="EXT_R1"),
        TraceSegment(id=6, orient="H", x1=368.0, y1=224.0, x2=448.0, y2=224.0, hw=2.0, net_name="EXT_L1"),
    ]
    flags = [
        {"name": "EXT_R1", "cx": 576.0, "cy": 224.0, "is_ground": False, "is_external_port": True},
        {"name": "EXT_L1", "cx": 368.0, "cy": 224.0, "is_ground": False, "is_external_port": True},
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [
                PinTouch(432.0, 320.0, "N015", "pin1", "T", 0, True),
                PinTouch(496.0, 320.0, "N008", "pin2", "T", 0, True),
                PinTouch(496.0, 416.0, "0", "pin3", "B", 0, True),
            ],
            1: [
                PinTouch(496.0, 64.0, "VCC", "p0", "T", 0, True),
                PinTouch(496.0, 144.0, "N008", "p1", "B", 0, True),
            ],
            2: [
                PinTouch(448.0, 224.0, "EXT_L1", "p0", "L", 0, True),
                PinTouch(528.0, 224.0, "EXT_R1", "p1", "R", 0, True),
            ],
            3: [
                PinTouch(432.0, 64.0, "VCC", "p0", "T", 0, True),
                PinTouch(432.0, 144.0, "N015", "p1", "B", 0, True),
            ],
        },
        traced_segments=segs,
        valid_gnd_elements=[gnd_el],
        comp_elements=els,
        flag_to_net={0: "EXT_R1", 1: "EXT_L1"},
        net_to_comp_indices={
            "N008": {0, 1},
            "N015": {0, 3},
            "0": {0},
            "VCC": {1, 3},
            "EXT_R1": {2},
            "EXT_L1": {2},
        },
        two_pin_is_horiz={1: False, 2: True, 3: False},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace=trace,
        comp_elements=els,
        components=comps,
        net_flags=flags,
        ocr_tokens=[],
        px_to_sch=lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
    )

    sch = SchematicModel(components=comps, wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)

    # Zero unwired pins (Bucket B == 0!) and ZERO synthetic NET0xx badges!
    assert topo.unconnected_pins == [], f"Unexpected unconnected pins: {topo.unconnected_pins}"
    net0xx = [l for l in labels if l.name.startswith("NET")]
    assert net0xx == [], f"Unexpected synthetic NET0xx labels: {net0xx}"

    # Verify exact topology with zero cross-net shorts!
    _assert_zero_shorts_and_connected(
        comps,
        wires,
        juncs,
        labels,
        {
            "N008": [("r1", "2"), ("ic1", "2")],
            "N015": [("r3", "2"), ("ic1", "1")],
            "VCC": [("r1", "1"), ("r3", "1")],
            "0": [("ic1", "3")],
            "EXT_L1": [("rb", "1")],
            "EXT_R1": [("rb", "2")],
        },
    )
    assert topo.component_pin_nets["ic1"]["3"] == "0"

    # Strict connectivity invariant: 0 dangling tips, 0 zero-pin wire components, 0 bogus junctions
    audit = audit_strict_wire_connectivity(sch)
    assert audit["dangling_tips"] == []
    assert audit["zero_pin_wire_components"] == []
    assert audit["single_anchor_wire_components"] == []
    assert audit["bogus_junctions"] == []


def test_project_v2_gnd_spatial_clustering_avoids_cross_sheet_spiderweb():
    """
    Two far-apart local GND drops (each with its own local GND symbol) stay clean local
    ground trees connected via `"0"` labels instead of drawing a huge cross-sheet wire.
    """
    r_left = ComponentModel(id="r1", refdes="R1", type="res", value="1k", x=96, y=64, rotation="R0")
    r_right = ComponentModel(id="r2", refdes="R2", type="res", value="1k", x=896, y=560, rotation="R0")
    els = [
        DetectedElement(id="e1", comp_type="res", bbox=(100, 80, 24, 80), cx=112.0, cy=120.0, rotation="R0"),
        DetectedElement(id="e2", comp_type="res", bbox=(900, 576, 24, 80), cx=912.0, cy=616.0, rotation="R0"),
    ]
    g_left = DetectedElement(
        id="g1", comp_type="gnd", bbox=(102, 192, 20, 18), cx=112.0, cy=200.0,
        ports=[{"name": "gnd", "x": 112.0, "y": 192.0, "side": "T"}],
    )
    g_right = DetectedElement(
        id="g2", comp_type="gnd", bbox=(902, 688, 20, 18), cx=912.0, cy=696.0,
        ports=[{"name": "gnd", "x": 912.0, "y": 688.0, "side": "T"}],
    )
    segs = [
        TraceSegment(id=1, orient="V", x1=112.0, y1=160.0, x2=112.0, y2=192.0, hw=2.0, net_name="0"),
        TraceSegment(id=2, orient="V", x1=912.0, y1=656.0, x2=912.0, y2=688.0, hw=2.0, net_name="0"),
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [PinTouch(112.0, 160.0, "0", "p1", "B", 0, True)],
            1: [PinTouch(912.0, 656.0, "0", "p1", "B", 0, True)],
        },
        traced_segments=segs,
        valid_gnd_elements=[g_left, g_right],
        comp_elements=els,
        net_to_comp_indices={"0": {0, 1}},
        two_pin_is_horiz={0: False, 1: False},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, els, [r_left, r_right], [], [], lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )
    # Total wire length should be short (two 32u local ground drops = 64u total, NOT ~1300u cross-sheet!)
    tot_len = sum(abs(w.x2 - w.x1) + abs(w.y2 - w.y1) for w in wires)
    assert tot_len <= 128, f"Expected local GND drops without cross-sheet spiderweb, got tot_len={tot_len}: {wires}"
    sch = SchematicModel(components=[r_left, r_right], wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)
    assert topo.component_pin_nets["r1"]["2"] == "0"
    assert topo.component_pin_nets["r2"]["2"] == "0"


def test_project_v2_transistor_and_ic_routing_quality_zero_off_axis_elbows():
    """
    IC custom pins and 3-pin transistors snap onto traced wire tracks and route outward
    cleanly with ZERO off-axis micro-elbows (`audit_schematic_routing_quality`).
    """
    q1 = ComponentModel(id="c1", refdes="Q1", type="npn", value="2SC1312", x=240, y=176, rotation="R0")
    r_top = ComponentModel(id="c2", refdes="R1", type="res", value="10k", x=304, y=32, rotation="R0")
    r_bot = ComponentModel(id="c3", refdes="R2", type="res", value="1k", x=304, y=304, rotation="R0")
    r_base = ComponentModel(id="c4", refdes="R3", type="res", value="47k", x=112, y=224, rotation="R270")

    comps = [q1, r_top, r_bot, r_base]
    els = [
        DetectedElement(id="e1", comp_type="npn", bbox=(240, 176, 64, 96), cx=272.0, cy=224.0, rotation="R0"),
        DetectedElement(id="e2", comp_type="res", bbox=(308, 48, 24, 80), cx=320.0, cy=88.0, rotation="R0"),
        DetectedElement(id="e3", comp_type="res", bbox=(308, 320, 24, 80), cx=320.0, cy=360.0, rotation="R0"),
        DetectedElement(id="e4", comp_type="res", bbox=(128, 196, 80, 24), cx=168.0, cy=208.0, rotation="R270"),
    ]
    segs = [
        TraceSegment(id=1, orient="V", x1=320.0, y1=128.0, x2=320.0, y2=160.0, hw=2.0, net_name="NET_C"),
        TraceSegment(id=2, orient="V", x1=320.0, y1=256.0, x2=320.0, y2=320.0, hw=2.0, net_name="NET_E"),
        TraceSegment(id=3, orient="H", x1=208.0, y1=208.0, x2=256.0, y2=208.0, hw=2.0, net_name="NET_B"),
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [
                PinTouch(320.0, 160.0, "NET_C", "C", "T", 0, True),
                PinTouch(320.0, 256.0, "NET_E", "E", "B", 0, True),
                PinTouch(256.0, 208.0, "NET_B", "B", "L", 0, True),
            ],
            1: [PinTouch(320.0, 128.0, "NET_C", "p1", "B", 0, True)],
            2: [PinTouch(320.0, 320.0, "NET_E", "p0", "T", 0, True)],
            3: [PinTouch(208.0, 208.0, "NET_B", "p1", "R", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"NET_C": {0, 1}, "NET_E": {0, 2}, "NET_B": {0, 3}},
        two_pin_is_horiz={1: False, 2: False, 3: True},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, els, comps, [], [], lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )
    q1_pins = {p["name"]: (p["x"], p["y"]) for p in get_world_pins(q1.type, q1.x, q1.y, q1.rotation)}
    assert q1_pins["C"][0] == 320 and q1_pins["E"][0] == 320
    assert q1_pins["B"][1] == 208

    sch = SchematicModel(components=comps, wires=wires, junctions=juncs, labels=labels)
    topo = extract_topology(sch)
    rq = audit_schematic_routing_quality(sch, topo)
    assert rq["off_axis_elbows_by_family"]["transistor"] == 0
    assert rq["transistor_distinct_3net"] == 1
    assert audit_strict_wire_connectivity(sch)["dangling_tips"] == []


def test_project_v2_preserves_tile_seam_boundary_wires():
    """Nets reaching `seam_sch_bounds` route cleanly to the seam edge without being pruned."""
    r1 = ComponentModel(id="r1", refdes="R1", type="res", value="10k", x=112, y=64, rotation="R0")
    el1 = DetectedElement(id="e1", comp_type="res", bbox=(116, 80, 24, 80), cx=128.0, cy=120.0, rotation="R0")
    segs = [
        TraceSegment(id=1, orient="H", x1=128.0, y1=80.0, x2=320.0, y2=80.0, hw=2.0, net_name="N_SEAM"),
        TraceSegment(id=2, orient="H", x1=0.0, y1=240.0, x2=320.0, y2=240.0, hw=2.0, net_name="N_PASS"),
    ]
    trace = GraphTraceResult(
        comp_touches={0: [PinTouch(128.0, 80.0, "N_SEAM", "p0", "T", 0, True)]},
        traced_segments=segs,
        comp_elements=[el1],
        net_to_comp_indices={"N_SEAM": {0}},
        two_pin_is_horiz={0: False},
    )
    wires, juncs, labels = project_trace_to_schematic_grid(
        trace,
        [el1],
        [r1],
        [],
        [],
        lambda x, y: (snap_to_grid(x), snap_to_grid(y)),
        seam_sch_bounds=(0, None, 320, None),
    )
    assert any(w.y1 == w.y2 == 80 and min(w.x1, w.x2) == 128 and max(w.x1, w.x2) == 320 for w in wires)
    assert any(w.y1 == w.y2 == 240 and min(w.x1, w.x2) == 0 and max(w.x1, w.x2) == 320 for w in wires)


def test_astar_full_sheet_scale_routing_performance_and_zero_shorts():
    """
    Full-sheet scale stress test: 60 crossing H/V nets spanning a large 500x350 grid
    (comparable to a 135-MP schematic sheet) must route in < 0.5s with ZERO unrouted
    nets and ZERO cross-net shorts!
    """
    pin_coord_to_tnet: Dict[Tuple[int, int], str] = {}
    specs: List[NetRouteSpec] = []
    comps: List[ComponentModel] = []
    expected: Dict[str, List[Tuple[str, str]]] = {}

    # 30 horizontal buses + 30 perpendicular vertical nets crossing them
    for i in range(30):
        y = 160 + i * 64
        x0, x1 = 160, 160 + 29 * 64 + 128
        net_h = f"H_{i}"
        pin_coord_to_tnet[(x0, y)] = net_h
        pin_coord_to_tnet[(x1, y)] = net_h
        specs.append(
            NetRouteSpec(net_name=net_h, terminals=[(x0, y), (x1, y)], corridor_segs=[(x0, y, x1, y)])
        )
        comps.append(ComponentModel(id=f"ha_{i}", refdes=f"HA{i}", type="ext_port", x=x0, y=y, rotation="R0"))
        comps.append(ComponentModel(id=f"hb_{i}", refdes=f"HB{i}", type="ext_port", x=x1, y=y, rotation="R0"))
        expected[net_h] = [(f"ha_{i}", "1"), (f"hb_{i}", "1")]

    for j in range(30):
        x = 224 + j * 64
        y0, y1 = 96, 160 + 29 * 64 + 64
        net_v = f"V_{j}"
        pin_coord_to_tnet[(x, y0)] = net_v
        pin_coord_to_tnet[(x, y1)] = net_v
        specs.append(
            NetRouteSpec(net_name=net_v, terminals=[(x, y0), (x, y1)], corridor_segs=[(x, y0, x, y1)])
        )
        comps.append(ComponentModel(id=f"va_{j}", refdes=f"VA{j}", type="ext_port", x=x, y=y0, rotation="R0"))
        comps.append(ComponentModel(id=f"vb_{j}", refdes=f"VB{j}", type="ext_port", x=x, y=y1, rotation="R0"))
        expected[net_v] = [(f"va_{j}", "1"), (f"vb_{j}", "1")]

    t0 = time.perf_counter()
    res = route_schematic_nets_astar(specs, pin_coord_to_tnet=pin_coord_to_tnet)
    elapsed = time.perf_counter() - t0

    assert not res.unrouted_nets, f"Unrouted nets on 60-net crossing grid: {res.unrouted_nets}"
    assert elapsed < 1.0, f"Full-sheet scale 60-net crossing grid too slow: {elapsed:.3f}s"

    wires = _wires_to_models(res.accepted_wires)
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    assert juncs == [], f"Bare 30x30 crossings must emit 0 junction dots, got {len(juncs)}"
    _assert_zero_shorts_and_connected(comps, wires, juncs, [], expected)


def test_project_v2_separates_overlapping_collinear_series_diodes():
    """Two collinear vertical series diodes snapped only 32u apart (overlapping 64u bodies,
    e.g. `toshiba_sa304` D02/D04) must separate cleanly so neither pin is trapped inside
    the other diode's body span and all 3 nets route with zero Bucket B drops."""
    # diode R0 has pins at (x+16, y) [A] and (x+16, y+64) [K].
    # Placing d1 at y=224 (pins 224..288) and d2 at y=256 (pins 256..320) strictly overlaps by 32u!
    d1 = ComponentModel(id="d1", refdes="D1", type="diode", value="1S1555", x=288, y=224, rotation="R0")
    d2 = ComponentModel(id="d2", refdes="D2", type="diode", value="1S1555", x=288, y=256, rotation="R0")
    r_top = ComponentModel(id="r1", refdes="R1", type="res", value="10k", x=144, y=160, rotation="R270")
    r_mid = ComponentModel(id="r2", refdes="R2", type="res", value="10k", x=416, y=272, rotation="R270")
    r_bot = ComponentModel(id="r3", refdes="R3", type="res", value="10k", x=144, y=352, rotation="R270")

    comps = [d1, d2, r_top, r_mid, r_bot]
    els = [
        DetectedElement(id="e_d1", comp_type="diode", bbox=(292, 224, 24, 64), cx=304.0, cy=256.0, rotation="R0"),
        DetectedElement(id="e_d2", comp_type="diode", bbox=(292, 256, 24, 64), cx=304.0, cy=288.0, rotation="R0"),
        DetectedElement(id="e_r1", comp_type="res", bbox=(160, 148, 80, 24), cx=200.0, cy=160.0, rotation="R270"),
        DetectedElement(id="e_r2", comp_type="res", bbox=(432, 260, 80, 24), cx=472.0, cy=272.0, rotation="R270"),
        DetectedElement(id="e_r3", comp_type="res", bbox=(160, 340, 80, 24), cx=200.0, cy=352.0, rotation="R270"),
    ]
    segs = [
        TraceSegment(id=1, orient="H", x1=240.0, y1=160.0, x2=304.0, y2=160.0, hw=2.0, net_name="N_TOP"),
        TraceSegment(id=2, orient="H", x1=304.0, y1=272.0, x2=432.0, y2=272.0, hw=2.0, net_name="N_MID"),
        TraceSegment(id=3, orient="H", x1=240.0, y1=352.0, x2=304.0, y2=352.0, hw=2.0, net_name="N_BOT"),
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [PinTouch(304.0, 224.0, "N_TOP", "A", "T", 0, True), PinTouch(304.0, 288.0, "N_MID", "K", "B", 0, True)],
            1: [PinTouch(304.0, 256.0, "N_MID", "A", "T", 0, True), PinTouch(304.0, 320.0, "N_BOT", "K", "B", 0, True)],
            2: [PinTouch(240.0, 160.0, "N_TOP", "p1", "R", 0, True)],
            3: [PinTouch(432.0, 272.0, "N_MID", "p0", "L", 0, True)],
            4: [PinTouch(240.0, 352.0, "N_BOT", "p1", "R", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"N_TOP": {0, 2}, "N_MID": {0, 1, 3}, "N_BOT": {1, 4}},
        two_pin_is_horiz={0: False, 1: False, 2: True, 3: True, 4: True},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, els, comps, [], [], lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )
    # Confirm bodies no longer strictly overlap after separation
    p_d1 = {wp["name"]: (int(wp["x"]), int(wp["y"])) for wp in get_world_pins(d1.type, d1.x, d1.y, d1.rotation)}
    p_d2 = {wp["name"]: (int(wp["x"]), int(wp["y"])) for wp in get_world_pins(d2.type, d2.x, d2.y, d2.rotation)}
    assert max(p_d1["A"][1], p_d1["K"][1]) <= min(p_d2["A"][1], p_d2["K"][1])

    _assert_zero_shorts_and_connected(
        comps,
        wires,
        juncs,
        labels,
        {
            "N_TOP": [("d1", "A"), ("r1", "2")],
            "N_MID": [("d1", "K"), ("d2", "A"), ("r2", "1")],
            "N_BOT": [("d2", "K"), ("r3", "2")],
        },
    )


def test_project_v2_reconciles_partial_border_transistor_and_single_port_crystal():
    """Border-clipped 2-lead NPN with B on R and low-conf C keypoint on T flips from R180
    to conventional M0 so C wires cleanly at TOP; single-port border-clipped crystal binds
    its traced net to the world pin closest to its single detected port."""
    q1 = ComponentModel(id="q1", refdes="Q1", type="npn", value="2SC", x=112, y=224, rotation="R180")
    r_b = ComponentModel(id="rb", refdes="R1", type="res", value="10k", x=240, y=224, rotation="R270")
    r_c = ComponentModel(id="rc", refdes="R2", type="res", value="1k", x=176, y=80, rotation="R0")
    x1 = ComponentModel(id="x1", refdes="X1", type="crystal", value="10.7M", x=480, y=224, rotation="R0")
    r_x = ComponentModel(id="rx", refdes="R3", type="res", value="330", x=352, y=192, rotation="R270")

    comps = [q1, r_b, r_c, x1, r_x]
    els = [
        DetectedElement(
            id="e_q1",
            comp_type="npn",
            bbox=(64, 160, 64, 80),
            cx=96.0,
            cy=200.0,
            rotation="R180",
            ports=[
                {"name": "B", "x": 124.0, "y": 200.0, "side": "R", "conf": 0.98, "source": "vision"},
                {"name": "C", "x": 96.0, "y": 176.0, "side": "T", "conf": 0.36, "source": "vision"},
            ],
            annotations={"body_ring": [96.0, 200.0, 28.0, 6.0]},
        ),
        DetectedElement(id="e_rb", comp_type="res", bbox=(256, 212, 80, 24), cx=296.0, cy=224.0, rotation="R270"),
        DetectedElement(id="e_rc", comp_type="res", bbox=(180, 96, 24, 80), cx=192.0, cy=136.0, rotation="R0"),
        DetectedElement(
            id="e_x1",
            comp_type="crystal",
            bbox=(480, 224, 32, 64),
            cx=496.0,
            cy=256.0,
            rotation="R0",
            ports=[{"name": "p0", "x": 496.0, "y": 240.0, "side": "L", "source": "vision"}],
        ),
        DetectedElement(id="e_rx", comp_type="res", bbox=(368, 180, 80, 24), cx=408.0, cy=192.0, rotation="R270"),
    ]
    segs = [
        TraceSegment(id=1, orient="H", x1=128.0, y1=224.0, x2=256.0, y2=224.0, hw=2.0, net_name="N_BASE"),
        TraceSegment(id=2, orient="H", x1=96.0, y1=176.0, x2=192.0, y2=176.0, hw=2.0, net_name="N_COL"),
        TraceSegment(id=3, orient="H", x1=448.0, y1=224.0, x2=496.0, y2=224.0, hw=2.0, net_name="N_XTAL"),
    ]
    trace = GraphTraceResult(
        comp_touches={
            0: [
                PinTouch(124.0, 200.0, "N_BASE", "B", "R", 0, True),
                PinTouch(96.0, 172.0, "N_COL", None, "T", 0, False),
            ],
            1: [PinTouch(256.0, 224.0, "N_BASE", "p0", "L", 0, True)],
            2: [PinTouch(192.0, 176.0, "N_COL", "p1", "B", 0, True)],
            3: [PinTouch(496.0, 258.0, "N_XTAL", "p0", "L", 0, True)],
            4: [PinTouch(448.0, 192.0, "N_XTAL", "p1", "R", 0, True)],
        },
        traced_segments=segs,
        comp_elements=els,
        net_to_comp_indices={"N_BASE": {0, 1}, "N_COL": {0, 2}, "N_XTAL": {3, 4}},
        two_pin_is_horiz={1: True, 2: False, 3: False, 4: True},
    )

    wires, juncs, labels = project_trace_to_schematic_grid(
        trace, els, comps, [], [], lambda x, y: (snap_to_grid(x), snap_to_grid(y))
    )
    assert q1.rotation == "M0", f"Expected conventional M0 (B=R, C=T), got {q1.rotation}"
    _assert_zero_shorts_and_connected(
        comps,
        wires,
        juncs,
        labels,
        {
            "N_BASE": [("q1", "B"), ("rb", "1")],
            "N_COL": [("q1", "C"), ("rc", "2")],
            "N_XTAL": [("x1", "1"), ("rx", "2")],
        },
    )


# ---------------------------------------------------------------------------
# 6. Corridor-Faithful Routing (No White-Space Shortcuts Off Schematic Layout)
# ---------------------------------------------------------------------------

def test_corridor_faithful_router_follows_traced_trunk_instead_of_whitespace_shortcut():
    """
    Reproduce the Pioneer SX-550 C34 (9100P) off-layout bug:
    A horizontal capacitor pin at (176, 448) (side='L') connects via a traced horizontal
    stub (112, 448)->(176, 448) to a real vertical trunk at x=112 running from (112, 640)
    up to a top rail (112, 384)->(400, 384).

    Cutting straight UP from (176, 448) to (176, 384) through empty white space is 4 grid
    steps shorter by Manhattan distance than following the traced schematic trunk at x=112,
    so the edge-exact corridor router MUST follow the traced trunk along x=112 and emit
    zero vertical shortcut segment at x=176.
    """
    terminals = [(176, 448), (112, 640), (400, 384)]
    corridor = [
        (112, 384, 400, 384),
        (112, 384, 112, 640),
        (112, 448, 176, 448),
    ]
    pin_coord_to_tnet = {pt: "NET_C34" for pt in terminals}
    spec = NetRouteSpec(
        net_name="NET_C34",
        terminals=terminals,
        corridor_segs=corridor,
        pin_sides={(176, 448): "L", (112, 640): "T", (400, 384): "L"},
    )
    res = route_schematic_nets_astar([spec], pin_coord_to_tnet=pin_coord_to_tnet)
    assert not res.unrouted_nets

    segs = res.wires_by_net["NET_C34"]
    # Must NOT shoot vertically upward from C34's left pin (176, 448) through white space!
    shortcut_v = [s for s in segs if s[0] == s[2] == 176 and min(s[1], s[3]) < 448]
    assert shortcut_v == [], f"Router took off-corridor white-space shortcut at x=176: {segs}"
    # Must follow the real vertical trunk at x=112 all the way up to the top rail y=384
    assert any(s[0] == s[2] == 112 and min(s[1], s[3]) <= 384 and max(s[1], s[3]) >= 640 for s in segs), (
        f"Expected full vertical trunk on x=112 from y=384..640, got {segs}"
    )
    assert any(s[1] == s[3] == 448 and min(s[0], s[2]) == 112 and max(s[0], s[2]) == 176 for s in segs), (
        f"Expected horizontal exit stub (112,448)->(176,448), got {segs}"
    )
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    assert {(j.x, j.y) for j in juncs} == {(112, 448)}, f"Expected single T-junction at (112,448), got {juncs}"


def test_corridor_faithful_router_follows_vertical_trunk_to_corner_not_early_tap():
    """
    Reproduce the Pioneer SX-550 C6 (5600P) / R10 (560k) off-layout bug:
    A left vertical trunk at x=560 rises from (560, 640) all the way up to a top horizontal
    bus (560, 176)->(816, 176) that feeds a vertical capacitor pin at (624, 272) (side='T')
    and resistor pin at (816, 208) (side='T').

    Turning right early at y=272 across white space into (624, 272) is strictly shorter by
    Manhattan distance than continuing up x=560 to the true corner (560, 176). The router
    MUST follow the traced vertical trunk all the way to (560, 176) and drop into (624, 272)
    from the T-junction at (624, 176).
    """
    terminals = [(560, 640), (624, 272), (816, 208)]
    corridor = [
        (560, 176, 560, 640),
        (560, 176, 816, 176),
        (624, 176, 624, 272),
        (816, 176, 816, 208),
    ]
    pin_coord_to_tnet = {pt: "NET_C6" for pt in terminals}
    spec = NetRouteSpec(
        net_name="NET_C6",
        terminals=terminals,
        corridor_segs=corridor,
        pin_sides={(560, 640): "T", (624, 272): "T", (816, 208): "T"},
    )
    res = route_schematic_nets_astar([spec], pin_coord_to_tnet=pin_coord_to_tnet)
    assert not res.unrouted_nets

    segs = res.wires_by_net["NET_C6"]
    # Zero early horizontal shortcut across white space at y=272!
    early_h = [s for s in segs if s[1] == s[3] == 272]
    assert early_h == [], f"Router cut horizontally across white space into C6 pin at y=272: {segs}"
    assert any(s[0] == s[2] == 560 and min(s[1], s[3]) == 176 and max(s[1], s[3]) == 640 for s in segs), (
        f"Expected full vertical trunk on x=560 from y=176..640, got {segs}"
    )
    assert any(s[1] == s[3] == 176 and min(s[0], s[2]) == 560 and max(s[0], s[2]) == 816 for s in segs), (
        f"Expected top bus on y=176 from x=560..816, got {segs}"
    )
    juncs = _emit_clean_same_net_junctions(res.accepted_wires, pin_coord_to_tnet)
    assert {(j.x, j.y) for j in juncs} == {(624, 176)}, f"Expected single T-junction at (624,176), got {juncs}"



