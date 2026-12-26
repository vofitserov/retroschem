"""Tests for side-exiting IF/transformer coil tracing, tapped-coil pin binding, and orphan label suppression."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.layout.labels import _LabelEmitter, _label_floating_custom_pins
from backend.recognition.layout.pin_binding import _assign_axial_plus_side_pins
from backend.recognition.layout.placement import _ProjectedPinIndex
from backend.recognition.wires.profiles import get_element_wire_profile
from backend.recognition.wires.schema import PinTouch, WireCostField, _TraceEnv, _VISION_PIN_TO_LTSPICE
from backend.recognition.wires.terminal_seeding import (
    _port_probe_directions,
    _probe_best_port_direction,
    _probe_port_exit_cells,
)


def test_coil_end_pin_probe_directions_include_sideways_exits() -> None:
    """Vertical and horizontal coil end pins must probe both axially and sideways (nearest wall first)."""
    v_coil = Element(
        id="L1",
        comp_type="ind",
        bbox=(115, 386, 54, 169),
        cx=142.0,
        cy=470.5,
        rotation="R0",
        pins=[
            Pin(name="p0", x=131.0, y=396.0, side="T", source="vision"),
            Pin(name="p1", x=132.0, y=549.0, side="B", source="vision"),
        ],
    )
    prof = get_element_wire_profile(v_coil)
    dirs_top = _port_probe_directions(v_coil, v_coil.pins[0], False, None, prof)
    assert (0.0, -1.0) in dirs_top
    assert (-1.0, 0.0) in dirs_top
    assert (1.0, 0.0) in dirs_top
    # p0.x=131 <= cx=142 -> LEFT must be tried before RIGHT
    assert dirs_top.index((-1.0, 0.0)) < dirs_top.index((1.0, 0.0))

    h_coil = Element(
        id="L2",
        comp_type="ind",
        bbox=(610, 187, 114, 48),
        cx=667.0,
        cy=211.0,
        rotation="R270",
        pins=[
            Pin(name="p0", x=604.0, y=228.0, side="L", source="vision"),
            Pin(name="p1", x=721.0, y=223.0, side="R", source="vision"),
        ],
    )
    dirs_left = _port_probe_directions(h_coil, h_coil.pins[0], False, None, prof)
    assert (-1.0, 0.0) in dirs_left
    assert (0.0, 1.0) in dirs_left
    assert (0.0, -1.0) in dirs_left
    # p0.y=228 > cy=211 -> DOWN must be tried before UP
    assert dirs_left.index((0.0, 1.0)) < dirs_left.index((0.0, -1.0))


def test_tapped_coil_never_shorts_missing_end_pin_to_tap_net() -> None:
    """When a tapped coil only has TAP and bottom touches (missing top touch), top pin 1 must NOT short to TAP."""
    coil = Element(
        id="T04_P",
        comp_type="ind",
        bbox=(115, 386, 54, 169),
        cx=142.0,
        cy=470.5,
        rotation="R0",
        pins=[
            Pin(name="p0", x=131.0, y=396.0, side="T", source="vision"),
            Pin(name="p1", x=132.0, y=549.0, side="B", source="vision"),
            Pin(name="tap", x=122.7, y=493.6, side="L", lead_exit_dir="L", source="vision"),
        ],
    )
    wpins = [
        {"name": "1", "x": 176, "y": 464},
        {"name": "2", "x": 176, "y": 544},
        {"name": "TAP", "x": 144, "y": 512},
    ]
    # Simulate missing top wire: only center tap (rim hit, port_name=None) and bottom end exist
    touches = [
        PinTouch(x=111.5, y=483.5, net_name="EXT_B1", port_name=None, from_keypoint=False),
        PinTouch(x=111.5, y=551.0, net_name="N010", port_name=None, from_keypoint=False),
    ]
    assigned = _assign_axial_plus_side_pins(
        coil, wpins, touches, ("TAP",), _VISION_PIN_TO_LTSPICE["ind"]
    )
    assert assigned.get("TAP") == "EXT_B1"
    assert assigned.get("2") == "N010"
    assert assigned.get("1") != "EXT_B1"


def test_label_floating_custom_pins_skips_orphan_degree1_anonymous_net() -> None:
    """Single-pin unanchored anonymous N### nets on custom pins must not emit orphan NET### tie labels."""
    pins = _ProjectedPinIndex()
    pins.custom_connected_pin_coords[(240, 464)] = "N007"
    pins.tnet_to_pin_coords["N007"] = [(240, 464)]
    pins.pin_coord_to_tnet[(240, 464)] = "N007"

    emitter = _LabelEmitter()
    _label_floating_custom_pins([], {}, 12, pins, emitter)
    assert emitter.labels == []


def test_toshiba_sa304_t04_coils_traced_and_routed_cleanly() -> None:
    """End-to-end regression on Toshiba SA-304 T04 IF transformer: all 6 pins wired, 0 self-shorts, 0 orphan NET flags."""
    tile = Path("training/sources/tiles/images/toshiba_sa304_tr_017.png")
    if not tile.exists():
        pytest.skip("toshiba_sa304_tr_017.png not present")
    from backend.netlist import extract_topology
    from backend.recognition import recognize

    res = recognize(tile.read_bytes())
    sch = res.schematic

    # No orphan synthetic NET### flag should remain on T04
    assert not any(l.name.startswith("NET") for l in sch.labels), f"Orphan NET labels: {sch.labels}"

    topo = extract_topology(sch)
    pin_net = topo.component_pin_nets  # comp_id -> {pin_name: net_name}
    t04_coils = [
        c for c in sch.components
        if c.type in ("ind", "ind_tapped") and c.source_bbox and c.source_bbox[0] < 300 and 350 <= c.source_bbox[1] <= 450
    ]
    assert len(t04_coils) == 2
    t04_coils.sort(key=lambda c: c.source_bbox[0])
    pri, sec = t04_coils[0], t04_coils[1]

    pri_nets = pin_net.get(pri.id, {})
    sec_nets = pin_net.get(sec.id, {})
    # Primary (3 pins: 1, 2, TAP) must have 3 distinct connected nets (no top-to-TAP short!)
    assert len(pri_nets) == 3 and len(set(pri_nets.values())) == 3, f"Bad primary nets: {pri_nets}"
    # Secondary (3 pins: 1, 2, TAP) must have 3 distinct connected nets
    assert len(sec_nets) == 3 and len(set(sec_nets.values())) == 3, f"Bad secondary nets: {sec_nets}"

    # Secondary top pin must connect to D10 anode, and bottom pin to D11 cathode
    by_ref = {c.refdes: c for c in sch.components if c.refdes}
    d10_a = pin_net[by_ref["D10"].id]["A"]
    d11_k = pin_net[by_ref["D11"].id]["K"]
    assert d10_a in sec_nets.values(), f"T04 secondary not connected to D10.A ({d10_a}): {sec_nets}"
    assert d11_k in sec_nets.values(), f"T04 secondary not connected to D11.K ({d11_k}): {sec_nets}"


@pytest.mark.parametrize(
    ("tile_rel", "ref_target"),
    [
        ("training/sources/tiles/images/toshiba_sa400_tr_007.png", "L101"),
        ("training/sources/tiles/images/toshiba_sa400_tr_011.png", "L701"),
    ],
)
def test_coupled_coils_with_separate_gnds_not_bridged_by_inter_winding_wire(
    tile_rel: str,
    ref_target: str,
) -> None:
    """Real tiles L101 & L701: separate GND drops on coupled windings must not spawn a bridging horizontal wire."""
    from pathlib import Path
    from backend.netlist import extract_topology
    from backend.recognition.pipeline import recognize
    from backend.vintage_library import get_world_pins

    tile_path = Path(tile_rel)
    if not tile_path.exists():
        pytest.skip(f"Real coil tile fixture missing: {tile_rel}")

    sch = recognize(tile_path.read_bytes(), filename=tile_path.name).schematic
    anchor = next((c for c in sch.components if c.type in ("ind", "ind_tapped") and c.refdes == ref_target), None)
    assert anchor is not None, f"Could not find {ref_target} in {tile_path.name}"
    mg_id = (anchor.annotations or {}).get("magnetic_group_id")
    assert mg_id, f"{ref_target} missing magnetic_group_id"
    members = [
        c for c in sch.components
        if c.type in ("ind", "ind_tapped") and (c.annotations or {}).get("magnetic_group_id") == mg_id
    ]
    assert len(members) == 2

    pin_coords = [
        (int(p["x"]), int(p["y"]))
        for c in members
        for p in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins)
    ]
    col_xs = sorted({x for x, _ in pin_coords})
    assert len(col_xs) == 2
    x_lo, x_hi = col_xs
    y_bot = max(y for _, y in pin_coords)

    # No horizontal wire may span between the left and right windings across their bottom gap.
    for w in sch.wires:
        if w.y1 == w.y2 and (y_bot - 16) <= w.y1 <= (y_bot + 32):
            wx0, wx1 = sorted((w.x1, w.x2))
            assert not (wx0 <= x_lo and wx1 >= x_hi), (
                f"{ref_target} windings bridged by unwanted wire ({w.x1},{w.y1})->({w.x2},{w.y2})"
            )

    # Both windings still remain electrically grounded via their own separate GND symbols.
    topo = extract_topology(sch)
    for c in members:
        cnets = set(topo.component_pin_nets.get(c.id, {}).values())
        assert "0" in cnets, f"{ref_target} member {c.id} lost ground net: {cnets}"


def test_sideways_coil_probe_skips_interior_sweep_and_never_bridges_air_gap() -> None:
    """Sideways coil end probes must exit the side wall before sweeping and never bridge empty coil air gaps."""
    h, w, stride = 180, 180, 3
    lh, lw = h // stride, w // stride

    # Two side-by-side vertical coils separated by a 2-px empty air core (x=54..56).
    pri = Element(
        id="L_pri",
        comp_type="ind",
        bbox=(10, 20, 44, 120),  # x in [10..54], y in [20..140]
        cx=32.0,
        cy=80.0,
        rotation="R0",
        pins=[
            Pin(name="p0", x=32.0, y=26.0, side="T", source="vision"),
            Pin(name="p1", x=32.0, y=134.0, side="B", source="vision"),
        ],
    )
    sec = Element(
        id="L_sec",
        comp_type="ind",
        bbox=(57, 20, 44, 120),  # x in [57..101], y in [20..140]
        cx=79.0,
        cy=80.0,
        rotation="R180",
        pins=[
            Pin(name="p0", x=86.0, y=132.0, side="B", source="vision"),
            Pin(name="p1", x=86.0, y=26.0, side="T", source="vision"),
        ],
    )

    comp_owner = np.full((h, w), -1, dtype=np.int32)
    comp_owner[20:141, 10:55] = 0
    comp_owner[20:141, 57:102] = 1
    comp_body_mask = (comp_owner >= 0).astype(np.uint8) * 255

    ink_px = np.zeros((h, w), dtype=np.float32)
    # Winding ink inside own body (makes saw_ink_on_ray=True while stepping inside body)
    ink_px[25:138, 12:52] = 1.0
    ink_px[25:138, 60:99] = 1.0
    # Stray bottom-edge speck below sec (x=94..97, y=143..145) — would trap an interior sweep
    ink_px[143:146, 94:98] = 1.0
    # True continuing horizontal wire exiting sec's right wall (x=103..145, y=137..140)
    ink_px[137:141, 103:146] = 1.0
    solid_bin = (ink_px >= 0.35).astype(np.uint8) * 255

    ink_support = np.zeros((lh, lw), dtype=np.float32)
    comp_body_lat = np.zeros((lh, lw), dtype=np.bool_)
    for r in range(lh):
        for c in range(lw):
            y0, y1 = r * stride, (r + 1) * stride
            x0, x1 = c * stride, (c + 1) * stride
            if np.all(comp_owner[y0:y1, x0:x1] >= 0):
                comp_body_lat[r, c] = True
            ink_support[r, c] = float(np.mean(ink_px[y0:y1, x0:x1] >= 0.35))

    cost_h = np.where(ink_support >= 0.25, 1.0, 200.0).astype(np.float32)
    cost_v = np.where(ink_support >= 0.25, 1.0, 200.0).astype(np.float32)
    cost_d = np.full((lh, lw), 200.0, dtype=np.float32)
    zeros_f = np.zeros((lh, lw), dtype=np.float32)
    zeros_b = np.zeros((lh, lw), dtype=np.bool_)
    zeros_px_b = np.zeros((h, w), dtype=np.bool_)

    cf = WireCostField(
        cost_h=cost_h,
        cost_v=cost_v,
        cost_d=cost_d,
        p_junc=zeros_f,
        p_cross=zeros_f,
        ink_support=ink_support,
        text_mask_lat=zeros_b,
        comp_body_lat=comp_body_lat,
        origin_hw=(h, w),
        stride=stride,
        solid_bin=solid_bin,
        ink_px=ink_px,
    )
    env = _TraceEnv(
        cf=cf,
        comp_owner=comp_owner,
        comp_body_mask=comp_body_mask,
        solid_bin=solid_bin,
        raw_solid_bin=solid_bin,
        ink_px=ink_px,
        text_box_px=zeros_px_b,
        blocked_px=zeros_px_b,
        blocked_lat=zeros_b,
        no_sw=zeros_b,
        stroke_w=3.0,
        comp_elements=[pri, sec],
    )
    min_hv = np.minimum(cost_h, cost_v)

    # 1. Direct probe LEFT from sec across the 2-px empty air core must NOT produce a direct_hit onto pri.
    _, left_hit, _, _ = _probe_port_exit_cells(
        86.0, 132.0, -1.0, 0.0, 45, 12, 1, env, min_hv, skip_sweep_inside_own=True
    )
    assert left_hit is None, f"Air-core coil probe must not bridge across empty gap: {left_hit}"

    # 2. Best-direction probe for sec.p0 must exit RIGHT onto the real wire (x>=103), with zero direct_hit.
    prof = get_element_wire_profile(sec)
    uniq_dirs = _port_probe_directions(sec, sec.pins[0], False, None, prof)
    best_cells, best_hit, _, best_dir, _, best_cont = _probe_best_port_direction(
        1, sec, sec.pins[0], prof, uniq_dirs, 20, 4, env, min_hv
    )
    assert best_hit is None, f"Winning direction must not inherit losing direct_hit: {best_hit}"
    assert best_dir == (1.0, 0.0), f"Expected sideways right exit, got {best_dir}"
    assert best_cont >= 5, f"Expected continuing right wire run >= 5, got {best_cont}"
    assert any(c * stride >= 102 for _, c in best_cells), f"Seeds did not clear right wall: {best_cells}"

    # 3. Even when the losing direction hits a non-coil neighbor (so left_hit is non-None),
    # _probe_best_port_direction must never poach that losing hit onto the winning direction.
    non_coil_neighbor = Element(
        id="C_adj",
        comp_type="cap",
        bbox=pri.bbox,
        cx=pri.cx,
        cy=pri.cy,
        rotation="R0",
        pins=pri.pins,
    )
    env_mixed = _TraceEnv(
        cf=cf,
        comp_owner=comp_owner,
        comp_body_mask=comp_body_mask,
        solid_bin=solid_bin,
        raw_solid_bin=solid_bin,
        ink_px=ink_px,
        text_box_px=zeros_px_b,
        blocked_px=zeros_px_b,
        blocked_lat=zeros_b,
        no_sw=zeros_b,
        stroke_w=3.0,
        comp_elements=[non_coil_neighbor, sec],
    )
    _, mixed_left_hit, _, _ = _probe_port_exit_cells(
        86.0, 132.0, -1.0, 0.0, 45, 12, 1, env_mixed, min_hv, skip_sweep_inside_own=True
    )
    assert mixed_left_hit is not None and mixed_left_hit[0] == 0
    _, mixed_best_hit, _, mixed_best_dir, _, _ = _probe_best_port_direction(
        1, sec, sec.pins[0], prof, uniq_dirs, 20, 4, env_mixed, min_hv
    )
    assert mixed_best_dir == (1.0, 0.0)
    assert mixed_best_hit is None, f"Losing direction hit was poached onto winning direction: {mixed_best_hit}"


def test_pioneer_sx626_t6_coupled_lc_tank_coils_not_shorted() -> None:
    """Real tile Pioneer SX-626 T6: coupled primary/secondary LC-tank windings stay isolated and wire cleanly."""
    from backend.netlist import extract_topology
    from backend.recognition.pipeline import recognize
    from backend.vintage_library import get_world_pins

    tile = Path("training/sources/tiles/images/pioneer_sx626_val_006_ic.png")
    if not tile.exists():
        pytest.skip("pioneer_sx626_val_006_ic.png not present")

    sch = recognize(tile.read_bytes(), filename=tile.name).schematic
    topo = extract_topology(sch)
    pin_net = topo.component_pin_nets

    t6_coils = [
        c
        for c in sch.components
        if c.type in ("ind", "ind_tapped")
        and c.source_bbox
        and 1500 <= c.source_bbox[0] <= 1620
        and 320 <= c.source_bbox[1] <= 400
    ]
    assert len(t6_coils) == 2, f"Expected 2 coupled T6 coils, found {t6_coils}"
    t6_coils.sort(key=lambda c: c.source_bbox[0])
    pri, sec = t6_coils

    assert (pri.annotations or {}).get("magnetic_group_id") == (sec.annotations or {}).get("magnetic_group_id")
    pri_nets = set(pin_net.get(pri.id, {}).values())
    sec_nets = set(pin_net.get(sec.id, {}).values())
    assert len(pri_nets) == 2, f"Primary winding pins shorted or disconnected: {pin_net.get(pri.id)}"
    assert len(sec_nets) == 2, f"Secondary winding pins shorted or disconnected: {pin_net.get(sec.id)}"
    assert pri_nets.isdisjoint(sec_nets), f"T6 windings shorted across air core: pri={pri_nets}, sec={sec_nets}"

    # Verify each winding shares its LC-tank nets with its side resistor (R23 left, R25 right)
    by_ref = {c.refdes: c for c in sch.components if c.refdes}
    assert pri_nets == set(pin_net[by_ref["R23"].id].values()), f"Primary nets {pri_nets} != R23 nets"
    assert sec_nets == set(pin_net[by_ref["R25"].id].values()), f"Secondary nets {sec_nets} != R25 nets"

    # Verify no horizontal wire bridges the air gap between primary and secondary columns
    pri_xs = {int(p["x"]) for p in get_world_pins(pri.type, pri.x, pri.y, pri.rotation, custom_pins=pri.custom_pins)}
    sec_xs = {int(p["x"]) for p in get_world_pins(sec.type, sec.x, sec.y, sec.rotation, custom_pins=sec.custom_pins)}
    pri_ys = [int(p["y"]) for p in get_world_pins(pri.type, pri.x, pri.y, pri.rotation, custom_pins=pri.custom_pins)]
    x_lo, x_hi = min(pri_xs), max(sec_xs)
    y_min, y_max = min(pri_ys), max(pri_ys)
    for w in sch.wires:
        if w.y1 == w.y2 and (y_min - 16) <= w.y1 <= (y_max + 32):
            wx0, wx1 = sorted((w.x1, w.x2))
            assert not (wx0 <= x_lo and wx1 >= x_hi), (
                f"T6 windings bridged by unwanted wire ({w.x1},{w.y1})->({w.x2},{w.y2})"
            )

