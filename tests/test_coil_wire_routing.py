"""Tests for side-exiting IF/transformer coil tracing, tapped-coil pin binding, and orphan label suppression."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.layout.labels import _LabelEmitter, _label_floating_custom_pins
from backend.recognition.layout.pin_binding import _assign_axial_plus_side_pins
from backend.recognition.layout.placement import _ProjectedPinIndex
from backend.recognition.wires.profiles import get_element_wire_profile
from backend.recognition.wires.schema import PinTouch, _VISION_PIN_TO_LTSPICE
from backend.recognition.wires.terminal_seeding import _port_probe_directions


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

