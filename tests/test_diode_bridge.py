"""Tests for diagonal diode bridge tracing (Stages 3 & 5) and canonical planar layout (Stage 6)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from backend.models import ComponentModel
from backend.recognition.core.types import Element, Pin
from backend.recognition.layout.diode_bridge import find_diode_bridges, layout_diode_bridges
from backend.recognition.layout.placement import _separate_overlapping_2pin_bodies
from backend.recognition.verifiers.diode import reconcile_diodes_and_polcaps_pixel
from backend.recognition.wires.body_masks import (
    _build_component_body_masks,
    _build_diag_zone_mask,
    _is_diagonal_element,
)
from backend.recognition.wires.schema import GraphTraceResult
from backend.vintage_library import get_world_pins, snap_to_grid


def _make_elem(
    eid: str,
    comp_type: str,
    cx: float,
    cy: float,
    bw: int,
    bh: int,
    pins: list[tuple[str, float, float]],
    rotation: str = "R0",
) -> Element:
    bx = int(round(cx - bw / 2))
    by = int(round(cy - bh / 2))
    return Element(
        id=eid,
        comp_type=comp_type,
        bbox=(bx, by, bw, bh),
        cx=cx,
        cy=cy,
        rotation=rotation,
        pins=[Pin(name=nm, x=px, y=py, source="vision") for nm, px, py in pins],
    )


def _make_comp(cid: str, refdes: str, ctype: str, x: int, y: int, rot: str = "R0") -> ComponentModel:
    return ComponentModel(id=cid, refdes=refdes, type=ctype, x=x, y=y, rotation=rot)


def _px_to_sch(px: float, py: float) -> tuple[int, int]:
    return (int(snap_to_grid(px * 0.8)), int(snap_to_grid(py * 0.8)))


def test_stage3_diagonal_diode_skips_orthogonal_polcap_verdict() -> None:
    """Diagonal 45-degree bridge diodes must be marked diagonal_bridge_diode without false polcap verdicts."""
    binary = np.zeros((160, 160), dtype=np.uint8)
    el = _make_elem(
        "d1",
        "diode",
        80.0,
        80.0,
        46,
        46,
        [("anode", 95.0, 65.0), ("cathode", 65.0, 95.0)],
    )
    reconcile_diodes_and_polcaps_pixel(binary, [el])
    assert el.polarity is not None
    assert el.polarity.diagonal_bridge_diode is True
    assert el.polarity.pixel_diode_verdict is None


def test_stage5_diagonal_rotated_body_mask_and_cluster_diag_zone() -> None:
    """Diagonal diodes/caps get tight rotated masks leaving corners open, and bridge clusters expand diag_zone."""
    solid = np.zeros((320, 320), dtype=np.uint8)
    d_tl = _make_elem("d3", "diode", 100, 100, 46, 46, [("anode", 115, 85), ("cathode", 85, 115)])
    d_tr = _make_elem("d2", "diode", 200, 100, 46, 46, [("anode", 215, 115), ("cathode", 185, 85)])
    c_tl = _make_elem("c3", "cap", 125, 125, 44, 44, [("p0", 114, 136), ("p1", 136, 114)])

    assert _is_diagonal_element(d_tl)
    assert _is_diagonal_element(c_tl)

    _, el_masks, _ = _build_component_body_masks(320, 320, [d_tl, d_tr, c_tl], [], solid, stroke_w=2.5)
    # Tight rotated mask for c_tl must cover significantly less area than its 44x44 axis-aligned bbox (1936 px)
    c_dense = el_masks[2].to_dense()
    assert 0 < int(np.count_nonzero(c_dense)) < 1200
    # Top-left and bottom-right empty corners of c_tl's axis-aligned bbox must remain unmasked
    assert c_dense[c_tl.bbox[1] + 1, c_tl.bbox[0] + 1] == 0
    assert c_dense[c_tl.bbox[1] + c_tl.bbox[3] - 2, c_tl.bbox[0] + c_tl.bbox[2] - 2] == 0

    # Cluster diag_zone_lat must cover the midpoint between d_tl and d_tr (the top diamond vertex)
    zone = _build_diag_zone_mask(320, 320, [d_tl, d_tr, c_tl], stride=3, lh=107, lw=107)
    assert bool(zone[int(70 // 3), int(150 // 3)]) is True


def test_stage6_horizontal_dc_bridge_with_snubber_caps() -> None:
    """Horizontal-DC diamond bridge + 4 snubber caps lays out into a uniform planar 2x2 R90/R270 grid."""
    els = [
        _make_elem("d3", "diode", 686, 636, 47, 52, [("anode", 695, 623), ("cathode", 679, 649)], "R0"),
        _make_elem("d2", "diode", 795, 635, 48, 51, [("anode", 805, 648), ("cathode", 790, 623)], "R180"),
        _make_elem("d5", "diode", 689, 746, 50, 45, [("anode", 704, 757), ("cathode", 679, 738)], "R90"),
        _make_elem("d4", "diode", 796, 744, 59, 58, [("anode", 812, 740), ("cathode", 786, 753)], "R90"),
        _make_elem("c3", "cap", 715, 670, 47, 42, [("p0", 705, 678), ("p1", 725, 662)], "R270"),
        _make_elem("c2", "cap", 763, 665, 42, 45, [("p0", 746, 658), ("p1", 765, 675)], "R270"),
        _make_elem("c5", "cap", 714, 717, 40, 43, [("p0", 702, 705), ("p1", 721, 729)], "R0"),
        _make_elem("c4", "cap", 769, 717, 44, 45, [("p0", 758, 721), ("p1", 784, 716)], "R270"),
    ]
    comps = [
        _make_comp("c1", "D3", "diode", 544, 512, "R0"),
        _make_comp("c2", "D2", "diode", 640, 512, "R180"),
        _make_comp("c3", "D5", "diode", 544, 592, "R90"),
        _make_comp("c4", "D4", "diode", 640, 592, "R90"),
        _make_comp("c5", "C3", "cap", 560, 544, "R270"),
        _make_comp("c6", "C2", "cap", 608, 544, "R270"),
        _make_comp("c7", "C5", "cap", 560, 576, "R0"),
        _make_comp("c8", "C4", "cap", 608, 576, "R270"),
    ]
    pin_nets = {
        "c1": {"A": "AC_TOP", "K": "DC_POS"},
        "c2": {"A": "DC_NEG", "K": "AC_TOP"},
        "c3": {"A": "AC_BOT", "K": "DC_POS"},
        "c4": {"A": "DC_NEG", "K": "AC_BOT"},
        "c5": {"1": "AC_TOP", "2": "DC_POS"},
        "c6": {"1": "DC_NEG", "2": "AC_TOP"},
        "c7": {"1": "DC_POS", "2": "AC_BOT"},
        "c8": {"1": "AC_BOT", "2": "DC_NEG"},
    }
    trace = GraphTraceResult()
    locked = layout_diode_bridges(trace, els, comps, pin_nets, {}, _px_to_sch)
    assert locked == set(range(8))

    # All 4 diodes must point LEFT (R90: K on left = DC_POS, A on right) and all 4 caps horizontal (R270)
    assert [c.rotation for c in comps[:4]] == ["R90", "R90", "R90", "R90"]
    assert [c.rotation for c in comps[4:]] == ["R270", "R270", "R270", "R270"]

    # Verify exact planar alignment: D3.A == D2.K (AC_TOP), D5.A == D4.K (AC_BOT),
    # C3 above D3 with matching net order ("1" on left DC_POS, "2" on right AC_TOP)
    wp = {c.refdes: {p["name"]: (p["x"], p["y"]) for p in get_world_pins(c.type, c.x, c.y, c.rotation)} for c in comps}
    assert wp["D3"]["A"] == wp["D2"]["K"]
    assert wp["D5"]["A"] == wp["D4"]["K"]
    assert wp["D3"]["K"][0] == wp["D5"]["K"][0] == wp["C3"]["1"][0] == wp["C5"]["1"][0]
    assert wp["D2"]["A"][0] == wp["D4"]["A"][0] == wp["C2"]["2"][0] == wp["C4"]["2"][0]
    assert wp["C3"]["1"][1] < wp["D3"]["K"][1] < wp["D5"]["K"][1] < wp["C5"]["1"][1]
    assert pin_nets["c5"] == {"1": "DC_POS", "2": "AC_TOP"}
    assert pin_nets["c6"] == {"1": "AC_TOP", "2": "DC_NEG"}
    assert pin_nets["c7"] == {"1": "DC_POS", "2": "AC_BOT"}
    assert pin_nets["c8"] == {"1": "AC_BOT", "2": "DC_NEG"}


def test_stage6_vertical_dc_bridge_orientation() -> None:
    """Vertical-DC diamond bridge (DC+ top, DC- bottom, AC left/right) aligns all 4 diodes vertically (R180)."""
    els = [
        _make_elem("d1", "diode", 100, 100, 46, 46, [("anode", 85, 115), ("cathode", 115, 85)], "R270"),
        _make_elem("d2", "diode", 200, 100, 46, 46, [("anode", 215, 115), ("cathode", 185, 85)], "R90"),
        _make_elem("d3", "diode", 100, 200, 46, 46, [("anode", 115, 215), ("cathode", 85, 185)], "R90"),
        _make_elem("d4", "diode", 200, 200, 46, 46, [("anode", 185, 215), ("cathode", 215, 185)], "R270"),
    ]
    comps = [_make_comp(f"c{i+1}", f"D{i+1}", "diode", 100, 100, "R0") for i in range(4)]
    pin_nets = {
        "c1": {"A": "AC_L", "K": "DC_POS"},
        "c2": {"A": "AC_R", "K": "DC_POS"},
        "c3": {"A": "DC_NEG", "K": "AC_L"},
        "c4": {"A": "DC_NEG", "K": "AC_R"},
    }
    locked = layout_diode_bridges(GraphTraceResult(), els, comps, pin_nets, {}, _px_to_sch)
    assert locked == {0, 1, 2, 3}
    assert [c.rotation for c in comps] == ["R180", "R180", "R180", "R180"]
    wp = {c.refdes: {p["name"]: (p["x"], p["y"]) for p in get_world_pins(c.type, c.x, c.y, c.rotation)} for c in comps}
    assert wp["D1"]["A"] == wp["D3"]["K"]  # AC_L middle-left junction
    assert wp["D2"]["A"] == wp["D4"]["K"]  # AC_R middle-right junction
    assert wp["D1"]["K"][1] == wp["D2"]["K"][1]  # DC_POS top rail
    assert wp["D3"]["A"][1] == wp["D4"]["A"][1]  # DC_NEG bottom rail


def test_stage6_clean_orthogonal_bridge_left_untouched() -> None:
    """A bridge already drawn cleanly orthogonally without overlaps is skipped by find_diode_bridges."""
    els = [
        _make_elem("d1", "diode", 100, 100, 44, 24, [("anode", 120, 100), ("cathode", 80, 100)], "R90"),
        _make_elem("d2", "diode", 200, 100, 44, 24, [("anode", 220, 100), ("cathode", 180, 100)], "R90"),
        _make_elem("d3", "diode", 100, 180, 44, 24, [("anode", 120, 180), ("cathode", 80, 180)], "R90"),
        _make_elem("d4", "diode", 200, 180, 44, 24, [("anode", 220, 180), ("cathode", 180, 180)], "R90"),
    ]
    comps = [
        _make_comp("c1", "D1", "diode", 160, 80, "R90"),
        _make_comp("c2", "D2", "diode", 256, 80, "R90"),
        _make_comp("c3", "D3", "diode", 160, 160, "R90"),
        _make_comp("c4", "D4", "diode", 256, 160, "R90"),
    ]
    pin_nets = {
        "c1": {"A": "AC1", "K": "DC+"},
        "c2": {"A": "DC-", "K": "AC1"},
        "c3": {"A": "AC2", "K": "DC+"},
        "c4": {"A": "DC-", "K": "AC2"},
    }
    assert find_diode_bridges(els, comps, pin_nets) == []


def test_perpendicular_2pin_overlap_separation() -> None:
    """Perpendicular crossing 2-pin parts (horizontal crossing vertical) are separated cleanly."""
    ch = _make_comp("c1", "C1", "cap", 96, 128, "R270")  # pins (96, 112) -- (160, 112)
    cv = _make_comp("c2", "D1", "diode", 112, 80, "R0")  # pins (128, 80) -- (128, 144)
    pin_nets = {"c1": {"1": "N1", "2": "N2"}, "c2": {"A": "N3", "K": "N4"}}
    _separate_overlapping_2pin_bodies([ch, cv], pin_nets)
    wph = get_world_pins(ch.type, ch.x, ch.y, ch.rotation)
    wpv = get_world_pins(cv.type, cv.x, cv.y, cv.rotation)
    hx0, hx1 = sorted((int(wph[0]["x"]), int(wph[1]["x"])))
    hy = int(wph[0]["y"])
    vx = int(wpv[0]["x"])
    vy0, vy1 = sorted((int(wpv[0]["y"]), int(wpv[1]["y"])))
    assert not (hx0 < vx < hx1 and vy0 < hy < vy1)


def test_pioneer_sx750_bridge_end_to_end() -> None:
    """End-to-end regression on Pioneer SX-750 tile: D2-D5 + C2-C5 form a clean planar bridge with 0 floating pins."""
    tile = Path("training/sources/tiles/images/pioneer_sx750_tr_008.png")
    if not tile.exists():
        pytest.skip("pioneer_sx750_tr_008.png not present")
    from backend.erc_validator import run_erc
    from backend.recognition import recognize

    res = recognize(tile.read_bytes())
    sch = res.schematic
    by_ref = {c.refdes: c for c in sch.components if c.refdes}
    for ref in ("D2", "D3", "D4", "D5"):
        assert ref in by_ref, f"Missing bridge diode {ref}"
        assert by_ref[ref].rotation == "R90", f"{ref} expected R90, got {by_ref[ref].rotation}"
    for ref in ("C2", "C3", "C4", "C5"):
        assert ref in by_ref, f"Missing bridge snubber cap {ref}"
        assert by_ref[ref].rotation == "R270", f"{ref} expected R270, got {by_ref[ref].rotation}"

    erc = run_erc(sch)
    floating = [i for i in erc.issues if i.code in ("UNCONNECTED_PIN", "FLOATING_PIN", "SINGLE_PIN_NET")]
    assert not floating, f"Unexpected floating-pin ERC issues: {floating}"
