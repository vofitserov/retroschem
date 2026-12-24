"""
End-to-end & unit tests for First-Class Multi-Pin IC Architecture:
  1. Dynamic per-instance `custom_pins` & `custom_bbox` on `ComponentModel` and
     backwards-compatible `get_world_pins(..., custom_pins=...)` transforms.
  2. Grid-aligned IC geometry builder (`build_grid_aligned_ic_geometry`), minimum pin spacing,
     strict edge placement, and triangular multi-pin op-amp tightening.
  3. Live topology (`extract_topology`), ERC (`run_erc`), intentional NC pin handling,
     and live canvas-reactive SPICE netlist export (`generate_spice_netlist`).
  4. Auto-generated LTspice `.asy` custom symbol files (`export_ltspice_asy_files`),
     mirrored dual-IC disambiguation, bit-for-bit `.asc` coordinate alignment,
     `POST /api/export/asy`, and paid ZIP bundle inclusion without leaking on unpaid upload.
  5. Frontend `symbols.js` & `canvas.js` custom IC pin rendering / snapping checks.
  6. Real vintage schematic end-to-end verification on Pioneer `HA1137` (16-pin, pin 15 NC),
     `HA1138` (16-pin), `HA1156W-P` (14-pin), `TA7136P` (7-pin x2), and Yamaha `LA1240` (16-pin),
     plus verification of wired `wire_repair`, `dotted_outlines_suppressed`, and `external_ports` hooks.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import cv2
import pytest
from fastapi.testclient import TestClient

from backend import main as main_mod
from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.recognition.stages.s1_scan import decode_gif_bytes, rotate_image_ccw
from backend.erc_validator import run_erc
from backend.fullres_previews import FullResAssetCache
from backend.ltspice_asc import (
    export_ltspice_asc,
    export_ltspice_asy_files,
    import_ltspice_asc,
)
from backend.models import (
    CVOptions,
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    WireModel,
)
from backend.netlist import extract_topology, generate_spice_netlist
from backend.storage_payments import SchematicStore
from backend.vector_decomp.ic_geometry import build_grid_aligned_ic_geometry
from backend.vector_decomp.schema import DetectedElement
from backend.vintage_library import (
    get_component_world_bbox,
    get_component_world_pins,
    get_world_pins,
    snap_to_grid,
    transform_point,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
IC_TILES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_ics"
YAMAHA_PATH = REPO_ROOT / "schematics" / "yamaha_cr620.jpg"
SYMBOLS_JS = REPO_ROOT / "frontend" / "js" / "symbols.js"
CANVAS_JS = REPO_ROOT / "frontend" / "js" / "canvas.js"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _point_in_triangle_strict(
    px: float,
    py: float,
    v0: Tuple[float, float],
    v1: Tuple[float, float],
    v2: Tuple[float, float],
    eps: float = 1e-3,
) -> bool:
    """Return True if (px, py) lies strictly inside triangle (v0, v1, v2)."""
    def _sign(ax: float, ay: float, bx: float, by: float) -> float:
        return (px - bx) * (ay - by) - (ax - bx) * (py - by)

    d1 = _sign(v0[0], v0[1], v1[0], v1[1])
    d2 = _sign(v1[0], v1[1], v2[0], v2[1])
    d3 = _sign(v2[0], v2[1], v0[0], v0[1])
    return (d1 > eps and d2 > eps and d3 > eps) or (d1 < -eps and d2 < -eps and d3 < -eps)


def _wire_crosses_triangle_strict_interior(
    w: WireModel,
    v0: Tuple[float, float],
    v1: Tuple[float, float],
    v2: Tuple[float, float],
) -> bool:
    """Return True if an orthogonal wire enters the strict interior of triangle (v0, v1, v2)."""
    x1, y1, x2, y2 = float(w.x1), float(w.y1), float(w.x2), float(w.y2)
    bx0, bx1 = min(v0[0], v1[0], v2[0]), max(v0[0], v1[0], v2[0])
    by0, by1 = min(v0[1], v1[1], v2[1]), max(v0[1], v1[1], v2[1])
    if max(x1, x2) <= bx0 or min(x1, x2) >= bx1 or max(y1, y2) <= by0 or min(y1, y2) >= by1:
        return False
    # Sample along the segment interior (excluding endpoints) on fine 4u steps
    length = max(abs(x2 - x1), abs(y2 - y1))
    steps = max(4, int(length / 4.0))
    for k in range(1, steps):
        t = k / float(steps)
        px = x1 + t * (x2 - x1)
        py = y1 + t * (y2 - y1)
        if _point_in_triangle_strict(px, py, v0, v1, v2, eps=4.0):
            return True
    return False


def _wire_crosses_box_strict_interior(
    w: WireModel, bx0: int, by0: int, bx1: int, by1: int
) -> bool:
    """Return True if an orthogonal wire enters the strict interior (bx0, bx1) x (by0, by1)."""
    x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
    if y1 == y2:
        if not (by0 < y1 < by1):
            return False
        lo, hi = min(x1, x2), max(x1, x2)
        return max(lo, bx0) < min(hi, bx1)
    if x1 == x2:
        if not (bx0 < x1 < bx1):
            return False
        lo, hi = min(y1, y2), max(y1, y2)
        return max(lo, by0) < min(hi, by1)
    return False


def _point_on_any_wire_or_label(
    pt: Tuple[int, int],
    wires: List[WireModel],
    label_pts: Set[Tuple[int, int]],
) -> bool:
    """Return True if (px, py) lies on any WireModel segment or NetLabelModel."""
    px, py = pt
    if pt in label_pts:
        return True
    for w in wires:
        x1, y1, x2, y2 = int(w.x1), int(w.y1), int(w.x2), int(w.y2)
        if y1 == y2 == py and min(x1, x2) <= px <= max(x1, x2):
            return True
        if x1 == x2 == px and min(y1, y2) <= py <= max(y1, y2):
            return True
    return False


def _parse_asy_pins(asy_text: str) -> Tuple[Tuple[int, int, int, int], List[Dict[str, object]]]:
    """Parse RECTANGLE (for DIP ICs) or triangle LINE body bounds (for triangular OpAmps) + PINs."""
    rect = None
    tri_pts: List[Tuple[int, int]] = []
    pins: List[Dict[str, object]] = []
    cur: Dict[str, object] | None = None
    for raw_ln in asy_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("RECTANGLE "):
            parts = ln.split()
            rect = (int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5]))
        elif ln.startswith("LINE Normal ") and len(tri_pts) < 6:
            parts = ln.split()
            tri_pts.append((int(parts[2]), int(parts[3])))
            tri_pts.append((int(parts[4]), int(parts[5])))
        elif ln.startswith("PIN "):
            parts = ln.split()
            cur = {"dx": int(parts[1]), "dy": int(parts[2]), "justify": parts[3]}
            pins.append(cur)
        elif ln.startswith("PINATTR PinName ") and cur is not None:
            cur["name"] = ln.split(None, 2)[2]
        elif ln.startswith("PINATTR SpiceOrder ") and cur is not None:
            cur["order"] = int(ln.split(None, 2)[2])
    if rect is None and len(tri_pts) >= 6:
        xs = [p[0] for p in tri_pts]
        ys = [p[1] for p in tri_pts]
        rect = (min(xs), min(ys), max(xs), max(ys))
    assert rect is not None, f"Missing RECTANGLE or triangle LINE body in .asy:\n{asy_text}"
    return rect, pins


def _parse_asc_symbols(asc_text: str) -> Dict[str, Tuple[str, int, int, str]]:
    """Map InstName -> (symbol_name, cx, cy, rot) from an exported .asc string."""
    out: Dict[str, Tuple[str, int, int, str]] = {}
    cur_sym: Tuple[str, int, int, str] | None = None
    for raw_ln in asc_text.splitlines():
        ln = raw_ln.strip()
        if ln.startswith("SYMBOL "):
            parts = ln.split()
            cur_sym = (parts[1], int(parts[2]), int(parts[3]), parts[4])
        elif ln.startswith("SYMATTR InstName ") and cur_sym is not None:
            inst = ln.split(None, 2)[2]
            out[inst] = cur_sym
    return out


# ---------------------------------------------------------------------------
# 1. Unit Tests: ComponentModel custom_pins/custom_bbox & vintage_library
# ---------------------------------------------------------------------------

def test_component_model_custom_pins_and_world_transforms():
    custom_pins = [
        {"name": "1", "dx": -64, "dy": -32, "order": 1, "side": "T", "connected": True},
        {"name": "2", "dx": 0, "dy": -32, "order": 2, "side": "T", "connected": True},
        {"name": "3", "dx": 64, "dy": 32, "order": 3, "side": "B", "connected": False},
    ]
    comp = ComponentModel(
        id="ic1",
        refdes="IC1",
        type="ic",
        value="HA1137",
        part_number="HA1137",
        x=320,
        y=240,
        rotation="R0",
        custom_pins=custom_pins,
        custom_bbox=[-80, -32, 80, 32],
    )

    # Round-trip serialization preserves custom_pins & custom_bbox cleanly
    rt = ComponentModel.model_validate(comp.model_dump())
    assert rt.custom_pins == custom_pins
    assert rt.custom_bbox == [-80, -32, 80, 32]

    # Exact transforms across all 8 LTspice orientations
    for rot in ("R0", "R90", "R180", "R270", "M0", "M90", "M180", "M270"):
        wps = get_world_pins("ic", 320, 240, rot, custom_pins=custom_pins)
        assert len(wps) == 3
        for src, wp in zip(custom_pins, wps):
            tx, ty = transform_point(src["dx"], src["dy"], rot)
            assert (wp["x"], wp["y"]) == (320 + tx, 240 + ty)
            assert wp["name"] == src["name"]
            assert wp["connected"] is src["connected"]
            assert wp["order"] == src["order"]

    # Convenience helpers & world bbox
    assert get_component_world_pins(comp) == get_world_pins("ic", 320, 240, "R0", custom_pins=custom_pins)
    assert get_component_world_bbox(comp) == (240, 208, 400, 272)

    # 100% backwards-compatible fallback when custom_pins is omitted
    legacy_pins = get_world_pins("ic", 320, 240, "R0")
    assert len(legacy_pins) == 4
    assert {p["name"] for p in legacy_pins} == {"IN1", "IN2", "OUT1", "OUT2"}


# ---------------------------------------------------------------------------
# 2. Unit Tests: Grid-Aligned IC Geometry Builder
# ---------------------------------------------------------------------------

def test_build_grid_aligned_ic_geometry_spacing_widening_and_opamp_tightening():
    # Cramped 16-pin horizontal DIP (8 pins packed tightly on T and B) -> must widen cleanly to >=16u spacing
    ic_pins = []
    for i in range(1, 9):
        ic_pins.append({"pin": str(i), "side": "T", "x": 100.0 + i * 5.0, "y": 200.0, "connected": True})
    for i in range(9, 17):
        ic_pins.append({"pin": str(i), "side": "B", "x": 145.0 - (i - 8) * 5.0, "y": 240.0, "connected": i != 15})

    el = DetectedElement(
        id="e_ic",
        comp_type="ic",
        bbox=(95, 200, 60, 40),
        cx=125.0,
        cy=220.0,
        confidence=0.95,
        annotations={"ic_pins": ic_pins},
    )
    comp = ComponentModel(
        id="c1",
        refdes="IC1",
        type="ic",
        value="HA1137",
        part_number="HA1137",
        x=256,
        y=256,
        rotation="R90",  # Must normalize to R0 when custom_pins expresses native geometry
        annotations={"ic_pins": ic_pins},
    )

    def px_to_sch(px: float, py: float) -> Tuple[int, int]:
        return snap_to_grid(px * 1.5), snap_to_grid(py * 1.5)

    ok = build_grid_aligned_ic_geometry(el, comp, px_to_sch)
    assert ok is True
    assert comp.rotation == "R0"
    assert comp.custom_bbox is not None and len(comp.custom_bbox) == 4
    bx0, by0, bx1, by1 = comp.custom_bbox
    assert all(v % 16 == 0 for v in (bx0, by0, bx1, by1))
    assert comp.custom_pins is not None and len(comp.custom_pins) == 16

    # All pins on exact 16-unit grid, strictly on edge, and no collisions
    seen_coords: Set[Tuple[int, int]] = set()
    by_side: Dict[str, List[int]] = {"T": [], "B": [], "L": [], "R": []}
    for p in comp.custom_pins:
        dx, dy = int(p["dx"]), int(p["dy"])
        assert dx % 16 == 0 and dy % 16 == 0
        assert (dx, dy) not in seen_coords
        seen_coords.add((dx, dy))
        if p["side"] == "T":
            assert dy == by0 and bx0 < dx < bx1
            by_side["T"].append(dx)
        elif p["side"] == "B":
            assert dy == by1 and bx0 < dx < bx1
            by_side["B"].append(dx)
    for side in ("T", "B"):
        xs = sorted(by_side[side])
        assert all((b - a) >= 16 for a, b in zip(xs, xs[1:]))

    # Pin 15 preserved as intentional NC
    p15 = next(p for p in comp.custom_pins if p["name"] == "15")
    assert p15["connected"] is False

    # Hybrid 7-pin op-amp (e.g. TA7136P) gets custom_pins + tightened custom_bbox,
    # whereas a standard 3-pin op-amp keeps template pins (custom_pins=None)
    op7_pins = [
        {"pin": "1", "side": "L", "x": 110.0, "y": 140.0, "connected": True},
        {"pin": "2", "side": "L", "x": 110.0, "y": 180.0, "connected": True},
        {"pin": "3", "side": "B", "x": 150.0, "y": 210.0, "connected": True},
        {"pin": "4", "side": "B", "x": 185.0, "y": 210.0, "connected": True},
        {"pin": "5", "side": "T", "x": 185.0, "y": 110.0, "connected": True},
        {"pin": "6", "side": "R", "x": 220.0, "y": 160.0, "connected": True},
        {"pin": "7", "side": "T", "x": 150.0, "y": 110.0, "connected": True},
    ]
    el_op7 = DetectedElement(
        id="e_op7",
        comp_type="opamp",
        bbox=(80, 90, 170, 150),
        cx=165.0,
        cy=165.0,
        confidence=0.92,
        annotations={"ic_pins": op7_pins},
    )
    comp_op7 = ComponentModel(id="u1", refdes="U1", type="opamp", value="TA7136P", x=256, y=256)
    assert build_grid_aligned_ic_geometry(el_op7, comp_op7, px_to_sch) is True
    assert comp_op7.custom_pins is not None and len(comp_op7.custom_pins) == 7

    el_op3 = DetectedElement(
        id="e_op3",
        comp_type="opamp",
        bbox=(80, 90, 80, 80),
        cx=120.0,
        cy=130.0,
        confidence=0.92,
        annotations={"ic_pins": op7_pins[:3]},
    )
    comp_op3 = ComponentModel(id="u2", refdes="U2", type="opamp", value="uA741", x=256, y=256)
    assert build_grid_aligned_ic_geometry(el_op3, comp_op3, px_to_sch) is False
    assert comp_op3.custom_pins is None


# ---------------------------------------------------------------------------
# 3. Unit Tests: Live Topology, Intentional NC Exclusion, ERC, & Live SPICE
# ---------------------------------------------------------------------------

def test_live_ic_pin_topology_nc_handling_and_reactive_spice_netlist():
    # Build a 6-pin IC where pins 1,2,4,5,6 are connected (pins 3 & 4 share GND? No: pin 3 is intentional NC,
    # pins 4 & 6 both connect to GND "0", pin 1 -> R1, pin 2 -> SIG_IN, pin 5 -> OUT)
    custom_pins = [
        {"name": "1", "dx": -32, "dy": -32, "order": 1, "side": "T", "connected": True},
        {"name": "2", "dx": 0, "dy": -32, "order": 2, "side": "T", "connected": True},
        {"name": "3", "dx": 32, "dy": -32, "order": 3, "side": "T", "connected": False},  # Intentional NC
        {"name": "4", "dx": 32, "dy": 32, "order": 4, "side": "B", "connected": True},
        {"name": "5", "dx": 0, "dy": 32, "order": 5, "side": "B", "connected": True},
        {"name": "6", "dx": -32, "dy": 32, "order": 6, "side": "B", "connected": True},
    ]
    ic = ComponentModel(
        id="ic1",
        refdes="IC1",
        type="ic",
        value="TESTIC6",
        model="TESTIC6",
        part_number="TESTIC6",
        x=320,
        y=240,
        rotation="R0",
        custom_pins=custom_pins,
        custom_bbox=[-48, -32, 48, 32],
    )
    # Place R1 (pins at (x+16, y+16) and (x+16, y+96) for R0) with pin 2 landing on (288, 208) = IC1.1!
    r1 = ComponentModel(id="r1", refdes="R1", type="res", value="10k", x=272, y=112, rotation="R0")
    wires = [
        WireModel(id="w1", x1=320, y1=208, x2=320, y2=144),  # IC1.2 -> SIG_IN
        WireModel(id="w2", x1=352, y1=272, x2=352, y2=320),  # IC1.4 -> GND
        WireModel(id="w3", x1=288, y1=272, x2=288, y2=320),  # IC1.6 -> GND
        WireModel(id="w4", x1=320, y1=272, x2=320, y2=336),  # IC1.5 -> OUT
    ]
    labels = [
        NetLabelModel(id="l1", name="0", x=288, y=128),       # R1.1 -> GND
        NetLabelModel(id="l2", name="SIG_IN", x=320, y=144),  # IC1.2
        NetLabelModel(id="l3", name="0", x=352, y=320),       # IC1.4
        NetLabelModel(id="l4", name="0", x=288, y=320),       # IC1.6
        NetLabelModel(id="l5", name="OUT", x=320, y=336),     # IC1.5
    ]
    sch = SchematicModel(title="Live IC Topology Test", components=[ic, r1], wires=wires, labels=labels)

    topo = extract_topology(sch)
    ic_map = topo.component_pin_nets["ic1"]
    assert ic_map["2"] == "SIG_IN"
    assert ic_map["3"] == "NC"
    assert ic_map["4"] == "0"
    assert ic_map["5"] == "OUT"
    assert ic_map["6"] == "0"
    # Pin 1 is directly wired to R1.2 -> shared real net
    assert ic_map["1"] == topo.component_pin_nets["r1"]["2"]
    assert ic_map["1"] != "NC"
    assert "IC1.4" in topo.net_to_pins["0"] and "IC1.6" in topo.net_to_pins["0"]

    # Intentional NC pin 3 must NOT be reported as unconnected in topology or ERC!
    unconn_keys = {(c.refdes, pname) for c, pname, _ in topo.unconnected_pins}
    assert ("IC1", "3") not in unconn_keys
    erc = run_erc(sch)
    assert not any("IC1.3" in issue.message for issue in erc.issues)

    # SPICE netlist uses live topology nets in exact pin order 1..6
    cir = generate_spice_netlist(sch, topology=topo)
    assert f"XIC1 {ic_map['1']} SIG_IN NC 0 OUT 0 TESTIC6" in cir

    # Canvas edit: physically attach a net label to pin 3 -> pin 3 wakes up LIVE!
    sch.labels.append(NetLabelModel(id="l6", name="TEST_WAKE", x=352, y=208))
    topo2 = extract_topology(sch)
    assert topo2.component_pin_nets["ic1"]["3"] == "TEST_WAKE"
    cir2 = generate_spice_netlist(sch, topology=topo2)
    assert f"XIC1 {ic_map['1']} SIG_IN TEST_WAKE 0 OUT 0 TESTIC6" in cir2


# ---------------------------------------------------------------------------
# 4. Unit Tests: .asy Generation, Dual Mirrored Disambiguation, API & ZIP
# ---------------------------------------------------------------------------

def test_asy_export_disambiguation_asc_alignment_and_roundtrip():
    pins_u1 = [
        {"name": "1", "dx": -64, "dy": -32, "order": 1, "side": "L", "connected": True},
        {"name": "2", "dx": -64, "dy": 32, "order": 2, "side": "L", "connected": True},
        {"name": "3", "dx": 0, "dy": 48, "order": 3, "side": "B", "connected": True},
        {"name": "7", "dx": 0, "dy": -48, "order": 7, "side": "T", "connected": True},
    ]
    # Mirrored pinout (pin 3 on top, pin 7 on bottom — like Pioneer TA7136P U1 vs U2!)
    pins_u2 = [
        {"name": "1", "dx": -64, "dy": -32, "order": 1, "side": "L", "connected": True},
        {"name": "2", "dx": -64, "dy": 32, "order": 2, "side": "L", "connected": True},
        {"name": "3", "dx": 0, "dy": -48, "order": 3, "side": "T", "connected": True},
        {"name": "7", "dx": 0, "dy": 48, "order": 7, "side": "B", "connected": True},
    ]
    u1 = ComponentModel(
        id="u1", refdes="U1", type="opamp", value="TA7136P", part_number="TA7136P",
        x=256, y=256, rotation="R0", custom_pins=pins_u1, custom_bbox=[-64, -48, 64, 48],
    )
    u2 = ComponentModel(
        id="u2", refdes="U2", type="opamp", value="TA7136P", part_number="TA7136P",
        x=512, y=256, rotation="R0", custom_pins=pins_u2, custom_bbox=[-64, -48, 64, 48],
    )
    # Identical third instance matching U1 must reuse TA7136P.asy without duplicating!
    u3 = ComponentModel(
        id="u3", refdes="U3", type="opamp", value="TA7136P", part_number="TA7136P",
        x=768, y=256, rotation="R0", custom_pins=pins_u1, custom_bbox=[-64, -48, 64, 48],
    )
    sch = SchematicModel(title="Dual Mirrored OpAmp Test", components=[u1, u2, u3])

    asy_files = export_ltspice_asy_files(sch)
    assert set(asy_files.keys()) == {"TA7136P.asy", "TA7136P_U2.asy"}

    asc = export_ltspice_asc(sch)
    sym_map = _parse_asc_symbols(asc)
    assert sym_map["U1"] == ("TA7136P", 256, 256, "R0")
    assert sym_map["U2"] == ("TA7136P_U2", 512, 256, "R0")
    assert sym_map["U3"] == ("TA7136P", 768, 256, "R0")

    for comp in (u1, u2, u3):
        sym_name, cx, cy, rot = sym_map[comp.refdes]
        asy_text = asy_files[f"{sym_name}.asy"]
        assert "Version 4\nSymbolType BLOCK\n" in asy_text
        rect, asy_pins = _parse_asy_pins(asy_text)
        assert list(rect) == comp.custom_bbox
        # SpiceOrder must be strictly contiguous 1..N
        assert [p["order"] for p in asy_pins] == list(range(1, len(asy_pins) + 1))
        # Every transformed .asy PIN matches get_world_pins bit-for-bit
        world_by_name = {
            wp["name"]: (wp["x"], wp["y"])
            for wp in get_world_pins(comp.type, comp.x, comp.y, comp.rotation, custom_pins=comp.custom_pins)
        }
        for ap in asy_pins:
            tx, ty = transform_point(int(ap["dx"]), int(ap["dy"]), rot)
            assert (cx + tx, cy + ty) == world_by_name[str(ap["name"])]

    # Importing the .asc maps custom BLOCK symbols to type="ic" (not fallback "res")
    imported = import_ltspice_asc(asc)
    assert all(c.type == "ic" for c in imported.components)


def test_export_asy_endpoint_and_paid_zip_includes_asy_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tile_path = IC_TILES_DIR / "ic_01_fm_if_ha1137.png"
    if not tile_path.is_file():
        pytest.skip(f"Pioneer HA1137 tile not found: {tile_path}")

    test_store = SchematicStore(data_dir=tmp_path / "data")
    test_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.setattr(main_mod, "asset_cache", test_assets)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    client = TestClient(main_mod.app)

    # 1. Unpaid upload stores .asy internally but does NOT leak asy_files before payment
    with tile_path.open("rb") as fh:
        r_up = client.post(
            "/api/jobs/upload",
            files={"file": (tile_path.name, fh, "image/png")},
            data={"store_for_training": "true"},
        )
    assert r_up.status_code == 200, r_up.text
    job = r_up.json()
    job_id = job["job_id"]
    assert "asy_files" not in job
    assert "asc" not in job

    # 2. Direct /api/export/asy works cleanly on the returned schematic
    r_asy = client.post("/api/export/asy", json={"schematic": job["schematic"]})
    assert r_asy.status_code == 200, r_asy.text
    asy_payload = r_asy.json()
    assert len(asy_payload["asy_files"]) >= 1
    assert any(k.endswith(".asy") and "HA1137" in k for k in asy_payload["asy_files"])

    # 3. Complete demo $1 checkout and verify downloadable ZIP bundle includes HA1137.asy alongside .asc
    r_chk = client.post(f"/api/jobs/{job_id}/checkout", json={"buyer_email": "ic@example.com"})
    assert r_chk.status_code == 200
    r_conf = client.post(
        f"/api/jobs/{job_id}/checkout/confirm",
        json={"order_id": r_chk.json()["order_id"], "buyer_email": "ic@example.com"},
    )
    assert r_conf.status_code == 200
    token = r_conf.json()["download_token"]

    r_zip = client.get(f"/api/jobs/{job_id}/download/zip?token={token}")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = set(zf.namelist())
        asy_in_zip = [n for n in names if n.endswith(".asy")]
        assert any("HA1137" in n for n in asy_in_zip), f"Expected HA1137.asy in ZIP, got {sorted(names)}"
        readme = zf.read("README.txt").decode("utf-8")
        assert ".asy" in readme


# ---------------------------------------------------------------------------
# 5. Frontend Canvas & Symbol Rendering Checks
# ---------------------------------------------------------------------------

def test_frontend_symbols_and_canvas_support_custom_ic_pins():
    sym_src = SYMBOLS_JS.read_text(encoding="utf-8")
    cvs_src = CANVAS_JS.read_text(encoding="utf-8")

    # Verify first-class custom_pins & custom_bbox handling in symbols.js & canvas.js
    assert "comp.custom_pins" in sym_src
    assert "comp.custom_bbox" in sym_src
    assert "connected === false" in sym_src
    assert "_findPinAt(" in cvs_src
    assert "hoveredPin" in cvs_src

    # If JavaScriptCore (macOS) or node is available, validate syntax + execute getWorldPins/getWorldBBox
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc")
    runner = str(jsc) if jsc.is_file() else shutil.which("node")
    if runner:
        if runner.endswith("jsc"):
            js_test = """
            function loadMod(path) {
              let src = read(path);
              src = src.replace(/^\\s*import\\s+[\\s\\S]*?from\\s+["'][^"']+["']\\s*;?/gm, "");
              src = src.replace(/^\\s*export\\s+(default\\s+)?(?=(function|async\\s+function|class|const|let|var)\\b)/gm, "");
              src = src.replace(/^\\s*export\\s+\\{[^}]*\\}\\s*;?/gm, "");
              return src;
            }
            const symSrc = loadMod(arguments[0]);
            const cvsSrc = loadMod(arguments[1]);
            new Function(symSrc);
            new Function(cvsSrc);
            eval(symSrc);
            const c = {
              id: "ic1", type: "ic", x: 160, y: 320, rotation: "R90",
              custom_bbox: [-96, -48, 96, 48],
              custom_pins: [
                { name: "1", dx: -80, dy: -48, order: 1, side: "T", connected: true },
                { name: "15", dx: 48, dy: 48, order: 15, side: "B", connected: false }
              ]
            };
            const pins = getWorldPins(c, {});
            if (pins.length !== 2 || pins[0].x !== 208 || pins[0].y !== 240 || pins[1].connected !== false) {
              throw new Error("Unexpected JS custom_pins transform: " + JSON.stringify(pins));
            }
            const bb = getWorldBBox(c, {});
            if (bb.x0 !== 112 || bb.y0 !== 224 || bb.x1 !== 208 || bb.y1 !== 416) {
              throw new Error("Unexpected JS custom_bbox transform: " + JSON.stringify(bb));
            }
            print("JS_OK");
            """
            proc = subprocess.run(
                [runner, "-e", js_test, "--", str(SYMBOLS_JS), str(CANVAS_JS)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0 and "JS_OK" in proc.stdout, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# 6. Real-Schematic End-to-End Tests: Pioneer & Yamaha Multi-Pin ICs
# ---------------------------------------------------------------------------

def _assert_first_class_ic_invariants(
    sch: SchematicModel,
    ic: ComponentModel,
    *,
    min_pins: int,
    expected_part_substr: str,
    expected_nc_pins: Set[str],
    ctx_name: str,
) -> None:
    """Assert every First-Class Multi-Pin IC invariant on an extracted schematic."""
    assert ic.part_number and expected_part_substr.upper() in ic.part_number.upper(), (
        f"{ctx_name}: expected part containing {expected_part_substr!r}, got {ic.part_number!r}"
    )
    assert ic.custom_pins is not None and len(ic.custom_pins) >= min_pins, (
        f"{ctx_name} ({ic.refdes}): expected >= {min_pins} custom_pins, got {ic.custom_pins}"
    )
    assert ic.custom_bbox is not None and len(ic.custom_bbox) == 4, (
        f"{ctx_name} ({ic.refdes}): missing custom_bbox"
    )
    bx0, by0, bx1, by1 = [int(v) for v in ic.custom_bbox]
    assert all(v % 16 == 0 for v in (bx0, by0, bx1, by1)), (
        f"{ctx_name} ({ic.refdes}): custom_bbox not 16u grid aligned: {ic.custom_bbox}"
    )

    wps = get_world_pins(ic.type, ic.x, ic.y, ic.rotation, custom_pins=ic.custom_pins)
    assert len(wps) == len(ic.custom_pins)

    # Every custom pin sits on exact 16-unit grid, strictly on custom_bbox edge (or on/outside
    # the sloped triangle hypotenuse for triangular op-amps), with unique world coords
    world_coords: Set[Tuple[int, int]] = set()
    wbx0, wby0, wbx1, wby1 = get_component_world_bbox(ic)
    is_tri = ic.type in ("opamp", "opamp2") and (ic.annotations or {}).get("ic_shape") == "triangle"
    tri_apex_dir = str((ic.annotations or {}).get("apex_dir") or "R").upper()
    tri_local: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] | None = None
    tri_world: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] | None = None
    if is_tri:
        if tri_apex_dir in ("R", "L"):
            ap_side = "R" if tri_apex_dir == "R" else "L"
            ap_pins = [p for p in ic.custom_pins if str(p.get("side", "")).upper() == ap_side]
            ap_y = int(ap_pins[0]["dy"]) if len(ap_pins) == 1 else snap_to_grid(0.5 * (by0 + by1))
            if tri_apex_dir == "R":
                tri_local = ((float(bx0), float(by0)), (float(bx0), float(by1)), (float(bx1), float(ap_y)))
            else:
                tri_local = ((float(bx1), float(by0)), (float(bx1), float(by1)), (float(bx0), float(ap_y)))
        else:
            ap_side = "B" if tri_apex_dir == "D" else "T"
            ap_pins = [p for p in ic.custom_pins if str(p.get("side", "")).upper() == ap_side]
            ap_x = int(ap_pins[0]["dx"]) if len(ap_pins) == 1 else snap_to_grid(0.5 * (bx0 + bx1))
            if tri_apex_dir == "D":
                tri_local = ((float(bx0), float(by0)), (float(bx1), float(by0)), (float(ap_x), float(by1)))
            else:
                tri_local = ((float(bx0), float(by1)), (float(bx1), float(by1)), (float(ap_x), float(by0)))
        tw = []
        for vx, vy in tri_local:
            tx, ty = transform_point(int(vx), int(vy), ic.rotation)
            tw.append((float(ic.x + tx), float(ic.y + ty)))
        tri_world = (tw[0], tw[1], tw[2])

    for cp, wp in zip(ic.custom_pins, wps):
        dx, dy = int(cp["dx"]), int(cp["dy"])
        wx, wy = int(wp["x"]), int(wp["y"])
        assert dx % 16 == 0 and dy % 16 == 0 and wx % 16 == 0 and wy % 16 == 0
        assert (wx, wy) not in world_coords, f"{ctx_name}: duplicate pin coord {(wx, wy)}"
        world_coords.add((wx, wy))
        on_rect_edge = (dx in (bx0, bx1) and by0 <= dy <= by1) or (dy in (by0, by1) and bx0 <= dx <= bx1)
        if is_tri and tri_local is not None:
            sd = str(cp.get("side", "")).upper()
            is_sloped = (tri_apex_dir in ("R", "L") and sd in ("T", "B")) or (
                tri_apex_dir in ("U", "D") and sd in ("L", "R")
            )
            if is_sloped:
                assert bx0 <= dx <= bx1 and by0 <= dy <= by1, (
                    f"{ctx_name}: sloped triangle pin {cp} outside custom_bbox {ic.custom_bbox}"
                )
                assert not _point_in_triangle_strict(float(dx), float(dy), *tri_local, eps=4.0), (
                    f"{ctx_name}: sloped triangle pin {cp} lies inside triangle interior {tri_local}"
                )
            else:
                assert on_rect_edge, f"{ctx_name}: pin {cp} not on custom_bbox edge {ic.custom_bbox}"
        else:
            assert on_rect_edge, (
                f"{ctx_name}: pin {cp} not on custom_bbox edge {ic.custom_bbox}"
            )

    # Zero schematic wires may cut through the strict interior of the IC / triangle body!
    if is_tri and tri_world is not None:
        interior_violations = [
            w for w in sch.wires if _wire_crosses_triangle_strict_interior(w, *tri_world)
        ]
    else:
        interior_violations = [
            w for w in sch.wires if _wire_crosses_box_strict_interior(w, wbx0, wby0, wbx1, wby1)
        ]
    assert not interior_violations, (
        f"{ctx_name} ({ic.refdes}): {len(interior_violations)} wires enter IC body interior "
        f"{(wbx0, wby0, wbx1, wby1)}: {interior_violations[:3]}"
    )

    # Live topology + intentional NC exclusion + direct wire/label termination on every connected pin
    topo = extract_topology(sch)
    pin_net_map = topo.component_pin_nets.get(ic.id, {})
    label_pts = {(int(l.x), int(l.y)) for l in sch.labels}
    unconn_ic_pins = {pname for c, pname, _ in topo.unconnected_pins if c.id == ic.id}

    traced_pin_names = {
        str(ip["pin"])
        for ip in ((ic.annotations or {}).get("ic_pins") or [])
        if ip.get("connected", True) and ip.get("net") and ip.get("net") != "NC"
    }

    for wp in wps:
        pname = str(wp["name"])
        pt = (int(wp["x"]), int(wp["y"]))
        if pname in expected_nc_pins or wp.get("connected") is False:
            assert pin_net_map.get(pname) == "NC", (
                f"{ctx_name} ({ic.refdes}): NC pin {pname} should map to 'NC', got {pin_net_map.get(pname)!r}"
            )
            assert pname not in unconn_ic_pins, (
                f"{ctx_name} ({ic.refdes}): intentional NC pin {pname} falsely flagged in unconnected_pins"
            )
        else:
            net = pin_net_map.get(pname)
            assert net and net != "NC", f"{ctx_name} ({ic.refdes}): connected pin {pname} missing live net"
            if (not traced_pin_names) or (pname in traced_pin_names):
                assert _point_on_any_wire_or_label(pt, sch.wires, label_pts), (
                    f"{ctx_name} ({ic.refdes}): connected pin {pname} at {pt} has neither WireModel nor NetLabelModel!"
                )
                assert pname not in unconn_ic_pins, (
                    f"{ctx_name} ({ic.refdes}): connected pin {pname} left floating in topo.unconnected_pins!"
                )

    # Auto-generated .asy matches export_ltspice_asc() SYMBOL placement and world pins bit-for-bit
    asy_files = export_ltspice_asy_files(sch)
    asc = export_ltspice_asc(sch)
    sym_map = _parse_asc_symbols(asc)
    from backend.vintage_library import SYMBOL_LIBRARY
    ic_sym = SYMBOL_LIBRARY.get(ic.type)
    expected_inst = (ic.refdes or "").strip() or f"{(ic_sym.prefix if ic_sym else 'U')}_{ic.id}"
    assert expected_inst in sym_map, f"{ctx_name}: {expected_inst} missing from exported .asc"
    sym_name, cx, cy, rot = sym_map[expected_inst]
    asy_fname = f"{sym_name}.asy"
    assert asy_fname in asy_files, f"{ctx_name}: {asy_fname} missing from export_ltspice_asy_files: {list(asy_files)}"
    rect, asy_pins = _parse_asy_pins(asy_files[asy_fname])
    assert list(rect) == [bx0, by0, bx1, by1]
    assert len(asy_pins) == len(wps)
    assert [p["order"] for p in asy_pins] == list(range(1, len(asy_pins) + 1))

    world_by_name = {str(wp["name"]): (int(wp["x"]), int(wp["y"])) for wp in wps}
    for ap in asy_pins:
        tx, ty = transform_point(int(ap["dx"]), int(ap["dy"]), rot)
        assert (cx + tx, cy + ty) == world_by_name[str(ap["name"])], (
            f"{ctx_name} ({expected_inst}): .asy pin {ap['name']} world coord mismatch"
        )

    # Live SPICE netlist emits X<inst> with live topology nets (without mutating unlabeled ic.refdes)
    cir = generate_spice_netlist(sch, topology=topo)
    assert re.search(rf"^X{re.escape(expected_inst)}\s+", cir, re.MULTILINE), (
        f"{ctx_name}: missing live subcircuit instance X{expected_inst} in SPICE netlist"
    )


@pytest.mark.parametrize(
    "filename,expected_part,expected_pins,expected_nc,expected_count",
    [
        ("ic_01_fm_if_ha1137.png", "HA1137", 16, {"15"}, 1),
        ("ic_02_am_tuner_ha1138.png", "HA1138", 16, set(), 1),
        ("ic_03_mpx_ha1156w.png", "HA1156W", 14, set(), 1),
        ("ic_04_phono_ta7136p.png", "TA7136", 7, set(), 2),
    ],
)
def test_pioneer_multi_pin_ics_first_class_end_to_end(
    filename: str,
    expected_part: str,
    expected_pins: int,
    expected_nc: Set[str],
    expected_count: int,
):
    tile_path = IC_TILES_DIR / filename
    if not tile_path.is_file():
        pytest.skip(f"Held-out Pioneer IC tile not found: {tile_path}")

    res = extract_schematic_from_gif(tile_path.read_bytes(), filename=filename, options=CVOptions())
    sch: SchematicModel = res["schematic"]
    meta = res["meta"]

    # Confirm wired wire_repair / dotted_outlines / external_ports metadata hooks are active
    assert isinstance(meta.get("wire_repair_stats"), dict)
    assert isinstance(meta.get("dotted_outlines_suppressed"), dict)
    assert isinstance(meta.get("external_ports_detected"), int)

    target_ics = [
        c for c in sch.components
        if c.custom_pins and c.part_number and expected_part.upper() in c.part_number.upper()
    ]
    assert len(target_ics) == expected_count, (
        f"{filename}: expected {expected_count} first-class {expected_part} IC(s), "
        f"got {[(c.refdes, c.part_number, len(c.custom_pins or [])) for c in sch.components if c.custom_pins]}"
    )

    for ic in target_ics:
        _assert_first_class_ic_invariants(
            sch,
            ic,
            min_pins=expected_pins,
            expected_part_substr=expected_part,
            expected_nc_pins=expected_nc,
            ctx_name=filename,
        )

    # Dual mirrored TA7136P must produce clean matching .asy file(s) for both U1 and U2
    if expected_count == 2:
        asy_files = export_ltspice_asy_files(sch)
        assert len(asy_files) >= 1
        assert any("TA7136" in k for k in asy_files)


@pytest.mark.skipif(not YAMAHA_PATH.is_file(), reason="Yamaha CR-620 134.6MP schematic not present")
def test_yamaha_la1240_first_class_ic_end_to_end():
    """
    Verify Yamaha CR-620 `LA1240` (16-pin AM tuner IC) cropped cleanly from the upright
    13200x10200 service manual schematic receives first-class grid-aligned `custom_pins`,
    zero interior wire crossings, real live topology nets + direct wire/label termination,
    and bit-for-bit matching `LA1240.asy` + `.asc` coordinates.
    """
    bgr, _ = decode_gif_bytes(YAMAHA_PATH.read_bytes())
    upright = rotate_image_ccw(bgr, 90)
    # Deterministic crop centered around LA1240 (upright bbox ~[2351, 3873, 575, 72])
    crop = upright[3420:4400, 1900:3380]
    ok, enc = cv2.imencode(".png", crop)
    assert ok

    res = extract_schematic_from_gif(enc.tobytes(), filename="yamaha_la1240_crop.png", options=CVOptions())
    sch: SchematicModel = res["schematic"]
    meta = res["meta"]

    assert isinstance(meta.get("wire_repair_stats"), dict)
    assert isinstance(meta.get("dotted_outlines_suppressed"), dict)
    assert isinstance(meta.get("external_ports_detected"), int)

    la_ics = [
        c for c in sch.components
        if c.custom_pins and c.part_number and "LA1240" in c.part_number.upper()
    ]
    assert len(la_ics) == 1, (
        f"Expected 1 first-class LA1240 IC, got {[(c.refdes, c.part_number, len(c.custom_pins or [])) for c in sch.components if c.custom_pins]}"
    )

    _assert_first_class_ic_invariants(
        sch,
        la_ics[0],
        # NN-only IC detection: the 14+ pins came from the deleted erased-DIP re-detection
        # rescue (second NN pass on text-bearing gray); the NN box alone yields 7 wired pins.
        min_pins=7,
        expected_part_substr="LA1240",
        expected_nc_pins=set(),
        ctx_name="yamaha_la1240_crop.png",
    )
    asy_files = export_ltspice_asy_files(sch)
    assert "LA1240.asy" in asy_files
