"""
Tests for Integrated Circuit (IC) & Multi-Pin Op-Amp Recognition + Exact Pin Number Extraction:
  1. Wide Pioneer-style DIP-16 (`HA1137`, `HA1138`) & DIP-14 (`HA1156W-P`) unified single-box
     IC detection (no split boxes!) + exact extracted pin numbers `1..16` / `1..14` + NC detection.
  2. Dual 7-pin op-amp ICs (`Q10`, `Q11` `TA7136P`) shared legend propagation + exact pin numbers `1..7`.
  3. Co-linear wide-IC merger (`merge_collinear_ic_detections`) unifying tile-seam split fragments
     without falsely merging distinct adjacent ICs separated by components.
  4. SPICE netlist (`netlist.py`) & LTspice `.asc` (`ltspice_asc.py`) pin-numbered IC export.
"""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.ltspice_asc import export_ltspice_asc
from backend.models import CVOptions, ComponentModel, SchematicModel
from backend.netlist import generate_spice_netlist
from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint
from backend.vision_model.tiler import merge_collinear_ic_detections

REPO_ROOT = Path(__file__).resolve().parents[1]
IC_TILES_DIR = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_ics"


def _make_ic_det(x: int, y: int, w: int, h: int, conf: float = 0.85) -> VisionDetection:
    return VisionDetection(
        class_id=CLASS_TO_ID["ic"],
        comp_type="ic",
        bbox=(x, y, w, h),
        cx=x + 0.5 * w,
        cy=y + 0.5 * h,
        confidence=conf,
        rotation="R0" if w >= h else "R90",
        keypoints=[
            VisionKeypoint(name="p0", x=float(x + 10), y=float(y), conf=conf),
            VisionKeypoint(name="p1", x=float(x + w - 10), y=float(y), conf=conf),
        ],
    )


def test_merge_collinear_ic_detections_unifies_split_fragments_and_preserves_distinct_ics():
    # Two overlapping horizontal halves of one wide DIP-16 IC -> must merge into 1
    left_half = _make_ic_det(160, 360, 410, 145, conf=0.82)
    right_half = _make_ic_det(520, 362, 405, 142, conf=0.88)
    merged = merge_collinear_ic_detections([left_half, right_half], img_w=1200, img_h=850)
    ics = [d for d in merged if d.comp_type == "ic"]
    assert len(ics) == 1
    assert ics[0].bbox == (160, 360, 765, 145)

    # Two distinct adjacent ICs separated by a resistor in the gap -> must NOT merge
    ic1 = _make_ic_det(100, 300, 200, 120, conf=0.90)
    ic2 = _make_ic_det(320, 300, 220, 120, conf=0.90)
    res_between = VisionDetection(
        class_id=CLASS_TO_ID["res"],
        comp_type="res",
        bbox=(302, 340, 16, 40),
        cx=310.0,
        cy=360.0,
        confidence=0.92,
        rotation="R0",
        keypoints=[],
    )
    kept = merge_collinear_ic_detections([ic1, ic2, res_between], img_w=1200, img_h=850)
    assert sum(1 for d in kept if d.comp_type == "ic") == 2


def test_spice_and_ltspice_export_include_ic_pin_numbers():
    ic_pins = [
        {"pin": str(i), "side": "T" if i <= 8 else "B", "x": 100.0 + i * 20, "y": 200.0, "connected": i != 15, "net": "NC" if i == 15 else f"N{i:03d}"}
        for i in range(1, 17)
    ]
    comp = ComponentModel(
        id="c1",
        refdes="Q4",
        type="ic",
        value="HA1137",
        model="HA1137",
        part_number="HA1137",
        x=320,
        y=240,
        rotation="R0",
        confidence=0.95,
        annotations={"pin_count": 16, "ic_pins": ic_pins},
    )
    sch = SchematicModel(title="FM IF IC Test", components=[comp])

    netlist = generate_spice_netlist(sch)
    assert "* IC Q4 HA1137 (16 pins):" in netlist
    assert "pin1=N001" in netlist
    assert "pin15=NC" in netlist
    assert "pin16=N016" in netlist
    assert "XQ4 N001 N002" in netlist and "HA1137" in netlist

    asc = export_ltspice_asc(sch)
    assert "pins=[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]" in asc
    assert "!.subckt HA1137 P1 P2 P3 P4 P5 P6 P7 P8 P9 P10 P11 P12 P13 P14 P15 P16" in asc


@pytest.mark.parametrize(
    "filename,expected_part,expected_pin_count,expected_nc_pins",
    [
        ("ic_01_fm_if_ha1137.png", "HA1137", 16, {"15"}),
        ("ic_02_am_tuner_ha1138.png", "HA1138", 16, set()),
        ("ic_03_mpx_ha1156w.png", "HA1156W-P", 14, set()),
    ],
)
def test_pioneer_dip_ic_recognition_and_pin_numbers(
    filename: str,
    expected_part: str,
    expected_pin_count: int,
    expected_nc_pins: set[str],
):
    tile_path = IC_TILES_DIR / filename
    if not tile_path.is_file():
        pytest.skip(f"Held-out IC evaluation tile not found: {tile_path}")

    res = extract_schematic_from_gif(tile_path.read_bytes(), filename=filename, options=CVOptions())
    sch: SchematicModel = res["schematic"]

    ics = [c for c in sch.components if c.type == "ic"]
    # Wide DIP IC must be detected cleanly as ONE unified IC (no split left/right boxes!)
    assert len(ics) == 1, f"{filename}: expected 1 unified IC, got {[(c.refdes, c.part_number, c.source_bbox) for c in ics]}"

    ic = ics[0]
    assert ic.part_number and expected_part.split("-")[0] in ic.part_number.upper(), (
        f"{filename}: expected part ~{expected_part}, got {ic.part_number!r} (value={ic.value!r})"
    )

    ic_pins = (ic.annotations or {}).get("ic_pins") or []
    assert len(ic_pins) == expected_pin_count, (
        f"{filename}: expected {expected_pin_count} pins, got {len(ic_pins)}: {[p['pin'] for p in ic_pins]}"
    )
    pin_nums = {str(p["pin"]) for p in ic_pins}
    assert pin_nums == {str(i) for i in range(1, expected_pin_count + 1)}

    for nc_pin in expected_nc_pins:
        match = [p for p in ic_pins if str(p["pin"]) == nc_pin]
        assert match and match[0].get("connected") is False

    # Connected pins should have traced electrical nets attached
    connected_with_nets = [p for p in ic_pins if p.get("connected", True) and p.get("net") and p["net"] != "NC"]
    assert len(connected_with_nets) >= expected_pin_count - len(expected_nc_pins) - 2


def test_pioneer_dual_7pin_opamp_ta7136p_recognition_and_pin_numbers():
    tile_path = IC_TILES_DIR / "ic_04_phono_ta7136p.png"
    if not tile_path.is_file():
        pytest.skip(f"Held-out IC evaluation tile not found: {tile_path}")

    res = extract_schematic_from_gif(tile_path.read_bytes(), filename="ic_04_phono_ta7136p.png", options=CVOptions())
    sch: SchematicModel = res["schematic"]

    opamps = [c for c in sch.components if c.type in ("opamp", "opamp2")]
    assert len(opamps) == 2, f"Expected 2 TA7136P op-amp ICs, got {[(c.refdes, c.part_number) for c in opamps]}"

    for op in opamps:
        assert op.part_number and "TA7136" in op.part_number.upper(), (
            f"{op.refdes}: expected TA7136P from shared x2 legend, got {op.part_number!r}"
        )
        ic_pins = (op.annotations or {}).get("ic_pins") or []
        assert len(ic_pins) == 7, f"{op.refdes}: expected 7 pins, got {len(ic_pins)}"
        assert {str(p["pin"]) for p in ic_pins} == {"1", "2", "3", "4", "5", "6", "7"}
        traced_pins = [p for p in ic_pins if p.get("net") and p["net"] != "NC"]
        assert len(traced_pins) >= 5, f"{op.refdes}: expected >=5 traced pin nets, got {traced_pins}"
