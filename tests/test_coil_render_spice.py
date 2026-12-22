"""
Unit & integration tests for Phase 5.1 & 5.2:
  - Multi-side / multi-tap inductor pin builder & bounding boxes (`vintage_library.py`)
  - Generalized N-tap inductance splitting (`split_multi_tapped_inductance`)
  - SPICE netlist (`netlist.py`), LTspice `.asc` (`ltspice_asc.py`), and MNA simulation
    (`simulator.py`) for 3/4/5-pin tapped coils and coupled `magnetic_group_id` transformers
  - Frontend (`symbols.js` / `canvas.js`) and backend (`gemini_layout_evaluator.py`)
    rendering of left/right multi-taps and `iron`/`ferrite`/`tuning_slug`/`air` core bars.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest

from backend.ltspice_asc import (
    export_ltspice_asc,
    export_ltspice_asy_files,
    import_ltspice_asc,
)
from backend.models import (
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    SimulationRequest,
    WireModel,
)
from backend.netlist import extract_topology, generate_spice_netlist
from backend.self_improve.gemini_layout_evaluator import render_schematic_panel
from backend.simulator import run_simulation
from backend.vintage_library import (
    GRID_SIZE,
    build_tapped_ind_custom_pins,
    get_component_world_bbox,
    get_component_world_pins,
    get_tapped_ind_tap_fraction,
    get_tapped_ind_tap_fractions,
    split_multi_tapped_inductance,
    split_tapped_inductance,
)

ROOT = Path(__file__).resolve().parents[1]
JSC_PATH = Path("/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc")


# ---------------------------------------------------------------------------
# 1. `build_tapped_ind_custom_pins` & Multi-Side / Multi-Tap Pin Geometry
# ---------------------------------------------------------------------------

def test_build_tapped_ind_custom_pins_sides_multitap_and_backwards_compat():
    # Backwards-compatible default (None / empty -> 1 right tap at (48, 48))
    cp_def, bb_def = build_tapped_ind_custom_pins()
    assert [p["name"] for p in cp_def] == ["1", "2", "TAP"]
    assert cp_def[2]["dx"] == 48 and cp_def[2]["dy"] == 48 and cp_def[2]["side"] == "R"
    assert bb_def == [0, 16, 48, 96]

    # Single right tap with explicit t=0.5 (legacy) and extreme t values
    cp_r50, bb_r50 = build_tapped_ind_custom_pins([{"name": "tap", "t": 0.5}])
    assert cp_r50[2]["dx"] == 48 and cp_r50[2]["dy"] == 48 and cp_r50[2]["side"] == "R"
    assert bb_r50 == [0, 16, 48, 96]

    cp_r20, _ = build_tapped_ind_custom_pins([{"t": 0.2, "side": "R"}])
    assert cp_r20[2]["dx"] == 48 and cp_r20[2]["dy"] == 32

    cp_r80, _ = build_tapped_ind_custom_pins([{"t": 0.8, "side": "R"}])
    assert cp_r80[2]["dx"] == 48 and cp_r80[2]["dy"] == 80

    # Single left-side tap (`dx=-16`, dynamic `custom_bbox=[-16, 16, 48, 96]`)
    cp_l, bb_l = build_tapped_ind_custom_pins([{"t": 0.5, "side": "L"}])
    assert [p["name"] for p in cp_l] == ["1", "2", "TAP"]
    assert cp_l[2]["dx"] == -16 and cp_l[2]["dy"] == 48 and cp_l[2]["side"] == "L"
    assert bb_l == [-16, 16, 48, 96]

    # Mixed sides supplied out of axial order -> sorted axially from pin 1 to pin 2
    cp_mix, bb_mix = build_tapped_ind_custom_pins([
        {"t": 0.70, "side": "R"},
        {"t": 0.35, "side": "L"},
    ])
    assert [p["name"] for p in cp_mix] == ["1", "2", "TAP1", "TAP2"]
    assert (cp_mix[2]["dx"], cp_mix[2]["dy"], cp_mix[2]["side"]) == (-16, 48, "L")
    assert (cp_mix[3]["dx"], cp_mix[3]["dy"], cp_mix[3]["side"]) == (48, 64, "R")
    assert bb_mix == [-16, 16, 48, 96]

    # Duplicate `dy` avoidance on the SAME side even when fractions are very close
    cp_close, bb_close = build_tapped_ind_custom_pins([
        {"t": 0.48, "side": "R"},
        {"t": 0.52, "side": "R"},
    ])
    dys_r = [p["dy"] for p in cp_close[2:]]
    assert len(set(dys_r)) == 2 and dys_r[0] < dys_r[1]
    assert all(dy in (32, 48, 64, 80) for dy in dys_r)
    assert bb_close == [0, 16, 48, 96]

    # Opposite sides MAY share the same `dy` cleanly
    cp_opp, bb_opp = build_tapped_ind_custom_pins([
        {"t": 0.50, "side": "L"},
        {"t": 0.50, "side": "R"},
    ])
    assert (cp_opp[2]["dx"], cp_opp[2]["dy"]) == (-16, 48)
    assert (cp_opp[3]["dx"], cp_opp[3]["dy"]) == (48, 48)
    assert bb_opp == [-16, 16, 48, 96]

    # 3-tap (5-pin) and 4-tap (6-pin) coils on same side -> strictly monotonic distinct grid rows
    cp3, bb3 = build_tapped_ind_custom_pins([
        {"t": 0.25, "side": "L"},
        {"t": 0.50, "side": "L"},
        {"t": 0.75, "side": "L"},
    ])
    assert [p["name"] for p in cp3] == ["1", "2", "TAP1", "TAP2", "TAP3"]
    dys3 = [p["dy"] for p in cp3[2:]]
    assert dys3 == sorted(set(dys3)) and len(dys3) == 3
    assert all(p["dx"] % GRID_SIZE == 0 and p["dy"] % GRID_SIZE == 0 for p in cp3)
    assert bb3 == [-16, 16, 48, 96]

    cp4, _ = build_tapped_ind_custom_pins([
        {"t": 0.2, "side": "R"},
        {"t": 0.4, "side": "R"},
        {"t": 0.6, "side": "R"},
        {"t": 0.8, "side": "R"},
    ])
    assert [p["dy"] for p in cp4[2:]] == [32, 48, 64, 80]

    # World bbox encompasses left-side tap across all 4 rotations even when custom_bbox is None
    for rot in ("R0", "R90", "R180", "R270"):
        comp = ComponentModel(
            id="l_left",
            refdes="L1",
            type="ind",
            value="10m",
            x=256,
            y=256,
            rotation=rot,
            custom_pins=cp_l,
            custom_bbox=None,
        )
        bb_w = get_component_world_bbox(comp)
        assert bb_w is not None
        for wp in get_component_world_pins(comp):
            assert bb_w[0] <= wp["x"] <= bb_w[2]
            assert bb_w[1] <= wp["y"] <= bb_w[3]


def test_get_tapped_ind_tap_fractions_precedence_and_compat():
    # 1. `params["tap_fractions"]` takes highest precedence, clamped, sorted, deduplicated
    c1 = ComponentModel(
        id="c1",
        refdes="L1",
        type="ind",
        x=128,
        y=128,
        params={"tap_fractions": [0.75, 0.25, 0.25, 0.99], "tap_fraction": 0.5},
    )
    assert get_tapped_ind_tap_fractions(c1) == pytest.approx([0.25, 0.75, 0.9])
    # Scalar helper preserves legacy `params["tap_fraction"]` precedence
    assert get_tapped_ind_tap_fraction(c1) == pytest.approx(0.5)

    # 2. `annotations["coil_taps"]` multi-tap list
    c2 = ComponentModel(
        id="c2",
        refdes="L2",
        type="ind",
        x=128,
        y=128,
        annotations={"is_tapped_coil": True, "coil_taps": [{"t": 0.70, "side": "R"}, {"t": 0.35, "side": "L"}]},
    )
    assert get_tapped_ind_tap_fractions(c2) == pytest.approx([0.35, 0.70])
    assert get_tapped_ind_tap_fraction(c2) == pytest.approx(0.35)

    # 3. Fallback to `custom_pins` `dy` coordinates when params & coil_taps omitted
    cp_two, bb_two = build_tapped_ind_custom_pins([{"t": 0.2, "side": "L"}, {"t": 0.8, "side": "R"}])
    c3 = ComponentModel(id="c3", refdes="L3", type="ind", x=128, y=128, custom_pins=cp_two, custom_bbox=bb_two)
    assert get_tapped_ind_tap_fractions(c3) == pytest.approx([0.2, 0.8])

    # 4. Legacy `ind_tapped` default -> [0.5]
    c4 = ComponentModel(id="c4", refdes="L4", type="ind_tapped", x=128, y=128)
    assert get_tapped_ind_tap_fractions(c4) == pytest.approx([0.5])
    assert get_tapped_ind_tap_fraction(c4) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 2. `split_multi_tapped_inductance` Energy/Series Sum & Backwards Compat
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "total_l,tap_fracs,k",
    [
        (10e-3, [0.5], 0.99),               # 3-pin center-tapped
        (10e-3, [0.3], 0.99),               # 3-pin off-center
        (20e-3, [0.25, 0.75], 0.99),        # 4-pin dual-tapped
        (12e-3, [0.35, 0.70], 0.995),       # 4-pin asymmetric
        (16e-3, [0.20, 0.50, 0.80], 0.99),  # 5-pin triple-tapped
        (25e-3, [0.2, 0.4, 0.6, 0.8], 0.999),  # 6-pin quad-tapped
    ],
)
def test_split_multi_tapped_inductance_series_sum(total_l: float, tap_fracs: List[float], k: float):
    seg_ls, k_out = split_multi_tapped_inductance(total_l, tap_fracs, k=k)
    assert len(seg_ls) == len(tap_fracs) + 1
    assert k_out == pytest.approx(k)

    # Verify individual segment turns-squared law: L_i = dt_i^2 * total_l
    pts = [0.0, *sorted(tap_fracs), 1.0]
    dts = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    assert sum(dts) == pytest.approx(1.0, abs=1e-12)
    for seg_l, dt in zip(seg_ls, dts):
        assert seg_l == pytest.approx(total_l * dt * dt, rel=1e-9)

    # Verify total series-aiding inductance: sum(L_i) + 2*k*sum_{i<j} sqrt(L_i*L_j) ≈ total_l
    mutual_sum = 0.0
    for i in range(len(seg_ls)):
        for j in range(i + 1, len(seg_ls)):
            mutual_sum += math.sqrt(seg_ls[i] * seg_ls[j])
    l_series = sum(seg_ls) + 2.0 * k_out * mutual_sum
    assert l_series == pytest.approx(total_l, rel=0.015)

    # For 1 tap, matches legacy `split_tapped_inductance` bit-for-bit
    if len(tap_fracs) == 1:
        l1_old, l2_old, k_old = split_tapped_inductance(total_l, tap_fracs[0], k=k)
        assert seg_ls == pytest.approx([l1_old, l2_old], rel=1e-12)
        assert k_out == pytest.approx(k_old)


# ---------------------------------------------------------------------------
# 3. Standalone Multi-Tapped Coils (4-Pin Dual-Tap, 5-Pin Triple-Tap, Left-Tap)
# ---------------------------------------------------------------------------

def _k_lines_from_cir(cir: str) -> List[str]:
    return [ln.strip() for ln in cir.splitlines() if ln.strip().upper().startswith("K")]


def _k_lines_from_asc(asc: str) -> List[str]:
    out: List[str] = []
    for ln in asc.splitlines():
        m = re.match(r"^TEXT\s+-?\d+\s+-?\d+\s+\S+\s+\S+\s+!(K\S+.*)$", ln.strip(), re.IGNORECASE)
        if m:
            out.append(m.group(1).strip())
    return out


@pytest.mark.parametrize("rotation", ["R0", "R90", "R180", "R270"])
def test_standalone_4pin_dual_tapped_mixed_sides_netlist_asc_and_sim(rotation: str):
    """
    4-pin dual-tapped coil (`t=0.25` on LEFT, `t=0.75` on RIGHT) across all 4 rotations:
      - SPICE netlist emits `L1_1`, `L1_2`, `L1_3` in axial order + ONE `K_L1 L1_1 L1_2 L1_3 0.99`.
      - LTspice `.asc` emits 3 `SYMBOL ind`, ZERO `.asy` files, ONE `!K_L1 L1_1 L1_2 L1_3 0.99`,
        and round-trips through `import_ltspice_asc()` with exact node chain!
      - MNA AC simulation produces exact autotransformer tap ratios:
        `VTAP1 / VIN ≈ 0.75` and `VTAP2 / VIN ≈ 0.25`!
    """
    taps = [{"t": 0.25, "side": "L"}, {"t": 0.75, "side": "R"}]
    cpins, cbbox = build_tapped_ind_custom_pins(taps)
    l_comp = ComponentModel(
        id="l_dual",
        refdes="L1",
        type="ind",
        value="16m",
        x=320,
        y=224,
        rotation=rotation,
        custom_pins=cpins,
        custom_bbox=cbbox,
        annotations={"is_tapped_coil": True, "coil_taps": taps},
    )
    wp = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l_comp)}

    sch = SchematicModel(
        title="4-Pin Dual-Tapped Coil Test",
        sheet_width=1024,
        sheet_height=800,
        components=[
            ComponentModel(id="v1", refdes="V1", type="voltage", value="SINE(0 1 10k) AC 1", x=64, y=64, rotation="R0"),
            ComponentModel(id="rsrc", refdes="R1", type="res", value="10", x=64, y=224, rotation="R0"),
            l_comp,
            ComponentModel(id="rl1", refdes="R2", type="res", value="1Meg", x=640, y=64, rotation="R0"),
            ComponentModel(id="rl2", refdes="R3", type="res", value="1Meg", x=736, y=64, rotation="R0"),
        ],
        labels=[
            NetLabelModel(id="lg0", name="0", x=64, y=160),
            NetLabelModel(id="lvs", name="VSRC", x=64, y=80),
            NetLabelModel(id="lr1a", name="VSRC", x=80, y=240),
            NetLabelModel(id="lr1b", name="VIN", x=80, y=320),
            NetLabelModel(id="lp1", name="VIN", x=wp["1"][0], y=wp["1"][1]),
            NetLabelModel(id="lt1", name="VTAP1", x=wp["TAP1"][0], y=wp["TAP1"][1]),
            NetLabelModel(id="lt2", name="VTAP2", x=wp["TAP2"][0], y=wp["TAP2"][1]),
            NetLabelModel(id="lp2", name="0", x=wp["2"][0], y=wp["2"][1]),
            NetLabelModel(id="lr2a", name="VTAP1", x=656, y=80),
            NetLabelModel(id="lr2b", name="0", x=656, y=160),
            NetLabelModel(id="lr3a", name="VTAP2", x=752, y=80),
            NetLabelModel(id="lr3b", name="0", x=752, y=160),
        ],
    )

    # 1. SPICE netlist
    cir = generate_spice_netlist(sch)
    assert "L1_1 VIN VTAP1 " in cir
    assert "L1_2 VTAP1 VTAP2 " in cir
    assert "L1_3 VTAP2 0 " in cir
    k_cir = _k_lines_from_cir(cir)
    assert k_cir == ["K_L1 L1_1 L1_2 L1_3 0.99"]

    # 2. LTspice .asc export & round-trip
    assert export_ltspice_asy_files(sch) == {}
    asc = export_ltspice_asc(sch)
    assert "SYMATTR InstName L1_1" in asc
    assert "SYMATTR InstName L1_2" in asc
    assert "SYMATTR InstName L1_3" in asc
    k_asc = _k_lines_from_asc(asc)
    assert k_asc == ["K_L1 L1_1 L1_2 L1_3 0.99"]

    reimp = import_ltspice_asc(asc)
    topo = extract_topology(reimp)
    by_ref = {c.refdes: c for c in reimp.components}
    assert {"L1_1", "L1_2", "L1_3"}.issubset(by_ref.keys())
    assert topo.component_pin_nets[by_ref["L1_1"].id] == {"1": "VIN", "2": "VTAP1"}
    assert topo.component_pin_nets[by_ref["L1_2"].id] == {"1": "VTAP1", "2": "VTAP2"}
    assert topo.component_pin_nets[by_ref["L1_3"].id] == {"1": "VTAP2", "2": "0"}

    # 3. MNA AC simulation (run once in R0 to keep suite fast)
    if rotation == "R0":
        sim = run_simulation(
            SimulationRequest(
                schematic=sch,
                analysis="ac",
                ac_start_hz=1000.0,
                ac_stop_hz=100_000.0,
                ac_points_per_dec=10,
            )
        )
        assert sim["success"] is True, f"Sim failed: {sim.get('error')}"
        freqs = sim["ac"]["frequencies_hz"]
        idx_10k = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 10_000.0))
        vin_db = sim["ac"]["magnitude_db"]["VIN"][idx_10k]
        r1 = 10.0 ** ((sim["ac"]["magnitude_db"]["VTAP1"][idx_10k] - vin_db) / 20.0)
        r2 = 10.0 ** ((sim["ac"]["magnitude_db"]["VTAP2"][idx_10k] - vin_db) / 20.0)
        assert r1 == pytest.approx(0.75, abs=0.03)
        assert r2 == pytest.approx(0.25, abs=0.03)


def test_standalone_5pin_triple_tapped_and_left_single_tap_roundtrip():
    # (A) 5-pin triple-tapped coil (`t = [0.2, 0.5, 0.8]`)
    taps3 = [{"t": 0.2, "side": "L"}, {"t": 0.5, "side": "R"}, {"t": 0.8, "side": "L"}]
    cp3, bb3 = build_tapped_ind_custom_pins(taps3)
    l3 = ComponentModel(
        id="l3",
        refdes="L5",
        type="ind",
        value="25m",
        x=320,
        y=224,
        rotation="R0",
        custom_pins=cp3,
        custom_bbox=bb3,
        annotations={"is_tapped_coil": True, "coil_taps": taps3},
    )
    wp3 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l3)}
    sch3 = SchematicModel(
        title="5-Pin Triple-Tapped Coil",
        components=[l3],
        labels=[
            NetLabelModel(id="n1", name="N_TOP", x=wp3["1"][0], y=wp3["1"][1]),
            NetLabelModel(id="nt1", name="N_T1", x=wp3["TAP1"][0], y=wp3["TAP1"][1]),
            NetLabelModel(id="nt2", name="N_T2", x=wp3["TAP2"][0], y=wp3["TAP2"][1]),
            NetLabelModel(id="nt3", name="N_T3", x=wp3["TAP3"][0], y=wp3["TAP3"][1]),
            NetLabelModel(id="n2", name="0", x=wp3["2"][0], y=wp3["2"][1]),
        ],
    )
    cir3 = generate_spice_netlist(sch3)
    assert "L5_1 N_TOP N_T1 " in cir3
    assert "L5_2 N_T1 N_T2 " in cir3
    assert "L5_3 N_T2 N_T3 " in cir3
    assert "L5_4 N_T3 0 " in cir3
    assert _k_lines_from_cir(cir3) == ["K_L5 L5_1 L5_2 L5_3 L5_4 0.99"]

    asc3 = export_ltspice_asc(sch3)
    assert _k_lines_from_asc(asc3) == ["K_L5 L5_1 L5_2 L5_3 L5_4 0.99"]
    reimp3 = import_ltspice_asc(asc3)
    topo3 = extract_topology(reimp3)
    by_ref3 = {c.refdes: c for c in reimp3.components}
    assert topo3.component_pin_nets[by_ref3["L5_1"].id] == {"1": "N_TOP", "2": "N_T1"}
    assert topo3.component_pin_nets[by_ref3["L5_2"].id] == {"1": "N_T1", "2": "N_T2"}
    assert topo3.component_pin_nets[by_ref3["L5_3"].id] == {"1": "N_T2", "2": "N_T3"}
    assert topo3.component_pin_nets[by_ref3["L5_4"].id] == {"1": "N_T3", "2": "0"}

    # (B) Single left-side tap (`dx=-16`) across all 4 rotations
    cp_l, bb_l = build_tapped_ind_custom_pins([{"t": 0.4, "side": "L"}])
    for rot in ("R0", "R90", "R180", "R270"):
        l_left = ComponentModel(
            id="ll",
            refdes="L9",
            type="ind",
            value="10m",
            x=256,
            y=256,
            rotation=rot,
            custom_pins=cp_l,
            custom_bbox=bb_l,
            annotations={"is_tapped_coil": True, "coil_taps": [{"t": 0.4, "side": "L"}]},
        )
        wpl = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l_left)}
        sch_l = SchematicModel(
            title=f"Left Tap {rot}",
            components=[l_left],
            labels=[
                NetLabelModel(id="a", name="VIN", x=wpl["1"][0], y=wpl["1"][1]),
                NetLabelModel(id="b", name="VTAP", x=wpl["TAP"][0], y=wpl["TAP"][1]),
                NetLabelModel(id="c", name="0", x=wpl["2"][0], y=wpl["2"][1]),
            ],
        )
        asc_l = export_ltspice_asc(sch_l)
        reimp_l = import_ltspice_asc(asc_l)
        topo_l = extract_topology(reimp_l)
        by_ref_l = {c.refdes: c for c in reimp_l.components}
        assert topo_l.component_pin_nets[by_ref_l["L9_1"].id] == {"1": "VIN", "2": "VTAP"}
        assert topo_l.component_pin_nets[by_ref_l["L9_2"].id] == {"1": "VTAP", "2": "0"}


# ---------------------------------------------------------------------------
# 4. Coupled Magnetic Groups: 2-Winding Transformer & 3-Winding IF Can
# ---------------------------------------------------------------------------

def test_2winding_vertical_iron_transformer_and_air_core_coupling():
    # Primary L1 (R0, 40mH) facing Secondary L2 (R180, 10mH)
    l1 = ComponentModel(
        id="p1",
        refdes="L1",
        type="ind",
        value="40m",
        x=160,
        y=128,
        rotation="R0",
        annotations={"magnetic_group_id": "T1", "core_type": "iron", "magnetic_axis": "V"},
    )
    l2 = ComponentModel(
        id="s1",
        refdes="L2",
        type="ind",
        value="10m",
        x=256,
        y=240,
        rotation="R180",
        annotations={"magnetic_group_id": "T1", "core_type": "iron", "magnetic_axis": "V"},
    )
    wp1 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l1)}
    wp2 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l2)}

    sch = SchematicModel(
        title="2-Winding Independent Coil Iron Transformer",
        components=[
            ComponentModel(id="v1", refdes="V1", type="voltage", value="SINE(0 1 10k) AC 1", x=64, y=128, rotation="R0"),
            l1,
            l2,
            ComponentModel(id="rload", refdes="R1", type="res", value="1k", x=352, y=128, rotation="R0"),
        ],
        labels=[
            NetLabelModel(id="g0", name="0", x=64, y=224),
            NetLabelModel(id="vin0", name="VIN", x=64, y=144),
            NetLabelModel(id="p1a", name="VIN", x=wp1["1"][0], y=wp1["1"][1]),
            NetLabelModel(id="p1b", name="0", x=wp1["2"][0], y=wp1["2"][1]),
            NetLabelModel(id="s1a", name="SEC", x=wp2["1"][0], y=wp2["1"][1]),
            NetLabelModel(id="s1b", name="0", x=wp2["2"][0], y=wp2["2"][1]),
            NetLabelModel(id="r1a", name="SEC", x=368, y=144),
            NetLabelModel(id="r1b", name="0", x=368, y=224),
        ],
    )

    cir = generate_spice_netlist(sch)
    assert "L1 VIN 0 40m" in cir
    assert "L2 SEC 0 10m" in cir
    assert _k_lines_from_cir(cir) == ["K_T1 L1 L2 0.99"]

    asc = export_ltspice_asc(sch)
    assert _k_lines_from_asc(asc) == ["K_T1 L1 L2 0.99"]

    # AC step-down ratio check with tight coupling_k=0.999 -> -6.02 dB (2:1)
    l1.annotations["coupling_k"] = 0.999
    l2.annotations["coupling_k"] = 0.999
    sim = run_simulation(SimulationRequest(schematic=sch, analysis="ac", ac_start_hz=1000, ac_stop_hz=100000))
    assert sim["success"] is True
    assert sim["ac"]["metrics"]["SEC"]["peak_db"] == pytest.approx(-6.02, abs=0.5)

    # Air core without explicit coupling_k defaults to 0.95
    l1.annotations.pop("coupling_k")
    l2.annotations.pop("coupling_k")
    l1.annotations["core_type"] = "air"
    l2.annotations["core_type"] = "air"
    assert _k_lines_from_cir(generate_spice_netlist(sch)) == ["K_T1 L1 L2 0.95"]
    assert _k_lines_from_asc(export_ltspice_asc(sch)) == ["K_T1 L1 L2 0.95"]


def test_3winding_if_can_with_center_tapped_secondary_single_unified_k():
    """
    3-winding IF can (`L1` primary, `L2` center-tapped secondary, `L3` tertiary) sharing
    `magnetic_group_id="IF1"`:
      - Emits EXACTLY ONE unified `K_IF1 L1 L2_1 L2_2 L3 0.99` in both `.cir` and `.asc`.
      - ZERO duplicate `K_L2` directives!
      - Even when tightly spaced (`x=160, 224, 288`), LTspice `.asc` round-trip keeps every
        winding & tap net cleanly isolated with ZERO shorts to neighboring windings!
    """
    cp_ct, bb_ct = build_tapped_ind_custom_pins([{"t": 0.5, "side": "R"}])
    ann_common = {"magnetic_group_id": "IF1", "core_type": "ferrite", "magnetic_axis": "V"}

    l1 = ComponentModel(id="w1", refdes="L1", type="ind", value="470u", x=160, y=128, rotation="R0", annotations=dict(ann_common))
    l2 = ComponentModel(
        id="w2",
        refdes="L2",
        type="ind",
        value="470u",
        x=224,
        y=128,
        rotation="R0",
        custom_pins=cp_ct,
        custom_bbox=bb_ct,
        annotations={**ann_common, "is_tapped_coil": True, "coil_taps": [{"t": 0.5, "side": "R"}]},
    )
    l3 = ComponentModel(id="w3", refdes="L3", type="ind", value="100u", x=304, y=240, rotation="R180", annotations=dict(ann_common))

    wp1 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l1)}
    wp2 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l2)}
    wp3 = {p["name"]: (p["x"], p["y"]) for p in get_component_world_pins(l3)}

    sch = SchematicModel(
        title="3-Winding Ferrite IF Can with Center-Tapped Secondary",
        components=[l1, l2, l3],
        labels=[
            NetLabelModel(id="p1", name="PRI_H", x=wp1["1"][0], y=wp1["1"][1]),
            NetLabelModel(id="p2", name="0", x=wp1["2"][0], y=wp1["2"][1]),
            NetLabelModel(id="s1", name="SEC_A", x=wp2["1"][0], y=wp2["1"][1]),
            NetLabelModel(id="sct", name="SEC_CT", x=wp2["TAP"][0], y=wp2["TAP"][1]),
            NetLabelModel(id="s2", name="SEC_B", x=wp2["2"][0], y=wp2["2"][1]),
            NetLabelModel(id="t1", name="TERT_H", x=wp3["1"][0], y=wp3["1"][1]),
            NetLabelModel(id="t2", name="0", x=wp3["2"][0], y=wp3["2"][1]),
        ],
    )

    # 1. SPICE netlist: EXACTLY ONE unified K directive covering all 4 inductor segments
    cir = generate_spice_netlist(sch)
    assert "L1 PRI_H 0 470u" in cir
    assert "L2_1 SEC_A SEC_CT " in cir
    assert "L2_2 SEC_CT SEC_B " in cir
    assert "L3 TERT_H 0 100u" in cir
    k_cir = _k_lines_from_cir(cir)
    assert k_cir == ["K_IF1 L1 L2_1 L2_2 L3 0.99"], f"Expected single unified K, got {k_cir}"
    assert "K_L2" not in cir

    # 2. LTspice .asc: EXACTLY ONE unified K directive, ZERO .asy files, ZERO shorts on round-trip!
    assert export_ltspice_asy_files(sch) == {}
    asc = export_ltspice_asc(sch)
    k_asc = _k_lines_from_asc(asc)
    assert k_asc == ["K_IF1 L1 L2_1 L2_2 L3 0.99"], f"Expected single unified K in .asc, got {k_asc}"
    assert "K_L2" not in asc

    reimp = import_ltspice_asc(asc)
    topo = extract_topology(reimp)
    by_ref = {c.refdes: c for c in reimp.components}
    assert set(by_ref.keys()) == {"L1", "L2_1", "L2_2", "L3"}
    assert topo.component_pin_nets[by_ref["L1"].id] == {"1": "PRI_H", "2": "0"}
    assert topo.component_pin_nets[by_ref["L2_1"].id] == {"1": "SEC_A", "2": "SEC_CT"}
    assert topo.component_pin_nets[by_ref["L2_2"].id] == {"1": "SEC_CT", "2": "SEC_B"}
    assert topo.component_pin_nets[by_ref["L3"].id] == {"1": "TERT_H", "2": "0"}

    # 3. Non-'L' refdes on grouped windings (e.g. T1A / T1B) still emit valid SPICE `L_*` names
    sch_t = SchematicModel(
        title="T-RefDes Coupled Windings",
        components=[
            ComponentModel(id="ta", refdes="T1A", type="ind", value="10m", x=128, y=128, rotation="R0", annotations={"magnetic_group_id": "MG_T1"}),
            ComponentModel(id="tb", refdes="T1B", type="ind", value="10m", x=224, y=240, rotation="R180", annotations={"magnetic_group_id": "MG_T1"}),
        ],
    )
    cir_t = generate_spice_netlist(sch_t)
    assert "L_T1A " in cir_t and "L_T1B " in cir_t
    assert _k_lines_from_cir(cir_t) == ["K_MG_T1 L_T1A L_T1B 0.99"]
    asc_t = export_ltspice_asc(sch_t)
    assert "SYMATTR InstName L_T1A" in asc_t and "SYMATTR InstName L_T1B" in asc_t
    assert _k_lines_from_asc(asc_t) == ["K_MG_T1 L_T1A L_T1B 0.99"]


# ---------------------------------------------------------------------------
# 5. Backend Vector Renderer (`gemini_layout_evaluator.py`): Left Taps & Cores
# ---------------------------------------------------------------------------

def _ink_mask_in_world_rect(
    img_rgb: np.ndarray,
    world_bounds: Tuple[float, float, float, float],
    rect_world: Tuple[float, float, float, float],
) -> np.ndarray:
    """Return boolean mask of non-background (dark) ink pixels inside `rect_world` (light theme)."""
    h, w = img_rgb.shape[:2]
    wx0, wy0, wx1, wy1 = world_bounds
    scale = min(w / (wx1 - wx0), h / (wy1 - wy0))
    ox = 0.5 * (w - (wx1 - wx0) * scale) - wx0 * scale
    oy = 0.5 * (h - (wy1 - wy0) * scale) - wy0 * scale
    rx0 = max(0, int(round(rect_world[0] * scale + ox)))
    ry0 = max(0, int(round(rect_world[1] * scale + oy)))
    rx1 = min(w, int(round(rect_world[2] * scale + ox)))
    ry1 = min(h, int(round(rect_world[3] * scale + oy)))
    crop = img_rgb[ry0:ry1, rx0:rx1]
    # Light theme background is (250, 248, 242); symbol strokes are dark navy (20, 61, 115)
    return np.mean(crop, axis=2) < 180.0


def test_backend_renderer_left_side_taps_and_magnetic_core_bars():
    # 1. Left-side tap (`dx=-16` and `dx=0`) produces crisp lead ink on the spine side
    for tap_dx in (-16, 0):
        cpins = [
            {"name": "1", "dx": 16, "dy": 16, "order": 1, "side": "T", "connected": True},
            {"name": "2", "dx": 16, "dy": 96, "order": 2, "side": "B", "connected": True},
            {"name": "TAP", "dx": tap_dx, "dy": 48, "order": 3, "side": "L", "connected": True},
        ]
        sch_tap = SchematicModel(
            title="Left Tap Render",
            components=[
                ComponentModel(
                    id="lt",
                    refdes="",
                    type="ind",
                    value="",
                    x=160,
                    y=128,
                    rotation="R0",
                    custom_pins=cpins,
                    custom_bbox=[-16, 16, 48, 96],
                )
            ],
        )
        wb = (112.0, 112.0, 240.0, 256.0)
        img = np.asarray(render_schematic_panel(sch_tap, 320, 360, wb, theme="light"))
        # Lead spans x in [160 + tap_dx, 160 + 16] at y = 128 + 48 = 176
        lead_x0 = 160.0 + tap_dx + 3.0
        lead_x1 = 160.0 + 13.0
        ink = _ink_mask_in_world_rect(img, wb, (lead_x0, 173.0, lead_x1, 179.0))
        assert int(ink.sum()) > 10, f"Expected spine-side tap ink for dx={tap_dx}, got {int(ink.sum())}"

    # 2. Core bars (`iron`, `ferrite`, `tuning_slug`, `air`) in gap between facing R0 & R180 windings
    # L1 (R0) at x=128, y=128 -> winding body x=[144..154], y=[152..216]
    # L2 (R180) at x=224, y=240 -> winding body x=[198..208], y=[152..216]
    # Exact gap: x in [154..198], center x=176, axial span y in [152..216]
    wb_core = (112.0, 112.0, 256.0, 256.0)
    core_counts = {}
    for core_type in ("iron", "ferrite", "tuning_slug", "air"):
        ann = {"magnetic_group_id": "G1", "core_type": core_type, "magnetic_axis": "V"}
        sch_c = SchematicModel(
            title=f"Core {core_type}",
            components=[
                ComponentModel(id="c1", refdes="", type="ind", value="", x=128, y=128, rotation="R0", annotations=dict(ann)),
                ComponentModel(id="c2", refdes="", type="ind", value="", x=224, y=240, rotation="R180", annotations=dict(ann)),
            ],
        )
        img_c = np.asarray(render_schematic_panel(sch_c, 360, 360, wb_core, theme="light"))
        gap_ink = _ink_mask_in_world_rect(img_c, wb_core, (166.0, 156.0, 186.0, 212.0))
        core_counts[core_type] = int(gap_ink.sum())

    assert core_counts["air"] == 0, f"Air core should draw ZERO pixels in gap, got {core_counts['air']}"
    assert core_counts["iron"] > 100, f"Iron core should draw twin solid bars, got {core_counts['iron']}"
    assert 20 < core_counts["ferrite"] < core_counts["iron"], (
        f"Ferrite dashed bar ink ({core_counts['ferrite']}) should be > 20 and < iron ({core_counts['iron']})"
    )
    assert core_counts["tuning_slug"] > core_counts["ferrite"], (
        f"Tuning slug (dashed + arrow) ink ({core_counts['tuning_slug']}) should exceed ferrite ({core_counts['ferrite']})"
    )

    # 3. Horizontal coupled pair (`R90` + `R270`) renders horizontal iron core bar in Y gap
    # L1 (R90) at x=240, y=128 -> winding body x=[152..216], y=[144..154]
    # L2 (R270) at x=128, y=224 -> winding body x=[152..216], y=[198..208]
    # Exact Y gap: y in [154..198], center y=176
    ann_h = {"magnetic_group_id": "GH1", "core_type": "iron", "magnetic_axis": "H"}
    sch_h = SchematicModel(
        title="Horizontal Iron Core",
        components=[
            ComponentModel(id="ch1", refdes="", type="ind", value="", x=240, y=128, rotation="R90", annotations=dict(ann_h)),
            ComponentModel(id="ch2", refdes="", type="ind", value="", x=128, y=224, rotation="R270", annotations=dict(ann_h)),
        ],
    )
    img_h = np.asarray(render_schematic_panel(sch_h, 360, 360, wb_core, theme="light"))
    gap_h_ink = _ink_mask_in_world_rect(img_h, wb_core, (156.0, 166.0, 212.0, 186.0))
    assert int(gap_h_ink.sum()) > 100


# ---------------------------------------------------------------------------
# 6. Frontend ES Module Runtime Verification (`symbols.js` & `canvas.js`)
# ---------------------------------------------------------------------------

def test_frontend_symbols_js_syntax_taps_bbox_and_magnetic_cores():
    sym_src = (ROOT / "frontend" / "js" / "symbols.js").read_text(encoding="utf-8")
    canvas_src = (ROOT / "frontend" / "js" / "canvas.js").read_text(encoding="utf-8")
    assert "export function drawMagneticCores" in sym_src
    assert "drawMagneticCores" in canvas_src

    if not JSC_PATH.exists():
        pytest.skip("JavaScriptCore CLI (jsc) not present on host")

    script = r"""
import {
  drawComponent,
  drawMagneticCores,
  getWorldBBox,
  getWorldPins,
} from "./frontend/js/symbols.js";
import "./frontend/js/canvas.js";

function makeMockCtx() {
  const strokes = [];
  const fills = [];
  let dash = [];
  let path = [];
  return {
    strokes,
    fills,
    strokeStyle: "",
    fillStyle: "",
    lineWidth: 1,
    lineCap: "butt",
    lineJoin: "miter",
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    save() {},
    restore() {},
    setLineDash(d) { dash = [...d]; },
    beginPath() { path = []; },
    moveTo(x, y) { path.push(["M", x, y]); },
    lineTo(x, y) { path.push(["L", x, y]); },
    closePath() { path.push(["Z"]); },
    arc(x, y, r) { path.push(["A", x, y, r]); },
    roundRect(x, y, w, h) { path.push(["RR", x, y, w, h]); },
    strokeRect(x, y, w, h) { strokes.push({ dash: [...dash], path: [["SR", x, y, w, h]] }); },
    stroke() { strokes.push({ dash: [...dash], path: [...path] }); },
    fill() { fills.push({ path: [...path] }); },
    fillText() {},
    measureText(s) { return { width: String(s).length * 8 }; },
  };
}

// 1. Multi-side taps including dx=0 (falsy zero!) and dx=-16 + bbox coverage
const comp = {
  id: "l_mix",
  refdes: "L1",
  type: "ind",
  value: "10m",
  x: 200,
  y: 100,
  rotation: "R0",
  custom_pins: [
    { name: "1", dx: 16, dy: 16, order: 1, side: "T", connected: true },
    { name: "2", dx: 16, dy: 96, order: 2, side: "B", connected: true },
    { name: "TAP1", dx: -16, dy: 32, order: 3, side: "L", connected: true },
    { name: "TAP2", dx: 0, dy: 48, order: 4, side: "L", connected: true },
    { name: "TAP3", dx: 48, dy: 80, order: 5, side: "R", connected: true },
  ],
};
const wpins = getWorldPins(comp, {});
const bb = getWorldBBox(comp, {});
const ctx1 = makeMockCtx();
drawComponent(ctx1, comp, {}, { lightMode: false });

function hasSeg(strokes, x1, y1, x2, y2) {
  return strokes.some((s) =>
    s.path.length >= 2 &&
    s.path[0][0] === "M" && s.path[1][0] === "L" &&
    Math.abs(s.path[0][1] - x1) < 1e-4 &&
    Math.abs(s.path[0][2] - y1) < 1e-4 &&
    Math.abs(s.path[1][1] - x2) < 1e-4 &&
    Math.abs(s.path[1][2] - y2) < 1e-4
  );
}

// 2. Magnetic core rendering across iron / ferrite / tuning_slug / air & 3-winding IF can
function runCores(coreType, axis = "V", threeWinding = false) {
  const ctx = makeMockCtx();
  const comps = axis === "V"
    ? [
        { id: "c1", type: "ind", x: 128, y: 128, rotation: "R0", annotations: { magnetic_group_id: "G", core_type: coreType, magnetic_axis: "V" } },
        { id: "c2", type: "ind", x: 224, y: 240, rotation: "R180", annotations: { magnetic_group_id: "G", core_type: coreType, magnetic_axis: "V" } },
      ]
    : [
        { id: "h1", type: "ind", x: 240, y: 128, rotation: "R90", annotations: { magnetic_group_id: "GH", core_type: coreType, magnetic_axis: "H" } },
        { id: "h2", type: "ind", x: 128, y: 224, rotation: "R270", annotations: { magnetic_group_id: "GH", core_type: coreType, magnetic_axis: "H" } },
      ];
  if (threeWinding) {
    comps.push({ id: "c3", type: "ind", x: 288, y: 128, rotation: "R0", annotations: { magnetic_group_id: "G", core_type: coreType, magnetic_axis: "V" } });
  }
  drawMagneticCores(ctx, { components: comps }, { lightMode: false });
  return { strokes: ctx.strokes, fills: ctx.fills };
}

const out = {
  pinCount: wpins.length,
  bb,
  allPinsInBBox: wpins.every((p) => p.x >= bb.x0 && p.x <= bb.x1 && p.y >= bb.y0 && p.y <= bb.y1),
  tap1LeftSeg: hasSeg(ctx1.strokes, 216, 132, 184, 132),
  tap2ZeroDxSeg: hasSeg(ctx1.strokes, 216, 148, 200, 148),
  tap3RightSeg: hasSeg(ctx1.strokes, 226, 180, 248, 180),
  ironV: runCores("iron", "V"),
  ironH: runCores("iron", "H"),
  ferriteV: runCores("ferrite", "V"),
  slugV: runCores("tuning_slug", "V"),
  airV: runCores("air", "V"),
  ifCan3: runCores("iron", "V", true),
};
print(JSON.stringify(out));
"""
    res = subprocess.run(
        [str(JSC_PATH), "-m", "-e", script],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout.strip().splitlines()[-1])

    assert data["pinCount"] == 5
    assert data["allPinsInBBox"] is True
    assert data["bb"] == {"x0": 184, "y0": 116, "x1": 248, "y1": 196}
    assert data["tap1LeftSeg"] is True, "Left tap dx=-16 must connect spine x=16 -> -16"
    assert data["tap2ZeroDxSeg"] is True, "Left tap dx=0 must connect spine x=16 -> 0 (not falsy 48!)"
    assert data["tap3RightSeg"] is True, "Right tap dx=48 must connect bulge x=26 -> 48"

    # Iron vertical: 2 solid parallel lines centered around x=176 (173 and 179), y=152..216
    assert len(data["ironV"]["strokes"]) == 2
    assert all(s["dash"] == [] for s in data["ironV"]["strokes"])
    iron_xs = sorted(s["path"][0][1] for s in data["ironV"]["strokes"])
    assert iron_xs == pytest.approx([173.0, 179.0])
    assert data["ironV"]["strokes"][0]["path"][0][2] == pytest.approx(152.0)
    assert data["ironV"]["strokes"][0]["path"][1][2] == pytest.approx(216.0)

    # Iron horizontal: 2 solid parallel lines centered around y=176 (173 and 179), x=152..216
    assert len(data["ironH"]["strokes"]) == 2
    iron_ys = sorted(s["path"][0][2] for s in data["ironH"]["strokes"])
    assert iron_ys == pytest.approx([173.0, 179.0])

    # Ferrite: dashed parallel lines
    assert len(data["ferriteV"]["strokes"]) == 2
    assert all(s["dash"] == [6, 4] for s in data["ferriteV"]["strokes"])

    # Tuning slug: 2 dashed core lines + solid diagonal shaft + filled arrowhead
    assert len(data["slugV"]["strokes"]) == 4
    assert sum(1 for s in data["slugV"]["strokes"] if s["dash"] == [6, 4]) == 2
    assert sum(1 for s in data["slugV"]["strokes"] if s["dash"] == []) == 2
    assert len(data["slugV"]["fills"]) == 1

    # Air core: ZERO strokes
    assert len(data["airV"]["strokes"]) == 0

    # 3-winding IF can: 2 gaps -> 4 solid iron lines
    assert len(data["ifCan3"]["strokes"]) == 4
