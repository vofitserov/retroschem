"""
Tapped-Inductor Symbol Geometry, SPICE Netlist, LTspice Export/Import & MNA Simulation Tests.
"""

from __future__ import annotations

from pathlib import Path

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
from backend.simulator import run_simulation
from backend.vintage_library import (
    GRID_SIZE,
    SYMBOL_LIBRARY,
    build_tapped_ind_custom_pins,
    get_world_pins,
    is_tapped_inductor,
    split_tapped_inductance,
)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Vintage Library, SPICE Netlist, LTspice .asc Export/Import & MNA Simulation
# ---------------------------------------------------------------------------

def test_tapped_inductor_symbol_grid_and_spice_ltspice_mna_simulation():
    """
    Verify:
      - `SYMBOL_LIBRARY["ind"]` stays 100% backwards-compatible (2 pins).
      - `SYMBOL_LIBRARY["ind_tapped"]` and `build_tapped_ind_custom_pins()` are 100% 16px-grid aligned.
      - SPICE netlist emits 2 coupled halves `L1_1`, `L1_2` + `K_L1` with exact turns-ratio split.
      - LTspice `.asc` export splits into 2 `SYMBOL ind` halves + tap wires + `K_L1` across ALL
        4 rotations (`R0`, `R90`, `R180`, `R270`), produces ZERO `.asy` BLOCK files, and round-trips
        with exact shared tap node connectivity!
      - MNA AC simulation produces exact autotransformer divider voltage at TAP (`0.50V` @ `t=0.5`,
        `0.70V` @ `t=0.3`), and transient simulation converges cleanly!
    """
    # 1. Backwards-compatible `ind` + 16px-grid `ind_tapped` & `build_tapped_ind_custom_pins`
    assert len(SYMBOL_LIBRARY["ind"].pins) == 2
    assert "ind_tapped" in SYMBOL_LIBRARY
    for sym_key in ("ind", "ind_tapped"):
        for pin in SYMBOL_LIBRARY[sym_key].pins:
            assert pin.dx % GRID_SIZE == 0 and pin.dy % GRID_SIZE == 0

    cp1, cb1 = build_tapped_ind_custom_pins([{"name": "tap", "t": 0.5}])
    assert [p["name"] for p in cp1] == ["1", "2", "TAP"]
    assert all(p["dx"] % GRID_SIZE == 0 and p["dy"] % GRID_SIZE == 0 for p in cp1)
    assert cb1 == [0, 16, 48, 96]

    cp2, _ = build_tapped_ind_custom_pins([{"name": "tap1", "t": 0.33}, {"name": "tap2", "t": 0.67}])
    assert [p["name"] for p in cp2] == ["1", "2", "TAP1", "TAP2"]

    l1, l2, k = split_tapped_inductance(10e-3, tap_fraction=0.5, k=0.99)
    assert l1 == pytest.approx(2.5e-3, rel=1e-6)
    assert l2 == pytest.approx(2.5e-3, rel=1e-6)
    assert k == pytest.approx(0.99)

    def _build_tapped_circuit(comp_type: str, tap_frac: float, rotation: str = "R0") -> SchematicModel:
        custom_pins, custom_bbox = build_tapped_ind_custom_pins([{"name": "tap", "t": tap_frac}])
        l_comp = ComponentModel(
            id="l1",
            refdes="L1",
            type=comp_type,
            value="10m",
            x=256,
            y=128,
            rotation=rotation,
            custom_pins=custom_pins if comp_type == "ind" else None,
            custom_bbox=custom_bbox if comp_type == "ind" else None,
            params={"tap_fraction": tap_frac},
            annotations={"is_tapped_coil": True, "coil_taps": [{"name": "tap", "t": tap_frac}]},
        )
        assert is_tapped_inductor(l_comp)
        wp = {p["name"]: (p["x"], p["y"]) for p in get_world_pins(l_comp.type, l_comp.x, l_comp.y, l_comp.rotation, custom_pins=l_comp.custom_pins)}
        p1x, p1y = wp["1"]
        p2x, p2y = wp["2"]
        ptx, pty = wp["TAP"]
        return SchematicModel(
            title="Tapped Inductor Autotransformer Test",
            components=[
                ComponentModel(id="v1", refdes="V1", type="voltage", value="SINE(0 1 10k) AC 1", x=64, y=128, rotation="R0"),
                ComponentModel(id="rsrc", refdes="R1", type="res", value="10", x=128, y=128, rotation="R270"),
                l_comp,
                ComponentModel(id="rload", refdes="R2", type="res", value="1Meg", x=448, y=144, rotation="R0"),
            ],
            wires=[
                # Ground return bus cleanly below L1's footprint (y=256)
                WireModel(id="w_v1_g", x1=64, y1=224, x2=64, y2=256),
                WireModel(id="w_g_bus", x1=64, y1=256, x2=464, y2=256),
                WireModel(id="w_r2_g", x1=464, y1=240, x2=464, y2=256),
            ],
            labels=[
                NetLabelModel(id="lg0", name="0", x=64, y=256),
                NetLabelModel(id="l_vs", name="VSRC", x=64, y=144),
                NetLabelModel(id="l_r1a", name="VSRC", x=144, y=112),
                NetLabelModel(id="l_r1b", name="VIN", x=224, y=112),
                NetLabelModel(id="l_p1", name="VIN", x=p1x, y=p1y),
                NetLabelModel(id="l_p2", name="0", x=p2x, y=p2y),
                NetLabelModel(id="l_tap", name="VTAP", x=ptx, y=pty),
                NetLabelModel(id="l_r2t", name="VTAP", x=464, y=160),
            ],
        )

    # 2. SPICE netlist & AC autotransformer divider for BOTH `ind` (custom_pins) & `ind_tapped`
    for ctype, t_frac, exp_ratio in (("ind", 0.5, 0.50), ("ind_tapped", 0.3, 0.70)):
        sch = _build_tapped_circuit(ctype, t_frac, rotation="R0")
        cir = generate_spice_netlist(sch)
        assert "* Tapped Inductor L1" in cir
        assert "L1_1 VIN VTAP " in cir
        assert "L1_2 VTAP 0 " in cir
        assert "K_L1 L1_1 L1_2 0.99" in cir

        # MNA AC sweep at 10 kHz: reactive impedance jw*10mH ≈ 628 ohm >> 10 ohm source
        sim = run_simulation(
            SimulationRequest(
                schematic=sch,
                analysis="all",
                ac_start_hz=1000.0,
                ac_stop_hz=100_000.0,
                ac_points_per_dec=10,
                tran_stop_ms=0.5,
                tran_steps=80,
            )
        )
        assert sim["success"] is True, f"Sim failed: {sim.get('error')}"
        assert sim["op"]["converged"] is True
        freqs = sim["ac"]["frequencies_hz"]
        idx_10k = min(range(len(freqs)), key=lambda i: abs(freqs[i] - 10_000.0))
        vin_db = sim["ac"]["magnitude_db"]["VIN"][idx_10k]
        vtap_db = sim["ac"]["magnitude_db"]["VTAP"][idx_10k]
        ratio = 10.0 ** ((vtap_db - vin_db) / 20.0)
        assert ratio == pytest.approx(exp_ratio, abs=0.03), (
            f"Expected autotransformer tap ratio {exp_ratio} for t={t_frac}, got {ratio:.4f}"
        )

    # 3. LTspice .asc export & round-trip connectivity across ALL 4 rotations (R0, R90, R180, R270)
    for rot in ("R0", "R90", "R180", "R270"):
        sch_r = _build_tapped_circuit("ind", 0.5, rotation=rot)
        asy_map = export_ltspice_asy_files(sch_r)
        assert asy_map == {}, f"Tapped inductor must NOT emit custom .asy BLOCK file, got {list(asy_map)}"
        asc = export_ltspice_asc(sch_r)
        assert "SYMATTR InstName L1_1" in asc
        assert "SYMATTR InstName L1_2" in asc
        assert "!K_L1 L1_1 L1_2 0.99" in asc
        assert ";TappedInd L1 10m (tap=50%)" in asc

        # Re-import .asc and confirm exact shared-tap connectivity!
        reimp = import_ltspice_asc(asc)
        topo = extract_topology(reimp)
        by_ref = {c.refdes: c for c in reimp.components}
        assert "L1_1" in by_ref and "L1_2" in by_ref
        l1_nets = topo.component_pin_nets[by_ref["L1_1"].id]
        l2_nets = topo.component_pin_nets[by_ref["L1_2"].id]
        assert l1_nets["1"] == "VIN", f"rot={rot}: L1_1.1 expected VIN, got {l1_nets}"
        assert l1_nets["2"] == "VTAP", f"rot={rot}: L1_1.2 expected VTAP, got {l1_nets}"
        assert l2_nets["1"] == "VTAP", f"rot={rot}: L1_2.1 expected VTAP, got {l2_nets}"
        assert l2_nets["2"] == "0", f"rot={rot}: L1_2.2 expected 0, got {l2_nets}"

    # 4. Frontend symbols.js check
    sym_js = (ROOT / "frontend" / "js" / "symbols.js").read_text(encoding="utf-8")
    assert "ind_tapped" in sym_js
    assert "is_tapped_coil" in sym_js
