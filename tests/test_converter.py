"""End-to-end automated test suite for RetroSchem backend, CV, LTspice .asc, ERC, and MNA simulator."""

from __future__ import annotations

import math
import pytest
from fastapi.testclient import TestClient

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.erc_validator import auto_fix_schematic, run_erc
from backend.ltspice_asc import export_ltspice_asc, import_ltspice_asc
from backend.main import app
from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    SimulationRequest,
    WireModel,
)
from backend.netlist import extract_topology
from backend.sample_circuits import SAMPLE_CIRCUITS, render_vintage_schematic_gif
from backend.simulator import run_simulation
from backend.vintage_library import normalize_vintage_value, parse_spice_value

client = TestClient(app)


def test_vintage_value_parsing():
    assert parse_spice_value("4K7") == pytest.approx(4700.0)
    assert parse_spice_value("2u2") == pytest.approx(2.2e-6)
    assert parse_spice_value("4R7") == pytest.approx(4.7)
    assert parse_spice_value("1Meg") == pytest.approx(1e6)
    assert parse_spice_value("100uF") == pytest.approx(100e-6)
    assert parse_spice_value("22pF") == pytest.approx(22e-12)
    assert parse_spice_value("10mH") == pytest.approx(10e-3)
    assert normalize_vintage_value("4K7", "res") == "4.7k"


def test_wire_crossing_vs_junction_rules():
    """Orthogonal crossing wires must NOT short unless an explicit junction dot is present."""
    base_wires = [
        WireModel(id="w1", x1=0, y1=64, x2=128, y2=64),
        WireModel(id="w2", x1=64, y1=0, x2=64, y2=128),
    ]
    sch_no_junc = SchematicModel(wires=base_wires)
    topo_no = extract_topology(sch_no_junc)
    assert topo_no.point_to_net[(0, 64)] != topo_no.point_to_net[(64, 0)]

    sch_with_junc = SchematicModel(wires=base_wires, junctions=[JunctionModel(x=64, y=64)])
    topo_yes = extract_topology(sch_with_junc)
    assert topo_yes.point_to_net[(0, 64)] == topo_yes.point_to_net[(64, 0)]

    # Exporting to LTspice .asc splits the 4-way junction into 4 meeting wires so LTspice connects them
    asc_no = export_ltspice_asc(sch_no_junc)
    asc_yes = export_ltspice_asc(sch_with_junc)
    assert asc_no.count("WIRE ") == 2
    assert asc_yes.count("WIRE ") == 4


def test_erc_and_autofix():
    # Missing GND, duplicate RefDes R1, vintage 4K7 value
    sch = SchematicModel(
        components=[
            ComponentModel(id="c1", refdes="V1", type="voltage", value="10", x=64, y=64),
            ComponentModel(id="c2", refdes="R1", type="res", value="4K7", x=144, y=64),
            ComponentModel(id="c3", refdes="R1", type="res", value="10k", x=224, y=64),
        ],
        wires=[
            WireModel(id="w1", x1=64, y1=80, x2=160, y2=80),
            WireModel(id="w2", x1=160, y1=80, x2=240, y2=80),
            WireModel(id="w3", x1=64, y1=160, x2=160, y2=160),
            WireModel(id="w4", x1=160, y1=160, x2=240, y2=160),
        ],
    )
    erc = run_erc(sch)
    codes = {i.code for i in erc.issues}
    assert "NO_GROUND" in codes
    assert "DUPLICATE_REFDES" in codes
    assert "VINTAGE_NOTATION" in codes

    fixed, changes = auto_fix_schematic(sch)
    assert len(changes) >= 3
    erc2 = run_erc(fixed)
    assert erc2.valid


def test_all_vintage_samples_simulate_and_roundtrip_asc():
    for sid, info in SAMPLE_CIRCUITS.items():
        sch = info["builder"]()
        erc = run_erc(sch)
        assert erc.valid, f"{sid} ERC failed: {erc.issues}"

        # LTspice .asc export & round-trip import
        asc = export_ltspice_asc(sch)
        assert asc.startswith("Version 4\n")
        sch_rt = import_ltspice_asc(asc)
        assert len(sch_rt.components) == len(sch.components)
        assert run_erc(sch_rt).valid

        # Full DC + AC + Transient simulation
        sim = run_simulation(SimulationRequest(schematic=sch, analysis="all", tran_stop_ms=info["tran_stop_ms"]))
        assert sim["success"] is True
        assert sim["op"]["converged"] is True
        assert sim["tran"]["converged_ratio"] >= 0.95

        if sid == "ce_preamp":
            # 2N2222 biased in active region (~2.8mA, Vce ~4.4V) with high audio gain
            assert 4.0 < sim["op"]["node_voltages"]["N001"] < 7.5
            assert sim["ac"]["metrics"]["OUT"]["peak_db"] > 35.0
            assert sim["tran"]["stats"]["OUT"]["v_pp"] > 3.0
        elif sid == "opamp_lpf":
            # Textbook +20dB gain and ~1.59kHz -3dB corner
            assert sim["ac"]["metrics"]["OUT"]["peak_db"] == pytest.approx(20.0, abs=0.4)
            assert 1300.0 < sim["ac"]["metrics"]["OUT"]["f_high_3db_hz"] < 1900.0
        elif sid == "zener_psu":
            # 1N4733A clamps VREG near 5.1V while VRECT reaches ~13V
            assert 4.8 < sim["tran"]["stats"]["VREG"]["v_max"] < 5.4
            assert sim["tran"]["stats"]["VRECT"]["v_max"] > 12.0
        elif sid == "jfet_clipper":
            # Symmetric diode soft-clipping keeps output peak near ~0.5V
            assert 0.35 < sim["tran"]["stats"]["OUT"]["v_max"] < 0.75
            assert -0.75 < sim["tran"]["stats"]["OUT"]["v_min"] < -0.35


def test_transformer_ac_step_down_and_asc_export():
    """Verify 2:1 voltage step-down transformer (Lp=40m, Ls=10m, k=0.999) in AC + LTspice export."""
    sch = SchematicModel(
        title="2:1 Vintage Audio Transformer",
        components=[
            ComponentModel(id="c1", refdes="V1", type="voltage", value="SINE(0 1 1k) AC 1", x=64, y=64),
            ComponentModel(id="c2", refdes="T1", type="transformer", value="40m:10m k=0.999", x=160, y=64),
            ComponentModel(id="c3", refdes="R1", type="res", value="1k", x=272, y=64),
        ],
        wires=[
            WireModel(id="w1", x1=64, y1=80, x2=160, y2=80),
            WireModel(id="w2", x1=64, y1=160, x2=160, y2=160),
            WireModel(id="w3", x1=224, y1=80, x2=288, y2=80),
            WireModel(id="w4", x1=224, y1=160, x2=288, y2=160),
        ],
        labels=[
            NetLabelModel(id="l1", name="0", x=64, y=160),
            NetLabelModel(id="l2", name="0", x=288, y=160),
            NetLabelModel(id="l3", name="SEC", x=256, y=80),
        ],
    )
    asc = export_ltspice_asc(sch)
    assert "K_T1 L_T1_P L_T1_S" in asc

    sim = run_simulation(SimulationRequest(schematic=sch, analysis="ac", ac_start_hz=100, ac_stop_hz=100000))
    assert sim["success"] is True
    # 2:1 turns ratio -> -6.02 dB at midband (10 kHz)
    assert sim["ac"]["metrics"]["SEC"]["peak_db"] == pytest.approx(-6.02, abs=0.5)


def test_offline_opencv_gif_extraction_api():
    """Feed a real palette-indexed vintage .gif through POST /api/extract and verify detection."""
    sch = SAMPLE_CIRCUITS["ce_preamp"]["builder"]()
    gif_bytes = render_vintage_schematic_gif(sch)
    assert gif_bytes[:6] in (b"GIF87a", b"GIF89a")

    resp = client.post(
        "/api/extract",
        files={"file": ("ce_preamp_1974.gif", gif_bytes, "image/gif")},
        data={"threshold_offset": "12", "denoise_strength": "1", "enable_ocr": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["format"] == "GIF"
    assert body["meta"]["components_detected"] >= 9
    assert body["meta"]["wire_segments_detected"] >= 15
    comp_types = {c["type"] for c in body["schematic"]["components"]}
    assert "npn" in comp_types
    assert "res" in comp_types
    assert body["asc"].startswith("Version 4\n")
    assert body["previews"]["detections"].startswith("data:image/png;base64,")


def test_api_endpoints_health_library_samples_and_import():
    assert client.get("/api/health").status_code == 200
    lib = client.get("/api/library").json()
    assert "npn" in lib["symbols"] and "2N2222" in lib["models"]

    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) == 4

    gif_resp = client.get("/api/samples/opamp_lpf/gif")
    assert gif_resp.status_code == 200
    assert gif_resp.content[:6] in (b"GIF87a", b"GIF89a")

    load_resp = client.post("/api/samples/opamp_lpf/load?mode=reference")
    assert load_resp.status_code == 200
    asc = load_resp.json()["asc"]

    imp_resp = client.post("/api/import/asc", json={"asc_text": asc, "title": "Roundtrip"})
    assert imp_resp.status_code == 200
    assert imp_resp.json()["erc"]["valid"] is True
