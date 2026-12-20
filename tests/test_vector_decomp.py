"""
Comprehensive end-to-end test suite for the 4-stage vector circuit decomposition engine,
new IC & Antenna symbols, unified multi-coil transformer grouping, joint OCR annotation
(RefDes + Value + Part Number), vector SVG / preview APIs, and SPICE / LTspice / MNA integration.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.cv_pipeline import extract_schematic_from_gif
from backend.erc_validator import run_erc
from backend.ltspice_asc import export_ltspice_asc, import_ltspice_asc
from backend.main import app
from backend.models import (
    CVOptions,
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    SimulationRequest,
    WireModel,
)
from backend.netlist import extract_topology, generate_spice_netlist
from backend.simulator import run_simulation
from backend.vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS, normalize_vintage_value, parse_spice_value

REAL_DIR = Path(__file__).resolve().parent.parent / "schematics"
PIONEER_PATH = REAL_DIR / "pioneer_sx550_overview.jpg"

client = TestClient(app)


def _canvas_to_gif_bytes(canvas: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(canvas).convert("P").save(buf, format="GIF")
    return buf.getvalue()


def _extract_real_via_api(filename: str) -> dict:
    path = REAL_DIR / filename
    assert path.exists(), f"Missing real circuit fixture: {path}"
    raw = path.read_bytes()
    resp = client.post(
        "/api/extract",
        files={"file": (filename, raw, "image/gif")},
        data={"threshold_offset": "12", "denoise_strength": "1", "enable_ocr": "true"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_library_exposes_ic_antenna_and_vintage_ic_models():
    """Verify /api/library exposes ic & antenna symbols and newly added vintage IC + BC338 models."""
    resp = client.get("/api/library")
    assert resp.status_code == 200
    lib = resp.json()

    assert "ic" in lib["symbols"]
    assert "antenna" in lib["symbols"]
    assert len(lib["symbols"]["ic"]["pins"]) == 4
    assert len(lib["symbols"]["antenna"]["pins"]) == 1
    assert lib["symbols"]["ic"]["prefix"] == "IC"
    assert lib["symbols"]["antenna"]["prefix"] == "ANT"

    for model_name in ("HA1137", "HA1156W", "HA1138", "TA7136P", "NE555", "LM386", "BC338"):
        assert model_name in lib["models"], f"Missing vintage model {model_name}"
        assert model_name in VINTAGE_MODELS

    assert normalize_vintage_value("HA1137", "ic") == "HA1137"
    assert normalize_vintage_value("300Ω", "antenna") == "300Ω"
    assert normalize_vintage_value("SINE(0 0.01 1Meg) AC 1", "antenna") == "SINE(0 0.01 1Meg) AC 1"


def test_api_extract_and_sample_load_return_vector_summary_svg_and_preview():
    """Verify all 4 stages via POST /api/extract and /api/samples/{id}/load return vectors preview, summary & SVG."""
    body = _extract_real_via_api("te_PhaseShiftOsc-2.gif")

    # Vector summary schema & non-zero primitives
    vs = body["vector_summary"]
    for key in ("total_segments", "wire_segments", "symbol_segments", "arcs", "circles", "rects", "triangles", "junctions"):
        assert key in vs, f"Missing key {key} in vector_summary"
    assert vs["wire_segments"] >= 20
    assert vs["symbol_segments"] >= 50
    assert vs["total_segments"] == vs["wire_segments"] + vs["symbol_segments"]

    # Valid standalone SVG
    svg = body["vector_svg"]
    assert isinstance(svg, str) and svg.startswith("<svg ") and svg.strip().endswith("</svg>")
    assert "<line " in svg

    # Vectors diagnostic PNG preview
    assert body["previews"]["vectors"].startswith("data:image/png;base64,")

    # Sample load endpoint also exposes vector_summary, vector_svg, and previews.vectors
    sample_resp = client.post("/api/samples/ce_preamp/load?mode=cv")
    assert sample_resp.status_code == 200
    sbody = sample_resp.json()
    assert sbody["vector_summary"]["total_segments"] > 0
    assert sbody["vector_svg"].startswith("<svg ")
    assert sbody["previews"]["vectors"].startswith("data:image/png;base64,")


def test_vector_decomp_phase_shift_oscillator_full_annotation():
    """te_PhaseShiftOsc-2.gif: all 6 resistors, caps, Q1 with part_number='BC109' & orig_refdes='TR1'."""
    body = _extract_real_via_api("te_PhaseShiftOsc-2.gif")
    comps = body["schematic"]["components"]
    by_ref = {c["refdes"]: c for c in comps}

    expected_res = {
        "R1": "100k",
        "R2": "22k",
        "R3": "3.3k",
        "R4": "3.3k",
        "R5": "3.9k",
        "R6": "1k",
    }
    for ref, val in expected_res.items():
        assert ref in by_ref, f"Missing resistor {ref}"
        assert by_ref[ref]["type"] == "res"
        assert by_ref[ref]["value"] == val

    for cap_ref in ("C1", "C2", "C3"):
        assert by_ref[cap_ref]["type"] == "cap"
        assert by_ref[cap_ref]["value"] == "10n"
    assert by_ref["C4"]["type"] == "polcap" and by_ref["C4"]["value"] == "47u"
    assert by_ref["C5"]["type"] == "cap" and by_ref["C5"]["value"] == "100n"

    q1 = by_ref["Q1"]
    assert q1["type"] == "npn"
    assert q1["part_number"] == "BC109"
    assert q1["model"] == "BC109"
    assert q1["annotations"].get("orig_refdes") == "TR1"
    assert "vector_evidence" in q1["annotations"]


def test_vector_decomp_esp_p06_ne5532_opamps():
    """esp_p06-f1.gif: both NE5532 op-amps annotated with refdes (U1A, U2A) and part_number='NE5532'."""
    body = _extract_real_via_api("esp_p06-f1.gif")
    by_ref = {c["refdes"]: c for c in body["schematic"]["components"]}

    for ref in ("U1A", "U2A"):
        assert ref in by_ref, f"Missing op-amp {ref}"
        assert by_ref[ref]["type"] == "opamp2"
        assert by_ref[ref]["part_number"] == "NE5532"
        assert by_ref[ref]["model"] == "NE5532"

    assert by_ref["R2L"]["value"] == "2.2k"
    assert by_ref["R4L"]["value"] == "180k"
    assert by_ref["C1L"]["type"] == "cap" and by_ref["C1L"]["value"] == "22n"


def test_vector_decomp_esp_p37_uncircled_bjts_and_triangle_grounds():
    """esp_p37-fig1.gif: uncircled BJTs BC559/BC549 + downward-triangle grounds."""
    body = _extract_real_via_api("esp_p37-fig1.gif")
    comps = body["schematic"]["components"]

    pnp_559 = [c for c in comps if c["type"] == "pnp" and c.get("part_number") == "BC559"]
    npn_549 = [c for c in comps if c["type"] == "npn" and c.get("part_number") == "BC549"]
    assert len(pnp_559) >= 1
    assert len(npn_549) >= 1
    assert pnp_559[0]["annotations"].get("circled") is False
    assert npn_549[0]["annotations"].get("circled") is False

    gnd_labels = [l for l in body["schematic"]["labels"] if l["name"] == "0"]
    assert len(gnd_labels) >= 3


def test_vector_decomp_blocking_oscillator_unified_transformer():
    """te_BlockingOscillator.gif: unified multi-coil transformer (winding_count>=2, core_type='iron'), NOT split."""
    body = _extract_real_via_api("te_BlockingOscillator.gif")
    comps = body["schematic"]["components"]

    txs = [c for c in comps if c["type"] == "transformer"]
    assert len(txs) == 1, f"Expected 1 unified transformer, got {txs}"
    tx = txs[0]
    assert tx["annotations"].get("winding_count", 0) >= 2
    assert tx["annotations"].get("core_type") == "iron"

    # Confirm no separate inductor overlaps the unified transformer bbox in schematic area
    tx_box = tx["source_bbox"]
    assert tx_box is not None
    tx_x0, tx_y0, tx_w, tx_h = tx_box
    for c in comps:
        if c["type"] == "ind" and c.get("source_bbox"):
            ix, iy, iw, ih = c["source_bbox"]
            overlaps_tx = not (ix + iw < tx_x0 or ix > tx_x0 + tx_w or iy + ih < tx_y0 or iy > tx_y0 + tx_h)
            assert not overlaps_tx, f"Transformer was split into overlapping inductor {c}"

    # Verify BC338 NPN transistor and LTspice transformer export directives/comments
    bc338s = [c for c in comps if c.get("part_number") == "BC338"]
    assert len(bc338s) >= 1
    assert bc338s[0]["type"] == "npn" and bc338s[0]["model"] == "BC338"

    asc = body["asc"]
    tx_inst = (tx.get("refdes") or "").strip() or f"T_{tx['id']}"
    assert f"K_{tx_inst} " in asc
    assert f";Transformer {tx_inst} (" in asc
    assert "iron core" in asc
    assert ".model BC338 NPN(" in asc


def test_vector_decomp_buck_regulator_coil_semiconductors_zener():
    """te_BuckRegulator.gif: 10mH ind, BC547, BC327, UF4004, 5.6V Zener."""
    body = _extract_real_via_api("te_BuckRegulator.gif")
    comps = body["schematic"]["components"]

    inds = [c for c in comps if c["type"] == "ind"]
    assert len(inds) == 1
    # Unlabeled inductor must not receive a fake hardcoded placeholder on the extracted schematic
    # (if OCR reads "(use 10mH core)" it should parse to 10mH; otherwise empty "" with SPICE fallback at sim time).
    if inds[0]["value"]:
        assert parse_spice_value(inds[0]["value"]) == pytest.approx(10e-3, rel=0.05)
    assert inds[0]["annotations"].get("core_type") == "iron"
    netlist_txt = body.get("netlist") or generate_spice_netlist(SchematicModel(**body["schematic"]))
    assert any(line.startswith("L") and "10m" in line for line in netlist_txt.splitlines())

    pns = {c["part_number"] for c in comps if c.get("part_number")}
    assert {"BC547", "BC327", "UF4004"}.issubset(pns)

    zeners = [c for c in comps if c["type"] == "zener"]
    assert len(zeners) >= 1
    assert any("5.6" in (z.get("value") or "") for z in zeners)


@pytest.mark.skipif(not PIONEER_PATH.exists(), reason="Pioneer SX-550 scan not present on disk")
def test_vector_decomp_pioneer_sx550_dip_ics_and_jis_parts():
    """Pioneer SX-550 dense service manual: detects DIP ICs and annotates HA1137, HA1156W & 2SC/2SA transistors."""
    raw = PIONEER_PATH.read_bytes()
    resp = client.post(
        "/api/extract",
        files={"file": ("pioneer_sx550.jpg", raw, "image/jpeg")},
        data={"threshold_offset": "12", "denoise_strength": "1", "enable_ocr": "true"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    comps = body["schematic"]["components"]

    ics = [c for c in comps if c["type"] == "ic"]
    assert len(ics) >= 2, f"Expected >=2 DIP ICs on Pioneer SX-550, got {len(ics)}"
    assert all(c["annotations"].get("pin_count", 0) >= 4 for c in ics)

    ic_pns = {c["part_number"] for c in ics if c.get("part_number")}
    assert "HA1137" in ic_pns, f"Expected HA1137 IC, got {ic_pns}"
    assert "HA1156W" in ic_pns, f"Expected HA1156W IC, got {ic_pns}"

    all_pns = {c["part_number"] for c in comps if c.get("part_number")}
    assert any(pn.startswith("2SC") for pn in all_pns), f"Expected 2SCxxx NPN in {all_pns}"
    assert any(pn.startswith("2SA") for pn in all_pns), f"Expected 2SAxxx PNP in {all_pns}"

    # Verify netlist & LTspice .asc export cleanly handle DIP ICs
    assert "HA1137" in body["cir"]
    assert "HA1156W" in body["cir"]
    assert ";IC " in body["asc"]
    assert body["vector_summary"]["rects"] >= 3
    assert body["vector_svg"].startswith("<svg ")


def test_synthetic_whip_dipole_antennas_and_3_winding_transformer_e2e():
    """End-to-end synthetic GIF extraction for whip antenna, balanced dipole antenna, and 3-winding transformer."""
    # 1. Synthetic Y-fork Whip Antenna + Load Resistor + GND
    c_whip = np.full((360, 560), 255, dtype=np.uint8)
    cv2.line(c_whip, (140, 50), (140, 180), 0, 2)
    cv2.line(c_whip, (115, 50), (140, 82), 0, 2)
    cv2.line(c_whip, (165, 50), (140, 82), 0, 2)
    cv2.line(c_whip, (140, 180), (240, 180), 0, 2)
    cv2.rectangle(c_whip, (240, 168), (300, 192), 0, 2)
    cv2.line(c_whip, (300, 180), (390, 180), 0, 2)
    cv2.line(c_whip, (390, 180), (390, 260), 0, 2)
    cv2.line(c_whip, (372, 260), (408, 260), 0, 2)
    cv2.line(c_whip, (378, 268), (402, 268), 0, 2)
    cv2.line(c_whip, (384, 276), (396, 276), 0, 2)
    cv2.putText(c_whip, "ANT1", (170, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
    cv2.putText(c_whip, "R1", (258, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
    cv2.putText(c_whip, "10k", (254, 216), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)

    res_whip = extract_schematic_from_gif(_canvas_to_gif_bytes(c_whip), "synth_whip.gif")
    whip_ants = [c for c in res_whip["schematic"].components if c.type == "antenna"]
    assert len(whip_ants) == 1
    assert whip_ants[0].refdes == "ANT1"
    assert res_whip["vector_svg"].startswith("<svg ")

    # 2. Synthetic Balanced Dipole Antenna (55px split arms + twin vertical feedlines into 300Ω load resistor)
    c_dip = np.full((360, 560), 255, dtype=np.uint8)
    cv2.line(c_dip, (180, 90), (235, 90), 0, 2)
    cv2.line(c_dip, (255, 90), (310, 90), 0, 2)
    cv2.line(c_dip, (235, 90), (235, 220), 0, 2)
    cv2.line(c_dip, (255, 90), (255, 220), 0, 2)
    # Terminate twin feedline into a realistic RF load resistor R1 (300Ω)
    cv2.line(c_dip, (235, 220), (180, 220), 0, 2)
    cv2.line(c_dip, (180, 220), (180, 260), 0, 2)
    cv2.line(c_dip, (180, 260), (215, 260), 0, 2)
    cv2.rectangle(c_dip, (215, 248), (275, 272), 0, 2)
    cv2.line(c_dip, (275, 260), (310, 260), 0, 2)
    cv2.line(c_dip, (310, 260), (310, 220), 0, 2)
    cv2.line(c_dip, (310, 220), (255, 220), 0, 2)
    cv2.putText(c_dip, "ANT1", (222, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)
    cv2.putText(c_dip, "R1", (234, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 0, 1, cv2.LINE_AA)

    res_dip = extract_schematic_from_gif(_canvas_to_gif_bytes(c_dip), "synth_dipole.gif")
    dip_ants = [c for c in res_dip["schematic"].components if c.type == "antenna"]
    assert len(dip_ants) == 1
    assert dip_ants[0].refdes == "ANT1"
    assert dip_ants[0].annotations.get("antenna_type") == "dipole"

    # 3. Synthetic 3-Winding Iron-Core Transformer (1 primary + 2 stacked secondaries + 2 iron bars)
    c_tx = np.full((420, 540), 255, dtype=np.uint8)
    for cy in (120, 152, 184, 216):
        cv2.ellipse(c_tx, (190, cy), (14, 16), 0, -90, 90, 0, 2)
    cv2.line(c_tx, (110, 104), (190, 104), 0, 2)
    cv2.line(c_tx, (110, 232), (190, 232), 0, 2)
    cv2.line(c_tx, (220, 96), (220, 320), 0, 2)
    cv2.line(c_tx, (230, 96), (230, 320), 0, 2)
    for cy in (120, 150, 180):
        cv2.ellipse(c_tx, (260, cy), (14, 15), 0, 90, 270, 0, 2)
    cv2.line(c_tx, (260, 105), (350, 105), 0, 2)
    cv2.line(c_tx, (260, 195), (350, 195), 0, 2)
    for cy in (240, 270, 300):
        cv2.ellipse(c_tx, (260, cy), (14, 15), 0, 90, 270, 0, 2)
    cv2.line(c_tx, (260, 225), (350, 225), 0, 2)
    cv2.line(c_tx, (260, 315), (350, 315), 0, 2)
    cv2.putText(c_tx, "T1", (215, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, 0, 1, cv2.LINE_AA)

    res_tx = extract_schematic_from_gif(_canvas_to_gif_bytes(c_tx), "synth_tx3.gif")
    tx_comps = res_tx["schematic"].components
    txs = [c for c in tx_comps if c.type == "transformer"]
    inds = [c for c in tx_comps if c.type == "ind"]
    assert len(txs) == 1
    assert len(inds) == 0, "3-winding transformer must NOT split into separate inductors"
    assert txs[0].annotations.get("winding_count") == 3
    assert txs[0].annotations.get("core_type") == "iron"
    assert txs[0].refdes == "T1"


def test_ic_and_antenna_erc_netlist_asc_and_mna_simulation():
    """Verify RF front-end with antenna + coupling cap + DIP IC (HA1137) + transformer passes ERC, SPICE, ASC & MNA."""
    sch = SchematicModel(
        title="Vintage FM Front-End with HA1137 IC",
        components=[
            ComponentModel(
                id="c1",
                refdes="ANT1",
                type="antenna",
                value="SINE(0 0.01 1Meg) AC 1",
                x=64,
                y=64,
                annotations={"antenna_type": "whip"},
            ),
            ComponentModel(id="c2", refdes="R1", type="res", value="50", x=112, y=112),
            ComponentModel(
                id="c3",
                refdes="IC1",
                type="ic",
                value="HA1137",
                model="HA1137",
                part_number="HA1137",
                x=256,
                y=96,
                annotations={"pin_count": 16},
            ),
            ComponentModel(id="c4", refdes="R2", type="res", value="10k", x=336, y=112),
            ComponentModel(
                id="c5",
                refdes="T1",
                type="transformer",
                value="10m:10m k=0.99",
                x=448,
                y=112,
                annotations={"winding_count": 3, "core_type": "iron"},
            ),
            ComponentModel(id="c6", refdes="R3", type="res", value="1k", x=560, y=112),
        ],
        wires=[
            # ANT1.RF (64, 128) -> R1.1 (128, 128) -> IC1.IN1 (224, 128)
            WireModel(id="w1", x1=64, y1=128, x2=128, y2=128),
            WireModel(id="w2", x1=128, y1=128, x2=224, y2=128),
            # R1.2 (128, 208) -> GND, IC1.IN2 (224, 160) -> GND
            WireModel(id="w3", x1=128, y1=208, x2=224, y2=208),
            WireModel(id="w4", x1=224, y1=160, x2=224, y2=208),
            # IC1.OUT1 (304, 128) -> R2.1 (352, 128) -> T1.P1 (448, 128)
            WireModel(id="w5", x1=304, y1=128, x2=352, y2=128),
            WireModel(id="w6", x1=352, y1=128, x2=448, y2=128),
            # IC1.OUT2 (304, 160), R2.2 (352, 208), T1.P2 (448, 208) -> GND
            WireModel(id="w7", x1=304, y1=160, x2=304, y2=208),
            WireModel(id="w8", x1=304, y1=208, x2=448, y2=208),
            # T1.S1 (512, 128) -> R3.1 (576, 128); T1.S2 (512, 208) -> R3.2 (576, 208) -> GND
            WireModel(id="w9", x1=512, y1=128, x2=576, y2=128),
            WireModel(id="w10", x1=512, y1=208, x2=576, y2=208),
        ],
        labels=[
            NetLabelModel(id="l1", name="RF_IN", x=128, y=128),
            NetLabelModel(id="l2", name="0", x=128, y=208),
            NetLabelModel(id="l3", name="0", x=352, y=208),
            NetLabelModel(id="l4", name="0", x=576, y=208),
        ],
    )

    topo = extract_topology(sch)
    erc = run_erc(sch, topo)
    assert erc.valid, f"ERC failed on IC+Antenna circuit: {erc.issues}"
    assert not any(i.code == "UNKNOWN_MODEL" for i in erc.issues)

    cir = generate_spice_netlist(sch, topo)
    assert "XIC1 " in cir and " HA1137" in cir
    assert "V_ANT1 " in cir and "R_ANT1 " in cir
    assert "K_T1 L_T1_P L_T1_S" in cir

    asc = export_ltspice_asc(sch)
    assert asc.startswith("Version 4\n")
    assert "FLAG 64 128 ANT1" in asc
    assert ";ANT ANT1 " in asc
    assert ";IC IC1 HA1137" in asc
    assert ".subckt HA1137" in asc
    assert ";Transformer T1 (3-winding, iron core)" in asc

    # Full .op + .ac + .tran simulation runs smoothly without crashing!
    sim = run_simulation(
        SimulationRequest(
            schematic=sch,
            analysis="all",
            ac_start_hz=10_000.0,
            ac_stop_hz=10_000_000.0,
            tran_stop_ms=0.01,
            tran_steps=80,
        )
    )
    assert sim["success"] is True
    assert sim["op"]["converged"] is True
    assert sim["ac"]["source"] == "ANT1"
    # 50ohm antenna driving 50ohm load R1 -> -6.02 dB at RF_IN!
    assert sim["ac"]["metrics"]["RF_IN"]["peak_db"] == pytest.approx(-6.02, abs=0.25)
    assert sim["tran"]["converged_ratio"] >= 0.95
