"""
Real-world vintage analog electronic circuit GIF integration tests.

Uses genuine palette-indexed .gif schematic diagrams sourced from classic
analog electronics archives (Elliott Sound Products & Talking Electronics)
stored in tests/real_circuits/.
"""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.ltspice_asc import import_ltspice_asc
from backend.main import app

REAL_DIR = Path(__file__).resolve().parent / "real_circuits"
client = TestClient(app)


def _upload_real_gif(filename: str) -> dict:
    path = REAL_DIR / filename
    assert path.exists(), f"Missing real circuit GIF fixture: {path}"
    raw = path.read_bytes()
    assert raw[:6] in (b"GIF87a", b"GIF89a"), f"{filename} is not a GIF"
    resp = client.post(
        "/api/extract",
        files={"file": (filename, raw, "image/gif")},
        data={"threshold_offset": "12", "denoise_strength": "1", "enable_ocr": "true"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_real_gif_phase_shift_oscillator_bc109():
    """Talking Electronics BC109 Phase-Shift Oscillator (US zig-zag R + thick caps + circled BJT)."""
    body = _upload_real_gif("te_PhaseShiftOsc-2.gif")
    assert body["meta"]["format"] == "GIF"
    comps = body["schematic"]["components"]
    by_ref = {c["refdes"]: c for c in comps}

    # Verify all 6 resistors (including European RKM 3k3 -> 3.3k, 3k9 -> 3.9k)
    assert by_ref["R1"]["type"] == "res" and by_ref["R1"]["value"] == "100k"
    assert by_ref["R2"]["type"] == "res" and by_ref["R2"]["value"] == "22k"
    assert by_ref["R3"]["type"] == "res" and by_ref["R3"]["value"] == "3.3k"
    assert by_ref["R4"]["type"] == "res" and by_ref["R4"]["value"] == "3.3k"
    assert by_ref["R5"]["type"] == "res" and by_ref["R5"]["value"] == "3.9k"
    assert by_ref["R6"]["type"] == "res" and by_ref["R6"]["value"] == "1k"

    # Verify phase-shift capacitors & BC109 NPN transistor (British TR1 -> Q1)
    assert by_ref["C1"]["type"] == "cap" and by_ref["C1"]["value"] == "10n"
    assert by_ref["C2"]["type"] == "cap" and by_ref["C2"]["value"] == "10n"
    assert by_ref["C3"]["type"] == "cap" and by_ref["C3"]["value"] == "10n"
    assert by_ref["Q1"]["type"] == "npn" and by_ref["Q1"]["model"] == "BC109"

    # Verify LTspice .asc export includes BC109 vintage .model card and parses cleanly back
    asc = body["asc"]
    assert asc.startswith("Version 4\n")
    assert ".model BC109 NPN(" in asc
    rt = import_ltspice_asc(asc)
    assert len(rt.components) == len(comps)


def test_real_gif_esp_p06_riaa_ne5532_phono_preamp():
    """Elliott Sound Products Project 06 NE5532 Dual Op-Amp RIAA Phono Preamp."""
    body = _upload_real_gif("esp_p06-f1.gif")
    comps = body["schematic"]["components"]
    by_ref = {c["refdes"]: c for c in comps}

    # Verify both dual-supply 5-pin NE5532 op-amps detected cleanly
    assert by_ref["U1A"]["type"] == "opamp2" and by_ref["U1A"]["model"] == "NE5532"
    assert by_ref["U2A"]["type"] == "opamp2" and by_ref["U2A"]["model"] == "NE5532"

    # Verify key IEC resistors & RIAA capacitor + rail flags
    assert by_ref["R2L"]["type"] == "res" and by_ref["R2L"]["value"] == "2.2k"
    assert by_ref["R4L"]["type"] == "res" and by_ref["R4L"]["value"] == "180k"
    assert by_ref["C1L"]["type"] == "cap" and by_ref["C1L"]["value"] == "22n"

    label_names = {l["name"] for l in body["schematic"]["labels"]}
    assert {"0", "+15V", "-15V", "IN", "OUT"}.issubset(label_names)


def test_real_gif_esp_p37_discrete_class_a_preamp():
    """Elliott Sound Products Project 37 Discrete Class-A Hi-Fi Preamp (BC559/BC549, uncircled BJTs)."""
    body = _upload_real_gif("esp_p37-fig1.gif")
    comps = body["schematic"]["components"]
    models = {c["model"] for c in comps if c.get("model")}
    types = {c["type"] for c in comps}

    assert "BC559" in models
    assert "BC549" in models
    assert {"pnp", "npn", "res", "polcap"}.issubset(types)
    assert any(l["name"] == "0" for l in body["schematic"]["labels"])
    assert ".model BC559 PNP(" in body["asc"]
    assert ".model BC549 NPN(" in body["asc"]


def test_real_gif_esp_p202_piezo_preamp_opa2134():
    """Elliott Sound Products Project 202 Dual OPA2134 Piezo Preamp with 1N4148 clamping diodes."""
    body = _upload_real_gif("esp_p202-f1.gif")
    comps = body["schematic"]["components"]
    models = {c["model"] for c in comps if c.get("model")}
    types = {c["type"] for c in comps}

    assert "OPA2134" in models
    assert "1N4148" in models
    assert {"opamp2", "diode", "res", "cap"}.issubset(types)
    assert any(l["name"] == "0" for l in body["schematic"]["labels"])


def test_real_gif_te_buck_regulator_bc547_bc327_zener():
    """Talking Electronics 12V->5V Discrete Buck Regulator (BC547, BC327, 5v6 Zener, UF4004, 10mH coil)."""
    body = _upload_real_gif("te_BuckRegulator.gif")
    comps = body["schematic"]["components"]
    models = {c["model"] for c in comps if c.get("model")}
    types = {c["type"] for c in comps}

    assert "BC547" in models
    assert "BC327" in models
    assert "UF4004" in models
    assert {"npn", "pnp", "zener", "diode", "ind", "cap", "polcap", "voltage"}.issubset(types)
    assert body["asc"].startswith("Version 4\n")


def test_subcircuit_crop_api_and_jis_vintage_models():
    """Verify normalized ROI crop extraction and Japanese 1970s JIS semiconductor models."""
    path = REAL_DIR / "esp_p06-f1.gif"
    raw = path.read_bytes()
    # Crop just the first NE5532 op-amp stage (left half)
    resp = client.post(
        "/api/extract",
        files={"file": ("esp_p06_stage1.gif", raw, "image/gif")},
        data={
            "crop_x": "0.05",
            "crop_y": "0.05",
            "crop_w": "0.50",
            "crop_h": "0.90",
            "enable_ocr": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["meta"]["cropped"] is True
    assert body["meta"]["orig_width"] < 400
    assert any(c["model"] == "NE5532" for c in body["schematic"]["components"])

    # Verify JIS vintage model library availability
    lib = client.get("/api/library").json()["models"]
    for jis_part in ("2SC945", "2SC1312", "2SA725", "2SA726", "2SA733", "2SD313", "2SD526", "2SK30A", "1S2473", "WZ-140"):
        assert jis_part in lib

