"""Unit tests for canonical part registry, unified parts.json hygiene,
brand-hardcode removal, and unified SPICE model fallback lookup.
"""

from __future__ import annotations

import inspect
import json
from collections import Counter
from pathlib import Path

import pytest

from backend.common import part_registry as reg
from backend.recognition.stages.s1_scan import detect_page_orientation_90
from backend.ltspice_asc import export_ltspice_asc, import_ltspice_asc
from backend.models import (
    ComponentModel,
    NetLabelModel,
    SchematicModel,
    SimulationRequest,
    WireModel,
)
from backend.netlist import extract_topology, generate_spice_netlist
from backend.ocr import common as ocr_common
from backend.ocr import parts as ocr_parts
from backend.simulator import _MNACircuit, run_simulation
from backend.recognition.report import modules as vd_modules
from backend.recognition.core import CoilInfo, Element
from backend.vintage_library import SYMBOL_LIBRARY, VINTAGE_MODELS

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Unified parts.json Hygiene & VINTAGE_MODELS Consistency
# ---------------------------------------------------------------------------

def test_parts_json_location_and_hygiene():
    assert reg.PARTS_JSON.is_file()
    assert reg.PARTS_JSON == REPO_ROOT / "backend" / "common" / "parts.json"
    assert not (REPO_ROOT / "backend" / "ocr" / "parts.json").exists()

    data = json.loads(reg.PARTS_JSON.read_text(encoding="utf-8"))
    all_keys = []
    merged = {}
    for grp in data["known_part_hints"]:
        for k, v in grp["parts"].items():
            assert k == k.upper(), f"Non-uppercase part key in parts.json: {k!r}"
            all_keys.append(k)
            merged[k] = v

    # Zero duplicate part keys (HA1201 deduplicated and remains before LA1201)
    dups = [k for k, c in Counter(all_keys).items() if c > 1]
    assert dups == [], f"Duplicate keys in parts.json: {dups}"
    assert all_keys.index("HA1201") < all_keys.index("LA1201")

    # Dead OCR typo 'WO6A' removed; canonical 'W06A' retained; zero O/0 aliases
    assert "WO6A" not in merged
    assert "WO6A" not in reg.KNOWN_PART_HINTS
    assert merged["W06A"] == "diode"
    o_aliases = [
        k for k in merged
        if "O" in k and k.replace("O", "0") != k and merged.get(k.replace("O", "0")) == merged[k]
    ]
    assert o_aliases == [], f"Unexpected O/0 aliases in parts.json: {o_aliases}"

    # All 3 missing Zeners merged directly into parts.json
    for z in ("1N4733A", "1N4739A", "1N4742A"):
        assert merged.get(z) == "zener", f"Missing zener {z} in parts.json"

    # Zero kind conflicts between VINTAGE_MODELS and parts.json / KNOWN_PART_HINTS
    for name, info in VINTAGE_MODELS.items():
        ku = name.upper()
        assert ku in merged, f"VINTAGE_MODELS entry {name} missing from parts.json"
        assert merged[ku] == info["kind"], (
            f"Kind conflict for {name}: VINTAGE_MODELS={info['kind']!r} vs parts.json={merged[ku]!r}"
        )
        assert reg.KNOWN_PART_HINTS[ku] == info["kind"]

    # Specifically verify the 4 resolved opamp2 parts and 2 opamp parts
    for op2 in ("TL072", "LM358", "NE5532", "OPA2134"):
        assert VINTAGE_MODELS[op2]["kind"] == "opamp2"
        assert reg.KNOWN_PART_HINTS[op2] == "opamp2"
    for op1 in ("uA741", "TA7136P"):
        assert VINTAGE_MODELS[op1]["kind"] == "opamp"
        assert reg.KNOWN_PART_HINTS[op1.upper()] == "opamp"


# ---------------------------------------------------------------------------
# 2. Canonical Registry Exports & Backwards-Compatible ocr/parts.py Facade
# ---------------------------------------------------------------------------

def test_canonical_tables_and_ocr_facade_backwards_compatibility():
    # Required RefDes prefixes all present and consistent with ocr/common.py
    required_prefixes = (
        "R", "VR", "RV", "C", "VC", "TC", "L", "T", "D", "ZD", "CR",
        "Q", "TR", "U", "IC", "X", "Y", "Z", "CF", "XTAL", "J", "M",
        "P", "TP", "S", "SW", "F", "ANT", "V", "B", "I",
    )
    for pref in required_prefixes:
        assert pref in reg.REFDES_PREFIX_TO_TYPE, f"Missing RefDes prefix {pref!r}"
    for pref, hint in ocr_common._REFDES_PREFIX_TO_HINT.items():
        assert reg.REFDES_PREFIX_TO_TYPE[pref] == hint

    # E24 tables exact
    assert len(reg.E24_MANTISSAS) == 24
    assert reg.E24_MANTISSAS[0] == 1.0 and reg.E24_MANTISSAS[-1] == 9.1
    assert len(reg.E24_TWO_DIGIT) == 24
    assert reg.E24_TWO_DIGIT == ocr_common._E24_BASE_MANTISSAS
    assert reg.E24_BARE_RES_VALS == ocr_common._E24_BARE_RES_VALS
    assert reg.E24_RES_INT_VALS == ocr_common._E24_RES_INT_VALS

    # backend/ocr/parts.py re-exports identical objects (zero breakage for w3-ocr-generic)
    assert ocr_parts._PARTS_JSON == reg.PARTS_JSON
    assert ocr_parts._KNOWN_PART_HINTS is reg.KNOWN_PART_HINTS
    assert ocr_parts._DUAL_TRANSISTOR_PARTS is reg.DUAL_TRANSISTOR_PARTS
    assert ocr_parts._DISPLAY_CASE_PARTS is reg.DISPLAY_CASE_PARTS
    assert ocr_parts._PART_FAMILY_RULES is reg.PART_FAMILY_RULES
    assert ocr_parts.KNOWN_PART_HINTS is reg.KNOWN_PART_HINTS
    assert ocr_parts.PART_FAMILY_RULES is reg.PART_FAMILY_RULES


# ---------------------------------------------------------------------------
# 3. match_part_number() & lookup_part_spice_model()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "raw,exp_disp,exp_hint,exp_model",
    [
        ("2N2222", "2N2222", "npn", "2N2222"),
        ("2N2222A", "2N2222A", "npn", "2N2222"),
        ("BC547B", "BC547B", "npn", "BC547"),
        ("2SC945-Y", "2SC945-Y", "npn", "2SC945"),
        ("2SC1815-GR", "2SC1815-GR", "npn", None),
        ("2SC1816", "2SC1816", "npn", None),
        ("1N4733A", "1N4733A", "zener", "1N4733A"),
        ("1N5231B", "1N5231B", "zener", None),
        ("1N4004", "1N4004", "diode", None),
        ("W06A", "W06A", "diode", None),
        ("IRF540", "IRF540", "nmos", None),
        ("IRF9540", "IRF9540", "pmos", None),
        ("UA741", "uA741", "opamp", "uA741"),
        ("µA741", "uA741", "opamp", "uA741"),
        ("LM741", "LM741", "opamp", "uA741"),
        ("TL072", "TL072", "opamp2", "TL072"),
        ("NE5532", "NE5532", "opamp2", "NE5532"),
        ("µPC577H", "uPC577H", "ic", None),
        ("CD4011BE", "CD4011BE", "ic", None),
    ],
)
def test_match_part_number(raw, exp_disp, exp_hint, exp_model):
    hit = reg.match_part_number(raw)
    assert hit == (exp_disp, exp_hint, exp_model)


@pytest.mark.parametrize("non_part", ["", "R1", "R101", "C22", "10k", "47uF", "5.6V", "GND", "VCC", "FOOBAR"])
def test_match_part_number_rejects_non_parts(non_part):
    assert reg.match_part_number(non_part) is None


def test_lookup_part_spice_model_curated_and_generic_fallback():
    # Exact curated model card (case-insensitive)
    assert reg.lookup_part_spice_model("2N2222") == VINTAGE_MODELS["2N2222"]["spice_card"]
    assert reg.lookup_part_spice_model("2n2222") == VINTAGE_MODELS["2N2222"]["spice_card"]
    assert reg.lookup_part_spice_model("1N4733A") == VINTAGE_MODELS["1N4733A"]["spice_card"]
    assert reg.lookup_part_spice_model("uA741") == VINTAGE_MODELS["uA741"]["spice_card"]

    # Grade suffix of curated model inherits curated params with requested model name
    card_2222a = reg.lookup_part_spice_model("2N2222A")
    assert card_2222a is not None
    assert card_2222a.startswith(".model 2N2222A NPN(")
    assert "Bf=255.9" in card_2222a

    # Recognized semiconductors not in VINTAGE_MODELS get clean generic fallback cards
    for pn, spice_kw in (
        ("2SC1815", "NPN("),
        ("2SA1015", "PNP("),
        ("2SK170", "NJF("),
        ("2SJ74", "PJF("),
        ("IRF540", "NMOS("),
        ("IRF9540", "PMOS("),
        ("1N4004", "D("),
        ("1N5231B", "D("),
    ):
        card = reg.lookup_part_spice_model(pn)
        assert card is not None and card.startswith(f".model {pn} {spice_kw}"), f"Bad card for {pn}: {card}"
        assert reg.lookup_part_spice_model(pn, generic_fallback=False) is None

    # Non-model ICs and unrecognized/value strings return None
    assert reg.lookup_part_spice_model("LA1240") is None
    assert reg.lookup_part_spice_model("5.6V") is None
    assert reg.lookup_part_spice_model("5.6V", comp_type="zener") is None
    assert reg.lookup_part_spice_model("NOT_A_PART") is None

    # Explicit comp_type fallback works for custom non-value model names
    custom_card = reg.lookup_part_spice_model("MY_NPN", comp_type="npn")
    assert custom_card is not None and custom_card.startswith(".model MY_NPN NPN(")
    assert reg.lookup_part_spice_model("MY_NPN", comp_type="npn", generic_fallback=False) is None


# ---------------------------------------------------------------------------
# 4. Brand Hardcode Removals: vintage_library, modules, cv_pipeline, SPICE
# ---------------------------------------------------------------------------

def test_vintage_library_generic_default_ic_and_netlist_asc_simulator():
    # Global default IC must be generic "IC", NOT brand-specific "HA1137"
    ic_sym = SYMBOL_LIBRARY["ic"]
    assert ic_sym.default_value == "IC"
    assert ic_sym.default_model == "IC"

    # Unlabeled IC + recognized non-curated BJT (2SC1815) + TL072 (opamp2)
    sch = SchematicModel(
        title="Generic Registry Test",
        components=[
            ComponentModel(id="v1", refdes="V1", type="voltage", value="12", x=64, y=64),
            ComponentModel(id="q1", refdes="Q1", type="npn", value="2SC1815", model="2SC1815", x=192, y=64),
            ComponentModel(id="u1", refdes="U1", type="opamp2", value="TL072", model="TL072", x=384, y=64),
            ComponentModel(id="ic1", refdes="IC1", type="ic", value="", model=None, x=544, y=64),
        ],
        labels=[NetLabelModel(id="g1", name="0", x=64, y=160)],
    )
    cir = generate_spice_netlist(sch)
    assert "XIC1 " in cir and " IC\n" in cir
    assert "HA1137" not in cir
    assert ".model 2SC1815 NPN(" in cir

    asc = export_ltspice_asc(sch)
    assert ";IC IC1 IC" in asc
    assert "!.subckt IC " in asc
    assert "HA1137" not in asc
    assert "!.model 2SC1815 NPN(" in asc

    # Roundtrip import of unlabeled IC symbol stays generic
    sch_rt = import_ltspice_asc(asc)
    ic_rt = next(c for c in sch_rt.components if c.refdes == "IC1")
    assert ic_rt.value == "IC"

    # MNA simulator resolves TL072 (kind='opamp2') to TL072 params (Gbw=3MHz, NOT uA741 1MHz!)
    topo = extract_topology(sch)
    mna = _MNACircuit(sch, topo)
    u1_dev = next(d for d in mna.devices if d.comp.id == "u1")
    assert u1_dev.params["Gbw"] == pytest.approx(3.0e6)
    assert u1_dev.params["Rin"] == pytest.approx(1.0e12)
    ic1_dev = next(d for d in mna.devices if d.comp.id == "ic1")
    assert ic1_dev.params["Rin"] == pytest.approx(100e3)
    assert ic1_dev.params["Rout"] == pytest.approx(10e3)


def test_modules_generic_composition_naming_has_no_brand_hardcodes():
    src = inspect.getsource(vd_modules)
    for forbidden in ("TA7136", "HA1137", "HA1156", "HA1196", "HA1138", "2SK", "WZ-", "2SD313", "2SB507", '"transformer"'):
        assert forbidden not in src, f"Brand/retired hardcode {forbidden!r} still in modules.py"

    def _el(
        idx: int,
        ctype: str,
        x: float,
        y: float,
        pn: str | None = None,
        coil: CoilInfo | None = None,
    ) -> Element:
        return Element(
            id=f"e{idx}",
            comp_type=ctype,
            bbox=(int(x - 16), int(y - 16), 32, 32),
            cx=x,
            cy=y,
            part_number=pn,
            coil=coil,
        )

    # 7 spatially separated clusters testing every composition role
    clusters = [
        # 1. Antenna RF front-end
        [_el(1, "antenna", 100, 100), _el(2, "njf", 140, 100, "BF245"), _el(3, "cap", 180, 100)],
        # 2. RF/IF IC stage (IC + crystal)
        [_el(4, "ic", 900, 100, "LA1240"), _el(5, "crystal", 940, 100), _el(6, "cap", 980, 100)],
        # 3. Generic IC stage
        [_el(7, "ic", 1700, 100, "NE555"), _el(8, "res", 1740, 100), _el(9, "cap", 1780, 100)],
        # 4. Op-Amp stage
        [_el(10, "opamp2", 100, 900, "NE5532"), _el(11, "res", 140, 900), _el(12, "res", 180, 900)],
        # 5. Power supply / regulator (zener + diode + polcap)
        [_el(13, "zener", 900, 900, "1N4733A"), _el(14, "diode", 940, 900, "1N4007"), _el(15, "polcap", 980, 900)],
        # 6. RF / Tuned stage (coupled coils + transistor)
        [
            _el(16, "ind", 1700, 900, coil=CoilInfo(magnetic_group_id="mg1")),
            _el(17, "ind", 1740, 900, coil=CoilInfo(magnetic_group_id="mg1")),
            _el(18, "npn", 1780, 900, "2N3819"),
        ],
        # 7. Discrete transistor stage
        [_el(19, "npn", 100, 1700, "BC547"), _el(20, "pnp", 140, 1700, "BC557"), _el(21, "res", 180, 1700)],
        # 8. Pure passive network
        [_el(22, "res", 900, 1700), _el(23, "res", 940, 1700), _el(24, "cap", 980, 1700)],
    ]
    elements = [e for cl in clusters for e in cl]
    mods = vd_modules.cluster_detected_modules(elements, 2200, 2000, estimated_symbol_px=50.0)
    names = [m["name"] for m in mods]

    assert "RF Front-End Stage (BF245)" in names
    assert "RF/IF IC Stage (LA1240)" in names
    assert "IC Stage (NE555)" in names
    assert "Op-Amp Stage (NE5532)" in names
    assert "Power Supply / Regulator (1N4733A, 1N4007)" in names
    assert "RF / Tuned Stage (2N3819)" in names
    assert "Transistor Stage (BC547, BC557)" in names
    assert any(n.startswith("Subcircuit Module ") for n in names)


def test_detect_page_orientation_90_has_no_brand_hardcodes():
    src = inspect.getsource(detect_page_orientation_90)
    for brand in ("YAMAHA", "PIONEER", "TOSHIBA", "2S[ABCDKJ]", "W0[36]"):
        assert brand not in src, f"Brand/vintage-only hardcode {brand!r} still in detect_page_orientation_90"
