"""
End-to-end QA & Integration Verification Suite for the 5-Feature Release:
  0) Zero auto-numbers for component RefDes (always diagram-annotated only; "" when
     unlabeled; safe SPICE/LTspice/ERC export without mutating comp.refdes).
  1) Variable resistors (`varres`) & variable capacitors (`varcap`) recognition
     (pixel + OCR), 16-grid symbol geometry, SPICE/LTspice export & round-trip,
     and MNA DC potentiometer divider simulation (`wiper=0.3 -> 3.0V`).
  2) Interactive Training Data Label Editor (`/training.html`, `PUT .../labels`,
     `POST .../revert`) using isolated temporary catalog fixtures.
  3) Capacitor positive terminal (`+`) polarity recognition (`cap -> polcap`,
     canonical LTspice rotation, `plus_mark` annotation) & false-junction/crossing
     suppression on synthetic and real Pioneer `tile_12_psu_reg.png`.
  4) All 5 detection layers & structured itemized `meta["layers"]["catalog"]`
     schema parity across single-tile, large-sheet, Storefront (`/`), Workbench
     (`/workbench.html`), and all 9 full-res HTTP image layers.
"""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main as main_mod
from backend.cv_pipeline import extract_schematic_from_gif
from backend.erc_validator import auto_fix_schematic, run_erc
from backend.fullres_previews import VALID_LAYERS, FullResAssetCache
from backend.ltspice_asc import export_ltspice_asc, import_ltspice_asc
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
from backend.storage_payments import SchematicStore
from backend.training_browser import TrainingDataCatalog
from backend.vector_decomp.cap_polarity_detector import detect_capacitor_plus_marks
from backend.vector_decomp.ocr_annotator import classify_text_token
from backend.vector_decomp.schema import DetectedElement, VectorGraph
from backend.vector_decomp.subscript_refdes import assign_collision_free_refdes
from backend.vector_decomp.variable_passive_detector import detect_variable_passives
from backend.vintage_library import GRID_SIZE, SYMBOL_LIBRARY, get_world_pins
from backend.vision_model.fusion import (
    PLUS_SIDE_TO_POLCAP_ROT,
    _fuse_junctions_and_crossings_typed,
)
from backend.vision_model.schema import (
    VisionCapPlus,
    VisionCrossing,
    VisionJunction,
    VisionResult,
)

ROOT = Path(__file__).resolve().parents[1]
HIRES_TILES = ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
FULL_SX550 = ROOT / "schematics" / "pioneer_sx550.png"

EXPECTED_5_LAYER_IDS = [
    "layer_background",
    "layer_text",
    "layer_components",
    "layer_lines",
    "detections",
]


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """FastAPI TestClient backed by isolated temporary SQLite + asset cache."""
    test_store = SchematicStore(data_dir=tmp_path / "data")
    test_assets = FullResAssetCache(base_dir=tmp_path / "assets")
    monkeypatch.setattr(main_mod, "schematic_store", test_store)
    monkeypatch.setattr(main_mod, "asset_cache", test_assets)
    monkeypatch.delenv("STRIPE_SECRET_KEY", raising=False)
    monkeypatch.delenv("STRIPE_WEBHOOK_SECRET", raising=False)
    return TestClient(main_mod.app), test_store, test_assets


def _assert_valid_png_response(resp, context: str) -> tuple[int, int]:
    assert resp.status_code == 200, f"{context}: expected HTTP 200, got {resp.status_code} ({resp.text[:200]})"
    assert "image/png" in (resp.headers.get("content-type") or "").lower(), f"{context}: not PNG content-type"
    assert resp.content[:8] == b"\x89PNG\r\n\x1a\n", f"{context}: invalid PNG magic bytes"
    with Image.open(io.BytesIO(resp.content)) as im:
        im.verify()
    with Image.open(io.BytesIO(resp.content)) as im2:
        assert im2.width > 0 and im2.height > 0, f"{context}: zero-size PNG"
        return im2.width, im2.height


def _assert_valid_5_layer_catalog(meta: Dict[str, Any], *, ctx: str) -> List[Dict[str, Any]]:
    """Validate backward-compatible `meta['layers']` keys AND the 5-stage `catalog` contract."""
    layers = meta.get("layers")
    assert isinstance(layers, dict), f"{ctx}: missing meta['layers']"
    for legacy_key in ("background", "text", "components", "lines", "labeling"):
        assert legacy_key in layers, f"{ctx}: missing legacy meta['layers'][{legacy_key!r}]"

    catalog = layers.get("catalog")
    assert isinstance(catalog, list) and len(catalog) == 5, f"{ctx}: expected 5 catalog stages, got {len(catalog or [])}"
    assert [st["id"] for st in catalog] == EXPECTED_5_LAYER_IDS, f"{ctx}: wrong stage IDs {[st.get('id') for st in catalog]}"
    assert [st["stage"] for st in catalog] == [1, 2, 3, 4, 5], f"{ctx}: wrong stage numbers"

    for st in catalog:
        for req_key in ("id", "stage", "title", "short_label", "preview_key", "item_count", "summary", "items"):
            assert req_key in st, f"{ctx}: stage {st.get('id')} missing key {req_key!r}"
        assert isinstance(st["item_count"], int) and st["item_count"] >= 0
        assert isinstance(st["summary"], dict)

    # Stage 1: Background
    s1 = catalog[0]
    assert isinstance(s1["items"], list)
    for k in ("dotted_pixels_masked", "dotted_tracks", "border_segments", "excluded_blocks", "healed_intersections"):
        assert k in s1["summary"], f"{ctx}: stage 1 summary missing {k}"

    # Stage 2: Text
    s2 = catalog[1]
    assert isinstance(s2["items"], list)
    for k in ("total", "used", "unassigned", "text_pixels_masked", "by_category", "by_direction"):
        assert k in s2["summary"], f"{ctx}: stage 2 summary missing {k}"
    assert s2["summary"]["total"] == len(s2["items"])

    # Stage 3: Components, Polarity & Topology
    s3 = catalog[2]
    assert isinstance(s3["items"], dict)
    for k in ("components", "plus_marks", "junctions", "crossings", "external_ports"):
        assert isinstance(s3["items"].get(k), list), f"{ctx}: stage 3 items missing list {k}"
    for k in (
        "components",
        "grounds",
        "by_type",
        "varres",
        "varcap",
        "polcaps",
        "cap_plus_marks",
        "plus_junctions_suppressed",
        "dot_junctions",
        "t_junctions",
        "plain_crossings",
        "external_ports",
    ):
        assert k in s3["summary"], f"{ctx}: stage 3 summary missing {k}"
    assert s3["summary"]["cap_plus_marks"] == len(s3["items"]["plus_marks"])

    # Stage 4: Connected Wire Lines & Nets
    s4 = catalog[3]
    assert isinstance(s4["items"], list)
    for k in ("segments", "wires", "nets", "junctions", "crossings", "dangling_endpoints"):
        assert k in s4["summary"], f"{ctx}: stage 4 summary missing {k}"

    # Stage 5: Final Annotated Schematic
    s5 = catalog[4]
    assert isinstance(s5["items"], dict)
    assert isinstance(s5["items"].get("labeled_components"), list)
    assert isinstance(s5["items"].get("notes"), list)
    for k in ("total_components", "labeled_refdes", "unlabeled_refdes", "values_assigned", "part_numbers_assigned", "notes_emitted"):
        assert k in s5["summary"], f"{ctx}: stage 5 summary missing {k}"
    assert s5["summary"]["labeled_refdes"] + s5["summary"]["unlabeled_refdes"] == s5["summary"]["total_components"]

    # Zero auto-numbers invariant across Stage 3 & Stage 5 catalog entries
    for c_item in s3["items"]["components"]:
        assert c_item["refdes_source"] in ("ocr", "none"), f"{ctx}: unexpected refdes_source {c_item}"
        if c_item["refdes_source"] == "none":
            assert c_item["refdes"] == "", f"{ctx}: unlabeled catalog component has non-empty refdes {c_item}"
        else:
            assert c_item["refdes"] != "", f"{ctx}: ocr catalog component has empty refdes {c_item}"

    return catalog


# ===========================================================================
# FEATURE 0: Zero Auto-Numbers for Component RefDes + Safe SPICE/LTspice/ERC
# ===========================================================================

def test_feature0_no_auto_numbers_unlabeled_synthetic_and_safe_exports():
    """
    Unlabeled components must stay `refdes == ""` (`refdes_source == "none"`),
    while SPICE netlist export, LTspice `.asc` export, ERC validation, and auto-fix
    all succeed cleanly WITHOUT mutating any component's `refdes`!
    """
    # 1. Direct assign_collision_free_refdes check
    els = [
        (DetectedElement(id="e1", comp_type="res", bbox=(0, 0, 20, 40), cx=10.0, cy=20.0, rotation="R0", confidence=0.9, refdes=None), "R"),
        (DetectedElement(id="e2", comp_type="cap", bbox=(40, 0, 20, 40), cx=50.0, cy=20.0, rotation="R0", confidence=0.9, refdes=""), "C"),
        (DetectedElement(id="e3", comp_type="res", bbox=(80, 0, 20, 40), cx=90.0, cy=20.0, rotation="R0", confidence=0.9, refdes="R1"), "R"),
        (DetectedElement(id="e4", comp_type="res", bbox=(120, 0, 20, 40), cx=130.0, cy=20.0, rotation="R0", confidence=0.9, refdes="R1"), "R"),
    ]
    assigned = assign_collision_free_refdes(els)
    assert assigned == [
        ("", "none", None),
        ("", "none", None),
        ("R1", "ocr", None),
        ("R1", "ocr", None),
    ]

    # 2. Schematic with multiple unlabeled components + duplicate printed R1
    sch = SchematicModel(
        title="Unlabeled & Duplicate Test",
        components=[
            ComponentModel(id="v1", refdes="", type="voltage", value="10", x=64, y=64, rotation="R0", annotations={"refdes_source": "none"}),
            ComponentModel(id="r_u1", refdes="", type="res", value="10k", x=192, y=64, rotation="R0", annotations={"refdes_source": "none"}),
            ComponentModel(id="r_u2", refdes="", type="res", value="10k", x=288, y=64, rotation="R0", annotations={"refdes_source": "none"}),
            ComponentModel(id="c_u1", refdes="", type="cap", value="100n", x=384, y=80, rotation="R0", annotations={"refdes_source": "none"}),
            ComponentModel(id="r_dup1", refdes="R1", type="res", value="4.7k", x=480, y=64, rotation="R0", annotations={"refdes_source": "ocr"}),
            ComponentModel(id="r_dup2", refdes="R1", type="res", value="4.7k", x=576, y=64, rotation="R0", annotations={"refdes_source": "ocr"}),
        ],
        wires=[
            # Top rail connecting V+ (64,80) -> all pin 1s at y=80
            WireModel(id="w1", x1=64, y1=80, x2=208, y2=80),
            WireModel(id="w2", x1=208, y1=80, x2=304, y2=80),
            WireModel(id="w3", x1=304, y1=80, x2=400, y2=80),
            WireModel(id="w4", x1=400, y1=80, x2=496, y2=80),
            WireModel(id="w5", x1=496, y1=80, x2=592, y2=80),
            # Bottom GND rail connecting V- (64,160) -> all pin 2s at y=160 (cap pin 2 is y=144 -> wire down)
            WireModel(id="w6", x1=400, y1=144, x2=400, y2=160),
            WireModel(id="w7", x1=64, y1=160, x2=208, y2=160),
            WireModel(id="w8", x1=208, y1=160, x2=304, y2=160),
            WireModel(id="w9", x1=304, y1=160, x2=400, y2=160),
            WireModel(id="w10", x1=400, y1=160, x2=496, y2=160),
            WireModel(id="w11", x1=496, y1=160, x2=592, y2=160),
        ],
        labels=[NetLabelModel(id="gnd1", name="0", x=64, y=160)],
    )

    orig_refs = [c.refdes for c in sch.components]
    cir = generate_spice_netlist(sch)
    asc = export_ltspice_asc(sch)
    erc = run_erc(sch)
    fixed_sch, _ = auto_fix_schematic(sch)

    # Zero mutation of comp.refdes across all exports & ERC/auto-fix!
    assert [c.refdes for c in sch.components] == orig_refs
    assert [c.refdes for c in fixed_sch.components if c.id in ("v1", "r_u1", "r_u2", "c_u1")] == ["", "", "", ""]

    # SPICE netlist & .asc contain unique synthetic export IDs
    assert "V_v1 " in cir and "R_r_u1 " in cir and "R_r_u2 " in cir and "C_c_u1 " in cir
    assert "R1 " in cir and "R1_2 " in cir
    assert "SYMATTR InstName R_r_u1" in asc
    assert "SYMATTR InstName R_r_u2" in asc
    assert "SYMATTR InstName C_c_u1" in asc
    assert "SYMATTR InstName R1" in asc and "SYMATTR InstName R1_2" in asc

    # ERC emits 'info' UNLABELED_REFDES for empty refdes (never DUPLICATE_REFDES!)
    unlabeled_issues = [i for i in erc.issues if i.code == "UNLABELED_REFDES"]
    dup_issues = [i for i in erc.issues if i.code == "DUPLICATE_REFDES"]
    assert len(unlabeled_issues) == 4
    assert all(i.severity == "info" for i in unlabeled_issues)
    # Only the printed duplicate R1 is flagged as DUPLICATE_REFDES
    assert len(dup_issues) == 1 and "R1" in dup_issues[0].message


@pytest.mark.skipif(not (HIRES_TILES / "tile_08_af_muting.png").is_file(), reason="Pioneer hires tiles not present")
def test_feature0_no_auto_numbers_on_real_pioneer_tiles():
    """Real Pioneer tiles emit zero auto-numbered RefDes and export cleanly to SPICE/LTspice/ERC."""
    for fname in ("tile_08_af_muting.png", "tile_12_psu_reg.png"):
        p = HIRES_TILES / fname
        res = extract_schematic_from_gif(p.read_bytes(), p.name, CVOptions(enable_ocr=True))
        sch = res["schematic"]
        assert len(sch.components) >= 10

        for c in sch.components:
            src = (c.annotations or {}).get("refdes_source")
            assert src in ("ocr", "none"), f"{fname}: unexpected refdes_source={src!r} on {c.id} ({c.refdes!r})"
            if src == "none":
                assert c.refdes == "", f"{fname}: unlabeled {c.id} has non-empty refdes {c.refdes!r}"
            else:
                assert c.refdes.strip() != "", f"{fname}: ocr-labeled {c.id} has empty refdes"

        # Exports & ERC succeed without mutating comp.refdes
        before = [(c.id, c.refdes) for c in sch.components]
        cir = generate_spice_netlist(sch)
        asc = export_ltspice_asc(sch)
        erc = run_erc(sch)
        assert "Version 4" in asc and ".end" in cir.lower()
        assert isinstance(erc.component_count, int)
        assert [(c.id, c.refdes) for c in sch.components] == before


# ===========================================================================
# FEATURE 1: Variable Resistors (`varres`) & Variable Capacitors (`varcap`)
# ===========================================================================

def test_feature1_symbol_library_16px_grid_and_varres_varcap_definitions():
    """
    Verify `varres` & `varcap` exist in `SYMBOL_LIBRARY`, OCR classifies VR*/RV*/VC*/TC*,
    and EVERY pin of EVERY symbol in `SYMBOL_LIBRARY` is strictly aligned to the 16-unit grid!
    """
    assert "varres" in SYMBOL_LIBRARY
    assert "varcap" in SYMBOL_LIBRARY
    vr_pins = {p.name: (p.dx, p.dy) for p in SYMBOL_LIBRARY["varres"].pins}
    vc_pins = {p.name: (p.dx, p.dy) for p in SYMBOL_LIBRARY["varcap"].pins}
    assert set(vr_pins) == {"1", "2", "W"}
    assert set(vc_pins) == {"1", "2"}

    # Critical regression invariant: ALL symbol pins must lie on GRID_SIZE (16) multiples
    # so grid-snapped wires connect cleanly to every pin (including varres wiper 'W'!).
    for sym_name, sym in SYMBOL_LIBRARY.items():
        for pin in sym.pins:
            assert pin.dx % GRID_SIZE == 0 and pin.dy % GRID_SIZE == 0, (
                f"Symbol {sym_name!r} pin {pin.name!r} at ({pin.dx}, {pin.dy}) is off the {GRID_SIZE}-unit grid!"
            )

    # OCR RefDes prefix classification
    for raw, exp_text, exp_hint in (
        ("VR701", "VR701", "varres"),
        ("RV2", "RV2", "varres"),
        ("VC1", "VC1", "varcap"),
        ("TC2", "TC2", "varcap"),
    ):
        tok = classify_text_token(raw)
        assert tok["role"] == "refdes" and tok["text"] == exp_text and tok["comp_hint"] == exp_hint


def _draw_synthetic_zigzag_res(canvas: np.ndarray, cx: int, y0: int, y1: int, amp: int = 8) -> None:
    """Draw a clean vertical zigzag resistor centered at x=cx from y0..y1 with axial leads."""
    cv2.line(canvas, (cx, y0 - 25), (cx, y0), 255, 2)
    cv2.line(canvas, (cx, y1), (cx, y1 + 25), 255, 2)
    pts = [(cx, y0), (cx, y0 + 6)]
    n_teeth = 6
    step = (y1 - y0 - 12) / n_teeth
    for i in range(n_teeth):
        yt = int(round(y0 + 6 + (i + 0.5) * step))
        xt = cx + amp if (i % 2 == 0) else cx - amp
        pts.append((xt, yt))
    pts.extend([(cx, y1 - 6), (cx, y1)])
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, a, b, 255, 2)


def _draw_synthetic_cap(canvas: np.ndarray, cx: int, cy: int, plate_half: int = 14, gap_half: int = 4) -> None:
    """Draw a clean vertical parallel-plate capacitor centered at (cx, cy) with axial leads."""
    y_top = cy - gap_half
    y_bot = cy + gap_half
    cv2.line(canvas, (cx, y_top - 30), (cx, y_top), 255, 2)
    cv2.line(canvas, (cx, y_bot), (cx, y_bot + 30), 255, 2)
    cv2.line(canvas, (cx - plate_half, y_top), (cx + plate_half, y_top), 255, 2)
    cv2.line(canvas, (cx - plate_half, y_bot), (cx + plate_half, y_bot), 255, 2)


def test_feature1_variable_passive_pixel_detection_synthetic_and_real_tiles():
    """Verify pixel-level `detect_variable_passives` on synthetic symbols + real Pioneer tiles."""
    # 1. Synthetic pixel canvas: 3-pin pot, plain res, varcap, plain cap
    h, w = 260, 520
    binary = np.zeros((h, w), dtype=np.uint8)

    # (a) 3-pin potentiometer at x=80, y=80..150 with right wiper arrow touching zigzag body_cc
    _draw_synthetic_zigzag_res(binary, 80, 80, 150, amp=8)
    # Connect wiper shaft cleanly from a right-facing tooth (x=88, y=115) & fill arrowhead pointing into zigzag
    cv2.line(binary, (80, 115), (140, 115), 255, 2)  # wiper shaft touching body_cc & exiting right
    cv2.fillPoly(binary, [np.array([[88, 115], [98, 110], [98, 120]], dtype=np.int32)], 255)

    # (b) Plain resistor at x=210, y=80..150
    _draw_synthetic_zigzag_res(binary, 210, 80, 150, amp=8)

    # (c) Variable capacitor at x=330, y=115 with diagonal tuning arrow across plates
    _draw_synthetic_cap(binary, 330, 115, plate_half=15, gap_half=5)
    cv2.line(binary, (306, 139), (354, 91), 255, 2)
    cv2.fillPoly(binary, [np.array([[356, 89], [346, 92], [353, 99]], dtype=np.int32)], 255)

    # (d) Plain capacitor at x=450, y=115
    _draw_synthetic_cap(binary, 450, 115, plate_half=15, gap_half=5)

    els = [
        DetectedElement(
            id="pot1", comp_type="res", bbox=(68, 78, 24, 74), cx=80.0, cy=115.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 80.0, "y": 80.0}, {"name": "p1", "side": "B", "x": 80.0, "y": 150.0}],
        ),
        DetectedElement(
            id="res_plain", comp_type="res", bbox=(198, 78, 24, 74), cx=210.0, cy=115.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 210.0, "y": 80.0}, {"name": "p1", "side": "B", "x": 210.0, "y": 150.0}],
        ),
        DetectedElement(
            id="vc1", comp_type="cap", bbox=(312, 102, 36, 26), cx=330.0, cy=115.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 330.0, "y": 110.0}, {"name": "p1", "side": "B", "x": 330.0, "y": 120.0}],
        ),
        DetectedElement(
            id="cap_plain", comp_type="cap", bbox=(432, 102, 36, 26), cx=450.0, cy=115.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 450.0, "y": 110.0}, {"name": "p1", "side": "B", "x": 450.0, "y": 120.0}],
        ),
    ]

    det = detect_variable_passives(binary, els)
    by_id = {e.id: e for e in els}
    assert det["promoted_varres"] == 1 and "pot1" in det["varres_ids"]
    assert det["promoted_varcap"] == 1 and "vc1" in det["varcap_ids"]
    assert by_id["pot1"].comp_type == "varres"
    assert any(p.get("name") == "W" for p in by_id["pot1"].ports)
    assert by_id["pot1"].annotations.get("variable_symbol", {}).get("kind") == "wiper_pot"
    assert by_id["vc1"].comp_type == "varcap"
    assert by_id["vc1"].annotations.get("variable_symbol") is not None
    # Zero false positives on plain resistor & plain capacitor
    assert by_id["res_plain"].comp_type == "res"
    assert by_id["cap_plain"].comp_type == "cap"

    # 2. Real Pioneer tiles: tile_10 (varres pots with connected W wiper!) and tile_02 (varcap VC1/TC*)
    p10 = HIRES_TILES / "tile_10_tone_controls.png"
    if p10.is_file():
        res10 = extract_schematic_from_gif(p10.read_bytes(), p10.name, CVOptions(enable_ocr=True))
        sch10 = res10["schematic"]
        topo10 = extract_topology(sch10)
        unconn_keys10 = {(cc.id, pn) for (cc, pn, _pt) in topo10.unconnected_pins}
        pots10 = [c for c in sch10.components if c.type == "varres" and (c.annotations or {}).get("variable_symbol")]
        assert len(pots10) >= 2, f"Expected >=2 pixel-verified pots on tile_10, got {pots10}"
        # Regression guard for Bug 1: wiper pin 'W' MUST be electrically connected on extracted 3-pin pots!
        connected_wipers = [c for c in pots10 if (c.id, "W") not in unconn_keys10]
        assert len(connected_wipers) >= 2, (
            f"Expected >=2 varres pots with electrically connected wiper 'W' on tile_10, "
            f"got {[(c.id, c.refdes, (c.id, 'W') in unconn_keys10) for c in pots10]}"
        )

    p02 = HIRES_TILES / "tile_02_rf_jfet.png"
    if p02.is_file():
        res02 = extract_schematic_from_gif(p02.read_bytes(), p02.name, CVOptions(enable_ocr=True))
        varcaps02 = [c for c in res02["schematic"].components if c.type == "varcap"]
        assert len(varcaps02) >= 2, f"Expected >=2 varcaps (VC1/TC*) on tile_02, got {varcaps02}"


def test_feature1_varres_varcap_spice_ltspice_and_dc_potentiometer_simulation():
    """
    End-to-end `varres` & `varcap` SPICE netlist, LTspice `.asc` export/import round-trip,
    and MNA DC potentiometer divider simulation (`wiper=0.3 -> 3.0V`, `wiper=0.7 -> 7.0V`).
    """
    vr_pins_r0 = {p.name: (p.dx, p.dy) for p in SYMBOL_LIBRARY["varres"].pins}
    wx_off, wy_off = vr_pins_r0["W"]

    def _build_pot_divider(wiper: float) -> SchematicModel:
        # V1 (10V) at (64, 64): '+' at (64, 80), '-' at (64, 160)
        # VR1 (10k) at (192, 64): '1' at (208, 80), '2' at (208, 160), 'W' at (192+wx_off, 64+wy_off)
        # VC1 (50p) at (320, 96): '1' at (336, 96), '2' at (336, 160)
        wx, wy = 192 + wx_off, 64 + wy_off
        return SchematicModel(
            title="Potentiometer Divider + VarCap",
            components=[
                ComponentModel(id="v1", refdes="V1", type="voltage", value="10", x=64, y=64, rotation="R0"),
                ComponentModel(
                    id="vr1", refdes="VR1", type="varres", value="10k",
                    x=192, y=64, rotation="R0", params={"wiper": wiper},
                ),
                ComponentModel(id="vc1", refdes="VC1", type="varcap", value="50p", x=320, y=96, rotation="R0"),
            ],
            wires=[
                WireModel(id="w_in", x1=64, y1=80, x2=208, y2=80),
                WireModel(id="w_g1", x1=64, y1=160, x2=208, y2=160),
                WireModel(id="w_g2", x1=208, y1=160, x2=336, y2=160),
                # Wiper W -> VOUT -> VC1 top pin (336, 96)
                WireModel(id="w_out1", x1=wx, y1=wy, x2=336, y2=wy),
                WireModel(id="w_out2", x1=336, y1=wy, x2=336, y2=96),
            ],
            labels=[
                NetLabelModel(id="l_gnd", name="0", x=64, y=160),
                NetLabelModel(id="l_vin", name="VIN", x=64, y=80),
                NetLabelModel(id="l_vout", name="VOUT", x=336, y=wy),
            ],
        )

    # 1. DC operating point at wiper=0.3 -> V(VOUT) == 3.0V
    sch03 = _build_pot_divider(0.3)
    sim03 = run_simulation(SimulationRequest(schematic=sch03, analysis="op"))
    assert sim03["success"] is True, f"DC sim failed: {sim03.get('error')}"
    assert sim03["op"]["converged"] is True
    vout_03 = sim03["op"]["node_voltages"]["VOUT"]
    assert vout_03 == pytest.approx(3.0, abs=1e-2), f"Expected V(VOUT)=3.0V at wiper=0.3, got {vout_03}"

    # 2. DC operating point at wiper=0.7 -> V(VOUT) == 7.0V
    sch07 = _build_pot_divider(0.7)
    sim07 = run_simulation(SimulationRequest(schematic=sch07, analysis="op"))
    assert sim07["success"] is True
    vout_07 = sim07["op"]["node_voltages"]["VOUT"]
    assert vout_07 == pytest.approx(7.0, abs=1e-2), f"Expected V(VOUT)=7.0V at wiper=0.7, got {vout_07}"

    # 3. SPICE netlist splits varres into _A (7k) & _B (3k) and emits varcap
    cir = generate_spice_netlist(sch03)
    assert "* Variable Resistor VR1" in cir
    assert "R_VR1_A " in cir and "R_VR1_B " in cir
    assert "7k" in cir and "3k" in cir
    assert "* Variable Capacitor VC1" in cir
    assert "C_VC1 " in cir

    # 4. LTspice .asc export & round-trip import preserves varres and varcap
    asc = export_ltspice_asc(sch03)
    assert ";VarRes VR1" in asc
    assert ";VarCap VC1" in asc
    reimp = import_ltspice_asc(asc)
    types_by_ref = {c.refdes: c.type for c in reimp.components}
    assert types_by_ref.get("VR1") == "varres"
    assert types_by_ref.get("VC1") == "varcap"


# ===========================================================================
# FEATURE 2: Interactive Training Data Label Editor (/training.html + API)
# ===========================================================================

def test_feature2_training_data_label_editor_e2e_put_and_revert(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Verify `/training.html` serves the editor UI and `PUT .../labels` + `POST .../revert`
    persist atomically, create `.bak`, support `varres`/`varcap`, and restore exact originals
    in an isolated temporary catalog (zero writes to real `training/`).
    """
    troot = tmp_path / "training"
    mb_dir = troot / "multi_brand_tiles"
    (mb_dir / "images").mkdir(parents=True)
    (mb_dir / "labels_distilled").mkdir(parents=True)
    (mb_dir / "annotations").mkdir(parents=True)

    # Create a tiny valid PNG tile + initial YOLO .txt + Gemini JSON + manifest
    tile_png = mb_dir / "images" / "qa_demo_tile.png"
    Image.new("RGB", (400, 300), color=(255, 255, 255)).save(tile_png)

    yolo_txt = mb_dir / "labels_distilled" / "qa_demo_tile.txt"
    orig_yolo = (
        "0 0.500000 0.500000 0.100000 0.200000 "
        "0.500000 0.400000 2 0.500000 0.600000 2 "
        "0.000000 0.000000 0 0.000000 0.000000 0\n"
    )
    yolo_txt.write_text(orig_yolo, encoding="utf-8")

    gem_json = mb_dir / "annotations" / "qa_demo_tile.json"
    orig_gem_obj = {
        "audit_summary": "QA baseline tile",
        "objects": [
            {"cls": "res", "ymin": 400, "xmin": 450, "ymax": 600, "xmax": 550, "refdes": "R10", "part_number": None},
        ],
    }
    orig_gem = json.dumps(orig_gem_obj, indent=2)
    gem_json.write_text(orig_gem, encoding="utf-8")

    (mb_dir / "manifest.json").write_text(
        json.dumps(
            {
                "brands": {"pioneer": {"name": "Pioneer SX-550"}},
                "tiles": [
                    {
                        "tile_id": "qa_demo_tile",
                        "brand": "pioneer",
                        "split": "val",
                        "hard_negative": False,
                        "w": 400,
                        "h": 300,
                        "image_path": "images/qa_demo_tile.png",
                        "annotation_path": "annotations/qa_demo_tile.json",
                        "label_path": "labels_distilled/qa_demo_tile.txt",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Wire isolated catalog into FastAPI app
    iso_catalog = TrainingDataCatalog(training_root=troot)
    monkeypatch.setattr(main_mod, "training_catalog", iso_catalog)
    client = TestClient(main_mod.app)

    # 1. /training.html serves interactive editor controls
    html_resp = client.get("/training.html")
    assert html_resp.status_code == 200
    for marker in ("btnToggleEditMode", "btnSaveEdits", "btnRevertOriginal", "btnUndo", "selectedEditorPanel"):
        assert marker in html_resp.text, f"Missing editor DOM marker {marker!r} in /training.html"

    # 2. Discover item_id in isolated catalog
    items_resp = client.get("/api/training-data/items")
    assert items_resp.status_code == 200
    items = items_resp.json()["items"]
    assert len(items) == 1
    item_id = items[0].get("item_id") or items[0].get("id")
    assert item_id == "multi_brand_tiles:qa_demo_tile"

    # 3. PUT updated labels (including varres & varcap in Gemini objects + updated YOLO box)
    put_payload = {
        "yolo_boxes": [
            {
                "cls": "res",
                "cx": 0.40,
                "cy": 0.40,
                "w": 0.12,
                "h": 0.22,
                "keypoints": [
                    {"name": "p0", "x": 0.40, "y": 0.29, "vis": 2},
                    {"name": "p1", "x": 0.40, "y": 0.51, "vis": 2},
                ],
            }
        ],
        "gemini_objects": [
            {"type": "varres", "refdes": "VR1", "value": "10k", "norm_bbox": [0.30, 0.25, 0.12, 0.25]},
            {"type": "varcap", "refdes": "VC1", "value": "50p", "norm_bbox": [0.60, 0.35, 0.10, 0.15]},
        ],
    }
    put_resp = client.put(f"/api/training-data/items/{item_id}/labels", json=put_payload)
    assert put_resp.status_code == 200, f"PUT labels failed: {put_resp.text}"
    put_body = put_resp.json()
    assert put_body["has_backup"] is True
    gem_types = [o["cls"] for o in put_body["gemini_objects"]]
    assert gem_types == ["varres", "varcap"]
    assert yolo_txt.with_name(f"{yolo_txt.name}.bak").is_file()
    assert gem_json.with_name(f"{gem_json.name}.bak").is_file()

    # 4. POST revert restores exact original files
    rev_resp = client.post(f"/api/training-data/items/{item_id}/revert")
    assert rev_resp.status_code == 200, f"POST revert failed: {rev_resp.text}"
    assert rev_resp.json()["has_backup"] is False
    assert yolo_txt.read_text(encoding="utf-8") == orig_yolo
    assert gem_json.read_text(encoding="utf-8") == orig_gem


# ===========================================================================
# FEATURE 3: Capacitor (+) Polarity & False-Junction/Crossing Suppression
# ===========================================================================

def _draw_plus_mark(canvas: np.ndarray, cx: int, cy: int, arm: int = 5) -> None:
    cv2.line(canvas, (cx - arm, cy), (cx + arm, cy), 255, 2)
    cv2.line(canvas, (cx, cy - arm), (cx, cy + arm), 255, 2)


def test_feature3_capacitor_plus_polarity_and_false_junction_suppression_synthetic():
    """
    Synthetic all-4-sides (`T`, `B`, `L`, `R`) capacitor `+` polarity detection:
      - Promotes `cap -> polcap`
      - Sets exact LTspice rotation (`T->R0`, `R->R90`, `B->R180`, `L->R270`)
      - Orders `el.ports` as `[+, -]`
      - Builds wire-safe `plus_mask` preserving axial lead ink
      - Suppresses fake junctions & crossings on every `+` mark while keeping genuine junctions!
    """
    h, w = 260, 620
    binary = np.zeros((h, w), dtype=np.uint8)

    # 1. Vertical cap with '+' on TOP ('T' -> R0) at (90, 120)
    _draw_synthetic_cap(binary, 90, 120, plate_half=14, gap_half=5)
    _draw_plus_mark(binary, 108, 102, arm=5)

    # 2. Vertical cap with '+' on BOTTOM ('B' -> R180) at (230, 120)
    _draw_synthetic_cap(binary, 230, 120, plate_half=14, gap_half=5)
    _draw_plus_mark(binary, 248, 138, arm=5)

    # 3. Horizontal cap with '+' on LEFT ('L' -> R270) at (380, 120)
    cv2.line(binary, (340, 120), (375, 120), 255, 2)
    cv2.line(binary, (385, 120), (420, 120), 255, 2)
    cv2.line(binary, (375, 106), (375, 134), 255, 2)
    cv2.line(binary, (385, 106), (385, 134), 255, 2)
    _draw_plus_mark(binary, 362, 102, arm=5)

    # 4. Horizontal cap with '+' on RIGHT ('R' -> R90) at (530, 120)
    cv2.line(binary, (490, 120), (525, 120), 255, 2)
    cv2.line(binary, (535, 120), (570, 120), 255, 2)
    cv2.line(binary, (525, 106), (525, 134), 255, 2)
    cv2.line(binary, (535, 106), (535, 134), 255, 2)
    _draw_plus_mark(binary, 548, 102, arm=5)

    els = [
        DetectedElement(
            id="cap_T", comp_type="cap", bbox=(74, 110, 32, 20), cx=90.0, cy=120.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 90.0, "y": 115.0}, {"name": "p1", "side": "B", "x": 90.0, "y": 125.0}],
        ),
        DetectedElement(
            id="cap_B", comp_type="cap", bbox=(214, 110, 32, 20), cx=230.0, cy=120.0, rotation="R0", confidence=0.95,
            ports=[{"name": "p0", "side": "T", "x": 230.0, "y": 115.0}, {"name": "p1", "side": "B", "x": 230.0, "y": 125.0}],
        ),
        DetectedElement(
            id="cap_L", comp_type="cap", bbox=(370, 104, 20, 32), cx=380.0, cy=120.0, rotation="R90", confidence=0.95,
            ports=[{"name": "p0", "side": "L", "x": 375.0, "y": 120.0}, {"name": "p1", "side": "R", "x": 385.0, "y": 120.0}],
        ),
        DetectedElement(
            id="cap_R", comp_type="cap", bbox=(520, 104, 20, 32), cx=530.0, cy=120.0, rotation="R90", confidence=0.95,
            ports=[{"name": "p0", "side": "L", "x": 525.0, "y": 120.0}, {"name": "p1", "side": "R", "x": 535.0, "y": 120.0}],
        ),
    ]

    res = detect_capacitor_plus_marks(binary, els)
    assert res["promoted_polcaps"] == 4
    assert len(res["plus_marks"]) == 4

    expected = {"cap_T": ("T", "R0"), "cap_B": ("B", "R180"), "cap_L": ("L", "R270"), "cap_R": ("R", "R90")}
    for el in els:
        exp_side, exp_rot = expected[el.id]
        assert el.comp_type == "polcap"
        assert el.rotation == exp_rot, f"{el.id}: expected {exp_rot}, got {el.rotation}"
        assert el.annotations.get("positive_terminal_side") == exp_side
        assert el.annotations.get("plus_mark", {}).get("side") == exp_side
        assert el.ports[0]["name"] == "+" and el.ports[0]["side"] == exp_side
        assert el.ports[1]["name"] == "-"

    # Axial lead wires remain 100% untouched by plus_mask!
    pmask = res["plus_mask"]
    assert int(pmask[102, 108]) > 0  # '+' pixel is masked
    assert int(pmask[102, 90]) == 0  # axial lead at x=90 is NOT masked!

    # False junctions & crossings on the 4 '+' marks are suppressed by fusion's NN `cap_plus`
    # suppression; genuine distant junction survives!
    vres_pm = VisionResult(
        cap_plus_marks=[
            VisionCapPlus(
                x=float(pm["x"]),
                y=float(pm["y"]),
                confidence=0.90,
                bbox=tuple(pm["bbox"]),
            )
            for pm in res["plus_marks"]
        ],
        junctions=[
            VisionJunction(x=108.0, y=102.0, confidence=0.90),
            VisionJunction(x=248.0, y=138.0, confidence=0.90),
            VisionJunction(x=30.0, y=230.0, confidence=0.90),  # genuine distant junction!
        ],
        crossings=[
            VisionCrossing(x=362.0, y=102.0, confidence=0.90),
            VisionCrossing(x=548.0, y=102.0, confidence=0.90),
        ],
    )
    fj, _, _, fc = _fuse_junctions_and_crossings_typed(
        vres_pm, VectorGraph(width=w, height=h)
    )
    assert len(fj) == 1 and fj[0][0] == 30.0 and fj[0][1] == 230.0
    assert len(fc) == 0


@pytest.mark.skipif(not (HIRES_TILES / "tile_12_psu_reg.png").is_file(), reason="Pioneer tile_12 not present")
def test_feature3_capacitor_plus_polarity_on_real_pioneer_tile12_and_c43_connectivity():
    """
    Real Pioneer `tile_12_psu_reg.png`:
      - Recognizes >= 6 electrolytic capacitor `+` marks with ZERO false junctions/crossings
        within 18px of any detected `+` mark
      - Every `+`-marked cap is `polcap` with rotation matching `PLUS_SIDE_TO_POLCAP_ROT[side]`
      - Regression guard for Bug 2: top-left `C43` polcap has BOTH `+` and `-` connected!
    """
    p12 = HIRES_TILES / "tile_12_psu_reg.png"
    res = extract_schematic_from_gif(p12.read_bytes(), p12.name, CVOptions(enable_ocr=True))
    sch = res["schematic"]
    meta = res["meta"]
    topo = extract_topology(sch)
    unconn_keys = {(cc.id, pn) for (cc, pn, _pt) in topo.unconnected_pins}

    catalog = _assert_valid_5_layer_catalog(meta, ctx="tile_12_psu_reg")
    s3_items = catalog[2]["items"]
    # Strictly zero junctions or crossings surviving on/near any detected `+` polarity mark!
    false_juncs_on_plus = [
        (pm, jc, float(np.hypot(pm["x"] - jc["x"], pm["y"] - jc["y"])))
        for pm in s3_items["plus_marks"]
        for jc in (s3_items["junctions"] + s3_items["crossings"])
        if float(np.hypot(pm["x"] - jc["x"], pm["y"] - jc["y"])) < 18.0
    ]
    assert false_juncs_on_plus == [], (
        f"False junction/crossing survived within 18px of cap '+' mark on tile_12: {false_juncs_on_plus}"
    )

    plus_caps = [c for c in sch.components if (c.annotations or {}).get("plus_mark")]
    assert len(plus_caps) >= 6
    for c in plus_caps:
        assert c.type == "polcap"
        side = c.annotations["plus_mark"]["side"]
        assert c.rotation == PLUS_SIDE_TO_POLCAP_ROT[side], (
            f"tile_12 {c.id} ({c.refdes}): side={side} mismatched rot={c.rotation}"
        )

    # Regression guard for Bug 2: C43 (top-left vertical polcap near bbox ~[134, 87, 40, 37])
    c43_cands = [
        c for c in sch.components
        if c.type == "polcap" and c.source_bbox
        and abs(c.source_bbox[0] - 134) <= 30 and abs(c.source_bbox[1] - 87) <= 30
    ]
    assert len(c43_cands) == 1, f"Expected C43 near (134, 87), got {c43_cands}"
    c43 = c43_cands[0]
    assert (c43.id, "+") not in unconn_keys, f"tile_12 C43 '+' pin disconnected! topo={topo.component_pin_nets.get(c43.id)}"
    assert (c43.id, "-") not in unconn_keys, f"tile_12 C43 '-' pin disconnected! topo={topo.component_pin_nets.get(c43.id)}"


# ===========================================================================
# FEATURE 4: All 5 Detection Layers, Catalog Schema Parity & All 9 HTTP Layers
# ===========================================================================

@pytest.mark.skipif(not (HIRES_TILES / "tile_08_af_muting.png").is_file(), reason="Pioneer hires tiles not present")
def test_feature4_five_detection_layers_catalog_schema_and_all_9_http_layers(isolated_client):
    """
    Verify:
      1) Workbench `POST /api/extract` returns full 5-stage `meta['layers']['catalog']`
         and serves ALL 9 `VALID_LAYERS` over `/api/assets/{asset_id}/{layer}` as HTTP 200 PNG.
      2) Storefront `POST /api/jobs/upload` returns full 5-stage `meta['layers']['catalog']`
         and serves ALL 9 `VALID_LAYERS` over `/api/jobs/{job_id}/image/{layer}` as HTTP 200 PNG.
    """
    client, _store, _assets = isolated_client
    assert set(VALID_LAYERS) == {
        "original",
        "preprocessed",
        "vectors",
        "wires",
        "detections",
        "layer_background",
        "layer_text",
        "layer_text_removed",
        "layer_components",
        "layer_lines",
    }

    # 1. Workbench /api/extract + /api/assets/{asset_id}/{layer} (all 9 layers)
    tile08 = HIRES_TILES / "tile_08_af_muting.png"
    ext_resp = client.post(
        "/api/extract",
        files={"file": (tile08.name, tile08.read_bytes(), "image/png")},
    )
    assert ext_resp.status_code == 200, f"/api/extract failed: {ext_resp.text[:300]}"
    ext_body = ext_resp.json()
    _assert_valid_5_layer_catalog(ext_body["meta"], ctx="workbench /api/extract tile_08")

    asset_id = ext_body.get("asset_id")
    assert asset_id, "Expected asset_id in /api/extract response"
    preview_urls = ext_body.get("preview_urls") or {}
    for layer in VALID_LAYERS:
        assert layer in preview_urls, f"Missing {layer!r} in /api/extract preview_urls"
        r_img = client.get(f"/api/assets/{asset_id}/{layer}")
        _assert_valid_png_response(r_img, f"/api/assets/{asset_id}/{layer}")

    # 2. Storefront /api/jobs/upload + /api/jobs/{job_id}/image/{layer} (all 9 layers)
    tile12 = HIRES_TILES / "tile_12_psu_reg.png"
    job_resp = client.post(
        "/api/jobs/upload",
        files={"file": (tile12.name, tile12.read_bytes(), "image/png")},
    )
    assert job_resp.status_code == 200, f"/api/jobs/upload failed: {job_resp.text[:300]}"
    job_body = job_resp.json()
    job_id = job_body["job_id"]
    _assert_valid_5_layer_catalog(job_body["meta"], ctx="storefront /api/jobs/upload tile_12")

    job_preview_urls = job_body.get("preview_urls") or {}
    for layer in VALID_LAYERS:
        assert layer in job_preview_urls, f"Missing {layer!r} in job preview_urls"
        r_jimg = client.get(f"/api/jobs/{job_id}/image/{layer}")
        _assert_valid_png_response(r_jimg, f"/api/jobs/{job_id}/image/{layer}")


@pytest.mark.skipif(not FULL_SX550.is_file(), reason="Full Pioneer SX-550 scan not present")
def test_feature4_large_sheet_catalog_parity_with_single_tile():
    """
    Verify large-sheet pipeline (`pioneer_sx550.png`, 9527x6806) emits the EXACT same
    5-stage `meta['layers']['catalog']` schema as single-tile, with `varres`, `varcap`,
    and ZERO auto-numbered RefDes!
    """
    res = extract_schematic_from_gif(FULL_SX550.read_bytes(), FULL_SX550.name, CVOptions(enable_ocr=True))
    sch = res["schematic"]
    meta = res["meta"]

    catalog = _assert_valid_5_layer_catalog(meta, ctx="large_sheet Pioneer SX-550")
    s3_sum = catalog[2]["summary"]
    assert s3_sum["varres"] >= 5, f"Expected >=5 varres on full SX-550, got {s3_sum['varres']}"
    assert s3_sum["varcap"] >= 5, f"Expected >=5 varcap on full SX-550, got {s3_sum['varcap']}"

    # Zero auto-numbers across entire 450+ component full-sheet extraction
    for c in sch.components:
        src = (c.annotations or {}).get("refdes_source")
        assert src in ("ocr", "none"), f"Full sheet {c.id} has invalid refdes_source={src!r}"
        if src == "none":
            assert c.refdes == ""


def test_live_server_and_testclient_ui_and_library_endpoints(isolated_client):
    """
    Verify Storefront (`/`), Workbench (`/workbench.html`), Training Editor (`/training.html`),
    and `/api/library` via FastAPI `TestClient` AND against live `http://localhost:8000` (if running).
    """
    client, _, _ = isolated_client

    # 1. FastAPI TestClient checks
    r_sf = client.get("/")
    assert r_sf.status_code == 200
    for marker in ("allLayersWrap", "layerContentsPanel", 'data-view="layer_background"', 'data-view="layer_text"', 'data-view="layer_components"', 'data-view="layer_lines"', 'data-view="all_layers"'):
        assert marker in r_sf.text, f"Storefront `/` missing {marker!r}"

    r_wb = client.get("/workbench.html")
    assert r_wb.status_code == 200
    for marker in ("paneLayers", "btnCvAllLayers", "btnOpenAllLayersModal", "layersTabCount"):
        assert marker in r_wb.text, f"Workbench `/workbench.html` missing {marker!r}"
    r_app_js = client.get("/js/app.js")
    assert r_app_js.status_code == 200
    assert '"varres"' in r_app_js.text and '"varcap"' in r_app_js.text
    r_sym_js = client.get("/js/symbols.js")
    assert r_sym_js.status_code == 200
    assert "varres" in r_sym_js.text and "varcap" in r_sym_js.text and "dy: 48" in r_sym_js.text

    r_tr = client.get("/training.html")
    assert r_tr.status_code == 200
    assert "btnToggleEditMode" in r_tr.text and "btnSaveEdits" in r_tr.text and "btnRevertOriginal" in r_tr.text

    r_lib = client.get("/api/library")
    assert r_lib.status_code == 200
    lib = r_lib.json()
    syms = lib["symbols"]
    assert "varres" in syms and "varcap" in syms
    for p in syms["varres"]["pins"]:
        assert p["dx"] % GRID_SIZE == 0 and p["dy"] % GRID_SIZE == 0

    # 2. Optional live check against http://localhost:8000 if a server is running
    try:
        with urllib.request.urlopen("http://localhost:8000/api/library", timeout=2.0) as resp:
            assert resp.status == 200
            live_lib = json.loads(resp.read().decode("utf-8"))
            assert "varres" in live_lib["symbols"] and "varcap" in live_lib["symbols"]
        for path in ("/", "/workbench.html", "/training.html"):
            with urllib.request.urlopen(f"http://localhost:8000{path}", timeout=2.0) as resp:
                assert resp.status == 200
                body = resp.read().decode("utf-8")
                assert len(body) > 500
    except (urllib.error.URLError, TimeoutError, ConnectionRefusedError):
        # Live server not running in CI/offline test environment — TestClient checks above cover everything.
        pass
