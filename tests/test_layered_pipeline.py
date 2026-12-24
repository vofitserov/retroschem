"""
Comprehensive tests for the 5-stage Layered Circuit Decomposition Pipeline:
  Layer 1 — BackgroundLayer (dotted/dashed outline masking + solid wire intersection healing)
  Layer 2 — TextLayer (OCR coords, direction, semantic category + intersection-safe text masking)
  Layer 3 — ComponentsLayer (text-free component, dot/T junction, plain crossing & external port detection)
  Layer 4 — LineLayer (strictly connected wire graph linking component ports, junctions, crossings & external ports)
  Stage 5 — Proximity Labeling (horizontal/vertical proximity RefDes/value/part-number assignment preserving pins)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from backend.recognition.pipeline import recognize_dict as extract_schematic_from_gif
from backend.recognition.stages.s1_scan import _preprocess_vintage_image, decode_gif_bytes
from backend.models import CVOptions, ComponentModel
from backend.recognition.layered import run_layered_decomposition
from backend.recognition.report import render_layer_previews
from backend.recognition.stages.s2_ocr import extract_text_layer, heal_wire_intersections_across_mask
from backend.recognition.stages.s3_components import extract_components_layer
from backend.recognition.stages.s4_outlines import BackgroundLayer
from backend.recognition.stages.s6_layout import extract_line_layer
from backend.recognition.stages.s7_values import (
    _update_component_type_preserving_pins,
    label_circuit_from_layers,
)
from backend.ocr.classify import classify_token_category
from backend.vector_decomp.schema import AnnotatedTextToken
from backend.vintage_library import get_world_pins

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
PIONEER_TILES = FIXTURES / "pioneer_sx550_tiles"
PIONEER_VAL = ROOT / "training" / "pioneer_val_tiles"
TOSHIBA_VAL = ROOT / "training" / "toshiba_tiles" / "images"


def _find_fixture(name: str) -> Optional[Path]:
    for base in (ROOT / "schematics", FIXTURES, PIONEER_TILES, PIONEER_VAL, TOSHIBA_VAL, ROOT / "tests"):
        cand = base / name
        if cand.is_file():
            return cand
    found = list(ROOT.rglob(name))
    return found[0] if found else None


def _is_connected(binary: np.ndarray, p1: tuple[int, int], p2: tuple[int, int]) -> bool:
    """Return True iff pixel p1 and pixel p2 belong to the same 8-connected ink component."""
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(bin_u8, connectivity=8)
    l1 = int(labels[p1[1], p1[0]])
    l2 = int(labels[p2[1], p2[0]])
    return l1 > 0 and l1 == l2


# ---------------------------------------------------------------------------
# Layer 1: Background Layer (Dotted/Dashed Outlines + Solid Wire Intersections)
# ---------------------------------------------------------------------------

def test_background_layer_masks_dotted_outline_and_keeps_crossing_wires_solid():
    """
    A horizontal dashed module outline crossed by two vertical solid circuit wires
    must be masked out on Layer 1 while BOTH crossing vertical wires remain 100%
    solidly connected from top to bottom.
    """
    h, w = 260, 420
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Horizontal dashed outline across y=130
    for x0 in range(20, 400, 26):
        cv2.line(gray, (x0, 130), (min(400, x0 + 13), 130), 0, 2)

    # Vertical dashed outline down x=395
    for y0 in range(30, 230, 26):
        cv2.line(gray, (395, y0), (395, min(230, y0 + 13)), 0, 2)

    # Solid vertical wire #1 crossing directly through a dash at x=104 (inside dash 98..111!)
    cv2.line(gray, (104, 24), (104, 236), 0, 2)
    # Solid vertical wire #2 crossing directly through a dash at x=234 (inside dash 228..241!)
    cv2.line(gray, (234, 24), (234, 236), 0, 2)
    # Solid horizontal wire crossing the vertical dashed outline at y=188
    cv2.line(gray, (240, 188), (416, 188), 0, 2)

    from backend.vision_model.wire_field import detect_neural_outlines

    binary = (gray < 128).astype(np.uint8) * 255
    dd = detect_neural_outlines(binary, gray=gray)
    assert dd is not None

    # Dotted/dashed outlines detected without erasing perpendicular crossing wires
    assert int(np.count_nonzero(dd.mask)) >= 80
    assert len(dd.tracks) >= 1

    clean_binary = np.where((binary > 0) & (dd.mask == 0), 255, 0).astype(np.uint8)
    assert clean_binary[130, 50] == 0

    # Both crossing vertical solid wires stay 100% solidly connected end-to-end!
    assert _is_connected(clean_binary, (104, 30), (104, 230))
    assert _is_connected(clean_binary, (234, 30), (234, 230))
    assert _is_connected(clean_binary, (250, 188), (412, 188))


def test_heal_wire_intersections_bridges_h_v_and_t_junction_breaks():
    """Direct unit test of active directional wire healing across an erased crossing region."""
    h, w = 200, 240
    orig = np.zeros((h, w), dtype=np.uint8)
    # Continuous H wire at y=80 and V wire at x=120 forming a cross, plus a T-corner at (180, 140)
    cv2.line(orig, (20, 80), (220, 80), 255, 2)
    cv2.line(orig, (120, 20), (120, 180), 255, 2)
    cv2.line(orig, (180, 140), (230, 140), 255, 2)
    cv2.line(orig, (180, 140), (180, 190), 255, 2)

    # Simulate an erasure punching a 10px gap through both the cross and the L-corner
    erased = np.zeros((h, w), dtype=np.uint8)
    erased[75:86, 115:126] = 255
    erased[137:144, 177:184] = 255

    broken = orig.copy()
    broken[erased > 0] = 0
    assert not _is_connected(broken, (30, 80), (210, 80))
    assert not _is_connected(broken, (120, 30), (120, 170))
    assert not _is_connected(broken, (220, 140), (180, 185))

    healed, cnt = heal_wire_intersections_across_mask(orig, erased, broken, stroke_w=2.0)
    assert cnt >= 2
    assert _is_connected(healed, (30, 80), (210, 80))
    assert _is_connected(healed, (120, 30), (120, 170))
    assert _is_connected(healed, (220, 140), (180, 185))


# ---------------------------------------------------------------------------
# Layer 2: Text Layer (Coordinates, Direction, Categories & Wire-Safe Masking)
# ---------------------------------------------------------------------------

def test_classify_token_category_covers_all_required_semantic_groups():
    """Verify semantic categorization covers part numbers, nominal values, transistor/IC codes, voltages, and pins."""
    samples = [
        ("2SC945A", "part_number", "npn", "transistor_code"),
        ("2SA733", "part_number", "pnp", "transistor_code"),
        ("HA1138", "part_number", "ic", "ic_code"),
        ("OPA2134", "part_number", "opamp", "ic_code"),
        ("1S2473", "part_number", "diode", "part_number"),
        ("4.7k", "value", "res", "nominal_value"),
        ("R105", "refdes", "res", "refdes"),
        ("+12V", "net", None, "voltage_point"),
        ("-30V", "net", None, "voltage_point"),
        ("14", "other", None, "external_connection"),
        ("GND", "net", "gnd", "net_label"),
    ]
    for txt, role, hint, expected_cat in samples:
        tok = AnnotatedTextToken(
            text=txt,
            raw_text=txt,
            cx=50.0,
            cy=50.0,
            bbox=(40, 40, 20, 20),
            score=0.92,
            role=role,
            comp_hint=hint,
        )
        assert classify_token_category(tok) == expected_cat, f"Failed for {txt}"


def test_text_layer_preserves_direction_and_keeps_intersecting_wire_connected():
    """
    Layer 2 must recognize BOTH horizontal and vertical text labels, record explicit
    direction (`H` vs `V`/`V_DOWN`) + angle + category, mask the text out of both
    binary & grayscale canvases, AND keep a solid wire crossing directly behind a
    text label 100% solidly connected!
    """
    h, w = 380, 520
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Solid horizontal wire passing straight across y=105 (right behind 'R101' / '47K')
    cv2.line(gray, (30, 105), (480, 105), 0, 2)
    # Solid vertical wire passing down x=360
    cv2.line(gray, (360, 40), (360, 340), 0, 2)

    # Horizontal labels touching/grazing the horizontal wire + clean space
    cv2.putText(gray, "R101", (95, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "47K", (210, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "2SC945A", (80, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "+12V", (80, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 0, 2, cv2.LINE_AA)

    # Vertical bottom-to-top label ('C205') drawn on a rotated patch and pasted right of x=360
    vpatch = np.full((60, 160), 255, dtype=np.uint8)
    cv2.putText(vpatch, "C205", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    vrot = cv2.rotate(vpatch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray[150 : 150 + vrot.shape[0], 385 : 385 + vrot.shape[1]] = vrot

    binary = (gray < 140).astype(np.uint8) * 255
    txt = extract_text_layer(gray, binary, enable_ocr=True)

    assert len(txt.tokens) >= 4
    texts_upper = {t.text.upper() for t in txt.tokens}
    assert any("R101" in s for s in texts_upper)
    assert any("2SC945" in s for s in texts_upper)

    # Every token preserves valid direction, angle_deg, and category
    for t in txt.tokens:
        assert t.direction in ("H", "V", "V_DOWN")
        assert t.angle_deg in (0.0, 90.0, 270.0)
        assert t.category != ""

    # Confirm both H and V reading directions are recorded
    assert txt.counts_by_direction.get("H", 0) >= 2
    assert (txt.counts_by_direction.get("V", 0) + txt.counts_by_direction.get("V_DOWN", 0)) >= 1

    # Text pixels are masked on no_text_binary and whitened on no_text_gray
    assert int(np.count_nonzero(txt.text_mask)) >= 200
    assert int(np.count_nonzero(txt.no_text_binary[200:245, 75:230])) < int(np.count_nonzero(binary[200:245, 75:230])) * 0.25

    # Intersecting horizontal & vertical solid wires stay 100% solidly connected!
    assert _is_connected(txt.no_text_binary, (40, 105), (470, 105))
    assert _is_connected(txt.no_text_binary, (360, 50), (360, 330))


# ---------------------------------------------------------------------------
# Stage 5 Helper: Zero Pin Drift When Type/Rotation Refines Post-Line-Layer
# ---------------------------------------------------------------------------

def test_stage5_type_refinement_preserves_exact_layer4_world_pin_coords():
    """
    When Stage 5 OCR refines `diode` (R180) <-> `zener` (R0) or `polcap` <-> `diode`,
    shifting `(comp.x, comp.y)` by pin-midpoint delta must keep BOTH world pin endpoints
    at the exact same grid coordinates traced in Layer 4 (0px pin drift!).
    """
    comp = ComponentModel(
        id="c1",
        refdes="D1",
        type="diode",
        value="1N4148",
        x=320,
        y=256,
        rotation="R180",
    )
    old_pin_set = {(p["x"], p["y"]) for p in get_world_pins(comp.type, comp.x, comp.y, comp.rotation)}
    assert len(old_pin_set) == 2

    # Flip diode R180 -> zener R0 (opposite internal pin offset relative to origin!)
    _update_component_type_preserving_pins(comp, "zener", "R0")
    new_pin_set = {(p["x"], p["y"]) for p in get_world_pins(comp.type, comp.x, comp.y, comp.rotation)}

    assert comp.type == "zener"
    assert comp.rotation == "R0"
    assert new_pin_set == old_pin_set, f"Pin drift detected: {old_pin_set} != {new_pin_set}"


# ---------------------------------------------------------------------------
# Layer Separation & Real Vintage Schematic End-to-End Verification
# ---------------------------------------------------------------------------

def test_strict_layer_ordering_and_separation_on_pioneer_af_muting():
    """
    Run Layers 1 -> 2 -> 3 -> 4 -> Stage 5 step-by-step on real Pioneer `tile_08_af_muting.png`:
      - Layer 1 masks dash-dot module outline tracks
      - Layer 2 extracts H + V tokens (transistor codes, RefDes, nominal values, voltage points)
      - Layer 3 finds components + ports + dot/T junctions + plain crossings + external ports
        on the text-free canvas WITHOUT RefDes/value OCR labels assigned yet
      - Layer 4 builds strictly connected wires (0 dangling tips, 0 floating segments)
      - Stage 5 assigns RefDes, nominal values & part numbers after Layer 4, preserving all wires
    """
    p = _find_fixture("tile_08_af_muting.png")
    if p is None:
        pytest.skip("tile_08_af_muting.png fixture not available")

    bgr, _ = decode_gif_bytes(p.read_bytes())
    opts = CVOptions()
    gray, binary, rsc, sk, dense = _preprocess_vintage_image(bgr, opts)
    bgr_work = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None

    # Step 2: OCR on untouched original scan (no pre-OCR dotted-line erasure!)
    txt = extract_text_layer(gray, binary, bgr=bgr_work, enable_ocr=True, is_dense_sheet=dense, min_wire_length=opts.min_wire_length)
    assert len(txt.tokens) >= 20
    assert txt.counts_by_direction.get("H", 0) >= 8
    assert txt.counts_by_direction.get("V", 0) >= 10
    assert int(np.count_nonzero(txt.text_mask)) > 5000

    # Steps 3 & 4: Components (geometry-only) + post-YOLO neural non-wire outlines
    bg = BackgroundLayer.from_scan(gray, binary, bgr=bgr_work)
    comp_layer = extract_components_layer(
        bg,
        txt,
        min_wire_length=opts.min_wire_length,
        gap_bridge=opts.gap_bridge,
        is_dense_sheet=dense,
        use_vision_model=True,
        enable_local_ocr=True,
    )
    assert int(np.count_nonzero(bg.dotted_mask)) > 1000
    assert len(bg.dotted_tracks) >= 2
    assert len(comp_layer.elements) >= 16
    assert all(el.refdes is None and el.value is None and el.part_number is None for el in comp_layer.elements)
    assert (len(comp_layer.dot_junctions) + len(comp_layer.t_junctions)) >= 12
    assert len(comp_layer.external_ports) >= 6
    assert all(len(el.ports) >= 1 for el in comp_layer.elements)

    # Layer 4 (wires strictly connected between component ports, junctions, crossings & external ports)
    line_layer = extract_line_layer(bg, txt, comp_layer, resize_scale=rsc, grid_scale_mult=1.0)
    assert len(line_layer.wires) >= 40
    assert int(line_layer.trace_result.repair_stats.get("dangling_tips_remaining", 0)) == 0

    # Snapshot exact Layer 4 world pin coordinates for every component before Stage 5 labeling
    pre_stage5_pins = {
        c.id: {(pt["x"], pt["y"]) for pt in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins)}
        for c in line_layer.components
    }

    # Stage 5 (proximity labeling AFTER all 4 layers)
    labeled_comps, labels, notes, lstats = label_circuit_from_layers(
        bg, txt, comp_layer, line_layer, enable_ocr=True, is_dense_sheet=dense
    )
    assert lstats["values_assigned"] >= 9
    assert lstats["part_numbers_assigned"] >= 2

    # Verify ZERO pin coordinate drift from Layer 4 -> Stage 5!
    for c in labeled_comps:
        after_pins = {(pt["x"], pt["y"]) for pt in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins)}
        assert after_pins == pre_stage5_pins[c.id], f"Stage 5 drifted pins on {c.refdes}: {pre_stage5_pins[c.id]} -> {after_pins}"

    pns = {(c.part_number or "").upper() for c in labeled_comps if c.part_number}
    assert "2SC945A" in pns
    assert "2SA733" in pns
    assert "1S2473" in pns


def test_layered_pipeline_eliminates_text_ghost_fps_on_buck_and_toshiba():
    """
    Because Layer 2 masks text BEFORE Layer 3 runs YOLO:
      - `te_BuckRegulator.gif` must have 0 fake transformers on prose text ('50 turns 0.25mm wire...')
      - `toshiba_val_06_psu_reg.png` must have 0 fake antennas AND accurately recognize D902, D907, D901X
    """
    p_buck = _find_fixture("te_BuckRegulator.gif")
    if p_buck is not None:
        res_b = extract_schematic_from_gif(p_buck.read_bytes(), filename=p_buck.name, options=CVOptions())
        comps_b = res_b["schematic"].components
        assert sum(1 for c in comps_b if c.type == "transformer") == 0
        assert "layers" in res_b["meta"]
        for k in ("layer_background", "layer_text", "layer_components", "layer_lines"):
            assert res_b["previews"].get(k, "").startswith("data:image/png;base64,")

    p_tosh = _find_fixture("toshiba_val_06_psu_reg.png")
    if p_tosh is not None:
        res_t = extract_schematic_from_gif(p_tosh.read_bytes(), filename=p_tosh.name, options=CVOptions())
        comps_t = res_t["schematic"].components
        assert sum(1 for c in comps_t if c.type == "antenna") == 0
        assert res_t["meta"]["layers"]["lines"]["dangling_tips_remaining"] == 0
        pns_t = {(c.part_number or "").upper() for c in comps_t if c.part_number}
        assert "1S1885" in pns_t
        assert "02Z15A" in pns_t
        assert "M4C-41" in pns_t
        assert any(c.type == "zener" and (c.part_number or "").upper() == "02Z15A" for c in comps_t)


def test_layered_pipeline_vertical_and_horizontal_labeling_on_yamaha_psu():
    """Verify full layered extraction + vertical/horizontal proximity labeling on Yamaha CR-620 PSU."""
    p_yam = _find_fixture("yamaha_val_06_power_supply_reg.png")
    if p_yam is None:
        pytest.skip("yamaha_val_06_power_supply_reg.png not available")

    res = extract_schematic_from_gif(p_yam.read_bytes(), filename=p_yam.name, options=CVOptions())
    meta_l = res["meta"]["layers"]
    assert meta_l["architecture"] == "5_stage_layered_v1"
    assert meta_l["text"]["counts_by_direction"].get("V", 0) >= 20
    assert meta_l["lines"]["dangling_tips_remaining"] == 0

    comps = res["schematic"].components
    by_ref = {(c.refdes or "").upper(): c for c in comps}
    assert "R810" in by_ref and by_ref["R810"].value == "3.9k"
    assert "R811" in by_ref and by_ref["R811"].value == "22k"
    assert "D804" in by_ref and (by_ref["D804"].part_number or "").upper() == "W03B"
    assert any(c.type == "zener" and (c.part_number or "").upper() == "HZ6C" for c in comps)
    assert any((c.part_number or "").upper() == "2SD669" for c in comps)

    # Every returned OCR token exposes direction, angle_deg, category & bbox
    assert res["ocr_tokens"]
    for tok in res["ocr_tokens"][:15]:
        assert tok["direction"] in ("H", "V", "V_DOWN")
        assert tok["category"] != ""
        assert len(tok["bbox"]) == 4
