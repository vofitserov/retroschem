"""Unit tests for Wave 3c generic color filter, external port rules, and IC pin geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.common import color
from backend.common.scale import ScaleContext, use_scale
from backend.vector_decomp.diode_verifier import (
    classify_diode_or_polcap,
    extract_clean_black_ink,
)
from backend.vector_decomp.external_ports import (
    _element_exclusion_boxes,
    _is_global_port_name,
    _normalize_port_label,
    _point_near_gnd_box,
    detect_external_edge_ports,
)
from backend.vector_decomp.ic_pin_extractor import (
    _estimate_nn_pin_pitch,
    _fit_dip_pin_sequence,
    _fit_opamp_triangle_geom,
    _match_opamp_pin_cands,
    _match_rect_ic_pin_cands,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement


# ---------------------------------------------------------------------------
# 1. Generic HSV/Chroma Non-Neutral Ink Filter & Diode Ink Delegation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bgr_tuple",
    [
        (35, 35, 220),    # red annotation
        (145, 140, 240),  # pink highlighter
        (220, 85, 30),    # blue ink
        (240, 200, 165),  # pale blue highlighter
        (45, 195, 50),    # green annotation
        (170, 245, 175),  # pale green highlighter
        (35, 155, 245),   # orange highlighter
        (205, 65, 200),   # purple/magenta annotation
        (80, 235, 245),   # yellow highlighter
    ],
)
def test_non_neutral_ink_detects_any_hue_and_rejects_neutral(bgr_tuple):
    px_colored = np.array([[bgr_tuple]], dtype=np.uint8)
    assert bool(color.non_neutral_ink_mask(px_colored, "loose")[0, 0]) is True
    assert bool(color.non_neutral_ink_mask(px_colored, "default")[0, 0]) is True

    neutral = np.array(
        [
            [0, 0, 0],        # pure black
            [35, 35, 35],     # dark neutral ink
            [80, 92, 102],    # warm dark sepia ink
            [135, 135, 135],  # mid gray
            [255, 255, 255],  # pure white
            [230, 248, 255],  # aged cream paper
        ],
        dtype=np.uint8,
    )
    for sens in ("strict", "default", "loose"):
        assert not np.any(color.non_neutral_ink_mask(neutral, sens)), sens


def test_chromatic_mask_backwards_compatible_presets_and_monotonic_sensitivity():
    rng = np.random.default_rng(42)
    bgr = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    s = color.non_neutral_ink_mask(bgr, "strict")
    d = color.non_neutral_ink_mask(bgr, "default")
    l = color.non_neutral_ink_mask(bgr, "loose")
    assert np.all(s <= d) and np.all(d <= l)
    assert int(s.sum()) < int(d.sum()) < int(l.sum())

    for preset in (
        "highlight_loose",
        "pale_highlighter",
        "ic_red_pink",
        "red_ink_text",
        "dot_chromatic",
        "red_ink_dc_voltage",
    ):
        out = color.chromatic_mask(bgr, preset)
        assert out.dtype == np.bool_ and out.shape == (48, 64)

    with pytest.raises(KeyError):
        color.chromatic_mask(bgr, "nonexistent_preset")
    with pytest.raises(KeyError):
        color.non_neutral_ink_mask(bgr, "invalid_level")


@pytest.mark.parametrize(
    "highlight_bgr",
    [
        (140, 145, 240),  # pink/red highlighter
        (240, 170, 120),  # blue highlighter
        (130, 235, 140),  # green highlighter
        (110, 180, 245),  # orange highlighter
    ],
)
def test_diode_verifier_strips_any_colored_highlighter_via_common_color(highlight_bgr):
    size = 160
    c = size // 2
    canvas = np.zeros((size, size), dtype=np.uint8)
    cv2.line(canvas, (16, c), (c - 18, c), 255, 2)
    cv2.line(canvas, (c + 18, c), (size - 16, c), 255, 2)
    tri = np.array([[c - 18, c - 18], [c - 18, c + 18], [c + 16, c]], np.int32)
    cv2.fillPoly(canvas, [tri], 255)
    cv2.line(canvas, (c + 17, c - 18), (c + 17, c + 18), 255, 3)

    bgr = np.full((size, size, 3), 255, dtype=np.uint8)
    cv2.line(bgr, (0, c), (size, c), highlight_bgr, 22)
    bgr[canvas > 0] = (15, 15, 15)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    binary = (gray < 215).astype(np.uint8) * 255

    # Diode verifier delegates cleanly to common.color.extract_clean_black_ink
    clean_dv = extract_clean_black_ink(binary, bgr)
    clean_cc = color.extract_clean_black_ink(binary, bgr, sensitivity="loose")
    assert np.array_equal(clean_dv, clean_cc)

    res = classify_diode_or_polcap(binary, (c - 26, c - 26, 52, 52), gray=gray, bgr=bgr)
    assert res.verdict == "diode"
    assert res.cathode_dir == "R"


# ---------------------------------------------------------------------------
# 2. Generic External Port Label Rules & Geometric Exclusions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "bad_tok",
    [
        # Component RefDes
        "R15", "C20", "Q4", "D1", "IC1", "L3", "T5", "VR1", "TR2", "SW1", "CF102", "U2", "Z101",
        # Semiconductor / IC part numbers across JIS, JEDEC, Pro-Electron, linear ICs
        "HA1137", "TA7061AP", "LA3311", "uPC1161", "RC4558", "STK463", "LM358", "NE5532",
        "2SC458", "2SA726", "2N2222", "BC547", "1S2473", "1N4148",
        # Component values & DC voltage bias callouts
        "10K", "100P", "18uH", "10/16", "4.7/35", "0.047", "0.01", "10.7MHz", "5.6V", "-19.2V",
        # Clipped decimal fragments
        "047", "010",
    ],
)
def test_external_ports_reject_components_via_ocr_classify(bad_tok):
    assert _normalize_port_label(bad_tok, allow_short_terminal_tag=False) == (None, None)
    assert _normalize_port_label(bad_tok, allow_short_terminal_tag=True) == (None, None)


def test_external_ports_generic_port_label_grammar():
    # Universal bare numbers, test points, terminal IDs, power rails
    assert _normalize_port_label("25") == ("25", "PIN_25")
    assert _normalize_port_label("T.P. 31") == ("31", "TP_31")
    assert _normalize_port_label("N901") == ("N901", "N901")
    assert _normalize_port_label("J301") == ("J301", "J301")
    assert _normalize_port_label("+B") == (None, "+B")
    assert _normalize_port_label("+BR") == (None, "+BR")
    assert _normalize_port_label("+BFM") == (None, "+BFM")
    assert _normalize_port_label("EARTH") == (None, "GND")
    assert _is_global_port_name("+BR") and _is_global_port_name("+BFM") and _is_global_port_name("GND")

    # Generic short signal & compound tags accepted beside confirmed terminal posts (no vendor lists!)
    assert _normalize_port_label("25 S.MET", allow_short_terminal_tag=True) == ("25", "25_SMET")
    assert _normalize_port_label("26 MUT", allow_short_terminal_tag=True) == ("26", "26_MUT")
    assert _normalize_port_label("MUT 27", allow_short_terminal_tag=True) == ("27", "MUT_27")
    assert _normalize_port_label("AM-EXT", allow_short_terminal_tag=True) == (None, "AM_EXT")
    assert _normalize_port_label("L CH", allow_short_terminal_tag=True) == (None, "L_CH")
    assert _normalize_port_label("SIG-A", allow_short_terminal_tag=True) == (None, "SIG_A")
    assert _normalize_port_label("B1", allow_short_terminal_tag=True) == (None, "B1")
    assert _normalize_port_label("AL", allow_short_terminal_tag=True) == (None, "AL")
    assert _normalize_port_label("AFC", allow_short_terminal_tag=True) == (None, "AFC")

    # Arbitrary non-core tokens remain rejected on un-posted boundary wires
    assert _normalize_port_label("PWA1", allow_short_terminal_tag=False) == (None, None)
    assert _normalize_port_label("XYZ", allow_short_terminal_tag=False) == (None, None)


def test_external_ports_geometric_gnd_crystal_and_scale_relative_exclusion():
    # Scale-relative GND box exclusion scales with GND bbox size
    small_gnd = [(100, 100, 20, 16)]
    big_gnd = [(100, 100, 80, 64)]
    assert _point_near_gnd_box(130.0, 110.0, small_gnd, margin_frac=0.65) is True
    assert _point_near_gnd_box(150.0, 110.0, small_gnd, margin_frac=0.65) is False
    assert _point_near_gnd_box(150.0, 110.0, big_gnd, margin_frac=0.65) is True

    # Detected crystal & ind boxes are directly excluded
    xtal = DetectedElement("x1", "crystal", (200, 200, 60, 60), 230.0, 230.0)
    ind_big = DetectedElement("l1", "ind", (400, 200, 80, 80), 440.0, 240.0)
    comp_boxes, mag_boxes, _, _ = _element_exclusion_boxes([xtal, ind_big], symbol_px=67.5)
    assert (200, 200, 60, 60) in comp_boxes and (200, 200, 60, 60) in mag_boxes
    assert (400, 200, 80, 80) in comp_boxes and (400, 200, 80, 80) in mag_boxes

    # Boundary wire with arbitrary OCR token sitting directly on a GND symbol is rejected geometrically
    binary = np.zeros((400, 400), dtype=np.uint8)
    cv2.line(binary, (0, 200), (140, 200), 255, 2)
    gray = 255 - binary
    gnd_el = DetectedElement("g1", "gnd", (30, 175, 30, 24), 45.0, 187.0)
    tok_on_gnd = AnnotatedTextToken("42", "42", 45.0, 187.0, (36, 179, 18, 16), 0.92, "other")
    ports = detect_external_edge_ports(
        gray, binary, elements=[gnd_el], ocr_tokens=[tok_on_gnd], enable_local_ocr=False
    )
    assert not any(p.pin_number == "42" for p in ports), f"Token on GND leaked as port: {ports}"

    # Larger hollow square pad scales cleanly when ScaleContext(symbol_px=135) (2x DPI)
    binary2 = np.zeros((500, 500), dtype=np.uint8)
    cv2.rectangle(binary2, (20, 225), (70, 275), 255, 3)  # 50x50 square pad on left edge (r_outer ~ 26.5)
    cv2.line(binary2, (70, 250), (260, 250), 255, 3)
    gray2 = 255 - binary2
    tok_id = AnnotatedTextToken("N901", "N901", 45.0, 195.0, (15, 180, 60, 24), 0.95, "other")
    with use_scale(ScaleContext(symbol_px=135.0)):
        ports_2x = detect_external_edge_ports(
            gray2, binary2, elements=[], ocr_tokens=[tok_id], enable_local_ocr=False
        )
    assert any(p.kind == "square_pad" and p.label_name == "N901" for p in ports_2x), ports_2x


# ---------------------------------------------------------------------------
# 3. Generic IC Pin Extractor Geometry (No Aspect / Model Hardcodes)
# ---------------------------------------------------------------------------

def test_fit_dip_pin_sequence_gated_by_populated_sides_not_aspect():
    # (a) Square IC (aspect=1.0) with pins ONLY on T and B (0 on L/R) -> DIP sequence runs!
    sq_frame = (100, 100, 160, 160)
    sq_leads = [
        {"side": "T", "x": 130.0, "y": 100.0, "pin": "8", "ocr_pin": 8, "source": "ocr"},
        {"side": "T", "x": 160.0, "y": 100.0, "pin": "", "ocr_pin": None, "source": None},
        {"side": "T", "x": 190.0, "y": 100.0, "pin": "6", "ocr_pin": 6, "source": "ocr"},
        {"side": "T", "x": 220.0, "y": 100.0, "pin": "5", "ocr_pin": 5, "source": "ocr"},
        {"side": "B", "x": 130.0, "y": 260.0, "pin": "1", "ocr_pin": 1, "source": "ocr"},
        {"side": "B", "x": 160.0, "y": 260.0, "pin": "", "ocr_pin": None, "source": None},
        {"side": "B", "x": 190.0, "y": 260.0, "pin": "3", "ocr_pin": 3, "source": "ocr"},
        {"side": "B", "x": 220.0, "y": 260.0, "pin": "4", "ocr_pin": 4, "source": "ocr"},
    ]
    _fit_dip_pin_sequence(sq_leads, sq_frame)
    assert [ld["pin"] for ld in sq_leads] == ["8", "7", "6", "5", "1", "2", "3", "4"]

    # (b) Wide rectangular 4-sided IC (aspect=2.5!) with orthogonal L/R leads -> DIP sequence MUST NOT overwrite!
    wide_frame = (100, 100, 250, 100)
    wide_4s = [
        {"side": "T", "x": 150.0, "y": 100.0, "pin": "6", "ocr_pin": 6, "source": "ocr"},
        {"side": "T", "x": 250.0, "y": 100.0, "pin": "5", "ocr_pin": 5, "source": "ocr"},
        {"side": "B", "x": 150.0, "y": 200.0, "pin": "2", "ocr_pin": 2, "source": "ocr"},
        {"side": "B", "x": 250.0, "y": 200.0, "pin": "3", "ocr_pin": 3, "source": "ocr"},
        {"side": "L", "x": 100.0, "y": 150.0, "pin": "1", "ocr_pin": 1, "source": "ocr"},
        {"side": "R", "x": 350.0, "y": 150.0, "pin": "7", "ocr_pin": 7, "source": "ocr"},
    ]
    _fit_dip_pin_sequence(wide_4s, wide_frame)
    assert [ld["pin"] for ld in wide_4s] == ["6", "5", "2", "3", "1", "7"]


def test_rect_ic_nearest_wall_assignment_independent_of_aspect():
    # Wide rectangular 4-sided IC (aspect=2.5): interior digit hugging L wall must NOT be stolen by T lead!
    frame = (100, 100, 250, 100)
    leads = [
        {"side": "T", "x": 122.0, "y": 100.0, "pin": "", "ocr_pin": None},
        {"side": "L", "x": 100.0, "y": 125.0, "pin": "", "ocr_pin": None},
    ]
    # Digit '1' at (110, 125): dist to L = 10, dist to T = 25 -> strictly belongs to L!
    # Digit '6' at (122, 112): dist to T = 12, dist to L = 22 -> strictly belongs to T!
    pin_cands = [(1, 110.0, 125.0), (6, 122.0, 112.0)]
    _match_rect_ic_pin_cands(leads, pin_cands, {"T": 50.0, "L": 50.0}, frame)
    assert leads[0]["pin"] == "6"
    assert leads[1]["pin"] == "1"


def test_opamp_smooth_wall_proximity_cost_handles_interior_and_exterior_digits():
    frame = (100, 100, 180, 160)
    # Single interior digit near lead (previously penalized by inside_digit_cnt >= 2 cliff!)
    leads_in = [
        {"side": "L", "x": 100.0, "y": 135.0, "pin": "", "ocr_pin": None},
        {"side": "L", "x": 100.0, "y": 225.0, "pin": "", "ocr_pin": None},
        {"side": "R", "x": 280.0, "y": 180.0, "pin": "", "ocr_pin": None},
    ]
    # Pin 2 sits just inside L wall (x=114); pin 3 sits outside L wall (x=82); pin 6 outside R (x=298)
    _match_opamp_pin_cands(leads_in, [(2, 114.0, 135.0), (3, 82.0, 225.0), (6, 298.0, 180.0)], frame)
    assert [ld["pin"] for ld in leads_in] == ["2", "3", "6"]

    # Exterior digit beats equidistant deeper interior distractor smoothly
    leads_ext = [{"side": "B", "x": 180.0, "y": 220.0, "pin": "", "ocr_pin": None}]
    _match_opamp_pin_cands(
        leads_ext,
        [(5, 180.0, 245.0), (9, 180.0, 195.0)],  # both 25px away; '5' outside B, '9' 25px inside
        frame,
    )
    assert leads_ext[0]["pin"] == "5"


@pytest.mark.parametrize(
    "verts,expected_dir",
    [
        ([[100, 80], [100, 260], [230, 170]], "R"),
        ([[230, 80], [230, 260], [100, 170]], "L"),
        ([[80, 100], [260, 100], [170, 230]], "D"),
        ([[80, 230], [260, 230], [170, 100]], "U"),
    ],
)
def test_opamp_triangle_geom_symmetric_across_all_4_orientations(verts, expected_dir):
    binary = np.zeros((340, 340), dtype=np.uint8)
    pts = np.array(verts, dtype=np.int32)
    cv2.polylines(binary, [pts], isClosed=True, color=255, thickness=3)
    # Clip the apex slightly so the fallback wall-coverage scorer is exercised
    ax, ay = verts[2]
    binary[ay - 6 : ay + 7, ax - 6 : ax + 7] = 0
    x0, y0 = min(p[0] for p in verts) - 4, min(p[1] for p in verts) - 4
    x1, y1 = max(p[0] for p in verts) + 4, max(p[1] for p in verts) + 4
    _, _, _, apex_dir, _, _, _ = _fit_opamp_triangle_geom(binary, (x0, y0, x1 - x0, y1 - y0))
    assert apex_dir == expected_dir


def test_nn_pin_pitch_estimator_scale_invariant():
    pins_1x = [{"x": 100.0 + i * 60.0, "y": 100.0} for i in range(6)]
    pins_2x = [{"x": 200.0 + i * 120.0, "y": 200.0} for i in range(6)]
    p1 = _estimate_nn_pin_pitch(pins_1x)
    p2 = _estimate_nn_pin_pitch(pins_2x)
    assert p1 == pytest.approx(60.0)
    assert p2 == pytest.approx(120.0)
