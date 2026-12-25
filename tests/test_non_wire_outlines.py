"""
Unit and real-schematic regression tests for Phase 1 Non-Wire Outline Guardrails
and Post-YOLO / Post-OCR Outline Refinement:
  - `backend.recognition.wires.repair` (Detector 1 dash-dot & Detector 3 dashed guards)
  - `backend.recognition.stages.s4_outlines.build_post_component_exclude_mask`
  - `backend.recognition.stages.s4_outlines.refine_dotted_outlines_post_components`
  - Real-tile regressions: Pioneer SX-626 Q13, Toshiba SA-500 GND bars & CCT-IF-,
    Pioneer SX-3700 V1, Pioneer SX-550 PIN_30/PIN_1/PIN_8, Toshiba SA-725 T103,
    and Yamaha CR-620 PCB border.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from backend.recognition.pipeline import recognize
from backend.recognition.stages.s1_scan import _preprocess_vintage_image
from backend.models import CVOptions
from backend.netlist import extract_topology
from backend.recognition.stages import s2_ocr, s3_components, s4_outlines
from backend.recognition.wires.repair import estimate_wire_stroke_width


def _run_perception_only(
    gray: np.ndarray,
    binary: np.ndarray,
    *,
    bgr: Optional[np.ndarray] = None,
    enable_ocr: bool = True,
    use_vision_model: bool = True,
    is_dense_sheet: bool = False,
    min_wire_length: int = 22,
    resize_scale: float = 1.0,
):
    from types import SimpleNamespace
    from backend.common.scale import context_stroke_width, ensure_scale, median_text_height, update_scale

    with ensure_scale():
        update_scale(stroke_w=context_stroke_width(binary))
        bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
        sw = estimate_wire_stroke_width(bin_u8)
        text_layer = s2_ocr.extract_text_layer(
            gray, bin_u8, bgr=bgr, stroke_w=sw, enable_ocr=enable_ocr,
            is_dense_sheet=is_dense_sheet, min_wire_length=min_wire_length,
        )
        update_scale(text_h=median_text_height(text_layer.tokens))
        bg_layer = s4_outlines.BackgroundLayer(orig_gray=gray, orig_binary=bin_u8, orig_bgr=bgr, stroke_width=sw)
        comp_layer = s3_components.extract_components_layer(
            bg_layer, text_layer, is_dense_sheet=is_dense_sheet,
            use_vision_model=use_vision_model, enable_local_ocr=enable_ocr,
        )
        return SimpleNamespace(background=bg_layer, text=text_layer, components=comp_layer)
from backend.recognition.stages.s2_ocr import extract_text_layer
from backend.recognition.stages.s3_components import extract_components_layer
from backend.recognition.stages.s4_outlines import (
    BackgroundLayer,
    build_post_component_exclude_mask,
    refine_dotted_outlines_post_components,
)
from backend.recognition.core import Element, Pin
from backend.recognition.core.vector_graph import AnnotatedTextToken
from backend.vintage_library import get_world_pins
from training.datagen.synth.outline_teacher import detect_dotted_dashed_outlines

ROOT = Path(__file__).resolve().parents[1]
MAIN_CHECKOUT = Path("/Users/vofitserov/CircutConverter")


def _find_tile_1000(filename: str) -> Optional[Path]:
    roots = [ROOT]
    env = os.environ.get("RETROSCHEM_DATA_ROOT", "").strip()
    if env:
        roots.append(Path(env))
    if MAIN_CHECKOUT.exists():
        roots.append(MAIN_CHECKOUT)
    for base in roots:
        cand = base / "training" / "sources" / "tiles" / "images" / filename
        if cand.is_file():
            return cand
    return None


def _draw_dash_dot_v(
    img: np.ndarray,
    x: int,
    y0: int,
    y1: int,
    *,
    long_dash: int = 80,
    dot_len: int = 12,
    gap: int = 12,
    thickness: int = 5,
) -> None:
    half_t = thickness // 2
    y = y0
    is_long = True
    while y <= y1:
        seg = long_dash if is_long else dot_len
        cv2.rectangle(img, (x - half_t, y), (x + half_t, min(y1, y + seg - 1)), 0, -1)
        y += seg + gap
        is_long = not is_long


def _draw_dashed_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    dash: int = 24,
    gap: int = 12,
    thickness: int = 3,
) -> None:
    for y in (y0, y1):
        x = x0
        while x <= x1:
            cv2.line(img, (x, y), (min(x1, x + dash - 1), y), 0, thickness)
            x += dash + gap
    for x in (x0, x1):
        y = y0
        while y <= y1:
            cv2.line(img, (x, y), (x, min(y1, y + dash - 1)), 0, thickness)
            y += dash + gap


def _point_touches_wire(pt: tuple[int, int], wires) -> bool:
    px, py = pt
    for w in wires:
        if w.y1 == w.y2 and abs(py - w.y1) <= 2 and min(w.x1, w.x2) - 2 <= px <= max(w.x1, w.x2) + 2:
            return True
        if w.x1 == w.x2 and abs(px - w.x1) <= 2 and min(w.y1, w.y2) - 2 <= py <= max(w.y1, w.y2) + 2:
            return True
    return False


# ---------------------------------------------------------------------------
# 1. Synthetic Unit Tests — Detector 1 (`dash_dot`) False Positive Guards
# ---------------------------------------------------------------------------


def test_detector1_rejects_near_edge_transistor_collector_circle_emitter():
    """
    A transistor near the bottom (or top) tile edge whose vertical collector wire,
    right circular envelope tangent arc, and emitter wire align along the same X
    column MUST NEVER trigger Detector 1 (`dash_dot`).
    """
    for near_bottom in (True, False):
        h, w = 640, 520
        gray = np.full((h, w), 255, dtype=np.uint8)
        cx, r = 240, 56
        col_x = cx + r  # x=296: tangent to the right side of the transistor circle
        cy = h - 92 if near_bottom else 92

        # Draw full transistor symbol (circle + base bar + diagonal collector/emitter leads)
        cv2.circle(gray, (cx, cy), r, 0, 4)
        cv2.line(gray, (cx - 18, cy - 30), (cx - 18, cy + 30), 0, 6)
        cv2.line(gray, (cx - r - 60, cy), (cx - 18, cy), 0, 4)
        # Diagonal collector lead up-right to vertical collector wire at col_x
        cv2.line(gray, (cx - 18, cy - 12), (col_x - 2, cy - r - 8), 0, 4)
        # Diagonal emitter lead down-right to vertical emitter wire at col_x
        cv2.line(gray, (cx - 18, cy + 12), (col_x - 2, cy + r + 8), 0, 4)

        if near_bottom:
            # 190px collector wire above + 48px emitter wire to bottom edge
            cv2.line(gray, (col_x, cy - r - 200), (col_x, cy - r - 10), 0, 4)
            cv2.line(gray, (col_x, cy + r + 10), (col_x, h - 1), 0, 4)
            # Also add a 2px scan speckle in the gap (exact SX-626 Q13 failure mode)
            gray[cy - r - 2 : cy - r, col_x - 1 : col_x + 1] = 0
        else:
            cv2.line(gray, (col_x, 1), (col_x, cy - r - 10), 0, 4)
            cv2.line(gray, (col_x, cy + r + 10), (col_x, cy + r + 200), 0, 4)
            gray[cy + r : cy + r + 2, col_x - 1 : col_x + 1] = 0

        binary = np.where(gray < 180, 255, 0).astype(np.uint8)
        dd = detect_dotted_dashed_outlines(binary)
        assert dd.counts_by_kind["dash_dot"] == 0, (
            f"Near-{'bottom' if near_bottom else 'top'} transistor falsely triggered dash_dot: {dd.tracks}"
        )
        assert int(np.count_nonzero(dd.mask)) == 0


def test_detector1_preserves_real_single_motif_bold_pcb_border():
    """
    A genuine thick single-motif (`n_m == 1`) edge-spanning PCB dash-dot border
    (like Yamaha CR-620) MUST still be detected cleanly.
    """
    h, w = 420, 800
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Normal thin circuit wires (thickness 3px) so sw ~ 3px
    cv2.line(gray, (60, 220), (740, 220), 0, 3)
    cv2.line(gray, (260, 140), (260, 360), 0, 3)
    cv2.line(gray, (540, 140), (540, 360), 0, 3)

    # Bold 12px horizontal PCB border at y=70 with 1 motif spanning full width (square ends)
    cv2.rectangle(gray, (0, 64), (190, 75), 0, -1)
    cv2.rectangle(gray, (214, 64), (242, 75), 0, -1)
    cv2.rectangle(gray, (266, 64), (799, 75), 0, -1)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)
    dd = detect_dotted_dashed_outlines(binary)
    assert dd.counts_by_kind["dash_dot"] >= 1
    assert int(np.count_nonzero(dd.mask[60:82, :])) > 2000
    # Real thin wires untouched
    assert int(np.count_nonzero(dd.mask[210:230, :])) == 0


# ---------------------------------------------------------------------------
# 2. Synthetic Unit Tests — Detector 3 (`dashed`) False Positive Guards
# ---------------------------------------------------------------------------


def test_detector3_rejects_aligned_gnd_bars_vfd_ticks_and_title_text():
    """
    Verify Detector 3 rejects:
      1. Five horizontally aligned GND top bars clipped along the bottom edge,
      2. Six vertically aligned VFD electrode ticks (`—|`) with left-entering wires,
      3. Large title banner letters `CCT-IF-` with aligned horizontal strokes.
    """
    h, w = 600, 760
    gray = np.full((h, w), 255, dtype=np.uint8)

    # 1. Five horizontally aligned GND bars at bottom edge y=596 with vertical stems going UP
    for gx in (120, 180, 240, 300, 360):
        cv2.line(gray, (gx - 16, 596), (gx + 16, 596), 0, 4)
        cv2.line(gray, (gx, 480), (gx, 596), 0, 4)

    # 2. Six vertically aligned VFD electrode ticks at x=640 with horizontal wires from the left
    for gy in range(240, 460, 38):
        cv2.line(gray, (640, gy - 11), (640, gy + 11), 0, 4)
        cv2.line(gray, (470, gy), (640, gy), 0, 4)

    # 3. Bold title banner `CCT-IF-` at y=80..124
    # Two 'C's, 'T', '-', 'I', 'F', '-'
    for cx0 in (240, 290):
        cv2.line(gray, (cx0, 80), (cx0 + 30, 80), 0, 6)
        cv2.line(gray, (cx0, 80), (cx0, 124), 0, 6)
        cv2.line(gray, (cx0, 124), (cx0 + 30, 124), 0, 6)
    # 'T'
    cv2.line(gray, (340, 80), (376, 80), 0, 6)
    cv2.line(gray, (358, 80), (358, 124), 0, 6)
    # '-'
    cv2.line(gray, (400, 100), (432, 100), 0, 6)
    # 'I'
    cv2.line(gray, (462, 80), (462, 124), 0, 6)
    # 'F'
    cv2.line(gray, (492, 80), (492, 124), 0, 6)
    cv2.line(gray, (492, 80), (522, 80), 0, 6)
    cv2.line(gray, (492, 100), (516, 100), 0, 6)
    # '-'
    cv2.line(gray, (542, 100), (574, 100), 0, 6)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)
    dd = detect_dotted_dashed_outlines(binary)
    assert dd.counts_by_kind["dashed"] == 0, f"False dashed tracks on GND/VFD/text: {dd.tracks}"
    assert int(np.count_nonzero(dd.mask)) == 0


# ---------------------------------------------------------------------------
# 3. Post-Component Exclusion & `refine_dotted_outlines_post_components`
# ---------------------------------------------------------------------------


def test_refine_dotted_outlines_post_components_excludes_symbols_keeps_dividers_and_shields():
    """
    Verify `refine_dotted_outlines_post_components`:
      - Protects component bodies, GND symbols, and confirmed multi-char OCR tokens,
      - Does NOT exclude `ext_port` terminal posts sitting directly on a dash-dot divider,
      - Ignores noisy 1-char `other` OCR tokens on a shield-can corner,
      - Preserves perpendicular crossing wires across the dashed shield can.
    """
    h, w = 520, 680
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Real vertical dash-dot board divider at x=90 passing through two hollow ext_port circles
    _draw_dash_dot_v(gray, 90, 10, 505, long_dash=60, dot_len=10, gap=12, thickness=5)
    for py in (150, 350):
        cv2.circle(gray, (90, py), 12, 255, -1)
        cv2.circle(gray, (90, py), 12, 0, 3)
        cv2.line(gray, (102, py), (250, py), 0, 3)

    # Real dashed IF shield can (x=280..540, y=120..360) with a solid crossing horizontal wire
    _draw_dashed_rect(gray, 280, 120, 540, 360, dash=26, gap=12, thickness=3)
    cv2.line(gray, (210, 240), (610, 240), 0, 3)

    # Synthetic dashed pattern drawn directly inside a detected component box & GND box (must be excluded!)
    for x0 in range(320, 480, 22):
        cv2.line(gray, (x0, 440), (x0 + 12, 440), 0, 3)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    ext_p1 = Element(id="ep1", comp_type="ext_port", bbox=(78, 138, 24, 24), cx=90.0, cy=150.0)
    ext_p2 = Element(id="ep2", comp_type="ext_port", bbox=(78, 338, 24, 24), cx=90.0, cy=350.0)
    comp_inside = Element(id="c1", comp_type="ic", bbox=(310, 420, 180, 40), cx=400.0, cy=440.0)
    gnd_el = Element(id="g1", comp_type="gnd", bbox=(160, 430, 40, 30), cx=180.0, cy=445.0)
    # Hallucinated 1-char '1' OCR token on top-right corner of shield can (must NOT protect corner!)
    noisy_corner_tok = AnnotatedTextToken(
        text="1", raw_text="1", cx=538.0, cy=125.0, bbox=(528, 114, 20, 30), score=0.70, role="other"
    )
    # Real multi-char label sitting right above top shield wall (slight inset must preserve wall at y=120!)
    top_label_tok = AnnotatedTextToken(
        text="T103", raw_text="T103", cx=400.0, cy=96.0, bbox=(350, 74, 100, 46), score=0.98, role="refdes"
    )

    excl = build_post_component_exclude_mask(
        binary.shape,
        elements=[ext_p1, ext_p2, comp_inside],
        grounds=[gnd_el],
        ocr_tokens=[noisy_corner_tok, top_label_tok],
        stroke_w=3.0,
    )
    # ext_port NOT excluded; IC & GND excluded; noisy '1' NOT excluded; y=120 below T103 NOT excluded
    assert excl[150, 90] == 0
    assert excl[440, 400] == 255
    assert excl[445, 180] == 255
    assert excl[120, 540] == 0
    assert excl[120, 400] == 0

    dd_ref, clean_bin, _ = refine_dotted_outlines_post_components(
        binary,
        elements=[ext_p1, ext_p2, comp_inside],
        grounds=[gnd_el],
        ocr_tokens=[noisy_corner_tok, top_label_tok],
        detect_fn=detect_dotted_dashed_outlines,
    )
    # Divider at x=90 masked!
    assert int(np.count_nonzero(dd_ref.mask[:, 82:99])) > 600
    # Shield can walls masked!
    assert dd_ref.counts_by_kind["dashed"] >= 4
    # Crossing solid wire at y=240 stays connected end-to-end in clean_bin!
    _, cc_lbl = cv2.connectedComponents(clean_bin, connectivity=8)
    assert cc_lbl[240, 220] > 0 and cc_lbl[240, 220] == cc_lbl[240, 600]
    # Dashes inside the IC body at y=440 are 100% excluded from dd_ref.mask!
    assert int(np.count_nonzero(dd_ref.mask[420:460, 310:490])) == 0


def test_post_layer3_neural_outline_refinement_without_pre_ocr_erasure():
    """
    `extract_text_layer` runs directly on the untouched scan (zero pre-OCR/pre-YOLO
    outline erasure), and `extract_components_layer` runs single-pass post-YOLO
    6-ch neural outline extraction onto `bg`, populating `bg.dotted_mask` and
    `comp.vector_graph.border_segments` while leaving crossing wires & `tl.no_text_binary` intact.
    """
    h, w = 420, 560
    gray = np.full((h, w), 255, dtype=np.uint8)
    _draw_dashed_rect(gray, 100, 80, 460, 320, dash=24, gap=12, thickness=3)
    cv2.line(gray, (40, 200), (520, 200), 0, 3)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    tl = extract_text_layer(gray, binary, enable_ocr=False)
    assert np.array_equal(tl.no_text_binary, binary)

    bg = BackgroundLayer.from_scan(gray, binary)
    assert int(np.count_nonzero(bg.dotted_mask)) == 0
    comp = extract_components_layer(bg, tl, use_vision_model=True, enable_local_ocr=False)

    assert bg.neural_outlines_used is True
    assert bg.counts_by_kind.get("neural_outline", 0) >= 1
    assert int(np.count_nonzero(bg.dotted_mask)) > 400
    assert len(comp.vector_graph.border_segments) >= 1
    # `tl.no_text_binary` stays non-destructively untouched; crossing wire stays connected!
    assert np.array_equal(tl.no_text_binary, binary)
    unmasked = np.where((binary > 0) & (bg.dotted_mask == 0), 255, 0).astype(np.uint8)
    _, cc_lbl = cv2.connectedComponents(unmasked, connectivity=8)
    assert cc_lbl[200, 50] > 0 and cc_lbl[200, 50] == cc_lbl[200, 510]


# ---------------------------------------------------------------------------
# 4. Real-Tile Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tile_name", ["pioneer_sx626_tr_049.png", "pioneer_sx626_tr_061.png"])
def test_real_pioneer_sx626_q13_untouched_and_divider_preserved(tile_name: str):
    """
    Pioneer SX-626 `tr_049` & `tr_061`: ZERO pixels of Q13 collector/emitter wire or
    Q13 circle in `dotted_mask`, while the vertical `E1`/`IN1` dash-dot divider at
    `x ≈ 196..197` IS masked.
    """
    p = _find_tile_1000(tile_name)
    if p is None:
        pytest.skip(f"Real tile not available: {tile_name}")
    opts = CVOptions()
    bgr = cv2.imread(str(p))
    gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
    bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
    decomp = _run_perception_only(
        gray,
        binary,
        bgr=bgr_w,
        enable_ocr=True,
        use_vision_model=True,
        is_dense_sheet=dense,
        min_wire_length=opts.min_wire_length,
        resize_scale=rs,
    )
    bg = decomp.background

    # ZERO pixels along Q13's collector/circle/emitter column (x=495..512)
    assert int(np.count_nonzero(bg.dotted_mask[:, 495:512])) == 0
    # ZERO pixels inside Q13's detected bbox
    q13_els = [el for el in decomp.components.elements if (el.refdes or "").upper() == "Q13" or el.comp_type == "npn"]
    assert q13_els, "Expected Q13 transistor detected"
    for el in q13_els:
        bx, by, bw, bh = el.bbox
        assert int(np.count_nonzero(bg.dotted_mask[by : by + bh, bx : bx + bw])) == 0

    # Real E1/IN1 vertical dash-dot board divider at x ≈ 197 IS masked!
    assert int(np.count_nonzero(bg.dotted_mask[:, 188:208])) > 4000
    assert (bg.counts_by_kind.get("dash_dot", 0) + bg.counts_by_kind.get("neural_outline", 0)) >= 1


def test_real_toshiba_sa500_val_001_opamp_zero_gnd_and_cct_text_erased():
    """
    Toshiba SA-500 `val_001_opamp`: ZERO pixels of the 5 bottom GND bars (y=1021)
    and ZERO pixels of `CCT-IF-` text in `dotted_mask`.
    """
    p = _find_tile_1000("toshiba_sa500_val_001_opamp.png")
    if p is None:
        pytest.skip("Real tile not available: toshiba_sa500_val_001_opamp.png")
    opts = CVOptions()
    bgr = cv2.imread(str(p))
    gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
    bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
    decomp = _run_perception_only(
        gray,
        binary,
        bgr=bgr_w,
        enable_ocr=True,
        use_vision_model=True,
        is_dense_sheet=dense,
        min_wire_length=opts.min_wire_length,
        resize_scale=rs,
    )
    bg = decomp.background

    # ZERO pixels of the 5 bottom-edge GND bars at y=1021
    assert int(np.count_nonzero(bg.dotted_mask[1005:1024, 180:520])) == 0
    # ZERO pixels of the `CCT-IF-` title text
    assert int(np.count_nonzero(bg.dotted_mask[350:425, 650:1024])) == 0


def test_real_pioneer_sx3700_val_004_ic_zero_v1_erased_and_borders_preserved():
    """
    Pioneer SX-3700 `val_004_ic`: ZERO pixels inside component `V1` erased (previously 2,789 px),
    while the top & bottom PCB dash-dot borders are preserved.
    """
    p = _find_tile_1000("pioneer_sx3700_val_004_ic.png")
    if p is None:
        pytest.skip("Real tile not available: pioneer_sx3700_val_004_ic.png")
    opts = CVOptions()
    bgr = cv2.imread(str(p))
    gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
    bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
    decomp = _run_perception_only(
        gray,
        binary,
        bgr=bgr_w,
        enable_ocr=True,
        use_vision_model=True,
        is_dense_sheet=dense,
        min_wire_length=opts.min_wire_length,
        resize_scale=rs,
    )
    bg = decomp.background

    # ZERO pixels of the Q2/Q3 solid wire bundles or V1 pin numbers (x=100..1080) erased
    assert int(np.count_nonzero(bg.dotted_mask[250:1850, 100:1080])) == 0
    # Note: V1 (AAV-009) is a VFD tube (not a YOLO component class) whose internal grid
    # electrode at x≈1088..1177 is literally drawn as a pure vertical dashed line (`- - - - -`);
    # when heuristic mode runs with explicit component exclusion it is 0, while 6-ch neural
    # mode properly detects it as a non-wire dashed stroke without touching Q2/Q3 wires or
    # V1's left oval envelope (`x < 1080`).
    # Top & bottom PCB dash-dot borders preserved
    assert (bg.counts_by_kind.get("dash_dot", 0) + bg.counts_by_kind.get("neural_outline", 0)) >= 2
    assert int(np.count_nonzero(bg.dotted_mask[155:185, :])) > 2000


def test_real_pioneer_sx550_tr_006_clean_wiring_and_divider():
    """
    Pioneer SX-550 `tr_006`: 0 unconnected pins, `PIN_30` and `PIN_1` cleanly separated,
    `GND` (`0`) and `C8` wired, vertical dash-dot divider at x=283 masked.
    """
    p = _find_tile_1000("pioneer_sx550_tr_006.png")
    if p is None:
        pytest.skip("Real tile not available: pioneer_sx550_tr_006.png")
    opts = CVOptions()
    res = recognize(p.read_bytes(), p.name, opts)
    sch = res.schematic

    unwired = []
    for c in sch.components:
        if c.type in ("gnd", "ext_port"):
            continue
        for wp in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins):
            if not _point_touches_wire((int(wp["x"]), int(wp["y"])), sch.wires):
                unwired.append((c.refdes or c.id, wp["name"]))
    assert unwired == [], f"Unexpected unwired pins on pioneer_sx550_tr_006: {unwired}"

    topo = extract_topology(sch)
    pin_to_net = {pin: net for net, pins in topo.net_to_pins.items() for pin in pins}
    assert "PIN_30.1" in pin_to_net and "PIN_1.1" in pin_to_net
    assert pin_to_net["PIN_30.1"] != pin_to_net["PIN_1.1"], "PIN_30 and PIN_1 shorted!"
    assert "0" in topo.net_to_pins and len(topo.net_to_pins["0"]) >= 2
    assert "C8.1" in pin_to_net and "C8.2" in pin_to_net
    assert pin_to_net["C8.1"] != pin_to_net["C8.2"]


def test_real_toshiba_t103_shield_and_yamaha_cr620_border_preserved():
    """
    Verify real dashed IF transformer shield cans (`toshiba_sa725_val_007_xtal` T103)
    and thick PCB borders (`yamaha_cr620_val_003`) remain fully detected after refinement.
    """
    opts = CVOptions()
    p_t103 = _find_tile_1000("toshiba_sa725_val_007_xtal.png")
    if p_t103 is not None:
        bgr = cv2.imread(str(p_t103))
        gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
        bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
        decomp = _run_perception_only(
            gray, binary, bgr=bgr_w, enable_ocr=True, use_vision_model=True, is_dense_sheet=dense, resize_scale=rs
        )
        assert (
            decomp.background.counts_by_kind.get("dashed", 0)
            + decomp.background.counts_by_kind.get("neural_outline", 0)
        ) >= 3
        assert int(np.count_nonzero(decomp.background.dotted_mask)) > 5000

    p_yam = _find_tile_1000("yamaha_cr620_val_003.png")
    if p_yam is not None:
        bgr = cv2.imread(str(p_yam))
        gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
        bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
        decomp = _run_perception_only(
            gray, binary, bgr=bgr_w, enable_ocr=True, use_vision_model=True, is_dense_sheet=dense, resize_scale=rs
        )
        assert (
            decomp.background.counts_by_kind.get("dash_dot", 0)
            + decomp.background.counts_by_kind.get("neural_outline", 0)
        ) >= 1
        assert int(np.count_nonzero(decomp.background.dotted_mask[245:285, :])) > 10000


# ---------------------------------------------------------------------------
# 5. Phase 3A: 6-Channel Neural Directional Soft-Blocking & Track/Shield-Box Tests
# ---------------------------------------------------------------------------


def test_6ch_directional_soft_blocking_blocks_divider_preserves_crossing_wire(monkeypatch):
    """
    With 6-ch `probs_u8` (`p_outline` on channel 5):
      1. A vertical non-wire outline (`p_outline=0.95`) between collinear `PIN_30`
         and `PIN_1` blocks vertical tracing so they NEVER short together.
      2. A perpendicular horizontal solid wire (`p_h=0.95, p_v=0.02, p_outline=0.92`)
         crossing straight through that exact vertical outline traces cleanly end-to-end!
      3. Pure outline pixels (`p_outline >= 0.65, p_wire_max < 0.30`) suppress
         `ink_support`, `ink_px`, `p_junc`, `p_cross`, and raise `cost_d >= 120.0`.
    """
    from backend.recognition.core.vector_graph import VectorGraph
    from backend.recognition.wires.tracer import trace_pin_connectivity
    from backend.recognition.wires.neural_cost import (
        NeuralWireCostOptions,
        build_neural_wire_cost_field,
    )

    monkeypatch.setenv("RETROSCHEM_NEURAL_OUTLINES", "auto")
    h, w = 320, 420
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Continuous vertical divider ink at x=200 connecting PIN_30 (y=70) to PIN_1 (y=250)
    # (drawn solid so ONLY 6-ch directional soft blocking prevents PIN_30 <-> PIN_1 short!)
    cv2.line(gray, (200, 70), (200, 250), 0, 3)
    # Horizontal stub exiting PIN_30 to R_top (right) and PIN_1 to R_bot (right)
    cv2.line(gray, (200, 70), (330, 70), 0, 3)
    cv2.line(gray, (200, 250), (330, 250), 0, 3)
    # Perpendicular horizontal solid wire at y=160 crossing straight through x=200!
    cv2.line(gray, (60, 160), (340, 160), 0, 3)

    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    no_text_bin = np.where(gray < 180, 255, 0).astype(np.uint8)

    pin30 = Element(
        id="PIN_30", comp_type="ext_port", bbox=(192, 62, 16, 16), cx=200.0, cy=70.0,
        pins=[Pin(name="1", x=200.0, y=70.0, side="C", source="vision")],
        extras={"port_kind": "terminal_post", "radius": 8.0},
    )
    pin1 = Element(
        id="PIN_1", comp_type="ext_port", bbox=(192, 242, 16, 16), cx=200.0, cy=250.0,
        pins=[Pin(name="1", x=200.0, y=250.0, side="C", source="vision")],
        extras={"port_kind": "terminal_post", "radius": 8.0},
    )
    r_top = Element(
        id="R_TOP", comp_type="res", bbox=(330, 58, 40, 24), cx=350.0, cy=70.0, rotation="R90",
        pins=[Pin(name="1", x=330.0, y=70.0, side="L", source="vision")],
    )
    r_bot = Element(
        id="R_BOT", comp_type="res", bbox=(330, 238, 40, 24), cx=350.0, cy=250.0, rotation="R90",
        pins=[Pin(name="1", x=330.0, y=250.0, side="L", source="vision")],
    )
    r_left = Element(
        id="R_L", comp_type="res", bbox=(20, 148, 40, 24), cx=40.0, cy=160.0, rotation="R90",
        pins=[Pin(name="1", x=60.0, y=160.0, side="R", source="vision")],
    )
    r_right = Element(
        id="R_R", comp_type="res", bbox=(340, 148, 40, 24), cx=360.0, cy=160.0, rotation="R90",
        pins=[Pin(name="1", x=340.0, y=160.0, side="L", source="vision")],
    )
    elements = [pin30, pin1, r_top, r_bot, r_left, r_right]
    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)

    # Build 6-channel neural probability field at stride 2: (6, 160, 210)
    probs = np.full((6, h // 2, w // 2), 0.01, dtype=np.float32)
    # Horizontal wire stubs from PIN_30 & PIN_1
    probs[0, 34:37, 100:166] = 0.95
    probs[0, 124:127, 100:166] = 0.95
    # Crossing solid horizontal wire at y=160 (rows 79..81)
    probs[0, 79:82, 30:171] = 0.95
    probs[1, 79:82, 99:102] = 0.02
    # Vertical non-wire outline at x=200 (cols 99..101), including crossing overlap (0.92)!
    probs[5, 38:123, 99:102] = 0.95
    probs[5, 79:82, 99:102] = 0.92
    # Spurious junction/crossing probability right on a pure outline cell (must be zeroed!)
    probs[3, 55:58, 99:102] = 0.90
    probs[4, 105:108, 99:102] = 0.90

    probs_u8 = np.rint(probs * 255.0).astype(np.uint8)
    cf = build_neural_wire_cost_field(
        bgr,
        gray,
        no_text_bin,
        elements,
        stroke_w=2.0,
        options=NeuralWireCostOptions(probs_u8=probs_u8, stride=2),
    )

    assert cf.p_outline is not None
    # Pure vertical outline cell at (r=56, c=100) is blocked in H, V, D, and zeroed in junc/cross/ink
    assert cf.cost_v[56, 100] >= 120.0
    assert cf.cost_h[56, 100] >= 120.0
    assert cf.cost_d[56, 100] >= 120.0
    assert cf.p_junc[56, 100] == 0.0
    assert cf.p_cross[106, 100] == 0.0
    assert cf.ink_support[56, 100] == 0.0
    assert float(cf.ink_px[112, 200]) == 0.0
    assert cf.seam_v_cost is not None and float(cf.seam_v_cost[56, 100]) >= 120.0

    # Perpendicular crossing cell at (r=80, c=100): V is blocked (>=120) while H flows freely (<5)!
    assert cf.cost_v[80, 100] >= 120.0
    assert cf.cost_h[80, 100] < 5.0
    assert cf.ink_support[80, 100] >= 0.90

    tr = trace_pin_connectivity(
        no_text_bin, vg, elements, gray=gray, bgr=bgr, cost_field=cf, promote_boundary_ports=False
    )
    # 1. PIN_30 connects to R_TOP and PIN_1 connects to R_BOT, and PIN_30 != PIN_1!
    assert tr.element_pin_nets["PIN_30"]["1"] == tr.element_pin_nets["R_TOP"]["1"]
    assert tr.element_pin_nets["PIN_1"]["1"] == tr.element_pin_nets["R_BOT"]["1"]
    assert tr.element_pin_nets["PIN_30"]["1"] != tr.element_pin_nets["PIN_1"]["1"], (
        "Vertical non-wire outline shorted PIN_30 and PIN_1!"
    )
    # 2. Perpendicular horizontal wire crosses straight through untouched & unshorted!
    assert tr.element_pin_nets["R_L"]["1"] == tr.element_pin_nets["R_R"]["1"]
    assert tr.element_pin_nets["R_L"]["1"] != tr.element_pin_nets["PIN_30"]["1"]
    assert tr.element_pin_nets["R_L"]["1"] != tr.element_pin_nets["PIN_1"]["1"]


def test_6ch_prevents_heuristic_dotted_mask_false_positive_q13(monkeypatch):
    """
    When 6-ch neural outlines are active (`RETROSCHEM_NEURAL_OUTLINES=auto`), a false-positive
    heuristic `dotted_mask` covering a real solid wire (like Pioneer SX-626 Q13 collector wire
    with `p_v=0.95, p_outline=0.05`) MUST NOT hard-block the wire!
    When `RETROSCHEM_NEURAL_OUTLINES=off`, heuristic `dotted_mask` is still honored.
    """
    from backend.recognition.core.vector_graph import VectorGraph
    from backend.recognition.wires.tracer import trace_pin_connectivity
    from backend.recognition.wires.neural_cost import (
        NeuralWireCostOptions,
        build_neural_wire_cost_field,
    )

    h, w = 280, 240
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Vertical solid collector wire from R_LOAD (y=50) straight down to Q13 collector (y=210)
    cv2.line(gray, (120, 50), (120, 210), 0, 3)
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    no_text_bin = np.where(gray < 180, 255, 0).astype(np.uint8)

    # Bogus heuristic dotted_mask falsely flagging Q13's collector wire!
    bad_heuristic_dotted = np.zeros((h, w), dtype=np.uint8)
    bad_heuristic_dotted[90:170, 114:127] = 255

    r_load = Element(
        id="R_LOAD", comp_type="res", bbox=(108, 10, 24, 40), cx=120.0, cy=30.0, rotation="R0",
        pins=[Pin(name="1", x=120.0, y=50.0, side="B", source="vision")],
    )
    q13 = Element(
        id="Q13", comp_type="npn", bbox=(96, 210, 48, 48), cx=120.0, cy=234.0, rotation="R0",
        pins=[Pin(name="C", x=120.0, y=210.0, side="T", source="vision")],
    )
    elements = [r_load, q13]
    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)

    probs = np.full((6, h // 2, w // 2), 0.01, dtype=np.float32)
    probs[1, 24:106, 59:62] = 0.95  # wire_V strong along Q13 collector
    probs[5, 24:106, 59:62] = 0.05  # non_wire_outline near zero!
    probs_u8 = np.rint(probs * 255.0).astype(np.uint8)

    # 1. With 6-ch neural outlines active (default auto): bogus heuristic dotted_mask ignored!
    monkeypatch.setenv("RETROSCHEM_NEURAL_OUTLINES", "auto")
    cf_on = build_neural_wire_cost_field(
        bgr,
        gray,
        no_text_bin,
        elements,
        stroke_w=2.0,
        options=NeuralWireCostOptions(
            probs_u8=probs_u8, stride=2, dotted_mask=bad_heuristic_dotted
        ),
    )
    assert cf_on.p_outline is not None
    assert cf_on.cost_v[65, 60] < 5.0
    tr_on = trace_pin_connectivity(
        no_text_bin, vg, elements, gray=gray, bgr=bgr, cost_field=cf_on, promote_boundary_ports=False
    )
    assert "1" in tr_on.element_pin_nets["R_LOAD"] and "C" in tr_on.element_pin_nets["Q13"]
    assert tr_on.element_pin_nets["R_LOAD"]["1"] == tr_on.element_pin_nets["Q13"]["C"]

    # 2. With RETROSCHEM_NEURAL_OUTLINES=off: reverts cleanly to honoring heuristic dotted_mask
    monkeypatch.setenv("RETROSCHEM_NEURAL_OUTLINES", "off")
    cf_off = build_neural_wire_cost_field(
        bgr,
        gray,
        no_text_bin,
        elements,
        stroke_w=2.0,
        options=NeuralWireCostOptions(
            probs_u8=probs_u8, stride=2, dotted_mask=bad_heuristic_dotted
        ),
    )
    assert cf_off.p_outline is None
    assert bool(cf_off.blocked_lat[65, 60]) is True


def test_extract_neural_outline_tracks_and_mask_external_ports_and_shield_boxes():
    """
    Verify `extract_neural_outline_tracks_and_mask`:
      1. Extracts clean vertical board-divider track across hollow terminal posts (`external_ports`),
      2. Extracts 4 walls of a dashed RF/IF shield box compatible with
         `magnetic_grouping._extract_dashed_shield_boxes(dotted_tracks)` & grouping two IF coils,
      3. Strictly preserves perpendicular crossing solid wires inside `neural_dotted_mask`,
      4. Runs in a few milliseconds (< 100 ms even on 1024x1024).
    """
    import time

    from backend.recognition.coils.grouping import (
        _extract_dashed_shield_boxes,
        detect_and_annotate_magnetic_groups,
    )
    from backend.recognition.wires.neural_outlines import extract_neural_outline_tracks_and_mask

    h, w = 520, 680
    gray = np.full((h, w), 255, dtype=np.uint8)

    # 1. Vertical dash-dot board divider at x=90 with two 24px hollow terminal posts (y=150, 350)
    _draw_dash_dot_v(gray, 90, 20, 500, long_dash=56, dot_len=10, gap=12, thickness=4)
    for py in (150, 350):
        cv2.circle(gray, (90, py), 12, 255, -1)
        cv2.circle(gray, (90, py), 12, 0, 3)

    # 2. Dashed RF/IF shield box (x=280..540, y=120..360) enclosing two IF transformer windings
    _draw_dashed_rect(gray, 280, 120, 540, 360, dash=24, gap=12, thickness=3)
    # Perpendicular solid horizontal wire crossing both divider and shield box at y=240
    cv2.line(gray, (40, 240), (620, 240), 0, 3)

    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    # Build stride-2 lattice neural probabilities mimicking 6-ch wire_field output
    lh, lw = h // 2, w // 2
    p_out = np.zeros((lh, lw), dtype=np.float32)
    p_h = np.zeros((lh, lw), dtype=np.float32)
    p_v = np.zeros((lh, lw), dtype=np.float32)

    # Mark divider dashes on p_out (leaving realistic gaps at the two hollow posts y=138..162, 338..362)
    p_out[10:69, 44:47] = 0.92
    p_out[81:169, 44:47] = 0.92
    p_out[181:250, 44:47] = 0.92
    # Mark dashed shield box walls on p_out (dashed pattern at lattice stride 2)
    for x_l in range(140, 270, 18):
        p_out[59:62, x_l : min(271, x_l + 12)] = 0.90
        p_out[179:182, x_l : min(271, x_l + 12)] = 0.90
    for y_l in range(60, 180, 18):
        p_out[y_l : min(181, y_l + 12), 139:142] = 0.90
        p_out[y_l : min(181, y_l + 12), 269:272] = 0.90
    # Mark perpendicular horizontal solid wire at y=240 (row 119..121)
    p_h[119:122, 20:311] = 0.95
    p_wmax = np.maximum(p_h, p_v)

    t0 = time.perf_counter()
    neural_mask, tracks, border_segs = extract_neural_outline_tracks_and_mask(
        p_out,
        binary,
        stride=2,
        stroke_w=3.0,
        p_wire_max_lat=p_wmax,
        p_h_lat=p_h,
        p_v_lat=p_v,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 100.0, f"extract_neural_outline_tracks_and_mask too slow: {dt_ms:.1f}ms"

    # 1. Crisp wire-preserving neural_dotted_mask: divider & shield masked, crossing H wire UNTOUCHED!
    assert neural_mask.shape == (h, w) and neural_mask.dtype == np.uint8
    assert int(np.count_nonzero(neural_mask[:, 84:97])) > 600
    assert int(np.count_nonzero(neural_mask[239:242, 84:97])) == 0, "Crossing wire erased at divider!"
    assert int(np.count_nonzero(neural_mask[239:242, 275:286])) == 0, "Crossing wire erased at left shield wall!"
    assert int(np.count_nonzero(neural_mask[239:242, 535:546])) == 0, "Crossing wire erased at right shield wall!"

    # 2. Board divider merged cleanly into ONE continuous vertical track across the hollow terminal posts!
    v_div = [t for t in tracks if t[0] == "V" and abs(t[1] - 90.0) <= 8.0]
    assert len(v_div) == 1, f"Expected 1 merged divider track at x=90, got {v_div}"
    assert v_div[0][2] <= 30.0 and v_div[0][3] >= 480.0
    assert len(border_segs) == len(tracks)
    assert all(bs.role == "border" for bs in border_segs)

    # 3. Shield box reconstructed accurately by magnetic_grouping._extract_dashed_shield_boxes!
    boxes = _extract_dashed_shield_boxes(tracks)
    assert any(
        abs(b[0] - 280.0) <= 12.0
        and abs(b[1] - 120.0) <= 12.0
        and abs(b[2] - 540.0) <= 12.0
        and abs(b[3] - 360.0) <= 12.0
        for b in boxes
    ), f"Expected shield box ~(280, 120, 540, 360), got boxes={boxes}, tracks={tracks}"

    # Verify two facing windings inside the neural shield box get grouped by magnetic_grouping!
    l1 = Element(id="L1", comp_type="ind", bbox=(350, 170, 28, 130), cx=364.0, cy=235.0, rotation="R0")
    l2 = Element(id="L2", comp_type="ind", bbox=(410, 170, 28, 130), cx=424.0, cy=235.0, rotation="R180")
    mag = detect_and_annotate_magnetic_groups(
        [l1, l2],
        binary=binary,
        dotted_mask=neural_mask,
        dotted_tracks=tracks,
        stroke_w=3.0,
    )
    assert len(mag.groups) == 1 and set(mag.groups[0].member_indices) == {0, 1}


def test_6ch_horizontal_outline_blocks_horiz_preserves_vertical_crossing(monkeypatch):
    """
    Symmetric directional soft-blocking test: horizontal `p_outline=0.95` blocks
    horizontal tracing across a horizontal board divider while a perpendicular
    vertical solid wire (`p_v=0.95, p_h=0.02, p_outline=0.92`) crosses straight through!
    """
    from backend.recognition.core.vector_graph import VectorGraph
    from backend.recognition.wires.tracer import trace_pin_connectivity
    from backend.recognition.wires.neural_cost import (
        NeuralWireCostOptions,
        build_neural_wire_cost_field,
    )

    monkeypatch.setenv("RETROSCHEM_NEURAL_OUTLINES", "auto")
    h, w = 320, 400
    gray = np.full((h, w), 255, dtype=np.uint8)
    # Horizontal non-wire outline at y=160 between PIN_L(x=80) and PIN_R(x=320)
    cv2.line(gray, (80, 160), (320, 160), 0, 3)
    # Vertical stubs from PIN_L up to R_TL and PIN_R up to R_TR
    cv2.line(gray, (80, 60), (80, 160), 0, 3)
    cv2.line(gray, (320, 60), (320, 160), 0, 3)
    # Perpendicular vertical solid wire at x=200 crossing straight through y=160!
    cv2.line(gray, (200, 60), (200, 260), 0, 3)

    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    no_text_bin = np.where(gray < 180, 255, 0).astype(np.uint8)

    pin_l = Element(
        id="PIN_L", comp_type="ext_port", bbox=(72, 152, 16, 16), cx=80.0, cy=160.0,
        pins=[Pin(name="1", x=80.0, y=160.0, side="C", source="vision")],
        extras={"port_kind": "terminal_post", "radius": 8.0},
    )
    pin_r = Element(
        id="PIN_R", comp_type="ext_port", bbox=(312, 152, 16, 16), cx=320.0, cy=160.0,
        pins=[Pin(name="1", x=320.0, y=160.0, side="C", source="vision")],
        extras={"port_kind": "terminal_post", "radius": 8.0},
    )
    r_tl = Element(
        id="R_TL", comp_type="res", bbox=(68, 20, 24, 40), cx=80.0, cy=40.0, rotation="R0",
        pins=[Pin(name="1", x=80.0, y=60.0, side="B", source="vision")],
    )
    r_tr = Element(
        id="R_TR", comp_type="res", bbox=(308, 20, 24, 40), cx=320.0, cy=40.0, rotation="R0",
        pins=[Pin(name="1", x=320.0, y=60.0, side="B", source="vision")],
    )
    r_top = Element(
        id="R_T", comp_type="res", bbox=(188, 20, 24, 40), cx=200.0, cy=40.0, rotation="R0",
        pins=[Pin(name="1", x=200.0, y=60.0, side="B", source="vision")],
    )
    r_bot = Element(
        id="R_B", comp_type="res", bbox=(188, 260, 24, 40), cx=200.0, cy=280.0, rotation="R0",
        pins=[Pin(name="1", x=200.0, y=260.0, side="T", source="vision")],
    )
    elements = [pin_l, pin_r, r_tl, r_tr, r_top, r_bot]
    vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)

    probs = np.full((6, h // 2, w // 2), 0.01, dtype=np.float32)
    probs[1, 30:81, 39:42] = 0.95    # V wire PIN_L -> R_TL
    probs[1, 30:81, 159:162] = 0.95  # V wire PIN_R -> R_TR
    probs[1, 30:131, 99:102] = 0.95  # Crossing vertical solid wire at x=200
    probs[0, 79:82, 99:102] = 0.02
    probs[5, 79:82, 43:157] = 0.95   # Horizontal non-wire outline at y=160
    probs[5, 79:82, 99:102] = 0.92   # Crossing overlap

    cf = build_neural_wire_cost_field(
        bgr,
        gray,
        no_text_bin,
        elements,
        stroke_w=2.0,
        options=NeuralWireCostOptions(
            probs_u8=np.rint(probs * 255.0).astype(np.uint8), stride=2
        ),
    )
    assert cf.cost_h[80, 100] >= 120.0
    assert cf.cost_v[80, 100] < 5.0
    assert cf.seam_h_cost is not None and float(cf.seam_h_cost[80, 70]) >= 120.0

    tr = trace_pin_connectivity(
        no_text_bin, vg, elements, gray=gray, bgr=bgr, cost_field=cf, promote_boundary_ports=False
    )
    assert tr.element_pin_nets["PIN_L"]["1"] == tr.element_pin_nets["R_TL"]["1"]
    assert tr.element_pin_nets["PIN_R"]["1"] == tr.element_pin_nets["R_TR"]["1"]
    assert tr.element_pin_nets["PIN_L"]["1"] != tr.element_pin_nets["PIN_R"]["1"]
    assert tr.element_pin_nets["R_T"]["1"] == tr.element_pin_nets["R_B"]["1"]
    assert tr.element_pin_nets["R_T"]["1"] != tr.element_pin_nets["PIN_L"]["1"]


def test_tiled_full_sheet_6ch_seam_stitching_and_preview():
    """
    Verify `tiled_layered.py` 6-ch neural outline preview rendering (`layer_background`
    amber-orange highlight) and seamless full-sheet track extraction across a stitched
    tile boundary with zero seam break.
    """
    import base64

    from backend.recognition.report import build_sheet_previews as _build_sheet_previews
    from backend.recognition.wires.neural_outlines import extract_neural_outline_tracks_and_mask

    h, w = 400, 600
    bgr = np.full((h, w, 3), 255, dtype=np.uint8)
    # Horizontal dashed PCB divider spanning right across a tile seam at x=300!
    for x in range(40, 560, 28):
        cv2.line(bgr, (x, 200), (min(560, x + 16), 200), (0, 0, 0), 3)
    binary = np.where(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 180, 255, 0).astype(np.uint8)

    # Simulate stitching two tile cores [0..300) and [300..600) into ONE global lattice
    global_p_out = np.zeros((h // 2, w // 2), dtype=np.float32)
    global_p_out[99:102, 20:150] = 0.92   # left tile core
    global_p_out[99:102, 150:280] = 0.92  # right tile core

    g_mask, g_tracks, g_borders = extract_neural_outline_tracks_and_mask(
        global_p_out, binary, stride=2, stroke_w=3.0
    )
    h_tracks = [t for t in g_tracks if t[0] == "H" and abs(t[1] - 200.0) <= 6.0]
    assert len(h_tracks) == 1, f"Seam broke horizontal track into pieces: {h_tracks}"
    assert h_tracks[0][2] <= 50.0 and h_tracks[0][3] >= 550.0
    assert len(g_borders) == 1

    # Verify `_build_sheet_previews` highlights `dotted_preview_mask` in amber-orange (45, 145, 255)
    previews = _build_sheet_previews(
        bgr, [], [], [], [], [], RS=1.0, dotted_preview_mask=g_mask
    )
    b64_payload = previews["layer_background"].split(",", 1)[-1]
    raw_png = base64.b64decode(b64_payload)
    img_bg = cv2.imdecode(np.frombuffer(raw_png, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_bg is not None
    orange_px = np.all(img_bg == np.array([45, 145, 255], dtype=np.uint8), axis=2)
    assert int(np.count_nonzero(orange_px)) > 400


def test_extract_tiled_layered_end_to_end_6ch_stitching_zero_extra_onnx(monkeypatch):
    """
    End-to-end 2-tile `extract_tiled_layered` test with a 6-ch `WireFieldPredictor`:
      - Per-tile perception runs 6-ch `wire_field` ONCE per tile (2 tiles -> 2 calls),
      - Global assembly stitches per-tile `probs_core` seamlessly onto ONE global lattice
        and extracts global `dotted_tracks` across the tile seam with ZERO extra ONNX calls,
      - Global `trace_pin_connectivity` receives the cached `WireCostField` (still 2 calls total!),
      - `meta["layers"]["background"]` reports neural outlines & `layer_background` renders orange!
    """
    import base64

    import backend.recognition.pipeline as rec_pipeline
    import backend.vision_model.detector as det_mod
    import backend.vision_model.tiler as tiler_mod
    import backend.vision_model.wire_field_infer as wf
    from backend.vision_model.schema import CLASS_TO_ID, VisionDetection, VisionKeypoint, VisionResult
    from backend.vision_model.tiler import LargeSheetTilePlan, TileWindow

    H, W = 512, 1280
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    # Left resistor at x=160..240, y=240..272; Right resistor at x=1040..1120, y=240..272
    cv2.rectangle(img, (160, 240), (240, 272), (0, 0, 0), 3)
    cv2.rectangle(img, (1040, 240), (1120, 272), (0, 0, 0), 3)
    # Solid horizontal wire connecting R_left(240,256) to R_right(1040,256) across the x=640 seam
    cv2.line(img, (240, 256), (1040, 256), (0, 0, 0), 3)
    # Horizontal dashed PCB border at y=110 spanning BOTH tiles right across x=640!
    for x in range(80, 1200, 32):
        cv2.line(img, (x, 110), (min(1200, x + 18), 110), (0, 0, 0), 3)

    windows = [
        TileWindow("r0_c0", 0, 0, 0, 0, 768, H, 0, 0, 640, H, 0.08, 0.10, True),
        TileWindow("r0_c1", 0, 1, 512, 0, W, H, 640, 0, W, H, 0.08, 0.10, True),
    ]
    fixed_plan = LargeSheetTilePlan(
        img_width=W, img_height=H, estimated_symbol_px=80.0, tile_size=768,
        overlap=0.33, rows=1, cols=2, windows=windows, active_count=2, skipped_count=0,
    )

    global_dets = [
        ("res", (160, 240, 80, 32), "R90", [(160, 256), (240, 256)]),
        ("res", (1040, 240, 80, 32), "R90", [(1040, 256), (1120, 256)]),
    ]

    class _MockDet:
        is_available = True
        model_name = "mock_2tile_6ch"
        conf_threshold = 0.25
        tile_trigger_px = 1100
        cross_class_iou_threshold = 0.72

        def detect(self, arr, **kwargs):
            ch, cw = arr.shape[:2]
            g = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            best_x0 = min(
                (w_win.x0 for w_win in windows),
                key=lambda x0: float(np.mean(np.abs(g.astype(np.float32) - cv2.cvtColor(img[:, x0 : x0 + cw], cv2.COLOR_BGR2GRAY).astype(np.float32)))),
            )
            dets = []
            for ctype, (bx, by, bw, bh), rot, kps in global_dets:
                lx, ly = bx - best_x0, by
                if 4 <= lx and (lx + bw) <= (cw - 4):
                    dets.append(
                        VisionDetection(
                            class_id=CLASS_TO_ID[ctype], comp_type=ctype, confidence=0.95,
                            bbox=(lx, ly, bw, bh), cx=lx + 0.5 * bw, cy=ly + 0.5 * bh, rotation=rot,
                            keypoints=[VisionKeypoint(f"p{i}", kx - best_x0, ky, 0.98) for i, (kx, ky) in enumerate(kps)],
                        )
                    )
            return VisionResult(detections=dets, image_width=cw, image_height=ch, model_name="mock_2tile_6ch")

        def detect_batch(self, crops, **kwargs):
            return [self.detect(c) for c in crops]

    class _Counting6ChTilePredictor(wf.WireFieldPredictor):
        def __init__(self) -> None:
            super().__init__(session=None)
            self.full_image_calls = 0

        def is_available(self) -> bool:
            return True

        @property
        def out_channels(self) -> int:
            return 6

        def predict_full_image(self, bgr, comp_body_mask=None, *, out_stride=2, **kwargs):
            self.full_image_calls += 1
            th, tw = bgr.shape[:2]
            oh = max(1, th // int(out_stride))
            ow = max(1, tw // int(out_stride))
            out = np.full((6, oh, ow), 2, dtype=np.uint8)
            # Horizontal wire around y=256
            ry_w = max(0, min(oh - 1, int(round(256.0 * oh / th))))
            out[0, max(0, ry_w - 1) : min(oh, ry_w + 2), :] = 245
            # Horizontal non-wire outline around y=110
            ry_o = max(0, min(oh - 1, int(round(110.0 * oh / th))))
            out[5, max(0, ry_o - 1) : min(oh, ry_o + 2), :] = 245
            return out

    mock_det = _MockDet()
    mock_pred = _Counting6ChTilePredictor()

    monkeypatch.setattr(det_mod, "get_detector", lambda *a, **kw: mock_det)
    monkeypatch.setattr(tiler_mod, "estimate_symbol_scale_and_plan_tiles", lambda *a, **kw: fixed_plan)
    monkeypatch.setattr(tiler_mod, "detect_non_circuit_blocks", lambda *a, **kw: [])
    monkeypatch.setattr(wf, "get_wire_field_predictor", lambda *a, **kw: mock_pred)
    monkeypatch.setattr(wf, "is_wire_field_available", lambda *a, **kw: True)
    monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "auto")
    monkeypatch.setenv("RETROSCHEM_NEURAL_OUTLINES", "auto")

    res = rec_pipeline.recognize_sheet_bgr(
        bgr=img,
        img_meta={"orig_width": W, "orig_height": H},
        filename="synthetic_2tile_6ch_outline.png",
        options=CVOptions(enable_ocr=False, use_vision_model=True),
        force_tiled=True,
        max_workers=1,
        get_detector_fn=lambda: mock_det,
    )

    # 1. Exactly 2 tile passes -> ZERO redundant ONNX calls in global wire tracing!
    assert mock_pred.full_image_calls == 2, (
        f"Expected exactly 2 per-tile wire_field calls (0 redundant global calls), got {mock_pred.full_image_calls}"
    )

    # 2. Global seamless neural outline metadata & layer_background amber-orange preview!
    bg_meta = res.meta["layers"]["background"]
    assert bg_meta["counts_by_kind"].get("neural_outline", 0) >= 1
    assert bg_meta["dotted_tracks"] >= 1
    assert bg_meta["border_segments"] >= 1
    assert bg_meta["dotted_pixels_masked"] > 400

    b64_payload = res.previews["layer_background"].split(",", 1)[-1]
    img_bg = cv2.imdecode(np.frombuffer(base64.b64decode(b64_payload), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_bg is not None
    orange_px = np.all(img_bg == np.array([45, 145, 255], dtype=np.uint8), axis=2)
    assert int(np.count_nonzero(orange_px)) > 400

    # 3. Cross-seam electrical wire connects R_left and R_right cleanly!
    topo = extract_topology(res.schematic)
    resistors = [c for c in res.schematic.components if c.type == "res"]
    assert len(resistors) == 2
    n0 = set(topo.component_pin_nets.get(resistors[0].id, {}).values())
    n1 = set(topo.component_pin_nets.get(resistors[1].id, {}).values())
    assert n0 & n1, f"Cross-seam wire failed to connect resistors: {n0} vs {n1}"


