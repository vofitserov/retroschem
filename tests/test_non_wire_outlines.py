"""
Unit and real-schematic regression tests for Phase 1 Non-Wire Outline Guardrails
and Post-YOLO / Post-OCR Outline Refinement:
  - `backend.vector_decomp.wire_repair` (Detector 1 dash-dot & Detector 3 dashed guards)
  - `backend.vector_decomp.layers.build_post_component_exclude_mask`
  - `backend.vector_decomp.layers.refine_dotted_outlines_post_components`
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

from backend.cv_pipeline import _preprocess_vintage_image, extract_schematic_from_gif
from backend.models import CVOptions
from backend.netlist import extract_topology
from backend.vector_decomp.layers import (
    build_post_component_exclude_mask,
    extract_background_layer,
    extract_components_layer,
    extract_text_layer,
    refine_dotted_outlines_post_components,
    run_layered_decomposition,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vector_decomp.wire_repair import detect_dotted_dashed_outlines
from backend.vintage_library import get_world_pins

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
        cand = base / "training" / "tiles_1000" / "images" / filename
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

    ext_p1 = DetectedElement(id="ep1", comp_type="ext_port", bbox=(78, 138, 24, 24), cx=90.0, cy=150.0)
    ext_p2 = DetectedElement(id="ep2", comp_type="ext_port", bbox=(78, 338, 24, 24), cx=90.0, cy=350.0)
    comp_inside = DetectedElement(id="c1", comp_type="ic", bbox=(310, 420, 180, 40), cx=400.0, cy=440.0)
    gnd_el = DetectedElement(id="g1", comp_type="gnd", bbox=(160, 430, 40, 30), cx=180.0, cy=445.0)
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


def test_deferred_layer1_runs_post_layer3_refinement_and_syncs_canvases():
    """
    When `extract_background_layer(..., defer_outline_detection=True)` is used,
    Layer 1 leaves `symbol_clean_binary == orig_binary` (zero pre-YOLO erasure)
    and Layer 3 executes single-pass post-component refinement, syncing `bg.dotted_mask`,
    `bg.clean_binary`, `text_layer.no_text_binary`, and `vg.border_segments`.
    """
    h, w = 420, 560
    gray = np.full((h, w), 255, dtype=np.uint8)
    _draw_dashed_rect(gray, 100, 80, 460, 320, dash=24, gap=12, thickness=3)
    cv2.line(gray, (40, 200), (520, 200), 0, 3)
    binary = np.where(gray < 180, 255, 0).astype(np.uint8)

    bg = extract_background_layer(gray, binary, defer_outline_detection=True)
    assert bg.outline_detection_deferred is True
    assert int(np.count_nonzero(bg.dotted_mask)) == 0
    assert np.array_equal(bg.symbol_clean_binary, bg.orig_binary)

    tl = extract_text_layer(bg, enable_ocr=False)
    comp = extract_components_layer(bg, tl, use_vision_model=False, enable_local_ocr=False)

    assert bg.outline_detection_deferred is False
    assert bg.counts_by_kind["dashed"] >= 4
    assert int(np.count_nonzero(bg.dotted_mask)) > 500
    assert len(comp.vector_graph.border_segments) >= 4
    # Layer 4 `no_text_binary` has the dashed outline stripped while crossing wire stays connected!
    assert int(np.count_nonzero(cv2.bitwise_and(tl.no_text_binary, bg.dotted_mask))) == 0
    _, cc_lbl = cv2.connectedComponents(tl.no_text_binary, connectivity=8)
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
    decomp = run_layered_decomposition(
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
    assert bg.counts_by_kind["dash_dot"] >= 1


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
    decomp = run_layered_decomposition(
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
    decomp = run_layered_decomposition(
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

    # ZERO pixels inside V1 (x=1020..1320, y=250..1850)
    assert int(np.count_nonzero(bg.dotted_mask[250:1850, 1020:1320])) == 0
    # Top & bottom PCB dash-dot borders preserved
    assert bg.counts_by_kind["dash_dot"] >= 2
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
    res = extract_schematic_from_gif(p.read_bytes(), p.name, opts)
    sch = res["schematic"]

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
        decomp = run_layered_decomposition(
            gray, binary, bgr=bgr_w, enable_ocr=True, use_vision_model=True, is_dense_sheet=dense, resize_scale=rs
        )
        assert decomp.background.counts_by_kind["dashed"] >= 3
        assert int(np.count_nonzero(decomp.background.dotted_mask)) > 5000

    p_yam = _find_tile_1000("yamaha_cr620_val_003.png")
    if p_yam is not None:
        bgr = cv2.imread(str(p_yam))
        gray, binary, rs, sk, dense = _preprocess_vintage_image(bgr, opts)
        bgr_w = bgr if (abs(sk) < 0.05 and bgr.shape[:2] == binary.shape[:2]) else None
        decomp = run_layered_decomposition(
            gray, binary, bgr=bgr_w, enable_ocr=True, use_vision_model=True, is_dense_sheet=dense, resize_scale=rs
        )
        assert decomp.background.counts_by_kind["dash_dot"] >= 1
        assert int(np.count_nonzero(decomp.background.dotted_mask[245:285, :])) > 10000
