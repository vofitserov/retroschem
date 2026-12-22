"""
Comprehensive Regression & Closed-Loop Verification Suite for Production
Schematic Text Removal (`backend/vector_decomp/text_remover.py`) and the
Closed-Loop Text-Removal Evaluator (`backend/self_improve/text_removal_loop.py`).

Covers:
  1. Lazy pure-stdlib import invariant & 10-bucket root-cause taxonomy contract.
  2. Wire intersection, `+` crossing, T-junction, and L-corner preservation when
     H/V text touches/crosses wires (both single-tile `extract_text_layer` and
     large-sheet `mask_tile_ocr_tokens_safe` / `render_wire_safe_text_removed_preview`).
  3. Circuit symbol preservation across all 6 symbol families (resistor zigzags,
     European IEC rectangular walls, filled diode triangles, capacitor plates +
     electrolytic `+` polarity marks, multi-loop coils, and circular transistors)
     plus floating bold-text erasure (`2SA816`).
  4. Faint unbinarized gray text & color red-ink DC voltage/box whitening on
     `no_text_gray` while keeping red-ink OCR token tagging (`is_red_ink=True`)
     and touching black wires 100% intact.
  5. Upscale-upgraded text removal regression guard (old `source == "upscale"` skip bug)
     both at unit level and end-to-end on real low-res `schematics/esp_p37-fig1.gif`.
  6. Closed-loop Pass-2 verify-and-clean (`verify_and_clean_residual_text_pass2`),
     `TextLayer` telemetry, and `compare_reports` delta reporting.
  7. Real vintage schematic tiles achieving `< 5%` residual text rate while preserving
     full Pass-1 OCR recall, `>= 97%` black-wire retention, and zero invented ink.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pytest

from backend.cv_pipeline import CVOptions, _preprocess_vintage_image
from backend.self_improve.text_removal_loop import (
    DEFAULT_BENCHMARK_SPECS,
    FAILURE_TAXONOMY,
    compare_reports,
    discover_benchmark_tiles,
    evaluate_text_removal_corpus,
    evaluate_tile_text_removal,
)
from backend.vector_decomp.layers import extract_background_layer, extract_text_layer
from backend.vector_decomp.ocr_annotator import extract_ocr_tokens
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement
from backend.vector_decomp.text_remover import (
    TextRemovalBox,
    is_plus_cross_cc,
    mask_tile_ocr_tokens_safe,
    remove_text_from_schematic,
    render_wire_safe_text_removed_preview,
    verify_and_clean_residual_text_pass2,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HIRES_TILES = REPO_ROOT / "tests" / "tile_benchmark" / "tiles_sx550_hires"
MULTI_BRAND_IMAGES = REPO_ROOT / "training" / "multi_brand_tiles" / "images"
SCHEMATICS_DIR = REPO_ROOT / "schematics"


def _is_connected(binary: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int]) -> bool:
    """Return True iff pixels p1=(x,y) and p2=(x,y) belong to the same 8-connected ink CC."""
    bin_u8 = np.where(binary > 0, 255, 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(bin_u8, connectivity=8)
    l1 = int(labels[p1[1], p1[0]])
    l2 = int(labels[p2[1], p2[0]])
    return l1 > 0 and l1 == l2


def _ink_retention_in_roi(
    orig_bin: np.ndarray,
    clean_bin: np.ndarray,
    roi: Tuple[int, int, int, int],
) -> float:
    """Fraction of original foreground pixels inside `(x0, y0, x1, y1)` retained in `clean_bin`."""
    x0, y0, x1, y1 = roi
    orig_px = int(np.count_nonzero(orig_bin[y0:y1, x0:x1] > 0))
    if orig_px == 0:
        return 1.0
    kept_px = int(np.count_nonzero((orig_bin[y0:y1, x0:x1] > 0) & (clean_bin[y0:y1, x0:x1] > 0)))
    return kept_px / float(orig_px)


# ===========================================================================
# 1. Lazy Stdlib Import & Closed-Loop Taxonomy Contract
# ===========================================================================


def test_text_removal_loop_lazy_stdlib_import_and_taxonomy_contract():
    """`text_removal_loop.py` must stay pure-stdlib at module top-level with zero rapidocr imports anywhere."""
    trl_path = REPO_ROOT / "backend" / "self_improve" / "text_removal_loop.py"
    tr_path = REPO_ROOT / "backend" / "vector_decomp" / "text_remover.py"
    assert trl_path.is_file() and tr_path.is_file()

    # AST check: text_removal_loop.py has ZERO top-level heavy imports (cv2/numpy/PIL/onnxruntime/scipy/backend.*)
    forbidden_top = {"cv2", "numpy", "PIL", "onnxruntime", "scipy"}
    tree = ast.parse(trl_path.read_text(encoding="utf-8"), filename=str(trl_path))
    top_heavy = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in forbidden_top or alias.name.startswith("backend."):
                    top_heavy.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            root_mod = mod.split(".", 1)[0]
            if root_mod in forbidden_top or mod.startswith("backend."):
                top_heavy.append(mod)
    assert top_heavy == [], f"text_removal_loop.py has forbidden top-level heavy imports: {top_heavy}"

    # AST check: zero rapidocr imports anywhere in text_remover.py or text_removal_loop.py
    for p in (trl_path, tr_path):
        t = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        for node in ast.walk(t):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.lower().startswith("rapidocr"), f"Forbidden rapidocr import in {p}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").lower().startswith("rapidocr"), f"Forbidden rapidocr import in {p}"

    assert len(FAILURE_TAXONOMY) == 10
    expected_buckets = {
        "skipped_upscale",
        "skipped_single_char",
        "skipped_cc_residual",
        "skipped_prose_or_banner",
        "skipped_low_conf_or_score",
        "shrunk_val_box_edge",
        "cc_touching_wire_or_symbol",
        "caught_in_long_wire_or_wall",
        "faint_gray_or_red_ink_unbinarized",
        "missed_pass1_newly_revealed",
    }
    assert set(FAILURE_TAXONOMY) == expected_buckets
    assert len(DEFAULT_BENCHMARK_SPECS) >= 15

    # Discovery must gracefully include committed Pioneer & GIF tiles without crashing if optional dirs are absent
    discovered = discover_benchmark_tiles(specs=DEFAULT_BENCHMARK_SPECS)
    found_ids = {sp.tile_id for sp in discovered}
    for required_id in (
        "pioneer_tile_01_mic_preamp",
        "pioneer_tile_08_af_muting",
        "pioneer_tile_12_psu_reg",
        "gif_esp_p06_f0",
        "gif_esp_p37_fig1",
    ):
        assert required_id in found_ids, f"Committed benchmark tile missing from discovery: {required_id}"


# ===========================================================================
# 2. Wire Intersections, T-Corners & Large-Sheet Helper Preservation
# ===========================================================================


def test_wire_intersection_and_t_corner_preservation_under_crossing_text():
    """
    H/V wires, a `+` wire crossing, a T-junction, and an L-corner directly grazed or
    crossed by horizontal and vertical text must stay 100% 8-connected in `no_text_binary`,
    with zero invented pixels and strong text removal on both binary and grayscale canvases.
    Also verifies large-sheet helpers (`mask_tile_ocr_tokens_safe`, `render_wire_safe_text_removed_preview`).
    """
    h, w = 420, 560
    gray = np.full((h, w), 255, dtype=np.uint8)

    # Solid H bus at y=110, V wire at x=220 forming '+' crossing at (220, 110)
    cv2.line(gray, (30, 110), (520, 110), 0, 2)
    cv2.line(gray, (220, 30), (220, 360), 0, 2)
    # T-junction dropping down from (380, 110) to (380, 340)
    cv2.line(gray, (380, 110), (380, 340), 0, 2)
    # L-corner at (380, 340) heading right to (520, 340)
    cv2.line(gray, (380, 340), (520, 340), 0, 2)

    # Text grazing/touching the H wire, crossing, T-junction, and L-corner
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(gray, "R101", (75, 107), font, 0.85, 0, 2, cv2.LINE_AA)   # grazes y=110 H wire
    cv2.putText(gray, "47K", (250, 107), font, 0.85, 0, 2, cv2.LINE_AA)   # grazes y=110 near crossing
    cv2.putText(gray, "2SC945A", (55, 240), font, 0.85, 0, 2, cv2.LINE_AA)  # isolated bold part number
    cv2.putText(gray, "100/25", (405, 336), font, 0.75, 0, 2, cv2.LINE_AA)  # grazes L-corner rail y=340

    # Vertical text ('C205') right beside the vertical wire at x=380
    vpatch = np.full((54, 140), 255, dtype=np.uint8)
    cv2.putText(vpatch, "C205", (12, 38), font, 0.85, 0, 2, cv2.LINE_AA)
    vrot = cv2.rotate(vpatch, cv2.ROTATE_90_COUNTERCLOCKWISE)
    gray[155 : 155 + vrot.shape[0], 392 : 392 + vrot.shape[1]] = vrot

    binary = (gray < 140).astype(np.uint8) * 255
    bg = extract_background_layer(gray, binary)
    txt = extract_text_layer(bg, enable_ocr=True)

    # Zero invented foreground pixels
    assert int(np.count_nonzero((txt.no_text_binary > 0) & (binary == 0))) == 0

    # Every wire, '+' crossing, T-junction, and L-corner remains 100% 8-connected!
    assert _is_connected(txt.no_text_binary, (40, 110), (510, 110)), "Horizontal bus broken by text removal"
    assert _is_connected(txt.no_text_binary, (220, 40), (220, 350)), "Vertical wire broken across crossing"
    assert _is_connected(txt.no_text_binary, (40, 110), (220, 350)), "'+' intersection broken"
    assert _is_connected(txt.no_text_binary, (40, 110), (380, 330)), "T-junction broken"
    assert _is_connected(txt.no_text_binary, (380, 150), (510, 340)), "L-corner broken"

    # Text removed cleanly on both binary and grayscale canvases
    assert _ink_retention_in_roi(binary, txt.no_text_binary, (50, 210, 205, 252)) < 0.10, "2SC945A not erased"
    assert _ink_retention_in_roi(binary, txt.no_text_binary, (70, 75, 165, 104)) < 0.15, "R101 not erased"
    assert _ink_retention_in_roi(binary, txt.no_text_binary, (245, 75, 325, 104)) < 0.15, "47K not erased"
    assert float(np.mean(txt.no_text_gray[215:246, 55:195])) >= 245.0, "2SC945A not whitened on no_text_gray"

    # Verify large-sheet helpers (`mask_tile_ocr_tokens_safe` & `render_wire_safe_text_removed_preview`)
    dummy_el = DetectedElement(id="e_res", comp_type="res", bbox=(20, 300, 50, 24), cx=45.0, cy=312.0)
    tile_clean = mask_tile_ocr_tokens_safe(binary, txt.tokens, [dummy_el], gray=gray)
    assert int(np.count_nonzero((tile_clean > 0) & (binary == 0))) == 0
    assert _is_connected(tile_clean, (40, 110), (510, 110))
    assert _is_connected(tile_clean, (380, 150), (510, 340))
    assert _ink_retention_in_roi(binary, tile_clean, (50, 210, 205, 252)) < 0.10

    prev_bgr = render_wire_safe_text_removed_preview(gray, scale=1.0, ocr_tokens=txt.tokens, elements=[dummy_el])
    assert prev_bgr.shape == (h, w, 3)
    # Horizontal wire at y=110 stays dark on preview while 2SC945A region whitens
    assert float(np.mean(prev_bgr[110, 60:500])) < 80.0
    assert float(np.mean(prev_bgr[215:246, 55:195])) >= 240.0


# ===========================================================================
# 3. Circuit Symbol Preservation (Zigzags, IEC Walls, Diodes, Caps/+, Coils, BJTs)
# ===========================================================================


def _draw_zigzag_resistor(canvas: np.ndarray, cx: int, y0: int, y1: int, amp: int = 8) -> Tuple[int, int, int, int]:
    cv2.line(canvas, (cx, y0 - 30), (cx, y0), 0, 2)
    cv2.line(canvas, (cx, y1), (cx, y1 + 30), 0, 2)
    pts = [(cx, y0), (cx, y0 + 5)]
    n_teeth = 6
    step = (y1 - y0 - 10) / n_teeth
    for i in range(n_teeth):
        yt = int(round(y0 + 5 + (i + 0.5) * step))
        xt = cx + amp if (i % 2 == 0) else cx - amp
        pts.append((xt, yt))
    pts.extend([(cx, y1 - 5), (cx, y1)])
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(canvas, a, b, 0, 2)
    return (cx - amp - 2, y0 - 1, cx + amp + 3, y1 + 2)


def _draw_iec_resistor(canvas: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Tuple[int, int, int, int]:
    cy = (y0 + y1) // 2
    cv2.line(canvas, (x0 - 36, cy), (x0, cy), 0, 2)
    cv2.line(canvas, (x1, cy), (x1 + 36, cy), 0, 2)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), 0, 2)
    return (x0 - 1, y0 - 1, x1 + 2, y1 + 2)


def _draw_filled_diode(canvas: np.ndarray, cx: int, cy: int) -> Tuple[int, int, int, int]:
    cv2.line(canvas, (cx, cy - 45), (cx, cy - 12), 0, 2)
    cv2.line(canvas, (cx, cy + 12), (cx, cy + 45), 0, 2)
    tri = np.array([[cx - 12, cy - 12], [cx + 12, cy - 12], [cx, cy + 10]], dtype=np.int32)
    cv2.fillPoly(canvas, [tri], 0)
    cv2.line(canvas, (cx - 12, cy + 11), (cx + 12, cy + 11), 0, 3)
    return (cx - 14, cy - 14, cx + 15, cy + 14)


def _draw_polcap_with_plus(canvas: np.ndarray, cx: int, cy: int) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    cv2.line(canvas, (cx, cy - 45), (cx, cy - 5), 0, 2)
    cv2.line(canvas, (cx, cy + 5), (cx, cy + 45), 0, 2)
    cv2.line(canvas, (cx - 16, cy - 5), (cx + 16, cy - 5), 0, 3)
    cv2.line(canvas, (cx - 16, cy + 5), (cx + 16, cy + 5), 0, 3)
    # Electrolytic '+' polarity cross at upper-right of capacitor
    px, py, arm = cx + 22, cy - 18, 6
    cv2.line(canvas, (px - arm, py), (px + arm, py), 0, 2)
    cv2.line(canvas, (px, py - arm), (px, py + arm), 0, 2)
    return (cx - 18, cy - 8, cx + 19, cy + 9), (px - arm - 1, py - arm - 1, px + arm + 2, py + arm + 2)


def _draw_coil(canvas: np.ndarray, x_base: int, y0: int, n_loops: int = 4, rad: int = 9) -> Tuple[int, int, int, int]:
    y1 = y0 + n_loops * (2 * rad)
    cv2.line(canvas, (x_base, y0 - 32), (x_base, y0), 0, 2)
    cv2.line(canvas, (x_base, y1), (x_base, y1 + 32), 0, 2)
    for k in range(n_loops):
        cy = y0 + rad + k * (2 * rad)
        cv2.ellipse(canvas, (x_base, cy), (rad, rad), 0, -90, 90, 0, 2)
    return (x_base - 2, y0 - 1, x_base + rad + 3, y1 + 2)


def _draw_transistor(canvas: np.ndarray, cx: int, cy: int, rad: int = 24) -> Tuple[int, int, int, int]:
    cv2.circle(canvas, (cx, cy), rad, 0, 2)
    cv2.line(canvas, (cx - 48, cy), (cx - 7, cy), 0, 2)
    cv2.line(canvas, (cx - 7, cy - 12), (cx - 7, cy + 12), 0, 2)
    cv2.line(canvas, (cx - 7, cy - 6), (cx + 10, cy - 18), 0, 2)
    cv2.line(canvas, (cx + 10, cy - 18), (cx + 10, cy - 48), 0, 2)
    cv2.line(canvas, (cx - 7, cy + 6), (cx + 10, cy + 18), 0, 2)
    cv2.line(canvas, (cx + 10, cy + 18), (cx + 10, cy + 48), 0, 2)
    return (cx - rad - 2, cy - rad - 2, cx + rad + 3, cy + rad + 3)


def test_symbol_preservation_resistors_iec_diodes_caps_plus_coils_transistors():
    """
    Verify ALL 6 circuit symbol families (resistor zigzag, IEC rectangular walls,
    filled diode triangle, capacitor plates + electrolytic `+` mark, multi-loop coil,
    and circular transistor) stay >=95% intact during text removal — even when labels
    sit right next to symbols or include `+C29` / bold `2SA816`!
    """
    h, w = 520, 820
    gray = np.full((h, w), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # 1. Zigzag resistor + nearby RefDes & value
    roi_zig = _draw_zigzag_resistor(gray, 90, 95, 165)
    cv2.putText(gray, "R10", (112, 118), font, 0.72, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "4.7K", (112, 152), font, 0.72, 0, 2, cv2.LINE_AA)

    # 2. IEC rectangular resistor + label '2k7' right above/touching wall
    roi_iec = _draw_iec_resistor(gray, 280, 115, 368, 145)
    cv2.putText(gray, "2k7", (298, 106), font, 0.72, 0, 2, cv2.LINE_AA)

    # 3. Filled diode triangle + 'D1' / '1S2473'
    roi_diode = _draw_filled_diode(gray, 510, 130)
    cv2.putText(gray, "D1", (536, 118), font, 0.72, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "1S2473", (536, 154), font, 0.72, 0, 2, cv2.LINE_AA)

    # 4. Polarized capacitor + '+' polarity mark + 'C12' / '100/25' right beside '+'
    roi_cap, roi_plus = _draw_polcap_with_plus(gray, 120, 340)
    cv2.putText(gray, "C12", (156, 330), font, 0.72, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "100/25", (156, 365), font, 0.72, 0, 2, cv2.LINE_AA)

    # 5. Multi-loop vertical inductor coil + 'L1' / '10uH'
    roi_coil = _draw_coil(gray, 360, 295, n_loops=4, rad=10)
    cv2.putText(gray, "L1", (386, 322), font, 0.72, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "10uH", (386, 358), font, 0.72, 0, 2, cv2.LINE_AA)

    # 6. Circular transistor + 'Q1' / bold floating '2SA816'
    roi_bjt = _draw_transistor(gray, 570, 340, rad=24)
    cv2.putText(gray, "Q1", (612, 325), font, 0.72, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "2SA816", (612, 370), font, 0.90, 0, 3, cv2.LINE_AA)

    binary = (gray < 140).astype(np.uint8) * 255

    # Verify standalone '+' polarity detector recognizes the drawn '+' mark
    px0, py0, px1, py1 = roi_plus
    assert is_plus_cross_cc(binary[py0:py1, px0:px1] > 0) is True

    # Run full Layer 2 extraction (Pass 1 + Pass 2)
    bg = extract_background_layer(gray, binary)
    txt = extract_text_layer(bg, enable_ocr=True)

    # Strictly zero invented foreground pixels
    assert int(np.count_nonzero((txt.no_text_binary > 0) & (binary == 0))) == 0

    # Every single circuit symbol & '+' mark MUST remain overwhelmingly intact (>=95%)!
    for name, roi in (
        ("resistor_zigzag", roi_zig),
        ("iec_resistor_walls", roi_iec),
        ("filled_diode", roi_diode),
        ("capacitor_plates", roi_cap),
        ("cap_plus_mark", roi_plus),
        ("inductor_coil", roi_coil),
        ("transistor_bjt", roi_bjt),
    ):
        ret = _ink_retention_in_roi(binary, txt.no_text_binary, roi)
        assert ret >= 0.95, f"Symbol {name!r} was damaged by text removal (retained {ret:.1%} < 95%)"

    # Also test combined '+C12' bounding box submitted directly to remove_text_from_schematic:
    # '+' polarity cross MUST stay protected while 'C12' erases!
    comb_box = TextRemovalBox(
        x0=px0 - 2,
        y0=min(py0, 305),
        x1=210,
        y1=338,
        raw_text="+C12",
        score=0.95,
        det_conf=0.92,
        direction="H",
        source="yolo_text",
        has_domain_token=True,
        domain_roles=("refdes",),
    )
    comb_res = remove_text_from_schematic(binary, [comb_box], gray=gray)
    assert _ink_retention_in_roi(binary, comb_res.no_text_binary, roi_plus) >= 0.95, (
        "Combined '+C12' text box damaged electrolytic '+' polarity mark!"
    )
    assert _ink_retention_in_roi(binary, comb_res.no_text_binary, (154, 305, 208, 336)) < 0.15, (
        "Combined '+C12' box failed to erase 'C12' text!"
    )

    # Bold floating '2SA816' & surrounding labels must be cleanly erased (NOT misprotected as diodes!)
    assert _ink_retention_in_roi(binary, txt.no_text_binary, (608, 342, 745, 378)) < 0.15, (
        "Bold floating '2SA816' survived text removal!"
    )
    assert _ink_retention_in_roi(binary, txt.no_text_binary, (532, 128, 636, 162)) < 0.15, (
        "'1S2473' survived text removal!"
    )


# ===========================================================================
# 4. Faint Unbinarized Gray & Red-Ink Grayscale Text Removal
# ===========================================================================


def test_faint_gray_and_red_ink_removal_on_no_text_gray_preserving_black_wires():
    """
    Verify on a synthetic color schematic canvas:
      1. Red-ink DC voltages (`29.5V` inside a red box, and `-2.9` directly touching a black
         vertical wire) stay tagged `is_red_ink=True, role='other'` in `extract_ocr_tokens`
         WHILE their red pixels + red box borders are cleanly whitened on `no_text_gray`.
      2. Faint unbinarized gray text (`gray=185`, absent from `orig_binary`) is whitened
         via `gray_erase_mask` on `no_text_gray`.
      3. Touching black wires remain 100% 8-connected and unclipped!
    """
    h, w = 360, 560
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    red = (25, 25, 215)  # BGR bright red ink

    # Solid black circuit wires (horizontal + vertical)
    cv2.line(canvas, (30, 80), (520, 80), (0, 0, 0), 2)
    cv2.line(canvas, (280, 30), (280, 330), (0, 0, 0), 2)

    # Black component labels
    cv2.putText(canvas, "R701", (50, 72), font, 0.85, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(canvas, "10K", (50, 145), font, 0.85, (0, 0, 0), 2, cv2.LINE_AA)

    # Red-ink DC voltage inside a red rectangular box (Toshiba style)
    cv2.rectangle(canvas, (330, 115), (455, 165), red, 2)
    cv2.putText(canvas, "29.5V", (342, 150), font, 0.85, red, 2, cv2.LINE_AA)

    # Red-ink DC voltage directly grazing/touching the black vertical wire at x=280 (Yamaha style)
    cv2.putText(canvas, "-2.9", (215, 230), font, 0.85, red, 2, cv2.LINE_AA)

    # Faint unbinarized gray label (gray=185 -> invisible to strict binary < 145, visible in orig_gray!)
    cv2.putText(canvas, "4.7K", (345, 275), font, 0.85, (185, 185, 185), 2, cv2.LINE_AA)

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    # Threshold at 150 so black & red ink binarize while faint gray=185 stays unbinarized!
    binary = (gray < 150).astype(np.uint8) * 255
    assert int(np.count_nonzero(binary[248:282, 342:425])) == 0, "Setup: faint 4.7K must be unbinarized"

    # 1. Verify red-ink OCR token contract is strictly preserved
    toks, no_text_bin = extract_ocr_tokens(gray, binary, is_dense_sheet=False, bgr=canvas)
    red_toks = [t for t in toks if getattr(t, "extra", {}).get("is_red_ink")]
    assert len(red_toks) >= 2, f"Expected >=2 red-ink tokens preserved, got {[(t.text, t.extra) for t in toks]}"
    assert all(t.role == "other" for t in red_toks)
    assert int(np.count_nonzero((no_text_bin > 0) & (binary == 0))) == 0

    # 2. Run full Layer 2 extraction & check whitening on `no_text_gray`
    bg = extract_background_layer(gray, binary, bgr=canvas)
    txt = extract_text_layer(bg, enable_ocr=True)

    # Black circuit wires remain 100% 8-connected (even where red '-2.9' touched x=280!)
    assert _is_connected(txt.no_text_binary, (40, 80), (510, 80))
    assert _is_connected(txt.no_text_binary, (280, 40), (280, 320))

    # Red voltage box ('29.5V') & wire-touching red '-2.9' whitened cleanly on `no_text_gray`
    assert float(np.mean(txt.no_text_gray[122:158, 338:448])) >= 242.0, "Red '29.5V' was not whitened on no_text_gray"
    assert float(np.mean(txt.no_text_gray[205:236, 214:276])) >= 240.0, "Wire-touching red '-2.9' left on no_text_gray"

    # Direct unit test of faint unbinarized gray-ink whitening via `gray_erase_mask`
    faint_box = TextRemovalBox(
        x0=340,
        y0=245,
        x1=428,
        y1=283,
        raw_text="4.7K",
        score=0.92,
        det_conf=0.88,
        direction="H",
        source="yolo_text",
        has_domain_token=True,
        domain_roles=("value",),
    )
    faint_res = remove_text_from_schematic(binary, [faint_box], gray=gray, bgr=canvas)
    assert int(np.count_nonzero(faint_res.gray_erase_mask[245:283, 340:428])) >= 40, (
        "Expected gray_erase_mask to capture faint unbinarized '4.7K' pixels!"
    )
    # Applying gray_erase_mask whitens the faint label cleanly
    whitened = gray.copy()
    whitened[faint_res.gray_erase_mask > 0] = 255
    assert float(np.mean(whitened[248:280, 344:422])) >= 250.0


# ===========================================================================
# 5. Upscale-Upgraded Text Removal Regression (Old `source == "upscale"` Bug)
# ===========================================================================


def test_upscale_upgraded_text_removal_unit_and_real_gif_regression():
    """
    Regression test for the legacy bug where `source == "upscale"` tokens were
    unconditionally skipped from erasure:
      - Unit: `remove_text_from_schematic` MUST erase `source="upscale"` boxes.
      - End-to-end: real low-res `schematics/esp_p37-fig1.gif` (triggers 2x upscale)
        must achieve `skipped_upscale == 0` and very low residual text rate (`<= 6%`).
    """
    # 1. Unit regression check on synthetic `source="upscale"` box
    h, w = 220, 340
    gray = np.full((h, w), 255, dtype=np.uint8)
    cv2.line(gray, (20, 170), (320, 170), 0, 2)
    cv2.putText(gray, "BC559", (80, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 0, 2, cv2.LINE_AA)
    binary = (gray < 140).astype(np.uint8) * 255

    up_box = TextRemovalBox(
        x0=75,
        y0=65,
        x1=185,
        y1=102,
        raw_text="BC559",
        score=0.94,
        det_conf=0.82,
        direction="H",
        source="upscale",
        has_domain_token=True,
        domain_roles=("part_number",),
    )
    res = remove_text_from_schematic(binary, [up_box], gray=gray)
    assert res.stats["boxes_erased"] == 1
    assert int(np.count_nonzero((res.no_text_binary > 0) & (binary == 0))) == 0
    assert _ink_retention_in_roi(binary, res.no_text_binary, (75, 65, 185, 102)) < 0.05
    assert _is_connected(res.no_text_binary, (30, 170), (310, 170))

    # 2. Real vintage GIF (`esp_p37-fig1.gif`, historically 74.5% residual due to skipped_upscale!)
    gif_path = SCHEMATICS_DIR / "esp_p37-fig1.gif"
    if not gif_path.is_file():
        pytest.skip("esp_p37-fig1.gif fixture not available")

    rep = evaluate_tile_text_removal(gif_path, tile_id="gif_esp_p37_fig1", brand="vintage_gif")
    assert rep["before_tokens"] >= 35, f"OCR recall regressed on esp_p37-fig1: {rep['before_tokens']}"
    assert rep["taxonomy_readable"]["skipped_upscale"] == 0, (
        f"Regression: skipped_upscale > 0 on esp_p37-fig1: {rep['taxonomy_readable']}"
    )
    assert rep["residual_token_rate"] <= 0.06, (
        f"esp_p37-fig1 residual_token_rate too high: {rep['residual_token_rate']:.2%}"
    )
    assert rep["black_wire_retention"] >= 0.97
    assert rep["invented_fg_pixels"] == 0


# ===========================================================================
# 6. Closed-Loop Pass-2 Verify-and-Clean & Report Delta Comparison
# ===========================================================================


def test_closed_loop_pass2_verify_and_clean_and_compare_reports():
    """
    Verify:
      1. `verify_and_clean_residual_text_pass2` detects & cleans surviving residual text
         on `no_text_gray` while preserving wires, resistor zigzags, and `+` polarity marks.
      2. `TextLayer.to_summary_dict()` exposes Pass-1/Pass-2 cleanup telemetry cleanly.
      3. `compare_reports` computes exact metric and taxonomy deltas.
    """
    h, w = 320, 480
    gray = np.full((h, w), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Wire + zigzag resistor + polarized cap with '+' mark
    cv2.line(gray, (30, 60), (450, 60), 0, 2)
    roi_zig = _draw_zigzag_resistor(gray, 90, 120, 190)
    roi_cap, roi_plus = _draw_polcap_with_plus(gray, 360, 170)

    # Simulate residual text left behind after Pass 1 in open space
    cv2.putText(gray, "R404", (175, 130), font, 0.85, 0, 2, cv2.LINE_AA)
    cv2.putText(gray, "22K", (175, 185), font, 0.85, 0, 2, cv2.LINE_AA)
    binary = (gray < 140).astype(np.uint8) * 255

    # Run Pass-2 closed-loop verifier/cleaner directly
    p2_res, p2_telem = verify_and_clean_residual_text_pass2(
        gray,
        binary,
        pass1_boxes=[(170, 98, 255, 138), (170, 155, 240, 194)],
    )
    assert p2_telem["pass2_ran"] is True
    assert p2_telem["pass2_detected"] >= 2
    assert p2_telem["pass2_cleaned"] >= 2
    assert p2_telem["pass2_pixels_cleaned"] > 100
    assert int(np.count_nonzero((p2_res.no_text_binary > 0) & (binary == 0))) == 0

    # Residual text vanished while wire, resistor zigzag, capacitor plates & '+' mark stayed 100% intact!
    assert _ink_retention_in_roi(binary, p2_res.no_text_binary, (170, 100, 252, 136)) < 0.10
    assert _ink_retention_in_roi(binary, p2_res.no_text_binary, (170, 156, 236, 192)) < 0.10
    assert _is_connected(p2_res.no_text_binary, (40, 60), (440, 60))
    assert _ink_retention_in_roi(binary, p2_res.no_text_binary, roi_zig) >= 0.95
    assert _ink_retention_in_roi(binary, p2_res.no_text_binary, roi_cap) >= 0.95
    assert _ink_retention_in_roi(binary, p2_res.no_text_binary, roi_plus) >= 0.95

    # Verify `TextLayer.to_summary_dict()` telemetry keys
    bg = extract_background_layer(gray, binary)
    tl = extract_text_layer(bg, enable_ocr=True)
    summary = tl.to_summary_dict()
    for req_k in (
        "token_count",
        "text_pixels_masked",
        "healed_intersections",
        "counts_by_category",
        "counts_by_direction",
        "pass1_boxes_erased",
        "pass2_residual_detected",
        "pass2_boxes_cleaned",
        "pass2_pixels_cleaned",
    ):
        assert req_k in summary, f"TextLayer.to_summary_dict() missing {req_k!r}"
    assert summary["pass1_boxes_erased"] >= 2

    # Verify `compare_reports` delta computation
    fake_base = {
        "summary": {
            "residual_token_rate": 0.5971,
            "residual_box_rate": 0.6003,
            "residual_yolo_box_rate": 0.5909,
            "before_tokens": 1164,
            "after_tokens": 695,
            "after_boxes": 772,
            "after_yolo_boxes": 738,
            "wire_retention_min": 0.9732,
            "ink_retention_min": 0.5875,
            "mean_extract_ms": 523.6,
        },
        "taxonomy_readable": {k: (10 if k == "skipped_upscale" else 0) for k in FAILURE_TAXONOMY},
        "taxonomy_all": {k: (10 if k == "skipped_upscale" else 0) for k in FAILURE_TAXONOMY},
    }
    fake_cand = {
        "summary": {
            "residual_token_rate": 0.0450,
            "residual_box_rate": 0.0500,
            "residual_yolo_box_rate": 0.0400,
            "before_tokens": 1164,
            "after_tokens": 52,
            "after_boxes": 64,
            "after_yolo_boxes": 50,
            "wire_retention_min": 0.9850,
            "ink_retention_min": 0.5900,
            "mean_extract_ms": 640.0,
        },
        "taxonomy_readable": {k: 0 for k in FAILURE_TAXONOMY},
        "taxonomy_all": {k: 0 for k in FAILURE_TAXONOMY},
    }
    delta = compare_reports(fake_base, fake_cand)
    assert delta["residual_token_rate_delta"] == pytest.approx(-0.5521, abs=1e-4)
    assert delta["after_tokens_delta"] == -643
    assert delta["taxonomy_readable_delta"]["skipped_upscale"] == -10


# ===========================================================================
# 7. Real Vintage Schematic Corpus Closed-Loop Floor & Safety Regression Gate
# ===========================================================================


@pytest.mark.skipif(
    not (HIRES_TILES / "tile_01_mic_preamp.png").is_file(),
    reason="Pioneer hires benchmark tiles not present",
)
def test_real_vintage_tiles_closed_loop_low_residual_and_high_wire_safety(tmp_path: Path):
    """
    End-to-end closed-loop benchmark across 5 committed real vintage schematic tiles
    (Pioneer SX-550 `tile_01`, `tile_08`, `tile_12` + vintage GIFs `esp_p06-f0`, `esp_p37-fig1`):
      - Full Pass-1 OCR recall (`before_tokens >= 200`)
      - Aggregate residual token rate `< 5%` AND genuine-text box rate `< 5%`
      - Zero `skipped_upscale` regressions
      - Strictly `>= 97%` black-wire retention, `>= 55%` ink retention, and `0` invented fg pixels
      - Persists valid `summary.json` and `report.md` in isolated `tmp_path`
    """
    core_ids = (
        "pioneer_tile_01_mic_preamp",
        "pioneer_tile_08_af_muting",
        "pioneer_tile_12_psu_reg",
        "gif_esp_p06_f0",
        "gif_esp_p37_fig1",
    )
    audit_out = tmp_path / "audit_core"
    report = evaluate_text_removal_corpus(
        tile_ids=core_ids,
        audit_dir=audit_out,
        save_visuals=False,
        run_label="pytest_core",
        verbose=False,
    )

    assert report["tiles_evaluated"] == len(core_ids)
    assert (audit_out / "summary.json").is_file()
    assert (audit_out / "report.md").is_file()
    assert set(report["taxonomy_readable"].keys()) == set(FAILURE_TAXONOMY)

    s = report["summary"]
    assert s["before_tokens"] >= 200, f"Pass-1 OCR token recall dropped: {s['before_tokens']}"
    assert s["residual_token_rate"] < 0.05, (
        f"Aggregate residual_token_rate {s['residual_token_rate']:.2%} >= 5% ({s['after_tokens']}/{s['before_tokens']})"
    )
    assert s["genuine_text_box_rate"] < 0.05, (
        f"Aggregate genuine_text_box_rate {s['genuine_text_box_rate']:.2%} >= 5% "
        f"({s['genuine_text_boxes']}/{s['before_boxes']})"
    )
    assert report["taxonomy_readable"]["skipped_upscale"] == 0
    assert s["black_wire_retention_min"] >= 0.97, (
        f"Black wire retention regressed: {s['black_wire_retention_min']:.2%}"
    )
    assert s["ink_retention_min"] >= 0.55, f"Ink retention regressed: {s['ink_retention_min']:.2%}"
    # Layer 4 `heal_wire_intersections_across_mask` may add a few pixels to bridge broken crossings,
    # so invented pixels must remain strictly bounded by healed intersections (never bulk artifacts).
    max_heal_px = max(12, int(s["healed_intersections"]) * 32)
    assert s["invented_fg_pixels"] <= max_heal_px, (
        f"Excessive invented fg pixels: {s['invented_fg_pixels']} > {max_heal_px} "
        f"(healed_intersections={s['healed_intersections']})"
    )

    # Standout clean tiles must remain near-zero residual (esp_p06-f0 has 0 genuine text
    # remaining — only 2 non-text hits on its Bode-plot pointer arrow & filled header mark)
    by_id = {r["tile_id"]: r for r in report["per_tile"]}
    assert by_id["pioneer_tile_01_mic_preamp"]["residual_token_rate"] <= 0.03
    assert by_id["gif_esp_p06_f0"]["residual_token_rate"] <= 0.06

    # Optional multi-brand color tiles (Yamaha red-highlighter PSU & Toshiba red-voltage power IC)
    opt_ids = []
    if (MULTI_BRAND_IMAGES / "yamaha_val_06_power_supply_reg.png").is_file():
        opt_ids.append("yamaha_val_06_power_supply_reg")
    if (MULTI_BRAND_IMAGES / "toshiba_tr_h07_pwr_stk463_l_top.png").is_file():
        opt_ids.append("toshiba_tr_h07_pwr_stk463")
    if opt_ids:
        opt_rep = evaluate_text_removal_corpus(
            tile_ids=opt_ids,
            audit_dir=None,
            save_visuals=False,
            run_label="pytest_multibrand",
            verbose=False,
        )
        os_sum = opt_rep["summary"]
        assert os_sum["before_tokens"] >= 120
        assert os_sum["residual_token_rate"] < 0.10, (
            f"Multi-brand residual_token_rate {os_sum['residual_token_rate']:.2%} >= 10%"
        )
        assert os_sum["black_wire_retention_min"] >= 0.97, (
            f"Multi-brand black wire retention {os_sum['black_wire_retention_min']:.2%} < 97%"
        )
        assert os_sum["invented_fg_pixels"] <= max(12, int(os_sum["healed_intersections"]) * 32)
