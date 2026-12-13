"""
Integration & unit tests for the Yamaha CR-620 Receiver full-sheet service manual
schematic (`tests/real_circuits/yamaha_schematic_2a6e70.jpg`, 10200x13200 = 134.6 MP,
scanned rotated 90° clockwise with colored signal rails).

Covers:
1. Fast zero-warning decoding of 134.6 MP JPEGs (`decode_gif_bytes`) without Pillow
   `DecompressionBombWarning` or multi-GB RGBA overhead.
2. Automatic 90°/180°/270° page orientation detection (`detect_page_orientation_90`)
   across all 4 rotations of both the sideways Yamaha CR-620 and upright Pioneer SX-550.
3. Yamaha custom IC (`IG02920`, `IG02921`, `IG02950`, `IG02980`), NEC (`uPC577H`),
   Sanyo (`LA1240`), Hitachi Zener (`HZ6B`/`HZ6C`/`HZ12C`), diode (`W03B`, `W06C`,
   `SLP141B`, `1S1555`, `1S1885`), and JIS transistor OCR repairs & hFE rank stripping.
4. Full-sheet end-to-end extraction, zero RapidOCR downscaling, IC pin extraction,
   fast O(W) topology + SPICE `.cir` + LTspice `.asc` export, and upright 13200x10200
   full-native-resolution visualization serving.
"""

from __future__ import annotations

import tempfile
import time
import warnings
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pytest
from PIL import Image

from backend.cv_pipeline import (
    decode_gif_bytes,
    detect_page_orientation_90,
    extract_schematic_from_gif,
    rotate_image_ccw,
)
from backend.fullres_previews import FullResAssetCache, render_fullres_layer
from backend.ltspice_asc import export_ltspice_asc
from backend.models import CVOptions
from backend.netlist import extract_topology, generate_spice_netlist
from backend.vintage_library import get_world_pins
from backend.vector_decomp.ocr_annotator import (
    _extract_tokens_from_raw_box,
    _get_ocr_worker_engines,
    classify_text_token,
)

YAMAHA_PATH = Path(__file__).resolve().parent / "real_circuits" / "yamaha_schematic_2a6e70.jpg"
FULL_SX550_PATH = Path(__file__).resolve().parent / "real_circuits" / "360edf-tuner.png"


def test_yamaha_part_number_and_ic_ocr_repairs():
    """Verify Yamaha custom ICs, NEC uPC577H, Hitachi HZ zeners, W03B/W06C, and hFE rank handling."""
    cases = [
        ("LA1240", "LA1240", "ic"),
        ("1G02920", "IG02920", "ic"),
        ("1G02921", "IG02921", "ic"),
        ("1602950", "IG02950", "opamp"),
        ("602950", "IG02950", "opamp"),
        ("602980", "IG02980", "opamp"),
        (":602980", "IG02980", "opamp"),
        ("μPC577H", "uPC577H", "ic"),
        ("从PC577H", "uPC577H", "ic"),
        ("APC577H", "uPC577H", "ic"),
        ("W03B", "W03B", "diode"),
        ("W06COR", "W06C", "diode"),
        ("2SD7340R", "2SD734", "npn"),
        ("HZ6B", "HZ6B", "zener"),
        ("HZ6C", "HZ6C", "zener"),
        ("HZ12C", "HZ12C", "zener"),
        ("SLP141B", "SLP141B", "diode"),
        ("2SC1815", "2SC1815", "npn"),
        ("2SC2320", "2SC2320", "npn"),
        ("2SA1015", "2SA1015", "pnp"),
        ("2SA999", "2SA999", "pnp"),
    ]
    for raw, exp_text, exp_hint in cases:
        info = classify_text_token(raw)
        assert info["role"] == "part_number", f"{raw!r} -> expected part_number, got {info}"
        assert info["text"] == exp_text, f"{raw!r} -> expected {exp_text!r}, got {info['text']!r}"
        assert info["comp_hint"] == exp_hint, f"{raw!r} -> expected hint {exp_hint!r}, got {info['comp_hint']!r}"

    # Yamaha 'TR' transistor RefDes canonicalization
    tr_info = classify_text_token("TR103")
    assert tr_info["role"] == "refdes" and tr_info["text"] == "Q103" and tr_info["orig_refdes"] == "TR103"

    # Japanese hFE rank suffixes like '(Y,GR)', '(E,F)', fullwidth '（O，Y)' stripped cleanly from box tokens
    toks_hfe = _extract_tokens_from_raw_box("2SC1815 (Y,GR) x2", 10, 10, 200, 40, 0.90)
    pn_toks = [t for t in toks_hfe if t.role == "part_number"]
    assert pn_toks and pn_toks[0].text == "2SC1815"

    toks_fw = _extract_tokens_from_raw_box("2SA1015（O，Y)", 10, 10, 200, 40, 0.88)
    pn_fw = [t for t in toks_fw if t.role == "part_number"]
    assert pn_fw and pn_fw[0].text == "2SA1015"


@pytest.mark.skipif(not YAMAHA_PATH.is_file(), reason="Yamaha CR-620 134.6MP schematic not present")
def test_yamaha_134mp_decode_and_page_orientation_detection():
    """
    Verify fast zero-warning decoding of the 134.6 MP Yamaha JPEG and exact 90°/180°/270°
    orientation detection across all 4 rotations (plus 0° untouched on upright Pioneer SX-550).
    """
    raw = YAMAHA_PATH.read_bytes()
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        t0 = time.perf_counter()
        bgr, meta = decode_gif_bytes(raw)
        decode_sec = time.perf_counter() - t0

    assert meta["format"] == "JPEG"
    assert (meta["orig_width"], meta["orig_height"]) == (10200, 13200)
    assert bgr.shape == (13200, 10200, 3)
    assert decode_sec < 3.0, f"134.6 MP JPEG decode unexpectedly slow: {decode_sec:.2f}s"

    # Test all 4 rotations of Yamaha (raw is rotated 90° CW -> needs 90° CCW to be upright)
    for in_rot in (0, 90, 180, 270):
        rotated = rotate_image_ccw(bgr, in_rot)
        pred = detect_page_orientation_90(rotated)
        expected = (90 - in_rot) % 360
        assert pred == expected, f"Yamaha in_rot={in_rot}°: expected {expected}° CCW, got {pred}°"

    # Upright Pioneer SX-550 must remain 0° untouched
    if FULL_SX550_PATH.is_file():
        p_bgr, _ = decode_gif_bytes(FULL_SX550_PATH.read_bytes())
        assert detect_page_orientation_90(p_bgr) == 0


@pytest.mark.skipif(not YAMAHA_PATH.is_file(), reason="Yamaha CR-620 134.6MP schematic not present")
def test_full_sheet_yamaha_schematic_2a6e70_end_to_end():
    """
    End-to-end verification on the raw 10200x13200 (134.6 MP) Yamaha CR-620 receiver schematic:
      1. Auto-orients 90° CCW to upright 13200x10200 with zero DecompressionBombWarning and zero OCR downscaling.
      2. Extracts rich full-receiver topology (components, wires, stitched nets) with iconic Yamaha
         ICs (LA1240, IG02920, uPC577H, IG02950, IG02980), extracted IC pin maps, transistors, and diodes.
      3. Runs fast O(W) topology extraction, SPICE `.cir`, and LTspice `.asc` export (< 2s each).
      4. Serves the full-native-resolution upright 13200x10200 `original` image via `FullResAssetCache`.
    """
    raw = YAMAHA_PATH.read_bytes()

    # Spy on RapidOCR worker engines to verify ZERO downscaling on the 134.6 MP sheet
    recorded_ratios: List[Tuple[float, float]] = []
    workers = _get_ocr_worker_engines(3)
    originals = []
    for w_eng in workers:
        op = w_eng.text_detector.preprocess_op[0]
        orig_fn = op.resize_image_type0
        originals.append((op, orig_fn))

        def _make_spy(fn):
            def _spy(img):
                res_img, r = fn(img)
                recorded_ratios.append((float(r[0]), float(r[1])))
                return res_img, r
            return _spy

        op.resize_image_type0 = _make_spy(orig_fn)

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            res = extract_schematic_from_gif(raw, filename=YAMAHA_PATH.name, options=CVOptions())
    finally:
        for op, orig_fn in originals:
            op.resize_image_type0 = orig_fn

    assert len(recorded_ratios) >= 40, f"Expected >=40 RapidOCR calls, got {len(recorded_ratios)}"
    downscaled = [(rh, rw) for rh, rw in recorded_ratios if rh < 1.0 or rw < 1.0]
    assert not downscaled, f"RapidOCR silently downscaled {len(downscaled)} crops: {downscaled[:5]}"

    meta = res["meta"]
    sch = res["schematic"]

    # 1. Native upright geometry & tiled execution
    assert meta.get("page_rotation_deg") == 90
    assert (meta["orig_width"], meta["orig_height"]) == (13200, 10200)
    assert (meta["work_width"], meta["work_height"]) == (13200, 10200)
    assert meta.get("large_sheet_tiled") is True

    # 2. Component diversity & full-receiver scale
    comps = sch.components
    type_counts = Counter(c.type for c in comps)
    assert len(comps) >= 500, f"Expected >=500 components on Yamaha CR-620, got {len(comps)}"
    assert len(sch.wires) >= 2500, f"Expected >=2500 merged clean wires, got {len(sch.wires)}"
    for req_type, min_n in (
        ("res", 200),
        ("cap", 100),
        ("polcap", 50),
        ("npn", 20),
        ("pnp", 5),
        ("diode", 8),
        ("zener", 3),  # Yamaha CR-620 physically has 3 Zeners (D103 HZ6B, D807 HZ6C, D809 HZ12C)
        ("ind", 10),
        ("ic", 4),
        ("opamp", 4),
    ):
        assert type_counts[req_type] >= min_n, (
            f"Expected >= {min_n} {req_type!r} components, got {type_counts[req_type]} (all={dict(type_counts)})"
        )
    # Regression guards against v3b false positives on Yamaha 4-tooth chassis grounds and legend diagrams
    assert type_counts["antenna"] <= 10, (
        f"Too many false-positive antennas on Yamaha CR-620 (v3b had 42): got {type_counts['antenna']}"
    )
    assert type_counts["opamp"] <= 15, (
        f"Too many false-positive opamps (legend/package diagrams; v3b had 56): got {type_counts['opamp']}"
    )

    # 3. Iconic Yamaha CR-620 ICs & pin extraction
    pn_counts = Counter((c.part_number or "").upper() for c in comps if c.part_number)
    assert len(pn_counts) >= 20, f"Expected >=20 distinct part numbers, got {len(pn_counts)}: {dict(pn_counts)}"
    assert sum(pn_counts.values()) >= 40, f"Expected >=40 assigned part numbers, got {sum(pn_counts.values())}"

    for ic_pn, min_ic_cnt in (
        ("LA1240", 1),
        ("IG02920", 1),
        ("UPC577H", 2),
        ("IG02950", 2),
        ("IG02980", 2),
    ):
        assert pn_counts[ic_pn] >= min_ic_cnt, (
            f"Missing/undercounted Yamaha IC {ic_pn}: got {pn_counts[ic_pn]} (all={dict(pn_counts)})"
        )

    la1240 = next(c for c in comps if (c.part_number or "").upper() == "LA1240")
    la1240_pins = (la1240.annotations or {}).get("ic_pins") or []
    assert len(la1240_pins) >= 14, f"Expected >=14 extracted pins on LA1240 (16-pin DIP), got {len(la1240_pins)}"

    ig02920 = next(c for c in comps if (c.part_number or "").upper() == "IG02920")
    ig02920_pins = (ig02920.annotations or {}).get("ic_pins") or []
    assert len(ig02920_pins) >= 16, f"Expected >=16 extracted pins on IG02920 (20-pin DIP), got {len(ig02920_pins)}"

    # Core Yamaha CR-620 transistors & diodes
    for semi_pn in ("2SC1815", "2SC2320", "2SC2240", "2SA999", "2SD669", "1S1555", "1S1885", "W06C", "W03B"):
        assert pn_counts[semi_pn] >= 1, f"Missing expected Yamaha semiconductor {semi_pn}: {dict(pn_counts)}"
    assert (pn_counts["HZ6C"] + pn_counts["HZ12C"] + pn_counts["HZ6B"]) >= 1

    # 4. Fast O(W) topology extraction, SPICE .cir, and LTspice .asc export
    t_topo = time.perf_counter()
    topo = extract_topology(sch)
    dt_topo = time.perf_counter() - t_topo
    assert dt_topo < 2.0, f"extract_topology regression (>2s): {dt_topo:.2f}s"
    assert len(topo.nets) >= 500, f"Expected >=500 stitched electrical nets, got {len(topo.nets)}"

    # 4b. Verify zero short collinear junction overshoot stubs (<=64u) and zero bogus L-corner dots
    pins_y: Set[Tuple[int, int]] = {
        (int(wp["x"]), int(wp["y"]))
        for c in comps
        for wp in get_world_pins(c.type, c.x, c.y, c.rotation, custom_pins=c.custom_pins)
    }
    protected_y: Set[Tuple[int, int]] = pins_y | {(int(l.x), int(l.y)) for l in sch.labels}
    juncs_y: Set[Tuple[int, int]] = {(int(j.x), int(j.y)) for j in sch.junctions}
    prot_by_y: Dict[int, List[int]] = defaultdict(list)
    prot_by_x: Dict[int, List[int]] = defaultdict(list)
    for px, py in protected_y:
        prot_by_y[py].append(px)
        prot_by_x[px].append(py)
    wires_by_net_y: Dict[str, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for w in sch.wires:
        wires_by_net_y[topo.point_to_net.get((int(w.x1), int(w.y1)), "__none__")].append(
            (int(w.x1), int(w.y1), int(w.x2), int(w.y2))
        )
    yamaha_collinear_overshoots = 0
    yamaha_bogus_l_dots = 0
    for net_segs in wires_by_net_y.values():
        h_segs = [(min(x1, x2), max(x1, x2), y1) for x1, y1, x2, y2 in net_segs if y1 == y2 and x1 != x2]
        v_segs = [(x1, min(y1, y2), max(y1, y2)) for x1, y1, x2, y2 in net_segs if x1 == x2 and y1 != y2]
        v_by_x: Dict[int, List[Tuple[int, int, int]]] = defaultdict(list)
        for vi, (vx, vy0, vy1) in enumerate(v_segs):
            v_by_x[vx].append((vy0, vy1, vi))
        sorted_vx = sorted(v_by_x)
        h_splits: List[Set[int]] = [{x0, x1} for x0, x1, _ in h_segs]
        v_splits: List[Set[int]] = [{y0, y1} for _, y0, y1 in v_segs]
        for hi, (hx0, hx1, hy) in enumerate(h_segs):
            for vx in sorted_vx[bisect_left(sorted_vx, hx0) : bisect_right(sorted_vx, hx1)]:
                for vy0, vy1, vi in v_by_x[vx]:
                    if vy0 <= hy <= vy1:
                        h_splits[hi].add(vx)
                        v_splits[vi].add(hy)
            for px in prot_by_y.get(hy, ()):
                if hx0 <= px <= hx1:
                    h_splits[hi].add(px)
        for vi, (vx, vy0, vy1) in enumerate(v_segs):
            for py in prot_by_x.get(vx, ()):
                if vy0 <= py <= vy1:
                    v_splits[vi].add(py)
        adj_y: Dict[Tuple[int, int], Set[Tuple[int, int]]] = defaultdict(set)
        for hi, (_, _, hy) in enumerate(h_segs):
            xs = sorted(h_splits[hi])
            for a, b in zip(xs, xs[1:]):
                if a != b:
                    adj_y[(a, hy)].add((b, hy))
                    adj_y[(b, hy)].add((a, hy))
        for vi, (vx, _, _) in enumerate(v_segs):
            ys = sorted(v_splits[vi])
            for a, b in zip(ys, ys[1:]):
                if a != b:
                    adj_y[(vx, a)].add((vx, b))
                    adj_y[(vx, b)].add((vx, a))
        for pt, nbrs in adj_y.items():
            if len(nbrs) == 1 and pt not in protected_y:
                nbr = next(iter(nbrs))
                if len(adj_y[nbr]) >= 3 and (abs(pt[0] - nbr[0]) + abs(pt[1] - nbr[1])) <= 64:
                    dx, dy = pt[0] - nbr[0], pt[1] - nbr[1]
                    if any((o[0] - nbr[0]) * dx + (o[1] - nbr[1]) * dy < 0 for o in adj_y[nbr] if o != pt):
                        yamaha_collinear_overshoots += 1
        for jpt in juncs_y:
            if jpt in adj_y and len(adj_y[jpt]) <= 2:
                yamaha_bogus_l_dots += 1
    assert yamaha_collinear_overshoots == 0, f"Yamaha CR-620 still has {yamaha_collinear_overshoots} collinear overshoots <=64u"
    assert yamaha_bogus_l_dots == 0, f"Yamaha CR-620 has {yamaha_bogus_l_dots} bogus L-corner junction dots"

    t_exp = time.perf_counter()
    cir = generate_spice_netlist(sch, topology=topo)
    asc = export_ltspice_asc(sch)
    dt_exp = time.perf_counter() - t_exp
    assert dt_exp < 2.0, f"SPICE/LTspice export regression (>2s on 8800 wires): {dt_exp:.2f}s"
    assert ".end" in cir and len(cir.splitlines()) >= 600
    for ic_name in ("LA1240", "IG02920", "IG02950", "IG02980", "uPC577H"):
        assert ic_name in cir, f"Expected {ic_name} in exported SPICE netlist"
    assert asc.startswith("Version 4\nSHEET 1 ") and "\nWIRE " in asc and "\nSYMBOL " in asc

    # 5. Full-native-resolution upright 13200x10200 visualization layer alignment
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        orig_bytes, mime, fw, fh = render_fullres_layer(
            "original",
            raw_bytes=raw,
            filename=YAMAHA_PATH.name,
            meta=meta,
            schematic=sch.model_dump(),
        )
    assert (fw, fh) == (13200, 10200), f"Expected upright 13200x10200 fullres original, got {fw}x{fh}"
    assert mime in ("image/jpeg", "image/png") and len(orig_bytes) > 1_000_000

    # Verify FullResAssetCache serves upright native original cleanly
    with tempfile.TemporaryDirectory(prefix="retroschem_yamaha_test_") as tmpd:
        cache = FullResAssetCache(max_sessions=2, base_dir=Path(tmpd))
        aid = cache.register_session(
            raw_bytes=raw,
            filename=YAMAHA_PATH.name,
            content_type="image/jpeg",
            schematic=sch.model_dump(),
            meta=meta,
            vector_svg=res.get("vector_svg", ""),
            previews=res.get("previews", {}),
        )
        c_bytes, c_mime, cw, ch = cache.get_layer(aid, "original")
        assert (cw, ch) == (13200, 10200)
        assert c_mime in ("image/jpeg", "image/png") and len(c_bytes) == len(orig_bytes)
