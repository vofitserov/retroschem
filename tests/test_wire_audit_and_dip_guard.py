"""
Unit & regression tests for Stage 0 deliverables:
  1. Symmetric DIP sub-pitch stray-pin guard in `backend/vector_decomp/ic_pin_extractor.py`
  2. `EVAL_SUITES["wires"]` registration in `training/pipeline/trainers.py`
  3. Wire audit benchmark & bucket classifier in `tools/wire_audit.py`
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
import pytest

from backend.models import ComponentModel, NetLabelModel, WireModel
from backend.vector_decomp.ic_pin_extractor import _fit_dip_pin_sequence
from backend.vector_decomp.schema import DetectedElement
from backend.vector_decomp.wire_schema import GraphTraceResult
from tools import wire_audit
from training.pipeline.trainers import EVAL_SUITES

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# 1. Symmetric DIP sub-pitch stray-pin guard tests
# ============================================================================

def _make_lead(
    side: str,
    x: float,
    y: float,
    *,
    ocr_pin: int | None = None,
    nn_conf: float = 0.82,
    connected: bool = True,
) -> Dict[str, Any]:
    return {
        "side": side,
        "x": float(x),
        "y": float(y),
        "pin": str(ocr_pin) if ocr_pin is not None else "",
        "ocr_pin": ocr_pin,
        "nn_conf": float(nn_conf),
        "source": "ocr" if ocr_pin is not None else "nn",
        "connected": connected,
    }


def test_symmetric_dip_guard_drops_unnumbered_stray_between_unnumbered_neighbors():
    """Exact brief scenario: 9 top + 8 bottom DIP, unnumbered stray pin between two unnumbered aligned pins."""
    xs = [260.0, 359.0, 446.0, 556.0, 645.9, 753.4, 851.4, 945.8]
    # Top pins 1..8 (neighbors 5 & 6 have ocr_pin=None so consec_ocr cannot fire)
    top_ocr = [1, 2, 3, 4, None, None, 7, 8]
    leads: List[Dict[str, Any]] = [
        _make_lead("T", x, 470.0, ocr_pin=o, nn_conf=0.818)
        for x, o in zip(xs, top_ocr)
    ]
    # Insert stray pin halfway between x=645.9 and x=753.4 with nn_conf=0.4901
    leads.append(_make_lead("T", 694.2, 470.2, ocr_pin=None, nn_conf=0.4901))
    # Bottom pins 16..9 aligned with xs
    bot_ocr = [16, 15, 14, 13, 12, 11, 10, 9]
    for x, o in zip(xs, bot_ocr):
        leads.append(_make_lead("B", x + 1.0, 620.0, ocr_pin=o, nn_conf=0.79))

    _fit_dip_pin_sequence(leads, (200, 470, 800, 150))

    top_out = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    bot_out = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    assert len(leads) == 16
    assert len(top_out) == 8
    assert len(bot_out) == 8
    assert [ld["pin"] for ld in top_out] == [str(k) for k in range(1, 9)]
    assert [ld["pin"] for ld in bot_out] == [str(k) for k in range(16, 8, -1)]
    assert all(abs(ld["x"] - 694.2) > 5.0 for ld in top_out)


def test_symmetric_dip_guard_drops_bogus_duplicate_ocr_stray_pin():
    """Exact pioneer_tr_h01/h02 scenario: stray sub-pitch insert mis-OCR'd as '1' between pins 5 and 6."""
    xs = [260.1, 359.0, 445.8, 556.2, 645.9, 753.4, 851.4, 945.8]
    leads: List[Dict[str, Any]] = [
        _make_lead("T", x, 469.0, ocr_pin=i + 1, nn_conf=0.818)
        for i, x in enumerate(xs)
    ]
    # Bogus stray pin between 5 and 6 with duplicate/impossible ocr_pin=1 and nn_conf=0.4901
    leads.append(_make_lead("T", 694.2, 470.2, ocr_pin=1, nn_conf=0.4901))
    for i, x in enumerate(xs):
        leads.append(_make_lead("B", x - 1.0, 619.5, ocr_pin=16 - i, nn_conf=0.79))

    _fit_dip_pin_sequence(leads, (200, 469, 800, 151))

    top_out = sorted([ld for ld in leads if ld["side"] == "T"], key=lambda d: d["x"])
    bot_out = sorted([ld for ld in leads if ld["side"] == "B"], key=lambda d: d["x"])
    assert len(leads) == 16
    assert [ld["pin"] for ld in top_out] == [str(k) for k in range(1, 9)]
    assert [ld["pin"] for ld in bot_out] == [str(k) for k in range(16, 8, -1)]


def test_symmetric_dip_guard_works_on_vertical_lr_dip():
    """Vertical DIP (L/R opposing sides) with 1 stray pin on R side."""
    ys = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
    leads: List[Dict[str, Any]] = [
        _make_lead("L", 100.0, y, ocr_pin=i + 1, nn_conf=0.83)
        for i, y in enumerate(ys)
    ]
    r_ocr = [12, 11, None, None, 8, 7]
    for y, o in zip(ys, r_ocr):
        leads.append(_make_lead("R", 260.0, y + 2.0, ocr_pin=o, nn_conf=0.82))
    # Stray pin halfway between y=300 and y=400 on R side
    leads.append(_make_lead("R", 260.0, 351.0, ocr_pin=None, nn_conf=0.48))

    _fit_dip_pin_sequence(leads, (100, 80, 160, 550))

    l_out = sorted([ld for ld in leads if ld["side"] == "L"], key=lambda d: d["y"])
    r_out = sorted([ld for ld in leads if ld["side"] == "R"], key=lambda d: d["y"])
    assert len(l_out) == 6 and len(r_out) == 6
    assert [ld["pin"] for ld in r_out] == ["12", "11", "10", "9", "8", "7"]


def test_symmetric_dip_guard_negative_invariants():
    """Guard must NOT drop when conf >= 0.55, opposite pin aligns, or side diff != 1."""
    xs = [100.0, 200.0, 300.0, 400.0, 500.0]

    # Case 1: High confidence insert (nn_conf=0.62 >= 0.55) -> kept
    leads_hi = [_make_lead("T", x, 100.0, ocr_pin=None, nn_conf=0.85) for x in xs]
    leads_hi[0]["ocr_pin"] = 1
    leads_hi.append(_make_lead("T", 250.0, 100.0, ocr_pin=None, nn_conf=0.62))
    leads_hi.extend(_make_lead("B", x, 240.0, ocr_pin=None, nn_conf=0.84) for x in xs)
    _fit_dip_pin_sequence(leads_hi, (80, 100, 450, 140))
    assert len([ld for ld in leads_hi if ld["side"] == "T"]) == 6

    # Case 2: Insert aligns with opposite-side pin -> kept
    leads_opp = [_make_lead("T", x, 100.0, ocr_pin=None, nn_conf=0.85) for x in xs]
    leads_opp[0]["ocr_pin"] = 1
    leads_opp.append(_make_lead("T", 250.0, 100.0, ocr_pin=None, nn_conf=0.48))
    # Opposite side has 5 pins, one shifted right to x=255 (within 0.30*100 of 250!)
    opp_xs = [100.0, 200.0, 255.0, 300.0, 400.0]
    leads_opp.extend(_make_lead("B", x, 240.0, ocr_pin=None, nn_conf=0.84) for x in opp_xs)
    _fit_dip_pin_sequence(leads_opp, (80, 100, 450, 140))
    assert len([ld for ld in leads_opp if ld["side"] == "T"]) == 6

    # Case 3: Equal side counts (abs(na - nb) == 0) -> kept
    leads_eq = [_make_lead("T", x, 100.0, ocr_pin=None, nn_conf=0.85) for x in xs]
    leads_eq.append(_make_lead("T", 250.0, 100.0, ocr_pin=None, nn_conf=0.48))
    leads_eq.extend(_make_lead("B", x, 240.0, ocr_pin=None, nn_conf=0.84) for x in [100.0, 200.0, 300.0, 400.0, 500.0, 600.0])
    _fit_dip_pin_sequence(leads_eq, (80, 100, 550, 140))
    assert len([ld for ld in leads_eq if ld["side"] == "T"]) == 6


def test_pioneer_h02_ha1137_center_has_16_pins():
    """Real tile regression: pioneer_tr_h02_ha1137_center.png HA1137 must have 16 pins (8 top + 8 bottom)."""
    img_p = wire_audit.resolve_path("training/multi_brand_tiles/images/pioneer_tr_h02_ha1137_center.png")
    if not img_p.is_file():
        pytest.skip(f"Shift tile not available at {img_p}")

    res = wire_audit._run_pipeline_on_tile(
        str(img_p),
        tile_id="pioneer_tr_h02_ha1137_center",
        suite="shift",
    )
    ha = res["shift_snapshot"]["ha1137"]
    assert ha["found"] is True
    assert ha["total_pins"] == 16
    assert ha["top_pins"] == [str(k) for k in range(1, 9)]
    assert ha["bottom_pins"] == [str(k) for k in range(9, 17)]
    checks = res["shift_snapshot"]["checks"]
    assert checks["c21_wired_to_q4_pin6_and_gnd"] is True
    assert checks["c22_wired_to_q4_pin7_and_gnd"] is True


# ============================================================================
# 2. EVAL_SUITES["wires"] registration tests
# ============================================================================

def test_eval_suites_wires_registered_and_cli_dry_run():
    assert "wires" in EVAL_SUITES
    assert EVAL_SUITES["wires"]["cmd"] == ["tools/wire_audit.py", "--suite", "all"]

    proc = subprocess.run(
        [sys.executable, "training/cli.py", "eval", "--suite", "wires", "--dry-run"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    assert "tools/wire_audit.py --suite all" in proc.stdout


# ============================================================================
# 3. tools/wire_audit.py unit tests
# ============================================================================

def _px_to_sch_1x(x: float, y: float):
    return (int(round(x)), int(round(y)))


def test_audit_decomposition_classifies_all_buckets_accurately():
    """Verify exact disjoint classification into wired, border_clipped, Bucket A, Bucket B, Bucket C, and NET0xx."""
    img_w, img_h = 400, 400
    no_text_bin = np.zeros((img_h, img_w), dtype=np.uint8)
    # Paint genuine exiting wire ink to the right of pin C1 at (264, 240)
    no_text_bin[239:242, 266:290] = 255

    # Components (res R0 has pins at (x, y-32) and (x, y+32); R90 has pins at (x+32, y) and (x-32, y))
    # Let's use horizontal R90 resistors (pins at (x+32, y)='1' and (x-32, y)='2' -> check get_world_pins)
    # Better: use custom_pins on res/ic so pin coords are explicit and exact!
    comps = [
        # 0. Wired resistor (both pins touch wires)
        ComponentModel(
            id="c0", refdes="R1", type="res", x=120, y=100, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -16, "dy": 0, "side": "L", "connected": True},
                {"name": "2", "dx": 16, "dy": 0, "side": "R", "connected": True},
            ],
        ),
        # 1. Border-clipped resistor (pin 1 at x=12 <= 25px, pin 2 wired at x=44)
        ComponentModel(
            id="c1", refdes="R_BDR", type="res", x=28, y=100, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -16, "dy": 0, "side": "L", "connected": True},
                {"name": "2", "dx": 16, "dy": 0, "side": "R", "connected": True},
            ],
        ),
        # 2. Bucket A: pin 1 OPEN on 1-comp net N004; pin 2 NET008-only on 1-comp net N005
        ComponentModel(
            id="c2", refdes="R_BKTA", type="res", x=120, y=200, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -16, "dy": 0, "side": "L", "connected": True},
                {"name": "2", "dx": 16, "dy": 0, "side": "R", "connected": True},
            ],
        ),
        # 3. Bucket B: pin 1 OPEN on multi-comp net N001; pin 2 OPEN on EXT_R1 net
        ComponentModel(
            id="c3", refdes="R_BKTB", type="res", x=240, y=160, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -16, "dy": 0, "side": "L", "connected": True},
                {"name": "2", "dx": 16, "dy": 0, "side": "R", "connected": True},
            ],
        ),
        # 4. Bucket C: pin 1 (264, 240) has exit ink in no_text_bin; pin 2 (232, 240) has NO ink
        ComponentModel(
            id="c4", refdes="R_BKTC", type="res", x=248, y=240, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": 16, "dy": 0, "side": "R", "connected": True},
                {"name": "2", "dx": -16, "dy": 0, "side": "L", "connected": True},
            ],
        ),
        # 5. IC with 1 intentional NC pin (connected=False) and 1 GND-labeled pin (connected via real label "0")
        ComponentModel(
            id="c5", refdes="U1", type="ic", x=160, y=320, rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -16, "dy": 0, "side": "L", "connected": False},
                {"name": "2", "dx": 16, "dy": 0, "side": "R", "connected": True},
            ],
        ),
        # 6. ext_port (must be skipped entirely)
        ComponentModel(id="c6", refdes="P1", type="ext_port", x=300, y=300, rotation="R0"),
    ]

    els = [
        DetectedElement(id="el0", comp_type="res", cx=120, cy=100, bbox=(104, 92, 32, 16), ports=[
            {"name": "p0", "x": 104, "y": 100, "side": "L"},
            {"name": "p1", "x": 136, "y": 100, "side": "R"},
        ]),
        DetectedElement(id="el1", comp_type="res", cx=28, cy=100, bbox=(12, 92, 32, 16), ports=[
            {"name": "p0", "x": 12, "y": 100, "side": "L"},
            {"name": "p1", "x": 44, "y": 100, "side": "R"},
        ]),
        DetectedElement(id="el2", comp_type="res", cx=120, cy=200, bbox=(104, 192, 32, 16), ports=[
            {"name": "p0", "x": 104, "y": 200, "side": "L"},
            {"name": "p1", "x": 136, "y": 200, "side": "R"},
        ]),
        DetectedElement(id="el3", comp_type="res", cx=240, cy=160, bbox=(224, 152, 32, 16), ports=[
            {"name": "p0", "x": 224, "y": 160, "side": "L"},
            {"name": "p1", "x": 256, "y": 160, "side": "R"},
        ]),
        DetectedElement(id="el4", comp_type="res", cx=248, cy=240, bbox=(232, 232, 32, 16), ports=[
            {"name": "p0", "x": 264, "y": 240, "side": "R"},
            {"name": "p1", "x": 232, "y": 240, "side": "L"},
        ]),
        DetectedElement(
            id="el5", comp_type="ic", cx=160, cy=320, bbox=(144, 304, 32, 32),
            ports=[
                {"name": "pin1", "x": 144, "y": 320, "side": "L"},
                {"name": "pin2", "x": 176, "y": 320, "side": "R"},
            ],
            annotations={"ic_pins": [
                {"pin": "1", "x": 144, "y": 320, "side": "L", "connected": False},
                {"pin": "2", "x": 176, "y": 320, "side": "R", "connected": True},
            ]},
        ),
        DetectedElement(id="el6", comp_type="ext_port", cx=300, cy=300, bbox=(292, 292, 16, 16), ports=[
            {"name": "pin", "x": 300, "y": 300, "side": "R"},
        ]),
    ]

    wires = [
        # Wire connecting R_BDR.2 (44, 100) -> R1.1 (104, 100)
        WireModel(id="w1", x1=44, y1=100, x2=104, y2=100),
        # Wire touching R1.2 (136, 100)
        WireModel(id="w2", x1=136, y1=100, x2=180, y2=100),
    ]
    labels = [
        # Synthetic NET008 placed on R_BKTA.2 (136, 200) -> NET0xx-only pin!
        NetLabelModel(id="l1", name="NET008", x=136, y=200),
        # Real GND label on U1.2 (176, 320) -> wired via real label!
        NetLabelModel(id="l2", name="0", x=176, y=320),
    ]
    trace_result = GraphTraceResult(
        element_pin_nets={
            "el0": {"p0": "N001", "p1": "N002"},
            "el1": {"p0": "N010", "p1": "N001"},
            "el2": {"p0": "N004", "p1": "N005"},
            "el3": {"p0": "N001", "p1": "EXT_R1"},
            "el4": {},
            "el5": {"pin2": "0"},
        },
        net_to_comp_indices={
            "N001": {0, 1, 3},
            "N002": {0, 3},
            "N004": {2},
            "N005": {2},
            "N010": {1},
            "EXT_R1": {3},
            "0": {5},
        },
        flag_to_net={0: "EXT_R1"},
    )

    res = wire_audit.audit_decomposition(
        tile_id="synthetic_tile",
        suite="eval20",
        image_path="/tmp/synthetic_tile.png",
        img_w=img_w,
        img_h=img_h,
        components=comps,
        comp_elements=els,
        wires=wires,
        junctions=[],
        labels=labels,
        trace_result=trace_result,
        no_text_binary=no_text_bin,
        px_to_sch=_px_to_sch_1x,
        grid_scale=1.0,
        offset_x=0.0,
        offset_y=0.0,
    )

    # 11 audited pins (12 total on non-ext_port comps minus 1 NC pin on U1.1):
    #   wired: R1.1, R1.2, R_BDR.2, U1.2 -> 4
    #   border_clipped: R_BDR.1 -> 1
    #   bucket_a: R_BKTA.1 (OPEN), R_BKTA.2 (NET008-only) -> 2
    #   bucket_b: R_BKTB.1 (N001 multi-comp), R_BKTB.2 (EXT_R1) -> 2
    #   bucket_c: R_BKTC.1 (with ink), R_BKTC.2 (no ink) -> 2
    assert res["total_audited_pins"] == 11
    assert res["nc_pins"] == 1
    assert res["wired_pins"] == 4
    assert res["border_clipped"] == 1
    assert res["bucket_a_broken_stub"] == 2
    assert res["bucket_b_grid_dropped"] == 2
    assert res["bucket_c_prober_miss"] == 2
    assert res["bucket_c_with_exit_ink"] == 1
    assert res["bucket_c_no_exit_ink"] == 1
    assert res["interior_unwired"] == 6
    assert res["open_interior"] == 5
    assert res["netxxx_only_interior"] == 1
    assert res["netxxx_labels"] == 1
    assert res["interior_unwired"] == (
        res["bucket_a_broken_stub"] + res["bucket_b_grid_dropped"] + res["bucket_c_prober_miss"]
    )
    assert res["interior_unwired"] == res["open_interior"] + res["netxxx_only_interior"]

    # Overlay rendering smoke test
    bg = np.full((img_h, img_w, 3), 255, dtype=np.uint8)
    ov = wire_audit.render_audit_overlay(
        orig_bgr=bg,
        orig_gray=None,
        wires=wires,
        comp_elements=els,
        components=comps,
        grid_scale=1.0,
        offset_x=0.0,
        offset_y=0.0,
        audit_result=res,
    )
    assert ov.shape == (img_h + 34, img_w, 3)
    assert ov.dtype == np.uint8


def test_shift_consistency_aggregator_and_suite_discovery():
    def _mock_tile(tid: str, ok: bool) -> Dict[str, Any]:
        return {
            "tile_id": tid,
            "interior_unwired": 0 if ok else 2,
            "netxxx_labels": 0 if ok else 1,
            "shift_snapshot": {
                "ha1137": {"total_pins": 16, "top_pins": [str(k) for k in range(1, 9)]},
                "checks": {
                    "ha1137_16pin_top8_wired": ok,
                    "l3_pin1_wired": ok,
                    "l3_pin1_to_q4_pin8": ok,
                    "c21_wired_to_q4_pin6_and_gnd": True,
                    "c22_wired_to_q4_pin7_and_gnd": True,
                    "all_ok": ok,
                },
            },
        }

    sc_fail = wire_audit.evaluate_shift_consistency([
        _mock_tile("h01", True),
        _mock_tile("h02", False),
        _mock_tile("h03", True),
        _mock_tile("ov_01", True),
    ])
    assert sc_fail["all_consistent"] is False
    assert sc_fail["tiles_passing"] == 3
    assert sc_fail["l3_pin1_to_q4_pin8_count"] == 3

    sc_pass = wire_audit.evaluate_shift_consistency([
        _mock_tile("h01", True),
        _mock_tile("h02", True),
        _mock_tile("h03", True),
        _mock_tile("ov_01", True),
    ])
    assert sc_pass["all_consistent"] is True
    assert sc_pass["tiles_passing"] == 4

    # CLI parser accepts all required flags
    args = wire_audit.build_parser().parse_args([
        "--suite", "shift",
        "--json", "/tmp/out.json",
        "--save-overlays", "/tmp/ov",
        "--tracer", "v2",
        "--router", "v2",
        "--workers", "2",
    ])
    assert args.suite == "shift"
    assert args.json_out == "/tmp/out.json"
    assert args.save_overlays == "/tmp/ov"
    assert args.tracer == "v2"
    assert args.router == "v2"
    assert args.workers == 2

    # Suite discovery counts (when data root is available)
    if wire_audit.resolve_path(wire_audit.DEFAULT_MANIFEST).is_file():
        assert len(wire_audit.discover_suite_tiles("eval20")) == 20
        assert len(wire_audit.discover_suite_tiles("hires")) == 16
        assert len(wire_audit.discover_suite_tiles("shift")) == 4
        assert len(wire_audit.discover_suite_tiles("all")) == 40
