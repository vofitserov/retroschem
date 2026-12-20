"""
Offline-safe unit tests for `backend.self_improve.gemini_layout_evaluator` and
`training.run_self_improve_layout_loop`.

Tests cover:
  - High-clarity side-by-side PNG rendering across all component types (including
    custom DIP ICs, triangular op-amps with numbered pins, 2-pin & 3-pin crystals,
    external ports, grounds, net labels, wires, junctions, and unconnected pin markers)
  - Structured schematic summary generation
  - Strict Pydantic JSON schema validation & retry/thinking fallback
  - Parallel ThreadPool batch evaluation with resumable JSONL persistence
  - Aggregate scoring, error taxonomy breakdown, and iteration delta comparison
  - Orchestrator manifest loading & end-to-end iteration runner (`summary.json` + `report.md`)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
from PIL import Image
from pydantic import ValidationError
import pytest

from backend.models import (
    ComponentModel,
    JunctionModel,
    NetLabelModel,
    SchematicModel,
    WireModel,
)
from backend.self_improve.gemini_layout_evaluator import (
    LayoutEvalResult,
    _call_gemini_eval_structured,
    aggregate_eval_results,
    compare_eval_summaries,
    evaluate_batch_with_gemini,
    evaluate_layout_with_gemini,
    format_eval_report_markdown,
    render_layout_comparison_png,
    summarize_schematic_for_eval,
)
from training.run_self_improve_layout_loop import (
    TileSpec,
    load_tiles_from_manifest,
    run_layout_eval_iteration,
)


def _make_dummy_scan_bgr(width: int = 800, height: int = 640) -> np.ndarray:
    img = np.full((height, width, 3), 250, dtype=np.uint8)
    # Draw crisp dark schematic-like border & cross lines
    img[60:64, 80:720] = 20
    img[60:560, 120:124] = 20
    img[220:360, 260:460] = 240
    img[220:224, 260:460] = 15
    img[356:360, 260:460] = 15
    img[220:360, 260:264] = 15
    img[220:360, 456:460] = 15
    return img


def _make_full_component_schematic() -> SchematicModel:
    """Build a schematic exercising every supported symbol including ICs, op-amps, and 2/3-pin crystals."""
    comps: List[ComponentModel] = [
        ComponentModel(id="c1", refdes="R101", type="res", value="10k", x=96, y=80, rotation="R0"),
        ComponentModel(id="c2", refdes="VR101", type="varres", value="50k", x=192, y=80, rotation="R0"),
        ComponentModel(id="c3", refdes="C101", type="cap", value="0.01", x=288, y=96, rotation="R90"),
        ComponentModel(id="c4", refdes="C102", type="polcap", value="47/16", x=368, y=96, rotation="R0"),
        ComponentModel(id="c5", refdes="VC101", type="varcap", value="30p", x=448, y=96, rotation="R0"),
        ComponentModel(id="c6", refdes="L101", type="ind", value="10m", x=528, y=80, rotation="R0"),
        ComponentModel(id="c7", refdes="L102", type="ind_tapped", value="4.7m", x=608, y=80, rotation="R0"),
        ComponentModel(id="c8", refdes="T101", type="transformer", value="IF", x=704, y=80, rotation="R0", annotations={"winding_count": 3}),
        ComponentModel(id="c9", refdes="D101", type="diode", value="1S2473", x=96, y=224, rotation="R0"),
        ComponentModel(id="c10", refdes="ZD101", type="zener", value="WZ-130", x=176, y=224, rotation="R0"),
        ComponentModel(id="c11", refdes="Q101", type="npn", part_number="2SC1815", value="2SC1815", x=256, y=224, rotation="R0"),
        ComponentModel(id="c12", refdes="Q102", type="pnp", part_number="2SA1015", value="2SA1015", x=368, y=224, rotation="R0"),
        ComponentModel(id="c13", refdes="Q103", type="njf", part_number="2SK61", value="2SK61", x=480, y=224, rotation="R0"),
        ComponentModel(id="c14", refdes="Q104", type="pjf", part_number="2SJ44", value="2SJ44", x=576, y=224, rotation="R0"),
        ComponentModel(id="c15", refdes="M1", type="nmos", value="2N7000", x=672, y=224, rotation="R0"),
        ComponentModel(id="c16", refdes="M2", type="pmos", value="BS250", x=768, y=224, rotation="R0"),
        # Custom multi-pin DIP IC with NC pin
        ComponentModel(
            id="c17",
            refdes="IC101",
            type="ic",
            part_number="HA11211",
            value="HA11211",
            x=240,
            y=432,
            rotation="R0",
            custom_bbox=[-96, -48, 96, 48],
            custom_pins=[
                {"name": "1", "dx": -64, "dy": -48, "order": 1, "side": "T", "connected": True},
                {"name": "2", "dx": 0, "dy": -48, "order": 2, "side": "T", "connected": True},
                {"name": "3", "dx": 64, "dy": -48, "order": 3, "side": "T", "connected": False},
                {"name": "4", "dx": -64, "dy": 48, "order": 4, "side": "B", "connected": True},
                {"name": "5", "dx": 64, "dy": 48, "order": 5, "side": "B", "connected": True},
            ],
            annotations={"ic_pin_source": "nn"},
        ),
        # Custom multi-pin triangular op-amp
        ComponentModel(
            id="c18",
            refdes="Q401",
            type="opamp2",
            part_number="RC4558P-L",
            value="RC4558P-L",
            x=560,
            y=432,
            rotation="R0",
            custom_bbox=[-96, -64, 96, 64],
            custom_pins=[
                {"name": "2", "dx": -96, "dy": -32, "order": 1, "side": "L", "connected": True},
                {"name": "3", "dx": -96, "dy": 32, "order": 2, "side": "L", "connected": True},
                {"name": "8", "dx": -16, "dy": -64, "order": 3, "side": "T", "connected": True},
                {"name": "4", "dx": -16, "dy": 64, "order": 4, "side": "B", "connected": True},
                {"name": "1", "dx": 96, "dy": 0, "order": 5, "side": "R", "connected": True},
            ],
            annotations={"apex_dir": "R", "ic_pin_source": "nn"},
        ),
        # 2-pin quartz crystal (T103 style, custom pins)
        ComponentModel(
            id="c19",
            refdes="T103",
            type="crystal",
            value="455K",
            x=160,
            y=576,
            rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -32, "dy": 0, "order": 1},
                {"name": "2", "dx": 32, "dy": 0, "order": 2},
            ],
            params={"terminals": 2},
        ),
        # 3-pin ceramic crystal filter (Z101 10.7MM style, custom pins)
        ComponentModel(
            id="c20",
            refdes="Z101",
            type="crystal",
            value="10.7MM",
            x=320,
            y=576,
            rotation="R0",
            custom_pins=[
                {"name": "1", "dx": -24, "dy": -24, "order": 1},
                {"name": "2", "dx": 24, "dy": -24, "order": 2},
                {"name": "GND", "dx": 0, "dy": 32, "order": 3},
            ],
            params={"terminals": 3},
        ),
        # 3-pin crystal using fallback geometry (no custom_pins)
        ComponentModel(
            id="c21",
            refdes="Z102",
            type="crystal",
            value="10.7MM",
            x=448,
            y=544,
            rotation="R0",
            params={"terminals": 3},
        ),
        ComponentModel(id="c22", refdes="ANT1", type="antenna", value="", x=576, y=544, rotation="R0"),
        ComponentModel(id="c23", refdes="P1", type="ext_port", value="IN", x=48, y=96, rotation="R0"),
        ComponentModel(id="c24", refdes="V1", type="voltage", value="14V", x=768, y=432, rotation="R0"),
    ]
    wires = [
        WireModel(id="w1", x1=48, y1=96, x2=112, y2=96),
        WireModel(id="w2", x1=112, y1=176, x2=112, y2=224),
        WireModel(id="w3", x1=176, y1=384, x2=176, y2=352),
        WireModel(id="w4", x1=240, y1=384, x2=240, y2=352),
        WireModel(id="w5", x1=176, y1=352, x2=240, y2=352),
        WireModel(id="w6", x1=464, y1=400, x2=416, y2=400),
        WireModel(id="w7", x1=656, y1=432, x2=720, y2=432),
        WireModel(id="w8", x1=320, y1=608, x2=320, y2=640),
        WireModel(id="w9", x1=128, y1=576, x2=96, y2=576),
    ]
    junctions = [JunctionModel(x=176, y=352), JunctionModel(x=112, y=176)]
    labels = [
        NetLabelModel(id="l1", name="0", x=320, y=640),
        NetLabelModel(id="l2", name="+14V", x=544, y=368),
        NetLabelModel(id="l3", name="OUT_L", x=720, y=432),
    ]
    return SchematicModel(
        title="Full Symbol Test",
        sheet_width=920,
        sheet_height=720,
        components=comps,
        wires=wires,
        junctions=junctions,
        labels=labels,
        image_transform={"scale": 1.0, "offset_x": 32.0, "offset_y": 32.0, "img_width": 800.0, "img_height": 640.0},
    )


def _sample_eval_payload(
    *,
    overall: float = 82.0,
    comp: float = 85.0,
    ic_pin: Any = 78.0,
    routing: float = 80.0,
    labeling: float = 84.0,
    missing: List[Dict[str, Any]] | None = None,
    wrong: List[Dict[str, Any]] | None = None,
    ic_errs: List[Dict[str, Any]] | None = None,
    wire_errs: List[Dict[str, Any]] | None = None,
    label_errs: List[Dict[str, Any]] | None = None,
    fixes: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    return {
        "summary": "Good core topology with a missed 3-pin ceramic filter and one IC pin number mismatch.",
        "overall_layout_score": overall,
        "component_accuracy_score": comp,
        "ic_pin_accuracy_score": ic_pin,
        "wire_routing_score": routing,
        "labeling_score": labeling,
        "missing_components": missing
        if missing is not None
        else [{"type": "crystal", "refdes": "Z101", "value": "10.7MM", "region_hint": "upper-center"}],
        "wrong_components": wrong
        if wrong is not None
        else [{"predicted": "cap", "expected": "polcap", "refdes": "C102", "reason": "polarity + missed"}],
        "ic_pin_errors": ic_errs
        if ic_errs is not None
        else [{"ic_refdes": "Q401", "error_type": "wrong_pin_number", "details": "Pin 7 read as 1"}],
        "wire_routing_errors": wire_errs
        if wire_errs is not None
        else [{"error_type": "fake_ext_port_on_dot", "details": "EXT_1 placed on interior junction dot"}],
        "label_errors": label_errs
        if label_errs is not None
        else [{"refdes_pred": "Q40", "refdes_expected": "Q401", "value_pred": "RC4558", "value_expected": "RC4558P-L"}],
        "top_actionable_fixes": fixes
        if fixes is not None
        else [
            {"category": "model", "target": "crystal", "description": "Add 3-pin ceramic filter class to YOLO pose detector."},
            {"category": "algorithm", "target": "external_ports", "description": "Reject interior junction dots as ext_port."},
        ],
    }


# ---------------------------------------------------------------------------
# 1. Renderer & Schematic Summary Tests
# ---------------------------------------------------------------------------

def test_render_layout_comparison_png_all_symbols_and_themes(tmp_path: Path) -> None:
    scan = _make_dummy_scan_bgr()
    sch = _make_full_component_schematic()

    out_light = tmp_path / "comp_light.png"
    png_light = render_layout_comparison_png(
        scan,
        sch,
        tile_id="test_full_symbols",
        output_path=out_light,
        panel_max_dim=900,
        theme="light",
    )
    assert out_light.is_file()
    assert png_light[:8] == b"\x89PNG\r\n\x1a\n"

    with Image.open(io.BytesIO(png_light)) as im:
        w2, h2 = im.size
        assert w2 >= 1100 and h2 >= 450
        arr = np.asarray(im)
        # Verify both Left (original) and Right (generated layout) panels contain real drawn content
        left_half = arr[50:-40, : w2 // 2 - 10]
        right_half = arr[50:-40, w2 // 2 + 10 :]
        assert float(left_half.std()) > 5.0
        assert float(right_half.std()) > 10.0

    # Test 3-panel overlay mode + dict schematic input + dark theme
    png_dark_ov = render_layout_comparison_png(
        scan,
        sch.model_dump(),
        tile_id="test_dark_overlay",
        panel_max_dim=900,
        theme="dark",
        include_overlay=True,
    )
    with Image.open(io.BytesIO(png_dark_ov)) as im3:
        w3, h3 = im3.size
        assert w3 > int(w2 * 1.45)
        assert h3 == h2


def test_summarize_schematic_for_eval_includes_ic_pins_and_crystals() -> None:
    sch = _make_full_component_schematic()
    text, stats = summarize_schematic_for_eval(sch, meta={"orig_width": 800, "orig_height": 640, "ocr_tokens_detected": 42})

    assert stats["components"] == len(sch.components)
    assert stats["ics"] == 1
    assert stats["opamps"] == 1
    assert stats["crystals"] == 3
    assert stats["ext_ports"] == 1
    assert "IC101 [ic]" in text
    assert "3(T):" in text and "[NC]" in text
    assert "Q401 [opamp2]" in text and "apex=R" in text
    assert "T103 [crystal 2-pin]" in text
    assert "Z101 [crystal 3-pin]" in text
    assert "NET CONNECTIONS:" in text


# ---------------------------------------------------------------------------
# 2. Schema Validation, Single Evaluation & Retry Logic Tests
# ---------------------------------------------------------------------------

def test_layout_eval_result_schema_validation() -> None:
    # Valid payload with null ic_pin_accuracy_score (tile without ICs)
    ok_no_ic = _sample_eval_payload(ic_pin=None, ic_errs=[])
    parsed = LayoutEvalResult.model_validate(ok_no_ic)
    assert parsed.ic_pin_accuracy_score is None
    assert parsed.overall_layout_score == 82.0
    assert parsed.wire_routing_errors[0].error_type == "fake_ext_port_on_dot"

    # Out-of-bounds score rejected
    bad_score = _sample_eval_payload(overall=105.0)
    with pytest.raises(ValidationError):
        LayoutEvalResult.model_validate(bad_score)

    # Invalid error_type enum rejected
    bad_wire_enum = _sample_eval_payload(wire_errs=[{"error_type": "totally_invalid", "details": "x"}])
    with pytest.raises(ValidationError):
        LayoutEvalResult.model_validate(bad_wire_enum)


def test_evaluate_layout_with_gemini_mocked_and_error_handling(tmp_path: Path) -> None:
    scan = _make_dummy_scan_bgr()
    sch = _make_full_component_schematic()
    seen_prompts: List[str] = []

    def _mock_eval(png_bytes: bytes, prompt_text: str) -> str:
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        seen_prompts.append(prompt_text)
        return json.dumps(_sample_eval_payload(overall=88.5))

    png_path = tmp_path / "pair.png"
    res = evaluate_layout_with_gemini(
        scan,
        sch,
        tile_id="toshiba_tr_ov_11",
        brand="toshiba",
        stage="fm_if",
        comparison_png_path=png_path,
        eval_fn=_mock_eval,
    )
    assert res["status"] == "ok"
    assert res["overall_layout_score"] == 88.5
    assert res["tile_id"] == "toshiba_tr_ov_11"
    assert res["brand"] == "toshiba"
    assert png_path.is_file()
    assert len(seen_prompts) == 1
    assert "Z101 [crystal 3-pin]" in seen_prompts[0]

    # Error path returns clean status="error" record instead of crashing batch
    def _failing_eval(_png: bytes, _prompt: str) -> Any:
        raise RuntimeError("simulated API timeout")

    err_res = evaluate_layout_with_gemini(scan, sch, tile_id="bad_tile", eval_fn=_failing_eval)
    assert err_res["status"] == "error"
    assert "simulated API timeout" in (err_res["error"] or "")
    assert err_res["overall_layout_score"] is None


def test_call_gemini_structured_retries_and_thinking_fallback() -> None:
    calls: List[Any] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            calls.append(config)
            if len(calls) == 1:
                raise RuntimeError("thinking_config not supported for this endpoint")
            if len(calls) == 2:
                raise RuntimeError("transient 503 unavailable")
            return SimpleNamespace(text=json.dumps(_sample_eval_payload(overall=91.0)))

    fake_client = SimpleNamespace(models=_FakeModels())
    parsed = _call_gemini_eval_structured(
        fake_client,
        "gemini-4-neon",
        "audit prompt",
        b"\x89PNG\r\n\x1a\nfake",
        thinking_level="MEDIUM",
        max_retries=4,
        base_backoff_s=0.001,
    )
    assert parsed.overall_layout_score == 91.0
    assert len(calls) == 3
    # Attempt 1 had thinking_config, attempt 2 dropped it after "thinking" error
    assert getattr(calls[0], "thinking_config", None) is not None
    assert getattr(calls[1], "thinking_config", None) is None


# ---------------------------------------------------------------------------
# 3. Parallel Batch, Resumable JSONL, Aggregation & Delta Comparison Tests
# ---------------------------------------------------------------------------

def test_batch_eval_resumable_jsonl_and_aggregation(tmp_path: Path) -> None:
    scan = _make_dummy_scan_bgr()
    sch = _make_full_component_schematic()
    jsonl_path = tmp_path / "results.jsonl"

    call_counter = {"n": 0}
    payload_by_idx = [
        _sample_eval_payload(overall=70.0, comp=72.0, ic_pin=60.0, routing=74.0, labeling=75.0),
        _sample_eval_payload(
            overall=90.0,
            comp=92.0,
            ic_pin=None,
            routing=88.0,
            labeling=90.0,
            missing=[],
            wrong=[],
            ic_errs=[],
            wire_errs=[{"error_type": "dangling_stub", "details": "C4 pin 2 dangling"}],
            label_errs=[],
        ),
        _sample_eval_payload(overall=80.0, comp=82.0, ic_pin=80.0, routing=78.0, labeling=81.0),
    ]

    def _mock_eval(_png: bytes, prompt: str) -> Dict[str, Any]:
        call_counter["n"] += 1
        # Deterministic lookup by tile index encoded in schematic title isn't needed; pop by call count
        idx = (call_counter["n"] - 1) % len(payload_by_idx)
        return payload_by_idx[idx]

    items = [
        {"tile_id": "toshiba_t1", "brand": "toshiba", "original_image": scan, "schematic": sch},
        {"tile_id": "pioneer_t2", "brand": "pioneer", "original_image": scan, "schematic": sch},
        {"tile_id": "yamaha_t3", "brand": "yamaha", "original_image": scan, "schematic": sch},
    ]

    # Run 1: evaluates all 3 tiles
    out1 = evaluate_batch_with_gemini(items, jsonl_path=jsonl_path, workers=2, eval_fn=_mock_eval)
    assert call_counter["n"] == 3
    assert jsonl_path.is_file()
    summary = out1["summary"]
    assert summary["tiles_total"] == 3
    assert summary["tiles_ok"] == 3
    assert summary["ic_tiles_evaluated"] == 2
    assert summary["mean_overall_score"] == 80.0
    assert summary["mean_ic_pin_score"] == 70.0
    assert summary["mean_routing_score"] == 80.0
    assert summary["error_counts"]["missing_components"] == 2
    assert summary["error_counts"]["wire_routing_errors"] == 3
    assert set(summary["per_brand"].keys()) == {"toshiba", "pioneer", "yamaha"}
    assert len(summary["top_recurring_failure_modes"]) > 0
    assert len(summary["prioritized_fixes"]) > 0

    # Run 2 (resume): 0 new eval calls!
    out2 = evaluate_batch_with_gemini(items, jsonl_path=jsonl_path, workers=2, eval_fn=_mock_eval)
    assert call_counter["n"] == 3
    assert all(r["cached"] is True for r in out2["results"])
    assert out2["summary"]["mean_overall_score"] == 80.0

    # Run 3 (force=True): re-runs all 3 tiles
    out3 = evaluate_batch_with_gemini(items, jsonl_path=jsonl_path, workers=2, force=True, eval_fn=_mock_eval)
    assert call_counter["n"] == 6
    assert all(r["cached"] is False for r in out3["results"])


def test_compare_eval_summaries_and_markdown_report() -> None:
    prev_results = [
        {"tile_id": "t1", "brand": "toshiba", "status": "ok", **_sample_eval_payload(overall=72.0, comp=75.0, ic_pin=65.0, routing=70.0, labeling=76.0)},
        {"tile_id": "t2", "brand": "yamaha", "status": "ok", **_sample_eval_payload(overall=78.0, comp=80.0, ic_pin=75.0, routing=76.0, labeling=80.0)},
    ]
    curr_results = [
        {
            "tile_id": "t1",
            "brand": "toshiba",
            "status": "ok",
            **_sample_eval_payload(
                overall=86.0,
                comp=88.0,
                ic_pin=85.0,
                routing=84.0,
                labeling=87.0,
                missing=[],
                wire_errs=[],
            ),
        },
        {
            "tile_id": "t2",
            "brand": "yamaha",
            "status": "ok",
            **_sample_eval_payload(overall=88.0, comp=90.0, ic_pin=87.0, routing=86.0, labeling=88.0, missing=[]),
        },
    ]

    s_prev = aggregate_eval_results(prev_results)
    s_curr = aggregate_eval_results(curr_results)
    cmp_up = compare_eval_summaries(s_prev, s_curr)
    assert cmp_up["improved"] is True
    assert cmp_up["delta_overall"] == 12.0
    assert cmp_up["delta_ic_pin"] == 16.0
    assert cmp_up["delta_routing"] == 12.0
    assert cmp_up["error_deltas"]["missing_components"] == -2
    assert cmp_up["error_deltas"]["total"] < 0

    cmp_down = compare_eval_summaries(s_curr, s_prev)
    assert cmp_down["improved"] is False
    assert cmp_down["delta_overall"] == -12.0

    md = format_eval_report_markdown("iter1_test", s_curr, curr_results, comparison=cmp_up, compare_label="iter0_baseline")
    assert "# Gemini Layout Evaluation Report — `iter1_test`" in md
    assert "**IMPROVED**" in md
    assert "+12.00" in md
    assert "Prioritized Actionable Fixes" in md


# ---------------------------------------------------------------------------
# 4. Orchestrator Manifest Loader & End-to-End Loop Tests
# ---------------------------------------------------------------------------

def test_load_tiles_from_manifest_supports_multiple_subset_formats(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for name in ("t1.png", "t2.png", "t3.png"):
        Image.fromarray(_make_dummy_scan_bgr(200, 160)).save(img_dir / name)

    manifest = {
        "gemini_eval_subset": ["t1", "t3"],
        "subsets": {"custom_sub": ["t2"]},
        "tiles": [
            {"tile_id": "t1", "brand": "toshiba", "split": "val", "image_path": "images/t1.png"},
            {"tile_id": "t2", "brand": "pioneer", "split": "train", "image_path": "images/t2.png", "flag_sub": True},
            {"tile_id": "t3", "brand": "yamaha", "split": "val", "image_path": "images/t3.png"},
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    s_gem = load_tiles_from_manifest(mpath, subset="gemini_eval_subset")
    assert [t.tile_id for t in s_gem] == ["t1", "t3"]

    s_cust = load_tiles_from_manifest(mpath, subset="custom_sub")
    assert [t.tile_id for t in s_cust] == ["t2"]

    s_flag = load_tiles_from_manifest(mpath, subset="flag_sub")
    assert [t.tile_id for t in s_flag] == ["t2"]

    s_val = load_tiles_from_manifest(mpath, subset="val")
    assert [t.tile_id for t in s_val] == ["t1", "t3"]


def test_run_layout_eval_iteration_end_to_end_with_delta(tmp_path: Path) -> None:
    img_a = tmp_path / "toshiba_tile_a.png"
    img_b = tmp_path / "yamaha_tile_b.png"
    Image.fromarray(_make_dummy_scan_bgr(320, 240)).save(img_a)
    Image.fromarray(_make_dummy_scan_bgr(320, 240)).save(img_b)

    specs = [
        TileSpec(tile_id="toshiba_tile_a", image_path=img_a, brand="toshiba", stage="tone"),
        TileSpec(tile_id="yamaha_tile_b", image_path=img_b, brand="yamaha", stage="driver"),
    ]
    sch = _make_full_component_schematic()

    def _fake_extract(_raw: bytes, _fname: str) -> Dict[str, Any]:
        return {"schematic": sch, "meta": {"orig_width": 320, "orig_height": 240, "ocr_tokens_detected": 10}}

    iter0_dir = tmp_path / "iter0_baseline"
    iter0 = run_layout_eval_iteration(
        specs,
        iteration="iter0_baseline",
        out_dir=iter0_dir,
        workers=2,
        extractor_fn=_fake_extract,
        eval_fn=lambda _png, _p: _sample_eval_payload(overall=74.0, ic_pin=68.0, routing=72.0),
        verbose=False,
    )
    assert (iter0_dir / "summary.json").is_file()
    assert (iter0_dir / "report.md").is_file()
    assert (iter0_dir / "results.jsonl").is_file()
    assert (iter0_dir / "comparisons" / "toshiba_tile_a.png").is_file()
    assert (iter0_dir / "comparisons" / "yamaha_tile_b.png").is_file()
    assert iter0["summary"]["mean_overall_score"] == 74.0

    iter1_dir = tmp_path / "iter1_improved"
    iter1 = run_layout_eval_iteration(
        specs,
        iteration="iter1_improved",
        out_dir=iter1_dir,
        compare_path=iter0_dir / "summary.json",
        workers=2,
        extractor_fn=_fake_extract,
        eval_fn=lambda _png, _p: _sample_eval_payload(overall=89.0, ic_pin=86.0, routing=88.0, missing=[]),
        verbose=False,
    )
    assert iter1["comparison"]["improved"] is True
    assert iter1["comparison"]["delta_overall"] == 15.0
    assert iter1["comparison"]["delta_ic_pin"] == 18.0
    assert iter1["comparison"]["delta_routing"] == 16.0
    assert "IMPROVED" in (iter1_dir / "report.md").read_text(encoding="utf-8")
