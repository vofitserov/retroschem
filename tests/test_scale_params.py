"""Unit tests for backend.common.scale (ScaleContext / ScaleParams) and backend.common.color."""

from __future__ import annotations

import json

import numpy as np
import pytest

from backend.common import color, scale
from backend.common.scale import (
    PARAMS_PATH,
    ScaleContext,
    area,
    current_scale,
    override_params,
    param,
    propagate,
    px,
    registry,
    scaled,
    update_scale,
    use_scale,
)


def test_json_loads_and_is_complete():
    data = json.loads(PARAMS_PATH.read_text())
    reg = registry()
    assert set(data["params"]) == set(reg.specs)
    for name, spec in reg.specs.items():
        assert spec.description, name
        assert spec.group in reg.groups, name
        if spec.kind == "alpha":
            assert spec.default == 0.0, f"{name} must ship as 0.0 (bit-identical)"
    # every scaled group has an alpha
    for g, gdef in reg.groups.items():
        if gdef.get("basis"):
            assert f"alpha_{g}" in reg.specs


def test_identity_at_alpha_zero():
    ctx = ScaleContext(stroke_w=4.8, symbol_px=96.0, text_h=40.0)
    with use_scale(ctx):
        for name, spec in registry().specs.items():
            if spec.kind in ("px", "area"):
                v = px(name)
                assert v == spec.default and type(v) is type(spec.default), name
        assert scaled(80, "trace") == 80 and type(scaled(80, "trace")) is int
        assert area(14, "ic_text") == 14


def test_scaling_at_alpha_one_with_2x_stroke():
    ref = param("ref_stroke_w")
    with use_scale(ScaleContext(stroke_w=2.0 * ref)):
        with override_params({"alpha_trace": 1.0}):
            assert px("trace_hairline_max_len") == pytest.approx(160.0)
            assert px("trace_match_r_floor") == pytest.approx(24.0)
            # multipliers / confidences are never scaled
            assert px("trace_min_run_k") == param("trace_min_run_k") == 3.6
            assert param("xing_c_conf_hi") == 0.88
            # other groups untouched
            assert px("ports_min_r_interior") == 9.0
        with override_params({"alpha_trace": 0.5}):
            assert px("trace_hairline_max_len") == pytest.approx(80.0 * 2.0 ** 0.5)


def test_area_power_two():
    ref = param("ref_stroke_w")
    with use_scale(ScaleContext(stroke_w=2.0 * ref)):
        with override_params({"alpha_text_rm": 1.0}):
            assert px("text_rm_min_box_area") == pytest.approx(320.0)  # kind=area -> 4x
            assert area(100.0, "text_rm") == pytest.approx(400.0)
            assert scaled(100.0, "text_rm", power=2) == pytest.approx(400.0)
            assert px(100.0, "text_rm") == pytest.approx(200.0)


def test_symbol_and_text_bases():
    with use_scale(ScaleContext(symbol_px=2.0 * param("ref_symbol_px"), text_h=3.0 * param("ref_text_h"))):
        with override_params({"alpha_ic": 1.0, "alpha_ic_text": 1.0, "alpha_ports": 1.0}):
            assert px("ic_min_box_w") == pytest.approx(56.0)
            assert px("ports_min_r_edge") == pytest.approx(17.0)
            assert px("ic_glyph_max_h") == pytest.approx(102.0)
            assert px("ic_glyph_min_area") == pytest.approx(14 * 9.0)


def test_unknown_scale_is_identity_even_with_alpha():
    with override_params({"alpha_trace": 1.0}):
        assert px("trace_hairline_max_len") == 80  # no active scope -> ratio 1
        with use_scale(ScaleContext()):
            assert px("trace_hairline_max_len") == 80


def test_override_context_restores():
    before = param("alpha_trace")
    with override_params({"alpha_trace": 0.7, "trace_min_run_cap": 20}):
        assert param("alpha_trace") == 0.7
        assert param("trace_min_run_cap") == 20
        with override_params({"alpha_trace": 0.2}):
            assert param("alpha_trace") == 0.2
            assert param("trace_min_run_cap") == 20
        assert param("alpha_trace") == 0.7
    assert param("alpha_trace") == before == 0.0
    assert param("trace_min_run_cap") == 16
    with pytest.raises(KeyError):
        with override_params({"no_such_param": 1}):
            pass
    try:
        with override_params({"alpha_trace": 1.0}):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert param("alpha_trace") == 0.0


def test_scope_update_and_propagation():
    from concurrent.futures import ThreadPoolExecutor

    update_scale(stroke_w=9.0)  # no active scope: no-op
    assert current_scale().stroke_w is None
    with use_scale():
        update_scale(stroke_w=4.0, symbol_px=None)
        update_scale(symbol_px=80.0)
        assert current_scale().stroke_w == 4.0 and current_scale().symbol_px == 80.0
        with ThreadPoolExecutor(max_workers=2) as pool:
            seen = list(pool.map(propagate(lambda _i: current_scale().symbol_px), range(4)))
        assert seen == [80.0] * 4
    assert current_scale().stroke_w is None


def _rand_bgr(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(64, 80, 3), dtype=np.uint8)


def test_color_presets_and_non_neutral_ink_mask():
    bgr = _rand_bgr()
    b = bgr[:, :, 0].astype(np.int16)
    g = bgr[:, :, 1].astype(np.int16)
    r = bgr[:, :, 2].astype(np.int16)
    gray = (bgr.mean(axis=2)).astype(np.uint8)

    # Generic HSV/chroma non_neutral_ink_mask across sensitivity levels (strict <= default <= loose)
    m_strict = color.non_neutral_ink_mask(bgr, "strict")
    m_default = color.non_neutral_ink_mask(bgr, "default")
    m_loose = color.non_neutral_ink_mask(bgr, "loose")
    assert m_strict.dtype == np.bool_ and m_strict.shape == bgr.shape[:2]
    assert np.all(m_strict <= m_default) and np.all(m_default <= m_loose)

    # Backwards-compatible legacy preset names map cleanly to generic sensitivities
    for name, expected_sens in color.PRESET_TO_SENSITIVITY.items():
        got = color.chromatic_mask(bgr, name)
        want = color.non_neutral_ink_mask(bgr, expected_sens)
        assert got.dtype == np.bool_ and np.array_equal(got, want), name

    dot_got = color.chromatic_mask(bgr, "dot_chromatic", gray=gray)
    dot_want = color.non_neutral_ink_mask(bgr, "strict", gray=gray)
    assert np.array_equal(dot_got, dot_want)
    assert not np.any(dot_got & (gray <= 62))

    # Hue-agnostic: red, pink, blue, green, orange all detected; neutral black/gray/white rejected
    swatches = np.array([
        [30, 30, 210],    # red
        [145, 140, 240],  # pink
        [210, 70, 35],    # blue
        [50, 190, 55],    # green
        [40, 150, 245],   # orange
        [15, 15, 15],     # black
        [140, 140, 140],  # neutral gray
        [250, 250, 250],  # white paper
        [230, 248, 255],  # mild aged cream paper
    ], dtype=np.uint8)
    got_sw = color.non_neutral_ink_mask(swatches, "default")
    assert list(got_sw) == [True, True, True, True, True, False, False, False, False]

    assert np.array_equal(color.dark_ink_mask(bgr), (r < 115) & (g < 115) & (b < 115))
    # (N, 3) pixel lists work too (ocr.preprocess passes foreground pixels)
    fg = bgr.reshape(-1, 3)
    assert np.array_equal(
        color.chromatic_mask(fg, "red_ink_dc_voltage"),
        color.non_neutral_ink_mask(bgr, "strict").reshape(-1),
    )


def test_color_params_are_overridable():
    bgr = _rand_bgr(1)
    base = color.dark_ink_mask(bgr)
    with override_params({"color_dark_ink_max": 40}):
        tighter = color.dark_ink_mask(bgr)
    assert tighter.sum() < base.sum()
    assert np.array_equal(color.dark_ink_mask(bgr), base)


def test_scale_module_exports():
    for n in scale.__all__:
        assert hasattr(scale, n), n


def test_tuned_overlay_disabled_by_default(tmp_path, monkeypatch):
    from backend.common.scale import TUNED_ENV, ScaleParams, load_tuned_overlay

    monkeypatch.delenv(TUNED_ENV, raising=False)
    p = tmp_path / "tuned.json"
    p.write_text(json.dumps({"enabled": False, "params": {"alpha_trace": 0.5}}))
    assert load_tuned_overlay(p) == {}
    assert ScaleParams.load(tuned_path=p).base_values()["alpha_trace"] == 0.0
    monkeypatch.setenv(TUNED_ENV, "1")
    assert load_tuned_overlay(p) == {"alpha_trace": 0.5}
    assert ScaleParams.load(tuned_path=p).base_values()["alpha_trace"] == 0.5
    monkeypatch.delenv(TUNED_ENV)
    p.write_text(json.dumps({"enabled": True, "params": {"alpha_trace": 0.25}}))
    assert ScaleParams.load(tuned_path=p).base_values()["alpha_trace"] == 0.25
    assert load_tuned_overlay(p, force=False) == {}
    p.write_text(json.dumps({"enabled": True, "params": {"bogus": 1}}))
    with pytest.raises(ValueError):
        ScaleParams.load(tuned_path=p)
    assert load_tuned_overlay(tmp_path / "missing.json") == {}


def test_shipped_overlay_inactive():
    # The process registry must equal the JSON defaults unless the overlay is explicitly enabled
    reg = registry()
    if not reg.tuned:
        assert reg.base_values() == reg.defaults()
