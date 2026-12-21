"""Unit tests for input-scale normalization helpers (NN-only and OCR text-height pass)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.common.scale import override_params, param
from backend.ocr.extract import (
    _domain_median_box_height,
    _merge_upscale_items,
    _text_norm_scale,
)
from backend.vision_model.scale_norm import (
    detect_scale_normalized,
    detector_input_rescale,
    nn_norm_factor,
    probe_symbol_span,
    rescale_result,
)
from backend.vision_model.schema import (
    VisionDetection,
    VisionJunction,
    VisionKeypoint,
    VisionResult,
)


def _box(x: float, y: float, w: float, h: float):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_nn_norm_factor_deadband_and_clamp():
    with override_params(
        {
            "nn_norm_target_px": 50.0,
            "nn_norm_deadband": 0.15,
            "nn_norm_min_factor": 0.5,
            "nn_norm_max_factor": 2.5,
        }
    ):
        assert nn_norm_factor(None) == (1.0, False)
        assert nn_norm_factor(50.0) == (1.0, False)
        f, applied = nn_norm_factor(45.0)
        assert not applied and f == pytest.approx(50.0 / 45.0)
        f, applied = nn_norm_factor(25.0)
        assert applied and f == pytest.approx(2.0)
        f, applied = nn_norm_factor(10.0)
        assert applied and f == pytest.approx(2.5)
        f, applied = nn_norm_factor(200.0)
        assert applied and f == pytest.approx(0.5)


def test_rescale_result_and_detector_input_rescale():
    det = VisionDetection(
        class_id=0,
        comp_type="res",
        bbox=(20, 40, 60, 20),
        cx=50.0,
        cy=50.0,
        confidence=0.9,
        keypoints=[VisionKeypoint("1", 20.0, 50.0, 0.9), VisionKeypoint("2", 80.0, 50.0, 0.9)],
    )
    res = VisionResult(
        detections=[det],
        junctions=[VisionJunction(20.0, 50.0, 0.8, (18, 48, 4, 4))],
        image_width=200,
        image_height=100,
    )
    mapped = rescale_result(res, 0.5, 100, 50)
    assert mapped.image_width == 100 and mapped.image_height == 50
    assert mapped.detections[0].bbox == (10, 20, 30, 10)
    assert mapped.detections[0].keypoints[1].x == pytest.approx(40.0)
    assert mapped.junctions[0].x == pytest.approx(10.0)

    seen_shapes = []

    def _run(img: np.ndarray) -> VisionResult:
        seen_shapes.append(img.shape[:2])
        return VisionResult(detections=[det], image_width=img.shape[1], image_height=img.shape[0])

    img = np.zeros((200, 200), dtype=np.uint8)
    with override_params({"nn_norm_enabled": False}), detector_input_rescale(0.5):
        out = detect_scale_normalized(img, _run)
    assert seen_shapes == [(100, 100)]
    assert out is not None and out.detections[0].bbox == (40, 80, 120, 40)


def test_probe_symbol_span_strict_and_relaxed():
    mk = lambda ct, span, conf=0.8: VisionDetection(0, ct, (0, 0, span, 10), span / 2, 5.0, conf)  # noqa: E731
    assert probe_symbol_span(VisionResult(detections=[mk("res", 40), mk("cap", 50)])) is None
    assert probe_symbol_span(VisionResult(detections=[mk("res", 40), mk("cap", 50), mk("diode", 60)])) == 50.0
    # Strict rejects low conf; relaxed uses npn/ind/gnd when >= 3
    res = VisionResult(detections=[mk("npn", 60), mk("ind", 40), mk("gnd", 30)])
    assert probe_symbol_span(res) == 40.0


def test_domain_median_box_height_filters_noise_and_prose():
    noise = [(_box(0, 0, 15, 14), "X", 0.9, "H", {}) for _ in range(10)]
    prose = [(_box(0, 0, 100, 12), "R101", 0.95, "H", {"is_prose": True}) for _ in range(10)]
    assert _domain_median_box_height(noise + prose) is None

    # Mix of horizontal and vertical domain tokens (short side = 24..30)
    dom = [(_box(0, 0, 50, 24), "R101", 0.9, "H", {}) for _ in range(4)]
    dom += [(_box(0, 0, 26, 60), "4.7K", 0.9, "V", {}) for _ in range(4)]
    dom += [(_box(0, 0, 15, 12), "?", 0.95, "H", {}) for _ in range(20)]  # noise ignored
    dom += [(_box(0, 0, 50, 10), "C1", 0.4, "H", {}) for _ in range(10)]  # low-conf ignored
    assert _domain_median_box_height(dom) == pytest.approx(25.0)


def test_text_norm_scale_bounds():
    with override_params(
        {
            "ocr_norm_target_px": 38.0,
            "ocr_norm_lo_ratio": 0.8,
            "ocr_norm_hi_ratio": 99.0,
            "ocr_norm_min_factor": 0.5,
            "ocr_norm_max_factor": 2.5,
        }
    ):
        assert _text_norm_scale(0.0) is None
        assert _text_norm_scale(32.0) is None  # >= 30.4
        assert _text_norm_scale(50.0) is None  # hi_ratio 99 -> no downscale
        assert _text_norm_scale(26.0) == pytest.approx(38.0 / 26.0)
        assert _text_norm_scale(10.0) == pytest.approx(2.5)


def test_merge_upscale_items_domain_and_coil_guards():
    native = [
        (_box(10, 10, 40, 24), "0000", 0.9, "V", {"det_conf": 0.8}),  # coil gibberish
        (_box(100, 10, 40, 24), "6147", 0.7, "H", {"det_conf": 0.8}),  # misread refdes
    ]
    up_scale = 2.0
    up = [
        (_box(20, 20, 80, 48), "30", 0.95, "V", {"det_conf": 0.9}),  # tries to overwrite coil
        (_box(200, 20, 80, 48), "C147", 0.9, "H", {"det_conf": 0.9}),  # upgrades non-domain -> domain
        (_box(400, 20, 30, 30), "W", 0.95, "H", {"det_conf": 0.9}),  # new non-domain -> rejected
        (_box(500, 20, 80, 48), "R99", 0.5, "H", {"det_conf": 0.9}),  # new low-score domain -> rejected
        (_box(600, 20, 80, 48), "R99", 0.85, "H", {"det_conf": 0.7}),  # new confident domain -> kept
    ]
    merged = _merge_upscale_items(native, up, up_scale, skip_coil_native=True, domain_new_only=True)
    texts = [it[1] for it in merged]
    assert "0000" in texts and "30" not in texts
    assert "C147" in texts and "6147" not in texts
    assert "W" not in texts
    assert texts.count("R99") == 1


def test_default_flags_match_ship_decision():
    assert param("ocr_norm_enabled") is True
    assert param("ocr_norm_target_px") == 38.0
    assert param("symbol_norm_enabled") is False
    assert param("symbol_norm_nn_native") is False
    assert param("nn_norm_enabled") is False
