"""Unit tests for backend.recognition.core (config, frames, types, context, DAG rules)."""

from __future__ import annotations

import ast
from dataclasses import FrozenInstanceError
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import pytest

from backend.models import CVOptions, SchematicModel
import backend.recognition as recognition_pkg
from backend.recognition.core import (
    CoilInfo,
    CoordFrames,
    DegradationEvent,
    Element,
    IcInfo,
    Junction,
    LabelInfo,
    Pin,
    PipelineConfig,
    PolarityInfo,
    RecognitionResult,
    SheetState,
    StageContext,
    StageDegradationError,
    TileFrame,
    TileMasks,
    TileResult,
    TileSpec,
    VerifierFlags,
)
from backend.vector_decomp.schema import AnnotatedTextToken, DetectedElement, VectorGraph


# ---------------------------------------------------------------------------
# 1. Config parsing, env overrides, validation, immutability, meta dump
# ---------------------------------------------------------------------------


class TestConfig:
    def test_defaults_and_constants(self) -> None:
        cfg = PipelineConfig.from_options(env={})
        assert cfg.threshold_offset == 12
        assert cfg.denoise_strength == 1
        assert cfg.min_wire_length == 22
        assert cfg.gap_bridge == 6
        assert cfg.auto_deskew is True
        assert cfg.enable_ocr is True
        assert cfg.use_vision_model is True
        assert cfg.grid_scale == 1.0
        assert cfg.crop_x is None
        assert cfg.normalize_symbol_scale is None
        assert cfg.unified_tiling is True

        assert cfg.wire_field_mode == "auto"
        assert cfg.neural_outlines_mode == "auto"
        assert cfg.tile_min_px == 1024
        assert cfg.tile_max_px == 1344
        assert cfg.tiled_workers == 0
        assert cfg.tiled_ocr_mode == "full"
        assert cfg.strict is False

        assert cfg.large_sheet_min_px == 2200
        assert cfg.grid_offset == 48
        assert cfg.grid_step == 16
        assert cfg.ref_sym_px == 80.0
        assert cfg.tile_overlap == pytest.approx(0.28)

        assert cfg.verifiers == VerifierFlags(
            diode_pixel=True,
            polcap_plus=True,
            bjt_polarity_tta=True,
            junction_dot_vs_tee=True,
            ind_tap_sides=True,
            ocr_type_reconcile=True,
        )
        assert cfg.has_crop is False
        assert cfg.wire_field_enabled is True
        assert cfg.neural_outlines_enabled is True

    def test_from_options_and_env_overrides(self) -> None:
        opts = CVOptions(
            threshold_offset=16,
            denoise_strength=2,
            min_wire_length=30,
            gap_bridge=8,
            auto_deskew=False,
            enable_ocr=False,
            use_vision_model=True,
            grid_scale=1.25,
            crop_x=0.1,
            crop_y=0.2,
            crop_w=0.5,
            crop_h=0.4,
            normalize_symbol_scale=True,
            unified_tiling=False,
        )
        env = {
            "RETROSCHEM_WIRE_FIELD": "OFF",
            "RETROSCHEM_NEURAL_OUTLINES": "1",
            "RETROSCHEM_TILED_MIN": "960",
            "RETROSCHEM_TILED_MAX": "1280",
            "RETROSCHEM_TILED_WORKERS": "4",
            "RETROSCHEM_TILED_OCR": " FILL ",
            "RETROSCHEM_STRICT": "true",
        }
        vflags = VerifierFlags(diode_pixel=False, bjt_polarity_tta=False)
        cfg = PipelineConfig.from_options(opts, env=env, verifiers=vflags)

        assert cfg.threshold_offset == 16
        assert cfg.denoise_strength == 2
        assert cfg.min_wire_length == 30
        assert cfg.gap_bridge == 8
        assert cfg.auto_deskew is False
        assert cfg.enable_ocr is False
        assert cfg.grid_scale == 1.25
        assert cfg.has_crop is True
        assert cfg.normalize_symbol_scale is True
        assert cfg.unified_tiling is False

        assert cfg.wire_field_mode == "off"
        assert cfg.neural_outlines_mode == "on"
        assert cfg.wire_field_enabled is False
        assert cfg.neural_outlines_enabled is False  # disabled when wire_field_mode == "off"
        assert cfg.tile_min_px == 960
        assert cfg.tile_max_px == 1280
        assert cfg.tiled_workers == 4
        assert cfg.tiled_ocr_mode == "fill"
        assert cfg.strict is True
        assert cfg.verifiers.diode_pixel is False
        assert cfg.verifiers.bjt_polarity_tta is False
        assert cfg.verifiers.polcap_plus is True

        # Round-trip back to CVOptions
        rt_opts = cfg.to_cv_options()
        assert rt_opts == opts

    def test_empty_env_dict_does_not_leak_os_environ(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("RETROSCHEM_WIRE_FIELD", "off")
        monkeypatch.setenv("RETROSCHEM_TILED_MIN", "777")
        monkeypatch.setenv("RETROSCHEM_STRICT", "1")

        # Passing env={} must ignore os.environ completely
        isolated = PipelineConfig.from_options(env={})
        assert isolated.wire_field_mode == "auto"
        assert isolated.tile_min_px == 1024
        assert isolated.strict is False

        # Passing env=None reads os.environ
        from_proc = PipelineConfig.from_options(env=None)
        assert from_proc.wire_field_mode == "off"
        assert from_proc.tile_min_px == 777
        assert from_proc.strict is True

    def test_env_edge_cases_and_strict_precedence(self) -> None:
        # Empty string workers falls back to 0 (matching legacy tiled_layered)
        cfg = PipelineConfig.from_options(
            env={
                "RETROSCHEM_TILED_WORKERS": "",
                "RETROSCHEM_WIRE_FIELD": "0",
                "RETROSCHEM_TILED_OCR": "none",
                "RETROSCHEM_STRICT": "1",
            },
            strict=False,  # explicit kwarg overrides env
        )
        assert cfg.tiled_workers == 0
        assert cfg.wire_field_mode == "off"
        assert cfg.tiled_ocr_mode == "off"
        assert cfg.strict is False

        # Single-bound tile override stays coherent with default opposite bound
        cfg_hi = PipelineConfig.from_options(env={"RETROSCHEM_TILED_MIN": "1600"})
        assert cfg_hi.tile_min_px == 1600
        assert cfg_hi.tile_max_px == 1600

        cfg_lo = PipelineConfig.from_options(env={"RETROSCHEM_TILED_MAX": "800"})
        assert cfg_lo.tile_min_px == 800
        assert cfg_lo.tile_max_px == 800

    def test_for_tile_and_immutability(self) -> None:
        cfg = PipelineConfig.from_options(
            CVOptions(
                auto_deskew=True,
                crop_x=0.1,
                crop_y=0.1,
                crop_w=0.5,
                crop_h=0.5,
                normalize_symbol_scale=True,
                unified_tiling=True,
            ),
            env={"RETROSCHEM_STRICT": "1"},
        )
        tile_cfg = cfg.for_tile()
        assert tile_cfg.unified_tiling is False
        assert tile_cfg.auto_deskew is False
        assert tile_cfg.has_crop is False
        assert tile_cfg.normalize_symbol_scale is False
        assert tile_cfg.strict is True  # inherited

        with pytest.raises(FrozenInstanceError):
            cfg.strict = False  # type: ignore[misc]
        with pytest.raises(FrozenInstanceError):
            cfg.verifiers.diode_pixel = False  # type: ignore[misc]

    def test_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            PipelineConfig(grid_scale=0.0)
        with pytest.raises(ValueError):
            PipelineConfig(tile_min_px=1500, tile_max_px=1000)
        with pytest.raises(ValueError):
            PipelineConfig(wire_field_mode="bogus")
        with pytest.raises(ValueError):
            PipelineConfig.from_options(env={"RETROSCHEM_STRICT": "maybe"})
        with pytest.raises(ValueError):
            PipelineConfig.from_options(env={"RETROSCHEM_TILED_MIN": "not_an_int"})
        with pytest.raises(ValueError):
            PipelineConfig.from_options(env={"RETROSCHEM_TILED_MIN": "1500", "RETROSCHEM_TILED_MAX": "1000"})
        with pytest.raises(ValueError):
            PipelineConfig.from_options(env={"RETROSCHEM_TILED_WORKERS": "-1"})
        with pytest.raises(ValueError):
            PipelineConfig.from_options(env={"RETROSCHEM_TILED_OCR": "bogus"})

    def test_strict_from_options_attribute(self) -> None:
        class _StrictOptions(CVOptions):
            strict: bool = True

        cfg = PipelineConfig.from_options(_StrictOptions(), env={})
        assert cfg.strict is True
        # Explicit env override still wins over option default when set
        cfg_off = PipelineConfig.from_options(_StrictOptions(), env={"RETROSCHEM_STRICT": "0"})
        assert cfg_off.strict is False

    def test_to_meta_dict_is_json_serializable(self) -> None:
        cfg = PipelineConfig.from_options(
            CVOptions(grid_scale=1.5),
            env={"RETROSCHEM_WIRE_FIELD": "on", "RETROSCHEM_STRICT": "1"},
        )
        meta = cfg.to_meta_dict()
        dumped = json.dumps(meta)
        reloaded = json.loads(dumped)
        assert reloaded["grid_scale"] == 1.5
        assert reloaded["wire_field_mode"] == "on"
        assert reloaded["strict"] is True
        assert reloaded["large_sheet_min_px"] == 2200
        assert reloaded["grid_offset"] == 48
        assert reloaded["grid_step"] == 16
        assert reloaded["ref_sym_px"] == 80.0
        assert reloaded["verifiers"]["diode_pixel"] is True
        assert reloaded["verifiers"]["ocr_type_reconcile"] is True


# ---------------------------------------------------------------------------
# 2. Coordinate frames & exact inverse round-trips
# ---------------------------------------------------------------------------


class TestCoordFrames:
    @pytest.mark.parametrize(
        "resize_scale,grid_scale,crop_x0,crop_y0,off_x,off_y",
        [
            (1.0, 1.0, 0, 0, 48.0, 48.0),
            (1.85, 1.35, 0, 0, 48.0, 48.0),
            (0.72, 2.1, 120, 85, 48.0, 64.0),
            (2.5, 0.85, 340, 210, 56.0, 40.0),
        ],
    )
    def test_native_work_grid_inverses(
        self,
        resize_scale: float,
        grid_scale: float,
        crop_x0: int,
        crop_y0: int,
        off_x: float,
        off_y: float,
    ) -> None:
        frames = CoordFrames(
            native_w=2000,
            native_h=1500,
            resize_scale=resize_scale,
            grid_scale=grid_scale,
            grid_offset_x=off_x,
            grid_offset_y=off_y,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
        )

        # native <-> work
        nx, ny = 735.25, 412.75
        wx, wy = frames.native_to_work(nx, ny)
        nx2, ny2 = frames.work_to_native(wx, wy)
        assert (nx2, ny2) == pytest.approx((nx, ny), rel=1e-12, abs=1e-12)

        # work <-> grid
        gx, gy = frames.work_to_grid(wx, wy)
        wx2, wy2 = frames.grid_to_work(gx, gy)
        assert (wx2, wy2) == pytest.approx((wx, wy), rel=1e-12, abs=1e-12)

        # native <-> grid (and composition consistency)
        gx_direct, gy_direct = frames.native_to_grid(nx, ny)
        assert (gx_direct, gy_direct) == pytest.approx((gx, gy), rel=1e-12, abs=1e-12)
        nx3, ny3 = frames.grid_to_native(gx, gy)
        assert (nx3, ny3) == pytest.approx((nx, ny), rel=1e-12, abs=1e-12)

        # px_to_sch snaps to multiples of grid_step=16 and matches native_to_sch
        sx, sy = frames.px_to_sch(wx, wy)
        assert sx % 16 == 0 and sy % 16 == 0
        assert abs(sx - gx) <= 8.0 and abs(sy - gy) <= 8.0
        assert frames.native_to_sch(nx, ny) == (sx, sy)

    @pytest.mark.parametrize(
        "sheet_r,tile_rs,crop_x0,crop_y0,orig_x0,orig_y0",
        [
            (1.0, 1.0, 0, 0, 0, 0),
            (1.5, 1.5, 0, 0, 0, 0),
            (1.5, 1.85, 0, 0, 0, 0),      # mismatched rs != R_eff
            (1.25, 1.5, 100, 50, 100, 50),  # cropped sheet, tile carries orig offset
            (1.25, 1.25, 100, 50, 0, 0),    # tile.x0 in uncropped native coords
        ],
    )
    def test_tile_work_native_commutativity_and_inverses(
        self,
        sheet_r: float,
        tile_rs: float,
        crop_x0: int,
        crop_y0: int,
        orig_x0: int,
        orig_y0: int,
    ) -> None:
        frames = CoordFrames(
            native_w=4000,
            native_h=3000,
            resize_scale=sheet_r,
            grid_scale=1.1,
            crop_x0=crop_x0,
            crop_y0=crop_y0,
        )
        tile = TileFrame(
            tile_id="r1_c2",
            x0=1024,
            y0=768,
            w=1280,
            h=1280,
            resize_scale=tile_rs,
            orig_x0=orig_x0,
            orig_y0=orig_y0,
        )

        tx, ty = 213.4, 487.9
        # tile <-> work exact inverse
        wx, wy = frames.tile_to_work(tx, ty, tile)
        tx2, ty2 = frames.work_to_tile(wx, wy, tile)
        assert (tx2, ty2) == pytest.approx((tx, ty), rel=1e-12, abs=1e-12)

        # tile <-> native exact inverse
        nx, ny = tile.tile_to_native(tx, ty)
        tx3, ty3 = tile.native_to_tile(nx, ny)
        assert (tx3, ty3) == pytest.approx((tx, ty), rel=1e-12, abs=1e-12)

        # Diagram commutes: tile -> native -> work == tile -> work
        wx_via_nat, wy_via_nat = frames.native_to_work(nx, ny)
        assert (wx_via_nat, wy_via_nat) == pytest.approx((wx, wy), rel=1e-12, abs=1e-12)
        assert frames.work_to_native(wx, wy) == pytest.approx((nx, ny), rel=1e-12, abs=1e-12)

    def test_bbox_transforms_and_legacy_parity(self) -> None:
        # Matches tiled_layered.py: R_eff=1.5, rs=1.5, job.x0=1000, job.y0=500, S=1.2, OFFSET=48
        cfg = PipelineConfig.from_options(env={})
        frames = CoordFrames.from_config(4000, 3000, cfg, resize_scale=1.5, grid_scale=1.2)
        tile = TileFrame("r0_c1", x0=1000, y0=500, w=1200, h=1200, resize_scale=1.5)

        tbbox = (120, 80, 64, 48)
        wbbox = frames.bbox_tile_to_work(tbbox, tile)
        assert wbbox == (1620, 830, 64, 48)
        assert frames.bbox_work_to_tile(wbbox, tile) == tbbox

        # With rs != R_eff (sc_w = 1.5 / 1.0 = 1.5)
        tile_rs1 = TileFrame("r0_c1", x0=1000, y0=500, w=1200, h=1200, resize_scale=1.0)
        wbbox_scaled = frames.bbox_tile_to_work((100, 40, 20, 30), tile_rs1)
        assert wbbox_scaled == (1650, 810, 30, 45)
        assert frames.bbox_work_to_tile(wbbox_scaled, tile_rs1) == (100, 40, 20, 30)

        # Native <-> work bbox round-trip
        nbbox = (200, 100, 40, 60)
        w_from_n = frames.bbox_native_to_work(nbbox)
        assert w_from_n == (300, 150, 60, 90)
        assert frames.bbox_work_to_native(w_from_n) == nbbox

        # Legacy image_transform & sheet_size parity
        tf_dict = frames.to_image_transform_dict()
        assert tf_dict == {
            "scale": round(1.5 * 1.2, 4),
            "offset_x": 48.0,
            "offset_y": 48.0,
            "img_width": 4000.0,
            "img_height": 3000.0,
        }
        sw, sh = frames.sheet_size()
        assert sw % 16 == 0 and sh % 16 == 0
        assert sw == int(round((6000 * 1.2 + 96 + 80) / 16) * 16)
        assert sh == int(round((4500 * 1.2 + 96 + 80) / 16) * 16)

        # Immutable updaters
        frames2 = frames.with_resize_scale(2.0).with_grid_scale(0.9, offset_x=64.0)
        assert frames2.work_w == 8000 and frames2.work_h == 6000
        assert frames2.grid_scale == 0.9 and frames2.grid_offset_x == 64.0
        assert frames.resize_scale == 1.5  # original unchanged

    def test_frame_validation(self) -> None:
        with pytest.raises(ValueError):
            TileFrame("bad", 0, 0, -1, 10)
        with pytest.raises(ValueError):
            TileFrame("bad", 0, 0, 10, 10, resize_scale=0.0)
        with pytest.raises(ValueError):
            CoordFrames(100, 100, resize_scale=-1.0)
        with pytest.raises(ValueError):
            CoordFrames(100, 100, grid_scale=0.0)
        with pytest.raises(ValueError):
            CoordFrames(100, 100, grid_step=0)


# ---------------------------------------------------------------------------
# 3. Element <-> DetectedElement lossless round-trip across ALL 67 annotation keys
# ---------------------------------------------------------------------------

# Every distinct annotations key used anywhere across backend/ (all 67 keys, covering all 51+ on DetectedElement)
ALL_LEGACY_ANNOTATIONS: Dict[str, Any] = {
    # ICInfo (8 + 2 extra)
    "ic_pins": [
        {
            "pin": "1",
            "x": 100.5,
            "y": 200.0,
            "side": "L",
            "connected": True,
            "net": "IN_L",
            "port_x": 92.0,
            "port_y": 200.0,
            "badge_radius": 7.5,
            "ocr_pin": "1",
            "rel_pos": 0.25,
            "nn_conf": 0.91,
            "voltage": "12.4V",
            "source": "nn",
            "custom_pin_tag": "preserved",
        },
        {
            "pin": 2,
            "x": 100.5,
            "y": 240.0,
            "side": "L",
            "connected": False,
            "ocr_pin": None,
        },
    ],
    "pin_count": 2,
    "ic_shape": "triangle",
    "apex_dir": "R",
    "tri_vertices": [[100.0, 180.0], [100.0, 260.0], [190.0, 220.0]],
    "ic_pin_source": "nn",
    "has_circled_badges": True,
    "invert_polarity_flipped": False,
    # CoilInfo (11)
    "is_tapped_coil": True,
    "has_center_tap": True,
    "coil_taps": [
        {
            "name": "tap",
            "t": 0.5,
            "side": "R",
            "world_side": "R",
            "x": 145.2,
            "y": 220.5,
            "conf": 0.87,
            "lat_px": 4.2,
        }
    ],
    "winding_axis": "V",
    "winding_count": 2,
    "magnetic_group_id": "M1",
    "magnetic_axis": "H",
    "core_type": "ferrite",
    "coupling_k": 0.99,
    "core_bar_count": 2,
    "has_shield_can": True,
    # PolarityInfo (17)
    "plus_mark": {
        "x": 110.0,
        "y": 195.0,
        "bbox": [104, 189, 12, 12],
        "side": "T",
        "confidence": 0.88,
        "source": "vision_cap_plus",
    },
    "positive_terminal_side": "T",
    "pixel_diode_score": 4.25,
    "pixel_diode_verdict": "diode",
    "pixel_verified_diode": True,
    "diode_verified": True,
    "diagonal_bridge_diode": False,
    "diagonal_rot_dir": "NE",
    "rotation_corrected_from": "R180",
    "arrow_polarity": "npn",
    "arrow_emitter": "E",
    "arrow_margin": 1.65,
    "arrow_anchors": [[100, 180, 90, 80], [160.0, 185.0], [160.0, 255.0], [1024, 768]],
    "body_ring": [145.0, 220.0, 32.5, 2.0],
    "polarity_votes": {"npn": 4.82, "pnp": 0.41},
    "bjt_inline_c": True,
    "bjt_inline_e": False,
    # LabelInfo (17)
    "orig_refdes": "Q101",
    "refdes_source": "ocr",
    "value_source": "ocr",
    "parsed_value": 1e-5,
    "ocr_confidence": 0.934,
    "spice_model": "2SC1815",
    "alt_part_numbers": ["2SC945", "BC547"],
    "shared_legend": "Q101, Q102: 2SC1815",
    "shared_refdes_group": ["Q101", "Q102"],
    "dual_package_pair": "e_twin_2",
    "propagated_part_from": "Q101",
    "token_roles": ["refdes", "part_number", "value"],
    "type_refined_from": "cap",
    "recovered_clipped_refdes": True,
    "recovered_micro_unit": True,
    "frequency_hz": 10_700_000.0,
    "voltage_rating": "25V",
    # Top-level crystal_terminals (1)
    "crystal_terminals": 3,
    # Remaining legacy keys preserved in extras (15+)
    "source": "vision",
    "vision_conf": 0.9123,
    "vision_alt_class": "pnp",
    "vision_alt_conf": 0.145,
    "vision_type": "npn",
    "variable_symbol": {"kind": "wiper_pot", "source": "vision", "confidence": 0.91},
    "ports": [{"name": "anode", "x": 100.0, "y": 190.0, "side": "T"}],
    "vector_evidence": {"source": "vision", "keypoint_count": 3},
    "port_label": "PIN_25",
    "pin_number": "25",
    "port_kind": "terminal_post",
    "edge_side": "L",
    "raw_text": "25",
    "radius": 8.5,
    "iopin_dir": "BiDir",
    # Arbitrary future unknown key
    "future_custom_metric": {"nested": [1, 2, 3]},
}


class TestTypesAndAdapters:
    def test_element_roundtrip_all_67_annotation_keys(self) -> None:
        assert len(ALL_LEGACY_ANNOTATIONS) >= 67

        det = DetectedElement(
            id="el_42",
            comp_type="ic",
            bbox=(100, 180, 90, 80),
            cx=145.0,
            cy=220.0,
            rotation="R90",
            confidence=0.92,
            ports=[
                {
                    "name": "p0",
                    "x": 100.0,
                    "y": 200.0,
                    "side": "L",
                    "conf": 0.95,
                    "source": "vision",
                    "is_middle_tap": False,
                    "lead_exit_dir": "L",
                    "local_side": "L",
                    "tap_fraction": 0.0,
                    "lat_px": 1.2,
                },
                {"name": "p1", "x": 190.0, "y": 220.0, "side": "R", "custom_flag": True},
            ],
            vector_evidence={"source": "vision", "vision_class": "ic", "keypoint_count": 2},
            refdes="IC101",
            value="10u",
            part_number="TA7136P",
            annotations=dict(ALL_LEGACY_ANNOTATIONS),
        )

        el = Element.from_detected_element(det)

        # Verify structured typed projections
        assert el.id == "el_42"
        assert el.comp_type == "ic"
        assert el.bbox == (100, 180, 90, 80)
        assert el.rotation == "R90"
        assert el.refdes == "IC101"
        assert el.value == "10u"
        assert el.part_number == "TA7136P"
        assert el.crystal_terminals == 3
        assert len(el.pins) == 2
        assert el.pins[0].name == "p0" and el.pins[0].side == "L"
        assert el.pins[1].extras == {"custom_flag": True}

        assert el.ic is not None
        assert el.ic.ic_shape == "triangle"
        assert el.ic.pin_count == 2
        assert el.ic.ic_pin_source == "nn"
        assert el.ic.has_circled_badges is True
        assert el.ic.invert_polarity_flipped is False
        assert el.ic.ic_pins is not None and len(el.ic.ic_pins) == 2
        assert el.ic.ic_pins[0].net == "IN_L"
        assert el.ic.ic_pins[0].badge_radius == 7.5
        assert el.ic.ic_pins[1].pin == 2

        assert el.coil is not None
        assert el.coil.is_tapped_coil is True
        assert el.coil.core_type == "ferrite"
        assert el.coil.coupling_k == 0.99
        assert el.coil.magnetic_group_id == "M1"

        assert el.polarity is not None
        assert el.polarity.positive_terminal_side == "T"
        assert el.polarity.arrow_polarity == "npn"
        assert el.polarity.bjt_inline_c is True
        assert el.polarity.bjt_inline_e is False
        assert el.polarity.polarity_votes == {"npn": 4.82, "pnp": 0.41}

        assert el.labels is not None
        assert el.labels.spice_model == "2SC1815"
        assert el.labels.frequency_hz == 10_700_000.0
        assert el.labels.shared_refdes_group == ["Q101", "Q102"]

        assert "vision_conf" in el.extras
        assert "future_custom_metric" in el.extras
        assert "ic_shape" not in el.extras
        assert "magnetic_group_id" not in el.extras
        assert "arrow_polarity" not in el.extras
        assert "spice_model" not in el.extras

        # Round-trip back to DetectedElement: 100% lossless equality!
        det2 = el.to_detected_element()
        assert det2 == det
        assert det2.annotations == det.annotations
        assert det2.ports == det.ports
        assert det2.vector_evidence == det.vector_evidence

        # Idempotent second pass
        assert Element.from_detected_element(det2) == el

    def test_element_preserves_explicit_none_and_empty_list_and_deepcopy(self) -> None:
        det = DetectedElement(
            id="q1",
            comp_type="npn",
            bbox=(10, 20, 40, 40),
            cx=30.0,
            cy=40.0,
            annotations={
                "arrow_polarity": None,
                "arrow_emitter": None,
                "arrow_margin": 0.0,
                "pin_number": None,
                "ic_pins": [],
            },
        )
        el = Element.from_detected_element(det)
        assert el.polarity is not None and el.polarity.arrow_margin == 0.0
        assert el.polarity.arrow_polarity is None
        assert el.ic is not None and el.ic.ic_pins == []

        det2 = el.to_detected_element()
        assert det2.annotations == det.annotations
        assert "arrow_polarity" in det2.annotations and det2.annotations["arrow_polarity"] is None
        assert "pin_number" in det2.annotations and det2.annotations["pin_number"] is None
        assert det2.annotations["ic_pins"] == []

        # Setting structured field overrides preserved explicit None cleanly
        el.polarity.arrow_polarity = "pnp"
        det3 = el.to_detected_element()
        assert det3.annotations["arrow_polarity"] == "pnp"

        # Deep-copy isolation: mutating det2 does not touch el
        det2.annotations["ic_pins"].append({"pin": "99", "x": 0.0, "y": 0.0})
        assert el.ic.ic_pins == []

    def test_tile_result_legacy_dict_roundtrip_all_31_keys(self) -> None:
        el_det = DetectedElement(
            id="e1",
            comp_type="res",
            bbox=(10, 20, 30, 12),
            cx=25.0,
            cy=26.0,
            rotation="R90",
            confidence=0.89,
            ports=[{"name": "p0", "x": 10.0, "y": 26.0, "side": "L"}],
            refdes="R1",
            value="10k",
            annotations={"refdes_source": "ocr", "value_source": "ocr", "parsed_value": 10000.0},
        )
        gnd_det = DetectedElement(
            id="g1",
            comp_type="gnd",
            bbox=(50, 80, 16, 14),
            cx=58.0,
            cy=87.0,
            ports=[{"name": "gnd", "x": 58.0, "y": 80.0, "side": "T"}],
        )
        tok = AnnotatedTextToken(
            text="10k",
            raw_text="10K",
            cx=25.0,
            cy=12.0,
            bbox=(15, 6, 20, 12),
            score=0.95,
            role="value",
            parsed_value=10000.0,
            direction="H",
            angle_deg=0.0,
            category="nominal_value",
        )
        no_text_arr = np.zeros((32, 32), dtype=np.uint8)
        no_text_arr[10, :] = 255
        dotted_arr = np.zeros((32, 32), dtype=np.uint8)
        dotted_arr[2, ::2] = 255
        core_bar_arr = np.zeros((32, 32), dtype=np.uint8)
        probs_arr = np.zeros((6, 8, 8), dtype=np.uint8)
        ext_port_stub = {"name": "PIN_1", "x": 4.0, "y": 10.0}

        legacy_dict: Dict[str, Any] = {
            "idx": 3,
            "tile_id": "r0_c3",
            "is_ic_tile": True,
            "elements": [el_det],
            "grounds": [gnd_det],
            "external_ports": [ext_port_stub],
            "junction_tuples": [(12.345, 56.789, 0.91234)],
            "crossing_tuples": [(40.0, 20.5, 0.84)],
            "tokens": [tok],
            "core_paste_xywh": (512, 256, 32, 32),
            "no_text_core": no_text_arr,
            "dotted_core": dotted_arr,
            "core_bar_core": core_bar_arr,
            "probs_core": probs_arr,
            "neural_outlines_used": True,
            "resize_scale": 1.5,
            "dense": True,
            "vision_detections": 7,
            "vision_junctions": 2,
            "vision_crossings": 1,
            "plus_marks": [{"x": 120.5, "y": 88.2, "side": "T"}],
            "plus_junctions_suppressed": 1,
            "dotted_pixels_masked": 16,
            "dotted_tracks": [("H", 2.0, 0.0, 31.0)],
            "dotted_counts": {"dotted": 1, "dashed": 0, "dash_dot": 0},
            "bg_healed": 2,
            "text_pixels_masked": 144,
            "text_healed": 3,
            "stroke_width": 2.3,
            "vg_stroke_width": 2.1,
            "runtime_s": 1.42,
            "custom_extra_tile_key": "keep_me",
        }

        tr = TileResult.from_legacy_dict(legacy_dict)
        assert tr.idx == 3
        assert tr.tile_id == "r0_c3"
        assert tr.is_ic_tile is True
        assert len(tr.elements) == 1 and isinstance(tr.elements[0], Element)
        assert tr.elements[0].labels is not None and tr.elements[0].labels.parsed_value == 10000.0
        assert len(tr.junctions) == 1 and tr.junctions[0].kind == "dot"
        assert len(tr.crossings) == 1 and tr.crossings[0].kind == "crossing"
        assert tr.masks.core_paste_xywh == (512, 256, 32, 32)
        assert tr.masks.no_text_core is no_text_arr

        rt = tr.to_legacy_dict()
        assert set(rt.keys()) == set(legacy_dict.keys())
        for k in legacy_dict:
            if isinstance(legacy_dict[k], np.ndarray):
                assert np.array_equal(rt[k], legacy_dict[k])
            else:
                assert rt[k] == legacy_dict[k], f"Mismatch on key {k!r}"

        # Mask release clears memory references cleanly
        tr.masks.release()
        assert tr.masks.no_text_core is None
        assert tr.masks.dotted_core is None
        assert tr.masks.core_bar_core is None
        assert tr.masks.probs_core is None

    def test_direct_structured_element_construction_and_empty_checks(self) -> None:
        assert IcInfo().is_empty() is True
        assert CoilInfo().is_empty() is True
        assert PolarityInfo().is_empty() is True
        assert LabelInfo().is_empty() is True

        # Empty-annotations DetectedElement yields None structured sub-records
        bare_det = DetectedElement(id="r1", comp_type="res", bbox=(0, 0, 20, 10), cx=10.0, cy=5.0)
        bare_el = Element.from_detected_element(bare_det)
        assert bare_el.ic is None and bare_el.coil is None
        assert bare_el.polarity is None and bare_el.labels is None
        assert bare_el.crystal_terminals is None and bare_el.extras == {}
        assert bare_el.to_detected_element() == bare_det

        # Direct construction using typed Pin / IcInfo / CoilInfo / PolarityInfo / LabelInfo / TileMasks
        built = Element(
            id="u1",
            comp_type="ic",
            bbox=(10, 10, 80, 120),
            cx=50.0,
            cy=70.0,
            pins=[Pin(name="pin1", x=10.0, y=20.0, side="L", source="nn")],
            ic=IcInfo(
                ic_shape="rect",
                pin_count=1,
                ic_pins=[Pin(pin="1", x=10.0, y=20.0, side="L", connected=True)],
            ),
            coil=CoilInfo(core_type="iron", coupling_k=0.99),
            polarity=PolarityInfo(positive_terminal_side="T", diode_verified=True),
            labels=LabelInfo(refdes_source="ocr", spice_model="NE5532"),
            crystal_terminals=2,
        )
        assert built.ic.is_empty() is False
        assert built.coil.is_empty() is False
        assert built.polarity.is_empty() is False
        assert built.labels.is_empty() is False
        det_built = built.to_detected_element()
        assert det_built.annotations["ic_shape"] == "rect"
        assert det_built.annotations["ic_pins"] == [{"pin": "1", "x": 10.0, "y": 20.0, "side": "L", "connected": True}]
        assert det_built.annotations["core_type"] == "iron"
        assert det_built.annotations["positive_terminal_side"] == "T"
        assert det_built.annotations["spice_model"] == "NE5532"
        assert det_built.annotations["crystal_terminals"] == 2
        assert Element.from_detected_element(det_built) == built

        masks = TileMasks(core_paste_xywh=(0, 0, 16, 16), no_text_core=np.ones((16, 16), dtype=np.uint8))
        assert masks.no_text_core is not None
        masks.release()
        assert masks.no_text_core is None

    def test_junction_sheet_state_and_recognition_result(self) -> None:
        j = Junction.from_dict({"x": 15.2, "y": 25.4, "kind": "tee", "confidence": 0.88, "degree": 3, "net_name": "N1"})
        assert j.to_tuple(rounded=True) == (15.2, 25.4, 0.88)
        jd = j.to_dict()
        assert jd["degree"] == 3 and jd["net_name"] == "N1"

        frames = CoordFrames(native_w=800, native_h=600)
        state = SheetState(
            frames=frames,
            vector_graph=VectorGraph(width=800, height=600),
            no_text_bin=np.zeros((600, 800), dtype=np.uint8),
            work_gray=np.zeros((600, 800), dtype=np.uint8),
        )
        state.release_rasters()
        assert state.no_text_bin is None and state.work_gray is None

        rec = RecognitionResult(
            schematic=SchematicModel(title="Test Amp"),
            meta={"components_detected": 0},
            ocr_tokens=[],
            previews={"original": "data:image/png;base64,AAA"},
            vector_summary={"width": 800},
            vector_svg="<svg/>",
        )
        d = rec.to_legacy_dict()
        assert set(d.keys()) == {"schematic", "meta", "ocr_tokens", "previews", "vector_summary", "vector_svg"}
        assert RecognitionResult.from_legacy_dict(d) == rec


# ---------------------------------------------------------------------------
# 4. StageContext timings, degrade strict vs non-strict, tile child & merge
# ---------------------------------------------------------------------------


class TestStageContext:
    def test_stage_timing_accumulates_and_survives_exception(self) -> None:
        ctx = StageContext(config=PipelineConfig.from_options(env={}))
        with ctx.stage("preprocess"):
            time.sleep(0.005)
        t1 = ctx.timings_s["preprocess"]
        assert t1 >= 0.004

        with ctx.stage("preprocess"):
            time.sleep(0.005)
        assert ctx.timings_s["preprocess"] > t1

        with pytest.raises(RuntimeError, match="boom"):
            with ctx.stage("failing_stage"):
                time.sleep(0.002)
                raise RuntimeError("boom")
        assert "failing_stage" in ctx.timings_s and ctx.timings_s["failing_stage"] > 0.0

    def test_degrade_non_strict_logs_and_records(self, caplog: pytest.LogCaptureFixture) -> None:
        ctx = StageContext(config=PipelineConfig.from_options(env={}, strict=False))
        err = ValueError("onnx session failed")
        with caplog.at_level(logging.WARNING):
            ev = ctx.degrade("wire_field", "fallback_to_analytical", exc=err)
            ev2 = ctx.degrade("ocr", "engine_unavailable")

        assert ev == DegradationEvent(
            stage="wire_field",
            reason="fallback_to_analytical",
            exception_type="ValueError",
            message="onnx session failed",
        )
        assert ev2 == DegradationEvent(stage="ocr", reason="engine_unavailable", exception_type=None, message="")
        assert ctx.degraded == [ev, ev2]
        assert any("fallback_to_analytical" in r.message for r in caplog.records)
        assert any("engine_unavailable" in r.message for r in caplog.records)

        meta = ctx.to_meta_dict()
        reloaded = json.loads(json.dumps(meta))
        assert len(reloaded["degraded"]) == 2
        assert reloaded["degraded"][0]["exception_type"] == "ValueError"

    def test_degrade_strict_raises_with_cause(self) -> None:
        ctx = StageContext(config=PipelineConfig.from_options(env={}, strict=True))
        root_err = OSError("missing weights")
        with pytest.raises(StageDegradationError) as exc_info:
            ctx.degrade("vision", "weights_missing", exc=root_err)

        assert exc_info.value.__cause__ is root_err
        assert exc_info.value.event.stage == "vision"
        assert exc_info.value.event.reason == "weights_missing"
        assert exc_info.value.event.exception_type == "OSError"
        assert exc_info.value.event.message == "missing weights"
        assert len(ctx.degraded) == 1

        # Strict degrade without underlying exception also raises
        with pytest.raises(StageDegradationError) as exc_info2:
            ctx.degrade("ic_pins", "empty_frame")
        assert exc_info2.value.__cause__ is None
        assert exc_info2.value.event.exception_type is None

    def test_for_tile_and_merge_child(self) -> None:
        parent_cfg = PipelineConfig.from_options(
            CVOptions(auto_deskew=True, unified_tiling=True, crop_x=0.1, crop_y=0.1, crop_w=0.5, crop_h=0.5),
            env={},
            strict=False,
        )
        parent_frames = CoordFrames(native_w=4000, native_h=3000, resize_scale=1.5, grid_scale=1.2)
        parent = StageContext(config=parent_cfg, frames=parent_frames)

        spec0 = TileSpec(
            idx=0,
            tile_id="r0_c0",
            frame=TileFrame("r0_c0", x0=0, y0=0, w=1024, h=1024, resize_scale=1.5),
            core_px=(0, 0, 800, 800),
            seam_edges=(False, False, True, True),
        )
        spec1 = TileSpec(
            idx=1,
            tile_id="r0_c1",
            frame=TileFrame("r0_c1", x0=600, y0=0, w=1024, h=1024, resize_scale=1.5),
            core_px=(800, 0, 1624, 800),
            seam_edges=(True, False, False, True),
        )
        assert spec1.x0 == 600 and spec1.x1 == 1624 and spec1.w == 1024 and spec1.h == 1024

        c0 = parent.for_tile(spec0)
        c1 = parent.for_tile(spec1)
        assert c0.config.unified_tiling is False
        assert c0.config.auto_deskew is False
        assert c0.config.has_crop is False
        assert c1.frames is not None
        # Tile-local (30, 45) maps to native (620, 30), consistent with parent tile_to_work!
        nx, ny = c1.frames.work_to_native(30.0, 45.0)
        assert (nx, ny) == pytest.approx((620.0, 30.0))
        assert parent_frames.native_to_work(nx, ny) == pytest.approx(
            parent_frames.tile_to_work(30.0, 45.0, spec1.frame)
        )

        with c0.stage("detect"):
            time.sleep(0.002)
        c0.count("elements", 5)
        c0.warn("low ink in corner")
        c0.degrade("ocr", "empty_crop")

        with c1.stage("detect"):
            time.sleep(0.002)
        c1.count("elements", 8)
        c1.set_count("grounds", 2)

        parent.merge_child(c0)
        parent.merge_child(c1)

        assert parent.counts == {"elements": 13, "grounds": 2}
        assert parent.timings_s["detect"] == pytest.approx(
            c0.timings_s["detect"] + c1.timings_s["detect"]
        )
        assert set(parent.tile_timings_s.keys()) == {"r0_c0", "r0_c1"}
        assert parent.warnings == ["low ink in corner"]
        assert len(parent.degraded) == 1
        assert parent.degraded[0].tile_id == "r0_c0"
        assert parent.degraded[0].to_dict()["tile_id"] == "r0_c0"

        # Strict parent propagates strict=True into child tile contexts with tile_id in error
        strict_parent = StageContext(
            config=PipelineConfig.from_options(env={}, strict=True),
            frames=parent_frames,
        )
        strict_child = strict_parent.for_tile(spec1)
        assert strict_child.config.strict is True
        with pytest.raises(StageDegradationError) as child_err:
            strict_child.degrade("wire_field", "tile_oom", exc=MemoryError("oom"))
        assert child_err.value.event.tile_id == "r0_c1"
        assert "tile=r0_c1" in str(child_err.value)


# ---------------------------------------------------------------------------
# 5. Strict DAG / import boundary verification
# ---------------------------------------------------------------------------


class TestStrictDagRule:
    def test_recognition_init_exports_core(self) -> None:
        assert hasattr(recognition_pkg, "core")
        assert recognition_pkg.core.PipelineConfig is PipelineConfig

    def test_core_only_imports_allowed_modules(self) -> None:
        core_dir = Path(__file__).resolve().parents[1] / "backend" / "recognition" / "core"
        py_files = sorted(core_dir.glob("*.py"))
        assert len(py_files) == 5

        stdlib_names = set(sys.stdlib_module_names)
        allowed_third_party = {"numpy"}
        allowed_backend_exact = {
            "backend.models",
            "backend.vintage_library",
            "backend.vector_decomp.schema",
        }
        forbidden_substrings = (
            "layers",
            "tiled_layered",
            "cv_pipeline",
            "ocr",
            "vision_model",
            "wire_schema",
            "wire_tracer",
            "external_ports",
            "cv2",
        )

        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert not any(f in alias.name for f in forbidden_substrings), (
                            f"Forbidden import {alias.name!r} in {py_file.name}"
                        )
                        assert (
                            top in stdlib_names
                            or top in allowed_third_party
                            or alias.name in allowed_backend_exact
                        ), f"Disallowed import {alias.name!r} in {py_file.name}"
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0:
                        # Relative imports must stay strictly inside core/ (level == 1)
                        assert node.level == 1, f"Relative import escapes core/ in {py_file.name}"
                        continue
                    mod = node.module or ""
                    top = mod.split(".")[0]
                    assert not any(f in mod for f in forbidden_substrings), (
                        f"Forbidden import-from {mod!r} in {py_file.name}"
                    )
                    assert (
                        top in stdlib_names
                        or top in allowed_third_party
                        or mod in allowed_backend_exact
                    ), f"Disallowed import-from {mod!r} in {py_file.name}"
