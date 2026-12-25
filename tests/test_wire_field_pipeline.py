"""
Comprehensive dual-environment test suite for the Stage 3 `wire_field.onnx` stack.

Runs cleanly under BOTH:
  - Runtime `.venv` (`pytest -q tests/test_wire_field_pipeline.py`):
      tests zero-PyTorch `WireFieldPredictor` feathered tiling, `build_neural_wire_cost_field`
      -> `trace_pin_connectivity` end-to-end, bit-packed label round-trip, and strict
      zero-leakage exclusion enforcement in `training/datagen/build_wire_masks.py`.
  - Training `.venv-train` (`python -m unittest -v tests/test_wire_field_pipeline.py`):
      tests `WireFieldNet` forward pass & stem zero-init, `WireFieldLoss` ignore-mask
      invariance, FP16/FP32 ONNX export + ORT parity + runtime `WireFieldPredictor` execution,
      90°/270° `wire_H <-> wire_V` augmentation swap, and 1-step end-to-end smoke training.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import scipy  # noqa: F401

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from backend.vision_model.wire_field_infer import (
    WIRE_FIELD_WEIGHTS_ENV,
    WireFieldPredictor,
    get_wire_field_predictor,
    reset_wire_field_cache,
    resolve_wire_field_weights_path,
)
from training.datagen.build_wire_masks import (
    SHIFT_TILE_FILES,
    assert_zero_leakage,
    load_wire_field_exclusions,
    pack_label_bits,
    unpack_label_bits,
)


# ---------------------------------------------------------------------------
# 1. Runtime WireFieldPredictor (Zero-PyTorch, Feathered Full-Sheet Tiling)
# ---------------------------------------------------------------------------

class _SmoothGradientMockSession:
    """Deterministic mock ONNX session mapping input channels -> smooth exact probabilities."""

    def __init__(self, *, supports_dynamic_batch: bool = False) -> None:
        self.supports_dynamic_batch = supports_dynamic_batch
        self.call_count = 0
        self.max_batch_seen = 0

    def run(self, _out_names, feed):
        x = feed["input"]  # (B, 4, H, W)
        self.call_count += 1
        self.max_batch_seen = max(self.max_batch_seen, int(x.shape[0]))
        p0 = np.clip(x[:, 0, ::2, ::2], 0.05, 0.95)
        p1 = np.clip(x[:, 1, ::2, ::2], 0.05, 0.95)
        p2 = np.clip(x[:, 2, ::2, ::2], 0.05, 0.95)
        p3 = np.full_like(p0, 0.20)
        p4 = np.clip(x[:, 3, ::2, ::2], 0.05, 0.95)
        probs = np.stack([p0, p1, p2, p3, p4], axis=1).astype(np.float32)
        logits = np.log(probs / (1.0 - probs)).astype(np.float32)
        return [logits]


class TestWireFieldRuntime(unittest.TestCase):
    def tearDown(self) -> None:
        reset_wire_field_cache()

    def test_feathered_tiling_1400x1000_zero_seam_artifacts(self) -> None:
        h, w = 1000, 1400
        yy = np.linspace(0.10, 0.90, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.10, 0.90, w, dtype=np.float32)[None, :]
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.rint(xx * 255.0).astype(np.uint8)
        rgb[:, :, 1] = np.rint(yy * 255.0).astype(np.uint8)
        rgb[:, :, 2] = np.rint(0.5 * (xx + yy) * 255.0).astype(np.uint8)
        bgr = rgb[:, :, ::-1].copy()

        body = np.zeros((h, w), dtype=np.uint8)
        body[250:750, 350:1050] = 255

        sess1 = _SmoothGradientMockSession(supports_dynamic_batch=False)
        pred1 = WireFieldPredictor(
            session=sess1,
            input_name="input",
            output_name="logits",
            supports_dynamic_batch=False,
        )
        self.assertTrue(pred1.is_available())

        out_s2 = pred1.predict_full_image(bgr, body, tile_size=640, overlap=96, batch_size=1, out_stride=2)
        self.assertEqual(out_s2.shape, (5, 500, 700))
        self.assertEqual(out_s2.dtype, np.uint8)
        self.assertGreaterEqual(sess1.call_count, 6)  # 2 rows x 3 cols = 6 tiles

        # Exact seamless Hann feathering: zero discontinuity across interior tile seams & borders
        exp0 = rgb[::2, ::2, 0]
        exp1 = rgb[::2, ::2, 1]
        exp2 = rgb[::2, ::2, 2]
        self.assertLessEqual(int(np.max(np.abs(out_s2[0].astype(np.int32) - exp0.astype(np.int32)))), 1)
        self.assertLessEqual(int(np.max(np.abs(out_s2[1].astype(np.int32) - exp1.astype(np.int32)))), 1)
        self.assertLessEqual(int(np.max(np.abs(out_s2[2].astype(np.int32) - exp2.astype(np.int32)))), 1)

        # Verify out_stride=4 compact global array (~4x smaller RAM for 135 MP sheets)
        out_s4 = pred1.predict_full_image(bgr, body, tile_size=640, overlap=96, batch_size=1, out_stride=4)
        self.assertEqual(out_s4.shape, (5, 250, 350))
        self.assertEqual(out_s4.dtype, np.uint8)

        # Verify dynamic batch_size=2 matches batch_size=1 bit-for-bit
        sess2 = _SmoothGradientMockSession(supports_dynamic_batch=True)
        pred2 = WireFieldPredictor(
            session=sess2,
            input_name="input",
            output_name="logits",
            supports_dynamic_batch=True,
        )
        out_b2 = pred2.predict_full_image(bgr, body, tile_size=640, overlap=96, batch_size=2, out_stride=2)
        self.assertGreaterEqual(sess2.max_batch_seen, 2)
        np.testing.assert_array_equal(out_s2, out_b2)

    def test_predict_tile_non_multiple_of_32_and_env_override(self) -> None:
        sess = _SmoothGradientMockSession()
        pred = WireFieldPredictor(session=sess, input_name="input", output_name="logits")

        img_odd = np.full((513, 677, 3), 180, dtype=np.uint8)
        probs = pred.predict_tile(img_odd, comp_body_mask=None)
        self.assertEqual(probs.shape, (5, 256, 338))
        self.assertEqual(probs.dtype, np.float32)
        self.assertGreaterEqual(float(probs.min()), 0.0)
        self.assertLessEqual(float(probs.max()), 1.0)

        gray_odd = np.full((257, 319), 200, dtype=np.uint8)
        probs_g = pred.predict_tile(gray_odd)
        self.assertEqual(probs_g.shape, (5, 128, 159))

        old_env = os.environ.get(WIRE_FIELD_WEIGHTS_ENV)
        try:
            os.environ[WIRE_FIELD_WEIGHTS_ENV] = "/tmp/nonexistent_wire_field_test.onnx"
            reset_wire_field_cache()
            self.assertEqual(resolve_wire_field_weights_path(), Path("/tmp/nonexistent_wire_field_test.onnx"))
            p_def = get_wire_field_predictor()
            self.assertFalse(p_def.is_available())
        finally:
            if old_env is None:
                os.environ.pop(WIRE_FIELD_WEIGHTS_ENV, None)
            else:
                os.environ[WIRE_FIELD_WEIGHTS_ENV] = old_env
            reset_wire_field_cache()


# ---------------------------------------------------------------------------
# 2. Neural WireCostField -> wire_tracer End-to-End Integration (.venv)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_SCIPY, "scipy required for wire_tracer graph tracing")
class TestNeuralCostFieldTracing(unittest.TestCase):
    def _make_cross_fixture(self):
        from backend.recognition.core import Element, Pin
        from backend.recognition.core.vector_graph import VectorGraph

        h, w = 240, 400
        bgr = np.full((h, w, 3), 255, dtype=np.uint8)
        gray = np.full((h, w), 255, dtype=np.uint8)
        no_text_bin = np.zeros((h, w), dtype=np.uint8)
        # H wire between R1(60,120) and R2(340,120) with a 24px erased text gap at x=130..154!
        no_text_bin[119:122, 60:130] = 255
        no_text_bin[119:122, 154:340] = 255
        # V wire between R3(200,40) and R4(200,200)
        no_text_bin[40:200, 199:202] = 255

        elements = [
            Element(
                id="R1", comp_type="res", bbox=(20, 108, 40, 24), cx=40.0, cy=120.0, rotation="R90",
                pins=[Pin(name="1", x=60.0, y=120.0, side="R", source="vision")],
            ),
            Element(
                id="R2", comp_type="res", bbox=(340, 108, 40, 24), cx=360.0, cy=120.0, rotation="R90",
                pins=[Pin(name="1", x=340.0, y=120.0, side="L", source="vision")],
            ),
            Element(
                id="R3", comp_type="res", bbox=(188, 10, 24, 30), cx=200.0, cy=25.0, rotation="R0",
                pins=[Pin(name="1", x=200.0, y=40.0, side="B", source="vision")],
            ),
            Element(
                id="R4", comp_type="res", bbox=(188, 200, 24, 30), cx=200.0, cy=215.0, rotation="R0",
                pins=[Pin(name="1", x=200.0, y=200.0, side="T", source="vision")],
            ),
        ]
        vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)
        return bgr, gray, no_text_bin, elements, vg

    def test_neural_cost_field_bridges_text_gap_and_insulates_bare_crossing(self) -> None:
        from backend.recognition.wires.tracer import trace_pin_connectivity
        from backend.recognition.wires.neural_cost import (
            NeuralWireCostOptions,
            build_neural_wire_cost_field,
        )

        bgr, gray, no_text_bin, elements, vg = self._make_cross_fixture()
        h, w = bgr.shape[:2]
        probs_u8 = np.zeros((5, h // 2, w // 2), dtype=np.uint8)
        probs_u8[0, 59:62, 30:170] = 248   # wire_H continuous straight through the erased text gap
        probs_u8[1, 20:100, 99:102] = 248  # wire_V continuous
        probs_u8[4, 57:64, 97:104] = 248   # bare crossing at (200, 120)

        cf = build_neural_wire_cost_field(
            bgr,
            gray,
            no_text_bin,
            elements,
            stroke_w=2.0,
            options=NeuralWireCostOptions(probs_u8=probs_u8, stride=2),
        )
        tr = trace_pin_connectivity(
            no_text_bin, vg, elements, gray=gray, bgr=bgr, cost_field=cf, promote_boundary_ports=False
        )
        self.assertIn("1", tr.element_pin_nets["R1"])
        self.assertEqual(tr.element_pin_nets["R1"]["1"], tr.element_pin_nets["R2"]["1"])
        self.assertEqual(tr.element_pin_nets["R3"]["1"], tr.element_pin_nets["R4"]["1"])
        self.assertNotEqual(tr.element_pin_nets["R1"]["1"], tr.element_pin_nets["R3"]["1"])
        self.assertGreaterEqual(len(tr.traced_crossings), 1)

    def test_neural_cost_field_unifies_connected_dot_junction(self) -> None:
        from backend.recognition.wires.tracer import trace_pin_connectivity
        from backend.recognition.wires.neural_cost import (
            NeuralWireCostOptions,
            build_neural_wire_cost_field,
        )

        bgr, gray, no_text_bin, elements, vg = self._make_cross_fixture()
        h, w = bgr.shape[:2]
        probs_u8 = np.zeros((5, h // 2, w // 2), dtype=np.uint8)
        probs_u8[0, 59:62, 30:170] = 248   # wire_H
        probs_u8[1, 20:100, 99:102] = 248  # wire_V
        probs_u8[3, 57:64, 97:104] = 248   # connected dot junction at (200, 120)

        cf = build_neural_wire_cost_field(
            bgr,
            gray,
            no_text_bin,
            elements,
            stroke_w=2.0,
            options=NeuralWireCostOptions(probs_u8=probs_u8, stride=2),
        )
        tr = trace_pin_connectivity(
            no_text_bin, vg, elements, gray=gray, bgr=bgr, cost_field=cf, promote_boundary_ports=False
        )
        net = tr.element_pin_nets["R1"]["1"]
        self.assertEqual(tr.element_pin_nets["R2"]["1"], net)
        self.assertEqual(tr.element_pin_nets["R3"]["1"], net)
        self.assertEqual(tr.element_pin_nets["R4"]["1"], net)
        self.assertGreaterEqual(len(tr.traced_junctions), 1)


# ---------------------------------------------------------------------------
# 3. Dataset Builder Bit-Packing & Zero-Leakage Exclusions
# ---------------------------------------------------------------------------

class TestDatasetBuilderZeroLeakage(unittest.TestCase):
    def test_bitpack_png_roundtrip_lossless(self) -> None:
        rng = np.random.default_rng(123)
        h, w = 96, 128
        m5 = (rng.random((5, h, w)) > 0.85).astype(np.uint8) * 255
        cb = (rng.random((h, w)) > 0.90).astype(np.uint8) * 255
        ign = (rng.random((h, w)) > 0.80).astype(np.uint8) * 255

        packed = pack_label_bits(m5, cb, ign)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "lbl.png"
            cv2.imwrite(str(p), packed, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            reloaded = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        m_out, cb_out, ign_out = unpack_label_bits(reloaded)
        self.assertIn(m_out.shape[0], (5, 6))
        np.testing.assert_array_equal(m5, m_out[:5])
        if m_out.shape[0] == 6:
            self.assertEqual(int(np.count_nonzero(m_out[5])), 0)
            m6 = (rng.random((6, h, w)) > 0.85).astype(np.uint8) * 255
            packed6 = pack_label_bits(m6, cb, ign)
            with tempfile.TemporaryDirectory() as td6:
                p6 = Path(td6) / "lbl6.png"
                cv2.imwrite(str(p6), packed6, [cv2.IMWRITE_PNG_COMPRESSION, 6])
                reloaded6 = cv2.imread(str(p6), cv2.IMREAD_GRAYSCALE)
            m6_out, cb6_out, ign6_out = unpack_label_bits(reloaded6)
            np.testing.assert_array_equal(m6, m6_out)
            np.testing.assert_array_equal(cb, cb6_out)
            np.testing.assert_array_equal(ign, ign6_out)
        np.testing.assert_array_equal(cb, cb_out)
        np.testing.assert_array_equal(ign, ign_out)

    def test_zero_leakage_exclusions_and_enforcement(self) -> None:
        excl = load_wire_field_exclusions()
        counts = excl["counts"]
        # Shift tiles are always registered unconditionally
        for fname in SHIFT_TILE_FILES:
            self.assertIn(Path(fname).stem, excl["excluded_tile_ids"])
        self.assertGreaterEqual(counts["shift_tiles"], 4)

        # Clean train record passes
        clean = [
            {
                "sample_id": "real_train_clean_dummy",
                "tile_id": "nonexistent_clean_tile_xyz",
                "image_sha256": "0" * 64,
                "schematic_id": "pioneer_sx550",
                "native_xyxy": [99000, 99000, 99500, 99500],
            }
        ]
        assert_zero_leakage(clean, excl)

        # Injecting shift tile ID MUST raise RuntimeError
        with self.assertRaises(RuntimeError):
            assert_zero_leakage(
                [{"sample_id": "leak_shift", "tile_id": "pioneer_tr_h02_ha1137_center"}],
                excl,
            )

        # Injecting any excluded SHA-256 MUST raise RuntimeError
        if excl["excluded_sha256s"]:
            leaked_sha = next(iter(excl["excluded_sha256s"]))
            with self.assertRaises(RuntimeError):
                assert_zero_leakage(
                    [{"sample_id": "leak_sha", "tile_id": "clean_name", "image_sha256": leaked_sha}],
                    excl,
                )

        # Injecting spatially overlapping parent-sheet rect MUST raise RuntimeError
        if excl["exclusion_rects_by_schematic"]:
            sid, rect_list = next(iter(excl["exclusion_rects_by_schematic"].items()))
            bx, by, bw, bh = rect_list[0]
            with self.assertRaises(RuntimeError):
                assert_zero_leakage(
                    [
                        {
                            "sample_id": "leak_rect",
                            "tile_id": "clean_name_2",
                            "schematic_id": sid,
                            "native_xyxy": [bx + 5, by + 5, bx + bw + 50, by + bh + 50],
                        }
                    ],
                    excl,
                )


# ---------------------------------------------------------------------------
# 4. PyTorch Model, Masked Loss, ONNX FP16 Export & Smoke Train (.venv-train)
# ---------------------------------------------------------------------------

@unittest.skipUnless(HAS_TORCH, "torch required for WireFieldNet / training tests")
class TestWireFieldTorchAndExport(unittest.TestCase):
    def test_wire_field_net_forward_and_stem_zero_init(self) -> None:
        from training.wire_field_net import (
            NUM_WIRE_FIELD_CHANNELS,
            WIRE_FIELD_CHANNELS,
            WireFieldNet,
        )

        self.assertEqual(
            WIRE_FIELD_CHANNELS,
            ("wire_H", "wire_V", "wire_diag", "junction", "crossing", "non_wire_outline"),
        )
        self.assertEqual(NUM_WIRE_FIELD_CHANNELS, 6)

        model = WireFieldNet(pretrained=False).eval()
        n_params = model.num_parameters()
        self.assertGreaterEqual(n_params, 1_200_000)
        self.assertLessEqual(n_params, 2_500_000)
        self.assertEqual(model.conv_stem.in_channels, 4)
        self.assertEqual(float(model.conv_stem.weight[:, 3:4, :, :].detach().abs().max()), 0.0)

        with torch.no_grad():
            y1 = model(torch.rand(2, 4, 640, 640))
            self.assertEqual(tuple(y1.shape), (2, 6, 320, 320))
            y2 = model(torch.rand(1, 4, 384, 512))
            self.assertEqual(tuple(y2.shape), (1, 6, 192, 256))

    def test_wire_field_loss_strict_ignore_mask_invariance(self) -> None:
        from training.wire_field_net import WireFieldLoss

        torch.manual_seed(7)
        loss_fn = WireFieldLoss()
        base_logits = torch.randn(2, 6, 48, 48)
        base_targets = (torch.rand(2, 6, 48, 48) > 0.75).float()
        ignore = torch.zeros(2, 1, 48, 48)
        ignore[:, :, 12:36, 8:40] = 1.0

        logits_a = base_logits.clone().requires_grad_(True)
        loss_a, comps = loss_fn(logits_a, base_targets, ignore, return_components=True)
        loss_a.backward()
        grad_a = logits_a.grad.detach().clone()

        # Every ignored pixel across ALL 6 channels MUST receive exact zero gradient
        self.assertEqual(float(grad_a[:, :, 12:36, 8:40].abs().max()), 0.0)
        self.assertGreater(float(grad_a[:, :, :12, :].abs().max()), 0.0)
        self.assertIn("loss_mutex", comps)
        self.assertTrue(all(np.isfinite(v) for v in comps.values()))

        # Flipping targets arbitrarily inside ignore region MUST keep loss & grads identical
        flipped_targets = base_targets.clone()
        flipped_targets[:, :, 12:36, 8:40] = 1.0 - flipped_targets[:, :, 12:36, 8:40]
        logits_b = base_logits.clone().requires_grad_(True)
        loss_b = loss_fn(logits_b, flipped_targets, ignore)
        loss_b.backward()
        self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)
        self.assertLess(float((grad_a - logits_b.grad.detach()).abs().max()), 1e-6)

    def test_wire_field_loss_crossing_safe_mutual_exclusivity(self) -> None:
        from training.wire_field_net import WireFieldLoss

        loss_fn = WireFieldLoss(
            bce_weight=0.0,
            dice_weight=0.0,
            cldice_weight=0.0,
            mutex_weight=1.0,
        )
        logits = torch.zeros(1, 6, 48, 48, requires_grad=True)  # sigmoid(0) = 0.5
        targets = torch.zeros(1, 6, 48, 48)
        ignore = torch.zeros(1, 1, 48, 48)

        # Case 1: Perpendicular crossing at (10, 10): vertical divider (outline=1) crossed by wire_H=1, wire_V=0
        targets[0, 5, 10, 10] = 1.0
        targets[0, 0, 10, 10] = 1.0

        # Case 2: Thick PCB border at (20, 20): outline=1, all wire channels = 0
        targets[0, 5, 20, 20] = 1.0

        # Case 3: Pure wire outside outline at (30, 30): outline=0, wire_H=1
        targets[0, 0, 30, 30] = 1.0

        # Case 4: Ignored outline pixel at (40, 40): outline=1, wire=0, ignore=1
        targets[0, 5, 40, 40] = 1.0
        ignore[0, 0, 40, 40] = 1.0

        loss, comps = loss_fn(logits, targets, ignore, return_components=True)
        loss.backward()
        grad = logits.grad.detach()

        self.assertAlmostEqual(comps["loss_mutex"], 0.5, places=5)
        # Crossing pixel: wire_H (ch 0) is NOT penalized; wire_V (ch 1) and wire_diag (ch 2) ARE penalized!
        self.assertEqual(float(grad[0, 0, 10, 10]), 0.0)
        self.assertGreater(float(grad[0, 1, 10, 10]), 0.0)
        self.assertGreater(float(grad[0, 2, 10, 10]), 0.0)
        # PCB border pixel: all 3 wire channels suppressed
        self.assertGreater(float(grad[0, 0, 20, 20]), 0.0)
        self.assertGreater(float(grad[0, 1, 20, 20]), 0.0)
        self.assertGreater(float(grad[0, 2, 20, 20]), 0.0)
        # Normal wire pixel outside outline: zero mutex gradient
        self.assertEqual(float(grad[0, :, 30, 30].abs().max()), 0.0)
        # Ignored outline pixel: exact zero gradient
        self.assertEqual(float(grad[0, :, 40, 40].abs().max()), 0.0)

        # Zero-outline batch: exact 0.0 mutex loss, finite, zero grad
        logits_zero = torch.zeros(1, 6, 32, 32, requires_grad=True)
        targets_zero = torch.zeros(1, 6, 32, 32)
        targets_zero[0, 0, 5:15, 5:15] = 1.0
        loss_z, comps_z = loss_fn(logits_zero, targets_zero, return_components=True)
        loss_z.backward()
        self.assertEqual(comps_z["loss_mutex"], 0.0)
        self.assertEqual(float(logits_zero.grad.detach().abs().max()), 0.0)

    def test_onnx_fp16_and_fp32_export_parity_and_runtime_load(self) -> None:
        from backend.vision_model.wire_field_infer import NUM_WIRE_FIELD_CHANNELS as RUNTIME_NUM_CH
        from training.wire_field_net import NUM_WIRE_FIELD_CHANNELS, WireFieldNet, export_wire_field_onnx

        model = WireFieldNet(pretrained=False).eval()
        with tempfile.TemporaryDirectory() as td:
            p16 = Path(td) / "wf_fp16.onnx"
            p32 = Path(td) / "wf_fp32.onnx"
            rep16 = export_wire_field_onnx(model, p16, fp16=True, opset=18, sample_hw=(256, 256), benchmark_runs=2)
            rep32 = export_wire_field_onnx(model, p32, fp16=False, opset=18, sample_hw=(256, 256), benchmark_runs=2)

            self.assertEqual(rep16["num_channels"], 6)
            self.assertEqual(rep32["num_channels"], 6)
            self.assertLess(rep16["max_prob_diff"], 2e-2)
            self.assertLess(rep32["max_abs_diff"], 1e-4)
            self.assertLess(rep16["size_mb"], 5.0)
            self.assertLess(rep16["size_bytes"], rep32["size_bytes"])

            # Load exported FP16 ONNX directly into runtime WireFieldPredictor & run tile inference
            pred = WireFieldPredictor(weights_path=p16)
            self.assertTrue(pred.is_available())
            tile_bgr = np.full((256, 256, 3), 240, dtype=np.uint8)
            tile_out = pred.predict_tile(tile_bgr)
            self.assertEqual(tile_out.shape, (6, 128, 128))
            self.assertEqual(tile_out.dtype, np.float32)

            if RUNTIME_NUM_CH == NUM_WIRE_FIELD_CHANNELS:
                sheet_bgr = np.full((360, 420, 3), 240, dtype=np.uint8)
                sheet_u8 = pred.predict_full_image(sheet_bgr, tile_size=256, overlap=64, out_stride=2)
                self.assertEqual(sheet_u8.shape, (6, 180, 210))
                self.assertEqual(sheet_u8.dtype, np.uint8)
            else:
                single_u8 = pred.predict_full_image(tile_bgr, tile_size=256, overlap=64, out_stride=2)
                self.assertEqual(single_u8.shape, (6, 128, 128))
                self.assertEqual(single_u8.dtype, np.uint8)
            reset_wire_field_cache()

    def test_bit7_codec_and_legacy_5ch_compat(self) -> None:
        from training.train_wire_field import (
            pack_wire_field_label_bits,
            unpack_wire_field_label_bits,
        )

        rng = np.random.default_rng(321)
        h, w = 80, 96
        m6 = (rng.random((6, h, w)) > 0.82).astype(np.uint8) * 255
        cb = (rng.random((h, w)) > 0.88).astype(np.uint8) * 255
        ign = (rng.random((h, w)) > 0.85).astype(np.uint8) * 255

        # 6-ch lossless PNG roundtrip (bit 7 = non_wire_outline)
        packed6 = pack_wire_field_label_bits(m6, cb, ign)
        with tempfile.TemporaryDirectory() as td:
            p6 = Path(td) / "lbl6.png"
            cv2.imwrite(str(p6), packed6, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            reloaded6 = cv2.imread(str(p6), cv2.IMREAD_GRAYSCALE)
        m6_out, cb_out, ign_out = unpack_wire_field_label_bits(reloaded6)
        np.testing.assert_array_equal(m6, m6_out)
        np.testing.assert_array_equal(cb, cb_out)
        np.testing.assert_array_equal(ign, ign_out)

        # Legacy 5-ch bit-packed PNG decodes cleanly with zeroed channel 5
        packed5 = pack_label_bits(m6[:5], cb, ign)
        m6_from5, cb_from5, ign_from5 = unpack_wire_field_label_bits(packed5)
        self.assertEqual(m6_from5.shape, (6, h, w))
        np.testing.assert_array_equal(m6[:5], m6_from5[:5])
        self.assertEqual(int(np.count_nonzero(m6_from5[5])), 0)
        np.testing.assert_array_equal(cb, cb_from5)
        np.testing.assert_array_equal(ign, ign_from5)

    def test_augment_rotate90_swaps_wire_h_and_wire_v_preserves_6ch(self) -> None:
        from training.train_wire_field import augment_wire_field_sample, rotate_wire_field_sample_90

        h, w = 64, 96
        rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        cb = np.zeros((h, w), dtype=np.uint8)
        ign = np.zeros((h, w), dtype=np.uint8)
        m6 = np.zeros((6, h, w), dtype=np.uint8)
        # Distinct pixel counts on every channel:
        m6[0, 16, 10:80] = 255   # wire_H: 70 px
        m6[1, 10:54, 70] = 255   # wire_V: 44 px
        for d in range(15):
            m6[2, 20 + d, 20 + d] = 255  # wire_diag: 15 px
        m6[3, 30:33, 40:43] = 255        # junction: 9 px
        m6[4, 45:49, 50:54] = 255        # crossing: 16 px
        m6[5, 5, 10:65] = 255            # non_wire_outline: 55 px

        # 90° CCW: ch 0 (H) <-> ch 1 (V); ch 2, 3, 4, 5 preserved!
        _, _, r90, _ = rotate_wire_field_sample_90(rgb, cb, m6, ign, k=1)
        self.assertEqual(r90.shape, (6, w, h))
        self.assertEqual(int(np.count_nonzero(r90[0] > 127)), 44)  # was V
        self.assertEqual(int(np.count_nonzero(r90[1] > 127)), 70)  # was H
        self.assertEqual(int(np.count_nonzero(r90[2] > 127)), 15)  # wire_diag
        self.assertEqual(int(np.count_nonzero(r90[3] > 127)), 9)   # junction
        self.assertEqual(int(np.count_nonzero(r90[4] > 127)), 16)  # crossing
        self.assertEqual(int(np.count_nonzero(r90[5] > 127)), 55)  # non_wire_outline
        np.testing.assert_array_equal(r90[5], np.rot90(m6[5], k=1))

        # 180°: H stays H, V stays V, ch 2..5 preserved
        _, _, r180, _ = rotate_wire_field_sample_90(rgb, cb, m6, ign, k=2)
        self.assertEqual(int(np.count_nonzero(r180[0] > 127)), 70)
        self.assertEqual(int(np.count_nonzero(r180[1] > 127)), 44)
        self.assertEqual(int(np.count_nonzero(r180[5] > 127)), 55)

        # 270° CCW: swaps H <-> V again, ch 2..5 preserved
        _, _, r270, _ = rotate_wire_field_sample_90(rgb, cb, m6, ign, k=3)
        self.assertEqual(int(np.count_nonzero(r270[0] > 127)), 44)
        self.assertEqual(int(np.count_nonzero(r270[1] > 127)), 70)
        self.assertEqual(int(np.count_nonzero(r270[5] > 127)), 55)
        np.testing.assert_array_equal(r270[5], np.rot90(m6[5], k=3))

        # Full augmentation pipeline preserves 6 channels cleanly
        aug_rgb, aug_cb, aug_m6, aug_ign = augment_wire_field_sample(
            rgb, cb, m6, ign, crop_size=128
        )
        self.assertEqual(aug_rgb.shape, (128, 128, 3))
        self.assertEqual(aug_cb.shape, (128, 128))
        self.assertEqual(aug_m6.shape, (6, 128, 128))
        self.assertEqual(aug_ign.shape, (128, 128))

    def test_init_ckpt_warm_start_5ch_to_6ch(self) -> None:
        from training.train_wire_field import load_init_checkpoint
        from training.wire_field_net import WireFieldNet

        torch.manual_seed(11)
        m5 = WireFieldNet(pretrained=False, num_classes=5)
        with torch.no_grad():
            m5.pred_head.weight.fill_(0.42)
            m5.pred_head.bias.copy_(torch.tensor([-1.1, -1.2, -1.3, -1.4, -1.5]))

        m6 = WireFieldNet(pretrained=False, num_classes=6)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "legacy_5ch.pt"
            torch.save({"model_state_dict": m5.state_dict()}, str(ckpt_p))
            summary = load_init_checkpoint(m6, ckpt_p, verbose=False)

        self.assertGreater(summary["matched_keys"], 50)
        self.assertEqual(len(summary["partial_keys"]), 2)  # pred_head.weight & pred_head.bias
        self.assertEqual(len(summary["skipped_keys"]), 0)
        # Backbone weights copied verbatim
        self.assertTrue(torch.equal(m6.conv_stem.weight, m5.conv_stem.weight))
        # First 5 head channels copied verbatim, 6th channel keeps fresh -2.5 bias init
        self.assertTrue(torch.equal(m6.pred_head.weight[:5], m5.pred_head.weight))
        self.assertTrue(torch.equal(m6.pred_head.bias[:5], m5.pred_head.bias))
        self.assertAlmostEqual(float(m6.pred_head.bias[5].item()), -2.5, places=5)

    def test_evaluate_split_outline_score_and_renormalization(self) -> None:
        from training.train_wire_field import evaluate_split, pack_wire_field_label_bits
        from training.wire_field_net import WireFieldNet

        model = WireFieldNet(pretrained=False).eval()
        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td)
            img = np.full((128, 128, 3), 245, dtype=np.uint8)
            cv2.imwrite(str(ds_dir / "s.jpg"), img)

            m6_with = np.zeros((6, 128, 128), dtype=np.uint8)
            m6_with[0, 40:42, 10:110] = 255
            m6_with[1, 10:110, 60:62] = 255
            m6_with[5, 90:94, 10:110] = 255
            cb = np.zeros((128, 128), dtype=np.uint8)
            ign = np.zeros((128, 128), dtype=np.uint8)
            cv2.imwrite(str(ds_dir / "lbl_with.png"), pack_wire_field_label_bits(m6_with, cb, ign))
            cv2.imwrite(str(ds_dir / "lbl_no_out.png"), pack_label_bits(m6_with[:5], cb, ign))

            res_with = evaluate_split(
                model, ds_dir, [{"image_rel": "s.jpg", "label_rel": "lbl_with.png"}], torch.device("cpu")
            )
            self.assertEqual(res_with["outline_has_gt"], 1.0)
            self.assertIn("outline_f1", res_with)
            self.assertIn("outline_iou", res_with)
            expected_with = (
                0.42 * res_with["wire_clDice"]
                + 0.25 * res_with["wire_mIoU"]
                + 0.18 * res_with["junc_cross_f1"]
                + 0.15 * res_with["outline_f1"]
            )
            self.assertAlmostEqual(res_with["score"], expected_with, places=3)

            res_no = evaluate_split(
                model, ds_dir, [{"image_rel": "s.jpg", "label_rel": "lbl_no_out.png"}], torch.device("cpu")
            )
            self.assertEqual(res_no["outline_has_gt"], 0.0)
            expected_no = (
                0.42 * res_no["wire_clDice"]
                + 0.25 * res_no["wire_mIoU"]
                + 0.18 * res_no["junc_cross_f1"]
            ) / 0.85
            self.assertAlmostEqual(res_no["score"], expected_no, places=3)

    def test_smoke_train_one_step(self) -> None:
        from training.train_wire_field import pack_wire_field_label_bits, train_wire_field

        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td) / "ds"
            work_dir = Path(td) / "run"
            out_onnx = Path(td) / "wire_field_test.onnx"
            splits_map = {}

            for sp_name, count in (("synth_train", 2), ("synth_val", 1), ("real_train", 2), ("real_val", 1)):
                sp_dir = ds_dir / sp_name
                sp_dir.mkdir(parents=True, exist_ok=True)
                recs = []
                for i in range(count):
                    img = np.full((160, 160, 3), 245, dtype=np.uint8)
                    cv2.line(img, (20, 80), (140, 80), (10, 10, 10), 2)
                    cv2.line(img, (80, 20), (80, 140), (10, 10, 10), 2)
                    m6 = np.zeros((6, 160, 160), dtype=np.uint8)
                    cv2.line(m6[0], (20, 80), (140, 80), 255, 2)
                    cv2.line(m6[1], (80, 20), (80, 140), 255, 2)
                    cv2.circle(m6[3], (80, 80), 5, 255, -1)
                    cb = np.zeros((160, 160), dtype=np.uint8)
                    ign = np.zeros((160, 160), dtype=np.uint8)
                    if sp_name.startswith("real"):
                        ign[0:20, 0:20] = 255
                        # Legacy 5-ch PNG on real split proves backward-compat coexistence!
                        packed = pack_label_bits(m6[:5], cb, ign)
                    else:
                        # 6-ch PNG with non_wire_outline divider on synth split
                        cv2.line(img, (20, 130), (140, 130), (20, 20, 20), 4)
                        cv2.line(m6[5], (20, 130), (140, 130), 255, 4)
                        packed = pack_wire_field_label_bits(m6, cb, ign)

                    sid = f"{sp_name}_{i}"
                    cv2.imwrite(str(sp_dir / f"{sid}.jpg"), img)
                    cv2.imwrite(str(sp_dir / f"{sid}_labels.png"), packed)
                    recs.append(
                        {
                            "sample_id": sid,
                            "split": sp_name,
                            "image_rel": f"{sp_name}/{sid}.jpg",
                            "label_rel": f"{sp_name}/{sid}_labels.png",
                        }
                    )
                splits_map[sp_name] = recs

            (ds_dir / "manifest.json").write_text(
                json.dumps({"schema_version": 1, "zero_leakage_verified": True, "splits": splits_map}),
                encoding="utf-8",
            )

            metrics = train_wire_field(
                dataset_dir=ds_dir,
                work_dir=work_dir,
                out_onnx=out_onnx,
                epochs_a=1,
                epochs_b=1,
                batch_size=2,
                crop_size=128,
                device_str="cpu",
                pretrained=False,
                max_steps=2,
                fp16_onnx=True,
                verbose=False,
            )
            self.assertTrue((work_dir / "best.pt").is_file())
            self.assertTrue((work_dir / "metrics.json").is_file())
            self.assertTrue(out_onnx.is_file())
            self.assertEqual(len(metrics["history"]), 2)
            self.assertEqual(metrics["onnx_export"]["num_channels"], 6)
            self.assertLess(metrics["onnx_export"]["max_prob_diff"], 2e-2)
            self.assertIn("outline_f1", metrics["history"][0]["synth_val"])
            self.assertIn("outline_iou", metrics["history"][0]["synth_val"])
            self.assertIn("loss_mutex", metrics["history"][0]["train"])


# ---------------------------------------------------------------------------
# 5. Phase 3A: 6-Channel Neural Outline Runtime Integration Tests (.venv)
# ---------------------------------------------------------------------------

class _SmoothGradient6ChMockSession:
    """Deterministic 6-channel mock ONNX session with channel 5 = `non_wire_outline`."""

    out_channels = 6

    def __init__(self, *, supports_dynamic_batch: bool = False) -> None:
        self.supports_dynamic_batch = supports_dynamic_batch
        self.call_count = 0
        self.max_batch_seen = 0

    def run(self, _out_names, feed):
        x = feed["input"]  # (B, 4, H, W)
        self.call_count += 1
        self.max_batch_seen = max(self.max_batch_seen, int(x.shape[0]))
        p0 = np.clip(x[:, 0, ::2, ::2], 0.05, 0.95)
        p1 = np.clip(x[:, 1, ::2, ::2], 0.05, 0.95)
        p2 = np.clip(x[:, 2, ::2, ::2], 0.05, 0.95)
        p3 = np.full_like(p0, 0.20)
        p4 = np.clip(x[:, 3, ::2, ::2], 0.05, 0.95)
        p5 = np.clip(1.0 - x[:, 0, ::2, ::2], 0.05, 0.95)
        probs = np.stack([p0, p1, p2, p3, p4, p5], axis=1).astype(np.float32)
        logits = np.log(probs / (1.0 - probs)).astype(np.float32)
        return [logits]


class TestWireField6ChRuntimeIntegration(unittest.TestCase):
    def tearDown(self) -> None:
        reset_wire_field_cache()

    def test_6ch_predictor_properties_streaming_and_rot90_invariance(self) -> None:
        from backend.vision_model.wire_field_infer import (
            NUM_WIRE_FIELD_CHANNELS,
            WIRE_FIELD_CHANNELS,
            rot90_wire_field_probs,
        )

        self.assertEqual(
            WIRE_FIELD_CHANNELS,
            ("wire_H", "wire_V", "wire_diag", "junction", "crossing", "non_wire_outline"),
        )
        self.assertEqual(NUM_WIRE_FIELD_CHANNELS, 6)

        sess5 = _SmoothGradientMockSession()
        pred5 = WireFieldPredictor(session=sess5, input_name="input", output_name="logits", out_channels=5)
        self.assertEqual(pred5.out_channels, 5)
        self.assertFalse(pred5.has_outline_channel)

        sess6 = _SmoothGradient6ChMockSession(supports_dynamic_batch=True)
        pred6 = WireFieldPredictor(
            session=sess6,
            input_name="input",
            output_name="logits",
            supports_dynamic_batch=True,
        )
        self.assertEqual(pred6.out_channels, 6)
        self.assertTrue(pred6.has_outline_channel)

        h, w = 800, 1100
        yy = np.linspace(0.10, 0.90, h, dtype=np.float32)[:, None]
        xx = np.linspace(0.10, 0.90, w, dtype=np.float32)[None, :]
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.rint(xx * 255.0).astype(np.uint8)
        rgb[:, :, 1] = np.rint(yy * 255.0).astype(np.uint8)
        rgb[:, :, 2] = np.rint(0.5 * (xx + yy) * 255.0).astype(np.uint8)
        bgr = rgb[:, :, ::-1].copy()

        # predict_tile returns 6 channels
        tile6 = pred6.predict_tile(bgr[:256, :320])
        self.assertEqual(tile6.shape, (6, 128, 160))

        # predict_full_sheet (alias of predict_full_image) streams 6 channels with zero seam errors
        out6 = pred6.predict_full_sheet(bgr, tile_size=512, overlap=96, batch_size=2, out_stride=2)
        self.assertEqual(out6.shape, (6, 400, 550))
        self.assertEqual(out6.dtype, np.uint8)
        exp_out5 = np.rint(np.clip(1.0 - rgb[::2, ::2, 0].astype(np.float32) / 255.0, 0.05, 0.95) * 255.0).astype(np.int32)
        self.assertLessEqual(int(np.max(np.abs(out6[5].astype(np.int32) - exp_out5))), 2)

        # Verify 90° rotation swaps ch0 <-> ch1 while ch2..ch5 (`non_wire_outline`) stay channel-invariant
        p_test = np.zeros((6, 32, 48), dtype=np.float32)
        p_test[0, 5, 4:40] = 0.9   # wire_H (36 cells)
        p_test[1, 3:28, 10] = 0.9  # wire_V (25 cells)
        p_test[5, 2:30, 35] = 0.95 # non_wire_outline (28 cells)

        r90 = rot90_wire_field_probs(p_test, k=1)
        self.assertEqual(r90.shape, (6, 48, 32))
        self.assertEqual(int(np.count_nonzero(r90[0] > 0.5)), 25)  # was V
        self.assertEqual(int(np.count_nonzero(r90[1] > 0.5)), 36)  # was H
        self.assertEqual(int(np.count_nonzero(r90[5] > 0.5)), 28)  # invariant!
        np.testing.assert_array_equal(r90[5], np.rot90(p_test[5], k=1))

        r180 = rot90_wire_field_probs(p_test, k=2)
        self.assertEqual(int(np.count_nonzero(r180[0] > 0.5)), 36)
        self.assertEqual(int(np.count_nonzero(r180[1] > 0.5)), 25)
        np.testing.assert_array_equal(r180[5], np.rot90(p_test[5], k=2))

    @unittest.skipUnless(HAS_SCIPY, "scipy required for layers/wire_tracer integration test")
    def test_layers_caches_6ch_predictions_zero_redundant_onnx_calls(self) -> None:
        from types import SimpleNamespace
        from unittest import mock

        from backend.recognition.core import Element, Pin
        from backend.recognition.report import render_layer_previews
        from backend.recognition.stages import s2_ocr, s3_components, s4_outlines, s6_layout
        from backend.recognition.core.vector_graph import VectorGraph
        from backend.vision_model import wire_field_infer as wf

        h, w = 320, 420
        gray = np.full((h, w), 255, dtype=np.uint8)
        # Vertical dash-dot divider at x=120
        for y in range(20, 300, 36):
            cv2.line(gray, (120, y), (120, min(300, y + 22)), 0, 3)
        # Crossing horizontal solid wire at y=160 connecting R1(left) to R2(right)
        cv2.line(gray, (60, 160), (340, 160), 0, 3)
        # Draw R1 and R2 simple bodies
        cv2.rectangle(gray, (20, 148), (60, 172), 0, 2)
        cv2.rectangle(gray, (340, 148), (380, 172), 0, 2)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        binary = np.where(gray < 180, 255, 0).astype(np.uint8)

        class _Counting6ChDividerSession:
            out_channels = 6

            def __init__(self) -> None:
                self.call_count = 0

            def run(self, _out_names, feed):
                self.call_count += 1
                x = feed["input"]
                b, _, hp, wp = x.shape
                oh, ow = hp // 2, wp // 2
                probs = np.full((b, 6, oh, ow), 0.01, dtype=np.float32)
                # Horizontal wire across y=160 -> row 79..81
                probs[:, 0, 79:82, 30:171] = 0.95
                # Vertical non-wire outline at x=120 -> col 59..61
                probs[:, 5, 10:151, 59:62] = 0.95
                logits = np.log(probs / (1.0 - probs)).astype(np.float32)
                return [logits]

        sess = _Counting6ChDividerSession()
        pred = WireFieldPredictor(session=sess, input_name="input", output_name="logits")

        r1 = Element(
            id="R1", comp_type="res", bbox=(20, 148, 40, 24), cx=40.0, cy=160.0, rotation="R90",
            pins=[Pin(name="p1", x=60.0, y=160.0, side="R", source="vision")],
        )
        r2 = Element(
            id="R2", comp_type="res", bbox=(340, 148, 40, 24), cx=360.0, cy=160.0, rotation="R90",
            pins=[Pin(name="p0", x=340.0, y=160.0, side="L", source="vision")],
        )

        bg = s4_outlines.BackgroundLayer.from_scan(gray, binary, bgr=bgr)
        tl = s2_ocr.extract_text_layer(gray, binary, bgr=bgr, enable_ocr=False)
        vg = VectorGraph(width=w, height=h, avg_stroke_width=2.0)

        old_wf = os.environ.get("RETROSCHEM_WIRE_FIELD")
        old_no = os.environ.get("RETROSCHEM_NEURAL_OUTLINES")
        try:
            os.environ["RETROSCHEM_WIRE_FIELD"] = "auto"
            os.environ["RETROSCHEM_NEURAL_OUTLINES"] = "auto"
            with (
                mock.patch.object(wf, "get_wire_field_predictor", return_value=pred),
                mock.patch.object(wf, "is_wire_field_available", return_value=True),
                mock.patch.object(s4_outlines, "refine_dotted_outlines_post_components", side_effect=AssertionError("Heuristic should be skipped when 6-ch neural outlines active")),
            ):
                # Layer 3 post-component neural outline extraction runs wire_field ONCE and caches probs
                s4_outlines.extract_tile_outlines(bg, tl, [r1, r2], vg=vg, allow_neural=True)
                self.assertEqual(sess.call_count, 1)
                self.assertTrue(bg.neural_outlines_used)
                self.assertIsNotNone(bg.neural_probs_u8)
                self.assertEqual(bg.neural_probs_u8.shape[0], 6)
                self.assertGreaterEqual(len(bg.dotted_tracks), 1)
                self.assertGreaterEqual(len(bg.border_segments), 1)
                self.assertGreater(int(np.count_nonzero(bg.dotted_mask)), 100)
                # Crossing solid horizontal wire at y=160 stays intact (not erased into dotted_mask!)
                self.assertEqual(int(np.count_nonzero(bg.dotted_mask[159:162, 118:123])), 0)

                comp = s3_components.ComponentsLayer(vector_graph=vg, elements=[r1, r2], grounds=[])
                # Layer 4 reuses cached bg.neural_probs_u8 with ZERO additional ONNX calls!
                line_layer = s6_layout.extract_line_layer(bg, tl, comp)
                self.assertEqual(sess.call_count, 1, "Layer 4 made a redundant ONNX forward pass!")
                r1_nets = set(line_layer.trace_result.element_pin_nets.get("R1", {}).values())
                r2_nets = set(line_layer.trace_result.element_pin_nets.get("R2", {}).values())
                self.assertTrue(r1_nets and r2_nets and (r1_nets & r2_nets), f"R1={r1_nets} R2={r2_nets}")

                # UI layer_background preview renders neural dotted mask cleanly
                decomp = SimpleNamespace(
                    background=bg,
                    text=tl,
                    components=comp,
                    lines=line_layer,
                    labeled_components=line_layer.components,
                    labels=line_layer.labels,
                    notes=[],
                )
                previews = render_layer_previews(decomp)
                self.assertIn("layer_background", previews)
                self.assertTrue(len(previews["layer_background"]) > 100)
        finally:
            if old_wf is None:
                os.environ.pop("RETROSCHEM_WIRE_FIELD", None)
            else:
                os.environ["RETROSCHEM_WIRE_FIELD"] = old_wf
            if old_no is None:
                os.environ.pop("RETROSCHEM_NEURAL_OUTLINES", None)
            else:
                os.environ["RETROSCHEM_NEURAL_OUTLINES"] = old_no


if __name__ == "__main__":
    unittest.main(verbosity=2)
