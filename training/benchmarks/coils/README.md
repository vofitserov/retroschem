# Frozen Real-Data Coil-Winding Benchmark (`training/benchmarks/coils/`)

Held-out, mutually disjoint benchmark for **Independent Coil-Winding Decomposition** across real vintage Pioneer, Toshiba, and Yamaha schematics.

Scored by `tools/coil_bench.py` (registered as `eval --suite coils` in `training/pipeline/trainers.py`).
Zero-leakage exclusions are loaded automatically by `training.pipeline.config.load_all_exclusions()`.

## Contents
- `manifest.json` — Frozen ground-truth manifest (**15 tiles**, **56 complete windings** + 1 border-clipped partial, spanning 9 vintage receiver models across Pioneer SX-550/626/750/780, Toshiba SA-400/500/725, and Yamaha CR-600/1020) with deterministic parent-sheet crop specs (`native_xyxy`, `scale_factor`, `rotate_ccw`), SHA-256 checksums, and exhaustive zero-leakage exclusions.
- `images/` — Self-contained benchmark tile PNGs matching `image_sha256` in `manifest.json`.
- `audit_summary.json` — Phase 0 real-data audit across `catalog.json` (`tiles_1000_gt`, `new_brand_tiles`, `multi_brand_tiles`, `yamaha_tiles`, `check_set_v1`, `golden_eval`) confirming real 2/3/4/5+ pin distribution and `kpt_shape=[4,3]` coverage (99.3%–100%).
- `baseline_metrics.json` — Baseline evaluation of active production weights (`backend/vision_model/weights/yolov11n_pose_circuit.onnx`) prior to Phase 1–3 retraining.

## Orientation & Keypoint Contract (`kpt_shape = [4, 3]`)
Every individual winding is annotated as class `ind` (`ID 3`) with keypoints `("p0", "p1", "tap1", "tap2")`:
- `R0`: `p0` top → `p1` bottom, loops bulge **RIGHT** (`+x`).
- `R90`: `p0` right → `p1` left, loops bulge **DOWN** (`+y`).
- `R180`: `p0` bottom → `p1` top, loops bulge **LEFT** (`-x`).
- `R270`: `p0` left → `p1` right, loops bulge **UP** (`-y`).

Every winding in `manifest.json` was extracted with Gemini (`gemini-4-neon`, `ultra_high`, `thinking="high"`), verified against the screen-space right-hand-rule pixel bulge-side ink check (`b = (d_y, -d_x)`), and visually inspected.

## Usage
```bash
./.venv/bin/python tools/coil_bench.py
./.venv/bin/python tools/coil_bench.py --weights path/to/candidate.onnx --json
./.venv/bin/python training/cli.py eval --suite coils
```
