# RetroSchem Training, Data Catalog & Prompt Pipeline

Everything needed to extract schematic tiles, label new schematics, rebuild training datasets, retrain any of the **four** ONNX models (`pose`, `text`, `ocr`, `wire_field`), browse the unified catalog, and run benchmark gates is exposed through [cli.py](cli.py), [datagen/](datagen/), and [pipeline/](pipeline/).

> **Full dataset recipes & schema details:** See **[DATA_GENERATION.md](DATA_GENERATION.md)** for step-by-step instructions on generating every dataset, flags/defaults, zero-leakage exclusions, and adding new schematic scans.

## Directory Layout

| Path | Role |
| --- | --- |
| [cli.py](cli.py) | Single CLI entry point for catalog, prompts, tiling, labeling, dataset building, training, evaluation & weight promotion |
| [DATA_GENERATION.md](DATA_GENERATION.md) | Complete guide: how to generate each training & benchmark dataset |
| [datagen/](datagen/) | All training-data generation code: tile extraction (`extract_tiles.py`), 4 active dataset builders (`build_*.py`), procedural generators & offline teachers (`synth/`), and Gemini GT labeling/QA (`labeling/`) |
| [pipeline/config.py](pipeline/config.py) | Canonical paths, brand & schematic registry, real vs. synthetic dataset definitions, and `load_all_exclusions()` |
| [pipeline/catalog.py](pipeline/catalog.py) | Pure-stdlib unified catalog indexer |
| [pipeline/gemini_client.py](pipeline/gemini_client.py) | Shared Vertex AI ADC / `GEMINI_API_KEY` Gemini client with structured-JSON retries |
| [pipeline/prompts/](pipeline/prompts/) | 15 versioned prompt templates (`labeling.py`, `ocr.py`, `transistor.py`, `evaluation.py`) |
| [pipeline/datasets.py](pipeline/datasets.py) | Unified dataset-building & Gemini labeling dispatchers pointing into `datagen/` |
| [pipeline/trainers.py](pipeline/trainers.py) | Unified trainers, ONNX exporters & evaluation benchmark runners |
| [pipeline/model_registry.py](pipeline/model_registry.py) | Versioned ONNX weight snapshots, gated promotion & atomic rollback |
| [pipeline/golden_eval.py](pipeline/golden_eval.py) | Frozen zero-leakage Golden Eval benchmark & routing quality auditor |
| `sources/` | Tracked source tiles & labels (`tiles/`, `tile_labels/`, `ocr_labels/`, `synth_ic_tiles/`; raw PNGs gitignored) |
| `benchmarks/` | Tracked held-out evaluation sets (`golden/`, `regression/`, `transistors/`, `coils/`, `external_ports/`) — never train on |
| `scratch/`, `runs/`, `staging/` | Gitignored disposable model inputs, consolidated training/layout-eval runs, and candidate ONNX staging |
| `train_*.py`, `wire_field_net.py` | PyTorch/Ultralytics MPS training scripts & 6-ch `WireFieldNet` architecture |
| `catalog.json` | Unified index of all real-schematic and synthetic datasets (powering `/training.html`) |

## Quick Commands

### 1. Inspect Status, Catalog & Prompts
```bash
# Active promoted ONNX models, real vs. synthetic counts, and brands
./.venv/bin/python training/cli.py status

# Rebuild unified training/catalog.json (reflected in /training.html)
./.venv/bin/python training/cli.py catalog --rebuild

# Browse or inspect any Gemini prompt template
./.venv/bin/python training/cli.py prompts --list
./.venv/bin/python training/cli.py prompts --show tiles1000_components
```

### 2. Extract Tiles & Label / Audit Ground Truth (`.venv`)
```bash
# Regenerate gitignored training/sources/tiles/images/ from schematics/ + tracked caches
./.venv/bin/python training/cli.py tiles -- --phase slice

# Gemini labeling, QA & coil-winding relabeling/verification
./.venv/bin/python training/cli.py label --target tiles -- --help
./.venv/bin/python training/cli.py label --target qa -- --help
./.venv/bin/python training/cli.py label --target relabel_coils -- --help
./.venv/bin/python training/cli.py label --target verify_coils -- --check
./.venv/bin/python training/cli.py label --target transistors -- --help
./.venv/bin/python training/cli.py label --target checkset -- --help
```

### 3. Rebuild Disposable Model Inputs into `training/scratch/` (`.venv`)
```bash
./.venv/bin/python training/cli.py build-dataset --model pose        # -> training/scratch/symbol_pose/
./.venv/bin/python training/cli.py build-dataset --model text        # -> training/scratch/text_boxes/
./.venv/bin/python training/cli.py build-dataset --model ocr         # -> training/scratch/ocr_crops/
./.venv/bin/python training/cli.py build-dataset --model wire_field  # -> training/scratch/wire_masks/
./.venv/bin/python training/cli.py build-dataset --model all
```

### 4. Retrain Models on Apple Silicon MPS (`.venv-train` auto-selected)
Each trainer defaults to its matching `training/scratch/<name>/` input and writes checkpoints under `training/runs/<name>/`:
```bash
./.venv/bin/python training/cli.py train --model pose
./.venv/bin/python training/cli.py train --model text
./.venv/bin/python training/cli.py train --model ocr
./.venv/bin/python training/cli.py train --model wire_field -- --workers 0
```

### 5. Run Benchmark Gates & Promote Weights
```bash
./.venv/bin/python training/cli.py eval --suite golden       # Frozen 15-tile golden composite
./.venv/bin/python training/cli.py eval --suite eval20       # 20 held-out multi-brand tiles
./.venv/bin/python training/cli.py eval --suite val80        # 80 validation tiles
./.venv/bin/python training/cli.py eval --suite ports        # 50 GT external ports
./.venv/bin/python training/cli.py eval --suite transistors  # 84 GT full-sheet transistors
./.venv/bin/python training/cli.py eval --suite coils        # 15 frozen real coil-winding tiles
./.venv/bin/python training/cli.py eval --suite wires        # Wire-tracing & routing audit
./.venv/bin/python training/cli.py eval --suite all

# Gate-check & atomically promote a candidate ONNX
./.venv/bin/python training/cli.py promote --model pose --candidate PATH --dry-run
```

## Real vs. Synthetic Separation
- **Folders:** Tracked source tiles/labels live under `sources/` (`tiles/`, `tile_labels/`, `ocr_labels/`, `synth_ic_tiles/`); held-out evaluation sets live under `benchmarks/` (`golden/`, `regression/`, `transistors/`, `coils/`, `external_ports/`); gitignored disposable outputs live under `scratch/`, `runs/`, and `staging/`.
- **Catalog IDs** (preserved in `training/catalog.json` and `/api/training-data/*` for compatibility, mapped via `rel_dir` in [pipeline/config.py](pipeline/config.py)):
  - **Real Schematics (`origin = "real"`):** `tiles_1000_gt`, `multi_brand_tiles`, `gemini_ocr_dataset`, `external_port_examples`, `self_improve_staging` — tagged by canonical brand (`Pioneer`, `Yamaha`, `Toshiba`) and receiver model (all 14 schematics).
  - **Synthetically Generated (`origin = "synthetic"`):** `gemini_ic_tiles`, `synth_pose_circuits`, `synth_text_tiles` — kept cleanly separated from real scans in both `training/catalog.json` and the `/training.html` Web UI.
