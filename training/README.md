# RetroSchem Training, Data Catalog & Prompt Pipeline

Everything needed to browse training data, label new schematics, rebuild datasets, retrain any of the three ONNX models, and run benchmark gates is unified behind `training/cli.py` and `training/pipeline/`.

## Directory Layout

| Path | Role |
| --- | --- |
| `training/cli.py` | Single CLI entry point for catalog, prompts, dataset building, training, and evaluation |
| `training/catalog.json` | Unified index of all real-schematic and synthetic datasets (powering `/training.html`) |
| `training/pipeline/config.py` | Canonical paths, brand & schematic registry, real vs. synthetic dataset definitions, and zero-leakage exclusions |
| `training/pipeline/catalog.py` | Fast pure-stdlib unified catalog indexer |
| `training/pipeline/gemini_client.py` | Shared Vertex AI ADC / `GEMINI_API_KEY` Gemini client with structured-JSON retries |
| `training/pipeline/prompts/` | Versioned prompt registry (`labeling.py`, `ocr.py`, `transistor.py`, `evaluation.py`) |
| `training/pipeline/datasets.py` | Unified dataset-building & Gemini labeling dispatchers |
| `training/pipeline/trainers.py` | Unified trainers, ONNX exporters & evaluation benchmark runners |

## Quick Commands

### 1. Inspect Status, Catalog & Prompts
```bash
# Overview of active promoted ONNX models, real vs. synthetic counts, and brands
./.venv/bin/python training/cli.py status

# Rebuild unified training/catalog.json (also reflected in /training.html)
./.venv/bin/python training/cli.py catalog --rebuild

# Browse or inspect any Gemini prompt template
./.venv/bin/python training/cli.py prompts --list
./.venv/bin/python training/cli.py prompts --show tiles1000_components
```

### 2. Rebuild Leak-Free Datasets (`.venv`)
```bash
# Build one or all 3 datasets (strictly excluding golden_eval, eval20, and val splits)
./.venv/bin/python training/cli.py build-dataset --model pose
./.venv/bin/python training/cli.py build-dataset --model text
./.venv/bin/python training/cli.py build-dataset --model ocr
./.venv/bin/python training/cli.py build-dataset --model all
```

### 3. Retrain Models on Apple Silicon MPS (`.venv-train` auto-selected)
```bash
# Retrain any model and export FP16/dynamic-width ONNX candidate under training/self_improve_staging/candidates/
./.venv/bin/python training/cli.py train --model pose
./.venv/bin/python training/cli.py train --model text
./.venv/bin/python training/cli.py train --model ocr

# Pass model-specific flags after `--`
./.venv/bin/python training/cli.py train --model ocr -- --arch v5 --epochs 28 --batch-size 96
```

### 4. Run Benchmark Gates Before Promoting Weights
```bash
./.venv/bin/python training/cli.py eval --suite golden       # Frozen 15-tile golden composite
./.venv/bin/python training/cli.py eval --suite eval20       # 20 held-out multi-brand tiles
./.venv/bin/python training/cli.py eval --suite ports        # 50 GT external ports
./.venv/bin/python training/cli.py eval --suite transistors  # 84 GT full-sheet transistors
./.venv/bin/python training/cli.py eval --suite all
```

### 5. Label New Schematics
```bash
./.venv/bin/python training/cli.py tiles -- --help
./.venv/bin/python training/cli.py label --target tiles -- --help
./.venv/bin/python training/cli.py label --target transistors -- --help
```

## Real vs. Synthetic Separation
- **Real Schematics (`origin = "real"`):** `tiles_1000_gt`, `multi_brand_tiles`, `new_brand_tiles`, `yamaha_tiles`, `gemini_ocr_dataset`, `external_port_examples`, `self_improve_staging` — tagged by canonical brand (`Pioneer`, `Yamaha`, `Toshiba`) and receiver model (all 14 schematics).
- **Synthetically Generated (`origin = "synthetic"`):** `gemini_ic_tiles`, `synth_pose_circuits`, `synth_text_tiles` — kept cleanly separated from real scans in both `training/catalog.json` and the `/training.html` Web UI.
