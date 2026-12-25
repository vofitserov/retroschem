# RetroSchem — Vintage Circuit Schematic Converter, Simulator & $1 Download Storefront

An offline-capable **YOLOv11n-pose ONNX + deterministic crossing-aware graph tracing** web platform that converts vintage electronic circuit images (`.png`, `.jpg`, `.gif`, `.bmp`, `.webp`) into interactive **LTspice (`.asc`)**, **SPICE (`.cir`)**, **JSON topology**, and **Vector SVG** schematics — with persistent training-dataset archiving, a server-enforced **$1.00** download gate (Stripe Checkout + local Test Checkout mode), Electrical Rule Checks (ERC), and a built-in MNA analog circuit simulator.

## Key Capabilities

- **5.5 MB Offline YOLOv11n-Pose ONNX Detector (`backend/vision_model/`)**:
  - 20-class + 4-pin-keypoint pose model (`res`, `cap`, `polcap`, `ind`, `transformer`, `antenna`, `diode`, `zener`, `npn`/`pnp`/`njf`/`pjf`/`nmos`/`pmos`, `opamp`, `ic`, `voltage`, `gnd`, plus **`junction`** and **`crossing`**).
  - Pure `onnxruntime` CPU inference (~13 ms median per tile, zero PyTorch runtime dependency) with automatic overlapping tiling on dense sheets and keypoint-derived `R0`–`R270` rotations.
- **Deterministic Crossing-Aware Graph Tracing & OCR Fusion (`backend/recognition/`)**:
  - Combines neural component/pin/junction/crossing detections with raster-to-vector decomposition, unified multi-coil transformer detection, and offline RapidOCR RefDes / value / vintage part-number annotation (`2SC*`, `2SA*`, `2SK*`, `1S2473`, `TA7136P`, `WZ-140`, etc.).
  - Separates solid dot / T-junctions from insulated dotless 4-way `+` crossings to prevent false wire shorts.
  - Verified on 12 overlapping hi-res Pioneer SX-550 tiles against cached Gemini ground truth: **Micro Element F1 = `0.972`** (`224/226`), **Micro Connection F1 = `0.972`** (`530/558`, Precision `0.996`).
- **Upload, Training Archive & $1.00 Paid Download Website (`/`)**:
  - Drag-and-drop image upload with optional subcircuit cropping and instant Pioneer SX-550 demo tiles.
  - Persists uploaded schematics, normalized training crops, auto-generated YOLOv11n-pose pseudo-labels, and topology JSON under `data/training_store/<job_id>/` + SQLite `data/store.db` for future model training.
  - Renders the converted schematic live on an interactive zoom/pan canvas (with AI Detection & Pin Keypoint overlay, Wire Graph view, Ghost Scan underlay, and Dark Blueprint / White Paper themes).
  - Server-enforced **$1.00 USD** download gate (`HTTP 402` until paid) unlocking `.asc`, `.cir`, `.json`, `.svg`, and `.zip` bundle downloads via live **Stripe Checkout** (when `STRIPE_SECRET_KEY` is configured) or built-in **Test Checkout Mode** locally.
- **Full Interactive EDA & SPICE Simulator Workbench (`/workbench.html`)**:
  - Interactive 16-unit LTspice grid editor, ERC validator + auto-fix, DC Operating Point (`.op`), AC Bode sweep (`.ac`), Transient Oscilloscope (`.tran`), and `.asc` round-trip import/export.

## Quick Start

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
./.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 for the upload & $1 download storefront, or http://127.0.0.1:8000/workbench.html for the full interactive simulator workbench.

### Enabling Live Stripe $1.00 Checkout

By default, checkout runs in local **Test Checkout Mode** (no real card charged). To switch automatically to live Stripe Checkout:

```bash
export STRIPE_SECRET_KEY="sk_live_..."        # or sk_test_...
export STRIPE_WEBHOOK_SECRET="whsec_..."      # optional, verifies POST /api/payments/webhook
./.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

## Core Recognition Algorithm

For a complete, stage-by-stage technical walkthrough of the unified single-tile and multi-tile schematic recognition pipeline (Stages 0–8, coordinate spaces, ONNX model inventory, hybrid neural wire tracing, Steiner A* layout, semantic OCR labeling, and module-to-stage map), see [docs/RECOGNITION_ALGORITHM.md](docs/RECOGNITION_ALGORITHM.md).

## Original Schematics

Reference full-resolution receiver service-manual scans (`pioneer_sx550.png`, `pioneer_sx3700.jpg`, `yamaha_cr620.jpg`, `toshiba_sa725.jpg`, `pioneer_sx550_overview.jpg`) and vintage single-circuit `.gif` schematics live under `schematics/` (see `schematics/README.md`). Strictly held-out scans reserved for validation only live under `schematics/validation/`.

## Run Tests & Benchmark

```bash
./.venv/bin/pytest -v
./.venv/bin/python -m tests.tile_benchmark.validator
```

## Training Data & Retraining the ONNX Models

Training-data generation code lives under `training/datagen/`, unified with trainers and benchmarks behind `training/cli.py` (isolated from the lightweight runtime environment). See [training/README.md](training/README.md) and [training/DATA_GENERATION.md](training/DATA_GENERATION.md) for full instructions covering all four ONNX models (`pose`, `text`, `ocr`, `wire_field`).

```bash
python3 -m venv .venv-train
./.venv-train/bin/pip install torch torchvision ultralytics onnx onnxslim onnxruntime opencv-python-headless pillow pyyaml
./.venv/bin/python training/cli.py build-dataset --model all
./.venv/bin/python training/cli.py train --model pose
```
