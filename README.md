# RetroSchem — Vintage Circuit Schematic Converter, Simulator & $1 Download Storefront

An offline-capable **YOLOv11n-pose ONNX + deterministic crossing-aware graph tracing** web platform that converts vintage electronic circuit images (`.png`, `.jpg`, `.gif`, `.bmp`, `.webp`) into interactive **LTspice (`.asc`)**, **SPICE (`.cir`)**, **JSON topology**, and **Vector SVG** schematics — with persistent training-dataset archiving, a server-enforced **$1.00** download gate (Stripe Checkout + local Test Checkout mode), Electrical Rule Checks (ERC), and a built-in MNA analog circuit simulator.

## Key Capabilities

- **Four Offline ONNX Models (`backend/vision_model/` & `backend/ocr/`, <24 MB total, zero PyTorch runtime):**
  - **Extensible Multi-Class + 4-Keypoint `YOLOv11n-Pose` (10.9 MB):** Detects passives, polarized caps, tapped inductors, transformers, antennas, diodes/Zeners, BJTs/JFETs/MOSFETs, op-amps, DIP ICs, voltage sources, grounds, crystals/ceramic filters, `ext_port`, `ic_pin`, `switch_pin`, plus `junction`, `crossing`, and `cap_plus` marks with keypoint-derived rotations.
  - **Native 5-class `YOLOv11n-Text` (5.2 MB) + 47-token `electronics_ocr` CTC CRNN (3.3 MB):** 100% RapidOCR-free horizontal, dual-orientation vertical, and subscripted RefDes / value / vintage part-number OCR (`2SC*`, `2SA*`, `2SK*`, `1S2473`, `HA1137`, `TA7136P`, `WZ-140`) with surgical wire-preserving text removal.
  - **6-channel MobileNetV3-Small FP16 `wire_field.onnx` (3.7 MB):** Predicts directional `[wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline]` fields for wire-preserving PCB outline suppression, outward switch/rotary-wafer pin gating, and hybrid wire tracing.
- **Unified Single-Tile & Multi-Tile Recognition Pipeline (`backend/recognition/`, Stages 0–8):**
  - Runs local neural perception on adaptive symbol-scale tiles (with IC-safe spanning tiles and Non-Circuit Block rejection) and executes **global sheet-wide 2-layer `(H, V)` Voronoi-Kruskal wire tracing**, **3-pass PathFinder Steiner A* 16-unit grid routing**, and **5-pass global Hungarian semantic OCR labeling** (zero fabricated RefDes auto-numbering).
  - Separates solid solder junctions from insulated dotless 4-way `+` crossings (`no_switch_lat`), handles slide switches and circular rotary selector wafers via open-pin isolation & Kåsa ring extraction, and aligns coupled multi-winding transformers.
  - Verified on the 15-tile multi-brand Golden Eval benchmark (`Pioneer` / `Yamaha` / `Toshiba`): **Composite `0.9586`**, **Component F1 `0.9818`**, **Connection F1 `0.9877`**, **Value Accuracy `0.9780`**, **0 Hard-Negative FPs**, **0 Auto-Number Violations** (`1,280+` unit/DAG tests passing).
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
