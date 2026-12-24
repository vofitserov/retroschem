# RetroSchem Training Data Generation Guide

This document explains where all training-data code lives, what each dataset contains, how zero-leakage splits are enforced, and the exact commands to generate or regenerate every dataset in the repository.

For the shorter CLI overview and model-training/promotion flow, see [training/README.md](README.md).

---

## 1. End-to-End Data Flow

```text
schematics/  (14 full-sheet Pioneer, Yamaha & Toshiba scans)
     │
     ▼  1. Slice overlapping, IC-safe tiles  (training/datagen/extract_tiles.py)
training/sources/tiles/  (1,000 PNGs [ignored] + manifest & caches [tracked])
     │
     ▼  2. 2-pass Gemini GT + adjudication + zoom  (training/datagen/labeling/label_tiles.py)
training/sources/tile_labels/  (900 train / 80 val / 20 held-out eval [tracked])
     │   ├── QA overlays & agreement  (qa_tiles.py)
     │   ├── Per-winding coil relabel (relabel_coils.py)
     │   └── Pixel bulge orientation  (verify_coil_orientation.py)
     │
     ├───────► 3a. pose       (build_symbol_pose.py) ──► training/scratch/symbol_pose/  ──► runs/symbol_pose/  ──► yolov11n_pose_circuit.onnx
     ├───────► 3b. text       (build_text_boxes.py)  ──► training/scratch/text_boxes/   ──► runs/text_boxes/   ──► yolov11n_text_circuit.onnx
     ├───────► 3c. ocr        (build_ocr_crops.py)   ──► training/scratch/ocr_crops/    ──► runs/ocr_crops/    ──► electronics_ocr.onnx
     ├───────► 3d. wire_field (build_wire_masks.py)  ──► training/scratch/wire_masks/   ──► runs/wire_masks/   ──► wire_field.onnx
     │
     └───────► 4. Benchmark GT sets (held out, never trained on)
                 ├── training/benchmarks/transistors/  (build_transistor_gt.py)
                 └── training/benchmarks/regression/      (build_check_set.py)

All real & synthetic datasets ──► training/cli.py catalog --rebuild ──► training/catalog.json ──► /training.html
```

Procedural generators and shared helpers in [training/datagen/synth/](datagen/synth/) feed directly into steps 3a–3d (`synth_circuits.py`, `outline_teacher.py`, `text_det_synth.py`, `ocr_synth.py`).

---

## 2. Code Layout

All scripts that generate, label, verify, or assemble training data live under `training/datagen/`, dispatched through the single CLI entrypoint [training/cli.py](cli.py). Model trainers (`training/train_*.py`, `training/wire_field_net.py`) stay in `training/`, and benchmark/evaluation scripts stay in `tools/`.

| Path | Stage | Role | Status |
| --- | --- | --- | --- |
| [training/cli.py](cli.py) | Entrypoint | Unified CLI (`tiles`, `label`, `build-dataset`, `catalog`, `prompts`, `train`, `eval`, `promote`, `rollback`) | Active |
| [training/pipeline/config.py](pipeline/config.py) | Shared config | Canonical paths, brand/schematic registry, real vs. synthetic registry, `load_all_exclusions()` | Active |
| [training/pipeline/datasets.py](pipeline/datasets.py) | Dispatcher | Registry mapping `cli.py` targets to scripts under `training/datagen/` | Active |
| [training/pipeline/catalog.py](pipeline/catalog.py) | Indexer | Pure-stdlib indexer generating `training/catalog.json` | Active |
| [training/pipeline/gemini_client.py](pipeline/gemini_client.py) | Client | Shared Vertex AI ADC / `GEMINI_API_KEY` client with structured-JSON retries | Active |
| [training/pipeline/prompts/](pipeline/prompts/) | Prompts | 15 versioned prompt templates (`labeling.py`, `ocr.py`, `transistor.py`, `evaluation.py`) | Active |
| [training/datagen/extract_tiles.py](datagen/extract_tiles.py) | 1. Extract | Slices 1,000 33%-overlapping, full-IC-safe tiles from `schematics/` | Active |
| [training/datagen/labeling/label_tiles.py](datagen/labeling/label_tiles.py) | 2. Label | 2-pass Gemini + adjudication + zoom GT labeling for `sources/tile_labels/` | Active |
| [training/datagen/labeling/qa_tiles.py](datagen/labeling/qa_tiles.py) | 2. QA | Renders overlays, measures inter-pass agreement, draws stratified QA samples | Active |
| [training/datagen/labeling/relabel_coils.py](datagen/labeling/relabel_coils.py) | 2. Relabel | Targeted Gemini per-winding coil & transformer decomposition across real datasets | Active |
| [training/datagen/labeling/verify_coil_orientation.py](datagen/labeling/verify_coil_orientation.py) | 2. Verify | Pixel bulge-side orientation verifier/fixer for real coil windings (`ind`) | Active |
| [training/datagen/labeling/build_transistor_gt.py](datagen/labeling/build_transistor_gt.py) | 2. Bench GT | Builds tile-mode & full-sheet-grid transistor GT in `training/benchmarks/transistors/` | Active |
| [training/datagen/labeling/build_check_set.py](datagen/labeling/build_check_set.py) | 2. Bench GT | Builds 3-way adjudicated GT for held-out `training/benchmarks/regression/` | Active |
| [training/datagen/synth/synth_circuits.py](datagen/synth/synth_circuits.py) | 3a. Synth | Procedural 26-class circuit scenes, coil specialists & pixel-exact wire-field masks (library + standalone CLI) | Active library / standalone CLI |
| [training/datagen/synth/outline_teacher.py](datagen/synth/outline_teacher.py) | 3a. Teacher | Offline 1D heuristic dotted/dashed/dash-dot outline teacher for 6-ch wire-field distillation | Active library |
| [training/datagen/synth/text_det_synth.py](datagen/synth/text_det_synth.py) | 3a. Synth | Shared 5-class text-detection synth/crop helpers (+ legacy v1 builder CLI → `dataset_text/`) | Shared library / legacy CLI |
| [training/datagen/synth/ocr_synth.py](datagen/synth/ocr_synth.py) | 3a. Synth | Shared OCR vocab, rendering, augmentation & `.npz` packing helpers (+ legacy harvester CLI → `scratch/ocr_crops_legacy/`) | Shared library / legacy CLI |
| [training/datagen/build_symbol_pose.py](datagen/build_symbol_pose.py) | 3b. Build | Builds leak-free 26-class YOLOv11n-Pose dataset | Active (`--model pose`) |
| [training/datagen/build_text_boxes.py](datagen/build_text_boxes.py) | 3b. Build | Builds leak-free 5-class YOLOv11n-Text dataset | Active (`--model text`) |
| [training/datagen/build_ocr_crops.py](datagen/build_ocr_crops.py) | 3b. Build | Builds leak-free 47-token ElectronicsCRNN packed crop dataset | Active (`--model ocr`) |
| [training/datagen/build_wire_masks.py](datagen/build_wire_masks.py) | 3b. Build | Builds leak-free 6-ch wire/junction/crossing/outline bit-packed dataset | Active (`--model wire_field`) |

---

## 3. Prerequisites & Environment Variables

- **Python environment (data generation & eval):** Use `./.venv/bin/python` (no PyTorch required).
  ```bash
  python3 -m venv .venv
  ./.venv/bin/pip install -r requirements.txt
  ```
- **Python environment (model training only):** `./.venv-train/bin/python` (auto-selected by `training/cli.py train`).
- **Gemini credentials** (required only for Gemini labeling/relabeling steps, not for dataset building):
  - Either Vertex AI Application Default Credentials (`gcloud auth application-default login`) with `GOOGLE_CLOUD_PROJECT` (defaults to `vofitserov-retroschem-test`), or `GEMINI_API_KEY`.
  - Optional model override: `RETROSCHEM_GEMINI_MODEL` (defaults to `gemini-4-neon`).
- **Working from a Git worktree:** Set `RETROSCHEM_DATA_ROOT=/path/to/main/checkout` so builders find gitignored PNG tile caches without duplicating them.
- **Optional crystal template crops** (only required for `extract_tiles.py --phase harvest`, `refine_crystals`, or `all`): Set `RETROSCHEM_CRYSTAL_2PIN_REF` and `RETROSCHEM_CRYSTAL_3PIN_REF` to the 2-pin (`T103`) and 3-pin (`Z101 10.7MM`) reference PNG paths.

---

## 4. Quick Reference: What to Build

| Output path | Purpose / Model | Command | Key Inputs | Git Status |
| --- | --- | --- | --- | --- |
| `training/sources/tiles/` | Base 1,000 real IC-safe tiles | `training/cli.py tiles -- --phase slice` | `schematics/`, tracked `_sheet_pass_cache/` | Manifest/caches tracked (19 files); `images/` & `auto_labels/` ignored |
| `training/sources/tile_labels/` | Audited real GT (900/80/20) | `training/cli.py label --target tiles` | `training/sources/tiles/images/`, Gemini API | Manifest/labels/oracle/yolo/ocr tracked; `raw/`, `overlays/`, `yolo/*/images/`, `ocr/crops/`, logs ignored |
| `training/scratch/symbol_pose/` | `yolov11n_pose_circuit.onnx` (26-class, 4-kpt) | `training/cli.py build-dataset --model pose` | `sources/tile_labels/labels/`, `sources/tiles/images/`, `synth_circuits.py` | Ignored (disposable) |
| `training/scratch/text_boxes/` | `yolov11n_text_circuit.onnx` (5-class text) | `training/cli.py build-dataset --model text` | `sources/tile_labels/`, `sources/ocr_labels/`, `text_det_synth.py` | Ignored (disposable) |
| `training/scratch/ocr_crops/` | `electronics_ocr.onnx` (46 chars + blank) | `training/cli.py build-dataset --model ocr` | `sources/tile_labels/ocr/`, `sources/ocr_labels/`, `ocr_synth.py` | Ignored (disposable) |
| `training/scratch/wire_masks/` | `wire_field.onnx` (6-ch wire/outline field) | `training/cli.py build-dataset --model wire_field` | `sources/tile_labels/`, `sources/tiles/images/`, `synth_circuits.py`, `outline_teacher.py` | Ignored (disposable) |
| `training/scratch/synth_scenes/` | Standalone synthetic pose scenes | `python training/datagen/synth/synth_circuits.py` | Procedural (`sources/synth_ic_tiles/` optional) | Ignored (disposable) |
| `training/benchmarks/transistors/` | Held-out transistor benchmark GT | `training/cli.py label --target transistors` | `sources/tiles/`, `schematics/`, Gemini API | Manifest/GT tracked; `overlays/`, `sheet_tiles/` ignored |
| `training/benchmarks/regression/` | Held-out 19-tile regression GT | `training/cli.py label --target checkset` | `sources/tiles/`, Gemini API | Annotations/manifest tracked; `overlays/`, `resampled/` ignored |
| `training/catalog.json` | Web UI unified catalog index | `training/cli.py catalog --rebuild` | All real & synthetic dirs in `DATASET_REGISTRY` | Tracked |

To build all four model inputs sequentially (requires `sources/tiles/images/` and `sources/tile_labels/` on disk):

```bash
./.venv/bin/python training/cli.py build-dataset --model all
```

Pass `--dry-run` before `--` on any `training/cli.py` command to preview the exact underlying command without running it.

---

## 5. Step-by-Step Generation Recipes

### 5.1 Extract Overlapping IC-Safe Real Tiles (`training/sources/tiles/`)

**Script:** [training/datagen/extract_tiles.py](datagen/extract_tiles.py) (`training/cli.py tiles`)

Covers the 14 full-sheet vintage receiver scans in `schematics/` (Pioneer: `sx550`, `sx626`, `sx727`, `sx750`, `sx780`, `sx3700`; Yamaha: `cr600`, `cr620`, `cr800`, `cr1020`; Toshiba: `sa304`, `sa400`, `sa500`, `sa725`).

Phases (`--phase`):
- `catalog` — Detects page orientation, runs 2-scale YOLO + IC-frame snapping, writes `_sheet_pass_cache/*.json` and `sheet_ic_catalog.json`.
- `slice` — Solves 33%-overlapping windows with zero split ICs (`margin >= max(120, 0.22 * max(w, h))`) and zero overlap with `benchmarks/golden`, selects 1,000 tiles (`900 train / 100 val`), writes lossless PNGs to `training/sources/tiles/images/` and `tile_plan.json`.
- `harvest` — Runs parallel auto-labeling + crystal template mining into `auto_labels/`, `crystal_candidates.json`, and `manifest.json` (requires `RETROSCHEM_CRYSTAL_2PIN_REF` and `RETROSCHEM_CRYSTAL_3PIN_REF`).
- `refine_crystals` — Fast crystal NCC/regex re-mine on cached `auto_labels/`.
- `verify` — Asserts exact count = 1,000, zero split ICs, zero `benchmarks/golden` leakage, and zero train/val spatial overlap; writes `verification_report.json`.
- `all` — Runs `catalog` → `slice` → `harvest` → `verify`.

```bash
# On a fresh clone: regenerate gitignored training/sources/tiles/images/ from tracked _sheet_pass_cache/
./.venv/bin/python training/cli.py tiles -- --phase slice

# Verify invariants without re-running harvest
./.venv/bin/python training/cli.py tiles -- --phase verify

# Full rebuild from scratch (e.g., after adding a new schematic to schematics/)
RETROSCHEM_CRYSTAL_2PIN_REF=/path/to/t103.png \
RETROSCHEM_CRYSTAL_3PIN_REF=/path/to/z101.png \
  ./.venv/bin/python training/cli.py tiles -- --phase all --workers 6 --force
```

---

### 5.2 Generate, Audit & Refine Ground Truth (`training/sources/tile_labels/`)

Requires `training/sources/tiles/images/` and `training/sources/tiles/manifest.json`. The repo already tracks the finalized 1,000-tile ground truth (`900 train / 80 val / 20 held-out eval`; see [training/sources/tile_labels/QA.md](sources/tile_labels/QA.md)), so you only need to re-run these commands when adding/relabeling tiles.

#### Label tiles with Gemini (resumable & cached)
**Script:** [training/datagen/labeling/label_tiles.py](datagen/labeling/label_tiles.py)

Runs 2 independent component/text passes, adjudicates disagreements, zoom-verifies rare/ambiguous symbols (transistors, coils, crystals, ICs, polcaps), and exports `labels/`, `oracle/`, `yolo/`, `ocr/`, `overlays/`, and `manifest.json`.

```bash
# Pilot run on 30 stratified tiles
./.venv/bin/python training/cli.py label --target tiles -- --pilot 30

# Label all remaining tiles (resumes from raw/ cache)
./.venv/bin/python training/cli.py label --target tiles

# Label specific tile IDs (add --force to bypass cache)
./.venv/bin/python training/cli.py label --target tiles -- --only pioneer_sx550_tr_001 toshiba_sa725_tr_012

# Re-merge from cached raw/ responses or regenerate exports only (no Gemini calls)
./.venv/bin/python training/cli.py label --target tiles -- --rebuild
./.venv/bin/python training/cli.py label --target tiles -- --export-only

# Print audit statistics
./.venv/bin/python training/cli.py label --target tiles -- --stats
```

#### Run QA checks (no Gemini calls)
**Script:** [training/datagen/labeling/qa_tiles.py](datagen/labeling/qa_tiles.py)

```bash
./.venv/bin/python training/cli.py label --target qa -- agree
./.venv/bin/python training/cli.py label --target qa -- sample --frac 0.05
./.venv/bin/python training/cli.py label --target qa -- overlay --tiles pioneer_sx550_tr_001 --out /tmp/qa_overlays
```

#### Relabel coil windings & verify orientation
**Scripts:** [training/datagen/labeling/relabel_coils.py](datagen/labeling/relabel_coils.py), [training/datagen/labeling/verify_coil_orientation.py](datagen/labeling/verify_coil_orientation.py)

Decomposes multi-winding coils/transformers into independent `ind` boxes (class `3`, 4 keypoints `p0, p1, tap1, tap2`, right-hand-rule loop bulge side; class `4` `transformer` retired) and verifies `p0 -> p1` against actual pixel ink.

```bash
# Preview tiles/clusters without calling Gemini
./.venv/bin/python training/cli.py label --target relabel_coils -- --dry-run

# Run targeted coil relabeling (restrict with --datasets, --only, or --limit)
./.venv/bin/python training/cli.py label --target relabel_coils -- --workers 12

# Read-only pixel bulge-side audit, then apply fixes if needed
./.venv/bin/python training/cli.py label --target verify_coils -- --check
./.venv/bin/python training/cli.py label --target verify_coils -- --fix
```

---

### 5.3 Pose Dataset — `yolov11n_pose_circuit.onnx` (`pose`)

**Script:** [training/datagen/build_symbol_pose.py](datagen/build_symbol_pose.py)
**Default output:** `training/scratch/symbol_pose/` (`data.yaml`, `images/`, `labels/`)

Builds a leak-free **26-class, 4-keypoint** (`kpt_shape=[4, 3]`) YOLO-Pose dataset:
- Classes (`0..25`): `res`, `cap`, `polcap`, `ind`, `transformer` *(retired — 0 boxes emitted)*, `antenna`, `diode`, `zener`, `npn`, `pnp`, `njf`, `pjf`, `nmos`, `pmos`, `opamp`, `ic`, `voltage`, `gnd`, `junction`, `crossing`, `varres`, `varcap`, `cap_plus`, `ext_port`, `ic_pin`, `crystal`.
- **Dual-view real supervision** from `sources/tile_labels` (`train` / `val`): raw scan (text intact) + GT-box text-erased grayscale (`no_text_gray`, matching runtime `layers.py` where dotted outlines remain intact).
- **Oversampling & zoom crops** (train only) for crystals, 45° diode bridges, rare semiconductors, `ic_pin`, and `ext_port`.
- **Pure hard negatives** (optional, ingested automatically if present and non-leaking) from `staging/hard_negatives/`, `dataset_v6/` (`shn_*`, `mhn_*`, `hn23_*` empty-label files), and `multi_brand_tiles/`.
- **Specialist synthetics** (via `synth_circuits.py`) for crystals, diode bridges, external ports, circled ICs, hard negatives, coils, long multi-tap coils, and rare classes (`pjf`, `pmos`, `voltage`, `antenna`).

```bash
# Default build
./.venv/bin/python training/cli.py build-dataset --model pose

# Custom output directory or specialist counts (showing defaults)
./.venv/bin/python training/cli.py build-dataset --model pose -- \
  --out training/scratch/symbol_pose \
  --spec-crystal 280 --spec-bridge 80 --spec-extport 120 --spec-circled-ic 160 \
  --spec-hn 110 --spec-coil 200 --spec-coil-val 16 \
  --spec-long-coil 240 --spec-long-coil-val 20 \
  --synth-rare 240 --synth-val 44 --workers 8 --seed 8080
```

---

### 5.4 Text Detection Dataset — `yolov11n_text_circuit.onnx` (`text`)

**Script:** [training/datagen/build_text_boxes.py](datagen/build_text_boxes.py) (reuses helpers from [text_det_synth.py](datagen/synth/text_det_synth.py))
**Default output:** `training/scratch/text_boxes/` (`data.yaml`, `images/`, `labels/`)

Builds a leak-free **5-class** native-scale YOLO detection dataset:
- Classes (`0..4`): `text_H`, `text_V`, `text_sub_H`, `text_sub_V`, `text_prose`.
- Combines `sources/tile_labels` train tiles, leak-free `sources/ocr_labels` train tiles, and targeted synthetic 640×640 vintage schematic text tiles (prose banners/tables, subscripts, pin numbers, crystal frequencies, circuit-only hard negatives).
- Enforces **5-way zero-leakage** (tile ID + SHA-256 + 24 px-margin bbox) against `benchmarks/golden`, `tests/tile_benchmark/tiles_sx550_hires`, `sources/ocr_labels` val (10 tiles), `sources/tile_labels` eval (20 tiles), and `sources/tile_labels` val (80 tiles, used for val only).

```bash
# Default build (--synth-train 1400 --synth-val 80 --seed 2026)
./.venv/bin/python training/cli.py build-dataset --model text

# Custom counts / output
./.venv/bin/python training/cli.py build-dataset --model text -- \
  --out-dir training/scratch/text_boxes --synth-train 1400 --synth-val 80 --workers 8 --seed 2026
```

---

### 5.5 OCR Recognition Dataset — `electronics_ocr.onnx` (`ocr`)

**Script:** [training/datagen/build_ocr_crops.py](datagen/build_ocr_crops.py) (reuses vocab/renderers/packing from [ocr_synth.py](datagen/synth/ocr_synth.py))
**Default output:** `training/scratch/ocr_crops/` (`train_packed.npz`, `val_packed.npz`, `real_val_packed.npz`)

Builds a leak-free **47-token CTC** crop dataset (46 characters `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/.+- μΩ(),` + CTC blank):
- Multi-view crops from `sources/tile_labels/ocr/train.jsonl` (raw tight, border-stripped, margin-jittered, with targeted oversampling on hard scans like `yamaha_cr800`, `yamaha_cr600`, `yamaha_cr1020`, `toshiba_sa400`, `pioneer_sx750`, `pioneer_sx727`, vertical text, and part numbers).
- Leak-free real crops from `sources/ocr_labels/crops_train.jsonl` and `staging/accepted_ocr` (if present).
- Domain-matched synthetic crops + booster crops (crystal frequencies/RefDes, JIS part numbers, scan degradations) + sideways/wire/symbol blank negatives.
- Disjoint real validation split (`real_val_packed.npz`) from `sources/tile_labels/ocr/val.jsonl` (80 tiles), under the same **5-way zero-leakage** check as `text`.

```bash
# Default build
./.venv/bin/python training/cli.py build-dataset --model ocr

# Custom counts (showing defaults)
./.venv/bin/python training/cli.py build-dataset --model ocr -- \
  --out-dir training/scratch/ocr_crops \
  --num-synth-train 14000 --num-synth-boost 4500 --num-synth-val 2000 \
  --num-neg-train 1600 --seed 2026
```

---

### 5.6 Wire-Field Dataset — `wire_field.onnx` (`wire_field`)

**Script:** [training/datagen/build_wire_masks.py](datagen/build_wire_masks.py) (reuses [synth_circuits.py](datagen/synth/synth_circuits.py) and [outline_teacher.py](datagen/synth/outline_teacher.py))
**Default output:** `training/scratch/wire_masks/` (`synth_train/`, `synth_val/`, `real_train/`, `real_val/`, `manifest.json`, `distill_qa_mosaic.png`)

Builds a leak-free **6-channel** dense wire/junction/crossing/outline dataset (`schema_version: 2`, ~820 MB for default 3,500 synth + all clean real tiles; ~2 min on 4 workers):
- **Synthetic mix** (`synth_train`, `synth_val`): 40% general Manhattan scenes, 20% coil specialists, 40% hard-wire specialists with pixel-exact masks.
- **GT-distilled real tiles** (`real_train`, `real_val`): distilled from `sources/tile_labels` via GT-constrained `trace_pin_connectivity`, with unverified traced nets / unexplained ink masked in `ignore_mask` and non-wire dotted/dashed outlines distilled via `outline_teacher.detect_dotted_dashed_outlines`.
- **Storage format:** `<id>.jpg` (q=95) + `<id>_labels.png` (lossless 1-channel bit-packed `uint8` PNG):
  - `bit 0`: `wire_H` · `bit 1`: `wire_V` · `bit 2`: `wire_diag` · `bit 3`: `junction` · `bit 4`: `crossing` · `bit 5`: `comp_body_mask` · `bit 6`: `ignore_mask` · `bit 7`: `non_wire_outline`.
- **Extra exclusions** beyond `load_all_exclusions()`: also excludes `benchmarks/external_ports`, `benchmarks/transistors`, `val80`, and the 4 shifted `HA1137` audit tiles from `real_train`.

```bash
# Fast smoke build (12 synth train, 4 synth val, 4 real train, 2 real val)
./.venv/bin/python training/cli.py build-dataset --model wire_field -- --out-dir /tmp/wf_smoke --smoke

# Full 6-channel build (default output: training/scratch/wire_masks/)
./.venv/bin/python training/cli.py build-dataset --model wire_field

# Custom output directory or counts
./.venv/bin/python training/cli.py build-dataset --model wire_field -- \
  --out-dir training/scratch/wire_masks_exp --n-synth 3500 --synth-val 200 --workers 4
```

*(Note: Any older local `training/wire_field_dataset/` created before the 6-channel upgrade has `schema_version: 1` without bit 7 `non_wire_outline` and is safe to delete locally.)*

---

### 5.7 Standalone Synthetic & Legacy v1 Builders

These live under [training/datagen/synth/](datagen/synth/) and are primarily imported as shared libraries by the active builders above, but still expose standalone CLIs:

```bash
# Pure synthetic 26-class pose scenes -> training/scratch/synth_scenes/ (also supports --coil-specialist N)
./.venv/bin/python training/datagen/synth/synth_circuits.py --train 2800 --val 300 --out training/scratch/synth_scenes --clean

# Legacy v1 5-class text-detection dataset -> training/dataset_text/ (superseded by --model text)
./.venv/bin/python training/datagen/synth/text_det_synth.py --out-dir training/dataset_text

# Legacy v1 OCR crop dataset -> training/scratch/ocr_crops_legacy/ (superseded by --model ocr)
./.venv/bin/python training/datagen/synth/ocr_synth.py
```

---

### 5.8 Held-Out Benchmark GT Sets

- **Transistor orientation benchmark** (`training/benchmarks/transistors/`; see [README](benchmarks/transistors/README.md)):
  ```bash
  ./.venv/bin/python training/cli.py label --target transistors -- --workers 8
  ./.venv/bin/python training/cli.py label --target transistors -- --sheet-grid --verify
  ```
- **Check set v1** (`training/benchmarks/regression/`, 19 held-out tiles):
  ```bash
  ./.venv/bin/python training/cli.py label --target checkset -- --workers 6
  # Optional resampled copies (x0.6 / x2) for scale-normalization eval (gitignored):
  ./.venv/bin/python tools/tune_scale_params.py resample
  ```
- **Frozen / manually curated sets (do NOT overwrite or train on):**
  - `training/benchmarks/golden/` — 15 frozen composite benchmark tiles.
  - `training/benchmarks/coils/` — 15 frozen real coil-winding tiles (56 complete windings; see [README](benchmarks/coils/README.md)).
  - `training/benchmarks/external_ports/` — 50 curated real external-port examples (`port_bench.py`).

### 5.9 Supporting Curated Tile Pools

Tracked in Git (manifests/annotations/labels kept; large raw PNGs/overlays gitignored) and surfaced in `/training.html`:
- `training/multi_brand_tiles/` — earlier 172-tile curated batch across Pioneer SX-550, Yamaha CR-620, and Toshiba SA-725 (stays at its root path because frozen `benchmarks/golden/manifest.json` references it, and its hard negatives are still optionally read by `build_symbol_pose.py`).
- `training/sources/ocr_labels/` — 78 tiles (`68 train / 10 frozen val`) with exhaustive two-pass Gemini OCR boxes/crops (still consumed by `build_text_boxes.py` and `build_ocr_crops.py`).
- `training/sources/synth_ic_tiles/` — 12 Gemini-generated synthetic DIP/SIP IC tiles (tracked, marked `origin = "synthetic"`).

---

## 6. Rebuilding the Unified Catalog & Editing Labels

`training/catalog.json` indexes all real-schematic and synthetic datasets (strictly separated by `origin`) and powers the Web UI at `http://localhost:8000/training.html` (where you can browse by brand/model/split, inspect pipeline layers, and edit YOLO-pose labels inline).

```bash
./.venv/bin/python training/cli.py status
./.venv/bin/python training/cli.py catalog --rebuild
```

To inspect or dump any of the 15 versioned Gemini prompt templates:

```bash
./.venv/bin/python training/cli.py prompts --list
./.venv/bin/python training/cli.py prompts --show tiles1000_components
```

---

## 7. Adding a New Schematic Scan

1. Place the native-resolution scan in `schematics/` using `brand_model.ext` naming (or `schematics/validation/` if strictly held-out; see [schematics/README.md](../schematics/README.md)).
2. Register the `schematic_id` and filename in [training/pipeline/config.py](pipeline/config.py) (`SCHEMATIC_MODEL_NAMES`, `_SCHEMATIC_FILE_TO_ID`, and `BRAND_REGISTRY` for a new manufacturer).
3. Add a `ScanSpec` entry to `ALL_14_SCANS` in [training/datagen/extract_tiles.py](datagen/extract_tiles.py).
4. Run tile extraction (`--phase all --force`), Gemini labeling (`label --target tiles`), and QA (`label --target qa -- agree`).
5. Rebuild the model datasets you need (`build-dataset --model pose|text|ocr|wire_field`) and refresh `training/catalog.json` (`catalog --rebuild`).

---

## 8. Hand-Off to Training, Evaluation & Promotion

After building inputs into `training/scratch/`, run training with `training/cli.py train` (auto-selects `.venv-train`). Every trainer now defaults directly to its matching `training/scratch/<name>/` input and writes checkpoints under `training/runs/<name>/`:

```bash
# 1. Pose       (reads training/scratch/symbol_pose/data.yaml -> runs/symbol_pose/)
./.venv/bin/python training/cli.py train --model pose

# 2. Text boxes (reads training/scratch/text_boxes/data.yaml  -> runs/text_boxes/)
./.venv/bin/python training/cli.py train --model text

# 3. OCR crops  (reads training/scratch/ocr_crops/            -> runs/ocr_crops/ via --save-pt)
./.venv/bin/python training/cli.py train --model ocr -- --save-pt training/runs/ocr_crops/best.pt

# 4. Wire masks (reads training/scratch/wire_masks/           -> runs/wire_masks/; keep --workers 0 on macOS MPS)
./.venv/bin/python training/cli.py train --model wire_field -- --workers 0
```

Side-by-side Gemini layout evaluations (`tools/ablate.py` and `training/run_self_improve_layout_loop.py`) also write into `training/runs/layout_eval/` (all gitignored).

Then run benchmark gates and promote only if all gates pass:

```bash
./.venv/bin/python training/cli.py eval --suite all
./.venv/bin/python training/cli.py promote --model pose --candidate training/staging/candidates/yolov11n_pose_v8_iter1.onnx --dry-run
```

---

## 9. Zero-Leakage Exclusions & `.gitignore` Policy

[training/pipeline/config.py](pipeline/config.py) (`load_all_exclusions()`) aggregates tile IDs, image SHA-256 hashes, and parent-sheet exclusion rectangles across:
1. `training/benchmarks/golden/manifest.json` (15 frozen tiles)
2. `training/sources/tile_labels/manifest.json` (`split == "eval"`, 20 held-out tiles)
3. `training/sources/ocr_labels/manifest.json` (`split == "val"`, 10 frozen OCR tiles)
4. `training/benchmarks/coils/manifest.json` (15 frozen coil-winding tiles)

Individual builders add stricter exclusions where required (e.g., `text` and `ocr` add `tests/tile_benchmark/tiles_sx550_hires` and keep `val80` strictly out of train; `wire_field` also excludes `port_bench`, `transistor_bench`, `val80`, and the 4 shifted `HA1137` tiles).

All disposable generated inputs and run outputs live under `training/scratch/`, `training/runs/`, and `training/staging/` — all 100% gitignored in [.gitignore](../.gitignore), along with `sources/tiles/images/`, `sources/tiles/auto_labels/`, `sources/tile_labels/raw/`, legacy `dataset*`/`wire_field_dataset/`, and `*.pt`. Only code, lightweight manifests, annotations, prompts, and promoted ONNX weights are committed to Git.
