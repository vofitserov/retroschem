# Original Schematics

Drop original, full-resolution schematic images here.

## Folder Layout

- **`schematics/`** — Original schematic scans for conversion, evaluation, and training/dataset expansion.
  - Full-sheet receiver service manuals: `pioneer_sx550.png`, `pioneer_sx550_overview.jpg`, `pioneer_sx3700.jpg`, `yamaha_cr620.jpg`, `toshiba_sa725.jpg`
  - Vintage single-circuit `.gif` reference schematics: `esp_p06-f0.gif`, `esp_p06-f1.gif`, `esp_p202-f1.gif`, `esp_p202-f2.gif`, `esp_p37-fig1.gif`, `esp_p88-f1.gif`, `te_BlockingOscillator.gif`, `te_BuckRegulator.gif`, `te_PhaseShiftOsc-2.gif`
- **`schematics/validation/`** — Strictly held-out original schematics reserved for validation and benchmarking only (never used for training or tuning).

## Guidelines

- **Keep native resolution:** Use the highest-resolution original scan available (`.png`, `.jpg`, `.jpeg`, `.gif`, `.webp`, `.bmp`); avoid pre-downscaling.
- **Naming:** Descriptive filenames like `brand_model_section.png` (e.g. `marantz_2230_power_amp.png`).
