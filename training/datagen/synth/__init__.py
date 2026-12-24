"""
Procedural synthetic data generators, offline teachers, and shared dataset primitives.

  - `synth_circuits.py`  — 26-class vintage schematic scenes, coil specialists & pixel-exact wire-field masks
  - `outline_teacher.py` — Offline 1D heuristic dotted/dashed outline teacher for 6-ch wire-field distillation
  - `text_det_synth.py`  — Shared 5-class text-detection synth & crop helpers (used by `build_text_boxes.py`)
  - `ocr_glyphs.py`      — Vintage JIS/Leroy vector & PIL font glyph renderers
  - `ocr_augment.py`     — OCR crop resizing, border-stripping, scan augmentation & negative generators
  - `ocr_synth.py`       — Shared OCR vocab, synthetic label sampling & `.npz` packing helpers (used by `build_ocr_crops.py`)
"""
