"""
RetroSchem training-data generation, ground-truth labeling, and dataset assembly.

Layout:
  - `extract_tiles.py`     — Stage 1: slice IC-safe 33%-overlapping tiles from `schematics/` -> `training/sources/tiles/`
  - `labeling/`            — Stage 2: Gemini GT labeling, QA, coil relabeling & benchmark GT builders
  - `synth/`               — Stage 3a: procedural generators, offline teachers & shared synth/OCR primitives
  - `build_symbol_pose.py` — Stage 3b: 26-class YOLOv11n-Pose boxes (`training/scratch/symbol_pose/`)
  - `build_text_boxes.py`  — Stage 3b: 5-class YOLOv11n-Text boxes (`training/scratch/text_boxes/`)
  - `build_ocr_crops.py`   — Stage 3b: 46-char (+blank) ElectronicsCRNN crops (`training/scratch/ocr_crops/`)
  - `build_wire_masks.py`  — Stage 3b: 6-ch wire/junction/crossing/outline masks (`training/scratch/wire_masks/`)

See `training/DATA_GENERATION.md` for end-to-end recipes and `training/cli.py` for the unified CLI.
"""
