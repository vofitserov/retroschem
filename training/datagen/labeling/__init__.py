"""
Gemini ground-truth labeling, QA, coil-winding relabeling, and benchmark GT builders.

  - `label_tiles.py`             — 2-pass Gemini + adjudication + zoom GT labeling (`sources/tiles/` -> `sources/tile_labels/`)
  - `qa_tiles.py`                — QA overlays, inter-pass agreement & stratified sampling for `sources/tile_labels/`
  - `relabel_coils.py`           — Targeted Gemini per-winding coil & transformer relabeling
  - `verify_coil_orientation.py` — Pixel bulge-side orientation verifier/fixer for real coil windings (`ind`)
  - `build_transistor_gt.py`     — Gemini GT builder for `training/benchmarks/transistors/`
  - `build_check_set.py`         — 3-way adjudicated GT builder for held-out `training/benchmarks/regression/`
"""
