# Transistor orientation / pin-side benchmark GT

Built by `training/datagen/labeling/build_transistor_gt.py` (Gemini `gemini-4-neon`, Vertex project `vofitserov-retroschem-test`).
Scored by `tools/transistor_bench.py`.

- `manifest.json` + `gt/` — 175 tiles_1000 tiles (all tiles of toshiba_sa725 / yamaha_cr620 / pioneer_sx550,
  the check_set_v1 tiles, other val tiles with transistors, and the 2 most transistor-rich train tiles of every
  other sheet). Used by tile mode.
- `sheet_manifest.json` + `sheet_gt/` — a full-coverage 1400 px / 1000 px-stride grid over the upright
  toshiba_sa725, yamaha_cr620 and pioneer_sx550 sheets (native coords in `native_xyxy`). tiles_1000 only
  covers selected regions, so `--full` mode uses this grid for full-sheet recall. Tile PNGs are regenerated into
  `sheet_tiles/` (gitignored).
- `raw*/` — the raw Gemini passes (`pass1`, `pass2`, `adjudicated`, `zoom1`, `zoom2`).

Labeling: 2 independent tile-level passes, an adjudication pass on any disagreement (count, type or a terminal
side), then a zoomed verification pass (crop of every transistor from the native-resolution sheet, read twice).
If both zoomed reads agree they set the final type and sides (`verify: agree | corrected_by_zoom`); if they
disagree the tile read is kept (`zoom_disagree_kept_tile_read`, confidence lowered).

Per terminal `side` (L/R/U/D, image coordinates, U = up) = the direction the lead/wire travels when it LEAVES
the symbol body (circle boundary, or end of the base / angled C-E stub). `exit_x_norm/exit_y_norm` is where it
leaves. FET terminals are G/D/S (the bench maps them to B/C/E roles).

Known GT limitations: npn/pnp polarity of very small/blurry arrows can be ambiguous (e.g. yamaha_cr1020 TR114);
3SK45 dual-gate MOSFETs are labeled njf; dual transistors (Q1-a/Q1-b) are separate instances.
