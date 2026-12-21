# NN-first recognition: target architecture, heuristic inventory & measurements

Status: completed design & measurement record for branch `nn-first` (base `732c16d`).
Primary decision set: the 1000-tile labeled set (`training/tiles_1000_gt/manifest.json`, `tools/eval_tiles1000.py`, complete frozen 100-tile `default100` = 20 `eval` + 80 `val` tiles).
Secondary gates: Frozen Golden Eval (`0.9593`), check set v1 (`c_f1 0.9147`, `n_f1 0.7508`, `rare 0.8182`), transistor tile bench (175 tiles, 261 GT), external-port bench (50 ports), Gemini layout eval (20 held-out tiles), fast pytest, slow full-sheet + IC-pin pytest, `pyflakes`.

---

## 1. Current dual-pipeline architecture

Two pipelines exist today and duplicate several rules:

| Stage | Layered path (images ≤ 2200 px) | Large-sheet path (> 2200 px) |
|---|---|---|
| Pre-process | `cv_pipeline._preprocess_vintage_image` | `detect_page_orientation_90` + `tiler.estimate_symbol_scale_and_plan_tiles` |
| Text | Layer 2 `extract_text_layer` (OCR + pass-1/pass-2 text removal + intersection healing) | `annotate_stage.annotate_with_ocr` (local crops via `ocr/extract_local.py` + `ocr/rescue.py`) |
| Components | Layer 3: NN on text-free canvas + `fusion.fuse_vision_and_vector_geometry` + pixel diode/bridge verifiers | `detect_stage.run_tiled_vision` (tiled NN + stitch) + `detect_missed_bridge_diodes` + `verify_diode_polarity` |
| IC pins | `ic_pin_extractor.enrich_ic_elements_with_pins` | `ic_stage.refine_ic_frames` + `extract_ic_pins` (same extractor, extra pink-halftone/frame rules) |
| Wires | Layer 4 `extract_line_layer` → `graph_tracer.trace_pin_connectivity` | `tile_trace.py` per tile + `stitching.py` |
| Ports | `external_ports.detect_external_edge_ports` (NN `ext_port` + deterministic hollow posts) | Same function per tile |
| Labels | Stage 5 `label_circuit_from_layers` (`ocr/associate*`) | `annotate_stage` (`ocr/large_sheet.py`) + `project_stage` |

Routing small images through `large_sheet/` was previously attempted and dropped golden `0.957 -> 0.778`. Section 6 evaluates the reverse unification (layered pipeline per tile + stitching).

---

## 2. Target NN-first architecture

```mermaid
flowchart LR
  A["Input image"] --> B["Scale normalise (symbol/text size; @scaler)"]
  B --> C["Tile plan (1 tile if small; overlapping tiles if > 2200 px)"]
  C --> D["Per tile: NN detect (components + keypoints + ic_pin + ext_port + junction/crossing + cap_plus) + OCR"]
  D --> E["Per tile: text erase -> wire tracing (rules R1-R3)"]
  E --> F["Stitch (if >1 tile): keep-core dedupe + seam wire pairing + sheet OCR"]
  F --> G["Pin-to-wire binding (rule R4)"]
  G --> H["OCR association (rules R5-R6) + fuzzy part lexicon (rule R7)"]
  H --> I["SchematicModel + SPICE/LTspice netlist"]
```

Design principles:
1. **Single source of components = the NN.** Component class, bbox, orientation, and pin keypoints come from the detector (`ic_pin`, `ext_port`, `junction`, `crossing`, `cap_plus`, transistor/opamp/crystal/passive keypoints). Pixel code may *measure* local geometry (snap an IC wall, fit a transistor body circle, verify a lead wire); it should not invent components or silently flip classes.
2. **Seven explicit, documented, scale-relative rules** (expressed in `ScaleContext.stroke_w` / `symbol_px` / `text_h`):
   - **R1 Wire & outline separation:** Layer 1 removes periodic dotted/dashed module outlines while healing crossing solid wires; Layer 2 erases recognized text while healing intersections; Layer 4 extracts orthogonal wire segments directly on the cleaned ink mask (no legacy symbol-shape vectorization).
   - **R2 Junction vs crossing topology:** An NN `junction` dot or a 3-way T-contact joins nets; an NN `crossing` or dotless 4-way X stays insulated.
   - **R3 Collinear gap closing:** Short collinear breaks (`<= k·stroke_w`) bridge only when not crossing a component body.
   - **R4 Pin-to-wire binding:** Each NN pin keypoint binds to the wire touching along its lead direction within `r·stroke_w`; unconnected pins stay unconnected.
   - **R5 OCR-to-component association:** RefDes, value, and part-number tokens bind by type-compatibility table and symbol-scaled proximity; unclaimed tokens become non-SPICE notes.
   - **R6 Port labels:** Text nearest an `ext_port` keypoint on its outward side names the external terminal.
   - **R7 Part-number normalization:** One OCR-confusion-weighted edit-distance matcher (`backend/ocr/fuzzy_part.py`) against `_KNOWN_PART_HINTS` (`backend/ocr/parts.json` + `VINTAGE_MODELS`), replacing per-brand regex tables.
3. **One pipeline for all sizes:** Small images run 1 tile; large sheets run overlapping layered tiles (`backend/vector_decomp/tiled_layered.py`, currently behind `CVOptions.unified_tiling = False`) plus keep-core stitching and sheet-level OCR association.
4. **Data beats heuristics:** Every rescue kept today has an explicit retrain requirement in §4 specifying which 1000-tile labels/classes will let us delete it next.

---

## 3. Complete heuristic inventory & decisions

Legend: **REMOVED** = deleted on `nn-first`; **KEPT** = measured essential on `eval_tiles1000` / golden / port / slow tests (retrain ticket in §4); **OPT-IN** = landed behind flag.

| # | Heuristic / module | What it did | Replacement | Action on `nn-first` |
|---|---|---|---|---|
| H0 | `vectorizer.vectorize_schematic` in Layer 3 (`vectorizer.py`, 4,358 LOC) | Legacy raster-to-vector triangles/circles/rects/arcs/polylines/LSD/junctions | NN `junction`/`crossing` + Layer-4 `graph_tracer` + `stroke_width` (R1–R2) | **REMOVED** from recognition; `vectorizer.py` slimmed to 285 LOC (**-4,009 LOC**); diagnostic `VectorGraph` populated from Layer 4 |
| H1 | `ocr/repair.py` 15 brand-specific `_pn_repair_*` steps | Hard-coded Pioneer/Yamaha/Toshiba/Hitachi/Fuji part-number regex tables | Rule R7: `ocr/fuzzy_part.py` confusion-matrix matcher against `parts.json` | **REMOVED** 15 steps (**-36 net LOC**); `default100 pn_em` `+0.0073` vs `main` |
| H2 | `fusion._is_switch_hole_ind_fp` | Drop `ind` FP enclosing ≥2 circular holes | NN switch hard negatives | **REMOVED** (-40 LOC; bit-identical on all 94/100 tiles & benches) |
| H3 | `fusion._reconcile_vision_variable_passives_pixel` | Pixel arrow check demoting `varres`/`varcap` | NN `varres`/`varcap` + `W` kp | **REMOVED** (-75 LOC; `varres` F1 `+0.0413` on 94 tiles; `variable_passive_detector.py` 1,114 LOC now has 0 prod callers) |
| H4 | `layers._repair_collapsed_cap_keypoints` | Probe exterior strips when cap keypoints cluster | NN pose keypoints | **REMOVED** (-42 LOC; `pin_net_f1 +0.0019` on 94 tiles, check `n_f1 +0.0015`) |
| H5 | `layers._revert_walled_triangles_to_ic` | Revert `opamp` triangle back to `ic` on straight wall | NN `ic` vs `opamp` | **REMOVED** (-55 LOC; bit-identical on all 94/100 tiles & benches) |
| H6 | `layers.py` Layer-4 redundant `suppress_plus_mark_junctions` | Second `+`-mark junction filter after fusion | Fusion's NN `cap_plus` suppression | **REMOVED** (-16 LOC; bit-identical on all 94/100 tiles & benches) |
| H7 | Dead code: `cv_pipeline._snap_wires_to_components`, `subscript_refdes.decode_refdes_3view_ensemble`, `electronics_ocr` unused helpers | Unreferenced legacy functions | None (dead code) | **REMOVED** (-224 LOC) |
| H8 | `ic_pin_extractor._detect_rect_perimeter_leads` + `_discover_dip_interior_digit_pins` + `_nn_dip_needs_hybrid_completion` | Pixel DIP lead scan & hybrid completion | NN-kp `ic_pin` retrain (§4.1) | **KEPT** (`eval20 ic_pin_r -0.3090`, `ic_net -0.1655` if removed) |
| H9 | `ic_pin_extractor._complete_nn_opamp_leads` | Pixel sloped-lead completion on op-amps | NN-kp `ic_pin` on op-amps (§4.1) | **KEPT** (`eval20 ic_pin_r -0.0651`, `ic_net -0.0530`) |
| H10 | `ic_pin_extractor._promote_triangular_multi_pin_ic` | Promote triangular IC bbox to triangle geometry | NN triangle `opamp` labels (§4.1) | **KEPT** (`eval20 ic_pin_r -0.0163`, `ic_net -0.0078`) |
| H11 | `ic_pin_extractor._maybe_reclassify_boxed_opamp_as_ic` | Reclassify boxed op-amp back to `ic` | NN boxed-IC labels (§4.1) | **KEPT** (check `n_f1 -0.0080`, `rare -0.0364`) |
| H12 | `ic_pin_extractor.snap_ic_bbox_to_frame` | Snap IC bbox to drawn frame walls | Clean geometric measurement rule | **KEPT** (check `n_f1 -0.0080`, `rare -0.0364`) |
| H13 | `ic_pin_extractor._refine_large_nn_badges` | Refine large circled pin badges on big ICs | NN-kp `ic_pin` badge center + exit (§4.1) | **KEPT** (required by `test_ic_pins_and_routing` Toshiba Q103 18-pin) |
| H14 | `tiler.merge_collinear_ic_detections` | Merge split wide DIP boxes across tiles | Wide-IC training crops / tile stitch | **KEPT** (required by `test_ic_recognition`, `test_large_schematic`) |
| H15 | `external_ports._detect_terminal_post_candidates` + `_detect_boundary_wire_ports` | Deterministic hollow-circle/square terminal posts + edge wires | NN `ext_port` retrain (§4.2) | **KEPT** (`eval20 ext_r -0.2273`, `port_bench 27->15/50`; boundary wires `eval94 ext_r -0.0074`) |
| H16 | `layers._is_empty_or_erased_bjt_fp` + `_trim_cap_junction_overhang` + `_rescue_low_conf_diode_dets` | Filter erased-badge BJT FPs, trim cap overhang, rescue 0.18–0.25 diodes | Train NN on raw/text-ful tiles + diode/cap-junction data (§4.3) | **KEPT** (golden `-0.0122`, `-0.0023`, `-0.0035`; `eval20 c_f1 -0.0031`) |
| H17 | `text_remover.verify_and_clean_residual_text_pass2` | Pass-2 residual text erasure | Stronger single-pass text detector (§4.4) | **KEPT** (`eval20 ic_pin_r -0.1138`, `pin_net_f1 -0.0337`, `tx_all3 -0.0846`) |
| H18 | `diode_verifier.reconcile_diodes_and_polcaps_pixel` (L3 + Stage 5a) | Pixel diode/zener/polcap type & cathode verify | NN diode/zener/polcap + anode/cathode kp (§4.3) | **KEPT** (golden `-0.0082`, `eval20 c_f1 -0.0023`, `rare -0.0066`) |
| H19 | `diode_verifier.detect_diagonal_bridge_diodes` (L + LS) | 45° diamond bridge rectifier diodes | Rotated-diode / bridge training data (§4.3) | **KEPT** (golden `-0.0063`) |
| H20 | `layers._strip_red_annotation_ink` | Strip red callout ink on 2-color sheets before wire trace | Keep as general R1 2-color ink rule | **KEPT** (required by `test_ic_pins_and_routing` Toshiba Q401 8 distinct nets) |
| H21 | `subscript_refdes.rescue_subscript_refdes_tokens` + `rescue_missing_component_refdes` + `vertical_ocr.extract_component_anchored_vertical_tokens` | Subscript / vertical OCR rescue passes | OCR recognizer retrained on 1000-tile text crops (§4.4) | **KEPT** (`subscript` check `ref -0.0101`; `refdes_rescue` golden `-0.0008`; `vertical_ocr` `eval94 val -0.0021`) |
| H22 | `transistor_arrow` + `polarity_tta` | Multi-view NN TTA + emitter arrow vote for BJT polarity | NN `npn`/`pnp` retrain on 1000-tile zoom-verified labels (§4.3) | **KEPT** (recent transistor accuracy gains; TTA is NN-native) |
| H23 | `tiled_layered.py` (`CVOptions.unified_tiling`) | Unified layered-per-tile + seam stitch + sheet OCR | Replaces `large_sheet/` (~4.25 kLOC) once runtime/tile-size solved (§6) | **OPT-IN** (default `False`) |

Training-only modules (zero production recognition callers, retained only for offline generators/unit tests):
- `backend/vector_decomp/coil_pin_detector.py` (1,204 LOC; `training/generate_new_schematic_tiles.py`, `tests/test_coil_recognition.py`)
- `backend/vector_decomp/variable_passive_detector.py` (1,114 LOC; `self_improve/teacher_distiller.py`, `tests/test_five_features.py`)
- `backend/vector_decomp/cap_polarity_detector.detect_capacitor_plus_marks` (262 LOC; `self_improve/teacher_distiller.py`, `tests/test_five_features.py`)

---

## 4. Exact labels & classes needed from the 1000-tile retrain to delete kept heuristics

The new `training/tiles_1000_gt/` labels directly supply almost every signal needed to retire H8–H22:

| Retrain target | Heuristics it retires (LOC) | Exact labels / classes / keypoints needed |
|---|---|---|
| **4.1 IC & op-amp pins** | H8, H9, H10, H11, H13 (~2,200 LOC in `ic_pin_extractor.py`) | Train class `ic_pin` (24) on all 1000-tile `components[type in (ic,opamp)].pins[]` with wall-contact `(x, y)` + outward lead exit keypoint, covering (a) dense rectangular DIPs (currently NN misses ~31% of rect pins), (b) sloped triangular multi-pin op-amp leads (currently misses ~6.5%), and (c) large circled pin badges (Toshiba Q103/Q201/Q401). Keep consistent class convention: triangular multi-pin amplifiers = `opamp`, boxed rectangular amplifiers (e.g. TA7061AP/HA1201) = `ic`. |
| **4.2 External ports** | H15 (~1,000 LOC in `external_ports.py`) | Train class `ext_port` (23) on all 1000-tile `ext_port` labels (hollow circles `○`, square pads `□`, edge board pins) with pin keypoint at the wire-meets-post contact point. Current NN-only recall is 31.8% on `eval20` and 15/50 on `port_bench`; target ≥75% to delete `_detect_terminal_post_candidates`. |
| **4.3 Symbols, polarity & hard negatives** | H16, H18, H19, H22 + 3 `varcap` FPs (~1,400 LOC in `diode_verifier.py` + `layers.py`) | (a) Train YOLO directly on **raw text-ful tiles** (from `tiles_1000_gt`) + erased-badge hard negatives so circled IC pin badges never fire as BJTs (retires `_is_empty_or_erased_bjt_fp` and reduces dependence on text removal). (b) Add 45°-rotated diode augmentation + bridge rectifier crops from `tiles_1000_gt` (retires `detect_diagonal_bridge_diodes`). (c) Train `diode`/`zener`/`polcap` with `anode`/`cathode` & `pos`/`neg` keypoints + `cap_plus` on all zoom-verified labels (retires `reconcile_diodes_and_polcaps_pixel` and `_rescue_low_conf_diode_dets`). (d) Include `varcap` hard negatives (trimmer vs plain cap) and zoom-verified `npn`/`pnp` (Yamaha small arrows). (e) Tight cap/polcap bboxes excluding nearby junction dots (retires `_trim_cap_junction_overhang`). |
| **4.4 Text detector & OCR recognizer** | H17, H21 (~2,400 LOC in `subscript_refdes.py`, `vertical_ocr.py`, pass-2 text remover) | Fine-tune `YOLOv11n-Text` on all 1000-tile `texts[]` boxes (horizontal + vertical + IC interior pin numbers) so single-pass text erasure catches residual text around ICs (retires pass-2 cleanup). Fine-tune `electronics_ocr` CTC recognizer on 1000-tile text crops (subscripts like `R₅₇`, vertical resistor values, vintage JIS/Hitachi/Toshiba part numbers) to lift `refdes_em` (currently 0.59) and `value_acc` (0.60) and retire `rescue_missing_component_refdes` & `extract_component_anchored_vertical_tokens`. |

---

## 5. Measurement tables

### 5.1 Single-candidate ablations on `eval_tiles1000` (20 held-out `eval` tiles, 94 clean `eval+val` tiles) & legacy benches

Baseline for individual ablations: `nn-first` pre-deletion (`034cac6` = `main` + dead-code + `ocr-fuzzy`; for `eval20` and `eval94` individual rows, baseline had `ocr-fuzzy` pre-`034cac6`, so deltas are strictly the effect of turning off each single heuristic). Final `HEAD` (`5dcf1b9`) is compared directly against clean `main` (`5cbc444`) in §5.2.

| Candidate (turned OFF) | `eval20` Δ (`c_f1 / n_f1 / pin_net / ic_pin_r / ext_r`) | `eval94` Δ (`c_f1 / n_f1 / pin_net / ic_pin_r / ext_r`) | Golden (`0.9593`) | Check `c_f1/n_f1/rare` | TX netOK (`0.9486`) | Ports (`27/50`) | Verdict |
|---|---|---|---|---|---|---|---|
| **`skip_vectorizer`** (replace 4.3k-LOC `vectorize_schematic` w/ `stroke_width`) | `0 / +0.0292 / +0.0421 / 0 / 0` (`tx_all3 +0.0385`) | `0 / +0.0109 / +0.0173 / 0 / +0.0444` | `0.9579` (-0.0014) | `0 / +0.0291 / 0` | **`0.9505`** (+0.0019) | **`28/50`** (+1) | **REMOVED** (-4,009 LOC) |
| **`cap_collapsed_kp`** | `0 / +0.0015 / +0.0014 / 0 / 0` | `0 / +0.0003 / +0.0019 / 0 / 0` | `0.9593` | `0 / +0.0015 / 0` | — | `27/50` | **REMOVED** (-42 LOC) |
| **`switch_hole_ind_filter`** | `0 / 0 / 0 / 0 / 0` | `0 / 0 / 0 / 0 / 0` | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | **REMOVED** (-40 LOC) |
| **`walled_triangle_guard`** | `0 / 0 / 0 / 0 / 0` | `0 / 0 / 0 / 0 / 0` | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | **REMOVED** (-55 LOC) |
| **`plus_mark_junction_suppress`** (L4) | `0 / 0 / 0 / 0 / 0` | `0 / 0 / 0 / 0 / 0` | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | **REMOVED** (-16 LOC) |
| **`var_passive_pixel`** (fusion) | `0 / 0 / 0 / 0 / 0` (`rare -0.0033`) | `0 / 0 / 0 / 0 / 0` (`varres F1 +0.0413`, `rare -0.0017`) | `0.9593` | `0 / 0 / -0.0040` | `0.9486` | `27/50` | **REMOVED** (-75 LOC; decouples 1,114 LOC) |
| **`ocr-fuzzy`** (replaces 15 repair steps) | `pn_em +0.0000` (after `034cac6`) | `pn_em +0.0073` on `default100` | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | **SHIPPED** (-36 net LOC) |
| `legacy_rect_perimeter_leads` | `0 / -0.0044 / -0.0263 / -0.3090 / 0` | — | `0.9593` | `0 / -0.0002 / 0` | `0.9486` | `27/50` | KEEP (§4.1) |
| `hybrid_dip_completion` | `0 / -0.0044 / -0.0263 / -0.3090 / 0` | — | `0.9593` | `0 / -0.0002 / 0` | `0.9486` | `27/50` | KEEP (§4.1) |
| `nn_opamp_lead_completion` | `0 / -0.0014 / -0.0005 / -0.0651 / 0` | — | `0.9593` | `0 / -0.0013 / +0.0182` | `0.9486` | `27/50` | KEEP (§4.1) |
| `promote_triangular_ic` | `0 / +0.0008 / -0.0019 / -0.0163 / 0` | — | `0.9593` | `0 / +0.0035 / 0` | `0.9486` | `27/50` | KEEP (§4.1) |
| `boxed_opamp_to_ic` | — | — | `0.9593` | `0 / -0.0080 / -0.0364` | `0.9486` | `27/50` | KEEP (§4.1) |
| `ic_frame_snap` | — | — | `0.9593` | `0 / -0.0080 / -0.0364` | `0.9486` | `27/50` | KEEP (geom rule) |
| `large_badge_refine` | `0 / 0 / 0 / 0 / 0` | — | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | KEEP (slow Q103 test) |
| `merge_collinear_ic` | `0 / 0 / 0 / 0 / 0` | — | `0.9593` | `0 / 0 / 0` | `0.9486` | `27/50` | KEEP (wide DIPs) |
| `deterministic_ext_posts` | `0 / +0.0025 / +0.0282 / 0 / -0.2273` | — | `0.9593` | `0 / +0.0048 / 0` | `0.9486` | **`15/50`** | KEEP (§4.2) |
| `ext_port_boundary_wires` | `0 / 0 / 0 / 0 / 0` | `0 / -0.0006 / -0.0016 / 0 / -0.0074` | `0.9593` | `0 / 0 / 0` | — | `27/50` | KEEP (§4.2 + test) |
| `text_remover_pass2` | `+0.0012 / -0.0124 / -0.0337 / -0.1138 / 0` | — | `0.9593` | `+0.0047 / +0.0043 / 0` | — | `27/50` | KEEP (§4.4) |
| `bjt_erased_badge_fp` | `-0.0031 / 0 / 0 / 0 / 0` | — | `0.9471` | `-0.0043 / 0 / 0` | — | `27/50` | KEEP (§4.3) |
| `cap_junction_overhang` | `0 / 0 / 0 / 0 / 0` | — | `0.9570` | `0 / 0 / 0` | — | `27/50` | KEEP (§4.3) |
| `low_conf_diode_rescue` | `0 / 0 / 0 / 0 / 0` | — | `0.9558` | `0 / 0 / 0` | — | `27/50` | KEEP (§4.3) |
| `diode_polcap_pixel` (L3+S5a) | `-0.0023` (S5a alone) | — | `0.9511` | `-0.0024 / 0 / -0.0074` | `0.9486` | `27/50` | KEEP (§4.3) |
| `diag_bridge_diodes` | — | — | `0.9530` | `0 / 0 / 0` | `0.9486` | `27/50` | KEEP (§4.3) |
| `red_ink_strip` | `0 / +0.0007 / +0.0010 / 0 / 0` | — | `0.9593` | `0 / +0.0008 / 0` | `0.9484` | `27/50` | KEEP (breaks Q401 test) |
| `subscript_refdes_tokens` | — | — | `0.9585` | `ref -0.0101` | — | `27/50` | KEEP (§4.4) |
| `refdes_rescue` | `ref -0.0024` | `ref -0.0006, text_p +0.0015` | `0.9585` | `ref -0.0025` | `0.9486` | `27/50` | KEEP (golden budget; §4.4) |
| `vertical_ocr_rescue` | `ref +0.0023, val -0.0031, text_r -0.0044` | `ref +0.0005, val -0.0021, text_r -0.0011` | `0.9593` | `ref +0.0026, val -0.0033` | — | `27/50` | KEEP (§4.4) |

### 5.2 Final branch `nn-first` vs `main` (`5cbc444`) across all gates

| Benchmark | `main` (`5cbc444` / `732c16d`) | `nn-first` | Delta |
|---|---|---|---|
| **`eval_tiles1000` `default100` (all 100 eval+val)** | `c_f1=0.9388 rare=0.8145 n_f1=0.7429 pin_net_f1=0.5272 tx_net=0.9444 ic_pin_r=0.6707 ic_net=0.6050 ext_r=0.4483 text_r=0.8497 text_exact=0.5312 refdes=0.5895 val=0.6008 pn=0.3913 t=12.06s (cpu 11.77s)` | `c_f1=0.9388 rare=0.8129 n_f1=0.7532 pin_net_f1=0.5474 tx_net=0.9479 ic_pin_r=0.6707 ic_net=0.6000 ext_r=0.4897 text_r=0.8497 text_exact=0.5316 refdes=0.5895 val=0.6008 pn=0.3986 t=8.05s (cpu 11.34s)` | **`n_f1 +0.0103`, `pin_net_f1 +0.0202`, `tx_net +0.0035`, `ext_r +0.0414`, `pn +0.0073`, `cpu -3.6%` (`mean_s 8.05s`)** |
| **`eval_tiles1000` `eval20` (20 held-out)** | `c_f1=0.9274 n_f1=0.7374 pin_net_f1=0.5707 tx_net=0.9651 tx_all3=0.8846 ic_pin_r=0.7805 ic_net=0.6200 pn=0.4146` | `c_f1=0.9274 n_f1=0.7652 pin_net_f1=0.6215 tx_net=0.9767 tx_all3=0.9231 ic_pin_r=0.7805 ic_net=0.6300 pn=0.4146` | **`n_f1 +0.0278`, `pin_net_f1 +0.0508`, `tx_all3 +0.0385`, `ic_net +0.0100`** |
| **Golden eval (15 tiles)** | `0.9593` | `0.9579` | `-0.0014` (within tol `0.002`; 14/15 tiles identical) |
| **Check set v1 (19 tiles)** | `c_f1=0.9147 n_f1=0.7508 micro=0.6905 rare=0.8182 ref=0.5025 val=0.4752` | `c_f1=0.9147 n_f1=0.7799 micro=0.7117 rare=0.8142 ref=0.5025 val=0.4752` | **`n_f1 +0.0291`, `micro +0.0212`** |
| **Transistor bench (175 tiles, 261 GT)** | `rec=90.0% type=90.2% ori=81.3% netOK=94.9%` | `rec=90.0% type=90.2% ori=81.3% netOK=95.0% net3OK=89.7%` | **`netOK +0.1%`** |
| **External-port bench (50 ports)** | `27/50` (pred 33) | **`28/50`** (pred 33) | **`+1` recall (precision 28/33)** |
| **Gemini layout eval (20 tiles)** | `overall=57.95 ic_pin=67.96` (tol 3.0 / 4.0) | `overall=57.10 ic_pin=68.82` | within noise (`ic_pin +0.86`) |
| **Slow full-sheet + IC-pin tests** | 5/5 pass | **5/5 pass** (Toshiba, Yamaha, Pioneer large, Q103, Q201) | PASS |
| **Active pipeline LOC (`backend/` excl. opt-in `tiled_layered.py`)** | — | **`+862 / -5,149` (net `-4,287 LOC`)** | **4,287 LOC removed** (total `backend/` net `-3,175 LOC`) |

---

## 6. Pipeline unification evaluation (`tiled_layered.py`, `CVOptions.unified_tiling`)

Evaluated running the proven layered pipeline on overlapping symbol-calibrated tiles (`[1000, 1344]` px, 0.28 overlap, 8 spawn workers) with keep-core ownership, seam wire preservation (`seam_margins_px`), seam cut-end pairing, strict connectivity pruning, and sheet-level OCR association (`backend/vector_decomp/tiled_layered.py`, 1,112 LOC; behind `CVOptions.unified_tiling = False`).

| Path (tile px P/Y/T) | Regional golden (comp / `c_f1` / `conn_M`) | TX `--full` 84 GT (`rec` / `ori` / `C/E sw` / `netOK` / `net3OK`) | Part numbers (P/Y/T = sum) | Unpaired seam cuts raw→post | Runtime s (P/Y/T = sum) |
|---|---|---|---|---|---|
| `large_sheet` (current default) | `0.914 / .984 / .844` | `95.2 / 80.0 / 7.5 / 94.1 / 90.5` | `54/57/20 = 131` | n/a | **`58/81/76 = 215`** |
| `unified [1000, 1344]` (opt-in default) | `0.893 / .984 / .779` | **`96.4 / 82.7 / 3.7 / 96.6 / 96.2`** | **`53/58/28 = 139`** | `11.9–14.4% → 6.3–9.3%` | `75/131/240 = 446` |
| `unified [1344, 1344]` | **`0.917 / .986 / .860`** | `95.2 / 80.0 / 6.2 / 92.5 / 89.7` | `49/56/28 = 133` | `13.1–14.4% → 7.8–9.3%` | `71/180/240 = 491` |

Findings & recommendation:
- **Quality wins:** `[1000, 1344]` beats `large_sheet` on full-sheet transistor `net3OK` (**+5.7%**, `96.2%` vs `90.5%`), halves C/E swaps (`7.5% -> 3.7%`), finds **+8 more part numbers** (`139` vs `131`), and passes all strict wire/junction audits (0 dangling tips / 0 floating wires / 0 bogus junctions).
- **Why kept behind `CVOptions.unified_tiling = False` for now:**
  1. **Runtime (2.1× slower before vectorizer removal):** `detector.py`'s `tile_trigger_px = 1100` triggered inner 2×2 YOLO sub-tiling inside every 1344 px tile (especially on Toshiba, 240s vs 76s). Note: removing `vectorize_schematic` from `layers.py` already cuts per-tile cost ~15–20%; passing `force_tiling=False` into per-tile YOLO is the remaining lever.
  2. **1000 vs 1344 split & 3 full-sheet test assertions:** Pioneer `micro_cr` is `0.896` vs `0.90` at 1000 px (`0.960` at 1344 px); Toshiba full-tile OCR clips `HA11211`→`HA1121` and misses `UPC1161`; Yamaha `IG02920` gets 14 vs ≥16 pins.
- **Deletable if unified becomes default:** **~4,250 LOC** (`backend/vector_decomp/large_sheet/` minus reused `modules.py` + 40 LOC of `detections.py`, plus `large_sheet_pipeline.py`; `ocr/large_sheet.py` 672 LOC is reused for sheet-level OCR association).
