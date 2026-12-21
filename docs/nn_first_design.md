# NN-first recognition: target architecture and heuristic inventory

Status: design + measurement record for branch `nn-first`. Base commit 732c16d.
Decision set: the 1000-tile labeled set (`training/tiles_1000_gt`, harness `tools/eval_tiles1000.py`) is the primary
set. We also gate on the older benches: golden composite, check set v1, transistor bench, port bench, and the Gemini layout eval.
Measurement tool: `tools/simplify_bench.py` (one process per candidate; every bench runs under the same in-process patch).

## 1. Where we are

There are two pipelines. Each one carries its own copy of several rules.

| Stage | Layered path (images ≤ 2200 px) | Large-sheet path (> 2200 px) |
|---|---|---|
| Pre-process | `cv_pipeline._preprocess_vintage_image` (resize keyed on image size) | rotation/deskew + `tiler.estimate_symbol_scale_and_plan_tiles` |
| Text | Layer 2 `extract_text_layer` (OCR + text erasure) | `annotate_stage.annotate_with_ocr` (sheet OCR, ghost filter) |
| Components | Layer 3: NN on the text-free canvas + `fusion.fuse_vision_and_vector_geometry` + pixel verifiers | `detect_stage.run_tiled_vision` (tiled NN + stitch) + `detect_missed_bridge_diodes` + `verify_diode_polarity` |
| IC pins | `ic_pin_extractor.enrich_ic_elements_with_pins` | `ic_stage.refine_ic_frames` + `extract_ic_pins` (same extractor, its own frame rules) |
| Wires | Layer 4 `extract_line_layer` → `graph_tracer.trace_pin_connectivity` | `tile_trace` per tile + `stitching` |
| Ports | `external_ports.detect_external_edge_ports` + NN `ext_port` | same function, called per tile |
| Labels | Stage 5 `label_circuit_from_layers` (`ocr/associate*`) | `annotate_stage` + `project_stage` |

Routing small images through the large-sheet path was tried and dropped golden from 0.957 to 0.778. The large-sheet
path's per-tile tracing and OCR are weaker than the layered path's.

## 2. Target architecture

```mermaid
flowchart LR
  A["image"] --> B["scale normalise (symbol/text size; @scaler)"]
  B --> C["tile plan (one tile = whole image if small)"]
  C --> D["per tile: NN detect + keypoints/pins, OCR boxes"]
  D --> E["per tile: text erase -> wire trace (rules R1-R3)"]
  E --> F["stitch: dedupe components, merge nets in overlap bands"]
  F --> G["pin-to-wire binding (rule R4)"]
  G --> H["OCR association (rules R5-R6) + part lexicon (R7)"]
  H --> I["schematic + netlist"]
```

Principles:
1. **The NN is the only source of components.** Each component's class, bbox, orientation and pins come from detector boxes and pose keypoints (`ic_pin`, `ext_port`, `junction`, `crossing`, `cap_plus`, transistor/opamp/crystal keypoints). Pixel code may *measure* (refine a keypoint to the nearest ink end, fit a body circle). It must not *invent* components or change classes.
2. **A small set of explicit geometric rules, each documented and scale-relative** (in units of `ScaleContext.stroke_w`/`symbol_px`/`text_h`):
   - R1 Wire extraction: text-erased binary → skeleton → H/V/diagonal segments. Dashed and dotted outlines are removed by a run-length rule.
   - R2 Junction topology: an NN `junction` dot, or a T where a segment end touches another segment's interior, makes a node. An NN `crossing`, or a plain X with no dot, does not.
   - R3 Gap closing: collinear segment gaps shorter than k·stroke are bridged, but never across a component body.
   - R4 Pin binding: each NN pin keypoint binds to the wire end within r·stroke along the keypoint's lead direction. If no wire end is there, the pin is unconnected (no guessing).
   - R5 OCR → component: refdes/value tokens bind to the nearest compatible component by a type-compatibility table and a distance in symbol units (Hungarian assignment). Unassigned tokens become notes.
   - R6 Port labels: the text nearest an `ext_port` keypoint, on its outward side.
   - R7 Part numbers: one lexicon-constrained fuzzy matcher (OCR confusion-weighted edit distance against `ocr/parts.json`) replaces the brand-specific repair tables.
3. **One pipeline for all sizes.** A small image is one tile. A large sheet is overlapping tiles of the layered pipeline, plus stitching by keep-core ownership. Stitching is the only large-sheet-specific code.
4. **When the NN is wrong, fix it with labels, not code.** Every rescue that stays needs a ticket saying which label or class would let us delete it (§4).

## 3. Heuristic inventory (layered path unless noted; LS = large-sheet)

Legend for "replace with": **NN-cls** = new or retrained class, **NN-kp** = keypoint, **rule** = one of R1–R7, **del** = delete outright (measured neutral).

| # | Heuristic (function) | What it does | Replace with | Status |
|---|---|---|---|---|
| H1 | `ic_pin_extractor._promote_triangular_multi_pin_ic` | triangle with > 3 pins → IC | NN-cls: `opamp` vs `ic_triangle` (multi-pin triangle) label | see §5 |
| H2 | `_maybe_reclassify_boxed_opamp_as_ic` | boxed op-amp → IC | NN-cls: opamp-in-box labelled `ic` | see §5 |
| H3 | `_complete_nn_opamp_leads` | add missing op-amp leads from pixels | NN-kp: op-amp `in_pos/in_neg/out` + `ic_pin` on extra pins | see §5 |
| H4 | `_detect_rect_perimeter_leads` / `_discover_dip_interior_digit_pins` | pixel lead scan on the IC frame | NN-kp `ic_pin` (recall ~0.92 pose mAP50 in v7) | see §5 |
| H5 | `_nn_dip_needs_hybrid_completion` (+ `_merge_hybrid_rect_leads`) | pixel completion when NN pins are sparse | NN-kp `ic_pin` recall | see §5 |
| H6 | `_refine_large_nn_badges` (+ rescan/median radius) | circled pin badges on big ICs | NN-kp `ic_pin` with circled-badge attribute | see §5 |
| H7 | `snap_ic_bbox_to_frame` | snap the IC bbox to the drawn frame | rule: bbox refinement = tightest ink rectangle (keep as measurement) | see §5 |
| H8 | `tiler.merge_collinear_ic_detections` | merge split IC boxes | NN: wide-IC training crops; stitching rule in tiler | see §5 |
| H9 | `external_ports._detect_terminal_post_candidates` | hollow-circle terminal posts | NN `ext_port` (recall 35/45) + more labels | see §5 |
| H10 | `layers._filter_and_rescue_text_removed_vision_dets` | re-detect on the text-ful canvas when text removal ate a symbol | train the NN on text-ful tiles (the 1000-tile labels are on the raw image) | see §5 |
| H11 | `diode_verifier.reconcile_diodes_and_polcaps_pixel` | pixel diode/zener/polcap re-type + cathode side | NN-cls diode/zener/polcap + NN-kp anode/cathode, `cap_plus` | see §5 |
| H12 | `diode_verifier.detect_diagonal_bridge_diodes` (L + LS `detect_missed_bridge_diodes`) | 45° bridge diodes | NN: rotated-diode augmentation / bridge labels | see §5 |
| H13 | `fusion._reconcile_vision_variable_passives_pixel` (`variable_passive_detector`) | confirm varres/varcap by arrow | NN `varres`/`varcap` + `W` kp | see §5 |
| H14 | `subscript_refdes.rescue_missing_component_refdes` | CTC re-read of refdes near components | rule R5 + better OCR on 1000-tile text labels | see §5 |
| H15 | `fusion._reconcile_borderline_classes_with_ocr` | change class from part number/value | rule R5/R7 type-compatibility (explicit table) | see §5 |
| H16 | `fusion._infer_missing_structural_metadata` | `circled`/`pin_count`/winding from the vector graph | NN attributes | see §5 |
| H17 | fusion step 2 (inline) | drop `ind` FP on multi-hole slide switches | NN hard negatives (switch class) | not yet patchable |
| H18 | `ocr/repair.py` part-number tables (b1–b3 in the threshold audit) | brand-specific OCR rewrites | rule R7 fuzzy matcher | helper @ocr-fuzzy |
| H19 | large-sheet `ic_stage` pink-halftone IC rule, frame-fragment rules | LS IC cleanup | unified path (§6) | helper @unifier |
| H20 | `transistor_arrow` / `polarity_tta` | BJT polarity from pixels + multi-view TTA | NN-cls npn/pnp (TTA is an NN use, keep) | keep (recent gains) |

Training-only teachers (not called by recognition): `coil_pin_detector.py` (1.2 kLOC, used by
`training/generate_new_schematic_tiles.py`), `cap_polarity_detector.detect_capacitor_plus_marks` and
`variable_passive_detector` (used by `self_improve/teacher_distiller.py`). Delete them once those generators are
retired in favour of the 1000-tile labels.

## 4. Labels / classes a retrain needs (for heuristics the NN cannot replace yet)

Filled from §5 results; see that section.

## 5. Measurements

Filled in as runs complete (tools/ablation_results/simplify/*.json).

## 6. Unification

Filled from @unifier's results.
