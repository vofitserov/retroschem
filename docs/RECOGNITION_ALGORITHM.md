# RetroSchem Core Schematic Recognition Algorithm

This document provides an engineering-grade reference to the **RetroSchem** offline schematic recognition algorithm — tracing every stage from raw scanned circuit image bytes to an interactive 16-unit LTspice schematic, validated SPICE netlist, and MNA analog simulation.

All module paths, data contracts, ONNX model specifications, and entry functions reflect the finalized **Wave 10** backend architecture (pure-ONNX `backend/vision_model/` leaf package, decomposed recognition verifiers/fusion/coils modules under `backend/recognition/`, typed input dataclasses for reporting/stitching/cost-field boundaries, and zero circular import cycles).

---

## Table of Contents

1. [High-Level Architecture & Unified Pipeline Topology](#1-high-level-architecture--unified-pipeline-topology)
2. [Coordinate Spaces & Core Data Contracts](#2-coordinate-spaces--core-data-contracts)
3. [Neural Models Inventory](#3-neural-models-inventory)
4. [Detailed Step-by-Step Walkthrough of Every Algorithm Stage](#4-detailed-step-by-step-walkthrough-of-every-algorithm-stage)
   - [Stage 0 — Sheet Planning, Scale Estimation & Adaptive Tiling](#stage-0--sheet-planning-scale-estimation--adaptive-tiling)
   - [Stage 1 — Scan Conditioning & Orientation](#stage-1--scan-conditioning--orientation)
   - [Stage 2 — Offline Neural OCR & Surgical Text Removal](#stage-2--offline-neural-ocr--surgical-text-removal)
   - [Stage 3 — Neural Component Detection, Verification, IC Pins, Coils & External Ports](#stage-3--neural-component-detection-verification-ic-pins-coils--external-ports)
   - [Stage 4 — Neural Non-Wire Outline Detection](#stage-4--neural-non-wire-outline-detection)
   - [Stage 5 — Hybrid Soft-Cost Wire Tracing](#stage-5--hybrid-soft-cost-wire-tracing)
   - [Stage 6 — Schematic Grid Projection & Orthogonal A* Routing](#stage-6--schematic-grid-projection--orthogonal-a-routing)
   - [Stage 7 — Semantic RefDes, Value & Part-Number Labeling](#stage-7--semantic-refdes-value--part-number-labeling)
   - [Stage 8 — Reporting, Previews, ERC, Simulation & LTspice Export](#stage-8--reporting-previews-erc-simulation--ltspice-export)
5. [Module-to-Stage Quick Reference Table](#5-module-to-stage-quick-reference-table)

---

## 1. High-Level Architecture & Unified Pipeline Topology

RetroSchem executes **one unified recognition orchestrator** in [`backend/recognition/pipeline.py`](../backend/recognition/pipeline.py) (`recognize` -> `recognize_sheet_bgr`) for both compact single-tile schematics (`max(H, W) <= 2200` px) and ultra-high-resolution multi-stage service-manual sheets (`max(H, W) > 2200` px, e.g., 100+ MP foldouts).

### Key Architectural Principles

- **Unified Single-Tile & Multi-Tile DAG:** Small and large sheets share the exact same top-level orchestration sequence (`s1_scan.prepare_scan` -> `plan_tiles` -> `perceive_tiles` -> `stitch_tiles` -> `_finish_sheet`). A single-tile sheet is simply a zero-overlap 1-tile `TilePlan` with zero-copy passthrough in `stitch_tiles`; a multi-tile sheet runs parallel tile perception across overlapping IC-safe windows, stitches core rasters and entities once onto a unified sheet canvas, and executes wire tracing, CAD grid routing, and semantic OCR labeling **once globally** (eliminating cross-seam wire cuts and seam-stitching artifacts).
- **NN-First Perception with Surgical Deterministic Verification:** Four compact CPU ONNX Runtime models (zero PyTorch or RapidOCR dependency) provide component/pin/junction/crossing detection, text box detection, vintage electronics CRNN OCR, and 6-channel dense wire/outline segmentation. Deterministic pixel-level verifiers (`VerifierFlags`) only refine geometry, polarity, or IC perimeter leads where neural receptive fields alone are ambiguous.
- **Zero-Redundancy 6-Channel Neural Caching:** `wire_field.onnx` runs **once** after component detection (Stage 4) to extract channel-5 non-wire outlines (`dotted_mask`, `dotted_tracks`) ahead of external-port detection, and caches its 6-channel probability tensor (`neural_probs_u8` / stitched global lattice) so Stage 5 builds the hybrid wire cost field with zero redundant ONNX forward passes.
- **Explicit Execution Context & Observability:** Every run binds an immutable `PipelineConfig` (consolidating `CVOptions`, `RETROSCHEM_*` env flags, and `VerifierFlags`), a thread-local `ScaleContext` (`stroke_w`, `symbol_px`, `text_h` from `backend/common/scale.py`), and a `StageContext` recording per-stage wall-clock timings (`stage_timings_s`), counters, and recoverable `DegradationEvent`s (`strict=True` escalates degradations to `StageDegradationError`).

### End-to-End Pipeline Flowchart

```mermaid
flowchart TD
    IN["Raw Image Bytes (PNG / JPG / GIF / WEBP / BMP)"] --> S1A["Stage 1a: Sheet Decode, ROI Crop & 90/180/270 Page Orientation (s1_scan.prepare_scan)"]
    S1A --> S0P["Stage 0: Sheet Planning & Scale Calibration (tiling.plan_tiles)"]
    S0P -->|"max(H,W) <= 2200 px (1-Tile Plan)"| P1["Per-Tile Perception: Single-Tile Direct (tiling.perceive_tiles)"]
    S0P -->|"max(H,W) > 2200 px (IC-Safe Multi-Tile Plan)"| PM["Per-Tile Perception: Parallel Workers (tiling.perceive_tiles)"]

    subgraph PERCEIVE["Stages 1-4 Perception (Per Tile or Single Tile)"]
        direction TD
        S1B["Stage 1b: Symbol Norm, Illumination Norm, Binarization, Halftone Removal & Deskew (s1_scan)"]
        S2["Stage 2: Offline Neural OCR (YOLOv11n-Text + Electronics CRNN) & Wire-Protected Text Removal (s2_ocr)"]
        S3["Stage 3: YOLOv11n-Pose Detection, Fusion, Verifiers, IC Pins & Component-Anchored OCR Rescues (s3_components)"]
        S4T["Stage 4 (Tile): 6-Ch wire_field.onnx Outline Extraction & Prob Caching (s4_outlines.extract_tile_outlines)"]
        S3P["Stage 3 (Post-Outlines): External Edge/Board Ports & Pre-Wire Type Reconciliation (ports + s3_components)"]
        S1B --> S2 --> S3 --> S4T --> S3P
    end

    P1 --> PERCEIVE
    PM --> PERCEIVE

    PERCEIVE --> STITCH["Stage 0 (Stitch): Core Raster Assembly & Cross-Seam Deduplication (tiling.stitch_tiles)"]
    STITCH --> S4G["Stage 4 (Sheet): Seamless 6-Ch Neural Outline Stitching (s4_outlines.stitch_sheet_outlines)"]
    S4G --> S5["Stage 5: Magnetic Grouping, Hybrid WireCostField & 2-Layer Voronoi-Kruskal Tracing (s5_wires)"]
    S5 --> S6["Stage 6: 16-Unit CAD Grid Placement, Steiner A* Routing, Planar Cleanup & Net Labels (s6_layout)"]
    S6 --> S7["Stage 7: Unified Global Semantic OCR Labeling, Fuzzy Part Match & Pin-Preserving Sync (s7_values)"]
    S7 --> S8["Stage 8: SchematicModel, Previews, Catalog, ERC, MNA Simulation & LTspice/SPICE Export"]
```

### Package Dependency DAG (Zero Circular SCCs)

The backend enforces a strict acyclic layered architecture verified continuously by AST graph tests (`tests/test_api_service.py::test_backend_import_graph_has_zero_circular_sccs` and `test_vision_model_has_zero_upward_imports`). In particular, `backend/vision_model/` is a **100% pure ONNX inference leaf** with zero imports from `backend.ocr` or `backend.recognition`.

```mermaid
flowchart LR
    COMMON["backend/common (color, geometry, scale, part_registry, dataset_registry, image_headers)"]
    MODELS["backend/models.py & vintage_library.py"]
    VISION["backend/vision_model (Pure ONNX Leaf: onnx_runtime, schema, detector, wire_field_infer, tiler)"]
    OCR["backend/ocr (schematic_ocr_engine, electronics_ocr, extract, text_remover, classify, repair, fuzzy_part, associate*)"]

    subgraph REC["backend/recognition"]
        direction LR
        CORE["core (config, context, frames, types, vector_graph)"]
        SUB["verifiers, ic, coils, ports"]
        WIRES["wires (profiles -> body_masks/hv_graph -> analytical/neural_cost -> tracer)"]
        LAYOUT["layout (pin_binding/planar -> placement/grid_index -> astar/cleanup/labels -> router)"]
        STAGES["stages (s1..s7, fusion)"]
        TILING["tiling (planner -> perceive, stitch)"]
        REPORT["report (overlay_draw, vectorizer, previews, modules, schematic, catalog, meta)"]
        PIPE["pipeline.py (recognize, recognize_sheet_bgr)"]

        CORE --> SUB --> WIRES --> LAYOUT
        SUB --> STAGES
        WIRES --> STAGES
        LAYOUT --> STAGES
        STAGES --> TILING
        CORE --> REPORT
        WIRES --> REPORT
        TILING --> PIPE
        STAGES --> PIPE
        REPORT --> PIPE
    end

    DOMAIN["Stage 8 Domain: netlist.py, erc_validator.py, ltspice_asc.py, simulator.py, fullres_previews.py"]
    API["backend/api (convert, service, routers, schemas, state) & main.py"]

    COMMON --> VISION
    COMMON --> OCR
    COMMON --> REC
    MODELS --> REC
    VISION --> OCR
    VISION --> REC
    OCR --> REC
    REC --> DOMAIN
    MODELS --> DOMAIN
    REC --> API
    DOMAIN --> API
```

---

## 2. Coordinate Spaces & Core Data Contracts

### Coordinate Spaces (`CoordFrames`, `TileFrame`, and `wire_lattice`)

All geometric transforms are centralized in [`backend/recognition/core/frames.py`](../backend/recognition/core/frames.py) (`CoordFrames`, `TileFrame`) and [`backend/recognition/wires/schema.py`](../backend/recognition/wires/schema.py) (`px_to_lat`, `lat_to_px`, `compute_lattice_stride`):

| Space | Canonical Name | Units & Origin | Transform Equations | Primary Consumers |
|---|---|---|---|---|
| **Original / Native Pixels** | `orig_px` (`native`) | Pixels of decoded, ROI-cropped, 90°-oriented sheet (`native_w x native_h`). Tracks optional `(crop_x0, crop_y0)` and `page_rotation_deg`. | `native = work / resize_scale + crop_origin` | Stage 0 planner, `ComponentModel.source_bbox`, `sheet_tokens`, native previews (`fullres_previews.py`) |
| **Working Pixels** | `work_px` (`work`) | Rescaled processing canvas (`work_w x work_h`). Single-tile uses preprocessing/symbol-norm scale; multi-tile uses `R_eff` (`1.0` when `est_sym >= 34 px`). | `work = (native - crop_origin) * resize_scale` | Stages 1–5 (OCR masking, YOLO detection, IC pins, outlines, wire tracing masks) |
| **Tile Pixels** | `tile_px` (`tile`) | Local working pixels of one `TileFrame(tile_id, x0, y0, w, h, resize_scale=rs)`. | `tile_to_work(tx, ty) = ((native_origin - crop_origin) * R_eff) + (tx, ty) * (R_eff / rs)` | Multi-tile Stage 1–4 workers (`tiling/perceive.py`), core raster slicing, cross-seam projection |
| **Wire Lattice** | `wire_lattice` | Downsampled 2-layer `(H, V)` graph grid `(lh, lw)` at integer stride `s = clamp(round(0.85 * stroke_w), 2, 4)`. | `r = clamp(int(y) // s, 0, lh-1)`, `c = clamp(int(x) // s, 0, lw-1)`; inverse center `c * s + 0.5 * (s - 1)` | Stage 4 neural outline maps, Stage 5 `WireCostField`, Voronoi-Kruskal CSR graph, `path_verifier` |
| **Schematic CAD Grid** | `schematic_grid` (`grid` -> `sch`) | Integer multiples of LTspice `GRID_SIZE = 16` units (`grid_step = 16`), offset `DEFAULT_GRID_OFFSET = 48`. Combined native scale `RS = resize_scale * grid_scale`. | `gx = wx * grid_scale + offset_x`; `sch_x = snap_to_grid(gx, 16)` | Stage 6 placement/A* routing, Stage 7 pin-preserving sync, Stage 8 `SchematicModel`, `.asc`, `.cir`, MNA simulator |

### Core Typed Data Contracts

- **`Element`** (`backend/recognition/core/types.py`): Canonical detected component record carrying `id`, `comp_type`, `bbox: (x, y, w, h)`, `(cx, cy)`, `rotation` (`R0..R270`/`M0..M270`), `confidence`, `pins: List[Pin]`, `refdes`, `value`, `part_number`, `vision_type/conf/alt_class/alt_conf`, `crystal_terminals`, `variable_symbol`, `vector_evidence`, lossless `extras`, and four structured sub-records:
  - **`IcInfo`**: `ic_pins: List[Pin]`, `pin_count`, `ic_shape` (`"rect"` / `"triangle"`), `apex_dir`, `tri_vertices`, `ic_pin_source`, `has_circled_badges`, `invert_polarity_flipped`.
  - **`CoilInfo`**: `is_tapped_coil`, `has_center_tap`, `coil_taps`, `winding_axis`, `winding_count`, `magnetic_group_id`, `magnetic_axis`, `core_type` (`"iron"` | `"ferrite"` | `"tuning_slug"` | `"air"`), `coupling_k`, `core_bar_count`, `has_shield_can`.
  - **`PolarityInfo`**: `plus_mark`, `positive_terminal_side`, `pixel_diode_verdict`, `pixel_verified_diode`, `diagonal_bridge_diode`, `arrow_polarity`, `arrow_emitter`, `arrow_margin`, `arrow_anchors`, `body_ring`, `polarity_votes`, `bjt_inline_c`, `bjt_inline_e`.
  - **`LabelInfo`**: `orig_refdes`, `refdes_source`, `value_source`, `parsed_value`, `ocr_confidence`, `spice_model`, `alt_part_numbers`, `shared_legend`, `shared_refdes_group`, `dual_package_pair`, `propagated_part_from`, `token_roles`, `type_refined_from`, `recovered_clipped_refdes`, `recovered_micro_unit`, `frequency_hz`, `voltage_rating`.
- **`Pin`** (`backend/recognition/core/types.py`): Typed component port or IC perimeter pin (`name`, `pin`, `x`, `y`, `side`, `conf`, `source`, `connected`, `net`, `port_x`, `port_y`, `badge_radius`, `is_middle_tap`, `lead_exit_dir`, `local_side`, `tap_fraction`, `lat_px`, `voltage`, `ocr_pin`, `rel_pos`, `nn_conf`, `extras`) with lossless `from_dict` / `to_dict`.
- **`Junction`** (`backend/recognition/core/types.py`): Wire topology point (`x`, `y`, `kind` in `{"dot", "tee", "crossing"}`, `confidence`, `source`, `degree`, `net_name`, `h_net`, `v_net`).
- **`TileSpec`, `TileMasks`, `TileResult`, `SheetState`, `RecognitionResult`** (`backend/recognition/core/types.py`): End-to-end tiling and sheet-state containers flowing from `plan_tiles` -> `perceive_tiles` -> `stitch_tiles` -> `_finish_sheet`. `SheetState.release_rasters()` frees large full-sheet pixel buffers immediately after Stage 5 wire tracing completes.
- **`AnnotatedTextToken` & `VectorGraph`** (`backend/recognition/core/vector_graph.py`): Structured OCR token (`text`, `raw_text`, `cx`, `cy`, `bbox`, `score`, `role`, `comp_hint`, `parsed_value`, `refdes_list`, `assigned_element_id`, `direction`, `angle_deg`, `category`) and diagnostic geometry summary container (`segments`, `wire_segments`, `border_segments`, `rects`, `junctions`, `avg_stroke_width`, `to_svg()`).
- **`WireCostField`** (`backend/recognition/wires/schema.py`): Lattice-resolution soft traversal costs (`cost_h`, `cost_v`, `cost_d`), topology probabilities (`p_junc`, `p_cross`, optional `p_outline`), ink/mask fields (`ink_support`, `text_mask_lat`, `comp_body_lat`, `blocked_lat`, `seam_h_cost`, `seam_v_cost`, `diag_zone_lat`), full-res verification buffers (`solid_bin`, `ink_px`, `raw_dark_px`, `text_box_px`, `blocked_px`), and `crossing_zones` / `junction_priors` / `crossing_priors`. Exposes `no_switch_lat = (p_cross > 0.5) & (p_junc <= 0.5)`.
- **`GraphTraceResult`** (`backend/recognition/wires/schema.py`): Complete image-space electrical connectivity result (`element_pin_nets`, `comp_touches: Dict[int, List[PinTouch]]`, `traced_segments: List[TraceSegment]`, `traced_junctions: List[TracedJunction]`, `traced_crossings: List[TracedCrossing]`, `valid_gnd_elements`, `comp_elements`, `flag_to_net`, `crossing_zones`, `net_to_comp_indices`, `two_pin_is_horiz`, `repair_stats`, `dotted_counts`, `promoted_boundary_flags`).
- **`SchematicModel`** (`backend/models.py`): Public Pydantic circuit graph serialized to JSON and consumed by Stage 8 (`title`, `sheet_width`, `sheet_height`, `components: List[ComponentModel]`, `wires: List[WireModel]`, `junctions: List[JunctionModel]`, `labels: List[NetLabelModel]`, `notes: List[TextNoteModel]`, `image_transform`).

---

## 3. Neural Models Inventory

All four runtime neural models live under `backend/vision_model/weights/` and execute via thread-safe cached `onnxruntime.InferenceSession` instances on `CPUExecutionProvider` (`ORT_ENABLE_ALL`, zero PyTorch dependency).

| Model & Active Weight File | Size | Active Version | Input Tensor(s) | Output Tensor(s) | Exact Role in Algorithm |
|---|---|---|---|---|---|
| **Symbol & Pin Pose Detector** `yolov11n_pose_circuit.onnx` | 5.47 MB | `v8_02_coils` | `images`: `float32[1, 3, 640, 640]` (letterboxed RGB in `[0, 1]`) | `output0`: `float32[1, 42, 8400]` (`4` xywh + `26` class scores + `4x3` keypoints `[x, y, vis]`) | **Stages 0, 1, 2, 3:** Symbol-scale probing, coarse sheet layout & IC-tile planning, coarse symbol protection in text removal, primary 26-class symbol + pin keypoint + junction/crossing/`cap_plus`/`ext_port`/`ic_pin` detection, and BJT polarity TTA (`backend/vision_model/detector.py`). |
| **Schematic Text Detector** `yolov11n_text_circuit.onnx` | 5.22 MB | `v2_01_20261222_015430` | `images`: `float32[1, 3, 640, 640]` (640×640 tiled/letterboxed RGB in `[0, 1]`) | `output0`: `float32[1, 9, 8400]` (`4` xywh + `5` text class scores) | **Stages 1 & 2:** Dominant text-axis detection for 90°/180°/270° page orientation, native 5-class text-box detection (`text_H`, `text_V`, `text_sub_H`, `text_sub_V`, `text_prose`), and Pass-2 residual text verification (`backend/ocr/schematic_ocr_engine.py`). |
| **Vintage Electronics CRNN** `electronics_ocr.onnx` (+ `electronics_ocr.json`) | 3.33 MB | `v1_06_20261222_015400` (`5Conv + 2xBiLSTM96`) | `images`: `float32[batch, 1, 48, width]` (tight grayscale height=48, dynamic width `[24, 384]` stride 4, norm `(x/255 - 0.5)/0.5`) | `logits`: `float32[batch, time, 47]` (47-token CTC vocab: `<blank>` + `0-9`, `A-Z`, `/.+- μΩ(),`) | **Stages 1, 2 & 3:** Batched upright orientation voting, horizontal and dual-orientation (`0°/180°`) vertical text recognition, subscript RefDes & constrained-prefix rescue, CC residual text recognition, IC pin-digit recognition, and external-port pin reading (`backend/ocr/electronics_ocr.py`). |
| **6-Ch Wire & Outline Field CNN** `wire_field.onnx` | 3.69 MB | `v1_01_mobilenetv3_fp16` | `input`: `float32[batch, 4, H, W]` (padded mod 32: 3-ch RGB `[0, 1]` + 1-ch binary `comp_body_mask`) | `logits`: `float32[batch, 6, H//2, W//2]` (sigmoid -> 6 probability maps) | **Stages 4 & 5:** Tiled 640×640 (96 px overlap) 2D Hann-feathered streaming inference producing `wire_H`, `wire_V`, `wire_diag`, `junction`, `crossing`, and `non_wire_outline` (`ch 5`). Quantized to `uint8` at lattice stride and shared across Stage 4 & Stage 5 (`backend/vision_model/wire_field_infer.py`). |

### YOLOv11n-Pose 26-Class Schema (`backend/vision_model/schema.py`)

- **Passives & Magnetics (0–5, 20–21, 25):** `0: res` (`p0, p1`), `1: cap` (`p0, p1`), `2: polcap` (`pos, neg`), `3: ind` (`p0, p1, tap1, tap2` — 2-to-4-pin independent coil winding encoding 4-way loop-bulge orientation via directed `p0 -> p1`), `4: transformer` *(retired reserved slot keeping IDs 5–25 invariant; multi-winding coils use grouped `ind`)*, `5: antenna` (`p0`), `20: varres` (`p0, p1, W`), `21: varcap` (`p0, p1`), `25: crystal` (`p0, p1, gnd` — 2-pin quartz or 3-pin ceramic filter).
- **Semiconductors & Active Blocks (6–15):** `6: diode` (`anode, cathode`), `7: zener` (`anode, cathode`), `8: npn` / `9: pnp` (`B, C, E`), `10: njf` / `11: pjf` / `12: nmos` / `13: pmos` (`G, D, S`), `14: opamp` (`in_pos, in_neg, out`), `15: ic` (`p0..p3`).
- **Sources, Grounds & Topology/Auxiliary Classes (16–19, 22–24):** `16: voltage` (`pos, neg`), `17: gnd` (`gnd`), `18: junction` (`center`), `19: crossing` (`center`), `22: cap_plus` (`center`), `23: ext_port` (`pin`), `24: ic_pin` (`pin, exit`).

---

## 4. Detailed Step-by-Step Walkthrough of Every Algorithm Stage

### Stage 0 — Sheet Planning, Scale Estimation & Adaptive Tiling

- **Purpose:** Decide between direct 1-tile execution and adaptive IC-safe multi-tile execution, calibrate native symbol scale (`estimated_symbol_px`), prune blank/non-circuit tiles, orchestrate parallel tile perception, and stitch tile cores seamlessly onto one global sheet working canvas (`SheetState`) before global wire tracing.
- **Inputs:** Oriented sheet `bgr` image (`orig_px`), `img_meta`, `PipelineConfig` (`large_sheet_min_px=2200`, `tile_min_px=1024`, `tile_max_px=1344`, `tile_overlap=0.28`), and optional `VisionDetector`.
- **Outputs:** `TilePlan` (`is_tiled`, `tiles: List[TileSpec]`, `resize_scale=R_eff`, `grid_scale`, `ic_cores_px`, `coarse_ncb`), per-tile `List[TileResult]`, and stitched global `SheetState` (with initialized `CoordFrames`).
- **Detailed Algorithmic Steps:**
  1. **Single-Tile Fast Path:** If `not force_tiled` and `max(H, W) <= 2200` px, `_plan_single_tile` emits a single zero-overlap `TileSpec` (`tile_r00_c00`) and initializes `CoordFrames(resize_scale=1.0)`.
  2. **Low-Res Activity Maps & Symbol-Scale Probing (Multi-Tile):** `estimate_symbol_scale_and_plan_tiles` downsamples the sheet to `<= 1000` px, suppresses continuous outer page-border frame lines, and builds integral images for ink, Canny edges, and Harris corners (`_build_lowres_activity_maps`). It picks 3–4 quadrant-balanced highest-activity centers (`_find_top_activity_centers`), probes them at two crop scales (`800`, `1100` px) with `YOLOv11n-Pose` (`_estimate_symbol_span_with_detector`, falling back to stroke/CC heuristics if unavailable), and computes the scale-calibrated tile size `clamp(round(18 * est_span / 16) * 16, tile_min_px, tile_max_px)`.
  3. **Ink-Gated Keep-Core Windows & Sheet Working Scale:** `compute_tile_windows` builds overlapping windows (28% overlap) with exact midpoint Keep-Core partitions (`_partition`). Blank margin tiles fail the O(1) integral ink/edge density gate (`_apply_ink_gating`). `_sheet_resize` keeps native `R_eff = 1.0` whenever symbols are already `>= 34` px (upscaling up to `1.85x` only on dense low-DPI sheets where `tile < 1500` px), and derives `grid_scale = clip(80 / max(24, est_sym * R_eff), 0.75, 2.2)`.
  4. **Coarse Sheet Pre-Scan, Non-Circuit Blocks & Dedicated IC Tiles:** `detect_coarse_sheet_layout` runs a lightweight batched vision pre-scan to identify non-circuit title/legend/parts-table blocks (`coarse_ncb`, pruned from active tiles) and large `ic`/`opamp` detections that cross an interior Keep-Core seam or exceed `45%` of `tile_size`. `_plan_dedicated_ic_cores` merges adjacent IC cores (`_merge_disjoint_rects`) and appends dedicated `ic_tile_XX` windows with generous pin-routing padding so no large IC is split across a tile boundary.
  5. **Parallel Tile Perception:** `perceive_tiles` executes Stages 1–4 per tile inside a `ThreadPoolExecutor` (auto worker cap `min(6, max(1, cpu_count // 2))`, setting `cv2.setNumThreads(1)` to avoid nested OpenCV contention and pooling up to 3 `SchematicOCREngine` instances via `use_ocr_engine`), each inside an isolated `StageContext.for_tile` and `use_scale()` context. Each worker slices `no_text_binary`, `dotted_mask`, and 6-ch `neural_probs_u8` strictly to its Keep-Core (`_extract_tile_core_masks`) and merges child telemetry back into the parent `StageContext`.
  6. **Global Stitching & Cross-Seam Deduplication:** For 1-tile plans, `stitch_tiles` performs a zero-copy passthrough (`_stitch_single_tile_passthrough`). For multi-tile plans:
     - Pastes core `no_text_core` and `dotted_core` rasters onto `(H_work, W_work)` with regular tiles first and dedicated `ic_tile_*` cores overriding seam interiors (`_paste_tile_core_rasters`).
     - Filters per-tile elements, grounds, external ports, junctions, and crossings strictly to each tile's half-open Keep-Core (excluding `ic_cores_px` from regular tiles) and projects all coordinates (`bbox`, `pins`, `ic_pins`, `coil_taps`, `body_ring`, `plus_mark`, `arrow_anchors`) into global `work_px` (`_shift_element_to_global_work`).
     - Deduplicates cross-seam duplicates via spatial-hash grids preferring IC tiles, richer pin counts, and higher confidence (`_dedupe_cross_seam_elements`, `_dedupe_cross_seam_grounds`, `_dedupe_external_ports`, `_dedupe_xyc_points`).
     - Recomputes `non_circuit_blocks`, merges & deduplicates native-coordinate `sheet_tokens` preferring unclipped semantic tokens (`_dedupe_sheet_tokens`), runs downscaled interior OCR on any oversized stitched ICs (`>= 350` px) via `s3_components.ocr_oversized_ic_tokens`, and assembles `SheetState` via `SheetAssemblyInputs` in `_assemble_multi_tile_sheet_state`.
- **Key Modules & Entry Functions:**
  - `backend/recognition/tiling/planner.py`: `TilePlan`, `plan_tiles`, `_plan_dedicated_ic_cores`, `_sheet_resize`, `_build_adaptive_tile_specs`
  - `backend/vision_model/tile_planner.py`: `estimate_symbol_scale_and_plan_tiles`, `build_medium_tile_plan`, `_build_lowres_activity_maps`, `_estimate_symbol_span_with_detector`, `_apply_ink_gating`
  - `backend/vision_model/tiler.py`: `detect_coarse_sheet_layout`, `detect_large_schematic_tiled`, `detect_non_circuit_blocks`
  - `backend/recognition/tiling/perceive.py`: `perceive_tiles`, `perceive_tile`, `_extract_tile_core_masks`
  - `backend/recognition/tiling/stitch.py`: `stitch_tiles`, `SheetAssemblyInputs`, `_assemble_multi_tile_sheet_state`, `_dedupe_cross_seam_elements`, `_dedupe_sheet_tokens`
- **Diagnostic UI Layer:** Tiling telemetry in `meta["tiling_stats"]` (`rows`, `cols`, `active_tiles`, `skipped_tiles`, `ic_tiles`, `runtime_s`) and `meta["non_circuit_blocks"]`, visualized as dashed red exclusion boxes on `preprocessed` and `layer_background`.

---

### Stage 1 — Scan Conditioning & Orientation

- **Purpose:** Decode arbitrary vintage image formats at up to 300 MP with minimal RAM, apply optional ROI cropping, correct sideways/upside-down full-sheet page orientation (`90°`/`180°`/`270°`), normalize symbol scale when enabled, remove uneven paper lighting and 2D halftone stipple shading, binarize cleanly, despeckle, and deskew small scan tilt angles.
- **Inputs:** Raw image bytes (`PNG`, `JPEG`, `GIF`, `WEBP`, `BMP`) plus `PipelineConfig` (for `prepare_scan`), or per-tile `bgr` crop (`preprocess_vintage_image`).
- **Outputs:** `ScanPrepResult(bgr, img_meta, cropped, page_rotation_deg)` at sheet level; `(work_gray, binary_inv, resize_scale, skew_deg, is_dense_sheet)` and aligned `bgr_work` plus estimated `stroke_width` per tile.
- **Detailed Algorithmic Steps:**
  1. **Fast Memory-Safe Decode & ROI Crop:** `decode_gif_bytes` uses native `cv2.imdecode` for single-frame JPEG/PNG/WEBP/BMP (avoiding multi-GB RGBA buffers on 100+ MP scans, alpha-compositing onto white only if transparent pixels exist) and Pillow multi-frame content selection for animated/palette GIFs (`Image.MAX_IMAGE_PIXELS >= 300M`). If `config.has_crop` (`> 2%` width & height), crops the normalized ROI before orientation detection.
  2. **90°/180°/270° Page Orientation Detection:** On uncropped large sheets (`max(H, W) > 2200` px) with `auto_deskew` and `enable_ocr`, `detect_page_orientation_90` downscales to `<= 1600` px, runs `SchematicOCREngine.detect_boxes` (including prose) to accumulate aspect-weighted horizontal vs vertical text box weights (`_collect_orientation_axis_boxes`). If vertical text dominates (`v_weight >= 1.15 * h_weight` and `>= 6` boxes), selects 90°/270° mode; extracts up to 32 native-res line crops (rotated 90° CCW if vertical), runs ONE batched `electronics_ocr` forward pass on `0°` and `180°` rotated crops, scores schematic keywords/RefDes/values vs upside-down digit-letter gibberish (`_score_upright_text`), and conservatively rotates via `rotate_image_ccw` only on overwhelming vote margins (`>= 1.35x` for 90°/270°, `>= 1.8x` for 180°).
  3. **Optional Single-Tile Symbol-Size Normalization:** On 1-tile runs when `normalize_symbol_scale` is active, `compute_symbol_normalization` runs one untiled detector probe (`probe_symbol_span_from_image`) and computes `factor = clamp(symbol_norm_target_px / span, [min, max])`, overriding the image-size resize policy if `|factor - 1| > deadband` (preserving native detector input scale via `detector_input_rescale`).
  4. **Resolution Policy, Illumination Normalization & Binarization:** `preprocess_vintage_image` classifies `is_dense_sheet` (`Canny edge_density > 0.105` & `max >= 700` & not blurry) and `is_blurry_low_contrast` (`Laplacian var < 1200` & `p50 < 240`), upscaling tiny crops up to `3.5x` (`max < 280`), small crops up to `2.0x` (`max < 520`), or dense sheets up to `1.85x` (`max < 1500`). It applies mild unsharp masking on tiny/dense scans, auto-inverts dark blueprints (`median(gray) < 115`), divides out uneven yellowed paper creases via large elliptical morphological closing (`bg_k >= 21`), stretches faded contrast (`p2..p98`), and selects among three binarizers (Otsu+adaptive hybrid for blurry low-contrast scans, clean global threshold for uniform crisp GIFs, or Gaussian adaptive threshold for textured/dense scans, always zeroing background `gray_norm > 218`).
  5. **2D Halftone Stipple Removal & Stroke-Preserving Despeckle:** `remove_halftone_stipple_bands` finds tiny dot CCs (`area <= 14`, `max(w, h) <= 5`, excluding 1px-thin dashed strokes) forming dense 2D spatial clouds via `cKDTree` (`find_2d_stipple_dot_ids`), stripping stipple dots and their 1px gray halos without damaging decimal dots or polarity dots. Isolated noise specks (`area <= 2 * denoise_strength`) are removed via CC filtering.
  6. **Fine Auto-Deskew & Stroke-Width Estimation:** Probabilistic Hough lines (`cv2.HoughLinesP`) near `0°`/`90°` estimate median tilt; if `0.35° < |med| < 6.0°`, both `gray_norm` and `binary` are affinely deskewed. `align_bgr_work` aligns the color canvas when unskewed, and `estimate_wire_stroke_width` computes the 65th-percentile distance-transform wire stroke width to seed `ScaleContext`.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s1_scan.py`: `prepare_scan`, `decode_gif_bytes`, `detect_page_orientation_90`, `rotate_image_ccw`, `compute_symbol_normalization`, `preprocess_vintage_image`, `remove_halftone_stipple_bands`, `align_bgr_work`
  - `backend/recognition/wires/repair.py`: `estimate_wire_stroke_width`, `find_2d_stipple_dot_ids`
  - `backend/vision_model/scale_norm.py`: `probe_symbol_span`, `detector_input_rescale`
- **Diagnostic UI Layer:** `original` (bit-exact/oriented input scan) and `preprocessed` (dark-blueprint binarized/deskewed/despeckled ink canvas).

---

### Stage 2 — Offline Neural OCR & Surgical Text Removal

- **Purpose:** Extract all horizontal, vertical, lowered-subscript, and small residual text tokens directly from the untouched original scan (with dotted/dashed lines intact so decimal points never break), classify them into structured electronics roles, and surgically erase recognized text glyphs from `no_text_binary` / `no_text_gray` while strictly protecting crossing wires, circuit symbols, IC perimeter walls, and electrolytic `+` marks.
- **Inputs:** Preprocessed `gray`, `bin_u8`, optional `bgr_work`, estimated `stroke_w`, `OCRRecallConfig` (`ocr_recall_tuned.json`), `is_dense_sheet`, `min_wire_length`.
- **Outputs:** `TextLayer(tokens, text_mask, no_text_binary, no_text_gray, no_text_bgr, healed_intersections, counts_by_category, counts_by_direction, pass1/pass2 telemetry)`.
- **Detailed Algorithmic Steps:**
  1. **Native 5-Class Text Detection & Batched CRNN Recognition:** `extract_ocr_tokens` cleans residual stipple for OCR (`_clean_stipple_for_ocr`) and invokes `SchematicOCREngine.detect_and_recognize`:
     - `YoloTextDetector` (`yolov11n_text_circuit.onnx`) tiles/scans the image and detects 5 classes (`text_H`, `text_V`, `text_sub_H`, `text_sub_V`, `text_prose`) at `conf_thresh=0.26`, `iou_thresh=0.45`.
     - Horizontal boxes are batch-recognized by `electronics_ocr.onnx`; vertical boxes (`text_V`, `text_sub_V`) are batch-recognized in dual orientation (`0°` vs `180°` after 90° CW rotation, selecting orientation by CRNN confidence + `electronics_domain_bonus` so upside-down reads like `190ZM` for `WZ 061` are eliminated).
     - Pixel-verified decimal-dot recovery (`recover_missing_decimal_dot`) checks low-baseline dot CCs and widened inter-digit kerning gaps on 2-digit candidates (`47M` -> `4.7M`, `82K` -> `8.2K`).
  2. **Tiny-Font Upscale & Wire-Erased CC Residual Recall Passes:** When median horizontal box height indicates tiny text, an upscale recall pass recovers miniature labels. Additionally, `cc_residual._extract_cc_residual_raw_items` strips pale highlighter ribbons, morphologically erases long orthogonal wires (`erase_long_wires`), masks already-detected boxes, clusters remaining glyph-sized CCs (horizontal & vertical), and batch-recognizes up to `120` high-precision proposals (`cc_min_score=0.91`, single-char `0.96`).
  3. **Token Decoding, Subscript Rescue & Part-Number Completion:** Raw boxes are deduplicated (`_dedup_raw_ocr_boxes`), split/classified into structured `AnnotatedTextToken`s (`raw_box._extract_tokens_from_raw_box` + `classify.classify_text_token`), and refined by:
     - `subscript_refdes.rescue_subscript_refdes_tokens`: segments tall uppercase prefix + lowered smaller subscript digits (`R₅₇`, `C₁₀₇`, `Q₁₆`) and re-verifies suspicious/garbled RefDes tokens in one batched CRNN call.
     - `_merge_split_tokens` (joining adjacent/stacked part numbers backed by `KNOWN_PART_HINTS`), `_rescue_clipped_part_numbers` (edge-clipped prefix/suffix completion & pixel-verified right-clipped interior expansion e.g. `M4C-4` -> `M4C-41`), and `_link_stacked_multi_refdes`.
  4. **Pass-1 Wire-Safe & Symbol-Safe Surgical Text Removal:** `text_remover.remove_text_from_schematic` filters eligible `TextRemovalBox` candidates (`should_erase_box`, rejecting symbol gibberish like coil-loop `0000` or resistor-zigzag `AAA`) and builds three protective shields via `text_remover_masks.py`:
     - `_build_coarse_yolo_symbol_protection`: fast coarse `YOLOv11n-Pose` pass protecting discrete symbol core CCs (ellipse-masked for round BJTs), junctions, and outer IC/op-amp perimeter walls (while leaving IC interiors open for text erasure).
     - `is_plus_cross_cc`: protects crisp and bold electrolytic `+` polarity crosses from single-char erasure.
     - `_build_local_external_wire_masks`: box-local detection of external-extending horizontal, vertical, inter-wire connector, and 45° diagonal wires with cross-axis bus-leak suppression and narrow-neck cutting.
     - Erases approved binary ink strictly inside text boxes (never inventing foreground pixels) and records `gray_erase_mask` for faint-gray and red-ink voltage annotation whitening.
  5. **Solid Wire Intersection Healing & Grayscale/BGR Painting:** `s2_ocr.heal_wire_intersections_across_mask` precomputes cumulative-sum horizontal/vertical wire thinness masks (`_build_thin_masks`) and inspects every erased connected component to heal broken H wires (`_heal_cc_horizontal_wires`), V wires (`_heal_cc_vertical_wires`), and orthogonal T/L corners (`_heal_cc_corner_join`) wherever original ink coverage is confirmed (`>= 72%`–`92%`), clipped strictly to `orig_bin`. `_paint_erased_pixels_on_gray_and_bgr` paints erased pixels and safe 1px anti-aliased halos to sampled paper white on `no_text_gray` and `no_text_bgr`.
  6. **Closed-Loop Pass-2 Residual Text Cleanup (Optional Config-Gated):** When `text_remover_enable_pass2_cleanup` is enabled, `verify_and_clean_residual_text_pass2` runs one lightweight `YOLOv11n-Text` + `electronics_ocr` sweep on `no_text_gray`, tags Pass-1 overlaps, surgically erases verified residual text, re-heals wire intersections, and repaints `no_text_gray` / `no_text_bgr`.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s2_ocr.py`: `TextLayer`, `extract_text_layer`, `heal_wire_intersections_across_mask`, `_paint_erased_pixels_on_gray_and_bgr`
  - `backend/ocr/schematic_ocr_engine.py`: `SchematicOCREngine`, `YoloTextDetector`, `TextBoxDet`
  - `backend/ocr/electronics_ocr.py`: `recognize_general_ocr_crops`, `_infer_probs_batched`
  - `backend/ocr/extract.py`: `extract_ocr_tokens`, `_run_native_schematic_ocr_pass`, `_rescue_clipped_part_numbers`
  - `backend/ocr/cc_residual.py`: `_extract_cc_residual_raw_items`
  - `backend/ocr/subscript_refdes.py`: `rescue_subscript_refdes_tokens`
  - `backend/ocr/text_remover.py` & `text_remover_masks.py`: `remove_text_from_schematic`, `verify_and_clean_residual_text_pass2`, `_build_coarse_yolo_symbol_protection`, `_build_local_external_wire_masks`, `is_plus_cross_cc`
- **Diagnostic UI Layer:** `layer_text` (original grayscale scan with translucent magenta `text_mask` tint and category-colored OCR token boxes + direction badges) and `layer_text_removed` (clean `no_text_gray` canvas fed into Stage 3).

---

### Stage 3 — Neural Component Detection, Verification, IC Pins, Coils & External Ports

- **Purpose:** Detect all electronic symbols, pin keypoints, wire junctions, insulated crossings, capacitor `+` polarity marks, IC perimeter pins, and external edge/board ports; verify polarity and geometry via modular pixel/TTA verifiers; run component-anchored OCR rescues for missed flanking vertical labels and subscript RefDes; and perform lightweight pre-wire type disambiguation ahead of wire tracing.
- **Inputs:** `BackgroundLayer` (untouched `orig_gray`, `orig_binary`, `orig_bgr`), `TextLayer` (`no_text_gray`, `no_text_binary`, `no_text_bgr`, `tokens`), `VerifierFlags`, `is_tiled_crop`, `seam_edges`.
- **Outputs:** `ComponentsLayer(vector_graph, elements, grounds, dot_junctions, t_junctions, plain_crossings, external_ports, plus_marks, vision_res, fusion_stats)` plus updated `text_layer.tokens` from anchored rescues.
- **Detailed Algorithmic Steps:**
  1. **Scale-Normalized YOLOv11n-Pose Inference:** `_run_tile_vision_detection` invokes `VisionDetector.detect` via `scale_norm.detect_scale_normalized` on `text_layer.no_text_gray` (dotted lines intact). On medium/large un-tiled crops (`> tile_trigger_px=1100`), `detector.py` automatically runs Keep-Core overlapping sub-tiling (`build_medium_tile_plan` + `detect_large_schematic_tiled`) with weighted box/keypoint fusion (`tile_stitcher.py`), collinear IC merging (`merge_collinear_ic_detections`), cross-class crystal conflict resolution (`suppress_crystal_cross_class_conflicts`), and keypoint-derived `R0..R270` rotation inference (`infer_rotation_from_keypoints`).
  2. **Pure Neural-to-Element Fusion (`stages/fusion.py`):** `vision_to_elements` filters detections by class-calibrated confidence thresholds (e.g., stricter `gnd`/`antenna` `>= 0.36`, compact `ic` `>= 0.45`, rejecting low-conf circular FPs overlapped by `ext_port`), applies family-aware cross-class NMS (`_filter_and_dedup_vision_detections` using `TYPE_FAMILY` while preserving runner-up `alt_class`/`alt_conf` for Stage 7 OCR tie-breaking and keeping genuine parallel RC pairs), converts detections to typed `Element` + `Pin` records (`detection_to_pins`, inductor `(p0, p1, tap1, tap2)` geometry via `coils/tap_probe.py:compute_ind_tap_geometry`), and deduplicates junctions/crossings.
  3. **Ordered `VERIFIER_PIPELINE` (`stages/fusion.py:run_verifiers`, gated by `VerifierFlags`):**
     - `bjt_polarity_tta`: `verifiers/transistor_arrow.py:annotate_transistor_pixels` fits the optional circular body ring (`_fit_ring`), finds straight interior lead rays (`_lead_direction`), and profiles lead stroke width (`_width_profile`) to locate the emitter barb direction (`npn` outward vs `pnp` inward); then `verifiers/polarity_tta.py:refine_bjt_polarity` packs plain + mirrored BJT context crops at `48 px` and `64 px` symbol scales into shared `640x640` canvases for multi-view detector TTA voting (combined with the original detection + arrowhead vote, recording `polarity_votes`).
     - `diode_pixel`: `verifiers/diode.py:reconcile_diodes_and_polcaps_pixel` analyzes symmetric transverse width profiles `W_sym(s) = 2 * min(L_ext, R_ext)` on clean black ink (stripping colored highlights) to verify anode -> cathode direction and tag `pixel_verified_diode` (protecting diodes/LEDs from erroneous polcap hijacking during OCR reconciliation).
     - `ind_tap_sides`: `coils/tap_probe.py:_refine_ind_tap_sides_pixel` probes exiting tap wire ink on borderline spine-aligned middle taps (`|lat_px|` near zero) to determine local R0 `"L"` vs `"R"` exit sides across all 4 rigid rotations.
     - `polcap_plus`: `verifiers/polcap_plus.py:_attach_vision_cap_plus_marks` matches confident YOLO `cap_plus` marks (`conf >= 0.35`) to adjacent `cap`/`polcap` elements, promoting marked caps to `polcap` and aligning `(pos, neg)` pin order and LTspice rotation.
     - `junction_dot_vs_tee`: `_classify_junction_dot_vs_tee` separates fused junctions into filled solder `"dot"` vs 3-way `"tee"` junctions.
  4. **IC & Op-Amp Perimeter Pin Extraction (`backend/recognition/ic/`):** Runs on the **untouched** `orig_gray` / `orig_binary` / `orig_bgr` (stripping red/pink halftone shading via `_strip_chromatic_red_pink`) so interior/perimeter pin digits are intact:
     - `ic/nn_pins.py:enrich_ic_elements_with_pins` snaps rectangular IC frames (`frame_snap.py:measure_ic_frame_walls`, `_snap_ic_frame_cached`) or fits op-amp triangles (`_fit_opamp_triangle_geom_cached`), associates class-24 `ic_pin` detections, probes circled-badge exit wires (`_probe_circled_badge_exit_wire`), invokes 4 ablation-proven `hybrid_pins.py` completions only where NN coverage is incomplete (`_complete_nn_rect_ic_leads`, `_complete_nn_opamp_leads`, `_discover_opamp_exterior_digit_cands`, `_maybe_reclassify_boxed_opamp_as_ic`), and reads/fits pin numbers & DC voltage callouts (`pin_ocr.py`).
  5. **Post-YOLO Outline Hook -> External Ports (`backend/recognition/ports/`):** Strictly after IC pins, Stage 3 invokes `s4_outlines.extract_tile_outlines` so `bg_layer.dotted_mask` and `bg_layer.dotted_tracks` are available, then calls `ports/nn_ports.py:detect_external_edge_ports`. NN class-23 `ext_port` detections serve as the primary source, fused with tight hollow-ring geometry (`legacy_ports.py`) and retaining only ablation-proven border hollow-ring, explicit 1-wire `TP` test-point, and circled-number post rescues, labeled via `port_labels.py:_match_label_for_terminal`.
  6. **Shared Batched Component-Anchored OCR Rescues & Pre-Wire Type Reconciliation:** `reconcile_pre_wire_ocr_types` calls:
     - `rescue_component_anchored_tokens`: runs downscaled interior OCR on oversized shaded ICs (`>= 350` px, `ocr_oversized_ic_tokens`), then executes vertical flanking-strip OCR (`ocr/vertical_ocr.py:prepare_component_anchored_vertical_candidates`) and constrained-prefix missing-RefDes rescue (`ocr/subscript_refdes.py:prepare_missing_component_refdes_candidates`) sharing **one** `clean_image_for_vertical_ocr` wire-cleaned canvas per tile and **one** batched `electronics_ocr._infer_probs_batched` CRNN pass (`_run_batched_component_rescues`).
     - `ocr_type_reconcile` (gated by `VerifierFlags.ocr_type_reconcile`) + `reconcile_polcap_diode_spatial`: performs lightweight pre-wire visual class disambiguation (`cap <-> polcap`, `polcap <-> diode`, `diode <-> zener` via `sync_diode_zener_rotation`, `res -> varres`, `cap -> varcap`, transistor family refinement guarded by `part_number_overrides_polarity`) without assigning final RefDes/values.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s3_components.py`: `ComponentsLayer`, `extract_components_layer`, `rescue_component_anchored_tokens`, `_run_batched_component_rescues`, `ocr_oversized_ic_tokens`, `ocr_type_reconcile`, `reconcile_pre_wire_ocr_types`, `reconcile_polcap_diode_spatial`
  - `backend/vision_model/detector.py` & `tile_stitcher.py`: `VisionDetector`, `get_detector`, `suppress_crystal_cross_class_conflicts`
  - `backend/recognition/stages/fusion.py`: `vision_to_elements`, `detection_to_pins`, `VERIFIER_PIPELINE`, `run_verifiers`, `fuse_vision_and_vector_geometry`, `TYPE_FAMILY`
  - `backend/recognition/verifiers/{diode,polcap_plus,polarity_tta,transistor_arrow,transistor_pins}.py`
  - `backend/recognition/ic/{nn_pins,frame_snap,hybrid_pins,pin_ocr,geometry,pin_binding}.py`
  - `backend/recognition/coils/{tap_probe,grouping,layout,extra_taps}.py`
  - `backend/recognition/ports/{nn_ports,legacy_ports,port_labels}.py`
- **Diagnostic UI Layer:** `layer_components` (text-free grayscale overlaid with typed component bounding boxes, pin keypoints, `+` polarity badges, filled dot vs tee junctions, insulated crossings, IC pins, and external port rings).

---

### Stage 4 — Neural Non-Wire Outline Detection

- **Purpose:** Segment dashed RF/IF shield cans, dash-dot PCB section dividers, dotted module frames, and voltage callout boxes using channel 5 (`non_wire_outline`) of the 6-channel `wire_field.onnx` CNN — separating non-wire visual borders from electrical wires **without** ever erasing outlines prior to OCR or YOLO, while caching the 6-channel probability tensor for zero-overhead reuse in Stage 5.
- **Inputs:** Original `bgr` / `gray`, `orig_binary`, `no_text_binary`, detected `elements` + `grounds`, `VectorGraph`, `stroke_w` (and per-tile `probs_core` during multi-tile global stitching).
- **Outputs:** Updated `BackgroundLayer` (`dotted_mask`, `dotted_tracks`, `border_segments`, `neural_probs_u8`, `neural_probs_stride`, `neural_outlines_used`) on single-tile / per-tile runs; `SheetOutlinesResult` (global `dotted_mask`, `dotted_tracks`, `dotted_tracks_native`, `dotted_preview_mask`, stitched `probs_u8`, `comp_body_mask`, `el_masks`) on multi-tile runs.
- **Detailed Algorithmic Steps:**
  1. **Component Body Mask Construction:** Builds clean pinhole-filled binary ink (`_fill_small_pinholes`), filters valid grounds (`_is_valid_gnd_element`), and constructs the exact component interior mask (`_build_component_body_masks`) passed as channel 4 of `wire_field.onnx`.
  2. **6-Channel Feathered Streaming Inference (`WireFieldPredictor.predict_full_image`):** Tiles `bgr` + `comp_body_mask` into `640x640` windows with `96` px overlap (padded to multiples of 32), runs batched ONNX inference, applies sigmoid to obtain 6 probability maps (`wire_H`, `wire_V`, `wire_diag`, `junction`, `crossing`, `non_wire_outline`), blends overlaps via 2D raised-cosine (Hann) feathering in a memory-bounded rolling row-strip accumulator (`_resize_rolling_strip` / `_flush_rolling_strip`), and quantizes into a single `uint8[6, lh, lw]` array at `out_stride = compute_lattice_stride(stroke_w)`.
  3. **Wire-Preserving Neural Track & Mask Extraction (`wires/neural_outlines.py:extract_neural_outline_tracks_and_mask`):**
     - Unpacks float32 `(p_h, p_v, p_wmax, p_out)` from `probs_u8`.
     - Suppresses outline probability wherever solid electrical wire probability dominates (`p_wire_max` guard), ensuring crossing solid wires are never masked out.
     - Morphologically opens horizontal and vertical outline bands on the lattice, extracts connected-component track spans (`_extract_raw_axis_tracks`), merges collinear tracks across hollow terminal posts and crossing wires (`_merge_collinear_tracks`), and emits pixel-level `dotted_mask`, canonical `(orient, coord, s0, s1)` `dotted_tracks`, and `VecSegment` `border_segments`.
  4. **Seamless Multi-Tile Stitching (`stitch_sheet_outlines`):** When all non-empty tiles produced 6-channel `probs_core`, pastes per-tile probability cores onto ONE global `[6, lh_glob, lw_glob]` lattice with **zero** extra ONNX forward passes (`_stitch_tile_probs_to_lattice`, falling back to full-sheet `predict_full_image` only if any tile lacks 6-ch probs), extracts unified global tracks/shield boxes across tile seams, releases per-tile `probs_core` buffers, and forwards `probs_u8`, `comp_body_mask`, and `el_masks` directly to Stage 5.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s4_outlines.py`: `BackgroundLayer`, `SheetOutlinesResult`, `extract_tile_outlines`, `stitch_sheet_outlines`, `build_post_component_exclude_mask`, `refine_dotted_outlines_post_components`
  - `backend/vision_model/wire_field_infer.py`: `WireFieldPredictor`, `get_wire_field_predictor`, `predict_tile`, `predict_full_image`, `is_neural_outlines_enabled`
  - `backend/recognition/wires/neural_outlines.py`: `extract_neural_outline_tracks_and_mask`
- **Diagnostic UI Layer:** `layer_background` (UI Stage 1 / Execution Step 4 — "Non-Wire Outlines": clean ink canvas with amber-orange highlighted soft-blocked non-wire outline pixels and track/border catalog entries in `meta["layers"]["background"]`).

---

### Stage 5 — Hybrid Soft-Cost Wire Tracing

- **Purpose:** Trace exact electrical connectivity between all component pins, external ports, grounds, and net flags across the full sheet while strictly distinguishing solder-dot / T-junctions from dotless insulated 4-way `+` crossings, respecting component interiors and non-wire outlines, and bridging faded/OCR-interrupted traces only when geometrically proven.
- **Inputs:** `no_text_bin` (chromatic single-hue annotation ink stripped via `strip_red_annotation_ink`), `work_bgr`, `work_gray`, `comp_elements`, `grounds`, `external_ports`, `net_flags` (`build_rail_and_port_flags`), `ocr_tokens`, `yolo_junctions`, `yolo_crossings`, cached 6-ch `probs_u8`, `dotted_mask`, `dotted_tracks`, `VectorGraph`.
- **Outputs:** `GraphTraceResult` containing `element_pin_nets`, `comp_touches`, orthogonal `traced_segments`, `traced_junctions`, `traced_crossings`, `flag_to_net`, `net_to_comp_indices`, `two_pin_is_horiz`, `repair_stats`, and `promoted_boundary_flags`.
- **Detailed Algorithmic Steps:**
  1. **Coupled Magnetic Grouping & Core-Bar Isolation (`s5_wires.apply_magnetic_grouping_and_sync_taps`):** When `>= 2` inductors exist, `coils/grouping.py:detect_and_annotate_magnetic_groups` clusters coupled windings by shared axis, overlapping axial span (`>= 40%`), lateral spacing, enclosing dashed shield boxes, and shared `T*`/`L*`/`IT*` RefDes tokens (never grouping across intervening non-inductors). `classify_core_bar_strip` inspects the inter-winding gap strip to classify `"iron"`, `"ferrite"`, `"tuning_slug"`, or `"air"` cores, fixes outward clearance for ambiguous middle taps (`_ensure_outward_tap_clearance_px`), syncs tapped-coil `custom_pins`, and returns `core_bar_mask` so magnetic core strokes never short primary to secondary.
  2. **Component Body Masks & Declarative Family Profiles (`wires/profiles.py`, `wires/body_masks.py`):** Maps every component type to a `ComponentWireProfile` defining exact interior keep-out geometry (`triangle`, `round`, `capacitor` with plate expansion, `axial`, `crystal`, `antenna`, `ic_box`, `gnd`), local 45° diagonal routing pads (transistors & diagonal bridge diodes), and outward lead probe rules. Builds `comp_body_mask`, per-pixel `comp_owner` index, `diag_zone_lat`, and bezel masks (`_compute_bezel_mask` preventing outer cabinet frames from shorting nets).
  3. **Hybrid Analytical + Neural `WireCostField` (`wires/analytical_cost.py`, `wires/hv_graph.py`, `wires/neural_cost.py`):**
     - **Analytical Sub-Pixel Foundation:** `build_analytical_wire_cost_field` despeckles/recovers faint grayscale ink, maps neutral ink darkness to traversal cost (`1.0` strong ink, `8.0..1.0` faint ramp, `_INF_COST` background), computes pixel-exact lattice boundary seam continuity (`_compute_seam_costs` blocking 1px white gaps between closely spaced parallel buses), marks OCR text-box bridge zones (`_OCR_BRIDGE_COST=3.5`), and runs vectorized H/V stroke-run extraction (`hv_graph._detect_hv_crossings_and_junctions`) to locate bare 4-way crossings and solid dots.
     - **6-Channel Neural Fusion:** `build_neural_wire_cost_field` reuses Stage 4's cached `probs_u8` (zero extra ONNX calls), converts directional probabilities `p_h`, `p_v`, `p_d` into `-log(P)` soft costs fused with analytical sub-pixel seam guards, fuses neural + analytical + YOLO junction/crossing priors (`p_junc`, `p_cross`, `crossing_zones`), and applies directional `p_outline` soft-blocking along non-wire outline axes while keeping perpendicular crossing wires open.
  4. **Terminal Seeding (`wires/terminal_seeding.py:_seed_all_terminals`):** Seeds lattice terminals (`_Terminal`) for component pins (outward ray probing along keypoint/lead exit vectors + rim fallbacks for unseeded sides), `ext_port` posts, validated `gnd` anchors, rail/net flags, and sheet/seam borders; records zero-cell component-to-component touches as `_DirectBridge` candidates.
  5. **Sparse 2-Layer (H/V) + Local Diagonal CSR Graph (`wires/voronoi_kruskal.py:_build_two_layer_csr_graphs`):** Constructs two sparse CSR graphs over `2 * n_cells` nodes (Layer 0 = H, Layer 1 = V): `g_ink` (pure high-support wire ink) and `g_full` (full soft-cost graph including OCR/faint bridges). Adds `H <-> V` layer-switch edges everywhere *outside* `no_switch_lat` bare crossing zones (low `0.5` cost on verified junctions, `3.0` on ink corners, `14.0` on weak/text cells) and vectorized local 45° diagonal edges inside transistor/bridge-diode diagonal zones.
  6. **Multi-Pass Voronoi-Kruskal Connectivity Solver (`_run_voronoi_kruskal_and_rescue`):**
     - Applies verified `_DirectBridge` touches and merges same-cell seeds (`_merge_same_cell_seeds`).
     - **Pass 1 (Pure-Ink Voronoi-Kruskal):** Multi-source Dijkstra on `g_ink` partitions the lattice into Voronoi basins; boundary edges between adjacent basins are sorted by cost and merged via Kruskal Union-Find only if `_verify_candidate_path` passes (`allow_ocr_bridge=False`).
     - **Pass 2 (Net-Seeded Soft-Bridge Voronoi-Kruskal):** Re-seeds from all Pass-1 net components and runs multi-source Dijkstra on `g_full`, allowing path-verified OCR-box and faint-ink bridges (`allow_ocr_bridge=True`).
     - **Pass 2b (Boundary-Grazed Pinch Bridge — `_run_pass2b_pinch_bridge`):** Recovers legitimate wires separated by a single component-body-grazed lattice cell (e.g., sloped op-amp rim) when adjacent Pass-1 pure roots connect directly in pixels without shorting a 2-pin component across itself.
     - **Pass 3 (Bounded Degree-0 Pin Rescue — `_run_pass3_pin_rescue`):** Runs bounded local Dijkstra (`limit=260.0`) from up to 48 still-degree-0 interior pins to existing traced nets, accepting the lowest-cost verified path.
     - **Pass 3b (Trapped-Pocket Direct Bridge — `_run_pass3b_pocket_bridge`):** Probes short outward pixel rays (`<= 4.5 * stroke_w`) from remaining degree-0 pins trapped directly against a neighboring component rim.
  7. **Strict 4-Invariant Candidate Path Verifier (`wires/path_verifier.py:_verify_candidate_path`):** Every candidate Kruskal/rescue path is sampled at ~1 px resolution and rejected if it violates any of 4 anti-false-short invariants:
     - **Invariant 1a (Lattice Seam Continuity — `_check_seam_continuity`):** Blocks stepping across `>= 1` px white gaps at lattice cell boundaries unless both sides have collinear wire/pin support (or a 1 px AA pinch at a genuine 90° L-corner).
     - **Invariant 1b (Bounded White Fade Gap — `_verify_white_fade_run`):** Outside OCR boxes, non-ink runs must stay straight, collinearly anchored on both ends, bounded within `max_fade_gap`, and backed by `orig_gray` continuity.
     - **Invariant 2 (OCR Text-Box Bridge Proof — `_verify_ocr_gap_run`):** Bridges crossing erased OCR text boxes must remain strictly straight and axis-consistent (no turning inside a text box), bounded by `max_ocr_gap`, collinearly anchored at entry & exit, and confirmed by dark pixel continuity in `orig_gray`.
     - **Invariant 4 (Body, Blocked-Mask & Crossing-Armpit Guards — `_sample_path_pixels`, `_check_crossing_armpit_guard`):** **4a** forbids passing through any foreign component body (`comp_owner`), **4b** forbids traversing un-inked `blocked_px` (outlines/core bars/bezels), and **4c** prevents bare 4-way crossing-zone armpit corner-cutting (turning H->V inside a crossing halo) — alongside overall non-OCR mean ink support (`>= min_support`) and white-fraction limits.
  8. **Polyline Simplification, Rail Unification & Deterministic Net Naming (`wires/net_naming.py`):** Simplifies lattice paths into centerline-snapped orthogonal `TraceSegment`s (`_path_to_orthogonal_segments`, `_coalesce_net_segments`), attaches net flags and unifies **only** true global power/ground rails (`_is_global_rail_flag_name`: `0`, `GND`, `VCC`, `+15V`, `-15V`, etc. — never unsigned DC test-point voltages like `6.3V`), promotes genuine sheet-boundary exiting leads, assigns deterministic net names (`0` for ground, named rails/ports, `N001..`), prunes unanchored floating segments, emits `TracedJunction`s & `TracedCrossing`s, and assembles `comp_touches` & `element_pin_nets`.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s5_wires.py`: `strip_red_annotation_ink`, `build_rail_and_port_flags`, `apply_magnetic_grouping_and_sync_taps`, `build_cached_neural_cost_field`, `trace_wires`, `prune_disconnected_ext_ports`
  - `backend/recognition/wires/tracer.py`: `trace_pin_connectivity`
  - `backend/recognition/wires/{profiles,body_masks,analytical_cost,hv_graph,neural_cost,terminal_seeding,voronoi_kruskal,path_verifier,net_naming,repair,schema}.py`
- **Diagnostic UI Layer:** `layer_lines` (net-colored traced wire segments over blueprint `no_text_binary`, with traced junctions, crossings, external port squares, and amber outline overlay) and `wires` / `vectors`.

---

### Stage 6 — Schematic Grid Projection & Orthogonal A* Routing

- **Purpose:** Project traced components, custom multi-pin ICs, tapped coils, and electrical connectivity onto the clean 16-unit LTspice schematic CAD grid (`GRID_SIZE = 16`), guarantee exact pin-to-net preservation (including 8-way transistor chirality and zero unintended wire shorts), route clean orthogonal Steiner trees following original scan wire corridors, eliminate micro-elbows and dangling stubs, and emit minimal net/ground flags.
- **Inputs:** `GraphTraceResult`, `comp_elements`, initial `ComponentModel` list (`build_line_layer_components`), `net_flags`, `ocr_tokens`, `px_to_sch`, `ext_port_start_idx`.
- **Outputs:** Finalized grid-placed `components`, pruned `comp_elements`, orthogonal `WireModel` list, same-net `JunctionModel` list, `NetLabelModel` list (plus `LineLayer` for 1-tile runs), and IC `annotations["ic_pins"][*]["net"]` bindings.
- **Detailed Algorithmic Steps:**
  1. **Initial Grid Placement & Custom Geometry (`s6_layout.build_line_layer_components`):** Places each `Element` onto the 16-unit grid (`_place_component_for_center`, aligning 2-pin axial centers to pin keypoints), constructs dynamic `custom_pins`/`custom_bbox` for 3-pin crystals (`build_crystal_3pin_custom_pins`), tapped inductors (`build_tapped_ind_custom_pins`), and grid-aligned rectangular/triangular multi-pin ICs (`ic/geometry.py:build_grid_aligned_ic_geometry`), and appends `ext_port` components.
  2. **Orientation Reconciliation & Pin-to-Net Binding (`layout/pin_binding.py`):**
     - Reconciles 2-pin axis orientation and unverified polcap polarity (`_align_two_pin_orientation`).
     - Resolves 3-pin transistor chirality across all 8 LTspice orientations (`R0..R270`, `M0..M270`) purely by pin role (`B/G`, `C/D`, `E/S`) via `verifiers/transistor_pins.py` (`_bind_transistor_pins`), detecting inline-C/E layouts (`build_inline_transistor_custom_pins`) so polarity or mirroring never swaps C and E nets.
     - Binds traced `PinTouch` nets to exact world pins for custom ICs, 3-pin crystals, axial+side-pin `varres`/tapped coils, and passives (`_assign_component_pin_nets`), reconciling border-clipped partial components and attaching any isolated 5+-pin coil spine taps (`coils/extra_taps.py`).
  3. **Wire-Track Alignment, Magnetic Group Locking & Separation (`layout/placement.py:place_components_on_grid`):**
     - Clusters traced H/V segments into length-weighted 16-unit bus tracks (`_build_snapped_wire_tracks`) and aligns component pins onto dominant tracks (`_WireTrackAligner`) while keeping coupled magnetic groups rigidly aligned (`coils/layout.py:align_magnetic_groups_on_grid`).
     - Nudges colliding distinct-net pins off shared `(x, y)` grid coordinates (`_resolve_grid_pin_collisions`), separates collinear overlapping 2-pin bodies, and builds `_ProjectedPinIndex`.
  4. **Corridor-Guided 2-Layer Orthogonal Steiner A* & PathFinder Rip-Up (`layout/grid_index.py`, `layout/astar.py`, `layout/router.py`):**
     - Clusters global power/ground rail terminals spatially so distant ground pins receive local `0` flags instead of sprawling sheet-wide bus wires, nudges non-pin anchors off IC/pin obstacles (`_nudge_anchor_off_obstacles`), and builds per-net `NetRouteSpec`s with `CorridorDistanceField` (Manhattan distance to projected scan wire corridors), `_ObstacleMap` (IC interiors, 2-pin bodies, magnetic core gaps, foreign pins), and 2-layer `(H, V)` `_RouterOccupancy`.
     - `route_schematic_nets_astar` routes each net as a multi-source Steiner tree (`_route_single_net_steiner` -> `_astar_connect_to_terminal`) minimizing step length + `bend_penalty=2.5` + `crossing_penalty=4.5` + `corridor_weight=1.6` + pin outward exit direction penalty (`_pin_exit_penalty`).
     - Runs up to `max_ripup_passes=3` of bounded PathFinder rip-up-and-reroute (`_HistoryPenalties`), bumping historical congestion penalties (`history_increment=12.0`) on contested edges/vertices until zero shorts remain.
  5. **Planar Coalescing, Strict Zero-Dangling Enforcement & Micro-Elbow Cleanup (`layout/planar.py`, `layout/cleanup.py`):**
     - `_planarize_net_segments` merges collinear 1D intervals in O(W log W) and splits at every same-net intersection and pin/label anchor.
     - `enforce_strictly_connected_wires` peels unanchored dangling tips and drops unanchored floating components, then `_reconstruct_maximal_wires` emits minimal maximal segments.
     - `_ElbowStraightener` straightens short micro-elbows and Z-doglegs and snaps `ext_port` corners conflict-free using `_GridWireIndex` (guaranteeing zero collisions with foreign nets, pins, or component bodies).
     - `_emit_clean_same_net_junctions` emits `JunctionModel` dots strictly at same-net vertices of degree `>= 3` (never on insulated crossings).
  6. **Net Label Emission, Orphan Port Pruning & IC Pin Sync (`layout/labels.py`, `s5_wires.py`, `s6_layout.py`):**
     - `_LabelEmitter` places ground (`0`), named rail, split-cluster, and floating custom-pin `NetLabelModel`s, matching external port flags cleanly and dropping any label that would erroneously merge two distinct traced nets (`_drop_net_merging_labels`).
     - `prune_disconnected_ext_ports` drops orphan `ext_port`s that attached to zero routed wires; `ic/pin_binding.py:bind_traced_nets_to_ic_pins` and `s6_layout.sync_ic_pin_nets` propagate traced net names onto every IC pin record.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s6_layout.py`: `LineLayer`, `build_line_layer_components`, `route_schematic_grid`, `sync_ic_pin_nets`, `extract_line_layer`
  - `backend/recognition/layout/pin_binding.py`: `_align_component_orientations_to_trace`, `_bind_transistor_pins`, `_assign_component_pin_nets`
  - `backend/recognition/layout/placement.py`: `GridPlacementResult`, `place_components_on_grid`
  - `backend/recognition/layout/grid_index.py`: `CorridorDistanceField`, `_ObstacleMap`, `_RouterOccupancy`
  - `backend/recognition/layout/astar.py`: `NetRouteSpec`, `AStarRouteResult`, `route_schematic_nets_astar`
  - `backend/recognition/layout/planar.py`: `_GridWireIndex`, `_planarize_net_segments`, `enforce_strictly_connected_wires`, `_emit_clean_same_net_junctions`
  - `backend/recognition/layout/cleanup.py`: `_ElbowStraightener`
  - `backend/recognition/layout/labels.py`: `_LabelEmitter`, `_drop_net_merging_labels`
  - `backend/recognition/layout/router.py`: `project_trace_to_schematic_grid`, `route_placed_components`
- **Diagnostic UI Layer:** Interactive 16-unit LTspice schematic canvas (`SchematicModel`), compact vector SVG (`build_compact_vector_svg`), and sheet-level `wires` preview.

---

### Stage 7 — Semantic RefDes, Value & Part-Number Labeling

- **Purpose:** Run **one unified global OCR association pass** across the sheet to bind RefDes (`R101`, `C42`, `Q15`, `IC3`), nominal values (`4.7k`, `47u/25V`, `100p`, `0.22`), and vintage part numbers (`2SC1815`, `2SA733`, `1S2473`, `TA7136P`, `WZ-140`) to detected components — refining borderline visual classes while strictly preserving routed pin coordinates and never inventing fake auto-numbered RefDeses.
- **Inputs:** Routed `components`, `wires`, native `comp_elements`, `tokens` (single-tile `text_layer.tokens` or multi-tile native `sheet_tokens`), `px_to_sch`, `is_tiled`, `enable_ocr`.
- **Outputs:** Annotated `components` (with `refdes`, normalized `value`, `part_number`, `model`, `annotations["refdes_source"]`, `annotations["value_source"]`), updated `tokens` (marking `assigned_element_id`), unmatched `TextNoteModel` list, and `labeling_stats`.
- **Detailed Algorithmic Steps:**
  1. **OCR Token Classification, Confusion Repair & Fuzzy Lexicon Matching (`ocr/classify.py`, `ocr/repair.py`, `ocr/fuzzy_part.py`):**
     - `classify_text_token` normalizes raw OCR text, splits glued RefDes+value strings (`_split_glued_refdes_value`), strips multiplicity (`x2`) / JIS hFE rank lists / glued alternate-part tails (`_pn_strip_suffixes`, `_pn_strip_glued_tails`), parses shared legends (`parse_shared_legend`), and classifies tokens into `refdes`, `multi_refdes`, `value`, `part_number`, `net`, or `other` with `comp_hint` and `parsed_value`.
     - `fuzzy_known_part` computes OCR-confusion-weighted Levenshtein edit distance (`ocr_edit_distance` with cheap confusable glyph pairs such as `5/S`, `1/I/L/J`, `0/O/D/Q`, `8/B/3` and `FREE`/`STRICT`/`PREFIX` modes) against `KNOWN_PART_HINTS` (`backend/common/part_registry.py`) so low-DPI reads resolve uniquely without corrupting valid uncatalogued parts.
  2. **IC Pin Guard, Compatibility Cost Matrix & Hungarian Assignment (`ocr/associate_cost.py`, `ocr/associate.py`):**
     - `_detect_ic_pin_tokens` flags bare unitless integers (`10..44`) sitting along large IC perimeters so pin numbers never hijack nearby passive value slots.
     - `annotate_elements_with_ocr` links detached multiplicity suffixes (`x2`) and multi-RefDes headers (`Q1, Q2`), then executes ordered global assignment passes (shared legends, RefDes, part numbers, nominal values, and cross-family tie-breaking) using `_solve_global_assignment` (`scipy.optimize.linear_sum_assignment` Hungarian solver) weighted by bbox distance, same-family / cross-family compatibility tables (`ocr_normalizations.json`), orientation affinity, and paired RefDes-value geometry.
  3. **Resistor Series-Band Recovery & Capacitor Voltage Guard (`ocr/associate_res.py`):**
     - `_guard_adjacent_cap_voltage_tokens` demotes split electrolytic voltage ratings (`/25`, `16`, `35`, `50`, `63`) adjacent to capacitor tokens so they never attach as bogus resistor values.
     - `_build_res_series_bands` clusters local stage resistor RefDes numbers (e.g., `R201..R250`) to recover clipped bare-integer resistor RefDes (`_recover_clipped_resistor_refdes`) and resolve contextual RKM sub-ohm notation (`_resolve_contextual_rkm_subohm`).
  4. **O(N) Large-Sheet Partitioning & Global Callout Propagation (`ocr/large_sheet.py`):** On multi-tile sheets (`is_tiled=True`), `_prepare_native_sheet_elements` creates native-pixel shallow views of real `comp_elements` (preserving all typed `polarity`, `vision_conf`, `vision_alt_class`, `ic`, and `coil` metadata), runs `reconcile_polcap_diode_spatial`, and executes `annotate_large_sheet_elements`:
     - Partitions elements into spatial clusters and recursively bisects oversized clusters (`_bisect_large_cluster`, `max_cluster_elements=45`) along widest-axis spatial gaps for O(N) runtime with zero cross-stage leakage.
     - Propagates global shared callouts, multi-RefDes part lists, and dual-package transistor pairs (`DUAL_TRANSISTOR_PARTS`) across cluster boundaries.
     - Runs `_reconcile_borderline_classes_with_ocr` (now living directly in `stages/s7_values.py`) to resolve borderline runner-up vision classes (`alt_class`/`alt_conf`) when strongly corroborated by OCR evidence (respecting `verifiers/polarity_tta.py:part_number_overrides_polarity` so pixel-verified BJT polarity is not falsely flipped by a neighboring part number).
  5. **Pin-Preserving Type/Rotation Sync & Finalization (`s7_values._finalize_labeled_components`):**
     - Whenever OCR refines a component's type or rotation (`_sync_component_types_and_rotations`), `update_component_type_preserving_pins` shifts `(comp.x, comp.y)` (preserving transistor role orientation via `rotation_preserving_roles` and bridging/trimming wire tips if pin spans change) so every routed pin stays electrically attached.
     - Preserves printed OCR RefDes verbatim (`refdes_source="ocr"`) or leaves `refdes=""` (`refdes_source="none"`, **zero** invented auto-numbers), normalizes values via `normalize_vintage_value`, binds SPICE `model` names from `VINTAGE_MODELS` / `part_number`, re-syncs IC pin nets, and emits unassigned schematic tokens (`refdes`/`value`/`part_number`/`multi_refdes`) as non-SPICE `TextNoteModel`s.
- **Key Modules & Entry Functions:**
  - `backend/recognition/stages/s7_values.py`: `label_sheet_components`, `label_circuit_from_layers`, `associate_sheet_ocr`, `update_component_type_preserving_pins`, `_reconcile_borderline_classes_with_ocr`, `_finalize_labeled_components`
  - `backend/ocr/classify.py`: `classify_text_token`, `classify_token_category`, `parse_shared_legend`, `electronics_domain_bonus`
  - `backend/ocr/repair.py`: `_repair_part_number_ocr`, `_split_glued_refdes_value`, `_repair_noisy_refdes_pair`
  - `backend/ocr/fuzzy_part.py`: `fuzzy_known_part`, `ocr_edit_distance`
  - `backend/ocr/associate.py`, `associate_cost.py`, `associate_res.py`: `annotate_elements_with_ocr`, `_solve_global_assignment`, `_detect_ic_pin_tokens`, `_recover_clipped_resistor_refdes`, `_guard_adjacent_cap_voltage_tokens`
  - `backend/ocr/large_sheet.py`: `annotate_large_sheet_elements`, `_bisect_large_cluster`
- **Diagnostic UI Layer:** `detections` (final labeled schematic overlay with RefDes, values, part numbers, confidence, pins, junctions/crossings, and OCR token boxes, plus `meta["layers"]["labeling"]` and `ocr_tokens`).

---

### Stage 8 — Reporting, Previews, ERC, Simulation & LTspice Export

- **Purpose:** Assemble the finalized `SchematicModel`, read-only UI layer catalog, structured recognition metadata, functional module clusters, diagnostic & 1:1 native-resolution previews, compact vector SVG, Electrical Rule Check (ERC) diagnostics + auto-fixes, standard SPICE (`.cir`) and LTspice (`.asc`) netlist/schematic exports (with round-trip import), and SPICE-grade MNA analog circuit simulation (`.op`, `.ac`, `.tran`).
- **Inputs:** Finalized `SheetState` (`components`, `wires`, `schematic_junctions`, `labels`, `notes`, `trace_result`, `tokens`, `tile_results`), `StageContext`, `CoordFrames`, and `bgr`.
- **Outputs:** `RecognitionResult(schematic, meta, ocr_tokens, previews, vector_summary, vector_svg)`, lazy full-resolution layer PNGs, `ExtractedTopology`, `ERCReport`, `.asc` / `.cir` / `.svg` / `.json` artifacts, and `.op`/`.ac`/`.tran` simulation results.
- **Detailed Algorithmic Steps:**
  1. **Schematic Model, Module Clustering & Read-Only Reporting (`backend/recognition/report/`):**
     - `schematic.py:build_schematic_model` computes grid-snapped sheet dimensions and `image_transform` (`scale`, `offset_x`, `offset_y`, `img_width`, `img_height`).
     - `modules.py:cluster_detected_modules` groups dense multi-stage components into semantic functional blocks (`meta["detected_modules"]`).
     - `catalog.py` builds the unified 5-stage UI decomposition catalog (`build_layered_decomposition_meta` / `build_tiled_layers_meta`, using `TiledStageSummaryInputs` for `_build_tiled_stage_summaries`) following `PIPELINE_ORDER = ("original", "layer_text", "layer_components", "layer_background", "layer_lines", "detections")`.
     - `meta.py` builds `meta["tiling_stats"]` via `build_tiling_stats(TilingStatsInputs)` and `result["meta"]` via `build_recognition_meta(RecognitionMetaInputs)` (including `config`, `stage_timings_s`, `degraded`, `quality_warning`, `external_ports`, and `serialize_ocr_tokens`).
     - `previews.py`, `overlay_draw.py`, and `vectorizer.py` render base64 PNG diagnostic layers (`build_diagnostic_previews`, `render_layer_previews`, `build_sheet_previews`) and `build_compact_vector_svg`.
  2. **1:1 Native-Resolution Lazy Layer Server (`backend/fullres_previews.py`):** Serves all 10 `VALID_LAYERS` (`original`, `preprocessed`, `vectors`, `wires`, `detections`, `layer_background`, `layer_text`, `layer_text_removed`, `layer_components`, `layer_lines`) at full native resolution with zero 2400 px downscaling, using on-demand rendering + disk/LRU caching for Storefront (`/api/jobs/{job_id}/image/{layer}`) and Workbench (`/api/assets/{asset_id}/{layer}`).
  3. **Topology Extraction & SPICE `.cir` Netlisting (`backend/netlist.py`):** `extract_topology` runs an O(P + W) Union-Find over wire endpoints, component pins (respecting `custom_pins` and NC pins), explicit `JunctionModel` dots, and `NetLabelModel` flags (strictly honoring LTspice crossing-without-dot insulation). `generate_spice_netlist` emits standard SPICE decks with split tapped inductors (`split_tapped_inductance` / `split_multi_tapped_inductance`), mutual coupling `K` cards for magnetic groups, and curated vintage `.model` cards (`backend/common/part_registry.py` + `vintage_library.py`).
  4. **Electrical Rule Check & Auto-Fix (`backend/erc_validator.py`):** `run_erc` performs 10 structured checks (empty schematic, missing ground `'0'`, unlabeled/duplicate RefDes, unconnected pins, single-pin dangling nets, shorted 2-terminal parts, voltage-source loops, floating DC islands without path to ground, unparseable/European values, semiconductor pin sanity, plus post-DC reverse-biased electrolytic & resistor power checks) and flags auto-fixable issues (`auto_fix_schematic`).
  5. **LTspice `.asc` Round-Trip Export & Import (`backend/ltspice_asc.py`):** `export_ltspice_asc` writes authentic Version 4 `SHEET`, `WIRE` (automatically splitting wires at explicit junction dots in O(W + J) via `_split_wires_at_junctions` so LTspice renders dots vs insulated crossings identically), `FLAG`, `SYMBOL`, `SYMATTR`, and embedded SPICE directives (`K` coupling + `.model` cards), alongside `export_ltspice_asy_files` for custom IC/tapped-coil symbol files. `import_ltspice_asc` supports full round-trip `.asc` re-import.
  6. **MNA Analog Circuit Simulator (`backend/simulator.py`):** `run_simulation` compiles passive components, coupled transformers, independent sources (DC/AC/SINE/PULSE), and nonlinear vintage semiconductor models (Shockley/Zener diodes, Ebers-Moll BJTs with Early effect & junction capacitances, Shichman-Hodges JFETs/MOSFETs, finite-gain/GBW op-amps) into Modified Nodal Analysis matrices with SPICE-standard PN-junction step limiting (`_pnjlim`), supporting `.op` DC operating point, `.ac` small-signal Bode sweep, and `.tran` transient waveform simulation.
- **Key Modules & Entry Functions:**
  - `backend/recognition/report/{meta,catalog,schematic,modules,previews,overlay_draw,vectorizer}.py`: `RecognitionMetaInputs`, `TilingStatsInputs`, `TiledStageSummaryInputs`, `build_recognition_meta`, `build_tiling_stats`, `build_schematic_model`, `build_layers_catalog`, `build_diagnostic_previews`, `build_sheet_previews`, `render_layer_previews`, `build_compact_vector_svg`
  - `backend/fullres_previews.py`: full native-resolution 10-layer diagnostic image renderer & cache
  - `backend/netlist.py`: `extract_topology`, `extract_point_to_net`, `generate_spice_netlist`
  - `backend/erc_validator.py`: `run_erc`, `auto_fix_schematic`
  - `backend/ltspice_asc.py`: `export_ltspice_asc`, `export_ltspice_asy_files`, `import_ltspice_asc`
  - `backend/simulator.py`: `run_simulation`
- **Diagnostic UI Layer:** Full 10-layer Storefront/Workbench inspector (`original`, `preprocessed`, `vectors`, `wires`, `detections`, `layer_background`, `layer_text`, `layer_text_removed`, `layer_components`, `layer_lines`), interactive ERC overlay, Bode/Oscilloscope plots, and downloadable `.asc` / `.cir` / `.svg` / `.json` / `.zip` bundles.

---

## 5. Module-to-Stage Quick Reference Table

| Package / Module | Algorithm Stage(s) | Core Responsibility | Key Entrypoints / Types |
|---|---|---|---|
| `backend/common/` (`color`, `geometry`, `scale`, `part_registry`, `dataset_registry`, `image_headers`) | Shared Leaf (Stages 0–8) | Chromatic ink masking, `UnionFind` / IoU / stroke-width math, thread-local `ScaleContext` & `ScaleParams`, vintage part/SPICE registry (`KNOWN_PART_HINTS`), fast image header parsing | `extract_clean_black_ink`, `UnionFind`, `auto_grid_scale`, `ensure_scale`, `update_scale`, `resolve_vintage_model` |
| `backend/vision_model/` (`onnx_runtime`, `schema`, `detector`, `scale_norm`, `tile_geometry`, `tile_planner`, `tile_stitcher`, `tiler`, `wire_field_infer`) | Pure ONNX Leaf (Stages 0, 1, 2, 3, 4, 5) | Zero-upward-import ONNX Runtime sessions, 26-class pose schema (pure dicts `to_ports()`), YOLOv11n-Pose inference & Keep-Core tiling/stitching, symbol-scale probing & ink-gated tile planning, 6-ch `wire_field.onnx` Hann-feathered streaming | `get_or_create_session`, `VisionDetector`, `VisionResult`, `estimate_symbol_scale_and_plan_tiles`, `detect_large_schematic_tiled`, `WireFieldPredictor`, `predict_full_image` |
| `backend/ocr/` (`schematic_ocr_engine`, `electronics_ocr`, `engine`, `extract`, `preprocess`, `primitives`, `raw_box`, `cc_residual`, `subscript_refdes`, `vertical_ocr`, `text_remover`, `text_remover_masks`, `ocr_recall_config`) | Stages 1, 2, 3 | 5-class `YOLOv11n-Text` + 47-token `electronics_ocr` CRNN, multi-pass token extraction, decimal-dot recovery, CC residual & component-anchored vertical/subscript rescues, Pass-1 & Pass-2 wire/symbol-safe text removal | `SchematicOCREngine`, `extract_ocr_tokens`, `remove_text_from_schematic`, `verify_and_clean_residual_text_pass2`, `clean_image_for_vertical_ocr`, `rescue_subscript_refdes_tokens` |
| `backend/ocr/` (`classify`, `repair`, `fuzzy_part`, `associate`, `associate_cost`, `associate_res`, `large_sheet`, `common`) | Stages 2, 7 | Token role classification, OCR confusion repair, weighted fuzzy part-number matching, IC-pin guard, Hungarian assignment, resistor series-band recovery, O(N) large-sheet clustered association | `classify_text_token`, `fuzzy_known_part`, `annotate_elements_with_ocr`, `annotate_large_sheet_elements`, `_solve_global_assignment` |
| `backend/recognition/pipeline.py` | Orchestrator (Stages 0–8) | Unified single-tile & multi-tile DAG orchestrator (`s1_scan` -> `plan_tiles` -> `perceive_tiles` -> `stitch_tiles` -> `_finish_sheet`) | `recognize`, `recognize_sheet_bgr` |
| `backend/recognition/core/` (`config`, `context`, `frames`, `types`, `vector_graph`) | Shared Core (Stages 0–8) | Frozen `PipelineConfig` & `VerifierFlags`, `StageContext` telemetry/degradation tracking, `CoordFrames` / `TileFrame`, canonical `Element`/`Pin`/`IcInfo`/`CoilInfo`/`PolarityInfo`/`LabelInfo`/`SheetState`, `VectorGraph` | `PipelineConfig`, `StageContext`, `CoordFrames`, `Element`, `Pin`, `SheetState`, `RecognitionResult` |
| `backend/recognition/tiling/` (`planner`, `perceive`, `stitch`) | Stage 0 | 1-tile passthrough & IC-safe multi-tile planning, parallel worker perception, core raster pasting, cross-seam deduplication, `SheetAssemblyInputs` global state assembly | `TilePlan`, `plan_tiles`, `perceive_tiles`, `perceive_tile`, `stitch_tiles`, `SheetAssemblyInputs` |
| `backend/recognition/stages/s1_scan.py` | Stage 1 | Image decode, ROI crop, 90°/180°/270° OCR page orientation, symbol-scale norm, illumination norm, binarization, 2D halftone stipple stripping, despeckle, Hough deskew | `prepare_scan`, `decode_gif_bytes`, `detect_page_orientation_90`, `preprocess_vintage_image` |
| `backend/recognition/stages/s2_ocr.py` | Stage 2 | Per-tile OCR extraction, Pass-1/Pass-2 text masking orchestration, solid H/V/corner wire intersection healing, grayscale/BGR erasure painting | `TextLayer`, `extract_text_layer`, `heal_wire_intersections_across_mask` |
| `backend/recognition/stages/s3_components.py` & `stages/fusion.py` | Stage 3 | Tile YOLOv11n-Pose execution, `vision_to_elements`, `detection_to_pins`, `VERIFIER_PIPELINE`, post-fusion enrichment hook, shared batched component-anchored OCR rescues, pre-wire type reconciliation | `ComponentsLayer`, `extract_components_layer`, `fuse_vision_and_vector_geometry`, `run_verifiers`, `rescue_component_anchored_tokens`, `ocr_type_reconcile` |
| `backend/recognition/verifiers/` (`diode`, `polcap_plus`, `polarity_tta`, `transistor_arrow`, `transistor_pins`) | Stages 3, 6, 7 | Pixel diode/polcap silhouette check, `+` mark attachment, multi-view BJT TTA polarity voting, BJT emitter arrowhead profile, 8-way role-preserving transistor rotation helpers | `reconcile_diodes_and_polcaps_pixel`, `_attach_vision_cap_plus_marks`, `refine_bjt_polarity`, `annotate_transistor_pixels`, `rotation_preserving_roles` |
| `backend/recognition/ic/` (`frame_snap`, `nn_pins`, `hybrid_pins`, `pin_ocr`, `geometry`, `pin_binding`) | Stages 3, 6 | IC wall snapping & op-amp triangle fitting, class-24 `ic_pin` & badge exit probing, 4 ablation-proven hybrid lead/digit completions, pin-number OCR, 16u custom IC geometry, traced-net binding | `enrich_ic_elements_with_pins`, `measure_ic_frame_walls`, `build_grid_aligned_ic_geometry`, `bind_traced_nets_to_ic_pins` |
| `backend/recognition/coils/` (`tap_probe`, `grouping`, `layout`, `extra_taps`) | Stages 3, 5, 6 | Inductor tap geometry & pixel side probing, coupled winding clustering & core-bar classification (`iron`/`ferrite`/`tuning_slug`/`air`), rigid 16u grid alignment, isolated 5+-pin spine-tap helper | `compute_ind_tap_geometry`, `_refine_ind_tap_sides_pixel`, `detect_and_annotate_magnetic_groups`, `align_magnetic_groups_on_grid` |
| `backend/recognition/ports/` (`nn_ports`, `legacy_ports`, `port_labels`) | Stage 3 | NN-primary class-23 `ext_port` detection fused with ablation-proven hollow-ring/TP/circled-number rescues and outward port label matching | `ExternalPort`, `detect_external_edge_ports` |
| `backend/recognition/stages/s4_outlines.py` & `wires/neural_outlines.py` | Stage 4 | Post-YOLO 6-ch `wire_field.onnx` non-wire outline extraction, multi-tile seamless probability stitching, wire-preserving track/border/mask extraction | `BackgroundLayer`, `SheetOutlinesResult`, `extract_tile_outlines`, `stitch_sheet_outlines`, `extract_neural_outline_tracks_and_mask` |
| `backend/recognition/stages/s5_wires.py` & `wires/` (`schema`, `profiles`, `body_masks`, `analytical_cost`, `hv_graph`, `neural_cost`, `terminal_seeding`, `voronoi_kruskal`, `path_verifier`, `net_naming`, `repair`, `tracer`) | Stage 5 | Red-ink stripping, rail flag assembly, magnetic core isolation, hybrid neural+analytical `WireCostField`, 2-layer CSR graph, Passes 1/2/2b/3/3b Voronoi-Kruskal + 4-invariant path verifier, deterministic net naming | `trace_wires`, `build_cached_neural_cost_field`, `trace_pin_connectivity`, `WireCostField`, `GraphTraceResult`, `_verify_candidate_path` |
| `backend/recognition/stages/s6_layout.py` & `layout/` (`pin_binding`, `placement`, `grid_index`, `astar`, `planar`, `cleanup`, `labels`, `router`) | Stage 6 | 16u component placement, role-based pin binding, wire-track alignment, corridor-guided 2-layer Steiner A* + PathFinder rip-up, planarization, zero-dangling enforcement, `_ElbowStraightener`, net-safe label emission | `route_schematic_grid`, `place_components_on_grid`, `project_trace_to_schematic_grid`, `route_schematic_nets_astar`, `_ElbowStraightener` |
| `backend/recognition/stages/s7_values.py` | Stage 7 | Unified single-tile & multi-tile global OCR labeling, borderline vision-class tie-breaking, pin-preserving post-wire type/rotation sync, vintage value/model normalization, unmatched note emission | `label_sheet_components`, `label_circuit_from_layers`, `associate_sheet_ocr`, `update_component_type_preserving_pins`, `_reconcile_borderline_classes_with_ocr` |
| `backend/recognition/report/` (`meta`, `catalog`, `schematic`, `modules`, `previews`, `overlay_draw`, `vectorizer`) | Stage 8 | Pure read-only `SchematicModel`, module clustering, UI layer catalog, typed `RecognitionMetaInputs`/`TilingStatsInputs`/`TiledStageSummaryInputs`, base64 PNG overlays & compact vector SVG | `build_schematic_model`, `build_recognition_meta`, `build_tiling_stats`, `build_layers_catalog`, `render_layer_previews`, `build_sheet_previews` |
| `backend/` root (`models.py`, `vintage_library.py`, `netlist.py`, `erc_validator.py`, `ltspice_asc.py`, `simulator.py`, `fullres_previews.py`, `storage_payments.py`, `main.py`) | Stage 8 & Platform | Pydantic circuit models, LTspice symbol/SPICE library, Union-Find netlist & `.cir` generator, 10-check ERC + auto-fix, `.asc` exporter/importer, MNA `.op`/`.ac`/`.tran` simulator, 1:1 native-res preview server | `SchematicModel`, `extract_topology`, `generate_spice_netlist`, `run_erc`, `export_ltspice_asc`, `import_ltspice_asc`, `run_simulation` |
| `backend/api/` (`convert`, `service`, `routers/{storefront,workbench,training}`, `schemas`, `state`) & `backend/training_browser/` | Web API & Tooling | FastAPI endpoints wrapping `recognize`, ERC, simulation, `.asc`/`.cir`/`.svg` export, Stripe/$1 download storefront, interactive workbench, and training dataset browser | `convert_image`, `validate_schematic`, `simulate_circuit`, `export_asc`, `export_cir` |
