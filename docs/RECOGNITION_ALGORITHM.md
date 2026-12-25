# RetroSchem Core Schematic Recognition Algorithm

> **Technical Walkthrough, Visual Stage Guide & Parameter Reference**
>
> **Pipeline:** Unified Single-Tile & Multi-Tile Pure-ONNX Architecture (`Stages 0–8`)
> **Primary Package:** [`backend/recognition`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition) · **Entrypoints:** [`recognize`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L903), [`recognize_sheet_bgr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L850)
> **Active Model Set:** `YOLOv11n-Pose` (component & auxiliary pose) · `YOLOv11n-Text` (5-class text) · `electronics_ocr` (47-token CTC CRNN) · `wire_field` (6-ch MobileNetV3-Small FP16 FPN)
> **Runtime Guarantee:** 100% offline `onnxruntime` CPU inference — zero PyTorch, Ultralytics, RapidOCR, or cloud API dependencies at runtime.

---

## Table of Contents

- [Architectural Overview & Design Philosophy](#architectural-overview--design-philosophy)
  - [Why Vintage Schematics Are Hard](#why-vintage-schematics-are-hard)
  - [The Core Design Idea: Local Perception, Global Solving](#the-core-design-idea-local-perception-global-solving)
  - [Entrypoints & Strict-Mode Telemetry](#entrypoints--strict-mode-telemetry)
- [Coordinate Spaces & Core Data Structures](#coordinate-spaces--core-data-structures)
  - [The Five Coordinate Spaces](#the-five-coordinate-spaces)
  - [Core Typed Data Structures](#core-typed-data-structures)
- [Offline ONNX Models & Pose Schema](#offline-onnx-models--pose-schema)
  - [Active ONNX Model Fleet](#active-onnx-model-fleet)
  - [YOLOv11n-Pose Component & Auxiliary Schema](#yolov11n-pose-component--auxiliary-schema)
- [Stage-by-Stage Algorithmic Walkthrough](#stage-by-stage-algorithmic-walkthrough)
  - [Stage 0: Tiling Large Sheets](#stage-0-tiling-large-sheets)
  - [Stage 1: Cleaning the Scan](#stage-1-cleaning-the-scan)
  - [Stage 2: Reading & Removing Text](#stage-2-reading--removing-text)
  - [Stage 3A: Detecting Components, ICs & Coils](#stage-3a-detecting-components-ics--coils)
  - [Stage 3B: Detecting Switches & Rotary Wafers](#stage-3b-detecting-switches--rotary-wafers)
  - [Stage 4: Detecting Wires & Non-Wire Outlines](#stage-4-detecting-wires--non-wire-outlines)
  - [Stage 5: Tracing Electrical Nets](#stage-5-tracing-electrical-nets)
  - [Stage 6: Placing & Routing on the CAD Grid](#stage-6-placing--routing-on-the-cad-grid)
  - [Stage 7: Assigning Labels, Values & SPICE Models](#stage-7-assigning-labels-values--spice-models)
  - [Stage 8: Assembling the Schematic & Exports](#stage-8-assembling-the-schematic--exports)
- [Complete Parameter & Configuration Reference](#complete-parameter--configuration-reference)
  - [PipelineConfig, CVOptions & Environment Variables](#pipelineconfig-cvoptions--environment-variables)
  - [VerifierFlags](#verifierflags)
  - [Scale-Relative Parameters (`scale_params.json`)](#scale-relative-parameters-scale_paramsjson)
  - [OCR Recall & Text Removal (`ocr_recall_tuned.json`)](#ocr-recall--text-removal-ocr_recall_tunedjson)
  - [Switch & Rotary-Wafer Thresholds](#switch--rotary-wafer-thresholds)
  - [Wire-Field, Outline & Tracing Parameters](#wire-field-outline--tracing-parameters)
  - [Grid Placement & PathFinder A* Router (`_AStarConfig`)](#grid-placement--pathfinder-a-router-_astarconfig)
  - [Global Semantic OCR & Artifact-Guard Thresholds](#global-semantic-ocr--artifact-guard-thresholds)
- [Benchmarks, Promotion Gates & Regression Tests](#benchmarks-promotion-gates--regression-tests)
- [Appendix: System Diagrams & Code Reference](#appendix-system-diagrams--code-reference)
  - [Coarse End-to-End Pipeline Flowchart](#coarse-end-to-end-pipeline-flowchart)
  - [Package Dependency DAG & Runtime Boundaries](#package-dependency-dag--runtime-boundaries)
  - [Complete Module-to-Stage Reference Index](#complete-module-to-stage-reference-index)

---

## Architectural Overview & Design Philosophy

RetroSchem converts raster scans of vintage electronic service manuals — ranging from compact `600 × 450 px` handbook diagrams to `9527 × 6806 px` (`65 MP`) fold-out stereo receiver sheets (Pioneer, Yamaha, Toshiba, Sansui, Marantz, and IEC/ANSI diagrams) — into clean, electrically valid, simulation-ready CAD schematics ([`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83), LTspice `.asc`, SPICE `.cir`, SVG, and JSON topology).

### Why Vintage Schematics Are Hard

Turning a 1970s service-manual scan into an executable SPICE netlist is far harder than generic object detection or document OCR for six compounding reasons:

- **Zero-tolerance electrical connectivity:** In natural-image object detection, being off by a few pixels rarely matters. In a schematic, a single hallucinated solder junction at a bare 4-way wire crossing shorts two unrelated rails together (`+B` to ground, or left channel to right channel) and invalidates the entire simulation. Conversely, failing to bridge a `3 px` faded ink gap under a printed label opens a feedback loop and breaks bias voltages across the whole amplifier.
- **Visually ambiguous drafting marks:** Vintage drafting conventions reuse nearly identical shapes for completely different electrical meanings. A bare dotless `+` crossing looks almost indistinguishable from a small faded solder dot; a dashed PCB enclosure frame looks locally identical to a broken signal wire; two parallel capacitor plates (`||`) look like the text `"1P"` or `"11"` to a character recognizer; and halftone dot shading across stereo PCBs mimics both dotted frames and decimal points (`0.018`, `4.7`).
- **Huge multi-scale sheets:** On a `9527 × 6806 px` Pioneer SX-550 fold-out scan, shrinking the full image down to fit a `640 × 640` neural network compresses a resistor to `4 px` — completely unrecognizable. Yet cutting the sheet into independent tiles and converting each tile separately severs long power buses (`+30V`, `GND`, audio feedback paths) and slices 16–28 pin DIP ICs in half across tile borders.
- **Custom mechanical switches and rotary wafers:** Vintage audio receivers rely heavily on multi-deck slide switches (`S3`, `S4a,b`), 5-pin DIN sockets, and 12-position circular rotary selector wafers (`S1 1/1F`..`S1 1/6F`) that have nine or more unused spare lugs alongside inward-pointing wiper arrows. Hardcoding fixed schematic symbols for every mechanical switch mechanism is impossible, yet ignoring their contact rings lets wires short across mechanical slide bars or dangle unconnected.
- **Overlapping text and conductors:** Reference designators (`R118`, `C107`, `Q13`), subscripted indices (`R₁₂₀`), vertical rotated values (`560K`, `0.018`, `10/25`), DC bias voltages (`6.9V`, `2.15V`), and Japanese JEDEC/JIS part numbers (`2SC1312`, `2SA725`, `1S2473`, `HA1137`) frequently graze or cross circuit wires. Erasing text naively cuts conductors in half; leaving it in place lets straight letters like `I`, `L`, and `H` bridge adjacent parallel buses into false shorts.
- **Human-readable CAD layout requirements:** Even with a topologically exact netlist, dumping raw raster wire polylines produces a jagged, unusable drawing. Downstream EDA tools (LTspice `.asc` and the interactive workbench) require symbols snapped onto a uniform 16-unit orthogonal grid with non-overlapping bodies, clean right-angle channels, zero unintended shorts, and legible net flags.

### The Core Design Idea: Local Perception, Global Solving

RetroSchem solves all six problems by separating **local visual perception** from **global electrical solving**:

- **Local neural perception runs on symbol-scale tiles (Stages 0–4):** Four lightweight, task-specialized ONNX models (`yolov11n_pose_circuit.onnx`, `yolov11n_text_circuit.onnx`, `electronics_ocr.onnx`, and `wire_field.onnx`) run at native symbol resolution on adaptive overlapping tiles (or on a single tile for compact subcircuit images). Because every tile is sized so resistors and transistors appear near their training pixel size, neural accuracy stays consistent across both 150 DPI and 600 DPI scans.
- **Deterministic pixel verifiers check subtle polarities (Stage 3):** Narrow geometric routines examine raw ink directly to verify fine visual details that bounding-box detectors occasionally invert — such as which end of a diode holds the cathode bar, where a small electrolytic `+` mark sits, which leg of a transistor carries the emitter arrow, where an IC's dark rectangular walls lie, and which lugs of a rotary wafer actually have outward wires.
- **Global solving runs once across the complete sheet (Stages 5–7):** Crucially, wire tracing, CAD grid routing, and semantic OCR labeling **never stop at tile boundaries**. Once every tile finishes local perception, all detections and wire-field probability maps are stitched back onto one unified sheet canvas ([`stitch_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/stitch.py#L1289), [`stitch_sheet_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L761)). Stage 5 then traces complete electrical nets end-to-end across the entire sheet, Stage 6 routes the full schematic onto the 16-unit CAD grid, and Stage 7 assigns labels globally with zero fabricated auto-numbering.

### Entrypoints & Strict-Mode Telemetry

Every conversion enters through one of two public functions in [`backend/recognition/pipeline.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py):

- **Byte-stream entrypoint ([`recognize`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L903)):** Accepts raw uploaded image bytes (`.png`, `.jpg`, `.gif`, `.bmp`, `.webp`) and optional `CVOptions`, constructs an immutable [`PipelineConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L124) via [`PipelineConfig.from_options`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L199), and delegates to the core sheet orchestrator.
- **In-memory BGR orchestrator ([`recognize_sheet_bgr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L850)):** Runs Stages 0–8 on an OpenCV BGR array and returns `(SchematicModel, meta_dict)` containing both the final schematic and detailed diagnostics.
- **Structured telemetry & failure handling ([`StageContext`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L74)):** Tracks per-stage wall-clock timing, structured counters ([`StageContext.count`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L101)), warnings ([`StageContext.warn`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L121)), and fallback events ([`StageContext.degrade`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L134)). Parallel tile workers fork isolated child contexts ([`StageContext.for_tile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L174)) and merge them back cleanly ([`StageContext.merge_child`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L205)).
  - **Graceful production mode (`strict = False`):** If an optional subsystem fails (for instance, `wire_field.onnx` is unavailable), the pipeline records a structured [`DegradationEvent`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L24) in `meta["degradations"]` and falls back cleanly (e.g., to analytical wire cost).
  - **Strict verification mode (`RETROSCHEM_STRICT=1` or `strict = True`):** Used in CI and benchmarks so any fallback immediately raises [`StageDegradationError`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L51), preventing silent regressions.

---

## Coordinate Spaces & Core Data Structures

### The Five Coordinate Spaces

Mixing pixel coordinates across cropped, resized, tiled, downsampled, and CAD-grid stages is a classic source of subtle offset bugs. RetroSchem formalizes **five explicit coordinate spaces** managed by [`CoordFrames`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L150) and [`TileFrame`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L29):

| Coordinate Space | Unit & Origin | Dimensions | Used By | Exact Transform |
| :--- | :--- | :--- | :--- | :--- |
| **`orig_px`** | Raw scan pixels `(0, 0)` top-left | `(H_orig, W_orig)` | Stage 0 crop, frontend ghost scan underlay (`image_transform`) | Crop window `(crop_x0, crop_y0, crop_w, crop_h)` slices `orig_px` → `native_px` |
| **`work_px`** | Working sheet pixels after resize/deskew | `(H_work, W_work)` | Stages 1, 2, 3, 4, 5, 7 (sheet-wide OCR, components, outlines, wires, labels) | $x_{\text{work}} = r_{\text{sc}} \cdot x_{\text{native}},\quad y_{\text{work}} = r_{\text{sc}} \cdot y_{\text{native}}$ via [`CoordFrames.native_to_work`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L276) |
| **`tile_px`** | Local per-tile pixels `(0, 0)` top-left | `(H_tile, W_tile)` | Per-tile Stages 1–4 inside [`perceive_tile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/perceive.py#L481) | $x_{\text{native}} = x_{\text{origin}} + \frac{x_{\text{tile}}}{r_{\text{tile}}}$ via [`TileFrame.tile_to_native`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L123) |
| **`wire_lattice`** | Integer cells `(r, c)` with stride $S \in \{2, 3, 4, \dots\}$ | `(\lceil H_{\text{work}}/S \rceil, \lceil W_{\text{work}}/S \rceil)` | Stage 4 6-ch wire field, Stage 5 [`WireCostField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L96), 2-layer `(H, V)` CSR graph | $c = \lfloor x_{\text{work}} / S \rfloor$, $x_{\text{work}} = c \cdot S + \frac{S-1}{2}$ via [`px_to_lat`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L314) / [`lat_to_px`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L324) |
| **`schematic_grid`** | Discrete LTspice CAD units (multiples of `16`) | Unbounded multiples of `16`, origin `(48, 48)` | Stage 6 placement & A* routing, Stage 8 [`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83), `.asc`, frontend canvas | $x_{\text{grid}} = \text{round}_{16}\!\left(g_0 + \frac{x_{\text{work}}}{r_{\text{sc}}} \cdot s_{\text{grid}}\right)$ via [`auto_grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L153) and [`CoordFrames.native_to_grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L231) |

The forward transform from `orig_px` to `schematic_grid` is stored in `SchematicModel.metadata["image_transform"]`, allowing the interactive frontend canvas ([`frontend/js/canvas.js`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js)) to overlay CAD components and wires directly over the translucent ghost scan.

### Core Typed Data Structures

Every stage boundary exchanges strongly typed dataclasses defined in [`backend/recognition/core/types.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py) rather than ad-hoc dictionaries:

- **Detected component ([`Element`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L520)):** The universal component object carried from Stage 3 through Stage 8. Stores `id`, `comp_type`, `bbox` `(x, y, w, h)` in `work_px`, center `(cx, cy)`, discrete CAD `rotation`, `confidence`, and `pins: List[Pin]`, plus four lazily initialized domain sidecars:
  - **IC metadata ([`IcInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L333)):** Stores `pin_count`, snapped `frame_bbox`, `opamp_apex_dir`, decoded `pin_names`, attached `pin_voltages`, and package `body_outline`.
  - **Magnetic coil metadata ([`CoilInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L368)):** Stores `magnetic_group_id`, core material (`iron`, `ferrite`, `air`), winding role/order, and verified `tap_sides` / `extra_taps`.
  - **Polarity verification metadata ([`PolarityInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L409)):** Records pixel-verified `diode_cathode_dir`, `cap_plus_side`, [`bjt_arrow_verdict`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_arrow.py#L227), and 4-orientation TTA voting results.
  - **Semantic label metadata ([`LabelInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L462)):** Holds final `refdes`, SI-normalized `value`, vintage SPICE `model`, `wattage`, `voltage_rating`, `tolerance`, and OCR provenance.
- **Pins & topology primitives ([`Pin`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L173), [`Junction`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L241)):** Represent individual component terminals (`x`, `y`, `name`, `side`, `pin_number`, `role`, `net_name`, `exit_x`/`exit_y`) and solder-dot or crossing locations.
- **Geometric & OCR tokens ([`VectorGraph`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L139), [`AnnotatedTextToken`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L235)):** Hold extracted orthogonal segments ([`VecSegment`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L16)) and classified OCR tokens (`text`, `raw_text`, `role`, `comp_hint`, `parsed_value`, `score`, `bbox`, `assigned_element_id`).
- **Wire tracing fields & results ([`WireCostField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L96), [`GraphTraceResult`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L76)):** Store Stage 5's dense directional traversal cost maps (`cost_h`, `cost_v`, `cost_d`, `p_junc`, `p_cross`, `ink_support`, `no_switch_lat`, `seam_h_cost`, `seam_v_cost`) and the solved electrical nets.
- **Final API output ([`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83)):** Pydantic model packaging `components` ([`ComponentModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L12)), `wires` ([`WireModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L35)), `junctions` ([`JunctionModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L48)), `net_labels` ([`NetLabelModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L58)), `text_notes` ([`TextNoteModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L70)), and `metadata`.

---

## Offline ONNX Models & Pose Schema

### Active ONNX Model Fleet

All four neural models are versioned in [`backend/vision_model/weights/registry.json`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/weights/registry.json) with SHA-256 checksums, automated promotion gates, and rollback snapshots. Their combined footprint on disk is under **24 MB**, and all run strictly on CPU via `onnxruntime`:

| Model | Size | Architecture | Input → Output | Loader |
| :--- | ---: | :--- | :--- | :--- |
| **`yolo_pose`** | `10.9 MB` | Dual-branch YOLOv11n-Pose (4 kpts/det) | `[B,3,640,640]` → `[B,C+16,8400]` | [`VisionDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L309) |
| **`yolo_text`** | `5.2 MB` | YOLOv11n 5-class text detector | `[B,3,640,640]` → `[B,9,8400]` | [`YoloTextDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py#L673) |
| **`electronics_ocr`** | `3.3 MB` | 5-Conv + 2×BiLSTM-96 CTC CRNN (47 chars) | `[B,1,32,W]` → `[B,T,48]` | [`SchematicOCREngine`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py#L928) |
| **`wire_field`** | `3.7 MB` | MobileNetV3-Small FP16 FPN (stride 4) | `[B,3,640,640]` → `[B,6,160,160]` | [`WireFieldPredictor`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/wire_field_infer.py#L408) |

All image inputs are FP32 RGB except `electronics_ocr` (FP32 grayscale crops, `W ∈ [32, 320]`, executed via [`recognize_electronics_crops`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/electronics_ocr.py#L439)). The pose output channel count `C + 16` (`4 bbox + C classes + 4×3 keypoints`) scales dynamically from [`NUM_CLASSES`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/schema.py#L50), allowing new symbol families (such as vacuum tubes) to be added cleanly without changing downstream architecture. The 6 `wire_field` output channels predict `[wire_H, wire_V, wire_diag, junction, crossing, non_wire_outline]`.

> **Why `YOLOv11n-Pose` uses a dual-branch zero-drift graph:** Fine-tuning every symbol class together risks drifting already-converged component heads whenever a new class family (like `switch_pin` or future vacuum-tube classes) is introduced. Instead, specialized detection branches can be merged cleanly alongside the base model inside one ONNX graph — adding new symbol classes with zero regression on existing classes.

### YOLOv11n-Pose Component & Auxiliary Schema

Defined in [`CLASS_NAMES`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/schema.py#L20), [`CLASS_PIN_COUNT`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/schema.py#L115), and [`CLASS_PIN_NAMES`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/schema.py#L79). The schema is designed to grow as additional vintage schematic families (such as triodes, pentodes, and dual-tube envelopes) are introduced. Each detection outputs up to 4 keypoints `(x, y, visibility)` (`0 = unused`, `1 = occluded`, `2 = visible`):

| ID | Class Name | Category | Pin Count | Keypoint Slots `(kp0..kp3)` | Role in Pipeline |
|---:|:---|:---|---:|:---|:---|
| `0` | `res` | Component | `2` | `('p0', 'p1')` | Fixed resistor (ANSI zigzag or IEC box) |
| `1` | `cap` | Component | `2` | `('p0', 'p1')` | Non-polarized capacitor (ceramic, film, mica) |
| `2` | `polcap` | Component | `2` | `('pos', 'neg')` | Polarized electrolytic / tantalum capacitor |
| `3` | `ind` | Component | `4` | `('p0', 'p1', 'tap1', 'tap2')` | Inductor / IF coil / transformer winding with up to 2 taps |
| `4` | `transformer` | Component | `4` | `('pri1', 'pri2', 'sec1', 'sec2')` | Monolithic multi-winding transformer symbol |
| `5` | `antenna` | Component | `1` | `('p0',)` | RF antenna terminal |
| `6` | `diode` | Component | `2` | `('anode', 'cathode')` | Standard / rectifier / signal diode |
| `7` | `zener` | Component | `2` | `('anode', 'cathode')` | Zener / voltage-reference diode |
| `8` | `npn` | Component | `3` | `('B', 'C', 'E')` | NPN bipolar junction transistor |
| `9` | `pnp` | Component | `3` | `('B', 'C', 'E')` | PNP bipolar junction transistor |
| `10` | `njf` | Component | `3` | `('G', 'D', 'S')` | N-channel JFET |
| `11` | `pjf` | Component | `3` | `('G', 'D', 'S')` | P-channel JFET |
| `12` | `nmos` | Component | `3` | `('G', 'D', 'S')` | N-channel MOSFET |
| `13` | `pmos` | Component | `3` | `('G', 'D', 'S')` | P-channel MOSFET |
| `14` | `opamp` | Component | `3` | `('in_pos', 'in_neg', 'out')` | Triangular op-amp (plus power pins via Stage 3A hybrid extractor) |
| `15` | `ic` | Component | `4` | `('p0', 'p1', 'p2', 'p3')` | Rectangular IC / DIP package (perimeter pins extracted in Stage 3A) |
| `16` | `voltage` | Component | `2` | `('pos', 'neg')` | Voltage source / battery symbol |
| `17` | `gnd` | Component | `1` | `('gnd',)` | Chassis / earth / signal ground symbol |
| `18` | `junction` | Auxiliary | `1` | `('center',)` | Solid solder dot (3-way or 4-way electrical tie point) |
| `19` | `crossing` | Auxiliary | `1` | `('center',)` | Insulated dotless 4-way `+` crossing (no electrical connection) |
| `20` | `varres` | Component | `3` | `('p0', 'p1', 'W')` | Potentiometer / trimmer resistor (`W` = wiper) |
| `21` | `varcap` | Component | `2` | `('p0', 'p1')` | Variable / trimmer tuning capacitor |
| `22` | `cap_plus` | Auxiliary | `1` | `('center',)` | Small printed `+` polarity mark next to an electrolytic capacitor |
| `23` | `ext_port` | Component | `1` | `('pin',)` | Board-edge / chassis / test-point external terminal post |
| `24` | `ic_pin` | Auxiliary | `2` | `('pin', 'exit')` | Individual IC package wall contact (`pin`) + outward wire direction (`exit`) |
| `25` | `crystal` | Component | `3` | `('p0', 'p1', 'gnd')` | Quartz crystal or 3-pin ceramic IF filter (`CF01`, `X1`, `10.7M`, `455K`) |
| `26` | `switch_pin` | Auxiliary | `2` | `('pin', 'exit')` | Individual switch/socket contact circle (`pin`) + outward exit wire vector (`exit`) |

---

## Stage-by-Stage Algorithmic Walkthrough

Each stage below pairs a **real visual figure generated directly from live pipeline execution** with an explanation of why the problem is tricky, how each sub-step solves it, and direct GitHub links to the underlying functions and modules.

---

### Stage 0: Tiling Large Sheets

![Stage 0 — Tiling Large Sheets](images/recognition/stage0_adaptive_tiling.png)

**What this figure shows** (`pioneer_sx550.png`, `9527 × 6806 px` full service-manual scan; `79` active tiles = `74` base grid + `5` IC-safe):

- **Teal grid (`Base Keep-Core`, 74 tiles):** The non-overlapping Keep-Core ownership cells of the `9 × 13` adaptive sliding grid (`tile = 1024 px`, `28%` overlap). Each tile runs neural inference on its larger overlapping window, then retains only detections and wire-field pixels whose centers fall inside its Keep-Core.
- **Gold box (`Sample Tile: Window (dashed) vs Keep-Core (solid)`):** Highlights one representative base tile (`row 3, col 9` on the right). The **outer dashed gold** box is the full `1024 × 1024 px` overlapping inference window fed into ONNX; the **inner solid gold** box is its Keep-Core ownership rectangle. Any symbol clipped near the outer dashed rim of this tile sits safely centered inside an adjacent tile's Keep-Core.
- **Blue boxes (`IC-Safe Tile`, 5 tiles):** Five extra dedicated sub-tiles automatically centered on large multi-pin ICs and op-amps (`HA1137`, `HA1156W-P`, `HA1138`, and the two bottom-left `TA7136P` op-amps) that straddle regular base-grid edges. Each shows a **thick solid blue** inner Keep-Core tightly framing the IC inside a **thin dashed blue** padded perception window.
- **Rose-red shaded dashed boxes (`Non-Circuit Block`, 6 NCBs):** Non-schematic regions — the `2. SX-550 HG MODEL / 2.1 SCHEMATIC DIAGRAM` title block at top-left, switch/resistor specification tables at top-center, right-edge note block, and bottom legend tables — pruned before global wire tracing.
- **Light-slate shaded border cells (`Skipped Margin`, 43 tiles):** Blank outer-margin cells skipped by ink-density gating prior to ONNX inference (`~35%` tile savings).

#### Why Adaptive Tiling Is Needed

A full service-manual fold-out can span `8,000–12,000 px` while individual resistors span only `60–90 px`. Running a `640 × 640` detector on the entire sheet shrinks a resistor to `4 px` (making it invisible), whereas hardcoding a single pixel tile size fails whenever a user uploads a 150 DPI scan (`sym_px ≈ 35 px`) versus a 600 DPI scan (`sym_px ≈ 140 px`). Fold-outs also print title blocks, parts tables, and mechanical diagrams right next to the schematic, which would generate false symbols if left unfiltered.

#### Measuring Symbol Scale and Choosing Tile Size

Handled by [`plan_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/planner.py#L392):

- **Optional user subcircuit crop:** If normalized crop bounds (`crop_x`, `crop_y`, `crop_w`, `crop_h`) are supplied in [`PipelineConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L124), Stage 0 slices the input region first so all downstream geometry stays localized to the user's crop.
- **Unified single-tile path for compact images:** When `max(H, W) < large_sheet_min_px` (`2200 px`) or `unified_tiling = False`, Stage 0 returns a degenerate 1-tile [`TilePlan`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/planner.py#L24) covering the full image. Both single-tile crops and giant 65-megapixel sheets flow through the exact same Stages 1–8 code path.
- **Probing the sheet's true symbol scale:** For medium sheets (`2200–3500 px`), [`build_medium_tile_plan`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_planner.py#L575) selects a fast balanced grid. For full service manuals (`≥ 3500 px`), [`estimate_symbol_scale_and_plan_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_planner.py#L517) runs [`VisionDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L309) on a sparse sample of interior windows to measure the sheet's median 2-pin symbol span (`est_symbol_px`).
- **Calibrating tile width to training scale:** Target tile width scales proportionally with `est_symbol_px` so every `640 × 640` ONNX pass always sees symbols near their training reference size (`ref_sym_px = 80 px`), clamped to `[tile_min_px, tile_max_px]` (`[1024, 1344] px`) with `tile_overlap = 0.28` (`28%`).

#### Building Overlapping Keep-Cores and IC-Safe Windows

Handled by [`compute_tile_windows`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L430):

- **Separating perception windows from Keep-Core ownership:** Every [`TileWindow`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L302) defines both its full inference window (`rect`) and an inner **Keep-Core** (`core_rect`) positioned halfway across each overlap band. During inference, neural models see the full padded window (giving full visual context), but during stitching only detections centered inside the Keep-Core are kept — with [`is_unclipped_in_tile`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L532) and [`tile_centeredness`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L508) resolving symbols sitting directly on a seam.
- **Skipping blank margin tiles:** Before launching any neural inference, each tile's ink density is measured; empty page margins and outer borders are marked `skip = True`, cutting total inference work by roughly a third on typical service manuals.
- **Synthesizing IC-safe spanning windows:** Large 16–40 pin DIP ICs and wide transformers can easily straddle a regular tile boundary, leaving half the package missing in both neighboring tiles. Whenever coarse probing detects a large `ic` or `transformer` clipped by a grid edge, [`merge_collinear_ic_detections`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L688) merges the fragments and adds a dedicated **IC-safe tile** centered directly on the package so the entire IC and all of its perimeter pins are perceived whole in a single forward pass.
- **Parallel tile perception:** Active tiles execute Stages 1–4 independently across a bounded worker thread pool inside [`perceive_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/perceive.py#L520) and [`perceive_tile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/perceive.py#L481) (`tiled_workers`, auto-sized when `0`).

#### Stitching Tiles Globally and Dropping Non-Circuit Blocks

Handled by [`stitch_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/stitch.py#L1289):

- **Projecting back onto the unified sheet canvas:** Every tile's component detections, OCR tokens, ports, and `wire_field` rasters project back into sheet-wide `work_px` through [`TileFrame.tile_to_native`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L123) and [`CoordFrames.native_to_work`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L276).
- **Weighted cross-seam detection fusion:** Same-class detections overlapping across tile seams cluster via a spatial hash grid ([`_stitch_component_candidates`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L551)) and fuse by centeredness- and confidence-weighted averaging ([`_fuse_detection_cluster`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L307)), aligning keypoints consistently to the highest-confidence anchor ([`_align_keypoints_to_anchor`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L285)).
- **Resolving cross-class conflicts and rescuing seam pins:** [`suppress_crystal_cross_class_conflicts`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L158) prevents 3-pin ceramic filters (`crystal`) from being double-detected as overlapping `cap`/`res` pairs; auxiliary point detections (`junction`, `crossing`, `cap_plus`, `ic_pin`, `switch_pin`) deduplicate via [`_cluster_tile_point_candidates`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L620); and switch pins straddling a tile seam are explicitly rescued so no lug is dropped at a boundary.
- **Pruning non-circuit illustrations (NCBs):** [`detect_non_circuit_blocks`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L1091) identifies rectangular title blocks, specification tables, and mechanical dial-cord drawings by checking for large ink blocks lacking genuine electrical component density (while counting `switch_pin` and `ext_port` clusters so real switch banks are never mistaken for non-circuit drawings), stripping their spurious detections before Stage 5.

---

### Stage 1: Cleaning the Scan

![Stage 1 — Cleaning the Scan](images/recognition/stage1_scan_conditioning.png)

**What this figure shows** (`pioneer_sx550_tr_006.png`, zoomed on a Pioneer PCB shading band, left to right):

- **Raw Scanned Input:** Original scan exhibiting uneven paper reflectance alongside a dense horizontal halftone dot shading band printed directly across `VR1b` and `VR2b` to visually highlight a PCB assembly.
- **Brightness Normalized:** A large elliptical morphological close (`bg_k = 55`) followed by pixel-wise division flattens scanner shadows and book-gutter darkening into uniform white paper while keeping thin `2–3 px` ink strokes sharp.
- **Halftone Dots Stripped:** Every **magenta** pixel (`705` pixels in this crop) was identified by 2D isotropic `cKDTree` stipple-cloud analysis and stripped, while every wire, zigzag, and **decimal dot** (`0.022`, `4.7/25`) remained completely intact (dark ink).
- **Deskewed Binary Mask:** Hough-deskewed (`+0.00°`), crisp binary ink mask (`binary_inv`, teal ink on white paper) with measured wire stroke thickness `stroke_w = 3.40 px`.

#### Why Naive Cleaning Breaks Schematics

Two common document-scanning shortcuts corrupt schematic recognition:

- **Global thresholding (Otsu)** breaks thin conductors in brighter regions whenever paper yellowing or scanner vignette varies across a folded manual page.
- **Simple small-blob despeckling** (`area < 15 px`) removes halftone shading dots — **but simultaneously deletes decimal points** inside values like `0.018`, `4.7`, and `2.2K`, silently turning an `18 nF` capacitor (`0.018 µF`) into `18 pF` (`0018`) or a `4.7 µF` electrolytic into `47 µF`.

#### Decoding, Orienting and Separating Chromatic Ink

Orchestrated by [`prepare_scan`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L756) and [`preprocess_vintage_image`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L580):

- **Multi-format safe decoding:** [`decode_gif_bytes`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L65) decodes PNG, JPEG, GIF, BMP, and WebP images cleanly, flattening paletted tables and alpha channels onto solid white paper so transparent edges never turn black.
- **Automatic 90° page rotation:** If a user scanned a landscape fold-out sideways, [`detect_page_orientation_90`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L394) evaluates text and symbol aspect statistics and rotates the scan upright via [`rotate_image_ccw`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L139).
- **Separating colored annotations from black circuit ink:** Many service manuals overprint DC bias voltages (`6.9V`, `2.15V`) or signal arrows in red/blue ink, or users upload pages marked with yellow/pink highlighters. [`extract_clean_black_ink`](https://github.com/vofitserov/retroschem/blob/main/backend/common/color.py#L135), [`chromatic_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/common/color.py#L96), and [`dark_ink_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/common/color.py#L119) isolate chromatic annotations while explicitly preserving dark black circuit lines (`R, G, B < 115`) running underneath translucent highlighter bands.
- **Working-resolution conditioning:** Very small low-DPI inputs are gently upscaled so thin wire strokes span at least `2–3 px`; optional symbol-scale normalization ([`compute_symbol_normalization`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L547), [`probe_symbol_span_from_image`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L510)) can align extreme DPI outliers toward `symbol_norm_target_px = 52.5 px`.

#### Flattening Paper Brightness and Stripping Halftone Stipple Clouds

- **Estimating local paper illumination:** A large elliptical morphological closing (`bg_k = 55`, scaled up on very large sheets) erases thin dark lines and leaves only the slowly varying paper reflectance field $B(x, y)$. Dividing $I_{\text{norm}} = \text{clip}(255 \cdot I / \max(B, 1))$ flattens shadows, yellowed paper, and fold creases completely before adaptive binarization (`threshold_offset = 12`).
- **Removing 2D halftone dot clouds without erasing decimal points:** Pioneer, Yamaha, and Toshiba manuals shade PCB boundaries with regular 2D halftone dot screens. [`remove_halftone_stipple_bands`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L452) invokes [`find_2d_stipple_dot_ids`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/repair.py#L67), which collects all small compact dots (`area ≤ 36 px`) and indexes their centroids in a `scipy.spatial.cKDTree`. A dot is stripped **only** if its neighbors span *both* spatial axes (forming a 2D isotropic stipple lattice). An isolated decimal point flanked by tall digits — or a 1D collinear row of dashes along a PCB border — fails the 2D isotropy test and is preserved untouched.

#### Deskewing and Measuring Wire Stroke Width

- **Axis alignment via probabilistic Hough lines:** When `auto_deskew = True`, long horizontal and vertical wire candidates are detected with `HoughLinesP`. Their median angular tilt within `±3.5°` rotates both the binary mask and the aligned color copy ([`align_bgr_work`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L735)) so wires lie strictly parallel to the pixel axes.
- **Measuring wire thickness for scale-aware thresholds:** [`stroke_width`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L177) and [`estimate_wire_stroke_width`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/repair.py#L57) sample the distance-transform ridge along wire strokes to compute the scan's median stroke width $w_{\text{stroke}}$, seeding [`ScaleContext`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale.py#L287) so downstream morphological kernels, crossing halos, and terminal probe step-outs adapt cleanly to scan line weight.

---

### Stage 2: Reading & Removing Text

![Stage 2 — Reading & Removing Text](images/recognition/stage2_ocr_text_removal.png)

**What this figure shows** (`pioneer_tr_h08_mic_preamp.png`, `37` classified tokens, `5` wire intersections healed, left to right):

- **Detected & Classified Text:** Bounding boxes colored by semantic role — **blue** for `RefDes` (`C108`, `R118`, `C107`, `R120`, `R121`, `C110`, `R123`, `R11`), **gold** for `Value` (`39P`, `1K`, `0.018`, `62K`, `10/25`, `51K`, `100P`, `1V`, `12V`, `560K`), and **violet** for `Part Number` — detected directly on the untouched grayscale scan.
- **Wire-Safe Text Removal:** **Magenta** pixels show character strokes surgically erased inside safe text boxes; **green** pixels mark touching conductors protected by narrow-neck cutting or bridged cleanly by [`heal_wire_intersections_across_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py#L506).
- **Clean Text-Free Scan (`no_text_gray`):** Text clutter disappears while every horizontal/vertical wire, solder dot, capacitor plate (`C107`, `C108`), and transistor circle (`Q13`) stays completely unbroken for Stages 3 and 5.

#### Why OCR Runs Before Wire Tracing — and Why Erasure Must Be Surgical

Running OCR on the **untouched grayscale scan** preserves full character detail (`0.018`, `2SC1312`, `C107`, `10/25`, `560K`). Simultaneously, erasing verified text *before* wire tracing eliminates one of the worst sources of false shorts: vertical text strings sitting between parallel signal buses and bridging them together. Yet painting plain white rectangles over text boxes would cut any wire grazing a label by `2–5 px`, wipe out electrolytic `+` polarity marks (`cap_plus`), and chip away at rectangular IEC resistor and IC walls.

#### Detecting Text Boxes Across Five Orientation Classes

Orchestrated by [`extract_text_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py#L576) and [`extract_ocr_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/extract.py#L1203):

- **Five-class neural text detector ([`backend/ocr/schematic_ocr_engine.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py)):** Runs `yolov11n_text_circuit.onnx` across overlapping `640 × 640` crops (`yolo_text_conf_thresh = 0.26`, `yolo_text_iou_thresh = 0.45`), explicitly separating horizontal text (`text_h`), 90°-rotated vertical text (`text_v`), horizontal subscripted RefDes (`sub_h`), vertical subscripted RefDes (`sub_v`), and descriptive prose notes (`prose`).
- **Dual-scale coverage for titles and tiny pin numbers:** A coarse pass captures oversized module banners (`MICROPHONE AMP`), while fine tiles capture compact `10 px` IC pin digits and capacitor voltage ratings.

#### Reading Characters with the Electronics CRNN

- **Domain-trained CTC character recognition ([`recognize_electronics_crops`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/electronics_ocr.py#L439)):** Resizes each cropped text box to height `32 px` (`W ∈ [32, 320]`) and decodes it with `electronics_ocr.onnx` over a focused 47-character electronics alphabet (`0-9`, `A-Z`, `.`, `/`, `-`, `+`, `±`, `µ`, `Ω`, `(`, `)`, `,`, `%`). Restricting the vocabulary prevents generic document OCR hallucinations while boosting recognition of `µ`, `Ω`, and `±`.
- **Dual-orientation decoding for vertical text ([`recognize_general_dual_orientation`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/electronics_ocr.py#L485), [`recognize_vertical_crops_dual_orientation`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/vertical_ocr.py#L122)):** Vertical schematic labels can read either bottom-to-top (`-90°`) or top-to-bottom (`+90°`). Both rotations are decoded in parallel and ranked by CTC confidence plus [`electronics_domain_bonus`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/classify.py#L1249), so genuine values like `560K` or `100P` decisively outscore upside-down gibberish.
- **Re-aligning vintage subscripted RefDes ([`rescue_subscript_refdes_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/subscript_refdes.py#L627)):** Japanese service manuals print `R₁₁₈` with a tall `R` and small lowered `118` that standard horizontal recognizers misread or drop. [`segment_prefix_and_subscript`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/subscript_refdes.py#L246) splits the prefix letter from the dropped digit cluster and re-aligns both onto a single baseline ([`prepare_plain_refdes_view`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/subscript_refdes.py#L327)) prior to CRNN decoding.
- **Upscaled second pass for tiny text (`ocr_norm_enabled = True`):** Whenever the median short-side height of confident tokens falls below `30.4 px` (`0.8 × 38 px`) on a dense overview scan, [`extract_ocr_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/extract.py#L1203) automatically runs a second token-only upscaled OCR pass targeting `38 px` height while leaving the text-removal mask in native `work_px`.
- **Residual connected-component glyph rescue ([`_extract_cc_residual_raw_items`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/cc_residual.py#L600)):** After temporarily stripping long wires (`cc_min_wire_len = 38`) and masking already-detected text boxes, any remaining glyph-sized connected components (`7 ≤ h ≤ 44 px`, `12 ≤ area ≤ 750 px²`) are clustered into up to `120` high-precision proposals (`cc_min_score = 0.91`, `cc_min_score_single = 0.96`) to recover faint characters missed by YOLO-Text.

#### Erasing Text Without Cutting Wires or Symbols

Orchestrated by [`remove_text_from_schematic`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L1009):

- **Filtering out unsafe or symbol-like boxes ([`should_erase_box`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L330)):** Before erasing anything, the gate skips symbol gibberish ([`is_symbol_gibberish`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L138)), tiny-overview risky boxes (`char_h < 11 px`), and isolated `+` crosses ([`is_plus_cross_cc`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover_masks.py#L43)) so electrolytic polarity signs are never wiped out.
- **Protecting component frames and passing wires:** Builds a wall-protection mask covering rectangular IEC resistor bodies and IC outlines (`text_rm_min_box_area = 80`) as well as long H/V conductors passing through text boxes.
- **Separating touching glyphs from wires (narrow-neck cutting):** When a printed character grazes a wire by a few pixels, connected-component labeling merges the glyph and wire into one blob. Enabling `text_remover_enable_narrow_neck_cut` runs a targeted morphological opening at `neck_w = max(7, 3.0 × stroke_w)` that severs the thin contact bridge, deleting only the letter while keeping the conductor intact.
- **Healing wire crossings under text ([`heal_wire_intersections_across_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py#L506)):** Whenever a printed character legitimately sat right on top of a thin wire, collinear wire ink entering and exiting opposite sides of the erased region is smoothly bridged back in `no_text_bin`.
- **Second-layer cleanup ([`verify_and_clean_residual_text_pass2`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L1179)):** A lightweight pass (`text_remover_pass2_conf_thresh = 0.28`) re-checks `no_text_gray` to remove any secondary characters revealed after erasing overlapping prose or colored callouts.

---

### Stage 3A: Detecting Components, ICs & Coils

![Stage 3 (Part A) — Detecting Components, ICs & Coils](images/recognition/stage3a_components_ic_coils.png)

**What this figure shows** (`pioneer_tr_h01_ha1137_left.png`, Pioneer FM IF amplifier around `HA1137`: `23` components, `1` ground, `30` dot junctions, `21` crossings, `3` ports):

- **Full-Tile Detections & Pin Keypoints (left):** Color-coded pose detections — **blue** for the 16-pin `HA1137` DIP IC and its perimeter pins, **gold** for resistors, **teal** for non-polar capacitors, **orange** for electrolytic `polcap`s (`+`) and ports, **violet** for inductors/coils, **green** for pin keypoints, ground, and solder dots, and **rose** for insulated crossings and BJTs.
- **Zoomed Detail: `HA1137` IC, `PolCap` (`+`) & Coil (right):** Close-up illustrating the solid **blue** snapped IC frame computed by [`snap_ic_bbox_to_frame`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/frame_snap.py#L302), the 16 blue perimeter `ic_pin` dots paired with decoded pin numbers `1..16`, verified `+` marks bound to orange `polcap`s, green keypoint/junction dots, and the violet `ind` winding ready for tap probing and magnetic coupling.

#### Detecting Symbol Classes and Pin Keypoints

Orchestrated by [`extract_components_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L343) and [`fuse_vision_and_vector_geometry`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L774):

- **Neural pose inference and class-aware NMS ([`VisionDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L309)):** Runs `yolov11n_pose_circuit.onnx` on the conditioned working scan (optionally scale-normalized via [`detect_scale_normalized`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/scale_norm.py#L182)). Post-processing ([`VisionDetector._postprocess_raw`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L998)) separates standard component boxes from auxiliary topology classes — solder dots (`junction`), bare crossings (`crossing`), electrolytic `+` marks (`cap_plus`), IC perimeter pins ([`VisionDetector._postprocess_ic_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L948)), and switch contact circles ([`VisionDetector._postprocess_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L973)).
- **Converting keypoints to typed components and CAD rotations:** [`vision_to_elements`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L499) converts raw boxes and keypoints into typed [`Element`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L520) records, attaching canonical pin positions ([`detection_to_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L118)) and deriving discrete CAD rotations (`R0`, `R90`, `R180`, `R270`) directly from keypoint geometry ([`infer_rotation_from_keypoints`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L237)).

#### Verifying Fine Polarities with Pixel-Level Checks

![Stage 3A — Pixel Polarity Verifiers](images/recognition/stage3a_pixel_verifiers.png)

**What this figure shows** (real Pioneer SX-550 crops):

- **Diode Cathode-Bar Verifier (left):** Opposing diodes `D3` and `D4` (`1S2473`) analyzed along their longitudinal ink profile so each solid cathode bar (`K`, rose) and anode (`A`, blue) is locked accurately even when two adjacent diodes point in opposite directions.
- **Electrolytic `+` Polarity Matcher (center):** Pairs the detected `cap_plus` (`+`, green ring) beside `C53` directly to the capacitor body (orange), guaranteeing the `pos (+)` pin faces the printed `+` mark.
- **Transistor Arrow & Role Verifier (right):** Samples ink inside `Q13`'s (`2SC1312`) circular body ring (blue) to identify the outward emitter arrow (`E`, rose), combining pixel voting with 4-way TTA and part-number rules to confirm `NPN` and lock exact `(B, C, E)` pin roles.

A single `640 × 640` neural forward pass occasionally flips small directional cues like a diode cathode bar or a BJT emitter arrow. Six focused pixel verifiers in [`VERIFIER_PIPELINE`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L688) (run by [`run_verifiers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L697) and individually toggleable via [`VerifierFlags`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L103)) resolve these ambiguities directly from high-resolution ink:

- **Diode and Zener cathode-bar verification ([`reconcile_diodes_and_polcaps_pixel`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/diode.py#L598), [`classify_diode_or_polcap`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/diode.py#L526)):** Samples ink distribution along the symbol axis to locate the solid cathode bar and bent Zener wings, correcting 180° anode/cathode inversions and distinguishing narrow diodes from electrolytic capacitor plates.
- **Electrolytic `+` polarity matching ([`attach_vision_cap_plus_marks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polcap_plus.py#L350), [`order_and_set_polcap_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polcap_plus.py#L88)):** Pairs every detected class-22 `cap_plus` (`+`) sign with its adjacent capacitor (upgrading `cap` → `polcap` when warranted) and locks the `pos` pin strictly toward the `+` side.
- **Transistor emitter arrows, TTA voting and pin role resolution ([`bjt_arrow_verdict`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_arrow.py#L227), [`refine_bjt_polarity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polarity_tta.py#L69), [`resolve_transistor_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_pins.py#L281)):** Measures ink profiles along the angled legs inside the transistor circle ([`body_ring`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_arrow.py#L216)) to tell whether the emitter arrow points outward (`npn`) or inward (`pnp`), combines that vote with 4-orientation test-time augmentation (`polarity_tta`) and authoritative JIS/JEDEC part-number prefixes ([`part_number_overrides_polarity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polarity_tta.py#L29), e.g. `2SC*`/`2SD*` = NPN, `2SA*`/`2SB*` = PNP), and resolves exact `(B, C, E)` / `(G, D, S)` rotations including inline transistor layouts ([`detect_inline_transistor_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_pins.py#L468)).
- **Pre-wire OCR type reconciliation ([`reconcile_pre_wire_ocr_types`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L1252), [`reconcile_polcap_diode_spatial`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L967)):** Checks unambiguous adjacent text before wire tracing begins — for instance, upgrading a `cap` beside `10/25` to `polcap` or correcting a `polcap` beside `D104` to `diode` — so Stage 5 applies the exact right component body mask.

#### Snapping IC Frames and Reading Perimeter Pin Numbers

Handled by [`backend/recognition/ic`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/ic):

- **Snapping boxes onto real package walls ([`snap_ic_bbox_to_frame`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/frame_snap.py#L302)):** Neural bounding boxes around large DIP ICs are often `5–15 px` loose. Frame snapping searches up to `ic_perp_pad_cap = 34 px` to lock each edge cleanly onto the actual dark outer wall of the IC rectangle; for triangular op-amps, [`resolve_opamp_apex_dir`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/frame_snap.py#L755) locks the output apex direction.
- **Hybrid neural + geometric perimeter pin completion ([`enrich_ic_elements_with_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/nn_pins.py#L1473), [`extract_ic_pins_and_numbers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/nn_pins.py#L1248), [`backend/recognition/ic/hybrid_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/hybrid_pins.py)):** Combines neural `ic_pin` (class 24) keypoints with deterministic perimeter wire-intersection probing ([`_complete_nn_rect_ic_leads`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/hybrid_pins.py#L327), [`_complete_nn_opamp_leads`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/hybrid_pins.py#L642)) so dense 16–40 pin ICs recover every lead even when neighboring leads sit tightly packed.
- **Decoding pin numbers and fitting DIP sequences ([`backend/recognition/ic/pin_ocr.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_ocr.py)):** Crops isolated digits just inside rectangular IC walls (or outside op-amp slanted edges), reads them with `electronics_ocr`, removes sub-pitch false hits ([`_prune_subpitch_stray_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_ocr.py#L566)), fits monotonic arithmetic pin sequences along opposing DIP sides ([`_fit_paired_dip_sides`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_ocr.py#L677)), attaches adjacent DC pin-voltage callouts (`2.1V`, `11.8V`), and rescans large interior IC markings via [`ocr_oversized_ic_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L428).

#### Probing Inductor Taps and Grouping Coupled Magnetic Coils

![Stage 3A — Inductor Taps & Coupled Magnetic Coils](images/recognition/stage3a_coils_transformers.png)

**What this figure shows** (real Pioneer SX-550 & SX-780 IF transformer crops):

- **Tapped IF Transformer `T6` (left):** Detects both the 3-pin center-tapped primary winding and its coupled secondary winding inside the dashed shield box (violet boxes), with end leads `p0`/`p1` (green) and pixel-verified center tap `tap1` (rose).
- **Coupled IF Windings `L7` & `T2` (right):** Separates standalone inductor `L7` from the opposing coupled `R0`/`R180` windings of IF transformer `T2`, enclosing coupled windings inside a magnetic group (orange dashed box) and masking core bars so Stage 5 never treats them as wires.

Handled by [`backend/recognition/coils`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/coils):

- **Verifying center taps and multi-tap coil spines ([`build_ind_pins_and_taps`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/tap_probe.py#L94), [`refine_ind_tap_sides_pixel`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/tap_probe.py#L268), [`_attach_extra_ind_spine_taps`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/extra_taps.py#L328)):** Probes raw wire ink exiting the left and right walls of every inductor to determine exact tap attachment sides and recovers intermediate taps on coils that carry more than two taps along their winding spine.
- **Detecting transformer cores and shielding Stage 5 from core bars ([`detect_and_annotate_magnetic_groups`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/grouping.py#L1109), [`classify_core_bar_strip`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/grouping.py#L702)):** Identifies parallel solid iron bars, dashed ferrite cores, and tuned slug bars lying between adjacent `ind` coils, groups the windings into coupled multi-winding transformers ([`MagneticGroupInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/grouping.py#L127)), and exports a `core_bar_mask` so Stage 5 never mistakes magnetic core lines for electrical wires.

---

### Stage 3B: Detecting Switches & Rotary Wafers

![Stage 3 (Part B) — Detecting Switches & Rotary Wafers](images/recognition/stage3b_switches_rotary.png)

**What this figure shows** (Pioneer SX-550 real switch crops):

- **Slide Switch `S3` — Neural `switch_pin` (left):** The neural pose model detects all 6 hollow contact circles flanking the dual black slide bars. Outward Stage-4 `wire_field` verification accepts the **5 wired contacts** (`S3_1 (R)`, `S3_2 (L)`, `S3_3 (R)`, `S3_4 (B)`, `S3_5 (B)` — gold circles with green outward exit arrows) and **rejects the unwired top-left spare lug** (rose `×`). Rose isolation halos keep Stage 5 from shorting across the heavy black mechanical slide bars.
- **12-Position Rotary Wafer `S1 1/1F` — Kåsa Ring (right):** Clusters the 12 circled digits `(1..12)`, fits the dashed **blue** Kåsa circle ring, and evaluates Stage-4 `wire_field` (green overlay) strictly along **outward radial directions**. All **3 wired contacts** (`S1_10 (L)`, `S1_3 (R)`, `S1_4 (R)`, including short immediately-bending L-stubs) are accepted cleanly, while **all 9 unwired spare lugs** and inward rotor wiper arrows yield **0/9 false positives**.

#### Why Switches Use Open Terminal Pins (Three Design Rules)

Mechanical switches and multi-pin sockets in vintage hi-fi receivers come in dozens of idiosyncratic mechanical shapes — multi-pole slide switches, push-button arrays, 5-pin DIN sockets, and 6-to-24-position circular rotary wafers. Rather than trying to model every mechanical wiper linkage as a fixed symbol, RetroSchem abstracts every switch or socket as a **cluster of named, anchored open terminal pins** (`kind = "switch_pin"`) obeying three strict rules:

- **Open-pin body isolation (Rule A1):** Every accepted `switch_pin` receives an explicit circular keep-out disk in Stage 5 ([`_build_component_body_masks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L912)). Because wire tracing starts *outside* the contact ring along its verified exit direction and cannot traverse *into* the contact circle or across the adjacent mechanical slide bar or rotor hub, adjacent switch lugs never falsely short together.
- **Wired pins only — zero spare-lug clutter (Rule A2):** Unwired spare lugs on rotary wafers and slide switches carry no electrical net and must not emit floating badges. Every candidate lug must demonstrate verified outward wire continuity in Stage-4 `wire_field` (or a verified outward thin ink stub).
- **Exact contact-circle anchoring and switch-scoped names (Rule A3):** Stage 6 anchors each `switch_pin` directly on its scan contact circle (never drifting onto a far wire bend) and assigns a unique, switch-scoped SPICE-safe label (`S3_1..S3_5`, `S1_3`, `S1_4`, `S1_10`, `DIN_1..DIN_5`, `J901_3`, `JK701_L`).

#### Detecting Board-Edge External Ports

Coordinated by [`detect_external_edge_ports`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/nn_ports.py#L1130):

- **Fusing neural and geometric terminal circles:** Combines neural `ext_port` (class 23) detections with deterministic hollow-circle detection ([`_detect_terminal_post_candidates`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py#L410), [`sample_circular_ring_coverage`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py#L68), [`measure_circular_interior_hollowness`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py#L112)) and circled-number / circled-letter posts ([`_detect_circled_number_posts`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py#L245), supporting digits `1..40` and circled terminal letters `L`, `R`, `E`, `G`). An interior-bowl deduplication guard ensures the hollow loop inside a printed `O` or `B` is never misread as a terminal circle.
- **Attaching adjacent board-edge names:** [`backend/recognition/ports/port_labels.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/port_labels.py) pairs detected posts with printed edge tags (`PIN_4`, `PIN_5`, `TP1`, `+B`, `OUT_L`).

#### Verifying Neural Slide-Switch and Socket Pins

Handled by [`extract_nn_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L201):

- **Filtering candidates and snapping onto exact contact circles:** Keeps class-26 `switch_pin` detections above `min_conf = 0.28`, discards solid solder dots and interiors of components, ICs, or grounds, and snaps each predicted `pin` keypoint onto the exact local hollow contact circle ([`_snap_local_hollow_circle`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L51)).
- **Directional outward `wire_field` verification:** Converts the `(pin → exit)` keypoint vector into a cardinal exit direction (`L`/`R`/`T`/`B`) and probes Stage-4 `wire_field` outward along that ray via [`_verify_switch_pin_exit_wire`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L138) and [`_probe_wire_field_direction`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L103). A lug passes along its predicted exit when `mean_prob ≥ 68.0` and `near_prob ≥ 42.0` (on `0..255` maps).
- **Preventing silent jumps onto internal slide bars:** If the neural `exit` keypoint was confident (`exit_conf ≥ 0.55`) yet `wire_field` along that direction is empty (`mean_prob < 40.0`), the verifier refuses to silently pick an opposite internal slide bar — checking only thin binary ink strictly along `pred_dir` before rejecting the lug as unwired. Only when the `exit` keypoint was weak or absent does it fall back to the strongest cardinal direction (`mean_prob ≥ 100.0`, `near_prob ≥ 60.0`).

#### Extracting Wired Contacts on Circular Rotary Wafers

Handled by [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436):

- **Distinguishing 2D circular rings from 1D terminal strips:** Collects unassigned circled numbers (`1..24`) outside component/IC/GND bodies and clusters them within `link_step = max(95, 2.6 × sym_px)`. Computing the $2 \times 2$ spatial covariance eigenvalues $\lambda_0 \le \lambda_1$ immediately rejects collinear 1D board-edge strips (`PIN 14..19`) whenever $\sqrt{\lambda_0 / \lambda_1} < 0.28$, keeping linear pin headers as standard board-edge ports.
- **Algebraic Kåsa circle fitting and slot completion:** Fits the ring center and radius $(r_{cx}, r_{cy}, R)$ via [`_fit_circle_kasa`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L371), requiring valid wafer radii (`max(105, 1.45·sym_px) ≤ R ≤ max(280, 4.5·sym_px)`), tight radial fit (`median(|d_i - R|) ≤ 0.18·R`), and at least 6 positions (or wide ring radius). Angular slot periodicity (`6 ≤ n_slots ≤ 24`, `ring_cov ≥ 0.80`) recovers any ring circle whose inner digit OCR missed, and **every** circle on the ring is recorded so unwired spare lugs are suppressed from legacy port detection.
- **Outward-only radial `wire_field` gating:** For each lug at outward unit radial vector $\hat{u}$, any cardinal direction pointing inward toward the central rotor hub ($\hat{d} \cdot \hat{u} < -0.25$) is blocked so wiper arrows never trigger false wires. Outward directions pass if either strong `wire_field` is present (`(m ≥ 28 ∧ n ≥ 85)` or `(m ≥ 75 ∧ n ≥ 45)`), or a short immediately-bending L-stub passes (`m ≥ 16 ∧ n ≥ 40` backed by [`_has_short_outward_ink_stub`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L396)).

#### Assigning Unique Switch-Scoped Labels

- **Cluster grouping and RefDes matching ([`label_switch_pin_clusters`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L696)):** Clusters nearby switch pins (`link_r = max(150, 2.8·sym_px)`, expanding to `max(380, 6.0·sym_px)` for pins sharing one `rotary_wf` ring), finds the closest unassigned switch/socket OCR RefDes (`S1`, `S3`, `S4a,b`, `SW101`, `DIN`, `J901`, `JK701`), sanitizes it into a SPICE-safe prefix (`S1_4_5F`, `S3`, `DIN`), matches inner circled digits or Voronoi-nearest pin tags (`1..24`, `a..d`, `L`/`R`), and guarantees globally unique names across the entire sheet.

---

### Stage 4: Detecting Wires & Non-Wire Outlines

![Stage 4 — Detecting Wires & Non-Wire Outlines](images/recognition/stage4_wire_field_6ch.png)

**What this figure shows** (`pioneer_sx550_tr_006.png`, `probs` shape `(6, 397, 512)`, `1` merged non-wire outline track):

- **Input Scan + Body Mask (top-left):** Grayscale scan with detected component body masks in **violet**, showing the vertical dash-dot PCB module border crossing three horizontal signal wires (`ext_port` posts `30`, `1`, and `8` sit right on the border).
- **Horizontal Wires (`wire_H`, top-center):** Bright **blue** tracks highlighting horizontal electrical conductors while ignoring the vertical dashed border.
- **Vertical Wires (`wire_V`, top-right):** Bright **teal** tracks highlighting vertical electrical conductors (`VR1b`, `VR2b`, `C4`, `R21`) while suppressing the vertical dashed border.
- **Junctions & Crossings (bottom-left):** Neural hotspots separating solid solder dots (**green**, `p_junc`) from bare insulated 4-way crossings (**rose**, `p_cross`).
- **Non-Wire Outlines (bottom-center):** Channel 5 (`non_wire_outline`) lighting up **only** the vertical dash-dot PCB border in **orange** — zero activation on circuit wires.
- **Wire-Protected Outline Mask (bottom-right):** Extracted **orange** `dotted_mask` and merged track breaking cleanly wherever a horizontal signal wire crosses straight through it.

#### Why Dashed Enclosure Borders Historically Broke Wire Tracing

Vintage service manuals draw dashed (`---`) and dot-dashed (`-·-·-`) rectangular enclosures around every PCB assembly (`AWM-062`, `AWE-072`) and RF shield can. Purely morphological dotted-line detectors were stuck in a destructive trade-off: leaving the dashed border unmasked let the tracer follow the border and short every signal wire entering the PCB together, whereas closing and erasing the dashed border severed every real signal wire crossing through it.

#### Predicting the 6-Channel Wire Field

Orchestrated by [`extract_tile_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L339), [`stitch_sheet_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L761), and [`WireFieldPredictor`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/wire_field_infer.py#L408):

- **Overlapping neural inference:** Slices the working RGB scan into overlapping `640 × 640` crops (`overlap = 96`) and runs `wire_field.onnx` (`v1_01_mobilenetv3_fp16`), outputting six stride-4 probability channels: horizontal wires (`wire_H`), vertical wires (`wire_V`), 45° diagonals (`wire_diag`), solid solder dots (`junction`), bare crossings (`crossing`), and non-wire dashed borders (`non_wire_outline`).
- **Seamless Hann-window blending:** Overlapping crop predictions blend smoothly via 2D raised-cosine Hann weights into a compact `uint8` (`[0, 255]`) lattice map, preventing seam discontinuities between crops.
- **Single-pass sheet caching:** On multi-tile sheets, [`stitch_sheet_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L761) stitches all tile probability tensors into one sheet-wide [`SheetOutlinesResult`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L111). Both Stage 3B (switch/rotary outward gating) and Stage 5 (hybrid wire cost) reuse this exact cached tensor, so `wire_field.onnx` runs only once per sheet.

#### Extracting Wire-Protected Non-Wire Outline Tracks

Handled by [`detect_neural_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py#L458) and [`extract_neural_outline_tracks_and_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py#L374):

- **Protecting crossing wires from outline suppression:** Thresholds `p_outline` (ch 5) while explicitly subtracting any cell where orthogonal wire probability (`wire_H` or `wire_V`) dominates. A horizontal signal wire passing straight through a vertical dashed PCB border therefore creates a clean break in the outline mask rather than being erased.
- **Extracting and merging collinear border tracks:** [`_extract_axis_tracks_from_lattice`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py#L215) extracts axis-aligned outline spans and merges collinear fragments across crossing wires and terminal posts (`coord_tol = max(6, 2.5·sw)`, `short_merge_gap = clamp(12·sw, 32, 44)`, `long_merge_gap = clamp(22·sw, 56, 80)`).
- **Shielding component bodies and blocking directionally in Stage 5:** [`build_post_component_exclude_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L187) and [`refine_dotted_outlines_post_components`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L278) ensure detected component bodies are never flagged as borders. Crucially, Stage 4 never erases `dotted_mask` from the grayscale scan — instead, Stage 5 applies `p_outline` **directionally** ([`_compute_directional_blocking`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L304)), penalizing vertical travel *along* a vertical border while leaving horizontal travel *across* it completely free.

---

### Stage 5: Tracing Electrical Nets

![Stage 5 — Tracing Electrical Nets](images/recognition/stage5_wire_tracing.png)

**What this figure shows** (`pioneer_sx550_tr_006.png`, `14` traced nets, `55` orthogonal segments, `15` junctions, `5` insulated crossings at lattice stride `S = 3`):

- **Soft-Cost Wire Lattice (left):** **Blue** marks low-cost conductor cells, **soft violet** marks impenetrable component body keep-outs, **orange** marks the directionally soft-blocked vertical PCB border, **green** marks verified solder junctions (`p_junc > 0.5`), and **rose** marks insulated crossing halos (`no_switch_lat = True`).
- **Traced Electrical Nets (center):** Every electrically distinct net rendered in its own color after all solver passes and path verification — bare crossings (rose circles) remain strictly separated while solder dots (green circles) merge cleanly.
- **2-Layer `(H, V)` Crossing Separation (right):** Cutaway illustration of the topological crossing guarantee: inside a bare crossing halo (`no_switch_lat = True`), **no edge connects Layer 0 (`H`) to Layer 1 (`V`)**, making it impossible for a horizontal wire to turn 90° onto a crossing vertical wire. At verified solder dots or L-corners (`no_switch_lat = False`), cheap `H ↔ V` vias (`0.5` or `3.0`) allow legitimate turns and branch ties.

#### Why Pixel Flood-Fill Fails

Binary connected-component flood-fill breaks down in two opposite ways on vintage schematics: two crossing wires touch at a single pixel and immediately short into one net, while any `2 px` scanner fade or erased label splits one net into two disconnected islands. Stage 5 — orchestrated by [`trace_wires`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L395) and [`trace_pin_connectivity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/tracer.py#L595) — replaces flood-fill with a **2-layer soft-cost shortest-path solver** guarded by four explicit pixel verification checks.

#### Preparing Wire Masks and Component Keep-Outs

- **Stripping colored annotations and magnetic core bars:** [`strip_red_annotation_ink`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L41) removes red service-manual callout arrows without affecting black conductors; [`build_rail_and_port_flags`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L84) collects named power rails (`+B`, `GND`, `+30V`) and port flags; and [`apply_magnetic_grouping_and_sync_taps`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L192) locks coupled transformer windings and masks magnetic core bars (`core_bar_mask`) so the tracer never conducts through iron or ferrite core lines.
- **Stamping per-class component body keep-out masks:** [`_build_component_body_masks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L912) masks the interior of every detected symbol using its declarative [`ComponentWireProfile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/profiles.py#L17) ([`COMPONENT_WIRE_PROFILES`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/profiles.py#L316)) — rectangular passive bodies, circular transistor rings ([`_paint_round_body`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L680)), triangular op-amps ([`_paint_triangle_body`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L649)), crystal packages ([`_paint_crystal_body`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L811)), IC frames ([`_paint_ic_box_body`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L851)), and **Rule A1 circular isolation disks** around every `switch_pin`.
- **Tracking component ownership per pixel:** [`_build_comp_owner_image`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py#L993) tags every masked pixel with its owning component ID so a pin is permitted to exit its own symbol cleanly but can never tunnel through a neighboring component body.

#### Building the Hybrid Soft-Cost Grid and Classifying Crossings

Orchestrated by [`build_analytical_wire_cost_field`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/analytical_cost.py#L426) and [`build_neural_wire_cost_field`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L768):

- **Choosing lattice resolution:** [`compute_lattice_stride`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L306) selects the integer downsampling stride $S \in \{2, 3, 4, \dots\}$ based on `stroke_w` and sheet size so wire tracing remains fast even on 65-megapixel service manuals.
- **Mapping neural wire probabilities to traversal costs:** [`_prob_to_cost`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L203) converts each directional probability channel (`wire_H`, `wire_V`, `wire_diag`) into a negative-log-likelihood traversal cost:
  $$c_{\text{neural}}(p) = \begin{cases} 1.0 + \lambda_{\text{nll}} \cdot \bigl(-\ln \max(p, 10^{-3})\bigr) & \text{if } p \ge \tau_{\text{bg}} \\ \infty & \text{otherwise} \end{cases}$$
  with default $\lambda_{\text{nll}} = 2.0$, $\tau_{\text{bg}} = 0.06$, and $\tau_{\text{diag}} = 0.35$. Strong wire ink gets cost near `1.0`; faint or uncertain pixels get progressively higher cost; background pixels become impassable.
- **Fusing sub-pixel analytical evidence and seam barriers:** Analytical processing ([`build_analytical_wire_cost_field`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/analytical_cost.py#L426)) recovers faint grayscale conductors, thins residual OCR speckles, applies directional outline blocking ([`_compute_directional_blocking`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L304)), and computes cell-boundary **seam costs** (`seam_h_cost`, `seam_v_cost`) that detect narrow `1–2 px` whitespace gaps separating parallel buses sitting inside adjacent lattice cells.
- **Five-rule 4-way crossing vs. solder-dot classification:** Every orthogonal H × V intersection with four continuous arms is classified by [`_detect_hv_crossings_and_junctions`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py#L826) and [`_classify_4way_intersection`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py#L459) using five calibrated rules combining arm half-widths, local distance-transform dot peaks ([`_find_local_dt_peak`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py#L374)), 4-quadrant armpit fill ratios ([`_measure_armpit_fills`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py#L415)), `wire_field` (`p_junc`/`p_cross`), and YOLO `junction`/`crossing` confidences (`xing_c_conf_hi = 0.88`, `xing_j_conf_lo = 0.25`, `xing_c_conf_thick = 0.75`, `xing_j_conf_min = 0.55`, `xing_j_margin = 0.15`). Bare crossings stamp `no_switch_lat = True` over their intersection halo; verified solder dots stamp `p_junc > 0.5`.

#### Seeding Terminals and Building the 2-Layer `(H, V)` Graph

- **Outward terminal seeding ([`_seed_all_terminals`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/terminal_seeding.py#L1219)):** Casts a short outward ray from each component pin, ground, IC perimeter lead, `ext_port`, and `switch_pin`, starting cleanly outside the component keep-out mask (`trace_step_out_k = 3.5·sw`, `trace_step_out_bjt_k = 5.2·sw`). Whenever a pin exits directly into a bare 4-way crossing, [`_collect_crossing_exit_cells`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/terminal_seeding.py#L229) steps straight across the crossing on the matching H/V layer rather than getting trapped inside the crossing halo.
- **Splitting horizontal and vertical travel into two graph layers ([`_build_two_layer_csr_graphs`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L228)):** Builds a sparse undirected CSR graph with $2 N_{\text{active}}$ vertices: nodes $0 \dots N-1$ form the **H-layer** (horizontal edges weighted by `max(0.5·(cost_h[u]+cost_h[v]), seam_h_cost)`), while nodes $N \dots 2N-1$ form the **V-layer** (vertical edges weighted by `cost_v` and `seam_v_cost`).
- **Controlling layer-switch vias (`H ↔ V`) to enforce crossing insulation:** An edge connecting node `i` on the H-layer to node `i + N` on the V-layer is added **only** where `no_switch_lat == False`. Verified solder dots receive a very cheap via (`0.5`), normal ink L-corners cost `3.0`, low-ink or text cells cost `14.0`, and bare crossing halos have **zero via edges** — making crossing shorts topologically impossible. Verified 45° diagonal edges are added only outside crossings and text boxes where `cost_d < 4.0` and pixel-corner ink `≥ 0.70`. Two parallel graphs are constructed: `g_ink` (strictly continuous ink, `ink_support ≥ 0.70`, `w ≤ 3.5`) and `g_full` (all active cells including OCR-bridging corridors).

#### Tracing Nets via Multi-Pass Voronoi-Kruskal

Orchestrated by [`_run_voronoi_kruskal_and_rescue`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L1185):

Running separate all-pairs Dijkstra searches across hundreds of pins on a full receiver sheet would be prohibitively slow. Instead, RetroSchem launches a single multi-source Voronoi Dijkstra wave (`scipy.sparse.csgraph.dijkstra(..., min_only=True)`) from all terminals simultaneously, tagging every active lattice cell with its nearest terminal `owner[v]` and travel cost `dist[v]`. Whenever two distinct Voronoi territories touch across an edge `(u, v)`, they yield a candidate bridge of total cost `dist[u] + w(u, v) + dist[v]`. Candidate pin pairs are sorted by ascending cost and merged in Kruskal MST order across four escalating passes:

- **Pure-ink Voronoi pass (`g_ink`):** Runs first over strictly continuous, high-ink conductors, connecting ~92% of all pin pairs cleanly before any gap bridging is ever considered.
- **Full-graph bridge pass (`g_full`):** Bridges legitimate OCR-erased text gaps and subtle scanner fades across cells with higher traversal cost, subject to strict pixel verification.
- **Pinched-gap recovery pass ([`_run_pass2b_pinch_bridge`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L896)):** Recovers pairs where two nearby component bodies pinched a single downsampled lattice cell `1–2 px` wide, verifying ink continuity directly at full pixel resolution ([`_pinch_cells_connected_in_pixels`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L842)).
- **Degree-0 pin and pocket rescue passes ([`_run_pass3_pin_rescue`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L1084), [`_run_pass3b_pocket_bridge`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L1113)):** Targets any still-unconnected pin or isolated wire pocket with a bounded local Dijkstra search back to the nearest already-traced net.

#### Preventing False Shorts with Four Pixel Verification Checks

![Stage 5 — Four Anti-False-Short Path Verification Checks](images/recognition/stage5_path_verification.png)

**What this figure shows** (how [`_verify_candidate_path`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L667) guards every candidate bridge before merging two nets):

- **Cell-Seam Blank-Gap Guard (top-left):** Rejects jumps across two parallel wires separated by `≥ 2` blank white pixel columns (`< 0.14` darkness) while accepting genuine 90° L-corners backed by `≥ 70%` orthogonal ink.
- **Bounded Scanner-Fade Gap Limit (top-right):** Allows bridging brief scanner fades (`≤ max_fade_gap`) while blocking jumps across open circuit space.
- **Collinear OCR-Box Bridge Check (bottom-left):** Bridges a straight wire running under an erased text box (`≥ 62%` collinear support + raw gray backing) while rejecting diagonal or off-axis jumps between nearby conductors.
- **Foreign Body & Crossing-Armpit Guard (bottom-right):** Blocks paths tunneling through another component's `comp_owner` body mask or cutting diagonally around the armpit of a bare 4-way crossing.

Before **any** solver pass is allowed to union two terminals into the same net, the exact reconstructed `(H, V)` pixel path must pass all four checks inside [`_verify_candidate_path`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L667):

- **Cell-seam blank-gap guard ([`_check_seam_continuity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L237), [`_seam_has_blank_raw_gap`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L151), [`_seam_has_corner_support`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L178)):** Even when two parallel wires sit close enough to occupy adjacent lattice cells, a real gap leaves blank white paper along the pixel boundary between them. This check rejects any high-cost seam crossing `≥ 2` blank pixel lines (`raw_dark < 0.14`) unless anchored collinearly on both sides or sitting on a verified 90° L-corner (`≥ 0.70` ink support).
- **Bounded scanner-fade gap limit ([`_verify_white_fade_run`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L544)):** Measures consecutive blank white pixels along the raw grayscale path outside text boxes and rejects any gap longer than the scale-derived `max_fade_gap`, preventing accidental jumps across open circuit space.
- **Collinear raw-gray-backed OCR bridge check ([`_verify_ocr_gap_run`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L475), [`_has_collinear_wire_support`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L105)):** Crossing an OCR-erased text region is allowed **only** when straight collinear wire ink enters and exits on the exact same line (`≥ 62%` support along `collinear_span`) and the untouched raw grayscale image confirms continuous conductor ink running underneath the erased letters.
- **Foreign component body and crossing-armpit guard ([`_check_crossing_armpit_guard`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L303)):** Rejects any candidate path that intrudes into another component's body mask (`comp_owner`), crosses a hard barrier, or tries to cut diagonally around the armpit of a bare 4-way crossing.

#### Extracting Clean Segments and Pruning Orphan Ports

- **Orthogonal centerline extraction and net naming ([`backend/recognition/wires/net_naming.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py)):** Projects accepted lattice paths into snapped, coalesced orthogonal [`TraceSegment`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L27)s ([`_path_to_orthogonal_segments`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py#L119), [`_coalesce_net_segments`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py#L233)), ties matching global rail flags together ([`_attach_net_flags_and_unify_rails`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py#L377)), promotes border-exiting leads, and assigns deterministic net names (`GND`, `VCC`, `N001`, ... via [`_assign_deterministic_net_names`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py#L740)).
- **IC pin net binding ([`bind_traced_nets_to_ic_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_binding.py#L217)):** Maps every traced wire terminating on an IC wall cleanly onto its exact decoded pin number (`1..16`).
- **Pruning disconnected external ports ([`prune_disconnected_ext_ports`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L317)):** Any `ext_port` or `switch_pin` that failed to attach to a traced wire is removed cleanly (along with its [`NetLabelModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L58)) so zero floating orphan badges reach Stage 6.

---

### Stage 6: Placing & Routing on the CAD Grid

![Stage 6 — Placing & Routing on the CAD Grid](images/recognition/stage6_grid_layout_routing.png)

**What this figure shows** (`pioneer_sx550_tr_006.png`: `16` placed components, `36` orthogonal wires, `10` same-net junctions, `12` flags, `0` dangling tips):

- **CAD Schematic Over Ghost Scan (left):** Placed **gold** symbols (`C6`, `C4`, `C2`, `C10`, `C8`, `VR1B`, `VR2B`, `R2`, `R4`, `R6`, `R8`, `R10`, `R21`) and **blue** port badges (`PIN_30`, `PIN_1`, `PIN_8`, `EXT_*`) snap squarely onto their scan counterparts while routed **teal** wires hug the original scan wire tracks (`corridor_weight = 1.6`).
- **Final 16-Unit LTspice Grid (right):** Clean CAD output showing gold symbols and pins, teal maximal orthogonal wires and same-net dots, **green** local ground (`0`) symbols, and **blue** port badges — with straightened elbows ([`_ElbowStraightener`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L75)) and zero false shorts, ready for `.asc` export and SPICE simulation.

#### Why Direct Pixel Quantization Fails

Simply rounding pixel wire coordinates to the nearest multiple of 16 creates severe layout defects: two parallel wires `14 px` apart collapse onto the **same** grid track and electrically short together in LTspice, pins land one grid step off incoming tracks (producing stair-step "micro-elbows" on every resistor and transistor), and naive L-shaped wires cut straight through component bodies and transformer cores.

#### Snapping Components and Aligning Pins to Wire Tracks

Orchestrated by [`extract_line_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s6_layout.py#L317) and [`place_components_on_grid`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L1242):

- **Choosing optimal CAD grid scale:** [`auto_grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L153) computes the global pixel-to-grid ratio `s_grid` so typical 2-pin symbols align naturally with their LTspice pin-to-pin spans (`64` or `80` grid units).
- **Track-aligned component snapping ([`_align_components_to_wire_tracks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L887)):** Projects components onto `grid_step = 16` multiples while nudging pins cleanly onto their dominant Stage-5 wire tracks:
  - **IC perimeter alignment ([`_anchor_ic_pins_to_tracks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L536)):** Locks custom DIP and op-amp perimeter leads directly onto incoming bus rows and columns.
  - **Transistor track alignment ([`_align_transistors_to_tracks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L662)):** Nudges 3-pin `(B, C, E)` / `(G, D, S)` symbols by at most `±1–2` grid steps so base, collector, and emitter leads connect straight without micro-elbows.
  - **Passive alignment ([`_align_two_pins_to_tracks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L792)):** Aligns series chains of resistors, capacitors, and diodes onto shared H/V axes.
  - **Exact switch & port anchoring ([`_align_ext_ports_to_tracks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L829)):** Anchors `switch_pin` and `ext_port` markers squarely on their scan contact-circle coordinates (Rule A3) rather than letting them drift toward distant wire bends.
  - **Coupled transformer column locking ([`align_magnetic_groups_on_grid`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/layout.py#L526), [`get_magnetic_core_obstacles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/layout.py#L573)):** Aligns coupled windings in neat parallel columns separated by obstacle-protected core bars so wires never route across transformer cores.
- **Overlap resolution and pin-net locking:** [`_separate_overlapping_2pin_bodies`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py#L917) separates tightly packed colliding bodies without breaking track alignment, and [`backend/recognition/layout/pin_binding.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/pin_binding.py) ([`_align_component_orientations_to_trace`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/pin_binding.py#L264), [`_assign_component_pin_nets`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/pin_binding.py#L883)) binds every placed world pin to its exact Stage-5 net name.

#### Routing Wires with Corridor-Guided PathFinder A*

![Stage 6 — Corridor-Guided PathFinder A* & Elbow Straightening](images/recognition/stage6_pathfinder_cleanup.png)

**What this figure shows** (how Stage 6 turns raw traced nets into clean, collision-free CAD wires):

- **CorridorDistanceField Heat Map (left):** Real Manhattan distance field on `pioneer_sx550_tr_006.png` — deep **blue** low-cost valleys run right along the scan's traced wires, pulling A* paths to match the original service-manual layout.
- **PathFinder Negotiated Congestion (center):** When two nets contend for the same grid channel on Pass 1 (rose box, `+80` penalty), permanent history cost (`+12.0`) accumulates on the contested cells so Pass 2 smoothly separates them onto clean parallel tracks with zero shorts.
- **Post-Route Elbow Straightening (right):** Shows [`_ElbowStraightener`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L75) collapsing unnecessary 1-grid-step L-elbows and Z-doglegs (rose) into clean direct leads (teal) whenever conflict-free, while keeping switch and external port anchors pinned.

Orchestrated by [`route_schematic_grid`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s6_layout.py#L261), [`route_placed_components`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/router.py#L705), and [`route_schematic_nets_astar`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/astar.py#L1020):

- **Building scan-following wire corridors ([`CorridorDistanceField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/grid_index.py#L71)):** Projects each net's original Stage-5 traced wire segments onto the grid to form a dense Manhattan distance field $D_{\text{corr}}(x, y)$. This pulls every routed CAD wire closely along the exact visual path drawn in the original service manual so users can visually compare scan and schematic effortlessly.
- **Steiner-tree orthogonal A* search ([`_AStarConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/astar.py#L70)):** Routes each multi-pin net ([`NetRouteSpec`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/astar.py#L45)) incrementally by connecting each pin to the already-routed Steiner tree of that net over states `(x, y, dir)` using the step cost:
  $$\Delta C(u \to v) = 1.0 + w_{\text{bend}} \cdot \mathbb{1}[\text{turn}] + w_{\text{cross}} \cdot \mathbb{1}[\text{foreign\_ortho\_wire}] + w_{\text{corr}} \cdot \min\bigl(D_{\text{corr}}(v),\, d_{\text{clamp}}\bigr) + P_{\text{cong}}(v)$$
  with default weights `bend_penalty = 2.5`, `crossing_penalty = 4.5`, `corridor_weight = 1.6`, `corridor_clamp = 6`, and `max_expansions_per_pair = 35,000`.
- **Negotiated-congestion rip-up and reroute (`max_ripup_passes = 3`):** Instead of failing when two nets want the same channel, early passes allow temporary sharing at steep penalty `congestion_base_penalty = 80.0`. After each pass, every contested cell adds a permanent history penalty `history_increment = 12.0`, and colliding nets rip up and reroute smoothly into clean parallel tracks.
- **Splitting giant global rails cleanly ([`_split_global_rail_into_spatial_clusters`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/router.py#L254)):** Global rails like `GND` and `+B` partition into tidy local clusters linked by named net flags instead of dragging tangled horizontal wires across an entire fold-out sheet.

#### Straightening Elbows, Emitting Labels and Proving Zero Shorts

- **Strict planar LTspice connectivity ([`enforce_strictly_connected_wires`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/planar.py#L552)):** Splits and coalesces wire segments so no wire ever passes illegally through a foreign net's pin or T-junction without an explicit dot.
- **Collapsing micro-elbows and Z-doglegs ([`_ElbowStraightener`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L75)):** Removes unnecessary 1-step L-elbows ([`_try_collapse_l_elbow`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L286)) and Z-doglegs ([`_try_collapse_z_dogleg`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L354)) whenever the straightened path has zero conflicts with foreign nets, while preserving anchored port positions ([`snap_ext_ports_to_corners`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py#L216)).
- **Safe net-label emission ([`backend/recognition/layout/labels.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py)):** Emits local `GND` symbols ([`_emit_ground_labels`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py#L88)), port/rail badges ([`_emit_net_flag_labels`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py#L229)), and split-net tie labels ([`_label_split_net_clusters`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py#L371)), automatically discarding any label placement that could accidentally merge two distinct nets ([`_drop_net_merging_labels`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py#L296)).
- **Post-route zero-short verification ([`_verify_zero_cross_net_shorts`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/router.py#L566)):** Runs an explicit electrical connectivity audit over the final grid wires, verifying **zero unintended cross-net shorts**.

---

### Stage 7: Assigning Labels, Values & SPICE Models

![Stage 7 — Assigning Labels, Values & SPICE Models](images/recognition/stage7_semantic_labeling.png)

**What this figure shows** (`pioneer_tr_h08_mic_preamp.png`, zoomed around `C107`, `C108`, `R118`, `R120`, `C109`, `Q13`, `C110`, `R121`, `R11`):

- **Global Matching & Artifact Guard (left):** **Blue** arrows link matched Pass-1 RefDes tokens (`C108`, `R118`, `C107`, `R120`, `R121`, `C110`, `R123`, `R11`) and **gold** arrows link Pass-4 values (`39P→39p`, `1K→1k`, `0.018→18n`, `62K→62k`, `10/25→10u`, `51K→51k`, `100P→100p`, `560K→560k`). Look at **`C107`** (top-right): the **rose** crossed-out box highlights a `cc_residual` OCR hallucination (`"1P"`) read directly off `C107`'s parallel capacitor plates. Because it overlaps `≥ 45%` of `C107`'s symbol body, [`_detect_symbol_body_cc_artifacts`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L134) rejects it before matching — allowing the true printed `"0.018"` directly underneath to bind cleanly as **`18n`**.
- **Final Labels, Values & SPICE Models (right):** Every component displays its exact verbatim OCR RefDes, normalized SPICE value (`0.018 → 18n`, `560K → 560k`, `10/25 → 10u`, `39P → 39p`), and resolved vintage SPICE model (`Q13 → 2SC1312`).

#### Why Greedy Nearest-Neighbor Matching Fails

Assigning each OCR box greedily to its closest symbol fails across dense vintage schematics: vertical resistor stacks often place a neighbor's RefDes closer than the resistor's own value; DIP IC pin numbers (`10..44`) masquerade as bare ohm values; pre-detection residual OCR (`cc_residual`) occasionally reads parallel capacitor plates (`||`) as `"1P"` at distance `0 px`; and vintage shorthand relies on component context (`0.018` on a film capacitor means `0.018 µF = 18n`, whereas `4.7/25` on an electrolytic means `4.7 µF, 25 V`).

#### Classifying and Repairing OCR Tokens

Orchestrated globally across the sheet by [`associate_sheet_ocr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py#L991), [`label_circuit_from_layers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py#L920), [`annotate_elements_with_ocr`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate.py#L1555), and [`annotate_large_sheet_elements`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/large_sheet.py#L867):

- **Semantic token parsing ([`classify_text_token`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/classify.py#L1018)):** Classifies every OCR string into `(role, comp_hint, parsed_value, extras)`, separating component RefDes (`R118`, `C107`, `Q13`, `VR1b`, `CF01`), electrical values (`560K`, `0.018`, `10/25`, `100P`, `455K`), vintage part numbers (`2SC1312`, `1S2473`, `HA1137`), DC bias callouts (`6.9V`), and shared multi-part legends ([`parse_shared_legend`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/classify.py#L1041), e.g. `Q11, Q12: 2SB596`).
- **Fuzzy vintage part-number repair ([`_repair_part_number_ocr`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/repair.py#L239), [`fuzzy_known_part_scored`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/fuzzy_part.py#L199)):** Cleans common 1–2 glyph OCR confusions (`O`/`0`, `S`/`5`, `I`/`1`, glued rank letters) against the curated vintage electronics catalog in [`backend/common/part_registry.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/part_registry.py).

#### Filtering False OCR Artifacts Before Assignment

Two pre-assignment guards in [`backend/ocr/associate_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py) prevent non-label tokens from hijacking real components:

- **IC perimeter pin-number guard ([`_detect_ic_pin_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L71)):** Flags bare 2-digit integers (`10..44`) sitting within `36 px` of any large IC or op-amp (`span ≥ 90 px`) that has at least two neighboring pin digits within `42 px` (and is not closer to a passive), stopping IC pin numbers from attaching as resistor or capacitor values.
- **Symbol-body `cc_residual` plate/zigzag guard ([`_detect_symbol_body_cc_artifacts`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L134)):** Flags any token originating from pre-detection residual CC scanning (`source == "cc_residual"`) whose bounding box overlaps `≥ 45%` of either its own area or any non-container component body (`cap`, `polcap`, `res`, `ind`, `diode`, `crystal`, transistors, `ext_port`), completely eliminating plate hallucinations like `"1P"` on `C107` while leaving all genuine printed labels outside symbol bodies untouched.

#### Global Bipartite Hungarian Matching

[`_solve_global_assignment`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L702) solves exact 1-to-1 minimum-cost matching (`scipy.optimize.linear_sum_assignment`) using pair cost [`_assignment_pair_cost`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L654) = `base_pair_cost × compatibility_weight × pair_affinity × orientation_affinity` across five structured passes:

- **RefDes matching pass:** Assigns `role == "refdes"` tokens using same-family multipliers (`0.45–0.62`), declarative cross-family affinity tables ([`_CROSS_FAMILY_TYPE_AFFINITY`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L64), [`_CROSS_FAMILY_REFDES_PREFIX_AFFINITY`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L65), [`_CROSS_FAMILY_FAMILY_AFFINITY`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L66)), inductor-vs-transformer separation (`1.45`), visual RefDes+Value pair grouping ([`_apply_pair_affinity`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L559)), and text-to-symbol orientation alignment ([`_apply_orientation_affinity`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L597)).
- **Clipped RefDes and anchored rescue pass:** Recovers resistor RefDeses partially obscured by wires using local resistor numbering series bands ([`_recover_clipped_resistor_refdes`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_res.py#L581)) and runs targeted vertical/subscript OCR crops right beside still-unlabeled symbols ([`rescue_component_anchored_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L717), [`extract_component_anchored_vertical_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/vertical_ocr.py#L548), [`rescue_missing_component_refdes`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/subscript_refdes.py#L1018)).
- **Part-number and SPICE model pass:** Binds semiconductor and IC part numbers (`2SC1312`, `1S2473`, `TA7136P`, `HA1137`), resolves SPICE `.model` cards via [`resolve_vintage_model`](https://github.com/vofitserov/retroschem/blob/main/backend/common/part_registry.py#L332) and [`lookup_part_spice_model`](https://github.com/vofitserov/retroschem/blob/main/backend/common/part_registry.py#L353), and enforces authoritative part-number transistor polarity ([`part_number_overrides_polarity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polarity_tta.py#L29)).
- **Value binding, SI normalization and type refinement pass:** Assigns `role == "value"` tokens while applying vintage shorthand rules (bare `< 1.0` decimal on non-polar `cap` → `µF`, e.g. `0.018 → 18n`; `10/25` on `polcap` → `10u` + `25V`; unitless `≥ 15 kHz` frequencies like `10.7M` / `455K` on `crystal`), refines ambiguous types from strong value evidence ([`_pass4b_cross_family_refinement`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate.py#L1368), [`update_component_type_preserving_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py#L384)), and binds bare microhenry inductor values ([`_pass4c_bare_microhenry_values`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate.py#L1385)).
- **Verbatim RefDes uniqueness pass ([`_pass5b_enforce_unique_refdes`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate.py#L1505)):** Whenever two components accidentally claim the same RefDes, the lower-ranked claim is released and rebound cleanly. Components whose RefDes was genuinely absent or unreadable stay unnumbered rather than receiving fabricated sequential IDs (`max_auto_number_violations = 0` is enforced as a hard release gate).

---

### Stage 8: Assembling the Schematic & Exports

![Stage 8 — Canvas Visual Alignment & EDA Exports](images/recognition/stage8_canvas_exports.png)

**What this figure shows** (`pioneer_tr_h08_mic_preamp.png` end-to-end output):

- **Interactive Canvas Over Ghost Scan (left):** Reconstructed CAD schematic rendered over the translucent ghost scan, highlighting `Q13` (`2SC1312`) whose circle is scaled directly to its scan `source_bbox` via [`getTransistorCircle`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js#L65), alongside crisp single `ext_port` badges deduplicated by [`netLabelPinSet`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js#L881).
- **Live SPICE Netlist & Downstream Exports (right):** Actual `.cir` netlist emitted directly by [`generate_spice_netlist`](https://github.com/vofitserov/retroschem/blob/main/backend/netlist.py#L974) from the same [`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83), feeding LTspice `.asc`/`.asy`, ERC + auto-fix, and the built-in MNA analog simulator.

Stage 8 packages all verified geometry, connectivity, and labels into the user-facing schematic model, step-by-step inspection layers, interactive canvas rendering, and downstream EDA tools:

- **Assembling the schematic and clustering modules ([`backend/recognition/report/schematic.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/schematic.py), [`backend/recognition/report/modules.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/modules.py)):** [`build_schematic_model`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/schematic.py#L78) serializes placed components, wires, junctions, net labels, text notes, and `image_transform` coordinates into [`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83); [`cluster_detected_modules`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/modules.py#L96) partitions large multi-section sheets into named functional circuit blocks.
- **Rendering diagnostic inspection layers and telemetry ([`backend/recognition/report/previews.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/previews.py), [`backend/recognition/report/overlay_draw.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/overlay_draw.py), [`backend/recognition/report/catalog.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/catalog.py), [`backend/recognition/report/meta.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/meta.py)):** Generates the interactive web UI step views (`Scan`, `OCR`, `Components`, `Outlines`, `Wires`, `Values`), compact vector SVGs ([`build_compact_vector_svg`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/previews.py#L377)), and structured stage timings, counters, and quality warnings ([`build_recognition_meta`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/meta.py#L382)).
- **Interactive canvas alignment ([`frontend/js/canvas.js`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js), [`frontend/js/symbols.js`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js)):** Inside [`render`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js#L757), [`getTransistorCircle`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js#L65) scales BJT, JFET, and MOSFET circles (`npn`, `pnp`, `njf`, `pjf`, `nmos`, `pmos`) to match each transistor's scan `source_bbox` so ghost-scan comparisons line up visually, and [`netLabelPinSet`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js#L881) prevents double-drawn text on `ext_port`/`switch_pin` badges across [`drawComponent`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js#L899) and [`drawNetLabel`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js#L1005).
- **Downstream EDA and SPICE simulation exports:** Supports LTspice `.asc`/`.asy` round-trip export and import ([`export_ltspice_asc`](https://github.com/vofitserov/retroschem/blob/main/backend/ltspice_asc.py#L1408), [`export_ltspice_asy_files`](https://github.com/vofitserov/retroschem/blob/main/backend/ltspice_asc.py#L283), [`import_ltspice_asc`](https://github.com/vofitserov/retroschem/blob/main/backend/ltspice_asc.py#L1522)), SPICE netlist generation ([`extract_topology`](https://github.com/vofitserov/retroschem/blob/main/backend/netlist.py#L289), [`generate_spice_netlist`](https://github.com/vofitserov/retroschem/blob/main/backend/netlist.py#L974)), Electrical Rule Checks with auto-fix ([`run_erc`](https://github.com/vofitserov/retroschem/blob/main/backend/erc_validator.py#L657), [`auto_fix_schematic`](https://github.com/vofitserov/retroschem/blob/main/backend/erc_validator.py#L701)), and Modified Nodal Analysis simulation (`.op`, `.ac`, `.tran` via [`run_simulation`](https://github.com/vofitserov/retroschem/blob/main/backend/simulator.py#L1987)).

---

## Complete Parameter & Configuration Reference

Every configurable threshold in RetroSchem is explicitly owned by one of six structured configuration containers. All values below reflect exact production defaults and active tuned overrides on `main`.

### PipelineConfig, CVOptions & Environment Variables

Defined in [`PipelineConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L124) (constructed from [`CVOptions`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L100) + `os.environ` via [`PipelineConfig.from_options`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L199)):

| Parameter / Env | Default | Stage | Purpose & Effect |
| :--- | :---: | :---: | :--- |
| [`threshold_offset`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L132) | `12` | 1 | Adaptive binarization offset below local illumination mean (`norm_gray - offset`) |
| [`denoise_strength`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L133) | `1` | 1 | Post-binarization speckle cleanup intensity (`0` = off, `1` = default) |
| [`min_wire_length`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L134) | `22` | 5 | Minimum orthogonal wire length (`work_px`) for analytical run extraction |
| [`gap_bridge`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L135) | `6` | 5 | Maximum small gap (`work_px`) bridged during wire continuity recovery |
| [`auto_deskew`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L136) | `True` | 1 | Enables probabilistic Hough deskew alignment (`±3.5°` range) |
| [`enable_ocr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L137) | `True` | 2, 7 | Enables native ONNX OCR extraction, wire-safe text removal, and semantic labeling |
| [`use_vision_model`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L138) | `True` | 3 | Enables `yolov11n_pose_circuit.onnx` component & auxiliary pose detection |
| [`grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L139) | `1.0` | 6 | User multiplier applied on top of [`auto_grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L153) for CAD spacing |
| `crop_x` / `crop_y` / `crop_w` / `crop_h` | `None` | 0 | Optional normalized `[0, 1]` subcircuit crop window in `orig_px` |
| [`normalize_symbol_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L144) | `None` | 1 | Override for working-image symbol-scale resizing (`None` defers to [`scale_params.json`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale_params.json)) |
| [`unified_tiling`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L145) | `True` | 0 | Enables unified multi-tile planner on large sheets (`≥ large_sheet_min_px`) |
| [`wire_field_mode`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L148) · `RETROSCHEM_WIRE_FIELD` | `"auto"` | 4, 5 | Tri-state (`auto` / `on` / `off`) enabling 6-ch `wire_field.onnx` cost fusion |
| [`neural_outlines_mode`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L149) · `RETROSCHEM_NEURAL_OUTLINES` | `"auto"` | 4, 5 | Tri-state (`auto` / `on` / `off`) enabling channel-5 neural non-wire outlines |
| [`tile_min_px`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L150) · `RETROSCHEM_TILED_MIN` | `1024` | 0 | Minimum adaptive tile side length (`orig_px`) |
| [`tile_max_px`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L151) · `RETROSCHEM_TILED_MAX` | `1344` | 0 | Maximum adaptive tile side length (`orig_px`) |
| [`tiled_workers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L152) · `RETROSCHEM_TILED_WORKERS` | `0` | 0 | Worker thread count for parallel tile perception (`0` = auto) |
| [`strict`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L154) · `RETROSCHEM_STRICT` | `False` | All | If `True`, any stage degradation immediately raises [`StageDegradationError`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L51) |
| [`large_sheet_min_px`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L157) | `2200` | 0 | Minimum `max(H, W)` (`orig_px`) triggering multi-tile planning |
| [`grid_offset`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L158) | `48` | 6 | Top-left CAD margin offset in `schematic_grid` units (`3 × grid_step`) |
| [`grid_step`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L159) | `16` | 6 | Fundamental LTspice grid pitch (`GRID_SIZE = 16`) |
| [`ref_sym_px`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L160) | `80.0` | 0 | Target native 2-pin symbol span (`px`) used by adaptive tile sizing |
| [`tile_overlap`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L161) | `0.28` | 0 | Fractional overlap (`28%`) between adjacent adaptive tiles |

---

### VerifierFlags

Defined in [`VerifierFlags`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L103) and consumed by [`run_verifiers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L697) and Stage 3–5 verifiers:

| Flag | Default | Stage | Governing Module & Function |
| :--- | :---: | :---: | :--- |
| [`diode_pixel`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L106) | `True` | 3A | [`reconcile_diodes_and_polcaps_pixel`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/diode.py#L598) — pixel cathode-bar & Zener wing polarity check |
| [`polcap_plus`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L107) | `True` | 3A | [`attach_vision_cap_plus_marks`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polcap_plus.py#L350) — electrolytic `+` polarity mark pairing |
| [`bjt_polarity_tta`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L108) | `True` | 3A | [`refine_bjt_polarity`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polarity_tta.py#L69) + [`bjt_arrow_verdict`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_arrow.py#L227) — 4-way TTA + emitter arrow check |
| [`junction_dot_vs_tee`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L109) | `True` | 5 | [`_classify_4way_intersection`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py#L459) — 5-rule solder dot vs. bare 4-way crossing classifier |
| [`ind_tap_sides`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L110) | `True` | 3A | [`refine_ind_tap_sides_pixel`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/tap_probe.py#L268) — pixel-verified side assignment for inductor center taps |
| [`ocr_type_reconcile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L111) | `True` | 3A, 7 | [`reconcile_pre_wire_ocr_types`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L1252) & [`ocr_type_reconcile`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L803) — OCR-backed type reconciliation |

---

### Scale-Relative Parameters (`scale_params.json`)

Defined in [`backend/common/scale.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale.py) and parameterized declaratively by [`backend/common/scale_params.json`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale_params.json) (optional tuned overlay in [`backend/common/scale_params_tuned.json`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale_params_tuned.json), enabled via `RETROSCHEM_SCALE_TUNED=1`). Every scale-sensitive pixel or area literal $L$ in group $g$ with physical basis $b \in \{\text{stroke}, \text{symbol}, \text{text}\}$ evaluates via the power law:

$$v(L) = L \cdot \left(\frac{s_b}{s_{\text{ref},b}}\right)^{\alpha_g \cdot p}, \qquad p = \begin{cases} 1 & \text{if } \text{kind} = \texttt{px} \\ 2 & \text{if } \text{kind} = \texttt{area} \\ 0 & \text{if } \text{kind} \in \{\texttt{k}, \texttt{conf}, \texttt{ratio}, \texttt{color}, \texttt{flag}, \texttt{alpha}, \texttt{ref}\} \end{cases}$$

where reference basis scales measured across 31 native golden+check tiles are **`ref_stroke_w = 5.446 px`**, **`ref_symbol_px = 67.5 px`**, and **`ref_text_h = 36.0 px`** (all five group exponents `alpha_trace`, `alpha_ic`, `alpha_ic_text`, `alpha_ports`, `alpha_text_rm` default to `0.0` for bit-identical native stability while allowing scale-invariant sweeps via [`tools/tune_scale_params.py`](https://github.com/vofitserov/retroschem/blob/main/tools/tune_scale_params.py)).

| Group (`basis`) | Parameter | Default | Kind | Role / Call Site |
| :--- | :--- | :---: | :---: | :--- |
| **`symnorm`** (none) | `symbol_norm_enabled` / `target_px` / `min..max` / `deadband` | `False` / `52.5` / `0.5..2.5` / `0.35` | flag/ref/ratio | Working-image symbol-span normalization ([`compute_symbol_normalization`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L547)) |
| **`symnorm`** (none) | `nn_norm_enabled` / `target_px` / `min..max` / `deadband` | `False` / `52.5` / `0.5..2.5` / `0.15` | flag/ref/ratio | Detector-only symbol-span rescale ([`detect_scale_normalized`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/scale_norm.py#L182)) |
| **`symnorm`** (none) | `ocr_norm_enabled` / `target_px` / `lo_ratio` / `hi_ratio` / `min..max` | `True` / `38.0` / `0.8` / `99.0` / `0.5..2.5` | flag/ref/ratio | Second token-only upscaled OCR pass on tiny text ([`extract_ocr_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/extract.py#L1203)) |
| **`trace`** (`stroke`) | `trace_hairline_max_len` | `80` | `px` | Max length of 1px hairline text residue dropped on thick scans |
| **`trace`** (`stroke`) | `trace_min_run_floor` / `cap` / `k` | `10` / `16` / `3.6` | `px`/`px`/`k` | Morphological open length for H/V wire runs (`clamp(3.6·sw, 10, 16)`) |
| **`trace`** (`stroke`) | `trace_max_bus_floor` / `k` | `16` / `5.2` | `px`/`k` | Maximum wire bus thickness before classifying as bridge/dot |
| **`trace`** (`stroke`) | `trace_match_r_floor` / `k` | `12.0` / `4.5` | `px`/`k` | YOLO junction/crossing match radius (`max(12, 4.5·sw)`) |
| **`trace`** (`stroke`) | `trace_int_tol_floor` / `k` | `4.5` / `1.8` | `px`/`k` | H × V run intersection tolerance (`max(4.5, 1.8·sw)`) |
| **`trace`** (`stroke`) | `trace_step_out_bjt_floor` / `k` | `18` / `5.2` | `px`/`k` | Outward transistor pin seed step-out distance |
| **`trace`** (`stroke`) | `trace_step_out_floor` / `k` | `10` / `3.5` | `px`/`k` | Outward non-transistor pin seed step-out distance |
| **`conf`** (none) | `xing_c_conf_hi` / `xing_j_conf_lo` | `0.88` / `0.25` | `conf` | Rule 1: strong YOLO crossing vetoes faint image dot |
| **`conf`** (none) | `xing_c_conf_thick` | `0.75` | `conf` | Rule 2: max crossing conf allowing thick-dot override |
| **`conf`** (none) | `xing_j_conf_min` / `xing_j_margin` | `0.55` / `0.15` | `conf` | Rule 5: corroborated YOLO junction minimum conf & margin over crossing |
| **`ic`** (`symbol`) | `ic_min_box_w` / `ic_min_box_h` / `ic_perp_pad_cap` | `28` / `24` / `34` | `px` | IC frame-snap minimum dimensions & wall search pad cap |
| **`ic`** (`symbol`) | `ic_pin_dedupe_r` | `8.0` | `px` | Vision `ic_pin` keypoint deduplication radius |
| **`ic_text`** (`text`) | `ic_glyph_min_h..max_h` / `min_w..max_w` / `min_area` | `7..34` / `3..30` / `14` | `px`/`area` | Op-amp & DIP exterior/interior pin-digit glyph bounds |
| **`ports`** (`symbol`) | `ports_min_r_interior` / `ports_min_r_edge` | `9.0` / `8.5` | `px` | Minimum hollow terminal-circle radius (rejects letter bowls) |
| **`text_rm`** (`stroke`) | `text_rm_min_box_area` | `80` | `area` | Minimum contour area of IEC resistor / DIP wall protected from erasure |
| **`text_rm`** (`stroke`) | `text_rm_small_char_h` / `text_rm_tiny_overview_char_h` | `11.0` / `15.0` | `px` | Tiny-overview mode risky-box guard thresholds |
| **`text_rm`** (`stroke`) | `text_rm_neck_floor` / `text_rm_neck_k` | `7` / `3.0` | `px`/`k` | Narrow-neck morphological cut separating touching glyphs from wires |
| **`color`** (none) | `color_dcv_majority_frac` / `color_dark_ink_max` | `0.55` / `115` | `ratio`/`color` | Colored DC-voltage ink threshold & dark black ink preservation under highlighters |

---

### OCR Recall & Text Removal (`ocr_recall_tuned.json`)

Defined in [`OCRRecallConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/ocr_recall_config.py#L31) with production tuned overrides loaded automatically from [`backend/ocr/ocr_recall_tuned.json`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/ocr_recall_tuned.json):

| Parameter | Dataclass Default | Active Tuned Value | Effect |
| :--- | :---: | :---: | :--- |
| `yolo_text_conf_thresh` / `iou_thresh` | `0.22` / `0.45` | **`0.26`** / `0.45` | `YOLOv11n-Text` detection confidence & NMS IoU threshold |
| `yolo_text_include_prose` / `erase_prose_in_no_text_bin` | `True` / `True` | `True` / `True` | Detect & safely erase module titles/prose notes before wire tracing |
| `det_text_score` | `0.35` | **`0.24`** | General OCR detector acceptance floor |
| `native_eocr_min_score` | `0.35` | `0.35` | Minimum `electronics_ocr` CRNN CTC confidence for multi-char tokens |
| `single_char_min_score` / `single_char_eocr_min_score` | `0.72` / `0.72` | **`0.44`** / **`0.76`** | Acceptance thresholds for single-character tokens (`L`, `R`, `1..9`) |
| `bare_num_min_score` / `bare_num_eocr_min_score` | `0.48` / `0.65` | **`0.30`** / **`0.62`** | Acceptance thresholds for bare numeric values (`100`, `47`, `0.018`) |
| `enable_cc_residual_pass` | `False` | **`True`** | Enables Stage-2 residual connected-component glyph rescue pass |
| `cc_min_score` / `cc_min_score_single` | `0.76` / `0.82` | **`0.91`** / **`0.96`** | High-precision CRNN gates on residual CC proposals (multi-char / single-char) |
| `cc_min_wire_len` / `cc_max_proposals_per_tile` | `38` / `120` | `38` / `120` | Wire erasure length prior to CC scan & cap on proposals per tile |
| `cc_min_glyph_h..max_h` / `w` / `area` | `7..44` / `3..44` / `12..750` | `7..44` / `3..44` / `12..750` | Pixel geometry bounds for candidate residual glyph connected components |
| `text_remover_erase_safe_single_char` / `safe_cc_residual` | `True` / `True` | `True` / `True` | Permit erasing verified safe single-char and residual-CC text boxes |
| `text_remover_enable_narrow_neck_cut` | `True` | `True` | Sever narrow glyph-to-wire contact bridges instead of cutting wires |
| `text_remover_enable_pass2_cleanup` / `pass2_conf_thresh` | `True` / `0.28` | `True` / `0.28` | Re-scan `no_text_gray` for uncovered second-layer text |

---

### Switch & Rotary-Wafer Thresholds

Owned by [`backend/recognition/ports/switch_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py) and [`backend/recognition/ports/legacy_ports.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py):

| Parameter / Gate | Value / Formula | Function | Purpose |
| :--- | :--- | :--- | :--- |
| `min_conf` (NN class 26) | `0.28` | [`extract_nn_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L201) | Minimum `YOLOv11n-Pose` confidence for candidate `switch_pin` |
| `max_r` / `dedup_r` | `max(48, 0.75·sym_px)` / `max(16, 0.28·sym_px)` | [`extract_nn_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L201) | Maximum contact-circle radius & spatial deduplication radius |
| NN predicted-dir `wire_field` gate | `mean ≥ 68.0` and `near ≥ 42.0` (`0..255`) | [`_verify_switch_pin_exit_wire`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L138) | Accepts outward wire along predicted `(pin → exit)` direction |
| Confident-exit anti-jump guard | `exit_conf ≥ 0.55` and `mean < 40.0` | [`_verify_switch_pin_exit_wire`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L138) | Prevents jumping onto opposite internal slide bar when predicted exit is empty |
| Weak-exit fallback `wire_field` gate | `mean ≥ 100.0` and `near ≥ 60.0` | [`_verify_switch_pin_exit_wire`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L138) | Picks strongest verified cardinal exit only when `exit` keypoint was weak |
| Rotary 2D vs. 1D strip eigenvalue ratio | $\sqrt{\lambda_0 / \lambda_1} \ge 0.28$ | [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436) | Rejects collinear 1D board-edge pin strips (`PIN 14..19`) |
| Kåsa ring radius bounds & residual | `max(105, 1.45·sym_px) ≤ R ≤ max(280, 4.5·sym_px)`, `med_err ≤ 0.18·R` | [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436) | Validates genuine circular rotary wafer ring geometry |
| Rotary outward dot-product gate | $\hat{d} \cdot \hat{u} \ge -0.25$ | [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436) | Blocks inward-pointing wafer hub & wiper arrows |
| Rotary strong `wire_field` gate | `(mean ≥ 28 ∧ near ≥ 85)` or `(mean ≥ 75 ∧ near ≥ 45)` | [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436) | Verifies standard outward rotary wafer exit wire |
| Rotary short L-bend stub gate | `mean ≥ 16 ∧ near ≥ 40` + [`_has_short_outward_ink_stub`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L396) | [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436) | Accepts ~10px outward stub that immediately bends 90° (`S1_3`, `S1_4`) while keeping 0/9 spare-lug FPs |
| Cluster link radius | `max(150, 2.8·sym_px)` (`max(380, 6.0·sym_px)` same ring) | [`label_switch_pin_clusters`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L696) | Groups switch lugs under one RefDes (`S3_1..S3_5`, `S1_3/4/10`) |

---

### Wire-Field, Outline & Tracing Parameters

Owned by [`NeuralWireCostOptions`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L42), [`backend/recognition/wires/voronoi_kruskal.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py), and [`backend/recognition/wires/path_verifier.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py):

| Parameter | Default | Module / Symbol | Purpose |
| :--- | :---: | :--- | :--- |
| `tile_size` / `overlap` / `batch_size` | `640` / `96` / `1` | [`NeuralWireCostOptions`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L42) | Hann-blended sliding window geometry for `wire_field.onnx` |
| `nll_scale` ($\lambda_{\text{nll}}$) | `2.0` | [`_prob_to_cost`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L203) | Negative-log-likelihood slope mapping $P \to 1 + \lambda(-\ln P)$ |
| `bg_prob_thr` / `diag_prob_thr` | `0.06` / `0.35` | [`NeuralWireCostOptions`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py#L42) | Minimum neural probability to activate H/V or 45° diagonal cells |
| Active edge weight ceiling | `< 100.0` (`< 50.0` cell activation) | [`_build_two_layer_csr_graphs`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L228) | Prunes background non-wire space from sparse 2-layer CSR graphs |
| Pure-ink (`g_ink`) edge threshold | `ink_support ≥ 0.70` and `w ≤ 3.5` | [`_build_two_layer_csr_graphs`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L228) | Restricts Pass 1 strictly to continuous unbroken conductors |
| Layer-switch edge weights (`H ↔ V`) | `0.5` (dot), `3.0` (corner), `14.0` (low-ink), `∞` (crossing) | [`_build_two_layer_csr_graphs`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L228) | Topology enforcement separating bare 4-way crossings from dots/corners |
| Verified 45° diagonal gate | `cost_d < 4.0`, `ink_px ≥ 0.70`, outside crossings & text | [`_build_two_layer_csr_graphs`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py#L228) | Prevents diagonal leakage across parallel orthogonal buses |
| Seam blank-gap threshold | `≥ 2` transverse pixel lines `< 0.14` darkness | [`_seam_has_blank_raw_gap`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L151) | Detects real whitespace breaks across lattice cell borders |
| Collinear anchor / corner support | `≥ 62%` (OCR bridge) / `≥ 70%` (L-corner) | [`_has_collinear_wire_support`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py#L105) | Requires genuine collinear wire backing across gaps |

---

### Grid Placement & PathFinder A* Router (`_AStarConfig`)

Defined in [`_AStarConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/astar.py#L70):

| Parameter | Default | Units | Effect on Routed Schematic |
| :--- | :---: | :---: | :--- |
| `step` | `16` | `schematic_grid` | Discrete LTspice routing lattice pitch |
| `max_ripup_passes` | `3` | passes | Maximum PathFinder negotiated-congestion rip-up/reroute iterations |
| `bend_penalty` | `2.5` | cost units | Penalty per 90° turn (minimizes staircasing and visual clutter) |
| `crossing_penalty` | `4.5` | cost units | Penalty for crossing an orthogonal wire belonging to a foreign net |
| `corridor_weight` | `1.6` | cost / grid step | Attraction weight pulling routed wires along the original scan's wire corridors |
| `corridor_clamp` | `6` | grid steps | Upper clamp on [`CorridorDistanceField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/grid_index.py#L71) distance so detours around congested obstacles stay bounded |
| `congestion_base_penalty` | `80.0` | cost units | Steep cost for sharing a grid cell with another net during early PathFinder passes |
| `history_increment` | `12.0` | cost / pass | Cumulative history penalty added to congested cells after each rip-up iteration |
| `max_expansions_per_pair` | `35,000` | A* node pops | Per-pin-pair search budget preventing pathological runaway on huge sheets |

---

### Global Semantic OCR & Artifact-Guard Thresholds

Owned by [`backend/ocr/associate_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py) and [`backend/ocr/fuzzy_part.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/fuzzy_part.py):

| Parameter / Weight | Value | Symbol | Purpose |
| :--- | :---: | :--- | :--- |
| IC perimeter pin-digit guard | `span ≥ 90 px`, `dist ≤ 36 px`, `≥ 2` pin neighbors `≤ 42 px` | [`_detect_ic_pin_tokens`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L71) | Prevents IC pin numbers `10..44` from binding as passive values |
| Symbol-body `cc_residual` guard | `inter / e_area ≥ 0.45` or `inter / t_area ≥ 0.45` | [`_detect_symbol_body_cc_artifacts`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L134) | Rejects `cc_residual` hallucinations read off capacitor plates (`1P` on `C107`) or resistor zigzags |
| Same-family compatibility multipliers | `0.45` (`varres`↔`res`), `0.50–0.52` (`cap`↔`polcap`), `0.56` (`Q*`→BJT), `0.95` (`M*`/`J*`→BJT), `1.45` (`L*`↔`T*`) | [`_compatibility_weight`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L257) | Controls Hungarian cost preference across intra-family pairings |
| Crystal bare frequency threshold | `parsed_value ≥ 15,000 Hz`, weight `0.74` | [`_compatibility_weight`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L257) | Allows unitless `10.7M`/`455K` crystal labels without letting `1.5K` resistors hijack crystals |
| Fuzzy part-number edit weights | `SUB_CONFUSABLE = 0.35`, `EDGE_INDEL = 0.80`, `CLIPPED_PREFIX = 0.60`, `MARGIN = 0.50` | [`fuzzy_known_part_scored`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/fuzzy_part.py#L199) | Recovers vintage JIS/JEDEC part numbers (`2SC*`, `1S*`, `HA*`) under 1–2 glyph OCR confusions |

---

## Benchmarks, Promotion Gates & Regression Tests

Every model promotion and pipeline modification is validated against **seven benchmark suites** plus automated architectural tests. Baseline verified metrics on `main` (`YOLOv11n-Pose v9_01_switches` + [`_detect_symbol_body_cc_artifacts`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py#L134)):

| Benchmark / Suite | Script (GitHub) | Verified Baseline (`main`) | What It Measures |
| :--- | :--- | :--- | :--- |
| **Golden Eval (15 tiles: 12 circuit + 3 hard-neg across Pioneer/Yamaha/Toshiba)** | [`tests/tile_benchmark/validator.py`](https://github.com/vofitserov/retroschem/blob/main/tests/tile_benchmark/validator.py) | Composite **`0.9586`** · Comp F1 **`0.9818`** · Conn F1 **`0.9877`** · Value Acc **`0.9780`** · Hard-Neg FPs **`0`** · Auto-Num Violations **`0`** | Primary release-gate benchmark enforcing [`backend/vision_model/weights/registry.json`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/weights/registry.json) promotion gates (`min_conn_f1 ≥ 0.945`, `max_auto_number_violations = 0`) |
| **Eval20 Held-Out Tile Suite** | [`tools/eval_tiles.py`](https://github.com/vofitserov/retroschem/blob/main/tools/eval_tiles.py) | `comp_f1 = 0.9886` · `net_f1 = 0.8108` · `pin_net_f1 = 0.7016` · `tx = 1.0 / 1.0 / 1.0` · `ext_r = 1.0` · `ext_lbl = 0.9412` · `value = 0.8545` | Broad multi-brand tile generalization across components, nets, transistors, ports, and values |
| **Switch & Rotary-Wafer Benchmark** | [`tools/switch_bench.py`](https://github.com/vofitserov/retroschem/blob/main/tools/switch_bench.py) | **`39/58` (`67.2%`)** wired & routed · **`0/17`** unwired spare-lug FPs · **`21/24` (`87.5%`)** open-pin isolation | End-to-end verification of Rules A1 (isolation), A2 (wired-only), and A3 (anchoring & labeling) across slide switches, DIN sockets, and 12-pos rotary wafers |
| **External Port Benchmark** | [`tools/port_bench.py`](https://github.com/vofitserov/retroschem/blob/main/tools/port_bench.py) | **`42/50`** recall | Board-edge terminal posts, circled pin numbers/letters (`L`/`R`/`E`/`G`), and port labeling |
| **Coil & Transformer Benchmark** | [`tools/coil_bench.py`](https://github.com/vofitserov/retroschem/blob/main/tools/coil_bench.py) | **`0.9821`** strict F1 · **`100%`** orientation accuracy | Inductor tap probing, multi-tap spine recovery, and coupled magnetic core grouping |
| **Wire Audit & Shift-Invariance** | [`tools/wire_audit.py`](https://github.com/vofitserov/retroschem/blob/main/tools/wire_audit.py) | **`96.92%`** wired · `IntUnw = 72` · Shift-Invariance **`4/4 PASS`** | Sheet-wide pin connectivity audit and sub-tile coordinate shift stability |
| **Full Transistor Benchmark** | [`tools/transistor_bench.py`](https://github.com/vofitserov/retroschem/blob/main/tools/transistor_bench.py) | **`84/84` (`100%`)** recall · **`88.1%`** orientation · **`97.1%`** netOK | BJT/JFET/MOSFET detection, polarity verification, and 3-pin `(B, C, E)` net accuracy |
| **Unit, DAG & Pure-ONNX Boundary Suite** | [`tests/test_recognition_pipeline.py`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_pipeline.py), [`tests/test_recognition_wires.py`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_wires.py), [`tests/test_recognition_ports.py`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_ports.py), [`tests/test_api_service.py`](https://github.com/vofitserov/retroschem/blob/main/tests/test_api_service.py) | **`1,280+ passed, 0 failed`** (`pytest`) | Enforces acyclic package DAG across every subpackage, zero upward imports from `vision_model/`, zero deferred imports, coordinate frame math, verifier determinism, and SPICE/ERC round-trips |

---

## Appendix: System Diagrams & Code Reference

### Coarse End-to-End Pipeline Flowchart

High-level execution flow orchestrated by [`recognize_sheet_bgr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L850):

```mermaid
flowchart TD
    IN["Scanned Schematic"] --> S0["Stage 0: Tile Large Sheet"]

    subgraph LOCAL["Local Perception (Per Tile)"]
        S1["Stage 1: Clean Scan"]
        S2["Stage 2: Read & Remove Text"]
        S3["Stage 3A: Detect Components, ICs & Coils"]
        S4["Stage 4: Detect Wires & Outlines"]
        S1 --> S2 --> S3 --> S4
    end

    S0 --> LOCAL
    LOCAL --> STITCH["Stitch Sheet & Gate Switches (Stage 3B)"]

    subgraph GLOBAL["Global Solving (Full Sheet)"]
        S5["Stage 5: Trace Electrical Nets"]
        S6["Stage 6: Place & Route on CAD Grid"]
        S7["Stage 7: Assign Labels, Values & Models"]
        S8["Stage 8: Assemble Schematic & Exports"]
        S5 --> S6 --> S7 --> S8
    end

    STITCH --> GLOBAL
```

---

### Package Dependency DAG & Runtime Boundaries

To keep the codebase modular, fast to import, and free of circular dependencies, every subpackage follows a strict **Acyclic Directed Dependency Graph (DAG)** verified on every test run by [`test_recognition_stages_tiling_pipeline_obey_strict_dag`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_pipeline.py#L106), [`test_wires_package_has_expected_modules_and_strict_acyclic_dag`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_wires.py#L160), [`test_ports_package_acyclic_dag_and_forbidden_imports`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_ports.py#L64), [`test_ic_package_has_expected_modules_and_strict_acyclic_dag`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_ic.py#L113), [`test_layout_package_obeys_strict_dag_and_zero_deferred_imports`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_layout.py#L112), [`test_report_package_obeys_strict_dag_ast`](https://github.com/vofitserov/retroschem/blob/main/tests/test_recognition_report.py#L556), and [`test_vision_model_has_zero_upward_imports`](https://github.com/vofitserov/retroschem/blob/main/tests/test_api_service.py#L254):

```mermaid
flowchart LR
    API["backend/api/ & main.py"] --> PIPE["recognition/pipeline.py"]
    PIPE --> TILING["recognition/tiling/"]
    PIPE --> STAGES["recognition/stages/"]
    PIPE --> REPORT["recognition/report/"]
    TILING --> STAGES
    STAGES --> DOMAIN["Domain Subpackages: ic/ · coils/ · ports/ · verifiers/ · wires/ · layout/"]
    DOMAIN --> CORE["recognition/core/"]
    STAGES --> OCR["backend/ocr/"]
    STAGES --> VIS["backend/vision_model/ (Pure ONNX)"]
    OCR --> VIS
    OCR --> COMMON["backend/common/"]
    DOMAIN --> COMMON
    CORE --> COMMON
```

Key architectural invariants enforced by these tests:

- **Pure-ONNX runtime boundary ([`backend/vision_model`](https://github.com/vofitserov/retroschem/tree/main/backend/vision_model)):** No runtime module may import `torch`, `torchvision`, `ultralytics`, or `training`. Every model runs through the thread-safe `onnxruntime.InferenceSession` cache in [`get_or_create_session`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/onnx_runtime.py#L80).
- **Layered wire engine ([`backend/recognition/wires`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/wires)):** The 13 modules in `wires/` obey a strict 3-layer internal DAG with zero deferred imports — Layer 0 schema ([`backend/recognition/wires/schema.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py), [`backend/recognition/wires/profiles.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/profiles.py), [`backend/recognition/wires/repair.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/repair.py)), Layer 1 masks/probes/verifiers ([`backend/recognition/wires/body_masks.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py), [`backend/recognition/wires/hv_graph.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py), [`backend/recognition/wires/analytical_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/analytical_cost.py), [`backend/recognition/wires/terminal_seeding.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/terminal_seeding.py), [`backend/recognition/wires/path_verifier.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py), [`backend/recognition/wires/net_naming.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py)), and Layer 2 fusion/solvers ([`backend/recognition/wires/neural_outlines.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py), [`backend/recognition/wires/neural_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py), [`backend/recognition/wires/voronoi_kruskal.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py), [`backend/recognition/wires/tracer.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/tracer.py)).
- **Ports DAG ([`backend/recognition/ports`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/ports)):** [`backend/recognition/ports/switch_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py), [`backend/recognition/ports/legacy_ports.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py), and [`backend/recognition/ports/port_labels.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/port_labels.py) are leaf modules coordinated by [`backend/recognition/ports/nn_ports.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/nn_ports.py).
- **No upward imports:** Domain subpackages (`ic/`, `coils/`, `ports/`, `verifiers/`, `wires/`, `layout/`) never import from `stages/`, `tiling/`, `report/`, or [`pipeline.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py).

---

### Complete Module-to-Stage Reference Index

Organized by repository source tree so each directory prefix appears once:

- **[`backend/recognition/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition)**
  - [`pipeline.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py) *(Orchestrator)* — Unified Stages 0–8 entrypoints: [`recognize`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L903), [`recognize_sheet_bgr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/pipeline.py#L850)
  - **[`core/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/core)** *(Core contracts & frames)*
    - [`config.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py) — Immutable [`PipelineConfig`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L124), [`VerifierFlags`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/config.py#L103), `RETROSCHEM_*` env parsing
    - [`context.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py) — [`StageContext`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L74), timings, counters, [`DegradationEvent`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L24), [`StageDegradationError`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/context.py#L51)
    - [`frames.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py) — [`CoordFrames`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L150), [`TileFrame`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/frames.py#L29) (`orig_px` ↔ `work_px` ↔ `tile_px` ↔ `schematic_grid`)
    - [`types.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py) — Typed [`Element`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L520), [`Pin`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L173), [`Junction`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L241), [`IcInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L333), [`CoilInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L368), [`PolarityInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L409), [`LabelInfo`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/types.py#L462)
    - [`vector_graph.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py) — [`VectorGraph`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L139), [`VecSegment`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L16), [`AnnotatedTextToken`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/core/vector_graph.py#L235)
  - **[`tiling/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/tiling)** *(Stage 0)*
    - [`planner.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/planner.py) — Adaptive tile grid planning ([`plan_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/planner.py#L392))
    - [`perceive.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/perceive.py) — Parallel per-tile Stages 1–4 execution ([`perceive_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/perceive.py#L520))
    - [`stitch.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/stitch.py) — Sheet-wide tile fusion and seam rescue ([`stitch_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/tiling/stitch.py#L1289))
  - **[`stages/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/stages)** *(Stages 1–7 coordinators)*
    - [`s1_scan.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py) *(Stage 1)* — [`prepare_scan`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L756), [`preprocess_vintage_image`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L580), [`remove_halftone_stipple_bands`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s1_scan.py#L452), deskew
    - [`s2_ocr.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py) *(Stage 2)* — [`extract_text_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py#L576), [`heal_wire_intersections_across_mask`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s2_ocr.py#L506)
    - [`s3_components.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py) *(Stage 3A)* — [`extract_components_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s3_components.py#L343), pre-wire OCR reconciliation
    - [`fusion.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py) *(Stage 3A)* — Pose-to-element conversion and [`run_verifiers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/fusion.py#L697)
    - [`s4_outlines.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py) *(Stage 4)* — Tile outline extraction and [`stitch_sheet_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s4_outlines.py#L761)
    - [`s5_wires.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py) *(Stage 5)* — [`trace_wires`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s5_wires.py#L395), rail flags, orphan port pruning
    - [`s6_layout.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s6_layout.py) *(Stage 6)* — [`extract_line_layer`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s6_layout.py#L317), [`route_schematic_grid`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s6_layout.py#L261)
    - [`s7_values.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py) *(Stage 7)* — [`associate_sheet_ocr`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py#L991), [`label_circuit_from_layers`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/stages/s7_values.py#L920)
  - **[`verifiers/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/verifiers)** *(Stage 3A pixel polarity checks)*
    - [`diode.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/diode.py), [`polcap_plus.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polcap_plus.py), [`polarity_tta.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/polarity_tta.py), [`transistor_arrow.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_arrow.py), [`transistor_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/verifiers/transistor_pins.py) — Diode cathode bars, electrolytic `+` marks, BJT emitter arrows, TTA polarity, and 3-pin transistor roles
  - **[`ic/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/ic)** *(Stage 3A IC extraction)*
    - [`frame_snap.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/frame_snap.py), [`nn_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/nn_pins.py), [`hybrid_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/hybrid_pins.py), [`pin_ocr.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_ocr.py), [`pin_binding.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ic/pin_binding.py) — IC/op-amp frame snapping, hybrid perimeter leads, pin-number OCR & DIP sequence fitting, post-trace IC net binding
  - **[`coils/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/coils)** *(Stage 3A & 6 magnetics)*
    - [`grouping.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/grouping.py), [`tap_probe.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/tap_probe.py), [`extra_taps.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/extra_taps.py), [`layout.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/coils/layout.py) — Inductor tap probing, multi-tap spine recovery, core-bar detection, coupled transformer grouping & grid alignment
  - **[`ports/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/ports)** *(Stage 3B ports, switches & rotary wafers)*
    - [`nn_ports.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/nn_ports.py), [`switch_pins.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py), [`legacy_ports.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/legacy_ports.py), [`port_labels.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/port_labels.py) — Board-edge ports, circled letters (`L/R/E/G`), [`extract_nn_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L201), Kåsa rotary [`extract_circled_rotary_switch_pins`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L436), [`label_switch_pin_clusters`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/ports/switch_pins.py#L696)
  - **[`wires/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/wires)** *(Stages 4 & 5 wire tracing engine)*
    - [`schema.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py), [`profiles.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/profiles.py), [`repair.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/repair.py) — [`WireCostField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/schema.py#L96), per-class wire profiles, [`find_2d_stipple_dot_ids`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/repair.py#L67)
    - [`body_masks.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/body_masks.py), [`hv_graph.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/hv_graph.py), [`analytical_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/analytical_cost.py), [`neural_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_cost.py), [`neural_outlines.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py) — Body & Rule A1 open-pin masks, 5-rule crossing/junction classifier, hybrid soft-cost grid, wire-protected outline tracks ([`detect_neural_outlines`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/neural_outlines.py#L458))
    - [`terminal_seeding.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/terminal_seeding.py), [`voronoi_kruskal.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/voronoi_kruskal.py), [`path_verifier.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/path_verifier.py), [`net_naming.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/net_naming.py), [`tracer.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/wires/tracer.py) — Outward terminal seeding, 2-layer `(H, V)` CSR graph, Voronoi-Kruskal solver, 4-check path verifier, orthogonal segment naming
  - **[`layout/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/layout)** *(Stage 6 CAD placement & routing)*
    - [`placement.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/placement.py), [`pin_binding.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/pin_binding.py), [`grid_index.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/grid_index.py), [`astar.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/astar.py), [`router.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/router.py), [`planar.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/planar.py), [`cleanup.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/cleanup.py), [`labels.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/labels.py) — 16-unit placement & track snapping, [`CorridorDistanceField`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/layout/grid_index.py#L71), 3-pass PathFinder Steiner A*, strict planar connectivity, L/Z elbow collapse, smart net labels, zero-short audit
  - **[`report/`](https://github.com/vofitserov/retroschem/tree/main/backend/recognition/report)** *(Stage 8 output assembly & previews)*
    - [`schematic.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/schematic.py), [`modules.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/modules.py), [`previews.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/previews.py), [`overlay_draw.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/overlay_draw.py), [`catalog.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/catalog.py), [`meta.py`](https://github.com/vofitserov/retroschem/blob/main/backend/recognition/report/meta.py) — [`SchematicModel`](https://github.com/vofitserov/retroschem/blob/main/backend/models.py#L83) assembly, module clustering, diagnostic UI layers, compact SVG & telemetry metadata
- **[`backend/vision_model/`](https://github.com/vofitserov/retroschem/tree/main/backend/vision_model)** *(Pure-ONNX inference & multi-tile geometry)*
  - [`onnx_runtime.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/onnx_runtime.py), [`schema.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/schema.py), [`detector.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py), [`scale_norm.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/scale_norm.py) — Thread-safe ONNX session cache, extensible pose schema, [`VisionDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/detector.py#L309), optional scale-normalized inference
  - [`wire_field_infer.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/wire_field_infer.py) *(Stage 4)* — 6-channel `wire_field.onnx` tiled inference ([`WireFieldPredictor`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/wire_field_infer.py#L408))
  - [`tile_planner.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_planner.py), [`tile_geometry.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py), [`tile_stitcher.py`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py) *(Stage 0)* — [`estimate_symbol_scale_and_plan_tiles`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_planner.py#L517), [`compute_tile_windows`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_geometry.py#L430), [`suppress_crystal_cross_class_conflicts`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L158), [`detect_non_circuit_blocks`](https://github.com/vofitserov/retroschem/blob/main/backend/vision_model/tile_stitcher.py#L1091)
- **[`backend/ocr/`](https://github.com/vofitserov/retroschem/tree/main/backend/ocr)** *(Stages 2 & 7 native ONNX OCR & association)*
  - [`schematic_ocr_engine.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py), [`electronics_ocr.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/electronics_ocr.py), [`extract.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/extract.py), [`vertical_ocr.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/vertical_ocr.py), [`subscript_refdes.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/subscript_refdes.py), [`cc_residual.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/cc_residual.py) *(Stage 2)* — [`YoloTextDetector`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py#L673), [`SchematicOCREngine`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/schematic_ocr_engine.py#L928), 47-token CTC CRNN, dual-orientation vertical OCR, subscript RefDes alignment, residual glyph rescue
  - [`text_remover.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py), [`text_remover_masks.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover_masks.py) *(Stage 2)* — [`remove_text_from_schematic`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L1009), narrow-neck wire protection, [`verify_and_clean_residual_text_pass2`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/text_remover.py#L1179)
  - [`classify.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/classify.py), [`repair.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/repair.py), [`fuzzy_part.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/fuzzy_part.py), [`associate.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate.py), [`associate_cost.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_cost.py), [`associate_res.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/associate_res.py), [`large_sheet.py`](https://github.com/vofitserov/retroschem/blob/main/backend/ocr/large_sheet.py) *(Stage 7)* — Token classification, fuzzy vintage part repair, IC pin-digit & symbol-body `cc_residual` artifact guards, 5-pass global Hungarian assignment
- **[`backend/common/`](https://github.com/vofitserov/retroschem/tree/main/backend/common)** *(Shared scale, color, geometry & part catalog)*
  - [`scale.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale.py), [`scale_params.json`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale_params.json) — [`ScaleContext`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale.py#L287), [`ScaleParams`](https://github.com/vofitserov/retroschem/blob/main/backend/common/scale.py#L84), 62 scale-relative thresholds
  - [`color.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/color.py), [`geometry.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py), [`part_registry.py`](https://github.com/vofitserov/retroschem/blob/main/backend/common/part_registry.py) — Chromatic separation, [`UnionFind`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L32), [`stroke_width`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L177), [`auto_grid_scale`](https://github.com/vofitserov/retroschem/blob/main/backend/common/geometry.py#L153), vintage SPICE part registry
- **[`frontend/js/`](https://github.com/vofitserov/retroschem/tree/main/frontend/js)** *(Stage 8 interactive canvas alignment)*
  - [`symbols.js`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js), [`canvas.js`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js) — Scan-matched transistor circles ([`getTransistorCircle`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/symbols.js#L65)), single clean `ext_port` badges ([`netLabelPinSet`](https://github.com/vofitserov/retroschem/blob/main/frontend/js/canvas.js#L881))
