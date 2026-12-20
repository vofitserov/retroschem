# Gemini Layout Evaluation Report — `iter2_v7_and_algo2`

- **Tiles Evaluated:** 20/20 OK (IC/op-amp tiles: 12, errors: 0)
- **Iteration Delta vs `iter1_v7_and_algo1`:** **IMPROVED** (overall `+8.95`, IC pin `+23.08`, routing `+9.10`, total errors `-32`)

## Aggregate Scores

| Metric | Score (0-100) | Delta |
| --- | ---: | ---: |
| **Overall Layout** | **54.30** | +8.95 |
| Component Accuracy | 64.30 | +6.45 |
| IC Pin Accuracy | 54.50 | +23.08 |
| Wire Routing | 47.85 | +9.10 |
| Labeling | 57.50 | +5.05 |

## Error Breakdown

| Error Category | Count | Delta | Top Subtypes |
| --- | ---: | ---: | --- |
| Missing Components | 67 | -10 | `res` (37), `gnd` (6), `ind` (5), `varres` (5), `polcap` (4) |
| Wrong Components | 69 | -11 | `polcap->none` (7), `polcap->cap` (7), `ext_port->none` (5), `cap->none` (5), `varres->res` (4) |
| IC Pin Errors | 33 | -7 | `extra_pin` (10), `shorted_pins` (10), `bad_pin_position` (5), `wrong_pin_number` (4), `missing_pin` (4) |
| Wire Routing Errors | 98 | -4 | `missing_wire` (37), `short_circuit` (25), `dangling_stub` (23), `fake_ext_port_on_dot` (8), `bad_elbow` (4) |
| Label Errors | 156 | +0 | — |

## Top Recurring Failure Modes

- `label:mismatch` — **156** occurrences
- `wire:missing_wire` — **37** occurrences
- `missing:res` — **37** occurrences
- `wire:short_circuit` — **25** occurrences
- `wire:dangling_stub` — **23** occurrences
- `ic_pin:extra_pin` — **10** occurrences
- `ic_pin:shorted_pins` — **10** occurrences
- `wire:fake_ext_port_on_dot` — **8** occurrences
- `wrong:polcap->none` — **7** occurrences
- `wrong:polcap->cap` — **7** occurrences

## Prioritized Actionable Fixes (Next Iteration)

1. **[ALGORITHM] `graph_tracer`** (22 tiles): Retain border-to-border pass-through wires (such as the bus looping over Q101 and the two right-edge wires) even when they do not terminate on a component inside the tile, to support seamless multi-tile netlist stitching.
2. **[ALGORITHM] `ocr_annotator`** (17 tiles): Retain hyphenated transistor hFE rank suffixes (e.g. '-O' in '2SC1923-O') during semiconductor part-number normalization.
3. **[ALGORITHM] `external_ports`** (10 tiles): Detect component pins whose trace extends to the tile boundary (such as R104 pin 2 at the bottom edge) and assign them a border external port label (e.g. EXT_B2) rather than marking them unconnected.
4. **[MODEL] `crystal`** (4 tiles): Distinguish 2-pin quartz crystals from 3-pin ceramic crystal filters during classification/keypoint detection to prevent hallucinated GND pins that short to signal nets.
5. **[MODEL] `ic_pin`** (4 tiles): Reduce false-positive IC pin detections on unnumbered op-amp-in-box ICs like Q5 (hallucinated extra pins on left and right walls) and ensure bottom-wall GND pins are traced to ground rather than defaulted to NC.
6. **[MODEL] `cap`** (2 tiles): Add training examples of small tuning capacitors located tightly adjacent to IF transformer coils and dashed shield lines so the parallel capacitor across T1's secondary is detected.
7. **[MODEL] `transformer`** (2 tiles): Support tapped transformer windings (center-tap pin keypoints) so taps to R117 and c2 are extracted without disconnecting parallel tuning capacitors like c5.
8. **[ALGORITHM] `ic_pin`** (2 tiles): Support triangular multi-pin IC outlines (or shrink-wrapped polygons) during pin extraction and layout placement so rectangular IC bounding boxes do not swallow adjacent passives like C307 or duplicate sloped-edge pins onto the right wall.
9. **[MODEL] `varres_vs_res`** (2 tiles): Add hard-negative training examples of tile-clipped resistors near image borders to prevent partial horizontal resistors (R313, R314) from being misclassified as vertical potentiometers (varres).
10. **[MODEL] `resistor_and_bjt_detector`** (1 tiles): Improve dense-region recall for resistors overlapping printed text (R22 330 between CF02 and IC01) and BJT emitter-arrow classification (TR03 NPN vs PNP), while suppressing false-positive polcap detections on clipped border text.

## Per-Tile Results

| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `toshiba_sa500_val_007_ic` | toshiba | 15.00 | 15.00 | 0.00 | 20.00 | 15.00 | 2/6/1/5/8 |
| `pioneer_sx727_val_003` | pioneer | 25.00 | 35.00 | n/a | 20.00 | 30.00 | 0/4/0/3/3 |
| `yamaha_cr800_val_003_opamp` | yamaha | 30.00 | 42.00 | 15.00 | 28.00 | 30.00 | 13/7/5/5/13 |
| `pioneer_sx727_val_005` | pioneer | 30.00 | 50.00 | n/a | 25.00 | 20.00 | 0/2/0/4/5 |
| `yamaha_cr600_val_005_ic` | yamaha | 42.00 | 55.00 | 52.00 | 28.00 | 45.00 | 16/8/3/7/18 |
| `toshiba_sa400_val_004_ic` | toshiba | 44.00 | 48.00 | 38.00 | 40.00 | 52.00 | 3/5/4/6/6 |
| `pioneer_sx3700_val_004_ic` | pioneer | 48.00 | 55.00 | 58.00 | 32.00 | 65.00 | 1/1/3/5/1 |
| `yamaha_cr600_val_004` | yamaha | 48.00 | 62.00 | n/a | 38.00 | 45.00 | 10/3/0/5/14 |
| `yamaha_cr600_val_006` | yamaha | 48.00 | 58.00 | n/a | 42.00 | 45.00 | 8/8/0/5/16 |
| `toshiba_sa304_val_005` | toshiba | 56.00 | 68.00 | n/a | 52.00 | 48.00 | 2/7/0/6/13 |
| `toshiba_sa400_val_003_opamp` | toshiba | 57.00 | 68.00 | 52.00 | 50.00 | 58.00 | 2/3/3/5/7 |
| `pioneer_sx626_val_001_opamp_xtal` | pioneer | 64.00 | 92.00 | 55.00 | 50.00 | 86.00 | 1/0/3/6/2 |
| `pioneer_sx750_val_001_ic` | pioneer | 64.00 | 74.00 | 55.00 | 62.00 | 58.00 | 2/4/6/5/17 |
| `pioneer_sx626_val_002_opamp` | pioneer | 65.00 | 76.00 | 55.00 | 62.00 | 65.00 | 0/2/3/3/4 |
| `toshiba_sa725_val_007_xtal` | toshiba | 68.00 | 72.00 | n/a | 60.00 | 92.00 | 3/1/0/5/1 |
| `yamaha_cr620_val_003` | yamaha | 68.00 | 82.00 | n/a | 58.00 | 84.00 | 1/1/0/6/6 |
| `yamaha_cr1020_val_002_ic` | yamaha | 71.00 | 78.00 | 80.00 | 62.00 | 68.00 | 0/2/2/5/8 |
| `toshiba_sa500_val_001_opamp` | toshiba | 72.00 | 78.00 | 96.00 | 68.00 | 58.00 | 1/2/0/6/11 |
| `pioneer_sx3700_val_001_opamp` | pioneer | 78.00 | 78.00 | 98.00 | 72.00 | 90.00 | 2/3/0/4/2 |
| `toshiba_sa725_val_001_xtal` | toshiba | 93.00 | 100.00 | n/a | 88.00 | 96.00 | 0/0/0/2/1 |
