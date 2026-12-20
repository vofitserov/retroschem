# Gemini Layout Evaluation Report — `iter1_v7_and_algo1`

- **Tiles Evaluated:** 20/20 OK (IC/op-amp tiles: 12, errors: 0)
- **Iteration Delta vs `iter0_baseline`:** **IMPROVED** (overall `+4.50`, IC pin `-2.66`, routing `+4.80`, total errors `-43`)

## Aggregate Scores

| Metric | Score (0-100) | Delta |
| --- | ---: | ---: |
| **Overall Layout** | **45.35** | +4.50 |
| Component Accuracy | 57.85 | +5.20 |
| IC Pin Accuracy | 31.42 | -2.66 |
| Wire Routing | 38.75 | +4.80 |
| Labeling | 52.45 | +9.10 |

## Error Breakdown

| Error Category | Count | Delta | Top Subtypes |
| --- | ---: | ---: | --- |
| Missing Components | 77 | -7 | `res` (34), `gnd` (6), `polcap` (6), `diode` (6), `varres` (5) |
| Wrong Components | 80 | -14 | `ext_port->none` (11), `cap->none` (7), `polcap->none` (7), `polcap->cap` (6), `res->none` (5) |
| IC Pin Errors | 40 | +10 | `missing_pin` (14), `wrong_pin_number` (11), `bad_pin_position` (6), `shorted_pins` (5), `extra_pin` (4) |
| Wire Routing Errors | 102 | -5 | `missing_wire` (30), `short_circuit` (29), `dangling_stub` (24), `fake_ext_port_on_dot` (16), `bad_elbow` (3) |
| Label Errors | 156 | -27 | — |

## Top Recurring Failure Modes

- `label:mismatch` — **156** occurrences
- `missing:res` — **34** occurrences
- `wire:missing_wire` — **30** occurrences
- `wire:short_circuit` — **29** occurrences
- `wire:dangling_stub` — **24** occurrences
- `wire:fake_ext_port_on_dot` — **16** occurrences
- `ic_pin:missing_pin` — **14** occurrences
- `ic_pin:wrong_pin_number` — **11** occurrences
- `wrong:ext_port->none` — **11** occurrences
- `wrong:cap->none` — **7** occurrences

## Prioritized Actionable Fixes (Next Iteration)

1. **[ALGORITHM] `graph_tracer`** (21 tiles): Fix 3-pin crystal pin-anchoring and ground-symbol association so Z101 pin 1 traces left to R101.1/EXT_L1 instead of erroneously snapping to GND.
2. **[ALGORITHM] `external_ports`** (16 tiles): Promote border-exiting component leads such as R104.2 to bottom-edge external ports and sanitize auto-generated port labels to prevent spurious names like PIN_51.
3. **[ALGORITHM] `ocr_annotator`** (15 tiles): Improve spatial association for RefDes/value tokens on coils (L05/L07 560u), ceramic filters (CF02), transistors (TR03/TR04), and IC headers (IC01/TA7060), and prevent merging adjacent component text ('390' + '0.01' -> '1.39n').
4. **[MODEL] `ic_pin`** (6 tiles): Retrain/augment the op-amp pin keypoint and pin-number OCR stage for 5-pin vintage IF amplifier triangles (like TA7060) so left-wall input pins (1, 2) are detected and pin numbers are read from inside the triangle walls instead of falling back to generic 3-pin op-amp numbering.
5. **[MODEL] `crystal`** (2 tiles): Add 3-pin ceramic filter symbols (e.g., 10.7MM) as hard negatives for the cap class so the parallel plates of a crystal symbol do not trigger duplicate capacitor detections.
6. **[MODEL] `cap`** (2 tiles): Improve capacitor detector recall on small vertical parallel tuning capacitors enclosed inside dashed IF-transformer shield boxes (missed cap across T1 secondary).
7. **[MODEL] `transformer`** (2 tiles): Support center-tapped transformer windings (5-pin/6-pin keypoints) so center-tap connections like R117 on c7 primary and the stippled tap on T1 secondary are wired accurately without disconnecting parallel tuning caps.
8. **[MODEL] `component_detector`** (2 tiles): Add hard-negative training examples for circular connector terminals, dashed shield lines, and text blocks to eliminate false-positive crystal, PNP, and voltage-source detections, and distinguish pilot lamps/fuses from inductors.
9. **[ALGORITHM] `component_nms`** (1 tiles): Apply cross-class NMS or containment suppression to discard cap detections overlapping 3-pin crystal filter bounding boxes, eliminating false-positive c2 on Z101.
10. **[MODEL] `res`** (1 tiles): Improve resistor detection in dense text-overlapped regions so R22 (330) adjacent to CF02 and IC01 is not missed, and suppress false-positive polcap detections (c1) near tile borders with no connected wires.

## Per-Tile Results

| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `toshiba_sa500_val_007_ic` | toshiba | 12.00 | 12.00 | n/a | 15.00 | 10.00 | 3/9/0/4/10 |
| `yamaha_cr800_val_003_opamp` | yamaha | 15.00 | 25.00 | 15.00 | 8.00 | 10.00 | 18/5/4/4/7 |
| `toshiba_sa400_val_004_ic` | toshiba | 20.00 | 35.00 | 0.00 | 15.00 | 40.00 | 5/3/2/5/7 |
| `pioneer_sx727_val_003` | pioneer | 25.00 | 35.00 | n/a | 18.00 | 30.00 | 0/4/0/4/2 |
| `toshiba_sa400_val_003_opamp` | toshiba | 28.00 | 45.00 | 0.00 | 20.00 | 55.00 | 2/5/2/4/6 |
| `pioneer_sx727_val_005` | pioneer | 35.00 | 38.00 | n/a | 32.00 | 30.00 | 0/3/0/3/3 |
| `yamaha_cr600_val_005_ic` | yamaha | 38.00 | 52.00 | 20.00 | 30.00 | 48.00 | 17/5/4/6/18 |
| `pioneer_sx750_val_001_ic` | pioneer | 42.00 | 62.00 | 25.00 | 35.00 | 48.00 | 1/8/5/5/15 |
| `yamaha_cr600_val_004` | yamaha | 46.00 | 58.00 | n/a | 40.00 | 45.00 | 10/5/0/5/13 |
| `toshiba_sa500_val_001_opamp` | toshiba | 48.00 | 72.00 | 22.00 | 44.00 | 48.00 | 1/3/5/4/11 |
| `yamaha_cr600_val_006` | yamaha | 48.00 | 54.00 | n/a | 42.00 | 48.00 | 9/9/0/5/17 |
| `pioneer_sx626_val_001_opamp_xtal` | pioneer | 52.00 | 86.00 | 45.00 | 32.00 | 68.00 | 0/2/4/9/4 |
| `pioneer_sx3700_val_004_ic` | pioneer | 52.00 | 58.00 | 100.00 | 38.00 | 62.00 | 1/1/0/5/3 |
| `toshiba_sa304_val_005` | toshiba | 52.00 | 58.00 | 0.00 | 52.00 | 48.00 | 2/8/2/8/14 |
| `pioneer_sx626_val_002_opamp` | pioneer | 54.00 | 78.00 | 45.00 | 48.00 | 45.00 | 0/2/2/5/7 |
| `yamaha_cr1020_val_002_ic` | yamaha | 64.00 | 76.00 | 35.00 | 62.00 | 68.00 | 1/3/6/7/8 |
| `yamaha_cr620_val_003` | yamaha | 66.00 | 76.00 | n/a | 58.00 | 78.00 | 2/1/0/5/6 |
| `pioneer_sx3700_val_001_opamp` | pioneer | 68.00 | 78.00 | 70.00 | 60.00 | 86.00 | 2/3/4/5/2 |
| `toshiba_sa725_val_007_xtal` | toshiba | 70.00 | 75.00 | n/a | 62.00 | 92.00 | 3/0/0/6/1 |
| `toshiba_sa725_val_001_xtal` | toshiba | 72.00 | 84.00 | n/a | 64.00 | 90.00 | 0/1/0/3/2 |
