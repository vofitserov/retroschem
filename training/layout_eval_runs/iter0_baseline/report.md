# Gemini Layout Evaluation Report — `iter0_baseline`

- **Tiles Evaluated:** 20/20 OK (IC/op-amp tiles: 13, errors: 0)

## Aggregate Scores

| Metric | Score (0-100) | Delta |
| --- | ---: | ---: |
| **Overall Layout** | **40.85** | — |
| Component Accuracy | 52.65 | — |
| IC Pin Accuracy | 34.08 | — |
| Wire Routing | 33.95 | — |
| Labeling | 43.35 | — |

## Error Breakdown

| Error Category | Count | Delta | Top Subtypes |
| --- | ---: | ---: | --- |
| Missing Components | 84 | — | `res` (34), `gnd` (10), `diode` (7), `crystal` (6), `ind` (6) |
| Wrong Components | 94 | — | `ext_port->none` (30), `polcap->none` (7), `polcap->cap` (6), `opamp->crystal` (5), `varres->res` (4) |
| IC Pin Errors | 30 | — | `missing_pin` (8), `shorted_pins` (8), `extra_pin` (6), `bad_pin_position` (6), `wrong_pin_number` (2) |
| Wire Routing Errors | 107 | — | `short_circuit` (37), `missing_wire` (29), `dangling_stub` (22), `fake_ext_port_on_dot` (16), `bad_elbow` (3) |
| Label Errors | 183 | — | — |

## Top Recurring Failure Modes

- `label:mismatch` — **183** occurrences
- `wire:short_circuit` — **37** occurrences
- `missing:res` — **34** occurrences
- `wrong:ext_port->none` — **30** occurrences
- `wire:missing_wire` — **29** occurrences
- `wire:dangling_stub` — **22** occurrences
- `wire:fake_ext_port_on_dot` — **16** occurrences
- `missing:gnd` — **10** occurrences
- `ic_pin:missing_pin` — **8** occurrences
- `ic_pin:shorted_pins` — **8** occurrences

## Prioritized Actionable Fixes (Next Iteration)

1. **[ALGORITHM] `graph_tracer`** (21 tiles): Improve wire-to-pin snapping near transistor emitters and T-junctions so R105.1 reliably connects to the Q101 emitter/C103 node (N002) instead of remaining an unconnected pin.
2. **[ALGORITHM] `ocr_annotator`** (18 tiles): Expand search radius and association logic for prominent header labels above transistors (Q101 2SC1923-O) and filter/resistor labels (R101 1K, Z101 10.7MM) instead of falling back to default placeholders like Q1/2N2222 or R5/10k.
3. **[ALGORITHM] `external_ports`** (17 tiles): Detect wires terminating at the bottom tile border (such as R104.2) and assign proper border external ports rather than leaving component pins unconnected.
4. **[MODEL] `crystal`** (7 tiles): Add 3-pin ceramic crystal filter symbols (e.g. Z101 10.7MM with two top terminals and a bottom ground terminal) to the detector training set so they are not misclassified as 2-pin polarized capacitors.
5. **[ALGORITHM] `ic_pin`** (3 tiles): Extract all perimeter pins for boxed triangle ICs like Q5 (HA1201) rather than collapsing them to a fixed 3-pin op-amp template.
6. **[MODEL] `ic`** (3 tiles): Augment component detector training data with tall multi-pin display tubes / VFDs (such as V1:AAV-009) so large non-DIP blocks are detected instead of dropped.
7. **[MODEL] `transformer`** (2 tiles): Add training samples of vintage shielded IF transformers (T302, T303) with dashed shield enclosures and parallel tuning capacitors so they are not missed or traced as green wire grids.
8. **[MODEL] `opamp`** (2 tiles): Add training examples of large vintage multi-pin triangular IC/op-amp blocks with numbered pin circles along slanted walls (e.g., TR-7046P) so the detector captures the IC instead of letting the wire tracer turn its outline into wires.
9. **[MODEL] `res`** (1 tiles): Improve resistor detection recall in dense regions where RefDes/value text overlaps the zigzag body (e.g., R22/330), and suppress false-positive polcap detections in isolated border/text regions.
10. **[MODEL] `npn`** (1 tiles): Strengthen emitter-arrow orientation discrimination between NPN and PNP BJT symbols (TR03 was misclassified as PNP despite matching TR04's NPN symbol).

## Per-Tile Results

| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `toshiba_sa500_val_007_ic` | toshiba | 10.00 | 5.00 | 0.00 | 15.00 | 5.00 | 2/5/1/5/6 |
| `yamaha_cr800_val_003_opamp` | yamaha | 12.00 | 18.00 | 10.00 | 5.00 | 5.00 | 20/5/3/4/7 |
| `toshiba_sa400_val_004_ic` | toshiba | 18.00 | 30.00 | 0.00 | 15.00 | 25.00 | 5/5/2/4/8 |
| `pioneer_sx727_val_005` | pioneer | 22.00 | 35.00 | n/a | 18.00 | 15.00 | 0/5/0/5/7 |
| `toshiba_sa400_val_003_opamp` | toshiba | 24.00 | 42.00 | 0.00 | 15.00 | 45.00 | 3/3/2/4/8 |
| `pioneer_sx727_val_003` | pioneer | 28.00 | 38.00 | n/a | 22.00 | 20.00 | 0/4/0/4/5 |
| `pioneer_sx626_val_002_opamp` | pioneer | 33.00 | 48.00 | 22.00 | 28.00 | 32.00 | 2/5/2/6/8 |
| `yamaha_cr600_val_004` | yamaha | 38.00 | 58.00 | n/a | 28.00 | 42.00 | 9/5/0/6/18 |
| `pioneer_sx3700_val_004_ic` | pioneer | 42.00 | 55.00 | 72.00 | 22.00 | 55.00 | 1/2/1/5/4 |
| `yamaha_cr600_val_005_ic` | yamaha | 42.00 | 52.00 | 55.00 | 28.00 | 48.00 | 14/6/3/6/18 |
| `yamaha_cr600_val_006` | yamaha | 44.00 | 55.00 | n/a | 38.00 | 35.00 | 10/6/0/5/17 |
| `toshiba_sa304_val_005` | toshiba | 46.00 | 54.00 | 0.00 | 45.00 | 38.00 | 4/9/1/7/18 |
| `pioneer_sx626_val_001_opamp_xtal` | pioneer | 48.00 | 68.00 | 45.00 | 38.00 | 68.00 | 1/7/3/6/4 |
| `yamaha_cr1020_val_002_ic` | yamaha | 48.00 | 58.00 | 50.00 | 42.00 | 52.00 | 3/3/2/5/8 |
| `pioneer_sx750_val_001_ic` | pioneer | 52.00 | 64.00 | 35.00 | 48.00 | 52.00 | 3/10/6/5/17 |
| `toshiba_sa725_val_007_xtal` | toshiba | 56.00 | 64.00 | n/a | 48.00 | 82.00 | 3/1/0/7/2 |
| `yamaha_cr620_val_003` | yamaha | 56.00 | 85.00 | n/a | 42.00 | 65.00 | 0/6/0/10/8 |
| `toshiba_sa725_val_001_xtal` | toshiba | 62.00 | 72.00 | n/a | 58.00 | 55.00 | 1/1/0/4/3 |
| `toshiba_sa500_val_001_opamp` | toshiba | 62.00 | 74.00 | 72.00 | 58.00 | 48.00 | 1/3/2/4/11 |
| `pioneer_sx3700_val_001_opamp` | pioneer | 74.00 | 78.00 | 82.00 | 66.00 | 80.00 | 2/3/2/5/6 |
