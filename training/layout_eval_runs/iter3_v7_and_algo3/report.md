# Gemini Layout Evaluation Report — `iter3_v7_and_algo3`

- **Tiles Evaluated:** 20/20 OK (IC/op-amp tiles: 11, errors: 0)
- **Iteration Delta vs `iter2_v7_and_algo2`:** **IMPROVED** (overall `+2.95`, IC pin `+15.95`, routing `+4.10`, total errors `-6`)

## Aggregate Scores

| Metric | Score (0-100) | Delta |
| --- | ---: | ---: |
| **Overall Layout** | **57.25** | +2.95 |
| Component Accuracy | 66.15 | +1.85 |
| IC Pin Accuracy | 70.45 | +15.95 |
| Wire Routing | 51.95 | +4.10 |
| Labeling | 58.50 | +1.00 |

## Error Breakdown

| Error Category | Count | Delta | Top Subtypes |
| --- | ---: | ---: | --- |
| Missing Components | 62 | -5 | `res` (33), `ind` (6), `gnd` (5), `varres` (5), `polcap` (5) |
| Wrong Components | 72 | +3 | `ext_port->none` (10), `polcap->cap` (8), `polcap->none` (6), `ind->none` (6), `varres->res` (5) |
| IC Pin Errors | 18 | -15 | `shorted_pins` (7), `extra_pin` (4), `wrong_pin_number` (3), `bad_pin_position` (2), `missing_pin` (2) |
| Wire Routing Errors | 96 | -2 | `missing_wire` (41), `short_circuit` (21), `dangling_stub` (19), `fake_ext_port_on_dot` (10), `bad_elbow` (4) |
| Label Errors | 169 | +13 | — |

## Top Recurring Failure Modes

- `label:mismatch` — **169** occurrences
- `wire:missing_wire` — **41** occurrences
- `missing:res` — **33** occurrences
- `wire:short_circuit` — **21** occurrences
- `wire:dangling_stub` — **19** occurrences
- `wrong:ext_port->none` — **10** occurrences
- `wire:fake_ext_port_on_dot` — **10** occurrences
- `wrong:polcap->cap` — **8** occurrences
- `ic_pin:shorted_pins` — **7** occurrences
- `wrong:polcap->none` — **6** occurrences

## Prioritized Actionable Fixes (Next Iteration)

1. **[ALGORITHM] `graph_tracer`** (20 tiles): Optionally track unattached border bus lines on the right margin for multi-tile stitching.
2. **[ALGORITHM] `ocr_annotator`** (15 tiles): Preserve raw ceramic filter unit strings alongside normalized values for auditability.
3. **[ALGORITHM] `external_ports`** (13 tiles): Consistently record ground-tied border exits like EXT_L2 in the net digest.
4. **[MODEL] `polcap`** (5 tiles): Add negative training examples from title/header text and tile margins to suppress floating false-positive polcap detections (c1) with zero connected wires
5. **[MODEL] `res`** (3 tiles): Improve resistor detector recall in dense text-overlaid regions so tightly printed resistors like R22 (330) next to IC walls and ceramic filters are not missed
6. **[MODEL] `cap`** (3 tiles): Improve capacitor orientation prediction so vertical shunt capacitors like C2 are not rotated 90 degrees, which breaks parallel LC tank routing.
7. **[MODEL] `ic_pin`** (3 tiles): Refine IC pin keypoint detection and NMS on rectangular amplifier symbols like Q5 (HA120) so a single lower-left pin near voltage text ('1.5V') is not split into two duplicate unconnected pins (pins 4 and 6).
8. **[ALGORITHM] `ic_pin`** (3 tiles): Cross-check detected IC pin counts against known package/part-number pinouts (e.g. TA7061AP = 7 pins) and disallow ungrounded single-pin NETxxx stubs when adjacent component pins (C75/c15) lie within snap distance.
9. **[MODEL] `transformer`** (2 tiles): Add center-tapped transformer/IF-coil keypoint support so tapped windings (like both halves of T103) preserve center-tap nets to R117 and the stippled trace to c2.
10. **[MODEL] `crystal`** (2 tiles): Augment 3-pin ceramic filter (crystal) training examples with crowded surrounding text/red voltage callouts (such as CF103 flanked by red '8.0'/'0.3' annotations) so CF103 is not missed and its pins are not bridged into a short.

## Per-Tile Results

| Tile ID | Brand | Overall | Comp | IC Pin | Routing | Label | Errors (M/W/IC/Wire/Lbl) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `toshiba_sa500_val_007_ic` | toshiba | 10.00 | 10.00 | n/a | 12.00 | 5.00 | 3/9/0/5/8 |
| `pioneer_sx727_val_003` | pioneer | 30.00 | 42.00 | n/a | 22.00 | 40.00 | 0/4/0/4/2 |
| `pioneer_sx727_val_005` | pioneer | 32.00 | 55.00 | n/a | 20.00 | 20.00 | 0/2/0/3/6 |
| `yamaha_cr800_val_003_opamp` | yamaha | 43.00 | 54.00 | 35.00 | 42.00 | 28.00 | 10/7/5/5/15 |
| `yamaha_cr600_val_005_ic` | yamaha | 46.00 | 52.00 | 68.00 | 35.00 | 42.00 | 15/6/3/7/19 |
| `pioneer_sx3700_val_004_ic` | pioneer | 48.00 | 65.00 | 96.00 | 38.00 | 65.00 | 1/0/0/4/1 |
| `yamaha_cr600_val_006` | yamaha | 48.00 | 55.00 | n/a | 45.00 | 42.00 | 7/10/0/6/21 |
| `yamaha_cr600_val_004` | yamaha | 56.00 | 64.00 | n/a | 56.00 | 48.00 | 10/3/0/5/19 |
| `toshiba_sa400_val_003_opamp` | toshiba | 57.00 | 66.00 | 38.00 | 58.00 | 65.00 | 2/3/2/5/6 |
| `toshiba_sa400_val_004_ic` | toshiba | 60.00 | 62.00 | 80.00 | 52.00 | 66.00 | 4/4/1/6/6 |
| `toshiba_sa304_val_005` | toshiba | 60.00 | 72.00 | n/a | 56.00 | 54.00 | 2/6/0/7/21 |
| `pioneer_sx750_val_001_ic` | pioneer | 62.00 | 76.00 | 55.00 | 58.00 | 58.00 | 2/4/3/5/14 |
| `toshiba_sa500_val_001_opamp` | toshiba | 66.00 | 74.00 | 72.00 | 58.00 | 68.00 | 1/3/1/6/9 |
| `toshiba_sa725_val_007_xtal` | toshiba | 68.00 | 78.00 | n/a | 58.00 | 88.00 | 2/0/0/5/2 |
| `yamaha_cr1020_val_002_ic` | yamaha | 73.00 | 78.00 | 95.00 | 68.00 | 62.00 | 0/3/0/6/8 |
| `yamaha_cr620_val_003` | yamaha | 75.00 | 82.00 | n/a | 66.00 | 83.00 | 1/2/0/7/6 |
| `pioneer_sx626_val_001_opamp_xtal` | pioneer | 75.00 | 88.00 | 68.00 | 66.00 | 92.00 | 0/2/2/4/2 |
| `toshiba_sa725_val_001_xtal` | toshiba | 78.00 | 80.00 | n/a | 78.00 | 76.00 | 0/0/0/0/0 |
| `pioneer_sx626_val_002_opamp` | pioneer | 78.00 | 90.00 | 72.00 | 75.00 | 78.00 | 0/1/1/2/2 |
| `pioneer_sx3700_val_001_opamp` | pioneer | 80.00 | 80.00 | 96.00 | 76.00 | 90.00 | 2/3/0/4/2 |
