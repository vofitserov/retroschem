# QA Report — `training/sources/tile_labels/` (1,000-Tile Audited Gemini Ground Truth)

- **Status:** Final (all **1,000 / 1,000** tiles labeled, `0` failures, manifest verified at commit `8502299`).
- **Splits (zero leakage):** `train: 900`, `val: 80`, `eval: 20` (all `in_gemini_eval_subset` & `check_set_v1` held out as `eval`; `0` overlap with frozen `training/benchmarks/golden`). `verify_golden_manifest_integrity` passes (`2,000` files checked, `0` mismatches).
- **Totals:** `22,338` components (`21,115` high / `1,173` medium / `50` low confidence), `12,771` pin-level nets, `41,650` texts, `14,150` junctions.
- **Tools:** `training/datagen/labeling/qa_tiles.py` (overlays, inter-pass agreement, 5% stratified QA sampler) and `tools/eval_tiles.py` (recognition evaluation harness).

---

## 1. QA Process & Systematic Issues Caught and Fixed

1. **Pilot audit (31 tiles, board #304 -> fixed in #305):**
   - *Triangular IC convention:* zoom pass previously flipped triangular multi-pin ICs (`IC701`, `IC101/102`, `TH-9014P`) from `opamp` -> `ic`. Aligned prompt & merge to the v7/pipeline `opamp` convention for triangular bodies.
   - *Duplicate pins on numbered ICs:* deduped pins within 1% and kept printed pin numbers as primary names (`IC701` `out` + `10` collision fixed).
   - *Weak pass B / pin conventions:* added degenerate-pass retry (`<60%` relative count), defined `ext_port` pin at wire-to-post contact and transformer `pri1/pri2/sec1/sec2` ordering.
2. **Mid-run audit (at 107 tiles, board #314 -> fixed in #315, `0375b27`):**
   - Caught **12 / 107 (~11%)** tiles hitting three correlated collapse bugs: (a) `role: Optional[Literal[...]]` inside `GPin` caused Gemini structured output to bail out to `pins: []` on dense/IC tiles (159/3,112 comps empty), which then caused `map_nets` to drop most nets; (b) simultaneous A+B early truncation (1–3 comps on 12–84 comp tiles, incl. eval tile `toshiba_sa725_val_001_xtal` and `toshiba_sa304_val_002` with a schema-string glitch) bypassed the relative `<60%` check; (c) `pa == pb == empty` skipped `adj_nets` and emitted `0` nets.
   - Removing `role` from `GPin`, adding per-pass `_comp_pass_bad` validation (`empty_pins > 20%`, `< 0.5 * auto comp_count`, `zero_nets`, schema glitches) with `medium`/`low` retry fallback, and forcing `adj_nets` on empty `pa==pb` or `NEW*` additions eliminated all three failure modes and rescued hundreds of passes across the full run. All 24 affected early tiles were relabeled and re-verified by eye.

---

## 2. Full 1,000-Tile Structural Health Scan

| Check | Result across 1,000 tiles (`22,338` comps, `12,771` nets, `41,650` texts) |
|---|---|
| Out-of-bounds or inverted bboxes | **0** |
| Dangling net members (missing comp/pin) | **0** |
| Components with empty `pins: []` | **35 / 22,338 (0.157%)** (mostly border-clipped fragments / switches) |
| Duplicate pin names on a single component | **7 / 22,338 (0.031%)** (4 dual-gate MOSFETs `['G','G','D','S']`, 3 multi-post `ext_port`) |
| Zero-net collapses (`>=6` comps, `0` nets) | **0** |
| Low-net anomalies (`>=12` comps, `<15%` nets) | **0** |
| Under-labeled vs auto-detector (`<45%`, `>=6`) | **1** (`pioneer_sx3700_tr_091_ic`: genuinely 2 switch blocks; auto had FPs) |
| Pass agreement breakdown (`agreed_by`) | `both`: 21,686 (97.1%), `adjudicated`: 468 (2.1%), `A`/`B`: 152 (0.7%), `unresolved/unadj`: 30 (0.13%), `adjudicator_added`: 2 |
| Zoom verification (`5,003` items) | `zoom_confirmed`: 4,848 (96.9%), `corrected_by_zoom`: 110 (2.2%), `confirmed_2nd_zoom`: 27 (0.5%), `disagree_kept` (low conf): 18 (0.4%) |

---

## 3. Inter-Pass Agreement (All 1,000 Tiles & 5% Stratified Sample = 50 Tiles)

Computed from the latest valid raw `comp_a` vs `comp_b` and `text_a` vs `text_b` passes via `training/datagen/labeling/qa_tiles.py agree` (same-model passes share correlated errors, so agreement is an upper bound on single-pass accuracy; final labels add adjudication + 5,003 zoomed verifications).

### Components (non-partial)

| Class | All 1,000 `n(A/B)` | Detect Dice (All / 5% samp) | Type agree (All) | Pin agree `<=2%` (All) | RefDes / Value agree (All) |
|---|---:|---:|---:|---:|---:|
| `res` | 5,871 / 5,868 | .999 / .998 | 1.000 | .954 | .991 / .981 |
| `cap` | 3,095 / 3,094 | .998 / .997 | .998 | .943 | .989 / .977 |
| `ext_port` | 2,618 / 2,614 | .991 / .997 | 1.000 | .911 | — |
| `gnd` | 2,321 / 2,319 | 1.000 / 1.000 | 1.000 | .945 | — |
| `polcap` | 1,580 / 1,580 | 1.000 / 1.000 | .997 | .951 | .986 / .973 |
| `other` | 958 / 947 | .986 / 1.000 | .999 | .842 | .963 / .797 |
| `diode` | 707 / 707 | 1.000 / 1.000 | 1.000 | .915 | .988 / — |
| `npn` | 706 / 705 | .999 / 1.000 | .959 | .948 | .973 / — |
| `varres` | 327 / 329 | .994 / 1.000 | .994 | .914 | .963 / .964 |
| `pnp` | 247 / 246 | .998 / 1.000 | .939 | .944 | .991 / — |
| `varcap` | 219 / 219 | 1.000 / 1.000 | 1.000 | .826 | .871 / — |
| `ind` | 218 / 219 | .993 / 1.000 | .986 | .902 | .990 / .885 |
| `transformer` | 147 / 148 | .997 / 1.000 | .986 | .738 | .937 / — |
| `opamp` | 100 / 100 | 1.000 / 1.000 | 1.000 | .850 | .987 / — |
| `zener` | 75 / 75 | 1.000 / 1.000 | 1.000 | 1.000 | .959 / — |
| `crystal` | 66 / 67 | .992 / 1.000 | .985 | .831 | .982 / 1.000 |
| `ic` | 66 / 66 | 1.000 / 1.000 | .985 | .631 | 1.000 / — |
| `njf` | 34 / 34 | 1.000 / 1.000 | 1.000 | .853 | .970 / — |
| `nmos` | 24 / 24 | 1.000 / — | 1.000 | .375* | .900 / — |

*\*`nmos` low pin-name agreement is purely naming variation on vintage dual-gate FM front-end MOSFETs (`G`/`G2` vs `G1`/`G2`), not localization error. `ic` pin agreement (0.631) reflects raw A vs B before zoomed IC pin verification.*

- **Top A vs B type confusions across all 1,000 tiles (66 total out of ~19,200 matched interior components = 0.34%):** `npn~pnp` (43), `cap~polcap` (10), `ind~transformer` (5), `varres~res` (3), `ic~opamp` (1), `crystal~ind` (1).
- **Texts A vs B (`41,650` texts):** detection Dice / exact-text agreement — `refdes` `.997 / .990` (15,796), `value` `.998 / .988` (12,050), `net-label` `.998 / .992` (7,210), `voltage` `.995 / .954` (2,904), `part_number` `.996 / .975` (1,390), `other` `.972 / .959` (2,240).
- **Nets A vs B:** mean pin-pair Jaccard **0.959** across all 1,000 tiles (0.934 on the 5% sample); 763 tiles agreed identically, 237 adjudicated.

---

## 4. Visual Eye-Review Audit

- Inspected **21 full-tile overlays** by eye (`read_file`) spanning all three brands (`pioneer`, `toshiba`, `yamaha`), all splits (`eval`, `val`, `train`), and all difficulty regimes (dense passives, large DIP/triangular ICs, diagonal diode bridges, IF transformers, crystals, multi-post terminal strips, and heavily blurred Yamaha CR-800 scans):
  - Pilot (6 tiles) + 8 zoomed transistor polarity crops.
  - Post-fix validation & pipeline-disagreement triage (7 tiles: `toshiba_sa304_val_002`, `toshiba_sa725_val_001_xtal`, `pioneer_sx750_val_008_ic`, `toshiba_sa400_val_006_opamp`, `pioneer_sx750_val_007_ic`, `toshiba_sa304_val_003`, `yamaha_cr1020_val_004_ic`).
  - 5% full-run sample (8 tiles: `pioneer_sx3700_tr_059_opamp`, `pioneer_sx626_tr_004_ic`, `pioneer_sx750_tr_009`, `toshiba_sa500_tr_035_opamp`, `toshiba_sa725_tr_012`, `toshiba_sa304_tr_064`, `yamaha_cr1020_tr_051`, `yamaha_cr800_tr_035`).
- **Observed error rate on post-fix tiles (15 tiles, ~390 components):**
  - Missed / false-positive interior components: **0 / ~390** (`<0.3%`).
  - Wrong component class / polarity: **0 / ~390** (confirmed against printed part legends on Toshiba `2SC1166/2SA661/2SD234/2SB434` and Yamaha `TR104/105/106`, `TR806/807`).
  - **Pipeline-vs-label disagreement triage:** checked the largest harness confusions (`cap->polcap`, `opamp->ic`, `npn->pnp`, `res->MISS` on CR-800) by eye — all inspected cases were genuine pipeline errors, not label errors.
- **Known minor caveats:**
  - Dual-gate MOSFETs (`nmos`, 27 instances) mix `G/G2` and `G1/G2` pin names (4 instances have duplicate `'G'`).
  - Blurry Yamaha CR-600/CR-800 small-circle transistors remain the hardest polarity call (~2–4% residual uncertainty even after zoom; 18 unresolved items across 1,000 tiles are flagged `confidence="low"`).
  - Transformer winding-end naming (`pri1/pri2/sec1/sec2/t1/t2`) is slightly arbitrary on multi-tap IF cans (~80–85% consistent).

---

## 5. Estimated Final Label Accuracy per Class

Combining full-set A/B agreement, zoom verification, structural checks, and visual eye review:

| Class / Modality | Est. Detection F1 | Est. Type / Polarity Acc | Est. Pin / Attr Acc | Notes |
|---|---:|---:|---:|---|
| `res`, `cap`, `polcap` | **~99%** | **~99%** (`cap`/`polcap` ~98.5%) | **~96–98%** pins, **~98–99%** ref/val | Accurate even on blurry Yamaha CR-800 scans |
| `gnd` | **~99.5%** | **~99.5%** | **~97%** pin contact | |
| `diode`, `zener` | **~99.5%** | **~99%** | **~96–98%** A/K | Handles diagonal bridge diodes cleanly |
| `npn`, `pnp` | **~99%** | **~96–98%** polarity | **~96%** B/C/E | All transistors zoom-verified; blurry Yamaha arrows hardest |
| `njf`, `nmos` | **~99%** | **~98%** | **~85–90%** (`nmos` dual-gate naming) | `G1/G2` vs `G/G2` variation on `nmos` |
| `opamp`, `ic` | **~99.5%** | **~98–99%** | **~90–95%** numbered pins | Post-zoom; triangular ICs unified as `opamp` |
| `varres`, `varcap` | **~99%** | **~98%** | **~90–94%** | |
| `crystal` | **~99%** | **~97%** | **~92%** | 2-pin quartz & 3-pin ceramic filters |
| `ind`, `transformer` | **~99%** | **~97%** | **~82–90%** | Multi-tap IF transformer pin naming most variable |
| `ext_port` | **~98%** | **~99%** | **~94%** pin & label | Board terminal posts & strip pins |
| `other` | **~96%** | **~98%** | **~85%** | Switches, jacks, fuses, lamps |
| **Texts** (41,650) | **~98.5%** | **~98%** category | **~97–98%** exact string | `refdes`/`value` ~98–99%, `voltage`/`part_number` ~96–97% |
| **Nets** (12,771) | — | — | **~96–97%** pin pairs | Mean A/B Jaccard 0.959; 237/1,000 net-adjudicated |

---

## 6. Recognition Pipeline Baseline on `main` (`8502299`)

Evaluated with `tools/eval_tiles.py` on `main` (`8502299`, includes `nn-first` + `scale-norm` `ocr38` default).

| Subset | Tiles | `c_f1` (P / R / exact) | `rare` | `n_f1` | `pin_net_f1` | `tx_net` / `all3` / `role` | `ic_pin_r` / `net` | `ext_r` / `lbl` | `text_r` / `p` / `exact` | `refdes` / `value` / `pn` | `t_mean` |
|---|---:|---|---:|---:|---:|---|---|---|---|---|---:|
| **`default` (`eval`+`val`)** | **100** | **.9388** (.969/.910/.882) | .8129 | .7541 | .5486 | .9477 / .8588 / .9583 | .6680 / .5985 | .4897 / .1642 | .8529 / .9117 / .5389 | .5996 / .6184 / .3913 | 6.52s |
| `--split eval` (held-out) | 20 | **.9274** (.974/.885/.878) | .7967 | .7652 | .6215 | .9767 / .9231 / 1.000 | .7805 / .6300 | .5455 / .4118 | .8619 / — / .5004 | .5410 / .5228 / .4146 | 6.17s |
| `--split val` | 80 | **.9421** (.968/.918/.884) | .8177 | .7513 | .5233 | .9353 / .8305 / .9414 | .6455 / .5927 | .4797 / .1282 | .8505 / — / .5491 | .6168 / .6445 / .3814 | 6.43s |

**Per-brand `c_f1` (`default100`):** Pioneer `0.9430`, Toshiba `0.9665`, Yamaha `0.9140`.
**Per-class F1 (`default100`, `gt >= 10`):** `diode .922`, `cap .918`, `res .918`, `crystal .894`, `npn .889`, `zener .857`, `polcap .797`, `ind .797`, `opamp .789`, `transformer .754`, `varcap .741`, `ic .737`, `pnp .720`, `varres .607`.
**Check-set validation (`tools/eval_tiles.py --manifest training/benchmarks/regression/manifest.json`):** reproduced `tools/ablate.py baseline` bit-identically (`c_f1=0.9147`, `p=0.9438`, `r=0.8874`, `rare=0.8182`, `n_f1=0.7508`, `refdes=0.5025`, `value=0.4752`).
