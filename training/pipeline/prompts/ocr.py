"""
Canonical two-pass exhaustive OCR extraction and visual audit prompts.
"""

from __future__ import annotations

from . import PromptSpec

OCR_PASS1_PROMPT_TEMPLATE = """You are an ultra-thorough electronics schematic OCR annotator extracting EVERY SINGLE readable text token from a high-resolution vintage circuit schematic tile.

CRITICAL GOAL — ZERO LEFT-BEHIND TEXT OR NUMBERS:
Scan systematically across ALL quadrants (top-to-bottom, left-to-right) and extract EVERY single readable text token written BOTH horizontally AND vertically — DO NOT skip ANY number, single digit, pin number, voltage, single letter, lowered subscript, or title/note/table word!

WHAT YOU MUST EXTRACT (every instance!):
1. `refdes`: Component RefDes including compact 2-char square lowered vintage subscripts (`R1`..`R99`, `R57`, `R121`, `C1`..`C99`, `C107`, `Q1`..`Q16`, `D1`..`D14`, `TR101`, `VR1`, `VR1b`, `VR2b`, `VC2`, `TC3`, `IC102`, `L1`, `T1`, `S3`, `CF101`, `Z101`, `F901`). ALWAYS include the exact leading prefix letter(s) (`R/C/Q/D/L/T/S/F/VR/IC/TR`) AND the lowered subscript digit(s) together in ONE tight box; transcribe lowered subscripts as normal inline ASCII digits/letters (`R57`, `C1`, `C2`, `Q7`, NOT `R₅₇`, NOT `RsT`!) and set `has_subscript=true`.
2. `value`: Nominal values with exact trailing unit letters, decimals, or voltage slashes (`39P`, `470P`, `560P`, `1500P`, `9100P`, `100K`, `2.2K`, `5.1K`, `910K`, `4.7M`, `10/25`, `4.7/35`, `0.47/35`, `100/25`, `47/6.3`, `0.01`, `0.022`, `0.047`, `5P0.47`, `18μH`, `2.2μH`, `(K)0.01`, `1/4W`, `1/2W`, `2W`, `10.7MM`, `10.7MHZ`, `455KHZ`). NEVER drop trailing unit letters (`P`, `K`, `M`, `V`, `W`, `μH`, `Ω`) or decimal points!
3. `part_number`: Semiconductor/IC/transformer/diode part numbers (`2SC1312`, `2SC941`, `2SA725`, `2SA733`, `2SK61`, `HA1137`, `HA1156W-P`, `HA11211`, `TA7136P`, `LA1240`, `uPC577H`, `uPC1161`, `IG02950`, `IG02980`, `RC4558P-L`, `STK-463`, `1S2473`, `1S1555`, `1S1885`, `STV3H`, `W06A`, `WZ-140`, `HZ6B`, `02Z15A`, `M4C-41`, `GE10023`).
4. `pin_number`: EVERY individual IC pin number (`1`..`24`), circled IC/switch pin number (`1`..`18`), and terminal/connector pin number (`1`, `2`, `5`, `8`, `15`, `24`, `25`, `26`, `30`). NEVER merge multiple pin numbers into one box — each pin number MUST get its own tight box!
5. `voltage`: EVERY voltage/current reading WITH ITS EXACT LEADING SIGN (`-19.2V`, `-19V`, `-30V`, `-12V`, `+28V`, `+12V`, `1.9V`, `5.6V`, `6.3V`, `11.2V`, `12.4V`, `13.4V`, `0.6V`, `0V`, `150mV`, `50mA`). NEVER drop leading `-` or `+` signs or trailing `V`/`mV`/`mA`!
6. `net_label`: Standalone single letters and signal/rail/terminal labels (`B`, `E`, `C`, `G`, `D`, `S`, `L`, `R`, `+B`, `-B`, `GND`, `IN`, `OUT`, `AM`, `FM`, `T.P.`, `S.MET`, `MUT`, `REC`, `PB`, `DIN`, `PLAY`, `BIAS`, `MONO`, `STEREO`).
7. `number`: Standalone bare numbers that are NOT IC/switch/terminal pins — especially bare unitless resistor/cap numbers (`47`, `100`, `150`, `220`, `330`, `470`, `560`, `680`, `820`, `10`, `22`, `33`, `68`, `82`).
8. `prose`: Non-electronics printed words/short phrases in title banners, notes blocks, legends, switch/ratings tables, and panel/stage callouts. Emit tight word or short 1-2 word boxes, NEVER giant paragraph boxes!
9. `other`: Any other real printed text not covered above (e.g. `2/2`, `F`, `R ch`, `L ch`, `a,b`, `x2`).

ORIENTATION RULES (CRITICAL!):
- `"H"`: Horizontal text reading left-to-right.
- `"V"`: Vertical text reading bottom-to-top (rotate the crop 90° clockwise to read upright left-to-right).
- `"V_DOWN"`: Vertical text reading top-to-bottom (rotate 90° counter-clockwise to read upright left-to-right).

TOKEN SPLITTING & TIGHT BOUNDING BOX RULES (CRITICAL!):
- Return normalized integer boxes `[ymin, xmin, ymax, xmax]` in `[0..1000]` tightly framing ONLY the ink of that single token.
- NEVER MERGE adjacent `RefDes` and `value` tokens! ALWAYS emit TWO SEPARATE tight boxes!
- Carefully distinguish easily confused vintage digits: hooked `7` vs `1`, `5` vs `6`, `0` vs `8`, `3` vs `8`, `4` vs `9`, `2` vs `Z`.

DO NOT LABEL:
- Standalone capacitor polarity `+` signs next to electrolytic capacitors (DO label signed tokens like `+B`, `+12V`, `+28V`, `-19.2V`, `-12V`!).
- Pure graphic symbols/icons: concentric circles, triangles, squares, stars, dotted leader lines, wires, junction dots, component symbols.
- Severely truncated unreadable half-characters sliced off by the outer tile boundary.

BRAND-SPECIFIC NOTES:
{brand_hint}{extra_hint}

Tile context: tile_id={tile_id}, stage={stage} ({notes}).
Return strictly valid JSON matching the schema."""

OCR_PASS2_PROMPT_TEMPLATE = """You are performing a meticulous Pass-2 visual OCR audit on a vintage schematic tile to achieve near-100% recall and razor-sharp transcription & box accuracy.

You are given TWO images of the exact same tile:
- Image 1: Clean original schematic tile (unoccluded).
- Image 2: The same tile with every Pass-1 detection drawn as a colored rectangle labeled with its `#idx` number (green=H, blue=V, orange=V_DOWN, magenta=pin/number, red=voltage, cyan=prose).

Pass-1 detections (`idx`, `t`=text, `o`=orientation, `c`=category, `s`=has_subscript, `b`=[ymin,xmin,ymax,xmax] in 0..1000):
```json
{pass1_json}
```

AUDIT INSTRUCTIONS (CHECK EVERY QUADRANT OF IMAGE 1 vs IMAGE 2!):
1. **FIND EVERY LEFT-BEHIND TEXT TOKEN (`add`)** — THIS IS #1 PRIORITY!
   Look across the ENTIRE Image 2 for ANY readable text that does NOT have a colored box around it:
   - Missed compact 2-char square lowered subscripts (`R1`..`R99`, `C1`..`C99`, `Q1`..`Q15`, `D1`..`D12`, both horizontal AND vertical `V`/`V_DOWN`)!
   - Missed single digits & IC/switch/terminal pin numbers (`1`..`24`, circled numbers, connector numbers)!
   - Missed bare resistance/capacitance numbers and nominal values with units (`39P`, `470P`, `2.2K`, `4.7/35`, `100/25`, `5P0.47`, `10.7MM`)!
   - Missed standalone single letters (`B`, `E`, `C`, `L`, `R`, `F`, `S`) & short net tags (`+B`, `-B`, `GND`, `IN`, `OUT`, `T.P.`)!
   - Missed vertical (`V` / `V_DOWN`) RefDes or nominal values next to vertical resistors/capacitors/coils!
   - Missed voltages (`-19.2V`, `+28V`, `1.9V`, `5.6V`, `12V`) or prose/title/table/legend words (`category="prose"`)!
2. **FIX MISREADS, CLIPPED CHARACTERS, WRONG ORIENTATIONS, OR LOOSE/SHIFTED BOXES (`update`)**:
   - Check that NO box clips a leading prefix letter (`R/C/Q/D/L/T`), leading minus/plus sign, lowered subscript digit, or trailing unit letter!
   - Fix misread vintage digits, missing decimal points, wrong `orientation`, wrong `category`, or wrong `has_subscript`.
3. **REMOVE FALSE POSITIVES & SPLIT ANY MERGED `RefDes + Value` BOXES (`remove_indices` + `add`)**:
   - Put `#idx` in `remove_indices` if it has NO real text or is an exact duplicate.
   - If ANY Pass-1 box `#idx` merged adjacent `RefDes` and `value` tokens or merged pin numbers, put `idx` in `remove_indices` AND put the cleanly split individual tight boxes into `add`!

BRAND-SPECIFIC NOTES:
{brand_hint}{extra_hint}

Tile context: tile_id={tile_id}, stage={stage} ({notes}).
Return ONLY the diff (`add`, `update`, `remove_indices`, `audit_summary`) in strictly valid JSON — every Pass-1 item NOT listed in `update` or `remove_indices` is kept automatically!"""

OCR_PROMPTS = (
    PromptSpec(
        id="ocr_pass1_extract",
        category="ocr",
        version="2.0",
        description="Exhaustive Pass-1 OCR token extraction covering H/V/V_DOWN, subscripts, pins, voltages, and prose.",
        template=OCR_PASS1_PROMPT_TEMPLATE,
        variables=("brand_hint", "extra_hint", "tile_id", "stage", "notes"),
    ),
    PromptSpec(
        id="ocr_pass2_audit",
        category="ocr",
        version="2.0",
        description="Pass-2 visual diff OCR audit (add missed tokens, fix misreads/clips, split merged RefDes+Value boxes).",
        template=OCR_PASS2_PROMPT_TEMPLATE,
        variables=("pass1_json", "brand_hint", "extra_hint", "tile_id", "stage", "notes"),
    ),
)
