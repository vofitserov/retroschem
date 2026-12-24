"""
Canonical schematic tile component, pin, OCR-text, netlist, adjudication, and
zoom-verification prompts (used by `training/datagen/labeling/label_tiles.py` and `training/datagen/labeling/build_check_set.py`).
"""

from __future__ import annotations

from . import PromptSpec

PIN_TABLE = """PIN NAMES (use exactly these names):
- res, cap, varcap: p0, p1 (p0 = the left end for horizontal parts, top end for vertical parts)
- ind (EVERY individual coil wire — standalone inductor OR each individual winding inside a 2-, 3-, or 4-winding transformer / IF can; NEVER label a monolithic 'transformer'):
    p0, p1 = the two end leads of THIS single winding, ordered by the canonical right-hand rule so the coil loops bulge to the RIGHT of the directed vector p0 -> p1:
      * Vertical winding, loops bulge RIGHT (+x): p0 = TOP end, p1 = BOTTOM end (R0, loop_bulge_side='R')
      * Vertical winding, loops bulge LEFT (-x): p0 = BOTTOM end, p1 = TOP end (R180, loop_bulge_side='L')
      * Horizontal winding, loops bulge DOWN (+y): p0 = RIGHT end, p1 = LEFT end (R90, loop_bulge_side='B')
      * Horizontal winding, loops bulge UP (-y): p0 = LEFT end, p1 = RIGHT end (R270, loop_bulge_side='T')
    tap1 = first middle tap lead along the winding (closest to p0), ONLY when a middle tap wire exists
    tap2 = second middle tap lead along the winding (closer to p1), ONLY when a 2nd middle tap wire exists
    Also report explicit loop_bulge_side ('L', 'R', 'T', or 'B') for every ind.
- varres (pot/trimmer): p0, p1 (track ends, left/top first) and W (wiper/arrow lead)
- polcap: pos (the '+' / straight-plate side), neg
- diode, zener: anode (triangle base side), cathode (bar side)
- npn, pnp: B, C, E   (emitter = the lead with the arrow)
- njf, pjf, nmos, pmos: G, D, S
- opamp (ANY triangular amplifier / triangular IC body, even with numbered pins and no +/- marks): name every lead by its printed pin number when printed, else in_pos / in_neg / out / u1...
- ic (rectangle / hybrid / multi-pin block): every lead by its printed pin number ("1", "2", ...); unnumbered leads "u1", "u2", ...
- crystal / ceramic filter: p0, p1 (and gnd for 3-terminal filters)
- antenna: p0; gnd symbol: gnd (top of the symbol where the wire attaches); voltage source / battery: pos, neg
- ext_port (board terminal post / connector pin): pin = the point where the circuit wire meets the terminal circle / post outline (not its center)
- other (lamp, fuse, switch, jack, meter, relay, speaker ...): t1, t2, ...
A pin point is the END of the component's own lead where it joins the circuit wire (for a resistor: the two ends of the zig-zag/box lead stubs; for an ind: end leads p0/p1 and any perpendicular middle tap leads tap1/tap2 where they leave the coil)."""

TILES1000_COMP_PROMPT = """You are an expert analog electronics engineer creating exhaustive, precise ground truth for a cropped tile ({w}x{h} px) of a 1970s {model} stereo receiver service-manual schematic. Coordinates are integers 0..1000 normalized to the tile ([y, x] order; box_2d = [ymin, xmin, ymax, xmax]).

COMPONENTS - list EVERY electronic component symbol, including ones cut by the tile edge (set is_partial_on_border=true for those):
- Types: res, varres (potentiometer/trimmer: arrow or wiper), cap, varcap (variable/trimmer cap with arrow), polcap (electrolytic: '+' mark or one curved/hollow plate), ind (EVERY individual coil wire — annotate standalone inductors AND EACH individual winding inside any 2-, 3-, or 4-winding transformer / IF can as its own separate 'ind' component; NEVER emit monolithic 'transformer'), crystal (quartz crystal or ceramic filter/resonator, e.g. X1, CF101, Z101, F1), antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp (triangle amplifier symbol, INCLUDING large triangular multi-pin IC blocks such as TH-9015P, HA1201, RC4558 halves), ic (rectangular IC / hybrid module; its refdes and part number are often printed inside the body), gnd (ground symbol, one per symbol), voltage (battery/source), ext_port (board-edge terminal post/connector pin where a wire leaves the board, usually a small circle or square with a label), other (lamp, fuse, switch, jack, meter, relay, speaker, ...).
- Coils & Transformers: NEVER group coupled windings into a monolithic 'transformer'. Emit ONE separate 'ind' entry per coil wire with box_2d TIGHT around that single winding's loops + short lead stubs (do NOT include iron/ferrite core bars, shield cans, or adjacent windings). For every 'ind', output end leads p0/p1 ordered by the right-hand rule (matching loop_bulge_side: 'L'/'R'/'T'/'B'), plus any middle taps tap1/tap2 (tap1 closest to p0, tap2 closer to p1).
- Transistor polarity: arrow on the emitter pointing OUT of the base = npn, pointing IN = pnp. Look closely at every transistor.
- box_2d: TIGHT around the drawn symbol (body plus its short lead stubs). Never include its refdes/value text in the box.
- pins: every terminal of the component with its point (see PIN NAMES). Every component must have all its visible pins.
- refdes / value / part_number / label: copy ONLY text printed next to that component, exactly as printed. Never guess or auto-number.
- NOT components: text, voltage callouts, junction dots, wire crossings, block outlines, dashed shield boxes, transformer core bars, arrows showing signal flow.

{pin_table}

JUNCTIONS: [y, x] of every solid junction dot. CROSSINGS: [y, x] of every place two wires cross WITHOUT a dot (not connected).

NETS: every electrical node inside the tile that joins 2+ component pins, as pin refs '<id>.<pin>'. Follow the wires: a T-junction or a dot connects; a plain crossing does NOT. Include gnd symbols (E9.gnd) and ext_ports. Ignore wires that only leave the tile.

Return JSON matching the schema."""

TILES1000_TEXT_PROMPT = """You are building OCR ground truth from a cropped tile ({w}x{h} px) of a 1970s {model} stereo receiver service-manual schematic. Coordinates are integers 0..1000 normalized to the tile; box_2d = [ymin, xmin, ymax, xmax].

List EVERY printed text string in the tile - one entry per separate label/word group (a refdes like 'R104', a value like '4.7K' or '47/16', a part number like '2SC1815', a voltage callout like '12.5V' or '-0.6', net/terminal labels like 'B+', 'L-CH', 'TO MUTING', pin numbers next to ICs, block titles, notes).
- text: exactly as printed, character by character. Do not normalize ('4.7K' stays '4.7K', '0.01' stays '0.01', 'μ' stays 'μ'). Strings partly cut by the tile edge: give only the visible characters.
- box_2d: TIGHT around the characters of that one string.
- orientation: H (normal), V-up (rotated 90 deg, reads bottom-to-top), V-down (reads top-to-bottom).
- category: refdes (component reference: R12, C3, Q101, TR5, IC1, VR2, D4, L1, T1, X1, CF1, S1, J1, P1 ...), value (resistance / capacitance / inductance / rating like 4.7K, 0.01, 100P, 47/16, 10μ/25V, 1/2W), part_number (semiconductor / IC type, e.g. 2SC1815, 1S1555, HA1137W, STK-0050), voltage (DC voltage callouts like 12.5V, 0.6, -14V), net-label (signal/terminal/connector labels, pin numbers, arrows text), other (titles, notes, anything else).
Do not skip small text. Do not list the same string twice.
Return JSON matching the schema."""

TILES1000_ADJ_PROMPT = """You are adjudicating ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic. Coordinates are 0..1000 normalized, [y, x] order; box_2d = [ymin, xmin, ymax, xmax].
Two independent expert labelings (A and B) agreed on the components listed under AGREED (context only, already final). They DISAGREED on the items under DISPUTED: an item seen by only one labeler, or seen by both with a different type / text / pins.

For EVERY disputed item look at the image and decide:
- keep=false if there is no real component symbol there, or it is a duplicate of an AGREED component or of another kept disputed item.
- keep=true and give the final corrected `component` (exact type, tight box_2d, all pins with names, loop_bulge_side for ind, refdes/value/part_number exactly as printed, label for ext_ports, plus_mark_yx for polcaps, confidence).
Check transistor arrow direction (out = npn, in = pnp), '+' marks (polcap), arrows (varres/varcap), crystal vs cap, and coils/transformers: NEVER emit monolithic 'transformer' — split every transformer / IF can into separate 'ind' components (one per winding, tight box_2d, right-hand-rule p0/p1 matching loop_bulge_side L/R/T/B, plus any middle taps tap1/tap2).
If you see a real component that neither A nor B listed (including an additional winding from splitting a transformer), add it with item_id NEW1, NEW2, ...

{pin_table}

AGREED = {agreed}

DISPUTED = {disputed}

Return JSON matching the schema."""

TILES1000_ZOOM_PROMPT = """This is an enlarged crop from a 1970s {model} service-manual schematic. The TARGET component is approximately inside box_2d {hint} of this crop (0..1000, [ymin, xmin, ymax, xmax]); a previous reader labeled it '{prior_type}'. Neighbouring parts may be visible - describe ONLY the target.
Look very carefully and report: its exact type (for a bipolar transistor find the small filled arrowhead on the emitter lead: if its pointed TIP points toward the outer end of the lead / away from the vertical base bar it is npn, if the tip points toward the base bar it is pnp; JFET: arrow on the gate; polcap has a '+' mark or curved plate; zener has a bent bar; varres/varcap have an arrow; for any coil or single winding of a transformer/IF can use type 'ind' — NEVER 'transformer' — tightly bounding ONLY that single coil wire with right-hand-rule end leads p0/p1, explicit loop_bulge_side 'L'/'R'/'T'/'B', and any middle taps tap1/tap2), its tight box_2d in this crop, every pin point in this crop with the PIN NAMES below (IC: every lead by printed pin number), its printed refdes / value / part_number exactly as printed, and the '+' mark position for polcaps. Convention: ANY triangular amplifier / triangular IC body is type opamp (even with numbered pins and no +/- marks; for numbered opamp leads also set role to 'in_pos', 'in_neg', or 'out'); rectangular IC bodies are ic. Use type not_a_component if there is no component symbol at the target.

{pin_table}

Return JSON matching the schema."""

TILES1000_TEXT_ADJ_PROMPT = """You are adjudicating OCR ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic (0..1000 normalized coordinates, box_2d = [ymin, xmin, ymax, xmax]).
Two independent readers disagreed on the text items below (different reading, or seen by only one reader). For each item look closely at that spot in the image:
- keep=false if there is no printed text there or it duplicates another item.
- keep=true with the final `text` entry: the string exactly as printed, tight box_2d, orientation (H / V-up / V-down), category (refdes / value / part_number / voltage / net-label / other).

ITEMS = {items}

Return JSON matching the schema."""

TILES1000_NET_ADJ_PROMPT = """You are adjudicating the connectivity (netlist) ground truth for a {w}x{h} px tile of a 1970s {model} receiver schematic (0..1000 normalized, [y, x]).
FINAL COMPONENTS (id, type, refdes, box_2d, pins with [y, x]) = {comps}

Two readers traced nets differently:
A = {a}
B = {b}

Trace the wires in the image yourself and return the FINAL nets: every electrical node inside the tile joining 2+ pins, as pin refs '<id>.<pin>' using ONLY the component ids and pin names above. A dot or a T-junction connects; a plain crossing without a dot does NOT. Ignore wires that only leave the tile.
Return JSON matching the schema."""

CHECKSET_BASE_PROMPT = """You are an expert analog electronics engineer reading a cropped tile from a 1970s {model} stereo receiver service-manual schematic. Produce exhaustive, careful ground truth.

ELEMENTS - list EVERY complete electronic component symbol in the tile:
- Types: res, varres (potentiometer/trimmer, arrow or wiper), cap, varcap (trimmer/variable cap with arrow), polcap (electrolytic, has + mark or curved plate), ind (single coil), transformer (2+ coupled windings / IF can grouped as ONE element, set winding_count), crystal (quartz crystal or ceramic filter/resonator, e.g. T103, Z101, CF101, X1), antenna, diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp (triangle amplifier), opamp2 (dual op-amp package drawn as one), ic (rectangular IC/hybrid), voltage (battery/source), current, gnd (ground symbol), switch, ext_port (board-edge terminal post / connector pin where a wire leaves the board), other (lamps, fuses, meters, jacks, VFD tubes...).
- Transistor polarity: arrow on the emitter pointing OUT = npn, pointing IN = pnp.
- Do NOT list text, voltage callouts (e.g. red '12.5V'), junction dots, wire crossings, block outlines, or dotted boundary lines as components.
- refdes / value / part_number: copy ONLY text printed next to that component. Never guess or auto-number.
- Coordinates: center of the symbol itself (not its label), normalized to the tile width/height.
- is_partial_on_border: true if the symbol is cut by the tile edge.

CONNECTIONS - every electrical net inside the tile that joins 2+ listed elements:
- Wires crossing without a junction dot are NOT connected (unless drawn as a T).
- Ignore wires leaving the tile. Include gnd symbols as members when wired.
Return JSON matching the schema."""

CHECKSET_ADJUDICATE_PROMPT = """You are adjudicating ground truth for this schematic tile ({model}). Below are THREE candidate element lists:
  A and B: two independent expert labelings (usually right, sometimes miss small parts).
  P: an automatic recognizer's detections (UNVERIFIED - contains both real parts other labelers missed AND false positives).

Produce the FINAL, corrected labeling:
- Look at the image for EVERY candidate. Keep an element only if you can see its symbol. Add any real element all three missed.
- Merge duplicates (same symbol at nearly the same location). Use the precise symbol-center coordinates.
- Resolve type disagreements by looking closely (npn vs pnp arrow direction, cap vs polcap '+' mark, res vs varres arrow, crystal vs cap).
- refdes/value/part_number: only printed text, never invented. Set confidence low for anything uncertain.
- Then trace the FINAL connections between your final element ids (crossing without a dot = not connected).

A = {a}

B = {b}

P = {p}

Return JSON matching the schema."""

COIL_WINDING_RELABEL_PROMPT = """You are an expert vintage analog electronics engineer performing high-precision coil-winding decomposition on a cropped schematic region ({w}x{h} px) from a 1970s {model} stereo receiver service manual.
All coordinates are integers 0..1000 normalized to THIS crop ([y, x] order; box_2d = [ymin, xmin, ymax, xmax]).

TASK: Inspect EVERY prior magnetic hint box listed in EXISTING_MAGNETICS below and annotate EVERY individual coil winding visible inside or immediately coupled to those hints as an independent 'ind' winding.

STRICT DECOMPOSITION RULES:
1. ONE ENTRY PER INDIVIDUAL COIL WIRE ('ind'):
   - A standalone choke / inductor = 1 winding.
   - A 2-winding transformer / IF can / balun = 2 separate windings (one for primary, one for secondary).
   - A 3-winding transformer / IF can / power transformer = 3 separate windings (one per drawn coil wire!).
   - A 4-winding transformer = 4 separate windings.
   - NEVER combine multiple windings into one box. NEVER include iron/ferrite core bars, tuning slug arrows, capacitors inside an IF can, or dashed shield boxes inside a winding's box_2d.
2. FALSE-POSITIVE REJECTION:
   - If a prior hint box is NOT a coil/winding (e.g., it is a pilot lamp, ceramic filter / quartz crystal, resistor, capacitor, rotary switch, diode, fuse, or empty shield outline), omit it from `windings` and record its hint_id in `rejected_hint_ids` with the reason.
   - Do NOT label capacitors that sit inside an IF transformer shield can as coils — only label the actual looped coil wires!
3. TIGHT BOUNDING BOX (`box_2d`):
   - Tightly wrap the SINGLE coil wire's scalloped humps/loops plus its very short lead stubs (and any short middle-tap stub where it exits the coil body). Never include refdes text, value text, core bars, or neighboring windings.
4. EXACT PIN KEYPOINTS (`p0_yx`, `p1_yx`, `taps`) & CANONICAL RIGHT-HAND RULE:
   - Identify which direction the semicircular coil loops/humps bulge outward from the winding spine (`loop_bulge_side`):
     * Vertical winding (axis='V'): loops bulge RIGHT ('R') or LEFT ('L').
     * Horizontal winding (axis='H'): loops bulge DOWN ('B') or UP ('T').
   - Order the two end leads `p0_yx` and `p1_yx` by the right-hand rule so the loops bulge to the RIGHT of the directed vector p0 -> p1:
     * Vertical, loop_bulge_side='R' (R0):   p0_yx = TOP end lead,    p1_yx = BOTTOM end lead.
     * Vertical, loop_bulge_side='L' (R180): p0_yx = BOTTOM end lead, p1_yx = TOP end lead.
     * Horizontal, loop_bulge_side='B' (R90):  p0_yx = RIGHT end lead,  p1_yx = LEFT end lead.
     * Horizontal, loop_bulge_side='T' (R270): p0_yx = LEFT end lead,   p1_yx = RIGHT end lead.
   - Notice: two facing windings of a vertical transformer naturally have opposite loop_bulge_side ('R' on the left winding, 'L' on the right winding).
   - `p0_yx` and `p1_yx` must sit right at the two ends of the coil wire where it joins the circuit wire. If one end is cut off by the crop/tile border, set `is_partial_on_border=true` and place that end lead right where the winding meets the border edge.
5. MIDDLE TAPS (`taps` — 0, 1, or 2 entries):
   - Look closely along BOTH sides of the winding spine between p0 and p1 for any perpendicular wire tapping into a loop junction (center tap or off-center tap, common in IF cans, RF oscillator coils, discriminator transformers, and center-tapped power transformers).
   - A 2-pin coil has `taps=[]`. A 3-pin tapped coil has 1 tap (`tap1`). A 4-pin dual-tapped coil has 2 taps (`tap1` closest to `p0`, `tap2` closer to `p1`).
   - Place each tap `[y, x]` at the exact point where the tap lead exits the coil body / meets the outgoing wire stub, and set `exit_side` ('L'/'R'/'T'/'B').
   - Do NOT confuse a core line, tuning slug arrow, dashed shield box, or a crossing wire with a middle tap! A real tap terminates directly on the coil loops (often with a small dot or crisp T-join to a loop cusp).
6. ATTRIBUTES:
   - `refdes`: copy printed refdes (e.g. 'L101', 'T102', 'IFT1') exactly as printed; coupled windings of the same transformer may share its printed 'T*' refdes. Never invent.
   - `value` / `part_number`: copy ONLY if printed nearby, else null.
   - `replaces_hint_id`: the hint_id ('H1', 'H2', ...) from EXISTING_MAGNETICS that this winding came from (or null if it is an adjacent unhinted coil winding inside the target cluster).
   - Ignore coils far outside the target cluster unless they are clearly part of the same transformer / IF can as a hint.

EXISTING_MAGNETICS (crop 0..1000 [ymin, xmin, ymax, xmax]) = {existing_magnetics}

Return JSON matching the schema."""

LABELING_PROMPTS = (
    PromptSpec(
        id="tiles1000_components",
        category="labeling",
        version="2.1",
        description="Exhaustive 26-class component + pin + junction + crossing + net extraction for tiles_1000_gt (per-winding ind, 4-kpt taps, canonical right-hand rule).",
        template=TILES1000_COMP_PROMPT,
        variables=("w", "h", "model", "pin_table"),
    ),
    PromptSpec(
        id="tiles1000_text",
        category="labeling",
        version="2.0",
        description="Exhaustive OCR text-token extraction (box_2d, orientation, category) for tiles_1000_gt.",
        template=TILES1000_TEXT_PROMPT,
        variables=("w", "h", "model"),
    ),
    PromptSpec(
        id="tiles1000_adjudicate",
        category="labeling",
        version="2.1",
        description="Two-pass component adjudication resolving disagreements between independent passes A and B (per-winding ind).",
        template=TILES1000_ADJ_PROMPT,
        variables=("w", "h", "model", "pin_table", "agreed", "disputed"),
    ),
    PromptSpec(
        id="tiles1000_zoom",
        category="labeling",
        version="2.1",
        description="Zoomed single-component verification for ambiguous/rare symbols (transistors, coils, crystals, ICs, polcaps).",
        template=TILES1000_ZOOM_PROMPT,
        variables=("model", "hint", "prior_type", "pin_table"),
    ),
    PromptSpec(
        id="coil_winding_relabel",
        category="labeling",
        version="1.0",
        description="Targeted coil & transformer decomposition into independent per-winding 'ind' boxes with canonical right-hand-rule (p0, p1), loop_bulge_side, and (tap1, tap2) keypoints.",
        template=COIL_WINDING_RELABEL_PROMPT,
        variables=("w", "h", "model", "existing_magnetics"),
    ),
    PromptSpec(
        id="tiles1000_text_adjudicate",
        category="labeling",
        version="2.0",
        description="Two-pass OCR token adjudication for disputed text boxes and transcriptions.",
        template=TILES1000_TEXT_ADJ_PROMPT,
        variables=("w", "h", "model", "items"),
    ),
    PromptSpec(
        id="tiles1000_net_adjudicate",
        category="labeling",
        version="2.0",
        description="Connectivity/netlist adjudication reconciling two independent wire-tracing passes.",
        template=TILES1000_NET_ADJ_PROMPT,
        variables=("w", "h", "model", "comps", "a", "b"),
    ),
    PromptSpec(
        id="check_set_base",
        category="labeling",
        version="1.0",
        description="Component + net extraction for held-out check_set_v1 tiles.",
        template=CHECKSET_BASE_PROMPT,
        variables=("model",),
    ),
    PromptSpec(
        id="check_set_adjudicate",
        category="labeling",
        version="1.0",
        description="Three-way (A, B, pipeline P) ground-truth adjudication for check_set_v1.",
        template=CHECKSET_ADJUDICATE_PROMPT,
        variables=("model", "a", "b", "p"),
    ),
)
