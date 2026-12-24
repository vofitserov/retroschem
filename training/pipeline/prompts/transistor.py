"""
Canonical transistor orientation & pin-exit-side ground-truth prompts
(used by `training/datagen/labeling/build_transistor_gt.py`).
"""

from __future__ import annotations

from . import PromptSpec

TRANSISTOR_BASE_PROMPT = """You are an expert analog electronics engineer reading a cropped tile ({w}x{h} px) from a 1970s {model} stereo receiver service-manual schematic.
List EVERY transistor symbol in the tile (bipolar npn/pnp, JFET njf/pjf, MOSFET nmos/pmos). Transistors may or may not be drawn inside a circle. Do NOT list diodes, ICs, op-amps or other parts. Include transistors cut by the tile edge (set is_partial_on_border) only if the body (base bar and at least part of C/E leads) is visible.

For each transistor:
- type: bipolar arrow on the emitter pointing OUT of the base = npn, pointing IN toward the base = pnp. JFET: gate arrow pointing in = njf, out = pjf.
- refdes / part_number: copy ONLY printed text belonging to this transistor (e.g. Q102, TR3, 2SC941-Y). Never guess.
- cx_norm, cy_norm: center of the symbol (circle center, or center of the base bar + C/E lead group), normalized by tile width/height. half_size_norm: circle radius (or half body extent) / tile width.
- terminals: exactly three: B, C, E (bipolar) or G, D, S (FET). The emitter is the lead with the arrow. For each terminal give `side` = the direction (L, R, U, D in image coordinates; U = toward the top of the image) in which that terminal's lead/wire travels at the moment it LEAVES the transistor symbol body: find where the lead crosses the circle (or, without a circle, where the short angled C/E stub or base stub ends and the external wire begins) and look at the direction the connecting wire continues right beyond that point.
  Examples: a classic upright npn with base wire coming from the left and C/E wires running vertically -> B=L, C=U, E=D. If the collector stub ends at the top-right of the symbol and the wire then runs horizontally to the right -> C=R. A transistor rotated so its base comes from below -> B=D.
  Also give exit_x_norm, exit_y_norm: the normalized point where the lead leaves the circle/body.
- C and E are DIFFERENT leads; never assign both to the same lead. Check which angled lead carries the arrow.
Return JSON matching the schema."""

TRANSISTOR_ADJUDICATE_PROMPT = """You are adjudicating transistor ground truth for this schematic tile ({w}x{h} px, {model}). Two independent expert labelings A and B disagree somewhere (missing transistor, type, or terminal sides).
Produce the FINAL, corrected list by looking carefully at the image:
- Keep a transistor only if you see its symbol; add any transistor both missed; merge duplicates.
- type: emitter arrow pointing out = npn, in = pnp (JFET gate arrow in = njf, out = pjf).
- For each terminal, `side` (L/R/U/D, image coordinates, U = up) is the direction its lead/wire travels at the moment it LEAVES the symbol body (circle boundary, or the end of the short angled C/E / base stub). Example: upright npn, base from the left, C/E wires vertical -> B=L, C=U, E=D; collector stub ending top-right with the wire continuing to the right -> C=R. The emitter is the lead carrying the arrow - verify C vs E carefully.
- refdes/part_number only if printed. Use precise centers and exit points. Set confidence low if unsure.

A = {a}

B = {b}

Return JSON matching the schema."""

TRANSISTOR_ZOOM_PROMPT = """This is an enlarged crop of ONE transistor symbol (centered in the crop) from a 1970s {model} service-manual schematic. Neighbouring parts may be partly visible at the edges - describe ONLY the centered transistor.
1. arrow_observation: find the arrowhead. For a bipolar transistor it sits on one of the two angled leads (that lead is the EMITTER); say which lead (e.g. upper-right / lower-right) and whether the arrow points toward the base bar (IN) or away from it (OUT).
2. type: arrow OUT = npn, arrow IN = pnp. JFET (gate line touching a channel bar, arrow on the gate): arrow IN = njf, OUT = pjf. MOSFET: nmos/pmos. If the centered symbol is not a transistor, answer not_a_transistor.
3. terminals: B, C, E (or G, D, S). The emitter is the lead with the arrow; the collector is the other angled lead. For each terminal give side = the direction (L, R, U, D; U = up in the crop) in which its lead/wire travels at the moment it leaves the symbol body (circle boundary, or the end of the short angled stub / base stub), judged by where the wire continues right beyond that point.
Return JSON matching the schema."""

TRANSISTOR_PROMPTS = (
    PromptSpec(
        id="transistor_base",
        category="transistor",
        version="1.0",
        description="Tile-level transistor detection, polarity, and exit-side ground truth extraction.",
        template=TRANSISTOR_BASE_PROMPT,
        variables=("w", "h", "model"),
    ),
    PromptSpec(
        id="transistor_adjudicate",
        category="transistor",
        version="1.0",
        description="Two-pass transistor adjudication resolving type and B/C/E exit-side disagreements.",
        template=TRANSISTOR_ADJUDICATE_PROMPT,
        variables=("w", "h", "model", "a", "b"),
    ),
    PromptSpec(
        id="transistor_zoom",
        category="transistor",
        version="1.0",
        description="Native-resolution zoomed single-transistor arrow & exit-side verification.",
        template=TRANSISTOR_ZOOM_PROMPT,
        variables=("model",),
    ),
)
