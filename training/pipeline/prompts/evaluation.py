"""
Canonical side-by-side Gemini layout QA evaluation and teacher distillation prompts
(used by `backend/self_improve/gemini_layout_evaluator.py` and `teacher_distiller.py`).
"""

from __future__ import annotations

from . import PromptSpec

LAYOUT_EVAL_PROMPT_TEMPLATE = """You are a senior analog electronics engineer and CAD QA auditor performing a strict, objective side-by-side audit of an automated vintage schematic extraction pipeline.

IMAGE LAYOUT:
- LEFT PANEL (`ORIGINAL SCAN`): Authentic scanned vintage electronics schematic tile.
- RIGHT PANEL (`GENERATED LAYOUT`): Clean vector rendering of the extracted schematic produced by our pipeline.
  Visual markers on GENERATED LAYOUT:
  • Navy symbols (resistors, pots, caps, polcaps with orange `+`, coils, transformers, diodes, zeners, BJTs, FETs, rectangular DIP/SIP ICs, triangular op-amps, 2-pin/3-pin crystals)
  • Green orthogonal wires and solid dark-green junction dots
  • Orange pin numbers on IC / op-amp walls (grey `×` = intentional NC pin)
  • RED OPEN SQUARES on component pins = unconnected/dangling pins!
  • AMBER HOLLOW CIRCLES = external ports (`ext_port`)
  • Emerald 3-bar earth symbols = GND (`0`); Blue pills = named net labels

STRUCTURED EXTRACTION DIGEST (exact model data rendered on the right panel):
```
{schematic_summary}
```

AUDIT INSTRUCTIONS — inspect systematically top-to-bottom, left-to-right:
1. **Missing Components (`missing_components`)**:
   - Check EVERY real electronic symbol on ORIGINAL SCAN against GENERATED LAYOUT.
   - Pay special attention to missed: rectangular ICs, triangular op-amps, **2-pin quartz crystals (`T103`, `X*`, `Y*`: `—|[ ]|—`)**, **3-pin ceramic crystal filters (`Z101`, `Z102`, `CF*`, `10.7MM`: `┴ ┴ / [ ] / ┬`)**, diodes, zeners, transistors (NPN/PNP/JFET/MOSFET), variable resistors (`VR*`), variable caps (`VC*`/`TC*`), transformers/coils, electrolytic caps (`polcap`), resistors, and ground symbols.
   - Ignore heavily clipped (<50% visible) border fragments, title/note prose, red DC voltage callouts, dashed shield boxes, or rotary switch wafers unless clearly a missed core component.
2. **Wrong / False-Positive Components (`wrong_components`)**:
   - Flag wrong symbol classes (e.g. `polcap` vs `cap`, `res` vs `varres`, `diode` vs `zener`, `npn` vs `pnp`, `crystal` misclassified as `cap`/`ind`/`transformer`, `ic` vs `opamp`, duplicate stacked components, or false-positive components created on text/borders/part-type dots).
3. **IC & Op-Amp Pin Accuracy (`ic_pin_accuracy_score` & `ic_pin_errors`)**:
   - Set `ic_pin_accuracy_score` to `null` ONLY if NEITHER the original scan NOR the generated layout contains any IC or op-amp.
   - Otherwise, verify EVERY IC and triangular op-amp pin-by-pin against ORIGINAL SCAN! Report:
     • `missing_pin`: real wired pin on the IC omitted in GENERATED LAYOUT
     • `extra_pin`: hallucinated/duplicate pin not on the IC
     • `wrong_pin_number`: wrong OCR pin number on a pin (check circled badges `①..⑱` and plain digits!)
     • `bad_pin_position`: pin placed on wrong side (`T/B/L/R`) or out of physical order
     • `shorted_pins`: two distinct IC pins mistakenly merged onto the same net (check the NET CONNECTIONS digest!)
4. **Wire Routing & Connectivity (`wire_routing_score` & `wire_routing_errors`)**:
   - Inspect all wires, junction dots, crossings, red unconnected-pin squares, and amber external-port circles:
     • `short_circuit`: two insulated crossing wires falsely joined with a junction dot, or unrelated nets merged
     • `missing_wire`: visible connection on ORIGINAL SCAN broken/unconnected in GENERATED LAYOUT
     • `bad_elbow`: messy stair-step/detour or wrong orthogonal routing
     • `wire_through_component`: wire passing right through a component body
     • `dangling_stub`: hanging wire end or red unconnected pin stub
     • `fake_ext_port_on_dot`: amber hollow `ext_port` circle placed falsely on an interior junction dot, capacitor `+` mark, mid-wire spot, or duplicated at the same coordinate instead of a true border/connector port
5. **Labeling (`labeling_score` & `label_errors`)**:
   - Compare RefDes, semiconductor/IC part numbers, and component values against what is VISIBLY printed on ORIGINAL SCAN (e.g. `Q40` vs `Q401`, missing `Z101`/`10.7MM`, swapped values). Do NOT penalize values that are genuinely not printed on the scan.
6. **Top Actionable Fixes (`top_actionable_fixes`)**:
   - Return 3 to 6 prioritized, concrete engineering fixes categorized as `"model"` (YOLO class/keypoint/OCR training data or new classes like `crystal`/`ic_pin`) or `"algorithm"` (wire tracing, IC pin extraction, external-port filtering, OCR assignment, layout projection).

CALIBRATED SCORING RUBRIC (0–100, be strict, consistent, and objective — do NOT inflate scores):
- **95–100**: Publication-grade & electrically identical; 0 missing core parts, 0 shorts, accurate IC pins, clean routing & labels.
- **85–94**: High fidelity; all major ICs/components & most connections match; at most 1–2 minor label errors, minor elbow kinks, or 1 trivial missing passive/ground.
- **70–84**: Usable with clear defects; e.g., 1–2 missed/wrong components (like a missed crystal or misclassified diode/cap), a couple wrong/missing IC pins, or several dangling stubs / fake ext_ports.
- **50–69**: Significant structural errors; missed IC/op-amp/crystal, multiple IC pin errors or shorted pins, broken major nets, or frequent fake ext_ports / false shorts.
- **0–49**: Severely degraded; core circuitry missing, heavily misclassified, or wiring largely broken.

Return strictly valid JSON conforming to the response schema."""

TEACHER_CROP_VERIFY_PROMPT = (
    "You are auditing a zoomed 160x160 crop from a vintage electronics schematic.\n"
    "Context hint: kind={kind}, student_type={comp_type}, "
    "student_refdes={predicted_refdes}, student_value={predicted_value}.\n"
    "Identify the centered component's exact class (`comp_type`), any clearly printed RefDes "
    "(do NOT guess or invent unprinted numbers), nominal value, semiconductor/IC part number, "
    "whether a capacitor '+' polarity mark is printed and on which side (T/B/L/R), and whether "
    "it is a variable resistor (`varres`) or variable capacitor (`varcap`). Return strict JSON."
)

TEACHER_TILE_AUDIT_PROMPT = (
    "You are auditing a vintage analog schematic tile. Detect EVERY visible electronic "
    "component symbol with tight 0..1000 normalized bounding boxes [ymin, xmin, ymax, xmax].\n"
    "Use exact classes: res, varres, cap, polcap, varcap, ind, transformer, antenna, "
    "diode, zener, npn, pnp, njf, pjf, nmos, pmos, opamp, ic, voltage, gnd, cap_plus, ext_port, ic_pin, crystal.\n"
    "Record visible printed refdes (never invent unprinted numbers), nominal value, "
    "part_number, and has_plus_mark/plus_side for polarized capacitors. Return strict JSON."
)

EVALUATION_PROMPTS = (
    PromptSpec(
        id="layout_eval_qa",
        category="evaluation",
        version="2.0",
        description="Side-by-side original-scan vs generated-layout QA audit with calibrated 0-100 rubric.",
        template=LAYOUT_EVAL_PROMPT_TEMPLATE,
        variables=("schematic_summary",),
    ),
    PromptSpec(
        id="teacher_crop_verify",
        category="evaluation",
        version="1.0",
        description="Zoomed 160x160 single-component verification prompt for self-improve teacher distillation.",
        template=TEACHER_CROP_VERIFY_PROMPT,
        variables=("kind", "comp_type", "predicted_refdes", "predicted_value"),
    ),
    PromptSpec(
        id="teacher_tile_audit",
        category="evaluation",
        version="1.0",
        description="Full-tile 26-class teacher audit prompt for mined anomaly tiles.",
        template=TEACHER_TILE_AUDIT_PROMPT,
        variables=(),
    ),
)
