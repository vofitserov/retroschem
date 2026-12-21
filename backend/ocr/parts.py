"""Part-number knowledge: the single source of known part -> component hint mappings.

`_KNOWN_PART_HINTS` = curated table from ``parts.json`` (groups merged in order) plus the
``kind`` of every `VINTAGE_MODELS` entry not already listed (curated entries win).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

from ..vintage_library import VINTAGE_MODELS

_PARTS_JSON = Path(__file__).with_name("parts.json")


def _load_part_tables() -> Tuple[Dict[str, str], Set[str], Dict[str, str]]:
    """Load the curated tables once and merge in VINTAGE_MODELS kinds."""
    data = json.loads(_PARTS_JSON.read_text(encoding="utf-8"))
    hints: Dict[str, str] = {}
    for group in data["known_part_hints"]:
        hints.update(group["parts"])
    for name, info in VINTAGE_MODELS.items():
        hints.setdefault(name.upper(), info["kind"])
    # Drop OCR-misread aliases ('WO6A' next to 'W06A'): the fuzzy matcher maps them to the canonical entry
    for alias in [k for k in hints if "O" in k and k.replace("O", "0") != k and hints.get(k.replace("O", "0")) == hints[k]]:
        del hints[alias]
    return hints, set(data["dual_transistor_parts"]), dict(data["display_case_parts"])


# Canonical uppercase part number -> comp_hint (ICs, op-amps, JEDEC / Pro-Electron / JIS BJTs & FETs, diodes)
_KNOWN_PART_HINTS: Dict[str, str]
# Dual matched transistor packages (two BJT symbols inside one shared dashed envelope)
_DUAL_TRANSISTOR_PARTS: Set[str]
# Display-case overrides for iconic mixed-case part numbers
_DISPLAY_CASE_PARTS: Dict[str, str]
_KNOWN_PART_HINTS, _DUAL_TRANSISTOR_PARTS, _DISPLAY_CASE_PARTS = _load_part_tables()


# Generalized part number regexes (checked in order; returns comp_hint)
_PART_FAMILY_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Japanese JIS Transistors & FETs (with low-DPI 5<->S tolerance & clean hyphenated hFE gain-rank suffix)
    # BJTs (2SA/2SB/2SC/2SD) have 3-4 digits (avoids clipped 2-digit fragments like '2SC13');
    # JFETs (2SK/2SJ) include classic 2-digit parts like 2SK30A, 2SK55, 2SJ74.
    (re.compile(r"^2[S5][AB]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pnp"),
    (re.compile(r"^2[S5][CD]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "npn"),
    (re.compile(r"^2[S5]K\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "njf"),
    (re.compile(r"^2[S5]J\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pjf"),
    # Japanese JIS Diodes (with low-DPI 5<->S tolerance)
    (re.compile(r"^1[S5]\d{4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^1SS\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^1SR\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^STV-?\d[A-Z]?$"), "diode"),
    (re.compile(r"^W[O0][36][A-Z]?$"), "diode"),
    (re.compile(r"^ERC\d{2}-\d{2}[A-Z]?$"), "diode"),
    (re.compile(r"^M4[A-Z]-?\d{2}$"), "diode"),
    (re.compile(r"^S[12]B\d{2}(?:-\d{2})?$"), "diode"),
    (re.compile(r"^10[DE]\d$"), "diode"),
    (re.compile(r"^DS\d{3}[A-Z]?$"), "diode"),
    (re.compile(r"^SLP\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^U0[56][A-Z]$"), "diode"),
    (re.compile(r"^0[25]Z\d{1,2}(?:\.\d)?[A-Z]{0,2}$"), "zener"),
    (re.compile(r"^EQA\d{2}-\d{2}[A-Z]?$"), "zener"),
    (re.compile(r"^MTZ[J]?\d{1,2}(?:\.\d)?[A-Z]?$"), "zener"),
    (re.compile(r"^WZ-?\d{2,3}[A-Z]?$"), "zener"),
    (re.compile(r"^BZ-?\d{2,3}[A-Z]?$"), "zener"),
    (re.compile(r"^HZ\d{1,2}[A-Z](?:-\d)?$"), "zener"),
    (re.compile(r"^RD\d{1,2}(?:\.\d)?[A-Z]{1,2}$"), "zener"),
    # Zener diode families (before general 1N)
    (re.compile(r"^1N47(?:2[89]|[3-5]\d|6[0-4])[A-Z]?$"), "zener"),
    (re.compile(r"^1N52(?:2[1-9]|[3-7]\d|8[01])[A-Z]?$"), "zener"),
    (re.compile(r"^1N7(?:4[6-9]|5\d)[A-Z]?$"), "zener"),
    (re.compile(r"^1N9(?:5[7-9]|[6-8]\d|9[0-2])[A-Z]?$"), "zener"),
    (re.compile(r"^BZ[XVY]\d{2}C\d+(?:V\d)?$"), "zener"),
    # General 1N / UF / Fast / European Pro-Electron Diodes
    (re.compile(r"^1N\d{2,4}[A-Z]{0,2}$"), "diode"),
    (re.compile(r"^UF\d{4}[A-Z]?$"), "diode"),
    (re.compile(r"^MUR\d{3,4}[A-Z]?$"), "diode"),
    (re.compile(r"^BY[VW]?\d{2,4}[A-Z]?$"), "diode"),
    (re.compile(r"^BA[TVWX]?\d{2,3}[A-Z]?$"), "diode"),
    # Op-Amps (checked before general LM / TL / NE / LF / OPA / CA / MC / RC)
    (re.compile(r"^[Uµμ]?A741[A-Z]?$"), "opamp"),
    (re.compile(r"^(?:LM|MC1?)741[A-Z]?$"), "opamp"),
    (re.compile(r"^TL0[678][124][A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^[NS]E553[24][A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LM(?:358|324|833|4562|301|308|318)[A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LME49\d{3}[A-Z]?$"), "opamp2"),
    (re.compile(r"^OPA\d{3,4}[A-Z]{0,2}$"), "opamp2"),
    (re.compile(r"^LF(?:35[136]|41[12]|44[12])[A-Z]?$"), "opamp2"),
    (re.compile(r"^(?:RC|JRC|NJM?|MC)45(?:58|59|60|80)[A-Z]{0,2}(?:-[A-Z0-9]{1,2})?$"), "opamp2"),
    (re.compile(r"^NJM2068[A-Z]?$"), "opamp2"),
    (re.compile(r"^OP(?:07|27|37|275)[A-Z]?$"), "opamp2"),
    # Integrated Circuits (DIP / Hybrid / Logic / Audio / RF / Timer / Regulator)
    (re.compile(r"^HA-?\d{4,5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TA-?\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LA-?\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^IG\d{5}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^AN\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TDA\d{4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^TBA\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^STK-?\d{3,4}[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^UPC-?(?:\d{4}[A-Z0-9-]*|\d{2,3}[A-Z][A-Z0-9-]*)$"), "ic"),
    (re.compile(r"^CD4[05]\d{2}[A-Z]{0,2}$"), "ic"),
    (re.compile(r"^(?:SN)?74(?:LS|HC|HCT|ALS|AC|ACT|S|F|C)?\d{2,4}[A-Z]?$"), "ic"),
    (re.compile(r"^CA30\d{2}[A-Z]?$"), "ic"),
    (re.compile(r"^MC14\d{2}[A-Z]?$"), "ic"),
    (re.compile(r"^(?:NE|SE|LM|TLC|ICM)?55[56][A-Z]?$"), "ic"),
    (re.compile(r"^LM(?:38[03467]|3886|31[17]|33[79]|393|78\d\d|79\d\d|13700|391[45])[A-Z0-9-]*$"), "ic"),
    (re.compile(r"^LM\d{3,4}[A-Z]{0,2}$"), "ic"),
    # MOSFETs (before general 2N / BS / IRF)
    (re.compile(r"^IRF9\d{3}[A-Z]?$"), "pmos"),
    (re.compile(r"^IR[FL][Z]?\d{2,4}[A-Z]?$"), "nmos"),
    (re.compile(r"^BS250[A-Z]?$"), "pmos"),
    (re.compile(r"^BS170[A-Z]?$"), "nmos"),
    (re.compile(r"^2N700[02][A-Z]?$"), "nmos"),
    # JFETs
    (re.compile(r"^MPF\d{3}[A-Z]?$"), "njf"),
    (re.compile(r"^J(?:20[12]|11[123]|310)[A-Z]?$"), "njf"),
    (re.compile(r"^J17[4567][A-Z]?$"), "pjf"),
    (re.compile(r"^BF2(?:45|56)[A-Z]?$"), "njf"),
    # European Pro-Electron BJTs
    (re.compile(r"^BC(?:55[6-9]|560|32[78]|30[7-9]|17[7-9]|21[2-4]|63[68]|640|85[6-9])[A-Z]?$"), "pnp"),
    (re.compile(r"^BC\d{3}[A-Z]?$"), "npn"),
    (re.compile(r"^BD(?:13[68]|140|23[68]|24[24])[A-Z]?$"), "pnp"),
    (re.compile(r"^BD\d{3}[A-Z]?$"), "npn"),
    (re.compile(r"^BF\d{3}[A-Z]?$"), "npn"),
    # US JEDEC BJTs
    (re.compile(r"^2N(?:3906|290[57]|4403|5401|5087|2955|370[23]|4250)[A-Z]?$"), "pnp"),
    (re.compile(r"^2N545[789][A-Z]?$"), "njf"),
    (re.compile(r"^2N546[012][A-Z]?$"), "pjf"),
    (re.compile(r"^2N\d{3,4}[A-Z]?$"), "npn"),
    (re.compile(r"^PN(?:2907|3906)[A-Z]?$"), "pnp"),
    (re.compile(r"^PN\d{4}[A-Z]?$"), "npn"),
    (re.compile(r"^MPSA(?:56|6[34]|92)[A-Z]?$"), "pnp"),
    (re.compile(r"^MPSA\d{2}[A-Z]?$"), "npn"),
    (re.compile(r"^TIP(?:32|42|12[567]|2955)[A-Z]?$"), "pnp"),
    (re.compile(r"^TIP\d{2,4}[A-Z]?$"), "npn"),
    (re.compile(r"^MJE?1?5\d{3}[A-Z]?$"), "npn"),
]
