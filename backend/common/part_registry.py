"""Canonical electronics & part-number knowledge registry.

Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).

Single source of truth for:
  - ``REFDES_PREFIX_TO_TYPE``: IEEE / IEC / JIS reference designator prefix -> component type.
  - ``E24_MANTISSAS`` & ``E24_TWO_DIGIT``: standard IEC 60063 E24 series values.
  - ``VINTAGE_MODELS``: curated authentic vintage SPICE device models loaded from
    ``backend/common/vintage_models.json``.
  - ``KNOWN_PART_HINTS``, ``DUAL_TRANSISTOR_PARTS``, ``DISPLAY_CASE_PARTS``:
    loaded from ``backend/common/parts.json`` and merged with ``VINTAGE_MODELS``.
  - ``PART_FAMILY_RULES``: ordered regex rules for JEDEC, Pro-Electron, JIS, IC, and op-amp families.
  - ``match_part_number()``: clean canonical part-number -> ``(display, comp_hint, vintage_model)``.
  - ``lookup_part_spice_model()``: curated ``VINTAGE_MODELS`` ``.model`` card lookup with optional
    generic family fallback ``.model`` card generation for recognized semiconductor devices.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

PARTS_JSON: Path = Path(__file__).with_name("parts.json")
VINTAGE_MODELS_JSON: Path = Path(__file__).with_name("vintage_models.json")


def _load_vintage_models() -> Dict[str, Dict[str, Any]]:
    """Load curated vintage discrete solid-state SPICE device models from JSON.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: None (reads `VINTAGE_MODELS_JSON` adjacent to this module).
    Outputs: Dictionary mapping canonical model names to their metadata and SPICE card dicts.
    """
    return json.loads(VINTAGE_MODELS_JSON.read_text(encoding="utf-8"))


VINTAGE_MODELS: Dict[str, Dict[str, Any]] = _load_vintage_models()

# ---------------------------------------------------------------------------
# Canonical Reference Designator Prefix -> Component Type Map
# Ordered longest-prefix-first so regexes built from keys match deterministically.
# ---------------------------------------------------------------------------
REFDES_PREFIX_TO_TYPE: Dict[str, str] = {
    "XTAL": "crystal",
    "ANT": "antenna",
    "FET": "nmos",
    "VR": "varres",
    "RV": "varres",
    "VC": "varcap",
    "TC": "varcap",
    "TR": "npn",
    "ZD": "zener",
    "CR": "diode",
    "IC": "ic",
    "CF": "crystal",
    "SW": "switch",
    "TP": "ext_port",
    "R": "res",
    "C": "cap",
    "L": "ind",
    "T": "transformer",
    "D": "diode",
    "Q": "npn",
    "J": "njf",
    "M": "nmos",
    "U": "opamp",
    "V": "voltage",
    "B": "voltage",
    "I": "current",
    "X": "crystal",
    "Y": "crystal",
    "Z": "crystal",
    "F": "crystal",
    "P": "ext_port",
    "S": "switch",
}

# ---------------------------------------------------------------------------
# Standard IEC 60063 E24 Preferred Number Series
# ---------------------------------------------------------------------------
E24_MANTISSAS: Tuple[float, ...] = (
    1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0,
    2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 3.9, 4.3,
    4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1,
)

E24_TWO_DIGIT: FrozenSet[int] = frozenset(int(round(m * 10)) for m in E24_MANTISSAS)

E24_BARE_RES_VALS: FrozenSet[int] = (
    E24_TWO_DIGIT
    | frozenset(v * 10 for v in E24_TWO_DIGIT)
    | frozenset({50, 250, 500, 1000})
)

E24_RES_INT_VALS: FrozenSet[int] = (
    frozenset(range(1, 10))
    | E24_TWO_DIGIT
    | frozenset(v * 10 for v in E24_TWO_DIGIT)
)


# ---------------------------------------------------------------------------
# Curated Part Tables (loaded from backend/common/parts.json + VINTAGE_MODELS)
# ---------------------------------------------------------------------------
def _load_part_tables() -> Tuple[Dict[str, str], Set[str], Dict[str, str]]:
    """Load curated part hint, dual-transistor, and display-case tables from JSON.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: None (reads `PARTS_JSON` and merges device kinds from `VINTAGE_MODELS`).
    Outputs: Tuple `(known_part_hints, dual_transistor_parts, display_case_parts)` used
        to populate module-level lookup registries.
    """
    data = json.loads(PARTS_JSON.read_text(encoding="utf-8"))
    hints: Dict[str, str] = {}
    for group in data["known_part_hints"]:
        hints.update(group["parts"])
    for name, info in VINTAGE_MODELS.items():
        hints.setdefault(name.upper(), info["kind"])
    return hints, set(data["dual_transistor_parts"]), dict(data["display_case_parts"])


# Canonical uppercase part number -> comp_hint (ICs, op-amps, JEDEC / Pro-Electron / JIS BJTs & FETs, diodes)
KNOWN_PART_HINTS: Dict[str, str]
# Dual matched transistor packages (two BJT symbols inside one shared dashed envelope)
DUAL_TRANSISTOR_PARTS: Set[str]
# Display-case overrides for iconic mixed-case part numbers
DISPLAY_CASE_PARTS: Dict[str, str]
KNOWN_PART_HINTS, DUAL_TRANSISTOR_PARTS, DISPLAY_CASE_PARTS = _load_part_tables()

_VINTAGE_MODELS_BY_UPPER: Dict[str, str] = {k.upper(): k for k in VINTAGE_MODELS}

# Generalized part number regexes (checked in order; returns comp_hint)
PART_FAMILY_RULES: List[Tuple[re.Pattern[str], str]] = [
    # Japanese JIS Transistors & FETs (with low-DPI 5<->S tolerance & clean hyphenated hFE gain-rank suffix)
    # BJTs (2SA/2SB/2SC/2SD) have 3-4 digits (avoids clipped 2-digit fragments like '2SC13');
    # JFETs (2SK/2SJ) include classic 2-digit parts like 2SK30A, 2SK55, 2SJ74.
    (re.compile(r"^2[S5][AB]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pnp"),
    (re.compile(r"^2[S5][CD]\d{3,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "npn"),
    (re.compile(r"^2[S5]K\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "njf"),
    (re.compile(r"^2[S5]J\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B))?$"), "pjf"),
    # Japanese JIS Dual-Gate RF MOSFETs (3SK35, 3SK40, 3SK45, 3SK59, 3SK73, etc.)
    (re.compile(r"^3[S5]K\d{2,4}[A-Z]{0,2}(?:-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B|M|V))?$"), "nmos_dg"),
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
    # Dual-Gate RF MOSFETs (RCA / Pro-Electron / JEDEC / Motorola)
    (re.compile(r"^40(?:673|82[023])[A-Z]?$"), "nmos_dg"),
    (re.compile(r"^BF9(?:6[01]|8[12]|98)[A-Z]?$"), "nmos_dg"),
    (re.compile(r"^3N(?:140|141|159|187|20[014]|211)[A-Z]?$"), "nmos_dg"),
    (re.compile(r"^MFE300[67][A-Z]?$"), "nmos_dg"),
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

# Generic silicon device `.model` fallback templates by semiconductor family
GENERIC_SPICE_MODEL_TEMPLATES: Dict[str, str] = {
    "npn": ".model {name} NPN(Is=1.5e-14 Bf=200 Vaf=75 Br=5 Cjc=5p Cje=12p Tf=0.5n Rb=10 Rc=1)",
    "pnp": ".model {name} PNP(Is=1.5e-14 Bf=200 Vaf=65 Br=5 Cjc=5p Cje=12p Tf=0.5n Rb=10 Rc=1)",
    "njf": ".model {name} NJF(Beta=1.0m Vto=-2.0 Lambda=2.3m Rd=1 Rs=1 Cgd=2.0p Cgs=4.5p Is=1e-14)",
    "pjf": ".model {name} PJF(Beta=0.9m Vto=-2.0 Lambda=3.0m Cgd=2.0p Cgs=5.0p Is=1e-14)",
    "nmos": ".model {name} NMOS(Vto=2.0 Kp=0.12 Lambda=0.01 Cgs=25p Cgd=10p)",
    "pmos": ".model {name} PMOS(Vto=-2.0 Kp=0.08 Lambda=0.015 Cgs=30p Cgd=12p)",
    "nmos_dg": (
        ".subckt {name} D G2 G1 S\n"
        "M2 D G2 mid S {name}_INT\n"
        "M1 mid G1 S S {name}_INT\n"
        ".model {name}_INT NMOS(Vto=-1.6 Kp=0.014 Lambda=0.015 Cgs=4p Cgd=0.03p)\n"
        ".ends {name}"
    ),
    "diode": ".model {name} D(Is=2.52n Rs=0.6 N=1.75 Cjo=4p Bv=100 Ibv=100u)",
    "zener": ".model {name} D(Is=2.5n Rs=1.5 N=1.7 Bv=5.1 Ibv=20m Cjo=45p)",
}

_RE_JIS_HFE_SUFFIX = re.compile(
    r"^((?:2[S5][ABCDKJ]|3[S5]K)\d{2,4}[A-Z]?)(-(?:O|Y|GR|BL|P|Q|R|E|F|G|L|D|C|B|M|V))$"
)
_RE_GRADE_SUFFIX = re.compile(r"[A-Z-]{1,2}")
_RE_VALUE_LIKE = re.compile(r"^\d+(?:\.\d+)?(?:[VvAaΩ]|[KkMmUuNnPp][FfHhVvAaΩ]?)?$")


def _sanitize_spice_model_name(raw: str) -> str:
    """Convert a raw part or model string into a whitespace-free SPICE model token.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: `raw` part name string.
    Outputs: Trimmed string with internal whitespace runs replaced by underscores.
    """
    return re.sub(r"\s+", "_", (raw or "").strip())


def _resolve_curated_model_key(up_disp: str, up_disp_base: str) -> Optional[str]:
    """Match an uppercase part string against curated `VINTAGE_MODELS` registry keys.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: `up_disp` full uppercase display part string and `up_disp_base` without JIS hFE suffix.
    Outputs: Canonical `VINTAGE_MODELS` key (including `uA741` aliases and 1-2 char grade
        suffix matches), or `None` when no curated entry matches.
    """
    if up_disp_base in ("LM741", "UA741", "MC1741"):
        return "uA741"
    exact = _VINTAGE_MODELS_BY_UPPER.get(up_disp) or _VINTAGE_MODELS_BY_UPPER.get(up_disp_base)
    if exact is not None:
        return exact
    for mku, mk in _VINTAGE_MODELS_BY_UPPER.items():
        if up_disp_base.startswith(mku) and 1 <= len(up_disp_base) - len(mku) <= 2:
            if _RE_GRADE_SUFFIX.fullmatch(up_disp_base[len(mku):]):
                return mk
    return None


def match_part_number(part_str: str) -> Optional[Tuple[str, str, Optional[str]]]:
    """Resolve a clean electronics part number to display name, component hint, and vintage model key.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: `part_str` clean part-number string (micro-sign variants normalized to `"U"`).
    Outputs: Tuple `(display_part_number, comp_hint, vintage_model_key_or_None)` matched
        against `KNOWN_PART_HINTS` (with JIS hFE / 1-2 char grade suffixes) or
        `PART_FAMILY_RULES`, or `None` if unrecognized.
    """
    if not part_str:
        return None
    up = (
        part_str.strip()
        .replace("\u00b5", "U")
        .replace("\u03bc", "U")
        .replace("\u039c", "U")
        .upper()
    )
    if len(up) < 3:
        return None

    m_jis = _RE_JIS_HFE_SUFFIX.fullmatch(up)
    lookup_key = m_jis.group(1) if m_jis else up

    hint: Optional[str] = KNOWN_PART_HINTS.get(up) or KNOWN_PART_HINTS.get(lookup_key)
    if hint is None:
        for trim in (1, 2):
            if len(lookup_key) - trim >= 4 and lookup_key[:-trim] in KNOWN_PART_HINTS:
                if _RE_GRADE_SUFFIX.fullmatch(lookup_key[-trim:]):
                    hint = KNOWN_PART_HINTS[lookup_key[:-trim]]
                    break
    if hint is None:
        for pat, fam_hint in PART_FAMILY_RULES:
            if pat.fullmatch(up):
                hint = fam_hint
                break
    if hint is None:
        return None

    display = DISPLAY_CASE_PARTS.get(up, up)
    if display.startswith("UA741"):
        display = "uA741" + display[5:]

    up_disp = display.upper()
    up_disp_base = m_jis.group(1) if m_jis else up_disp
    spice_model = _resolve_curated_model_key(up_disp, up_disp_base)
    return display, hint, spice_model


def resolve_vintage_model(part_name: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Look up a curated `VINTAGE_MODELS` entry by exact or grade-suffixed part name.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: `part_name` component value or model name string.
    Outputs: Tuple `(model_key, model_info_dict)` when matched directly or through
        `match_part_number()`, otherwise `None`.
    """
    raw = (part_name or "").strip()
    if not raw:
        return None
    exact = _VINTAGE_MODELS_BY_UPPER.get(raw.upper())
    if exact is not None:
        return exact, VINTAGE_MODELS[exact]
    matched = match_part_number(raw)
    if matched is not None and matched[2] is not None:
        mk = matched[2]
        return mk, VINTAGE_MODELS[mk]
    return None


def lookup_part_spice_model(
    part_name: str,
    comp_type: Optional[str] = None,
    *,
    generic_fallback: bool = True,
) -> Optional[str]:
    """Resolve a SPICE `.model` card for a part name with curated and generic family fallbacks.

    Algorithm stage: Shared Common Infrastructure (electronics part-number and SPICE model registry).
    Inputs: `part_name` string, optional explicit `comp_type` semiconductor family hint,
        and `generic_fallback` flag enabling synthesized generic `.model` templates.
    Outputs: SPICE `.model` (or curated comment) card string from exact `VINTAGE_MODELS`,
        renamed grade/suffix alias, or generic semiconductor template; `None` if unresolved.
    """
    raw = (part_name or "").strip()
    if not raw:
        return None

    # 1. Exact / case-insensitive hit in curated VINTAGE_MODELS
    exact_mk = _VINTAGE_MODELS_BY_UPPER.get(raw.upper())
    if exact_mk is not None:
        return VINTAGE_MODELS[exact_mk].get("spice_card") or None

    # 2. Canonical part match (grade/suffix alias of a curated model or recognized family)
    matched = match_part_number(raw)
    eff_kind: Optional[str] = None
    if matched is not None:
        _, hint, curated_mk = matched
        if curated_mk is not None:
            card = VINTAGE_MODELS[curated_mk].get("spice_card") or ""
            if card.startswith(".model "):
                safe_name = _sanitize_spice_model_name(raw)
                parts = card.split(None, 2)
                if len(parts) == 3:
                    return f".model {safe_name} {parts[2]}"
            if card.startswith(".subckt "):
                safe_name = _sanitize_spice_model_name(raw)
                lines = card.splitlines()
                head = lines[0].split(None, 2)
                if len(head) == 3:
                    lines[0] = f".subckt {safe_name} {head[2]}"
                if lines and lines[-1].strip().lower().startswith(".ends"):
                    lines[-1] = f".ends {safe_name}"
                return "\n".join(lines)
            return card or None
        eff_kind = hint
    elif comp_type:
        ct = comp_type.strip().lower()
        if ct in GENERIC_SPICE_MODEL_TEMPLATES and not _RE_VALUE_LIKE.fullmatch(raw):
            eff_kind = ct

    # 3. Generic semiconductor family fallback `.model` card
    if not generic_fallback or eff_kind not in GENERIC_SPICE_MODEL_TEMPLATES:
        return None

    safe_name = _sanitize_spice_model_name(raw)
    if not safe_name or not any(ch.isalpha() for ch in safe_name):
        return None
    return GENERIC_SPICE_MODEL_TEMPLATES[eff_kind].format(name=safe_name)


__all__ = [
    "PARTS_JSON",
    "VINTAGE_MODELS_JSON",
    "VINTAGE_MODELS",
    "REFDES_PREFIX_TO_TYPE",
    "E24_MANTISSAS",
    "E24_TWO_DIGIT",
    "E24_BARE_RES_VALS",
    "E24_RES_INT_VALS",
    "KNOWN_PART_HINTS",
    "DUAL_TRANSISTOR_PARTS",
    "DISPLAY_CASE_PARTS",
    "PART_FAMILY_RULES",
    "GENERIC_SPICE_MODEL_TEMPLATES",
    "match_part_number",
    "resolve_vintage_model",
    "lookup_part_spice_model",
    "_load_part_tables",
    "_load_vintage_models",
]
